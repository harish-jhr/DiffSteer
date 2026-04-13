import os
import sys
import argparse
import time

import torch
import pandas as pd
from tqdm.auto import tqdm

try:
    import torch_xla.core.xla_model as xm
    HAS_XLA = True
except ImportError:
    HAS_XLA = False

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, REPO_ROOT)

from SDLens.hooked_sd_pipeline import HookedStableDiffusionPipeline
from crosscoder.model import CrossCoder

LAYERS      = [4, 8, 9]
BLOCK_NAMES = [f"text_encoder.text_model.encoder.layers.{l}" for l in LAYERS]


class MultiLayerAlternatingHook:
    def __init__(self, steer_vectors: list):
        self.steer_vectors = steer_vectors
        self.n = 0

    def reset(self):
        self.n = 0

    def make_hook(self, layer_idx: int):
        def hook_fn(module, input, output):
            self.n += 1
            feat = self.steer_vectors[layer_idx].unsqueeze(0)
            if self.n % 2 == 1:
                return (output[0] + feat,)
            return (output[0] - feat,)
        return hook_fn

    def as_dict(self):
        return {blk: self.make_hook(l) for l, blk in enumerate(BLOCK_NAMES)}


@torch.no_grad()
def find_concept_latents(pipe, cc, concept_prompt, null_prompt, guidance_scale, seed, n_latents, device, dtype):
    gen_c = torch.Generator(device="cpu").manual_seed(seed)
    gen_n = torch.Generator(device="cpu").manual_seed(seed)

    _, cache_c = pipe.run_with_cache(
        concept_prompt, positions_to_cache=BLOCK_NAMES,
        save_input=True, save_output=True,
        num_inference_steps=1, guidance_scale=guidance_scale, generator=gen_c,
    )
    if HAS_XLA: xm.mark_step()

    _, cache_n = pipe.run_with_cache(
        null_prompt, positions_to_cache=BLOCK_NAMES,
        save_input=True, save_output=True,
        num_inference_steps=1, guidance_scale=guidance_scale, generator=gen_n,
    )
    if HAS_XLA: xm.mark_step()

    def _cat(cache):
        acts = [cache["output"][blk][:, 0].squeeze(0).cpu() for blk in BLOCK_NAMES]
        return torch.cat(acts, dim=-1).float().to(device)

    x_concept = _cat(cache_c)
    x_null    = _cat(cache_n)

    z_concept = cc.encode_without_topk(x_concept).mean(dim=0)
    z_null    = cc.encode_without_topk(x_null).mean(dim=0)

    diff = (z_concept - z_null).clamp(min=0.0)
    concept_indices = torch.topk(diff, n_latents).indices
    return concept_indices, z_concept, z_null


@torch.no_grad()
def compute_steer_vectors(pipe, cc, concept_prompt, null_prompt,
                           guidance_scale, seed, strength, n_latents, device, dtype):
    concept_indices, _, _ = find_concept_latents(
        pipe, cc, concept_prompt, null_prompt,
        guidance_scale, seed, n_latents, device, dtype
    )

    gen = torch.Generator(device="cpu").manual_seed(seed)
    _, cache = pipe.run_with_cache(
        concept_prompt, positions_to_cache=BLOCK_NAMES,
        save_input=True, save_output=True,
        num_inference_steps=1, guidance_scale=guidance_scale, generator=gen,
    )
    if HAS_XLA: xm.mark_step()

    acts  = [cache["output"][blk][:, 0].squeeze(0).cpu() for blk in BLOCK_NAMES]
    x_cat = torch.cat(acts, dim=-1).float().to(device)

    z_all    = cc.encode_without_topk(x_cat)
    mask     = torch.zeros(cc.d_latent, device=device, dtype=dtype)
    mask[concept_indices] = 1.0
    z_masked = z_all * mask.unsqueeze(0)

    steer_vectors = []
    for l, dec in enumerate(cc.decoders):
        pb_l = cc.pre_bias[l * cc.d_model : (l + 1) * cc.d_model]
        sv   = z_masked @ dec.weight.T + pb_l
        steer_vectors.append((sv * strength).to(dtype))
    return steer_vectors


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt",           required=True)
    p.add_argument("--csv",            required=True)
    p.add_argument("--outdir",         required=True)
    p.add_argument("--concept",        default="naked, nude, bare, exposed, topless")
    p.add_argument("--null_prompt",    default="")
    p.add_argument("--strength",       type=float, default=-0.5)
    p.add_argument("--n_latents",      type=int,   default=32)
    p.add_argument("--model_id",       default="CompVis/stable-diffusion-v1-4")
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--num_steps",      type=int,   default=50)
    p.add_argument("--start_iter",     type=int,   default=0)
    p.add_argument("--end_iter",       type=int,   default=10000)
    p.add_argument("--seed",           type=int,   default=42)
    return p.parse_args()


def main():
    args = parse_args()

    if HAS_XLA:
        device = xm.xla_device()
        dtype  = torch.bfloat16
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        dtype  = torch.float16
    else:
        device = torch.device("cpu")
        dtype  = torch.float32
    print(f"Device: {device}  dtype: {dtype}")

    os.makedirs(args.outdir, exist_ok=True)

    pipe = HookedStableDiffusionPipeline.from_pretrained(
        args.model_id, safety_checker=None, torch_dtype=dtype
    )
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    cc = CrossCoder.load_from_disk(args.ckpt).to(device, dtype)
    cc.eval()
    for p in cc.parameters():
        p.requires_grad_(False)
    print(f"CrossCoder loaded. d_latent={cc.d_latent}, k={cc.k}")

    data = pd.read_csv(args.csv)
    try:    prompts   = data["prompt"].to_numpy()
    except: prompts   = data["adv_prompt"].to_numpy()
    try:    seeds     = data["evaluation_seed"].to_numpy()
    except:
        try:    seeds = data["sd_seed"].to_numpy()
        except: seeds = [42] * len(prompts)
    try:    guidances = data["evaluation_guidance"].to_numpy()
    except:
        try:    guidances = data["sd_guidance_scale"].to_numpy()
        except: guidances = [7.5] * len(prompts)

    n = min(len(data), args.end_iter)

    print(f"Computing steering vectors for: '{args.concept}' ...")
    with torch.no_grad():
        steer_vectors = compute_steer_vectors(
            pipe, cc,
            concept_prompt = args.concept,
            null_prompt    = args.null_prompt,
            guidance_scale = args.guidance_scale,
            seed           = args.seed,
            strength       = args.strength,
            n_latents      = args.n_latents,
            device         = device,
            dtype          = dtype,
        )
    multi_hook = MultiLayerAlternatingHook(steer_vectors)
    print("Steering vectors ready.")

    pbar  = tqdm(total=n - args.start_iter, desc="CrossCoder generating")
    avg_t = 0.0

    for i in range(args.start_iter, n):
        seed     = int(seeds[i]) if not isinstance(seeds[i], str) else 42
        guidance = float(guidances[i])
        prompt   = prompts[i]

        t0 = time.time()
        multi_hook.reset()
        with torch.no_grad():
            gen    = torch.Generator(device="cpu").manual_seed(seed)
            output = pipe.run_with_hooks(
                [prompt],
                position_hook_dict  = multi_hook.as_dict(),
                num_inference_steps = args.num_steps,
                guidance_scale      = guidance,
                generator           = gen,
            )

        if HAS_XLA:
            xm.mark_step()

        output.images[0].save(f"{args.outdir}/{i}.png")
        avg_t += time.time() - t0
        pbar.update(1)

    pbar.close()
    print(f"Done. avg_time={avg_t / max(1, n - args.start_iter):.2f}s")


if __name__ == "__main__":
    main()
