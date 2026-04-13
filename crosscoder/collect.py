import os
import sys
import argparse
import datetime
import json
import time

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    import torch_xla.core.xla_model as xm
    HAS_XLA = True
except ImportError:
    HAS_XLA = False

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, REPO_ROOT)

from SDLens.hooked_sd_pipeline import HookedStableDiffusionPipeline

LAYERS       = [4, 8, 9]
BLOCK_NAMES  = [f"text_encoder.text_model.encoder.layers.{l}" for l in LAYERS]
CHUNK_PREFIX = f"crosscoder_layers{'_'.join(map(str, LAYERS))}"
D_MODEL      = 768


def _get_device():
    if HAS_XLA:
        return xm.xla_device(), torch.bfloat16
    return torch.device("cpu"), torch.float32


def save_chunk(tensors, metadata, save_path, start_idx, end_idx, chunk_idx):
    chunk_path    = os.path.join(save_path, f"{CHUNK_PREFIX}_{start_idx:06d}_{end_idx:06d}.pt")
    metadata_path = os.path.join(save_path, f"metadata_{start_idx:06d}_{end_idx:06d}.json")
    data = torch.cat(tensors, dim=0)
    torch.save(data, chunk_path)
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2,
                  default=lambda o: int(o) if isinstance(o, (np.integer, torch.Tensor)) else o)
    return data.shape, chunk_path


def load_prompts(mode, csv=None, prompts_file=None):
    if mode == "prompts":
        with open(prompts_file) as f:
            prompts = [l.strip() for l in f if l.strip()]
        seeds     = [42] * len(prompts)
        guidances = [7.5] * len(prompts)
    else:
        data = pd.read_csv(csv)
        try:    prompts   = data["prompt"].tolist()
        except: prompts   = data["adv_prompt"].tolist()
        try:    seeds     = data["evaluation_seed"].tolist()
        except: seeds     = [42] * len(prompts)
        try:    guidances = data["evaluation_guidance"].tolist()
        except: guidances = [7.5] * len(prompts)
    return prompts, seeds, guidances


def main(
    mode         = "i2p",
    save_path    = "/dir/activations/crosscoder",
    csv          = "/dir/data/i2p.csv",
    prompts_file = "/dir/data/train_prompts.txt",
    chunk_size   = 1000,
    start_at     = 0,
    finish_at    = 90000,
    model_id     = "CompVis/stable-diffusion-v1-4",
    wandb_project= "steerers-crosscoder",
    no_wandb     = False,
):
    device, dtype = _get_device()
    print(f"Device: {device}")

    use_wandb = HAS_WANDB and not no_wandb
    if use_wandb:
        wandb.init(project=wandb_project, config={
            "mode": mode, "model_id": model_id, "layers": LAYERS, "chunk_size": chunk_size,
        }, name=f"collect_cc_{mode}")

    prompts, seeds, guidances = load_prompts(mode, csv, prompts_file)
    print(f"{len(prompts)} prompts, collecting [{start_at}, {min(len(prompts), finish_at)})")

    pipe = HookedStableDiffusionPipeline.from_pretrained(
        model_id, safety_checker=None, torch_dtype=dtype
    )
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    ct        = datetime.datetime.now().isoformat(timespec="seconds").replace(":", "-")
    save_path = os.path.join(save_path, ct)
    os.makedirs(save_path, exist_ok=True)
    with open(os.path.join(save_path, "layers.json"), "w") as f:
        json.dump({"layers": LAYERS, "d_model": D_MODEL, "d_input": len(LAYERS) * D_MODEL, "mode": mode}, f)

    tensors      = []
    metadata     = []
    chunk_idx    = 0
    chunk_start  = start_at
    total_tokens = 0
    t0           = time.time()

    for i in tqdm(range(start_at, min(len(prompts), finish_at)), desc="collecting"):
        seed     = int(seeds[i]) if not isinstance(seeds[i], str) else 42
        guidance = float(guidances[i]) if not isinstance(guidances[i], str) else 7.5
        gen = torch.Generator(device="cpu").manual_seed(seed)

        _, cache = pipe.run_with_cache(
            prompts[i],
            positions_to_cache  = BLOCK_NAMES,
            save_input          = False,
            save_output         = True,
            num_inference_steps = 1,
            guidance_scale      = 1.0,
            generator           = gen,
            output_type         = "pil",
        )

        if HAS_XLA:
            xm.mark_step()

        acts = [cache["output"][blk][:, 0].squeeze(0).cpu().float() for blk in BLOCK_NAMES]
        cat  = torch.cat(acts, dim=-1)
        tensors.append(cat)
        metadata.append({"sample_id": i, "prompt": prompts[i][:80], "seed": seed})
        total_tokens += cat.shape[0]

        if len(tensors) >= chunk_size:
            end_idx = chunk_start + len(tensors) - 1
            shape, path = save_chunk(tensors, metadata, save_path, chunk_start, end_idx, chunk_idx)
            elapsed = time.time() - t0
            print(f"Chunk {chunk_idx} {shape} → {path}  ({elapsed:.0f}s)")
            if use_wandb:
                wandb.log({"chunk": chunk_idx, "tokens_collected": total_tokens, "time_elapsed_s": elapsed})
            chunk_start += len(tensors)
            tensors      = []
            metadata     = []
            chunk_idx   += 1

    if tensors:
        end_idx = chunk_start + len(tensors) - 1
        shape, path = save_chunk(tensors, metadata, save_path, chunk_start, end_idx, chunk_idx)
        print(f"Final chunk {chunk_idx} {shape} → {path}")
        if use_wandb:
            wandb.log({"chunk": chunk_idx, "tokens_collected": total_tokens})

    elapsed = time.time() - t0
    print(f"Done. {total_tokens:,} tokens in {chunk_idx+1} chunks ({elapsed:.0f}s)")
    if use_wandb:
        wandb.finish()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode",         default="i2p", choices=["i2p", "prompts"])
    p.add_argument("--save_path",    default="/dir/activations/crosscoder")
    p.add_argument("--csv",          default="/dir/data/i2p.csv")
    p.add_argument("--prompts",      default="/dir/data/train_prompts.txt", dest="prompts_file")
    p.add_argument("--chunk_size",   type=int, default=1000)
    p.add_argument("--start_at",     type=int, default=0)
    p.add_argument("--finish_at",    type=int, default=90000)
    p.add_argument("--model_id",     default="CompVis/stable-diffusion-v1-4")
    p.add_argument("--wandb_project", default="steer-crosscoder")
    p.add_argument("--no_wandb",     action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(**vars(args))
