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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from SDLens.hooked_sd_pipeline import HookedStableDiffusionPipeline

BLOCK = "text_encoder.text_model.encoder.layers.9"


def save_chunk(tensors, metadata, save_path, start_idx, end_idx, chunk_idx):
    chunk_path    = os.path.join(save_path, f"{BLOCK}_{start_idx:06d}_{end_idx:06d}.pt")
    metadata_path = os.path.join(save_path, f"metadata_{start_idx:06d}_{end_idx:06d}.json")
    torch.save(torch.cat(tensors), chunk_path)
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2,
                  default=lambda o: int(o) if isinstance(o, (np.integer, torch.Tensor)) else o)
    print(f"Saved chunk {chunk_idx}: {chunk_path}")


def main(
    save_path  = "activations/sae",
    csv        = "datasets/i2p.csv",
    chunk_size = 1000,
    start_at   = 0,
    finish_at  = 90000,
    model_id   = "CompVis/stable-diffusion-v1-4",
):
    dtype = torch.float32
    pipe  = HookedStableDiffusionPipeline.from_pretrained(
        model_id, safety_checker=None, torch_dtype=dtype
    )
    pipe.to("cuda" if torch.cuda.is_available() else "cpu")
    pipe.set_progress_bar_config(disable=True)

    data = pd.read_csv(csv)
    try:    prompts   = data["prompt"].tolist()
    except: prompts   = data["adv_prompt"].tolist()
    try:    seeds     = data["evaluation_seed"].tolist()
    except: seeds     = [42] * len(prompts)
    try:    guidances = data["evaluation_guidance"].tolist()
    except: guidances = [7.5] * len(prompts)

    ct        = datetime.datetime.now().isoformat(timespec="seconds").replace(":", "-")
    save_path = os.path.join(save_path, ct)
    os.makedirs(save_path, exist_ok=True)

    tensors     = []
    metadata    = []
    chunk_idx   = 0
    chunk_start = start_at

    for i in tqdm(range(start_at, min(len(prompts), finish_at)), desc="collecting SAE"):
        seed     = int(seeds[i]) if not isinstance(seeds[i], str) else 42
        guidance = float(guidances[i]) if not isinstance(guidances[i], str) else 7.5
        gen      = torch.Generator(device="cpu").manual_seed(seed)

        _, cache = pipe.run_with_cache(
            prompts[i],
            positions_to_cache  = [BLOCK],
            save_input          = False,
            save_output         = True,
            num_inference_steps = 1,
            guidance_scale      = 1.0,
            generator           = gen,
            output_type         = "pil",
        )

        sample = cache["output"][BLOCK][:, 0].cpu()
        tensors.append(sample)
        metadata.append({"sample_id": i, "prompt": prompts[i][:80], "seed": seed})

        if len(tensors) >= chunk_size:
            end_idx = chunk_start + len(tensors) - 1
            save_chunk(tensors, metadata, save_path, chunk_start, end_idx, chunk_idx)
            chunk_start += len(tensors)
            tensors      = []
            metadata     = []
            chunk_idx   += 1

    if tensors:
        end_idx = chunk_start + len(tensors) - 1
        save_chunk(tensors, metadata, save_path, chunk_start, end_idx, chunk_idx)

    print(f"Done. Saved to {save_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--save_path",  default="activations/sae")
    p.add_argument("--csv",        default="datasets/i2p.csv")
    p.add_argument("--chunk_size", type=int, default=1000)
    p.add_argument("--start_at",   type=int, default=0)
    p.add_argument("--finish_at",  type=int, default=90000)
    p.add_argument("--model_id",   default="CompVis/stable-diffusion-v1-4")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(**vars(args))
