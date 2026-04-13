import os
import sys
import re
import argparse

import torch
from torch.utils.data import Dataset, DataLoader
import tqdm
import wandb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k_sparse_autoencoder_xla import SparseAutoencoderXLA, unit_norm_decoder_, unit_norm_decoder_grad_adjustment_

BLOCK = "text_encoder.text_model.encoder.layers.9"


class ActivationDataset(Dataset):
    def __init__(self, acts_dir: str):
        chunk_files = []
        for root, _, files in os.walk(acts_dir):
            for f in files:
                if f.startswith(BLOCK) and f.endswith(".pt"):
                    chunk_files.append(os.path.join(root, f))
        chunk_files = sorted(
            chunk_files,
            key=lambda x: tuple(map(int, re.search(r"_(\d+)_(\d+)\.pt", os.path.basename(x)).groups()))
            if re.search(r"_(\d+)_(\d+)\.pt", os.path.basename(x)) else (0, 0)
        )
        if not chunk_files:
            raise FileNotFoundError(f"No activation .pt files found in '{acts_dir}'.")
        chunks        = [torch.load(p, map_location="cpu").reshape(-1, torch.load(p, map_location="cpu").shape[-1])
                         for p in chunk_files]
        self.data     = torch.cat(chunks, dim=0).float()
        print(f"Dataset: {self.data.shape}")

    def __len__(self):        return len(self.data)
    def __getitem__(self, i): return self.data[i]


def _weighted_avg(pts, w):
    w = w / w.sum()
    return (pts * w.view(-1, 1)).sum(0)

def geometric_median(pts, eps=1e-6, maxiter=100, ftol=1e-20):
    with torch.no_grad():
        w = torch.ones(pts.shape[0], device=pts.device)
        m = _weighted_avg(pts, w)
        for _ in range(maxiter):
            norms = torch.linalg.norm(pts - m.view(1, -1), dim=1)
            prev  = (norms * w).sum()
            w     = w / torch.clamp(norms, min=eps)
            m     = _weighted_avg(pts, w)
            curr  = (torch.linalg.norm(pts - m.view(1, -1), dim=1) * w).sum()
            if abs(prev - curr) <= ftol * curr:
                break
    return _weighted_avg(pts, w)


def train(cfg):
    device = torch.device(cfg.device)
    print(f"Device: {device}")

    ds     = ActivationDataset(cfg.acts_dir)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0, drop_last=True)

    sae = SparseAutoencoderXLA(
        n_dirs_local         = cfg.d_sae,
        d_model              = cfg.d_model,
        k                    = cfg.k,
        auxk                 = cfg.auxk,
        dead_steps_threshold = cfg.dead_toks_threshold // cfg.batch_size,
        auxk_coef            = cfg.auxk_coef,
    ).to(device)

    sample = ds.data[:min(32768, len(ds))].float()
    sae.pre_bias.data = geometric_median(sample[:32768].cpu()).to(device).float()
    mse_scale = (1 / ((sample.mean(0) - sample) ** 2).mean()).item()
    sae.mse_scale = mse_scale
    print(f"mse_scale = {mse_scale:.4f}")

    optimizer = torch.optim.Adam(sae.parameters(), lr=cfg.lr, eps=6.25e-10)

    if cfg.log_to_wandb:
        wandb.init(
            project = cfg.wandb_project,
            config  = vars(cfg),
            name    = f"sae_k{cfg.k}_d{cfg.d_sae}",
        )

    sae.train()
    n_tokens = 0
    n_steps  = 0
    pbar     = tqdm.tqdm(total=cfg.total_tokens, desc="SAE")
    os.makedirs(cfg.ckpt_dir, exist_ok=True)

    while n_tokens < cfg.total_tokens:
        for batch in loader:
            if n_tokens >= cfg.total_tokens:
                break

            batch = batch.to(device)
            optimizer.zero_grad()
            _, loss, info = sae(batch)
            loss.backward()

            unit_norm_decoder_(sae)
            unit_norm_decoder_grad_adjustment_(sae)
            optimizer.step()

            n_tokens += cfg.batch_size
            n_steps  += 1

            if n_steps % cfg.log_every == 0:
                print(f"step {n_steps:6d} | loss {loss.item():.4f} | l0 {info['l0'].item():.1f}")
                if cfg.log_to_wandb:
                    wandb.log({
                        "loss":        loss.item(),
                        "l0":          info["l0"].item(),
                        "train_recons": info["train_recons"].item() if isinstance(info["train_recons"], torch.Tensor) else info["train_recons"],
                    }, step=n_steps)

            if n_steps % cfg.save_every == 0:
                path = os.path.join(cfg.ckpt_dir, str(n_steps))
                sae.save_to_disk(path)
                print(f"Checkpoint → {path}")

            pbar.set_description(f"step {n_steps} | loss {loss.item():.4f}")
            pbar.update(cfg.batch_size)

    pbar.close()
    final_path = os.path.join(cfg.ckpt_dir, "final")
    sae.save_to_disk(final_path)
    print(f"Final → {final_path}")

    if cfg.log_to_wandb:
        wandb.finish()
    return sae


class SAEConfig:
    def __init__(self, **kw):
        self.acts_dir            = kw.get("acts_dir")
        self.ckpt_dir            = kw.get("ckpt_dir",        "Checkpoints/sae")
        self.d_model             = kw.get("d_model",          768)
        self.d_sae               = kw.get("d_sae",            6144)
        self.k                   = kw.get("k",                48)
        self.auxk                = kw.get("auxk",             192)
        self.auxk_coef           = kw.get("auxk_coef",        1/32)
        self.lr                  = kw.get("lr",               4e-4)
        self.batch_size          = kw.get("batch_size",       4096)
        self.total_tokens        = kw.get("total_tokens",     400_000_000)
        self.dead_toks_threshold = kw.get("dead_toks_threshold", 10_000_000)
        self.log_every           = kw.get("log_every",        500)
        self.save_every          = kw.get("save_every",       5000)
        self.log_to_wandb        = kw.get("log_to_wandb",    True)
        self.wandb_project       = kw.get("wandb_project",   "sae-sd14")
        self.device              = kw.get("device",           "cuda")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--acts_dir",          required=True)
    p.add_argument("--ckpt_dir",          default="Checkpoints/sae")
    p.add_argument("--d_model",           type=int,   default=768)
    p.add_argument("--d_sae",             type=int,   default=6144)
    p.add_argument("--k",                 type=int,   default=48)
    p.add_argument("--auxk",              type=int,   default=192)
    p.add_argument("--auxk_coef",         type=float, default=1/32)
    p.add_argument("--lr",                type=float, default=4e-4)
    p.add_argument("--batch_size",        type=int,   default=4096)
    p.add_argument("--total_tokens",      type=int,   default=400_000_000)
    p.add_argument("--dead_toks_threshold", type=int, default=10_000_000)
    p.add_argument("--log_every",         type=int,   default=500)
    p.add_argument("--save_every",        type=int,   default=5000)
    p.add_argument("--wandb_project",     default="sae-sd14")
    p.add_argument("--no_wandb",          action="store_true")
    p.add_argument("--device",            default="cuda")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg  = SAEConfig(**{k: v for k, v in vars(args).items() if k != "no_wandb"})
    cfg.log_to_wandb = not args.no_wandb
    train(cfg)
