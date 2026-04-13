import os
import sys
import argparse
import re
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
import tqdm
import wandb

try:
    import torch_xla.core.xla_model as xm
    HAS_XLA = True
except ImportError:
    HAS_XLA = False

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, REPO_ROOT)

from crosscoder.model import CrossCoder

LAYERS = [4, 8, 9]


class CrossCoderDataset(Dataset):
    def __init__(self, acts_dir: str):
        acts_dir    = Path(acts_dir)
        chunk_files = sorted(
            acts_dir.glob("crosscoder_layers*_*.pt"),
            key=lambda p: tuple(
                map(int, re.search(r"_(\d+)_(\d+)\.pt$", p.name).groups())
            ) if re.search(r"_(\d+)_(\d+)\.pt$", p.name) else (0, 0),
        )
        if not chunk_files:
            raise FileNotFoundError(f"No crosscoder_layers*.pt files in '{acts_dir}'.")
        chunks    = [torch.load(p, map_location="cpu").float() for p in chunk_files]
        self.data = torch.cat(chunks, dim=0)
        print(f"Dataset: {self.data.shape}")

    def __len__(self):             return len(self.data)
    def __getitem__(self, i):      return self.data[i]


@torch.no_grad()
def _geo_obj(median, pts, w):
    return (torch.linalg.norm(pts - median.view(1, -1), dim=1) * w).sum()

def _wavg(pts, w):
    w = w / w.sum()
    return (pts * w.view(-1, 1)).sum(0)

def geometric_median(pts, eps=1e-6, maxiter=100, ftol=1e-20):
    with torch.no_grad():
        w = torch.ones(pts.shape[0], device=pts.device)
        m = _wavg(pts, w)
        for _ in range(maxiter):
            prev = _geo_obj(m, pts, w)
            norms = torch.linalg.norm(pts - m.view(1, -1), dim=1)
            w     = w / torch.clamp(norms, min=eps)
            m     = _wavg(pts, w)
            if abs(prev - _geo_obj(m, pts, w)) <= ftol * _geo_obj(m, pts, w):
                break
    return _wavg(pts, w)


def _save(model: CrossCoder, cfg, step, name=None):
    if HAS_XLA:
        xm.mark_step()
    tag  = name or str(step)
    path = os.path.join(cfg.ckpt_dir, tag)
    cpu_model = CrossCoder(
        n_layers             = model.n_layers,
        d_model              = model.d_model,
        d_latent             = model.d_latent,
        k                    = model.k,
        auxk                 = model.auxk,
        dead_steps_threshold = model.dead_steps_threshold,
        auxk_coef            = model.auxk_coef,
        alpha_spec           = model.alpha_spec,
    )
    cpu_model.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
    cpu_model.save_to_disk(path)
    print(f"Checkpoint → {path}")


def train(cfg):
    if HAS_XLA and "xla" in cfg.device:
        device = xm.xla_device()
    else:
        device = torch.device(cfg.device)
    print(f"Device: {device}")

    ds     = CrossCoderDataset(cfg.acts_dir)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True,
                        num_workers=0, drop_last=True, pin_memory=False)

    model = CrossCoder(
        n_layers             = cfg.n_layers,
        d_model              = cfg.d_model,
        d_latent             = cfg.d_latent,
        k                    = cfg.k,
        auxk                 = cfg.auxk,
        dead_steps_threshold = cfg.dead_toks_threshold // cfg.batch_size,
        auxk_coef            = cfg.auxk_coef,
        alpha_spec           = cfg.alpha_spec,
    ).to(device)

    sample = ds.data[:min(32768, len(ds))].float()
    model.pre_bias.data = geometric_median(sample[:32768].cpu()).to(device).float()
    mse_scale = (1 / ((sample.mean(0) - sample) ** 2).mean()).item()
    model.mse_scale = mse_scale
    print(f"mse_scale = {mse_scale:.4f}")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=6.25e-10)

    if cfg.log_to_wandb:
        wandb.init(
            project = cfg.wandb_project,
            config  = vars(cfg),
            name    = f"crosscoder_k{cfg.k}_lat{cfg.d_latent}_layers{cfg.n_layers}",
        )

    model.train()
    n_tokens = 0
    n_steps  = 0
    pbar     = tqdm.tqdm(total=cfg.total_tokens, desc="CrossCoder")
    os.makedirs(cfg.ckpt_dir, exist_ok=True)

    while n_tokens < cfg.total_tokens:
        for batch in loader:
            if n_tokens >= cfg.total_tokens:
                break

            batch = batch.to(device)
            optimizer.zero_grad()
            _, loss, info = model(batch)
            loss.backward()

            model.normalise_decoders()
            model.decoder_grad_adjustment()

            if HAS_XLA and "xla" in str(device):
                xm.optimizer_step(optimizer)
                xm.mark_step()
            else:
                optimizer.step()

            n_tokens += cfg.batch_size
            n_steps  += 1

            if n_steps % cfg.log_every == 0:
                if HAS_XLA:
                    xm.mark_step()
                fvu_str = " | ".join(
                    f"FVU_l{LAYERS[l]}={v:.4f}" for l, v in enumerate(info["fvu_layers"])
                )
                print(f"step {n_steps:6d} | FVU={info['fvu_mean'].item():.4f} | {fvu_str} | "
                      f"l0={info['l0'].item():.1f} | spec={info['spec_loss'].item():.4f}")
                if cfg.log_to_wandb:
                    log = {
                        "fvu_mean":  info["fvu_mean"].item(),
                        "l0":        info["l0"].item(),
                        "spec_loss": info["spec_loss"].item(),
                        "auxk_loss": info["auxk_loss"].item() if isinstance(info["auxk_loss"], torch.Tensor) else info["auxk_loss"],
                        "loss":      loss.item(),
                    }
                    for l_idx, l in enumerate(LAYERS):
                        log[f"fvu_layer{l}"] = info["fvu_layers"][l_idx]
                    wandb.log(log, step=n_steps)

            if n_steps % cfg.save_every == 0:
                _save(model, cfg, n_steps)

            pbar.set_description(f"step {n_steps} | loss {loss.item():.4f}")
            pbar.update(cfg.batch_size)

    pbar.close()
    _save(model, cfg, n_steps, name="final")
    if cfg.log_to_wandb:
        wandb.finish()
    return model


class CCConfig:
    def __init__(self, **kw):
        self.acts_dir            = kw.get("acts_dir")
        self.ckpt_dir            = kw.get("ckpt_dir",       "Checkpoints/crosscoder")
        self.n_layers            = kw.get("n_layers",        3)
        self.d_model             = kw.get("d_model",         768)
        self.d_latent            = kw.get("d_latent",        6144)
        self.k                   = kw.get("k",               48)
        self.auxk                = kw.get("auxk",            192)
        self.auxk_coef           = kw.get("auxk_coef",       1/32)
        self.alpha_spec          = kw.get("alpha_spec",      0.01)
        self.lr                  = kw.get("lr",              4e-4)
        self.batch_size          = kw.get("batch_size",      4096)
        self.total_tokens        = kw.get("total_tokens",    400_000_000)
        self.dead_toks_threshold = kw.get("dead_toks_threshold", 10_000_000)
        self.log_every           = kw.get("log_every",       500)
        self.save_every          = kw.get("save_every",      5000)
        self.log_to_wandb        = kw.get("log_to_wandb",   True)
        self.wandb_project       = kw.get("wandb_project",  "crosscoder-sd14")
        self.device              = kw.get("device",          "xla")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--acts_dir",          required=True)
    p.add_argument("--ckpt_dir",          default="Checkpoints/crosscoder")
    p.add_argument("--n_layers",          type=int,   default=3)
    p.add_argument("--d_model",           type=int,   default=768)
    p.add_argument("--d_latent",          type=int,   default=6144)
    p.add_argument("--k",                 type=int,   default=48)
    p.add_argument("--auxk",              type=int,   default=192)
    p.add_argument("--auxk_coef",         type=float, default=1/32)
    p.add_argument("--alpha_spec",        type=float, default=0.01)
    p.add_argument("--lr",                type=float, default=4e-4)
    p.add_argument("--batch_size",        type=int,   default=4096)
    p.add_argument("--total_tokens",      type=int,   default=400_000_000)
    p.add_argument("--dead_toks_threshold", type=int, default=10_000_000)
    p.add_argument("--log_every",         type=int,   default=500)
    p.add_argument("--save_every",        type=int,   default=5000)
    p.add_argument("--wandb_project",     default="crosscoder-sd14")
    p.add_argument("--no_wandb",          action="store_true")
    p.add_argument("--device",            default="xla")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg  = CCConfig(**{k: v for k, v in vars(args).items() if k != "no_wandb"})
    cfg.log_to_wandb = not args.no_wandb
    train(cfg)
