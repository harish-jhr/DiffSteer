import os
import json
from typing import Optional
import torch
import torch.nn as nn


class SparseAutoencoderXLA(nn.Module):

    def __init__(
        self,
        n_dirs_local: int,
        d_model: int,
        k: int,
        auxk: Optional[int],
        dead_steps_threshold: int,
        auxk_coef: float,
    ):
        super().__init__()
        self.n_dirs_local         = n_dirs_local
        self.d_model              = d_model
        self.k                    = k
        self.auxk                 = auxk
        self.dead_steps_threshold = dead_steps_threshold
        self.auxk_coef            = auxk_coef

        self.encoder     = nn.Linear(d_model, n_dirs_local, bias=False)
        self.decoder     = nn.Linear(n_dirs_local, d_model, bias=False)
        self.pre_bias    = nn.Parameter(torch.zeros(d_model))
        self.latent_bias = nn.Parameter(torch.zeros(n_dirs_local))

        self.register_buffer("stats_last_nonzero", torch.zeros(n_dirs_local, dtype=torch.long))

        def auxk_mask_fn(x):
            dead_mask = (self.stats_last_nonzero > dead_steps_threshold).float()
            return x * dead_mask

        self.auxk_mask_fn = auxk_mask_fn
        self.mse_scale    = 1

        self.decoder.weight.data = self.encoder.weight.data.T.clone()
        self.decoder.weight.data = self.decoder.weight.data.T.contiguous().T
        unit_norm_decoder_(self)

    def save_to_disk(self, path: str):
        cfg = {
            "n_dirs_local":         self.n_dirs_local,
            "d_model":              self.d_model,
            "k":                    self.k,
            "auxk":                 self.auxk,
            "dead_steps_threshold": self.dead_steps_threshold,
            "auxk_coef":            self.auxk_coef,
        }
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(cfg, f)
        torch.save({"state_dict": self.state_dict()}, os.path.join(path, "state_dict.pth"))

    @classmethod
    def load_from_disk(cls, path: str):
        with open(os.path.join(path, "config.json"), "r") as f:
            cfg = json.load(f)
        ae = cls(
            n_dirs_local         = cfg["n_dirs_local"],
            d_model              = cfg["d_model"],
            k                    = cfg["k"],
            auxk                 = cfg["auxk"],
            dead_steps_threshold = cfg["dead_steps_threshold"],
            auxk_coef            = cfg.get("auxk_coef", 1 / 32),
        )
        sd = torch.load(os.path.join(path, "state_dict.pth"), map_location="cpu")["state_dict"]
        ae.load_state_dict(sd)
        return ae

    @property
    def n_dirs(self):
        return self.n_dirs_local

    @property
    def device(self):
        return next(self.parameters()).device

    def encode_without_topk(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.encoder(x - self.pre_bias) + self.latent_bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = self.encoder(x - self.pre_bias) + self.latent_bias
        vals, inds = torch.topk(pre, k=self.k, dim=-1)
        latents = torch.zeros_like(pre)
        latents.scatter_(-1, inds, torch.relu(vals))
        return latents

    def forward(self, x: torch.Tensor):
        pre = self.encoder(x - self.pre_bias) + self.latent_bias
        l0  = (pre > 0).float().sum(-1).mean()

        vals, inds = torch.topk(pre, k=self.k, dim=-1)

        with torch.no_grad():
            tmp = torch.zeros_like(self.stats_last_nonzero)
            tmp.scatter_add_(0, inds.reshape(-1), (vals > 1e-3).to(tmp.dtype).reshape(-1))
            self.stats_last_nonzero = self.stats_last_nonzero * (1 - tmp.clamp(max=1)) + 1

        if self.auxk is not None:
            auxk_vals, auxk_inds = torch.topk(self.auxk_mask_fn(pre.clone()), k=self.auxk, dim=-1)
        else:
            auxk_inds = auxk_vals = None

        vals = torch.relu(vals)
        if auxk_vals is not None:
            auxk_vals = torch.relu(auxk_vals)

        latents = torch.zeros_like(pre)
        latents.scatter_(-1, inds, vals)
        recons = latents @ self.decoder.weight.T + self.pre_bias

        mse_loss = self.mse_scale * self.mse(recons, x)

        if auxk_vals is not None:
            auxk_recons = self.decode_sparse(auxk_inds, auxk_vals)
            auxk_loss   = self.auxk_coef * self.normalized_mse(
                auxk_recons, x - recons.detach() + self.pre_bias.detach()
            ).nan_to_num(0)
        else:
            auxk_loss = 0.0

        return recons, mse_loss + auxk_loss, {
            "inds": inds, "vals": vals,
            "auxk_inds": auxk_inds, "auxk_vals": auxk_vals,
            "l0": l0, "train_recons": mse_loss, "train_maxk_recons": auxk_loss,
        }

    def decode_sparse(self, inds: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
        latents = torch.zeros(inds.shape[0], self.n_dirs, device=inds.device, dtype=vals.dtype)
        latents.scatter_(-1, inds, vals)
        return latents @ self.decoder.weight.T + self.pre_bias

    def mse(self, recons, x):
        return ((recons - x) ** 2).mean()

    def normalized_mse(self, recon, xs):
        xs_mu = xs.mean(dim=0)
        return self.mse(recon, xs) / self.mse(xs_mu.unsqueeze(0).expand_as(xs), xs)


def unit_norm_decoder_(ae):
    norms = ae.decoder.weight.data.norm(dim=0, keepdim=True).clamp(min=1e-8)
    ae.decoder.weight.data = ae.decoder.weight.data / norms


def unit_norm_decoder_grad_adjustment_(ae):
    assert ae.decoder.weight.grad is not None
    ae.decoder.weight.grad += (
        torch.einsum("bn,bn->n", ae.decoder.weight.data, ae.decoder.weight.grad)
        * ae.decoder.weight.data * -1
    )
