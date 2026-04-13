import os
import json
from typing import Optional
import torch
import torch.nn as nn


class CrossCoder(nn.Module):

    def __init__(
        self,
        n_layers             : int            = 3,
        d_model              : int            = 768,
        d_latent             : int            = 6144,
        k                    : int            = 48,
        auxk                 : Optional[int]  = 192,
        dead_steps_threshold : int            = 10_000_000 // 4096,
        auxk_coef            : float          = 1 / 32,
        alpha_spec           : float          = 0.01,
    ):
        super().__init__()
        self.n_layers             = n_layers
        self.d_model              = d_model
        self.d_input              = n_layers * d_model
        self.d_latent             = d_latent
        self.k                    = k
        self.auxk                 = auxk
        self.dead_steps_threshold = dead_steps_threshold
        self.auxk_coef            = auxk_coef
        self.alpha_spec           = alpha_spec
        self.mse_scale            = 1.0

        self.encoder     = nn.Linear(self.d_input, d_latent, bias=False)
        self.pre_bias    = nn.Parameter(torch.zeros(self.d_input))
        self.latent_bias = nn.Parameter(torch.zeros(d_latent))
        self.decoders    = nn.ModuleList([
            nn.Linear(d_latent, d_model, bias=False) for _ in range(n_layers)
        ])
        self.register_buffer("stats_last_nonzero", torch.zeros(d_latent, dtype=torch.long))
        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_uniform_(self.encoder.weight, nonlinearity="relu")
        concat_dec = self.encoder.weight.data.T.clone()
        for l, dec in enumerate(self.decoders):
            dec.weight.data = concat_dec[l * self.d_model : (l + 1) * self.d_model, :].contiguous()
        self.normalise_decoders()

    def normalise_decoders(self):
        with torch.no_grad():
            for dec in self.decoders:
                norms = dec.weight.data.norm(dim=0, keepdim=True).clamp(min=1e-8)
                dec.weight.data.div_(norms)

    def decoder_grad_adjustment(self):
        for dec in self.decoders:
            if dec.weight.grad is not None:
                dec.weight.grad += (
                    torch.einsum("bn,bn->n", dec.weight.data, dec.weight.grad)
                    * dec.weight.data * -1
                )

    def encode_without_topk(self, x_cat):
        return torch.relu(self.encoder(x_cat - self.pre_bias) + self.latent_bias)

    def encode(self, x_cat):
        pre = self.encoder(x_cat - self.pre_bias) + self.latent_bias
        vals, inds = torch.topk(pre, k=self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, inds, torch.relu(vals))
        return z

    def _fvu(self, y_hat, y):
        residual_var = (y_hat - y).pow(2).mean()
        total_var    = (y - y.mean(dim=0, keepdim=True)).pow(2).mean().clamp(min=1e-8)
        return residual_var / total_var

    def _spec_loss(self):
        norms = torch.stack([dec.weight.norm(dim=0) for dec in self.decoders], dim=1)
        probs = norms / norms.sum(dim=1, keepdim=True).clamp(min=1e-8)
        return -(probs * torch.log(probs + 1e-8)).sum(dim=1).mean()

    def forward(self, x_cat):
        pre = self.encoder(x_cat - self.pre_bias) + self.latent_bias
        l0  = (pre > 0).float().sum(-1).mean()
        vals_top, inds_top = torch.topk(pre, k=self.k, dim=-1)

        with torch.no_grad():
            tmp = torch.zeros_like(self.stats_last_nonzero)
            tmp.scatter_add_(0, inds_top.reshape(-1), (vals_top > 1e-3).to(tmp.dtype).reshape(-1))
            self.stats_last_nonzero = self.stats_last_nonzero * (1 - tmp.clamp(max=1)) + 1

        if self.auxk is not None:
            dead_mask = (self.stats_last_nonzero > self.dead_steps_threshold).float()
            auxk_vals, auxk_inds = torch.topk(pre * dead_mask, k=self.auxk, dim=-1)
            auxk_vals = torch.relu(auxk_vals)
        else:
            auxk_inds = auxk_vals = None

        vals_top = torch.relu(vals_top)
        z = torch.zeros_like(pre)
        z.scatter_(-1, inds_top, vals_top)

        recons_layers, fvu_losses = [], []
        for l, dec in enumerate(self.decoders):
            x_l     = x_cat[:, l * self.d_model : (l + 1) * self.d_model]
            pb_l    = self.pre_bias[l * self.d_model : (l + 1) * self.d_model]
            y_hat_l = z @ dec.weight.T + pb_l
            recons_layers.append(y_hat_l)
            fvu_losses.append(self._fvu(y_hat_l, x_l))

        recons_cat    = torch.cat(recons_layers, dim=-1)
        fvu_mean      = torch.stack(fvu_losses).mean()
        fidelity_loss = self.mse_scale * fvu_mean

        if auxk_vals is not None:
            z_aux = torch.zeros_like(pre)
            z_aux.scatter_(-1, auxk_inds, auxk_vals)
            auxk_recons = torch.cat([
                z_aux @ dec.weight.T + self.pre_bias[l*self.d_model:(l+1)*self.d_model]
                for l, dec in enumerate(self.decoders)
            ], dim=-1)
            residual  = x_cat - recons_cat.detach() + self.pre_bias.detach()
            auxk_loss = self.auxk_coef * self._fvu(auxk_recons, residual).nan_to_num(0)
        else:
            auxk_loss = torch.tensor(0.0, device=x_cat.device)

        spec_loss = self.alpha_spec * self._spec_loss() if self.alpha_spec > 0 else torch.tensor(0.0, device=x_cat.device)

        return recons_cat, fidelity_loss + auxk_loss + spec_loss, {
            "l0": l0, "fvu_mean": fvu_mean,
            "fvu_layers": [fv.item() for fv in fvu_losses],
            "auxk_loss": auxk_loss, "spec_loss": spec_loss,
        }

    def save_to_disk(self, path):
        os.makedirs(path, exist_ok=True)
        cfg = dict(n_layers=self.n_layers, d_model=self.d_model, d_latent=self.d_latent,
                   k=self.k, auxk=self.auxk, dead_steps_threshold=self.dead_steps_threshold,
                   auxk_coef=self.auxk_coef, alpha_spec=self.alpha_spec)
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2)
        torch.save({"state_dict": self.state_dict()}, os.path.join(path, "state_dict.pth"))

    @classmethod
    def load_from_disk(cls, path):
        with open(os.path.join(path, "config.json")) as f:
            cfg = json.load(f)
        model = cls(**cfg)
        sd = torch.load(os.path.join(path, "state_dict.pth"), map_location="cpu")["state_dict"]
        model.load_state_dict(sd)
        return model

    @property
    def device(self):
        return next(self.parameters()).device
