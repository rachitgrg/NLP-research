# edge_distance/feature_head.py
# ─────────────────────────────────────────────────────────────
# Module 3 – feature-aware distance head (distance-head milestone, EXP-20).
#
#   distance = best_prior × exp(head([17 box features, pooled detector
#                                     features]))
#
# Same formulation, loss and training rules as the M5 model
# (model.py / train_distance.py): L1 on log distance, Adam lr 1e-3,
# weight decay 1e-4, batch 256, ≤ 300 epochs, early stop after 30 epochs
# without a better val loss (best weights kept), seed 0, output layer
# starts at zero (an untrained head returns the pinhole prior).  Only the
# input differs: the detector's own image evidence is added, so the
# comparison "geometry only (M5) vs geometry + image features" isolates
# what the features add.  The close-range guard (apply_guard) is applied
# on top exactly as in M5.
#
# Inputs are standardised inside the module (buffers saved with the
# weights); on the board the standardisation runs on the CPU in float and
# only the layers are int8 (as for the M5 MLP, EXP-16).
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class FeatureDistanceHead(nn.Module):
    def __init__(self, n_geom: int, n_feat: int, hidden: int = 32, feat_proj: int = 16):
        """n_geom box features + n_feat pooled detector features; the image features are first
        projected to feat_proj values so they cannot swamp the 17 geometric ones."""
        super().__init__()
        self.n_geom, self.n_feat = n_geom, n_feat
        self.proj = nn.Sequential(nn.Linear(n_feat, feat_proj), nn.ReLU())
        self.net = nn.Sequential(nn.Linear(n_geom + feat_proj, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("mean", torch.zeros(n_geom + n_feat))
        self.register_buffer("std", torch.ones(n_geom + n_feat))

    def set_normalisation(self, x: np.ndarray) -> None:
        std = x.std(axis=0)
        std[std < 1e-6] = 1.0
        self.mean.copy_(torch.as_tensor(x.mean(axis=0), dtype=torch.float32))
        self.std.copy_(torch.as_tensor(std, dtype=torch.float32))

    def forward_standardised(self, z: torch.Tensor) -> torch.Tensor:
        """Log correction from already standardised inputs (the part exported to the board)."""
        g, f = z[:, :self.n_geom], z[:, self.n_geom:]
        return self.net(torch.cat([g, self.proj(f)], 1)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_standardised((x - self.mean) / self.std)

    @torch.no_grad()
    def predict(self, x: np.ndarray, prior: np.ndarray) -> np.ndarray:
        self.eval()
        corr = self(torch.as_tensor(x, dtype=torch.float32)).numpy()
        return np.asarray(prior) * np.exp(corr)


class StandardisedHead(nn.Module):
    """Export wrapper: standardised input → log correction (the board does the standardisation)."""

    def __init__(self, head: FeatureDistanceHead):
        super().__init__()
        self.head = head

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.head.forward_standardised(z)


def train_head(model: nn.Module, x_tr: np.ndarray, t_tr: np.ndarray, x_va: np.ndarray, t_va: np.ndarray,
               lr: float = 1e-3, weight_decay: float = 1e-4, batch: int = 256, max_epochs: int = 300,
               patience: int = 30, seed: int = 0, verbose: bool = False, feature_noise_std: float = 0.0):
    """Train on targets t = log(true) − log(prior); returns (model with the best val weights, history)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.set_normalisation(x_tr)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    xt, tt = torch.as_tensor(x_tr, dtype=torch.float32), torch.as_tensor(t_tr, dtype=torch.float32)
    xv, tv = torch.as_tensor(x_va, dtype=torch.float32), torch.as_tensor(t_va, dtype=torch.float32)
    best, best_state, since, hist = float("inf"), None, 0, []
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.as_tensor(rng.permutation(len(tt)))
        total = 0.0
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            xb = xt[idx]
            if feature_noise_std > 0.0 and hasattr(model, "n_geom") and xb.shape[1] > model.n_geom:
                xb = xb.clone()
                xb[:, model.n_geom:] += torch.randn_like(xb[:, model.n_geom:]) * (model.std[model.n_geom:] * feature_noise_std)
            loss = (model(xb) - tt[idx]).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            vloss = float((model(xv) - tv).abs().mean())
        hist.append({"epoch": ep, "train_l1_log": total / len(tt), "val_l1_log": vloss})
        if verbose and (ep % 25 == 0 or ep == 1):
            print(f"  epoch {ep:3d}  train {total / len(tt):.4f}  val {vloss:.4f}", flush=True)
        if vloss < best - 1e-6:
            best, since = vloss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= patience:
                break
    model.load_state_dict(best_state)
    return model, hist


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
