# edge_distance/model.py
# ─────────────────────────────────────────────────────────────
# Module 3 – learned distance correction (WORK.md M5 step 3).
#
#   distance = best_prior × exp(MLP(standardised features))
#
# MLP: 17 → 32 → 32 → 1, ReLU.  The feature mean / std of the training
# rows are buffers of the module, so they are saved with the weights.
# The output layer starts at zero, so an untrained model returns the
# prior (correction 1.0).
#
# Close-range guard (user decision 2026-11-08, CLOSE_RANGE_* in
# edge_config): NYU-Edge v1 has no training data below about 0.72 m, so
# when the prior is below the guard distance the correction is not
# trusted:
#   "prior": prior alone below the guard
#   "blend": prior at/below CLOSE_RANGE_LOW_M, then a linear blend (in log
#            space) to the model's distance at the guard; above the
#            guard the model alone
#   "none":  the model everywhere
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from edge_config.config import CLOSE_RANGE_GUARD_M, CLOSE_RANGE_LOW_M
from edge_distance.features import FEATURE_NAMES


class DistanceMLP(nn.Module):
    def __init__(self, n_in: int = len(FEATURE_NAMES), hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("mean", torch.zeros(n_in))
        self.register_buffer("std", torch.ones(n_in))

    def set_normalisation(self, x: np.ndarray) -> None:
        std = x.std(axis=0)
        std[std < 1e-6] = 1.0                      # constant columns (e.g. confidence 1.0) pass through
        self.mean.copy_(torch.as_tensor(x.mean(axis=0), dtype=torch.float32))
        self.std.copy_(torch.as_tensor(std, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Log correction (N,)."""
        return self.net((x - self.mean) / self.std).squeeze(-1)

    @torch.no_grad()
    def predict(self, feats: np.ndarray, prior: np.ndarray) -> np.ndarray:
        self.eval()
        corr = self(torch.as_tensor(feats, dtype=torch.float32)).numpy()
        return np.asarray(prior) * np.exp(corr)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def apply_guard(prior: np.ndarray, model_d: np.ndarray, mode: str, guard_m: float = CLOSE_RANGE_GUARD_M,
                low_m: float = CLOSE_RANGE_LOW_M) -> np.ndarray:
    """Distance after the close-range guard (see header)."""
    prior, model_d = np.asarray(prior, dtype=float), np.asarray(model_d, dtype=float)
    if mode == "none":
        return model_d
    if mode == "prior":
        return np.where(prior < guard_m, prior, model_d)
    if mode == "blend":
        if not low_m < guard_m:
            raise ValueError("CLOSE_RANGE_LOW_M must be below CLOSE_RANGE_GUARD_M")
        w = np.clip((prior - low_m) / (guard_m - low_m), 0.0, 1.0)       # 0 → prior, 1 → model
        return np.exp((1 - w) * np.log(prior) + w * np.log(model_d))
    raise ValueError(f"unknown guard mode {mode!r}")
