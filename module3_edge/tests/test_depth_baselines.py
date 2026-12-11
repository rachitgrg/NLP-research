# tests/test_depth_baselines.py
# Unit tests for Task 3 monocular depth baselines (depth_baselines.py).
from __future__ import annotations

import numpy as np
import pytest
import torch

from edge_bench.depth_baselines import build_micro_pydnet, letterbox_depth, pool_depth_box, score_depth_maps
from edge_export.grove import GROVE_INPUT_HW


def test_pool_depth_box_full_and_center50():
    dmap = np.full((100, 100), 5.0, np.float32)
    dmap[35:65, 35:65] = 1.5                                 # center object at 1.5 m, surround at 5.0 m
    box = np.array([20.0, 20.0, 80.0, 80.0])                 # 60x60 box: outer border is 5.0 m, center 30x30 is 1.5 m
    assert pool_depth_box(dmap, box, crop_frac=0.5) == pytest.approx(1.5)
    assert pool_depth_box(dmap, box, crop_frac=1.0) > 1.5


def test_micro_pydnet_forward_and_letterbox_depth():
    m = build_micro_pydnet().eval()
    n_p = sum(p.numel() for p in m.parameters())
    assert 50_000 < n_p < 250_000
    x = torch.zeros(2, 3, *GROVE_INPUT_HW)
    with torch.no_grad():
        out = m(x)
    assert out.shape == (2, GROVE_INPUT_HW[0] // 2, GROVE_INPUT_HW[1] // 2)
    assert torch.all(out > 0.0)
    ld = letterbox_depth(np.ones((480, 640), np.float32))
    assert ld.shape == GROVE_INPUT_HW and ld[0, 0] == 0.0 and ld[128, 160] == pytest.approx(1.0)


def test_score_depth_maps_computes_metrics():
    maps = {"nyu:1": np.full((100, 100), 1.0, np.float32)}
    rows = {"box": np.array([[20.0, 20.0, 60.0, 60.0], [30.0, 30.0, 70.0, 70.0]]),
            "distance": np.array([1.0, 2.0])}
    res = score_depth_maps(rows, ["nyu:1", "nyu:1"], maps, clusters=None, crop_frac=0.5)
    assert res["n"] == 2 and res["mae_m"] == pytest.approx(0.5)
