# tests/test_vela_upydnet.py
from __future__ import annotations

import numpy as np
import pytest

from edge_export.grove import GROVE_INPUT_HW
from edge_export.vela_upydnet import unletterbox_depth_map


def test_unletterbox_depth_map_preserves_shape_and_constant():
    pred = np.full((GROVE_INPUT_HW[0] // 2, GROVE_INPUT_HW[1] // 2), 2.5, dtype=np.float32)
    out = unletterbox_depth_map(pred[None], (480, 640))
    assert out.shape == (480, 640)
    assert out.dtype == np.float32
    assert float(out.min()) == pytest.approx(2.5, abs=1e-4)
    assert float(out.max()) == pytest.approx(2.5, abs=1e-4)


def test_unletterbox_depth_map_rejects_bad_dims():
    with pytest.raises(ValueError):
        unletterbox_depth_map(np.zeros((2, 4, 4), dtype=np.float32), (10, 10))
