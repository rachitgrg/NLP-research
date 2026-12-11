# tests/test_vela_upydnet.py
from __future__ import annotations

import numpy as np
import pytest

from edge_bench.depth_baselines import build_micro_pydnet
from edge_export.grove import GROVE_INPUT_HW
from edge_export.vela_upydnet import export_clean_upydnet_onnx, unletterbox_depth_map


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


def test_export_clean_upydnet_onnx_matches_pytorch(tmp_path):
    import onnxruntime as ort
    import torch

    net = build_micro_pydnet().eval()
    pt_path = tmp_path / "model.pt"
    onnx_path = tmp_path / "upydnet.onnx"
    torch.save(net.state_dict(), pt_path)
    export_clean_upydnet_onnx(pt_path, onnx_path)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).random((1, 3, *GROVE_INPUT_HW), dtype=np.float32)
    with torch.no_grad():
        y_pt = net(torch.from_numpy(x)).numpy()
    y_onnx = sess.run(None, {"images": x})[0][:, 0]
    assert y_onnx.shape == y_pt.shape
    assert np.allclose(y_onnx, y_pt, atol=1e-4)
