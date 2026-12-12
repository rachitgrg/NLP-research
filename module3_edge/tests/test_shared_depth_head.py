# tests/test_shared_depth_head.py
# Unit tests for P5 SharedNeckDepthHead architecture, ONNX export, and joint r4a+depth export.
from __future__ import annotations

import pytest
import torch

from edge_bench import shared_depth_head as P5


def test_shared_depth_head_shapes_and_positive_bounds():
    head = P5.build_shared_depth_head(64, 128).eval()
    p3 = torch.randn(2, 64, 32, 40)
    p4 = torch.randn(2, 128, 16, 20)
    with torch.no_grad():
        y = head(p3, p4)
    assert y.shape == (2, 1, 128, 160)
    assert float(y.min()) > 0.19 and float(y.max()) < 12.5


def test_export_head_onnx(tmp_path):
    onnx = pytest.importorskip("onnx")
    head = P5.build_shared_depth_head(64, 128).eval()
    out = tmp_path / "head.onnx"
    P5.export_head_onnx(head, 64, 128, out)
    assert out.is_file()
    m = onnx.load(str(out))
    onnx.checker.check_model(m)
    assert [i.name for i in m.graph.input] == ["feat_p3", "feat_p4"]
    assert [o.name for o in m.graph.output] == ["depth"]


@pytest.mark.skipif(not P5.DEFAULT_R4A.is_file(), reason="r4a best.pt not present")
def test_joint_r4a_depth_onnx(tmp_path):
    onnx = pytest.importorskip("onnx")
    head = P5.build_shared_depth_head(64, 128).eval()
    out = tmp_path / "joint.onnx"
    info = P5.export_joint_r4a_depth_onnx(P5.DEFAULT_R4A, head, out)
    assert out.is_file()
    assert info["outputs"]["depth"] == [1, 1, 128, 160]
    m = onnx.load(str(out))
    onnx.checker.check_model(m)
