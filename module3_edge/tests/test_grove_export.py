# tests/test_grove_export.py
# Module 3 – M7 Grove export helpers (EXP-16): letterbox maths and its
# inverse, int8 quantise/dequantise, raw per-level decoding (Ultralytics'
# anchor rule) and NMS, the exact Concat→Conv rewrite, Vela summary /
# console parsing, and the exported-model specs read from a manifest.  No
# TensorFlow, onnx2tf or Vela needed (those run only in .venv-chip).

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from edge_bench import evaluate_detectors as ev
from edge_export import grove as G


def test_letterbox_shape_and_inverse():
    img = np.zeros((480, 640, 3), np.uint8)
    img[100:200, 300:400] = 255
    x = G.letterbox(img)
    assert x.shape == (256, 320, 3) and x.dtype == np.float32 and 0.0 <= x.min() and x.max() <= 1.0
    # 640×480 → ratio 0.5 → 320×240, 8 px grey bands top and bottom
    assert np.allclose(x[0, 0], 114 / 255) and np.allclose(x[80, 175], 1.0) and np.allclose(x[120, 175], 0.0)
    back = G.unletterbox_xyxy(np.array([[150.0, 58.0, 200.0, 108.0]]), (256, 320), (480, 640))
    assert np.allclose(back, [[300, 100, 400, 200]])


def test_unletterbox_clips_to_image():
    b = G.unletterbox_xyxy(np.array([[-10.0, -10.0, 400.0, 300.0]]), (256, 320), (480, 640))
    assert b.min() >= 0 and b[0, 2] <= 640 and b[0, 3] <= 480


def test_quantize_roundtrip_and_saturation():
    x = np.array([0.0, 0.5, 1.0, 5.0], np.float32)
    q = G.quantize(x, 1 / 255, -128)
    assert q.dtype == np.int8 and q[0] == -128 and q[-1] == 127
    assert np.allclose(G.dequantize(q, 1 / 255, -128)[:3], x[:3], atol=1 / 255)


def test_decode_levels_matches_ultralytics_rule():
    hw, nc = (256, 320), 3
    shapes = G.level_shapes(hw)
    assert shapes == [(32, 40), (16, 20), (8, 10)]
    boxes = [np.zeros((1, 4, h, w), np.float32) for h, w in shapes]
    logits = [np.full((1, nc, h, w), -20.0, np.float32) for h, w in shapes]
    boxes[1][0, :, 3, 5] = [1.0, 2.0, 3.0, 1.0]          # stride 16, anchor centre (5.5, 3.5) grid units
    logits[1][0, 2, 3, 5] = 3.0
    raw = G.decode_levels(boxes, logits)
    assert raw.shape == (1, 4 + nc, sum(h * w for h, w in shapes))
    k = 32 * 40 + 3 * 20 + 5                              # level order, then row-major
    x1, y1, x2, y2 = (5.5 - 1) * 16, (3.5 - 2) * 16, (5.5 + 3) * 16, (3.5 + 1) * 16
    assert np.allclose(raw[0, :4, k], [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
    assert raw[0, 4 + 2, k] == pytest.approx(1 / (1 + np.exp(-3.0)))
    dets = G.decode(raw, conf=0.25, iou=0.7, max_det=300)
    assert len(dets) == 1 and int(dets[0, 5]) == 2 and np.allclose(dets[0, :4], [x1, y1, x2, y2])


def test_decode_nms_removes_duplicate():
    raw = np.zeros((1, 7, 2), np.float32)
    raw[0, :4, 0] = raw[0, :4, 1] = [160, 128, 80, 64]
    raw[0, 6, 0], raw[0, 6, 1] = 0.9, 0.6
    dets = G.decode(raw, conf=0.001, iou=0.7, max_det=300)
    assert len(dets) == 1 and dets[0, 4] == pytest.approx(0.9)
    assert np.allclose(dets[0, :4], [120, 96, 200, 160])


def test_split_concat_conv_is_exact():
    import onnx
    import onnxruntime as ort
    from onnx import helper, numpy_helper

    rng = np.random.default_rng(0)
    w = rng.normal(size=(5, 7, 1, 1)).astype(np.float32)
    b = rng.normal(size=5).astype(np.float32)
    g = helper.make_graph(
        [helper.make_node("Relu", ["a"], ["ra"]), helper.make_node("Relu", ["c"], ["rc"]),
         helper.make_node("Concat", ["ra", "rc"], ["cat"], axis=1),
         helper.make_node("Conv", ["cat", "w", "b"], ["y"], kernel_shape=[1, 1])],
        "g", [helper.make_tensor_value_info("a", onnx.TensorProto.FLOAT, [1, 3, 4, 5]),
              helper.make_tensor_value_info("c", onnx.TensorProto.FLOAT, [1, 4, 4, 5])],
        [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 5, 4, 5])],
        [numpy_helper.from_array(w, "w"), numpy_helper.from_array(b, "b")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
    feeds = {"a": rng.normal(size=(1, 3, 4, 5)).astype(np.float32), "c": rng.normal(size=(1, 4, 4, 5)).astype(np.float32)}
    ref = ort.InferenceSession(m.SerializeToString()).run(None, feeds)[0]
    m2, n = G.split_concat_conv(m)
    assert n == 1 and "Concat" not in {x.op_type for x in m2.graph.node}
    out = ort.InferenceSession(m2.SerializeToString()).run(None, feeds)[0]
    assert np.allclose(out, ref, atol=1e-5)


def test_parse_vela_summary_and_operators(tmp_path):
    cols = {"accelerator_configuration": "Ethos_U55_64", "sram_memory_used": "641.39", "off_chip_flash_memory_used": "673.25",
            "inference_time": "0.0438", "inferences_per_second": "22.8", "cycles_total": "17530539",
            "cycles_off_chip_flash_access": "3491520", "nn_macs": "152858320", "total_original_weights": "600000",
            "total_npu_encoded_weights": "650000"}
    p = tmp_path / "s.csv"
    p.write_text(",".join(cols) + "\n" + ",".join(cols.values()) + "\n", encoding="utf-8")
    s = G.parse_vela_summary(p)
    assert s["sram_kib"] == pytest.approx(641.39) and s["inference_ms"] == pytest.approx(43.8)
    ops = G.parse_vela_operators("CPU operators = 0 (0.0%)\nNPU operators = 641 (100.0%)\n")
    assert ops == {"npu_ops": 641, "cpu_ops": 0}
    assert G.parse_vela_operators("nothing") == {"npu_ops": None, "cpu_ops": None}


def test_export_specs_from_manifest(tmp_path):
    man = {"input_hw": [256, 320], "models": {
        "pico_r3": {"names": ["person", "cup"], "files": {v: {"path": f"x/{v}.bin"} for v in ev.EXPORT_VARIANTS}},
        "distance": {"files": {}}}}
    (tmp_path / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    specs = ev.export_specs(tmp_path)
    assert set(specs) == {f"grove_pico_r3_{v}" for v in ev.EXPORT_VARIANTS}
    s = specs["grove_pico_r3_tflite_int8"]
    assert s["kind"] == "exported" and s["hw"] == (256, 320) and s["names"] == ["person", "cup"]
    assert ev.export_specs(None) == {}
    assert "grove_pico_r3_onnx_fp32" in ev.model_specs(None, tmp_path)


def test_r4a_spec_optional(tmp_path):
    assert "r4a_320" not in ev.model_specs(None)
    w = tmp_path / "best.pt"
    w.write_bytes(b"pt")
    specs = ev.model_specs(None, r4a=w)
    assert specs["r4a_320"] == {"kind": "ultralytics", "path": w, "imgsz": 320, "label_sets": ["edge49", "phase1_15"]}


def test_resolve_manifest_path_and_find_feature_detector(tmp_path):
    from edge_export import distance_int8 as DI

    p = G.resolve_manifest_path(tmp_path, r"edge_export\out\run\model.tflite")
    assert p == tmp_path / "edge_export" / "out" / "run" / "model.tflite"
    man = {"models": {"r4a": {"names": ["bottle"], "with_features": True}, "pico": {"names": ["bottle"], "with_features": False}}}
    assert DI._find_feature_detector(man, None, None)[0] == "r4a"
    assert DI._find_feature_detector({"models": {}}, man, "r4a")[0] == "r4a"
    assert DI._find_feature_detector({"models": {"pico": {"names": ["bottle"], "with_features": False}}}, None, None) is None
