# tests/test_detector_bench.py
# Module 3 – M6 detector comparison: exact name mapping (no guessing),
# our matching and IoU equal to Ultralytics' own, AP on hand-made cases,
# label reading, the letterbox shape used for FLOPs, detection-rate tables,
# and both torchvision wrappers built without downloading weights.

from __future__ import annotations

import numpy as np
import pytest
import torch

from edge_bench import detection_distance as dd
from edge_bench import evaluate_detectors as ev
from edge_bench import plot_tradeoff as pt
from edge_bench.profile_models import letterbox_shape
from edge_detectors.wrappers import TorchvisionDetector, name_map


def test_name_map_exact_and_refuses_missing():
    assert name_map(["cat", "cup", "dog"], ["cup", "dog"]) == {1: 0, 2: 1}
    with pytest.raises(ValueError):
        name_map(["cat", "mug"], ["cup"])                        # no guessed mapping


def test_iou_and_matching_equal_ultralytics():
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.utils.metrics import box_iou as ul_iou

    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 300, (40, 2))
    wh = rng.uniform(5, 80, (40, 2))
    boxes = np.hstack([xy, xy + wh])
    lab, pred = boxes[:15], boxes[15:] + rng.normal(0, 4, (25, 4))
    ours = ev.box_iou(lab, pred)
    ref = ul_iou(torch.tensor(lab), torch.tensor(pred)).numpy()
    assert ours == pytest.approx(ref, abs=1e-5)
    lc, pc = rng.integers(0, 3, 15), rng.integers(0, 3, 25)
    v = DetectionValidator()
    v.iouv = torch.linspace(0.5, 0.95, 10)
    ref_m = v.match_predictions(torch.tensor(pc), torch.tensor(lc), torch.tensor(ref)).cpu().numpy()
    assert (ev.match_predictions(pc, lc, ours) == ref_m).all()


def _lab(cls, boxes):
    return np.array(cls, int), np.array(boxes, float).reshape(-1, 4)


def test_score_perfect_and_missed():
    labels = {"a": _lab([0, 1], [[0, 0, 10, 10], [20, 20, 40, 40]]), "b": _lab([], [])}
    perfect = {"a": [{"class_name": "cup", "confidence": 0.9, "bbox": [0, 0, 10, 10]},
                     {"class_name": "bottle", "confidence": 0.8, "bbox": [20, 20, 40, 40]}]}
    o, pc = ev.score(perfect, labels, ("cup", "bottle"))
    assert o["map50"] == pytest.approx(0.995, abs=0.01) and o["map50_95"] == pytest.approx(0.995, abs=0.01)
    assert o["precision_at_0.25"] == 1.0 and o["recall_at_0.25"] == 1.0
    low = {"a": [{"class_name": "cup", "confidence": 0.1, "bbox": [0, 0, 10, 10]}]}     # found, below 0.25
    o2, pc2 = ev.score(low, labels, ("cup", "bottle"))
    assert o2["recall_at_0.25"] == 0.0 and o2["map50"] == pytest.approx(0.4975, abs=0.01)   # cup 0.995, bottle 0
    assert {r["class_name"]: r["labels"] for r in pc2} == {"cup": 1, "bottle": 1}


def test_score_ignores_classes_outside_the_label_set():
    labels = {"a": _lab([0], [[0, 0, 10, 10]])}
    preds = {"a": [{"class_name": "cup", "confidence": 0.9, "bbox": [0, 0, 10, 10]},
                   {"class_name": "remote", "confidence": 0.99, "bbox": [50, 50, 60, 60]}]}
    o, _ = ev.score(preds, labels, ("cup",))
    assert o["precision_at_0.25"] == 1.0


def test_read_labels(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("3 0.5 0.5 0.2 0.4\n")
    c, b = ev.read_labels(f, 100, 50)
    assert list(c) == [3] and b[0] == pytest.approx([40, 15, 60, 35])
    assert ev.read_labels(tmp_path / "missing.txt", 10, 10)[0].size == 0


def test_letterbox_shape_for_a_640x480_frame():
    assert letterbox_shape(640) == (480, 640)
    assert letterbox_shape(320) == (256, 320)                   # 240 → 256 (stride 32)
    assert letterbox_shape(224) == (192, 224)                   # 168 → 192


def test_rate_table_and_near_rate():
    insts = {"1": [{"box": [0, 0, 10, 10], "edge_class": "cup", "distance": 1.0},
                   {"box": [20, 0, 30, 10], "edge_class": "cup", "distance": 3.0}]}
    dets = {"1": [{"class_name": "cup", "confidence": 0.9, "bbox": [0, 0, 10, 10]}]}
    rows = dd.rate_table("m", insts, dets)
    assert {(r["band"], r["instances"], r["detected"]) for r in rows} == {("0.75-1.25", 1, 1), ("2-5", 1, 0)}
    assert dd.near_rate(rows, "m") == 1.0                        # only the 1.0 m instance is ≤ 2 m


def test_plot_inputs():
    det = [{"model": "a", "label_set": "edge49", "map50_95": "0.2"}, {"model": "a", "label_set": "phase1_15",
                                                                      "map50_95": "0.3"},
           {"model": "b", "label_set": "edge49", "map50_95": "0.1"}]
    prof = [{"model": "a", "gflops": "1.5", "params": "1000"}]
    assert pt.tradeoff_points(det, prof) == [{"model": "a", "gflops": 1.5, "params": 1000, "map50_95": 0.2}]
    rates = pt.band_rates([{"model": "a", "band": "2-5", "detected": "1", "instances": "4"},
                           {"model": "a", "band": "2-5", "detected": "1", "instances": "0"}])
    assert rates == {"a": {"2-5": 0.5}}


@pytest.mark.parametrize("name", ["ssdlite320", "frcnn_mnv3_320"])
def test_torchvision_wrapper_builds_without_download(name, no_network):
    det = TorchvisionDetector(name, pretrained=False)            # random weights, nothing fetched
    assert len(det.map) == 49
    out = det.detect(np.zeros((120, 160, 3), np.uint8))
    assert isinstance(out, list)


def test_torchvision_refuses_download_when_offline(tmp_path, monkeypatch, no_network):
    from edge_detectors import wrappers as w

    monkeypatch.setenv("TORCH_HOME", str(tmp_path))               # empty cache
    monkeypatch.setattr(w, "OFFLINE_MODE", True)
    with pytest.raises(SystemExit, match="approval"):
        TorchvisionDetector("ssdlite320")
