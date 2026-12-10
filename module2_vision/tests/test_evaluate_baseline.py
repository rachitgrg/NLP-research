# tests/test_evaluate_baseline.py
# ─────────────────────────────────────────────────────────────
# Module 2 – COCO val2017 → YOLO label conversion used by the
# clean detector baseline (training/evaluate_baseline.py, R2).
# No images, models or downloads: a tiny fake annotation file.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "training" / "evaluate_baseline.py"
_spec = importlib.util.spec_from_file_location("evaluate_baseline", _PATH)
evaluate_baseline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluate_baseline)


def _coco():
    return {
        "categories": [{"id": 44, "name": "bottle"}, {"id": 1, "name": "person"}, {"id": 85, "name": "clock"}],
        "images": [
            {"id": 1, "file_name": "a.jpg", "width": 200, "height": 100},
            {"id": 2, "file_name": "b.jpg", "width": 100, "height": 100},
        ],
        "annotations": [
            {"image_id": 1, "category_id": 44, "bbox": [50, 25, 100, 50], "iscrowd": 0},
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "iscrowd": 1},   # crowd: dropped
            {"image_id": 1, "category_id": 85, "bbox": [0, 0, 10, 10], "iscrowd": 0},  # not a target class
            {"image_id": 1, "category_id": 1, "bbox": [5, 5, 0, 10], "iscrowd": 0},    # no area: dropped
        ],
    }


def test_box_is_centred_and_normalised():
    assert evaluate_baseline.coco_box_to_yolo([50, 25, 100, 50], 200, 100) == pytest.approx((0.5, 0.5, 0.5, 0.5))


def test_box_is_clipped_to_the_image():
    cx, cy, w, h = evaluate_baseline.coco_box_to_yolo([-10, 90, 30, 20], 100, 100)
    assert (cx, cy, w, h) == pytest.approx((0.1, 0.95, 0.2, 0.1))


def test_labels_keep_target_classes_and_background_images():
    lines, counts = evaluate_baseline.build_label_lines(_coco(), {"person": 0, "bottle": 5})
    assert lines["a.jpg"] == ["5 0.500000 0.500000 0.500000 0.500000"]
    assert lines["b.jpg"] == []          # background image kept
    assert counts == {"bottle": 1}


def test_same_boxes_in_both_index_spaces():
    l15, _ = evaluate_baseline.build_label_lines(_coco(), {"person": 0, "bottle": 5})
    l80, _ = evaluate_baseline.build_label_lines(_coco(), {"person": 0, "bottle": 39})
    assert [s.split()[1:] for s in l15["a.jpg"]] == [s.split()[1:] for s in l80["a.jpg"]]
    assert l80["a.jpg"][0].startswith("39 ")


def test_target_classes_match_training():
    yaml = (_PATH.parent / "dataset.yaml").read_text(encoding="utf-8")
    names = [line.split(":", 1)[1].strip() for line in yaml.splitlines() if line.startswith("  ") and ":" in line]
    assert names == evaluate_baseline.TARGET_CLASSES
