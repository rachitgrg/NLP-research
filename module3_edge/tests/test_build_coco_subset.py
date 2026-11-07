# tests/test_build_coco_subset.py
# Module 3 – 49-class subset builder on a tiny fake COCO annotation.

from __future__ import annotations

import pytest

from edge_training import build_coco_subset as b

CATS = [{"id": 1, "name": "person"}, {"id": 3, "name": "car"}, {"id": 44, "name": "bottle"}]
INDEX = {"person": 0, "bottle": 8}


def _coco():
    return {
        "categories": CATS,
        "images": [
            {"id": 10, "file_name": "a.jpg", "width": 100, "height": 50},
            {"id": 11, "file_name": "b.jpg", "width": 200, "height": 100},   # only a car → background
            {"id": 12, "file_name": "c.jpg", "width": 100, "height": 100},   # only skipped boxes
        ],
        "annotations": [
            {"image_id": 10, "category_id": 1, "bbox": [10, 5, 20, 10], "iscrowd": 0},
            {"image_id": 10, "category_id": 44, "bbox": [90, 40, 20, 20], "iscrowd": 0},   # clipped to 10 × 10
            {"image_id": 11, "category_id": 3, "bbox": [0, 0, 50, 50], "iscrowd": 0},     # not in the 49
            {"image_id": 12, "category_id": 1, "bbox": [0, 0, 50, 50], "iscrowd": 1},     # crowd
            {"image_id": 12, "category_id": 44, "bbox": [5, 5, 1, 30], "iscrowd": 0},     # 1 px wide
        ],
    }


def test_yolo_line_normalised_6_decimals():
    assert b.yolo_line(8, (90, 40, 100, 50), 100, 50) == "8 0.950000 0.900000 0.100000 0.200000"


def test_train_keeps_only_images_with_boxes():
    labels, stats = b.build_labels(_coco(), keep_background=False, class_index=INDEX)
    assert labels == {"a.jpg": ["0 0.200000 0.200000 0.200000 0.200000", "8 0.950000 0.900000 0.100000 0.200000"]}
    assert stats["images"] == 1 and stats["boxes"] == 2 and stats["image_ids"] == [10]
    assert stats["skipped_annotations"] == {"class_not_in_edge49": 1, "iscrowd": 1, "box_le_1px": 1}
    assert stats["per_class"]["bottle"] == {"boxes": 1, "images": 1}


def test_val_keeps_background_images():
    labels, stats = b.build_labels(_coco(), keep_background=True, class_index=INDEX)
    assert set(labels) == {"a.jpg", "b.jpg", "c.jpg"}
    assert labels["b.jpg"] == [] and labels["c.jpg"] == []
    assert stats["background_images"] == 2 and stats["images_with_boxes"] == 1


def test_overlap_check():
    b.check_no_overlap([1, 2], [3])
    with pytest.raises(AssertionError):
        b.check_no_overlap([1, 2], [2, 3])


def test_refuses_non_empty_output(tmp_path):
    b.ensure_empty(tmp_path / "missing", force=False)
    (tmp_path / "x.txt").write_text("x")
    with pytest.raises(SystemExit):
        b.ensure_empty(tmp_path, force=False)
    b.ensure_empty(tmp_path, force=True)


def test_write_split_links_images_and_writes_labels(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.jpg").write_bytes(b"jpg")
    (src / "b.jpg").write_bytes(b"jpg")
    out = tmp_path / "out"
    counts = b.write_split(out, "val", src, {"a.jpg": ["0 0.5 0.5 0.1 0.1"], "b.jpg": []})
    assert counts == {"linked": 2}
    assert (out / "images" / "val" / "a.jpg").read_bytes() == b"jpg"
    assert (out / "labels" / "val" / "a.txt").read_text() == "0 0.5 0.5 0.1 0.1\n"
    assert (out / "labels" / "val" / "b.txt").read_text() == ""
    assert (out / "val.txt").read_text() == "./images/val/a.jpg\n./images/val/b.jpg\n"
