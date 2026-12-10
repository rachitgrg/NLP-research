# tests/test_build_coco_run3.py
# Module 3 – run-3 training set (train2014 + val2014 − val2017) on tiny
# fake COCO annotations; the run-3 model config; data yaml and trainer
# options for run 3.

from __future__ import annotations

import pytest

from edge_training import build_coco_run3 as r3
from edge_training import build_coco_subset as b
from edge_training import make_data_yaml as mdy
from edge_training import train_pico

CATS = [{"id": 1, "name": "person"}, {"id": 44, "name": "bottle"}]


def _coco(prefix: str, ids: list[int]) -> dict:
    return {"categories": CATS,
            "images": [{"id": i, "file_name": f"{prefix}_{i}.jpg", "width": 100, "height": 100} for i in ids],
            "annotations": [{"image_id": i, "category_id": 44, "bbox": [10, 10, 20, 20], "iscrowd": 0}
                            for i in ids]}


def test_merge_drops_val2017_ids_and_keeps_sources(tmp_path):
    t, v = tmp_path / "train2014", tmp_path / "val2014"
    labels, sources, rep = r3.merge([("train2014", _coco("COCO_train2014", [1, 2]), t),
                                     ("val2014_minus_val2017", _coco("COCO_val2014", [3, 4, 5]), v)], {4})
    assert sorted(labels) == ["COCO_train2014_1.jpg", "COCO_train2014_2.jpg", "COCO_val2014_3.jpg",
                              "COCO_val2014_5.jpg"]
    assert sources["COCO_val2014_5.jpg"] == v and sources["COCO_train2014_1.jpg"] == t
    assert rep["parts"]["val2014_minus_val2017"]["dropped_excluded_ids"] == 1
    assert rep["total"]["images"] == 4 and rep["total"]["boxes"] == 4
    assert rep["total"]["per_class"]["bottle"] == {"boxes": 4, "images": 4}
    assert 4 not in rep["image_ids"]


def test_merge_refuses_an_id_in_two_parts(tmp_path):
    with pytest.raises(AssertionError):
        r3.merge([("a", _coco("A", [1, 2]), tmp_path), ("b", _coco("B", [2]), tmp_path)], set())


def test_write_split_links_from_a_folder_per_file(tmp_path):
    t, v = tmp_path / "t", tmp_path / "v"
    t.mkdir()
    v.mkdir()
    (t / "x.jpg").write_bytes(b"1")
    (v / "y.jpg").write_bytes(b"2")
    out = tmp_path / "out"
    io = b.write_split(out, "train", {"x.jpg": t, "y.jpg": v}, {"x.jpg": ["0 0.5 0.5 0.1 0.1"], "y.jpg": ["1 0.5 0.5 0.1 0.1"]})
    assert io.get("linked", 0) + io.get("copied", 0) == 2
    assert (out / "images" / "train" / "y.jpg").read_bytes() == b"2"
    assert (out / "labels" / "train" / "y.txt").read_text().startswith("1 ")


def test_data_yaml_run3_train_path(tmp_path):
    text = mdy.data_yaml_text(tmp_path, train_rel=mdy.TRAIN_REL_RUN3)
    assert "train: yolo_coco2017train_edge49/images/train" in text
    assert "val: yolo_val2017_edge49/images/val" in text           # validation set unchanged
    assert "train: yolo_coco2014_edge49/images/train" in mdy.data_yaml_text(tmp_path)


def test_run3_config_is_candidate_b(no_network):
    size = train_pico.model_size(224, "pico_a_r3")
    train_pico.check_size(size, "pico_a_r3")
    assert size["params"] == 709_492
    with pytest.raises(SystemExit):
        train_pico.check_size(size, "pico_a")                      # B is not the runs-1/2 model
    from edge_training import profile_candidates as pc
    assert pc.profile(pc.candidate_cfg(0.33, 0.125, 1024, None), (256, 320))["params_deploy"] == 635_341


def test_build_report_patterns_do_not_mix(tmp_path, monkeypatch):
    d = tmp_path / "edge_training"
    d.mkdir()
    for n in ("build_report_2026-11-07_100402.json", "build_report_run3_2026-11-10_090000.json"):
        (d / n).write_text("{}")
    monkeypatch.setattr(train_pico, "MODULE_ROOT", tmp_path)
    assert train_pico.latest_build_report() == "build_report_2026-11-07_100402.json"
    assert train_pico.latest_build_report("build_report_run3_*.json") == "build_report_run3_2026-11-10_090000.json"
