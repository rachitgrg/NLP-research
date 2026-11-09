# tests/test_freeze_and_features.py
# Module 3 – M4: D-26 filter, distance bands, OwnCheck empty-placement
# judgements, refusing to change a frozen version, and the distance-model
# features (values against hand calculations, size fallback, edge flags).

from __future__ import annotations

import math

import pytest

from edge_config.config import distance_band
from edge_data import freeze_datasets as fz
from edge_distance.features import FEATURE_NAMES, Camera, Size, SizeTable, box_features


# ── freeze ────────────────────────────────────────────────────
def test_apply_d26_reasons():
    rows = [{"distance_m": "10.0"}, {"distance_m": "5.0"}, {"distance_m": "5.01"}, {"distance_m": "0.8"}]
    kept, dropped = fz.apply_d26(rows, max_depth=10.0, max_m=5.0)
    assert [r["distance_m"] for r in kept] == ["5.0", "0.8"]                 # 5.0 itself is kept
    assert [r["reason"] for r in dropped] == ["distance_eq_max_depth", "distance_gt_max"]


def test_distance_bands_edges():
    assert distance_band(0.0) == "lt_0.45" and distance_band(0.45) == "lt_0.45"   # within reach ≤ 0.45
    assert distance_band(0.46) == "0.45-0.75" and distance_band(0.75) == "0.45-0.75"
    assert distance_band(2.0) == "1.25-2" and distance_band(5.0) == "2-5" and distance_band(7.0) == "gt_5"


def _det(pid, cls, x1, y1, x2, y2):
    return {"frame_path": f"S1/{pid}/a1/f05.jpg", "placement_id": pid, "det_class": cls, "conf": "0.3",
            "x1": str(x1), "y1": str(y1), "x2": str(x2), "y2": str(y2)}


def test_empty_rule_and_frame1_matching():
    reviews = [{"placement_id": "E02", "det_class": "book", "x1": "133", "y1": "382", "x2": "537", "y2": "480",
                "review": "real_object"},
               {"placement_id": "E02", "det_class": "cup", "x1": "599", "y1": "264", "x2": "621", "y2": "288",
                "review": "false_alarm"}]                          # inconsistent user answer: the rule wins
    dets = [_det("E02", "cup", 598, 265, 625, 290), _det("E02", "vase", 498, 240, 528, 288),
            _det("E02", "book", 0, 345, 137, 415), _det("E02", "bed", 0, 310, 636, 479),
            _det("E02", "person", 500, 0, 640, 480), _det("E02", "book", 135, 380, 535, 479),
            _det("E02", "tv", 10, 10, 50, 50)]
    j = [(d["det_class"], d["judgement"], d["judgement_source"]) for d in fz.judge_empty(dets, reviews)]
    assert j == [("cup", "real_object", "rule"), ("vase", "false_alarm", "rule"),
                 ("book", "false_alarm", "rule"), ("bed", "real_object", "rule"),
                 ("person", "ignored", "rule"), ("book", "real_object", "frame1_review"),
                 ("tv", "unjudged", "unjudged")]


def test_owncheck_placements_use_latest_attempt_and_review():
    placements = [
        {"placement_id": "P01", "object_id": "O1", "class_name": "bottle", "distance_m": "0.30", "done": "yes",
         "session": "S1", "attempt": "1", "frames_dir": "S1/P01/a1", "n_frames": "21", "camera_height_m": "0.26",
         "surface_height_m": "0.12", "calib_file": "c.json", "edge_warning": "0"},
        {"placement_id": "P01", "object_id": "O1", "class_name": "bottle", "distance_m": "0.30", "done": "yes",
         "session": "S1", "attempt": "2", "frames_dir": "S1/P01/a2", "n_frames": "21", "camera_height_m": "0.26",
         "surface_height_m": "0.12", "calib_file": "c.json", "edge_warning": "0"},
        {"placement_id": "E01", "object_id": "empty", "class_name": "", "distance_m": "", "done": "yes",
         "session": "S1", "attempt": "1", "frames_dir": "S1/E01/a1", "n_frames": "21", "camera_height_m": "0.26",
         "surface_height_m": "0.12", "calib_file": "c.json", "edge_warning": "0"}]
    reviews = [{"placement_id": "P01", "kind": "object", "frame_path": "S1/P01/a2/f00.jpg", "x1": "1", "y1": "2",
                "x2": "3", "y2": "4", "review": "redrawn"}]
    rows = fz.owncheck_placements(placements, reviews, "S1")
    assert len(rows) == 1 and rows[0]["attempt"] == "2" and rows[0]["review"] == "redrawn"
    assert rows[0]["usable"] == 1 and rows[0]["distance_band"] == "lt_0.45"
    with pytest.raises(SystemExit):
        fz.owncheck_placements(placements, [], "S1")                       # every placement needs a decision


def test_frozen_version_is_never_changed(tmp_path):
    fz.new_version_dir(tmp_path / "v1")
    with pytest.raises(SystemExit):
        fz.new_version_dir(tmp_path / "v1")


def test_iou():
    assert fz.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert fz.iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50 / 150)
    assert fz.iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0.0


# ── features ──────────────────────────────────────────────────
CAM = Camera(fx=500.0, fy=500.0, width=640, height=480)


def test_box_features_match_hand_calculation():
    size = Size(0.2, 0.1, True)
    f = dict(zip(FEATURE_NAMES, box_features([300, 200, 340, 300], size, CAM, confidence=0.8)))
    assert len(f) == len(FEATURE_NAMES) == 17
    assert f["cx"] == pytest.approx(320 / 640) and f["h"] == pytest.approx(100 / 480)
    assert f["aspect"] == pytest.approx(0.4)
    assert f["log_area"] == pytest.approx(math.log(40 * 100 / (640 * 480)))
    assert math.exp(f["log_prior_h"]) == pytest.approx(0.2 * 500 / 100)    # 1.0 m
    assert math.exp(f["log_prior_w"]) == pytest.approx(0.1 * 500 / 40)     # 1.25 m
    assert f["log_prior_best"] == f["log_prior_h"]                         # not cut off → height
    assert (f["edge_l"], f["edge_b"], f["confidence"], f["size_unknown"]) == (0.0, 0.0, 0.8, 0.0)


def test_box_cut_off_at_bottom_uses_width_prior():
    f = dict(zip(FEATURE_NAMES, box_features([300, 300, 340, 480], Size(0.2, 0.1, True), CAM)))
    assert f["edge_b"] == 1.0 and f["log_prior_best"] == f["log_prior_w"]


def test_empty_box_refused():
    with pytest.raises(ValueError):
        box_features([10, 10, 10, 20], Size(0.2, 0.1, True), CAM)


def test_size_table_lookup_and_fallback():
    rows = [{"name_space": "edge49", "class_name": "cup", "size_known": "1", "height_median_m": "0.1",
             "width_median_m": "0.09"},
            {"name_space": "edge49", "class_name": "bottle", "size_known": "1", "height_median_m": "0.2",
             "width_median_m": "0.07"},
            {"name_space": "edge49", "class_name": "bottle", "size_known": "1", "height_median_m": "0.2",
             "width_median_m": "0.07"},
            {"name_space": "edge49", "class_name": "laptop", "size_known": "0", "height_median_m": "",
             "width_median_m": ""}]
    t = SizeTable(rows)
    assert t.get("cup") == Size(0.1, 0.09, True)
    fb = t.get("laptop")
    assert not fb.known and fb.height_m == pytest.approx(0.15) and fb.width_m == pytest.approx(0.08)   # median of the 2 known classes (duplicate rows count once)
    with pytest.raises(KeyError):
        t.get("cup", "nyu")


def test_cameras_from_files():
    assert Camera.from_nyu({"fx_rgb": 518.9, "fy_rgb": 519.5, "resolution": [640, 480]}) == Camera(518.9, 519.5, 640, 480)
    assert Camera.from_calibration({"fx": 531.1, "fy": 530.6, "resolution": [640, 480]}).fx == 531.1


def test_real_size_table_v1_has_the_owncheck_objects():
    from edge_config.config import MODULE_ROOT
    t = SizeTable.load(MODULE_ROOT / "edge_data" / "class_sizes_nyu_v1.csv")
    assert all(t.get(c).known for c in ("bottle", "cup", "book", "remote"))
    assert t.get("bottle").height_m == pytest.approx(0.1863)
