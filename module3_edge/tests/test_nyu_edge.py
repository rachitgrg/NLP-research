# tests/test_nyu_edge.py
# Module 3 – NYU-Edge helpers (WORK.md M2 step 9): axis order, toolbox text
# parsing, instance pairs, mask → box, border flags, median depth with
# invalid pixels, scene-grouped split, mapping, size table.  numpy only,
# no .mat file needed.

from __future__ import annotations

import numpy as np
import pytest

from edge_data import nyu_instances as ni
from edge_data import nyu_mapping as nm
from edge_data.build_size_table import size_rows, usable
from edge_data.nyu_reader import chars_to_str, mat_to_hw, mat_to_rgb
from edge_training.classes import EDGE_CLASSES

CROP = ni.CropRegion(y0=44, y1=471, x0=40, x1=601)


# ── reader axis order ─────────────────────────────────────────
def test_mat_to_hw_and_rgb_reverse_matlab_axes():
    hw = np.arange(12).reshape(3, 4)                    # H=3, W=4
    assert np.array_equal(mat_to_hw(hw.T), hw)          # stored as (W, H)
    rgb = np.random.default_rng(0).integers(0, 255, (3, 4, 3), dtype=np.uint8)
    stored = rgb.transpose(2, 1, 0)                     # (3, W, H) as h5py sees it
    assert np.array_equal(mat_to_rgb(stored), rgb)


def test_chars_to_str_reads_matlab_char_array():
    codes = np.array([[ord(c)] for c in "wine glass"], dtype=np.uint16)
    assert chars_to_str(codes) == "wine glass"


# ── toolbox text ──────────────────────────────────────────────
def test_parse_projection_mask_converts_to_0based_halfopen():
    text = "function [mask sz] = get_projection_mask()\n  mask = false(480, 640);\n  mask(45:471, 41:601) = 1;\n"
    assert ni.parse_projection_mask(text) == CROP


def test_parse_matlab_scalars():
    text = "% c\nmaxDepth = 10;\nfx_rgb = 5.1885790117450188e+02;\nk2_rgb = -5.86e-01;\nR = -[ 1, 2 ];\n"
    v = ni.parse_matlab_scalars(text)
    assert v == {"maxDepth": 10.0, "fx_rgb": 518.85790117450188, "k2_rgb": -0.586}


# ── instances ─────────────────────────────────────────────────
def test_instance_pairs_follow_toolbox():
    labels = np.array([[0, 0, 5], [5, 7, 7]], dtype=np.uint16)
    insts = np.array([[0, 2, 1], [2, 1, 1]], dtype=np.uint8)
    # (0,0) dropped; (0,2) kept like get_instance_masks.m (builder marks it unlabelled)
    assert ni.instance_pairs(labels, insts) == [(0, 2), (5, 1), (5, 2), (7, 1)]


def test_mask_box_is_half_open():
    m = np.zeros((10, 12), bool)
    m[2:5, 3:9] = True
    assert ni.mask_box(m) == (3, 2, 9, 5)
    with pytest.raises(ValueError):
        ni.mask_box(np.zeros((3, 3), bool))


def test_touches_and_in_crop():
    inside = (100, 100, 200, 200)
    assert not any(ni.touches(inside, CROP).values()) and ni.in_crop(inside, CROP)
    t = ni.touches((40, 300, 601, 471), CROP)           # exactly on the crop edges
    assert t == {"touches_left": True, "touches_right": True, "touches_top": False, "touches_bottom": True}
    assert ni.in_crop((40, 300, 601, 471), CROP)
    assert not ni.in_crop((0, 0, 50, 50), CROP) and ni.touches((0, 0, 50, 50), CROP)["touches_top"]


def test_depth_stats_ignores_invalid_pixels():
    depth = np.array([[0.0, 1.0, 2.0], [3.0, 0.0, 9.0]])
    mask = np.array([[True, True, True], [True, True, False]])
    med, frac = ni.depth_stats(depth, mask)
    assert med == 2.0 and frac == pytest.approx(3 / 5)
    assert ni.depth_stats(np.zeros((2, 2)), np.ones((2, 2), bool)) == (None, 0.0)


def test_exclusion_reason_order():
    assert ni.exclusion_reason(0, 500, 1.0, 100, 0.5) == "unlabelled"
    assert ni.exclusion_reason(3, 99, 1.0, 100, 0.5) == "mask_area_lt_min"
    assert ni.exclusion_reason(3, 100, 0.49, 100, 0.5) == "valid_frac_lt_min"
    assert ni.exclusion_reason(3, 100, 0.5, 100, 0.5) == ""


def test_scene_grouped_val_keeps_scenes_whole():
    scenes = {i: f"s{i // 10}" for i in range(1, 101)}  # 11 scenes, up to 10 images each
    val = ni.scene_grouped_val(scenes, 0.15, seed=0)
    assert len(val) >= 15
    val_scenes = {scenes[i] for i in val}
    train_scenes = {scenes[i] for i in scenes if i not in val}
    assert not val_scenes & train_scenes
    assert val == ni.scene_grouped_val(scenes, 0.15, seed=0)          # reproducible


def test_real_size_inverts_pinhole():
    # fy=600, 150 px at 1.0 m → 0.25 m (same numbers as the priors test)
    assert ni.real_size_m(150, 1.0, 600) == pytest.approx(0.25)


# ── mapping ───────────────────────────────────────────────────
def test_rule_candidates_are_kinds_not_mentions():
    assert nm.rule_candidate("books", "book")
    assert nm.rule_candidate("wine bottle", "bottle")
    assert nm.rule_candidate("bottle of soap", "bottle")
    assert nm.rule_candidate("scissor", "scissors")
    assert not nm.rule_candidate("cat cage", "cat")
    assert not nm.rule_candidate("toilet paper", "toilet")
    assert not nm.rule_candidate("bottle", "bottle")                 # exact is separate


def test_classify_and_build_mapping(tmp_path):
    names = ["bottle", "books", "sofa", "wall"]
    rows = nm.classify(names)
    assert {"nyu_name": "bottle", "edge_class": "bottle", "match_type": "exact"} in rows
    assert {"nyu_name": "books", "edge_class": "book", "match_type": "rule"} in rows
    assert {"nyu_name": "sofa", "edge_class": "couch", "match_type": "suggested"} in rows
    assert not any(r["nyu_name"] == "wall" for r in rows)
    final = nm.build_mapping(names, {"books": "book"}, "2026-11-07")
    got = {r["nyu_name"]: r["edge_class"] for r in final}
    assert got == {"bottle": "bottle", "books": "book", "sofa": "", "wall": ""}  # suggestion not applied
    with pytest.raises(SystemExit):
        nm.build_mapping(names, {"tables": "dining table"}, "2026-11-07")


def test_parse_approvals_rejects_unknown_class():
    assert nm.parse_approvals(["sofa=couch"]) == {"sofa": "couch"}
    with pytest.raises(SystemExit):
        nm.parse_approvals(["sofa=settee"])
    with pytest.raises(SystemExit):
        nm.parse_approvals(["sofa"])


def test_load_mapping_skips_comment_and_blanks(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text("# header comment\nnyu_name,edge_class,match_type,approved_on\n"
                 "bottle,bottle,exact,\nsofa,couch,approved_near,2026-11-07\nwall,,,\n", encoding="utf-8")
    assert nm.load_mapping(p) == {"bottle": "bottle", "sofa": "couch"}
    p.write_text("nyu_name,edge_class,match_type,approved_on\nsofa,settee,approved_near,x\n", encoding="utf-8")
    with pytest.raises(ValueError):
        nm.load_mapping(p)


# ── size table ────────────────────────────────────────────────
def _row(cls, split="train", h=100, w=50, d=1.2, border=0):
    return {"class_name": cls, "split": split, "distance_m": str(d), "x1": "100", "y1": "100",
            "x2": str(100 + w), "y2": str(100 + h), "touches_left": str(border), "touches_right": "0",
            "touches_top": "0", "touches_bottom": "0"}


def test_usable_rows_are_train_unbordered_with_distance():
    assert usable(_row("cup"))
    assert not usable(_row("cup", split="val")) and not usable(_row("cup", split="test"))
    assert not usable(_row("cup", border=1))
    assert not usable({**_row("cup"), "distance_m": ""})


def test_size_rows_medians_min_n_and_pooling():
    fx = fy = 600.0
    rows = [_row("cup", h=100, w=50, d=1.2)] * 3 + [_row("mug", h=200, w=50, d=1.2)] * 2 \
        + [_row("cup", split="test", h=999)] + [_row("bottle", h=60)]
    out = size_rows(rows, fx, fy, {"cup": "cup", "mug": "cup", "bottle": "bottle"}, min_n=3)
    nyu = {r["class_name"]: r for r in out if r["name_space"] == "nyu"}
    edge = {r["class_name"]: r for r in out if r["name_space"] == "edge49"}
    assert nyu["cup"]["n"] == 3 and nyu["cup"]["height_median_m"] == pytest.approx(0.2)   # 100*1.2/600
    assert nyu["cup"]["width_median_m"] == pytest.approx(0.1)
    assert nyu["mug"]["size_known"] == 0 and "height_median_m" not in nyu["mug"]
    assert edge["cup"]["n"] == 5 and edge["cup"]["nyu_names"] == "cup;mug"
    assert edge["cup"]["height_median_m"] == pytest.approx(0.2)                          # median of 3×0.2, 2×0.4
    assert edge["bottle"]["size_known"] == 0
    assert len(edge) == len(EDGE_CLASSES)
