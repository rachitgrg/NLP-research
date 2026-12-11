# tests/test_distance_model.py
# Module 3 – M5 distance model: metrics against hand calculations, the
# area rule, the close-range guard modes, vectorised features equal to the
# per-box version, jitter bounds, detection matching, the MLP starting at
# the prior, and a tiny training run that learns a constant correction.

from __future__ import annotations

import math

import numpy as np
import pytest

from edge_distance import rows as R
from edge_distance.baselines import AreaRule
from edge_distance.features import Camera, Size, box_features, features_array
from edge_distance.metrics import bucket_of, distance_metrics
from edge_distance.model import DistanceMLP, apply_guard, n_params

CAM = Camera(500.0, 500.0, 640, 480)


# ── metrics ───────────────────────────────────────────────────
def test_metrics_hand_calculation():
    true = np.array([0.4, 1.0, 2.0])
    pred = np.array([0.6, 1.0, 2.4])
    m = distance_metrics(pred, true)
    assert m["mae_m"] == pytest.approx((0.2 + 0 + 0.4) / 3)
    assert m["median_ae_m"] == pytest.approx(0.2)
    assert m["absrel"] == pytest.approx((0.5 + 0 + 0.2) / 3)
    assert m["rmse_m"] == pytest.approx(math.sqrt((0.04 + 0 + 0.16) / 3))
    assert m["delta_1_25"] == pytest.approx(2 / 3)                 # ratios 1.5 (fails), 1.0, 1.2
    assert (m["reach_tp"], m["reach_fn"], m["reach_fp"]) == (0, 1, 0)   # 0.6 predicted, 0.4 true
    assert m["reach_recall"] == 0.0 and m["reach_precision"] is None and m["reach_f1"] is None


def test_metrics_reach_override_and_buckets():
    m = distance_metrics(np.array([3.0, 3.0]), np.array([0.3, 2.0]), pred_reach=np.array([True, False]))
    assert (m["reach_precision"], m["reach_recall"], m["reach_f1"]) == (1.0, 1.0, 1.0)
    assert list(bucket_of(np.array([0.0, 0.45, 0.46, 1.0, 2.6]))) == [0, 0, 1, 2, 5]


# ── baselines and guard ───────────────────────────────────────
def test_area_rule_recovers_power_law_and_shares_small_classes():
    rng = np.random.default_rng(0)
    area = rng.uniform(0.001, 0.3, 200)
    d = 0.5 * area ** -0.5                                          # log d = log 0.5 − 0.5 log area
    cls = np.array(["cup"] * 100 + ["rare"] * 100)
    cls[150:] = "tiny"                                              # 50 rare + 50 tiny
    rule = AreaRule(min_n=60).fit(cls, area, d)
    assert set(rule.per_class) == {"cup"}
    a, b = rule.per_class["cup"]
    assert a == pytest.approx(math.log(0.5)) and b == pytest.approx(-0.5)
    assert rule.predict(np.array(["tiny"]), np.array([0.25]))[0] == pytest.approx(1.0)   # shared fit, same law
    assert list(AreaRule.within_reach(np.array([0.21, 0.22]))) == [False, True]


def test_guard_modes():
    prior = np.array([0.30, 0.60, 0.75, 2.0])
    model = np.array([0.60, 1.20, 1.50, 2.5])
    assert list(apply_guard(prior, model, "none")) == list(model)
    assert list(apply_guard(prior, model, "prior")) == [0.30, 0.60, 1.50, 2.5]
    blend = apply_guard(prior, model, "blend", guard_m=0.75, low_m=0.45)
    assert blend[0] == pytest.approx(0.30) and blend[2] == pytest.approx(1.50) and blend[3] == pytest.approx(2.5)
    assert blend[1] == pytest.approx(math.exp(0.5 * math.log(0.60) + 0.5 * math.log(1.20)))   # halfway
    with pytest.raises(ValueError):
        apply_guard(prior, model, "sometimes")


# ── features and rows ─────────────────────────────────────────
def test_features_array_equals_box_features():
    boxes = np.array([[300, 200, 340, 300], [0, 100, 50, 480], [10, 0, 200, 479], [100, 300, 160, 480]], float)
    edges = np.array([[0, 0, 0, 0], [1, 0, 0, 1], [0, 0, 1, 1], [0, 0, 0, 1]], bool)
    sh, sw, unk = np.array([0.2, 0.3, 0.5, 0.1]), np.array([0.1, 0.2, 0.4, 0.05]), np.array([0, 1, 0, 0.0])
    conf = np.array([1.0, 0.5, 0.7, 0.9])
    arr, prior = features_array(boxes, sh, sw, unk, conf, edges, CAM)
    for i in range(4):
        e = dict(zip(("left", "right", "top", "bottom"), edges[i]))
        ref = box_features(boxes[i], Size(sh[i], sw[i], not unk[i]), CAM, conf[i], edges=e)
        assert arr[i] == pytest.approx(np.array(ref, dtype=np.float32), rel=1e-5)
    assert prior[3] == pytest.approx(0.05 * 500 / 60)               # cut off at the bottom only → width prior
    assert prior[1] == pytest.approx(0.3 * 500 / 380)               # left + bottom → height prior


def test_jitter_stays_within_bounds_and_image():
    rng = np.random.default_rng(1)
    box = np.array([[100.0, 100.0, 200.0, 300.0], [0.0, 0.0, 5.0, 5.0]])
    for _ in range(50):
        j = R.jitter_boxes(box, rng, 0.10, 640, 480)
        assert np.all(np.abs(j[0] - box[0]) <= np.array([10, 20, 10, 20]) + 1e-9)
        assert np.all(j[:, 2] > j[:, 0]) and np.all(j[:, 3] > j[:, 1]) and np.all(j >= 0)


def test_match_detections_one_to_one_same_class():
    insts = [{"box": [0, 0, 10, 10], "edge_class": "cup"}, {"box": [20, 0, 30, 10], "edge_class": "cup"},
             {"box": [40, 0, 50, 10], "edge_class": ""}]
    dets = [{"class_name": "cup", "bbox": [1, 0, 11, 10]}, {"class_name": "bottle", "bbox": [20, 0, 30, 10]},
            {"class_name": "cup", "bbox": [0, 0, 10, 9]}, {"class_name": "cup", "bbox": [40, 0, 50, 10]}]
    pairs = R.match_detections(insts, dets)
    assert [(i, j) for i, j, _ in pairs] == [(0, 2)]                 # best IoU wins; bottle and unmapped ignored


def test_crop_edges():
    crop = {"x0": 40, "x1": 601, "y0": 44, "y1": 471}
    assert R.crop_edges([40, 100, 200, 471], crop) == [True, False, False, True]


# ── model ─────────────────────────────────────────────────────
def test_untrained_model_returns_prior_and_param_count():
    m = DistanceMLP()
    assert n_params(m) == 17 * 32 + 32 + 32 * 32 + 32 + 32 + 1      # 1,665
    feats = np.random.default_rng(0).normal(size=(5, 17)).astype(np.float32)
    prior = np.array([0.5, 1, 2, 3, 4.0])
    assert m.predict(feats, prior) == pytest.approx(prior)


def test_training_learns_a_constant_correction():
    from edge_distance.train_distance import train_model

    rng = np.random.default_rng(0)
    n = 400
    x1, y1 = rng.uniform(50, 400, n), rng.uniform(50, 300, n)
    w, h = rng.uniform(20, 100, n), rng.uniform(20, 100, n)
    recs = []
    for i in range(n):
        box = [x1[i], y1[i], x1[i] + w[i], y1[i] + h[i]]
        prior = 0.2 * CAM.fy / h[i]
        recs.append({"box": box, "edges": [False] * 4, "conf": 1.0, "distance": 1.5 * prior, "cls": "cup",
                     "edge_class": "cup", "split": "train" if i < 300 else "val", "key": str(i)})

    class Sizes:
        def get(self, c, ns):
            return Size(0.2, 0.1, True)

    rows = R.make_rows(recs, Sizes(), "edge49", CAM)
    tr, va = R.subset(rows, rows["split"] == "train"), R.subset(rows, rows["split"] == "val")
    model, hist = train_model(tr, va, max_epochs=150, patience=150, batch=64)
    feats, prior = R.features(va)
    assert model.predict(feats, prior) / prior == pytest.approx(np.full(100, 1.5), rel=0.05)
    assert hist[-1]["val_l1_log"] < 0.05


def test_drop_confidence_and_blind_prior_rows():
    from edge_distance.features import CONF_INDEX, FEATURE_NAMES_NO_CONF, drop_confidence

    assert len(FEATURE_NAMES_NO_CONF) == 16 and "confidence" not in FEATURE_NAMES_NO_CONF
    x = np.arange(20, dtype=np.float32).reshape(1, 20)
    x_nc = drop_confidence(x)
    assert x_nc.shape == (1, 19) and CONF_INDEX == 13 and 13.0 not in x_nc[0]

    class Sizes:
        def get(self, c, ns):
            return Size(0.5, 0.3, False) if c == "__unknown_class__" else Size(0.18, 0.08, True)

    recs = [{"box": [10, 10, 50, 90], "edges": [False] * 4, "conf": 1.0, "distance": 1.0,
             "cls": "bottle", "edge_class": "bottle", "split": "test", "key": "1"},
            {"box": [10, 10, 50, 90], "edges": [False] * 4, "conf": 1.0, "distance": 1.0,
             "cls": "cup", "edge_class": "cup", "split": "test", "key": "2"}]
    rows = R.make_rows(recs, Sizes(), "edge49", CAM)
    blind = R.blind_prior_rows(rows, Sizes(), "bottle", "edge49")
    assert list(blind["size_unknown"]) == [1.0, 0.0]
    assert blind["size_h"][0] == pytest.approx(0.5) and blind["size_h"][1] == pytest.approx(0.18)
