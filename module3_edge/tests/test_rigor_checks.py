# tests/test_rigor_checks.py
# Unit tests for post-manuscript statistical & M55 analytical helpers (rigor_checks.py).
from __future__ import annotations

import numpy as np

from edge_distance.rigor_checks import (
    bootstrap_diff_ci,
    bootstrap_mae_ci,
    m55_postprocess_estimate,
    mcnemar_exact_p,
    wilson_ci,
)


def test_wilson_ci_and_mcnemar():
    p, lo, hi = wilson_ci(54, 60)
    assert abs(p - 0.9) < 1e-9
    assert 0.78 < lo < p < hi < 0.97
    # Exact McNemar for (0, 7) discordant pairs = 2 * (0.5 ** 7) = 0.015625
    assert abs(mcnemar_exact_p(0, 7) - 0.015625) < 1e-9
    assert mcnemar_exact_p(0, 0) == 1.0


def test_bootstrap_mae_and_diff_ci():
    err_new = np.array([0.1, 0.2, 0.1, 0.2, 0.1, 0.2])
    err_base = np.array([0.5, 0.6, 0.5, 0.6, 0.5, 0.6])
    clusters = np.array(["a", "a", "b", "b", "c", "c"])
    pt, lo, hi = bootstrap_mae_ci(err_new, clusters=clusters, n_boot=200, seed=0)
    assert 0.1 <= lo <= pt <= hi <= 0.2
    d_pt, d_lo, d_hi = bootstrap_diff_ci(err_new, err_base, clusters=clusters, n_boot=200, seed=0)
    assert d_lo <= d_pt <= d_hi < 0.0


def test_m55_postprocess_estimate_values():
    est = m55_postprocess_estimate()
    assert est["anchors"] == 1680
    assert est["logit_threshold_comparisons_int8"] == 1680 * 49
    assert est["exported_feature_maps_kib"] == 120.0
    assert est["typical_10pct_box_pool_int_adds"] == 12288


def test_train_feature_variant_direct_and_no_conf():
    from edge_distance import rows as R
    from edge_distance.features import Camera, Size
    from edge_distance.rigor_checks import predict_feature_head, train_feature_variant

    rng = np.random.default_rng(0)
    cam = Camera(500.0, 500.0, 640, 480)
    recs, cache = [], {}
    for i in range(120):
        box = [100.0, 100.0, 150.0, 200.0]
        d = 1.0 + 0.5 * (i % 4)
        k = f"{i}:cup:1"
        recs.append({"box": box, "edges": [False] * 4, "conf": 1.0, "distance": d, "cls": "cup",
                     "edge_class": "cup", "split": "train" if i < 90 else "val", "key": k})
        cache[k] = rng.normal(size=8).astype(np.float32)

    class Sizes:
        def get(self, c, ns):
            return Size(0.2, 0.1, True)

    rows = R.make_rows(recs, Sizes(), "edge49", cam)
    tr, va = R.subset(rows, rows["split"] == "train"), R.subset(rows, rows["split"] == "val")
    head, _ = train_feature_variant(tr, va, cache, seed=0, direct_log=True, drop_conf=True)
    assert head.n_geom == 16 and head.n_feat == 8
    pred = predict_feature_head(head, np.concatenate([R.features(va)[0], np.stack([cache[k] for k in va["key"]])], 1),
                                R.features(va)[1], direct_log=True, drop_conf=True)
    assert pred.shape == (30,) and np.all(pred > 0)


def test_guard_threshold_ablation():
    from edge_distance import rows as R
    from edge_distance.features import Camera, Size
    from edge_distance.rigor_checks import guard_threshold_ablation

    class Sizes:
        def get(self, c, ns):
            return Size(0.2, 0.1, True)

    cam = Camera(500.0, 500.0, 640, 480)
    recs = [{"box": [100.0, 100.0, 150.0, 200.0 + i * 20], "edges": [False] * 4, "conf": 1.0,
             "distance": 0.4 + 0.3 * i, "cls": "cup", "edge_class": "cup", "split": "test", "key": f"{i}:cup:1"}
            for i in range(6)]
    rows = R.make_rows(recs, Sizes(), "edge49", cam)
    raw = np.full(6, 1.1)
    res = guard_threshold_ablation(rows, raw, raw, thresholds=(0.72, 0.75))
    assert len(res) == 8
    assert {(r["model"], r["mode"], r["guard_m"]) for r in res} == {
        (m, md, t) for m in ("M5", "EXP20_r4a_s0") for md in ("prior", "blend") for t in (0.72, 0.75)
    }


def test_isotropic_pinhole_ablation():
    from edge_distance import rows as R
    from edge_distance.features import Camera, Size
    from edge_distance.rigor_checks import isotropic_pinhole_ablation, isotropic_pinhole_prior

    class Sizes:
        def get(self, c, ns):
            return Size(0.2, 0.1, True)

    cam = Camera(500.0, 500.0, 640, 480)
    recs = [{"box": [100.0, 100.0, 200.0, 150.0], "edges": [False] * 4, "conf": 1.0,
             "distance": 1.0, "cls": "book", "edge_class": "book", "split": "test", "key": "0:book:1"},
            {"box": [100.0, 100.0, 150.0, 200.0], "edges": [False] * 4, "conf": 1.0,
             "distance": 1.0, "cls": "book", "edge_class": "book", "split": "test", "key": "1:book:1"}]
    rows = R.make_rows(recs, Sizes(), "edge49", cam)
    feats, prior = R.features(rows)
    iso = isotropic_pinhole_prior(feats)
    assert np.allclose(iso[0], iso[1], rtol=1e-6)
    assert not np.allclose(prior[0], prior[1], rtol=1e-3)
    res = isotropic_pinhole_ablation(rows, np.array([1.1, 1.1]), np.array([1.0, 1.0]))
    assert [r["variant"] for r in res] == [
        "B2_prior", "B2_iso", "M5_b2_guard", "M5_iso_guard", "EXP20_r4a_s0_b2_guard", "EXP20_r4a_s0_iso_guard"
    ]
