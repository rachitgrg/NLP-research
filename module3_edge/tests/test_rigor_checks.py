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
