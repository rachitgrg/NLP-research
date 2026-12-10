# edge_distance/metrics.py
# ─────────────────────────────────────────────────────────────
# Module 3 – distance metrics (WORK.md M5 step 5).
#
#   mae_m, median_ae_m, rmse_m   errors in metres
#   absrel                       mean |pred − true| / true
#   delta_1_25                   share with max(pred/true, true/pred) < 1.25
#   reach_*                      within reach = distance ≤ REACH_DISTANCE_M:
#                                precision / recall / F1 of "pred within reach"
#                                (or a given boolean, e.g. B0's area rule)
#   bucket_acc                   the spoken bucket (DISTANCE_BUCKETS) is right
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import numpy as np

from edge_config.config import DISTANCE_BUCKETS, REACH_DISTANCE_M


def bucket_of(d: np.ndarray) -> np.ndarray:
    """Index of the spoken bucket (lower < d ≤ upper; the first includes 0)."""
    d = np.asarray(d, dtype=float)
    out = np.full(d.shape, -1)
    for i, (_, lo, hi) in enumerate(DISTANCE_BUCKETS):
        inside = ((d > lo) | ((lo == 0.0) & (d >= 0))) & (d <= hi) & (out < 0)
        out[inside] = i
    return out


def distance_metrics(pred: np.ndarray, true: np.ndarray, pred_reach: np.ndarray | None = None,
                     reach_m: float = REACH_DISTANCE_M) -> dict:
    """All metrics for one method on one set of rows; n = 0 gives None values."""
    pred, true = np.asarray(pred, dtype=float), np.asarray(true, dtype=float)
    n = len(true)
    if n == 0:
        return {"n": 0}
    err = pred - true
    ratio = np.maximum(pred / true, true / pred)
    t_reach = true <= reach_m
    p_reach = (pred <= reach_m) if pred_reach is None else np.asarray(pred_reach, dtype=bool)
    tp = int(np.sum(t_reach & p_reach))
    fp = int(np.sum(~t_reach & p_reach))
    fn = int(np.sum(t_reach & ~p_reach))
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if prec is not None and rec is not None else None)
    return {
        "n": n,
        "mae_m": float(np.mean(np.abs(err))),
        "median_ae_m": float(np.median(np.abs(err))),
        "rmse_m": float(np.sqrt(np.mean(err ** 2))),
        "absrel": float(np.mean(np.abs(err) / true)),
        "delta_1_25": float(np.mean(ratio < 1.25)),
        "reach_true_n": int(t_reach.sum()), "reach_tp": tp, "reach_fp": fp, "reach_fn": fn,
        "reach_precision": prec, "reach_recall": rec, "reach_f1": f1,
        "bucket_acc": float(np.mean(bucket_of(pred) == bucket_of(true))),
    }
