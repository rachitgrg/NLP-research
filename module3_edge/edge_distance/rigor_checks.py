# edge_distance/rigor_checks.py
# ─────────────────────────────────────────────────────────────
# Module 3 – post-manuscript statistical & ablation verification:
#   - M3: bootstrap 95% CIs (instance & image/placement-clustered),
#         multi-seed M5 (1,665 params) & capacity-matched M5 (5,230 params),
#         LOCO for EXP-20 r4a head, and linear class-probe on neck features.
#   - M6: 17-feature Ridge regression & direct-log MLP (no pinhole anchor).
#   - M1: analytical Cortex-M55 post-processing op & memory breakdown.
#   - M4/M7: Wilson CIs, two-proportion/McNemar tests, and speech vocab audit.
#
# Output (dated, never overwrites):
#   research/experiments/2026-12-07_rigor_verification/rigor_verification_<stamp>.json
#   research/experiments/2026-12-07_rigor_verification/rigor_verification_<stamp>.md
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_distance\rigor_checks.py
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import DISTANCE_RUNS_DIR, MODULE_ROOT, NYU_EDGE_DIR, PROJECT_ROOT, SIZE_TABLE_PATH  # noqa: E402
from edge_distance import rows as R  # noqa: E402
from edge_distance.baselines import AreaRule  # noqa: E402
from edge_distance.eval_distance import LOCO_MIN_TRAIN, latest_runs, load_model  # noqa: E402
from edge_distance.eval_feature_head import features_for_rows, load_feature_head  # noqa: E402
from edge_distance.features import FEATURE_NAMES, SizeTable, drop_confidence  # noqa: E402
from edge_distance.metrics import distance_metrics  # noqa: E402
from edge_distance.model import DistanceMLP, apply_guard, n_params  # noqa: E402
from edge_distance.train_distance import DEFAULTS, train_model  # noqa: E402
from edge_distance.train_feature_head import aligned, load_cache  # noqa: E402
from edge_training.classes import EDGE_CLASSES  # noqa: E402

OUT_DIR = PROJECT_ROOT / "research" / "experiments" / "2026-12-07_rigor_verification"
EXP_ASR = PROJECT_ROOT / "research" / "experiments" / "2026-10-23_multilingual_offline_asr" / "run_2026-10-27"
PROMPTS_CSV = PROJECT_ROOT / "module1_audio" / "evaluation" / "multilingual" / "prompts.csv"
R4A_FEAT_CACHE = DISTANCE_RUNS_DIR / "features_2026-12-07_174608"
PICO_FEAT_CACHE = DISTANCE_RUNS_DIR / "features_2026-11-14_203532"
R4A_DETECT_CSV = NYU_EDGE_DIR / "detections" / "r4a_test_2026-12-07_190857.csv"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """(p, lo, hi) Wilson score 95% confidence interval."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    # sum_{i=0..m} C(n, i) * 0.5^n * 2
    p = sum(math.comb(n, i) for i in range(m + 1)) * (0.5 ** n) * 2.0
    return min(1.0, p)


def bootstrap_mae_ci(err_a: np.ndarray, clusters: np.ndarray | None = None, n_boot: int = 2000,
                     seed: int = 0) -> tuple[float, float, float]:
    """Point MAE and percentile 95% bootstrap CI (cluster-resampled if clusters is given)."""
    rng = np.random.default_rng(seed)
    abs_err = np.abs(err_a)
    point = float(np.mean(abs_err))
    if clusters is None:
        n = len(abs_err)
        idx = rng.integers(0, n, size=(n_boot, n))
        vals = abs_err[idx].mean(axis=1)
    else:
        uniq = np.unique(clusters)
        groups = [abs_err[clusters == g] for g in uniq]
        k = len(groups)
        vals = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            pick = rng.integers(0, k, size=k)
            sample = np.concatenate([groups[i] for i in pick])
            vals[b] = sample.mean()
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def bootstrap_diff_ci(err_new: np.ndarray, err_base: np.ndarray, clusters: np.ndarray | None = None,
                      n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Paired MAE(new) - MAE(base) and 95% bootstrap CI (negative = new has lower error)."""
    rng = np.random.default_rng(seed)
    diff = np.abs(err_new) - np.abs(err_base)
    point = float(np.mean(diff))
    if clusters is None:
        n = len(diff)
        idx = rng.integers(0, n, size=(n_boot, n))
        vals = diff[idx].mean(axis=1)
    else:
        uniq = np.unique(clusters)
        groups = [diff[clusters == g] for g in uniq]
        k = len(groups)
        vals = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            pick = rng.integers(0, k, size=k)
            sample = np.concatenate([groups[i] for i in pick])
            vals[b] = sample.mean()
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def train_mlp_variant(train: dict, val: dict, hidden: int, seed: int, direct_log: bool = False,
                      drop_conf: bool = False) -> tuple[DistanceMLP, list[dict]]:
    """Train DistanceMLP (residual over prior, or direct log(d) if direct_log=True; optional 16-feat without conf)."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x_tr, p_tr = R.features(train)
    x_va, p_va = R.features(val)
    if drop_conf:
        x_tr, x_va = drop_confidence(x_tr), drop_confidence(x_va)
    y_tr, y_va = np.log(train["distance"]), np.log(val["distance"])
    t_tr = y_tr if direct_log else (y_tr - np.log(p_tr))
    t_va = y_va if direct_log else (y_va - np.log(p_va))

    model = DistanceMLP(n_in=x_tr.shape[1], hidden=hidden)
    model.set_normalisation(x_tr)
    opt = torch.optim.Adam(model.parameters(), lr=DEFAULTS["lr"], weight_decay=DEFAULTS["weight_decay"])
    xt = torch.as_tensor(x_tr, dtype=torch.float32)
    tt = torch.as_tensor(t_tr, dtype=torch.float32)
    xv = torch.as_tensor(x_va, dtype=torch.float32)
    tv = torch.as_tensor(t_va, dtype=torch.float32)

    best, best_state, since, hist = float("inf"), None, 0, []
    batch = DEFAULTS["batch"]
    for ep in range(1, DEFAULTS["max_epochs"] + 1):
        model.train()
        perm = torch.as_tensor(rng.permutation(len(tt)))
        total = 0.0
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            loss = (model(xt[idx]) - tt[idx]).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            vloss = float((model(xv) - tv).abs().mean())
        hist.append({"epoch": ep, "train_l1_log": total / len(tt), "val_l1_log": vloss})
        if vloss < best - 1e-6:
            best, since = vloss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= DEFAULTS["patience"]:
                break
    model.load_state_dict(best_state)
    return model, hist


def predict_mlp(model: DistanceMLP, rows: dict, direct_log: bool = False, drop_conf: bool = False) -> np.ndarray:
    import torch

    feats, prior = R.features(rows)
    if drop_conf:
        feats = drop_confidence(feats)
    if not direct_log:
        return model.predict(feats, prior)
    model.eval()
    with torch.no_grad():
        log_d = model(torch.as_tensor(feats, dtype=torch.float32)).numpy()
    return np.exp(log_d)


def train_feature_variant(train: dict, val: dict, cache_nyu: dict[str, np.ndarray], seed: int,
                          direct_log: bool = False, drop_conf: bool = False):
    """Train FeatureDistanceHead (residual over prior or direct log(d); optional 16-feat without conf)."""
    import torch
    from edge_distance.feature_head import FeatureDistanceHead, train_head

    torch.manual_seed(seed)
    x_tr, p_tr, has_tr = aligned(train, cache_nyu)
    x_va, p_va, has_va = aligned(val, cache_nyu)
    assert has_tr.all() and has_va.all()
    if drop_conf:
        x_tr, x_va = drop_confidence(x_tr), drop_confidence(x_va)
    n_geom = len(FEATURE_NAMES) - (1 if drop_conf else 0)
    n_feat = x_tr.shape[1] - n_geom
    t_tr = np.log(train["distance"]) if direct_log else (np.log(train["distance"]) - np.log(p_tr))
    t_va = np.log(val["distance"]) if direct_log else (np.log(val["distance"]) - np.log(p_va))
    model = FeatureDistanceHead(n_geom, n_feat, 32, 16)
    return train_head(model, x_tr, t_tr, x_va, t_va, seed=seed, verbose=False)


def predict_feature_head(head, x: np.ndarray, prior: np.ndarray, direct_log: bool = False,
                         drop_conf: bool = False) -> np.ndarray:
    import torch

    if drop_conf:
        x = drop_confidence(x)
    if not direct_log:
        return head.predict(x, prior)
    head.eval()
    with torch.no_grad():
        return np.exp(head(torch.as_tensor(x, dtype=torch.float32)).numpy())


def fit_ridge_17(train: dict, val: dict, alphas: tuple[float, ...] = (1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)) -> dict:
    """Closed-form Ridge regression on standardised 17 features predicting log(d) - log(prior)."""
    x_tr, p_tr = R.features(train)
    x_va, p_va = R.features(val)
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0)
    sd[sd < 1e-6] = 1.0
    z_tr = (x_tr - mu) / sd
    z_va = (x_va - mu) / sd
    t_tr = np.log(train["distance"]) - np.log(p_tr)
    t_va = np.log(val["distance"]) - np.log(p_va)

    X_tr = np.column_stack([np.ones(len(z_tr)), z_tr])
    X_va = np.column_stack([np.ones(len(z_va)), z_va])
    best = None
    for a in alphas:
        reg = np.eye(X_tr.shape[1]) * a
        reg[0, 0] = 0.0  # do not regularize bias
        w = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ t_tr)
        val_l1 = float(np.mean(np.abs(X_va @ w - t_va)))
        if best is None or val_l1 < best["val_l1_log"]:
            best = {"alpha": a, "val_l1_log": val_l1, "w": w, "mu": mu, "sd": sd}
    return best


def predict_ridge(ridge: dict, rows: dict) -> np.ndarray:
    feats, prior = R.features(rows)
    z = (feats - ridge["mu"]) / ridge["sd"]
    X = np.column_stack([np.ones(len(z)), z])
    return prior * np.exp(X @ ridge["w"])


def loco_feature_head(nyu: dict, cache_nyu: dict[str, np.ndarray], r4a_runs: list[Path],
                      sizes: SizeTable | None = None, min_train: int = LOCO_MIN_TRAIN) -> list[dict]:
    """Leave-one-class-out for EXP-20 r4a head (seed 0) with known and blind (size_unknown=1) priors."""
    import torch
    from edge_distance.feature_head import FeatureDistanceHead, train_head

    head_full, _ = load_feature_head(r4a_runs[0])
    train, val, test = (R.subset(nyu, nyu["split"] == s) for s in ("train", "val", "test"))
    counts = {c: int(np.sum(train["edge_class"] == c)) for c in set(train["edge_class"]) if c}
    out = []
    for c in sorted(k for k, n in counts.items() if n >= min_train):
        tr = R.subset(train, train["edge_class"] != c)
        va = R.subset(val, val["edge_class"] != c)
        te = R.subset(test, test["edge_class"] == c)
        if len(te["distance"]) == 0:
            continue
        x_tr, p_tr, has_tr = aligned(tr, cache_nyu)
        x_va, p_va, has_va = aligned(va, cache_nyu)
        x_te, p_te, has_te = aligned(te, cache_nyu)
        assert has_tr.all() and has_va.all() and has_te.all()
        n_feat = x_tr.shape[1] - len(FEATURE_NAMES)
        torch.manual_seed(0)
        model = FeatureDistanceHead(len(FEATURE_NAMES), n_feat, 32, 16)
        model, hist = train_head(model, x_tr, np.log(tr["distance"]) - np.log(p_tr),
                                 x_va, np.log(va["distance"]) - np.log(p_va), seed=0, verbose=False)
        eval_pairs = [("B2_prior_best", p_te),
                      ("exp20_r4a_held_out", model.predict(x_te, p_te)),
                      ("exp20_r4a_full", head_full.predict(x_te, p_te))]
        if sizes is not None:
            te_blind = R.blind_prior_rows(te, sizes, c, "edge49")
            geom_b, p_blind = R.features(te_blind)
            x_te_blind = np.concatenate([geom_b, x_te[:, len(FEATURE_NAMES):]], 1).astype(np.float32)
            eval_pairs += [("B2_blind_prior", p_blind),
                           ("exp20_r4a_held_out_blind_prior", model.predict(x_te_blind, p_blind))]
        for name, pred in eval_pairs:
            met = distance_metrics(pred, te["distance"])
            out.append({"held_out_class": c, "train_instances_of_class": counts[c],
                        "method": name, "epochs_run": len(hist), **met})
    return out


def probe_neck_class_encoding(nyu: dict, cache_nyu: dict[str, np.ndarray]) -> dict:
    """Linear probe predicting 49 EDGE_CLASSES from frozen 192-d r4a neck features alone."""
    import torch
    from torch import nn

    tr = R.subset(nyu, (nyu["split"] == "train") & (nyu["edge_class"] != ""))
    va = R.subset(nyu, (nyu["split"] == "val") & (nyu["edge_class"] != ""))
    te = R.subset(nyu, (nyu["split"] == "test") & (nyu["edge_class"] != ""))

    cls_to_id = {c: i for i, c in enumerate(EDGE_CLASSES)}
    x_tr, _, _ = aligned(tr, cache_nyu)
    x_va, _, _ = aligned(va, cache_nyu)
    x_te, _, _ = aligned(te, cache_nyu)
    z_tr = x_tr[:, len(FEATURE_NAMES):]
    z_va = x_va[:, len(FEATURE_NAMES):]
    z_te = x_te[:, len(FEATURE_NAMES):]

    mu = z_tr.mean(axis=0)
    sd = z_tr.std(axis=0)
    sd[sd < 1e-6] = 1.0
    z_tr, z_va, z_te = (z_tr - mu) / sd, (z_va - mu) / sd, (z_te - mu) / sd

    y_tr = np.array([cls_to_id[c] for c in tr["edge_class"]], dtype=np.int64)
    y_va = np.array([cls_to_id[c] for c in va["edge_class"]], dtype=np.int64)
    y_te = np.array([cls_to_id[c] for c in te["edge_class"]], dtype=np.int64)

    torch.manual_seed(0)
    probe = nn.Linear(z_tr.shape[1], len(EDGE_CLASSES))
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss()
    xt = torch.as_tensor(z_tr, dtype=torch.float32)
    yt = torch.as_tensor(y_tr, dtype=torch.long)
    xv = torch.as_tensor(z_va, dtype=torch.float32)
    yv = torch.as_tensor(y_va, dtype=torch.long)
    best_acc, best_state = -1.0, None
    for _ in range(150):
        probe.train()
        opt.zero_grad()
        loss = loss_fn(probe(xt), yt)
        loss.backward()
        opt.step()
        probe.eval()
        with torch.no_grad():
            acc = float((probe(xv).argmax(1) == yv).float().mean())
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in probe.state_dict().items()}
    probe.load_state_dict(best_state)
    probe.eval()
    with torch.no_grad():
        logits = probe(torch.as_tensor(z_te, dtype=torch.float32))
        pred = logits.argmax(1).numpy()
        top1 = float((pred == y_te).mean())
        top5 = float((logits.topk(5, dim=1).indices.numpy() == y_te[:, None]).any(1).mean())
    majority = float(np.max(np.bincount(y_te)) / len(y_te))
    return {"n_train": len(y_tr), "n_val": len(y_va), "n_test": len(y_te),
            "test_top1_acc": top1, "test_top5_acc": top5, "majority_class_baseline": majority}


def guard_threshold_ablation(rows: dict, raw_m5: np.ndarray, raw_exp20: np.ndarray,
                             thresholds: tuple[float, ...] = (0.72, 0.75, 0.80),
                             low_m: float = 0.45) -> list[dict]:
    """Compare close-range guard cutoffs and prior vs blend modes on cached raw predictions."""
    _, prior = R.features(rows)
    true = rows["distance"]
    out = []
    for name, raw in (("M5", raw_m5), ("EXP20_r4a_s0", raw_exp20)):
        for mode in ("prior", "blend"):
            for thr in thresholds:
                pred = apply_guard(prior, raw, mode, guard_m=thr, low_m=low_m)
                met = distance_metrics(pred, true)
                out.append({"model": name, "mode": mode, "guard_m": thr, "low_m": low_m, **met})
    return out


def isotropic_pinhole_prior(feats: np.ndarray) -> np.ndarray:
    """Pose-invariant geometric-mean area pinhole prior sqrt(dh * dw) from feature columns."""
    idx_h = FEATURE_NAMES.index("log_prior_h")
    idx_w = FEATURE_NAMES.index("log_prior_w")
    return np.exp(0.5 * (np.asarray(feats[:, idx_h], dtype=np.float64)
                         + np.asarray(feats[:, idx_w], dtype=np.float64))).astype(np.float32)


def isotropic_pinhole_ablation(rows: dict, raw_m5: np.ndarray, raw_exp20: np.ndarray | None = None,
                               guard_m: float = 0.75, low_m: float = 0.45) -> list[dict]:
    """Compare single-axis B2 close-range guard against isotropic area prior sqrt(dh * dw)."""
    feats, prior = R.features(rows)
    iso = isotropic_pinhole_prior(feats)
    true = rows["distance"]
    pairs: list[tuple[str, np.ndarray]] = [
        ("B2_prior", prior),
        ("B2_iso", iso),
        ("M5_b2_guard", apply_guard(prior, raw_m5, "prior", guard_m=guard_m, low_m=low_m)),
        ("M5_iso_guard", apply_guard(iso, raw_m5, "prior", guard_m=guard_m, low_m=low_m)),
    ]
    if raw_exp20 is not None:
        pairs.extend([
            ("EXP20_r4a_s0_b2_guard", apply_guard(prior, raw_exp20, "prior", guard_m=guard_m, low_m=low_m)),
            ("EXP20_r4a_s0_iso_guard", apply_guard(iso, raw_exp20, "prior", guard_m=guard_m, low_m=low_m)),
        ])
    return [{"variant": name, "guard_m": guard_m, "low_m": low_m, **distance_metrics(pred, true)}
            for name, pred in pairs]


def m55_postprocess_estimate() -> dict:
    """Exact op & byte accounting for Cortex-M55 off-NPU tasks (letterbox, decode, NMS, pooling, MLP prep)."""
    # 1. Letterbox 640x480 -> 256x320 (r = min(256/480, 320/640) = 0.50 -> 320x240)
    resize_ops = 320 * 240 * 3 * 4  # bilinear ~4 mul-adds per RGB pixel
    # 2. Decode 1,680 anchors (32*40 + 16*20 + 8*10 = 1280 + 320 + 80 = 1680) x 49 classes
    # With pre-sigmoid logit threshold: logit(0.25) = -1.0986; 1680*49 = 82,320 comparisons!
    n_anchors, n_cls = 1680, 49
    max_cls_scans = n_anchors * n_cls  # 82,320 int8 comparisons (before dequant/sigmoid!)
    # Box decode + sigmoid only for candidates passing threshold (assume <= 50 raw boxes/frame typical, worst-case 300)
    per_box_decode_flops = 4 + 4 + 4 + 6  # sub/add/mul + sigmoid approx
    # 3. Box pooling over exported stride-8 (64, 32, 40) and stride-16 (128, 16, 20) int8 feature maps
    feat_p3_bytes = 64 * 32 * 40  # 81,920 B (80.0 KiB)
    feat_p4_bytes = 128 * 16 * 20  # 40,960 B (40.0 KiB)
    # Worst-case full-frame box pools 1280 cells (P3, 64 ch) + 320 cells (P4, 128 ch) = 122,880 adds
    # Typical indoor object covering 10% of frame: ~128*64 + 32*128 = 12,288 integer adds per box
    typ_pool_adds = int(0.10 * (32 * 40 * 64 + 16 * 20 * 128))
    max_pool_adds = 32 * 40 * 64 + 16 * 20 * 128
    # 4. Feature standardization: 17 geom + 192 pooled = 209 float mul-adds
    return {
        "letterbox_bilinear_ops": resize_ops,
        "anchors": n_anchors,
        "classes": n_cls,
        "logit_threshold_comparisons_int8": max_cls_scans,
        "per_candidate_decode_flops": per_box_decode_flops,
        "exported_feature_maps_bytes": feat_p3_bytes + feat_p4_bytes,
        "exported_feature_maps_kib": (feat_p3_bytes + feat_p4_bytes) / 1024.0,
        "typical_10pct_box_pool_int_adds": typ_pool_adds,
        "worst_case_full_frame_pool_int_adds": max_pool_adds,
        "standardize_float_ops": len(FEATURE_NAMES) + 192,
    }


def audit_asr_and_detectors() -> dict:
    """M4 two-proportion/Wilson CIs + M7 Wilson CIs, McNemar vs Sarvam, and prompt class coverage."""
    # M7: EXP-08 per-clip CSVs
    files = sorted(EXP_ASR.glob("multilingual_2026-10-27_*.csv"))
    clip_files = [p for p in files if "_summary" not in p.name]
    rows_by_backend = {}
    for p in clip_files:
        with open(p, newline="", encoding="utf-8") as f:
            recs = list(csv.DictReader(f))
        if recs:
            rows_by_backend[recs[0]["backend"]] = recs

    sarvam = {r["audio_file"]: (r["correct"] == "True") for r in rows_by_backend["sarvam"]}
    asr_stats = {}
    for bname, recs in sorted(rows_by_backend.items()):
        en = [r["correct"] == "True" for r in recs if r["language"] == "en"]
        hi = [r["correct"] == "True" for r in recs if r["language"] == "hi"]
        all_ok = [r["correct"] == "True" for r in recs]
        en_ci = wilson_ci(sum(en), len(en))
        hi_ci = wilson_ci(sum(hi), len(hi))
        all_ci = wilson_ci(sum(all_ok), len(all_ok))
        # McNemar vs Sarvam
        b_cnt = sum(1 for r in recs if (r["correct"] == "True") and not sarvam[r["audio_file"]])
        c_cnt = sum(1 for r in recs if (r["correct"] != "True") and sarvam[r["audio_file"]])
        p_raw = mcnemar_exact_p(b_cnt, c_cnt) if bname != "sarvam" else 1.0
        asr_stats[bname] = {
            "en": {"k": sum(en), "n": len(en), "acc": en_ci[0], "ci95": [en_ci[1], en_ci[2]]},
            "hi": {"k": sum(hi), "n": len(hi), "acc": hi_ci[0], "ci95": [hi_ci[1], hi_ci[2]]},
            "all": {"k": sum(all_ok), "n": len(all_ok), "acc": all_ci[0], "ci95": [all_ci[1], all_ci[2]]},
            "vs_sarvam_discordant": [b_cnt, c_cnt],
            "mcnemar_p_raw": p_raw,
            "mcnemar_p_bonf6": min(1.0, p_raw * 6) if bname != "sarvam" else 1.0,
        }

    # Prompt coverage vs 49 EDGE_CLASSES
    with open(PROMPTS_CSV, newline="", encoding="utf-8") as f:
        prompts = list(csv.DictReader(f))
    edge_set = set(EDGE_CLASSES)
    covered = sorted({tok for r in prompts for tok in r["object"].split("|") if tok in edge_set})
    non_edge = sorted({r["object"] for r in prompts if not any(t in edge_set for t in r["object"].split("|"))})

    # M4: int8 NYU <= 2 m & NYU all (r4a vs stock yolo26n)
    # 418/1025 vs 408/1025 and 881/2740 vs 840/2740 (read directly from the rate CSVs)
    r4a_csv = PROJECT_ROOT / "research" / "experiments" / "2026-11-14_run4_pretrained" / "detection_rate_nyu_conf0.25_2026-12-07_191855.csv"
    stk_csv = PROJECT_ROOT / "research" / "experiments" / "2026-11-12_chip_fit" / "detection_rate_nyu_conf0.25_2026-11-12_171557.csv"

    def counts_from_rate_csv(path: Path, model_name: str) -> dict:
        with open(path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["model"] == model_name]
        near = [r for r in rows if r["band"] in {"0.45-0.75", "0.75-1.25", "1.25-2"}]
        k_near = sum(int(r["detected"]) for r in near)
        n_near = sum(int(r["instances"]) for r in near)
        k_all = sum(int(r["detected"]) for r in rows)
        n_all = sum(int(r["instances"]) for r in rows)
        return {"near": (k_near, n_near, wilson_ci(k_near, n_near)),
                "all": (k_all, n_all, wilson_ci(k_all, n_all))}

    r4a_c = counts_from_rate_csv(r4a_csv, "grove_r4a_tflite_int8")
    stk_c = counts_from_rate_csv(stk_csv, "grove_yolo26n_tflite_int8")

    def two_prop_p(k1: int, n1: int, k2: int, n2: int) -> float:
        p = (k1 + k2) / (n1 + n2)
        se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
        z = abs(k1 / n1 - k2 / n2) / se if se > 0 else 0.0
        return math.erfc(z / math.sqrt(2.0))

    m4_stats = {
        "r4a_int8_nyu_le2m": {"k": r4a_c["near"][0], "n": r4a_c["near"][1], "rate": r4a_c["near"][2][0], "ci95": list(r4a_c["near"][2][1:])},
        "yolo26n_int8_nyu_le2m": {"k": stk_c["near"][0], "n": stk_c["near"][1], "rate": stk_c["near"][2][0], "ci95": list(stk_c["near"][2][1:])},
        "le2m_two_prop_p": two_prop_p(r4a_c["near"][0], r4a_c["near"][1], stk_c["near"][0], stk_c["near"][1]),
        "r4a_int8_nyu_all": {"k": r4a_c["all"][0], "n": r4a_c["all"][1], "rate": r4a_c["all"][2][0], "ci95": list(r4a_c["all"][2][1:])},
        "yolo26n_int8_nyu_all": {"k": stk_c["all"][0], "n": stk_c["all"][1], "rate": stk_c["all"][2][0], "ci95": list(stk_c["all"][2][1:])},
        "all_two_prop_p": two_prop_p(r4a_c["all"][0], r4a_c["all"][1], stk_c["all"][0], stk_c["all"][1]),
    }
    return {
        "asr": asr_stats,
        "prompt_coverage": {"total_prompts": len(prompts), "covered_edge_classes": covered,
                            "n_covered_edge_classes": len(covered), "total_edge_classes": len(EDGE_CLASSES),
                            "non_edge_prompt_targets": non_edge},
        "detector_int8_nyu": m4_stats,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Post-manuscript rigor & Task-2 ablation checks.")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--detect-csv", type=Path, default=R4A_DETECT_CSV, help="matched NYU detections CSV")
    ap.add_argument("--detect-name", default=None, help="key name for matched NYU detections set")
    ap.add_argument("--export-dir", type=Path, default=None, help="exported dir for --with-features neck extraction")
    ap.add_argument("--board-model", default="r4a")
    ap.add_argument("--board-variant", choices=("onnx_fp32", "tflite_fp32", "tflite_int8"), default="tflite_int8")
    ap.add_argument("--r4a-cache", type=Path, default=R4A_FEAT_CACHE)
    ap.add_argument("--int8-head-runs", nargs="*", type=Path, default=None, help="optional int8-trained feathead dirs")
    args = ap.parse_args(argv)

    import torch

    torch.set_num_threads(2)
    sizes = SizeTable.load(SIZE_TABLE_PATH)
    nyu = R.nyu_outline_rows(sizes)
    nyu_e49 = R.nyu_outline_49_rows(sizes)
    train = R.subset(nyu, nyu["split"] == "train")
    val = R.subset(nyu, nyu["split"] == "val")
    test_all = R.subset(nyu, nyu["split"] == "test")
    test_49_nyu = R.subset(test_all, test_all["edge_class"] != "")
    test_49_e49 = R.subset(nyu_e49, nyu_e49["split"] == "test")
    own = R.owncheck_rows(sizes)
    own_no30 = R.subset(own, own["distance"] > 0.31)
    own_fr = R.owncheck_rows(sizes, all_frames=True)

    # Image IDs / placement IDs for clustered bootstrap
    img_id_49 = np.array([str(k).split(":")[0] for k in test_49_nyu["key"]])
    img_id_all = np.array([str(k).split(":")[0] for k in test_all["key"]])
    pl_id_fr = np.array([str(k).split("/")[1] for k in own_fr["key"]])

    # Load feature caches & trained models
    r4a_cache, r4a_cmeta = load_cache(args.r4a_cache)
    pico_runs = [DISTANCE_RUNS_DIR / f"{s}_feathead" for s in ("2026-11-14_210631", "2026-11-14_210709", "2026-11-14_210717")]
    has_pico = PICO_FEAT_CACHE.is_dir() and all(p.is_dir() for p in pico_runs)
    pico_cache = load_cache(PICO_FEAT_CACHE)[0] if has_pico else None
    pico_heads = [load_feature_head(p)[0] for p in pico_runs] if has_pico else []
    plain_m5 = load_model(latest_runs(None)["plain"])
    r4a_runs = [DISTANCE_RUNS_DIR / f"{s}_feathead" for s in ("2026-12-07_174728", "2026-12-07_190924", "2026-12-07_190930")]
    r4a_heads = [load_feature_head(p)[0] for p in r4a_runs]
    int8_heads = [load_feature_head(p)[0] for p in (args.int8_head_runs or ())]

    # Matched r4a detector rows on NYU test
    det_r4a, det_match = R.nyu_detector_rows(sizes, args.detect_csv)
    img_id_det = np.array([str(k).split(":")[0] for k in det_r4a["key"]])
    if args.export_dir is not None:
        from edge_distance.detector_features import ExportedDetectorFeatures
        from edge_export.grove import resolve_manifest_path

        eman = json.loads((args.export_dir / "manifest.json").read_text(encoding="utf-8"))
        dm = eman["models"][args.board_model]
        fx = ExportedDetectorFeatures(resolve_manifest_path(MODULE_ROOT, dm["files"][args.board_variant]["path"]),
                                      names=dm["names"], hw=tuple(eman["input_hw"]),
                                      strides=tuple(dm.get("strides", (8, 16, 32))))
        x_det_r4a = features_for_rows(det_r4a, None, exported_fx=fx)
    else:
        x_det_r4a = features_for_rows(det_r4a, PROJECT_ROOT / "module3_edge" / r4a_cmeta["detector"]["path"], device="cpu")

    # Feature-aligned inputs
    x49_nyu_r4a, _, _ = aligned(test_49_nyu, r4a_cache["nyu"])
    x49_e49_r4a, _, _ = aligned(test_49_e49, r4a_cache["nyu"])
    x49_pico = aligned(test_49_e49, pico_cache["nyu"])[0] if pico_cache else None
    xown_r4a, _, _ = aligned(own, r4a_cache["owncheck"])
    xno30_r4a, _, _ = aligned(own_no30, r4a_cache["owncheck"])
    xfr_r4a, _, _ = aligned(own_fr, r4a_cache["owncheck_frames"])

    # Baselines B0, B2, Ridge, DirectMLP (3 seeds), DirectMLP + neck (3 seeds)
    area_rule_nyu = AreaRule().fit(train["cls"], R.area_fraction(train), train["distance"])
    t49 = R.subset(train, train["edge_class"] != "")
    area_rule_49 = AreaRule()
    area_rule_49.shared = AreaRule._fit(np.log(R.area_fraction(train)), np.log(train["distance"]))
    area_rule_49.per_class = AreaRule().fit(t49["edge_class"], R.area_fraction(t49), t49["distance"]).per_class
    ridge = fit_ridge_17(train, val)
    direct_3s = [train_mlp_variant(train, val, hidden=32, seed=s, direct_log=True) for s in (0, 1, 2)]
    direct_feat_3s = [train_feature_variant(train, val, r4a_cache["nyu"], seed=s, direct_log=True) for s in (0, 1, 2)]

    # 3-seed standard M5, cap-matched M5, 16-feat M5 (no conf), and 16-feat EXP-20 (no conf)
    m5_3s = [train_mlp_variant(train, val, hidden=32, seed=s) for s in (0, 1, 2)]
    m5_cap = [train_mlp_variant(train, val, hidden=63, seed=s) for s in (0, 1, 2)]
    m5_noconf_3s = [train_mlp_variant(train, val, hidden=32, seed=s, drop_conf=True) for s in (0, 1, 2)]
    exp20_noconf_3s = [train_feature_variant(train, val, r4a_cache["nyu"], seed=s, drop_conf=True) for s in (0, 1, 2)]

    # Predictions dict for each evaluation set
    def eval_set_ci(rows: dict, x_r4a: np.ndarray | None, x_pico: np.ndarray | None,
                    clusters: np.ndarray | None, area_rule: AreaRule) -> dict:
        feats, prior = R.features(rows)
        feats_nc = drop_confidence(feats)
        true = rows["distance"]
        preds = {
            "B0_area": area_rule.predict(rows["cls"], R.area_fraction(rows)),
            "B2_prior": prior,
            "Ridge17_prior": apply_guard(prior, predict_ridge(ridge, rows), "prior"),
            "Ridge17_none": predict_ridge(ridge, rows),
            "M5_saved_prior": apply_guard(prior, plain_m5.predict(feats, prior), "prior"),
            "M5_saved_blend": apply_guard(prior, plain_m5.predict(feats, prior), "blend"),
            "M5_saved_none": plain_m5.predict(feats, prior),
        }
        for s, (m, _) in enumerate(direct_3s):
            p = predict_mlp(m, rows, direct_log=True)
            preds[f"DirectMLP_s{s}_prior"] = apply_guard(prior, p, "prior")
            preds[f"DirectMLP_s{s}_none"] = p
        preds["DirectMLP_prior"] = preds["DirectMLP_s0_prior"]
        preds["DirectMLP_none"] = preds["DirectMLP_s0_none"]
        for s, (m, _) in enumerate(m5_3s):
            preds[f"M5_h32_s{s}_prior"] = apply_guard(prior, m.predict(feats, prior), "prior")
            preds[f"M5_h32_s{s}_none"] = m.predict(feats, prior)
        for s, (m, _) in enumerate(m5_cap):
            preds[f"M5_cap63_s{s}_prior"] = apply_guard(prior, m.predict(feats, prior), "prior")
            preds[f"M5_cap63_s{s}_none"] = m.predict(feats, prior)
        for s, (m, _) in enumerate(m5_noconf_3s):
            preds[f"M5_no_conf_s{s}_prior"] = apply_guard(prior, m.predict(feats_nc, prior), "prior")
            preds[f"M5_no_conf_s{s}_none"] = m.predict(feats_nc, prior)
        if x_pico is not None:
            for s, h in enumerate(pico_heads):
                preds[f"EXP20_pico_s{s}_prior"] = apply_guard(prior, h.predict(x_pico, prior), "prior")
        if x_r4a is not None:
            for s, h in enumerate(r4a_heads):
                preds[f"EXP20_r4a_s{s}_prior"] = apply_guard(prior, h.predict(x_r4a, prior), "prior")
                preds[f"EXP20_r4a_s{s}_none"] = h.predict(x_r4a, prior)
            for s, (h, _) in enumerate(direct_feat_3s):
                p = predict_feature_head(h, x_r4a, prior, direct_log=True)
                preds[f"DirectMLP_feat_s{s}_prior"] = apply_guard(prior, p, "prior")
                preds[f"DirectMLP_feat_s{s}_none"] = p
            for s, (h, _) in enumerate(exp20_noconf_3s):
                p = predict_feature_head(h, x_r4a, prior, drop_conf=True)
                preds[f"EXP20_no_conf_s{s}_prior"] = apply_guard(prior, p, "prior")
                preds[f"EXP20_no_conf_s{s}_none"] = p
            for s, h in enumerate(int8_heads):
                preds[f"EXP20_int8_s{s}_prior"] = apply_guard(prior, h.predict(x_r4a, prior), "prior")
                preds[f"EXP20_int8_s{s}_none"] = h.predict(x_r4a, prior)

        out = {}
        base_err = preds["M5_saved_prior"] - true
        for name, p in preds.items():
            err = p - true
            pt_i, lo_i, hi_i = bootstrap_mae_ci(err, None)
            met = distance_metrics(p, true)
            rec = {"n": met["n"], "mae_m": pt_i, "median_ae_m": met["median_ae_m"], "ci95_inst": [lo_i, hi_i],
                   "absrel": met["absrel"], "delta_1_25": met["delta_1_25"], "bucket_acc": met["bucket_acc"],
                   "reach_precision": met["reach_precision"], "reach_recall": met["reach_recall"],
                   "reach_f1": met["reach_f1"]}
            if clusters is not None:
                _, lo_c, hi_c = bootstrap_mae_ci(err, clusters)
                rec["ci95_cluster"] = [lo_c, hi_c]
            if name != "M5_saved_prior":
                d_pt, d_lo, d_hi = bootstrap_diff_ci(err, base_err, clusters)
                rec["diff_vs_M5_prior"] = [d_pt, d_lo, d_hi]
            out[name] = rec
        return out

    det_key = args.detect_name or f"nyu_test_r4a_det_{det_match['matched']}"
    ci_results = {
        "nyu_test_all_10308": eval_set_ci(test_all, None, None, img_id_all, area_rule_nyu),
        "nyu_test_49_nyu_2740": eval_set_ci(test_49_nyu, x49_nyu_r4a, None, img_id_49, area_rule_nyu),
        "nyu_test_49_edge49_2740": eval_set_ci(test_49_e49, x49_e49_r4a, x49_pico, img_id_49, area_rule_49),
        det_key: eval_set_ci(det_r4a, x_det_r4a, None, img_id_det, area_rule_49),
        "owncheck_28": eval_set_ci(own, xown_r4a, None, None, area_rule_49),
        "owncheck_no30_24": eval_set_ci(own_no30, xno30_r4a, None, None, area_rule_49),
        "owncheck_frames_558": eval_set_ci(own_fr, xfr_r4a, None, pl_id_fr, area_rule_49),
    }

    # Guard threshold ablation (0.72 vs 0.75 vs 0.80 m; prior vs blend)
    guard_ablation = {
        "nyu_test_all_10308": guard_threshold_ablation(
            test_all,
            plain_m5.predict(R.features(test_all)[0], R.features(test_all)[1]),
            plain_m5.predict(R.features(test_all)[0], R.features(test_all)[1]),
        )[:6],
        "nyu_test_49_edge49_2740": guard_threshold_ablation(
            test_49_e49,
            plain_m5.predict(R.features(test_49_e49)[0], R.features(test_49_e49)[1]),
            r4a_heads[0].predict(x49_e49_r4a, R.features(test_49_e49)[1]),
        ),
        "owncheck_28": guard_threshold_ablation(
            own,
            plain_m5.predict(R.features(own)[0], R.features(own)[1]),
            r4a_heads[0].predict(xown_r4a, R.features(own)[1]),
        ),
        "owncheck_frames_558": guard_threshold_ablation(
            own_fr,
            plain_m5.predict(R.features(own_fr)[0], R.features(own_fr)[1]),
            r4a_heads[0].predict(xfr_r4a, R.features(own_fr)[1]),
        ),
    }
    iso_guard_ablation = {
        "nyu_test_all_10308": isotropic_pinhole_ablation(
            test_all, plain_m5.predict(R.features(test_all)[0], R.features(test_all)[1]), None,
        ),
        "nyu_test_49_edge49_2740": isotropic_pinhole_ablation(
            test_49_e49,
            plain_m5.predict(R.features(test_49_e49)[0], R.features(test_49_e49)[1]),
            r4a_heads[0].predict(x49_e49_r4a, R.features(test_49_e49)[1]),
        ),
        det_key: isotropic_pinhole_ablation(
            det_r4a,
            plain_m5.predict(R.features(det_r4a)[0], R.features(det_r4a)[1]),
            r4a_heads[0].predict(x_det_r4a, R.features(det_r4a)[1]),
        ),
        "owncheck_28": isotropic_pinhole_ablation(
            own,
            plain_m5.predict(R.features(own)[0], R.features(own)[1]),
            r4a_heads[0].predict(xown_r4a, R.features(own)[1]),
        ),
        "owncheck_no30_24": isotropic_pinhole_ablation(
            own_no30,
            plain_m5.predict(R.features(own_no30)[0], R.features(own_no30)[1]),
            r4a_heads[0].predict(xno30_r4a, R.features(own_no30)[1]),
        ),
        "owncheck_frames_558": isotropic_pinhole_ablation(
            own_fr,
            plain_m5.predict(R.features(own_fr)[0], R.features(own_fr)[1]),
            r4a_heads[0].predict(xfr_r4a, R.features(own_fr)[1]),
        ),
    }

    # LOCO for EXP-20 r4a (with known & blind-prior controls)
    loco_r4a = loco_feature_head(nyu, r4a_cache["nyu"], r4a_runs, sizes=sizes)
    probe = probe_neck_class_encoding(nyu, r4a_cache["nyu"])
    m55 = m55_postprocess_estimate()
    audits = audit_asr_and_detectors()

    payload = {
        "script": "module3_edge/edge_distance/rigor_checks.py",
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "detect_csv": args.detect_csv.name,
        "export_dir": str(args.export_dir) if args.export_dir else "",
        "model_params": {
            "M5_h32": n_params(m5_3s[0][0]),
            "M5_no_conf_h32": n_params(m5_noconf_3s[0][0]),
            "M5_cap63": n_params(m5_cap[0][0]),
            "EXP20_r4a": sum(p.numel() for p in r4a_heads[0].parameters()),
            "EXP20_no_conf": sum(p.numel() for p in exp20_noconf_3s[0][0].parameters()),
            "Ridge17_best_alpha": ridge["alpha"],
            "Ridge17_val_l1_log": ridge["val_l1_log"],
            "DirectMLP_best_val_l1_log": min(h["val_l1_log"] for h in direct_3s[0][1]),
            "DirectMLP_feat_best_val_l1_log": min(h["val_l1_log"] for h in direct_feat_3s[0][1]),
        },
        "ci_and_baselines": ci_results,
        "guard_ablation": guard_ablation,
        "isotropic_guard_ablation": iso_guard_ablation,
        "loco_exp20_r4a": loco_r4a,
        "neck_class_probe": probe,
        "m55_postprocess_estimate": m55,
        "audits": audits,
    }

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    json_p = args.out / f"rigor_verification_{stamp}.json"
    md_p = args.out / f"rigor_verification_{stamp}.md"
    json_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        f"# Post-Manuscript Rigor Verification ({stamp})",
        "",
        "## 1. Model Capacities & Tabular Baselines",
        f"- `M5_h32`: **{payload['model_params']['M5_h32']}** params (`no_conf`: {payload['model_params']['M5_no_conf_h32']}); capacity-matched `M5_cap63`: **{payload['model_params']['M5_cap63']}** params vs `EXP-20 r4a`: **{payload['model_params']['EXP20_r4a']}** (`no_conf`: {payload['model_params']['EXP20_no_conf']}).",
        f"- `Ridge17` best alpha={ridge['alpha']}, val L1-log={ridge['val_l1_log']:.4f}; `DirectMLP` val L1-log={payload['model_params']['DirectMLP_best_val_l1_log']:.4f}; `DirectMLP+neck` val L1-log={payload['model_params']['DirectMLP_feat_best_val_l1_log']:.4f}.",
        "",
        "## 2. Key Distance Comparisons with 95% Bootstrap CIs (Clustered by Image/Placement)",
    ]
    methods_summary = (
        "B0_area", "B2_prior", "Ridge17_prior",
        "DirectMLP_s0_prior", "DirectMLP_s1_prior", "DirectMLP_s2_prior",
        "DirectMLP_feat_s0_prior", "DirectMLP_feat_s1_prior", "DirectMLP_feat_s2_prior",
        "M5_saved_none", "M5_saved_prior", "M5_saved_blend",
        "M5_cap63_s0_prior", "M5_cap63_s1_prior", "M5_cap63_s2_prior",
        "M5_no_conf_s0_prior", "M5_no_conf_s1_prior", "M5_no_conf_s2_prior",
        "EXP20_r4a_s0_prior", "EXP20_r4a_s1_prior", "EXP20_r4a_s2_prior",
        "EXP20_no_conf_s0_prior", "EXP20_no_conf_s1_prior", "EXP20_no_conf_s2_prior",
        "EXP20_int8_s0_prior", "EXP20_int8_s1_prior", "EXP20_int8_s2_prior",
    )
    for sname in ("nyu_test_all_10308", "nyu_test_49_nyu_2740", "nyu_test_49_edge49_2740",
                  det_key, "owncheck_28", "owncheck_frames_558"):
        lines.append(f"\n### {sname}")
        lines.append("| Method | MAE (m) | Med. AE (m) | 95% CI | Diff vs M5+g [95% CI] | AbsRel | δ<1.25 | Bucket | Reach P/R/F1 |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for m in methods_summary:
            r = ci_results[sname].get(m)
            if not r:
                continue
            ci = r.get("ci95_cluster", r["ci95_inst"])
            d = r.get("diff_vs_M5_prior")
            dstr = f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]" if d else "ref"
            rp, rr, rf = (f"{r[k]:.3f}" if r.get(k) is not None else "—"
                          for k in ("reach_precision", "reach_recall", "reach_f1"))
            med = f"{r['median_ae_m']:.3f}" if r.get("median_ae_m") is not None else "—"
            bkt = f"{r['bucket_acc']:.3f}" if r.get("bucket_acc") is not None else "—"
            lines.append(f"| {m} | {r['mae_m']:.3f} | {med} | [{ci[0]:.3f}, {ci[1]:.3f}] | {dstr} | {r['absrel']:.3f} | {r['delta_1_25']:.3f} | {bkt} | {rp}/{rr}/{rf} |")

    by_cls = {}
    for r in loco_r4a:
        by_cls.setdefault(r["held_out_class"], {})[r["method"]] = r
    wins = sum(1 for v in by_cls.values() if v["exp20_r4a_held_out"]["mae_m"] < v["B2_prior_best"]["mae_m"])
    wins_blind = sum(1 for v in by_cls.values()
                     if v["exp20_r4a_held_out_blind_prior"]["mae_m"] < v["B2_blind_prior"]["mae_m"])
    lines += [
        "",
        f"## 3. EXP-20 r4a Leave-One-Class-Out (16 classes): beats B2 on **{wins}/{len(by_cls)}** (known prior) and **{wins_blind}/{len(by_cls)}** (blind prior)",
        "| Class | n | B2 MAE | EXP-20 held-out | B2 blind | EXP-20 blind | EXP-20 full |",
        "|---|---|---|---|---|---|---|",
    ]
    for c, v in sorted(by_cls.items()):
        lines.append(f"| {c} | {v['B2_prior_best']['n']} | {v['B2_prior_best']['mae_m']:.3f} | "
                     f"{v['exp20_r4a_held_out']['mae_m']:.3f} | {v['B2_blind_prior']['mae_m']:.3f} | "
                     f"{v['exp20_r4a_held_out_blind_prior']['mae_m']:.3f} | {v['exp20_r4a_full']['mae_m']:.3f} |")

    lines += [
        "",
        "## 4. Neck-Feature Linear Class Probe (192-d r4a features -> 49 classes)",
        f"- Test top-1 accuracy: **{probe['test_top1_acc']:.3f}**, top-5: **{probe['test_top5_acc']:.3f}** "
        f"(majority baseline {probe['majority_class_baseline']:.3f}, n={probe['n_test']}).",
        "",
        "## 5. Analytical Cortex-M55 Off-NPU Post-Processing Estimate",
        f"- Logit threshold comparisons (1,680 x 49): **{m55['logit_threshold_comparisons_int8']:,}** int8 ops",
        f"- Exported stride-8/16 feature maps RAM footprint: **{m55['exported_feature_maps_kib']:.1f} KiB**",
        f"- Box pooling (10% frame box): **{m55['typical_10pct_box_pool_int_adds']:,}** int adds "
        f"(worst-case full frame: {m55['worst_case_full_frame_pool_int_adds']:,})",
        "",
        "## 6. M4 & M7 Audits",
        f"- `r4a` int8 NYU <=2m: **{audits['detector_int8_nyu']['r4a_int8_nyu_le2m']['k']}/{audits['detector_int8_nyu']['r4a_int8_nyu_le2m']['n']}** "
        f"= {audits['detector_int8_nyu']['r4a_int8_nyu_le2m']['rate']:.3f} vs stock YOLO26n "
        f"**{audits['detector_int8_nyu']['yolo26n_int8_nyu_le2m']['k']}/{audits['detector_int8_nyu']['yolo26n_int8_nyu_le2m']['n']}** "
        f"= {audits['detector_int8_nyu']['yolo26n_int8_nyu_le2m']['rate']:.3f} (two-proportion p={audits['detector_int8_nyu']['le2m_two_prop_p']:.3f}).",
        f"- Speech prompts cover **{audits['prompt_coverage']['n_covered_edge_classes']}/{audits['prompt_coverage']['total_edge_classes']}** "
        f"closed-set EDGE_CLASSES ({', '.join(audits['prompt_coverage']['covered_edge_classes'])}).",
        "",
        "## 7. Guard Threshold Sensitivity (`0.72` vs `0.75` vs `0.80` m, `prior` vs `blend`)",
    ]
    for sname, rows_g in guard_ablation.items():
        lines.append(f"\n### {sname}")
        lines.append("| Model | Mode | Guard (m) | MAE (m) | Med. AE (m) | AbsRel | δ<1.25 | Bucket | Reach P/R/F1 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
        for g in rows_g:
            rp, rr, rf = (f"{g[k]:.3f}" if g.get(k) is not None else "—"
                          for k in ("reach_precision", "reach_recall", "reach_f1"))
            lines.append(f"| {g['model']} | {g['mode']} | {g['guard_m']:.2f} | {g['mae_m']:.3f} | {g['median_ae_m']:.3f} | "
                         f"{g['absrel']:.3f} | {g['delta_1_25']:.3f} | {g['bucket_acc']:.3f} | {rp}/{rr}/{rf} |")
    lines.extend(["", "## 8. Isotropic Area Pinhole Guard Ablation (`B2_iso = sqrt(dh * dw)` at `guard = 0.75 m`)"])
    for sname, rows_iso in iso_guard_ablation.items():
        lines.append(f"\n### {sname}")
        lines.append("| Variant | n | MAE (m) | Med. AE (m) | AbsRel | δ<1.25 | Bucket | Reach P/R/F1 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
        for g in rows_iso:
            rp, rr, rf = (f"{g[k]:.3f}" if g.get(k) is not None else "—"
                          for k in ("reach_precision", "reach_recall", "reach_f1"))
            lines.append(f"| {g['variant']} | {g['n']} | {g['mae_m']:.3f} | {g['median_ae_m']:.3f} | "
                         f"{g['absrel']:.3f} | {g['delta_1_25']:.3f} | {g['bucket_acc']:.3f} | {rp}/{rr}/{rf} |")
    md_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {json_p}")
    print(f"wrote {md_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
