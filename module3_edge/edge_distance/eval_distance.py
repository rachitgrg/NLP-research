# edge_distance/eval_distance.py
# ─────────────────────────────────────────────────────────────
# Module 3 – evaluate distance methods (WORK.md M5 steps 5–6, EXP-14).
#
# Methods (same rows for all):
#   B0_area        per-class log-linear area → distance, fitted on NYU train;
#                  within reach = phase-1 area rule (box ≥ 22 % of the frame)
#   B1_prior_h     pinhole from the box height
#   B2_prior_best  pinhole, height unless cut off at top/bottom
#   ours_<variant>_<guard>   B2 × learned correction (plain / jitter
#                  model) with the close-range guard none / prior / blend
# Test sets:
#   nyu_test_outline        NYU-Edge v1 test, outline boxes, all classes
#   nyu_test_outline_49     the same rows, only instances of the 49 classes
#   nyu_test_yolo           NYU-Edge v1 test, YOLO26n boxes matched to the
#                           49-class outlines (IoU ≥ 0.5), "edge49" sizes
#   owncheck                OwnCheck v1, reviewed frame-1 boxes, own camera
#   owncheck_without_0.30   the same without the 0.30 m placements
#   owncheck_frames         OwnCheck v1, every frame with a YOLO26n target box
# Metrics (metrics.py) overall, per distance band and per class.
# Leave-one-class-out: for each of the 49 classes with ≥ 30 NYU training
# instances, a plain model trained without that class (train and val) is
# tested on that class's test instances, next to B2 and the full model.
#
# Output (never overwrites) in research/experiments/2026-11-10_distance_model/:
#   distance_eval_<stamp>.csv     set, method, group, metrics (long table)
#   distance_eval_<stamp>.json    summary, settings, model runs, data versions
#   loco_<stamp>.csv              leave-one-class-out
#   owncheck_predictions_<stamp>.csv   every OwnCheck placement, every method
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_distance\eval_distance.py [--runs <stamp>] [--no-loco]
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import (  # noqa: E402
    CLOSE_RANGE_GUARD_M, CLOSE_RANGE_LOW_M, DISTANCE_RUNS_DIR, MODULE_ROOT, NYU_EDGE_DIR, NYU_EDGE_VERSION_DIR,
    OWNCHECK_DIR, PROJECT_ROOT, SIZE_TABLE_PATH, distance_band,
)
from edge_distance import rows as R  # noqa: E402
from edge_distance.baselines import AreaRule  # noqa: E402
from edge_distance.features import SizeTable  # noqa: E402
from edge_distance.metrics import distance_metrics  # noqa: E402

OUT_DIR = PROJECT_ROOT / "research" / "experiments" / "2026-11-10_distance_model"
GUARDS = ("none", "prior", "blend")
LOCO_MIN_TRAIN = 30


def predictions(rows: dict, area_rule: AreaRule, models: dict) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """method → (predicted distance, within-reach override or None)."""
    from edge_distance.model import apply_guard

    feats, prior_best = R.features(rows)
    b = rows["box"]
    cam = rows["cam"]
    prior_h = rows["size_h"] * cam.fy / (b[:, 3] - b[:, 1])
    area = R.area_fraction(rows)
    out = {"B0_area": (area_rule.predict(rows["cls"], area), AreaRule.within_reach(area)),
           "B1_prior_h": (prior_h, None), "B2_prior_best": (prior_best, None)}
    for variant, model in models.items():
        d = model.predict(feats, prior_best)
        for g in GUARDS:
            out[f"ours_{variant}_{g}"] = (apply_guard(prior_best, d, g), None)
    return out


def evaluate(set_name: str, rows: dict, preds: dict) -> list[dict]:
    """Long rows: one per (method, group)."""
    true = rows["distance"]
    bands = np.array([distance_band(d) for d in true])
    groups = [("all", "all", np.ones(len(true), bool))]
    groups += [("band", b, bands == b) for b in sorted(set(bands))]
    groups += [("class", c, rows["cls"] == c) for c in sorted(set(rows["cls"]))]
    out = []
    for method, (pred, reach) in preds.items():
        for gtype, gname, m in groups:
            met = distance_metrics(pred[m], true[m], None if reach is None else reach[m])
            out.append({"set": set_name, "method": method, "group_type": gtype, "group": gname, **met})
    return out


def latest_runs(stamp: str | None) -> dict[str, Path]:
    runs = {}
    for variant in ("plain", "jitter"):
        cands = sorted(DISTANCE_RUNS_DIR.glob(f"{stamp or '*'}_{variant}"))
        if not cands:
            raise SystemExit(f"no {variant} run in {DISTANCE_RUNS_DIR}: run train_distance.py first")
        runs[variant] = cands[-1]
    return runs


def load_model(run: Path):
    import torch

    from edge_distance.model import DistanceMLP

    m = DistanceMLP()
    m.load_state_dict(torch.load(run / "model.pt", weights_only=True))
    m.eval()
    return m


def loco(nyu: dict, models_full: dict, min_train: int = LOCO_MIN_TRAIN) -> list[dict]:
    from edge_distance.train_distance import DEFAULTS, train_model

    train, val, test = (R.subset(nyu, nyu["split"] == s) for s in ("train", "val", "test"))
    counts = {c: int(np.sum(train["edge_class"] == c)) for c in set(train["edge_class"]) if c}
    out = []
    for c in sorted(k for k, n in counts.items() if n >= min_train):
        tr, va = R.subset(train, train["edge_class"] != c), R.subset(val, val["edge_class"] != c)
        te = R.subset(test, test["edge_class"] == c)
        if len(te["distance"]) == 0:
            continue
        model, hist = train_model(tr, va, **DEFAULTS)
        feats, prior = R.features(te)
        for name, pred in (("B2_prior_best", prior), ("ours_plain_held_out", model.predict(feats, prior)),
                           ("ours_plain_full", models_full["plain"].predict(feats, prior))):
            met = distance_metrics(pred, te["distance"])
            out.append({"held_out_class": c, "train_instances_of_class": counts[c], "method": name,
                        "epochs_run": len(hist), **met})
        print(f"  LOCO {c}: n_test {len(te['distance'])}", flush=True)
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=MODULE_ROOT).stdout.strip()
    except OSError:
        return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate distance methods (EXP-14).")
    ap.add_argument("--runs", default=None, help="run stamp YYYY-MM-DD_HHMMSS (default: latest)")
    ap.add_argument("--detections", type=Path, default=None, help="detect_nyu.py CSV (default: latest)")
    ap.add_argument("--no-loco", action="store_true")
    args = ap.parse_args(argv)

    import torch

    torch.set_num_threads(2)
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {k: OUT_DIR / f"{k}_{stamp}.{ext}" for k, ext in
             (("distance_eval", "csv"), ("loco", "csv"), ("owncheck_predictions", "csv"))}
    jpath = OUT_DIR / f"distance_eval_{stamp}.json"
    if any(p.exists() for p in [*paths.values(), jpath]):
        raise SystemExit("output exists; refusing to overwrite")

    sizes = SizeTable.load(SIZE_TABLE_PATH)
    runs = latest_runs(args.runs)
    models = {v: load_model(p) for v, p in runs.items()}
    det_csv = args.detections or sorted((NYU_EDGE_DIR / "detections").glob("yolo26n_test_*.csv"))[-1]

    nyu = R.nyu_outline_rows(sizes)
    train = R.subset(nyu, nyu["split"] == "train")
    rule_nyu = AreaRule().fit(train["cls"], R.area_fraction(train), train["distance"])
    t49 = R.subset(train, train["edge_class"] != "")
    rule_49 = AreaRule()
    rule_49.shared = AreaRule._fit(np.log(R.area_fraction(train)), np.log(train["distance"]))
    rule_49.per_class = AreaRule().fit(t49["edge_class"], R.area_fraction(t49), t49["distance"]).per_class

    test = R.subset(nyu, nyu["split"] == "test")
    test49 = R.subset(test, test["edge_class"] != "")
    yolo, match = R.nyu_detector_rows(sizes, det_csv)
    own = R.owncheck_rows(sizes)
    own_frames = R.owncheck_rows(sizes, all_frames=True)
    sets = [("nyu_test_outline", test, rule_nyu), ("nyu_test_outline_49", test49, rule_nyu),
            ("nyu_test_yolo", yolo, rule_49), ("owncheck", own, rule_49),
            ("owncheck_without_0.30", R.subset(own, own["distance"] > 0.31), rule_49),
            ("owncheck_frames", own_frames, rule_49)]

    long_rows, summary = [], {}
    for name, rows, rule in sets:
        preds = predictions(rows, rule, models)
        ev = evaluate(name, rows, preds)
        long_rows += ev
        summary[name] = {r["method"]: {k: r[k] for k in ("n", "mae_m", "median_ae_m", "absrel", "delta_1_25",
                                                          "reach_precision", "reach_recall", "reach_f1", "bucket_acc")
                                       if k in r} for r in ev if r["group_type"] == "all"}
        if name == "owncheck":
            pred_rows = []
            for i in range(len(rows["distance"])):
                pred_rows.append({"placement_id": rows["key"][i], "class": rows["cls"][i],
                                  "distance_m": rows["distance"][i],
                                  **{m: round(float(p[i]), 4) for m, (p, _) in preds.items()}})
            _write_csv(paths["owncheck_predictions"], pred_rows)
        print(f"{name}: n {len(rows['distance'])}", flush=True)
    _write_csv(paths["distance_eval"], long_rows)
    loco_rows = [] if args.no_loco else loco(nyu, models)
    if loco_rows:
        _write_csv(paths["loco"], loco_rows)

    meta = {"script": "module3_edge/edge_distance/eval_distance.py", "date": dt.datetime.now().isoformat(timespec="seconds"),
            "git_commit": _git_commit(), "model_runs": {v: p.name for v, p in runs.items()},
            "model_configs": {v: {k: json.loads((p / "config.json").read_text())[k] for k in
                                  ("n_params", "best_epoch", "best_val_l1_log", "jitter_frac")} for v, p in runs.items()},
            "data": {"nyu": f"NYU-Edge v1 ({NYU_EDGE_VERSION_DIR.name}, manifest sha in EXP-13)",
                     "owncheck": f"OwnCheck v1 ({(OWNCHECK_DIR / 'v1').name})", "size_table": SIZE_TABLE_PATH.name,
                     "nyu_detections": det_csv.name, "yolo_matching": match},
            "guard": {"guard_m": CLOSE_RANGE_GUARD_M, "low_m": CLOSE_RANGE_LOW_M},
            "area_rule": {"nyu_classes_with_own_fit": len(rule_nyu.per_class),
                          "edge49_classes_with_own_fit": sorted(rule_49.per_class)},
            "summary": summary, "files": {k: p.name for k, p in paths.items()}}
    jpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({s: {m: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}
                          for m, d in ms.items() if m in ("B0_area", "B1_prior_h", "B2_prior_best", "ours_plain_none",
                                                          "ours_plain_blend", "ours_jitter_none", "ours_jitter_blend")}
                      for s, ms in summary.items()}, indent=1))
    print(f"wrote {jpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
