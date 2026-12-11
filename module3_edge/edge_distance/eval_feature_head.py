# edge_distance/eval_feature_head.py
# ─────────────────────────────────────────────────────────────
# Module 3 – geometry-only (M5) vs feature-aware (EXP-20) distance, on the
# same rows, with the same metrics (metrics.py, Appendix A of WORK.md).
#
# Methods: B2_prior_best (pinhole), ours_plain_<guard> (M5 plain MLP),
# ours_feat_<guard> (feature head), guards none / prior.
# Sets: nyu_test_outline_49, owncheck (reviewed boxes), owncheck_frames
# (every frame's YOLO26n box), owncheck_without_0.30.
# Groups: all, distance band, class.
#
# Output (never overwrites): research/experiments/2026-11-14_distance_head/
#   distance_head_eval_<stamp>.csv (long table) / .json (summary, inputs)
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_distance\eval_feature_head.py --features <cache dir> --run <…_feathead dir>
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import PROJECT_ROOT, SIZE_TABLE_PATH  # noqa: E402
from edge_distance import rows as R  # noqa: E402
from edge_distance.features import SizeTable  # noqa: E402

OUT_DIR = PROJECT_ROOT / "research" / "experiments" / "2026-11-14_distance_head"
GUARDS = ("none", "prior")


def predictions(rows: dict, x_feat: np.ndarray, plain_model, feat_model) -> dict[str, np.ndarray]:
    from edge_distance.model import apply_guard

    geom, prior = R.features(rows)
    d_plain = plain_model.predict(geom, prior)
    d_feat = feat_model.predict(x_feat, prior)
    out = {"B2_prior_best": prior}
    for g in GUARDS:
        out[f"ours_plain_{g}"] = apply_guard(prior, d_plain, g)
        out[f"ours_feat_{g}"] = apply_guard(prior, d_feat, g)
    return out


def evaluate(set_name: str, rows: dict, preds: dict[str, np.ndarray]) -> list[dict]:
    from edge_config.config import distance_band
    from edge_distance.metrics import distance_metrics

    true = rows["distance"]
    bands = np.array([distance_band(d) for d in true])
    groups = [("all", "all", np.ones(len(true), bool))]
    groups += [("band", b, bands == b) for b in sorted(set(bands))]
    groups += [("class", c, rows["cls"] == c) for c in sorted(set(rows["cls"]))]
    return [{"set": set_name, "method": m, "group_type": gt, "group": gn, **distance_metrics(p[mask], true[mask])}
            for m, p in preds.items() for gt, gn, mask in groups]


def load_feature_head(run: Path):
    import torch

    from edge_distance.feature_head import FeatureDistanceHead

    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    m = FeatureDistanceHead(cfg["n_geom"], cfg["n_feat"], cfg["hidden"], cfg["feat_proj"])
    m.load_state_dict(torch.load(run / "model.pt", weights_only=True))
    m.eval()
    return m, cfg


def features_for_rows(rows: dict, detector_weights: Path | None, device: str = "cpu",
                      exported_fx=None) -> np.ndarray:
    """Extract concatenated [17 geom, pooled detector neck] features directly at `rows['box']`."""
    from edge_distance.build_feature_cache import extract_set, nyu_image
    from edge_distance.detector_features import DetectorFeatures

    geom, _ = R.features(rows)
    fx = exported_fx if exported_fx is not None else DetectorFeatures(detector_weights, device=device)
    img = extract_set(fx, rows, nyu_image, "detect")
    return np.concatenate([geom, img], 1).astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M5 vs feature-aware distance head (EXP-20).")
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True, help="…_feathead run folder")
    ap.add_argument("--plain-run", default=None, help="M5 run stamp (default latest)")
    ap.add_argument("--detect-csv", type=Path, default=None, help="optional NYU detections CSV to evaluate on real detector boxes")
    ap.add_argument("--detect-name", default="nyu_test_pico", help="set name for --detect-csv")
    ap.add_argument("--detector-weights", type=Path, default=None, help="detector .pt for --detect-csv (default: feature cache detector)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)

    from edge_config.config import MODULE_ROOT
    from edge_distance.eval_distance import latest_runs, load_model
    from edge_distance.train_feature_head import aligned, load_cache

    cache, cmeta = load_cache(args.features)
    feat_model, fcfg = load_feature_head(args.run)
    plain_run = latest_runs(args.plain_run)["plain"]
    plain = load_model(plain_run)
    sizes = SizeTable.load(SIZE_TABLE_PATH)
    nyu = R.nyu_outline_rows(sizes)
    test = R.subset(nyu, nyu["split"] == "test")
    own = R.owncheck_rows(sizes)
    sets = {"nyu_test_outline_49": (R.subset(test, test["edge_class"] != ""), "nyu"),
            "owncheck": (own, "owncheck"),
            "owncheck_without_0.30": (R.subset(own, own["distance"] > 0.31), "owncheck"),
            "owncheck_frames": (R.owncheck_rows(sizes, all_frames=True), "owncheck_frames")}
    long_rows, summary = [], {}
    for name, (rows, cache_set) in sets.items():
        x, _, has = aligned(rows, cache[cache_set])
        if not has.all():
            raise SystemExit(f"{name}: {(~has).sum()} rows without features; rebuild the cache")
        ev = evaluate(name, rows, predictions(rows, x, plain, feat_model))
        long_rows += ev
        summary[name] = {r["method"]: {k: r.get(k) for k in ("n", "mae_m", "median_ae_m", "absrel", "delta_1_25",
                                                              "reach_f1", "bucket_acc")}
                         for r in ev if r["group_type"] == "all"}
        print(name, {m: round(v["mae_m"], 3) for m, v in summary[name].items() if v.get("mae_m") is not None})

    det_info = None
    if args.detect_csv is not None:
        from edge_export.grove import resolve_manifest_path

        det_rows, det_match = R.nyu_detector_rows(sizes, args.detect_csv)
        det_meta = cmeta["detector"]
        if args.detector_weights is None and det_meta.get("variant") in ("onnx_fp32", "tflite_fp32", "tflite_int8"):
            from edge_distance.detector_features import ExportedDetectorFeatures

            exp_dir = MODULE_ROOT / "edge_export" / "out" / det_meta["export_dir"]
            eman = json.loads((exp_dir / "manifest.json").read_text(encoding="utf-8"))
            d_entry = eman["models"][det_meta["board_model"]]
            w = resolve_manifest_path(MODULE_ROOT, d_entry["files"][det_meta["variant"]]["path"])
            fx = ExportedDetectorFeatures(w, names=d_entry["names"], hw=tuple(eman["input_hw"]),
                                          strides=tuple(d_entry.get("strides", (8, 16, 32))))
            x_det = features_for_rows(det_rows, None, exported_fx=fx)
        else:
            w = args.detector_weights or resolve_manifest_path(MODULE_ROOT, det_meta["path"])
            dev = f"cuda:{args.device}" if str(args.device).isdigit() else args.device
            x_det = features_for_rows(det_rows, w, device=dev)
        ev = evaluate(args.detect_name, det_rows, predictions(det_rows, x_det, plain, feat_model))
        long_rows += ev
        summary[args.detect_name] = {r["method"]: {k: r.get(k) for k in ("n", "mae_m", "median_ae_m", "absrel", "delta_1_25",
                                                                         "reach_f1", "bucket_acc")}
                                     for r in ev if r["group_type"] == "all"}
        det_info = {"csv": args.detect_csv.name, "detector_weights": str(w), **det_match}
        print(args.detect_name, {m: round(v["mae_m"], 3) for m, v in summary[args.detect_name].items() if v.get("mae_m") is not None})

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    csv_p, json_p = args.out / f"distance_head_eval_{stamp}.csv", args.out / f"distance_head_eval_{stamp}.json"
    if csv_p.exists() or json_p.exists():
        raise SystemExit("output exists")
    from edge_distance.eval_distance import _write_csv

    _write_csv(csv_p, long_rows)
    payload = {"script": "module3_edge/edge_distance/eval_feature_head.py",
               "date": dt.datetime.now().isoformat(timespec="seconds"),
               "features": args.features.name, "feature_meta": cmeta, "feature_head_run": args.run.name,
               "feature_head": {k: fcfg[k] for k in ("params", "n_feat", "best_epoch", "best_val_l1_log")},
               "plain_run": plain_run.name, "summary": summary}
    if det_info:
        payload["detected_boxes"] = det_info
    json_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {csv_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
