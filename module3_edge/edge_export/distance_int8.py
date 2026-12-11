# edge_export/distance_int8.py
# ─────────────────────────────────────────────────────────────
# Module 3 – distance MLP before and after int8 (WORK.md M7 step 3,
# EXP-16).
#
# The M5 plain model (PyTorch fp32) against its exported TFLite fp32 and
# full-int8 files (export_models.py) on the M5 test sets, with the
# close-range guard "prior" (the M5/M6 method):
#   nyu_test_outline_49   NYU-Edge v1 test, outline boxes, 49 classes
#   owncheck              OwnCheck v1, reviewed frame-1 boxes
# Reports MAE (m) per variant and the largest per-row difference to fp32.
# The 17 features and their standardisation are computed on the board's
# CPU in float (features.py); only the MLP layers are quantised.
#
# Output (never overwrites): research/experiments/2026-11-12_chip_fit/
#   distance_int8_<stamp>.json
#
# Usage (from module3_edge/, chip environment):
#   ..\.venv-chip\Scripts\python edge_export\distance_int8.py --export-dir edge_export\out\<stamp>
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import DISTANCE_RUNS_DIR, MODULE_ROOT, PROJECT_ROOT, SIZE_TABLE_PATH  # noqa: E402
from edge_export.grove import dequantize, quantize, resolve_manifest_path  # noqa: E402

OUT_DIR = PROJECT_ROOT / "research" / "experiments" / "2026-11-12_chip_fit"


def tflite_correction(path: Path, feats: np.ndarray) -> np.ndarray:
    """Log correction for each feature row from a .tflite MLP (batch 1, int8 or fp32 I/O)."""
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(model_path=str(path))
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    res = np.empty(len(feats), dtype=np.float32)
    for i, row in enumerate(feats.astype(np.float32)):
        x = row[None]
        if inp["dtype"] in (np.int8, np.uint8):
            x = quantize(x, *inp["quantization"], inp["dtype"])
        it.set_tensor(inp["index"], x)
        it.invoke()
        y = it.get_tensor(out["index"])
        if out["dtype"] in (np.int8, np.uint8):
            y = dequantize(y, *out["quantization"])
        res[i] = float(np.asarray(y).reshape(-1)[0])
    return res


def _score_variants(x_by_variant: dict[str, np.ndarray], prior: np.ndarray, true: np.ndarray,
                    torch_corr: np.ndarray, mean: np.ndarray, std: np.ndarray,
                    files: dict[str, Path], apply_guard) -> dict:
    """Compare PyTorch fp32, TFLite fp32 and TFLite int8 under guard 'prior'."""
    corr = {"pytorch_fp32": torch_corr}
    for k, p in files.items():
        z = (x_by_variant[k] - mean) / std                      # board CPU, float
        corr[k] = tflite_correction(p, z)
    fp32_d = apply_guard(prior, prior * np.exp(corr["pytorch_fp32"]), "prior")
    res = {"n": int(len(true))}
    for k, c in corr.items():
        d = apply_guard(prior, prior * np.exp(c), "prior")
        res[k] = {"mae_m": float(np.mean(np.abs(d - true))),
                  "max_abs_diff_to_fp32_m": float(np.max(np.abs(d - fp32_d)))}
    res["pinhole_B2_mae_m"] = float(np.mean(np.abs(prior - true)))
    return res


def _find_feature_detector(man: dict, det_man: dict | None, detector_model: str | None) -> tuple[str, dict] | None:
    """Locate a --with-features exported detector entry in the export manifest(s)."""
    for src in ([det_man] if det_man is not None else []) + [man]:
        models = src.get("models", {})
        if detector_model:
            m = models.get(detector_model)
            if m and m.get("with_features"):
                return detector_model, m
            continue
        candidates = [(k, m) for k, m in models.items() if "names" in m and m.get("with_features")]
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            names = [k for k, _ in candidates]
            raise SystemExit(f"multiple --with-features detectors {names}; pass --detector-model")
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Distance MLP & feature head fp32 vs int8 (EXP-16 / EXP-20).")
    ap.add_argument("--export-dir", type=Path, required=True)
    ap.add_argument("--detector-export-dir", type=Path, default=None,
                    help="export dir with --with-features detector if separate from --export-dir")
    ap.add_argument("--detector-model", default=None, help="detector key inside export manifest (e.g. r4a)")
    ap.add_argument("--allow-cached-fp32", action="store_true",
                    help="legacy head-only check when no --with-features exported detector is available")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)

    import torch

    from edge_distance import rows as R
    from edge_distance.build_feature_cache import extract_set, nyu_image, owncheck_frame1
    from edge_distance.detector_features import ExportedDetectorFeatures
    from edge_distance.eval_distance import load_model
    from edge_distance.features import SizeTable
    from edge_distance.model import apply_guard

    man = json.loads((args.export_dir / "manifest.json").read_text(encoding="utf-8"))
    det_man = (json.loads((args.detector_export_dir / "manifest.json").read_text(encoding="utf-8"))
               if args.detector_export_dir else None)
    sizes = SizeTable.load(SIZE_TABLE_PATH)
    nyu = R.nyu_outline_rows(sizes)
    test = R.subset(nyu, nyu["split"] == "test")
    sets = {"nyu_test_outline_49": R.subset(test, test["edge_class"] != ""), "owncheck": R.owncheck_rows(sizes)}

    results, dm = {}, man["models"].get("distance")
    if dm:
        model = load_model(DISTANCE_RUNS_DIR / dm["distance_run"])
        files = {k: resolve_manifest_path(MODULE_ROOT, dm["files"][k]["path"]) for k in ("tflite_fp32", "tflite_int8")}
        for name, rows in sets.items():
            feats, prior = R.features(rows)
            with torch.no_grad():
                tc = model(torch.as_tensor(feats, dtype=torch.float32)).numpy()
            results[name] = _score_variants({"tflite_fp32": feats, "tflite_int8": feats}, prior, rows["distance"],
                                            tc, np.asarray(dm["feature_mean"]), np.asarray(dm["feature_std"]),
                                            files, apply_guard)
            print(name, json.dumps(results[name]), flush=True)

    feat_results, fm = {}, man["models"].get("feature_head")
    det_match = None
    if fm:
        from edge_distance.eval_feature_head import load_feature_head
        from edge_distance.train_feature_head import aligned, load_cache

        fhead, _ = load_feature_head(DISTANCE_RUNS_DIR / fm["feature_head_run"])
        cache, _ = load_cache(DISTANCE_RUNS_DIR / fm["features"])
        ffiles = {k: resolve_manifest_path(MODULE_ROOT, fm["files"][k]["path"]) for k in ("tflite_fp32", "tflite_int8")}
        mean, std = np.asarray(fm["feature_mean"]), np.asarray(fm["feature_std"])

        det_match = _find_feature_detector(man, det_man, args.detector_model)
        if det_match is None and not args.allow_cached_fp32:
            raise SystemExit(
                "feature_head evaluation requires a --with-features exported detector (--detector-export-dir); "
                "pass --allow-cached-fp32 only for head-only debugging"
            )

        det_fx: dict[str, ExportedDetectorFeatures] = {}
        if det_match is not None:
            det_name, det_entry = det_match
            hw = tuple((det_man or man)["input_hw"])
            strides = tuple(det_entry.get("strides", (8, 16, 32)))
            for v in ("tflite_fp32", "tflite_int8"):
                det_path = resolve_manifest_path(MODULE_ROOT, det_entry["files"][v]["path"])
                det_fx[v] = ExportedDetectorFeatures(det_path, names=det_entry["names"], hw=hw,
                                                     strides=strides, threads=args.threads)
            if any(fx.dim != fm["n_feat"] for fx in det_fx.values()):
                raise SystemExit(f"detector feature dim mismatch vs feature_head n_feat={fm['n_feat']}")

        frame1 = owncheck_frame1()
        img_fns = {"nyu_test_outline_49": ("nyu", nyu_image), "owncheck": ("owncheck", lambda k: frame1[k])}
        for name, (cache_key, image_of) in img_fns.items():
            rows = sets[name]
            x_pt, prior, has = aligned(rows, cache[cache_key])
            if not has.all():
                raise SystemExit(f"feature_head {name}: {(~has).sum()} rows missing from {fm['features']}")
            with torch.no_grad():
                tc = fhead(torch.as_tensor(x_pt, dtype=torch.float32)).numpy()

            if det_fx:
                geom = x_pt[:, : fm["n_geom"]]
                img_fp32 = extract_set(det_fx["tflite_fp32"], rows, image_of, f"{name}:tfl_fp32")
                img_int8 = extract_set(det_fx["tflite_int8"], rows, image_of, f"{name}:tfl_int8")
                x_var = {
                    "tflite_fp32": np.concatenate([geom, img_fp32], 1).astype(np.float32),
                    "tflite_int8": np.concatenate([geom, img_int8], 1).astype(np.float32),
                }
                neck_diff = np.abs(img_int8 - x_pt[:, fm["n_geom"] :])
            else:
                x_var = {"tflite_fp32": x_pt, "tflite_int8": x_pt}
                neck_diff = None

            entry = _score_variants(x_var, prior, rows["distance"], tc, mean, std, ffiles, apply_guard)
            if det_fx:
                head_only_corr = tflite_correction(ffiles["tflite_int8"], (x_pt - mean) / std)
                head_only_d = apply_guard(prior, prior * np.exp(head_only_corr), "prior")
                fp32_d = apply_guard(prior, prior * np.exp(tc), "prior")
                entry["neck_source"] = "end_to_end_exported_detector"
                entry["neck_diff_int8_vs_pt"] = {
                    "max_abs": float(np.max(neck_diff)),
                    "mean_abs": float(np.mean(neck_diff)),
                }
                entry["head_only_tflite_int8"] = {
                    "mae_m": float(np.mean(np.abs(head_only_d - rows["distance"]))),
                    "max_abs_diff_to_fp32_m": float(np.max(np.abs(head_only_d - fp32_d))),
                }
            else:
                entry["neck_source"] = "cached_fp32_head_only"
            feat_results[name] = entry
            print("feature_head", name, json.dumps(feat_results[name]), flush=True)

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"distance_int8_{stamp}.json"
    if path.exists():
        raise SystemExit("output exists")
    if not results and not feat_results:
        raise SystemExit("no distance or feature_head entry in manifest")
    payload = {"script": "module3_edge/edge_export/distance_int8.py",
               "date": dt.datetime.now().isoformat(timespec="seconds"),
               "export_dir": str(args.export_dir), "guard": "prior", "results": results}
    if dm:
        payload["distance_run"] = dm["distance_run"]
    if feat_results:
        payload["feature_head_run"] = fm["feature_head_run"]
        if det_match is not None:
            payload["detector_export_dir"] = str(args.detector_export_dir or args.export_dir)
            payload["detector_model"] = det_match[0]
        payload["feature_head_results"] = feat_results
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
