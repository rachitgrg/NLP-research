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
from edge_export.grove import dequantize, quantize  # noqa: E402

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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Distance MLP fp32 vs int8 (EXP-16).")
    ap.add_argument("--export-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)

    import torch

    from edge_distance import rows as R
    from edge_distance.eval_distance import load_model
    from edge_distance.features import SizeTable
    from edge_distance.model import apply_guard

    man = json.loads((args.export_dir / "manifest.json").read_text(encoding="utf-8"))
    dm = man["models"]["distance"]
    model = load_model(DISTANCE_RUNS_DIR / dm["distance_run"])
    files = {k: (MODULE_ROOT / dm["files"][k]["path"]) for k in ("tflite_fp32", "tflite_int8")}
    sizes = SizeTable.load(SIZE_TABLE_PATH)
    nyu = R.nyu_outline_rows(sizes)
    test = R.subset(nyu, nyu["split"] == "test")
    sets = {"nyu_test_outline_49": R.subset(test, test["edge_class"] != ""), "owncheck": R.owncheck_rows(sizes)}

    results = {}
    for name, rows in sets.items():
        feats, prior = R.features(rows)
        true = rows["distance"]
        with torch.no_grad():
            corr = {"pytorch_fp32": model(torch.as_tensor(feats, dtype=torch.float32)).numpy()}
        z = (feats - np.asarray(dm["feature_mean"])) / np.asarray(dm["feature_std"])     # board CPU, float
        for k, p in files.items():
            corr[k] = tflite_correction(p, z)
        res = {"n": int(len(true))}
        for k, c in corr.items():
            d = apply_guard(prior, prior * np.exp(c), "prior")
            res[k] = {"mae_m": float(np.mean(np.abs(d - true))),
                      "max_abs_diff_to_fp32_m": float(np.max(np.abs(d - apply_guard(prior, prior * np.exp(corr["pytorch_fp32"]), "prior"))))}
        res["pinhole_B2_mae_m"] = float(np.mean(np.abs(prior - true)))
        results[name] = res
        print(name, json.dumps(res), flush=True)

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"distance_int8_{stamp}.json"
    if path.exists():
        raise SystemExit("output exists")
    path.write_text(json.dumps({"script": "module3_edge/edge_export/distance_int8.py",
                                "date": dt.datetime.now().isoformat(timespec="seconds"),
                                "export_dir": str(args.export_dir), "distance_run": dm["distance_run"],
                                "guard": "prior", "results": results}, indent=2), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
