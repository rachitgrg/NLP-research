# edge_export/export_models.py
# ─────────────────────────────────────────────────────────────
# Module 3 – build every board model for the Grove Vision AI V2
# (WORK.md M7 steps 1–2, D-31, EXP-16).
#
# Models
#   pico_r3     pico-A run 3 best.pt (EXP-12), 49 classes
#   yolo26n     stock YOLO26n (module2_vision/weights/yolo26n.pt), 80 classes
#   distance    M5 distance MLP, plain variant (17 features → log correction)
# For each: ONNX fp32 → onnx2tf int8 (per-channel, full integer) → Vela
# (grove.py).  Detectors at 256 × 320 (the board's letterboxed QVGA frame).
#
# Calibration (never test data, WORK.md M7 step 2):
#   detectors  200 NYU-Edge v1 *training-split* images, seed 0, letterboxed
#              exactly as ExportedDetector does
#   distance   the NYU-Edge v1 training rows' 17 features (outline boxes),
#              standardised; the network (not the standardisation) is quantised
# A 5-image slice of the detector calibration array is passed as onnx2tf's
# test data so it never downloads its own.
#
# Output (gitignored, never overwritten): edge_export/out/<stamp>/
#   <model>/…onnx, …_float32.tflite, …_full_integer_quant.tflite, vela/
#   manifest.json   files, SHA-256, sizes, class names, Vela summaries,
#                   calibration ids, versions, git commit
#
# Usage (from module3_edge/, chip environment):
#   ..\.venv-chip\Scripts\python edge_export\export_models.py --pico <best.pt>
#   … --with-features --feature-head edge_distance\runs\<stamp>_feathead --features edge_distance\runs\features_<stamp>
#       (detectors also output their neck maps; the feature-aware distance head is exported too, EXP-20)
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import MODULE2_ROOT, MODULE_ROOT, NYU_EDGE_DIR, NYU_EDGE_VERSION_DIR, SIZE_TABLE_PATH  # noqa: E402
from edge_export.grove import (  # noqa: E402
    EXPORT_DIR, GROVE_INPUT_HW, export_detector_onnx, letterbox, onnx_to_int8_tflite, run_vela,
)

OUT_ROOT = EXPORT_DIR / "out"
N_CALIB = 200
N_TEST = 5
SEED = 0


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_info(p: Path) -> dict:
    rp, root = p.resolve(), MODULE_ROOT.resolve()
    rel = rp.relative_to(root).as_posix() if rp.is_relative_to(root) else str(rp)
    return {"path": rel, "bytes": rp.stat().st_size, "sha256": sha256(rp)}


def calibration_images(n: int = N_CALIB, seed: int = SEED) -> list[str]:
    """n NYU-Edge v1 training-split image indices, drawn with a fixed seed (sorted)."""
    with open(NYU_EDGE_VERSION_DIR / "splits.csv", newline="", encoding="utf-8") as f:
        train = sorted(r["image_index"] for r in csv.DictReader(f) if r["split"] == "train")
    if len(train) < n:
        raise SystemExit(f"only {len(train)} training images")
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(train, size=n, replace=False).tolist(), key=int)


def build_image_calibration(ids: list[str], out: Path, hw: tuple[int, int] = GROVE_INPUT_HW) -> tuple[Path, Path]:
    import cv2

    arr = np.stack([letterbox(cv2.imread(str(NYU_EDGE_DIR / "images" / f"{int(i):04d}.png")), hw) for i in ids])
    calib, test = out / "calib_images.npy", out / "test_images.npy"
    np.save(calib, arr.astype(np.float32))
    np.save(test, arr[:N_TEST].astype(np.float32))
    return calib, test


def export_detector(name: str, pt: Path, out: Path, calib: Path, test: Path, with_features: bool = False) -> dict:
    d = out / name
    meta_p = d / "export_meta.json"
    if meta_p.is_file():
        return json.loads(meta_p.read_text(encoding="utf-8"))
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=False)
    local = d / f"{name}.pt"                       # a copy: Ultralytics writes next to the weights it loads
    shutil.copy2(pt, local)
    info = export_detector_onnx(local, d / f"{name}.onnx", with_features=with_features)
    files = onnx_to_int8_tflite(d / f"{name}.onnx", d / "tf", calib, test)
    vela = run_vela(files["int8"], d / "vela")
    res = {"source_weights": {**file_info(pt), "path": str(pt)}, **info,
           "files": {"onnx_fp32": file_info(d / f"{name}.onnx"), "tflite_fp32": file_info(files["fp32"]),
                     "tflite_int8": file_info(files["int8"]), "vela_tflite": file_info(Path(vela["vela_tflite"]))},
           "vela": {k: v for k, v in vela.items() if k not in ("vela_tflite",)}}
    meta_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def export_distance(out: Path) -> dict:
    import onnx
    import torch

    from edge_distance import rows as R
    from edge_distance.eval_distance import latest_runs, load_model
    from edge_distance.features import SizeTable

    run = latest_runs(None)["plain"]
    model = load_model(run)
    d = out / "distance"
    d.mkdir(parents=True, exist_ok=False)
    nyu = R.nyu_outline_rows(SizeTable.load(SIZE_TABLE_PATH))
    train = R.subset(nyu, nyu["split"] == "train")
    feats, _ = R.features(train)
    # Standardisation stays on the board's CPU in float (z = (x − mean) / std): the 17 raw features
    # span very different ranges, and one int8 input scale for all of them lost accuracy (first build).
    mean, std = model.mean.numpy(), model.std.numpy()
    calib = d / "calib_features_standardised.npy"
    np.save(calib, ((feats - mean) / std).astype(np.float32))
    onnx_path = d / "distance.onnx"
    torch.onnx.export(model.net, torch.zeros(1, feats.shape[1]), str(onnx_path), opset_version=18,
                      input_names=["features"], output_names=["log_correction"], dynamo=False)
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    files = onnx_to_int8_tflite(onnx_path, d / "tf", calib, None, input_name="features")
    vela = run_vela(files["int8"], d / "vela")
    return {"distance_run": run.name, "params": int(sum(p.numel() for p in model.parameters())),
            "input": "standardised features z = (x - mean) / std, computed in float on the CPU",
            "feature_mean": [float(v) for v in mean], "feature_std": [float(v) for v in std],
            "calibration_rows": int(len(feats)),
            "files": {"onnx_fp32": file_info(onnx_path), "tflite_fp32": file_info(files["fp32"]),
                      "tflite_int8": file_info(files["int8"]), "vela_tflite": file_info(Path(vela["vela_tflite"]))},
            "vela": {k: v for k, v in vela.items() if k not in ("vela_tflite",)}}


def export_feature_head(out: Path, run: Path, features: Path) -> dict:
    """The feature-aware distance head (EXP-20): standardised inputs → log correction, int8 + Vela.
    Calibration: the standardised NYU-Edge v1 training rows (geometry + cached detector features)."""
    import onnx
    import torch

    from edge_distance import rows as R
    from edge_distance.eval_feature_head import load_feature_head
    from edge_distance.feature_head import StandardisedHead
    from edge_distance.features import SizeTable
    from edge_distance.train_feature_head import aligned, load_cache

    head, cfg = load_feature_head(run)
    cache, cmeta = load_cache(features)
    nyu = R.nyu_outline_rows(SizeTable.load(SIZE_TABLE_PATH))
    x, _, has = aligned(R.subset(nyu, nyu["split"] == "train"), cache["nyu"])
    mean, std = head.mean.numpy(), head.std.numpy()
    d = out / "feature_head"
    d.mkdir(parents=True, exist_ok=False)
    calib = d / "calib_standardised.npy"
    np.save(calib, ((x[has] - mean) / std).astype(np.float32))
    onnx_path = d / "feature_head.onnx"
    torch.onnx.export(StandardisedHead(head).eval(), torch.zeros(1, x.shape[1]), str(onnx_path), opset_version=18,
                      input_names=["features"], output_names=["log_correction"], dynamo=False)
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    files = onnx_to_int8_tflite(onnx_path, d / "tf", calib, None, input_name="features")
    vela = run_vela(files["int8"], d / "vela")
    return {"feature_head_run": run.name, "features": features.name, "detector": cmeta["detector"],
            "params": cfg["params"], "n_geom": cfg["n_geom"], "n_feat": cfg["n_feat"],
            "input": "standardised [17 box features, pooled feat_p3, feat_p4], computed in float on the CPU",
            "feature_mean": [float(v) for v in mean], "feature_std": [float(v) for v in std],
            "files": {"onnx_fp32": file_info(onnx_path), "tflite_fp32": file_info(files["fp32"]),
                      "tflite_int8": file_info(files["int8"]), "vela_tflite": file_info(Path(vela["vela_tflite"]))},
            "vela": {k: v for k, v in vela.items() if k not in ("vela_tflite",)}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export pico-A, YOLO26n, Run 4a and the distance MLP for the Grove V2 (EXP-16).")
    ap.add_argument("--pico", type=Path, default=None, help="pico-A weights (best.pt)")
    ap.add_argument("--r4a", type=Path, default=None, help="Run 4a fine-tuned YOLO26n weights (best.pt)")
    ap.add_argument("--yolo26n", type=Path, default=MODULE2_ROOT / "weights" / "yolo26n.pt")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default edge_export/out/<stamp>)")
    ap.add_argument("--with-features", action="store_true",
                    help="detectors also output their stride-8/16 neck maps (feature-aware distance head, EXP-20)")
    ap.add_argument("--feature-head", type=Path, default=None, help="…_feathead run folder to export (EXP-20)")
    ap.add_argument("--features", type=Path, default=None, help="its feature cache (build_feature_cache.py)")
    ap.add_argument("--skip-yolo26n", action="store_true", help="skip stock YOLO26n")
    ap.add_argument("--skip-distance", action="store_true", help="skip re-exporting M5 distance MLP")
    ap.add_argument("--reuse-out", action="store_true", help="resume an incomplete --out directory without manifest.json")
    args = ap.parse_args(argv)

    import onnx
    import onnx2tf
    import tensorflow as tf
    import torch
    import ultralytics

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = args.out or OUT_ROOT / stamp
    if (out / "manifest.json").exists() or (out.exists() and any(out.iterdir()) and not args.reuse_out):
        raise SystemExit(f"{out} exists and is not empty; refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)
    ids = calibration_images()
    calib, test = out / "calib_images.npy", out / "test_images.npy"
    if not (args.reuse_out and calib.is_file() and test.is_file()):
        calib, test = build_image_calibration(ids, out)
    print(f"calibration: {len(ids)} NYU-Edge v1 training images → {calib.name}", flush=True)

    manifest = {"script": "module3_edge/edge_export/export_models.py", "date": dt.datetime.now().isoformat(timespec="seconds"),
                "input_hw": list(GROVE_INPUT_HW), "calibration": {"source": "NYU-Edge v1 train split", "n": len(ids),
                                                                  "seed": SEED, "image_indices": ids,
                                                                  "array": file_info(calib)},
                "models": {}}
    if args.pico is None and args.r4a is None and args.skip_yolo26n and args.skip_distance and not args.feature_head:
        raise SystemExit("nothing to export: pass --pico, --r4a, --feature-head, or omit --skip-*")
    detectors = (([("pico_r3", args.pico)] if args.pico else [])
                 + ([("r4a", args.r4a)] if args.r4a else [])
                 + ([] if args.skip_yolo26n else [("yolo26n", args.yolo26n)]))
    for name, pt in detectors:
        print(f"{name} …", flush=True)
        manifest["models"][name] = export_detector(name, pt, out, calib, test, args.with_features)
        v = manifest["models"][name]["vela"]
        print(f"  Vela: {v['inference_ms']:.1f} ms, SRAM {v['sram_kib']:.0f} KiB, flash {v['flash_kib']:.0f} KiB, "
              f"NPU ops {v['npu_ops']}, CPU ops {v['cpu_ops']}", flush=True)
    if not args.skip_distance:
        print("distance …", flush=True)
        manifest["models"]["distance"] = export_distance(out)
        v = manifest["models"]["distance"]["vela"]
        print(f"  Vela: {v['inference_ms']:.3f} ms, SRAM {v['sram_kib']:.1f} KiB, NPU ops {v['npu_ops']}, CPU ops {v['cpu_ops']}")
    if args.feature_head:
        if not args.features:
            raise SystemExit("--feature-head needs --features (its feature cache)")
        print("feature head …", flush=True)
        manifest["models"]["feature_head"] = export_feature_head(out, args.feature_head, args.features)
        v = manifest["models"]["feature_head"]["vela"]
        print(f"  Vela: {v['inference_ms']:.3f} ms, SRAM {v['sram_kib']:.1f} KiB, NPU ops {v['npu_ops']}, CPU ops {v['cpu_ops']}")
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=MODULE_ROOT).stdout.strip()
    except OSError:
        commit = ""
    vela_ver = subprocess.run([str(Path(sys.executable).with_name("vela.exe" if sys.platform == "win32" else "vela")),
                               "--version"], capture_output=True, text=True).stdout.strip()
    manifest.update({"git_commit": commit, "versions": {
        "python": sys.version.split()[0], "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "onnx": onnx.__version__, "onnx2tf": onnx2tf.__version__, "tensorflow": tf.__version__, "vela": vela_ver}})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
