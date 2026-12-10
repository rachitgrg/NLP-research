# edge_distance/build_feature_cache.py
# ─────────────────────────────────────────────────────────────
# Module 3 – pooled detector features for every distance row
# (distance-head milestone, EXP-20).  Inference only.
#
# Sets (same rows as M5, rows.py):
#   nyu             NYU-Edge v1, all splits, outline boxes (train/val train
#                   the head; test evaluates it)
#   owncheck        OwnCheck v1 reviewed frame-1 boxes (one per placement)
#   owncheck_frames OwnCheck v1 every frame with a YOLO26n target box
# For each row: DetectorFeatures.extract on its image at its box.
#
# Output (gitignored, never overwritten): DISTANCE_RUNS_DIR/features_<stamp>/
#   features.npz   <set>_keys, <set>_feats   (rows aligned by key)
#   meta.json      detector file + SHA-256, layers, strides, channels,
#                  input size, row counts, git commit, date
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_distance\build_feature_cache.py --detector <best.pt> [--device 0]
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import DISTANCE_RUNS_DIR, MODULE_ROOT, NYU_EDGE_DIR, OWNCHECK_DIR, SIZE_TABLE_PATH  # noqa: E402
from edge_distance import rows as R  # noqa: E402
from edge_distance.features import SizeTable  # noqa: E402


def nyu_image(key: str) -> Path:
    """Row key '<image_index>:<class>:<instance>' → NYU-Edge image path."""
    return NYU_EDGE_DIR / "images" / f"{int(key.split(':', 1)[0]):04d}.png"


def owncheck_frame1(v1: Path = OWNCHECK_DIR / "v1") -> dict[str, Path]:
    """placement id → its reviewed frame-1 image."""
    with open(v1 / "placements_v1.csv", newline="", encoding="utf-8") as f:
        return {r["placement_id"]: OWNCHECK_DIR / r["frame1_path"] for r in csv.DictReader(f)}


def group_by_image(rows: dict, image_of) -> dict[Path, list[int]]:
    groups: dict[Path, list[int]] = defaultdict(list)
    for i, k in enumerate(rows["key"]):
        groups[image_of(str(k))].append(i)
    return dict(groups)


def extract_set(fx, rows: dict, image_of, label: str) -> np.ndarray:
    import cv2

    feats = np.zeros((len(rows["key"]), fx.dim), np.float32)
    groups = group_by_image(rows, image_of)
    for n, (img_path, idx) in enumerate(groups.items(), 1):
        img = cv2.imread(str(img_path))
        if img is None:
            raise SystemExit(f"cannot read {img_path}")
        feats[idx] = fx.extract(img, rows["box"][idx])
        if n % 200 == 0:
            print(f"  {label}: {n}/{len(groups)} images", flush=True)
    return feats


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pooled detector features for the distance rows (EXP-20).")
    ap.add_argument("--detector", type=Path, required=True, help="Ultralytics .pt (the detector the board will run)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    from edge_distance.detector_features import DetectorFeatures

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = args.out or DISTANCE_RUNS_DIR / f"features_{stamp}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    device = f"cuda:{args.device}" if args.device.isdigit() else args.device
    fx = DetectorFeatures(args.detector, device=device)
    print(f"detector {args.detector.name}: layers {fx.layers}, strides {fx.strides}, channels {fx.channels}", flush=True)

    sizes = SizeTable.load(SIZE_TABLE_PATH)
    frame1 = owncheck_frame1()
    sets = {"nyu": (R.nyu_outline_rows(sizes), nyu_image),
            "owncheck": (R.owncheck_rows(sizes), lambda k: frame1[k]),
            "owncheck_frames": (R.owncheck_rows(sizes, all_frames=True), lambda k: OWNCHECK_DIR / k)}
    arrays, counts = {}, {}
    for name, (rows, image_of) in sets.items():
        print(f"{name}: {len(rows['key'])} rows", flush=True)
        arrays[f"{name}_keys"] = np.array([str(k) for k in rows["key"]])
        arrays[f"{name}_feats"] = extract_set(fx, rows, image_of, name)
        counts[name] = len(rows["key"])
    np.savez_compressed(out / "features.npz", **arrays)
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=MODULE_ROOT).stdout.strip()
    except OSError:
        commit = ""
    meta = {"script": "module3_edge/edge_distance/build_feature_cache.py",
            "date": dt.datetime.now().isoformat(timespec="seconds"), "git_commit": commit,
            "detector": {"path": str(args.detector), "sha256": _sha256(args.detector)},
            "layers": fx.layers, "strides": fx.strides, "channels": fx.channels, "input_hw": list(fx.hw),
            "pooling": "mean over cells whose centres lie inside the box (centre cell if none)",
            "rows": counts, "size_table": SIZE_TABLE_PATH.name}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
