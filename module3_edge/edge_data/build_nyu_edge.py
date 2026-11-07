# edge_data/build_nyu_edge.py
# ─────────────────────────────────────────────────────────────
# Module 3 – build the NYU-Edge distance data from NYU Depth V2
# (WORK.md M2 steps 3–5; D-25).  Reads only; never runs toolbox code.
#
# Inputs  (NYU_RAW_DIR = DATA_DIR/raw/nyu_depth_v2):
#   nyu_depth_v2_labeled.mat, splits.mat,
#   toolbox/camera_params.m, toolbox/get_projection_mask.m (parsed as text)
# Outputs (NYU_EDGE_DIR = DATA_DIR/nyu_edge, gitignored):
#   images/<NNNN>.png         RGB, lossless; NNNN = 1-based NYU index (as splits.mat)
#   camera.json               RGB intrinsics + distortion + crop region, with source SHA-256
#   splits.csv                image_index, split (train/val/test), scene, scene_type
#   nyu_class_names.csv       label_id (1-based), name
#   instances.csv             kept instances (columns below)
#   excluded_instances.csv    every excluded instance with its reason
#   build_nyu_edge_<date_time>.json   counts, thresholds, input hashes, versions, git commit
#
# Instance = unique (label, instance) pair as in get_instance_masks.m.
# distance_m = median rawDepth over mask pixels with a reading (> 0); this
# is Kinect depth (Z along the optical axis), not the straight-line range.
# Kept if label > 0, mask area ≥ NYU_MIN_MASK_AREA_PX, valid fraction ≥
# NYU_MIN_VALID_FRAC (edge_config, env-overridable).
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_data\build_nyu_edge.py            (refuses existing output)
#   ..\.venv\Scripts\python edge_data\build_nyu_edge.py --force    (ask the user first)
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import (  # noqa: E402
    MODULE_ROOT, NYU_EDGE_DIR, NYU_MIN_MASK_AREA_PX, NYU_MIN_VALID_FRAC, NYU_RAW_DIR,
    NYU_SPLIT_SEED, NYU_VAL_FRACTION,
)
from edge_data.nyu_instances import (  # noqa: E402
    CropRegion, depth_stats, exclusion_reason, in_crop, instance_pairs, mask_box,
    parse_matlab_scalars, parse_projection_mask, scene_grouped_val, touches,
)

INSTANCE_COLUMNS = ["image_index", "split", "scene", "class_name", "instance_id", "x1", "y1", "x2", "y2",
                    "mask_area_px", "distance_m", "valid_frac", "touches_left", "touches_right", "touches_top",
                    "touches_bottom", "in_crop", "label_id", "scene_type"]
EXCLUDED_COLUMNS = ["image_index", "split", "scene", "label_id", "class_name", "instance_id", "mask_area_px",
                    "valid_frac", "reason"]
CAMERA_KEYS = ["fx_rgb", "fy_rgb", "cx_rgb", "cy_rgb", "k1_rgb", "k2_rgb", "p1_rgb", "p2_rgb", "k3_rgb", "maxDepth"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=MODULE_ROOT).stdout.strip()
    except OSError:
        return ""


def camera_from_toolbox(toolbox: Path) -> dict:
    """camera.json content, parsed from the toolbox text files (never typed by hand)."""
    cam_file, mask_file = toolbox / "camera_params.m", toolbox / "get_projection_mask.m"
    values = parse_matlab_scalars(cam_file.read_text(encoding="utf-8"))
    missing = [k for k in CAMERA_KEYS if k not in values]
    if missing:
        raise SystemExit(f"camera_params.m lacks {missing}")
    crop = parse_projection_mask(mask_file.read_text(encoding="utf-8"))
    return {
        "camera": "Kinect RGB camera used for NYU Depth V2 (toolbox camera_params.m)",
        "resolution": [640, 480],
        **{k: values[k] for k in CAMERA_KEYS},
        "crop_region_0based_halfopen": {"y0": crop.y0, "y1": crop.y1, "x0": crop.x0, "x1": crop.x1},
        "sources": {
            "camera_params.m": {"path": str(cam_file), "sha256": sha256(cam_file)},
            "get_projection_mask.m": {"path": str(mask_file), "sha256": sha256(mask_file)},
        },
        "note": "Intrinsics are for the 640x480 RGB frame. maxDepth in metres. Crop region converted from "
                "MATLAB 1-based inclusive mask(r0:r1, c0:c1).",
    }


def load_splits(path: Path) -> tuple[set[int], set[int]]:
    """1-based train / test indices from splits.mat; asserts 795 + 654 = 1,449, no overlap."""
    import scipy.io as sio

    m = sio.loadmat(str(path))
    train = {int(i) for i in m["trainNdxs"].ravel()}
    test = {int(i) for i in m["testNdxs"].ravel()}
    assert len(train) == 795 and len(test) == 654, (len(train), len(test))
    assert not train & test, "train/test overlap"
    assert train | test == set(range(1, 1450)), "split does not cover 1..1449"
    return train, test


def image_instances(labels: np.ndarray, insts: np.ndarray, raw: np.ndarray, crop: CropRegion,
                    min_area: int, min_valid: float):
    """Yield (row, reason) per (label, instance) pair of one image; reason '' = kept."""
    for label, inst in instance_pairs(labels, insts):
        mask = (labels == label) & (insts == inst)
        area = int(mask.sum())
        dist, frac = depth_stats(raw, mask)
        box = mask_box(mask)
        row = {"label_id": label, "instance_id": inst, "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
               "mask_area_px": area, "distance_m": None if dist is None else round(dist, 4),
               "valid_frac": round(frac, 4), "in_crop": int(in_crop(box, crop)),
               **{k: int(v) for k, v in touches(box, crop).items()}}
        yield row, exclusion_reason(label, area, frac, min_area, min_valid)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build NYU-Edge instances from NYU Depth V2 (labelled set).")
    parser.add_argument("--raw", default=str(NYU_RAW_DIR))
    parser.add_argument("--out", default=str(NYU_EDGE_DIR))
    parser.add_argument("--limit", type=int, default=None, help="first N images only (smoke test)")
    parser.add_argument("--force", action="store_true", help="overwrite existing output (ask the user first)")
    args = parser.parse_args()
    raw_dir, out = Path(args.raw), Path(args.out)

    if (out / "instances.csv").exists() and not args.force:
        raise SystemExit(f"{out / 'instances.csv'} exists; use --force only with the user's OK.")
    (out / "images").mkdir(parents=True, exist_ok=True)

    from edge_data.nyu_reader import MAT_NAME, NYUReader
    import cv2
    import h5py
    import scipy

    started = time.time()
    camera = camera_from_toolbox(raw_dir / "toolbox")
    crop = CropRegion(**camera["crop_region_0based_halfopen"])
    (out / "camera.json").write_text(json.dumps(camera, indent=2), encoding="utf-8")

    train, test = load_splits(raw_dir / "splits.mat")
    with NYUReader(raw_dir / MAT_NAME) as r:
        names = r.names()
        scenes = r.cell_strings("scenes")
        scene_types = r.cell_strings("sceneTypes")
        n = len(r)
        assert n == 1449, n
        val = scene_grouped_val({i: scenes[i - 1] for i in train}, NYU_VAL_FRACTION, NYU_SPLIT_SEED)
        split_of = {i: ("test" if i in test else "val" if i in val else "train") for i in range(1, n + 1)}

        with open(out / "splits.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image_index", "split", "scene", "scene_type"])
            for i in range(1, n + 1):
                w.writerow([i, split_of[i], scenes[i - 1], scene_types[i - 1]])
        with open(out / "nyu_class_names.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["label_id", "name"])
            for lid, name in enumerate(names, start=1):
                w.writerow([lid, name])

        reasons: Counter = Counter()
        kept_per_split: Counter = Counter()
        n_images = n if args.limit is None else min(n, args.limit)
        fi = open(out / "instances.csv", "w", newline="", encoding="utf-8")
        fe = open(out / "excluded_instances.csv", "w", newline="", encoding="utf-8")
        wi = csv.DictWriter(fi, fieldnames=INSTANCE_COLUMNS)
        we = csv.DictWriter(fe, fieldnames=EXCLUDED_COLUMNS, extrasaction="ignore")
        wi.writeheader()
        we.writeheader()
        for i in range(1, n_images + 1):
            k = i - 1
            cv2.imwrite(str(out / "images" / f"{i:04d}.png"), cv2.cvtColor(r.image(k), cv2.COLOR_RGB2BGR))
            base = {"image_index": i, "split": split_of[i], "scene": scenes[k], "scene_type": scene_types[k]}
            for row, reason in image_instances(r.labels(k), r.instances(k), r.raw_depth(k), crop,
                                               NYU_MIN_MASK_AREA_PX, NYU_MIN_VALID_FRAC):
                row.update(base)
                row["class_name"] = names[row["label_id"] - 1] if row["label_id"] > 0 else ""
                if reason:
                    reasons[reason] += 1
                    we.writerow({**row, "reason": reason})
                else:
                    kept_per_split[split_of[i]] += 1
                    wi.writerow(row)
            if i % 100 == 0:
                print(f"{i}/{n_images} images, {sum(kept_per_split.values())} kept, {sum(reasons.values())} excluded",
                      flush=True)
        fi.close()
        fe.close()

    report = {
        "script": "module3_edge/edge_data/build_nyu_edge.py",
        "arguments": vars(args),
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "h5py": h5py.__version__,
                     "scipy": scipy.__version__, "opencv": cv2.__version__},
        "thresholds": {"NYU_MIN_MASK_AREA_PX": NYU_MIN_MASK_AREA_PX, "NYU_MIN_VALID_FRAC": NYU_MIN_VALID_FRAC,
                       "NYU_VAL_FRACTION": NYU_VAL_FRACTION, "NYU_SPLIT_SEED": NYU_SPLIT_SEED},
        "inputs": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
                   for p in [raw_dir / MAT_NAME, raw_dir / "splits.mat", raw_dir / "toolbox_nyu_depth_v2.zip"]},
        "images_processed": n_images,
        "split_images": dict(Counter(split_of.values())),
        "split_scenes": {s: len({scenes[i - 1] for i in split_of if split_of[i] == s})
                         for s in ("train", "val", "test")},
        "scenes_in_train_and_test": sorted({scenes[i - 1] for i in train} & {scenes[i - 1] for i in test}),
        "n_class_names": len(names),
        "kept_instances_per_split": dict(kept_per_split),
        "excluded_by_reason": dict(reasons),
        "crop_region_0based_halfopen": camera["crop_region_0based_halfopen"],
        "seconds": round(time.time() - started, 1),
    }
    path = out / f"build_nyu_edge_{dt.datetime.now():%Y-%m-%d_%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("split_images", "split_scenes", "kept_instances_per_split",
                                             "excluded_by_reason", "seconds")}, indent=2))
    print(f"report: {path}")


if __name__ == "__main__":
    main()
