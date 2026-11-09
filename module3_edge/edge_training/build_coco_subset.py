# edge_training/build_coco_subset.py
# ─────────────────────────────────────────────────────────────
# Module 3 – build the 49-class YOLO datasets for pico-A (WORK.md M1 6b).
#
#   train: COCO train2014  → DATA_DIR/yolo_coco2014_edge49/{images,labels}/train
#          (images with ≥ 1 kept box only)
#   val:   COCO val2017    → DATA_DIR/yolo_val2017_edge49/{images,labels}/val
#          (all 5,000 images; images without kept boxes stay as background,
#           matching EXP-11's 15-class val set)
#
# Kept annotation: category in EDGE_CLASSES, iscrowd == 0, and box width and
# height > 1 px after clipping to the image.  Labels: "<class id> cx cy w h"
# normalised, 6 decimals.  Images are hard-linked (os.link); a copy is made
# only if linking fails, and the report counts copies.
# Also writes val.txt / train.txt image lists and
# edge_training/build_report_<date_time>.json (counts per split and class,
# skipped annotations by reason, annotation files + SHA-256, git commit).
# Asserts that train and val image ids don't overlap.
# Refuses to write into a non-empty output folder unless --force.
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_training\build_coco_subset.py
# Uses json + os only (no pandas).
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import DATA_DIR, MODULE_ROOT  # noqa: E402
from edge_training.classes import CLASS_INDEX, EDGE_CLASSES  # noqa: E402

TRAIN_ANN = DATA_DIR / "raw" / "coco2014" / "annotations" / "instances_train2014.json"
TRAIN_IMAGES = DATA_DIR / "raw" / "coco2014" / "train2014"
VAL_ANN = DATA_DIR / "raw" / "coco2017" / "annotations" / "instances_val2017.json"
VAL_IMAGES = DATA_DIR / "raw" / "coco2017" / "val2017"
TRAIN_OUT = DATA_DIR / "yolo_coco2014_edge49"
VAL_OUT = DATA_DIR / "yolo_val2017_edge49"
MIN_BOX_PX = 1.0


def clip_box(bbox: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    """COCO [x, y, w, h] → clipped [x1, y1, x2, y2] in pixels."""
    x, y, w, h = bbox
    return max(0.0, x), max(0.0, y), min(float(width), x + w), min(float(height), y + h)


def yolo_line(class_id: int, box: tuple[float, float, float, float], width: int, height: int) -> str:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
    w, h = (x2 - x1) / width, (y2 - y1) / height
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def build_labels(coco: dict, keep_background: bool,
                 class_index: dict[str, int] = CLASS_INDEX) -> tuple[dict[str, list[str]], dict]:
    """
    YOLO label lines per image file name, plus statistics.

    Returns (labels, stats); stats has images, boxes, per_class (boxes and
    images per class), skipped (annotations by reason) and image_ids.
    """
    cat_names = {c["id"]: c["name"] for c in coco["categories"]}
    images = {img["id"]: img for img in coco["images"]}
    labels: dict[str, list[str]] = {img["file_name"]: [] for img in coco["images"]}
    skipped: Counter = Counter()
    boxes_per_class: Counter = Counter()
    images_per_class: dict[str, set] = {n: set() for n in class_index}
    for ann in coco["annotations"]:
        name = cat_names[ann["category_id"]]
        if name not in class_index:
            skipped["class_not_in_edge49"] += 1
            continue
        if ann.get("iscrowd", 0):
            skipped["iscrowd"] += 1
            continue
        img = images[ann["image_id"]]
        box = clip_box(ann["bbox"], img["width"], img["height"])
        if box[2] - box[0] <= MIN_BOX_PX or box[3] - box[1] <= MIN_BOX_PX:
            skipped["box_le_1px"] += 1
            continue
        labels[img["file_name"]].append(yolo_line(class_index[name], box, img["width"], img["height"]))
        boxes_per_class[name] += 1
        images_per_class[name].add(img["id"])
    if not keep_background:
        labels = {fn: lines for fn, lines in labels.items() if lines}
    kept_ids = sorted(img["id"] for img in coco["images"] if img["file_name"] in labels)
    stats = {
        "images": len(labels),
        "images_with_boxes": sum(1 for v in labels.values() if v),
        "background_images": sum(1 for v in labels.values() if not v),
        "boxes": sum(boxes_per_class.values()),
        "per_class": {n: {"boxes": boxes_per_class[n], "images": len(images_per_class[n])} for n in class_index},
        "skipped_annotations": dict(skipped),
        "image_ids": kept_ids,
    }
    return labels, stats


def check_no_overlap(train_ids: list[int], val_ids: list[int]) -> None:
    overlap = set(train_ids) & set(val_ids)
    if overlap:
        raise AssertionError(f"{len(overlap)} image ids are in both train and val, e.g. {sorted(overlap)[:5]}")


def ensure_empty(out_dir: Path, force: bool) -> None:
    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        raise SystemExit(f"{out_dir} is not empty. Ask the user, then re-run with --force.")


def write_split(out_dir: Path, split: str, images_dir: Path | dict[str, Path], labels: dict[str, list[str]]) -> dict:
    """Write labels, link images and an image list.  Returns link/copy counts.

    images_dir: one source folder, or a source folder per file name (run-3
    set: train2014 and val2014 images)."""
    img_dir, lbl_dir = out_dir / "images" / split, out_dir / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    for fn, lines in labels.items():
        dst = img_dir / fn
        src = (images_dir[fn] if isinstance(images_dir, dict) else images_dir) / fn
        if dst.exists():
            counts["already_present"] += 1
        else:
            try:
                os.link(src, dst)
                counts["linked"] += 1
            except OSError:
                shutil.copy2(src, dst)
                counts["copied"] += 1
        (lbl_dir / (Path(fn).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    (out_dir / f"{split}.txt").write_text("".join(f"./images/{split}/{fn}\n" for fn in sorted(labels)), encoding="utf-8")
    return dict(counts)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=MODULE_ROOT).stdout.strip()
    except OSError:
        return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the 49-class COCO train/val sets for pico-A.")
    parser.add_argument("--force", action="store_true", help="write into non-empty output folders (ask first)")
    args = parser.parse_args()

    for p in (TRAIN_ANN, VAL_ANN, TRAIN_IMAGES, VAL_IMAGES):
        if not p.exists():
            raise SystemExit(f"missing: {p}")
    ensure_empty(TRAIN_OUT, args.force)
    ensure_empty(VAL_OUT, args.force)

    with open(TRAIN_ANN, encoding="utf-8") as f:
        train_coco = json.load(f)
    with open(VAL_ANN, encoding="utf-8") as f:
        val_coco = json.load(f)
    missing = [n for n in EDGE_CLASSES if n not in {c["name"] for c in train_coco["categories"]}]
    if missing:
        raise SystemExit(f"EDGE_CLASSES names not in the COCO categories: {missing}")

    train_labels, train_stats = build_labels(train_coco, keep_background=False)
    val_labels, val_stats = build_labels(val_coco, keep_background=True)
    check_no_overlap(train_stats["image_ids"], val_stats["image_ids"])
    print(f"train: {train_stats['images']} images, {train_stats['boxes']} boxes")
    print(f"val:   {val_stats['images']} images ({val_stats['background_images']} background), "
          f"{val_stats['boxes']} boxes")

    train_io = write_split(TRAIN_OUT, "train", TRAIN_IMAGES, train_labels)
    val_io = write_split(VAL_OUT, "val", VAL_IMAGES, val_labels)
    print(f"images: train {train_io}, val {val_io}")

    stamp = dt.datetime.now()
    report = {
        "script": "module3_edge/edge_training/build_coco_subset.py",
        "arguments": vars(args),
        "date": stamp.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "python": sys.version.split()[0],
        "rule": "category in EDGE_CLASSES, iscrowd == 0, clipped box w and h > 1 px; "
                "train keeps images with >= 1 box, val keeps all images (background as in EXP-11)",
        "classes": list(EDGE_CLASSES),
        "annotation_files": {
            "train": {"path": TRAIN_ANN.relative_to(DATA_DIR).as_posix(), "sha256": sha256(TRAIN_ANN)},
            "val": {"path": VAL_ANN.relative_to(DATA_DIR).as_posix(), "sha256": sha256(VAL_ANN)},
        },
        "outputs": {"train": TRAIN_OUT.relative_to(DATA_DIR).as_posix(), "val": VAL_OUT.relative_to(DATA_DIR).as_posix()},
        "image_files": {"train": train_io, "val": val_io},
        "train": {k: v for k, v in train_stats.items() if k != "image_ids"},
        "val": {k: v for k, v in val_stats.items() if k != "image_ids"},
        "train_val_image_id_overlap": 0,
    }
    out = MODULE_ROOT / "edge_training" / f"build_report_{stamp:%Y-%m-%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report: {out}")


if __name__ == "__main__":
    main()
