#!/usr/bin/env python3
# evaluate_baseline.py
# ─────────────────────────────────────────────────────────────────────────────
# Module 2 — Clean detector baseline on COCO val2017 (roadmap R2)
#
# Purpose
# ───────
# Compares the fine-tuned 15-class YOLOv8n (runs/train/weights/best.pt) with
# the stock 80-class yolov8n.pt on the SAME 15 classes, on images neither
# model was trained on:
#   • best.pt was fine-tuned on COCO train2014 only;
#   • yolov8n.pt (and so best.pt's starting point) was trained on train2017.
#   val2017 is disjoint from both. The train2014 hold-out used in EXP-03
#   overlaps train2017, which is why C4 (mAP50 0.481) is optimistic.
#
# Method
# ──────
#   instances_val2017.json
#       → keep boxes of the 15 classes (iscrowd = 0)
#       → two YOLO label sets over the same 5,000 images:
#           15-class indices (for best.pt) and COCO-80 indices (for yolov8n.pt)
#       → model.val() for each model (images without a target box stay in
#         as background, so false positives count)
#   Ultralytics computes AP only for classes that have labels, so the stock
#   model's predictions for its other 65 classes do not enter the means.
#
# Inputs (download once, with approval; ~1 GB):
#   DATA_DIR/raw/coco2017/val2017/*.jpg
#   DATA_DIR/raw/coco2017/annotations/instances_val2017.json
#
# Outputs (never overwritten; a new timestamp per run):
#   DATA_DIR/yolo_val2017_15cls/, DATA_DIR/yolo_val2017_coco80/  (labels + image hard links)
#   training/eval/baseline_val2017_<date_time>.csv   per class, both models
#   training/eval/baseline_val2017_<date_time>.json  settings and summary
#   training/runs/eval_baseline/<model>_<date_time>/ Ultralytics output (gitignored)
#
# Usage (from module2_vision/training/):
#   ..\..\.venv\Scripts\python evaluate_baseline.py
#   ..\..\.venv\Scripts\python evaluate_baseline.py --max-images 500   # quick check
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

TRAINING_DIR = Path(__file__).resolve().parent
MODULE_DIR = TRAINING_DIR.parent
PROJECT_ROOT = TRAINING_DIR.parents[1]
DATA_DIR = Path(os.environ.get("DATA_DIR", PROJECT_ROOT / "data"))

COCO17_DIR = DATA_DIR / "raw" / "coco2017"
IMAGES_DIR = COCO17_DIR / "val2017"
ANNOTATIONS_PATH = COCO17_DIR / "annotations" / "instances_val2017.json"

FINETUNED_PATH = TRAINING_DIR / "runs" / "train" / "weights" / "best.pt"
STOCK_PATH = MODULE_DIR / "weights" / "yolov8n.pt"

EVAL_DIR = TRAINING_DIR / "eval"
RUNS_DIR = TRAINING_DIR / "runs" / "eval_baseline"

# Same order as train.py TARGET_CLASSES (index = class id of best.pt)
TARGET_CLASSES: list[str] = [
    "person", "chair", "dining table", "couch", "bed",
    "bottle", "cup", "bowl", "laptop", "cell phone",
    "book", "tv", "backpack", "umbrella", "suitcase",
]


def coco_box_to_yolo(bbox: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    """COCO [x, y, w, h] in pixels → YOLO (cx, cy, w, h) normalised to 0–1, clipped to the image."""
    x, y, w, h = bbox
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    return ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height)


def build_label_lines(coco: dict, class_index: dict[str, int]) -> tuple[dict[str, list[str]], dict[str, int]]:
    """
    YOLO label lines per image file name for the classes in class_index.

    Crowd boxes and boxes with no area are dropped. Every image is returned,
    with an empty list if it has no target box (background image).
    Also returns the number of boxes per class.
    """
    cat_names = {c["id"]: c["name"] for c in coco["categories"]}
    images = {img["id"]: img for img in coco["images"]}
    lines: dict[str, list[str]] = {img["file_name"]: [] for img in coco["images"]}
    counts: dict[str, int] = defaultdict(int)
    for ann in coco["annotations"]:
        name = cat_names[ann["category_id"]]
        if name not in class_index or ann.get("iscrowd", 0):
            continue
        img = images[ann["image_id"]]
        cx, cy, w, h = coco_box_to_yolo(ann["bbox"], img["width"], img["height"])
        if w <= 0 or h <= 0:
            continue
        lines[img["file_name"]].append(f"{class_index[name]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        counts[name] += 1
    return lines, dict(counts)


def write_dataset(dataset_dir: Path, file_names: list[str], lines: dict[str, list[str]],
                  names: dict[int, str]) -> Path:
    """Write labels, hard-link the images (copy if linking fails) and a dataset yaml. Returns the yaml path."""
    img_dir = dataset_dir / "images" / "val"
    lbl_dir = dataset_dir / "labels" / "val"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for fn in file_names:
        dst = img_dir / fn
        if not dst.exists():
            try:
                os.link(IMAGES_DIR / fn, dst)
            except OSError:
                shutil.copy2(IMAGES_DIR / fn, dst)
        (lbl_dir / (Path(fn).stem + ".txt")).write_text("\n".join(lines[fn]), encoding="utf-8")
    # An explicit image list, so a smaller --max-images run never sees images
    # linked by an earlier, larger run (nothing in data/ is deleted)
    list_path = dataset_dir / "val.txt"
    list_path.write_text("\n".join(f"./images/val/{fn}" for fn in file_names) + "\n", encoding="utf-8")
    yaml_path = dataset_dir / "dataset.yaml"
    body = [f"path: {dataset_dir.as_posix()}", "train: val.txt", "val: val.txt", f"nc: {len(names)}", "names:"]
    body += [f"  {i}: {n}" for i, n in sorted(names.items())]
    yaml_path.write_text("\n".join(body) + "\n", encoding="utf-8")
    return yaml_path


def evaluate(model_path: Path, yaml_path: Path, run_name: str, args: argparse.Namespace) -> dict:
    """Run Ultralytics validation; return per-class AP and speed."""
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(yaml_path), split="val", imgsz=args.imgsz, batch=args.batch,
        conf=0.001, iou=0.7, device=args.device, plots=False,
        project=str(RUNS_DIR), name=run_name, exist_ok=False, verbose=False,
    )
    names = metrics.names
    per_class = {}
    for i, c in enumerate(metrics.ap_class_index):
        p, r, ap50, ap = metrics.box.class_result(i)
        per_class[names[int(c)]] = {"precision": p, "recall": r, "ap50": ap50, "ap50_95": ap}
    return {
        "per_class": per_class,
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "speed_ms": {k: float(v) for k, v in metrics.speed.items()},
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tuned vs stock YOLOv8n on COCO val2017, same 15 classes (R2).")
    p.add_argument("--max-images", type=int, default=0, help="first N images only (0 = all 5,000)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=1, help="1 gives per-frame speed comparable to the live app")
    p.add_argument("--device", default="0", help="'0' = first CUDA GPU, 'cpu' = CPU")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    for path in (IMAGES_DIR, ANNOTATIONS_PATH, FINETUNED_PATH, STOCK_PATH):
        if not path.exists():
            sys.exit(f"[ERROR] Missing: {path}\n"
                     "        val2017 images + annotations go in DATA_DIR/raw/coco2017/ (see the header).")

    from ultralytics import YOLO
    import torch
    import ultralytics

    coco = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
    file_names = sorted(img["file_name"] for img in coco["images"])
    if args.max_images:
        file_names = file_names[: args.max_images]

    stock_names: dict[int, str] = YOLO(str(STOCK_PATH)).names
    missing = [c for c in TARGET_CLASSES if c not in stock_names.values()]
    if missing:
        sys.exit(f"[ERROR] Stock model lacks classes: {missing}")
    idx15 = {n: i for i, n in enumerate(TARGET_CLASSES)}
    idx80 = {n: i for i, n in stock_names.items() if n in idx15}

    lines15, counts = build_label_lines(coco, idx15)
    lines80, _ = build_label_lines(coco, idx80)
    yaml15 = write_dataset(DATA_DIR / "yolo_val2017_15cls", file_names, lines15, dict(enumerate(TARGET_CLASSES)))
    yaml80 = write_dataset(DATA_DIR / "yolo_val2017_coco80", file_names, lines80, stock_names)
    n_boxes = sum(len(lines15[fn]) for fn in file_names)
    n_with = sum(bool(lines15[fn]) for fn in file_names)
    print(f"  {len(file_names):,} images ({n_with:,} with a target box), {n_boxes:,} boxes, 15 classes")

    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    results = {
        "fine-tuned (best.pt, 15 classes)": evaluate(FINETUNED_PATH, yaml15, f"finetuned_{stamp}", args),
        "stock (yolov8n.pt, 80 classes)": evaluate(STOCK_PATH, yaml80, f"stock_{stamp}", args),
    }

    EVAL_DIR.mkdir(exist_ok=True)
    csv_path = EVAL_DIR / f"baseline_val2017_{stamp}.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "class", "boxes", "precision", "recall", "ap50", "ap50_95"])
        for model, res in results.items():
            for cls in TARGET_CLASSES:
                m = res["per_class"].get(cls)
                if m:
                    w.writerow([model, cls, counts.get(cls, 0)] + [f"{m[k]:.4f}" for k in ("precision", "recall", "ap50", "ap50_95")])
            w.writerow([model, "ALL", n_boxes, f"{res['precision']:.4f}", f"{res['recall']:.4f}",
                        f"{res['map50']:.4f}", f"{res['map50_95']:.4f}"])

    summary = {
        "date": stamp,
        "script": "module2_vision/training/evaluate_baseline.py",
        "dataset": "COCO val2017 (instances_val2017.json), 15 classes, iscrowd=0, background images kept",
        "images": len(file_names), "images_with_target": n_with, "boxes": n_boxes, "boxes_per_class": counts,
        "settings": {"imgsz": args.imgsz, "batch": args.batch, "conf": 0.001, "iou": 0.7, "device": args.device},
        "models": {"fine-tuned": str(FINETUNED_PATH.relative_to(PROJECT_ROOT)), "stock": str(STOCK_PATH.relative_to(PROJECT_ROOT))},
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "results": {m: {k: v for k, v in r.items() if k != "per_class"} for m, r in results.items()},
    }
    json_path = csv_path.with_suffix(".json")
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print()
    for model, res in results.items():
        print(f"  {model:34s} mAP50 {res['map50']:.3f}  mAP50-95 {res['map50_95']:.3f}  "
              f"inference {res['speed_ms'].get('inference', float('nan')):.1f} ms/img")
    print(f"\n  Saved: {csv_path}\n         {json_path}")


if __name__ == "__main__":
    main()
