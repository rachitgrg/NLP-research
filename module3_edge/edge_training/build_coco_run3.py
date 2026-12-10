# edge_training/build_coco_run3.py
# ─────────────────────────────────────────────────────────────
# Module 3 – 49-class training set for pico-A run 3 (EXP-12 run 3 design,
# user decision 2026-11-09): the COCO 2017 train equivalent,
#
#   train2014 (all images)  +  val2014 images that are NOT in val2017
#
# COCO 2017 re-split the 2014 images with the same image ids, so dropping
# the val2017 ids keeps the validation set (yolo_val2017_edge49, unchanged)
# unseen.  Same rule as build_coco_subset.py: category in EDGE_CLASSES,
# iscrowd == 0, clipped box w and h > 1 px; only images with ≥ 1 kept box.
#
#   → DATA_DIR/yolo_coco2017train_edge49/{images,labels}/train, train.txt
#     (images hard-linked from data/raw/coco2014/{train2014,val2014})
#   → edge_training/build_report_run3_<date_time>.json
#
# Asserts: no val2017 id in the output; the val2014 annotation and image
# folder agree on every file used; categories match by name.
# Refuses a non-empty output folder unless --force.  Runs 1–2's data
# (yolo_coco2014_edge49) is not touched.
#
# Usage (from module3_edge/), after val2014 images are in
# data/raw/coco2014/val2014:
#   ..\.venv\Scripts\python edge_training\build_coco_run3.py
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import DATA_DIR, MODULE_ROOT  # noqa: E402
from edge_training.build_coco_subset import (  # noqa: E402
    TRAIN_ANN, TRAIN_IMAGES, VAL_ANN, build_labels, ensure_empty, git_commit, sha256, write_split,
)
from edge_training.classes import EDGE_CLASSES  # noqa: E402

VAL2014_ANN = DATA_DIR / "raw" / "coco2014" / "annotations" / "instances_val2014.json"
VAL2014_IMAGES = DATA_DIR / "raw" / "coco2014" / "val2014"
RUN3_OUT = DATA_DIR / "yolo_coco2017train_edge49"


def drop_ids(coco: dict, ids: set[int]) -> tuple[dict, int]:
    """A copy of a COCO dict without the given image ids (and their annotations)."""
    images = [im for im in coco["images"] if im["id"] not in ids]
    keep = {im["id"] for im in images}
    anns = [a for a in coco["annotations"] if a["image_id"] in keep]
    return {**coco, "images": images, "annotations": anns}, len(coco["images"]) - len(images)


def merge(parts: list[tuple[str, dict, Path]], exclude_ids: set[int]) -> tuple[dict, dict, dict]:
    """
    Labels and source folders for several COCO parts, without exclude_ids.

    parts: (name, coco dict, image folder).  Returns (labels per file name,
    source folder per file name, report per part + total).
    """
    labels: dict[str, list[str]] = {}
    sources: dict[str, Path] = {}
    report: dict = {"parts": {}}
    seen_ids: set[int] = set()
    total_boxes: Counter = Counter()
    total_images: Counter = Counter()
    for name, coco, img_dir in parts:
        kept, dropped = drop_ids(coco, exclude_ids)
        lab, stats = build_labels(kept, keep_background=False)
        dup = seen_ids & set(stats["image_ids"])
        if dup:
            raise AssertionError(f"{len(dup)} image ids appear in two parts, e.g. {sorted(dup)[:5]}")
        dup_fn = labels.keys() & lab.keys()
        if dup_fn:
            raise AssertionError(f"file names in two parts, e.g. {sorted(dup_fn)[:3]}")
        seen_ids |= set(stats["image_ids"])
        labels.update(lab)
        sources.update({fn: img_dir for fn in lab})
        for c, v in stats["per_class"].items():
            total_boxes[c] += v["boxes"]
            total_images[c] += v["images"]
        report["parts"][name] = {"images_in_annotation": len(coco["images"]), "dropped_excluded_ids": dropped,
                                 "images": stats["images"], "boxes": stats["boxes"],
                                 "skipped_annotations": stats["skipped_annotations"]}
    leaked = seen_ids & exclude_ids
    if leaked:
        raise AssertionError(f"{len(leaked)} excluded ids in the output")
    report["total"] = {"images": len(labels), "boxes": sum(total_boxes.values()),
                       "per_class": {c: {"boxes": total_boxes[c], "images": total_images[c]} for c in EDGE_CLASSES}}
    report["image_ids"] = sorted(seen_ids)
    return labels, sources, report


def check_files_exist(labels: dict, sources: dict) -> None:
    missing = [fn for fn in labels if not (sources[fn] / fn).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} images missing on disk, e.g. {missing[:3]}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the run-3 49-class training set (COCO 2017 train equivalent).")
    ap.add_argument("--force", action="store_true", help="write into a non-empty output folder (ask first)")
    args = ap.parse_args()

    for p in (TRAIN_ANN, VAL2014_ANN, VAL_ANN, TRAIN_IMAGES, VAL2014_IMAGES):
        if not p.exists():
            raise SystemExit(f"missing: {p}")
    ensure_empty(RUN3_OUT, args.force)

    cocos = {}
    for key, path in (("train2014", TRAIN_ANN), ("val2014", VAL2014_ANN), ("val2017", VAL_ANN)):
        with open(path, encoding="utf-8") as f:
            cocos[key] = json.load(f)
    for key in ("train2014", "val2014"):
        missing = [n for n in EDGE_CLASSES if n not in {c["name"] for c in cocos[key]["categories"]}]
        if missing:
            raise SystemExit(f"EDGE_CLASSES not in {key} categories: {missing}")
    val2017_ids = {im["id"] for im in cocos["val2017"]["images"]}

    labels, sources, rep = merge([("train2014", cocos["train2014"], TRAIN_IMAGES),
                                  ("val2014_minus_val2017", cocos["val2014"], VAL2014_IMAGES)], val2017_ids)
    check_files_exist(labels, sources)
    for name, p in rep["parts"].items():
        print(f"{name}: {p['images']} images, {p['boxes']} boxes (dropped {p['dropped_excluded_ids']} val2017 ids)")
    print(f"total: {rep['total']['images']} images, {rep['total']['boxes']} boxes")

    io = write_split(RUN3_OUT, "train", sources, labels)
    print(f"images: {io}")
    stamp = dt.datetime.now()
    report = {
        "script": "module3_edge/edge_training/build_coco_run3.py",
        "arguments": vars(args),
        "date": stamp.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "python": sys.version.split()[0],
        "rule": "train2014 + (val2014 minus val2017 image ids); category in EDGE_CLASSES, iscrowd == 0, "
                "clipped box w and h > 1 px; images with >= 1 box",
        "classes": list(EDGE_CLASSES),
        "annotation_files": {k: {"path": p.relative_to(DATA_DIR).as_posix(), "sha256": sha256(p)}
                             for k, p in (("train2014", TRAIN_ANN), ("val2014", VAL2014_ANN),
                                          ("val2017_excluded", VAL_ANN))},
        "output": RUN3_OUT.relative_to(DATA_DIR).as_posix(),
        "validation_set": "yolo_val2017_edge49 (unchanged)",
        "image_files": io,
        "parts": rep["parts"],
        "train": rep["total"],
        "val2017_ids_in_output": 0,
    }
    out = MODULE_ROOT / "edge_training" / f"build_report_run3_{stamp:%Y-%m-%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report: {out}")


if __name__ == "__main__":
    main()
