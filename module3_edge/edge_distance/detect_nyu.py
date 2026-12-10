# edge_distance/detect_nyu.py
# ─────────────────────────────────────────────────────────────
# Module 3 – YOLO26n boxes on the NYU-Edge v1 test images (WORK.md M5
# step 5, test set ii).  CPU (the GPU trains pico-A), 640 px, confidence
# ≥ 0.25 (phase-1 TARGET_CONFIDENCE_THRESHOLD).  Every detection is
# written; eval_distance.py keeps the 49 EDGE classes and matches them to
# the outline instances.
#
# Output (never overwrites): NYU_EDGE_DIR/detections/
#   yolo26n_test_<stamp>.csv  image_index, class_name, confidence, x1..y2
#   yolo26n_test_<stamp>.json settings, weights SHA-256, versions, counts
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_distance\detect_nyu.py
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import (  # noqa: E402
    NYU_EDGE_DIR, NYU_EDGE_VERSION_DIR, OWNCHECK_DETECTOR_WEIGHTS, add_phase1_to_path,
)

DET_DIR = NYU_EDGE_DIR / "detections"
COLUMNS = ["image_index", "class_name", "confidence", "x1", "y1", "x2", "y2"]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="YOLO26n on the NYU-Edge v1 test images.")
    ap.add_argument("--weights", type=Path, default=OWNCHECK_DETECTOR_WEIGHTS)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", default="yolo26n", help="filename prefix (default yolo26n)")
    args = ap.parse_args(argv)

    import cv2
    import torch
    import ultralytics

    torch.set_num_threads(4)
    with open(NYU_EDGE_VERSION_DIR / "splits.csv", newline="", encoding="utf-8") as f:
        images = sorted(int(r["image_index"]) for r in csv.DictReader(f) if r["split"] == args.split)
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    DET_DIR.mkdir(parents=True, exist_ok=True)
    cpath, jpath = DET_DIR / f"{args.tag}_{args.split}_{stamp}.csv", DET_DIR / f"{args.tag}_{args.split}_{stamp}.json"
    if cpath.exists():
        raise SystemExit(f"{cpath} exists")

    add_phase1_to_path()
    from detection.yolo_detector import YOLODetector
    det = YOLODetector(str(args.weights), args.conf, args.imgsz, "cpu")
    rows = []
    for k, idx in enumerate(images, 1):
        img = cv2.imread(str(NYU_EDGE_DIR / "images" / f"{idx:04d}.png"))
        if img is None:
            raise SystemExit(f"cannot read image {idx:04d}.png")
        for d in det.detect(img):
            x1, y1, x2, y2 = d["bbox"]
            rows.append({"image_index": idx, "class_name": d["class_name"], "confidence": d["confidence"],
                         "x1": x1, "y1": y1, "x2": x2, "y2": y2})
        if k % 100 == 0:
            print(f"{k}/{len(images)} images", flush=True)
    with open(cpath, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    meta = {"script": "module3_edge/edge_distance/detect_nyu.py", "date": dt.datetime.now().isoformat(timespec="seconds"),
            "dataset": "NYU-Edge v1", "split": args.split, "images": len(images), "detections": len(rows),
            "weights": args.weights.name, "weights_sha256": _sha256(args.weights), "imgsz": args.imgsz,
            "conf": args.conf, "device": "cpu",
            "versions": {"torch": torch.__version__, "ultralytics": ultralytics.__version__, "opencv": cv2.__version__}}
    jpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {cpath} ({len(rows)} detections on {len(images)} images)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
