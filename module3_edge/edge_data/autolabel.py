# edge_data/autolabel.py
# ─────────────────────────────────────────────────────────────
# Module 3 – own-camera check: automatic boxes (WORK.md M3 step 5,
# amended 2026-11-09 after session S1).
#
# Runs YOLO26n (640, conf ≥ OWNCHECK_DETECT_CONF, CPU) on every frame of
# the latest attempt of each recorded placement.
#
# Object placements: among the boxes of the target class, the one whose
# centre is nearest the image centre column (cx from the calibration, the
# recorder's cyan line) is the target.  Not the highest-confidence box:
# in S1 a second bottle lay on the bed, a cup / bottle stood on the side
# table and the stand was a stack of books (research/experiments/
# 2026-11-07_owncheck/README.md).  Ties (within TIE_PX) go to the higher
# confidence.  status = detected | missed.
#
# Empty placements: every detection is written with status
# false_positive, except classes in IGNORED_CLASSES (`person`: the user's
# hand / body was in view in S1) → status ignored.  Real objects (the
# side-table cup) are separated from false alarms in review_boxes.py.
#
# Output (never overwrites), in OWNCHECK_DIR/<session>/:
#   labels_<stamp>.csv       one row per target box / miss / empty-frame detection
#   detections_<stamp>.csv   every detection on every frame (for later checks)
#   labels_<stamp>.json      how it was produced (weights SHA-256, settings, counts)
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_data\autolabel.py --session S1
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Callable, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import (  # noqa: E402
    MODULE_ROOT, OWNCHECK_DETECT_CONF, OWNCHECK_DETECT_IMGSZ, OWNCHECK_DETECTOR_DEVICE, OWNCHECK_DETECTOR_WEIGHTS,
    OWNCHECK_DIR, add_phase1_to_path,
)

IGNORED_CLASSES = frozenset({"person"})
TIE_PX = 2.0                     # centre offsets this close count as a tie → higher confidence wins

LABEL_COLUMNS = ["frame_path", "placement_id", "attempt", "class_name", "distance_m", "x1", "y1", "x2", "y2",
                 "conf", "det_class", "centre_offset_px", "n_target_boxes", "box_source", "status"]
DETECTION_COLUMNS = ["frame_path", "placement_id", "det_class", "conf", "x1", "y1", "x2", "y2"]


# ── pure helpers (tested) ─────────────────────────────────────
def latest_attempts(placement_rows: Iterable[dict], session: str) -> list[dict]:
    """The valid (latest, recorded) attempt of each placement of `session`, in first-seen order."""
    latest: dict[str, dict] = {}
    for r in placement_rows:
        if r["session"] != session:
            continue
        pid = r["placement_id"]
        if pid not in latest or int(r["attempt"]) > int(latest[pid]["attempt"]):
            latest[pid] = r
    return [r for r in latest.values() if r["done"] == "yes"]


def pick_target(detections: list[dict], class_name: str, cx: float) -> tuple[dict | None, int, float | None]:
    """(box nearest the centre column, number of target-class boxes, its |centre x − cx|)."""
    hits = [d for d in detections if d["class_name"] == class_name]
    if not hits:
        return None, 0, None

    def offset(d: dict) -> float:
        x1, _, x2, _ = d["bbox"]
        return abs((x1 + x2) / 2.0 - cx)

    best = min(offset(d) for d in hits)
    near = [d for d in hits if offset(d) - best <= TIE_PX]
    chosen = max(near, key=lambda d: d["confidence"])
    return chosen, len(hits), offset(chosen)


def label_rows(placement: dict, frame_path: str, detections: list[dict], cx: float,
               box_source: str) -> list[dict]:
    """labels.csv rows for one frame."""
    base = {"frame_path": frame_path, "placement_id": placement["placement_id"], "attempt": placement["attempt"],
            "class_name": placement["class_name"], "distance_m": placement["distance_m"], "box_source": box_source}
    empty = {k: "" for k in ("x1", "y1", "x2", "y2", "conf", "det_class", "centre_offset_px", "n_target_boxes")}
    if placement["object_id"] == "empty":
        rows = []
        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            status = "ignored" if d["class_name"] in IGNORED_CLASSES else "false_positive"
            rows.append({**base, **empty, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": d["confidence"],
                         "det_class": d["class_name"], "status": status})
        return rows or [{**base, **empty, "status": "no_detection"}]
    chosen, n, off = pick_target(detections, placement["class_name"], cx)
    if chosen is None:
        return [{**base, **empty, "n_target_boxes": 0, "status": "missed"}]
    x1, y1, x2, y2 = chosen["bbox"]
    return [{**base, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": chosen["confidence"],
             "det_class": chosen["class_name"], "centre_offset_px": round(off, 1), "n_target_boxes": n,
             "status": "detected"}]


def summarise(labels: list[dict]) -> dict:
    """Per-placement detection rate (object placements) and false-positive counts (empty)."""
    per: dict[str, dict] = {}
    for r in labels:
        p = per.setdefault(r["placement_id"], {"frames": set(), "detected": set(), "false_positive": 0})
        p["frames"].add(r["frame_path"])
        if r["status"] == "detected":
            p["detected"].add(r["frame_path"])
        elif r["status"] == "false_positive":
            p["false_positive"] += 1
    return {pid: {"frames": len(p["frames"]), "detected_frames": len(p["detected"]),
                  "false_positive_boxes": p["false_positive"]} for pid, p in per.items()}


def frames_of(root: Path, placement: dict) -> list[Path]:
    return sorted((root / placement["frames_dir"]).glob("f*.jpg"))


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(root: Path, session: str, detect: Callable, read_image: Callable, cx: float, box_source: str,
        out_dir: Path, stamp: str, meta_extra: dict | None = None) -> dict:
    """Label every frame; writes the three files and returns the meta dict."""
    lpath, dpath, jpath = (out_dir / f"labels_{stamp}.csv", out_dir / f"detections_{stamp}.csv",
                           out_dir / f"labels_{stamp}.json")
    for p in (lpath, dpath, jpath):
        if p.exists():
            raise SystemExit(f"{p} exists; refusing to overwrite")
    with open(root / "placements.csv", newline="", encoding="utf-8") as f:
        placements = latest_attempts(csv.DictReader(f), session)
    if not placements:
        raise SystemExit(f"no recorded placements for session {session!r}")

    labels, dets_out = [], []
    for pl in placements:
        frames = frames_of(root, pl)
        if not frames:
            raise SystemExit(f"no frames in {root / pl['frames_dir']}")
        for fp in frames:
            rel = fp.relative_to(root).as_posix()
            dets = detect(read_image(str(fp)))
            for d in dets:
                x1, y1, x2, y2 = d["bbox"]
                dets_out.append({"frame_path": rel, "placement_id": pl["placement_id"], "det_class": d["class_name"],
                                 "conf": d["confidence"], "x1": x1, "y1": y1, "x2": x2, "y2": y2})
            labels.extend(label_rows(pl, rel, dets, cx, box_source))
        print(f"{pl['placement_id']} a{pl['attempt']}: {len(frames)} frames", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    for path, cols, rows in ((lpath, LABEL_COLUMNS, labels), (dpath, DETECTION_COLUMNS, dets_out)):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    meta = {"script": "module3_edge/edge_data/autolabel.py", "date": dt.datetime.now().isoformat(timespec="seconds"),
            "session": session, "box_source": box_source, "centre_column_cx": cx,
            "selection": "target-class box nearest the centre column; ties within "
                         f"{TIE_PX} px → higher confidence",
            "ignored_classes_on_empty": sorted(IGNORED_CLASSES), "placements": len(placements),
            "frames": len({r['frame_path'] for r in labels}), "per_placement": summarise(labels),
            "labels_csv": lpath.name, "detections_csv": dpath.name, **(meta_extra or {})}
    jpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="YOLO26n boxes for the own-camera check.")
    ap.add_argument("--session", required=True)
    ap.add_argument("--weights", type=Path, default=OWNCHECK_DETECTOR_WEIGHTS)
    ap.add_argument("--imgsz", type=int, default=OWNCHECK_DETECT_IMGSZ)
    ap.add_argument("--conf", type=float, default=OWNCHECK_DETECT_CONF)
    ap.add_argument("--device", default=OWNCHECK_DETECTOR_DEVICE)
    args = ap.parse_args(argv)

    import cv2
    import torch
    import ultralytics

    root = OWNCHECK_DIR
    with open(root / "placements.csv", newline="", encoding="utf-8") as f:
        first = next((r for r in csv.DictReader(f) if r["session"] == args.session), None)
    if first is None:
        raise SystemExit(f"no rows for session {args.session!r} in {root / 'placements.csv'}")
    calib_path = MODULE_ROOT / first["calib_file"]
    cx = float(json.loads(calib_path.read_text(encoding="utf-8"))["cx"])

    add_phase1_to_path()
    from detection.yolo_detector import YOLODetector
    det = YOLODetector(str(args.weights), args.conf, args.imgsz, args.device)
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    meta = run(root, args.session, det.detect, cv2.imread, cx, f"{args.weights.stem}@{args.imgsz}",
               root / args.session, stamp,
               {"weights": str(args.weights.name), "weights_sha256": _sha256(args.weights), "imgsz": args.imgsz,
                "conf": args.conf, "device": args.device, "calib_file": first["calib_file"],
                "versions": {"python": platform.python_version(), "torch": torch.__version__,
                             "ultralytics": ultralytics.__version__, "opencv": cv2.__version__}})
    print(f"wrote {meta['labels_csv']}, {meta['detections_csv']} in {root / args.session}")
    for pid, s in meta["per_placement"].items():
        print(f"  {pid}: {s['detected_frames']}/{s['frames']} frames detected"
              + (f", {s['false_positive_boxes']} FP boxes" if s["false_positive_boxes"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
