# edge_training/val_sizes.py
# ─────────────────────────────────────────────────────────────
# Module 3 – validate one pico-A checkpoint at several input sizes on
# the 49-class val2017 set (EXP-12 run 3 design, 2026-11-09).  Answers
# "how much does a larger input help without retraining?".
#
# Each setting is Ultralytics' standard validation (conf 0.001, IoU 0.7,
# the same as the EXP-12 runs) at imgsz N.  Square letterbox by default;
# with --rect the batches are rectangular (for 640×480 images at 320:
# 320 × 256, the chip's QVGA input padded to stride 32).
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_training\val_sizes.py --weights <best.pt> --sizes 224 320 --rect-sizes 320 --out <folder>
# Writes <folder>/val_sizes_<YYYY-MM-DD_HHMMSS>.json and a per-class CSV
# (never overwrites).  Ultralytics' own output goes to
# edge_training/runs/val/ (gitignored).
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
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import DATA_DIR, MODULE_ROOT  # noqa: E402  (sets the offline flags first)
from edge_training.classes import EDGE_CLASSES  # noqa: E402
from edge_training.make_data_yaml import write_data_yaml  # noqa: E402

RUNS_DIR = MODULE_ROOT / "edge_training" / "runs" / "val"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=MODULE_ROOT).stdout.strip()
    except OSError:
        return ""


def summarise(metrics, setting: str, imgsz: int, rect: bool) -> tuple[dict, list[dict]]:
    """Overall numbers and per-class rows from an Ultralytics DetMetrics."""
    box = metrics.box
    overall = {"setting": setting, "imgsz": imgsz, "rect": rect, "precision": float(box.mp),
               "recall": float(box.mr), "map50": float(box.map50), "map50_95": float(box.map)}
    per_class = []
    for j, c in enumerate(box.ap_class_index):
        per_class.append({"setting": setting, "class_id": int(c), "class_name": EDGE_CLASSES[int(c)],
                          "precision": float(box.p[j]), "recall": float(box.r[j]),
                          "map50": float(box.all_ap[j, 0]), "map50_95": float(box.all_ap[j].mean())})
    return overall, per_class


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--sizes", type=int, nargs="+", default=[224, 320], help="square-letterbox sizes")
    ap.add_argument("--rect-sizes", type=int, nargs="*", default=[], help="sizes validated with rect batches")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    import torch
    import ultralytics
    from ultralytics import YOLO

    data_yaml = write_data_yaml(data_dir=DATA_DIR)
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    jpath = args.out / f"val_sizes_{stamp}.json"
    cpath = args.out / f"val_sizes_per_class_{stamp}.csv"
    if jpath.exists() or cpath.exists():
        raise SystemExit(f"{jpath} exists; refusing to overwrite")

    settings = [(s, False) for s in args.sizes] + [(s, True) for s in args.rect_sizes]
    overall_rows, class_rows = [], []
    for imgsz, rect in settings:
        setting = f"{imgsz}{'_rect' if rect else ''}"
        model = YOLO(str(args.weights))
        m = model.val(data=str(data_yaml), imgsz=imgsz, rect=rect, batch=args.batch, device=args.device,
                      plots=False, project=str(RUNS_DIR), name=f"{stamp}_{setting}", exist_ok=False, verbose=False)
        o, pc = summarise(m, setting, imgsz, rect)
        overall_rows.append(o)
        class_rows.extend(pc)
        print(f"{setting:10s} P {o['precision']:.3f}  R {o['recall']:.3f}  mAP50 {o['map50']:.4f}  "
              f"mAP50-95 {o['map50_95']:.4f}", flush=True)

    meta = {
        "script": "module3_edge/edge_training/val_sizes.py",
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "args": {k: str(v) for k, v in vars(args).items()},
        "weights_sha256": _sha256(args.weights),
        "data": "yolo_val2017_edge49 (val2017, 49 EDGE_CLASSES, 5,000 images)",
        "ultralytics_val_defaults": "conf 0.001, iou 0.7",
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "ultralytics": ultralytics.__version__,
                     "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""},
        "overall": overall_rows,
    }
    jpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with cpath.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(class_rows[0].keys()))
        wr.writeheader()
        wr.writerows(class_rows)
    print(f"wrote {jpath}\nwrote {cpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
