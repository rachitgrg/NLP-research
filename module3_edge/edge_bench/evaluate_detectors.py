# edge_bench/evaluate_detectors.py
# ─────────────────────────────────────────────────────────────
# Module 3 – one evaluator for every detector (WORK.md M6 step 2, EXP-15).
#
# Reads YOLO-format labels of
#   data/yolo_val2017_edge49   (49 classes; main table; every model but best.pt)
#   data/yolo_val2017_15cls    (phase-1 15 classes; every model incl. best.pt)
# Runs each model once per image (edge_detectors/wrappers.py: score ≥ 0.001,
# ≤ 300 boxes), keeps its predictions (edge_bench/runs/<stamp>/, gitignored)
# and scores both label sets from them.  Matching = Ultralytics'
# DetectionValidator.match_predictions (greedy by IoU, one-to-one, same
# class, IoU thresholds 0.50:0.95); AP = ultralytics.utils.metrics.
# ap_per_class (mean over the classes present in the labels).  Also
# precision and recall at confidence 0.25 and IoU 0.5 (the app's operating
# point).
# Cross-check: stock YOLOv8n at 640 on the 15 classes must give mAP50
# 0.496 ± 0.01 (EXP-11, Ultralytics val); the result records pass / fail.
#
# Models (--models picks a subset).  pico-A weights must be given with
# --pico (recorded in the output); a run still training has a best.pt too,
# so nothing is picked automatically:
#   pico_224, pico_320, yolo26n_224, yolo26n_320, yolo26n_640, yolov8n_640,
#   best15_640, ssdlite320, frcnn_r50_v2, frcnn_mnv3_320
#
# Output (never overwrites) in research/experiments/2026-11-10_detector_comparison/:
#   detectors_<stamp>.csv            model × label set: mAP50, mAP50-95, P, R @0.25
#   detectors_per_class_<stamp>.csv  per class AP50, AP50-95, P, R @0.25
#   detectors_<stamp>.json           settings, weights SHA-256, cross-check
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_bench\evaluate_detectors.py --models yolov8n_640 --max-images 500
#   ..\.venv\Scripts\python edge_bench\evaluate_detectors.py              # everything
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import DATA_DIR, MODULE2_ROOT, MODULE_ROOT, PROJECT_ROOT  # noqa: E402
from edge_training.classes import EDGE_CLASSES  # noqa: E402

OUT_DIR = PROJECT_ROOT / "research" / "experiments" / "2026-11-10_detector_comparison"
RUNS_DIR = MODULE_ROOT / "edge_bench" / "runs"
PICO_RUNS = MODULE_ROOT / "edge_training" / "runs"
IOUV = np.linspace(0.5, 0.95, 10)
APP_CONF = 0.25
PHASE1_15 = ("person", "chair", "dining table", "couch", "bed", "bottle", "cup", "bowl", "laptop", "cell phone",
             "book", "tv", "backpack", "umbrella", "suitcase")
LABEL_SETS = {"edge49": (DATA_DIR / "yolo_val2017_edge49", tuple(EDGE_CLASSES)),
              "phase1_15": (DATA_DIR / "yolo_val2017_15cls", PHASE1_15)}
EXP11_YOLOV8N_MAP50 = 0.496


# ── scoring (tested) ──────────────────────────────────────────
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix (len(a), len(b)) of xyxy boxes (same formula as ultralytics box_iou)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-7)


def match_predictions(pred_cls: np.ndarray, true_cls: np.ndarray, iou: np.ndarray) -> np.ndarray:
    """(n_pred, 10) bool: prediction is a true positive at each IoU threshold (Ultralytics' rule)."""
    correct = np.zeros((len(pred_cls), len(IOUV)), dtype=bool)
    if len(pred_cls) == 0 or len(true_cls) == 0:
        return correct
    iou = iou * (true_cls[:, None] == pred_cls[None, :])
    for i, t in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= t)).T                 # (label, pred)
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1], i] = True
    return correct


def read_labels(label_file: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """YOLO label file → (class ids, xyxy pixels); missing / empty file = no boxes."""
    if not label_file.is_file():
        return np.zeros(0, int), np.zeros((0, 4))
    rows = [l.split() for l in label_file.read_text().splitlines() if l.strip()]
    if not rows:
        return np.zeros(0, int), np.zeros((0, 4))
    a = np.array(rows, dtype=float)
    cx, cy, w, h = a[:, 1] * width, a[:, 2] * height, a[:, 3] * width, a[:, 4] * height
    return a[:, 0].astype(int), np.column_stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def score(preds: dict[str, list[dict]], labels: dict[str, tuple[np.ndarray, np.ndarray]],
          names: tuple[str, ...]) -> tuple[dict, list[dict]]:
    """(overall, per class) for predictions {image: [det]} against labels {image: (cls, xyxy)}."""
    from ultralytics.utils.metrics import ap_per_class

    pos = {n: i for i, n in enumerate(names)}
    tps, confs, pcls, tcls = [], [], [], []
    for img, (lc, lb) in labels.items():
        dets = [d for d in preds.get(img, []) if d["class_name"] in pos]
        pc = np.array([pos[d["class_name"]] for d in dets], dtype=int)
        pb = np.array([d["bbox"] for d in dets], dtype=float).reshape(-1, 4)
        tps.append(match_predictions(pc, lc, box_iou(lb, pb)))
        confs.append(np.array([d["confidence"] for d in dets], dtype=float))
        pcls.append(pc)
        tcls.append(lc)
    tp, conf, pc, tc = (np.concatenate(x) for x in (tps, confs, pcls, tcls))
    res = ap_per_class(tp, conf, pc, tc)
    ap, classes = res[5], res[6]
    per_class = []
    for k, c in enumerate(classes):
        sel = (conf >= APP_CONF) & (pc == c)
        n_lab = int(np.sum(tc == c))
        tp_app = int(tp[sel, 0].sum())
        per_class.append({"class_id": int(c), "class_name": names[int(c)], "labels": n_lab,
                          "ap50": float(ap[k, 0]), "ap50_95": float(ap[k].mean()),
                          "precision_at_0.25": tp_app / int(sel.sum()) if sel.sum() else None,
                          "recall_at_0.25": tp_app / n_lab if n_lab else None})
    app = conf >= APP_CONF
    overall = {"images": len(labels), "labels": int(len(tc)), "classes_with_labels": int(len(classes)),
               "map50": float(ap[:, 0].mean()), "map50_95": float(ap.mean()),
               "precision_at_0.25": float(tp[app, 0].sum() / app.sum()) if app.sum() else None,
               "recall_at_0.25": float(tp[app, 0].sum() / len(tc)) if len(tc) else None,
               "mean_class_recall_at_0.25": float(np.mean([r["recall_at_0.25"] for r in per_class]))}
    return overall, per_class


# ── models ────────────────────────────────────────────────────
def _resolve_weights(path: str | None, needed: bool, flag: str) -> Path | None:
    if not needed and not path:
        return None
    if not path:
        raise SystemExit(f"requested model needs {flag} <best.pt>")
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"{flag}: {p} not found")
    return p.resolve()


def pico_weights(path: str | None, needed: bool) -> Path | None:
    return _resolve_weights(path, needed, "--pico")


def r4a_weights(path: str | None, needed: bool) -> Path | None:
    return _resolve_weights(path, needed, "--r4a")


EXPORT_VARIANTS = ("onnx_fp32", "tflite_fp32", "tflite_int8")


def export_specs(export_dir: Path | None) -> dict[str, dict]:
    """Board models from an edge_export/out/<stamp>/manifest.json (EXP-16): grove_<model>_<variant>,
    run by ExportedDetector at the board's fixed input size."""
    if export_dir is None:
        return {}
    from edge_export.grove import resolve_manifest_path

    man = json.loads((Path(export_dir) / "manifest.json").read_text(encoding="utf-8"))
    specs = {}
    for model, m in man["models"].items():
        if "names" not in m:                       # the distance MLP
            continue
        for v in EXPORT_VARIANTS:
            p = resolve_manifest_path(MODULE_ROOT, m["files"][v]["path"])
            specs[f"grove_{model}_{v}"] = {"kind": "exported", "path": p,
                                           "names": m["names"], "hw": tuple(man["input_hw"]),
                                           "strides": tuple(m.get("strides", (8, 16, 32))),
                                           "imgsz": "x".join(map(str, man["input_hw"]))}
    return specs


def model_specs(pico: Path | None, export_dir: Path | None = None, r4a: Path | None = None) -> dict[str, dict]:
    w = MODULE2_ROOT / "weights"
    best15 = MODULE2_ROOT / "training" / "runs" / "train" / "weights" / "best.pt"
    specs = {
        "pico_224": {"kind": "ultralytics", "path": pico, "imgsz": 224},
        "pico_320": {"kind": "ultralytics", "path": pico, "imgsz": 320},
        "yolo26n_224": {"kind": "ultralytics", "path": w / "yolo26n.pt", "imgsz": 224},
        "yolo26n_320": {"kind": "ultralytics", "path": w / "yolo26n.pt", "imgsz": 320},
        "yolo26n_640": {"kind": "ultralytics", "path": w / "yolo26n.pt", "imgsz": 640},
        "yolov8n_640": {"kind": "ultralytics", "path": w / "yolov8n.pt", "imgsz": 640},
        "best15_640": {"kind": "ultralytics", "path": best15, "imgsz": 640, "keep": PHASE1_15},
        "ssdlite320": {"kind": "torchvision", "name": "ssdlite320"},
        "frcnn_r50_v2": {"kind": "torchvision", "name": "frcnn_r50_v2"},
        "frcnn_mnv3_320": {"kind": "torchvision", "name": "frcnn_mnv3_320"},
    }
    if r4a is not None:
        specs["r4a_320"] = {"kind": "ultralytics", "path": r4a, "imgsz": 320}
    specs.update(export_specs(export_dir))
    for s in specs.values():
        s["label_sets"] = ["phase1_15"] if s.get("keep") == PHASE1_15 else ["edge49", "phase1_15"]
    return specs


def build(spec: dict, device: str):
    from edge_detectors.wrappers import TorchvisionDetector, UltralyticsDetector

    if spec["kind"] == "ultralytics":
        return UltralyticsDetector(spec["path"], spec["imgsz"], keep=spec.get("keep"), device=device)
    if spec["kind"] == "exported":
        from edge_detectors.raw_export import ExportedDetector

        return ExportedDetector(spec["path"], spec["names"], spec["hw"], keep=spec.get("keep"), strides=spec["strides"])
    return TorchvisionDetector(spec["name"], device=device)


def run_model(det, images: list[Path]) -> tuple[dict[str, list[dict]], float]:
    import cv2

    preds, t0 = {}, time.perf_counter()
    for k, p in enumerate(images, 1):
        preds[p.stem] = det.detect(cv2.imread(str(p)))
        if k % 1000 == 0:
            print(f"    {k}/{len(images)}", flush=True)
    return preds, time.perf_counter() - t0


def load_label_set(key: str, images: list[Path], sizes: dict[str, tuple[int, int]]) -> dict:
    """{image stem: (class ids, xyxy)}; sizes = {stem: (height, width)}."""
    root, _ = LABEL_SETS[key]
    return {p.stem: read_labels(root / "labels" / "val" / f"{p.stem}.txt", sizes[p.stem][1], sizes[p.stem][0])
            for p in images}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_csv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate every detector on val2017 (49 and 15 classes).")
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--pico", default=None, help="pico-A weights (needed for pico_224 / pico_320)")
    ap.add_argument("--r4a", default=None, help="run-4a fine-tuned weights (adds r4a_320)")
    ap.add_argument("--max-images", type=int, default=None, help="first N images only (quick check)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: the EXP-15 folder; use a scratch folder for smoke tests)")
    ap.add_argument("--export-dir", type=Path, default=None,
                    help="edge_export/out/<stamp> (adds the grove_<model>_<variant> board models, EXP-16)")
    ap.add_argument("--label-sets", nargs="+", choices=tuple(LABEL_SETS), default=None,
                    help="subset of label sets to score (default: all present on disk)")
    args = ap.parse_args(argv)
    out_dir = args.out or OUT_DIR

    import cv2
    import torch
    import torchvision
    import ultralytics

    r4a = r4a_weights(args.r4a, bool(args.models and "r4a_320" in args.models))
    names = args.models or list(model_specs(None, args.export_dir, r4a))
    pico = pico_weights(args.pico, any(n.startswith("pico") for n in names))
    specs = model_specs(pico, args.export_dir, r4a)
    unknown = [n for n in names if n not in specs]
    if unknown:
        raise SystemExit(f"unknown models {unknown}; choose from {list(specs)}")
    available_sets = {k for k, (root, _) in LABEL_SETS.items() if (root / "labels" / "val").is_dir()}
    selected_sets = set(args.label_sets) if args.label_sets else available_sets
    missing_sets = sorted(selected_sets - available_sets)
    if missing_sets:
        raise SystemExit(f"missing label set(s) on disk: {missing_sets}")
    images = sorted((DATA_DIR / "yolo_val2017_edge49" / "images" / "val").glob("*.jpg"))[:args.max_images]
    sizes = {p.stem: cv2.imread(str(p)).shape[:2] for p in images}
    labels = {k: load_label_set(k, images, sizes) for k in LABEL_SETS if k in selected_sets}

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = RUNS_DIR / stamp
    run_dir.mkdir(parents=True, exist_ok=False)
    device = "cpu" if args.device == "cpu" else (f"cuda:{args.device}" if args.device.isdigit() else args.device)
    rows, per_class_rows, weights_info = [], [], {}
    for name in names:
        spec = specs[name]
        print(f"{name} …", flush=True)
        det = build(spec, device if spec["kind"] == "torchvision" else args.device)
        preds, secs = run_model(det, images)
        (run_dir / f"{name}.json").write_text(json.dumps(preds), encoding="utf-8")
        if "path" in spec:
            weights_info[name] = {"file": str(Path(spec["path"]).name), "sha256": _sha256(Path(spec["path"]))}
        for key in spec["label_sets"]:
            if key not in labels:
                continue
            overall, per_class = score(preds, labels[key], LABEL_SETS[key][1])
            rows.append({"model": name, "label_set": key, "imgsz": spec.get("imgsz", "native"),
                         "seconds_total": round(secs, 1), **overall})
            per_class_rows += [{"model": name, "label_set": key, **r} for r in per_class]
            p_str = f"{overall['precision_at_0.25']:.3f}" if overall["precision_at_0.25"] is not None else "n/a"
            r_str = f"{overall['recall_at_0.25']:.3f}" if overall["recall_at_0.25"] is not None else "n/a"
            print(f"  {key}: mAP50 {overall['map50']:.4f}  mAP50-95 {overall['map50_95']:.4f}  "
                  f"P@0.25 {p_str}  R@0.25 {r_str}", flush=True)
    check = next((r for r in rows if r["model"] == "yolov8n_640" and r["label_set"] == "phase1_15"), None)
    cross = None if check is None else {
        "expected_map50": EXP11_YOLOV8N_MAP50, "got": round(check["map50"], 4),
        "passes": abs(check["map50"] - EXP11_YOLOV8N_MAP50) <= 0.01, "full_set": args.max_images is None}
    if cross:
        print(f"cross-check YOLOv8n@640 15 classes: {cross}", flush=True)
    paths = {k: out_dir / f"{k}_{stamp}.csv" for k in ("detectors", "detectors_per_class")}
    _write_csv(paths["detectors"], rows)
    _write_csv(paths["detectors_per_class"], per_class_rows)
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=MODULE_ROOT).stdout.strip()
    except OSError:
        commit = ""
    meta = {"script": "module3_edge/edge_bench/evaluate_detectors.py", "date": dt.datetime.now().isoformat(timespec="seconds"),
            "git_commit": commit, "pico_weights": "" if pico is None else (str(pico.relative_to(MODULE_ROOT))
                                                                     if pico.is_relative_to(MODULE_ROOT) else str(pico)),
            "images": len(images), "max_images": args.max_images, "device": args.device,
            "settings": {"score_threshold": 0.001, "max_det": 300, "app_conf": APP_CONF, "iou_thresholds": "0.50:0.95",
                         "ultralytics_nms_iou": 0.7, "matching": "Ultralytics match_predictions rule"},
            "export_dir": str(args.export_dir) if args.export_dir else "",
            "weights": weights_info, "cross_check_exp11": cross, "predictions_dir": str(run_dir.relative_to(MODULE_ROOT)),
            "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__,
                         "ultralytics": ultralytics.__version__, "opencv": cv2.__version__},
            "files": {k: p.name for k, p in paths.items()}}
    (out_dir / f"detectors_{stamp}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {paths['detectors']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
