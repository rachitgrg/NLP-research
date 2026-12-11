# edge_distance/rows.py
# ─────────────────────────────────────────────────────────────
# Module 3 – rows for the distance model and its evaluation (WORK.md M5).
# A row set is a dict of equal-length numpy arrays:
#   box (N,4) px · edges (N,4) bool L R T B · size_h, size_w, size_unknown
#   conf · distance (m) · cls (class used for the size and B0) ·
#   edge_class ("" if not one of the 49) · split · key (row id) · cam
#
# NYU-Edge v1 (outline boxes): sizes from the "nyu" name space, edge flags
#   from the crop region (instances_v1.csv touches_*; NYU images have an
#   invalid border).
# NYU-Edge v1 test with YOLO26n boxes: detections of the 49 classes matched
#   one-to-one to outline instances of the same EDGE class, IoU ≥ 0.5,
#   greedy by IoU; sizes from "edge49"; edges from the crop rule.
# OwnCheck v1: reviewed frame-1 boxes (or all frames with their YOLO26n
#   boxes); sizes "edge49"; own calibration; edges = within
#   OWNCHECK_EDGE_MARGIN_PX of the image edge.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from edge_config.config import NYU_EDGE_VERSION_DIR, OWNCHECK_DIR, OWNCHECK_EDGE_MARGIN_PX
from edge_distance.features import Camera, SizeTable, features_array

ROW_KEYS = ("box", "edges", "size_h", "size_w", "size_unknown", "conf", "distance", "cls", "edge_class", "split",
            "key")


def _read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def make_rows(records: list[dict], sizes: SizeTable, name_space: str, cam: Camera) -> dict:
    """records: dicts with box, edges, conf, distance, cls, edge_class, split, key."""
    sz = [sizes.get(r["cls"], name_space) for r in records]
    out = {
        "box": np.array([r["box"] for r in records], dtype=float).reshape(-1, 4),
        "edges": np.array([r["edges"] for r in records], dtype=bool).reshape(-1, 4),
        "size_h": np.array([s.height_m for s in sz]), "size_w": np.array([s.width_m for s in sz]),
        "size_unknown": np.array([0.0 if s.known else 1.0 for s in sz]),
        "conf": np.array([r["conf"] for r in records], dtype=float),
        "distance": np.array([r["distance"] for r in records], dtype=float),
        "cls": np.array([r["cls"] for r in records], dtype=object),
        "edge_class": np.array([r["edge_class"] for r in records], dtype=object),
        "split": np.array([r["split"] for r in records], dtype=object),
        "key": np.array([r["key"] for r in records], dtype=object),
        "cam": cam,
    }
    return out


def subset(rows: dict, mask: np.ndarray) -> dict:
    return {k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in rows.items()}


def features(rows: dict, box: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(features, best prior) of a row set; box overrides the boxes (jitter)."""
    return features_array(rows["box"] if box is None else box, rows["size_h"], rows["size_w"], rows["size_unknown"],
                          rows["conf"], rows["edges"], rows["cam"])


def area_fraction(rows: dict) -> np.ndarray:
    b, cam = rows["box"], rows["cam"]
    return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) / (cam.width * cam.height)


def jitter_boxes(box: np.ndarray, rng: np.random.Generator, frac: float, width: int, height: int) -> np.ndarray:
    """Move each box edge by a uniform ±frac of the box size; clip to the image; keep ≥ 1 px."""
    w, h = box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]
    d = rng.uniform(-frac, frac, size=box.shape) * np.column_stack([w, h, w, h])
    out = box + d
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, width)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, height)
    out[:, 2] = np.maximum(out[:, 2], out[:, 0] + 1)
    out[:, 3] = np.maximum(out[:, 3], out[:, 1] + 1)
    return out


# ── NYU-Edge v1 ───────────────────────────────────────────────
def nyu_camera(v1: Path = NYU_EDGE_VERSION_DIR) -> tuple[Camera, dict]:
    cam = json.loads((v1 / "camera.json").read_text(encoding="utf-8"))
    return Camera.from_nyu(cam), cam["crop_region_0based_halfopen"]


def nyu_instances(v1: Path = NYU_EDGE_VERSION_DIR) -> list[dict]:
    return _read(v1 / "instances_v1.csv")


def nyu_outline_rows(sizes: SizeTable, v1: Path = NYU_EDGE_VERSION_DIR, name_space: str = "nyu") -> dict:
    cam, _ = nyu_camera(v1)
    recs = [{"box": [float(r[k]) for k in ("x1", "y1", "x2", "y2")],
             "edges": [r[f"touches_{s}"] == "1" for s in ("left", "right", "top", "bottom")],
             "conf": 1.0, "distance": float(r["distance_m"]),
             "cls": r["edge_class"] if (name_space == "edge49" and r["edge_class"]) else r["class_name"],
             "edge_class": r["edge_class"],
             "split": r["split"], "key": f"{r['image_index']}:{r['class_name']}:{r['instance_id']}"}
            for r in nyu_instances(v1)]
    return make_rows(recs, sizes, name_space, cam)


def nyu_outline_49_rows(sizes: SizeTable, v1: Path = NYU_EDGE_VERSION_DIR, name_space: str = "edge49") -> dict:
    """NYU-Edge v1 outline rows restricted to the 49 EDGE_CLASSES using detector vocabulary priors."""
    cam, _ = nyu_camera(v1)
    recs = [{"box": [float(r[k]) for k in ("x1", "y1", "x2", "y2")],
             "edges": [r[f"touches_{s}"] == "1" for s in ("left", "right", "top", "bottom")],
             "conf": 1.0, "distance": float(r["distance_m"]), "cls": r["edge_class"], "edge_class": r["edge_class"],
             "split": r["split"], "key": f"{r['image_index']}:{r['class_name']}:{r['instance_id']}"}
            for r in nyu_instances(v1) if r["edge_class"]]
    return make_rows(recs, sizes, name_space, cam)


def blind_prior_rows(rows: dict, sizes: SizeTable, target_class: str, name_space: str = "edge49") -> dict:
    """Return a copy of `rows` with `target_class` priors masked as unknown (novel-class control)."""
    fb = sizes.get("__unknown_class__", name_space)
    mask = (rows["edge_class"] == target_class) | (rows["cls"] == target_class)
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in rows.items()}
    out["size_h"][mask] = fb.height_m
    out["size_w"][mask] = fb.width_m
    out["size_unknown"][mask] = 1.0
    return out


def crop_edges(box: list[float], crop: dict) -> list[bool]:
    """Same rule as edge_data/nyu_instances.touches (crop region, half-open)."""
    x1, y1, x2, y2 = box
    return [x1 <= crop["x0"], x2 >= crop["x1"], y1 <= crop["y0"], y2 >= crop["y1"]]


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_detections(instances: list[dict], detections: list[dict], iou_min: float = 0.5) -> list[tuple[int, int, float]]:
    """One-to-one (instance index, detection index, IoU), same EDGE class, IoU ≥ iou_min, greedy by IoU."""
    pairs = []
    for i, inst in enumerate(instances):
        for j, det in enumerate(detections):
            if inst["edge_class"] and det["class_name"] == inst["edge_class"]:
                v = iou(inst["box"], det["bbox"])
                if v >= iou_min:
                    pairs.append((v, i, j))
    used_i, used_j, out = set(), set(), []
    for v, i, j in sorted(pairs, reverse=True):
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            out.append((i, j, v))
    return sorted(out)


def nyu_instances_49(v1: Path = NYU_EDGE_VERSION_DIR, split: str = "test") -> dict[str, list[dict]]:
    """{image_index: [instance]} for the instances of the 49 classes in a split."""
    insts: dict[str, list[dict]] = {}
    for r in nyu_instances(v1):
        if r["split"] == split and r["edge_class"]:
            insts.setdefault(r["image_index"], []).append(
                {"box": [float(r[k]) for k in ("x1", "y1", "x2", "y2")], "edge_class": r["edge_class"],
                 "distance": float(r["distance_m"]), "key": f"{r['image_index']}:{r['class_name']}:{r['instance_id']}"})
    return insts


def nyu_detector_rows_from(dets_by_img: dict[str, list[dict]], sizes: SizeTable, v1: Path = NYU_EDGE_VERSION_DIR,
                           split: str = "test", min_conf: float = 0.0) -> tuple[dict, dict]:
    """Rows from detector boxes (conf ≥ min_conf) matched to NYU outlines (49 classes); also match counts."""
    cam, crop = nyu_camera(v1)
    recs, n_inst = [], 0
    for img, inst in nyu_instances_49(v1, split).items():
        n_inst += len(inst)
        dets = [d for d in dets_by_img.get(img, []) if d["confidence"] >= min_conf]
        for i, j, v in match_detections(inst, dets):
            d = dets[j]
            recs.append({"box": d["bbox"], "edges": crop_edges(d["bbox"], crop), "conf": d["confidence"],
                         "distance": inst[i]["distance"], "cls": inst[i]["edge_class"],
                         "edge_class": inst[i]["edge_class"], "split": split, "key": inst[i]["key"]})
    return make_rows(recs, sizes, "edge49", cam), {"instances_49": n_inst, "matched": len(recs)}


def nyu_detector_rows(sizes: SizeTable, detections_csv: Path, v1: Path = NYU_EDGE_VERSION_DIR,
                      split: str = "test") -> tuple[dict, dict]:
    """Rows from detect_nyu.py's YOLO26n boxes matched to NYU outlines (49 classes); also match counts."""
    by_img: dict[str, list[dict]] = {}
    for r in _read(detections_csv):
        by_img.setdefault(r["image_index"], []).append(
            {"class_name": r["class_name"], "confidence": float(r["confidence"]),
             "bbox": [float(r[k]) for k in ("x1", "y1", "x2", "y2")]})
    return nyu_detector_rows_from(by_img, sizes, v1, split)


# ── OwnCheck v1 ───────────────────────────────────────────────
def owncheck_camera(v1: Path = OWNCHECK_DIR / "v1") -> Camera:
    placements = _read(v1 / "placements_v1.csv")
    calib = json.loads((v1 / Path(placements[0]["calib_file"]).name).read_text(encoding="utf-8"))
    return Camera.from_calibration(calib)


def _own_edges(box: list[float], cam: Camera, margin: float = OWNCHECK_EDGE_MARGIN_PX) -> list[bool]:
    x1, y1, x2, y2 = box
    return [x1 <= margin, x2 >= cam.width - 1 - margin, y1 <= margin, y2 >= cam.height - 1 - margin]


def owncheck_rows(sizes: SizeTable, v1: Path = OWNCHECK_DIR / "v1", all_frames: bool = False) -> dict:
    """Reviewed frame-1 boxes (default) or every frame with a YOLO26n target box."""
    cam = owncheck_camera(v1)
    placements = {r["placement_id"]: r for r in _read(v1 / "placements_v1.csv") if r["usable"] == "1"}
    recs = []
    if not all_frames:
        for r in placements.values():
            box = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
            recs.append({"box": box, "edges": _own_edges(box, cam), "conf": 1.0, "distance": float(r["distance_m"]),
                         "cls": r["class_name"], "edge_class": r["class_name"], "split": "owncheck",
                         "key": r["placement_id"]})
    else:
        for r in _read(v1 / "frames_v1.csv"):
            if r["placement_id"] in placements and r["status"] == "detected":
                box = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
                recs.append({"box": box, "edges": _own_edges(box, cam), "conf": float(r["conf"]),
                             "distance": float(r["distance_m"]), "cls": r["class_name"], "edge_class": r["class_name"],
                             "split": "owncheck_frames", "key": r["frame_path"]})
    return make_rows(recs, sizes, "edge49", cam)
