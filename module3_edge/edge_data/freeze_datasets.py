# edge_data/freeze_datasets.py
# ─────────────────────────────────────────────────────────────
# Module 3 – freeze the distance-model data (WORK.md M4 step 1, EXP-13).
#
# NYU-Edge v1  → NYU_EDGE_DIR/v1/
#   D-26 applied first: instances at exactly camera.json maxDepth (10.0 m,
#   clipped) → reason distance_eq_max_depth; every other instance beyond
#   NYU_MAX_DISTANCE_M (5.0 m) → distance_gt_max.
#   instances_v1.csv           kept instances + column edge_class (mapping)
#   excluded_instances_v1.csv  M2 exclusions + D-26 drops, one reason each
#   camera.json, splits.csv, nyu_to_edge49.csv   copied as they were
#   counts_by_class_v1.csv     per NYU class and split
#   manifest.json              version, counts per split / class / distance
#                              band, SHA-256 of every file, images digest
#
# OwnCheck v1  → OWNCHECK_DIR/v1/   (session S1, the latest attempt of each
#   placement; research/experiments/2026-11-07_owncheck/README.md)
#   placements_v1.csv  28 object placements: distance, reviewed frame-1 box
#   frames_v1.csv      every frame of those placements with the autolabel box
#   empty_v1.csv       every detection on the empty placements with a
#                      judgement (rule agreed with the user 2026-11-09,
#                      then the user's frame-1 review, else "unjudged")
#   copies of placements.csv, schedule.csv, the labels / detections /
#   review files and the calibration JSON; manifest.json
#
# A frozen version is never changed: both refuse an existing v1 folder
# (a fix is v2).  Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_data\freeze_datasets.py            # both
#   ..\.venv\Scripts\python edge_data\freeze_datasets.py --only nyu
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import (  # noqa: E402
    MODULE_ROOT, NYU_EDGE_DIR, NYU_MAX_DISTANCE_M, OWNCHECK_DIR, distance_band,
)

EXCLUDED_COLUMNS = ["image_index", "split", "scene", "class_name", "instance_id", "label_id", "mask_area_px",
                    "valid_frac", "distance_m", "reason"]
OWNCHECK_SESSION = "S1"


# ── helpers ───────────────────────────────────────────────────
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_digest(files: Iterable[Path], root: Path) -> str:
    """One SHA-256 over (relative path, file SHA-256) of many files, in path order."""
    h = hashlib.sha256()
    for p in sorted(files, key=lambda q: q.relative_to(root).as_posix()):
        h.update(f"{p.relative_to(root).as_posix()}\t{sha256(p)}\n".encode())
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=MODULE_ROOT).stdout.strip()
    except OSError:
        return ""


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def new_version_dir(path: Path) -> Path:
    if path.exists():
        raise SystemExit(f"{path} exists: a frozen version is never changed (a fix is a new version).")
    path.mkdir(parents=True)
    return path


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ── NYU-Edge v1 (tested) ──────────────────────────────────────
def apply_d26(rows: list[dict], max_depth: float, max_m: float = NYU_MAX_DISTANCE_M) -> tuple[list[dict], list[dict]]:
    """(kept, dropped); dropped rows get reason distance_eq_max_depth or distance_gt_max."""
    kept, dropped = [], []
    for r in rows:
        d = float(r["distance_m"])
        if d == max_depth:
            dropped.append({**r, "reason": "distance_eq_max_depth"})
        elif d > max_m:
            dropped.append({**r, "reason": "distance_gt_max"})
        else:
            kept.append(r)
    return kept, dropped


def nyu_counts(rows: list[dict]) -> dict:
    by_split = Counter(r["split"] for r in rows)
    images = defaultdict(set)
    bands: dict[str, Counter] = defaultdict(Counter)
    edge: dict[str, Counter] = defaultdict(Counter)
    dist: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        images[r["split"]].add(r["image_index"])
        d = float(r["distance_m"])
        bands[r["split"]][distance_band(d)] += 1
        dist[r["split"]].append(d)
        if r.get("edge_class"):
            edge[r["split"]][r["edge_class"]] += 1
    return {s: {"instances": by_split[s], "images": len(images[s]),
                "distance_min_m": min(dist[s]), "distance_max_m": max(dist[s]),
                "by_distance_band": dict(sorted(bands[s].items())),
                "edge49_instances": sum(edge[s].values()),
                "by_edge_class": dict(sorted(edge[s].items()))} for s in sorted(by_split)}


def freeze_nyu(src: Path = NYU_EDGE_DIR, max_m: float = NYU_MAX_DISTANCE_M) -> dict:
    from edge_data.nyu_mapping import load_mapping

    out = new_version_dir(src / "v1")
    cam = json.loads((src / "camera.json").read_text(encoding="utf-8"))
    mapping = load_mapping(src / "nyu_to_edge49.csv")
    instances = read_csv(src / "instances.csv")
    kept, dropped = apply_d26(instances, float(cam["maxDepth"]), max_m)
    for r in kept:
        r["edge_class"] = mapping.get(r["class_name"], "")
    inst_cols = list(instances[0].keys()) + ["edge_class"]
    write_csv(out / "instances_v1.csv", kept, inst_cols)
    excluded = [{**r, "distance_m": r.get("distance_m", "")} for r in read_csv(src / "excluded_instances.csv")]
    write_csv(out / "excluded_instances_v1.csv", excluded + dropped, EXCLUDED_COLUMNS)
    for name in ("camera.json", "splits.csv", "nyu_to_edge49.csv"):
        shutil.copy2(src / name, out / name)
    per_class = Counter((r["class_name"], r["split"]) for r in kept)
    classes = sorted({c for c, _ in per_class})
    write_csv(out / "counts_by_class_v1.csv",
              [{"class_name": c, "edge_class": mapping.get(c, ""),
                **{s: per_class[(c, s)] for s in ("train", "val", "test")}} for c in classes],
              ["class_name", "edge_class", "train", "val", "test"])
    images = sorted((src / "images").glob("*.png"))
    builds = sorted(src.glob("build_nyu_edge_*.json"))
    manifest = {
        "dataset": "NYU-Edge", "version": "v1", "frozen": dt.datetime.now().isoformat(timespec="seconds"),
        "script": "module3_edge/edge_data/freeze_datasets.py", "git_commit": git_commit(),
        "source_build": builds[-1].name if builds else "",
        "rule": f"M2 build (valid depth >= NYU_MIN_VALID_FRAC, mask >= NYU_MIN_MASK_AREA_PX) + D-26: drop distance "
                f"== maxDepth ({cam['maxDepth']} m, clipped) and distance > {max_m} m",
        "nyu_max_distance_m": max_m,
        "instances_kept": len(kept),
        "dropped_by_d26": dict(Counter(r["reason"] for r in dropped)),
        "dropped_by_d26_classes_top10": dict(Counter(r["class_name"] for r in dropped).most_common(10)),
        "excluded_in_m2": dict(Counter(r["reason"] for r in excluded)),
        "splits": nyu_counts(kept),
        "images": {"folder": "images/ (not copied)", "count": len(images), "digest_sha256": tree_digest(images, src)},
        "files_sha256": {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()},
        "source_files_sha256": {n: sha256(src / n) for n in ("instances.csv", "excluded_instances.csv")},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ── OwnCheck v1 (tested) ──────────────────────────────────────
def empty_rule(det_class: str, box: list[float]) -> str | None:
    """S1 empty-placement rule agreed with the user (2026-11-09); None = not covered."""
    x1, _, x2, _ = box
    if det_class == "person":
        return "ignored"
    if det_class == "bed":
        return "real_object"
    if det_class == "cup" and x1 >= 590:                  # side-table cup at the right edge
        return "real_object"
    if det_class == "vase":                               # the pen holder
        return "false_alarm"
    if det_class == "book" and x1 <= 5 and x2 <= 145:      # chess board at the left edge
        return "false_alarm"
    return None


def judge_empty(detections: list[dict], frame1_reviews: list[dict], iou_min: float = 0.5) -> list[dict]:
    """Judgement per empty-placement detection: rule, else the user's frame-1 decision (IoU ≥ iou_min), else unjudged."""
    out = []
    for d in detections:
        box = [float(d[k]) for k in ("x1", "y1", "x2", "y2")]
        verdict, source = empty_rule(d["det_class"], box), "rule"
        if verdict is None:
            source, verdict = "unjudged", "unjudged"
            for r in frame1_reviews:
                if r["placement_id"] == d["placement_id"] and r["det_class"] == d["det_class"] and r["x1"] != "" \
                        and iou(box, [float(r[k]) for k in ("x1", "y1", "x2", "y2")]) >= iou_min:
                    verdict, source = r["review"], "frame1_review"
                    break
        out.append({**d, "judgement": verdict, "judgement_source": source})
    return out


def owncheck_placements(placements: list[dict], reviews: list[dict], session: str) -> list[dict]:
    """One row per object placement (latest attempt) with its reviewed frame-1 box."""
    from edge_data.autolabel import latest_attempts

    by_pid = {r["placement_id"]: r for r in reviews if r["kind"] == "object"}
    rows = []
    for p in latest_attempts(placements, session):
        if p["object_id"] == "empty":
            continue
        rv = by_pid.get(p["placement_id"])
        if rv is None:
            raise SystemExit(f"{p['placement_id']} has no review decision")
        d = float(p["distance_m"])
        rows.append({"placement_id": p["placement_id"], "session": session, "attempt": p["attempt"],
                     "object_id": p["object_id"], "class_name": p["class_name"], "distance_m": p["distance_m"],
                     "distance_band": distance_band(d), "frames_dir": p["frames_dir"], "n_frames": p["n_frames"],
                     "frame1_path": rv["frame_path"], "x1": rv["x1"], "y1": rv["y1"], "x2": rv["x2"], "y2": rv["y2"],
                     "review": rv["review"], "usable": int(rv["review"] != "unusable"),
                     "camera_height_m": p["camera_height_m"], "surface_height_m": p["surface_height_m"],
                     "calib_file": p["calib_file"], "edge_warning": p["edge_warning"]})
    return rows


def freeze_owncheck(src: Path = OWNCHECK_DIR, session: str = OWNCHECK_SESSION) -> dict:
    sdir = src / session
    reviewed = sorted(sdir.glob("labels_reviewed_*.csv"))
    if not reviewed:
        raise SystemExit(f"no labels_reviewed_*.csv in {sdir}")
    rpath = reviewed[-1]
    reviews = read_csv(rpath)
    lpath = sdir / reviews[0]["labels_file"]
    dpath = lpath.with_name(lpath.name.replace("labels_", "detections_", 1))
    placements = read_csv(src / "placements.csv")
    calib = MODULE_ROOT / placements[0]["calib_file"]

    out = new_version_dir(src / "v1")
    prow = owncheck_placements(placements, reviews, session)
    write_csv(out / "placements_v1.csv", prow, list(prow[0].keys()))
    labels = read_csv(lpath)
    obj_ids = {r["placement_id"] for r in prow}
    frames = [r for r in labels if r["placement_id"] in obj_ids]
    write_csv(out / "frames_v1.csv", frames, list(labels[0].keys()))
    empty_ids = {p["placement_id"] for p in placements if p["object_id"] == "empty" and p["session"] == session}
    from edge_data.autolabel import latest_attempts
    valid_dirs = {p["frames_dir"] for p in latest_attempts(placements, session)}
    dets = [d for d in read_csv(dpath) if d["placement_id"] in empty_ids
            and d["frame_path"].rsplit("/", 1)[0] in valid_dirs]
    judged = judge_empty(dets, [r for r in reviews if r["kind"] == "empty"])
    write_csv(out / "empty_v1.csv", judged, list(judged[0].keys()) if judged else ["frame_path"])
    for p in (src / "placements.csv", src / "schedule.csv", lpath, dpath, rpath, calib):
        shutil.copy2(p, out / p.name)

    n_empty_frames = len({r["frame_path"] for r in labels if r["placement_id"] in empty_ids})
    manifest = {
        "dataset": "OwnCheck", "version": "v1", "frozen": dt.datetime.now().isoformat(timespec="seconds"),
        "script": "module3_edge/edge_data/freeze_datasets.py", "git_commit": git_commit(), "session": session,
        "record": "research/experiments/2026-11-07_owncheck/README.md",
        "object_placements": len(prow), "usable": sum(r["usable"] for r in prow),
        "by_class": dict(Counter(r["class_name"] for r in prow)),
        "by_distance_band": dict(sorted(Counter(r["distance_band"] for r in prow).items())),
        "object_frames": len(frames), "empty_placements": len(empty_ids), "empty_frames": n_empty_frames,
        "review": {"file": rpath.name, "frame1_boxes_reviewed": len(prow),
                   "review_fraction_of_object_frames": round(len(prow) / len(frames), 4),
                   "decisions": dict(Counter(r["review"] for r in prow))},
        "empty_detections": dict(Counter(r["judgement"] for r in judged)),
        "empty_detection_sources": dict(Counter(r["judgement_source"] for r in judged)),
        "empty_rule": "person ignored; bed and side-table cup (x1 >= 590) real objects; vase (pen holder) and "
                      "chess-board book (x1 <= 5, x2 <= 145) false alarms; others from the frame-1 review (IoU >= 0.5)",
        "known_issues": [
            "objects at 0.30 m partly outside the frame (user: the frame is too small); report 0.30 m separately",
            "hand-held objects at 0.30 m (P01, P08, P22 seen) and the remote held in its placements; person in view",
            "stand made of books; target book lying flat on top (several book boxes per frame)",
            "other objects in view: bottle on the bed, side-table cup / bottle / pen holder, chess board",
            "frame-1 boxes reviewed by the user; other frames carry unreviewed YOLO26n boxes",
        ],
        "camera": {"calib_file": placements[0]["calib_file"], "camera_height_m": placements[0]["camera_height_m"],
                   "surface_height_m": placements[0]["surface_height_m"]},
        "frames_digest_sha256": tree_digest({src / r["frame_path"] for r in labels}, src),
        "files_sha256": {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Freeze NYU-Edge v1 and OwnCheck v1.")
    ap.add_argument("--only", choices=["nyu", "owncheck"], default=None)
    args = ap.parse_args(argv)
    if args.only in (None, "nyu"):
        m = freeze_nyu()
        print(f"NYU-Edge v1: {m['instances_kept']} instances kept, D-26 dropped {m['dropped_by_d26']}")
        for s, c in m["splits"].items():
            print(f"  {s}: {c['instances']} instances / {c['images']} images, "
                  f"{c['distance_min_m']:.2f}-{c['distance_max_m']:.2f} m, edge49 {c['edge49_instances']}")
    if args.only in (None, "owncheck"):
        m = freeze_owncheck()
        print(f"OwnCheck v1: {m['object_placements']} placements ({m['usable']} usable), {m['object_frames']} "
              f"object frames, {m['empty_frames']} empty frames; empty detections {m['empty_detections']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
