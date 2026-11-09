# edge_data/build_size_table.py
# ─────────────────────────────────────────────────────────────
# Module 3 – typical object sizes from NYU Depth V2 (WORK.md M2 step 7).
# No hand measuring: real extent = box extent (px) × distance (m) ÷ focal (px).
#
# Rows used: training split only (not val, not test), distance known, box not
# touching any crop/image border (a cut-off box would understate the size).
# Per class: n, median / Q1 / Q3 / IQR of height and width.  Classes with
# n < SIZE_TABLE_MIN_N are written with size_known = 0 and no numbers.
# Two name spaces in one file:
#   nyu    : every NYU class name (used to train the distance model)
#   edge49 : EDGE_CLASSES, pooling the NYU names mapped to them in
#            nyu_to_edge49.csv (used at run time)
# Caveat: box height × depth / fy is the object's extent projected at its
# median depth, not its physical height for objects seen at an angle.
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_data\build_size_table.py
# Output: module3_edge/edge_data/class_sizes_nyu_v1.csv (tracked in git;
# refuses to overwrite — a change is a new version, v2).
# v2 (M4, 2026-11-09): the same rule on the frozen NYU-Edge v1 instances
# (D-26 applied, nothing beyond 5.0 m):
#   ..\.venv\Scripts\python edge_data\build_size_table.py --instances <NYU_EDGE_DIR>\v1\instances_v1.csv --out edge_data\class_sizes_nyu_v2.csv
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import MODULE_ROOT, NYU_EDGE_DIR, SIZE_TABLE_MIN_N  # noqa: E402
from edge_data.nyu_instances import real_size_m  # noqa: E402
from edge_training.classes import EDGE_CLASSES  # noqa: E402

OUT_DEFAULT = MODULE_ROOT / "edge_data" / "class_sizes_nyu_v1.csv"
COLUMNS = ["name_space", "class_name", "n", "size_known", "height_median_m", "height_q1_m", "height_q3_m",
           "height_iqr_m", "width_median_m", "width_q1_m", "width_q3_m", "width_iqr_m", "nyu_names"]
BORDER_FLAGS = ("touches_left", "touches_right", "touches_top", "touches_bottom")


def usable(row: dict) -> bool:
    """Training split, distance known, box not cut by a border."""
    return (row["split"] == "train" and row["distance_m"] not in ("", None)
            and not any(int(row[k]) for k in BORDER_FLAGS))


def real_hw(row: dict, fx: float, fy: float) -> tuple[float, float]:
    d = float(row["distance_m"])
    return (real_size_m(int(row["y2"]) - int(row["y1"]), d, fy),
            real_size_m(int(row["x2"]) - int(row["x1"]), d, fx))


def summarise(name_space: str, class_name: str, hw: list[tuple[float, float]], min_n: int,
              nyu_names: str = "") -> dict:
    row = {"name_space": name_space, "class_name": class_name, "n": len(hw), "size_known": int(len(hw) >= min_n),
           "nyu_names": nyu_names}
    if len(hw) >= min_n:
        arr = np.asarray(hw, dtype=float)
        for j, dim in enumerate(("height", "width")):
            q1, med, q3 = np.percentile(arr[:, j], [25, 50, 75])
            row.update({f"{dim}_median_m": round(float(med), 4), f"{dim}_q1_m": round(float(q1), 4),
                        f"{dim}_q3_m": round(float(q3), 4), f"{dim}_iqr_m": round(float(q3 - q1), 4)})
    return row


def size_rows(instances: list[dict], fx: float, fy: float, mapping: dict[str, str], min_n: int) -> list[dict]:
    by_nyu: dict[str, list] = {}
    for r in instances:
        if usable(r):
            by_nyu.setdefault(r["class_name"], []).append(real_hw(r, fx, fy))
    rows = [summarise("nyu", name, by_nyu[name], min_n) for name in sorted(by_nyu)]
    for edge in EDGE_CLASSES:
        sources = sorted(n for n, e in mapping.items() if e == edge)
        pooled = [hw for n in sources for hw in by_nyu.get(n, [])]
        rows.append(summarise("edge49", edge, pooled, min_n, ";".join(sources)))
    return rows


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    from edge_data.nyu_mapping import load_mapping

    parser = argparse.ArgumentParser(description="Class size table from NYU Depth V2 training instances.")
    parser.add_argument("--dir", default=str(NYU_EDGE_DIR))
    parser.add_argument("--out", default=str(OUT_DEFAULT))
    parser.add_argument("--instances", default=None, help="instances CSV (default <dir>/instances.csv)")
    args = parser.parse_args()
    data, out = Path(args.dir), Path(args.out)
    inst_path = Path(args.instances) if args.instances else data / "instances.csv"
    if out.exists():
        raise SystemExit(f"{out} exists; a changed table is a new version (e.g. class_sizes_nyu_v2.csv).")

    cam = json.loads((data / "camera.json").read_text(encoding="utf-8"))
    mapping = load_mapping(data / "nyu_to_edge49.csv")
    with open(inst_path, newline="", encoding="utf-8") as f:
        instances = list(csv.DictReader(f))
    rows = size_rows(instances, cam["fx_rgb"], cam["fy_rgb"], mapping, SIZE_TABLE_MIN_N)
    builds = sorted(data.glob("build_nyu_edge_*.json"))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            cwd=MODULE_ROOT).stdout.strip()

    with open(out, "w", newline="", encoding="utf-8") as f:
        f.write(f"# {out.stem}: typical object height/width (m) from NYU Depth V2 labelled set\n"
                "# script: module3_edge/edge_data/build_size_table.py; "
                f"date {dt.datetime.now().isoformat(timespec='seconds')}; git {commit}\n"
                f"# data: NYU-Edge build {builds[-1].name if builds else '?'}; {inst_path.name} sha256 "
                f"{_sha256(inst_path)}; nyu_to_edge49.csv sha256 {_sha256(data / 'nyu_to_edge49.csv')}\n"
                f"# rows: training split only, no border-touching boxes; real = box px * rawDepth median / f "
                f"(fx {cam['fx_rgb']:.4f}, fy {cam['fy_rgb']:.4f}, camera.json); SIZE_TABLE_MIN_N {SIZE_TABLE_MIN_N}\n")
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    known = [r for r in rows if r["name_space"] == "edge49" and r["size_known"]]
    print(f"wrote {out}: {sum(r['name_space'] == 'nyu' for r in rows)} NYU classes, "
          f"{len(known)}/49 EDGE classes with a size: {[r['class_name'] for r in known]}")


if __name__ == "__main__":
    main()
