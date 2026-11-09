# edge_data/make_schedule.py
# ─────────────────────────────────────────────────────────────
# Module 3 – own-camera check schedule (WORK.md M3 step 1).
#
# 4 objects × OWNCHECK_DISTANCES_M (0.30, 0.40, 0.50, 0.75, 1.00, 1.50,
# 2.00 m since the user's decision of 2026-11-08) = 28 placements, object
# centred, upright; one object at a time, nearest to farthest; then
# OWNCHECK_N_EMPTY placements with no object.  Each object's class must be
# in EDGE_CLASSES and have a known size in class_sizes_nyu_v1.csv.
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_data\make_schedule.py --objects bottle cup book remote
# Output: OWNCHECK_DIR/schedule.csv (refuses to overwrite).
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import MODULE_ROOT, OWNCHECK_DIR, OWNCHECK_DISTANCES_M, OWNCHECK_N_EMPTY  # noqa: E402
from edge_training.classes import EDGE_CLASSES  # noqa: E402

SCHEDULE_COLUMNS = ["placement_id", "object_id", "class_name", "distance_m", "done"]
SIZE_TABLE = MODULE_ROOT / "edge_data" / "class_sizes_nyu_v1.csv"


def classes_with_size(path: Path = SIZE_TABLE) -> set[str]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        return {r["class_name"] for r in rows if r["name_space"] == "edge49" and r["size_known"] == "1"}


def check_objects(objects: list[str], with_size: set[str]) -> None:
    for name in objects:
        if name not in EDGE_CLASSES:
            raise SystemExit(f"{name!r} is not in EDGE_CLASSES")
        if name not in with_size:
            raise SystemExit(f"{name!r} has no size in class_sizes_nyu_v1.csv; choose from {sorted(with_size)}")
    if len(set(objects)) != len(objects):
        raise SystemExit("objects must be different classes")


def make_rows(objects: list[str], distances=OWNCHECK_DISTANCES_M, n_empty: int = OWNCHECK_N_EMPTY) -> list[dict]:
    rows, k = [], 0
    for j, name in enumerate(objects, start=1):
        for d in sorted(distances):
            k += 1
            rows.append({"placement_id": f"P{k:02d}", "object_id": f"O{j}_{name.replace(' ', '_')}",
                         "class_name": name, "distance_m": f"{d:.2f}", "done": ""})
    for e in range(1, n_empty + 1):
        rows.append({"placement_id": f"E{e:02d}", "object_id": "empty", "class_name": "", "distance_m": "",
                     "done": ""})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the own-camera check schedule.")
    parser.add_argument("--objects", nargs="+", required=True, help="EDGE class names, e.g. bottle cup book remote")
    parser.add_argument("--out", default=str(OWNCHECK_DIR / "schedule.csv"))
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten (the recorder marks progress in it).")
    check_objects(args.objects, classes_with_size())
    rows = make_rows(args.objects)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SCHEDULE_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}: {sum(r['object_id'] != 'empty' for r in rows)} placements + "
          f"{sum(r['object_id'] == 'empty' for r in rows)} empty")


if __name__ == "__main__":
    main()
