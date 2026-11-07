# edge_data/nyu_edge_report.py
# ─────────────────────────────────────────────────────────────
# Module 3 – dataset report for NYU-Edge (WORK.md M2 step 8).
# Reads data/nyu_edge/ (built by build_nyu_edge.py) and the size table;
# writes into the experiment folder (never overwrites; dated names):
#   nyu_edge_report_<date_time>.json        counts, histogram, exclusions, hashes
#   nyu_edge_per_class_<date_time>.csv      kept instances per NYU class and split
#   nyu_edge_edge49_<date_time>.csv         kept instances per EDGE class and split (mapped)
#   nyu_edge_distance_hist_<date_time>.png  distance histogram (all vs 49-class overlap)
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_data\nyu_edge_report.py --out ..\research\experiments\2026-11-07_nyu_edge_dataset
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import MODULE_ROOT, NYU_EDGE_DIR  # noqa: E402
from edge_data.nyu_mapping import load_mapping  # noqa: E402
from edge_training.classes import EDGE_CLASSES  # noqa: E402

SPLITS = ("train", "val", "test")
HIST_EDGES = [round(0.25 * k, 2) for k in range(0, 41)]      # 0–10 m in 0.25 m bins (maxDepth 10 m)
BAND = (0.3, 3.0)


def distance_summary(distances: list[float]) -> dict:
    d = np.asarray(distances, dtype=float)
    counts, _ = np.histogram(d, bins=HIST_EDGES)
    return {"n": int(d.size), "min": round(float(d.min()), 3), "median": round(float(np.median(d)), 3),
            "max": round(float(d.max()), 3), "in_0.3_3.0_m": int(((d >= BAND[0]) & (d <= BAND[1])).sum()),
            "below_0.45_m": int((d <= 0.45).sum()),
            "hist_bin_edges_m": HIST_EDGES, "hist_counts": counts.tolist()}


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="NYU-Edge dataset report.")
    parser.add_argument("--dir", default=str(NYU_EDGE_DIR))
    parser.add_argument("--sizes", default=str(MODULE_ROOT / "edge_data" / "class_sizes_nyu_v1.csv"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    data, out = Path(args.dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = f"{dt.datetime.now():%Y-%m-%d_%H%M%S}"

    mapping = load_mapping(data / "nyu_to_edge49.csv")
    with open(data / "instances.csv", newline="", encoding="utf-8") as f:
        inst = list(csv.DictReader(f))
    with open(data / "excluded_instances.csv", newline="", encoding="utf-8") as f:
        excl = list(csv.DictReader(f))
    build = sorted(data.glob("build_nyu_edge_*.json"))[-1]
    build_report = json.loads(build.read_text(encoding="utf-8"))

    per_class = Counter((r["class_name"], r["split"]) for r in inst)
    overlap = [r for r in inst if r["class_name"] in mapping]
    per_edge = Counter((mapping[r["class_name"]], r["split"]) for r in overlap)

    with open(out / f"nyu_edge_per_class_{stamp}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["nyu_class", "edge_class", *SPLITS, "total"])
        for name in sorted({r["class_name"] for r in inst}, key=lambda n: -sum(per_class[(n, s)] for s in SPLITS)):
            c = [per_class[(name, s)] for s in SPLITS]
            w.writerow([name, mapping.get(name, ""), *c, sum(c)])
    with open(out / f"nyu_edge_edge49_{stamp}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["edge_class", *SPLITS, "total", "nyu_names"])
        for e in EDGE_CLASSES:
            c = [per_edge[(e, s)] for s in SPLITS]
            w.writerow([e, *c, sum(c), ";".join(sorted(n for n, m in mapping.items() if m == e))])

    dist_all = {s: [float(r["distance_m"]) for r in inst if r["split"] == s] for s in SPLITS}
    dist_49 = {s: [float(r["distance_m"]) for r in overlap if r["split"] == s] for s in SPLITS}
    files = [data / n for n in ("instances.csv", "excluded_instances.csv", "camera.json", "splits.csv",
                                "nyu_class_names.csv", "nyu_to_edge49.csv", "nyu_mapping_candidates.csv")]
    files += [build, Path(args.sizes)]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            cwd=MODULE_ROOT).stdout.strip()

    report = {
        "script": "module3_edge/edge_data/nyu_edge_report.py",
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit,
        "dataset": "NYU Depth V2 labelled set (1,449 images), official 795/654 split; val = 15 % of train by scene",
        "build_report": build.name,
        "images_per_split": build_report["split_images"],
        "scenes_per_split": build_report["split_scenes"],
        "thresholds": build_report["thresholds"],
        "instances_kept_per_split": {s: len(dist_all[s]) for s in SPLITS},
        "instances_kept_total": len(inst),
        "nyu_classes_with_kept_instances": len({r["class_name"] for r in inst}),
        "edge49_overlap": {
            "nyu_names_mapped": len(mapping),
            "edge_classes_mapped": len(set(mapping.values())),
            "edge_classes_with_instances": len({mapping[r["class_name"]] for r in overlap}),
            "edge_classes_without_instances": [e for e in EDGE_CLASSES
                                               if not any(per_edge[(e, s)] for s in SPLITS)],
            "instances_per_split": {s: len(dist_49[s]) for s in SPLITS},
        },
        "excluded_total": len(excl),
        "excluded_by_reason": dict(Counter(r["reason"] for r in excl)),
        "excluded_by_reason_and_split": {f"{k[0]}|{k[1]}": v for k, v in
                                         sorted(Counter((r["reason"], r["split"]) for r in excl).items())},
        "excluded_valid_frac_top_classes": Counter(r["class_name"] for r in excl
                                                   if r["reason"] == "valid_frac_lt_min").most_common(15),
        "kept_flags": {"touches_any_border": sum(any(int(r[k]) for k in ("touches_left", "touches_right",
                                                                         "touches_top", "touches_bottom"))
                                                 for r in inst),
                       "not_in_crop": sum(1 for r in inst if r["in_crop"] == "0")},
        "distance_all": {s: distance_summary(v) for s, v in dist_all.items()},
        "distance_edge49": {s: distance_summary(v) for s, v in dist_49.items() if v},
        "files": {str(p.name): {"bytes": p.stat().st_size, "sha256": _sha(p)} for p in files},
        "inputs": build_report["inputs"],
        "images_dir": {"files": len(list((data / "images").glob("*.png"))),
                       "bytes": sum(p.stat().st_size for p in (data / "images").glob("*.png"))},
    }
    rpath = out / f"nyu_edge_report_{stamp}.json"
    rpath.write_text(json.dumps(report, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    all_d = [d for v in dist_all.values() for d in v]
    e49_d = [d for v in dist_49.values() for d in v]
    ax.hist(all_d, bins=HIST_EDGES, color="#9aa7b8", label=f"all kept instances (n={len(all_d):,})")
    ax.hist(e49_d, bins=HIST_EDGES, color="#2f6db5", label=f"49-class overlap (n={len(e49_d):,})")
    ax.axvspan(*BAND, color="#f2c14e", alpha=0.15, label="0.3–3 m")
    ax.set_xlabel("instance distance: median Kinect rawDepth over mask (m)")
    ax.set_ylabel("instances")
    ax.set_title("NYU-Edge: distance of kept instances (all splits)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / f"nyu_edge_distance_hist_{stamp}.png")
    print(f"wrote {rpath} (+ per-class CSVs and histogram, stamp {stamp})")


if __name__ == "__main__":
    main()
