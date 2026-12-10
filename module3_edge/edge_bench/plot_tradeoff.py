# edge_bench/plot_tradeoff.py
# ─────────────────────────────────────────────────────────────
# Module 3 – figures for the detector comparison (WORK.md M6 step 6).
#
#   tradeoff_<stamp>.png        GFLOPs (log x) vs mAP50-95 on the 49 classes,
#                               point area ∝ params, one label per model/size
#   detection_rate_<stamp>.png  NYU test detection rate (49 classes) per
#                               distance band, one line per model
#
# Inputs (default: the newest file of each kind in the EXP-15 folder):
# detectors_*.csv (evaluate_detectors.py), profile_*.csv (profile_models.py),
# detection_rate_nyu_*.csv (detection_distance.py).
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_bench\plot_tradeoff.py
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_bench.evaluate_detectors import OUT_DIR  # noqa: E402
from edge_config.config import DISTANCE_EVAL_BANDS  # noqa: E402

BAND_ORDER = [b[0] for b in DISTANCE_EVAL_BANDS]


def _latest(folder: Path, pattern: str) -> Path:
    files = sorted(folder.glob(pattern))
    if not files:
        raise SystemExit(f"no {pattern} in {folder}")
    return files[-1]


def _read(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tradeoff_points(detectors: list[dict], profile: list[dict]) -> list[dict]:
    """Models with both an edge49 mAP and a profile row."""
    prof = {r["model"]: r for r in profile}
    pts = []
    for r in detectors:
        if r["label_set"] == "edge49" and r["model"] in prof:
            pts.append({"model": r["model"], "gflops": float(prof[r["model"]]["gflops"]),
                        "params": int(prof[r["model"]]["params"]), "map50_95": float(r["map50_95"])})
    return pts


def band_rates(rate_rows: list[dict]) -> dict[str, dict[str, float]]:
    """{model: {band: detected / instances}} over all 49 classes."""
    acc: dict[str, dict[str, list[int]]] = {}
    for r in rate_rows:
        a = acc.setdefault(r["model"], {}).setdefault(r["band"], [0, 0])
        a[0] += int(r["detected"])
        a[1] += int(r["instances"])
    return {m: {b: d / n for b, (d, n) in bands.items() if n} for m, bands in acc.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Trade-off and detection-rate figures (EXP-15).")
    ap.add_argument("--folder", type=Path, default=OUT_DIR)
    ap.add_argument("--detectors", type=Path, default=None)
    ap.add_argument("--profile", type=Path, default=None)
    ap.add_argument("--rates", type=Path, default=None)
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    det_p = args.detectors or _latest(args.folder, "detectors_20*.csv")
    prof_p = args.profile or _latest(args.folder, "profile_*.csv")
    rate_p = args.rates or _latest(args.folder, "detection_rate_nyu_*.csv")
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")

    pts = tradeoff_points(_read(det_p), _read(prof_p))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for p in pts:
        ax.scatter(p["gflops"], p["map50_95"], s=max(20, p["params"] / 2e5), alpha=0.6)
        ax.annotate(p["model"], (p["gflops"], p["map50_95"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("GFLOPs per frame (FlopCounterMode, 2 per multiply-add; log scale)")
    ax.set_ylabel("mAP50-95, val2017, 49 classes")
    ax.set_title("Accuracy vs compute (point area ∝ parameters)")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out1 = args.folder / f"tradeoff_{stamp}.png"
    fig.savefig(out1, dpi=150)

    rates = band_rates(_read(rate_p))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for model, br in sorted(rates.items()):
        bands = [b for b in BAND_ORDER if b in br]
        ax.plot(bands, [br[b] for b in bands], marker="o", label=model)
    ax.set_xlabel("true distance band (m)")
    ax.set_ylabel("detection rate (IoU ≥ 0.5)")
    m = re.search(r"conf([0-9.]+)", rate_p.stem)
    ax.set_title("NYU-Edge v1 test, 49 classes" + (f", confidence ≥ {m.group(1)}" if m else ""))
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    out2 = args.folder / f"detection_rate_{stamp}.png"
    fig.savefig(out2, dpi=150)
    print(f"wrote {out1}\nwrote {out2}\ninputs: {det_p.name}, {prof_p.name}, {rate_p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
