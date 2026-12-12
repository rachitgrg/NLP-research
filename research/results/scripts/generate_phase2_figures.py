# generate_phase2_figures.py
# Paper figures 15-20 for phase 2 (TinyReach), WORK.md M10 step 2, 300 dpi PNG:
#   fig_15  detector size vs accuracy (EXP-15): GFLOPs (log) vs val2017-49 mAP50-95, labelled points
#   fig_16  distance MAE per true-distance band, methods side by side (EXP-14, + EXP-20 head if run),
#           NYU test (49 classes) and OwnCheck panels
#   fig_17  per-class distance MAE on NYU test, pinhole prior vs ours (classes with n >= 30)
#   fig_18  int8 vs fp32 on the Grove board path (EXP-16): mAP50-95 and NYU <= 2 m detection, two panels
#   fig_19  pilot time to touch, paired per participant A -> B (EXP-18; only once analysed)
#   fig_20  phase-2 architecture (drawn here, from the code and D-31)
# Colours: fixed categorical order (dataviz reference palette slots 1-4, validated for CVD on a
# light surface; slots 3-4 are below 3:1 contrast, so every series also has a legend / labels and
# the numbers are in tables 12-14).  One y-scale per panel.  Inputs: frozen files in
# research/experiments/.  A figure whose input does not exist yet is skipped.  Existing figures
# are not replaced without --replace (ask first); --out writes elsewhere.
# Usage (project root): .\.venv\Scripts\python research\results\scripts\generate_phase2_figures.py [--out <folder>] [--replace]
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_phase2_tables import DIRS, ROOT, latest, latest_containing, read_csv  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]        # categorical slots 1-4, fixed order
INK, INK2, GRID, SURFACE = "#1f1f1e", "#5f5e58", "#e4e3df", "#ffffff"
DPI = 300
BAND_ORDER = ["lt_0.45", "0.45-0.75", "0.75-1.25", "1.25-2", "2-5"]
BAND_LABELS = {"lt_0.45": "< 0.45"}
LABEL_OFFSETS = {"ssdlite320": (6, -10), "yolo26n_224": (-12, 7), "r4a_320": (6, -10), "yolo26n_320": (5, 6)}   # avoid overlapping point labels


def style(ax, ylabel: str = "", xlabel: str = "") -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)


def save(fig, path: Path, replace: bool) -> str:
    if path.exists() and not replace:
        plt.close(fig)
        return f"REFUSED {path.name}: exists (use --replace after asking, or --out)"
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return f"wrote {path.name}"


def fig_15(det_csv: Path, prof_csv: Path, extra_det: Path | None = None, extra_prof: Path | None = None):
    acc = {r["model"]: float(r["map50_95"]) for r in read_csv(det_csv) if r["label_set"] == "edge49"}
    prof = {r["model"]: r for r in read_csv(prof_csv)}
    if extra_det is not None:
        acc.update({r["model"]: float(r["map50_95"]) for r in read_csv(extra_det) if r["label_set"] == "edge49"})
    if extra_prof is not None:
        prof.update({r["model"]: r for r in read_csv(extra_prof)})
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for m, y in acc.items():
        if m not in prof:
            continue
        x, ours = float(prof[m]["gflops"]), (m.startswith("pico") or m.startswith("r4a"))
        label = "TinyReach (pico-A / r4a)" if ours else "stock / reference"
        ax.scatter(x, y, s=46, color=SERIES[0] if ours else SERIES[1], edgecolor=SURFACE, linewidth=1.5, zorder=3,
                   label=label)
        ax.annotate(m, (x, y), xytext=LABEL_OFFSETS.get(m, (5, 4)), textcoords="offset points", fontsize=7, color=INK)
    ax.set_xscale("log")
    style(ax, "mAP50-95, val2017, 49 classes", "GFLOPs per frame (log)")
    h, lab = ax.get_legend_handles_labels()
    uniq = dict(zip(lab, h))
    ax.legend(uniq.values(), uniq.keys(), fontsize=8, frameon=False, loc="upper left")
    ax.set_title("Detector accuracy vs compute (EXP-15 / EXP-19)", fontsize=10, color=INK, loc="left")
    return fig


def _band_mae(rows, s, m):
    return {r["group"]: float(r["mae_m"]) for r in rows if r["set"] == s and r["method"] == m and r["group_type"] == "band"}


def fig_16(eval_csv: Path, head_csv: Path | None):
    rows = read_csv(eval_csv)
    head = read_csv(head_csv) if head_csv else []
    methods = [("B0 area rule", rows, "B0_area"), ("B2 pinhole prior", rows, "B2_prior_best"),
               ("ours, geometry (M5) + guard", rows, "ours_plain_prior")]
    if head:
        methods.append(("ours, feature head + guard", head, "ours_feat_prior"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
    for ax, (s, title) in zip(axes, [("nyu_test_outline_49", "NYU-Edge v1 test, 49 classes"), ("owncheck", "OwnCheck v1 (own camera)")]):
        bands = [b for b in BAND_ORDER if any(b in _band_mae(src, s, m) for _, src, m in methods)]
        bands += sorted({b for _, src, m in methods for b in _band_mae(src, s, m)} - set(bands))
        w = 0.8 / len(methods)
        for i, (label, src, m) in enumerate(methods):
            mae = _band_mae(src, s, m)
            xs = [j + (i - (len(methods) - 1) / 2) * w for j in range(len(bands))]
            ax.bar(xs, [mae.get(b, 0) for b in bands], width=w - 0.02, color=SERIES[i], label=label, edgecolor=SURFACE,
                   linewidth=1)
        ax.set_xticks(range(len(bands)), [BAND_LABELS.get(b, b) for b in bands])
        style(ax, "MAE (m)", "true distance band (m)")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("Distance error per band", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def _nyu_to_edge49_map() -> dict[str, str]:
    for rel in ("data/nyu_edge/v1/nyu_to_edge49.csv", "data/nyu_edge/nyu_to_edge49.csv"):
        p = ROOT / rel
        if p.is_file():
            with open(p, newline="", encoding="utf-8") as f:
                lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
            return {r["nyu_name"]: r["edge_class"] for r in csv.DictReader(lines) if r.get("edge_class")}
    return {}


def fig_17(eval_csv: Path, head_csv: Path | None = None, min_n: int = 30):
    src = read_csv(head_csv) if head_csv is not None else read_csv(eval_csv)
    mapping = _nyu_to_edge49_map()
    want = [("B2_prior_best", "B2 pinhole prior"), ("ours_plain_prior", "M5 + guard")]
    if any(r["method"] == "ours_feat_prior" for r in src):
        want.append(("ours_feat_prior", "EXP-20 r4a + guard"))
    acc: dict[str, dict[str, list[float]]] = {}
    for r in src:
        if r["set"] == "nyu_test_outline_49" and r["group_type"] == "class" and r["method"] in dict(want):
            cname = mapping.get(r["group"], r["group"])
            if cname == "refridgerator":
                cname = "refrigerator"
            slot = acc.setdefault(cname, {}).setdefault(r["method"], [0.0, 0.0])
            n_i = float(r["n"])
            slot[0] += n_i
            slot[1] += n_i * float(r["mae_m"])
    req = [m for m, _ in want]
    items = sorted(((c, v) for c, v in acc.items() if all(m in v for m in req) and int(round(v[req[0]][0])) >= min_n),
                   key=lambda kv: kv[1][req[0]][0])
    fig, ax = plt.subplots(figsize=(6.8, 0.34 * len(items) + 1.4))
    ys = range(len(items))
    bar_h = 0.25 if len(want) == 3 else 0.36
    offsets = [-bar_h, 0.0, bar_h] if len(want) == 3 else [-bar_h * 0.5, bar_h * 0.5]
    for i, ((m, label), off) in enumerate(zip(want, offsets)):
        vals = [v[m][1] / max(1.0, v[m][0]) for _, v in items]
        ax.barh([y + off for y in ys], vals, height=bar_h * 0.92,
                color=SERIES[i], label=label, edgecolor=SURFACE, linewidth=0.8)
    ax.set_yticks(list(ys), [f"{c} (n={int(round(v[req[0]][0]))})" for c, v in items], fontsize=7)
    style(ax, "", "MAE (m)")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title(f"Per-class distance error, NYU test (canonical edge49 classes, n ≥ {min_n})", fontsize=10, color=INK, loc="left")
    return fig


def fig_18(chip_csv: Path, extra_chip_csvs: list[Path] = ()):
    rows = list(read_csv(chip_csv))
    for p in extra_chip_csvs:
        rows += read_csv(p)
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.2))
    panels = [("map50_95", "mAP50-95, val2017-49"),
              ("nyu_le2m", "NYU ≤ 2 m detection @0.25"),
              ("owncheck_frames", "OwnCheck frames @0.25")]
    for ax, (key, title) in zip(axes, panels):
        xs = range(len(rows))
        for i, (var, label) in enumerate((("onnx_fp32", "fp32"), ("tflite_int8", "int8 (board path)"))):
            vals = [float(r[f"{key}_{var}"]) for r in rows]
            ax.bar([x + (i - 0.5) * 0.38 for x in xs], vals, width=0.36, color=SERIES[i], label=label, edgecolor=SURFACE)
            for x, v in zip(xs, vals):
                ax.annotate(f"{v:.3f}", (x + (i - 0.5) * 0.38, v), xytext=(0, 2), textcoords="offset points",
                            ha="center", fontsize=6.5, color=INK2)
        ax.set_xticks(list(xs), [r["model"] for r in rows])
        style(ax)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    axes[0].set_ylim(0, 0.305)
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("int8 vs fp32 on Grove Vision AI V2 path (EXP-16 / EXP-19; Vela estimates, no board run)", fontsize=10,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def fig_19(pilot_json: Path):
    paired = json.loads(pilot_json.read_text(encoding="utf-8"))["summary"]["paired"]
    fig, ax = plt.subplots(figsize=(4, 3.6))
    for p in paired:
        ax.plot([0, 1], [p["mean_time_A_s"], p["mean_time_B_s"]], color=INK2, linewidth=1, marker="o", markersize=5)
        ax.annotate(p["participant"], (1, p["mean_time_B_s"]), xytext=(4, 0), textcoords="offset points", fontsize=7,
                    color=INK2, va="center")
    ax.set_xticks([0, 1], ["A: direction only", "B: + distance"])
    ax.set_xlim(-0.3, 1.3)
    style(ax, "mean time to touch (s)")
    ax.set_title("Pilot, paired per participant (EXP-18)", fontsize=10, color=INK, loc="left")
    return fig


def fig_20():
    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    fills = {"host": "#eef5fc", "sim": "#ecf9f3", "unbuilt": "#f3f2ef"}
    edges = {"host": SERIES[0], "sim": SERIES[2], "unbuilt": INK2}
    lstyles = {"host": "-", "sim": "--", "unbuilt": ":"}

    def box(x, y, w, h, title, sub="", status="host"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    facecolor=fills[status], edgecolor=edges[status],
                                    linestyle=lstyles[status], linewidth=1.6))
        ax.text(x + w / 2, y + h / 2 + (1.6 if sub else 0), title, ha="center", va="center", fontsize=8, color=INK)
        if sub:
            ax.text(x + w / 2, y + h / 2 - 2.2, sub, ha="center", va="center", fontsize=6.5, color=INK2)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, color=INK2, linewidth=1))

    ax.add_patch(FancyBboxPatch((14, 7), 58, 38, boxstyle="round,pad=0.4,rounding_size=2", facecolor="#faf9f7",
                                edgecolor=GRID, linewidth=1.1, linestyle=":"))
    ax.text(15.5, 42.5, "Target MCU Envelope: Grove Vision AI V2 (HX6538; no physical silicon run yet)",
            fontsize=7.8, color=INK2)
    box(0.5, 24, 12, 8, "Webcam (PC)", "640x480 host", "host")
    box(17, 24, 15, 8, "Detector, int8", "NPU (Vela/LiteRT)", "sim")
    box(36, 31, 14, 7, "Decode + NMS", "M55 (C unbuilt)", "unbuilt")
    box(36, 17, 14, 7, "Box pooling", "neck 120 KiB, M55", "unbuilt")
    box(54, 24, 15, 8, "Distance head", "NPU + prior guard", "sim")
    box(54, 10, 15, 8, "Guidance UART", "< 100 B (unbuilt)", "unbuilt")
    box(77, 24, 21, 8, "Audio clips (PC)", "16 kHz EN+HI WAV", "host")
    box(77, 36, 21, 8, "Voice request (PC)", "Whisper + spaCy", "host")
    arrow(12.5, 28, 17, 28)
    arrow(32, 29, 36, 34)
    arrow(32, 27, 36, 21)
    arrow(50, 34, 54, 29)
    arrow(50, 20, 54, 27)
    arrow(61.5, 24, 61.5, 18)
    arrow(69, 14, 77, 26)
    arrow(77, 40, 69.5, 36)
    ax.text(73.5, 40.5, "target", fontsize=6.5, color=INK2, ha="center")

    # Status legend along bottom
    for idx, (st, lbl) in enumerate((("host", "Implemented host PC"),
                                     ("sim", "Vela 5.2.0 / LiteRT int8 emulated"),
                                     ("unbuilt", "Unbuilt HX6538 MCU firmware"))):
        lx = 1.5 + idx * 32.5
        ax.add_patch(FancyBboxPatch((lx, 1.0), 3.6, 2.4, boxstyle="round,pad=0.1,rounding_size=0.4",
                                    facecolor=fills[st], edgecolor=edges[st], linestyle=lstyles[st], linewidth=1.4))
        ax.text(lx + 4.8, 2.2, lbl, va="center", ha="left", fontsize=7.2, color=INK)

    ax.set_title("TinyReach Phase-2 pipeline & implementation boundary (PC vs simulated NPU vs unbuilt MCU)",
                 fontsize=10, color=INK, loc="left")
    return fig


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase-2 paper figures 15-20 (WORK.md M10).")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--replace", action="store_true")
    args = ap.parse_args(argv)
    out = args.out or ROOT / "research" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    d = DIRS
    det, prof = latest(d["detectors"], "detectors_20*_merged.csv"), latest(d["detectors"], "profile_20*_merged.csv")
    r4a_det = latest_containing(d["run4"], "detectors_20*.csv", "r4a_320")
    r4a_prof = latest(d["run4"], "profile_20*.csv")
    ev = latest(d["distance"], "distance_eval_*.csv")
    r4a_h_json = latest_containing(d["head"], "distance_head_eval_*.json", '"nyu_test_r4a"', '"2026-12-07_174728_feathead"')
    head = r4a_h_json.with_suffix(".csv") if (r4a_h_json and r4a_h_json.with_suffix(".csv").exists()) else latest(d["head"], "distance_head_eval_*.csv")
    chip = latest(d["chip"], "chip_fit_*.csv")
    r4a_chip = latest(d["run4"], "chip_fit_*.csv")
    pilot = latest(d["pilot"], "pilot_analysis_*.json")
    jobs = [("fig_15_detector_size_accuracy.png", (det and prof) and (lambda: fig_15(det, prof, r4a_det, r4a_prof))),
            ("fig_16_distance_error_per_band.png", ev and (lambda: fig_16(ev, head))),
            ("fig_17_distance_error_per_class.png", (head or ev) and (lambda: fig_17(ev, head))),
            ("fig_18_int8_accuracy.png", chip and (lambda: fig_18(chip, [r4a_chip] if r4a_chip else []))),
            ("fig_19_pilot_paired.png", pilot and (lambda: fig_19(pilot))),
            ("fig_20_phase2_architecture.png", lambda: fig_20())]
    for name, make in jobs:
        print(save(make(), out / name, args.replace) if make else f"skipped {name}: input not produced yet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
