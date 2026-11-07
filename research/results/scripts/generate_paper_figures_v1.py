# research/results/scripts/generate_paper_figures_v1.py
# ─────────────────────────────────────────────────────────────
# Figures for the first paper draft (2026-10-27).
#
# Reads the frozen experiment files in research/experiments/ and
# writes PNGs (300 dpi) to research/paper/2026-10-27_draft_v1/figures/
# (or --out). Never writes into research/figures/.
#
# Inputs:
#   EXP-03  experiments/2026-10-20_yolov8n_15class_finetune/results.csv
#   EXP-05  desk-trial table (hard-coded from its README / frozen CSV)
#   EXP-06  open-vocabulary Part B table (hard-coded from its README)
#   EXP-08  experiments/2026-10-23_multilingual_offline_asr/run_2026-10-27/*_summary.csv
#   EXP-10  experiments/2026-10-23_edge_feasibility/ (CSV + README table)
#   EXP-09  experiments/2026-10-27_offline_end_to_end/session_latency_*.csv
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

RESEARCH = Path(__file__).resolve().parents[2]
EXP = RESEARCH / "experiments"
DEFAULT_OUT = RESEARCH / "paper" / "2026-10-27_draft_v1" / "figures"

# Reference categorical palette (light mode), slots 1-3, plus neutral ink.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, GRAY = "#0b0b0b", "#52514e", "#e4e3df", "#9b9a95"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ── Fig 1: system architecture ───────────────────────────────
def fig_architecture(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.axis("off")

    def box(x, y, w, h, text, fill="#eef4fc", edge=BLUE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    facecolor=fill, edgecolor=edge, linewidth=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.6, color=INK)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7,
                                     color=INK2, linewidth=0.7))

    speech = ("#eef4fc", BLUE)
    vision = ("#fdf0ea", ORANGE)
    guide = ("#e9f7f1", AQUA)

    ax.text(1, 45.5, "Module 1: speech understanding (on-device)", fontsize=7, color=BLUE, weight="bold")
    box(1, 34, 13, 8, "Microphone\n5 s, 16 kHz", *speech)
    box(18, 34, 23, 8, "Whisper large-v3\nfaster-whisper, translate\nlanguage hint", *speech)
    box(45, 34, 17, 8, "spaCy rule parser\nintent / object /\nattributes", *speech)
    box(66, 34, 19, 8, "Target normaliser\naliases, prompt map", *speech)
    arrow(14.8, 38, 17.4, 38)
    arrow(41.8, 38, 44.4, 38)
    arrow(62.8, 38, 65.4, 38)

    ax.text(1, 26.5, "Module 2: vision and guidance", fontsize=7, color=ORANGE, weight="bold")
    box(1, 11, 13, 9, "Camera\n640x480\n30 FPS", *vision)
    box(18, 16.5, 21, 7.5, "YOLOv8n fine-tuned\n15 indoor classes", *vision)
    box(18, 5.5, 21, 7.5, "YOLOE-26s text prompt\nopen vocabulary", *vision)
    box(43, 10.5, 19, 10, "Target filter\nconf >= 0.25\n2-of-5 frames\n0.5 s hold", *vision)
    box(65.5, 10.5, 16, 10, "Spatial locator\n5 zones\nbox-area arrival\n(5 frames)", *guide)
    box(85, 10.5, 14, 10, "Spoken reply\nHindi / English\nWindows SAPI", *guide)
    arrow(14.8, 17.5, 17.4, 20)
    arrow(14.8, 13.5, 17.4, 9)
    arrow(39.8, 20, 42.4, 17)
    arrow(39.8, 9, 42.4, 13.5)
    arrow(62.8, 15.5, 64.9, 15.5)
    arrow(82.3, 15.5, 84.4, 15.5)
    # target from speech to the detector choice
    ax.plot([75.5, 75.5, 35], [33.6, 29.5, 29.5], color=INK2, linewidth=0.7)
    arrow(35, 29.5, 35, 24.7)
    ax.text(55, 30.4, "target word: closed-set class, or text prompt for any other object",
            ha="center", fontsize=6, color=INK2, style="italic")
    ax.text(50, 1.0, "All models stored locally; OFFLINE_MODE blocks network access; pre-flight check before a session.",
            ha="center", fontsize=6.2, color=INK2)
    fig.savefig(out / "fig01_system_architecture.png")
    plt.close(fig)


# ── Fig 2: fine-tuning curves (EXP-03) ───────────────────────
def fig_training(out: Path) -> None:
    rows = _read_csv(EXP / "2026-10-20_yolov8n_15class_finetune" / "results.csv")
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    ep = [int(r["epoch"]) for r in rows]
    f = lambda k: [float(r[k]) for r in rows]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.4))
    a1.plot(ep, f("train/box_loss"), color=BLUE, lw=1.5, label="train box")
    a1.plot(ep, f("val/box_loss"), color=BLUE, lw=1.5, ls="--", label="val box")
    a1.plot(ep, f("train/cls_loss"), color=ORANGE, lw=1.5, label="train cls")
    a1.plot(ep, f("val/cls_loss"), color=ORANGE, lw=1.5, ls="--", label="val cls")
    a1.set_xlabel("Epoch")
    a1.set_ylabel("Loss")
    a1.legend(fontsize=6.5, ncol=2)
    _grid(a1)

    a2.plot(ep, f("metrics/precision(B)"), color=BLUE, lw=1.5, label="Precision")
    a2.plot(ep, f("metrics/recall(B)"), color=ORANGE, lw=1.5, label="Recall")
    a2.plot(ep, f("metrics/mAP50(B)"), color=AQUA, lw=1.5, label="mAP@0.5")
    a2.plot(ep, f("metrics/mAP50-95(B)"), color=INK2, lw=1.5, ls="--", label="mAP@0.5:0.95")
    a2.set_xlabel("Epoch")
    a2.set_ylabel("Validation metric")
    a2.set_ylim(0, 0.7)
    a2.legend(fontsize=6.5, ncol=2, loc="lower right")
    _grid(a2)
    fig.tight_layout()
    fig.savefig(out / "fig02_finetune_curves.png")
    plt.close(fig)


# ── EXP-08 summaries ─────────────────────────────────────────
def _exp08() -> dict[str, dict[str, dict]]:
    res: dict[str, dict[str, dict]] = {}
    for p in sorted((EXP / "2026-10-23_multilingual_offline_asr" / "run_2026-10-27").glob("*_summary.csv")):
        for r in _read_csv(p):
            res.setdefault(r["backend"], {})[r["language"]] = r
    return res


def fig_asr_accuracy(out: Path) -> None:
    res = _exp08()
    order = ["tiny", "base", "small", "medium", "large-v3"]
    names = [f"whisper:{m}+hint" for m in order] + ["sarvam"]
    labels = order + ["Sarvam\n(cloud)"]
    en = [float(res[n]["en"]["object_accuracy"]) * 100 for n in names]
    hi = [float(res[n]["hi"]["object_accuracy"]) * 100 for n in names]

    fig, ax = plt.subplots(figsize=(3.45, 2.4))
    x = range(len(names))
    w = 0.38
    b1 = ax.bar([i - w / 2 - 0.01 for i in x], en, w, color=BLUE, label="English")
    b2 = ax.bar([i + w / 2 + 0.01 for i in x], hi, w, color=ORANGE, hatch="////", edgecolor="white",
                linewidth=0, label="Hindi")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.0f}",
                    ha="center", fontsize=5.6, color=INK2)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylabel("Object accuracy (%)")
    ax.set_ylim(0, 108)
    ax.legend(fontsize=6.5, loc="upper left", ncol=2)
    _grid(ax)
    fig.savefig(out / "fig03_asr_object_accuracy.png")
    plt.close(fig)


def fig_asr_tradeoff(out: Path) -> None:
    res = _exp08()
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    for m in ["tiny", "base", "small", "medium", "large-v3"]:
        auto = res[f"whisper:{m}"]["all"]
        hint = res[f"whisper:{m}+hint"]["all"]
        xa, ya = float(auto["median_latency_s"]), float(auto["object_accuracy"]) * 100
        xh, yh = float(hint["median_latency_s"]), float(hint["object_accuracy"]) * 100
        ax.plot([xa, xh], [ya, yh], color=GRID, lw=1.2, zorder=1)
        ax.scatter([xa], [ya], s=26, facecolor="white", edgecolor=BLUE, lw=1.2, zorder=2)
        ax.scatter([xh], [yh], s=26, color=BLUE, edgecolor="white", lw=0.8, zorder=3)
        ax.text(max(xa, xh) + 0.03, (ya + yh) / 2 - 1.2, m, fontsize=6.5, color=INK)
    s = res["sarvam"]["all"]
    ax.scatter([float(s["median_latency_s"])], [float(s["object_accuracy"]) * 100], s=34, marker="D",
               color=ORANGE, edgecolor="white", lw=0.8, zorder=3)
    ax.text(float(s["median_latency_s"]) + 0.03, float(s["object_accuracy"]) * 100 + 0.8,
            "Sarvam (cloud)", fontsize=6.5, color=INK)
    ax.scatter([], [], s=26, facecolor="white", edgecolor=BLUE, label="auto language")
    ax.scatter([], [], s=26, color=BLUE, label="language given")
    ax.set_xlabel("Median latency per request on RTX 3050 (s)")
    ax.set_ylabel("Object accuracy, EN+HI (%)")
    ax.set_xlim(0, 1.15)
    ax.set_ylim(50, 100)
    ax.legend(fontsize=6.5, loc="lower right")
    _grid(ax, "both")
    fig.savefig(out / "fig04_asr_accuracy_latency.png")
    plt.close(fig)


# ── Fig 5: desk trials (EXP-05, README table) ────────────────
def fig_desk_trials(out: Path) -> None:
    scenes = ["Alone, plain bg", "Person behind", "Far (~2 m)", "Dim light", "Moving, no face",
              "Moving, face behind", "Held at face"]
    old = [100.0, 95.1, 81.6, 84.5, 99.3, 69.8, 0.7]
    new = [99.8, 99.8, 99.8, 95.1, 99.8, 86.5, 48.2]
    fig, ax = plt.subplots(figsize=(3.45, 2.6))
    y = list(range(len(scenes)))[::-1]
    h = 0.38
    ax.barh([v + h / 2 + 0.01 for v in y], old, h, color=GRAY, label="Per-frame, conf >= 0.40")
    ax.barh([v - h / 2 - 0.01 for v in y], new, h, color=BLUE, label="conf >= 0.25 + 2-of-5 smoothing")
    ax.set_yticks(y)
    ax.set_yticklabels(scenes, fontsize=6.5)
    ax.set_xlabel("Frames with the bottle found (%)")
    ax.set_xlim(0, 105)
    ax.legend(fontsize=6, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=1)
    _grid(ax, "x")
    fig.savefig(out / "fig05_desk_trials.png")
    plt.close(fig)


# ── Fig 6: open-vocabulary comparison (EXP-06 Part B) ────────
def fig_openvocab(out: Path) -> None:
    scenes = ["Watch\non wrist", "Slippers\non floor", "Watch on\ndesk*", "Keys on\ndesk"]
    # "found" % (0.25 + smoothing); *watch on desk shown as raw rate at 0.10
    pf = [76.4, 99.7, 0.7, 0.0]
    txt = [99.7, 99.7, 73.4, 0.0]
    yw = [18.3, 99.7, 0.0, 0.0]
    fig, ax = plt.subplots(figsize=(3.45, 2.4))
    x = range(len(scenes))
    w = 0.26
    ax.bar([i - w - 0.02 for i in x], pf, w, color=GRAY, label="YOLOE-26s prompt-free")
    ax.bar(list(x), txt, w, color=BLUE, label="YOLOE-26s text prompt")
    ax.bar([i + w + 0.02 for i in x], yw, w, color=ORANGE, hatch="////", edgecolor="white", linewidth=0,
           label="YOLO-World v2-s")
    for i, vals in enumerate(zip(pf, txt, yw)):
        for j, v in enumerate(vals):
            if v == 0:
                ax.text(i + (j - 1) * (w + 0.02), 1.5, "0", ha="center", fontsize=5.6, color=INK2)
    ax.set_xticks(list(x))
    ax.set_xticklabels(scenes, fontsize=6.5)
    ax.set_ylabel("Frames with target found (%)")
    ax.set_ylim(0, 115)
    ax.legend(fontsize=6, loc="upper right", ncol=1)
    _grid(ax)
    fig.savefig(out / "fig06_openvocab_comparison.png")
    plt.close(fig)


# ── Fig 7: GPU vs CPU latency (EXP-06/EXP-10) ────────────────
def fig_edge(out: Path) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.3))
    det = ["YOLOv8n 15-class", "YOLOE-26s text"]
    gpu = [8.5, 18.5]      # medians of the two GPU runs (8.07/8.89, 16.92/20.08)
    cpu = [22.6, 73.6]
    cpu320 = [10.4, 29.2]
    x = range(2)
    w = 0.26
    a1.bar([i - w - 0.02 for i in x], gpu, w, color=BLUE, label="GPU 640 px")
    a1.bar(list(x), cpu, w, color=ORANGE, label="CPU 640 px")
    a1.bar([i + w + 0.02 for i in x], cpu320, w, color=AQUA, hatch="////", edgecolor="white", linewidth=0,
           label="CPU 320 px")
    a1.set_xticks(list(x))
    a1.set_xticklabels(det)
    a1.set_ylabel("Model-only latency (ms/frame)")
    a1.legend(fontsize=6.5)
    _grid(a1)

    asr = ["small", "medium", "large-v3"]
    g = [0.17, 0.35, 0.55]
    c = [1.17, 3.59, 7.48]
    x = range(3)
    w = 0.38
    a2.bar([i - w / 2 - 0.01 for i in x], g, w, color=BLUE, label="GPU (RTX 3050)")
    a2.bar([i + w / 2 + 0.01 for i in x], c, w, color=ORANGE, label="CPU (Ryzen 5 7640HS)")
    a2.axhline(2.0, color=INK2, lw=0.8, ls=":")
    a2.text(2.45, 2.15, "2 s budget", fontsize=6.3, color=INK2, ha="right")
    a2.set_xticks(list(x))
    a2.set_xticklabels(asr)
    a2.set_xlabel("Whisper model (language given)")
    a2.set_ylabel("Median latency per request (s)")
    a2.legend(fontsize=6.5, loc="upper left")
    _grid(a2)
    fig.tight_layout()
    fig.savefig(out / "fig07_gpu_cpu_latency.png")
    plt.close(fig)


# ── Fig 8: offline end-to-end sessions (EXP-09) ──────────────
def fig_sessions(out: Path) -> None:
    d = EXP / "2026-10-27_offline_end_to_end"
    run1 = [r for r in _read_csv(d / "session_latency_2026-10-27.csv") if r["detection_mode"] == "closed-set"]
    rerun = _read_csv(d / "session_latency_2026-10-27_022725.csv")
    rows = run1 + rerun
    order = ["E1", "E2", "E3", "E4", "E5", "H1", "H2", "H3", "H4", "H5"]
    by_id = {r["scenario"][:2]: r for r in rows}
    rows = [by_id[k] for k in order]
    labels = [f"{k} {by_id[k]['target'].replace('cell phone', 'phone')}" for k in order]
    first = [float(r["first_sighting_s"]) for r in rows]
    arrive = [float(r["arrival_s"]) for r in rows]
    colors = [BLUE if r["detection_mode"] == "closed-set" else ORANGE for r in rows]

    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    x = range(len(rows))
    for i in x:
        ax.bar(i, arrive[i], 0.62, color=colors[i],
               hatch=None if colors[i] == BLUE else "////", edgecolor="white", linewidth=0)
        ax.scatter(i, first[i], marker="_", s=60, color=INK, zorder=3)
    handles = [Patch(facecolor=BLUE, label="closed-set target"),
               Patch(facecolor=ORANGE, hatch="////", edgecolor="white", label="open-vocabulary target"),
               Line2D([], [], marker="_", markersize=8, ls="none", color=INK, label="first sighting")]
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=6.2)
    ax.set_ylabel("Time from camera start (s)")
    ax.legend(handles=handles, fontsize=6, loc="upper left")
    _grid(ax)
    fig.savefig(out / "fig08_offline_sessions.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for fn in (fig_architecture, fig_training, fig_asr_accuracy, fig_asr_tradeoff, fig_desk_trials,
               fig_openvocab, fig_edge, fig_sessions):
        fn(args.out)
        print("wrote", fn.__name__)


if __name__ == "__main__":
    main()
