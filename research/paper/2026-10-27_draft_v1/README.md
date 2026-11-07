# Paper draft v1 (2026-10-27)

> **2026-11-07 (D-23):** some sources listed below (EXP-02 folder, `figures/fig_13`) were removed from the working tree; they are kept at tag `v1-offline-laptop`. The draft itself is unchanged.

First full draft of the paper, written in the IEEE conference format of the Stage-1 paper and following the faculty blueprint (Abstract, Introduction, Literature Survey, Methodology, Results and Discussion, Conclusion, References).

**Working title:** *An Offline, Multilingual Voice-Driven Object Finder with Real-Time Spoken Guidance for Visually Impaired Users* (to confirm with the mentor; `../../paper_notes/outline.md`).

## Files
| File | What |
|---|---|
| `main.tex` | the paper (IEEEtran, conference) |
| `references.bib` | 30 references, all cited; each entry is marked `[checked 2026-10-27]` (confirmed by a web search) or `[memory]` (check before submission) |
| `figures/fig01..08_*.png` | made by `research/results/scripts/generate_paper_figures_v1.py` from the frozen experiment files (300 dpi) |
| `figures/fig09_confusion_matrix_normalized.png` | copy of `experiments/2026-10-20_yolov8n_15class_finetune/curves/confusion_matrix_normalized.png` (Ultralytics output) |
| `figures/fig10_dataset_pipeline.png` | copy of `research/figures/fig_13_dataset_pipeline.png` (Stage 1) |

## How to compile
No LaTeX is installed on the project laptop. Upload this folder (zipped) to Overleaf, choose pdfLaTeX, and compile; `IEEEtran.cls` and `IEEEtran.bst` are built in. Packages used: cite, amsmath, graphicx, booktabs, multirow, array, algorithm, algpseudocode, xcolor, url, hyperref.

The draft has **not been compiled yet**: table widths and float placement need a look in the PDF.

Regenerate the figures (writes only into this folder's `figures/`):
`.\.venv\Scripts\python research\results\scripts\generate_paper_figures_v1.py` (or `--out <scratch>` for a check).

## Where the numbers come from
| Paper section | Source |
|---|---|
| IV-A Stage-1 pilot | EXP-02 `experiments/2026-09-16_asr_benchmark/` |
| IV-B Multilingual ASR, Table V, Figs. 3–4 | EXP-08 run 1 `experiments/2026-10-23_multilingual_offline_asr/run_2026-10-27/` |
| IV-C Fine-tuning, Fig. 2, Fig. 9 | EXP-03 `experiments/2026-10-20_yolov8n_15class_finetune/` |
| IV-D Desk trials, Fig. 5 | EXP-05 `experiments/2026-10-20_desk_detection_trials/` |
| IV-E Open vocabulary, Table IV, Table VI, Fig. 6 | EXP-06 and EXP-07 |
| IV-F End to end, Table VII, Fig. 8 | EXP-09 `experiments/2026-10-27_offline_end_to_end/` |
| IV-G CPU, Fig. 7 | EXP-10 `experiments/2026-10-23_edge_feasibility/` |
| III-C Dataset | `dataset/README.md` (corrected RefCOCO counts: 133,784 unique expressions) |

Every claim was checked against `paper_notes/claims_and_limitations.md`; nothing marked ⚠ or ❌ there is stated as a result (C4 is reported with its leakage caveat, C11 is not used).

## Changes from the faculty blueprint / Stage-1 paper
- **Title and framing:** "audio-visual grounding" was dropped (D-08): the system detects named objects; it does not resolve referring expressions.
- **RefCOCO counts corrected:** the Stage-1 paper reported 267,568 expressions; the two RefCOCO files are the same annotations under two split schemes, so the unique count is 133,784 (`dataset/README.md`). Absolute term counts (e.g. "left" 63,060) are also doubled and are not used.
- **Comparisons sit in Methodology** (candidate tables for ASR, detectors, libraries), **measured results in Results**, as the blueprint asks.

## Open items (red `[VERIFY: ...]` in the PDF)
1. Google Lookout: current "Find" mode, its category list, and which features run on-device.
2. Seeing AI / Lookout connectivity per feature (related-work table).
3. Acknowledgement: mentor and department names.
4. References marked `[memory]` in `references.bib`: check page numbers and full author lists (Vistaar's author list is abbreviated with "others").
5. Target venue and page limit (the draft is long for a 6-page conference paper; Sections III-I and IV-A are the easiest to shorten).
