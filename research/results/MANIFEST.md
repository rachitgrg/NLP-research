# Results manifest

Every paper-facing figure and table, with what produced it.

Reproduce from the project root: `.\.venv\Scripts\python research\results\scripts\generate_offline_tables.py` (tables 09–11) and `...\generate_architecture_figure.py` (fig_14). Both write only their own files and read the frozen copies in `experiments/`; add `--out <scratch folder>` for check runs.

**Removed in the M0 cleanup (2026-11-07, D-23):** the Stage-1 figures fig_01–13, tables 01–08 and their scripts `generate_figures.py` / `generate_tables.py` (Stage-1 cloud ASR benchmark, RefCOCO and COCO EDA). Their manifest rows, inputs and caveats (including the RefCOCO ×2 counts) are in this file at tag `v1-offline-laptop`: `git show v1-offline-laptop:research/results/MANIFEST.md`.

## Figures (`research/figures/`)

| File | Content | Input | Notes |
|---|---|---|---|
| fig_14_system_architecture.png | architecture of the offline multilingual system (2026-10-27): speech, parser, detector choice, closed-set / open-vocabulary detection, filter, guidance, spoken reply; offline boundary; Sarvam as baseline only | drawn in `generate_architecture_figure.py` (2026-10-27), from the code and D-02, D-06, D-07, D-13–D-17, D-20 | phase-1 architecture; phase 2 gets a new figure (M10) |

## Tables (`results/tables/`)

| File | Content | Input | Notes |
|---|---|---|---|
| table_09_offline_asr_exp08.md | EXP-08: object accuracy EN/HI per Whisper size ± language hint vs Sarvam, Hindi language ID, latency, paired McNemar vs Sarvam | per-clip CSVs in `experiments/2026-10-23_multilingual_offline_asr/run_2026-10-27/`; `generate_offline_tables.py` (2026-10-27) | matches C20, C21, C23 |
| table_10_offline_sessions_exp09.md | EXP-09 final configuration: 10 offline sessions, recognition / first sighting / arrival times | `experiments/2026-10-27_offline_end_to_end/session_latency_2026-10-27*.csv`; `generate_offline_tables.py` | run-1 recognition times include the model load (marked †); informal unnamed rows excluded |
| table_11_edge_feasibility_exp10.md | EXP-10: Whisper small/medium/large-v3 and both detectors, GPU vs CPU | `experiments/2026-10-23_edge_feasibility/`; EXP-08 GPU run; `generate_offline_tables.py` | detectors: speed only, one image |

## Paper draft v1 figures (`paper/2026-10-27_draft_v1/figures/`, 2026-10-27)

Produced by `results/scripts/generate_paper_figures_v1.py` (root `.venv`, Python 3.13.1, matplotlib, 300 dpi). Writes only into the draft folder.

| File | Content | Input |
|---|---|---|
| fig01_system_architecture.png | full offline system (replaces Stage-1 fig_01 for the paper) | drawn in the script |
| fig02_finetune_curves.png | EXP-03 losses and P/R/mAP per epoch | `experiments/2026-10-20_yolov8n_15class_finetune/results.csv` |
| fig03_asr_object_accuracy.png | EXP-08 object accuracy EN/HI per model (+hint) and Sarvam | `experiments/2026-10-23_multilingual_offline_asr/run_2026-10-27/*_summary.csv` |
| fig04_asr_accuracy_latency.png | EXP-08 accuracy vs median latency, auto vs hint | same |
| fig05_desk_trials.png | EXP-05 found % OLD vs NEW per scene | hard-coded from the EXP-05 README table |
| fig06_openvocab_comparison.png | EXP-06 Part B found % per model and scene | hard-coded from the EXP-06 README table |
| fig07_gpu_cpu_latency.png | EXP-10 detector and Whisper latency, GPU vs CPU | hard-coded from `detectors_cpu_vs_gpu_2026-10-23.csv` and the EXP-10 README |
| fig08_offline_sessions.png | EXP-09 first sighting and arrival per session (final configuration) | `experiments/2026-10-27_offline_end_to_end/session_latency_2026-10-27*.csv` |
| fig09_confusion_matrix_normalized.png | copy of the EXP-03 Ultralytics output | `experiments/2026-10-20_yolov8n_15class_finetune/curves/` |
| fig10_dataset_pipeline.png | copy of the Stage-1 fig_13 (original removed in D-23; at tag `v1-offline-laptop`) | `figures/fig_13_dataset_pipeline.png` at the tag |

## Other results (not produced by these scripts)

| Result | Where | Produced by |
|---|---|---|
| Detector training metrics and curves | `experiments/2026-10-20_yolov8n_15class_finetune/` | Ultralytics via `train.py` |
| Desk detection trials | `experiments/2026-10-20_desk_detection_trials/` | `module2_vision/tools/detection_trials.py` (removed in D-23; at tag `v1-offline-laptop`) |

## Claims without a saved artifact
- "On COCO photos, bottle recall with a person present: stock 47 % vs fine-tuned 40 % at 0.40" (old `PROJECT_AUDIT.md` §7c, roadmap R2). No script or output for this analysis is in the repository. **Don't cite it.** EXP-11 is the clean replacement.
- "Fine-tuned inference 8.8 ms/frame on GPU" (old `PROJECT_AUDIT.md` §7). Measured in an ad-hoc command; no log saved. Don't cite; EXP-10/EXP-11 hold measured timings.

## Phase 2 scripts (written 2026-11-14; outputs not yet committed)

`results/scripts/generate_phase2_tables.py` (tables 12–16) and `generate_phase2_figures.py` (fig_15–20) read the frozen files in `experiments/` (latest matching file), skip anything whose experiment has not run, and never replace an existing output without `--replace` (ask first); `--out <scratch>` for checks. `check_numbers.py <doc.md>` lists every number in a document that no result file contains (WORK.md M10 step 6).

| Planned file | Content | Input |
|---|---|---|
| table_12_detectors_exp15.md | detector comparison | `2026-11-10_detector_comparison/detectors_*_merged.csv`, `profile_*_merged.csv`, `detection_distance_conf0.25_*.json` |
| table_13_distance_exp14.md | distance overall / band / class / leave-one-class-out (+ EXP-20) | `2026-11-10_distance_model/distance_eval_*`, `loco_*`; `2026-11-14_distance_head/distance_head_eval_*.json` |
| table_14_chip_fit_exp16.md | Grove V2 chip fit | `2026-11-12_chip_fit/chip_fit_*.csv`, `distance_int8_*.json` |
| table_15_sessions_exp17.md / table_16_pilot_exp18.md | M9 | `sessions_analysis_*.json` / `pilot_analysis_*.json` |
| fig_15 … fig_20 | size–accuracy, distance per band, per class, int8, pilot pairs, phase-2 architecture | same inputs; colours: dataviz reference slots 1–4 (CVD-validated) |
