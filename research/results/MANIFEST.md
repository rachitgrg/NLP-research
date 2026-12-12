# Results manifest

Every paper-facing figure and table, with what produced it.

Reproduce from the project root: `.\.venv\Scripts\python research\results\scripts\generate_offline_tables.py` (tables 09, 11, and archived `table_10`), `research\results\scripts\generate_phase2_tables.py`, `research\results\scripts\generate_phase2_figures.py`, and archived `research\archive\results\scripts\generate_architecture_figure.py` (`fig_14`). All active table/figure scripts read frozen files under `research/experiments/` (or `research/archive/experiments/` for `EXP-09`); add `--out <scratch folder>` for check runs.

**Archived Phase-1 & deferred material (`research/archive/`, 2026-12-10):** `fig_14_system_architecture.png`, `table_10_offline_sessions_exp09.md`, `paper/2026-10-27_draft_v1/`, and `results/scripts/{generate_architecture_figure,generate_paper_figures_v1}.py` now live under `research/archive/`. See `research/INDEX.md` for paper-to-artifact mappings.

**Removed in the M0 cleanup (2026-11-07, D-23):** the Stage-1 figures fig_01–13, tables 01–08 and their scripts `generate_figures.py` / `generate_tables.py` (Stage-1 cloud ASR benchmark, RefCOCO and COCO EDA). Their manifest rows, inputs and caveats (including the RefCOCO ×2 counts) are in this file at tag `v1-offline-laptop`: `git show v1-offline-laptop:research/results/MANIFEST.md`.

## Archived Figures (`research/archive/figures/`)

| File | Content | Input | Notes |
|---|---|---|---|
| `archive/figures/fig_14_system_architecture.png` | architecture of the offline multilingual system (2026-10-27): speech, parser, detector choice, closed-set / open-vocabulary detection, filter, guidance, spoken reply; offline boundary; Sarvam as baseline only | drawn in `archive/results/scripts/generate_architecture_figure.py` (2026-10-27), from the code and D-02, D-06, D-07, D-13–D-17, D-20 | phase-1 architecture; phase 2 uses `figures/fig_20_phase2_architecture.png` |

## Tables (`results/tables/` & `archive/results/tables/`)

| File | Content | Input | Notes |
|---|---|---|---|
| `table_09_offline_asr_exp08.md` | EXP-08: object accuracy EN/HI per Whisper size ± language hint vs Sarvam, Hindi language ID, latency, paired McNemar vs Sarvam | per-clip CSVs in `experiments/2026-10-23_multilingual_offline_asr/run_2026-10-27/`; `generate_offline_tables.py` (2026-10-27) | matches C20, C21, C23 |
| `archive/results/tables/table_10_offline_sessions_exp09.md` | EXP-09 final configuration: 10 offline sessions, recognition / first sighting / arrival times | `archive/experiments/2026-10-27_offline_end_to_end/session_latency_2026-10-27*.csv`; `generate_offline_tables.py` | archived Phase-1 table; run-1 recognition times include model load (†) |
| `table_11_edge_feasibility_exp10.md` | EXP-10: Whisper small/medium/large-v3 and both detectors, GPU vs CPU | `experiments/2026-10-23_edge_feasibility/`; EXP-08 GPU run; `generate_offline_tables.py` | detectors: speed only, one image |

## Paper draft v1 figures (`archive/paper/2026-10-27_draft_v1/figures/`, 2026-10-27)

Produced by `archive/results/scripts/generate_paper_figures_v1.py` (root `.venv`, Python 3.13.1, matplotlib, 300 dpi).

| File | Content | Input |
|---|---|---|
| fig01_system_architecture.png | full offline system (replaces Stage-1 fig_01 for the paper) | drawn in the script |
| fig02_finetune_curves.png | EXP-03 losses and P/R/mAP per epoch | `archive/experiments/2026-10-20_yolov8n_15class_finetune/results.csv` |
| fig03_asr_object_accuracy.png | EXP-08 object accuracy EN/HI per model (+hint) and Sarvam | `experiments/2026-10-23_multilingual_offline_asr/run_2026-10-27/*_summary.csv` |
| fig04_asr_accuracy_latency.png | EXP-08 accuracy vs median latency, auto vs hint | same |
| fig05_desk_trials.png | EXP-05 found % OLD vs NEW per scene | hard-coded from the EXP-05 README table |
| fig06_openvocab_comparison.png | EXP-06 Part B found % per model and scene | hard-coded from the EXP-06 README table |
| fig07_gpu_cpu_latency.png | EXP-10 detector and Whisper latency, GPU vs CPU | hard-coded from `detectors_cpu_vs_gpu_2026-10-23.csv` and the EXP-10 README |
| fig08_offline_sessions.png | EXP-09 first sighting and arrival per session (final configuration) | `archive/experiments/2026-10-27_offline_end_to_end/session_latency_2026-10-27*.csv` |
| fig09_confusion_matrix_normalized.png | copy of the EXP-03 Ultralytics output | `archive/experiments/2026-10-20_yolov8n_15class_finetune/curves/` |
| fig10_dataset_pipeline.png | copy of the Stage-1 fig_13 (original removed in D-23; at tag `v1-offline-laptop`) | `figures/fig_13_dataset_pipeline.png` at the tag |

## Other results (not produced by these scripts)

| Result | Where | Produced by |
|---|---|---|
| Detector training metrics and curves | `archive/experiments/2026-10-20_yolov8n_15class_finetune/` | Ultralytics via `train.py` |
| Desk detection trials | `archive/experiments/2026-10-20_desk_detection_trials/` | `module2_vision/tools/detection_trials.py` (removed in D-23; at tag `v1-offline-laptop`) |

## Claims without a saved artifact
- "On COCO photos, bottle recall with a person present: stock 47 % vs fine-tuned 40 % at 0.40" (old `PROJECT_AUDIT.md` §7c, roadmap R2). No script or output for this analysis is in the repository. **Don't cite it.** EXP-11 is the clean replacement.
- "Fine-tuned inference 8.8 ms/frame on GPU" (old `PROJECT_AUDIT.md` §7). Measured in an ad-hoc command; no log saved. Don't cite; EXP-10/EXP-11 hold measured timings.

## Phase 2 scripts and outputs (regenerated 2026-12-07)

`results/scripts/generate_phase2_tables.py` (tables 12–14 written; 15–16 skipped until EXP-17/18) and `generate_phase2_figures.py` (`fig_15–18, fig_20` written; `fig_19` skipped until EXP-18) read the result files in `experiments/` and use `--replace` to overwrite, `--out <scratch>` for check runs. `check_numbers.py <doc.md>` verifies numbers against all result files (`table_12`: 87/87, `table_13`: 382/382, `table_14`: 42/42).

| Generated file | Content | Primary Inputs |
|---|---|---|
| `tables/table_12_detectors_exp15.md` | 10-model PyTorch comparison incl. `r4a_320` | `2026-11-10_detector_comparison/*`, `2026-11-14_run4_pretrained/{detectors,profile,detection_distance}*` |
| `tables/table_13_distance_exp14.md` | Distance overall / band / class / LOCO + EXP-20 (`pico_r3`, `r4a`, matched boxes, OwnCheck) | `2026-11-10_distance_model/*`, `2026-11-14_distance_head/distance_head_eval_*.json` |
| `tables/table_14_chip_fit_exp16.md` | Grove V2 Vela 5.2.0 & int8 parity (`pico_r3`, `yolo26n`, `r4a`, M5 MLP, `pico_r3` & `r4a` feature heads) | `2026-11-12_chip_fit/chip_fit_*.csv`, `2026-11-14_run4_pretrained/chip_fit_*.csv`, `distance_int8_*.json` |
| `figures/fig_15_detector_size_accuracy.png` | Params/CPU ms vs mAP50-95 & NYU ≤ 2 m (incl. `r4a_320`) | EXP-15 + EXP-19 CSV/JSONs |
| `figures/fig_16_distance_error_per_band.png` | Distance MAE per band + NYU/OwnCheck geometry vs `r4a` feature head | EXP-14 + EXP-20 CSVs |
| `figures/fig_17_distance_error_per_class.png` | Per-class NYU MAE (canonical `edge49` classes: `B2`, `M5+g`, `EXP-20 r4a+g`) | EXP-14 + EXP-20 CSVs |
| `figures/fig_18_int8_accuracy.png` | Grove V2 fp32 vs int8 + `OwnCheck` frame regression comparison (`pico_r3`, `yolo26n`, `r4a`) | EXP-16 + EXP-19 CSVs |
| `figures/fig_20_phase2_architecture.png` | Phase 2 dual-profile TinyReach architecture diagram (PC vs simulated NPU vs unbuilt MCU) | drawn in script |
| `table_15_sessions_exp17.md` | EXP-17 12-session desktop integration summary | `2026-11-14_end_to_end_edge/sessions_analysis_2026-12-07_190500.json` |
| `PROVENANCE_2026-12-07.{md,json}` | Canonical artifact -> SHA-256 digest map + superseded runs (`F1`) | Generated by `results/scripts/generate_provenance_manifest.py` (unchanged pre-cleanup copy in `archive/results/`) |
| `table_16_pilot_exp18.md` / `fig_19_pilot_paired.png` | Pending (`EXP-18` Future Work, IRB needed) | `archive/experiments/2026-11-14_blindfolded_pilot/` (`pilot_analysis_*.json`) |
