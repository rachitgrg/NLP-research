# Reproducibility and Data Provenance

This document gives the environment and the steps to reproduce the phase-1 experiments and the detector training (sections 1–4) and phase 2, TinyReach (section 5).

> Updated 2026-11-07 for the M0 cleanup (D-23). The Stage-1 cloud ASR benchmark (EXP-02: `evaluate_models.py`, `plot_results.py`, `semantic_eval.py`, the 10 sample WAVs), the dataset notebooks 01–03, RefCOCO and the Stage-1 figure/table scripts were removed from the working tree. Their reproduction steps are in this file at tag `v1-offline-laptop` (`git show v1-offline-laptop:research/REPRODUCIBILITY.md`); the earlier 2026-09-16 version is at tag `pre-restructure-2026-10-21`.
> Experiment scripts write new dated files and never touch earlier results. Training still overwrites its run folder. The versions of record are the frozen copies in `research/experiments/`; record new runs as new dated experiments.

## 1. Environment
- **Operating System:** Windows
- **Python Version:** 3.13.1
- **Environment:** root `.venv`, set up from `requirements.txt` (see the root `README.md`). Phase-1 training ran under the global Python 3.13 (see `requirements.txt`, "Training").
- **Models:**
  - OpenAI Whisper (local, `faster-whisper`; sizes in EXP-08/EXP-10), Hugging Face cache outside the repo
  - spaCy `en_core_web_sm` (local NLP parsing)
  - Ultralytics YOLOv8n / YOLO26n (`module2_vision/weights/`) and the fine-tuned `module2_vision/training/runs/train/weights/best.pt`
  - YOLOE-26s text prompt + MobileCLIP2-B text encoder (`module2_vision/weights/`)

## 2. Offline multilingual speech recognition (EXP-08, EXP-10)

From `module1_audio/`:
```powershell
..\.venv\Scripts\python evaluation\record_multilingual.py --language hi --speaker S01   # record clips
..\.venv\Scripts\python evaluation\multilingual_benchmark.py --backends whisper:large-v3 whisper:large-v3+hint
..\.venv\Scripts\python -m pytest tests -q
```
Writes dated `evaluation/runs/multilingual_<date_time>.*`. The EXP-08 Sarvam rows came from the cloud backend that was removed in D-23; they can only be re-run from tag `v1-offline-laptop`.

Paper tables 09, 11 (and archived `table_10` in `archive/results/tables/`): from the project root run `.\.venv\Scripts\python research\results\scripts\generate_offline_tables.py` (archived `fig_14` script lives in `research/archive/results/scripts/generate_architecture_figure.py`; add `--out <folder>` for check runs).

## 3. Clean detector baseline (EXP-11)

From `module2_vision/training/`: `..\..\.venv\Scripts\python evaluate_baseline.py` (needs `data/raw/coco2017/val2017` + `annotations/instances_val2017.json`; writes dated `training/eval/baseline_val2017_<date_time>.*`).

## 4. Reproducing the Detector Training (EXP-03)

From `module2_vision/training/` (needs `pandas`, `scikit-learn`, `tqdm`, `ultralytics` and a CUDA GPU; `pandas` and `scikit-learn` are not in `.venv`):
```powershell
python train.py                      # builds data\yolo_dataset (hard links) + dataset.yaml from data\processed\coco_processed.csv, trains 30 epochs
python test_model.py --image <img>   # quick check of runs\train\weights\best.pt
```
`data/processed/coco_processed.csv` was written by the removed notebook 02 (at tag `v1-offline-laptop`) and is kept in `data/`. The config used for the reported run is archived in `research/archive/experiments/2026-10-20_yolov8n_15class_finetune/` (`args.yaml`, `dataset.yaml`).

## 5. Phase 2: TinyReach (`module3_edge/`, added 2026-11-14)

Full command list: `module3_edge/README.md`; table/figure provenance: `research/INDEX.md`; archived milestone plan: `research/archive/paper_notes/WORK.md`. Run everything from `module3_edge/` with `..\.venv\Scripts\python` unless noted. Each experiment README records its script, config, dataset version, date and environment.

**Environments.** `.venv` (CUDA torch 2.11.0+cu128, Ultralytics 8.4.172, onnx 1.21.0, onnxruntime 1.31.0) for data, training and evaluation; `.venv-chip` (CPU torch, TensorFlow 2.21, onnx2tf 2.3.15, ai-edge-litert, Vela 5.2.0) only for the TFLite export, int8 evaluation and Vela (M7). Kept apart because TensorFlow needs protobuf < 7.

**Data (needs `data/raw/coco2014`, `data/raw/coco2017`, `data/raw/nyu_depth_v2`).**
1. COCO-49: `edge_training\build_coco_subset.py` (val2017-edge49), `edge_training\build_coco_run3.py` (train2014 + val2014 − val2017 → `data/yolo_coco2017train_edge49/`). Build reports: `edge_training/build_report_*.json`.
2. NYU-Edge: `edge_data\build_nyu_edge.py` → `nyu_mapping.py` → `build_size_table.py`; frozen as v1 by `edge_data\freeze_datasets.py` (EXP-13, manifests with hashes). Size table v2: `build_size_table.py --instances <NYU_EDGE_DIR>\v1\instances_v1.csv --out edge_data\class_sizes_nyu_v2.csv`.
3. OwnCheck: recorded and reviewed by hand (M3; `experiments/2026-11-07_owncheck/PROTOCOL.md`), frozen as v1 by the same freeze script. Not reproducible without the recording session; the frozen files are the record.

**Experiments.**
| EXP | What | Commands | Results |
|---|---|---|---|
| EXP-12 | pico-A training (runs 1–3) | `edge_training\train_pico.py …` (run 3: `--config pico_a_r3 --train-set coco2017train --imgsz 320 --epochs 200 --patience 50`) | `experiments/2026-11-07_pico_a_training/` |
| EXP-14 | distance model | `edge_distance\train_distance.py`, `detect_nyu.py`, `eval_distance.py` | `experiments/2026-11-10_distance_model/` |
| EXP-15 | detector comparison | `edge_bench\evaluate_detectors.py`, `profile_models.py` (GPU must be idle), `detection_distance.py --conf 0.25`, `plot_tradeoff.py`, all with `--pico <best.pt>` | `experiments/2026-11-10_detector_comparison/` |
| EXP-16 | chip fit (`.venv-chip`) | `edge_export\export_models.py` → `evaluate_detectors.py` / `detection_distance.py --export-dir … --device cpu` → `distance_int8.py` → `chip_fit_report.py` | `experiments/2026-11-12_chip_fit/` |
| EXP-19 | run 4a (200-ep done; 4b optional) | `edge_training\train_run4.py finetune|distill … --no-pin-memory` | `experiments/2026-11-14_run4_pretrained/` |
| EXP-20 | feature-aware distance head (done) | `edge_distance\build_feature_cache.py --detector <pt>` → `train_feature_head.py` → `eval_feature_head.py` | `experiments/2026-11-14_distance_head/` |
| EXP-17 | end-to-end sessions (12/12 smoke test) | `edge_pilot\run_exp17.py`, `edge_pilot\analyse.py sessions` | `experiments/2026-11-14_end_to_end_edge/` |
| EXP-18 | blindfolded pilot (deferred, IRB needed) | `edge_pilot\make_sheets.py pilot` (seeded per participant), `analyse.py pilot` | `archive/experiments/2026-11-14_blindfolded_pilot/` |
| Rigor checks | clustered CIs, cap-matched M5, LOCO, Ridge/DirectMLP, M55, ASR/M4 audits | `edge_distance\rigor_checks.py` | `experiments/2026-12-07_rigor_verification/` |

**Seeds and determinism.** Training uses `--seed 0`; the distance models seed 0; pilot sheets are seeded with the participant number. GPU training is not bit-exact between runs.

**Known machine-specific workarounds.** Ultralytics refuses TFLite export on Windows, so `onnx2tf` is called directly with a local test array (otherwise it downloads sample data). Run-4 training needs `--no-pin-memory` on the development laptop (CUDA "resource already mapped" during validation, `LOG.md` 2026-11-14).

**Paper tables, provenance, and figures.** From the project root: `.\.venv\Scripts\python research\results\scripts\generate_phase2_tables.py --replace` (tables 12–15; 16 after EXP-18), `generate_phase2_figures.py --replace` (`fig_15–18, fig_20`), and `generate_provenance_manifest.py` (`PROVENANCE_2026-12-07.{md,json}`). Run `check_numbers.py <doc.md|doc.tex> --check-ratios` to verify every number against result files.

**Runtime, Offline Check & Chip Export Flags (updated 2026-12-07).** `CLOSE_RANGE_GUARD_MODE` defaults to `"prior"` everywhere; baseline `edge_config`/`edge_assistant.py` retain safe stock defaults (`EDGE_DETECTOR="yolo26n"`, `--distance-model="m5"`) when trained `runs/` checkpoints are absent, while `edge_pilot/run_exp17.py` explicitly passes `--detector r4a --distance-model feature` (auto-discovering `latest_feature_run()`). Run `..\.venv\Scripts\python ..\module2_vision\tools\offline_check.py --edge` to verify Phase-2 local files offline. `.venv-chip` exports support `--r4a <weights> --skip-distance --reuse-out <dir>` and `distance_int8.py --feature-head <run> --features <cache>` for single-model int8/Vela runs. Note that bare `pytest` inside `module2_vision/` collects `training/test_model.py` (which tries to load CUDA weights without a fixture); always pass `tests`: `.\.venv\Scripts\python.exe -m pytest tests -q`.
