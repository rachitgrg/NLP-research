# Reproducibility and Data Provenance

This document gives the environment and the steps to reproduce the phase-1 experiments and the detector training. Phase-2 commands are added as the milestones in `paper_notes/WORK.md` land.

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

Paper tables 09–11 and fig_14: from the project root run `.\.venv\Scripts\python research\results\scripts\generate_offline_tables.py` and `generate_architecture_figure.py` (add `--out <folder>` for check runs).

## 3. Clean detector baseline (EXP-11)

From `module2_vision/training/`: `..\..\.venv\Scripts\python evaluate_baseline.py` (needs `data/raw/coco2017/val2017` + `annotations/instances_val2017.json`; writes dated `training/eval/baseline_val2017_<date_time>.*`).

## 4. Reproducing the Detector Training (EXP-03)

From `module2_vision/training/` (needs `pandas`, `scikit-learn`, `tqdm`, `ultralytics` and a CUDA GPU; `pandas` and `scikit-learn` are not in `.venv`):
```powershell
python train.py                      # builds data\yolo_dataset (hard links) + dataset.yaml from data\processed\coco_processed.csv, trains 30 epochs
python test_model.py --image <img>   # quick check of runs\train\weights\best.pt
```
`data/processed/coco_processed.csv` was written by the removed notebook 02 (at tag `v1-offline-laptop`) and is kept in `data/`. The config used for the reported run is in `research/experiments/2026-10-20_yolov8n_15class_finetune/` (`args.yaml`, `dataset.yaml`).
