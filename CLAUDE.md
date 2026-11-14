# CLAUDE.md

Assistive object finder for visually impaired users: voice request → camera detection → spoken direction guidance.
Research record (source of truth for the paper): `research/` (start at `research/README.md`).

**Phase 2 (TinyReach, from 2026-11-07, branch `feature/tinyreach`):** our own tiny detector (pico-A, 49 indoor COCO classes) and distance model under a microcontroller budget, laptop build first; speech unchanged (D-22). Plan, milestone by milestone: `research/paper_notes/WORK.md` (its §1 rules apply: one milestone at a time, then wait for the user's OK). Reasoning: `research/paper_notes/EXPLANATION.md`. Phase 1 is frozen at tag `v1-offline-laptop`.
Next free IDs: **D-32, EXP-21, C31** (check the files before using one).

## Layout
- `module1_audio/`: all sound. Mic capture, speech → English (on-device Whisper, `speech/transcriber_factory.py`; the only backend since D-23), spaCy rule parser, EXP-08 multilingual benchmark (`evaluation/`), speech output (`audio_feedback/`, settings in `audio_feedback/tts_config.py`). Entry: `main.py`.
- `module2_vision/`: all vision. Detection, matching, guidance, navigation, voice bridge (`pipeline/m3_pipeline.py`), offline pre-flight (`tools/offline_check.py`). Entry points: `main.py` (flags `--target/--voice/--navigate`), `assistant.py` (voice-first). Phase 2 uses it as the laptop profile, teacher and baselines.
  - `training/`: `train.py` (15-class YOLOv8n fine-tune), `test_model.py`, `evaluate_baseline.py` (EXP-11), `runs/` (gitignored; `runs/train/weights/best.pt` is the default model).
  - `weights/` (gitignored): `yolov8n.pt`, `yolo26n.pt`, `yoloe-26s-seg.pt` + `mobileclip2_b.ts` (open vocabulary).
- `module3_edge/` (phase 2, created in M1): every package name starts with `edge_` (`edge_config`, `edge_calib`, `edge_data`, `edge_distance`, `edge_detectors`, `edge_bench`, `edge_export`, `edge_training`, `edge_voice`, `edge_runtime`) so none clashes with a module1/module2 package. Layout: `research/paper_notes/WORK.md` §4.
- `data/` (gitignored, override with the `DATA_DIR` env var): `raw/coco2014`, `raw/coco2017` (val2017 + annotations), `raw/nyu_depth_v2` (read-only downloads), `nyu_edge/` (NYU-Edge: images, instances, camera, mapping; M2), `processed/coco_processed.csv` (phase-1 `train.py` input), `yolo_dataset/` (hard links + labels from `train.py`), `yolo_val2017_15cls/`, `yolo_val2017_coco80/`.
- `research/`: paper source of truth. See *Research record* below.

## Environment
- Use the root `.venv` (Python 3.13, CUDA torch, voice + vision deps): `.\.venv\Scripts\python`. Phase-1 training ran under the global Python 3.13 (pandas, scikit-learn are not in `.venv`; phase 2 uses numpy/torch/csv instead). Not installed: `pycocotools`, `transformers`. `onnx` 1.21.0 + `onnxslim` 0.1.99 were installed for M7 on 2026-11-10 (`onnxruntime` 1.31.0 was already there). **Second environment `.venv-chip`** (Python 3.13, gitignored; `requirements-chip.txt`): CPU torch, TensorFlow 2.21, onnx2tf 2.3.15 (`--no-deps`), ai-edge-litert, Arm Vela 5.2.0 (`.venv-chip\Scripts\vela`) for the Grove Vision AI V2 int8 TFLite check. It is kept separate because TensorFlow needs protobuf < 7 and `.venv` has 7.x. Use it only for TFLite export and Vela. `h5py` and `scipy` were installed for M2 (NYU Depth V2) on 2026-11-07.
- Secrets: none needed since the Sarvam backend was removed (D-23). A root `.env` may still exist: never read, print, commit or copy it.
- Offline by default (D-16): `OFFLINE_MODE=true` blocks model downloads and library network calls. Speech settings: `ASR_BACKEND` (whisper), `ASR_MODEL_SIZE`, `ASR_LANGUAGE` (`module1_audio/speech/asr_config.py`); replies: `REPLY_LANGUAGE` (`module2_vision/config/config.py`, phrases in `guidance/phrases.py`). To fetch a new model once, set `OFFLINE_MODE=false` (ask first: it is a download).

## How to run
- Voice only: `cd module1_audio; ..\.venv\Scripts\python main.py`
- Assistant: `cd module2_vision; ..\.venv\Scripts\python main.py --target bottle --navigate` (desk test: add `--no-obstacles`) or `..\.venv\Scripts\python assistant.py`
- Offline pre-flight: `cd module2_vision; ..\.venv\Scripts\python tools\offline_check.py` (lists every model file the configuration needs; exit 1 if one is missing).
- Multilingual ASR (EXP-08): record with `cd module1_audio; ..\.venv\Scripts\python evaluation\record_multilingual.py --language hi --speaker S01`, run `evaluation\multilingual_benchmark.py --backends whisper:large-v3 whisper:large-v3+hint`. Writes dated `evaluation/runs/multilingual_<date_time>.*`.
- Open-vocabulary weights and the text encoder live in `module2_vision/weights/`; `OpenVocabDetector` (YOLOE text prompt only since D-23) downloads text encoders there, not to Ultralytics' global folder. The phase-1 trial tools (`detection_trials.py`, `openvocab_*.py`) and the Stage-1 cloud ASR benchmark are at tag `v1-offline-laptop`.
- Training: `cd module2_vision\training; python train.py` (ask first; overwrites `runs/train/`)
- Phase 2 (module3_edge, commands in `module3_edge/README.md`): calibration `edge_calib\calibrate_camera.py --pattern 7x7 --square-mm <mm> --camera-name "<name>"` then `edge_calib\check_board_distance.py --calib <json>` (`--pattern` = inner corners, default 9x6; 7x7 = the user's wooden 8×8 chess board); 49-class data `edge_training\build_coco_subset.py` (refuses non-empty output without `--force`); pico-A `edge_training\train_pico.py --epochs <N>` (ask first; never overwrites a run name; `--init-weights <best.pt> --patience <N>` starts a new run from earlier pico-A weights, EXP-12 run 2); run 3 `edge_training\build_coco_run3.py` (train2014 + val2014 − val2017 → `data/yolo_coco2017train_edge49/`) then `train_pico.py --config pico_a_r3 --train-set coco2017train --imgsz 320 --epochs 200 --patience 50`; NYU-Edge (M2) `edge_data\build_nyu_edge.py` → `data/nyu_edge/`, then `edge_data\nyu_mapping.py`, `edge_data\build_size_table.py` (writes `edge_data/class_sizes_nyu_v1.csv`, refuses to overwrite); own-camera check (M3) `edge_data\make_schedule.py`, `edge_data\record_placements.py --session S1 --camera-height-m <m> --surface-height-m <m>` (user), `edge_data\autolabel.py --session S1` (dated `labels_*` / `detections_*` in `data/edge_dataset/owncheck/S1/`), `edge_data\review_boxes.py --session S1` (user; `--out <file>` continues a review); freeze (M4) `edge_data\freeze_datasets.py` → `data/nyu_edge/v1/` (NYU-Edge v1, D-26 applied) and `data/edge_dataset/owncheck/v1/` (refuses an existing v1); size table v2 `edge_data\build_size_table.py --instances <NYU_EDGE_DIR>\v1\instances_v1.csv --out edge_data\class_sizes_nyu_v2.csv` (default `SIZE_TABLE_PATH`); distance model (M5) `edge_distance\train_distance.py` (CPU, both variants → `edge_distance/runs/<stamp>_{plain,jitter}/`, gitignored), `edge_distance\detect_nyu.py` (YOLO26n on NYU test → `data/nyu_edge/detections/`), `edge_distance\eval_distance.py` (dated results in `research/experiments/2026-11-10_distance_model/`); detector comparison (M6, results in `research/experiments/2026-11-10_detector_comparison/`, `--out <folder>` for smoke tests) `edge_bench\evaluate_detectors.py --pico <best.pt>` (val2017, 49 + 15 classes), `edge_bench\profile_models.py --pico <best.pt>` (refuses latency while the GPU is busy), `edge_bench\detection_distance.py --pico <best.pt> --conf 0.25`, `edge_bench\plot_tradeoff.py`; torchvision weights live in `module2_vision/weights/torch` (download only with approval and `OFFLINE_MODE=false`); chip fit (M7, Grove V2, `.venv-chip`) `..\.venv-chip\Scripts\python edge_export\export_models.py --pico <best.pt>` (→ `edge_export/out/<stamp>/`, gitignored), then `evaluate_detectors.py` / `detection_distance.py` with `--export-dir <out> --device cpu --out ..\research\experiments\2026-11-12_chip_fit`, `edge_export\distance_int8.py --export-dir <out>`, `edge_export\chip_fit_report.py --export-dir <out> --detectors … --detection-distance … --distance-int8 …` (Ultralytics' TFLite export refuses Windows, so onnx2tf is called directly; never let onnx2tf download its sample data); run 4 (ask first) `edge_training\train_run4.py finetune|distill --epochs <N> [--teacher <4a best.pt>] [--dry-run] --no-pin-memory` (pinned memory crashes validation on this laptop; `resume --name <run>` continues an interrupted run, a finished run cannot be extended, so pick enough epochs up front); distance head (EXP-20) `edge_distance\build_feature_cache.py --detector <pt>` → `train_feature_head.py --features <cache>` (ask first) → `eval_feature_head.py --features <cache> --run <…_feathead>`; edge assistant (M8) `edge_runtime\edge_assistant.py --profile edge --target bottle --no-obstacles` (`--arrival area --no-distance-speech` = pilot condition A, `--strict-edge`, `--speech tts` until clips exist), clips `edge_voice\render_clips.py --languages en` (Hindi only after the user's review: `--hindi-approved`); M9 `edge_pilot\make_sheets.py sessions|pilot --out <exp folder>`, `edge_pilot\analyse.py sessions|pilot …`; M10 `research\results\scripts\generate_phase2_tables.py` / `generate_phase2_figures.py` (`--out <scratch>` for checks) and `check_numbers.py <doc.md>`
- Clean detector baseline (R2): `cd module2_vision\training; ..\..\.venv\Scripts\python evaluate_baseline.py` (needs `data/raw/coco2017/val2017` + `annotations/instances_val2017.json`; writes dated `training/eval/baseline_val2017_<date_time>.*`)
- Paper tables/figures: `.\.venv\Scripts\python research\results\scripts\generate_offline_tables.py --out <scratch>` (tables 09–11) and `generate_architecture_figure.py` (fig_14); without `--out` they rewrite committed outputs (ask first)

## Tests
- `cd module1_audio; ..\.venv\Scripts\python -m pytest tests -q` (74 tests on 2026-11-07)
- `cd module2_vision; ..\.venv\Scripts\python -m pytest tests -q` (212 tests on 2026-11-14)
- `cd module3_edge; ..\.venv\Scripts\python -m pytest tests -q` (199 tests on 2026-11-14, code up to M10)
- Tests mock the camera, YOLO, Whisper and TTS. The `no_network` fixture (both conftests) fails a test that opens a connection. Hardware behaviour needs a manual run; `assistant.py --scenario <name>` logs per-stage timings to `tools/results/session_latency_<date>.csv`.

## Conventions
- Run scripts from inside their module folder; each module puts its own root on `sys.path`.
- Both modules have a `pipeline` package. `module2_vision` loads Module 1's `hearing_pipeline.py` by file path (`pipeline/m3_pipeline.py`); never `import pipeline.hearing_pipeline` from `module2_vision`.
- `module2_vision` imports TTS (`audio_feedback`) from `module1_audio` via `config.add_module1_to_path()`, which **appends** to `sys.path` so the vision packages keep priority. Call it before importing `audio_feedback`.
- Detection dict contract: `{"class_name","class_id","confidence","bbox":[x1,y1,x2,y2]}`. Don't change it without updating all consumers.
- Supported targets come from the loaded model (`detector.class_names`), not from the COCO-80 list. Choose the detector for a target with `detection/detector_factory.prepare_target_detector()` (closed-set for its classes; otherwise the open-vocabulary model alongside it, D-13). Don't build detectors for a target by hand in entry points.
- Vision tunables live in `module2_vision/config/config.py`, TTS tunables in `module1_audio/audio_feedback/tts_config.py`. All can be overridden with env vars.
- Paths: derive them from `__file__` (never hard-code `D:\...`); data paths go through `DATA_DIR`.
- Naming: experiment folders `research/experiments/YYYY-MM-DD_<short_name>/`; dated snapshots `<name>_YYYY-MM-DD.<ext>`; decisions `D-NN`; experiments `EXP-NN`.
- Match the existing style: header comment block per file, type hints, small focused classes.

## Research record (do this without being asked)
- Treat `research/` as the single source of truth for the paper.
- After any significant event, update `research/` **in the same session**. Significant events include:
  - a new dataset or a change to the dataset pipeline
  - a new or changed class list or schema
  - a new experiment or training run
  - new metrics or results
  - a model or architecture change
  - a bug fix that affects results
  - a scope or decision change
  - a new baseline comparison
- For each event:
  1. Add a dated entry at the top of `research/LOG.md` (what happened, why, links to files and commits).
  2. Save the artifacts (metrics, plots, configs, frozen CSVs) in the right subfolder. Each experiment gets `research/experiments/<date>_<name>/README.md` with script, config, dataset version, environment, date, metrics, conclusion and caveats.
  3. Update `research/decisions.md` if a decision changed: mark the old entry superseded and add a new one.
  4. Update `research/README.md` (index), `research/results/MANIFEST.md` (if a figure or table changed) and `research/paper_notes/claims_and_limitations.md` (if a claim changed).
- Never overwrite old results. Version them (new dated file or folder) so earlier numbers stay traceable.
- Every result file must record how it was produced: script or notebook, config, dataset version, date.
- If the user finishes something big and `research/` wasn't updated, remind them.

## Safety rules
- Never commit `.env` or raw datasets (`data/` is gitignored; keep it that way).
- Never overwrite `data/`, `module2_vision/training/runs/`, `*.pt`, or `research/` outputs. Deleting anything requires the user's approval; tag `v1-offline-laptop` and the backup copy hold phase 1.
- Ask before installing packages, downloading weights or datasets, or (re)training.
- Don't claim distance or navigation accuracy that hasn't been measured. Check `research/paper_notes/claims_and_limitations.md` before stating results.
