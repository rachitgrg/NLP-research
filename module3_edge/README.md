# module3_edge — TinyReach (Phase 2)

A 49-class indoor object detector (`r4a` / `pico_r3`), physics-grounded + neck-feature monocular distance estimator (`EXP-14`, `EXP-20`), and Arm Ethos-U55 NPU compilation pipeline (`Grove Vision AI V2`, `EXP-16`, `EXP-19`), paired with offline bilingual voice input (`module1_audio`) and pre-rendered `16 kHz` WAV cues (`edge_voice`). [`../research/`](../research/README.md) holds the frozen canonical evidence (`PROVENANCE_2026-12-07.md`).

Every package is prefixed `edge_*` so nothing shadows `module1_audio` or `module2_vision`. Run commands from inside `module3_edge/` with `..\.venv\Scripts\python` (or `..\.venv-chip\Scripts\python` for TFLite/Vela).

## Layout

| Package | Contents | Key Milestones / Experiments |
|---|---|---|
| `edge_config/config.py` | Phase-2 tunables (`EDGE_DETECTOR="yolo26n"`, `CLOSE_RANGE_GUARD_MODE="prior"`), env overrides, offline flags | M1, D-29 |
| `edge_calib/` | Checkerboard calibration & distance sanity check (`camera_0_640x480_2026-11-07.json`, `open_camera()`) | M1 |
| `edge_training/` | 49 `EDGE_CLASSES`, COCO-49 builders (`96,662` train / `5,000` val), `train_pico.py` (`pico_r3`), `train_run4.py` (`r4a`) | M1, EXP-12, EXP-19 |
| `edge_data/` | NYU Depth V2 -> `NYU-Edge v1` (`22,897` inst.), `class_sizes_nyu_v2.csv`, `OwnCheck v1` recorder/reviewer/freezer | M2–M4, EXP-13 |
| `edge_distance/` | Pinhole priors (`B1`/`B2`), `M5` geometry MLP (`1,665` p), `EXP-20` neck-feature head (`3,729`/`5,265` p), `rigor_checks.py` | M5, EXP-14, EXP-20 |
| `edge_detectors/`, `edge_bench/` | Ultralytics, torchvision, & ONNX/TFLite `raw_export.py`; 10-model `val2017-49`, CPU/GPU, and NYU/OwnCheck eval | M6, EXP-15, EXP-19 |
| `edge_export/` | Pre-decode cut, 19 `Concat->1x1 Conv` rewrites, `onnx2tf` int8, Arm Vela `5.2.0` (`My_Mem_Mode_Parent`), `chip_fit_report.py` | M7, EXP-16, EXP-19, EXP-20 |
| `edge_voice/`, `edge_runtime/` | `82` EN + `82` HI `16 kHz` WAV clips, `ClipPlayer`, `DistanceLocator`, `GuidanceEvent` (`<100 B`), `edge_assistant.py` | M8, D-21 |
| `edge_pilot/` | Scripted `EXP-17` (`run_exp17.py`, `target_conf=0.15`), deferred `EXP-18` sheets, `analyse.py` | M9, EXP-17, EXP-18 |
| `tests/` | `211+` mocked pytest checks with `no_network` fixture | All |

## Running the Edge Assistant & Checks

```powershell
cd module3_edge

# Unit tests & pre-flight check (no network, mocked camera/models)
..\.venv\Scripts\python -m pytest tests -q
..\.venv\Scripts\python ..\module2_vision\tools\offline_check.py --edge

# Live offline voice assistant in TinyReach configuration (r4a + EXP-20 feature head + clips)
# Note: bare CLI defaults to EDGE_DETECTOR=yolo26n / --distance-model m5 for fresh-checkout safety; pass --detector r4a --distance-model feature to match EXP-17.
..\.venv\Scripts\python edge_runtime\edge_assistant.py --profile edge --detector r4a --distance-model feature --arrival distance --no-obstacles
..\.venv\Scripts\python edge_pilot\run_exp17.py --analyse-only
```

## Main Experimental Pipeline Commands

- **Data (`NYU-Edge v1`, `COCO-49`):** `edge_training\build_coco_subset.py`, `build_coco_run3.py`, `edge_data\build_nyu_edge.py`, `build_size_table.py`, `freeze_datasets.py`.
- **Detector & Distance Training:**
  - `edge_training\train_pico.py --config pico_a_r3 --train-set coco2017train --imgsz 320 --epochs 200 --patience 50` (`EXP-12`)
  - `edge_training\train_run4.py finetune --epochs 200 --patience 50 --no-pin-memory --name r4a_yolo26n_ft49_320` (`EXP-19`)
  - `edge_distance\train_distance.py` (`EXP-14` `M5`), `build_feature_cache.py` -> `train_feature_head.py` -> `eval_feature_head.py` (`EXP-20`), `rigor_checks.py` (`2026-12-07_rigor_verification`).
- **Chip Export & Vela (`EXP-16`, `EXP-19`, `EXP-20` in `.venv-chip`):**
  - `..\.venv-chip\Scripts\python edge_export\export_models.py` (with `--r4a ... [--with-features]`, `--feature-head ...`)
  - `..\.venv-chip\Scripts\python edge_bench\evaluate_detectors.py --export-dir ...` / `detection_distance.py --export-dir ...`
  - `..\.venv-chip\Scripts\python edge_export\distance_int8.py --export-dir ...`
  - `..\.venv\Scripts\python edge_export\chip_fit_report.py ...`

## Important Implementation Notes

- **Simulated MCU NPU vs. PyTorch Live Path:** Ethos-U55 metrics (`53.5 ms` `pico_r3`, `112.9 ms` / `112.8 ms` `r4a`, `0.061 ms` `r4a` feature head, `0 CPU ops`) are Vela `5.2.0` compile-time estimates (`My_Mem_Mode_Parent`, `Shared_Sram` equivalent) paired with PC `ai_edge_litert` int8 emulation. Physical `HX6538` M55 capture/letterbox/NMS/pooling timings are unmeasured, and live `FeatureDistance` runs PyTorch `fp32` (`DetectorFeatures`) on the laptop rather than the exported `--export-dir` int8 path.
- **Close-Range Guard:** Because NYU Depth V2 has zero instances `< 0.720 m`, `CLOSE_RANGE_GUARD_MODE="prior"` reverts predictions with `B2 < 0.75 m` to the calibrated pinhole prior (`B2`).

