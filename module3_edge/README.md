# module3_edge — TinyReach (phase 2)

A tiny object detector (pico-A) and our own distance model, designed to fit a microcontroller-class budget, built and tested on the laptop first (decision D-22). Plan, milestone by milestone: [`../research/paper_notes/WORK.md`](../research/paper_notes/WORK.md); reasoning: [`EXPLANATION.md`](../research/paper_notes/EXPLANATION.md). Speech input stays in `module1_audio`; `module2_vision` is the laptop profile, teacher and baselines.

Every package is named `edge_*` so none clashes with a `module1_audio` / `module2_vision` package. Run scripts from inside `module3_edge/` with `..\.venv\Scripts\python`.

## Layout

| Package | Contents | Milestone |
|---|---|---|
| `edge_config/config.py` | all phase-2 tunables (env-overridable), offline flags, `add_phase1_to_path()` | M1 |
| `edge_calib/` | checkerboard, camera calibration, board distance check, `open_camera()` | M1 |
| `edge_distance/priors.py` | pinhole distance prior (height / width / best) | M1 |
| `edge_training/` | `classes.py` (49 `EDGE_CLASSES`), COCO subset builder, `pico_a.yaml`, data yaml, `train_pico.py` | M1 |
| `edge_data/` | NYU Depth V2 reader/builder, size table, own-camera recorder, autolabel, review, freeze | M2–M4 |
| `edge_distance/` (rest) | features, model, training, evaluation | M4–M5 |
| `edge_detectors/`, `edge_bench/` | detector wrappers (detection dict), comparison and profiling | M6 |
| `edge_export/` | ONNX, int8, chip-fit report | M7 |
| `edge_voice/`, `edge_runtime/` | voice clips, distance locator, edge assistant | M8 |
| `tests/` | pytest; camera, models and audio mocked; `no_network` fixture | all |

## Commands (M1)

```powershell
cd module3_edge
..\.venv\Scripts\python -m pytest tests -q

# Camera calibration (needs a checkerboard and a ruler).  --pattern = inner corners:
# 9x6 = printed edge_calib\checkerboard_9x6.png (default); 7x7 = a wooden 8x8 chess board
..\.venv\Scripts\python edge_calib\make_checkerboard.py
..\.venv\Scripts\python edge_calib\calibrate_camera.py --pattern 7x7 --square-mm <measured> --camera-name "laptop webcam"
..\.venv\Scripts\python edge_calib\check_board_distance.py --pattern 7x7 --calib edge_calib\camera_0_640x480_<date>.json --true-cm 100

# 49-class data and pico-A (ask before training)
..\.venv\Scripts\python edge_training\build_coco_subset.py      # data/yolo_coco2014_edge49, data/yolo_val2017_edge49
..\.venv\Scripts\python edge_training\train_pico.py --epochs 1 --name timing
..\.venv\Scripts\python edge_training\train_pico.py --epochs <N>
# continue from earlier weights as a new run (EXP-12 run 2)
..\.venv\Scripts\python edge_training\train_pico.py --epochs 100 --patience 30 --init-weights edge_training\runs\<run>\weights\best.pt --name <new name>
# run 3 (candidate B, train2014 + val2014 − val2017, 320 px; one long run from scratch)
..\.venv\Scripts\python edge_training\build_coco_run3.py      # data/yolo_coco2017train_edge49 (needs data/raw/coco2014/val2014)
..\.venv\Scripts\python edge_training\train_pico.py --config pico_a_r3 --train-set coco2017train --imgsz 320 --epochs 1 --name timing_r3
..\.venv\Scripts\python edge_training\train_pico.py --config pico_a_r3 --train-set coco2017train --imgsz 320 --epochs 200 --patience 50
```

## Commands (M2: NYU Depth V2 → NYU-Edge)

```powershell
..\.venv\Scripts\python edge_data\nyu_reader.py --preview 0 700        # keys, shapes, preview PNGs in data/nyu_edge/preview
..\.venv\Scripts\python edge_data\build_nyu_edge.py                    # data/nyu_edge/ (refuses existing output without --force)
..\.venv\Scripts\python edge_data\nyu_mapping.py candidates            # near matches for the user to approve
..\.venv\Scripts\python edge_data\nyu_mapping.py write --approve "sofa=couch" ...
..\.venv\Scripts\python edge_data\build_size_table.py                  # edge_data/class_sizes_nyu_v1.csv (never overwritten)
..\.venv\Scripts\python edge_data\nyu_edge_report.py --out ..\research\experiments\2026-11-07_nyu_edge_dataset
```

Outputs: calibration JSONs and `board_check_*.json` in `edge_calib/` (tracked; frames in `edge_calib/frames/`, gitignored); dataset build reports in `edge_training/build_report_<date_time>.json`; training runs in `edge_training/runs/` (gitignored, copied to `research/experiments/` when recorded).

## Commands (M7: chip fit on the Grove Vision AI V2, D-31, EXP-16)
Run from `module3_edge/` with the chip environment (`.venv-chip`: TensorFlow, onnx2tf, Vela).
```
..\.venv-chip\Scripts\python edge_export\export_models.py --pico edge_training\runs\pico_a_r3_49c_320_2026-11-09\weights\best.pt
..\.venv-chip\Scripts\python edge_bench\evaluate_detectors.py --export-dir edge_export\out\<stamp> --device cpu --out ..\research\experiments\2026-11-12_chip_fit --models grove_pico_r3_onnx_fp32 grove_pico_r3_tflite_int8 ...
..\.venv-chip\Scripts\python edge_bench\detection_distance.py --export-dir edge_export\out\<stamp> --device cpu --conf 0.25 --out ..\research\experiments\2026-11-12_chip_fit --models ...
..\.venv-chip\Scripts\python edge_export\distance_int8.py --export-dir edge_export\out\<stamp>
..\.venv\Scripts\python edge_export\chip_fit_report.py --export-dir edge_export\out\<stamp> --detectors <csv> --detection-distance <json> --distance-int8 <json>
```
- Detectors are exported with the head cut before decoding (six outputs); `edge_detectors/raw_export.py` decodes and runs NMS like the board firmware.
- `grove.split_concat_conv` rewrites Concat → 1×1 Conv (exact) to avoid an onnx2tf 2.3.15 bug.
- onnx2tf always gets a local test array; without it, it downloads sample data.

## Commands (M7b–M10, code written 2026-11-14; each run needs the user's OK)
Done 2026-11-14: run-4a timing test (6.4 min/epoch with `--no-pin-memory`), distill dry-run, feature cache with pico-A r3 (`edge_distance/runs/features_2026-11-14_203532`), clips en + hi, EXP-17/18 sheets.
```
# --no-pin-memory: pinned memory crashes validation on this laptop (CUDA "resource already mapped")
..\.venv\Scripts\python edge_training\train_run4.py finetune --epochs 1 --no-pin-memory --name timing_r4a   # timing test (run 4a)
..\.venv\Scripts\python edge_training\train_run4.py finetune --epochs 200 --patience 50 --no-pin-memory      # run 4a
..\.venv\Scripts\python edge_training\train_run4.py resume --name <run>   # after a crash only (a finished run cannot be extended)
..\.venv\Scripts\python edge_training\train_run4.py distill --teacher <4a best.pt> --epochs 200 --no-pin-memory [--dry-run]   # run 4b
..\.venv\Scripts\python edge_distance\build_feature_cache.py --detector <best.pt>
..\.venv\Scripts\python edge_distance\train_feature_head.py --features edge_distance\runs\features_<stamp>
..\.venv\Scripts\python edge_distance\eval_feature_head.py --features <cache> --run edge_distance\runs\<stamp>_feathead
..\.venv\Scripts\python edge_voice\render_clips.py --languages en hi --hindi-approved   # Hindi approved by the user 2026-11-14
..\.venv\Scripts\python edge_runtime\edge_assistant.py --profile edge --target bottle --no-obstacles
..\.venv\Scripts\python edge_pilot\make_sheets.py sessions --out ..\research\experiments\2026-11-14_end_to_end_edge
..\.venv\Scripts\python edge_pilot\make_sheets.py pilot --participants 6 --out ..\research\experiments\2026-11-14_blindfolded_pilot
..\.venv\Scripts\python edge_pilot\analyse.py sessions --log <session_latency CSV> --observations <observations.csv> --out <same folder>
..\.venv\Scripts\python edge_pilot\analyse.py pilot --results <pilot_results.csv> --out <same folder>
```
- `edge_runtime/`: DistanceLocator (SpatialLocator interface + distance, bucket hysteresis, distance/area arrival), estimators (M5 geometry, EXP-20 feature head), GuidanceEvent (< 100 B JSON) + EventBus, the entry point.
- `edge_voice/`: phrase templates split into clips (`fragments.py`), `ClipPlayer` (a TTSSpeaker that plays clips), `render_clips.py`.
- `edge_pilot/`: M9 protocol, sheets, analysis, consent text.
