# TinyReach: work plan for Claude Code

_Written 2026-11-07. Follow it milestone by milestone. Read §1–§4 before starting any milestone._

## 1. Rules (apply to every milestone)

1. **One milestone at a time.** Finish every step, meet every acceptance check, commit, then write a short "M<n> done" report (what changed, results with file paths, anything skipped and why). **Wait for the user's OK before starting the next milestone.**
2. **Don't guess APIs.** Before using any library function, open its source in `.venv/Lib/site-packages/<package>/` (or run `help()`) and confirm the name and arguments in the installed version. Before editing any repo file, read it.
3. **Never invent numbers.** Every number written in a document must come from a file this repo produced (give its path) or from a source fetched in this session (give its URL). Estimates must be labelled "estimate" with their formula.
4. **Ask the user first** before: installing a package, downloading anything (weights, datasets), any training run, deleting anything not listed in M0, merging into `main`, pushing to GitHub, deleting git branches. Give size and time when asking.
5. **Stop and report** when blocked (hardware missing, user not available, a test fails that you can't fix, a result looks wrong). Never fill gaps with made-up data.
6. **Paths** come from `__file__` or the `DATA_DIR` env var. Never hard-code `D:\`.
7. **Result files** are dated (`<name>_YYYY-MM-DD_HHMMSS.<ext>`), never overwritten, and each records: script, arguments/config, git commit, package versions, date, dataset version.
8. **Tests:** every new module gets unit tests that mock camera, models and audio and keep the `no_network` fixture. Run the tests of every module you touched.
9. **Package names in `module3_edge/` start with `edge_`**, because `module2_vision` already has `config`, `detection`, `guidance`, `matching`, `navigation`, `pipeline`, `tools`, `training`, and `module1_audio` has `audio`, `audio_feedback`, `evaluation`, `nlp`, `pipeline`, `speech`. A clash breaks imports.
10. **Detection dict contract** stays `{"class_name","class_id","confidence","bbox":[x1,y1,x2,y2]}` (pixels) for every detector wrapper.
11. **Never read, print or commit `.env`.**
12. Shell is Windows PowerShell; run scripts from inside their module folder with `..\.venv\Scripts\python`.
13. Commit at the end of each milestone on `feature/tinyreach`: `git add` specific paths (not `-A`), message `M<n>: <summary>`.
14. Research record after every milestone (CLAUDE.md "Research record"): LOG entry at the top of `research/LOG.md`, experiment folder README, decisions, claims, `research/README.md` index.

## 2. Environment facts (verified 2026-11-07, re-check if unsure)

- Python 3.13 root `.venv`: torch 2.11.0+cu128, torchvision 0.26.0, ultralytics 8.4.172, faster-whisper 1.2.1, onnxruntime 1.31.0, opencv 5.0.0, matplotlib 3.11.2, numpy.
- **Not installed:** `onnx`, `onnxslim`, `pycocotools`, `pandas`, `scikit-learn`, `transformers`. (`h5py` 3.16.0 and `scipy` 1.18.1 installed in M2, 2026-11-07.) Use numpy/torch/csv instead of pandas and sklearn.
- Hardware: RTX 3050 6 GB laptop GPU, Ryzen 5 7640HS, built-in webcam (index 0).
- Data (gitignored, under `data/`):
  - `yolo_dataset/` (COCO train2014, 15 classes, `images/train` + `images/val`; hard links to `raw/coco2014`)
  - `yolo_val2017_15cls/` (5,000 images; `dataset.yaml`, `val.txt` with lines like `./images/val/000000000139.jpg`)
  - `yolo_val2017_coco80/`
  - `raw/coco2014`, `raw/coco2017` (`val2017/`, `annotations/instances_val2017.json`, `_zips/`)
  - `raw/refcoco`
  - `processed/` (`coco_processed.csv`, `refcoco_processed.csv`)
  - COCO annotation files: `raw/coco2014/annotations/` (train2014 instances JSON; check the exact file name) and `raw/coco2017/annotations/instances_val2017.json`
  - Phase-1 `module2_vision/training/train.py` reads `processed/coco_processed.csv` with pandas (pandas is not in `.venv`). Phase 2 does not use it.
  - `raw/nyu_depth_v2/` (downloaded 2026-11-07): `nyu_depth_v2_labeled.mat` (2,972,037,809 bytes, MATLAB v7.3/HDF5), `splits.mat` (MATLAB 5), `toolbox_nyu_depth_v2.zip` (contains `camera_params.m`). See M2.
- Weights in `module2_vision/weights/`: `yolov8n.pt`, `yolo26n.pt`, `yoloe-26s-seg.pt`, `mobileclip2_b.ts`, `yoloe-26s-seg-pf.pt`, `yoloe-26n-seg-pf.pt`, `yolov8s-worldv2.pt`, `clip/ViT-B-32.pt`. Fine-tuned: `module2_vision/training/runs/train/weights/best.pt` (+ `last.pt`).
- Whisper models live in the Hugging Face cache **outside the repo** (`~/.cache/huggingface`). Don't touch them.
- YOLO26 model configs: `.venv/Lib/site-packages/ultralytics/cfg/models/26/`.
- torchvision weights (need download, 13 / 167 / 74 MB):
  - `SSDLite320_MobileNet_V3_Large_Weights.COCO_V1`: 3.44 M params, 0.583 GFLOPs, box mAP 21.3
  - `FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1`: 43.7 M, 280.4 GFLOPs, mAP 46.7
  - `FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1`: 19.4 M, 0.72 GFLOPs, mAP 22.8 (optional light two-stage)
  - All three include the 15 phase-1 class names ("dining table", "cell phone", "couch", "tv"). The 49 `EDGE_CLASSES` names must be asserted in M6 (not checked yet).
- Ultralytics metrics: `ultralytics/utils/metrics.py` has `box_iou` (line ~85) and `ap_per_class` (line ~801). Read the signature before use.
- YOLOE: `set_classes(classes, embeddings=None)` in `ultralytics/models/yolo/model.py`; the exporter fuses text embeddings into the head (`engine/exporter.py` ~line 914), so a fixed-vocabulary export needs no text encoder.
- Git: remote `origin` = github.com/rachitgrg/NLP-research. Branches: `main`, `paper/prep` (**8 unmerged commits**: EXP-11 val2017 baseline, D-21, C23, C24, tables 09–11, references, `training/evaluate_baseline.py`), `feature/offline-multilingual` (merged), `fix/integration-repairs` (merged).

## 3. IDs to use next

_(Renumbered 2026-11-08: D-26 = NYU distance filter. Renumbered again 2026-11-09: D-27 = chip budget (both boards), D-28 = optional online mode; the M5 arrival draft is now D-29, the M6 detector choice D-30.)_ Decisions start at **D-22**, experiments at **EXP-12**, claims at **C25** (after merging `paper/prep`, which holds D-21, EXP-11, C23, C24). Check the files after the merge and use the next free number.

## 4. Target layout (after M1)

```
NLP-Research/
  module1_audio/        speech in (Whisper), parser, voice out (kept)
  module2_vision/       phase-1 pipeline: laptop profile, teacher, baselines (kept)
  module3_edge/         NEW, phase 2
    README.md
    conftest.py              (copy the module2 pattern: sys.path + no_network fixture)
    edge_config/config.py    all phase-2 tunables, env-overridable
    edge_calib/              camera calibration
    edge_data/               NYU reader + builder, size table, own-check schedule, recorder, autolabel, review, freeze
    edge_distance/           physics prior, features, model, train, eval
    edge_detectors/          wrappers: ultralytics + torchvision → detection dict
    edge_bench/              detector comparison, model profiling
    edge_export/             ONNX export, int8 quantisation, chip-fit report
    edge_training/           49-class list, COCO subset builder, pico-A config + training script
    edge_voice/              clip rendering + clip player
    edge_runtime/            distance locator, guidance messages, edge assistant entry point
    tests/
  research/             continues (EXP-12+, D-22+, C25+)
  data/raw/nyu_depth_v2/      NEW (gitignored): NYU Depth V2 download (already present)
  data/nyu_edge/              NEW (gitignored): NYU images, instances.csv, camera.json, manifest
  data/edge_dataset/owncheck/ NEW (gitignored): own-camera check recordings and labels
  data/yolo_coco2014_edge49/  NEW (gitignored): pico-A training data (hard links + labels)
  data/yolo_val2017_edge49/   NEW (gitignored): 49-class val2017
```

---

## M0: Clean up and organise (Day 0)

**Goal:** a clean, single source of truth on a new branch, with phase 1 safely tagged.

**Needs from the user:** a "yes" to the deletion list in step 4 (show it before deleting). Backup: `D:\NLP-ResearchProject-mse2.zip` (29 GB zip of the whole folder, made 2026-11-07).

**Steps**

1. **Backup check.** The backup is the zip `D:\NLP-ResearchProject-mse2.zip`. Without extracting it, list its contents with Python's `zipfile` (run with `python -I`) and confirm it contains `NLP-Research/.git/`, `module1_audio/`, `module2_vision/`, `research/`, `data/` and `module2_vision/training/runs/train/weights/best.pt` (all present when checked on 2026-11-07). If the file is missing or any of these is absent, stop. Never modify, move, extract or delete the zip.
2. **Save phase 1 on `main`.** Show `git status`. Ask the user to confirm, then commit the pending files on `main`: `research/LOG.md`, `research/README.md`, `research/paper_notes/todo.md`, `research/results/MANIFEST.md`, `research/paper/`, `research/paper_notes/VIVA_PREP_2026-10-28.md`, `research/results/scripts/generate_paper_figures_v1.py`, `module2_vision/tools/results/session_latency_2026-10-27_022725.csv`, `…_2026-10-28.csv`, `…_2026-10-30.csv`. Message: `docs(research): paper draft v1, viva prep, demo session logs`. Then `git tag v1-offline-laptop`.
3. **Branch and merge.** `git switch -c feature/tinyreach`, then `git merge paper/prep`. Conflicts are expected in `research/LOG.md`, `README.md`, `todo.md`, `MANIFEST.md`, `outline.md`. Resolve by **keeping both sides' content** (LOG entries in date order, newest first; index rows union). Run both test suites; record the pass counts.
4. **Show the deletion list and get a yes.** Then delete in groups, running both test suites after each code group. Tracked files: `git rm`. Untracked/gitignored: delete from disk (the backup holds them).

   **A. Caches:** every `.pytest_cache/` and `__pycache__/`.

   **B. Duplicate results.** For each file below, find its copy in `research/experiments/` (compare SHA-256 with `Get-FileHash`). Identical → delete. No copy or different → move it into the experiment folder instead (see C).
   - `module1_audio/evaluation/runs/*`
   - `module2_vision/tools/results/detection_trials.csv`, `openvocab_benchmark_*.csv`, `openvocab_trials_*.csv`, `session_latency_2026-10-27.csv`
   - `module2_vision/training/eval/baseline_val2017_*` (from `paper/prep`)

   **C. Unrecorded session logs.** Create `research/experiments/2026-10-28_informal_demo_sessions/` and move in `session_latency_2026-10-27_022725.csv` (the version with 4 extra informal rows), `…_2026-10-28.csv` and `…_2026-10-30.csv`. Add a README: informal, not scripted; 2026-10-28: 9 sessions, 4 `arrived`, 5 `stopped` (earbuds, bottle, pen, "fix" = misheard request, keys); not citable as results.

   **D. Stage-1 cloud speech benchmark** (superseded by EXP-08):
   - Files: `module1_audio/evaluation/` `evaluate_models.py`, `graph.py`, `plot_results.py`, `semantic_eval.py`, `semantic_gold.csv`, `references.csv`, `results.csv`, `comparison_graph_v2.png`, `whisper_adapter.py`, `audio/sample_*.wav`, and their tests `test_evaluation_graph.py`, `test_evaluation_metrics.py`, `test_semantic_eval.py`.
   - **Before deleting each file**, grep for its module name. If `multilingual_benchmark.py`, `record_multilingual.py` or any kept file imports it (e.g. `metrics.py`, `record_samples.py`), **keep it**.
   - **Keep:** `multilingual_benchmark.py`, `record_multilingual.py`, `multilingual/` (EXP-08 audio + CSVs).

   **E. Sarvam cloud backend.** Delete `speech/sarvam_stt.py` and `tests/test_sarvam_stt.py`. Remove the `sarvam` option from `speech/asr_config.py`, `speech/transcriber_factory.py`, `module2_vision/pipeline/m3_pipeline.py`, `module2_vision/tools/offline_check.py` and `evaluation/multilingual_benchmark.py` (`sarvam` backend, `--allow-cloud`). Update the affected tests (`test_whisper_stt.py`, `test_multilingual_benchmark.py`, `test_m3_pipeline_bridge.py`). Remove `SARVAM_API_KEY` from `.env.example`. **Ask** the user whether to delete `.env` (don't open it).

   **F. Rejected open-vocabulary models and old trial tools.**
   - Weights: `yolov8s-worldv2.pt`, `clip/` folder, `yoloe-26s-seg-pf.pt`, `yoloe-26n-seg-pf.pt`, and `training/runs/train/weights/last.pt`.
   - Tools and their tests: `tools/openvocab_benchmark.py`, `tools/openvocab_trials.py`, `tools/detection_trials.py`, `tests/test_openvocab_trials_output.py`, `tests/test_detection_trials_output.py`.
   - In `detection/open_vocab_detector.py`, remove the `"world"` and `"yoloe-pf"` kinds and update `tests/test_open_vocab_detector.py`.
   - **Keep** `yolov8n.pt`, `yolo26n.pt`, `yoloe-26s-seg.pt`, `mobileclip2_b.ts`, `best.pt`, `train.py`, `test_model.py`, `evaluate_baseline.py`.

   **G. RefCOCO and Stage-1 EDA.** Delete `data/raw/refcoco/`, `data/processed/refcoco_processed.csv`, `module2_vision/notebooks/`, `data/raw/coco2017/_zips/` (already extracted). **Keep** `data/processed/coco_processed.csv` (phase-1 `train.py` needs it to reproduce EXP-03), `data/raw/coco2014` (images + annotations), `data/raw/coco2017/val2017`, `data/raw/coco2017/annotations` (the 49-class builder needs both annotation folders), `data/raw/nyu_depth_v2/` (distance data), `data/yolo_*`.

   **H. Phase-1-only research files.**
   - **Delete:** `experiments/2026-09-15_asr_pilot_2model/`, `experiments/2026-09-16_asr_benchmark/`, `experiments/2026-10-20_manual_hardware_test/`, `figures/fig_01`–`fig_13`, `results/tables/table_01`–`table_08`, `results/scripts/generate_figures.py`, `results/scripts/generate_tables.py`, `results/STAGE_1_RESEARCH_FINDINGS.md`, `dataset/eda/`, `dataset/figures/`, `dataset/MODULE_2_WORK_SUMMARY.md`, `paper_notes/FACULTY_DEMO_SUMMARY.md`, `paper_notes/PAPER_RESULTS_DISCUSSION.md`, `paper_notes/VIVA_PREP_2026-10-28.md`, `paper_notes/MENTOR_SUMMARY_2026-10-27.md`, `paper_notes/IMPLEMENTATION_ROADMAP.md`, `PROJECT_AUDIT.md`.
   - **Keep:** experiments EXP-03 (`2026-10-20_yolov8n_15class_finetune`), EXP-05 (`desk_detection_trials`), EXP-06/07 (`open_vocab_comparison`, `prompt_wording`), EXP-08, EXP-09, EXP-10, EXP-11 (`detector_baseline_val2017`), the new informal-sessions folder; `paper/2026-10-27_draft_v1/`; `references/`; `decisions.md`; `LOG.md`; `claims_and_limitations.md`; `related_work_draft.md`; `outline.md`; `todo.md`; tables 09–11 and their scripts; `fig_14`; `REPRODUCIBILITY.md`; `baselines/README.md`; `dataset/README.md`.
   - After deleting, fix every broken link in the kept docs (grep for deleted file names) and in `results/MANIFEST.md`.

   **I.** `_to_delete/` if it exists.

   **J.** **Ask** whether to delete the local branches `feature/offline-multilingual`, `fix/integration-repairs`, `paper/prep` (all merged). Don't delete remote branches.

5. **Requirements.** Remove from `requirements.txt` only packages whose every user was deleted (grep first): likely `sarvamai`, `jiwer`, `ipykernel`, `pandas`, `scikit-learn`, `python-dotenv` (only if nothing loads `.env` anymore). Don't uninstall anything from `.venv`.
6. **Paths.** Check that `path:` in `module2_vision/training/dataset.yaml`, `data/yolo_val2017_15cls/dataset.yaml` and `data/yolo_val2017_coco80/dataset.yaml` points inside the current repository folder; fix it if it points to another folder.
7. **CLAUDE.md** update:
   - Layout: add `module3_edge/`; remove notebooks, Sarvam, deleted tools.
   - Phase-2 summary, with `EXPLANATION.md` and `WORK.md` as the plan.
   - Next IDs (D-22 / EXP-12 / C25); new test counts.
   - Replace the rule "never delete notebooks / research outputs" with: "deleting requires the user's approval; tag `v1-offline-laptop` and the backup copy hold phase 1".
8. **Docs.** Copy the user's two plan files into the repo: `D:\explantion.md` → `research/paper_notes/EXPLANATION.md` and `D:\final_claude.md` → `research/paper_notes/WORK.md` (ask the user for the paths if those files have moved). Add to `decisions.md`:
   - **D-22:** phase 2 direction: tiny detector + distance model under a microcontroller budget; laptop build first; speech unchanged; cloud rejected. Mark D-16's "offline as USP" as superseded in framing.
   - **D-23:** cleanup scope; list the deletion groups.

   Add a LOG entry listing the deleted groups and the tag.

9. Run both test suites; commit `M0: clean up phase 1, merge paper/prep, start phase 2`.

**Acceptance:** tag `v1-offline-laptop` exists on `main`; branch `feature/tinyreach` contains the `paper/prep` commits; both test suites pass (record counts); no kept doc links to a deleted file; `git status` is clean.

---

## M1: module3_edge skeleton, camera calibration, 49-class data, start pico-A training (Day 1)

**Needs from the user:**

- A printed checkerboard, or a phone/tablet screen showing one (they measure the square size with a ruler).
- A tape measure.
- Approval for the pico-A training run (after the timing test in step 6).

**Steps**

1. **Create the layout from §4**: empty packages with `__init__.py`, plus `conftest.py` copied from `module2_vision/tests/conftest.py`'s pattern (sys.path setup + `no_network`).
   - `edge_config/config.py` contains, all env-overridable:
     - `CAMERA_INDEX=0`, `CAPTURE_WIDTH=640`, `CAPTURE_HEIGHT=480`
     - `EDGE_DATA_DIR = DATA_DIR/edge_dataset`
     - `REACH_DISTANCE_M=0.45`, `ARRIVAL_CONFIRM_FRAMES=5`
     - `DISTANCE_BUCKETS` = (within reach ≤0.45; half a metre 0.45–0.75; 1 m 0.75–1.25; 1.5 m 1.25–1.75; 2 m 1.75–2.5; 3 m >2.5), `BUCKET_HYSTERESIS_M=0.10`
     - `EDGE_DETECTOR` (default `yolo26n`), `EDGE_IMGSZ=320`
     - `EDGE_CLASSES`: imported from `edge_training/classes.py` (the 49 names); never re-typed elsewhere
   - Add a helper to put `module2_vision` and `module1_audio` on `sys.path` by **appending**, as `config.add_module1_to_path()` does.
2. **Size table:** nothing to do here. Typical object sizes are computed from NYU Depth V2 in M2 (`class_sizes_nyu_v1.csv`); the user does not measure objects by hand.
3. **Calibration.**
   - `edge_calib/make_checkerboard.py` writes a 9×6-inner-corner PNG.
   - `edge_calib/calibrate_camera.py` opens the camera at `CAPTURE_WIDTH×CAPTURE_HEIGHT`, shows a live view, saves a frame on SPACE when `cv2.findChessboardCorners` succeeds (aim for 15–20 views at different angles), runs `cv2.calibrateCamera`, and writes `edge_calib/camera_<index>_<WxH>_<date>.json` with `fx, fy, cx, cy, dist, rms, n_views, square_size_m, resolution, camera_name`.
   - Accept only if `rms < 1.0` px; otherwise ask for more views.
   - **Check:** hold the checkerboard (known square size) flat and facing the camera at a tape-measured 100 cm; estimate its distance with the physics formula from the board's pixel size. It must give 85–115 cm, else investigate before moving on.
   - **Change 2026-11-07 (user decision):** the user calibrates with a wooden 8×8 chess board (7×7 inner corners) instead of a printout. Both scripts take `--pattern COLSxROWS` (default `9x6`); the pattern is saved in the calibration JSON (`pattern_inner_corners`) and `check_board_distance.py` refuses a `--pattern` that differs from it. A square pattern can be reported turned by 90° between views: the intrinsics are unaffected, and `board_distance()` uses the mean of the two board sides with (fx+fy)/2 so the check doesn't depend on the orientation. Fallback if the wooden board isn't detected (low contrast between light and dark squares, glare): an A4-sheet reference method (`calibrate_from_reference.py`), **not written yet**; it is built only if the chess board fails.
   - **Result 2026-11-07:** the wooden 7×7 attempt failed (rms 1.883 px, fx 517.2, fy 509.6, 20 views: the folding board bent at the hinge, and one view was nearly edge-on). It was not saved; its 20 photos (`edge_calib/frames/2026-11-07_145404/`, gitignored, never in git) were deleted at the user's request because they showed the room and a person. Calibration then done with the default 9×6 checkerboard on a spare laptop screen (25.5 mm squares): **rms 0.133 px, fx 531.1, fy 530.6, cx 328.3, cy 241.1, 20 views** → `edge_calib/camera_0_640x480_2026-11-07.json` (frames `edge_calib/frames/2026-11-07_152625/`). **100 cm check passed twice: 103.2 cm and 103.6 cm** (+3.2 %, +3.6 %; `board_check_2026-11-07_153153.json`, `_153205.json`). The A4 fallback was not needed and stays unwritten.
4. **Camera setup note** `research/experiments/<date>_owncheck/SETUP.md` (used in M3): camera level (phone level app) and taped down at the end of a table; record camera height and table height.
5. **Physics prior** `edge_distance/priors.py`:
   - `pinhole_distance(box_h_px, real_h_m, fy)`, `pinhole_distance_w(box_w_px, real_w_m, fx)`.
   - `best_prior(...)`: choose the height-based estimate unless the box touches the top or bottom frame edge, then the width-based one.
   - Unit tests with hand-computed values (e.g. fy=600, 0.25 m, 150 px → 1.0 m).
6. **49-class training data, then pico-A training.**
   a. `edge_training/classes.py`: `EDGE_CLASSES`, these 49 names in this order (index = class id). Rule: all 80 COCO classes minus vehicles (bicycle, car, motorcycle, airplane, bus, train, truck, boat), street objects (traffic light, fire hydrant, stop sign, parking meter, bench), farm/wild animals (bird, horse, sheep, cow, elephant, bear, zebra, giraffe) and outdoor sports (frisbee, skis, snowboard, sports ball, kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket):
   person, cat, dog, backpack, umbrella, handbag, tie, suitcase, bottle, wine glass, cup, fork, knife, spoon, bowl, banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake, chair, couch, potted plant, bed, dining table, toilet, tv, laptop, mouse, remote, keyboard, cell phone, microwave, oven, toaster, sink, refrigerator, book, clock, vase, scissors, teddy bear, hair drier, toothbrush.
   A unit test asserts: exactly 49 names, no duplicates, and every name exists in the COCO category names read from the annotation JSON.
   b. `edge_training/build_coco_subset.py` (json + os only; no pandas):
   - **Train:** read the COCO 2014 train instances JSON (find its exact name in `data/raw/coco2014/annotations/`). Keep annotations whose category name is in `EDGE_CLASSES`, with `iscrowd == 0` and box width and height > 1 px. Keep images with ≥ 1 kept box. Write YOLO labels (class id, normalised cx cy w h, 6 decimals) to `data/yolo_coco2014_edge49/labels/train/`. Link images to `data/yolo_coco2014_edge49/images/train/` with `os.link`; fall back to copying only if linking fails, and report how many were copied.
   - **Val:** the same from `data/raw/coco2017/annotations/instances_val2017.json` + `data/raw/coco2017/val2017/` into `data/yolo_val2017_edge49/images/val` and `labels/val`. Include images without kept boxes as background images only if EXP-11's 15-class val set did (read its README / `val.txt` count: 5,000) and match that choice.
   - Assert that the train and val COCO image ids don't overlap.
   - Write `edge_training/build_report_<date>.json`: images and boxes per split and per class, skipped annotations by reason, annotation file paths and their SHA-256.
   - Refuse to write into a non-empty output folder unless `--force` (ask the user first).
   - Tests on a tiny fake annotation JSON.
     c. Copy `ultralytics/cfg/models/26/yolo26.yaml` (read it first) to `edge_training/pico_a.yaml`; set `scales: {n: [0.33, 0.125, 512]}` and `nc: 49`. `edge_training/make_data_yaml.py` writes `edge_training/pico_data.yaml` from `DATA_DIR`: `path` = data folder, `train: yolo_coco2014_edge49/images/train`, `val: yolo_val2017_edge49/images/val`, `names` from `EDGE_CLASSES`.
     d. `edge_training/train_pico.py` (arguments: epochs, imgsz=224, batch=64, workers=4, seed=0, `project=edge_training/runs`, `name=pico_a_49c_224_<date>`, `pretrained=False`). It prints params and GFLOPs first; they must be about 0.41–0.42 M and about 0.20 GFLOPs at 224, else stop and report.
     e. **Run a 1-epoch timing test** (`--epochs 1 --name timing`). The 49-class set has more images than the old 15-class set (46,688), so epochs take longer. Report the epoch time and the image count from the build report, and **ask the user** how many epochs fit in ≤ 6 h. Then start the full run in the background. If GPU memory fails, halve the batch.
     f. Record **D-24**: pico-A class set = `EDGE_CLASSES` (49), with the rule above and the measured size table (15 classes → 0.387 M, 49 → ≈0.415 M, 80 → 0.475 M params). The 15-class `data/yolo_dataset` and `data/yolo_val2017_15cls` stay for the phase-1 and EXP-11 comparisons.
7. Tests for config, priors, the class list, the subset builder and the data-yaml writer. Record EXP-12 (pico-A training) README with config and the build report; results come later.

**Acceptance:** calibration JSON saved with rms < 1 px and the 100 cm check within ±15 %; 49-class train/val data built with a build report and no id overlap; pico-A training running (or finished) with its log path; D-24 recorded; tests pass; commit `M1`.

---

## M2: Prepare NYU Depth V2 for the distance model (Day 2)

**Needs from the user:** approval to install `h5py` and `scipy` (the labelled `.mat` is MATLAB v7.3 = HDF5, read with `h5py`; `splits.mat` is MATLAB 5 format, read with `scipy.io.loadmat`). Pin the installed versions in `requirements.txt`.

**Already downloaded (2026-11-07, approved by the user) to `data/raw/nyu_depth_v2/`:**
- `nyu_depth_v2_labeled.mat`, expected 2,972,037,809 bytes, from `https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat`
- `splits.mat`, 2,626 bytes, from `https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat`
- `toolbox_nyu_depth_v2.zip`, 30,990 bytes, from `https://cs.nyu.edu/~fergus/datasets/toolbox_nyu_depth_v2.zip` (contains `camera_params.m`, `crop_image.m`, `get_instance_masks.m`, `README`)

If the `.mat` size differs, the download is incomplete: resume it with `curl -L -C - -o …` (ask the user first) and don't continue until the size matches.

**Steps**
1. **Verify and record the source.** Check the three file sizes; compute SHA-256 of each; extract the toolbox to `data/raw/nyu_depth_v2/toolbox/` (it's a download: read the `.m` files as text only, never run anything from it). Fetch the dataset page `https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html` and note in the dataset README what it says about `rawDepths` vs `depths` (units, projection to the RGB frame, filled vs raw) and about the 1,449 labelled images. Use only what the page and toolbox say; don't rely on memory.
2. **Read the `.mat` safely.** `edge_data/nyu_reader.py` opens it with `h5py` (read-only), prints every key with shape and dtype, and documents them. MATLAB v7.3 stores arrays transposed: confirm the axis order by checking that one image looks right (save one RGB and one depth preview PNG and ask the user to glance at them) before processing anything. Expected keys include `images`, `depths`, `rawDepths`, `labels`, `instances`, `names`, `scenes`, `sceneTypes`; confirm, don't assume. Class names come from `names` (check whether label ids are 1-based; label 0 = unlabelled).
3. **Camera.** Parse `fx_rgb`, `fy_rgb`, `cx_rgb`, `cy_rgb` (and the distortion values) from `toolbox/camera_params.m` as text; write `data/nyu_edge/camera.json` with the source file and its SHA-256. Never type these numbers by hand. Read `crop_image.m` and record the valid image region it uses; instances outside it are flagged.
4. **Splits.** Read `trainNdxs` / `testNdxs` from `splits.mat` (check 1-based indexing); assert 795 train + 654 test = 1,449 and no overlap. Validation = 15 % of the training images, chosen **by scene** (all images of a scene on one side), seed 0.
5. **Instances.** `edge_data/build_nyu_edge.py`, for every image:
   - Instances = unique (label, instance) pairs, following the logic in `get_instance_masks.m` (read it).
   - Per instance:
     - mask area in px, box `x1,y1,x2,y2` from the mask, touches-border flags (image edge or crop edge)
     - distance = median of `rawDepths` over the mask pixels with a valid reading (> 0), plus the valid fraction
     - class name, scene, split
   - Keep instances with mask area ≥ 100 px and valid fraction ≥ 0.5; record every excluded instance with its reason. Put both thresholds in `edge_config` (env-overridable).
   - Save each RGB image as `data/nyu_edge/images/<index>.png` (lossless) and write `data/nyu_edge/instances.csv`: `image_index, split, scene, class_name, instance_id, x1, y1, x2, y2, mask_area_px, distance_m, valid_frac, touches_left, touches_right, touches_top, touches_bottom, in_crop`.
6. **Class mapping.** Write `data/nyu_edge/nyu_to_edge49.csv`: each NYU class name → the matching `EDGE_CLASSES` name, or blank. Fill **exact** name matches automatically; list near matches (e.g. plurals like "books") separately and **ask the user** to approve each one. Never invent a mapping.
7. **Size table (no hand measuring).** From the **training split only**, using instances that don't touch any border: real height = box height × distance ÷ fy; real width = box width × distance ÷ fx. Per class: median height, median width, interquartile range, n. Keep classes with n ≥ 10 (env-overridable); others are "size unknown". Write `module3_edge/edge_data/class_sizes_nyu_v1.csv` (tracked in git, with the script and data version in a header comment).
8. **Report.** `research/experiments/<date>_nyu_edge_dataset/README.md` + `nyu_edge_report_<date>.json`:
   - instances per split and class (all, and the 49-class overlap)
   - distance histogram, and how many instances fall in 0.3–3 m
   - exclusions by reason
   - file sizes and hashes
   - what the dataset page says about the depth data (step 1)
   - caveats: one camera (Kinect), depth sensor noise, scenes from 2011–2012 US homes and offices
   - Record **D-25**: distance data = NYU Depth V2 (public, depth-camera distances, official split) + a 30-minute own-camera check, instead of recording 12 objects in two rooms (user direction, 2026-11-07: less manual work; public data is also reproducible).
9. Tests (numpy arrays only, no `.mat` needed): mask → box, border flags, median depth with invalid pixels, size calculation, scene-grouped split, mapping loader.

**Acceptance:** file sizes match; shapes and the preview images confirmed by the user; 795/654 split asserted; `instances.csv`, `camera.json`, `class_sizes_nyu_v1.csv` and the report written; mapping approved by the user; tests pass; commit `M2` (code, size table and report only; images stay in `data/`). Also report pico-A training progress.

---

## M3: Own-camera check (Day 3)

**Needs from the user:** about 30 minutes. 4 everyday objects whose types are in `EDGE_CLASSES` **and** have a size in `class_sizes_nyu_v1.csv` (check the table from M2 first and tell the user which types qualify; e.g. bottle, cup, book, laptop if present). **Chosen 2026-11-08: bottle, cup, book, remote** (laptop and cell phone have no NYU size)., a tape measure, a table, the calibrated laptop camera from M1. *(Optional, 2 minutes: measure each object's height and width with a ruler; this lets M5 compare "typical size" with "exact size".)*

**Steps**
1. `edge_data/make_schedule.py` writes `data/edge_dataset/owncheck/schedule.csv`: 4 objects × 7 distances (0.30, 0.40, 0.50, 0.75, 1.00, 1.50, 2.00 m; **0.30 and 0.40 added 2026-11-08, user decision**, because NYU has no instance closer than 0.72 m, so within reach ≤ 0.45 m can only be tested here; `OWNCHECK_DISTANCES_M`), object centred in the image, upright = 28 rows, plus 5 `empty` rows (no object). Columns: `placement_id, object_id, class_name, distance_m, done`. One object at a time, nearest to farthest.
2. `edge_data/record_placements.py --session <name>` (the user runs it):
   - Opens the camera at the calibrated resolution (refuse if it differs from the calibration JSON), shows the live view with a centre line and the next schedule row in large text.
   - Keys: **SPACE** = record 2 s and save every 3rd frame (~10 JPEGs) to `data/edge_dataset/owncheck/<session>/<placement_id>/`; **R** = redo the last placement; **S** = skip; **Q** = save and quit. Resumes at the first not-done row.
   - Appends to `data/edge_dataset/owncheck/placements.csv`: schedule columns plus `session, camera_height_m, surface_height_m, n_frames, timestamp, calib_file, notes` (per-session values asked once at start).
   - Separate the logic from the window so it can be tested with a fake camera.
   - **Added 2026-11-08 (user):** a live YOLO26n box for the target (CPU) and a red warning when it touches the image edge (object cut off or out of view at 0.30 m on the fixed-focus webcam); the user moves the object until it goes away. Recorded per attempt as `edge_warning`. R makes a new attempt (`<placement>/a<k>/`); the latest attempt counts.
3. `PROTOCOL.md` in `research/experiments/<date>_owncheck/`: camera level (phone level app), taped down; distance = horizontal tape distance from the point under the camera lens to the object's **centre**.
4. The user records the 33 placements (28 + 5 empty).
5. `edge_data/autolabel.py`: YOLO26n at 640, conf ≥ 0.10, highest-confidence box of the target class per frame → `labels.csv` (`frame_path, placement_id, x1, y1, x2, y2, conf, box_source, status`). Empty placements: any detection is recorded as a false positive.
6. `edge_data/review_boxes.py`: the user checks frame 1 of each of the 28 object placements (**A** accept, **D** redraw with `cv2.selectROI`, **X** unusable), written to a new `labels_reviewed.csv` (never edit `labels.csv` in place).
7. If the user measured the objects, write `edge_data/objects.csv` (`object_id, class_name, height_m, width_m, depth_m, description`), filled only from the user's numbers.
8. Tests: schedule counts, recorder logic with a fake camera, autolabel selection with fake detections.

**Amended 2026-11-09 (after S1, user accepted the deviations):** step 5 picks the target-class box nearest the image centre column (not the highest-confidence one), ignores `person`, and excludes real objects (side-table cup) from the empty-placement false alarms; 0.30 m reported separately. Details: `research/experiments/2026-11-07_owncheck/README.md`.

**Acceptance:** 33 placements recorded (or skips listed); labels written and the 28 frame-1 boxes reviewed; commit `M3` (code + protocol only).

---

## M4: Freeze the data, dataset report, distance features (Day 4)

**Steps**
1. `edge_data/freeze_datasets.py` writes manifests (counts per split/class/distance band, SHA-256 of every CSV, camera files, date, git commit):
   - `data/nyu_edge/manifest.json`: dataset version **`NYU-Edge v1`**. **Before freezing, apply D-26** (user decision 2026-11-08): drop the 82 instances at exactly 10.0 m (clipped `maxDepth`) and every instance with distance > 5.0 m (`NYU_MAX_DISTANCE_M`, env-overridable); list each dropped instance with its reason (`distance_eq_max_depth`, `distance_gt_max`) next to the M2 exclusions.
   - `data/edge_dataset/owncheck/manifest.json`: dataset version **`OwnCheck v1`**
   - **Never change a frozen version; a fix creates v2.**
2. Dataset README updates for both (counts, exclusions, review fraction, known issues). Add **EXP-13** (data for the distance model) and a LOG entry.
3. `edge_distance/features.py` (used in M5), per box, using the camera file, the size table and the box:
   - normalised `cx, cy, w, h`; aspect ratio `w/h`; log box area
   - flags for touching the left/right/top/bottom image edge
   - `log(prior_h)`, `log(prior_w)` (from `priors.py`, M1)
   - detector confidence (1.0 for ground-truth outlines)
   - class sizes (median h, w from the size table), not one-hot, so unseen classes can still get a distance; a flag when the size is unknown
   - Unit tests.
4. Use the spare time to check the pico-A training (curves, val mAP so far) and report it.

**Acceptance:** both manifests written; EXP-13 recorded; `features.py` with tests; commit `M4`.

---

## M5: Distance model and baselines (Day 5)

**Steps**

1. Use `edge_distance/features.py` from M4.
2. Baselines in `edge_distance/baselines.py`:
   - **B0 area rule** (phase 1): within reach if area ≥ 0.22 (or the D-20 per-target values). For distance, fit a per-class monotone mapping area → distance on the NYU training split (isotonic or log-linear in numpy); classes with too few instances use one shared mapping.
   - **B1 pinhole height:** `prior_h`.
   - **B2 pinhole best:** `best_prior`.
3. `edge_distance/model.py`: an MLP (torch), `in → 32 → 32 → 1`, ReLU, output = log correction; `distance = best_prior × exp(output)`. Print and save the parameter count.
4. `edge_distance/train_distance.py`:
   - Loss: L1 on log distance. Adam lr 1e-3, weight decay 1e-4, ≤ 300 epochs, early stopping on val, seed 0.
   - Save `edge_distance/runs/<date>/model.pt` + `config.json`.
   - Train on the NYU training split (boxes from the hand-drawn outlines), select on the scene-grouped validation part. Also train a variant with box jitter (random ±10 % on each box edge) so the model is used to looser detector boxes; report both.
   - **Close-range guard (user decision 2026-11-08).** NYU has no training instance closer than about 0.72 m (M2), so the learned correction must not be trusted below that. Add `CLOSE_RANGE_GUARD_M` (default = the smallest NYU-Edge v1 training distance, about 0.75 m; env-overridable) to `edge_config`: when the prior `best_prior` is below it, use the prior alone, or blend linearly from the prior (at and below a lower bound) to the model (at the guard); implement both modes and test them. In step 5 evaluate ours **with and without the guard** on all three test sets, **per distance band** (at least < 0.45, 0.45–0.75, 0.75–1.25, 1.25–2, 2–5 m). State the limitation (no close-range training data; guard behaviour measured only on OwnCheck's 0.30–0.75 m placements) in EXP-14 and `claims_and_limitations.md`.
5. `edge_distance/eval_distance.py`, for B0, B1, B2 and ours, on three test sets: (i) NYU test split with outline boxes; (ii) NYU test split with YOLO26n boxes (640 px, matched to outlines at IoU ≥ 0.5, 49-class overlap only); (iii) the OwnCheck v1 frames with the reviewed boxes and the own camera's calibration. Report:
   - MAE (m), median absolute error, AbsRel, RMSE, δ<1.25
   - **within-reach** precision/recall/F1 (true distance ≤ 0.45 m)
   - bucket accuracy (the spoken buckets)
   - all of the above per distance and per class
   - Write a dated CSV + JSON to the experiment folder.
6. Generalisation checks:
   - (a) **leave-one-class-out** on NYU: for each 49-class-overlap class with ≥ 30 training instances, train without that class and test on its test instances, so the model is shown working on object types it never saw;
   - (b) only if the user measured the 4 own-check objects in M3: "typical size" (NYU table) vs "exact size" for the prior on OwnCheck (report both).
7. _(Optional, ask first: download ~100 MB + installs `transformers`.)_ Depth Anything V2 metric-indoor small as an upper reference.
8. **EXP-14** README: script, config, dataset versions (NYU-Edge v1, OwnCheck v1), metrics, conclusion, caveats (NYU: one Kinect camera, depth sensor noise, scene types, nothing closer than 0.72 m; OwnCheck: 4 objects, 7 distances, one room; n per bucket). Add claims C25+ only for measured results. Add a **D-29** draft: arrival by distance replaces D-07/D-20 (final once M9 confirms).

**Acceptance:** all four methods evaluated on the same test rows; results file saved; ours is better than B2 on MAE **or** the report says plainly that it isn't; tests pass; commit `M5`.

---

## M6: Four-model detector comparison (Day 6)

**Needs from the user:** approval to download the torchvision weights (SSDLite 13 MB, Faster R-CNN R50-FPN v2 167 MB, optional MobileNet-320 Faster R-CNN 74 MB). Set `OFFLINE_MODE=false` only for that download, with `TORCH_HOME=module2_vision/weights/torch`.

**Steps**

1. `edge_detectors/`: wrappers that all return the detection dict in the **49-class space** (`EDGE_CLASSES`):
   - `UltralyticsDetector(path, imgsz)` for pico-A, YOLO26n, YOLOv8n and phase-1 `best.pt` (drop classes outside the 49; map names exactly). `best.pt` knows only 15 classes, so it is evaluated on the 15-class set only.
   - `TorchvisionDetector(name)` for SSDLite320 and Faster R-CNN: load from `weights.meta["categories"]`, keep only the 49 names, and **assert all 49 are found** (stop and report any missing name; don't guess a mapping).
   - Same score threshold for mAP (0.001) and the same max detections (300) for all.
2. `edge_bench/evaluate_detectors.py`:
   - **One evaluator for every model:** read YOLO-format labels from `data/yolo_val2017_edge49` (main table, all models except `best.pt`) and from `data/yolo_val2017_15cls` (15-class table, all models including `best.pt`), match with `ultralytics.utils.metrics.box_iou`, compute AP with `ap_per_class` (read the signature first) → mAP50, mAP50-95 per class and overall, plus recall and precision at confidence 0.25 (the app's operating point).
   - **Cross-check:** YOLOv8n stock at 640 must match EXP-11 (mAP50 0.496) within ±0.01. If not, fix the evaluator before reporting anything.
3. Models × input sizes:
   - pico-A at 224, 320
   - YOLO26n at 224, 320, 640
   - YOLOv8n at 640
   - phase-1 `best.pt` at 640
   - SSDLite320 at 320 (native)
   - Faster R-CNN R50-FPN v2 at its default size
   - optional: Faster R-CNN MobileNet-320
4. `edge_bench/profile_models.py`, same method for all:
   - params; FLOPs via `torch.utils.flop_counter.FlopCounterMode` at the evaluated input size (report GFLOPs = FLOPs/1e9 and state that convention)
   - fp32 file size
   - CPU latency with `torch.set_num_threads(1)`, batch 1, 10 warm-up runs, median of 50, model forward only and also end-to-end with pre- and post-processing
   - GPU latency the same way
   - Record package versions.
5. **Distance data:** run every detector on the NYU test images: detection rate per class × distance band at conf 0.25 (49-class overlap instances, matched at IoU ≥ 0.5). Then **feed each detector's matched boxes into the M5 distance model** and report distance MAE per detector. Repeat both on the OwnCheck v1 frames.
6. `edge_bench/plot_tradeoff.py`: scatter of GFLOPs (log x) vs mAP50-95 (y), point size = params, labels per model/size. Plus a detection-rate-vs-distance chart.
7. **EXP-15** README with all tables and caveats:
   - training data differs (COCO 2017 train, 118 K images, 80 classes vs our COCO 2014 train subset, 49 classes, from scratch)
   - Faster R-CNN is a reference, not deployable
   - val2017 is the stock models' standard validation set
8. Draft **D-30** (default detector for the edge profile): the smallest model whose NYU-test detection rate for instances at ≤ 2 m (49-class overlap) is within 10 points of YOLO26n at 320, and that also finds all 4 own-check objects at ≤ 2 m. If none qualifies, YOLO26n at 320. The user confirms.

**Acceptance:** one comparison table with every model × size; the EXP-11 cross-check passes; plots saved; commit `M6`.

---

## M7: Chip-fit report (Day 7)

**Amended 2026-11-12 (D-31, user):** one board only, the Grove Vision AI V2. The int8 path is TFLite (onnx2tf) + Vela (`.venv-chip`), not onnxruntime QDQ; budgets are Vela's SRAM/flash/latency against D-31. YOLOE and SSDLite exports skipped (not chip candidates). Done: EXP-16.

**Needs from the user:** approval to install `onnx` and `onnxslim` (versions shown by `pip index versions` or by Ultralytics' requirement message; pin the exact versions in `requirements.txt`).

**Steps**

1. `edge_export/export_onnx.py`:
   - Ultralytics models via `model.export(format="onnx", imgsz=…, simplify=True)`. Inspect and record the output shape (YOLO26 may export end-to-end; check, don't assume).
   - SSDLite via `torch.onnx.export` _(optional: skip and say so if its post-processing ops fail)_.
   - The distance MLP via `torch.onnx.export`.
   - YOLOE-26s with a fixed list (`watch`, `bunch of keys`, `glasses`, `wallet`): `set_classes` + export at 320; then verify it runs in onnxruntime **without** `mobileclip2_b.ts` and matches PyTorch on 20 NYU training images (max box IoU difference and confidence difference reported).
2. `edge_export/quantize_int8.py`: `onnxruntime.quantization.quantize_static`, QDQ format, per-channel. A calibration reader feeds **200 NYU training-split images** (never test images), preprocessed exactly as the model expects.
3. Accuracy after int8:
   - Ultralytics ONNX fp32/int8 via `YOLO("<file>.onnx").val(data=…, imgsz=…)` on `yolo_val2017_edge49`; check the fp32 ONNX matches PyTorch within ±0.01 mAP50 first.
   - NYU-test detection rate at 0.25 (49-class overlap) for fp32 vs int8.
   - Distance MLP fp32 vs int8 MAE.
4. `edge_export/chip_fit_report.py` → `research/experiments/<date>_chip_fit/chip_fit_<date>.md` + CSV. Per model:
   - int8 file size, params, GFLOPs
   - largest intermediate tensor (from ONNX shape inference) in int8 bytes, labelled "lower bound of working memory"
   - single-thread CPU latency (onnxruntime `intra_op_num_threads=1`)
   - accuracy drop from int8
   - a fits / doesn't-fit column against board budgets **taken only from official datasheets fetched in this session (cite the URLs) or given by the user**: ESP32-S3, ESP32-P4, Grove Vision AI V2 (Himax HX6538), STM32H7
   - Any FPS projection is labelled "estimate" with its formula.
5. **EXP-16** README; LOG.

**Acceptance:** int8 files for at least pico-A, YOLO26n and the distance MLP; accuracy before/after int8 measured; report with cited board budgets; commit `M7`.

---

## M7b: Run 4, detector from pretrained weights (added 2026-11-14, D-31 plan; EXP-19)

**Why:** M6/M7 showed YOLO26n fits the Grove V2 (Vela est. 114 ms) and pico-A from scratch lags it by ~14 points at ≤ 2 m. The novelty is the distance part, not the detector (related_work_2026-11-12.md), so the detector starts from pretrained weights.

**Code (written 2026-11-14, user: "write all code first, no training"):** `edge_training/train_run4.py`
- `finetune` (run 4a): stock YOLO26n (COCO-80) → 49 classes, run-3 data, imgsz 320, patience 50.
- `distill` (run 4b): pico-A r3 config from scratch, Ultralytics feature distillation (`distill_model=<4a best.pt>`, `dis` 6.0); the teacher must know the 49 classes.
- `--dry-run` runs every check without training. Tests: `tests/test_train_run4.py`.

**Steps (each run needs the user's OK):** 1-epoch timing test → 4a → M6 evaluator + M7 export on 4a → 4b → same. EXP-19 README with both, vs run 3.

**Acceptance:** 4a and 4b evaluated with the M6 scripts (val2017-49, NYU ≤ 2 m, OwnCheck) and the M7 board path (int8, Vela); D-30 decided with the user.

---

## M7c: Feature-aware distance head (added 2026-11-14; EXP-20; the paper's main model)

**Idea:** the M5 correction sees only box geometry. The head adds the detector's own image evidence: the stride-8 and stride-16 neck maps average-pooled inside the box (pico-A r3: 32 + 64 values), projected to 16 values and joined with the 17 box features → MLP → log correction of the pinhole prior (same loss, rules and guard as M5). The detector stays frozen, so detection is unchanged. On the board the detector exports the two maps as extra int8 outputs; the M55 pools them; the head is a second tiny NPU model.

**Code (written 2026-11-14):** `edge_distance/detector_features.py` (hooks + box pooling), `build_feature_cache.py` (inference over NYU-Edge v1 + OwnCheck v1), `feature_head.py` (model, trainer), `train_feature_head.py`, `eval_feature_head.py` (M5 vs head, same rows/metrics → `research/experiments/2026-11-14_distance_head/`); `edge_export/export_models.py --with-features --feature-head … --features …`. Tests: `tests/test_feature_head.py` (incl. firmware pooling on the exported ONNX maps = training features).

**Steps:** build the cache with the chosen detector (after M7b, run-4 model; can be pico-A r3 first) → train (CPU, ask first) → evaluate → export + Vela → EXP-20 README; claims only from the eval files.

**Acceptance:** M5 vs head on NYU test-49 and OwnCheck with the same metrics; int8 head on the board path; EXP-20 README.

---

## M8: Plug it into the assistant (Day 8)

**Code written 2026-11-14 (`0f6db39`), not run live.** Entry point `module3_edge/edge_runtime/edge_assistant.py`; clips need `edge_voice/render_clips.py` (Hindi after review). Spoken text in the unsupported log = the recognised target (module2's helper does not return the transcript).

**Steps**

1. Read `module2_vision/assistant.py`, `navigation/navigation_controller.py`, `guidance/spatial_locator.py` and `guidance/phrases.py` fully before changing anything.
2. `module2_vision/guidance/spatial_locator.py`: add an optional last field `distance_m: float | None = None` to `SpatialLocation` (default `None`, so existing code and tests keep working). Add tests.
3. `edge_runtime/distance_locator.py`: `DistanceLocator` with the same public methods as `SpatialLocator` (`locate`, `format_guidance`). Zones are unchanged. `distance_m` comes from the M5 model. `is_reached = distance_m ≤ REACH_DISTANCE_M`. Spoken bucket with hysteresis. `NavigationController` accepts it through its existing `locator=` argument; its 5-frame confirmation stays.
4. `module2_vision/guidance/phrases.py`: add fragment keys for the distance buckets, "within reach", "distance unknown" and "can't search for this yet" in `en` and `hi`, plus English and Hindi object names for all 49 `EDGE_CLASSES` and the YOLOE extras (keys, watch, glasses, wallet) not already in the table. **Draft the Hindi and have the user (native speaker) approve it before rendering.** Don't change existing keys.
5. `edge_runtime/messages.py`: `GuidanceEvent` dataclass `{obj, zone, dist_m, bucket, conf, state, t}`, with `to_json()` (keep it under 100 bytes) and `from_json()`. The device side produces events; the speaker side consumes them through an in-process queue. Log events to `edge_runtime/logs/events_<date>.jsonl` (gitignored).
6. `edge_voice/render_clips.py`: render every fragment (object names for all supported targets, 5 directions, distance buckets, status messages: not seen, lost, timeout, unsupported, within reach) per language with the Windows voice to `module3_edge/edge_voice/clips/<lang>/<key>.wav` (16 kHz mono). Read `module1_audio/audio_feedback/tts_speaker.py` to reuse its voice selection (SAPI `SpFileStream`; verify the comtypes API). Write `clips_manifest.json` (key, text, voice, duration). Report the total size.
7. `edge_voice/clip_player.py`: the same `speak(text_or_keys, priority)` / `clear()` interface the controller uses on `TTSSpeaker` (read it); plays fragments in order with ≤ 150 ms gaps; keeps the existing priority and cooldown rules.
8. `edge_runtime/edge_assistant.py`, the entry point, `--profile edge|laptop`:
   - **edge:** M6/M7 default detector at `EDGE_IMGSZ` (ONNX int8 if `--int8`, otherwise PyTorch), DistanceLocator, ClipPlayer.
   - **laptop:** phase-1 behaviour.
   - Speech input reuses Module 1's pipeline exactly as `module2_vision/assistant.py` does (import, don't copy).
   - Flags: `--target`, `--no-obstacles`, `--scenario`, `--camera`.
   - The session latency log adds `profile, detector, imgsz, int8, distance_model, detector_path` columns. If the columns change, write a new file (existing behaviour of `session_log.py`).
   - **Target outside the 49 classes:** with `--profile edge` on the laptop, fall back to YOLOE through `prepare_target_detector` (as phase 1 does) and log `detector_path=open-vocab-laptop-only`. If the target has no entry in `class_sizes_nyu_v1.csv`, `DistanceLocator` returns `distance_m=None` and guidance is direction only (no distance spoken; arrival falls back to the phase-1 area rule for that session, logged). With `--strict-edge` (simulating the chip), a target outside the 49 classes gets the "can't search for this yet" message and the session ends. Every unsupported request is appended to `edge_runtime/logs/unsupported_requests.csv` (date, spoken text, normalised target).
9. Tests: DistanceLocator, bucket hysteresis, event JSON round trip, clip player ordering (fake audio), an assistant smoke test with fake camera and detector, fallback to YOLOE, the distance-unknown path, strict-edge rejection, the unsupported-request log row.

**Acceptance:** `edge_assistant.py --profile edge --target bottle --no-obstacles` runs on the laptop with live camera and speaks direction + distance from clips (user confirms by ear); all test suites pass; commit `M8`.

---

## M9: End-to-end sessions and blindfolded pilot (Day 9)

**Needs from the user:** a room with a table; 4–6 volunteers; a stopwatch or phone; a helper to observe. Ask the user whether the institute requires approval for a blindfolded pilot with classmates; if yes, stop until they have it.

**Steps**

1. **Scripted sessions (EXP-17), edge profile, network off** (Airplane mode; `Test-NetConnection 8.8.8.8 -Port 53 -InformationLevel Quiet` prints `False`): 6 objects (bottle, cup, phone, book, keys, watch on the table) × English/Hindi = 12 sessions, one attempt each, starting distance 2 m.
   - Logged automatically: per-stage timings and finish reason.
   - `observations.csv`: what was said, what was heard, guidance OK, finish, distance at arrival (tape-measured by the helper).
2. **Pilot (EXP-18).** `pilot/make_pilot_sheet.py` generates, per participant (P01…), a counterbalanced order (A-B-B-A) and random object positions (object, distance 0.75–2.5 m, side) from seed = participant number.
   - **Condition A:** edge profile with the area arrival rule and no spoken distance (`--no-distance-speech --arrival area`). **Condition B:** full distance guidance. Add those two flags in M8 if missing.
   - Measured: time from "speak now" to first touch, success within 60 s, number of wrong reaches (observer count), rating 1–5 ("how easy was it to find").
   - Store `pilot_results.csv` with participant IDs only (no names). Simple consent sheet text in the README.
3. Analysis script: per-condition median time, success rate, wrong reaches, paired differences per participant, and Wilcoxon signed-rank only if n ≥ 6 (implement it or use `scipy` if installed; check first, and ask before installing). Otherwise report descriptive numbers only.
4. READMEs for EXP-17 and EXP-18; finalise **D-29** (distance arrival) based on the results; add claims labelled "pilot, blindfolded sighted participants".

**Acceptance:** 12 sessions logged; pilot data for every participant who took part; analysis files saved; commit `M9`.

---

## M10: Research record, tables, figures, mentor summary (Day 10)

**Scripts written 2026-11-14:** `research/results/scripts/generate_phase2_tables.py`, `generate_phase2_figures.py`, `check_numbers.py`; `paper_notes/MENTOR_SUMMARY_TEMPLATE.md`.

**Steps**

1. `research/results/scripts/generate_phase2_tables.py` (writes only new files `table_12…`; `--out` for check runs) reads the frozen experiment files and writes:
   - detector comparison
   - distance results (overall, per bucket, per class, leave-one-object-out)
   - chip fit
   - end-to-end sessions
   - pilot
2. `generate_phase2_figures.py`:
   - size–accuracy scatter
   - distance error vs true distance (box plot per bucket, the 4 methods side by side)
   - per-class distance error
   - int8 accuracy drop
   - pilot time-to-find (paired lines)
   - new architecture diagram
   - 300 dpi, into `research/figures/` with new numbers (`fig_15`+).
3. Update `results/MANIFEST.md` (figure/table → script, inputs, caveats); `claims_and_limitations.md` (new claims C25+ only from files; add limitations: distance trained and tested on NYU's Kinect camera and scenes, own-camera check only 4 objects × 5 distances, blindfolded pilot, no real chip, speech still on GPU); `outline.md` rewritten for the phase-2 paper (title proposal, contributions, sections, which EXP feeds which section); `todo.md`; `research/README.md` index; `REPRODUCIBILITY.md` (phase-2 commands).
4. Root `README.md` and `module3_edge/README.md`: what phase 2 is, how to run each step, results table with links. `CLAUDE.md`: new commands and test counts.
5. `research/paper_notes/MENTOR_SUMMARY_<date>.md` (one page): what changed and why (his feedback → our answer), the 3 key results with numbers and file paths, the chip-fit table, what's not done, and the request for a microcontroller board, naming the boards the chip-fit report shows our models fit.
6. Final checks:
   - both old suites + the module3 suite pass
   - every number in the README and mentor summary appears in a result file (grep)
   - `git status` clean
   - commit `M10`
   - **ask** before pushing or merging into `main`.

**Acceptance:** tables and figures regenerate from scripts; the mentor summary cites only measured results; everything committed on `feature/tinyreach`.

---

## Appendix A: metric definitions

- **MAE** = mean |d̂ − d|; **AbsRel** = mean |d̂ − d| / d; **RMSE** = sqrt(mean (d̂ − d)²); **δ<1.25** = share with max(d̂/d, d/d̂) < 1.25.
- **Within-reach F1:** positive = true distance ≤ 0.45 m; prediction positive = d̂ ≤ 0.45 m.
- **Bucket accuracy:** spoken bucket of d̂ equals the bucket of d (no hysteresis in offline evaluation).
- **Detection rate at distance:** NYU: share of ground-truth instances in a distance band matched by a detection of the same class (IoU ≥ 0.5, conf ≥ 0.25). OwnCheck: share of a placement's frames with a target box at conf ≥ 0.25.
- **mAP50 / mAP50-95:** COCO-style AP averaged over the evaluated class set (49 `EDGE_CLASSES` for the main table, 15 for the phase-1 table), IoU 0.5 and 0.5:0.95, from one shared evaluator.

## Appendix B: what must never be claimed (phase 2)

On-chip speed or power (no board yet); benefit for blind users (pilot only, blindfolded sighted people); speech on a chip; detecting objects outside the 49 classes on a chip; distance accuracy beyond NYU Depth V2's camera and scenes and the 4-object own-camera check; "first".
