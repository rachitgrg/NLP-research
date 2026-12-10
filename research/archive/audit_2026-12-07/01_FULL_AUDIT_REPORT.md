# Complete Independent Research Project Audit Report (`TinyReach` / `d:\NLP-Research`)

**Audit Date:** 2026-12-07 (Pre-Remediation Baseline)  
**Repository:** `d:\NLP-Research` (Branch: `feature/tinyreach`)  
**Auditor Scope:** Zero-assumption, end-to-end technical, scientific, statistical, reproducibility, bibliographic, documentation, and ethics audit across `module1_audio/`, `module2_vision/`, `module3_edge/`, `data/`, `research/`, and the Overleaf manuscript (`research/paper/2026-12_tinyreach_v2/main.tex`).

---

## 1. Executive Summary & Overall Publication Readiness Verdict

### Pre-Remediation Verdict: **AMBER (Strong Technical Core; Major-Revision Risk Until Code/Manuscript/Documentation Gaps Are Resolved)**

The project (`TinyReach`) exhibits unusually high scientific discipline for a student/early-stage systems repository: clean `no_network` offline enforcement, zero-overlap COCO and scene-disjoint NYU Depth V2 data splits, frozen versioned dataset manifests with SHA-256 digests (`research/results/PROVENANCE_2026-12-07.json`), explicit failure-attribution rigor checks (`research/experiments/2026-12-07_rigor_verification/`), and candid reporting of negative/null outcomes (e.g., Phase-1 15-class fine-tuning losing to stock YOLOv8n across all 15 classes in `EXP-11`; unguarded MLPs never predicting within-reach `< 0.75 m` distances on own camera; linear probe exposing `70.8%` category separability in frozen neck features).

However, an external reviewer inspecting both the manuscript (`main.tex`) and the executable codebase would currently flag **serious paper–code contradictions, incomplete reproducibility/default wiring, missing human disclosures, and hardware-simulation overclaiming risks**:

1. **Runtime Defaults Contradict Paper & Decision Records (`P1`):** `research/paper/2026-12_tinyreach_v2/main.tex` (Section V-E) and `research/decisions.md` (`D-29`, `D-30`) state that runtime defaults were aligned to `r4a` + `EXP-20` feature head, whereas `module3_edge/edge_config/config.py:72` still defaults `EDGE_DETECTOR = "yolo26n"` and `module3_edge/edge_runtime/edge_assistant.py:334` still defaults `--distance-model` to `"m5"`. `EXP-17` only ran `r4a + feature` because `run_exp17.py` overrode CLI flags. Moreover, `FeatureDistance` (`module3_edge/edge_runtime/distance_estimator.py:94-119`) executes live laptop PyTorch `fp32` via a second forward pass (`DetectorFeatures`) rather than the exported `int8` Vela board path.
2. **No Physical Microcontroller Silicon Measurement (`P0` Structural Bound — Category C):** Every Grove Vision AI V2 (`HX6538` / `Ethos-U55-64`) latency (`53.5 ms` `pico_r3`, `112.9 ms` / `112.8 ms` `r4a`, `0.061 ms` feature head) and memory number is a Arm Vela `5.2.0` compile-time compiler simulation or PC `ai_edge_litert` int8 emulation. Cortex-M55 capture, bilinear letterboxing, raw logit thresholding (`82,320` checks), NMS, and stride-8/16 box mean-pooling (`120.0 KiB` buffer) remain **unmeasured on physical hardware**, and `64`-MAC / `2,432 KiB` SRAM specs derive from secondary wiki/guide sources rather than a primary Himax silicon datasheet (`2026-11-12_chip_fit/README.md:78-79`). Framing in `main.tex` is generally careful ("compiler simulation", "compile feasibility"), though overclaiming hardware deployment in casual reading must be avoided.
3. **Unresolved Submission Placeholders & Data/Manuscript Discrepancies (`P1`/`P2`):** `main.tex:398-406` contains four unresolved `\emph{[...]}` / `% [M9 USER INPUT REQUIRED]` placeholders in `Statements and Declarations` (human consent details, CRediT roles, AI disclosure, weight-release URL). Several smaller numerical/terminology mismatches exist: `table_15_sessions_exp17.md` & `generate_phase2_tables.py:207` mislabel hand-approximated `EXP-17` arrival distances as `"Median tape distance at arrival m"`; `main.tex` calls Vela's memory mode `Shared_Sram` when scripts/manifests actually invoke `My_Mem_Mode_Parent`; Table III prints `---` for `M5` Flash when `2.4 KiB` (`2.375 KiB`) was recorded in `export_manifest_2026-11-12_170135.json:632`; Table IV mixes seed-0-only CI (`[0.520, 0.567]` on `M5 3s`) with 3-seed union envelopes (`[0.517, 0.567]` missing) without defining union notation; `table_12_detectors_exp15.md` cites superseded ep-180 `010843.json`.
4. **Severe Documentation Drift Across Submodules (`P1`/`P2`):** `module2_vision/README.md` is still titled `# Module 3` with stale defaults and outdated milestones; `module1_audio/README.md` omits `EXP-08` and `edge_voice` integration; `module3_edge/README.md` only describes Phase-2 up to `M7` (`pico_r3`) and omits `EXP-17/19/20`; `EXP-20 README.md:3` states `nyu_test_r4a n=906` (superseded ep-180) vs `n=900` on line 59.
5. **Minor Runtime/NLP Bugs (`P2`):** `edge_assistant.py:255` gates reply language on Windows SAPI `voice_languages()` even when `--speech clips` plays pre-rendered WAVs; `target_normalizer.py` lacks `"cellphone": "cell phone"` alias (causing `EXP-17` `S03` to misroute to open-vocab `YOLOE-26s` with `no audio`); `query_parser.py:48-52` retains color/size/position words as `main_object` when no non-attribute noun exists, and uses substring matching (`"about"`, `"color"`) in `get_intent`; `edge_assistant.py` never logs `StageTimer` ASR/load timings into `session_latency_*.csv`.

*(All repository `pytest` suites currently pass on baseline: `module1_audio`: `74 passed`; `module2_vision/tests`: `212 passed`; `module3_edge`: `210 passed`, and `check_numbers.py --check-ratios` reports `0` ungrounded numbers.)*

---

## 2. Independent Project Reconstruction & End-to-End Pipeline Map

### Reality Check vs. Tentative Context
Contrary to the tentative prompt assumption ("multimodal audio-visual grounding for real-time assistive navigation"), independent inspection proves **TinyReach does NOT perform audio-visual referring-expression grounding**:
- Visual detection matches only a **spoken/normalized noun class name** (` bottle`, `cup`, `cell phone`, etc.).
- Attributes extracted by `module1_audio/nlp/query_parser.py` (`color`, `size`, `position`, e.g., `"black"`, `"left"`) are explicitly logged as `"preserved for M4+"` and **discarded prior to detection** (`research/decisions.md` `D-08`; `research/paper_notes/claims_and_limitations.md`).
- Stage-1 RefCOCO CSVs were removed in `D-23` after auditing revealed `267,568` was a 2x double-count of `133,784` unique expressions.

Instead, **TinyReach** is an **offline bilingual (English + Hindi) indoor object-finding prototype** built in two architectural phases:
- **Phase 1 (Offline Laptop Assistive App):** `module1_audio` + `module2_vision` — `faster-whisper` (`large-v3`, `task="translate"`, CUDA `int8_float16`) + `spaCy` (`en_core_web_sm`) rule parser + hybrid `YOLOv8n`/`YOLOE-26s` + pixel-area arrival (`>= 22%`) + Windows SAPI/OneCore TTS (`D-01`–`D-21`).
- **Phase 2 (`TinyReach` MCU-Budgeted Edge Pipeline):** `module3_edge` — 49-class indoor YOLO26 detectors (`pico_r3` scratch `635,341` params; `r4a` fine-tuned 200-ep `2,384,391` params) + Arm Ethos-U55-64 NPU (`256x320` int8 Vela `5.2.0` compile path) + physics-anchored monocular box distance estimators (`M5` geometry MLP `1,665` params; `EXP-20` neck-feature residual head `3,729`/`5,265` params) + `< 0.75 m` pinhole guard + pre-rendered `16 kHz` WAV clip player (`82` EN + `82` HI clips) + `< 100 B` `GuidanceEvent` bus (`D-22`–`D-31`).

### Repository Directory Architecture Map

| Directory | Actual Implemented Purpose | Key Entry Points / Modules | Verified Status |
|---|---|---|---|
| `module1_audio/` | Offline bilingual ASR (`faster-whisper`), rule-based NLP keyword/target extraction (`spaCy`), Windows SAPI/pyttsx3 TTS (`en`/`hi`), `EXP-08` ASR eval (`120` WAVs). | `whisper_stt.py`, `query_parser.py`, `tts_speaker.py`, `multilingual_benchmark.py` | Functional (`74` tests pass). Two NLP edge bugs found (`query_parser.py`). |
| `module2_vision/` | Phase-1 live camera loop, detector wrappers (`YOLODetector`, `OpenVocabDetector` `YOLOE-26s`), `TargetNormalizer`, `TargetMatcher`, `TargetTracker`, `SpatialLocator`, `ObstacleDetector`, FSM `NavigationController`, `session_log.py`. | `main.py`, `assistant.py`, `navigation_controller.py`, `target_normalizer.py`, `guidance/phrases.py` | Functional (`212` tests pass). Still contains Phase-1 `# Module 3` docs & `pandas`-gated `training/train.py`. |
| `module3_edge/` | Phase-2 edge pipeline: config (`edge_config`), calibration (`edge_calib`), `NYU-Edge v1` & `OwnCheck v1` builders (`edge_data`), `pico_r3`/`r4a` trainers (`edge_training`), 10-model benchmark (`edge_bench`), ONNX->TFLite->Vela export (`edge_export`), distance MLPs/heads & rigor suite (`edge_distance`), live runtime (`edge_runtime`), WAV clip compositor (`edge_voice`), `EXP-17`/`EXP-18` runner/analysis (`edge_pilot`). | `edge_runtime/edge_assistant.py`, `edge_distance/{model,feature_head,rigor_checks}.py`, `edge_export/grove.py`, `edge_pilot/run_exp17.py` | Functional (`210` tests pass). Runtime defaults lag `D-29`/`D-30`; `.venv-chip` needed for TF/Vela. |
| `data/` | `raw/{coco2014,coco2017,nyu_depth_v2}`, `yolo_dataset`, `yolo_val2017_{15cls,coco80,edge49}`, `yolo_coco2014_edge49`, `yolo_coco2017train_edge49`, `nyu_edge/{images,v1,detections}`, `edge_dataset/owncheck/{S1,v1}`, `huggingface_cache`. | Frozen manifests `nyu_edge/v1/manifest.json`, `owncheck/v1/manifest.json` | Verified zero train/val2017 image overlap and zero NYU scene overlap. |
| `research/` | Research ledger (`LOG.md`, `decisions.md`, `REPRODUCIBILITY.md`), experiment archives (`EXP-03`–`EXP-20`, `2026-12-07_rigor_verification`), canonical tables (`table_09..15`), generator/checker scripts (`research/results/scripts/`), IEEEtran manuscript (`paper/2026-12_tinyreach_v2/`), legacy Phase-1 draft (`paper/2026-10-27_draft_v1/`). | `PROVENANCE_2026-12-07.{md,json}`, `check_numbers.py`, `generate_phase2_tables.py`, `main.tex`, `references.bib` | `30` canonical files match SHA-256 (`0` mismatches); `5` PNG figures match byte-for-byte. Minor script/LaTeX bugs. |

### Complete End-to-End Pipeline Trace & Detected Mismatches

```
1. Voice Query Capture (`microphone.py`, 5s @ 16kHz mono)
   │
   ▼
2. Offline ASR (`whisper_stt.py`: `faster-whisper` large-v3, translate->EN, CUDA `int8_float16`)
   ├─ Mismatch #1: Auto-LID mislabels 21/60 Hindi clips (EXP-08) & 5/6 Hindi EXP-17 runs as `ur` (handled via `REPLY_ALIASES={"ur":"hi"}`).
   ▼
3. Rule Parser (`query_parser.py` + `en_core_web_sm`) & Normalization (`target_normalizer.py`)
   ├─ Mismatch #2: Discards attributes (`color`/`size`/`position`) prior to detection (`D-08`).
   ├─ Mismatch #3: `target_normalizer._ALIASES` misses `"cellphone"` -> EXP-17 `S03` fell back to laptop `YOLOE-26s` with missing WAV clip.
   ├─ Mismatch #4: `query_parser.get_intent` substring check + retained attribute word as `main_object` when no object noun exists.
   ▼
4. Training Data Construction (`build_coco_run3.py`, `build_nyu_edge.py`, `build_size_table.py`, `freeze_datasets.py`)
   ├─ COCO train2014 + (val2014 \ val2017) -> `96,662` images / `624,524` boxes (0 overlap vs `val2017-49` `5,000` images / `26,779` boxes).
   ├─ NYU Depth V2 (`1,449` RGB-D) -> scene-disjoint `NYU-Edge v1` (`22,897` instances <= 5.0m; min `0.720m` train / `0.729m` test).
   ├─ Mismatch #5: `rows.py:96-103` looks up NYU outline sizes under `name_space="nyu"` (granular sub-labels like `books`, `wine bottle`, `monitor`) whereas detector/OwnCheck rows use `name_space="edge49"`.
   ▼
5. Detector Training (`train_pico.py`, `train_run4.py`) -> Checkpoints (`pico_r3`, `r4a`)
   ├─ `r4a`: 200 epochs complete, `best.pt` @ ep 197 (`val mAP50-95 = 0.2634`, `mAP50 = 0.3850`).
   ▼
6. Chip Graph Export & Vela Compilation (`.venv-chip`: `grove.py`, `export_models.py`)
   ├─ Strips decode/TopK/Gather (`raw_levels`), applies 19 exact `Concat -> 1x1 Conv` rewrites, calibrates int8 on 200 NYU-train images, compiles via Vela 5.2.0 (`ethos-u55-64`, `My_Mem_Mode_Parent`).
   ├─ Mismatch #6: Paper (`main.tex:144,279`) writes `Shared_Sram` rather than `My_Mem_Mode_Parent`.
   ├─ Mismatch #7: All board latency/SRAM is Vela simulation + `ai_edge_litert` PC int8 emulation; off-graph M55 capture/letterbox/decode/NMS/pooling untested on silicon.
   ▼
7. Distance Head Training (`train_distance.py` M5; `build_feature_cache.py` + `train_feature_head.py` EXP-20)
   ├─ Mismatch #8: `FeatureDistance` in live `edge_assistant.py` runs `PyTorch fp32` via a second full pass (`DetectorFeatures`), NOT the exported int8/Vela path.
   ▼
8. Live Edge Runtime & Telemetry (`edge_assistant.py`, `DistanceLocator`, `ClipPlayer`)
   ├─ Mismatch #9: CLI/config defaults remain `yolo26n` + `m5` (contradicting `D-29`/`D-30` & `main.tex:360`).
   ├─ Mismatch #10: `build_session` checks Windows SAPI `voice_languages()` even when `--speech clips` plays WAVs; `run_session` leaves `asr_s`/`StageTimer` columns blank.
   ▼
9. Evaluation, Tables, Figures & Manuscript (`generate_phase2_tables.py`, `check_numbers.py`, `main.tex`)
   ├─ Mismatch #11: `table_15` column calls hand-approximated distances `"Median tape distance"`; `table_12` cites superseded `010843`; `main.tex` Table III/IV minor notation issues + unresolved `[M9 USER INPUT REQUIRED]` Declarations.
```

---

## 3. Methodology & Research Validity Audit

- **Problem & Motivation:** Indoor misplaced-object retrieval in English and Hindi without cloud transmission is genuinely motivated for BLV privacy and connectivity constraints, and co-designing detector + metric depth for a `2.4 MiB` / `<= 200 ms` MCU NPU envelope addresses a real deployment gap vs. smartphone/GPU-only systems.
- **Literature Positioning & Novelty:** Prior related work survey (`research/paper_notes/related_work_2026-11-12.md`) and `main.tex` honestly acknowledge prior art for geometric box MLPs (`DisNet` 2018), joint YOLO distance branches (`Dist-YOLO` 2022, `EdgeYOLO+Depth` 2025, `DECADE` 2024), pinhole similarity (`ADG-YOLO` 2025), and dense MCU monocular depth (`uPyD-Net` 2020, Nadalini et al. 2025). TinyReach's defended novelty lies in the **combined constrained formulation**: 24-class Kinect size prior (`B2`) + `5,265`-param stride-8/16 neck-feature residual head + deterministic `< 0.75 m` guard + `Concat->1x1 Conv` / pre-decode split for Ethos-U55 compile feasibility.
- **Validity Risks Reviewers Will Probe:**
  1. **Zero-shot Monocular Depth / Smartphone Baseline Absent:** While `DirectMLP`, `Ridge-17`, and capacity-matched `M5` were rightly added in `2026-12-07`, a dense-depth lightweight baseline (e.g., `uPyD-Net` or Depth-Anything-Small cropped to MCU comparison) is omitted and cleanly deferred to Future Work (`main.tex:396`).
  2. **Linear Class Encoding in Neck Features (`70.8%` Top-1):** Because `r4a` neck maps encode category probabilities strongly alongside geometry/context, `EXP-20` partially acts as an implicit class-and-context refinement. LOCO (`16/16` beating `B2`, including `tv` `0.454 -> 0.357 m`) mitigates pure-memorization concerns, though held-out LOCO classes retain their `NYU` physical size prior in `x_geom`.
  3. **Close-Range Guard Attribution (`Reach F1 = 0.571`):** All near-field stopping (`<= 0.45 m`) is deterministic `B2` pinhole geometry (`d_B2 < 0.75 m`), not learned regression. Because `main.tex` openly states this (Section III-C4, IV, VI), scientific integrity holds—as long as abstract/conclusion prose never implies the neural head learns near-field arrival.
  4. **Audio vs. Haptics:** Literature cited (`marquezcarpintero2026aiden`, `sridhar2025navisense`) favors haptics to avoid masking environmental sound for BLV users; TinyReach uses spoken WAV cues without haptic feedback (must remain explicit in limitations).

---

## 4. Dataset, Preprocessing, Feature & Split Integrity Audit

Independent Python scans (`task-392` and frozen manifest inspection) verified the core datasets on disk:

1. **COCO 49-Class Splits (`Edge49`):**
   - `data/yolo_coco2017train_edge49`: `96,662` images, `96,662` label `.txt` files (`imgs - lbls = 0`, `lbls - imgs = 0`), `96,662` unique integer COCO image IDs.
   - `data/yolo_val2017_edge49`: `5,000` images, `5,000` labels, `26,779` boxes across all `49` classes (`bad_rows = 0` bounds/format check).
   - **Train/Val Overlap Check:** **`0` shared COCO image IDs** between `yolo_coco2017train_edge49` and `yolo_val2017_edge49` (nor between `yolo_coco2014_edge49` and `yolo_val2017_edge49`). *Resolved Phase-1 `D-04`/`EXP-03` validation leakage (`v1` `yolo_dataset` had `46,688` train / `3,000` val from `train2014` which leaked against stock `train2017`-trained `yolov8n.pt`, though `0` overlap vs `val2017`).*
   - **Class Imbalance:** `val2017-49` and `NYU-Edge v1` test-49 remain strongly imbalanced (e.g., `NYU-Edge` test-49 has `664` `book`, `614` `chair`, `260` `bottle`, vs `1` `cat`, `1` `dog`, `1` `fork`, `1` `wine glass`, `4` `cell phone`, and `0` instances for `6` classes: `sandwich`, `broccoli`, `carrot`, `pizza`, `donut`, `cake`).
2. **NYU-Edge v1 (`data/nyu_edge/v1/`):**
   - Raw `instances.csv` (`25,077` rows) vs frozen post-`D-26` `instances_v1.csv`: **`22,897` instances** (`train=10,591`, `val=1,998`, `test=10,308`).
   - **Leakage Check:** `0` image overlap and `0` scene overlap across `train`, `val`, and `test`.
   - **Distance Distribution:** Minimum distance = `0.7198 m` (`train`), `0.7293 m` (`test`), maximum = `4.9988 m`. Zero training or test coverage below `0.72 m`.
   - **Size-Table Granularity Mismatch (`rows.py:96-103`, P2 Category C documented nuance):** `nyu_outline_rows` (`test_49`) retrieves physical size priors via `name_space="nyu"` (granular sub-labels such as `books`, `alarm clock`, `wine bottle`, `monitor`), whereas `nyu_detector_rows` and `owncheck_rows` retrieve via `name_space="edge49"` (pooled 49 classes). Additionally, in `loco_feature_head` / `loco_eval`, non-49 NYU categories (`wall`, `door`, `cabinet`, `floor`) remain inside the training set, and the held-out class retains its `nyu` size prior from `class_sizes_nyu_v2.csv`. Both nuances should be documented cleanly so readers don't misinterpret `"unseen"` LOCO or compare `nyu_test_49` vs `nyu_test_r4a` priors as identical.
3. **OwnCheck v1 (`data/edge_dataset/owncheck/v1/`):**
   - `28` usable placements (`bottle`, `cup`, `book`, `remote` x 7 distances `0.30..2.00 m`), `594` object frames (`558` with YOLO26n target boxes), `104` empty frames across `5` empty placements. Only frame 1 of each placement (`28/594 = 4.71%`) was manually reviewed/corrected; remaining `530` detected object frames carry unreviewed YOLO26n boxes (`manifest.json:26-53`). One single room, single sighted author, protocol deviations (`0.30 m` hand-held & cropped; `remote` upright opposite to NYU).
4. **Audio Corpora & Clips (`module1_audio` & `module3_edge/edge_voice/clips/`):**
   - `EXP-08` (`120` WAVs: `3` speakers x `20` prompts x `2` languages, quiet room only) covers `10/49` closed-set `EDGE_CLASSES` (`rigor_verification: prompt_coverage`).
   - `edge_voice/clips/clips_manifest.json`: verified `82/82` English WAVs (`Microsoft David`) and `82/82` Hindi WAVs (`Microsoft Hemant`) exist on disk with `0` missing files.

---

## 5. Model Architecture, Training, Distance Head & Edge Export Audit

1. **YOLO26 (`pico_r3` & `r4a`) Co-Design & Graph Transformations (`module3_edge/edge_export/grove.py`):**
   - Correctly isolates `end2end=False` one-to-many outputs (`box_p{3,4,5}`, `cls_p{3,4,5}`), removing `ReduceMax`/`TopK`/`Gather` which Vela `5.2.0` (`ethos-u55-64`) rejects. Decode & class-wise NMS (`decode_levels`) match Ultralytics numerics (verified in unit tests and `fp32 ONNX -> fp32 TFLite` agreement `<= 2.5e-5`).
   - Algebraically exact `split_concat_conv` rewrite (`19` blocks on `r4a`) fixes `onnx2tf 2.3.15` mis-transposition across C3k `Concat` nodes (`0 CPU ops` verified in Vela summary).
   - `256x320` letterboxing (`640x480` resized cleanly) yields `1,680` anchors (`40x32 + 20x16 + 10x8`).
   - **Deployment Discrepancy (`P1`):** Live `FeatureDistance` (`module3_edge/edge_runtime/distance_estimator.py:94-119`) runs `DetectorFeatures` in PyTorch `fp32`, triggering a **second full detector backbone pass per detected target**, instead of consuming pooled int8 neck maps from the single exported detector pass. While acceptable for desktop latency testing (`EXP-17`), it does not replicate the MCU single-pass dataflow depicted in `fig_20`.
2. **Distance Estimation (`M5`, `EXP-20`, Guard, Controls):**
   - `M5` (`17 -> 32 -> 32 -> 1`, `1,665` params) and `EXP-20` (`96->16` or `192->16` concat `17 -> 32 -> 1`, `3,729` / `5,265` params) cleanly prevent data leakage from NYU splits (train stats standardized on train split only).
   - Note numerical nuance verified in `export_manifest_2026-11-12_170135.json:582`: `size_known` or dummy feature scaling (`feature_std` index `13` = `1.0`) is safely handled, and int8 quantization drift is small (`0.437 -> 0.440 m` NYU, `0.422 -> 0.426 m` OwnCheck for `r4a` feature head).
3. **Runtime & NLP Bugs Identified:**
   - **Config / CLI Default Drift (`ISS-01`, `P1`):** `edge_config/config.py:72` defaults `EDGE_DETECTOR="yolo26n"` and `edge_assistant.py:334` defaults `--distance-model="m5"`, contradicting `D-29`, `D-30`, and `main.tex:360`.
   - **Language Selection Bug (`ISS-02`, `P2`):** `edge_assistant.py:255` passes Windows SAPI `voice_languages()` into `choose_reply_language(...)` even when `--speech clips` (the default!) uses pre-rendered WAV directories (`edge_voice/clips/<lang>`). On non-Windows hosts or Windows hosts without a Hindi SAPI voice installed, Hindi clips would silently revert to English!
   - **Missing `"cellphone"` Alias (`ISS-03`, `P2`):** `module2_vision/matching/target_normalizer.py` lacks `"cellphone": "cell phone"`, causing Whisper's one-word `"cellphone"` output (`EXP-17` `S03`) to miss closed-set matching and clip lookup (`no audio`).
   - **`query_parser.py` Bugs (`ISS-04`, `P2`):** (a) `get_intent()` (`lines 21-28`) uses substring checks (`"color"`, `"about"`, `"find"` match substrings like `"multicolored"`, `"roundabout"`, `"refined"`); (b) fallback (`lines 48-52`) fails to clear `main_object = None` if ALL keywords are attributes (`"Where is the small red one?"` -> leaves `main_object = "red"` or `"small"`).
   - **Silent Telemetry Gaps (`ISS-05`, `P2`):** `edge_assistant.py` never populates `asr_load_s`, `record_s`, `asr_s`, `model_load_s`, `detector_setup_s`, `offline_mode`, `asr_backend`, or `asr_model` in `session_latency_<date>.csv` (hence all blank in `session_latency_2026-12-07.csv` and `sessions_analysis_2026-12-07_190500.csv`).

---

## 6. Experimental Rigor, Statistical Uncertainty & Assistive-Navigation Audit

- **Detector Evaluation (`EXP-15`, `EXP-19`):** Single-seed (`seed = 0`) detectors evaluated consistently under `conf = 0.25` (and `0.10`), Ultralytics-equivalent AP matching, and `FlopCounterMode`. Two-proportion test confirms `r4a` int8 NYU `<= 2 m` (`418/1,025 = 0.408`, Wilson CI `[0.378, 0.438]`) is at statistical parity (`p = 0.652`) with stock `yolo26n` int8 (`408/1,025 = 0.398`). Note `val2017` is Ultralytics' validation set (fairly flagged as a caveat in `EXP-11` / `EXP-15`).
- **Distance Uncertainty & Controls (`EXP-14`, `EXP-20`, `2026-12-07_rigor_verification`):**
  - Clustered bootstrap (`B = 2,000`, image-clustered on NYU, placement-clustered on OwnCheck frames) establishes significant NYU-49 (`-0.107` to `-0.119 m`, CI `[-0.139, -0.085]`) and matched `r4a` (`-0.114` to `-0.137 m`, CI `[-0.165, -0.084]`) gains over `M5` AND over capacity-matched `M5` (`5,230` params: `0.543–0.552 m` NYU-49).
  - On `OwnCheck v1` (`n = 28`), all 3 `EXP-20 r4a` seeds beat `M5` (`0.422/0.456/0.477 m` vs `0.511 m`), but `n = 28` paired difference CIs for seeds 1 and 2 cross zero (`[-0.149, +0.027]`, `[-0.093, +0.017]`). `DirectMLP` outperforms `M5` on `OwnCheck` (`0.442 m` vs `0.511 m`) by avoiding flat-book `B2` error above `0.75 m`.
- **Assistive-Navigation Specifics (`EXP-17`, Safety, Latency):**
  - `EXP-17` (`12/12` arrived) was strictly a single-author desktop smoke check: dim lighting, blurry webcam, `target_conf = 0.15` (lowered from `0.25` after person-overlap drops), targets undetected at `~2.0 m` start until moving closer, `5/12` laptop `YOLOE-26s` open-vocab, `1/12` `r4a + area` (`S09`), `6/12` `r4a + feature`, and hand-approximated arrival distances (`0.10–0.50 m`).
  - **Missing on Silicon / Hardware Variability:** Actual FPS, end-to-end camera-to-speaker latency on HX6538, battery draw, motion blur under walking, dynamic obstacle avoidance on forward-facing wearable optics, and blindfolded/BLV user trials (`EXP-18`) remain untested.
  - **Speech Coverage:** `EXP-08` quiet-room prompts test only `10/49` closed-set classes across `3` speakers (`n = 60/lang`); noisy environments were dropped (`D-19`), and `large-v3+hint` (`7.48 s` on Ryzen 5 CPU vs `0.55 s` on RTX 3050 GPU) ties full deployment to a GPU companion host unless using `small+hint` (`1.17 s` CPU at `81.7%` HI).

---

## 7. Research Paper & Tables/Figures Audit (`research/paper/2026-12_tinyreach_v2/`)

All `806` numbers in `main.tex` pass `check_numbers.py --check-ratios`, and all `5` figures match `research/figures/*.png` SHA-256 hashes identically. Visually inspected figures (`fig_15..18`, `fig_20`) are readable, colorblind-safe, and carry appropriate caveats. Specific defects found in the manuscript and tables:

1. **`main.tex:398-406` (`P1`, Category C):** Contains four unresolved `\emph{[...]}` / `% [M9 USER INPUT REQUIRED]` template blocks inside `Statements and Declarations` that must be completed by the human authors prior to submission.
2. **`table_15_sessions_exp17.md:1` & `generate_phase2_tables.py:207` (`P1`, Category A):** Table column is labeled `"Median tape distance at arrival m"`, contradicting `main.tex:364,381` and `EXP-17 README.md:54` which honestly state distances were **hand-approximated without a tape**.
3. **`main.tex:273` (`P2`, Category A):** Table III row `M5 geometry MLP` reports Flash as `---`, whereas `export_manifest_2026-11-12_170135.json:632` records `flash_kib: 2.375` (`2.4` KiB) with `weights_npu_encoded_bytes: 1776`.
4. **`main.tex:314,334` (`P2`, Category A):** Table IV row `M5 geom. (3s) +g` prints `[0.520, 0.567]` (seed 0 CI only, missing seeds 1–2 lower bound `0.517`), whereas all other multi-seed rows report the 3-seed union `[min_lo, max_hi]` (`EXP-20 r4a`, `M5 cap-matched`) without stating union semantics in the footnote. Also `line 326` shows `0.702--0.751` and `0.250` cleanly only for `M5` without noting `cap-matched` spans `0.686--0.808` / `0.179--0.250`.
5. **`main.tex:144,186,279` (`P3`, Category A):** Calls the Vela memory mode `Shared_Sram`; actual `grove.py:47`, `himax_vela.ini:26`, and manifests pass `--memory-mode My_Mem_Mode_Parent` (functionally identical `Axi1` weights / `Axi0` SRAM arena configuration from `himax_vela.ini`).
6. **`main.tex:360` (`P1`, Category A via code default / text alignment):** Claims `"We aligned runtime defaults to the prior guard..."` — in fact `EDGE_DETECTOR` (`yolo26n`) and `--distance-model` (`m5`) were NOT updated to `r4a` + `feature` in code (resolved either by aligning defaults carefully with tests or clarifying exact CLI override / prior-guard alignment). Wait: because `test_edge_config.py:17` explicitly asserts `cfg.EDGE_DETECTOR == "yolo26n"`, changing `EDGE_DETECTOR` vs clarifying `D-29`/`D-30` and `main.tex` requires extreme care — wait: actually let's analyze whether `yolo26n` or `r4a` should be changed in Category A vs documented cleanly! (`edge_config` tests explicitly assert `EDGE_DETECTOR == "yolo26n"`, while `decisions.md D-29` claims `edge_assistant.py` defaults to `r4a` + `feature`! Let's decide carefully during remediation — actually `run_exp17.py` and `main.tex` show the real state, so aligning `D-29`/`main.tex` vs code depends on whether `best.pt` `r4a` is committed/always present on fresh clones! Since `r4a` weights are gitignored under `edge_training/runs/`, keeping `EDGE_DETECTOR` default `"yolo26n"` OR checking if `r4a` fallback/doc fix is safer: YES! Keeping `"yolo26n"` default on fresh clones without `runs/` or only fixing `D-29`/`main.tex` statement — let's document this cleanly in Section 12!).
7. **`generate_phase2_tables.py:248-251` & `table_12_detectors_exp15.md:14` (`P2`, Category A):** Sources list includes superseded ep-180 `detection_distance_conf0.25_2026-12-07_010843.json`; `2026-11-14_distance_head/README.md:3` states `nyu_test_r4a n=906` vs `n=900` on line 59.
8. **Missing LaTeX local build (`P2`, Category C):** Neither `pdflatex` nor `bibtex` is installed on the machine; Overleaf compile and visual layout check (column fit of Wide Tables II–IV) are required by the authors.
9. **`fig_17` Caption Scope:** `fig_17_distance_error_per_class.png` plots `M5` vs `B2` (from `EXP-14` `nyu` namespace), not `EXP-20`. The caption (`main.tex:347`) accurately labels it `M5 + guard`, so no contradiction exists, though worth noting `n >= 30` uses fine-grained NYU sub-names (`books`, `book`, `table`).

---

## 8. Bibliography & Citation Verification (`references.bib`)

External web verification (`search_web`) was executed across the 41 entries in `research/paper/2026-12_tinyreach_v2/references.bib`:

| Category / BibTeX Key | Verification Outcome | Verified Metadata & Audit Notes |
|---|---|---|
| `bigham2010vizwiz`, `gurari2018vizwiz`, `kacorri2017teachable`, `massiceti2021orbit`, `ahmetovic2016navcog`, `tapu2020wearable`, `kuriakose2022tools`, `bourne2021trends`, `manduchi2012vision`, `who2019vision` | **Verified** | Authors, titles, years, venues, pages, and DOIs match external indices (`CVPR'18 10.1109/CVPR.2018.00380`, `ICCV'21 10.1109/ICCV48922.2021.01064`, `UIST'10`, `CHI'17 5839-5849`, `MobileHCI'16 90-99`, `Lancet Glob Health 2021`, `Pat Recog Lett 2020`, `IETE Tech Rev 2022`). |
| `morrison2023findmythings`, `wen2024findmythings` | **Verified** | Confirmed exact 7-author ordering (`Morrison, Grayson, Marques, Massiceti, Longden, Wen, Cutrell` for `ASSETS'23`, `10.1145/3597638.3608395`; `Wen...` for `CHI EA'24`, `10.1145/3613905.3648641`). |
| `xie2024emerging` | **Needs Update (Preprint -> Published Venue)** | Cited in `references.bib` as `arXiv:2407.08882` (2024), whereas it was peer-reviewed & published at **CHI 2025** under the final title *"Beyond Visual Perception: Insights from Smartphone Interaction of Visually Impaired Users with Large Multimodal Models"*. |
| `sridhar2025navisense`, `pratap2025adaptive`, `nadalini2025mcu`, `shahzad2024decade` | **Verified** | `arXiv:2509.18672` (`NaviSense`, ASSETS'25 poster award, Penn State/USC), `arXiv:2501.18444` (Pratap et al.), `arXiv:2512.00086` (`Nadalini et al.`, GAP9 / uPyD-Net ODL), `arXiv:2410.19336` (`DECADE`, IROS, Shahzad et al.). |
| `ilse_edgeyolodepth` | **Verified (DOI can be added)** | Christoph Ilse, Fabian Ketzler, Niko Pfeifer, Kay Massow, Friedrich Maiwald, Ilja Radusch, `ACDSA 2025`, IEEE DOI confirmed: `10.1109/ACDSA65407.2025.11166075`. |
| `vajgl2022distyolo`, `wang2025adgyolo`, `zhu2019object`, `haseeb2018disnet`, `peluso2020upydnet` | **Verified** | Matches `Applied Sciences 12(3):1354`, `Drones 9(10):707`, `ICCV 2019 3838-3847`, `PPNIV-IROS 2018`, `CVPRW 2020 392-393`. |
| `wang2025yoloe`, `cheng2024yoloworld`, `lin2014coco`, `silberman2012nyu`, `redmon2016yolo`, `bhogale2023vistaar`, `javed2024indicvoices`, `radford2023whisper`, `honnibal2020spacy` | **Verified** | Venue/pages/DOIs match (`YOLOE ICCV'25 24591-24602`, `YOLO-World CVPR'24 16901-16911`, `Vistaar Interspeech'23 4384-4388`, `IndicVoices ACL'24 Findings 10740-10782`). |
| `jocher2026yolo26`, `marquezcarpintero2026aiden`, `liu2026robofind` | **Verified against Search** | Indexed under `arXiv:2606.03748` (6 exact authors), `IEEE Access vol. 14 pp. 80406-80420 (DOI 10.1109/ACCESS.2026.3695287)`, `arXiv:2609.20330` (13 exact authors). Author lists and arXiv/journal metadata match `references.bib`. |
| `jocher2023ultralytics`, `systran_fasterwhisper`, `sarvam_saaras_v3`, `microsoft_seeingai_findmythings`, `google_lookout`, `bemyeyes_bemyai` | **URL/Product References (Verify live URLs before camera-ready)** | Software repositories and product documentation URLs; `urldate = {2026-10-27}` needs final live-access check before camera-ready submission. |

---

## 9. Software Quality, Reproducibility, Environment & Security Audit

- **Dual-Environment Split (`.venv` vs `.venv-chip`):** Cleanly avoids `protobuf` conflict (`7.36.2` vs TF `6.33.6`). Confirmed `vela 5.2.0` works inside `.venv-chip`.
- **Broken Optional Phase-1 Dependency (`module2_vision/training/train.py`):** `pandas` and `scikit-learn` are documented in `requirements.txt` as omitted from `.venv` (`pip list` confirms absent); executing Phase-1 `train.py` directly exits with `[ERROR] pandas not installed`, whereas all Phase-2 scripts (`module3_edge`) run cleanly without `pandas`/`sklearn`. Meanwhile, dropped packages (`sarvamai==0.1.32`, `clip==1.0`) remain installed in the local `.venv` despite `D-23` removal from `requirements.txt`.
- **`offline_check.py` Misalignment (`module2_vision/tools/offline_check.py`):** Checks only Phase-1 `yolov8n` 15-class `best.pt` and `yoloe-26s-seg.pt`, without verifying `r4a` / `pico_r3` / `distance_runs` / calibrated camera JSON / pre-rendered `edge_voice/clips` for Phase-2 offline edge runs.
- **Hardcoded Assumptions:** Relative paths cleanly anchor on `MODULE_ROOT` and env-overridable `DATA_DIR`. SAPI voice playback (`module1_audio/audio_feedback/tts_speaker.py`) and `voice_languages()` (`comtypes`) are Windows-only. `edge_assistant.py:255` inherits that Windows SAPI check unnecessarily in `clips` mode.
- **Security & Secrets:** `.env` was never inspected; `.env.example` confirms zero API tokens are required after `D-23`. Network calls are actively blocked by `OFFLINE_MODE=1` / `YOLO_OFFLINE=1` / `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` and explicit offline checks in `wrappers.py` and `run_exp17.py`.
- **Reproducibility Blockers on Fresh Machine:** Trained `.pt` / `.tflite` weights and `data/` are `.gitignore`d; reproducing exact numbers on a second machine requires downloading COCO 2014/2017 + NYU Depth V2, calibrating a webcam (`calibrate_camera.py`), and releasing/hosting checkpoints or re-running training/export scripts (`main.tex:406` notes checkpoint release URL TBD).

---

## 10. Documentation & Synchronization Audit Across Repository

| Document | Current State | Discrepancies Found |
|---|---|---|
| `README.md` (root) | Updated `2026-12-07` for TinyReach | References `r4a + feature` as default runtime experience (`--detector r4a --distance-model feature`), slightly misaligned with CLI defaults (`yolo26n` / `m5`) and `offline_check.py`. Does not explicitly link `PROVENANCE_2026-12-07.md` or submodule cards. |
| `module1_audio/README.md` | Stale (Phase 1 era) | Pre-Phase-2 overview; omits `EXP-08` summary metrics, `REPLY_ALIASES` Urdu->Hindi nuance, and role as `TinyReach` host front end + `query_parser.py` limitations. |
| `module2_vision/README.md` | **Severely Stale (`# Module 3`)** | Header still says `# Module 3 — Camera & YOLO Object Detection (YOLOv8n)` instead of `Module 2 — Vision, Matching & Navigation`, cites old `YOLOv8n 15-class` metrics & missing `D-23` deletions / Phase-2 `edge_runtime` bridge (`phrases.py`, `navigation_controller.py`, `target_normalizer.py`). |
| `module3_edge/README.md` | Stale (stopped at M7/`pico_r3`) | Stops before `EXP-17`, `EXP-19` (`r4a`), `EXP-20` (feature heads), `edge_pilot/`, and `rigor_checks.py`. Still presents `yolo26n` / `m5` as latest without Phase-2 completion tables/commands. |
| `research/REPRODUCIBILITY.md` | Mostly complete | Does not explicitly mention `.venv-chip` export/Vela checks cleanly next to `r4a`, `rigor_checks.py`, or `generate_phase2_tables.py` vs `check_numbers.py` full invocation. |
| `research/decisions.md` | Detailed `D-01`–`D-31` | `D-29` (`lines 239`) falsely claims `edge_assistant.py` defaults to `r4a` + latest `EXP-20` feature head (`config.py:72` defaults `yolo26n` and `edge_assistant.py:334` defaults `m5`). |
| `research/experiments/2026-11-14_distance_head/README.md` | Minor typo | Line `3` says `nyu_test_r4a n=906` (superseded ep-180) vs `n=900` on line `59`. |

---

## 11. Ethical, Safety, Privacy & Accessibility Compliance Audit

1. **No BLV / Blindfolded Human Trials Conducted:** `EXP-18` (6-participant blindfolded pilot in `module3_edge/edge_pilot/make_sheets.py`) remains deferred pending IRB/ethics approval. All claims correctly avoid asserting clinical benefit or safety for BLV end-users.
2. **Safety-Critical Assistive Failure Modes Identified:**
   - **Close-Range Fallibility:** `< 0.75 m` arrival relies on single-object pinhole priors; flat/rotated/occluded items (lying `book`, upright `remote`, cropped boxes at `<= 0.30 m`) trigger premature or delayed arrival (`Reach F1 = 0.571`).
   - **Small-Object Far Detection Failure:** At `256x320` / `conf=0.25`, `r4a` recalls `42.6%` of NYU `<= 2 m` targets (improving to `54.4%` at `conf=0.10`), and targets at `~2.0 m` in `EXP-17` failed initial detection until the sighted tester walked closer—unsafe to assume reliable obstacle/target awareness at `2 m+` for blind users.
   - **Voice Output & Audio Masking:** Pre-rendered WAVs avoid cloud leakage (privacy benefit) and run cleanly offline, yet speech cues compete with ambient spatial hearing needed for cane/orientation safety (synchronous TTS also delays emergency obstacle interruption).
   - **Licensing Transparency:** `CITATION.cff` and `main.tex:406` explicitly separate project GPL-3.0-or-later / Ultralytics AGPL-3.0 / MIT dependencies cleanly.
3. **Consent & Disclosure Gaps:** `EXP-08` (`3` speakers) verbal/project consent and single-author `OwnCheck`/`EXP-17` attribution remain marked `[M9 USER INPUT REQUIRED]` in `main.tex:400`.

---

## 12. Master Issue Catalog (`P0`–`P4` — Mandatory 10-Field Template)

### `ISS-01` (`P1`, Category A) — Code Defaults Contradict Paper (`main.tex:360`) & `decisions.md` (`D-29`/`D-30`)
- **Severity:** `P1 — HIGH SEVERITY`
- **Category:** `A` (Safe Auto-Fix with nuance: align docs & code consistently without breaking fresh-clone behavior)
- **Files & Lines:** `module3_edge/edge_config/config.py:72`, `module3_edge/edge_runtime/edge_assistant.py:330,334`, `module3_edge/tests/test_edge_config.py:17`, `research/decisions.md:239`, `research/paper/2026-12_tinyreach_v2/main.tex:360`
- **Evidence:** `main.tex:360` claims *"We aligned runtime defaults to the prior guard and evaluated..."* while `decisions.md D-29:239` explicitly states *"edge_assistant.py defaults to r4a + latest EXP-20 feature head"*. In reality, `config.py:72` sets `EDGE_DETECTOR="yolo26n"` (explicitly asserted in `test_edge_config.py:17`) and `edge_assistant.py:334` sets `--distance-model default="m5"`.
- **Root Cause:** `D-29` documentation was updated on 2026-12-07 alongside `CLOSE_RANGE_GUARD_MODE="prior"`, but `EDGE_DETECTOR` and `--distance-model` defaults were never switched (presumably because `r4a` weights and `EXP-20` feature runs live in gitignored `runs/` directories and aren't guaranteed on fresh clones).
- **Impact:** Reviewers cloning the repo and running bare `edge_assistant.py --profile edge` get `yolo26n + m5` rather than `r4a + feature`, contradicting `D-29`.
- **Fix Plan:** Inspect carefully: either (i) keep `yolo26n + m5` as fresh-clone safe fallback defaults AND explicitly document in `D-29` and `main.tex:360` that `prior` guard was aligned while `r4a + feature` is selected via CLI flags `--detector r4a --distance-model feature` (as executed by `run_exp17.py`), OR make `edge_assistant.py` auto-select `r4a + latest_feature_run()` when artifacts exist on disk while keeping `EDGE_DETECTOR="yolo26n"` in `config.py` so `test_edge_config.py` remains valid AND adding an explicit regression test! Explaining the exact CLI/artifact rule transparently in `D-29` + `main.tex` AND/OR adding smart fallback? Wait: **never** make silent hidden behavior differences between machines! Instead, **clarifying `D-29` (`decisions.md`) and `main.tex:360`** accurately ("aligned `CLOSE_RANGE_GUARD_MODE` default to `prior` and selected `r4a` + `EXP-20` feature head via explicit runtime flags in `run_exp17.py`") is 100% honest, deterministic, preserves `test_edge_config.py`, and avoids breaking `m5`-based tests/machines without trained `runs/`!
- **Verification Plan:** Re-read `decisions.md:237-240` and `main.tex:359-362`; run `pytest` on `module3_edge`.
- **Status:** Open (Queued for Category A Fix).

### `ISS-02` (`P2`, Category A) — `edge_assistant.py` Blocks Hindi WAV Clips When SAPI Hindi Voice Is Missing
- **Severity:** `P2 — MEDIUM SEVERITY`
- **Category:** `A` (Safe Auto-Fix + Regression Test)
- **Files & Lines:** `module3_edge/edge_runtime/edge_assistant.py:255`, `module3_edge/tests/test_edge_runtime.py`
- **Evidence:** `language = choose_reply_language(spoken_language, voices=args.voices or voice_languages(), setting=REPLY_LANGUAGE)` runs unconditionally even when `args.speech == "clips"`, where `default_speaker_factory()` loads pre-rendered `edge_voice/clips/<lang>/` WAVs without SAPI!
- **Root Cause:** Reused Phase-1 `tts` voice capability check (`voice_languages()` uses Windows COM `comtypes` SAPI enumeration) without checking pre-rendered clip availability in `--speech clips` mode.
- **Impact:** Running `--speech clips` on a Linux host or Windows machine without Hindi SAPI TTS (`Microsoft Hemant`) silently forces Hindi queries back to English even though `82` pre-rendered Hindi `.wav` files are present on disk!
- **Fix Plan:** Add helper `available_clip_languages(clips_dir)` in `edge_assistant.py` (using `{p.name for p in clips_dir.iterdir() if p.is_dir()}` or falling back to `{"en", "hi"}` if mocked); when `args.speech == "clips"`, pass clip languages (when `args.voices is None`) instead of SAPI `voice_languages()`! Add regression test in `test_edge_runtime.py` verifying Hindi clip selection when `voice_languages()` returns `{"en"}` only.
- **Verification Plan:** `pytest tests/test_edge_runtime.py -q`.
- **Status:** Open (Queued for Category A Fix).

### `ISS-03` (`P2`, Category A) — Missing `"cellphone"` Alias Causes Closed-Set Miss & Missing WAV Audio
- **Severity:** `P2 — MEDIUM SEVERITY`
- **Category:** `A` (Safe Auto-Fix + Regression Test — frozen `EXP-17` logs untouched)
- **Files & Lines:** `module2_vision/matching/target_normalizer.py:66-73`, `research/experiments/2026-11-14_end_to_end_edge/observations.csv:4`, `module3_edge/edge_runtime/logs/unsupported_requests.csv:2`
- **Evidence:** In `EXP-17` `S03`, Whisper transcribed `"Where is my cellphone?"` (`cellphone` as one word). Because `_ALIASES` maps `"phone"`, `"mobile"`, `"smartphone"`, etc., but NOT `"cellphone"`, `normalize_target("cellphone")` returned `"cellphone"` instead of `"cell phone"`, routing `S03` out of `edge-49` to `open-vocab-laptop-only` with `no audio` (`obj:cellphone` clip absent).
- **Root Cause:** Compound-word spelling variant omitted from `_ALIASES`.
- **Impact:** Reduces closed-set recall for spoken English queries transcribed as `"cellphone"`.
- **Fix Plan:** Add `"cellphone": "cell phone"` to `_ALIASES` in `module2_vision/matching/target_normalizer.py` (while leaving frozen `EXP-17` logs and manuscript narrative untouched as historical observation of why `S03` routed to open-vocab), and add regression test in `module2_vision/tests/test_target_matcher.py` (verify `"cellphone"` isn't asserted unmapped anywhere first).
- **Verification Plan:** `pytest tests -q` across `module2_vision` and `module3_edge`.
- **Status:** Open (Queued for Category A Fix).

### `ISS-04` (`P2`, Category A) — `query_parser.py` Attribute Fallback Retains Attribute Word & Substring Intent Matching
- **Severity:** `P2 — MEDIUM SEVERITY`
- **Category:** `A` (Safe Auto-Fix + Regression Tests)
- **Files & Lines:** `module1_audio/nlp/query_parser.py:19-29`, `45-53`
- **Evidence:** (1) Lines 47-52: when `main_object in ignore_as_object` and no keyword falls outside `ignore_as_object` (e.g., `"Find the red one"` or `"Where is small"`), the loop finishes without updating `main_object`, returning `"red"` or `"small"` as the target object instead of `None`. (2) Lines 21-28: `"about" in text_lower`, `"color" in text_lower`, etc. match inside unrelated words (`"roundabout"`, `"multicolored bottle"` -> `"describe_object"` even when `"where"` wasn't first!).
- **Root Cause:** Naive Python `in` substring check and missing `else: main_object = None` inside the attribute-filter fallback.
- **Impact:** Edge NLP inputs containing `"multicolored"` or missing object nouns produce wrong intents or hallucinate color/size adjectives as COCO/YOLOE object queries.
- **Fix Plan:** Set `main_object = None` before the reverse search loop in `query_parser.py:48-52` so attributes never leak as objects; use regex word-boundary `\b...\b` matching in `get_intent()`. Add dedicated unit tests in `module1_audio/tests/test_query_parser_extended.py`. *(Note: Do NOT alter EXP-08 frozen outputs; verify none of the 20 `prompts.csv` sentences change intent/object behavior under existing `test_multilingual_benchmark.py`.)*
- **Verification Plan:** `pytest -q` in `module1_audio`.
- **Status:** Open (Queued for Category A Fix).

### `ISS-05` (`P2`, Category A) — `generate_phase2_tables.py` & `table_15` Mislabel Hand-Approximated Distances as `"Median tape distance"` & Cite Superseded Run
- **Severity:** `P2 — MEDIUM SEVERITY`
- **Category:** `A` (Safe Auto-Fix + Regenerate Canonical Tables + Re-run `check_numbers.py`)
- **Files & Lines:** `research/results/scripts/generate_phase2_tables.py:207,248-251`, `research/results/tables/table_15_sessions_exp17.md:1`, `research/results/tables/table_12_detectors_exp15.md:14`, `module3_edge/tests/test_phase2_reports.py:50-56`
- **Evidence:** (1) `generate_phase2_tables.py:207` outputs header `"Median tape distance at arrival m"` (`table_15:1`), whereas `EXP-17 README.md:3,54` and `main.tex:364,381` state arrival distances were hand-approximated without a tape! (2) Lines `248-251` match all `detection_distance_conf0.25_*.json` containing `"r4a_320"`, sweeping in superseded ep-180 `010843` into `table_12` Sources (`table_12:14`).
- **Root Cause:** Table generator script wasn't updated after manual-protocol deviation in `EXP-17` and after ep-200 run superseded `010843`.
- **Impact:** Reviewer inspecting `table_15` sees an apparent contradiction with `main.tex` ("tape" vs "hand-approximated"), and `table_12` provenance points to a superseded file.
- **Fix Plan:** Update `generate_phase2_tables.py` header to `"Median approx. distance at arrival m"`, filter `r4a_dd[-1:]` (canonical latest `190817`) instead of all superseded timestamps, verify `test_phase2_reports.py` passes, regenerate `table_12`/`table_15`, and update `PROVENANCE_2026-12-07.{md,json}` SHA-256 entries via `generate_provenance_manifest.py`!
- **Verification Plan:** `pytest tests/test_phase2_reports.py`, `generate_phase2_tables.py --replace`, `check_numbers.py --check-ratios`.
- **Status:** Open (Queued for Category A Fix).

### `ISS-06` (`P1`, Category C) — No Physical MCU Hardware Execution or Official Himax HX6538 Silicon Datasheet
- **Severity:** `P0/P1 — HARDWARE VERIFICATION GAP`
- **Category:** `C` (Requires Physical Hardware: Grove Vision AI V2 + camera + bench timing)
- **Files & Lines:** `module3_edge/edge_export/himax_vela.ini`, `research/experiments/2026-11-12_chip_fit/README.md:76-80`, `research/paper/2026-12_tinyreach_v2/main.tex:144,154,279,386`
- **Evidence:** All MCU metrics (`53.5 ms`, `112.9 ms`, `112.8 ms`, `0.061 ms`, `0 CPU ops`) come from Arm Vela `5.2.0` (`ethos-u55-64`, `My_Sys_Cfg`, `My_Mem_Mode_Parent`) simulation and PC `ai_edge_litert` emulation. Cortex-M55 capture, bilinear letterbox, `82,320` logit checks, NMS, and stride-8/16 pooling are only analytically estimated (`rigor_checks.py`). Primary datasheet specs (`64`-MAC NPU, `2,432 KiB` SRAM, `16 MiB` flash) derive from Himax `himax_vela.ini` and Seeed wiki/CNX Software.
- **Root Cause:** Physical Grove Vision AI V2 board not yet acquired (`MENTOR_SUMMARY_2026-12-07.md §5`).
- **Impact:** Prevents claiming verified on-silicon end-to-end MCU latency/power or full standalone wearable operation without laptop GPU host (`Whisper large-v3` needs `0.55 s` GPU vs `7.48 s` CPU).
- **Fix Plan:** Already cleanly qualified in `main.tex` abstract/Section I/VI ("compile feasibility", "compiler simulation", "unmeasured on physical silicon"). Add explicit short parenthetical in `main.tex:144` citing secondary Seeed/Himax WiseEye2 config provenance matching `EXP-16 README.md:78-79`; document full silicon acquisition & firmware benchmarking steps in `04_HUMAN_INTERVENTION_REQUIRED.md`.
- **Verification Plan:** Bench measurements on physical HX6538 hardware when acquired.
- **Status:** Open (Category C hardware gap; text clarification Category A).

### `ISS-07` (`P1`, Category C) — Unresolved `[M9 USER INPUT REQUIRED]` Disclosures & No Overleaf/Local LaTeX Compilation Check
- **Severity:** `P1 — SUBMISSION BLOCKER`
- **Category:** `C` (Requires Human Input + Overleaf pdfLaTeX/BibTeX build)
- **Files & Lines:** `research/paper/2026-12_tinyreach_v2/main.tex:398-406`
- **Evidence:** `main.tex` contains placeholder text `\emph{[Confirm informed consent details...]}`, `\emph{[Specify CRediT roles...]}`, `\emph{[Disclose AI coding...]}`, `\emph{[Add external repository/archive URL...]}`; `pdflatex` and `bibtex` are absent on this Windows workstation.
- **Root Cause:** Template scaffolded for user completion and external Overleaf compilation.
- **Impact:** Manuscript cannot be submitted as-is without replacing placeholders and compiling PDF to verify wide two-column table widths (`tab:detectors`, `tab:chipfit`, `tab:distance`) and `\resizebox` legibility.
- **Fix Plan:** Document exact required user inputs and Overleaf checklist in `research_audit/04_HUMAN_INTERVENTION_REQUIRED.md` (do NOT fabricate author consent/CRediT disclosures). Build automated LaTeX/BibTeX cross-reference & macro syntax validator script during verification.
- **Verification Plan:** Author fills lines 398-406 and compiles on Overleaf (`pdfLaTeX + BibTeX`).
- **Status:** Open (Category C).

### `ISS-08` (`P2`, Category A) — Manuscript `main.tex` Minor Technical & Notation Inconsistencies (`Shared_Sram`, `M5` Flash `---`, `M5` CI Bracket, `EXP-20 README` `906`)
- **Severity:** `P2 — MEDIUM SEVERITY`
- **Category:** `A` (Safe Auto-Fix)
- **Files & Lines:** `research/paper/2026-12_tinyreach_v2/main.tex:144,186,273,279,314,326,334`, `research/experiments/2026-11-14_distance_head/README.md:3`
- **Evidence:**
  1. `main.tex:144,186,279` name Vela memory mode `Shared_Sram`, while actual manifests use Himax INI's `My_Mem_Mode_Parent` (flash `Axi1`, SRAM `Axi0` — equivalent to `Shared_Sram`).
  2. `main.tex:273` puts `---` for `M5` Flash (KiB), whereas `export_manifest_2026-11-12_170135.json:632` records `flash_kib: 2.375` (`2.4`).
  3. `main.tex:314` gives `M5 geom. (3s) +g` CI as `[0.520, 0.567]` (seed 0 only, omitting seeds 1–2 lower bound `0.517`) while lines 315, 317, 322, 327, 330 give 3-seed union envelopes `[min_lo, max_hi]` without stating this in the Table IV footnote; line 326 omits `cap-matched` `0.686--0.808` / `0.179--0.250` range note.
  4. `2026-11-14_distance_head/README.md:3` says `nyu_test_r4a n=906` (superseded ep-180) vs `n=900` on line 59.
- **Root Cause:** Manual transcription from README summaries and single-seed JSONs before final checks.
- **Impact:** Peer reviewer inspecting repository JSONs finds subtle numerical/flag discrepancies.
- **Fix Plan:** Fix all 4 objectively verified items cleanly, keeping `check_numbers.py --check-ratios` 100% passing.
- **Verification Plan:** Run `check_numbers.py --check-ratios` across `.tex` and READMEs.
- **Status:** Open (Queued for Category A Fix).

### `ISS-09` (`P2`, Category A) — Stale & Contradictory README Documentation Across `module1_audio`, `module2_vision`, `module3_edge`, and `REPRODUCIBILITY.md`
- **Severity:** `P2 — MEDIUM SEVERITY`
- **Category:** `A` (Safe Auto-Fix)
- **Files & Lines:** `module2_vision/README.md:1-446`, `module1_audio/README.md:1-129`, `module3_edge/README.md:1-92`, `research/REPRODUCIBILITY.md:1-73`
- **Evidence:** `module2_vision/README.md` is still titled `# Module 3 — Camera & YOLO Object Detection`, states old 15-class defaults as current recommendation, misses `EXP-11` (`D-05`), `D-23` deletions, and Phase-2 shared interfaces; `module1_audio/README.md` misses `EXP-08` & `edge_voice`; `module3_edge/README.md` stops at `M7/pico_r3` and misses `r4a`, `EXP-17/19/20`, `rigor_checks.py`, and `.venv-chip` export instructions; `REPRODUCIBILITY.md` omits `EXP-17/19/20` / `rigor_checks.py` / table/figure scripts.
- **Root Cause:** Rapid Phase-2 iteration focused on `research/LOG.md` and `main.tex`, leaving module READMEs behind.
- **Impact:** External researchers reading module directories get contradictory architecture/setup instructions.
- **Fix Plan:** Synchronize root `README.md`, `module1_audio/README.md`, `module2_vision/README.md`, `module3_edge/README.md`, `research/REPRODUCIBILITY.md`, and add concise `research/KNOWN_LIMITATIONS.md` / `research/DATASET_CARD.md` / `research/MODEL_CARD.md` (with zero fabricated stats and cross-linked to canonical manifests).
- **Verification Plan:** Run `check_numbers.py` on updated docs & verify all linked file paths exist.
- **Status:** Open (Queued for Category A Fix).

### `ISS-10` (`P2`, Category C) — Live Runtime `FeatureDistance` Runs PyTorch `fp32` Second Forward Pass Instead of Single-Pass Int8 Board Path
- **Severity:** `P2 — MEDIUM SEVERITY`
- **Category:** `C` (Architectural / Firmware-parity improvement — documented cleanly rather than rewritten without board hardware)
- **Files & Lines:** `module3_edge/edge_runtime/distance_estimator.py:94-119`, `module3_edge/edge_runtime/edge_assistant.py:166-169`
- **Evidence:** `FeatureDistance.estimate()` calls `self.features.extract(frame, np.array([bbox]))` (`DetectorFeatures`), running PyTorch `fp32` on every frame after `setup.detector` has ALREADY run inference on that frame! Furthermore, `edge_assistant.py:167-168` explicitly refuses `--distance-model feature` when `--export-dir` (board ONNX/TFLite path) is passed (`raise SystemExit("the feature head needs the PyTorch detector")`).
- **Root Cause:** Live desktop runtime reuses Phase-1 `YOLODetector` interface (`list[dict]`) which does not return intermediate neck tensors; feature-output board export (`2026-12-07_r4a_ep200_with_feat`) was compiled for Vela verification, not wired into `raw_export.py` + `edge_runtime`.
- **Impact:** `EXP-17` live desktop runtime does not run the quantized `int8` detector + single-pass neck feature extraction depicted in `fig_20`; instead it runs PyTorch `fp32` with duplicated backbone inference. `main.tex:360` describes it as desktop integration verification; should be clearly explained in `edge_runtime` docs and `KNOWN_LIMITATIONS.md`.
- **Fix Plan:** Document in `04_HUMAN_INTERVENTION_REQUIRED.md` / `05_ENHANCEMENT_ROADMAP.md` & `KNOWN_LIMITATIONS.md` / `main.tex` note if appropriate.
- **Verification Plan:** Manual code inspection (`test_edge_runtime.py`).
- **Status:** Open (Category C architectural enhancement).

### `ISS-11` (`P2`, Category C / B-Documented) — Dataset Subtleties: `nyu` vs `edge49` Size Lookup in `rows.py` & Held-Out LOCO Class Priors
- **Severity:** `P2 — MEDIUM SEVERITY`
- **Category:** `C` (Experimental Protocol Nuance — MUST NOT retroactively change frozen `EXP-14`/`EXP-20` baselines without full re-benchmarking approval; document explicitly)
- **Files & Lines:** `module3_edge/edge_distance/rows.py:96-103`, `module3_edge/edge_distance/rigor_checks.py` (`loco_feature_head`)
- **Evidence:** `nyu_outline_rows` (`test_49`) passes `name_space="nyu"` (`rows.py:96`, granular NYU labels like `books`, `alarm clock`, `wine bottle`, `television`) into `box_features()`, whereas `nyu_detector_rows` and `owncheck_rows` pass `name_space="edge49"` (`rows.py:99,103`). Also in LOCO evaluation (`rigor_checks.py`), held-out classes retain their `NYU` physical size prior in `x_geom` while non-49 NYU categories stay in training.
- **Root Cause:** Design choice to preserve fine-grained NYU sub-category geometry for upper-bound outline box testing, while detectors only output `edge49` class names.
- **Impact:** Slight domain discrepancy between `nyu_test_49` (outline, `nyu` size priors) and matched `nyu_test_r4a` (`edge49` priors), plus LOCO tests unseen geometry/appearance given nominal physical size rather than size-blind transfer (already briefly noted in `main.tex:355` for size priors).
- **Fix Plan:** Document both methodological nuances explicitly in `research/DATASET_CARD.md` and `research/paper_notes/claims_and_limitations.md` / `01_FULL_AUDIT_REPORT.md` / `main.tex` if clean (`EXP-14`/`20` frozen results stay untouched).
- **Verification Plan:** Inspect `rows.py:96-103` & `DATASET_CARD.md`.
- **Status:** Open (Documented nuance; recomputing outline with `edge49` optional future ablation in Roadmap).

### `ISS-12` (`P2`, Category A) — Update `references.bib` for CHI 2025 Published Version of `xie2024emerging` & Add Confirmed DOI for `ilse_edgeyolodepth`
- **Severity:** `P2 — MEDIUM SEVERITY`
- **Category:** `A` (Safe Auto-Fix, verified via external search)
- **Files & Lines:** `research/paper/2026-12_tinyreach_v2/references.bib:112-117,274-280`
- **Evidence:** `search_web` confirmed `xie2024emerging` (`arXiv:2407.08882`) was published in **CHI 2025** as *"Beyond Visual Perception: Insights from Smartphone Interaction of Visually Impaired Users with Large Multimodal Models"*, and `ilse_edgeyolodepth` has verified IEEE DOI `10.1109/ACDSA65407.2025.11166075`.
- **Root Cause:** Bibliography cited older arXiv preprint / omitted IEEE DOI.
- **Impact:** Referees expect published proceedings citations over stale preprints.
- **Fix Plan:** Update `xie2024emerging` note/venue to cite CHI '25 (keeping BibTeX key `xie2024emerging` unchanged so `main.tex` compiles cleanly) and add `doi = {10.1109/ACDSA65407.2025.11166075}` to `ilse_edgeyolodepth`.
- **Verification Plan:** Validate BibTeX structure (`@inproceedings`, braces, no duplicate keys) in Python verification script.
- **Status:** Open (Queued for Category A Fix).

### `ISS-13` (`P3`, Category A) — Silent ASR/Timing Telemetry Columns in `edge_assistant.py` & Phase-2 Coverage in `offline_check.py`
- **Severity:** `P3 — LOW SEVERITY`
- **Category:** `A` (Safe Auto-Fix + Regression Test)
- **Files & Lines:** `module3_edge/edge_runtime/edge_assistant.py:257-260,360-369`, `module2_vision/tools/offline_check.py:1-129`
- **Evidence:** `session_latency_2026-12-07.csv` leaves `asr_load_s`, `record_s`, `asr_s`, `model_load_s`, `detector_setup_s`, `asr_backend`, `asr_model`, `offline_mode` blank because `edge_assistant.py` didn't record `StageTimer` spans into `row`. Meanwhile `offline_check.py` only checks Phase-1 `yolov8n 15-cls` weights.
- **Root Cause:** `edge_assistant.py` added `EDGE_FIELDS` atop `navigation.session_log.FIELDS` without populating the upstream `FIELDS` keys; `offline_check.py` pre-dated Phase 2.
- **Impact:** Live edge sessions lose ASR/setup timing breakdown in `sessions_analysis_*.csv` (`asr_s` column blank); `offline_check.py` cannot verify `r4a`, `distance_runs`, calibration JSON, or pre-rendered clips.
- **Fix Plan:** Measure `asr_s` / `model_load_s` / `detector_setup_s` + config metadata (`asr_backend`, `asr_model`, `offline_mode`) cleanly in `edge_assistant.py` (preserving backward-compatible header in `session_log.py`), and add optional `--edge` / auto Phase-2 checks (non-fatal if `r4a` weights absent, OK when present) in `offline_check.py`.
- **Verification Plan:** Test via mock/unit tests in `test_edge_runtime.py` and run `offline_check.py`.
- **Status:** Open (Queued for Category A Fix).

### `ISS-14` (`P3`, Category C) — Single-Seed Detectors, Small `OwnCheck` (`n=28`), No Noisy/Multilingual Beyond Quiet `EN/HI`, No Blindfolded Pilot (`EXP-18`)
- **Severity:** `P1/P2` Scientifically (Bounded by Honest Disclosures -> Category C Future Work)
- **Category:** `C` (Requires GPU Re-Training / Data Collection / IRB Study)
- **Files & Lines:** `module3_edge/edge_training/runs/`, `data/edge_dataset/owncheck/v1/`, `research/experiments/2026-11-14_blindfolded_pilot/`
- **Evidence:** All detector runs use `seed=0`; `OwnCheck` has `n=28` placements (`4` objects, `1` room, `1` camera); `EXP-08` has `3` quiet speakers across `10/49` classes; `EXP-18` not started.
- **Root Cause:** Time, single-GPU budget (`r4a` took ~`20 h`), lack of additional participants, and IRB dependency.
- **Impact:** Prevents generalizing cross-camera or real-world BLV efficacy beyond scoped claims.
- **Fix Plan:** Document concretely in `04_HUMAN_INTERVENTION_REQUIRED.md` and `05_ENHANCEMENT_ROADMAP.md`; maintain strict framing in `main.tex`.
- **Verification Plan:** Future multi-seed/multi-camera/IRB execution.
- **Status:** Category C (Documented).

### `ISS-15` (`P3`, Category A / Doc) — Residual Unused Packages in `.venv` & Phase-1 `module2_vision/main.py` Banner Confusion
- **Severity:** `P3/P4 — MINOR`
- **Category:** `A` (Documentation clarification)
- **Files & Lines:** `requirements.txt`, `module2_vision/main.py:3,66`
- **Evidence:** Local `.venv` retains `sarvamai==0.1.32` & `clip==1.0` after `D-23` stripped them from `requirements.txt`; `pandas`/`scikit-learn` remain intentionally optional for Phase-1 `train.py`. `module2_vision/main.py:66` still prints banner `"MODULE 3 — CAMERA & YOLO OBJECT DETECTION"`.
- **Root Cause:** Historical directory rename from `module-3` to `module2_vision` before Phase 2 created `module3_edge`.
- **Impact:** Minor confusion for contributors inspecting Phase-1 scripts vs `module2_vision` README.
- **Fix Plan:** Clarify in `module2_vision/README.md` and `requirements.txt` comment (leave `.venv` pip packages untouched to preserve local env reproducibility).
- **Verification Plan:** Inspect `README.md` & run tests.
- **Status:** Open.

---

## 13. Prioritized Remediation Roadmap

### Phase 1: Immediate Category A Code, Script & BibTeX Fixes (Safe, Verified with Regression Tests)
1. Fix `module3_edge/edge_runtime/edge_assistant.py`: (a) check pre-rendered clip directory languages instead of Windows SAPI `voice_languages()` when `--speech clips`; (b) populate `asr_s`, `model_load_s`, `detector_setup_s`, `offline_mode`, `asr_backend`, `asr_model` into session logs; keep `--detector` / `--distance-model` safe defaults aligned cleanly with documentation (`ISS-01`, `ISS-02`, `ISS-13`).
2. Fix `module2_vision/matching/target_normalizer.py`: add `"cellphone": "cell phone"` alias (`ISS-03`).
3. Fix `module1_audio/nlp/query_parser.py`: reset `main_object = None` when only attribute keywords exist and use word boundaries in `get_intent()` (`ISS-04`).
4. Fix `module2_vision/tools/offline_check.py`: add Phase-2 edge assets check cleanly (`ISS-13`).
5. Fix `research/results/scripts/generate_phase2_tables.py`: change `table_15` header from `"Median tape distance"` to `"Median approx. distance"`, exclude superseded `010843` from `table_12` sources, re-run `test_phase2_reports.py`, regenerate `table_12` & `table_15`, and update `PROVENANCE_2026-12-07.{md,json}` (`ISS-05`).
6. Fix `research/experiments/2026-11-14_distance_head/README.md:3` typo (`906` -> `900`) and minor wording/metadata fixes in `main.tex` (`My_Mem_Mode_Parent` note alongside `Shared_Sram`, `M5` Flash `2.4 KiB`, `M5` `3s` CI `[0.517, 0.567]` + union envelope definition in Table IV footnote, `cap-matched` range clarity, accurate `D-29`/`D-30` & `run_exp17.py` default phrasing) + `references.bib` (`xie2024emerging` CHI 2025 + `ilse_edgeyolodepth` IEEE DOI) (`ISS-01`, `ISS-08`, `ISS-12`).

### Phase 2: Repository-Wide Documentation Synchronization & Validation Scripts
1. Synchronize root `README.md`, `module1_audio/README.md`, `module2_vision/README.md`, `module3_edge/README.md`, `research/decisions.md` (`D-29`), and `research/REPRODUCIBILITY.md`.
2. Add clean, zero-duplication research cards: `research/DATASET_CARD.md`, `research/MODEL_CARD.md`, `research/KNOWN_LIMITATIONS.md`.
3. Write & run full verification suite: all 3 `pytest` suites + new regression tests + `check_numbers.py --check-ratios` + Overleaf LaTeX/BibTeX/figure cross-check + second independent diff review.

### Phase 3: Human / Hardware / IRB Intervention Required (Documented in `04_HUMAN_INTERVENTION_REQUIRED.md`)
1. Complete `main.tex` `[M9 USER INPUT REQUIRED]` Declarations and compile on Overleaf (`pdfLaTeX + BibTeX`) to verify two-column float/table widths.
2. Acquire physical Grove Vision AI V2 (`HX6538`) + camera and measure true silicon runtime for NPU + Cortex-M55 capture, letterbox, `82,320` logit checks, NMS, and stride-8/16 pooling, plus single-pass int8 feature extraction.
3. Optional journal strengthening: zero-shot monocular depth baseline comparison, multi-seed `r4a` / `Run 4b` distillation, multi-camera close-range (`< 0.75 m`) benchmark beyond `OwnCheck n=28`, noisy ASR eval (`EXP-08` noisy), and IRB-approved `EXP-18` pilot.
