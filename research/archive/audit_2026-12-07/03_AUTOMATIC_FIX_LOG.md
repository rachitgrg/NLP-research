# Automated Remediation Log (Category A Fixes)

**Remediation Date:** 2026-12-07  
**Baseline Snapshot:** `research_audit/01_FULL_AUDIT_REPORT.md` & `research_audit/02_CLAIM_EVIDENCE_MATRIX.md`  
**Policy Enforced:** Zero changes to raw datasets (`data/`), model checkpoints (`.pt` / `.tflite`), frozen historical experiment logs (`EXP-03`–`EXP-20`), credentials (`.env`), or `.venv` installed packages; all code/script changes verified via regression tests and `check_numbers.py`.

---

## Summary of Automated Actions

| Track | Issues Addressed | Files Modified / Created | Verification After Final Edit |
|---|---|---|---|
| **1. Runtime & NLP Bug Fixes** | `ISS-02`, `ISS-03`, `ISS-04`, `ISS-13` | `query_parser.py`, `test_query_parser_extended.py`, `target_normalizer.py`, `test_target_matcher.py`, `edge_assistant.py`, `test_edge_runtime.py`, `offline_check.py`, `test_offline_mode.py` | `py_compile` exit `0`; `module1_audio`: `76 passed`; `module2_vision`: `213 passed`; `module3_edge`: `211 passed`; `offline_check.py` (bare & `--edge`) exit `0` |
| **2. Canonical Table & Experiment Note Fixes** | `ISS-05`, `ISS-08` | `generate_phase2_tables.py`, `test_phase2_reports.py`, `table_12_detectors_exp15.md`, `table_15_sessions_exp17.md`, `research/experiments/2026-11-14_distance_head/README.md` | `test_phase2_reports.py` pass; `check_numbers.py --check-ratios` (`0` ungrounded numbers) |
| **3. Manuscript, BibTeX & Decision Alignment** | `ISS-01`, `ISS-06`, `ISS-08`, `ISS-12` | `research/paper/2026-12_tinyreach_v2/main.tex`, `research/paper/2026-12_tinyreach_v2/references.bib`, `research/decisions.md` | TeX/Bib brace diff `0`; `41/41` citations balanced; `check_numbers.py`: `811` numbers checked, `0` missing |
| **4. Repository Docs & Model/Data Cards** | `ISS-09`, `ISS-11`, `ISS-15` | Updated `README.md`, `module1_audio/README.md`, `module2_vision/README.md`, `module3_edge/README.md`, `research/REPRODUCIBILITY.md`, `research/README.md`; Created `DATASET_CARD.md`, `MODEL_CARD.md`, `KNOWN_LIMITATIONS.md` | `check_numbers.py --check-ratios` `0` ungrounded across all docs |

---

## Detailed Change Ledger

### 1. Code & Regression Test Fixes

#### A. `module1_audio/nlp/query_parser.py` & `module1_audio/tests/test_query_parser_extended.py` (`ISS-04`)
- **Problem:** `get_intent()` used plain substring checks (`"color" in text_lower`, `"about" in text_lower`), causing false matches inside words like `"multicolored"` or `"roundabout"`. Additionally, `parse_query()` left `main_object` set to an attribute word (`"red"`, `"small"`) when no non-attribute keyword existed.
- **Fix:**
  - Added `_contains_phrase(text_lower: str, phrase: str) -> bool` using `re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text_lower) is not None` across all intent triggers in `get_intent()`.
  - Updated attribute fallback in `parse_query()` to `main_object = next((kw for kw in reversed(keywords) if kw not in ignore_as_object), None)`, cleanly clearing `main_object` when only attribute keywords exist.
  - Added 2 regression unit tests in `module1_audio/tests/test_query_parser_extended.py`.
- **Impact on Frozen Logs:** Zero effect on frozen `EXP-08` `multilingual_2026-10-27_002602.csv`; existing `test_multilingual_benchmark.py` continues to pass unchanged.

#### B. `module2_vision/matching/target_normalizer.py` & `module2_vision/tests/test_target_matcher.py` (`ISS-03`)
- **Problem:** `"cellphone"` (single closed-compound token transcribed by Whisper in `EXP-17` `S03`) was absent from `_ALIASES`, causing `normalize_target("cellphone")` to miss `"cell phone"` in `EDGE_CLASSES` and fall back to laptop open-vocabulary detection with a missing WAV clip.
- **Fix:** Added `"cellphone": "cell phone"` to `_ALIASES` and added an explicit assertion in `module2_vision/tests/test_target_matcher.py`.
- **Historical Record Integrity:** Frozen `EXP-17` `session_latency_2026-12-07.csv`, `observations.csv`, and `unsupported_requests.csv` were left untouched; manuscript prose (`main.tex`) continues to accurately note the historical `S03` observation.

#### C. `module3_edge/edge_runtime/edge_assistant.py` & `module3_edge/tests/test_edge_runtime.py` (`ISS-02`, `ISS-13`)
- **Problem:**
  1. `build_session` gated spoken reply language via Windows SAPI `voice_languages()` even when `--speech clips` used pre-rendered `edge_voice/clips/<lang>/` WAVs (`ISS-02`).
  2. `run_session` left Phase-1 latency/backend fields (`asr_s`, `model_load_s`, `detector_setup_s`, `offline_mode`, `asr_backend`, `asr_model`) unpopulated in `session_latency_*.csv` (`ISS-13`).
- **Fix:**
  - Added `clip_languages()` scanning `CLIPS_DIR` for language folders containing `.wav` files; when `--speech clips` and `args.voices is None`, reply language selection uses `clip_languages()` instead of SAPI `voice_languages()`.
  - Populated `asr_s`, `model_load_s`, `detector_setup_s`, `offline_mode`, `asr_backend`, and `asr_model` telemetry keys into `EDGE_FIELDS` session log rows without altering schema compatibility with `session_log.py`.
  - Added regression test `test_clips_mode_ignores_missing_sapi_hindi_voice` in `module3_edge/tests/test_edge_runtime.py`.

#### D. `module2_vision/tools/offline_check.py` & `module2_vision/tests/test_offline_mode.py` (`ISS-13`)
- **Problem:** `offline_check.py` only validated Phase-1 assets (`yolov8n` 15-class, `yoloe-26s-seg.pt`, Whisper `large-v3`, `spaCy`, SAPI voices) and lacked Phase-2 `module3_edge` artifact verification (`r4a`, `pico_r3`, `EXP-20` feature head, camera calibration JSON, EN/HI WAV clips).
- **Fix:**
  - Added `check_edge_assets(required: bool = False)` and CLI `--edge` flag to `main(argv=None)`.
  - Preserved backward compatibility with `tests/test_offline_mode.py` in-process calls (`oc.main()` with `argv=None` when invoked under `pytest`, where `sys.argv[0]` is `__main__.py` / `pytest`, and guarded `TypeError` for zero-arg `run_checks` test monkeypatches).
  - Added `test_offline_check_edge_flag` in `module2_vision/tests/test_offline_mode.py`.

---

### 2. Report Scripts, Canonical Tables & Experiment Notes

#### A. `research/results/scripts/generate_phase2_tables.py` & `module3_edge/tests/test_phase2_reports.py` (`ISS-05`)
- **Problem:**
  1. `table_15_sessions_exp17.md` column header stated `"Median tape distance at arrival m"`, contradicting `EXP-17` notes and `main.tex` stating distances were hand-approximated without a tape.
  2. `table_12_detectors_exp15.md` Sources line swept in superseded ep-180 run `detection_distance_conf0.25_2026-12-07_010843.json`.
- **Fix:**
  - Updated `table_15()` header to `"Median approx. distance at arrival m"` and updated its source note to state `hand-approximated arrival distances (one attempt each)`.
  - Restricted `r4a_dd` selection in `main()` to `latest_containing(..., "detection_distance_conf0.25_*.json", '"r4a_320"')` (selecting canonical ep-200 `190817.json`).
  - Updated unit assertions in `module3_edge/tests/test_phase2_reports.py` and regenerated `table_12_detectors_exp15.md` and `table_15_sessions_exp17.md` using `generate_phase2_tables.py --replace`.
- **Provenance Note:** Verified `research/results/scripts/generate_provenance_manifest.py` hashes the 30 canonical raw experimental files + `table_09`/`table_11` (not `table_12`/`table_15`), so `PROVENANCE_2026-12-07.{md,json}` digests remain valid and unchanged.

#### B. `research/experiments/2026-11-14_distance_head/README.md` (`ISS-08`)
- Corrected line 3 header typo `nyu_test_r4a n=906` (from superseded ep-180 run) to `n=900` (matching ep-200 JSONs `190942`/`190954`/`191006` and line 59).

---

### 3. Manuscript, Bibliography & Decision Record Synchronization

#### A. `research/paper/2026-12_tinyreach_v2/main.tex` (`ISS-01`, `ISS-06`, `ISS-08`)
- Replaced inaccurate `Shared_Sram` Vela flag name with actual `My_Mem_Mode_Parent` (`Shared_Sram`-equivalent weights in `Axi1`, SRAM arena in `Axi0`) matching `himax_vela.ini` and export manifests.
- Added concise secondary hardware spec provenance note (Seeed Studio wiki / Himax `himax_vela.ini` WiseEye2 config) for the `HX6538` SRAM/MAC budget.
- Filled missing `M5 geometry MLP` Flash entry (`---`) in Table III with `2.4` KiB (from `flash_kib: 2.375` in `export_manifest_2026-11-12_170135.json`).
- Updated `M5 geom. (3s) +g` NYU CI in Table IV from `[0.520, 0.567]` (seed 0 only) to `[0.517, 0.567]` (3-seed min–max union), explicitly defined 3-seed union `[min lo, max hi]` envelope semantics in the Table IV footnote, and clarified `cap-matched` OwnCheck error ranges (`0.686--0.808` AbsRel / `0.179--0.250` $\delta<1.25$).
- Clarified Section V-E runtime description (`ISS-01` / `ISS-03`): fresh-clone CLI defaults remain `yolo26n` / `m5` with `prior` close-range guard default active, while `run_exp17.py` explicitly selects `--detector r4a --distance-model feature`; noted `11/12` closed-set target normalization cleanly (`S03` `"cellphone"` open-vocab fallback).

#### B. `research/paper/2026-12_tinyreach_v2/references.bib` (`ISS-12`)
- Updated `xie2024emerging` from arXiv preprint to the verified published CHI 2025 `@inproceedings` record (*"Beyond Visual Perception: Insights from Smartphone Interaction of Visually Impaired Users with Large Multimodal Models"*, preserving citekey `xie2024emerging` and noting prior `arXiv:2407.08882`).
- Added verified IEEE DOI `10.1109/ACDSA65407.2025.11166075` to `ilse_edgeyolodepth`.

#### C. `research/decisions.md` (`ISS-01`)
- Updated `D-29` to accurately distinguish code-level `CLOSE_RANGE_GUARD_MODE="prior"` alignment from explicit CLI override `--detector r4a --distance-model feature` used in `run_exp17.py` (preserving `EDGE_DETECTOR="yolo26n"` and `--distance-model m5` as fresh-clone fallbacks asserted in `test_edge_config.py`).

---

### 4. Repository-Wide Documentation Sync & Model/Data Cards (`ISS-09`, `ISS-11`, `ISS-15`)
- **Updated:** `README.md`, `module1_audio/README.md`, `module2_vision/README.md` (fixed stale `# Module 3` title, phase history, Phase-2 shared interface role, and `ISS-15` clarifying `module2_vision/main.py` banner), `module3_edge/README.md`, `research/REPRODUCIBILITY.md`, `research/README.md`.
- **Created:**
  - `research/DATASET_CARD.md` (COCO train/val2017-49 `96,662` / `5,000` images, `NYU-Edge v1` `22,897` scene-disjoint instances, `OwnCheck v1` `28` placements, `EXP-08` `120` WAVs, and explicit `rows.py:96-103` `nyu` vs `edge49` lookup + LOCO physical-size prior retention caveats).
  - `research/MODEL_CARD.md` (`pico_r3`, `r4a`, `M5`, `EXP-20`, `Whisper large-v3`, `YOLOE-26s`, intended vs non-intended uses, and hardware constraints).
  - `research/KNOWN_LIMITATIONS.md` (consolidates simulated NPU/M55 boundaries, `< 0.75 m` unlearned guard, small-object `2 m+` recall floor, live `fp32` double-pass gap, quiet-room ASR limits, no IRB `EXP-18` trial, and audio-masking risk).
