# Research log

New newest first. Each entry: what happened, why, links. Entries before 2026-10-21 were reconstructed from git history and file dates. Old paths (`module-1/`, `module-2/`, `module-3/`) are mapped to new ones in `README.md`. Historical entries below retain their original pre-cleanup paths; on 2026-12-10, Phase-1/deferred experiments, `paper_notes/`, `draft_v1/`, and `research_audit/` were moved to `research/archive/`.

---

## 2026-12-13 — `P0` v3 full-Conv QAT (`r4a_qat_v3_full_320`) full evaluation & `EXP-17` replay + Isotropic area guard ablation (`M2`)
- **`P0` v3 full-Conv QAT (`r4a_qat_v3_full_320`, `20` ep on RTX 3050, `24,450.4 s`, `research/experiments/2026-12-13_r4a_qat_v3/`):**
  - Exported `edge_export/out/2026-12-13_r4a_qat_v3_with_feat` (`2,384,391` params, Vela `5.2.0`: `112.85 ms`, `1,121.84 KiB` SRAM, `2,332.41 KiB` Flash, `1,267` NPU / `0` CPU ops).
  - **Board-path detection (`256x320`, `fp32 -> int8`):** `val2017-edge49` `mAP50 = 0.3664 -> 0.3596`, `mAP50-95 = 0.2467 -> 0.2403`, **`R@0.25 = 0.397 -> 0.384`** (`detectors_2026-12-13_214350.csv`, highest `int8` recall across baseline `0.370` & v2 `0.379`); **`NYU <= 2 m = 0.432 -> 0.413`** (**`907` matched `int8`**, highest `int8` NYU recall); **`OwnCheck` = `0.423 -> 0.419` (`-0.4 pp`, `15/28` placements** incl. `7/7` bottle, `2/7` book, `1/7` remote; `detection_distance_conf0.25_2026-12-13_214219.json`).
  - **3-seed `mix+noise` `EXP-20` (`2026-12-13_{214841,214852,214905}_feathead` -> `2026-12-13_qat_v3_fh_s{0,1,2}`):** e2e `tflite_int8` (`distance_int8_2026-12-13_215*.json`) scores **`0.4416 / 0.4337 / 0.4404 m`** on `NYU-49` (`fp32` `0.4343 / 0.4285 / 0.4354 m`) and **`0.5006 / 0.5987 / 0.5191 m`** on `OwnCheck` (`fp32` `0.4432 / 0.5553 / 0.4899 m`), cutting v2's `+0.113–0.147 m` `int8` neck shift by >50% to `+0.029–0.057 m` (though baseline `mix+noise` retains lower absolute `OwnCheck` MAE `0.4656–0.5163 m`); matched `907` `int8` NYU detections score **`0.386–0.402 m`** (`eval_feature_head.py`).
  - **`EXP-17` `tflite_int8 --strict-edge` replay (`S01_qat_v3_int8`, `S02_qat_v3_int8`):** Preserves `6/8` arrivals on `S01` while cutting `remote` arrival (`8.01 s -> 5.046 / 4.928 s`) and overall median arrival (`7.374 -> 4.082 s`), and lifts unseen-speaker `S02` valid closed-set arrivals from `3/7` to **`5/7`** (`4.393 s` median).
- **Pose-invariant isotropic area pinhole guard ablation (`module3_edge/edge_distance/rigor_checks.py`, `research/experiments/2026-12-11_post_review_rigor/rigor_verification_2026-12-13_023003.{json,md}`):**
  - Added `isotropic_pinhole_prior` (`B2_iso = sqrt(dh * dw)`) and `isotropic_pinhole_ablation` (`test_rigor_checks.py`: `6/6` passed on CPU) comparing `<0.75 m` single-axis `B2` reversion against zero-parameter `B2_iso` fallback across all 6 evaluation splits (executed CPU-only with exported `r4a` `tflite_int8` neck features).
  - Improves **every** benchmark simultaneously with zero extra params and zero test tuning: `NYU-10308` (`B2` `1.544 -> 1.284 m`, `M5+g` `0.683 -> 0.667 m`), `NYU-49 edge49` (`B2` `1.396 -> 1.115 m`, `EXP-20 r4a s0` `0.430 -> 0.425 m`), matched `r4a` `256x320` int8 `n=881` (`B2` `0.861 -> 0.740 m`, `EXP-20` `0.403 -> 0.391 m`), `OwnCheck` `n=28` (`EXP-20` **`0.422 -> 0.251 m`**, `delta<1.25` `0.250 -> 0.607`, **`Reach P/R/F1 = 0.667/0.500/0.571 -> 0.857/0.750/0.800`**), `OwnCheck` no-0.30 `n=24` (`0.433 -> 0.279 m`, **`Reach F1 = 0.286 -> 0.750`**), and `OwnCheck` frames `n=558` (`0.412 -> 0.267 m`, **`Reach P/R/F1 = 0.706/0.497/0.583 -> 0.857/0.746/0.797`**).
- **`P0` v2 QAT full board-path evaluation (`research/experiments/2026-12-12_r4a_qat_v2/`, extracted from `a1000_p0v2_2026-12-12.tar`):**
  - Unpacked 175 new files (`r4a_qat_v2_neck_320`, `20` ep on RTX A1000, `8,142 s`, PyTorch val `mAP50 = 0.3812 / mAP50-95 = 0.2581`, Vela `112.85 ms`, `1,121.84 KiB` SRAM, `0` CPU ops; plus `P5` seeds `1, 2`).
  - **Board-path detection (`256x320`, `fp32 -> int8`):** `val2017-edge49` `mAP50 = 0.3676 -> 0.3544`, `mAP50-95 = 0.2487 -> 0.2367`, `R@0.25 = 0.396 -> 0.379` (`detectors_2026-12-13_014259.csv`, recovering `+0.0304` `int8` mAP50-95 over v1 prototype and beating baseline `r4a` `R@0.25` `0.370`); `NYU <= 2 m` improved to **`0.434 -> 0.410`** (`903` matched `int8` vs baseline `881`); `OwnCheck` frames improved **`0.434 -> 0.473` (`fp32`)** and **`0.386 -> 0.401` (`int8`, `13/28`)** (`detection_distance_conf0.25_2026-12-13_013719.json`), still missing `book` (`0/7`) and `remote` (`1/7`) in `int8` at `0.25`.
  - **3-seed `mix+noise` `EXP-20` on `r4a_qat_v2` (`2026-12-12_{202743,202820,202858}_feathead`):** `tflite_fp32` MAE `0.428 / 0.423 / 0.444 m` (`NYU-49`), `0.413 / 0.481 / 0.434 m` (`OwnCheck`), `0.397 / 0.468 / 0.416 m` (`OwnCheck frames`); end-to-end `tflite_int8` (`distance_int8_2026-12-12_2028*.json`) improved `NYU-49` to **`0.4324 / 0.4299 / 0.4474 m`** (beating baseline `mix+noise` `0.4378–0.4460 m`), while `OwnCheck` `int8` jumped to **`0.5536 / 0.6275 / 0.5476 m`** (`+0.17` to `+0.56 m` upward shift on unguarded `cup`/`book`/`bottle` because `--neck-only-act` hooked only `[16, 19]` and left the 114 upstream `Conv` activations un-fake-quantized).
- **Automated `EXP-17` `tflite_int8 --strict-edge` replay (`module3_edge/edge_pilot/replay_exp17.py`, `research/experiments/2026-12-13_exp17_int8_replay/`):**
  - Replayed real `EXP-08` WAVs (`faster-whisper large-v3` + `spaCy`) -> `ExportedDetector` (`tflite_int8`) -> `ExportedFeatureDistance` (`tflite_int8`, `target_conf=0.15`, `--strict-edge`, silent `ClipPlayer`) over `OwnCheck v1` approach sequences (`2.00 -> 0.30 m`, `12` sessions: `bottle, cup, book, keys, watch, remote` × `EN/HI`).
  - **Baseline `r4a` `tflite_int8` (`S01`):** `4/8` closed-set arrivals (`bottle` `0.50 m`, `cup` `0.30 m` EN+HI; `book` & `remote` `not_arrived`), `4/4` `keys`/`watch` cleanly rejected by `--strict-edge`, `10/10` WAVs decoded (`asr_s` median `1.150 s`, `31–63 B` telemetry, `0` missing clips).
  - **Baseline `r4a` `tflite_int8` (`S02`, non-author):** `3/7` closed-set arrivals (`cup` HI hit real Whisper `auto` miss `"When will you find me?"`), `1` singular clip miss (`"key"` -> `obj_key.wav` missing).
  - **`r4a_qat_v2` `tflite_int8` (`S01`):** **`6/8` closed-set arrivals** (recovered `remote` arrival at `0.30 m` EN+HI, `8.01 s`, `63 B`; flat `book` still `not_arrived`).

---

## 2026-12-12 — P0 QAT prototype + v2 fix, 3-seed baseline `mix+noise` `EXP-20`, and P5 shared-backbone dense depth (`RTX A1000`)
- **`P0` QAT prototype (`2026-12-12_r4a_qat`, RTX 3050, 20 ep, `17,902 s`) & v2 fix (`train_qat.py`):**
  - Prototype recovered `OwnCheck` `int8` detection rate (`0.386 -> 0.455`, `-1.1 pp` vs `fp32` `0.466`, `13/28` placements) and improved `OwnCheck` e2e `int8` MAE (`0.4892 -> 0.4655 m`), but regressed `val2017-edge49` `mAP50-95` (`0.2410 -> 0.2063` `int8`) and `NYU <= 2 m` (`0.408 -> 0.367`) because `attach_qat` hooked `3` shared `nn.SiLU` instances across `126` `Conv2d` layers at `lr0=5e-4`.
  - Fixed `module3_edge/edge_training/train_qat.py` (hook unique `ultralytics.nn.modules.Conv` blocks with `hooked_ids` deduplication, preserve `--neck-only-act`, lower default `--lr0` to `1e-4`; `test_train_qat.py` `4/4` passed) and fixed `module3_edge/edge_export/export_models.py` `file_info()` relative-path resolution (`test_grove_export.py` `10/10` passed).
- **3-seed baseline `r4a` `mix+noise` `EXP-20` (`2026-12-12_base_r4a_mix3`, RTX A1000, `feature_noise=0.10`, seeds `0, 1, 2`):**
  - `nyu_test_outline_49` (`n = 2,740`): `pytorch_fp32` **`0.4384 +/- 0.0035 m`**, `tflite_fp32` **`0.4299 +/- 0.0047 m`**, e2e `tflite_int8` **`0.4417 +/- 0.0041 m`** (`0.4378, 0.4412, 0.4460 m`).
  - `owncheck` (`n = 28`): `pytorch_fp32` **`0.4830 +/- 0.0282 m`**, `tflite_fp32` **`0.4356 +/- 0.0292 m`**, e2e `tflite_int8` **`0.4922 +/- 0.0255 m`** (`0.4656, 0.5163, 0.4948 m`, `+0.0566 m` mean cross-camera `int8` gap — confirming `P0` v2 QAT on `r4a` remains necessary).
- **`P5` shared-backbone dense depth (`module3_edge/edge_bench/shared_depth_head.py`, `2026-12-12_p5_shared_depth`, RTX A1000):**
  - Added a `44,641`-param `SharedNeckDepthHead` onto frozen `r4a` `feat_p3` (`64x32x40`) + `feat_p4` (`128x16x20`) -> `128x160` metric depth, distilled on `NYU-Edge` train boxes + `Depth Anything V2 Small` train pseudo-depth (`0` test leakage).
  - **Vela `5.2.0` (`int8`):** head-only **`17.44 ms`**, `804.4 KiB` SRAM, `51.0 KiB` Flash (`36` NPU / `0` CPU ops); unified joint `r4a + SharedNeckDepth` graph **`1,121.84 KiB` SRAM** (`0.00 KiB` extra SRAM over `r4a` alone, vs `2,763.2 KiB` with `MicroPyDNet`), **`130.10 ms`** (`1,303` NPU / `0` CPU ops).
  - **Accuracy (`SharedNeckDepth_tflite_int8`, 3 seeds `0, 1, 2`, e2e `r4a` `int8` neck -> `int8` depth head):** `nyu_test_49_edge49` (`n = 2,740`) **`0.396 +/- 0.009 m`** full-box / **`0.393 +/- 0.005 m`** center-50 (`0.386–0.402 m`, beating `MicroPyDNet` `0.650 m`, `Depth Anything V2 Small` `0.567 m`, and `EXP-20` `0.442 m`); `nyu_test_r4a_det` (`n = 881` `256x320` `int8` boxes) **`0.377 +/- 0.016 m`** full-box / **`0.341 +/- 0.011 m`** center-50 (`0.331–0.352 m`, `AbsRel 0.165–0.183`, `delta<1.25 = 0.732–0.751`); `OwnCheck` (`n = 28` / `558`) **`0.827 +/- 0.088 m`** full / **`0.776 +/- 0.130 m`** center-50 (`0.765 +/- 0.135 m` frames, `Reach Recall = 0.000` — better than `MicroPyDNet` `1.666 m`, but loses cross-camera to `EXP-20`'s pinhole/class-size priors).

---

## 2026-12-12 — Non-GPU post-review cleanup (`M5_cap63`, guard threshold ablation, ASR logging, doc/table sync)
- **CPU rigor & guard sensitivity (`rigor_checks.py`, `detect_nyu.py`):** Generated $256\times 320$ `r4a` `tflite_int8` NYU detections (`r4a_tflite_int8_test_2026-12-12_001441.csv`, 1,947 detections / 881 matched) and ran `rigor_verification_2026-12-12_001856.{json,md}` adding `M5_cap63` (5,230 params: `0.556–0.563 m` NYU-49, `0.516–0.539 m` $n=881$, `0.473–0.560 m` OwnCheck), deterministic `Med. AE` and `Bucket` accuracy across Table IV, and a `0.72 / 0.75 / 0.80 m` guard threshold ablation (`prior` vs `blend`).
- **Runtime ASR timer & headless `tflite_int8` check:** Fixed `edge_assistant.py` to propagate `StageTimer` into `_get_target_from_speech` (`asr_load_s`, `record_s`, `asr_s`), added SHA-256 detector matching in `FeatureDistance.__init__` and `latest_feature_run()` (`RV-04`), added unit tests in `test_edge_runtime.py` & `test_rigor_checks.py`, and verified a headless `r4a (tflite_int8)` + `EXP-20 (tflite_int8)` `--strict-edge` dry-run on an `OwnCheck` bottle frame (`0.121 s` arrival, `63 B` event).
- **Paper, tables & docs:** Updated `research/paper/main.tex` (Table IV `cap. M5` + `Med. AE`/`Bucket`, guard ablation note, `fig_16` caption, `himax_vela.ini`/Vela default wording, `EXP-17` `--no-obstacles` clarification), `references.bib` (`jocher2023ultralytics` version, `xie2024emerging` `Billah` before `Lee` + `ACM`, `marquezcarpintero2026aiden` DOI), `table_14_chip_fit_exp16.md` (`OwnCheck fp32/int8` columns), `table_15_sessions_exp17.md` (`S03` `no audio` note), `KNOWN_LIMITATIONS.md`, `research/README.md`, `INDEX.md`, `MANIFEST.md`, and `review.md`.

---

## 2026-12-10 — Reproducibility cleanup, `research/archive/`, `research/INDEX.md`, and offline verification
- **Quarantine (`D:\NLP-Research\_quarantine\`, logged in `cleanup_log.csv`, zero permanent deletions):** Moved unused detector prediction dumps (`module3_edge/edge_bench/runs/`), superseded exports (`edge_export/out/{2026-11-12_160538,165327,2026-12-07_r4a,2026-12-07_r4a_fh,2026-12-07_r4a_with_feat}`), timing/unused training & distance runs, superseded intermediate `ep-180` / component result sub-files inside active experiments, `timing_test/`, `probe_2026-11-12/`, and `__pycache__`/`.pytest_cache`. Kept `data/yolo_*`, `module3_edge/edge_bench/evaluate_detectors.py`, `module2_vision/training/`, `r4b`, `013257` NYU detections, `research/dataset/`, `research/baselines/`, `record_samples.py`, and `main.tex` untouched.
- **Archival (`research/archive/`):** Moved `EXP-03`, `EXP-05`, `EXP-06`, `EXP-07`, `EXP-09` (+ `table_10`), `EXP-11`, `EXP-12` (`run1` root files + `run2`, keeping `run3_2026-11-09` & `run3_design_2026-11-09` active under Option 2), `EXP-18`, `2026-10-28_informal_demo_sessions`, `2026-10-27_draft_v1`, `fig_14`, `generate_paper_figures_v1.py`, `generate_architecture_figure.py`, `research_audit/` (`archive/audit_2026-12-07/`), `paper_notes/`, and unchanged pre-cleanup copies of `PROVENANCE_2026-12-07.{json,md}` (`archive/results/`).
- **Index, paths & verification:** Created `research/INDEX.md` mapping Paper Tables I–V and Figures 1–5; updated active generator scripts, `PROVENANCE_2026-12-07.{md,json}`, `README.md`, `CLAUDE.md`, `research/README.md`, `MANIFEST.md`, and `REPRODUCIBILITY.md`; ran offline reproduction & table/figure diff checks into `research/reproduction_2026-12-10/`.

---

## 2026-12-07 — Post-manuscript gap remediation & rigor verification (`M1`–`M8`, `M10`, `R1`–`R2`, `F1`–`F2`)
- **Batch 2 CPU verification (`module3_edge/edge_distance/rigor_checks.py`, `experiments/2026-12-07_rigor_verification/rigor_verification_2026-12-07_203649.{json,md}`):**
  - **Bootstrap CIs (`B = 2,000`, clustered by image/placement):** `EXP-20 r4a` (`5,265` params) lowers NYU-49 MAE by `-0.107` to `-0.119 m` (`[-0.139, -0.085]` CI) vs `M5`, and by `-0.114` to `-0.137 m` (`[-0.165, -0.084]` CI) on matched `r4a` boxes (`n = 900`); on `OwnCheck n = 28`, CIs are wide (`[-0.150, +0.017]` across seeds).
  - **Capacity-matched `M5` (`17->63->63->1`, `5,230` params, 3 seeds):** `0.543–0.552 m` (NYU-49), `0.488–0.506 m` (`r4a` matched), `0.473–0.560 m` (`OwnCheck`) — parameter count alone does not reproduce `EXP-20`'s gain.
  - **`EXP-20 r4a` LOCO & Class Probe:** Held-out `EXP-20` beats `B2` on **16/16** classes (`tv`: `0.454 -> 0.357 m`), while a linear probe predicts the 49 classes from frozen neck features at **0.708** top-1 (**0.925** top-5 vs `0.242` majority baseline).
  - **17-feature tabular controls (`M6`):** `M5` beats `Ridge-17` on all sets (`0.544 vs 0.572 m` NYU-49; `0.511 vs 0.593 m` OwnCheck); `DirectMLP` (no pinhole anchor) matches `M5` on NYU (`0.544 m`) and reaches `0.442 m` on `OwnCheck n = 28`, while `<0.75 m` reachability (`Reach F1 = 0.571`) stays driven by `B2`.
  - **Audits (`M1`, `M4`, `M7`):** Analytical M55 budget (`82,320` int8 logit checks, `120.0 KiB` feature map buffer, `12,288` adds per `10%` box); `r4a` int8 NYU $\le 2\text{ m}$ `418/1025 = 0.408` vs stock `408/1025 = 0.398` (`p = 0.652`, parity); `EXP-08` Wilson CIs + McNemar `p_adj = 0.094` (`10/49` closed-class prompt coverage).
- **Provenance & number checks (`F1`, `M5`):** Generated `research/results/PROVENANCE_2026-12-07.{md,json}` (`30` canonical files with SHA-256 hashes + superseded list) and upgraded `check_numbers.py` for `.tex` + `--check-ratios`.
- **Manuscript, BibTeX & Repo (`M1`–`M8`, `M10`, `R1`–`R2`, `F2`):** Revised `paper/2026-12_tinyreach_v2/main.tex` (abstract $\le 220$ words, compile-feasibility framing, `12/12` smoke test qualified, split Table III, fixed `914/2740 = 0.334` and `1234/2740 = 0.450` vs $\le 2\text{ m}$ `0.426`/`0.544`, removed internal IDs, scaffolded `Statements and Declarations` for user inputs); updated `references.bib` for `IEEEtran.bst`; rewrote root `README.md` for Phase 2 and added `CITATION.cff`.

## 2026-12-07 — Phase 2 completion pass: finished 200-epoch `Run 4a` M6/M7, `EXP-20` (`3/3` OwnCheck seeds beat M5), live `EXP-17` (`12/12`), tables 12–15 & paper (`C31–C34`, `D-30`)
- **Final `r4a` (`200/200` epochs, ep 197 `best.pt`, val `mAP50-95 = 0.2634` / `mAP50 = 0.3853`):** M6 `val2017-49` `mAP50 = 0.3785 / mAP50-95 = 0.2579 / R@0.25 = 0.394`, `18.03 ms` 1-t CPU e2e, `0.426` NYU `<= 2 m` (`0.544 @ 0.10`, `19/28` OwnCheck `@ 0.10`). M7 `.venv-chip` Vela `112.9 ms` (`2,327.4 KiB` Flash) plain / `112.8 ms` (`112.76 ms`) with `feat_p3` + `feat_p4`, `0 CPU ops`; board-path int8 `0.2410` mAP50-95, **`0.408` NYU `<= 2 m`** (beats stock `yolo26n` `0.398`). `Run 4b` distillation stopped after ep 1 (~27 h full) and deferred as optional.
- **`EXP-20` on finished 200-epoch `r4a` (`features_2026-12-07_174608`, `5,265` params, 3 seeds):** NYU-49 (`n = 2,740`) `0.426–0.437 m` (`0.402–0.412 m` unguarded; `AbsRel 0.195–0.200`, `δ<1.25 = 0.683–0.703`); real `r4a` NYU boxes (`n = 900`) **`0.356–0.379 m`** (`0.326–0.350 m` unguarded; `δ<1.25 = 0.703–0.741`); **all 3/3 seeds beat `M5` on `OwnCheck v1` (`0.422 / 0.456 / 0.477 m` placements vs `0.511 m`; `0.412 / 0.445 / 0.469 m` frames vs `0.501 m`)**. Vela `0.061 ms`, `0.3 KiB` SRAM, `5.9 KiB` Flash, `0 CPU ops`; int8 NYU `0.437 -> 0.440 m`, OwnCheck `0.422 -> 0.426 m`.
- **`EXP-17` live 12-session offline run (`edge_pilot/run_exp17.py`, `target_conf = 0.15`, `D-30` `r4a` + feature head):** **`12 / 12` arrived & `guidance OK`** (`sessions_analysis_2026-12-07_190500.json`: median sighting `7.2 s`, arrival `32.3 s`, approx. arrival distance `0.25 m`, `max_event_bytes 38–65 B`). Logged `S03` `"cellphone"` open-vocab fallback, `ur -> hi` audio fallback on 5/6 Hindi runs, person-overlap drop motivating `target_conf = 0.15`, dim lighting, blurry webcam, hand-approximated arrival distances, and non-detection at ~2.0 m until moving closer.
- **Tables, Figures & Manuscript:** Updated `generate_phase2_tables.py` / `generate_phase2_figures.py`, regenerated `table_12–15` (`523` numbers verified, `0` missing) and `fig_15–18, fig_20`, updated `claims_and_limitations.md` (`C31–C34`), `MENTOR_SUMMARY_2026-12-07.md`, and `paper/2026-12_tinyreach_v2/main.tex`.

## 2026-11-14 — EXP-20: feature-aware distance head trained and evaluated (C30)
- User asked for the CPU-only work while run 4a trains. `train_feature_head.py` on the pico-A r3 feature cache (`features_2026-11-14_203532`), CPU, GPU hidden; seeds 0, 1, 2 (seeds 1–2 added to check the seed-0 result); `eval_feature_head.py` for each.
- **NYU-Edge v1 test-49 (n = 2,740, with guard):** MAE 0.544 m (M5) → 0.463 / 0.462 / 0.462 m; lower in every band from 0.75 m up.
- **OwnCheck v1 (n = 28):** 0.511 m (M5) vs 0.556 / 0.493 / 0.507 m: no consistent difference (seed-dependent).
- Reading: image features help on NYU's camera, not shown yet on ours. New claim C30 and limitation 16; README numbers pass `check_numbers.py` (56/56).
- Not done: int8 export of the detector with feature outputs + head, and Vela (`.venv-chip`).
- Record: `experiments/2026-11-14_distance_head/README.md`.

## 2026-11-14 — Run 4a started (EXP-19)
- User started `train_run4.py finetune --epochs 200 --patience 50 --no-pin-memory --name r4a_yolo26n_ft49_320` at 21:02 (git `c6b994b`). Checked: GPU 92 %, 2.8 GB, pinned memory off in 4 modules. MuSGD lr0 0.01 (auto), ≈ 4.3 it/s.
- Plan: ≈ 12–14 h now, then pause (Ctrl+C) and `resume` later.
- **Correction:** the class layers do not start fresh. After the 612/708 tensor transfer, Ultralytics copies the class-logit rows by class name ("Remapped 49/49 cls head rows"), so the 49-class head starts from COCO's trained rows. The 2026-11-14 timing entry and the first EXP-19 README said otherwise; README corrected.
- Record: `experiments/2026-11-14_run4_pretrained/README.md`.

## 2026-11-14 — Run 4: `resume` added; epoch budget set once (200 / patience 50 suggested)
- **User concern:** if 100 epochs prove too few, continuing costs another 50–60 epochs of recovery, as in run 2.
- **Checked (Ultralytics 8.4.172 source):** a finished run's weights have the optimizer stripped, so it cannot be resumed; a new run from its `best.pt` gets a fresh optimizer, warm-up back to lr0 and a new LR schedule. EXP-12 run 2 shows the cost: mAP50-95 0.0899 → 0.0383 at epoch 3, back above 0.0899 only at epoch 67. Only an *interrupted* run (last.pt with optimizer) resumes exactly.
- **Code:** `train_run4.py resume --name <run>` continues an interrupted run (same optimizer state, LR schedule, epochs; pinned memory stays off if the run had it off, read from its meta). `--epochs` now required only for finetune/distill. Tests: module3 196 → 199.
- **Consequence:** choose the epoch ceiling once and let patience stop the run. Suggested for 4a: 200 epochs, patience 50 (same as run 3; ≤ 21 h). Note: with > 10,000 iterations `optimizer=auto` picks MuSGD lr0 0.01, not the AdamW of the 1-epoch timing test.

## 2026-11-14 — Everything before training done (user: "complete all the work that involves your action")
- **User decision:** Claude finishes every step that needs no training or testing; the user runs training and tests later.
- **Checks:** run-4b dry-run with the timing-test weights as teacher (49 classes, names match; no training). Phase-2 tables 12–14 and fig_15–18, 20 regenerate into scratch; tables 15–16 and fig_19 are skipped until EXP-17/18 results exist.
- **Prep outputs:**
  - Clips (M8): `edge_voice/render_clips.py --languages en hi --hindi-approved`: 82 clips per language (en 2.06 MB / 64.4 s, Microsoft David; hi 2.46 MB / 76.7 s, Microsoft Hemant), 16 kHz mono, `edge_voice/clips/` (gitignored) + `clips_manifest.json`. Not yet checked by ear.
  - Feature cache (EXP-20): `edge_distance/build_feature_cache.py --detector <pico-A r3 best.pt> --device cuda` → `edge_distance/runs/features_2026-11-14_203532/` (NYU 22,897 rows, OwnCheck 28, OwnCheck frames 558).
  - Sheets (M9): `edge_pilot/make_sheets.py sessions` → `experiments/2026-11-14_end_to_end_edge/`; `make_sheets.py pilot --participants 6` → `experiments/2026-11-14_blindfolded_pilot/`.
- **Records:** READMEs for EXP-17, EXP-18, EXP-19 (`experiments/2026-11-14_run4_pretrained/`, with the 5 timing attempts) and EXP-20; `paper_notes/outline.md` rewritten for the phase-2 paper (phase-1 outline kept as `outline_phase1_2026-10-27.md`); `REPRODUCIBILITY.md` §5 (phase 2); `paper_notes/todo.md` phase-2 section; `module3_edge/README.md` commands; index.
- **Left for the user:** run 4a/4b, D-30, EXP-20 training, M8 live check by ear, EXP-17 sessions, EXP-18 pilot (ethics question first). Then Claude fills the READMEs, claims, tables, figures and mentor summary from the result files.

## 2026-11-14 — Run-4a timing test, attempt 5: passed with pinned memory off
- **Code:** `train_run4.py --no-pin-memory` (user approved) forces `pin_memory=False` in Ultralytics' detection train/val data loaders (Ultralytics has no setting; its validator pins memory while training). The run's meta file records the patched modules. Tests: module3 194 → 196, all pass.
- Run `timing_r4a_nopin_2026-11-14` (`finetune --epochs 1 --workers 4 --no-pin-memory`): **finished without error.** Training 1,511 batches in 5 min 35 s (≈ 4.5 it/s; 5:22 with pinning in attempt 4, so ≈ 4 % slower), validation 40/40 batches in 15 s, whole epoch 0.107 h (6.4 min), 2.67 GB GPU memory.
- **Estimate for run 4a:** ≈ 6.4 min per epoch → 100 epochs ≈ 10.7 h, 200 epochs ≈ 21 h (patience can stop it earlier).
- After 1 epoch val2017-edge49 gave mAP50-95 0.208 (P 0.509, R 0.319, mAP50 0.316). **A timing check only, not a result.**
- Log + weights: `module3_edge/edge_training/runs/timing_r4a_nopin_2026-11-14*` (gitignored).

## 2026-11-14 — Run-4a timing test, attempt 4 (after restart): training epoch OK, validation crashed
- After the user restarted the PC: 10.0 of 24.3 GB committed, 6.7 GB free RAM, GPU idle. Run `timing_r4a_w4c_2026-11-14` (`train_run4.py finetune --epochs 1 --workers 4`).
- **Training epoch finished:** 1,511/1,511 batches in 5 min 22 s (≈ 4.7 it/s), 2.67 GB GPU memory. So a full epoch with validation is ≈ 6–6.5 min, and 200 epochs at most would take ≈ 20–22 h (patience 50 can stop it earlier). Estimate only.
- **Validation crashed** at batch 8/40: `CUDA error: resource already mapped` in the data loader's pin-memory thread (Ultralytics' validator pins memory while training). Committed memory stayed ≈ 10.7 GB, so low memory does not explain this one. No GPU driver reset in the Windows System log. Same torch 2.11.0+cu128 / Ultralytics 8.4.172 as run 3, which did not hit this. Cause not verified; together with attempt 3 (`invalid resource handle`), this points to an intermittent CUDA host-memory mapping problem on this machine, not to the code.
- No metrics from this attempt are results. Log: `module3_edge/edge_training/runs/timing_r4a_w4c_2026-11-14.log` (gitignored).

## 2026-11-14 — Hindi phase-2 strings approved; run-4a timing test blocked by low system memory
- **Hindi:** the user (native speaker) approved the 40 phase-2 Hindi strings (distance phrases, "can't search yet", 32 object names). `HI_PENDING_REVIEW` is now empty (`module2_vision/guidance/phrases.py`), so Hindi clips may be rendered. The Hindi-gate test now sets its own pending entries.
- **Run-4a timing test** (user approved; `train_run4.py finetune --epochs 1`), two attempts, no result:
  - Model setup worked: stock YOLO26n → 49 classes, "Transferred 612/708 items" (the class layers start fresh), AMP checks passed, optimizer auto → AdamW lr 0.000189.
  - Attempt 1 (`timing_r4a_2026-11-14`, 4 workers): `MemoryError` while pickling the dataset into the Windows data-loader workers, before the first batch.
  - Attempt 2 (`timing_r4a_w2_2026-11-14`, 2 workers): trained 407/1511 batches (≈ 3.2–4.8 it/s), then a worker could not allocate 300 KiB (`_ArrayMemoryError`).
  - Cause: system commit memory. 18.7 of 23.3 GB committed with no training running (Windows Update service ≈ 4.1 GB, Steam, MySQL, others); free RAM 3–4.4 GB. Run 3 used the same data and 4 workers without this error. Not a code problem.
  - Attempt 3 (`timing_r4a_w2b_2026-11-14`, 2 workers, after the user closed heavy apps; committed memory 17.4 of 23.3 GB, Windows Update still installing): failed at the first batch with `CUDA error: invalid resource handle` in the loss. A fresh CUDA check right after (matmul + index_put) worked, so the GPU is fine. Most likely the same low-memory state (the WDDM driver also needs system commit memory); not verified.
  - Recommended next step (awaiting the user): restart after Windows Update finishes, then rerun with the usual 4 workers.
  - Logs: `module3_edge/edge_training/runs/timing_r4a*_2026-11-14.log` (gitignored). No numbers from these attempts are results.

## 2026-11-14 — All remaining code written and tested (M7b–M10), nothing run (user: "no training yet")
- **User decision (2026-11-14):** write all code and tests up to the last milestone before any training. No training, recording, clip rendering or pilot was run.
- **Commits:**
  - `487e253` M7b/M7c: `train_run4.py` (4a fine-tune stock YOLO26n → 49 classes; 4b pico-A distilled from 4a via Ultralytics' distillation, checked to build with our models); feature-aware distance head (detector neck maps pooled per box + 17 box features; cache, training, eval vs M5, board export).
  - `0f6db39` M8: edge assistant — `DistanceLocator`, estimators, `GuidanceEvent` (< 100 B), `ClipPlayer`, `render_clips` (SAPI 16 kHz, API checked with one English test clip), `edge_assistant.py`. module2: backward-compatible additions; new Hindi strings marked DRAFT (`HI_PENDING_REVIEW`).
  - `ddd6227` M9: session plan, pilot sheets (seeded, counterbalanced), consent text, analysis (Wilcoxon only from n = 6).
  - This commit, M10: `generate_phase2_tables.py` (tables 12–16, never silently replaces), `generate_phase2_figures.py` (fig_15–20, dataviz palette validated for CVD), `check_numbers.py` (every number in a document must appear in a result file), mentor-summary template.
- **Checks run on existing results (scratch output only, nothing written to `results/`):** tables 12–14 and figures 15–18, 20 regenerate from the frozen EXP-14/15/16 files. The number checker passes the EXP-16 and run-3 READMEs. It flags 3 numbers in the EXP-15 README: weight-file byte sizes from `stat`, not in any result file.
- **Tests:** module3 147 → 194, module2 210 → 212, module1 74; all pass.
- **Waiting for the user:** Hindi review (40 draft strings), approval of each training run (4a timing test first), the M9 room / volunteers / ethics question.

## 2026-11-12 — M7 done: chip fit on the Grove Vision AI V2 (EXP-16), C28–C29
- **New code** (`module3_edge/`):
  - `edge_export/grove.py`: letterbox, raw-head export, Concat→Conv rewrite, onnx2tf int8, Vela.
  - `edge_export/export_models.py`, `distance_int8.py`, `chip_fit_report.py`.
  - `edge_detectors/raw_export.py`: runs .onnx/.tflite like the board.
  - `--export-dir` in `evaluate_detectors.py` and `detection_distance.py`.
  - Tests: module3 139 → 147.
- **Two converter problems found and fixed:**
  - onnx2tf 2.3.15 garbles the C3k Concat (`/m/model.6/m.0/Concat`: inputs exact, output off by up to 6.5; found by tapping every block). Fixed by rewriting each Concat → 1×1 Conv as a sum of convs (exact). TFLite fp32 then equals ONNX to 1e-5.
  - Int8 boxes collapsed to 0 with in-graph decoding. The head is now cut before decoding (six outputs, own int8 scales); decoding + NMS run on the CPU.
- **Results** (int8, 256 × 320, Vela estimates; calibration 200 NYU-Edge v1 training images):
  - pico-A r3: 53.5 ms, 641 KiB SRAM, 708 KiB flash; mAP50-95 0.162 → 0.147 int8; NYU ≤ 2 m 0.279 → 0.259.
  - YOLO26n: 113.8 ms, 1,122 KiB SRAM, 2,345 KiB flash; 0.252 → 0.240; 0.424 → 0.398.
  - Distance MLP (features standardised on the CPU): 0.024 ms; NYU MAE 0.544 → 0.546 m.
  - All 100 % on the NPU; both detectors fit D-31.
- The board-format fp32 detectors score below M6's PyTorch numbers (pico 0.162 vs 0.166, YOLO26n 0.252 vs 0.265): fixed letterbox and one-to-many head + NMS instead of Ultralytics' rect input and one-to-one head.
- Claims C28–C29, limitation 15. Not measured on the board.
- Record: `experiments/2026-11-12_chip_fit/README.md`, `chip_fit_2026-11-12_171618.md`.

## 2026-11-12 — M7 started: Grove V2 feasibility probe (EXP-16)
- pico-A r3 and stock YOLO26n exported at 256 × 320 to int8 TFLite and compiled with Vela 5.2.0 using Himax's WiseEye2 config (`ethos-u55-64`, weights in flash, arena in SRAM).
- **Both run 100 % on the NPU.** Vela estimates: pico-A 43.8 ms / 641 KiB SRAM; YOLO26n 95.0 ms / 673 KiB SRAM. Both are inside the 200 ms target; SRAM is not the limit.
- Not final: calibration on val2017 images, no int8 accuracy yet, latency is Vela's estimate (no camera, pre/post-processing).
- Windows workarounds: Ultralytics refuses TFLite export on Windows, so `onnx2tf` is called directly; `onnx2tf` would download a pickled sample file unless local test data is passed (always passed).
- Consequence: a YOLO26n-sized model fits the Grove, so run 4 can start from pretrained YOLO26n (user to decide).
- Record: `experiments/2026-11-12_chip_fit/README.md`.

## 2026-11-12 — D-31: target the Grove Vision AI V2 only (supersedes D-27)
- User decisions after EXP-15: keep a chip budget and improve pico-A (no switch to a stock detector); M6 committed with D-30 open (`e12aaeb`); no own-camera photo collection; fit one board, the better one, with the biggest model that fits.
- Board comparison (web sources in `decisions.md` D-31): Grove V2 has an Ethos-U55 NPU and about 2.4 MB SRAM + 16 MB flash; the ESP32-S3 has no NPU (YOLO11n at 320 = 6.2 s per frame). Recommended: Grove V2. **User confirmed** Grove V2, a latency target of ≥ 5 FPS (≤ 200 ms per frame), and the start of M7, after checking the board can be worn (camera on glasses via a CSI flex cable; board, XIAO controller and battery on the temple or in a clip; about 0.35–0.41 W reported for the module running YOLO).
- Found: Vela's U55 memory mode keeps weights in flash, only the arena in SRAM, so D-27's rule overstated the Grove's limit. Stock YOLO26n is no longer ruled out on memory; NPU latency becomes the limit. To be measured with Vela in M7.

## 2026-11-12 — M6 runs complete (EXP-15); D-30 open
- All M6 runs done with pico-A run 3 weights: 10 detector × size settings (pico-A r3 224/320, YOLO26n 224/320/640, YOLOv8n 640, phase-1 best.pt, SSDLite320, Faster R-CNN MobileNet-320, Faster R-CNN R50 v2).
- **Download (user approved 2026-11-12):** Faster R-CNN MobileNet-320 weights, 77,844,807 B, hash prefix `907ea3f9` checked, into `module2_vision/weights/torch`.
- **Key numbers** (mAP50-95 val2017-49 / NYU ≤ 2 m detection at 0.25 / GFLOPs): pico-A 320 0.166 / 0.280 / 0.30; YOLO26n 320 0.265 / 0.424 / 1.08; YOLO26n 640 0.357 / 0.493 / 4.09; SSDLite 0.189 / 0.389 / 1.17.
- pico-A sits on the same accuracy-per-GFLOP line as YOLO26n; it is smaller, not less efficient. Fastest on one CPU thread (10.5 ms).
- **OwnCheck:** pico-A never finds the book or the remote (any distance, conf 0.25 or 0.10); bottle and cup are found. No deployable model finds all 4 objects at 0.25.
- **Distance MAE barely depends on the detector:** 0.40–0.48 m for every model on the 353 NYU instances all matched.
- **D-30:** the written rule rejects pico-A and falls back to YOLO26n 320, which breaks D-27 (chip budget). Recorded as open; the user decides.
- First run attempt stopped at the not-yet-downloaded MobileNet-320 before writing results; rerun with explicit `--models`.
- Record: `experiments/2026-11-10_detector_comparison/README.md` (merged CSVs, figures).

## 2026-11-12 — EXP-12 run 3 finished: pico-A r3 mAP50-95 0.171 (best pico-A)
- Run `pico_a_r3_49c_320_2026-11-09`: candidate B (635,341 deployed params), 320 px, train2014 + val2014 − val2017 (96,662 images), from scratch, all 250 epochs in 20.1 h (2026-11-09 23:40 → 2026-11-10 19:47); early stopping never triggered.
- Final validation of `best.pt` (epoch 249) on val2017-edge49: P 0.459, R 0.274, **mAP50 0.267, mAP50-95 0.171** (run 2: 0.168 / 0.0998). Better for all 49 classes; bottle 0.032 → 0.074, cup 0.062 → 0.122, remote 0.007 → 0.031, book 0.0035 → 0.021.
- Still rising slowly at epoch 250 (not converged). Small objects stay weak (spoon, hair drier below mAP50 0.02).
- Three changes at once vs run 2 (width, input size, data), so the gain is not attributed to one of them. No claim yet; M6 (EXP-15) decides fitness for the assistant.
- Run 3 replaces run 2 as the pico-A weights for M6. GPU now idle, so M6 latency can run.
- Record: `experiments/2026-11-07_pico_a_training/run3_2026-11-09/README.md` (results.csv, args, meta, curves, per-class CSV).

## 2026-11-10 — M7 toolchains installed (user approved A + B)
- **A, main `.venv`:** `onnx` 1.21.0 and `onnxslim` 0.1.99, plus `ml_dtypes` 0.6.0 as a dependency.
  - 1.21.0 is the newest `onnx` with a Python 3.13 Windows wheel (1.23.2 has none).
  - The dry run showed no change to installed packages.
  - Pinned in `requirements.txt` with the existing `onnxruntime` 1.31.0.
- **B, new `.venv-chip` (Python 3.13):** TFLite int8 export plus Arm Vela 5.2.0 for the Grove Vision AI V2 (Ethos-U55).
  - Packages: tensorflow 2.21.0, tf_keras 2.21.0, ai-edge-litert 2.3.0, onnx2tf 2.3.15, protobuf 6.33.6, CPU torch 2.11.0, ultralytics 8.4.172.
  - Separate because TensorFlow needs protobuf < 7; `.venv` keeps 7.36.2 (checked after the install).
  - `onnx2tf`'s own pins (numpy 1.26.4, TF 2.19) have no Python 3.13 Windows wheels; pip tried to build numpy from source and failed. So `onnx2tf` was installed with `--no-deps`, as Ultralytics' exporter does.
  - Versions and rebuild steps: `requirements-chip.txt`. All imports and `vela --version` checked.
- **C not installed:** ESP32-S3 / esp-ppq would need a second Python (3.11 or 3.12).

## 2026-11-10 — M6 started: detector-comparison code ready, EXP-11 cross-check passed (EXP-15)
- **New code:**
  - `edge_detectors/wrappers.py`: Ultralytics + torchvision, exact 49-name mapping, refuses downloads while offline.
  - `edge_bench/evaluate_detectors.py`: Ultralytics' matching and AP, tested equal.
  - `edge_bench/profile_models.py`: FlopCounterMode, latency; refuses while the GPU is busy.
  - `edge_bench/detection_distance.py`: detection rate per distance band + M5 distance per detector.
  - `edge_bench/plot_tradeoff.py`.
  - `rows.py` refactor; module3 tests 128 → 139.
- **Cross-check passed:** stock YOLOv8n at 640, val2017, 15 classes: mAP50 0.4894 vs EXP-11's 0.496 (±0.01). 49 classes: mAP50 0.4562, mAP50-95 0.3222.
- **Fixed during testing:** profiling first counted the unfused training model (pico 414 K params); it now uses the network `predict()` runs (354,365).
- **Observed in a smoke test (not a result):** pico-A run 2's scores mostly fall below the app's 0.25, so final runs report 0.25 and 0.10.
- **Torchvision weights downloaded** (user approved): SSDLite320 (14.1 MB) and Faster R-CNN R50-FPN v2 (175.2 MB), hashes checked, into `module2_vision/weights/torch`. The optional MobileNet-320 was not downloaded.
- **Waiting for:** pico-A run 3 to finish and an idle GPU for latency.
- Record: `experiments/2026-11-10_detector_comparison/README.md`.

## 2026-11-10 — M5: distance model and baselines (EXP-14), C25–C27, D-29 draft
- **New code** in `module3_edge/edge_distance/`:
  - `baselines.py` (B0 area rule)
  - `model.py` (1,665-param MLP + close-range guard)
  - `rows.py`, `train_distance.py`, `detect_nyu.py` (YOLO26n on NYU test)
  - `metrics.py`, `eval_distance.py`
  - config: `CLOSE_RANGE_*`, `DISTANCE_RUNS_DIR`
  - tests: module3 118 → 128
- **Training:** CPU, about 10 s per model; runs `edge_distance/runs/2026-11-10_000949_{plain,jitter}` (gitignored).
- **Results (MAE in metres, ours vs pinhole B2 vs area B0):**

  | Test set | ours | B2 | B0 |
  |---|---|---|---|
  | NYU test, 49 classes | 0.52 | 1.35 | 0.61 |
  | NYU, YOLO26n boxes | 0.49 | 0.98 | 0.53 |
  | OwnCheck (guard "prior") | 0.51 | 0.68 | 0.86 |

  - LOCO: 15/16 held-out classes beat B2.
  - The guard is needed on our camera: without it, within-reach recall is 0.
  - B2 alone is best at ≤ 0.75 m.
  - The OwnCheck gain is mostly the flat book.
  - Jitter gives no benefit.
- Claims C25–C27 added; limitation 14; D-29 (arrival by distance) recorded as a **draft**.
- Record: `experiments/2026-11-10_distance_model/`.

## 2026-11-09 — M4: NYU-Edge v1 and OwnCheck v1 frozen (EXP-13), size table v2, distance features
- **`edge_data/freeze_datasets.py` (new):** both datasets frozen with manifests (SHA-256 of every file, image/frame digests). A frozen version is never changed.
- **NYU-Edge v1:** 22,897 instances after D-26, which dropped 82 at 10.0 m and 2,098 beyond 5 m.
  - Splits: train 10,591 / val 1,998 / test 10,308.
  - Nothing ≤ 0.45 m; 12 instances in 0.45–0.75 m.
- **OwnCheck v1:**
  - 28 usable placements, 594 object frames, 104 empty frames.
  - Empty-placement detections judged by the agreed rule: 303 real, 163 false alarms, 8 unjudged, 3 person.
- **Size table v2** (`class_sizes_nyu_v2.csv`): the same rule as v1 on NYU-Edge v1, so D-26 applies. 49-class sizes move by 1–4 % (bed width +9.7 %); still 24/49 classes with a size. v1 kept; `SIZE_TABLE_PATH` → v2.
- **New code:**
  - `edge_distance/features.py`: 17 features (box geometry, edge flags, log pinhole priors, confidence, class size, size-unknown fallback = median size).
  - Config: `NYU_MAX_DISTANCE_M`, `DISTANCE_EVAL_BANDS`, `distance_band()`.
  - Tests: module3 106 → 118.
- **Found:** NYU's remote size describes a remote lying flat, but in S1 the remote was upright, so its height prior will be off (an M5 caveat).
- Record: `experiments/2026-11-09_distance_data_v1/` (EXP-13). Run 3 at epoch 3 (mAP50-95 0.026, warm-up), about 290 s/epoch.

## 2026-11-09 — EXP-12 run 3 started (250 epochs, laptop)
- The user approved the full run: pico-A run-3 config (candidate B), 320 px, train2014 + val2014 − val2017 (96,662 images), from scratch, 250 epochs, patience 50, RTX 3050.
- Started 23:40:07 as a separate process (PID 58944); estimate about 22 h.
- Run name `pico_a_r3_49c_320_2026-11-09`. Record: `experiments/2026-11-07_pico_a_training/run3_design_2026-11-09/README.md` §4.

## 2026-11-09 — Run-3 data built; timing test started
- **val2014:**
  - downloaded (6,645,013,297 B; resumed once after a low-memory stop);
  - size, entry names and CRC checked;
  - 40,504 images unpacked to `data/raw/coco2014/val2014/`.
- **`build_coco_run3.py`:** `data/yolo_coco2017train_edge49/` with 96,662 images and 624,524 boxes, all hard-linked. Report: `module3_edge/edge_training/build_report_run3_2026-11-09_230253.json`.
- **1-epoch timing test** (user approved): `train_pico.py --config pico_a_r3 --train-set coco2017train --imgsz 320 --epochs 1 --name timing_r3_2026-11-09`.
  - **314 s per epoch** (RTX 3050, batch 64, 1.78 GB GPU memory) → 200 epochs ≈ 17.4 h, 250 ≈ 21.8 h (up to +20 % while the laptop is in use).
  - Image loading is probably the limit (Ultralytics' "slow image access" warning).
  - The full run waits for the user's OK.

## 2026-11-09 — Run-3 setup: one long run on the laptop, data builder and config written
- **User decisions:**
  - Train run 3 on the laptop (RTX 3050) now, not wait 5 days for the cluster's single A100. The A100 is kept for side runs; the MacBook Air M5 is not used for training.
  - One long run from scratch, about 200 epochs: not a continuation of run 2.
  - val2014 image download approved (6.6 GB, running).
- **Code:**
  - `edge_training/pico_a_r3.yaml` (candidate B: 709,492 params, 635,341 deployed)
  - `edge_training/build_coco_run3.py` (train2014 + val2014 − val2017)
  - `train_pico.py --config / --train-set` options
  - `make_data_yaml.py` run-3 path
  - module3 tests 100 → 106
- **Dry run on the annotations:** 96,662 training images, 624,524 boxes (+43 % images); no val2017 id in the training set.
- **Next:** unpack val2014, build the data, a 1-epoch timing test, then the run (needs the user's OK). Record: `experiments/2026-11-07_pico_a_training/run3_design_2026-11-09/README.md` §4.

## 2026-11-09 — M3: user review of S1 done
- **Object placements:** 28/28 usable (27 accepted, P28 redrawn, none unusable).
- **Empty placements:** the user's answers were inconsistent across frames for the side-table cup and the pen holder ("vase"). Rule agreed with the user:
  - cup and bed = real objects
  - pen holder `vase` and chess-board `book` = false alarms

  The rule is applied in the analysis; `labels_reviewed_2026-11-09_201132.csv` stays unedited.
- **Training hardware (discussion, no decision yet):** the cluster has a single A100 (access in about 5 days). Laptop estimate for run 3: about 1.5–2 days (not measured). The user also has a MacBook Air M5.
- Record: `experiments/2026-11-07_owncheck/README.md` §Review.

## 2026-11-09 — M3: autolabel run on S1; review tool ready
- New `module3_edge/edge_data/autolabel.py` (target = box of the target class nearest the centre column; ignores `person` on empty placements) and `edge_data/review_boxes.py` (user review of frame 1). 9 new tests (`tests/test_owncheck_labels.py`); module3 91 → 100, all passing.
- **YOLO26n@640 on S1 (803 frames, CPU):**
  - Bottle, cup and book: a target box in every frame.
  - Remote: 21/21 frames at 0.30 and 0.40 m; then 8/21 (0.50 m), 14/21 (0.75), 18/21 (1.00), 21/22 (1.50), 9/21 (2.00), with confidences 0.11–0.22.
  - Empty placements: 474 boxes (cup, book, bed, vase); the cup and the bed are real objects.
  - Not reviewed yet; not a pico-A result.
- Record: `experiments/2026-11-07_owncheck/README.md` (Autolabel section). Files: `data/edge_dataset/owncheck/S1/labels_2026-11-09_182642.*` (gitignored).

## 2026-11-09 — M3: own-camera session S1 recorded (deviations accepted)
- The user recorded all 33 placements (28 objects + 5 empty), none skipped: 38 attempts (P01 ×3, P02, P27, P28 ×2), 803 frames, edge warning never fired. Lens 0.26 m, stand top 0.12 m (as entered), level 0°. Data gitignored in `data/edge_dataset/owncheck/S1/`.
- **Deviations, found by Claude on a sample of frames:**
  - Hand-held objects at 0.30 m.
  - The remote is held in every clip checked.
  - The user is partly in view in some frames.
  - The stand is books, and the target book lies flat.
  - Leftover bottle on the bed; a cup and bottle on the side table, including in the empty placements.
- **The user decided not to re-record** (hands and objects are supports). The autolabel step will therefore pick the target-class box nearest the centre line (not the highest-confidence box), ignore `person`, and exclude real objects from the empty-placement false-alarm count.
- **User observations:**
  - At 0.30 m the frame is too small for the objects, so 0.30 m results will be reported separately.
  - The live YOLO26n preview found every object except the remote when far (informal, not measured).
- Record: `experiments/2026-11-07_owncheck/README.md` (new), `SETUP.md` filled in. Next M3 steps (autolabel, review) need the user's OK.

## 2026-11-09 — Operator support on ESP32-S3 and Grove Vision AI V2 (web check)
- All pico-A operators are supported by ESP-DL (ESP32-S3) and by Vela 5.2.0 for the Ethos-U55 (Grove V2), except the end-to-end box selection: **TopK is supported by neither the Ethos-U55 nor TensorFlow Lite Micro**, and Gather not by the Ethos-U55. Plan: export without the in-graph selection and do it in firmware (1,680 anchors at 256 × 320; no NMS needed).
- On the ESP32-S3, speed is the binding limit: Espressif's ESPDet-Pico runs at ≈ 0.75 s per GFLOP (126 ms at 0.17 GFLOPs); YOLO11n at 320 takes 6.2 s. Estimate for candidate B at 256 × 320: ≈ 0.22 s (≈ 1 s if it behaves like YOLO11n). Not measured.
- Record and source URLs: `experiments/2026-11-07_pico_a_training/run3_design_2026-11-09/README.md` §3. No code, no tools installed.

## 2026-11-09 — Run-3 design: board budget (D-27), online mode (D-28), candidate sizes, run 2 at 320
- **User decisions:** (1) one long training run instead of a third continued run, with more data (COCO 2017 train equivalent = train2014 + val2014 − val2017: +28,957 images, ≈185 K boxes for the 49 classes, counted from `instances_val2014.json`; val2014 images not downloaded yet) and a 320 px input; to be trained on the college cluster (access in about 5 days). (2) **D-27:** every on-device model must fit both the ESP32-S3 (512 KB SRAM + PSRAM) and the Grove Vision AI V2 (2.5 MB SRAM, no PSRAM). (3) **D-28:** optional online mode that uses the strongest available model when connected, our models otherwise (amends D-22; conditions proposed, to be confirmed).
- **Candidate sizes** (`module3_edge/edge_training/profile_candidates.py`, new, 6 tests): deploy params, GFLOPs and an int8 working-memory estimate for 7 pico-A variants + stock YOLO26n at 224, 256 × 320 and 320. Peak memory is always at the first layer (input + first conv), so widening only the deep layers (`max_channels` 1024) costs no working memory. Fit both boards: current pico-A, B (deep ×2, 635 K deploy params, 0.30 GFLOPs) and E (B with 2 blocks, 766 K, 0.36 GFLOPs) at 256 × 320 (409,600 B peak). Plain 1.5× width does not fit the ESP32-S3 SRAM; stock YOLO26n does not fit the Grove V2. 320 × 240 is not a valid input (stride 32), so the QVGA frame is padded to 256 × 320.
- **Run 2 at 320 without retraining** (`module3_edge/edge_training/val_sizes.py`, new): mAP50-95 0.1008 (224) → 0.1063 (320), recall 0.178 → 0.202; small/mid objects gain (bottle 0.030 → 0.048, cup 0.063 → 0.083), large ones lose (bed, dining table, cat), as expected from the 224 training size.
- Record: `experiments/2026-11-07_pico_a_training/run3_design_2026-11-09/README.md`. Planned decision IDs shifted again in `WORK.md` (arrival draft D-29, detector D-30). No training, no claim.

## 2026-11-09 — EXP-12 run 2 finished: pico-A mAP50-95 0.0998 (run 1: 0.0899)
- pico-A run 2 (continued from run 1's `best.pt`, 100 epochs, patience 30) ran all 100 epochs; early stopping never triggered and the best epoch is the last one. Final validation on `yolo_val2017_edge49` at 224: P 0.424, R 0.180, mAP50 0.168, mAP50-95 0.0998 (run 1: 0.425 / 0.161 / 0.153 / 0.0899). 41 of 49 classes improved; book, remote, utensils, toothbrush, hair drier stay below mAP50 0.02.
- Still rising at the end (+0.005 mAP50-95 in the last 10 epochs). Epochs 47–48 took ~6 h together (pause, cause not recorded), so it ended 2026-11-08 10:37, not ~05:00 as estimated.
- Run 2 is the better run; M6 will use its `best.pt` unless a later run beats it. Record: `experiments/2026-11-07_pico_a_training/run2_2026-11-07/README.md` (results.csv, args.yaml, per-class CSV copied there). M3 paused at the user's request (recorder ready, nothing recorded yet).

## 2026-11-08 — M3 started: user decisions, D-26, recorder ready
- **User decisions (after the M2 report):** (1) own-camera check distances 0.30, 0.40, 0.50, 0.75, 1.00, 1.50, 2.00 m (0.30 and 0.40 added so within reach is tested; NYU has nothing below 0.72 m) → 28 placements + 5 empty; recorder warns when the box touches the image edge. (2) M5 gets a close-range guard (prior alone or blended below ≈ 0.75 m), reported with and without it. (3) **D-26:** drop the 82 instances at 10.0 m and all beyond 5.0 m before freezing NYU-Edge v1 (M4). (4) Objects: bottle, cup, book, remote (all have a NYU size). WORK.md M3–M5 updated; planned decision numbers shifted (arrival draft D-27, detector D-28).
- **Code:** `edge_data/make_schedule.py` (checks each object has a size), `edge_data/record_placements.py` (logic separate from the window; live YOLO26n on CPU via module2's `YOLODetector`, edge warning, attempts per placement); config `OWNCHECK_*`, `RECORD_*`, `EDGE_WARN_MARGIN_PX`. Tests module3 74 → 85.
- **Schedule written:** `data/edge_dataset/owncheck/schedule.csv` (33 rows). Smoke test: camera opens at 640 × 480, YOLO26n on CPU ≈ 63 ms per frame (median of 10; no frame saved).
- **Protocol:** `experiments/2026-11-07_owncheck/PROTOCOL.md`. Geometry note: at 0.30 m the camera sees only ±0.136 m around lens height (vertical half-angle ≈ 24° from fy), so objects go on a stand with their centre near lens height; the camera is not tilted.

## 2026-11-07 — M2 done: NYU Depth V2 prepared (D-25); pico-A run 2 started (EXP-12)
- **NYU Depth V2 verified:** sizes match (`nyu_depth_v2_labeled.mat` 2,972,037,809 B, `splits.mat` 2,626 B, toolbox zip 30,990 B); SHA-256 recorded. Toolbox extracted and read as text only. Dataset page fetched: `rawDepths` = projected onto the RGB plane, Kinect non-linearity removed, metres, not filled; `depths` = filled (Levin et al. colorization). h5py 3.16.0 + scipy 1.18.1 installed (user approved), pinned in `requirements.txt`.
- **Reader:** `module3_edge/edge_data/nyu_reader.py`. MATLAB v7.3 axes are reversed in h5py (`images` 1449×3×640×480 → transpose); previews of images 0 and 700 **confirmed by the user**.
- **Built `data/nyu_edge/`** (`build_nyu_edge.py`, 70 s): 1,449 PNGs, `camera.json` (parsed from `camera_params.m`: fx 518.858, fy 519.470), crop region rows 44–470 / cols 40–600 (from `get_projection_mask.m`), splits 673 train / 122 val (scene-grouped, 32 scenes) / 654 test (795 + 654 asserted), **25,077 kept instances** (9,547 excluded for < 50 % valid depth, 440 for < 100 px; every exclusion listed).
- **Finding:** no kept instance is closer than **0.72 m** (raw depth floor ≈ 0.71 m in a 29-image sample); 0 instances within reach (≤ 0.45 m), 12 below 0.75 m. 82 instances at exactly 10.0 m (= `maxDepth`, likely clipped), flagged for M4. Consequence: within-reach accuracy can only come from the own-camera check (M3), whose planned distances start at 0.50 m. Raised with the user in the M2 report.
- **Mapping (user approved):** 32 exact + 41 near matches → 73 NYU names on 44 EDGE classes; no NYU data for sandwich, broccoli, carrot, pizza, donut, cake.
- **Size table:** `module3_edge/edge_data/class_sizes_nyu_v1.csv` (train split, no border boxes, n ≥ 10): sizes for 24 of 49 EDGE classes (e.g. bottle 0.186 × 0.075 m, cup 0.118 × 0.090 m); laptop and cell phone unknown (too few instances).
- **Report:** `experiments/2026-11-07_nyu_edge_dataset/` (README, `nyu_edge_report_2026-11-07_235428.json`, per-class CSVs, distance histogram). **D-25** recorded. Not frozen yet (NYU-Edge v1 = M4).
- **pico-A run 2 (EXP-12, user approved):** from run 1's `best.pt` (708/708 tensors transferred), 100 epochs, patience 30, same data and settings; new `--init-weights` / `--patience` options in `train_pico.py` (+5 tests). Started 23:41 in the background; ≈190 s/epoch. `experiments/2026-11-07_pico_a_training/run2_2026-11-07/`.
- **Tests:** module1 74, module2 210, module3 52 → 74 (17 NYU-Edge, 5 train_pico). Next IDs: D-26, EXP-13, C25.

## 2026-11-07 — M1 done: pico-A trained (EXP-12), calibration accepted
- **pico-A 90-epoch run finished** 17:13 (6.733 h measured vs 5.6 h estimated; slower while the laptop was in use; no interruption). Final validation of `best.pt` (= epoch 90) on `yolo_val2017_edge49`: **mAP50 0.153, mAP50-95 0.0899**, P 0.425, R 0.161. Still rising at the last epoch (not converged). Best classes toilet / bed / pizza / tv / person (mAP50-95 0.23–0.32); 8 classes with recall 0 (handbag, wine glass, spoon, remote, toaster, scissors, hair drier, toothbrush). Artifacts: `experiments/2026-11-07_pico_a_training/` (results.csv, args.yaml, meta, curves, `per_class_val2017_edge49_2026-11-07.csv`). Weights gitignored in `module3_edge/edge_training/runs/`. No claim yet; the comparison is M6 (EXP-15).
- Calibration and the board check are in the entry below. Tests: module1 74, module2 210, module3 52.

## 2026-11-07 — M1 in progress: module3_edge, 49-class data, pico-A training started (D-24, EXP-12)
- **module3_edge/ created** (packages `edge_*`): config (env-overridable tunables, offline flags), pinhole distance prior (`edge_distance/priors.py`), calibration tools (`edge_calib/`: checkerboard PNG, `calibrate_camera.py`, `check_board_distance.py`, `open_camera()` that refuses a resolution other than the calibrated one), 49-class list, subset builder, `pico_a.yaml`, `train_pico.py` (with `--resume`). 52 tests (36 at first; 16 added with `--pattern`).
- **49-class data (D-24):** train2014 → 67,705 images / 439,507 boxes; val2017 → 5,000 images (932 background) / 26,779 boxes; no image-id overlap (checked first). `module3_edge/edge_training/build_report_2026-11-07_100402.json`.
- **pico-A:** 414,228 params, 0.1957 GFLOPs at 224 (plan range met). Size by class count saved (`pico_a_size_by_classes_2026-11-07.json`).
- **Timing test:** 1 epoch = 225.18 s (train + val). User chose 90 epochs (estimate ≈ 5.6 h); run started 10:29 as a separate process. `experiments/2026-11-07_pico_a_training/` (EXP-12; results pending).
- **Found on the way:** OpenCV 5 returns checkerboard corners as N × 2 (OpenCV 4: N × 1 × 2), normalised in `find_corners`; Ultralytics' AMP check would download `yolo26n.pt` offline, pointed at the local copy instead.
- **Calibration board changed (user decision):** a wooden 8 × 8 chess board (7 × 7 inner corners) instead of a printout. `calibrate_camera.py` and `check_board_distance.py` gained `--pattern COLSxROWS` (default 9x6); the pattern is saved in the calibration JSON and in each `board_check_*.json`, and the check refuses a pattern different from the calibration's. For a square pattern OpenCV may report the corners turned by 90° between views; intrinsics are unaffected, and `board_distance()` now uses the mean of the two board sides with (fx + fy) / 2 so the 100 cm check is the same in either orientation. 16 new tests (parsing, 7 × 7 detection, distance after a 90° turn, calibration with mixed corner order); module3 52 tests. Fallback if the board isn't detected: an A4-sheet reference method, not written yet (`WORK.md` M1 step 3).
- **Calibration, attempt 1 failed (wooden 7 × 7 board):** rms 1.883 px (limit 1 px), fx 517.2, fy 509.6, 20 views. Cause: the folding board bent at the hinge (not flat), and one view was nearly edge-on. Not saved. Its 20 photos (`module3_edge/edge_calib/frames/2026-11-07_145404/`, gitignored, never committed) were **deleted on the user's request** because they showed the room and a person; checked first that the saved calibration doesn't reference them.
- **Calibration, attempt 2 accepted (default 9 × 6 checkerboard on a spare laptop screen, 25.5 mm squares):** rms 0.133 px, fx 531.1, fy 530.6, cx 328.3, cy 241.1, 20 views → `module3_edge/edge_calib/camera_0_640x480_2026-11-07.json` (frames `edge_calib/frames/2026-11-07_152625/`, gitignored, kept). **100 cm board check: PASS twice, 103.2 cm and 103.6 cm** (+3.2 %, +3.6 %; tolerance ±15 %): `edge_calib/board_check_2026-11-07_153153.json`, `_153205.json`. This checks the calibration on a flat board only; it is not an object-distance accuracy result. A4 fallback not needed.
- Setup sheet for M3: `experiments/2026-11-07_owncheck/SETUP.md`.

## 2026-11-07 — Phase 2 (TinyReach) starts; M0 cleanup (D-22, D-23)
- **Direction (D-22):** after the mentor's second review, phase 2 builds our own tiny detector (pico-A, 49 indoor COCO classes) and a distance model under a microcontroller budget, laptop build first; speech unchanged; cloud rejected. D-16's "offline as USP" framing superseded. Plan: `paper_notes/WORK.md` (M0–M10) and `paper_notes/EXPLANATION.md` (copied from the user's plan files).
- **Phase 1 frozen:** pending files committed on `main` (`1e3bf14`, paper draft v1, viva prep, demo session logs) and tagged **`v1-offline-laptop`**. New branch `feature/tinyreach`; `paper/prep` merged into it (`735cb01`; conflicts in `LOG.md`, `README.md`, `todo.md` resolved by keeping both sides).
- **Cleanup (D-23, user approved):** groups A–J removed from the working tree (caches; duplicate result files, checked by SHA-256; the Stage-1 cloud ASR benchmark; the Sarvam backend; rejected open-vocabulary weights and trial tools; RefCOCO, notebooks, COCO 2017 zips; phase-1-only research files, fig_01–13, tables 01–08; merged local branches). Everything stays at the tag and in the user's backup zip. Moved, not deleted: `openvocab_benchmark_2026-10-23.csv` (4 extra CPU rows, not identical to the EXP-06 copy) → `experiments/2026-10-23_open_vocab_comparison/openvocab_benchmark_2026-10-23_with_cpu_rows.csv`; three informal session logs → `experiments/2026-10-28_informal_demo_sessions/` (README: not citable).
- **Code changes:** `create_transcriber()` accepts only `whisper`; `.env` loading removed (nothing needs it); `OpenVocabDetector` keeps only the `yoloe` kind (old kinds raise a clear error); `multilingual_benchmark.py` lost `sarvam` / `--allow-cloud`. `requirements.txt`: `sarvamai`, `python-dotenv`, `jiwer`, `ipykernel` removed.
- **Tests:** module1 126 → 74, module2 226 → 210, all passing (removed tests covered deleted code).
- **Docs:** `README.md` (this folder), `results/MANIFEST.md`, `REPRODUCIBILITY.md` rewritten for what remains; removal notes added to historical records (dataset, baselines, EXP-05/06/07/08/10 READMEs, paper draft README, claims C1/C3 evidence). Older LOG and decision entries keep their original paths.
- **Results affected:** none. Next IDs: D-24, EXP-12, C25.

## 2026-10-27 — Paper draft v1 written
- **What:** first full draft in IEEE conference format, following the faculty blueprint (Abstract, Introduction with RQ1–RQ4, Literature Survey with a related-work table, Methodology phase by phase with comparison tables and 4 algorithms, Results and Discussion, Conclusion with limitations and future work, 30 references). `paper/2026-10-27_draft_v1/` (`main.tex`, `references.bib`, `figures/`, `README.md`).
- **Figures:** new script `results/scripts/generate_paper_figures_v1.py` (8 figures from the frozen EXP-03/05/06/08/09/10 files, including an updated full-system architecture diagram replacing the Stage-1 fig_01 for the paper). Writes only into the draft folder; `research/figures/` unchanged.
- **Literature:** 30 references, 9 confirmed by web search this session (YOLOE ICCV 2025, MobileCLIP CVPR 2024, Vistaar Interspeech 2023, NavCog, Kacorri CHI 2017, Tapu 2020, Kuriakose, Bourne 2021, Xie 2024); the rest are standard references written from memory and marked in the .bib.
- **Corrections carried into the paper:** RefCOCO 133,784 unique expressions (not 267,568); title no longer says "grounding" (D-08); detector mAP reported with its leakage caveat (C4).
- **New reading of an existing artifact:** the EXP-03 normalised confusion matrix shows class confusions cup↔bowl (0.24/0.19), bottle↔cup (0.17–0.18), chair↔couch (0.26), laptop↔tv (0.23), backpack↔suitcase (0.20) and 0.28 of cell phones missed as background. Used in §IV-C; no new experiment.
- **Not done:** the draft has not been compiled (no LaTeX on the laptop; compile on Overleaf). Open points are marked `[VERIFY: …]` and listed in the draft README.

## 2026-10-27 — D-05 kept for the evaluation demo
- **User direction:** the faculty evaluation on 2026-10-28 needs the project's own fine-tuned model, so `main` keeps it as the default. Switch to stock YOLOv8n after the evaluation, for the paper (`decisions.md` D-05, `paper_notes/todo.md`).

## 2026-10-27 — EXP-11: stock YOLOv8n beats the fine-tuned model on clean data (R2)
- **Download:** COCO val2017 images + 2017 annotations (user approval; succeeded on the user's phone hotspot after the college network cut the transfers). Sizes and MD5s match the published values; `data/raw/coco2017/`.
- **Run:** `module2_vision/training/evaluate_baseline.py` on all 5,000 images (19,185 boxes of the 15 classes). Stock `yolov8n.pt` mAP50 0.496 / mAP50-95 0.348 vs fine-tuned 0.444 / 0.310; stock ahead on every class (suitcase −0.145, person −0.017); both 6.7 ms per image.
- **Consequences:** C4 superseded by C24; C6 (desk) contradicted; limitation 2 rewritten; D-05 under review. The app default is unchanged until the user decides.
- **Links:** `experiments/2026-10-27_detector_baseline_val2017/`, `paper_notes/claims_and_limitations.md` C4, C6, C24; `decisions.md` D-05.

## 2026-10-27 — Related work drafted
- **What:** 14 references added to `references/references.bib`: assistive apps (Lookout, Seeing AI Find My Things, Be My AI), research on object finding and visual questions for blind users (VizWiz 2010/2018, Kacorri 2017, ORBIT, Find My Things ASSETS 2023 / CHI EA 2024, NaviSense, AIDEN, RoboFind), Indian-language ASR (Vistaar, IndicVoices). Reading notes in `references/README.md`; section 2 draft in `paper_notes/related_work_draft.md` with a positioning table.
- **Caveats:** notes are from abstracts, title pages and project pages only. 7 bibliography fields (mostly author lists typed from memory) are marked `VERIFY`. The comparison table has "not stated in abstract" cells for NaviSense and AIDEN.
- **Positioning:** on-device detection and guidance to an object are not new (Lookout, Find My Things). Claim only the measured combination: free voice request in Hindi or English, offline at every stage, no teaching step.

## 2026-10-27 — References checked; COCO val2017 download blocked
- **References:** all 8 entries in `references/references.bib` were checked against publisher, proceedings or project pages, and corrected: pages, DOIs and volumes added; Ultralytics re-keyed and author order fixed per its `CITATION.cff`; Sarvam now cites its docs with an access date. Added YOLOE (ICCV 2025), YOLO-World (CVPR 2024), Ultralytics YOLO26 (arXiv 2606.03748, describes YOLOE-26) and faster-whisper. Details in `references/README.md`. Related work not yet searched.
- **R2 download:** three attempts to fetch COCO val2017 from images.cocodataset.org failed. Both zips were cut off at about 41 KB ("connection reset"), HTTPS failed the certificate check, and later requests got HTTP 403 (annotations; also via Windows BITS). Partial files are in `data/raw/coco2017/_zips/`. No result affected.

## 2026-10-27 — Requests detected as Urdu get Hindi replies (D-21)
- **What (user's choice, option A):** `choose_reply_language()` maps a recogniser language of `ur` to Hindi when replies follow the spoken language. Fixes the English replies seen in C23. A forced `REPLY_LANGUAGE` still wins; the log keeps `ur`.
- **Tests:** module2 225 → 226 (`tests/test_phrases.py`).
- **Results affected:** none recorded (EXP-08 measures object accuracy; EXP-09 set the language explicitly). Hardware check in auto mode pending.
- **Links:** `decisions.md` D-21, `module2_vision/guidance/phrases.py`.

## 2026-10-27 — R2 evaluation script ready (not run: needs val2017)
- **What:** `module2_vision/training/evaluate_baseline.py` compares the fine-tuned 15-class model with stock `yolov8n.pt` on the same 15 classes of COCO val2017, which neither was trained on (the EXP-03 hold-out overlaps train2017, the reason C4 is ⚠). It writes two label sets (15-class and COCO-80 indices) over the same images, runs `model.val()` (conf 0.001, IoU 0.7, 640 px, batch 1), and saves `training/eval/baseline_val2017_<date_time>.csv/.json`. Ultralytics scores only classes that have labels, so the stock model's other 65 classes don't enter the means.
- **Tests:** module2 220 → 225 (`tests/test_evaluate_baseline.py`: box conversion, crowd/empty boxes, background images, index spaces, class list = `dataset.yaml`).
- **Pending:** download approval for val2017 images (~0.8 GB) + 2017 annotations (~0.25 GB); then run, add an experiment folder, and decide D-05.

## 2026-10-27 — Paper preparation: tables 09–11, fig_14, C11 dropped, Hindi detected as Urdu (C23)
- **Branch:** `paper/prep` (main stays demo-ready).
- **Tables:** new `results/scripts/generate_offline_tables.py` writes `table_09_offline_asr_exp08.md`, `table_10_offline_sessions_exp09.md`, `table_11_edge_feasibility_exp10.md` from the frozen CSVs in `experiments/`. All numbers match C18–C22. Tables 01–08 untouched.
- **Figure:** new `results/scripts/generate_architecture_figure.py` draws `figures/fig_14_system_architecture.png` (current offline system). fig_01 (Stage 1) is kept.
- **Finding (C23):** EXP-08 per-clip data show that without the language given, Whisper large-v3 detects 21 of 60 Hindi clips as Urdu (36 hi, 3 other). All 21 still give the right object, but the reply language follows the detected language (D-17). The user's informal sessions after EXP-09 (most likely; 4 unnamed log rows, default `ASR_LANGUAGE=auto`) show it happening: 3 of 4 detected as `ur`, replies in English. The shipped default `auto` doesn't match D-15 (language given). Limitation 13 added; no code changed (decision pending, `paper_notes/todo.md`).
- **Corrections:** C11 dropped (no saved artifact). RefCOCO counts in `PAPER_RESULTS_DISCUSSION.md` halved to the unique values (133,784 expressions; 113,335 spatial-term occurrences), with a note at the top of the file.
- **Housekeeping:** `todo.md` brought up to date (C10 already re-measured, merge done, `_to_delete/` gone); `outline.md`, `results/MANIFEST.md`, `README.md` updated.
- **Links:** `results/tables/table_09..11`, `figures/fig_14_system_architecture.png`, `paper_notes/claims_and_limitations.md` C11, C23, limitation 13; `experiments/2026-10-27_offline_end_to_end/README.md` (informal sessions).

## 2026-10-27 — C19 passed (network off confirmed); repo prepared for paper writing
- **Network off:** the user confirmed Airplane mode and Wi-Fi were off for all EXP-09 sessions, and `Test-NetConnection` printed `False`. `observations.csv` updated; **C19 is now citable** (functional, one tester, one desk). The "don't claim offline operation" warning was replaced by a narrower one (not on phones; GPU needed, C22).
- **Paper preparation:** `paper_notes/outline.md` rewritten for the current system (offline + multilingual + open vocabulary; it still described Sarvam and only EXP-01–05). `paper_notes/todo.md` and `IMPLEMENTATION_ROADMAP.md` updated (R4 and R9 done; watch-on-table plan added as R10, proposed). New mentor summary: `paper_notes/MENTOR_SUMMARY_2026-10-27.md`.
- **Links:** `experiments/2026-10-27_offline_end_to_end/`, `paper_notes/claims_and_limitations.md` C19.

## 2026-10-27 — EXP-09 re-run: watch and keys arrive after the fix
- **What:** the user re-ran E4/E5/H4/H5 (worn watch, keys on the desk; English and Hindi) with commit `5b1c847`. All 4 ended `arrived` (10.3–24.3 s). Recognition 1.17–1.33 s after the request; the 7.4–8.1 s model load now happens before the prompt.
- **Overall:** final configuration 10/10 sessions arrived, 14/14 targets heard correctly. `observations.csv` filled in from the logs and the tester's verbal summary (exact wording not recorded).
- **Pending:** the tester's confirmation that the network was physically off (C19).
- **Next question raised by the user:** a watch lying on a table is detected far worse than a worn one (EXP-06: 0 % at 0.25), yet a table is where a blind user would look for it. Plan only, nothing changed yet.
- **Links:** `experiments/2026-10-27_offline_end_to_end/` (`session_latency_2026-10-27_022725.csv`, `observations.csv`).

## 2026-10-27 — EXP-09 run 1: offline sessions; two bugs fixed (arrival for small objects, speech-model load)
- **Run:** the user ran the 10 scenario sessions (5 objects × English/Hindi), `OFFLINE_MODE` on, Whisper large-v3 on CUDA. 10/10 targets heard correctly; 6/6 closed-set sessions ended `arrived` (5.8–31.3 s). The 4 watch/keys sessions had to be stopped with Q, although "directly in front of you" was spoken.
- **Bug 1 (affects results):** diagnosed with a per-frame probe. The watch box peaks at 4.1 % and the keys box at 11.2 % of the frame, never 22 %, and the arrival message was spoken on one unconfirmed frame. Fixed: the arrival message is spoken only once confirmed, and the arrival area is set per target (watch 3 %, keys 9 %); decision D-20 (amends D-07).
- **Bug 2:** the logged ASR stage (8–10 s) included the ~8 s Whisper load after the user spoke. Fixed: the model is loaded before the prompt; new `asr_load_s` column; a log file with the old columns gets a new file instead.
- **Tests:** module2 214 → 220 (6 new, 2 updated for the confirmed-arrival rule), module1 126; all pass.
- **Pending:** re-run the watch/keys sessions with the fix; `observations.csv`; network-off confirmation (C19).
- **Links:** `experiments/2026-10-27_offline_end_to_end/` (`session_latency_2026-10-27.csv`, `arrival_probe/`), `decisions.md` D-20.

## 2026-10-27 — EXP-09 scenario sheet prepared
- **What:** protocol for the offline end-to-end sessions (claim C19): pre-flight online and offline, Airplane mode with a connectivity check, 5 objects (bottle, phone, cup = closed set; worn watch, keys on the desk = open vocabulary) × English and Hindi, one attempt each, `--no-obstacles` at the desk. Timings are logged automatically; `observations.csv` is the manual record.
- **Status:** not run; needs the user at the laptop.
- **Links:** `experiments/2026-10-27_offline_end_to_end/`.

## 2026-10-27 — Noisy condition dropped (D-19); Hindi phrases reviewed; EXP-10 Whisper on CPU
- **Scope (D-19, user direction):** EXP-08 is quiet-room only; the noisy recordings are dropped. Limitation 11 added.
- **Hindi replies (D-17):** the user (native Hindi speaker) reviewed `module2_vision/guidance/phrases.py` and accepted it unchanged; the draft markers are removed (214 vision tests pass). The Windows Hindi voice download stalled at 0 % in Settings (connection not metered; Windows Update and BITS running). It installed from an administrator PowerShell instead: `Add-WindowsCapability -Online -Name "Language.TextToSpeech~~~hi-IN~0.0.1.0"`.
- **Bug fix (TTS):** the installed Hindi voices (Hemant, Kalpana) are OneCore-only, and `SpVoice.GetVoices()` lists only SAPI5 desktop voices, so the assistant reported `{en}` and would have spoken Hindi replies in English. `audio_feedback/tts_speaker.py` now also reads the OneCore voice list. Desktop voices come first, so English keeps David Desktop; Hindi uses Hemant. `offline_check.py` shows reply voices en + hi. Tests: module1 121 → 126 (5 new), module2 214, all pass. No measured result affected (EXP-09 hasn't run).
- **EXP-10 (CPU only, 120 EXP-08 clips, language given):** small 1.17 s median (EN 88.3 % / HI 81.7 %), medium 3.59 s (88.3 % / 90.0 %), large-v3 7.48 s (95.0 % / 90.0 %). Only small is near real time without the GPU (7–14× slower than the GPU). CPU `int8` vs GPU `int8_float16` shifts English by up to 3 clips. Claim C22 added.
- **Links:** `decisions.md` D-17, D-19; `experiments/2026-10-23_edge_feasibility/` (`whisper_cpu_2026-10-27/`); `paper_notes/claims_and_limitations.md` C22, limitation 11.

## 2026-10-27 — EXP-08 run 1 completed: Whisper small/medium and the Sarvam baseline; D-15 model size decided
- **What:** with user approval, downloaded Whisper `small` (464 MB) and `medium` (1.5 GB) and ran them offline, with and without the language hint, on the same 120 clips. Ran the Sarvam cloud baseline on the free credit (120 calls).
- **Results (object accuracy EN / HI, median latency):** small 88.3 % / 81.7 %, 0.27 s (hint 0.17 s); medium 86.7 % / 90.0 %, 0.56 s (hint 0.35 s); Sarvam 95.0 % / 96.7 %, 0.47 s (cloud, includes network). Paired against Sarvam, large-v3+hint: 7 clips Sarvam-only, 0 Whisper-only (exact McNemar p = 0.016, 0.10 after Bonferroni ×6).
- **Decision:** D-15 model size decided: large-v3 + language hint (best within 2 s in English; ties with medium in Hindi). medium+hint is the smaller-device fallback. Claims C20 updated and C21 (gap to cloud) added.
- **Caveat:** the Sarvam run's JSON says `offline_mode: true`, which is only the environment flag; that backend always uses the network.
- **Pending:** noisy-condition recordings (user).
- **Links:** `experiments/2026-10-23_multilingual_offline_asr/` (run 1, `run_2026-10-27/`), `decisions.md` D-15, `paper_notes/claims_and_limitations.md` C20–C21.

## 2026-10-27 — EXP-08 run 1: offline Hindi + English speech recognition (3 speakers)
- **What:** the user recorded 120 clips: speakers S01–S03, the 20 prompts in English and in Hindi, quiet room, laptop microphone (`module1_audio/evaluation/multilingual/recordings.csv`). Ran `evaluation/multilingual_benchmark.py` offline (`OFFLINE_MODE=true`, RTX 3050) with Whisper tiny, base and large-v3, each with auto language detection and with the language given (`+hint`).
- **Results (object accuracy EN / HI, median latency):** tiny 76.7 % / 33.3 %, 0.10 s; base 83.3 % / 55.0 %, 0.15 s; large-v3 91.7 % / 90.0 %, 0.92 s (max 2.22 s); large-v3+hint 90.0 % / 90.0 %, 0.55 s (max 1.73 s). The hint doesn't change accuracy, but it makes large-v3 ~40 % faster. All 11 large-v3 errors are misheard object words (cup, bowl, Hindi "chhata" → "Tata"/"data"), not parser failures.
- **Decision:** D-15 provisionally large-v3 + language hint (already the default model size). Not final until `small`/`medium` and Sarvam have been compared. Claim C20 added (indicative).
- **Tooling issue:** running all six backends in one process crashed silently during large-v3 (no files written). Run alone it completes, so each backend now runs in its own process. Likely a CTranslate2 model-swap crash (not verified). No results affected.
- **Pending:** Whisper `small`/`medium` (download, needs approval), Sarvam baseline (free credit, needs approval), noisy-condition clips.
- **Links:** `experiments/2026-10-23_multilingual_offline_asr/` (run 1 and `run_2026-10-27/`), `decisions.md` D-15, `paper_notes/claims_and_limitations.md` C20.

## 2026-10-25 — Scope for the paper: Hindi and English; Sarvam within free credit (D-18)
- **Why:** the user has made the paper the priority over finishing the product. The only languages the user and available speakers can record are Hindi and English, and the project has no budget for paid API calls.
- **What:** EXP-08 is limited to Hindi and English (≥ 2 speakers each); other languages become a stated limitation (claims file, limitation 10). The Sarvam baseline runs only within the account's free credit. No code changed.
- **Environment:** downloaded Whisper large-v3 (`Systran/faster-whisper-large-v3`, snapshot `edaa852e`, 3,091 MB, HF cache) with user approval; `tools/offline_check.py` now reports "Ready to run offline". Offline check (`OFFLINE_MODE=true`, RTX 3050, int8_float16): load 11.5 s; EXP-02 clips 01 and 08 transcribed correctly in 1.55 s (first call) and 0.94 s. A check only, not a result.
- **Recorder fix:** an EXP-08 recording froze in `sd.wait()` with Bluetooth earbuds as the default input; clips 1–7 were saved, clip 8 wasn't. `evaluation/record_samples.py` now times out after duration + 3 s and asks for a retry (2 tests; 123 voice tests pass). EXP-08 clips are recorded on the laptop's built-in microphone only. No results affected.
- **Links:** `decisions.md` D-18, `experiments/2026-10-23_multilingual_offline_asr/README.md`, `paper_notes/claims_and_limitations.md` C20.

## 2026-10-23 — R9 started: fully offline, multilingual assistant (branch `feature/offline-multilingual`)
- **Why:** new project direction (user, 2026-10-23). Offline, on-device operation is the USP compared with cloud assistants such as Gemini. The paper uses the laptop prototype; a phone/glasses product comes later without a rewrite now. The system must stay multilingual. Work happens on a branch so `main` stays demo-ready.
- **What (code, commits `1d7bb32`, `154d4af`, `8bccb95`, `b1969dc`):**
  - `OFFLINE_MODE` (default on): sets the Ultralytics / Hugging Face offline flags before the libraries load, and makes the open-vocabulary loader fail fast on missing files. `tools/offline_check.py` is the pre-flight (D-16).
  - On-device speech recognition with faster-whisper (`speech/whisper_stt.py`, `transcriber_factory.py`, `asr_config.py`) replaces Sarvam as the default; Sarvam is opt-in (D-15, supersedes D-01). The voice pipeline is now loaded once per process.
  - EXP-08 tooling: prompt sheet, recorder, multilingual benchmark measuring object accuracy.
  - Spoken replies in the user's language through `guidance/phrases.py` and voice selection by language (D-17).
  - A per-stage latency log for sessions (`navigation/session_log.py`, EXP-09).
- **Bugs found (affect re-running EXP-02, not its frozen results):**
  1. faster-whisper 1.2.1 + PyAV 19 in `.venv`: every Whisper transcription failed (`metadata_errors` `TypeError`). Audio is now read with soundfile.
  2. CTranslate2 on Windows didn't find cuBLAS, so Whisper ran on CPU only. `torch/lib` is now registered.
- **Results:**
  - EXP-08 English smoke test (10 EXP-02 clips, GPU): tiny/base 10/10 objects, median 0.08–0.13 s; auto language-ID 9/10, 10/10 with the language given.
  - EXP-10 (partial, CPU only): `best.pt` 22.6 ms at 640 px, YOLOE-26s 73.6 ms (29.2 ms at 320 px, with lower confidences); Whisper tiny/base 0.20/0.37 s.
  - No multilingual result yet.
- **Tests:** module1 96 → 121, module2 194 → 214, all pass.
- **Pending (need the user):**
  - Download Whisper `small`/`medium`/`large-v3`.
  - Record the multilingual test set.
  - Approve the Sarvam baseline calls.
  - Native-speaker review of the Hindi phrases, and a Windows Hindi voice.
  - EXP-09: run with the network off.
- **Links:** `experiments/2026-10-23_multilingual_offline_asr/`, `experiments/2026-10-23_edge_feasibility/`, `decisions.md` D-15–D-17, `paper_notes/IMPLEMENTATION_ROADMAP.md` R9.

## 2026-10-23 — Prompt wording for watch and keys (EXP-07)
- **Why:** in the live app the watch was found when worn, ~50 % on a table and almost never in the hand; keys were never found (EXP-06). Hypothesis tested: the prompt word is the cause.
- **What:** `OpenVocabDetector.set_target(..., prompts=[...])` and `openvocab_trials.py --prompts` (compare several words, or word combinations, on the same recorded frames). 7 recordings × 6 prompt sets with text YOLOE-26s.
- **Results:** watch: `watch` is best (worn 97.7 %); `wristwatch`, `wrist watch`, `analog watch` are worse; combinations equal `watch`; in hand 0 % with every prompt, so wording is **not** the cause. Keys: `bunch of keys` 99.7 % on a table vs 0 % for `key`, `keys`, `keychain`, `car key`; in hand 0 % with every prompt. No false sightings in the absent scenes (the "no keys" scene had no person in view).
- **Bug fixed:** `detection_trials.py` and `openvocab_trials.py` opened a new timestamped CSV for every run once the columns changed, instead of reusing today's file with matching columns. Data unaffected; 2 regression tests added (190 vision tests pass).
- **Decided (user-approved):** `decisions.md` D-14, the model gets `bunch of keys` when the user asks for keys (config `OPEN_VOCAB_PROMPTS`). 194 vision tests pass; live check with real keys: works (user report, informal).
- **Links:** `experiments/2026-10-23_prompt_wording/`.

## 2026-10-23 — R3: desk accuracy (EXP-06 Part B); YOLOE-26s text prompt chosen and integrated
- **What:** 8 desk recordings (watch on desk, watch on wrist, no watch, keys on desk, keys in hand, no keys, slippers on floor; one watch-on-desk recording redone and excluded), all three open-vocabulary models run on the same frames.
- **Results ("found", 0.25 + smoothing):** worn watch: text YOLOE-26s 99.7 %, prompt-free 76.4 %, YOLO-World 18.3 %; slippers: 99.7 % for all; keys: 0 % for all, even at 0.10; watch lying flat: 0 % (text YOLOE sees it at ~0.12 confidence in 73.4 % of frames); absent scenes: 0 % for all.
- **Decision:** D-13 decided — YOLOE-26s text prompt as the open-vocabulary fallback, threshold kept at 0.25.
- **Integration:** `module2_vision/detection/detector_factory.py` (`prepare_target_detector`, `HybridDetector`): the closed-set model keeps its 15 classes and keeps providing obstacles; other targets add the open-vocabulary model. `main.py` and `assistant.py` use it. New aliases: wristwatch → watch, eyeglasses/spectacles/specs → glasses. Config `OPEN_VOCAB_ENABLED`, `OPEN_VOCAB_MODEL_PATH`, `OPEN_VOCAB_CONFIDENCE_THRESHOLD`.
- **Verification:** 184 vision tests pass (7 new); real-model check: hybrid detection 32 ms per frame on the RTX 3050. Live hardware run with the app still to do.
- **Links:** `experiments/2026-10-23_open_vocab_comparison/`, `decisions.md` D-13, `paper_notes/claims_and_limitations.md` C13.

## 2026-10-23 — R3 started: open-vocabulary detectors benchmarked (EXP-06 Part A)
- **What:** compared three open-vocabulary detector families for objects outside the 15 classes: YOLOE-26 prompt-free (n, s), YOLOE-26 text-prompt (s, MobileCLIP2-B encoder) and YOLO-World v2 (s, CLIP ViT-B/32). Added `module2_vision/detection/open_vocab_detector.py` (same output format as `YOLODetector`), `tools/openvocab_benchmark.py` and `tools/openvocab_trials.py` (records one scene in memory and runs every model on the same frames).
- **Results (model-only, RTX 3050, 640 px):** YOLO-World v2 11.5–11.9 ms, YOLOE-26s text 16.9–20.1 ms, YOLOE-26s prompt-free 19.0–21.8 ms, YOLOE-26n prompt-free 30.9–32.7 ms (slower than s in both runs; cause not verified). Closed-set `best.pt` re-measured at 8.1–8.9 ms, which gives claim C10 its missing evidence.
- **Vocabulary:** the prompt-free models (4,584 names) include watch, key, slipper, glasses, earphone, charger, pen, medicine; not wallet, purse, remote control, headphones, eyeglasses, wristwatch.
- **Environment change:** installed the `clip` package (ultralytics/CLIP @ `7ffa84b`, plus ftfy, regex, wcwidth) into `.venv` and pinned it in `requirements.txt`. Weights and text encoders (~730 MB) are in `module2_vision/weights/` (gitignored). Two browser-downloaded files were corrupted despite correct sizes (CRC check); they were re-downloaded and verified, and the corrupted copies were kept as `*.corrupt` for the user to delete.
- **Pending:** Part B desk accuracy on watch / keys / slippers, then the model choice (D-13) and integration into `main.py` / `assistant.py`.
- **Tests:** 177 vision tests pass (13 new).
- **Links:** `experiments/2026-10-23_open_vocab_comparison/`, `decisions.md` D-13, `paper_notes/claims_and_limitations.md` C10, C12.

## 2026-10-22 — Result scripts no longer overwrite earlier results
- **What:** `module1_audio/evaluation/evaluate_models.py` writes each run to `evaluation/runs/results_<date_time>.csv` (opened in create-only mode); `results.csv` stays the 2026-09-16 run of record. `plot_results.py` and `semantic_eval.py` take `--results` (default unchanged). `module2_vision/tools/detection_trials.py` appends to `tools/results/detection_trials_<date>.csv` and records the settings with each row (thresholds, smoothing window/hits/hold, image size, device, duration); `detection_trials.csv` (2026-10-20) is frozen.
- **Why:** re-running either tool used to overwrite or mix in with the results cited in the paper drafts. Each row now records its config, as the reproducibility rule requires.
- **Effect on results:** none. The default `semantic_eval.py` output is identical to the saved 2026-10-21 re-run, and `plot_results.py` reproduces `comparison_graph_v2.png`.
- **Verification:** 4 new tests (`module2_vision/tests/test_detection_trials_output.py`); 96 + 164 tests pass.

## 2026-10-21 — Correction: RefCOCO expressions double-counted
- **What:** `refcoco_processed.csv` stacks the UNC and Google split files of RefCOCO, which contain the same 50,000 objects and expressions. Every expression appears twice: 133,784 unique, not 267,568. Absolute counts in the Stage-1 tables and figures (expressions, tokens, term frequencies) are doubled; percentages and averages are unaffected.
- **Why it matters:** these numbers appear in the paper drafts. A future grounding split must use one scheme only.
- **Action:** published tables and figures are left unchanged as historical records; the correction is documented. A decision is pending (D-09).
- **Links:** `dataset/README.md`, `decisions.md` D-09, `paper_notes/claims_and_limitations.md`.

## 2026-10-21 — Repository restructure + research/ set up as source of truth
- **What:** `module-1/` → `module1_audio/` (now also holds TTS); `module-3/` + `module-2/` → `module2_vision/` (`training/`, `notebooks/`); datasets → `data/raw/`, processed CSVs → `data/processed/`, YOLO dataset → `data/yolo_dataset/` (gitignored); `.env` at the project root; legacy per-module venvs deleted; superseded files moved to `_to_delete/`.
- **Research:** `research/` reorganised (`dataset/`, `experiments/`, `results/`, `baselines/`, `references/`, `paper_notes/`). Training curves and metrics, desk-trial data and the ASR results were frozen into `experiments/`. The semantic eval was re-run (it matches the published numbers exactly). `research/results/scripts/` was fixed (broken paths) and verified: all 8 tables regenerate byte-identical.
- **Verification:** 96 + 160 tests pass (baseline before the move: 77 + 179; 19 TTS tests moved with TTS). GPU inference with `best.pt` and stock `yolov8n.pt` from the new paths works. All notebook and `train.py` paths resolve.
- **Commits:** tag `pre-restructure-2026-10-21`, then `686e44e`, `317fd7f`, and the research/docs commits that follow.
- **Links:** `decisions.md` D-12.

## 2026-10-20 — Desk detection trials (fine-tuned vs stock)
- 10 runs, 15 s each. The new threshold + smoothing removes almost all flicker; a face behind the bottle is the main failure. The fine-tuned model beat stock in both face scenes → it stays the default.
- `experiments/2026-10-20_desk_detection_trials/` · commits `babe5f8`, `d667e5e`, `d93959f` · `decisions.md` D-05, D-06.

## 2026-10-20 — TTS fixes (every update spoken; first-word clipping)
- Switched to direct SAPI via comtypes; 250 ms lead silence; shorter phrases; rate 220.
- Commits `2cb24a6`, `f410694` · `decisions.md` D-10.

## 2026-10-20 — Manual end-to-end hardware test: 14/14 pass
- `experiments/2026-10-20_manual_hardware_test/` · commit `a224f98`.

## 2026-10-20 — Project audit and integration repairs
- One environment; voice↔vision bridge fixed (package-name clash); CPU/GPU device auto-selection; supported targets taken from the model; speech flooding fixed; session end conditions (arrival, timeout, cancel).
- `PROJECT_AUDIT.md` §5 · commits `684debe`, `dd01459` · `decisions.md` D-11.

## 2026-10-20 — YOLOv8n 15-class fine-tune finished (started 2026-10-14)
- 30 epochs on COCO train2014 (15 classes): P 0.567, R 0.467, mAP50 0.481, mAP50-95 0.331. The validation set probably overlaps the pretraining data, so these are optimistic.
- `experiments/2026-10-20_yolov8n_15class_finetune/` · commit `3fb09d9` · `decisions.md` D-03, D-04.

## 2026-10-14 — Fine-tuning started
- `train.py` built the YOLO dataset (46,688 train / 3,000 val images, hard links) and started training on the RTX 3050. It was interrupted and resumed on 2026-10-20 02:10.

## 2026-10-09 — Module 1 → Module 3 voice bridge; spatial guidance, obstacles, TTS (Milestones 4–5)
- Commit `6594dd8` · `decisions.md` D-07.

## 2026-10-05 — Real-time camera + YOLOv8n detection and target matching (Milestones 2–3)
- Stock 80-class `yolov8n.pt` at this point. Commits `c2dbee5`, `65fed60`.

## 2026-09-16 — ASR benchmark (3 models) + semantic evaluation; Stage-1 write-up
- Audio was re-recorded after the audit found silent WAVs. Sarvam had WER 2.0 %, Whisper Tiny 4.5 %, Whisper Base 6.5 %; semantic accuracy (complete) was 100/100/90 %.
- Stage-1 findings, paper draft, figures 01–13 and tables 01–08 were produced.
- `experiments/2026-09-16_asr_benchmark/`, `results/`, `paper_notes/` · commits `cdf59d2`, `6726126` · `decisions.md` D-01, D-02.

## 2026-09-16 — Stage-1 audit
- Found the benchmark WAVs were silent; fixed the parser's last-noun object choice; Google split `test` accepted as a valid label.
- `experiments/2026-09-16_asr_benchmark/STAGE_1_RESEARCH_AUDIT.md`.

## 2026-09-15 — Notebooks 01–03: inspection, preprocessing, EDA
- 604,906 COCO boxes kept (1 invalid removed); RefCOCO expressions deduplicated per split scheme; 14 EDA plots and 3 tables.
- `dataset/` (snapshots dated 2026-09-15/16).

## 2026-09-15 — ASR pilot, 2 models — INVALID
- Both models scored 0 % because the WAVs were silent. `experiments/2026-09-15_asr_pilot_2model/`.

## 2026-09-15 — Project set up
- Commit `df8aa7e`.

## 2026-09-14 — Datasets downloaded
- COCO 2014 train images + train/val annotations; RefCOCO (UNC + Google split files). `dataset/README.md`.
