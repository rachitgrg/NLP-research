# Paper outline: phase 2, TinyReach (draft, 2026-11-14)

Replaces the phase-1 outline, kept as `outline_phase1_2026-10-27.md`. Written before run 4, EXP-20, M8 live, EXP-17 and EXP-18: sections that depend on them say so. Cite only what `claims_and_limitations.md` lists; every number must pass `results/scripts/check_numbers.py`.

**Working title (to decide with the mentor):** *TinyReach: On-Device Object Distance for Reach Guidance of Visually Impaired Users on a Microcontroller NPU*.

**Framing** (`related_work_2026-11-12.md` §4–5): an on-device reach-guidance model, **not** a new detector and **not** the first distance head (Dist-YOLO 2022, DisNet 2018, EdgeYOLO+Depth). No "first"; "to our knowledge, no prior work …" only after the full-text review.

**Contributions (each tied to evidence):**
1. Per-object metric distance from one RGB camera: a class-size pinhole prior with a small learned correction and a close-range guard (C25–C27, EXP-14); plus the feature-aware head that adds the detector's own neck features (EXP-20, **not run**).
2. The whole perception path fits a microcontroller NPU (Grove Vision AI V2, Ethos-U55, int8): detector and distance model compile 100 % to the NPU within the 200 ms budget, with small int8 loss (C28–C29, EXP-16; Vela estimates, **not measured on the board**).
3. Evaluation for reaching, not just mAP: detection rate and distance error per near-range band (≤ 2 m), on NYU-Edge v1 and a tape-measured own-camera check (EXP-13, EXP-15).
4. Integration into the offline Hindi/English voice assistant with clip-based speech, plus a blindfolded pilot of distance vs no-distance guidance (M8, EXP-17, EXP-18, **not run**).

## Sections
1. **Introduction:** finding and reaching objects without sight; phones and depth sensors cost money, power and connectivity; mentor's requirement (microcontroller, own model). Contributions above.
2. **Related work:** box-based distance (DisNet, Dist-YOLO, Zhu & Fang, size priors); depth on MCUs (µPyD-Net); assistive finding/reaching (NaviSense, DLWV2, haptic reaching studies); tiny detectors. Source: `related_work_2026-11-12.md` (abstract level, §6 must be read in full first) and the phase-1 `related_work_draft.md`.
3. **System** (`fig_20_phase2_architecture.png`)
   - 3.1 Hardware target and budget: Grove Vision AI V2, ≤ 200 ms per frame, memory model (D-27 → D-31).
   - 3.2 Detector: 49 indoor COCO classes (`edge_training/classes.py`); pico-A from scratch (EXP-12) and run 4 from pretrained weights (EXP-19, **not run**); D-30 decides the default.
   - 3.3 Distance: pinhole prior from the size table (v2), learned log-correction, close-range guard (D-29 draft); feature-aware head (EXP-20).
   - 3.4 Guidance: zones, distance buckets with hysteresis, distance arrival vs area arrival, events < 100 B, pre-rendered clips (M8).
   - 3.5 Board path: letterbox, raw head + CPU decoding/NMS, converter fixes (Concat → Conv), int8 calibration (EXP-16).
4. **Data:** COCO-49 (run-3 build, 96.7 K images); NYU-Edge v1 (D-25, D-26; 22,897 instances, scene-grouped splits; nothing under 0.72 m); OwnCheck v1 (28 placements, own calibrated webcam). Source: EXP-13 README.
5. **Experiments**
   - 5.1 Distance model vs area rule and pinhole, NYU + OwnCheck, leave-one-class-out (EXP-14, C25–C27; `table_13`, `fig_16`, `fig_17`). Add EXP-20 rows when run.
   - 5.2 Detectors: 10 settings, accuracy vs GFLOPs, detection per distance band, OwnCheck (EXP-15; `table_12`, `fig_15`). Add run 4a/4b (EXP-19).
   - 5.3 Chip fit: int8 accuracy, Vela latency and memory (EXP-16, C28–C29; `table_14`, `fig_18`).
   - 5.4 End-to-end offline sessions, edge profile (EXP-17; `table_15`).
   - 5.5 Blindfolded pilot, A vs B (EXP-18; `table_16`, `fig_19`).
6. **Discussion:** distance error hardly depends on the detector (EXP-15); where the correction helps and where the pinhole prior alone is best (≤ 0.75 m, C27); the size prior and unseen classes (C26); detector size vs board latency trade-off; audio vs haptic for the final reach.
7. **Limitations** (`claims_and_limitations.md`): distance trained and tested on NYU's Kinect camera and scenes; own-camera check only 4 objects × few distances; Vela estimates, no real board; speech still on the laptop GPU; blindfolded sighted participants, small n.
8. **Conclusion and future work:** measure on the real board (camera + pre/post-processing), haptic final-reach cue, more own-camera data, on-board speech.

## Experiments and their status (2026-12-07)
| Section | Experiment | Status |
|---|---|---|
| 4 | EXP-13 data v1 | ✅ done |
| 5.1 | EXP-14 distance model | ✅ done (C25–C27) |
| 5.1 | EXP-20 feature-aware head (`pico_r3` & 200-ep `r4a`) | ✅ done across 3 seeds on NYU, real matched boxes, OwnCheck (`3/3` seeds beat M5), int8 & Vela (C30, C32–C33) |
| 5.2 | EXP-12 pico-A, EXP-15 comparison | ✅ done |
| 5.2 | EXP-19 run 4a / 4b | ✅ `r4a` finished 200/200 ep & M6/M7 evaluated (C31, D-30); `r4b` stopped after ep 1 (optional) |
| 5.3 | EXP-16 chip fit | ✅ done (`pico_r3`, `yolo26n`, `r4a`, `r4a --with-features`, M5, both EXP-20 heads; C28–C29, C31, C33) |
| 5.4 | EXP-17 sessions | ✅ done (`12/12` arrived & `guidance OK`, C34, `table_15_sessions_exp17.md`) |
| 5.5 | EXP-18 pilot | deferred to Future Work (no volunteers / IRB in current scope) |

Full LaTeX manuscript drafted at `research/paper/2026-12_tinyreach_v2/`.
