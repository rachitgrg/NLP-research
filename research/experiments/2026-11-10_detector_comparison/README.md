# EXP-15: detector comparison (M6) — runs complete, D-30 pending the user

**Status (2026-11-10):** code written and tested. The full runs wait for:
- **pico-A run 3** (EXP-12, training; about 20 h left on 2026-11-10 00:30);
- **an idle GPU** for the latency measurements;
- ~~the user's approval to download the torchvision weights~~: **done 2026-11-10** (user approved). SSDLite320 `ssdlite320_mobilenet_v3_large_coco-a79551df.pth` (14,069,355 B) and Faster R-CNN R50-FPN v2 `fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth` (175,221,657 B) are in `module2_vision/weights/torch/hub/checkpoints/` (gitignored). SHA-256 prefixes match the hashes in the file names; both load with `OFFLINE_MODE` on. The optional Faster R-CNN MobileNet-320 was not downloaded.

**Status (2026-11-12):** all runs done with pico-A **run 3** (`best.pt`, epoch 249, SHA-256 `b0d200b1…`). Results below; D-30 draft waits for the user. The optional Faster R-CNN MobileNet-320 was downloaded on 2026-11-12 (user approved): `fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth`, 77,844,807 B, SHA-256 prefix `907ea3f9` matches.

## Code (`module3_edge/`)
- **`edge_detectors/wrappers.py`:** one `detect()` interface.
  - **Classes:** mapped to the 49 EDGE classes by exact name. A missing name raises; there is no guessed mapping. The three torchvision models have all 49 names (checked from `weights.meta["categories"]`, no download).
  - **Same settings for all:** score ≥ 0.001, ≤ 300 boxes; Ultralytics NMS IoU 0.7 (YOLO26 is NMS-free).
  - **Torchvision weights** are expected in `module2_vision/weights/torch` (TORCH_HOME). The wrapper refuses to download while `OFFLINE_MODE` is on.
  - **Ultralytics profiling** uses the fused network that `predict()` runs. A first version profiled the unfused training model (pico 414,228 params instead of 354,365), which is fixed.
- **`edge_bench/evaluate_detectors.py`:** one evaluator for every model, on val2017 with 49 classes (main table) and with the phase-1 15 classes (all models including `best.pt`).
  - **Matching and AP:** Ultralytics' `match_predictions` rule and `ap_per_class`. A test shows our IoU and matching equal Ultralytics' own.
  - **Operating point:** precision and recall at confidence 0.25, IoU 0.5.
- **`edge_bench/profile_models.py`:**
  - **Size:** params; GFLOPs by `torch.utils.flop_counter.FlopCounterMode` (2 FLOPs per multiply-add) on the input the model gets for a 640 × 480 frame (Ultralytics letterbox, e.g. 320 → 256 × 320); fp32 size.
  - **Latency:** CPU (1 thread) and GPU, batch 1, 10 warm-up, median of 50, forward only and end to end. It refuses to time latency while another process uses the GPU.
- **`edge_bench/detection_distance.py`:** every detector on the NYU-Edge v1 test images and the OwnCheck v1 frames.
  - **NYU:** detection rate per class × distance band (IoU ≥ 0.5) and at ≤ 2 m (D-30 rule).
  - **Distance:** MAE of the M5 model (plain, "prior" guard) and the pinhole prior on each detector's matched boxes, also on the instances every detector matched.
  - **OwnCheck:** frames and placements found.
  - **Threshold:** configurable confidence (`--conf`).
- **`edge_bench/plot_tradeoff.py`:** GFLOPs vs mAP50-95 scatter; detection rate vs distance.
- **Smoke tests:** every script has `--out` for runs outside this folder. Tests: `tests/test_detector_bench.py` (11); module3 139 tests.

## Earlier checks (2026-11-10)
- **Cross-check (WORK.md M6 step 2) passed:** stock YOLOv8n at 640 on val2017, 15 classes, all 5,000 images: mAP50 **0.4894** vs EXP-11's 0.496 (Ultralytics `val`), a difference of 0.0066, within ±0.01.
  - Same run, 49 classes: mAP50 0.4562, mAP50-95 0.3222.
  - The small difference is expected from preprocessing: EXP-11's `val` uses rectangular batches, our evaluator a per-image letterbox.
  - Files: `detectors_2026-11-10_002108.{csv,json}`, `detectors_per_class_2026-11-10_002108.csv`.
- **Profile smoke tests (no latency), not results:**
  - `profile_2026-11-10_002508.*` has the unfused parameter counts (the bug above) and is superseded.
  - `profile_2026-11-10_002536.*` has the corrected counts: pico-A (run 2 weights) 354,365 params, 0.2514 GFLOPs at 256 × 320; YOLO26n 2,408,932, 1.0764. They agree with the THOP numbers of the run-3 design (EXP-12).
- **Observed in a smoke test (scratch, run 2 weights, not a result):** pico-A run 2's scores are low. Its OwnCheck detections are below 0.25 (e.g. the cup at 0.5 m at 0.17), so at the app's 0.25 it finds no OwnCheck frame. The final run reports detection at 0.25 and at 0.10.

## Results (2026-11-12)
**Runs** (from `module3_edge/`, git `12a5e4c`, `.venv`: Python 3.13.1, torch 2.11.0+cu128, ultralytics 8.4.172, RTX 3050 6 GB; `--pico edge_training/runs/pico_a_r3_49c_320_2026-11-09/weights/best.pt`):
- `evaluate_detectors.py`, `profile_models.py`, `detection_distance.py --conf 0.25` and `--conf 0.10` with `--models` = all except `frcnn_mnv3_320` → files stamped `142501`, `150058`, `150642`, `151218`.
- The same four for `frcnn_mnv3_320` alone → `151316`, `151522`, `151556`, `151629`. A first run without `--models` stopped at that model (weights not yet downloaded) before writing anything.
- `*_2026-11-12_merged.csv` = the two files of each kind concatenated (header once), nothing recomputed. Exception: `matched_by_all_models` rows of `frcnn_mnv3_320` were computed alone (n = 950) and are **not** comparable with the other models' 353 common instances.
- Figures: `plot_tradeoff.py` on the merged files → `tradeoff_2026-11-12_151650.png`, `detection_rate_2026-11-12_151650.png` (NYU, conf 0.25).
- EXP-11 cross-check passed again: YOLOv8n at 640, 15 classes, mAP50 0.4894 vs 0.496.

**Main table** (val2017, 49 classes, 5,000 images; P/R at conf 0.25, IoU 0.5; GFLOPs = FlopCounterMode on a 640 × 480 frame after the model's resize; latency = end to end, batch 1, median of 50; NYU = NYU-Edge v1 test, 2,740 instances of the 49 classes; OwnCheck = 594 object frames, 28 placements).

| Model | Params | GFLOPs | CPU 1 thr ms | GPU ms | mAP50 | mAP50-95 | P@.25 | R@.25 | NYU ≤ 2 m @.25 | NYU ≤ 2 m @.10 | OwnCheck frames @.25 / @.10 | Placements @.25 / @.10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pico-A r3 224 | 635,341 | 0.157 | 7.2 | 8.1 | 0.209 | 0.131 | 0.69 | 0.22 | 0.231 | 0.342 | 0.28 / 0.35 | 8 / 10 |
| **pico-A r3 320** | 635,341 | 0.299 | 10.5 | 8.3 | 0.257 | **0.166** | 0.69 | 0.28 | **0.280** | **0.433** | 0.33 / 0.39 | 10 / 12 |
| YOLO26n 224 | 2,408,932 | 0.564 | 11.6 | 8.7 | 0.288 | 0.194 | 0.78 | 0.26 | 0.332 | 0.439 | 0.28 / 0.40 | 8 / 13 |
| YOLO26n 320 | 2,408,932 | 1.076 | 18.0 | 8.7 | 0.381 | 0.265 | 0.77 | 0.35 | 0.424 | 0.527 | 0.53 / 0.62 | 15 / 18 |
| YOLO26n 640 | 2,408,932 | 4.087 | 52.6 | 8.9 | 0.496 | 0.357 | 0.74 | 0.49 | 0.493 | 0.607 | 0.77 / 0.94 | 24 / 28 |
| YOLOv8n 640 | 3,151,904 | 6.558 | 65.3 | 6.7 | 0.456 | 0.322 | 0.68 | 0.49 | 0.468 | 0.612 | 0.69 / 0.86 | 22 / 26 |
| SSDLite320 | 3,440,060 | 1.166 | 49.6 | 41.1 | 0.306 | 0.189 | 0.63 | 0.32 | 0.389 | 0.552 | 0.47 / 0.68 | 13 / 19 |
| Faster R-CNN MNv3-320 | 19,386,354 | 2.012 | 93.8 | 20.6 | 0.342 | 0.202 | 0.51 | 0.40 | 0.442 | 0.504 | 0.49 / 0.62 | 14 / 18 |
| Faster R-CNN R50 v2 (reference) | 43,712,278 | 633.2 | 4,996 | 152.7 | 0.623 | 0.424 | 0.37 | 0.80 | 0.745 | 0.798 | 0.92 / 1.00 | 28 / 28 |

Phase-1 `best.pt` (15 classes only): mAP50 0.435, mAP50-95 0.302 on the 15-class set.

**Findings**
- **Accuracy per compute:** pico-A lies on the same accuracy-vs-GFLOPs line as YOLO26n (pico 320: 0.30 GFLOPs → 0.166; YOLO26n 224: 0.56 → 0.194; YOLO26n 320: 1.08 → 0.265). It is not less efficient than the stock models; it is smaller. Against YOLO26n 320: 63 % of its mAP50-95 at 28 % of its GFLOPs and 26 % of its parameters.
- **D-30 rule as written (WORK.md M6 step 8): pico-A does not qualify.** At conf 0.25 its NYU ≤ 2 m rate is 14.4 points below YOLO26n 320 (0.280 vs 0.424). At conf 0.10 the gap is 9.4 points (0.433 vs 0.527), but it fails the second condition: on OwnCheck it **never finds the book or the remote**, at any distance, at either threshold. **No model qualifies at conf 0.25** (only the non-deployable Faster R-CNN R50 finds all 4 objects at ≤ 2 m); YOLO26n 640 at 0.10 finds all 28 placements.
- **Per object on OwnCheck** (`detection_owncheck_conf*_merged.csv`): pico-A 320 finds the bottle at 0.30–2.0 m (except 0.75 m at 0.25) and the cup up to 0.75 m; book 0/7 and remote 0/7 placements. YOLO26n 224 also finds no book or remote at 0.25; YOLO26n 320 finds the book only at 0.30–0.50 m and the remote only at 0.30 m.
- **Chip fit (D-27):** of these models only pico-A fits the rule on paper. Stock YOLO26n does not (weights + peak activations 2.85 MB at 224 > 2.5 MiB Grove V2; peak activations 700 KiB at 256 × 320 > 512 KiB ESP32-S3; `run3_design_2026-11-09/` §1). SSDLite (3.4 M) and both Faster R-CNNs are larger still. Real int8 numbers come in M7.
- **Distance (M5 model, "prior" guard) does not depend much on the detector:** on the 353 NYU instances every model matched (excluding MNv3, see above) the MAE is 0.40–0.48 m for all detectors (pico 320: 0.447 m; pinhole B2: 0.64–0.66 m). On each detector's own matches the MAE is 0.47–0.57 m. OwnCheck MAE (0.15–0.47 m) is lower for detectors that only find near objects (selection effect), so it is not a ranking.
- **Latency:** pico-A 320 is the fastest on one CPU thread (10.5 ms end to end vs 18.0 ms YOLO26n 320). GPU latency is about 7–9 ms for all Ultralytics models (overhead-bound), so it does not separate them.

## How the runs were started (kept for reference)
```
..\.venv\Scripts\python edge_bench\evaluate_detectors.py --pico edge_training\runs\pico_a_r3_49c_320_2026-11-09\weights\best.pt
..\.venv\Scripts\python edge_bench\profile_models.py --pico <same>
..\.venv\Scripts\python edge_bench\detection_distance.py --pico <same> --conf 0.25
..\.venv\Scripts\python edge_bench\detection_distance.py --pico <same> --conf 0.10
..\.venv\Scripts\python edge_bench\plot_tradeoff.py
```
Then write this README's tables, caveats and the D-30 draft.

## Caveats to carry
- The NYU 0.45–0.75 m band has only 12 instances (NYU-Edge v1); its points in the detection-rate figure are noise.
- OwnCheck has 4 objects, one room, one camera, one session; detection there is per frame, not per search session (the assistant sees many frames).
- Thresholds differ in meaning between models (score calibration); comparing pico at 0.10 with YOLO26n at 0.25 is not like for like.
- **Training data differs between models:**
  - the stock models: COCO 2017 train, 118 K images, 80 classes;
  - pico-A run 3: train2014 + val2014 − val2017, about 96.7 K images with the 49 classes, from scratch;
  - pico-A runs 1–2: train2014 only.
- **Faster R-CNN** is a reference, not deployable.
- **val2017** is the stock models' standard validation set.
