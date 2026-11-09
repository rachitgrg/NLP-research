# EXP-15: detector comparison (M6) — in progress

**Status (2026-11-10):** code written and tested. The full runs wait for:
- **pico-A run 3** (EXP-12, training; about 20 h left on 2026-11-10 00:30);
- **an idle GPU** for the latency measurements;
- ~~the user's approval to download the torchvision weights~~: **done 2026-11-10** (user approved). SSDLite320 `ssdlite320_mobilenet_v3_large_coco-a79551df.pth` (14,069,355 B) and Faster R-CNN R50-FPN v2 `fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth` (175,221,657 B) are in `module2_vision/weights/torch/hub/checkpoints/` (gitignored). SHA-256 prefixes match the hashes in the file names; both load with `OFFLINE_MODE` on. The optional Faster R-CNN MobileNet-320 was not downloaded.

No result in this folder is final yet.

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

## Results so far
- **Cross-check (WORK.md M6 step 2) passed:** stock YOLOv8n at 640 on val2017, 15 classes, all 5,000 images: mAP50 **0.4894** vs EXP-11's 0.496 (Ultralytics `val`), a difference of 0.0066, within ±0.01.
  - Same run, 49 classes: mAP50 0.4562, mAP50-95 0.3222.
  - The small difference is expected from preprocessing: EXP-11's `val` uses rectangular batches, our evaluator a per-image letterbox.
  - Files: `detectors_2026-11-10_002108.{csv,json}`, `detectors_per_class_2026-11-10_002108.csv`.
- **Profile smoke tests (no latency), not results:**
  - `profile_2026-11-10_002508.*` has the unfused parameter counts (the bug above) and is superseded.
  - `profile_2026-11-10_002536.*` has the corrected counts: pico-A (run 2 weights) 354,365 params, 0.2514 GFLOPs at 256 × 320; YOLO26n 2,408,932, 1.0764. They agree with the THOP numbers of the run-3 design (EXP-12).
- **Observed in a smoke test (scratch, run 2 weights, not a result):** pico-A run 2's scores are low. Its OwnCheck detections are below 0.25 (e.g. the cup at 0.5 m at 0.17), so at the app's 0.25 it finds no OwnCheck frame. The final run reports detection at 0.25 and at 0.10.

## To run when run 3 has finished (after the weights download is approved)
```
..\.venv\Scripts\python edge_bench\evaluate_detectors.py --pico edge_training\runs\pico_a_r3_49c_320_2026-11-09\weights\best.pt
..\.venv\Scripts\python edge_bench\profile_models.py --pico <same>
..\.venv\Scripts\python edge_bench\detection_distance.py --pico <same> --conf 0.25
..\.venv\Scripts\python edge_bench\detection_distance.py --pico <same> --conf 0.10
..\.venv\Scripts\python edge_bench\plot_tradeoff.py
```
Then write this README's tables, caveats and the D-30 draft.

## Caveats to carry
- **Training data differs between models:**
  - the stock models: COCO 2017 train, 118 K images, 80 classes;
  - pico-A run 3: train2014 + val2014 − val2017, about 96.7 K images with the 49 classes, from scratch;
  - pico-A runs 1–2: train2014 only.
- **Faster R-CNN** is a reference, not deployable.
- **val2017** is the stock models' standard validation set.
