# EXP-19 · Run 4: detector from pretrained weights (`r4a` 200-ep trained & evaluated; `r4b` optional)

**Status (2026-12-07):** **Run 4a (`r4a_yolo26n_ft49_320`) finished all 200/200 epochs (`best.pt` at ep 197, val `mAP50-95 0.2634`, `mAP50 0.3853`) and was fully evaluated** in PyTorch (M6) and `.venv-chip` ONNX/TFLite int8 + Vela (M7, plain and `--with-features`). **Run 4b** distillation (`r4b_pico_a_r3_distill_320_2026-12-07`) stopped after epoch 1 (`~8 min/ep`, ~27 h full estimate) and stays optional future work. See claims C31 and D-30.

## Purpose
M6/M7 showed stock YOLO26n fits the Grove V2 (Vela est. 113.8 ms, EXP-16) and pico-A from scratch lags it. The paper's novelty is the distance part, so the detector starts from pretrained weights (WORK.md M7b, D-31 plan). The result decides D-30 (default edge detector).

## Design
- **4a, fine-tune:** stock `yolo26n.pt` (COCO-80) → 49 classes. Ultralytics transfers 612/708 tensors by name and shape, and then copies the class-logit rows of the head by class name ("Remapped 49/49 cls head rows", `ultralytics/nn/tasks.py`): all 49 of our classes are COCO classes, so the classifier also starts from the pretrained rows, not from scratch. (Corrected 2026-11-14; earlier notes said the class layers start fresh.)
- **4b, distil:** pico-A r3 config from scratch, Ultralytics feature distillation from 4a's `best.pt` (`dis` 6.0).
- Data: run-3 build, `data/yolo_coco2017train_edge49` (96,662 images; `edge_training/build_report_run3_2026-11-09_230253.json`), validation val2017-edge49; imgsz 320; batch 64; 4 workers; seed 0; AdamW (Ultralytics' auto choice, lr 0.000189 for 4a).
- Script: `module3_edge/edge_training/train_run4.py` (writes `<name>_meta.json` with arguments, checkpoint hashes, git commit, versions).
- Environment: `.venv`, Python 3.13.1, torch 2.11.0+cu128, Ultralytics 8.4.172, RTX 3050 6 GB laptop GPU.

## Timing test (2026-11-14)
Five attempts; full story in `research/LOG.md` (2026-11-14 entries).
| Attempt | Run name | Outcome |
|---|---|---|
| 1–2 | `timing_r4a_2026-11-14`, `timing_r4a_w2_2026-11-14` | out of system memory in data-loader workers (18.7 of 23.3 GB committed before training) |
| 3 | `timing_r4a_w2b_2026-11-14` | `CUDA error: invalid resource handle` at the first batch |
| 4 | `timing_r4a_w4c_2026-11-14` (after a restart, 10.0 GB committed) | training epoch done in 5 min 22 s; validation crashed: `CUDA error: resource already mapped` in the pin-memory thread |
| 5 | `timing_r4a_nopin_2026-11-14`, `--no-pin-memory` | **passed**: training 5 min 35 s (≈ 4.5 it/s), validation 15 s, epoch 0.107 h (6.4 min), 2.67 GB GPU memory |

- Estimate: 100 epochs ≈ 10.7 h, 200 epochs ≈ 21 h; patience may stop earlier.
- After 1 epoch: val2017-edge49 mAP50-95 0.208. Timing check only, **not a result**.
- Dry-run of 4b with attempt 5's weights as teacher (2026-11-14): teacher check passed (49 classes, names match); no training.
- Logs and weights: `module3_edge/edge_training/runs/timing_r4a*` (gitignored).

## Run 4a training record (`r4a_yolo26n_ft49_320`, finished 200/200 epochs)
- `train_run4.py finetune --epochs 200 --patience 50 --no-pin-memory --name r4a_yolo26n_ft49_320` (`batch: 64`, `imgsz: 320`, `optimizer: auto` -> MuSGD `lr0 0.01`, `seed: 0`, `close_mosaic: 10`), resumed cleanly from epoch 180 on 2026-12-07 02:33 (`resume --name r4a_yolo26n_ft49_320`).
- Completed **200 / 200** epochs; final stripped `weights/best.pt` saved at epoch 197 (val `mAP50-95 = 0.26339`, `mAP50 = 0.38503`; ep 198 `mAP50 = 0.38534`; ep 200 `mAP50-95 = 0.26281`; `best.pt` `5,407,557` B, SHA-256 `b7f25426adedee130c2f33e86c0fbb145fc1a03edb272f8c0ffb1c908f48b07d`; deployed fused params `2,384,391`, `1.0526` GFLOPs, `9.59` MB fp32).

## Run 4b distillation status (stopped after ep 1; optional)
```powershell
cd module3_edge
..\.venv\Scripts\python edge_training\train_run4.py distill --teacher edge_training\runs\r4a_yolo26n_ft49_320\weights\best.pt --epochs 200 --patience 50 --no-pin-memory
```
- `r4b_pico_a_r3_distill_320_2026-12-07` was started from the finished 200-epoch `r4a` teacher and stopped after epoch 1 (`483.6 s/epoch`, ~27 h for 200 epochs). Deferred as optional future ablation (`pico_r3` scratch baseline already covers the 53.5 ms Pareto point).

## Metrics & conclusions (finished 200-ep `r4a`, evaluated 2026-12-07)

### M6 PyTorch evaluation (`detectors_2026-12-07_190626.csv`, `profile_2026-12-07_190746.csv`, `detection_distance_conf0.25_2026-12-07_190817.json`)
- **val2017-edge49 (5,000 images, 26,779 boxes @ 320):** `mAP50 = 0.3785`, `mAP50-95 = 0.2579`, `P@0.25 = 0.700`, `R@0.25 = 0.394` (on `phase1_15`: `mAP50 = 0.4072`, `mAP50-95 = 0.2782`, `R@0.25 = 0.429`). Recall@0.25 improves on stock `yolo26n_320` (`0.394` vs `0.345`) with 2.38M params vs 0.64M for `pico_r3` (`0.283`).
- **Laptop compute (`256 x 320`, `2,384,391` params, `1.0526` GFLOPs):** `cpu1t_forward_ms = 16.83`, `cpu1t_end_to_end_ms = 18.03`; `gpu_forward_ms = 7.16`, `gpu_end_to_end_ms = 10.93`.
- **NYU-Edge v1 test (49 classes, `n = 2,740`):** at `conf = 0.25`, `nyu_rate_le_2m = 0.426` (`914/2740` all distances matched; matches `yolo26n_320`'s `0.424` and far exceeds `pico_320`'s `0.280`). At `conf = 0.10` (`detection_distance_conf0.1_2026-12-07_190839.json`), `nyu_rate_le_2m = 0.544` (`1234/2740`).
- **OwnCheck v1 (28 placements, 4 objects):** at `conf = 0.25`, `owncheck_frames_found = 0.434`, `14/28` placements found; at `conf = 0.10`, `0.620` frames, `19/28` placements found. No 320 px model finds all 4 OwnCheck objects up to 2 m at `conf = 0.25`.

### M7 Board export, int8 & Vela (`2026-12-07_r4a_ep200`, `2026-12-07_r4a_ep200_with_feat`, `chip_fit_2026-12-07_191856.{csv,md}`, `detectors_2026-12-07_191349.csv`, `detection_distance_conf0.25_2026-12-07_191855.json`)
- **Vela 5.2.0 (`ethos-u55-64`, `256 x 320` int8):** **112.9 ms (8.9 FPS)**, **1,121.8 KiB** SRAM, **2,327.4 KiB** Flash, **1,267 NPU ops / 0 CPU ops** (`int8 6,459,176 B`, `vela 2,753,616 B`) — **FITS D-31** (`<= 200 ms`, `<= 2,432 KiB` SRAM, `16 MiB` Flash).
- **Vela with neck feature outputs (`2026-12-07_r4a_ep200_with_feat`, `feat_p3 (1,64,32,40)` + `feat_p4 (1,128,16,20)`):** **112.8 ms (8.9 FPS)** (`112.76 ms`), **1,121.8 KiB** SRAM, **2,327.3 KiB** Flash, **1,267 NPU ops / 0 CPU ops** (`vela 2,753,712 B`) — zero NPU speed or SRAM penalty for exporting EXP-20 neck features alongside detections.
- **Board-path accuracy (`256 x 320` letterbox, raw decode + NMS):**
  - `val2017-edge49`: `onnx_fp32` == `tflite_fp32` (`mAP50 0.3693, mAP50-95 0.2504, P@0.25 0.697, R@0.25 0.384`) -> `tflite_int8` (`mAP50 0.3594, mAP50-95 0.2410, P@0.25 0.694, R@0.25 0.370`; drop of `-0.0094` mAP50-95).
  - `NYU <= 2 m @ 0.25`: `0.425` (ONNX fp32) -> **`0.408`** (TFLite int8, beating stock `yolo26n` int8 `0.398` and `pico_r3` int8 `0.259`). `OwnCheck frames`: `0.434` -> `0.386` (`12/28` placements).
- **Caveats:** Vela figures are NPU compiler estimates only (no physical board run, no camera capture, letterbox, or firmware C top-N decode timing). Pretrained on COCO 2017 then fine-tuned on COCO train2017-edge49 (`96.7 K` images); OwnCheck still misses remote at distance and flat book at `conf = 0.25`.
