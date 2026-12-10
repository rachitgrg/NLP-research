# EXP-12 run 3 · pico-A r3 (candidate B) at 320 px, from scratch, 250 epochs

**Status: finished.** Started 2026-11-09 23:40:07, ended 2026-11-10 19:47 ("250 epochs completed in 20.113 hours"). All 250 epochs ran; early stopping (patience 50) never triggered. Best epoch = **249** (`best.pt`), mAP50-95 0.17147; epoch 250 gave 0.17144.

Design and setup: `../run3_design_2026-11-09/README.md` (§1 candidate sizes for the D-27 board budget, §4 run-3 setup).

| Field | Value |
|---|---|
| Model | `module3_edge/edge_training/pico_a_r3.yaml` = candidate B (`pico_a.yaml` with max_channels 512 → 1024), `nc: 49`. 709,492 training params, 635,341 deployed; 0.4643 GFLOPs at 320 square (Ultralytics `get_flops`, THOP, 2 × MACs; training model). |
| Data | Train: `data/yolo_coco2017train_edge49/` = COCO train2014 + (val2014 − val2017 ids), 96,662 images, 624,524 boxes, same 49-class rule as runs 1–2. Build report `module3_edge/edge_training/build_report_run3_2026-11-09_230253.json`. Val: `data/yolo_val2017_edge49` (5,000 images, 26,779 boxes), unchanged. |
| Settings | From random weights (`init_weights: null`), imgsz 320, batch 64, workers 4, seed 0, epochs 250, patience 50, Ultralytics defaults otherwise (`optimizer=auto` → MuSGD lr 0.01, momentum 0.9; `close_mosaic: 10`). Full arguments: `args.yaml`. |
| Command | from `module3_edge/`: `..\.venv\Scripts\python edge_training\train_pico.py --config pico_a_r3 --train-set coco2017train --imgsz 320 --epochs 250 --patience 50 --name pico_a_r3_49c_320_2026-11-09` |
| Code | meta file records git `a9fc8dd` with the run-3 code uncommitted at start (committed in `b0411e7`, M3). |
| Run | `module3_edge/edge_training/runs/pico_a_r3_49c_320_2026-11-09/` (gitignored); log `…_2026-11-09.log`, `.err.log`; meta copied here. |
| Environment | Windows 11, RTX 3050 6 GB laptop GPU, Python 3.13.1, torch 2.11.0+cu128 (CUDA 12.8), ultralytics 8.4.172. |
| Weights | `best.pt` 1,776,965 bytes, SHA-256 `b0d200b1a628d462e10cfcf1535e5d7b8fe6122d7109d9cf7bcee36e606e68ba` (`last.pt` is a different file, epoch 250). |

## Results
Recorded 2026-11-12 from `results.csv` and the final validation of `best.pt` in the run log. Files here: `results.csv`, `args.yaml`, `results.png`, `BoxPR_curve.png`, `confusion_matrix_normalized.png`, `pico_a_r3_49c_320_2026-11-09_meta.json`, per class `per_class_val2017_edge49_run3_2026-11-12.csv`.

Validation: `data/yolo_val2017_edge49`, Ultralytics defaults (conf 0.001, iou 0.7), at each run's own training size.

| Run | Model | Input | Start | Epochs | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|---|---|
| 1 | pico-A (354 K deployed) | 224 | from scratch | 90 | 0.425 | 0.161 | 0.153 | 0.0899 |
| 2 | pico-A | 224 | run 1 `best.pt` | 100 (190 total) | 0.424 | 0.180 | 0.168 | 0.0998 |
| 2 at 320 (no retraining, design §3) | pico-A | 320 | — | — | 0.407 | 0.202 | 0.179 | 0.1063 |
| **3** | **pico-A r3 (635 K deployed)** | **320** | **from scratch** | **250** | **0.459** | **0.274** | **0.267** | **0.171** |

- **vs run 2:** mAP50-95 +0.071 (+71 % relative; +61 % against run 2 evaluated at 320), mAP50 +0.099, recall +0.094. Higher for **all 49 classes**.
- **Course:** passed run 2's best (0.0998) at epoch 23. mAP50-95 at epochs 50 / 100 / 150 / 200 / 250: 0.126 / 0.143 / 0.152 / 0.161 / 0.171. Epochs 230 → 240 gave +0.0017; the last 10 (mosaic off, lr → 0.0001) +0.0028. **Still rising slowly at the end, not converged.**
- **Own-check objects (mAP50-95, run 2 → run 3):** bottle 0.032 → 0.074, cup 0.062 → 0.122, remote 0.007 → 0.031, book 0.0035 → 0.021. Other targets: cell phone 0.081 → 0.138, laptop 0.214 → 0.361, mouse 0.160 → 0.286, keyboard 0.153 → 0.273.
- **Large objects** that lost when run 2 was simply evaluated at 320 now gain: bed 0.304 → 0.382, dining table 0.196 → 0.249 (design §3 expected this from training at 320; now measured).
- **Still weak (small objects):** spoon and hair drier below mAP50 0.02; handbag, knife, toothbrush, backpack, remote below 0.06. Toaster (9 val boxes) and hair drier (11) are noise-level.
- **Recall is low** (0.274, at Ultralytics' max-F1 confidence; recall at the app's 0.25 is not measured yet). The run-2 smoke test showed OwnCheck scores below 0.25; whether run 3 clears 0.25 on OwnCheck is measured in M6 (`detection_distance.py` at 0.25 and 0.10).
- Wall time 20.1 h (median epoch 292 s, no epoch above 345 s, no pauses), within the 21.8 h estimate.
- Inference time in the log (0.3 ms/image) is batched GPU validation, not edge latency (M6–M7).

**Conclusion:** run 3 is the best pico-A so far and replaces run 2 for M6 (EXP-15). The wider model (B, 635 K deployed params), 320 px input and +43 % training images together lifted mAP50-95 from 0.100 to 0.171; this run does not separate the three effects. Absolute accuracy is still modest (stock YOLOv8n at 640 scores mAP50-95 0.322 on the same 49 classes, EXP-15 cross-check, but with different training data and far more compute). Whether pico-A is good enough for the assistant is decided by the M6 comparison and the D-30 rule (detection rate at ≤ 2 m vs YOLO26n at 320); no claim yet.

## Caveats
- Three changes at once vs run 2 (model width, input size, data); no ablation.
- Not converged at 250 epochs; a longer run would likely add a little (not measured).
- Stock models were trained on COCO train2017 (118 K images, 80 classes) for longer; M6 gaps are partly training budget.
- Chip fit (int8 size, Vela SRAM/flash, latency) is unverified until M7.
