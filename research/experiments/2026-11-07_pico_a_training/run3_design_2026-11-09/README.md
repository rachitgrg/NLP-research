# EXP-12 run 3 design · which pico-A fits both boards, and does 320 px help? (2026-11-09)

**Status:** measurements done, no training. Feeds the choice of the run-3 configuration (D-27) and the single long training run on the college cluster.

## Why
After run 2 (mAP50-95 0.0998 at 224) the user proposed one long run instead of a third continued run, with more data (COCO 2017 train equivalent), a 320 px input and a wider model, provided it still fits the microcontroller. On 2026-11-09 the user named the two boards and asked for a model that fits **both** (D-27):

| Board (user's figures, 2026-11-09; datasheets checked in M7) | Memory |
|---|---|
| ESP32-S3 | 512 KB internal SRAM + up to 8 MB external PSRAM |
| Grove Vision AI V2 | 2.5 MB internal SRAM, no PSRAM |

Fit rule used here: peak activation memory ≤ 512 KiB (ESP32-S3 internal SRAM, weights in flash/PSRAM) **and** int8 weights + peak activations ≤ 2.5 MiB (Grove V2, everything in SRAM).

## 1. Candidate sizes and working memory (`pico_candidates_2026-11-09_160744.*`)
Script: `module3_edge/edge_training/profile_candidates.py --with-yolo26n` (CPU, no data; tests `module3_edge/tests/test_profile_candidates.py`). Git `a9fc8dd` + uncommitted M3 / run-3 code; Python 3.13.1, torch 2.11.0+cu128, ultralytics 8.4.172. Method in the script header. Short version:
- **Deploy params** = after `model.fuse()` (BatchNorm folded, the unused one-to-many head removed): what a chip stores. Training params are larger (pico-A: 414,228 trained, 354,365 deployed).
- **GFLOPs** = Ultralytics `get_flops` (THOP, 2 × MACs) of the deploy model at h × w. (EXP-12's 0.1957 at 224 is the training model with both heads.)
- **Peak activations** = the forward pass replayed op by op; at each op, all activation buffers still needed later are summed (int8, 1 byte per element, input image included, weights excluded; buffers freed after last use; an activation function fused into its conv). It is an **estimate of a planner's arena**, not a runtime measurement; real converters (TFLite Micro, ESP-DL, Vela) are measured in M7. Check: pico-A at 224 gives 250,880 B = 3×224×224 + 8×112×112, the hand calculation (unit test).
- **320 × 240 is not a valid input:** 240 is not a multiple of the model stride 32 (the P5 concat fails). The QVGA camera frame must be padded to **256 × 320** (h × w); that size is used here.

| Candidate | Scale [depth, width, max ch] | Deploy params | GFLOPs 224 / 256×320 / 320 | Peak act. 224 / 256×320 / 320 (bytes) | Weights + peak at 256×320 |
|---|---|---|---|---|---|
| A pico-A now | [0.33, 0.125, 512] | 354,365 | 0.154 / 0.251 / 0.315 | 250,880 / 409,600 / 512,000 | 763,965 |
| **B deep ×2** | [0.33, 0.125, **1024**] | 635,341 | 0.183 / 0.299 / 0.375 | 250,880 / 409,600 / 512,000 | 1,044,941 |
| C width 0.1875 | [0.33, 0.1875, 512] | 742,087 | 0.318 / 0.519 / 0.650 | 351,232 / 573,440 / 716,800 | 1,315,527 |
| C8 = C, first layer 8 ch | as C, stem 8 | 740,135 | 0.301 / 0.493 / 0.616 | 324,576 / 529,920 / 662,400 | 1,270,055 |
| D width 0.1875 + deep | [0.33, 0.1875, 1024] | 1,363,231 | 0.382 / 0.625 / 0.782 | 351,232 / 573,440 / 716,800 | 1,936,671 |
| D8 = D, first layer 8 ch | as D, stem 8 | 1,361,279 | 0.365 / 0.598 / 0.749 | 329,280 / 537,600 / 672,000 | 1,898,879 |
| **E deep ×2, 2 blocks** | [**1.0**, 0.125, **1024**] | 766,449 | 0.223 / 0.365 / 0.457 | 250,880 / 409,600 / 512,000 | 1,176,049 |
| ref YOLO26n (stock, 80 cl.) | [0.50, 0.25, 1024] | 2,408,932 | 0.658 / 1.076 / 1.347 | 439,040 / 716,800 / 896,000 | 3,125,732 |

Findings:
- **The peak is always at the first layer** (input image + first conv output) for A, B, C, D, E, so it depends only on the input size and the first layer's channels. Widening the deep layers (B: `max_channels` 512 → 1024; E: also two blocks per C3k2) adds parameters and a little compute but **no working memory**.
- **Fits both boards:** A, B, E at 224 and at 256 × 320 (409,600 B = 400 KiB of 512 KiB; 112 KiB left for everything else on the ESP32-S3, to be checked in M7). At 320 × 320 the peak is 512,000 B, 12 KiB under the limit: on paper only, no headroom. **C, C8, D, D8 do not fit the ESP32-S3's SRAM at 256 × 320** (a plain 1.5× width doubles the first layer to 16 channels; even with the first layer kept at 8, a later concat exceeds 512 KiB).
- **Stock YOLO26n fits neither rule at 256 × 320**, and at 224 its weights + activations (2,847,972 B) exceed the Grove V2's 2.5 MiB (2,621,440 B). (Its 80 classes cost little; the size is the scale.) This is the case for our own smaller model.
- Grove V2 limit is never the binding one for A/B/E (≤ 1.18 MB of 2.5 MiB).
- Caveat: the estimate assumes a whole-tensor planner with no tiling and no extra scratch buffers; operator support (e.g. the C2PSA attention block, the end-to-end top-k post-processing) on ESP-DL and on the Grove's Ethos-U55 NPU is **not checked yet** (M7, or earlier if the user approves the tools).
- `pico_candidates_2026-11-09_160727.*` is an earlier run of the same script in which candidate E used depth 0.67; Ultralytics rounds 2 × 0.67 to 1 block, so that E row equals B. Superseded by `_160744`, kept for traceability.

## 2. Run 2 `best.pt` validated at larger inputs, no retraining (`val_sizes_2026-11-09_160818.json`, per class `val_sizes_per_class_2026-11-09_160818.csv`)
Script: `module3_edge/edge_training/val_sizes.py --weights edge_training/runs/pico_a_49c_224_2026-11-07_run2/weights/best.pt --sizes 224 320 --rect-sizes 320`. Data `yolo_val2017_edge49` (5,000 images), Ultralytics val defaults (conf 0.001, IoU 0.7), batch 32, RTX 3050. Weights SHA-256 in the JSON. "320_rect" = rectangular batches, i.e. 320 × 256 for 640 × 480 images (the chip's padded QVGA input).

| Input | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| 224 (trained size) | 0.428 | 0.178 | 0.1695 | 0.1008 |
| 320 square | 0.407 | 0.202 | 0.1791 | 0.1063 |
| 320 rect (≈ 256 × 320) | 0.412 | 0.203 | 0.1797 | 0.1055 |

- 224 here gives 0.1008 vs 0.0998 in the run-2 training log for the same weights (standalone val vs end-of-training val; difference not investigated, 0.001).
- At 320, mAP50-95 rises by +0.0055 and recall by +0.024 **without retraining**; 33 of 49 classes improve. Gains are on small and mid-size objects: bottle 0.030 → 0.048, cup 0.063 → 0.083, remote 0.005 → 0.011, book 0.003 → 0.007, mouse 0.167 → 0.214, clock 0.161 → 0.208, laptop 0.216 → 0.269.
- Large objects lose: bed 0.304 → 0.248, dining table 0.199 → 0.143, cat 0.242 → 0.192. Expected: the model learned object sizes at 224, and at 320 big objects appear larger than anything it saw. Training at 320 should remove this loss; that is an expectation, not a result.
- Small objects stay weak even at 320 (book, remote, spoon, knife, toothbrush, handbag below 0.012 mAP50-95).

## 3. Operator support on both boards (web check, 2026-11-09; no tool run yet)
Operators pico-A uses (from the Ultralytics 8.4.172 source: `nn/modules/block.py`, `head.py`): Conv 3×3/1×1 (stride 1, 2), depthwise Conv 3×3, SiLU (= Sigmoid × Mul), Split, Concat, Add, MaxPool 5×5 stride 1 (SPPF), nearest Upsample ×2; in the C2PSA attention block Reshape, Transpose, MatMul, Softmax, Mul; in the end-to-end head ReduceMax, **TopK**, **Gather**.

| Operators | ESP32-S3 (ESP-DL) | Grove V2 NPU (Ethos-U55, Vela 5.2.0) | Grove CPU fallback (TFLite Micro) |
|---|---|---|---|
| Conv, depthwise Conv, Add, Mul, Sigmoid, Concat, Split, MaxPool | yes (int8) | yes | – |
| Resize nearest (Upsample ×2) | yes (int8 only) | yes (scale 2×/4×/8× only) | – |
| Reshape, Transpose, MatMul, Softmax (attention) | yes | yes, with constraints: MatMul input int8; Softmax H × W < 65,536 (ours: 80 tokens at 256 × 320); Transpose has data-type/permutation rules (not checked for our permutation) | – |
| ReduceMax | yes | yes | yes |
| **TopK** | yes (K constant) | **no** | **no (no TopK kernel)** |
| **Gather** | yes | **no** (U85 only) | yes |

- **Consequence:** the network body runs on both boards; the end-to-end box selection (TopK) cannot run on the Grove V2 at all. Export the model **without** the in-graph selection and do it in firmware code on both boards: per anchor, best class score, keep scores above the threshold, keep the top N (YOLO26's one-to-one head needs no NMS). At 256 × 320 that is 1,680 anchors × 49 classes (32 × 40 + 16 × 20 + 8 × 10). This is an export setting, not a training change.
- Not verified until the real tools run on our model (Vela `--supported-ops-report` / compile summary, ESP-DL quantizer): the Transpose permutation rules, and whether the Grove firmware uses a Vela/driver version with the same support.

**Speed on the ESP32-S3 (Espressif's published numbers):**
- ESPDet-Pico (Ultralytics YOLOv11-based, 0.36 M params): 0.17 GFLOPs at 224 → 126.2 ms; 0.60 GFLOPs at 416 → 449.5 ms (both about 0.75 s per GFLOP).
- YOLO11n at 320: 6,184 ms (model stage).

**Estimate** for our candidates, assuming ESPDet-Pico's efficiency (latency ≈ 0.75 s × GFLOPs; FLOP conventions may differ):
- A at 256 × 320: ≈ 0.19 s.
- B at 256 × 320: ≈ 0.22 s.
- E at 256 × 320: ≈ 0.27 s.
- With YOLO11n's much lower efficiency per GFLOP, B would take about 1 s instead (cause of the gap not documented; the attention block is one suspect, unverified).

On the S3, speed, not memory, is the binding limit.

Sources:
- Vela supported operators (5.2.0): https://gitlab.arm.com/artificial-intelligence/ethos-u/ethos-u-vela/-/raw/main/SUPPORTED_OPS.md
- ESP-DL operator support (generated 2026-10-29): https://raw.githubusercontent.com/espressif/esp-dl/master/operator_support_state.md
- TFLite Micro op resolver: https://raw.githubusercontent.com/tensorflow/tflite-micro/main/tensorflow/lite/micro/micro_mutable_op_resolver.h
- ESPDet-Pico table: https://github.com/espressif/esp-detection
- YOLO11n on S3/P4: https://components.espressif.com/components/espressif/coco_detect/versions/0.3.2/readme
- Seeed YOLO26 on Grove V2 (YOLO26n, Vela-compiled int8 TFLite; no export details given): https://wiki.seeedstudio.com/ma_deploy_yolov26/

## Conclusion
- Recommended run-3 configuration: **B** (or **E** if the cluster allows comparing both), trained at 320 and deployed at 256 × 320: 0.64–0.77 M deploy params, 0.30–0.36 GFLOPs, 400 KiB peak activations, ≈ 1.0–1.2 MB with weights. Fits both boards by the rule above. Plain width increases (C, D) are ruled out by the ESP32-S3's SRAM.
- The free 320 check supports training at 320 for the small, target-like objects (bottle, cup, remote); the size of the gain after training at 320 is unknown until run 3.
- No claim (C25 unused).

## 4. Run-3 setup (user decisions 2026-11-09, code written; not run yet)
- **Hardware:** the user's laptop (RTX 3050 6 GB), the same GPU as runs 1–2.
  - The college cluster has a single A100, available in about 5 days. It is kept for side runs (E, B without attention) or a rerun.
  - A MacBook Air M5 was considered and not used for training: no CUDA (MPS backend), fanless (throttles under a multi-day load), and runs 1–2 were on the 3050.
- **One long run from random weights**, not a continuation of run 2:
  - the model (B) and the input size changed;
  - it avoids a learning-rate warm restart;
  - it gives one clean schedule and one number.
- **Settings:** about 200 epochs, patience 50; the final number of epochs is decided after a 1-epoch timing test.
- **Model:** `module3_edge/edge_training/pico_a_r3.yaml` = candidate B (`pico_a.yaml` with max_channels 512 → 1024). 709,492 training params, 635,341 deployed (equal to §1), 0.2266 GFLOPs at 224, 0.4643 at 320 (square).
- **Training data:** `module3_edge/edge_training/build_coco_run3.py` → `data/yolo_coco2017train_edge49/` = train2014 + (val2014 − val2017 ids). Same 49-class rule as runs 1–2.
  - Dry run on the annotation files: train2014 67,705 images / 439,507 boxes; val2014 − val2017 28,957 / 185,017 (5,000 val2017 ids dropped).
  - **Total 96,662 images, 624,524 boxes** (+43 % images).
  - val2017 ids in train2014: 0.
  - The validation set (`yolo_val2017_edge49`) is unchanged.
- **Images:** COCO val2014 zip downloading (user approved 2026-11-09; 6,645,013,297 B, http://images.cocodataset.org/zips/val2014.zip, Last-Modified 2018-07-11) to `data/raw/coco2014/_download_val2014/`, to be unpacked to `data/raw/coco2014/val2014/`.
- **Trainer:** `train_pico.py --config pico_a_r3 --train-set coco2017train --imgsz 320 --epochs 200 --patience 50` (new options; runs 1–2 defaults unchanged). Writes `pico_data_run3.yaml` (gitignored) and records the run-3 build report in the run meta.
- Tests: `module3_edge/tests/test_build_coco_run3.py` (6); module3 100 → 106.
- **Built 2026-11-09 23:02:**
  - **Download:** the val2014 zip was interrupted once at 4.60 GB (Claude Code stopped background jobs on low system memory) and resumed with `curl -C -`.
  - **Checks:** final size 6,645,013,297 B (exact); all 40,504 entries are `val2014/*.jpg`; zip CRC check passed.
  - **Unpacked** to `data/raw/coco2014/val2014/` (40,504 images). The zip is kept in `_download_val2014/` (6.6 GB; delete only with the user's OK).
  - **`build_coco_run3.py`:** 96,662 images / 624,524 boxes, all 96,662 hard-linked (no copies). Report: `module3_edge/edge_training/build_report_run3_2026-11-09_230253.json`.
- **1-epoch timing test (2026-11-09 23:03–23:11, RTX 3050 6 GB, batch 64, AMP, workers 4):**
  - 1 epoch = **314 s** (training 4 min 22 s at 5.8 it/s, 1,511 batches; the rest is validation and saving); GPU memory 1.78 GB.
  - Ultralytics warned "slow image access" (≈ 30 MB/s reads, hard links on D:); the training speed is probably limited by image loading, not the GPU.
  - One-time label scan about 3 min (cache saved, not repeated).
  - Estimate: 200 epochs ≈ 17.4 h, 250 ≈ 21.8 h; up to about +20 % while the laptop is in use (run 1: 6.7 h measured vs 5.6 h estimated).
  - Run folder `module3_edge/edge_training/runs/timing_r3_2026-11-09/` (gitignored; the 1-epoch numbers are not a result).
- **Full run 3 started 2026-11-09 23:40:07** (user approved 250 epochs):
  - Command: `train_pico.py --config pico_a_r3 --train-set coco2017train --imgsz 320 --epochs 250 --patience 50 --name pico_a_r3_49c_320_2026-11-09`.
  - Process: a separate Windows process (PID 58944), not tied to the Claude Code session.
  - Logs: `module3_edge/edge_training/runs/pico_a_r3_49c_320_2026-11-09.log` / `.err.log`. Meta: `runs/pico_a_r3_49c_320_2026-11-09_meta.json`.
  - Estimate: about 22 h (finish around 2026-11-10 21:30), longer if the laptop is in use.
  - Resume if interrupted: `train_pico.py --resume pico_a_r3_49c_320_2026-11-09`.
