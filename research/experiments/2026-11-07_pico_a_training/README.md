# EXP-12 · pico-A: 49-class detector trained from scratch (WORK.md M1)

**Status: finished 2026-11-07 17:13 (90 epochs, 6.733 h). Final val2017-edge49: mAP50 0.153, mAP50-95 0.0899 (best = last epoch; still improving).**

**Run 2 (2026-11-07 23:41 → 2026-11-08 10:37, finished):** continued from this run's `best.pt` for 100 more epochs, patience 30 (early stopping never triggered; best = last epoch). Record: `run2_2026-11-07/README.md`. Run 2 is the better run so far; M6 uses the better run and says which.

**Run 3 (2026-11-09 23:40 → 2026-11-10 19:47, finished):** candidate B at 320 px on train2014 + val2014 − val2017, 250 epochs from scratch: mAP50-95 **0.171** (best epoch 249), better than run 2 for all 49 classes; the best pico-A, used in M6. Record: `run3_2026-11-09/README.md`.

**Run-3 design (2026-11-09):** candidate sizes for the board budget (D-27) and run 2 validated at 320 without retraining: `run3_design_2026-11-09/README.md`.

| Run | Start | Epochs | mAP50 | mAP50-95 |
|---|---|---|---|---|
| 1 | from scratch | 90 | 0.153 | 0.0899 |
| 2 | run 1 `best.pt` | 100 (190 in total) | 0.168 | 0.0998 |
| 3 | from scratch, candidate B (635 K deployed), 320 px, 96.7 K images | 250 | 0.267 | **0.171** |

| Field | Value |
|---|---|
| Goal | Our own tiny detector for the edge profile (D-22): a YOLO26 detection model scaled to a microcontroller budget, trained from scratch on 49 indoor COCO classes (D-24). Compared with stock models in M6 (EXP-15). |
| Model | `module3_edge/edge_training/pico_a.yaml`: Ultralytics 8.4.172 `yolo26.yaml` with `nc: 49`, scale n = [depth 0.33, width 0.125, max channels 512]. **414,228 params; 0.1957 GFLOPs at 224** (Ultralytics `get_flops`, THOP, 2 × MACs; PyTorch `FlopCounterMode` gives 0.1858 for the same input, convention to be fixed in M6). Size by class count: `pico_a_size_by_classes_2026-11-07.json` (15 → 387,266; 49 → 414,228; 80 → 475,112 params). |
| Data | Train: COCO train2014, images with ≥ 1 kept box: 67,705 images, 439,507 boxes. Val: COCO val2017, all 5,000 images (932 background), 26,779 boxes. Kept = category in `EDGE_CLASSES`, `iscrowd` = 0, clipped box > 1 px wide and tall. No train/val image-id overlap. `build_report_2026-11-07_100402.json` (copy; annotation SHA-256 inside). Data folders: `data/yolo_coco2014_edge49/`, `data/yolo_val2017_edge49/` (hard links, gitignored). |
| Script | `module3_edge/edge_training/train_pico.py` (builds `pico_data.yaml` from `DATA_DIR`, checks the model size, writes `<name>_meta.json`, calls `YOLO(pico_a.yaml).train(...)`). |
| Settings | epochs 90, imgsz 224, batch 64, workers 4, seed 0, `pretrained=False`, Ultralytics defaults otherwise (`optimizer=auto`, AMP on: the AMP self-check used the local `module2_vision/weights/yolo26n.pt`, no download). Full arguments: `runs/<name>/args.yaml` (copied here at the end). |
| Environment | Windows 11, RTX 3050 6 GB laptop GPU, Python 3.13.1, torch 2.11.0+cu128 (CUDA 12.8), ultralytics 8.4.172. |
| Code version | Started from the working tree on top of commit `77024bb` (M0) with the M1 code not yet committed; the meta file records `77024bb`. The M1 commit holds the exact code used. |
| Run | `module3_edge/edge_training/runs/pico_a_49c_224_2026-11-07/` (gitignored), log `runs/pico_a_49c_224_2026-11-07_{stdout,stderr}.log`, meta `runs/pico_a_49c_224_2026-11-07_meta.json`. Started 2026-11-07 10:29:03 as a separate process (survives closing the session); resumable with `train_pico.py --resume pico_a_49c_224_2026-11-07`. |
| Duration | Estimated 5.6 h (90 × 225 s timing test); **measured 6.733 h** (log "90 epochs completed in 6.733 hours"; `results.csv` cumulative time 24,237.5 s). Epochs ran slower (about 200–340 s) while the laptop was in normal use. Not interrupted, no resume (meta file has no `resumed` entry). |

## Timing test (2026-11-07, `timing_test/`)
One epoch with the same data and settings (`--epochs 1 --name timing`): **225.18 s** for training + validation (`timing_test/results.csv`); the log reports 0.063 h. Batch 64 fit in GPU memory. After 1 epoch: mAP50 0.0021, mAP50-95 0.00075 on the 49-class val set (untrained model, as expected). With only 1 epoch, `optimizer=auto` chose AdamW (lr 0.000189); for the 90-epoch run its log shows **MuSGD (lr 0.01, momentum 0.9)**.

## Results (2026-11-07)
Files here (copied from the gitignored run folder): `results.csv` (per epoch), `args.yaml` (all Ultralytics arguments), `pico_a_49c_224_2026-11-07_meta.json`, `results.png`, `confusion_matrix_normalized.png`, `BoxPR_curve.png`, `per_class_val2017_edge49_2026-11-07.csv` (final validation table parsed from the run's stdout log). Weights stay in `module3_edge/edge_training/runs/pico_a_49c_224_2026-11-07/weights/` (`best.pt` = `last.pt`, 1,151,109 bytes each; gitignored).

**Final validation** of `best.pt` on `yolo_val2017_edge49` (5,000 images, 26,779 boxes), imgsz 224, Ultralytics validation defaults (conf 0.001, IoU 0.7):

| | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| all 49 classes | 0.425 | 0.161 | **0.153** | **0.0899** |

Per epoch (`results.csv`, end-of-epoch validation):

| Epoch | mAP50 | mAP50-95 |
|---|---|---|
| 1 | 0.0077 | 0.00083 |
| 30 | 0.134 | 0.0615 |
| 60 | 0.146 | 0.0768 |
| 90 | 0.153 | 0.0899 |

- **Best epoch = 90 (the last):** mAP50-95 rose every epoch to the end (about +0.0005 per epoch over epochs 74–80, +0.0006 to +0.0008 over 81–90, when `close_mosaic: 10` turns mosaic off), so the model is not converged at 90 epochs.
- **Per class (mAP50-95):** best toilet 0.315, bed 0.287, pizza 0.263, tv 0.255, person 0.228; 11 of 49 classes below 0.01. Recall 0 for 8 classes: handbag, wine glass, spoon, remote, toaster, scissors, hair drier, toothbrush (their precision of 1.0 or 0 is an artefact of no predictions, not a result). Small objects (book 0.0039, knife 0.0038, fork 0.0072, bottle 0.028) are weak at 224 px.
- Inference time in the log (0.2 ms/image) is batched GPU validation, not an edge latency; device latency comes in M6–M7.

**Conclusion:** pico-A (414 K params) trains from scratch to mAP50 0.153 / mAP50-95 0.090 on the 49 indoor classes in 90 epochs. That is low and still rising; whether it is good enough for the assistant's target classes is decided by the M6 comparison (EXP-15) against stock YOLO26n / YOLOv8n, not here. No claim is made yet (next claim ID C25 unused).

## Caveats (known before results)
- Trained from scratch on COCO train2014 (67,705 images, 49 classes) for 90 epochs. Stock YOLO26n / YOLOv8n were trained on COCO train2017 (118 K images, 80 classes) for many more epochs, so a gap in M6 is partly training budget, not only model size.
- Rare classes have few training boxes: hair drier 135 (11 in val), toaster 156 (9 in val); their AP will be noisy.
- val2017 is the stock models' standard validation set; EXP-11 showed it is clean for the 15-class comparison.
