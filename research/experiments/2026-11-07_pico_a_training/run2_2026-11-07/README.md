# EXP-12 run 2 · pico-A continued from run 1's best.pt

**Status: finished.** Started 2026-11-07 23:41:39, ended 2026-11-08 10:37 ("100 epochs completed in 10.931 hours"). It ran all 100 epochs: early stopping (patience 30) never triggered, and the best epoch is the last one (100).

| Field | Value |
|---|---|
| Why | Run 1 was still improving at its last epoch (mAP50-95 +0.0006 to +0.0008 per epoch over epochs 81–90, `../README.md`). The user approved a second run on 2026-11-07, while the GPU is idle during M2–M5. |
| Initial weights | Run 1's `best.pt` (= epoch 90): `module3_edge/edge_training/runs/pico_a_49c_224_2026-11-07/weights/best.pt`, 1,151,109 bytes, SHA-256 `57532d57603be4cb962f9b379dc3580b1d98bb2bba93138a983ecd5e73cc77b5`. `train_pico.py` checks that it is pico-A for `EDGE_CLASSES` (414,228 params, same 49 names) before training. The log reports "Transferred 708/708 items from pretrained weights". |
| How it continues | A **new** training run, not a resume: Ultralytics gets `pretrained=<best.pt>` (`engine/trainer.py` loads a str/Path `pretrained` into the model built from `pico_a.yaml`). Optimizer state, learning-rate schedule (3 warm-up epochs, then linear decay from lr 0.01 to 0.0001 over 100 epochs) and mosaic schedule (off for the last 10 epochs) **start again from the beginning**. `optimizer=auto` again chose MuSGD (lr 0.01, momentum 0.9), as in run 1. |
| Settings | As run 1: imgsz 224, batch 64, workers 4, seed 0, same data (`pico_data.yaml`, build report `build_report_2026-11-07_100402.json`), Ultralytics defaults otherwise. Changed: **epochs 100**, **patience 30** (stop when mAP50-95 hasn't improved for 30 epochs; Ultralytics fitness for detection = mAP50-95 only, `utils/metrics.py`, weights [0, 0, 0, 1]). |
| Command | from `module3_edge/`: `..\.venv\Scripts\python edge_training\train_pico.py --epochs 100 --patience 30 --init-weights edge_training\runs\pico_a_49c_224_2026-11-07\weights\best.pt --name pico_a_49c_224_2026-11-07_run2` (started as a separate hidden process; survives closing the session). |
| Code | `--init-weights` and `--patience` added to `train_pico.py` on 2026-11-07 (tests in `module3_edge/tests/test_train_pico.py`); meta file records git `9b81caa` + those uncommitted changes (committed with M2). |
| Run | `module3_edge/edge_training/runs/pico_a_49c_224_2026-11-07_run2/` (gitignored), logs `…_run2_{stdout,stderr}.log`, meta `pico_a_49c_224_2026-11-07_run2_meta.json` (copy here). |
| Environment | as run 1: RTX 3050 6 GB laptop GPU, Python 3.13.1, torch 2.11.0+cu128, ultralytics 8.4.172. |

## Progress
- Epochs 1–3 (results.csv): mAP50-95 0.0772, 0.0590, 0.0383. It falls at first because the learning rate climbs back to 0.01 during warm-up; early stopping counts from run 2's own best (epoch 1 so far).
- About 190 s per epoch (epochs 1–3, cumulative 614.7 s). **Estimate** for 100 epochs: 100 × 190 s ≈ 5.3 h → about 05:00 on 2026-11-08, earlier if early stopping triggers.

## Results
Recorded 2026-11-09 from `runs/pico_a_49c_224_2026-11-07_run2/results.csv` and the final validation in `…_run2_stdout.log` (copies here: `results.csv`, `args.yaml`, `results.png`, `BoxPR_curve.png`, `confusion_matrix_normalized.png`, per class `per_class_val2017_edge49_run2_2026-11-09.csv`).

Validation: `data/yolo_val2017_edge49` (5,000 images, 26,779 instances), imgsz 224, Ultralytics defaults (conf 0.001, iou 0.7), same as run 1.

| Run | Start | Epochs | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| 1 | from scratch | 90 | 0.425 | 0.161 | 0.153 | 0.0899 |
| 2 | run 1 `best.pt` | 100 (190 in total) | 0.424 | 0.180 | 0.168 | 0.0998 |

- `best.pt` (epoch 100): 1,153,093 bytes, SHA-256 `1da2928a1fa247801b439724040f802f09787118a39e5684ad3a5b26ac009285`.
- Course: mAP50-95 dropped to 0.0383 at epoch 3 (warm-up back to lr 0.01), first passed run 1's 0.0899 at epoch 67, and kept rising to 0.0998 at epoch 100. The last 10 epochs (mosaic off, lr → 0.0001) gave +0.005 (0.0947 at epoch 91 → 0.0998). Still rising at the end.
- Per class: mAP50-95 higher than run 1 for 41 of 49 classes. Own-check objects: bottle 0.028 → 0.032, cup 0.055 → 0.062, remote 0.004 → 0.007, book 0.0039 → 0.0035. Nine classes stay below mAP50 0.02 (handbag, wine glass, knife, spoon, remote, toaster, book, hair drier, toothbrush): small objects at 224 px.
- Wall time: 10.9 h. Typical epochs took 179 s (mean of the epochs under 400 s), but epochs 47 and 48 took 4,521 s and 17,062 s (about 6 h together). The cause is not recorded (likely the laptop sleeping or the GPU being busy; not verified). That pause is why it ended at 10:37 instead of the ~05:00 estimate.

**Conclusion:** run 2 is better than run 1 on recall, mAP50 and mAP50-95 (mAP50-95 +0.010, +11 % relative; precision unchanged, 0.424 vs 0.425) and is the current best pico-A. M6 uses run 2's `best.pt` unless a later run beats it. Absolute accuracy is still low (mAP50 0.168), and small objects (book, remote, utensils) are close to undetectable at 224 px. Comparison with stock models comes in M6 (EXP-15); no claim yet.
