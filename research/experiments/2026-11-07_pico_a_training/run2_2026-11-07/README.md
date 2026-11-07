# EXP-12 run 2 · pico-A continued from run 1's best.pt

**Status: running (started 2026-11-07 23:41:39).** Final scores, the stopping epoch and the comparison with run 1 are added when it ends. It must finish before M6 (M6 needs the GPU free for speed measurements); M6 uses the better of runs 1 and 2 and says which.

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
_Pending._ Run 1 for comparison (val2017-edge49, imgsz 224): mAP50 0.153, mAP50-95 0.0899 (`../README.md`).
