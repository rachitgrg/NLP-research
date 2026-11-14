# EXP-19 · Run 4: detector from pretrained weights (timing test done, training not run)

**Status (2026-11-14):** script ready; the 1-epoch timing test passed; **runs 4a and 4b not trained**. No accuracy number here is a result.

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

## Run 4a (started 2026-11-14 21:02 by the user)
- `train_run4.py finetune --epochs 200 --patience 50 --no-pin-memory --name r4a_yolo26n_ft49_320`, git `c6b994b`; output `module3_edge/edge_training/runs/r4a_yolo26n_ft49_320/` + `_meta.json`.
- MuSGD lr0 0.01 (auto), batch 64, 4 workers, 2.6 GB GPU memory, ≈ 4.3 it/s. Ultralytics removed 3 duplicate labels (train2014 images 201706, 214087, 522365).
- Plan: ≈ 12–14 h now (≈ 110–130 epochs), pause with Ctrl+C, continue with `resume --name r4a_yolo26n_ft49_320`. Record every pause/resume here.

## Commands (each run needs the user's OK)
```
cd module3_edge
..\.venv\Scripts\python edge_training\train_run4.py finetune --epochs 200 --patience 50 --no-pin-memory
..\.venv\Scripts\python edge_training\train_run4.py resume --name <run>     # only after a crash
..\.venv\Scripts\python edge_training\train_run4.py distill --teacher edge_training\runs\<4a>\weights\best.pt --epochs 200 --patience 50 --no-pin-memory
```
Epoch budget: set once, high enough. A finished run cannot be extended without a restart cost (Ultralytics strips the optimizer at the end; a new run from `best.pt` restarts warm-up and the LR schedule: EXP-12 run 2 fell from 0.0899 to 0.0383 mAP50-95 at epoch 3 and passed run 1 again only at epoch 67). With `optimizer=auto` and > 10,000 iterations Ultralytics picks MuSGD, lr0 0.01 (the 1-epoch timing test got AdamW instead).

Then the M6 evaluators (`edge_bench/`) and the M7 board path (`edge_export/`, `.venv-chip`) on both.

## Metrics, conclusion, caveats
To be filled after the runs (val2017-49, NYU ≤ 2 m detection, OwnCheck, int8 + Vela; compare with run 3 and stock YOLO26n).
