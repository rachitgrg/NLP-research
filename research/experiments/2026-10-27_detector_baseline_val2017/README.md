# EXP-11 — Clean detector baseline on COCO val2017 (roadmap R2)

**Date:** 2026-10-27 · **Question:** is the fine-tuned 15-class YOLOv8n better than stock `yolov8n.pt` on the same 15 classes, on images neither model was trained on? (Decision D-05, claim C4.)

## Setup
| Item | Value |
|---|---|
| Script | `module2_vision/training/evaluate_baseline.py` (commit `6099ddc`; 5 unit tests in `module2_vision/tests/test_evaluate_baseline.py`) |
| Models | fine-tuned `module2_vision/training/runs/train/weights/best.pt` (EXP-03: 15 classes, COCO train2014 only, from `yolov8n.pt`); stock `module2_vision/weights/yolov8n.pt` (80 classes, trained on COCO train2017) |
| Data | COCO val2017: 5,000 images (`val2017.zip`, MD5 `442b8da7639aecaf257c1dceb8ba8c80`) + `instances_val2017.json` (`annotations_trainval2017.zip`, MD5 `f4bbac642086de4f52a3fdda2de5fa2c`); downloaded 2026-10-27 from images.cocodataset.org with the user's approval, in `data/raw/coco2017/` |
| Labels | boxes of the 15 classes, `iscrowd` = 0, zero-area boxes dropped: 19,185 boxes in 3,502 images; the other 1,498 images kept as background (false positives count). Same boxes written twice, in 15-class indices (fine-tuned) and COCO-80 indices (stock) |
| Scoring | Ultralytics `model.val()`, conf 0.001, NMS IoU 0.7, 640 px, batch 1. AP is computed only for classes with labels, so the stock model's 65 other classes don't enter the means |
| Environment | Python 3.13.1, torch 2.11.0+cu128, ultralytics 8.4.172, RTX 3050 6 GB laptop GPU |
| Files | `baseline_val2017_2026-10-27_143755.csv/.json` = **the run of record** (all 5,000 images); `baseline_val2017_2026-10-27_143648.*` = 200-image pipeline check, not a result |

## Results (5,000 images)

| Model | mAP50 | mAP50-95 | Precision | Recall | Inference (ms/img, batch 1) |
|---|---|---|---|---|---|
| Fine-tuned (best.pt, 15 classes) | 0.444 | 0.310 | 0.540 | 0.428 | 6.7 |
| Stock (yolov8n.pt, 80 classes) | **0.496** | **0.348** | **0.572** | **0.466** | 6.7 |

Per class (AP50): the stock model is ahead on **all 15 classes**.

| Class | Boxes | Fine-tuned | Stock | Difference |
|---|---|---|---|---|
| person | 10,777 | 0.725 | 0.742 | −0.017 |
| chair | 1,771 | 0.352 | 0.400 | −0.048 |
| dining table | 695 | 0.367 | 0.431 | −0.064 |
| couch | 261 | 0.535 | 0.585 | −0.049 |
| bed | 163 | 0.538 | 0.588 | −0.050 |
| bottle | 1,013 | 0.430 | 0.453 | −0.023 |
| cup | 895 | 0.433 | 0.486 | −0.053 |
| bowl | 623 | 0.484 | 0.528 | −0.043 |
| laptop | 231 | 0.661 | 0.697 | −0.036 |
| cell phone | 262 | 0.331 | 0.397 | −0.066 |
| book | 1,129 | 0.153 | 0.194 | −0.041 |
| tv | 288 | 0.667 | 0.711 | −0.044 |
| backpack | 371 | 0.151 | 0.198 | −0.047 |
| umbrella | 407 | 0.475 | 0.537 | −0.062 |
| suitcase | 299 | 0.355 | 0.500 | −0.145 |

## Conclusion
- Fine-tuning on 15 classes did **not** improve detection of those classes on clean data; it made every class worse (−0.017 to −0.145 AP50, −0.052 overall). The EXP-03 figure (mAP50 0.481 on a train2014 hold-out, C4) was optimistic, as expected: that hold-out overlaps the stock model's train2017 training data.
- Both models take the same time per image, so speed is no reason to prefer either.
- This contradicts the desk trials behind D-05 (EXP-05: fine-tuned found a bottle near a face more often, C6). Those were 2 scenes with separate recordings; this is 5,000 images. The paper should report EXP-11 as the detector comparison.
- D-05 needs a new decision (roadmap R2 anticipated this: "keep the 80-class model, since its larger vocabulary is worth more"). **Not changed yet: waiting for the user.**

## Caveats
- val2017 is the stock model's standard validation set: Ultralytics may have used it to choose checkpoints or hyperparameters, which would favour stock slightly. It was not used for training either model.
- One run; mAP has no confidence interval here. With 19,185 boxes and a lead on every class the direction is clear; the size of small per-class gaps (person, bottle) is less certain.
- COCO photos are not webcam frames from a blind user's viewpoint (see `references/README.md`, ORBIT). EXP-11 measures general detection quality, not the app's success rate.
- Inference time is from the Ultralytics validator (batch 1, model only); the 200-image check showed 10.0 ms for whichever model ran first (warm-up), so only the full run is cited.
