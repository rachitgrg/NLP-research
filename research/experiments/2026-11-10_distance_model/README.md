# EXP-14: distance model and baselines (M5)

**Date:** 2026-11-10. **Milestone:** M5 (`paper_notes/WORK.md`). **Code:** `module3_edge/edge_distance/` (`features.py`, `baselines.py`, `model.py`, `rows.py`, `train_distance.py`, `detect_nyu.py`, `eval_distance.py`, `metrics.py`), committed in the M5 commit on top of `9b837c3`. **Environment:** root `.venv`, Python 3.13, torch on the CPU with 2 threads (the GPU was training pico-A run 3 at the same time).

## Data
- **NYU-Edge v1** (EXP-13): train 10,591 rows to fit, val 1,998 to select the model (scene-grouped), test 10,308.
- **OwnCheck v1** (EXP-13): 28 reviewed frame-1 boxes; also 558 frames that have a YOLO26n target box.
- **Size table:** `class_sizes_nyu_v2.csv`. NYU rows use the `nyu` name space and the detector / OwnCheck rows use `edge49`. Classes without a size get the median size plus a flag.
- **YOLO26n boxes on NYU test** (`detect_nyu.py`): 640 px, confidence ≥ 0.25, CPU. 2,307 detections on 654 images (`data/nyu_edge/detections/yolo26n_test_2026-11-10_000704.*`). 1,097 of the 2,740 test instances of the 49 classes are matched (same class, IoU ≥ 0.5, one-to-one).

## Methods
| Method | What it is |
|---|---|
| B0_area | Phase 1's area rule. Distance: per-class log-linear fit of area fraction → distance on NYU train (shared fit below 30 instances). Within reach: box ≥ 22 % of the frame (D-07). |
| B1_prior_h | Pinhole distance from the box height: real height × fy ÷ box height (px). |
| B2_prior_best | Like B1, but from the width when the box is cut off at the top or bottom. |
| ours | B2 × exp(MLP), with MLP 17 → 32 → 32 → 1 (1,665 parameters) on the 17 features of `features.py`. |

- **Training of ours:** L1 on log distance, Adam lr 1e-3, weight decay 1e-4, batch 256, early stopping (patience 30), seed 0.
- **Variants:**
  - **plain:** best epoch 133, val L1-log 0.2432.
  - **jitter:** each box edge moved by ±10 % per epoch; best epoch 124, val 0.2425.
  - Run folders (gitignored): `module3_edge/edge_distance/runs/2026-11-10_000949_{plain,jitter}/`. A repeat run gave identical numbers.
- **Close-range guard** (user decision 2026-11-08; `CLOSE_RANGE_GUARD_M` 0.75, `CLOSE_RANGE_LOW_M` 0.45):
  - **none:** the model everywhere.
  - **prior:** B2 alone when B2 < 0.75 m.
  - **blend:** B2 at or below 0.45 m, then a linear blend in log space to the model at 0.75 m.

## Results (`distance_eval_2026-11-10_001007.{csv,json}`; per band and per class in the CSV)
Main rows only. MAE and median error in metres; δ = share of rows with max(pred/true, true/pred) < 1.25; bucket = the spoken distance bucket is right. Every method is scored on the same rows.

| Test set (n) | Method | MAE | Median error | AbsRel | δ<1.25 | Bucket |
|---|---|---|---|---|---|---|
| NYU test, outline boxes, all classes (10,308) | B0 area | 0.656 | 0.536 | 0.289 | 0.520 | 0.559 |
| | B2 pinhole | 1.544 | 0.988 | 0.610 | 0.289 | 0.408 |
| | ours plain, no guard | **0.580** | **0.462** | **0.255** | **0.586** | **0.608** |
| | ours plain, guard "prior" | 0.683 | 0.514 | 0.293 | 0.538 | 0.563 |
| NYU test, outline boxes, 49 classes (2,740) | B0 area | 0.609 | 0.498 | 0.290 | 0.517 | 0.516 |
| | B2 pinhole | 1.347 | 0.696 | 0.567 | 0.370 | 0.474 |
| | ours plain, no guard | **0.523** | **0.416** | **0.252** | **0.607** | **0.591** |
| | ours plain, guard "prior" | 0.544 | 0.425 | 0.261 | 0.594 | 0.578 |
| NYU test, YOLO26n boxes, 49 classes (1,097) | B0 area | 0.526 | 0.423 | 0.269 | 0.546 | 0.474 |
| | B2 pinhole | 0.979 | 0.590 | 0.444 | 0.383 | 0.410 |
| | ours plain, no guard | **0.494** | **0.387** | 0.271 | 0.595 | **0.548** |
| | ours jitter, no guard | 0.504 | 0.401 | 0.279 | **0.603** | 0.544 |
| OwnCheck, reviewed boxes (28) | B0 area | 0.856 | 0.662 | 1.547 | 0.179 | 0.179 |
| | B2 pinhole | 0.681 | 0.447 | 0.754 | 0.179 | 0.321 |
| | ours plain, no guard | 0.697 | 0.699 | 1.361 | 0.250 | 0.179 |
| | ours plain, guard "prior" | **0.511** | **0.295** | **0.751** | 0.250 | **0.393** |
| | ours plain, guard "blend" | 0.517 | 0.425 | 0.814 | **0.286** | 0.286 |
| OwnCheck frames, YOLO26n boxes (558) | B2 pinhole | 0.719 | 0.436 | 0.799 | 0.165 | 0.317 |
| | ours plain, guard "prior" | **0.501** | **0.296** | 0.771 | **0.262** | **0.387** |

**Within reach (true ≤ 0.45 m)** exists only on OwnCheck (8 placements: 0.30 and 0.40 m).
- B1 / B2 / ours with a guard: precision 0.667, recall 0.500, F1 0.571. The guard keeps the prior there, so all three give the same answer.
- B0's area rule: precision 1.0, recall 0.125.
- Ours without a guard: recall 0. It never predicts below 0.96 m on OwnCheck, because NYU has no close training data.
- On NYU no row is within reach, so any "within reach" prediction there is a false positive (precision 0 in the CSV).

**OwnCheck by distance band** (MAE, m; n = 8 / 8 / 4 / 8):

| Band | B0 | B2 | ours, no guard | ours, "prior" | ours, "blend" |
|---|---|---|---|---|---|
| ≤ 0.45 | 1.014 | **0.202** | 0.957 | 0.371 | 0.390 |
| 0.45–0.75 | 1.004 | **0.530** | 0.852 | 0.563 | 0.685 |
| 0.75–1.25 | 0.977 | 1.427 | **0.703** | 0.716 | 0.704 |
| 1.25–2.00 | 0.490 | 0.939 | **0.279** | 0.496 | 0.383 |

**OwnCheck by object** (MAE, m; B2 → ours "prior"):
- bottle 0.171 → 0.185
- cup 0.358 → 0.336
- book 1.689 → 1.014
- remote 0.509 → 0.509

The overall gain on OwnCheck comes mostly from the book. It lies flat, so its box height is far below the NYU book height and the pinhole prior says 5.5 m at 1.0 m.

**Leave-one-class-out** (`loco_2026-11-10_001007.csv`): 16 classes of the 49 have ≥ 30 NYU training instances. Each was held out of train and val and tested on its own test instances (outline boxes).
- **Held-out model beats B2 on 15 of 16 classes.** Examples: chair 2.181 → 0.600, dining table 1.849 → 0.602, bed 1.269 → 0.629, book 1.098 → 0.608, bottle 0.816 → 0.561.
- **The exception is tv:** 0.454 (B2) vs 0.732 (held out).
- **Unseen vs seen:** held-out vs full-model MAE are close for most classes (e.g. bottle 0.561 vs 0.554, cup 0.471 vs 0.469). They differ more for bed (0.629 vs 0.394) and chair (0.600 vs 0.512).
- **One caveat:** the held-out class still has its typical size in the size table, so the model has not seen its rows but uses its size.

## Conclusion
- **NYU (same camera as training):** the learned correction is clearly better than both baselines.
  - All classes: MAE 0.58 m vs 1.54 m (B2) and 0.66 m (B0).
  - The 49 classes: 0.52 vs 1.35 / 0.61.
  - YOLO26n boxes: 0.49 vs 0.98 / 0.53.
  - It also generalises to classes it never saw (LOCO 15/16).
- **Own camera (OwnCheck):** ours with the "prior" guard has the lowest MAE (0.51 vs 0.68 for B2 and 0.86 for B0), and the result holds on all 558 detector frames (0.50 vs 0.72). Not uniformly better, though:
  - B2 alone is best at ≤ 0.75 m.
  - The gain is mostly the flat-lying book.
  - Bottle and remote are unchanged or slightly worse.
- **The close-range guard is necessary on our camera.** Without it, ours misses every within-reach placement and the MAE rises to 0.70.
  - On NYU the guard costs accuracy (all classes 0.58 → 0.68), because the NYU pinhole prior is often far too low.
  - "prior" and "blend" are close; "prior" is better on OwnCheck MAE (0.511 vs 0.517) and bucket accuracy.
- **Jitter brings no benefit,** even on detector boxes (0.504 vs 0.494).
- **For the assistant (draft, to confirm in M8/M9):** ours plain with the "prior" guard; arrival when the estimate is ≤ 0.45 m (D-29 draft).
- **Acceptance (WORK.md M5):** met for the configuration chosen for the assistant (plain, "prior" guard). It beats B2 on MAE on every test set:

  | Test set | ours | B2 |
  |---|---|---|
  | NYU all classes | 0.683 | 1.544 |
  | NYU, 49 classes | 0.544 | 1.347 |
  | NYU, YOLO26n boxes | 0.515 | 0.979 |
  | OwnCheck | 0.511 | 0.681 |

  It is worse than B0 only on NYU all classes (0.683 vs 0.656).

## Caveats
- **NYU:** one Kinect camera and its depth noise; scene types limited to homes and offices; nothing closer than 0.72 m.
- **OwnCheck size:** 4 objects, 7 distances, 1 room, 1 session; n = 28, so each band has 4–8 rows and every number is indicative only.
- **OwnCheck deviations** (accepted by the user, EXP-13):
  - hand-held objects at 0.30 m;
  - the remote held upright, while NYU's remote size describes it lying flat, so its prior is too close at 0.75–2 m;
  - the book lying flat;
  - objects at 0.30 m partly outside the frame.
- **Object sizes:** the user did not measure the objects, so the "exact size vs typical size" check (WORK.md M5 step 6b) was not done.
- **Not run:** Depth Anything V2, the optional upper reference (step 7), needs a download and installs.
- **Ground-truth vs detector boxes:** OwnCheck frame-1 boxes are reviewed ground truth; the other frames carry YOLO26n boxes, not pico-A boxes. pico-A's boxes come in M6.
