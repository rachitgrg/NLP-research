# EXP-20 · Feature-aware distance head (pico-A r3 features; trained and evaluated 2026-11-14)

**Status (2026-11-14):** trained (CPU, 3 seeds) and evaluated in fp32 on the PC, on the user's request while run 4a trained on the GPU. The int8 board path (export + Vela) is not run yet. Claim C30, limitation 16.

## Purpose
The M5 model (EXP-14) sees only box geometry. The head adds the detector's own image evidence inside the box and should be the paper's main model (WORK.md M7c).

## Design
- Inputs: stride-8 and stride-16 neck maps of the frozen detector, mean-pooled over the cells whose centres lie inside the box (pico-A r3: 32 + 64 values), projected to 16 values, joined with the 17 box features of M5 → MLP → log-correction of the pinhole prior. Same loss, splits, guard and metrics as M5. Detection is unchanged.
- On the board: the detector exports the two maps as extra int8 outputs, the MCU pools them, the head is a second small NPU model (`edge_export/export_models.py --with-features --feature-head … --features …`).
- Scripts: `module3_edge/edge_distance/detector_features.py`, `build_feature_cache.py`, `feature_head.py`, `train_feature_head.py`, `eval_feature_head.py` (writes here, never overwrites).

## Feature cache (2026-11-14)
- `module3_edge/edge_distance/runs/features_2026-11-14_203532/` (`features.npz` 8.4 MB + `meta.json`; gitignored).
- Detector: pico-A r3 `edge_training/runs/pico_a_r3_49c_320_2026-11-09/weights/best.pt`, sha256 `b0d200b1…6e68ba`; layers 16, 19; input 256 × 320; size table v2; git `a94aa0d`.
- Rows: NYU-Edge v1 22,897 (1,449 images), OwnCheck v1 28, OwnCheck frames 558.
- If D-30 picks the run-4 detector, build a new cache with that detector; this one stays as the pico-A r3 variant.

## Commands (training needs the user's OK; CPU)
```
cd module3_edge
..\.venv\Scripts\python edge_distance\train_feature_head.py --features edge_distance\runs\features_2026-11-14_203532
..\.venv\Scripts\python edge_distance\eval_feature_head.py --features edge_distance\runs\features_2026-11-14_203532 --run edge_distance\runs\<stamp>_feathead
```

## Runs (2026-11-14, `.venv`, CPU, 2 threads, GPU hidden)
| Seed | Head run (`module3_edge/edge_distance/runs/`, gitignored) | Best epoch | Val L1 (log) | Eval file (this folder) |
|---|---|---|---|---|
| 0 | `2026-11-14_210631_feathead` | 25 | 0.2137 | `distance_head_eval_2026-11-14_210640.{csv,json}` |
| 1 | `2026-11-14_210709_feathead` | 19 | 0.2172 | `distance_head_eval_2026-11-14_210726.{csv,json}` |
| 2 | `2026-11-14_210717_feathead` | 34 | 0.2146 | `distance_head_eval_2026-11-14_210730.{csv,json}` |

3,729 parameters (M5 model: 1,665). Compared with M5 run `2026-11-10_000949_plain` (seed 0). Same rows and metrics as EXP-14 (WORK.md Appendix A). Logs: `module3_edge/edge_distance/train_feathead_2026-11-14.log`, `eval_feathead_2026-11-14.log` (seed 0).

## Metrics (MAE in m, with the close-range guard unless noted)
| Set | n | Pinhole prior | M5 (geometry) | Head seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|---|---|
| NYU test-49, outline boxes | 2,740 | 1.347 | 0.544 | 0.463 | 0.462 | 0.462 |
| NYU, without guard | 2,740 | | 0.523 | 0.439 | 0.439 | 0.439 |
| OwnCheck v1 placements | 28 | 0.681 | 0.511 | 0.556 | 0.493 | 0.507 |
| OwnCheck frames (same 28 placements) | 558 | 0.719 | 0.501 | 0.552 | 0.493 | 0.513 |

NYU per band, seed 0 (M5 → head): 0.75–1.25 m 0.704 → 0.540 (n = 221); 1.25–2 m 0.477 → 0.383 (n = 800); 2–5 m 0.554 → 0.489 (n = 1,715); 0.45–0.75 m n = 4 only. NYU bucket accuracy 0.578 → 0.641. OwnCheck reach F1 0.571 for both (seed 0).

## Conclusion
- On NYU the image features help clearly and stably: MAE −15 % (0.544 → 0.462–0.463 m) in all 3 seeds, lower in every band with enough data.
- On our own webcam there is no consistent difference: the head is better with seeds 1–2 and worse with seed 0, all within ±0.05 m of M5 on 28 placements.
- So the evidence supports "the features help on the training camera", not yet "they help on a new camera". Deployment choice between M5 and the head stays open until more own-camera data or the run-4 features.

## Caveats
- Same NYU caveats as EXP-14: one Kinect camera, scene-grouped split, nothing under 0.72 m.
- The M5 baseline is a single seed; its own seed variation was not measured.
- OwnCheck: n = 28, one room, 4 objects; the 558 frames are not independent.
- Features come from pico-A r3. If D-30 picks the run-4 detector, build a new cache and retrain (this stays as the pico-A r3 variant).
- fp32 only; int8 export of the detector with feature outputs + head and Vela still to run (`edge_export/export_models.py --with-features`, `.venv-chip`).
