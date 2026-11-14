# EXP-20 · Feature-aware distance head (feature cache built, not trained)

**Status (2026-11-14):** code ready; feature cache built with pico-A r3; **head not trained or evaluated**. No result here yet.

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

## Metrics, conclusion, caveats
To be filled from the eval files (M5 vs head on NYU test-49 and OwnCheck). Same NYU caveats as EXP-14 (Kinect camera, nothing under 0.72 m).
