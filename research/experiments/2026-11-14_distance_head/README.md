# EXP-20 · Feature-aware distance head (`pico_r3` and `r4a` features; fp32, detected boxes, int8 & Vela)

**Status (2026-12-07):** **Complete for both `pico_r3` (96-d neck features, 3,729 params) and `r4a` (192-d neck features, 5,265 params).** Both trained across 3 seeds, evaluated on ground-truth NYU boxes, real matched detector boxes (`nyu_test_pico` n=589, `nyu_test_r4a` n=900), and OwnCheck, AND quantized to int8 + compiled for Ethos-U55 NPU via Vela 5.2.0 (`0.047 ms` pico head, `0.061 ms` r4a head, `0 CPU ops`). Claims C30, C32, C33; limitation 16.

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
- `pico_r3` & `r4a` int8 board exports completed 2026-12-07 (`2026-12-07_exp20_fh`, `2026-12-07_r4a_fh`, `2026-12-07_r4a_with_feat`).

## 2026-12-07 Expansion: Real detector boxes, 200-epoch `r4a` 192-d head, and int8 + Vela

### A. Real matched detector boxes (`pico_r3_test_2026-12-07_013036.csv` n=589; `r4a_test_2026-12-07_190857.csv` n=900)
On NYU-Edge v1 test (49 classes, `conf >= 0.25`, `IoU >= 0.5`), evaluating on the detector's own predicted boxes instead of ground-truth masks confirms the gains hold end-to-end (close-range guard `"prior"`):
- **`pico_r3` detected boxes (`n = 589`, files `013121 / 013133 / 013146`):** B2 pinhole `0.700 m` MAE, M5 plain geometry `0.481 m` (`0.445` unguarded) -> `pico_r3` feature head **`0.403 / 0.376 / 0.401 m`** (`0.361 / 0.334 / 0.360 m` unguarded; seed 0 `AbsRel 0.217`, `δ < 1.25 = 0.679`).
- **`r4a` (finished 200-ep) detected boxes (`n = 900`, files `190942 / 190954 / 191006`):** B2 pinhole `0.930 m`, M5 plain geometry `0.492 m` (`0.466` unguarded) -> `r4a` feature head **`0.379 / 0.364 / 0.356 m`** (`0.350 / 0.335 / 0.326 m` unguarded; `AbsRel 0.174–0.188`, `δ < 1.25 = 0.703–0.741`, bucket `0.623–0.657`).

### B. `r4a` neck feature head (`features_2026-12-07_174608`, layers `[16, 19]`, channels `[64, 128]` = 192-d, `5,265` params)
Feature cache built from finished 200-epoch `r4a_yolo26n_ft49_320/weights/best.pt` (ep 197, 22,897 NYU rows, 28 OwnCheck placements, 558 OwnCheck frames). Three seeds trained cleanly:

| Seed | Run (`edge_distance/runs/`) | Best epoch | Val L1 (log) | Eval JSON (`2026-11-14_distance_head/`) |
|---|---|---|---|---|
| 0 | `2026-12-07_174728_feathead` | 25 | 0.2033 | `distance_head_eval_2026-12-07_190942.json` |
| 1 | `2026-12-07_190924_feathead` | 16 | 0.2051 | `distance_head_eval_2026-12-07_190954.json` |
| 2 | `2026-12-07_190930_feathead` | 21 | 0.2026 | `distance_head_eval_2026-12-07_191006.json` |

**MAE (m, with `"prior"` guard unless noted):**
| Set | n | B2 pinhole | M5 geometry | `pico_r3` head (3 seeds) | `r4a` head s0 | s1 | s2 |
|---|---|---|---|---|---|---|---|
| NYU test-49, outline boxes | 2,740 | 1.347 | 0.544 | 0.462–0.463 | **0.437** | **0.426** | **0.436** |
| NYU test-49, no guard | 2,740 | – | 0.523 | 0.439 | **0.412** | **0.402** | **0.412** |
| NYU matched detector boxes (`pico_r3` / `r4a`) | 589 / 900 | 0.700 / 0.930 | 0.481 / 0.492 | 0.376–0.403 | **0.379** | **0.364** | **0.356** |
| OwnCheck v1 placements | 28 | 0.681 | 0.511 | 0.493–0.556 | **0.422** | **0.456** | **0.477** |
| OwnCheck frames (YOLO/det boxes) | 558 | 0.719 | 0.501 | 0.493–0.552 | **0.412** | **0.445** | **0.469** |

On NYU test-49 across the 3 seeds, `r4a` reaches `AbsRel = 0.195–0.200`, `δ < 1.25 = 0.683–0.703` (unguarded `0.183–0.188`, `0.703–0.719`), surpassing both M5 (`0.261`, `0.594`) and `pico_r3` (`0.216`, `0.661`). Crucially, with the finished 200-epoch `r4a` backbone, **all 3 of 3 seeds outperform M5 on the independent `OwnCheck v1` webcam** (`0.422–0.477 m` placements vs M5 `0.511 m`; `0.412–0.469 m` frames vs M5 `0.501 m`), though small sample size (`n = 28`, 4 objects) caveats still hold.

### C. Int8 quantization & Vela NPU compilation (Grove Vision AI V2, `ethos-u55-64`)
- **`pico_r3` feature head (`2026-12-07_exp20_fh`, seed 0, `3,729` params):** `distance_int8_2026-12-07_011921.json`, `chip_fit_2026-12-07_011922.md`. Vela: **0.047 ms** (`0.04745` ms), **0.2 KiB** SRAM (`0.172` KiB), **4.6 KiB** Flash (`4.609` KiB), **5 NPU ops / 0 CPU ops** (`vela 6,704 B`). Quantization parity: `nyu_test_outline_49` `fp32 0.463 -> int8 0.464 m` (`max |Δ| 0.285 m`); `owncheck` `0.556 -> 0.554 m` (`max |Δ| 0.099 m`).
- **`r4a` feature head (`2026-12-07_r4a_ep200_fh`, seed 0, `5,265` params):** `distance_int8_2026-12-07_192224.json`, `chip_fit_2026-12-07_192224.md`. Vela: **0.061 ms** (`0.06057` ms), **0.3 KiB** SRAM (`0.266` KiB), **5.9 KiB** Flash (`5.891` KiB), **5 NPU ops / 0 CPU ops** (`vela 8,016 B`). Quantization parity: `nyu_test_outline_49` `fp32 0.437 -> int8 0.440 m` (`max |Δ| 0.336 m`); `owncheck` `0.422 -> 0.426 m` (`max |Δ| 0.101 m`). Together with `r4a --with-features` (`112.76 ms`, `1,121.8 KiB` SRAM, `0 CPU ops`), the complete detection + feature-aware distance NPU stack compiles 100 % to the Ethos-U55 in **112.8 ms** total NPU compute.
