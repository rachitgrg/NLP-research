# Post-Manuscript Rigor Verification (`2026-12-07`)

**Status:** Complete (`rigor_verification_2026-12-07_203649.{json,md}`).  
**Script:** `module3_edge/edge_distance/rigor_checks.py` (CPU, `torch.set_num_threads(2)`, `n_boot = 2000` bootstrap resamples, seed `0`).

## Purpose
Addresses statistical, ablation, baseline, and compiler-accounting gaps identified in the gap audit (`M1`, `M3`, `M4`, `M6`, `M7`) without modifying frozen experiment outputs:
1. **Clustered 95% Bootstrap CIs (`B = 2,000`):** Image-clustered on `NYU-Edge v1` (`n = 10,308` all, `n = 2,740` 49-class, `n = 900` matched `r4a` boxes) and placement-clustered on `OwnCheck v1` (`n = 558` frames across `28` placements), plus `OwnCheck` `n = 28` and `n = 24` (`no 0.30 m`).
2. **Multi-Seed `M5` & Capacity-Matched Control:** 3 seeds (`0, 1, 2`) of standard `M5` (`17->32->32->1`, `1,665` params) and capacity-matched `M5` (`17->63->63->1`, `5,230` params vs `5,265` for `EXP-20 r4a`).
3. **`EXP-20 r4a` LOCO & Neck Class Probe:** 16-class leave-one-class-out evaluation on `features_2026-12-07_174608` and a linear classifier probe predicting 49 `EDGE_CLASSES` from the frozen `192-d` neck vectors.
4. **17-Feature Tabular Baselines (`M6`):** Closed-form `Ridge-17` (`alpha = 1.0`, val L1-log `0.2727`) and `DirectMLP` predicting $\log d$ directly without the `B2` pinhole anchor (val L1-log `0.2409`).
5. **Analytical Cortex-M55 Off-NPU Costs (`M1`):** Op and buffer accounting for `256x320` letterboxing, `1,680 x 49 = 82,320` int8 logit threshold comparisons, `120.0 KiB` exported stride-8/16 feature buffer (`122,880` bytes), and `12,288` integer adds per `10%`-frame box pool (`122,880` worst-case).
6. **Detector & ASR Audits (`M4`, `M7`):** Two-proportion tests on int8 `NYU <= 2 m` (`418/1,025 = 0.408` vs `408/1,025 = 0.398`, `p = 0.652`) and `NYU all` (`881/2,740 = 0.322` vs `840/2,740 = 0.307`, `p = 0.233`), Wilson 95% CIs + exact McNemar p-values for `EXP-08`, and `prompts.csv` coverage (`10/49` closed classes).

## Referenced Hardware & Export Facts
- `OwnCheck v1` webcam calibration (`module3_edge/edge_calib/camera_0_640x480_2026-11-07.json`): `fx = 531.1`, `fy = 530.6`, `cx = 328.3`, `cy = 241.1`.
- `r4a --with-features` Vela export (`module3_edge/edge_export/out/2026-12-07_r4a_ep200_with_feat/manifest.json`): `1,121.84 KiB` SRAM, `2,327.30 KiB` Flash, `112.76 ms` NPU compute, `1,267 NPU / 0 CPU ops`.

## Key Results Summary
- **Capacity-matched control (`M3`):** `M5_cap63` (`5,230` params) scores `0.543–0.552 m` on NYU-49 and `0.488–0.506 m` on matched `r4a` boxes (no improvement over `1,665`-param `M5` `0.541–0.544 m`), whereas `EXP-20 r4a` (`5,265` params) achieves `0.426–0.437 m` (paired diff `[-0.139, -0.085]` m) and `0.356–0.379 m` (`[-0.165, -0.084]` m).
- **Cross-camera `OwnCheck v1` (`n = 28`):** Wide CIs (`[0.283, 0.628]` across seeds; paired diff vs `M5` `[-0.150, -0.033]` for `s0`, crossing 0 for `s1/s2`) show point-estimate improvement across all 3 seeds but limited sample power at `n = 28`.
- **LOCO & Class Probe (`M3`):** `EXP-20 r4a` beats `B2` on **16/16** held-out classes (including `tv`: `0.454 -> 0.357 m`), while a linear probe predicts the 49 classes from frozen neck features at **0.708** top-1 (**0.925** top-5, vs `0.242` majority baseline).
- **Tabular baselines (`M6`):** `M5` beats `Ridge-17` across all sets (`0.544 vs 0.572 m` NYU-49; `0.511 vs 0.593 m` OwnCheck). `DirectMLP` matches `M5` on NYU (`0.544 m`) and reaches `0.442 m` on `OwnCheck n = 28` (avoiding `B2` flat-book outliers $>0.75\text{ m}$), while both rely on the `<0.75 m` pinhole guard for reach (`Reach F1 = 0.571`).
