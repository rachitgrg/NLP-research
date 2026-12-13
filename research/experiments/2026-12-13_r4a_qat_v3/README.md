# Experiment Summary: `2026-12-13_r4a_qat_v3` (`P0` v3 Full-Conv QAT)

Evaluation of the final full-Conv QAT detector (`r4a_qat_v3_full_320`: unique `Conv` deduplication, `126` `Conv2d` + `116` activation fake-quant hooks, webcam blur/exposure augmentation, `lr0=1e-4`, `20` epochs on RTX 3050 Laptop GPU, `24,450.4 s`), exported board bundle (`2026-12-13_r4a_qat_v3_with_feat`), and 3-seed `mix+noise` `EXP-20` feature heads (`2026-12-13_{214841,214852,214905}_feathead`).

## Artifacts Evaluated
- **Detector checkpoint:** `module3_edge/edge_training/runs/r4a_qat_v3_full_320/weights/best.pt` (`20` epochs, PyTorch val `mAP50 = 0.3808`, `mAP50-95 = 0.2578`).
- **Exported detector (`256x320`, `--with-features`):** `module3_edge/edge_export/out/2026-12-13_r4a_qat_v3_with_feat/manifest.json` (`2,384,391` params, Vela `5.2.0`: `112.85 ms`, `1,121.84 KiB` SRAM, `2,332.41 KiB` Flash, `1267` NPU / `0` CPU ops).
- **Feature caches & heads (3 seeds, `mix+noise`, `feature_noise=0.10`):** `features_2026-12-13_qat_v3_fp32` + `features_2026-12-13_qat_v3_int8` -> `2026-12-13_{214841,214852,214905}_feathead` -> `2026-12-13_qat_v3_fh_s{0,1,2}` (Vela `5.2.0`: `0.061 ms`, `0.3 KiB` SRAM, `5` NPU / `0` CPU ops).

## Detector Comparison (`fp32 -> int8`, `256x320` Board Path)

| Metric | Baseline `r4a` (`fp32 -> int8`) | `P0` v2 `--neck-only-act` (`fp32 -> int8`) | `P0` v3 Full-Conv QAT (`fp32 -> int8`) | Source |
|---|---:|---:|---:|---|
| `val2017-edge49` `mAP50` | `0.3693 -> 0.3594` | `0.3676 -> 0.3544` | `0.3664 -> 0.3596` | `detectors_2026-12-13_214350.csv` |
| `val2017-edge49` `mAP50-95` | `0.2504 -> 0.2410` | `0.2487 -> 0.2367` | `0.2467 -> 0.2403` | `detectors_2026-12-13_214350.csv` |
| `val2017-edge49` `R@0.25` | `0.384 -> 0.370` | `0.396 -> 0.379` | **`0.397 -> 0.384`** | `detectors_2026-12-13_214350.csv` |
| `NYU <= 2 m` (`@0.25`) | `0.425 -> 0.408` (`881` int8) | `0.434 -> 0.410` (`903` int8) | **`0.432 -> 0.413`** (`907` int8) | `detection_distance_conf0.25_2026-12-13_214219.json` |
| `OwnCheck` frames (`@0.25`) | `0.434 -> 0.386` (`12/28`) | `0.473 -> 0.401` (`13/28`) | **`0.423 -> 0.419`** (**`15/28`**) | `detection_distance_conf0.25_2026-12-13_214219.json` |

## 3-Seed `EXP-20` Distance Evaluation (`mix+noise`)
- **End-to-end `distance_int8.py` (`tflite_fp32 -> tflite_int8`, `s0 / s1 / s2`):**
  - `nyu_test_outline_49` (`n = 2,740`): `0.4343 / 0.4285 / 0.4354 m` (`fp32`) -> **`0.4416 / 0.4337 / 0.4404 m`** (`int8`; `s0` max diff `1.3260 m`).
  - `owncheck` (`n = 28`): `0.4432 / 0.5553 / 0.4899 m` (`fp32`) -> **`0.5006 / 0.5987 / 0.5191 m`** (`int8`; `s0` max diff `0.3999 m`, shrinking the `P0` v2 `+0.113` to `+0.147 m` upward `int8` neck drift down to `+0.029` to `+0.057 m`).
- **Matched `256x320` `tflite_int8` NYU detections (`eval_feature_head.py`, `n = 907`, `s0 / s1 / s2`):** **`0.402 / 0.397 / 0.386 m`** (unguarded `0.373 / 0.366 / 0.358 m`; vs `M5` `0.518 m`, `B2` `0.859 m`).
