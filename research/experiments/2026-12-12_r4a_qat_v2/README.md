# Experiment Summary: `2026-12-12_r4a_qat_v2` (`P0` v2 QAT on RTX A1000)

Evaluation of the fixed `r4a` QAT run (`r4a_qat_v2_neck_320`: unique `Conv` deduplication, `--neck-only-act` on layers `[16, 19]`, `lr0=1e-4`, `20` epochs on `RTX A1000`), exported board bundle (`2026-12-12_2023_r4a_qat_v2_with_feat`), and 3-seed `mix+noise` `EXP-20` feature heads (`2026-12-12_202743_feathead`, `202820`, `202858`).

## Artifacts Evaluated
- **Detector checkpoint:** `module3_edge/edge_training/runs/r4a_qat_v2_neck_320/weights/best.pt` (`20` epochs, `8,142.09 s`, PyTorch val `mAP50 = 0.3812`, `mAP50-95 = 0.2581`).
- **Exported detector (`256x320`, `--with-features`):** `module3_edge/edge_export/out/2026-12-12_2023_r4a_qat_v2_with_feat/manifest.json` (`2,384,391` params, Vela `5.2.0`: `112.85 ms`, `1,121.84 KiB` SRAM, `2,331.38 KiB` Flash, `1267` NPU / `0` CPU ops).
- **Feature caches & heads (3 seeds, `mix+noise`, `feature_noise=0.10`):** `features_2026-12-12_2023_fp32` + `features_2026-12-12_2023_int8` -> `2026-12-12_{202743,202820,202858}_feathead` -> `2026-12-12_2023_qat_v2_fh_s{0,1,2}` (Vela `5.2.0`: `0.061 ms`, `0.27 KiB` SRAM, `5.95 KiB` Flash, `5` NPU / `0` CPU ops).

## Detector Comparison (`fp32 -> int8`, `256x320` Board Path)

| Metric | Baseline `r4a` (`fp32 -> int8`) | `P0` v1 Prototype (`fp32 -> int8`) | `P0` v2 `--neck-only-act` (`fp32 -> int8`) | Source |
|---|---:|---:|---:|---|
| `val2017-edge49` `mAP50` | `0.3693 -> 0.3594` | `0.3316 -> 0.3126` | `0.3676 -> 0.3544` | `detectors_2026-12-13_014259.csv` |
| `val2017-edge49` `mAP50-95` | `0.2504 -> 0.2410` | `0.2218 -> 0.2063` | `0.2487 -> 0.2367` | `detectors_2026-12-13_014259.csv` |
| `val2017-edge49` `R@0.25` | `0.384 -> 0.370` | `—` | **`0.396 -> 0.379`** | `detectors_2026-12-13_014259.csv` |
| `NYU <= 2 m` (`@0.25`) | `0.425 -> 0.408` (`881` int8) | `0.380 -> 0.367` | **`0.434 -> 0.410`** (`903` int8) | `detection_distance_conf0.25_2026-12-13_013719.json` |
| `OwnCheck` frames (`@0.25`) | `0.434 -> 0.386` (`12/28`) | `0.466 -> 0.455` (`13/28`) | `0.473 -> 0.401` (`13/28`) | `detection_distance_conf0.25_2026-12-13_013719.json` |

## 3-Seed `EXP-20` Distance Evaluation (`mix+noise`)
- **Offline `tflite_fp32` features (`eval_feature_head.py`, `s0 / s1 / s2`):**
  - `nyu_test_outline_49` (`n = 2,740`): `0.428 / 0.423 / 0.444 m`
  - `owncheck` (`n = 28`): `0.413 / 0.481 / 0.434 m`
  - `owncheck_frames` (`n = 558`): `0.397 / 0.468 / 0.416 m`
- **End-to-end `distance_int8.py` (`tflite_fp32 -> tflite_int8`, `s0 / s1 / s2`):**
  - `nyu_test_outline_49` (`n = 2,740`): `0.4284 / 0.4227 / 0.4441 m` (`fp32`) -> **`0.4324 / 0.4299 / 0.4474 m`** (`int8`, beats baseline `mix+noise` `0.4378 / 0.4412 / 0.4460 m`).
  - `owncheck` (`n = 28`): `0.4132 / 0.4810 / 0.4342 m` (`fp32`) -> **`0.5536 / 0.6275 / 0.5476 m`** (`int8`; unguarded `cup` P11–P14, `book` P15–P21, `bottle` P07 shift upward by `+0.17` to `+0.56 m` under `int8` neck quantization because `--neck-only-act` leaves the 114 upstream `Conv` activations un-fake-quantized during QAT).
