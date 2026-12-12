# Experiment Summary: `2026-12-12_r4a_qat` (`P0` QAT Prototype on RTX 3050)

Evaluation of the overnight `r4a` QAT prototype run (`r4a_qat_320_2026-12-12`), exported board bundle (`2026-12-12_r4a_qat_with_feat`), `tflite_int8`-trained `EXP-20` feature head (`2026-12-12_061308_feathead`, seed 0), and exported head (`2026-12-12_r4a_qat_fh`).

## Artifacts Evaluated
- Detector checkpoint: `module3_edge/edge_training/runs/r4a_qat_320_2026-12-12/weights/best.pt` (20 epochs, `17,902.1 s`, PyTorch val peaked at epoch 15: `mAP50 = 0.34676`, `mAP50-95 = 0.23308`).
- Exported detector (`256x320`, `--with-features`): `module3_edge/edge_export/out/2026-12-12_r4a_qat_with_feat/manifest.json` (`2,384,391` params, Vela `5.2.0`: `113.03 ms`, `1,121.84 KiB` SRAM, `2,345.30 KiB` Flash, `1267` NPU / `0` CPU ops).
- Feature cache & head: `features_2026-12-12_r4a_qat_int8` + `2026-12-12_061308_feathead` (`5,265` params, seed 0) -> `2026-12-12_r4a_qat_fh` (Vela `5.2.0`: `0.062 ms`, `0.27 KiB` SRAM, `5` NPU / `0` CPU ops).

## Detector Comparison vs. Baseline `r4a`

| Metric | Baseline `r4a` (`fp32 -> int8`) | QAT Prototype (`fp32 -> int8`) | Delta (`int8`) | Source |
|---|---:|---:|---:|---|
| `val2017-edge49` `mAP50` | — | `0.3316 -> 0.3126` | — | `detectors_2026-12-12_152738.csv` |
| `val2017-edge49` `mAP50-95` | `0.2504 -> 0.2410` (`-0.0094`) | `0.2218 -> 0.2063` (`-0.0155`) | `-0.0347` | `detectors_2026-12-12_152738.csv` |
| `NYU <= 2 m` detection rate (`@0.25`) | `0.425 -> 0.408` | `0.380 -> 0.367` | `-0.041` | `detection_distance_conf0.25_2026-12-12_152436.csv` |
| `OwnCheck` frames found (`@0.25`) | `0.434 -> 0.386` (`-4.8 pp`) | `0.466 -> 0.455` (`-1.1 pp`) | **`+6.9 pp`** | `detection_owncheck_conf0.25_2026-12-12_152436.csv` |
| `OwnCheck` placements (`/28`) | `-> 12/28` (`0/7 book, 0/7 remote`) | `14/28 -> 13/28` (`1/7 book, 0/7 remote` int8) | `+1` placement | `detection_owncheck_conf0.25_2026-12-12_152436.csv` |

## End-to-End `EXP-20` Quantized Distance (`distance_int8_2026-12-12_152640.json`, `prior` guard)

- `nyu_test_outline_49` (`n = 2,740`):
  - `tflite_fp32` detector -> `tflite_fp32` head: **`0.4636 m`** MAE
  - `tflite_int8` detector -> `tflite_int8` head: **`0.4760 m`** MAE (`+0.0123 m` vs `tflite_fp32`; baseline `EXP-20` e2e `int8` was `0.4457 m`, `mix+noise` `0.4384 m`)
  - Offline PyTorch (`2026-12-12_061308_feathead`, `eval_feature_head`): `0.4751 m` MAE (`median 0.357 m`, `AbsRel 0.218`, `delta_1.25 0.661`, `bucket 0.632`).
- `owncheck` (`n = 28`):
  - `tflite_fp32` detector -> `tflite_fp32` head: **`0.4315 m`** MAE
  - `tflite_int8` detector -> `tflite_int8` head: **`0.4655 m`** MAE (`+0.0340 m` vs `tflite_fp32`; improves over baseline `r4a` e2e `int8` `0.4892 m` and `mix+noise` `0.4726 m`)
  - Offline `owncheck_frames` (`n = 558`): `0.4437 m` MAE (`reach_f1 0.583`).

## Diagnostic Finding (Why `OwnCheck` Improved While COCO/NYU Dropped)
1. **Shared `nn.SiLU` hook bug in `train_qat.py` (`attach_qat`):** Across the `126` `Conv2d` layers in `r4a`, `m.modules()` contains only **`3` unique `nn.SiLU` instances** (Ultralytics `Conv` shares `default_act`). Attaching a stateful `ActivationFakeQuantHook` to `nn.SiLU` shared one EMA `(r_min, r_max)` tracker across dozens of layers with incompatible dynamic ranges, degrading clean COCO features (`mAP50-95` `0.2504 -> 0.2218 fp32`, `0.2410 -> 0.2063 int8`) and `NYU <= 2m` recall (`0.425 -> 0.380`).
2. **Camera augmentation worked on `OwnCheck`:** Lightweight GPU blur/gamma-gain jitter (`apply_camera_augment`) pushed `OwnCheck` `fp32` from `0.434 -> 0.466` and shrank the `int8` drop from `-4.8 pp` to `-1.1 pp` (`0.455`, within `2.0 pp` of stock `yolo26n` `0.475`).
3. **Next QAT fix on RTX A1000 (`P0` v2):** Replace shared `nn.SiLU` hooking with `--neck-only-act` (or per-`nn.Conv2d` / per-module-call output hooks, never shared `default_act`), lower `lr0` (`1e-4`), and train multi-seed / `mix+noise` on the `EXP-20` feature head so clean COCO `mAP50-95` stays `>= 0.241` while keeping `OwnCheck int8 >= 0.455`.
