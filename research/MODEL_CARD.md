# TinyReach Model Card

## 1. Visual Object Detectors (`256x320` Fixed Letterbox, 49 `EDGE_CLASSES`)

| Model | Training Init / Data | Params | Vela 5.2.0 (`ethos-u55-64`, `My_Mem_Mode_Parent`) | COCO `val2017-49` mAP50-95 (`fp32 -> int8`) | NYU `<= 2 m` @0.25 (`fp32 -> int8`) |
|---|---|---|---|---|---|
| `pico_r3` | Scratch (`coco2017train_edge49`, 250 ep) | `635,341` | `53.5 ms`, `641.4 KiB` SRAM, `707.9 KiB` Flash (`885 / 0` NPU/CPU ops) | `0.1621 -> 0.1469` | `0.279 -> 0.259` |
| `r4a` (`EXP-19`) | COCO pretrained `YOLO26n` (`49/49` cls remap, 200 ep, ep 197) | `2,384,391` | `112.9 ms` (`112.8 ms` w/ neck feat.), `1,121.8 KiB` SRAM, `2,327.4 KiB` Flash (`1,267 / 0` ops) | `0.2504 -> 0.2410` (PyTorch `0.2579`) | `0.425 -> 0.408` (parity w/ stock `yolo26n` `0.398`, `p = 0.652`) |
| `YOLOE-26s` (Laptop Fallback) | Open-vocab text prompt (`mobileclip2_b.ts`) | Laptop host | Not MCU-exportable (`OpenVocabDetector`) | N/A | N/A (open-vocab only) |

- **Graph Export Boundaries (`module3_edge/edge_export/grove.py`):** Cuts pre-decode (`end2end=False`, `6` output tensors across strides `8/16/32`) and applies `19` algebraically exact `Concat -> 1x1 Conv` rewrites (`split_concat_conv`). Thresholding (`82,320` int8 logit checks), decoding, and class-wise NMS reside on host / Cortex-M55 (`0 CPU fallback ops` holds only for neural subgraphs; physical HX6538 silicon unmeasured).

## 2. Monocular Distance Estimators (`prior` Close-Range Guard `< 0.75 m`)

| Head | Architecture / Inputs | Params | Vela `ethos-u55-64` | NYU-49 (`n=2,740`) MAE (m) | Matched Detections MAE (m) | `OwnCheck` (`n=28`) MAE (m) |
|---|---|---|---|---|---|---|
| `M5` geom. (`EXP-14`) | `17 -> 32 -> 32 -> 1` log-residual on `B2` pinhole | `1,665` | `0.024 ms`, `0.1 KiB` SRAM, `2.4 KiB` Flash (`3/0` ops) | `0.541–0.544` (`int8: 0.546`) | `0.486–0.492` (`r4a`, `n=900`) | `0.486–0.511` (`int8: 0.514`) |
| `EXP-20 pico_r3` | `96->16` neck + `17 -> 32 -> 1` | `3,729` | `0.047 ms`, `0.2 KiB` SRAM, `4.6 KiB` Flash (`5/0` ops) | `0.462–0.463` (`int8: 0.464`) | `0.376–0.403` (`pico_r3`, `n=589`) | `0.493–0.556` (`int8: 0.554`) |
| `EXP-20 r4a` | `192->16` neck (`feat_p3`+`feat_p4`) + `17 -> 32 -> 1` | `5,265` | `0.061 ms`, `0.3 KiB` SRAM, `5.9 KiB` Flash (`5/0` ops) | `0.426–0.437` (`int8: 0.440`) | `0.356–0.379` (`r4a`, `n=900`) | `0.422–0.477` (`int8: 0.426`) |

- **Critical Runtime Distinction (`edge_runtime/distance_estimator.py`):** In live laptop sessions (`EXP-17`), `FeatureDistance` executes PyTorch `fp32` (`DetectorFeatures`) as a second forward pass per detected box rather than consuming pooled int8 tensors from `--export-dir`. On physical MCU hardware, the Cortex-M55 retains a `120.0 KiB` stride-8/16 buffer and mean-pools int8 neck boxes (`12,288` adds for a `10%` box) before running the `5`-op feature head.
- **Reachability Attribution:** All near-field `< 0.75 m` predictions revert deterministically to `B2` pinhole (`Reach F1 = 0.571` placed / `0.583` frames). Furthermore, frozen `192-d` `r4a` neck features linearly separate `49` categories at `70.8%` top-1 (`92.5%` top-5).

## 3. Host Speech Front End (`module1_audio/`)
- **ASR:** `faster-whisper` `large-v3` (`task="translate"`, `CTranslate2`, `int8_float16`, `0.55 s` median GPU / `7.48 s` CPU).
- **Parser & Normalization:** `spaCy` (`en_core_web_sm`) + regex intent + explicit alias map (including `cellphone -> cell phone`) + `REPLY_ALIASES = {"ur": "hi"}`.

## 4. Intended Use & Licensing
- **Intended Use:** Offline academic research prototype for object retrieval & metric distance benchmarking. Not a clinical or safety-certified navigation aid.
- **Licenses:** Repository code (`GPL-3.0-or-later`, [`CITATION.cff`](../CITATION.cff)); Ultralytics detectors (**AGPL-3.0**); `faster-whisper` / `spaCy` (`MIT`).
