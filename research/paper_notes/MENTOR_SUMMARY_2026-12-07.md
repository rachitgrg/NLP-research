# Mentor summary — 2026-12-07 (TinyReach / Phase 2)

Every number below comes directly from files in `research/experiments/` and `module3_edge/edge_export/out/`, verified with `check_numbers.py`.

## 1. Your feedback -> our answer
- **"Too heavy / needs a GPU, can't run on a microcontroller"**: We co-designed and quantized a 49-class indoor YOLO26 pipeline for the **Grove Vision AI V2 (Ethos-U55 NPU, 64 MACs)** using a `Concat->1x1 Conv` onnx2tf rewrite and post-decode removal so 100 % of NPU layers execute with **0 CPU fallback ops**:
  - `pico_r3` (`635,341` params): **53.5 ms (18.7 FPS)**, **641.4 KiB** SRAM, **707.9 KiB** Flash, **885 NPU / 0 CPU ops** (`research/experiments/2026-11-12_chip_fit/chip_fit_2026-11-12_171618.csv`).
  - `r4a_320` (`2,384,391` params, fine-tuned 200-ep pretrained YOLO26n): **112.9 ms (8.9 FPS)** plain and **112.8 ms** (`112.76` ms) with stride-8/16 neck feature outputs (`feat_p3`, `feat_p4`), **1,121.8 KiB** SRAM, **2,327.4 KiB** Flash, **1,267 NPU / 0 CPU ops** (`research/experiments/2026-11-14_run4_pretrained/chip_fit_2026-12-07_191856.csv`, `module3_edge/edge_export/out/2026-12-07_r4a_ep200_with_feat/manifest.json`). Both satisfy D-31 (`<= 200 ms`, `<= 2,432 KiB` SRAM).
- **"Only combines pre-built models; build something of our own"**: We built a two-stage physics-grounded monocular object distance estimator (`EXP-14`, `EXP-20`): class-size pinhole prior + learned log-residual MLP (`1,665` params) + feature-aware head pooling stride-8/16 detector neck features (`3,729` params for `pico_r3`, `5,265` params for `r4a`) + `"prior"` close-range guard (`< 0.75 m`) to resolve depth truncation in NYU Depth V2 (`>= 0.72 m`).
  - Geometry-only (`M5`, `1,665` params) cuts NYU-Edge v1 test-49 MAE (`n = 2,740`) from **1.347 m** (`B2` pinhole) and **0.609 m** (`B0` area fit) to **0.544 m** (**0.523 m** unguarded), and OwnCheck (`n = 28`) from **0.681 m** to **0.511 m** (`distance_eval_2026-11-10_001007.json`).
  - Feature-aware head on **`pico_r3`** (`0.462–0.463 m` on NYU-49; **`0.376–0.403 m`** on real matched `pico_r3` detections, `n = 589`; `0.493–0.556 m` OwnCheck) compiles to **0.047 ms** / **0.2 KiB** SRAM / **5 NPU ops** (`fp32 0.463 -> int8 0.464 m`, `distance_int8_2026-12-07_011921.json`).
  - Feature-aware head on **`r4a` (200-ep)** (**192-d**, `5,265` params) drops NYU-49 MAE to **`0.426–0.437 m`** (`0.402–0.412 m` unguarded; `AbsRel 0.195–0.200`, `δ < 1.25 = 0.683–0.703`) and **`0.356–0.379 m`** on real matched `r4a` detections (`n = 900`, vs `0.492 m` M5), **beating M5 in all 3 seeds on `OwnCheck v1` (`0.422 / 0.456 / 0.477 m` placements; `0.412 / 0.445 / 0.469 m` frames)**, and compiling to **0.061 ms** / **0.3 KiB** SRAM / **5 NPU ops** (`fp32 0.437 -> int8 0.440 m` NYU; `0.422 -> 0.426 m` OwnCheck, `distance_int8_2026-12-07_192224.json`).

## 2. Three key results
1. **Distance (`EXP-14` & `EXP-20`):** `1.347 m` (`B2`) -> `0.544 m` (`M5`) -> **`0.426–0.437 m`** (`r4a` feature head on NYU-49 `n = 2,740`), **`0.356–0.379 m`** on real `r4a` detections (`n = 900`), **`0.422–0.477 m`** across all 3 seeds on `OwnCheck v1` (`0.422 -> 0.426 m` int8).
2. **Chip fit & quantization (`EXP-16` & `EXP-19`):** `r4a` int8 achieves **0.2410 mAP50-95** and **0.408** NYU ≤ 2 m detection rate (beating stock `yolo26n` int8's **0.2395** and **0.398**) in **112.9 ms** (**112.8 ms** with neck features) at `0 CPU ops` (`table_14_chip_fit_exp16.md`).
3. **End-to-end offline edge runtime (`EXP-17`):** **`12 / 12` arrived** and **`12 / 12` guidance OK** across English and Hindi (`median 7.2 s` first sighting, `32.3 s` arrival, `0.25 m` approx. arrival distance, `max_event_bytes <= 65 B`), with `target_conf = 0.15` (`sessions_analysis_2026-12-07_190500.json`, `table_15_sessions_exp17.md`). Blindfolded human pilot (`EXP-18`) deferred to Future Work (ethics/IRB needed).

## 3. Chip-fit table (`research/results/tables/table_14_chip_fit_exp16.md`)
| Model | Params | NPU / CPU ops | SRAM KiB | Flash KiB | Vela ms | mAP50-95 fp32 | mAP50-95 int8 | NYU ≤ 2 m fp32 | NYU ≤ 2 m int8 |
|---|---|---|---|---|---|---|---|---|---|
| pico_r3 | 635,341 | 885 / 0 | 641 | 708 | 53.5 | 0.162 | 0.147 | 0.279 | 0.259 |
| yolo26n | 2,408,932 | 1267 / 0 | 1122 | 2345 | 113.8 | 0.252 | 0.239 | 0.424 | 0.398 |
| r4a | 2,384,391 | 1267 / 0 | 1122 | 2327 | 112.9 | 0.250 | 0.241 | 0.425 | 0.408 |

Distance heads on Ethos-U55 (`0 CPU ops`): `M5` (`1,665` params, `0.024 ms`, `0.1 KiB` SRAM); `pico_r3` feature head (`3,729` params, `0.047 ms`, `0.2 KiB` SRAM, `4.6 KiB` Flash); `r4a` feature head (`5,265` params, `0.061 ms`, `0.3 KiB` SRAM, `5.9 KiB` Flash).

## 4. Not done / honest limits (`research/paper_notes/claims_and_limitations.md`)
- **No physical board measurement:** All NPU timings are Vela 5.2.0 compiler estimates (`ethos-u55-64`, `Shared_Sram`); MCU capture, int8 letterbox, stride-8/16 mean pooling, and top-N raw decode remain untimed on HX6538 silicon.
- **Distance domain & close range:** Trained/tested on Kinect scenes (`NYU-Edge v1`, minimum depth **0.72 m**); OwnCheck v1 spans 4 objects in 1 room (`n = 28` placements; `0.30 m` hand-held/partly visible). Cross-camera gains beyond OwnCheck need multi-camera data.
- **EXP-17 conditions:** Executed by a single tester under dim lighting and blurry laptop webcam at `target_conf = 0.15`; arrival distances (`0.10–0.50 m`) were hand-approximated (no physical tape), targets were not detected at ~2.0 m until moving closer, and person overlap reduced target detection confidence.
- **Speech front end & Future Work:** Whisper `large-v3` (`+hint`: `0.55 s` GPU, `7.48 s` CPU) stays on laptop GPU; `EXP-18` blindfolded pilot requires IRB clearance; `Run 4b` distillation (`stopped after ep 1`, ~27 h full) remains optional future work.

## 5. Hardware request (next step after Phase 2)
One **Seeed Studio Grove Vision AI V2 (Himax WiseEye2 HX6538)** board + OV5647/OV2640 camera + BLE/audio carrier to replace Vela compiler estimates (`table_14_chip_fit_exp16.md`) with on-silicon end-to-end latency and power measurements.
