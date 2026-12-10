# EXP-16: chip fit on the Grove Vision AI V2 (M7, D-31)

**Status: done (2026-11-12).** Target board: Grove Vision AI V2 only (D-31; D-27 superseded). Budget: SRAM arena ≈ 2,432 KiB, weights in 16 MiB flash, ≤ 200 ms per frame (user, 2026-11-12). Claims C28–C29, limitation 15.

## Result (`chip_fit_2026-11-12_171618.md` / `.csv`)
int8, input 256 × 320 (the board's letterboxed QVGA frame), Vela 5.2.0 `ethos-u55-64` with Himax's config. **Latency is Vela's estimate for the NPU only.**

| Model | Params | Vela file | NPU / CPU ops | SRAM | Flash | Vela ms (FPS) | Fits D-31 |
|---|---|---|---|---|---|---|---|
| pico-A r3 | 635,341 | 946,944 B | 885 / 0 | 641 KiB | 708 KiB | **53.5 (18.7)** | yes |
| YOLO26n (stock, 80 cl.) | 2,408,932 | 2,769,440 B | 1,267 / 0 | 1,122 KiB | 2,345 KiB | **113.8 (8.8)** | yes |
| Distance MLP | 1,665 | – | 3 / 0 | 0.1 KiB | – | 0.024 | yes |

Accuracy on the PC with the board's exact path (fixed letterbox, int8 TFLite in `ai_edge_litert`, CPU decoding + NMS):

| Model | val2017-49 mAP50-95: ONNX fp32 / TFLite fp32 / **int8** | mAP50 fp32 → int8 | NYU ≤ 2 m @0.25 fp32 → int8 | OwnCheck frames @0.25 fp32 → int8 |
|---|---|---|---|---|
| pico-A r3 | 0.1621 / 0.1621 / **0.1469** | 0.252 → 0.232 | 0.279 → 0.259 | 0.330 → 0.227 |
| YOLO26n | 0.2523 / 0.2523 / **0.2395** | 0.365 → 0.353 | 0.424 → 0.398 | 0.529 → 0.475 |

| Distance MLP (guard "prior") | n | PyTorch fp32 | TFLite fp32 | **int8** | max \|Δ\| int8 | pinhole B2 |
|---|---|---|---|---|---|---|
| NYU-Edge v1 test, 49 classes | 2,740 | 0.544 m | 0.544 | **0.546** | 0.345 m | 1.347 |
| OwnCheck v1 | 28 | 0.511 m | 0.511 | **0.514** | 0.151 m | 0.681 |

**Findings**
- **Every model runs 100 % on the NPU** and fits D-31 with room to spare. SRAM is not the limit (≤ 1.1 MB of ≈ 2.4 MB); NPU time is.
- **int8 costs little:**
  - pico-A −0.015 mAP50-95 (−9 %), YOLO26n −0.013 (−5 %).
  - Close-range NYU detection −2.0 / −2.6 points.
  - The distance model is unchanged in practice (+2 mm MAE).
- **OwnCheck drops more for pico-A** (frames found 0.33 → 0.23; the same 10 placements found). Its scores sit near the 0.25 cut-off, so small int8 shifts move frames across it.
- **YOLO26n fits the board at about 2.1× pico-A's NPU time** and keeps its M6 lead (int8 NYU ≤ 2 m 0.398 vs 0.259). This supports run 4 starting from pretrained YOLO26n (decision pending with the user).
- **The board path scores slightly below M6's PyTorch numbers** even in fp32: pico 0.162 vs 0.166, YOLO26n 0.252 vs 0.265.
  - Cause: a fixed 256 × 320 letterbox for every image, and the one-to-many head + NMS instead of the one-to-one head.
  - WORK.md's ±0.01 mAP50 gate holds for pico-A (0.252 vs 0.257) but not for YOLO26n (0.365 vs 0.381). The conversion itself is exact (TFLite fp32 = ONNX fp32); the gap is the different preprocessing and head, not measured separately.

## Pipeline (`module3_edge/edge_export/`, `.venv-chip`)
1. **Export** (`export_models.py`, `grove.py`):
   - Ultralytics `.pt` → ONNX opset 18, with the one-to-many head kept (`end2end=False` before `fuse()`).
   - **The head is cut before decoding:** six outputs, box distances (4 ch, ltrb in grid units; YOLO26 has no DFL) and class logits for strides 8 / 16 / 32.
   - Decoding (anchors at cell centres, × stride, sigmoid) and class-wise NMS (score ≥ 0.001, IoU 0.7, ≤ 300) run on the CPU: `grove.decode_levels` / `decode`, tested against Ultralytics' rule.
2. **Concat → Conv rewrite** (`grove.split_concat_conv`): every channel Concat whose only consumer is a 1×1 Conv becomes a sum of convs (exact; tested).
3. **int8** with `onnx2tf.convert` (per-channel, full integer).
   - Calibration: 200 NYU-Edge v1 *training-split* images (seed 0; ids in the manifest), letterboxed like the board.
   - A local 5-image test array is always passed, so onnx2tf never downloads its own sample file (network + pickle).
4. **Vela 5.2.0** with `--accelerator-config ethos-u55-64 --config himax_vela.ini --system-config My_Sys_Cfg --memory-mode My_Mem_Mode_Parent`.
   - The config is copied unchanged from Himax's WiseEye2 guide (`module3_edge/edge_export/himax_vela.ini`, SHA-256 prefix `2b5eb919`).
   - Its memory mode keeps weights in off-chip flash and the arena in SRAM.
5. **Distance MLP:** the 17 features and their standardisation stay in float on the CPU; only the network is quantised. The first build quantised raw features with one input scale: NYU MAE 0.579 m, max error 1.18 m. That build was replaced.
6. **Accuracy:** `evaluate_detectors.py` and `detection_distance.py` with `--export-dir` (grove_<model>_<variant>, `edge_detectors/raw_export.py`), plus `distance_int8.py`.
7. **Report:** `chip_fit_report.py`.

## Problems found on the way (and fixed)
- **Ultralytics refuses TFLite export on Windows** ("LiteRT export only supported on Linux x86 and macOS"; 8.4.172 uses litert-torch). Worked around by calling onnx2tf directly.
- **onnx2tf 2.3.15 mis-converts the C3k Concat** (`/m/model.6/m.0/Concat`).
  - Found by tapping every block's output, then every op of layer 6: all inputs matched ONNX to ≤ 2e-5, the output was off by up to 6.5, and the error spread to the output (box error up to 0.2 of the image; val mAP50 −0.02 on 200 images).
  - After the rewrite, TFLite fp32 = ONNX to ≤ 2.5e-5 (5 images) and equal mAP on 5,000.
  - Cost: Vela time pico-A 44 → 54 ms, YOLO26n 96 → 114 ms; YOLO26n SRAM 673 → 1,122 KiB (more, smaller ops).
- **In-graph decoding broke int8:** boxes collapsed to 0, mAP 0. It was used even with Ultralytics' trick of dividing boxes by the input size. Fixed by cutting the head (item 1).
- onnx2tf's own per-op checker (`check_onnx_tf_outputs_elementwise_close_full`) needs `sne4onnx`, which is not installed. The manual tapping was used instead.

## Files here
- `chip_fit_2026-11-12_171618.{md,csv}`: report.
- `export_manifest_2026-11-12_170135.json`: export manifest (files, SHA-256, calibration ids, Vela summaries, versions).
- `*_full_integer_quant_summary_My_Sys_Cfg.csv`: Vela summaries of the final build.
- `detectors_2026-11-12_170742.*`, `detectors_per_class_…`: val2017, six board variants.
- `detection_*_conf0.25_2026-11-12_171557.*`: NYU / OwnCheck, fp32 ONNX and int8 TFLite.
- `distance_int8_2026-11-12_171559.json`.
- `probe_2026-11-12/`: the first probe (in-graph decoding, val2017 calibration, before both fixes). Its Vela numbers (44 / 95 ms, 641 / 673 KiB) are from the unfixed graphs; superseded.
- Model files stay in `module3_edge/edge_export/out/2026-11-12_170135/` (gitignored). Two earlier builds there (`_160538`: unfixed; `_165327`: Concat fix only, in-graph decoding) are kept for traceability and not used.

## Environment
Windows 11, Ryzen 5 7640HS (CPU only), `.venv-chip`: Python 3.13.1, torch 2.11.0+cpu, ultralytics 8.4.172, onnx 1.21.0, onnxslim 0.1.99, onnx2tf 2.3.15, TensorFlow 2.21.0, ai-edge-litert 2.3.0, ethos-u-vela 5.2.0. Weights: pico-A run 3 `best.pt` (SHA-256 `b0d200b1…`), `module2_vision/weights/yolo26n.pt`, distance run `2026-11-10_000949_plain`. Git `ae62fba` + uncommitted M7 code (committed with M7).

## Caveats
- **No board run.** Latency and memory are Vela compile-time estimates for the NPU alone: no camera, letterbox, decoding/NMS or distance features on the M55, and no firmware overhead.
- **64-MAC U55 is assumed** from Himax's guide (not an official datasheet).
- **Board limits come from secondary sources:** SRAM ≈ 2,432 KiB and flash 16 MiB from Seeed's spec list as reported by CNX Software and Seeed's wiki; Himax's datasheet was not found.
- **Accuracy is a PC emulation** of the int8 files (ai_edge_litert, XNNPACK); the NPU's int8 arithmetic should match TFLite's reference kernels, not verified.
- **OwnCheck has 4 objects** in one room; the int8 change there is per frame.
