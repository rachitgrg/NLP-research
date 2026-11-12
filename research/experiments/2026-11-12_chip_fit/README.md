# EXP-16: chip fit on the Grove Vision AI V2 (M7, D-31) — in progress

**Status (2026-11-12):** feasibility probe done (below). The M7 scripts (`module3_edge/edge_export/`), the int8 accuracy check and the full report are not written yet. Target board: Grove Vision AI V2 only (D-31; D-27 superseded). Latency target ≤ 200 ms per frame (user, 2026-11-12).

## Probe (2026-11-12): can our models compile for the Grove NPU? (`probe_2026-11-12/`)
**Not a final result:** calibration used 100 val2017 images (M7 must calibrate on NYU training images only, WORK.md M7 step 2), no int8 accuracy was measured, and the latency is Vela's estimate, not a board measurement.

**Pipeline** (scratch folder, by hand; to become `edge_export/` scripts):
1. `.venv-chip` (requirements-chip.txt). `YOLO(<pt>).export(format="onnx", imgsz=[256, 320], simplify=True)`, opset 18, default `nms=None`, so the end-to-end branch is off: raw output (1, 4 + nc, 1,680), no TopK/Gather. ONNX operators: Add, Concat, Conv, Div, MatMul, MaxPool, Mul, Reshape, Resize, Sigmoid, Slice, Softmax, Split, Sub, Transpose.
2. **Ultralytics' own TFLite export refuses Windows** (`exporter.py`: "LiteRT export only supported on Linux x86 and macOS"). So `onnx2tf.convert(...)` was called directly with the arguments Ultralytics uses: `output_integer_quantized_tflite=True`, `quant_type="per-channel"`, `disable_group_convolution=True`, `enable_batchmatmul_unfold=True`, `not_use_onnxsim=True`, calibration `[["images", <N×256×320×3 float32 in 0–1, RGB, letterboxed>, mean 0, std 1]]`.
3. **`onnx2tf` downloads a sample-image file from GitHub** for its output check unless `test_data_nhwc_path` is given. That download is a network call and loads pickled data, so a local `.npy` (5 of our calibration images) is always passed. The first attempt without it failed (the download returned a non-array) before any file was written.
4. Vela 5.2.0: `vela --accelerator-config ethos-u55-64 --config himax_vela.ini --system-config My_Sys_Cfg --memory-mode My_Mem_Mode_Parent <model>_full_integer_quant.tflite`.
   - `himax_vela.ini` (copied here, SHA-256 prefix `2b5eb919`) and the `ethos-u55-64` setting are from Himax's WiseEye2 guide (https://github.com/HimaxWiseEyePlus/YOLOv8_on_WE2, `vela/himax_vela.ini`, fetched 2026-11-12).
   - Its memory mode reads weights from off-chip flash (`const_mem_area=Axi1` = OffChipFlash) and keeps the tensor arena in SRAM (`Axi0`).
   - **Assumption, not verified:** that the Grove V2's HX6538 has the 64-MAC U55 that this guide's setting implies. Seeed's YOLO26 notebook, which would confirm it, was not opened.

**Vela results** (int8, 256 × 320, `*_summary_My_Sys_Cfg.csv`):

| Model | Params | NPU ops | SRAM used | Flash used | MACs | Vela time (FPS) |
|---|---|---|---|---|---|---|
| pico-A r3 | 635,341 | 641 / 641 (100 %) | 641 KiB | 673 KiB | 152.9 M | **43.8 ms (22.8)** |
| YOLO26n stock (80 classes) | 2,408,932 | 800 / 800 (100 %) | 673 KiB | 2,265 KiB | 544.4 M | **95.0 ms (10.5)** |

- **Every operator runs on the NPU** for both, including the attention block (MatMul, Softmax, Transpose). D-27's open question about Transpose rules is answered for these graphs.
- **SRAM is not the limit on this board:** both use about 0.65 MB of ≈ 2.4 MB (Himax's guide suggests keeping it under 1 MB). Stock YOLO26n fits, unlike D-27's estimate.
- **Speed is the limit:** both meet ≤ 200 ms on Vela's estimate. YOLO26n uses 2.2× the cycles of pico-A, and about 28 % of its cycles are flash access (weights at 0.05 GB/s), so larger models are slowed by flash as well as compute.
- **Not included:** camera capture, preprocessing, the box selection in firmware, and the distance MLP. The real frame time will be longer; it can only be measured on the board.
- int8 files sizes: pico-A 1,175,720 B, YOLO26n 3,844,120 B (`*_full_integer_quant.tflite`, before Vela); after Vela 878,032 B and 2,625,552 B.

**Consequence for run 4 (D-31):** a YOLO26n-sized detector fits the Grove with room to spare. That allows starting from the official pretrained YOLO26n weights (fine-tuning on the 49 classes at 256 × 320, with distillation) instead of growing pico-A from scratch. To be confirmed by the int8 accuracy check and decided with the user.

## Environment
Windows 11, `.venv-chip`: Python 3.13, torch 2.11.0+cpu, ultralytics 8.4.172, onnx 1.21.0, onnxslim 0.1.99, TensorFlow 2.21.0, onnx2tf 2.3.15, ethos-u-vela 5.2.0. Weights: pico-A run 3 `best.pt` (SHA-256 `b0d200b1…`), `module2_vision/weights/yolo26n.pt` (copies in the scratch folder; the training run folders were not touched).
