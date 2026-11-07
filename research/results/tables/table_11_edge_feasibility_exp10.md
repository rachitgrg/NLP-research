| Model | Device | Median time (model only) | Accuracy on the same inputs |
|---|---|---|---|
| Whisper small+hint | RTX 3050 GPU | 0.17 s / request | EN 88.3 %, HI 81.7 % |
| Whisper small+hint | Ryzen 5 7640HS CPU | 1.17 s / request | EN 88.3 %, HI 81.7 % |
| Whisper medium+hint | RTX 3050 GPU | 0.35 s / request | EN 86.7 %, HI 90.0 % |
| Whisper medium+hint | Ryzen 5 7640HS CPU | 3.59 s / request | EN 88.3 %, HI 90.0 % |
| Whisper large-v3+hint | RTX 3050 GPU | 0.55 s / request | EN 90.0 %, HI 90.0 % |
| Whisper large-v3+hint | Ryzen 5 7640HS CPU | 7.48 s / request | EN 95.0 %, HI 90.0 % |
| YOLOv8n 15-class (closed set), 640 px | RTX 3050 GPU | 8.1–8.9 ms / frame | not measured (speed only) |
| YOLOv8n 15-class (closed set), 640 px | Ryzen 5 7640HS CPU | 22.6 ms / frame | not measured (speed only) |
| YOLOv8n 15-class (closed set), 320 px | Ryzen 5 7640HS CPU | 10.4 ms / frame | not measured (speed only) |
| YOLOE-26s text prompt (open vocab.), 640 px | RTX 3050 GPU | 16.9–20.1 ms / frame | not measured (speed only) |
| YOLOE-26s text prompt (open vocab.), 640 px | Ryzen 5 7640HS CPU | 73.6 ms / frame | not measured (speed only) |
| YOLOE-26s text prompt (open vocab.), 320 px | Ryzen 5 7640HS CPU | 29.2 ms / frame | not measured (speed only) |

EXP-10. Whisper: the 120 EXP-08 clips, language given; GPU int8_float16 (2026-10-27 EXP-08 run), CPU int8 (2026-10-27). Compute type differs, which shifts English accuracy by up to 3 clips.
Detectors (2026-10-23): one COCO image, model-only time (no camera capture or drawing), median of 100 runs on the GPU (two runs, range shown) and 30 runs on the CPU. 320 px accuracy was not measured.
Sources: `research/experiments/2026-10-23_edge_feasibility/whisper_cpu_2026-10-27/`, `detectors_cpu_vs_gpu_2026-10-23.csv`, and the EXP-08 GPU run; script `research/results/scripts/generate_offline_tables.py`.
