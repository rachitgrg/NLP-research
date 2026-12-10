| Model | Params | GFLOPs | CPU 1 thr ms | mAP50 | mAP50-95 | R@0.25 | NYU ≤ 2 m @0.25 | OwnCheck frames @0.25 | Placements (of 28) |
|---|---|---|---|---|---|---|---|---|---|
| pico_224 | 635,341 | 0.16 | 7.2 | 0.209 | 0.131 | 0.224 | 0.231 | 0.281 | 8 |
| pico_320 | 635,341 | 0.30 | 10.5 | 0.257 | 0.166 | 0.283 | 0.280 | 0.330 | 10 |
| yolo26n_224 | 2,408,932 | 0.56 | 11.6 | 0.288 | 0.194 | 0.256 | 0.332 | 0.279 | 8 |
| yolo26n_320 | 2,408,932 | 1.08 | 18.0 | 0.381 | 0.265 | 0.345 | 0.424 | 0.529 | 15 |
| r4a_320 | 2,384,391 | 1.05 | 18.0 | 0.378 | 0.258 | 0.394 | 0.426 | 0.434 | 14 |
| yolo26n_640 | 2,408,932 | 4.09 | 52.6 | 0.496 | 0.357 | 0.489 | 0.493 | 0.768 | 24 |
| yolov8n_640 | 3,151,904 | 6.56 | 65.3 | 0.456 | 0.322 | 0.493 | 0.468 | 0.685 | 22 |
| ssdlite320 | 3,440,060 | 1.17 | 49.6 | 0.306 | 0.189 | 0.319 | 0.389 | 0.466 | 13 |
| frcnn_mnv3_320 | 19,386,354 | 2.01 | 93.8 | 0.342 | 0.202 | 0.396 | 0.442 | 0.488 | 14 |
| frcnn_r50_v2 | 43,712,278 | 633.16 | 4995.9 | 0.623 | 0.424 | 0.799 | 0.745 | 0.921 | 28 |

Sources: `detectors_2026-11-12_merged.csv`, `profile_2026-11-12_merged.csv`, `detection_distance_conf0.25_2026-11-12_150642.json`, `detection_distance_conf0.25_2026-11-12_151556.json`, `detectors_2026-12-07_190626.csv`, `profile_2026-12-07_190746.csv`, `detection_distance_conf0.25_2026-12-07_190817.json` (EXP-15 / EXP-19).
GFLOPs: FlopCounterMode on a 640 × 480 frame after the model's resize; latency end to end, batch 1, median of 50.
Training data differ (stock models: COCO 2017, 80 classes; pico-A & r4a_320: 96.7 K images, 49 classes).
