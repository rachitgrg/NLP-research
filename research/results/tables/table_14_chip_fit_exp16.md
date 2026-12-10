| Model | Params | NPU / CPU ops | SRAM KiB | Flash KiB | Vela ms | mAP50-95 fp32 | mAP50-95 int8 | NYU ≤ 2 m fp32 | NYU ≤ 2 m int8 |
|---|---|---|---|---|---|---|---|---|---|
| pico_r3 | 635,341 | 885 / 0 | 641 | 708 | 53.5 | 0.162 | 0.147 | 0.279 | 0.259 |
| yolo26n | 2,408,932 | 1267 / 0 | 1122 | 2345 | 113.8 | 0.252 | 0.239 | 0.424 | 0.398 |
| r4a | 2,384,391 | 1267 / 0 | 1122 | 2327 | 112.9 | 0.250 | 0.241 | 0.425 | 0.408 |

Sources: `chip_fit_2026-11-12_171618.csv`, `chip_fit_2026-12-07_191856.csv` (EXP-16 / EXP-19). Vela 5.2.0, ethos-u55-64, Himax config; latency = Vela estimate, NPU only, no board run.
Distance MLP (M5) MAE fp32 → int8: nyu_test_outline_49 0.544 → 0.546 m; owncheck 0.511 → 0.514 m (`distance_int8_2026-11-12_171559.json`).
Feature head (pico_r3, 0.047 ms) MAE fp32 → int8: nyu_test_outline_49 0.463 → 0.464 m; owncheck 0.556 → 0.554 m (`distance_int8_2026-12-07_011921.json`).
Feature head (r4a, 0.061 ms) MAE fp32 → int8: nyu_test_outline_49 0.437 → 0.440 m; owncheck 0.422 → 0.426 m (`distance_int8_2026-12-07_192224.json`).
