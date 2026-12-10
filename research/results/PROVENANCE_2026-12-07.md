# Manuscript & Table Provenance Manifest (2026-12-07)

Maps every paper-facing metric group in `research/paper/2026-12_tinyreach_v2/main.tex` and `research/results/tables/table_09..15` to its single canonical artifact and SHA-256 digest (F1).

## Canonical Source Files
| Metric Group / Role | Canonical Path | Bytes | SHA-256 (prefix 12) |
|---|---|---:|---|
| EXP-08 ASR (run 1 summary & clips) | `research/experiments/2026-10-23_multilingual_offline_asr/run_2026-10-27/multilingual_2026-10-27_002602.csv` | 17,114 | `dc31cc2526b2` |
| EXP-08 ASR Table 09 | `research/results/tables/table_09_offline_asr_exp08.md` | 2,080 | `f811345de520` |
| EXP-10 Edge CPU latency | `research/results/tables/table_11_edge_feasibility_exp10.md` | 1,891 | `32fb214e2628` |
| EXP-11 Clean val2017 Phase-1 baseline | `research/archive/experiments/2026-10-27_detector_baseline_val2017/baseline_val2017_2026-10-27_143755.json` | 1,849 | `f33313afca91` |
| EXP-13 NYU-Edge v1 / OwnCheck v1 freeze | `research/experiments/2026-11-07_nyu_edge_dataset/nyu_edge_report_2026-11-07_235428.json` | 12,278 | `a3a49d12cad0` |
| EXP-14 Distance baselines & M5 | `research/experiments/2026-11-10_distance_model/distance_eval_2026-11-10_001007.json` | 21,393 | `8474f290e305` |
| EXP-14 M5 LOCO | `research/experiments/2026-11-10_distance_model/loco_2026-11-10_001007.csv` | 7,788 | `35b1539ca8e3` |
| EXP-15 9-model detector accuracy (merged) | `research/experiments/2026-11-10_detector_comparison/detectors_2026-11-12_merged.csv` | 2,842 | `00334dfde820` |
| EXP-15 9-model profiling (merged) | `research/experiments/2026-11-10_detector_comparison/profile_2026-11-12_merged.csv` | 795 | `3df17ae74a8d` |
| EXP-15 9-model NYU/OwnCheck (merged CSV) | `research/experiments/2026-11-10_detector_comparison/detection_distance_conf0.25_2026-11-12_merged.csv` | 2,251 | `c10e4e553667` |
| EXP-15 8-baseline NYU/OwnCheck JSON | `research/experiments/2026-11-10_detector_comparison/detection_distance_conf0.25_2026-11-12_150642.json` | 5,269 | `54dae56b7ab4` |
| EXP-15 pico_r3 NYU/OwnCheck JSON | `research/experiments/2026-11-10_detector_comparison/detection_distance_conf0.25_2026-11-12_151556.json` | 1,296 | `0192a4d0c46f` |
| EXP-16 Grove V2 pico_r3 + yolo26n + M5 | `research/experiments/2026-11-12_chip_fit/chip_fit_2026-11-12_171618.csv` | 681 | `c92ce5637447` |
| EXP-16 Grove V2 accuracy JSON | `research/experiments/2026-11-12_chip_fit/detection_distance_conf0.25_2026-11-12_171557.json` | 3,268 | `eb0993eb3a53` |
| EXP-16 M5 int8 drift | `research/experiments/2026-11-12_chip_fit/distance_int8_2026-11-12_171559.json` | 1,166 | `5c6896b39cee` |
| EXP-19 r4a (200-ep) val2017-49 | `research/experiments/2026-11-14_run4_pretrained/detectors_2026-12-07_190626.csv` | 419 | `44d9efd5ec2f` |
| EXP-19 r4a (200-ep) profiling | `research/experiments/2026-11-14_run4_pretrained/profile_2026-12-07_190746.csv` | 168 | `30811d52fd08` |
| EXP-19 r4a NYU/OwnCheck @0.25 | `research/experiments/2026-11-14_run4_pretrained/detection_distance_conf0.25_2026-12-07_190817.json` | 1,313 | `34185fcf7dae` |
| EXP-19 r4a NYU/OwnCheck @0.10 | `research/experiments/2026-11-14_run4_pretrained/detection_distance_conf0.1_2026-12-07_190839.json` | 1,229 | `b1f4f0629131` |
| EXP-19 r4a int8 & Vela chip fit | `research/experiments/2026-11-14_run4_pretrained/chip_fit_2026-12-07_191856.csv` | 518 | `7eeac01851d3` |
| EXP-19 r4a board-path NYU/OwnCheck | `research/experiments/2026-11-14_run4_pretrained/detection_distance_conf0.25_2026-12-07_191855.json` | 1,999 | `ec22dc7d5e11` |
| EXP-20 pico_r3 head seed 0/1/2 | `research/experiments/2026-11-14_distance_head/distance_head_eval_2026-12-07_013121.json` | 8,915 | `c201e87ca8c1` |
| EXP-20 r4a head seed 0 (incl. matched r4a) | `research/experiments/2026-11-14_distance_head/distance_head_eval_2026-12-07_190942.json` | 8,824 | `3e05ed9fc27d` |
| EXP-20 r4a head seed 1 | `research/experiments/2026-11-14_distance_head/distance_head_eval_2026-12-07_190954.json` | 8,838 | `0c9d57d4c89a` |
| EXP-20 r4a head seed 2 | `research/experiments/2026-11-14_distance_head/distance_head_eval_2026-12-07_191006.json` | 8,835 | `32abb0cbd3d4` |
| EXP-20 r4a head int8 + Vela | `research/experiments/2026-11-14_distance_head/distance_int8_2026-12-07_192224.json` | 1,214 | `ee4db8222aca` |
| EXP-20 r4a head chip-fit CSV | `research/experiments/2026-11-14_distance_head/chip_fit_2026-12-07_192224.csv` | 2 | `7eb70257593d` |
| EXP-17 12-session integration log | `research/experiments/2026-11-14_end_to_end_edge/sessions_analysis_2026-12-07_190500.json` | 1,090 | `f48524953cb0` |
| EXP-17 per-session breakdown | `research/experiments/2026-11-14_end_to_end_edge/sessions_analysis_2026-12-07_190500.csv` | 1,071 | `6ba9e4ab1cce` |
| Rigor verification (CIs, cap-matched M5, LOCO, Ridge/DirectMLP, M55, ASR) | `research/experiments/2026-12-07_rigor_verification/rigor_verification_2026-12-07_203649.json` | 122,457 | `22bcb4fdcea7` |

## Superseded Same-Day / Intermediate Artifacts (Not Cited)
| Experiment Folder | Superseded Pattern | Reason |
|---|---|---|
| `2026-11-10_detector_comparison` | `detectors_2026-11-10_*, *_142501/150058/1512*/1513*/1515*/1516*` | Component runs (pico_r3 + 8 baselines) consolidated into *_2026-11-12_merged.*; moved to _quarantine/ during 2026-12-10 cleanup. |
| `2026-11-14_run4_pretrained` | `detectors_2026-12-07_010631.*, detectors_2026-12-07_012319.*, chip_fit_2026-12-07_013024.*, detection_distance_*_010843/010908/012950.*` | Intermediate ep-180 pre-resume checkpoint runs; superseded by 190626-191856 (200/200 ep); moved to _quarantine/. |
| `2026-11-14_distance_head` | `distance_head_eval_2026-12-07_013509/013526/013543.*, chip_fit_2026-12-07_013620.*` | Intermediate ep-180 r4a head runs; superseded by 190942-192224 (200/200 ep); moved to _quarantine/. |
| `2026-11-12_chip_fit` | `probe_2026-11-12/` | Pre-fix export probe (in-graph decode + unsplit Concat); superseded by 170135-171618; moved to _quarantine/. |
