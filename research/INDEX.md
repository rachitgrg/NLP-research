# Research Provenance Index (`TinyReach`)

Maps every table, figure, and dataset in the active manuscript ([`research/paper/main.tex`](paper/main.tex)) to its frozen experiment folder, generator script, weights, data split, and raw logs after the `2026-12-10` cleanup and `2026-12-11/12` post-review rigor updates.

See also: [`research/README.md`](README.md) · [`results/PROVENANCE_2026-12-07.md`](results/PROVENANCE_2026-12-07.md) · [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) · [`KNOWN_LIMITATIONS.md`](KNOWN_LIMITATIONS.md).

---

## 1. Manuscript Tables (`main.tex` Tables I–V)

| Paper Table | LaTeX Label & Scope | Summary Table(s) | Experiment(s) | Generator Script(s) | Weights / Exports / Model Artifacts | Data Split & Raw Logs |
|---|---|---|---|---|---|---|
| **Table I** (`tab:asr`) | Bilingual speech-to-target (`EXP-08` GPU + `EXP-10` CPU + Wilson CIs/McNemar + Sarvam ref. + IndicWhisper, CPU SLU & SNR sweeps) | `results/tables/table_09_offline_asr_exp08.md`, `results/tables/table_11_edge_feasibility_exp10.md`, `experiments/2026-12-11_post_review_rigor/asr_slu_summary_*.md` | `EXP-08` (`experiments/2026-10-23_multilingual_offline_asr/run_2026-10-27/`), `EXP-10` (`experiments/2026-10-23_edge_feasibility/whisper_cpu_2026-10-27/`), `experiments/2026-12-07_rigor_verification/`, `experiments/2026-12-11_post_review_rigor/` | `module1_audio/evaluation/{multilingual_benchmark,asr_slu_baselines}.py`, `module3_edge/edge_distance/rigor_checks.py`, `results/scripts/generate_offline_tables.py` | Local `faster-whisper` (`tiny`..`large-v3`), `vasista22/whisper-hindi-small`, `spaCy` `en_core_web_sm` | `module1_audio/evaluation/multilingual/recordings.csv` + `120` WAV clips (`3` speakers × `20` EN + `20` HI) + synthetic 15/10/5 dB SNR sweeps; Sarvam CSV is non-repeatable frozen ref. |
| **Table II** (`tab:detectors`) | PyTorch 10-detector comparison across `49` indoor classes + `r4a` `@0.10` (`EXP-15` + `EXP-19`) | `results/tables/table_12_detectors_exp15.md` | `EXP-15` (`experiments/2026-11-10_detector_comparison/`), `EXP-19` (`experiments/2026-11-14_run4_pretrained/`) | `module3_edge/edge_bench/{evaluate_detectors,profile_models,detection_distance}.py`, `results/scripts/generate_phase2_tables.py` | `module3_edge/edge_training/runs/{pico_a_r3_49c_320_2026-11-09,r4a_yolo26n_ft49_320}/weights/best.pt`, `module2_vision/weights/{yolo26n.pt,yolov8n.pt}`, `module2_vision/weights/torch/hub/checkpoints/*.pth` | `data/yolo_val2017_edge49` (`5,000` val2017 imgs, `26,779` boxes), `data/yolo_val2017_15cls`, `data/nyu_edge/v1/` (`test`, `654` imgs, `1,025` `EDGE_CLASSES` boxes `<= 2 m`), `data/edge_dataset/owncheck/v1/` (`28` placements / `594` obj frames) |
| **Table III** (`tab:chipfit`) | Grove Vision AI V2 (`ethos-u55-64`, `256×320`) Vela 5.2.0 compile, `MicroPyDNet` & true e2e int8 parity (`EXP-16` + `EXP-19` + `EXP-20` + `2026-12-11` rigor) | `results/tables/table_14_chip_fit_exp16.md`, `experiments/2026-12-11_post_review_rigor/{c1_summary_2026-12-11,vela_upydnet_*}.md` | `EXP-16` (`experiments/2026-11-12_chip_fit/`), `EXP-19` (`experiments/2026-11-14_run4_pretrained/`), `EXP-20` (`experiments/2026-11-14_distance_head/`), `experiments/2026-12-11_post_review_rigor/` | `.venv-chip`: `edge_export/{export_models,distance_int8,chip_fit_report,vela_upydnet}.py`, `edge_bench/{evaluate_detectors,detection_distance}.py --export-dir`, `results/scripts/generate_phase2_tables.py` | `module3_edge/edge_export/out/{2026-11-12_170135,2026-12-07_exp20_fh,2026-12-07_r4a_ep200,2026-12-07_r4a_ep200_with_feat,2026-12-07_r4a_ep200_fh}/` (`*.tflite`, `*_vela.tflite`, `*_vela_summary.csv`, `manifest.json`) | `data/yolo_val2017_edge49`, `data/nyu_edge/v1/` (incl. `200` int8 calib imgs in `nyu_calib`), `data/edge_dataset/owncheck/v1/` |
| **Table IV** (`tab:distance`) | Monocular distance baselines (`B0`, `B2`), `Ridge-17`, `DirectMLP`, `DirectMLP+neck`, `M5`, `M5_cap63`, `EXP-20` (`fp32`/`int8`), `Depth Anything V2`, `MicroPyDNet`, LOCO, neck class probe | `results/tables/table_13_distance_exp14.md`, `experiments/2026-12-11_post_review_rigor/{rigor_verification_*,depth_baselines_*}.md` | `EXP-14` (`experiments/2026-11-10_distance_model/`), `EXP-20` (`experiments/2026-11-14_distance_head/`), `experiments/2026-12-07_rigor_verification/`, `experiments/2026-12-11_post_review_rigor/` | `edge_distance/{eval_distance,eval_feature_head,rigor_checks}.py`, `edge_bench/depth_baselines.py`, `results/scripts/generate_phase2_tables.py` | `module3_edge/edge_distance/runs/{2026-11-10_000949_plain,2026-11-10_000949_jitter}`, `features_2026-11-14_203532`, `2026-11-14_{210631,210709,210717}_feathead`, `features_2026-12-07_174608`, `2026-12-07_{174728,190924,190930}_feathead`, `module3_edge/edge_data/class_sizes_nyu_v2.csv` | `data/nyu_edge/v1/` (`train 10,591`, `val 1,998`, `test 10,308` / `NYU-49 2,740`), `data/nyu_edge/detections/{yolo26n_test_2026-11-10_000704,pico_r3_test_2026-12-07_013036,r4a_test_2026-12-07_190857,r4a_tflite_int8_test_2026-12-12_*}.csv`, `data/edge_dataset/owncheck/v1/` (`28` / `24` / `558` frames) |
| **Table V** (`tab:exp17`) | Offline end-to-end desktop smoke test (`12` scripted sessions, edge profile, `r4a` + `EXP-20` / `YOLOE-26s` fallback) | `results/tables/table_15_sessions_exp17.md` | `EXP-17` (`experiments/2026-11-14_end_to_end_edge/`) | `edge_pilot/{run_exp17,analyse}.py` | `r4a_yolo26n_ft49_320/weights/best.pt`, `2026-12-07_174728_feathead`, `YOLOE-26s` + `mobileclip2_b.ts`, `module3_edge/edge_voice/clips/` (`82` EN + `82` HI WAVs) | Non-repeatable live logs: `module3_edge/edge_runtime/logs/{session_latency_2026-12-07.csv,events_2026-12-07.jsonl}`, `experiments/2026-11-14_end_to_end_edge/{observations.csv,sessions_analysis_2026-12-07_190500.{csv,json}}` |

---

## 2. Manuscript Figures (`main.tex` Figures 1–5)

Both `research/figures/*.png` and `research/paper/figures/*.png` hold the 300 dpi figures below, all generated by `research/results/scripts/generate_phase2_figures.py`:

| Paper Fig. | LaTeX Label | File | Underlying Experiment(s) | Inputs Read by `generate_phase2_figures.py` |
|---|---|---|---|---|
| **Fig. 1** | `fig:arch` | `fig_20_phase2_architecture.png` | Architecture (D-31 + code) | Drawn programmatically inside `fig_20()` |
| **Fig. 2** | `fig:pareto` | `fig_15_detector_size_accuracy.png` | `EXP-15`, `EXP-19` | `detectors_20*_merged.csv`, `profile_20*_merged.csv` (`2026-11-10_detector_comparison/`) + `detectors_20*.csv`, `profile_20*.csv` (`2026-11-14_run4_pretrained/`) |
| **Fig. 3** | `fig:int8` | `fig_18_int8_accuracy.png` | `EXP-16`, `EXP-19` | `chip_fit_*.csv` (`2026-11-12_chip_fit/` and `2026-11-14_run4_pretrained/`) |
| **Fig. 4** | `fig:dist_band` | `fig_16_distance_error_per_band.png` | `EXP-14`, `EXP-20` | `distance_eval_*.csv` (`2026-11-10_distance_model/`) + `distance_head_eval_2026-12-07_190942.{json,csv}` (`2026-11-14_distance_head/`) |
| **Fig. 5** | `fig:dist_class` | `fig_17_distance_error_per_class.png` | `EXP-14`, `EXP-20` | `distance_eval_*.csv` (`2026-11-10_distance_model/`) + `distance_head_eval_2026-12-07_190942.csv` (`2026-11-14_distance_head/`, canonical `edge49` class merge) |

---

## 3. Data Builds & Kept Experiments Reference

| Experiment | Folder | Paper Usage |
|---|---|---|
| `EXP-12` (`pico_r3`) | `experiments/2026-11-07_pico_a_training/` (`run3_2026-11-09/`, `run3_design_2026-11-09/`, `README.md`) | `COCO-Edge49` split (`96,662` train / `5,000` val2017 imgs) and `pico_r3` scratch model (`250` ep) in Tables II–III |
| `EXP-13` (datasets) | `experiments/2026-11-07_nyu_edge_dataset/`, `2026-11-07_owncheck/`, `2026-11-09_distance_data_v1/` | `NYU-Edge v1` (`22,897` instances; `24`-class size table), `OwnCheck v1` (`28` obj + `5` empty placements) |
| `P0` / `P5` / `EXP-17` replay (`2026-12-12/13`) | `experiments/2026-12-12_base_r4a_mix3/`, `2026-12-12_p5_shared_depth/`, `2026-12-12_r4a_qat/`, `2026-12-12_r4a_qat_v2/`, `2026-12-13_r4a_qat_v3/`, `2026-12-13_exp17_int8_replay/` | 3-seed baseline `mix+noise` `EXP-20`, 3-seed `P5` `SharedNeckDepthHead` (`130.1 ms` joint Vela), `P0` v1–v3 QAT (`r4a_qat_v2` / `r4a_qat_v3`), and automated `tflite_int8 --strict-edge` `EXP-17` replay (`S01`/`S02`) |

Note on `main.tex:102`: `"10 sessions"` in the Introduction contrasts Phase-1 desktop testing (`EXP-09`, archived in `research/archive/experiments/2026-10-27_offline_end_to_end/` and `research/archive/results/tables/table_10_offline_sessions_exp09.md`) against `EXP-17`'s `12` Phase-2 edge-profile sessions in Section V-E / Table V.

---

## 4. Archive & Reproduction Outputs

- **`research/archive/`**: Phase-1 and deferred experiments (`EXP-03`, `EXP-05`, `EXP-06`, `EXP-07`, `EXP-09`, `EXP-11`, `EXP-12` `run1` + `run2`, `EXP-18`, `2026-10-28_informal_demo_sessions`), `paper/2026-10-27_draft_v1/`, `results/tables/table_10_offline_sessions_exp09.md`, `figures/fig_14_system_architecture.png`, `results/scripts/{generate_architecture_figure,generate_paper_figures_v1}.py`, `paper_notes/`, `audit_2026-12-07/`, and the unchanged pre-cleanup snapshot of `PROVENANCE_2026-12-07.{json,md}` (`archive/results/`).
- **`_quarantine/`**: Superseded intermediate caches/runs and logs moved during cleanup (recorded in root `cleanup_log.csv`; nothing permanently deleted).
- **Clean offline verification**: Always pass `--out <folder>` to table/figure/eval scripts so frozen `research/` files remain untouched.
