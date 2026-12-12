# research/: source of truth for the paper

Everything the paper needs lives here: table/figure index (`INDEX.md`), what was done (`LOG.md`), why (`decisions.md`), the data (`dataset/`), active experiments (`experiments/`), paper-ready figures and tables with scripts (`results/`, `figures/`), comparisons (`baselines/`), literature (`references/`), and archived Phase-1 / planning material (`archive/`).

**Phase 2 (TinyReach, from 2026-11-07):** a tiny detector + a learned distance model under a microcontroller budget (D-22). Historical reasoning (`archive/paper_notes/EXPLANATION.md`) and milestone plan (`archive/paper_notes/WORK.md`) were archived on 2026-12-10 alongside Phase-1 experiments and `draft_v1`. Phase 1 (offline laptop assistant) is frozen at git tag `v1-offline-laptop`.

## Rules
1. **Never overwrite a result.** Add a new dated file or experiment folder; mark old ones as superseded.
2. **Every result records how it was made:** script or notebook, config, dataset version, date, environment.
3. After every significant event (new data or pipeline change, class list, training run, metrics, model change, result-affecting bug fix, scope decision, baseline), add a `LOG.md` entry, save the artifacts in the right folder, update `decisions.md` if needed, and update this index.
4. Before citing anything, check `KNOWN_LIMITATIONS.md` and `archive/paper_notes/claims_and_limitations.md`.
5. Deleting anything here needs the user's approval; tag `v1-offline-laptop` and `archive/` hold historical records.

## Where to start
| Need | Go to |
|---|---|
| Map every paper table & figure to its run | `INDEX.md` |
| What happened, and when | `LOG.md` |
| Why something is the way it is | `decisions.md` |
| Which numbers are safe to cite | `KNOWN_LIMITATIONS.md`, `archive/paper_notes/claims_and_limitations.md` |
| Source of each figure and table | `INDEX.md`, `results/MANIFEST.md`, `results/PROVENANCE_2026-12-07.md` |
| Dataset & model cards / safety bounds | `DATASET_CARD.md`, `MODEL_CARD.md`, `KNOWN_LIMITATIONS.md` |
| Phase-2 plan (archived) | `archive/paper_notes/WORK.md`, `archive/paper_notes/EXPLANATION.md` |
| How to reproduce | `REPRODUCIBILITY.md` |

## Index

| Path | Contents |
|---|---|
| `INDEX.md`, `README.md`, `LOG.md`, `decisions.md` | paper table/figure index, directory index, dated changelog, design decisions |
| `REPRODUCIBILITY.md` | environment and commands to reproduce the phase-1 experiments and detector training (§1–4) and phase 2 (§5) |
| `dataset/README.md` | phase-1 dataset versions, schema, class list, splits, RefCOCO double-count correction (historical) |
| `experiments/2026-10-23_multilingual_offline_asr/` | EXP-08 offline multilingual speech recognition (R9): protocol, tooling, English smoke test; run 1 (2026-10-27): Hindi + English, 3 speakers, all Whisper sizes + Sarvam baseline (cited in Paper Table I) |
| `experiments/2026-10-23_edge_feasibility/` | EXP-10 CPU-only speed of detectors and every Whisper size (2026-10-27: large-v3 7.5 s vs small 1.2 s per request; cited in Paper Table I / `table_11`) |
| `experiments/2026-12-11_post_review_rigor/` | Post-review rigor & baseline suite (`2026-12-11/12`): true e2e `int8` neck $\rightarrow$ head (`C1`), canonical `edge49` priors & `256x320` `int8` detections (`n=881`), `M5_cap63`, `DirectMLP+neck`, `no_conf`, blind-prior LOCO, guard threshold sensitivity, `Depth Anything V2` + `MicroPyDNet` (Vela `64.2 ms`), `whisper-hindi-small` + LOSO `whisper-tiny` SLU + SNR sweeps (cited in Paper Tables I, III, IV) |
| `experiments/2026-12-07_rigor_verification/` | Earlier `2026-12-07` rigor checks (`rigor_checks.py`): clustered bootstrap 95% CIs, capacity-matched `M5` (`5,230` p), `EXP-20` 16/16 LOCO, neck class probe (`0.708`), `Ridge-17`/`DirectMLP` controls, M55 op accounting, and M4/M7 audits (`C35–C36`) |
| `experiments/2026-11-14_run4_pretrained/` | EXP-19 (M7b): finished 200-ep `r4a_320` (best ep 197, `0.2634` val mAP50-95), M6 (`0.3785` mAP50, `0.426` NYU ≤ 2 m) & M7 Vela (`112.9 ms` plain / `112.8 ms` `--with-features`, `0.408` NYU ≤ 2 m int8); C31; `r4b` stopped after ep 1 (optional) |
| `experiments/2026-11-14_distance_head/` | EXP-20 (M7c): feature-aware distance head on `pico_r3` (`0.462–0.463 m`, matched `0.376–0.403 m`, int8 `0.464 m`, Vela `0.047 ms`) and 200-ep **`r4a`** (`0.426–0.437 m`, matched `0.356–0.379 m`, **all 3/3 seeds beat M5 on OwnCheck `0.422–0.477 m` / frames `0.412–0.469 m`**, int8 `0.440 / 0.426 m`, Vela `0.061 ms`); C30, C32–C33 |
| `experiments/2026-11-14_end_to_end_edge/` | EXP-17 (M9): **complete (12/12 arrived & guidance OK, median `7.2 s` sighting / `32.3 s` arrival, `target_conf=0.15`, offline)**; C34; single-tester dim/blurry webcam caveats logged |
| `experiments/2026-11-12_chip_fit/` | EXP-16 (M7): Grove V2 chip fit — `pico_r3` / `yolo26n` / `r4a` / distance MLP & feature heads compiled 100 % to Ethos-U55; C28–C29, C31, C33 |
| `experiments/2026-11-10_detector_comparison/` | EXP-15 (M6): 10 detector × size settings (`pico_224/320`, `yolo26n`, `r4a_320`, `yolov8n`, `ssdlite`, `frcnn`); D-30 resolved (`r4a_320` + feature head; `pico_r3` latency Pareto) |
| `experiments/2026-11-10_distance_model/` | EXP-14 (M5): distance model (1,665-param correction of the pinhole prior) vs area rule and pinhole on NYU-Edge v1 test, YOLO26n boxes and OwnCheck v1; LOCO; C25–C27; D-29 draft |
| `experiments/2026-11-09_distance_data_v1/` | EXP-13 (M4): NYU-Edge v1 (D-26 applied; 22,897 instances, train/val/test 10,591/1,998/10,308) and OwnCheck v1 (28 placements) frozen with manifests; size table v2 |
| `experiments/2026-11-07_pico_a_training/` | EXP-12 pico-A Option 2: active **run 3** (`run3_2026-11-09/`, `pico_r3`, 320 px, 96.7 K images, 250 ep from scratch: mAP50 0.267, mAP50-95 0.171), `run3_design_2026-11-09/`, and `README.md`. Earlier run 1 & run 2 archived in `archive/experiments/2026-11-07_pico_a_training/`. |
| `experiments/2026-11-07_nyu_edge_dataset/` | NYU-Edge (M2, D-25): NYU Depth V2 labelled set → 25,077 instances with distance (673/122/654 images train/val/test), class mapping (user approved), size table for 24 of 49 classes; no instance closer than 0.72 m |
| `experiments/2026-11-07_owncheck/` | own-camera check (M3): `SETUP.md` (camera setup sheet), `PROTOCOL.md` (4 objects bottle/cup/book/remote × 7 distances 0.30–2.00 m + 5 empty); `README.md`: session S1 recorded 2026-11-09 (33/33 placements, deviations accepted by the user) |
| `paper/` | active TinyReach Phase-2 Overleaf manuscript (`main.tex`, `references.bib`, `figures/`, `README.md`) |
| `results/MANIFEST.md`, `results/PROVENANCE_2026-12-07.md` | figure/table → script, inputs, caveats; canonical SHA-256 provenance map (`F1`) |
| `results/tables/`, `figures/` | active paper tables (`table_09`, `table_11..15`) and Phase-2 figures (`fig_15..18, fig_20`) |
| `results/scripts/` | `generate_offline_tables.py`, `generate_phase2_tables.py`, `generate_phase2_figures.py`, `generate_provenance_manifest.py`, `check_numbers.py` |
| `baselines/README.md`, `references/` | ASR and detector comparisons; BibTeX (`references.bib`) & reading notes |
| `archive/` | **Archived 2026-12-10:** Phase-1 / deferred experiments (`EXP-03, 05, 06, 07, 09, 11, 18`, informal demos, `EXP-12` `run1/run2`), `paper/2026-10-27_draft_v1/`, `results/tables/table_10_*`, `figures/fig_14_*`, `results/PROVENANCE_2026-12-07.*` (pre-cleanup snapshot), `results/scripts/{generate_architecture_figure,generate_paper_figures_v1}.py`, `paper_notes/`, and `audit_2026-12-07/` |

**Removed in the M0 cleanup (2026-11-07, D-23), kept at tag `v1-offline-laptop`:** EXP-01/02 (Stage-1 cloud ASR pilot and benchmark), EXP-04 (`2026-10-20_manual_hardware_test/`), `PROJECT_AUDIT.md`, `dataset/eda/`, `dataset/figures/`, `dataset/MODULE_2_WORK_SUMMARY.md`, `results/STAGE_1_RESEARCH_FINDINGS.md`, figures fig_01–13, tables 01–08 and their scripts (`generate_figures.py`, `generate_tables.py`), `paper_notes/` `PAPER_RESULTS_DISCUSSION.md`, `FACULTY_DEMO_SUMMARY.md`, `MENTOR_SUMMARY_2026-10-27.md`, `VIVA_PREP_2026-10-28.md`, `IMPLEMENTATION_ROADMAP.md`. Older entries in `LOG.md`, `decisions.md` and experiment READMEs still name these paths; read them at the tag (`git show v1-offline-laptop:research/<path>`).

## Old → new paths (restructure of 2026-10-21)
Documents written before 2026-10-21 use the old paths. They were left unchanged as historical records.

| Old | New |
|---|---|
| `module-1/` | `module1_audio/` |
| `module-3/` | `module2_vision/` |
| `module-3/audio_feedback/` | `module1_audio/audio_feedback/` |
| `module-2/train.py`, `test_model.py`, `dataset.yaml`, `results_summary.txt`, `job.sh`, `run_training.bat` | `module2_vision/training/` |
| `module-2/runs/` | `module2_vision/training/runs/` |
| `module-2/ipynb/0*.ipynb` | `module2_vision/notebooks/` (removed 2026-11-07, D-23) |
| `module-2/datasets/coco2014`, `…/refcoco` | `data/raw/coco2014`, `data/raw/refcoco` (RefCOCO removed 2026-11-07, D-23) |
| `module-2/outputs/*.csv` | `data/processed/` |
| `module-2/outputs/eda/`, `module-2/outputs/*.png` | `research/dataset/eda/`, `research/dataset/figures/` (removed 2026-11-07, D-23) |
| `module-2/yolo_dataset/` | `data/yolo_dataset/` |
| `module-1/.env` | `.env` (project root; unused since D-23) |
| `research/tables/`, `research/generate_*.py` | `research/results/tables/`, `research/results/scripts/` |
| `PROJECT_AUDIT.md`, `IMPLEMENTATION_ROADMAP.md`, `STAGE_1_RESEARCH_AUDIT.md` (root) | `research/`, `research/archive/paper_notes/`, `research/experiments/2026-09-16_asr_benchmark/` (all removed 2026-11-07, D-23) |

Related-work scan and novelty check (2026-11-12, updated 2026-12-07): `archive/paper_notes/related_work_2026-11-12.md`.

Phase-2 artifacts completed 2026-12-07 and updated 2026-12-11/12: finished 200-epoch `r4a_yolo26n_ft49_320` across M6/M7 (EXP-19, C31); `EXP-20` feature heads on `pico_r3` and 200-ep `r4a` + real matched boxes + OwnCheck (`3/3` seeds beat M5) + int8/Vela (C30, C32–C33); live 12-session `EXP-17` tabletop run (`12/12` arrived & guidance OK, `run_exp17.py`, C34); Phase 2 tables 12–15 and figures `fig_15–18, fig_20` in `results/` & `figures/`; post-review rigor & baseline experiments in `experiments/2026-12-11_post_review_rigor/`; active Overleaf manuscript in `paper/`; mentor summary in `archive/paper_notes/MENTOR_SUMMARY_2026-12-07.md`. On 2026-12-10, Phase-1/deferred experiments, `paper_notes/`, `draft_v1/`, and `research_audit/` were moved to `research/archive/` (leaving active paper tables/figures/experiments indexed in `research/INDEX.md`).
