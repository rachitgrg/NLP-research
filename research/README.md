# research/: source of truth for the paper

Everything the paper needs lives here: what was done (`LOG.md`), why (`decisions.md`), the data (`dataset/`), each experiment with its settings and outputs (`experiments/`), paper-ready figures and tables with the scripts that made them (`results/`, `figures/`), comparisons (`baselines/`), literature (`references/`), and writing notes (`paper_notes/`).

**Phase 2 (TinyReach, from 2026-11-07):** a tiny detector + a learned distance model under a microcontroller budget (D-22). Why: `paper_notes/EXPLANATION.md`. Milestone plan (M0–M10): `paper_notes/WORK.md`. Phase 1 (offline laptop assistant) is frozen at git tag `v1-offline-laptop`; phase-1-only files removed in the M0 cleanup (D-23) are still there.

## Rules
1. **Never overwrite a result.** Add a new dated file or experiment folder; mark old ones as superseded.
2. **Every result records how it was made:** script or notebook, config, dataset version, date, environment.
3. After every significant event (new data or pipeline change, class list, training run, metrics, model change, result-affecting bug fix, scope decision, baseline), add a `LOG.md` entry, save the artifacts in the right folder, update `decisions.md` if needed, and update this index.
4. Before citing anything, check `paper_notes/claims_and_limitations.md`.
5. Deleting anything here needs the user's approval; tag `v1-offline-laptop` and the backup copy hold phase 1.

## Where to start
| Need | Go to |
|---|---|
| What happened, and when | `LOG.md` |
| Why something is the way it is | `decisions.md` |
| Which numbers are safe to cite | `paper_notes/claims_and_limitations.md` |
| Source of each figure and table | `results/MANIFEST.md` |
| Phase-2 plan | `paper_notes/WORK.md` (milestones), `paper_notes/EXPLANATION.md` (reasoning) |
| How to reproduce | `REPRODUCIBILITY.md` |

## Index

| Path | Contents |
|---|---|
| `README.md`, `LOG.md`, `decisions.md` | this index, dated changelog, design decisions |
| `REPRODUCIBILITY.md` | environment and commands to reproduce the phase-1 experiments and detector training (§1–4) and phase 2 (§5) |
| `dataset/README.md` | phase-1 dataset versions, schema, class list, splits, RefCOCO double-count correction (historical) |
| `experiments/2026-10-20_yolov8n_15class_finetune/` | EXP-03 training config, `results.csv`, curves, confusion matrices, val examples |
| `experiments/2026-10-20_desk_detection_trials/` | EXP-05 threshold/smoothing trials, fine-tuned vs stock |
| `experiments/2026-10-23_open_vocab_comparison/` | EXP-06 open-vocabulary detectors (R3): speed, vocabulary, desk accuracy (watch / keys / slippers); YOLOE-26s text prompt chosen |
| `experiments/2026-10-23_prompt_wording/` | EXP-07 prompt words for watch and keys: "watch" best; "bunch of keys" finds keys on a table (0 → 99.7 %); held in hand fails for both |
| `experiments/2026-10-23_multilingual_offline_asr/` | EXP-08 offline multilingual speech recognition (R9): protocol, tooling, English smoke test; run 1 (2026-10-27): Hindi + English, 3 speakers, all Whisper sizes + Sarvam baseline |
| `experiments/2026-10-23_edge_feasibility/` | EXP-10 CPU-only speed of detectors and every Whisper size (2026-10-27: large-v3 7.5 s vs small 1.2 s per request) |
| `experiments/2026-10-27_offline_end_to_end/` | EXP-09 offline end-to-end sessions (C19): run 1 + re-run done 2026-10-27: 10/10 arrived in the final configuration after the D-20 fix, network off confirmed; C19 passed |
| `experiments/2026-10-27_detector_baseline_val2017/` | EXP-11 clean detector baseline (R2): stock YOLOv8n beats the fine-tuned 15-class model on COCO val2017 on all 15 classes (mAP50 0.496 vs 0.444); C24 |
| `experiments/2026-10-28_informal_demo_sessions/` | informal demo-session logs (2026-10-27 to 10-30); not scripted, not citable |
| `experiments/2026-11-14_run4_pretrained/` | EXP-19 (M7b): run 4a/4b design; timing test passed with `--no-pin-memory` (6.4 min/epoch, 5 attempts logged); **not trained** |
| `experiments/2026-11-14_distance_head/` | EXP-20 (M7c): feature-aware distance head on pico-A r3 features, 3 seeds: NYU test MAE 0.544 → 0.462–0.463 m; own webcam (n = 28) no consistent difference; C30; int8 board path not run |
| `experiments/2026-11-14_end_to_end_edge/` | EXP-17 (M9): plan for 12 scripted offline sessions (`session_plan.csv`, empty `observations.csv`); **not run** |
| `experiments/2026-11-14_blindfolded_pilot/` | EXP-18 (M9): pilot sheets for P01–P06 (seeded, counterbalanced), empty results sheet; ethics question open; **not run** |
| `experiments/2026-11-12_chip_fit/` | EXP-16 (M7): Grove V2 chip fit — pico-A r3 / YOLO26n / distance MLP int8, 100 % on the Ethos-U55 (Vela est. 53.5 / 113.8 / 0.02 ms); int8 accuracy (mAP50-95 0.162 → 0.147, 0.252 → 0.240; distance MAE 0.544 → 0.546 m); converter fixes; C28–C29 |
| `experiments/2026-11-10_detector_comparison/` | EXP-15 (M6): 10 detector × size settings on val2017-49, NYU ≤ 2 m and OwnCheck at conf 0.25 / 0.10, params/GFLOPs/latency, distance MAE per detector; pico-A r3 320 mAP50-95 0.166 vs YOLO26n 320 0.265 at 28 % of the GFLOPs; pico fails the D-30 rule (book/remote never found); D-30 open |
| `experiments/2026-11-10_distance_model/` | EXP-14 (M5): distance model (1,665-param correction of the pinhole prior) vs area rule and pinhole on NYU-Edge v1 test, YOLO26n boxes and OwnCheck v1; LOCO; C25–C27; D-29 draft |
| `experiments/2026-11-09_distance_data_v1/` | EXP-13 (M4): NYU-Edge v1 (D-26 applied; 22,897 instances, train/val/test 10,591/1,998/10,308) and OwnCheck v1 (28 placements) frozen with manifests; size table v2 |
| `experiments/2026-11-07_pico_a_training/` | EXP-12 pico-A (49 classes, from scratch, 414 K params): 90 epochs, 6.7 h; val2017-edge49 mAP50 0.153, mAP50-95 0.090 (still rising); per-class CSV, curves, data build report; run 2 (from run 1's best.pt, patience 30; mAP50-95 0.0998) in `run2_2026-11-07/`; run-3 design (board fit D-27, candidate sizes, run 2 at 320) in `run3_design_2026-11-09/`; **run 3** (candidate B, 320 px, 96.7 K images, 250 epochs from scratch: mAP50 0.267, mAP50-95 0.171, best pico-A) in `run3_2026-11-09/` |
| `experiments/2026-11-07_nyu_edge_dataset/` | NYU-Edge (M2, D-25): NYU Depth V2 labelled set → 25,077 instances with distance (673/122/654 images train/val/test), class mapping (user approved), size table for 24 of 49 classes; no instance closer than 0.72 m |
| `experiments/2026-11-07_owncheck/` | own-camera check (M3): `SETUP.md` (camera setup sheet), `PROTOCOL.md` (4 objects bottle/cup/book/remote × 7 distances 0.30–2.00 m + 5 empty); `README.md`: session S1 recorded 2026-11-09 (33/33 placements, deviations accepted by the user); labels follow |
| `paper/2026-10-27_draft_v1/` | phase-1 **paper draft v1** (IEEE LaTeX: `main.tex`, `references.bib`, `figures/`); README lists sources and open `[VERIFY]` items |
| `results/MANIFEST.md` | figure/table → script, inputs, caveats |
| `results/tables/` | tables 09–11 (EXP-08, EXP-09, EXP-10; 2026-10-27) (Markdown) |
| `results/scripts/` | `generate_offline_tables.py`, `generate_architecture_figure.py` (`--out` for check runs); `generate_paper_figures_v1.py` (figures for paper draft v1) |
| `figures/` | `fig_14_system_architecture.png` (phase-1 architecture, 300 dpi) |
| `baselines/README.md` | ASR and detector comparisons: settings, missing baselines |
| `references/` | `references.bib` (verify before use), reading notes |
| `paper_notes/` | `EXPLANATION.md` + `WORK.md` (phase-2 reasoning and plan, 2026-11-07), `outline.md` (phase-2 paper, 2026-11-14; phase-1 outline kept as `outline_phase1_2026-10-27.md`), `claims_and_limitations.md`, `todo.md`, `related_work_draft.md` (section 2 draft, 2026-10-27) |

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
| `PROJECT_AUDIT.md`, `IMPLEMENTATION_ROADMAP.md`, `STAGE_1_RESEARCH_AUDIT.md` (root) | `research/`, `research/paper_notes/`, `research/experiments/2026-09-16_asr_benchmark/` (all removed 2026-11-07, D-23) |

Related-work scan and novelty check (2026-11-12): `paper_notes/related_work_2026-11-12.md`.

Phase-2 code written 2026-11-14 (not yet run): run 4 (`module3_edge/edge_training/train_run4.py`, EXP-19), feature-aware distance head (`edge_distance/*feature*`, EXP-20, results → `experiments/2026-11-14_distance_head/`), edge assistant (M8), M9 tooling (`edge_pilot/`, results → `experiments/2026-11-14_end_to_end_edge/` and `2026-11-14_blindfolded_pilot/`), M10 scripts (`results/scripts/generate_phase2_*.py`, `check_numbers.py`). Mentor summary template: `paper_notes/MENTOR_SUMMARY_TEMPLATE.md`.
