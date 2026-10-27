# To do before writing / submitting

Engineering milestones are in `IMPLEMENTATION_ROADMAP.md` (R1–R8). This list covers what the paper needs.

## Evidence gaps
- [ ] Clean detector evaluation on COCO val2017: fine-tuned vs stock, same 15 classes, plus FPS (R2; needs the val2017 download → ask first). **Needed before submission:** C4 can't be cited without it.
- [x] Re-measure inference speed with a saved script and log (C10): done 2026-10-23 in EXP-06 (8.07 / 8.89 ms).
- [x] COCO "bottle recall with a person present" (C11): dropped 2026-10-27 (no saved artifact); R2 replaces it.
- [x] A larger ASR test: done as EXP-08 (2026-10-27): 120 clips, 3 speakers, Hindi + English, offline Whisper vs Sarvam. Noise and more languages dropped by scope (D-18, D-19).
- [x] An offline end-to-end run: EXP-09 (2026-10-27), C19 passed.
- [ ] Watch lying on a table (0 % at 0.25 in EXP-06): test set first, then camera angle / threshold / visual prompt (roadmap R10, proposed; needs the user's go-ahead).
- [ ] A user study or at least scripted room trials: success rate and time to find (R7).
- [ ] Language hint vs auto detection (C23, limitation 13): decide whether the default `ASR_LANGUAGE=auto` stays, or whether a detected `ur` should select Hindi replies. Code change on a branch; ask the user.
- [ ] RefCOCO: the system doesn't use it. Either decide D-09 and recompute unique-expression statistics as a new dated table, or leave RefCOCO out of the paper (simplest).

## Writing
- [ ] Decide on the title / framing with the mentor — `outline.md` (proposal: offline multilingual object finder; not "grounding").
- [ ] Draft sections 3 (System) and 5.1/5.3 (EXP-08, EXP-09): their evidence is complete.
- [x] Architecture figure for the current system: `figures/fig_14_system_architecture.png` (2026-10-27, `results/scripts/generate_architecture_figure.py`); fig_01 kept as the Stage-1 record.
- [ ] Verify every entry in `../references/references.bib` (8 entries, all `VERIFY`); add related work (assistive apps, open-vocabulary detection, multilingual / Indic ASR) with reading notes in `../references/README.md`.
- [x] Corrected RefCOCO counts in `PAPER_RESULTS_DISCUSSION.md` (2026-10-27, note at the top of the file).
- [x] Paper tables 09–11 for EXP-08/09/10 (2026-10-27, `results/scripts/generate_offline_tables.py`, listed in `results/MANIFEST.md`).

## Housekeeping
- [x] `_to_delete/` reviewed and removed (`f7c393b`).
- [x] `feature/offline-multilingual` merged into `main` (`3db5e20`).
- [ ] `PROJECT_AUDIT.md` is a 2026-10-20 snapshot; write a new dated audit before submission instead of editing it.
- [x] Make `evaluate_models.py` and `detection_trials.py` write dated result files instead of overwriting or appending to one file (2026-10-22).
