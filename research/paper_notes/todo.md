# To do before writing / submitting

Phase-1 paper to-dos first; phase 2 at the end. Phase-2 milestones are in `WORK.md` (M0–M10); the old `IMPLEMENTATION_ROADMAP.md` (R1–R10) is at tag `v1-offline-laptop`.

## Evidence gaps
- [x] Clean detector evaluation on COCO val2017 (R2): EXP-11, 2026-10-27, C24. Stock beats fine-tuned on all 15 classes.
- [ ] **After the 2026-10-28 evaluation:** switch the app to stock `yolov8n.pt` (D-05 update; 80 classes changes the supported targets and the closed-set/open-vocabulary split), on a branch; re-run a short desk check (EXP-09 scenarios) before the paper uses it.
- [x] Re-measure inference speed with a saved script and log (C10): done 2026-10-23 in EXP-06 (8.07 / 8.89 ms).
- [x] COCO "bottle recall with a person present" (C11): dropped 2026-10-27 (no saved artifact); R2 replaces it.
- [x] A larger ASR test: done as EXP-08 (2026-10-27): 120 clips, 3 speakers, Hindi + English, offline Whisper vs Sarvam. Noise and more languages dropped by scope (D-18, D-19).
- [x] An offline end-to-end run: EXP-09 (2026-10-27), C19 passed.
- [ ] Watch lying on a table (0 % at 0.25 in EXP-06): test set first, then camera angle / threshold / visual prompt (roadmap R10, proposed; needs the user's go-ahead).
- [ ] A user study or at least scripted room trials: success rate and time to find (R7).
- [x] Language hint vs auto detection (C23): a detected `ur` now selects Hindi replies (D-21, 2026-10-27, branch `paper/prep`). Pending: one desk check in auto mode (speak Hindi, expect Hindi replies).
- [ ] RefCOCO: the system doesn't use it. Either decide D-09 and recompute unique-expression statistics as a new dated table, or leave RefCOCO out of the paper (simplest).

## Writing
- [ ] Decide on the title / framing with the mentor — `outline.md` (proposal: offline multilingual object finder; not "grounding").
- [x] Full first draft: `../paper/2026-10-27_draft_v1/` (2026-10-27).
- [x] Current architecture figure: `../paper/2026-10-27_draft_v1/figures/fig01_system_architecture.png` (fig_01 itself left as the Stage-1 record).
- [ ] Compile the draft on Overleaf and fix layout (not compiled yet).
- [ ] Resolve the `[VERIFY: …]` items listed in `../paper/2026-10-27_draft_v1/README.md` (Lookout Find mode, acknowledgement, venue/page limit).
- [ ] Verify the `[memory]` entries in `../paper/2026-10-27_draft_v1/references.bib` (9 of 30 were checked on 2026-10-27).
- [ ] Draft sections 3 (System) and 5.1/5.3 (EXP-08, EXP-09): their evidence is complete.
- [x] Architecture figure for the current system: `figures/fig_14_system_architecture.png` (2026-10-27, `results/scripts/generate_architecture_figure.py`); fig_01 kept as the Stage-1 record.
- [x] Verify every entry in `../references/references.bib` (2026-10-27: 8 checked and corrected; YOLOE, YOLO-World, YOLO26, faster-whisper added).
- [x] Related work: first draft `related_work_draft.md` (2026-10-27) with 14 new references and reading notes (abstract level).
- [ ] Related work: fix the 7 `VERIFY` fields in `references.bib`; read NaviSense and AIDEN in full (on-device? languages?) before using the comparison table.
- [x] Corrected RefCOCO counts in `PAPER_RESULTS_DISCUSSION.md` (2026-10-27; file removed in D-23, at tag `v1-offline-laptop`).
- [x] Paper tables 09–11 for EXP-08/09/10 (2026-10-27, `results/scripts/generate_offline_tables.py`, listed in `results/MANIFEST.md`).

## Housekeeping
- [x] `_to_delete/` reviewed and removed (`f7c393b`).
- [x] `feature/offline-multilingual` merged into `main` (`3db5e20`).
- [x] `PROJECT_AUDIT.md` (2026-10-20 snapshot) removed in D-23 (at tag `v1-offline-laptop`); write a new dated audit for phase 2 before submission.
- [x] Make `evaluate_models.py` and `detection_trials.py` write dated result files instead of overwriting or appending to one file (2026-10-22).

## Phase 2 (TinyReach), status 2026-11-14
All code up to M10 is written and tested (module3 196 tests). Below: what only the user can run or decide. Commands: `../../module3_edge/README.md`; plan: `WORK.md`.

**Ready, waiting for the user**
- [ ] Run 4a: `train_run4.py finetune --epochs 200 --patience 50 --no-pin-memory` (≤ 21 h, patience may stop it earlier; timing test passed, EXP-19).
- [ ] Run 4b: `train_run4.py distill --teacher <4a best.pt> --no-pin-memory` (after 4a).
- [ ] Evaluate 4a/4b with the M6 scripts and the M7 board path; **decide D-30** (default edge detector).
- [x] EXP-20: feature head trained + evaluated on the pico-A r3 cache (2026-11-14, 3 seeds, C30).
- [ ] EXP-20: int8 export with feature outputs + Vela (`.venv-chip`); rebuild cache + retrain if D-30 picks the run-4 detector.
- [ ] M8 live check: `edge_assistant.py --profile edge --target bottle --no-obstacles`, confirm direction + distance clips by ear (clips en + hi rendered 2026-11-14).
- [ ] EXP-17: 12 scripted sessions, network off (`experiments/2026-11-14_end_to_end_edge/`).
- [ ] EXP-18: ask the institute about ethics approval; room, table, 4–6 volunteers, helper; then the pilot (`experiments/2026-11-14_blindfolded_pilot/`).

**After the runs (Claude can do)**
- [ ] Fill the EXP-17–20 READMEs; new claims C30+ only from result files; finalise D-29 and D-30.
- [ ] Regenerate tables 12–16 and fig_15–20 into `results/`, update `MANIFEST.md`.
- [ ] Mentor summary from `MENTOR_SUMMARY_TEMPLATE.md`; check every number with `check_numbers.py`.
- [ ] Rewrite the root `README.md` for phase 2; merge to `main` only after asking.
- [ ] Read the related-work papers in full (`related_work_2026-11-12.md` §6) before claiming novelty.
- [ ] New dated project audit for phase 2 (see Housekeeping).
