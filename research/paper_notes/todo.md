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
- [x] Verify every entry in `../references/references.bib` and `../paper/2026-12_tinyreach_v2/references.bib` (2026-12-07: IEEEtran-compatible access dates, arXiv `howpublished`, and Ilse et al. 2025 ACDSA details completed).
- [x] Paper tables 09–15, provenance manifest (`results/PROVENANCE_2026-12-07.md`), and `check_numbers.py` `.tex` + `--check-ratios` verification (2026-12-07).
- [ ] Remaining user-only items before submission:
  - [ ] Fill `[M9 USER INPUT REQUIRED]` statements in `main.tex` (ethics/consent, CRediT author contributions, venue AI-use disclosure, license/checkpoint URL) and switch template from `conference` IEEEtran if submitting to a journal (`M8`).
  - [ ] (Hardware) Run exported `r4a_with_feat` + `feature_head` on physical Grove Vision AI V2 hardware to replace Vela estimates and measure M55 decode/NMS/pooling (`M1`).
  - [ ] (Volunteers / IRB) Run `EXP-18` blindfolded/BLV user pilot (`M2`) and expand multi-camera `<0.75 m` `OwnCheck` / noisy ASR corpora (`M3`, `M7`).
  - [ ] Upload `research/paper/2026-12_tinyreach_v2/` to Overleaf (`pdfLaTeX + BibTeX`) for final PDF build.

## Housekeeping
- [x] `_to_delete/` reviewed and removed (`f7c393b`).
- [x] `feature/offline-multilingual` merged into `main` (`3db5e20`).
- [x] `PROJECT_AUDIT.md` (2026-10-20 snapshot) removed in D-23 (at tag `v1-offline-laptop`); write a new dated audit for phase 2 before submission.
- [x] Make `evaluate_models.py` and `detection_trials.py` write dated result files instead of overwriting or appending to one file (2026-10-22).

## Phase 2 (TinyReach), status 2026-11-14
All code up to M10 is written and tested (module3 196 tests). Below: what only the user can run or decide. Commands: `../../module3_edge/README.md`; plan: `WORK.md`.

**Ready, waiting for the user**
- [x] Run 4a finished (`r4a_yolo26n_ft49_320`, 200/200 ep, best ep 197, val mAP50-95 0.2634 / mAP50 0.3853).
- [ ] (Optional future work) Run 4b distillation: stopped after epoch 1 (`~8 min/ep`, ~27 h full).
- [x] Evaluated finished 200-ep `r4a` across M6 + M7 (`256 x 320` int8 & Vela); **resolved D-30** (`r4a` + `EXP-20` feature head confirmed default edge accuracy config).
- [x] EXP-20: feature head trained + evaluated on BOTH `pico_r3` and 200-ep `r4a` (3 seeds), including real matched detector boxes (`nyu_test_pico`, `nyu_test_r4a`), `OwnCheck` (`3/3` seeds beat M5), int8 emulation, and Vela (`0.047 ms` pico, `0.061 ms` r4a; C30, C32–C33).
- [x] Author live check (`EXP-17`): completed 12 scripted sessions offline (`12/12` arrived & guidance OK, `target_conf = 0.15`, `table_15_sessions_exp17.md`, C34).
- [ ] (Future Work) `EXP-18` blindfolded volunteer pilot (requires ethics/IRB approval).

**Documentation & Paper (`2026-12-07`)**
- [x] Updated EXP-19/20/17 READMEs, `decisions.md`, `claims_and_limitations.md` (C31–C34), `related_work_2026-11-12.md`, `LOG.md`, `REPRODUCIBILITY.md`, `MANIFEST.md`.
- [x] Regenerated tables 12–15 (`check_numbers.py` 0 missing) and figures `fig_15–18, fig_20`.
- [x] Updated `MENTOR_SUMMARY_2026-12-07.md`, revised `research/paper/2026-12_tinyreach_v2/main.tex` + `references.bib`, and ran `rigor_checks.py` (`2026-12-07_rigor_verification`).
- [ ] Upload `research/paper/2026-12_tinyreach_v2/` to Overleaf (`pdfLaTeX + BibTeX`) after filling `M9` user statements.
