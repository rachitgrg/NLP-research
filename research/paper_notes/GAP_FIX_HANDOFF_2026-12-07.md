# TinyReach Gap Remediation Handoff (`2026-12-07`)

This document summarizes every improvement implemented across the codebase, experiments, research records, and Overleaf manuscript (`research/paper/2026-12_tinyreach_v2/`) in response to the 15-item Gap Analysis workbook (`M1`–`M10`, `R1`–`R3`, `F1`–`F2`), along with verified check outputs and the remaining items that require physical hardware, volunteers/IRB, or author decisions.

---

## 1. Gap-by-Gap Status & Improvements Made

| ID | Severity | Status | What Was Fixed / Added | Remaining (User / Hardware / IRB) |
|---|---|---|---|---|
| **M1** | Critical | **Reframed + Analytical M55 Estimate** | Reframed Ethos-U55 results in `main.tex` as **compile-feasibility estimates** (`Shared_Sram` simulation only). Added explicit off-graph Cortex-M55 op and buffer accounting (`rigor_checks.py`): $640\times 480 \rightarrow 256\times 320$ bilinear letterbox ($\approx 9.2\times 10^5$ ops), `1,680 x 49 = 82,320` int8 logit threshold checks, `120.0 KiB` (`122,880 B`) stride-8/16 feature buffer, `12,288` integer adds per `10%`-frame box pool (`122,880` max), and `209` float standardizations. | Physical Grove Vision AI V2 (`HX6538`) silicon timings for NPU + Cortex-M55 firmware stages. |
| **M2** | Critical | **Reframed + Session Stack Split** | Removed `12/12` from the abstract headline and `EXP-18` from the Results subsection title in `main.tex`. Relabeled `EXP-17` as an **Offline End-to-End Desktop Integration Smoke Test**, explicitly qualifying single author tester, dim light, blurry webcam, and hand-approximated arrival distances. Added the exact per-session routing split in Table V: **6** `r4a` + feature distance, **1** `r4a` + area arrival (HI `cell phone`, no NYU size prior), **5** laptop `YOLOE-26s` open-vocab (`keys`, `watch`, EN `"cellphone"`). | Re-running `EXP-17` with tape-measured ground truth; running `EXP-18` blindfolded/BLV user pilot (needs IRB + volunteers). |
| **M3** | Critical | **New CPU Experiments + Reframing** | Ran `module3_edge/edge_distance/rigor_checks.py` (`rigor_verification_2026-12-07_203649.{json,md}`):<br>1. **Clustered 95% bootstrap CIs (`B = 2,000`):** Image-clustered on NYU (`n = 10,308`, `2,740`, `900`) and placement-clustered on `OwnCheck` frames (`n = 558`, `28` clusters). `EXP-20 r4a` lowers MAE vs `M5+g` by `-0.107` to `-0.119 m` (CI `[-0.139, -0.085]`) on NYU-49 and `-0.114` to `-0.137 m` (CI `[-0.165, -0.084]`) on matched `r4a` boxes; on `OwnCheck n = 28`, CIs are wide (`[-0.150, +0.017]` across seeds).<br>2. **3-seed `M5` & capacity-matched `M5`:** Standard `M5` (`1,665` params, 3 seeds) = `0.541–0.544 m` (NYU-49); capacity-matched `M5` (`17->63->63->1`, `5,230` params vs `5,265` for `EXP-20 r4a`, 3 seeds) = `0.543–0.552 m` (NYU-49), `0.488–0.506 m` (matched `r4a`), `0.473–0.560 m` (`OwnCheck`). Parameter count alone does not explain `EXP-20`'s NYU gain.<br>3. **`EXP-20 r4a` LOCO:** Held-out `EXP-20` beats `B2` on **16/16** unseen classes (including `tv`: `0.454 -> 0.357 m`, where `M5` lost at `0.732 m`).<br>4. **Neck class probe:** Linear probe on frozen 192-d `r4a` neck features classifies 49 NYU classes at **70.8%** top-1 (**92.5%** top-5 vs `24.2%` majority baseline) — explicitly reported in `main.tex` and `claims_and_limitations.md` Lim 18.<br>5. **Prior-driven reachability:** Explicitly stated in abstract, Method, Results, and Limitations that `<0.75 m` reach decisions (`Reach F1 = 0.571`) come from the `B2` pinhole guard. | Expanding multi-camera & close-range (`<0.75 m`) evaluation dataset beyond `OwnCheck v1` (`n = 28`). |
| **M4** | Major | **Reframed as Parity + Proportion Tests** | Reframed `r4a` vs stock `yolo26n` in `main.tex` as **49-class quantized parity** rather than superiority (`0.2410` vs `0.2395` int8 mAP50-95; `418/1,025 = 0.408` [CI `0.378, 0.438`] vs `408/1,025 = 0.398` [CI `0.369, 0.428`] on `NYU <= 2 m`, two-proportion `p = 0.652`; `881/2,740 = 0.322` vs `840/2,740 = 0.307` all-distance, `p = 0.233`). Explicitly disclosed single-seed (`seed = 0`) detector training and COCO-pretrained initialization. | Multi-seed `r4a` GPU detector runs (~21 h/seed on RTX 3050). |
| **M5** | Major | **Fixed Arithmetic + Upgraded Checker** | Fixed all mismatched figures in `main.tex`: separated all-distance match rate (`914/2,740 = 0.334` at `0.25`; `1,234/2,740 = 0.450` at `0.10`) from `NYU <= 2 m` rate (`0.426` / `0.544` out of `1,025`); clarified ep 197 (`0.3850`) vs ep 198 (`0.3853`); added `0.523` (unguarded `M5` NYU-49) to Table IV; corrected stem activation units (`250,880 B = 245.0 KiB`, `409,600 B = 400.0 KiB`) and SRAM budget (`2,432 KiB [2.375 MiB]`). Upgraded `research/results/scripts/check_numbers.py` to support `.tex` files and `--check-ratios`. | None. |
| **M6** | Major | **Formalized Definitions + Added Tabular Baselines** | Wrote out `B0`'s exact per-class log-linear OLS formula (`n >= 30`, `b_c <= 0`, shared fallback) and formally defined `NYU <= 2 m` detection rate (`conf >= 0.25`, greedy one-to-one `IoU >= 0.5`, `d <= 2.0 m`, `n = 1,025`). Added two 17-feature controls in `rigor_checks.py` and Table IV: **Ridge-17** (`alpha = 1.0`, `0.572 m` NYU-49, `0.537 m` matched, `0.593 m` `OwnCheck`) and **DirectMLP** (direct $\log d$ without pinhole anchor: `0.544 m` NYU-49, `0.490 m` matched, `0.442 m` `OwnCheck`). Explicitly explained `B0` (`0.656 m`) vs `M5 + guard` (`0.683 m`) vs `M5 no guard` (`0.580 m`) on NYU-all (`10,308`). | Optional learned-depth baseline (e.g., Depth Anything V2 — needs `OFFLINE_MODE=false` + `transformers`/weights download approval). |
| **M7** | Major | **Added Wilson CIs, McNemar `p_adj`, & Prompt Audit** | Added Wilson 95% CIs (`90.0% [79.9, 95.3]%` EN/HI, `[83.3, 94.2]%` overall vs Sarvam `95.8% [90.6, 98.2]%`) and exact McNemar p-values (`p = 0.016` raw, `p_adj = 0.094` Bonferroni $\times 6$) to Table I and prose. Audited `module1_audio/evaluation/multilingual/prompts.csv` against `EDGE_CLASSES`: 20 commands cover **10 of 49** closed-set classes (`backpack, book, bottle, bowl, cell phone, chair, cup, laptop, tv, umbrella`). Narrowed wording to quiet-room target extraction. | Recording additional speakers, noisy rooms, or full 49-class voice prompts. |
| **M8** | Major | **Academic Polish & Split Table III** | Trimmed abstract from ~390 to **246 words**; removed internal project IDs (`D-29`, `D-31`, `EXP-xx`, `S03`, filenames) from prose; moved 1-epoch `r4b` run to a footnote; split Table III into `(a) 49-Class Object Detectors` and `(b) Monocular Distance Heads` so mAP and metres never mix in one column. | Switching `\documentclass[conference]{IEEEtran}` if submitting to a journal with a different template; clarifying which author(s) ran tests. |
| **M9** | Major | **Scaffolded Declarations** | Added `Statements and Declarations` section to `main.tex` with `[M9 USER INPUT REQUIRED]` prompts for Ethics/Consent, CRediT Author Contributions, AI-Use Disclosure, and Code/Data/AGPL-3.0 notes. | User must fill in consent details, CRediT roles, target venue AI policy, and `LICENSE` / checkpoint release URL. |
| **M10** | Minor | **Fixed `references.bib` & `todo.md`** | Updated `references.bib` so `IEEEtran.bst` renders access dates (`[6]–[8]`, `faster-whisper`, `Sarvam`), arXiv `howpublished` strings (`2509.18672`, `2609.20330`, `2501.18444`, `2410.19336`, `2512.00086`), and verified 2025 ACDSA conference metadata + GitHub URL for `ilse_edgeyolodepth`. Cleaned resolved `VERIFY` items in `research/paper_notes/todo.md`. | None. |
| **R1** | Major | **Rewrote Root `README.md`** | Rewrote `README.md` for Phase 2 TinyReach (`module3_edge/`), resolving Sarvam contradictions (`D-23`), updating verified test counts (`74 / 212 / 210`), and removing the superseded Phase-1 `0.481` claim from results (`64/64` numbers verified via `check_numbers.py`). | None. |
| **R2** | Major | **Added `CITATION.cff` & Updated `REPRODUCIBILITY.md`** | Added `CITATION.cff` (with all 5 authors, keywords, and AGPL-3.0 / MIT dependency note) and updated `research/REPRODUCIBILITY.md` for completed `EXP-17`, `EXP-19`, `EXP-20`, and `rigor_checks.py`. | Choosing/adding root `LICENSE`, hosting gitignored `.pt`/`.tflite` weights externally (e.g., GitHub Release/Zenodo), and optional multi-seed detector GPU runs. |
| **R3** | Minor | **Noted / Kept `CLAUDE.md` Pending User Choice** | Left `CLAUDE.md` tracked (updated test count to `210`) so session rules stay active while Claude works; `__pycache__/` remains gitignored. | User decision on removing/untracking `CLAUDE.md` before public archive release. |
| **F1** | Major | **Created Canonical Provenance Manifest** | Created `research/results/scripts/generate_provenance_manifest.py` and generated `research/results/PROVENANCE_2026-12-07.{md,json}` mapping **30 canonical files** + SHA-256 digests and explicitly listing superseded same-day runs (`ep-180` pre-resume runs, `probe_2026-11-12/`, EXP-15 pre-merge files). | None. |
| **F2** | Minor | **Removed `0.481` from `README.md`** | Replaced contaminated Phase-1 `0.481` headline in `README.md` with clean `EXP-11` (`0.496 vs 0.444` on `val2017`) and Phase-2 results. | None. |

---

## 2. Files Added or Updated in This Pass

- **New scripts & tests:**
  - `module3_edge/edge_distance/rigor_checks.py`
  - `module3_edge/tests/test_rigor_checks.py`
  - `module3_edge/tests/test_phase2_reports.py` (added `.tex` & `ratio_warnings` tests)
  - `research/results/scripts/generate_provenance_manifest.py`
  - `research/results/scripts/check_numbers.py` (added `.tex`, comma-decimal `.md` parsing, `--check-ratios`)
- **New data/provenance records:**
  - `research/experiments/2026-12-07_rigor_verification/rigor_verification_2026-12-07_203649.{json,md}` + `README.md`
  - `research/results/PROVENANCE_2026-12-07.{md,json}`
- **Updated manuscript, repo docs & research logs:**
  - `research/paper/2026-12_tinyreach_v2/main.tex` & `references.bib`
  - `README.md`, `CITATION.cff`, `CLAUDE.md`
  - `research/LOG.md`, `research/README.md`, `research/REPRODUCIBILITY.md`, `research/results/MANIFEST.md`, `research/paper_notes/claims_and_limitations.md`, `research/paper_notes/todo.md`

---

## 3. Verified Checks (Run After Last Edit)

- **`check_numbers.py --check-ratios`:** `exit 0`
  - `research/paper/2026-12_tinyreach_v2/main.tex`: **806** numbers checked, **0** missing, **0** ratio warnings.
  - `README.md`: **64** numbers checked, **0** missing.
  - `research/paper_notes/MENTOR_SUMMARY_2026-12-07.md`: **61** numbers checked, **0** missing.
- **LaTeX / BibTeX / Figures integrity:** `41` citation keys verified against `references.bib` (`0` missing), `0` missing `\ref` labels, `5/5` figures present in `research/paper/2026-12_tinyreach_v2/figures/` (PDF build not run locally because `pdflatex`/`bibtex` are not installed; compile on Overleaf).
- **Unit tests (`pytest`):**
  - `module1_audio/tests`: **74 passed** (8.97 s)
  - `module2_vision/tests`: **212 passed** (6.74 s)
  - `module3_edge/tests`: **210 passed** (12.76 s)

---

## 4. Next Steps for Claude / User Before Final Submission

1. **Fill `[M9 USER INPUT REQUIRED]` in `main.tex`** (speaker/tester consent, CRediT author roles for all 5 authors, target venue AI-use disclosure, license/checkpoint URL) and set the target journal's `\documentclass` if not using `IEEEtran` conference style (`M8`).
2. **Decide release hygiene (`R2`, `R3`):** add `LICENSE` (accounting for Ultralytics AGPL-3.0), optionally upload `.pt`/`.tflite` checkpoints to GitHub Releases/Zenodo, and decide whether to untrack `CLAUDE.md`.
3. **Optional hardware/human work (only if available before submission):** physical Grove Vision AI V2 board timings (`M1`), tape-measured `EXP-17` / expanded `OwnCheck` (`M2`, `M3`), learned-depth baseline (`M6`), or IRB-approved `EXP-18` blindfolded pilot (`M2`).
4. **Update spreadsheet Status column** (`Gap Table` sheet) once remaining user decisions are filled, then compile `research/paper/2026-12_tinyreach_v2/` on Overleaf (`pdfLaTeX + BibTeX`).
