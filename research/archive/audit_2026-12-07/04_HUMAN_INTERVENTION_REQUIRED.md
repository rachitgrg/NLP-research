# Human Intervention & Pre-Submission Checklist

**Project:** `TinyReach` (`d:\NLP-Research`)  
**Generated:** 2026-12-07 (Post-Remediation)

Items listed here correspond to **Category B/C** gaps that cannot and must not be resolved autonomously because they require **authorial disclosures, external compilation tools, physical microcontroller hardware, external ethics approval (IRB), or long-horizon GPU/data collection**.

---

## Priority 1 — Immediate Pre-Submission Blockers (Required Before Submitting Paper PDF)

### 1. Complete `[M9 USER INPUT REQUIRED]` Disclosures in `main.tex` (`ISS-07`)
- **File & Lines:** `research/paper/2026-12_tinyreach_v2/main.tex:398-406`
- **Action Needed:** Replace all four italic placeholders cleanly:
  1. **Ethics & Consent (`line 400`):** Confirm exact verbal/written consent terms for the `3` non-BLV `EXP-08` voice speakers, confirm single-author collection/test attribution for `OwnCheck v1` and `EXP-17`, and confirm IRB deferral status for `EXP-18`.
  2. **Author Contributions / CRediT (`line 402`):** Fill exact CRediT roles (e.g., Conceptualization, Methodology, Software, Validation, Writing) and co-author/mentor contributions.
  3. **AI-Assisted Development Disclosure (`line 404`):** State exact policy-compliant scope of any LLM/coding-assistant usage for software scaffolding, auditing, and copy editing under target venue rules (IEEE / ACM / CHI).
  4. **Code, Checkpoint & Data Availability URL (`line 406`):** Publish/tag repository release + weights archive (Zenodo / OSF / GitHub Release) and replace `\emph{[Add external repository/archive URL...]}` so `r4a` (`2,384,391` params), `pico_r3`, and `EXP-20` feature heads are externally reproducible without re-running `~20 h` GPU training.

### 2. Compile & Visually Inspect Manuscript on Overleaf (`ISS-07`)
- **Environment Gap:** Neither `pdflatex`, `xelatex`, nor `bibtex` is installed on this Windows machine. Structural automated validation confirmed balanced braces, `0` duplicate keys, and `41/41` matching citations, **but visual PDF layout is unverified**.
- **Action Needed:**
  1. Upload `research/paper/2026-12_tinyreach_v2/` (`main.tex`, `references.bib`, `figures/*.png`) to Overleaf (`pdfLaTeX` + `BibTeX` + `IEEEtran`).
  2. Verify zero LaTeX compilation errors or undefined citations (`[?]`), and confirm no overfull `\hbox` / illegible shrinking inside wide two-column tables (`tab:detectors`, `tab:chipfit`, `tab:distance`).
  3. Inspect rendered PDF figures (`fig_15..fig_18, fig_20`) at print zoom to verify axis text clarity.
  4. Re-verify live accessibility of all web/product `urldate` entries in `references.bib` (citations #6, #24, #25, #39–#41) prior to camera-ready upload.

---

## Priority 2 — Physical Edge Hardware & Runtime Architecture Parity (`ISS-06`, `ISS-10`)

### 3. Acquire Physical Grove Vision AI V2 (`Himax HX6538`) & Measure Silicon Performance (`ISS-06`)
- **Current Gap:** All NPU numbers (`53.5 ms` `pico_r3`, `112.9 ms` `r4a`, `0.061 ms` feature head, `1,121.8 KiB` peak SRAM, `0 CPU ops`) derive from Arm Vela `5.2.0` compiler estimation and PC `ai_edge_litert` int8 emulation; `64`-MAC / `2,432 KiB` SRAM device limits rely on `himax_vela.ini` and Seeed documentation rather than primary Himax silicon datasheets.
- **Action Needed:**
  1. Obtain official Himax HX6538 WiseEye2 silicon specification sheet and flash `2026-12-07_r4a_ep200_with_feat` + `2026-12-07_r4a_ep200_fh` to a physical Grove Vision AI V2 board with camera sensor.
  2. Measure and log wall-clock latency, peak arena SRAM usage, flash layout, and power draw on bare-metal Cortex-M55 + Ethos-U55 for **both** NPU execution and off-graph M55 stages (`640x480 -> 256x320` bilinear letterbox, `82,320` logit checks, NMS, `120.0 KiB` stride-8/16 box mean-pooling, `209`-dim float standardization).
  3. Update paper claims cleanly once empirical board telemetry is collected (or keep current "compile-time simulation" framing until then).

### 4. Wire Single-Pass Exported Inference into Live Desktop `edge_runtime` (`ISS-10`)
- **Current Gap:** `module3_edge/edge_runtime/distance_estimator.py:94-119` (`FeatureDistance`) runs PyTorch `fp32` via a second forward pass (`DetectorFeatures`), and `edge_assistant.py:166-168` exits with an error if `--distance-model feature` is combined with `--export-dir`.
- **Action Needed:** Expose multi-output `int8` inference (`detection + p3/p4 neck feature maps` from `2026-12-07_r4a_ep200_with_feat`) through `raw_export.py` and `edge_runtime` so live desktop tests execute the exact quantized single-pass pipeline compiled for Vela rather than dual PyTorch `fp32` passes.

---

## Priority 3 — Human Study & Extended Empirical Generalization (`ISS-14`)

### 5. IRB Approval & `EXP-18` Blindfolded / BLV Participant Pilot
- **Current Gap:** All end-to-end trials (`EXP-17`, `n=12` scripted sessions) were self-executed by a sighted operator with hand-approximated arrival distances (`observations.csv`).
- **Action Needed:**
  1. Secure institutional IRB/ethics clearance and execute the pre-registered `6`-participant protocol (`module3_edge/edge_pilot/make_sheets.py`, randomized Latin-square targets/languages) under trained orientation-and-mobility safety supervision.
  2. Replace hand-approximated arrival stopping checks with tape-measured physical distances from optical center to object surface, and log qualitative workload / spatial-hearing disruption feedback.

### 6. Clean Up Optional Local `.venv` Leftovers (`ISS-15`, Optional)
- Local `.venv` retains unused packages (`sarvamai==0.1.32`, `clip==1.0`) removed in `D-23`, and intentionally excludes `pandas`/`scikit-learn` (only needed if re-running legacy Phase-1 `module2_vision/training/train.py`). Consider testing reproducibility inside a clean fresh virtualenv strictly from `requirements.txt` before tagging a release.
