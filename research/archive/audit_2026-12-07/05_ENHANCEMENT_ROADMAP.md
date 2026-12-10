# Scientific & Engineering Enhancement Roadmap (`TinyReach`)

**Purpose:** Prioritized post-audit upgrades to elevate `TinyReach` from a strong prototyping/workshop paper into a definitive flagship conference/journal publication (`ASSETS`, `CHI`, `ICRA`, `IEEE TNSRE`, or `EMNLP/ACL` system track).

---

## Tier 1 — High-Impact Technical Rigor (Addresses Anticipated Reviewer Requests)

### 1. End-to-End Single-Pass Exported Feature + Detector Runtime (`ISS-10`)
- **Motivation:** Eliminates the `PyTorch fp32` double-pass mismatch in `edge_runtime` (`DetectorFeatures`) so live camera benchmarking matches `fig_20` and Vela's `112.8 ms` `with_feat` exported ONNX/TFLite graph bit-for-bit.
- **Concrete Work:** Extend `module3_edge/edge_export/raw_export.py` to slice `(raw_levels + stride_8 + stride_16)` outputs in one TFLite/ORT session, crop RoI boxes with `2026-12-07_r4a_ep200_fh` int8 head inside `edge_runtime/distance_estimator.py`, and remove the `--export-dir` + `--distance-model feature` exclusion check.

### 2. Dense Monocular Depth Lightweight Baseline Comparison
- **Motivation:** Strengthens experimental fairness (`Section III-A / VI` limitation): currently `EXP-20` is compared against geometric MLPs (`M5`, cap-matched `M5`), `DirectMLP`, and `Ridge-17`, not a compact dense depth network or frozen smartphone foundation crop.
- **Concrete Work:** Evaluate box-masked median depth from `uPyD-Net` / `FastDepth` / MCU-cropped `Depth-Anything-V2-Small` (plus parameter/Vela latency budget comparison) on `NYU-Edge v1` and `OwnCheck v1` under identical `nyu_test_49` and `nyu_test_r4a` rows.

### 3. `edge49`-Unified Outline Prior Ablation (`ISS-11`)
- **Motivation:** Resolves the subtle `rows.py:96-103` asymmetry where `nyu_test_49` oracle rows query `name_space="nyu"` fine-grained size priors (`books`, `wine bottle`) while `nyu_test_r4a` and `OwnCheck` query `name_space="edge49"`.
- **Concrete Work:** Re-score `NYU-Edge v1` oracle outline test rows under `name_space="edge49"` as a clean supplementary table alongside LOCO without canonical NYU physical-size oracle leakage (e.g., category-mean or detector-predicted size prior only).

---

## Tier 2 — Generalization & Multi-Seed / Multi-Environment Validation (`ISS-14`)

### 4. Multi-Seed Detector Training & Teacher-Student Distillation (`Run 4b`)
- **Motivation:** Currently distance MLPs/heads span 3 seeds (`0, 1, 2`), while `pico_r3` and `r4a` detectors rely on `seed=0` only and achieve modest `0.378` mAP50 / `0.258` mAP50-95 on `val2017-49`.
- **Concrete Work:**
  - Train `3` detector seeds for `r4a` to bound detector variance (`NYU <= 2 m` recall and `mAP50-95`).
  - Test `Run 4b` (`yolo26n_640` teacher -> `r4a` `256x320` logit/feature distillation + `conf=0.15` operating point study with precision–recall trade-off curves) to recover small-object recall beyond `42.6%` (`conf=0.25`).

### 5. Multi-Camera, Close-Range (`< 0.75 m`) & Noisy Indoor Datasets
- **Motivation:** `OwnCheck v1` only contains `n=28` placements (`4` categories, `1` room, `1` webcam) and near-field arrival (`< 0.75 m`) is unlearned `B2` geometry (`Reach F1 = 0.571`).
- **Concrete Work:**
  - Collect a multi-room, multi-camera (`3+` webcams/phones with diverse focal lengths & mounting heights) near-field (`0.15 m–2.5 m`) benchmark synchronized with LiDAR/RGB-D sensor tape truth (`N >= 200` placements).
  - Include lying/tilted/partially occluded targets to evaluate failure modes systematically and train/calibrate close-range stopping confidence thresholds.

---

## Tier 3 — Bilingual Speech & Multimodal Accessibility Upgrades

### 6. Realistic Noisy / Code-Switched / Open-Target `EXP-08` Expansion
- **Motivation:** Current `EXP-08` evaluates `n=120` quiet-room recordings across `3` speakers and `10/49` closed-set classes (`90.0%` EN/HI target match). Real homes include TV background noise, fan noise, Hinglish code-mixing, and all `49` indoor targets.
- **Concrete Work:** Record noisy/reverberant indoor utterances (annotated by SNR band and speaker demographics) across all `49` `EDGE_CLASSES`, evaluate `whisper-small` vs `large-v3` latency–accuracy Pareto under noise, and consider an on-chip keyword/wake-word front end on HX6538 M55 to decouple laptop GPU dependence for common top-15 queries.

### 7. Optional Visual Attribute Verification & Non-Intrusive Feedback (`D-08`, Accessibility)
- **Motivation:** Attributes (`color`, `size`, `position`) extracted by `query_parser.py` are currently discarded (`D-08`), and continuous WAV speech can mask ambient cues needed by cane/guide-dog users.
- **Concrete Work:**
  - Add optional lightweight post-detection attribute re-ranking (e.g., color histogram / spatial left-right filter matching parsed `"left"` / `"red"` qualifiers when multiple candidate detections of the same class appear).
  - Pair/toggle spoken WAV prompts with spatial earcons or BLE wrist/cane haptic pulses (`marquezcarpintero2026aiden`, `sridhar2025navisense`) for close-range arrival without masking environmental sound.
