# GPU Future Work Roadmap (`RTX A1000 8 GB` & `A100-40GB` Cluster)

Generated after completing the post-review rigor experiments (`2026-12-11`) and revising [research/paper/main.tex](research/paper/main.tex).  
This document lists **all remaining GPU-dependent research and engineering work** needed to lift TinyReach from the current manuscript revision to top-venue acceptance (per [review.md](review.md)).

---

## 1. Current GPU Baseline Status (Completed on `RTX A1000 8 GB`)

All experiments runnable within a single-hour budget **without** transferring the `14.34 GB` full COCO training split (`yolo_coco2017train_edge49`, 96,662 images) have already been executed and logged in [research/experiments/2026-12-11_post_review_rigor/](research/experiments/2026-12-11_post_review_rigor/):

- **`C1` True end-to-end `int8` detector -> distance head:** Evaluated `r4a --with-features` on `val2017-edge49` (`0.2504 -> 0.2410` mAP50-95), `NYU <= 2m` (`0.425 -> 0.408`), `OwnCheck` (`0.434 -> 0.386`), plus 3-seed `int8`-trained `EXP-20` and 3-seed mixed `onnx_fp32/tflite_fp32 + tflite_int8` (`0.10` Gaussian jitter) `EXP-20` (`2026-12-12_base_r4a_mix3`: `0.4417 ± 0.0041 m` NYU-49 `tflite_int8`, `0.4922 ± 0.0255 m` OwnCheck `tflite_int8` vs `0.4356 ± 0.0292 m` `tflite_fp32`).
- **`C3 / M4` Canonical `edge49` & `256x320` `int8` distance rigor checks:** Completed 3-seed `DirectMLP`, `DirectMLP+neck`, `16-feat (no_conf)` ablations, linear neck-feature class probe (`70.8%` top-1), and known/blind-prior `LOCO` (`16/16`).
- **`C3` Monocular depth baselines:** Evaluated `Depth Anything V2 Metric Indoor Small/Base` and distilled/trained `MicroPyDNet` (216,604 params, `tflite_fp32`/`tflite_int8` + Arm Vela 5.2.0 compile: `64.20 ms`, `1,641.4 KiB` SRAM).
- **`C3 / M3` Speech & noise sweeps:** Benchmarked `faster-whisper` (`small+hint`, `large-v3`, `large-v3+hint`), `vasista22/whisper-hindi-small`, and 3-fold LOSO CPU `whisper-tiny` keyword-SLU across `clean`, `15`, `10`, and `5 dB` SNR + speakers `S01..S03`.

**Why the remaining tasks need longer GPU sessions:** They train backbones on the full 96,662-image COCO corpus (`~14.34 GB` disk), fine-tune speech models with acoustic augmentation, or collect/retrain on new RGB-D data.

---

## 2. Prioritized GPU Work Queue

### P0 — Quantization-Aware Training (QAT) for `r4a` Detector & Cross-Camera Int8 Recovery
**Addresses:** [review.md](review.md) **`C1`**, **`M1`**, Priority Fix Plan (`r4a` int8 `OwnCheck` regression & residual neck drift).

- **Current gap observed:**
  1. `r4a` `tflite_int8` collapses cross-camera on `OwnCheck` frames (**`0.386`**, `12/28` placements — missing all `7/7 book` and `7/7 remote` placements) vs. stock `yolo26n` `tflite_int8` (`0.475`).
  2. Post-training quantization (PTQ) noise in `feat_p3`/`feat_p4` degrades `fp32`-trained `EXP-20` on `OwnCheck` (`0.422 -> 0.4892 m`, `+15.8%`). Mixed `fp32+int8` noisy head training improves this to `0.4726 m` (`0.4384 m` NYU-49), leaving an unresolved `~0.05 m` cross-camera gap (`0.4233 m -> 0.4726 m`).
- **GPU work required:**
  - Add QAT (fake-quantize modules or range/activation clamping on backbone + `feat_p3`/`feat_p4` neck taps) starting from `r4a_yolo26n_ft49_320/weights/best.pt` on `yolo_coco2017train_edge49` (`15-30 epochs`, `imgsz=320`), keeping COCO + camera-blur/exposure augmentations.
  - Export QAT `r4a` via `module3_edge/edge_export/export_models.py --r4a <qat_best.pt> --with-features`.
  - Rebuild `tflite_int8` neck feature cache (`module3_edge/edge_distance/build_feature_cache.py --board-variant tflite_int8`), retrain 3-seed `EXP-20` (`train_feature_head.py`), and re-run `evaluate_detectors.py`, `detection_distance.py`, and `distance_int8.py`.
- **Target metrics / done condition:** Eliminate `r4a` `OwnCheck` int8 regression (match/beat `fp32` `0.434` and stock int8 `0.475`) and bring end-to-end `EXP-20` int8 `OwnCheck` MAE back within `<= 0.01 m` of `fp32`.
- **2026-12-12 Prototype Run (`r4a_qat_320_2026-12-12`, RTX 3050, 20 ep, `4.97 h`) — Mixed Results (`research/experiments/2026-12-12_r4a_qat/`):**
  - `OwnCheck` int8 recovered sharply (`0.386 -> 0.455`, `-1.1 pp` vs `fp32` `0.466`, `13/28` placements) and OwnCheck e2e `int8` MAE improved (`0.4892 -> 0.4655 m` vs `tflite_fp32` `0.4315 m`).
  - However, clean `val2017-edge49` `mAP50-95` dropped (`0.2504/0.2410 -> 0.2218/0.2063`) and `NYU <= 2m` dropped (`0.425/0.408 -> 0.380/0.367`) because `attach_qat` hooked shared `nn.SiLU` instances (`3` instances across `126` Conv2d layers) with `AdamW lr0=5e-4`. **A1000 v2 fix (code ready in `train_qat.py`):** fixed `attach_qat` to hook unique `Conv` blocks (`114` instances) + `--neck-only-act`, lowered default `--lr0 1e-4`, keep camera augmentations, and retrain 3-seed `mix+noise` `EXP-20`.
- **Compute estimate:** `15-30` epochs at `320 px` (`batch=32-64`): **~3–6 hours** on `RTX A1000 8 GB`, **~1–2 hours** on `A100-40GB`.

---

### P1 — Multi-Seed `r4a` & `pico_r3` Training (3 Uninterrupted Seeds)
**Addresses:** [review.md](review.md) **`Minor 2`** & **`Soundness`** (single-seed `seed=0` detector runs + `r4a` resumed across commits `c6b994b -> a25aeba`).

- **Current gap observed:** Tables 2 and 3 report single `seed=0` runs for both `r4a` and `pico_r3`.
- **GPU work required:**
  - Run `seeds = 1, 2` uninterrupted on a single pinned commit via:
    - `module3_edge/edge_training/train_run4.py finetune --epochs 200 --imgsz 320 --batch 64 --patience 50 --seed <1|2>`
    - `module3_edge/edge_training/train_pico.py --config pico_a_r3 --train-set coco2017train --imgsz 320 --epochs 200 --patience 50` (add/verify `--seed` propagation if running multiple scratch seeds)
  - Run `evaluate_detectors.py`, `detection_distance.py`, and `chip_fit_report.py` on all 3 seeds to report mean $\pm$ std / CI on `val2017-edge49`, `NYU <= 2m`, and `OwnCheck`.
- **Compute estimate:** Full `200`-epoch training (`96,662` images, `320 px`): **~19–22 hours per seed** for `r4a` and **~14–17 hours per seed** for `pico_r3` on `RTX A1000 8 GB` (use `--no-pin-memory` if CUDA mapping errors occur per `train_run4.py:33`, and `batch=32` if 8 GB VRAM is tight), or **~3–5 hours per seed** on `A100-40GB` (`batch=128`).

---

### P2 — Run 4b Teacher–Student Neck Distillation (`r4a` -> `pico_r3`)
**Addresses:** `main.tex` Section 5.2 footnote (`~27 h` projected time stopped after epoch 1 at `483.6 s/ep` on RTX 3050).

- **Current gap observed:** `pico_r3` compiles in **half the SRAM (`641.4 KiB`)** and **half the latency (`53.5 ms`)** of `r4a`, giving huge headroom under the `2,432 KiB` HX6538 shared SRAM budget — but scratch training reaches only `0.1469` int8 mAP50-95 and `0.227` `OwnCheck`.
- **GPU work required:**
  - Run `module3_edge/edge_training/train_run4.py distill --teacher <r4a/best.pt> --student pico_a_r3 --epochs 200 --patience 50 --imgsz 320` (for seeds `0, 1, 2`).
  - Export distilled `pico_r3 --with-features`, retrain `EXP-20` on distilled `pico_r3` neck maps, and evaluate whether `pico_r3` closes the gap to `yolo26n` while keeping full-SoC concurrency well inside `2,432 KiB` SRAM.
- **Compute estimate:** Heavy (`2x` forward passes — frozen `r4a` teacher + `pico_r3` student): **best suited for `A100-40GB`** (`~6–10 hours`), or chunked multi-day `--resume` on `RTX A1000`.

---

### P3 — Close-Range ($< 0.75\text{\,m}$) & Multi-Pose Distance / Detector Fine-Tuning
**Addresses:** [review.md](review.md) **`M2`**, **`C3`** (NYU Depth V2 has zero instances `< 0.720 m`; `< 0.75 m` guard gives `0.500` Reach Recall, missing flat `book` at `0.30-0.50 m` and misfiring on upright `remote` at `0.75-2.00 m`).

- **GPU work required (paired with new RGB-D capture):**
  - After collecting multi-room, multi-user calibrated RGB-D frames in `[0.20, 2.50] m` covering both near-field (`< 0.75 m`) and pose variations (flat vs. upright `book`/`remote`/`bottle`/`cup`/`cell phone` + diverse `edge49` classes), fine-tune `r4a` on close-range/pose-augmented samples (or train multi-camera YOLO26n + `DirectMLP+neck` / `EXP-20` end-to-end without relying on a brittle `< 0.75 m` pinhole override).
  - Re-extract neck caches (`build_feature_cache.py`) and retrain `EXP-20` so near-field arrival is learned from real `< 0.75 m` visual+metric cues rather than `B2` priors.
- **Compute estimate:** **~1–3 hours** on `RTX A1000 8 GB` once RGB-D clips are captured.

---

### P4 — Multilingual Indic / Noisy Hindi-English ASR Fine-Tuning
**Addresses:** [review.md](review.md) **`C3`**, **`M3`** (`vasista22/whisper-hindi-small` scored `70.0%` HI vs. `large-v3+hint` `90.0%` at `0.63 s` GPU / `7.48 s` CPU; `5 dB` SNR drops `large-v3+hint` to `85.8%`; prompts only cover `10/49` closed classes).

- **GPU work required:**
  - Record an expanded multi-speaker noise-diverse corpus covering all **49/49** `EDGE_CLASSES` in **pure Hindi** (Devanagari/non-Hinglish object nouns, not English nouns inside Hindi sentences) as well as noisy indoor environments (`cafeteria`/`fan`/`TV` noise).
  - LoRA / full-model fine-tune `whisper-small` / `whisper-base` or `IndicWhisper` on `IndicVoices`/`Vistaar` + target indoor command phrasing (or train a lightweight streaming conformer/keyword-SLU intent+object head so offline speech does **not** require a `1.5B`-param `large-v3` model on a GPU).
  - Re-benchmark with `module1_audio/evaluation/asr_slu_baselines.py` across clean/noisy SNRs and unseen speakers (`S01..SN`).
- **Compute estimate:** **~2–6 hours** on `RTX A1000 8 GB` (`fp16` / LoRA on `whisper-small` fits comfortably in `8 GB` VRAM).

---

### P5 (COMPLETED `2026-12-12`, RTX A1000) — Shared-Backbone Dense Depth vs. Pooled Neck-Head Co-Design
**Addresses:** Exploring whether adding a tiny multi-scale dense depth decoder head directly onto `r4a`'s frozen backbone (`<= 20 ms`, shared encoder arena) can outperform `EXP-20`'s pooled `192-d` vector without `MicroPyDNet`'s standalone `1,641.4 KiB` SRAM penalty (`2,763.2 KiB` total).

- **Implemented & evaluated (`module3_edge/edge_bench/shared_depth_head.py`, `2026-12-12_p5_shared_depth`):**
  - `SharedNeckDepthHead` (`44,641` params) distilled on `NYU-Edge v1` train boxes + `Depth Anything V2 Small` pseudo-depth maps (`0` test leakage).
  - **Vela `5.2.0` (`int8`):** Head-only `17.44 ms`, `804.4 KiB` SRAM, `51.0 KiB` Flash (`36` NPU / `0` CPU ops); unified joint `r4a + SharedNeckDepth` graph compiles in **`1,121.84 KiB` SRAM (`0.00 KiB` extra SRAM over `r4a`)**, **`130.10 ms`** (`1,303` NPU / `0` CPU ops).
  - **Accuracy (`SharedNeckDepth_tflite_int8` e2e, 3 seeds):** `nyu_test_49_edge49` **`0.396 ± 0.009 m`** full / **`0.393 ± 0.005 m`** center-50 (beating `MicroPyDNet` `0.650 m`, `Depth Anything V2 Small` `0.567 m`, and `EXP-20` `0.442 m`), `nyu_test_r4a_det` (`n=881`) **`0.377 ± 0.016 m`** full / **`0.341 ± 0.011 m`** center-50, and **`0.827 ± 0.088 m`** full / **`0.776 ± 0.130 m`** center-50 (`0.000` Reach Recall) cross-camera on `OwnCheck` (`0.765 ± 0.135 m` frames) vs. `EXP-20`'s `0.466–0.495 m` — confirming explicit pinhole/class-size priors remain essential for cross-camera generalization.

---

## 3. Total Estimated Time If Including All Remaining GPU Work

Because `RTX A1000 8 GB` is a `50 W` Ampere workstation card (similar class to the `RTX 3050 6 GB` laptop GPU that ran earlier training, with extra `2 GB` VRAM), total wall-clock expectations below are anchored directly on our logged `results.csv` epoch timings (`yolo_coco2017train_edge49`, `320 px`, `96,662` images) rather than synthetic speedups:

| Item | Runs | Measured Reference Rate (`RTX 3050` logs) | Est. `RTX A1000 8 GB` Time | Est. `A100-40GB` Time |
|---|---|---|---:|---:|
| **Setup** | Transfer `14.34 GB` COCO train set | — | `~0.5–1 hr` (file copy/check) | `~1–2 hrs` (if quota fixed) |
| **P0: QAT `r4a`** | `15–30 ep` fine-tune + export + `EXP-20` retrain/eval | `r4a` `386.1 s/ep` (+ fake-quant overhead) | **`~3–5 hrs`** | `~1–2 hrs` |
| **P1: `r4a` seeds `1, 2`** | `2 × 200 ep` uninterrupted | `386.1 s/ep` $\rightarrow$ `~21.5 hrs`/seed | **`~38–44 hrs`** | `~6–10 hrs` |
| **P1: `pico_r3` seeds `1, 2`** | `2 × 200 ep` uninterrupted | `289.6 s/ep` (`250 ep` in `72,406 s`) $\rightarrow$ `~16.1 hrs`/seed | **`~28–34 hrs`** | `~5–8 hrs` |
| **P2: Run 4b `distill`** | `1–3 × 200 ep` (`r4a -> pico_r3`) | `483.6 s/ep` (`epoch 1`) $\rightarrow$ `~26.9 hrs`/seed | **`~25–28 hrs`** (`1` seed) / `~75–84 hrs` (`3` seeds) | `~6–10 hrs` (`1` seed) |
| **P3: `<0.75 m` RGB-D retrain** | Fine-tune + feature cache + `EXP-20` eval | Subset fine-tune (`15–30 ep`) | **`~2–4 hrs`** (GPU only; data capture extra) | `~1 hr` |
| **P4: Hindi/noisy ASR LoRA** | `whisper-small` LoRA + multi-SNR sweep | `60–120` clip sweeps in mins | **`~2–6 hrs`** (GPU only; recording extra) | `~1–2 hrs` |
| **P5 (Optional): Shared depth** | Tiny shared-backbone decoder | Inference/distill benchmark scale | **`~1–3 hrs`** | `< 1 hr` |

### Bottom Line for `RTX A1000 8 GB`
- **Minimum Reviewer-Fix GPU Track (`P0 QAT + P3 close-range + P4 ASR` — skips 200-epoch multi-seed COCO reruns):** **`~7–15 GPU hours`** (easily fits in **1 overnight/2-day workstation block** once `yolo_coco2017train_edge49` is copied).
- **Full All-Inclusive Queue (`P0 + P1 both models + P2 1 seed + P3 + P4 + P5`):** **`~100–120 GPU hours` (~4–5 continuous days)** on the `RTX A1000 8 GB` (or **`~150–175 GPU hours` / ~6–7 days** if `P2` distillation is also run across `3` seeds).
- **Recommended Parallel Split (Current Hardware: `RTX A1000 8 GB` + `A100` w/ `4 CPU, 8 GB RAM`):**
  - **`RTX A1000 8 GB` (`C:\Users\admin\NLP-research`):** Run **`P0` v2** (`~3–5 hrs` — fixed QAT `r4a`, `15–20` epochs, export + 3-seed `mix+noise` `EXP-20`).
  - **`A100` (`4 CPU, 8 GB RAM`):** Run **`P4`** (`whisper-small` / `IndicWhisper` LoRA, `~20–40 min`), **`P5`** (shared depth on `NYU-Edge`, `~30–45 min`), and **`P3`** (`< 0.75 m` RGB-D retrain, `< 30 min`) in parallel — all `< 2 GB` disk and safe under `8 GB` host RAM. Save 200-epoch `P1`/`P2` COCO runs for a higher-RAM/CPU pod (`16 CPU / 64 GiB`), or run `P2` (`train_run4.py distill`) with `--workers 1 --no-pin-memory` and `cache=False`.

---

## 4. Infrastructure Setup Checklists Before Next GPU Session

### Option A: `RTX A1000 8 GB` Workstation (`C:\Users\admin\NLP-research`)
- Currently has core assets (`2.46 GB`: NYU-Edge v1, OwnCheck, val2017-edge49, `pico_r3`/`r4a` checkpoints, Whisper cache) and ~`75 GB` free disk on `C:\`.
- **Before running P0, P1, or P2:**
  1. Transfer/build the `14.34 GB` COCO 2017 training subset (`data/yolo_coco2017train_edge49` via external SSD/SMB or `module3_edge/edge_training/build_coco_run3.py`).
  2. Keep `batch <= 32` (`48-64` max at `imgsz=320`) and pass `--no-pin-memory` if WDDM CUDA loader mapping errors trigger (`train_run4.py:33`).

### Option B: Kubeflow Cluster (`1x NVIDIA A100-40GB`, Fixed `4 CPU`, `8 GB RAM`)
- Earlier setup hit `kf-resource-quota`: namespace storage limit is `50Gi` (`used=50Gi` already consumed by existing PVCs).
- **Best-fit tasks for `4 CPU / 8 GB RAM + A100` (zero `14.34 GB` COCO transfer, low host RAM):**
  - **`P4` (`whisper-small` / `IndicWhisper` LoRA):** `< 2 GB` disk, load in `fp16` with `low_cpu_mem_usage=True` (avoid `whisper-large-v3` on `8 GB` host RAM).
  - **`P5` (shared depth on `NYU-Edge v1`) & `P3` (`< 0.75 m` RGB-D retrain):** `1,449` + captured images (`< 2 GB` disk), `workers=1`.
- **If running 200-epoch COCO (`P2` `train_run4.py distill`) on `8 GB RAM`:**
  - Mandatory to avoid host OOM kills: `--workers 1` (or `0`), `--no-pin-memory`, and `cache=False` (note `train_pico.py` has `--workers` but does not currently expose `--no-pin-memory`). Expect `4 CPU` JPEG decoding to throttle throughput compared to a `16 CPU / 64 GiB` pod.
- **If requesting higher-spec pods later:** Ask cluster admin for `requests.storage >= 100Gi` + `16 CPU / 64 GiB RAM` (`pytorch:2.3.0-kubeflow`, avoid `1.8.0`) for `P1` multi-seed and full-speed `P2` distillation.

---

## 5. Companion Non-GPU Blockers (Required Alongside GPU Runs)
Note that GPU experiments alone cannot resolve two non-GPU blockers in [review.md](review.md):
1. **Physical HX6538 / Grove Vision AI V2 firmware bring-up (`C2`):** Flashing `r4a --with-features` + `EXP-20` in C/TFLM and measuring real Cortex-M55 cycles (letterbox, `82,320` logit scan, NMS, `120.0 KiB` neck pooling) and true SRAM peak (streaming camera frames within `2,432 KiB`).
2. **True `int8` live evaluation & IRB user study (`EXP-17` / `EXP-18`):** Re-running `EXP-17` with `--export-dir` + `--board-variant tflite_int8` + `--strict-edge` + tape-measured distances + ASR latency logging, followed by an IRB-approved blindfolded/BLV participant trial (`n >= 6`).
