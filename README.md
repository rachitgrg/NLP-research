# TinyReach: Microcontroller-Budgeted, Offline Bilingual Voice-Guided Object Finder

> **Phase 2 (TinyReach, `module3_edge/`):** a 49-class indoor object detector, a physics-grounded + neck-feature monocular distance estimator, and Ethos-U55 NPU compilation (`Grove Vision AI V2`), paired with the offline bilingual speech front end (`module1_audio/`) and pre-rendered 16 kHz audio guidance clips. Phase 1 (laptop prototype) is frozen at git tag `v1-offline-laptop`.

An assistive prototype for blind and low-vision (BLV) users. You ask for an object by voice in **Hindi or English** ("Where is my bottle?" / "मेरी बोतल कहाँ है?"). On-device speech recognition extracts the target object, the vision and distance stack estimates direction and metric distance, and pre-rendered spoken cues in your language guide you until the object is within reach ($\le 0.45\text{ m}$). **Everything runs offline with no internet connection.**

> [!NOTE]
> **What is verified today (2026-12-07):**
> - **Offline bilingual speech (`EXP-08`):** Whisper `large-v3` (`+hint`) recovers **90.0%** of English and **90.0%** of Hindi targets at **0.55 s** median GPU latency (`120` clips, 3 speakers, quiet room).
> - **Ethos-U55 compile feasibility (`EXP-16`, `EXP-19`):** `pico_r3` (`635,341` params, **53.5 ms** / **641.4 KiB** SRAM) and fine-tuned `r4a` (`2,384,391` params, **112.9 ms** plain / **112.8 ms** with neck features, **1,121.8 KiB** SRAM) compile 100% to `ethos-u55-64` int8 with **0 CPU fallback ops** (Vela 5.2.0 compiler estimates; physical board silicon not yet benchmarked).
> - **Metric distance (`EXP-14`, `EXP-20`):** anchored log-residual estimation with pooled detector neck features (`5,265` params, **0.061 ms** Vela) lowers NYU-Edge v1 MAE from **1.347 m** (pinhole prior) and **0.544 m** (geometry MLP) to **0.426–0.437 m** across 3 seeds (**0.356–0.379 m** on matched `r4a` detections, `n = 900`), and **0.422–0.477 m** on `OwnCheck v1` (`n = 28`), using a calibrated `< 0.75 m` pinhole fallback guard.
> - **Offline integration (`EXP-17`):** **12/12** scripted desktop sessions reached the object (`6` on `r4a` + feature distance, `1` on `r4a` area arrival, `5` on laptop `YOLOE-26s` open-vocab fallback; single author tester, hand-approximated distances).
>
> **Not yet done:** physical Grove Vision AI V2 board runs (M55 decode/NMS/pooling timings), multi-camera close-range data collection, and an IRB-approved blind/low-vision user study (`EXP-18`).

---

## Contents
1. [How it works](#1-how-it-works)
2. [Summary of results](#2-summary-of-results)
3. [Repository layout](#3-repository-layout)
4. [Setup](#4-setup)
5. [Running TinyReach](#5-running-tinyreach)
6. [Configuration](#6-configuration)
7. [Tests](#7-tests)
8. [Reproducing the experiments](#8-reproducing-the-experiments)
9. [Research record](#9-research-record)
10. [Limitations](#10-limitations)
11. [Third-party models and licenses](#11-third-party-models-and-licenses)

---

## 1. How it works

```
 "मेरी बोतल कहाँ है?"
        │
 Microphone (5 s) ─► faster-whisper large-v3 (offline GPU/CPU) ─► spaCy rule parser ─► target: bottle
                                                                                           │
 Camera (640×480 ─► 256×320 letterbox)                                                     ▼
   ├─► Closed-set 49-class detector (r4a or pico_r3, Ethos-U55 exportable)
   │      ├─► raw decode + NMS (host / firmware)
   │      └─► stride-8/16 pooled neck features + 17 box features ─► EXP-20 distance head + <0.75 m prior guard
   └─► Laptop open-vocab fallback (YOLOE-26s, non-49 targets e.g. keys/watch, direction only)
                                                                                           │
                                    3/5 direction bins · metric distance buckets · <=0.45 m arrival
                                                                                           │
                                    Pre-rendered 16 kHz WAV clips (82 EN + 82 HI) ◄────────┘
```

- **Speech (`module1_audio/`):** [faster-whisper](https://github.com/SYSTRAN/faster-whisper) `large-v3` translates Hindi or English queries to English on-device (`0.55 s` median on RTX 3050 GPU), followed by a `spaCy` rule parser and synonym normalizer. Whisper is the **only** active ASR backend (the Sarvam cloud backend was removed on 2026-11-07 in `D-23` and kept only at git tag `v1-offline-laptop` for historical `EXP-08` comparison).
- **Edge detection (`module3_edge/edge_training/`, `edge_export/`):** Targets inside the 49 indoor COCO categories (`EDGE_CLASSES`) run on fine-tuned `r4a` (`2.38M` params) or scratch-trained `pico_r3` (`635K` params) at $256\times 320$ letterbox. Unsupported `TopK`/`Gather` decode subgraphs are stripped for host/firmware decoding, and multi-branch `Concat -> Conv` nodes are algebraically rewritten into $1\times 1$ convolutions (`split_concat_conv`) for clean `onnx2tf` + Arm Vela int8 compilation. On a laptop without `--strict-edge`, out-of-vocabulary requests (`keys`, `watch`) route to `YOLOE-26s`.
- **Metric distance (`module3_edge/edge_distance/`):** An empirical 24-class Kinect size table gives a calibrated pinhole prior (`B2`). A compact head (`5,265` params for `r4a`) projects pooled stride-8/16 detector neck features (`192-d` -> `16-d`), combines them with `17` geometric features, and predicts a multiplicative log-residual over `B2`. Because NYU Depth V2 has zero instances closer than `0.720 m`, predictions with prior `< 0.75 m` revert to the calibrated `B2` pinhole prior (`prior` guard) so close-range reachability (`<= 0.45 m`) stays calibrated.
- **Audio guidance (`module3_edge/edge_voice/`, `edge_runtime/`):** Rather than synthesizing TTS at runtime, `ClipPlayer` concatenates `82` English (`64.4 s`, Microsoft David) and `82` Hindi (`76.7 s`, Microsoft Hemant) pre-rendered `16 kHz` mono WAV fragments. Spoken replies stay Hindi even when Whisper auto-ID tags Hindi utterances as Urdu (`D-21`).

---

## 2. Summary of results

All numbers trace to [`research/`](research/README.md). Check [claims_and_limitations.md](research/paper_notes/claims_and_limitations.md) before citing.

| Experiment | What | Headline result | Key caveats |
|---|---|---|---|
| **EXP-08** (ASR) | Offline Whisper `large-v3+hint` vs cloud reference | **90.0%** EN, **90.0%** HI (`0.55 s` GPU; `7.48 s` CPU in `EXP-10`) vs Sarvam **95.8%** (`p = 0.094` Bonferroni $\times 6$) | `n = 60`/lang, 3 speakers, quiet room, 10/49 closed classes in prompts |
| **EXP-11** (Phase-1 clean baseline) | Phase-1 15-class YOLOv8n on COCO `val2017` (`19,185` boxes) | Stock YOLOv8n `0.496` mAP50 vs fine-tuned `0.444` (stock ahead on all 15 classes) | Replaced Phase-1 contaminated `0.481` train2014 hold-out (`C4` superseded by `C24`) |
| **EXP-15 / EXP-19** (Detectors, `256×320`) | `r4a` (49-class fine-tune) vs stock `yolo26n` vs `pico_r3` | PyTorch mAP50-95: `0.258` (`r4a`), `0.265` (stock `320`), `0.166` (`pico_320`); int8 NYU $\le 2\text{ m}$: **0.408** (`r4a`), **0.398** (stock), **0.259** (`pico_r3`) | Single seed (`0`); `r4a` fine-tuned on COCO-49 (`96,662` images) |
| **EXP-16 / EXP-19** (Chip fit, Vela 5.2.0) | Grove Vision AI V2 (`ethos-u55-64`, `My_Mem_Mode_Parent` / `Shared_Sram`-equiv.) | `pico_r3`: **53.5 ms**, `641.4 KiB` SRAM; `r4a`: **112.9 ms** (**112.8 ms** w/ features), `1,121.8 KiB` SRAM; **0 CPU ops** | Compile-time NPU estimates only; M55 decode/NMS/pooling & board silicon unmeasured |
| **EXP-14 / EXP-20** (Distance) | `B2` pinhole vs `M5` geom (`1,665` p) vs `EXP-20 r4a` head (`5,265` p) | NYU-49 (`n = 2,740`): `1.347` -> `0.544` -> **0.426–0.437 m**; matched `r4a` (`n = 900`): **0.356–0.379 m**; `OwnCheck` (`n = 28`): `0.681` -> `0.511` -> **0.422–0.477 m** | Reach F1 (`0.571`) driven by `< 0.75 m` `B2` guard; `OwnCheck` `n = 28` (4 objects, 1 room) |
| **EXP-17** (Live integration) | Offline desktop sessions (`r4a` + head, `target_conf = 0.15`) | **12/12** arrived, **12/12** guidance functional (`6` `r4a`+dist, `1` `r4a`+area, `5` `YOLOE-26s`), `38–65 B` telemetry | Single tester, dim lighting, hand-approximated arrival distances (smoke test only) |

---

## 3. Repository layout

```
NLP-Research/
├── module1_audio/              # Whisper ASR, spaCy parser, EXP-08 evaluation, Windows TTS
├── module2_vision/             # Phase-1 vision, YOLOE-26s open-vocab, navigation, offline_check.py
├── module3_edge/               # Phase 2 (TinyReach): all packages prefixed edge_*
│   ├── edge_config/            #   tunables & paths (env-overridable)
│   ├── edge_calib/             #   checkerboard camera calibration & distance check
│   ├── edge_data/              #   NYU-Edge v1 & OwnCheck v1 builders + class_sizes_nyu_v2.csv
│   ├── edge_distance/          #   pinhole priors, M5 MLP, EXP-20 neck-feature head, rigor_checks.py
│   ├── edge_detectors/         #   Ultralytics, torchvision, & raw ONNX/TFLite board-path wrappers
│   ├── edge_bench/             #   10-model detector comparison, profiling, NYU/OwnCheck eval
│   ├── edge_export/            #   Concat->Conv rewrite, int8 TFLite (onnx2tf), Vela chip-fit report
│   ├── edge_training/          #   49 EDGE_CLASSES, COCO-49 builders, pico_a & Run-4 training
│   ├── edge_voice/             #   16 kHz clip rendering (82 EN + 82 HI) & ClipPlayer
│   ├── edge_runtime/           #   DistanceLocator, GuidanceEvent, offline edge_assistant.py
│   ├── edge_pilot/             #   EXP-17 / EXP-18 session runners & analysis scripts
│   └── tests/                  #   210 mocked unit tests with no_network guard
├── research/                   # Single source of truth: LOG, decisions, experiments, tables, paper
│   ├── paper/2026-12_tinyreach_v2/  # Overleaf LaTeX manuscript (main.tex, references.bib, figures/)
│   ├── results/scripts/        #   table/figure generators & check_numbers.py
│   └── REPRODUCIBILITY.md      #   full step-by-step data & experiment reproduction guide
├── requirements.txt            # Root .venv dependencies
├── requirements-chip.txt       # Separate .venv-chip dependencies (TF 2.21, onnx2tf, Vela 5.2.0)
├── CITATION.cff                # Citation metadata
└── CLAUDE.md                   # Internal session rules & project notes
```

Module details: [module1_audio](module1_audio/README.md) · [module2_vision](module2_vision/README.md) · [module3_edge](module3_edge/README.md) · [research](research/README.md)

---

## 4. Setup

Developed and tested on **Windows 11, Python 3.13 (64-bit), NVIDIA RTX 3050 6 GB**.

### 4.1 Main environment (`.venv`)
```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m spacy download en_core_web_sm
.\.venv\Scripts\python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```
No `.env` or cloud API key is needed. Check offline readiness with:
```powershell
cd module2_vision; ..\.venv\Scripts\python tools\offline_check.py --edge
```

### 4.2 Chip export & Vela environment (`.venv-chip`, optional)
Kept separate because TensorFlow 2.21 requires `protobuf < 7` while `.venv` uses `protobuf 7.x` (also used to isolate `onnx2tf` + `ethos-u-vela 5.2.0`):
```powershell
python -m venv .venv-chip
.\.venv-chip\Scripts\python -m pip install -r requirements-chip.txt
.\.venv-chip\Scripts\python -m pip install --no-deps onnx2tf==2.3.15
```

### 4.3 Pre-rendered audio clips (82 EN + 82 HI)
On Windows with the Hindi TTS voice capability installed (`Language.TextToSpeech~~~hi-IN~0.0.1.0`):
```powershell
cd module3_edge
..\.venv\Scripts\python edge_voice\render_clips.py --languages en hi --hindi-approved
```

---

## 5. Running TinyReach

Run commands from inside `module3_edge/` with `OFFLINE_MODE=true` (default):
```powershell
cd module3_edge

# Voice-first offline edge assistant (r4a + EXP-20 feature head, pre-rendered clips)
..\.venv\Scripts\python edge_runtime\edge_assistant.py --profile edge --detector r4a --distance-model feature --arrival distance --no-obstacles

# Typed target test (no mic)
..\.venv\Scripts\python edge_runtime\edge_assistant.py --profile edge --detector r4a --distance-model feature --arrival distance --no-obstacles --target bottle
```
Strict closed-set mode (disables laptop `YOLOE-26s` open-vocab fallback): add `--strict-edge`.

---

## 6. Configuration

All tunables in `module3_edge/edge_config/config.py`, `module2_vision/config/config.py`, `module1_audio/speech/asr_config.py`, and `module1_audio/audio_feedback/tts_config.py` can be overridden via environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `OFFLINE_MODE` | `true` | Block all model downloads and library network calls |
| `ASR_BACKEND` / `ASR_MODEL_SIZE` | `whisper` / `large-v3` | On-device speech recognizer (`small`/`medium` for CPU-only use) |
| `ASR_LANGUAGE` / `REPLY_LANGUAGE` | `auto` / `auto` | Input language hint (`en`/`hi`) and reply voice routing (`ur` -> `hi`, `D-21`) |
| `EDGE_DETECTOR` | `yolo26n` (`--detector r4a` for `EXP-17`/`TinyReach`) | Edge closed-set detector over 49 `EDGE_CLASSES` (baseline CLI keeps `yolo26n` + `m5` defaults) |
| `CLOSE_RANGE_GUARD_MODE` / `CLOSE_RANGE_GUARD_M` | `prior` / `0.75` | Revert to calibrated `B2` pinhole prior below `0.75 m` (`D-29`) |
| `REACH_DISTANCE_M` / `ARRIVAL_CONFIRM_FRAMES` | `0.45` / `5` | Arrival threshold and consecutive-frame hysteresis |
| `DATA_DIR` | `<repo>/data` | Root directory for COCO, NYU Depth V2, and `OwnCheck` |

---

## 7. Tests

All unit tests mock cameras, models, and audio, and enforce a `no_network` fixture:
```powershell
cd module1_audio;  ..\.venv\Scripts\python -m pytest tests -q   # 74 passed
cd ..\module2_vision; ..\.venv\Scripts\python -m pytest tests -q   # 212 passed
cd ..\module3_edge; ..\.venv\Scripts\python -m pytest tests -q   # 210 passed
```
*(Always pass `tests` in `module2_vision` so `training/test_model.py` is not collected.)*

---

## 8. Reproducing the experiments

Full step-by-step commands, dataset builds, and checksums live in [research/REPRODUCIBILITY.md](research/REPRODUCIBILITY.md) and [module3_edge/README.md](module3_edge/README.md).  
Regenerate paper tables/figures and verify every manuscript number:
```powershell
.\.venv\Scripts\python research\results\scripts\generate_phase2_tables.py --replace
.\.venv\Scripts\python research\results\scripts\generate_phase2_figures.py --replace
.\.venv\Scripts\python research\results\scripts\check_numbers.py research\paper\2026-12_tinyreach_v2\main.tex README.md --check-ratios
```

---

## 9. Research record

[`research/`](research/README.md) is the single source of truth for the manuscript:
[LOG](research/LOG.md) · [decisions](research/decisions.md) (`D-01`–`D-31`) · [experiments](research/experiments/) (`EXP-03`–`EXP-20`) · [claims & limitations](research/paper_notes/claims_and_limitations.md) (`C1`–`C36`) · [provenance](research/results/PROVENANCE_2026-12-07.md) · [dataset card](research/DATASET_CARD.md) · [model card](research/MODEL_CARD.md) · [known limitations](research/KNOWN_LIMITATIONS.md) · [manuscript](research/paper/2026-12_tinyreach_v2/main.tex).

---

## 10. Limitations

- **No physical NPU silicon run:** Vela 5.2.0 numbers estimate Ethos-U55 NPU execution only; Cortex-M55 camera capture, letterboxing, stride-8/16 mean pooling, and top-$N$ decode remain unmeasured on HX6538 hardware.
- **Distance domain & close-range floor:** Trained on NYU Depth V2 Kinect scenes with zero instances `< 0.720 m`; within-reach decisions (`<= 0.45 m`) rely on the `< 0.75 m` pinhole prior guard (`B2`), and cross-camera testing (`OwnCheck v1`) spans 4 objects in 1 room (`n = 28`).
- **Speech bounds:** Evaluated on `120` quiet-room clips (3 speakers, 20 commands covering 10 of 49 closed-set classes); real-time `large-v3` latency (`0.55 s`) requires the laptop GPU (`7.48 s` on CPU).
- **No user study:** `EXP-17` is a single-tester desktop integration check with hand-approximated arrival distances; blind/low-vision participant evaluation (`EXP-18`) requires ethics/IRB approval.

---

## 11. Third-party models and licenses

- [Whisper](https://github.com/openai/whisper) via [faster-whisper](https://github.com/SYSTRAN/faster-whisper) / CTranslate2 (MIT)
- [Ultralytics](https://github.com/ultralytics/ultralytics) YOLOv8n, YOLO26n, YOLOE-26s (**AGPL-3.0**) and MobileCLIP2-B
- [spaCy](https://spacy.io/) `en_core_web_sm` (MIT)
- Datasets: [COCO 2014/2017](https://cocodataset.org/); [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)
- See [CITATION.cff](CITATION.cff) for citation metadata. Note: trained checkpoints (`*.pt`, `*.tflite`) and `data/` are gitignored.
