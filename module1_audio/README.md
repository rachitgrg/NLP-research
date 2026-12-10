# Module 1 — Offline Bilingual Speech Recognition & Query Parsing

> Host speech front end for **TinyReach** (`module3_edge/`) and Phase 1 (`module2_vision/`).
> Turns a spoken request (Hindi or English) into a structured target query offline via `faster-whisper` and `spaCy`, and provides Windows SAPI / OneCore TTS fallback (while `module3_edge/edge_voice/` uses pre-rendered 16 kHz WAV clips).

---

## What This Module Does

```
Microphone (5 s, 16 kHz mono)
    ↓
Whisper (faster-whisper large-v3, offline GPU/CPU, task="translate")
    → detects or uses language hint (ASR_LANGUAGE; auto-ID maps Urdu 'ur' -> Hindi replies via D-21)
    → translates Hindi/English speech to English text
    ↓
spaCy rule parser (en_core_web_sm, word-boundary intent + attribute stripping)
    → intent (find_object / describe_object / identify_object / general_question)
    → object (primary noun, e.g. bottle, phone; attributes stripped from main_object)
    → attributes (color, size, position — preserved in output dict, NOT used by detector per D-08)
    ↓
Structured JSON result (target normalization applied downstream in module2_vision/matching/)
```

**Example:** spoken Hindi query *"मेरी काली बोतल कहाँ है?"*

```json
{
    "text": "Where is my black bottle?",
    "language": "hi",
    "intent": "find_object",
    "object": "bottle",
    "attributes": { "color": "black" },
    "keywords": ["black", "bottle"]
}
```

### Key Empirical Results (`EXP-08` & `EXP-10`)
- **Offline Bilingual ASR (`EXP-08`, 120 quiet-room clips, 3 speakers x 20 prompts x EN/HI, RTX 3050 GPU):** Whisper `large-v3+hint` achieves **90.0% EN** (`[79.9, 95.3]%`) and **90.0% HI** (`[79.9, 95.3]%`) downstream object-match accuracy at **0.55 s** median latency (`1.73 s` max), vs. Sarvam cloud reference **95.8%** (corrected McNemar `p_adj = 0.094`, Bonferroni x6). Without a language hint, `large-v3` achieves `91.7%` EN / `90.0%` HI (`0.92 s` median) and labels `21/60` Hindi clips as `ur` (`C23`, handled by `REPLY_ALIASES` in `D-21`).
- **CPU Bounds (`EXP-10`, Ryzen 5 7640HS):** `large-v3+hint` takes **7.48 s** median on laptop CPU (`small+hint`: **1.17 s** CPU at `88.3%` EN / `81.7%` HI). Thus TinyReach keeps `large-v3` on the companion laptop GPU while budgeting vision and distance for the MCU NPU.
- **D-23 Cleanup:** The Sarvam cloud backend and Stage-1 `EXP-02` files were removed on 2026-11-07 and preserved at git tag `v1-offline-laptop`.

---

## Folder Structure

```
module1_audio/
├── audio/microphone.py            # records audio from the default microphone
├── audio_feedback/                # speech output (Windows SAPI/OneCore via comtypes + pyttsx3)
│   ├── tts_speaker.py             # non-blocking, debounced TTS & voice_languages()
│   └── tts_config.py              # TTS_* settings (env-var overridable)
├── speech/
│   ├── asr_config.py              # OFFLINE_MODE, ASR_* settings
│   ├── transcriber_factory.py     # create_transcriber() ("whisper")
│   └── whisper_stt.py             # faster-whisper speech → English (soundfile loader + CUDA DLL reg)
├── nlp/
│   ├── keyword_extractor.py       # nouns + adjectives with spaCy
│   └── query_parser.py            # word-boundary intent, object fallback, and attribute extraction
├── pipeline/hearing_pipeline.py   # speech + NLP in one call
├── evaluation/                    # EXP-08 multilingual benchmark
│   ├── record_multilingual.py     # records clips per language/speaker
│   ├── record_samples.py          # microphone helper used by the recorder
│   ├── multilingual_benchmark.py  # Whisper sizes ± language hint → object accuracy
│   └── multilingual/prompts.csv   # 20 prompts (10/49 EDGE_CLASSES + 7 open-vocab targets)
├── tests/                         # 76 pytest checks (mocked microphone, Whisper and TTS)
├── conftest.py                    # sys.path + no_network fixture
└── main.py                        # interactive voice pipeline
```

Dependencies live in root [`../requirements.txt`](../requirements.txt). No API key or `.env` is needed.

---

## Setup

Use the repository-root `.venv` (see [`../README.md`](../README.md)). Whisper weights reside in the Hugging Face cache under `data/huggingface_cache` (or default HF home); `OFFLINE_MODE=true` blocks network calls.

Settings (env vars in [`speech/asr_config.py`](speech/asr_config.py)): `ASR_MODEL_SIZE` (default `large-v3`), `ASR_LANGUAGE` (`auto` or code such as `en`/`hi`), `ASR_DEVICE`, `ASR_COMPUTE_TYPE`, `ASR_BEAM_SIZE`.

---

## Running & Tests

```powershell
cd module1_audio
..\.venv\Scripts\python -m pytest tests -q   # all tests mock audio/models and enforce no_network
..\.venv\Scripts\python main.py              # 5 s interactive mic test
```

Multilingual benchmark (`EXP-08`):
```powershell
..\.venv\Scripts\python evaluation\record_multilingual.py --language hi --speaker S01
..\.venv\Scripts\python evaluation\multilingual_benchmark.py --backends whisper:large-v3 whisper:large-v3+hint
```

---

## Limitations

- Intent detection is word-boundary rule matching (`find_object`, `describe_object`, `identify_object`, `general_question`).
- Parsed attributes (`color`, `size`, `position`) are NOT used for visual grounding (`D-08`).
- `EXP-08` evaluates only `3` speakers in quiet conditions (`n = 60` EN + `60` HI) covering `10/49` closed-set `EDGE_CLASSES` (`D-18`, `D-19`).
- Without a GPU, `large-v3` requires `7.48 s` median latency on Ryzen 5 CPU (`EXP-10`).
