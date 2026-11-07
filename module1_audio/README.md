# Module 1 — Hearing & Understanding

> Part of the NLP Research project.
> This module turns a spoken request (Hindi, English, …) into structured English output, fully on the device, and speaks replies.

---

## What This Module Does

```
Microphone
    ↓
Record WAV audio
    ↓
Whisper (faster-whisper, on this machine, task = translate)
    → detects or is told the spoken language (ASR_LANGUAGE)
    → translates speech to English
    ↓
spaCy rule parser (local)
    → intent (find / identify / describe)
    → object (bottle, phone, bag…)
    → attributes (color, size, position)
    ↓
Structured JSON result
```

**Example:** you say (in Hindi) *"मेरी काली बोतल कहाँ है?"*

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

The Sarvam cloud backend used in Stage 1 and as the EXP-08 baseline was removed on 2026-11-07 (D-23). Its code and the Stage-1 benchmark are at git tag `v1-offline-laptop`.

---

## Folder Structure

```
module1_audio/
├── audio/microphone.py            # records audio from the default microphone
├── audio_feedback/                # speech output (Windows SAPI / pyttsx3)
│   ├── tts_speaker.py             # non-blocking, debounced TTS
│   └── tts_config.py              # TTS_* settings (env-var overridable)
├── speech/
│   ├── asr_config.py              # OFFLINE_MODE, ASR_* settings
│   ├── transcriber_factory.py     # create_transcriber() ("whisper")
│   └── whisper_stt.py             # faster-whisper speech → English
├── nlp/
│   ├── keyword_extractor.py       # nouns + adjectives with spaCy
│   └── query_parser.py            # intent, object, attributes
├── pipeline/hearing_pipeline.py   # speech + NLP in one call
├── evaluation/                    # EXP-08 multilingual benchmark
│   ├── record_multilingual.py     # records clips per language/speaker
│   ├── record_samples.py          # microphone helper used by the recorder
│   ├── multilingual_benchmark.py  # Whisper sizes ± language hint → object accuracy
│   └── multilingual/              # EXP-08 recordings + manifests
├── tests/                         # pytest (mocked microphone, Whisper and TTS)
├── conftest.py                    # sys.path + no_network fixture
└── main.py                        # interactive voice pipeline
```

Dependencies are in the root `requirements.txt`. No API key or `.env` is needed.

---

## Setup

Use the project environment at the repository root (`.venv`); the root `README.md` → *Setup* creates it and downloads the spaCy model. Whisper models live in the Hugging Face cache; with `OFFLINE_MODE=true` (default) nothing is downloaded, so fetch a model once with `OFFLINE_MODE=false` (ask first: it is a download).

Settings (env vars, `speech/asr_config.py`): `ASR_MODEL_SIZE` (default `large-v3`), `ASR_LANGUAGE` (`auto` or a code such as `hi`), `ASR_DEVICE`, `ASR_COMPUTE_TYPE`, `ASR_BEAM_SIZE`.

---

## Running the Pipeline

```powershell
cd module1_audio
..\.venv\Scripts\python main.py                 # default 5 s recording
..\.venv\Scripts\python main.py --duration 8    # longer recording
```

## Multilingual benchmark (EXP-08)

```powershell
..\.venv\Scripts\python evaluation\record_multilingual.py --language hi --speaker S01
..\.venv\Scripts\python evaluation\multilingual_benchmark.py --backends whisper:large-v3 whisper:large-v3+hint
```

Each run writes dated `evaluation/runs/multilingual_<date_time>.*`. Record each new run as a dated experiment in `../research/experiments/`.

---

## Output

| Key | Type | Description |
|---|---|---|
| `text` | `str` | English translation of what was said |
| `language` | `str` | Detected (or given) source language code, e.g. `hi` |
| `intent` | `str` | `find_object`, `describe_object`, `identify_object`, `general_question`, or `unknown` |
| `object` | `str\|None` | The primary noun (e.g. `bottle`, `phone`) |
| `attributes` | `dict` | `color`, `size`, `position` |
| `keywords` | `list[str]` | All meaningful keywords in order |

---

## Running Tests

All tests mock the microphone, Whisper and TTS; the `no_network` fixture fails a test that opens a connection.

```powershell
..\.venv\Scripts\python -m pytest tests -q
```

---

## Limitations

- Intent detection is rule-based and limited to the four categories above.
- Attribute extraction only covers the colours, sizes and positions in `nlp/query_parser.py`.
- Without a language hint, Whisper large-v3 detects some Hindi requests as Urdu (C23); replies follow D-21.
- Whisper large-v3 needs a GPU for interactive latency (EXP-10).
