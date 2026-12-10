# speech/transcriber_factory.py
# ─────────────────────────────────────────────────────────────
# Module 1 – Choose the speech recogniser (roadmap R9)
#
#   "whisper" → WhisperTranscriber (offline; the only backend)
#
# The Sarvam cloud backend was removed in phase 2 (D-23); its EXP-08
# results stay in research/experiments/2026-10-23_multilingual_offline_asr/.
# Every backend returns {"text": English, "language": code}, so the
# parser and the vision bridge do not depend on the choice.  The
# backend is imported lazily.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

from typing import Any

from speech.asr_config import ASR_BACKEND

BACKENDS = ("whisper",)


def create_transcriber(backend: str = ASR_BACKEND, **kwargs: Any) -> Any:
    """
    Build the transcriber for ``backend``.

    ``kwargs`` go to the backend's constructor (e.g. ``model_size`` or
    ``language`` for Whisper).

    Raises:
        ValueError: Unknown backend.
    """
    backend = backend.strip().lower()
    if backend == "whisper":
        from speech.whisper_stt import WhisperTranscriber

        return WhisperTranscriber(**kwargs)
    raise ValueError(f"ASR_BACKEND must be one of {BACKENDS}, got {backend!r}")
