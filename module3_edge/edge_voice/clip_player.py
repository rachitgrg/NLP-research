# edge_voice/clip_player.py
# ─────────────────────────────────────────────────────────────
# Module 3 – speech from pre-rendered clips (WORK.md M8 step 7).
#
# ClipPlayer is a TTSSpeaker (module1_audio/audio_feedback/tts_speaker.py)
# whose engine plays clips instead of synthesising speech, so the
# controller's interface and every rule stay identical: speak(text,
# priority, force), clear(), stop(), wait_until_idle(), the priority
# queue, the cooldown and the no-repeat window.
#
# What gets played for a text:
#   - an Utterance (str with .clip_keys, from DistanceLocator), or a list
#     of clip keys given to speak(): exactly those clips;
#   - any other text: looked up in the session's text index
#     (fragments.text_index: every phrase the controller can say about the
#     target and the obstacles).
# Clips are joined in memory with CLIP_GAP_MS of silence (≤ 150 ms, WORK)
# and played once (winsound, Windows).  A text without clips is printed
# and logged (missing_texts), never synthesised: the board can't either.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import io
import json
import logging
import sys
import wave
from pathlib import Path
from typing import Iterable, Sequence

from audio_feedback.tts_speaker import SpeechPriority, TTSSpeaker
from edge_voice.fragments import clip_filename

logger = logging.getLogger(__name__)

CLIPS_DIR = Path(__file__).resolve().parent / "clips"
CLIP_GAP_MS = 80


class Utterance(str):
    """A sentence that also knows its clip keys."""

    clip_keys: tuple[str, ...] = ()

    def __new__(cls, text: str, clip_keys: Sequence[str]):
        obj = super().__new__(cls, text)
        obj.clip_keys = tuple(clip_keys)
        return obj


def join_wavs(paths: Iterable[Path], gap_ms: int = CLIP_GAP_MS) -> bytes:
    """One WAV (bytes) from same-format WAV files, with gap_ms of silence between them."""
    params, chunks = None, []
    for p in paths:
        with wave.open(str(p), "rb") as w:
            pr = (w.getnchannels(), w.getsampwidth(), w.getframerate())
            if params is None:
                params = pr
            elif pr != params:
                raise ValueError(f"{p.name}: format {pr} differs from {params}")
            chunks.append(w.readframes(w.getnframes()))
    if params is None:
        return b""
    ch, sw, rate = params
    gap = b"\x00" * (int(rate * gap_ms / 1000) * ch * sw)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(ch)
        out.setsampwidth(sw)
        out.setframerate(rate)
        out.writeframes(gap.join(chunks))
    return buf.getvalue()


class _ClipEngine:
    """Engine for TTSSpeaker's worker: speak(text) plays that text's clips (blocking)."""

    def __init__(self, player: "ClipPlayer"):
        self.player = player

    def speak(self, text: str) -> None:
        keys = self.player.keys_for(text)
        if not keys:
            self.player.missing_texts.append(text)
            logger.warning("no clips for %r; printed only", text)
            print(f"  [NO CLIP] {text}")
            return
        paths = [self.player.clip_path(k) for k in keys]
        missing = [p.name for p in paths if not p.is_file()]
        if missing:
            self.player.missing_texts.append(text)
            logger.warning("missing clip files %s for %r; printed only", missing, text)
            print(f"  [NO CLIP] {text}")
            return
        self.player.played.append(tuple(keys))
        self.player.play(join_wavs(paths, self.player.gap_ms))

    def close(self) -> None:
        pass


class ClipPlayer(TTSSpeaker):
    """TTSSpeaker that plays pre-rendered clips (see header)."""

    def __init__(self, language: str = "en", clips_dir: Path = CLIPS_DIR, text_index: dict[str, list[str]] | None = None,
                 gap_ms: int = CLIP_GAP_MS, play=None, **kwargs):
        self.clips_dir = Path(clips_dir)
        self.gap_ms = min(150, max(0, gap_ms))
        self._index: dict[str, tuple[str, ...]] = {t.strip(): tuple(k) for t, k in (text_index or {}).items()}
        self._extra: dict[str, tuple[str, ...]] = {}
        self.played: list[tuple[str, ...]] = []
        self.missing_texts: list[str] = []
        self._play = play
        super().__init__(language=language, **kwargs)

    # ── what to play ────────────────────────────────────────────
    def add_texts(self, index: dict[str, list[str]]) -> None:
        for t, k in index.items():
            self._index[t.strip()] = tuple(k)

    def keys_for(self, text: str) -> tuple[str, ...]:
        t = text.strip()
        return self._extra.get(t) or self._index.get(t, ())

    def clip_path(self, clip_key: str) -> Path:
        return self.clips_dir / self.language / clip_filename(clip_key)

    def clip_text(self, clip_key: str) -> str:
        """The text of a clip from clips_manifest.json (the key itself if unknown)."""
        man = self.clips_dir / "clips_manifest.json"
        if man.is_file():
            entry = json.loads(man.read_text(encoding="utf-8")).get("clips", {}).get(self.language, {}).get(clip_key)
            if entry:
                return entry["text"]
        return clip_key

    def speak(self, text_or_keys, priority: SpeechPriority = SpeechPriority.GUIDANCE, force: bool = False) -> bool:
        """Text (plain or Utterance) or a list of clip keys; same queue and rules as TTSSpeaker."""
        if isinstance(text_or_keys, (list, tuple)):
            keys = tuple(text_or_keys)
            text = " ".join(self.clip_text(k) for k in keys)
            self._extra[text.strip()] = keys
        else:
            text = text_or_keys
            if getattr(text, "clip_keys", None):
                self._extra[str(text).strip()] = tuple(text.clip_keys)
        return super().speak(str(text), priority=priority, force=force)

    # ── playback ────────────────────────────────────────────────
    def play(self, wav_bytes: bytes) -> None:
        if self._play is not None:
            self._play(wav_bytes)
            return
        if sys.platform == "win32" and wav_bytes:
            import winsound

            winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)

    def _init_engine(self):
        if self.use_mock:
            return None
        return _ClipEngine(self)
