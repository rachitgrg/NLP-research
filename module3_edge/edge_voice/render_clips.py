# edge_voice/render_clips.py
# ─────────────────────────────────────────────────────────────
# Module 3 – render every guidance clip with the Windows voice
# (WORK.md M8 step 6).
#
# Clips: fragments.clip_texts(lang, objects) = all literal parts of every
# phrase template + the name of every object the edge assistant can
# search for or warn about (49 EDGE_CLASSES, the open-vocabulary extras
# keys / watch / glasses / wallet, and module2's obstacle classes).
# Voice: the first installed SAPI / OneCore voice for the language, chosen
# with module1's own helpers (audio_feedback/tts_speaker.py).
# Output: edge_voice/clips/<lang>/<clip>.wav (16 kHz, 16-bit, mono;
# gitignored; SAPI's leading/trailing silence trimmed to 20 ms)
# + edge_voice/clips/clips_manifest.json (key, text, voice,
# duration, bytes per clip; totals).  Existing clips are kept unless
# --overwrite.
#
# Hindi: entries in guidance.phrases.HI_PENDING_REVIEW are refused until
# the user has approved the draft (pass --hindi-approved after review and
# remove the keys from HI_PENDING_REVIEW).
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_voice\render_clips.py --languages en
#   ..\.venv\Scripts\python edge_voice\render_clips.py --languages en hi --hindi-approved
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import add_phase1_to_path  # noqa: E402

add_phase1_to_path()

from edge_voice.fragments import clip_filename, clip_texts  # noqa: E402

CLIPS_DIR = Path(__file__).resolve().parent / "clips"
SAFT_16KHZ_16BIT_MONO = 18          # SpeechAudioFormatType (sapi.h)
SSFM_CREATE_FOR_WRITE = 3           # SpeechStreamFileMode
OPEN_VOCAB_EXTRAS = ("keys", "watch", "glasses", "wallet")


def session_objects() -> list[str]:
    """Every object name the edge assistant may speak."""
    from config.config import OBSTACLE_CLASSES          # module2_vision
    from edge_training.classes import EDGE_CLASSES

    return sorted(set(EDGE_CLASSES) | set(OPEN_VOCAB_EXTRAS) | set(OBSTACLE_CLASSES))


def pending_review(language: str, texts: dict[str, str]) -> list[str]:
    """Clip keys of a language that use Hindi draft entries (guidance.phrases.HI_PENDING_REVIEW)."""
    if language != "hi":
        return []
    from guidance.phrases import HI_PENDING_REVIEW

    out = []
    for k in texts:
        base = k if k.startswith("obj:") else k.split("#", 1)[0]
        if base in HI_PENDING_REVIEW:
            out.append(k)
    return sorted(out)


TRIM_THRESHOLD = 300                 # |sample| below this (16-bit) counts as silence
TRIM_PAD_MS = 20


def trim_silence(path: Path, threshold: int = TRIM_THRESHOLD, pad_ms: int = TRIM_PAD_MS) -> None:
    """Cut SAPI's leading/trailing silence (keeps pad_ms), so joined fragments have only the
    player's CLIP_GAP_MS between them (≤ 150 ms, WORK.md M8)."""
    import numpy as np

    with wave.open(str(path), "rb") as w:
        params = w.getparams()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    loud = np.nonzero(np.abs(x.astype(np.int32)) > threshold)[0]
    if len(loud) == 0:
        return
    pad = int(params.framerate * pad_ms / 1000)
    y = x[max(0, loud[0] - pad):min(len(x), loud[-1] + pad + 1)]
    with wave.open(str(path), "wb") as w:
        w.setparams(params)
        w.writeframes(y.tobytes())


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


class SapiRenderer:
    """Speak text into a 16 kHz mono WAV with the language's SAPI voice (Windows only)."""

    def __init__(self, language: str):
        import comtypes
        import comtypes.client
        from audio_feedback.tts_speaker import SAPI_LANGUAGE_IDS, _token_languages, _voice_tokens

        comtypes.CoInitialize()
        self._client = comtypes.client
        self.voice = comtypes.client.CreateObject("SAPI.SpVoice")
        self.voice_name = "default"
        wanted = set(SAPI_LANGUAGE_IDS.get(language, ()))
        for token in _voice_tokens(self.voice):
            if set(_token_languages(token)) & wanted:
                self.voice.Voice = token
                self.voice_name = token.GetDescription()
                break
        else:
            if language != "en":
                raise SystemExit(f"no installed voice for {language!r}")

    def render(self, text: str, path: Path) -> None:
        fmt = self._client.CreateObject("SAPI.SpAudioFormat")
        fmt.Type = SAFT_16KHZ_16BIT_MONO
        stream = self._client.CreateObject("SAPI.SpFileStream")
        stream.Format = fmt
        stream.Open(str(path), SSFM_CREATE_FOR_WRITE, False)
        try:
            self.voice.AudioOutputStream = stream
            self.voice.Speak(text)
        finally:
            stream.Close()


def render_language(language: str, objects: list[str], out_dir: Path, renderer, overwrite: bool = False) -> dict:
    """Render a language's clips; returns its manifest section."""
    texts = clip_texts(language, objects)
    d = out_dir / language
    d.mkdir(parents=True, exist_ok=True)
    clips = {}
    for key, text in sorted(texts.items()):
        path = d / clip_filename(key)
        if overwrite or not path.is_file():
            renderer.render(text, path)
            trim_silence(path)
        clips[key] = {"text": text, "file": f"{language}/{path.name}", "voice": renderer.voice_name,
                      "duration_s": round(wav_duration(path), 3), "bytes": path.stat().st_size}
    return clips


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render the edge assistant's guidance clips (WORK.md M8).")
    ap.add_argument("--languages", nargs="+", default=["en"])
    ap.add_argument("--hindi-approved", action="store_true", help="the user approved the Hindi draft")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--out", type=Path, default=CLIPS_DIR)
    args = ap.parse_args(argv)
    if sys.platform != "win32":
        raise SystemExit("rendering uses the Windows voices (SAPI)")

    objects = session_objects()
    man_path = args.out / "clips_manifest.json"
    manifest = json.loads(man_path.read_text(encoding="utf-8")) if man_path.is_file() else {"clips": {}}
    for lang in args.languages:
        pending = pending_review(lang, clip_texts(lang, objects))
        if pending and not args.hindi_approved:
            raise SystemExit(f"{len(pending)} Hindi clips use unreviewed draft text (e.g. {pending[:3]}); "
                             "have the user review guidance/phrases.py, then pass --hindi-approved")
        print(f"{lang}: rendering …", flush=True)
        manifest["clips"][lang] = render_language(lang, objects, args.out, SapiRenderer(lang), args.overwrite)
        n = len(manifest["clips"][lang])
        total = sum(c["bytes"] for c in manifest["clips"][lang].values())
        print(f"  {n} clips, {total / 1e6:.2f} MB")
    manifest.update({"script": "module3_edge/edge_voice/render_clips.py", "date": dt.datetime.now().isoformat(timespec="seconds"),
                     "format": "WAV 16 kHz 16-bit mono (SAPI SAFT16kHz16BitMono)", "objects": objects,
                     "totals": {lang: {"clips": len(c), "bytes": sum(x["bytes"] for x in c.values()),
                                       "duration_s": round(sum(x["duration_s"] for x in c.values()), 1)}
                                for lang, c in manifest["clips"].items()}})
    args.out.mkdir(parents=True, exist_ok=True)
    man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {man_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
