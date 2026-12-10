# edge_voice/fragments.py
# ─────────────────────────────────────────────────────────────
# Module 3 – spoken guidance as pre-rendered clips (WORK.md M8 steps 6–7).
#
# A microcontroller cannot run a speech synthesiser, so every sentence is
# played from short recorded clips.  The sentences are module2's phrase
# templates (guidance/phrases.py, unchanged), split at their {obj}/{obs}
# placeholder:
#   "{Obj}, left."             → [obj:<name>, target_left#1]
#   "Could not find the {obj}. Stopping the search."
#                              → [timeout#0, obj:<name>, timeout#1]
# Clip keys:  "<phrase key>#<part>"  literal text of a template part
#             "obj:<english class>"  the object (or obstacle) name
# The same object clip serves {obj}, {Obj}, {obs} and {Obs}.
# compose() gives the clip keys of one sentence; text_index() maps every
# sentence the controller can speak in a session to its clip keys, so the
# player works with the unchanged NavigationController (it speaks text).
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import re
from typing import Iterable

from guidance.phrases import OBJECT_NAMES, PHRASES, base_language, object_name, phrase

_PLACEHOLDER = re.compile(r"\{(obj|Obj|obs|Obs)\}")

# Every object / obstacle name a session may speak (49 EDGE_CLASSES + open-vocabulary
# extras + phase-1 obstacle classes); built by the caller (edge_assistant / render_clips).


def split_template(template: str) -> list[str]:
    """Literal parts and placeholders in order: "{Obj}, left." → ["{Obj}", ", left."] (empty parts dropped)."""
    out, pos = [], 0
    for m in _PLACEHOLDER.finditer(template):
        if m.start() > pos:
            out.append(template[pos:m.start()])
        out.append(m.group(0))
        pos = m.end()
    if pos < len(template):
        out.append(template[pos:])
    return out


def literal_parts(key: str, language: str) -> list[tuple[str, str]]:
    """(clip key, text) of the template's literal parts, numbered by position among the literals."""
    lang = base_language(language)
    template = PHRASES[lang].get(key) or PHRASES["en"][key]
    out, k = [], 0
    for part in split_template(template):
        if not _PLACEHOLDER.fullmatch(part):
            out.append((f"{key}#{k}", part.strip()))
            k += 1
    return out


def compose(key: str, language: str, obj: str = "", obs: str = "") -> list[str]:
    """Clip keys of phrase(key, language, obj, obs), in speaking order."""
    lang = base_language(language)
    template = PHRASES[lang].get(key) or PHRASES["en"][key]
    keys, k = [], 0
    for part in split_template(template):
        if _PLACEHOLDER.fullmatch(part):
            name = obj if part.lower() == "{obj}" else obs
            keys.append(f"obj:{(name or 'object').strip().lower()}")
        else:
            keys.append(f"{key}#{k}")
            k += 1
    return keys


def clip_texts(language: str, objects: Iterable[str]) -> dict[str, str]:
    """Every clip of a language: all literal parts of all phrase keys + the object names."""
    lang = base_language(language)
    texts: dict[str, str] = {}
    for key in PHRASES["en"]:
        for ck, text in literal_parts(key, lang):
            if text:
                texts[ck] = text
    for name in sorted({o.strip().lower() for o in objects}):
        texts[f"obj:{name}"] = object_name(name, lang)
    return texts


def text_index(language: str, target: str, obstacles: Iterable[str] = ()) -> dict[str, list[str]]:
    """Sentence text → clip keys for every phrase the controller can speak about this target
    (and every obstacle warning), exactly as phrase() renders it."""
    lang = base_language(language)
    index: dict[str, list[str]] = {}
    for key in PHRASES["en"]:
        if key.startswith("obstacle_"):
            for o in obstacles:
                index[phrase(key, lang, obs=o)] = compose(key, lang, obs=o)
        else:
            index[phrase(key, lang, obj=target)] = compose(key, lang, obj=target)
    return index


def clip_filename(clip_key: str) -> str:
    """File name for a clip key: "obj:teddy bear" → "obj_teddy_bear.wav", "timeout#1" → "timeout__1.wav"."""
    return re.sub(r"[^a-z0-9_]+", "_", clip_key.replace("#", "__").replace(":", "_").lower()) + ".wav"


def known_objects() -> set[str]:
    """Object names with a translation in any language table (for coverage checks)."""
    return {n for table in OBJECT_NAMES.values() for n in table}
