# guidance/phrases.py
# ─────────────────────────────────────────────────────────────
# Module 2 – Spoken guidance phrases per language (roadmap R9, phase 3)
#
# Every sentence the assistant speaks during a search, in one table.
# The vocabulary is small and fixed (~15 templates), so replies in the
# user's language need no machine translation at runtime: each language
# is a reviewed template table, and object / obstacle names come from a
# small per-language dictionary (English word if missing).
#
#   phrase("target_left", "en", obj="bottle")  → "Bottle, left."
#   phrase("target_left", "hi", obj="bottle")  → "बोतल, बाईं ओर।"
#
# English strings are unchanged from before the table existed.
# The Hindi table was reviewed by a native speaker on 2026-10-27
# (research/decisions.md D-17).
# Unknown languages fall back to English.
#
# Phase 2 (module3_edge, WORK.md M8 step 4, added 2026-11-14): distance
# buckets, "within reach", "distance unknown" and "can't search for this
# yet", plus Hindi names for all 49 EDGE_CLASSES.  The new Hindi strings
# are a DRAFT (HI_PENDING_REVIEW) until the user (native speaker) approves
# them; module3_edge/edge_voice/render_clips.py refuses to render them
# before that.  Existing keys are unchanged.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

DEFAULT_LANGUAGE = "en"

PHRASES: dict[str, dict[str, str]] = {
    "en": {
        "target_reached":   "{Obj} is directly in front of you. Stop and reach out.",
        "target_ahead":     "{Obj}, straight ahead.",
        "target_far_left":  "{Obj}, far left.",
        "target_left":      "{Obj}, left.",
        "target_right":     "{Obj}, right.",
        "target_far_right": "{Obj}, far right.",
        "target_not_seen":  "{Obj} not seen. Turn slowly.",
        "target_lost":      "{Obj} lost. Turn back slowly.",
        "unsupported":      "{Obj} is not detectable by the vision model.",
        "timeout":          "Could not find the {obj}. Stopping the search.",
        "cancelled":        "Search cancelled.",
        "obstacle_ahead":   "Stop. {Obs} ahead.",
        "obstacle_left":    "{Obs} on left. Step slightly right.",
        "obstacle_right":   "{Obs} on right. Step slightly left.",
        "ask_target":       "Please say what object you are looking for.",
        "looking_for":      "Looking for {obj}. Please hold camera steady and scan slowly.",
        # Phase 2 (module3_edge): spoken after the direction, e.g. "Cup, left. About one metre."
        "distance_within_reach":        "Within reach.",
        "distance_half_metre":          "About half a metre.",
        "distance_one_metre":           "About one metre.",
        "distance_one_and_half_metres": "About one and a half metres.",
        "distance_two_metres":          "About two metres.",
        "distance_three_metres":        "Three metres or more.",
        "distance_unknown":             "Distance unknown.",
        "edge_unsupported":             "I can't search for {obj} yet.",
    },
    # Native-speaker reviewed 2026-10-27 (D-17).  Phrased so that no verb
    # agrees with the object: Hindi nouns have gender (बोतल f., फ़ोन m.)
    # and one template serves every object.
    "hi": {
        "target_reached":   "{Obj} ठीक आपके सामने है। रुकिए और हाथ बढ़ाइए।",
        "target_ahead":     "{Obj}, सीधे सामने।",
        "target_far_left":  "{Obj}, काफ़ी बाईं ओर।",
        "target_left":      "{Obj}, बाईं ओर।",
        "target_right":     "{Obj}, दाईं ओर।",
        "target_far_right": "{Obj}, काफ़ी दाईं ओर।",
        "target_not_seen":  "{Obj} नज़र में नहीं। धीरे से घूमिए।",
        "target_lost":      "{Obj} नज़र से बाहर। धीरे से वापस मुड़िए।",
        "unsupported":      "कैमरा {obj} नहीं पहचान सकता।",
        "timeout":          "{obj} का पता नहीं चला। खोज बंद की जा रही है।",
        "cancelled":        "खोज रद्द की गई।",
        "obstacle_ahead":   "रुकिए। सामने {obs} है।",
        "obstacle_left":    "बाईं ओर {obs} है। थोड़ा दाईं ओर हटिए।",
        "obstacle_right":   "दाईं ओर {obs} है। थोड़ा बाईं ओर हटिए।",
        "ask_target":       "बताइए, आप क्या ढूँढ रहे हैं?",
        "looking_for":      "{obj} ढूँढ रहे हैं। कैमरा स्थिर रखिए और धीरे-धीरे घुमाइए।",
        # DRAFT 2026-11-14, pending native-speaker review (HI_PENDING_REVIEW).
        "distance_within_reach":        "हाथ की पहुँच में।",
        "distance_half_metre":          "लगभग आधा मीटर।",
        "distance_one_metre":           "लगभग एक मीटर।",
        "distance_one_and_half_metres": "लगभग डेढ़ मीटर।",
        "distance_two_metres":          "लगभग दो मीटर।",
        "distance_three_metres":        "तीन मीटर या उससे ज़्यादा।",
        "distance_unknown":             "दूरी पता नहीं।",
        "edge_unsupported":             "{obj} की खोज अभी संभव नहीं।",
    },
}

# Object and obstacle names per language (English class name → word).
OBJECT_NAMES: dict[str, dict[str, str]] = {
    "hi": {
        "bottle": "बोतल", "cup": "कप", "bowl": "कटोरी", "cell phone": "फ़ोन", "laptop": "लैपटॉप",
        "book": "किताब", "tv": "टीवी", "backpack": "बैग", "bag": "बैग", "umbrella": "छाता",
        "suitcase": "सूटकेस", "watch": "घड़ी", "keys": "चाबी", "key": "चाबी", "slippers": "चप्पल",
        "glasses": "चश्मा", "wallet": "पर्स", "medicine": "दवाई", "charger": "चार्जर",
        "person": "कोई व्यक्ति", "chair": "कुर्सी", "dining table": "मेज़", "couch": "सोफ़ा",
        "bed": "बिस्तर", "bench": "बेंच", "refrigerator": "फ्रिज", "toilet": "टॉयलेट",
        # DRAFT 2026-11-14 (rest of the 49 EDGE_CLASSES), pending review (HI_PENDING_REVIEW).
        "cat": "बिल्ली", "dog": "कुत्ता", "handbag": "हैंडबैग", "tie": "टाई", "wine glass": "गिलास",
        "fork": "काँटा", "knife": "चाकू", "spoon": "चम्मच", "banana": "केला", "apple": "सेब",
        "sandwich": "सैंडविच", "orange": "संतरा", "broccoli": "ब्रोकली", "carrot": "गाजर", "hot dog": "हॉट डॉग",
        "pizza": "पिज़्ज़ा", "donut": "डोनट", "cake": "केक", "potted plant": "गमला", "mouse": "माउस",
        "remote": "रिमोट", "keyboard": "कीबोर्ड", "microwave": "माइक्रोवेव", "oven": "ओवन", "toaster": "टोस्टर",
        "sink": "सिंक", "clock": "दीवार घड़ी", "vase": "फूलदान", "scissors": "कैंची", "teddy bear": "टेडी बियर",
        "hair drier": "हेयर ड्रायर", "toothbrush": "टूथब्रश",
    },
}

# Hindi entries added 2026-11-14 that a native speaker has not reviewed yet
# (phrase keys and object names).  Remove an entry once the user approves it.
HI_PENDING_REVIEW: frozenset[str] = frozenset({
    "distance_within_reach", "distance_half_metre", "distance_one_metre", "distance_one_and_half_metres",
    "distance_two_metres", "distance_three_metres", "distance_unknown", "edge_unsupported",
    "obj:cat", "obj:dog", "obj:handbag", "obj:tie", "obj:wine glass", "obj:fork", "obj:knife", "obj:spoon",
    "obj:banana", "obj:apple", "obj:sandwich", "obj:orange", "obj:broccoli", "obj:carrot", "obj:hot dog",
    "obj:pizza", "obj:donut", "obj:cake", "obj:potted plant", "obj:mouse", "obj:remote", "obj:keyboard",
    "obj:microwave", "obj:oven", "obj:toaster", "obj:sink", "obj:clock", "obj:vase", "obj:scissors",
    "obj:teddy bear", "obj:hair drier", "obj:toothbrush",
})


def base_language(language: str | None) -> str:
    """'hi-IN' → 'hi'; unknown / empty → DEFAULT_LANGUAGE."""
    code = (language or "").split("-")[0].strip().lower()
    return code if code in PHRASES else DEFAULT_LANGUAGE


def object_name(name: str, language: str = DEFAULT_LANGUAGE) -> str:
    """Spoken word for an English class name (the English word if unknown)."""
    name = (name or "").strip().lower()
    return OBJECT_NAMES.get(base_language(language), {}).get(name, name)


# Languages the recogniser reports that are answered with another table.
# Whisper large-v3 labels 21 of 60 Hindi clips as Urdu when it detects the
# language itself (EXP-08, claim C23); spoken Hindi and Urdu are close, so
# a Hindustani speaker gets Hindi replies instead of the English fallback.
REPLY_ALIASES: dict[str, str] = {"ur": "hi"}


def choose_reply_language(spoken: str | None, voices: set[str], setting: str = "auto") -> str:
    """
    Language for spoken replies.

    ``setting`` "auto" follows ``spoken`` (the recogniser's language code,
    mapped through REPLY_ALIASES); any other code is used as is.  Either
    way the language needs a phrase table here and an installed voice
    (``voices``), else English.
    """
    if setting in ("", "auto"):
        code = (spoken or "").split("-")[0].strip().lower()
        wanted = REPLY_ALIASES.get(code, code)
    else:
        wanted = setting
    lang = base_language(wanted)
    return lang if lang in voices else DEFAULT_LANGUAGE


def phrase(key: str, language: str = DEFAULT_LANGUAGE, obj: str = "", obs: str = "") -> str:
    """
    The sentence ``key`` in ``language``.

    ``obj`` (target) and ``obs`` (obstacle) are English class names; the
    templates use {obj}/{obs} as is and {Obj}/{Obs} capitalised.
    """
    lang = base_language(language)
    template = PHRASES[lang].get(key) or PHRASES[DEFAULT_LANGUAGE][key]
    o = object_name(obj, lang) or "object"
    b = object_name(obs, lang)
    return template.format(obj=o, Obj=o.capitalize(), obs=b, Obs=b.capitalize())
