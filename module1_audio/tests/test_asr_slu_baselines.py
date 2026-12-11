# tests/test_asr_slu_baselines.py
# Unit tests for Task 3 speech/SLU & noisy SNR evaluation (asr_slu_baselines.py).
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evaluation.asr_slu_baselines import (  # noqa: E402
    add_indoor_noise,
    extract_bilingual_target,
    load_bilingual_lexicon,
    summarise_rows,
)
from evaluation.multilingual_benchmark import load_normalizer  # noqa: E402
from nlp.keyword_extractor import load_nlp_model  # noqa: E402


@pytest.fixture(scope="module")
def nlp_and_norm():
    return load_nlp_model("en_core_web_sm"), load_normalizer(), load_bilingual_lexicon()


def test_bilingual_target_extracts_devanagari_hinglish_and_english(nlp_and_norm):
    nlp, normalize, hi_lex = nlp_and_norm
    assert extract_bilingual_target("मेरी बोतल कहाँ है?", nlp, normalize, hi_lex) == "bottle"
    assert extract_bilingual_target("मेरा फोन ढूंढो", nlp, normalize, hi_lex) == "cell phone"
    assert extract_bilingual_target("meri bottle kahan hai", nlp, normalize, hi_lex) == "bottle"
    assert extract_bilingual_target("Where is my black cup?", nlp, normalize, hi_lex) == "cup"


def test_add_indoor_noise_snr_and_determinism():
    t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
    clean = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    assert np.array_equal(add_indoor_noise(clean, None), clean)
    n10a = add_indoor_noise(clean, 10.0, seed=7)
    n10b = add_indoor_noise(clean, 10.0, seed=7)
    n5 = add_indoor_noise(clean, 5.0, seed=7)
    assert np.array_equal(n10a, n10b)
    err10 = float(np.sqrt(np.mean((n10a - clean) ** 2)))
    err5 = float(np.sqrt(np.mean((n5 - clean) ** 2)))
    assert err5 > err10 > 0.0


def test_summarise_rows_groups_by_speaker_and_condition():
    rows = [
        {"backend": "b1", "condition": "clean", "language": "hi", "speaker": "S01", "correct": True, "latency_s": 0.2, "error": ""},
        {"backend": "b1", "condition": "clean", "language": "hi", "speaker": "S02", "correct": False, "latency_s": 0.4, "error": ""},
    ]
    summary = {(r["backend"], r["condition"], r["language"], r["speaker"]): r for r in summarise_rows(rows)}
    assert summary[("b1", "clean", "hi", "all")]["object_accuracy"] == 0.5
    assert summary[("b1", "clean", "hi", "S01")]["object_accuracy"] == 1.0
    assert summary[("b1", "clean", "all", "all")]["median_latency_s"] == 0.3
