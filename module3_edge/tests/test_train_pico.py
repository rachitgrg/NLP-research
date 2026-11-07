# tests/test_train_pico.py
# Module 3 – pico-A model config: size check (builds the model on the CPU,
# no data, no training) and the guard against an off-size model.

from __future__ import annotations

import pytest

from edge_training import train_pico


def test_pico_a_size_matches_plan(no_network):
    size = train_pico.model_size(224)
    assert 400_000 <= size["params"] <= 430_000
    assert 0.18 <= size["gflops_224"] <= 0.22
    train_pico.check_size(size)


def test_check_size_stops_on_wrong_model():
    with pytest.raises(SystemExit):
        train_pico.check_size({"params": 2_572_280, "gflops_224": 0.2})
    with pytest.raises(SystemExit):
        train_pico.check_size({"params": 414_000, "gflops_224": 0.6})
