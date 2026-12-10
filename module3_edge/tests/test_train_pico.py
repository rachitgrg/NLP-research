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


# ── run 2: --init-weights / --patience (EXP-12 run 2) ─────────────────

import argparse
from pathlib import Path

from edge_training.classes import EDGE_CLASSES


def _args(**kw) -> argparse.Namespace:
    base = dict(epochs=100, imgsz=224, batch=64, workers=4, seed=0, project="runs", name="r2",
                device=None, init_weights=None, patience=100)
    base.update(kw)
    return argparse.Namespace(**base)


def _fake_checkpoint(path: Path, names) -> Path:
    import torch
    from ultralytics.nn.tasks import DetectionModel

    model = DetectionModel(str(train_pico.MODEL_CFG), nc=len(EDGE_CLASSES), verbose=False)
    model.names = {i: n for i, n in enumerate(names)}
    torch.save({"model": model, "epoch": 89, "date": "2026-11-07"}, path)
    return path


def test_train_kwargs_from_scratch_by_default():
    kw = train_pico.train_kwargs(_args(), Path("pico_data.yaml"))
    assert kw["pretrained"] is False
    assert kw["patience"] == 100 and kw["exist_ok"] is False
    assert kw["epochs"] == 100 and kw["imgsz"] == 224 and kw["batch"] == 64 and kw["seed"] == 0


def test_train_kwargs_with_init_weights_and_patience(tmp_path):
    pt = tmp_path / "best.pt"
    kw = train_pico.train_kwargs(_args(init_weights=str(pt), patience=30), Path("pico_data.yaml"))
    assert kw["pretrained"] == str(pt.resolve())   # Ultralytics loads a str/Path `pretrained` as weights
    assert kw["patience"] == 30


def test_check_init_weights_accepts_pico_a_checkpoint(tmp_path, no_network):
    pt = _fake_checkpoint(tmp_path / "best.pt", EDGE_CLASSES)
    info = train_pico.check_init_weights(pt)
    assert info["params"] == train_pico.model_size(224)["params"]
    assert info["checkpoint_epoch"] == 89
    assert len(info["sha256"]) == 64 and info["bytes"] == pt.stat().st_size


def test_check_init_weights_refuses_wrong_classes(tmp_path, no_network):
    names = list(EDGE_CLASSES)
    names[0], names[1] = names[1], names[0]
    pt = _fake_checkpoint(tmp_path / "swapped.pt", names)
    with pytest.raises(SystemExit):
        train_pico.check_init_weights(pt)


def test_check_init_weights_refuses_missing_file(tmp_path):
    with pytest.raises(SystemExit):
        train_pico.check_init_weights(tmp_path / "nope.pt")
