# tests/test_train_run4.py
# Module 3 – run-4 training script (no training): argument → Ultralytics
# kwargs for fine-tuning and distillation, run names, the teacher guard
# (must know the 49 classes), student sources and the never-overwrite rule.

from __future__ import annotations

from pathlib import Path

import pytest

from edge_training import train_run4 as r4


def _args(*extra: str):
    return r4.build_parser().parse_args(list(extra))


def test_finetune_kwargs_are_pretrained(tmp_path):
    a = _args("finetune", "--epochs", "3", "--project", str(tmp_path), "--name", "x")
    kw = r4.train_kwargs(a, Path("d.yaml"))
    assert kw["pretrained"] is True and kw["imgsz"] == 320 and kw["exist_ok"] is False
    assert "distill_model" not in kw


def test_distill_kwargs_from_scratch_student(tmp_path):
    a = _args("distill", "--epochs", "3", "--teacher", str(tmp_path / "t.pt"), "--student", "pico_a_r3",
              "--dis", "4.5", "--project", str(tmp_path), "--name", "x")
    kw = r4.train_kwargs(a, Path("d.yaml"))
    assert kw["distill_model"].endswith("t.pt") and kw["dis"] == 4.5 and kw["pretrained"] is False


def test_default_names():
    assert r4.default_name(_args("finetune", "--epochs", "1"), "2026-11-14") == "r4a_yolo26n_ft49_320_2026-11-14"
    a = _args("distill", "--epochs", "1", "--teacher", "t.pt", "--student", "pico_a_r3")
    assert r4.default_name(a, "2026-11-14") == "r4b_pico_a_r3_distill_320_2026-11-14"


def test_teacher_must_know_edge49():
    with pytest.raises(SystemExit):
        r4.check_teacher({"path": "yolo26n.pt", "classes": 80, "names_match_edge49": False})
    r4.check_teacher({"path": "best.pt", "classes": 49, "names_match_edge49": True})


def test_student_source():
    src, desc = r4.student_source("pico_a_r3")
    assert src.endswith("pico_a_r3.yaml") and desc["from_scratch"] is True
    with pytest.raises(SystemExit):
        r4.student_source("not_a_config")


def test_prepare_refuses_existing_run(tmp_path):
    (tmp_path / "taken").mkdir()
    a = _args("finetune", "--epochs", "1", "--project", str(tmp_path), "--name", "taken")
    with pytest.raises(SystemExit, match="exists"):
        r4.prepare(a)


def test_checkpoint_info_missing_file(tmp_path):
    with pytest.raises(SystemExit):
        r4.checkpoint_info(tmp_path / "nope.pt")
