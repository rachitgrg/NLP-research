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


def test_disable_pin_memory_forces_false_everywhere(monkeypatch):
    import importlib

    from ultralytics.data import build as ul_build

    seen = {}

    def fake_build_dataloader(*args, **kwargs):
        seen.update(kwargs)
        return "loader"

    for name in r4._PIN_MEMORY_MODULES:
        mod = importlib.import_module(name)
        if hasattr(mod, "build_dataloader"):
            monkeypatch.setattr(mod, "build_dataloader", fake_build_dataloader)
    patched = r4.disable_pin_memory()
    assert "ultralytics.models.yolo.detect.train" in patched
    assert "ultralytics.models.yolo.detect.val" in patched
    val_mod = importlib.import_module("ultralytics.models.yolo.detect.val")
    assert val_mod.build_dataloader(None, 1, 0, pin_memory=True) == "loader"
    assert seen["pin_memory"] is False
    r4.disable_pin_memory()                      # idempotent: no wrapper around a wrapper
    assert ul_build.build_dataloader._edge_original is fake_build_dataloader


def test_no_pin_memory_flag_parses():
    args = r4.build_parser().parse_args(["finetune", "--epochs", "1", "--no-pin-memory"])
    assert args.no_pin_memory is True


def test_resume_keeps_pin_memory_off_from_meta(tmp_path):
    import json
    (tmp_path / "r_meta.json").write_text(json.dumps({"pin_memory_disabled_in": ["ultralytics.data"]}), encoding="utf-8")
    (tmp_path / "s_meta.json").write_text(json.dumps({"mode": "finetune"}), encoding="utf-8")
    assert r4.resume_pin_memory_off(tmp_path, "r", flag=False) is True
    assert r4.resume_pin_memory_off(tmp_path, "s", flag=False) is False
    assert r4.resume_pin_memory_off(tmp_path, "missing", flag=False) is False
    assert r4.resume_pin_memory_off(tmp_path, "s", flag=True) is True


def test_resume_calls_resume_run_with_pin_memory_off(tmp_path, monkeypatch):
    import json
    (tmp_path / "r_meta.json").write_text(json.dumps({"pin_memory_disabled_in": ["x"]}), encoding="utf-8")
    calls = []
    monkeypatch.setattr(r4, "disable_pin_memory", lambda: calls.append("pin") or ["x"])
    monkeypatch.setattr(r4, "resume_run", lambda project, name: calls.append(("resume", Path(project), name)))
    assert r4.main(["resume", "--name", "r", "--project", str(tmp_path)]) == 0
    assert calls == ["pin", ("resume", tmp_path, "r")]


def test_resume_needs_name_and_new_runs_need_epochs(tmp_path):
    with pytest.raises(SystemExit, match="--name"):
        r4.main(["resume", "--project", str(tmp_path)])
    with pytest.raises(SystemExit, match="--epochs"):
        r4.main(["finetune", "--project", str(tmp_path)])
