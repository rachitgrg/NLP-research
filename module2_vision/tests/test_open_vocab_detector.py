# tests/test_open_vocab_detector.py
# ─────────────────────────────────────────────────────────────
# Module 2 – OpenVocabDetector (roadmap R3)
# Ultralytics model classes are replaced by fakes: no weights,
# text encoders or GPU are needed.  Only the text-prompt YOLOE kind
# remains; YOLO-World and prompt-free YOLOE were removed (D-23).
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import os
from unittest.mock import MagicMock

import numpy as np
import pytest

from detection.open_vocab_detector import OpenVocabDetector, infer_kind


def _box(x1, y1, x2, y2, cls, conf):
    box = MagicMock()
    box.xyxy = [MagicMock()]
    box.xyxy[0].tolist.return_value = [x1, y1, x2, y2]
    box.cls = [MagicMock()]
    box.cls[0].item.return_value = cls
    box.conf = [MagicMock()]
    box.conf[0].item.return_value = conf
    return box


class FakeModel:
    """Stands in for ultralytics.YOLOE."""

    def __init__(self, path):
        self.path = path
        self.names = {0: "object"}
        self.set_classes_calls = []
        self.predict_kwargs = None
        self.cwd_during_set_classes = None

    def set_classes(self, classes):
        self.set_classes_calls.append(list(classes))
        self.cwd_during_set_classes = os.getcwd()

    def predict(self, frame, **kwargs):
        self.predict_kwargs = kwargs
        result = MagicMock()
        result.boxes = [_box(10, 20, 110, 220, 7, 0.61)]
        return [result]


@pytest.fixture()
def fake_ultralytics(monkeypatch):
    import ultralytics

    created = {}

    def yoloe(path):
        created["model"] = FakeModel(path)
        return created["model"]

    monkeypatch.setattr(ultralytics, "YOLOE", yoloe)
    return created


FRAME = np.zeros((480, 640, 3), np.uint8)


def test_infer_kind():
    assert infer_kind("weights/yoloe-26s-seg.pt") == "yoloe"
    with pytest.raises(ValueError):
        infer_kind("best.pt")


@pytest.mark.parametrize("weights", ["yoloe-26s-seg-pf.pt", "yolov8s-worldv2.pt"])
def test_removed_kinds_are_rejected(weights):
    with pytest.raises(ValueError, match="D-23"):
        infer_kind(weights)


def test_bare_name_resolves_into_weights_dir(fake_ultralytics, tmp_path):
    OpenVocabDetector("yoloe-26s-seg.pt", 0.25, 640, "cpu", weights_dir=tmp_path)
    assert fake_ultralytics["model"].path == str(tmp_path / "yoloe-26s-seg.pt")


class TestTextPrompt:
    def test_any_word_supported_and_set_classes_called(self, fake_ultralytics, tmp_path):
        det = OpenVocabDetector("yoloe-26s-seg.pt", 0.25, 640, "cpu", weights_dir=tmp_path)
        assert det.supports("blue water bottle") and det.vocabulary is None
        assert not det.supports("  ")
        cwd_before = os.getcwd()
        det.set_target("Wrist Watch")
        model = fake_ultralytics["model"]
        assert model.set_classes_calls == [["wrist watch"]]
        # Text encoder downloads happen inside weights_dir, then cwd is restored.
        assert os.path.samefile(model.cwd_during_set_classes, tmp_path)
        assert os.getcwd() == cwd_before
        assert "classes" not in (det.detect(FRAME) and model.predict_kwargs)

    def test_text_model_weights_dir_restored(self, fake_ultralytics, tmp_path):
        import ultralytics.nn.text_model as text_model
        before = text_model.WEIGHTS_DIR
        OpenVocabDetector("yoloe-26s-seg.pt", 0.25, 640, "cpu", weights_dir=tmp_path).set_target("watch")
        assert text_model.WEIGHTS_DIR == before

    def test_detect_reports_requested_name(self, fake_ultralytics, tmp_path):
        det = OpenVocabDetector("yoloe-26s-seg.pt", 0.25, 640, "cpu", weights_dir=tmp_path)
        det.set_target("keys")
        assert det.detect(FRAME) == [
            {"class_name": "keys", "class_id": 7, "confidence": 0.61, "bbox": [10, 20, 110, 220]}]
        assert det.class_names == {0: "keys"}


def test_detect_requires_target(fake_ultralytics, tmp_path):
    det = OpenVocabDetector("yoloe-26s-seg.pt", 0.25, 640, "cpu", weights_dir=tmp_path)
    with pytest.raises(RuntimeError):
        det.detect(FRAME)


class TestPromptSets:
    """Several prompt words for one target (prompt comparison, EXP-07)."""

    def test_text_model_gets_all_prompts_and_reports_target_name(self, fake_ultralytics, tmp_path):
        det = OpenVocabDetector("yoloe-26s-seg.pt", 0.25, 640, "cpu", weights_dir=tmp_path)
        det.set_target("watch", prompts=["watch", "Wrist-Watch", "watch"])
        assert fake_ultralytics["model"].set_classes_calls == [["watch", "wrist watch"]]
        assert det.prompts == ["watch", "wrist watch"]
        assert det.detect(FRAME)[0]["class_name"] == "watch"
        assert det.class_names == {0: "watch"}
