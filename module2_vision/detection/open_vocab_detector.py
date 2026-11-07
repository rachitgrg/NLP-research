# detection/open_vocab_detector.py
# ─────────────────────────────────────────────────────────────
# Module 2 – Open-vocabulary object detection (roadmap R3)
#
# Finds objects outside the closed 15-class vocabulary (watch, keys,
# slippers, …) with the same output format as YOLODetector:
#
#       detections = detector.detect(frame)
#       → [{"class_name", "class_id", "confidence", "bbox": [x1,y1,x2,y2]}]
#
# Supported model family (via the installed Ultralytics package):
#
#   kind        weights example          how a target is chosen
#   ──────────  ───────────────────────  ───────────────────────────────
#   "yoloe"     yoloe-26s-seg.pt         text prompt → MobileCLIP encoder
#
# The prompt-free YOLOE ("yoloe-pf") and YOLO-World ("world") kinds were
# compared in EXP-06 and rejected; their code was removed in phase 2
# (D-23).  The text encoder is downloaded on first use into WEIGHTS_DIR
# (module2_vision/weights/, gitignored) instead of Ultralytics' global
# weights folder.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import contextlib
import logging
import os
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from config.config import WEIGHTS_DIR

logger = logging.getLogger(__name__)

KINDS = ("yoloe",)
REMOVED_KINDS = ("yoloe-pf", "world")   # rejected in EXP-06, removed (D-23)


def infer_kind(model_path: str | Path) -> str:
    """Guess the model family from the weights file name."""
    name = Path(model_path).name.lower()
    if "world" in name or (name.startswith("yoloe") and "-pf" in name):
        raise ValueError(f"{model_path!r}: YOLO-World and prompt-free YOLOE are no longer supported (D-23)")
    if name.startswith("yoloe"):
        return "yoloe"
    raise ValueError(f"Not an open-vocabulary model: {model_path!r}")


# Text encoder each family loads (paths relative to WEIGHTS_DIR); any one
# of the alternatives is enough.  YOLOE-26 uses MobileCLIP2, older YOLOE
# checkpoints MobileCLIP.
TEXT_ENCODER_FILES: dict[str, tuple[str, ...]] = {
    "yoloe": ("mobileclip2_b.ts", "mobileclip_blt.ts"),
}


def required_files(model_path: str | Path, weights_dir: Path = WEIGHTS_DIR) -> list[tuple[str, ...]]:
    """
    Files the model needs on disk, as groups of alternatives (one per need):
    the weights, plus the text encoder for text-prompt models.
    """
    path = Path(model_path)
    if not path.is_absolute() and path.parent == Path("."):
        path = Path(weights_dir) / path
    needs = [(str(path),)]
    encoders = TEXT_ENCODER_FILES.get(infer_kind(model_path), ())
    if encoders:
        needs.append(tuple(str(Path(weights_dir) / f) for f in encoders))
    return needs


def missing_files(model_path: str | Path, weights_dir: Path = WEIGHTS_DIR) -> list[str]:
    """Needs from required_files() with none of their alternatives on disk."""
    return [" or ".join(group) for group in required_files(model_path, weights_dir)
            if not any(Path(p).is_file() for p in group)]


def _normalise(name: str) -> str:
    """Lowercase; '_' and '-' count as spaces ("flip flop" matches "flip-flop")."""
    return " ".join(name.lower().replace("_", " ").replace("-", " ").split())


@contextlib.contextmanager
def _download_into(weights_dir: Path) -> Iterator[None]:
    """
    Make Ultralytics store text-encoder files in ``weights_dir``.

    MobileCLIP downloads into the current directory (other text models
    use ``ultralytics.nn.text_model.WEIGHTS_DIR``).  Both are redirected
    only for the duration of the block (no change to the user's global
    settings).
    """
    import ultralytics.nn.text_model as text_model

    weights_dir.mkdir(parents=True, exist_ok=True)
    old_cwd, old_dir = os.getcwd(), text_model.WEIGHTS_DIR
    text_model.WEIGHTS_DIR = weights_dir
    os.chdir(weights_dir)
    try:
        yield
    finally:
        os.chdir(old_cwd)
        text_model.WEIGHTS_DIR = old_dir


class OpenVocabDetector:
    """
    Open-vocabulary detector with the YOLODetector interface.

    Parameters
    ----------
    model_path : str
        Weights file (see table above).  A bare file name is resolved
        inside ``weights_dir`` and downloaded there if missing.
    confidence_threshold, img_size, device :
        As for YOLODetector.
    kind : str, optional
        One of KINDS; inferred from the file name when omitted.
    """

    def __init__(
        self,
        model_path: str,
        confidence_threshold: float,
        img_size: int,
        device: str,
        kind: str | None = None,
        weights_dir: Path = WEIGHTS_DIR,
    ) -> None:
        self.kind = kind or infer_kind(model_path)
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        self._confidence_threshold = confidence_threshold
        self._img_size = img_size
        self._device = device
        self._weights_dir = Path(weights_dir)
        self._target: str | None = None
        self._prompts: list[str] = []

        path = Path(model_path)
        if not path.is_absolute() and path.parent == Path("."):
            path = self._weights_dir / path
        self.model_path = str(path)

        from ultralytics import YOLOE  # type: ignore[import-untyped]

        logger.info("Loading open-vocabulary model %s (kind=%s, device=%s)", path, self.kind, device)
        self._model = YOLOE(str(path))

    # ── Target selection ──────────────────────────────────────

    def supports(self, name: str) -> bool:
        """True if this detector can search for ``name`` (any non-empty word)."""
        return bool(name and name.strip())

    def set_target(
        self,
        class_name: str | None,
        confidence: float | None = None,
        prompts: list[str] | None = None,
    ) -> None:
        """
        Restrict detection to ``class_name``.

        ``prompts`` (optional) are the words actually given to the model,
        e.g. ``["watch", "wristwatch"]``; a hit for any of them is reported
        as ``class_name``.  Default: ``[class_name]``.
        The words are encoded by the text encoder (the first call
        downloads it).
        ``confidence`` (optional) replaces the confidence threshold.
        """
        if confidence is not None:
            self._confidence_threshold = confidence
        if class_name is None:
            self._target, self._prompts = None, []
            return

        target = _normalise(class_name)
        words = list(dict.fromkeys(_normalise(p) for p in (prompts or [class_name]) if p.strip()))
        with _download_into(self._weights_dir):
            self._model.set_classes(words)
        self._target = target
        self._prompts = words
        logger.info("Open-vocabulary target %r, prompts %s (kind=%s)", target, words, self.kind)

    @property
    def prompts(self) -> list[str]:
        """Words currently given to the model for the target."""
        return list(self._prompts)

    # ── Inference ─────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> list[dict[str, Any]]:
        """Run inference on one BGR frame; returns YOLODetector-style dicts."""
        if self._target is None:
            raise RuntimeError("Call set_target() before detect()")

        results = self._model.predict(
            frame,
            imgsz=self._img_size,
            conf=self._confidence_threshold,
            device=self._device,
            verbose=False,
        )
        detections: list[dict[str, Any]] = []
        if not results or results[0].boxes is None:
            return detections
        result = results[0]
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            class_id = int(box.cls[0].item())
            detections.append(
                {
                    # Report the requested name, so the matcher compares like with like.
                    "class_name": self._target,
                    "class_id": class_id,
                    "confidence": round(float(box.conf[0].item()), 4),
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                }
            )
        return detections

    # ── Properties ────────────────────────────────────────────

    @property
    def confidence_threshold(self) -> float:
        return self._confidence_threshold

    @property
    def class_names(self) -> dict[int, str]:
        """Current searchable names: the target only (empty before set_target)."""
        return {0: self._target} if self._target else {}

    @property
    def vocabulary(self) -> list[str] | None:
        """Built-in vocabulary; always None for text-prompt models (any word)."""
        return None
