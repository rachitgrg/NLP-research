# edge_detectors/wrappers.py
# ─────────────────────────────────────────────────────────────
# Module 3 – one interface for every detector in the comparison
# (WORK.md M6 step 1, EXP-15).
#
#   det.detect(bgr_image) → [{"class_name", "class_id", "confidence",
#                             "bbox": [x1, y1, x2, y2]}]  (float pixels)
# Classes outside `keep` (default the 49 EDGE_CLASSES) are dropped;
# class_id is the index in `keep`.  Names are matched exactly; a model
# that lacks one of the 49 names raises (no guessed mapping).  Phase 1's
# best.pt knows only 15 classes and is built with keep = its own names.
#
# Same settings for every model: score threshold 0.001, at most 300
# detections per image (mAP needs the low threshold; the app's operating
# point, confidence 0.25, is applied by the evaluator).
#
#   UltralyticsDetector(path, imgsz)   pico-A, YOLO26n, YOLOv8n, best.pt
#   TorchvisionDetector(name)          ssdlite320, frcnn_r50_v2, frcnn_mnv3_320
#     (weights from torchvision's cache, TORCH_HOME; the first download
#      needs OFFLINE_MODE=false and the user's approval)
#
# For profiling: .torch_module() and .example_input() give the network
# and one input of the evaluated size.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np

from edge_config.config import MODULE2_ROOT, OFFLINE_MODE
from edge_training.classes import EDGE_CLASSES

SCORE_THRESHOLD = 0.001
MAX_DETECTIONS = 300
NMS_IOU = 0.7                      # Ultralytics val default (EXP-11); YOLO26 is NMS-free and ignores it

TORCHVISION_MODELS = {
    "ssdlite320": ("ssdlite320_mobilenet_v3_large", "SSDLite320_MobileNet_V3_Large_Weights"),
    "frcnn_r50_v2": ("fasterrcnn_resnet50_fpn_v2", "FasterRCNN_ResNet50_FPN_V2_Weights"),
    "frcnn_mnv3_320": ("fasterrcnn_mobilenet_v3_large_320_fpn", "FasterRCNN_MobileNet_V3_Large_320_FPN_Weights"),
}


def torchvision_checkpoint(url: str) -> Path:
    """Where torchvision keeps a weights file: TORCH_HOME/hub/checkpoints (TORCH_HOME defaults to
    module2_vision/weights/torch, next to the project's other weights)."""
    os.environ.setdefault("TORCH_HOME", str(MODULE2_ROOT / "weights" / "torch"))
    return Path(os.environ["TORCH_HOME"]) / "hub" / "checkpoints" / url.rsplit("/", 1)[-1]


def name_map(model_names: Sequence[str], keep: Sequence[str]) -> dict[int, int]:
    """Model class index → index in keep, by exact name; every name of keep must exist."""
    missing = [n for n in keep if n not in model_names]
    if missing:
        raise ValueError(f"model has no class named {missing}; not guessing a mapping")
    pos = {n: i for i, n in enumerate(keep)}
    return {i: pos[n] for i, n in enumerate(model_names) if n in pos}


class UltralyticsDetector:
    def __init__(self, path: str | Path, imgsz: int, keep: Sequence[str] | None = None, device: str = "cpu"):
        from ultralytics import YOLO

        self.path, self.imgsz, self.device = Path(path), imgsz, device
        self.model = YOLO(str(path))
        names = [self.model.names[i] for i in sorted(self.model.names)]
        self.keep = list(keep) if keep is not None else list(EDGE_CLASSES)
        self.map = name_map(names, self.keep)

    def detect(self, image: np.ndarray) -> list[dict]:
        r = self.model.predict(image, imgsz=self.imgsz, conf=SCORE_THRESHOLD, iou=NMS_IOU, max_det=MAX_DETECTIONS,
                               device=self.device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        out = []
        for b, c, k in zip(xyxy, conf, cls):
            if int(k) in self.map:
                j = self.map[int(k)]
                out.append({"class_name": self.keep[j], "class_id": j, "confidence": float(c),
                            "bbox": [float(v) for v in b]})
        return out

    def torch_module(self):
        """The network predict() really runs: AutoBackend's fused copy (YOLO26's one-to-many head removed).
        Exists after the first detect() call."""
        if self.model.predictor is None:
            raise RuntimeError("call detect() once first (Ultralytics builds the fused model lazily)")
        return self.model.predictor.model.model

    def example_input(self, height: int | None = None, width: int | None = None):
        import torch

        return torch.zeros(1, 3, height or self.imgsz, width or self.imgsz)


class TorchvisionDetector:
    def __init__(self, name: str, keep: Sequence[str] | None = None, device: str = "cpu", pretrained: bool = True):
        import torchvision.models.detection as tvd

        builder, weights_enum = TORCHVISION_MODELS[name]
        weights = getattr(tvd, weights_enum).DEFAULT
        if pretrained:
            ckpt = torchvision_checkpoint(weights.url)
            if not ckpt.is_file() and OFFLINE_MODE:
                raise SystemExit(f"{name}: {ckpt.name} is not in {ckpt.parent}; downloading it needs the user's "
                                 f"approval, then OFFLINE_MODE=false for that one run")
        self.name, self.device = name, device
        self.input_size = {"ssdlite320": 320, "frcnn_mnv3_320": 320}.get(name)   # None = the model's own resize
        if name == "ssdlite320":           # SSD's own argument names
            limits = {"score_thresh": SCORE_THRESHOLD, "detections_per_img": MAX_DETECTIONS}
        else:                              # Faster R-CNN
            limits = {"box_score_thresh": SCORE_THRESHOLD, "box_detections_per_img": MAX_DETECTIONS}
        self.model = getattr(tvd, builder)(weights=weights if pretrained else None, weights_backbone=None,
                                           **limits,
                                           **({} if pretrained else {"num_classes": len(weights.meta["categories"])}))
        self.model.eval().to(device)
        self.keep = list(keep) if keep is not None else list(EDGE_CLASSES)
        self.map = name_map(list(weights.meta["categories"]), self.keep)

    def _tensor(self, image: np.ndarray):
        import torch

        rgb = np.ascontiguousarray(image[:, :, ::-1])
        return torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(self.device)

    def detect(self, image: np.ndarray) -> list[dict]:
        import torch

        with torch.no_grad():
            r = self.model([self._tensor(image)])[0]
        out = []
        for b, c, k in zip(r["boxes"].cpu().numpy(), r["scores"].cpu().numpy(), r["labels"].cpu().numpy()):
            if int(k) in self.map:
                j = self.map[int(k)]
                out.append({"class_name": self.keep[j], "class_id": j, "confidence": float(c),
                            "bbox": [float(v) for v in b]})
        return out

    def torch_module(self):
        return self.model

    def example_input(self, height: int = 480, width: int = 640):
        import torch

        return [torch.zeros(3, height, width, device=self.device)]
