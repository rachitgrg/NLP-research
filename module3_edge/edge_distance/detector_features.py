# edge_distance/detector_features.py
# ─────────────────────────────────────────────────────────────
# Module 3 – image features for the distance head, taken from the
# detector itself (distance-head milestone, D-31 plan, EXP-20).
#
# The detector runs once per frame anyway.  Its two finest neck outputs
# (the Detect head's first two inputs: stride 8 and 16) are average-pooled
# inside each box, giving one vector per box (C_p3 + C_p4 values; pico-A
# r3: 32 + 64 = 96).  On the board the detector exports these maps as
# extra int8 outputs and the M55 does the pooling (a few thousand adds).
#
# Same input as the board: fixed 256 × 320 letterbox (edge_export.grove).
# Boxes are given in original-image pixels and mapped into the letterbox.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from edge_export.grove import GROVE_INPUT_HW, letterbox


def to_letterbox_xyxy(boxes: np.ndarray, orig_hw: tuple[int, int], hw: tuple[int, int] = GROVE_INPUT_HW) -> np.ndarray:
    """xyxy in original pixels → letterboxed input pixels (inverse of grove.unletterbox_xyxy)."""
    h0, w0 = orig_hw
    r = min(hw[0] / h0, hw[1] / w0)
    pad_x = (hw[1] - round(w0 * r)) / 2
    pad_y = (hw[0] - round(h0 * r)) / 2
    b = np.asarray(boxes, dtype=float).reshape(-1, 4).copy()
    b[:, [0, 2]] = b[:, [0, 2]] * r + pad_x
    b[:, [1, 3]] = b[:, [1, 3]] * r + pad_y
    return b


def box_pool(feat: np.ndarray, box: Sequence[float], stride: int) -> np.ndarray:
    """Mean of a (C, H, W) feature map over the cells whose centres lie inside the box (input pixels);
    if none does (a box smaller than one cell), the cell under the box centre."""
    c, h, w = feat.shape
    x1, y1, x2, y2 = box
    cx = (np.arange(w) + 0.5) * stride
    cy = (np.arange(h) + 0.5) * stride
    xs = np.nonzero((cx >= x1) & (cx <= x2))[0]
    ys = np.nonzero((cy >= y1) & (cy <= y2))[0]
    if len(xs) == 0 or len(ys) == 0:
        j = int(np.clip(((x1 + x2) / 2) // stride, 0, w - 1))
        i = int(np.clip(((y1 + y2) / 2) // stride, 0, h - 1))
        return feat[:, i, j].astype(np.float32)
    return feat[:, ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1].reshape(c, -1).mean(1).astype(np.float32)


class DetectorFeatures:
    """Hooks the detector's stride-8 and stride-16 neck outputs and pools them per box."""

    def __init__(self, weights: str | Path, hw: tuple[int, int] = GROVE_INPUT_HW, device: str = "cpu"):
        import torch
        from ultralytics import YOLO
        from ultralytics.nn.modules import Detect

        self.torch, self.hw, self.device = torch, tuple(hw), device
        self.weights = Path(weights)
        model = YOLO(str(weights)).model.float().eval().to(device)
        head = next(m for m in model.modules() if isinstance(m, Detect))
        self.layers = list(head.f)[:2]                       # P3, P4 inputs of the head
        self.strides = [int(s) for s in head.stride.tolist()[:2]]
        self._out: dict[int, "torch.Tensor"] = {}
        for k, idx in enumerate(self.layers):
            model.model[idx].register_forward_hook(self._hook(k))
        self.model = model
        with torch.no_grad():
            model(torch.zeros(1, 3, *self.hw, device=device))
        self.channels = [int(self._out[k].shape[1]) for k in range(2)]

    def _hook(self, k: int):
        def f(module, inputs, output):
            self._out[k] = output
        return f

    @property
    def dim(self) -> int:
        return sum(self.channels)

    def extract(self, image_bgr: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray:
        """(n, dim) pooled features for boxes in original-image pixels."""
        boxes = np.asarray(boxes_xyxy, dtype=float).reshape(-1, 4)
        if len(boxes) == 0:
            return np.zeros((0, self.dim), np.float32)
        x = letterbox(image_bgr, self.hw)
        t = self.torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].to(self.device)
        with self.torch.no_grad():
            self.model(t)
        maps = [self._out[k][0].float().cpu().numpy() for k in range(2)]
        lb = to_letterbox_xyxy(boxes, image_bgr.shape[:2], self.hw)
        return np.stack([np.concatenate([box_pool(m, b, s) for m, s in zip(maps, self.strides)]) for b in lb])


class ExportedDetectorFeatures:
    """Extracts and pools stride-8 and stride-16 neck maps from an exported ONNX/TFLite detector."""

    def __init__(self, path: str | Path, names: Sequence[str], hw: tuple[int, int] = GROVE_INPUT_HW,
                 strides: Sequence[int] = (8, 16, 32), threads: int = 4):
        from edge_detectors.raw_export import ExportedDetector

        self.det = ExportedDetector(path, names=names, hw=hw, threads=threads, strides=strides)
        if not self.det.has_features:
            raise SystemExit(f"{Path(path).name} does not export stride-8/16 neck feature maps (--with-features)")
        self.hw = tuple(hw)
        self.strides = [int(s) for s in strides[:2]]
        self._dim = self.det.feature_dim

    @property
    def dim(self) -> int:
        return self._dim

    def extract(self, image_bgr: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray:
        """(n, dim) pooled features for boxes in original-image pixels."""
        return self.det.extract_features(image_bgr, boxes_xyxy)
