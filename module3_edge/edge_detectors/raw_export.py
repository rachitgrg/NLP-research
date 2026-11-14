# edge_detectors/raw_export.py
# ─────────────────────────────────────────────────────────────
# Module 3 – run an exported board model on the PC, the way the Grove
# Vision AI V2 firmware will (WORK.md M7 step 3, EXP-16).
#
#   ExportedDetector(path, names, hw)   .onnx (onnxruntime) or .tflite
#                                       (ai_edge_litert, int8 or fp32)
#   image → fixed letterbox (edge_export.grove.letterbox) → model (six raw
#   outputs: box distances and class logits for strides 8/16/32) →
#   dequantise (int8) → decode_levels (anchors, xywh, sigmoid; the board's
#   CPU) → class-wise NMS (score ≥ 0.001, IoU 0.7, ≤ 300, the M6 settings)
#   → original pixels
#
# Same detect() contract as wrappers.py, so evaluate_detectors.py and
# detection_distance.py can score it unchanged.  `names` are the model's
# own class names (from the export manifest); classes outside the 49 are
# dropped by exact name, as in wrappers.name_map.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from edge_detectors.wrappers import MAX_DETECTIONS, NMS_IOU, SCORE_THRESHOLD, name_map
from edge_export.grove import (
    GROVE_INPUT_HW, decode, decode_levels, dequantize, level_shapes, letterbox, quantize, unletterbox_xyxy,
)
from edge_training.classes import EDGE_CLASSES


class ExportedDetector:
    def __init__(self, path: str | Path, names: Sequence[str], hw: tuple[int, int] = GROVE_INPUT_HW,
                 keep: Sequence[str] | None = None, threads: int = 4, strides: Sequence[int] = (8, 16, 32)):
        self.path, self.hw, self.strides, self.nc = Path(path), tuple(hw), tuple(strides), len(names)
        if self.nc == 4:
            raise ValueError("4 classes: box and class outputs would have the same shape")
        self.keep = list(keep) if keep is not None else list(EDGE_CLASSES)
        self.map = name_map(list(names), self.keep)
        if self.path.suffix == ".onnx":
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            self.sess = ort.InferenceSession(str(self.path), so, providers=["CPUExecutionProvider"])
            self.kind = "onnx"
        elif self.path.suffix == ".tflite":
            from ai_edge_litert.interpreter import Interpreter

            self.interp = Interpreter(model_path=str(self.path), num_threads=threads)
            self.interp.allocate_tensors()
            self.inp = self.interp.get_input_details()[0]
            self.outs = self.interp.get_output_details()
            self.kind = "tflite"
        else:
            raise ValueError(f"unsupported model file {self.path}")

    def _levels(self, tensors: list[np.ndarray], nchw: bool) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Sort raw outputs into per-level box (4 ch) and class (nc ch) maps, NCHW, by shape;
        other outputs (feature maps for the distance head) are ignored here."""
        boxes, logits = {}, {}
        sizes = {hw: i for i, hw in enumerate(level_shapes(self.hw, self.strides))}
        for t in tensors:
            t = t if nchw else t.transpose(0, 3, 1, 2)
            if t.ndim != 4 or t.shape[1] not in (4, self.nc):
                continue                                   # e.g. the distance head's feature maps
            lvl = sizes.get(tuple(t.shape[2:]))
            if lvl is None:
                raise ValueError(f"unexpected output shape {t.shape}")
            (boxes if t.shape[1] == 4 else logits)[lvl] = t
        if len(boxes) != len(self.strides) or len(logits) != len(self.strides):
            raise ValueError("missing level outputs")
        n = len(self.strides)
        return [boxes[i] for i in range(n)], [logits[i] for i in range(n)]

    def raw(self, x_nhwc: np.ndarray) -> np.ndarray:
        """(1, h, w, 3) float 0–1 → (1, 4 + nc, anchors) pixel xywh + scores."""
        if self.kind == "onnx":
            outs = self.sess.run(None, {self.sess.get_inputs()[0].name: x_nhwc.transpose(0, 3, 1, 2)})
            return decode_levels(*self._levels(outs, nchw=True), self.strides)
        scale, zp = self.inp["quantization"]
        x = quantize(x_nhwc, scale, zp, self.inp["dtype"]) if self.inp["dtype"] in (np.int8, np.uint8) else x_nhwc
        self.interp.set_tensor(self.inp["index"], x.astype(self.inp["dtype"]))
        self.interp.invoke()
        outs = []
        for d in self.outs:
            y = self.interp.get_tensor(d["index"])
            if d["dtype"] in (np.int8, np.uint8):
                y = dequantize(y, *d["quantization"])
            outs.append(y)
        return decode_levels(*self._levels(outs, nchw=False), self.strides)

    def detect(self, image: np.ndarray) -> list[dict]:
        x = letterbox(image, self.hw)[None]
        dets = decode(self.raw(x), SCORE_THRESHOLD, NMS_IOU, MAX_DETECTIONS)
        if len(dets) == 0:
            return []
        boxes = unletterbox_xyxy(dets[:, :4], self.hw, image.shape[:2])
        out = []
        for b, c, k in zip(boxes, dets[:, 4], dets[:, 5].astype(int)):
            if int(k) in self.map:
                j = self.map[int(k)]
                out.append({"class_name": self.keep[j], "class_id": j, "confidence": float(c),
                            "bbox": [float(v) for v in b]})
        return out
