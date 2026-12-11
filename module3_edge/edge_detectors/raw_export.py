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
from edge_distance.detector_features import box_pool, to_letterbox_xyxy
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
        self.last_feature_maps: dict[int, np.ndarray] = {}
        self.last_orig_hw: tuple[int, int] | None = None
        self._last_image: np.ndarray | None = None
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
                continue
            (boxes if t.shape[1] == 4 else logits)[lvl] = t
        if len(boxes) != len(self.strides) or len(logits) != len(self.strides):
            raise ValueError("missing level outputs")
        n = len(self.strides)
        return [boxes[i] for i in range(n)], [logits[i] for i in range(n)]

    def _feature_maps(self, tensors: list[np.ndarray], nchw: bool) -> dict[int, np.ndarray]:
        """Extract stride-8 and stride-16 neck maps as NCHW (C, H, W) float32 arrays when exported."""
        feat_strides = tuple(self.strides[:2])
        feat_shapes = {hw: int(s) for s, hw in zip(feat_strides, level_shapes(self.hw, feat_strides))}
        maps: dict[int, np.ndarray] = {}
        for t in tensors:
            if t.ndim != 4:
                continue
            if nchw:
                if tuple(t.shape[2:]) in feat_shapes and t.shape[1] not in (4, self.nc):
                    maps[feat_shapes[tuple(t.shape[2:])]] = np.asarray(t[0], dtype=np.float32)
            else:
                # onnx2tf keeps raw neck outputs NCHW while Detect head outputs are NHWC; support both.
                if tuple(t.shape[2:]) in feat_shapes and t.shape[1] not in (4, self.nc):
                    maps[feat_shapes[tuple(t.shape[2:])]] = np.asarray(t[0], dtype=np.float32)
                elif tuple(t.shape[1:3]) in feat_shapes and t.shape[3] not in (4, self.nc):
                    maps[feat_shapes[tuple(t.shape[1:3])]] = np.asarray(t.transpose(0, 3, 1, 2)[0], dtype=np.float32)
        return maps

    def _run_outputs(self, x_nhwc: np.ndarray) -> tuple[list[np.ndarray], bool]:
        if self.kind == "onnx":
            outs = self.sess.run(None, {self.sess.get_inputs()[0].name: x_nhwc.transpose(0, 3, 1, 2)})
            return outs, True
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
        return outs, False

    @property
    def has_features(self) -> bool:
        """True if the loaded model exports stride-8 and stride-16 neck feature maps."""
        if self.kind == "onnx":
            outs = [o.shape for o in self.sess.get_outputs()]
            return len(self._feature_maps([np.empty([1 if d is None else int(d) for d in s], np.float32)
                                           for s in outs], nchw=True)) == 2
        outs = [np.empty(d["shape"], np.float32) for d in self.outs]
        return len(self._feature_maps(outs, nchw=False)) == 2

    def raw(self, x_nhwc: np.ndarray) -> np.ndarray:
        """(1, h, w, 3) float 0–1 → (1, 4 + nc, anchors) pixel xywh + scores."""
        outs, nchw = self._run_outputs(x_nhwc)
        self.last_feature_maps = self._feature_maps(outs, nchw=nchw)
        return decode_levels(*self._levels(outs, nchw=nchw), self.strides)

    def pool_features(self, boxes_xyxy: np.ndarray, orig_hw: tuple[int, int],
                      feature_maps: dict[int, np.ndarray] | None = None) -> np.ndarray:
        """Pool stride-8 and stride-16 neck maps for boxes in original-image pixels."""
        boxes = np.asarray(boxes_xyxy, dtype=float).reshape(-1, 4)
        maps = self.last_feature_maps if feature_maps is None else feature_maps
        feat_strides = tuple(int(s) for s in self.strides[:2])
        if len(maps) != len(feat_strides) or any(s not in maps for s in feat_strides):
            raise ValueError(f"{self.path.name} does not export stride {feat_strides} neck feature maps")
        dim = sum(int(maps[s].shape[0]) for s in feat_strides)
        if len(boxes) == 0:
            return np.zeros((0, dim), np.float32)
        lb = to_letterbox_xyxy(boxes, orig_hw, self.hw)
        return np.stack([np.concatenate([box_pool(maps[s], b, s) for s in feat_strides]) for b in lb]).astype(np.float32)

    def extract_features(self, image: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray:
        """Run the exported model once (reusing maps if `image` was just run) and return pooled neck features."""
        boxes = np.asarray(boxes_xyxy, dtype=float).reshape(-1, 4)
        if len(boxes) == 0:
            return self.pool_features(boxes, image.shape[:2], self.last_feature_maps) if self.last_feature_maps \
                else np.zeros((0, self.feature_dim), np.float32)
        if image is self._last_image and self.last_feature_maps:
            return self.pool_features(boxes, image.shape[:2], self.last_feature_maps)
        outs, nchw = self._run_outputs(letterbox(image, self.hw)[None])
        self.last_feature_maps = self._feature_maps(outs, nchw=nchw)
        self.last_orig_hw = tuple(image.shape[:2])
        self._last_image = image
        return self.pool_features(boxes, image.shape[:2], self.last_feature_maps)

    @property
    def feature_dim(self) -> int:
        feat_strides = tuple(int(s) for s in self.strides[:2])
        if len(self.last_feature_maps) == 2:
            return sum(int(self.last_feature_maps[s].shape[0]) for s in feat_strides)
        if self.kind == "onnx":
            shapes = [np.empty([1 if d is None else int(d) for d in o.shape], np.float32) for o in self.sess.get_outputs()]
            maps = self._feature_maps(shapes, nchw=True)
        else:
            maps = self._feature_maps([np.empty(d["shape"], np.float32) for d in self.outs], nchw=False)
        return sum(int(maps[s].shape[0]) for s in feat_strides)

    def detect(self, image: np.ndarray) -> list[dict]:
        x = letterbox(image, self.hw)[None]
        self.last_orig_hw = tuple(image.shape[:2])
        self._last_image = image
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
