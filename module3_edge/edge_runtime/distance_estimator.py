# edge_runtime/distance_estimator.py
# ─────────────────────────────────────────────────────────────
# Module 3 – live distance for one detection (WORK.md M8 step 3).
#
#   estimate(class_name, bbox, confidence, frame) → metres or None
#
# None when the class has no typical size in the size table (WORK: then
# guidance is direction only and arrival falls back to the area rule).
#
#   GeometryDistance  M5 plain model: 17 box features (features.py) → log
#                     correction of the pinhole prior (EXP-14)
#   FeatureDistance   feature-aware head (EXP-20): + the detector's
#                     pooled neck features of the box (DetectorFeatures)
# Both apply the close-range guard (model.apply_guard; "prior" = D-29
# draft) and use the live camera's calibration (edge_calib), scaled if
# the frame size differs from the calibrated one.  Box edges: touching
# the image within OWNCHECK_EDGE_MARGIN_PX (the OwnCheck rule).
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from edge_config.config import CALIB_DIR, CLOSE_RANGE_GUARD_MODE, OWNCHECK_EDGE_MARGIN_PX, SIZE_TABLE_PATH
from edge_distance.features import FEATURE_NAMES, Camera, SizeTable, box_features
from edge_distance.model import apply_guard

DEFAULT_GUARD = CLOSE_RANGE_GUARD_MODE    # D-29 draft / EXP-14 on OwnCheck ("prior")


def latest_calibration(camera_index: int = 0, calib_dir: Path = CALIB_DIR) -> Path | None:
    files = sorted(calib_dir.glob(f"camera_{camera_index}_*x*_*.json"))
    return files[-1] if files else None


def camera_for_frame(calib: dict, width: int, height: int) -> Camera:
    """The calibrated camera, with fx/fy scaled if the live frame size differs (same field of view assumed)."""
    cam = Camera.from_calibration(calib)
    if (cam.width, cam.height) == (width, height):
        return cam
    return Camera(cam.fx * width / cam.width, cam.fy * height / cam.height, width, height)


def own_edges(bbox, width: int, height: int, margin: float = OWNCHECK_EDGE_MARGIN_PX) -> dict[str, bool]:
    x1, y1, x2, y2 = bbox
    return {"left": x1 <= margin, "right": x2 >= width - 1 - margin, "top": y1 <= margin, "bottom": y2 >= height - 1 - margin}


class _Base:
    name = "base"

    def __init__(self, calib: dict, sizes: SizeTable | None = None, guard: str = DEFAULT_GUARD):
        self.calib = calib
        self.sizes = sizes or SizeTable.load(SIZE_TABLE_PATH)
        self.guard = guard

    def known(self, class_name: str) -> bool:
        return self.sizes.get(class_name, "edge49").known

    def _geometry(self, class_name: str, bbox, confidence: float, width: int, height: int):
        size = self.sizes.get(class_name, "edge49")
        if not size.known:
            return None, None
        cam = camera_for_frame(self.calib, width, height)
        f = box_features(bbox, size, cam, confidence, edges=own_edges(bbox, width, height))
        prior = float(np.exp(f[12]))                          # log_prior_best
        return np.asarray(f, dtype=np.float32), prior


class GeometryDistance(_Base):
    """M5 plain MLP (edge_distance/runs/<stamp>_plain)."""

    name = "m5_plain"

    def __init__(self, run_dir: Path, calib: dict, sizes: SizeTable | None = None, guard: str = DEFAULT_GUARD):
        super().__init__(calib, sizes, guard)
        from edge_distance.eval_distance import load_model

        self.run = Path(run_dir)
        self.model = load_model(self.run)

    def estimate(self, class_name: str, bbox, confidence: float, frame: np.ndarray) -> float | None:
        h, w = frame.shape[:2]
        f, prior = self._geometry(class_name, bbox, confidence, w, h)
        if f is None:
            return None
        d = self.model.predict(f[None], np.array([prior]))
        return float(apply_guard(np.array([prior]), d, self.guard)[0])


class FeatureDistance(_Base):
    """Feature-aware head (edge_distance/runs/<stamp>_feathead) + the detector whose features it was trained on."""

    name = "feature_head"

    def __init__(self, run_dir: Path, detector_weights: Path, calib: dict, sizes: SizeTable | None = None,
                 guard: str = DEFAULT_GUARD, device: str = "cpu"):
        super().__init__(calib, sizes, guard)
        from edge_distance.detector_features import DetectorFeatures
        from edge_distance.eval_feature_head import load_feature_head

        self.run = Path(run_dir)
        self.model, self.cfg = load_feature_head(self.run)
        det_meta = self.cfg.get("detector") or {}
        det_sha = det_meta.get("sha256")
        weights_p = Path(detector_weights)
        if det_sha and weights_p.is_file():
            h = hashlib.sha256()
            with weights_p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != det_sha:
                raise SystemExit(
                    f"feature head {self.run.name} was trained on {det_meta.get('path', 'another detector')}, "
                    f"not {weights_p.name}"
                )
        self.features = DetectorFeatures(detector_weights, device=device)
        if self.features.dim != self.cfg["n_feat"]:
            raise SystemExit(f"feature head expects {self.cfg['n_feat']} detector features, "
                             f"{Path(detector_weights).name} gives {self.features.dim}")

    def estimate(self, class_name: str, bbox, confidence: float, frame: np.ndarray) -> float | None:
        h, w = frame.shape[:2]
        f, prior = self._geometry(class_name, bbox, confidence, w, h)
        if f is None:
            return None
        img = self.features.extract(frame, np.array([bbox], dtype=float))[0]
        d = self.model.predict(np.concatenate([f, img])[None], np.array([prior]))
        return float(apply_guard(np.array([prior]), d, self.guard)[0])


class ExportedFeatureDistance(_Base):
    """Feature-aware distance head using pooled neck maps from an ExportedDetector (no second PyTorch pass)."""

    name = "exported_feature_head"

    def __init__(self, exported_detector, calib: dict, head_tflite: Path | None = None,
                 feature_mean: np.ndarray | None = None, feature_std: np.ndarray | None = None,
                 run_dir: Path | None = None, sizes: SizeTable | None = None, guard: str = DEFAULT_GUARD):
        super().__init__(calib, sizes, guard)
        if not exported_detector.has_features:
            raise SystemExit(f"{exported_detector.path.name} has no neck features; export with --with-features")
        self.exported = exported_detector
        self._interp = None
        self.model = None
        if head_tflite is not None:
            from ai_edge_litert.interpreter import Interpreter

            if feature_mean is None or feature_std is None:
                raise ValueError("head_tflite requires feature_mean and feature_std")
            self.mean = np.asarray(feature_mean, dtype=np.float32)
            self.std = np.asarray(feature_std, dtype=np.float32)
            self._interp = Interpreter(model_path=str(head_tflite))
            self._interp.allocate_tensors()
            self._inp = self._interp.get_input_details()[0]
            self._out = self._interp.get_output_details()[0]
            expected_dim = int(self._inp["shape"][-1])
        else:
            from edge_distance.eval_feature_head import load_feature_head

            if run_dir is None:
                raise ValueError("pass head_tflite or run_dir")
            self.run = Path(run_dir)
            self.model, cfg = load_feature_head(self.run)
            expected_dim = int(cfg["n_geom"] + cfg["n_feat"])
        actual_dim = len(FEATURE_NAMES) + self.exported.feature_dim
        if actual_dim != expected_dim:
            raise SystemExit(f"feature head expects {expected_dim} inputs, exported detector yields {actual_dim}")

    def _predict_tflite(self, x: np.ndarray, prior: float) -> np.ndarray:
        from edge_export.grove import dequantize, quantize

        z = ((x - self.mean) / self.std).astype(np.float32)[None]
        if self._inp["dtype"] in (np.int8, np.uint8):
            z = quantize(z, *self._inp["quantization"], self._inp["dtype"])
        self._interp.set_tensor(self._inp["index"], z)
        self._interp.invoke()
        y = self._interp.get_tensor(self._out["index"])
        if self._out["dtype"] in (np.int8, np.uint8):
            y = dequantize(y, *self._out["quantization"])
        return np.array([prior * np.exp(float(np.asarray(y).reshape(-1)[0]))], dtype=np.float32)

    def estimate(self, class_name: str, bbox, confidence: float, frame: np.ndarray) -> float | None:
        h, w = frame.shape[:2]
        f, prior = self._geometry(class_name, bbox, confidence, w, h)
        if f is None:
            return None
        img = self.exported.extract_features(frame, np.array([bbox], dtype=float))[0]
        x = np.concatenate([f, img]).astype(np.float32)
        d = self._predict_tflite(x, prior) if self._interp is not None else self.model.predict(x[None], np.array([prior]))
        return float(apply_guard(np.array([prior]), d, self.guard)[0])


def load_calibration(path: Path | None) -> dict:
    if path is None or not Path(path).is_file():
        raise SystemExit("no camera calibration (edge_calib/camera_<index>_<WxH>_<date>.json); run calibrate_camera.py")
    return json.loads(Path(path).read_text(encoding="utf-8"))
