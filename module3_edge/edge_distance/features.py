# edge_distance/features.py
# ─────────────────────────────────────────────────────────────
# Module 3 – input features of the distance model (WORK.md M4 step 3,
# used in M5).  One vector per box; works for NYU instances (outline
# boxes, Kinect camera) and for live / OwnCheck boxes (own camera), so
# everything that depends on the camera goes through its fx, fy, size.
#
#   cx, cy, w, h        box centre and size, normalised by image size
#   aspect              w / h (pixels)
#   log_area            log of the normalised box area
#   edge_l/r/t/b        box touches that image edge (priors.touches_edge)
#   log_prior_h         log pinhole distance from the box height (m)
#   log_prior_w         log pinhole distance from the box width (m)
#   log_prior_best      log best_prior (height unless cut off top/bottom)
#   confidence          detector confidence (1.0 for ground-truth outlines)
#   size_h, size_w      the class's typical height / width (m), not one-hot,
#                       so classes the model never saw still get a distance
#   size_unknown        1 if the class has no size; then the median size
#                       over all classes with a size is used instead
#
# Size table: class_sizes_nyu_v<N>.csv (SIZE_TABLE_PATH).  Name space
# "nyu" for NYU training rows, "edge49" for detector classes at run time.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from edge_distance.priors import best_prior, pinhole_distance, pinhole_distance_w, touches_edge

FEATURE_NAMES: tuple[str, ...] = (
    "cx", "cy", "w", "h", "aspect", "log_area", "edge_l", "edge_r", "edge_t", "edge_b",
    "log_prior_h", "log_prior_w", "log_prior_best", "confidence", "size_h", "size_w", "size_unknown",
)


@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    width: int
    height: int

    @classmethod
    def from_nyu(cls, cam: dict) -> "Camera":
        """NYU camera.json (fx_rgb, fy_rgb, resolution)."""
        return cls(cam["fx_rgb"], cam["fy_rgb"], *cam["resolution"])

    @classmethod
    def from_calibration(cls, calib: dict) -> "Camera":
        """Our calibration JSON (edge_calib, fx, fy, resolution)."""
        return cls(calib["fx"], calib["fy"], *calib["resolution"])


@dataclass(frozen=True)
class Size:
    height_m: float
    width_m: float
    known: bool


class SizeTable:
    """Typical sizes per (name space, class); unknown classes get the median known size."""

    def __init__(self, rows: list[dict]):
        self._sizes: dict[tuple[str, str], Size] = {}
        for r in rows:
            if str(r["size_known"]) == "1":
                self._sizes[(r["name_space"], r["class_name"])] = Size(float(r["height_median_m"]),
                                                                       float(r["width_median_m"]), True)
        self._fallback: dict[str, Size] = {}
        for ns in {k[0] for k in self._sizes}:
            known = [s for (n, _), s in self._sizes.items() if n == ns]
            self._fallback[ns] = Size(median(s.height_m for s in known), median(s.width_m for s in known), False)

    @classmethod
    def load(cls, path: Path) -> "SizeTable":
        with open(path, newline="", encoding="utf-8") as f:
            return cls(list(csv.DictReader(line for line in f if not line.startswith("#"))))

    def get(self, class_name: str, name_space: str = "edge49") -> Size:
        if name_space not in self._fallback:
            raise KeyError(f"no sizes for name space {name_space!r}")
        return self._sizes.get((name_space, class_name), self._fallback[name_space])


def box_features(bbox: list[float] | tuple[float, ...], size: Size, cam: Camera, confidence: float = 1.0,
                 margin_px: float = 1.0) -> list[float]:
    """Feature vector (order FEATURE_NAMES) for one box [x1, y1, x2, y2] in pixels."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        raise ValueError(f"empty box {bbox}")
    W, H = cam.width, cam.height
    edges = touches_edge((x1, y1, x2, y2), W, H, margin_px)
    prior_h = pinhole_distance(bh, size.height_m, cam.fy)
    prior_w = pinhole_distance_w(bw, size.width_m, cam.fx)
    prior_best = best_prior((x1, y1, x2, y2), size.height_m, size.width_m, cam.fx, cam.fy, W, H, margin_px)
    return [
        (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, bw / W, bh / H, bw / bh, math.log(bw * bh / (W * H)),
        float(edges["left"]), float(edges["right"]), float(edges["top"]), float(edges["bottom"]),
        math.log(prior_h), math.log(prior_w), math.log(prior_best.distance_m), float(confidence),
        size.height_m, size.width_m, float(not size.known),
    ]
