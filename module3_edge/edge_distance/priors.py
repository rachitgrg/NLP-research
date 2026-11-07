# edge_distance/priors.py
# ─────────────────────────────────────────────────────────────
# Module 3 – physics prior for distance (pinhole camera model).
#
#   distance = real size (m) × focal length (px) / box size (px)
#
# Height uses fy, width uses fx (both from the camera calibration).
# best_prior() picks the height estimate unless the box is cut off at
# the top or bottom of the frame (then its height is not the object's
# height), in which case it uses the width estimate.
# Baselines B1/B2 of the distance experiment (WORK.md M5) are these
# functions; the learned model predicts a correction on top of them.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

from dataclasses import dataclass


def pinhole_distance(box_h_px: float, real_h_m: float, fy: float) -> float:
    """Distance (m) from the box height in pixels, the real height and fy."""
    if box_h_px <= 0 or real_h_m <= 0 or fy <= 0:
        raise ValueError(f"need positive values, got box_h_px={box_h_px}, real_h_m={real_h_m}, fy={fy}")
    return real_h_m * fy / box_h_px


def pinhole_distance_w(box_w_px: float, real_w_m: float, fx: float) -> float:
    """Distance (m) from the box width in pixels, the real width and fx."""
    if box_w_px <= 0 or real_w_m <= 0 or fx <= 0:
        raise ValueError(f"need positive values, got box_w_px={box_w_px}, real_w_m={real_w_m}, fx={fx}")
    return real_w_m * fx / box_w_px


@dataclass(frozen=True)
class Prior:
    distance_m: float
    source: str          # "height" or "width"


def touches_edge(bbox: list[float] | tuple[float, ...], image_w: int, image_h: int,
                 margin_px: float = 1.0) -> dict[str, bool]:
    """Which image edges the box [x1, y1, x2, y2] touches (within margin_px)."""
    x1, y1, x2, y2 = bbox
    return {
        "left": x1 <= margin_px,
        "right": x2 >= image_w - margin_px,
        "top": y1 <= margin_px,
        "bottom": y2 >= image_h - margin_px,
    }


def best_prior(bbox: list[float] | tuple[float, ...], real_h_m: float, real_w_m: float,
               fx: float, fy: float, image_w: int, image_h: int, margin_px: float = 1.0) -> Prior:
    """
    Height-based estimate, unless the box touches the top or bottom edge;
    then the width-based estimate.  (If it touches both a vertical and a
    horizontal edge, height is still the default: neither is reliable.)
    """
    x1, y1, x2, y2 = bbox
    edges = touches_edge(bbox, image_w, image_h, margin_px)
    if (edges["top"] or edges["bottom"]) and not (edges["left"] or edges["right"]):
        return Prior(pinhole_distance_w(x2 - x1, real_w_m, fx), "width")
    return Prior(pinhole_distance(y2 - y1, real_h_m, fy), "height")
