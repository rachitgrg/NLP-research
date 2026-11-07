# edge_calib/checkerboard.py
# ─────────────────────────────────────────────────────────────
# Module 3 – checkerboard geometry and camera calibration (WORK.md M1 3).
#
# Pure functions (no camera, no window) used by make_checkerboard.py,
# calibrate_camera.py and check_board_distance.py, so they can be
# unit-tested with synthetic images and projected points.
#
# Pattern = inner corners (cols × rows), e.g. 9 × 6 → 10 × 7 squares;
# a wooden 8 × 8 chess board is 7 × 7.  A square pattern (cols == rows)
# looks the same turned by 90°, so OpenCV may return its corners in
# either orientation from view to view: intrinsics are unaffected (the
# grid maps onto itself), and board_distance() then uses the mean of the
# two sides so the result doesn't depend on which side is "width".
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

PATTERN: tuple[int, int] = (9, 6)       # inner corners (cols, rows)
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
MAX_RMS_PX = 1.0                         # accept a calibration only below this


def parse_pattern(text: str) -> tuple[int, int]:
    """'COLSxROWS' inner corners, e.g. '9x6' or '7x7' → (cols, rows); each ≥ 3."""
    parts = text.strip().lower().split("x")
    if len(parts) != 2 or not all(p.strip().isdigit() for p in parts):
        raise ValueError(f"pattern must look like COLSxROWS (inner corners), e.g. 9x6 or 7x7; got {text!r}")
    cols, rows = int(parts[0]), int(parts[1])
    if cols < 3 or rows < 3:
        raise ValueError(f"pattern needs at least 3 inner corners each way; got {text!r}")
    return cols, rows


def render_board(pattern: tuple[int, int] = PATTERN, square_px: int = 100, margin_px: int = 100) -> np.ndarray:
    """Greyscale image of a board with ``pattern`` inner corners (white margin)."""
    cols, rows = pattern[0] + 1, pattern[1] + 1
    img = np.full((rows * square_px + 2 * margin_px, cols * square_px + 2 * margin_px), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                y, x = margin_px + r * square_px, margin_px + c * square_px
                img[y:y + square_px, x:x + square_px] = 0
    return img


def object_points(pattern: tuple[int, int] = PATTERN, square_m: float = 0.025) -> np.ndarray:
    """3-D corner positions (metres) on the board plane z = 0, row-major like OpenCV."""
    cols, rows = pattern
    grid = np.zeros((rows * cols, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    return grid


def find_corners(gray: np.ndarray, pattern: tuple[int, int] = PATTERN) -> np.ndarray | None:
    """Sub-pixel inner corners (N × 1 × 2, float32), or None if the board isn't found."""
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if not found:
        return None
    refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUBPIX_CRITERIA)
    # OpenCV 5 returns N × 2, OpenCV 4 returned N × 1 × 2; keep one shape.
    return np.asarray(refined, np.float32).reshape(-1, 1, 2)


def calibrate(image_points: list[np.ndarray], image_size: tuple[int, int],
              pattern: tuple[int, int] = PATTERN, square_m: float = 0.025) -> dict:
    """
    Run cv2.calibrateCamera on the views.  ``image_size`` = (width, height).
    Returns fx, fy, cx, cy, dist (list), rms (px) and n_views.
    """
    if len(image_points) < 3:
        raise ValueError("need at least 3 views")
    obj = [object_points(pattern, square_m)] * len(image_points)
    rms, k, dist, _, _ = cv2.calibrateCamera(obj, image_points, image_size, None, None)
    return {
        "fx": float(k[0, 0]), "fy": float(k[1, 1]), "cx": float(k[0, 2]), "cy": float(k[1, 2]),
        "dist": [float(v) for v in np.ravel(dist)], "rms": float(rms), "n_views": len(image_points),
    }


def board_extent_px(corners: np.ndarray, pattern: tuple[int, int] = PATTERN) -> tuple[float, float]:
    """
    Mean pixel width (first → last corner along each row) and height (first →
    last corner along each column) of the inner-corner grid.
    """
    cols, rows = pattern
    pts = corners.reshape(rows, cols, 2)
    width = float(np.mean(np.linalg.norm(pts[:, -1] - pts[:, 0], axis=1)))
    height = float(np.mean(np.linalg.norm(pts[-1, :] - pts[0, :], axis=1)))
    return width, height


def board_distance(corners: np.ndarray, fx: float, fy: float, square_m: float,
                   pattern: tuple[int, int] = PATTERN) -> dict:
    """
    Pinhole distance to a board held flat and facing the camera: real size of
    the inner-corner grid ((cols-1) × square, (rows-1) × square) against its
    pixel size.  Returns the width- and height-based estimates and their mean.

    Square pattern (cols == rows): the corner order may be turned by 90°, so
    the grid's "width" can lie along the image's vertical axis.  Then both
    sides have the same real size, and the estimate uses the mean of the two
    pixel sides with the mean focal length ((fx + fy) / 2), which gives the
    same answer in either orientation.  distance_w_m / distance_h_m are then
    the per-side estimates with that mean focal length.
    """
    from edge_distance.priors import pinhole_distance, pinhole_distance_w

    cols, rows = pattern
    w_px, h_px = board_extent_px(corners, pattern)
    if cols == rows:
        side_m = (cols - 1) * square_m
        f = (fx + fy) / 2
        d_w = pinhole_distance(w_px, side_m, f)
        d_h = pinhole_distance(h_px, side_m, f)
        d = pinhole_distance((w_px + h_px) / 2, side_m, f)
        return {"distance_w_m": d_w, "distance_h_m": d_h, "distance_m": d, "width_px": w_px, "height_px": h_px,
                "square_pattern": True}
    d_w = pinhole_distance_w(w_px, (cols - 1) * square_m, fx)
    d_h = pinhole_distance(h_px, (rows - 1) * square_m, fy)
    return {"distance_w_m": d_w, "distance_h_m": d_h, "distance_m": (d_w + d_h) / 2, "width_px": w_px, "height_px": h_px,
            "square_pattern": False}


def load_calibration(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
