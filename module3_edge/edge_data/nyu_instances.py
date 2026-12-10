# edge_data/nyu_instances.py
# ─────────────────────────────────────────────────────────────
# Module 3 – pure-numpy helpers for NYU Depth V2 instances (WORK.md M2
# steps 3–5).  No .mat access here, so everything is unit-tested with
# small arrays.
#
# Conventions:
#   • images are H×W (480×640), 0-based pixel indices;
#   • box = [x1, y1, x2, y2] with x2/y2 one past the last mask pixel, so
#     box width = x2 − x1 = number of columns the mask spans;
#   • crop region = the valid projected-depth area from the toolbox's
#     get_projection_mask.m, converted to 0-based half-open ranges;
#   • distance = median rawDepth (metres, Kinect depth = Z along the
#     optical axis, not the straight-line range) over the mask pixels with
#     a reading (> 0).
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CropRegion:
    """0-based half-open: rows y0..y1-1, cols x0..x1-1."""
    y0: int
    y1: int
    x0: int
    x1: int


def parse_projection_mask(text: str) -> CropRegion:
    """Read `mask(r0:r1, c0:c1) = 1;` (MATLAB, 1-based, inclusive) from get_projection_mask.m."""
    m = re.search(r"mask\(\s*(\d+)\s*:\s*(\d+)\s*,\s*(\d+)\s*:\s*(\d+)\s*\)\s*=\s*1", text)
    if not m:
        raise ValueError("no `mask(r0:r1, c0:c1) = 1` line found")
    r0, r1, c0, c1 = (int(g) for g in m.groups())
    return CropRegion(y0=r0 - 1, y1=r1, x0=c0 - 1, x1=c1)


def parse_matlab_scalars(text: str) -> dict[str, float]:
    """Every `name = <number>;` line of a MATLAB script (e.g. camera_params.m)."""
    out = {}
    for m in re.finditer(r"^\s*([A-Za-z]\w*)\s*=\s*([-+]?\d[\d.]*(?:[eE][-+]?\d+)?)\s*;", text, re.MULTILINE):
        out[m.group(1)] = float(m.group(2))
    return out


def instance_pairs(labels: np.ndarray, instances: np.ndarray) -> list[tuple[int, int]]:
    """Unique (label, instance) pairs, dropping (0, 0), as get_instance_masks.m does.

    Pairs with label 0 and instance > 0 are kept here (the toolbox keeps
    them); the builder excludes them as unlabelled."""
    key = labels.astype(np.int64) * 65536 + instances.astype(np.int64)
    uniq = np.unique(key)
    return [(int(k // 65536), int(k % 65536)) for k in uniq if k != 0]


def mask_box(mask: np.ndarray) -> tuple[int, int, int, int]:
    """[x1, y1, x2, y2] of a non-empty boolean mask (x2, y2 exclusive)."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        raise ValueError("empty mask")
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def touches(box: tuple[int, int, int, int], crop: CropRegion) -> dict[str, bool]:
    """Box reaches the crop edge (or beyond it, up to the image edge) on each side."""
    x1, y1, x2, y2 = box
    return {"touches_left": x1 <= crop.x0, "touches_right": x2 >= crop.x1,
            "touches_top": y1 <= crop.y0, "touches_bottom": y2 >= crop.y1}


def in_crop(box: tuple[int, int, int, int], crop: CropRegion) -> bool:
    """Whole box inside the valid projected-depth region."""
    x1, y1, x2, y2 = box
    return x1 >= crop.x0 and y1 >= crop.y0 and x2 <= crop.x1 and y2 <= crop.y1


def depth_stats(raw_depth: np.ndarray, mask: np.ndarray) -> tuple[float | None, float]:
    """(median rawDepth over mask pixels with a reading > 0, valid fraction of the mask)."""
    vals = raw_depth[mask]
    if vals.size == 0:
        return None, 0.0
    valid = vals[vals > 0]
    frac = float(valid.size / vals.size)
    return (float(np.median(valid)) if valid.size else None), frac


def exclusion_reason(label: int, area: int, valid_frac: float, min_area: int, min_valid: float) -> str:
    """'' if kept, else the first failing reason."""
    if label == 0:
        return "unlabelled"
    if area < min_area:
        return "mask_area_lt_min"
    if valid_frac < min_valid:
        return "valid_frac_lt_min"
    return ""


def scene_grouped_val(train_scenes: dict[int, str], fraction: float, seed: int) -> set[int]:
    """Image indices of a validation part taken from the training images by whole scene.

    Scenes are shuffled with `seed`; whole scenes are added until the val
    part holds at least `fraction` of the training images."""
    scenes = sorted(set(train_scenes.values()))
    rng = np.random.default_rng(seed)
    order = [scenes[i] for i in rng.permutation(len(scenes))]
    target = fraction * len(train_scenes)
    by_scene: dict[str, list[int]] = {}
    for idx, sc in train_scenes.items():
        by_scene.setdefault(sc, []).append(idx)
    val: set[int] = set()
    for sc in order:
        if len(val) >= target:
            break
        val.update(by_scene[sc])
    return val


def real_size_m(box_px: float, distance_m: float, focal_px: float) -> float:
    """Pinhole inverse: real extent = pixel extent × distance ÷ focal length."""
    return box_px * distance_m / focal_px
