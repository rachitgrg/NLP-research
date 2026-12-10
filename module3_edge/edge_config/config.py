# edge_config/config.py
# ─────────────────────────────────────────────────────────────
# Module 3 (phase 2, TinyReach) – central configuration.
#
# Every phase-2 tunable lives here and can be overridden with an
# environment variable of the same name.  Don't scatter values in the
# code.  Plan: research/archive/paper_notes/WORK.md; direction: D-22.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import os
import sys
from pathlib import Path

from edge_training.classes import EDGE_CLASSES  # the 49 names; never re-typed elsewhere

# ── Roots ─────────────────────────────────────────────────────
MODULE_ROOT = Path(__file__).resolve().parent.parent       # module3_edge/
PROJECT_ROOT = MODULE_ROOT.parent                          # NLP-Research/
MODULE1_ROOT = PROJECT_ROOT / "module1_audio"
MODULE2_ROOT = PROJECT_ROOT / "module2_vision"

DATA_DIR = Path(os.environ.get("DATA_DIR", str(PROJECT_ROOT / "data")))
EDGE_DATA_DIR = Path(os.environ.get("EDGE_DATA_DIR", str(DATA_DIR / "edge_dataset")))


# ── Offline mode (D-16): same flags as module2_vision/config ───
# Set before Ultralytics / Hugging Face are imported, so entry points
# import this module first.  OFFLINE_MODE=false allows a download.
OFFLINE_MODE: bool = os.environ.get("OFFLINE_MODE", "true").lower() in ("true", "1", "yes")
OFFLINE_ENV_FLAGS: dict[str, str] = {"YOLO_OFFLINE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
if OFFLINE_MODE:
    for _name, _value in OFFLINE_ENV_FLAGS.items():
        os.environ.setdefault(_name, _value)


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


# ── Camera ────────────────────────────────────────────────────
CAMERA_INDEX: int = _env_int("CAMERA_INDEX", 0)
CAPTURE_WIDTH: int = _env_int("CAPTURE_WIDTH", 640)
CAPTURE_HEIGHT: int = _env_int("CAPTURE_HEIGHT", 480)
CAMERA_BACKEND: int = _env_int("CAMERA_BACKEND", 0)        # OpenCV backend (0 = auto, as module2)
CALIB_DIR = MODULE_ROOT / "edge_calib"                     # camera_<index>_<WxH>_<date>.json

# ── Distance and arrival ──────────────────────────────────────
# Within reach = estimated distance ≤ REACH_DISTANCE_M for
# ARRIVAL_CONFIRM_FRAMES frames in a row.
REACH_DISTANCE_M: float = _env_float("REACH_DISTANCE_M", 0.45)
ARRIVAL_CONFIRM_FRAMES: int = _env_int("ARRIVAL_CONFIRM_FRAMES", 5)

# Spoken distance buckets: (key, lower bound m, upper bound m).  A distance
# d belongs to the bucket with lower < d ≤ upper (the first one includes 0).
DISTANCE_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("within_reach", 0.0, REACH_DISTANCE_M),
    ("half_metre", REACH_DISTANCE_M, 0.75),
    ("one_metre", 0.75, 1.25),
    ("one_and_half_metres", 1.25, 1.75),
    ("two_metres", 1.75, 2.5),
    ("three_metres", 2.5, float("inf")),
)
BUCKET_HYSTERESIS_M: float = _env_float("BUCKET_HYSTERESIS_M", 0.10)

# ── Detector ──────────────────────────────────────────────────
EDGE_DETECTOR: str = os.environ.get("EDGE_DETECTOR", "yolo26n")
EDGE_IMGSZ: int = _env_int("EDGE_IMGSZ", 320)

# ── NYU Depth V2 → distance data (WORK.md M2, D-25) ─────────────
NYU_RAW_DIR = Path(os.environ.get("NYU_RAW_DIR", str(DATA_DIR / "raw" / "nyu_depth_v2")))   # downloads (read-only)
NYU_EDGE_DIR = Path(os.environ.get("NYU_EDGE_DIR", str(DATA_DIR / "nyu_edge")))             # images, instances.csv, camera.json
NYU_MIN_MASK_AREA_PX: int = _env_int("NYU_MIN_MASK_AREA_PX", 100)       # smaller instances are excluded
NYU_MIN_VALID_FRAC: float = _env_float("NYU_MIN_VALID_FRAC", 0.5)       # share of mask pixels with rawDepth > 0
NYU_VAL_FRACTION: float = _env_float("NYU_VAL_FRACTION", 0.15)          # of the training images, grouped by scene
NYU_SPLIT_SEED: int = _env_int("NYU_SPLIT_SEED", 0)
SIZE_TABLE_MIN_N: int = _env_int("SIZE_TABLE_MIN_N", 10)                # fewer instances → "size unknown"
NYU_MAX_DISTANCE_M: float = _env_float("NYU_MAX_DISTANCE_M", 5.0)        # D-26: farther instances dropped in v1
NYU_EDGE_VERSION_DIR = NYU_EDGE_DIR / "v1"                                 # frozen NYU-Edge v1 (M4)
SIZE_TABLE_PATH = MODULE_ROOT / "edge_data" / os.environ.get("SIZE_TABLE_FILE", "class_sizes_nyu_v2.csv")

# Distance bands for reporting (WORK.md M5): (name, lower m, upper m], first includes 0
DISTANCE_EVAL_BANDS: tuple[tuple[str, float, float], ...] = (
    ("lt_0.45", 0.0, 0.45), ("0.45-0.75", 0.45, 0.75), ("0.75-1.25", 0.75, 1.25),
    ("1.25-2", 1.25, 2.0), ("2-5", 2.0, 5.0), ("gt_5", 5.0, float("inf")),
)


# ── Distance model (WORK.md M5) ───────────────────────────────
# Close-range guard (user decision 2026-11-08): NYU-Edge v1 has no training
# instance closer than 0.72 m and only 6 below 0.75 m, so below
# CLOSE_RANGE_GUARD_M the learned correction is not trusted.
#   mode "prior": prior alone below the guard (D-29 / EXP-14 / EXP-20)
#   mode "blend": prior at/below CLOSE_RANGE_LOW_M, linear to the model at the guard
CLOSE_RANGE_GUARD_M: float = _env_float("CLOSE_RANGE_GUARD_M", 0.75)
CLOSE_RANGE_LOW_M: float = _env_float("CLOSE_RANGE_LOW_M", 0.45)
CLOSE_RANGE_GUARD_MODE: str = os.environ.get("CLOSE_RANGE_GUARD_MODE", "prior")
DISTANCE_RUNS_DIR = MODULE_ROOT / "edge_distance" / "runs"          # gitignored: model.pt + config.json
OWNCHECK_EDGE_MARGIN_PX: int = _env_int("OWNCHECK_EDGE_MARGIN_PX", 2)  # own camera: box this close = cut off


def distance_band(d: float) -> str:
    """Name of the DISTANCE_EVAL_BANDS band containing d (lower < d ≤ upper; 0 goes to the first)."""
    for name, lo, hi in DISTANCE_EVAL_BANDS:
        if (lo < d <= hi) or (d == 0.0 and lo == 0.0):
            return name
    raise ValueError(f"negative distance {d}")

# ── Own-camera check (WORK.md M3, OwnCheck) ─────────────────────
OWNCHECK_DIR = Path(os.environ.get("OWNCHECK_DIR", str(EDGE_DATA_DIR / "owncheck")))
# User decision 2026-11-08: 0.30 and 0.40 m added so within reach (≤ REACH_DISTANCE_M) is tested.
OWNCHECK_DISTANCES_M: tuple[float, ...] = tuple(
    float(v) for v in os.environ.get("OWNCHECK_DISTANCES_M", "0.30,0.40,0.50,0.75,1.00,1.50,2.00").split(","))
OWNCHECK_N_EMPTY: int = _env_int("OWNCHECK_N_EMPTY", 5)                 # placements with no object
RECORD_SECONDS: float = _env_float("RECORD_SECONDS", 2.0)               # per placement
RECORD_EVERY_N: int = _env_int("RECORD_EVERY_N", 3)                     # save every Nth frame
EDGE_WARN_MARGIN_PX: int = _env_int("EDGE_WARN_MARGIN_PX", 2)           # box this close to the frame edge = cut off
OWNCHECK_DETECTOR_WEIGHTS = Path(os.environ.get("OWNCHECK_DETECTOR_WEIGHTS",
                                                str(MODULE2_ROOT / "weights" / "yolo26n.pt")))
OWNCHECK_DETECT_IMGSZ: int = _env_int("OWNCHECK_DETECT_IMGSZ", 640)     # recorder warning + autolabel
OWNCHECK_DETECT_CONF: float = _env_float("OWNCHECK_DETECT_CONF", 0.10)
OWNCHECK_DETECTOR_DEVICE: str = os.environ.get("OWNCHECK_DETECTOR_DEVICE", "cpu")  # GPU stays free for training

def add_phase1_to_path() -> None:
    """Make module2_vision/ and module1_audio/ importable.

    Appended, not prepended (as module2's ``add_module1_to_path``): module3's
    own packages keep priority, and module2 comes before module1 because both
    have a ``pipeline`` package.
    """
    for root in (MODULE2_ROOT, MODULE1_ROOT):
        if str(root) not in sys.path:
            sys.path.append(str(root))
