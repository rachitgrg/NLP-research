# edge_calib/camera.py
# ─────────────────────────────────────────────────────────────
# Module 3 – open the camera at a fixed resolution.
#
# A calibration is valid only for the resolution it was made at, so every
# module3 script opens the camera through here and refuses to go on if
# the frames are not the requested size.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

from typing import Any

import cv2

from edge_config.config import CAMERA_BACKEND


def open_camera(index: int, width: int, height: int, backend: int = CAMERA_BACKEND,
                video_capture: Any = cv2.VideoCapture) -> Any:
    """Open camera ``index`` at width × height; raise RuntimeError if it can't deliver that size."""
    cap = video_capture(index, backend) if backend else video_capture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {index} (in use by another app?)")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        raise RuntimeError(f"Camera {index} opened but returned no frame")
    got = (frame.shape[1], frame.shape[0])
    if got != (width, height):
        cap.release()
        raise RuntimeError(f"Camera {index} gives {got[0]}x{got[1]}, not the requested {width}x{height}")
    return cap
