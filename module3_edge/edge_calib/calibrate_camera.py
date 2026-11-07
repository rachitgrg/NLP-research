# edge_calib/calibrate_camera.py
# ─────────────────────────────────────────────────────────────
# Module 3 – calibrate the camera with a checkerboard (WORK.md M1 3).
# The user runs it.  --pattern = inner corners: 9x6 (default, the printed
# checkerboard_9x6.png) or 7x7 (a wooden 8 × 8 chess board).
#
# Live view at CAPTURE_WIDTH × CAPTURE_HEIGHT.  Corners are drawn when the
# board is found.
#   SPACE  save this view (only when the board is found)
#   U      undo the last saved view
#   C      calibrate (needs --min-views views); saved only if rms < 1 px,
#          otherwise add more views and press C again
#   Q      quit without saving
# Aim for 15–20 views: near and far, tilted left/right/up/down, board in
# every part of the image.
#
# Output: edge_calib/camera_<index>_<WxH>_<date>.json with fx, fy, cx, cy,
# dist, rms, n_views, square_size_m, pattern_inner_corners, resolution,
# camera_name (+ script, OpenCV version, frames folder).  The saved views go to
# edge_calib/frames/<date_time>/ (gitignored) so the result can be re-run.
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_calib\calibrate_camera.py --square-mm 25.0 --camera-name "laptop webcam"
#   ..\.venv\Scripts\python edge_calib\calibrate_camera.py --pattern 7x7 --square-mm 50.0 --camera-name "laptop webcam"
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_calib.camera import open_camera  # noqa: E402
from edge_calib.checkerboard import MAX_RMS_PX, PATTERN, calibrate, find_corners, parse_pattern  # noqa: E402
from edge_config.config import CALIB_DIR, CAMERA_INDEX, CAPTURE_HEIGHT, CAPTURE_WIDTH  # noqa: E402


def calibration_record(result: dict, square_m: float, width: int, height: int, camera_index: int,
                       camera_name: str, frames_dir: str, pattern: tuple[int, int] = PATTERN) -> dict:
    """The JSON written for an accepted calibration."""
    return {
        **result,
        "square_size_m": square_m,
        "pattern_inner_corners": list(pattern),
        "resolution": [width, height],
        "camera_index": camera_index,
        "camera_name": camera_name,
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "script": "module3_edge/edge_calib/calibrate_camera.py",
        "opencv": cv2.__version__,
        "frames_dir": frames_dir,
    }


def calibration_path(camera_index: int, width: int, height: int, day: str | None = None) -> Path:
    day = day or dt.date.today().isoformat()
    return CALIB_DIR / f"camera_{camera_index}_{width}x{height}_{day}.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate the camera with a checkerboard.")
    parser.add_argument("--pattern", type=parse_pattern, default=PATTERN, metavar="COLSxROWS",
                        help="inner corners: 9x6 (printed board, default) or 7x7 (8x8 chess board)")
    parser.add_argument("--square-mm", type=float, required=True, help="measured side of one square, mm")
    parser.add_argument("--camera-name", required=True, help='e.g. "laptop webcam"')
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX)
    parser.add_argument("--min-views", type=int, default=15)
    args = parser.parse_args()

    out = calibration_path(args.camera, CAPTURE_WIDTH, CAPTURE_HEIGHT)
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten (rename it or calibrate tomorrow).")
    square_m = args.square_mm / 1000.0
    frames_dir = CALIB_DIR / "frames" / dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = open_camera(args.camera, CAPTURE_WIDTH, CAPTURE_HEIGHT)
    views: list = []
    message = "SPACE save view | U undo | C calibrate | Q quit"
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("camera stopped delivering frames")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners = find_corners(gray, args.pattern)
            shown = frame.copy()
            if corners is not None:
                cv2.drawChessboardCorners(shown, args.pattern, corners, True)
            cv2.putText(shown, f"views {len(views)}/{args.min_views}  board {'FOUND' if corners is not None else '-'}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(shown, message, (10, CAPTURE_HEIGHT - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.imshow("calibrate", shown)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("quit, nothing saved")
                return
            if key == ord(" ") and corners is not None:
                views.append(corners)
                cv2.imwrite(str(frames_dir / f"view_{len(views):02d}.png"), frame)
                message = f"saved view {len(views)}"
            elif key == ord("u") and views:
                (frames_dir / f"view_{len(views):02d}.png").unlink(missing_ok=True)
                views.pop()
                message = f"removed; {len(views)} views"
            elif key == ord("c"):
                if len(views) < args.min_views:
                    message = f"need {args.min_views} views, have {len(views)}"
                    continue
                result = calibrate(views, (CAPTURE_WIDTH, CAPTURE_HEIGHT), args.pattern, square_m)
                print(f"rms {result['rms']:.3f} px, fx {result['fx']:.1f}, fy {result['fy']:.1f}, "
                      f"cx {result['cx']:.1f}, cy {result['cy']:.1f}, {result['n_views']} views")
                if result["rms"] >= MAX_RMS_PX:
                    message = f"rms {result['rms']:.2f} >= {MAX_RMS_PX}: add more views, C again"
                    continue
                rel_frames = frames_dir.relative_to(CALIB_DIR.parent).as_posix()
                record = calibration_record(result, square_m, CAPTURE_WIDTH, CAPTURE_HEIGHT, args.camera,
                                            args.camera_name, rel_frames, args.pattern)
                out.write_text(json.dumps(record, indent=2), encoding="utf-8")
                print(f"saved {out}")
                return
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
