# edge_calib/check_board_distance.py
# ─────────────────────────────────────────────────────────────
# Module 3 – end-to-end check of a calibration (WORK.md M1 3).
#
# Hold the checkerboard flat, facing the camera, at a tape-measured
# distance (default 100 cm from the lens).  The live view shows the
# pinhole estimate from the board's pixel size (edge_distance/priors.py).
#   SPACE  record the current estimate (median of the last 15 frames)
#   Q      quit
# Pass: estimate within ±15 % of the true distance (85–115 cm at 100 cm).
# Writes edge_calib/board_check_<date_time>.json next to the calibration.
#
# --pattern (inner corners, e.g. 7x7 for an 8 × 8 chess board) must match
# the board used for the calibration: the square size comes from the
# calibration JSON.  Without --pattern, the JSON's pattern_inner_corners
# is used.  For a square pattern the estimate uses the mean of the two
# board sides (see checkerboard.board_distance).
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_calib\check_board_distance.py --calib edge_calib\camera_0_640x480_<date>.json --true-cm 100
#   ..\.venv\Scripts\python edge_calib\check_board_distance.py --pattern 7x7 --calib edge_calib\camera_0_640x480_<date>.json --true-cm 100
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import sys
from collections import deque
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_calib.camera import open_camera  # noqa: E402
from edge_calib.checkerboard import PATTERN, board_distance, find_corners, load_calibration, parse_pattern  # noqa: E402
from edge_config.config import CALIB_DIR  # noqa: E402

TOLERANCE = 0.15


def resolve_pattern(calib: dict, requested: tuple[int, int] | None) -> tuple[int, int]:
    """The board pattern for the check: the calibration's, which --pattern must match if given."""
    calibrated = tuple(calib.get("pattern_inner_corners", PATTERN))
    if requested is not None and tuple(requested) != calibrated:
        raise SystemExit(f"--pattern {requested[0]}x{requested[1]} differs from the calibration's "
                         f"{calibrated[0]}x{calibrated[1]}; use the same board (its square size is in the JSON).")
    return calibrated  # type: ignore[return-value]


def check_result(estimate_m: float, true_m: float, tolerance: float = TOLERANCE) -> dict:
    error = (estimate_m - true_m) / true_m
    return {"estimate_m": round(estimate_m, 4), "true_m": true_m, "relative_error": round(error, 4),
            "tolerance": tolerance, "passed": abs(error) <= tolerance}


def main() -> None:
    parser = argparse.ArgumentParser(description="Check a calibration with the board at a known distance.")
    parser.add_argument("--calib", required=True)
    parser.add_argument("--true-cm", type=float, default=100.0)
    parser.add_argument("--pattern", type=parse_pattern, default=None, metavar="COLSxROWS",
                        help="inner corners of the board (default: the calibration's)")
    args = parser.parse_args()

    calib = load_calibration(args.calib)
    pattern = resolve_pattern(calib, args.pattern)
    width, height = calib["resolution"]
    cap = open_camera(calib["camera_index"], width, height)
    recent: deque = deque(maxlen=15)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("camera stopped delivering frames")
            corners = find_corners(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), pattern)
            text = "board not found"
            if corners is not None:
                est = board_distance(corners, calib["fx"], calib["fy"], calib["square_size_m"], pattern)
                recent.append(est["distance_m"])
                cv2.drawChessboardCorners(frame, pattern, corners, True)
                text = f"{est['distance_m'] * 100:.1f} cm (w {est['distance_w_m'] * 100:.1f}, h {est['distance_h_m'] * 100:.1f})"
            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"true {args.true_cm:.0f} cm | SPACE record | Q quit", (10, height - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.imshow("board distance check", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                return
            if key == ord(" ") and len(recent) >= 5:
                result = check_result(statistics.median(recent), args.true_cm / 100.0)
                stamp = dt.datetime.now()
                record = {**result, "n_frames": len(recent), "calibration": Path(args.calib).name,
                          "pattern_inner_corners": list(pattern),
                          "date": stamp.isoformat(timespec="seconds"),
                          "script": "module3_edge/edge_calib/check_board_distance.py"}
                out = CALIB_DIR / f"board_check_{stamp:%Y-%m-%d_%H%M%S}.json"
                out.write_text(json.dumps(record, indent=2), encoding="utf-8")
                print(f"{'PASS' if result['passed'] else 'FAIL'}: {result['estimate_m'] * 100:.1f} cm vs "
                      f"{args.true_cm:.0f} cm ({result['relative_error'] * 100:+.1f} %) -> {out}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
