# edge_calib/make_checkerboard.py
# ─────────────────────────────────────────────────────────────
# Module 3 – write the calibration checkerboard (9 × 6 inner corners,
# i.e. 10 × 7 squares) as a PNG (WORK.md M1 3).
#
# Print it at 100 % (no "fit to page" if you can avoid it) or show it
# full-screen on a phone/tablet held flat.  Then measure ONE square with
# a ruler, in millimetres: that number goes to calibrate_camera.py
# --square-mm.  The pixel size of the PNG doesn't matter.
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_calib\make_checkerboard.py
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_calib.checkerboard import PATTERN, render_board  # noqa: E402

OUT = Path(__file__).resolve().parent / f"checkerboard_{PATTERN[0]}x{PATTERN[1]}.png"


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the calibration checkerboard PNG.")
    parser.add_argument("--square-px", type=int, default=120)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    img = render_board(PATTERN, args.square_px, margin_px=args.square_px)
    cv2.imwrite(args.out, img)
    print(f"{args.out}: {PATTERN[0]}x{PATTERN[1]} inner corners, {img.shape[1]}x{img.shape[0]} px")


if __name__ == "__main__":
    main()
