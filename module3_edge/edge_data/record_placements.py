# edge_data/record_placements.py
# ─────────────────────────────────────────────────────────────
# Module 3 – own-camera check recorder (WORK.md M3 step 2).  The user runs it.
#
# Live view at the calibrated resolution (refuses another size), a centre
# line through the principal point (cx from the calibration), the next
# schedule row in large text, and a live YOLO26n box for the target class
# (CPU).  **Red warning when the box touches the image edge** (object cut
# off, e.g. at 0.30 m): move or turn the object until it goes away.
#
# Keys:  SPACE  record RECORD_SECONDS s, save every RECORD_EVERY_N-th frame
#        R      redo the last placement of this session (new attempt; old
#               frames are kept in their own a<k> folder)
#        S      skip the current placement
#        Q/ESC  save and quit (resumes at the first not-done row next time)
#
# Files (OWNCHECK_DIR = DATA_DIR/edge_dataset/owncheck, gitignored):
#   schedule.csv                 progress in column `done` (yes / skipped / "")
#   placements.csv               append-only, one row per attempt; the latest
#                                attempt of a placement is the valid one
#   <session>/<placement_id>/a<attempt>/f<NN>.jpg
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_data\record_placements.py --session S1 \
#       --camera-height-m 0.xx --surface-height-m 0.xx
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import (  # noqa: E402
    CALIB_DIR, EDGE_WARN_MARGIN_PX, MODULE_ROOT, OWNCHECK_DETECT_CONF, OWNCHECK_DETECT_IMGSZ,
    OWNCHECK_DETECTOR_DEVICE, OWNCHECK_DETECTOR_WEIGHTS, OWNCHECK_DIR, RECORD_EVERY_N, RECORD_SECONDS,
    add_phase1_to_path,
)
from edge_data.make_schedule import SCHEDULE_COLUMNS  # noqa: E402

PLACEMENT_COLUMNS = SCHEDULE_COLUMNS + ["session", "attempt", "camera_height_m", "surface_height_m", "n_frames",
                                        "edge_warning", "timestamp", "calib_file", "frames_dir", "notes"]


# ── pure helpers (tested) ─────────────────────────────────────
def target_box(detections: list[dict], class_name: str) -> dict | None:
    """Highest-confidence detection of class_name (detection dict contract), or None."""
    hits = [d for d in detections if d["class_name"] == class_name]
    return max(hits, key=lambda d: d["confidence"]) if hits else None


def box_touches_edge(bbox, width: int, height: int, margin: int = EDGE_WARN_MARGIN_PX) -> bool:
    """True if the box reaches within `margin` px of any image edge (object probably cut off)."""
    x1, y1, x2, y2 = bbox
    return x1 <= margin or y1 <= margin or x2 >= width - 1 - margin or y2 >= height - 1 - margin


def capture_frames(cap: Any, seconds: float, clock: Callable[[], float] = time.monotonic) -> list[np.ndarray]:
    """Read frames for `seconds`; returns every frame read."""
    frames, start = [], clock()
    while clock() - start < seconds:
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
    return frames


def latest_calibration(calib_dir: Path = CALIB_DIR) -> Path:
    files = sorted(calib_dir.glob("camera_*_*x*_*.json"))
    if not files:
        raise SystemExit(f"no calibration JSON in {calib_dir}")
    return files[-1]


class OwnCheckSession:
    """Schedule progress, frame saving and placements.csv; no camera or window here."""

    def __init__(self, root: Path, session: str, calib_file: str, camera_height_m: float, surface_height_m: float,
                 every_n: int = RECORD_EVERY_N, now: Callable[[], dt.datetime] = dt.datetime.now):
        self.root, self.session, self.calib_file = Path(root), session, calib_file
        self.camera_height_m, self.surface_height_m = camera_height_m, surface_height_m
        self.every_n, self.now = every_n, now
        self.schedule_path = self.root / "schedule.csv"
        self.placements_path = self.root / "placements.csv"
        if not self.schedule_path.is_file():
            raise SystemExit(f"{self.schedule_path} missing: run edge_data/make_schedule.py first")
        with open(self.schedule_path, newline="", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        self.history: list[str] = []          # placement ids handled in this session, in order

    # progress
    def next_row(self) -> dict | None:
        return next((r for r in self.rows if not r["done"]), None)

    def counts(self) -> tuple[int, int]:
        return sum(1 for r in self.rows if r["done"]), len(self.rows)

    def _row(self, pid: str) -> dict:
        return next(r for r in self.rows if r["placement_id"] == pid)

    def _save_schedule(self) -> None:
        tmp = self.schedule_path.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=SCHEDULE_COLUMNS)
            w.writeheader()
            w.writerows(self.rows)
        tmp.replace(self.schedule_path)

    def _attempt(self, pid: str) -> int:
        if not self.placements_path.is_file():
            return 1
        with open(self.placements_path, newline="", encoding="utf-8") as f:
            return 1 + sum(1 for r in csv.DictReader(f) if r["placement_id"] == pid)

    def _append(self, row: dict, status: str, attempt: int, n_frames: int, edge_warning: bool, frames_dir: str,
                notes: str) -> dict:
        out = {**{k: row[k] for k in SCHEDULE_COLUMNS}, "done": status, "session": self.session,
               "attempt": attempt, "camera_height_m": self.camera_height_m,
               "surface_height_m": self.surface_height_m, "n_frames": n_frames, "edge_warning": int(edge_warning),
               "timestamp": self.now().isoformat(timespec="seconds"), "calib_file": self.calib_file,
               "frames_dir": frames_dir, "notes": notes}
        new = not self.placements_path.is_file()
        with open(self.placements_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=PLACEMENT_COLUMNS)
            if new:
                w.writeheader()
            w.writerow(out)
        return out

    # actions
    def record(self, frames: list[np.ndarray], edge_warning: bool = False, notes: str = "",
               write_image: Callable[[str, np.ndarray], Any] | None = None) -> dict:
        row = self.next_row()
        if row is None:
            raise RuntimeError("schedule finished")
        if write_image is None:
            import cv2
            write_image = cv2.imwrite
        pid = row["placement_id"]
        attempt = self._attempt(pid)
        folder = self.root / self.session / pid / f"a{attempt}"
        folder.mkdir(parents=True, exist_ok=False)
        kept = frames[::self.every_n]
        for k, frame in enumerate(kept):
            write_image(str(folder / f"f{k:02d}.jpg"), frame)
        row["done"] = "yes"
        self._save_schedule()
        self.history.append(pid)
        return self._append(row, "yes", attempt, len(kept), edge_warning,
                            folder.relative_to(self.root).as_posix(), notes)

    def skip(self, notes: str = "skipped by user") -> dict:
        row = self.next_row()
        if row is None:
            raise RuntimeError("schedule finished")
        row["done"] = "skipped"
        self._save_schedule()
        self.history.append(row["placement_id"])
        return self._append(row, "skipped", self._attempt(row["placement_id"]), 0, False, "", notes)

    def redo_last(self) -> str | None:
        """Make the last placement of this session the next one again (its frames stay on disk)."""
        if not self.history:
            return None
        pid = self.history.pop()
        row = self._row(pid)
        row["done"] = ""
        # move it to the front of the pending rows so it comes next
        self.rows.remove(row)
        first_pending = next((i for i, r in enumerate(self.rows) if not r["done"]), len(self.rows))
        self.rows.insert(first_pending, row)
        self._save_schedule()
        return pid


# ── window (manual use) ───────────────────────────────────────
def _draw(frame: np.ndarray, row: dict | None, box: dict | None, warning: bool, cx: float, progress: tuple[int, int],
          message: str) -> np.ndarray:
    import cv2

    img = frame.copy()
    h, w = img.shape[:2]
    cv2.line(img, (int(round(cx)), 0), (int(round(cx)), h - 1), (255, 255, 0), 1)
    if box is not None:
        x1, y1, x2, y2 = box["bbox"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255) if warning else (0, 200, 0), 2)
        cv2.putText(img, f"{box['class_name']} {box['confidence']:.2f}", (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
    cv2.rectangle(img, (0, 0), (w, 64), (0, 0, 0), -1)
    if row is None:
        title = "ALL PLACEMENTS DONE - press Q"
    elif row["object_id"] == "empty":
        title = f"{row['placement_id']}  EMPTY: remove every object"
    else:
        title = f"{row['placement_id']}  {row['class_name']}  {float(row['distance_m']):.2f} m"
    cv2.putText(img, title, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(img, f"{progress[0]}/{progress[1]} done   SPACE record  R redo  S skip  Q quit   {message}",
                (8, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
    if warning:
        cv2.rectangle(img, (0, h - 40), (w, h), (0, 0, 200), -1)
        cv2.putText(img, "OBJECT CUT OFF AT IMAGE EDGE - move/turn it", (8, h - 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    elif row is not None and row["object_id"] != "empty" and box is None:
        cv2.putText(img, "target not detected (info only)", (8, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 220, 255), 1)
    return img


def _ask_float(value: float | None, prompt: str) -> float:
    while value is None:
        try:
            value = float(input(prompt).strip())
        except ValueError:
            print("  a number in metres, e.g. 0.95")
    return value


def main() -> None:
    import json

    import cv2

    parser = argparse.ArgumentParser(description="Record own-camera check placements.")
    parser.add_argument("--session", required=True, help="session name, e.g. S1")
    parser.add_argument("--calib", default=None, help="calibration JSON (default: latest in edge_calib/)")
    parser.add_argument("--camera-height-m", type=float, default=None, help="lens height above the floor")
    parser.add_argument("--surface-height-m", type=float, default=None, help="table surface height above the floor")
    parser.add_argument("--no-detector", action="store_true", help="no live box / edge warning")
    args = parser.parse_args()

    calib_path = Path(args.calib) if args.calib else latest_calibration()
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    width, height = calib["resolution"]
    cam_h = _ask_float(args.camera_height_m, "camera lens height above the floor (m): ")
    surf_h = _ask_float(args.surface_height_m, "table surface height above the floor (m): ")
    try:
        calib_rel = calib_path.resolve().relative_to(MODULE_ROOT).as_posix()
    except ValueError:
        calib_rel = str(calib_path)
    sess = OwnCheckSession(OWNCHECK_DIR, args.session, calib_rel, cam_h, surf_h)

    from edge_calib.camera import open_camera
    cap = open_camera(calib["camera_index"], width, height)       # raises if the size differs

    detector = None
    if not args.no_detector:
        add_phase1_to_path()
        from detection.yolo_detector import YOLODetector
        detector = YOLODetector(str(OWNCHECK_DETECTOR_WEIGHTS), OWNCHECK_DETECT_CONF, OWNCHECK_DETECT_IMGSZ,
                                OWNCHECK_DETECTOR_DEVICE)

    window, message = "OwnCheck recorder", ""
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                message = "camera read failed"
                continue
            row = sess.next_row()
            box, warning = None, False
            if detector is not None and row is not None and row["object_id"] != "empty":
                box = target_box(detector.detect(frame), row["class_name"])
                warning = box is not None and box_touches_edge(box["bbox"], width, height)
            cv2.imshow(window, _draw(frame, row, box, warning, calib["cx"], sess.counts(), message))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key == ord(" ") and row is not None:
                cv2.imshow(window, _draw(frame, row, box, warning, calib["cx"], sess.counts(), "RECORDING..."))
                cv2.waitKey(1)
                out = sess.record(capture_frames(cap, RECORD_SECONDS), edge_warning=warning)
                message = f"saved {out['placement_id']} a{out['attempt']}: {out['n_frames']} frames"
                print(message + (" (edge warning was on)" if warning else ""))
            elif key in (ord("r"), ord("R")):
                pid = sess.redo_last()
                message = f"redo {pid}" if pid else "nothing to redo"
                print(message)
            elif key in (ord("s"), ord("S")) and row is not None:
                out = sess.skip()
                message = f"skipped {out['placement_id']}"
                print(message)
    finally:
        cap.release()
        cv2.destroyAllWindows()
    done, total = sess.counts()
    print(f"{done}/{total} placements done; files in {OWNCHECK_DIR}")


if __name__ == "__main__":
    main()
