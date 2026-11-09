# edge_data/review_boxes.py
# ─────────────────────────────────────────────────────────────
# Module 3 – own-camera check: the user reviews the automatic boxes
# (WORK.md M3 step 6).  The user runs it.
#
# Object placements (P01–P28): frame 1 (f00) of the valid attempt, with
# every box of the target class on it.  The box autolabel.py chose is
# selected first (green); other candidates are yellow.
#   A  accept the selected box        N  select the next candidate
#   D  draw the box yourself (drag, then ENTER; C cancels)
#   X  unusable (object not visible / not identifiable)
# Empty placements (E01–E05): frame 1, each detection that is not ignored
# (`person`) is shown in turn:
#   F  false alarm (nothing of that class there)
#   O  a real object of that class is in the scene (e.g. the side-table cup)
# Always:  Q / ESC  stop; progress is kept.  Run again with the same
#          --out file to continue where you stopped.
#
# Output: OWNCHECK_DIR/<session>/labels_reviewed_<stamp>.csv (new file;
# labels_*.csv is never edited), one row per decision, appended as you go.
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_data\review_boxes.py --session S1
#   (--labels <labels_*.csv> to choose a labelling run; default the latest)
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import OWNCHECK_DIR  # noqa: E402
from edge_data.autolabel import IGNORED_CLASSES  # noqa: E402

REVIEW_COLUMNS = ["placement_id", "frame_path", "kind", "class_name", "distance_m", "x1", "y1", "x2", "y2",
                  "conf", "det_class", "review", "labels_file", "timestamp"]
FIRST_FRAME = "f00.jpg"


# ── pure logic (tested) ───────────────────────────────────────
def _box(d: dict) -> list[int]:
    return [int(float(d[k])) for k in ("x1", "y1", "x2", "y2")]


def build_items(labels: list[dict], detections: list[dict]) -> list[dict]:
    """One review item per placement: frame 1 and its candidate boxes, in placement order."""
    items, seen = [], set()
    for r in labels:
        if not r["frame_path"].endswith("/" + FIRST_FRAME) or r["placement_id"] in seen:
            continue
        pid, fp = r["placement_id"], r["frame_path"]
        seen.add(pid)
        frame_dets = [d for d in detections if d["frame_path"] == fp]
        if r["class_name"]:                                       # object placement
            cands = [d for d in frame_dets if d["det_class"] == r["class_name"]]
            if r["status"] == "detected":                         # autolabel's choice first
                chosen = _box(r)
                cands.sort(key=lambda d: _box(d) != chosen)
            items.append({"placement_id": pid, "frame_path": fp, "kind": "object", "class_name": r["class_name"],
                          "distance_m": r["distance_m"], "candidates": cands})
        else:                                                     # empty placement
            cands = [d for d in frame_dets if d["det_class"] not in IGNORED_CLASSES]
            items.append({"placement_id": pid, "frame_path": fp, "kind": "empty", "class_name": "",
                          "distance_m": "", "candidates": cands})
    return items


class Review:
    """Walks the items and turns key presses into output rows; no window here."""

    def __init__(self, items: list[dict], labels_file: str, done_keys: set[tuple[str, str]] | None = None,
                 now=dt.datetime.now):
        self.items, self.labels_file, self.now = items, labels_file, now
        self.done = set(done_keys or ())
        self.i, self.k = 0, 0                     # item index, candidate index
        self._skip_done()

    @staticmethod
    def key_of(item: dict, k: int) -> tuple[str, str]:
        return (item["placement_id"], "object" if item["kind"] == "object" else f"det{k}")

    def _item_done(self, item: dict) -> bool:
        if item["kind"] == "object":
            return self.key_of(item, 0) in self.done
        return all(self.key_of(item, k) in self.done for k in range(len(item["candidates"]))) and \
            (item["candidates"] or (item["placement_id"], "none") in self.done)

    def _skip_done(self) -> None:
        while self.i < len(self.items):
            item = self.items[self.i]
            if item["kind"] == "empty":
                while self.k < len(item["candidates"]) and self.key_of(item, self.k) in self.done:
                    self.k += 1
                if self.k >= len(item["candidates"]) and item["candidates"]:
                    self.i, self.k = self.i + 1, 0
                    continue
            if self._item_done(item):
                self.i, self.k = self.i + 1, 0
                continue
            return

    @property
    def current(self) -> dict | None:
        return self.items[self.i] if self.i < len(self.items) else None

    def selected(self) -> dict | None:
        item = self.current
        if item is None or not item["candidates"]:
            return None
        return item["candidates"][self.k % len(item["candidates"])]

    def _row(self, item: dict, box: list[int] | None, conf, det_class: str, review: str) -> dict:
        x1, y1, x2, y2 = box if box else ("", "", "", "")
        return {"placement_id": item["placement_id"], "frame_path": item["frame_path"], "kind": item["kind"],
                "class_name": item["class_name"], "distance_m": item["distance_m"], "x1": x1, "y1": y1, "x2": x2,
                "y2": y2, "conf": conf, "det_class": det_class, "review": review, "labels_file": self.labels_file,
                "timestamp": self.now().isoformat(timespec="seconds")}

    def _finish(self, item: dict, key: tuple[str, str], row: dict, next_item: bool) -> dict:
        self.done.add(key)
        if next_item:
            self.i, self.k = self.i + 1, 0
        else:
            self.k += 1
        self._skip_done()
        return row

    def next_candidate(self) -> None:
        item = self.current
        if item and item["kind"] == "object" and item["candidates"]:
            self.k = (self.k + 1) % len(item["candidates"])

    def accept(self) -> dict | None:
        item, sel = self.current, self.selected()
        if item is None or item["kind"] != "object" or sel is None:
            return None
        review = "accepted" if self.k == 0 else f"candidate_{self.k}"
        return self._finish(item, self.key_of(item, 0),
                            self._row(item, _box(sel), sel["conf"], sel["det_class"], review), True)

    def drawn(self, box: list[int]) -> dict | None:
        item = self.current
        if item is None or item["kind"] != "object":
            return None
        return self._finish(item, self.key_of(item, 0), self._row(item, box, "", "", "redrawn"), True)

    def unusable(self) -> dict | None:
        item = self.current
        if item is None or item["kind"] != "object":
            return None
        return self._finish(item, self.key_of(item, 0), self._row(item, None, "", "", "unusable"), True)

    def judge(self, real_object: bool) -> dict | None:
        """Empty placement: the selected detection is a real object (True) or a false alarm (False)."""
        item, sel = self.current, self.selected()
        if item is None or item["kind"] != "empty" or sel is None:
            return None
        last = self.k + 1 >= len(item["candidates"])
        return self._finish(item, self.key_of(item, self.k),
                            self._row(item, _box(sel), sel["conf"], sel["det_class"],
                                      "real_object" if real_object else "false_alarm"), last)

    def confirm_empty(self) -> dict | None:
        """Empty placement with no detection on frame 1: record that and move on."""
        item = self.current
        if item is None or item["kind"] != "empty" or item["candidates"]:
            return None
        return self._finish(item, (item["placement_id"], "none"), self._row(item, None, "", "", "no_detection"), True)


def read_done(out_path: Path) -> set[tuple[str, str]]:
    """Decisions already in an output file (to continue a review)."""
    if not out_path.is_file():
        return set()
    done = set()
    with open(out_path, newline="", encoding="utf-8") as f:
        per_pid: dict[str, int] = {}
        for r in csv.DictReader(f):
            if r["kind"] == "object":
                done.add((r["placement_id"], "object"))
            elif r["review"] == "no_detection":
                done.add((r["placement_id"], "none"))
            else:
                k = per_pid.get(r["placement_id"], 0)
                done.add((r["placement_id"], f"det{k}"))
                per_pid[r["placement_id"]] = k + 1
    return done


def append_row(out_path: Path, row: dict) -> None:
    new = not out_path.is_file()
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


# ── window (manual use) ───────────────────────────────────────
def _draw(img, rev: Review, n_done: int, n_total: int):
    import cv2

    out = img.copy()
    item, sel = rev.current, rev.selected()
    for d in item["candidates"]:
        x1, y1, x2, y2 = _box(d)
        is_sel = d is sel
        colour = (0, 220, 0) if is_sel else (0, 220, 255)
        if item["kind"] == "empty" and is_sel:
            colour = (0, 0, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 3 if is_sel else 1)
        cv2.putText(out, f"{d['det_class']} {float(d['conf']):.2f}", (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
    cv2.rectangle(out, (0, 0), (out.shape[1], 64), (0, 0, 0), -1)
    if item["kind"] == "object":
        title = f"{item['placement_id']}  {item['class_name']}  {float(item['distance_m']):.2f} m"
        keys = ("A accept  N next box  D draw  X unusable  Q quit" if item["candidates"]
                else "NOT DETECTED:  D draw  X unusable  Q quit")
    else:
        title = f"{item['placement_id']}  EMPTY"
        keys = ("red box:  F false alarm  O real object  Q quit" if item["candidates"]
                else "no detection:  SPACE next  Q quit")
    cv2.putText(out, title, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(out, f"{n_done}/{n_total}   {keys}", (8, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return out


def latest_labels(session_dir: Path) -> Path:
    files = sorted(session_dir.glob("labels_20*.csv"))
    if not files:
        raise SystemExit(f"no labels_*.csv in {session_dir}: run edge_data/autolabel.py first")
    return files[-1]


def main(argv: list[str] | None = None) -> int:
    import cv2

    ap = argparse.ArgumentParser(description="Review the own-camera check boxes.")
    ap.add_argument("--session", required=True)
    ap.add_argument("--labels", type=Path, default=None, help="labels_<stamp>.csv (default: latest)")
    ap.add_argument("--out", type=Path, default=None, help="existing output file to continue")
    args = ap.parse_args(argv)

    session_dir = OWNCHECK_DIR / args.session
    lpath = args.labels or latest_labels(session_dir)
    dpath = lpath.with_name(lpath.name.replace("labels_", "detections_", 1))
    with open(lpath, newline="", encoding="utf-8") as f:
        labels = list(csv.DictReader(f))
    with open(dpath, newline="", encoding="utf-8") as f:
        detections = list(csv.DictReader(f))
    out = args.out or session_dir / f"labels_reviewed_{dt.datetime.now().strftime('%Y-%m-%d_%H%M%S')}.csv"
    rev = Review(build_items(labels, detections), lpath.name, read_done(out))
    total = len(rev.items)

    window = "OwnCheck review"
    cv2.namedWindow(window)
    while rev.current is not None:
        item = rev.current
        img = cv2.imread(str(OWNCHECK_DIR / item["frame_path"]))
        if img is None:
            raise SystemExit(f"cannot read {item['frame_path']}")
        cv2.imshow(window, _draw(img, rev, rev.i, total))
        key = cv2.waitKey(0) & 0xFF
        row = None
        if key in (ord("q"), ord("Q"), 27):
            break
        if item["kind"] == "object":
            if key in (ord("a"), ord("A")):
                row = rev.accept()
            elif key in (ord("n"), ord("N")):
                rev.next_candidate()
            elif key in (ord("x"), ord("X")):
                row = rev.unusable()
            elif key in (ord("d"), ord("D")):
                x, y, w, h = cv2.selectROI(window, img, showCrosshair=True, fromCenter=False)
                if w > 0 and h > 0:
                    row = rev.drawn([int(x), int(y), int(x + w), int(y + h)])
        else:
            if key in (ord("f"), ord("F")):
                row = rev.judge(real_object=False)
            elif key in (ord("o"), ord("O")):
                row = rev.judge(real_object=True)
            elif key == ord(" "):
                row = rev.confirm_empty()
        if row is not None:
            append_row(out, row)
            print(f"{row['placement_id']}: {row['review']}" + (f" ({row['det_class']})" if row["det_class"] else ""))
    cv2.destroyAllWindows()
    left = total - rev.i
    print(f"{'review finished' if left == 0 else f'{left} placements left (continue with --out {out})'}; "
          f"decisions in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
