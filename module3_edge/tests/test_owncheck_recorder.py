# tests/test_owncheck_recorder.py
# Module 3 – own-camera check (WORK.md M3 step 8): schedule counts and
# order, object checks, recorder logic with a fake camera (no window, no
# model), edge warning, redo / skip / resume.

from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from edge_data import make_schedule as ms
from edge_data import record_placements as rp

DISTS = (0.30, 0.40, 0.50, 0.75, 1.00, 1.50, 2.00)


# ── schedule ──────────────────────────────────────────────────
def test_schedule_counts_and_order():
    rows = ms.make_rows(["bottle", "cup", "book", "remote"], DISTS, 5)
    objs = [r for r in rows if r["object_id"] != "empty"]
    assert len(objs) == 28 and len(rows) == 33
    assert [r["distance_m"] for r in objs[:7]] == ["0.30", "0.40", "0.50", "0.75", "1.00", "1.50", "2.00"]
    assert [r["class_name"] for r in objs[::7]] == ["bottle", "cup", "book", "remote"]   # one object at a time
    assert len({r["placement_id"] for r in rows}) == 33
    assert all(r["done"] == "" for r in rows)


def test_default_distances_include_within_reach():
    from edge_config.config import OWNCHECK_DISTANCES_M, REACH_DISTANCE_M
    assert OWNCHECK_DISTANCES_M == DISTS
    assert sum(d <= REACH_DISTANCE_M for d in OWNCHECK_DISTANCES_M) == 2


def test_check_objects_needs_edge_class_with_size():
    ms.check_objects(["bottle", "cup"], {"bottle", "cup"})
    with pytest.raises(SystemExit):
        ms.check_objects(["laptop"], {"bottle"})          # EDGE class, but no NYU size
    with pytest.raises(SystemExit):
        ms.check_objects(["keys"], {"keys"})              # not an EDGE class
    with pytest.raises(SystemExit):
        ms.check_objects(["cup", "cup"], {"cup"})


def test_real_size_table_has_the_users_objects():
    assert {"bottle", "cup", "book", "remote"} <= ms.classes_with_size()


# ── helpers ───────────────────────────────────────────────────
def test_target_box_and_edge_warning():
    dets = [{"class_name": "cup", "class_id": 41, "confidence": 0.3, "bbox": [10, 10, 50, 50]},
            {"class_name": "cup", "class_id": 41, "confidence": 0.8, "bbox": [0, 100, 200, 300]},
            {"class_name": "bottle", "class_id": 39, "confidence": 0.9, "bbox": [5, 5, 9, 9]}]
    assert rp.target_box(dets, "cup")["confidence"] == 0.8
    assert rp.target_box(dets, "book") is None
    assert rp.box_touches_edge([0, 100, 200, 300], 640, 480, margin=2)
    assert rp.box_touches_edge([100, 100, 638, 300], 640, 480, margin=2)
    assert rp.box_touches_edge([100, 100, 200, 477], 640, 480, margin=2)
    assert not rp.box_touches_edge([3, 3, 636, 476], 640, 480, margin=2)


class FakeCamera:
    def __init__(self):
        self.n = 0

    def read(self):
        self.n += 1
        return True, np.full((480, 640, 3), self.n % 255, np.uint8)


def test_capture_frames_reads_for_the_given_time():
    t = iter([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])        # start, then one check per loop
    frames = rp.capture_frames(FakeCamera(), 2.0, clock=lambda: next(t))
    assert len(frames) == 3                         # reads after checks at 0.5, 1.0, 1.5; stops at 2.0


# ── session logic ─────────────────────────────────────────────
def _setup(tmp_path: Path) -> Path:
    rows = ms.make_rows(["bottle", "cup"], (0.30, 0.50), 1)
    with open(tmp_path / "schedule.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ms.SCHEDULE_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return tmp_path


def _session(root: Path) -> rp.OwnCheckSession:
    return rp.OwnCheckSession(root, "S1", "edge_calib/camera_0_640x480_2026-11-07.json", 0.95, 0.75,
                              every_n=3, now=lambda: dt.datetime(2026, 11, 8, 10, 0, 0))


def _placements(root: Path) -> list[dict]:
    with open(root / "placements.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_record_saves_every_third_frame_and_marks_done(tmp_path):
    root = _setup(tmp_path)
    s = _session(root)
    written = []
    frames = [np.zeros((480, 640, 3), np.uint8)] * 30
    out = s.record(frames, edge_warning=True, write_image=lambda p, img: written.append(p))
    assert out["placement_id"] == "P01" and out["n_frames"] == 10 and len(written) == 10
    assert out["frames_dir"] == "S1/P01/a1"
    assert s.next_row()["placement_id"] == "P02"
    p = _placements(root)[0]
    assert p["edge_warning"] == "1" and p["camera_height_m"] == "0.95" and p["attempt"] == "1"
    assert p["calib_file"].endswith("camera_0_640x480_2026-11-07.json")
    with open(root / "schedule.csv", newline="", encoding="utf-8") as f:
        assert [r["done"] for r in csv.DictReader(f)][:2] == ["yes", ""]


def test_redo_makes_last_placement_next_with_new_attempt(tmp_path):
    root = _setup(tmp_path)
    s = _session(root)
    frames = [np.zeros((4, 4, 3), np.uint8)] * 6
    noop = lambda p, img: None  # noqa: E731
    s.record(frames, write_image=noop)
    s.record(frames, write_image=noop)            # P02
    assert s.redo_last() == "P02"
    assert s.next_row()["placement_id"] == "P02"
    out = s.record(frames, write_image=noop)
    assert out["placement_id"] == "P02" and out["attempt"] == 2 and out["frames_dir"] == "S1/P02/a2"
    assert (root / "S1" / "P02" / "a1").is_dir()  # old attempt kept
    assert [r["attempt"] for r in _placements(root)] == ["1", "1", "2"]


def test_skip_and_resume_in_new_session(tmp_path):
    root = _setup(tmp_path)
    s = _session(root)
    s.skip()
    assert _placements(root)[0]["done"] == "skipped" and _placements(root)[0]["n_frames"] == "0"
    s2 = _session(root)                            # restart: resumes at first not-done row
    assert s2.next_row()["placement_id"] == "P02"
    assert s2.counts() == (1, 5)


def test_session_requires_schedule(tmp_path):
    with pytest.raises(SystemExit):
        _session(tmp_path)


def test_latest_calibration_picks_newest(tmp_path):
    for name in ("camera_0_640x480_2026-11-07.json", "camera_0_640x480_2026-11-09.json"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    assert rp.latest_calibration(tmp_path).name == "camera_0_640x480_2026-11-09.json"
    with pytest.raises(SystemExit):
        rp.latest_calibration(tmp_path / "none")
