# tests/test_owncheck_labels.py
# Module 3 – own-camera check labelling (WORK.md M3 step 8): autolabel's
# box choice with fake detections (nearest the centre column, not the most
# confident; ties; misses; empty placements, person ignored), a full run
# on fake frames, and the review logic (accept / next / draw / unusable,
# empty-frame judgements, continuing a review).

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from edge_data import autolabel as al
from edge_data import review_boxes as rb

CX = 320.0


def det(cls, conf, x1, y1, x2, y2):
    return {"class_name": cls, "class_id": 0, "confidence": conf, "bbox": [x1, y1, x2, y2]}


def placement(pid, obj, cls, dist, attempt=1, session="S1", done="yes"):
    return {"placement_id": pid, "object_id": obj, "class_name": cls, "distance_m": dist, "done": done,
            "session": session, "attempt": str(attempt), "frames_dir": f"{session}/{pid}/a{attempt}"}


# ── autolabel ─────────────────────────────────────────────────
def test_pick_target_prefers_centre_over_confidence():
    side_table_cup = det("cup", 0.9, 560, 260, 640, 300)
    target_cup = det("cup", 0.4, 280, 270, 360, 330)
    chosen, n, off = al.pick_target([side_table_cup, target_cup, det("bottle", 0.95, 300, 200, 340, 300)], "cup", CX)
    assert chosen is target_cup and n == 2 and off == 0.0


def test_pick_target_tie_goes_to_higher_confidence_and_miss():
    a, b = det("book", 0.3, 300, 100, 340, 200), det("book", 0.7, 301, 250, 341, 300)    # offsets 0 and 1 px
    assert al.pick_target([a, b], "book", CX)[0] is b
    assert al.pick_target([det("cup", 0.9, 0, 0, 10, 10)], "remote", CX) == (None, 0, None)


def test_latest_attempts_uses_last_attempt_and_drops_skips():
    rows = [placement("P01", "O1", "bottle", "0.30", 1), placement("P01", "O1", "bottle", "0.30", 3),
            placement("P01", "O1", "bottle", "0.30", 2), placement("P02", "O1", "bottle", "0.40", 1, done="skipped"),
            placement("P03", "O1", "bottle", "0.50", 1, session="S2")]
    out = al.latest_attempts(rows, "S1")
    assert [(r["placement_id"], r["attempt"]) for r in out] == [("P01", "3")]


def test_label_rows_empty_placement_ignores_person():
    pl = placement("E01", "empty", "", "")
    rows = al.label_rows(pl, "S1/E01/a1/f00.jpg", [det("person", 0.8, 500, 0, 640, 480),
                                                  det("cup", 0.5, 600, 260, 630, 290)], CX, "yolo26n@640")
    assert [(r["det_class"], r["status"]) for r in rows] == [("person", "ignored"), ("cup", "false_positive")]
    assert al.label_rows(pl, "x", [], CX, "s")[0]["status"] == "no_detection"


def test_label_rows_object_missed_and_detected():
    pl = placement("P26", "O4", "remote", "1.00")
    assert al.label_rows(pl, "f", [det("person", 0.9, 0, 0, 100, 100)], CX, "s")[0]["status"] == "missed"
    r = al.label_rows(pl, "f", [det("remote", 0.2, 310, 240, 330, 300)], CX, "s")[0]
    assert r["status"] == "detected" and r["n_target_boxes"] == 1 and (r["x1"], r["y2"]) == (310, 300)


def _fake_owncheck(tmp_path: Path) -> Path:
    root = tmp_path / "owncheck"
    rows = [placement("P01", "O1", "bottle", "0.30", 1), placement("P01", "O1", "bottle", "0.30", 2),
            placement("E01", "empty", "", "")]
    for r in rows:
        d = root / r["frames_dir"]
        d.mkdir(parents=True)
        for k in range(2):
            (d / f"f{k:02d}.jpg").write_bytes(b"x")
    cols = list(rows[0].keys())
    with open(root / "placements.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return root


def _fake_detect(path: str):
    if "/P01/a1/" in path.replace("\\", "/"):
        raise AssertionError("old attempt must not be labelled")
    if "E01" in path:
        return [det("cup", 0.5, 600, 260, 630, 290)]
    return [det("bottle", 0.9, 580, 100, 640, 300), det("bottle", 0.6, 290, 50, 350, 400)]


def test_run_writes_files_and_refuses_overwrite(tmp_path):
    root = _fake_owncheck(tmp_path)
    meta = al.run(root, "S1", _fake_detect, lambda p: p, CX, "fake", root / "S1", "2026-11-09_000000")
    with open(root / "S1" / meta["labels_csv"], newline="", encoding="utf-8") as f:
        labels = list(csv.DictReader(f))
    p01 = [r for r in labels if r["placement_id"] == "P01"]
    assert len(p01) == 2 and all(r["x1"] == "290" and r["attempt"] == "2" for r in p01)
    assert meta["per_placement"]["P01"] == {"frames": 2, "detected_frames": 2, "false_positive_boxes": 0}
    assert meta["per_placement"]["E01"]["false_positive_boxes"] == 2
    with pytest.raises(SystemExit):
        al.run(root, "S1", _fake_detect, lambda p: p, CX, "fake", root / "S1", "2026-11-09_000000")


# ── review ────────────────────────────────────────────────────
def _items():
    labels = [
        {"frame_path": "S1/P01/a2/f00.jpg", "placement_id": "P01", "class_name": "bottle", "distance_m": "0.30",
         "x1": "290", "y1": "0", "x2": "300", "y2": "10", "status": "detected"},
        {"frame_path": "S1/P01/a2/f01.jpg", "placement_id": "P01", "class_name": "bottle", "distance_m": "0.30",
         "x1": "290", "y1": "0", "x2": "300", "y2": "10", "status": "detected"},
        {"frame_path": "S1/P26/a1/f00.jpg", "placement_id": "P26", "class_name": "remote", "distance_m": "1.00",
         "x1": "", "y1": "", "x2": "", "y2": "", "status": "missed"},
        {"frame_path": "S1/E01/a1/f00.jpg", "placement_id": "E01", "class_name": "", "distance_m": "",
         "x1": "", "y1": "", "x2": "", "y2": "", "status": "false_positive"},
    ]
    def d(fp, cls, conf, x1):
        return {"frame_path": fp, "placement_id": "", "det_class": cls, "conf": conf,
                "x1": x1, "y1": "0", "x2": str(int(x1) + 10), "y2": "10"}
    dets = [d("S1/P01/a2/f00.jpg", "bottle", "0.9", "580"), d("S1/P01/a2/f00.jpg", "bottle", "0.6", "290"),
            d("S1/E01/a1/f00.jpg", "person", "0.8", "500"), d("S1/E01/a1/f00.jpg", "cup", "0.5", "600"),
            d("S1/E01/a1/f00.jpg", "cup", "0.2", "100")]
    return rb.build_items(labels, dets)


def test_build_items_frame1_only_chosen_first_person_dropped():
    items = _items()
    assert [i["placement_id"] for i in items] == ["P01", "P26", "E01"]
    assert items[0]["candidates"][0]["x1"] == "290"           # autolabel's choice first
    assert items[1]["candidates"] == []
    assert [c["det_class"] for c in items[2]["candidates"]] == ["cup", "cup"]


def test_review_walkthrough_and_continue(tmp_path):
    rev = rb.Review(_items(), "labels_x.csv")
    rev.next_candidate()
    r1 = rev.accept()
    assert r1["review"] == "candidate_1" and r1["x1"] == 580
    assert rev.accept() is None                               # P26 has no box: accept refused
    r2 = rev.drawn([300, 240, 330, 300])
    assert r2["review"] == "redrawn" and r2["placement_id"] == "P26"
    out = tmp_path / "rev.csv"
    for r in (r1, r2):
        rb.append_row(out, r)
    r3 = rev.judge(real_object=True)
    rb.append_row(out, r3)
    assert r3["review"] == "real_object" and rev.current["placement_id"] == "E01"
    # stop here; a new session continues with the second E01 detection
    rev2 = rb.Review(_items(), "labels_x.csv", rb.read_done(out))
    assert rev2.current["placement_id"] == "E01" and rev2.selected()["x1"] == "100"
    assert rev2.judge(real_object=False)["review"] == "false_alarm"
    assert rev2.current is None


def test_review_unusable_and_empty_without_detection():
    labels = [{"frame_path": "S1/E02/a1/f00.jpg", "placement_id": "E02", "class_name": "", "distance_m": "",
               "x1": "", "y1": "", "x2": "", "y2": "", "status": "no_detection"},
              {"frame_path": "S1/P05/a1/f00.jpg", "placement_id": "P05", "class_name": "cup", "distance_m": "1.00",
               "x1": "", "y1": "", "x2": "", "y2": "", "status": "missed"}]
    rev = rb.Review(rb.build_items(labels, []), "l.csv")
    assert rev.judge(real_object=False) is None
    assert rev.confirm_empty()["review"] == "no_detection"
    assert rev.unusable()["review"] == "unusable"
    assert rev.current is None
