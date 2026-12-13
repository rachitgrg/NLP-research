from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from edge_pilot import replay_exp17 as RE


def test_find_wav_entry_and_owncheck_order(tmp_path):
    rec = tmp_path / "recordings.csv"
    with open(rec, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["audio_file", "language", "speaker", "condition", "prompt_id", "object", "english"])
        w.writerow(["multilingual/audio/en_S02_quiet_p01.wav", "en", "S02", "quiet", "p01", "bottle", "Where is my bottle?"])
        w.writerow(["multilingual/audio/hi_S02_quiet_p01.wav", "hi", "S02", "quiet", "p01", "bottle", "Where is my bottle?"])

    hit = RE.find_wav_entry(rec, "hi", "S02", "p01")
    assert hit is not None and hit["audio_file"].endswith("hi_S02_quiet_p01.wav")
    assert RE.find_wav_entry(rec, "hi", "S02", "") is None

    own = tmp_path / "own"
    for pid, d in [("P01", "0.30"), ("P07", "2.00"), ("P04", "0.75")]:
        dpath = own / "S1" / pid / "a1"
        dpath.mkdir(parents=True)
        (dpath / "f00.jpg").write_bytes(b"a")
        (dpath / "f01.jpg").write_bytes(b"b")
    with open(own / "placements_v1.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["placement_id", "class_name", "distance_m", "frames_dir", "usable"])
        w.writerow(["P01", "bottle", "0.30", "S1/P01/a1", "1"])
        w.writerow(["P07", "bottle", "2.00", "S1/P07/a1", "1"])
        w.writerow(["P04", "bottle", "0.75", "S1/P04/a1", "0"])

    stream = RE.load_owncheck_approach(own, "bottle")
    assert [d for d, _ in stream] == [2.0, 2.0, 0.3, 0.3]


def test_make_replay_camera_loop_stops_on_arrival(tmp_path):
    frames = [(2.0, tmp_path / "far.jpg"), (0.4, tmp_path / "near.jpg"), (0.3, tmp_path / "closer.jpg")]

    class FakeDet:
        def detect(self, frame):
            return [{"class_name": "bottle", "confidence": 0.9, "bbox": [0, 0, 10, 10]}]

    class FakeStep:
        distance_m = 0.42

    class FakeNav:
        def __init__(self):
            self.calls = 0
            self.ever_found = False
            self.finish_reason = None

        def process_frame(self, dets, w, h):
            self.calls += 1
            self.ever_found = True
            if self.calls >= 2:
                self.finish_reason = "arrived"
            return FakeStep()

    state = {}
    loop = RE.make_replay_camera_loop(frames, state, frame_loader=lambda p: np.zeros((480, 640, 3), np.uint8))
    nav = FakeNav()
    loop(FakeDet(), nav, 0)
    assert nav.finish_reason == "arrived"
    assert state["frames_processed"] == 2
    assert state["first_sighting_distance_m"] == 2.0
    assert state["arrival_distance_m"] == 0.4
    assert state["last_distance_est_m"] == 0.42
