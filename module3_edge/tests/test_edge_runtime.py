# tests/test_edge_runtime.py
# Module 3 – M8 edge assistant (WORK.md M8 step 9), with camera, detector,
# distance model and audio replaced by fakes: DistanceLocator (zones,
# distance, arrival rules, guidance text + clip keys), bucket hysteresis,
# the guidance event JSON round trip and size, clip fragments and the
# clip player's ordering, clip rendering (fake voice, Hindi review gate),
# the live distance helpers, and assistant sessions: smoke run to arrival,
# open-vocabulary fallback, distance-unknown path, strict-edge rejection
# and the unsupported-request log row.

from __future__ import annotations

import csv
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from edge_runtime import distance_locator as DL
from edge_runtime.messages import MAX_EVENT_BYTES, GuidanceEvent
from edge_voice import fragments as FR
from edge_voice.clip_player import ClipPlayer, Utterance, join_wavs


# ── fakes ──────────────────────────────────────────────────────
class FakeEstimator:
    name = "fake"

    def __init__(self, known=("bottle", "cup"), fn=None):
        self._known, self.fn = set(known), fn or (lambda bbox: 1.0)
        self.calls = []

    def known(self, c):
        return c in self._known

    def estimate(self, class_name, bbox, conf, frame):
        self.calls.append((class_name, tuple(bbox), conf))
        return self.fn(bbox) if class_name in self._known else None


class FakeSpeaker:
    def __init__(self, language="en"):
        self.language, self.spoken = language, []

    def speak(self, text, priority=None, force=False):
        self.spoken.append(str(text))
        return True

    def clear(self):
        pass

    def stop(self):
        pass

    def wait_until_idle(self, timeout_s=0):
        return True


class GrowingBottle:
    """Fake 49-class detector: one bottle whose box grows every frame (walking towards it)."""

    def __init__(self):
        self.n = 0
        self.target = None

    @property
    def class_names(self):
        return {0: "person", 8: "bottle", 10: "cup"}

    @property
    def confidence_threshold(self):
        return 0.25

    def set_target(self, name, conf=None):
        self.target = name

    def detect(self, frame):
        self.n += 1
        half = 20 + 10 * self.n
        return [{"class_name": "bottle", "class_id": 8, "confidence": 0.8,
                 "bbox": [320 - half, 240 - half, 320 + half, 240 + half]}]


def _args(*extra):
    from edge_runtime.edge_assistant import build_parser

    a = build_parser().parse_args(["--mock-audio", "--no-obstacles", *extra])
    a.voices = {"en", "hi"}
    return a


def fake_camera_loop(frames=40):
    def loop(detector, nav_controller, camera_index):
        frame = np.zeros((480, 640, 3), np.uint8)
        for _ in range(frames):
            nav_controller.process_frame(detector.detect(frame), 640, 480)
            if nav_controller.finish_reason:
                break
    return loop


# ── DistanceLocator ───────────────────────────────────────────
def test_bucket_of_and_hysteresis():
    assert DL.bucket_of(0.0) == "within_reach" and DL.bucket_of(0.45) == "within_reach"
    assert DL.bucket_of(0.46) == "half_metre" and DL.bucket_of(1.0) == "one_metre" and DL.bucket_of(9) == "three_metres"
    t = DL.BucketTracker(hysteresis=0.10)
    assert t.update(1.0) == "one_metre"
    assert t.update(1.30) == "one_metre"            # within 1.25 + 0.10: stays
    assert t.update(1.40) == "one_and_half_metres"
    assert t.update(1.20) == "one_and_half_metres"  # within 1.25 − 0.10
    assert t.update(1.10) == "one_metre"
    assert t.update(None) == "one_metre"            # no distance: keep the last bucket


def test_locator_distance_arrival_and_guidance():
    est = FakeEstimator(fn=lambda b: 0.4 if (b[2] - b[0]) > 200 else 1.0)
    loc = DL.DistanceLocator("bottle", est)
    frame = np.zeros((480, 640, 3), np.uint8)
    small = [100, 200, 160, 280]
    loc.observe(frame, [{"class_name": "bottle", "confidence": 0.7, "bbox": small}])
    s = loc.locate(small, 640, 480)
    assert s.distance_m == 1.0 and not s.is_reached and est.calls[-1][2] == 0.7
    g = loc.format_guidance(s, "bottle", "en")
    assert str(g) == "Bottle, left. About one metre."
    assert g.clip_keys == ("obj:bottle", "target_left#0", "distance_one_metre#0")
    big = [200, 100, 450, 400]
    loc.observe(frame, [{"class_name": "bottle", "confidence": 0.9, "bbox": big}])
    s2 = loc.locate(big, 640, 480)
    assert s2.is_reached and s2.distance_m == 0.4      # distance rule, though the box is < 22 % of the frame
    assert str(loc.format_guidance(s2, "bottle")).startswith("Bottle is directly in front of you")


def test_locator_area_rule_and_silent_distance():
    loc = DL.DistanceLocator("bottle", FakeEstimator(fn=lambda b: 0.3), arrival="area", speak_distance=False)
    loc.observe(np.zeros((480, 640, 3)), [])
    s = loc.locate([300, 200, 340, 260], 640, 480)
    assert s.distance_m == 0.3 and not s.is_reached       # area rule ignores the distance
    assert str(loc.format_guidance(s, "bottle")) == "Bottle, straight ahead."


def test_locator_without_size_is_direction_only():
    loc = DL.DistanceLocator("keys", FakeEstimator(known=("bottle",)))
    assert not loc.distance_available
    loc.observe(np.zeros((480, 640, 3)), [])
    s = loc.locate([500, 200, 560, 260], 640, 480)
    assert s.distance_m is None and str(loc.format_guidance(s, "keys")) == "Keys, far right."


def test_observing_detector_feeds_locator_and_forwards_attributes():
    loc = DL.DistanceLocator("bottle", FakeEstimator())
    det = DL.ObservingDetector(GrowingBottle(), loc)
    dets = det.detect(np.zeros((480, 640, 3), np.uint8))
    assert loc._detections == dets and det.confidence_threshold == 0.25 and 8 in det.class_names


# ── events ─────────────────────────────────────────────────────
def test_event_round_trip_and_size():
    from edge_training.classes import EDGE_CLASSES

    longest = max(EDGE_CLASSES, key=len)
    ev = GuidanceEvent(longest, "far_right", 1.2345, "one_and_half_metres", 0.876, "GUIDING", 123.456)
    s = ev.to_json()
    assert len(s.encode("utf-8")) < MAX_EVENT_BYTES
    back = GuidanceEvent.from_json(s)
    assert back.obj == longest and back.zone == "far_right" and back.bucket == "one_and_half_metres"
    assert back.dist_m == 1.23 and back.conf == 0.88 and back.state == "GUIDING" and back.t == 123.46
    none = GuidanceEvent.from_json(GuidanceEvent("cup", None, None, None, None, "SEARCHING", 0.0).to_json())
    assert none.zone is None and none.dist_m is None and none.bucket is None


# ── clips ──────────────────────────────────────────────────────
def test_fragments_compose_matches_templates():
    assert FR.split_template("{Obj}, left.") == ["{Obj}", ", left."]
    assert FR.compose("timeout", "en", obj="cup") == ["timeout#0", "obj:cup", "timeout#1"]
    texts = FR.clip_texts("en", ["cup", "teddy bear"])
    assert texts["timeout#0"] == "Could not find the" and texts["obj:teddy bear"] == "teddy bear"
    idx = FR.text_index("en", "cup", ["chair"])
    from guidance.phrases import phrase

    assert idx[phrase("target_lost", "en", obj="cup")] == ["obj:cup", "target_lost#0"]
    assert idx[phrase("obstacle_left", "en", obs="chair")] == ["obj:chair", "obstacle_left#0"]
    for keys in idx.values():                          # every clip key the index uses exists as a clip
        assert all(k in texts or k == "obj:chair" for k in keys)
    assert FR.clip_filename("obj:teddy bear") == "obj_teddy_bear.wav" and FR.clip_filename("timeout#1") == "timeout__1.wav"


def _tone(path: Path, n: int, value: int = 1000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.full(n, value, np.int16).tobytes())


def test_join_wavs_adds_gaps(tmp_path):
    _tone(tmp_path / "a.wav", 1600)
    _tone(tmp_path / "b.wav", 800)
    with wave.open(__import__("io").BytesIO(join_wavs([tmp_path / "a.wav", tmp_path / "b.wav"], gap_ms=80))) as w:
        assert w.getnframes() == 1600 + 1280 + 800


def test_clip_player_plays_in_order_with_fake_audio(tmp_path):
    lang = tmp_path / "en"
    lang.mkdir()
    for i, k in enumerate(["obj:cup", "target_left#0", "distance_one_metre#0", "target_lost#0"]):
        _tone(lang / FR.clip_filename(k), 160 * (i + 1))
    played = []
    p = ClipPlayer(language="en", clips_dir=tmp_path, text_index=FR.text_index("en", "cup"), play=played.append,
                   cooldown_s=0.0, repeat_cooldown_s=0.0)
    try:
        assert p.speak(Utterance("Cup, left. About one metre.", ["obj:cup", "target_left#0", "distance_one_metre#0"]))
        assert p.wait_until_idle(3.0)
        assert p.speak("Cup lost. Turn back slowly.", force=True)       # plain text from the controller → index
        assert p.wait_until_idle(3.0)
    finally:
        p.stop()
    assert p.played == [("obj:cup", "target_left#0", "distance_one_metre#0"), ("obj:cup", "target_lost#0")]
    assert len(played) == 2 and not p.missing_texts


def test_clip_player_reports_missing_clips(tmp_path):
    p = ClipPlayer(language="en", clips_dir=tmp_path, play=lambda b: None, cooldown_s=0.0, repeat_cooldown_s=0.0)
    try:
        p.speak("Something unscripted.", force=True)
        p.wait_until_idle(3.0)
    finally:
        p.stop()
    assert p.missing_texts == ["Something unscripted."] and not p.played


def test_render_language_with_fake_voice_and_hindi_gate(tmp_path, monkeypatch):
    import guidance.phrases as PH
    from edge_voice import render_clips as RC

    monkeypatch.setattr(PH, "HI_PENDING_REVIEW", frozenset({"obj:remote", "distance_one_metre"}))   # a pending draft

    class FakeVoice:
        voice_name = "fake"

        def render(self, text, path):
            _tone(path, 3200 + len(text))

    clips = RC.render_language("en", ["cup", "keys"], tmp_path, FakeVoice())
    assert clips["obj:cup"]["file"] == "en/obj_cup.wav" and clips["obj:cup"]["duration_s"] > 0.19
    assert all((tmp_path / c["file"]).is_file() for c in clips.values())
    pending = RC.pending_review("hi", FR.clip_texts("hi", ["cup", "remote"]))
    assert "obj:remote" in pending and "distance_one_metre#0" in pending and "obj:cup" not in pending
    assert RC.pending_review("en", FR.clip_texts("en", ["remote"])) == []


def test_trim_silence(tmp_path):
    from edge_voice.render_clips import trim_silence, wav_duration

    p = tmp_path / "x.wav"
    x = np.zeros(16000, np.int16)
    x[6000:8000] = 2000
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(x.tobytes())
    trim_silence(p)
    assert wav_duration(p) == pytest.approx((2000 + 2 * 320) / 16000, abs=0.002)


# ── live distance helpers ─────────────────────────────────────
def test_camera_scaling_and_edges():
    from edge_runtime.distance_estimator import camera_for_frame, own_edges

    calib = {"fx": 600.0, "fy": 610.0, "resolution": [640, 480]}
    assert camera_for_frame(calib, 640, 480).fx == 600.0
    c = camera_for_frame(calib, 320, 240)
    assert (c.fx, c.fy, c.width) == (300.0, 305.0, 320)
    assert own_edges([0, 10, 50, 479], 640, 480) == {"left": True, "right": False, "top": False, "bottom": True}


def test_geometry_distance_with_m5_run_if_present():
    from edge_config.config import DISTANCE_RUNS_DIR
    from edge_runtime.distance_estimator import GeometryDistance

    runs = sorted(DISTANCE_RUNS_DIR.glob("*_plain"))
    if not runs:
        pytest.skip("no M5 run")
    g = GeometryDistance(runs[-1], {"fx": 600.0, "fy": 600.0, "resolution": [640, 480]})
    frame = np.zeros((480, 640, 3), np.uint8)
    near = g.estimate("bottle", [250, 100, 390, 460], 0.9, frame)
    far = g.estimate("bottle", [310, 220, 330, 260], 0.9, frame)
    assert near is not None and far is not None and near < far
    assert g.estimate("hair drier", [300, 200, 340, 260], 0.9, frame) is None or g.known("hair drier")


# ── assistant sessions ────────────────────────────────────────
def _session(tmp_path, target, *extra, estimator=None, open_vocab=None):
    from edge_runtime.edge_assistant import build_session

    est = estimator or FakeEstimator(fn=lambda b: max(0.2, 120.0 / (b[2] - b[0])))
    return build_session(_args(*extra), target, "en", target,
                         detector_factory=lambda a: (GrowingBottle(), {"detector": "fake", "imgsz": 320, "int8": False}),
                         estimator_factory=lambda a, info: est,
                         speaker_factory=lambda a, lang, t: FakeSpeaker(lang),
                         open_vocab_factory=open_vocab, log_dir=tmp_path)


def test_assistant_smoke_run_to_arrival(tmp_path):
    from edge_runtime.edge_assistant import run_session

    s = _session(tmp_path, "bottle")
    row = run_session(s, 0, camera_loop=fake_camera_loop(), log_dir=tmp_path)
    assert row["finish_reason"] == "arrived" and row["detector_path"] == "edge-49" and row["distance_available"]
    assert any("About" in t for t in s.speaker.spoken)                   # distance was spoken
    events = [json.loads(l) for l in (tmp_path / Path(s.bus.path).name).read_text(encoding="utf-8").splitlines()]
    assert events[-1]["s"] == "A" and all("d" in e for e in events if e["s"] == "G")
    with open(row["log_file"], newline="", encoding="utf-8") as f:
        rec = list(csv.DictReader(f))[-1]
    assert rec["profile"] == "edge" and rec["detector"] == "fake" and rec["finish_reason"] == "arrived"


def test_assistant_condition_a_uses_area_rule_and_no_distance_speech(tmp_path):
    from edge_runtime.edge_assistant import run_session

    s = _session(tmp_path, "bottle", "--arrival", "area", "--no-distance-speech")
    row = run_session(s, 0, camera_loop=fake_camera_loop(60), log_dir=tmp_path)
    assert not any("About" in t or "metre" in t for t in s.speaker.spoken)
    assert row["arrival_rule"] == "area" and row["speak_distance"] is False


def test_strict_edge_rejects_and_logs(tmp_path):
    from edge_runtime.edge_assistant import run_session

    s = _session(tmp_path, "keys", "--strict-edge")
    assert s.finished_early and s.speaker.spoken == ["I can't search for keys yet."]
    row = run_session(s, 0, camera_loop=fake_camera_loop(), log_dir=tmp_path)
    assert row["finish_reason"] == "unsupported" and row["detector_path"] == "strict-edge-rejected"
    with open(tmp_path / "unsupported_requests.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[-1]["normalised_target"] == "keys" and rows[-1]["spoken_text"] == "keys"


def test_open_vocab_fallback_and_distance_unknown(tmp_path):
    from edge_runtime.edge_assistant import run_session

    class FakeOpenVocab:
        kind = "fake-yoloe"
        class_names = {0: "keys"}

        def supports(self, t):
            return t in ("keys", "bunch of keys")

        def set_target(self, target, prompts=None):
            self.prompts = prompts

        def detect(self, frame):
            return [{"class_name": "keys", "class_id": 0, "confidence": 0.6, "bbox": [100, 100, 400, 400]}]

    s = _session(tmp_path, "keys", open_vocab=lambda device: FakeOpenVocab())
    assert s.row["detector_path"] == "open-vocab-laptop-only" and s.row["distance_available"] is False
    assert s.locator.arrival == "area"
    row = run_session(s, 0, camera_loop=fake_camera_loop(20), log_dir=tmp_path)
    assert row["finish_reason"] == "arrived"                             # big box → area rule
    assert not any("About" in t for t in s.speaker.spoken)                # no distance spoken
    assert (tmp_path / "unsupported_requests.csv").is_file()              # outside the 49: logged anyway


def test_board_detector_thresholds():
    from edge_runtime.edge_assistant import BoardDetector

    class Exp:
        keep = ["bottle", "cup"]

        def detect(self, frame):
            return [{"class_name": "bottle", "confidence": 0.12, "bbox": [0, 0, 1, 1]},
                    {"class_name": "cup", "confidence": 0.20, "bbox": [0, 0, 1, 1]}]

    b = BoardDetector(Exp(), 0.25)
    assert b.detect(None) == []
    b.set_target("bottle", 0.10)
    assert [d["class_name"] for d in b.detect(None)] == ["bottle"] and b.class_names == {0: "bottle", 1: "cup"}


def test_default_guard_follows_config_and_latest_feature_run(tmp_path, monkeypatch):
    from edge_runtime import distance_estimator as DE
    from edge_runtime import edge_assistant as EA

    assert DE.DEFAULT_GUARD == "prior"
    assert "r4a" in EA.DETECTORS
    monkeypatch.setattr(EA, "DISTANCE_RUNS_DIR", tmp_path)
    (tmp_path / "2026-11-14_100000_feathead").mkdir()
    (tmp_path / "2026-11-14_200000_feathead").mkdir()
    assert EA.latest_feature_run().name == "2026-11-14_200000_feathead"


def test_assistant_logs_raw_transcript_in_unsupported(tmp_path, monkeypatch):
    import assistant as p1_assistant
    from audio_feedback import tts_speaker
    from edge_runtime import edge_assistant as EA

    monkeypatch.setattr(tts_speaker, "TTSSpeaker", lambda **kw: FakeSpeaker())
    monkeypatch.setattr(p1_assistant, "_get_target_from_speech",
                        lambda *a, **kw: setattr(p1_assistant, "_last_raw_text", "find my silver keys") or ("keys", "en"))
    monkeypatch.setattr(EA, "UNSUPPORTED_LOG", tmp_path / "unsupported_requests.csv")
    monkeypatch.setattr(EA, "LOG_DIR", tmp_path)

    orig_build = EA.build_session

    def _build(args, raw_target, lang, spoken_text=""):
        args.voices = {"en", "hi"}
        return orig_build(args, raw_target, lang, spoken_text,
                          detector_factory=lambda a: (GrowingBottle(), {"detector": "fake", "imgsz": 320, "int8": False}),
                          estimator_factory=lambda a, i: FakeEstimator(),
                          speaker_factory=lambda a, l, t: FakeSpeaker(l),
                          log_dir=tmp_path)

    monkeypatch.setattr(EA, "build_session", _build)
    monkeypatch.setattr(EA, "run_session", lambda s, c: {"finish_reason": s.row.get("finish_reason")})
    assert EA.main(["--strict-edge", "--mock-audio", "--no-obstacles"]) == 0
    rows = list(csv.DictReader(open(tmp_path / "unsupported_requests.csv", encoding="utf-8")))
    assert rows[-1]["spoken_text"] == "find my silver keys" and rows[-1]["normalised_target"] == "keys"


def test_clips_mode_ignores_missing_sapi_hindi_voice(tmp_path, monkeypatch):
    from audio_feedback import tts_speaker
    from edge_runtime import edge_assistant as EA

    args = EA.build_parser().parse_args(["--mock-audio", "--no-obstacles", "--speech", "clips"])
    assert args.voices is None
    monkeypatch.setattr(EA, "clip_languages", lambda: {"en", "hi"})
    monkeypatch.setattr(tts_speaker, "voice_languages", lambda: {"en"})
    session = EA.build_session(
        args, "bottle", "ur", "meri bottle kahan hai?",
        detector_factory=lambda a: (GrowingBottle(), {"detector": "fake", "imgsz": 320, "int8": False}),
        estimator_factory=lambda a, i: FakeEstimator(),
        speaker_factory=lambda a, l, t: FakeSpeaker(l),
        log_dir=tmp_path,
        timings={"asr_s": 0.42},
    )
    assert session.language == "hi"
    assert session.row["reply_language"] == "hi"
    assert session.row["asr_s"] == 0.42
    assert "model_load_s" in session.row and "detector_setup_s" in session.row


def test_exported_feature_distance_and_factory(tmp_path):
    import torch
    from edge_distance.feature_head import FeatureDistanceHead
    from edge_runtime import edge_assistant as EA
    from edge_runtime.distance_estimator import ExportedFeatureDistance

    run_dir = tmp_path / "2026-12-11_000000_feathead"
    run_dir.mkdir()
    head = FeatureDistanceHead(17, 192)
    torch.save(head.state_dict(), run_dir / "model.pt")
    (run_dir / "config.json").write_text(json.dumps({"n_geom": 17, "n_feat": 192, "hidden": 32, "feat_proj": 16}),
                                         encoding="utf-8")
    exp_dir = tmp_path / "export"
    exp_dir.mkdir()
    (exp_dir / "manifest.json").write_text(json.dumps({"models": {"r4a": {"names": ["bottle"], "with_features": True}}}),
                                           encoding="utf-8")

    class FakeExported:
        path = Path("r4a.tflite")
        has_features = True
        feature_dim = 192
        calls = 0

        def extract_features(self, frame, boxes):
            self.calls += 1
            return np.zeros((len(boxes), 192), np.float32)

    calib = {"fx": 600.0, "fy": 600.0, "resolution": [640, 480]}
    exp_det = FakeExported()
    est = ExportedFeatureDistance(exp_det, calib, run_dir=run_dir)
    d = est.estimate("bottle", [280, 120, 360, 360], 0.9, np.zeros((480, 640, 3), np.uint8))
    assert d is not None and d > 0 and exp_det.calls == 1

    args = _args("--export-dir", str(exp_dir), "--board-model", "r4a", "--board-variant", "tflite_int8",
                 "--distance-model", "feature", "--feature-run", str(run_dir))
    info = {"detector": "r4a (tflite_int8)", "imgsz": "256x320", "int8": True,
            "exported_detector": exp_det, "export_dir": str(exp_dir), "board_variant": "tflite_int8"}
    from edge_runtime import distance_estimator as DE
    orig_cal = DE.latest_calibration
    cal_file = tmp_path / "camera_0_640x480_2026-12-11.json"
    cal_file.write_text(json.dumps(calib), encoding="utf-8")
    DE.latest_calibration = lambda cam=0: cal_file
    try:
        fac_est = EA.default_estimator_factory(args, info)
        assert isinstance(fac_est, ExportedFeatureDistance)
    finally:
        DE.latest_calibration = orig_cal


def test_assistant_propagates_asr_stage_timings(tmp_path, monkeypatch):
    import assistant as p1_assistant
    from audio_feedback import tts_speaker
    from edge_runtime import edge_assistant as EA

    monkeypatch.setattr(tts_speaker, "TTSSpeaker", lambda **kw: FakeSpeaker())

    def _fake_speech(duration, speaker, timer=None):
        p1_assistant._last_raw_text = "where is my bottle"
        if timer is not None:
            timer.values.update({"asr_load_s": 0.51, "record_s": 2.0, "asr_s": 0.62})
        return "bottle", "en"

    monkeypatch.setattr(p1_assistant, "_get_target_from_speech", _fake_speech)
    monkeypatch.setattr(EA, "LOG_DIR", tmp_path)
    captured = {}
    orig_build = EA.build_session

    def _build(args, raw_target, lang, spoken_text="", timings=None):
        args.voices = {"en", "hi"}
        s = orig_build(args, raw_target, lang, spoken_text,
                       detector_factory=lambda a: (GrowingBottle(), {"detector": "fake", "imgsz": 320, "int8": False}),
                       estimator_factory=lambda a, i: FakeEstimator(),
                       speaker_factory=lambda a, l, t: FakeSpeaker(l),
                       log_dir=tmp_path, timings=timings)
        captured["row"] = dict(s.row)
        return s

    monkeypatch.setattr(EA, "build_session", _build)
    monkeypatch.setattr(EA, "run_session", lambda s, c: s.row)
    assert EA.main(["--mock-audio", "--no-obstacles"]) == 0
    for k in ("asr_load_s", "record_s", "asr_s", "model_load_s", "detector_setup_s"):
        assert k in captured["row"] and captured["row"][k] is not None


def test_latest_feature_run_matches_detector_sha_and_rejects_mismatch(tmp_path, monkeypatch):
    import hashlib
    import torch
    from edge_distance.feature_head import FeatureDistanceHead
    from edge_runtime import distance_estimator as DE
    from edge_runtime import edge_assistant as EA

    w_pico = tmp_path / "pico.pt"
    w_r4a = tmp_path / "r4a.pt"
    w_other = tmp_path / "yolo26n.pt"
    w_pico.write_bytes(b"pico-weights")
    w_r4a.write_bytes(b"r4a-weights")
    w_other.write_bytes(b"other-weights")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

    monkeypatch.setattr(EA, "DISTANCE_RUNS_DIR", tmp_path)
    for name, w in (("2026-11-14_100000_feathead", w_pico), ("2026-12-07_100000_feathead", w_r4a)):
        d = tmp_path / name
        d.mkdir()
        torch.save(FeatureDistanceHead(17, 192).state_dict(), d / "model.pt")
        (d / "config.json").write_text(json.dumps({
            "n_geom": 17, "n_feat": 192, "hidden": 32, "feat_proj": 16,
            "detector": {"path": w.name, "sha256": sha(w)},
        }), encoding="utf-8")

    assert EA.latest_feature_run(w_pico).name == "2026-11-14_100000_feathead"
    assert EA.latest_feature_run(w_r4a).name == "2026-12-07_100000_feathead"
    with pytest.raises(SystemExit, match="no \\*_feathead run matching"):
        EA.latest_feature_run(w_other)
    with pytest.raises(SystemExit, match="was trained on"):
        DE.FeatureDistance(tmp_path / "2026-12-07_100000_feathead", w_other,
                           {"fx": 600.0, "fy": 600.0, "resolution": [640, 480]})
