# edge_runtime/edge_assistant.py
# ─────────────────────────────────────────────────────────────
# Module 3 – the assistant with the edge models (WORK.md M8 step 8).
#
#   --profile laptop  phase-1 behaviour: module2_vision/assistant.py as is
#   --profile edge    the chip pipeline, run on the laptop:
#     detector   the edge detector restricted to the 49 EDGE_CLASSES
#                (--detector yolo26n | pico_r3 | <.pt>, at EDGE_IMGSZ), or
#                the exported board model (--export-dir + --board-variant
#                onnx_fp32 | tflite_int8; int8 needs .venv-chip)
#     distance   DistanceLocator + GeometryDistance (M5) or FeatureDistance
#                (EXP-20); arrival by distance (D-29 draft) or the area
#                rule (--arrival area, pilot condition A)
#     speech     ClipPlayer (pre-rendered clips, edge_voice) or TTS
#                (--speech tts)
#     events     every step → GuidanceEvent → EventBus (+ jsonl log)
# Speech input: module2's _get_target_from_speech (Module 1's pipeline,
# imported, not copied).
#
# Target outside the 49 classes (WORK.md M8 step 8):
#   default        laptop fallback: open-vocabulary model via
#                  prepare_target_detector (detector_path =
#                  open-vocab-laptop-only)
#   --strict-edge  as the chip: "I can't search for <obj> yet", session ends
#   either way the request is appended to logs/unsupported_requests.csv
#   (spoken_text = the recognised target: module2's _get_target_from_speech
#   returns the target, not the raw transcript; it prints the transcript).
# Target without a typical size: no distance (direction only), area-rule
# arrival for the session, logged (distance_available = False).
#
# Logs (gitignored): edge_runtime/logs/session_latency_<date>.csv (module2's
# columns + EDGE_FIELDS; a header change starts a new file),
# events_<date>.jsonl, unsupported_requests.csv.
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_runtime\edge_assistant.py --profile edge --target bottle --no-obstacles
#   … --arrival area --no-distance-speech        (pilot condition A)
#   … --strict-edge --target keys                (chip behaviour for an unknown object)
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_config.config import (  # noqa: E402  (offline flags first)
    ARRIVAL_CONFIRM_FRAMES, DISTANCE_RUNS_DIR, EDGE_CLASSES, EDGE_DETECTOR, EDGE_IMGSZ, MODULE2_ROOT, MODULE_ROOT,
    add_phase1_to_path,
)

add_phase1_to_path()

LOG_DIR = MODULE_ROOT / "edge_runtime" / "logs"
UNSUPPORTED_LOG = LOG_DIR / "unsupported_requests.csv"
EDGE_FIELDS = ["profile", "detector", "imgsz", "int8", "distance_model", "detector_path", "arrival_rule",
               "speak_distance", "distance_available", "strict_edge", "speech_output", "max_event_bytes"]
DETECTORS = {"yolo26n": MODULE2_ROOT / "weights" / "yolo26n.pt",
             "r4a": MODULE_ROOT / "edge_training" / "runs" / "r4a_yolo26n_ft49_320" / "weights" / "best.pt",
             "pico_r3": MODULE_ROOT / "edge_training" / "runs" / "pico_a_r3_49c_320_2026-11-09" / "weights" / "best.pt"}
EDGE_CONFIDENCE = 0.25                       # the app's operating point (M6)


# ── detectors ──────────────────────────────────────────────────
class Edge49:
    """Restrict any detector (YOLODetector interface) to the 49 EDGE_CLASSES, as the chip model."""

    def __init__(self, detector):
        self.detector = detector
        self._names = {i: n for i, n in detector.class_names.items() if n in EDGE_CLASSES}

    def detect(self, frame):
        return [d for d in self.detector.detect(frame) if d["class_name"] in EDGE_CLASSES]

    @property
    def class_names(self) -> dict[int, str]:
        return self._names

    def __getattr__(self, name):
        return getattr(self.detector, name)


class BoardDetector:
    """ExportedDetector (board path, M7) with the YOLODetector interface: thresholds and target."""

    def __init__(self, exported, confidence: float = EDGE_CONFIDENCE):
        self.exported = exported
        self._conf = confidence
        self._target, self._target_conf = None, confidence

    def detect(self, frame):
        keep = []
        for d in self.exported.detect(frame):
            thr = self._target_conf if d["class_name"] == self._target else self._conf
            if d["confidence"] >= thr:
                keep.append(d)
        return keep

    def set_target(self, class_name, confidence=None):
        self._target = (class_name or "").strip().lower() or None
        self._target_conf = self._conf if confidence is None else confidence

    @property
    def confidence_threshold(self) -> float:
        return self._conf

    @property
    def class_names(self) -> dict[int, str]:
        return dict(enumerate(self.exported.keep))


def resolve_detector(name: str) -> Path:
    p = DETECTORS.get(name, Path(name))
    if not Path(p).is_file():
        raise SystemExit(f"detector weights not found: {p}")
    return Path(p)


def default_detector_factory(args) -> tuple[Any, dict]:
    """→ (detector with the YOLODetector interface, info for the session log)."""
    if args.export_dir:
        from edge_bench.evaluate_detectors import export_specs
        from edge_detectors.raw_export import ExportedDetector

        spec = export_specs(Path(args.export_dir)).get(f"grove_{args.board_model}_{args.board_variant}")
        if spec is None:
            raise SystemExit(f"no grove_{args.board_model}_{args.board_variant} in {args.export_dir}")
        exp_det = ExportedDetector(spec["path"], spec["names"], spec["hw"], strides=spec["strides"])
        det = BoardDetector(exp_det, args.conf)
        return det, {"detector": f"{args.board_model} ({args.board_variant})", "imgsz": spec["imgsz"],
                     "int8": "int8" in args.board_variant, "exported_detector": exp_det,
                     "export_dir": str(args.export_dir), "board_variant": args.board_variant}
    from detection.yolo_detector import YOLODetector     # module2_vision

    weights = resolve_detector(args.detector)
    det = Edge49(YOLODetector(str(weights), args.conf, EDGE_IMGSZ, args.device))
    return det, {"detector": weights.name if args.detector not in DETECTORS else args.detector, "imgsz": EDGE_IMGSZ,
                 "int8": False, "weights": str(weights)}


def latest_feature_run(detector_weights: Path | None = None) -> Path:
    import hashlib
    import json

    runs = sorted(DISTANCE_RUNS_DIR.glob("*_feathead"))
    if not runs:
        raise SystemExit(f"no *_feathead run in {DISTANCE_RUNS_DIR}; run train_feature_head.py or pass --feature-run")
    if detector_weights is not None and Path(detector_weights).is_file():
        h = hashlib.sha256()
        with Path(detector_weights).open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        w_sha = h.hexdigest()
        matched = []
        for r in runs:
            cfg_p = r / "config.json"
            if cfg_p.is_file():
                det_sha = (json.loads(cfg_p.read_text(encoding="utf-8")).get("detector") or {}).get("sha256")
                if det_sha == w_sha:
                    matched.append(r)
        if matched:
            return matched[-1]
        raise SystemExit(f"no *_feathead run matching {Path(detector_weights).name} in {DISTANCE_RUNS_DIR}; pass --feature-run")
    return runs[-1]


def default_estimator_factory(args, detector_info: dict):
    """→ distance estimator or None (--distance-model none)."""
    if args.distance_model == "none":
        return None
    from edge_runtime.distance_estimator import (
        ExportedFeatureDistance, FeatureDistance, GeometryDistance, latest_calibration, load_calibration,
    )

    calib = load_calibration(latest_calibration(args.camera))
    if args.distance_model == "m5":
        from edge_distance.eval_distance import latest_runs

        return GeometryDistance(latest_runs(None)["plain"], calib)
    if "exported_detector" in detector_info:
        import json
        import numpy as np
        from edge_export.grove import resolve_manifest_path

        head_dir = Path(args.head_export_dir) if getattr(args, "head_export_dir", None) else Path(detector_info["export_dir"])
        man = json.loads((head_dir / "manifest.json").read_text(encoding="utf-8"))
        fm = man.get("models", {}).get("feature_head")
        variant = detector_info.get("board_variant", "tflite_int8")
        if fm and variant in fm.get("files", {}) and not args.feature_run:
            head_path = resolve_manifest_path(MODULE_ROOT, fm["files"][variant]["path"])
            return ExportedFeatureDistance(
                detector_info["exported_detector"], calib, head_tflite=head_path,
                feature_mean=np.asarray(fm["feature_mean"], dtype=np.float32),
                feature_std=np.asarray(fm["feature_std"], dtype=np.float32),
            )
        feature_run = Path(args.feature_run) if args.feature_run else latest_feature_run()
        return ExportedFeatureDistance(detector_info["exported_detector"], calib, run_dir=feature_run)
    if "weights" not in detector_info:
        raise SystemExit("the feature head needs detector weights or an --export-dir --with-features model")
    w_path = Path(detector_info["weights"])
    feature_run = Path(args.feature_run) if args.feature_run else latest_feature_run(w_path)
    return FeatureDistance(feature_run, w_path, calib, device=args.device)


def default_speaker_factory(args, language: str, target: str):
    from config.config import OBSTACLE_CLASSES

    if args.speech == "tts":
        from audio_feedback.tts_speaker import TTSSpeaker

        return TTSSpeaker(use_mock=args.mock_audio, language=language)
    from edge_voice.clip_player import CLIPS_DIR, ClipPlayer
    from edge_voice.fragments import text_index

    if not (CLIPS_DIR / language).is_dir() and not args.mock_audio:
        raise SystemExit(f"no clips for {language!r} in {CLIPS_DIR}; run edge_voice/render_clips.py or use --speech tts")
    return ClipPlayer(language=language, text_index=text_index(language, target, OBSTACLE_CLASSES), use_mock=args.mock_audio)


# ── logs ───────────────────────────────────────────────────────
def log_unsupported(spoken: str, target: str, path: Path = UNSUPPORTED_LOG) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "spoken_text", "normalised_target"])
        w.writerow([dt.datetime.now().isoformat(timespec="seconds"), spoken, target])
    return path


# ── session ────────────────────────────────────────────────────
def make_controller_class():
    from navigation.navigation_controller import NavigationController

    class EdgeNavigationController(NavigationController):
        """NavigationController that also publishes a GuidanceEvent per processed frame."""

        def __init__(self, *a, bus=None, **kw):
            super().__init__(*a, **kw)
            self.bus = bus

        def process_frame(self, detections, frame_width, frame_height):
            from edge_runtime.messages import event_from_step

            step = super().process_frame(detections, frame_width, frame_height)
            if self.bus is not None:
                t = time.monotonic() - (self._session_start_time or time.monotonic())
                self.bus.publish(event_from_step(step, self.locator, t))
            return step

    return EdgeNavigationController


@dataclass
class EdgeSession:
    """Everything one search session needs; built by build_session(), run by run_session()."""
    target: str
    language: str
    detector: Any
    controller: Any
    locator: Any
    speaker: Any
    bus: Any
    row: dict = field(default_factory=dict)
    finished_early: bool = False


def clip_languages() -> set[str]:
    """Languages available as pre-rendered 16 kHz WAV clip sets under edge_voice/clips/."""
    from edge_voice.clip_player import CLIPS_DIR

    if not CLIPS_DIR.is_dir():
        return set()
    return {p.name for p in CLIPS_DIR.iterdir() if p.is_dir() and any(p.glob("*.wav"))}


def build_session(args, raw_target: str, spoken_language: str | None, spoken_text: str = "",
                  detector_factory: Callable = default_detector_factory,
                  estimator_factory: Callable = default_estimator_factory,
                  speaker_factory: Callable = default_speaker_factory,
                  open_vocab_factory: Callable | None = None,
                  log_dir: Path = LOG_DIR,
                  timings: dict[str, float] | None = None) -> EdgeSession:
    from audio_feedback.tts_speaker import SpeechPriority, voice_languages
    from config.config import OFFLINE_MODE, REPLY_LANGUAGE
    from detection.detector_factory import prepare_target_detector
    from guidance.obstacle_detector import ObstacleDetector
    from guidance.phrases import choose_reply_language, phrase
    from matching.target_matcher import TargetMatcher
    from matching.target_normalizer import normalize_target
    from matching.temporal_filter import TargetTracker
    from navigation.session_log import StageTimer
    from speech.asr_config import ASR_BACKEND, ASR_MODEL_SIZE

    from edge_runtime.distance_locator import DistanceLocator, ObservingDetector
    from edge_runtime.messages import EventBus

    target = normalize_target(raw_target)
    if args.voices is not None:
        voices = args.voices
    elif args.speech == "clips":
        voices = clip_languages() or ({"en", "hi"} if args.mock_audio else set())
    else:
        voices = voice_languages()
    language = choose_reply_language(spoken_language, voices=voices, setting=REPLY_LANGUAGE)
    speaker = speaker_factory(args, language, target)
    timer = StageTimer()
    row = {"scenario": args.scenario, "target": target, "spoken_language": spoken_language or "",
           "reply_language": language, "device": args.device, "camera_index": args.camera,
           "asr_backend": ASR_BACKEND if spoken_language else "typed",
           "asr_model": ASR_MODEL_SIZE if (spoken_language and ASR_BACKEND == "whisper") else "",
           "offline_mode": OFFLINE_MODE, "profile": "edge",
           "arrival_rule": args.arrival, "speak_distance": not args.no_distance_speech,
           "strict_edge": args.strict_edge, "speech_output": args.speech, "distance_model": args.distance_model}
    if timings:
        row.update(timings)

    in_49 = target in EDGE_CLASSES
    if not in_49:
        log_unsupported(spoken_text or raw_target, target, log_dir / UNSUPPORTED_LOG.name)
        if args.strict_edge:
            speaker.speak(phrase("edge_unsupported", language, obj=target), priority=SpeechPriority.EMERGENCY, force=True)
            row.update({"detection_mode": "unsupported", "detector_path": "strict-edge-rejected",
                        "finish_reason": "unsupported"})
            return EdgeSession(target, language, None, None, None, speaker, None, row, finished_early=True)

    with timer.stage("model_load_s"):
        detector, info = detector_factory(args)
    row.update({k: info[k] for k in ("detector", "imgsz", "int8")})
    kw = {} if open_vocab_factory is None else {"open_vocab_factory": open_vocab_factory}
    with timer.stage("detector_setup_s"):
        setup = prepare_target_detector(detector, target, args.device, **kw)
    row.update(timer.values)
    row["detection_mode"] = setup.mode
    row["detector_path"] = "edge-49" if in_49 else ("open-vocab-laptop-only" if setup.mode == "open-vocab" else "none")
    if setup.mode == "unsupported":
        speaker.speak(phrase("edge_unsupported", language, obj=target), priority=SpeechPriority.EMERGENCY, force=True)
        row["finish_reason"] = "unsupported"
        return EdgeSession(target, language, setup.detector, None, None, speaker, None, row, finished_early=True)

    estimator = estimator_factory(args, info)
    locator = DistanceLocator(target, estimator, arrival=args.arrival, speak_distance=not args.no_distance_speech)
    row["distance_available"] = locator.distance_available
    if not locator.distance_available:
        locator.arrival = "area"                 # WORK: no size → area-rule arrival for this session (logged)
        row["arrival_rule"] = "area (no distance)"
    bus = EventBus(log_dir)
    obstacles = ObstacleDetector(language=language) if not args.no_obstacles else ObstacleDetector(enabled=False, language=language)
    controller = make_controller_class()(
        target_name=target, matcher=TargetMatcher(supported_classes=setup.detector.class_names), locator=locator,
        obstacle_detector=obstacles, speaker=speaker, tracker=TargetTracker(), language=language,
        arrival_confirm_frames=ARRIVAL_CONFIRM_FRAMES, bus=bus)
    speaker.speak(phrase("looking_for", language, obj=target))
    return EdgeSession(target, language, ObservingDetector(setup.detector, locator), controller, locator, speaker, bus, row)


def run_session(session: EdgeSession, camera_index: int, camera_loop: Callable | None = None,
                log_dir: Path = LOG_DIR) -> dict:
    """Run the camera loop (module2's run_camera_loop by default) and log the session row."""
    from navigation.session_log import FIELDS, append_session_row

    try:
        if not session.finished_early:
            if camera_loop is None:
                from detection.camera_detector import run_camera_loop as camera_loop
            camera_loop(detector=session.detector, nav_controller=session.controller, camera_index=camera_index)
    finally:
        if session.speaker is not None:
            session.speaker.wait_until_idle(timeout_s=4.0)
            session.speaker.stop()
        row = dict(session.row)
        if session.controller is not None:
            row["finish_reason"] = session.controller.finish_reason or "stopped"
            row.update(session.controller.timings())
        if session.bus is not None:
            row["max_event_bytes"] = session.bus.max_bytes
        row["log_file"] = str(append_session_row(row, log_dir, fields=FIELDS + EDGE_FIELDS))
    return row


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="TinyReach edge assistant (WORK.md M8).")
    ap.add_argument("--profile", choices=("edge", "laptop"), default="edge")
    ap.add_argument("--target", default=None, help="skip voice input")
    ap.add_argument("--duration", type=int, default=5)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--conf", type=float, default=EDGE_CONFIDENCE)
    ap.add_argument("--detector", default=EDGE_DETECTOR, help=f"{sorted(DETECTORS)} or a .pt (49-class filter applied)")
    ap.add_argument("--export-dir", default=None, help="use the exported board model (edge_export/out/<stamp>)")
    ap.add_argument("--board-model", default="pico_r3")
    ap.add_argument("--board-variant", choices=("onnx_fp32", "tflite_fp32", "tflite_int8"), default="onnx_fp32")
    ap.add_argument("--distance-model", choices=("m5", "feature", "none"), default="m5")
    ap.add_argument("--feature-run", default=None)
    ap.add_argument("--head-export-dir", default=None,
                    help="exported feature_head dir if separate from --export-dir")
    ap.add_argument("--arrival", choices=("distance", "area"), default="distance")
    ap.add_argument("--no-distance-speech", action="store_true")
    ap.add_argument("--strict-edge", action="store_true", help="refuse targets outside the 49 classes, as the chip")
    ap.add_argument("--speech", choices=("clips", "tts"), default="clips")
    ap.add_argument("--no-obstacles", action="store_true")
    ap.add_argument("--scenario", default="")
    ap.add_argument("--mock-audio", action="store_true")
    ap.set_defaults(voices=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.profile == "laptop":
        sys.path.insert(1, str(MODULE2_ROOT))
        import assistant                                 # module2_vision/assistant.py, phase 1 unchanged

        assistant.run_assistant(target=args.target, listen_voice=args.target is None, duration=args.duration,
                                camera_idx=args.camera, device=args.device, use_mock_audio=args.mock_audio,
                                obstacles=not args.no_obstacles, scenario=args.scenario)
        return 0
    raw, spoken_lang, spoken_text = args.target, None, args.target or ""
    voice_timings: dict[str, float] = {}
    if not raw:
        import assistant
        from audio_feedback.tts_speaker import TTSSpeaker
        from navigation.session_log import StageTimer

        v_timer = StageTimer()
        assistant._last_raw_text = ""
        try:
            raw, spoken_lang = assistant._get_target_from_speech(
                args.duration, TTSSpeaker(use_mock=args.mock_audio), timer=v_timer
            )
        except TypeError:
            with v_timer.stage("asr_s"):
                raw, spoken_lang = assistant._get_target_from_speech(args.duration, TTSSpeaker(use_mock=args.mock_audio))
        voice_timings = v_timer.values
        spoken_text = getattr(assistant, "_last_raw_text", "") or raw or ""
    if not raw:
        print("no target")
        return 1
    try:
        session = build_session(args, raw, spoken_lang, spoken_text, timings=voice_timings)
    except TypeError:
        session = build_session(args, raw, spoken_lang, spoken_text)
    row = run_session(session, args.camera)
    print("session: " + ", ".join(f"{k}={v}" for k, v in row.items() if v not in (None, "")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
