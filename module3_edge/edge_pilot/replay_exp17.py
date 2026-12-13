# edge_pilot/replay_exp17.py
# ─────────────────────────────────────────────────────────────
# Automated, tape-verified EXP-17 replay using recorded EXP-08 WAV
# queries and recorded OwnCheck v1 approach sequences (2.00 -> 0.30 m).
#
# Because faster-whisper / spaCy live in `.venv` and ai_edge_litert
# (`tflite_int8`) lives in `.venv-chip`, replay runs in two clean stages:
#   1) `.venv`      -> `transcribe`: decode EXP-08 WAVs once into JSON
#   2) `.venv-chip` -> `run`: run `edge_assistant` (`tflite_int8` +
#                      `ExportedFeatureDistance`) over OwnCheck frames
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_pilot\replay_exp17.py transcribe --out ..\research\experiments\2026-12-13_exp17_int8_replay\asr_replay.json
#   ..\.venv-chip\Scripts\python edge_pilot\replay_exp17.py run --asr-json ..\research\experiments\2026-12-13_exp17_int8_replay\asr_replay.json --export-dir edge_export\out\2026-12-12_1639_r4a_base_with_feat --head-export-dir edge_export\out\2026-12-12_1639_base_fh_s0 --out ..\research\experiments\2026-12-13_exp17_int8_replay
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import statistics
import sys
import time
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = MODULE_ROOT.parent
sys.path.insert(0, str(MODULE_ROOT))

from edge_config.config import MODULE1_ROOT, MODULE2_ROOT, OWNCHECK_DIR  # noqa: E402
from edge_pilot.analyse import session_summary, session_table  # noqa: E402
from edge_pilot.protocol import OBSERVATION_FIELDS  # noqa: E402

RECORDINGS_CSV = MODULE1_ROOT / "evaluation" / "multilingual" / "recordings.csv"
EVAL_DIR = MODULE1_ROOT / "evaluation"

# Default replay items align with EXP-17 (bottle, cup, book, keys, watch × en/hi)
# plus OwnCheck's 4th object (remote × en/hi, typed target since EXP-08 has no remote WAV).
REPLAY_SPECS: tuple[dict[str, str], ...] = (
    {"session_id": "S01", "object": "bottle", "language": "en", "scenario": "EXP17_S01_bottle_en", "prompt_id": "p01"},
    {"session_id": "S02", "object": "cup", "language": "en", "scenario": "EXP17_S02_cup_en", "prompt_id": "p02"},
    {"session_id": "S04", "object": "book", "language": "en", "scenario": "EXP17_S04_book_en", "prompt_id": "p05"},
    {"session_id": "S05", "object": "keys", "language": "en", "scenario": "EXP17_S05_keys_en", "prompt_id": "p12"},
    {"session_id": "S06", "object": "watch", "language": "en", "scenario": "EXP17_S06_watch_en", "prompt_id": "p11"},
    {"session_id": "S07", "object": "bottle", "language": "hi", "scenario": "EXP17_S07_bottle_hi", "prompt_id": "p01"},
    {"session_id": "S08", "object": "cup", "language": "hi", "scenario": "EXP17_S08_cup_hi", "prompt_id": "p02"},
    {"session_id": "S10", "object": "book", "language": "hi", "scenario": "EXP17_S10_book_hi", "prompt_id": "p05"},
    {"session_id": "S11", "object": "keys", "language": "hi", "scenario": "EXP17_S11_keys_hi", "prompt_id": "p12"},
    {"session_id": "S12", "object": "watch", "language": "hi", "scenario": "EXP17_S12_watch_hi", "prompt_id": "p11"},
    {"session_id": "R01", "object": "remote", "language": "en", "scenario": "EXP17_R01_remote_en", "prompt_id": ""},
    {"session_id": "R02", "object": "remote", "language": "hi", "scenario": "EXP17_R02_remote_hi", "prompt_id": ""},
)


def find_wav_entry(
    recordings_csv: Path, language: str, speaker: str, prompt_id: str
) -> dict[str, str] | None:
    """Find the matching quiet-room EXP-08 recording row for (language, speaker, prompt_id)."""
    if not prompt_id or not recordings_csv.is_file():
        return None
    with open(recordings_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (
                r.get("language") == language
                and r.get("speaker") == speaker
                and r.get("prompt_id") == prompt_id
                and r.get("condition") == "quiet"
            ):
                return r
    return None


def load_owncheck_approach(owncheck_v1_dir: Path, class_name: str) -> list[tuple[float, Path]]:
    """Return [(distance_m, frame_path), ...] ordered far->near (2.00 -> 0.30 m) for `class_name`."""
    placements_csv = owncheck_v1_dir / "placements_v1.csv"
    with open(placements_csv, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("class_name") == class_name and r.get("usable") == "1"]
    rows.sort(key=lambda r: float(r["distance_m"]), reverse=True)
    stream: list[tuple[float, Path]] = []
    for r in rows:
        dist = float(r["distance_m"])
        fdir = owncheck_v1_dir / r["frames_dir"]
        if not fdir.is_dir():
            fdir = owncheck_v1_dir.parent / r["frames_dir"]
        for img_path in sorted(fdir.glob("*.jpg")):
            stream.append((dist, img_path))
    return stream


def make_replay_camera_loop(
    stream: list[tuple[float, Path]],
    tracker_state: dict,
    *,
    frame_loader=None,
):
    """Build a camera_loop(detector, nav_controller, camera_index) that replays `stream`."""
    def _default_load(path: Path):
        import cv2
        return cv2.imread(str(path))

    load_img = frame_loader or _default_load

    def _loop(detector, nav_controller, camera_index=0):
        tracker_state["frames_processed"] = 0
        tracker_state["first_sighting_distance_m"] = None
        tracker_state["arrival_distance_m"] = None
        tracker_state["stopped_reason"] = "stream_exhausted"
        tracker_state["last_distance_est_m"] = None

        for dist_m, img_path in stream:
            frame = load_img(img_path)
            if frame is None:
                continue
            h, w = frame.shape[:2]
            detections = detector.detect(frame)
            step = nav_controller.process_frame(detections, w, h)
            tracker_state["frames_processed"] += 1
            if getattr(nav_controller, "ever_found", False) and tracker_state["first_sighting_distance_m"] is None:
                tracker_state["first_sighting_distance_m"] = dist_m
            if getattr(step, "distance_m", None) is not None:
                tracker_state["last_distance_est_m"] = float(step.distance_m)
            if nav_controller.finish_reason:
                tracker_state["stopped_reason"] = nav_controller.finish_reason
                if nav_controller.finish_reason == "arrived":
                    tracker_state["arrival_distance_m"] = dist_m
                break

        if not nav_controller.finish_reason:
            nav_controller.finish_reason = "not_arrived"

    return _loop


def cmd_transcribe(args) -> int:
    """Stage 1 (`.venv`): decode EXP-08 WAV clips via Module 1 HearingPipeline."""
    if str(MODULE1_ROOT) not in sys.path:
        sys.path.insert(0, str(MODULE1_ROOT))
    from speech.asr_config import ASR_BACKEND, ASR_MODEL_SIZE
    from pipeline.hearing_pipeline import HearingPipeline

    t0 = time.perf_counter()
    pipe = HearingPipeline()
    asr_load_s = round(time.perf_counter() - t0, 3)

    items = []
    for spec in REPLAY_SPECS:
        row_wav = find_wav_entry(args.recordings_csv, spec["language"], args.speaker, spec["prompt_id"])
        if row_wav is None:
            items.append({
                **spec,
                "speaker": args.speaker,
                "wav": "",
                "spoken_text": spec["object"],
                "parsed_target": spec["object"],
                "spoken_language": "",
                "asr_backend": "typed",
                "asr_model": "",
                "asr_load_s": 0.0,
                "asr_s": 0.0,
            })
            continue
        wav_path = EVAL_DIR / row_wav["audio_file"]
        t_s = time.perf_counter()
        parsed = pipe.run(str(wav_path))
        asr_s = round(time.perf_counter() - t_s, 3)
        parsed_obj = (parsed.get("object") or "").strip()
        items.append({
            **spec,
            "speaker": args.speaker,
            "wav": str(wav_path.relative_to(REPO_ROOT)),
            "spoken_text": parsed.get("text", ""),
            "parsed_target": parsed_obj,
            "spoken_language": parsed.get("language", spec["language"]),
            "asr_backend": ASR_BACKEND,
            "asr_model": ASR_MODEL_SIZE,
            "asr_load_s": asr_load_s,
            "asr_s": asr_s,
        })
        print(f"  {spec['session_id']} ({spec['object']}/{spec['language']}): "
              f"lang={items[-1]['spoken_language']} target={items[-1]['parsed_target']!r} ({asr_s:.3f}s)")

    payload = {
        "script": "module3_edge/edge_pilot/replay_exp17.py",
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "speaker": args.speaker,
        "asr_backend": ASR_BACKEND,
        "asr_model": ASR_MODEL_SIZE,
        "asr_load_s": asr_load_s,
        "items": items,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


def cmd_run(args) -> int:
    """Stage 2 (`.venv-chip`): run edge_assistant tflite_int8 over OwnCheck approach streams."""
    os.environ["TARGET_CONFIDENCE_THRESHOLD"] = f"{args.target_conf:.2f}"
    os.environ["OPEN_VOCAB_CONFIDENCE_THRESHOLD"] = f"{args.target_conf:.2f}"

    from edge_runtime import edge_assistant as EA
    from config.config import OBSTACLE_CLASSES
    from edge_voice.clip_player import CLIPS_DIR, ClipPlayer
    from edge_voice.fragments import text_index

    asr_payload = json.loads(args.asr_json.read_text(encoding="utf-8"))
    items = asr_payload["items"]
    args.out.mkdir(parents=True, exist_ok=True)
    log_dir = args.out / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Build one shared detector & estimator when running board export so startup is clean.
    base_cli = [
        "--profile", "edge",
        "--export-dir", str(args.export_dir),
        "--board-model", args.board_model,
        "--board-variant", args.board_variant,
        "--distance-model", "feature",
        "--arrival", "distance",
        "--conf", str(args.conf),
        "--no-obstacles",
    ]
    if args.head_export_dir:
        base_cli += ["--head-export-dir", str(args.head_export_dir)]
    if args.feature_run:
        base_cli += ["--feature-run", str(args.feature_run)]
    if args.strict_edge:
        base_cli.append("--strict-edge")

    def silent_clip_speaker(cli_args, language: str, target: str):
        if not (CLIPS_DIR / language).is_dir():
            return EA.default_speaker_factory(cli_args, language, target)
        return ClipPlayer(
            language=language,
            text_index=text_index(language, target, OBSTACLE_CLASSES),
            play=lambda _wav_bytes: None,
        )

    observations = []
    replay_rows = []
    for item in items:
        if not item.get("parsed_target"):
            obs = {
                "session_id": item["session_id"],
                "scenario": item["scenario"],
                "object": item["object"],
                "language": item["language"],
                "what_was_said": item.get("spoken_text", ""),
                "what_was_heard": "",
                "guidance_ok": "no",
                "finish": "asr_miss",
                "distance_at_arrival_m": "",
                "helper": "automated_replay",
                "notes": f"wav={item.get('wav') or 'typed'}; asr_miss (no parsed object)",
            }
            observations.append(obs)
            print(f"  {item['session_id']} [{item['object']}/{item['language']}]: finish=asr_miss ({obs['what_was_said']!r})", flush=True)
            continue
        cli = EA.build_parser().parse_args(base_cli + ["--scenario", item["scenario"]])
        timings = {}
        if item.get("asr_s"):
            timings = {"asr_load_s": item["asr_load_s"], "record_s": 0.0, "asr_s": item["asr_s"]}
        spoken_lang = item.get("spoken_language") or None
        session = EA.build_session(
            cli,
            item["parsed_target"],
            spoken_lang,
            item.get("spoken_text", ""),
            speaker_factory=silent_clip_speaker,
            log_dir=log_dir,
            timings=timings,
        )
        # Ensure CSV reflects the decoded ASR metadata even for replay mode.
        if item.get("asr_backend"):
            session.row["asr_backend"] = item["asr_backend"]
            session.row["asr_model"] = item["asr_model"]

        state: dict = {}
        if session.finished_early:
            row = EA.run_session(session, 0, camera_loop=lambda **kw: None, log_dir=log_dir)
            stream_len = 0
        else:
            stream = load_owncheck_approach(args.owncheck_dir, session.target)
            stream_len = len(stream)
            if not stream:
                continue
            row = EA.run_session(
                session,
                0,
                camera_loop=make_replay_camera_loop(stream, state),
                log_dir=log_dir,
            )

        missing_clips = getattr(session.speaker, "missing_texts", [])
        guidance_ok = "yes" if not missing_clips and row.get("finish_reason") in ("arrived", "unsupported") else "no"
        arr_dist = state.get("arrival_distance_m")
        obs = {
            "session_id": item["session_id"],
            "scenario": item["scenario"],
            "object": item["object"],
            "language": item["language"],
            "what_was_said": item.get("spoken_text", ""),
            "what_was_heard": item.get("parsed_target", ""),
            "guidance_ok": guidance_ok,
            "finish": row.get("finish_reason", ""),
            "distance_at_arrival_m": f"{arr_dist:.2f}" if arr_dist is not None else "",
            "helper": "automated_replay",
            "notes": (
                f"wav={item.get('wav') or 'typed'}; frames={state.get('frames_processed', 0)}/{stream_len}; "
                f"first_sight_dist={state.get('first_sighting_distance_m')}; "
                f"est_last_d={state.get('last_distance_est_m')}; missing_clips={len(missing_clips)}"
            ),
        }
        observations.append(obs)
        replay_rows.append({"row": row, "obs": obs, "state": state})
        print(
            f"  {item['session_id']} [{item['object']}/{item['language']}]: "
            f"finish={obs['finish']} arr_d={obs['distance_at_arrival_m'] or 'n/a'} "
            f"sight_s={row.get('first_sighting_s')} arr_s={row.get('arrival_s')} "
            f"asr_s={row.get('asr_s')} bytes={row.get('max_event_bytes')} clips_missing={len(missing_clips)}",
            flush=True,
        )

    obs_path = args.out / "observations_replay.csv"
    with open(obs_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OBSERVATION_FIELDS)
        w.writeheader()
        w.writerows(observations)

    logs = sorted(log_dir.glob("session_latency_*.csv"))
    log_rows = []
    for p in logs:
        with open(p, newline="", encoding="utf-8") as f:
            log_rows.extend(csv.DictReader(f))

    tbl = session_table(log_rows, observations)
    closed_tbl = [r for r in tbl if r["detector_path"] == "edge-49"]
    summary = {
        "script": "module3_edge/edge_pilot/replay_exp17.py",
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "config": {
            "export_dir": str(args.export_dir),
            "head_export_dir": str(args.head_export_dir or args.export_dir),
            "board_model": args.board_model,
            "board_variant": args.board_variant,
            "conf": args.conf,
            "target_conf": args.target_conf,
            "strict_edge": args.strict_edge,
            "speaker": asr_payload.get("speaker"),
            "asr_model": asr_payload.get("asr_model"),
        },
        "all_sessions": session_summary(tbl),
        "closed_set_only": session_summary(closed_tbl),
        "strict_edge_rejected": sum(r["detector_path"] == "strict-edge-rejected" for r in tbl),
        "asr_median_s": statistics.median([r["asr_s"] for r in tbl if r["asr_s"] is not None])
        if any(r["asr_s"] is not None for r in tbl) else None,
        "sessions": tbl,
    }
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_json = args.out / f"replay_analysis_{stamp}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {obs_path}")
    print(f"wrote {out_json}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Automated EXP-17 tflite_int8 replay (EXP-08 WAV + OwnCheck v1).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("transcribe", help="Run Whisper+spaCy over EXP-08 WAV clips (.venv)")
    p_tr.add_argument("--speaker", default="S02", help="EXP-08 speaker ID (S01/S02/S03; default S02 non-author)")
    p_tr.add_argument("--recordings-csv", type=Path, default=RECORDINGS_CSV)
    p_tr.add_argument("--out", type=Path, required=True)

    p_run = sub.add_parser("run", help="Run edge_assistant tflite_int8 over OwnCheck v1 (.venv-chip)")
    p_run.add_argument("--asr-json", type=Path, required=True)
    p_run.add_argument("--export-dir", type=Path, required=True)
    p_run.add_argument("--head-export-dir", type=Path, default=None)
    p_run.add_argument("--feature-run", type=Path, default=None)
    p_run.add_argument("--board-model", default="r4a")
    p_run.add_argument("--board-variant", default="tflite_int8")
    p_run.add_argument("--conf", type=float, default=0.25)
    p_run.add_argument("--target-conf", type=float, default=0.15)
    p_run.add_argument("--strict-edge", action="store_true", default=True)
    p_run.add_argument("--no-strict-edge", dest="strict_edge", action="store_false")
    p_run.add_argument("--owncheck-dir", type=Path, default=OWNCHECK_DIR / "v1")
    p_run.add_argument("--out", type=Path, required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "transcribe":
        return cmd_transcribe(args)
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
