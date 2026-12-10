# edge_pilot/run_exp17.py
# ─────────────────────────────────────────────────────────────
# Interactive guided runner for EXP-17 (12 scripted offline sessions).
# Wraps edge_runtime/edge_assistant.py --profile edge --detector r4a
# --distance-model feature --arrival distance --no-obstacles,
# auto-reads session_latency_*.csv after each run, updates
# observations.csv incrementally, and runs analyse.py sessions when all
# rows are complete.
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python.exe edge_pilot\run_exp17.py
#   ..\.venv\Scripts\python.exe edge_pilot\run_exp17.py --sessions S01 S07
#   ..\.venv\Scripts\python.exe edge_pilot\run_exp17.py --analyse-only
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import os
import socket
import subprocess
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = MODULE_ROOT.parent
sys.path.insert(0, str(MODULE_ROOT))

from edge_pilot.protocol import OBSERVATION_FIELDS  # noqa: E402

DEFAULT_EXP_DIR = REPO_ROOT / "research" / "experiments" / "2026-11-14_end_to_end_edge"
DEFAULT_LOG_DIR = MODULE_ROOT / "edge_runtime" / "logs"


def is_offline(host: str = "8.8.8.8", port: int = 53, timeout: float = 1.5) -> bool:
    """Return True when external TCP DNS probe fails (network off)."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return False
    except OSError:
        return True


def load_observations(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_observations(path: Path, rows: list[dict[str, str]]) -> None:
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OBSERVATION_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in OBSERVATION_FIELDS})
    tmp.replace(path)


def is_row_done(row: dict[str, str]) -> bool:
    return bool(row.get("finish", "").strip() and row.get("guidance_ok", "").strip())


def latest_scenario_log(log_dir: Path, scenario: str) -> dict[str, str]:
    """Return the most recent CSV row whose scenario equals `scenario`."""
    best: dict[str, str] = {}
    if not log_dir.exists():
        return best
    for p in sorted(log_dir.glob("session_latency_*.csv")):
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("scenario", "") == scenario:
                    best = r
    return best


def normalize_yes_no(text: str) -> str:
    s = text.strip().lower()
    if s in ("y", "yes", "1", "true"):
        return "yes"
    if s in ("n", "no", "0", "false"):
        return "no"
    return s


def default_utterance(obj: str, lang: str) -> str:
    if lang == "hi":
        return f"Mera {obj} kahan hai?"
    return f"Where is my {obj}?"


def build_assistant_env(target_conf: float, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return subprocess environment setting target-only and open-vocab confidence thresholds."""
    env = dict(os.environ if base_env is None else base_env)
    val = f"{target_conf:.2f}"
    env["TARGET_CONFIDENCE_THRESHOLD"] = val
    env["OPEN_VOCAB_CONFIDENCE_THRESHOLD"] = val
    return env


def build_assistant_cmd(
    scenario: str,
    *,
    detector: str = "r4a",
    distance_model: str = "feature",
    arrival: str = "distance",
    device: str = "cpu",
    camera: int = 0,
    duration: int = 5,
    extra_target: str | None = None,
) -> list[str]:
    cmd = [
        sys.executable,
        str(MODULE_ROOT / "edge_runtime" / "edge_assistant.py"),
        "--profile", "edge",
        "--detector", detector,
        "--distance-model", distance_model,
        "--arrival", arrival,
        "--no-obstacles",
        "--device", device,
        "--camera", str(camera),
        "--duration", str(duration),
        "--scenario", scenario,
    ]
    if extra_target:
        cmd += ["--target", extra_target]
    return cmd


def prompt_observation(
    row: dict[str, str],
    log_row: dict[str, str],
    helper: str = "author",
    input_fn=input,
) -> dict[str, str]:
    obj = row["object"]
    lang = row["language"]
    said_default = default_utterance(obj, lang)
    heard_default = log_row.get("target", "").strip()
    finish_default = log_row.get("finish_reason", "").strip() or "arrived"

    said = input_fn(f"  1) Spoken sentence [Enter='{said_default}']: ").strip() or said_default
    heard = input_fn(f"  2) Heard target [Enter='{heard_default or obj}']: ").strip() or (heard_default or obj)
    while True:
        g_raw = normalize_yes_no(input_fn("  3) Guidance OK? (y/n): "))
        if g_raw in ("yes", "no"):
            break
        print("     Please enter y or n.")
    finish = input_fn(f"  4) Finish [Enter='{finish_default}']: ").strip() or finish_default
    dist = input_fn("  5) Tape distance at arrival in m (e.g. 0.42; Enter if N/A): ").strip()
    notes = input_fn("  6) Notes [Enter to skip]: ").strip()

    updated = dict(row)
    updated.update({
        "what_was_said": said,
        "what_was_heard": heard,
        "guidance_ok": g_raw,
        "finish": finish,
        "distance_at_arrival_m": dist,
        "helper": helper,
        "notes": notes,
    })
    return updated


def run_analysis(exp_dir: Path, log_dir: Path) -> int:
    logs = sorted(log_dir.glob("session_latency_*.csv"))
    if not logs:
        print(f"No session_latency_*.csv found in {log_dir}; skipping analyse.py.")
        return 1
    cmd = [sys.executable, str(MODULE_ROOT / "edge_pilot" / "analyse.py"), "sessions"]
    for p in logs:
        cmd += ["--log", str(p)]
    cmd += ["--observations", str(exp_dir / "observations.csv"), "--out", str(exp_dir)]
    print("Running analysis:", " ".join(cmd))
    return subprocess.run(cmd, check=False).returncode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Interactive EXP-17 offline session runner.")
    ap.add_argument("--exp-dir", type=Path, default=DEFAULT_EXP_DIR)
    ap.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    ap.add_argument("--detector", default="r4a")
    ap.add_argument("--distance-model", choices=("m5", "feature", "none"), default="feature")
    ap.add_argument("--arrival", choices=("distance", "area"), default="distance")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--duration", type=int, default=5, help="Voice capture seconds per session")
    ap.add_argument("--target-conf", type=float, default=0.15,
                    help="Target-class and open-vocab confidence threshold (non-target stays 0.25)")
    ap.add_argument("--helper", default="author")
    ap.add_argument("--sessions", nargs="*", help="Only run these session IDs (e.g. S01 S07)")
    ap.add_argument("--redo", nargs="*", default=[], help="Redo these session IDs even if filled")
    ap.add_argument("--allow-online-test", action="store_true", help="Skip network-off check (dev only)")
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args(argv)

    obs_path = args.exp_dir / "observations.csv"
    if args.analyse_only:
        return run_analysis(args.exp_dir, args.log_dir)

    if not args.allow_online_test and not is_offline():
        print("ERROR: Network appears ON (8.8.8.8:53 reachable). Enable Airplane mode / turn Wi-Fi off before EXP-17.")
        return 2

    rows = load_observations(obs_path)
    selected = set(args.sessions) if args.sessions else None
    redo = set(args.redo)
    pending = [
        i for i, r in enumerate(rows)
        if (selected is None or r["session_id"] in selected) and (not is_row_done(r) or r["session_id"] in redo)
    ]
    if not pending:
        print("All matching sessions in observations.csv are already filled.")
        return run_analysis(args.exp_dir, args.log_dir)

    print(f"EXP-17 offline pre-check PASSED. {len(pending)} session(s) remaining.")
    print(f"Profile: edge | detector={args.detector} | distance={args.distance_model} | "
          f"arrival={args.arrival} | target_conf={args.target_conf:.2f} (other classes 0.25)")
    child_env = build_assistant_env(args.target_conf)

    for idx in pending:
        row = rows[idx]
        lang_label = "HINDI" if row["language"] == "hi" else "ENGLISH"
        print("\n" + "=" * 60)
        print(f"Session {row['session_id']} / 12  |  Object: {row['object']}  |  Language: {lang_label}")
        print(f"Place {row['object']} on table ~2.0 m ahead. Say e.g. '{default_utterance(row['object'], row['language'])}'")
        action = input("Press [Enter] to start session, [s] to skip, or [q] to quit: ").strip().lower()
        if action == "q":
            break
        if action == "s":
            continue

        cmd = build_assistant_cmd(
            row["scenario"],
            detector=args.detector,
            distance_model=args.distance_model,
            arrival=args.arrival,
            device=args.device,
            camera=args.camera,
            duration=args.duration,
        )
        subprocess.run(cmd, env=child_env, check=False)
        log_row = latest_scenario_log(args.log_dir, row["scenario"])
        if log_row:
            print(
                f"Log captured -> target='{log_row.get('target', '')}', "
                f"finish='{log_row.get('finish_reason', '')}', "
                f"first_sighting={log_row.get('first_sighting_s', '')}s, "
                f"arrival={log_row.get('arrival_s', '')}s"
            )
        else:
            print("Warning: no matching row found in session_latency_*.csv yet.")

        rows[idx] = prompt_observation(row, log_row, helper=args.helper)
        save_observations(obs_path, rows)
        print(f"Saved {row['session_id']} to {obs_path}.")

    if all(is_row_done(r) for r in rows):
        return run_analysis(args.exp_dir, args.log_dir)
    remaining_ids = [r["session_id"] for r in rows if not is_row_done(r)]
    print(f"Paused cleanly. Remaining unfilled sessions: {remaining_ids}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
