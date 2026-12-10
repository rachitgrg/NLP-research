from __future__ import annotations

import csv
from pathlib import Path
import sys

MODULE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODULE_ROOT))

from edge_pilot import run_exp17  # noqa: E402
from edge_pilot.protocol import OBSERVATION_FIELDS  # noqa: E402


def test_build_assistant_cmd_uses_r4a_feature_defaults():
    cmd = run_exp17.build_assistant_cmd("EXP17_S01_bottle_en")
    joined = " ".join(cmd)
    assert "--profile edge" in joined
    assert "--detector r4a" in joined
    assert "--distance-model feature" in joined
    assert "--arrival distance" in joined
    assert "--no-obstacles" in joined
    assert "--scenario EXP17_S01_bottle_en" in joined
    env = run_exp17.build_assistant_env(0.15, {})
    assert env["TARGET_CONFIDENCE_THRESHOLD"] == "0.15"
    assert env["OPEN_VOCAB_CONFIDENCE_THRESHOLD"] == "0.15"


def test_observations_roundtrip_and_latest_log(tmp_path: Path):
    obs = tmp_path / "observations.csv"
    rows = [{
        "session_id": "S01",
        "scenario": "EXP17_S01_bottle_en",
        "object": "bottle",
        "language": "en",
    }]
    run_exp17.save_observations(obs, rows)
    loaded = run_exp17.load_observations(obs)
    assert not run_exp17.is_row_done(loaded[0])

    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    with open(log_dir / "session_latency_2026-12-07.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["scenario", "target", "finish_reason", "arrival_s"])
        w.writeheader()
        w.writerow({"scenario": "EXP17_S01_bottle_en", "target": "bottle", "finish_reason": "stopped", "arrival_s": ""})
        w.writerow({"scenario": "EXP17_S01_bottle_en", "target": "bottle", "finish_reason": "arrived", "arrival_s": "11.4"})

    latest = run_exp17.latest_scenario_log(log_dir, "EXP17_S01_bottle_en")
    assert latest["finish_reason"] == "arrived"
    answers = iter(["", "", "y", "", "0.41", "clean"])
    updated = run_exp17.prompt_observation(loaded[0], latest, helper="author", input_fn=lambda _: next(answers))
    run_exp17.save_observations(obs, [updated])
    reloaded = run_exp17.load_observations(obs)
    assert list(reloaded[0].keys()) == OBSERVATION_FIELDS
    assert run_exp17.is_row_done(reloaded[0])
    assert reloaded[0]["what_was_heard"] == "bottle"
    assert reloaded[0]["guidance_ok"] == "yes"
    assert reloaded[0]["distance_at_arrival_m"] == "0.41"
