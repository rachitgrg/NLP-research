# tests/test_edge_pilot.py
# Module 3 – M9 sheets and analysis (EXP-17 sessions, EXP-18 pilot):
# session plan (12 sessions, unique scenarios), pilot sheets (reproducible
# from the participant number, counterbalanced, valid ranges), the offline
# check, and both analyses on hand-made inputs (Wilcoxon only from n = 6).

from __future__ import annotations

import csv
import json

import pytest

from edge_pilot import analyse as A
from edge_pilot import make_sheets as M
from edge_pilot import protocol as P


def test_session_plan_has_12_unique_sessions():
    plan = M.session_plan()
    assert len(plan) == 12 and len({r["scenario"] for r in plan}) == 12
    assert {r["language"] for r in plan} == {"en", "hi"} and all("--scenario EXP17_" in r["command"] for r in plan)


def test_pilot_sheet_reproducible_and_counterbalanced():
    a, b = M.pilot_sheet(3), M.pilot_sheet(3)
    assert a == b                                               # seed = participant number
    assert [r["condition"] for r in a] == ["A", "B", "B", "A"]
    assert [r["condition"] for r in M.pilot_sheet(4)] == ["B", "A", "A", "B"]
    for r in a:
        assert 0.75 <= r["distance_m"] <= 2.5 and r["side"] in P.PILOT_SIDES and r["object"] in P.PILOT_OBJECTS
    assert len({r["object"] for r in a}) == 4                   # no object twice for one person
    assert "--no-distance-speech" in a[0]["command"] and "--arrival distance" in a[1]["command"]


def test_make_sheets_never_overwrites(tmp_path):
    M.main(["pilot", "--participants", "2", "--out", str(tmp_path)])
    rows = list(csv.DictReader(open(tmp_path / "pilot_results.csv", encoding="utf-8")))
    assert len(rows) == 8 and set(rows[0]) == set(P.PILOT_RESULT_FIELDS) and rows[0]["participant"] == "P01"
    with pytest.raises(SystemExit):
        M.main(["pilot", "--participants", "2", "--out", str(tmp_path)])


def test_network_check_reports_off_when_connect_fails(monkeypatch):
    import socket

    def boom(*a, **k):
        raise OSError("no route")

    monkeypatch.setattr(socket, "create_connection", boom)
    assert P.network_is_off() is True


def test_sessions_analysis():
    obs = [{"session_id": "S01", "scenario": "EXP17_S01_bottle_en", "object": "bottle", "language": "en",
            "what_was_heard": "bottle", "guidance_ok": "yes", "distance_at_arrival_m": "0.38"},
           {"session_id": "S02", "scenario": "EXP17_S02_cup_hi", "object": "cup", "language": "hi",
            "what_was_heard": "", "guidance_ok": "no", "distance_at_arrival_m": ""}]
    logs = [{"scenario": "EXP17_S01_bottle_en", "finish_reason": "timeout", "arrival_s": ""},
            {"scenario": "EXP17_S01_bottle_en", "finish_reason": "arrived", "first_sighting_s": "1.2", "arrival_s": "9.5"},
            {"scenario": "other", "finish_reason": "arrived"}]
    t = A.session_table(logs, obs)
    assert t[0]["finish_reason"] == "arrived" and t[0]["heard_correctly"] is True     # last row of the scenario
    assert t[1]["logged"] is False
    s = A.session_summary(t)
    assert s["all"]["arrived"] == 1 and s["en"]["median_arrival_s"] == 9.5 and s["hi"]["guidance_ok"] == 0


def _pilot(n_participants):
    rows = []
    for p in range(1, n_participants + 1):
        for c, t in (("A", 30 + p), ("B", 20 + p), ("B", 22 + p), ("A", 28 + p)):
            rows.append({"participant": f"P{p:02d}", "condition": c, "time_to_touch_s": str(t), "success_60s": "yes",
                         "wrong_reaches": "1" if c == "A" else "0", "rating_1_5": "3" if c == "A" else "4"})
    rows.append({"participant": "P01", "condition": "A", "time_to_touch_s": "", "success_60s": ""})   # not run
    return A.pilot_rows(rows)


def test_pilot_analysis_descriptive_below_n6():
    s = A.pilot_summary(_pilot(4))
    assert s["by_condition"]["A"]["trials"] == 8 and s["by_condition"]["B"]["success_rate"] == 1.0
    assert s["median_paired_diff_B_minus_A_s"] == pytest.approx(-8.0)
    assert isinstance(s["wilcoxon"], str) and s["wilcoxon"].startswith("not run")


def test_pilot_analysis_runs_wilcoxon_from_n6(tmp_path):
    s = A.pilot_summary(_pilot(6))
    assert s["wilcoxon"]["n"] == 6 and 0 <= s["wilcoxon"]["p_value"] <= 1
    path = A._write(tmp_path, "pilot_analysis", s["paired"], s, {"results": "x.csv"})
    assert json.loads(path.read_text(encoding="utf-8"))["summary"]["wilcoxon"]["n"] == 6


def test_failed_trial_counts_as_failure():
    rows = A.pilot_rows([{"participant": "P01", "condition": "A", "time_to_touch_s": "", "success_60s": "no"},
                         {"participant": "P01", "condition": "B", "time_to_touch_s": "75", "success_60s": ""}])
    assert [r["success_60s"] for r in rows] == [False, False]                # 75 s > 60 s limit
