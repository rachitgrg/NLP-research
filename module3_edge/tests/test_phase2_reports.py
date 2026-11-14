# tests/test_phase2_reports.py
# M10 report scripts (research/results/scripts): table helpers and the
# never-silently-replace rule, the pilot / sessions tables from analysis
# JSON, figure rendering into a temp folder, and the number checker
# (rounding, percentages, thousands separators, ignored IDs and dates).

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "research" / "results" / "scripts"


def _load(name: str):
    import sys

    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_table_write_never_silently_replaces(tmp_path):
    T = _load("generate_phase2_tables")
    assert T.write(tmp_path, "t.md", "a\n", False) == "wrote t.md"
    assert T.write(tmp_path, "t.md", "a\n", False) == "unchanged t.md"
    assert T.write(tmp_path, "t.md", "b\n", False).startswith("REFUSED")
    assert T.write(tmp_path, "t.md", "b\n", True) == "wrote t.md" and (tmp_path / "t.md").read_text() == "b\n"
    assert T.f(None) == "–" and T.f("0.12345") == "0.123" and T.f("abc") == "abc"


def test_pilot_and_session_tables_from_analysis(tmp_path):
    T = _load("generate_phase2_tables")
    pilot = {"summary": {"by_condition": {"A": {"participants": 6, "trials": 12, "median_time_to_touch_s": 30.5,
                                               "success_rate": 0.9, "mean_wrong_reaches": 1.2, "median_rating": 3},
                                         "B": {"participants": 6, "trials": 12, "median_time_to_touch_s": 21.0,
                                               "success_rate": 1.0, "mean_wrong_reaches": 0.4, "median_rating": 4}},
                         "median_paired_diff_B_minus_A_s": -8.0,
                         "wilcoxon": {"n": 6, "statistic": 0.0, "p_value": 0.031}}}
    p = tmp_path / "pilot_analysis_x.json"
    p.write_text(json.dumps(pilot), encoding="utf-8")
    t = T.table_16(p)
    assert "| B | 6 | 12 | 21.0 | 1.00 | 0.40 | 4.0 |" in t and "p = 0.031" in t and "not evidence of benefit" in t
    s = tmp_path / "sessions_analysis_x.json"
    s.write_text(json.dumps({"summary": {"all": {"sessions": 12, "arrived": 10, "guidance_ok": 11,
                                                 "median_first_sighting_s": 2.0, "median_arrival_s": 14.2,
                                                 "median_distance_at_arrival_m": 0.4, "max_distance_at_arrival_m": 0.6}}}),
                 encoding="utf-8")
    assert "| all | 12 | 10 | 11 | 2.0 | 14.2 | 0.40 | 0.60 |" in T.table_15(s)


def test_real_tables_render_when_inputs_exist(tmp_path):
    T = _load("generate_phase2_tables")
    chip = T.latest(T.DIRS["chip"], "chip_fit_*.csv")
    if chip is None:
        pytest.skip("EXP-16 not present")
    assert "| pico_r3 |" in T.table_14(chip, None)


def test_architecture_figure_renders(tmp_path):
    F = _load("generate_phase2_figures")
    assert F.save(F.fig_20(), tmp_path / "a.png", False) == "wrote a.png" and (tmp_path / "a.png").stat().st_size > 10_000
    assert F.save(F.fig_20(), tmp_path / "a.png", False).startswith("REFUSED")


def test_check_numbers_rules(tmp_path):
    C = _load("check_numbers")
    nums = [t for t, _, _ in C.doc_numbers(
        "MAE 0.52 m vs 1.35 m, 635,341 params, 71 % on 2026-11-12, EXP-15, D-31, C28, `0.999` fig_15 and 12 sessions")]
    assert nums == ["0.52", "1.35", "635,341"]
    floats, ints = {0.5230, 1.3473, 0.7123, 641.39}, {"635341"}
    assert C.matches("0.52", floats, ints) and C.matches("1.35", floats, ints) and C.matches("635,341", floats, ints)
    assert C.matches("71.2", floats, ints)                      # a percentage of 0.7123
    assert C.matches("641", floats, ints)                       # a rounded file value
    assert not C.matches("0.61", floats, ints) and not C.matches("999", floats, ints)


def test_check_numbers_file_values_keep_csv_fields_apart(tmp_path):
    C = _load("check_numbers")
    (tmp_path / "a.csv").write_text("x,y\n0.1469,0.232\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("635,341 params; inf\n", encoding="utf-8")
    floats, ints = C.file_values([tmp_path / "a.csv", tmp_path / "b.md"])
    assert 0.232 in floats and 0.1469 in floats and "635341" in ints
