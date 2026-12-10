# edge_pilot/analyse.py
# ─────────────────────────────────────────────────────────────
# Module 3 – analysis of the M9 runs (WORK.md M9 step 3).
#
#   sessions  EXP-17: the edge assistant's session log rows whose scenario
#             starts with EXP17_, joined with the helper's observations.csv
#             → per-session table + summary (finished / arrived, median
#             first sighting and arrival time, |tape distance at arrival|,
#             guidance OK), overall and per language.
#   pilot     EXP-18: pilot_results.csv → per condition: median time to
#             first touch, success within 60 s, wrong reaches, rating;
#             per participant: mean of each condition and the paired
#             difference B − A; Wilcoxon signed-rank (scipy) only when at
#             least MIN_N_FOR_WILCOXON participants have both conditions,
#             else descriptive numbers only.
# Output (never overwrites): <out>/sessions_analysis_<stamp>.{csv,json} or
# pilot_analysis_<stamp>.{csv,json}, each recording inputs and date.
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_pilot\analyse.py sessions --log <session_latency csv> [--log …] --observations <csv> --out <folder>
#   ..\.venv\Scripts\python edge_pilot\analyse.py pilot --results <pilot_results.csv> --out <folder>
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_pilot.protocol import MIN_N_FOR_WILCOXON, PILOT_TIME_LIMIT_S  # noqa: E402


def _read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _num(v) -> float | None:
    try:
        return None if v in (None, "") else float(v)
    except ValueError:
        return None


def _yes(v) -> bool | None:
    s = str(v).strip().lower()
    return True if s in ("1", "yes", "y", "true") else False if s in ("0", "no", "n", "false") else None


def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


# ── EXP-17 sessions ───────────────────────────────────────────
def session_table(log_rows: list[dict], observations: list[dict]) -> list[dict]:
    """One row per planned session: the last log row with its scenario + the observation."""
    last = {}
    for r in log_rows:
        if r.get("scenario", "").startswith("EXP17_"):
            last[r["scenario"]] = r
    out = []
    for o in observations:
        r = last.get(o["scenario"], {})
        out.append({"session_id": o["session_id"], "object": o["object"], "language": o["language"],
                    "logged": bool(r), "finish_reason": r.get("finish_reason", ""),
                    "detector_path": r.get("detector_path", ""), "distance_available": r.get("distance_available", ""),
                    "first_sighting_s": _num(r.get("first_sighting_s")), "arrival_s": _num(r.get("arrival_s")),
                    "asr_s": _num(r.get("asr_s")), "guidance_ok": _yes(o.get("guidance_ok")),
                    "distance_at_arrival_m": _num(o.get("distance_at_arrival_m")),
                    "heard_correctly": (o.get("what_was_heard", "").strip().lower() == o["object"])
                    if o.get("what_was_heard") else None})
    return out


def session_summary(rows: list[dict]) -> dict:
    def summ(rs):
        n = len(rs)
        return {"sessions": n, "logged": sum(r["logged"] for r in rs),
                "arrived": sum(r["finish_reason"] == "arrived" for r in rs),
                "guidance_ok": sum(bool(r["guidance_ok"]) for r in rs),
                "median_first_sighting_s": _median(r["first_sighting_s"] for r in rs),
                "median_arrival_s": _median(r["arrival_s"] for r in rs),
                "median_distance_at_arrival_m": _median(r["distance_at_arrival_m"] for r in rs),
                "max_distance_at_arrival_m": max((r["distance_at_arrival_m"] for r in rs
                                                  if r["distance_at_arrival_m"] is not None), default=None)}
    out = {"all": summ(rows)}
    for lang in sorted({r["language"] for r in rows}):
        out[lang] = summ([r for r in rows if r["language"] == lang])
    return out


# ── EXP-18 pilot ──────────────────────────────────────────────
def pilot_rows(raw: list[dict]) -> list[dict]:
    rows = []
    for r in raw:
        t = _num(r.get("time_to_touch_s"))
        if t is None and _yes(r.get("success_60s")) is None:
            continue                                     # trial not run yet
        succ = _yes(r.get("success_60s"))
        if succ is None and t is not None:
            succ = t <= PILOT_TIME_LIMIT_S
        rows.append({"participant": r["participant"], "condition": r["condition"], "time_to_touch_s": t,
                     "success_60s": bool(succ), "wrong_reaches": _num(r.get("wrong_reaches")),
                     "rating_1_5": _num(r.get("rating_1_5"))})
    return rows


def pilot_summary(rows: list[dict]) -> dict:
    by_cond = {}
    for c in sorted({r["condition"] for r in rows}):
        rs = [r for r in rows if r["condition"] == c]
        by_cond[c] = {"trials": len(rs), "participants": len({r["participant"] for r in rs}),
                      "median_time_to_touch_s": _median(r["time_to_touch_s"] for r in rs if r["success_60s"]),
                      "success_rate": sum(r["success_60s"] for r in rs) / len(rs),
                      "mean_wrong_reaches": statistics.mean([r["wrong_reaches"] for r in rs if r["wrong_reaches"] is not None])
                      if any(r["wrong_reaches"] is not None for r in rs) else None,
                      "median_rating": _median(r["rating_1_5"] for r in rs)}
    paired = []
    for p in sorted({r["participant"] for r in rows}):
        means = {}
        for c in ("A", "B"):
            ts = [r["time_to_touch_s"] for r in rows if r["participant"] == p and r["condition"] == c
                  and r["time_to_touch_s"] is not None and r["success_60s"]]
            means[c] = statistics.mean(ts) if ts else None
        if means["A"] is not None and means["B"] is not None:
            paired.append({"participant": p, "mean_time_A_s": means["A"], "mean_time_B_s": means["B"],
                           "diff_B_minus_A_s": means["B"] - means["A"]})
    test = None
    if len(paired) >= MIN_N_FOR_WILCOXON:
        from scipy.stats import wilcoxon

        res = wilcoxon([x["diff_B_minus_A_s"] for x in paired])
        test = {"test": "Wilcoxon signed-rank (scipy.stats.wilcoxon, two-sided)", "n": len(paired),
                "statistic": float(res.statistic), "p_value": float(res.pvalue)}
    return {"by_condition": by_cond, "paired": paired,
            "median_paired_diff_B_minus_A_s": _median(x["diff_B_minus_A_s"] for x in paired),
            "wilcoxon": test if test else f"not run: {len(paired)} paired participants < {MIN_N_FOR_WILCOXON}"}


def _write(out: Path, stem: str, table: list[dict], summary: dict, inputs: dict) -> Path:
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    csv_p, json_p = out / f"{stem}_{stamp}.csv", out / f"{stem}_{stamp}.json"
    if csv_p.exists() or json_p.exists():
        raise SystemExit("output exists")
    if table:
        with open(csv_p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    json_p.write_text(json.dumps({"script": "module3_edge/edge_pilot/analyse.py", "date": dt.datetime.now().isoformat(timespec="seconds"),
                                  "inputs": inputs, "summary": summary}, indent=2, default=str), encoding="utf-8")
    return json_p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyse the M9 sessions (EXP-17) or the pilot (EXP-18).")
    ap.add_argument("kind", choices=("sessions", "pilot"))
    ap.add_argument("--log", type=Path, action="append", default=[], help="edge session_latency CSV (repeatable)")
    ap.add_argument("--observations", type=Path)
    ap.add_argument("--results", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.kind == "sessions":
        if not args.log or not args.observations:
            ap.error("sessions needs --log and --observations")
        logs = [r for p in args.log for r in _read(p)]
        table = session_table(logs, _read(args.observations))
        path = _write(args.out, "sessions_analysis", table, session_summary(table),
                      {"logs": [p.name for p in args.log], "observations": args.observations.name})
    else:
        if not args.results:
            ap.error("pilot needs --results")
        rows = pilot_rows(_read(args.results))
        summary = pilot_summary(rows)
        path = _write(args.out, "pilot_analysis", summary["paired"], summary, {"results": args.results.name})
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
