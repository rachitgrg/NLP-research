# edge_pilot/make_sheets.py
# ─────────────────────────────────────────────────────────────
# Module 3 – printable plans for M9 (WORK.md M9 steps 1–2).
#
#   sessions   EXP-17: the 12 scripted sessions (6 objects × en/hi), each
#              with its --scenario label and command, plus an empty
#              observations.csv for the helper.
#   pilot      EXP-18: per participant P01…, a counterbalanced condition
#              order (A-B-B-A odd, B-A-A-B even) and, per trial, an object,
#              a distance in 0.75–2.5 m and a side, all drawn from a
#              generator seeded with the participant number (reproducible);
#              plus an empty pilot_results.csv (participant IDs only, no
#              names).
# Never overwrites an existing file.
#
# Usage (from module3_edge/):
#   ..\.venv\Scripts\python edge_pilot\make_sheets.py sessions --out <experiment folder>
#   ..\.venv\Scripts\python edge_pilot\make_sheets.py pilot --participants 6 --out <experiment folder>
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge_pilot.protocol import (  # noqa: E402
    CONDITIONS, OBSERVATION_FIELDS, PILOT_DISTANCE_RANGE_M, PILOT_OBJECTS, PILOT_RESULT_FIELDS, PILOT_SIDES,
    SESSION_LANGUAGES, SESSION_OBJECTS, condition_order, participant_id,
)

BASE_CMD = "..\\.venv\\Scripts\\python edge_runtime\\edge_assistant.py --profile edge"


def session_plan() -> list[dict]:
    rows = []
    for i, (obj, lang) in enumerate(((o, l) for l in SESSION_LANGUAGES for o in SESSION_OBJECTS), 1):
        sid = f"S{i:02d}"
        scenario = f"EXP17_{sid}_{obj.replace(' ', '-')}_{lang}"
        rows.append({"session_id": sid, "object": obj, "language": lang, "scenario": scenario,
                     "say": f"(in {'Hindi' if lang == 'hi' else 'English'}) ask for the {obj}",
                     "command": f"{BASE_CMD} --scenario {scenario}"})
    return rows


def pilot_sheet(n: int, trials: int = 4) -> list[dict]:
    """Trials of participant n: condition order, then per trial object / distance / side from seed n."""
    order = condition_order(n)
    if trials != len(order):
        raise ValueError("the counterbalanced order has 4 trials")
    rng = np.random.default_rng(n)
    objects = rng.permutation(PILOT_OBJECTS)[:trials]
    lo, hi = PILOT_DISTANCE_RANGE_M
    rows = []
    for t, (cond, obj) in enumerate(zip(order, objects), 1):
        d = round(float(rng.uniform(lo, hi)), 2)
        side = str(rng.choice(PILOT_SIDES))
        scenario = f"EXP18_{participant_id(n)}_T{t}_{cond}"
        rows.append({"participant": participant_id(n), "trial": t, "condition": cond,
                     "condition_label": CONDITIONS[cond]["label"], "object": str(obj), "distance_m": d, "side": side,
                     "command": f"{BASE_CMD} {' '.join(CONDITIONS[cond]['flags'])} --scenario {scenario}"})
    return rows


def _write(path: Path, fields: list[str], rows: list[dict]) -> Path:
    if path.exists():
        raise SystemExit(f"{path} exists; never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M9 session plan / pilot sheets.")
    ap.add_argument("kind", choices=("sessions", "pilot"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--participants", type=int, default=6)
    args = ap.parse_args(argv)
    if args.kind == "sessions":
        plan = session_plan()
        print(_write(args.out / "session_plan.csv", list(plan[0]), plan))
        print(_write(args.out / "observations.csv", OBSERVATION_FIELDS,
                     [{"session_id": r["session_id"], "scenario": r["scenario"], "object": r["object"],
                       "language": r["language"]} for r in plan]))
    else:
        rows = [r for n in range(1, args.participants + 1) for r in pilot_sheet(n)]
        print(_write(args.out / "pilot_sheet.csv", list(rows[0]), rows))
        print(_write(args.out / "pilot_results.csv", PILOT_RESULT_FIELDS,
                     [{k: r[k] for k in ("participant", "trial", "condition", "object", "distance_m", "side")}
                      for r in rows]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
