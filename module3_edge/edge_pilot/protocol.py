# edge_pilot/protocol.py
# ─────────────────────────────────────────────────────────────
# Module 3 – fixed protocol for the M9 sessions (EXP-17) and the
# blindfolded pilot (EXP-18), WORK.md M9.  Pure data + small helpers;
# the scripts in this package write the sheets and analyse the results.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import socket

# EXP-17: scripted sessions, edge profile, network off.  6 objects × 2 languages,
# one attempt each, starting 2 m from the table.  "phone" = COCO "cell phone"
# (no typical size in the size table → direction-only guidance, logged);
# keys and watch are outside the 49 classes → laptop open-vocabulary fallback.
SESSION_OBJECTS: tuple[str, ...] = ("bottle", "cup", "cell phone", "book", "keys", "watch")
SESSION_LANGUAGES: tuple[str, ...] = ("en", "hi")
SESSION_START_M = 2.0
OBSERVATION_FIELDS = ["session_id", "scenario", "object", "language", "what_was_said", "what_was_heard",
                      "guidance_ok", "finish", "distance_at_arrival_m", "helper", "notes"]

# EXP-18: pilot.  Objects need a typical size so condition B can speak distance.
PILOT_OBJECTS: tuple[str, ...] = ("bottle", "cup", "bowl", "book", "remote", "mouse")
PILOT_DISTANCE_RANGE_M = (0.75, 2.5)
PILOT_SIDES: tuple[str, ...] = ("left", "centre", "right")
PILOT_TIME_LIMIT_S = 60.0
CONDITIONS = {
    "A": {"label": "direction only, area arrival", "flags": ["--arrival", "area", "--no-distance-speech"]},
    "B": {"label": "direction + distance, distance arrival", "flags": ["--arrival", "distance"]},
}
PILOT_RESULT_FIELDS = ["participant", "trial", "condition", "object", "distance_m", "side", "time_to_touch_s",
                       "success_60s", "wrong_reaches", "rating_1_5", "notes"]
MIN_N_FOR_WILCOXON = 6


def condition_order(participant_number: int) -> list[str]:
    """Counterbalanced A-B-B-A for odd participant numbers, B-A-A-B for even ones."""
    return ["A", "B", "B", "A"] if participant_number % 2 == 1 else ["B", "A", "A", "B"]


def participant_id(n: int) -> str:
    return f"P{n:02d}"


def network_is_off(host: str = "8.8.8.8", port: int = 53, timeout_s: float = 1.5) -> bool:
    """True if a DNS-port connection fails (the M9 offline check, like Test-NetConnection)."""
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return False
    except OSError:
        return True
