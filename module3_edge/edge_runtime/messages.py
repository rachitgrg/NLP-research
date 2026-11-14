# edge_runtime/messages.py
# ─────────────────────────────────────────────────────────────
# Module 3 – guidance events between the "device" (camera, detector,
# distance, controller) and the "speaker" side (WORK.md M8 step 5).
#
# On the planned hardware the Grove board sends these over UART/I2C to
# the board that plays the clips, so one event must stay small: compact
# JSON, short keys and codes, under 100 bytes (MAX_EVENT_BYTES, tested
# with the longest object name).
#   GuidanceEvent(obj, zone, dist_m, bucket, conf, state, t)
#   to_json() / from_json()
# In the laptop build the controller speaks itself; events go to an
# in-process queue (EventBus) and to edge_runtime/logs/events_<date>.jsonl
# (gitignored), so a session can be replayed and the link size checked.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import datetime as dt
import json
import queue
from dataclasses import dataclass
from pathlib import Path

from edge_config.config import DISTANCE_BUCKETS, MODULE_ROOT

LOG_DIR = MODULE_ROOT / "edge_runtime" / "logs"
MAX_EVENT_BYTES = 100
ZONE_CODES = {"far_left": "FL", "left": "L", "center": "C", "right": "R", "far_right": "FR"}
STATE_CODES = {"SEARCHING": "S", "GUIDING": "G", "OBSTRUCTED": "O", "ARRIVED": "A", "LOST": "L", "UNSUPPORTED": "U"}
BUCKET_KEYS = [k for k, _, _ in DISTANCE_BUCKETS]
_ZONES = {v: k for k, v in ZONE_CODES.items()}
_STATES = {v: k for k, v in STATE_CODES.items()}


@dataclass(frozen=True)
class GuidanceEvent:
    obj: str                      # English class name
    zone: str | None              # HorizontalZone value or None (target not seen)
    dist_m: float | None
    bucket: str | None            # DISTANCE_BUCKETS key
    conf: float | None
    state: str                    # NavigationState value
    t: float                      # seconds since session start

    def to_json(self) -> str:
        d = {"o": self.obj, "s": STATE_CODES.get(self.state, self.state), "t": round(self.t, 2)}
        if self.zone is not None:
            d["z"] = ZONE_CODES.get(self.zone, self.zone)
        if self.dist_m is not None:
            d["d"] = round(self.dist_m, 2)
        if self.bucket is not None:
            d["b"] = BUCKET_KEYS.index(self.bucket)
        if self.conf is not None:
            d["c"] = round(self.conf, 2)
        return json.dumps(d, separators=(",", ":"), ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> "GuidanceEvent":
        d = json.loads(s)
        return cls(obj=d["o"], zone=_ZONES.get(d["z"], d["z"]) if "z" in d else None, dist_m=d.get("d"),
                   bucket=BUCKET_KEYS[d["b"]] if "b" in d else None, conf=d.get("c"),
                   state=_STATES.get(d["s"], d["s"]), t=float(d["t"]))


def event_from_step(step, locator, t: float) -> GuidanceEvent:
    """Event for one NavigationStep (module2 navigation_state) and the DistanceLocator's state."""
    loc = step.spatial_location
    return GuidanceEvent(obj=step.target_name, zone=loc.zone.value if loc is not None else None,
                         dist_m=loc.distance_m if loc is not None else None,
                         bucket=locator.bucket(loc) if (loc is not None and locator is not None) else None,
                         conf=getattr(locator, "last_confidence", None) if loc is not None else None,
                         state=step.state.value, t=t)


class EventBus:
    """In-process queue to the speaker side + a JSON-lines log."""

    def __init__(self, log_dir: Path | None = LOG_DIR, maxsize: int = 256):
        self.queue: "queue.Queue[GuidanceEvent]" = queue.Queue(maxsize=maxsize)
        self.path = None
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            self.path = log_dir / f"events_{dt.date.today().isoformat()}.jsonl"
        self.max_bytes = 0

    def publish(self, ev: GuidanceEvent) -> None:
        line = ev.to_json()
        self.max_bytes = max(self.max_bytes, len(line.encode("utf-8")))
        if self.queue.full():
            self.queue.get_nowait()                  # keep the newest events
        self.queue.put_nowait(ev)
        if self.path is not None:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
