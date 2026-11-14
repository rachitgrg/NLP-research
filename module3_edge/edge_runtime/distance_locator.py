# edge_runtime/distance_locator.py
# ─────────────────────────────────────────────────────────────
# Module 3 – SpatialLocator with metric distance (WORK.md M8 step 3).
#
# Same public methods as module2's SpatialLocator, so NavigationController
# takes it through its existing locator= argument (its 5-frame arrival
# confirmation is unchanged):
#   locate(bbox, frame_width, frame_height) → SpatialLocation
#   format_guidance(location, target_name, language) → text
#
#   zones          unchanged (module2 SpatialLocator)
#   distance_m     from a distance estimator (distance_estimator.py) for
#                  the target's box in the frame seen by observe()
#   is_reached     arrival "distance": distance_m ≤ REACH_DISTANCE_M;
#                  arrival "area" (pilot condition A), or no distance
#                  (class without a size): the phase-1 area rule
#   spoken bucket  DISTANCE_BUCKETS with BUCKET_HYSTERESIS_M (BucketTracker)
#   guidance       "<Obj>, left." + " About one metre." (speak_distance)
# format_guidance returns an Utterance: the text plus its clip keys, for
# the ClipPlayer; TTSSpeaker treats it as plain text.
#
# The detector wrapper (ObservingDetector) hands every frame and its
# detections to observe(), so locate() knows the box's confidence and has
# the pixels for the feature-aware head.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

from dataclasses import replace
from typing import Any, Sequence

import numpy as np

from edge_config.config import BUCKET_HYSTERESIS_M, DISTANCE_BUCKETS, REACH_DISTANCE_M
from edge_voice.clip_player import Utterance
from edge_voice.fragments import compose
from guidance.phrases import phrase
from guidance.spatial_locator import HorizontalZone, SpatialLocation, SpatialLocator

ZONE_KEYS = {HorizontalZone.CENTER: "target_ahead", HorizontalZone.FAR_LEFT: "target_far_left",
             HorizontalZone.LEFT: "target_left", HorizontalZone.RIGHT: "target_right",
             HorizontalZone.FAR_RIGHT: "target_far_right"}


def bucket_of(d: float, buckets=DISTANCE_BUCKETS) -> str:
    """lower < d ≤ upper (the first bucket includes 0)."""
    for key, lo, hi in buckets:
        if d <= hi and (d > lo or lo == 0.0):
            return key
    return buckets[-1][0]


class BucketTracker:
    """Spoken bucket with hysteresis: the current bucket is kept while the distance stays
    within its bounds widened by `hysteresis` metres, so the spoken distance doesn't flicker."""

    def __init__(self, buckets=DISTANCE_BUCKETS, hysteresis: float = BUCKET_HYSTERESIS_M):
        self.buckets = {k: (lo, hi) for k, lo, hi in buckets}
        self.order = [k for k, _, _ in buckets]
        self.hysteresis = hysteresis
        self.current: str | None = None

    def update(self, d: float | None) -> str | None:
        if d is None:
            return self.current
        if self.current is not None:
            lo, hi = self.buckets[self.current]
            if lo - self.hysteresis < d <= hi + self.hysteresis:
                return self.current
        self.current = bucket_of(d, [(k, *self.buckets[k]) for k in self.order])
        return self.current

    def reset(self) -> None:
        self.current = None


class DistanceLocator:
    def __init__(self, target: str, estimator=None, reach_m: float = REACH_DISTANCE_M, arrival: str = "distance",
                 speak_distance: bool = True, hysteresis: float = BUCKET_HYSTERESIS_M,
                 base: SpatialLocator | None = None):
        if arrival not in ("distance", "area"):
            raise ValueError("arrival must be 'distance' or 'area'")
        self.target = target.strip().lower()
        self.estimator = estimator
        self.reach_m = reach_m
        self.arrival = arrival
        self.speak_distance = speak_distance
        self.base = base or SpatialLocator.for_target(self.target)
        self.tracker = BucketTracker(hysteresis=hysteresis)
        self.distance_available = estimator is not None and estimator.known(self.target)
        self._frame: np.ndarray | None = None
        self._detections: list[dict[str, Any]] = []
        self.last_distance: float | None = None
        self.last_confidence: float | None = None

    # ── fed by ObservingDetector every frame ────────────────────
    def observe(self, frame: np.ndarray, detections: list[dict[str, Any]]) -> None:
        self._frame, self._detections = frame, detections

    def _confidence(self, bbox: Sequence[float]) -> float:
        """Confidence of the observed detection with this box (the matcher returns it unchanged)."""
        bb = [float(v) for v in bbox]
        for d in self._detections:
            if [float(v) for v in d["bbox"]] == bb:
                return float(d["confidence"])
        return 1.0

    # ── SpatialLocator interface ────────────────────────────────
    def locate(self, bbox, frame_width: int, frame_height: int) -> SpatialLocation:
        loc = self.base.locate(bbox, frame_width, frame_height)
        d = None
        if self.distance_available and self._frame is not None:
            self.last_confidence = self._confidence(bbox)
            d = self.estimator.estimate(self.target, bbox, self.last_confidence, self._frame)
        self.last_distance = d
        self.tracker.update(d)
        reached = (d <= self.reach_m) if (self.arrival == "distance" and d is not None) else loc.is_reached
        return replace(loc, distance_m=d, is_reached=bool(reached))

    def bucket(self, location: SpatialLocation) -> str | None:
        return self.tracker.current if location.distance_m is not None else None

    def format_guidance(self, location: SpatialLocation, target_name: str = "object", language: str = "en") -> Utterance:
        if location.is_reached:
            key = "target_reached"
            return Utterance(phrase(key, language, obj=target_name), compose(key, language, obj=target_name))
        key = ZONE_KEYS[location.zone]
        text, keys = phrase(key, language, obj=target_name), compose(key, language, obj=target_name)
        b = self.bucket(location)
        if self.speak_distance and b is not None:
            dk = f"distance_{b}"
            text, keys = f"{text} {phrase(dk, language)}", keys + compose(dk, language)
        return Utterance(text, keys)

    def reset(self) -> None:
        self.tracker.reset()
        self.last_distance = self.last_confidence = None


class ObservingDetector:
    """Wraps a detector (YOLODetector / HybridDetector interface) and shows every frame and its
    detections to the locator before the controller sees them."""

    def __init__(self, detector, locator: DistanceLocator):
        self.detector, self.locator = detector, locator

    def detect(self, frame: np.ndarray) -> list[dict[str, Any]]:
        dets = self.detector.detect(frame)
        self.locator.observe(frame, dets)
        return dets

    def __getattr__(self, name: str):          # class_names, confidence_threshold, set_target, …
        return getattr(self.detector, name)
