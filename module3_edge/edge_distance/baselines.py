# edge_distance/baselines.py
# ─────────────────────────────────────────────────────────────
# Module 3 – distance baselines (WORK.md M5 step 2).
#
# B0 area rule (phase 1, D-07/D-20): "within reach" when the box covers
#    ≥ ARRIVAL_AREA (0.22 of the frame; no EDGE class has a D-20 override).
#    For a distance, a per-class log-linear mapping
#        log d = a + b · log(area fraction)
#    is fitted on the NYU training split by least squares (numpy); classes
#    with fewer than min_n instances use one shared mapping.  The slope is
#    forced ≤ 0 (bigger box = closer); a class whose fit has a positive
#    slope falls back to the shared mapping.
# B1 pinhole height and B2 pinhole best are the features log_prior_h and
#    log_prior_best (edge_distance/features.py, priors.py).
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import numpy as np

AREA_REACH_FRACTION = 0.22          # D-07 (phase 1 "reached"); D-20 changes only watch / keys
AREA_RULE_MIN_N = 30


class AreaRule:
    """B0: area fraction → distance per class, plus phase 1's area-based "within reach"."""

    def __init__(self, min_n: int = AREA_RULE_MIN_N):
        self.min_n = min_n
        self.per_class: dict[str, tuple[float, float]] = {}
        self.shared: tuple[float, float] = (0.0, 0.0)

    @staticmethod
    def _fit(log_area: np.ndarray, log_d: np.ndarray) -> tuple[float, float]:
        A = np.column_stack([np.ones_like(log_area), log_area])
        (a, b), *_ = np.linalg.lstsq(A, log_d, rcond=None)
        return float(a), float(b)

    def fit(self, classes: np.ndarray, area_frac: np.ndarray, distance: np.ndarray) -> "AreaRule":
        la, ld = np.log(area_frac), np.log(distance)
        self.shared = self._fit(la, ld)
        if self.shared[1] > 0:
            raise ValueError("shared area mapping has a positive slope")
        classes = np.asarray(classes)
        for c in np.unique(classes):
            m = classes == c
            if m.sum() >= self.min_n:
                a, b = self._fit(la[m], ld[m])
                if b <= 0:
                    self.per_class[str(c)] = (a, b)
        return self

    def predict(self, classes: np.ndarray, area_frac: np.ndarray) -> np.ndarray:
        la = np.log(np.asarray(area_frac, dtype=float))
        ab = np.array([self.per_class.get(str(c), self.shared) for c in classes])
        return np.exp(ab[:, 0] + ab[:, 1] * la)

    @staticmethod
    def within_reach(area_frac: np.ndarray, threshold: float = AREA_REACH_FRACTION) -> np.ndarray:
        return np.asarray(area_frac) >= threshold

    def to_dict(self) -> dict:
        return {"min_n": self.min_n, "shared": self.shared, "per_class": self.per_class}
