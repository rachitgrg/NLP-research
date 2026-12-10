# tests/test_edge_config.py
# Module 3 – edge_config: defaults, env overrides, buckets, path helper.

from __future__ import annotations

import importlib
import sys

import edge_config.config as cfg


def test_defaults():
    assert (cfg.CAMERA_INDEX, cfg.CAPTURE_WIDTH, cfg.CAPTURE_HEIGHT) == (0, 640, 480)
    assert cfg.REACH_DISTANCE_M == 0.45 and cfg.ARRIVAL_CONFIRM_FRAMES == 5
    assert cfg.CLOSE_RANGE_GUARD_MODE == "prior"
    assert cfg.BUCKET_HYSTERESIS_M == 0.10
    assert cfg.EDGE_DETECTOR == "yolo26n" and cfg.EDGE_IMGSZ == 320
    assert cfg.EDGE_DATA_DIR == cfg.DATA_DIR / "edge_dataset"
    assert len(cfg.EDGE_CLASSES) == 49


def test_buckets_are_contiguous_and_start_at_reach():
    buckets = cfg.DISTANCE_BUCKETS
    assert [b[0] for b in buckets] == ["within_reach", "half_metre", "one_metre", "one_and_half_metres",
                                       "two_metres", "three_metres"]
    assert buckets[0][1:] == (0.0, cfg.REACH_DISTANCE_M)
    for (_, _, upper), (_, lower, _) in zip(buckets, buckets[1:]):
        assert upper == lower
    assert [b[2] for b in buckets[1:-1]] == [0.75, 1.25, 1.75, 2.5]
    assert buckets[-1][2] == float("inf")


def test_env_override(monkeypatch):
    monkeypatch.setenv("REACH_DISTANCE_M", "0.5")
    monkeypatch.setenv("EDGE_IMGSZ", "224")
    monkeypatch.setenv("DATA_DIR", "X:/somewhere")
    try:
        reloaded = importlib.reload(cfg)
        assert reloaded.REACH_DISTANCE_M == 0.5 and reloaded.EDGE_IMGSZ == 224
        assert reloaded.EDGE_DATA_DIR.as_posix() == "X:/somewhere/edge_dataset"
        assert reloaded.DISTANCE_BUCKETS[0][2] == 0.5
    finally:
        monkeypatch.undo()
        importlib.reload(cfg)


def test_phase1_paths_are_appended_not_prepended():
    cfg.add_phase1_to_path()
    assert str(cfg.MODULE2_ROOT) in sys.path and str(cfg.MODULE1_ROOT) in sys.path
    assert sys.path.index(str(cfg.MODULE2_ROOT)) < sys.path.index(str(cfg.MODULE1_ROOT))
    assert sys.path.index(str(cfg.MODULE_ROOT)) < sys.path.index(str(cfg.MODULE2_ROOT))
