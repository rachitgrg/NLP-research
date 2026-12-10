# tests/test_priors.py
# Module 3 – pinhole distance prior (hand-computed values).

from __future__ import annotations

import pytest

from edge_distance.priors import best_prior, pinhole_distance, pinhole_distance_w, touches_edge


def test_pinhole_height_hand_computed():
    # fy = 600 px, object 0.25 m tall, box 150 px tall → 0.25 × 600 / 150 = 1.0 m
    assert pinhole_distance(150, 0.25, 600) == pytest.approx(1.0)
    # same object at 300 px → 0.5 m
    assert pinhole_distance(300, 0.25, 600) == pytest.approx(0.5)


def test_pinhole_width_hand_computed():
    # fx = 620 px, 0.31 m wide, 62 px → 3.1 m
    assert pinhole_distance_w(62, 0.31, 620) == pytest.approx(3.1)


@pytest.mark.parametrize("args", [(0, 0.25, 600), (150, 0, 600), (150, 0.25, -1)])
def test_rejects_non_positive(args):
    with pytest.raises(ValueError):
        pinhole_distance(*args)
    with pytest.raises(ValueError):
        pinhole_distance_w(*args)


def test_touches_edge():
    edges = touches_edge([0, 100, 200, 479.5], 640, 480)
    assert edges == {"left": True, "right": False, "top": False, "bottom": True}


def test_best_prior_uses_height_for_a_whole_box():
    p = best_prior([300, 100, 360, 250], real_h_m=0.25, real_w_m=0.08, fx=600, fy=600, image_w=640, image_h=480)
    assert p.source == "height" and p.distance_m == pytest.approx(1.0)


def test_best_prior_uses_width_when_cut_at_top_or_bottom():
    # cut at the bottom: height unreliable; width 60 px, 0.08 m, fx 600 → 0.8 m
    p = best_prior([300, 300, 360, 480], real_h_m=0.25, real_w_m=0.08, fx=600, fy=600, image_w=640, image_h=480)
    assert p.source == "width" and p.distance_m == pytest.approx(0.8)
    p = best_prior([300, 0, 360, 100], real_h_m=0.25, real_w_m=0.08, fx=600, fy=600, image_w=640, image_h=480)
    assert p.source == "width"


def test_best_prior_keeps_height_when_cut_on_a_side_too():
    p = best_prior([0, 300, 60, 480], real_h_m=0.25, real_w_m=0.08, fx=600, fy=600, image_w=640, image_h=480)
    assert p.source == "height"
