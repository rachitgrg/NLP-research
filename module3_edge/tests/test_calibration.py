# tests/test_calibration.py
# Module 3 – checkerboard geometry and calibration with synthetic views
# (no camera): views are made by projecting the board with a known camera,
# so the recovered fx/fy and the board distance can be checked exactly.

from __future__ import annotations

import cv2
import numpy as np
import pytest

from edge_calib.camera import open_camera
from edge_calib.calibrate_camera import calibration_record
from edge_calib.check_board_distance import check_result, resolve_pattern
from edge_calib.checkerboard import (PATTERN, board_distance, calibrate, find_corners, object_points,
                                     parse_pattern, render_board)

K = np.array([[600.0, 0, 320], [0, 605.0, 240], [0, 0, 1]])
SQUARE = 0.025
SIZE = (640, 480)


def _project(rvec, tvec):
    pts, _ = cv2.projectPoints(object_points(PATTERN, SQUARE), np.array(rvec, float), np.array(tvec, float),
                               K, np.zeros(5))
    return pts.astype(np.float32)


def _views():
    views = []
    for rx in (-0.3, 0.0, 0.3):
        for ry in (-0.3, 0.0, 0.3):
            views.append(_project([rx, ry, 0.05], [-0.1, -0.06, 0.5 + 0.1 * (rx + ry)]))
    return views


def test_object_points_grid():
    pts = object_points((3, 2), 0.02)
    assert pts.shape == (6, 3)
    assert np.allclose(pts[1], [0.02, 0, 0]) and np.allclose(pts[3], [0, 0.02, 0])


def test_rendered_board_is_found_with_all_corners():
    corners = find_corners(render_board(PATTERN, square_px=40, margin_px=40))
    assert corners is not None and corners.shape == (PATTERN[0] * PATTERN[1], 1, 2)


def test_blank_image_has_no_board():
    assert find_corners(np.full((200, 200), 255, np.uint8)) is None


def test_calibrate_recovers_known_intrinsics():
    result = calibrate(_views(), SIZE, PATTERN, SQUARE)
    assert result["fx"] == pytest.approx(600, rel=0.01) and result["fy"] == pytest.approx(605, rel=0.01)
    assert result["cx"] == pytest.approx(320, abs=3) and result["cy"] == pytest.approx(240, abs=3)
    assert result["rms"] < 0.01 and result["n_views"] == 9 and len(result["dist"]) == 5


def test_calibrate_needs_views():
    with pytest.raises(ValueError):
        calibrate(_views()[:2], SIZE)


def test_board_distance_fronto_parallel():
    corners = _project([0, 0, 0], [-0.1, -0.0625, 1.0])     # board facing the camera at 1.0 m
    est = board_distance(corners, fx=600, fy=605, square_m=SQUARE)
    assert est["distance_m"] == pytest.approx(1.0, rel=0.01)
    assert est["distance_w_m"] == pytest.approx(1.0, rel=0.01) and est["distance_h_m"] == pytest.approx(1.0, rel=0.01)


CHESS = (7, 7)            # inner corners of an 8 × 8 chess board
CHESS_SQUARE = 0.05


def _project_chess(tvec):
    pts, _ = cv2.projectPoints(object_points(CHESS, CHESS_SQUARE), np.zeros(3), np.array(tvec, float), K, np.zeros(5))
    return pts.astype(np.float32)


def _turn_90(corners, pattern):
    """The same corners in the order OpenCV may report after a 90° turn of a square board."""
    cols, rows = pattern
    grid = corners.reshape(rows, cols, 2)
    return np.ascontiguousarray(np.rot90(grid)).reshape(-1, 1, 2)


@pytest.mark.parametrize("text, expected", [("7x7", (7, 7)), ("9x6", (9, 6)), (" 7X7 ", (7, 7))])
def test_parse_pattern(text, expected):
    assert parse_pattern(text) == expected


@pytest.mark.parametrize("text", ["7", "7x", "x7", "7x7x7", "2x7", "ax7", "-7x7"])
def test_parse_pattern_rejects(text):
    with pytest.raises(ValueError):
        parse_pattern(text)


def test_chess_board_7x7_is_found():
    corners = find_corners(render_board(CHESS, square_px=40, margin_px=40), CHESS)
    assert corners is not None and corners.shape == (49, 1, 2)


def test_board_distance_7x7_fronto_parallel():
    corners = _project_chess([-0.15, -0.15, 1.0])            # 8 × 8 board, 5 cm squares, 1.0 m away
    est = board_distance(corners, fx=600, fy=605, square_m=CHESS_SQUARE, pattern=CHESS)
    assert est["square_pattern"] is True
    assert est["distance_m"] == pytest.approx(1.0, rel=0.01)


def test_board_distance_7x7_same_after_90_degree_corner_order():
    corners = _project_chess([-0.15, -0.15, 1.0])
    turned = _turn_90(corners, CHESS)
    assert not np.allclose(turned, corners)
    a = board_distance(corners, fx=600, fy=640, square_m=CHESS_SQUARE, pattern=CHESS)
    b = board_distance(turned, fx=600, fy=640, square_m=CHESS_SQUARE, pattern=CHESS)
    assert b["width_px"] == pytest.approx(a["height_px"]) and b["height_px"] == pytest.approx(a["width_px"])
    assert b["distance_m"] == pytest.approx(a["distance_m"], rel=1e-9)
    assert a["distance_m"] == pytest.approx(1.0, rel=0.04)    # mean focal length with fx ≠ fy


def test_calibrate_7x7_recovers_known_intrinsics_with_mixed_corner_order():
    views = []
    for i, (rx, ry) in enumerate([(rx, ry) for rx in (-0.3, 0.0, 0.3) for ry in (-0.3, 0.0, 0.3)]):
        pts, _ = cv2.projectPoints(object_points(CHESS, CHESS_SQUARE), np.array([rx, ry, 0.05]),
                                   np.array([-0.15, -0.15, 0.9 + 0.1 * (rx + ry)]), K, np.zeros(5))
        pts = pts.astype(np.float32)
        views.append(_turn_90(pts, CHESS) if i % 2 else pts)
    result = calibrate(views, SIZE, CHESS, CHESS_SQUARE)
    assert result["fx"] == pytest.approx(600, rel=0.01) and result["fy"] == pytest.approx(605, rel=0.01)
    assert result["rms"] < 0.01


def test_check_uses_calibration_pattern():
    assert resolve_pattern({"pattern_inner_corners": [7, 7]}, None) == (7, 7)
    assert resolve_pattern({"pattern_inner_corners": [7, 7]}, (7, 7)) == (7, 7)
    assert resolve_pattern({}, None) == PATTERN
    with pytest.raises(SystemExit, match="differs"):
        resolve_pattern({"pattern_inner_corners": [9, 6]}, (7, 7))


def test_calibration_record_keeps_pattern():
    record = calibration_record({"fx": 1.0}, 0.05, 640, 480, 0, "cam", "frames/x", CHESS)
    assert record["pattern_inner_corners"] == [7, 7] and record["square_size_m"] == 0.05


def test_check_result_tolerance():
    assert check_result(1.10, 1.0)["passed"] is True
    assert check_result(0.84, 1.0)["passed"] is False
    assert check_result(1.0, 1.0)["relative_error"] == 0.0


class _FakeCapture:
    def __init__(self, shape, opened=True):
        self.shape, self.opened, self.released = shape, opened, False

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        return True

    def read(self):
        return True, np.zeros(self.shape, np.uint8)

    def release(self):
        self.released = True


def test_open_camera_accepts_requested_size():
    cap = open_camera(0, 640, 480, backend=0, video_capture=lambda i: _FakeCapture((480, 640, 3)))
    assert cap.isOpened()


def test_open_camera_refuses_other_size():
    fake = _FakeCapture((720, 1280, 3))
    with pytest.raises(RuntimeError, match="1280x720"):
        open_camera(0, 640, 480, backend=0, video_capture=lambda i: fake)
    assert fake.released


def test_open_camera_reports_unavailable_camera():
    with pytest.raises(RuntimeError, match="Could not open"):
        open_camera(0, 640, 480, backend=0, video_capture=lambda i: _FakeCapture((480, 640, 3), opened=False))
