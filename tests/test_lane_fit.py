import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "road_scene"))

from lane_fit import (  # noqa: E402
    MAX_DIST,
    MIN_PIXELS,
    draw_lanes,
    fit_lanes,
    fit_line_ransac,
    fit_mask,
    line_x,
    map_back,
    road_points,
    warp_road,
)
from lane_preprocess import find_lane_pixels  # noqa: E402


def _blank_mask(h=300, w=200):
    return np.zeros((h, w), dtype=np.uint8)


def _mask_with_two_lines(h=300, w=200, left_x=50, right_x=150, thickness=4):
    mask = _blank_mask(h, w)
    mask[:, left_x:left_x + thickness] = 1
    mask[:, right_x:right_x + thickness] = 1
    return mask


def _photo_with_lanes(h=300, w=400):
    # Dark road, white lane paint, same layout as a simple KITTI-style frame
    photo = np.full((h, w, 3), 40, dtype=np.uint8)
    cv2.line(photo, (int(0.42 * w), int(0.55 * h)), (int(0.18 * w), h - 1), (255, 255, 255), 8)
    cv2.line(photo, (int(0.58 * w), int(0.55 * h)), (int(0.82 * w), h - 1), (255, 255, 255), 8)
    return photo


def test_warp_roundtrip_puts_a_point_back():
    photo = np.zeros((300, 400, 3), dtype=np.uint8)
    source, dest = road_points(photo)
    H = cv2.getPerspectiveTransform(source, dest)
    H_inv = cv2.getPerspectiveTransform(dest, source)
    point = source[0].reshape(1, 1, 2)
    warped = cv2.perspectiveTransform(point, H)
    back = cv2.perspectiveTransform(warped, H_inv)
    assert back[0, 0] == pytest.approx(point[0, 0], abs=1e-3)


def test_warp_road_keeps_mask_size():
    mask = _mask_with_two_lines()
    warped, H = warp_road(mask)
    assert warped.shape == mask.shape
    assert H.shape == (3, 3)


def test_ransac_recovers_a_straight_line():
    rng = np.random.default_rng(0)
    ys = np.arange(0, 300)
    xs = 0.05 * ys + 40
    line = fit_line_ransac(xs, ys, rng)
    assert line is not None
    assert line_x(line, 299) == pytest.approx(0.05 * 299 + 40, abs=2)


def test_ransac_ignores_outlier_pixels():
    rng = np.random.default_rng(1)
    ys = np.arange(0, 300)
    xs = np.full(300, 80.0)
    # A second clump far to the side should not pull the line
    ys = np.concatenate([ys, np.arange(0, 80)])
    xs = np.concatenate([xs, np.full(80, 160.0)])
    line = fit_line_ransac(xs, ys, rng)
    assert line is not None
    assert line_x(line, 150) == pytest.approx(80, abs=MAX_DIST)


def test_fit_mask_recovers_left_and_right_lines():
    mask = _mask_with_two_lines(left_x=50, right_x=150)
    result = fit_mask(mask)
    assert result["status"] == "fitted"
    assert line_x(result["left"], 299) == pytest.approx(51, abs=4)
    assert line_x(result["right"], 299) == pytest.approx(151, abs=4)


def test_fit_mask_fails_on_empty_mask():
    result = fit_mask(_blank_mask())
    assert result["status"] == "failed"
    assert result["reason"] == "too few lane pixels"


def test_fit_mask_fails_on_too_few_pixels():
    mask = _blank_mask()
    mask[10:12, 40] = 1
    mask[10:12, 160] = 1
    assert mask.sum() < MIN_PIXELS
    result = fit_mask(mask)
    assert result["status"] == "failed"
    assert "too few" in result["reason"]


def test_fit_mask_fails_when_one_side_is_missing():
    mask = _blank_mask()
    mask[:, 50:54] = 1
    result = fit_mask(mask)
    assert result["status"] == "failed"
    assert result["reason"] == "too few pixels on the right"


def test_fit_lanes_on_a_drawn_road_photo():
    photo = _photo_with_lanes()
    assert find_lane_pixels(photo).sum() > 0
    result = fit_lanes(photo)
    overlay = draw_lanes(photo, result)
    assert overlay.shape == photo.shape
    assert result["status"] == "fitted"
    assert result["left_photo"] is not None
    assert result["right_photo"] is not None
    assert result["scale"] == "arbitrary"


def test_fit_lanes_fails_when_photo_cannot_be_opened():
    result = fit_lanes(None)
    assert result["status"] == "failed"
    assert result["reason"] == "picture could not be opened"


def test_map_back_returns_photo_points():
    photo = np.zeros((300, 400, 3), dtype=np.uint8)
    source, dest = road_points(photo)
    H_inv = cv2.getPerspectiveTransform(dest, source)
    back = map_back(dest, H_inv)
    assert back[0] == pytest.approx(source[0], abs=1e-3)
