import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "road_scene"))

from lane_rectify import draw_corners, load_settings, rectify_road, road_points, warp_road  # noqa: E402


def test_settings_file_has_four_corners_and_arbitrary_scale():
    settings = load_settings()
    assert len(settings["source_corners"]) == 4
    assert len(settings["dest_corners"]) == 4
    assert "arbitrary" in settings["scale"]
    settings_file = Path(__file__).resolve().parents[1] / "road_scene" / "road_geometry.json"
    saved = json.loads(settings_file.read_text())
    assert saved["source_corners"] == settings["source_corners"]


def test_road_points_scale_with_photo_size():
    photo = np.zeros((300, 400, 3), dtype=np.uint8)
    source, dest = road_points(photo)
    assert source.shape == (4, 2)
    assert dest.shape == (4, 2)
    assert source[0] == pytest.approx([0.40 * 399, 0.52 * 299], abs=1e-3)
    assert dest[0] == pytest.approx([0.25 * 399, 0.0], abs=1e-3)


def test_rectify_roundtrip_puts_a_corner_back():
    photo = np.zeros((300, 400, 3), dtype=np.uint8)
    top, H, H_inv = rectify_road(photo)
    source, _ = road_points(photo)
    point = source[2].reshape(1, 1, 2)
    warped = cv2.perspectiveTransform(point, H)
    back = cv2.perspectiveTransform(warped, H_inv)
    assert top.shape == photo.shape
    assert back[0, 0] == pytest.approx(point[0, 0], abs=1e-3)


def test_warp_road_keeps_mask_size():
    mask = np.zeros((300, 400), dtype=np.uint8)
    warped, H = warp_road(mask)
    assert warped.shape == mask.shape
    assert H.shape == (3, 3)


def test_rectify_fails_when_photo_cannot_be_opened():
    with pytest.raises(ValueError):
        rectify_road(None)


def test_draw_corners_keeps_photo_size():
    photo = np.zeros((300, 400, 3), dtype=np.uint8)
    drawn = draw_corners(photo)
    assert drawn.shape == photo.shape
