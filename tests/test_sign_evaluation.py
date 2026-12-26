import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "road_scene"))
from sign_evaluation import load_pairs, reference_crop, score, summary  # noqa: E402

MATCH = dict(status="matched", reason="", matches=28, inliers=20, different_points=17, H=np.eye(3))


def test_project_labeled_corners_from_crop_coordinates():
    points = np.float32([[10, 22], [18, 20], [19, 26], [11, 27]])
    crop, local, box = reference_crop(np.zeros((30, 40, 3)), points)
    assert box == (10, 20, 10, 8)
    assert crop.shape == (8, 10, 3)
    transform = np.array([[2., 0., 30.], [0., 2., 40.], [0., 0., 1.]])
    truth = np.float32([[30, 44], [46, 40], [48, 52], [32, 54]])
    row = score(dict(MATCH, H=transform), local, truth)
    assert row["success"] and row["error_px"] == 0


def test_rejections_and_inaccurate_detections_count_as_failures():
    points = np.float32([[0, 0], [60, 0], [60, 80], [0, 80]])
    good = score(MATCH, points, points)
    boundary = score(MATCH, points + [3, 4], points)
    assert boundary["relative_error"] == pytest.approx(.05)
    assert not boundary["success"]
    miss = score(dict(MATCH, status="no_match", H=None, inliers=0), points, points)
    assert miss["error_px"] is None
    metrics = summary([good, boundary, miss])
    assert metrics["detections"] == 2
    assert metrics["success_rate"] == pytest.approx(1 / 3)
    assert metrics["mean_error_px"] == 2.5
    assert summary([miss])["mean_error_px"] is None
    assert summary([])["success_rate"] is None


def test_only_designated_rectangular_signs_are_scored():
    pairs = load_pairs()
    assert len(pairs) == 7
    assert len({ref["target_id"] for ref, _ in pairs}) == 6
    for ref, scene in pairs:
        assert ref["kind"] == scene["kind"] == "sign"
        assert ref["target_id"] == scene["target_id"]
        assert scene["role"] == "scene"
        assert ref["image_path"] != scene["image_path"]
