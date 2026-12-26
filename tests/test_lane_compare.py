import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "road_scene"))

from label_lanes import questions  # noqa: E402
from lane_compare import (  # noqa: E402
    click_errors,
    clicked_lane,
    label_from_clicks,
    mean_error,
    print_summary,
    right_sides,
)
from lane_patches import marked_cells  # noqa: E402

# A straight lane from x 100 to x 300
ANSWERS = [(100, "paint")] * 5 + [(300, "curb")] * 5


def test_click_errors_are_measured_in_the_same_row():
    line = np.array([[110, 0], [110, 199]], np.float32)
    result = {"status": "fitted", "left_photo": line, "right_photo": line + [195, 0]}
    rows = click_errors(result, ANSWERS, 200)
    assert [row["error"] for row in rows] == [10] * 5 + [5] * 5
    assert {row["boundary"] for row in rows if row["side"] == "right"} == {"curb"}


def test_failed_fit_misses_every_visible_click():
    answers = [(None, "not visible")] + ANSWERS[1:]
    rows = click_errors({"status": "failed"}, answers, 200)
    assert len(rows) == 9
    assert all(np.isinf(row["error"]) for row in rows)


def test_cells_are_labeled_from_the_clicks():
    height = 200
    ys = [y for _, y in questions(height)]
    lane = clicked_lane(ANSWERS, (height, 400))
    assert lane[ys[0]:ys[4], 150].all() and not lane[:ys[0]].any() and not lane[:, 320].any()
    mask = np.zeros((height, 400), np.uint8)
    for x in (100, 200, 296, 360):
        mask[144:160, x:x + 4] = 1
    labels = label_from_clicks(mask, marked_cells(mask), ANSWERS)
    # The line, the middle of the lane, the curb, off the road
    assert labels == ["lane", "background", "ignore", "ignore"]


def test_summary_counts_failed_fits_apart_from_the_error(capsys):
    def row(name, method, status, side, boundary, error):
        return {"image_id": name, "method": method, "status": status, "side": side,
                "boundary": boundary, "error": error}
    clicks = [row("a", "without CNN", "fitted", "left", "paint", 4.0),
              row("a", "without CNN", "fitted", "right", "curb", 30.0),
              row("a", "with CNN", "fitted", "left", "paint", 2.0),
              row("a", "with CNN", "fitted", "right", "curb", 50.0),
              row("b", "without CNN", "fitted", "left", "paint", 6.0),
              row("b", "with CNN", "failed", "left", "paint", np.inf)]
    assert right_sides(clicks) == {"a": "curb", "b": "hidden"}
    assert mean_error(clicks, "without CNN", {"a"}) == 17
    print_summary(clicks, [{"label": "lane", "accepted": 1}, {"label": "background", "accepted": 0}])
    text = capsys.readouterr().out
    assert "without CNN: 13.3 pixels in its 2 fitted photos, 17.0 in the 1 fitted by both" in text
    assert "with CNN: 26.0 pixels in its 1 fitted photos, 26.0 in the 1 fitted by both" in text


@pytest.mark.parametrize("status, method", [("fitted", "cnn"), ("failed", "plain")])
def test_plain_fit_is_the_backup(monkeypatch, status, method):
    pytest.importorskip("torch")
    import lane_filter
    monkeypatch.setattr(lane_filter, "filter_mask", lambda model, photo: "filtered")
    monkeypatch.setattr(lane_filter, "fit_lanes",
                        lambda photo, mask=None: {"status": status if mask else "fitted", "mask": mask})
    result = lane_filter.fit_lanes_with_cnn(None, np.zeros((4, 4, 3), np.uint8))
    assert result == {"status": "fitted", "mask": "filtered" if method == "cnn" else None, "method": method}


@pytest.mark.parametrize("mode, mask", [("plain", None), ("cnn", "filtered")])
def test_main_program_lane_modes(monkeypatch, mode, mask):
    pytest.importorskip("torchvision")
    import main
    monkeypatch.setattr(main, "filter_mask", lambda model, photo: "filtered")
    monkeypatch.setattr(main, "fit_lanes", lambda photo, mask=None: {"status": "failed", "mask": mask})
    assert main.find_lanes("photo", None, mode) == {"status": "failed", "mask": mask, "method": mode}


def test_missing_photo_gives_a_failed_fit():
    pytest.importorskip("torch")
    import lane_filter
    assert lane_filter.fit_lanes_with_cnn(None, None)["status"] == "failed"


def test_filter_keeps_only_accepted_cells(monkeypatch):
    pytest.importorskip("torch")
    import lane_filter
    mask = np.ones((64, 64), np.uint8)
    monkeypatch.setattr(lane_filter, "find_lane_pixels", lambda photo: mask)
    monkeypatch.setattr(lane_filter, "lane_probabilities", lambda model, patches: np.eye(1, 16, 5)[0])
    kept = lane_filter.filter_mask(None, np.zeros((64, 64, 3), np.uint8))
    assert kept.sum() == 16 * 16 and kept[16:32, 16:32].all()    # cell 5 is row 1, column 1


def test_saved_model_loads():
    pytest.importorskip("torch")
    import lane_filter
    chances = lane_filter.lane_probabilities(lane_filter.load_model(), np.zeros((2, 48, 48, 3), np.uint8))
    assert chances.shape == (2,) and ((chances >= 0) & (chances <= 1)).all()
