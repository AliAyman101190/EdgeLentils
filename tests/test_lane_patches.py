import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "road_scene"))

import label_lanes  # noqa: E402
from lane_patches import (  # noqa: E402
    CELL,
    PATCH,
    SPLIT_FILE,
    cut_patches,
    keep_cells,
    label_cells,
    label_zones,
    load_corrections,
    load_split,
    load_traced,
    load_unmarked,
    marked_cells,
    photos_to_click,
    unmarked_zones,
)


def _straight_lane(h=160, w=400):
    # The car's lane is x 100 to 299, and the road also has another lane on its left
    lane, road = np.zeros((h, w), bool), np.zeros((h, w), bool)
    lane[:, 100:300] = True
    road[:, 20:300] = True
    return lane, road


def _label_at(x, **street):
    lane, road = _straight_lane()
    mask = np.zeros(lane.shape, np.uint8)
    mask[64:80, x:x + 4] = 1
    cells = marked_cells(mask)
    return set(label_cells(mask, cells, *label_zones(lane, road, street)))


def test_splits_cover_all_photos_once():
    splits = [set(load_split(name)) for name in ("train", "val", "test", "unused")]
    assert sum(len(s) for s in splits) == 95
    assert set.union(*splits) == set(range(95))


def test_test_split_is_the_one_from_step_1():
    assert set(load_split("test")) == {*range(0, 6), *range(24, 41), *range(63, 79), *range(84, 93)}


def test_photos_to_click_are_30_different_test_photos():
    chosen = photos_to_click()
    assert len(set(chosen)) == 30
    assert set(chosen) <= set(load_split("test"))
    assert chosen == photos_to_click()


def test_marked_cells_skips_nearly_empty_cells():
    mask = np.zeros((375, 1242), np.uint8)
    mask[370:375, 1240:1242] = 1    # 10 pixels in the last, incomplete cell
    mask[0, 0] = 1
    assert marked_cells(mask) == [(370 // CELL, 1240 // CELL)]


def test_patch_is_centered_on_its_cell():
    photo = np.random.default_rng(0).integers(0, 255, (375, 1242, 3), np.uint8)
    border = (PATCH - CELL) // 2
    patches = cut_patches(photo, [(5, 7), (0, 0), (375 // CELL, 1242 // CELL)])
    assert patches.shape == (3, PATCH, PATCH, 3)
    top, left = 5 * CELL - border, 7 * CELL - border
    assert np.array_equal(patches[0], photo[top:top + PATCH, left:left + PATCH])


def test_no_cells_gives_no_patches():
    assert cut_patches(np.zeros((64, 64, 3), np.uint8), []).shape == (0, PATCH, PATCH, 3)


def test_keep_cells_removes_the_other_pixels():
    mask = np.ones((64, 64), np.uint8)
    kept = keep_cells(mask, [(1, 2)])
    assert kept.sum() == CELL * CELL
    assert kept[CELL, 2 * CELL] == 1
    assert mask.sum() == 64 * 64


def test_automatic_labels():
    assert _label_at(100) == {"lane"}
    assert _label_at(100, left_edge="unknown") == {"ignore"}
    assert _label_at(200) == {"background"}    # middle of the lane
    assert _label_at(360) == {"background"}    # off the road
    assert _label_at(360, off_road="unknown") == {"ignore"}    # may be paint of a bike path
    assert _label_at(50) == {"ignore"}         # the other lane
    assert _label_at(296, right_edge="unknown") == {"ignore"}        # may be a curb
    assert _label_at(296, right_edge="paint") == {"lane"}


def test_rows_without_a_lane_are_not_background():
    lane, road = _straight_lane()
    lane[:80] = road[:80] = False
    _, empty = label_zones(lane, road, {"right_edge": "paint"})
    assert not empty[:80].any()
    assert empty[80:].any()


def test_unmarked_road_is_background_but_its_border_is_not():
    road = np.zeros((160, 400), bool)
    road[40:, 100:300] = True
    paint, empty = unmarked_zones(road)
    assert not paint.any()
    assert empty[159, 200] and empty[100, 200]
    assert not empty[100, 103] and not empty[100, 50]


def test_unmarked_photos_are_the_1241_wide_ones():
    assert load_unmarked() == list(range(73, 98))


def test_splits_do_not_share_a_drive_or_a_place():
    rows = csv.DictReader((SPLIT_FILE.parent / "photo_positions.csv").open())
    places = {row["image_id"]: (row["drive"], float(row["latitude"]), float(row["longitude"]))
              for row in rows}
    groups = {}
    for split in ("train", "val", "test"):
        names = [f"um_{number:06d}" for number in load_split(split)] + list(load_traced(split))
        if split == "train":
            names += [f"uu_{number:06d}" for number in load_unmarked()]
        groups[split] = [places[name] for name in names]
    drives = {split: {drive for drive, _, _ in group} for split, group in groups.items()}
    assert not drives["train"] & drives["val"]
    assert not (drives["train"] | drives["val"]) & drives["test"]
    for _, lat, lon in groups["train"] + groups["val"]:
        for _, test_lat, test_lon in groups["test"]:
            east = (lon - test_lon) * np.cos(np.radians(lat))
            assert 111320 * np.hypot(lat - test_lat, east) > 300    # meters


def test_corrections_are_only_for_training_and_validation():
    corrections = load_corrections()
    um = {int(name[3:]) for name, _, _ in corrections if name.startswith("um")}
    assert um <= set(load_split("train")) | set(load_split("val"))
    assert set(corrections.values()) <= {"background", "ignore"}


def test_one_photo_can_be_answered_again(monkeypatch):
    old = {"um_000000": [(1, "paint")] * 10, "um_000001": [(2, "paint")] * 10}
    saved, session = {}, {}
    clicks = iter(range(10))

    def fake_wait(_):
        session["mouse"](cv2.EVENT_LBUTTONDOWN, 100 + next(clicks), 0, 0, None)
        return -1

    monkeypatch.setattr(label_lanes, "photos_to_click", lambda: [0, 1])
    monkeypatch.setattr(label_lanes, "load_photo", lambda number: np.zeros((200, 700, 3), np.uint8))
    monkeypatch.setattr(label_lanes, "read_answers", lambda: dict(old))
    monkeypatch.setattr(label_lanes, "save_answers", lambda answers, heights: saved.update(answers))
    for name in ("namedWindow", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *args: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda _, function: session.update(mouse=function))
    monkeypatch.setattr(cv2, "waitKey", fake_wait)
    label_lanes.main("um_000000")
    assert [x for x, _ in saved["um_000000"]] == list(range(100, 110))
    assert saved["um_000001"] == old["um_000001"]


def test_a_click_session_is_saved_and_can_be_undone(tmp_path, monkeypatch):
    # Press the keys and buttons for the user, on two small photos
    line_file = tmp_path / "lines.csv"
    session = {}
    script = [("click", cv2.EVENT_LBUTTONDOWN, 50)] * 5 + [("click", cv2.EVENT_RBUTTONDOWN, 300)] * 4
    script += [("key", " ")]                                      # the first photo is finished
    script += [("key", "u"), ("click", cv2.EVENT_RBUTTONDOWN, 310)]    # change its last answer
    script += [("click", cv2.EVENT_LBUTTONDOWN, 60), ("key", "q")]     # stop inside the second photo
    steps = iter(script)

    def fake_wait(_):
        kind, *value = next(steps)
        if kind == "key":
            return ord(value[0])
        session["mouse"](value[0], value[1], 0, 0, None)
        return -1

    monkeypatch.setattr(label_lanes, "photos_to_click", lambda: [0, 1])
    monkeypatch.setattr(label_lanes, "load_photo", lambda number: np.zeros((200, 700, 3), np.uint8))
    monkeypatch.setattr(label_lanes, "read_answers", lambda: {})
    save = label_lanes.save_answers
    monkeypatch.setattr(label_lanes, "save_answers",
                        lambda answers, heights: save(answers, heights, line_file))
    for name in ("namedWindow", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *args: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda _, function: session.update(mouse=function))
    monkeypatch.setattr(cv2, "waitKey", fake_wait)
    label_lanes.main()

    monkeypatch.undo()
    answers = label_lanes.read_answers(line_file)
    assert list(answers) == ["um_000000"]
    assert answers["um_000000"] == [(50, "paint")] * 5 + [(300, "curb")] * 4 + [(310, "curb")]
