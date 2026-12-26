# Step 4, part 3: compare the lane fit with and without the CNN on the 30 clicked test photos
#
# Run this from the project folder, once, after the model is final:
#     python road_scene/lane_compare.py
# To print the saved results again, without running the model:
#     python road_scene/lane_compare.py --summary
#
# A clicked point counts as found if the fitted line is within 20 pixels of it in the same row.
# If the fit failed, all points of the photo count as not found.
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from label_lanes import questions
from lane_fit import draw_lanes, fit_lanes
from lane_patches import cut_patches, label_cells, label_zones, marked_cells
from lane_preprocess import find_lane_pixels

MAX_ERROR = 20    # pixels
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


# How far the fitted lines are from the visible clicks: one row for each click
def click_errors(result, answers, height):
    rows = []
    for (side, y), (x, boundary) in zip(questions(height), answers):
        if x is None:
            continue
        error = np.inf
        if result["status"] == "fitted":
            points = result[f"{side}_photo"]
            points = points[np.argsort(points[:, 1])]
            error = abs(np.interp(y, points[:, 1], points[:, 0], left=np.inf, right=np.inf) - x)
        rows.append({"side": side, "y": y, "boundary": boundary, "error": float(error)})
    return rows


# The area between the clicks of the left and the right side
def clicked_lane(answers, shape):
    area = np.zeros(shape, np.uint8)
    points = [(side, y, x) for (side, y), (x, _) in zip(questions(shape[0]), answers) if x is not None]
    left = [(x, y) for side, y, x in points if side == "left"]
    right = [(x, y) for side, y, x in points if side == "right"]
    if len(left) < 2 or len(right) < 2:
        return area > 0
    cv2.fillPoly(area, [np.array(left + right[::-1], np.int32)], 1)
    # Keep only the rows where both sides were clicked
    top, bottom = max(left[0][1], right[0][1]), min(left[-1][1], right[-1][1])
    area[:top] = area[bottom + 1:] = 0
    return area > 0


# Label the marked cells of a test photo from its clicks, with the same rules as in training
def label_from_clicks(mask, cells, answers):
    kinds = {side: {boundary for (s, _), (x, boundary) in zip(questions(mask.shape[0]), answers)
                    if s == side and x is not None} for side in ("left", "right")}
    street = {"left_edge": "paint" if kinds["left"] == {"paint"} else "unknown",
              "right_edge": "paint" if kinds["right"] == {"paint"} else "unknown", "off_road": "unknown"}
    lane = clicked_lane(answers, mask.shape)
    return label_cells(mask, cells, *label_zones(lane, lane, street))


# answers: {image_id: [(x, boundary), ...]}. Returns one row per click and method, and one per labeled cell
def compare(model, photos, answers, output_dir=None):
    from lane_filter import THRESHOLD, filter_mask, lane_probabilities
    clicks, patches = [], []
    for name, photo in photos.items():
        mask = find_lane_pixels(photo)
        results = {"without CNN": fit_lanes(photo, mask),
                   "with CNN": fit_lanes(photo, filter_mask(model, photo))}
        for method, result in results.items():
            clicks += [{"image_id": name, "method": method, "status": result["status"], **row}
                       for row in click_errors(result, answers[name], photo.shape[0])]
        cells = marked_cells(mask)
        chances = lane_probabilities(model, cut_patches(photo, cells)) if cells else []
        labels = label_from_clicks(mask, cells, answers[name])
        patches += [{"image_id": name, "label": label, "accepted": int(p >= THRESHOLD),
                     "probability": float(p)} for p, label in zip(chances, labels) if label != "ignore"]
        if output_dir is not None:
            pictures = [draw_lanes(photo, result) for result in results.values()]
            cv2.imwrite(str(output_dir / f"{name}_with_and_without_cnn.png"), np.vstack(pictures))
    return clicks, patches


# What the right side of each photo is: "paint", "curb" or "hidden"
def right_sides(clicks):
    sides = {row["image_id"]: "hidden" for row in clicks}
    sides.update({row["image_id"]: row["boundary"] for row in clicks if row["side"] == "right"})
    return sides


# Mean absolute error in pixels, only over the photos in names
def mean_error(clicks, method, names):
    errors = [row["error"] for row in clicks if row["method"] == method and row["image_id"] in names]
    return float(np.mean(errors)) if errors else float("nan")


def print_summary(clicks, patches):
    sides = right_sides(clicks)
    for method in ("without CNN", "with CNN"):
        rows = [row for row in clicks if row["method"] == method]
        photos = {row["image_id"]: row["status"] for row in rows}
        fitted = sum(status == "fitted" for status in photos.values())
        print(f"{method}: {fitted} of {len(photos)} photos fitted")
        for side, boundary in (("left", "paint"), ("right", "paint"), ("right", "curb"), (None, None)):
            errors = [r["error"] for r in rows
                      if side is None or (r["side"], r["boundary"]) == (side, boundary)]
            if errors:
                found = np.mean(np.array(errors) <= MAX_ERROR)
                name = f"{side} {boundary}" if side else "all"
                print(f"    {name:12} {found:.1%} of {len(errors)} clicks found")
        for kind in ("paint", "curb", "hidden"):
            errors = [r["error"] for r in rows if sides[r["image_id"]] == kind]
            if errors:
                found = int(np.sum(np.array(errors) <= MAX_ERROR))
                count = sum(side == kind for side in sides.values())
                print(f"    right side {kind} ({count} photos): {found} of {len(errors)} clicks found")
    fits = {}
    for row in clicks:
        if row["status"] == "fitted":
            fits.setdefault(row["image_id"], {}).setdefault(row["method"], []).append(row["error"])
    both = [fit for fit in fits.values() if len(fit) == 2]
    shared = {name for name, fit in fits.items() if len(fit) == 2}
    for method in ("without CNN", "with CNN"):
        own = {name for name, fit in fits.items() if method in fit}
        print(f"Mean absolute error, {method}: {mean_error(clicks, method, own):.1f} pixels in its "
              f"{len(own)} fitted photos, {mean_error(clicks, method, shared):.1f} in the "
              f"{len(shared)} fitted by both")
        errors = [np.median(fit[method]) for fit in both]
        if errors:
            print(f"Median error in the {len(both)} photos fitted by both, {method}: "
                  f"{np.median(errors):.1f} pixels")
    lane = np.array([row["label"] == "lane" for row in patches], bool)
    accepted = np.array([row["accepted"] for row in patches], bool)
    if lane.any() and accepted.any():
        print(f"Patches: {lane.sum()} lane, {(~lane).sum()} background, "
              f"precision {lane[accepted].mean():.1%}, recall {accepted[lane].mean():.1%}")
        print(f"    lane:       {(lane & accepted).sum()} accepted, {(lane & ~accepted).sum()} rejected")
        print(f"    background: {(~lane & accepted).sum()} accepted, {(~lane & ~accepted).sum()} rejected")


# Read the saved results of the test
def read_results(folder=OUTPUT_DIR):
    tables = []
    for file_name in ("lane_test_clicks.csv", "lane_test_patches.csv"):
        with open(folder / file_name, newline="") as file:
            tables.append(list(csv.DictReader(file)))
    clicks, patches = tables
    return ([{**row, "error": float(row["error"])} for row in clicks],
            [{**row, "accepted": int(row["accepted"])} for row in patches])


if __name__ == "__main__":
    if sys.argv[1:] == ["--summary"]:
        print_summary(*read_results())
        sys.exit()

    from label_lanes import read_answers
    from lane_filter import load_model
    from lane_patches import load_photo

    given = read_answers()
    OUTPUT_DIR.mkdir(exist_ok=True)
    all_clicks, all_patches = compare(load_model(), {name: load_photo(int(name[3:])) for name in given},
                                      given, OUTPUT_DIR)
    for file_name, table in (("lane_test_clicks.csv", all_clicks), ("lane_test_patches.csv", all_patches)):
        with open(OUTPUT_DIR / file_name, "w", newline="") as file:
            writer = csv.DictWriter(file, list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    print_summary(all_clicks, all_patches)
