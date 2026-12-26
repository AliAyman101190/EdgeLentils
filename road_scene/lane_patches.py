# Step 4, part 1: cut the road into small patches, and label them without clicking
#
# The photo is divided into 16x16 cells. The CNN sees the 48x48 patch around a cell,
# and only cells where step 1 marked some pixels are used.
#
# The labels come from KITTI Road, which marks the area of the car's own lane, not the paint:
#     lane        the marked pixels are on a side of the lane that is known to be painted
#     background  the marked pixels are in the middle of the lane, or off the road,
#                 or on the road in a photo of a street without lane paint
#     ignore      we cannot tell, so the patch is not used
#
# This file does not need PyTorch.
import json
import random
from pathlib import Path

import cv2
import numpy as np
from lane_preprocess import find_lane_pixels

HERE = Path(__file__).resolve().parent
KITTI = HERE.parent / "data/raw/kitti_road/data_road/training"
SPLIT_FILE = HERE / "lane_labels" / "split.json"
TRACED_FILE = HERE / "lane_labels" / "traced_cells.json"

CELL = 16                 # size of one grid cell, in photo pixels
PATCH = 48                # size of the patch the CNN sees around a cell
MIN_MARKED = 8            # a cell needs this many marked pixels to be used
SIDE = 0.10               # "on the side" means within this fraction of the lane width
MIDDLE = 0.15             # the middle of the lane starts this far from each side
MIN_LANE_WIDTH = 40       # rows where the lane is narrower than this are too far away to label
LANE_SHARE = 0.5          # a lane cell has at least this share of its marked pixels on a painted side
BACKGROUND_SHARE = 0.9    # a background cell has at least this share on places without lane paint


# ---------- Photos and splits ----------

# Every photo number in a split, with the notes about its street
def load_split(name, path=SPLIT_FILE):
    streets = json.loads(Path(path).read_text())["streets"]
    return {number: street
            for street in streets if street["split"] == name
            for number in range(street["first"], street["last"] + 1)}


# The test photos to click by hand, chosen at random with a fixed seed
def photos_to_click(path=SPLIT_FILE):
    settings = json.loads(Path(path).read_text())
    numbers = sorted(load_split("test", path))
    return random.Random(settings["seed"]).sample(numbers, settings["photos_to_click"])


# The photos of streets without lane paint, which are only used for training
def load_unmarked(path=SPLIT_FILE):
    unmarked = json.loads(Path(path).read_text())["unmarked"]
    return list(range(unmarked["first"], unmarked["last"] + 1))


# Cells whose automatic label was wrong: {(photo name, row, column): the right label}
def load_corrections(path=SPLIT_FILE):
    corrections = json.loads(Path(path).read_text())["corrections"]
    return {(name, r, c): label
            for name, labels in corrections.items()
            for label, cells in labels.items() for r, c in cells}


# The umm photos of a split, whose lines were traced: {photo name: {"lane": cells, "background": cells}}
def load_traced(split, path=SPLIT_FILE):
    cells = json.loads(TRACED_FILE.read_text())
    runs = [run for run in json.loads(Path(path).read_text())["traced"] if run["split"] == split]
    names = [f"umm_{number:06d}" for run in runs for number in range(run["first"], run["last"] + 1)]
    return {name: cells[name] for name in names}


# kind: "um" and "umm" are streets with lane paint, "uu" is a street without it
def load_photo(number, kind="um"):
    return cv2.imread(str(KITTI / "image_2" / f"{kind}_{number:06d}.png"))


# KITTI paints its labels in magenta, so both blue and red are on
def load_kitti_label(number, name, kind="um"):
    label = cv2.imread(str(KITTI / "gt_image_2" / f"{kind}_{name}_{number:06d}.png"))
    return (label[:, :, 0] > 0) & (label[:, :, 2] > 0)


# ---------- The patch grid ----------

# The cells (row, column) where step 1 marked enough pixels
def marked_cells(mask):
    height, width = mask.shape
    rows, columns = -(-height // CELL), -(-width // CELL)
    padded = np.zeros((rows * CELL, columns * CELL), np.int32)
    padded[:height, :width] = mask > 0
    counts = padded.reshape(rows, CELL, columns, CELL).sum(axis=(1, 3))
    return [(int(r), int(c)) for r, c in np.argwhere(counts >= MIN_MARKED)]


# The patch around each cell. The photo is mirrored at its borders, so every patch has the same size
def cut_patches(photo, cells):
    border = (PATCH - CELL) // 2
    height, width = photo.shape[:2]
    bottom, right = border + -height % CELL, border + -width % CELL
    padded = cv2.copyMakeBorder(photo, border, bottom, border, right, cv2.BORDER_REFLECT_101)
    patches = [padded[r * CELL:r * CELL + PATCH, c * CELL:c * CELL + PATCH] for r, c in cells]
    return np.stack(patches) if patches else np.zeros((0, PATCH, PATCH, 3), np.uint8)


# Keep only the marked pixels that are inside accepted cells
def keep_cells(mask, cells):
    kept = np.zeros_like(mask)
    for r, c in cells:
        area = np.s_[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]
        kept[area] = mask[area]
    return kept


# ---------- Automatic labels ----------

# Where lane paint should be, and where it should not be, from KITTI's lane and road areas
# street: the notes from split.json about the sides of the lane and the places off the road
def label_zones(lane, road, street):
    height, width = lane.shape
    left_painted = street.get("left_edge") != "unknown"
    right_painted = street.get("right_edge") == "paint"
    paint = np.zeros((height, width), bool)
    unsure = np.zeros((height, width), bool)
    # Leave some space around the road, because its outer line can touch the grass
    space = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 15))
    empty = cv2.dilate((road | lane).astype(np.uint8), space) == 0
    if street.get("off_road") == "unknown":
        empty[:] = False
    x = np.arange(width)
    for y in range(height):
        lane_x = np.flatnonzero(lane[y])
        # Without a lane in this row, "off the road" could be another road far away
        if len(lane_x) == 0 or lane_x[-1] - lane_x[0] < MIN_LANE_WIDTH:
            empty[y] = False
            continue
        x1, x2 = lane_x[0], lane_x[-1]
        size = x2 - x1
        empty[y] |= (x > x1 + MIDDLE * size) & (x < x2 - MIDDLE * size)
        for edge, painted in ((x1, left_painted), (x2, right_painted)):
            # Skip a side that is cut off by the photo
            if 2 < edge < width - 3:
                zone = paint if painted else unsure
                zone[y] |= np.abs(x - edge) <= max(3, SIDE * size)
    return paint, empty & ~paint & ~unsure


# On a street without lane paint, everything on the road is background
# The border of the road is left out, because it can be a curb
def unmarked_zones(road):
    space = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 15))
    # Outside the photo counts as road, so the lowest rows are kept
    inside = cv2.erode(road.astype(np.uint8), space, borderType=cv2.BORDER_CONSTANT, borderValue=1) > 0
    return np.zeros_like(inside), inside


# "lane", "background" or "ignore" for each cell
def label_cells(mask, cells, paint, empty):
    labels = []
    for r, c in cells:
        area = np.s_[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]
        marked = mask[area] > 0
        if paint[area][marked].mean() >= LANE_SHARE:
            labels.append("lane")
        elif empty[area][marked].mean() >= BACKGROUND_SHARE:
            labels.append("background")
        else:
            labels.append("ignore")
    return labels


# All labeled patches of "train" or "val": the patches, 1 for lane or 0 for background, and their photo names
def labeled_patches(split):
    photos = [(number, "um", street) for number, street in load_split(split).items()]
    if split == "train":
        photos += [(number, "uu", None) for number in load_unmarked()]
    corrections = load_corrections()
    patches, targets, names = [], [], []
    # The traced photos already have their cells
    for name, labels in load_traced(split).items():
        photo = load_photo(int(name[4:]), "umm")
        for label in ("lane", "background"):
            patches.extend(cut_patches(photo, labels[label]))
            targets += [int(label == "lane")] * len(labels[label])
            names += [name] * len(labels[label])
    for number, kind, street in photos:
        photo = load_photo(number, kind)
        mask = find_lane_pixels(photo)
        cells = marked_cells(mask)
        road = load_kitti_label(number, "road", kind)
        if kind == "uu":
            zones = unmarked_zones(road)
        else:
            zones = label_zones(load_kitti_label(number, "lane"), road, street)
        name = f"{kind}_{number:06d}"
        for (r, c), patch, label in zip(cells, cut_patches(photo, cells), label_cells(mask, cells, *zones)):
            label = corrections.get((name, r, c), label)
            if label != "ignore":
                patches.append(patch)
                targets.append(int(label == "lane"))
                names.append(name)
    return np.stack(patches), np.array(targets, np.int64), names
