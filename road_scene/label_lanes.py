# Click the left and right side of the car's lane by hand, on 30 test photos
#
# Run this from the project folder:
#     python road_scene/label_lanes.py
# To answer one finished photo again:
#     python road_scene/label_lanes.py um_000065
#
# Each photo has 5 fixed rows. Follow the yellow row: first down the left side, then down the right side.
#     left click     the side of the lane is PAINT. Click the middle of the line
#     right click    the side of the lane is a CURB or road edge without paint
#     SPACE          this side is not visible in this row
#     u              undo the last answer, also back into the photo before
#     q or ESC       stop. Run the program again to continue
#
# Between two dashes, click where the line would pass. Only x is used: the row is fixed.
# Every finished photo is saved to lane_labels/lane_lines.csv. (0, 0) is the top left of the photo.
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from lane_patches import load_photo, photos_to_click

LINE_FILE = Path(__file__).resolve().parent / "lane_labels" / "lane_lines.csv"
COLUMNS = ["image_id", "side", "y", "x", "boundary"]
ROWS = [0.60, 0.69, 0.78, 0.87, 0.96]    # fractions of the photo height
SIDES = ["left", "right"]
PANEL = 210                              # height of the panel above the photo
ZOOM = 6
COLORS = {"paint": (0, 255, 0), "curb": (0, 165, 255), "not visible": (0, 0, 255)}
WINDOW = "Lane positions"


# The questions for one photo: the left side from far to near, then the right side
def questions(height):
    return [(side, int(round(row * (height - 1)))) for side in SIDES for row in ROWS]


# Read the finished photos: {image_id: [(x, boundary), ...]} in the order of the questions
def read_answers(path=LINE_FILE):
    answers = {}
    if Path(path).exists():
        with open(path, newline="") as file:
            for row in csv.DictReader(file):
                x = int(row["x"]) if row["x"] else None
                answers.setdefault(row["image_id"], []).append((x, row["boundary"]))
    return answers


# Save the finished photos. A side that is not visible has an empty x
def save_answers(answers, heights, path=LINE_FILE):
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for name, given in answers.items():
            for (side, y), (x, boundary) in zip(questions(heights[name]), given):
                writer.writerow([name, side, y, "" if x is None else x, boundary])


# The photo with the answers so far, and a panel with the magnifier and the instructions
def draw_screen(photo, given, mouse, title):
    height, width = photo.shape[:2]
    asked = questions(height)
    picture = photo.copy()
    for (_, y), (x, boundary) in zip(asked, given):
        if x is not None:
            cv2.drawMarker(picture, (x, y), COLORS[boundary], cv2.MARKER_CROSS, 11, 1)
    panel = np.full((PANEL, width, 3), 35, np.uint8)
    if len(given) < len(asked):
        side, y = asked[len(given)]
        # A gap around the mouse keeps the yellow row from hiding the line
        for start, stop in ((0, mouse - 25), (mouse + 25, width - 1)):
            if start < stop:
                cv2.line(picture, (start, y), (stop, y), (0, 255, 255), 1)
        # The magnifier shows the photo around the mouse, always on the current row
        half_w, half_h = 40, PANEL // ZOOM // 2
        padded = cv2.copyMakeBorder(photo, half_h, half_h, half_w, half_w, cv2.BORDER_CONSTANT)
        part = padded[y:y + 2 * half_h + 1, mouse:mouse + 2 * half_w + 1]
        zoomed = cv2.resize(part, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
        h, w = zoomed.shape[:2]
        cv2.line(zoomed, (w // 2, 0), (w // 2, h), (0, 255, 255), 1)
        cv2.line(zoomed, (0, h // 2), (w, h // 2), (0, 255, 255), 1)
        panel[:h, :w] = zoomed
        task = f"{side.upper()} side, row {len(given) % len(ROWS) + 1} of {len(ROWS)}"
    else:
        task = "Photo finished"
    lines = [title, task, "left click = paint     right click = curb or edge without paint",
             "SPACE = not visible     u = undo     q = stop",
             "Between dashes: click where the line would pass"]
    for i, text in enumerate(lines):
        color = (0, 255, 255) if i == 1 else (230, 230, 230)
        cv2.putText(panel, text, (520, 35 + 36 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
    return np.vstack([panel, picture])


# redo: the name of one photo to answer again. Its old answers stay until the new ones are finished
def main(redo=None):
    names = [f"um_{number:06d}" for number in photos_to_click()]
    photos = {name: load_photo(int(name[3:])) for name in names}
    if any(photo is None for photo in photos.values()):
        raise SystemExit("The KITTI Road photos are not in data/raw/kitti_road")
    heights = {name: photo.shape[0] for name, photo in photos.items()}
    answers = read_answers()
    if redo is not None and redo not in names:
        raise SystemExit(f"{redo} is not one of the {len(names)} photos")
    todo = names if redo is None else [redo]
    state = {"mouse": 600, "click": None}

    def on_mouse(event, x, y, flags, _):
        state["mouse"] = x
        if event == cv2.EVENT_LBUTTONDOWN:
            state["click"] = (x, "paint")
        elif event == cv2.EVENT_RBUTTONDOWN:
            state["click"] = (x, "curb")

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    index = 0 if redo else next((i for i, name in enumerate(todo) if name not in answers), len(todo))
    given = []
    while index < len(todo):
        name = todo[index]
        photo = photos[name]
        width = photo.shape[1]
        state["mouse"] = min(max(state["mouse"], 0), width - 1)
        title = f"Photo {names.index(name) + 1} of {len(names)}: {name}"
        cv2.imshow(WINDOW, draw_screen(photo, given, state["mouse"], title))
        key = cv2.waitKey(15) & 0xFF
        click, state["click"] = state["click"], None
        if key in (ord("q"), 27):
            break
        if key == ord("u"):
            if not given and index > 0:
                # Open the photo before again, without its last answer
                index -= 1
                given = answers.pop(todo[index])
                save_answers(answers, heights)
            given = given[:-1]
        elif key == ord(" "):
            given.append((None, "not visible"))
        elif click is not None:
            given.append((min(max(click[0], 0), width - 1), click[1]))
        if len(given) == len(questions(heights[name])):
            answers[name] = given
            save_answers(answers, heights)
            index, given = index + 1, []
    cv2.destroyAllWindows()
    print(f"{len(answers)} of {len(names)} photos are finished. They are in {LINE_FILE}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
