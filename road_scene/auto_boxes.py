# Find people, cars, motorcycles and buses in a photo, and save their boxes to a CSV file
# The detector is pretrained and is not our work. Our own model names the boxes afterwards
#
# Run both steps from the project folder:
#     python road_scene/auto_boxes.py
#     python road_scene/object_classifier.py --boxes road_scene/outputs/auto_boxes.csv
import argparse
import csv
from pathlib import Path

import cv2
import torch
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)

HERE = Path(__file__).resolve().parent
WANTED = {1, 3, 4, 6}    # the detector's numbers for person, car, motorcycle and bus
MIN_SCORE = 0.6          # keep a box only if the detector is at least this sure


# Load the detector, already trained on COCO photos (74 MB, downloaded once)
def load_detector():
    return fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT).eval()


# Return the boxes in a photo from cv2.imread, each one as x, y, width, height
def find_boxes(detector, image):
    # The detector needs red, green, blue order and values from 0 to 1
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    with torch.no_grad():
        found = detector([torch.from_numpy(rgb).permute(2, 0, 1).float() / 255])[0]
    boxes = []
    corners_list, labels, scores = [found[key].tolist() for key in ("boxes", "labels", "scores")]
    for corners, label, score in zip(corners_list, labels, scores):
        if label in WANTED and score >= MIN_SCORE:
            # The detector gives two corners, so change them to x, y, width, height
            x1, y1, x2, y2 = [round(value) for value in corners]
            boxes.append([x1, y1, x2 - x1, y2 - y1])
    return boxes


if __name__ == "__main__":
    kitti = HERE.parent / "data/raw/kitti_road/data_road/training/image_2"
    parser = argparse.ArgumentParser(description="Find the objects in photos and save their boxes")
    parser.add_argument("--photos", nargs="+", default=[kitti / "uu_000049.png", kitti / "uu_000038.png"])
    parser.add_argument("--output", default=HERE / "outputs/auto_boxes.csv")
    args = parser.parse_args()

    detector = load_detector()
    rows = [["image_id", "x", "y", "width", "height"]]
    for file in map(Path, args.photos):
        image = cv2.imread(str(file))
        if image is None:
            print(f"{file.name}: could not be opened")
            continue
        boxes = find_boxes(detector, image)
        rows += [[file.stem, *box] for box in boxes]
        print(f"{file.name}: {len(boxes)} boxes")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as file:
        csv.writer(file).writerows(rows)
    print("Saved to", args.output)
