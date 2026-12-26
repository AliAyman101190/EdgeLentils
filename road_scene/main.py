# Run all the steps on one road photo: find the lanes, name the objects, and look for a known sign
#
# Run it from the project folder:
#     python road_scene/main.py road_01.jpg --boxes boxes.csv
#     python road_scene/main.py road_01.jpg --auto-boxes
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
from auto_boxes import find_boxes, load_detector
from lane_filter import filter_mask, fit_lanes_with_cnn
from lane_filter import load_model as load_lane_model
from lane_fit import draw_lanes, draw_topview, fit_lanes, json_ready
from object_classifier import classify_box, draw_box, load_model
from sign_matcher import draw_sign, find_sign

HERE = Path(__file__).resolve().parent


# Read the boxes of one photo from a CSV file with image_id, x, y, width and height
def read_boxes(box_file, photo_name):
    with open(box_file, newline="") as file:
        return [[row[k] for k in ("x", "y", "width", "height")]
                for row in csv.DictReader(file) if row["image_id"] == photo_name]


# Fit the lanes in one of three ways:
#     "plain"     all the pixels from step 1
#     "cnn"       only the pixels that the lane CNN keeps
#     "backup"    the lane CNN first, and plain if that fit fails
def find_lanes(photo, lane_model, mode="backup"):
    if mode == "plain":
        return {**fit_lanes(photo), "method": "plain"}
    if mode == "cnn":
        return {**fit_lanes(photo, filter_mask(lane_model, photo)), "method": "cnn"}
    return fit_lanes_with_cnn(lane_model, photo)


# Run every step on the clean photo. Nothing is drawn yet, so no drawing ends up inside a crop
def analyze(photo, boxes, model, reference, lane_model, lane_mode="backup"):
    start = time.perf_counter()
    lanes = find_lanes(photo, lane_model, lane_mode)
    lanes_done = time.perf_counter()
    objects = [(box, *classify_box(model, photo, box)) for box in boxes]
    objects_done = time.perf_counter()
    sign = find_sign(photo, reference)
    sign_done = time.perf_counter()
    seconds = {"lanes": round(lanes_done - start, 3), "objects": round(objects_done - lanes_done, 3),
               "sign": round(sign_done - objects_done, 3)}
    return {"lanes": lanes, "objects": objects, "sign": sign, "seconds": seconds}


# Draw the lanes, the named boxes and the sign on a copy of the photo
def draw_results(photo, results, sign_name):
    picture = draw_lanes(photo, results["lanes"])
    for box, name, confidence, status in results["objects"]:
        if status == "processed":
            draw_box(picture, box, name, confidence)
    if results["sign"]["status"] == "matched":
        draw_sign(picture, results["sign"]["corners"], sign_name)
    return picture


# Save the two pictures, the predictions and the geometry
def save_results(photo, results, photo_name, sign_name, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / f"{photo_name}_overlay.png"), draw_results(photo, results, sign_name))
    cv2.imwrite(str(output_dir / f"{photo_name}_topview.png"), draw_topview(photo, results["lanes"]))

    # Every input box stays in the file, even if it failed
    with open(output_dir / f"{photo_name}_predictions.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_id", "x", "y", "width", "height", "predicted_class", "status"])
        writer.writerows([photo_name, *box, name, status] for box, name, _, status in results["objects"])

    sign = {key: value.tolist() if key in ("H", "corners") and value is not None else value
            for key, value in results["sign"].items()}
    sign["H_direction"] = "reference pixels to photo pixels, (0, 0) at the top left"
    geometry = {"photo": photo_name, "width": photo.shape[1], "height": photo.shape[0],
                "lanes": json_ready(results["lanes"]), "sign": {"reference": sign_name, **sign},
                "seconds": results["seconds"]}
    (output_dir / f"{photo_name}_geometry.json").write_text(json.dumps(geometry, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find the lanes, objects and a known sign in a road photo")
    parser.add_argument("photo")
    parser.add_argument("--boxes", default=HERE / "road_boxes_pedestrian.csv", help="CSV file of boxes")
    parser.add_argument("--auto-boxes", action="store_true", help="let a detector find the boxes instead")
    parser.add_argument("--reference", default=HERE / "references/yellow_sign.png", help="the sign to find")
    parser.add_argument("--model", default="resnet18", choices=["resnet18", "cnn_aug", "cnn"])
    parser.add_argument("--lanes", default="backup", choices=["plain", "cnn", "backup"],
                        help="fit all lane pixels, only those the CNN keeps, or the CNN with plain as backup")
    parser.add_argument("--output", default=HERE / "outputs", type=Path)
    args = parser.parse_args()

    photo = cv2.imread(args.photo)
    if photo is None:
        raise SystemExit(f"{args.photo} could not be opened")
    photo_name, sign_name = Path(args.photo).stem, Path(args.reference).stem

    boxes = find_boxes(load_detector(), photo) if args.auto_boxes else read_boxes(args.boxes, photo_name)
    results = analyze(photo, boxes, load_model(args.model), cv2.imread(str(args.reference)),
                      load_lane_model(), args.lanes)
    save_results(photo, results, photo_name, sign_name, args.output)

    lanes, sign = results["lanes"], results["sign"]
    print(f"Lanes:   {lanes['status']} ({lanes['method']}) {lanes['reason']}")
    print(f"Objects: {len(boxes)} boxes", [name or status for _, name, _, status in results["objects"]])
    print(f"Sign:    {sign['status']} {sign['reason']}")
    print(f"Seconds: {results['seconds']}")
    print(f"Results are in {args.output}")
