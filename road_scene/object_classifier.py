# Name the object inside each supplied box: background, car, motorcycle, bus or pedestrian
# The models were trained in object_cnn.ipynb
#
# Run it on a CSV of boxes, from the project folder:
#     python road_scene/object_classifier.py
#
# Or use it in your own code:
#     model = load_model("resnet18")
#     name, confidence, status = classify_box(model, cv2.imread("road_01.jpg"), [360, 310, 140, 110])
import argparse
import csv
import json
from pathlib import Path

import cv2
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import Normalize, Resize

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "models_pedestrian"
CLASSES = json.loads((MODEL_DIR / "settings.json").read_text())["classes"]

# Box colors, in OpenCV's blue, green, red order
COLORS = {"background": (255, 255, 255), "car": (0, 255, 0), "motorcycle": (0, 255, 255),
          "bus": (255, 255, 0), "pedestrian": (0, 165, 255)}


# One block: find patterns, steady the values, keep the positive ones, then halve the size
def conv_block(channels_in, channels_out):
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(channels_out), nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


# Our own CNN, the same as in the notebook
def build_cnn():
    return nn.Sequential(
        conv_block(3, 16), conv_block(16, 32), conv_block(32, 64),
        nn.Flatten(), nn.Linear(64 * 8 * 8, 100), nn.ReLU(),
        nn.Linear(100, len(CLASSES)),
    )


# Load a trained model: "resnet18" (pretrained), or our own "cnn" or "cnn_aug"
def load_model(name="resnet18"):
    if name == "resnet18":
        # ResNet-18 with its ImageNet weights, and the last layer that we trained
        resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        resnet.fc = nn.Linear(512, len(CLASSES))
        resnet.fc.load_state_dict(torch.load(MODEL_DIR / "resnet18_last_layer.pt",
                                              map_location="cpu", weights_only=True))
        model = nn.Sequential(
            Resize((128, 128)),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            resnet,
        )
    else:
        model = build_cnn()
        model.load_state_dict(torch.load(MODEL_DIR / f"{name}.pt", map_location="cpu", weights_only=True))
    return model.eval()


# Cut out a box, add black bars to make it square, and resize it to 64x64
def make_crop(image, x, y, w, h, size=64):
    crop = image[max(0, y):y + h, max(0, x):x + w]
    h, w = crop.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    square = cv2.copyMakeBorder(crop, top, side - h - top, left, side - w - left,
                                cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)


# Return the class, how sure the model is (0 to 1), and "processed" or "failed"
# image comes from cv2.imread, and box is x, y, width, height in pixels
def classify_box(model, image, box):
    try:
        x, y, w, h = [int(round(float(v))) for v in box]
        height, width = image.shape[:2]
    except (TypeError, ValueError, OverflowError, AttributeError):
        return "", 0.0, "failed"    # the photo is missing, or the box is not four numbers
    if w < 1 or h < 1 or x >= width or y >= height or x + w <= 0 or y + h <= 0:
        return "", 0.0, "failed"    # the box is empty or outside the photo

    # Prepare the crop like the training crops: red, green, blue order and values from 0 to 1
    crop = cv2.cvtColor(make_crop(image, x, y, w, h), cv2.COLOR_BGR2RGB)
    crop = torch.from_numpy(crop).permute(2, 0, 1).float() / 255
    with torch.no_grad():
        # softmax turns the scores into numbers that add up to 1
        scores = model(crop.unsqueeze(0)).softmax(1)[0]
    best = int(scores.argmax())
    return CLASSES[best], float(scores[best]), "processed"


# Draw a box on the photo, with its class above it
def draw_box(image, box, name, confidence):
    x, y, w, h = [int(round(float(v))) for v in box]
    cv2.rectangle(image, (x, y), (x + w, y + h), COLORS[name], 2)
    cv2.putText(image, f"{name} {confidence:.0%}", (max(0, x), max(12, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[name], 1, cv2.LINE_AA)


# Open a photo by its name, whether it is a PNG or a JPG. Returns None if there is no such photo
def open_photo(photo_dir, name):
    for ending in (".png", ".jpg", ".jpeg"):
        file = Path(photo_dir) / f"{name}{ending}"
        if file.exists():
            return cv2.imread(str(file))


# Classify every box in a CSV file, then save the predictions and the photos with the boxes drawn
def classify_csv(model, box_file, photo_dir, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(box_file, newline="") as file:
        rows = list(csv.DictReader(file))

    for photo_name in sorted({row["image_id"] for row in rows}):
        photo = open_photo(photo_dir, photo_name)
        # Draw on a copy, so the drawings never end up inside the crops
        drawing = None if photo is None else photo.copy()
        for row in rows:
            if row["image_id"] == photo_name:
                box = [row["x"], row["y"], row["width"], row["height"]]
                name, confidence, status = classify_box(model, photo, box)
                row["predicted_class"], row["status"] = name, status
                if status == "processed":
                    draw_box(drawing, box, name, confidence)
        if drawing is not None:
            cv2.imwrite(str(output_dir / f"{photo_name}_objects.png"), drawing)

    # Every input box stays in the file, even if it failed
    columns = ["image_id", "x", "y", "width", "height", "predicted_class", "status"]
    with open(output_dir / "object_predictions.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify the object inside each box of a CSV file")
    parser.add_argument("--model", default="resnet18", choices=["resnet18", "cnn_aug", "cnn"])
    parser.add_argument("--boxes", default=HERE / "road_boxes_pedestrian.csv")
    parser.add_argument("--photos", default=HERE.parent / "data/raw/kitti_road/data_road/training/image_2")
    parser.add_argument("--output", default=HERE / "outputs")
    args = parser.parse_args()

    results = classify_csv(load_model(args.model), args.boxes, args.photos, args.output)
    failed = sum(row["status"] == "failed" for row in results)
    print(f"{args.model}: {len(results)} boxes, {failed} failed. Results are in {args.output}")
