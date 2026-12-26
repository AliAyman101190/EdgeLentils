# Name the object inside each supplied box: background, car, motorcycle, bus or pedestrian
#
# In your own code:
#     from object_classifier import load_model, classify_box
#     model = load_model("resnet18")
#     image = cv2.imread("road_01.jpg")
#     predicted_class, confidence, status = classify_box(model, image, [360, 310, 140, 110])
#
# For a whole CSV of boxes, run this from the project folder:
#     python road_scene/object_classifier.py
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
# The models with the pedestrian class. For the older 4-class models, change this to "models"
MODEL_DIR = HERE / "models_pedestrian"
CLASSES = json.loads((MODEL_DIR / "settings.json").read_text())["classes"]

# Box colors in OpenCV's blue, green, red order. Failed boxes are red
COLORS = {"background": (255, 255, 255), "car": (0, 255, 0), "motorcycle": (0, 255, 255),
          "bus": (255, 255, 0), "pedestrian": (0, 165, 255), "": (0, 0, 255)}


# ---------- Models (the same networks as in the notebook) ----------

# One block: find patterns, steady the values, keep the positive ones, then halve the size
def conv_block(channels_in, channels_out):
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(channels_out), nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


# Our own CNN
def build_cnn():
    return nn.Sequential(
        conv_block(3, 16), conv_block(16, 32), conv_block(32, 64),
        nn.Flatten(), nn.Linear(64 * 8 * 8, 100), nn.ReLU(),
        nn.Linear(100, len(CLASSES)),
    )


# Load a trained model: "resnet18" (pretrained), "cnn_aug" or "cnn" (our own)
def load_model(name="resnet18"):
    if name == "resnet18":
        # The ImageNet weights come from torchvision (about 45 MB, downloaded once)
        resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        # Replace the last layer with the one we trained
        resnet.fc = nn.Linear(512, len(CLASSES))
        resnet.fc.load_state_dict(torch.load(MODEL_DIR / "resnet18_last_layer.pt", map_location="cpu"))
        model = nn.Sequential(
            Resize((128, 128)),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            resnet,
        )
    elif name in ("cnn", "cnn_aug"):
        model = build_cnn()
        model.load_state_dict(torch.load(MODEL_DIR / f"{name}.pt", map_location="cpu"))
    else:
        raise ValueError(f"Unknown model: {name}")
    # eval() switches batch normalization from training to prediction
    return model.eval()


# ---------- Classify one box ----------

# Cut out a box, add black bars to make it square, and resize it to 64x64
def make_crop(image, x, y, w, h, size=64):
    crop = image[max(0, y):y + h, max(0, x):x + w]
    h, w = crop.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    square = cv2.copyMakeBorder(crop, top, side - h - top, left, side - w - left,
                                cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)


# image: a photo from cv2.imread, so its colors are in blue, green, red order
# box:   x, y, width, height in pixels, with (0, 0) at the top left of the photo
# Returns the class, how sure the model is (0 to 1), and "processed" or "failed"
def classify_box(model, image, box):
    # A missing photo or a box that is not four numbers cannot be classified
    try:
        x, y, w, h = [int(round(float(v))) for v in box]
    except (TypeError, ValueError, OverflowError):
        return "", 0.0, "failed"
    if image is None:
        return "", 0.0, "failed"

    # Neither can a box that is empty or completely outside the photo
    height, width = image.shape[:2]
    if w < 1 or h < 1 or x >= width or y >= height or x + w <= 0 or y + h <= 0:
        return "", 0.0, "failed"

    # Prepare the crop like the training crops: red, green, blue order and values from 0 to 1
    crop = cv2.cvtColor(make_crop(image, x, y, w, h), cv2.COLOR_BGR2RGB)
    crop = torch.from_numpy(crop).permute(2, 0, 1).float() / 255

    # Softmax turns the scores into numbers that add up to 1
    with torch.no_grad():
        scores = model(crop.unsqueeze(0)).softmax(1)[0]
    best = int(scores.argmax())
    return CLASSES[best], float(scores[best]), "processed"


# Draw one box and its class on the photo
def draw_box(image, box, predicted_class, confidence):
    x, y, w, h = [int(round(float(v))) for v in box]
    color = COLORS[predicted_class]
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
    # Write the text above the box, but never above the top of the photo
    text = f"{predicted_class} {confidence:.0%}"
    cv2.putText(image, text, (max(0, x), max(12, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


# ---------- Classify a CSV of boxes ----------

# Read the boxes, classify each one, and save a new CSV and one annotated photo per image
def classify_csv(model, box_file, photo_dir, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(box_file, newline="") as file:
        rows = list(csv.DictReader(file))

    photos, overlays = {}, {}
    for row in rows:
        name = row["image_id"]
        # Open each photo only once, whatever its file type
        if name not in photos:
            files = [f for f in Path(photo_dir).glob(f"{name}.*")
                     if f.suffix.lower() in (".png", ".jpg", ".jpeg")]
            photos[name] = cv2.imread(str(files[0])) if files else None
            if photos[name] is not None:
                overlays[name] = photos[name].copy()
        box = [row["x"], row["y"], row["width"], row["height"]]
        predicted_class, confidence, status = classify_box(model, photos[name], box)
        # Keep every input box in the output, even if it failed
        row["predicted_class"], row["status"] = predicted_class, status
        if status == "processed":
            draw_box(overlays[name], box, predicted_class, confidence)

    # Save the input columns, plus predicted_class and status
    with open(output_dir / "object_predictions.csv", "w", newline="") as file:
        columns = ["image_id", "x", "y", "width", "height", "predicted_class", "status"]
        writer = csv.DictWriter(file, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    for name, overlay in overlays.items():
        cv2.imwrite(str(output_dir / f"{name}_objects.png"), overlay)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify the object inside each box of a CSV file")
    parser.add_argument("--model", default="resnet18", choices=["resnet18", "cnn_aug", "cnn"])
    parser.add_argument("--boxes", default=HERE / "road_boxes_pedestrian.csv")
    parser.add_argument("--photos", default=HERE.parent / "data/raw/kitti_road/data_road/training/image_2")
    parser.add_argument("--output", default=HERE / "outputs")
    args = parser.parse_args()

    results = classify_csv(load_model(args.model), args.boxes, args.photos, args.output)
    failed = sum(r["status"] == "failed" for r in results)
    print(f"{args.model}: {len(results)} boxes, {failed} failed. Results are in {args.output}")
