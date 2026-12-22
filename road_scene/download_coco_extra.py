# Download 2,000 extra COCO train2017 photos, used only to add training crops
# Run from the project folder: python road_scene/download_coco_extra.py
# It is safe to run again: photos that are already saved are skipped
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SEED = 42
MIN_SIDE = 32
# COCO category number -> how many photos to pick because they contain that class
PHOTOS_PER_CLASS = {6: 700, 4: 700, 3: 600}  # bus, motorcycle, car

# COCO's own storage, over https (the http links in the label file can be redirected by the internet provider)
BASE_URL = "https://s3.amazonaws.com/images.cocodataset.org/train2017/"

PROJECT = Path(__file__).resolve().parent.parent
COCO = PROJECT / "data" / "raw" / "coco"
OUT = COCO / "images" / "train2017"
ID_LIST = PROJECT / "road_scene" / "splits" / "extra_train_ids.txt"


# Read the labels and choose the photos, the same way every time
def choose_photos():
    labels = COCO / "annotations" / "annotations"
    data = json.loads((labels / "instances_train2017.json").read_text())
    val_ids = {p["id"] for p in json.loads((labels / "instances_val2017.json").read_text())["images"]}

    # For each class, collect the photos that have a usable box
    photos = {c: set() for c in PHOTOS_PER_CLASS}
    for ann in data["annotations"]:
        if ann["category_id"] in photos and not ann["iscrowd"] and min(ann["bbox"][2:]) >= MIN_SIDE:
            photos[ann["category_id"]].add(ann["image_id"])

    # Pick photos class by class, and never pick the same photo twice
    rng = random.Random(SEED)
    chosen = set()
    for category, amount in PHOTOS_PER_CLASS.items():
        chosen.update(rng.sample(sorted(photos[category] - chosen), amount))

    # Our validation and test photos come from val2017, so nothing may be shared
    assert not chosen & val_ids, "A chosen photo is also in val2017"
    return [p for p in data["images"] if p["id"] in chosen]


# Check that the bytes are a full photo with the size given in the labels
def is_good(content, photo):
    if not content.endswith(b"\xff\xd9"):  # a complete JPEG ends with these two bytes
        return False
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    image = cv2.imdecode(np.frombuffer(content, np.uint8), flags)
    return image is not None and image.shape[:2] == (photo["height"], photo["width"])


# Download one photo, trying again if the connection drops
def download(photo):
    path = OUT / photo["file_name"]
    if path.exists() and is_good(path.read_bytes(), photo):
        return True
    problem = "the file was not a complete photo"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(BASE_URL + photo["file_name"], timeout=30) as response:
                content = response.read()
            if is_good(content, photo):
                path.write_bytes(content)
                return True
        except OSError as error:
            problem = str(error)
        time.sleep(2 * (attempt + 1))
    print(f"{photo['file_name']} failed: {problem}", flush=True)
    return False


if __name__ == "__main__":
    photos = choose_photos()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Chosen: {len(photos)} photos", flush=True)

    # Try one photo first, so a connection problem shows up right away
    if not download(photos[0]):
        raise SystemExit("The first photo failed, so nothing else was downloaded")

    # Download 12 photos at a time
    failed = []
    with ThreadPoolExecutor(12) as pool:
        for number, (photo, ok) in enumerate(zip(photos, pool.map(download, photos)), start=1):
            if not ok:
                failed.append(photo["file_name"])
            if number % 250 == 0:
                print(f"{number} checked, {len(failed)} failed", flush=True)

    # Save the list of photos for the report
    ID_LIST.write_text("\n".join(str(i) for i in sorted(p["id"] for p in photos)) + "\n")
    size = sum((OUT / p["file_name"]).stat().st_size for p in photos if (OUT / p["file_name"]).exists())
    print(f"Done: {len(photos) - len(failed)} photos, {size / 1e6:.0f} MB. Failed: {failed}")
