# Step 2: warp the road to a bird's-eye picture
#
# The four road points and the rectangle they go to are saved in road_geometry.json.
# The bird's-eye picture has no real-world scale: a pixel is not a known number of meters.
#
# In your own code:
#     from lane_rectify import rectify_road
#     photo = cv2.imread("road_01.jpg")
#     top, H, H_inv = rectify_road(photo)
#
# To try it on one photo, run this from the project folder:
#     python road_scene/lane_rectify.py road_01.jpg
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SETTINGS_FILE = HERE / "road_geometry.json"


# Read the saved corners. They are fractions of the photo size, so they work on any KITTI photo
def load_settings(path=SETTINGS_FILE):
    return json.loads(Path(path).read_text())


# Change the saved fractions into pixel points for this photo
def road_points(photo, settings=None):
    if settings is None:
        settings = load_settings()
    height, width = photo.shape[:2]
    scale = np.array([width - 1, height - 1], dtype=np.float32)
    source = np.float32(settings["source_corners"]) * scale
    dest = np.float32(settings["dest_corners"]) * scale
    return source, dest


# Warp the photo or a mask to the bird's-eye view. H maps photo pixels to bird's-eye pixels
def warp_road(picture, H=None, settings=None):
    height, width = picture.shape[:2]
    if H is None:
        source, dest = road_points(picture, settings)
        H = cv2.getPerspectiveTransform(source, dest)
    flags = cv2.INTER_NEAREST if picture.ndim == 2 else cv2.INTER_LINEAR
    warped = cv2.warpPerspective(picture, H, (width, height), flags=flags)
    return warped, H


# photo: a picture from cv2.imread
# Returns the bird's-eye picture, H, and the inverse homography that maps back to the photo
def rectify_road(photo, settings=None):
    if photo is None:
        raise ValueError("The photo could not be opened")
    source, dest = road_points(photo, settings)
    H = cv2.getPerspectiveTransform(source, dest)
    H_inv = cv2.getPerspectiveTransform(dest, source)
    top, _ = warp_road(photo, H)
    return top, H, H_inv


# Draw the four road corners on a copy of the photo
def draw_corners(photo, settings=None):
    picture = photo.copy()
    source, _ = road_points(photo, settings)
    corners = np.round(source).astype(np.int32)
    cv2.polylines(picture, [corners.reshape(-1, 1, 2)], True, (0, 255, 255), 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(corners, start=1):
        cv2.circle(picture, (int(x), int(y)), 5, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(picture, str(i), (int(x) + 6, int(y) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return picture


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python road_scene/lane_rectify.py road_01.jpg")
    photo_file = Path(sys.argv[1])
    photo = cv2.imread(str(photo_file))
    settings = load_settings()
    top, H, H_inv = rectify_road(photo, settings)
    output_dir = HERE / "outputs"
    output_dir.mkdir(exist_ok=True)
    cv2.imwrite(str(output_dir / f"{photo_file.stem}_road_corners.png"), draw_corners(photo, settings))
    cv2.imwrite(str(output_dir / f"{photo_file.stem}_topview.png"), top)
    record = {
        "photo": photo_file.name,
        "H": H.tolist(),
        "H_inv": H_inv.tolist(),
        "H_direction": "photo pixels to bird's-eye pixels, (0, 0) at the top left",
        "scale": settings["scale"],
        "source_corners": settings["source_corners"],
        "dest_corners": settings["dest_corners"],
    }
    (output_dir / f"{photo_file.stem}_geometry.json").write_text(json.dumps(record, indent=2))
    print("Scale is arbitrary: a bird's-eye pixel is not a known number of meters.")
    print(f"Results are in {output_dir}")
