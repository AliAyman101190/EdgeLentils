# Step 1: find the pixels in a road photo that could be lane paint
#
# In your own code:
#     from lane_preprocess import find_lane_pixels
#     photo = cv2.imread("road_01.jpg")
#     mask = find_lane_pixels(photo)     # same size as the photo: 1 = maybe paint, 0 = not
#
# To try it on one photo, run this from the project folder:
#     python road_scene/lane_preprocess.py road_01.jpg
import sys
from pathlib import Path

import cv2
import numpy as np

# The settings chosen in lane_preprocessing.ipynb
MIN_BRIGHTNESS = 60           # darker pixels are not paint
MAX_SATURATION = 30           # white paint has almost no color
MAX_SHADE_SATURATION = 140    # paint in the shade may be this blue
MIN_EDGE = 80                 # how strong an edge must be

# The road region: top left, top right, bottom right, bottom left
# These are fractions of the photo's width and height, chosen by hand for KITTI's camera
ROAD_CORNERS = [(0.40, 0.52), (0.60, 0.52), (1.00, 1.00), (0.02, 1.00)]


# 1 inside the road region, 0 outside
def find_road(photo):
    height, width = photo.shape[:2]
    corners = np.round(np.array(ROAD_CORNERS) * [width - 1, height - 1]).astype(np.int32)
    return cv2.fillPoly(np.zeros((height, width), np.uint8), [corners], 1)


# Which pixels have the color of white paint?
def find_white(photo, min_brightness=MIN_BRIGHTNESS, max_saturation=MAX_SATURATION,
               max_shade_saturation=MAX_SHADE_SATURATION):
    hue, saturation, brightness = cv2.split(cv2.cvtColor(photo, cv2.COLOR_BGR2HSV))
    white = saturation < max_saturation
    # Shade is lit by the blue sky, so white paint looks a little blue there (blue hues are 85 to 130)
    white_in_shade = (hue >= 85) & (hue <= 130) & (saturation < max_shade_saturation)
    return (white | white_in_shade) & (brightness > min_brightness)


# Where does the brightness change quickly from left to right, like at the sides of a lane line?
def find_edges(brightness, min_edge=MIN_EDGE):
    edges = np.abs(cv2.Sobel(brightness, cv2.CV_32F, 1, 0)) > min_edge
    # An edge is only the border of the paint, so make it wider to cover the paint too
    return cv2.dilate(edges.astype(np.uint8), np.ones((3, 7), np.uint8))


# All steps together. This is the function that the next steps need
def find_lane_pixels(photo):
    if photo is None:
        raise ValueError("The photo could not be opened")
    smooth = cv2.GaussianBlur(photo, (5, 5), 0)
    brightness = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)[:, :, 2]
    # Paint must be on the road AND white AND next to an edge
    return find_road(photo) & find_white(smooth) & find_edges(brightness)


# Darken the photo and paint the marked pixels red
def draw_lane_pixels(photo, mask):
    picture = (photo * 0.6).astype(np.uint8)
    picture[mask > 0] = (0, 0, 255)
    return picture


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python road_scene/lane_preprocess.py road_01.jpg")
    photo = cv2.imread(sys.argv[1])
    mask = find_lane_pixels(photo)
    output = Path(__file__).resolve().parent / "outputs" / f"{Path(sys.argv[1]).stem}_lane_pixels.png"
    output.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(output), draw_lane_pixels(photo, mask))
    print(f"Marked {mask.sum()} pixels. The picture is in {output}")
