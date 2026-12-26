# Step 3: fit the left and right lane lines with RANSAC, or say that the photo is not clear enough
#
# Step 2 is not finished yet, so this file warps the road with the same four corners as step 1.
# The bird's-eye picture has no real-world scale: a pixel is not a known number of meters.
#
# In your own code:
#     from lane_fit import fit_lanes, draw_lanes
#     photo = cv2.imread("road_01.jpg")
#     result = fit_lanes(photo)
#     if result["status"] == "fitted":
#         draw_lanes(photo, result)
#
# To try it on one photo, run this from the project folder:
#     python road_scene/lane_fit.py road_01.jpg
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from lane_preprocess import ROAD_CORNERS, find_lane_pixels

# The settings used below. Distances are in pixels of the bird's-eye picture
SEED = 42
N_TRIES = 250             # how many random pairs RANSAC tries
MAX_DIST = 8              # a pixel agrees if it is this close to the line
MIN_PIXELS = 40           # fewer marked pixels than this is not enough to fit
MIN_INLIERS = 30          # fewer agreeing pixels than this is not a line
MIN_ROWS = 25             # the line must be seen on at least this many rows
MIN_WIDTH = 0.08          # smallest believable lane width, as a fraction of the picture width
MAX_WIDTH = 0.55          # largest believable lane width
WINDOW = 0.04             # how far from the histogram peak a pixel may sit, as a fraction of width
PEAK_FRACTION = 0.35      # a peak must be at least this fraction of the strongest column on that side

# Where the road corners go in the bird's-eye picture: left, right, and the full height
DEST_LEFT = 0.25
DEST_RIGHT = 0.75


# The four road corners in pixels, and the rectangle they are mapped to
def road_points(photo):
    height, width = photo.shape[:2]
    source = np.float32(np.array(ROAD_CORNERS) * [width - 1, height - 1])
    dest = np.float32([
        [DEST_LEFT * (width - 1), 0],
        [DEST_RIGHT * (width - 1), 0],
        [DEST_RIGHT * (width - 1), height - 1],
        [DEST_LEFT * (width - 1), height - 1],
    ])
    return source, dest


# Warp the photo or the mask to a bird's-eye view. H maps photo pixels to bird's-eye pixels
def warp_road(picture, H=None):
    height, width = picture.shape[:2]
    if H is None:
        source, dest = road_points(picture)
        H = cv2.getPerspectiveTransform(source, dest)
    flags = cv2.INTER_NEAREST if picture.ndim == 2 else cv2.INTER_LINEAR
    warped = cv2.warpPerspective(picture, H, (width, height), flags=flags)
    return warped, H


# Pick two points and fit x = a*y + b. Skip a pair that sits on the same row
def line_from_two(x1, y1, x2, y2):
    if y1 == y2:
        return None
    a = (x2 - x1) / (y2 - y1)
    b = x1 - a * y1
    return a, b


# RANSAC: keep the line that the most pixels agree with, then fit that line again on those pixels
def fit_line_ransac(xs, ys, rng):
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    n = len(xs)
    if n < 2:
        return None

    best_count = 0
    best_inliers = None
    for _ in range(N_TRIES):
        i, j = rng.choice(n, 2, replace=False)
        model = line_from_two(xs[i], ys[i], xs[j], ys[j])
        if model is None:
            continue
        a, b = model
        inliers = np.abs(xs - (a * ys + b)) <= MAX_DIST
        count = int(inliers.sum())
        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_count < MIN_INLIERS:
        return None

    # Fit again using every pixel that agreed with the best line
    a, b = np.polyfit(ys[best_inliers], xs[best_inliers], 1)
    inliers = np.abs(xs - (a * ys + b)) <= MAX_DIST
    rows = len(np.unique(ys[inliers].astype(int)))
    if int(inliers.sum()) < MIN_INLIERS or rows < MIN_ROWS:
        return None
    return {"a": float(a), "b": float(b), "inliers": int(inliers.sum()),
            "rows": int(rows), "pixels": int(n), "inlier_mask": inliers}


# Where the line is on one row of the bird's-eye picture
def line_x(line, y):
    return line["a"] * y + line["b"]


# The lane peak closest to the middle of the picture, on one side
# The strongest column is often a curb or a road edge, so we take the inner peak
def side_peak(mask, side):
    height, width = mask.shape[:2]
    histogram = mask[height // 2 :].sum(axis=0)
    if side == "left":
        start, stop = int(0.10 * width), width // 2
    else:
        start, stop = width // 2, int(0.90 * width)
    part = histogram[start:stop]
    if part.size == 0 or part.max() == 0:
        return None
    thresh = PEAK_FRACTION * part.max()
    chosen = None
    for i in range(start + 1, stop - 1):
        if histogram[i] >= thresh and histogram[i] >= histogram[i - 1] and histogram[i] >= histogram[i + 1]:
            if side == "left":
                chosen = i
            elif chosen is None:
                chosen = i
    if chosen is None:
        return int(np.argmax(part) + start)
    return int(chosen)


# Marked pixels close to one histogram peak
def pixels_near_peak(mask, peak, window):
    ys, xs = np.nonzero(mask)
    keep = np.abs(xs.astype(np.int32) - peak) <= window
    return xs[keep], ys[keep]


# Fit left and right lines on a bird's-eye mask. Each side starts from its histogram peak
def fit_mask(mask, rng=None):
    if rng is None:
        rng = np.random.default_rng(SEED)
    height, width = mask.shape[:2]
    ys, xs = np.nonzero(mask)
    result = {"status": "failed", "reason": "", "left": None, "right": None,
              "left_pixels": 0, "right_pixels": 0}

    if len(xs) < MIN_PIXELS:
        result["reason"] = "too few lane pixels"
        return result

    window = max(8, int(WINDOW * width))
    left_peak = side_peak(mask, "left")
    right_peak = side_peak(mask, "right")
    if left_peak is None:
        result["reason"] = "too few pixels on the left"
        return result
    if right_peak is None:
        result["reason"] = "too few pixels on the right"
        return result

    left_x, left_y = pixels_near_peak(mask, left_peak, window)
    right_x, right_y = pixels_near_peak(mask, right_peak, window)
    result["left_pixels"] = int(len(left_x))
    result["right_pixels"] = int(len(right_x))

    if result["left_pixels"] < MIN_PIXELS:
        result["reason"] = "too few pixels on the left"
        return result
    if result["right_pixels"] < MIN_PIXELS:
        result["reason"] = "too few pixels on the right"
        return result

    left_line = fit_line_ransac(left_x, left_y, rng)
    right_line = fit_line_ransac(right_x, right_y, rng)
    if left_line is None:
        result["reason"] = "RANSAC found no left line"
        return result
    if right_line is None:
        result["reason"] = "RANSAC found no right line"
        return result

    # The two lines must stay left and right of each other, with a believable gap
    y_bottom = height - 1
    y_mid = height // 2
    width_bottom = line_x(right_line, y_bottom) - line_x(left_line, y_bottom)
    width_mid = line_x(right_line, y_mid) - line_x(left_line, y_mid)
    if width_bottom <= 0 or width_mid <= 0:
        result["reason"] = "the lines cross"
        result["left"], result["right"] = left_line, right_line
        return result
    if not (MIN_WIDTH * width <= width_bottom <= MAX_WIDTH * width):
        result["reason"] = "the lane width is not believable"
        result["left"], result["right"] = left_line, right_line
        return result

    result.update(status="fitted", left=left_line, right=right_line)
    return result


# Points of one fitted line, from the top of the bird's-eye picture to the bottom
def line_points(line, height, step=8):
    ys = np.arange(0, height, step, dtype=np.float32)
    if ys[-1] != height - 1:
        ys = np.append(ys, np.float32(height - 1))
    xs = line["a"] * ys + line["b"]
    return np.stack([xs, ys], axis=1)


# Move bird's-eye points back to the original photo
def map_back(points, H_inv):
    moved = cv2.perspectiveTransform(points.reshape(-1, 1, 2).astype(np.float32), H_inv)
    return moved.reshape(-1, 2)


# photo: a picture from cv2.imread
# Returns a dictionary:
#     status     "fitted" or "failed"
#     reason     why the fit failed
#     H          3x3 homography: moves photo pixels to bird's-eye pixels
#     left, right    a and b of x = a*y + b in the bird's-eye picture
#     left_photo, right_photo    the same lines as points in the original photo
def fit_lanes(photo):
    result = {"status": "failed", "reason": "", "H": None, "H_inv": None,
              "left": None, "right": None, "left_photo": None, "right_photo": None,
              "left_pixels": 0, "right_pixels": 0, "scale": "arbitrary"}
    if photo is None:
        result["reason"] = "picture could not be opened"
        return result

    mask = find_lane_pixels(photo).astype(np.uint8)
    source, dest = road_points(photo)
    H = cv2.getPerspectiveTransform(source, dest)
    H_inv = cv2.getPerspectiveTransform(dest, source)
    top_mask, _ = warp_road(mask, H)
    fitted = fit_mask(top_mask)
    result.update(H=H, H_inv=H_inv, left_pixels=fitted["left_pixels"],
                  right_pixels=fitted["right_pixels"], reason=fitted["reason"])
    if fitted["left"] is not None:
        result["left"] = {k: fitted["left"][k] for k in ("a", "b", "inliers", "rows", "pixels")}
    if fitted["right"] is not None:
        result["right"] = {k: fitted["right"][k] for k in ("a", "b", "inliers", "rows", "pixels")}
    if fitted["status"] != "fitted":
        return result

    height = photo.shape[0]
    result["left_photo"] = map_back(line_points(fitted["left"], height), H_inv)
    result["right_photo"] = map_back(line_points(fitted["right"], height), H_inv)
    result["status"] = "fitted"
    return result


# Draw the two lines on a picture. Points that fall outside are still drawn if OpenCV can clip them
def draw_polyline(picture, points, color):
    if points is None or len(points) < 2:
        return
    drawn = np.round(points).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(picture, [drawn], False, color, 3, cv2.LINE_AA)


# Draw the fitted lanes on the original photo
def draw_lanes(photo, result):
    picture = photo.copy()
    if result["status"] != "fitted":
        cv2.putText(picture, "lane fit failed: " + result["reason"], (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        return picture
    draw_polyline(picture, result["left_photo"], (0, 255, 0))
    draw_polyline(picture, result["right_photo"], (0, 255, 0))
    return picture


# Draw the fitted lanes on the bird's-eye photo
def draw_topview(photo, result):
    top, _ = warp_road(photo, result["H"])
    if result["status"] != "fitted":
        cv2.putText(top, "lane fit failed: " + result["reason"], (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        return top
    height = photo.shape[0]
    draw_polyline(top, line_points(result["left"], height), (0, 255, 0))
    draw_polyline(top, line_points(result["right"], height), (0, 255, 0))
    return top


# Make NumPy arrays safe to save as JSON
def json_ready(result):
    ready = {}
    for key, value in result.items():
        if isinstance(value, np.ndarray):
            ready[key] = value.tolist()
        else:
            ready[key] = value
    ready["H_direction"] = "photo pixels to bird's-eye pixels, (0, 0) at the top left"
    ready["scale"] = "arbitrary: no physical measurements were used"
    return ready


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python road_scene/lane_fit.py road_01.jpg")
    photo_file = Path(sys.argv[1])
    photo = cv2.imread(str(photo_file))
    result = fit_lanes(photo)
    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    if photo is not None:
        cv2.imwrite(str(output_dir / f"{photo_file.stem}_overlay.png"), draw_lanes(photo, result))
        if result["H"] is not None:
            cv2.imwrite(str(output_dir / f"{photo_file.stem}_topview.png"), draw_topview(photo, result))
    record = output_dir / f"{photo_file.stem}_lanes.json"
    record.write_text(json.dumps(json_ready(result), indent=2))
    extra = ""
    if result["status"] == "fitted":
        extra = f" ({result['left']['inliers']} left inliers, {result['right']['inliers']} right inliers)"
    print(f"{photo_file.name}: {result['status']} {result['reason']}{extra}")
    print(f"Results are in {output_dir}")
