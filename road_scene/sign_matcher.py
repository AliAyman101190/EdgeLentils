# Find a known sign in a photo with SIFT and RANSAC, or say that it is not there
#
# In your own code:
#     from sign_matcher import find_sign, draw_sign
#     photo = cv2.imread("road_01.jpg")
#     reference = cv2.imread("road_scene/references/yellow_sign.png")
#     result = find_sign(photo, reference)
#     if result["status"] == "matched":
#         draw_sign(photo, result["corners"])
#
# For one or more photos, run this from the project folder:
#     python road_scene/sign_matcher.py
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent

# The settings tested in sign_matching.ipynb
RATIO = 0.75            # ratio test: the best match must be clearly closer than the second best
RANSAC_LIMIT = 5.0      # a match agrees if it lands within this many pixels
MIN_POINTS = 15         # at least this many different points in the photo must agree
MIN_AREA = 400          # the smallest believable outline: 20x20 pixels
SMALL_SIGN = 250        # a reference smaller than this many pixels is searched at a larger size
ENLARGE = 3             # how much larger

sift = cv2.SIFT_create()
matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)


# ---------- The steps ----------

# Find keypoints and describe them. SIFT works on brightness, so use grayscale
def find_keypoints(image):
    return sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)


# Keep a match only if it is clearly better than the second best one
def find_matches(descriptors1, descriptors2):
    good = []
    for pair in matcher.knnMatch(descriptors1, descriptors2, k=2):
        if len(pair) == 2 and pair[0].distance < RATIO * pair[1].distance:
            good.append(pair[0])
    return good


# ---------- Find the sign ----------

# photo, reference: pictures from cv2.imread
# Returns a dictionary:
#     status            "matched", "no_match", or "failed" if a picture could not be opened
#     reason            why there is no match
#     H                 3x3 homography: moves reference pixels to photo pixels
#     corners           the sign's top left, top right, bottom right and bottom left corner in the photo
#     matches, inliers, different_points    how strong the evidence is
def find_sign(photo, reference):
    result = {"status": "no_match", "reason": "", "H": None, "corners": None,
              "matches": 0, "inliers": 0, "different_points": 0}
    if photo is None or reference is None:
        result.update(status="failed", reason="picture could not be opened")
        return result
    h, w = reference.shape[:2]

    # SIFT misses points on small signs, so enlarge both pictures first
    times = ENLARGE if max(h, w) < SMALL_SIGN else 1
    if times > 1:
        photo, reference = [cv2.resize(image, None, fx=times, fy=times, interpolation=cv2.INTER_CUBIC)
                            for image in (photo, reference)]

    # Find the keypoints, then keep only the clear matches
    keypoints1, descriptors1 = find_keypoints(reference)
    keypoints2, descriptors2 = find_keypoints(photo)
    if descriptors1 is None or descriptors2 is None:
        result["reason"] = "no keypoints"
        return result
    good = find_matches(descriptors1, descriptors2)
    result["matches"] = len(good)
    if len(good) < 4:
        result["reason"] = "too few matches"
        return result

    # Find the homography that most matches agree with
    points1 = np.float32([keypoints1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    points2 = np.float32([keypoints2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(points1, points2, cv2.RANSAC, RANSAC_LIMIT)
    if H is None:
        result["reason"] = "RANSAC found nothing"
        return result

    # Many reference points can match the same spot, so count the different spots too
    agreeing = points2[mask.ravel() == 1, 0]
    result["inliers"] = len(agreeing)
    result["different_points"] = len(np.unique(agreeing.round(), axis=0))

    # Rejection 1: too few different points agree
    if result["different_points"] < MIN_POINTS:
        result["reason"] = "too few different points"
        return result

    # Rejection 2: the outline is crossed, bent inward, mirrored or tiny
    big_h, big_w = reference.shape[:2]
    corners = cv2.perspectiveTransform(
        np.float32([[0, 0], [big_w, 0], [big_w, big_h], [0, big_h]]).reshape(-1, 1, 2), H)
    if not cv2.isContourConvex(corners) or cv2.contourArea(corners, oriented=True) < MIN_AREA:
        result["reason"] = "impossible outline"
        return result

    # Change the homography back to the original picture sizes
    # cv2.resize lines up pixel centers, which adds the small shift
    shift = (times - 1) / 2
    resize = np.array([[times, 0, shift], [0, times, shift], [0, 0, 1]])
    H = np.linalg.inv(resize) @ H @ resize
    H = H / H[2, 2]
    corners = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H)

    result.update(status="matched", H=H, corners=corners.reshape(4, 2))
    return result


# Draw the sign's outline on the photo
def draw_sign(photo, corners, label="sign"):
    points = np.round(corners).astype(np.int32)
    cv2.polylines(photo, [points.reshape(-1, 1, 2)], True, (255, 0, 255), 2, cv2.LINE_AA)
    # Write the text above the outline, but never outside the photo
    x, y = points.min(axis=0)
    cv2.putText(photo, label, (max(0, int(x)), max(12, int(y) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1, cv2.LINE_AA)


# ---------- Search photos and save the results ----------

# Search every photo, save it with the outline, and save all the numbers in one JSON file
def search_photos(photo_files, reference_file, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_file = Path(reference_file)
    reference = cv2.imread(str(reference_file))

    records = []
    for photo_file in map(Path, photo_files):
        photo = cv2.imread(str(photo_file))
        result = find_sign(photo, reference)
        if result["status"] == "matched":
            draw_sign(photo, result["corners"], reference_file.stem)
        if photo is not None:
            cv2.imwrite(str(output_dir / f"{photo_file.stem}_sign.png"), photo)
        # JSON cannot store NumPy arrays, so change them to lists
        for key in ("H", "corners"):
            if result[key] is not None:
                result[key] = result[key].tolist()
        # Keep every photo in the record, even if the search failed
        records.append({"photo": photo_file.name, "reference": reference_file.name, **result})

    settings = {"ratio": RATIO, "ransac_limit": RANSAC_LIMIT, "min_points": MIN_POINTS, "min_area": MIN_AREA,
                "small_sign": SMALL_SIGN, "enlarge": ENLARGE,
                "H_direction": "reference pixels to photo pixels, (0, 0) at the top left"}
    saved = json.dumps({"settings": settings, "results": records}, indent=2)
    (output_dir / "sign_matches.json").write_text(saved)
    return records


if __name__ == "__main__":
    kitti = HERE.parent / "data/raw/kitti_road/data_road/training/image_2"
    parser = argparse.ArgumentParser(description="Find a known sign in photos")
    parser.add_argument("--reference", default=HERE / "references/yellow_sign.png")
    parser.add_argument("--photos", nargs="+", default=[kitti / "um_000011.png", kitti / "um_000024.png"])
    parser.add_argument("--output", default=HERE / "outputs")
    args = parser.parse_args()

    for r in search_photos(args.photos, args.reference, args.output):
        print(f"{r['photo']}: {r['status']} {r['reason']} "
              f"({r['inliers']} inliers, {r['different_points']} different points)")
    print(f"Results are in {args.output}")
