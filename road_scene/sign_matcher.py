# Find a known sign in a photo with SIFT and RANSAC, or say that it is not there
# The settings were tested in sign_matching.ipynb
#
# Run it from the project folder:
#     python road_scene/sign_matcher.py
#
# Or use it in your own code, with pictures from cv2.imread:
#     result = find_sign(photo, reference)
#     if result["status"] == "matched":
#         draw_sign(photo, result["corners"])
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
RATIO = 0.75          # the best match must be clearly closer than the second best
RANSAC_LIMIT = 5.0    # a match agrees if it lands within this many pixels
MIN_POINTS = 15       # at least this many different points in the photo must agree
MIN_AREA = 400        # the smallest believable outline, in pixels
SMALL_SIGN = 250      # if the reference is smaller than this, enlarge both pictures first
ENLARGE = 3           # how many times larger

sift = cv2.SIFT_create()
matcher = cv2.BFMatcher(cv2.NORM_L2)


# Find keypoints and describe each one with 128 numbers. SIFT works on brightness, so use grayscale
def find_keypoints(image):
    return sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)


# Ratio test: keep a match only if it is clearly better than the second best one
def find_matches(descriptors1, descriptors2):
    pairs = matcher.knnMatch(descriptors1, descriptors2, k=2)
    return [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < RATIO * pair[1].distance]


# Look for the reference in the photo. The result holds:
#     status, reason    "matched", "no_match" or "failed", and why there is no match
#     H                 3x3 matrix that moves reference pixels to photo pixels
#     corners           top left, top right, bottom right and bottom left corner in the photo
#     matches, inliers, different_points    how strong the evidence is
# model can also be "affine", only to compare it with the homography
def find_sign(photo, reference, model="homography"):
    result = {"status": "no_match", "reason": "", "H": None, "corners": None,
              "matches": 0, "inliers": 0, "different_points": 0}
    if photo is None or reference is None:
        return {**result, "status": "failed", "reason": "picture could not be opened"}

    # SIFT misses points on small signs, so enlarge both pictures
    h, w = reference.shape[:2]
    times = ENLARGE if max(h, w) < SMALL_SIGN else 1
    if times > 1:
        photo, reference = [cv2.resize(image, None, fx=times, fy=times, interpolation=cv2.INTER_CUBIC)
                            for image in (photo, reference)]

    # Match the keypoints of both pictures
    keypoints1, descriptors1 = find_keypoints(reference)
    keypoints2, descriptors2 = find_keypoints(photo)
    if descriptors1 is None or descriptors2 is None:
        return {**result, "reason": "no keypoints"}
    good = find_matches(descriptors1, descriptors2)
    result["matches"] = len(good)
    if len(good) < 4:
        return {**result, "reason": "too few matches"}

    # RANSAC: find the movement that most matches agree with
    points1 = np.float32([keypoints1[m.queryIdx].pt for m in good])
    points2 = np.float32([keypoints2[m.trainIdx].pt for m in good])
    if model == "homography":
        H, mask = cv2.findHomography(points1, points2, cv2.RANSAC, RANSAC_LIMIT)
    else:
        H, mask = cv2.estimateAffine2D(points1, points2, method=cv2.RANSAC,
                                       ransacReprojThreshold=RANSAC_LIMIT)
        H = None if H is None else np.vstack([H, [0, 0, 1]])    # add a third row, like a homography
    if H is None:
        return {**result, "reason": "RANSAC found nothing"}

    # Check 1: many matches can land on the same spot, so count the different spots
    agreeing = points2[mask.ravel() == 1]
    result["inliers"] = len(agreeing)
    result["different_points"] = len(np.unique(agreeing.round(), axis=0))
    if result["different_points"] < MIN_POINTS:
        return {**result, "reason": "too few different points"}

    # Change H back to the original picture sizes
    # The small shift is there because cv2.resize lines up pixel centers
    shift = (times - 1) / 2
    enlarge = np.array([[times, 0, shift], [0, times, shift], [0, 0, 1]])
    H = np.linalg.inv(enlarge) @ H @ enlarge
    H = H / H[2, 2]

    # Check 2: the outline must not be crossed, bent inward, mirrored (negative area) or tiny
    corners = cv2.perspectiveTransform(np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), H)[0]
    if not cv2.isContourConvex(corners) or cv2.contourArea(corners, oriented=True) * times ** 2 < MIN_AREA:
        return {**result, "reason": "impossible outline"}
    return {**result, "status": "matched", "H": H, "corners": corners}


# Draw the sign's outline on the photo, with its name above it
def draw_sign(photo, corners, label="sign"):
    points = np.round(corners).astype(np.int32)
    cv2.polylines(photo, [points], True, (255, 0, 255), 2, cv2.LINE_AA)
    x, y = points.min(axis=0)
    cv2.putText(photo, label, (max(0, int(x)), max(12, int(y) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1, cv2.LINE_AA)


# Search every photo, then save the photos with the outline and all the numbers in one JSON file
def search_photos(photo_files, reference_file, output_dir):
    output_dir, reference_file = Path(output_dir), Path(reference_file)
    output_dir.mkdir(parents=True, exist_ok=True)
    reference = cv2.imread(str(reference_file))

    records = []
    for photo_file in map(Path, photo_files):
        photo = cv2.imread(str(photo_file))
        result = find_sign(photo, reference)
        if result["status"] == "matched":
            draw_sign(photo, result["corners"], reference_file.stem)
            # JSON cannot store NumPy arrays, so change them to lists
            result["H"], result["corners"] = result["H"].tolist(), result["corners"].tolist()
        if photo is not None:
            cv2.imwrite(str(output_dir / f"{photo_file.stem}_sign.png"), photo)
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
