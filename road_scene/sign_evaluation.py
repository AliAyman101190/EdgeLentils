"""Compare both sign transforms on the annotated KITTI pairs, independently of HPatches."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import sign_matcher as matcher

HERE = Path(__file__).resolve().parent
LABELS = HERE / "sign_labels/sign_annotations.csv"
OUTPUT = HERE / "sign_results"
MODELS = ("affine", "homography")
MAX_ERROR = 0.05
STRONG_RATIO = 4 / 3


def load_pairs(labels=LABELS):
    """Only score designated rectangular signs. Each reference can have multiple scenes."""
    references, scenes = {}, []
    with open(labels, newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["kind"] != "sign" or row["role"] == "alternate":
                continue
            target = row["target_id"]
            if row["role"] == "reference" and target not in references:
                references[target] = row
            elif row["role"] == "scene":
                scenes.append(row)
            else:
                raise ValueError(f"Unexpected role or duplicate reference for {target}")
    if not scenes or {row["target_id"] for row in scenes} != set(references):
        raise ValueError("Each sign needs one reference and at least one scene")
    return [(references[row["target_id"]], row) for row in scenes]


def read_label(row):
    path = HERE / row["image_path"]
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    points = np.float32([[row[k + "_x"], row[k + "_y"]] for k in ("tl", "tr", "br", "bl")])
    if (not cv2.isContourConvex(points) or cv2.contourArea(points, oriented=True) <= 0
            or not ((points >= 0) & (points < image.shape[1::-1])).all()):
        raise ValueError(f"Invalid ordered corners for {row['target_id']} in {path}")
    return image, points


def reference_crop(image, points):
    # Pixel endpoints are inclusive. The four physical corners need not coincide with the crop edges.
    x, y, w, h = cv2.boundingRect(points)
    return image[y:y+h, x:x+w], points - np.float32([x, y]), (x, y, w, h)


def side_ratio(points):
    top, right, bottom, left = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
    return float(max(top / bottom, bottom / top, left / right, right / left))


def score(result, local_points, truth):
    """Project reference-crop coordinates into original scene pixels."""
    row = {key: result[key] for key in ("status", "reason", "matches", "inliers", "different_points")}
    row.update(success=False, error_px=None, relative_error=None, predicted_xy=None, corner_errors_px=None)
    if result["status"] == "matched":
        predicted = cv2.perspectiveTransform(local_points[None], result["H"])[0]
        distances = np.linalg.norm(predicted - truth, axis=1)
        error = float(distances.mean())
        relative = error / float(np.linalg.norm(truth[2] - truth[0]))
        row.update(success=relative < MAX_ERROR, error_px=error, relative_error=relative,
                   predicted_xy=predicted.tolist(), corner_errors_px=distances.tolist())
        if not row["success"]:
            row["reason"] = "corner error at or above limit"
    return row


def evaluate(labels=LABELS):
    rows = []
    for ref, scene in load_pairs(labels):
        crop, local, box = reference_crop(*read_label(ref))
        photo, truth = read_label(scene)
        ratio = side_ratio(truth)
        for model in MODELS:
            # Both methods search the entire image. The scene annotation is used only for scoring.
            result = matcher.find_sign(photo, crop, model=model)
            rows.append({
                "target": scene["target_id"], "reference": ref["image_path"], "scene": scene["image_path"],
                "reference_source": ref["source"], "scene_source": scene["source"], "model": model,
                "side_ratio": ratio, "perspective": "strong" if ratio >= STRONG_RATIO else "mild",
                "crop_xywh": list(box), "annotated_xy": truth.tolist(), **score(result, local, truth),
            })
    return rows


def summary(rows):
    errors = [r["error_px"] for r in rows if r["error_px"] is not None]
    relative = [r["relative_error"] for r in rows if r["relative_error"] is not None]
    successes = sum(r["success"] for r in rows)
    return {
        "pairs": len(rows), "detections": len(errors), "successes": successes,
        "success_rate": successes / len(rows) if rows else None,
        "mean_error_px": float(np.mean(errors)) if errors else None,
        "median_error_px": float(np.median(errors)) if errors else None,
        "mean_relative_error": float(np.mean(relative)) if errors else None,
        "median_inliers": float(np.median([r["inliers"] for r in rows])) if rows else None,
        "median_inliers_detected": float(np.median([r["inliers"] for r in rows
                                                     if r["status"] == "matched"])) if errors else None,
    }


def save_metrics(rows, output):
    metrics = {
        "opencv": cv2.__version__,
        "max_relative_error_exclusive": MAX_ERROR, "strong_side_ratio_min": STRONG_RATIO,
        "relative_error": "Mean of four corner distances divided by annotated TL-BR diagonal",
        "aggregation": "Errors over detections only. Success rate and median_inliers include rejections.",
        "annotation_sources": sorted({r[k] for r in rows for k in ("reference_source", "scene_source")}),
        "matcher": {key: getattr(matcher, key) for key in
                    ("RATIO", "RANSAC_LIMIT", "MIN_POINTS", "MIN_AREA", "SMALL_SIGN", "ENLARGE")},
    }
    for group in ("all", "mild", "strong"):
        subset = [r for r in rows if group == "all" or r["perspective"] == group]
        metrics[group] = {m: summary([r for r in subset if r["model"] == m]) for m in MODELS}
    with (output / "sign_evaluation.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})
    (output / "sign_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return metrics


def print_results(rows, metrics):
    print("Target              Scene   Model         Inliers  Points   Error     Relative  Result")
    for r in rows:
        error = "     -           - " if r["error_px"] is None else (
            f"{r['error_px']:6.2f} px  {r['relative_error']:8.2%}")
        outcome = "success" if r["success"] else r["reason"]
        print(f"{r['target']:19} {Path(r['scene']).stem}  {r['model']:11}  {r['inliers']:6}  "
              f"{r['different_points']:6}  {error}  {outcome}")
    print("\nErrors use detections only. Median inliers include all attempts.")
    for model, s in metrics["all"].items():
        print(f"{model:11}  {s['detections']} detected, {s['successes']}/{s['pairs']} successful "
              f"({s['success_rate']:.1%}), median {s['median_inliers']:g} inliers")
        if s["detections"]:
            print(f"             mean {s['mean_error_px']:.2f} px, median {s['median_error_px']:.2f} px, "
                  f"mean relative error {s['mean_relative_error']:.2%}")


def run(output=OUTPUT, labels=LABELS):
    from sign_figures import plot_comparisons

    rows = evaluate(labels)
    output.mkdir(parents=True, exist_ok=True)
    metrics = save_metrics(rows, output)
    print_results(rows, metrics)
    plot_comparisons(rows, output)
    return rows, metrics


if __name__ == "__main__":
    run()
