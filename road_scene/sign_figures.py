"""Report figures for the paired road sign experiment."""

from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
from matplotlib import patheffects
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
INK, MUTED, GREEN = "#132c40", "#425c6b", "#33f490"
COLORS = {"affine": "#ff8e19", "homography": "#cc70ff"}
NAMES = {"intersport": "INTERSPORT", "red_parking": "Parking", "yellow_directions": "Directions",
         "zone_30": "30 zone", "chevrons": "Chevrons", "crossing": "Crossing"}


def inset(ax, image, points, bounds, prediction, color):
    """Use equal pixel scales and the same viewport for both estimates."""
    p = np.asarray(points)
    center = (bounds.min(0) + bounds.max(0)) / 2
    width = max(np.ptp(bounds[:, 0]), np.ptp(bounds[:, 1]) * 1.72) * 1.4
    ax.imshow(image[:, :, ::-1], interpolation="nearest")
    ax.set_xlim(center[0] - width / 2, center[0] + width / 2)
    ax.set_ylim(center[1] + width / 3.44, center[1] - width / 3.44)
    ax.set_axis_off()
    shadow = [patheffects.withStroke(linewidth=3, foreground="#132131", alpha=0.85)]
    if prediction is not None:
        ax.plot(*np.vstack([prediction, prediction[0]]).T, color=color, lw=2,
                marker="o", markersize=3, path_effects=shadow)
    ax.plot(*np.vstack([p, p[0]]).T, color=GREEN, lw=1.2, linestyle=(0, (4, 3)), path_effects=shadow)


def plot_comparisons(rows, output):
    # Group the two methods on each pair. A rejection by either method stays visible.
    pairs = []
    for _, group in groupby(rows, key=lambda r: (r["target"], r["scene"])):
        pairs.append({r["model"]: r for r in group})
    for success, filename in [(True, "localized"), (False, "failures")]:
        cases = [pair for pair in pairs if all(r["success"] for r in pair.values()) == success]
        if not cases:
            continue
        height = 1.35 + len(cases) * 2.15
        fig = Figure(figsize=(12, height), facecolor="white")

        def label(x, y, text, size=10, color=INK, weight="normal", align="left"):
            fig.text(x, 1-y/height, text, fontsize=size, color=color, weight=weight, ha=align, va="center")

        title = "Signs localized by both models" if success else "Failed sign localizations"
        label(.025, .28, title, 17, weight="bold")
        note = ("Errors show mean corner distance in pixels and as a share of the diagonal."
                if success else "A rejected match has no predicted outline or corner error.")
        label(.025, .61, "Green dashes show labels. Solid lines show predictions. " + note, 10, MUTED)
        for x, heading in zip((.32, .595, .87), ("Reference crop", "Affine", "Homography")):
            label(x, .99, heading, 12, weight="bold", align="center")
        for i, pair in enumerate(cases):
            y = 1.17 + i * 2.15
            fig.add_artist(Line2D([.022, .98], [1-(y-.03)/height]*2, color="#d4dde3", linewidth=.8))
            first = pair["affine"]
            photo = cv2.imread(str(HERE / first["scene"]))
            truth = first["annotated_xy"]
            bounds = np.vstack([truth] + [r["predicted_xy"] for r in pair.values() if r["predicted_xy"]])
            target = first["target"]
            label(.025, y+.41, NAMES.get(target, target), 12, weight="bold")
            label(.025, y+.73, "Scene " + Path(first["scene"]).stem, 10, MUTED)
            w, h = np.ptp(truth, axis=0).astype(int) + 1
            label(.025, y+1.02, f"{w} × {h} px", 10, MUTED)
            for x, model in zip((.32, .595, .87), (None, "affine", "homography")):
                ax = fig.add_axes([x-.117, 1-(y+1.55)/height, .234, 1.48/height])
                if model is None:
                    image = cv2.imread(str(HERE / first["reference"]))
                    left, top, width, crop_height = first["crop_xywh"]
                    ax.imshow(image[top:top+crop_height, left:left+width, ::-1], interpolation="nearest")
                    ax.set_axis_off()
                    label(x, y+1.78, Path(first["reference"]).name, 10, MUTED, align="center")
                    continue
                r = pair[model]
                inset(ax, photo, truth, bounds, r["predicted_xy"], COLORS[model])
                caption = r["reason"].capitalize()
                if r["error_px"] is not None:
                    caption = f"{r['error_px']:.2f} px  /  {r['relative_error']:.2%}"
                label(x, y+1.72, caption, 10, weight="bold", align="center")
                evidence = f"{r['matches']} matches, {r['inliers']} inliers, {r['different_points']} distinct"
                label(x, y+1.95, evidence, 9, MUTED, align="center")
        fig.savefig(output / f"{filename}.png", dpi=145)
