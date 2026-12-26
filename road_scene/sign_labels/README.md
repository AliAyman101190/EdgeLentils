# Road sign annotations

[sign_annotations.csv](sign_annotations.csv) covers the 12 photos in `road_scene/signs/` and the existing cropped yellow reference. The coordinates are **AI-assisted drafts** based on visual inspection of the photos. Codex also ran the existing matcher while selecting examples. These examples are suitable for development and error analysis. They have already been inspected, so describe that selection in the report.

The team approved the original coordinates for section 6 of [sign_matching.ipynb](../sign_matching.ipynb). The source value `ai_draft` records how the labels were created. Run `python road_scene/sign_evaluation.py` from the repository root to regenerate the [results](../sign_results/).

## Optional independent labeling

1. Open [review.html](review.html) in a browser and choose `sign_annotations.csv`. Leave **Show AI draft outlines** unchecked to label without viewing suggested outlines. The initial zoom uses the approximate target location.
2. Use **Full photo** to check the object. Choose **Label by hand** and click the four visible outer corners clockwise from top left. Use **Undo click** before the fourth point or relabel a completed row to replace it. The fourth click completes the row.
3. Choose **Export CSV** before closing. Reopen the downloaded CSV to resume. Only completed rows change to `human_clicks`. Keep the original drafts separate and use the human-labeled reference and scene rows for the manual evaluation. Disclose the AI assistance and the team's checks.

## Pairing and geometry

Paths are relative to `road_scene/`. Coordinates use original image pixels with (0, 0) at the top left. The order is top left, top right, bottom right, bottom left. Each `target_id` connects one `reference` to one or more `scene` rows.

| Kind | Use |
|---|---|
| `sign` | Six rectangular references and seven scene observations. Use the outside board edges, including the rectangular backing of the 30 zone sign. |
| `box` | Axis-aligned extent of the round keep-right sign. Use for detection only. There are no physical corners to score. |
| `landmark` | Supplemental corresponding regions. The red house uses the dark side of its balcony railing. The brick house uses the two stacked upper windows on the left. The brown building uses the row of three windows above the entrance. |

In `000328.png` the designated crossing is the small sign on the left side of the street near (469, 141). Two additional fully visible signs with the same symbol are labeled `alternate`. The clipped sign at the top is excluded. Instance identity across the two frames is uncertain. Report ambiguity or use this pair for matching diagnostics. The previously successful crossing trial used the **right-hand** sign as a template, which can match another copy of the symbol.

For an axis-aligned reference crop starting at (x, y), subtract (x, y) from the **four labeled reference points** before applying the estimated reference-to-scene matrix. Compare the projected points to the matching scene corners. The bounding rectangle of a crop can include extra background. Count rejected positives as failures. Keep alternate, box and landmark rows separate from the primary sign scores. These views are mostly frontal and do not establish a strong-perspective comparison on their own.
