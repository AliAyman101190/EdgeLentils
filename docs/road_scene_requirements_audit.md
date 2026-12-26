# Road Scene Analyzer · Project 1 submission audit

**26 December 2026 · main at 49455f7 · Submission incomplete**

[Course brief](../CSE_353%20Project%20Description.pdf) · Page 1 covers course rules, pages 2–4 cover Project 1, and page 15 adds shared submission and evaluation requirements. **Pages 1 and 15 both give 24 December 2026 as the deadline.** Check any extension and upload status in the course system.

I reviewed the local checkout, including executed notebooks, saved figures, model files, settings, CSVs, and the report source. I checked counts and metrics against the saved data. The raw datasets are absent and the Python launcher was unavailable here, so I did not rerun training, inference or tests. Older EdgeADAS results in the root JSON files concern a different task.

**Done** means the indicated requirement has evidence. **Code only** means a writer or pipeline exists but its combined output was unavailable. **Partial** means a gap remains. **Missing** means absent from this checkout. **Verify** means the team or course portal must confirm it. File names below are relative to [road_scene](../road_scene/) unless stated otherwise.

## Deadline priorities

1. **Finish the submission documents.** [report.tex](../report/report.tex) contains 16 outstanding placeholders. Finish the 6–10 page report, contributions, AI disclosure and sources. Prepare the actual PowerPoint deck and working demo.
2. **Complete the sign evaluation.** Annotate real sign corners independently, keep related frames together, then score both models on mild and stronger views. Count rejections as failures on positive cases. Retain the HPatches results as supporting evidence.
3. **Correct the preprocessing split.** Exclude `um_000061` and `um_000062` from tuning, rerun the comparison, and record whether settings changed. If they change, rerun affected stages and distinguish revised results from the original test.
4. **Capture the integrated run.** Use matching boxes, keep both PNGs, CSV and JSON together, show a successful sign outline and a failure, and record resolution, hardware, timings and failed inputs. Include the existing six annotated comparisons. The default output directory is ignored by Git.
5. **Make the package reproducible.** Resolve the README and data issues below. Test the documented example from a clean environment, then check that all deliverables made it into the submitted package.

## Course rules and team responsibilities · pages 1 and 15

| Requirement | Status | Evidence and remaining work |
|---|---|---|
| Choose one project and form a team of exactly five | Done in documentation | [README](../README.md) identifies Project 1 and lists Tarek, Salah, Zeyad, Abdulrahman and Ali. |
| Register the team and idea once through the Google form by 28 November 2026 | Verify | No receipt here. The proposal and instructor approval rules for option 5 do not apply. |
| Divide responsibilities clearly and document each person's contribution | Partial | README assigns work. Confirm what each person actually completed and include it in the report and slides. |
| Build a working pipeline, evaluate unseen data and explain major components and operations | Partial | Six stages connected in [main.py](../road_scene/main.py). Component experiments exist. Full demonstration, split caveats and report explanations remain. |
| Use appropriate vision and learning tools, train and evaluate CNNs, state training approach, save weights and curves | Done | OpenCV, NumPy and PyTorch. Custom lane and object CNNs trained from scratch. Additional ImageNet ResNet-18 with a newly trained final layer. Settings and curves checked below. |
| Use the team's own results and record actual counts and class balance | Done for saved component experiments | Trained models, notebook outputs, images and counts below. No indication that the brief's illustrations were scored. Consolidate the numbers in the report. |
| Team designs, implements, tests and explains its work. No whole-project LLM generation, including across multiple prompts | Verify | Each member must understand the submitted work and take responsibility for correctness and honest reporting. A repository cannot establish individual understanding or full authorship. |
| Report every AI use, even if only for review or writing | Missing final statement | For each use list tool, exact file/function or report section, requested assistance and what the team checked or changed. The template identifies Claude Code for the template and Section 4 text/figures. Include this Codex requirements review and any other actual uses. A no-AI declaration would be inaccurate. |
| Submit all deliverables as one reproducible package by the deadline | Verify / incomplete locally | No completed package here. Check the portal for an extension and actual submission receipt. |

## Inputs, annotations and splits · pages 2–4 and 15

| Requirement | Status | Evidence and remaining work |
|---|---|---|
| Mostly straight, visibly marked road photographs from multiple sessions. Rough starting target of 150–300 | Done for source pool | [photo_positions.csv](../road_scene/lane_labels/photo_positions.csv) indexes 289 KITTI Road images from 37 drives. The lane split uses 59 training, 16 validation and 48 test candidates, with 30 manually evaluated. Some roads intentionally lack markings. Do not claim all 289 were scored. |
| Team annotations or appropriately licensed data for car, motorcycle, bus and background. Aim for at least 200 crops per class if feasible | Counts met, license documentation partial | COCO boxes, generated background, additional pedestrian class. Every required class exceeds 200 even in training alone. Document provenance and permitted use of the data and included examples. |
| Supply image and original-pixel boxes as image_id, x, y, width, height with top-left origin | Done | [road_boxes_pedestrian.csv](../road_scene/road_boxes_pedestrian.csv) has 37 boxes in five images. The program matches the file stem. |
| Keep truth in evaluation data and compare after inference | Done for COCO, partial for supplementary road check | COCO labels are separate from predictions. Report describes hand-checking 36 of 37 KITTI boxes, one ambiguous. No saved truth table for those 36. Preserve the labels and exclusion if quoting this check. |
| Supply clean textured signs or roadside landmarks as references | Done with retrieval dependency | One local [yellow sign](../road_scene/references/yellow_sign.png). Notebook also constructs a COCO stop sign and four HPatches references. Document retrieval, crops and sources. Only one reference is selected per CLI run. |
| Save four road-plane points and destination rectangle per camera, reuse them and disclose manual selection | Done | [road_geometry.json](../road_scene/road_geometry.json) stores normalized ordered points for KITTI. Manual selection is explicit in the rectification notebook. Repeat in the report. The preprocessing ROI duplicates the current points in code. |
| Label lane and background patches, including difficult negatives | Done with documentation gap | [lane_patches.py](../road_scene/lane_patches.py), traced cells and corrections cover paint, unmarked streets, seams, shadow edges and bright spots. Record vehicle-edge and other difficult negatives where present. Unclear cells are ignored. |
| Manually label both visible boundaries at several fixed rows in at least 30 held-out images | Count met, split caveat below | [lane_lines.csv](../road_scene/lane_labels/lane_lines.csv) has exactly 30 test images × 2 sides × 5 row fractions (60, 69, 78, 87, 96%). 218 paint and 69 curb clicks, 13 invisible positions. |
| Split originals before cropping or augmentation, keep derivatives together and save fixed train/validation/test lists | Done for the CNNs | [split.json](../road_scene/lane_labels/split.json) groups lane images before patch extraction. [COCO lists](../road_scene/splits/) contain 1,788 / 383 / 384 distinct image IDs with no cross-split duplicates. Training alone receives augmentation. |
| Keep recordings and related images together throughout evaluation | **Partial** | The lane CNN's three splits share zero drives. In [lane_preprocessing.ipynb](../road_scene/lane_preprocessing.ipynb), the 47-image tuning set includes 061–062 from drive 0070, also used by test images 063–069, including clicked 065 and 067. The later CNN split excludes 061–062. Simply removing 065 and 067 would leave only 28 clicked images. |
| Use real variety across scenes and objects, supplemented by augmentation | Partial | Evidence for lighting, shade, scale, backgrounds, viewpoint, occlusion, hard negatives and affine variation. Explicit faded-lane coverage, blur, noise and real rotation coverage are unclear. Document observed types and gaps. |
| Evaluate easy, moderate and difficult cases, with type counts, scores and overall results | Partial | Object size groups contain 320 / 443 / 582 crops. ResNet accuracy is 85.9 / 86.5 / 83.5%, overall 85.1%. Preprocessing has 30 even-light, 12 some-shade and 6 deep-shade cases. Lane comparisons group paint, curb and hidden. Sign tests group perspective. Missing a clear account of faded lanes and difficulty across the combined system. |

### Counts to use in the report

| Split | Car | Motorcycle | Bus | Background | Pedestrian | Total crops |
|---|---:|---:|---:|---:|---:|---:|
| Train | 1,000 | 1,000 | 936 | 1,000 | 878 | 4,814 |
| Validation | 439 | 264 | 237 | 250 | 158 | 1,348 |
| Test | 407 | 292 | 215 | 250 | 181 | 1,345 |

[Object notebook](../road_scene/object_cnn.ipynb) pools 555 COCO val2017 and 2,000 train2017 photos before splitting. The downloader's “training only” comment is stale. Of the 2,000 IDs, 1,386 enter training, 300 validation and 314 test. The saved final partitions are disjoint.

[Lane notebook](../road_scene/lane_cnn.ipynb) reports 660 lane and 2,040 background training patches, then 526 and 339 validation patches. The test CSV has 838 lane and 124 background cells across 29 images. `um_000072` has no scored patch, but is included in lane fitting. The README reports 962 clearly labeled cells out of 3,932 candidates.

## Implementation and required outputs · pages 2–4

| Step | Status | Evidence |
|---|---|---|
| 1. Select the road region, compare grayscale and HSV with at least two filter settings, combine color with Sobel or Canny | Done, split issue above | [lane_preprocess.py](../road_scene/lane_preprocess.py) uses a trapezoid, HSV white/shade mask, 5×5 Gaussian and horizontal Sobel. The notebook compares both representations with no blur, Gaussian and median. HSV + Gaussian scored 0.654 in tuning and 0.708 on the original test. |
| 2. Map the road quadrilateral to a rectangle with a homography, state scale | Done | [lane_rectify.py](../road_scene/lane_rectify.py) computes forward and inverse maps. The configuration, README and notebook state arbitrary scale without physical measurements. |
| 3. Use RANSAC for both lines in rectified space, project back, declare insufficient evidence | Done | [lane_fit.py](../road_scene/lane_fit.py) fits x = ay + b on each side, checks support and geometry, inverse-projects and records failure reasons. |
| 4. Train a binary lane CNN, apply on a defined road grid, retain accepted pixels before RANSAC | Done | [lane_filter.py](../road_scene/lane_filter.py) uses 48×48 patches around 16×16 cells with at least 8 candidate pixels and a validation-selected threshold of 0.07. Modes are plain, CNN and CNN with plain fallback. |
| 5. Train a second small CNN on annotated crops and label supplied boxes | Done | [object_classifier.py](../road_scene/object_classifier.py) uses padded 64×64 crops. Custom CNN and augmented variant available. The default is the additional pretrained ResNet-18. |
| 6. Match textured references using SIFT, descriptor ratio testing and RANSAC homography. Reject weak matches | Done | [sign_matcher.py](../road_scene/sign_matcher.py) uses ratio 0.75, RANSAC limit 5 px, at least 15 distinct agreeing points, and outline validity checks. |

[main.py, especially draw_results and save_results](../road_scene/main.py#L57) implements all four output types. The [outputs directory](../road_scene/outputs/) currently holds only two lane evaluation CSVs.

| Required output | Status | Evidence and gap |
|---|---|---|
| Annotated original with lanes, predicted names beside supplied boxes and projected outline for a matched sign | Code only for combined image | `*_overlay.png`. Separate lane, object and sign visuals exist. No saved combined overlay found. |
| Additional bird's-eye road view with fitted lines | Code only for combined run | `*_topview.png`. Notebook views exist. Include the exported PNG with the corresponding photo. |
| Preserve every supplied box and append predicted_class and status | Done for object experiment | [road_predictions_pedestrian.csv](../road_scene/road_predictions_pedestrian.csv) preserves all 37 input rows and coordinates, all processed. It contains **cnn_aug** results. Save the combined `*_predictions.csv` for whichever model is demonstrated. |
| Geometry record with homography, line parameters and reference status | Code only | `*_geometry.json` includes mappings, line data, method, status, sign result, dimensions and stage times. Save a real record. The standalone rectification script uses the same filename for a less complete record. |

**Demo check.** The README's `um_000041` has zero supplied boxes. With the KITTI data in place, the following example selects seven boxes and the locally saved augmented CNN. It is a proposed demo command, untested here.

```powershell
python road_scene/main.py data/raw/kitti_road/data_road/training/image_2/uu_000049.png --boxes road_scene/road_boxes_pedestrian.csv --model cnn_aug --lanes backup --output demo_results
```

The five supplied-box photos are all `uu` scenes without marked lanes. Also show a marked scene with matching supplied boxes. The sign notebook shows a match on `um_000011`. Treat it as a demonstration since it belongs to the lane training split. Likewise, `uu_000074` is lane training data despite being unseen by the COCO object classifier.

## Experiments, metrics and fairness · pages 4 and 15

| Requirement | Status | Evidence and interpretation |
|---|---|---|
| Compare classical and CNN-filtered candidates on identical data with the same RANSAC | Done | [lane_compare.py](../road_scene/lane_compare.py) calls the same fitter on both masks. Verified 287 matching visible positions per method in [lane_test_clicks.csv](../road_scene/outputs/lane_test_clicks.csv). |
| Mean absolute horizontal pixel error at labeled rows and separate valid-image fraction | Done | Plain 18.0 px on 27/30 fitted images (90%). CNN 15.3 px on 23/30 (76.7%). On the same 22 images the errors are **13.7 vs 14.9 px**. |
| Explain whether the CNN helps and why | Done in README | No overall gain. Counting failures as misses, 206/287 vs 188/287 points are within 20 px. With painted right edges, hits rise from 123 to 126 of 140. With curbs they fall from 78 to 62 of 142. Removing curbs or seams can eliminate the right line and invalidate both sides. Include this in the report. |
| Lane-class precision and recall | Done | [lane_test_patches.csv](../road_scene/outputs/lane_test_patches.csv) gives 726 true positives, 38 false positives, 112 false negatives and 86 true negatives. Precision 95.0%, recall 86.6% on clearly labeled cells. |
| Compare dense model and object CNN on identical crops and splits | Done | Same five-class datasets in the object notebook. Dense accuracy / macro-F1 = 48.6% / 0.462. CNN = 72.8% / 0.726. |
| Compare CNN without and with modest class-preserving affine augmentation | Done | Training only, ±10° rotation, up to 10% translation, scale 0.9–1.1 and ±5° shear. Augmented CNN = 76.1% / 0.760, a gain of 3.3 percentage points in one run. |
| Object accuracy, macro-F1 and confusion matrix | Done | All four matrices in the notebook. ResNet-18 = 85.1% / 0.849 on 1,345 test crops. [Saved figure](../report/figures/object_confusion.png) confirms augmented CNN and ResNet numbers. |
| Affine vs homography on mild and stronger reference pairs, inspect inliers and alignment error | Partial for road signs | [Sign notebook](../road_scene/sign_matching.ipynb) uses 20 HPatches wall pairs. Mild success 4/11 vs 9/11, strong 0/9 vs 9/9. Median detected corner errors as a share of diagonal are 5.09% vs 0.11% and 12.86% vs 0.29%. Inlier counts and plots exist. Repeat on actual annotated sign pairs to cover the wording fully. |
| Reference localization success rate and corner error on manually annotated signs | **Missing** | The true HPatches corners come from dataset transformations. The separate presence check has 19/21 detections (20 wall pairs and one positive road sign) and 0/34 false matches. These counts do not establish manual sign localization accuracy. Save ordered human labels, predicted corners, per-example error and success including misses. No minimum sign count is specified. |
| State mapping directions, coordinate units and canvas offsets. Use independent landmarks beyond inlier counts | Partial | Forward/inverse maps, pixel origin, normalized coordinates and sign crop offset are in code. Road warp uses the same canvas size with no extra translation. State these explicitly. Independent lane clicks exist. Manual sign corners remain outstanding. |
| Train on training data, tune on validation, reserve test for final reporting | Partial | Validation loss selects model epochs. Lane threshold chosen for ≥95% validation recall. Preprocessing drive conflict above. No separate sign validation split or clear validation trail for sign and lane RANSAC thresholds. Default lane fallback was added after testing and has validation evidence only. |
| Hold baselines and splits fixed, isolate factors where practical, report measurements and explain failures | Largely done | Controlled CNN comparisons and shared alignment pairs exist. Report the additional pretrained model separately. Its architecture, pretraining and input size all differ. Keep the split caveat visible. |
| Include failed inputs and end-to-end effects, without silently discarding or manually correcting predictions | Partial | Lane misses count, invalid boxes receive failed status, and rejected sign matches count against success. No combined run summary covering failures and fallback use. Preserve failures and denominators. |
| Report resolution, processing time and hardware | Partial | README gives lane medians of 10 / 24 / 28 ms for plain / CNN / backup on 16 validation photos at 1242×375 and 1241×376, Apple M5 Pro CPU. No complete system timing found. The stage timer excludes model loading, optional detection, drawing and file I/O. State what is timed. |

## Submission checklist · pages 4 and 15

| Item | Status | Evidence or action |
|---|---|---|
| README with environment setup | Partial | [Mac dependencies](../requirements-mac.txt) exist. Windows instructions are mainly for EdgeADAS. Include Project 1 setup and notebook dependencies such as scikit-learn and a Jupyter kernel. |
| README with data preparation | Partial | KITTI Road folder described. Add COCO 2017 annotations and images, the extra-image and HPatches download scripts, reference preparation, directory layout and license-aware retrieval. |
| README with training, prediction and one start-to-finish example | Partial | Some inference commands exist. Give explicit instructions for running both training notebooks from the correct folder, reproducing evaluation and generating all four files with matching boxes. Update the stale remaining-work list. |
| Organized code for preprocessing, geometry, lane baseline, both CNNs, reference matching and evaluation | Done | Active scripts and executed notebooks are in [road_scene](../road_scene/). Mark archived notebooks and EdgeADAS as separate work. The lane fitting notebook still describes rectification as unfinished. |
| Identify reused code and external sources | Partial | Object section credits the CNN lab and torchvision. Earlier sign notebook credits Lab 7. Complete attributions for reused work, datasets, references and pretrained models in the submitted documentation. |
| Data or retrieval instructions, sources, class counts, annotation definitions, fixed splits | Partial | Counts, labeling code and lane/object splits exist. Consolidate them with retrieval instructions, license details, sign annotations and evaluation partitions. |
| At least two trained CNN weight files | Done | [Lane CNN](../road_scene/models_lane/cnn.pt) and [object CNN](../road_scene/models_pedestrian/cnn.pt) plus augmented, dense and ResNet head weights. Default ResNet requires cached or downloadable ImageNet backbone weights. |
| Save architecture, seeds, input size, optimizer, learning rate, batch size, epochs, geometry and decision thresholds | Done | Architectures and constants in code. Both settings files record seed 42, Adam, learning rate 0.001 and batch 100. Lane 48×48, 40 epochs, kept 19. Object 64×64, ResNet 128×128, 50 epochs, kept 12 / 9 / 26 / 10 for dense / CNN / augmented / ResNet. Geometry and thresholds are in JSON and scripts. |
| Machine-readable predictions, metric summaries, learning curves and confusion matrices | Substantial evidence | Road and lane CSVs, notebook and README summaries, [lane curves](../road_scene/models_lane/learning_curves.json), [object curves](../road_scene/models_pedestrian/learning_curves.json) and [figures](../report/figures/). Curve lengths and best epochs match settings. Add missing sign scores and integrated examples. |
| Annotated test examples, at least six spanning easy, difficult and failed cases, including at least three difficult or failed | **Done** | [Six lane comparisons](../road_scene/lane_examples/) cross-checked with saved scores. 067 easy, 040 improved, 002 difficult, 074 / 091 / 071 failed with CNN. README explains each. Include these in the package. Six combined scenes are not explicitly required. |
| Final 6–10 page report explaining the project, results, contributions and AI use | **Incomplete** | [Report source](../report/report.tex) has a substantive object section. Names, date, abstract, introduction, data, lanes, signs, integration, discussion, contributions, AI and references remain placeholders. No finished report found. Verify the final page count. |
| Demonstration of working system | Verify | CLI exists. No demonstrated full run found here. The brief does not prescribe a recording format. |
| Actual PowerPoint presentation used to present the project, in .pptx format | **Missing** | Cover problem, inputs and outputs, dataset challenges, classical pipeline, CNNs, experiments, results, limitations, team contributions and AI usage. |

## Scope and grading

- **Still images are allowed.** Video is optional. If selected, record each result's frame number, estimate motion with optical flow, draw and export motion arrows, compare tracks against manual labels, and explain camera motion and tracking failures.
- **Optional extensions.** Automatic box detection exists in [auto_boxes.py](../road_scene/auto_boxes.py). A Hough comparison is optional. Extra classes and ResNet are extensions. The brief sets no minimum model score or required CNN improvement.
- **Suggested weights** are 35% CNN implementation and evaluation, 35% classical vision and geometry, 20% integration and controlled experiments, and 10% reproducibility, report and presentation. The brief prioritizes required steps and comparisons over extensions.
