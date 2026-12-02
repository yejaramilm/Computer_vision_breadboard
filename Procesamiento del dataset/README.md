# Merge Component Legs into COCO Electronic Components

This project preprocesses a Roboflow COCO Instance Segmentation dataset so that visible metallic `Component Leg` masks are merged into their parent electronic components.

The goal is to stop detecting `Component Leg` as an independent object while making component bounding boxes include both the body and all visible terminals. This is useful before converting the dataset to YOLO11 Object Detection, because the final object-detection boxes will include the area needed by later classical computer-vision terminal-localization algorithms.

## Supported Dataset Structure

```text
dataset/
  train/
    _annotations.coco.json
    image1.jpg
  valid/
    _annotations.coco.json
  test/
    _annotations.coco.json
```

The program automatically processes `train`, `valid`, and `test` when those folders exist.

## Classes

`Component Leg` instances are merged only into:

- `Resistor`
- `Capacitor`
- `Diode`
- `LED`

These classes are never modified:

- `Breadboard`
- `IC`
- `Jumper`

All `Component Leg` annotations are removed from the final annotation list. Unassigned legs are counted as ignored and are not merged into any component.

## Algorithm Overview

For each image:

1. Convert target component segmentations and `Component Leg` segmentations to binary masks.
2. Dilate only the component masks by `dilation_pixels`.
3. Compute the pixel intersection between each leg mask and each dilated component mask.
4. Assign each leg to the component with the largest intersection area.
5. Reject assignments whose intersection is below `minimum_intersection_area`.
6. Merge assigned leg masks into the original, non-dilated component mask.
7. Recompute the component `segmentation`, `bbox`, and `area`.
8. Remove `Component Leg` annotations from the output COCO annotations.
9. Preserve images, image ids, annotation ids, category ids, categories, metadata, licenses, and dataset information whenever possible.

## Why Dilation Is Necessary

In real annotations, a metallic leg can be slightly separated from the component body because of shadows, gaps, imperfect polygons, or labeling style. Dilation creates a small search band around the component body so nearby terminal masks can still be associated with the correct component.

Only the component mask is dilated for association. The final merged mask uses the original component mask plus the original leg masks, so the saved segmentation does not contain artificial dilation pixels.

## Intersection Strategy

The association score is:

```text
intersection_area = count_nonzero(dilated_component_mask AND leg_mask)
```

If multiple components intersect the same leg, the leg is assigned to the component with the largest intersection area. A leg can belong to only one component.

## Installation

Use Python 3.11 or newer.

```bash
pip install -r requirements.txt
```

## Usage

From the project root:

```bash
python main.py --input dataset --output merged_dataset
```

With debug visualizations:

```bash
python main.py --input dataset --output merged_dataset --debug
```

With parameter overrides:

```bash
python main.py \
  --input dataset \
  --output merged_dataset \
  --dilation-pixels 7 \
  --minimum-intersection-area 3
```

With a JSON config file:

```bash
python main.py --input dataset --output merged_dataset --config config.json
```

## Configuration

Default `config.json`:

```json
{
  "dilation_pixels": 5,
  "minimum_intersection_area": 1.0,
  "output_folder": null,
  "debug_mode": false
}
```

Important parameters:

- `dilation_pixels`: radius used to dilate component masks for association.
- `minimum_intersection_area`: minimum overlap in pixels needed to assign a leg.
- `output_folder`: optional output path when using config files. The CLI `--output` value takes precedence.
- `debug_mode`: enables debug overlays.

CLI flags override values from `config.json`.

## Output Format

The output preserves the split structure:

```text
merged_dataset/
  train/
    _annotations.coco.json
    image1.jpg
  valid/
    _annotations.coco.json
  test/
    _annotations.coco.json
```

Images are copied unchanged. COCO annotations remain valid Instance Segmentation annotations and can be imported back into Roboflow or converted to YOLO11 Object Detection.

## Debug Visualizations

When `--debug` is enabled, overlays are saved under:

```text
merged_dataset/debug/
```

Overlay colors:

- Green: original target component masks
- Yellow: original `Component Leg` masks
- Blue: final merged component masks
- Red: final bounding boxes

## Validation Summary

At the end, the logger reports:

- images processed
- components processed
- merged legs
- ignored legs
- execution time

## Project Structure

```text
merge_component_legs/
  main.py
  coco_loader.py
  component_merger.py
  geometry.py
  config.py
  visualization.py
  utils.py
requirements.txt
config.json
README.md
main.py
```

## Limitations

- The association is geometric. It does not use semantic direction, electrical connectivity, or component-specific topology.
- If two components are extremely close and a leg intersects both dilated masks, the largest-intersection rule decides the owner.
- Very small or malformed masks may be skipped if they cannot produce valid COCO polygons.
- COCO categories are preserved, including the `Component Leg` category, but its annotations are removed.

## Future Improvements

- Add per-class dilation values.
- Add maximum center-distance or IoU thresholds.
- Add optional removal of empty categories after preprocessing.
- Add unit tests with synthetic masks.
- Add multiprocessing for very large datasets.

