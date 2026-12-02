"""Convert merged COCO instance-segmentation annotations to YOLO segmentation.

The input is expected to be a Roboflow-style COCO dataset with split folders:

    input/
      train/_annotations.coco.json
      valid/_annotations.coco.json
      test/_annotations.coco.json

The output uses Ultralytics YOLO segmentation layout:

    output/
      images/train/*.jpg
      labels/train/*.txt
      data.yaml
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_SPLITS = ("train", "valid", "test")
SPLIT_ALIASES = {"valid": "val"}
ANNOTATION_FILENAME = "_annotations.coco.json"
EXCLUDED_CATEGORY_NAMES = {"Component Leg", "Components"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert COCO polygon segmentations to YOLO segmentation labels."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input COCO dataset root.")
    parser.add_argument("--output", required=True, type=Path, help="Output YOLO dataset root.")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(DEFAULT_SPLITS),
        help="Split folders to convert.",
    )
    return parser.parse_args()


def load_coco(annotation_path: Path) -> dict[str, Any]:
    with annotation_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def normalize(value: float, size: int) -> float:
    if size <= 0:
        raise ValueError("Image dimensions must be positive.")
    return min(max(value / size, 0.0), 1.0)


def polygon_to_yolo_values(
    polygon: list[float],
    width: int,
    height: int,
) -> list[float] | None:
    if len(polygon) < 6 or len(polygon) % 2 != 0:
        return None

    values: list[float] = []
    for x, y in zip(polygon[0::2], polygon[1::2]):
        values.append(normalize(float(x), width))
        values.append(normalize(float(y), height))

    unique_points = set(zip(values[0::2], values[1::2]))
    if len(unique_points) < 3:
        return None
    return values


def merge_multi_segment(polygons: list[list[float]]) -> list[float] | None:
    """Join multiple polygons from one COCO object into one YOLO segment.

    YOLO segmentation stores one polygon per object line. COCO can store one
    instance as several disconnected polygons, especially after merging legs
    into a component. The inserted bridge points keep those parts in one object
    instead of duplicating the annotation as several instances.
    """

    segments: list[list[tuple[float, float]]] = []
    for polygon in polygons:
        if len(polygon) < 6 or len(polygon) % 2 != 0:
            continue
        points = [(float(x), float(y)) for x, y in zip(polygon[0::2], polygon[1::2])]
        if len(set(points)) >= 3:
            segments.append(points)

    if not segments:
        return None

    merged = segments[0]
    for segment in segments[1:]:
        best_merged_index = 0
        best_segment_index = 0
        best_distance = float("inf")

        for merged_index, merged_point in enumerate(merged):
            for segment_index, segment_point in enumerate(segment):
                distance = (
                    (merged_point[0] - segment_point[0]) ** 2
                    + (merged_point[1] - segment_point[1]) ** 2
                )
                if distance < best_distance:
                    best_distance = distance
                    best_merged_index = merged_index
                    best_segment_index = segment_index

        bridge_point = merged[best_merged_index]
        rotated_segment = segment[best_segment_index:] + segment[:best_segment_index]
        merged = (
            merged[: best_merged_index + 1]
            + rotated_segment
            + [rotated_segment[0], bridge_point]
            + merged[best_merged_index + 1 :]
        )

    flattened = [value for point in merged for value in point]
    return flattened if len(flattened) >= 6 else None


def annotation_to_yolo_line(
    annotation: dict[str, Any],
    class_id: int,
    width: int,
    height: int,
) -> str | None:
    segmentation = annotation.get("segmentation")
    if not isinstance(segmentation, list):
        return None

    polygons = [polygon for polygon in segmentation if isinstance(polygon, list)]
    polygon = merge_multi_segment(polygons)
    if polygon is None:
        return None

    values = polygon_to_yolo_values(polygon, width, height)
    if values is None:
        return None

    line_values = [str(class_id)] + [f"{value:.6f}" for value in values]
    return " ".join(line_values)


def build_category_mapping(coco: dict[str, Any]) -> tuple[dict[int, int], list[str]]:
    kept_categories = [
        category
        for category in coco.get("categories", [])
        if category.get("name") not in EXCLUDED_CATEGORY_NAMES
    ]
    kept_categories.sort(key=lambda category: int(category["id"]))

    category_id_to_class_id = {
        int(category["id"]): class_id
        for class_id, category in enumerate(kept_categories)
    }
    names = [str(category["name"]) for category in kept_categories]
    return category_id_to_class_id, names


def copy_image(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def convert_split(
    input_root: Path,
    output_root: Path,
    split_name: str,
    category_id_to_class_id: dict[int, int],
) -> tuple[int, int]:
    input_split_dir = input_root / split_name
    annotation_path = input_split_dir / ANNOTATION_FILENAME
    if not annotation_path.exists():
        return 0, 0

    coco = load_coco(annotation_path)
    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in coco.get("annotations", []):
        annotations_by_image[int(annotation["image_id"])].append(annotation)

    output_split_name = SPLIT_ALIASES.get(split_name, split_name)
    images_dir = output_root / "images" / output_split_name
    labels_dir = output_root / "labels" / output_split_name
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    image_count = 0
    label_count = 0
    for image in coco.get("images", []):
        file_name = image.get("file_name")
        if not file_name:
            continue

        source_image = input_split_dir / file_name
        destination_image = images_dir / file_name
        if source_image.exists():
            copy_image(source_image, destination_image)

        width = int(image["width"])
        height = int(image["height"])
        label_lines: list[str] = []
        for annotation in annotations_by_image.get(int(image["id"]), []):
            category_id = int(annotation["category_id"])
            class_id = category_id_to_class_id.get(category_id)
            if class_id is None:
                continue
            line = annotation_to_yolo_line(annotation, class_id, width, height)
            if line is not None:
                label_lines.append(line)

        label_path = labels_dir / f"{Path(file_name).stem}.txt"
        label_path.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
        image_count += 1
        label_count += len(label_lines)

    return image_count, label_count


def write_data_yaml(output_root: Path, names: list[str]) -> None:
    lines = [
        f"path: {output_root.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
    ]
    lines.extend(f"  {index}: {name}" for index, name in enumerate(names))
    (output_root / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    first_annotation_path = None
    for split_name in args.splits:
        candidate = args.input / split_name / ANNOTATION_FILENAME
        if candidate.exists():
            first_annotation_path = candidate
            break
    if first_annotation_path is None:
        raise FileNotFoundError(f"No {ANNOTATION_FILENAME} found under {args.input}")

    category_id_to_class_id, names = build_category_mapping(load_coco(first_annotation_path))
    total_images = 0
    total_labels = 0
    for split_name in args.splits:
        image_count, label_count = convert_split(
            input_root=args.input,
            output_root=args.output,
            split_name=split_name,
            category_id_to_class_id=category_id_to_class_id,
        )
        total_images += image_count
        total_labels += label_count
        print(f"{split_name}: {image_count} images, {label_count} segmentation labels")

    write_data_yaml(args.output.resolve(), names)
    print(f"Done: {total_images} images, {total_labels} segmentation labels")
    print(f"Dataset YAML: {args.output / 'data.yaml'}")


if __name__ == "__main__":
    main()
