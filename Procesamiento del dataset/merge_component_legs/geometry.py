"""Geometry and mask utilities for COCO instance segmentation annotations."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from pycocotools import mask as mask_utils
from shapely.geometry import MultiPolygon, Polygon


def annotation_to_mask(annotation: dict[str, Any], height: int, width: int) -> np.ndarray:
    """Convert a COCO segmentation annotation into a binary mask.

    Args:
        annotation: COCO annotation containing ``segmentation``.
        height: Image height in pixels.
        width: Image width in pixels.

    Returns:
        Binary ``uint8`` mask with values 0 or 1.

    Raises:
        ValueError: If the annotation has no usable segmentation.
    """

    segmentation = annotation.get("segmentation")
    if not segmentation:
        raise ValueError(f"Annotation {annotation.get('id')} has no segmentation.")

    if isinstance(segmentation, list):
        rles = mask_utils.frPyObjects(segmentation, height, width)
        rle = mask_utils.merge(rles)
    elif isinstance(segmentation, dict):
        rle = segmentation
        counts = rle.get("counts")
        if isinstance(counts, list):
            rle = mask_utils.frPyObjects(rle, height, width)
    else:
        raise ValueError(
            f"Unsupported segmentation type for annotation {annotation.get('id')}: "
            f"{type(segmentation)!r}"
        )

    decoded = mask_utils.decode(rle)
    if decoded.ndim == 3:
        decoded = np.any(decoded, axis=2)
    return decoded.astype(np.uint8)


def dilate_mask(mask: np.ndarray, pixels: int) -> np.ndarray:
    """Dilate a binary mask by a configurable number of pixels.

    Args:
        mask: Binary ``uint8`` mask.
        pixels: Dilation radius in pixels. Zero returns a copy of the mask.

    Returns:
        Dilated binary mask.
    """

    if pixels <= 0:
        return mask.copy()
    kernel_size = (pixels * 2) + 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)


def intersection_area(mask_a: np.ndarray, mask_b: np.ndarray) -> int:
    """Compute the pixel intersection area between two binary masks."""

    return int(np.count_nonzero(np.logical_and(mask_a, mask_b)))


def merge_masks(base_mask: np.ndarray, masks_to_add: list[np.ndarray]) -> np.ndarray:
    """Union a base mask with a list of additional masks."""

    merged = base_mask.astype(np.uint8).copy()
    for mask in masks_to_add:
        merged = np.logical_or(merged, mask).astype(np.uint8)
    return merged


def mask_to_coco_segmentation(
    mask: np.ndarray,
    epsilon_factor: float = 0.001,
) -> list[list[float]]:
    """Convert a binary mask to COCO polygon segmentation.

    COCO polygon segmentations are represented as a list of flattened
    ``[x1, y1, x2, y2, ...]`` coordinate arrays. Tiny contours with fewer than
    three points are skipped because they are invalid polygons.

    Args:
        mask: Binary mask.
        epsilon_factor: Relative contour simplification factor.

    Returns:
        List of COCO polygon segmentations.
    """

    mask_u8 = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(
        mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    segmentations: list[list[float]] = []
    for contour in contours:
        if len(contour) < 3:
            continue

        if epsilon_factor > 0:
            perimeter = cv2.arcLength(contour, closed=True)
            contour = cv2.approxPolyDP(
                contour, epsilon=epsilon_factor * perimeter, closed=True
            )

        if len(contour) < 3:
            continue

        flattened = contour.reshape(-1, 2).astype(float).flatten().tolist()
        if len(flattened) >= 6:
            segmentations.extend(_repair_polygon(flattened))

    return segmentations


def _repair_polygon(flattened_polygon: list[float]) -> list[list[float]]:
    """Validate and repair a flattened COCO polygon with Shapely.

    OpenCV contours can occasionally produce self-touching polygons after mask
    union operations. Shapely's ``buffer(0)`` is a standard geometry repair
    operation that converts many of these into valid polygon or multipolygon
    geometries.
    """

    points = list(zip(flattened_polygon[0::2], flattened_polygon[1::2]))
    if len(points) < 3:
        return []

    polygon = Polygon(points)
    if not polygon.is_valid:
        polygon = polygon.buffer(0)

    if polygon.is_empty:
        return []

    polygons: list[Polygon]
    if isinstance(polygon, Polygon):
        polygons = [polygon]
    elif isinstance(polygon, MultiPolygon):
        polygons = list(polygon.geoms)
    else:
        return []

    repaired: list[list[float]] = []
    for item in polygons:
        if item.area <= 0:
            continue
        coords = list(item.exterior.coords)
        if len(coords) < 4:
            continue
        if coords[0] == coords[-1]:
            coords = coords[:-1]
        flattened = [float(value) for point in coords for value in point]
        if len(flattened) >= 6:
            repaired.append(flattened)
    return repaired


def mask_to_bbox(mask: np.ndarray) -> list[float]:
    """Compute a COCO bbox ``[x, y, width, height]`` from a binary mask."""

    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return [0.0, 0.0, 0.0, 0.0]

    x_min = int(xs.min())
    y_min = int(ys.min())
    x_max = int(xs.max())
    y_max = int(ys.max())
    return [
        float(x_min),
        float(y_min),
        float(x_max - x_min + 1),
        float(y_max - y_min + 1),
    ]


def mask_to_area(mask: np.ndarray) -> float:
    """Compute COCO-compatible area from a binary mask."""

    encoded = mask_utils.encode(np.asfortranarray((mask > 0).astype(np.uint8)))
    return float(mask_utils.area(encoded))


def rebuild_annotation_geometry(
    annotation: dict[str, Any],
    mask: np.ndarray,
    epsilon_factor: float,
) -> dict[str, Any] | None:
    """Return an annotation copy with segmentation, bbox, and area recomputed.

    Args:
        annotation: Original COCO annotation.
        mask: Final binary mask.
        epsilon_factor: Relative contour simplification factor.

    Returns:
        Updated annotation, or ``None`` when the final mask cannot produce a
        valid polygon.
    """

    segmentation = mask_to_coco_segmentation(mask, epsilon_factor)
    if not segmentation:
        return None

    updated = dict(annotation)
    updated["segmentation"] = segmentation
    updated["bbox"] = mask_to_bbox(mask)
    updated["area"] = mask_to_area(mask)
    updated["iscrowd"] = int(updated.get("iscrowd", 0))
    return updated
