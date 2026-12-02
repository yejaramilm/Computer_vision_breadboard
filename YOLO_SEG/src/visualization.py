"""Utilities to render Ultralytics segmentation masks on an OpenCV image.

The module deliberately operates on an Ultralytics ``Results`` object.  It does
not add bounding boxes, labels, or any other annotation that could change the
visual appearance needed by later image-processing stages.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence
import zlib

import cv2
import numpy as np
from numpy.typing import NDArray


Color = tuple[int, int, int]
ImageArray = NDArray[np.generic]
_BREADBOARD_CLASS = "breadboard"


def draw_prediction(
    image: ImageArray,
    result: object,
    draw_masks: bool = True,
    draw_contours: bool = False,
    alpha: float = 0.9,
    class_colors: Mapping[str, Sequence[int]] | None = None,
) -> ImageArray:
    """Draw component masks from one Ultralytics result over an image.

    Bounding boxes, labels, confidences, and IDs are intentionally omitted.
    Instances named ``Breadboard`` are skipped because the original photograph
    already contains the board.

    Args:
        image: Original OpenCV image, normally a BGR ``numpy.ndarray``.
        result: A single Ultralytics ``Results`` object (usually ``results[0]``).
        draw_masks: Whether to fill each component segmentation polygon.
        draw_contours: Whether to draw only the polygon edges in addition to
            optional mask fills.
        alpha: Mask opacity from 0.0 (transparent) to 1.0 (opaque).
        class_colors: Optional class-name-to-BGR-color mapping. Missing classes
            receive a deterministic generated color.

    Returns:
        A copy of ``image`` with the requested annotations.

    Raises:
        TypeError: If ``image`` is not a NumPy array.
        ValueError: If the image is invalid or ``alpha`` is outside [0, 1].
    """
    _validate_image(image)
    _validate_alpha(alpha)

    output = image.copy()
    masks = getattr(result, "masks", None)
    boxes = getattr(result, "boxes", None)
    if masks is None or boxes is None:
        return output

    polygons = getattr(masks, "xy", None)
    classes = getattr(boxes, "cls", None)
    names = getattr(result, "names", {})
    if polygons is None or classes is None:
        return output

    class_ids = _to_class_ids(classes)
    for polygon, class_id in zip(polygons, class_ids):
        class_name = _class_name(names, class_id)
        if class_name.casefold() == _BREADBOARD_CLASS:
            continue

        points = _polygon_to_points(polygon)
        if points is None:
            continue

        color = _get_class_color(class_name, class_colors)
        if draw_masks:
            _blend_polygon(output, points, color, alpha)
        if draw_contours:
            cv2.polylines(output, [points], isClosed=True, color=color, thickness=1)

    return output


def extract_predictions(result: object) -> list[dict]:
    """Extract per-detection metadata from one Ultralytics ``Results`` object.

    Each detection produces a dictionary with:

    * ``class_id`` – numeric class index.
    * ``class_name`` – human-readable class label.
    * ``confidence`` – prediction confidence (0–1).
    * ``polygon_area`` – area of the segmentation polygon in pixels.

    Detections whose class name matches ``Breadboard`` (case-insensitive) are
    excluded, consistent with :func:`draw_prediction`.

    Args:
        result: A single Ultralytics ``Results`` object.

    Returns:
        A list of dictionaries, one per kept detection.
    """
    masks = getattr(result, "masks", None)
    boxes = getattr(result, "boxes", None)
    if masks is None or boxes is None:
        return []

    polygons = getattr(masks, "xy", None)
    classes = getattr(boxes, "cls", None)
    confidences = getattr(boxes, "conf", None)
    names = getattr(result, "names", {})
    if polygons is None or classes is None or confidences is None:
        return []

    class_ids = _to_class_ids(classes)
    conf_values = (
        confidences.detach().cpu().numpy()
        if hasattr(confidences, "detach")
        else np.asarray(confidences)
    )
    conf_list = [float(c) for c in np.asarray(conf_values).reshape(-1)]

    detections: list[dict] = []
    for polygon, class_id, conf in zip(polygons, class_ids, conf_list):
        class_name = _class_name(names, class_id)
        if class_name.casefold() == _BREADBOARD_CLASS:
            continue

        points = np.asarray(polygon, dtype=np.float32)
        if points.ndim == 2 and points.shape[0] >= 3:
            area = float(cv2.contourArea(points.astype(np.int32)))
        else:
            area = 0.0

        detections.append({
            "class_id": class_id,
            "class_name": class_name,
            "confidence": round(conf, 4),
            "polygon_area": round(area, 1),
        })

    return detections


def save_prediction(image: ImageArray, output_path: str | Path) -> str:
    """Save a rendered prediction image and return its absolute path.

    Args:
        image: OpenCV image to save.
        output_path: Destination file path. Its parent folders are created.

    Returns:
        Absolute path to the saved image.

    Raises:
        TypeError: If ``image`` is not a NumPy array.
        ValueError: If ``image`` is empty or no output filename is supplied.
        OSError: If OpenCV cannot write the image.
    """
    _validate_image(image)
    path = Path(output_path).expanduser().resolve()
    if not path.name or not path.suffix:
        raise ValueError("output_path must include a filename with an image extension.")

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        saved = cv2.imwrite(str(path), image)
    except cv2.error as error:
        raise OSError(f"Could not save prediction image to '{path}'.") from error
    if not saved:
        raise OSError(f"Could not save prediction image to '{path}'.")
    return str(path)


def _blend_polygon(image: ImageArray, points: NDArray[np.int32], color: Color, alpha: float) -> None:
    """Blend one filled polygon in place while leaving pixels outside intact."""
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [points], color=255)
    colored = np.empty_like(image)
    colored[...] = color
    blended = cv2.addWeighted(image, 1.0 - alpha, colored, alpha, 0.0)
    image[mask > 0] = blended[mask > 0]


def _polygon_to_points(polygon: object) -> NDArray[np.int32] | None:
    """Convert one Ultralytics ``masks.xy`` polygon to OpenCV point format."""
    points = np.asarray(polygon, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
        return None
    return np.rint(points).astype(np.int32).reshape((-1, 1, 2))


def _to_class_ids(classes: object) -> list[int]:
    """Extract class IDs from an Ultralytics tensor without changing result data."""
    values = classes.detach().cpu().numpy() if hasattr(classes, "detach") else np.asarray(classes)
    return [int(class_id) for class_id in np.asarray(values).reshape(-1)]


def _class_name(names: object, class_id: int) -> str:
    """Resolve a class ID using the standard Ultralytics ``result.names`` mapping."""
    if isinstance(names, Mapping):
        return str(names.get(class_id, class_id))
    if isinstance(names, Sequence) and not isinstance(names, str) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def _get_class_color(
    class_name: str, class_colors: Mapping[str, Sequence[int]] | None,
) -> Color:
    """Return a validated custom color or a stable BGR color for a class."""
    if class_colors is not None and class_name in class_colors:
        color = tuple(class_colors[class_name])
        if len(color) != 3 or any(not isinstance(channel, (int, np.integer)) for channel in color):
            raise ValueError(f"Color for '{class_name}' must contain three integer BGR values.")
        if any(channel < 0 or channel > 255 for channel in color):
            raise ValueError(f"Color channels for '{class_name}' must be between 0 and 255.")
        return color  # type: ignore[return-value]

    hue = zlib.crc32(class_name.encode("utf-8")) % 180
    hsv = np.uint8([[[hue, 200, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _validate_image(image: object) -> None:
    """Validate a non-empty OpenCV image."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a numpy.ndarray.")
    if image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a non-empty BGR numpy.ndarray with three channels.")


def _validate_alpha(alpha: float) -> None:
    """Validate opacity before any image modifications are made."""
    if not isinstance(alpha, (int, float)) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be a number between 0.0 and 1.0.")
