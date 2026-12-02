"""Prediction workflows for YOLO segmentation models.

This module keeps inference, rendering, and file-system orchestration separate:
``predict_image`` produces an in-memory result and overlay, while folder and
video functions are responsible only for their respective I/O workflows.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import TypeAlias

import numpy as np
import cv2
from numpy.typing import NDArray
from ultralytics import YOLO
from ultralytics.engine.results import Results

from visualization import draw_prediction, extract_predictions, save_prediction


ImageArray: TypeAlias = NDArray[np.generic]
SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".heic"})


def load_model(model_path: str | Path) -> YOLO:
    """Load a YOLO model from ``model_path``."""
    return YOLO(str(model_path))


def _predict_result(
    model: YOLO,
    source: str | Path | ImageArray,
    conf: float,
) -> Results:
    """Run YOLO inference and return the first result for one image source.

    ``source`` also accepts an OpenCV frame, keeping this inference boundary
    reusable by a future camera workflow.
    """
    prediction_source = str(source) if isinstance(source, Path) else source
    results = model.predict(prediction_source, conf=conf)
    return results[0]


def predict_image(
    model: YOLO,
    source: str | Path | ImageArray,
    conf: float = 0.35,
    draw_masks: bool = True,
    draw_contours: bool = False,
) -> tuple[Results, ImageArray]:
    """Run inference and render a segmentation overlay for one image or frame.

    Args:
        model: Loaded Ultralytics YOLO model.
        source: Path to an image or a BGR OpenCV frame.
        conf: Minimum prediction confidence.
        draw_masks: Whether to fill segmentation polygons.
        draw_contours: Whether to draw polygon edges.

    Returns:
        The Ultralytics result and its OpenCV overlay. This function does not
        write any files.
    """
    result = _predict_result(model, source, conf)
    overlay = draw_prediction(
        image=result.orig_img,
        result=result,
        draw_masks=draw_masks,
        draw_contours=draw_contours,
    )
    return result, overlay


def save_predictions_json(
    predictions: list[dict],
    image_name: str,
    output_path: str | Path,
) -> str:
    """Save per-image detection metadata as a JSON file.

    Args:
        predictions: List of detection dictionaries from
            :func:`visualization.extract_predictions`.
        image_name: Base name of the source image (without extension).
        output_path: Destination ``.json`` file path.

    Returns:
        Absolute path to the saved JSON file.
    """
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "imagen": image_name,
        "total_detecciones": len(predictions),
        "detecciones": predictions,
    }
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(path)


def save_folder_summary_csv(
    all_predictions: dict[str, list[dict]],
    output_folder: str | Path,
) -> str:
    """Generate a ``resumen.csv`` summarising detections across all images.

    Columns: ``imagen``, ``clase``, ``cantidad``, ``confianza_promedio``,
    ``confianza_min``, ``confianza_max``.

    Args:
        all_predictions: Mapping of image name → detection list.
        output_folder: Destination folder (``resumen.csv`` is created inside).

    Returns:
        Absolute path to the saved CSV file.
    """
    path = Path(output_folder).expanduser().resolve() / "resumen.csv"
    path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for image_name, detections in all_predictions.items():
        by_class: dict[str, list[float]] = defaultdict(list)
        for det in detections:
            by_class[det["class_name"]].append(det["confidence"])

        for class_name, confs in sorted(by_class.items()):
            rows.append({
                "imagen": image_name,
                "clase": class_name,
                "cantidad": len(confs),
                "confianza_promedio": round(sum(confs) / len(confs), 4),
                "confianza_min": round(min(confs), 4),
                "confianza_max": round(max(confs), 4),
            })

    fieldnames = [
        "imagen", "clase", "cantidad",
        "confianza_promedio", "confianza_min", "confianza_max",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return str(path)


def predict_folder(
    model: YOLO,
    input_folder: str | Path,
    output_folder: str | Path,
    conf: float = 0.5,
    draw_masks: bool = True,
    draw_contours: bool = False,
) -> list[Results]:
    """Predict every supported image in a folder and save overlay + metadata.

    For each image, this function saves:
    * An overlay PNG with segmentation masks.
    * A JSON file with per-detection class, confidence, and polygon area.

    After processing all images, a ``resumen.csv`` summary is written to the
    output folder so models can be compared quantitatively.

    Args:
        model: Loaded Ultralytics YOLO model.
        input_folder: Folder containing source images.
        output_folder: Destination folder for overlay PNG files.
        conf: Minimum prediction confidence.
        draw_masks: Whether to fill segmentation polygons.
        draw_contours: Whether to draw polygon edges.

    Returns:
        Results in the same deterministic order as the processed image paths.
    """
    input_path = Path(input_folder)
    output_path = Path(output_folder)
    results: list[Results] = []
    all_predictions: dict[str, list[dict]] = {}

    for image_path in sorted(input_path.iterdir()):
        if image_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            continue

        result, overlay = predict_image(
            model=model,
            source=image_path,
            conf=conf,
            draw_masks=draw_masks,
            draw_contours=draw_contours,
        )

        stem = image_path.stem
        save_prediction(overlay, output_path / f"{stem}_overlay.png")

        predictions = extract_predictions(result)
        save_predictions_json(predictions, stem, output_path / f"{stem}_overlay.json")
        all_predictions[stem] = predictions

        results.append(result)

    if all_predictions:
        save_folder_summary_csv(all_predictions, output_path)

    return results


def predict_video(
    model: YOLO,
    video_path: str | Path,
    output_path: str | Path,
    conf: float = 0.5,
    draw_masks: bool = True,
    draw_contours: bool = False,
) -> str:
    """Predict every frame in a video and save a rendered output video.

    Each frame is processed through :func:`predict_image`, so model inference
    and overlay generation stay in one reusable place.

    Args:
        model: Loaded Ultralytics YOLO model.
        video_path: Path to the input video.
        output_path: Destination path for the rendered video.
        conf: Minimum prediction confidence.
        draw_masks: Whether to fill segmentation polygons.
        draw_contours: Whether to draw polygon edges.

    Returns:
        Absolute path to the saved video.

    Raises:
        ValueError: If the input video cannot provide a valid frame rate.
        OSError: If the input or output video cannot be opened.
    """
    source_path = Path(video_path)
    destination_path = Path(output_path).expanduser().resolve()
    destination_path.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        raise OSError(f"Could not open input video '{source_path}'.")

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Input video '{source_path}' has no valid frame rate.")

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise OSError(f"Could not determine frame size for '{source_path}'.")

        writer = cv2.VideoWriter(
            str(destination_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise OSError(f"Could not open output video '{destination_path}'.")

        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break

                _, overlay = predict_image(
                    model=model,
                    source=frame,
                    conf=conf,
                    draw_masks=draw_masks,
                    draw_contours=draw_contours,
                )
                writer.write(overlay)
        finally:
            writer.release()
    finally:
        capture.release()

    return str(destination_path)
