"""Debug visualization helpers for component-leg merging."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from merge_component_legs.component_merger import ImageMergeResult
from merge_component_legs.utils import ensure_directory


class DebugVisualizer:
    """Create overlay images to inspect merge quality."""

    def __init__(self, output_root: Path, logger: logging.Logger) -> None:
        """Initialize the visualizer.

        Args:
            output_root: Root output dataset directory.
            logger: Project logger.
        """

        self.output_root = output_root
        self.logger = logger

    def save_image_debug(
        self,
        image_path: Path,
        split_name: str,
        image_file_name: str,
        result: ImageMergeResult,
    ) -> None:
        """Save one debug overlay image.

        Overlay colors:
            Green: original target component masks.
            Yellow: original Component Leg masks.
            Blue: final merged masks.
            Red: final bounding boxes.
        """

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            self.logger.warning("Could not read image for debug visualization: %s", image_path)
            return

        overlay = image.copy()
        self._paint_masks(overlay, result.original_components, (0, 255, 0))
        self._paint_masks(overlay, result.original_legs, (0, 255, 255))
        self._paint_masks(overlay, result.merged_components, (255, 0, 0))
        blended = cv2.addWeighted(overlay, 0.45, image, 0.55, 0)

        for component in result.merged_components:
            x, y, width, height = component.annotation.get("bbox", [0, 0, 0, 0])
            pt1 = (int(round(x)), int(round(y)))
            pt2 = (int(round(x + width)), int(round(y + height)))
            cv2.rectangle(blended, pt1, pt2, (0, 0, 255), thickness=2)

        safe_name = image_file_name.replace("/", "_").replace("\\", "_")
        output_dir = self.output_root / "debug" / split_name
        ensure_directory(output_dir)
        output_path = output_dir / safe_name
        cv2.imwrite(str(output_path), blended)

    @staticmethod
    def _paint_masks(
        image: np.ndarray,
        masked_annotations: list,
        color: tuple[int, int, int],
    ) -> None:
        """Paint binary masks onto an image in-place."""

        for masked in masked_annotations:
            image[masked.mask > 0] = color

