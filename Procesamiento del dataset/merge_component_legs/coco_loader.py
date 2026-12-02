"""COCO dataset loading, validation, image copying, and saving."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from tqdm import tqdm

from merge_component_legs.config import MergerConfig
from merge_component_legs.utils import copy_image_file, ensure_directory


class CocoDatasetIO:
    """Read and write Roboflow-style COCO split directories."""

    def __init__(self, config: MergerConfig, logger: logging.Logger) -> None:
        """Initialize the dataset IO helper."""

        self.config = config
        self.logger = logger

    def load_annotations(self, annotation_path: Path) -> dict[str, Any]:
        """Load a COCO JSON annotation file.

        Args:
            annotation_path: Path to ``_annotations.coco.json``.

        Returns:
            Parsed COCO dictionary.

        Raises:
            FileNotFoundError: If the annotation file does not exist.
            ValueError: If required COCO top-level keys are missing.
        """

        if not annotation_path.exists():
            raise FileNotFoundError(f"Annotation file not found: {annotation_path}")

        self.logger.info("Loading annotations: %s", annotation_path)
        with annotation_path.open("r", encoding="utf-8") as file:
            coco = json.load(file)

        required_keys = {"images", "annotations", "categories"}
        missing = required_keys.difference(coco.keys())
        if missing:
            raise ValueError(
                f"Invalid COCO file {annotation_path}; missing keys: {sorted(missing)}"
            )
        return coco

    def save_annotations(self, coco: dict[str, Any], output_path: Path) -> None:
        """Save a COCO JSON annotation file."""

        ensure_directory(output_path.parent)
        self.logger.info("Saving annotations: %s", output_path)
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(coco, file, ensure_ascii=False, indent=2)

    def copy_split_images(
        self,
        coco: dict[str, Any],
        input_split_dir: Path,
        output_split_dir: Path,
    ) -> None:
        """Copy all image files referenced by a COCO split.

        Args:
            coco: COCO annotation dictionary.
            input_split_dir: Source split directory.
            output_split_dir: Destination split directory.
        """

        ensure_directory(output_split_dir)
        for image in tqdm(coco["images"], desc=f"Copying {input_split_dir.name}"):
            file_name = image.get("file_name")
            if not file_name:
                self.logger.warning("Skipping image entry without file_name: %s", image)
                continue

            source = input_split_dir / file_name
            destination = output_split_dir / file_name
            if not source.exists():
                self.logger.warning("Referenced image is missing: %s", source)
                continue

            copy_image_file(source, destination)

