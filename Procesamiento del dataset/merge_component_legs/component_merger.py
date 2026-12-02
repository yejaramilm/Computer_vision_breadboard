"""Core algorithm for merging Component Leg instances into target components."""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from tqdm import tqdm

from merge_component_legs.config import MergerConfig
from merge_component_legs.geometry import (
    annotation_to_mask,
    dilate_mask,
    intersection_area,
    merge_masks,
    rebuild_annotation_geometry,
)
from merge_component_legs.utils import ProcessingSummary


@dataclass
class MaskedAnnotation:
    """Annotation enriched with its binary mask."""

    annotation: dict[str, Any]
    mask: np.ndarray
    dilated_mask: np.ndarray | None = None

    @property
    def annotation_id(self) -> int:
        """Return the COCO annotation id."""

        return int(self.annotation["id"])


@dataclass
class ImageMergeResult:
    """Merge result for a single image."""

    annotations: list[dict[str, Any]]
    original_components: list[MaskedAnnotation] = field(default_factory=list)
    original_legs: list[MaskedAnnotation] = field(default_factory=list)
    merged_components: list[MaskedAnnotation] = field(default_factory=list)
    assigned_leg_ids: set[int] = field(default_factory=set)
    merged_legs: int = 0
    ignored_legs: int = 0
    components_processed: int = 0


class ComponentLegMerger:
    """Merge visible Component Leg masks into electronic components."""

    def __init__(self, config: MergerConfig, logger: logging.Logger) -> None:
        """Initialize the merger.

        Args:
            config: Runtime configuration.
            logger: Project logger.
        """

        self.config = config
        self.logger = logger

    def process_coco(
        self,
        coco: dict[str, Any],
        image_result_callback: Callable[[dict[str, Any], ImageMergeResult], None] | None = None,
    ) -> tuple[dict[str, Any], ProcessingSummary]:
        """Process an entire COCO annotation dictionary.

        Args:
            coco: Input COCO dataset.

        Returns:
            Tuple containing the transformed COCO dictionary and summary.
        """

        category_id_to_name = {
            int(category["id"]): str(category["name"])
            for category in coco.get("categories", [])
        }
        self._validate_categories(category_id_to_name)

        annotations_by_image = self._group_annotations_by_image(coco["annotations"])
        output_annotations: list[dict[str, Any]] = []
        summary = ProcessingSummary(split_files_processed=1)

        for image in tqdm(coco["images"], desc="Merging masks"):
            image_id = image["id"]
            image_annotations = annotations_by_image.get(image_id, [])
            result = self.process_image(
                image=image,
                annotations=image_annotations,
                category_id_to_name=category_id_to_name,
            )
            if image_result_callback is not None:
                image_result_callback(image, result)
            output_annotations.extend(result.annotations)
            summary.images_processed += 1
            summary.components_processed += result.components_processed
            summary.merged_legs += result.merged_legs
            summary.ignored_legs += result.ignored_legs

        output_coco = dict(coco)
        output_coco["annotations"] = output_annotations
        return output_coco, summary

    def process_image(
        self,
        image: dict[str, Any],
        annotations: list[dict[str, Any]],
        category_id_to_name: dict[int, str],
    ) -> ImageMergeResult:
        """Process all annotations for one image."""

        height = int(image["height"])
        width = int(image["width"])
        image_id = image["id"]
        self.logger.debug("Processing image id=%s file=%s", image_id, image.get("file_name"))

        target_components: list[MaskedAnnotation] = []
        component_legs: list[MaskedAnnotation] = []
        passthrough_annotations: list[dict[str, Any]] = []

        for annotation in annotations:
            category_name = category_id_to_name.get(int(annotation["category_id"]))
            if category_name == self.config.leg_category_name:
                masked = self._safe_mask_annotation(annotation, height, width)
                if masked is not None:
                    component_legs.append(masked)
                else:
                    self.logger.warning(
                        "Dropping unreadable Component Leg annotation id=%s",
                        annotation.get("id"),
                    )
                continue

            if category_name in self.config.target_category_names:
                masked = self._safe_mask_annotation(annotation, height, width)
                if masked is not None:
                    masked.dilated_mask = dilate_mask(masked.mask, self.config.dilation_pixels)
                    target_components.append(masked)
                else:
                    self.logger.warning(
                        "Keeping unreadable component annotation id=%s unchanged",
                        annotation.get("id"),
                    )
                    passthrough_annotations.append(annotation)
                continue

            passthrough_annotations.append(annotation)

        assignments = self._assign_legs_to_components(target_components, component_legs)
        assigned_leg_ids = set(assignments.keys())
        ignored_legs = len(component_legs) - len(assigned_leg_ids)
        if ignored_legs:
            self.logger.debug("Image id=%s ignored legs=%s", image_id, ignored_legs)

        rebuilt_components: list[dict[str, Any]] = []
        merged_component_visuals: list[MaskedAnnotation] = []
        assigned_masks_by_component = self._collect_assigned_masks(
            target_components, component_legs, assignments
        )

        for component in target_components:
            leg_masks = assigned_masks_by_component.get(component.annotation_id, [])
            final_mask = merge_masks(component.mask, leg_masks) if leg_masks else component.mask
            updated = rebuild_annotation_geometry(
                annotation=component.annotation,
                mask=final_mask,
                epsilon_factor=self.config.contour_epsilon_factor,
            )
            if updated is None:
                self.logger.warning(
                    "Component annotation id=%s produced no valid polygon; keeping original.",
                    component.annotation_id,
                )
                rebuilt_components.append(component.annotation)
                continue

            rebuilt_components.append(updated)
            merged_component_visuals.append(MaskedAnnotation(updated, final_mask))

        output_annotations = passthrough_annotations + rebuilt_components
        output_annotations.sort(key=lambda item: int(item.get("id", 0)))

        return ImageMergeResult(
            annotations=output_annotations,
            original_components=target_components,
            original_legs=component_legs,
            merged_components=merged_component_visuals,
            assigned_leg_ids=assigned_leg_ids,
            merged_legs=len(assigned_leg_ids),
            ignored_legs=ignored_legs,
            components_processed=len(target_components),
        )

    def _assign_legs_to_components(
        self,
        components: list[MaskedAnnotation],
        legs: list[MaskedAnnotation],
    ) -> dict[int, int]:
        """Assign each leg to the component with the largest valid overlap.

        Returns:
            Mapping from leg annotation id to component annotation id.
        """

        assignments: dict[int, int] = {}
        for leg in legs:
            best_component_id: int | None = None
            best_area = 0

            for component in components:
                if component.dilated_mask is None:
                    continue
                area = intersection_area(component.dilated_mask, leg.mask)
                if area > best_area:
                    best_area = area
                    best_component_id = component.annotation_id

            if (
                best_component_id is not None
                and best_area >= self.config.minimum_intersection_area
            ):
                assignments[leg.annotation_id] = best_component_id
                self.logger.debug(
                    "Leg id=%s assigned to component id=%s intersection=%s",
                    leg.annotation_id,
                    best_component_id,
                    best_area,
                )
            else:
                self.logger.debug(
                    "Leg id=%s skipped; best intersection=%s",
                    leg.annotation_id,
                    best_area,
                )

        return assignments

    def _collect_assigned_masks(
        self,
        components: list[MaskedAnnotation],
        legs: list[MaskedAnnotation],
        assignments: dict[int, int],
    ) -> dict[int, list[np.ndarray]]:
        """Collect assigned leg masks by component id."""

        component_ids = {component.annotation_id for component in components}
        masks_by_component: dict[int, list[np.ndarray]] = {
            component_id: [] for component_id in component_ids
        }
        legs_by_id = {leg.annotation_id: leg for leg in legs}

        for leg_id, component_id in assignments.items():
            leg = legs_by_id.get(leg_id)
            if leg is None:
                continue
            masks_by_component.setdefault(component_id, []).append(leg.mask)

        return masks_by_component

    def _safe_mask_annotation(
        self,
        annotation: dict[str, Any],
        height: int,
        width: int,
    ) -> MaskedAnnotation | None:
        """Convert an annotation to a mask while handling invalid data."""

        try:
            mask = annotation_to_mask(annotation, height, width)
        except (ValueError, TypeError, KeyError) as exc:
            self.logger.warning(
                "Could not decode annotation id=%s: %s",
                annotation.get("id"),
                exc,
            )
            return None

        if not np.any(mask):
            self.logger.warning("Annotation id=%s decoded to an empty mask.", annotation.get("id"))
            return None
        return MaskedAnnotation(annotation=annotation, mask=mask)

    def _validate_categories(self, category_id_to_name: dict[int, str]) -> None:
        """Log category availability and fail on missing required leg category."""

        category_names = set(category_id_to_name.values())
        if self.config.leg_category_name not in category_names:
            raise ValueError(
                f"Required category '{self.config.leg_category_name}' was not found."
            )

        missing_targets = self.config.target_category_names.difference(category_names)
        if missing_targets:
            self.logger.warning(
                "Some target categories are absent from this split: %s",
                sorted(missing_targets),
            )

    @staticmethod
    def _group_annotations_by_image(
        annotations: list[dict[str, Any]],
    ) -> dict[Any, list[dict[str, Any]]]:
        """Group COCO annotations by image id."""

        grouped: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for annotation in annotations:
            grouped[annotation.get("image_id")].append(annotation)
        return grouped
