"""Configuration models for the component-leg merger."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class MergerConfig:
    """Runtime configuration for preprocessing a Roboflow COCO dataset.

    Attributes:
        dilation_pixels: Pixel radius used to dilate component masks.
        minimum_intersection_area: Minimum overlap area required to assign a
            Component Leg to a component.
        output_folder: Optional output folder from a config file. The CLI
            ``--output`` argument takes precedence.
        debug_mode: Whether debug visualization images should be generated.
        split_names: Dataset splits to process automatically.
        annotation_filename: COCO annotation filename inside each split.
        leg_category_name: Category name used for visible metallic legs.
        target_category_names: Components that should receive merged legs.
        untouched_category_names: Categories that must never be modified.
        contour_epsilon_factor: Relative contour simplification factor.
    """

    dilation_pixels: int = 5
    minimum_intersection_area: float = 1.0
    output_folder: Path | None = None
    debug_mode: bool = False
    split_names: tuple[str, ...] = ("train", "valid", "test")
    annotation_filename: str = "_annotations.coco.json"
    leg_category_name: str = "Component Leg"
    target_category_names: frozenset[str] = field(
        default_factory=lambda: frozenset({"Resistor", "Capacitor", "Diode", "LED"})
    )
    untouched_category_names: frozenset[str] = field(
        default_factory=lambda: frozenset({"Breadboard", "IC", "Jumper"})
    )
    contour_epsilon_factor: float = 0.001

    def validate(self) -> None:
        """Validate user-provided configuration values.

        Raises:
            ValueError: If a configuration value is invalid.
        """

        if self.dilation_pixels < 0:
            raise ValueError("dilation_pixels must be >= 0.")
        if self.minimum_intersection_area < 0:
            raise ValueError("minimum_intersection_area must be >= 0.")
        if self.contour_epsilon_factor < 0:
            raise ValueError("contour_epsilon_factor must be >= 0.")
        if not self.split_names:
            raise ValueError("At least one dataset split must be configured.")


def load_config_file(path: Path) -> dict:
    """Load a JSON configuration file.

    Args:
        path: Path to a JSON file with config overrides.

    Returns:
        Dictionary with configuration overrides.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file content is not a JSON object.
    """

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Configuration file must contain a JSON object.")
    return data


def build_config(
    config_file: Path | None = None,
    dilation_pixels: int | None = None,
    minimum_intersection_area: float | None = None,
    output_folder: Path | None = None,
    debug_mode: bool = False,
) -> MergerConfig:
    """Build a validated config from optional file and CLI overrides."""

    values = {}
    if config_file is not None:
        values.update(load_config_file(config_file))

    if "target_category_names" in values:
        values["target_category_names"] = frozenset(values["target_category_names"])
    if "untouched_category_names" in values:
        values["untouched_category_names"] = frozenset(values["untouched_category_names"])
    if "split_names" in values:
        values["split_names"] = tuple(values["split_names"])
    if "output_folder" in values and values["output_folder"] is not None:
        values["output_folder"] = Path(values["output_folder"])

    if dilation_pixels is not None:
        values["dilation_pixels"] = dilation_pixels
    if minimum_intersection_area is not None:
        values["minimum_intersection_area"] = minimum_intersection_area
    if output_folder is not None:
        values["output_folder"] = output_folder
    if debug_mode:
        values["debug_mode"] = True

    config = MergerConfig(**values)
    config.validate()
    return config
