"""Command-line entrypoint for merging Component Legs in COCO datasets."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from merge_component_legs.coco_loader import CocoDatasetIO
from merge_component_legs.component_merger import ComponentLegMerger, ImageMergeResult
from merge_component_legs.config import MergerConfig, build_config
from merge_component_legs.utils import (
    ProcessingSummary,
    ensure_directory,
    log_summary,
    setup_logging,
    validate_input_directory,
)
from merge_component_legs.visualization import DebugVisualizer


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Merge COCO Component Leg masks into Resistor, Capacitor, Diode, "
            "and LED component masks."
        )
    )
    parser.add_argument("--input", required=True, type=Path, help="Input dataset root.")
    parser.add_argument("--output", required=True, type=Path, help="Output dataset root.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional JSON configuration file.",
    )
    parser.add_argument(
        "--dilation-pixels",
        type=int,
        default=None,
        help="Override component mask dilation radius in pixels.",
    )
    parser.add_argument(
        "--minimum-intersection-area",
        type=float,
        default=None,
        help="Override minimum leg/component intersection area in pixels.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Generate debug visualizations in the output debug folder.",
    )
    return parser.parse_args()


def process_dataset(
    input_root: Path,
    output_root: Path,
    config: MergerConfig,
    logger: logging.Logger,
) -> ProcessingSummary:
    """Process all configured dataset splits."""

    validate_input_directory(input_root)
    ensure_directory(output_root)

    dataset_io = CocoDatasetIO(config=config, logger=logger)
    merger = ComponentLegMerger(config=config, logger=logger)
    visualizer = DebugVisualizer(output_root=output_root, logger=logger)

    total_summary = ProcessingSummary()
    total_summary.start()

    for split_name in config.split_names:
        input_split_dir = input_root / split_name
        output_split_dir = output_root / split_name
        annotation_path = input_split_dir / config.annotation_filename
        output_annotation_path = output_split_dir / config.annotation_filename

        if not input_split_dir.exists():
            logger.warning("Skipping missing split directory: %s", input_split_dir)
            continue

        coco = dataset_io.load_annotations(annotation_path)
        dataset_io.copy_split_images(coco, input_split_dir, output_split_dir)

        def debug_callback(image: dict, result: ImageMergeResult) -> None:
            if not config.debug_mode:
                return
            file_name = image.get("file_name")
            if not file_name:
                return
            visualizer.save_image_debug(
                image_path=input_split_dir / file_name,
                split_name=split_name,
                image_file_name=file_name,
                result=result,
            )

        processed_coco, split_summary = merger.process_coco(
            coco,
            image_result_callback=debug_callback if config.debug_mode else None,
        )
        dataset_io.save_annotations(processed_coco, output_annotation_path)
        total_summary.add(split_summary)

    total_summary.stop()
    return total_summary


def main() -> None:
    """Run the command-line program."""

    args = parse_args()
    config = build_config(
        config_file=args.config,
        dilation_pixels=args.dilation_pixels,
        minimum_intersection_area=args.minimum_intersection_area,
        output_folder=args.output,
        debug_mode=args.debug,
    )
    output_root = config.output_folder or args.output
    logger = setup_logging(debug=config.debug_mode)

    logger.info("Input dataset: %s", args.input)
    logger.info("Output dataset: %s", output_root)
    logger.info("Dilation pixels: %s", config.dilation_pixels)
    logger.info("Minimum intersection area: %s", config.minimum_intersection_area)

    summary = process_dataset(
        input_root=args.input,
        output_root=output_root,
        config=config,
        logger=logger,
    )
    log_summary(logger, summary)


if __name__ == "__main__":
    main()

