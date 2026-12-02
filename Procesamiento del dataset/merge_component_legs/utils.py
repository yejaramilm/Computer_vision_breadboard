"""General utilities for logging, paths, and execution summaries."""

from __future__ import annotations

import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path


LOGGER_NAME = "merge_component_legs"


@dataclass
class ProcessingSummary:
    """Aggregated execution counters."""

    images_processed: int = 0
    components_processed: int = 0
    merged_legs: int = 0
    ignored_legs: int = 0
    split_files_processed: int = 0
    start_time: float = 0.0
    end_time: float = 0.0

    def start(self) -> None:
        """Start timing."""

        self.start_time = time.perf_counter()

    def stop(self) -> None:
        """Stop timing."""

        self.end_time = time.perf_counter()

    @property
    def execution_time_seconds(self) -> float:
        """Return elapsed execution time in seconds."""

        if self.end_time <= 0 or self.start_time <= 0:
            return 0.0
        return self.end_time - self.start_time

    def add(self, other: "ProcessingSummary") -> None:
        """Add another summary into this one."""

        self.images_processed += other.images_processed
        self.components_processed += other.components_processed
        self.merged_legs += other.merged_legs
        self.ignored_legs += other.ignored_legs
        self.split_files_processed += other.split_files_processed


def setup_logging(debug: bool = False) -> logging.Logger:
    """Configure and return the project logger.

    Args:
        debug: Enables verbose debug logging when ``True``.

    Returns:
        Configured logger instance.
    """

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.DEBUG if debug else logging.INFO)
    logger.handlers.clear()

    handler = logging.StreamHandler()
    handler.setLevel(logging.DEBUG if debug else logging.INFO)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    )
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def ensure_directory(path: Path) -> None:
    """Create a directory if it does not exist."""

    path.mkdir(parents=True, exist_ok=True)


def validate_input_directory(path: Path) -> None:
    """Validate that an input dataset directory exists.

    Args:
        path: Dataset root path.

    Raises:
        FileNotFoundError: If the directory does not exist.
        NotADirectoryError: If the path is not a directory.
    """

    if not path.exists():
        raise FileNotFoundError(f"Input directory does not exist: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {path}")


def copy_image_file(source: Path, destination: Path) -> None:
    """Copy one image file while preserving metadata when possible."""

    ensure_directory(destination.parent)
    shutil.copy2(source, destination)


def log_summary(logger: logging.Logger, summary: ProcessingSummary) -> None:
    """Log the final execution summary."""

    logger.info("Execution summary")
    logger.info("Images processed: %s", summary.images_processed)
    logger.info("Components processed: %s", summary.components_processed)
    logger.info("Merged legs: %s", summary.merged_legs)
    logger.info("Ignored legs: %s", summary.ignored_legs)
    logger.info("Execution time: %.2f seconds", summary.execution_time_seconds)

