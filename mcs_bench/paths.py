"""Default locations for the dataset and benchmark configuration."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if not (REPO_ROOT / "configs" / "uitars_processor_frames.csv").is_file():
    # A wheel can also be used from a separate source checkout.
    REPO_ROOT = Path.cwd()


def _dataset_dir(variable, directory):
    value = os.environ.get(variable)
    return Path(value).expanduser().resolve() if value else REPO_ROOT / "dataset" / directory


DEFAULT_ANNOTATIONS_DIR = _dataset_dir("MCS_ANNOTATIONS_DIR", "annotations")
DEFAULT_IMAGES_DIR = _dataset_dir("MCS_IMAGES_DIR", "images")
DEFAULT_SUBSETS_DIR = _dataset_dir("MCS_SUBSETS_DIR", "subsets")
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "metrics_default.json"
DEFAULT_FRAMES_PATH = REPO_ROOT / "configs" / "uitars_processor_frames.csv"
