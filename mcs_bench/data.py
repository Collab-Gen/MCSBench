"""Read a task, suite, or full corpus and resolve its screenshot references."""

import json
from pathlib import Path

from PIL import Image

from .paths import DEFAULT_ANNOTATIONS_DIR, DEFAULT_IMAGES_DIR

SUITES = {
    "preprocess_v3_twoapp_original": "Medium Original",
    "preprocess_v3_twoapp_composed": "Medium Composed",
    "preprocess_complex_singleapp": "Hard Single-App",
    "preprocess_complex_tripleapps": "Hard Multi-App",
}


def annotation_paths(source):
    source = Path(source)
    if source.is_file() and source.suffix == ".json":
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f"Expected a JSON annotation file or directory at {source}")
    files = sorted(source.rglob("*.json"))
    if not files:
        raise ValueError(f"No task annotations in {source}")
    return files


def image_path(image_root, image_url):
    if not isinstance(image_url, str) or not image_url.strip():
        raise ValueError("Expected a relative screenshot path")
    relative = Path(image_url)
    if relative.is_absolute() or ".." in relative.parts or "://" in image_url or "\\" in image_url:
        raise ValueError(f"Invalid relative screenshot path {image_url!r}")
    return Path(image_root) / relative


class BenchmarkLoader:
    """Load JSON annotations eagerly. Screenshots are opened on demand."""

    def __init__(self, json_dir=DEFAULT_ANNOTATIONS_DIR, image_root=DEFAULT_IMAGES_DIR):
        self.json_dir = Path(json_dir)
        self.image_root = Path(image_root)
        self.tasks = []
        ids = set()
        for path in annotation_paths(self.json_dir):
            with path.open(encoding="utf-8") as stream:
                task = json.load(stream)
            task_id = task["dataset_id"]
            if task_id in ids:
                raise ValueError(f"Duplicate task ID {task_id}")
            ids.add(task_id)
            task["suite"] = path.parent.name
            self.tasks.append(task)

    def get_image_path(self, image_url):
        return image_path(self.image_root, image_url)

    def get_action_history_text(
        self, task, step_index, max_history_actions=None, include_gt_memory=False
    ):
        """Render preceding recorded operations, optionally with their observed facts."""
        start = (
            0
            if max_history_actions is None or max_history_actions < 0
            else max(0, step_index - max_history_actions)
        )
        lines = []
        for index in range(start, step_index):
            step = task["trace"][index]
            action = step["action"]
            types = action["type"]
            label = types if isinstance(types, str) else "/".join(types)
            lines.append(f"Step {index + 1}: [{label}] {action.get('intent') or 'Perform action'}")
            if include_gt_memory:
                for fact in step.get("memory_checkpoint") or []:
                    if fact.get("content"):
                        lines.append(f"  Observed key info: {fact['content']}")
        return "\n".join(lines)

    def get_input_data(
        self, task, step_index, history_image_len=0, max_history_actions=None, include_gt_memory=False
    ):
        """Return chronological RGB images ending at the requested step and prior actions."""
        if history_image_len < 0 or not 0 <= step_index < len(task["trace"]):
            raise ValueError("Invalid step index or screenshot history length")
        start = max(0, step_index - history_image_len)
        images = []
        for step in task["trace"][start : step_index + 1]:
            with Image.open(self.get_image_path(step["image_url"])) as image:
                images.append(image.convert("RGB"))
        history = self.get_action_history_text(task, step_index, max_history_actions, include_gt_memory)
        return images, history
