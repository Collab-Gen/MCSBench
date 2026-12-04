"""Validate annotation structure, gesture geometry and the Core81 inventory."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .action_utils import content_direction_from_gesture, infer_gesture_direction
from .data import SUITES, annotation_paths, image_path
from .metrics import collect_memory_units
from .paths import DEFAULT_ANNOTATIONS_DIR, DEFAULT_IMAGES_DIR

EXPECTED_COUNTS = {
    "tasks": 81,
    "steps": 8661,
    "evidence_bearing_steps": 3128,
    "evidence_occurrences": 4757,
    "task_local_facts": 2365,
    "unique_images": 2769,
}
EXPECTED_SUITES = {
    "preprocess_v3_twoapp_original": 15,
    "preprocess_v3_twoapp_composed": 12,
    "preprocess_complex_singleapp": 28,
    "preprocess_complex_tripleapps": 26,
}
ACTION_TYPES = {
    "CLICK",
    "TYPE",
    "PRESS_BACK",
    "PRESS_ENTER",
    "HOME",
    "TASK_COMPLETE",
    "WAIT",
    "SCROLL_DOWN",
    "SCROLL_UP",
    "SCROLL_LEFT",
    "SCROLL_RIGHT",
}


def _valid_coords(value, count):
    return (
        isinstance(value, list)
        and len(value) == count
        and all(type(n) in (float, int) and 0 <= n <= 1000 for n in value)
    )


def _valid_box(box):
    return _valid_coords(box, 4) and box[0] < box[2] and box[1] < box[3]


def _validate_action(action, task_id, step_id, warnings):
    if not isinstance(action, dict):
        return ["action must be an object"]
    errors = []
    kinds = action.get("type")
    if (
        not isinstance(kinds, list)
        or not kinds
        or not all(isinstance(k, str) and k in ACTION_TYPES for k in kinds)
    ):
        return ["expected a nonempty action.type list of supported alternatives"]
    if not isinstance(action.get("intent"), str):
        errors.append("action.intent must be text")
    if "target_bbox_1000" not in action:
        errors.append("action requires target_bbox_1000")
    boxes = action.get("target_bbox_1000")
    if boxes is not None or "CLICK" in kinds:
        if not _valid_box(boxes) and not (
            isinstance(boxes, list) and boxes and all(_valid_box(b) for b in boxes)
        ):
            errors.append("invalid action.target_bbox_1000")
    text = action.get("input_text")
    if "input_text" not in action or (text is not None and not isinstance(text, str)):
        errors.append("action requires a text or null input_text")
    elif "TYPE" in kinds and not (isinstance(text, str) and text.strip()):
        errors.append("TYPE requires nonempty action.input_text")
    for kind in kinds:
        if kind.startswith("SCROLL_"):
            start, end = action.get("scroll_start_1000"), action.get("scroll_end_1000")
            if not _valid_coords(start, 2) or not _valid_coords(end, 2) or start == end:
                errors.append("scroll requires distinct start and end points in 0..1000")
            elif content_direction_from_gesture(infer_gesture_direction(start, end)) != kind[7:].lower():
                # This released gesture moves up and left. Its dominant horizontal
                # component disagrees with the annotated downward page movement.
                if (task_id, step_id, kind, start, end) == (
                    "V3TWOAPP_C2S1G3T6__C2S1G4T4",
                    43,
                    "SCROLL_DOWN",
                    [65, 284],
                    [46, 276],
                ):
                    warnings.append(
                        f"{task_id} step {step_id}: off-axis {kind} gesture {start} to {end}"
                    )
                else:
                    errors.append(f"{kind} conflicts with the annotated finger motion")
    return errors


def _validate_task(task, image_root, referenced, counts, warnings):
    errors = []
    if not isinstance(task, dict):
        return ["expected a task object"]
    if not isinstance(task.get("dataset_id"), str) or not task["dataset_id"].strip():
        errors.append("expected a nonempty dataset_id")
    if not isinstance(task.get("global_goal"), str) or not task["global_goal"].strip():
        errors.append("expected a nonempty global_goal")
    device = task.get("device_resolution")
    if not isinstance(device, dict) or not all(
        type(device.get(k)) is int and device[k] > 0 for k in ("width", "height")
    ):
        errors.append("expected positive integer device width and height")
    trace = task.get("trace")
    if not isinstance(trace, list) or not trace:
        return errors + ["expected a nonempty trace"]
    if type(task.get("total_steps")) is not int or len(trace) != task["total_steps"]:
        errors.append("total_steps disagrees with trace length")
    counts["steps"] += len(trace)
    last_step = None
    for index, step in enumerate(trace):
        where = f"trace[{index}]"
        if not isinstance(step, dict):
            errors.append(f"{where} must be an object")
            continue
        step_id = step.get("step_id")
        if type(step_id) is not int or step_id <= 0 or (last_step is not None and step_id <= last_step):
            errors.append(f"{where} needs a positive, strictly increasing integer step_id")
        else:
            last_step = step_id
        if not isinstance(step.get("process_stage"), str) or not step["process_stage"].strip():
            errors.append(f"{where} requires a process_stage")
        if "milestone" not in step or not isinstance(step["milestone"], (str, type(None))):
            errors.append(f"{where} requires a text or null milestone")
        errors.extend(
            f"{where} {error}"
            for error in _validate_action(step.get("action"), task.get("dataset_id"), step_id, warnings)
        )
        try:
            path = image_path(image_root, step.get("image_url"))
        except ValueError as exc:
            errors.append(f"{where} {exc}")
        else:
            if path not in referenced and not path.is_file():
                errors.append(f"{where} missing screenshot {step['image_url']!r}")
            referenced.add(path)
        checkpoints = step.get("memory_checkpoint")
        if not isinstance(checkpoints, list):
            errors.append(f"{where}.memory_checkpoint must be a list")
            continue
        counts["evidence_bearing_steps"] += bool(checkpoints)
        counts["evidence_occurrences"] += len(checkpoints)
        for i, item in enumerate(checkpoints):
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("content"), str)
                or not item["content"].strip()
            ):
                errors.append(f"{where}.memory_checkpoint[{i}] requires text content")
            elif not _valid_box(item.get("bbox_1000")):
                errors.append(f"{where}.memory_checkpoint[{i}] requires a positive-area box in 0..1000")
    if not errors:
        counts["task_local_facts"] += len(collect_memory_units(task))
    return errors


def validate_dataset(
    data_dir=DEFAULT_ANNOTATIONS_DIR,
    image_root=DEFAULT_IMAGES_DIR,
    *,
    expect_core81=None,
    strict_scroll=False,
):
    """Return corpus counts, suite sizes and errors. Verify the shipped inventory by default."""
    counts = dict.fromkeys(EXPECTED_COUNTS, 0)
    errors = []
    warnings = []
    suites = Counter()
    referenced, task_ids = set(), set()
    source, images = Path(data_dir), Path(image_root)
    if expect_core81 is None:
        expect_core81 = source.resolve() == DEFAULT_ANNOTATIONS_DIR.resolve() or (
            source.is_dir() and any((source / suite).is_dir() for suite in SUITES)
        )
    try:
        paths = annotation_paths(source)
    except (OSError, ValueError) as exc:
        paths = []
        errors.append(str(exc))
    for path in paths:
        try:
            task = json.loads(path.read_bytes())
        except (OSError, UnicodeError, ValueError) as exc:
            errors.append(f"{path.name} {exc}")
            continue
        counts["tasks"] += 1
        suites[path.parent.name] += 1
        errors.extend(
            f"{path.name} {message}"
            for message in _validate_task(task, images, referenced, counts, warnings)
        )
        task_id = task.get("dataset_id") if isinstance(task, dict) else None
        if isinstance(task_id, str):
            if task_id in task_ids:
                errors.append(f"{path.name} duplicate task ID {task_id}")
            task_ids.add(task_id)
    counts["unique_images"] = len(referenced)
    if expect_core81:
        for key, expected in EXPECTED_COUNTS.items():
            if counts[key] != expected:
                errors.append(f"Expected {expected} {key}, found {counts[key]}")
        if dict(suites) != EXPECTED_SUITES:
            errors.append(f"Expected {EXPECTED_SUITES}, found {dict(suites)}")
        image_files = {
            p
            for p in images.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and p.is_file()
        }
        if image_files - referenced:
            errors.append(f"Found {len(image_files - referenced)} unreferenced screenshots")
    if strict_scroll:
        errors.extend(warnings)
    return {
        **counts,
        "suites": dict(suites),
        "total_errors": len(errors),
        "errors": errors,
        "warnings": warnings,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", "--annotations_dir", type=Path, default=DEFAULT_ANNOTATIONS_DIR)
    parser.add_argument("--image_root", "--images_dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument(
        "--strict_scroll", action="store_true", help="Treat the released off-axis gesture as an error"
    )
    args = parser.parse_args(argv)
    report = validate_dataset(args.data_dir, args.image_root, strict_scroll=args.strict_scroll)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(bool(report["errors"]))
