"""Rescore saved step predictions against the released trajectories."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .data import BenchmarkLoader
from .paths import DEFAULT_ANNOTATIONS_DIR, DEFAULT_FRAMES_PATH, DEFAULT_IMAGES_DIR
from .runner import export_scores, parse_prediction, print_scores, score_task
from .spatial import load_processor_frames


def rescore(predictions_dir, output_dir, *, annotations_dir=DEFAULT_ANNOTATIONS_DIR,
            frames_path=DEFAULT_FRAMES_PATH, model=None, grounding="unified", reparse=False):
    source = Path(predictions_dir)
    files = [source] if source.is_file() else sorted(source.rglob("step_predictions.jsonl"))
    if not files:
        raise ValueError("No step_predictions.jsonl files found. Supply a run directory or a JSONL file.")
    expected = set()
    saved_settings = None
    if source.is_dir():
        for manifest in sorted(source.rglob("run.json")):
            settings = json.loads(manifest.read_bytes())
            task_ids = set(settings.pop("tasks"))
            if expected & task_ids:
                raise ValueError("Input run manifests contain overlapping tasks.")
            expected.update(task_ids)
            for key in ("shard_index", "annotation_sha256", "save_prompts"):
                settings.pop(key, None)
            if saved_settings is not None and settings != saved_settings:
                raise ValueError("The run manifests describe different evaluation settings.")
            saved_settings = settings
    frames = load_processor_frames(Path(frames_path))
    tasks = {t["dataset_id"]: t for t in BenchmarkLoader(annotations_dir).tasks}
    grouped = defaultdict(list)
    configurations = set()
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                    task = tasks[row["task"]]
                    index = row["step_index"]
                    if type(index) is not int or not 0 <= index < len(task["trace"]):
                        raise ValueError(f"Invalid step_index {index!r}")
                    interface = row.get("interface", "joint")
                    configurations.add((row.get("model"), row.get("backend"), interface,
                                        row.get("memory_context_source")))
                    if reparse or "pred_parsed" not in row:
                        row["pred_parsed"] = parse_prediction(
                            row["pred_raw"], task, model or row.get("model", ""), interface, frames
                        )
                    # Temporal scoring consumes emissions. Prompt memory is only an input.
                    grouped[task["dataset_id"]].append({
                        key: row[key] for key in ("task", "step_index", "step", "image_url",
                                                  "pred_raw", "pred_parsed") if key in row
                    })
                except (KeyError, ValueError, TypeError) as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc

    if expected and expected != grouped.keys():
        raise ValueError("The prediction task IDs differ from the saved run manifests.")
    if not grouped:
        raise ValueError("The prediction files are empty.")
    if len(configurations) != 1:
        raise ValueError("The input contains multiple model or memory settings. Select one run.")
    saved_model, backend, interface, source_mode = configurations.pop()
    model = model or saved_model
    if not model:
        raise ValueError("Supply --model for predictions without a saved model name.")
    metrics = []
    for task_id, task in tasks.items():
        if task_id in grouped:
            rows = sorted(grouped.pop(task_id), key=lambda row: row["step_index"])
            metrics.append(score_task(task, rows, model, frames, grounding))
    memory_mode = {"gt": "gt", "pred": "self", "none": "none"}.get(source_mode, source_mode)
    metadata = {"model": model, "backend": backend, "interface": interface,
                "memory_mode": memory_mode, "grounding": grounding}
    return export_scores(Path(output_dir), metrics, metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions_dir", type=Path, required=True, help="A run, shard, or step JSONL file")
    parser.add_argument("--output_dir", type=Path, default=Path("results/rescored"))
    parser.add_argument("--annotations_dir", type=Path, default=DEFAULT_ANNOTATIONS_DIR)
    parser.add_argument("--frames_path", type=Path, default=DEFAULT_FRAMES_PATH)
    parser.add_argument("--model", help="Model name for coordinate interpretation")
    parser.add_argument("--grounding", choices=("unified", "box_only"), default="unified")
    parser.add_argument("--reparse", action="store_true", help="Parse the saved raw output again")
    try:
        summary = rescore(**vars(parser.parse_args(argv)))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print_scores(summary)
