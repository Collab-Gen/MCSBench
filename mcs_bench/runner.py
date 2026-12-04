"""Run next-step inference along a fixed sequence of recorded shopping screens."""

import argparse
import csv
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from .action_utils import check_correctness, parse_compatible, parse_model_output
from .agents import GeminiAgent, OpenAICompatAgent, OracleAgent
from .data import BenchmarkLoader
from .metrics import aggregate_task_metrics, calculate_task_metrics
from .paths import DEFAULT_ANNOTATIONS_DIR, DEFAULT_FRAMES_PATH, DEFAULT_IMAGES_DIR
from .prompts import (
    append_memory_context, append_note, build_system_prompt, build_user_prompt,
    infer_profile_name, spatial_model_name, update_memory,
)
from .spatial import load_processor_frames


@contextmanager
def _run_lock(directory):
    """Serialize writers to one shard. Other shards have separate directories."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a+b") as lock:
        try:
            import fcntl
        except ImportError:  # Windows
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("This shard is already running.") from None
        yield


@contextmanager
def _atomic_output(path):
    path = Path(path)
    with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            yield stream
            stream.close()
            temp.replace(path)
        finally:
            stream.close()
            temp.unlink(missing_ok=True)


def _save_json(path, payload):
    with _atomic_output(path) as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def _save_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with _atomic_output(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list))
                             else value for key, value in row.items()})


def export_scores(directory, task_metrics, metadata):
    directory.mkdir(parents=True, exist_ok=True)
    summary = {**metadata, **aggregate_task_metrics(task_metrics)}
    _save_csv(directory / "task_metrics.csv", task_metrics)
    _save_csv(directory / "summary.csv", [summary])
    _save_json(directory / "summary.json", summary)
    return summary


def print_scores(summary):
    print("  ".join(f"{name} = {summary[name]}" for name in ("SAA", "TAA", "LEF", "MAR")))


def parse_prediction(raw, task, model, interface, frames):
    device = task["device_resolution"]
    size = (device["width"], device["height"])
    pixel_model = spatial_model_name(model) == "UI-TARS-1.5-7B"
    if pixel_model and interface == "joint":
        if size not in frames:
            raise ValueError(f"No UI-TARS processor frame for device dimensions {size}")
        size = frames[size]
    parser = parse_compatible if interface == "joint" else parse_model_output
    try:
        return parser(raw, image_width=size[0], image_height=size[1],
                      model_family=infer_profile_name(model),
                      coordinate_mode="pixels" if pixel_model else "normalized")
    except (ArithmeticError, AttributeError, TypeError, ValueError, RecursionError) as exc:
        return {"type": "FAILED", "args": {}, "parse_error": f"invalid_output:{type(exc).__name__}"}


def validate_row(row, task, index):
    step = task["trace"][index]
    expected = (task["dataset_id"], index, step["step_id"], step["image_url"])
    actual = (row.get("task"), row.get("step_index"), row.get("step"), row.get("image_url"))
    if actual != expected:
        raise ValueError(f"Prediction and annotation disagree at {expected[:3]}: {actual}")


def score_task(task, rows, model, frames, grounding):
    """Refresh the action matches and temporal metrics against the source annotation."""
    if len(rows) != len(task["trace"]):
        raise ValueError(f"Incomplete trajectory for {task['dataset_id']}: {len(rows)} of {len(task['trace'])} steps")
    for i, row in enumerate(rows):
        validate_row(row, task, i)
        row["device_resolution"] = task["device_resolution"]
        row["is_correct"], row["reason"] = check_correctness(row["pred_parsed"], task["trace"][i])
    return calculate_task_metrics(task, rows, model=spatial_model_name(model), frames=frames, grounding=grounding)


def _read_checkpoint(path, task):
    if not path.is_file():
        return []
    rows = []
    with path.open("rb+") as stream:
        while line := stream.readline():
            if not line.endswith(b"\n"):
                # A partial final write never entered the next step's memory.
                stream.seek(-len(line), 1)
                stream.truncate()
                break
            row = json.loads(line)
            if len(rows) >= len(task["trace"]):
                raise ValueError(f"Unexpected extra prediction for {task['dataset_id']}")
            validate_row(row, task, len(rows))
            rows.append(row)
    return rows


def _advance_memory(state, mode, row, step, limit):
    if mode == "self":
        update_memory(state, row["pred_parsed"], step["step_id"], limit)
    elif mode == "gt":
        for fact in step.get("memory_checkpoint") or []:
            append_note(state, fact["content"], step["step_id"], "gt_memory_checkpoint", limit)


def _evaluate_task(task, loader, agent, directory, args, frames):
    suite, task_id = task["suite"], task["dataset_id"]
    for component in (suite, task_id):
        if not component or component in {".", ".."} or Path(component).name != component:
            raise ValueError(f"Invalid task or suite name {component!r}")
    path = directory / "predictions" / suite / task_id / "step_predictions.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = _read_checkpoint(path, task)
    memory = []
    trace = task["trace"]
    profile = infer_profile_name(args.model)
    source = {"self": "pred", "gt": "gt", "none": "none"}[args.memory_mode]
    for i, row in enumerate(rows):
        _advance_memory(memory, args.memory_mode, row, trace[i], args.memory_limit)
    with path.open("a", encoding="utf-8") as stream:
        for index in range(len(rows), len(trace)):
            step = trace[index]
            history = loader.get_action_history_text(task, index, max_history_actions=args.history_actions)
            system = build_system_prompt(profile, task["global_goal"], append_memory_context(history, memory),
                                         args.interface)
            user = build_user_prompt(profile, args.interface)
            if isinstance(agent, OracleAgent):
                raw = agent.generate(step, args.interface)
            else:
                if spatial_model_name(args.model) == "UI-TARS-1.5-7B":
                    device = task["device_resolution"]
                    size = (device["width"], device["height"])
                    if args.interface == "joint":
                        size = frames[size]
                    system = system.replace(
                        "Coordinates are normalized to a 1000x1000 screen.",
                        f"Use pixel coordinates on a {size[0]}x{size[1]} screen.", 1,
                    )
                raw = agent.generate(system, user, [loader.get_image_path(step["image_url"])])
            parsed = parse_prediction(raw, task, args.model, args.interface, frames)
            correct, reason = check_correctness(parsed, step)
            row = {
                "task": task_id, "suite": suite, "step_index": index, "step": step["step_id"],
                "image_url": step["image_url"], "device_resolution": task["device_resolution"],
                "model": args.model, "backend": args.backend, "interface": args.interface,
                "memory_context_source": source, "memory_context_items": memory.copy(),
                "pred_raw": raw, "pred_parsed": parsed, "is_correct": correct, "reason": reason,
            }
            if args.save_prompts:
                row.update(system_prompt=system, user_prompt=user)
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            rows.append(row)
            _advance_memory(memory, args.memory_mode, row, step, args.memory_limit)
    return score_task(task, rows, args.model, frames, args.grounding)


def evaluate(args):
    loader = BenchmarkLoader(args.annotations_dir, args.images_dir)
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Expected 0 <= shard_index < num_shards")
    if args.max_tasks is not None and args.max_tasks < 1:
        raise ValueError("max_tasks must be positive")
    if min(args.history_actions, args.memory_limit) < 0 or args.max_tokens < 1 or args.timeout <= 0:
        raise ValueError("History and memory limits must be nonnegative. Token limit and timeout must be positive.")
    if args.backend == "oracle":
        args.model = "oracle"
        agent = OracleAgent()
    else:
        if not args.model:
            raise ValueError("--model is required for model inference")
        backend = OpenAICompatAgent if args.backend == "openai_compat" else GeminiAgent
        agent = backend(args.api_model or args.model, base_url=args.base_url, api_key=args.api_key,
                        max_tokens=args.max_tokens, timeout=args.timeout)
    tasks = loader.tasks[:args.max_tasks][args.shard_index::args.num_shards]
    if not tasks:
        raise ValueError("No tasks in this shard")
    frames = load_processor_frames(Path(args.frames_path))
    directory = Path(args.output_dir)
    if args.num_shards > 1:
        directory /= f"shard-{args.shard_index}-of-{args.num_shards}"
    metadata = {key: getattr(args, key) for key in (
        "backend", "model", "api_model", "memory_mode", "interface", "grounding", "history_actions",
        "memory_limit", "max_tokens", "shard_index", "num_shards",
    )}
    # Identify settings and labels without recording machine paths or credentials.
    digest = hashlib.sha256(json.dumps(tasks, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    run = {**metadata, "schema_version": 1, "annotation_sha256": digest, "save_prompts": args.save_prompts,
           "frames_sha256": hashlib.sha256(Path(args.frames_path).read_bytes()).hexdigest(),
           "tasks": [task["dataset_id"] for task in tasks]}
    with _run_lock(directory):
        manifest = directory / "run.json"
        if manifest.exists():
            if not args.resume:
                raise ValueError("This output directory contains a run. Use --resume or a new --output_dir.")
            if json.loads(manifest.read_bytes()) != run:
                raise ValueError("Saved run settings or annotations differ from the requested evaluation.")
        elif any(p.name != ".run.lock" for p in directory.iterdir()):
            raise ValueError("Choose an empty output directory for a new run.")
        else:
            _save_json(manifest, run)
        metrics = []
        for i, task in enumerate(tasks, 1):
            print(f"[{i}/{len(tasks)}] {task['dataset_id']}", flush=True)
            metrics.append(_evaluate_task(task, loader, agent, directory, args, frames))
        return export_scores(directory, metrics, metadata)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("oracle", "openai_compat", "gemini"), default="oracle")
    parser.add_argument("--model", help="Model name used for prompts and coordinate interpretation")
    parser.add_argument("--api_model", help="Optional served model ID when it differs from --model")
    parser.add_argument("--base_url", "--api_base", default=None)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--annotations_dir", type=Path, default=DEFAULT_ANNOTATIONS_DIR)
    parser.add_argument("--images_dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--frames_path", type=Path, default=DEFAULT_FRAMES_PATH)
    parser.add_argument("--output_dir", type=Path, default=Path("results/core81"))
    parser.add_argument("--memory_mode", choices=("self", "gt", "none"), default="self")
    parser.add_argument("--interface", choices=("joint", "action_only"), default="joint")
    parser.add_argument("--grounding", choices=("unified", "box_only"), default="unified")
    parser.add_argument("--history_actions", type=int, default=20)
    parser.add_argument("--memory_limit", type=int, default=50)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=120, help="Request timeout in seconds")
    parser.add_argument("--max_tasks", type=int)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0, help="Zero-based task shard")
    parser.add_argument("--resume", action="store_true", help="Continue from the last complete step")
    parser.add_argument("--save_prompts", action="store_true")
    return parser


def main(argv=None):
    parser = make_parser()
    try:
        summary = evaluate(parser.parse_args(argv))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print_scores(summary)
