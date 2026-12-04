"""Core81 action, evidence, acquisition, recurrence and required-information metrics."""

from collections import Counter, defaultdict

from .action_utils import normalize_text, text_matches
from .spatial import evidence_text, load_processor_frames, score_box_evidence, score_unified_evidence

DECISION_STAGE_NAMES = {"SHOPPING_CART", "CHECKOUT_ORDER"}
DECISION_HINTS = ("因为", "所以", "选择", "更低", "更高", "更大", "更小", "更短", "更长", "最", "对比")
OUTCOMES = {
    (True, True): "both",
    (True, False): "action_only",
    (False, True): "grounding_only",
    (False, False): "neither",
}
COUNT_FIELDS = (
    "total_steps",
    "correct_steps",
    "parse_errors",
    "milestone_total",
    "milestone_correct",
    "evidence_gold",
    "evidence_pred",
    "evidence_matched",
    "large_bbox_predictions",
    "evidence_bearing_steps",
    "memory_unit_total",
    "memory_unit_acquired",
    "strict_recurred",
    "memory_required_units",
    "memory_required_units_recalled",
    "memory_decision_steps",
    "memory_decision_steps_correct",
)


def _ratio(num, den):
    return num / den if den else 0.0


def collect_memory_units(task):
    """Collect each normalized fact text once per task, at its first appearance."""
    units = []
    seen = set()
    for index, step in enumerate(task["trace"]):
        for checkpoint in step.get("memory_checkpoint") or []:
            content = checkpoint["content"]
            key = normalize_text(content)
            if key and key not in seen:
                seen.add(key)
                units.append(
                    {
                        "content": content,
                        "bbox_1000": checkpoint["bbox_1000"],
                        "first_step_id": step["step_id"],
                        "first_step_index": index,
                        "process_stage": step.get("process_stage"),
                    }
                )
    return units


def _is_decision(step, observed):
    text = " ".join(str(value or "") for value in (step["action"].get("intent"), step.get("milestone")))
    return bool(observed) and (
        step.get("process_stage") in DECISION_STAGE_NAMES or any(hint in text for hint in DECISION_HINTS)
    )


def _required_units(task, step, observed):
    context = " ".join(
        str(value or "")
        for value in (task.get("global_goal"), step["action"].get("intent"), step.get("milestone"))
    )
    explicit = [unit for unit in observed if text_matches(unit["content"], context, threshold=0.9)]
    if not explicit and step.get("process_stage") in DECISION_STAGE_NAMES:
        return observed
    return explicit


def required_memory_units_for_step(task, step_index):
    observed = [unit for unit in collect_memory_units(task) if unit["first_step_index"] <= step_index]
    return _required_units(task, task["trace"][step_index], observed)


def is_memory_decision_step(task, step_index):
    observed = any(step.get("memory_checkpoint") for step in task["trace"][: step_index + 1])
    return _is_decision(task["trace"][step_index], observed)


def _result_text(row):
    parsed = row.get("pred_parsed") or {}
    fields = [evidence_text(item) for item in parsed.get("evidence") or [] if isinstance(item, dict)]
    fields.extend(
        str(item.get("content") or item.get("value") or "")
        for item in parsed.get("memory_update") or []
        if isinstance(item, dict)
    )
    fields.append(str(parsed.get("reason") or ""))
    return str(row.get("pred_raw") or "") + "\n" + "\n".join(value for value in fields if value)


def _rates(counters):
    acquired = counters["memory_unit_acquired"]
    total = counters["memory_unit_total"]
    recurred = counters["strict_recurred"]
    matched = counters["evidence_matched"]
    refs = counters["evidence_gold"]
    preds = counters["evidence_pred"]
    return {
        "SAA": _ratio(counters["correct_steps"], counters["total_steps"]),
        "DAA": _ratio(counters["memory_decision_steps_correct"], counters["memory_decision_steps"]),
        "LEF": _ratio(2 * matched, preds + refs),
        "evidence_precision": _ratio(matched, preds),
        "evidence_recall": _ratio(matched, refs),
        "MAR": _ratio(acquired, total),
        "CRR": _ratio(recurred, acquired),
        "Rec./all": _ratio(recurred, total),
        "ORR": _ratio(counters["memory_required_units_recalled"], counters["memory_required_units"]),
    }


def calculate_task_metrics(task, step_results, *, model="", frames=None, grounding="unified"):
    """Score one aligned trajectory. Saved evidence scores are recomputed from the predictions."""
    if grounding not in {"unified", "box_only"}:
        raise ValueError("grounding must be 'unified' or 'box_only'")
    trace = task["trace"]
    if len(trace) != len(step_results):
        raise ValueError(
            f"Expected {len(trace)} predictions for {task['dataset_id']}, got {len(step_results)}"
        )
    if grounding == "unified" and frames is None and "UI-TARS-1.5-7B" in model.split("/"):
        frames = load_processor_frames()

    counts = dict.fromkeys(COUNT_FIELDS, 0)
    outcomes = dict.fromkeys(OUTCOMES.values(), 0)
    units = collect_memory_units(task)
    units_at = defaultdict(list)
    for unit in units:
        units_at[unit["first_step_index"]].append(unit)
    observed = []
    full_text = []
    acquisition_evidence = []
    for index, (step, row) in enumerate(zip(trace, step_results)):
        parsed = row.get("pred_parsed") or {}
        correct = bool(row["is_correct"])
        if grounding == "unified":
            score = score_unified_evidence(
                step, {**row, "device_resolution": task["device_resolution"]}, model, frames
            )
        else:
            score = score_box_evidence(step, parsed)
        row["evidence_score"] = score
        gold, pred, matched = (
            score[k] for k in ("num_gold_evidence", "num_pred_evidence", "matched_evidence")
        )
        counts["total_steps"] += 1
        counts["correct_steps"] += correct
        counts["parse_errors"] += bool(parsed.get("parse_error") or parsed.get("type") == "FAILED")
        counts["milestone_total"] += bool(step.get("milestone"))
        counts["milestone_correct"] += bool(step.get("milestone")) and correct
        counts["evidence_gold"] += gold
        counts["evidence_pred"] += pred
        counts["evidence_matched"] += matched
        counts["large_bbox_predictions"] += score["large_bbox_predictions"]
        if gold:
            counts["evidence_bearing_steps"] += 1
            outcomes[OUTCOMES[correct, matched > 0]] += 1

        written = [
            item.get("content") or item.get("value")
            for item in parsed.get("memory_update") or []
            if isinstance(item, dict)
        ]
        acquisition_evidence.append([hit["gold_content"] for hit in score["matches"]] + written)
        response = _result_text(row)
        full_text.append(response)
        observed.extend(units_at.get(index, []))
        if _is_decision(step, observed):
            counts["memory_decision_steps"] += 1
            counts["memory_decision_steps_correct"] += correct
        required = _required_units(task, step, observed)
        counts["memory_required_units"] += len(required)
        counts["memory_required_units_recalled"] += sum(
            text_matches(u["content"], response) for u in required
        )

    counts["memory_unit_total"] = len(units)
    for unit in units:
        source = unit["first_step_index"]
        content = unit["content"]
        for i in range(source, min(source + 3, len(trace))):
            if any(text_matches(content, value) for value in acquisition_evidence[i]):
                counts["memory_unit_acquired"] += 1
                if any(text_matches(content, text) for text in full_text[i + 1 :]):
                    counts["strict_recurred"] += 1
                break

    rates = _rates(counts)
    return {
        "task_id": task["dataset_id"],
        "suite": task.get("suite", "unspecified"),
        **counts,
        **rates,
        "TAA": rates["SAA"],
        "DAA_task_macro": rates["DAA"],
        "action_evidence_counts": outcomes,
    }


def _pool(tasks):
    counts = {field: sum(t[field] for t in tasks) for field in COUNT_FIELDS}
    outcomes = Counter(dict.fromkeys(OUTCOMES.values(), 0))
    for task in tasks:
        outcomes.update(task["action_evidence_counts"])
    return {
        "total_tasks": len(tasks),
        **counts,
        **_rates(counts),
        "TAA": _ratio(sum(task["SAA"] for task in tasks), len(tasks)),
        "DAA_task_macro": _ratio(sum(task["DAA"] for task in tasks), len(tasks)),
        "action_evidence_counts": dict(outcomes),
    }


def aggregate_task_metrics(task_metrics):
    """Pool occurrence counts and average task accuracies for the corpus and each included suite."""
    by_suite = defaultdict(list)
    for task in task_metrics:
        by_suite[task["suite"]].append(task)
    return {
        **_pool(task_metrics),
        "suites": {name: _pool(tasks) for name, tasks in sorted(by_suite.items())},
    }
