"""Single-step memory replay and cross-page product choice evaluation."""

import argparse
import base64
import csv
import hashlib
import json
import math
import os
import re
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from http.client import HTTPException
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .action_utils import (
    ACTION_ALIASES,
    ROUTE_C_SHARED_TRANSPORT_V1,
    apply_scroll_direction_contract,
    check_correctness,
    parse_compatible,
    parse_model_output,
    point_in_bbox,
)
from .data import BenchmarkLoader, image_path
from .paths import DEFAULT_ANNOTATIONS_DIR, DEFAULT_IMAGES_DIR, DEFAULT_SUBSETS_DIR
from .prompts import (
    append_memory_context,
    build_system_prompt,
    build_user_prompt,
    infer_profile_name,
    trim_memory_content,
    update_memory,
)


STRATIFIED = "stratified_389"
CHOICES = "choices_15"
ARMS = {
    STRATIFIED: ("empty", "unfiltered_self", "selective_top3_self", "verified_facts"),
    CHOICES: ("empty", "self_written_notes", "verified_source_facts", "counterfactual_swapped_facts"),
}
SELF_ARMS = {"unfiltered_self", "selective_top3_self", "self_written_notes"}
FORMATS = ("gui_action", "product_choice_ab", "product_choice_ba")
CHOICE_PROMPT = (
    "根据用户任务、此前操作记录和当前截图，选择应该操作的商品。"
    "从所列两件商品中选一件，只输出 A 或 B，不要解释。"
)
COHORTS = {
    "all_15": None,
    "strict_12": "strict_screen_invisible",
    "secondary_3": "cross_page_budget_or_partially_visible",
}
IDENTITY = ("request_id", "model", "case_id", "task_id", "decision_step_index", "arm", "format")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            yield row


def _index(rows, key):
    result = {}
    for row in rows:
        value = row[key]
        if value in result:
            raise ValueError(f"Duplicate {key}: {value}")
        result[value] = row
    return result


def choice_order(case, fmt):
    options = sorted((case["target_product_name"], case["alt_product_name"]))
    return options if fmt == "product_choice_ab" else options[::-1]


def load_targets(subset, subsets_dir=DEFAULT_SUBSETS_DIR):
    """Return the released decision records indexed by case ID."""
    root = Path(subsets_dir)
    design = json.loads((root / "subsets_design.json").read_text(encoding="utf-8"))
    if subset == STRATIFIED:
        cases = _index(read_jsonl(root / "stratified_decisions_389.jsonl"), "case_id")
        if Counter(c["stratum"] for c in cases.values()) != design["table5_strata"] or len(cases) != 389:
            raise ValueError("Unexpected decision strata or case count")
        return cases
    if subset != CHOICES:
        raise ValueError(f"Unknown subset {subset}")
    cases = _index(json.loads((root / "cross_page_choices_15.json").read_text(encoding="utf-8")), "case_id")
    if Counter(c["visibility_stratum"] for c in cases.values()) != design["table7_strata"] or len(cases) != 15:
        raise ValueError("Unexpected visibility strata or case count")
    expected = {(cid, arm, fmt) for cid in cases for arm in ARMS[CHOICES] for fmt in FORMATS}
    for row in read_jsonl(root / "cross_page_choices_targets.jsonl"):
        cid, arm, fmt = (row[k] for k in ("case_id", "arm", "format"))
        if (cid, arm, fmt) not in expected:
            raise ValueError(f"Unexpected choice target {(cid, arm, fmt)}")
        expected.remove((cid, arm, fmt))
        case = cases[cid]
        side = "alt" if arm == "counterfactual_swapped_facts" else "target"
        product = case[side + "_product_name"]
        letter = None if fmt == "gui_action" else "AB"[choice_order(case, fmt).index(product)]
        boxes = case[side + "_control_boxes_1000"] if fmt == "gui_action" else None
        row_box = case[side + "_row_bbox_1000"] if fmt == "gui_action" else None
        if (product, letter, boxes, row_box) != tuple(row[k] for k in (
            "expected_product", "expected_letter", "accepted_control_boxes_1000", "row_bbox_1000"
        )):
            raise ValueError(f"Choice target differs from case {cid}")
    if expected:
        raise ValueError(f"Missing {len(expected)} choice targets")
    return cases


def _bigrams(text):
    chars = "".join(re.findall(r"[\w\u4e00-\u9fff]+", text.lower()))
    return set(zip(chars, chars[1:]))


def _cosine(left, right):
    return len(left & right) / math.sqrt(len(left) * len(right)) if left and right else 0.0


def top_three(bank, goal, previous):
    """Rank notes against the goal and the last three recorded action intents."""
    query = _bigrams(goal)
    recent = _bigrams(" ".join(s["action"].get("intent") or "" for s in previous[-3:]))

    def rank(note):
        grams = _bigrams(note["content"])
        score = 0.75 * _cosine(grams, query) + 0.25 * _cosine(grams, recent)
        return -score, -note["written_index"], note["content"]

    return sorted(bank, key=rank)[:3]


def _trajectory_files(root, required):
    files = {}
    models = set()
    for path in sorted(Path(root).rglob("step_predictions.jsonl")):
        rows = read_jsonl(path)
        try:
            first = next(rows, {})
        finally:
            rows.close()
        task_id = first.get("task")
        if task_id in required:
            if task_id in files:
                raise ValueError(f"Multiple trajectories for {task_id}. Select one run directory.")
            files[task_id] = path
            if first.get("model"):
                models.add(first["model"])
    if len(models) > 1:
        raise ValueError("The trajectory directory contains runs from different models")
    missing = required - files.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} task trajectories, including {min(missing)}")
    return files


def _note_key(note):
    return note["source"], note["content"], json.dumps(note.get("source_step"), sort_keys=True)


def _pre_action_banks(path, task, selected):
    """Recover note write times from earlier emissions, never from claimed source-step numbers."""
    trace = task["trace"]
    bank, seen_at, active, result = [], {}, {}, {}
    for index, row in enumerate(read_jsonl(path)):
        step = trace[index]
        if (row["task"], row["step_index"], row["step"], row["image_url"]) != (
            task["dataset_id"], index, step["step_id"], step["image_url"]
        ):
            raise ValueError(f"Misaligned prediction for {task['dataset_id']} at index {index}")
        if row.get("memory_context_source") in ("self", "pred"):
            snapshot = row["memory_context_items"]
        else:
            snapshot = bank
        present = {}
        for note in snapshot:
            key = _note_key(note)
            written = active.get(key, seen_at.get(key[:2]))
            if written is None:
                raise ValueError(f"Note without earlier model emission at {task['dataset_id']}::{index}")
            present[key] = written
        active = present
        if index in selected:
            result[index] = [dict(note, written_index=active[_note_key(note)]) for note in snapshot]
            if len(result) == len(selected):
                break
        parsed = row["pred_parsed"]
        for field, source in (("memory_update", "pred_memory_update"), ("evidence", "pred_evidence")):
            for item in parsed.get(field) or []:
                if isinstance(item, dict):
                    text = item.get("content") or item.get("value") or item.get("text")
                    if text:
                        seen_at[source, trim_memory_content(text)] = index
        update_memory(bank, parsed, step["step_id"])
    if selected != result.keys():
        raise ValueError(f"Incomplete trajectory for {task['dataset_id']}")
    return result


def _facts_before(trace, index):
    return [
        dict(content=item["content"], source_step=step["step_id"], source="memory_checkpoint", written_index=i)
        for i, step in enumerate(trace[:index])
        for item in step.get("memory_checkpoint") or []
        if isinstance(item.get("content"), str) and item["content"].strip()
    ]


def _native_profile(model):
    # The choice evaluation uses mobile_use for tool readers and nested JSON for MAI-UI.
    return "maiui" if infer_profile_name(model) == "maiui" else "guiowl15"


def _choice_gui_prompts(model, goal, history):
    profile = _native_profile(model)
    system = build_system_prompt(profile, goal, history, "action_only")
    if model.startswith("GUI-Owl-"):
        original = (
            'Return exactly:\n<thinking>one short sentence</thinking>\n'
            '<tool_call>{"name":"mobile_use","arguments":{...}}</tool_call>\n'
            '<conclusion>one short sentence</conclusion>'
        )
        updated = (
            'For every step return exactly in this order:\n'
            'Action: one short imperative describing the next UI action.\n'
            '<tool_call>{"name":"mobile_use","arguments":{...}}</tool_call>\n'
            'Do not output anything outside these two parts. Do not output thinking or conclusion tags.'
        )
        if original not in system:
            raise ValueError("Unrecognized GUI-Owl action prompt")
        system = system.replace(original, updated, 1)
    return system, build_user_prompt(profile, "action_only")


def _prompts(subset, fmt, model, goal, history, case):
    if subset == STRATIFIED:
        profile = infer_profile_name(model)
        return build_system_prompt(profile, goal, history, "joint"), build_user_prompt(profile, "joint"), 512
    if fmt == "gui_action":
        system, user = _choice_gui_prompts(model, goal, history)
        return system, user, 192
    a, b = choice_order(case, fmt)
    user = f"用户任务：{goal}\n此前操作和笔记：\n{history}\n商品 A：{a}\n商品 B：{b}"
    return CHOICE_PROMPT, user, 12


def prepare_requests(subset, model="Qwen3-VL-8B", arms=None, trajectory_predictions_dir=None,
                     annotations_dir=DEFAULT_ANNOTATIONS_DIR, images_dir=DEFAULT_IMAGES_DIR,
                     subsets_dir=DEFAULT_SUBSETS_DIR):
    """Yield requests with relative screenshots and the selected pre-action memory."""
    cases = load_targets(subset, subsets_dir)
    if arms is None:
        arms = [a for a in ARMS[subset] if trajectory_predictions_dir is not None or a not in SELF_ARMS]
    if not arms or set(arms) - set(ARMS[subset]) or len(set(arms)) != len(arms):
        raise ValueError(f"Select distinct arms from {', '.join(ARMS[subset])}")
    with_self = bool(set(arms) & SELF_ARMS)
    if with_self and trajectory_predictions_dir is None:
        raise ValueError("Self-written arms require --trajectory_predictions_dir")
    loader = BenchmarkLoader(annotations_dir, images_dir)
    tasks = _index(loader.tasks, "dataset_id")
    grouped = defaultdict(list)
    for case in cases.values():
        grouped[case["task_id"]].append(case)
    missing = grouped.keys() - tasks.keys()
    if missing:
        raise ValueError(f"Missing annotation for {min(missing)}")
    files = _trajectory_files(trajectory_predictions_dir, set(grouped)) if with_self else {}
    formats = FORMATS if subset == CHOICES else FORMATS[:1]
    for tid, decisions in grouped.items():
        task = tasks[tid]
        trace, goal = task["trace"], task["global_goal"]
        selected = {c["decision_step_index"] for c in decisions}
        banks = _pre_action_banks(files[tid], task, selected) if with_self else {}
        for case in decisions:
            i, cid = case["decision_step_index"], case["case_id"]
            step = trace[i]
            image = step["image_url"]
            if cid != f"{tid}::{i}" or case["decision_step_id"] != step["step_id"]:
                raise ValueError(f"Decision and annotation differ for {cid}")
            if not loader.get_image_path(image).is_file():
                raise FileNotFoundError(f"Missing screenshot {image}")
            if subset == STRATIFIED and (
                step["action"] != case["reference_action"] or task["device_resolution"] != case["device_resolution"]
            ):
                raise ValueError(f"Action target or resolution differs for {cid}")
            if subset == CHOICES:
                earlier = {s["step_id"]: s["image_url"] for s in trace[:i]}
                if (image != case["image_path"] or goal != case["goal"] or
                    [earlier.get(s) for s in case["source_steps"]] != case["source_image_paths"] or
                    any(r["source_step"] not in case["source_steps"] for r in case["fact_records"])):
                    raise ValueError(f"Choice case and source pages differ for {cid}")
            past = loader.get_action_history_text(task, i, max_history_actions=20)
            for arm in arms:
                if arm == "empty":
                    notes = []
                elif arm == "selective_top3_self":
                    notes = top_three(banks[i], goal, trace[max(0, i - 3):i])
                elif arm in SELF_ARMS:
                    notes = banks[i]
                elif arm == "verified_facts":
                    notes = _facts_before(trace, i)
                else:
                    notes = [
                        dict(source_step=record["source_step"], content=line)
                        for record, line in zip(case["fact_records"], case[arm], strict=True)
                    ]
                history = append_memory_context(past, notes)
                for fmt in formats:
                    system, user, cap = _prompts(subset, fmt, model, goal, history, case)
                    prefix = "T5" if subset == STRATIFIED else "T7"
                    yield dict(
                        subset=subset, model=model, case_id=cid, task_id=tid, decision_step_index=i,
                        decision_step_id=step["step_id"], suite=case["suite"], source_group=case["source_group"],
                        stratum=case.get("stratum") or case["visibility_stratum"], image_path=image,
                        request_id="|".join((prefix, model, cid, arm, fmt)), arm=arm, format=fmt,
                        system=system, user=user, memory_items=notes, temperature=0, seed=20261129, max_tokens=cap,
                    )


MOBILE_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
JSON_FENCE = re.compile(r"```(?:json|text)?[ \t]*\r?\n(.*?)\r?\n?```", re.DOTALL | re.IGNORECASE)
CHOICE_LETTER = re.compile(
    r"(?:(?:option|choice|answer|选项|选择|答案)\s*:?\s*)?(?:([ab])|\(([ab])\))[.)、。!]?",
    re.IGNORECASE,
)
CHOICE_WRAPPER = re.compile(
    r"(?P<marker>\*\*|`)(?P<marked>.+?)(?P=marker)|<answer>(?P<tagged>.*?)</answer>",
    re.IGNORECASE,
)
SYSTEM_BUTTONS = {"Back": "press_back", "Home": "press_home", "Enter": "press_enter"}


def valid_point(value):
    return (
        isinstance(value, list) and len(value) == 2
        and all(type(item) in (int, float) and 0 <= item <= 1000 for item in value)
    )


def failed(error):
    return {"type": "FAILED", "args": {}, "parse_error": error}


def unwrapped_text(text):
    text = text.strip()
    match = JSON_FENCE.fullmatch(text)
    return match[1].strip() if match else text


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def parse_mobile_action(text):
    """Read exactly one complete mobile_use tool call."""
    calls = MOBILE_CALL.findall(text)
    if len(calls) != 1:
        return failed("expected_one_mobile_use_call")
    try:
        payload = json.loads(calls[0], object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return failed("invalid_mobile_use_json")
    if (not isinstance(payload, dict) or payload.get("name") != "mobile_use"
            or not isinstance(payload.get("arguments"), dict)):
        return failed("invalid_mobile_use_json")

    action = payload["arguments"]
    kind = action.get("action")
    if kind in ("click", "long_press"):
        point = action.get("coordinate")
        if valid_point(point):
            return {"type": kind, "args": {"point": point}}
        return failed("invalid_click_coordinate")
    if kind == "swipe":
        start, end = action.get("coordinate"), action.get("coordinate2")
        if valid_point(start) and valid_point(end):
            args = {"point": start, "end_point": end}
            for field in ("direction", "content_direction", "gesture_direction"):
                if field in action:
                    args[field] = action[field]
            return apply_scroll_direction_contract({"type": "scroll", "args": args})
        return failed("invalid_swipe_coordinates")
    if kind == "system_button":
        button = action.get("button")
        if isinstance(button, str) and button in SYSTEM_BUTTONS:
            return {"type": SYSTEM_BUTTONS[button], "args": {}}
        return failed("invalid_system_button")
    if kind == "type" and isinstance(action.get("text"), str):
        return {"type": "type", "args": {"content": action["text"]}}
    if kind == "terminate" and action.get("status") in ("success", "failure"):
        return {"type": "finished", "args": {"status": action["status"], "content": action.get("text", "")}}
    return failed("invalid_mobile_use_action")


def parse_native_action(model, text):
    """Return a canonical action with native normalized coordinates in args.point."""
    if _native_profile(model) != "maiui":
        return parse_mobile_action(text)

    # MAI-UI's prompt requires a complete nested action object. Keep its raw
    # normalized coordinates, like the history scorer does for mobile_use.
    raw = unwrapped_text(text)
    try:
        payload = json.loads(raw, object_pairs_hook=unique_object)
        action = payload.get("action") if isinstance(payload, dict) else None
        if not isinstance(action, dict) or not isinstance(action.get("type"), str):
            return failed("expected_nested_action_object")
        action_name = action["type"].strip().lower().replace("-", "_").replace(" ", "_")
        kind = ACTION_ALIASES.get(action_name)
        if kind in ("click", "long_press"):
            point = action.get("point")
            if valid_point(point):
                return {"type": kind, "args": {"point": point}}
            return failed("invalid_click_coordinate")
        return parse_model_output(
            json.dumps({"action": action}), parser_version=ROUTE_C_SHARED_TRANSPORT_V1,
            model_family="maiui",
        )
    except (TypeError, ValueError, OverflowError, RecursionError):
        return failed("invalid_action_json")


def parse_choice(text):
    """Extract a single explicit displayed option letter."""
    text = unicodedata.normalize("NFKC", unwrapped_text(text))
    try:
        value = json.loads(text, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        value = text
    if isinstance(value, dict):
        options = [choice for key, choice in value.items() if key.casefold() in {"choice", "option", "answer"}]
        if len(options) != 1:
            return None
        value = options[0]
    if not isinstance(value, str):
        return None
    value = value.strip()
    wrapper = CHOICE_WRAPPER.fullmatch(value)
    if wrapper:
        value = (wrapper["marked"] or wrapper["tagged"]).strip()
    match = CHOICE_LETTER.fullmatch(value)
    return (match[1] or match[2]).upper() if match else None


def score_replay_action(model, text, target):
    """Match the joint reply to any accepted reference action at this decision."""
    size = target["device_resolution"]
    absolute = any(hint in model.lower() for hint in ("ui-venus-navi-7b", "qwen2.5-vl", "qwenvl2_5", "ui-tars-1.5"))
    try:
        parsed = parse_compatible(
            text, image_width=size["width"], image_height=size["height"],
            is_absolute_coords=absolute, model_family=infer_profile_name(model),
        )
    except (AttributeError, TypeError, ValueError, OverflowError, RecursionError):
        parsed = failed("invalid_joint_action")
    if parsed.get("parse_error"):
        return parsed, False, parsed["parse_error"]
    correct, reason = check_correctness(parsed, {"action": target["reference_action"]})
    return parsed, correct, reason


def gui_outcome(parsed, case):
    if parsed.get("parse_error") or parsed["type"] == "FAILED":
        return "invalid"
    if parsed["type"] != "click":
        return "other_action"
    point = parsed["args"].get("point")
    if not point:
        return "invalid"
    for side in ("target", "alt"):
        if any(point_in_bbox(point, box) for box in case[side + "_control_boxes_1000"]):
            return side + "_control"
    for side in ("target", "alt"):
        if point_in_bbox(point, case[side + "_row_bbox_1000"]):
            return side + "_row_only"
    return "other_click"


def _identity(row):
    return {field: row[field] for field in IDENTITY}


def _compact(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _manifest_digest(row):
    payload = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _check_response(row, request):
    if _identity(row) != _identity(request) or not isinstance(row["response_text"], str):
        raise ValueError(f"Response identity or content differs for {row.get('request_id')}")
    if row["status"] != "ok" or not row["response_text"].strip():
        raise ValueError(f"Unsuccessful response for {row['request_id']}")
    if "request_sha256" in row and row["request_sha256"] != _manifest_digest(request):
        raise ValueError(f"Response belongs to a different manifest for {row['request_id']}")


def _score_stratified(model, arms, targets, responses):
    details, summary = [], []
    scores = {}
    for cid, case in targets.items():
        for arm in arms:
            response = responses[cid, arm, "gui_action"]
            parsed, correct, reason = score_replay_action(model, response["response_text"], case)
            row = dict(
                **_identity(response), stratum=case["stratum"], suite=case["suite"],
                correct=bool(correct), reason=reason, predicted_action_type=parsed["type"],
                predicted_args=parsed["args"], parse_error=parsed.get("parse_error"),
            )
            details.append(row)
            scores[cid, arm] = bool(correct)
    for arm in arms:
        for stratum in ("comparative_choice", "routine_ui", "terminal", "all_389"):
            ids = [cid for cid, c in targets.items() if stratum == "all_389" or c["stratum"] == stratum]
            n = len(ids)
            correct = sum(scores[cid, arm] for cid in ids)
            diffs = [scores[cid, arm] - scores[cid, "empty"] for cid in ids] if "empty" in arms else []
            paired = diffs and stratum in ("comparative_choice", "routine_ui")
            summary.append(dict(
                model=model, arm=arm, stratum=stratum, n=n, correct=correct, accuracy_pct=100 * correct / n,
                gains=diffs.count(1) if paired else None, losses=diffs.count(-1) if paired else None,
                delta_pp=100 * sum(diffs) / n if diffs else None,
            ))
    return summary, details


def _score_choices(model, arms, cases, responses):
    details, summary = [], []
    scored = {}
    for cid, case in cases.items():
        for arm in arms:
            gui = responses[cid, arm, "gui_action"]
            parsed = parse_native_action(model, gui["response_text"])
            row = dict(
                model=model, arm=arm, case_id=cid, task_id=case["task_id"],
                decision_step_index=case["decision_step_index"], suite=case["suite"],
                visibility_stratum=case["visibility_stratum"], gui_outcome=gui_outcome(parsed, case),
                gui_action_type=parsed["type"], gui_point_1000=parsed["args"].get("point"),
                gui_parse_error=parsed.get("parse_error"), gui_request_id=gui["request_id"],
            )
            for fmt in FORMATS[1:]:
                response = responses[cid, arm, fmt]
                letter = parse_choice(response["response_text"])
                outcome = "invalid"
                if letter in ("A", "B"):
                    picked = choice_order(case, fmt)["AB".index(letter)]
                    outcome = "target" if picked == case["target_product_name"] else "alt"
                row[fmt] = outcome
                row[fmt + "_letter"] = letter
                row[fmt + "_request_id"] = response["request_id"]
            for side in ("target", "alt"):
                row["both_orders_" + side] = all(row[fmt] == side for fmt in FORMATS[1:])
            details.append(row)
            scored[cid, arm] = row

    for name, visibility in COHORTS.items():
        ids = [cid for cid, c in cases.items() if visibility is None or c["visibility_stratum"] == visibility]
        n = len(ids)
        for arm in arms:
            group = [scored[cid, arm] for cid in ids]
            gui = Counter(r["gui_outcome"] for r in group)
            both = sum(r["both_orders_target"] for r in group)
            ab, ba = (sum(r[fmt] == "target" for r in group) for fmt in FORMATS[1:])
            row = dict(
                model=model, arm=arm, stratum=name, n=n,
                both_orders_target_hits=both, both_orders_target_pct=100 * both / n,
                ab_target_hits=ab, ba_target_hits=ba, mean_order_target_pct=100 * (ab + ba) / (2 * n),
                control_target_hits=gui["target_control"], control_target_pct=100 * gui["target_control"] / n,
                row_only_target_hits=gui["target_row_only"], both_orders_alt_hits=None, control_alt_hits=None,
                both_orders_switched_from_verified=None, both_orders_switched_from_verified_denominator=None,
                control_switched_from_verified=None, control_switched_from_verified_denominator=None,
            )
            if arm == "counterfactual_swapped_facts":
                row.update(both_orders_alt_hits=sum(r["both_orders_alt"] for r in group),
                           control_alt_hits=gui["alt_control"])
                if "verified_source_facts" in arms:
                    verified = [scored[cid, "verified_source_facts"] for cid in ids]
                    pairs = list(zip(verified, group))
                    row.update(
                        both_orders_switched_from_verified=sum(a["both_orders_target"] and b["both_orders_alt"]
                                                               for a, b in pairs),
                        both_orders_switched_from_verified_denominator=sum(a["both_orders_target"] for a in verified),
                        control_switched_from_verified=sum(a["gui_outcome"] == "target_control"
                                                           and b["gui_outcome"] == "alt_control" for a, b in pairs),
                        control_switched_from_verified_denominator=sum(a["gui_outcome"] == "target_control" for a in verified),
                    )
            summary.append(row)
    return summary, details


def score_responses(manifest, responses, subsets_dir=DEFAULT_SUBSETS_DIR):
    """Score the complete case-by-arm grid for one model and one subset."""
    requests = _index(manifest, "request_id")
    results = _index(responses, "request_id")
    if not requests or requests.keys() != results.keys():
        raise ValueError("Responses must cover every manifest request exactly once")
    subsets = {r["subset"] for r in requests.values()}
    models = {r["model"] for r in requests.values()}
    if len(subsets) != 1 or len(models) != 1:
        raise ValueError("Expected one model and one subset per manifest")
    subset, model = subsets.pop(), models.pop()
    cases = load_targets(subset, subsets_dir)
    arms = tuple(dict.fromkeys(r["arm"] for r in requests.values()))
    if set(arms) - set(ARMS[subset]):
        raise ValueError("Unknown memory arm")
    formats = FORMATS if subset == CHOICES else FORMATS[:1]
    remaining = {(cid, arm, fmt) for cid in cases for arm in arms for fmt in formats}
    by_condition = {}
    for request_id, request in requests.items():
        cid, arm, fmt = key = tuple(request[k] for k in ("case_id", "arm", "format"))
        if key not in remaining:
            raise ValueError(f"Unexpected or duplicate condition {key}")
        remaining.remove(key)
        case = cases[cid]
        prefix = "T5" if subset == STRATIFIED else "T7"
        if request_id != "|".join((prefix, model, cid, arm, fmt)) or any(
            request[k] != case[k] for k in ("task_id", "decision_step_index", "decision_step_id", "suite", "source_group")
        ):
            raise ValueError(f"Manifest identity differs for {key}")
        if subset == CHOICES and request["image_path"] != case["image_path"]:
            raise ValueError(f"Choice screenshot differs for {cid}")
        if fmt in FORMATS[1:]:
            a, b = choice_order(case, fmt)
            if (request["system"] != CHOICE_PROMPT or
                request["user"].splitlines()[-2:] != [f"商品 A：{a}", f"商品 B：{b}"]):
                raise ValueError(f"Choice prompt differs for {key}")
        _check_response(results[request_id], request)
        by_condition[key] = results[request_id]
    if remaining:
        raise ValueError(f"Missing {len(remaining)} experimental conditions in manifest")
    scorer = _score_choices if subset == CHOICES else _score_stratified
    return scorer(model, arms, cases, by_condition)


@contextmanager
def _atomic_output(path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_jsonl(path, rows):
    n = 0
    with _atomic_output(path) as stream:
        for row in rows:
            stream.write(_compact(row) + "\n")
            n += 1
    return n


@lru_cache(maxsize=12)
def _image_uri(images, relative):
    data = image_path(images, relative).read_bytes()
    if data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif data.startswith(b"\x89PNG"):
        mime = "image/png"
    else:
        raise ValueError(f"Expected JPEG or PNG screenshot {relative}")
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def _complete(row, base_url, api_key, images, served_model, timeout, attempts):
    body = dict(
        model=served_model or row["model"], temperature=row["temperature"],
        seed=row["seed"], max_tokens=row["max_tokens"],
        messages=[
            {"role": "system", "content": row["system"]},
            {"role": "user", "content": [
                {"type": "text", "text": row["user"]},
                {"type": "image_url", "image_url": {"url": _image_uri(images, row["image_path"])}},
            ]},
        ],
    )
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    request = Request(base_url.rstrip("/") + "/chat/completions", _compact(body).encode(), headers=headers)
    for attempt in range(attempts):
        try:
            with urlopen(request, timeout=timeout) as stream:
                payload = json.load(stream)
            choice, = payload["choices"]
            result = dict(
                **_identity(row), served_model=body["model"], request_sha256=_manifest_digest(row),
                response_text=choice["message"]["content"], finish_reason=choice.get("finish_reason"),
                usage=payload.get("usage") or {}, status="ok",
            )
            _check_response(result, row)
            return result
        except HTTPError as error:
            with error:
                detail = f"HTTP {error.code}"
                if error.code not in (408, 429) and error.code < 500:
                    break
        except (OSError, HTTPException, ValueError, TypeError, KeyError) as error:
            detail = type(error).__name__
        if attempt + 1 < attempts:
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"{row['request_id']}: {detail}")


def _resume_records(stream, requests, served_model):
    stream.seek(0)
    completed = {}
    while line := stream.readline():
        if not line.endswith(b"\n"):
            if not stream.writable():
                raise ValueError("Incomplete trailing line in finalized responses")
            stream.truncate(stream.tell() - len(line))
            break
        row = json.loads(line)
        rid = row["request_id"]
        if rid in completed or rid not in requests:
            raise ValueError(f"Unexpected saved request {rid}")
        request = requests[rid]
        _check_response(row, request)
        if row.get("served_model") != (served_model or request["model"]):
            raise ValueError(f"Saved response used a different served model for {rid}")
        completed[rid] = row
    return completed


def run_manifest(manifest, output, *, images_dir=DEFAULT_IMAGES_DIR, base_url=None, api_key=None,
                 served_model=None, workers=8, timeout=120, attempts=3):
    """Run independent screenshot requests concurrently. Resume successful calls after interruption."""
    base = base_url or os.environ.get("MCS_API_BASE") or os.environ.get("OPENAI_BASE_URL")
    key = api_key or os.environ.get("MCS_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not base:
        raise ValueError("Set OPENAI_BASE_URL or MCS_API_BASE, or pass --base_url")
    if min(workers, timeout, attempts) <= 0:
        raise ValueError("Workers, timeout and attempts must be positive")
    requests = _index(read_jsonl(manifest), "request_id")
    if not requests:
        raise ValueError("Empty request manifest")
    for rid, row in requests.items():
        if (not isinstance(rid, str) or not rid or row.get("temperature") != 0 or
            type(row.get("seed")) is not int or type(row.get("max_tokens")) is not int or row["max_tokens"] < 1):
            raise ValueError(f"Unexpected decoding settings or request ID {rid!r}")
        for field in (*IDENTITY, "image_path", "user", "system"):
            if field not in row:
                raise ValueError(f"Missing {field} for request {rid}")
    output = Path(output)
    journal = output.with_name(output.name + ".partial")
    lock = output.with_name(output.name + ".lock")
    if Path(manifest).resolve() in (output.resolve(), journal.resolve(), lock.resolve()):
        raise ValueError("Responses and manifest need separate paths")
    output.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as guard:
        if os.name == "nt":
            import msvcrt
            guard.seek(0)
            msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            with output.open("rb") as stream:
                completed = _resume_records(stream, requests, served_model)
            if completed.keys() != requests.keys():
                raise ValueError(f"Incomplete final response file {output}")
            return len(completed)
        with journal.open("a+b", buffering=0) as stream:
            completed = _resume_records(stream, requests, served_model)
            errors = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                pending = [
                    pool.submit(_complete, r, base, key, images_dir, served_model, timeout, attempts)
                    for rid, r in requests.items() if rid not in completed
                ]
                for future in as_completed(pending):
                    try:
                        row = future.result()
                    except (OSError, RuntimeError, ValueError) as error:
                        errors.append(str(error))
                        continue
                    stream.write((_compact(row) + "\n").encode())
                    completed[row["request_id"]] = row
            if errors:
                raise RuntimeError(f"{len(errors)} incomplete requests. First error: {errors[0]}. "
                                   "Repeat run to resume.")
        count = write_jsonl(output, (completed[rid] for rid in requests))
        journal.unlink()
        return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Build a single-image replay manifest")
    prep.add_argument("--subset", choices=ARMS, required=True)
    prep.add_argument("--model", default="Qwen3-VL-8B")
    prep.add_argument("--arms", nargs="+", help="Memory arms (default: all available)")
    prep.add_argument("--trajectory_predictions_dir", type=Path, help="Core81 run containing step_predictions.jsonl")
    prep.add_argument("--annotations_dir", type=Path, default=DEFAULT_ANNOTATIONS_DIR)
    prep.add_argument("--images_dir", type=Path, default=DEFAULT_IMAGES_DIR)
    prep.add_argument("--subsets_dir", type=Path, default=DEFAULT_SUBSETS_DIR)
    prep.add_argument("--output", type=Path, required=True, help="Request manifest JSONL")

    run = commands.add_parser("run", help="Run a manifest against an OpenAI-compatible API")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True, help="Response JSONL")
    run.add_argument("--images_dir", type=Path, default=DEFAULT_IMAGES_DIR)
    run.add_argument("--base_url", help="API base URL (MCS_API_BASE or OPENAI_BASE_URL)")
    run.add_argument("--api_key", help="API key (MCS_API_KEY or OPENAI_API_KEY)")
    run.add_argument("--served_model", help="Deployment model ID if different from the manifest model")
    run.add_argument("--workers", type=int, default=8)
    run.add_argument("--timeout", type=float, default=120)
    run.add_argument("--attempts", type=int, default=3)

    score = commands.add_parser("score", help="Score all responses for one model and subset")
    score.add_argument("--manifest", type=Path, required=True)
    score.add_argument("--responses", type=Path, required=True)
    score.add_argument("--subsets_dir", type=Path, default=DEFAULT_SUBSETS_DIR)
    score.add_argument("--output_dir", type=Path, required=True)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command == "prepare":
            output = args.pop("output")
            count = write_jsonl(output, prepare_requests(**args))
            print(f"Wrote {count} requests to {output}")
        elif command == "run":
            count = run_manifest(**args)
            print(f"Completed {count} requests in {args['output']}")
        else:
            out = args["output_dir"]
            outputs = {out / "summary.json", out / "summary.csv", out / "per_case.jsonl"}
            inputs = {args["manifest"].resolve(), args["responses"].resolve()}
            if any(path.resolve() in inputs for path in outputs):
                raise ValueError("Choose a scoring directory that keeps the input files intact")
            summary, details = score_responses(read_jsonl(args["manifest"]), read_jsonl(args["responses"]), args["subsets_dir"])
            with _atomic_output(out / "summary.json") as stream:
                json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
            with _atomic_output(out / "summary.csv") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
                writer.writeheader()
                writer.writerows(summary)
            write_jsonl(out / "per_case.jsonl", details)
            print(f"Scored {len(details)} case-arm pairs in {out}")
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
