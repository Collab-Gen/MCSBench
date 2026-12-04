"""Parse joint JSON, native actions and tool calls, and match annotated alternatives."""

import ast
import copy
import json
import re
from difflib import SequenceMatcher
from functools import lru_cache
from math import isfinite
from typing import Any, Dict, Iterable, List, Optional, Tuple


COMPLETE_FIELDS_VERSION = "structured_compat_20261114_v3_complete_fields"
ANNOTATION_KEYS = {"evidence", "evidences", "memory_update", "memory", "reason", "thought"}
ACTION_KEYS = ("type", "args", "parse_error", "scroll_contract")


POINT_KEYS = ("start_point", "point", "start_box", "coordinate", "coordinates")
END_POINT_KEYS = ("end_point", "end_box", "coordinate2")

# Versioned semantic contract for distance-aware scroll outputs.
#
# Model-facing fields:
#   start_point, end_point, content_direction
# Evaluator-derived field:
#   gesture_direction
#
# Gold SCROLL_* labels describe the content/page direction.  Finger motion is the
# opposite direction: [500, 800] -> [500, 200] is gesture=up, content=down.
SCROLL_DIRECTION_CONTRACT_VERSION = "mcs-scroll-v2-2026-07-31"
SCROLL_MODEL_OUTPUT_FIELDS = ("start_point", "end_point", "content_direction")
SCROLL_DIRECTIONS = {"up", "down", "left", "right"}
ROUTE_C_SHARED_TRANSPORT_V1 = "route_c_shared_transport_v1"
ACTION_ADAPTER_20261023_V1 = "action_adapter_20261023_v1"
OPPOSITE_DIRECTION = {
    "up": "down",
    "down": "up",
    "left": "right",
    "right": "left",
}

ACTION_ALIASES = {
    "tap": "click",
    "click": "click",
    "long_press": "long_press",
    "longpress": "long_press",
    "input": "type",
    "type": "type",
    "type_text": "type",
    "enter_text": "type",
    "scroll": "scroll",
    "scroll_down": "scroll",
    "scroll_up": "scroll",
    "scroll_left": "scroll",
    "scroll_right": "scroll",
    "swipe": "scroll",
    "swipe_down": "scroll",
    "swipe_up": "scroll",
    "swipe_left": "scroll",
    "swipe_right": "scroll",
    "drag": "scroll",
    "drag_down": "scroll",
    "drag_up": "scroll",
    "drag_left": "scroll",
    "drag_right": "scroll",
    "back": "press_back",
    "press_back": "press_back",
    "home": "press_home",
    "press_home": "press_home",
    "enter": "press_enter",
    "press_enter": "press_enter",
    "task_complete": "finished",
    "finish": "finished",
    "finished": "finished",
    "done": "finished",
    "stop": "finished",
    "answer": "finished",
    "final_answer": "finished",
    "terminate": "finished",
    "wait": "wait",
}


def normalize_text(text: Any) -> str:
    return _normalize_string("" if text is None else str(text))


@lru_cache(maxsize=4096)
def _normalize_string(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[，。、“”‘’\"'`·：:；;！!？?\[\]{}()（）<>《》/\\|_-]", "", text)
    return text


def text_similarity(a: Any, b: Any) -> float:
    na = normalize_text(a)
    nb = normalize_text(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    if na in nb or nb in na:
        return 1.0
    return SequenceMatcher(None, na, nb).ratio()


def text_matches(expected: Any, actual: Any, threshold: float = 0.78) -> bool:
    expected_norm = normalize_text(expected)
    actual_norm = normalize_text(actual)
    if not expected_norm:
        return True
    if not actual_norm:
        return False
    if expected_norm in actual_norm or actual_norm in expected_norm:
        return True

    expected_nums = re.findall(r"\d+(?:\.\d+)?", str(expected))
    if expected_nums and all(num in str(actual) for num in expected_nums):
        return True

    # Even perfect alignment of the shorter string cannot exceed this bound.
    if 2 * min(len(expected_norm), len(actual_norm)) < threshold * (
        len(expected_norm) + len(actual_norm)
    ):
        return False
    return SequenceMatcher(None, expected_norm, actual_norm).ratio() >= threshold


def _numbers(text: Any) -> List[float]:
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", str(text))]


def _normalize_coord_value(value: float, axis_size: int, is_absolute_coords: bool) -> int:
    if is_absolute_coords == "pixels":
        return int(round(value * 1000 / axis_size))
    if is_absolute_coords == "normalized":
        return int(round(value))
    if value <= 1:
        return int(round(value * 1000))
    if is_absolute_coords and axis_size > 0 and value > 1000:
        return int(round((value / axis_size) * 1000))
    return int(round(value))


def _normalize_point(
    point: Iterable[float],
    image_width: int,
    image_height: int,
    is_absolute_coords: bool,
) -> Optional[List[int]]:
    vals = list(point)
    if len(vals) < 2:
        return None
    if not all(type(x) in (int, float) and isfinite(x) for x in vals[:2]):
        raise ValueError("Coordinates must be finite numbers")
    x = _normalize_coord_value(vals[0], image_width, is_absolute_coords)
    y = _normalize_coord_value(vals[1], image_height, is_absolute_coords)
    return [x, y]


def _normalize_bbox(
    bbox: Iterable[float],
    image_width: int,
    image_height: int,
    is_absolute_coords: bool,
) -> Optional[List[int]]:
    vals = list(bbox)
    if len(vals) < 4:
        return None
    if not all(type(x) in (int, float) and isfinite(x) for x in vals[:4]):
        raise ValueError("Coordinates must be finite numbers")
    x1 = _normalize_coord_value(vals[0], image_width, is_absolute_coords)
    y1 = _normalize_coord_value(vals[1], image_height, is_absolute_coords)
    x2 = _normalize_coord_value(vals[2], image_width, is_absolute_coords)
    y2 = _normalize_coord_value(vals[3], image_height, is_absolute_coords)
    x1, x2 = sorted((max(0, min(1000, x1)), max(0, min(1000, x2))))
    y1, y2 = sorted((max(0, min(1000, y1)), max(0, min(1000, y2))))
    if x1 == x2 or y1 == y2:
        return None
    return [x1, y1, x2, y2]


def _extract_bbox_from_value(
    value: Any,
    image_width: int,
    image_height: int,
    is_absolute_coords: bool,
) -> Optional[List[int]]:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return _normalize_bbox(value, image_width, image_height, is_absolute_coords)
    nums = _numbers(value)
    return _normalize_bbox(nums, image_width, image_height, is_absolute_coords)


def _bbox_center(bbox: List[int]) -> List[int]:
    return [(bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2]


def _extract_point_from_value(
    value: Any,
    image_width: int,
    image_height: int,
    is_absolute_coords: bool,
) -> Optional[List[int]]:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return _normalize_point(value, image_width, image_height, is_absolute_coords)
    nums = _numbers(value)
    return _normalize_point(nums, image_width, image_height, is_absolute_coords)


def _extract_xy_point_from_mapping(
    value: Dict[str, Any],
    image_width: int,
    image_height: int,
    is_absolute_coords: bool,
) -> Optional[List[int]]:
    x = value.get("x")
    y = value.get("y")
    if x is None or y is None:
        return None
    try:
        return _normalize_point([float(x), float(y)], image_width, image_height, is_absolute_coords)
    except (TypeError, ValueError):
        return None


def _extract_content_from_call(action_str: str) -> str:
    match = re.search(r"(?:content|text)\s*=\s*(['\"])(.*?)\1", action_str, re.DOTALL)
    if match:
        return match.group(2)
    return ""


def infer_gesture_direction(start: Optional[List[int]], end: Optional[List[int]]) -> str:
    """Derive finger/gesture direction from normalized start/end points."""
    if not start or not end:
        return ""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    if abs(dx) > abs(dy):
        return "right" if dx > 0 else "left"
    if abs(dy) > 0:
        return "down" if dy > 0 else "up"
    return ""


def content_direction_from_gesture(gesture_direction: Any) -> str:
    """Map finger motion to the opposite content/page browsing direction."""
    value = str(gesture_direction or "").strip().lower()
    return OPPOSITE_DIRECTION.get(value, "")


def _canonical_direction(value: Any) -> str:
    direction = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    for prefix in ("scroll_", "swipe_", "drag_", "content_", "gesture_"):
        if direction.startswith(prefix):
            direction = direction[len(prefix) :]
            break
    return direction if direction in SCROLL_DIRECTIONS else ""


def _valid_scroll_point(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value)
        and all(0 <= item <= 1000 for item in value)
    )


def apply_scroll_direction_contract(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """Attach the v2 scroll contract and canonicalize scroll direction semantics.

    Direction-only historical outputs remain usable.  When two endpoints are
    present, however, they are authoritative: the evaluator derives gesture
    direction, maps it to content direction, and fails closed if an explicit
    content direction conflicts with the coordinates.
    """
    if parsed.get("type") not in {"scroll", "swipe", "drag"}:
        return parsed
    existing_contract = parsed.get("scroll_contract")
    if (
        isinstance(existing_contract, dict)
        and existing_contract.get("version") == SCROLL_DIRECTION_CONTRACT_VERSION
    ):
        return parsed

    parsed["type"] = "scroll"
    args = parsed.setdefault("args", {})
    start = args.get("start_point")
    if start is None:
        start = args.get("point")
    end = args.get("end_point")

    if start is not None:
        args["start_point"] = start
        args["point"] = start  # Compatibility alias for the current evaluator/exporter.

    explicit_content_raw = args.get("content_direction")
    if explicit_content_raw is None:
        explicit_content_raw = args.get("direction")
    explicit_content = _canonical_direction(explicit_content_raw)
    type_content_raw = args.pop("_action_type_content_direction", None)
    type_content = _canonical_direction(type_content_raw)
    if type_content:
        args["action_type_content_direction"] = type_content

    reported_gesture_raw = args.get("gesture_direction")
    reported_gesture = _canonical_direction(reported_gesture_raw)
    errors: List[str] = []
    endpoint_state = "absent"
    derived_gesture = ""
    derived_content = ""

    if start is not None or end is not None:
        endpoint_state = "partial"
    if start is not None and end is not None:
        endpoint_state = "complete"
        if not _valid_scroll_point(start) or not _valid_scroll_point(end):
            errors.append("invalid_endpoints")
        else:
            derived_gesture = infer_gesture_direction(start, end)
            if not derived_gesture:
                errors.append("zero_length_endpoints")
            else:
                derived_content = content_direction_from_gesture(derived_gesture)

    if explicit_content_raw is not None and not explicit_content:
        errors.append("invalid_content_direction")
    if type_content_raw is not None and not type_content:
        errors.append("invalid_action_type_content_direction")
    if type_content and explicit_content and type_content != explicit_content:
        errors.append("action_type_conflicts_with_content_direction")
    if reported_gesture_raw is not None and not reported_gesture:
        errors.append("invalid_reported_gesture_direction")

    if derived_content:
        if explicit_content and explicit_content != derived_content:
            errors.append("content_direction_conflicts_with_endpoints")
        if reported_gesture and reported_gesture != derived_gesture:
            errors.append("gesture_direction_conflicts_with_endpoints")

        # Coordinates are authoritative.  Keep the model-reported value only for
        # auditing; it never overwrites the evaluator-derived canonical value.
        if explicit_content_raw is not None:
            args["reported_content_direction"] = str(explicit_content_raw).lower()
        if reported_gesture_raw is not None:
            args["reported_gesture_direction"] = str(reported_gesture_raw).lower()
        args["gesture_direction"] = derived_gesture
        args["content_direction"] = derived_content
        args["direction"] = derived_content
    elif explicit_content:
        args["content_direction"] = explicit_content
        args["direction"] = explicit_content

    mode = "endpoint_v2" if endpoint_state == "complete" else "legacy_direction_only"
    if endpoint_state == "partial":
        mode = "legacy_single_point_direction"
    parsed["scroll_contract"] = {
        "version": SCROLL_DIRECTION_CONTRACT_VERSION,
        "mode": mode,
        "endpoint_state": endpoint_state,
        "endpoint_valid": endpoint_state == "complete"
        and not any(error in {"invalid_endpoints", "zero_length_endpoints"} for error in errors),
        "valid": not errors,
        "errors": errors,
    }
    if errors:
        previous_error = parsed.get("parse_error")
        contract_error = "scroll_contract:" + ",".join(errors)
        parsed["parse_error"] = (
            f"{previous_error}; {contract_error}" if previous_error else contract_error
        )
    return parsed


def _direction_from_action_type(action_type: Any) -> str:
    if isinstance(action_type, list):
        action_type = action_type[0] if action_type else ""
    key = str(action_type or "").strip().lower().replace("-", "_").replace(" ", "_")
    for prefix in ("scroll", "swipe", "drag"):
        for direction in ("down", "up", "left", "right"):
            if key == f"{prefix}_{direction}":
                return direction
    return ""


def _canonical_button(button: Any) -> str:
    value = str(button or "").strip().lower()
    if value in {"back", "press_back", "返回"}:
        return "press_back"
    if value in {"home", "press_home", "桌面", "主页"}:
        return "press_home"
    if value in {"enter", "return", "press_enter", "回车"}:
        return "press_enter"
    return "system_button"


def _from_tool_call(
    output_text: str,
    image_width: int,
    image_height: int,
    is_absolute_coords: bool,
) -> Optional[Dict[str, Any]]:
    match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", output_text, re.DOTALL)
    if not match:
        return None
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None

    if not isinstance(payload, dict):
        return None
    args = payload.get("arguments") or payload.get("args") or {}
    if not isinstance(args, dict):
        return None
    action = str(args.get("action") or payload.get("action") or "").lower()
    canonical_action = _canonical_action_type(action)
    parsed = {"type": canonical_action or "FAILED", "args": {}, "raw": output_text}

    if parsed["type"] in {"click", "long_press"}:
        point = _extract_point_from_value(
            args.get("coordinate") or args.get("point"),
            image_width,
            image_height,
            is_absolute_coords,
        )
        if point:
            parsed["args"]["point"] = point
    elif parsed["type"] == "scroll":
        start = _extract_point_from_value(
            args.get("coordinate") or args.get("point") or args.get("start_point"),
            image_width,
            image_height,
            is_absolute_coords,
        )
        end = _extract_point_from_value(
            args.get("coordinate2") or args.get("end_point"),
            image_width,
            image_height,
            is_absolute_coords,
        )
        parsed["type"] = "scroll"
        if start:
            parsed["args"]["point"] = start
        if end:
            parsed["args"]["end_point"] = end
        content_direction = args.get("content_direction") or args.get("direction")
        type_content_direction = _direction_from_action_type(action)
        if not content_direction:
            content_direction = type_content_direction
        if content_direction:
            parsed["args"]["content_direction"] = str(content_direction).lower()
        if type_content_direction:
            parsed["args"]["_action_type_content_direction"] = type_content_direction
        if args.get("gesture_direction") is not None:
            parsed["args"]["gesture_direction"] = str(args.get("gesture_direction")).lower()
    elif parsed["type"] == "type":
        parsed["args"]["content"] = str(args.get("text") or args.get("content") or "")
    elif action in {"answer", "terminate"}:
        parsed["type"] = "finished"
        parsed["args"]["content"] = str(
            args.get("text") or args.get("content") or args.get("status") or ""
        )
        parsed["args"]["status"] = str(args.get("status") or "").lower()
    elif action in {"system_button", "key"}:
        parsed["type"] = _canonical_button(args.get("button") or args.get("text"))
    elif action == "open":
        parsed["type"] = "open_app"
        parsed["args"]["content"] = str(args.get("text") or "")

    return parsed


def _strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def _extract_json_payload(output_text: str) -> Optional[Any]:
    text = _strip_markdown_fence(output_text)
    decoder = json.JSONDecoder()
    best_obj = None
    best_len = -1
    for idx, char in enumerate(text):
        if char not in "{[":
            continue
        try:
            obj, end = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue
        if end > best_len:
            best_obj = obj
            best_len = end
    return best_obj


def _canonical_action_type(action_type: Any) -> str:
    if isinstance(action_type, list):
        action_type = action_type[0] if action_type else ""
    key = str(action_type or "").strip().lower().replace("-", "_").replace(" ", "_")
    return ACTION_ALIASES.get(key, key or "FAILED")


def _from_labeled_action(
    clean: str,
    output_text: str,
    image_width: int,
    image_height: int,
    is_absolute_coords: bool,
) -> Optional[Dict[str, Any]]:
    label_match = re.search(
        r"(?:^|\[)\s*(CLICK|TYPE|SCROLL_DOWN|SCROLL_UP|PRESS_BACK|PRESS_ENTER|HOME|TASK_COMPLETE|WAIT)\s*(?:\]|$|[:：])",
        clean,
        flags=re.IGNORECASE,
    )
    label = label_match.group(1).upper() if label_match else ""
    lowered = clean.lower()
    if not label:
        if "下滑" in clean or "向下滚动" in clean or "继续向下" in clean or "scroll_down" in lowered:
            label = "SCROLL_DOWN"
        elif "上滑" in clean or "向上滚动" in clean or "scroll_up" in lowered:
            label = "SCROLL_UP"
        elif "返回" in clean:
            label = "PRESS_BACK"
        elif "完成" in clean:
            label = "TASK_COMPLETE"

    if not label:
        return None

    parsed = {"type": "FAILED", "args": {}, "raw": output_text}
    if label == "CLICK":
        parsed["type"] = "click"
        point = _extract_point_from_value(clean, image_width, image_height, is_absolute_coords)
        if point:
            parsed["args"]["point"] = point
    elif label == "TYPE":
        parsed["type"] = "type"
        parsed["args"]["content"] = _extract_content_from_call(clean)
    elif label.startswith("SCROLL_"):
        parsed["type"] = "scroll"
        parsed["args"]["content_direction"] = label.replace("SCROLL_", "").lower()
    elif label == "PRESS_BACK":
        parsed["type"] = "press_back"
    elif label == "PRESS_ENTER":
        parsed["type"] = "press_enter"
    elif label == "HOME":
        parsed["type"] = "press_home"
    elif label == "TASK_COMPLETE":
        parsed["type"] = "finished"
    elif label == "WAIT":
        parsed["type"] = "wait"
    return parsed


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _normalize_evidence_items(
    value: Any,
    image_width: int,
    image_height: int,
    is_absolute_coords: bool,
) -> List[Dict[str, Any]]:
    items = []
    for raw_item in _as_list(value):
        if not isinstance(raw_item, dict):
            continue
        bbox = None
        for key in ("bbox_1000", "bbox", "box", "rect", "region", "bbox_2d"):
            if key in raw_item:
                bbox = _extract_bbox_from_value(
                    raw_item.get(key), image_width, image_height, is_absolute_coords
                )
                break
        content = raw_item.get("content")
        if content is None:
            content = raw_item.get("text")
        if content is None:
            content = raw_item.get("value")
        items.append(
            {
                "content": "" if content is None else str(content),
                "bbox_1000": bbox,
                "field": raw_item.get("field"),
                "entity": raw_item.get("entity"),
                "memory_worthy": raw_item.get("memory_worthy"),
                "raw": raw_item,
            }
        )
    return items


def _normalize_memory_updates(value: Any) -> List[Dict[str, Any]]:
    items = []
    for raw_item in _as_list(value):
        if not isinstance(raw_item, dict):
            continue
        content = raw_item.get("content")
        if content is None:
            content = raw_item.get("value")
        if content is None:
            content = raw_item.get("text")
        items.append(
            {
                "slot_id": raw_item.get("slot_id"),
                "content": "" if content is None else str(content),
                "value": raw_item.get("value"),
                "source_step": raw_item.get("source_step"),
                "raw": raw_item,
            }
        )
    return items


def _extract_quoted_field(text: str, field_names: Iterable[str]) -> Optional[str]:
    field_pattern = "|".join(re.escape(name) for name in field_names)
    match = re.search(
        rf"['\"](?:{field_pattern})['\"]\s*:\s*(['\"])(.*?)\1",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        return match.group(2)
    return None


def _extract_value_fragment(
    text: str, field_names: Iterable[str], max_chars: int = 120
) -> Optional[str]:
    field_pattern = "|".join(re.escape(name) for name in field_names)
    match = re.search(rf"['\"](?:{field_pattern})['\"]\s*:", text, flags=re.IGNORECASE)
    if not match:
        return None
    return text[match.end() : match.end() + max_chars]


def _extract_action_region(output_text: str) -> Optional[str]:
    match = re.search(r"['\"]action['\"]\s*:\s*\{", output_text, flags=re.IGNORECASE)
    if match:
        remainder = output_text[match.end() :]
        boundary = re.search(
            r"\n\s*[\]\}]?\s*,?\s*['\"](?:evidence|evidences|memory_update|memory|reason|thought)['\"]\s*:",
            remainder,
            flags=re.IGNORECASE,
        )
        return remainder[: boundary.start()] if boundary else remainder
    if re.search(r"['\"](?:type|action_type)['\"]\s*:", output_text, flags=re.IGNORECASE):
        return output_text
    return None


def _from_loose_structured_action(
    output_text: str,
    image_width: int,
    image_height: int,
    is_absolute_coords: bool,
) -> Optional[Dict[str, Any]]:
    action_region = _extract_action_region(output_text)
    if not action_region:
        return None

    raw_action_type = _extract_quoted_field(action_region, ("type", "action", "action_type"))
    action_type = _canonical_action_type(raw_action_type)
    if action_type == "FAILED":
        return None

    parsed = {"type": action_type, "args": {}, "raw": output_text, "parse_error": None}

    point_fragment = _extract_value_fragment(
        action_region,
        ("point", "coordinate", "coordinates", "start_point", "start_box"),
    )
    point = _extract_point_from_value(point_fragment, image_width, image_height, is_absolute_coords)

    bbox_fragment = _extract_value_fragment(action_region, ("bbox_1000", "bbox", "box", "rect"))
    bbox = _extract_bbox_from_value(bbox_fragment, image_width, image_height, is_absolute_coords)
    if not point and bbox:
        point = _bbox_center(bbox)

    end_fragment = _extract_value_fragment(action_region, ("end_point", "end_box", "coordinate2"))
    end_point = _extract_point_from_value(end_fragment, image_width, image_height, is_absolute_coords)

    if point:
        parsed["args"]["point"] = point
    if bbox:
        parsed["args"]["bbox_1000"] = bbox
    if end_point:
        parsed["args"]["end_point"] = end_point

    text = _extract_quoted_field(action_region, ("text", "content"))
    if text is not None:
        parsed["args"]["content"] = text

    content_direction = _extract_quoted_field(action_region, ("content_direction", "direction"))
    type_content_direction = _direction_from_action_type(raw_action_type)
    if not content_direction and action_type == "scroll":
        content_direction = type_content_direction
    if content_direction:
        parsed["args"]["content_direction"] = content_direction.lower()
    if type_content_direction:
        parsed["args"]["_action_type_content_direction"] = type_content_direction
    gesture_direction = _extract_quoted_field(action_region, ("gesture_direction",))
    if gesture_direction:
        parsed["args"]["gesture_direction"] = gesture_direction.lower()

    return parsed


def _from_structured_json(
    output_text: str,
    image_width: int,
    image_height: int,
    is_absolute_coords: bool,
    repair_adapter: bool = False,
) -> Optional[Dict[str, Any]]:
    payload = _extract_json_payload(output_text)
    if payload is None:
        return None

    if isinstance(payload, list):
        if repair_adapter and len(payload) != 1:
            return {
                "type": "FAILED",
                "args": {},
                "raw": output_text,
                "parse_error": "action_adapter:multiple_or_empty_actions",
            }
        payload = payload[0] if payload and isinstance(payload[0], dict) else {}
    if not isinstance(payload, dict):
        return None

    if "parsed" in payload and isinstance(payload["parsed"], dict):
        payload = payload["parsed"]

    if "arguments" in payload and isinstance(payload["arguments"], dict):
        args = payload["arguments"]
        if "action" in args:
            payload = {"action": args}

    action_obj = payload.get("action")
    if action_obj is None and any(
        key in payload for key in ("type", "action_type", "point", "coordinate", "bbox")
    ):
        action_obj = payload
    if isinstance(action_obj, str):
        if repair_adapter:
            if payload.get("type") and _canonical_action_type(payload["type"]) != _canonical_action_type(
                action_obj
            ):
                return {
                    "type": "FAILED",
                    "args": {},
                    "raw": output_text,
                    "parse_error": "action_adapter:conflicting_action_types",
                }
            # Flat actions carry their parameters alongside `action`, not in it.
            action_obj = dict(payload, type=action_obj)
        else:
            action_obj = {"type": action_obj}
    if not isinstance(action_obj, dict):
        return None

    raw_action_type = action_obj.get("type") or action_obj.get("action") or action_obj.get("action_type")
    action_type = _canonical_action_type(raw_action_type)
    if repair_adapter and action_type in {"system_button", "key"}:
        action_type = _canonical_button(action_obj.get("button") or action_obj.get("text"))
    if repair_adapter and action_type == "task_complete":
        action_type = "finished"
    parsed = {
        "type": action_type,
        "args": {},
        "raw": output_text,
        "evidence": _normalize_evidence_items(
            payload.get("evidence") or payload.get("evidences"),
            image_width,
            image_height,
            is_absolute_coords,
        ),
        "memory_update": _normalize_memory_updates(
            payload.get("memory_update") or payload.get("memory")
        ),
        "reason": payload.get("reason") or payload.get("thought") or "",
        "parse_error": None,
    }

    point = None
    for key in ("point", "coordinate", "coordinates", "start_point", "start_box"):
        if key in action_obj:
            point = _extract_point_from_value(
                action_obj.get(key), image_width, image_height, is_absolute_coords
            )
            break
    if not point:
        point = _extract_xy_point_from_mapping(action_obj, image_width, image_height, is_absolute_coords)

    bbox = None
    for key in ("bbox_1000", "bbox", "box", "rect"):
        if key in action_obj:
            bbox = _extract_bbox_from_value(
                action_obj.get(key), image_width, image_height, is_absolute_coords
            )
            break
    if not point and bbox:
        point = _bbox_center(bbox)

    if point:
        parsed["args"]["point"] = point
    if bbox:
        parsed["args"]["bbox_1000"] = bbox

    end_point = None
    for key in ("end_point", "end_box", "coordinate2"):
        if key in action_obj:
            end_point = _extract_point_from_value(
                action_obj.get(key), image_width, image_height, is_absolute_coords
            )
            break
    if end_point:
        parsed["args"]["end_point"] = end_point

    text = action_obj.get("text")
    if text is None:
        text = action_obj.get("content")
    if text is not None:
        parsed["args"]["content"] = str(text)

    content_direction = action_obj.get("content_direction")
    if content_direction is None:
        content_direction = action_obj.get("direction")
    type_content_direction = _direction_from_action_type(raw_action_type)
    if not content_direction and action_type == "scroll":
        content_direction = type_content_direction
    if content_direction:
        parsed["args"]["content_direction"] = str(content_direction).lower()
    if type_content_direction:
        parsed["args"]["_action_type_content_direction"] = type_content_direction
    if action_obj.get("gesture_direction") is not None:
        parsed["args"]["gesture_direction"] = str(action_obj.get("gesture_direction")).lower()

    if action_type == "FAILED":
        parsed["parse_error"] = "Structured JSON action type missing or unsupported"

    return parsed


def _validate_action_adapter(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """Classify missing/unsupported actions without inventing any parameters.

    This validation belongs only to the dated adapter, not historical scores.
    Direction-only scroll remains valid; the existing direction conflict rules
    are applied unchanged before this function.
    """
    parsed["parser_version"] = ACTION_ADAPTER_20261023_V1
    kind = parsed.get("type")
    args = parsed.get("args") or {}
    allowed = {
        "click",
        "long_press",
        "type",
        "scroll",
        "press_back",
        "press_home",
        "press_enter",
        "finished",
        "wait",
    }
    error = None
    category = "adapted"
    if kind == "FAILED":
        category = "unreadable_action"
        error = "action_adapter:no_readable_action"
    elif kind not in allowed:
        category = "unsupported_action"
        error = "action_adapter:unsupported_action:" + str(kind)
    elif kind in {"click", "long_press"}:
        point = args.get("point")
        if point is None:
            category, error = "missing_parameter", "action_adapter:missing_click_coordinate"
        elif not _valid_scroll_point(point):
            category, error = "invalid_parameter", "action_adapter:invalid_click_coordinate"
    elif kind == "type" and "content" not in args:
        category, error = "missing_parameter", "action_adapter:missing_type_text"
    elif kind == "scroll" and not args.get("content_direction"):
        category, error = "missing_parameter", "action_adapter:missing_scroll_direction_or_endpoints"
    if error and not parsed.get("parse_error"):
        parsed["parse_error"] = error
    if parsed.get("parse_error") and category == "adapted":
        category = "invalid_parameter" if parsed.get("scroll_contract") else "unreadable_action"
    parsed["adapter_status"] = category
    return parsed


def _has_ambiguous_complete_actions(output_text: str) -> bool:
    """Detect conflicting complete JSON actions without selecting one by score.

    Scan non-overlapping JSON values, not every nested object. This avoids
    treating evidence objects or the nested action of a joint response as extra
    predictions. Identical repeated actions are not an ambiguity.
    """
    decoder = json.JSONDecoder()
    signatures = set()

    def collect(payload: Any) -> None:
        if isinstance(payload, list):
            for item in payload:
                collect(item)
            return
        if not isinstance(payload, dict):
            return
        if isinstance(payload.get("parsed"), dict):
            payload = payload["parsed"]
        if isinstance(payload.get("arguments"), dict):
            action = payload["arguments"]
        elif isinstance(payload.get("action"), dict):
            action = payload["action"]
        elif isinstance(payload.get("action"), str) or "type" in payload or "action_type" in payload:
            action = {
                key: value
                for key, value in payload.items()
                if key not in {"evidence", "evidences", "memory", "memory_update", "reason", "thought"}
            }
        else:
            return
        raw_type = action.get("type") or action.get("action") or action.get("action_type")
        if not isinstance(raw_type, str):
            return
        action = dict(action)
        action.pop("action", None)
        action.pop("action_type", None)
        action["type"] = _canonical_action_type(raw_type)
        signatures.add(json.dumps(action, sort_keys=True, ensure_ascii=False))

    offset = 0
    while offset < len(output_text):
        if output_text[offset] not in "{[":
            offset += 1
            continue
        try:
            payload, consumed = decoder.raw_decode(output_text[offset:])
        except json.JSONDecodeError:
            offset += 1
            continue
        collect(payload)
        if len(signatures) > 1:
            return True
        offset += consumed
    return False


def _parse_action_adapter_20261023_v1(
    output_text: str,
    image_width: int,
    image_height: int,
    is_absolute_coords: bool,
) -> Dict[str, Any]:
    """Opt-in repairs for saved responses; never use a reference action.

    The historical transport priority remains tool call, structured JSON, then
    legacy text/function parsing. Raw responses and non-action annotations are
    preserved, and incomplete/missing final actions are not synthesized.
    """
    if _has_ambiguous_complete_actions(output_text):
        return {
            "type": "FAILED",
            "args": {},
            "raw": output_text,
            "parse_error": "action_adapter:ambiguous_complete_actions",
            "adapter_status": "ambiguous_action",
            "parser_version": ACTION_ADAPTER_20261023_V1,
        }
    parsed = _from_tool_call(output_text, image_width, image_height, is_absolute_coords)
    if parsed is not None and parsed.get("type") == "type":
        # The old tool parser fills absent text with "". Preserve a deliberately
        # empty string, but do not confuse absent text with an explicit value.
        payload = _extract_json_payload(output_text)
        if isinstance(payload, dict):
            args = payload.get("arguments") or payload.get("args") or {}
            if isinstance(args, dict) and args.get("text") is None and args.get("content") is None:
                parsed["args"].pop("content", None)
    if parsed is None:
        parsed = _from_structured_json(
            output_text, image_width, image_height, is_absolute_coords, repair_adapter=True
        )
    if parsed is None:
        action_raw = (
            (
                output_text.split("Action:")[-1].strip()
                if "Action:" in output_text
                else output_text.strip().splitlines()[-1].strip()
            )
            if output_text.strip()
            else ""
        )
        # Only an entire explicit label is rewritten: prose mentioning a key
        # and multiple candidate actions must not become a guessed action.
        label = re.fullmatch(
            r"\[?(PRESS_HOME|PRESS_BACK|PRESS_ENTER|HOME|BACK|ENTER)\]?", action_raw, re.I
        )
        if label:
            parsed = {"type": _canonical_button(label.group(1)), "args": {}, "raw": output_text}
        else:
            parsed = parse_model_output(output_text, image_width, image_height, is_absolute_coords)
            call = _safe_literal_call(action_raw)
            if parsed.get("type") == "type" and call is not None:
                kwargs = _call_keyword_values(call)
                if kwargs.get("text") is None and kwargs.get("content") is None:
                    parsed.get("args", {}).pop("content", None)
    return repair_parsed_action_20261023(
        output_text,
        apply_scroll_direction_contract(parsed),
        image_width,
        image_height,
        is_absolute_coords,
    )


def repair_parsed_action_20261023(
    output_text: str,
    parsed: Dict[str, Any],
    image_width: int = 1000,
    image_height: int = 1000,
    is_absolute_coords: bool = False,
    model_family: Optional[str] = None,
) -> Dict[str, Any]:
    """Repair only diagnosed transport defects in an already scored action.

    Unlike a full reparse, this retains historical coordinate interpretation,
    evidence, memory updates and all unrelated fields. ``adapter_repairs`` lists
    actual repairs; ``adapter_new_invalid`` distinguishes newly detected invalid
    actions from pre-existing failures. No reference answer is accepted.
    """
    result = copy.deepcopy(parsed)
    repairs: List[str] = []
    historical_type = result.get("type")
    type_key = str(historical_type or "").strip().lower().replace("-", "_").replace(" ", "_")
    canonical_type = ACTION_ALIASES.get(type_key)
    if canonical_type is not None and canonical_type != historical_type:
        result["type"] = canonical_type
        repairs.append("known_action_type_alias")
        if canonical_type == "scroll":
            args = result.setdefault("args", {})
            direction = _direction_from_action_type(historical_type)
            if direction:
                args["_action_type_content_direction"] = direction
                if args.get("content_direction") is None and args.get("direction") is None:
                    args["content_direction"] = direction
            result.pop("scroll_contract", None)
            result = apply_scroll_direction_contract(result)
    payload = _extract_json_payload(output_text)
    if isinstance(payload, list):
        payload = payload[0] if len(payload) == 1 else None
    if isinstance(payload, dict) and isinstance(payload.get("parsed"), dict):
        payload = payload["parsed"]
    action_obj = payload.get("action") if isinstance(payload, dict) else None
    tool_args = payload.get("arguments") if isinstance(payload, dict) else None
    if isinstance(tool_args, dict):
        action_obj = tool_args
    source_args = action_obj if isinstance(action_obj, dict) else payload
    if result.get("type") == "scroll" and isinstance(source_args, dict):
        args = result.setdefault("args", {})
        endpoint_repaired = False
        for source_key, target_key in (("coordinate_1", "point"), ("coordinate_2", "end_point")):
            supplied = source_args.get(source_key)
            existing = args.get(target_key)
            if target_key == "point" and existing is None:
                existing = args.get("start_point")
            if existing is None and _route_c_strict_point(supplied):
                args[target_key] = _extract_point_from_value(
                    supplied, image_width, image_height, is_absolute_coords
                )
                endpoint_repaired = True
        if endpoint_repaired:
            repairs.append("coordinate_endpoint_aliases")
            # Preserve a declared direction even if an older path also dropped
            # it alongside the endpoints, so conflicts cannot become valid.
            if args.get("content_direction") is None and args.get("direction") is None:
                explicit_direction = source_args.get("content_direction", source_args.get("direction"))
                if explicit_direction is not None:
                    args["content_direction"] = str(explicit_direction).lower()
            if (
                args.get("gesture_direction") is None
                and source_args.get("gesture_direction") is not None
            ):
                args["gesture_direction"] = str(source_args["gesture_direction"]).lower()
            direction = _direction_from_action_type(
                source_args.get("type") or source_args.get("action") or source_args.get("action_type")
            )
            if direction:
                args["_action_type_content_direction"] = direction
            result.pop("scroll_contract", None)
            result = apply_scroll_direction_contract(result)
    raw_type = (
        (action_obj.get("type") or action_obj.get("action") or action_obj.get("action_type"))
        if isinstance(action_obj, dict)
        else action_obj
    )
    is_flat = isinstance(action_obj, str)
    is_button = _canonical_action_type(raw_type) in {"system_button", "key"}
    candidate = None
    if is_flat or is_button:
        candidate = _from_structured_json(
            output_text, image_width, image_height, is_absolute_coords, repair_adapter=True
        )
    if candidate and candidate.get("type") != "FAILED":
        if is_flat and candidate.get("type") == result.get("type"):
            # Existing values win. Repair absence, not historical coordinate
            # scale decisions or differing interpretations of a supplied value.
            args = result.setdefault("args", {})
            missing = {
                key: value
                for key, value in candidate["args"].items()
                if key not in args and key != "_action_type_content_direction"
            }
            if result.get("type") == "scroll" and isinstance(payload, dict):
                # The old flat parser may have inferred DOWN from SCROLL_DOWN
                # while silently dropping an explicit direction="up". Restore
                # that declaration so the unchanged conflict rule can see it.
                explicit_direction = payload.get("content_direction", payload.get("direction"))
                if (
                    explicit_direction is not None
                    and args.get("content_direction") != str(explicit_direction).lower()
                ):
                    missing["content_direction"] = str(explicit_direction).lower()
            if missing:
                args.update(missing)
                repairs.append("flat_action_parameters")
                if result.get("type") == "scroll":
                    if candidate["args"].get("_action_type_content_direction"):
                        args["_action_type_content_direction"] = candidate["args"][
                            "_action_type_content_direction"
                        ]
                    result.pop("scroll_contract", None)
                    # Retain all existing errors; do not erase a conflict.
                    result = apply_scroll_direction_contract(result)
        if (
            is_button
            and candidate["type"] in {"press_back", "press_home", "press_enter"}
            and result.get("type") in {"system_button", "key"}
        ):
            result["type"] = candidate["type"]
            repairs.append("system_button_alias")
    action_raw = (
        (
            output_text.split("Action:")[-1].strip()
            if "Action:" in output_text
            else output_text.strip().splitlines()[-1].strip()
        )
        if output_text.strip()
        else ""
    )
    label = re.fullmatch(r"\[?(PRESS_HOME|PRESS_BACK|PRESS_ENTER|HOME|BACK|ENTER)\]?", action_raw, re.I)
    if label and result.get("type") == "FAILED":
        result["type"] = _canonical_button(label.group(1))
        result["args"] = {}
        result.pop("parse_error", None)
        repairs.append("explicit_button_label")
    if repairs and _has_ambiguous_complete_actions(output_text):
        # Apply the ambiguity guard only when a diagnosed repair would actually
        # change the historical action. Do not reselect unrelated old outputs.
        result = copy.deepcopy(parsed)
        prior_error = result.get("parse_error")
        error = "action_adapter:ambiguous_complete_actions"
        result["parse_error"] = f"{prior_error}; {error}" if prior_error else error
        result["parser_version"] = ACTION_ADAPTER_20261023_V1
        result["adapter_status"] = "ambiguous_action"
        result["adapter_repairs"] = []
        result["adapter_new_invalid"] = not prior_error and parsed.get("type") != "FAILED"
        return result
    result = _validate_action_adapter(result)
    result["adapter_repairs"] = repairs
    result["adapter_new_invalid"] = bool(
        result.get("parse_error") and not parsed.get("parse_error") and parsed.get("type") != "FAILED"
    )
    return result


def _safe_literal_call(action_raw: str) -> Optional[ast.Call]:
    try:
        node = ast.parse(action_raw.strip(), mode="eval")
    except SyntaxError:
        return None
    if isinstance(node, ast.Expression) and isinstance(node.body, ast.Call):
        return node.body
    return None


def _call_keyword_values(call: ast.Call) -> Dict[str, Any]:
    values: Dict[str, Any] = {}
    for kw in call.keywords:
        if not kw.arg:
            continue
        try:
            values[kw.arg] = ast.literal_eval(kw.value)
        except Exception:
            values[kw.arg] = None
    return values


def _from_function_call(
    action_raw: str,
    output_text: str,
    image_width: int,
    image_height: int,
    is_absolute_coords: bool,
) -> Dict[str, Any]:
    clean = action_raw.replace("```", "").strip()
    call = _safe_literal_call(clean)
    if call is None:
        labeled = _from_labeled_action(
            clean,
            output_text,
            image_width,
            image_height,
            is_absolute_coords,
        )
        if labeled:
            return labeled
    func_name = ""
    kwargs: Dict[str, Any] = {}

    if call is not None:
        if isinstance(call.func, ast.Name):
            func_name = call.func.id.lower()
        elif isinstance(call.func, ast.Attribute):
            func_name = call.func.attr.lower()
        kwargs = _call_keyword_values(call)
    else:
        match = re.match(r"^([a-zA-Z_][\w]*)\s*\(", clean)
        if match:
            func_name = match.group(1).lower()

    parsed = {
        "type": _canonical_action_type(func_name) if func_name else "FAILED",
        "args": {},
        "raw": output_text,
    }

    if parsed["type"] in {"click", "long_press", "scroll", "drag", "swipe"}:
        start_value = None
        for key in POINT_KEYS:
            if key in kwargs:
                start_value = kwargs[key]
                break
        if start_value is None:
            start_value = clean

        point = _extract_point_from_value(start_value, image_width, image_height, is_absolute_coords)
        if point:
            parsed["args"]["point"] = point

        end_value = None
        for key in END_POINT_KEYS:
            if key in kwargs:
                end_value = kwargs[key]
                break
        end_point = _extract_point_from_value(end_value, image_width, image_height, is_absolute_coords)
        if end_point:
            parsed["args"]["end_point"] = end_point

        if parsed["type"] in {"drag", "swipe"}:
            parsed["type"] = "scroll"
        type_content_direction = _direction_from_action_type(func_name)
        content_direction = str(kwargs.get("content_direction") or kwargs.get("direction") or "").lower()
        if not content_direction:
            for candidate in ("down", "up", "left", "right"):
                if candidate in clean.lower():
                    content_direction = candidate
                    break
        if content_direction:
            parsed["args"]["content_direction"] = content_direction
        if type_content_direction:
            parsed["args"]["_action_type_content_direction"] = type_content_direction
        if kwargs.get("gesture_direction") is not None:
            parsed["args"]["gesture_direction"] = str(kwargs.get("gesture_direction")).lower()

    elif parsed["type"] in {"type", "finished", "answer"}:
        parsed["args"]["content"] = str(
            kwargs.get("content") or kwargs.get("text") or _extract_content_from_call(clean)
        )
        if parsed["type"] == "answer":
            parsed["type"] = "finished"

    elif parsed["type"] in {"press_back", "back"}:
        parsed["type"] = "press_back"
    elif parsed["type"] in {"press_home", "home"}:
        parsed["type"] = "press_home"
    elif parsed["type"] in {"press_enter", "enter"}:
        parsed["type"] = "press_enter"
    elif parsed["type"] in {"wait", "open_app"}:
        pass
    else:
        lowered = clean.lower()
        if "点击" in clean or "click" in lowered:
            parsed["type"] = "click"
            point = _extract_point_from_value(clean, image_width, image_height, is_absolute_coords)
            if point:
                parsed["args"]["point"] = point
        elif "返回" in clean or "back" in lowered:
            parsed["type"] = "press_back"
        elif "回车" in clean or "enter" in lowered:
            parsed["type"] = "press_enter"
        elif "完成" in clean or "finished" in lowered or "terminate" in lowered:
            parsed["type"] = "finished"

    return parsed


def _route_c_failed(output_text: str, error: str) -> Dict[str, Any]:
    """Return a transport-level failure while preserving the untouched response."""
    return {"type": "FAILED", "args": {}, "raw": output_text, "parse_error": error}


def _route_c_profile_family(model_family: Optional[str]) -> str:
    key = str(model_family or "").strip().lower().replace("_", "-")
    if "qwen3" in key and "vl" in key:
        return "tool_call"
    if "gui-owl" in key or "guiowl" in key:
        return "tool_call"
    if "mai-ui" in key or "maiui" in key:
        return "json_action"
    if "ui-tars" in key or "uitars" in key:
        return "uitars"
    if key in {"qwen3vl", "guiowl15", "tool-call", "tool_call"}:
        return "tool_call"
    if key in {"maiui", "json-action", "json_action"}:
        return "json_action"
    return key or "generic"


def _route_c_strict_json_text(output_text: str) -> Tuple[Optional[str], Optional[str]]:
    """Canonicalize only a whole response or one exact lowercase json fence.

    This is intentionally not a JSON scanner.  A fence is unwrapped once only
    when it is the entire response; prose outside it, nested fences, uppercase
    language labels, and multiple fences all fail closed.
    """
    stripped = output_text.strip()
    if not stripped:
        return None, "empty_output"
    if "```" not in stripped:
        return stripped, None
    if stripped.count("```") != 2:
        return None, "route_c_transport:multiple_or_nested_fence"
    match = re.fullmatch(r"```json[ \t]*\r?\n(?P<body>[\s\S]*?)\r?\n?```", stripped)
    if not match:
        return None, "route_c_transport:invalid_json_fence"
    body = match.group("body").strip()
    if "```" in body:
        return None, "route_c_transport:nested_fence"
    return body, None


def _route_c_strict_point(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value)
    )


def _route_c_strict_bbox(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 4
        and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value)
    )


def _route_c_annotation_fields(
    payload: Dict[str, Any],
    image_width: int,
    image_height: int,
    is_absolute_coords: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[str]]:
    """Parse optional annotations separately so they cannot invalidate an action."""
    evidence_raw = payload.get("evidence", payload.get("evidences", []))
    memory_raw = payload.get("memory_update", payload.get("memory", []))
    errors: List[str] = []

    evidence: List[Dict[str, Any]] = []
    if evidence_raw is None:
        evidence_raw = []
    if not isinstance(evidence_raw, list):
        errors.append("evidence_not_list")
    else:
        for item in evidence_raw:
            if not isinstance(item, dict):
                errors.append("evidence_item_not_object")
                continue
            bbox_value = next(
                (
                    item.get(key)
                    for key in ("bbox_1000", "bbox", "box", "rect", "region", "bbox_2d")
                    if key in item
                ),
                None,
            )
            if bbox_value is not None and not (
                _route_c_strict_bbox(bbox_value) or _route_c_strict_point(bbox_value)
            ):
                errors.append("evidence_bbox_invalid")
                continue
            content = item.get("content", item.get("text", item.get("value")))
            if content is None:
                errors.append("evidence_content_missing")
                continue
            evidence.append(
                {
                    "content": str(content),
                    "bbox_1000": (
                        _extract_bbox_from_value(
                            bbox_value, image_width, image_height, is_absolute_coords
                        )
                        if bbox_value is not None
                        else None
                    ),
                    "field": item.get("field"),
                    "entity": item.get("entity"),
                    "memory_worthy": item.get("memory_worthy"),
                    "raw": item,
                }
            )

    memory: List[Dict[str, Any]] = []
    if memory_raw is None:
        memory_raw = []
    if not isinstance(memory_raw, list):
        errors.append("memory_update_not_list")
    else:
        for item in memory_raw:
            if not isinstance(item, dict):
                errors.append("memory_item_not_object")
                continue
            content = item.get("content", item.get("value", item.get("text")))
            if content is None:
                errors.append("memory_content_missing")
                continue
            memory.append(
                {
                    "slot_id": item.get("slot_id"),
                    "content": str(content),
                    "value": item.get("value"),
                    "source_step": item.get("source_step"),
                    "raw": item,
                }
            )

    # A malformed annotation section is discarded as a unit.  The independently
    # parsed base action remains usable and is not marked as a format failure.
    if errors:
        return [], [], "route_c_annotation:" + ",".join(sorted(set(errors)))
    return evidence, memory, None


def _route_c_action_from_mapping(
    action_obj: Dict[str, Any],
    output_text: str,
    image_width: int,
    image_height: int,
    is_absolute_coords: bool,
) -> Dict[str, Any]:
    raw_action_type = action_obj.get("type") or action_obj.get("action") or action_obj.get("action_type")
    action_type = _canonical_action_type(raw_action_type)
    allowed = {
        "click",
        "long_press",
        "type",
        "scroll",
        "press_back",
        "press_home",
        "press_enter",
        "finished",
        "wait",
        "open_app",
    }
    if action_type not in allowed:
        return _route_c_failed(output_text, "route_c_action:unsupported_action")

    parsed: Dict[str, Any] = {"type": action_type, "args": {}, "raw": output_text}
    if action_type in {"click", "long_press"}:
        point_value = next(
            (
                action_obj.get(key)
                for key in ("point", "coordinate", "coordinates", "start_point")
                if key in action_obj
            ),
            None,
        )
        bbox_value = next(
            (action_obj.get(key) for key in ("bbox_1000", "bbox", "box", "rect") if key in action_obj),
            None,
        )
        if point_value is not None:
            if not _route_c_strict_point(point_value):
                return _route_c_failed(output_text, "route_c_action:invalid_point")
            point = _extract_point_from_value(point_value, image_width, image_height, is_absolute_coords)
        elif bbox_value is not None:
            if not _route_c_strict_bbox(bbox_value):
                return _route_c_failed(output_text, "route_c_action:invalid_bbox")
            bbox = _extract_bbox_from_value(bbox_value, image_width, image_height, is_absolute_coords)
            point = _bbox_center(bbox) if bbox else None
            if bbox:
                parsed["args"]["bbox_1000"] = bbox
        else:
            return _route_c_failed(output_text, "route_c_action:missing_click_coordinate")
        if not point:
            return _route_c_failed(output_text, "route_c_action:invalid_point")
        parsed["args"]["point"] = point

    elif action_type == "scroll":
        start_value = next(
            (action_obj.get(key) for key in ("point", "coordinate", "start_point") if key in action_obj),
            None,
        )
        end_value = next(
            (action_obj.get(key) for key in ("end_point", "coordinate2") if key in action_obj),
            None,
        )
        direction = _canonical_direction(
            action_obj.get("content_direction")
            or action_obj.get("direction")
            or _direction_from_action_type(raw_action_type)
        )
        if end_value is not None and start_value is None:
            return _route_c_failed(output_text, "route_c_action:partial_scroll_coordinates")
        if start_value is not None:
            if not _route_c_strict_point(start_value):
                return _route_c_failed(output_text, "route_c_action:invalid_scroll_coordinates")
            start = _extract_point_from_value(start_value, image_width, image_height, is_absolute_coords)
            if not start:
                return _route_c_failed(output_text, "route_c_action:invalid_scroll_coordinates")
            parsed["args"]["point"] = start
            if end_value is not None:
                if not _route_c_strict_point(end_value):
                    return _route_c_failed(output_text, "route_c_action:invalid_scroll_coordinates")
                end = _extract_point_from_value(end_value, image_width, image_height, is_absolute_coords)
                if not end:
                    return _route_c_failed(output_text, "route_c_action:invalid_scroll_coordinates")
                parsed["args"]["end_point"] = end
            elif str(raw_action_type or "").strip().lower() in {"swipe", "drag"}:
                return _route_c_failed(output_text, "route_c_action:partial_scroll_coordinates")
        if not direction and start_value is None:
            return _route_c_failed(output_text, "route_c_action:missing_scroll_direction_or_coordinates")
        if direction:
            parsed["args"]["content_direction"] = direction
        type_direction = _direction_from_action_type(raw_action_type)
        if type_direction:
            parsed["args"]["_action_type_content_direction"] = type_direction

    elif action_type == "type":
        if "text" not in action_obj and "content" not in action_obj:
            return _route_c_failed(output_text, "route_c_action:missing_type_text")
        content = action_obj.get("text") if "text" in action_obj else action_obj.get("content")
        if content is None:
            return _route_c_failed(output_text, "route_c_action:invalid_type_text")
        parsed["args"]["content"] = str(content)

    elif action_type == "finished":
        content = action_obj.get("text", action_obj.get("content", action_obj.get("status")))
        if content is not None:
            parsed["args"]["content"] = str(content)
        if action_obj.get("status") is not None:
            parsed["args"]["status"] = str(action_obj.get("status")).lower()
    elif action_type == "open_app":
        content = action_obj.get("text", action_obj.get("content"))
        if content is not None:
            parsed["args"]["content"] = str(content)

    return apply_scroll_direction_contract(parsed)


def _route_c_from_json_payload(
    payload: Any,
    output_text: str,
    image_width: int,
    image_height: int,
    is_absolute_coords: bool,
    require_mobile_use: bool = False,
) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        return _route_c_failed(output_text, "route_c_transport:json_not_object")

    action_obj: Any = None
    if "arguments" in payload or require_mobile_use:
        if payload.get("name") != "mobile_use" or not isinstance(payload.get("arguments"), dict):
            return _route_c_failed(output_text, "route_c_tool_call:invalid_mobile_use_schema")
        action_obj = payload["arguments"]
        if "action" not in action_obj:
            return _route_c_failed(output_text, "route_c_tool_call:missing_action")
        if str(action_obj.get("action") or "").strip().lower() in {"system_button", "key"}:
            button = _canonical_button(action_obj.get("button") or action_obj.get("text"))
            if button == "system_button":
                return _route_c_failed(output_text, "route_c_tool_call:invalid_system_button")
            action_obj = {"type": button}
        elif str(action_obj.get("action") or "").strip().lower() in {"terminate", "answer"}:
            action_obj = dict(action_obj, type="finished")
        elif str(action_obj.get("action") or "").strip().lower() == "open":
            action_obj = dict(action_obj, type="open_app")
    else:
        action_obj = payload.get("action")
        if action_obj is None and any(key in payload for key in ("type", "action_type")):
            action_obj = payload
        if isinstance(action_obj, str):
            action_obj = {"type": action_obj}
        if not isinstance(action_obj, dict):
            return _route_c_failed(output_text, "route_c_action:missing_action_object")

    parsed = _route_c_action_from_mapping(
        action_obj, output_text, image_width, image_height, is_absolute_coords
    )
    if parsed.get("type") == "FAILED":
        return parsed
    evidence, memory, annotation_error = _route_c_annotation_fields(
        payload, image_width, image_height, is_absolute_coords
    )
    parsed["evidence"] = evidence
    parsed["memory_update"] = memory
    parsed["reason"] = payload.get("reason") or payload.get("thought") or ""
    if annotation_error:
        parsed["annotation_error"] = annotation_error
    return parsed


def _route_c_tool_call_payload(output_text: str) -> Tuple[Optional[Any], Optional[str]]:
    stripped = output_text.strip()
    if stripped.count("<tool_call>") != 1 or stripped.count("</tool_call>") != 1:
        return None, "route_c_tool_call:expected_exactly_one_tool_call"
    pattern = re.compile(
        r"(?:<thinking>[\s\S]*?</thinking>\s*)?"
        r"<tool_call>\s*(?P<payload>[\s\S]*?)\s*</tool_call>"
        r"(?:\s*<conclusion>[\s\S]*?</conclusion>)?",
    )
    match = pattern.fullmatch(stripped)
    if not match:
        return None, "route_c_tool_call:invalid_envelope"
    payload_text = match.group("payload").strip()
    if any(tag in payload_text for tag in ("<tool_call>", "</tool_call>", "<thinking>", "<conclusion>")):
        return None, "route_c_tool_call:nested_tag"
    try:
        return json.loads(payload_text), None
    except json.JSONDecodeError:
        return None, "route_c_tool_call:malformed_json"


def _route_c_from_uitars(
    output_text: str,
    image_width: int,
    image_height: int,
    is_absolute_coords: bool,
) -> Dict[str, Any]:
    match = re.fullmatch(
        r"\s*Thought:\s*(?P<thought>[^\r\n]*)\r?\nAction:\s*(?P<action>[^\r\n]+)\s*",
        output_text,
    )
    if not match:
        return _route_c_failed(output_text, "route_c_uitars:invalid_thought_action_envelope")
    action_raw = match.group("action").strip()
    call = _safe_literal_call(action_raw)
    if call is None or not isinstance(call.func, (ast.Name, ast.Attribute)) or call.args:
        return _route_c_failed(output_text, "route_c_uitars:invalid_function_call")
    kwargs = _call_keyword_values(call)
    if len(kwargs) != len(call.keywords) or any(value is None for value in kwargs.values()):
        return _route_c_failed(output_text, "route_c_uitars:nonliteral_arguments")

    func_name = call.func.id if isinstance(call.func, ast.Name) else call.func.attr
    canonical = _canonical_action_type(func_name)
    if canonical in {"click", "long_press"}:
        point_value = next((kwargs[key] for key in POINT_KEYS if key in kwargs), None)
        if point_value is None or not _extract_point_from_value(
            point_value, image_width, image_height, is_absolute_coords
        ):
            return _route_c_failed(output_text, "route_c_uitars:missing_click_coordinate")
    elif canonical == "scroll":
        start_value = next((kwargs[key] for key in POINT_KEYS if key in kwargs), None)
        end_value = next((kwargs[key] for key in END_POINT_KEYS if key in kwargs), None)
        direction = kwargs.get("content_direction", kwargs.get("direction"))
        if func_name.lower() in {"drag", "swipe"}:
            if start_value is None or end_value is None:
                return _route_c_failed(output_text, "route_c_uitars:missing_scroll_coordinates")
        elif start_value is None or not _canonical_direction(direction):
            return _route_c_failed(output_text, "route_c_uitars:missing_scroll_point_or_direction")
    elif canonical == "type" and "content" not in kwargs and "text" not in kwargs:
        return _route_c_failed(output_text, "route_c_uitars:missing_type_text")
    elif canonical not in {
        "click",
        "long_press",
        "scroll",
        "type",
        "press_back",
        "press_home",
        "press_enter",
        "finished",
        "wait",
        "open_app",
    }:
        return _route_c_failed(output_text, "route_c_uitars:unsupported_action")

    parsed = _from_function_call(action_raw, output_text, image_width, image_height, is_absolute_coords)
    parsed["reason"] = match.group("thought")
    return apply_scroll_direction_contract(parsed)


def _parse_route_c_shared_transport_v1(
    output_text: str,
    image_width: int,
    image_height: int,
    is_absolute_coords: bool,
    model_family: Optional[str],
) -> Dict[str, Any]:
    family = _route_c_profile_family(model_family)
    stripped = output_text.strip()

    if family == "tool_call" and not (stripped.startswith("{") or stripped.startswith("```")):
        payload, error = _route_c_tool_call_payload(output_text)
        if error:
            return _route_c_failed(output_text, error)
        return _route_c_from_json_payload(
            payload,
            output_text,
            image_width,
            image_height,
            is_absolute_coords,
            require_mobile_use=True,
        )

    if family == "uitars" and not (stripped.startswith("{") or stripped.startswith("```")):
        return _route_c_from_uitars(output_text, image_width, image_height, is_absolute_coords)

    json_text, transport_error = _route_c_strict_json_text(output_text)
    if transport_error:
        return _route_c_failed(output_text, transport_error)
    try:
        payload = json.loads(json_text or "")
    except json.JSONDecodeError:
        return _route_c_failed(output_text, "route_c_transport:malformed_json")
    return _route_c_from_json_payload(
        payload, output_text, image_width, image_height, is_absolute_coords
    )


def parse_model_output(
    output_text: str,
    image_width: int = 1000,
    image_height: int = 1000,
    is_absolute_coords: bool = False,
    parser_version: str = "action_utils_current",
    model_family: Optional[str] = None,
    *,
    coordinate_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Parse an output in its source frame. Set coordinate_mode for literal pixels or 0–1000."""
    if coordinate_mode is not None:
        if coordinate_mode not in {"normalized", "pixels"}:
            raise ValueError("coordinate_mode must be 'pixels' or 'normalized'")
        is_absolute_coords = coordinate_mode
    if parser_version == ACTION_ADAPTER_20261023_V1:
        return _parse_action_adapter_20261023_v1(
            output_text or "", image_width, image_height, is_absolute_coords
        )
    if not output_text or not output_text.strip():
        return {"type": "FAILED", "args": {}, "raw": output_text or "", "parse_error": "empty_output"}

    if parser_version == ROUTE_C_SHARED_TRANSPORT_V1:
        return _parse_route_c_shared_transport_v1(
            output_text,
            image_width,
            image_height,
            is_absolute_coords,
            model_family,
        )

    parsed = _from_tool_call(output_text, image_width, image_height, is_absolute_coords)
    if parsed:
        return apply_scroll_direction_contract(parsed)

    parsed = _from_structured_json(output_text, image_width, image_height, is_absolute_coords)
    if parsed and parsed.get("type") != "FAILED":
        return apply_scroll_direction_contract(parsed)

    loose_parsed = _from_loose_structured_action(
        output_text, image_width, image_height, is_absolute_coords
    )
    if loose_parsed:
        return apply_scroll_direction_contract(loose_parsed)

    if parsed:
        return apply_scroll_direction_contract(parsed)

    if "Action:" in output_text:
        action_raw = output_text.split("Action:")[-1].strip()
    else:
        action_raw = output_text.strip().splitlines()[-1].strip()

    return apply_scroll_direction_contract(
        _from_function_call(
            action_raw=action_raw,
            output_text=output_text,
            image_width=image_width,
            image_height=image_height,
            is_absolute_coords=is_absolute_coords,
        )
    )


def _as_bboxes(value: Any) -> List[List[int]]:
    if not value:
        return []
    if isinstance(value, list) and len(value) == 4 and all(isinstance(x, (int, float)) for x in value):
        return [[int(x) for x in value]]
    if isinstance(value, list):
        boxes = []
        for item in value:
            if isinstance(item, list) and len(item) == 4:
                boxes.append([int(x) for x in item])
        return boxes
    return []


def point_in_bbox(point: Optional[List[int]], bbox: List[int]) -> bool:
    if not point or len(point) < 2:
        return False
    x, y = point[:2]
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


def _match_click(pred_action: Dict[str, Any], gt_action: Dict[str, Any]) -> Tuple[bool, str]:
    if pred_action.get("type") not in {"click", "long_press"}:
        return False, f"Expected CLICK, got {pred_action.get('type')}"
    point = pred_action.get("args", {}).get("point")
    if not point and pred_action.get("args", {}).get("bbox_1000"):
        point = _bbox_center(pred_action["args"]["bbox_1000"])
    boxes = _as_bboxes(gt_action.get("target_bbox_1000"))
    if not boxes:
        return False, "GT CLICK has no target_bbox_1000"
    if any(point_in_bbox(point, box) for box in boxes):
        return True, f"Click point {point} hit one of {boxes}"
    return False, f"Click point {point} missed {boxes}"


def _match_type(pred_action: Dict[str, Any], gt_action: Dict[str, Any]) -> Tuple[bool, str]:
    if pred_action.get("type") != "type":
        return False, f"Expected TYPE, got {pred_action.get('type')}"
    expected = gt_action.get("input_text")
    actual = pred_action.get("args", {}).get("content", "")
    if text_matches(expected, actual):
        return True, f"Type matched '{expected}'"
    return False, f"Type mismatch: pred='{actual}' gt='{expected}'"


def _match_scroll(pred_action: Dict[str, Any], expected_direction: str) -> Tuple[bool, str]:
    if pred_action.get("type") not in {"scroll", "swipe", "drag"}:
        return False, f"Expected SCROLL_{expected_direction.upper()}, got {pred_action.get('type')}"
    apply_scroll_direction_contract(pred_action)
    contract = pred_action.get("scroll_contract") or {}
    if not contract.get("valid", True):
        return False, "Invalid scroll contract: " + ",".join(contract.get("errors") or [])
    direction = str(
        pred_action.get("args", {}).get("content_direction")
        or pred_action.get("args", {}).get("direction")
        or ""
    ).lower()
    if direction == expected_direction:
        gesture = pred_action.get("args", {}).get("gesture_direction")
        suffix = f" (gesture={gesture})" if gesture else ""
        return True, f"Scroll content direction {expected_direction} matched{suffix}"
    return False, f"Scroll content direction mismatch: pred='{direction}' gt='{expected_direction}'"


def match_single_gt_type(
    pred_action: Dict[str, Any], gt_type: str, gt_action: Dict[str, Any]
) -> Tuple[bool, str]:
    gt_type = gt_type.upper()
    pred_type = pred_action.get("type")

    if gt_type == "CLICK":
        return _match_click(pred_action, gt_action)
    if gt_type == "TYPE":
        return _match_type(pred_action, gt_action)
    if gt_type == "TASK_COMPLETE":
        ok = (
            pred_type in {"finished", "terminate", "answer"}
            and pred_action.get("args", {}).get("status") != "failure"
        )
        return ok, "Task completion matched" if ok else f"Expected TASK_COMPLETE, got {pred_type}"
    if gt_type == "PRESS_BACK":
        ok = pred_type == "press_back"
        return ok, "Back matched" if ok else f"Expected PRESS_BACK, got {pred_type}"
    if gt_type == "PRESS_ENTER":
        ok = pred_type == "press_enter" or (
            pred_type == "type" and "\n" in pred_action.get("args", {}).get("content", "")
        )
        return ok, "Enter matched" if ok else f"Expected PRESS_ENTER, got {pred_type}"
    if gt_type == "HOME":
        ok = pred_type == "press_home"
        return ok, "Home matched" if ok else f"Expected HOME, got {pred_type}"
    if gt_type.startswith("SCROLL_"):
        return _match_scroll(pred_action, gt_type.replace("SCROLL_", "").lower())
    if gt_type == "WAIT":
        ok = pred_type == "wait"
        return ok, "Wait matched" if ok else f"Expected WAIT, got {pred_type}"

    return False, f"Unsupported GT action type: {gt_type}"


def check_correctness(pred_action: Dict[str, Any], gt_step: Dict[str, Any]) -> Tuple[bool, str]:
    if pred_action.get("type") == "FAILED" or pred_action.get("parse_error"):
        return False, "Parse failed"

    gt_action = gt_step.get("action", {})
    gt_types = gt_action.get("type") or []
    if isinstance(gt_types, str):
        gt_types = [gt_types]

    reasons = []
    for gt_type in gt_types:
        ok, reason = match_single_gt_type(pred_action, gt_type, gt_action)
        if ok:
            return True, f"Matched alternative {gt_type}: {reason}"
        reasons.append(reason)

    return False, " OR ".join(reasons) if reasons else "No GT action type"


def complete_json_containers(text):
    """Read complete outer containers; never salvage children of a broken one."""
    spans, stack = [], []
    start, quoted, escaped = None, False, False
    for i, char in enumerate(text):
        if not stack:
            if char in "{[":
                start, stack, quoted, escaped = i, [char], False, False
            continue
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char in "{[":
            stack.append(char)
        elif char in "}]":
            if (stack[-1], char) not in (("{", "}"), ("[", "]")):
                stack = []
                start = None
                continue
            stack.pop()
            if not stack:
                try:
                    value = json.loads(text[start : i + 1])
                except (ValueError, json.JSONDecodeError):
                    continue
                spans.append((start, i + 1, value))
    return spans


def _container_end(text, start):
    """Skip one named array/container, including a truncated one, atomically."""
    stack = []
    quoted = False
    escaped = False
    for i in range(start, len(text)):
        c = text[i]
        if quoted:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                quoted = False
            continue
        if c == '"':
            quoted = True
        elif c in "{[":
            stack.append(c)
        elif c in "}]":
            if not stack:
                return i + 1
            stack.pop()
            if not stack:
                return i + 1
    return len(text)


def extract_unique_complete_fields(raw, field_names=None):
    """Extract explicitly named, complete JSON values despite a broken wrapper.

    JSON strings are consumed atomically. An incomplete/malformed named array
    is skipped as a whole; complete children never stand in for that array.
    Returned fields have a single value (identical repeats are recorded once).
    Conflicting occurrences are recorded separately and omitted from fields.
    """
    names = set(field_names or (*ANNOTATION_KEYS, "action", "actions", "milestones"))
    duplicate_conflicts = []

    def pairs_hook(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj and obj[key] != value:
                duplicate_conflicts.append(key)
            obj[key] = value
        return obj

    decoder = json.JSONDecoder(object_pairs_hook=pairs_hook)
    records = {}
    invalid = []
    i = 0

    def add(key, value, start, end, owner="lexical"):
        records.setdefault(key, []).append(dict(value=value, start=start, end=end, owner=owner))

    while i < len(raw):
        if raw[i] != '"':
            i += 1
            continue
        start = i
        try:
            key, n = decoder.raw_decode(raw[i:])
        except (ValueError, json.JSONDecodeError):
            # Unterminated quoted content consumes the remaining text.
            break
        i += n
        if not isinstance(key, str):
            continue
        j = i
        while j < len(raw) and raw[j].isspace():
            j += 1
        previous = raw[:start].rstrip()[-1:] if raw[:start].rstrip() else ""
        if j >= len(raw) or raw[j] != ":" or previous not in ("", "{", ","):
            continue
        j += 1
        while j < len(raw) and raw[j].isspace():
            j += 1
        if key not in names:
            # Only the documented parsed wrapper is transparent. Example,
            # metadata, and arbitrary unknown containers are opaque values.
            if key == "parsed" and j < len(raw) and raw[j] == "{":
                i = j + 1
                continue
            try:
                _, length = json.JSONDecoder().raw_decode(raw[j:])
                i = j + length
            except (ValueError, json.JSONDecodeError):
                if j < len(raw) and raw[j] in "[{":
                    i = _container_end(raw, j)
                elif j < len(raw) and raw[j] == '"':
                    break
            continue
        duplicate_start = len(duplicate_conflicts)
        try:
            value, length = decoder.raw_decode(raw[j:])
        except (ValueError, json.JSONDecodeError):
            invalid.append(dict(field=key, start=start))
            # Invalid annotation arrays/objects are atomic. A malformed action
            # object may still contain a separate complete annotation field.
            if j < len(raw) and raw[j] in "[{" and key not in ("action", "actions"):
                i = _container_end(raw, j)
            elif j < len(raw) and raw[j] == "[":
                i = _container_end(raw, j)
            else:
                i = j + 1
            continue
        # Any conflicting parameter inside a named action makes its action
        # interpretation ambiguous; duplicate annotation fields remain local.
        if len(duplicate_conflicts) > duplicate_start:
            duplicate_conflicts.append(key)
        add(key, value, start, j + length)
        if key == "action" and isinstance(value, dict):
            for nested_key in names - {"action", "actions"}:
                if nested_key in value:
                    add(nested_key, value[nested_key], start, j + length, owner="action")
        i = j + length
    fields = {}
    conflicts = [k for k in dict.fromkeys(duplicate_conflicts) if k in names]
    invalid_names = {x["field"] for x in invalid}
    for key, values in records.items():
        if (
            key in invalid_names
            or key in conflicts
            or any(x["value"] != values[0]["value"] for x in values[1:])
        ):
            conflicts.append(key)
        else:
            fields[key] = values[0]["value"]
    return dict(
        fields=fields,
        conflicts=list(dict.fromkeys(conflicts)),
        invalid_values=invalid,
        occurrences={k: len(v) for k, v in records.items()},
        records=records,
    )


def _objects(value):
    if isinstance(value, list):
        return [x for x in value if isinstance(x, dict)]
    if isinstance(value, dict):
        return [value["parsed"] if isinstance(value.get("parsed"), dict) else value]
    return []


def _conflicting_complete_action(raw):
    """Detect duplicate action parameters before ordinary JSON loses them."""

    class CheckedDict(dict):
        pass

    def hook(pairs):
        obj = CheckedDict()
        obj.conflicts = []
        for key, value in pairs:
            if key in obj and obj[key] != value:
                obj.conflicts.append(key)
            obj[key] = value
        return obj

    def has_conflict(value):
        if isinstance(value, dict):
            return bool(getattr(value, "conflicts", [])) or any(has_conflict(v) for v in value.values())
        return isinstance(value, list) and any(has_conflict(v) for v in value)

    for start, end, _ in complete_json_containers(raw or ""):
        value = json.loads(raw[start:end], object_pairs_hook=hook)
        for obj in _objects(value):
            if _action_candidate(obj) is None:
                continue
            if any(k not in ANNOTATION_KEYS for k in getattr(obj, "conflicts", [])):
                return True
            if isinstance(obj.get("action"), dict):
                if has_conflict(obj["action"]):
                    return True
            elif any(has_conflict(v) for k, v in obj.items() if k not in ANNOTATION_KEYS):
                return True
    return False


def _action_candidate(obj):
    if isinstance(obj.get("action"), dict):
        return {"action": {k: v for k, v in obj["action"].items() if k not in ANNOTATION_KEYS}}
    if isinstance(obj.get("action"), str):
        return {k: v for k, v in obj.items() if k not in ANNOTATION_KEYS}
    if obj.get("name") == "mobile_use" and isinstance(obj.get("arguments"), dict):
        return {"name": "mobile_use", "arguments": obj["arguments"]}
    if any(k in obj for k in ("type", "action_type")) and _canonical_action_type(
        obj.get("type") or obj.get("action_type")
    ) in {
        "click",
        "long_press",
        "type",
        "scroll",
        "press_back",
        "press_home",
        "press_enter",
        "finished",
        "wait",
        "swipe",
        "drag",
    }:
        return {k: v for k, v in obj.items() if k not in ANNOTATION_KEYS}
    return None


def _field_value(objects, fields, conflicts, aliases):
    """Return an unambiguous complete field, giving explicit outer values precedence."""
    named = [fields[key] for key in aliases if key in fields]
    if any(key in conflicts for key in aliases):
        return False, None
    if not named:
        named = [obj[key] for obj in objects for key in aliases if key in obj]
    if not named:
        nested = [obj["action"] for obj in objects if isinstance(obj.get("action"), dict)]
        named = [obj[key] for obj in nested for key in aliases if key in obj]
    if named and all(value == named[0] for value in named[1:]):
        return True, named[0]
    return False, None


def _structured_annotations(value, field, width, height, absolute):
    entries = []
    for item in _as_list(value):
        if isinstance(item, str):
            fields = {"content": item}
        elif isinstance(item, dict):
            fields = item
        else:
            continue
        if field == "evidence":
            try:
                normalized = _normalize_evidence_items([fields], width, height, absolute)
            except (TypeError, ValueError, OverflowError):
                # A claim with invalid geometry still counts toward evidence precision.
                stripped = {
                    k: v
                    for k, v in fields.items()
                    if k not in ("bbox_1000", "bbox", "box", "rect", "region", "bbox_2d")
                }
                normalized = _normalize_evidence_items([stripped], width, height, absolute)
        else:
            normalized = _normalize_memory_updates([fields])
        normalized[0]["raw"] = item
        entries.extend(normalized)
    return entries


def _recover_complete_fields(raw, initial, width, height, absolute, profile):
    """Recover separate complete fields from model text and retain ambiguous fields as parsed."""
    result = initial.copy()
    containers = complete_json_containers(raw)
    objects = [obj for _, _, value in containers for obj in _objects(value)]
    candidates = [action for obj in objects if (action := _action_candidate(obj)) is not None]
    found = extract_unique_complete_fields(raw)
    fields = found["fields"]
    invalid_names = [entry["field"] for entry in found["invalid_values"]]
    counts = found["occurrences"]
    fields_conflict = found["conflicts"]
    audit = {
        "version": COMPLETE_FIELDS_VERSION,
        "complete_field_names": sorted(fields),
        "invalid_named_fields": invalid_names,
        "explicit_actions": len(candidates),
        "refusal": None,
    }
    multiple_actions = (
        len(candidates) > 1
        or counts.get("action", 0) + invalid_names.count("action") > 1
        or any(
            isinstance(obj.get(key), list) and len(obj[key]) > 1
            for obj in [*objects, fields]
            for key in ("action", "actions")
        )
    )
    if multiple_actions or "action" in fields_conflict or _conflicting_complete_action(raw):
        audit["refusal"] = (
            "multiple_explicit_actions" if multiple_actions else "conflicting_action_parameters"
        )
        return result, audit

    old_invalid = initial.get("type") == "FAILED" or initial.get("parse_error")
    candidate = None
    if candidates and (len(objects) > 1 or old_invalid):
        candidate = candidates[0]
    elif not candidates and isinstance(fields.get("action"), dict):
        candidate = _action_candidate({"action": fields["action"]})
    if candidate is not None:
        try:
            action = parse_model_output(
                json.dumps(candidate, ensure_ascii=False),
                width,
                height,
                absolute,
                ACTION_ADAPTER_20261023_V1,
                profile,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            action = {
                "type": "FAILED",
                "args": {},
                "parse_error": "invalid_action_parameter:" + type(exc).__name__,
            }
        new_invalid = action.get("type") == "FAILED" or action.get("parse_error")
        if not (old_invalid and new_invalid):
            for key in ACTION_KEYS:
                result.pop(key, None)
                if key in action:
                    result[key] = action[key]

    for aliases in (("evidence", "evidences"), ("memory_update", "memory"), ("reason", "thought")):
        present, value = _field_value(objects, fields, fields_conflict, aliases)
        if not present:
            continue
        field = aliases[0]
        if field == "reason":
            if isinstance(value, str):
                result[field] = value
        else:
            result[field] = _structured_annotations(value, field, width, height, absolute)
    result["raw"] = raw
    return result, audit


def parse_compatible(
    text,
    image_width=1000,
    image_height=1000,
    is_absolute_coords=False,
    model_family=None,
    *,
    coordinate_mode=None,
):
    """Recover complete joint-output fields and preserve the original response."""
    if coordinate_mode is not None:
        if coordinate_mode not in {"normalized", "pixels"}:
            raise ValueError("coordinate_mode must be 'pixels' or 'normalized'")
        is_absolute_coords = coordinate_mode
    try:
        initial = parse_model_output(
            text, image_width, image_height, is_absolute_coords, ACTION_ADAPTER_20261023_V1, model_family
        )
    except (AttributeError, TypeError, ValueError, OverflowError, RecursionError) as error:
        initial = {
            "type": "FAILED",
            "args": {},
            "evidence": [],
            "memory_update": [],
            "parse_error": "initial_parser_parameter_error:" + type(error).__name__,
        }
    try:
        result, audit = _recover_complete_fields(
            text, initial, image_width, image_height, is_absolute_coords, model_family
        )
    except (AttributeError, TypeError, ValueError, OverflowError, RecursionError) as error:
        return {
            "type": "FAILED",
            "args": {},
            "raw": text,
            "evidence": [],
            "memory_update": [],
            "parse_error": "invalid_model_output:" + type(error).__name__,
        }
    result["adapter_audit"] = audit
    return result
