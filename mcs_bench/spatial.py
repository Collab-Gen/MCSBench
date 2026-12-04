"""One-to-one text and spatial matching of predicted evidence to a screen's facts."""

import csv
from math import isfinite, sqrt
from pathlib import Path

from .action_utils import point_in_bbox, text_matches
from .paths import DEFAULT_FRAMES_PATH

BOX_KEYS = ("bbox_1000", "bbox", "box", "rect", "region", "bbox_2d")
POINT_KEYS = ("point", "point_2d", "coordinate", "coordinates")


def load_processor_frames(path=DEFAULT_FRAMES_PATH):
    """Map each recorded device resolution to the corresponding processor frame."""
    frames = {}
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            device = int(row["device_width"]), int(row["device_height"])
            processor = int(row["processor_width"]), int(row["processor_height"])
            if device in frames or min(*device, *processor) <= 0:
                raise ValueError(f"Duplicate or invalid device/processor frame {row}")
            frames[device] = processor
    if not frames:
        raise ValueError(f"No processor frames in {path}")
    return frames


def _as_bbox(value):
    if not isinstance(value, list) or len(value) != 4:
        return None
    if not all(type(n) in (float, int) and isfinite(n) for n in value):
        return None
    x1, y1, x2, y2 = [max(0, min(1000, round(n))) for n in value]
    if x1 == x2 or y1 == y2:
        return None
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def _is_point(value):
    return isinstance(value, list) and len(value) == 2 and all(type(n) in (float, int) for n in value)


def _evidence_point(item):
    raw = item.get("raw")
    for fields in (raw, item) if isinstance(raw, dict) else (item,):
        box = next((fields[k] for k in BOX_KEYS if fields.get(k) is not None), None)
        if _is_point(box):
            return box, "box_key"
        for key in POINT_KEYS:
            if _is_point(fields.get(key)):
                return fields[key], "explicit"
    return None, None


def _normalize_point(point, row, model, frames):
    if "UI-TARS-1.5-7B" in model.split("/"):
        device = row.get("device_resolution") or {}
        key = device.get("width"), device.get("height")
        if frames is None:
            frames = load_processor_frames()
        if key not in frames:
            raise ValueError(f"Missing UI-TARS processor frame for {key}")
        width, height = frames[key]
        if 0 <= point[0] <= width and 0 <= point[1] <= height:
            return [point[0] * 1000 / width, point[1] * 1000 / height]
        return None
    return point if all(0 <= n <= 1000 for n in point) else None


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _center(box):
    return [(box[0] + box[2]) // 2, (box[1] + box[3]) // 2]


def _rectangle_match(box, gold_box):
    dx = max(0, min(box[2], gold_box[2]) - max(box[0], gold_box[0]))
    dy = max(0, min(box[3], gold_box[3]) - max(box[1], gold_box[1]))
    intersection = dx * dy
    coverage = intersection / _area(gold_box)
    purity = intersection / _area(box)
    loc_score = sqrt(coverage * purity)
    if _area(box) > 250_000:
        loc_score *= 0.5
    center_match = point_in_bbox(_center(box), gold_box) or point_in_bbox(_center(gold_box), box)
    if loc_score >= 0.5 or center_match:
        return {"loc_score": loc_score, "center_match": center_match, "pred_bbox_1000": box}
    return None


def evidence_text(item):
    return str(item.get("content") or item.get("text") or item.get("value") or "")


def _score(step, row, model, frames, stats, allow_points):
    parsed = row.get("pred_parsed") or {}
    predictions = parsed.get("evidence") or []
    gold = [
        (str(item.get("content") or ""), _as_bbox(item.get("bbox_1000")))
        for item in step.get("memory_checkpoint") or []
    ]

    candidates = []
    large = 0
    for pi, item in enumerate(predictions):
        if not isinstance(item, dict):
            continue
        box = _as_bbox(item.get("bbox_1000") or item.get("bbox"))
        if box and _area(box) > 500_000:
            large += 1
            continue
        point = source = None
        if box is None:
            if allow_points:
                point, source = _evidence_point(item)
            if point is None:
                continue
            if stats is not None:
                stats["point_candidates"] += 1
                stats["point_candidates_" + source] += 1
            point = _normalize_point(point, row, model, frames)
            if point is None:
                continue
            if stats is not None:
                stats["point_in_range"] += 1

        content = evidence_text(item)
        edges_before = len(candidates)
        for gi, (gold_content, gold_box) in enumerate(gold):
            if not gold_box or not text_matches(gold_content, content):
                continue
            if box:
                detail = _rectangle_match(box, gold_box)
                if detail is None:
                    continue
            elif point_in_bbox(point, gold_box):
                detail = {
                    "pred_point_1000": point,
                    "pred_bbox_1000": None,
                    "center_match": True,
                    "loc_score": 0.0,
                    "assignment_score": 0.5,
                }
            else:
                continue
            detail.update(pred_content=content, gold_content=gold_content, gold_bbox_1000=gold_box)
            candidates.append((detail["loc_score"] or 0.5, pi, gi, detail))
        if point is not None and stats is not None and len(candidates) > edges_before:
            stats["point_text_region_candidates"] += 1
            stats["point_text_region_" + source] += 1

    used_predictions, used_gold = set(), set()
    matches = []
    for _, pi, gi, detail in sorted(candidates, key=lambda edge: (-edge[0], edge[1], edge[2])):
        if pi not in used_predictions and gi not in used_gold:
            used_predictions.add(pi)
            used_gold.add(gi)
            matches.append(detail)
    if stats is not None:
        stats["point_matches"] += sum("pred_point_1000" in hit for hit in matches)
    matched = len(matches)
    precision = matched / len(predictions) if predictions else 0.0
    recall = matched / len(gold) if gold else 0.0
    return {
        "num_gold_evidence": len(gold),
        "num_pred_evidence": len(predictions),
        "matched_evidence": matched,
        "matches": matches,
        "false_evidence": len(predictions) - matched,
        "evidence_precision": precision,
        "evidence_recall": recall,
        "evidence_f1": 2 * precision * recall / (precision + recall) if matched else 0.0,
        "large_bbox_predictions": large,
    }


def score_box_evidence(step, pred_parsed):
    """Score a single screen using rectangle predictions only."""
    return _score(step, {"pred_parsed": pred_parsed}, "", None, None, False)


def score_unified_evidence(step, row, model="", frames=None, stats=None, *, rectangle_score=None):
    """Jointly assign eligible point and box predictions by descending spatial score."""
    if rectangle_score is not None and not any(
        isinstance(item, dict) and _evidence_point(item)[0] is not None
        for item in (row.get("pred_parsed") or {}).get("evidence") or []
    ):
        return rectangle_score.copy()
    return _score(step, row, model, frames, stats, True)


def validate_spatial_rules():
    """Exercise rules that cannot be distinguished from aggregate table counts."""
    from collections import Counter

    gold = {"content": "camera", "bbox_1000": [100, 100, 300, 300]}
    exact = dict(gold)
    half_score = dict(gold, bbox_1000=[100, 100, 200, 200])
    point = {"content": "camera", "raw": {"bbox_2d": [100, 100]}}
    frames = {(1200, 2670): (1204, 2660)}
    groups = []

    def score(preds, golds=(gold,), model="Qwen3-VL-8B", stats=None):
        row = {"pred_parsed": {"evidence": preds}, "device_resolution": {"width": 1200, "height": 2670}}
        return score_unified_evidence({"memory_checkpoint": list(golds)}, row, model, frames, stats)

    screen = dict(gold, bbox_1000=[0, 0, 1000, 1000])
    threshold_boxes = [
        dict(gold, bbox_1000=b)
        for b in ([0, 0, 500, 500], [0, 0, 501, 500], [0, 0, 1000, 500], [0, 0, 1000, 501])
    ]
    for pred in threshold_boxes:
        assert score([pred], [screen]) == score_box_evidence(
            {"memory_checkpoint": [screen]}, {"evidence": [pred]}
        )
    assert score(threshold_boxes[:1], [screen])["matches"][0]["loc_score"] == 0.5
    assert score(threshold_boxes[1:2], [screen])["matches"][0]["loc_score"] < 0.5
    oversized = dict(threshold_boxes[-1], raw={"point": [150, 150]})
    rejected = score([oversized, point])
    assert rejected["large_bbox_predictions"] == rejected["matched_evidence"] == 1
    assert rejected["matches"][0]["pred_point_1000"] == [100, 100]
    groups.append("rectangle parity, area boundaries, rectangle precedence")

    # Including malformed and missing geometry still costs a prediction.
    invalid_items = [
        dict(gold, bbox_1000=None, raw={"bbox": value})
        for value in ([True, 200], ["100", 200], [100], [-1, 200], [100, 1001], [100, 100, 100, 100])
    ]
    invalid_items.extend([{"content": "camera"}, dict(point, content="ultraviolet")])
    assert score(invalid_items)["matched_evidence"] == 0
    assert score(invalid_items)["num_pred_evidence"] == len(invalid_items)
    for field in BOX_KEYS + POINT_KEYS:
        assert score([{"content": "camera", "raw": {field: [300, 300]}}])["matched_evidence"] == 1
    assert score([{"content": "camera", "point": [300, 300]}])["matched_evidence"] == 1
    assert (
        score([{"content": "camera", "raw": {"bbox": [50, 50], "bbox_2d": [200, 200]}}])[
            "matched_evidence"
        ]
        == 0
    )
    assert (
        score([{"content": "camera", "raw": {"bbox": [0, 1, 1], "point": [200, 200]}}])[
            "matched_evidence"
        ]
        == 1
    )
    groups.append(
        "evidence-field aliases, key precedence, text, inclusive boundaries and invalid geometry"
    )

    center = dict(gold, bbox_1000=[499, 499, 501, 501])
    pixel = dict(gold, bbox_1000=None, raw={"bbox": [602, 1330]})
    assert score([pixel], [center])["matched_evidence"] == 0
    assert score([pixel], [center], "UI-TARS-1.5-7B/no_memory")["matches"][0]["pred_point_1000"] == [
        500,
        500,
    ]
    pixel["raw"]["bbox"] = [1204 * 0.5011, 1330]
    assert score([pixel], [center], "UI-TARS-1.5-7B")["matched_evidence"] == 0
    pixel["raw"]["bbox"] = [1205, 2660]
    assert score([pixel], [screen], "UI-TARS-1.5-7B")["matched_evidence"] == 0
    groups.append("processor pixels, literal coordinates, no rounding or clipping")

    assert "pred_point_1000" not in score([point, exact])["matches"][0]
    assert "pred_point_1000" in score([point, half_score])["matches"][0]
    assert "pred_point_1000" not in score([half_score, point])["matches"][0]
    a = dict(gold, bbox_1000=[100, 100, 400, 400])
    b = dict(gold, bbox_1000=[390, 100, 690, 400])
    overlapping = dict(gold, bbox_1000=[380, 120, 410, 150])
    duplicate = dict(point, raw={"point": [100, 100]})
    stats = Counter()
    result = score([overlapping, point, duplicate], [a, b], stats=stats)
    assert [m["gold_bbox_1000"] for m in result["matches"]] == [a["bbox_1000"], b["bbox_1000"]]
    assert "pred_point_1000" in result["matches"][0]
    assert (
        stats["point_candidates"]
        == stats["point_in_range"]
        == stats["point_text_region_candidates"]
        == 2
    )
    assert (
        stats["point_matches"]
        == stats["point_candidates_box_key"]
        == stats["point_candidates_explicit"]
        == 1
    )
    assert score([point], [a, a])["matched_evidence"] == 1
    groups.append("mixed greedy assignment, ties, competing rectangles, one-to-one counts")
    return dict.fromkeys(groups, True)
