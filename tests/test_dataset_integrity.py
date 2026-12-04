import json

import pytest

from mcs_bench.action_utils import check_correctness, parse_compatible
from mcs_bench.data import BenchmarkLoader, SUITES
from mcs_bench.metrics import aggregate_task_metrics, calculate_task_metrics
from mcs_bench.validator import EXPECTED_COUNTS, EXPECTED_SUITES, validate_dataset


@pytest.mark.usefixtures("annotations_dir", "images_dir")
def test_core81_inventory_and_canonical_suites():
    report = validate_dataset()
    assert report["errors"] == []
    assert report["total_errors"] == 0
    assert report["suites"] == EXPECTED_SUITES
    assert {key: report[key] for key in EXPECTED_COUNTS} == EXPECTED_COUNTS
    assert len(report["warnings"]) == 1
    assert "step 43" in report["warnings"][0]


@pytest.mark.usefixtures("images_dir")
def test_task_suite_and_history_loading(annotations_dir):
    suite = next(iter(SUITES))
    suite_dir = annotations_dir / suite
    loader = BenchmarkLoader(suite_dir)
    assert len(loader.tasks) == EXPECTED_SUITES[suite]
    single = BenchmarkLoader(next(suite_dir.glob("*.json")))
    (task,) = single.tasks
    assert task["suite"] == suite
    assert all(loader.get_image_path(s["image_url"]).is_file() for s in task["trace"])
    assert loader.get_action_history_text(task, 0) == ""
    assert loader.get_action_history_text(task, 2, max_history_actions=1).startswith("Step 2:")
    for invalid in ("/outside.jpg", "../outside.jpg", "https://example.org/a.jpg", ""):
        with pytest.raises(ValueError):
            loader.get_image_path(invalid)


def test_validator_rejects_missing_images_and_bad_gestures(tmp_path, annotations_dir):
    source = next(annotations_dir.rglob("*.json"))
    task = json.loads(source.read_bytes())
    step = next(step for step in task["trace"] if "SCROLL_DOWN" in step["action"]["type"])
    step["action"]["scroll_end_1000"] = step["action"]["scroll_start_1000"]
    step["memory_checkpoint"] = [{"content": "foo", "bbox_1000": [1, 1, 0, 10]}]
    step["image_url"] = "example/missing.jpg"
    task.update(trace=[step], total_steps=1)
    annotation = tmp_path / "task.json"
    annotation.write_text(json.dumps(task), encoding="utf-8")
    report = validate_dataset(annotation, image_root=tmp_path)
    assert report["total_errors"] == 3
    assert any("scroll" in e for e in report["errors"])
    assert any("box" in e for e in report["errors"])
    assert any("missing screenshot" in e for e in report["errors"])


@pytest.mark.usefixtures("annotations_dir")
def test_decision_required_information_and_outcome_denominators():
    tasks = BenchmarkLoader().tasks
    metrics = [calculate_task_metrics(t, [{"is_correct": False} for _ in t["trace"]]) for t in tasks]
    result = aggregate_task_metrics(metrics)
    assert result["memory_decision_steps"] == 389
    assert result["memory_required_units"] == 20647
    assert result["memory_unit_total"] == 2365
    assert result["action_evidence_counts"] == {
        "both": 0,
        "action_only": 0,
        "grounding_only": 0,
        "neither": 3128,
    }


def test_annotation_gesture_and_alternative_action_matching():
    action = {"type": ["CLICK", "PRESS_BACK"], "target_bbox_1000": [[0, 0, 30, 50], [80, 20, 100, 60]]}
    for raw in ('{"action":{"type":"click","point":[90,20]}}', '{"action":{"type":"back"}}'):
        assert check_correctness(parse_compatible(raw), {"action": action})[0]
    wrong = parse_compatible(
        '{"action":{"type":"scroll","start_point":[100,900],"end_point":[100,100],"direction":"up"}}'
    )
    assert wrong["parse_error"]
    assert not check_correctness(wrong, {"action": {"type": ["SCROLL_DOWN"]}})[0]


@pytest.mark.usefixtures("images_dir")
def test_validator_requires_release_schema_fields(tmp_path, annotations_dir):
    source = next(annotations_dir.rglob("*.json"))
    task = json.loads(source.read_bytes())
    step = task["trace"][0]
    task.update(trace=[step], total_steps=1)
    step.update(step_id=0, action={"type": ["PRESS_BACK"], "intent": ""})
    path = tmp_path / "example.json"
    path.write_text(json.dumps(task), encoding="utf-8")
    errors = validate_dataset(path)["errors"]
    for field in ("step_id", "input_text", "target_bbox_1000"):
        assert any(field in error for error in errors)
    step["step_id"] = 1
    step["action"].update(type=["TYPE"], input_text="", target_bbox_1000=None)
    path.write_text(json.dumps(task), encoding="utf-8")
    assert "nonempty" in validate_dataset(path)["errors"][0]
