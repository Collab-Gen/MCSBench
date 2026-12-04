from mcs_bench.metrics import aggregate_task_metrics, calculate_task_metrics
from mcs_bench.spatial import load_processor_frames, score_unified_evidence, validate_spatial_rules


def test_published_matching_rules():
    assert all(validate_spatial_rules().values())


def test_processor_pixel_scaling_and_joint_assignment():
    frames = load_processor_frames()
    assert frames[(1080, 2400)] == (1092, 2408)
    step = {"memory_checkpoint": [{"bbox_1000": [499, 499, 501, 501], "content": "羊毛"}]}
    row = {
        "device_resolution": {"width": 1080, "height": 2400},
        "pred_parsed": {"evidence": [{"point_2d": [546, 1204], "content": "羊毛"}]},
    }
    assert score_unified_evidence(step, row, "Qwen3-VL-8B", frames)["matched_evidence"] == 0
    assert score_unified_evidence(step, row, "UI-TARS-1.5-7B", frames)["matched_evidence"] == 1
    row["pred_parsed"]["evidence"].append(step["memory_checkpoint"][0])
    result = score_unified_evidence(step, row, "UI-TARS-1.5-7B", frames)
    assert len(result["matches"]) == 1
    assert result["matches"][0]["loc_score"] == 1.0
    assert result["evidence_precision"] == 0.5


def test_strict_recurrence_starts_after_acquisition():
    # The only point match arrives two steps after the first appearance.
    fact = {"content": "航空铝材", "bbox_1000": [10, 10, 50, 50]}
    trace = [
        {
            "step_id": i + 1,
            "memory_checkpoint": [fact] if i in (0, 2) else [],
            "action": {"type": ["PRESS_BACK"], "intent": "返回"},
            "process_stage": "ITEM_DETAIL",
        }
        for i in range(4)
    ]
    task = {"trace": trace, "device_resolution": {}, "dataset_id": "a", "suite": "example"}
    rows = [
        {"is_correct": i == 0, "pred_raw": "航空铝材" if i == 1 else "", "pred_parsed": {}}
        for i in range(4)
    ]
    rows[2]["pred_parsed"] = {"evidence": [{"content": "航空铝材", "bbox": [20, 30]}]}
    metric = calculate_task_metrics(task, rows)
    assert metric["MAR"] == 1 and metric["CRR"] == metric["Rec./all"] == 0
    assert metric["LEF"] == 2 / 3
    assert metric["action_evidence_counts"] == {
        "both": 0,
        "action_only": 1,
        "grounding_only": 1,
        "neither": 0,
    }
    assert calculate_task_metrics(task, rows, grounding="box_only")["MAR"] == 0
    rows[-1]["pred_raw"] = "再次看到航空铝材"
    metric = calculate_task_metrics(task, rows)
    assert metric["CRR"] == metric["Rec./all"] == 1
    short = {**task, "dataset_id": "b", "trace": trace[:1]}
    short_metric = calculate_task_metrics(short, rows[:1])
    summary = aggregate_task_metrics([metric, short_metric])
    assert summary["SAA"] == 2 / 5 and summary["TAA"] == (0.25 + 1.0) / 2
    assert summary["suites"]["example"]["total_tasks"] == 2
