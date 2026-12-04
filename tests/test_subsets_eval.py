import io
import json
from collections import Counter, defaultdict

import pytest

from mcs_bench import subsets
from mcs_bench.agents import OracleAgent
from mcs_bench.data import BenchmarkLoader
from mcs_bench.prompts import update_memory


def native_click(point, model="Qwen3-VL-8B"):
    if model == "MAI-UI-8B":
        return json.dumps({"action": {"type": "click", "point": point}})
    body = json.dumps({"name": "mobile_use", "arguments": {"action": "click", "coordinate": point}})
    return f"<tool_call>{body}</tool_call>"


@pytest.mark.parametrize(("text", "expected"), [
    ("选项：Ｂ。", "B"), ('{"answer":"A"}', "A"), ('```json\n"B"\n```', "B"),
    ("<answer>(A)</answer>", "A"), ("**Option B.**", "B"), ("A or B", None),
    ('{"answer":"A","answer":"B"}', None), ('{"choice": "A", "option": "B"}', None),
])
def test_choice_parser(text, expected):
    assert subsets.parse_choice(text) == expected


@pytest.mark.parametrize("model", ["Qwen3-VL-8B", "GUI-Owl-1.5-32B", "Qwen3.8-27B", "MAI-UI-8B"])
def test_native_parser(model):
    raw = native_click([1, 999.5], model)
    assert subsets.parse_native_action(model, raw) == {"type": "click", "args": {"point": [1, 999.5]}}
    assert subsets.parse_native_action(model, raw + raw)["parse_error"]
    for point in ([True, 0], [500, 1001], [200], [100, 20, 5]):
        assert subsets.parse_native_action(model, native_click(point, model))["parse_error"]


@pytest.fixture(scope="module")
def choices(annotations_dir, images_dir, subsets_dir):
    return list(subsets.prepare_requests(subsets.CHOICES))


@pytest.fixture(scope="module")
def stratified(annotations_dir, images_dir, subsets_dir):
    return list(subsets.prepare_requests(subsets.STRATIFIED))


def test_preparation_joins_released_assets(stratified, choices):
    decisions = subsets.load_targets(subsets.STRATIFIED)
    assert len(decisions) == 389
    assert Counter(case["stratum"] for case in decisions.values()) == {
        "routine_ui": 254, "comparative_choice": 71, "terminal": 64,
    }
    tasks = {task["dataset_id"]: task for task in BenchmarkLoader().tasks}
    assert Counter(r["arm"] for r in stratified) == {"empty": 389, "verified_facts": 389}
    for r in stratified:
        trace = tasks[r["task_id"]]["trace"]
        i = r["decision_step_index"]
        assert r["image_path"] == trace[i]["image_url"]
        expected = [
            (s["step_id"], m["content"]) for s in trace[:i] for m in s["memory_checkpoint"]
            if m["content"].strip()
        ] if r["arm"] == "verified_facts" else []
        assert [(n["source_step"], n["content"]) for n in r["memory_items"]] == expected
        assert r["max_tokens"] == 512
        assert ("Agent memory state:" in r["system"]) == bool(expected)

    targets = subsets.load_targets(subsets.CHOICES)
    assert len(targets) == 15
    assert Counter((r["arm"], r["format"]) for r in choices) == {
        (arm, fmt): 15 for arm in ("empty", "verified_source_facts", "counterfactual_swapped_facts")
        for fmt in subsets.FORMATS
    }
    for r in choices:
        case = targets[r["case_id"]]
        notes = r["memory_items"]
        assert [n["content"] for n in notes] == case.get(r["arm"], [])
        assert r["image_path"] == case["image_path"]
        if r["format"] != "gui_action":
            a, b = subsets.choice_order(case, r["format"])
            assert r["user"].splitlines()[-2:] == [f"商品 A：{a}", f"商品 B：{b}"]
        assert r["max_tokens"] == (192 if r["format"] == "gui_action" else 12)


@pytest.mark.usefixtures("annotations_dir", "images_dir", "subsets_dir")
def test_model_notes_and_top_three_come_from_earlier_emissions(tmp_path):
    targets = list(subsets.load_targets(subsets.STRATIFIED).values())
    end = defaultdict(int)
    for case in targets:
        end[case["task_id"]] = max(end[case["task_id"]], case["decision_step_index"])
    for task in BenchmarkLoader().tasks:
        tid = task["dataset_id"]
        if tid not in end:
            continue
        # A model can cite any historical step; recency uses its actual write time.
        state = []
        records = []
        for i, step in enumerate(task["trace"][:end[tid] + 1]):
            notes = [{"content": task["global_goal"] if i == 0 else f"note-{i}", "source_step": 1}]
            parsed = {"memory_update": notes, "evidence": []}
            records.append(dict(task=tid, step=step["step_id"], step_index=i, image_url=step["image_url"],
                                memory_context_source="pred", memory_context_items=list(state), pred_parsed=parsed))
            update_memory(state, parsed, step["step_id"])
        subsets.write_jsonl(tmp_path / tid / "step_predictions.jsonl", records)
    for subset, arms in ((subsets.STRATIFIED, ["unfiltered_self", "selective_top3_self"]),
                         (subsets.CHOICES, ["self_written_notes"])):
        coverage = Counter()
        for r in subsets.prepare_requests(subset, trajectory_predictions_dir=tmp_path, arms=arms):
            coverage[r["arm"]] += 1
            notes = r["memory_items"]
            assert all(n["written_index"] < r["decision_step_index"] for n in notes)
            if r["arm"] == "selective_top3_self":
                assert len(notes) == min(3, r["decision_step_index"])
                if 0 < r["decision_step_index"] <= 50:
                    assert notes[0]["written_index"] == 0
            else:
                assert len(notes) == min(50, r["decision_step_index"])
        assert coverage == {arm: 389 if subset == subsets.STRATIFIED else 45 for arm in arms}

    with pytest.raises(ValueError, match="trajectory_predictions_dir"):
        next(subsets.prepare_requests(subsets.STRATIFIED, arms=["unfiltered_self"]))


def response(row, text):
    return dict(**{k: row[k] for k in subsets.IDENTITY}, response_text=text, status="ok")


def test_replay_scoring(stratified):
    targets = subsets.load_targets(subsets.STRATIFIED)
    outputs = []
    for request in stratified:
        action = targets[request["case_id"]]["reference_action"]
        text = OracleAgent.generate({"action": action})
        outputs.append(response(request, text))
    summary, details = subsets.score_responses(stratified, outputs[::-1])
    assert all(r["accuracy_pct"] == 100.0 and r["delta_pp"] == 0.0 for r in summary)
    assert len(details) == 778 and all(r["correct"] for r in details)
    malformed = '{"action":{"type":"finished","point":[null,null]}}'
    terminal = next(c for c in targets.values() if c["stratum"] == "terminal")
    assert not subsets.score_replay_action("Qwen3.8-27B", malformed, terminal)[1]


def test_both_orders_and_control_card_outcomes(choices):
    cases = subsets.load_targets(subsets.CHOICES)
    outputs = []
    for request in choices:
        case = cases[request["case_id"]]
        arm, fmt = request["arm"], request["format"]
        side = "alt" if arm == "counterfactual_swapped_facts" else "target"
        if fmt == "gui_action":
            box = case[side + "_control_boxes_1000"][-1]
            point = box[:2]
            if arm == "empty":
                # Find a card click outside either product's controls.
                x1, y1, x2, y2 = case["target_row_bbox_1000"]
                point = next(p for p in ([x1, y1], [x2, y2], [(x1 + x2) // 2, (y1 + y2) // 2])
                             if subsets.gui_outcome({"type": "click", "args": {"point": p}}, case) == "target_row_only")
            answer = native_click(point)
        else:
            target = case[side + "_product_name"]
            answer = "A" if arm == "empty" else "AB"[subsets.choice_order(case, fmt).index(target)]
        outputs.append(response(request, answer))

    summary, details = subsets.score_responses(choices, outputs)
    all_rows = {r["arm"]: r for r in summary if r["stratum"] == "all_15"}
    assert len(details) == 45
    assert all_rows["empty"]["both_orders_target_hits"] == 0
    assert all_rows["empty"]["mean_order_target_pct"] == 50
    assert all_rows["empty"]["control_target_hits"] == 0
    assert all_rows["empty"]["row_only_target_hits"] == 15
    assert all_rows["verified_source_facts"]["both_orders_target_hits"] == 15
    swapped = all_rows["counterfactual_swapped_facts"]
    for kind in ("both_orders", "control"):
        assert swapped[kind + "_alt_hits"] == 15
        assert swapped[kind + "_switched_from_verified"] == 15
        assert swapped[kind + "_switched_from_verified_denominator"] == 15
    assert {r["stratum"]: r["n"] for r in summary} == {"all_15": 15, "strict_12": 12, "secondary_3": 3}
    with pytest.raises(ValueError, match="every manifest request"):
        subsets.score_responses(choices, outputs[:-1])


@pytest.mark.usefixtures("annotations_dir", "images_dir", "subsets_dir")
def test_cli_concurrent_run_resume_and_score(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.jsonl"
    outputs = tmp_path / "responses.jsonl"
    scores = tmp_path / "scored"
    subsets.main(["prepare", "--subset", "choices_15", "--arms", "empty", "--output", str(manifest)])
    calls = []
    attempts = {"fail_first": True}

    def reply(request, timeout):
        body = json.loads(request.data)
        calls.append(body["model"])
        assert body["messages"][1]["content"][-1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        if attempts.pop("fail_first", False):
            raise OSError("Interrupted request")
        return io.BytesIO(b'{"choices":[{"message":{"content":"A"},"finish_reason":"stop"}],"usage":{}}')

    monkeypatch.setattr(subsets, "urlopen", reply)
    monkeypatch.setenv("MCS_API_BASE", "https://example.invalid/v1")
    options = ["run", "--manifest", str(manifest), "--output", str(outputs), "--workers", "2", "--attempts", "1"]
    with pytest.raises(SystemExit):
        subsets.main(options)
    assert not outputs.exists()
    assert len(calls) == 45
    subsets.main(options)
    assert len(calls) == 46 and len(list(subsets.read_jsonl(outputs))) == 45
    subsets.main(options)
    assert len(calls) == 46
    subsets.main(["score", "--manifest", str(manifest), "--responses", str(outputs), "--output_dir", str(scores)])
    assert len(json.loads((scores / "summary.json").read_text())) == 3
    assert (scores / "summary.csv").is_file()
    assert len(list(subsets.read_jsonl(scores / "per_case.jsonl"))) == 15
