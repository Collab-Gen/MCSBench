import json
import shutil

from mcs_bench.rescore import rescore
from mcs_bench.runner import main, parse_prediction


EXAMPLES = (
    "preprocess_v3_twoapp_original/C1S2G1T3_clean.json",
    "preprocess_v3_twoapp_composed/V3TWOAPP_C1S1G1T3__C2S1G2T4_clean.json",
    "preprocess_complex_singleapp/C2S1G2T20_Choice_1_clean_singleapp.json",
    "preprocess_complex_tripleapps/C2S1G2T21_Choice_1_clean.json",
)


def test_oracle_and_shard_rescoring(tmp_path, annotations_dir):
    annotations = tmp_path / "annotations"
    output = tmp_path / "run"
    for relative in EXAMPLES:
        target = annotations / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(annotations_dir / relative, target)
    for index in range(2):
        main(["--backend", "oracle", "--annotations_dir", str(annotations), "--output_dir", str(output),
              "--num_shards", "2", "--shard_index", str(index)])
        shard = json.loads((output / f"shard-{index}-of-2" / "summary.json").read_text())
        assert shard["total_tasks"] == 2
        assert all(shard[name] == 1.0 for name in ("SAA", "TAA", "LEF", "MAR"))

    result = rescore(output, tmp_path / "scores", annotations_dir=annotations, reparse=True)
    assert result["total_tasks"] == 4
    assert len(result["suites"]) == 4
    assert all(result[name] == 1.0 for name in ("SAA", "TAA", "LEF", "MAR"))
    assert result["action_evidence_counts"]["both"] == result["evidence_bearing_steps"]
    assert (tmp_path / "scores" / "task_metrics.csv").is_file()


def test_resume_restores_prior_notes(tmp_path, annotations_dir):
    path = annotations_dir / EXAMPLES[0]
    args = ["--annotations_dir", str(path), "--output_dir", str(tmp_path), "--save_prompts"]
    main(args)
    predictions = next(tmp_path.rglob("step_predictions.jsonl"))
    lines = predictions.read_bytes().splitlines(keepends=True)
    observed = next(i for i, line in enumerate(lines) if json.loads(line)["pred_parsed"]["memory_update"])
    resumed_step = json.loads(lines[observed + 1])
    assert resumed_step["memory_context_items"]
    assert all(note["source_step"] < resumed_step["step"] for note in resumed_step["memory_context_items"])
    assert "Agent memory state:" in resumed_step["system_prompt"]

    predictions.write_bytes(b"".join(lines[:observed + 1]) + b'{"step":')
    main([*args, "--resume"])
    assert predictions.read_bytes() == b"".join(lines)


def test_uitars_action_coordinate_frames():
    task = {"device_resolution": {"width": 1200, "height": 2670}}
    frames = {(1200, 2670): (1204, 2660)}
    for mode, point in (("joint", [602, 1330]), ("action_only", [600, 1335])):
        response = json.dumps({"action": {"type": "click", "point": point}})
        parsed = parse_prediction(response, task, "ByteDance-Seed/UI-TARS-1.5-7B", mode, frames)
        assert parsed["args"]["point"] == [500, 500]
