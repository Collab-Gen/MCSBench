# MCS-Bench

**Evidence Grounding and Cross-Page Memory for Chinese Mobile Shopping GUI Agents**

[![Project Page](https://img.shields.io/badge/Project_Page-Interactive_Demo-0F766E?logo=googlechrome&logoColor=white)](https://collab-gen.github.io/MCSBench/)
[![Code License: MIT](https://img.shields.io/badge/Code_License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

Li Tang, Minjie Hong, Ruofan Hu, Sashuai Zhou, and Zhou Zhao · Zhejiang University

**[🌐 Interactive Demo Page](https://collab-gen.github.io/MCSBench/)** · **[📊 Leaderboard (CSV)](docs/assets/core81-results.csv)**

![A shopping trajectory linking screenshots, actions, localized evidence, and the agent's memory](docs/assets/fig1-evaluation-overview.webp)

Can a shopping agent find a product fact on a detail page, remember which product it belongs to, and act on it later in the cart? MCS-Bench follows agents through 81 recorded shopping tasks across ten Chinese mobile apps. Every agent sees the same sequence of phone screens. At each step it predicts a UI action, grounds visible product facts in the screenshot, and writes notes it can consult on later pages.

## Repository structure

```text
MCSBench/
├── mcs_bench/        # Python evaluation package, scoring, and model interfaces
├── scripts/          # Dataset validation, evaluation, rescoring, and subset CLIs
├── configs/          # Spatial matching thresholds and UI-TARS processor frames
├── dataset/          # Local dataset layout
├── docs/             # Interactive demo and leaderboards
├── tests/            # Unit, dataset integrity, oracle, subset, and privacy tests
└── LICENSE           # MIT License for code and scripts
```

The evaluation uses local copies of the Core81 annotations, diagnostic subsets, and screenshots. [Local dataset layout](dataset/README.md)

## Quick start

From the repository root, use Python 3.10 or later and install the evaluation package.

```bash
python3 -m pip install -e '.[test]'
```

If you already have the dataset, place its `annotations/`, `images/`, and `subsets/` directories under `dataset/`. Then validate the dataset, run a small oracle evaluation, and run the tests.

```bash
python3 scripts/validate_dataset.py
python3 scripts/run_eval.py --backend oracle --max_tasks 4 --output_dir results/oracle
pytest -q
```

For a dataset stored elsewhere, set `MCS_ANNOTATIONS_DIR`, `MCS_IMAGES_DIR`, and `MCS_SUBSETS_DIR` to the corresponding directories. In a fresh checkout, `pytest -q` runs unit tests and skips tests that require the dataset until it is available.

The validator checks 81 tasks, 8,661 steps, 3,128 steps with evidence, 4,757 annotated occurrences, 2,365 task-local facts, and 2,769 unique screenshots. The joint-output oracle returns the reference action, evidence, and memory writes. Its SAA, TAA, LEF, and MAR are all 1.0. The installed commands `mcs-validate`, `mcs-eval`, `mcs-rescore`, and `mcs-subsets` also expose the four Python scripts.

## Evaluate an agent

In the joint setting a model gets the goal, the current screenshot, up to 20 preceding reference actions, and up to 50 memory items. It emits `action`, `evidence`, and `memory_update` with a default budget of 512 tokens. The next screen always comes from the demonstration. Self-written memory carries forward within a task and resets at its boundary.

To evaluate Qwen3-VL with a local vLLM server, run the following commands in separate terminals. The example expects a vLLM installation that supports the checkpoint.

```bash
scripts/run_vllm_example.sh serve
```

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
scripts/run_vllm_example.sh eval
```

For an existing OpenAI-compatible service, including SGLang, set `OPENAI_BASE_URL` and supply `OPENAI_API_KEY` if the service requires authentication. The client also accepts `MCS_API_BASE` and `MCS_API_KEY`. Choose a model name served by the endpoint.

```bash
python3 scripts/run_eval.py --backend openai_compat --model Qwen3-VL-8B \
  --interface joint --memory_mode self --output_dir results/qwen
```

| Option | Setting |
| --- | --- |
| `--memory_mode self\|gt\|none` | Feed back the model's previous notes, earlier annotated facts, or an empty memory. |
| `--interface joint\|action_only` | Request action, evidence and memory together, or use the model's native action format. |
| `--annotations_dir PATH` | Evaluate all suites, one suite directory, or one task JSON. |
| `--max_tasks N` | Limit the number of tasks for a local check. |
| `--num_shards N --shard_index I` | Select one of N task shards, indexed from zero. |
| `--resume` | Continue a run with its saved predictions and matching evaluation settings. |
| `--grounding unified\|box_only` | Score evidence using both points and boxes (default), or only boxes. |

For Gemini, install `python3 -m pip install -e '.[gemini]'`, set `GEMINI_API_KEY`, and run the same CLI with `--backend gemini --model` followed by your Gemini model ID.

Each run writes step predictions under `predictions/` and exports JSON and CSV summaries. To recompute action, evidence, and temporal scores against the annotations, point the rescorer at a run directory or step-prediction JSONL file.

```bash
python3 scripts/rescore_predictions.py --predictions_dir results/qwen \
  --output_dir results/qwen-rescored
```

## Read the scores

| Metric | What it measures |
| --- | --- |
| SAA | Fraction of recorded steps with a correct action and arguments. Any annotated alternative can match. |
| TAA | Mean within-task action accuracy, giving each task equal weight. |
| DAA | Action accuracy on the 389 decision steps in 72 tasks. Pooled DAA weights each decision equally. Use `DAA_task_macro` for Supplement Table S4, which gives every task equal weight, with zero for tasks without decisions. |
| LEF | Localized evidence F1, pooled as twice the matched occurrences divided by predicted plus reference occurrences. |
| MAR | Fraction of task-local facts acquired through grounded evidence or a memory write at first appearance or within the next two steps. |
| CRR | Fraction of acquired facts mentioned again in a response strictly after their first acquisition. |
| Rec./all | Strictly recurring facts divided by all task-local facts. This equals MAR × CRR. |
| ORR | Fraction of required fact occurrences mentioned in the current response, using the goal, action intent, milestone and shopping stage to identify the required facts. |

For LEF, a prediction must match both the text and the location of the same occurrence. A box qualifies by geometric overlap or center containment. A point qualifies when it lies inside the reference box, including its boundary. Eligible points and boxes compete in a single matching pass in which each prediction and reference matches at most once. UI-TARS processor pixels are converted with the shipped frame table. The summary includes metrics by suite and partitions the 3,128 evidence-bearing screens by correct action and at least one grounded occurrence. [Spatial settings](configs/metrics_default.json) · [Processor frame sizes](configs/uitars_processor_frames.csv)

## Replay memory and product choices

The subset CLI prepares single-step prompts, runs them against an OpenAI-compatible model with concurrent requests, and scores saved responses. Preparing and scoring need only the checkout and the relevant local files.

```bash
python3 scripts/eval_memory_and_binding.py prepare --subset stratified_389 \
  --model Qwen3-VL-8B --output results/decisions.jsonl
python3 scripts/eval_memory_and_binding.py prepare --subset choices_15 \
  --model Qwen3-VL-8B --output results/choices.jsonl
python3 scripts/eval_memory_and_binding.py run --manifest results/choices.jsonl \
  --output results/choice-responses.jsonl --workers 8
python3 scripts/eval_memory_and_binding.py score --manifest results/choices.jsonl \
  --responses results/choice-responses.jsonl --output_dir results/choice-scores
```

Use the same `run` and `score` commands with the decisions manifest to evaluate the 389 steps.

| Subset | Arms built directly from the dataset | Additional arms with `--trajectory_predictions_dir results/qwen` on `prepare` |
| --- | --- | --- |
| `stratified_389` | `empty`, `verified_facts` | `unfiltered_self`, `selective_top3_self` |
| `choices_15` | `empty`, `verified_source_facts`, `counterfactual_swapped_facts` | `self_written_notes` |

The 389 steps comprise 71 comparative choices, 254 routine UI decisions, and 64 terminal decisions. Top-3 retrieval ranks prior notes by character-bigram cosine similarity, weighted 0.75 for the goal and 0.25 for the last three action intents.

Each of the 15 cross-page cases has a GUI-action prompt and two product-choice prompts with opposite option orders. A product choice earns credit only when both orders select the expected product. GUI scoring distinguishes a tap on an accepted control from a tap elsewhere on the expected product card. Swapping the attribute values changes which product and controls are correct while preserving the screenshot. The dataset-only arms produce 778 stratified requests and 135 cross-page requests per model.

## Licenses

The source code and scripts use the [MIT License](LICENSE). Follow the terms included with your copy of the dataset.

[Interactive Project Page](https://collab-gen.github.io/MCSBench/)
