#!/usr/bin/env bash
set -euo pipefail

# In one terminal: scripts/run_vllm_example.sh serve
# In another: OPENAI_BASE_URL=http://127.0.0.1:8000/v1 scripts/run_vllm_example.sh eval
# MCS_MODEL_ROOT can hold a local Qwen/Qwen3-VL-8B-Instruct checkout.
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
checkpoint="Qwen/Qwen3-VL-8B-Instruct"
model="Qwen3-VL-8B"
case "${1:-help}" in
  serve)
    shift
    exec vllm serve "${MCS_MODEL_ROOT:+${MCS_MODEL_ROOT}/}${checkpoint}" \
      --served-model-name "$model" --host 127.0.0.1 --port 8000 "$@"
    ;;
  eval)
    shift
    exec python3 "$repo_dir/scripts/run_eval.py" --backend openai_compat \
      --model "$model" --memory_mode self --interface joint \
      --output_dir results/qwen3-vl-8b "$@"
    ;;
  help|-h|--help)
    echo "Usage: $0 serve [vllm options] | eval [evaluation options]"
    ;;
  *)
    echo "Expected serve or eval. Use --help for usage." >&2
    exit 2
    ;;
esac
