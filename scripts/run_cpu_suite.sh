#!/usr/bin/env bash
# Reproduce the published CPU run (results/e2e_cpu_i5-7360U_2026-12-10.*).
# Requires: ollama running locally, uv installed. Downloads ~2.8 GB of model weights.
set -euo pipefail
cd "$(dirname "$0")/.."

MODELS=(qwen2.5:0.5b llama3.2:1b qwen2.5:1.5b)
LIMIT="${LIMIT:-30}"          # 30 of 120 examples per (model, mode); set LIMIT=120 for the full set
TAG="${TAG:-e2e_cpu_$(date +%Y-%m-%d)}"

for m in "${MODELS[@]}"; do ollama pull "$m"; done

uv run python -m llm_bench run \
  --task e2e_restaurant --backend ollama --base-url http://127.0.0.1:11434 \
  --models "${MODELS[@]}" --limit "$LIMIT" --warmup --max-retries 1 --timeout 300 \
  --output "results/${TAG}.json" --jsonl "results/${TAG}.jsonl" \
  --markdown "results/${TAG}.md" --chart "results/${TAG}.png" \
  --resume
