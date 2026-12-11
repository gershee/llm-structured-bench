#!/usr/bin/env bash
# Part 2 experiment: LoRA fine-tune Qwen2.5-0.5B-Instruct on Cleaned E2E *train* data (CPU),
# then evaluate base vs fine-tuned with the same harness on the 120 held-out *test* items.
#
# Both models go through the identical export path (HF safetensors -> `ollama create -q q4_K_M`
# with the same chat template), so the only difference between them is the LoRA delta.
# Requires: .venv-ft (finetune/requirements.txt), ollama running, data/raw/train-fixed.no-ol.csv.
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${CONFIG:-finetune/config_qwen0.5b_cpu.json}"
OUT="${OUT:-finetune/out/qwen0.5b_lora_cpu}"
RES="results/finetune"
LIMIT="${LIMIT:-120}"
TAG="${TAG:-lora_qwen0.5b_cpu_$(date +%Y-%m-%d)}"
BASE_REPO="Qwen/Qwen2.5-0.5B-Instruct"
BASE_REV="${BASE_REV:-7ae557604adf67be50417f59c2c2f167def9a775}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" TOKENIZERS_PARALLELISM=false
mkdir -p "$RES" models

# 1. Splits (deterministic; asserts zero train/dev/test leakage)
.venv-ft/bin/python scripts/build_e2e_train.py

# 2. Train (skip with SKIP_TRAIN=1 if $OUT/merged already exists)
if [[ "${SKIP_TRAIN:-0}" != "1" ]]; then
  .venv-ft/bin/python scripts/finetune_lora.py --config "$CONFIG" --output-dir "$OUT"
fi
cp "$OUT/train_log.jsonl" "$RES/${TAG}_train_log.jsonl"
cp "$OUT/run_summary.json" "$RES/${TAG}_train_summary.json"
cp data/finetune/split_manifest.json "$RES/${TAG}_split_manifest.json"

# 3. Export both models through the same path
if [[ ! -d models/qwen2.5-0.5b-instruct ]]; then
  # HF cache uses symlinks, which `ollama create` rejects, so copy real files.
  SNAP="$(.venv-ft/bin/huggingface-cli download "$BASE_REPO" --revision "$BASE_REV" --quiet)"
  cp -RL "$SNAP" models/qwen2.5-0.5b-instruct
fi
mk() {  # mk <weights dir> <ollama name>
  { echo "FROM $PWD/$1"; printf 'TEMPLATE """'; cat finetune/qwen2.5_chat.template; echo '"""'; } \
    > "finetune/out/Modelfile.$2"
  ollama create "$2" -q q4_K_M -f "finetune/out/Modelfile.$2"
}
mk models/qwen2.5-0.5b-instruct e2e-qwen0.5b-base
mk "$OUT/merged" e2e-qwen0.5b-lora

# 4. Evaluate on the held-out test items (schema_retry omitted: its first attempt is identical
#    to prompt_only at temperature 0 / fixed seed, see README part 1)
uv run python -m llm_bench run \
  --task e2e_restaurant --backend ollama --base-url http://127.0.0.1:11434 \
  --models e2e-qwen0.5b-base e2e-qwen0.5b-lora --modes prompt_only json_schema \
  --limit "$LIMIT" --warmup --timeout 300 \
  --notes "Part 2: base vs LoRA (same export path, q4_K_M). Training: see ${TAG}_train_summary.json" \
  --output "$RES/${TAG}.json" --jsonl "$RES/${TAG}.jsonl" \
  --markdown "$RES/${TAG}.md" --chart "$RES/${TAG}.png" --resume
