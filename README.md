# llm-structured-bench

A small, reproducible benchmark for **structured JSON extraction with open-weights LLMs**, comparing
three ways of getting schema-valid output from a model:

| Mode | What it does |
| --- | --- |
| `prompt_only` | Schema described in the prompt only. One unconstrained attempt. |
| `json_schema` | Constrained decoding: the JSON Schema is passed to the server (`format=<schema>` on Ollama, `response_format: json_schema` on OpenAI-compatible servers such as vLLM / llama.cpp), which restricts sampling to schema-valid tokens. One attempt. |
| `schema_retry` | Validate + retry: unconstrained first attempt; if it fails JSON/schema validation, the validator errors are fed back in a repair turn (up to `--max-retries`, default 1). |

For every request it records schema validity, field-level accuracy against gold labels, TTFT,
decode tokens/s, and end-to-end latency, then aggregates per (model, mode) with confidence
intervals and writes a SHA-256-fingerprinted run manifest (dataset, schema, raw results, hardware,
backend version, model quantization/digest).

## Why

"Just ask for JSON" works until it doesn't. The interesting engineering questions are how often
small models break the contract, whether constrained decoding fixes that, what it costs in latency,
and whether validity actually translates into correct fields. This repo measures those things with
real numbers on stated hardware instead of guessing.

## Quickstart

```bash
uv sync
uv run pytest                      # offline: mock OpenAI-SSE + Ollama-NDJSON server, no models
uv run python -m llm_bench list-tasks
uv run python -m llm_bench dataset-info --task e2e_restaurant

# Real run against a local Ollama
ollama pull qwen2.5:0.5b
uv run python -m llm_bench run --backend ollama --base-url http://127.0.0.1:11434 \
  --models qwen2.5:0.5b --limit 10 --warmup \
  --output results/my_run.json --markdown results/my_run.md --chart results/my_run.png

# Re-render a report (and chart) from raw JSONL
uv run python -m llm_bench report --input results/my_run.jsonl \
  --output results/my_run.md --chart results/my_run.png
```

`scripts/run_cpu_suite.sh` reproduces the published run end to end (`LIMIT=120` for all items).
`--resume` skips (model, mode, example) triples already present in the JSONL, so long runs can be
interrupted and continued.

## Method

**Dataset.** `e2e_restaurant` (default): 120 items sampled from the test split of the
*Cleaned E2E NLG Challenge* dataset (Dušek, Howcroft & Rieser, INLG 2019; original E2E data by
Novikova, Dušek & Rieser, SIGDIAL 2017), **CC BY-SA 4.0**,
[tuetschek/e2e-cleaning](https://github.com/tuetschek/e2e-cleaning) @ `164acdf`. E2E is a
data-to-text dataset; here it is used in reverse: given the crowd-written restaurant description,
extract the meaning representation as an 8-key JSON record (`name`, `eatType`, `food`, `priceRange`,
`customerRating`, `area`, `familyFriendly`, `near`; enums, a boolean and nullable fields). Sampling
is deterministic (120 unique MRs, one reference each, `random.Random(20261210)`); see
[`data/README.md`](data/README.md) and `scripts/build_e2e_subset.py`. A second, synthetic
`incident_synthetic` task (25 hand-written incident reports, nested schema) is kept for tests and
as a harder schema; it is not part of the published results.

**Scoring.**
- *Schema valid*: the raw completion parses as exactly one JSON object and validates against the
  Draft 2020-12 schema. Strict: markdown fences count as invalid. *Lenient valid* additionally
  strips fences/prose before validating, to separate "wrong format" from "wrong content".
- *Field accuracy*: per-field exact match after whitespace/case normalization; null vs null is
  correct, null vs value is wrong. Invalid outputs score 0 on every field (so this is an
  end-to-end number, not conditional on validity).
- *Exact record*: all 8 fields correct. *Slot F1*: micro F1 over non-null slots.
- *Timing*: TTFT = client wall clock from request to first non-empty content chunk (first
  attempt). Latency = wall clock for all attempts of the item. Decode tok/s = server-reported
  `eval_count / eval_duration` on Ollama (client-side estimate on OpenAI-compatible servers).
- *Intervals*: Wilson 95% CI for rates; percentile bootstrap (2000 resamples, fixed seed) 95% CI for
  mean field accuracy. p50/p95 by linear interpolation.

**Protocol.** Temperature 0, seed 42, `max_tokens` 512, one untimed warmup request per model,
requests strictly sequential (concurrency 1), models run one after another.

## Results (CPU, 2026-12-10)

Hardware: Intel Core i5-7360U @ 2.30 GHz (2 physical / 4 logical cores), 8 GB RAM, macOS 13.7.8,
**CPU only**. Ollama 0.9.4, native `/api/chat` backend. Models (Ollama default tags):
`qwen2.5:0.5b` (Q4_K_M, digest a8b0c5157701), `llama3.2:1b` (Q8_0, baf6a787fdff),
`qwen2.5:1.5b` (Q4_K_M, 65ec06548149). **N = 30 items per (model, mode)** (first 30 of the 120),
270 timed requests, about 80 minutes of request time. Full generated report with per-field accuracy
and the SHA-256 manifest: [`results/REPORT.md`](results/REPORT.md); raw per-request rows:
`results/e2e_cpu_i5-7360U_2026-12-10.jsonl`.

![Schema validity and field accuracy by model and mode](results/e2e_cpu_i5-7360U_2026-12-10.png)

| Model | Mode | Schema valid [95% Wilson] | Field acc [95% bootstrap] | Exact record | Retried / recovered | Latency p50 / p95 (s) | Decode tok/s p50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen2.5:0.5b | prompt_only | 90.0% [74.4, 96.5] | 55.4% [46.7, 63.7] | 0.0% | - | 14.2 / 19.0 | 7.2 |
| qwen2.5:0.5b | json_schema | 100.0% [88.6, 100.0] | 61.3% [55.4, 66.7] | 0.0% | - | 13.4 / 17.1 | 7.5 |
| qwen2.5:0.5b | schema_retry | 93.3% [78.7, 98.2] | 56.2% [47.9, 64.2] | 0.0% | 3 / 1 | 14.6 / 32.3 | 7.2 |
| llama3.2:1b | prompt_only | 50.0% [33.1, 66.8] | 29.6% [18.3, 40.8] | 0.0% | - | 9.0 / 10.7 | 9.7 |
| llama3.2:1b | json_schema | 100.0% [88.6, 100.0] | 52.9% [47.5, 58.3] | 0.0% | - | 9.3 / 10.7 | 9.7 |
| llama3.2:1b | schema_retry | 53.3% [36.1, 69.8] | 30.8% [19.6, 41.7] | 0.0% | 15 / 1 | 13.6 / 19.5 | 9.6 |
| qwen2.5:1.5b | prompt_only | 66.7% [48.8, 80.8] | 57.5% [42.9, 72.5] | 16.7% | - | 24.3 / 28.6 | 4.0 |
| qwen2.5:1.5b | json_schema | 100.0% [88.6, 100.0] | 84.2% [80.4, 87.9] | 20.0% | - | 24.2 / 27.6 | 4.2 |
| qwen2.5:1.5b | schema_retry | 83.3% [66.4, 92.7] | 70.0% [57.5, 80.8] | 16.7% | 10 / 5 | 25.3 / 56.8 | 4.2 |

What this run shows (and only on this setup):

- **Constrained decoding produced 30/30 schema-valid records for all three models**, vs 50–90%
  for prompt-only. The Wilson lower bound for 30/30 is 88.6%, so "100%" here means "at least
  ~89% with 95% confidence", not "never fails".
- **Constrained decoding raised accuracy only by rescuing invalid records, which score 0.** Paired on
  the same 30 items, constrained minus prompt-only is +5.8 points [0.0, +12.9] for qwen2.5:0.5b,
  +23.3 [+14.6, +32.5] for llama3.2:1b and +26.7 [+13.3, +40.4] for qwen2.5:1.5b. Where both outputs
  were valid (27, 15 and 20 items), the average difference is 0.0.
- **Validate+retry recovered few failures and cost tail latency.** One repair turn fixed 1/3,
  1/15 and 5/10 failed items; llama3.2:1b mostly repeated the same invalid output (`"name": null`).
  Retry gets two model calls to constrained decoding's one and still scored lower (by 14.2 points
  [4.6, 25.8] on qwen2.5:1.5b). The extra turn roughly doubled p95 latency for qwen2.5:1.5b (28.6 s → 56.8 s).
  Constrained decoding showed no measurable latency or tok/s penalty at this sample size.
- **Markdown fences were not the problem.** Strict and fence-stripping ("lenient") validity were
  identical in every cell; failures were schema-level: `null` for the required `name`, and values
  outside the enum (`"less than £30"`, `"sushi"`, `"near Raja Indian Cuisine"` as an area).
- **Sanity check on determinism:** at temperature 0 / seed 42, the first attempt of `schema_retry`
  is the same request as `prompt_only`, and its failure rate matched exactly (10% / 50% / 33.3%).
- Exact whole-record match stays low (0–20%) even when valid: the small models often miss or
  mislabel one of eight slots, and the labels themselves have some noise (see Limitations).

## Limitations (read before quoting any number)

- **Weak, shared CPU host.** Intel Core i5-7360U (2 cores / 4 threads, 2017 laptop class), 8 GB
  RAM, macOS 13, no GPU. The machine was also serving light web traffic. Latency and tok/s numbers
  describe this box only; they say nothing about GPU serving throughput and must not be
  extrapolated.
- **Small subsample.** 30 of the 120 items per (model, mode) to keep the run to a few hours. CIs
  are correspondingly wide; differences inside overlapping intervals are not significant.
- **Concurrency 1.** No batching or parallel requests, so this is single-stream latency, not
  server throughput.
- **Tiny models, quantized builds** (Ollama default tags: Q4_K_M for the two Qwen models, Q8_0 for
  llama3.2:1b, so quantization is not held constant across models). Accuracy reflects these
  specific builds (digests recorded in the manifest), not the full-precision models.
- **Label noise.** The cleaned E2E test set still contains some MR/text mismatches
  (Toyama et al., 2022 count residual insertion/substitution errors), and some labels are
  inherently ambiguous from text ("expensive" vs `high` vs `more than £30`). The ceiling is below
  100%.
- **One prompt, one seed.** No prompt tuning per model; no repeated runs to measure run-to-run
  variance.

## Fine-tuning experiment: LoRA on a laptop CPU (2026-12-10)

One small, honest question: does a LoRA fine-tune on in-domain examples beat prompting the same
small model? Everything below ran on the same CPU-only Mac as the results above, at $0.

**Data, no leakage.** Training examples come from the Cleaned E2E *train* split
(`cleaned-data/train-fixed.no-ol.csv`, same repo/commit, sha256 `12a4f59e…5b325`; upstream already
removed MRs that overlap the test set). `scripts/build_e2e_train.py` deterministically
(`random.Random(20261211)`) builds 2000 train / 200 dev items with disjoint MRs, and asserts zero
overlap with the 120 test items by MR string, by parsed record, and by normalized text
(`data/finetune/split_manifest.json`). 38 train MRs that do not parse into the schema were dropped.

**Training.** `scripts/finetune_lora.py` + `finetune/config_qwen0.5b_cpu.json`: PEFT LoRA on
`Qwen/Qwen2.5-0.5B-Instruct` (revision `7ae5576`), r=16, alpha=32, dropout 0.05 on all
attention and MLP projections (8.8M trainable params, 1.75%), fp32, AdamW lr 2e-4 with linear
warmup/decay, batch 2 x grad-accum 2, seed 42, loss on the completion tokens only. Prompts are
built from the benchmark's own system/user prompt and the model's chat template, so training
and evaluation see the identical input; the target is the compact 8-key JSON record.
A timing probe measured ~20 s per example on this CPU, so a full epoch over 2000 examples
(~11 h) was not practical. **The run used the first 200 train examples, 1 epoch = 50 optimizer
steps.**

| Training run | Value |
| --- | --- |
| Hardware | Intel Core i5-7360U (2C/4T), 8 GB RAM, macOS 13.7.8, CPU only, 2 torch threads |
| Software | torch 2.2.2 (CPU), transformers 4.46.3, peft 0.13.2 (`finetune/requirements.txt`) |
| Examples / steps / tokens | 200 / 50 / 67,987 |
| Wall clock | 4,382 s (73 min) |
| Peak RSS | 2.45 GB |
| Dev completion loss (40 dev items) | 0.2445 → 0.0340 |
| Cost | $0 (local) |

Logs: `results/finetune/lora_qwen0.5b_cpu_2026-12-10_train_log.jsonl` and
`…_train_summary.json`. Weights are not committed.

**Evaluation.** The base model and the merged LoRA model went through the identical export path
(HF safetensors → `ollama create -q q4_K_M` with the same chat template), so the only difference
between them is the LoRA delta. Same harness, same protocol as above (temperature 0, seed 42),
**all 120 test items**, modes `prompt_only` and `json_schema` (`schema_retry` was skipped: its
first attempt is the same request as `prompt_only`). 480 requests on the same Mac.
`scripts/run_finetune_experiment.sh` reproduces the whole pipeline;
`scripts/analyze_finetune.py` computes the paired comparison.

| Model (Q4_K_M) | Mode | Schema valid [95% Wilson] | Field acc [95% bootstrap] | Exact record [95% Wilson] | Latency p50 (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B base | prompt_only | 94.2% [88.4, 97.2] | 53.4% [49.4, 57.3] | 1.7% | 12.0 |
| Qwen2.5-0.5B base | json_schema | 100.0% [96.9, 100.0] | 56.7% [53.0, 59.9] | 1.7% | 12.0 |
| Qwen2.5-0.5B + LoRA | prompt_only | 98.3% [94.1, 99.5] | 85.0% [81.9, 87.8] | 35.8% [27.8, 44.7] | 10.7 |
| Qwen2.5-0.5B + LoRA | json_schema | 100.0% [96.9, 100.0] | 86.2% [83.9, 88.4] | 35.8% [27.8, 44.7] | 10.6 |

Paired on the same 120 items, LoRA minus base field accuracy: **+31.6 points [+27.0, +35.7]**
prompt-only and **+29.6 points [+25.8, +33.4]** with constrained decoding (paired bootstrap,
2000 resamples). The tuned model scored better on 105 items, worse on 6, in each mode.
Full report with per-field accuracy and manifest: `results/finetune/lora_qwen0.5b_cpu_2026-12-10.md`.

**How much of this needs a model?** Less than the table above suggests. `scripts/lookup_baseline.py`
is a plain string lookup: for each field it picks the longest value that was seen in the same 200
training examples and appears in the text. `familyFriendly` is true or false, so there is nothing to
look up, and it gets a small hand-written rule instead.

| Same 120 test items | Field acc [95% bootstrap] | Exact record [95% Wilson] |
| --- | ---: | ---: |
| String lookup | 88.3% [86.0, 90.5] | 42.5% [34.0, 51.4] |
| LoRA, prompt_only | 85.0% [81.9, 87.8] | 35.8% [27.8, 44.7] |
| LoRA, json_schema | 86.2% [83.9, 88.4] | 35.8% [27.8, 44.7] |

- Paired on the same items, LoRA minus lookup is -3.3 points [-6.2, -0.8] prompt-only and -2.1
  [-4.3, +0.2] with constrained decoding. So the lookup is ahead of the first and about level with
  the second.
- The hand-written rule helps the lookup. Without it, the lookup drops to 80.0%, below the LoRA.
  Leaving `familyFriendly` out for both gives -3.2 [-6.2, -0.5] and -2.0 [-4.4, +0.5].
- The lookup has it easy here: every name, landmark and food in the test set already appears in the
  200 examples. [Further down](#the-same-test-with-new-names-landmarks-and-foods) they are swapped
  for new ones.

The LoRA run shows that 200 examples are enough for a 0.5B model to learn this label format. It
doesn't show that you need a model for this task. Run the lookup with
`uv run python scripts/lookup_baseline.py`; the output is in `results/finetune/lookup_baseline.json`.

What this shows (and only on this setup):

- **200 examples and 73 CPU minutes moved field accuracy from ~55% to ~85%** for a 0.5B model.
  For comparison only (different N, different export): in the part-1 run, `qwen2.5:1.5b` with
  constrained decoding reached 84.2% on the first 30 items; the tuned 0.5B model scored 84.6% on
  those same 30 items with constrained decoding.
- **The gain is mostly label conventions, not general reading ability.** The largest per-field
  jumps are `eatType` (14% → 78%), `customerRating` (30–32% → 75–76%) and `priceRange`
  (33–35% → 64–65%): the dataset's own label vocabulary (e.g. on item e2e-001 the base model
  wrote the out-of-enum `"expensive"` where the label is `"more than £30"`). That is what
  in-domain fine-tuning is for, but it also means
  this result does not transfer to other schemas or text.
- **Fine-tuning and constrained decoding solve different problems.** Constrained decoding fixed
  validity (100%) but barely moved accuracy for the base model (+3.3 points). The fine-tune fixed
  accuracy; the remaining 2/120 prompt-only failures were still schema violations (`"moderate"`
  as a rating, `"City centre"` capitalized), which constrained decoding then removed.
- The tuned model emits compact JSON (median 58 vs 71 completion tokens), which likely explains
  most of its ~1.3 s lower p50 latency here.
- **Sanity check:** the re-exported base model behaves like the official `qwen2.5:0.5b` tag on the
  first 30 items (field accuracy 55.8% / 58.8% vs 55.4% / 61.3% in part 1).

Limitations specific to this experiment:

- **One run, one seed, one hyperparameter setting**, 200 of 2000 prepared training examples, no
  hyperparameter search, no repeat runs. The dev split was only used for loss, not for model
  selection.
- **Small model, quantized for serving.** Both models were evaluated as Q4_K_M; numbers for the
  fp32 adapter itself were not measured.
- **Same-distribution test.** Train and test come from the same dataset (different MRs, no text
  overlap), so this measures in-domain gains only, and every test name, landmark and food also
  appears in the 200 training examples. The tuned model hasn't been run on the `e2e_unseen` split.
- Training ran on a shared host that was also serving web traffic and swapping, so the wall-clock
  time is an upper bound for this CPU, not a benchmark of it.

With real GPUs I would: train on all 2000 examples (and more) for several seeds; sweep rank,
learning rate and data size to get a learning curve (how many examples are actually needed);
compare against 1.5B/3B bases and a full fine-tune; evaluate on a held-out *different* schema to
measure how much of the gain is just label vocabulary; and serve the adapter with vLLM
(`--enable-lora`) to compare unmerged-adapter latency. `scripts/finetune_lora.py` already uses
CUDA + bf16 when available, but it has **only been run on this CPU**.

## The same test with new names, landmarks and foods

`e2e_unseen` is the same 120 test items with every name, landmark and food replaced. "The Phoenix"
became "The Heron", and Indian food became Ethiopian. None of the new values appear anywhere in the
2,000 training rows or 200 dev rows, and `tests/test_unseen_split.py` checks that. Nothing else in the
texts changed, so each item is compared with its own original.

| Field acc [95% bootstrap], 120 items | Original values | New values | Change, paired |
| --- | ---: | ---: | ---: |
| String lookup | 88.3% [86.0, 90.5] | 0.0% | -88.3 [-90.4, -85.9] |
| String lookup, "unknown" as a missing name | 88.3% [86.0, 90.5] | 55.8% [53.3, 58.1] | -32.5 [-34.0, -31.0] |
| Hand-written rules | 85.8% [82.9, 88.5] | 85.7% [82.7, 88.4] | -0.1 [-0.3, 0.0] |
| Base, prompt_only | 53.4% [49.4, 57.3] | not run | |
| Base, json_schema | 56.7% [53.0, 59.9] | not run | |
| LoRA, prompt_only | 85.0% [81.9, 87.8] | not run | |
| LoRA, json_schema | 86.2% [83.9, 88.4] | not run | |

- **The lookup breaks, as expected.** It can't return a name it hasn't seen, and a record without a
  name is invalid, so every item scores 0. The second row fills in "unknown" to show what it still
  gets right.
- **That doesn't mean you need a model.** `scripts/rules_baseline.py` takes capitalised phrases as
  names and landmarks, and reads the allowed labels and foods from the schema. It barely notices the
  new values. On the original items it is level with the LoRA: LoRA minus rules is -0.8 points
  [-4.3, +2.5] prompt-only and +0.4 [-2.5, +3.6] with constrained decoding.
- **No model has been run on the new values.** The saved outputs answer the old texts, so scoring them
  here would be wrong. The tuned weights aren't in the repo, so that needs a new training run, then
  both splits again.

What this split can't tell you: the sentences are the same ones as before, only the names, landmarks
and foods are new. The other five fields use fixed labels, which training does contain. The prompt
lists the new foods next to the old ones. And a base model may well have met words like "Thai" before.

`uv run python scripts/score_unseen.py` rebuilds the numbers in `results/unseen/unseen_values.json`.
To add a model, run it on both splits and score the two files together:

```bash
for task in e2e_restaurant e2e_unseen; do
  uv run python -m llm_bench run --task "$task" --backend ollama \
    --base-url http://127.0.0.1:11434 --models e2e-qwen0.5b-base e2e-qwen0.5b-lora \
    --modes prompt_only json_schema --warmup --timeout 300 --output "results/unseen/$task.json"
done
uv run python scripts/score_unseen.py --seen-jsonl results/unseen/e2e_restaurant.jsonl \
  --unseen-jsonl results/unseen/e2e_unseen.jsonl --output results/unseen/model_scores.json
```

## Running on a GPU box

Nothing in the harness is Ollama-specific: `--backend openai` talks to any OpenAI-compatible
`/v1/chat/completions` endpoint with SSE streaming and `response_format: {type: json_schema}`.

```bash
# vLLM (guided decoding backs response_format json_schema)
vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8000
uv run python -m llm_bench run --backend openai --base-url http://127.0.0.1:8000/v1 \
  --models Qwen/Qwen2.5-1.5B-Instruct --limit 120 --warmup \
  --output results/e2e_gpu.json --markdown results/e2e_gpu.md --chart results/e2e_gpu.png

# llama.cpp server (GGUF; json_schema is converted to a GBNF grammar)
llama-server -m qwen2.5-1.5b-instruct-q4_k_m.gguf --port 8080
uv run python -m llm_bench run --backend openai --base-url http://127.0.0.1:8080/v1 --models local ...
```

`--api-key` adds a Bearer token for hosted endpoints (e.g. a vLLM container on a GPU cloud).
The manifest records `nvidia-smi` GPU name/memory when available. No GPU results are published
here yet.

## Repository layout

```
src/llm_bench/
  tasks/        task abstraction; e2e_restaurant (default), e2e_unseen, incident_synthetic
  backends/     OpenAI-compatible SSE client, Ollama native NDJSON client, backend metadata
  runner.py     modes, retry loop, per-request metrics, --resume
  report.py     aggregation, Wilson + bootstrap CIs, manifest, Markdown
  plot.py       chart (matplotlib, optional extra)
  data/         packaged 120-item E2E subset, and the same items with new values (CC BY-SA 4.0)
scripts/        dataset builders, CPU suite runner, LoRA fine-tune + experiment pipeline,
                lookup_baseline.py and rules_baseline.py (no model), score_unseen.py
finetune/       LoRA config, pinned training requirements, Ollama chat template
data/finetune/  deterministic train/dev splits from the E2E train set + leakage manifest
results/        raw JSONL, summary JSON, REPORT.md, chart
tests/          offline tests with an in-process mock server
```

## License

Code: MIT (see `LICENSE`). Data files `src/llm_bench/data/e2e_restaurant_120.jsonl` and
`e2e_unseen_120.jsonl`: CC BY-SA 4.0, derived from the Cleaned E2E NLG Challenge dataset; attribution in `data/README.md`.
