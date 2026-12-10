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

<!-- RESULTS -->

## Limitations (read before quoting any number)

- **Weak, shared CPU host.** Intel Core i5-7360U (2 cores / 4 threads, 2017 laptop class), 8 GB
  RAM, macOS 13, no GPU. The machine was also serving light web traffic. Latency and tok/s numbers
  describe this box only; they say nothing about GPU serving throughput and must not be
  extrapolated.
- **Small subsample.** 30 of the 120 items per (model, mode) to keep the run to a few hours. CIs
  are correspondingly wide; differences inside overlapping intervals are not significant.
- **Concurrency 1.** No batching or parallel requests, so this is single-stream latency, not
  server throughput.
- **Tiny models, Q4 quantization** (Ollama default tags). Accuracy reflects these specific
  quantized builds (digests recorded in the manifest), not the full-precision models.
- **Label noise.** The cleaned E2E test set still contains some MR/text mismatches
  (Toyama et al., 2022 count residual insertion/substitution errors), and some labels are
  inherently ambiguous from text ("expensive" vs `high` vs `more than £30`). The ceiling is below
  100%.
- **One prompt, one seed.** No prompt tuning per model; no repeated runs to measure run-to-run
  variance.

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
  tasks/        task abstraction; e2e_restaurant (default), incident_synthetic
  backends/     OpenAI-compatible SSE client, Ollama native NDJSON client, backend metadata
  runner.py     modes, retry loop, per-request metrics, --resume
  report.py     aggregation, Wilson + bootstrap CIs, manifest, Markdown
  plot.py       chart (matplotlib, optional extra)
  data/         packaged 120-item E2E subset (CC BY-SA 4.0)
scripts/        dataset builder, CPU suite runner
results/        raw JSONL, summary JSON, REPORT.md, chart
tests/          offline tests with an in-process mock server
```

## License

Code: MIT (see `LICENSE`). Data file `src/llm_bench/data/e2e_restaurant_120.jsonl`: CC BY-SA 4.0,
derived from the Cleaned E2E NLG Challenge dataset; attribution in `data/README.md`.
