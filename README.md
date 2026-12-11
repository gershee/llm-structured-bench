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
- **Validity carried over into accuracy for two of three models.** Field accuracy rose from 57.5% to
  84.2% for qwen2.5:1.5b and from 29.6% to 52.9% for llama3.2:1b, with non-overlapping bootstrap
  intervals. For qwen2.5:0.5b (55.4% → 61.3%) the intervals overlap: no significant difference.
- **Validate+retry recovered few failures and cost tail latency.** One repair turn fixed 1/3,
  1/15 and 5/10 failed items; llama3.2:1b mostly repeated the same invalid output (`"name": null`).
  The extra turn roughly doubled p95 latency for qwen2.5:1.5b (28.6 s → 56.8 s). Constrained
  decoding showed no measurable latency or tok/s penalty at this sample size.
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
