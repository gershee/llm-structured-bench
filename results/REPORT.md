# Benchmark Report — e2e_restaurant

![Benchmark Chart (e2e_restaurant)](e2e_cpu_i5-7360U_2026-12-10.png)

## Summary Table

| Model | Mode | N | Schema valid (95% Wilson) | Lenient valid | Field acc (95% bootstrap) | Exact record | Slot/List F1 | Retry / Recovered | TTFT p50/p95 ms | Latency p50/p95 ms | Decode tok/s p50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5:0.5b` | `prompt_only` | 30 | 90.0% [74.4, 96.5] | 90.0% | 55.4% [46.7, 63.7] | 0.0% | 62.6% | 0.0% / - | 4494 / 6342 | 14240 / 18970 | 7.2 |
| `qwen2.5:0.5b` | `json_schema` | 30 | 100.0% [88.6, 100.0] | 100.0% | 61.3% [55.4, 66.7] | 0.0% | 69.1% | 0.0% / - | 4039 / 5779 | 13448 / 17096 | 7.5 |
| `qwen2.5:0.5b` | `schema_retry` | 30 | 93.3% [78.7, 98.2] | 93.3% | 56.2% [47.9, 64.2] | 0.0% | 63.5% | 10.0% / 33.3% | 4499 / 6562 | 14573 / 32346 | 7.2 |
| `llama3.2:1b` | `prompt_only` | 30 | 50.0% [33.1, 66.8] | 50.0% | 29.6% [18.3, 40.8] | 0.0% | 30.9% | 0.0% / - | 2544 / 3678 | 8986 / 10710 | 9.7 |
| `llama3.2:1b` | `json_schema` | 30 | 100.0% [88.6, 100.0] | 100.0% | 52.9% [47.5, 58.3] | 0.0% | 58.9% | 0.0% / - | 2668 / 3612 | 9315 / 10747 | 9.7 |
| `llama3.2:1b` | `schema_retry` | 30 | 53.3% [36.1, 69.8] | 53.3% | 30.8% [19.6, 41.7] | 0.0% | 32.4% | 50.0% / 6.7% | 2503 / 3368 | 13628 / 19523 | 9.6 |
| `qwen2.5:1.5b` | `prompt_only` | 30 | 66.7% [48.8, 80.8] | 66.7% | 57.5% [42.9, 72.5] | 16.7% | 58.2% | 0.0% / - | 7194 / 10172 | 24250 / 28639 | 4.0 |
| `qwen2.5:1.5b` | `json_schema` | 30 | 100.0% [88.6, 100.0] | 100.0% | 84.2% [80.4, 87.9] | 20.0% | 86.5% | 0.0% / - | 6906 / 9913 | 24197 / 27622 | 4.2 |
| `qwen2.5:1.5b` | `schema_retry` | 30 | 83.3% [66.4, 92.7] | 83.3% | 70.0% [57.5, 80.8] | 16.7% | 71.5% | 33.3% / 50.0% | 7104 / 9355 | 25312 / 56807 | 4.2 |

_Notes: `schema_retry` = validate+retry (unconstrained initial attempt + unconstrained repair loop). Field accuracy intervals shown above use a 2000-resample percentile bootstrap (`field_accuracy_boot_ci95`); JSON output also retains `field_accuracy_ci95` (approx. Wilson (fractional)). Decode tok/s p50 reports server-side decode rate when available, else client wall-clock rate._

## Per-Field Accuracy

| Field | `qwen2.5:0.5b` / `prompt_only` | `qwen2.5:0.5b` / `json_schema` | `qwen2.5:0.5b` / `schema_retry` | `llama3.2:1b` / `prompt_only` | `llama3.2:1b` / `json_schema` | `llama3.2:1b` / `schema_retry` | `qwen2.5:1.5b` / `prompt_only` | `qwen2.5:1.5b` / `json_schema` | `qwen2.5:1.5b` / `schema_retry` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `name` | 86.7% | 96.7% | 90.0% | 36.7% | 70.0% | 40.0% | 63.3% | 96.7% | 80.0% |
| `eatType` | 20.0% | 20.0% | 20.0% | 3.3% | 10.0% | 3.3% | 60.0% | 90.0% | 76.7% |
| `food` | 70.0% | 80.0% | 70.0% | 33.3% | 60.0% | 36.7% | 60.0% | 90.0% | 73.3% |
| `priceRange` | 36.7% | 36.7% | 36.7% | 23.3% | 33.3% | 23.3% | 46.7% | 63.3% | 53.3% |
| `customerRating` | 23.3% | 26.7% | 23.3% | 46.7% | 70.0% | 46.7% | 53.3% | 76.7% | 70.0% |
| `area` | 66.7% | 73.3% | 66.7% | 33.3% | 73.3% | 33.3% | 53.3% | 80.0% | 63.3% |
| `familyFriendly` | 56.7% | 63.3% | 56.7% | 30.0% | 53.3% | 33.3% | 60.0% | 80.0% | 66.7% |
| `near` | 83.3% | 93.3% | 86.7% | 30.0% | 53.3% | 30.0% | 63.3% | 96.7% | 76.7% |

## Run Manifest

- Task: `e2e_restaurant`
- Timestamp (UTC): `2026-12-11T00:04:40Z` | Local: `2026-12-10T19:04:40-05:00`
- Hardware: `Intel(R) Core(TM) i5-7360U CPU @ 2.30GHz`, 2 physical / 4 logical cores, 8.0 GB RAM, Darwin 13.7.8 (x86_64), Python 3.12.13
- Backend: `ollama` (version `0.9.4`) at `http://127.0.0.1:11434`
- Model `qwen2.5:0.5b`: family=qwen2, parameter_size=494.03M, quantization_level=Q4_K_M, format=gguf, digest=a8b0c5157701
- Model `llama3.2:1b`: family=llama, parameter_size=1.2B, quantization_level=Q8_0, format=gguf, digest=baf6a787fdff
- Model `qwen2.5:1.5b`: family=qwen2, parameter_size=1.5B, quantization_level=Q4_K_M, format=gguf, digest=65ec06548149
- Examples per (model, mode): `30` (total requests: `270`)
- Decoding params: `temperature=0.0`, `max_tokens=512`, `seed=42`, `max_retries=1`
- Dataset source: Cleaned E2E NLG Challenge dataset (test split, test-fixed.csv) (license: `CC BY-SA 4.0`)
- Citation: Dušek, Howcroft & Rieser (2019), Semantic Noise Matters for Neural Natural Language Generation, INLG 2019; original E2E data: Novikova, Dušek & Rieser (2017)
- Source URL: https://github.com/tuetschek/e2e-cleaning @ `164acdf98614`
- Dataset SHA-256: `022f4ea62f52aa6655cd6566b49f918be87db30d5bf49354104a67244da32a71`
- Schema SHA-256: `59fcb5cb2635ffa216451bcfb20056613a9fab14557530a57031c1e4bb748515`
- Raw JSONL SHA-256: `2df9b8e449022d7d789def13b101f4c66e4c76c7435569b941f8c3f8691f7eac`
- Manifest SHA-256: `5bd351f6ece8674153e18cc95501275bd9b5c8ea50bfdd8bd59596b86753e7d4`
- Notes: Per-model warmup call executed before timed requests. Subsample: first 30 of 120 examples (by example_id; the 120 were randomly sampled) per (model, mode) to keep CPU runtime to a few hours. Sequential requests, concurrency 1, ollama defaults (num_ctx/num_thread), host also serving light background web traffic.
