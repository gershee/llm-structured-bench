# Benchmark Report — e2e_restaurant

![Benchmark Chart (e2e_restaurant)](lora_qwen0.5b_cpu_2026-12-10.png)

## Summary Table

| Model | Mode | N | Schema valid (95% Wilson) | Lenient valid | Field acc (95% bootstrap) | Exact record | Slot/List F1 | Retry / Recovered | TTFT p50/p95 ms | Latency p50/p95 ms | Decode tok/s p50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `e2e-qwen0.5b-base` | `prompt_only` | 120 | 94.2% [88.4, 97.2] | 94.2% | 53.4% [49.4, 57.3] | 1.7% | 61.2% | 0.0% / - | 3549 / 5259 | 11999 / 14666 | 8.5 |
| `e2e-qwen0.5b-base` | `json_schema` | 120 | 100.0% [96.9, 100.0] | 100.0% | 56.7% [53.0, 59.9] | 1.7% | 64.9% | 0.0% / - | 3621 / 5167 | 11957 / 13742 | 8.5 |
| `e2e-qwen0.5b-lora` | `prompt_only` | 120 | 98.3% [94.1, 99.5] | 98.3% | 85.0% [81.9, 87.8] | 35.8% | 85.6% | 0.0% / - | 3748 / 5881 | 10739 / 13916 | 8.5 |
| `e2e-qwen0.5b-lora` | `json_schema` | 120 | 100.0% [96.9, 100.0] | 100.0% | 86.2% [83.9, 88.4] | 35.8% | 86.9% | 0.0% / - | 3619 / 5851 | 10640 / 13663 | 8.5 |

_Notes: `schema_retry` = validate+retry (unconstrained initial attempt + unconstrained repair loop). Field accuracy intervals shown above use a 2000-resample percentile bootstrap (`field_accuracy_boot_ci95`); JSON output also retains `field_accuracy_ci95` (approx. Wilson (fractional)). Decode tok/s p50 reports server-side decode rate when available, else client wall-clock rate._

## Per-Field Accuracy

| Field | `e2e-qwen0.5b-base` / `prompt_only` | `e2e-qwen0.5b-base` / `json_schema` | `e2e-qwen0.5b-lora` / `prompt_only` | `e2e-qwen0.5b-lora` / `json_schema` |
| --- | ---: | ---: | ---: | ---: |
| `name` | 81.7% | 87.5% | 95.0% | 96.7% |
| `eatType` | 14.2% | 14.2% | 78.3% | 79.2% |
| `food` | 65.0% | 69.2% | 90.8% | 92.5% |
| `priceRange` | 33.3% | 35.0% | 64.2% | 65.0% |
| `customerRating` | 30.0% | 31.7% | 75.0% | 75.8% |
| `area` | 71.7% | 75.8% | 93.3% | 94.2% |
| `familyFriendly` | 54.2% | 57.5% | 87.5% | 89.2% |
| `near` | 77.5% | 82.5% | 95.8% | 97.5% |

## Run Manifest

- Task: `e2e_restaurant`
- Timestamp (UTC): `2026-12-11T06:59:09Z` | Local: `2026-12-11T01:59:09-05:00`
- Hardware: `Intel(R) Core(TM) i5-7360U CPU @ 2.30GHz`, 2 physical / 4 logical cores, 8.0 GB RAM, Darwin 13.7.8 (x86_64), Python 3.12.13
- Backend: `ollama` (version `0.9.4`) at `http://127.0.0.1:11434`
- Model `e2e-qwen0.5b-base`: family=qwen2, parameter_size=494.03M, quantization_level=Q4_K_M, format=gguf, digest=b4d0c0df6d9b
- Model `e2e-qwen0.5b-lora`: family=qwen2, parameter_size=494.03M, quantization_level=Q4_K_M, format=gguf, digest=dbf538943ee0
- Examples per (model, mode): `120` (total requests: `480`)
- Decoding params: `temperature=0.0`, `max_tokens=512`, `seed=42`, `max_retries=1`
- Dataset source: Cleaned E2E NLG Challenge dataset (test split, test-fixed.csv) (license: `CC BY-SA 4.0`)
- Citation: Dušek, Howcroft & Rieser (2019), Semantic Noise Matters for Neural Natural Language Generation, INLG 2019; original E2E data: Novikova, Dušek & Rieser (2017)
- Source URL: https://github.com/tuetschek/e2e-cleaning @ `164acdf98614`
- Dataset SHA-256: `022f4ea62f52aa6655cd6566b49f918be87db30d5bf49354104a67244da32a71`
- Schema SHA-256: `59fcb5cb2635ffa216451bcfb20056613a9fab14557530a57031c1e4bb748515`
- Raw JSONL SHA-256: `77d424893f1f3e5caae0260ecae5189465ee2e495d6552fc690cb7e8ac754736`
- Manifest SHA-256: `17fb875487f1f66a90355da6ad2a8b05179eda576c1b893a9a7ea29e79dcbaa8`
- Notes: Per-model warmup call executed before timed requests. Executed with --resume enabled. Part 2: base vs LoRA (same export path, q4_K_M). Training: see lora_qwen0.5b_cpu_2026-12-10_train_summary.json
