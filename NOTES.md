Status: IN PROGRESS (part 1, started 2026-12-10)

# llm-structured-bench — working notes

## Done so far
- Baseline commit of the uncommitted scaffold (9195788).
- Picked public dataset: Cleaned E2E NLG Challenge test set (Dušek, Howcroft & Rieser 2019),
  CC BY-SA 4.0, github.com/tuetschek/e2e-cleaning @ 164acdf, cleaned-data/test-fixed.csv
  (sha256 99b43c27...). Task reversed: restaurant description -> 8-slot JSON record.
- Pulling qwen2.5:0.5b, llama3.2:1b, qwen2.5:1.5b into local ollama 0.9.4.

## In progress
- Task abstraction (e2e default, synthetic incident set kept for tests), ollama-native backend,
  retry mode redefined as prompt-only + validate + repair, chart, report, CI, README.
