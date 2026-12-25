# Benchmark Data

## Cleaned E2E Restaurant Subset (`src/llm_bench/data/e2e_restaurant_120.jsonl`)

### Source & Attribution
- **Dataset**: Cleaned E2E NLG Challenge dataset (`cleaned-data/test-fixed.csv`, test split)
- **Repository**: <https://github.com/tuetschek/e2e-cleaning>
- **Commit**: `164acdf986146d76f18893b3de9488725deda4c2`
- **Raw CSV SHA-256**: `99b43c2769a09d62fc5d37dcffaa59d4092bcffdc611f226258681df61269b17`
- **Citation**:
  - Ondřej Dušek, David M. Howcroft, and Verena Rieser (2019). *Semantic Noise Matters for Neural Natural Language Generation*. INLG 2019.
  - Original E2E NLG Challenge dataset: Jekaterina Novikova, Ondřej Dušek, and Verena Rieser (2017). *The E2E Dataset: New Challenges for End-to-End Generation*. SIGDIAL 2017.

### License
- The E2E dataset derivative file (`src/llm_bench/data/e2e_restaurant_120.jsonl`) is distributed under **CC BY-SA 4.0** (matching the upstream Cleaned E2E dataset license).
- All benchmark code in this repository is licensed under the **MIT** license (see `LICENSE`).

### Sampling Procedure
- Unique meaning representations (`mr`) in `test-fixed.csv` are sorted lexicographically.
- 120 unique MRs are sampled using `random.Random(20261210).sample(sorted_mrs, 120)`.
- For each sampled MR, one human reference (`ref`) is selected using `rng.choice` over that MR's references in original file order.
- Each MR is parsed into an 8-key JSON object (`name`, `eatType`, `food`, `priceRange`, `customerRating`, `area`, `familyFriendly`, `near`), mapping `customer rating` -> `customerRating`, `familyFriendly` `yes`/`no` -> `true`/`false`, and omitted attributes -> `null`.

### How to Rebuild

```bash
mkdir -p data/raw
curl -L -o data/raw/test-fixed.csv \
  https://raw.githubusercontent.com/tuetschek/e2e-cleaning/164acdf986146d76f18893b3de9488725deda4c2/cleaned-data/test-fixed.csv
uv run python scripts/build_e2e_subset.py
```

## LoRA train/dev splits (`data/finetune/`)

- **Source**: Cleaned E2E `cleaned-data/train-fixed.no-ol.csv` (train split with test-MR overlap
  removed upstream), same repository and commit as above, raw SHA-256
  `12a4f59ec85ddd2586244aaf166f65d1b8cd468b6227e6620108baf118d5b325`. License: CC BY-SA 4.0.
- **Build**: `scripts/build_e2e_train.py` (seed 20261211): 2000 train + 200 dev unique MRs, one
  reference each, disjoint MRs; drops anything matching the 120 test items by MR, parsed record,
  or normalized text and asserts zero overlap. Checksums and counts in `split_manifest.json`.

```bash
curl -L -o data/raw/train-fixed.no-ol.csv \
  https://raw.githubusercontent.com/tuetschek/e2e-cleaning/164acdf986146d76f18893b3de9488725deda4c2/cleaned-data/train-fixed.no-ol.csv
uv run python scripts/build_e2e_train.py
```

## Unseen-Values E2E Split (`src/llm_bench/data/e2e_unseen_120.jsonl`)

- **Derivation**: Derived from `src/llm_bench/data/e2e_restaurant_120.jsonl` by swapping all
  `name`, `near`, and `food` values one-to-one with values absent from `data/finetune/e2e_train.jsonl`
  and `data/finetune/e2e_dev.jsonl`; the five closed label fields and sentence templates stay unchanged.
- **Limits**: those two files are the only training text checked. The five label fields (`eatType`,
  `priceRange`, `customerRating`, `area`, `familyFriendly`) use the schema's fixed labels, so their
  values do occur in training. The task's schema and prompt list the 7 new foods next to the old 7.
- **License**: Derived from the CC BY-SA 4.0 Cleaned E2E subset and distributed under **CC BY-SA 4.0**.
- **How to rebuild**:

```bash
uv run python scripts/build_e2e_unseen.py
```
