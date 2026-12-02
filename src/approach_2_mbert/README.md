# Approach 2 — Multilingual mBERT

Owner: Member 2 (`@jannahashraf`).

## Files

| File | Issue | Purpose |
| :--- | :--- | :--- |
| `train.py` | 4.1, 4.2 | Fine-tuning CLI; canonical flags from `ROADMAP.md` §2.4 |
| `predict.py` | 4.4 | Canonical JSONL predictions with one tag per word |
| `hparam_search.py` | 4.3 | Validation-selected staged search over LR, epochs, batch size and max length (`--dry-run` to preview) |
| `configs/mbert.yaml` | 4.2 | Hyperparameters and model checkpoint (single source of truth) |

Reports: `reports/phase1/mbert.md` (4.5),
`reports/analysis/mbert_error_analysis.md` (4.4),
`reports/analysis/mbert_hparam_search.md` (4.3).

Uses the shared loader/alignment/metrics/results modules; see `ROADMAP.md` §2.4.

## Training

```bash
python src/approach_2_mbert/train.py --config configs/mbert.yaml

# Smoke test: 200 train / 100 validation sequences, one epoch
python src/approach_2_mbert/train.py --config configs/mbert.yaml \
  --epochs 1 --max_train_samples 200 --max_eval_samples 100
```

Canonical flags (`ROADMAP.md` §2.4): `--config`, `--output_dir`, `--seed`,
`--epochs`, `--batch_size`, `--lr`. Everything else comes from the YAML; an
explicitly passed flag always wins over the file.

Outputs (git-ignored):

- `results/models/mbert/` — best checkpoint + tokenizer
- `results/models/mbert/resolved_config.json` — merged settings of that run

## Prediction and evaluation

```bash
# Canonical predictions: {"id", "tokens", "tags"} with original surface forms
python src/approach_2_mbert/predict.py --model_dir results/models/mbert \
  --split test --out results/predictions/mbert_test.jsonl

# Canonical metrics: results/metrics/mbert.json (+ diagnostics)
python src/evaluate.py --model mbert --split test --config configs/mbert.yaml

# Validation metrics too (for the report / comparison)
python src/approach_2_mbert/predict.py --model_dir results/models/mbert \
  --split validation --out results/predictions/mbert_validation.jsonl
python src/evaluate.py --model mbert --split validation --config configs/mbert.yaml \
  --out results/metrics/mbert_validation.json
```

`predict.py` reads the model's own `resolved_config.json` when present, so it
uses the normalization and `max_len` the weights were trained with even if the
YAML changed afterwards. `--max_samples N` is a smoke-test switch; use a
separate `--out` path for smoke runs so they cannot overwrite real predictions.

## `configs/mbert.yaml`

| Key | Meaning |
| :--- | :--- |
| `model`, `approach`, `owner` | Metadata; validated to be `mbert` / `multilingual_transformer` / `member_2` |
| `model_name` | Hugging Face checkpoint (`bert-base-multilingual-cased`) |
| `cache_dir` | Local Hugging Face cache (`data/raw`) |
| `epochs`, `batch_size`, `eval_batch_size` | Passes over the data and per-device batch sizes |
| `gradient_accumulation_steps` | Effective batch = `batch_size × steps` |
| `lr`, `weight_decay`, `warmup_ratio` | Optimization; warmup is a fraction of total steps |
| `max_len` | Sub-word tokens per sequence; longer sequences are truncated |
| `seed` | Reproducibility |
| `bf16` / `fp16` | Mixed precision (`bf16` on Ampere+); at most one may be true |
| `gradient_checkpointing` | Trades speed for GPU memory |
| `label_all_subwords` | `false` = only a word's first sub-word is supervised |
| `normalization` | Arabic cleaning toggles (diacritics, tatweel, alef, ya) |
| `output_dir` | Checkpoint destination |
| `max_train_samples` / `max_eval_samples` | Smoke-test limits; `null` for real runs |

`validate_config()` rejects unknown keys and impossible values before any
download starts, so typos fail in seconds instead of after an hour.

## Hyperparameter search

**Status: intentionally skipped for the Phase 1 deliverable.** The script is
kept for future work, but no reportable search was completed and the shipped
default config was not retrained. See
`reports/analysis/mbert_hparam_search.md`.

```bash
python src/approach_2_mbert/hparam_search.py --dry-run   # print the plan
python src/approach_2_mbert/hparam_search.py             # run the staged search
```

Trials run through the same code path as `train.py`, select on **validation F1**
(test is untouched until the final evaluation), and save no checkpoints. Stages:

| Stage | Knobs | Values |
| :--- | :--- | :--- |
| 1 | learning rate | 2e-5 / 3e-5 / 5e-5 at epochs 3, batch 16, max_len 128 |
| 2 | epochs | best lr with 4 epochs |
| 3 | batch size | best lr+epochs with batch 8 |
| 4 | max_len | best lr+epochs+batch with max_len 96 |

If revisited, the winning values should be written into `configs/mbert.yaml`
and that config retrained once for the reportable model — the search's
validation score is **not** a reportable result. No search JSON exists for the
current deliverable because the search was skipped.

## Tests

`tests/test_mbert.py` runs fully offline (stub splits, no torch):

```bash
python -m pytest tests/test_mbert.py
```

## Compute notes

`requirements-cpu.txt` or `requirements-gpu.txt` must be installed; plain
`requirements.txt` does not install PyTorch. A full 20k-sequence run is slow on
CPU; a GPU simply makes the same commands faster — no code changes. The
canonical `max_len=128` + `truncation=True` policy is shared with AraBERT and
MARBERT so the comparison is fair.
