# mBERT — Hyperparameter Search (issue 4.3)

**Owner:** Member 2 (Jannah Ashraf) · **Status:** script ready; run on the VM to
populate the table. Selection is done on **validation F1** — the test split is
untouched until issue 4.4.

## Why a staged search

Fine-tuning a ~178M-parameter multilingual model is expensive, so instead of an
exhaustive grid we sweep one knob at a time, always keeping the current winner.
Issue 4.3 asks for `lr`, `epochs`, `batch_size` and `max_len` to be searched;
all four are covered by the four stages below. Everything else (warmup, weight
decay, seed, normalization, checkpoint) stays fixed so each stage isolates the
knob under test.

| Stage | Knobs | Values |
| :--- | :--- | :--- |
| 1 | learning rate | 2e-5 / 3e-5 / 5e-5 at epochs 3, batch 16, max_len 128 |
| 2 | epochs | best lr with 4 epochs |
| 3 | batch size | best lr+epochs with batch 8 (more optimizer steps) |
| 4 | max_len | best lr+epochs+batch with max_len 96 |

## How to run it

```bash
python src/approach_2_mbert/hparam_search.py --dry-run   # inspect the plan
python src/approach_2_mbert/hparam_search.py             # actual search

# quick plumbing check only (not reportable):
python src/approach_2_mbert/hparam_search.py --max_samples 200
```

Each trial goes through the same loader, dataloaders, label alignment and
Trainer settings as `train.py`, but saves no checkpoints. The script writes:

- `reports/analysis/mbert_hparam_search.json` — machine-readable summary
- `reports/analysis/mbert_hparam_search.md` — this file's results table, rendered
  automatically

## Results table (fill from the generated summary)

| Stage | Run | LR | Epochs | Batch | Max len | Precision | Recall | F1 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `lr2e5_e3_bs16_len128` | 2e-5 | 3 | 16 | 128 | _pending_ | _pending_ | _pending_ |
| 1 | `lr3e5_e3_bs16_len128` | 3e-5 | 3 | 16 | 128 | _pending_ | _pending_ | _pending_ |
| 1 | `lr5e5_e3_bs16_len128` | 5e-5 | 3 | 16 | 128 | _pending_ | _pending_ | _pending_ |
| 2 | best lr + 1 epoch | _pending_ | 4 | 16 | 128 | _pending_ | _pending_ | _pending_ |
| 3 | best + batch 8 | _pending_ | 4 | 8 | 128 | _pending_ | _pending_ | _pending_ |
| 4 | best + max_len 96 | _pending_ | 4 | 8 | 96 | _pending_ | _pending_ | _pending_ |

**Best so far:** _pending full run_.

## Reproducibility rule

Whichever run wins, copy its values into `configs/mbert.yaml` (the YAML is the
source of truth), retrain once from scratch with that config, and report the
`results/metrics/mbert.json` produced by that final run — not the best number
from the search log.
