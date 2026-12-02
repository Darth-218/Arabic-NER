# mBERT — Hyperparameter Search (issue 4.3)

**Owner:** Member 2 (Jannah Ashraf) · **Status:** **skipped**. No reportable
search was completed and no model was retrained for this deliverable. The
shipped configuration is final.

| Configuration | lr | Epochs | Effective batch | `max_len` | Validation F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Shipped (final) | 3e-5 | 3 | 16 | 128 | 0.8839 |

## Why the search was skipped

Issue 4.3 asks for `lr`, `epochs`, `batch_size` and `max_len` to be searched on
validation. The full 3-epoch run already produced the canonical model and test
metrics, and this deliverable explicitly excludes any retraining. A search on
Apple MPS costs hours and can only change the deliverable if a non-default
winner is retrained, which was out of scope. The search is therefore recorded as
**skipped**, not as completed.

The only tuning evidence recorded is the full-run validation curve: validation
F1 rose **0.842 → 0.871 → 0.884** across epochs 1–3 (Trainer subword-level logs;
the canonical word-level validation F1 is 0.8839).

A 32-row plumbing smoke test was used to validate the `--reduced` code path; its
outputs were discarded. A 4,000-row reduced run was stopped before its first
trial completed, so it produced no reportable trial results. There is
intentionally **no `mbert_hparam_search.json`** artifact.

## Search code (future work)

The script supports the original staged search and a reduced proxy:

```bash
# inspect either plan without training
python src/approach_2_mbert/hparam_search.py --dry-run
python src/approach_2_mbert/hparam_search.py --reduced --dry-run

# reduced proxy: 4,000 train/validation rows, 1 epoch per trial
python src/approach_2_mbert/hparam_search.py --reduced

# full staged search: lr -> epochs -> batch -> max_len
python src/approach_2_mbert/hparam_search.py
```

The reduced proxy varies learning rate, effective batch and `max_len`; on Apple
MPS the requested batch is mapped to physical batch 4 with gradient accumulation
(`16 → 4 × 4`, `8 → 4 × 2`). It ranks settings only.

If this is revisited, run the search on validation, copy the winning values into
`configs/mbert.yaml`, retrain once, and report the metrics from that retrained
model. That retrain was **not** performed here; the current
`results/metrics/mbert.json` remains the canonical artifact.
