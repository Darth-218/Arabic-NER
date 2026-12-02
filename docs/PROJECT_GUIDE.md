# Arabic NER — Project Guide

This repository is the complete Phase 1 deliverable for the AIS-411 Arabic NER
comparative study. It trains and evaluates four approaches on the same Arabic
WikiANN data, writes every result through one shared harness, and generates the
comparison tables, figures, error analysis, and bootstrap confidence intervals.

The short version: **AraBERT 0.9142 > MARBERT 0.8924 > mBERT 0.8809 > CRF
0.8123** test F1. All four approaches are complete and reproducible.

## 1. Research question

Does Arabic-specific pretraining help named entity recognition on an
Arabic Wikipedia benchmark compared with a multilingual transformer of the same
family?

The comparison holds the data, label schema, preprocessing policy, evaluation
code, and output format constant. The only deliberate differences are each
model's architecture/pretraining and its selected hyperparameters.

| Role | Model | Why it is in the study |
| :--- | :--- | :--- |
| Floor | All-O baseline | Shows what a model that never predicts an entity scores. |
| Classical | CRF | Reproducible non-neural baseline with hand-designed features. |
| Multilingual control | mBERT | BERT pretrained on 104 languages, including Arabic, but not Arabic-specific. |
| Arabic-specific | AraBERT | BERT pretrained on Arabic news/MSA text, close to WikiANN's domain. |
| Dialect-aware Arabic | MARBERT | BERT pretrained on Arabic tweets, including dialectal Arabic. |

## 2. Dataset and task

- **Source:** `unimelb-nlp/wikiann`, Arabic (`ar`), loaded only through
  `data/load_data.py::load_arabic_wikiann()`.
- **Splits:** 20,000 train / 10,000 validation / 10,000 test sentences.
- **Task:** assign one BIO tag per word.
- **Labels:** `O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`.
- **Entities:** PER (person), ORG (organization), LOC (location).
- **Test gold spans:** 11,259.
- **Length:** mean 6.4 words; 95th percentile 12; maximum 63 in train.
- **Class balance:** `O` is 41.14% of training tags; PER/ORG/LOC training spans
  are 7,539 / 7,183 / 7,779.
- **Vocabulary:** 26,516 training types; 13.72% of test tokens are OOV.
- **Quality:** no token/tag length mismatches and no BIO errors were found.

The loader remaps labels **by name**, validates the expected split sizes, and
keeps only `tokens` and canonical `ner_tags`. Do not call
`datasets.load_dataset` directly elsewhere.

### Split-leakage caveat

The official WikiANN splits contain **1,454 exact test↔train duplicate groups**
(4,872 sequence pairs), plus validation overlaps. The project keeps the official
split for comparability with the literature, so the scores are **comparative**,
not a clean unseen-test estimate. See `reports/eda/data_quality.md`.

## 3. Repository map

```text
.
├── README.md                  # short overview + quick start
├── ROADMAP.md                 # canonical contract and issue breakdown
├── docs/                      # this documentation
├── data/
│   ├── load_data.py           # canonical WikiANN-ar loader
│   ├── eda.py                 # exploratory analysis
│   └── quality_report.py      # split overlaps, BIO checks, stats
├── configs/                   # one YAML per approach
├── src/
│   ├── common/config.py       # labels, model names, paths, seed defaults
│   ├── common/seed.py         # reproducibility helper
│   ├── data_utils.py          # normalization, tokenization, alignment
│   ├── evaluate.py            # canonical seqeval scoring + diagnostics
│   ├── results.py             # metrics schema + README table
│   ├── compare.py             # regenerate README table
│   ├── error_analysis.py      # cross-model span errors
│   ├── significance.py        # paired sentence bootstrap
│   ├── plots.py               # comparison figures
│   ├── baseline.py            # all-O floor
│   ├── approach_1_crf/        # classical CRF
│   ├── approach_2_mbert/      # multilingual transformer
│   ├── approach_3_arabert/    # Arabic-specific transformer
│   └── approach_4_marbert/    # dialect-aware Arabic transformer
├── results/
│   ├── metrics/               # canonical metrics JSON
│   ├── predictions/           # canonical prediction JSONL
│   ├── models/                # trained weights (mostly git-ignored)
│   └── plots/                 # figures + diagnostics
├── reports/
│   ├── eda/                   # dataset summary and quality evidence
│   ├── analysis/              # errors, significance, hparam/search logs
│   └── phase1/                # consolidated report + per-model reports
└── tests/                     # offline unit tests
```

## 4. End-to-end pipeline

```text
WikiANN-ar
   │
   ▼
load_arabic_wikiann()          # canonical labels, splits, validation
   │
   ├── all-O baseline ────────────────┐
   ├── CRF: features + gazetteer ─────┤
   └── transformers: tokenizer +      │
       first-subword label alignment  │
                                       ▼
                              train / select on validation
                                       │
                                       ▼
                         predict.py → canonical JSONL
                         {id, tokens, tags}
                                       │
                                       ▼
                         evaluate.py → metrics JSON
                         seqeval entity-level micro + per entity
                                       │
              ┌────────────────────────┼────────────────────────┐
              ▼                        ▼                        ▼
        compare.py               error_analysis.py        significance.py
        README table             span-error taxonomy      paired bootstrap
              │                        │                        │
              └────────────────────────┴────────────────────────┘
                                       ▼
                              reports + figures
```

| Stage | Entry point | Output |
| :--- | :--- | :--- |
| Load/cache data | `make data` | HF cache under `data/raw/` |
| Tests | `make test` | pytest result |
| Floor | `make baseline` | `results/predictions/baseline_test.jsonl`, `results/metrics/baseline.json` |
| Train | `make train MODEL=<model>` | checkpoint under `results/models/<model>/` |
| Predict | `make predict MODEL=<model>` | `results/predictions/<model>_test.jsonl` |
| Evaluate | `make evaluate MODEL=<model>` | `results/metrics/<model>.json` + diagnostics |
| Table | `make compare` | regenerated README results table |
| Cross-model errors | `make analysis` | `reports/analysis/error_analysis.{md,json}` |
| Significance | `make significance` | `reports/analysis/significance.{md,json}` |
| Figures | `make plots` | `results/plots/model_*_comparison.png` |

## 5. Canonical contract

The project deliberately centralizes anything that could make the comparison
unfair.

- **Labels:** imported from `src/common/config.py`; never redefined in an
  approach.
- **Model names:** `crf`, `mbert`, `arabert`, `marbert`, plus `baseline`.
- **Seed:** 42 by default.
- **Data:** only `load_arabic_wikiann()`.
- **Normalization:** optional diacritic stripping, tatweel removal, alef
  normalization, and ya normalization; applied to **model input only**.
- **Prediction schema:** one JSON object per line:
  `{"id": 0, "tokens": ["..."], "tags": ["B-PER", "O"]}`.
- **Prediction tokens:** original WikiANN surface forms, not normalized text.
- **Tag count:** exactly one tag per original word.
- **Transformer alignment:** the first subword of each word carries the word's
  label; continuation subwords use `-100` and are ignored by the loss.
- **Truncation:** all transformers use `max_len=128`; missing tail words are
  emitted as `O` at prediction time.
- **Metrics:** entity-level seqeval **micro** precision/recall/F1 overall, plus
  per-entity PER/ORG/LOC scores with support.
- **Canonical metrics path:** `results/metrics/<model>.json` is always **test**;
  validation is `<model>_validation.json`.
- **Metrics writer:** `src/results.py`; malformed JSON is rejected.
- **README table:** generated by `make compare`; never hand-edit it.

## 6. Setup

The recommended Linux setup uses the pinned Nix shell, which supplies runtime
libraries PyTorch needs:

```bash
nix-shell
python -m venv .venv
source .venv/bin/activate
make install-gpu        # or: make install-cpu
make data
make test
```

Without Nix:

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
make install-data             # datasets/pandas/pyarrow
make install-gpu              # or: make install-cpu
make data
```

`requirements.txt` does not install PyTorch by itself; use the CPU or GPU
requirements file.

### Environment precedence

For transformer training, settings merge as:

```text
built-in DEFAULTS  <  configs/<model>.yaml  <  explicit CLI flag
```

The YAML is the source of truth for a normal run. A CLI flag only overrides the
YAML when explicitly supplied.

## 7. Common commands

Train, predict, and evaluate one model:

```bash
make train MODEL=crf
make predict MODEL=crf
make evaluate MODEL=crf
```

The same three commands work for `mbert`, `arabert`, and `marbert`:

```bash
make train MODEL=mbert    && make predict MODEL=mbert    && make evaluate MODEL=mbert
make train MODEL=arabert  && make predict MODEL=arabert  && make evaluate MODEL=arabert
make train MODEL=marbert  && make predict MODEL=marbert  && make evaluate MODEL=marbert
```

Full comparison:

```bash
make compare
make analysis
make significance
make plots
```

Validation predictions/metrics use the underlying scripts because the Makefile
`predict`/`evaluate` targets default to test:

```bash
python src/approach_3_arabert/predict.py \
  --model_dir results/models/arabert \
  --split validation \
  --out results/predictions/arabert_validation.jsonl

python src/evaluate.py --model arabert --split validation \
  --config configs/arabert.yaml \
  --out results/metrics/arabert_validation.json
```

Hyperparameter search:

```bash
make hparam MODEL=arabert
make hparam MODEL=marbert
# CRF tuning happens inside `make train MODEL=crf`
# mBERT search is implemented but intentionally skipped for the deliverable
```

## 8. Artifacts

| Artifact | Path | Notes |
| :--- | :--- | :--- |
| Test metrics | `results/metrics/<model>.json` | Canonical reported scores |
| Validation metrics | `results/metrics/<model>_validation.json` | Validation scores |
| Predictions | `results/predictions/<model>_{test,validation}.jsonl` | Original tokens |
| CRF model | `results/models/crf/model.joblib` | Plus `crf_config.json`, `gazetteer.json` |
| Transformer checkpoint | `results/models/<model>/` | Git-ignored weights + tokenizer |
| Resolved run config | `results/models/<model>/resolved_config.json` | mBERT/AraBERT; records actual settings |
| Comparison figures | `results/plots/model_*_comparison.png` | Overall and per-entity F1 |
| Diagnostics | `results/plots/<model>_*confusion.json`, `*classification_report.txt` | Per split |
| Reports | `reports/` | EDA, Phase 1, analysis |
| Training logs | `logs/` | Local, not committed |

The metrics JSON has this shape:

```json
{
  "model": "mbert",
  "approach": "multilingual_transformer",
  "owner": "member_2",
  "split": "test",
  "precision": 0.8745,
  "recall": 0.8875,
  "f1": 0.8809,
  "per_entity": {
    "PER": {"precision": 0.8940, "recall": 0.9073, "f1": 0.9006, "support": 3850},
    "ORG": {"precision": 0.8367, "recall": 0.8484, "f1": 0.8425, "support": 3629},
    "LOC": {"precision": 0.8909, "recall": 0.9048, "f1": 0.8978, "support": 3780}
  },
  "config": {},
  "timestamp": "..."
}
```

## 9. Evaluation protocol

`src/evaluate.py` is the only canonical scorer:

1. Reads predictions from `results/predictions/<model>_<split>.jsonl`.
2. Checks that ids are unique and contiguous, tags are canonical, and each row
   has as many tags as tokens.
3. Checks that predicted `tokens` exactly match gold surface forms.
4. Computes entity-level seqeval micro P/R/F1 and per-entity scores.
5. Writes the canonical metrics JSON through `src/results.py`.
6. Optionally writes token-level confusion matrices and classification reports
   under `results/plots/`.

Smoke runs are isolated: if `--max_samples` is used without `--out`, metrics go
to `<model>_smoke.json` and should never be treated as reportable.

## 10. Analysis tools

### README table

`make compare` reads every canonical `results/metrics/<model>.json`, validates
it, and rewrites the README table. Missing models render as `__pending__` rather
than as fabricated zeros.

### Cross-model error analysis

`make analysis` aligns exact BIO spans across all models that have a test
prediction file. It reports:

- exact span matches (true positives),
- right-boundary/wrong-type errors,
- boundary errors,
- completely missed gold spans,
- spurious predicted spans,
- per-entity misses,
- spans correct in all models vs missed by all models,
- qualitative examples.

Output: `reports/analysis/error_analysis.{md,json}`.

### Significance

`make significance` runs a paired sentence bootstrap over entity-level micro F1
(2,000 replicates, seed 42). It reports per-model confidence intervals and all
pairwise F1 differences with approximate bootstrap p-values. Output:
`reports/analysis/significance.{md,json}`.

### Figures

`make plots` writes overall and per-entity F1 bar charts from the canonical
metrics. Output: `results/plots/model_f1_comparison.png` and
`results/plots/model_entity_f1_comparison.png`.

## 11. Results

Test split, entity-level seqeval micro scores:

| Approach | Model | Precision | Recall | F1 | 95% F1 CI |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Floor | All-O | 0.0000 | 0.0000 | 0.0000 | — |
| Classical | CRF | 0.8509 | 0.7771 | 0.8123 | [0.8044, 0.8199] |
| Multilingual | mBERT | 0.8745 | 0.8875 | 0.8809 | [0.8742, 0.8874] |
| Arabic-specific | AraBERT | 0.9093 | 0.9192 | **0.9142** | [0.9087, 0.9201] |
| Dialect-aware | MARBERT | 0.8889 | 0.8960 | 0.8924 | [0.8861, 0.8990] |

Per-entity test F1:

| Model | PER | ORG | LOC |
| :--- | ---: | ---: | ---: |
| CRF | 0.8117 | 0.8088 | 0.8164 |
| mBERT | 0.9006 | 0.8425 | 0.8978 |
| AraBERT | 0.9334 | 0.8843 | 0.9238 |
| MARBERT | 0.9100 | 0.8573 | 0.9087 |

Key comparisons:

- mBERT beats the CRF by **+6.86 F1**.
- AraBERT beats mBERT by **+3.33 F1**.
- MARBERT beats mBERT by **+1.15 F1**.
- AraBERT beats MARBERT by **+2.18 F1**.

All pairwise bootstrap CIs exclude zero. ORG is the weakest entity for all three
transformers. Shared errors across all four models are **72.9%** correct and
**4.1%** missed by every model.

## 12. Reproducing from a fresh clone

```bash
git clone https://github.com/Darth-218/Arabic-NER.git
cd Arabic-NER

nix-shell
python -m venv .venv
source .venv/bin/activate
make install-gpu        # or make install-cpu
make data
make test

make baseline
make train MODEL=crf     && make predict MODEL=crf     && make evaluate MODEL=crf
make train MODEL=mbert   && make predict MODEL=mbert   && make evaluate MODEL=mbert
make train MODEL=arabert && make predict MODEL=arabert && make evaluate MODEL=arabert
make train MODEL=marbert && make predict MODEL=marbert && make evaluate MODEL=marbert

make compare
make analysis
make significance
make plots
```

Transformer training is expensive; start with a smoke test on a small subset
before a full run. See `docs/MODELS.md` for per-model details.

## 13. Testing

```bash
make test
# or
python -m pytest -q
```

The suite is offline and uses stubs where possible; it currently contains 157
tests. Data-dependent scripts require `make data` first.

## 14. Limitations

- Official WikiANN splits contain train/test duplicates; treat scores as
  relative comparisons, not clean generalization estimates.
- Exact span matching is strict: a one-token boundary shift is an error.
- Each transformer uses one seed; seed variance is not measured.
- The CRF uses hand-designed features and is a classical floor, not a
  transformer competitor.
- mBERT's hyperparameter search was intentionally skipped; its score is the
  shipped default configuration.
- Bootstrap intervals are descriptive, uncorrected for multiple comparisons,
  and resample sentences rather than entity spans.

## 15. Troubleshooting

**`ImportError: libstdc++.so.6: cannot open shared object file` on Linux**

Run inside `nix-shell`, then activate `.venv`:

```bash
nix-shell
source .venv/bin/activate
python -m pytest -q
```

**Hugging Face downloads go to the wrong place**

Inside `nix-shell`, caches are redirected to `data/raw/hf/` via `HF_HOME`,
`HF_HUB_CACHE`, and `HF_DATASETS_CACHE`.

**Windows Hugging Face Xet/CAS download error**

```powershell
$env:HF_HUB_DISABLE_XET="1"
```

**Smoke test accidentally overwrote a real result?**

Use a separate `--out` for both predictions and metrics. `evaluate.py` already
redirects smoke metrics to `<model>_smoke.json` when `--out` is omitted.

**Transformer training runs out of memory**

Lower `batch_size`, increase `gradient_accumulation_steps`, enable
`gradient_checkpointing`, or lower `max_len`. Keep the effective batch and
`max_len` policy comparable if the result is going into the main table.

**Prediction rows do not match gold tokens**

Transformer predictions must write the original WikiANN tokens, not normalized
strings. `evaluate.py` rejects mismatches by default.

## 16. Further reading

- [Model guide](MODELS.md)
- [Phase 1 report](../reports/phase1/report.md)
- [Per-model Phase 1 sections](../reports/phase1/)
- [Cross-model error analysis](../reports/analysis/error_analysis.md)
- [Significance analysis](../reports/analysis/significance.md)
- [Data quality report](../reports/eda/data_quality.md)
- [Canonical contract](../ROADMAP.md)
