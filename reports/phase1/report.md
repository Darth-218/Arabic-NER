# Arabic Named Entity Recognition — Phase 1 Report

**Course:** AIS-411 Natural Language Processing · **Task:** comparative Arabic NER on WikiANN.
**Team:** M1 `@Darth-218` (data/eval/CRF), M2 `@jannahashraf` (mBERT),
M3 `@OmarHesham2356` (AraBERT), M4 `@ahmedmaboud` (MARBERT).

> **Status:** Phase 1 is complete. All four approaches have canonical test and
> validation metrics, predictions, and analysis artifacts. Every number comes
> from `results/metrics/*.json` or the generated analysis JSON files; nothing in
> this report is hand-scored. mBERT's hyperparameter search was intentionally
> skipped and is documented as such, but its canonical 3-epoch run is complete.

## Executive summary

We compare four approaches on the same Arabic WikiANN splits: a classical
linear-chain CRF, a multilingual transformer (mBERT), an Arabic-specific
transformer (AraBERT), and a dialect-aware Arabic transformer (MARBERT).
The shared test set contains 10,000 sentences and 11,259 gold entity spans.
All models use the same labels, loader, normalization policy, and entity-level
seqeval evaluation.

| Approach | Model | Test P | Test R | Test F1 |
| :--- | :--- | ---: | ---: | ---: |
| Floor | All-O baseline | 0.0000 | 0.0000 | 0.0000 |
| Classical | CRF | 0.8509 | 0.7771 | 0.8123 |
| Multilingual | mBERT | 0.8745 | 0.8875 | 0.8809 |
| Arabic-specific | AraBERT | 0.9093 | 0.9192 | **0.9142** |
| Dialect-aware Arabic | MARBERT | 0.8889 | 0.8960 | 0.8924 |

AraBERT leads, followed by MARBERT, mBERT, and the CRF. The all-O floor scores
0.0000 because it never predicts an entity. The ordering answers the study's
main question: Arabic-specific pretraining adds **+3.3 F1** for AraBERT and
**+1.2 F1** for MARBERT over multilingual mBERT with the same evaluation
protocol, while every transformer clearly beats the classical CRF.

## 1. Dataset and exploratory analysis

- **Source:** `unimelb-nlp/wikiann`, Arabic (`ar`), loaded only through
  `data/load_data.py::load_arabic_wikiann()`.
- **Splits:** 20,000 train / 10,000 validation / 10,000 test sentences.
- **Labels:** `O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`.
- **Length:** mean 6.4 words; 95th percentile 12; maximum 63 (train).
- **Class balance:** `O` is 41.14% of train tags; PER=7,539, ORG=7,183,
  LOC=7,779 training spans.
- **Vocabulary:** 26,516 train types; 13.72% of test tokens are OOV.
- **Quality:** no token/tag length mismatches and no BIO errors were found.

The official splits contain **1,454 exact test↔train duplicate groups**
(4,872 sequence pairs), plus validation↔train and validation↔test overlaps
(see `reports/eda/data_quality.md`). We keep the official split for
comparability with the literature, but treat the scores as *relative*
comparisons rather than a clean unseen-test estimate. A de-duplicated
robustness check is planned for Phase 2.

## 2. Shared evaluation protocol

- Predictions are `{id,tokens,tags}` JSONL with **original WikiANN tokens**;
  normalization is applied to model input only.
- Transformer labels are aligned to the first subword of each word; continuation
  subwords receive `-100` and are ignored by the loss.
- Metrics are entity-level seqeval **micro** P/R/F1, plus per-entity PER/ORG/LOC
  scores, written to `results/metrics/<model>.json` (test) and
  `<model>_validation.json` (validation).
- All models use seed 42; tuning, where performed, uses validation only. The
  test split is evaluated once with the final configuration.
- Shared harness: `src/common/config.py`, `data/load_data.py`,
  `src/data_utils.py`, `src/evaluate.py`, `src/results.py`.

## 3. Approaches

### 3.1 Classical CRF (M1)

Linear-chain CRF (`sklearn-crfsuite`, L-BFGS, all transitions) over word-level
features: surface form, prefixes/suffixes, shape, length, Arabic/digit flags,
neighbouring words, and a train-only gazetteer (7,482 entries). The four-fit
validation grid selected **c1=0.1, c2=0.05** (validation F1 0.8146).

| Split | P | R | F1 | PER F1 | ORG F1 | LOC F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| validation | 0.8544 | 0.7784 | 0.8146 | 0.8250 | 0.8031 | 0.8152 |
| **test** | **0.8509** | **0.7771** | **0.8123** | **0.8117** | **0.8088** | **0.8164** |

The CRF is conservative (precision > recall); ORG is its weakest entity type.
Full section: `reports/phase1/crf.md`.

### 3.2 Multilingual mBERT (M2)

`bert-base-multilingual-cased` (~178M parameters), pretrained on 104 languages
including Arabic, with a token-classification head. Fine-tuned for 3 epochs with
lr 3e-5, effective batch 16, and `max_len` 128; normalization and the shared
subword alignment match the other transformers. The hyperparameter search was
intentionally skipped, so this is the final shipped config rather than a
validation-selected retrain. Validation F1 0.8839; test F1 0.8809. mBERT is
strong on PER (0.9006) and weakest on ORG (0.8425).

| Split | P | R | F1 | PER F1 | ORG F1 | LOC F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| validation | 0.8779 | 0.8900 | 0.8839 | 0.9080 | 0.8458 | 0.8958 |
| **test** | **0.8745** | **0.8875** | **0.8809** | **0.9006** | **0.8425** | **0.8978** |

Full section: `reports/phase1/mbert.md`.

### 3.3 AraBERT (M3)

`aubmindlab/bert-base-arabertv02` (~136M parameters), Arabic news/MSA
pretraining. Five validation-selected trials chose **lr 5e-5, 4 epochs,
`max_len` 128**; the winning config was retrained once. Validation F1 0.9200;
test F1 0.9142. AraBERT is strongest on PER (0.9334) and LOC (0.9238), with ORG
weakest (0.8843).

| Split | P | R | F1 | PER F1 | ORG F1 | LOC F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| validation | 0.9171 | 0.9230 | 0.9200 | 0.9395 | 0.8903 | 0.9289 |
| **test** | **0.9093** | **0.9192** | **0.9142** | **0.9334** | **0.8843** | **0.9238** |

Full section: `reports/phase1/arabert.md`.

### 3.4 MARBERT (M4)

`UBC-NLP/MARBERT` (~163M parameters), Arabic dialect-aware tweet pretraining.
Trained for 3 epochs with lr 2e-5, batch 16, seed 42; the best validation
checkpoint (`checkpoint-3750`) was promoted to the canonical model path.
Validation F1 0.8969; test F1 0.8924.

| Split | P | R | F1 | PER F1 | ORG F1 | LOC F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| validation | 0.8939 | 0.8999 | 0.8969 | 0.9195 | 0.8579 | 0.9114 |
| **test** | **0.8889** | **0.8960** | **0.8924** | **0.9100** | **0.8573** | **0.9087** |

Full section: `reports/phase1/marbert.md`.

## 4. Comparison and analysis

Test F1 ranking: **AraBERT 0.9142 > MARBERT 0.8924 > mBERT 0.8809 > CRF
0.8123**. All transformers beat the classical floor by 6.9–10.2 F1. Relative to
the multilingual control, AraBERT gains **+3.3 F1** and MARBERT **+1.2 F1**,
consistent with Arabic-specific pretraining helping on this benchmark. AraBERT
is 2.2 F1 above MARBERT.

![Overall test F1](../../results/plots/model_f1_comparison.png)

![Per-entity test F1](../../results/plots/model_entity_f1_comparison.png)

### Cross-model errors

`reports/analysis/error_analysis.md` aligns exact BIO spans across all four
models:

- **8,213 / 11,259 (72.9%)** gold spans are correct in all four models.
- **461 (4.1%)** are missed by all four — the strongest candidates for
  annotation or dataset ambiguity.
- Boundary errors are the largest error category for every model (CRF 1,190;
  mBERT 635; AraBERT 418; MARBERT 553), followed by wrong entity type.
- ORG is the weakest entity type by F1 for all three transformers. mBERT and
  MARBERT miss ORG most often, while AraBERT misses slightly more LOC spans than
  ORG spans. The CRF also misses LOC most often.

### Statistical comparison

`reports/analysis/significance.md` uses a paired sentence bootstrap
(2,000 replicates, seed 42, entity-level micro F1):

| Model | F1 | 95% CI |
| :--- | ---: | :--- |
| CRF | 0.8123 | [0.8044, 0.8199] |
| mBERT | 0.8809 | [0.8742, 0.8874] |
| AraBERT | 0.9142 | [0.9087, 0.9201] |
| MARBERT | 0.8924 | [0.8861, 0.8990] |

All six pairwise CIs exclude zero. Key gaps are mBERT−CRF **+0.0686**
[+0.0609, +0.0761], AraBERT−mBERT **+0.0333** [+0.0276, +0.0392],
MARBERT−mBERT **+0.0115** [+0.0054, +0.0175], and AraBERT−MARBERT **+0.0218**
[+0.0167, +0.0270]. The approximate pairwise p-value is 0.0005 throughout (the
bootstrap floor). These intervals are descriptive and do not correct for
multiple comparisons or split leakage.

## 5. Limitations

- Official WikiANN splits contain documented train/test duplicates; scores are
  comparative, not a clean unseen-test estimate.
- Exact span matching is strict: one-token boundary shifts count as errors.
- Each transformer was trained with a single seed; seed variance is not measured.
- The CRF uses hand-designed features and is not competitive with pretrained
  transformers, but it provides a reproducible classical floor.
- mBERT's hyperparameter search was intentionally skipped; its reported score is
  the shipped default configuration, not a validation-selected retrain.
- The significance analysis resamples sentences, not entity spans, and assumes
  exchangeable sentences.

## 6. Reproducibility

```bash
nix-shell
source .venv/bin/activate
python -m pytest -q

make baseline
make train MODEL=crf       # replace with mbert / arabert / marbert
make predict MODEL=crf
make evaluate MODEL=crf
make compare

make analysis
make significance
make plots
```

Detailed per-model commands are in `reports/phase1/<model>.md`; dataset and
quality evidence is in `reports/eda/`.

## Appendix — detailed sections

- `reports/phase1/crf.md`
- `reports/phase1/mbert.md`
- `reports/phase1/arabert.md`
- `reports/phase1/marbert.md`
- `reports/eda/summary.md`, `reports/eda/data_quality.md`
- `reports/analysis/error_analysis.md`, `reports/analysis/significance.md`
