# How Every Model Works and How to Use It

This guide explains each approach in the study: the all-O floor, the classical
CRF, and the three transformers (mBERT, AraBERT, MARBERT). It covers the idea,
the actual preprocessing/training path in this repository, the configuration,
the commands, the artifacts, and the measured result.

For the shared dataset and evaluation contract, read
[Project guide](PROJECT_GUIDE.md) first.

## 1. Shared transformer recipe

mBERT, AraBERT, and MARBERT use the same wrapper code path. Their differences are
the pretrained checkpoint and selected hyperparameters.

### Architecture

- Hugging Face `AutoModelForTokenClassification` with a linear token
  classification head.
- Seven output labels: `O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`,
  `I-LOC`.
- Label mappings are supplied explicitly from `src/common/config.py`, so the
  head order never depends on checkpoint defaults.

### Input pipeline

1. Load WikiANN Arabic through `load_arabic_wikiann()`.
2. Normalize each token for model input only:
   - strip Arabic diacritics,
   - remove tatweel,
   - normalize alef variants `أ/إ/آ → ا`,
   - normalize ya `ى → ي`.
3. Tokenize with the checkpoint's **fast** tokenizer
   (`is_split_into_words=True`, `truncation=True`, `max_len=128`).
4. Align word labels to subwords:
   - first subword of each word gets the word's label,
   - continuation subwords and padding get `-100`,
   - `label_all_subwords: false` for every transformer.
5. Pad batches with `DataCollatorForTokenClassification`.

At prediction time the inverse mapping is applied: the first subword's predicted
label becomes the word label; any word lost to truncation becomes `O`. Output
tokens are the **original** WikiANN surface forms.

### Training loop

- Hugging Face `Trainer`, `adamw_torch`, seed 42.
- Validation is evaluated every epoch.
- The best checkpoint by validation entity-level F1 is loaded at the end.
- Logging goes to stdout; the local runs captured it under `logs/` (untracked).
- `train.py` saves the model, tokenizer, and (for mBERT/AraBERT) a
  `resolved_config.json` with the actual run settings.

Important nuance: the Trainer's internal `compute_metrics` is used only to pick
the best checkpoint. It scores surviving subword positions. The **reported**
metrics are word-level and are produced by `predict.py` + `evaluate.py`.

### Prediction

All transformer `predict.py` scripts:

- load a trained checkpoint,
- run inference on `train`, `validation`, or `test`,
- write canonical JSONL with original tokens and one tag per word,
- support `--device cpu|cuda|auto`,
- support `--max_samples` for smoke tests.

mBERT and AraBERT read `resolved_config.json` when present; MARBERT's predictor
uses the YAML config. In all cases the model input is normalized, and the output
keeps original surface forms.

### Evaluation

```bash
make evaluate MODEL=<model>
```

This runs `src/evaluate.py`, which validates the prediction file, compares token
surface forms against gold, computes entity-level seqeval micro and per-entity
scores, writes `results/metrics/<model>.json`, and exports diagnostics.

### Command pattern

```bash
make train MODEL=mbert
make predict MODEL=mbert
make evaluate MODEL=mbert

# validation run
python src/approach_2_mbert/predict.py \
  --model_dir results/models/mbert \
  --split validation \
  --out results/predictions/mbert_validation.jsonl
python src/evaluate.py --model mbert --split validation \
  --config configs/mbert.yaml \
  --out results/metrics/mbert_validation.json
```

### Smoke-test pattern

```bash
python src/approach_2_mbert/train.py --config configs/mbert.yaml \
  --epochs 1 --max_train_samples 200 --max_eval_samples 100 \
  --output_dir results/models/mbert_smoke
python src/approach_2_mbert/predict.py \
  --model_dir results/models/mbert_smoke \
  --split test --max_samples 100 \
  --out results/predictions/mbert_smoke_test.jsonl
python src/evaluate.py --model mbert --split test \
  --max_samples 100 \
  --predictions results/predictions/mbert_smoke_test.jsonl \
  --out results/metrics/mbert_smoke.json
```

Use matching sample limits and separate output paths. Smoke scores are not
reportable.

## 2. All-O baseline

### Idea

Predict `O` for every token. It cannot find an entity, so recall and F1 are
zero, but it proves the data/evaluation pipeline works end to end.

### Implementation

- File: `src/baseline.py`.
- No training and no config.
- Builds `{id, tokens, tags}` records with `["O"] * len(tokens)`.
- Scores them through the same `evaluate_model()` path as every other model.

### Use it

```bash
make baseline
```

### Outputs

- `results/predictions/baseline_test.jsonl`
- `results/metrics/baseline.json`

### Result

| Split | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: |
| test | 0.0000 | 0.0000 | 0.0000 |

## 3. CRF — classical sequence labeling

### Idea

A linear-chain conditional random field predicts the whole BIO sequence jointly,
so neighbouring tags constrain one another. It has no pretrained language
knowledge; the signal comes from hand-designed word features and a gazetteer.

### What it sees

`src/approach_1_crf/features.py` builds one feature dictionary per token:

- the token and lowercase token,
- prefixes of length 1, 2, 3 where available,
- suffixes of length 1, 2, 3 where available,
- word shape (letter/digit/punctuation pattern), length bucket,
- Arabic-script, digit, and punctuation flags,
- position flags (first/last),
- previous and next token,
- previous and next word shape,
- gazetteer type for the normalized token.

The gazetteer is built **from training spans only** and saved with the model. It
contains 7,482 entries in the current run.

### Preprocessing

- Tokens are normalized for features using the same Arabic normalization policy
  as the transformers.
- Predictions still echo the original WikiANN tokens.
- No subword tokenization; the CRF works directly at word level.

### Training and tuning

- Library: `sklearn-crfsuite`, algorithm L-BFGS, all possible transitions.
- The YAML starts from `c1=0.1`, `c2=0.1`.
- Validation grid: `c1 ∈ {0.1, 0.5}`, `c2 ∈ {0.05, 0.1}` (four fits).
- Selected configuration: `c1=0.1`, `c2=0.05`, validation F1 0.8146.
- `--epochs` maps to `max_iterations`; `--batch_size` and `--lr` are accepted for
  CLI parity but unused.

### Use it

```bash
make train MODEL=crf
make predict MODEL=crf
make evaluate MODEL=crf
```

Direct equivalents:

```bash
python src/approach_1_crf/train.py --config configs/crf.yaml
python src/approach_1_crf/predict.py \
  --model_dir results/models/crf \
  --split test \
  --out results/predictions/crf_test.jsonl
python src/evaluate.py --model crf --split test --config configs/crf.yaml
```

### Artifacts

- `results/models/crf/model.joblib`
- `results/models/crf/crf_config.json` — selected hyperparameters, tuning
  results, normalization, gazetteer size
- `results/models/crf/gazetteer.json`
- `results/models/crf/training_summary.json`
- `results/predictions/crf_{test,validation}.jsonl`
- `results/metrics/crf{,_validation}.json`

### Result

| Split | Precision | Recall | F1 | PER F1 | ORG F1 | LOC F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| validation | 0.8544 | 0.7784 | 0.8146 | 0.8250 | 0.8031 | 0.8152 |
| **test** | **0.8509** | **0.7771** | **0.8123** | **0.8117** | **0.8088** | **0.8164** |

### Strengths and weaknesses

- **Strengths:** CPU-only, fast, deterministic, interpretable features, strong
  precision relative to recall, useful classical floor.
- **Weaknesses:** no contextual embeddings, heavy feature engineering, misses
  more spans than any transformer, and its weakest entity is LOC.

### Files

- `src/approach_1_crf/features.py`
- `src/approach_1_crf/train.py`
- `src/approach_1_crf/predict.py`
- `configs/crf.yaml`
- `reports/phase1/crf.md`

## 4. mBERT — multilingual transformer

### Idea

`bert-base-multilingual-cased` is a BERT-base model (~178M parameters)
pretrained on text from 104 languages, including Arabic. It is the study's
**multilingual control**: strong general language knowledge, but no
Arabic-specific pretraining.

### Configuration

| Setting | Value |
| :--- | :--- |
| Checkpoint | `bert-base-multilingual-cased` |
| Epochs | 3 |
| Batch size | 8 physical |
| Gradient accumulation | 2 |
| Effective batch | 16 |
| Learning rate | 3e-5 |
| Weight decay | 0.01 |
| Warmup ratio | 0.1 |
| Max length | 128 |
| Precision | FP32 (no bf16/fp16) |
| Gradient checkpointing | Off |
| Seed | 42 |

On Apple MPS, training code caps the physical batch at 4 and raises
accumulation to 4 to keep the effective batch at 16, caps eval batch at 8, and
disables gradient checkpointing because of memory behavior. These are runtime
safety adjustments, not a different objective.

### Training and search

The canonical run is the shipped default configuration. The hyperparameter
search is implemented (`--reduced` and staged modes) but was intentionally
**skipped** for the deliverable because any non-default winner would require a
full retrain. There is no search JSON artifact; the validation curve is the only
tuning evidence.

### Use it

```bash
make train MODEL=mbert
make predict MODEL=mbert
make evaluate MODEL=mbert
```

Direct:

```bash
python src/approach_2_mbert/train.py --config configs/mbert.yaml
python src/approach_2_mbert/predict.py \
  --model_dir results/models/mbert \
  --split test \
  --out results/predictions/mbert_test.jsonl
python src/evaluate.py --model mbert --split test --config configs/mbert.yaml
```

### Artifacts

- `results/models/mbert/` — model, tokenizer, `resolved_config.json`
- `results/predictions/mbert_{test,validation}.jsonl`
- `results/metrics/mbert{,_validation}.json`
- `results/plots/mbert_*`
- `reports/phase1/mbert.md`
- `reports/analysis/mbert_error_analysis.md`
- `reports/analysis/mbert_hparam_search.md` — records that the search was skipped

### Result

| Split | Precision | Recall | F1 | PER F1 | ORG F1 | LOC F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| validation | 0.8779 | 0.8900 | 0.8839 | 0.9080 | 0.8458 | 0.8958 |
| **test** | **0.8745** | **0.8875** | **0.8809** | **0.9006** | **0.8425** | **0.8978** |

95% F1 CI: **[0.8742, 0.8874]**. mBERT beats CRF by 6.86 F1, trails MARBERT by
1.15, and trails AraBERT by 3.33.

### Strengths and weaknesses

- **Strengths:** broad multilingual coverage, good PER/LOC performance, strong
  improvement over the classical floor, useful control for the specialization
  question.
- **Weaknesses:** weakest ORG score among the transformers; trailing
  Arabic-specific models; large model and slow on CPU/MPS.

### Files

- `src/approach_2_mbert/train.py`
- `src/approach_2_mbert/predict.py`
- `src/approach_2_mbert/hparam_search.py`
- `configs/mbert.yaml`
- `reports/phase1/mbert.md`

## 5. AraBERT — Arabic-specific transformer

### Idea

`aubmindlab/bert-base-arabertv02` is a BERT-base model (~136M parameters)
pretrained by AUB on Arabic text, mainly MSA news and Wikipedia. That domain
overlaps strongly with WikiANN, so it is the expected strongest model on this
benchmark.

### Configuration

| Setting | Value |
| :--- | :--- |
| Checkpoint | `aubmindlab/bert-base-arabertv02` |
| Epochs | 4 |
| Batch size | 8 physical |
| Gradient accumulation | 2 |
| Effective batch | 16 |
| Learning rate | 5e-5 |
| Weight decay | 0.01 |
| Warmup ratio | 0.1 |
| Max length | 128 |
| Precision | BF16 |
| Gradient checkpointing | On |
| Seed | 42 |

The configuration is the winner of the five-trial validation search: lr 5e-5,
4 epochs, `max_len` 128 (validation F1 0.9197 during search; canonical retrain
validation F1 0.9200).

### Use it

```bash
make train MODEL=arabert
make predict MODEL=arabert
make evaluate MODEL=arabert
```

Direct:

```bash
python src/approach_3_arabert/train.py --config configs/arabert.yaml
python src/approach_3_arabert/predict.py \
  --model_dir results/models/arabert \
  --split test \
  --out results/predictions/arabert_test.jsonl
python src/evaluate.py --model arabert --split test --config configs/arabert.yaml
```

### Artifacts

- `results/models/arabert/` — model, tokenizer, `resolved_config.json`
- `results/predictions/arabert_{test,validation}.jsonl`
- `results/metrics/arabert{,_validation}.json`
- `results/plots/arabert_*`
- `reports/phase1/arabert.md`
- `reports/analysis/arabert_hparam_search.{json,md}`
- `reports/analysis/arabert_error_analysis.md`

### Result

| Split | Precision | Recall | F1 | PER F1 | ORG F1 | LOC F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| validation | 0.9171 | 0.9230 | 0.9200 | 0.9395 | 0.8903 | 0.9289 |
| **test** | **0.9093** | **0.9192** | **0.9142** | **0.9334** | **0.8843** | **0.9238** |

95% F1 CI: **[0.9087, 0.9201]**. AraBERT is the best model overall, **+3.33 F1**
over mBERT and **+2.18 F1** over MARBERT.

### Strengths and weaknesses

- **Strengths:** best overall and best per-entity scores; MSA/news pretraining
  matches WikiANN; strongest recall; gains most on ORG relative to mBERT.
- **Weaknesses:** still weakest on ORG relative to its PER/LOC scores; BF16 and
  gradient checkpointing require compatible hardware; heavier than mBERT.

### Files

- `src/approach_3_arabert/train.py`
- `src/approach_3_arabert/predict.py`
- `src/approach_3_arabert/hparam_search.py`
- `configs/arabert.yaml`
- `reports/phase1/arabert.md`

## 6. MARBERT — dialect-aware Arabic transformer

### Idea

`UBC-NLP/MARBERT` is a BERT-base model (~163M parameters) pretrained on roughly
one billion Arabic tweets, covering MSA and dialectal Arabic. It tests whether
dialect-heavy pretraining transfers to a Wikipedia/MSA benchmark.

### Configuration

| Setting | Value |
| :--- | :--- |
| Checkpoint | `UBC-NLP/MARBERT` |
| Epochs | 3 |
| Batch size | 16 |
| Eval batch size | 32 |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Warmup ratio | 0.06 |
| Max length | 128 |
| Precision | FP16 off by default |
| Seed | 42 |

No gradient accumulation is used in the shipped config. The best validation
checkpoint (`checkpoint-3750`) was promoted to the canonical model path.

### Use it

```bash
make train MODEL=marbert
make predict MODEL=marbert
make evaluate MODEL=marbert
```

Direct:

```bash
python src/approach_4_marbert/train.py --config configs/marbert.yaml
python src/approach_4_marbert/predict.py \
  --model_dir results/models/marbert \
  --split test \
  --out results/predictions/marbert_test.jsonl
python src/evaluate.py --model marbert --split test --config configs/marbert.yaml
```

### Artifacts

- `results/models/marbert/` — model and tokenizer
- `results/predictions/marbert_{test,validation}.jsonl`
- `results/metrics/marbert{,_validation}.json`
- `results/plots/marbert_*`
- `reports/phase1/marbert.md`
- `reports/analysis/marbert_error_analysis.md`
- `reports/analysis/marbert_hparam_search.md`
- `reports/analysis/marbert_truncation.json`

### Result

| Split | Precision | Recall | F1 | PER F1 | ORG F1 | LOC F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| validation | 0.8939 | 0.8999 | 0.8969 | 0.9195 | 0.8579 | 0.9114 |
| **test** | **0.8889** | **0.8960** | **0.8924** | **0.9100** | **0.8573** | **0.9087** |

95% F1 CI: **[0.8861, 0.8990]**. MARBERT is second overall, **+1.15 F1** over
mBERT and **−2.18 F1** below AraBERT.

### Strengths and weaknesses

- **Strengths:** strong Arabic coverage including dialects, better than the
  multilingual control, second-best overall, ORG score above mBERT.
- **Weaknesses:** tweet pretraining is domain-shifted from Wikipedia/MSA, so it
  does not beat AraBERT; still weakest on ORG.

### Files

- `src/approach_4_marbert/train.py`
- `src/approach_4_marbert/predict.py`
- `src/approach_4_marbert/hparam_search.py`
- `configs/marbert.yaml`
- `reports/phase1/marbert.md`

## 7. Side-by-side summary

### Test F1

| Model | F1 | 95% CI | Rank |
| :--- | ---: | :--- | ---: |
| AraBERT | 0.9142 | [0.9087, 0.9201] | 1 |
| MARBERT | 0.8924 | [0.8861, 0.8990] | 2 |
| mBERT | 0.8809 | [0.8742, 0.8874] | 3 |
| CRF | 0.8123 | [0.8044, 0.8199] | 4 |
| All-O | 0.0000 | — | 5 |

### Per-entity test F1

| Model | PER | ORG | LOC | Weakest |
| :--- | ---: | ---: | ---: | :--- |
| AraBERT | 0.9334 | 0.8843 | 0.9238 | ORG |
| MARBERT | 0.9100 | 0.8573 | 0.9087 | ORG |
| mBERT | 0.9006 | 0.8425 | 0.8978 | ORG |
| CRF | 0.8117 | 0.8088 | 0.8164 | ORG |

### What the comparison means

- Every transformer clearly beats the classical CRF, so pretrained contextual
  representations matter more than hand-designed features here.
- Arabic-specific pretraining beats the multilingual control: AraBERT is +3.33
  F1 and MARBERT is +1.15 F1 over mBERT.
- Domain match matters: AraBERT's news/Wikipedia pretraining beats MARBERT's
  tweet pretraining on this Wikipedia benchmark.
- ORG is consistently the hardest entity type for the transformers, with
  LOC↔ORG confusion a major error source.

## 8. Which model should I run?

| Goal | Use |
| :--- | :--- |
| Check the pipeline works | `make baseline` |
| Fast CPU baseline | `make train MODEL=crf` |
| Multilingual control experiment | `make train MODEL=mbert` |
| Best accuracy on WikiANN/MSA | `make train MODEL=arabert` |
| Dialect-aware Arabic comparison | `make train MODEL=marbert` |
| Regenerate the paper table | `make compare` |
| Regenerate error/significance analysis | `make analysis && make significance` |

## 9. Common pitfalls

- `make hparam MODEL=crf` is not the CRF tuning path; CRF tunes `c1/c2` inside
  `train.py`.
- `make hparam MODEL=mbert` exists but the documented deliverable intentionally
  skipped the search.
- `make predict` and `make evaluate` default to the **test** split. For
  validation, call the scripts with `--split validation` and an explicit
  `--out`/metrics path.
- Transformer smoke tests must use separate output paths; otherwise they can
  look like real results.
- The reported metrics are word-level `predict.py` + `evaluate.py` results, not
  the Trainer's internal subword-level selection metric.
- Keep `max_len=128` and `label_all_subwords: false` when comparing against the
  reported table.

## 10. Where to read the evidence

- `reports/phase1/report.md` — consolidated report.
- `reports/phase1/{crf,mbert,arabert,marbert}.md` — per-model detail.
- `reports/analysis/error_analysis.md` — cross-model error taxonomy.
- `reports/analysis/significance.md` — paired bootstrap.
- `reports/eda/summary.md`, `reports/eda/data_quality.md` — dataset evidence.
- `results/metrics/*.json` — canonical scores.
- `results/predictions/*.jsonl` — canonical predictions.
