# Phase 1 Report — mBERT (Member 2, issue 4.5)

**Owner:** Jannah Ashraf · **Approach:** multilingual transformer.
**Artifacts:** `results/metrics/mbert.json` (test), `results/metrics/mbert_validation.json`,
`results/predictions/mbert_{test,validation}.jsonl`, `results/plots/mbert_*`,
`reports/analysis/mbert_hparam_search.md`, `reports/analysis/mbert_error_analysis.md`,
`results/models/mbert/` (git-ignored checkpoints).

> Status: **full run complete; reduced hyperparameter search pending**. The
> 3-epoch canonical run finished (**test F1 0.8809**, validation F1 0.8839) and
> all metrics/predictions/plots are committed. The 4.3 search is planned as a
> 1-epoch proxy on 4k samples (macOS/MPS) and its table below is still pending;
> no metric cell is hand-edited or estimated — every number is read from
> `results/metrics/mbert{,_validation}.json`.

## 1. Method in plain terms

Named-entity recognition is a labelling task: for each word in an Arabic
sentence we choose a **BIO tag** — `B-PER`/`I-PER` for a person, `B-ORG`/`I-ORG`
for an organization, `B-LOC`/`I-LOC` for a place, and `O` for everything else.
`B` starts an entity, `I` continues one, `O` means "not an entity".

mBERT (`bert-base-multilingual-cased`) is a **pretrained** BERT-base model
(~178M parameters) trained by Google on text from 104 languages, including
Arabic. We attach a token-classification head (one output per BIO label) and
fine-tune the whole network on the 20,000 training sentences, so the model
learns *which words are names* while keeping its broad multilingual knowledge.

## 2. Why this approach, and how it differs from the team

| Member | Model | What makes it different |
| :--- | :--- | :--- |
| M1 | CRF | Classical ML: hand-designed features, no pretrained language knowledge. |
| **M2 (this work)** | **mBERT** | **One model for 100+ languages; broad but not Arabic-specialized.** |
| M3 | AraBERT | Arabic-specific pretrained model, mainly news/MSA text. |
| M4 | MARBERT | Arabic-specific and dialect-aware (tweets). |

The comparison answers a concrete question: does Arabic specialization help on
a Wikipedia-style benchmark? mBERT is the multilingual control: if the
Arabic-specific models beat it, that gain can be attributed to Arabic
pretraining rather than to the transformer architecture, which all three share.

## 3. Data and preprocessing

- Data comes only from `data/load_data.py::load_arabic_wikiann()`
  (20k train / 10k validation / 10k test), never from a private copy.
- Labels come only from `src/common/config.py`; `train.py`, `hparam_search.py`
  and `predict.py` import the canonical schema.
- Arabic normalization (diacritics, tatweel, alef and ya variants) is enabled in
  `configs/mbert.yaml` and applied to **model input only**. Prediction JSONL
  echoes the original WikiANN surface forms (ROADMAP §2.4), so predictions are
  directly comparable to gold tokens.
- Subwords: only the first subword of each word carries the word's label; the
  rest are `-100` and ignored by the loss (`label_all_subwords: false`). At
  prediction time the first subword's decision maps back to exactly one tag per
  original word.
- `max_len = 128` with the fast tokenizer, matching the shared policy used by
  AraBERT and MARBERT so the comparison is fair.

## 4. Training setup and hyperparameter selection

- Checkpoint: `bert-base-multilingual-cased`, BERT-base architecture (~178M
  parameters).
- Hugging Face `Trainer`: 3 epochs, learning rate 3e-5, effective batch 16,
  warmup ratio 0.1, weight decay 0.01, seed 42.
- The YAML requests batch 8 × accumulation 2. On Apple MPS the safety wrapper
  caps the physical batch at 4 and compensates with 4 accumulation steps
  (`resolved_config.json` records 4 × 4), keeping the effective batch at 16.
  Evaluation runs at batch 8, gradient checkpointing is off (it leaks cached MPS
  buffers), and `max_grad_norm` is 0 on MPS because `clip_grad_norm_` was
  intermittently producing NaNs there. None of these settings changes the
  objective; they only make the same configuration fit in 9 GiB.
- Hyperparameters are selected **on validation only** with the staged search in
  `src/approach_2_mbert/hparam_search.py` (lr → epochs → batch size → `max_len`).
  The test split was not touched until the final evaluation.
- Reference point for the search (the shipped full run, not a coordinate
  trial): lr 3e-5, 3 epochs, effective batch 16, `max_len` 128 → **validation
  F1 0.8839**.

| lr | epochs | batch | max_len | Validation F1 |
| ---: | ---: | ---: | ---: | ---: |
| 2e-5 | 3 | 16 | 128 | __pending__ |
| 3e-5 | 3 | 16 | 128 | 0.8839 (full run) |
| 5e-5 | 3 | 16 | 128 | __pending__ |
| winner | 4 | 16 | 128 | __pending__ |
| winner | 4 | 8 | 128 | __pending__ |
| winner | 4 | 8 | 96 | __pending__ |

Selected: **default config (lr 3e-5, 3 epochs, effective batch 16, max_len
128)**, pending the reduced 1-epoch proxy search. The 4.3 search has not run
yet; when it finishes, `reports/analysis/mbert_hparam_search.{md,json}` will
record the trials and any winning config will be retrained and regenerated
before this line is updated.

## 5. Results

Values are read from `results/metrics/mbert_validation.json` and
`results/metrics/mbert.json` (full 10k/10k splits, seqeval entity-level micro
average, generated by `src/evaluate.py` — no hand-editing).

| Split | Precision | Recall | F1 | PER F1 | ORG F1 | LOC F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| validation | 0.8779 | 0.8900 | 0.8839 | 0.9080 | 0.8458 | 0.8958 |
| **test** | **0.8745** | **0.8875** | **0.8809** | **0.9006** | **0.8425** | **0.8978** |

Canonical reported number: **mBERT test F1 = 0.8809** (PER 0.9006, ORG 0.8425,
LOC 0.8978). Test is 0.0030 below validation, so the run is not overfit to the
validation split. ORG is the weakest class in both splits.

Comparison with the other Phase 1 approaches:

| Model | Test F1 |
| :--- | ---: |
| All-O baseline | 0.0000 |
| CRF (M1) | 0.8123 |
| mBERT (M2) | **0.8809** |
| MARBERT (M4) | 0.8924 |
| AraBERT (M3) | 0.9142 |

mBERT beats the CRF by 6.9 F1 and trails MARBERT by 1.2 and AraBERT by 3.3,
the expected ordering when Arabic-specific pretraining is added on top of the
same transformer architecture.

## 6. Error analysis

Full analysis: `reports/analysis/mbert_error_analysis.md`; raw counts:
`reports/analysis/mbert_errors_summary.json`.

On test, 9,992 of 11,259 gold spans are exact matches (TP). Of the 1,267 missed
gold spans, 527 are right-boundary/wrong-type, 103 are wrong-boundary/wrong-type,
515 are wrong-boundary/same-type and 122 are missed entirely; 289 predicted
spans are spurious. Wrong type is the largest error source (630), led by LOC↔ORG
(266) and PER↔ORG (177); boundary errors (515) are a close second, often
dropping the first word of a multi-word name. All three transformer approaches
share `max_len=128`, and truncation affects only one test sentence (2 tail words,
<0.01%), so it does not explain the gap. The per-entity gaps (largest on ORG)
are the signature of missing Arabic-specific pretraining; shared versus
mBERT-unique examples are handed to M1's cross-model analysis (issue 7.2).

## 7. Reproducibility

```bash
pip install -r requirements-gpu.txt        # or requirements-cpu.txt
python src/approach_2_mbert/train.py --config configs/mbert.yaml

python src/approach_2_mbert/predict.py --model_dir results/models/mbert \
  --split validation --out results/predictions/mbert_validation.jsonl
python src/approach_2_mbert/predict.py --model_dir results/models/mbert \
  --split test --out results/predictions/mbert_test.jsonl

python src/evaluate.py --model mbert --split validation --config configs/mbert.yaml
python src/evaluate.py --model mbert --split test --config configs/mbert.yaml

# optional: re-run the validation-selected search
python src/approach_2_mbert/hparam_search.py
```

`make train MODEL=mbert`, `make predict MODEL=mbert` and
`make evaluate MODEL=mbert` run the same steps through the Makefile. On
Apple/MPS training takes about 5.3 h for 3 epochs (1,250 steps/epoch); prediction
and evaluation are much faster and evaluation is CPU-only. The MPS safety
overrides are applied automatically by `train.py`; no extra flags are needed.
