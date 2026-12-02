# mBERT — Error Analysis (issue 4.4)

**Owner:** Member 2 (Jannah Ashraf) · **Status:** filled from the full 3-epoch run
(test F1 **0.8809**, validation F1 **0.8839**). The run uses the final shipped
config (`lr 3e-5`, 3 epochs, effective batch 16, `max_len` 128). Issue 4.3
hyperparameter search was intentionally skipped (no retraining), so these
numbers are canonical and will not be superseded by a search winner.

## How to reproduce

```bash
# 1. Train the model (config = configs/mbert.yaml)
python src/approach_2_mbert/train.py --config configs/mbert.yaml

# 2. Canonical predictions for train/validation/test
python src/approach_2_mbert/predict.py --model_dir results/models/mbert \
  --split test --out results/predictions/mbert_test.jsonl
python src/approach_2_mbert/predict.py --model_dir results/models/mbert \
  --split validation --out results/predictions/mbert_validation.jsonl

# 3. Canonical metrics + diagnostics
python src/evaluate.py --model mbert --split test --config configs/mbert.yaml
python src/evaluate.py --model mbert --split validation --config configs/mbert.yaml
```

Outputs: `results/predictions/mbert_{test,validation}.jsonl`,
`results/metrics/mbert{,_validation}.json`, `results/plots/mbert_*`, and the
raw analysis numbers in `reports/analysis/mbert_errors_summary.json`.
All headline metrics below are read from the generated JSON, not hand-edited.

## Headline numbers (`results/metrics/mbert.json`)

| Metric | Value |
| :--- | ---: |
| Overall precision | 0.8745 |
| Overall recall | 0.8875 |
| Overall F1 | **0.8809** |
| PER F1 (support 3,850) | 0.9006 |
| ORG F1 (support 3,629) | **0.8425** |
| LOC F1 (support 3,780) | 0.8978 |

Validation (`results/metrics/mbert_validation.json`): P 0.8779, R 0.8900,
F1 **0.8839** (PER 0.9080, ORG 0.8458, LOC 0.8958). Test is 0.0030 below
validation, so the run did not overfit the validation split. PER is easiest and
ORG is the weakest class, the same ranking as MARBERT and AraBERT.

## Truncation coverage (comparison fairness)

Computed with the mBERT fast tokenizer, the normalization in
`configs/mbert.yaml`, and `truncation=True, max_length=128`. "Covered words"
means `max(word_ids) + 1`; any tail beyond that is emitted as `O` by
`align_predictions_to_words`. Raw counts are in
`reports/analysis/mbert_errors_summary.json`.

| Split | Sequences | Encodings > 128 | Sequences losing words | Word coverage | Longest full encoding |
| :--- | ---: | ---: | ---: | ---: | ---: |
| test | 10,000 | 1 (0.01%) | 1 (0.01%) | 64,345 / 64,347 (99.997%) | 130 |
| validation | 10,000 | 0 (0.0%) | 0 (0.0%) | 64,291 / 64,291 (100.0%) | 111 |

One test sentence reaches 130 subwords and loses two tail words at `max_len`
128; that is under 0.01% of the 64,347 test words and cannot explain the gap to
the Arabic-specific models. The fairness policy is unchanged:
**all transformer approaches use `max_len=128` with `truncation=True`**.

## Prediction surface forms

`predict.py` writes the **original** WikiANN tokens, not the normalized strings
fed to the model (ROADMAP §2.4). Verification: all 10,000 test and 10,000
validation rows have `tokens` identical to the gold surface forms (0
mismatches), and `evaluate.py` found 0 prediction/gold length mismatches.

## Error taxonomy (span level, test split)

Matching is one-to-one by overlap: a gold span is `correct` only if the
predicted span has the same start, end **and** type; otherwise it is classed by
what differs. Predicted spans left unmatched count as `spurious`. The taxonomy
reproduces the official score exactly (TP 9,992 → P 9,992/11,426 = 0.8745,
R 9,992/11,259 = 0.8875).

| Category | Spans | % of gold spans (11,259) |
| :--- | ---: | ---: |
| Correct (span + type) | 9,992 | 88.75% |
| Right boundary, wrong type | 527 | 4.68% |
| Wrong boundary, same type | 515 | 4.57% |
| Wrong boundary and type | 103 | 0.91% |
| Missed entirely | 122 | 1.08% |
| Spurious predicted spans (of 11,426 predicted) | 289 | 2.53% of predictions |

Of the 1,267 missed gold spans, 630 (49.7%) have a detected span with the wrong
type and 515 (40.6%) have the right type but a different boundary. Type
disambiguation is the largest single error source, but boundary errors are close
behind — neither can be fixed alone.

## Type confusions (count, matched overlaps)

| Gold → predicted | Count |
| :--- | ---: |
| ORG → LOC | 145 |
| LOC → ORG | 121 |
| PER → ORG | 95 |
| ORG → PER | 82 |
| PER → LOC | 46 |
| LOC → PER | 38 |

LOC↔ORG is the largest confusion pair (266 spans, 42% of all type errors),
followed by PER↔ORG (177). WikiANN institution-like place names and place-like
organization names share vocabulary, and both frequently appear as multi-word
annexations.

## Representative examples

Token-level tags; the erroneous part is the bracketed span.

**Wrong type, boundary intact** (person name tagged as location, id 15):

```
تحويل ستافان دي ميستورا
gold: O B-PER I-PER I-PER
pred: O B-LOC I-LOC I-LOC
```

**Wrong type plus boundary split** (organization tagged as person, id 18):

```
مومويرو كلوفر زد
gold: B-ORG I-ORG I-ORG
pred: B-PER I-PER O
```

**Wrong type, boundary intact** (label-noise-flavoured, id 76): the gold marks
an anatomical phrase as ORG while the model predicts LOC — a reminder that some
WikiANN annotations are inconsistent.

```
وفيها تقع غدة تحت الفك السفلي .
gold: O O B-ORG I-ORG I-ORG I-ORG O
pred: O O B-LOC I-LOC I-LOC I-LOC O
```

**Boundary over-extension / spurious span** (id 5): the model inserts an extra
`B-PER` before the gold person span.

```
بشير الجميل - الرئيس السابق المنتخب، مؤسس القوات اللبنانية ، نجل بيار الجميل .
gold: B-PER I-PER O O O O O B-ORG I-ORG O O B-PER I-PER O
pred: B-PER I-PER O O O O O B-ORG I-ORG O B-PER B-PER I-PER O
```

**Missed entity** (id 59): two adjacent locations are gold; the model detects
"سبتة" but drops "مليلة".

```
وبالإضافة لمدينة غرناطة، يتواجد حرمين جامعيين لها في كل من مدينتي سبتة مليلة المتواجدتين في شمال إفريقيا .
gold: O O B-LOC O O O O O O O O B-LOC B-LOC O O B-LOC I-LOC O
pred: O O B-LOC O O O O O O O O B-LOC O O O B-LOC I-LOC O
```

**Boundary under-extension** (id 34): the first word of the organization span is
labelled `O`.

```
منع تفكك الاتحاد السوفيتي هذه الأهداف من أن تتحقق .
gold: O B-ORG I-ORG I-ORG O O O O O O
pred: O O I-ORG I-ORG O O O O O O
```

## Verification evidence

- Prediction row count: 10,000 test and 10,000 validation JSONL records.
- seqeval test F1: **0.8809** (P 0.8745, R 0.8875); validation F1 0.8839.
- Span taxonomy TP 9,992 matches the seqeval true positives, so the error counts
  and the official score are consistent.
- Truncation affects 1 test sentence / 2 words; validation has none.

## Takeaways

- mBERT (0.8809) beats CRF (0.8123) by 6.9 F1 but trails MARBERT (0.8924) by
  1.2 and AraBERT (0.9142) by 3.3. The gap is largest on ORG (4.2 F1 vs AraBERT)
  and smallest on LOC (2.6), consistent with Arabic-specific pretraining helping
  most where morphology and naming conventions matter.
- Wrong-type errors dominate (630 of 1,267), led by LOC↔ORG; boundary errors
  (515) are a close second and often drop the first word of a multi-word name.
- Some disagreements are annotation noise rather than model defects; they are
  likely shared with the other models and belong in the cross-model analysis
  (issue 7.2, M1).

## What to compare with teammates

- M1's cross-model error analysis (`reports/analysis/error_analysis.md`) should
  show which of these spans are also missed by AraBERT/MARBERT. Errors shared by
  all four approaches are more likely dataset/label issues than model defects.
- mBERT has broad multilingual coverage but no Arabic-specific pretraining;
  AraBERT (news/MSA) and MARBERT (tweets/dialects) are expected to be stronger
  on Arabic morphology, which is what the per-entity gaps above show.
