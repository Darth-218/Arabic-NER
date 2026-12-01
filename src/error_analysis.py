"""Cross-model NER error analysis (issue 7.2).

Compares canonical test predictions against the same gold spans, categorises
span errors (wrong type, boundary, missed, spurious), and finds examples that
are shared across models or unique to one model.

Usage:
    python src/error_analysis.py
    python src/error_analysis.py --models crf arabert marbert

The script discovers available `results/predictions/<model>_test.jsonl` files,
so it keeps working while mBERT is still being trained.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

if __package__ in (None, ""):  # allow `python src/error_analysis.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.load_data import load_arabic_wikiann
from src.common.config import MODEL_NAMES, PREDICTIONS_DIR, REPORTS_DIR
from src.data_utils import decode_tags
from src.evaluate import load_predictions

ENTITY_NAMES = ("PER", "ORG", "LOC")
Span = tuple[str, int, int]
ERROR_KEYS = ("correct", "wrong_type", "boundary", "missed", "spurious")
DEFAULT_OUT = REPORTS_DIR / "analysis" / "error_analysis.md"
DEFAULT_JSON = REPORTS_DIR / "analysis" / "error_analysis.json"


def extract_spans(tags: Sequence[str]) -> set[Span]:
    """Return ``(entity_type, start, end)`` triples from a BIO tag sequence."""
    spans: set[Span] = set()
    start: int | None = None
    entity: str | None = None

    def close(end: int) -> None:
        nonlocal start, entity
        if start is not None and entity is not None:
            spans.add((entity, start, end))
        start, entity = None, None

    for index, tag in enumerate(tags):
        if tag == "O":
            close(index)
            continue
        if "-" not in tag:
            raise ValueError(f"non-canonical BIO tag {tag!r}")
        prefix, name = tag.split("-", 1)
        if name not in ENTITY_NAMES or prefix not in {"B", "I"}:
            raise ValueError(f"non-canonical BIO tag {tag!r}")
        if prefix == "B":
            close(index)
            start, entity = index, name
        else:  # I-
            if start is None or entity != name:
                # Repair an orphan I- rather than crashing the whole analysis.
                close(index)
                start, entity = index, name
    close(len(tags))
    return spans


def _overlap(left: Span, right: Span) -> bool:
    return left[1] < right[2] and right[1] < left[2]


def _empty_counts() -> dict[str, int]:
    return {"gold": 0, "predicted": 0, **{key: 0 for key in ERROR_KEYS}}


def categorize(gold: set[Span], predicted: set[Span]) -> dict[str, int]:
    """Categorise one sentence's gold and predicted spans."""
    counts = _empty_counts()
    exact = gold & predicted
    gold_extra = gold - exact
    pred_extra = predicted - exact

    gold_wrong_type = {
        span for span in gold_extra if any(span[1:] == other[1:] for other in pred_extra)
    }
    pred_wrong_type = {
        span for span in pred_extra if any(span[1:] == other[1:] for other in gold_extra)
    }
    gold_boundary = {
        span
        for span in gold_extra - gold_wrong_type
        if any(_overlap(span, other) for other in pred_extra)
    }
    pred_boundary = {
        span
        for span in pred_extra - pred_wrong_type
        if any(_overlap(span, other) for other in gold_extra)
    }

    counts["gold"] = len(gold)
    counts["predicted"] = len(predicted)
    counts["correct"] = len(exact)
    counts["wrong_type"] = len(gold_wrong_type)
    counts["boundary"] = len(gold_boundary)
    counts["missed"] = len(gold_extra - gold_wrong_type - gold_boundary)
    counts["spurious"] = len(pred_extra - pred_wrong_type - pred_boundary)
    return counts


def _add_counts(target: dict[str, Any], source: dict[str, int]) -> None:
    source["gold"] = source.get("gold", 0)
    for key, value in source.items():
        target[key] = target.get(key, 0) + int(value)


def _empty_by_entity() -> dict[str, dict[str, int]]:
    return {name: _empty_counts() for name in ENTITY_NAMES}


def analyze_predictions(
    gold_sequences: Sequence[Sequence[str]],
    predictions: dict[str, Sequence[Sequence[str]]],
    tokens: Sequence[Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Aggregate span errors and cross-model agreement for aligned sequences."""
    models = [name for name in MODEL_NAMES if name in predictions]
    if not models:
        raise ValueError("no prediction files were provided")
    if len(predictions) != len(models):
        unknown = set(predictions) - set(models)
        raise ValueError(f"unknown model(s): {sorted(unknown)}")
    for model, tags in predictions.items():
        if len(tags) != len(gold_sequences):
            raise ValueError(
                f"{model}: {len(tags)} prediction rows vs {len(gold_sequences)} gold rows"
            )

    gold_spans = [extract_spans(tags) for tags in gold_sequences]
    pred_spans = {
        model: [extract_spans(tags) for tags in tags_list]
        for model, tags_list in predictions.items()
    }

    per_model: dict[str, dict[str, Any]] = {
        model: {"overall": _empty_counts(), "by_entity": _empty_by_entity()}
        for model in models
    }
    shared_correct = 0
    shared_missed = 0
    unique_missed = {model: 0 for model in models}
    only_model_correct = {model: 0 for model in models}

    for index, sentence_gold in enumerate(gold_spans):
        matched = {
            model: pred_spans[model][index] & sentence_gold for model in models
        }
        all_matched = set().union(*matched.values()) if matched else set()
        common_matched = (
            set.intersection(*(matched[model] for model in models))
            if models
            else set()
        )

        shared_correct += len(common_matched)
        shared_missed += len(sentence_gold - all_matched)
        for model in models:
            others = set().union(*(matched[other] for other in models if other != model))
            unique_missed[model] += len((sentence_gold - matched[model]) & others)
            only_model_correct[model] += len(matched[model] - others)
            sentence_counts = categorize(
                sentence_gold, pred_spans[model][index]
            )
            _add_counts(per_model[model]["overall"], sentence_counts)
            for entity in ENTITY_NAMES:
                entity_gold = {span for span in sentence_gold if span[0] == entity}
                entity_pred = {
                    span for span in pred_spans[model][index] if span[0] == entity
                }
                _add_counts(
                    per_model[model]["by_entity"][entity],
                    categorize(entity_gold, entity_pred),
                )

    examples = _build_examples(
        tokens if tokens is not None else gold_sequences,
        gold_spans,
        pred_spans,
        models,
    )
    return {
        "split": "test",
        "models": models,
        "gold_spans": sum(len(spans) for spans in gold_spans),
        "per_model": per_model,
        "cross_model": {
            "shared_correct": shared_correct,
            "shared_missed": shared_missed,
            "unique_missed": unique_missed,
            "only_model_correct": only_model_correct,
        },
        "examples": examples,
    }


def _build_examples(
    tokens_list: Sequence[Sequence[str]],
    gold_spans: Sequence[set[Span]],
    pred_spans: dict[str, list[set[Span]]],
    models: Sequence[str],
) -> list[dict[str, Any]]:
    """Pick compact Arabic examples for shared and model-specific errors."""
    examples: list[dict[str, Any]] = []
    seen_kinds: set[str] = set()

    def add(kind: str, index: int, span: Span) -> None:
        if kind in seen_kinds:
            return
        seen_kinds.add(kind)
        entity, start, end = span
        examples.append(
            {
                "kind": kind,
                "id": index,
                "span": [entity, start, end],
                "tokens": list(tokens_list[index]),
                "gold": _tags_for_spans(gold_spans[index], len(tokens_list[index])),
                "predictions": {
                    model: _tags_for_spans(
                        pred_spans[model][index], len(tokens_list[index])
                    )
                    for model in models
                },
            }
        )

    for index, sentence_gold in enumerate(gold_spans):
        if len(tokens_list[index]) > 40:
            continue
        matched = {
            model: pred_spans[model][index] & sentence_gold for model in models
        }
        all_matched = set().union(*matched.values())
        shared_missed = sentence_gold - all_matched
        for span in sorted(shared_missed):
            if span[2] - span[1] <= 5:
                add("shared_missed", index, span)

        for span in sorted(sentence_gold & all_matched):
            winners = [model for model in models if span in matched[model]]
            if len(winners) == 1:
                add("only_model_correct", index, span)
            for model in models:
                if span in matched[model]:
                    continue
                if any(
                    candidate[0] != span[0] and candidate[1:] == span[1:]
                    for candidate in pred_spans[model][index]
                ):
                    add("wrong_type", index, span)
                elif any(
                    candidate[0] == span[0]
                    and candidate[1:] != span[1:]
                    and _overlap(candidate, span)
                    for candidate in pred_spans[model][index]
                ):
                    add("boundary", index, span)
        if len(examples) >= 3:
            break
    return examples[:3]


def _tags_for_spans(spans: Iterable[Span], length: int) -> list[str]:
    tags = ["O"] * length
    for entity, start, end in spans:
        tags[start] = f"B-{entity}"
        for index in range(start + 1, end):
            tags[index] = f"I-{entity}"
    return tags


def _percent(value: int, total: int) -> str:
    return f"{100.0 * value / total:.1f}%" if total else "0.0%"


def render_report(data: dict[str, Any]) -> str:
    models: list[str] = data["models"]
    gold_total: int = data["gold_spans"]
    lines = [
        "# Cross-model NER error analysis (issue 7.2)",
        "",
        "Generated by `python src/error_analysis.py` from the canonical test "
        "predictions. Only models with a `results/predictions/<model>_test.jsonl` "
        "artifact are included.",
        "",
        f"- Split: **{data.get('split', 'test')}**",
        f"- Models analysed: **{', '.join(models)}**",
        f"- Gold spans: **{gold_total:,}**",
        "- Spans are BIO entities; exact means same type, start and end.",
        "",
        "## Per-model span errors",
        "",
        "| Model | Gold | Correct | Wrong type | Boundary | Missed | Predicted | Spurious |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in models:
        row = data["per_model"][model]["overall"]
        lines.append(
            f"| {model} | {row['gold']:,} | {row['correct']:,} | "
            f"{row['wrong_type']:,} | {row['boundary']:,} | {row['missed']:,} | "
            f"{row['predicted']:,} | {row['spurious']:,} |"
        )

    lines += [
        "",
        "## Per-entity misses",
        "",
        "| Model | PER missed | ORG missed | LOC missed |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for model in models:
        by_entity = data["per_model"][model]["by_entity"]
        lines.append(
            f"| {model} | {by_entity['PER']['missed']:,} | "
            f"{by_entity['ORG']['missed']:,} | {by_entity['LOC']['missed']:,} |"
        )

    cross = data["cross_model"]
    lines += [
        "",
        "## Cross-model agreement",
        "",
        "| Model | Only this model correct | Missed by this model, caught by another |",
        "| :--- | ---: | ---: |",
    ]
    for model in models:
        lines.append(
            f"| {model} | {cross['only_model_correct'][model]:,} | "
            f"{cross['unique_missed'][model]:,} |"
        )
    lines += [
        "",
        f"- Gold spans correct in **all** analysed models: **{cross['shared_correct']:,}** "
        f"({_percent(cross['shared_correct'], gold_total)}).",
        f"- Gold spans missed by **all** analysed models: **{cross['shared_missed']:,}** "
        f"({_percent(cross['shared_missed'], gold_total)}).",
        "",
        "## Qualitative examples",
        "",
    ]
    if not data["examples"]:
        lines.append("No compact examples were found.")
    for example in data["examples"]:
        entity, start, end = example["span"]
        lines += [
            f"### {example['kind'].replace('_', ' ').title()} — sentence {example['id']}",
            "",
            f"Focus span: **{entity}** tokens {start}:{end}.",
            "",
            f"Tokens: `{' '.join(example['tokens'])}`",
            "",
            f"- Gold: `{' '.join(example['gold'])}`",
        ]
        for model in models:
            lines.append(f"- {model}: `{' '.join(example['predictions'][model])}`")
        lines.append("")

    lines += [
        "## Interpretation",
        "",
        "The gaps above separate failed spans into wrong entity type, boundary "
        "mistakes, and complete misses. Errors shared by every model are the best "
        "candidates for dataset/label ambiguity; errors unique to one model point "
        "to model-specific weaknesses. Re-run this script after mBERT predictions "
        "exist to complete the four-model comparison.",
        "",
        "## Limitations",
        "",
        "- Exact span matching is strict: a one-token boundary shift counts as an error.",
        "- The official test split contains documented train/test duplicates "
        "(`reports/eda/data_quality.md`), so these counts are comparative rather "
        "than a clean unseen-test estimate.",
        "- Only `test` is analysed by default; validation can be passed with `--split`.",
        "",
    ]
    return "\n".join(lines)


def available_models(predictions_dir: Path, split: str) -> list[str]:
    return [
        model
        for model in MODEL_NAMES
        if (predictions_dir / f"{model}_{split}.jsonl").exists()
    ]


def load_split(
    split: str, models: Sequence[str], predictions_dir: Path
) -> tuple[list[list[str]], list[list[str]], dict[str, list[list[str]]]]:
    dataset = load_arabic_wikiann()
    tokens = [list(sentence) for sentence in dataset[split]["tokens"]]
    gold = [decode_tags(tags) for tags in dataset[split]["ner_tags"]]
    predictions: dict[str, list[list[str]]] = {}
    for model in models:
        path = predictions_dir / f"{model}_{split}.jsonl"
        records = load_predictions(path)
        if len(records) != len(gold):
            raise ValueError(
                f"{path} has {len(records)} rows but {split} has {len(gold)}"
            )
        tags = [list(record["tags"]) for record in records]
        for index, (record_tokens, gold_tokens) in enumerate(
            zip((record["tokens"] for record in records), tokens)
        ):
            if list(record_tokens) != list(gold_tokens):
                raise ValueError(f"{path}: row {index} tokens do not match gold")
        predictions[model] = tags
    return tokens, gold, predictions


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Cross-model NER error analysis")
    parser.add_argument("--split", default="test", choices=("validation", "test"))
    parser.add_argument("--predictions-dir", default=None)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--json-out", default=None)
    arguments = parser.parse_args(argv)

    predictions_dir = (
        Path(arguments.predictions_dir) if arguments.predictions_dir else PREDICTIONS_DIR
    )
    models = arguments.models or available_models(predictions_dir, arguments.split)
    if not models:
        raise SystemExit(
            f"no predictions found in {predictions_dir} for split {arguments.split}"
        )
    tokens, gold, predictions = load_split(arguments.split, models, predictions_dir)
    data = analyze_predictions(gold, predictions, tokens)
    data["split"] = arguments.split

    out = Path(arguments.out) if arguments.out else DEFAULT_OUT
    json_out = Path(arguments.json_out) if arguments.json_out else DEFAULT_JSON
    out.parent.mkdir(parents=True, exist_ok=True)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_report(data), encoding="utf-8")
    json_out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Models: {', '.join(models)}")
    print(f"Report: {out}")
    print(f"JSON: {json_out}")


if __name__ == "__main__":
    main()
