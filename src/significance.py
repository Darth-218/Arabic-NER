"""Paired bootstrap comparison for NER models (issue 7.3).

The test split is fixed, so we resample **sentences** with replacement and
recompute entity-level P/R/F1 from per-sentence true-positive/false-positive/
false-negative span counts. The same sampled sentence indices are used for each
model, which makes the comparison paired.

Usage:
    python src/significance.py
    python src/significance.py --n-boot 5000 --seed 7
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):  # allow `python src/significance.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.common.config import MODEL_NAMES, PREDICTIONS_DIR, REPORTS_DIR
from src.error_analysis import available_models, extract_spans, load_split

DEFAULT_OUT = REPORTS_DIR / "analysis" / "significance.md"
DEFAULT_JSON = REPORTS_DIR / "analysis" / "significance.json"
DEFAULT_BOOTSTRAP = 2000
DEFAULT_SEED = 42


def sentence_counts(
    gold_tags: Sequence[Sequence[str]],
    pred_tags: Sequence[Sequence[str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-sentence true-positive, false-positive and false-negative arrays."""
    if len(gold_tags) != len(pred_tags):
        raise ValueError("gold and prediction sequence counts differ")
    true_positive: list[int] = []
    false_positive: list[int] = []
    false_negative: list[int] = []
    for gold, predicted in zip(gold_tags, pred_tags):
        if len(gold) != len(predicted):
            raise ValueError("gold and prediction sequence lengths differ")
        gold_spans = extract_spans(gold)
        pred_spans = extract_spans(predicted)
        correct = len(gold_spans & pred_spans)
        true_positive.append(correct)
        false_positive.append(len(pred_spans - gold_spans))
        false_negative.append(len(gold_spans - pred_spans))
    return (
        np.asarray(true_positive, dtype=np.int64),
        np.asarray(false_positive, dtype=np.int64),
        np.asarray(false_negative, dtype=np.int64),
    )


def metrics_from_counts(
    true_positive: np.ndarray | float,
    false_positive: np.ndarray | float,
    false_negative: np.ndarray | float,
) -> dict[str, np.ndarray | float]:
    """Compute entity-level micro precision, recall and F1 from span counts."""
    tp = np.asarray(true_positive, dtype=float)
    fp = np.asarray(false_positive, dtype=float)
    fn = np.asarray(false_negative, dtype=float)
    precision = np.divide(
        tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0
    )
    recall = np.divide(
        tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0,
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def _bootstrap_arrays(
    triples: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, np.ndarray]]:
    """Resample sentences and return bootstrap metric arrays for each model."""
    if n_boot < 1:
        raise ValueError("--n-boot must be positive")
    names = list(triples)
    if not names:
        return {}
    length = len(triples[names[0]][0])
    for name, arrays in triples.items():
        if any(len(values) != length for values in arrays):
            raise ValueError(f"{name}: count arrays have different lengths")

    rng = np.random.default_rng(seed)
    f1 = {name: np.empty(n_boot, dtype=float) for name in names}
    precision = {name: np.empty(n_boot, dtype=float) for name in names}
    recall = {name: np.empty(n_boot, dtype=float) for name in names}
    for index in range(n_boot):
        sample = rng.integers(0, length, size=length)
        for name, (tp, fp, fn) in triples.items():
            scores = metrics_from_counts(tp[sample].sum(), fp[sample].sum(), fn[sample].sum())
            f1[name][index] = float(scores["f1"])
            precision[name][index] = float(scores["precision"])
            recall[name][index] = float(scores["recall"])
    return {"f1": f1, "precision": precision, "recall": recall}


def _summary(values: np.ndarray) -> dict[str, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return {
        "mean": round(float(values.mean()), 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
    }


def analyze(
    gold_tags: Sequence[Sequence[str]],
    predictions: dict[str, Sequence[Sequence[str]]],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Bootstrap per-model scores and all pairwise F1 differences."""
    models = [name for name in MODEL_NAMES if name in predictions]
    if not models:
        raise ValueError("no models supplied")
    if len(models) != len(predictions):
        unknown = set(predictions) - set(models)
        raise ValueError(f"unknown model(s): {sorted(unknown)}")
    triples = {
        model: sentence_counts(gold_tags, predictions[model]) for model in models
    }
    boot = _bootstrap_arrays(triples, n_boot=n_boot, seed=seed)

    model_results: dict[str, Any] = {}
    for model in models:
        tp, fp, fn = triples[model]
        observed = metrics_from_counts(tp.sum(), fp.sum(), fn.sum())
        model_results[model] = {
            "observed": {
                key: round(float(value), 4) for key, value in observed.items()
            },
            "bootstrap": {
                key: _summary(boot[key][model]) for key in ("precision", "recall", "f1")
            },
            "counts": {
                "true_positive": int(tp.sum()),
                "false_positive": int(fp.sum()),
                "false_negative": int(fn.sum()),
            },
        }

    pairwise: list[dict[str, Any]] = []
    for left, right in itertools.combinations(models, 2):
        difference = boot["f1"][left] - boot["f1"][right]
        low, high = np.percentile(difference, [2.5, 97.5])
        observed = (
            model_results[left]["observed"]["f1"]
            - model_results[right]["observed"]["f1"]
        )
        probability = float((difference > 0).mean())
        two_sided = 2.0 * min(
            float((difference <= 0).mean()), float((difference >= 0).mean())
        )
        p_value = min(1.0, max(two_sided, 1.0 / (n_boot + 1)))
        pairwise.append(
            {
                "model_a": left,
                "model_b": right,
                "observed_f1_difference": round(float(observed), 4),
                "ci_low": round(float(low), 4),
                "ci_high": round(float(high), 4),
                "probability_a_better": round(probability, 4),
                "p_value": round(float(p_value), 4),
                "n_boot": n_boot,
            }
        )

    return {
        "split": "test",
        "method": "paired sentence bootstrap over entity-level micro F1",
        "n_boot": n_boot,
        "seed": seed,
        "models": models,
        "model_results": model_results,
        "pairwise": pairwise,
    }


def render_report(data: dict[str, Any]) -> str:
    lines = [
        "# Significance / statistical comparison (issue 7.3)",
        "",
        "Generated by `python src/significance.py`.",
        "",
        f"- Split: **{data['split']}**",
        f"- Method: **{data['method']}**",
        f"- Replicates: **{data['n_boot']:,}**; seed: **{data['seed']}**",
        "- Interval: 95% percentile bootstrap CI.",
        "",
        "## Per-model scores",
        "",
        "| Model | P | R | F1 | F1 95% CI |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ]
    for model in data["models"]:
        result = data["model_results"][model]
        observed = result["observed"]
        interval = result["bootstrap"]["f1"]
        lines.append(
            f"| {model} | {observed['precision']:.4f} | {observed['recall']:.4f} | "
            f"**{observed['f1']:.4f}** | "
            f"[{interval['ci_low']:.4f}, {interval['ci_high']:.4f}] |"
        )

    lines += [
        "",
        "## Pairwise paired bootstrap",
        "",
        "Positive ΔF1 means the first model is better. The p-value is an "
        "approximate two-sided bootstrap probability, not a re-randomised "
        "experiment.",
        "",
        "| A | B | ΔF1 (A−B) | 95% CI | P(A > B) | approx. p |",
        "| :--- | :--- | ---: | :--- | ---: | ---: |",
    ]
    if data["pairwise"]:
        for row in data["pairwise"]:
            lines.append(
                f"| {row['model_a']} | {row['model_b']} | "
                f"{row['observed_f1_difference']:+.4f} | "
                f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] | "
                f"{row['probability_a_better']:.3f} | {row['p_value']:.4f} |"
            )
    else:
        lines.append("| — | — | — | — | — | — |")

    lines += [
        "",
        "## Reading the results",
        "",
        "- A CI that excludes 0, together with a small approximate p-value, is "
        "evidence that the two models differ on this fixed test set.",
        "- A CI spanning 0 means the observed ordering is not resolved by this "
        "bootstrap; do not over-interpret small differences.",
        "- Pairwise comparisons are uncorrected for multiple testing.",
        "",
        "## Limitations",
        "",
        "- Sentences are resampled with replacement; entities inside a sentence "
        "remain correlated, so this is not an entity-level bootstrap.",
        "- The official WikiANN test split contains documented train/test "
        "duplicates (`reports/eda/data_quality.md`). These intervals can be "
        "optimistic relative to a clean unseen test set.",
        "- The p-value is a descriptive paired-bootstrap approximation and should "
        "be reported with the CI.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Paired bootstrap model comparison")
    parser.add_argument("--split", default="test", choices=("validation", "test"))
    parser.add_argument("--predictions-dir", default=None)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--n-boot", type=int, default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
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
    _, gold, predictions = load_split(arguments.split, models, predictions_dir)
    data = analyze(
        gold, predictions, n_boot=arguments.n_boot, seed=arguments.seed
    )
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
