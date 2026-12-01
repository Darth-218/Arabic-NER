"""Offline tests for cross-model error analysis and significance (#7.2, #7.3)."""

from __future__ import annotations

import numpy as np
import pytest

from src.error_analysis import analyze_predictions, categorize, extract_spans, render_report
from src.significance import analyze, metrics_from_counts, sentence_counts


def test_extract_spans_handles_bio_and_orphan_i() -> None:
    assert extract_spans(["O", "B-PER", "I-PER", "O", "B-ORG"]) == {
        ("PER", 1, 3),
        ("ORG", 4, 5),
    }
    assert extract_spans(["I-LOC", "O"]) == {("LOC", 0, 1)}


def test_categorize_separates_wrong_type_boundary_missed_spurious() -> None:
    gold = {("PER", 0, 2), ("ORG", 3, 5)}
    predicted = {("PER", 0, 2), ("LOC", 3, 5), ("LOC", 7, 8)}
    counts = categorize(gold, predicted)
    assert counts == {
        "gold": 2,
        "predicted": 3,
        "correct": 1,
        "wrong_type": 1,
        "boundary": 0,
        "missed": 0,
        "spurious": 1,
    }

    boundary = categorize({("PER", 0, 3)}, {("PER", 0, 2)})
    assert boundary["boundary"] == 1
    assert boundary["missed"] == 0

    missed = categorize({("PER", 0, 3)}, set())
    assert missed["missed"] == 1


def test_analyze_predictions_counts_shared_and_unique_errors() -> None:
    gold = [["B-PER", "O", "B-ORG", "O"], ["B-LOC", "O"]]
    predictions = {
        "crf": [["B-PER", "O", "B-ORG", "O"], ["B-LOC", "O"]],
        "arabert": [["B-PER", "O", "B-LOC", "O"], ["B-LOC", "O"]],
    }
    data = analyze_predictions(gold, predictions)

    assert data["gold_spans"] == 3
    assert data["per_model"]["crf"]["overall"]["correct"] == 3
    assert data["per_model"]["arabert"]["overall"]["correct"] == 2
    assert data["per_model"]["arabert"]["overall"]["wrong_type"] == 1
    assert data["cross_model"]["shared_correct"] == 2
    assert data["cross_model"]["shared_missed"] == 0
    assert data["cross_model"]["only_model_correct"]["crf"] == 1
    assert data["cross_model"]["unique_missed"]["arabert"] == 1

    report = render_report(data)
    assert "Cross-model NER error analysis" in report
    assert "| arabert | 3 | 2 | 1 |" in report


def test_analyze_predictions_rejects_row_mismatch() -> None:
    with pytest.raises(ValueError, match="prediction rows"):
        analyze_predictions([["O"]], {"crf": []})


def test_sentence_counts_and_metrics() -> None:
    gold = [["B-PER", "O"], ["O", "O"], ["B-LOC", "I-LOC"]]
    perfect = [["B-PER", "O"], ["O", "O"], ["B-LOC", "I-LOC"]]
    tp, fp, fn = sentence_counts(gold, perfect)
    assert tp.tolist() == [1, 0, 1]
    assert fp.tolist() == [0, 0, 0]
    assert fn.tolist() == [0, 0, 0]
    scores = metrics_from_counts(tp.sum(), fp.sum(), fn.sum())
    assert float(scores["f1"]) == pytest.approx(1.0)

    imperfect = [["O", "O"], ["B-PER", "O"], ["B-LOC", "I-LOC"]]
    tp, fp, fn = sentence_counts(gold, imperfect)
    assert tp.tolist() == [0, 0, 1]
    assert fp.tolist() == [0, 1, 0]
    assert fn.tolist() == [1, 0, 0]


def test_significance_bootstrap_is_paired_and_deterministic() -> None:
    gold = [["B-PER", "O"], ["B-LOC", "O"], ["B-ORG", "O"], ["O", "O"]]
    perfect = [["B-PER", "O"], ["B-LOC", "O"], ["B-ORG", "O"], ["O", "O"]]
    worse = [["B-PER", "O"], ["O", "O"], ["B-ORG", "O"], ["B-PER", "O"]]
    data = analyze(gold, {"crf": perfect, "mbert": worse}, n_boot=80, seed=3)

    assert data["model_results"]["crf"]["observed"]["f1"] == 1.0
    assert data["model_results"]["mbert"]["observed"]["f1"] < 1.0
    assert len(data["pairwise"]) == 1
    pair = data["pairwise"][0]
    assert pair["observed_f1_difference"] > 0
    assert pair["ci_low"] <= pair["ci_high"]
    assert 0.0 < pair["p_value"] <= 1.0

    repeated = analyze(gold, {"crf": perfect, "mbert": worse}, n_boot=80, seed=3)
    assert repeated["pairwise"][0]["p_value"] == pair["p_value"]
    assert np.isfinite(data["model_results"]["crf"]["bootstrap"]["f1"]["mean"])
