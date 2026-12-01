"""Comparison figures for the Phase 2 report and slides (issue 7.4).

Reads canonical metrics JSON files and writes:
    results/plots/model_f1_comparison.png
    results/plots/model_entity_f1_comparison.png

Usage:
    python src/plots.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):  # allow `python src/plots.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import METRICS_DIR, MODEL_NAMES, PLOTS_DIR
from src.results import TABLE_LABELS, read_metrics

ENTITY_NAMES = ("PER", "ORG", "LOC")
DEFAULT_OVERALL = PLOTS_DIR / "model_f1_comparison.png"
DEFAULT_ENTITY = PLOTS_DIR / "model_entity_f1_comparison.png"


def load_metrics(
    metrics_dir: Path, models: Sequence[str] | None = None
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    names = [
        model
        for model in (models or MODEL_NAMES)
        if model in MODEL_NAMES and (metrics_dir / f"{model}.json").exists()
    ]
    if not names:
        raise ValueError(f"no canonical metrics found in {metrics_dir}")
    return names, {
        model: read_metrics(metrics_dir / f"{model}.json") for model in names
    }


def plot_overall_f1(
    models: Sequence[str],
    metrics: dict[str, dict[str, Any]],
    out: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [TABLE_LABELS[model][1] for model in models]
    values = [float(metrics[model]["f1"]) for model in models]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    bars = axis.bar(labels, values, color=["#4c72b0", "#55a868", "#c44e52", "#8172b2"][: len(models)])
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("Test F1 (entity-level micro)")
    axis.set_title("NER comparison — overall test F1")
    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=160)
    plt.close(figure)
    return out


def plot_entity_f1(
    models: Sequence[str],
    metrics: dict[str, dict[str, Any]],
    out: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [TABLE_LABELS[model][1] for model in models]
    x = np.arange(len(ENTITY_NAMES))
    width = 0.8 / max(1, len(models))
    figure, axis = plt.subplots(figsize=(9, 4.8))
    for offset, model in enumerate(models):
        values = [
            float(metrics[model]["per_entity"][entity]["f1"])
            for entity in ENTITY_NAMES
        ]
        positions = x + offset * width - width * (len(models) - 1) / 2
        axis.bar(positions, values, width=width, label=labels[offset])
    axis.set_xticks(x)
    axis.set_xticklabels(ENTITY_NAMES)
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("Test F1")
    axis.set_title("Per-entity test F1")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=160)
    plt.close(figure)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate comparison figures")
    parser.add_argument("--metrics-dir", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--models", nargs="*", default=None)
    arguments = parser.parse_args(argv)

    metrics_dir = Path(arguments.metrics_dir) if arguments.metrics_dir else METRICS_DIR
    out_dir = Path(arguments.out_dir) if arguments.out_dir else PLOTS_DIR
    models, metrics = load_metrics(metrics_dir, arguments.models)
    overall = plot_overall_f1(models, metrics, out_dir / DEFAULT_OVERALL.name)
    entity = plot_entity_f1(models, metrics, out_dir / DEFAULT_ENTITY.name)
    print(f"Models: {', '.join(models)}")
    print(f"Overall F1: {overall}")
    print(f"Per-entity F1: {entity}")


if __name__ == "__main__":
    main()
