"""Offline smoke tests for comparison figures (#7.4)."""

from __future__ import annotations

from pathlib import Path

from src.plots import load_metrics, plot_entity_f1, plot_overall_f1
from src.results import write_metrics


def _metrics(tmp_path: Path, model: str, f1: float) -> Path:
    return write_metrics(
        model=model,
        split="test",
        precision=f1,
        recall=f1,
        f1=f1,
        per_entity={
            "PER": {"precision": f1, "recall": f1, "f1": f1, "support": 1},
            "ORG": {"precision": f1, "recall": f1, "f1": f1, "support": 1},
            "LOC": {"precision": f1, "recall": f1, "f1": f1, "support": 1},
        },
        config={"model": model},
        out=tmp_path / f"{model}.json",
    )


def test_plots_write_pngs_from_canonical_metrics(tmp_path: Path) -> None:
    _metrics(tmp_path, "crf", 0.81)
    _metrics(tmp_path, "arabert", 0.91)
    models, metrics = load_metrics(tmp_path, ["crf", "arabert"])

    overall = plot_overall_f1(models, metrics, tmp_path / "overall.png")
    entity = plot_entity_f1(models, metrics, tmp_path / "entity.png")

    assert models == ["crf", "arabert"]
    assert overall.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert entity.stat().st_size > 0
