"""Member 2 — mBERT hyperparameter search (Epic 4, issue 4.3).

Usage:
    python src/approach_2_mbert/hparam_search.py --dry-run
    python src/approach_2_mbert/hparam_search.py
    python src/approach_2_mbert/hparam_search.py --reduced [--max_samples N]

Selection metric: **validation F1**, never test. Test predictions do not exist
until issue 4.4, and tuning on test would leak the numbers we later report.

Each trial runs through the same code paths as `train.py` (canonical loader,
dataloaders, label schema, Trainer settings); only the knob under test changes.
Trials do not save checkpoints — a trial is a measurement, not a deliverable.
Whichever setting wins is copied into `configs/mbert.yaml` and retrained once,
and that retrained model's `results/metrics/mbert.json` is what the report uses.

Staged grid (validation-selected):

  stage 1  lr 2e-5 / 3e-5 / 5e-5, epochs 3, batch 16, max_len 128
  stage 2  best lr, epochs 4
  stage 3  best lr+epochs, batch 8
  stage 4  best lr+epochs+batch, max_len 96

All four knobs named in issue 4.3 (lr, epochs, batch_size, max_len) are covered.

`--reduced` is the macOS/MPS proxy used for this deliverable: 4,000
train/validation rows, one epoch per trial, and three stages (lr, effective
batch, max_len). It ranks settings; only a full retrain produces the reportable
test score. Epochs stay at 3 in the deliverable, chosen from the full-run
validation curve rather than a 1-epoch proxy.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.approach_2_mbert.train import (
    DEFAULT_CONFIG_PATH,
    apply_mps_safety,
    build_model_and_tokenizer,
    limit_split,
    load_config,
    make_trainer,
    resolve_config,
    validate_config,
)
from src.common.config import (
    LABEL2ID,
    PROJECT_ROOT,
    RESULTS_DIR,
    ensure_dirs,
)
from src.common.logging_utils import get_logger
from src.common.seed import set_seed
from src.data_utils import normalization_from_config

LOGGER = get_logger("mbert.hparam")

SUMMARY_PATH = PROJECT_ROOT / "reports" / "analysis" / "mbert_hparam_search.json"
TRIAL_MODEL_ROOT = RESULTS_DIR / "models" / "mbert_hparam"

BASE_BATCH_SIZE = 16
BASE_MAX_LEN = 128
SHORTER_MAX_LEN = 96
SMALLER_BATCH_SIZE = 8
STAGE1_LRS = (2e-5, 3e-5, 5e-5)
STAGE1_EPOCHS = 3

# Reduced mode is a proxy for macOS/MPS runs: 4k rows, one epoch per trial.
# It ranks settings; only a full retrain produces reportable test metrics.
REDUCED_MAX_SAMPLES = 4000
REDUCED_EPOCHS = 1
EPOCHS_REFERENCE = 3
REFERENCE_LR = 3e-5


def trial_name(lr: float, epochs: int, batch_size: int, max_len: int) -> str:
    """Stable, readable id, e.g. ``lr3e5_e3_bs16_len128``."""
    rate = f"{lr:.0e}".replace("e-0", "e").replace("e+0", "e")
    return f"lr{rate}_e{epochs}_bs{batch_size}_len{max_len}"


def stage1_grid() -> list[dict[str, Any]]:
    return [
        {
            "stage": 1,
            "name": trial_name(lr, STAGE1_EPOCHS, BASE_BATCH_SIZE, BASE_MAX_LEN),
            "lr": lr,
            "epochs": STAGE1_EPOCHS,
            "batch_size": BASE_BATCH_SIZE,
            "max_len": BASE_MAX_LEN,
            "note": "learning-rate sweep at the default schedule",
        }
        for lr in STAGE1_LRS
    ]


def reduced_stage1_grid() -> list[dict[str, Any]]:
    """One-epoch proxy learning-rate sweep on the reduced sample."""
    return [
        {
            "stage": 1,
            "name": trial_name(lr, REDUCED_EPOCHS, BASE_BATCH_SIZE, BASE_MAX_LEN),
            "lr": lr,
            "epochs": REDUCED_EPOCHS,
            "batch_size": BASE_BATCH_SIZE,
            "max_len": BASE_MAX_LEN,
            "note": "reduced proxy: 1-epoch lr sweep at effective batch 16",
        }
        for lr in STAGE1_LRS
    ]


def reduced_batch_trial(best: dict[str, Any]) -> dict[str, Any]:
    """Stage 2: compare effective batch 8 against the winning lr's batch 16."""
    return {
        "stage": 2,
        "name": trial_name(
            best["lr"], REDUCED_EPOCHS, SMALLER_BATCH_SIZE, int(best["max_len"])
        ),
        "lr": best["lr"],
        "epochs": REDUCED_EPOCHS,
        "batch_size": SMALLER_BATCH_SIZE,
        "max_len": int(best["max_len"]),
        "note": "reduced proxy: effective batch 8 vs 16",
    }


def reduced_len_trial(best: dict[str, Any]) -> dict[str, Any]:
    """Stage 3: compare max_len 96 against 128 at the best lr and batch."""
    return {
        "stage": 3,
        "name": trial_name(
            best["lr"], REDUCED_EPOCHS, int(best["batch_size"]), SHORTER_MAX_LEN
        ),
        "lr": best["lr"],
        "epochs": REDUCED_EPOCHS,
        "batch_size": int(best["batch_size"]),
        "max_len": SHORTER_MAX_LEN,
        "note": "reduced proxy: max_len 96 vs 128",
    }


def follow_up_trials(best: dict[str, Any]) -> list[dict[str, Any]]:
    """Stages 2-4: more epochs, then a smaller batch, then a shorter window."""
    longer_epochs = int(best["epochs"]) + 1
    return [
        {
            "stage": 2,
            "name": trial_name(best["lr"], longer_epochs, int(best["batch_size"]), int(best["max_len"])),
            "lr": best["lr"],
            "epochs": longer_epochs,
            "batch_size": int(best["batch_size"]),
            "max_len": int(best["max_len"]),
            "note": "one extra epoch at the winning learning rate",
        },
        {
            "stage": 3,
            "name": trial_name(best["lr"], longer_epochs, SMALLER_BATCH_SIZE, int(best["max_len"])),
            "lr": best["lr"],
            "epochs": longer_epochs,
            "batch_size": SMALLER_BATCH_SIZE,
            "max_len": int(best["max_len"]),
            "note": "smaller batch = more optimizer steps per epoch",
        },
        {
            "stage": 4,
            "name": trial_name(best["lr"], longer_epochs, SMALLER_BATCH_SIZE, SHORTER_MAX_LEN),
            "lr": best["lr"],
            "epochs": longer_epochs,
            "batch_size": SMALLER_BATCH_SIZE,
            "max_len": SHORTER_MAX_LEN,
            "note": "shorter context window to test the truncation trade-off",
        },
    ]


def build_run_config(
    base_config: dict[str, Any],
    trial: dict[str, Any],
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Overlay one grid point on the shipped config and re-validate it."""
    config = copy.deepcopy(base_config)
    config.update(
        {
            "lr": float(trial["lr"]),
            "epochs": int(trial["epochs"]),
            # The trial's batch_size is the *effective* batch. On MPS,
            # apply_mps_safety re-derives 4 x accumulation from it.
            "batch_size": int(trial["batch_size"]),
            "gradient_accumulation_steps": 1,
            "max_len": int(trial["max_len"]),
            "output_dir": str(TRIAL_MODEL_ROOT / trial["name"]),
            "max_train_samples": max_samples,
            "max_eval_samples": max_samples,
        }
    )
    validate_config(config)
    return config


def run_trial(
    config: dict[str, Any],
    tokenizer: Any,
    train_split: Any,
    validation_split: Any,
    normalizer: Any,
) -> dict[str, float]:
    """Train one trial with no checkpointing and score it on validation."""
    import torch

    from src.data_utils import make_token_classification_dataloader as make_loader

    config = apply_mps_safety(dict(config))
    # Re-seed per trial so every grid point sees the same initialization,
    # shuffle order and dropout masks; only the tuned knob differs.
    set_seed(int(config["seed"]))

    train_loader = make_loader(
        limit_split(train_split, config.get("max_train_samples"), "train"),
        tokenizer,
        batch_size=int(config["batch_size"]),
        max_len=int(config["max_len"]),
        shuffle=True,
        seed=int(config["seed"]),
        normalization=normalizer,
        label_all_subwords=bool(config["label_all_subwords"]),
    )
    eval_loader = make_loader(
        limit_split(validation_split, config.get("max_eval_samples"), "eval"),
        tokenizer,
        batch_size=int(config["eval_batch_size"]),
        max_len=int(config["max_len"]),
        shuffle=False,
        normalization=normalizer,
        label_all_subwords=bool(config["label_all_subwords"]),
    )

    model, _ = build_model_and_tokenizer(
        str(config["model_name"]), num_labels=len(LABEL2ID)
    )
    if config.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    trainer = make_trainer(
        model, config, train_loader, eval_loader, save_checkpoints=False
    )
    trainer.train()
    metrics = trainer.evaluate()

    del trainer, model, train_loader, eval_loader
    # Release the previous trial before the next one loads a fresh model.
    # Without this, MPS buffers pile up across trials and later trials slow
    # down or OOM even though each individual trial fits.
    import gc

    gc.collect()
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {key: float(value) for key, value in metrics.items() if isinstance(value, (int, float))}


def _is_default_best(best: dict[str, Any]) -> bool:
    return (
        abs(float(best["lr"]) - REFERENCE_LR) < 1e-12
        and int(best["batch_size"]) == BASE_BATCH_SIZE
        and int(best["max_len"]) == BASE_MAX_LEN
    )


def build_summary(
    results: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    *,
    mode: str = "full",
    max_samples: int | None = None,
    epochs_note: str | None = None,
) -> dict[str, Any]:
    completed = [row for row in results if "f1" in row]
    best = max(completed, key=lambda row: row["f1"]) if completed else None
    reduced = mode == "reduced"

    if epochs_note is None and reduced:
        epochs_note = (
            "Epochs are fixed at 3 for the deliverable. The full run's validation "
            "curve (F1 0.842 → 0.871 → 0.884 over epochs 1–3) was used instead of "
            "a 4th-epoch proxy, which a 1-epoch proxy cannot represent."
        )

    if best is None:
        next_step = None
    elif _is_default_best(best):
        next_step = (
            "No non-default knob won: keep configs/mbert.yaml as shipped "
            "(lr=3e-05, epochs=3, effective batch 16, max_len 128) and reuse the "
            "existing full-run artifacts; no retrain."
        )
    elif reduced:
        next_step = (
            "write lr={lr}, epochs={epochs}, batch_size={batch_size}, "
            "gradient_accumulation_steps=1, max_len={max_len} into "
            "configs/mbert.yaml, then retrain once with `make train MODEL=mbert` "
            "and regenerate predictions/metrics"
        ).format(**{**best, "epochs": EPOCHS_REFERENCE})
    else:
        next_step = (
            "write lr={lr}, epochs={epochs}, batch_size={batch_size}, "
            "max_len={max_len} into configs/mbert.yaml, then retrain once with "
            "`make train MODEL=mbert`"
        ).format(**best)

    return {
        "model": "mbert",
        "approach": "multilingual_transformer",
        "owner": "member_2",
        "mode": mode,
        "max_samples": max_samples,
        "selection_split": "validation",
        "grid_note": (
            "Reduced 1-epoch proxy on {samples:,} train/validation rows; lr, "
            "effective batch and max_len are varied (stages 1–3) and epochs are "
            "fixed at 3 from the full-run curve; the test split is never used for "
            "selection".format(samples=max_samples or REDUCED_MAX_SAMPLES)
            if reduced
            else (
                "lr, epochs, batch_size and max_len are searched in four stages; "
                "the test split is never used for selection"
            )
        ),
        "epochs_note": epochs_note,
        "results": results,
        "failures": failures,
        "best": best,
        "best_is_default": bool(best is not None and _is_default_best(best)),
        "next_step": next_step,
    }


def render_markdown(summary: dict[str, Any]) -> str:
    reduced = summary.get("mode") == "reduced"
    lines = [
        "# mBERT — Hyperparameter Search (issue 4.3)",
        "",
        "**Owner:** Member 2 · **Selection split:** validation F1 (test is untouched "
        "until issue 4.4)",
        "",
    ]
    if reduced:
        samples = summary.get("max_samples") or REDUCED_MAX_SAMPLES
        lines += [
            f"**Mode:** reduced 1-epoch proxy on {samples:,} train / {samples:,} "
            "validation rows. Proxy scores rank settings; they are not directly "
            "comparable to the full-split numbers in the Phase 1 report.",
            "",
            "The proxy varies learning rate (stage 1), effective batch (stage 2) and "
            "`max_len` (stage 3). Batch 16 is run as 4 × 4 accumulation on Apple MPS "
            "and batch 8 as 4 × 2, so the requested *effective* batch is preserved. "
            "Everything else (warmup, weight decay, seed, normalization, checkpoint, "
            "`epochs=3` in the deliverable) is fixed.",
        ]
    else:
        lines += [
            "All four knobs named in issue 4.3 are varied in four stages: learning rate, "
            "epochs, batch size and `max_len`. Everything else (warmup, weight decay, "
            "seed, normalization, checkpoint) is fixed so the comparison isolates the "
            "tuned knobs.",
        ]
    lines += [
        "",
        "| Stage | Run | LR | Epochs | Batch | Max len | Precision | Recall | F1 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for row in summary["results"]:
        if "f1" not in row:
            continue
        lines.append(
            "| {stage} | `{name}` | {lr:g} | {epochs} | {batch_size} | {max_len} | "
            "{precision:.4f} | {recall:.4f} | **{f1:.4f}** |".format(**row)
        )
    for row in summary["failures"]:
        lines.append(
            "| {stage} | `{name}` | {lr:g} | {epochs} | {batch_size} | {max_len} | — | — | {error} |".format(
                **row
            )
        )
    best = summary["best"]
    if best:
        lines += [
            "",
            f"**Best proxy:** `{best['name']}` with validation F1 **{best['f1']:.4f}** "
            f"(precision {best['precision']:.4f}, recall {best['recall']:.4f}).",
        ]
    if summary.get("epochs_note"):
        lines += ["", f"**Epochs:** {summary['epochs_note']}"]
    if reduced:
        lines += [
            "",
            f"**Limitations:** the proxy uses {samples:,} rows and one epoch per "
            "trial, so differences below ~0.005 F1 should be treated as noise. A "
            "non-default winner is only accepted after a full retrain reproduces "
            "the gain on the full validation split.",
        ]
    if best:
        if summary.get("best_is_default"):
            lines += [
                "",
                "**Decision:** the shipped default (lr 3e-5, effective batch 16, "
                "`max_len` 128) wins; keep `configs/mbert.yaml` unchanged and reuse "
                "the existing full-run artifacts. No retrain.",
            ]
        else:
            lines += [
                "",
                "**Decision:** a non-default setting wins; copy the winning lr / "
                "effective batch / `max_len` into `configs/mbert.yaml` (keep "
                "`epochs=3`), retrain once, and regenerate predictions/metrics. The "
                "test score from that retrain is the reportable number.",
            ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    parser.add_argument(
        "--reduced",
        action="store_true",
        help=(
            "reduced 1-epoch proxy on 4,000 rows (lr, effective batch, max_len); "
            "ranks settings but is not directly reportable"
        ),
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="cap train and validation rows per trial (smoke test; not reportable)",
    )
    arguments = parser.parse_args(argv)

    base_config = resolve_config({}, load_config(arguments.config))
    validate_config(base_config)

    mode = "reduced" if arguments.reduced else "full"
    max_samples = arguments.max_samples
    if arguments.reduced and max_samples is None:
        max_samples = REDUCED_MAX_SAMPLES

    if arguments.dry_run:
        if arguments.reduced:
            for trial in reduced_stage1_grid():
                print(f"# stage {trial['stage']}: {trial['name']} — {trial['note']}")
            print("# stage 2: winning lr at effective batch 8 (max_len 128)")
            print("# stage 3: winning lr + batch at max_len 96")
            print(
                f"# protocol: {max_samples:,} train / {max_samples:,} validation rows, "
                f"{REDUCED_EPOCHS} epoch per trial; deliverable epochs={EPOCHS_REFERENCE}"
            )
        else:
            for trial in stage1_grid():
                print(f"# stage {trial['stage']}: {trial['name']} — {trial['note']}")
            print("# stage 2: best lr with one extra epoch")
            print("# stage 3: best lr+epochs with batch 8")
            print("# stage 4: best lr+epochs+batch with max_len 96")
        return 0

    ensure_dirs()
    TRIAL_MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    if arguments.reduced:
        LOGGER.warning(
            "REDUCED PROXY: %d train / %d validation rows, %d epoch per trial "
            "(ranks settings; not directly reportable)",
            max_samples,
            max_samples,
            REDUCED_EPOCHS,
        )
    elif arguments.max_samples:
        LOGGER.warning(
            "SMOKE TEST: %d train / %d validation rows per trial (not reportable)",
            arguments.max_samples,
            arguments.max_samples,
        )

    from data.load_data import load_arabic_wikiann

    LOGGER.info("Loading WikiANN ar through the canonical loader")
    dataset = load_arabic_wikiann(cache_dir=base_config.get("cache_dir"))
    train_split, validation_split = dataset["train"], dataset["validation"]

    set_seed(int(base_config["seed"]))
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(base_config["model_name"]), use_fast=True
    )
    normalizer = normalization_from_config(base_config.get("normalization"))

    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    def summary() -> dict[str, Any]:
        return build_summary(
            results, failures, mode=mode, max_samples=max_samples
        )

    def persist() -> None:
        current = summary()
        SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
        SUMMARY_PATH.write_text(
            json.dumps(current, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        SUMMARY_PATH.with_suffix(".md").write_text(
            render_markdown(current), encoding="utf-8"
        )

    def execute(trials: list[dict[str, Any]]) -> None:
        for trial in trials:
            LOGGER.info(
                "Trial %s (stage %s): lr=%s epochs=%s batch=%s max_len=%s",
                trial["name"], trial["stage"], trial["lr"], trial["epochs"],
                trial["batch_size"], trial["max_len"],
            )
            config = build_run_config(base_config, trial, max_samples)
            started = time.time()
            try:
                metrics = run_trial(
                    config, tokenizer, train_split, validation_split, normalizer
                )
            except Exception as error:  # one OOM must not throw away the whole search
                LOGGER.warning("Trial %s failed: %s", trial["name"], error)
                failures.append({**trial, "error": f"{type(error).__name__}: {error}"})
                persist()
                continue
            row = {
                **{key: trial[key] for key in ("stage", "name", "lr", "epochs", "batch_size", "max_len", "note")},
                "precision": metrics.get("eval_precision", 0.0),
                "recall": metrics.get("eval_recall", 0.0),
                "f1": metrics.get("eval_f1", 0.0),
                "loss": metrics.get("eval_loss", 0.0),
                "per_entity": {
                    label: metrics.get(f"eval_{label}_f1", 0.0)
                    for label in ("PER", "ORG", "LOC")
                },
                "seconds": round(time.time() - started, 1),
            }
            results.append(row)
            LOGGER.info("Trial %s: validation F1 %.4f", trial["name"], row["f1"])
            persist()

    if arguments.reduced:
        execute(reduced_stage1_grid())
        stage1_rows = [row for row in results if row.get("stage") == 1 and "f1" in row]
        if not stage1_rows:
            LOGGER.error("No proxy trial completed; see failures in %s", SUMMARY_PATH)
            persist()
            return 1
        stage1_best = max(stage1_rows, key=lambda row: row["f1"])
        execute([reduced_batch_trial(stage1_best)])
        batch_rows = [row for row in results if row.get("stage") == 2 and "f1" in row]
        current_best = max(
            [stage1_best, *batch_rows], key=lambda row: row["f1"]
        )
        execute([reduced_len_trial(current_best)])
    else:
        execute(stage1_grid())
        completed = [row for row in results if "f1" in row]
        if not completed:
            LOGGER.error("No trial completed; see failures in %s", SUMMARY_PATH)
            persist()
            return 1
        stage1_best = max(completed, key=lambda row: row["f1"])
        execute(follow_up_trials(stage1_best))

    persist()
    LOGGER.info("Wrote %s", SUMMARY_PATH)
    print(json.dumps(summary()["best"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
