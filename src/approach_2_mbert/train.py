"""Member 2 — mBERT training CLI (Epic 4, issues 4.1 and 4.2).

Usage:
    python src/approach_2_mbert/train.py --config configs/mbert.yaml

Fine-tunes `bert-base-multilingual-cased` with a token-classification head over
the canonical Arabic WikiANN data. All shared behaviour lives in
`data/load_data.py`, `src/data_utils.py` and `src/evaluate.py`; this module only
wires them together, as required by ROADMAP.md §2.1.

Heavy ML imports are intentionally inside functions so this module can be
imported by offline unit tests without torch/transformers installed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

# PyTorch's default MPS ceiling (~9 GiB on a 16 GB Mac) is too tight for mBERT
# plus AdamW states. Raise it modestly; the MPS allocator's driver memory peaks
# near 8.5 GiB during a long run with the small batch sizes below.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.9")

if __package__ in (None, ""):  # allow `python src/approach_2_mbert/train.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.load_data import load_arabic_wikiann
from src.common.config import (
    APPROACHES,
    DEFAULT_SEED,
    ID2LABEL,
    LABEL2ID,
    PROJECT_ROOT,
    ensure_dirs,
)
from src.common.logging_utils import get_logger
from src.common.seed import set_seed
from src.data_utils import (
    make_token_classification_dataloader,
    normalization_from_config,
)
from src.evaluate import compute_metrics as seqeval_metrics

LOGGER = get_logger("mbert.train")
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "mbert.yaml"

# Used only when a key is absent from the YAML. Config is the source of truth.
DEFAULTS: dict[str, Any] = {
    "model_name": "bert-base-multilingual-cased",
    "epochs": 3,
    "batch_size": 16,
    "eval_batch_size": 32,
    "gradient_accumulation_steps": 1,
    "lr": 3e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "max_len": 128,
    "seed": DEFAULT_SEED,
    "bf16": False,
    "fp16": False,
    "gradient_checkpointing": False,
    "label_all_subwords": False,
    "output_dir": "results/models/mbert",
    "max_train_samples": None,
    "max_eval_samples": None,
}

# Metadata keys are required in the YAML; everything else has a DEFAULTS entry.
METADATA_KEYS = ("model", "approach", "owner")
CONFIG_KEYS = frozenset(DEFAULTS) | {"cache_dir", "normalization", *METADATA_KEYS}

CLI_OVERRIDABLE = (
    "output_dir",
    "seed",
    "epochs",
    "batch_size",
    "eval_batch_size",
    "gradient_accumulation_steps",
    "lr",
    "max_len",
    "model_name",
    "bf16",
    "fp16",
    "gradient_checkpointing",
    "max_train_samples",
    "max_eval_samples",
)


def build_parser() -> argparse.ArgumentParser:
    """Canonical CLI from ROADMAP.md §2.4, plus a few convenience flags."""
    parser = argparse.ArgumentParser(description="Fine-tune mBERT for Arabic NER")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max_len", type=int, default=None)
    parser.add_argument("--model_name", default=None)
    parser.add_argument("--bf16", action="store_true", default=None)
    parser.add_argument("--fp16", action="store_true", default=None)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=None)
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help="Smoke-test only: use the first N training sequences",
    )
    parser.add_argument(
        "--max_eval_samples",
        type=int,
        default=None,
        help="Smoke-test only: use the first N validation sequences",
    )
    return parser


def limit_split(split: Any, limit: int | None, name: str) -> Any:
    """Take the first `limit` rows of a HF split; None means no limiting."""
    if limit is None:
        return split
    if limit <= 0:
        raise ValueError(f"--max_{name}_samples must be positive, got {limit}")
    if limit > len(split):
        raise ValueError(f"--max_{name}_samples={limit} exceeds split size {len(split)}")
    return split.select(range(limit))


def load_config(path: str | Path) -> dict[str, Any]:
    """Load the YAML config lazily (yaml is a listed dependency)."""
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def resolve_config(
    cli_values: Mapping[str, Any], file_values: Mapping[str, Any]
) -> dict[str, Any]:
    """Merge DEFAULTS <- YAML <- explicitly passed CLI flags."""
    resolved = dict(DEFAULTS)
    resolved.update(file_values)
    for key in CLI_OVERRIDABLE:
        value = cli_values.get(key)
        if value is not None:
            resolved[key] = value
    return resolved


# On Apple MPS the allocatable pool is small (e.g. ~9 GiB on a 16 GB Mac) and
# the allocator fragments across steps; a 178M-parameter model at batch 16 /
# max_len 128 overruns it. We trade batch for gradient accumulation so the
# effective batch stays close to what was requested while fitting in memory.
MPS_MAX_BATCH_SIZE = 4
MPS_MAX_EVAL_BATCH_SIZE = 8


def _is_mps_available() -> bool:
    try:
        import torch
    except ImportError:  # offline tests / data-only environment
        return False
    return bool(
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    )


def apply_mps_safety(config: dict[str, Any]) -> dict[str, Any]:
    """Downshift batch size on Apple MPS so the run fits in memory.

    This keeps the effective batch (batch_size * accumulation) near the
    requested value, so the optimization schedule stays comparable. On non-MPS
    machines the config is returned untouched.
    """
    if not _is_mps_available():
        return config

    effective_batch = int(config["batch_size"]) * int(
        config.get("gradient_accumulation_steps", 1)
    )
    if int(config["batch_size"]) > MPS_MAX_BATCH_SIZE:
        config["batch_size"] = MPS_MAX_BATCH_SIZE
        config["gradient_accumulation_steps"] = max(
            1, (effective_batch + MPS_MAX_BATCH_SIZE - 1) // MPS_MAX_BATCH_SIZE
        )
        LOGGER.warning(
            "Apple MPS detected: batch_size capped at %d and accumulation set to "
            "%d (requested effective batch was %d; avoiding MPS out-of-memory)",
            MPS_MAX_BATCH_SIZE,
            config["gradient_accumulation_steps"],
            effective_batch,
        )
    if int(config.get("eval_batch_size", 32)) > MPS_MAX_EVAL_BATCH_SIZE:
        config["eval_batch_size"] = MPS_MAX_EVAL_BATCH_SIZE
        LOGGER.warning(
            "Apple MPS detected: eval_batch_size capped at %d",
            MPS_MAX_EVAL_BATCH_SIZE,
        )
    # Gradient checkpointing leaks cached buffers on MPS and made a full run
    # OOM after ~100 steps; batch 4 fits without it and trains ~30% faster.
    if config.get("gradient_checkpointing"):
        config["gradient_checkpointing"] = False
        LOGGER.warning(
            "Apple MPS detected: disabling gradient checkpointing (leaks memory)"
        )
    return config


def validate_config(config: Mapping[str, Any]) -> None:
    """Fail fast on typos or impossible values, before any download starts.

    The YAML is hand-edited, so a silent typo (e.g. `epochs: 0` or
    `learning_rate:`) would otherwise waste a full run.
    """
    unknown = sorted(set(config) - CONFIG_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown config key(s): {', '.join(unknown)}. "
            f"Known keys: {', '.join(sorted(CONFIG_KEYS))}"
        )

    for key in METADATA_KEYS:
        if key not in config:
            raise ValueError(f"configs/mbert.yaml must define `{key}`")
    if config["model"] != "mbert":
        raise ValueError(f"model must be 'mbert', got {config['model']!r}")
    if config["approach"] != APPROACHES["mbert"]:
        raise ValueError(
            f"approach must be {APPROACHES['mbert']!r}, got {config['approach']!r}"
        )
    if config["owner"] != "member_2":
        raise ValueError(f"owner must be 'member_2', got {config['owner']!r}")

    for key in (
        "epochs",
        "batch_size",
        "eval_batch_size",
        "gradient_accumulation_steps",
        "max_len",
    ):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer, got {value!r}")
    seed = config["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    if config["max_len"] > 512:
        raise ValueError(f"max_len must be <= 512, got {config['max_len']}")

    for key in ("lr", "weight_decay"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a number, got {value!r}")
        if key == "lr" and value <= 0:
            raise ValueError(f"lr must be > 0, got {value}")
        if key == "weight_decay" and value < 0:
            raise ValueError(f"weight_decay must be >= 0, got {value}")

    if not 0 <= float(config["warmup_ratio"]) < 1:
        raise ValueError(
            f"warmup_ratio must be in [0, 1), got {config['warmup_ratio']}"
        )
    if config["bf16"] and config["fp16"]:
        raise ValueError("bf16 and fp16 cannot both be enabled")
    if "normalization" in config and not isinstance(config["normalization"], dict):
        raise ValueError("normalization must be a mapping of toggles")
    for key in ("max_train_samples", "max_eval_samples"):
        value = config.get(key)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise ValueError(f"{key} must be a positive integer or null, got {value!r}")


def build_model_and_tokenizer(model_name: str, num_labels: int) -> tuple[Any, Any]:
    """Load mBERT with a tag head whose labels are the canonical LABELS."""
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError(
            "A fast tokenizer is required: word_ids() is needed for subword alignment"
        )
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label={int(key): value for key, value in ID2LABEL.items()},
        label2id=dict(LABEL2ID),
    )
    return model, tokenizer


def compute_metrics_fn(eval_prediction: Any) -> dict[str, float]:
    """Trainer-facing model-selection metric (final metrics come from evaluate.py).

    Trainer does not hand us word_ids, so this scores the surviving non-ignored
    subword positions. It is used only to pick the best checkpoint; the reported
    numbers are produced word-by-word by predict.py + evaluate.py.
    """
    import numpy as np

    predictions = eval_prediction.predictions
    logits = predictions[0] if isinstance(predictions, tuple) else predictions
    predicted_ids = np.argmax(logits, axis=-1)
    label_ids = eval_prediction.label_ids

    predicted_tags: list[list[str]] = []
    gold_tags: list[list[str]] = []
    for predicted_sequence, label_sequence in zip(predicted_ids, label_ids):
        predicted_sequence_tags: list[str] = []
        gold_sequence_tags: list[str] = []
        for predicted_id, label_id in zip(predicted_sequence, label_sequence):
            label_id = int(label_id)
            if label_id == -100:  # IGNORE_INDEX: padding or continuation subword
                continue
            predicted_sequence_tags.append(ID2LABEL.get(int(predicted_id), "O"))
            gold_sequence_tags.append(ID2LABEL.get(label_id, "O"))
        if predicted_sequence_tags:
            predicted_tags.append(predicted_sequence_tags)
            gold_tags.append(gold_sequence_tags)

    if not predicted_tags:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    scores = seqeval_metrics(predicted_tags, gold_tags)
    flat = {
        "precision": scores["precision"],
        "recall": scores["recall"],
        "f1": scores["f1"],
    }
    for entity, values in scores["per_entity"].items():
        flat[f"{entity}_f1"] = values["f1"]
    return flat


def make_trainer(
    model: Any,
    config: Mapping[str, Any],
    train_loader: Any,
    eval_loader: Any,
    *,
    save_checkpoints: bool = True,
) -> Any:
    """Create a Hugging Face Trainer with reproducible, comparable settings.

    ``save_checkpoints=False`` is used by ``hparam_search.py``: a trial only needs
    its validation score, so writing half a gigabyte of weights per grid point
    would just waste disk and time.
    """
    import inspect
    import math

    import torch
    from transformers import Trainer, TrainingArguments

    is_mps = _is_mps_available()
    precision = "bf16" if config["bf16"] else ("fp16" if config["fp16"] else "no")
    arguments = {
        "output_dir": str(config["output_dir"]),
        "num_train_epochs": int(config["epochs"]),
        "per_device_train_batch_size": int(config["batch_size"]),
        "per_device_eval_batch_size": int(config["eval_batch_size"]),
        "gradient_accumulation_steps": int(config["gradient_accumulation_steps"]),
        "learning_rate": float(config["lr"]),
        "weight_decay": float(config["weight_decay"]),
        "optim": "adamw_torch",  # works on CPU and GPU across versions
        # clip_grad_norm_ is numerically broken on MPS (it intermittently
        # returns NaN and corrupts the weights); 0 disables clipping.
        "max_grad_norm": 0.0 if is_mps else 1.0,
        "logging_steps": 50,
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_pin_memory": not is_mps,
        "seed": int(config["seed"]),
        "bf16": precision == "bf16",
        "fp16": precision == "fp16",
    }
    if save_checkpoints:
        arguments.update(
            {
                "save_strategy": "epoch",
                "save_total_limit": 2,
                "load_best_model_at_end": True,
                "metric_for_best_model": "eval_f1",
                "greater_is_better": True,
            }
        )
    else:
        arguments["save_strategy"] = "no"
    # transformers 5.x replaced warmup_ratio with warmup_steps; translate the
    # ratio into steps so configs/mbert.yaml stays compatible with both.
    parameters = inspect.signature(TrainingArguments.__init__).parameters
    if "warmup_ratio" in parameters:
        arguments["warmup_ratio"] = float(config["warmup_ratio"])
    elif "warmup_steps" in parameters:
        total_steps = max(
            1,
            math.ceil(
                len(train_loader)
                * int(config["epochs"])
                / int(config["gradient_accumulation_steps"])
            ),
        )
        arguments["warmup_steps"] = int(
            round(float(config["warmup_ratio"]) * total_steps)
        )
    try:  # transformers >= 4.46 renamed evaluation_strategy -> eval_strategy
        training_args = TrainingArguments(eval_strategy="epoch", **arguments)
    except TypeError as error:
        if "eval_strategy" not in str(error):
            raise
        training_args = TrainingArguments(evaluation_strategy="epoch", **arguments)

    callbacks = None
    if is_mps:
        from transformers import TrainerCallback

        class _EmptyMpsCache(TrainerCallback):
            """Release cached MPS buffers periodically so memory does not creep.

            The MPS allocator keeps freed blocks cached; over hundreds of steps
            the pool fragments until the optimizer step runs out of memory.
            """

            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step % 20 == 0:
                    torch.mps.empty_cache()
                return control

        callbacks = [_EmptyMpsCache()]

    return Trainer(
        model=model,
        args=training_args,
        train_dataset=train_loader.dataset,
        eval_dataset=eval_loader.dataset,
        data_collator=train_loader.collate_fn,
        compute_metrics=compute_metrics_fn,
        callbacks=callbacks,
    )


def main(argv: Sequence[str] | None = None) -> None:
    arguments = build_parser().parse_args(argv)
    file_config = load_config(arguments.config)
    config = resolve_config(vars(arguments), file_config)
    validate_config(config)
    config = apply_mps_safety(config)
    set_seed(int(config["seed"]))
    ensure_dirs()

    LOGGER.info("Loading WikiANN ar through the canonical loader")
    dataset = load_arabic_wikiann(cache_dir=config.get("cache_dir"))
    train_split = limit_split(dataset["train"], config.get("max_train_samples"), "train")
    validation_split = limit_split(
        dataset["validation"], config.get("max_eval_samples"), "eval"
    )
    if config.get("max_train_samples") or config.get("max_eval_samples"):
        LOGGER.warning(
            "SMOKE TEST: train=%d validation=%d (not a reportable run)",
            len(train_split),
            len(validation_split),
        )
    LOGGER.info(
        "Fine-tuning %s: epochs=%s batch=%s x%s accum lr=%s max_len=%s",
        config["model_name"],
        config["epochs"],
        config["batch_size"],
        config["gradient_accumulation_steps"],
        config["lr"],
        config["max_len"],
    )

    model, tokenizer = build_model_and_tokenizer(
        str(config["model_name"]), num_labels=len(LABEL2ID)
    )
    if config.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    normalization = normalization_from_config(config.get("normalization"))
    train_loader = make_token_classification_dataloader(
        train_split,
        tokenizer,
        batch_size=int(config["batch_size"]),
        max_len=int(config["max_len"]),
        shuffle=True,
        seed=int(config["seed"]),
        normalization=normalization,
        label_all_subwords=bool(config["label_all_subwords"]),
    )
    eval_loader = make_token_classification_dataloader(
        validation_split,
        tokenizer,
        batch_size=int(config["eval_batch_size"]),
        max_len=int(config["max_len"]),
        shuffle=False,
        normalization=normalization,
        label_all_subwords=bool(config["label_all_subwords"]),
    )

    trainer = make_trainer(model, config, train_loader, eval_loader)
    trainer.train()

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    (output_dir / "resolved_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    LOGGER.info("Saved model + tokenizer to %s", output_dir)
    LOGGER.info(
        "Next: python src/approach_2_mbert/predict.py --model_dir %s "
        "--split test --out results/predictions/mbert_test.jsonl",
        output_dir,
    )


if __name__ == "__main__":
    main()
