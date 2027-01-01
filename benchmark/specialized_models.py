"""Lazy dispatch for models whose training contract is not a plain forecaster."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

from benchmark.training_events import TrainingCallback

SPECIALIZED_MODELS = {"stsprednet"}


def _load_module(model_name: str, phase: str) -> ModuleType:
    """The model's own ``train`` or ``evaluate`` module."""
    return import_module(f"benchmark.{model_name}.{phase}")


def train_specialized_chunk(
    model_name: str,
    config: dict[str, Any],
    chunk,
    data,
    output_directory: Path,
    checkpoint_directory: Path,
    callback: TrainingCallback | None = None,
) -> Path:
    module = _load_module(model_name, "train")
    if hasattr(module, "train_chunk"):
        return module.train_chunk(
            config, chunk, data, output_directory, checkpoint_directory,
            callback=callback,
        )

    split = data.splits[data.train_split]
    validation = data.splits.get(data.validation_split)
    module.train_one_model(
        config,
        split.model_input,
        split.segments,
        checkpoint_directory,
        output_directory,
        chunk.chunk_id,
        frequencies=data.frequencies,
        normalization=data.normalization,
        validation_data=None if validation is None else validation.model_input,
        validation_segments=() if validation is None else validation.segments,
        callback=callback,
    )
    return checkpoint_directory / f"{chunk.chunk_id}_{model_name}.pt"


def evaluate_specialized_chunk(
    model_name: str,
    config: dict[str, Any],
    chunk,
    bands,
    output_directory: Path,
    checkpoint_path: Path,
):
    module = _load_module(model_name, "evaluate")
    function = getattr(module, "evaluate_chunk", None)
    if function is None and model_name == "stsprednet":
        function = module.evaluate_csv_chunk
    if function is None:
        raise AttributeError(f"{model_name} has no callable integrated evaluator")
    return function(config, chunk, bands, output_directory, checkpoint_path)
