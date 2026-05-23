"""Wrap mlx_lm.load: model + tokenizer + config."""

from __future__ import annotations

import mlx.nn as nn
from mlx_lm import load
from mlx_lm.tokenizer_utils import TokenizerWrapper


def load_full(model_id: str) -> tuple[nn.Module, TokenizerWrapper]:
    """Load model + tokenizer from HF or the local cache via mlx-lm."""

    return load(model_id)


def count_layers(model: nn.Module) -> int:
    """Return the number of transformer blocks in an mlx-lm model."""

    try:
        layers = model.model.layers
    except AttributeError as exc:
        raise NotImplementedError(
            "expected an mlx-lm model with transformer layers at model.model.layers"
        ) from exc

    try:
        layer_count = len(layers)
    except TypeError as exc:
        raise NotImplementedError("expected model.model.layers to be a sized sequence") from exc

    if layer_count == 0:
        raise NotImplementedError("expected model.model.layers to contain at least one layer")

    return layer_count
