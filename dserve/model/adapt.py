"""Adapt a fully loaded mlx-lm model into a per-rank sharded view."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn


@dataclass(slots=True)
class ShardedModel:
    """A view of a full mlx-lm model that holds only this rank's slice."""

    rank: int
    world_size: int
    layer_start: int
    layer_end: int
    layers: list[nn.Module]
    embed: nn.Embedding | None
    norm: nn.Module | None
    lm_head: nn.Module | None
    config: Any
    tokenizer: Any


def shard_model(
    full_model: nn.Module,
    tokenizer,
    rank: int,
    world_size: int,
    layer_range: tuple[int, int],
) -> ShardedModel:
    """Build a ShardedModel and release non-owned layer weights."""

    if world_size < 1:
        raise ValueError("world_size must be >= 1")
    if rank < 0 or rank >= world_size:
        raise ValueError("rank must satisfy 0 <= rank < world_size")

    layer_start, layer_end = layer_range
    layers = _layers(full_model)
    if layer_start < 0 or layer_end > len(layers) or layer_start >= layer_end:
        raise ValueError("layer_range must be a non-empty half-open range within model layers")

    owned_layers = list(layers[layer_start:layer_end])
    embed = full_model.model.embed_tokens if rank == 0 else None
    norm = full_model.model.norm if rank == world_size - 1 else None
    lm_head = full_model.lm_head if rank == world_size - 1 else None
    config = _config(full_model)

    for index in range(len(layers)):
        if index < layer_start or index >= layer_end:
            layers[index] = None

    if rank != 0:
        full_model.model.embed_tokens = None
    if rank != world_size - 1:
        full_model.model.norm = None
        full_model.lm_head = None

    gc.collect()
    mx.metal.clear_cache()

    return ShardedModel(
        rank=rank,
        world_size=world_size,
        layer_start=layer_start,
        layer_end=layer_end,
        layers=owned_layers,
        embed=embed,
        norm=norm,
        lm_head=lm_head,
        config=config,
        tokenizer=tokenizer,
    )


def _layers(full_model: nn.Module):
    try:
        return full_model.model.layers
    except AttributeError as exc:
        raise NotImplementedError(
            "expected an mlx-lm model with transformer layers at model.model.layers"
        ) from exc


def _config(full_model: nn.Module):
    if hasattr(full_model, "config"):
        return full_model.config
    if hasattr(full_model, "args"):
        return full_model.args
    raise NotImplementedError("expected an mlx-lm model with a config or args attribute")
