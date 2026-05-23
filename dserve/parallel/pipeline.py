"""Pipeline-parallel single-token forward pass."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache

from dserve.model.adapt import ShardedModel
from dserve.transport import next_rank, prev_rank, recv_activation, send_activation


def make_kv_caches(sharded: ShardedModel) -> list[KVCache]:
    """One KVCache per local layer. Initially empty."""

    return [KVCache() for _ in sharded.layers]


def pipeline_step_prefill(
    sharded: ShardedModel,
    prompt_tokens: list[int],
    kv_caches: list[KVCache],
    group,
) -> mx.array | None:
    """Run the prompt through the entire pipeline once."""

    rank = group.rank()

    if rank == 0:
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty on rank 0")

        prefix_tokens = prompt_tokens[:-1]
        final_tokens = prompt_tokens[-1:]
    else:
        prefix_tokens = None
        final_tokens = None

    _pipeline_prefill_pass(sharded, prefix_tokens, kv_caches, group, return_logits=False)
    return _pipeline_prefill_pass(sharded, final_tokens, kv_caches, group, return_logits=True)


def _pipeline_prefill_pass(
    sharded: ShardedModel,
    tokens: list[int] | None,
    kv_caches: list[KVCache],
    group,
    *,
    return_logits: bool,
) -> mx.array | None:
    rank = group.rank()
    size = group.size()

    if rank == 0:
        if tokens is None:
            raise ValueError("tokens must be provided on rank 0")
        if sharded.embed is None:
            raise RuntimeError("rank 0 requires an embedding module")

        seq_len = len(tokens)
        if seq_len == 0:
            if size > 1:
                _send_prefill_length(0, next_rank(rank, size), group)
            return None

        x = sharded.embed(mx.array([tokens], dtype=mx.int32))
        x = _run_layers(x, sharded, kv_caches)
        if not return_logits:
            _eval_kv_caches(kv_caches)

        if size == 1:
            if return_logits:
                return _project_logits(x, sharded)[:, -1, :]
            return None

        _send_prefill_length(seq_len, next_rank(rank, size), group)
        send_activation(x, next_rank(rank, size), group)
        if return_logits:
            return recv_activation(_logits_template(sharded), prev_rank(rank, size), group)
        return None

    seq_len = _recv_prefill_length(prev_rank(rank, size), group)
    if seq_len == 0:
        if rank != size - 1:
            _send_prefill_length(0, next_rank(rank, size), group)
        return None

    x = recv_activation(_activation_template(sharded, seq_len), prev_rank(rank, size), group)
    x = _run_layers(x, sharded, kv_caches)
    if not return_logits:
        _eval_kv_caches(kv_caches)

    if rank == size - 1:
        if return_logits:
            logits = _project_logits(x, sharded)[:, -1, :]
            send_activation(logits, next_rank(rank, size), group)
        return None

    _send_prefill_length(seq_len, next_rank(rank, size), group)
    send_activation(x, next_rank(rank, size), group)
    return None


def pipeline_step_decode(
    sharded: ShardedModel,
    next_token: int | None,
    kv_caches: list[KVCache],
    group,
) -> int | None:
    """Run one greedy decode step."""

    rank = group.rank()
    size = group.size()

    if rank == 0:
        if sharded.embed is None:
            raise RuntimeError("rank 0 requires an embedding module")
        if next_token is None:
            raise ValueError("next_token must be provided on rank 0")

        x = sharded.embed(mx.array([[next_token]], dtype=mx.int32))
        x = _run_layers(x, sharded, kv_caches)

        if size == 1:
            return _sample_token(_project_logits(x, sharded))

        send_activation(x, next_rank(rank, size), group)
        sampled = recv_activation(_sample_template(), prev_rank(rank, size), group)
        return int(sampled.item())

    x = recv_activation(_activation_template(sharded, 1), prev_rank(rank, size), group)
    x = _run_layers(x, sharded, kv_caches)

    if rank == size - 1:
        sampled = mx.array([_sample_token(_project_logits(x, sharded))], dtype=mx.int32)
        send_activation(sampled, next_rank(rank, size), group)
        return None

    send_activation(x, next_rank(rank, size), group)
    return None


def _run_layers(x: mx.array, sharded: ShardedModel, kv_caches: list[KVCache]) -> mx.array:
    if len(kv_caches) != len(sharded.layers):
        raise ValueError("kv_caches must have one entry per local layer")

    mask = create_attention_mask(x, kv_caches[0] if kv_caches else None)
    for layer, cache in zip(sharded.layers, kv_caches, strict=True):
        x = layer(x, mask=mask, cache=cache)
    return x


def _eval_kv_caches(kv_caches: list[KVCache]) -> None:
    if kv_caches:
        mx.eval([cache.state for cache in kv_caches])


def _project_logits(x: mx.array, sharded: ShardedModel) -> mx.array:
    if sharded.norm is None:
        raise RuntimeError("last rank requires a norm module")

    x = sharded.norm(x)
    if sharded.tied_lm_head:
        if sharded.embed is None:
            raise RuntimeError("tied lm head requires embed on the last rank")
        return sharded.embed.as_linear(x)

    if sharded.lm_head is None:
        raise RuntimeError("untied lm head requires lm_head on the last rank")
    return sharded.lm_head(x)


def _sample_token(logits: mx.array) -> int:
    sampled = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32)
    mx.eval(sampled)
    return int(sampled.item())


def _send_prefill_length(seq_len: int, dst: int, group) -> None:
    send_activation(mx.array([seq_len], dtype=mx.int32), dst, group)


def _recv_prefill_length(src: int, group) -> int:
    seq_len = recv_activation(mx.zeros((1,), dtype=mx.int32), src, group)
    return int(seq_len.item())


def _activation_template(sharded: ShardedModel, seq_len: int) -> mx.array:
    return mx.zeros((1, seq_len, _hidden_size(sharded)), dtype=_activation_dtype(sharded))


def _logits_template(sharded: ShardedModel) -> mx.array:
    return mx.zeros((1, _vocab_size(sharded)), dtype=_activation_dtype(sharded))


def _sample_template() -> mx.array:
    return mx.zeros((1,), dtype=mx.int32)


def _hidden_size(sharded: ShardedModel) -> int:
    hidden_size = getattr(sharded.config, "hidden_size", None)
    if hidden_size is None:
        raise NotImplementedError("expected sharded.config.hidden_size")
    return int(hidden_size)


def _vocab_size(sharded: ShardedModel) -> int:
    vocab_size = getattr(sharded.config, "vocab_size", None)
    if vocab_size is None:
        raise NotImplementedError("expected sharded.config.vocab_size")
    return int(vocab_size)


def _activation_dtype(sharded: ShardedModel) -> mx.Dtype:
    dtype = _dtype_from_config(getattr(sharded.config, "torch_dtype", None))
    if dtype is not None:
        return dtype

    for module in [sharded.embed, *sharded.layers, sharded.norm, sharded.lm_head]:
        dtype = _first_floating_parameter_dtype(module)
        if dtype is not None:
            return dtype

    return mx.float32


def _dtype_from_config(torch_dtype: Any) -> mx.Dtype | None:
    if torch_dtype is None:
        return None

    dtype_name = str(torch_dtype).lower()
    if "bfloat16" in dtype_name:
        return mx.bfloat16
    if "float16" in dtype_name or "float32" not in dtype_name and "half" in dtype_name:
        return mx.float16
    if "float32" in dtype_name or "float" in dtype_name:
        return mx.float32
    return None


def _first_floating_parameter_dtype(module) -> mx.Dtype | None:
    if module is None or not hasattr(module, "parameters"):
        return None

    return _first_floating_dtype(module.parameters())


def _first_floating_dtype(value) -> mx.Dtype | None:
    if hasattr(value, "dtype") and mx.issubdtype(value.dtype, mx.floating):
        return value.dtype
    if isinstance(value, dict):
        for item in value.values():
            dtype = _first_floating_dtype(item)
            if dtype is not None:
                return dtype
    elif isinstance(value, (list, tuple)):
        for item in value:
            dtype = _first_floating_dtype(item)
            if dtype is not None:
                return dtype
    return None
