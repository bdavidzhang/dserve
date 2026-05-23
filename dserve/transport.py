"""Thin send/recv wrappers over mlx.distributed."""

from __future__ import annotations

import os

import mlx.core as mx


def next_rank(rank: int, n: int) -> int:
    if n < 1:
        raise ValueError("n must be >= 1")
    return (rank + 1) % n


def prev_rank(rank: int, n: int) -> int:
    if n < 1:
        raise ValueError("n must be >= 1")
    return (rank - 1) % n


def send_activation(arr: mx.array, dst: int, group) -> None:
    """Backend-aware send."""

    rank = group.rank()
    size = group.size()
    if _backend() == "ring":
        assert dst == next_rank(rank, size), "ring backend can only send to next rank"

    mx.eval(arr)
    sent = mx.distributed.send(arr, dst, group=group)
    mx.eval(sent)


def recv_activation(template: mx.array, src: int, group) -> mx.array:
    """Backend-aware recv shaped like template."""

    rank = group.rank()
    size = group.size()
    if _backend() == "ring":
        assert src == prev_rank(rank, size), "ring backend can only recv from previous rank"

    received = mx.distributed.recv_like(template, src, group=group)
    mx.eval(received)
    return received


def _backend() -> str:
    return os.environ.get("MLX_BACKEND", "ring")
