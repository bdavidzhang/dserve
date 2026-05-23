"""Wrap mlx.distributed init + healthcheck."""

from __future__ import annotations

import os

import mlx.core as mx

from dserve.config import ClusterConfig

_BACKEND_ENV = "MLX_BACKEND"
_active_backend: str | None = None


def init_cluster(config: ClusterConfig) -> "mx.distributed.Group":
    """Initialize mlx.distributed inside a process launched by mlx.launch."""

    global _active_backend
    backend = os.environ.get(_BACKEND_ENV) or config.backend
    group = mx.distributed.init(backend=backend)
    _active_backend = backend
    return group


def healthcheck(group: "mx.distributed.Group") -> None:
    """Verify all ranks are alive and can communicate."""

    rank_sum = mx.distributed.all_sum(mx.array(group.rank()), group=group)
    mx.eval(rank_sum)

    expected = group.size() * (group.size() - 1) // 2
    actual = int(rank_sum.item())
    if actual != expected:
        raise RuntimeError(f"healthcheck failed: expected rank sum {expected}, got {actual}")


def world_info(group: "mx.distributed.Group") -> dict[str, int | str]:
    """Return rank, world size, and backend for logging."""

    return {
        "rank": group.rank(),
        "size": group.size(),
        "backend": _active_backend or os.environ.get(_BACKEND_ENV, "unknown"),
    }
