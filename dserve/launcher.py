"""Wrap `mlx.launch`."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Literal, NoReturn, overload

from dserve.config import ClusterConfig


def write_hostfile(config: ClusterConfig, path: Path | None = None) -> Path:
    """Write a hosts.json compatible with `mlx.launch --hostfile`."""

    hostfile = path or Path("/tmp/dserve-hosts.json")
    user = os.environ.get("USER", "user")
    hosts = [
        {"ssh": f"{user}@{peer.hostname}", "ips": [peer.addr]}
        for peer in sorted(config.peers, key=lambda peer: peer.rank)
    ]
    hostfile.write_text(json.dumps(hosts, indent=2) + "\n", encoding="utf-8")
    return hostfile


@overload
def exec_mlx_launch(
    config: ClusterConfig,
    hostfile: Path,
    entry_argv: list[str],
    *,
    dry_run: Literal[True],
) -> list[str]: ...


@overload
def exec_mlx_launch(
    config: ClusterConfig,
    hostfile: Path,
    entry_argv: list[str],
    *,
    dry_run: Literal[False] = False,
) -> NoReturn: ...


def exec_mlx_launch(
    config: ClusterConfig,
    hostfile: Path,
    entry_argv: list[str],
    *,
    dry_run: bool = False,
) -> list[str] | NoReturn:
    """Replace the current process with `mlx.launch`, or return argv for dry runs."""

    argv = [
        "mlx.launch",
        "--python",
        sys.executable,
        "--backend",
        config.backend,
        "--hostfile",
        str(hostfile),
    ]
    if config.backend == "jaccl":
        argv.extend(["--env", "MLX_METAL_FAST_SYNCH=1"])
    argv.extend(["--", *entry_argv])

    if dry_run:
        return argv

    os.execvp(argv[0], argv)
    raise RuntimeError("os.execvp returned unexpectedly")


@overload
def exec_single_rank(
    entry_argv: list[str],
    *,
    dry_run: Literal[True],
) -> list[str]: ...


@overload
def exec_single_rank(
    entry_argv: list[str],
    *,
    dry_run: Literal[False] = False,
) -> NoReturn: ...


def exec_single_rank(
    entry_argv: list[str],
    *,
    dry_run: bool = False,
) -> list[str] | NoReturn:
    """Replace the current process with `python <entry_argv...>`, bypassing mlx.launch.

    Used when the cluster has exactly one peer so we don't SSH back to ourselves or
    write a hostfile. MLX_HOSTFILE is intentionally left unset so
    `mx.distributed.init(backend="ring")` falls back to a singleton group.
    """

    argv = [sys.executable, *entry_argv]

    if dry_run:
        return argv

    os.execvp(argv[0], argv)
    raise RuntimeError("os.execvp returned unexpectedly")
