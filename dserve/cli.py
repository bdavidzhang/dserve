"""Top-level CLI: `dserve up | serve | down | status`.

Runtime model: `dserve up` runs on the coordinator Mac, writes the MLX
hostfile, then execs `mlx.launch`. `mlx.launch` SSHes to peers and starts
`dserve serve` on each rank. Peers must already have the project installed and
the Hugging Face model cached.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from dserve.config import load_config
from dserve.launcher import exec_mlx_launch, exec_single_rank, write_hostfile

if TYPE_CHECKING:
    from dserve.serving.api import Message

_LOG_LEVELS = ["debug", "info", "warning", "error"]


@click.group()
@click.option(
    "--log-level",
    type=click.Choice(_LOG_LEVELS),
    default="info",
    show_default=True,
)
def main(log_level: str) -> None:
    logging.basicConfig(level=getattr(logging, log_level.upper()))


@main.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def up(config_path: Path) -> None:
    """Launch the cluster via mlx.launch, or directly for single-peer configs."""

    config = load_config(config_path)
    entry = [str(_entry_script()), "serve", str(config_path)]
    if len(config.peers) == 1:
        exec_single_rank(entry)
        return
    hostfile = write_hostfile(config)
    exec_mlx_launch(config, hostfile, entry)


@main.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def serve(config_path: Path) -> None:
    """Process entry inside each mlx.launch rank."""

    asyncio.run(_serve_async(config_path))


async def _serve_async(config_path: str | Path) -> None:
    """Initialize this rank, load its shard, and run HTTP or worker serving."""

    import uvicorn

    from dserve.cluster import healthcheck, init_cluster, world_info
    from dserve.model.adapt import shard_model
    from dserve.model.loader import count_layers, load_full
    from dserve.serving.api import create_app
    from dserve.serving.batch import Batcher, worker_loop
    from dserve.shard_plan import plan_pipeline

    config = load_config(Path(config_path))

    group = init_cluster(config)
    healthcheck(group)
    info = world_info(group)
    click.echo(f"[rank {info['rank']}/{info['size']}] up on backend {info['backend']}")

    full, tokenizer = load_full(config.model)
    num_layers = count_layers(full)
    peers = sorted(config.peers, key=lambda peer: peer.rank)
    plan = plan_pipeline(num_layers, peers)
    layer_range = plan.layers_by_rank[group.rank()]
    sharded = shard_model(full, tokenizer, group.rank(), group.size(), layer_range)
    del full

    if group.rank() == 0:
        batcher = Batcher(sharded, group)

        async def streamer(req):
            prompt = _format_chat(req.messages, tokenizer)
            prompt_tokens = list(tokenizer.encode(prompt))
            async for token in batcher.submit(
                prompt_tokens,
                max_tokens=req.max_tokens,
                eos_token_id=_eos_token_id(tokenizer),
            ):
                yield tokenizer.decode([token])

        app = create_app(streamer=streamer, model_id=config.model)
        uvicorn_config = uvicorn.Config(
            app,
            host=config.serving.host,
            port=config.serving.port,
            log_level=_uvicorn_log_level(),
        )
        server = uvicorn.Server(uvicorn_config)
        await server.serve()
    else:
        await asyncio.to_thread(worker_loop, sharded, group)


@main.command()
@click.option("--host", default="localhost", show_default=True)
@click.option("--port", default=8000, type=int, show_default=True)
def status(host: str, port: int) -> None:
    """GET /healthz and report cluster reachability."""

    import httpx

    try:
        response = httpx.get(_health_url(host, port), timeout=2.0)
        response.raise_for_status()
        click.echo(f"OK: {response.json()}")
    except (httpx.HTTPError, ValueError) as exc:
        click.echo(f"DOWN: {exc}", err=True)
        sys.exit(1)


@main.command()
def down() -> None:
    """Best-effort SIGTERM for local dserve serve processes."""

    killed = _terminate_matching_processes(os.getpid())
    if killed:
        click.echo(f"Sent SIGTERM to {killed} process(es)")
    else:
        click.echo("No local dserve serve processes found")


def _format_chat(messages: list["Message"], tokenizer: Any | None = None) -> str:
    """Apply a tokenizer chat template, falling back to a role/content join."""

    rendered_messages = [_message_to_dict(message) for message in messages]
    template = getattr(tokenizer, "apply_chat_template", None)
    if callable(template):
        try:
            rendered = template(
                rendered_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except TypeError:
            rendered = template(rendered_messages, tokenize=False)
        return str(rendered)

    return "".join(
        f"{message['role']}: {message['content']}\n" for message in rendered_messages
    )


def _message_to_dict(message: Any) -> dict[str, str]:
    if hasattr(message, "model_dump"):
        data = message.model_dump()
        return {"role": str(data["role"]), "content": str(data["content"])}
    if isinstance(message, dict):
        return {"role": str(message["role"]), "content": str(message["content"])}
    return {"role": str(message.role), "content": str(message.content)}


def _eos_token_id(tokenizer: Any) -> int | None:
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is None and hasattr(tokenizer, "tokenizer"):
        eos_token_id = getattr(tokenizer.tokenizer, "eos_token_id", None)
    return int(eos_token_id) if eos_token_id is not None else None


def _entry_script() -> Path:
    return Path(__file__).with_name("__main__.py").resolve()


def _health_url(host: str, port: int) -> str:
    if host.startswith(("http://", "https://")):
        return f"{host.rstrip('/')}/healthz"
    return f"http://{host}:{port}/healthz"


def _terminate_matching_processes(current_pid: int) -> int:
    result = subprocess.run(
        ["ps", "-axo", "pid=,command="],
        check=False,
        capture_output=True,
        text=True,
    )
    killed = 0
    for line in result.stdout.splitlines():
        pid_text, _, command = line.strip().partition(" ")
        if not pid_text or not command:
            continue
        try:
            pid = int(pid_text)
        except ValueError:
            continue
        if pid == current_pid or not _is_dserve_serve_command(command):
            continue
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            continue
        except PermissionError as exc:
            click.echo(f"Permission denied terminating pid {pid}: {exc}", err=True)
            continue
        killed += 1
    return killed


def _is_dserve_serve_command(command: str) -> bool:
    normalized = f" {' '.join(command.split())} "
    if " serve " not in normalized:
        return False
    return (
        " dserve serve " in normalized
        or " dserve/__main__.py " in normalized
        or " dserve/cli.py " in normalized
        or "/dserve " in normalized
        or "/dserve/__main__.py " in normalized
        or "/dserve/cli.py " in normalized
    )


def _uvicorn_log_level() -> str:
    return logging.getLevelName(logging.getLogger().getEffectiveLevel()).lower()
