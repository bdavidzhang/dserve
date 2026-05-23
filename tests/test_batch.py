from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from dserve.serving.batch import Batcher


class SingleRankGroup:
    def rank(self) -> int:
        return 0

    def size(self) -> int:
        return 1


async def collect_tokens(stream: AsyncIterator[int]) -> list[int]:
    return [token async for token in stream]


def sequence_step(tokens: list[int]):
    remaining = list(tokens)

    def step_fn(sharded, next_token, kv_caches, group):
        return remaining.pop(0)

    return step_fn


@pytest.mark.asyncio
async def test_submit_sequence_stops_on_eos() -> None:
    batcher = Batcher(None, SingleRankGroup(), step_fn=sequence_step([10, 11, 12, 13, 42]))

    tokens = await collect_tokens(
        batcher.submit([1, 2, 3], max_tokens=5, eos_token_id=42)
    )

    assert tokens == [10, 11, 12, 13, 42]
    assert batcher.active == []
    assert len(batcher.completed) == 1
    assert batcher.completed[0].finish_reason == "stop"
    assert batcher.completed[0].out_queue.empty()


@pytest.mark.asyncio
async def test_submit_concurrent_sequences_keep_order_per_request() -> None:
    def step_fn(sharded, next_token, kv_caches, group):
        assert next_token is not None
        return next_token + 100

    batcher = Batcher(None, SingleRankGroup(), step_fn=step_fn)

    results = await asyncio_gather(
        collect_tokens(batcher.submit([1], max_tokens=3, eos_token_id=None)),
        collect_tokens(batcher.submit([2], max_tokens=3, eos_token_id=None)),
        collect_tokens(batcher.submit([3], max_tokens=3, eos_token_id=None)),
        collect_tokens(batcher.submit([4], max_tokens=3, eos_token_id=None)),
    )

    assert results == [
        [101, 201, 301],
        [102, 202, 302],
        [103, 203, 303],
        [104, 204, 304],
    ]
    assert batcher.active == []
    assert [seq.finish_reason for seq in batcher.completed] == ["length"] * 4


@pytest.mark.asyncio
async def test_max_tokens_termination_without_eos() -> None:
    batcher = Batcher(None, SingleRankGroup(), step_fn=lambda *_: 99)

    tokens = await collect_tokens(batcher.submit([1], max_tokens=3, eos_token_id=42))

    assert tokens == [99, 99, 99]
    assert batcher.active == []
    assert batcher.completed[0].finish_reason == "length"


@pytest.mark.asyncio
async def test_done_sequences_are_removed_from_active() -> None:
    batcher = Batcher(None, SingleRankGroup(), step_fn=sequence_step([7]))

    tokens = await collect_tokens(batcher.submit([1], max_tokens=1, eos_token_id=None))

    assert tokens == [7]
    assert batcher.active == []
    assert batcher.completed[0].done is True


@pytest.mark.asyncio
async def test_injected_prefill_can_emit_first_token() -> None:
    def prefill_fn(sharded, prompt_tokens, kv_caches, group):
        return "prefill-logits"

    batcher = Batcher(
        None,
        SingleRankGroup(),
        step_fn=lambda *_: 11,
        prefill_fn=prefill_fn,
        make_kv_caches_fn=lambda _: ["cache"],
        sample_fn=lambda logits: 10,
    )

    tokens = await collect_tokens(batcher.submit([1, 2], max_tokens=3, eos_token_id=None))

    assert tokens == [10, 11, 11]
    assert batcher.completed[0].kv_caches == ["cache"]


@pytest.mark.integration
def test_batcher_single_request_two_rank_integration(tmp_path: Path, small_model_id: str) -> None:
    mlx_launch = shutil.which("mlx.launch")
    if mlx_launch is None:
        pytest.skip("mlx.launch is not on PATH")
    if not mlx_runtime_available():
        pytest.skip("MLX runtime is unavailable")

    config_path = write_batch_config(tmp_path / "cluster.toml")
    output_path = tmp_path / "tokens.json"
    entry_path = Path(__file__).with_name("_batch_entry.py")
    result = subprocess.run(
        [
            mlx_launch,
            "--python",
            sys.executable,
            "-n",
            "2",
            str(entry_path),
            str(config_path),
            small_model_id,
            "Say hello in three words.",
            "10",
            str(output_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(output_path.read_text(encoding="utf-8"))


async def asyncio_gather(*awaitables):
    import asyncio

    return await asyncio.gather(*awaitables)


def mlx_runtime_available() -> bool:
    result = subprocess.run(
        [sys.executable, "-c", "import mlx.nn"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return result.returncode == 0


def write_batch_config(path: Path) -> Path:
    path.write_text(
        """
backend = "ring"
interconnect = "lan"
model = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"

[parallel]

[serving]

[[peers]]
rank = 0
hostname = "localhost"
addr = "127.0.0.1"
port = 5555
role = "coordinator"
mem_gb = 64

[[peers]]
rank = 1
hostname = "localhost"
addr = "127.0.0.1"
port = 5556
mem_gb = 64
""",
        encoding="utf-8",
    )
    return path
