from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from dserve.transport import next_rank, prev_rank


def import_pipeline_or_skip():
    try:
        from dserve.parallel import pipeline
    except RuntimeError as exc:
        if "No Metal device" in str(exc):
            pytest.skip(f"MLX runtime unavailable: {exc}")
        raise
    return pipeline


@pytest.mark.parametrize(
    ("rank", "size", "next_expected", "prev_expected"),
    [
        (0, 1, 0, 0),
        (0, 2, 1, 1),
        (1, 2, 0, 0),
        (0, 3, 1, 2),
        (1, 3, 2, 0),
        (2, 3, 0, 1),
    ],
)
def test_next_prev_rank(rank: int, size: int, next_expected: int, prev_expected: int) -> None:
    assert next_rank(rank, size) == next_expected
    assert prev_rank(rank, size) == prev_expected


@pytest.mark.parametrize("size", [0, -1])
def test_rank_helpers_reject_invalid_size(size: int) -> None:
    with pytest.raises(ValueError, match="n must be >= 1"):
        next_rank(0, size)
    with pytest.raises(ValueError, match="n must be >= 1"):
        prev_rank(0, size)


@pytest.mark.integration
def test_make_kv_caches_returns_one_cache_per_layer() -> None:
    pipeline = import_pipeline_or_skip()
    sharded = SimpleNamespace(layers=[object(), object(), object()])

    caches = pipeline.make_kv_caches(sharded)

    assert len(caches) == 3
    assert all(isinstance(cache, pipeline.KVCache) for cache in caches)
    assert [cache.offset for cache in caches] == [0, 0, 0]


@pytest.mark.integration
def test_kv_cache_grows_by_one_per_decode_step() -> None:
    pipeline = import_pipeline_or_skip()
    mx = pytest.importorskip("mlx.core")

    class SingleRankGroup:
        def rank(self) -> int:
            return 0

        def size(self) -> int:
            return 1

    class FakeEmbed:
        def __call__(self, tokens):
            return mx.zeros((tokens.shape[0], tokens.shape[1], 4), dtype=mx.float32)

    class FakeNorm:
        def __call__(self, x):
            return x

    class FakeHead:
        def __call__(self, x):
            return mx.array([[[0.0, 0.0, 0.0, 1.0, 0.0]]], dtype=mx.float32)

    class CacheBumpingLayer:
        def __call__(self, x, mask=None, cache=None):
            assert cache is not None
            cache.offset += x.shape[1]
            return x

    sharded = SimpleNamespace(
        rank=0,
        world_size=1,
        layer_start=0,
        layer_end=1,
        layers=[CacheBumpingLayer()],
        embed=FakeEmbed(),
        norm=FakeNorm(),
        lm_head=FakeHead(),
        tied_lm_head=False,
        config=SimpleNamespace(hidden_size=4, vocab_size=5),
        tokenizer=None,
    )
    kv_caches = pipeline.make_kv_caches(sharded)

    token = pipeline.pipeline_step_decode(sharded, 7, kv_caches, SingleRankGroup())

    assert token == 3
    assert kv_caches[0].offset == 1


@pytest.mark.integration
@pytest.mark.parametrize("world_size", [2, 3])
def test_pipeline_tokens_match_single_process_baseline(
    tmp_path: Path, small_model_id: str, world_size: int
) -> None:
    mlx_launch = shutil.which("mlx.launch")
    if mlx_launch is None:
        pytest.skip("mlx.launch is not on PATH")

    prompt = "Write one short sentence about distributed inference."
    max_tokens = 10
    baseline_tokens = baseline_generate_tokens(small_model_id, prompt, max_tokens)
    config_path = write_pipeline_config(tmp_path / f"cluster-{world_size}.toml", world_size)
    output_path = tmp_path / f"tokens-{world_size}.json"
    entry_path = Path(__file__).with_name("_pipeline_entry.py")

    result = subprocess.run(
        [
            mlx_launch,
            "--python",
            sys.executable,
            "-n",
            str(world_size),
            str(entry_path),
            str(config_path),
            small_model_id,
            prompt,
            str(max_tokens),
            str(output_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(output_path.read_text(encoding="utf-8")) == baseline_tokens


def baseline_generate_tokens(model_id: str, prompt: str, max_tokens: int) -> list[int]:
    try:
        import mlx.core as mx
        from mlx_lm.generate import generate_step

        from dserve.model.loader import load_full
    except RuntimeError as exc:
        if "No Metal device" in str(exc):
            pytest.skip(f"MLX runtime unavailable: {exc}")
        raise

    try:
        model, tokenizer = load_full(model_id)
    except model_fetch_errors() as exc:
        pytest.skip(f"could not load {model_id}: {exc}")

    prompt_tokens = mx.array(tokenizer.encode(prompt))
    return [
        int(token)
        for token, _ in generate_step(prompt_tokens, model, max_tokens=max_tokens)
    ]


def model_fetch_errors() -> tuple[type[BaseException], ...]:
    errors: list[type[BaseException]] = [ConnectionError, OSError, TimeoutError]

    try:
        from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
    except ImportError:
        pass
    else:
        errors.extend([HfHubHTTPError, LocalEntryNotFoundError])

    try:
        import requests
    except ImportError:
        pass
    else:
        errors.append(requests.exceptions.RequestException)

    return tuple(errors)


def write_pipeline_config(path: Path, world_size: int) -> Path:
    peers = []
    for rank in range(world_size):
        role = '\nrole = "coordinator"' if rank == 0 else ""
        peers.append(
            f"""
[[peers]]
rank = {rank}
hostname = "localhost"
addr = "127.0.0.1"
port = {5555 + rank}
mem_gb = 64{role}
"""
        )

    path.write_text(
        f"""
backend = "ring"
interconnect = "lan"
model = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"

[parallel]

[serving]

{''.join(peers)}
""",
        encoding="utf-8",
    )
    return path
