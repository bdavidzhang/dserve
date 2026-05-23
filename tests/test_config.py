from pathlib import Path

import pytest
from pydantic import ValidationError

from dserve.config import load_config


def write_config(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "cluster.toml"
    path.write_text(body, encoding="utf-8")
    return path


def config_body(
    *,
    backend: str = "ring",
    serving_port: int = 8000,
    peers: str | None = None,
    parallel: str = "",
) -> str:
    peer_config = peers or """
[[peers]]
rank = 0
hostname = "studio.local"
addr = "169.254.10.1"
port = 5555
role = "coordinator"
mem_gb = 64

[[peers]]
rank = 1
hostname = "mbp14.local"
addr = "169.254.10.2"
port = 5555
mem_gb = 36
"""
    return f"""
backend = "{backend}"
interconnect = "lan"
model = "mlx-community/gpt-oss-20b-MXFP4-Q4"

[parallel]
{parallel}

[serving]
port = {serving_port}

{peer_config}
"""


def assert_invalid(tmp_path: Path, body: str) -> None:
    with pytest.raises(ValidationError):
        load_config(write_config(tmp_path, body))


def test_happy_path_parses_defaults(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, config_body()))

    assert config.backend == "ring"
    assert config.interconnect == "lan"
    assert config.model == "mlx-community/gpt-oss-20b-MXFP4-Q4"
    assert config.parallel.strategy == "pipeline"
    assert config.parallel.pipeline_groups == 1
    assert config.parallel.tensor_size == 1
    assert config.serving.host == "0.0.0.0"
    assert config.serving.port == 8000
    assert len(config.peers) == 2
    assert config.peers[0].role == "coordinator"
    assert config.peers[1].role == "worker"


def test_missing_coordinator_rejected(tmp_path: Path) -> None:
    peers = """
[[peers]]
rank = 0
hostname = "studio.local"
addr = "169.254.10.1"
port = 5555
mem_gb = 64
"""
    assert_invalid(tmp_path, config_body(peers=peers))


def test_two_coordinators_rejected(tmp_path: Path) -> None:
    peers = """
[[peers]]
rank = 0
hostname = "studio.local"
addr = "169.254.10.1"
port = 5555
role = "coordinator"
mem_gb = 64

[[peers]]
rank = 1
hostname = "mbp14.local"
addr = "169.254.10.2"
port = 5555
role = "coordinator"
mem_gb = 36
"""
    assert_invalid(tmp_path, config_body(peers=peers))


def test_non_contiguous_ranks_rejected(tmp_path: Path) -> None:
    peers = """
[[peers]]
rank = 0
hostname = "studio.local"
addr = "169.254.10.1"
port = 5555
role = "coordinator"
mem_gb = 64

[[peers]]
rank = 2
hostname = "mbp14.local"
addr = "169.254.10.2"
port = 5555
mem_gb = 36
"""
    assert_invalid(tmp_path, config_body(peers=peers))


def test_duplicate_rank_rejected(tmp_path: Path) -> None:
    peers = """
[[peers]]
rank = 0
hostname = "studio.local"
addr = "169.254.10.1"
port = 5555
role = "coordinator"
mem_gb = 64

[[peers]]
rank = 0
hostname = "mbp14.local"
addr = "169.254.10.2"
port = 5555
mem_gb = 36
"""
    assert_invalid(tmp_path, config_body(peers=peers))


def test_invalid_backend_rejected(tmp_path: Path) -> None:
    assert_invalid(tmp_path, config_body(backend="foo"))


def test_bad_port_rejected(tmp_path: Path) -> None:
    assert_invalid(tmp_path, config_body(serving_port=70000))


def test_jaccl_requires_multiple_peers(tmp_path: Path) -> None:
    peers = """
[[peers]]
rank = 0
hostname = "studio.local"
addr = "169.254.10.1"
port = 5555
role = "coordinator"
mem_gb = 64
"""
    assert_invalid(tmp_path, config_body(backend="jaccl", peers=peers))


def test_hybrid_arithmetic_rejected(tmp_path: Path) -> None:
    peers = """
[[peers]]
rank = 0
hostname = "studio.local"
addr = "169.254.10.1"
port = 5555
role = "coordinator"
mem_gb = 64

[[peers]]
rank = 1
hostname = "mbp14.local"
addr = "169.254.10.2"
port = 5555
mem_gb = 36

[[peers]]
rank = 2
hostname = "mbp16.local"
addr = "169.254.10.3"
port = 5555
mem_gb = 96
"""
    parallel = """
strategy = "hybrid"
pipeline_groups = 2
tensor_size = 2
"""
    assert_invalid(tmp_path, config_body(peers=peers, parallel=parallel))
