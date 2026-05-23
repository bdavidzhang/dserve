from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from dserve.config import ClusterConfig, ParallelConfig, PeerConfig, ServingConfig
from dserve.launcher import exec_mlx_launch, exec_single_rank, write_hostfile


def make_config(*, backend: str = "ring") -> ClusterConfig:
    return ClusterConfig(
        backend=backend,
        interconnect="lan",
        model="mlx-community/gpt-oss-20b-MXFP4-Q4",
        parallel=ParallelConfig(),
        serving=ServingConfig(),
        peers=[
            PeerConfig(
                rank=1,
                hostname="worker.local",
                addr="169.254.10.2",
                port=5555,
                mem_gb=32,
            ),
            PeerConfig(
                rank=0,
                hostname="coordinator.local",
                addr="169.254.10.1",
                port=5555,
                role="coordinator",
                mem_gb=64,
            ),
        ],
    )


def write_config(path: Path) -> Path:
    path.write_text(
        """
backend = "ring"
interconnect = "lan"
model = "mlx-community/gpt-oss-20b-MXFP4-Q4"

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


def test_write_hostfile_produces_rank_ordered_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("USER", "alice")

    hostfile = write_hostfile(make_config(), tmp_path / "hosts.json")

    assert json.loads(hostfile.read_text(encoding="utf-8")) == [
        {"ssh": "alice@coordinator.local", "ips": ["169.254.10.1"]},
        {"ssh": "alice@worker.local", "ips": ["169.254.10.2"]},
    ]


def test_exec_mlx_launch_dry_run_ring() -> None:
    argv = exec_mlx_launch(
        make_config(backend="ring"),
        Path("/tmp/hosts.json"),
        ["dserve/__main__.py", "serve", "cluster.toml"],
        dry_run=True,
    )

    assert argv == [
        "mlx.launch",
        "--python",
        sys.executable,
        "--backend",
        "ring",
        "--hostfile",
        "/tmp/hosts.json",
        "--",
        "dserve/__main__.py",
        "serve",
        "cluster.toml",
    ]
    assert "--env" not in argv


def test_exec_mlx_launch_dry_run_jaccl() -> None:
    argv = exec_mlx_launch(
        make_config(backend="jaccl"),
        Path("/tmp/jaccl-hosts.json"),
        ["dserve/__main__.py", "serve", "cluster.toml"],
        dry_run=True,
    )

    assert argv == [
        "mlx.launch",
        "--python",
        sys.executable,
        "--backend",
        "jaccl",
        "--hostfile",
        "/tmp/jaccl-hosts.json",
        "--env",
        "MLX_METAL_FAST_SYNCH=1",
        "--",
        "dserve/__main__.py",
        "serve",
        "cluster.toml",
    ]


def test_exec_single_rank_dry_run() -> None:
    argv = exec_single_rank(["foo.py", "serve", "x"], dry_run=True)

    assert argv == [sys.executable, "foo.py", "serve", "x"]


@pytest.mark.integration
def test_local_mlx_launch_healthcheck(tmp_path: Path) -> None:
    mlx_launch = shutil.which("mlx.launch")
    if mlx_launch is None:
        pytest.skip("mlx.launch is not on PATH")

    config_path = write_config(tmp_path / "cluster.toml")
    entry_path = Path(__file__).with_name("_cluster_entry.py")
    result = subprocess.run(
        [mlx_launch, "--python", sys.executable, "-n", "2", str(entry_path), str(config_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    output = result.stdout + result.stderr

    assert result.returncode == 0, output
    assert "'rank': 0" in output
    assert "'rank': 1" in output
    assert "'size': 2" in output
