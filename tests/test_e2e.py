from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner

from dserve.cli import _format_chat, main
from dserve.serving.api import Message


def test_cli_help_shows_runtime_commands() -> None:
    result = CliRunner().invoke(main, ["--help"])

    assert result.exit_code == 0
    assert "up" in result.output
    assert "serve" in result.output
    assert "status" in result.output
    assert "down" in result.output


def test_up_single_peer_skips_mlx_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "cluster.toml"
    config_path.write_text(_single_rank_localhost_config("test-model"), encoding="utf-8")
    captured: dict[str, object] = {}

    def fail_write_hostfile(*args: object, **kwargs: object) -> None:
        pytest.fail("write_hostfile must not be called for single-peer configs")

    def fail_exec_mlx_launch(*args: object, **kwargs: object) -> None:
        pytest.fail("exec_mlx_launch must not be called for single-peer configs")

    def fake_exec_single_rank(entry):
        captured["entry"] = entry

    monkeypatch.setattr("dserve.cli.write_hostfile", fail_write_hostfile)
    monkeypatch.setattr("dserve.cli.exec_mlx_launch", fail_exec_mlx_launch)
    monkeypatch.setattr("dserve.cli.exec_single_rank", fake_exec_single_rank)

    result = CliRunner().invoke(main, ["up", str(config_path)])

    assert result.exit_code == 0, result.output
    entry = captured["entry"]
    assert isinstance(entry, list)
    assert entry[0].endswith("dserve/__main__.py")
    assert entry[1:] == ["serve", str(config_path)]
    assert sys.executable not in entry


def test_up_multi_peer_uses_mlx_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "cluster.toml"
    config_path.write_text(_two_rank_localhost_config("test-model"), encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_write_hostfile(config):
        captured["config"] = config
        return tmp_path / "hosts.json"

    def fake_exec_mlx_launch(config, hostfile, entry):
        captured["hostfile"] = hostfile
        captured["entry"] = entry

    def fail_exec_single_rank(*args: object, **kwargs: object) -> None:
        pytest.fail("exec_single_rank must not be called for multi-peer configs")

    monkeypatch.setattr("dserve.cli.write_hostfile", fake_write_hostfile)
    monkeypatch.setattr("dserve.cli.exec_mlx_launch", fake_exec_mlx_launch)
    monkeypatch.setattr("dserve.cli.exec_single_rank", fail_exec_single_rank)

    result = CliRunner().invoke(main, ["up", str(config_path)])

    assert result.exit_code == 0, result.output
    entry = captured["entry"]
    assert isinstance(entry, list)
    assert entry[0].endswith("dserve/__main__.py")
    assert entry[1:] == ["serve", str(config_path)]
    assert sys.executable not in entry[:2]


def test_format_chat_uses_tokenizer_template() -> None:
    class FakeTokenizer:
        def apply_chat_template(
            self,
            messages,
            *,
            tokenize: bool,
            add_generation_prompt: bool,
        ) -> str:
            assert messages == [{"role": "user", "content": "hi"}]
            assert tokenize is False
            assert add_generation_prompt is True
            return "<chat>hi</chat>"

    assert (
        _format_chat([Message(role="user", content="hi")], FakeTokenizer())
        == "<chat>hi</chat>"
    )


def test_format_chat_falls_back_to_role_join() -> None:
    messages = [
        Message(role="system", content="brief"),
        Message(role="user", content="hi"),
    ]

    assert _format_chat(messages) == "system: brief\nuser: hi\n"


@pytest.mark.integration
@pytest.mark.slow
def test_two_rank_smoke(tmp_path: Path, small_model_id: str) -> None:
    mlx_launch = shutil.which("mlx.launch")
    if mlx_launch is None:
        pytest.skip("mlx.launch is not on PATH")
    if not _mlx_runtime_available():
        pytest.skip("MLX runtime is unavailable")

    cfg = tmp_path / "cluster.toml"
    cfg.write_text(_two_rank_localhost_config(small_model_id), encoding="utf-8")
    log_path = tmp_path / "dserve-e2e.log"
    entry_path = Path(__file__).parents[1] / "dserve" / "__main__.py"

    log_file = log_path.open("w", encoding="utf-8")
    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            [
                mlx_launch,
                "--python",
                sys.executable,
                "-n",
                "2",
                str(entry_path),
                "serve",
                str(cfg),
            ],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        _wait_for_health("localhost", 8001, timeout=60.0, proc=proc, log_path=log_path)

        with httpx.Client(timeout=30.0) as client:
            response = client.post(
                "http://localhost:8001/v1/chat/completions",
                json={
                    "model": small_model_id,
                    "messages": [{"role": "user", "content": "Say hi"}],
                    "max_tokens": 10,
                    "stream": False,
                },
            )
            response.raise_for_status()
            data = response.json()
            assert data["choices"][0]["message"]["content"].strip() != ""

        with httpx.Client(timeout=30.0) as client:
            with client.stream(
                "POST",
                "http://localhost:8001/v1/chat/completions",
                json={
                    "model": small_model_id,
                    "messages": [{"role": "user", "content": "Say hi"}],
                    "max_tokens": 10,
                    "stream": True,
                },
            ) as stream:
                stream.raise_for_status()
                lines = list(stream.iter_lines())
                assert any(line.startswith("data: ") for line in lines)
                assert any("[DONE]" in line for line in lines)
    finally:
        if proc is not None:
            _stop_process(proc)
        log_file.close()


def _wait_for_health(
    host: str,
    port: int,
    *,
    timeout: float,
    proc: subprocess.Popen[str],
    log_path: Path,
) -> None:
    deadline = time.monotonic() + timeout
    last_error = "server did not respond"

    with httpx.Client(timeout=2.0) as client:
        while time.monotonic() < deadline:
            returncode = proc.poll()
            if returncode is not None:
                raise AssertionError(
                    f"mlx.launch exited with {returncode} before healthcheck\n"
                    f"{_tail_log(log_path)}"
                )

            try:
                response = client.get(f"http://{host}:{port}/healthz")
                if response.status_code == 200 and response.json() == {"status": "ok"}:
                    return
                last_error = f"{response.status_code}: {response.text}"
            except (httpx.HTTPError, ValueError) as exc:
                last_error = str(exc)
            time.sleep(0.5)

    raise AssertionError(f"healthcheck timed out: {last_error}\n{_tail_log(log_path)}")


def _stop_process(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def _tail_log(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")[-4000:]


def _mlx_runtime_available() -> bool:
    result = subprocess.run(
        [sys.executable, "-c", "import mlx.nn"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return result.returncode == 0


def _two_rank_localhost_config(model_id: str) -> str:
    return f"""
backend = "ring"
interconnect = "lan"
model = "{model_id}"

[parallel]

[serving]
host = "127.0.0.1"
port = 8001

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
"""


def _single_rank_localhost_config(model_id: str) -> str:
    return f"""
backend = "ring"
interconnect = "lan"
model = "{model_id}"

[parallel]

[serving]

[[peers]]
rank = 0
hostname = "localhost"
addr = "127.0.0.1"
port = 5555
role = "coordinator"
mem_gb = 64
"""
