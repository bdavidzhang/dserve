# Plan 08 — CLI wiring + end-to-end smoke test

## Context

You're tying everything together. After this plan, `dserve up cluster.toml` should bring up a multi-rank cluster on one machine (and conceptually across machines), and an HTTP client should be able to chat with it.

**Read first:**
- All previous plans (01–07) — you wire them together.
- `docs/architecture.md` — §"Cold-start sequence" (this is the script you implement)
- `README.md` — update with real quick-start.

**Depends on:** plans 01–07.
**Blocks:** nothing (last in Phase 1).

## Deliverables

### 1. Flesh out `dserve/cli.py`

Replace the `NotImplementedError` stubs from plan 01.

```python
import sys
import click
from pathlib import Path
from dserve.config import load_config
from dserve.launcher import write_hostfile, exec_mlx_launch

@click.group()
def main(): pass

@main.command()
@click.argument("config_path", type=click.Path(exists=True))
def up(config_path):
    """Launch the cluster: write hostfile, exec mlx.launch."""
    cfg = load_config(Path(config_path))
    hostfile = write_hostfile(cfg)
    entry = [sys.executable, "-m", "dserve", "serve", config_path]
    exec_mlx_launch(cfg, hostfile, entry)
    # exec_mlx_launch replaces our process; we never return.

@main.command()
@click.argument("config_path", type=click.Path(exists=True))
def serve(config_path):
    """Process entry inside each mlx.launch'd rank."""
    import asyncio
    asyncio.run(_serve_async(config_path))

async def _serve_async(config_path):
    from dserve.cluster import init_cluster, healthcheck, world_info
    from dserve.model.loader import load_full, count_layers
    from dserve.model.adapt import shard_model
    from dserve.shard_plan import plan_pipeline
    from dserve.serving.batch import Batcher, worker_loop
    from dserve.serving.api import create_app
    import uvicorn

    cfg = load_config(Path(config_path))
    group = init_cluster(cfg)
    healthcheck(group)
    info = world_info(group)
    click.echo(f"[rank {info['rank']}/{info['size']}] up on backend {info['backend']}")

    # Load + shard
    full, tokenizer = load_full(cfg.model)
    n_layers = count_layers(full)
    sorted_peers = sorted(cfg.peers, key=lambda p: p.rank)
    plan = plan_pipeline(n_layers, sorted_peers)
    layer_range = plan.layers_by_rank[group.rank()]
    sharded = shard_model(full, tokenizer, group.rank(), group.size(), layer_range)
    del full

    if group.rank() == 0:
        batcher = Batcher(sharded, group)
        async def streamer(req):
            text = _format_chat(req.messages)
            tokens = tokenizer.encode(text)
            async for tok in batcher.submit(
                tokens, max_tokens=req.max_tokens,
                eos_token_id=tokenizer.eos_token_id,
            ):
                yield tokenizer.decode([tok])
        app = create_app(streamer=streamer, model_id=cfg.model)
        config_uv = uvicorn.Config(app, host=cfg.serving.host, port=cfg.serving.port, log_level="info")
        server = uvicorn.Server(config_uv)
        await server.serve()
    else:
        # workers run a tight loop participating in pipeline steps
        await asyncio.to_thread(worker_loop, sharded, group)

@main.command()
@click.option("--host", default="localhost")
@click.option("--port", default=8000, type=int)
def status(host, port):
    """GET <host>:<port>/healthz and report."""
    import httpx
    try:
        r = httpx.get(f"http://{host}:{port}/healthz", timeout=2.0)
        click.echo(f"OK: {r.json()}")
    except Exception as e:
        click.echo(f"DOWN: {e}", err=True)
        sys.exit(1)

@main.command()
def down():
    """Kill any local mlx.launch'd dserve processes by name match.

    Best-effort: looks at `ps` output and SIGTERMs anything matching
    "dserve serve". For v0, the user is more likely to Ctrl-C the
    foreground process.
    """
```

Helper:

```python
def _format_chat(messages: list[Message]) -> str:
    """Apply the tokenizer's chat template. mlx-lm tokenizers expose
    `apply_chat_template`. Use it if available; else simple "role: content\n" join.
    """
```

Document at the top of `cli.py` the runtime model: `dserve up` is run on the coordinator Mac; it generates the hostfile, exec's `mlx.launch`, which SSHes to peers and starts `dserve serve` on each. Peers must already have the project installed and HF model cached.

### 2. Update `README.md`

Add a "Quick start" section:

```markdown
## Quick start

### Single Mac (smoke test)
pip install -e .
cp cluster.toml.example cluster.toml   # single-peer version
# Edit cluster.toml to have one peer (rank 0, role=coordinator, addr=127.0.0.1)
dserve up cluster.toml
# In another shell:
curl localhost:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"...","messages":[{"role":"user","content":"hi"}],"stream":true}'

### Multi-Mac (real)
# 1. On EVERY Mac: install dserve, ensure model is in HF cache.
# 2. On EVERY Mac: configure System Settings → Network → Thunderbolt Bridge with
#    static IPs (169.254.10.<rank+1>).
# 3. On EVERY Mac: ensure ssh keys (coordinator can ssh to each peer w/o password).
# 4. On the COORDINATOR: copy cluster.toml.example, fill in real peers.
# 5. On the COORDINATOR: dserve up cluster.toml
```

### 3. Tests — `tests/test_e2e.py`

The smoke test. Marked `@pytest.mark.integration` and `@pytest.mark.slow`.

Strategy: spawn a 2-rank local cluster with a tiny model, hit it, tear it down.

```python
@pytest.mark.integration
@pytest.mark.slow
def test_two_rank_smoke(tmp_path, small_model_id):
    cfg = tmp_path / "cluster.toml"
    cfg.write_text(_two_rank_localhost_config(small_model_id))

    proc = subprocess.Popen(
        ["mlx.launch", "-n", "2", sys.executable, "-m", "dserve", "serve", str(cfg)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        _wait_for_health("localhost", 8001, timeout=60.0)  # pick a non-default port

        with httpx.Client(timeout=30.0) as client:
            r = client.post(
                "http://localhost:8001/v1/chat/completions",
                json={
                    "model": small_model_id,
                    "messages": [{"role": "user", "content": "Say hi"}],
                    "max_tokens": 10,
                    "stream": False,
                },
            )
            r.raise_for_status()
            data = r.json()
            assert data["choices"][0]["message"]["content"].strip() != ""

        # streaming variant
        with httpx.Client(timeout=30.0) as client:
            with client.stream(
                "POST",
                "http://localhost:8001/v1/chat/completions",
                json={..., "stream": True},
            ) as stream:
                chunks = list(stream.iter_lines())
                assert any(line.startswith("data: ") for line in chunks)
                assert any("[DONE]" in line for line in chunks)
    finally:
        proc.terminate()
        try: proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
```

Note: this is one test — keep it focused on "can it do anything end-to-end." Detailed correctness is covered by plan 05's pipeline-vs-baseline test.

Skip cleanly if `mlx.launch` is unavailable.

### 4. Optional: `dserve/cli.py` `--log-level` flag

Add `--log-level [debug|info|warning|error]` at the group level so users can quiet things down. Pipe to `logging`.

## Acceptance

- `dserve --help` shows `up`, `serve`, `status`, `down` with non-stub help text.
- On a Mac with `mlx.launch` and the small model cached:
  - `mlx.launch -n 2 python -m dserve serve cluster.toml` brings up the server.
  - `dserve status` against the running server prints "OK".
  - `curl` against `/v1/chat/completions` returns a streamed response.
- `pytest tests/test_e2e.py -v -m integration` passes on the same Mac, skips elsewhere.
- `ruff check dserve/cli.py` — clean.

## Out of scope

- Real multi-machine test (requires actual hardware).
- Graceful drain / peer-loss handling.
- Process supervision (no systemd / launchd integration).
- Authentication.

## Notes for the implementer

- The CLI is the place where everything you didn't see in earlier plans converges. If something is awkward — e.g., the worker shutdown protocol from plan 07 is ugly — fix it here and update the relevant plan's module.
- For the e2e test, use a **different port** than the default 8000 to avoid clashing with anything the user might have running.
- `mlx.launch` may emit lots of stderr; the test should tolerate that and only fail on actual HTTP failures.
- The "down" command is best-effort. Most users will Ctrl-C. Don't over-invest.
- If the e2e test is flaky in CI, add a `@pytest.mark.flaky` retry. But first try to fix the underlying timing.
