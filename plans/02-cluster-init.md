# Plan 02 — Cluster init + healthcheck + launcher

## Context

You're adding the layer that brings up `mlx.distributed` across the Macs and verifies they can talk.

**Read first:**
- `docs/architecture.md` — §"Cold-start sequence"
- `docs/mlx-reference.md` — §"mlx.core.distributed" (the WHOLE section — backend behavior matters)
- `dserve/config.py` (from plan 01) — you consume `ClusterConfig`

**Depends on:** plan 01 (`ClusterConfig`, `PeerConfig`, `load_config`).
**Blocks:** plans 05, 08.

## Deliverables

### 1. `dserve/cluster.py`

```python
import mlx.core as mx

def init_cluster(config: ClusterConfig) -> "mx.distributed.Group":
    """Initialize mlx.distributed. Assumes we're already inside a process
    launched by mlx.launch (so MLX_RANK etc. are set).

    Returns the Group. If size() == 1 (single-process), this still works —
    mlx.distributed degrades gracefully to no-ops.
    """

def healthcheck(group: "mx.distributed.Group") -> None:
    """Verify all ranks are alive and can communicate.

    Algorithm: each rank contributes its rank id; call all_sum; expected total
    is N*(N-1)/2. Raises RuntimeError on mismatch.
    """

def world_info(group) -> dict:
    """Return {'rank': int, 'size': int, 'backend': str} for logging."""
```

Notes:
- Pull `backend` from `os.environ` if available (`mlx.launch` sets it); otherwise infer from `config.backend`.
- Don't try to "teardown" — `mlx.distributed` has no explicit shutdown; rely on process exit.
- `mx.eval(...)` the all_sum result before calling `.item()`.

### 2. `dserve/launcher.py`

```python
def write_hostfile(config: ClusterConfig, path: Path | None = None) -> Path:
    """Write a hosts.json compatible with `mlx.launch --hostfile`.

    Shape:
        [
          {"ssh": "<user>@<hostname>", "ips": ["<addr>"]},
          ...
        ]
    Order matches sorted-by-rank.

    If path is None, write to /tmp/dserve-hosts.json.
    Returns the path written.
    """

def exec_mlx_launch(
    config: ClusterConfig,
    hostfile: Path,
    entry_argv: list[str],
) -> NoReturn:
    """Replace the current process with `mlx.launch`.

    Command shape:
        mlx.launch --backend <X> --hostfile <hostfile> [extra flags] -- <entry_argv...>

    For backend == "jaccl", append `--env MLX_METAL_FAST_SYNCH=1`.
    Use os.execvp so the parent shell sees mlx.launch's exit code directly.
    """
```

Notes:
- Use `os.environ.get("USER", "user")` for the ssh user; this is best-effort. We can revisit when we have real multi-machine SSH working.
- Add a `dry_run: bool = False` flag to `exec_mlx_launch` that just returns the assembled command (helps tests).

### 3. Tests — `tests/test_cluster.py`

**Unit tests (always run):**
- `write_hostfile` produces correct JSON for a 2-peer config.
- `exec_mlx_launch(dry_run=True)` returns the right argv:
  - backend=ring → no extra env
  - backend=jaccl → includes `--env MLX_METAL_FAST_SYNCH=1`
  - hostfile path appears
  - entry_argv is appended

**Integration test (marked `@pytest.mark.integration`):**
- Spawn 2 local processes with `mlx.launch -n 2`. Each runs a small Python entry that:
  1. Calls `init_cluster(...)`
  2. Calls `healthcheck(group)`
  3. Exits 0 on success
- Test asserts exit code 0.
- If `mlx.launch` is not on PATH, skip with `pytest.skip(...)`.

For the integration test, write a tiny standalone script (e.g., `tests/_cluster_entry.py`) that's the target of `mlx.launch`. Don't try to import test fixtures across processes.

### 4. Wire `cli.serve` to perform init + healthcheck

In `dserve/cli.py`, fill in the `serve` command so it:
1. Parses config.
2. Calls `init_cluster`.
3. Calls `healthcheck`.
4. Prints world_info and exits 0.

Subsequent plans will replace step 4 with the real serve loop.

## Acceptance

- `pytest tests/test_cluster.py -v` — all unit tests pass.
- `pytest tests/test_cluster.py -v -m integration` — integration test passes on a Mac with `mlx.launch` available, *or* skips cleanly.
- `mlx.launch -n 2 python -m dserve serve cluster.toml.example` exits 0 and prints rank/size from both processes.
- `ruff check dserve/cluster.py dserve/launcher.py` — clean.

## Out of scope

- Loading the model (plan 04).
- Pipeline forward pass (plan 05).
- HTTP serving (plan 06).
- Cross-machine SSH key setup. Assume the user has already done this manually.

## Notes for the implementer

- This is your first MLX-touching code. If `import mlx.core` fails locally, the user can pip-install `mlx` first. Don't add a fallback.
- Keep `world_info` cheap — it gets called from logging code.
- Do not catch and swallow init errors. If init fails the process should die loudly.
