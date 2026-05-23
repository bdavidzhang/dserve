# Plan 09 — Bypass `mlx.launch` for single-peer (loopback) configs

## Context

Right now `dserve up <single-peer-config>` crashes with a JSON parse error before
the server starts. The chain:

1. `dserve up` always shells out to `mlx.launch --backend ring --hostfile …`.
2. Inside `mlx/_distributed_utils/launch.py::launch_ring`, the line
   `hostfile = json.dumps(ring_hosts) if len(ring_hosts) > 1 else ""` writes an
   **empty string** when there's only one host.
3. The remote-launch script then does `echo '' >$fname; export MLX_HOSTFILE=$fname`,
   producing a file containing one newline.
4. Inside the rank process, `mx.distributed.init(backend="ring")` reads
   `MLX_HOSTFILE`, tries to JSON-parse it, and dies with:

   ```
   RuntimeError: [json.exception.parse_error.101] parse error at line 2,
   column 1: syntax error while parsing value - unexpected end of input;
   expected '[', '{', or a literal
   ```

This is the v0.1 follow-up mentioned in `CLAUDE.md` ("detect loopback-only
configs and bypass SSH"). The narrowest fix that unblocks single-Mac users:
when the cluster has exactly one peer, skip `mlx.launch` entirely and exec
`dserve serve <config>` directly. `mx.distributed.init(backend="ring")` with
`MLX_HOSTFILE` unset returns a singleton group (verified: rank=0, size=1),
which is what the rank-0 code path already expects when `group.size() == 1`.

**Read first:**
- `dserve/cli.py` — the `up` command lives here. You're rerouting it for the
  single-peer case.
- `dserve/launcher.py` — current `exec_mlx_launch` always replaces the
  process with `mlx.launch`. You will add a sibling exec path.
- `dserve/cluster.py` — `init_cluster` does not need to change; confirm the
  reasoning.
- `tests/test_e2e.py::test_up_passes_script_entry_to_launcher` — this test
  currently uses `_single_rank_localhost_config` and asserts `exec_mlx_launch`
  is called. It must be updated since single-rank `up` will no longer call
  the launcher.
- `CLAUDE.md` — §"Technical gotchas that aren't obvious", entry on
  `mlx.launch` always SSHing.

**Depends on:** plans 02 (launcher), 08 (CLI).
**Blocks:** nothing.

## Deliverables

### 1. Reroute `dserve up` for single-peer configs

In `dserve/cli.py::up`:

- Load config as today.
- If `len(config.peers) == 1`, **do not call `write_hostfile` or
  `exec_mlx_launch`.** Instead, `os.execvp` Python directly on the existing
  `__main__.py` entry with `["serve", str(config_path)]`. Matches the way
  `exec_mlx_launch` replaces the parent process so the shell's exit code is
  the server's exit code.
- If `len(config.peers) >= 2`, keep the existing path (write hostfile, exec
  `mlx.launch`).

Suggested shape (the agent may pick a different factoring as long as the
behavior matches):

```python
@main.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def up(config_path: Path) -> None:
    """Launch the cluster via mlx.launch, or directly for single-peer configs."""
    config = load_config(config_path)
    entry = [str(_entry_script()), "serve", str(config_path)]
    if len(config.peers) == 1:
        exec_single_rank(entry)  # see deliverable 2
        return
    hostfile = write_hostfile(config)
    exec_mlx_launch(config, hostfile, entry)
```

### 2. Add `exec_single_rank` in `dserve/launcher.py`

Keep launcher-related execs grouped in one module.

```python
@overload
def exec_single_rank(entry_argv: list[str], *, dry_run: Literal[True]) -> list[str]: ...
@overload
def exec_single_rank(entry_argv: list[str], *, dry_run: Literal[False] = False) -> NoReturn: ...

def exec_single_rank(
    entry_argv: list[str], *, dry_run: bool = False
) -> list[str] | NoReturn:
    """Replace the current process with `python <entry_argv...>` — no mlx.launch.

    Used when the cluster has exactly one peer, so we don't need to SSH back to
    ourselves or write a hostfile. MLX_HOSTFILE is intentionally left unset so
    `mx.distributed.init(backend="ring")` falls back to a singleton group.
    """
    argv = [sys.executable, *entry_argv]
    if dry_run:
        return argv
    os.execvp(argv[0], argv)
    raise RuntimeError("os.execvp returned unexpectedly")
```

Notes:
- Do **not** mutate `os.environ`. The launcher process inherits the parent's
  env; we just need to *not* set `MLX_HOSTFILE`. If something upstream is
  already setting it, that's a user-environment issue, not ours.
- No `--python` / `--hostfile` flags here; this is plain Python.

### 3. Don't change `dserve/cluster.py`

Sanity-check, no edits expected. `mx.distributed.init(backend="ring")` with
`MLX_HOSTFILE` unset returns a singleton group:

```
$ python -c "import mlx.core as mx; g = mx.distributed.init(backend='ring'); print(g.rank(), g.size())"
0 1
```

`healthcheck` on a singleton: `all_sum(rank=0)` evaluates to 0, and
`expected = 1 * 0 // 2 = 0` — passes. Confirm by reading the code; if it
doesn't hold, **stop and flag** rather than editing `cluster.py`.

### 4. Tests — update `tests/test_e2e.py`

The existing `test_up_passes_script_entry_to_launcher` uses
`_single_rank_localhost_config` and asserts `exec_mlx_launch` is called. After
this plan it must be split into two tests:

- **`test_up_single_peer_skips_mlx_launch`** (new):
  - Build a 1-peer config (the existing `_single_rank_localhost_config` helper).
  - Monkeypatch *both* `dserve.cli.exec_mlx_launch` *and* `dserve.cli.write_hostfile`
    to fail loudly if called (`pytest.fail("must not be called")`).
  - Monkeypatch `dserve.cli.exec_single_rank` (or whatever name you picked) to
    a capture function.
  - Invoke `dserve up <config>` and assert the capture got the right entry.

- **`test_up_multi_peer_uses_mlx_launch`** (rename of existing test):
  - Use a 2-peer config (reuse `_two_rank_localhost_config` or inline a similar
    string).
  - Keep the existing `exec_mlx_launch` capture assertion.
  - Add an assertion that `exec_single_rank` is NOT called (monkeypatch it to
    fail loudly).

Also add a **unit test for `exec_single_rank` itself** in `tests/test_cluster.py`
(that file already has the launcher dry-run tests):

- `test_exec_single_rank_dry_run`: `exec_single_rank(["foo.py", "serve", "x"], dry_run=True)`
  returns `[sys.executable, "foo.py", "serve", "x"]`.

All tests in this plan are pure-logic — no `@pytest.mark.integration`, no
MLX needed.

### 5. Don't touch the e2e smoke test

`tests/test_e2e.py::test_two_rank_smoke` calls `mlx.launch` directly (not via
`dserve up`), so it remains a 2-rank check unaffected by this plan.

## Acceptance

- On a Mac without passwordless SSH set up, `dserve up <single-peer-config>`
  brings up the HTTP server on the configured port and `curl localhost:<port>/healthz`
  returns `{"status":"ok"}`. (The bug being fixed.)
- `dserve up <multi-peer-config>` still routes through `mlx.launch` exactly
  as before.
- `pytest tests/test_e2e.py -v` — all unit tests pass.
- `pytest tests/test_cluster.py -v` — all unit tests pass, including the new
  `exec_single_rank` dry-run test.
- `ruff check dserve/cli.py dserve/launcher.py tests/test_cluster.py tests/test_e2e.py`
  — clean.

## Out of scope

- Multi-peer-localhost bypass (multiple ranks on one Mac with `mlx.launch -n N`
  and no hostfile). `CLAUDE.md` mentions this as a possible follow-up, but it
  introduces a different code path (still uses `mlx.launch`, just without
  `--hostfile`) and isn't needed to unblock today's single-peer crash. Leave
  it for a later plan.
- Changing how `write_hostfile` formats the JSON. The hostfile we write is
  fine — the bug is on the `mlx.launch` side and we're sidestepping it.
- Detecting "loopback-only" by inspecting addresses (`127.0.0.1`/`localhost`).
  Using `len(config.peers) == 1` is unambiguous and matches the failure mode.
  Don't add address-sniffing heuristics.
- Any change to `dserve/cluster.py`. The singleton-group fallback already
  works.

## Notes for the implementer

- The single-peer config used in `_single_rank_localhost_config` is what the
  user has in their `my-cluster.toml`. After this plan, that config must
  actually start a server, not crash. If you finish the code and the manual
  command still fails, **stop and flag** — don't paper over with a `try/except`.
- Don't drop the `--python <sys.executable>` argument from `exec_mlx_launch`;
  the multi-peer path still needs it.
- `os.execvp` replaces the process. Tests must use `dry_run=True` or
  monkeypatch — running the real exec inside pytest will replace the test
  runner.
- This is a surgical change. Three files touched (`cli.py`, `launcher.py`,
  the two test files). If you find yourself editing anything else, you've
  expanded scope — stop and flag.
