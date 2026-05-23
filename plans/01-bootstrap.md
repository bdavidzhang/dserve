# Plan 01 — Project bootstrap + config parsing

## Context

You are implementing the first slice of `dserve`, a project that pools several Apple Silicon Macs into one MLX inference cluster.

**Read these before starting:**
- `docs/architecture.md` — overall design (skim §"Five pillars" and §"Module layout")
- `docs/mlx-reference.md` — MLX / mlx-lm API surface (skim, you don't need it deeply for this task)
- `cluster.toml.example` — the config format you're parsing
- `pyproject.toml` — already scaffolded; verify dependencies are present

**Your dependencies:** none (you're first).
**Tasks that depend on you:** every subsequent plan. Get the typed config model right.

## Deliverables

### 1. `dserve/config.py` — pydantic models + parser

Implement these pydantic models (use pydantic v2 syntax):

```python
ParallelConfig:
    strategy: Literal["pipeline", "tensor", "hybrid"] = "pipeline"
    pipeline_groups: int >= 1, default 1
    tensor_size: int >= 1, default 1

ServingConfig:
    host: str = "0.0.0.0"
    port: int in [1, 65535], default 8000

PeerConfig:
    rank: int >= 0
    hostname: str (non-empty)
    addr: str (non-empty, valid IPv4 or IPv6)
    port: int in [1, 65535]
    role: Literal["coordinator", "worker"] = "worker"
    mem_gb: float > 0

ClusterConfig:
    backend: Literal["ring", "jaccl", "mpi", "any"] = "ring"
    interconnect: Literal["thunderbolt", "lan"] = "lan"
    model: str (non-empty)
    parallel: ParallelConfig
    serving: ServingConfig
    peers: list[PeerConfig]   (min length 1)
```

Cross-field validation on `ClusterConfig` (use `@model_validator(mode='after')`):

- Exactly one peer has `role == "coordinator"`.
- Peer ranks form a contiguous `0..N-1` sequence (no gaps, no duplicates).
- If `backend == "jaccl"`, require `len(peers) >= 2`.
- If `parallel.strategy == "hybrid"`, require `pipeline_groups * tensor_size == len(peers)`.

Top-level loader:

```python
def load_config(path: Path) -> ClusterConfig
```

Uses Python 3.11+ stdlib `tomllib`. The TOML schema is the one in `cluster.toml.example` — top-level keys map directly to ClusterConfig fields, except `[parallel]`, `[serving]`, and `[[peers]]` which are nested under their respective names.

### 2. `dserve/cli.py` — click CLI shell

```python
import click

@click.group()
def main(): ...

@main.command()
@click.argument("config_path", type=click.Path(exists=True))
def up(config_path): raise NotImplementedError("see plan 08")

@main.command()
@click.argument("config_path", type=click.Path(exists=True))
def serve(config_path): raise NotImplementedError("see plan 08")

@main.command()
def status(): raise NotImplementedError("see plan 08")

@main.command()
def down(): raise NotImplementedError("see plan 08")
```

Each stub should still call `load_config(path)` if it takes a config arg (so config errors surface even before the real implementation lands). For now, print the parsed model and exit 0.

### 3. `cluster.toml.example`

Already scaffolded. Verify it parses successfully with your loader. If you tweak the schema, update the example so they stay in sync.

### 4. `pyproject.toml`

Already scaffolded with the right deps. Verify `pip install -e ".[dev]"` succeeds.

## Tests — `tests/test_config.py`

Use pytest. Required cases:

- **happy path**: parse `cluster.toml.example` → no errors, all fields present, defaults correct.
- **missing coordinator**: zero peers with `role = "coordinator"` → `ValidationError`.
- **two coordinators**: two peers with `role = "coordinator"` → `ValidationError`.
- **non-contiguous ranks**: peers with ranks `[0, 2]` → `ValidationError`.
- **duplicate rank**: two peers with `rank = 0` → `ValidationError`.
- **invalid backend**: `backend = "foo"` → `ValidationError`.
- **bad port**: `port = 70000` → `ValidationError`.
- **jaccl with one peer**: `backend = "jaccl"` + single peer → `ValidationError`.
- **hybrid arithmetic**: `strategy = "hybrid"` with `pipeline_groups=2, tensor_size=2` but 3 peers → `ValidationError`.

Use pytest fixtures that build TOML strings inline and write to `tmp_path`. Do not depend on the example file.

## Acceptance

- `pip install -e ".[dev]"` succeeds on a clean Python 3.11+ venv.
- `dserve --help` prints the four commands (`up`, `serve`, `status`, `down`).
- `dserve up cluster.toml.example` parses and prints the model (no real implementation yet).
- `pytest tests/test_config.py -v` — all green.
- `ruff check dserve/config.py dserve/cli.py` — clean.

## Out of scope

- Implementing `up`/`serve`/`down`/`status` bodies (plans 02 and 08).
- Any MLX or mlx-lm imports.
- Async or HTTP code.

## Notes for the implementer

- Pydantic field validators should give clear error messages; users will see them in CLI output.
- Don't add helper docs or `# TODO` comments. Concise, typed, tested.
- Don't introduce extra config fields not listed above. We'll add them in later plans as needed.
