# Plan 03 — Shard planner

## Context

You're writing the pure-logic component that decides which transformer layers each Mac owns. No MLX imports, no I/O — fully unit-testable.

**Read first:**
- `docs/architecture.md` — §"Sharding plan"
- `dserve/config.py` — you consume `PeerConfig`

**Depends on:** plan 01 (`PeerConfig`).
**Blocks:** plan 04 (model adapter consumes the plan).

## Deliverables

### 1. `dserve/shard_plan.py`

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class ShardPlan:
    """A pipeline-parallel layer assignment.

    Attributes:
        layer_owner: tuple[int, ...] of length num_layers.
            layer_owner[i] = rank that holds layer i.
        layers_by_rank: dict[int, tuple[int, int]] mapping
            rank → (start_inclusive, end_exclusive).
    """
    layer_owner: tuple[int, ...]
    layers_by_rank: dict[int, tuple[int, int]]

def plan_pipeline(
    num_layers: int,
    peers: list[PeerConfig],
    *,
    reserve_gb_per_peer: float = 4.0,
) -> ShardPlan:
    """Assign contiguous layer ranges to ranks proportional to available memory.

    Algorithm:
      1. effective[i] = max(0, peers[i].mem_gb - reserve_gb_per_peer)
      2. If sum(effective) == 0, raise ValueError("no peer has enough memory").
      3. If num_layers < len(peers), raise ValueError(
            "fewer layers than peers; each rank must own >= 1 layer").
      4. Compute proportional quotas: quota[i] = floor(num_layers * effective[i] / sum_eff).
      5. Distribute leftover layers (num_layers - sum(quota)) one at a time to peers
         with the largest fractional remainder, breaking ties by rank ascending.
      6. Ensure every rank ends up with >= 1 layer; if not, take one from the
         largest-quota rank and give to the deprived rank (repeat as needed).
      7. Assign contiguous ranges in rank order.

    Returns a ShardPlan.
    """
```

Peers are passed in **rank order** (caller sorts before calling). Document that in the docstring.

### 2. Tests — `tests/test_shard_plan.py`

Required cases:

**Homogeneous:**
- 8 layers, 4 peers each with 32 GB → quotas `[2, 2, 2, 2]`.
- 7 layers, 4 peers each with 32 GB → quotas `[2, 2, 2, 1]` (or `[1, 2, 2, 2]` if your tie-break gives leftovers to lower ranks; pick a documented rule).

**Heterogeneous:**
- 12 layers, peers with mem_gb `[64, 32, 96]` → after reserve (4 GB) effective `[60, 28, 92]`. Total 180. Quotas roughly `[4, 2, 6]` — assert exact values.

**Edge cases:**
- 4 layers, 5 peers each with 32 GB → `ValueError` (fewer layers than peers).
- 8 layers, peers `[mem_gb=0.1, mem_gb=32]` after 4 GB reserve → effective `[0, 28]`. First peer would get 0; assert the "every rank ≥ 1 layer" rule kicks in and gives it 1.
- 8 layers, peers all with `mem_gb=2.0` (under reserve) → `ValueError("no peer has enough memory")`.

**Invariants** (parametrize over several random configs):
- `len(plan.layer_owner) == num_layers`.
- `set(plan.layer_owner) == set(range(len(peers)))` (every rank gets at least one layer).
- Each rank's range in `layers_by_rank` is contiguous and matches `layer_owner`.
- Determinism: calling `plan_pipeline` twice with the same input returns identical output (use `==` on the dataclass).

**Documentation test:**
- The reserve_gb_per_peer default should be documented; one test asserts it's 4.0.

Use `pytest.mark.parametrize` where it helps. Aim for ~15 test cases total.

## Acceptance

- `pytest tests/test_shard_plan.py -v` — all green.
- `ruff check dserve/shard_plan.py` — clean.
- `mypy dserve/shard_plan.py` — clean (if the user has mypy; otherwise skip).

## Out of scope

- Tensor-parallel planning (Phase 2 — tensor_plan.py later).
- Hybrid planning.
- Reading a model's actual layer count (that happens in plan 04).
- Persisting the plan to disk.

## Notes for the implementer

- Keep this module **pure** — no `mlx`, `mlx_lm`, file I/O, or randomness. It must be testable without any heavy deps.
- If two valid quota distributions tie, pick the one with lower-rank peers getting extras. Document it in a one-line comment so the tests are deterministic.
- Don't over-engineer with abstract classes. One function, one dataclass.
