# Plan 04 — Model loader + sharded adapter

## Context

You're loading an MLX model via `mlx-lm` and producing a `ShardedModel` that holds only this rank's transformer layers (releasing the rest).

**Read first:**
- `docs/architecture.md` — §"Cold-start sequence" (steps 4–5)
- `docs/mlx-reference.md` — §"mlx-lm" (Python API) and §"gpt-oss on MLX"
- `dserve/shard_plan.py` (plan 03) — you consume `ShardPlan`

**Depends on:** plans 01, 03.
**Blocks:** plans 05, 07, 08.

## Deliverables

### 1. `dserve/model/loader.py`

```python
from mlx_lm import load
from mlx_lm.tokenizer_utils import TokenizerWrapper
import mlx.nn as nn

def load_full(model_id: str) -> tuple[nn.Module, TokenizerWrapper]:
    """Load model + tokenizer from HF (or local cache) via mlx-lm.

    model_id examples:
      "mlx-community/gpt-oss-20b-MXFP4-Q4"
      "mlx-community/Qwen2.5-0.5B-Instruct-4bit"   # cheap for tests
    """

def count_layers(model: nn.Module) -> int:
    """Number of transformer blocks in the model.

    For mlx-lm models, this is `len(model.model.layers)`. Verify this
    works for both gpt-oss and Qwen variants; if some model exposes a
    different attribute path, raise NotImplementedError with a clear
    message rather than silently returning 0.
    """
```

### 2. `dserve/model/adapt.py`

```python
import mlx.core as mx
import mlx.nn as nn

class ShardedModel:
    """A view of a full mlx-lm model that holds only this rank's slice.

    Attributes:
        rank, world_size: int
        layer_start, layer_end: int — half-open range of layers owned
        layers: list[nn.Module] — only this rank's transformer blocks
        embed: nn.Embedding | None — non-None on rank 0 only
        norm: nn.Module | None — non-None on last rank only
        lm_head: nn.Module | None — non-None on last rank only
        config: model config object (shared everywhere; cheap to keep)
        tokenizer: TokenizerWrapper (shared everywhere; cheap)
    """

def shard_model(
    full_model: nn.Module,
    tokenizer,
    rank: int,
    world_size: int,
    layer_range: tuple[int, int],
) -> ShardedModel:
    """Build a ShardedModel and release non-owned layer weights.

    After this returns, the layers outside `layer_range` should be set to
    None inside the full_model's layers list, and `mx.metal.clear_cache()`
    should be called to release Metal allocations.

    The caller is expected to `del full_model` immediately after.
    """
```

Notes:
- mlx-lm models structure: `model.model.embed_tokens`, `model.model.layers[i]`, `model.model.norm`, `model.lm_head`. Verify this matches both gpt-oss and Qwen. (If gpt-oss uses a different path, document and adapt.)
- We're trusting the GC + `mx.metal.clear_cache()` to actually free memory. Verify with `mx.metal.get_active_memory()` before/after in the tests.

### 3. Tests — `tests/test_loader.py` and `tests/test_adapt.py`

Use a **small model** for tests: `mlx-community/Qwen2.5-0.5B-Instruct-4bit` (~400 MB on disk). Don't make CI download gpt-oss-20b.

**Mark all tests with `@pytest.mark.integration`** since they hit HF Hub on first run.

Required cases:

**loader:**
- `load_full(small_model_id)` returns a model + tokenizer with reasonable types.
- `count_layers(small_model)` returns the expected count (Qwen2.5-0.5B has 24 layers — assert exactly, parametrize if you want).
- `count_layers` on a non-LLM module raises `NotImplementedError` with a clear message.

**adapt:**
- `shard_model(model, tok, rank=0, world_size=2, layer_range=(0, 12))` →
  - `sharded.embed is not None`
  - `sharded.lm_head is None`
  - `len(sharded.layers) == 12`
- `shard_model(model, tok, rank=1, world_size=2, layer_range=(12, 24))` →
  - `sharded.embed is None`
  - `sharded.lm_head is not None`
  - `sharded.norm is not None`
  - `len(sharded.layers) == 12`
- Memory test (best-effort): measure `mx.metal.get_active_memory()` before vs after a shard call that drops most of the model. After dropping ~half the layers and calling `mx.metal.clear_cache()`, active memory should decrease.
- Roundtrip a single token through `sharded.embed` (rank 0) — assert output shape `(1, 1, hidden_size)`.

Add a `tests/conftest.py` fixture `small_model_id` that returns the Qwen string so each test doesn't repeat it.

## Acceptance

- `pytest tests/test_loader.py tests/test_adapt.py -v -m integration` — all green on a Mac with internet + first-time HF cache populated.
- `ruff check dserve/model/` — clean.
- The first run downloads ~400 MB; subsequent runs hit cache.
- On a Mac without internet, tests should skip (not fail). Detect by trying to fetch; on failure, `pytest.skip`.

## Out of scope

- Loading gpt-oss specifically (the same code should handle it — verify manually after you finish).
- Any cross-rank communication.
- KV cache management (plan 05).
- Quantization conversion.

## Notes for the implementer

- Don't try to be smart about model architecture. If `model.model.layers` doesn't exist, fail loudly.
- The "release memory" pattern is delicate. Set the slot to `None`, drop any local references, call `mx.metal.clear_cache()`. Run with `MLX_METAL_DEBUG=1` if you want visibility.
- The full model is still in memory briefly during sharding — that's fine; we're optimizing steady-state, not peak.
- Don't add a "model factory" abstraction. One function, one class.
