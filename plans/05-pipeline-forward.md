# Plan 05 — Pipeline-parallel forward pass + KV cache

## Context

This is the heart of the project. You're implementing the per-token forward pass that flows activations through the ranks.

**Read first:**
- `docs/architecture.md` — §"Single request lifecycle (pipeline mode)"
- `docs/mlx-reference.md` — §"mlx.core.distributed" (especially the **ring caveat** — send/recv only between adjacent ranks)
- `dserve/parallel/pipeline.py` (scaffolded) — your home file
- The example we're loosely emulating: `mlx_lm/examples/sharded_generate.py` upstream

**Depends on:** plans 02 (`init_cluster`, group), 03 (`ShardPlan`), 04 (`ShardedModel` — including the `tied_lm_head` field added in the plan 04 fix-up).
**Blocks:** plans 07, 08.

## Deliverables

### 1. `dserve/transport.py`

```python
import mlx.core as mx

def next_rank(rank: int, n: int) -> int: ...  # (rank + 1) % n
def prev_rank(rank: int, n: int) -> int: ...  # (rank - 1) % n

def send_activation(arr: mx.array, dst: int, group) -> None:
    """Backend-aware send. For ring backend, asserts dst == next_rank(my, n).
    For jaccl, any dst allowed.
    """

def recv_activation(template: mx.array, src: int, group) -> mx.array:
    """Backend-aware recv. Returns array shaped like `template`.
    Uses mx.distributed.recv_like under the hood.
    """
```

Implementation notes:
- Read `os.environ.get("MLX_BACKEND")` to detect ring vs jaccl. If unset, default to ring's behavior (safer).
- `mx.eval(arr)` before sending — `mx.distributed.send` requires the array to be materialized.

### 2. `dserve/parallel/pipeline.py`

The core API:

```python
from mlx_lm.models.cache import KVCache  # use the upstream cache class

def make_kv_caches(sharded: ShardedModel) -> list[KVCache]:
    """One KVCache per local layer. Initially empty."""

def pipeline_step_prefill(
    sharded: ShardedModel,
    prompt_tokens: list[int],   # only meaningful on rank 0
    kv_caches: list[KVCache],
    group,
) -> mx.array | None:
    """Run the prompt through the entire pipeline once.

    Rank 0 receives the prompt; the activation tensor flows around the ring.
    Returns the next-token logits on rank 0 (last rank computes lm_head, sends
    back). Other ranks return None.

    All intermediate ranks update their KVCaches.
    """

def pipeline_step_decode(
    sharded: ShardedModel,
    next_token: int | None,     # only meaningful on rank 0
    kv_caches: list[KVCache],
    group,
) -> int | None:
    """One decode step. Same flow as prefill but with seq_len=1 activation.

    Returns the sampled token id on rank 0; None elsewhere.
    Uses greedy sampling (argmax). Random sampling lives in a later plan.
    """
```

Per-rank flow (decode step, the simpler case):

```
rank 0:
   x = embed([next_token])                        # shape (1, 1, H)
   for layer, cache in zip(my_layers, kv_caches):
       x = layer(x, cache=cache)
   send_activation(x, next_rank, group)
   sampled_arr = mx.distributed.recv(shape=(1,), dtype=int32, src=prev_rank, group)
   return int(sampled_arr.item())

middle rank k (0 < k < N-1):
   x = recv_activation(template=zeros((1,1,H)), src=prev_rank, group)
   for layer, cache in zip(my_layers, kv_caches):
       x = layer(x, cache=cache)
   send_activation(x, next_rank, group)
   return None
   # Middle ranks do NOT relay the sampled token back to rank 0.
   # The last rank sends the token directly to rank 0 via ring closure.

last rank N-1:
   x = recv_activation(template, src=prev_rank, group)
   for layer, cache in zip(my_layers, kv_caches):
       x = layer(x, cache=cache)
   x = norm(x)
   if sharded.tied_lm_head:
       logits = sharded.embed.as_linear(x)         # tied embedding (Qwen-style)
   else:
       logits = sharded.lm_head(x)                 # untied lm_head
   sampled = argmax(logits[:, -1, :]).astype(int32)
   send_activation(sampled, dst=next_rank, group)  # dst = (N-1+1) % N = 0 — ring closure
   return None
```

**Crucial — ring closure is the ONLY backward hop:** rank N-1 sends the sampled token directly to rank 0 because `(N-1 + 1) % N == 0` and `0` is adjacent to `N-1` in the ring. No relay is needed; middle ranks must NOT call recv/send for the sampled token, or they will block forever (rank 0 never sends a token — it's the consumer, not the producer).

The template tensor for recv: hidden_size and dtype must match the activation. Compute it once from `sharded.config.hidden_size` and `sharded.config.torch_dtype` (or however mlx-lm represents it).

### 3. Tests — `tests/test_pipeline.py`

All tests use the small model from plan 04 (`Qwen2.5-0.5B-Instruct-4bit`).

**Critical correctness test (integration, marked):**
- Run 1: single-process baseline. Use `mlx_lm.generate(model, tokenizer, prompt, max_tokens=10)` directly, capture the output tokens.
- Run 2: spawn `mlx.launch -n 2` with a test entry that loads the same model, shards it 12/12, runs prefill + 10 decode steps via your `pipeline_step_*` functions, captures the tokens on rank 0.
- **Assert the two token sequences are identical.** (Greedy sampling, deterministic.)
- Same test with `-n 3` (8/8/8 split) — same tokens.

This is the linchpin test. If this passes, pipeline-parallel is real.

**Other tests:**
- `next_rank`/`prev_rank` invariants (parametrize).
- `make_kv_caches` returns a cache per local layer.
- KV caches grow by 1 entry per decode step (inspect cache.offset or equivalent).

## Acceptance

- `pytest tests/test_pipeline.py -v -m integration` — all green on a Mac with `mlx.launch`.
- The 2-rank and 3-rank tests produce the same token sequence as the 1-process baseline. (Token-for-token identical.)
- `ruff check dserve/parallel/ dserve/transport.py` — clean.

## Out of scope

- Continuous batching (plan 07) — pipeline_step operates on one sequence at a time for now.
- Non-greedy sampling.
- Tensor parallel (Phase 2).
- Error recovery (a recv timeout currently kills the process; that's fine for v0).

## Notes for the implementer

- The ring-backend send/recv constraint is the single most likely place this breaks. Add an `assert` at the top of `send_activation` that checks `dst == next_rank(my, n)` when backend is "ring". Catching this early is much nicer than a cryptic mlx error.
- **Deadlock to avoid:** an earlier draft of this plan had middle ranks recv/send the sampled token along the ring as an "ack." That deadlocks for N >= 3 because rank 0 never sends a token (it's the consumer), so middle ranks block forever on `recv` from `prev_rank`. Middle ranks must finish after sending their activation forward — no token relay.
- **Tied vs untied LM head:** the last rank's projection differs depending on whether the model ties embedding and unembedding weights. Branch on `sharded.tied_lm_head` (set by `shard_model` in plan 04). For tied: `sharded.embed.as_linear(x)`. For untied: `sharded.lm_head(x)`. When `tied_lm_head` is true, `shard_model` keeps `embed_tokens` on the last rank in addition to rank 0; verify this when you read the updated plan 04.
- KV cache lifetime: caches must persist across decode steps for the same sequence. The Batcher (plan 07) will own them. For tests, just keep them as local variables.
- `mx.eval()` after `send` to ensure the data is actually pushed. Read mlx-lm's sharded_generate.py if unsure about lazy-eval timing.
- Don't add timeouts on send/recv — if a rank dies, we want the whole thing to die. Liveness is the user's problem.
