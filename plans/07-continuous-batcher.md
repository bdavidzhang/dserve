# Plan 07 — Continuous batcher

## Context

You're building the layer that sits between the HTTP request handler (plan 06) and the pipeline forward (plan 05). It owns the in-flight sequences, their KV caches, and the generation loop.

**v0 is intentionally simple — serial per-request stepping inside a single asyncio task.** True multi-request batching (running multiple sequences through one forward step) is a follow-up; the *interface* should make that upgrade possible without rewriting consumers.

**Read first:**
- `docs/architecture.md` — §"Single request lifecycle"
- `dserve/parallel/pipeline.py` (plan 05) — you call `pipeline_step_prefill` and `pipeline_step_decode`
- `dserve/model/adapt.py` (plan 04) — you hold a `ShardedModel`

**Depends on:** plans 04, 05, 06.
**Blocks:** plan 08.

## Deliverables

### 1. `dserve/serving/batch.py`

```python
import asyncio
from dataclasses import dataclass, field
from typing import AsyncIterator
from mlx_lm.models.cache import KVCache

@dataclass
class Sequence:
    seq_id: int
    prompt_tokens: list[int]
    max_tokens: int
    generated: list[int] = field(default_factory=list)
    kv_caches: list[KVCache] = field(default_factory=list)
    out_queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    eos_token_id: int | None = None
    done: bool = False
    finish_reason: str | None = None  # "stop" | "length" | None while running

class Batcher:
    """Owns active sequences and drives the generation loop.

    Coordinator (rank 0) only. Worker ranks have their own minimal loop
    (see worker_loop below) that participates in pipeline_step calls.
    """

    def __init__(self, sharded: ShardedModel, group, *, max_concurrent: int = 8):
        ...

    async def submit(self, prompt_tokens: list[int], *, max_tokens: int,
                     eos_token_id: int | None) -> AsyncIterator[int]:
        """Register a sequence; yield tokens as they're generated.

        The async iterator ends when the sequence finishes (EOS, max_tokens,
        or any error). The last item before the iterator ends is the EOS
        token if the model emitted one.
        """

    async def _ensure_loop(self):
        """Start the generation loop if not already running."""

    async def _run_loop(self):
        """Loop: as long as there are active sequences, do one round-robin
        step over them. v0: per-sequence prefill then decode steps.
        v1: batch multiple decodes into one forward step.
        """
```

Algorithm for `_run_loop` (v0):

```
while active sequences exist:
    for seq in list(self.active):
        if seq.done: continue
        if not seq.kv_caches:
            seq.kv_caches = make_kv_caches(sharded)
            # prefill (all prompt tokens)
            for tok in seq.prompt_tokens:
                _ = pipeline_step_decode(sharded, tok, seq.kv_caches, group)
                # discard intermediate logits; only last matters
            last = seq.prompt_tokens[-1]
        else:
            last = seq.generated[-1] if seq.generated else seq.prompt_tokens[-1]
        next_tok = pipeline_step_decode(sharded, last, seq.kv_caches, group)
        seq.generated.append(next_tok)
        await seq.out_queue.put(next_tok)
        if next_tok == seq.eos_token_id:
            seq.done = True
            seq.finish_reason = "stop"
        elif len(seq.generated) >= seq.max_tokens:
            seq.done = True
            seq.finish_reason = "length"
        if seq.done:
            await seq.out_queue.put(None)  # sentinel
            self.active.remove(seq)
    await asyncio.sleep(0)  # yield to event loop
```

Important: `pipeline_step_decode` is synchronous (it calls `mx.distributed.send`). Wrap calls in `await asyncio.to_thread(...)` so the asyncio event loop isn't blocked while waiting for mx ops.

### 2. Worker rank loop (also in `dserve/serving/batch.py`)

Workers (non-rank-0) don't have HTTP. They sit in a loop calling `pipeline_step_decode` to participate in whatever the coordinator drives.

```python
def worker_loop(sharded: ShardedModel, group, *, eos_signal_token: int = -1):
    """Run forever; each iteration is one pipeline_step_decode participation.

    Termination: the coordinator broadcasts a sentinel (the literal int -1 in
    the token slot) when it wants workers to exit. Use mx.distributed.all_sum
    of a flag instead if -1 collides with real tokens.
    """
    while True:
        kv_caches = ???  # workers don't know which sequence they're servicing
        ...
```

**Subtlety:** in a real continuous-batcher world, the coordinator needs to tell workers which KV cache slot to use. For v0 with one-sequence-at-a-time, this simplifies: workers maintain one KV cache list and reset it when the coordinator signals "new sequence."

Coordinator → worker protocol (over an existing all_sum / broadcast):
- Each step, coordinator broadcasts a 2-element int32 vector: `[command, payload]`
  - command=0: continue decode; payload ignored
  - command=1: new sequence; payload=seq_len_for_prefill (workers reset caches)
  - command=2: shutdown
- Workers all_sum or broadcast-recv this, then proceed

Spec out this protocol clearly in the code, and implement the simplest version that gets the e2e test passing. The exact mechanism is up to you; document it in a docstring at the top of the worker loop.

### 3. Tests — `tests/test_batch.py`

**Unit-ish tests** (mock pipeline_step):

- Replace `pipeline_step_decode` with a stub via dependency injection — e.g., the Batcher accepts a `step_fn` callable. Stub yields tokens from a predefined list.
- Submit 1 sequence with prompt `[1,2,3]`, max_tokens=5, EOS=42. Stub returns `[10, 11, 12, 13, 42]`. Assert `out_queue` yields `[10, 11, 12, 13, 42, None]` and `finish_reason == "stop"`.
- Submit 4 concurrent sequences with different prompts; each stub generates a distinguishable sequence (e.g., based on prompt hash). Assert each request gets *its own* tokens in order.
- Max-tokens termination: prompt yields >max_tokens tokens; stub never emits EOS; sequence terminates with `finish_reason == "length"`.
- Sequences are removed from `active` once done.

**Integration test (marked):**

- Spawn 2-rank cluster, small model. Coordinator runs Batcher with a single request, workers run `worker_loop`. Coordinator gets 10 tokens. Asserts non-empty output and that workers exit cleanly when coordinator signals shutdown.

## Acceptance

- `pytest tests/test_batch.py -v` — unit tests pass without MLX.
- `pytest tests/test_batch.py -v -m integration` — passes with `mlx.launch -n 2`.
- `ruff check dserve/serving/batch.py` — clean.
- The Batcher's public API is async-iterator-based, so the HTTP layer in plan 06 can stream from `Batcher.submit(...)` directly.

## Out of scope

- True batched forward (running multiple sequences through one decode step). Document the spot in `_run_loop` where v1 would batch.
- Chunked prefill.
- Speculative decoding / draft model.
- Multi-coordinator failover.

## Notes for the implementer

- Make `pipeline_step_decode` (and `make_kv_caches`) **injectable** in the Batcher constructor. The constructor can default to the real functions, but tests pass in fakes. This is the cleanest way to test the orchestration logic without MLX.
- `await asyncio.to_thread(pipeline_step_decode, ...)` keeps the event loop responsive. Confirm this actually parallelizes with HTTP — start a long generation, hit `/healthz` from another client, verify the healthz returns instantly.
- The worker shutdown protocol is the hardest part of this plan. Do the simplest thing — even a "shutdown" file on disk that all ranks `os.path.exists` between steps would work for v0. Prefer in-band signaling though.
- Don't over-abstract the Sequence dataclass. Add fields as needed; resist factory patterns.
