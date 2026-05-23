"""Continuous batcher for coordinator-side generation."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mlx_lm.models.cache import KVCache

COMMAND_CONTINUE = 0
COMMAND_NEW_SEQUENCE = 1
COMMAND_SHUTDOWN = 2


@dataclass
class Sequence:
    seq_id: int
    prompt_tokens: list[int]
    max_tokens: int
    generated: list[int] = field(default_factory=list)
    kv_caches: list[KVCache] = field(default_factory=list)
    out_queue: asyncio.Queue[int | None] = field(default_factory=asyncio.Queue)
    eos_token_id: int | None = None
    done: bool = False
    finish_reason: str | None = None
    prefilled: bool = False
    error: BaseException | None = None


StepFn = Callable[[Any, int | None, list["KVCache"], Any], int | None]
PrefillFn = Callable[[Any, list[int], list["KVCache"], Any], Any]
MakeKvCachesFn = Callable[[Any], list["KVCache"]]
SampleFn = Callable[[Any], int]
CommandFn = Callable[[int, int, Any], tuple[int, int]]


class Batcher:
    """Owns active sequences and drives the generation loop."""

    def __init__(
        self,
        sharded,
        group,
        *,
        max_concurrent: int = 8,
        step_fn: StepFn | None = None,
        prefill_fn: PrefillFn | None = None,
        make_kv_caches_fn: MakeKvCachesFn | None = None,
        sample_fn: SampleFn | None = None,
        command_fn: CommandFn | None = None,
    ):
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")

        self.sharded = sharded
        self.group = group
        self.max_concurrent = 1 if _group_size(group) > 1 else max_concurrent
        self.step_fn = step_fn or _default_step_fn
        self.prefill_fn = prefill_fn or (_noop_prefill if step_fn is not None else _default_prefill_fn)
        self.make_kv_caches_fn = make_kv_caches_fn or (
            _empty_kv_caches if step_fn is not None else _default_make_kv_caches
        )
        self.sample_fn = sample_fn or _default_sample_fn
        self.command_fn = command_fn or _sync_worker_command

        self.active: list[Sequence] = []
        self.completed: list[Sequence] = []
        self._next_seq_id = 0
        self._loop_task: asyncio.Task[None] | None = None

    async def submit(
        self,
        prompt_tokens: list[int],
        *,
        max_tokens: int,
        eos_token_id: int | None,
    ) -> AsyncIterator[int]:
        """Register a sequence and yield generated tokens."""

        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")

        while len(self.active) >= self.max_concurrent:
            await asyncio.sleep(0)

        seq = Sequence(
            seq_id=self._next_seq_id,
            prompt_tokens=list(prompt_tokens),
            max_tokens=max_tokens,
            eos_token_id=eos_token_id,
        )
        self._next_seq_id += 1
        self.active.append(seq)
        await self._ensure_loop()

        try:
            while True:
                item = await seq.out_queue.get()
                if item is None:
                    break
                yield item
        finally:
            if not seq.done:
                seq.done = True
                _remove_if_present(self.active, seq)

    async def _ensure_loop(self) -> None:
        """Start the generation loop if not already running."""

        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(self._run_loop())

    async def _run_loop(self) -> None:
        """Run one serial round-robin generation step per active sequence."""

        while self.active:
            for seq in list(self.active):
                if seq.done:
                    continue

                try:
                    emitted_from_prefill = False
                    if not seq.prefilled:
                        emitted_from_prefill = await self._prefill(seq)

                    if not seq.done and not emitted_from_prefill:
                        await self._decode(seq)
                except Exception as exc:
                    seq.error = exc
                    await self._finish(seq, None)

            await asyncio.sleep(0)

    async def shutdown_workers(self, *, eos_signal_token: int = -1) -> None:
        """Signal non-coordinator ranks running worker_loop to exit."""

        await self._send_worker_command(COMMAND_SHUTDOWN, eos_signal_token)

    async def _prefill(self, seq: Sequence) -> bool:
        seq.kv_caches = await asyncio.to_thread(self.make_kv_caches_fn, self.sharded)
        seq.prefilled = True

        await self._send_worker_command(COMMAND_NEW_SEQUENCE, len(seq.prompt_tokens))
        prefill_result = await asyncio.to_thread(
            self.prefill_fn,
            self.sharded,
            seq.prompt_tokens,
            seq.kv_caches,
            self.group,
        )
        if prefill_result is None:
            return False

        token = await asyncio.to_thread(self.sample_fn, prefill_result)
        await self._emit(seq, token)
        return True

    async def _decode(self, seq: Sequence) -> None:
        last_token = seq.generated[-1] if seq.generated else seq.prompt_tokens[-1]
        await self._send_worker_command(COMMAND_CONTINUE, 0)
        next_token = await asyncio.to_thread(
            self.step_fn,
            self.sharded,
            last_token,
            seq.kv_caches,
            self.group,
        )
        if next_token is None:
            raise RuntimeError("coordinator pipeline step returned None")
        await self._emit(seq, next_token)

    async def _emit(self, seq: Sequence, token: int) -> None:
        seq.generated.append(token)
        await seq.out_queue.put(token)

        if token == seq.eos_token_id:
            await self._finish(seq, "stop")
        elif len(seq.generated) >= seq.max_tokens:
            await self._finish(seq, "length")

    async def _finish(self, seq: Sequence, reason: str | None) -> None:
        if seq.done:
            return

        seq.done = True
        seq.finish_reason = reason
        _remove_if_present(self.active, seq)
        self.completed.append(seq)
        await seq.out_queue.put(None)

    async def _send_worker_command(self, command: int, payload: int) -> None:
        if _group_size(self.group) == 1:
            return

        await asyncio.to_thread(self.command_fn, command, payload, self.group)


def worker_loop(
    sharded,
    group,
    *,
    eos_signal_token: int = -1,
    step_fn: StepFn | None = None,
    prefill_fn: PrefillFn | None = None,
    make_kv_caches_fn: MakeKvCachesFn | None = None,
    command_fn: CommandFn | None = None,
) -> None:
    """Participate in coordinator-driven pipeline steps on worker ranks.

    Protocol: each iteration begins with a rank-0 command broadcast implemented
    as an all_sum over a two-int vector. command=1 resets this worker's single
    KV cache slot and runs pipeline prefill for the new sequence, command=0 runs
    one decode step, and command=2 exits. v0 supports one distributed sequence
    at a time; the coordinator Batcher enforces max_concurrent=1 for multi-rank
    groups.
    """

    step = step_fn or _default_step_fn
    prefill = prefill_fn or _default_prefill_fn
    make_kv_caches = make_kv_caches_fn or _default_make_kv_caches
    command = command_fn or _sync_worker_command

    kv_caches: list[Any] = []
    while True:
        op, payload = command(0, 0, group)
        if op == COMMAND_SHUTDOWN or payload == eos_signal_token:
            return
        if op == COMMAND_NEW_SEQUENCE:
            kv_caches = make_kv_caches(sharded)
            prefill(sharded, [], kv_caches, group)
        elif op == COMMAND_CONTINUE:
            if not kv_caches:
                kv_caches = make_kv_caches(sharded)
            step(sharded, None, kv_caches, group)
        else:
            raise RuntimeError(f"unknown worker command {op}")


def signal_worker_shutdown(
    group,
    *,
    eos_signal_token: int = -1,
    command_fn: CommandFn | None = None,
) -> None:
    """Synchronously signal worker_loop ranks to exit."""

    if _group_size(group) == 1:
        return
    (command_fn or _sync_worker_command)(COMMAND_SHUTDOWN, eos_signal_token, group)


def _default_step_fn(sharded, next_token: int | None, kv_caches: list[Any], group):
    from dserve.parallel.pipeline import pipeline_step_decode

    return pipeline_step_decode(sharded, next_token, kv_caches, group)


def _default_prefill_fn(sharded, prompt_tokens: list[int], kv_caches: list[Any], group):
    from dserve.parallel.pipeline import pipeline_step_prefill

    return pipeline_step_prefill(sharded, prompt_tokens, kv_caches, group)


def _default_make_kv_caches(sharded) -> list[Any]:
    from dserve.parallel.pipeline import make_kv_caches

    return make_kv_caches(sharded)


def _default_sample_fn(logits) -> int:
    import mlx.core as mx

    sampled = mx.argmax(logits, axis=-1).astype(mx.int32)
    mx.eval(sampled)
    return int(sampled.item())


def _sync_worker_command(command: int, payload: int, group) -> tuple[int, int]:
    import mlx.core as mx

    if _group_size(group) == 1:
        return command, payload

    if group.rank() == 0:
        contribution = mx.array([command, payload], dtype=mx.int32)
    else:
        contribution = mx.zeros((2,), dtype=mx.int32)

    result = mx.distributed.all_sum(contribution, group=group)
    mx.eval(result)
    return int(result[0].item()), int(result[1].item())


def _noop_prefill(sharded, prompt_tokens: list[int], kv_caches: list[Any], group):
    return None


def _empty_kv_caches(sharded) -> list[Any]:
    return []


def _group_size(group) -> int:
    return group.size() if hasattr(group, "size") else 1


def _remove_if_present(items: list[Sequence], seq: Sequence) -> None:
    try:
        items.remove(seq)
    except ValueError:
        pass
