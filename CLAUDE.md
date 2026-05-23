# Claude operating notes for `dserve`

This file is the orientation pack for a Claude session that has not seen this codebase before. Read it first, then follow the pointers below. Do not duplicate what is already in the docs; treat this as the map.

## What this project is

A weekend project to pool several Apple Silicon Macs into one logical MLX inference cluster, exposing an OpenAI-compatible HTTP API on the coordinator. Phase 1 (current) targets pipeline-parallel serving of models like `mlx-community/gpt-oss-20b-MXFP4-Q4`. Verified token-for-token against `mlx_lm.generate_step` on Qwen2.5-0.5B-Instruct-4bit across two and three ranks.

## Reading order before doing anything

1. `README.md` for the user-facing pitch and quick-start commands.
2. `docs/architecture.md` for the design and topology. This is the source of truth for how the system fits together.
3. `docs/mlx-reference.md` for the MLX / mlx-lm / Thunderbolt API facts. Backends, primitives, model repos, IP setup. Verified against current docs.
4. `plans/AGENT.md` for the operating manual that every implementation agent followed. It still applies to any new work.
5. `plans/01-...md` through `plans/08-...md` in order if you want to see how each module was specified.

When in doubt, the docs win over this file, and the code wins over the docs.

## How development happens here

This project was built using a multi-agent workflow: the user is the **overseer**, and they dispatch coding agents to one numbered plan at a time. Each agent works in isolation, runs its own tests, and hands back a structured report. The overseer reads the diff, runs the tests on real MLX hardware, and either greenlights or sends feedback. The overseer also fixes specs when they turn out to be wrong (this happened twice in v0).

**If the user asks you to make a code change directly, that is fine.** If the user asks you to dispatch new work to an agent, write a new plan in `plans/` first, modeled on the existing ones, and the user will dispatch it. Do not write code that contradicts a plan without updating the plan first.

The conventions enforced on coding agents (live in `plans/AGENT.md`) apply to you too if you are editing code: do exactly what is asked, tests must fail if you delete the implementation, do not modify files outside scope, stop and flag contradictions instead of guessing.

## Where to run things

There is a working venv at `/private/tmp/dserve-plan01-venv/` that has `mlx`, `mlx_lm`, `dserve` installed and `mlx.launch` on its `bin/`. Use it for verification:

```bash
PATH=/private/tmp/dserve-plan01-venv/bin:$PATH \
  /private/tmp/dserve-plan01-venv/bin/pytest tests/ -v
```

Without that `PATH` prefix, integration tests skip because they call `shutil.which("mlx.launch")`. Full suite should show 64 passed.

If that venv ever gets deleted, rebuild with `python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"` in the project root. The user's own working venv is also fine; the `/private/tmp` one is just convenient for me.

## Technical gotchas that aren't obvious from reading the code

These all bit during v0 development. They are documented in `docs/blog-post.md` at narrative length; this is the cheat sheet.

**`mlx.launch` argv shape.** The first positional after the flags is the script, not `python script`. Use `mlx.launch --python <pyexe> -n N <script.py> args...`. Passing `mlx.launch -n N python script.py` makes mlx.launch try to interpret the python binary as a Python source file and you get a baffling `SyntaxError: Non-UTF-8 code...`. The launcher in `dserve/launcher.py` already does this correctly.

**Ring backend send/recv adjacency.** `mlx.distributed.send(arr, dst)` on the ring backend only works if `dst` is `(rank+1) % size`, and `recv` only from `(rank-1) % size`. This is fine for pipeline parallel (activations only flow forward) and for the ring-closure hop from the last rank back to rank 0. It rules out arbitrary all-to-all, which means tensor parallel needs jaccl. `dserve/transport.py` asserts this on send.

**Tied vs untied LM head.** Qwen 2.5 (and other small models) tie the embedding and unembedding weights and project via `model.embed_tokens.as_linear(x)`. They have no outer `lm_head` attribute. Llama-class and gpt-oss are untied with a real `model.lm_head`. `dserve/model/adapt.py` detects this with `not hasattr(full_model, "lm_head")` and stores the flag on `ShardedModel.tied_lm_head`. `dserve/parallel/pipeline.py`'s last-rank projection branches on this flag. If you add support for a new model family and the projection looks wrong, check this first.

**4-bit matmul ordering can flip argmax.** `model(prompt)` and `model(prompt[:-1])` followed by `model(prompt[-1:])` are mathematically equivalent (causal attention) but NOT bit-identical on quantized weights. The rounding accumulates differently, the logits drift by a tiny amount, and argmax over a vocab of ~150k can flip. The pipeline prefill in `dserve/parallel/pipeline.py` matches `generate_step`'s two-phase structure (warm with `prompt[:-1]`, then logits from `prompt[-1:]`) for exactly this reason. If a token-for-token comparison ever regresses, check that the prefill structure hasn't been "simplified" back to a single pass.

**`all_sum` as a broadcast.** The coordinator-to-worker command protocol in `dserve/serving/batch.py` uses `mx.distributed.all_sum` of a `[command, payload]` int32 vector to broadcast from rank 0. Rank 0 contributes the real values, every other rank contributes zeros, the sum equals the original. Cleaner than a dedicated broadcast op since it works through the existing primitive.

**JACCL needs a full mesh.** The Thunderbolt RDMA backend (`jaccl`) requires every Mac to have a TB cable to every other Mac. Practical up to about four nodes given TB port counts. For more nodes use `ring` over IP-over-Thunderbolt. The architecture doc covers this.

**`mlx.launch` always SSHes.** Even for a single-peer localhost config, mlx.launch goes through SSH to spawn ranks. macOS requires Remote Login enabled (System Settings > General > Sharing) and passwordless SSH set up (`ssh-copy-id $USER@localhost`). See README quick start. This is a known papercut; a v0.1 follow-up would detect loopback-only configs and bypass SSH by calling `mlx.launch -n N` without `--hostfile`.

## Project state and known v0 limits

Everything in the architecture doc's "Five pillars" works. 64 tests pass. The CLI is real: `dserve up | serve | status | down`. End-to-end smoke test brings up a two-rank cluster on localhost, hits HTTP, tears down.

**Deferred (don't propose these as bugs):**

- Tensor parallelism. `dserve/parallel/tensor.py` is an empty stub. Only pipeline is implemented.
- True concurrent batching across multiple in-flight requests in multi-rank mode. `Batcher.max_concurrent` is forced to 1 when `world_size > 1` because the worker protocol holds one KV cache slot at a time. Single-rank mode allows full concurrency, which is why the batcher unit tests can use `asyncio.gather` on multiple submits.
- MoE expert parallelism. gpt-oss-20b/120b are MoE; current sharding replicates all experts on every rank (memory-inefficient but correct).
- Graceful peer-loss handling. A peer dropping kills the cluster; user restarts.
- Authentication. LAN-only, no API keys. Do not expose to the internet.
- Auto-detection of loopback-only configs to skip SSH for single-Mac runs.

## File layout one-liner

```
dserve/{cli,config,cluster,launcher,shard_plan,transport}.py
dserve/parallel/{pipeline.py, tensor.py [stub]}
dserve/model/{loader.py, adapt.py}
dserve/serving/{api.py, batch.py, stream.py}
tests/test_<module>.py  (mirrors source)
tests/_<name>_entry.py  (mlx.launch target scripts, not run as pytest)
```

`cluster.toml` is gitignored. Per-cluster config lives outside the repo.

## Conventions in this repo

- Python 3.11+ (`X | None`, `list[int]`, etc.)
- Pydantic v2 with `extra="forbid"` on all config models
- Tests that need real MLX are marked `@pytest.mark.integration`
- Dependency injection in `Batcher` (`step_fn`, `prefill_fn`, `make_kv_caches_fn`, `sample_fn`, `command_fn`) so unit tests run without MLX
- Docstrings only where they add information beyond the signature; no narrative comments
- No emojis, no em-dashes in docs (user preference)
- `cluster.toml` is gitignored, `cluster.toml.example` is checked in
- `ruff check` clean across `dserve/` and `tests/`

## What the user might ask next

Common requests, in rough order of likelihood:

- **"Run dserve and let's debug it."** Check `~/code/projects/tools/distributed_serve/my-cluster.toml` (or wherever they put it). Confirm SSH to localhost works (`ssh $USER@localhost echo ok`). Then `dserve up my-cluster.toml` should bring up rank 0 and serve on `:8000`.
- **"Add tensor parallelism."** This is a real Phase 2 plan. Use JACCL backend. Touches `dserve/parallel/tensor.py` (currently empty), `dserve/shard_plan.py` (add tensor-aware plan), and `dserve/parallel/pipeline.py` (allow hybrid). Write a numbered plan in `plans/` first.
- **"Why is X slow?"** Likely candidates: network throughput (WiFi vs TB), thermal throttling on MacBooks, sub-optimal sharding for heterogeneous Macs, quantization choice (Q4 vs Q8). No profiling infrastructure exists yet; would need to add it.
- **"Can it serve <model>?"** Anything `mlx_lm.load` accepts should work. The adapt layer handles tied and untied LM heads. MoE works but doesn't shard experts. Check `docs/mlx-reference.md` for the mlx-community gpt-oss repos.

## Memory

The user has an auto-memory directory for this project at `/Users/zhangbocheng/.claude/projects/-Users-zhangbocheng-code-projects-tools-distributed-serve/memory/` with notes on their role and the project framing. That's loaded into context separately; you don't need to read it manually unless something looks stale.
