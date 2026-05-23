# dserve — Architecture

## Goal

Pool 2+ Apple Silicon Macs into one logical MLX inference cluster, exposing an OpenAI-compatible HTTP API on the coordinator. Phase 1 model: `mlx-community/gpt-oss-20b-MXFP4-Q4`.

## Topology

```
              ┌──────────────────────────────┐
              │  Client (curl / app / IDE)   │
              └──────────────┬───────────────┘
                             │ HTTP (OpenAI-compatible)
              ┌──────────────▼───────────────┐
              │  Coordinator Mac (rank 0)    │
              │   • HTTP + tokenizer         │
              │   • Continuous batcher       │
              │   • Holds shard 0            │
              └──────────────┬───────────────┘
                             │  mlx.distributed
 ┌───────────────────────────┼───────────────────────────┐
 ▼                           ▼                           ▼
[Mac 1 / rank 1]  ────▶  [Mac 2 / rank 2]  ────▶  [Mac N / rank N]
                pipeline activations flow forward; ring back to rank 0
```

## Five pillars

1. **Discovery & init** — manual `cluster.toml` (peers, mem, backend). Launcher generates `hosts.json` and invokes `mlx.launch`.
2. **Parallelism strategy** — pick at deploy time:
   - *Pipeline parallel* (WiFi / IP-over-TB): each rank owns contiguous layers, activations cross the wire per token.
   - *Tensor parallel* (JACCL over Thunderbolt mesh): per-layer all-reduce; only viable with fast interconnect.
   - *Hybrid*: TP within Thunderbolt-paired duos, PP across duos.
3. **Sharding plan** — proportional to `peer.mem_gb` (heterogeneous Macs are the realistic case).
4. **Serving layer** — FastAPI `/v1/chat/completions`, SSE streaming, continuous batching, per-rank KV cache.
5. **Failure handling** — v0: peer drops ⇒ cluster restart. v1: graceful drain + reshard. Out of scope for weekend.

## What we build vs. what we borrow

| Concern                      | Source            |
|------------------------------|-------------------|
| Tokenizer, weights, sampler  | `mlx-lm` (`mlx_lm.load`, `mlx_lm.sample_utils`) |
| Distributed primitives       | `mlx.core.distributed` (`init`, `send`, `recv`, `all_sum`, `all_gather`) |
| Launcher                     | `mlx.launch` (we generate the hostfile) |
| HTTP server, batcher, CLI    | **ours** |
| Pipeline forward pass        | **ours** (for learning) — reference: `mlx_lm/examples/sharded_generate.py` |
| Tensor-parallel forward      | **ours** (Phase 2) |

Principle: borrow everything *model*-shaped, write everything *coordination*-shaped.

## Module layout

```
dserve/
├── cli.py              # click commands: up / serve / down / status
├── config.py           # cluster.toml → ClusterConfig (pydantic)
├── cluster.py          # mlx.distributed.init + healthcheck
├── shard_plan.py       # pure: peers + num_layers → layer→rank map
├── launcher.py         # writes hosts.json, exec mlx.launch
├── transport.py        # send/recv wrappers (ring vs jaccl)
├── parallel/
│   ├── pipeline.py     # pipeline forward pass
│   └── tensor.py       # tensor parallel forward (Phase 2)
├── model/
│   ├── loader.py       # wraps mlx_lm.load
│   └── adapt.py        # full model → ShardedModel for this rank
└── serving/
    ├── api.py          # FastAPI app
    ├── batch.py        # continuous batcher
    └── stream.py       # SSE encoder
```

## Cold-start sequence

```
t=0   dserve up cluster.toml on coordinator
t=1   launcher writes hosts.json, exec mlx.launch --backend X --hostfile ...
t=2   each rank calls mlx.distributed.init(); healthcheck
t=3   rank 0 broadcasts shard plan
t=4   each rank calls mlx_lm.load(), keeps only its layers, frees rest
t=5   warmup forward pass (1 token)
t=6   coordinator opens FastAPI on :8000
```

## Single request lifecycle (pipeline mode)

```
[1] POST /v1/chat/completions       → coordinator
[2] tokenize on rank 0
[3] enqueue into continuous batcher
[4] per token:
       rank 0:    embed → fwd shard 0 → send activations to rank 1
       rank k:    recv  → fwd shard k → send to rank k+1
       rank N-1:  recv  → fwd shard N-1 → lm_head → sample → return token to rank 0
[5] rank 0 emits token over SSE
[6] EOS or max_tokens → finalize stream
```

## MoE specifics (gpt-oss)

- gpt-oss-20b has ~21B params total but only ~3.6B active per token. Memory still scales with total → must shard.
- Phase 1: replicated routing — each rank holds full layers (including all their experts). Router runs locally.
- Phase 3 (optional): expert parallelism — split experts across ranks, route activations to expert-owners. Only viable on Thunderbolt + JACCL.

## Explicitly out of scope (v0)

- AuthN / authZ — LAN-only
- Multi-tenancy beyond continuous batching
- Persistent KV cache across restarts
- Heterogeneous quantization across ranks
- Thermal throttling modeling
