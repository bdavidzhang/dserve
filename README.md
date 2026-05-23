# dserve

Pool several Apple Silicon Macs into one logical MLX inference cluster, exposing an OpenAI-compatible HTTP API on the coordinator. Serve models that do not fit on any single machine in your house.

```
              ┌──────────────────────────────┐
              │  Client (curl / SDK / IDE)   │
              └──────────────┬───────────────┘
                             │ HTTP (OpenAI-compatible)
              ┌──────────────▼───────────────┐
              │  Coordinator Mac (rank 0)    │
              │   • HTTP + tokenizer         │
              │   • Continuous batcher       │
              │   • Holds layer shard 0      │
              └──────────────┬───────────────┘
                             │  mlx.distributed
 ┌───────────────────────────┼───────────────────────────┐
 ▼                           ▼                           ▼
[Mac 1 / rank 1]  ────▶  [Mac 2 / rank 2]  ────▶  [Mac N / rank N]
        pipeline activations flow forward;
        last rank closes the ring back to rank 0
```

The transformer layers are sharded across the cluster in proportion to each Mac's memory. Pipeline parallelism: activations flow forward through the ring on every token, the last rank computes logits and samples, the sampled token returns to the coordinator via the ring closure, and the coordinator streams it out to whoever is connected. Any OpenAI-compatible client works with a base URL change.

## Status

Working v0. 64 tests passing, including a token-for-token correctness check against `mlx_lm.generate_step` on a real model running across two and three ranks. The end-to-end smoke test brings up a two-rank cluster, hits `/v1/chat/completions` (streaming and non-streaming), tears down. Verified on Qwen2.5-0.5B-Instruct-4bit; should run any MLX model `mlx_lm.load` accepts.

## Quick links

- `docs/architecture.md`: design overview, sequence diagrams, pillars
- `docs/mlx-reference.md`: MLX, mlx-lm, and Thunderbolt facts verified against current docs
- `docs/blog-post.md`: development notes, surprises, things learned
- `plans/`: the eight numbered plans that built this, plus `AGENT.md`
- `cluster.toml.example`: copy to `cluster.toml`, fill in peers

## Quick start

### Prerequisite: enable passwordless SSH (even for single-Mac smoke tests)

`mlx.launch` uses SSH to spawn ranks on each peer, and it does this even when the peer is `localhost`. macOS ships with the SSH server off by default, so before you run `dserve up` for the first time on a given Mac, do the following:

1. Turn on Remote Login: System Settings > General > Sharing > Remote Login. Toggle on.
2. Set up a key if you don't have one: `ssh-keygen -t ed25519` (accept defaults; if you already have a key, do NOT overwrite it).
3. Authorize the key for yourself: `ssh-copy-id $USER@localhost`. The first time it will prompt for the host fingerprint (accept it) and then your macOS login password (one-time).
4. Verify: `ssh $USER@localhost echo ok` should print `ok` with no password prompt.

For a multi-Mac cluster, do the same `ssh-copy-id $USER@<peer-hostname>` from the coordinator to each peer.

### Single Mac (smoke test)

```bash
pip install -e ".[dev]"
cp cluster.toml.example cluster.toml
# Edit cluster.toml to have one peer: rank 0, role="coordinator", addr="127.0.0.1".
dserve up cluster.toml
```

In another shell:

```bash
curl localhost:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"mlx-community/Qwen2.5-0.5B-Instruct-4bit","messages":[{"role":"user","content":"hi"}],"stream":true}'
```

If `dserve up` exits with `[WARN] Node with rank 0 exited with code 255`, that's almost always SSH. Verify the prerequisite above with `ssh $USER@localhost echo ok` before re-running.

### Multi-Mac (the real thing)

On every Mac that will participate:

1. Install `dserve` and ensure the model is in the Hugging Face cache (`mlx_lm.load` will download it once).
2. Configure System Settings > Network > Thunderbolt Bridge with static IPs such as `169.254.10.<rank+1>`. Subnet `255.255.255.0`. Or skip this and use LAN IPs over WiFi at the cost of throughput.
3. Enable Remote Login (see the prerequisite section above) and authorize the coordinator's SSH key on each peer: from the coordinator, `ssh-copy-id $USER@<peer-hostname>`. Verify each with `ssh $USER@<peer-hostname> echo ok`.

Then on the coordinator only: copy `cluster.toml.example` to `cluster.toml`, fill in real peers, and run `dserve up cluster.toml`. The cluster comes up, HTTP serves on `:8000`, and any OpenAI client pointed at `http://<coordinator>:8000/v1` works.

## Intended runtime shape

```
dserve up cluster.toml          # launches the cluster via mlx.launch
dserve status                   # checks coordinator /healthz
curl localhost:8000/v1/chat/completions ...   # OpenAI-compatible HTTP
dserve down                     # tear down (best-effort SIGTERM)
```

## Backends

`cluster.toml` selects the `mlx.distributed` backend:

- `ring` (default): TCP over whatever interface the IPs resolve to. Works over WiFi, Ethernet, or IP-over-Thunderbolt. Constraint: send and recv only between ranks that are adjacent in the ring.
- `jaccl`: RDMA over Thunderbolt. Low latency, low overhead, but requires a fully-connected mesh of Thunderbolt cables between Macs. Practical up to about four nodes given Thunderbolt port counts.
- `mpi`: full-featured; needs MPI installed separately.

For the typical "two or three Macs in a room with a Thunderbolt chain," `ring` over IP-over-Thunderbolt is the sweet spot. JACCL is the right call if you have the cables for a full mesh.

## What works in v0

- Pipeline-parallel inference across N ranks (tested at N=1, 2, 3).
- OpenAI-compatible HTTP (`/v1/chat/completions` with streaming and non-streaming, `/v1/models`, `/healthz`).
- Heterogeneous Macs. The shard planner reads each peer's `mem_gb` and distributes layers proportionally so a Studio with 64 GB does more work than a MacBook with 32 GB.
- Tied embeddings (Qwen-family) and untied (Llama-class, gpt-oss).
- Continuous batcher with concurrent submissions in single-rank mode; single-sequence in multi-rank mode for now.
- A real `dserve up | serve | status | down` CLI.

## What is deferred (Phase 2)

- Tensor parallelism. Currently only pipeline. JACCL plus a tensor-parallel forward pass should land here.
- Expert parallelism for MoE models. gpt-oss-120b currently replicates all experts on every rank; splitting them is a memory win.
- Graceful peer-loss handling. Today a peer dropping kills the cluster; you restart.
- Authentication. LAN-only, no API keys. Do not expose to the internet.
- True concurrent batching in the multi-rank path. The worker protocol holds one KV cache slot at a time in v0.

## Acknowledgments

This project is mostly possible because Apple's MLX team built `mlx.distributed` (with the ring, MPI, NCCL, and now JACCL backends), the `mlx-community` organization on Hugging Face has shipped hundreds of pre-quantized models including the gpt-oss variants we target, and Hugging Face hosts them. The HTTP shape borrows from `mlx_lm.server`. The pipeline-forward pattern is loosely modeled on `mlx_lm/examples/sharded_generate.py`.

## Reading order if you want to extend this

1. This README.
2. `docs/architecture.md`.
3. `docs/mlx-reference.md`.
4. The numbered plans in `plans/`, in order.
5. The code itself, which is small.
