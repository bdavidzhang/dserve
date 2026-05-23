# dserve — distributed MLX serving across Macs

Weekend project: pool several Apple Silicon Macs into one logical inference cluster using `mlx.distributed`. Serve large models (Phase 1: gpt-oss-20b; Phase 2: gpt-oss-120b) that don't fit on a single machine.

## Status

Scaffold. Implementation is broken into eight tasks under `plans/`, each a self-contained prompt for a coding agent.

## Quick links

- `docs/architecture.md` — design overview
- `docs/mlx-reference.md` — MLX / mlx-lm / Thunderbolt facts (verified against current docs)
- `plans/` — coding-agent prompts (numbered, execute in order)
- `cluster.toml.example` — copy to `cluster.toml`, fill in peers

## Intended runtime shape

```
dserve up cluster.toml          # launches the cluster via mlx.launch
dserve status                   # ranks alive, model loaded, throughput
curl localhost:8000/v1/chat/completions ...   # OpenAI-compatible
dserve down                     # tear down
```
