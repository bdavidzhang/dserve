# MLX / mlx-lm / Thunderbolt — reference

Verified against ml-explore docs and mlx-community/HF as of 2026-05.

## `mlx.core.distributed`

### Initialization

```python
import mlx.core as mx
world = mx.distributed.init(backend="ring")  # or "jaccl" | "mpi" | "any"
rank  = world.rank()
size  = world.size()
```

If called repeatedly without args, returns the already-initialized group.

### Backends

| Backend  | Transport            | When to use                                 | Limitation                          |
|----------|----------------------|---------------------------------------------|-------------------------------------|
| `ring`   | TCP sockets          | WiFi, Ethernet, IP-over-Thunderbolt         | send/recv only between adjacent ranks |
| `jaccl`  | RDMA over Thunderbolt| Multiple Macs in fully-connected TB mesh    | requires fully-connected topology   |
| `mpi`    | MPI                  | Cross-platform clusters                     | extra install                       |
| `nccl`   | NCCL                 | CUDA (not us)                               | n/a                                 |

### Primitives

```python
mx.distributed.all_sum(arr, group=None)             # → arr
mx.distributed.all_gather(arr, group=None)          # → arr stacked along dim 0
mx.distributed.send(arr, dst_rank, group=None)      # blocking-ish
mx.distributed.recv(shape, dtype, src_rank, group=None)
mx.distributed.recv_like(template_arr, src_rank, group=None)
```

Ring caveat: `send(arr, k)` only works if `k == (rank+1) % size`; `recv(..., src=k)` only if `k == (rank-1) % size`.

Operations no-op when `world.size() == 1` — write code as if always distributed; it works single-process.

### Launching

```bash
# Local: 4 processes on this machine
mlx.launch -n 4 my_script.py

# Multi-machine, ring over TCP
mlx.launch --backend ring --hostfile hosts.json my_script.py

# Multi-machine, JACCL over TB
mlx.launch --backend jaccl --env MLX_METAL_FAST_SYNCH=1 --hostfile hosts.json my_script.py
```

`hosts.json` shape (ring):

```json
[
  {"ssh": "user@studio.local", "ips": ["169.254.10.1"]},
  {"ssh": "user@mbp14.local",  "ips": ["169.254.10.2"]}
]
```

### Env-based launch (no `mlx.launch`)

```
MLX_RANK=0          MLX_HOSTFILE=/path/to/hosts.json    # ring
MLX_JACCL_COORDINATOR=10.0.0.1:5555  MLX_IBV_DEVICES=...  # jaccl
```

## `mlx-lm`

### Python API

```python
from mlx_lm import load, generate, stream_generate
model, tokenizer = load("mlx-community/gpt-oss-20b-MXFP4-Q4")
out = generate(model, tokenizer, prompt="Hi", max_tokens=128)
for chunk in stream_generate(model, tokenizer, prompt="Hi", max_tokens=128):
    print(chunk.text, end="", flush=True)
```

### CLI

```
mlx_lm.generate   --model REPO --prompt "Hi"
mlx_lm.chat       --model REPO
mlx_lm.server     --model REPO   # OpenAI-compat on :8080
mlx_lm.convert    --hf-path REPO --quantize
mlx_lm.cache_prompt --model REPO --prompt-cache-file p.bin --prompt "system..."
```

### Built-in HTTP server (`mlx_lm.server`)

- Port: 8080 (configurable)
- `POST /v1/chat/completions` — OpenAI-shaped; supports `stream: true` for SSE.
- `GET /v1/models` — locally available models.
- Body fields: `messages`, `max_tokens` (def 512), `temperature` (def 0.0), `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `stop`, `logit_bias`, `logprobs`, `draft_model` (speculative decoding).
- Not production hardened — "lacks production-grade security measures."

We don't run `mlx_lm.server` directly because we want to wrap it with our batcher + cluster coordination. We *do* match its request/response shape for ecosystem compatibility.

### Sharded generation example (`mlx_lm/examples/sharded_generate.py`)

Reference implementation:

```bash
mlx.launch \
  --backend jaccl \
  --env MLX_METAL_FAST_SYNCH=1 \
  --hostfile hosts.json \
  sharded_generate.py --prompt 'Hello world'
```

Key calls in that script:

```python
group = mx.distributed.init()
rank  = group.rank()
tensor_group   = group if not args.pipeline else None
pipeline_group = group if args.pipeline else None
model, tokenizer = sharded_load(args.model, pipeline_group, tensor_group)
# generation loop uses model normally; sharded_load wires up the cross-rank ops
```

We re-implement the moral equivalent of `sharded_load` ourselves (in `dserve/model/adapt.py`) for understanding.

## gpt-oss on MLX

Available HF repos:

| Repo                                              | Params | Quant      |
|---------------------------------------------------|--------|------------|
| `mlx-community/gpt-oss-20b-MXFP4-Q4`              | 21B    | MXFP4-Q4   |
| `mlx-community/gpt-oss-20b-MXFP4-Q8`              | 21B    | MXFP4-Q8   |
| `mlx-community/gpt-oss-20b-mxfp4-bf16`            | 21B    | MXFP4+BF16 |
| `mlx-community/gpt-oss-120b-MXFP4-Q4`             | 120B   | MXFP4-Q4   |
| `mlx-community/gpt-oss-120b-MXFP4-Q8`             | 117B   | MXFP4-Q8   |
| `mlx-community/gpt-oss-120b-4bit`                 | 117B   | 4-bit      |
| `mlx-community/gpt-oss-120b-mxfp4-bf16`           | 117B   | MXFP4+BF16 |

Phase 1 target: `mlx-community/gpt-oss-20b-MXFP4-Q4` (~12 GB on disk).

gpt-oss is a sparse MoE. Memory still scales with full parameter count; "active" params are a compute-time concept.

## Thunderbolt networking on macOS 15+

### Manual IP setup (per Mac)

1. System Settings → Network → Thunderbolt Bridge
2. Details → TCP/IP → Configure IPv4 → Manually
3. Use link-local 169.254.X.Y range (or any private range). Subnet 255.255.255.0.
4. Pick a consistent addressing scheme across the cluster (e.g., `169.254.10.<rank+1>`).

### Topology constraints

- TB4 = 40 Gbps per link, point-to-point.
- *Fully-connected mesh* needs N(N-1)/2 cables; OK up to ~4 Macs (4-port Studios).
- *Ring* topology works (each Mac to next), but RDMA can't route through intermediate Macs → for >4 nodes use `ring` backend (TCP) over IP-over-TB.
- For JACCL, all Macs must be mesh-connected.

### Gotchas

- macOS may take 10-30s to bring up Thunderbolt Bridge after cable connect.
- Disable Power Nap and prevent display sleep during runs.
- Sustained transfer can warm the system → expect thermal throttling on MacBooks.
