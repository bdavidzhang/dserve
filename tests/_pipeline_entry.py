from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx

from dserve.cluster import healthcheck, init_cluster
from dserve.config import load_config
from dserve.model.adapt import shard_model
from dserve.model.loader import count_layers, load_full
from dserve.parallel.pipeline import (
    make_kv_caches,
    pipeline_step_decode,
    pipeline_step_prefill,
)
from dserve.shard_plan import plan_pipeline


def main() -> None:
    config_path = Path(sys.argv[1])
    model_id = sys.argv[2]
    prompt = sys.argv[3]
    max_tokens = int(sys.argv[4])
    output_path = Path(sys.argv[5])

    config = load_config(config_path)
    group = init_cluster(config)
    healthcheck(group)

    full_model, tokenizer = load_full(model_id)
    shard_plan = plan_pipeline(count_layers(full_model), sorted(config.peers, key=lambda p: p.rank))
    sharded = shard_model(
        full_model,
        tokenizer,
        rank=group.rank(),
        world_size=group.size(),
        layer_range=shard_plan.layers_by_rank[group.rank()],
    )
    del full_model

    kv_caches = make_kv_caches(sharded)
    prompt_tokens = tokenizer.encode(prompt) if group.rank() == 0 else []
    logits = pipeline_step_prefill(sharded, prompt_tokens, kv_caches, group)

    generated: list[int] = []
    current_token: int | None = None
    if group.rank() == 0:
        if logits is None:
            raise RuntimeError("rank 0 expected prefill logits")
        sampled = mx.argmax(logits, axis=-1).astype(mx.int32)
        mx.eval(sampled)
        current_token = int(sampled.item())
        generated.append(current_token)

    for _ in range(max_tokens - 1):
        current_token = pipeline_step_decode(sharded, current_token, kv_caches, group)
        if group.rank() == 0:
            if current_token is None:
                raise RuntimeError("rank 0 expected a sampled token")
            generated.append(current_token)

    if group.rank() == 0:
        output_path.write_text(json.dumps(generated), encoding="utf-8")


if __name__ == "__main__":
    main()
