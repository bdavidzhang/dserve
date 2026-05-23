from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from dserve.cluster import healthcheck, init_cluster
from dserve.config import load_config
from dserve.model.adapt import shard_model
from dserve.model.loader import count_layers, load_full
from dserve.serving.batch import Batcher, worker_loop
from dserve.shard_plan import plan_pipeline


async def main() -> None:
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

    if group.rank() == 0:
        prompt_tokens = tokenizer.encode(prompt)
        batcher = Batcher(sharded, group, max_concurrent=1)
        tokens = [
            token
            async for token in batcher.submit(
                prompt_tokens,
                max_tokens=max_tokens,
                eos_token_id=tokenizer.eos_token_id,
            )
        ]
        await batcher.shutdown_workers()
        output_path.write_text(json.dumps(tokens), encoding="utf-8")
    else:
        worker_loop(sharded, group)


if __name__ == "__main__":
    asyncio.run(main())
