from __future__ import annotations

import sys
from pathlib import Path

from dserve.cluster import healthcheck, init_cluster, world_info
from dserve.config import load_config


def main() -> None:
    config = load_config(Path(sys.argv[1]))
    group = init_cluster(config)
    healthcheck(group)
    print(world_info(group), flush=True)


if __name__ == "__main__":
    main()
