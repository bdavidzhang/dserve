import inspect

import pytest

from dserve.config import PeerConfig
from dserve.shard_plan import plan_pipeline


def make_peers(mem_gb: list[float]) -> list[PeerConfig]:
    return [
        PeerConfig(
            rank=rank,
            hostname=f"peer-{rank}.local",
            addr=f"169.254.10.{rank + 1}",
            port=5555,
            mem_gb=mem,
        )
        for rank, mem in enumerate(mem_gb)
    ]


def quotas(plan) -> list[int]:
    return [end - start for start, end in plan.layers_by_rank.values()]


def test_homogeneous_even_split() -> None:
    plan = plan_pipeline(8, make_peers([32, 32, 32, 32]))

    assert quotas(plan) == [2, 2, 2, 2]
    assert plan.layer_owner == (0, 0, 1, 1, 2, 2, 3, 3)


def test_homogeneous_leftovers_go_to_lower_ranks() -> None:
    plan = plan_pipeline(7, make_peers([32, 32, 32, 32]))

    assert quotas(plan) == [2, 2, 2, 1]
    assert plan.layer_owner == (0, 0, 1, 1, 2, 2, 3)


def test_heterogeneous_split_uses_memory_after_reserve() -> None:
    plan = plan_pipeline(12, make_peers([64, 32, 96]))

    assert quotas(plan) == [4, 2, 6]
    assert plan.layer_owner == (0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 2, 2)


def test_fewer_layers_than_peers_rejected() -> None:
    with pytest.raises(ValueError, match="fewer layers than peers"):
        plan_pipeline(4, make_peers([32, 32, 32, 32, 32]))


def test_zero_effective_peer_still_gets_one_layer() -> None:
    plan = plan_pipeline(8, make_peers([0.1, 32]))

    assert quotas(plan) == [1, 7]
    assert plan.layer_owner == (0, 1, 1, 1, 1, 1, 1, 1)


def test_all_peers_under_reserve_rejected() -> None:
    with pytest.raises(ValueError, match="no peer has enough memory"):
        plan_pipeline(8, make_peers([2.0, 2.0]))


@pytest.mark.parametrize(
    ("num_layers", "mem_gb"),
    [
        (6, [16, 16]),
        (9, [64, 16, 16]),
        (13, [8, 32, 64, 128]),
        (10, [4.1, 4.2, 64]),
        (17, [128, 32, 96, 16, 64]),
        (5, [0.1, 32, 0.1, 32, 0.1]),
    ],
)
def test_invariants(num_layers: int, mem_gb: list[float]) -> None:
    peers = make_peers(mem_gb)
    plan = plan_pipeline(num_layers, peers)
    repeat_plan = plan_pipeline(num_layers, peers)

    assert plan == repeat_plan
    assert len(plan.layer_owner) == num_layers
    assert set(plan.layer_owner) == set(range(len(peers)))

    for rank, (start, end) in plan.layers_by_rank.items():
        assert start < end
        assert plan.layer_owner[start:end] == (rank,) * (end - start)

    ranges = list(plan.layers_by_rank.values())
    assert ranges[0][0] == 0
    assert ranges[-1][1] == num_layers
    for previous, current in zip(ranges, ranges[1:]):
        assert previous[1] == current[0]


def test_reserve_default_is_documented() -> None:
    signature = inspect.signature(plan_pipeline)

    assert signature.parameters["reserve_gb_per_peer"].default == 4.0
    assert "default reserve_gb_per_peer is 4.0 GB" in (plan_pipeline.__doc__ or "")
