"""Pure planning: given peers and a model layer count, decide layer->rank."""

from __future__ import annotations

from dataclasses import dataclass
from math import floor

from dserve.config import PeerConfig


@dataclass(frozen=True)
class ShardPlan:
    """A pipeline-parallel layer assignment.

    Attributes:
        layer_owner: tuple[int, ...] of length num_layers.
            layer_owner[i] = rank that holds layer i.
        layers_by_rank: dict[int, tuple[int, int]] mapping
            rank -> (start_inclusive, end_exclusive).
    """

    layer_owner: tuple[int, ...]
    layers_by_rank: dict[int, tuple[int, int]]


def plan_pipeline(
    num_layers: int,
    peers: list[PeerConfig],
    *,
    reserve_gb_per_peer: float = 4.0,
) -> ShardPlan:
    """Assign contiguous layer ranges to ranks proportional to available memory.

    Peers must be passed in rank order; callers are responsible for sorting.
    The default reserve_gb_per_peer is 4.0 GB.
    """

    effective = [max(0.0, peer.mem_gb - reserve_gb_per_peer) for peer in peers]
    total_effective = sum(effective)
    if total_effective == 0:
        raise ValueError("no peer has enough memory")

    if num_layers < len(peers):
        raise ValueError("fewer layers than peers; each rank must own >= 1 layer")

    raw_quotas = [num_layers * peer_effective / total_effective for peer_effective in effective]
    quotas = [floor(raw_quota) for raw_quota in raw_quotas]

    leftovers = num_layers - sum(quotas)
    remainders = [raw_quota - quota for raw_quota, quota in zip(raw_quotas, quotas, strict=True)]
    # Lower-rank peers win equal fractional remainders to make the plan deterministic.
    by_remainder = sorted(range(len(peers)), key=lambda i: (-remainders[i], peers[i].rank))
    for peer_index in by_remainder[:leftovers]:
        quotas[peer_index] += 1

    for deprived_index, quota in enumerate(quotas):
        if quota > 0:
            continue
        donor_index = max(
            (index for index, donor_quota in enumerate(quotas) if donor_quota > 1),
            key=lambda index: (quotas[index], -peers[index].rank),
        )
        quotas[donor_index] -= 1
        quotas[deprived_index] += 1

    layer_owner: list[int] = []
    layers_by_rank: dict[int, tuple[int, int]] = {}
    start = 0
    for peer, quota in zip(peers, quotas, strict=True):
        end = start + quota
        layers_by_rank[peer.rank] = (start, end)
        layer_owner.extend([peer.rank] * quota)
        start = end

    return ShardPlan(layer_owner=tuple(layer_owner), layers_by_rank=layers_by_rank)
