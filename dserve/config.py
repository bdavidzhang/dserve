"""Parse and validate cluster.toml into typed pydantic models."""

from __future__ import annotations

import ipaddress
import tomllib
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ParallelConfig(ConfigModel):
    strategy: Literal["pipeline", "tensor", "hybrid"] = "pipeline"
    pipeline_groups: int = Field(default=1, ge=1)
    tensor_size: int = Field(default=1, ge=1)


class ServingConfig(ConfigModel):
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)


class PeerConfig(ConfigModel):
    rank: int = Field(ge=0)
    hostname: str = Field(min_length=1)
    addr: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)
    role: Literal["coordinator", "worker"] = "worker"
    mem_gb: float = Field(gt=0)

    @field_validator("addr")
    @classmethod
    def validate_addr(cls, value: str) -> str:
        try:
            ipaddress.ip_address(value)
        except ValueError as exc:
            raise ValueError("addr must be a valid IPv4 or IPv6 address") from exc
        return value


class ClusterConfig(ConfigModel):
    backend: Literal["ring", "jaccl", "mpi", "any"] = "ring"
    interconnect: Literal["thunderbolt", "lan"] = "lan"
    model: str = Field(min_length=1)
    parallel: ParallelConfig
    serving: ServingConfig
    peers: list[PeerConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_cluster(self) -> Self:
        coordinator_count = sum(peer.role == "coordinator" for peer in self.peers)
        if coordinator_count != 1:
            raise ValueError("exactly one peer must have role='coordinator'")

        ranks = [peer.rank for peer in self.peers]
        if len(set(ranks)) != len(ranks):
            raise ValueError("peer ranks must not contain duplicates")

        expected_ranks = list(range(len(ranks)))
        if sorted(ranks) != expected_ranks:
            raise ValueError(f"peer ranks must be contiguous 0..{len(ranks) - 1}")

        if self.backend == "jaccl" and len(self.peers) < 2:
            raise ValueError("backend='jaccl' requires at least two peers")

        if (
            self.parallel.strategy == "hybrid"
            and self.parallel.pipeline_groups * self.parallel.tensor_size != len(self.peers)
        ):
            raise ValueError(
                "hybrid parallelism requires pipeline_groups * tensor_size == len(peers)"
            )

        return self


def load_config(path: Path) -> ClusterConfig:
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    return ClusterConfig.model_validate(data)
