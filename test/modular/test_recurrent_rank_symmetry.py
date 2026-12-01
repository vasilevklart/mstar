"""Every rank of an instance starts serving with the same free slots in its recurrent pool:
each rank admits from its own pool, so a divergence here is one in every later verdict. The
collective is a stub that reduces this rank's vote with its peers'.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.recurrent.config import (
    RecurrentBlockConfig,
    RecurrentStateConfig,
    RecurrentStateSpec,
)
from mstar.engine.resources.recurrent.pool import RecurrentStatePool


class _Joint:
    """A joint group whose agree reduces this rank's vote with the votes of the
    instance's other ranks, each cast from its own free slots, under ``MIN`` as
    ``CommGroup.agree`` does."""

    def __init__(self, peers: int):
        self.peers_free: list[int] = []
        self.world_size = 1 + peers
        self.tp_group, self.sp_group = SimpleNamespace(world_size=self.world_size), SimpleNamespace(world_size=1)

    def agree(self, values: list[int]) -> list[int]:
        votes = [values, *([free, -free] for free in self.peers_free)]
        return [min(column) for column in zip(*votes, strict=True)]


def build_pool(comm_group) -> RecurrentStatePool:
    spec = RecurrentStateSpec(
        "state", {"llm"},
        RecurrentStateConfig(
            num_layers=1,
            blocks={"state": RecurrentBlockConfig(shape=(4, 2), dtype=torch.float32, shard_dims=(0,))},
            max_slots=5,
        ),
    )
    info = EngineResourceInfo(device=torch.device("cpu"), joint_comm_group=comm_group)
    return RecurrentStatePool.build(spec, info)


@pytest.mark.parametrize("peers, taken, diverged", [
    (None, 0, False),
    ([], 0, False),
    ([0, 0, 0], 1, False),
    ([-1], 0, True),
    ([1], 1, True),
    ([0, 0, -1], 0, True),
], ids=["no-group", "one-rank", "matching", "a-peer-short", "a-peer-over", "one-of-four-short"])
def test_post_warmup_validate(peers, taken, diverged):
    """``peers``: each other rank's free slots, less this rank's, after this
    rank holds ``taken`` of its own."""
    group = None if peers is None else _Joint(len(peers))
    pool = build_pool(group)
    for i in range(taken):
        assert pool._alloc(f"r{i}", "main") is not None
    if group is not None:
        group.peers_free = [pool.num_free_slots + offset for offset in peers]
    if not diverged:
        pool.post_warmup_validate()
        return
    with pytest.raises(RuntimeError, match="asymmetric free slots"):
        pool.post_warmup_validate()
