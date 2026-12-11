"""Deterministic multi-brigade shard reduction with exact rational moment alignment."""

from .additive_window import AdditiveWindowAccumulator
from .contracts import (
    CombinedShardReport,
    GradContribution,
    ShardAccumulator,
)
from .service import (
    JackCombinerService,
    accumulate_contributions,
    finalize_accumulator,
    merge_accumulators,
)

__all__ = [
    "AdditiveWindowAccumulator",
    "CombinedShardReport",
    "GradContribution",
    "ShardAccumulator",
    "JackCombinerService",
    "accumulate_contributions",
    "finalize_accumulator",
    "merge_accumulators",
]
