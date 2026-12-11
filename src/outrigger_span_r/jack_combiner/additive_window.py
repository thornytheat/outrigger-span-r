"""Additive-only exact window accumulator for O(N) growing-window gradient replay.

Unlike :class:`ShardAccumulator`, this state never performs shifted-anchor moment merges. Every
tracked quantity (weight total, weighted gradient sum, weighted loss sum, weighted first and second
feature moments) is an associative, commutative sum of per-sample rational terms, so adding a new
micro-batch costs O(k) regardless of how many samples the survey window already holds. The final
mean/variance values are derived only at finalization time and match the anchored reducer exactly.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable

from outrigger_span_r.load_normal.contracts import FEATURE_NAMES

from .contracts import CombinedShardReport, GradContribution


def _exact(value: float) -> Fraction:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value rejected by additive reducer: {value}")
    return Fraction(float(value))


@dataclass
class AdditiveWindowAccumulator:
    """Exact rational sums that grow by simple addition, plus the set of reduced canonical keys."""

    rule_version: str
    feature_dim: int
    sample_count: int
    active_count: int
    weight_total: Fraction
    loss_total: Fraction
    grad_totals: tuple[Fraction, ...]
    feature_first: tuple[Fraction, ...]
    feature_second: tuple[Fraction, ...]
    sample_keys: frozenset[tuple[str, str, str, int]]
    shard_ids: frozenset[str]

    @classmethod
    def empty(cls, rule_version: str, feature_dim: int = len(FEATURE_NAMES)) -> "AdditiveWindowAccumulator":
        zeros = tuple(Fraction(0) for _ in range(feature_dim))
        return cls(rule_version, feature_dim, 0, 0, Fraction(0), Fraction(0), zeros, zeros, zeros, frozenset(), frozenset())

    def add_contributions(self, contributions: Iterable[GradContribution]) -> "AdditiveWindowAccumulator":
        """Fold new contributions in O(k); zero-weight vetoed samples are counted but not summed."""
        ordered = sorted(contributions, key=lambda item: item.canonical_key)
        weight_total = self.weight_total
        loss_total = self.loss_total
        grad_totals = list(self.grad_totals)
        first = list(self.feature_first)
        second = list(self.feature_second)
        active_count, sample_count = self.active_count, self.sample_count
        keys, shards = set(self.sample_keys), set(self.shard_ids)

        for item in ordered:
            if item.rule_version != self.rule_version:
                raise ValueError(f"Rule version conflict in additive reducer: {item.rule_version} != {self.rule_version}")
            if len(item.features) != self.feature_dim or len(item.gradient) != self.feature_dim:
                raise ValueError("Contribution vector length does not match feature_dim")
            sample_count += 1
            keys.add(item.canonical_key)
            shards.add(item.shard_id)
            w = _exact(item.weight)
            if w < 0:
                raise ValueError("Contribution weight must be non-negative")
            if w == 0:
                continue
            active_count += 1
            weight_total += w
            loss_total += w * _exact(item.loss_value)
            for idx in range(self.feature_dim):
                grad_totals[idx] += w * _exact(item.gradient[idx])
                feature_value = _exact(item.features[idx])
                first[idx] += w * feature_value
                second[idx] += w * feature_value * feature_value

        return AdditiveWindowAccumulator(
            self.rule_version,
            self.feature_dim,
            sample_count,
            active_count,
            weight_total,
            loss_total,
            tuple(grad_totals),
            tuple(first),
            tuple(second),
            frozenset(keys),
            frozenset(shards),
        )

    def finalize(self) -> CombinedShardReport:
        """Derive float means/variances and the same rational digest as the anchored reducer."""
        if self.weight_total == 0:
            zeros = tuple(0.0 for _ in range(self.feature_dim))
            digest = hashlib.sha256(f"{self.rule_version}|empty".encode("utf-8")).hexdigest()[:16]
            return CombinedShardReport(
                self.rule_version, self.sample_count, 0, 0.0, 0.0, zeros, zeros, zeros,
                tuple(sorted(self.shard_ids)), digest,
            )

        w = self.weight_total
        mean_grads_q = tuple(g / w for g in self.grad_totals)
        mean_loss_q = self.loss_total / w
        means_q = tuple(s1 / w for s1 in self.feature_first)
        vars_q = tuple(s2 / w - (s1 / w) ** 2 for s1, s2 in zip(self.feature_first, self.feature_second))
        digest_parts = [
            self.rule_version, str(w), str(mean_loss_q),
            *(str(v) for v in (*mean_grads_q, *means_q, *vars_q)),
        ]
        digest = hashlib.sha256("|".join(digest_parts).encode("utf-8")).hexdigest()[:16]
        return CombinedShardReport(
            self.rule_version,
            self.sample_count,
            self.active_count,
            float(w),
            float(mean_loss_q),
            tuple(float(v) for v in mean_grads_q),
            tuple(float(v) for v in means_q),
            tuple(float(v) for v in vars_q),
            tuple(sorted(self.shard_ids)),
            digest,
        )
