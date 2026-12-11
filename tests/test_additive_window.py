"""Unit tests for the additive-only growing-window exact accumulator."""

from __future__ import annotations

import random
import unittest

from outrigger_span_r.jack_combiner import (
    AdditiveWindowAccumulator,
    GradContribution,
    accumulate_contributions,
    finalize_accumulator,
)


def _contribs(count: int, seed: int = 2026) -> list[GradContribution]:
    rng = random.Random(seed)
    items: list[GradContribution] = []
    for idx in range(count):
        feats = tuple(rng.uniform(-2.5, 2.5) for _ in range(5))
        grads = tuple(rng.uniform(-0.8, 0.8) for _ in range(5))
        items.append(
            GradContribution(
                canonical_key=("INC-1", f"L{idx % 3}", f"CFG-{idx:02d}", 1000 + idx),
                shard_id=f"shard-{idx % 3}",
                rule_version="fire-span-v2",
                weight=round(rng.uniform(0.0, 1.0), 4),
                features=feats,
                gradient=grads,
                loss_value=rng.uniform(0.1, 0.9),
            )
        )
    return items


class TestAdditiveWindowAccumulator(unittest.TestCase):
    def test_matches_anchored_reducer_after_chunked_addition(self) -> None:
        contribs = _contribs(60)
        reference = finalize_accumulator(
            accumulate_contributions(contribs, "fire-span-v2")
        )

        acc = AdditiveWindowAccumulator.empty("fire-span-v2", 5)
        for start in range(0, len(contribs), 7):
            acc = acc.add_contributions(contribs[start : start + 7])
        grown = acc.finalize()

        self.assertEqual(grown.rational_digest, reference.rational_digest)
        self.assertEqual(grown.mean_gradient, reference.mean_gradient)
        self.assertEqual(grown.feature_means, reference.feature_means)
        self.assertEqual(grown.feature_variances, reference.feature_variances)
        self.assertEqual(grown.weight_total, reference.weight_total)
        self.assertEqual(grown.active_count, reference.active_count)

    def test_zero_weight_vetoed_samples_counted_but_not_summed(self) -> None:
        contribs = _contribs(8)
        vetoed = GradContribution(
            canonical_key=("INC-X", "L9", "CFG-VETO", 9999),
            shard_id="shard-bad",
            rule_version="fire-span-v2",
            weight=0.0,
            features=(9.0, 9.0, 9.0, 9.0, 9.0),
            gradient=(5.0, 5.0, 5.0, 5.0, 5.0),
            loss_value=10.0,
        )
        clean = AdditiveWindowAccumulator.empty("fire-span-v2", 5).add_contributions(contribs).finalize()
        with_veto = (
            AdditiveWindowAccumulator.empty("fire-span-v2", 5)
            .add_contributions(contribs)
            .add_contributions([vetoed])
            .finalize()
        )
        self.assertEqual(with_veto.rational_digest, clean.rational_digest)
        self.assertEqual(with_veto.sample_count, clean.sample_count + 1)
        self.assertEqual(with_veto.active_count, clean.active_count)

    def test_empty_accumulator_finalizes_to_zero(self) -> None:
        report = AdditiveWindowAccumulator.empty("fire-span-v2", 5).finalize()
        self.assertEqual(report.active_count, 0)
        self.assertEqual(report.mean_gradient, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_rejects_negative_weight_and_non_finite(self) -> None:
        bad_weight = GradContribution(
            ("I", "L", "C", 1), "s", "fire-span-v2", -0.5,
            (0.1,) * 5, (0.1,) * 5, 0.2,
        )
        with self.assertRaises(ValueError):
            AdditiveWindowAccumulator.empty("fire-span-v2", 5).add_contributions([bad_weight])
        bad_nan = GradContribution(
            ("I", "L", "C", 2), "s", "fire-span-v2", 1.0,
            (float("nan"), 0.0, 0.0, 0.0, 0.0), (0.0,) * 5, 0.2,
        )
        with self.assertRaises(ValueError):
            AdditiveWindowAccumulator.empty("fire-span-v2", 5).add_contributions([bad_nan])


if __name__ == "__main__":
    unittest.main()
