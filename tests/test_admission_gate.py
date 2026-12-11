"""Unit tests for system adjudication: hard-veto holds, alarm gating, narrow-alley release."""

from __future__ import annotations

import unittest

from outrigger_span_r.load_normal import NormalizedSample
from outrigger_span_r.tilt_veto import (
    ADMISSION_HELD_MISSING,
    ADMISSION_HELD_VETO,
    ADMISSION_RELEASED,
    TiltVetoService,
    VetoPolicy,
)


def _norm_sample(
    pad_config_id: str,
    *,
    shard_id: str = "shard-1",
    missing_flags: tuple[bool, ...] = (False, False, False, False, False),
    raw_min_bearing: float | None = 220.0,
    raw_slope: float | None = 1.5,
    lane_profile: str = "avenue",
    asymmetric_allowed: bool = False,
    counter_moment_ratio: float = 1.8,
) -> NormalizedSample:
    return NormalizedSample(
        canonical_key=("INC-1", "LADDER-1", pad_config_id, 2000),
        incident_id="INC-1",
        truck_unit="LADDER-1",
        brigade_id="brigade-x",
        pad_config_id=pad_config_id,
        shard_id=shard_id,
        rule_version="fire-span-v2",
        features=(0.1, 0.1, 0.1, 0.1, 0.1),
        missing_flags=missing_flags,
        extreme_clamped=False,
        raw_bearing_kpa=raw_min_bearing,
        raw_min_bearing_kpa=raw_min_bearing,
        raw_slope_deg=raw_slope,
        raw_wind_moment_knm=40.0,
        lane_profile=lane_profile,
        asymmetric_allowed=asymmetric_allowed,
        counter_moment_ratio=counter_moment_ratio,
        target_safety_rank=0.8,
    )


class TestAdmissionAdjudication(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = TiltVetoService(VetoPolicy())

    def _adjudicate(self, samples, open_alarms=frozenset()):
        veto_res = self.svc.evaluate_batch(samples)
        return self.svc.adjudicate_batch(samples, veto_res, open_alarms), veto_res

    def test_hard_veto_is_held_off_board_and_zero_weight(self) -> None:
        cavity = _norm_sample("CFG-CAVITY", shard_id="shard-h", raw_min_bearing=14.0)
        admission, _ = self._adjudicate([cavity])
        verdict = admission.verdicts[0]
        self.assertEqual(verdict.status, ADMISSION_HELD_VETO)
        self.assertFalse(verdict.admitted_to_board)
        self.assertEqual(verdict.training_weight, 0.0)
        self.assertEqual(admission.alarms_opened, ("shard-h",))
        self.assertEqual(admission.held_vetoed_count, 1)

    def test_alarm_opens_from_same_batch_before_missing_point_gated(self) -> None:
        # Whole-batch semantics: the cavity opens the alarm within the same batch, so the
        # missing-telemetry sample from the same shard is held in the very same adjudication.
        cavity = _norm_sample("CFG-CAVITY", shard_id="shard-h", raw_min_bearing=14.0)
        missing = _norm_sample(
            "CFG-MISS", shard_id="shard-h",
            missing_flags=(False, False, True, False, False),
        )
        admission, _ = self._adjudicate([cavity, missing])
        statuses = {v.canonical_key[2]: v.status for v in admission.verdicts}
        self.assertEqual(statuses["CFG-CAVITY"], ADMISSION_HELD_VETO)
        self.assertEqual(statuses["CFG-MISS"], ADMISSION_HELD_MISSING)
        self.assertEqual(admission.held_missing_count, 1)
        self.assertEqual(admission.admitted_count, 0)

    def test_verified_narrow_alley_released_even_under_open_alarm(self) -> None:
        cavity = _norm_sample("CFG-CAVITY", shard_id="shard-h", raw_min_bearing=14.0)
        alley = _norm_sample(
            "CFG-ALLEY", shard_id="shard-h", raw_min_bearing=190.0, raw_slope=2.6,
            lane_profile="narrow_alley", asymmetric_allowed=True, counter_moment_ratio=1.5,
        )
        admission, veto_res = self._adjudicate([cavity, alley])
        by_pad = {v.canonical_key[2]: v for v in admission.verdicts}
        self.assertEqual(by_pad["CFG-ALLEY"].status, ADMISSION_RELEASED)
        self.assertTrue(by_pad["CFG-ALLEY"].admitted_to_board)
        self.assertGreaterEqual(
            by_pad["CFG-ALLEY"].training_weight, self.svc.policy.protected_weight_floor
        )
        self.assertEqual(admission.released_narrow_alley_count, 1)
        self.assertEqual(veto_res.protected_narrow_alley_count, 1)

    def test_missing_point_without_open_alarm_is_released(self) -> None:
        missing = _norm_sample(
            "CFG-MISS", shard_id="quiet",
            missing_flags=(False, False, True, False, False),
        )
        admission, _ = self._adjudicate([missing])
        self.assertEqual(admission.verdicts[0].status, ADMISSION_RELEASED)
        self.assertEqual(admission.alarms_opened, ())

    def test_persisted_open_alarm_gates_missing_points_in_later_batch(self) -> None:
        missing = _norm_sample(
            "CFG-MISS", shard_id="already-alarmed",
            missing_flags=(False, False, True, False, False),
        )
        admission, _ = self._adjudicate([missing], open_alarms=frozenset({"already-alarmed"}))
        self.assertEqual(admission.verdicts[0].status, ADMISSION_HELD_MISSING)
        self.assertIn("already-alarmed", admission.open_alarm_shards)

    def test_split_and_full_batch_adjudication_are_identical(self) -> None:
        cavity = _norm_sample("CFG-CAVITY", shard_id="shard-h", raw_min_bearing=14.0)
        missing = _norm_sample(
            "CFG-MISS", shard_id="shard-h",
            missing_flags=(False, False, True, False, False),
        )
        safe = _norm_sample("CFG-SAFE", shard_id="shard-ok")

        full, _ = self._adjudicate([cavity, missing, safe])

        first, _ = self._adjudicate([cavity])
        opened = frozenset(first.open_alarm_shards)
        rest, _ = self._adjudicate([missing, safe], open_alarms=opened)

        full_map = {v.canonical_key: (v.status, round(v.training_weight, 10)) for v in full.verdicts}
        split_map = {
            v.canonical_key: (v.status, round(v.training_weight, 10))
            for v in (first.verdicts + rest.verdicts)
        }
        self.assertEqual(full_map, split_map)


if __name__ == "__main__":
    unittest.main()
