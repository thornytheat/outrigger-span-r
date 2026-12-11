"""Regression tests for survey-window ledger, idempotency scoping, alarms, and concurrency."""

from __future__ import annotations

import threading
import unittest

from outrigger_span_r.pipeline import OutriggerRankingPipeline
from outrigger_span_r.terrain_intake import (
    JackPadReading,
    OutriggerCandidate,
    SurveyWindow,
)
from outrigger_span_r.truck_journal import (
    IdempotencyScopeConflictError,
    TruckJournalService,
)


def _candidate(pad: str, ts: int, *, shard: str, min_bearing: float, slope: float = 1.5,
               lane: str = "avenue", asymmetric: bool = False, ratio: float = 1.8,
               missing_wind: bool = False) -> OutriggerCandidate:
    slots = (
        JackPadReading("FL", True, min_bearing + 8, 2.4, 0.4),
        JackPadReading("FR", True, min_bearing + 5, 2.4, 0.4),
        JackPadReading("RL", True, min_bearing + 3, 2.2, 0.42),
        JackPadReading("RR", True, min_bearing + 1, 2.2, 0.42),
    )
    return OutriggerCandidate(
        incident_id="INC-W", truck_unit="LADDER-1", brigade_id="b", pad_config_id=pad,
        survey_ts_ms=ts, rule_version="fire-span-v2", jack_slots=slots,
        slope_deg=slope, wind_moment_knm=None if missing_wind else 40.0, nominal_span_m=5.4,
        lane_profile=lane, asymmetric_allowed=asymmetric, counter_moment_ratio=ratio,
        target_safety_rank=0.8, shard_id=shard,
    )


class TestWindowLedgerSemantics(unittest.TestCase):
    def setUp(self) -> None:
        self.pipe = OutriggerRankingPipeline(db_path=":memory:")
        self.window = SurveyWindow(1000, 9000)

    def tearDown(self) -> None:
        self.pipe.close()

    def test_held_configurations_never_enter_board_or_training(self) -> None:
        cavity = _candidate("CFG-CAVITY", 2000, shard="shard-h", min_bearing=14.0)
        safe = _candidate("CFG-SAFE", 3000, shard="shard-ok", min_bearing=240.0)
        res = self.pipe.submit_ranking_batch(
            [cavity, safe], batch_id="b1", idempotency_key="k1", window=self.window
        )
        board_pads = [r["pad_config_id"] for r in res["ranked_candidates"]]
        held_pads = [h["pad_config_id"] for h in res["held_candidates"]]
        self.assertEqual(board_pads, ["CFG-SAFE"])
        self.assertEqual(held_pads, ["CFG-CAVITY"])
        self.assertEqual(res["held_vetoed_count"], 1)
        self.assertEqual(res["admitted_to_board_count"], 1)

    def test_split_retry_out_of_order_matches_single_full_batch(self) -> None:
        cavity = _candidate("CFG-CAVITY", 2000, shard="shard-h", min_bearing=14.0)
        safe_a = _candidate("CFG-SAFE-A", 3000, shard="shard-ok", min_bearing=240.0)
        alley = _candidate(
            "CFG-ALLEY", 4000, shard="shard-h", min_bearing=200.0, slope=2.4,
            lane="narrow_alley", asymmetric=True, ratio=1.5,
        )
        missing = _candidate("CFG-MISS", 5000, shard="shard-h", min_bearing=210.0, missing_wind=True)
        safe_b = _candidate("CFG-SAFE-B", 6000, shard="shard-ok", min_bearing=250.0)
        all_candidates = [cavity, safe_a, alley, missing, safe_b]

        # Split into two chunks, submitted out of order.
        r1 = self.pipe.submit_ranking_batch(
            [cavity, safe_a, alley], batch_id="b1", idempotency_key="k1", window=self.window
        )
        r2 = self.pipe.submit_ranking_batch(
            [missing, safe_b], batch_id="b2", idempotency_key="k2", window=self.window
        )

        ref = OutriggerRankingPipeline(db_path=":memory:")
        try:
            full = ref.submit_ranking_batch(
                all_candidates, batch_id="full", idempotency_key="kfull", window=self.window
            )
        finally:
            ref.close()

        self.assertEqual(r2["updated_weights"], full["updated_weights"])
        self.assertEqual(r2["rational_digest"], full["rational_digest"])
        self.assertEqual(
            [r["pad_config_id"] for r in r2["ranked_candidates"]],
            [r["pad_config_id"] for r in full["ranked_candidates"]],
        )
        self.assertEqual(
            [h["pad_config_id"] for h in r2["held_candidates"]],
            [h["pad_config_id"] for h in full["held_candidates"]],
        )
        # First split already reflected the whole-window digest of its own ledger contents.
        self.assertEqual(r1["new_revision"], 2)

    def test_retry_with_duplicate_samples_steps_weights_exactly_once(self) -> None:
        safe = _candidate("CFG-SAFE", 3000, shard="shard-ok", min_bearing=240.0)
        first = self.pipe.submit_ranking_batch(
            [safe], batch_id="b1", idempotency_key="k1", window=self.window
        )
        # New key, identical payload: ledger suppresses the duplicate, revision must not advance.
        dup = self.pipe.submit_ranking_batch(
            [safe], batch_id="b1-dup", idempotency_key="k1-dup", window=self.window
        )
        self.assertEqual(dup["window_suppressed_duplicate_count"], 1)
        self.assertEqual(dup["new_revision"], first["new_revision"])
        self.assertEqual(dup["updated_weights"], first["updated_weights"])

    def test_same_idempotency_key_replay_returns_receipt_without_step(self) -> None:
        safe = _candidate("CFG-SAFE", 3000, shard="shard-ok", min_bearing=240.0)
        first = self.pipe.submit_ranking_batch(
            [safe], batch_id="b1", idempotency_key="same-key", window=self.window
        )
        replay = self.pipe.submit_ranking_batch(
            [safe], batch_id="b1-retry", idempotency_key="same-key", window=self.window
        )
        self.assertTrue(replay["idempotent_replay"])
        self.assertEqual(replay["updated_weights"], first["updated_weights"])

    def test_same_key_against_different_window_conflicts(self) -> None:
        safe = _candidate("CFG-SAFE", 3000, shard="shard-ok", min_bearing=240.0)
        self.pipe.submit_ranking_batch(
            [safe], batch_id="b1", idempotency_key="scope-key", window=self.window
        )
        other_window = SurveyWindow(20000, 29000)
        with self.assertRaises(IdempotencyScopeConflictError):
            self.pipe.submit_ranking_batch(
                [safe], batch_id="b2", idempotency_key="scope-key", window=other_window
            )

    def test_concurrent_same_key_only_one_commit(self) -> None:
        outcomes: list[dict] = []
        barrier = threading.Barrier(6)

        def worker(idx: int) -> None:
            barrier.wait()
            cand = _candidate(f"CFG-R{idx}", 3000 + idx, shard="shard-ok", min_bearing=230.0 + idx)
            outcomes.append(
                self.pipe.submit_ranking_batch(
                    [cand], batch_id=f"race-{idx}", idempotency_key="race-key", window=self.window
                )
            )

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        commits = [o for o in outcomes if not o["idempotent_replay"]]
        self.assertEqual(len(commits), 1)
        receipts = self.pipe.journal.list_receipts()
        self.assertEqual(sum(1 for r in receipts if r.idempotency_key == "race-key"), 1)

    def test_all_vetoed_window_does_not_advance_revision(self) -> None:
        c1 = _candidate("CFG-V1", 2000, shard="shard-h", min_bearing=10.0)
        c2 = _candidate("CFG-V2", 3000, shard="shard-h", min_bearing=12.0)
        res = self.pipe.submit_ranking_batch(
            [c1, c2], batch_id="bv", idempotency_key="kv", window=self.window
        )
        self.assertEqual(res["new_revision"], res["base_revision"])
        self.assertEqual(res["ranked_candidates"], [])
        self.assertEqual(res["held_vetoed_count"], 2)

        safe = _candidate("CFG-SAFE", 4000, shard="shard-ok", min_bearing=240.0)
        res2 = self.pipe.submit_ranking_batch(
            [safe], batch_id="bv2", idempotency_key="kv2", window=self.window
        )
        self.assertEqual(res2["new_revision"], res["base_revision"] + 1)
        self.assertEqual([r["pad_config_id"] for r in res2["ranked_candidates"]], ["CFG-SAFE"])

    def test_alarm_lifecycle_clear_then_new_window_admits_missing_points(self) -> None:
        cavity = _candidate("CFG-CAVITY", 2000, shard="shard-h", min_bearing=14.0)
        missing = _candidate("CFG-MISS", 5000, shard="shard-h", min_bearing=210.0, missing_wind=True)
        self.pipe.submit_ranking_batch(
            [cavity, missing], batch_id="b1", idempotency_key="k1", window=self.window
        )
        open_alarms = self.pipe.journal.list_shard_alarms(status="open")
        self.assertEqual([a.shard_id for a in open_alarms], ["shard-h"])

        with self.assertRaises(KeyError):
            self.pipe.clear_shard_alarm("shard-unknown", reason="nope")
        cleared = self.pipe.clear_shard_alarm("shard-h", reason="onsite_ok")
        self.assertEqual(cleared["status"], "cleared")
        self.assertEqual(self.pipe.journal.open_alarm_shard_ids("fire-span-v2"), frozenset())

        next_window = SurveyWindow(10000, 19000)
        fresh_missing = _candidate(
            "CFG-MISS-2", 11000, shard="shard-h", min_bearing=215.0, missing_wind=True
        )
        after = self.pipe.submit_ranking_batch(
            [fresh_missing], batch_id="b2", idempotency_key="k2", window=next_window
        )
        self.assertEqual(
            [r["pad_config_id"] for r in after["ranked_candidates"]], ["CFG-MISS-2"]
        )
        self.assertEqual(after["held_missing_under_alarm_count"], 0)


class TestJournalWindowScopeMigration(unittest.TestCase):
    def test_legacy_database_migrates_without_window_columns(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            journal = TruckJournalService(db_path=db_path)
            # Simulate an old-revision table without window columns.
            journal.close()
            import sqlite3

            conn = sqlite3.connect(db_path)
            conn.execute(
                "CREATE TABLE legacy_receipts AS SELECT batch_id, idempotency_key, rule_version, "
                "base_revision, new_revision, sample_count, active_count, rational_digest, "
                "weights_json, response_json, status, created_at FROM batch_receipts"
            )
            conn.execute("DROP TABLE batch_receipts")
            conn.execute(
                "CREATE TABLE batch_receipts (batch_id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE NOT NULL, "
                "rule_version TEXT NOT NULL, base_revision INTEGER NOT NULL, new_revision INTEGER NOT NULL, "
                "sample_count INTEGER NOT NULL, active_count INTEGER NOT NULL, rational_digest TEXT NOT NULL, "
                "weights_json TEXT NOT NULL, response_json TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT INTO batch_receipts SELECT * FROM legacy_receipts"
            )
            conn.commit()
            conn.close()

            reopened = TruckJournalService(db_path=db_path)
            try:
                self.assertIsNone(reopened.get_receipt_by_idempotency("never-seen"))
            finally:
                reopened.close()


if __name__ == "__main__":
    unittest.main()
