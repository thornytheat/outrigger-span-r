"""SQLite WAL journal service with idempotent commits, optimistic locks, and shard rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from outrigger_span_r.span_scorer.contracts import ScoringProfile

from .contracts import (
    BatchReceipt,
    IdempotencyScopeConflictError,
    JournalSummary,
    RetractionPlan,
    RevisionConflictError,
    RuleRecord,
    ShardAlarmRecord,
    WeightCheckpoint,
    WindowSampleRecord,
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS safety_rules ("
    "rule_version TEXT PRIMARY KEY, revision INTEGER NOT NULL, weights_json TEXT NOT NULL, "
    "learning_rate REAL NOT NULL, l2_penalty REAL NOT NULL, grad_clip_norm REAL NOT NULL, updated_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS batch_receipts ("
    "batch_id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE NOT NULL, rule_version TEXT NOT NULL, "
    "base_revision INTEGER NOT NULL, new_revision INTEGER NOT NULL, sample_count INTEGER NOT NULL, "
    "active_count INTEGER NOT NULL, rational_digest TEXT NOT NULL, weights_json TEXT NOT NULL, "
    "response_json TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL, "
    "window_start_ms INTEGER, window_end_ms INTEGER);"
    "CREATE TABLE IF NOT EXISTS weight_checkpoints ("
    "checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version TEXT NOT NULL, revision INTEGER NOT NULL, "
    "batch_id TEXT, weights_json TEXT NOT NULL, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS shard_entries ("
    "entry_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL, shard_id TEXT NOT NULL, "
    "rule_version TEXT NOT NULL, base_revision INTEGER NOT NULL, payload_json TEXT NOT NULL, "
    "retracted INTEGER NOT NULL DEFAULT 0, retract_reason TEXT);"
    "CREATE TABLE IF NOT EXISTS shard_alarms ("
    "alarm_id INTEGER PRIMARY KEY AUTOINCREMENT, shard_id TEXT NOT NULL, rule_version TEXT NOT NULL, "
    "status TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL, cleared_at TEXT);"
    "CREATE TABLE IF NOT EXISTS window_samples ("
    "rule_version TEXT NOT NULL, window_start_ms INTEGER NOT NULL, window_end_ms INTEGER NOT NULL, "
    "incident_id TEXT NOT NULL, truck_unit TEXT NOT NULL, pad_config_id TEXT NOT NULL, survey_ts_ms INTEGER NOT NULL, "
    "batch_id TEXT NOT NULL, shard_id TEXT NOT NULL, payload_json TEXT NOT NULL, "
    "retracted INTEGER NOT NULL DEFAULT 0, "
    "UNIQUE (rule_version, window_start_ms, window_end_ms, incident_id, truck_unit, pad_config_id, survey_ts_ms));"
    "CREATE TABLE IF NOT EXISTS window_anchors ("
    "rule_version TEXT NOT NULL, window_start_ms INTEGER NOT NULL, window_end_ms INTEGER NOT NULL, "
    "anchor_revision INTEGER NOT NULL, "
    "PRIMARY KEY (rule_version, window_start_ms, window_end_ms));"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TruckJournalService:
    """Manages safety rules, idempotent batch commits, checkpoints, and shard retractions."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._init_schema()

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> str:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            row = self._conn.execute("PRAGMA journal_mode = WAL").fetchone()
            self._conn.execute("PRAGMA synchronous = NORMAL")
            self._conn.executescript(SCHEMA_SQL)
            self._migrate_legacy_schema()
            self._conn.commit()
            return str(row[0]).lower() if row is not None else "memory"

    def _migrate_legacy_schema(self) -> None:
        """Defensively bring file-backed databases created by older revisions up to date."""
        existing = {
            r[1] for r in self._conn.execute("PRAGMA table_info(batch_receipts)").fetchall()
        }
        if "window_start_ms" not in existing:
            self._conn.execute("ALTER TABLE batch_receipts ADD COLUMN window_start_ms INTEGER")
        if "window_end_ms" not in existing:
            self._conn.execute("ALTER TABLE batch_receipts ADD COLUMN window_end_ms INTEGER")

    def _row_to_rule(self, r: sqlite3.Row) -> RuleRecord:
        return RuleRecord(
            r["rule_version"], int(r["revision"]), tuple(float(v) for v in json.loads(r["weights_json"])),
            float(r["learning_rate"]), float(r["l2_penalty"]), float(r["grad_clip_norm"]), r["updated_at"],
        )

    def _row_to_receipt(self, r: sqlite3.Row) -> BatchReceipt:
        keys = r.keys()
        return BatchReceipt(
            r["batch_id"], r["idempotency_key"], r["rule_version"], int(r["base_revision"]),
            int(r["new_revision"]), int(r["sample_count"]), int(r["active_count"]), r["rational_digest"],
            tuple(float(v) for v in json.loads(r["weights_json"])), json.loads(r["response_json"]),
            r["status"], r["created_at"],
            int(r["window_start_ms"]) if "window_start_ms" in keys and r["window_start_ms"] is not None else None,
            int(r["window_end_ms"]) if "window_end_ms" in keys and r["window_end_ms"] is not None else None,
        )

    def _insert_checkpoint(self, rule_version: str, revision: int, batch_id: str | None, w_json: str, now: str) -> None:
        self._conn.execute(
            "INSERT INTO weight_checkpoints (rule_version, revision, batch_id, weights_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (rule_version, revision, batch_id, w_json, now),
        )

    def ensure_profile(self, profile: ScoringProfile) -> RuleRecord:
        """Insert a safety rule generation if absent and seed its initial checkpoint."""
        with self._lock:
            existing = self.get_rule(profile.rule_version)
            if existing is not None:
                return existing
            now, w_json = _utc_now(), json.dumps(list(profile.initial_weights))
            self._conn.execute(
                "INSERT INTO safety_rules VALUES (?, 1, ?, ?, ?, ?, ?)",
                (profile.rule_version, w_json, profile.learning_rate, profile.l2_penalty, profile.grad_clip_norm, now),
            )
            self._insert_checkpoint(profile.rule_version, 1, None, w_json, now)
            self._conn.commit()
            return RuleRecord(profile.rule_version, 1, profile.initial_weights, profile.learning_rate, profile.l2_penalty, profile.grad_clip_norm, now)

    def get_rule(self, rule_version: str) -> RuleRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM safety_rules WHERE rule_version=?", (rule_version,)).fetchone()
            return None if row is None else self._row_to_rule(row)

    def list_rules(self) -> tuple[RuleRecord, ...]:
        with self._lock:
            return tuple(self._row_to_rule(r) for r in self._conn.execute("SELECT * FROM safety_rules ORDER BY rule_version ASC").fetchall())

    def upsert_rule_with_lock(self, profile: ScoringProfile, expected_revision: int | None = None) -> RuleRecord:
        """Create a new rule or update an existing rule under optimistic revision lock."""
        with self._lock:
            current = self.get_rule(profile.rule_version)
            if current is None:
                if expected_revision not in (None, 0):
                    raise RevisionConflictError(f"Rule {profile.rule_version} does not exist (expected {expected_revision})")
                return self.ensure_profile(profile)
            if expected_revision is None or current.revision != expected_revision:
                raise RevisionConflictError(f"Optimistic lock conflict on {profile.rule_version}: expected {expected_revision}, actual {current.revision}")
            now, next_rev, w_json = _utc_now(), current.revision + 1, json.dumps(list(profile.initial_weights))
            self._conn.execute(
                "UPDATE safety_rules SET revision=?, weights_json=?, learning_rate=?, l2_penalty=?, grad_clip_norm=?, updated_at=? WHERE rule_version=? AND revision=?",
                (next_rev, w_json, profile.learning_rate, profile.l2_penalty, profile.grad_clip_norm, now, profile.rule_version, expected_revision),
            )
            self._insert_checkpoint(profile.rule_version, next_rev, "rule-upsert", w_json, now)
            self._conn.commit()
            return RuleRecord(profile.rule_version, next_rev, profile.initial_weights, profile.learning_rate, profile.l2_penalty, profile.grad_clip_norm, now)

    def get_receipt_by_idempotency(
        self,
        idempotency_key: str,
        expected_window: tuple[int, int] | None = None,
    ) -> BatchReceipt | None:
        """Fetch a receipt, raising IdempotencyScopeConflictError when the window scope differs."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_receipts WHERE idempotency_key=?", (idempotency_key,)).fetchone()
            if row is None:
                return None
            receipt = self._row_to_receipt(row)
            if expected_window is not None:
                stored_window = (receipt.window_start_ms, receipt.window_end_ms)
                if stored_window != (None, None) and stored_window != expected_window:
                    raise IdempotencyScopeConflictError(
                        f"Idempotency key {idempotency_key!r} already committed to survey window "
                        f"{stored_window}; refusing to serve it for window {expected_window}"
                    )
            return receipt

    def commit_batch(
        self, *, batch_id: str, idempotency_key: str, rule_version: str, expected_revision: int,
        updated_weights: Sequence[float], sample_count: int, active_count: int, rational_digest: str,
        response_payload: Mapping[str, Any], shard_payloads: Sequence[Mapping[str, Any]],
        window: tuple[int, int] | None = None,
    ) -> tuple[BatchReceipt, bool]:
        """Atomically persist batch receipt, shard payloads, and weight checkpoint."""
        with self._lock:
            existing = self.get_receipt_by_idempotency(idempotency_key, expected_window=window)
            if existing is not None:
                return existing, True
            rule = self.get_rule(rule_version)
            if rule is None:
                raise KeyError(f"Rule version not registered in journal: {rule_version}")
            if rule.revision != expected_revision:
                raise RevisionConflictError(f"Stale revision for {rule_version}: expected {expected_revision}, actual {rule.revision}")

            now = _utc_now()
            next_rev = expected_revision + 1 if active_count > 0 else expected_revision
            w_json = json.dumps([float(v) for v in updated_weights])
            resp_copy = {**response_payload, "new_revision": next_rev}
            win_start, win_end = (window if window is not None else (None, None))
            cur = self._conn.execute(
                "UPDATE safety_rules SET revision=?, weights_json=?, updated_at=? WHERE rule_version=? AND revision=?",
                (next_rev, w_json, now, rule_version, expected_revision),
            )
            if cur.rowcount != 1:
                self._conn.rollback()
                raise RevisionConflictError(f"Concurrent revision update on {rule_version}")
            self._insert_checkpoint(rule_version, next_rev, batch_id, w_json, now)
            self._conn.execute(
                "INSERT INTO batch_receipts "
                "(batch_id, idempotency_key, rule_version, base_revision, new_revision, sample_count, "
                "active_count, rational_digest, weights_json, response_json, status, created_at, "
                "window_start_ms, window_end_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'committed', ?, ?, ?)",
                (batch_id, idempotency_key, rule_version, expected_revision, next_rev, sample_count, active_count, rational_digest, w_json, json.dumps(resp_copy, ensure_ascii=False), now, win_start, win_end),
            )
            for item in shard_payloads:
                self._conn.execute(
                    "INSERT INTO shard_entries (batch_id, shard_id, rule_version, base_revision, payload_json, retracted) VALUES (?, ?, ?, ?, ?, 0)",
                    (batch_id, str(item.get("shard_id", "shard-default")), rule_version, expected_revision, json.dumps(dict(item), ensure_ascii=False)),
                )
            self._conn.commit()
            receipt = self.get_receipt_by_idempotency(idempotency_key)
            assert receipt is not None
            return receipt, False

    def prepare_shard_retraction(self, shard_id: str, reason: str) -> RetractionPlan:
        """Mark a brigade shard retracted and return anchor checkpoint + surviving payloads."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT entry_id, batch_id, rule_version, base_revision FROM shard_entries WHERE shard_id=? AND retracted=0 ORDER BY entry_id ASC",
                (shard_id,),
            ).fetchall()
            if not rows:
                raise KeyError(f"No active shard entries found for shard_id={shard_id}")
            rule_ver = str(rows[0]["rule_version"])
            earliest_base = min(int(r["base_revision"]) for r in rows)
            retracted_batches = tuple(sorted({str(r["batch_id"]) for r in rows}))
            self._conn.execute("UPDATE shard_entries SET retracted=1, retract_reason=? WHERE shard_id=? AND retracted=0", (reason, shard_id))
            self._conn.execute("UPDATE window_samples SET retracted=1 WHERE shard_id=? AND retracted=0", (shard_id,))
            for b_id in retracted_batches:
                self._conn.execute("UPDATE batch_receipts SET status='partially_retracted' WHERE batch_id=?", (b_id,))
            anchor = self._conn.execute(
                "SELECT revision, weights_json FROM weight_checkpoints WHERE rule_version=? AND revision<=? ORDER BY revision DESC, checkpoint_id DESC LIMIT 1",
                (rule_ver, earliest_base),
            ).fetchone()
            if anchor is None:
                raise RuntimeError(f"Missing anchor checkpoint for {rule_ver} rev<={earliest_base}")
            surviving = self._conn.execute(
                "SELECT payload_json FROM shard_entries WHERE rule_version=? AND base_revision>=? AND retracted=0 ORDER BY entry_id ASC",
                (rule_ver, int(anchor["revision"])),
            ).fetchall()
            self._conn.commit()
            return RetractionPlan(
                shard_id, rule_ver, retracted_batches, int(anchor["revision"]),
                tuple(float(v) for v in json.loads(anchor["weights_json"])),
                tuple(json.loads(r["payload_json"]) for r in surviving),
            )

    def record_rollback_weights(self, rule_version: str, restored_weights: Sequence[float], batch_marker: str) -> RuleRecord:
        """Persist rolled-back / replayed weights after late shard retraction."""
        with self._lock:
            current = self.get_rule(rule_version)
            if current is None:
                raise KeyError(f"Unknown rule_version: {rule_version}")
            now, next_rev, w_json = _utc_now(), current.revision + 1, json.dumps([float(v) for v in restored_weights])
            self._conn.execute("UPDATE safety_rules SET revision=?, weights_json=?, updated_at=? WHERE rule_version=?", (next_rev, w_json, now, rule_version))
            self._insert_checkpoint(rule_version, next_rev, batch_marker, w_json, now)
            self._conn.commit()
            updated = self.get_rule(rule_version)
            assert updated is not None
            return updated

    def list_receipts(self, limit: int = 50) -> tuple[BatchReceipt, ...]:
        with self._lock:
            return tuple(self._row_to_receipt(r) for r in self._conn.execute("SELECT * FROM batch_receipts ORDER BY rowid DESC LIMIT ?", (int(limit),)).fetchall())

    def list_checkpoints(self, rule_version: str | None = None) -> tuple[WeightCheckpoint, ...]:
        with self._lock:
            sql = "SELECT * FROM weight_checkpoints" + (" WHERE rule_version=?" if rule_version else "") + " ORDER BY checkpoint_id ASC"
            params = (rule_version,) if rule_version else ()
            return tuple(
                WeightCheckpoint(int(r["checkpoint_id"]), r["rule_version"], int(r["revision"]), r["batch_id"], tuple(float(v) for v in json.loads(r["weights_json"])), r["created_at"])
                for r in self._conn.execute(sql, params).fetchall()
            )

    def summary(self) -> JournalSummary:
        with self._lock:
            queries = (
                "SELECT COUNT(*) FROM safety_rules", "SELECT COUNT(*) FROM batch_receipts",
                "SELECT COUNT(*) FROM weight_checkpoints", "SELECT COUNT(*) FROM shard_entries WHERE retracted=0",
                "SELECT COUNT(*) FROM shard_entries WHERE retracted=1",
            )
            return JournalSummary(self._journal_mode, *(int(self._conn.execute(q).fetchone()[0]) for q in queries))

    # ------------------------------------------------------------------
    # Shard alarm lifecycle (open on hard veto, explicit on-site clear)
    # ------------------------------------------------------------------

    def _row_to_alarm(self, r: sqlite3.Row) -> ShardAlarmRecord:
        return ShardAlarmRecord(
            int(r["alarm_id"]), r["shard_id"], r["rule_version"], r["status"], r["reason"],
            r["created_at"], r["cleared_at"],
        )

    def open_shard_alarms(self, shard_ids: Sequence[str], rule_version: str, reason: str) -> tuple[ShardAlarmRecord, ...]:
        """Open a persistent alarm for each shard; already-open shards keep their original record."""
        if not shard_ids:
            return ()
        with self._lock:
            now = _utc_now()
            created: list[ShardAlarmRecord] = []
            for shard_id in sorted(set(shard_ids)):
                existing = self._conn.execute(
                    "SELECT * FROM shard_alarms WHERE shard_id=? AND rule_version=? AND status='open' ORDER BY alarm_id DESC LIMIT 1",
                    (shard_id, rule_version),
                ).fetchone()
                if existing is not None:
                    created.append(self._row_to_alarm(existing))
                    continue
                cur = self._conn.execute(
                    "INSERT INTO shard_alarms (shard_id, rule_version, status, reason, created_at, cleared_at) VALUES (?, ?, 'open', ?, ?, NULL)",
                    (shard_id, rule_version, reason, now),
                )
                row = self._conn.execute("SELECT * FROM shard_alarms WHERE alarm_id=?", (cur.lastrowid,)).fetchone()
                assert row is not None
                created.append(self._row_to_alarm(row))
            self._conn.commit()
            return tuple(created)

    def clear_shard_alarm(self, shard_id: str, rule_version: str, reason: str) -> ShardAlarmRecord:
        """Mark the currently open alarm for a shard as cleared after on-site investigation."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM shard_alarms WHERE shard_id=? AND rule_version=? AND status='open' ORDER BY alarm_id DESC LIMIT 1",
                (shard_id, rule_version),
            ).fetchone()
            if row is None:
                raise KeyError(f"No open alarm for shard_id={shard_id} rule_version={rule_version}")
            now = _utc_now()
            self._conn.execute(
                "UPDATE shard_alarms SET status='cleared', cleared_at=? WHERE alarm_id=?",
                (now, row["alarm_id"]),
            )
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM shard_alarms WHERE alarm_id=?", (row["alarm_id"],)).fetchone()
            assert updated is not None
            return self._row_to_alarm(updated)

    def list_shard_alarms(self, rule_version: str | None = None, status: str | None = None) -> tuple[ShardAlarmRecord, ...]:
        with self._lock:
            sql, params = "SELECT * FROM shard_alarms", []
            clauses = []
            if rule_version is not None:
                clauses.append("rule_version=?")
                params.append(rule_version)
            if status is not None:
                clauses.append("status=?")
                params.append(status)
            if clauses:
                sql += " WHERE " + " AND ".join(clauses)
            sql += " ORDER BY alarm_id ASC"
            return tuple(self._row_to_alarm(r) for r in self._conn.execute(sql, tuple(params)).fetchall())

    def open_alarm_shard_ids(self, rule_version: str) -> frozenset[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT shard_id FROM shard_alarms WHERE rule_version=? AND status='open'",
                (rule_version,),
            ).fetchall()
            return frozenset(r["shard_id"] for r in rows)

    # ------------------------------------------------------------------
    # Survey-window ledger for split/retry/out-of-order whole-window replay
    # ------------------------------------------------------------------

    def upsert_window_samples(
        self,
        *,
        rule_version: str,
        window: tuple[int, int],
        batch_id: str,
        payloads: Sequence[Mapping[str, Any]],
    ) -> int:
        """Insert canonical samples into the window ledger, skipping keys already seen (retry-safe).

        Returns the number of newly stored samples; suppressed duplicates do not re-enter training.
        """
        if not payloads:
            return 0
        win_start, win_end = window
        with self._lock:
            inserted = 0
            for item in payloads:
                cur = self._conn.execute(
                    "INSERT OR IGNORE INTO window_samples "
                    "(rule_version, window_start_ms, window_end_ms, incident_id, truck_unit, "
                    "pad_config_id, survey_ts_ms, batch_id, shard_id, payload_json, retracted) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)",
                    (
                        rule_version, win_start, win_end,
                        str(item["incident_id"]), str(item["truck_unit"]),
                        str(item["pad_config_id"]), int(item["survey_ts_ms"]),
                        batch_id, str(item.get("shard_id", "shard-default")),
                        json.dumps(dict(item), ensure_ascii=False),
                    ),
                )
                inserted += int(cur.rowcount or 0)
            self._conn.commit()
            return inserted

    def load_window_samples(
        self, rule_version: str, window: tuple[int, int]
    ) -> tuple[WindowSampleRecord, ...]:
        """Load all non-retracted canonical samples ever accepted for one survey window."""
        win_start, win_end = window
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM window_samples WHERE rule_version=? AND window_start_ms=? AND window_end_ms=? "
                "AND retracted=0 ORDER BY incident_id ASC, truck_unit ASC, pad_config_id ASC, survey_ts_ms ASC",
                (rule_version, win_start, win_end),
            ).fetchall()
            return tuple(
                WindowSampleRecord(
                    r["rule_version"], int(r["window_start_ms"]), int(r["window_end_ms"]),
                    (r["incident_id"], r["truck_unit"], r["pad_config_id"], int(r["survey_ts_ms"])),
                    r["batch_id"], r["shard_id"], r["payload_json"], bool(r["retracted"]),
                )
                for r in rows
            )

    def window_sample_counts(self, rule_version: str, window: tuple[int, int]) -> tuple[int, int]:
        """Return (active_samples, retracted_samples) currently held for one survey window."""
        win_start, win_end = window
        with self._lock:
            rows = self._conn.execute(
                "SELECT retracted, COUNT(*) FROM window_samples WHERE rule_version=? AND window_start_ms=? AND window_end_ms=? GROUP BY retracted",
                (rule_version, win_start, win_end),
            ).fetchall()
            active = retracted = 0
            for r in rows:
                if int(r[0]) == 0:
                    active = int(r[1])
                else:
                    retracted = int(r[1])
            return active, retracted

    def get_window_anchor(self, rule_version: str, window: tuple[int, int]) -> RuleRecord | None:
        """Return the rule revision/weights at the first write into a survey window, if it exists."""
        win_start, win_end = window
        with self._lock:
            row = self._conn.execute(
                "SELECT anchor_revision FROM window_anchors WHERE rule_version=? AND window_start_ms=? AND window_end_ms=?",
                (rule_version, win_start, win_end),
            ).fetchone()
            if row is None:
                return None
            checkpoint = self._conn.execute(
                "SELECT r.* FROM weight_checkpoints r WHERE r.rule_version=? AND r.revision=? "
                "ORDER BY r.checkpoint_id ASC LIMIT 1",
                (rule_version, int(row["anchor_revision"])),
            ).fetchone()
            if checkpoint is None:
                rule = self.get_rule(rule_version)
                assert rule is not None and rule.revision == int(row["anchor_revision"])
                return rule
            return self._row_to_rule_from_checkpoint(checkpoint)

    def _row_to_rule_from_checkpoint(self, r: sqlite3.Row) -> RuleRecord:
        rule = self.get_rule(r["rule_version"])
        assert rule is not None
        return RuleRecord(
            rule.rule_version, int(r["revision"]),
            tuple(float(v) for v in json.loads(r["weights_json"])),
            rule.learning_rate, rule.l2_penalty, rule.grad_clip_norm, r["created_at"],
        )

    def ensure_window_anchor(
        self, rule_version: str, window: tuple[int, int], anchor_revision: int
    ) -> int:
        """Record the rule revision at the first write into a survey window; idempotent on retry."""
        win_start, win_end = window
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO window_anchors (rule_version, window_start_ms, window_end_ms, anchor_revision) "
                "VALUES (?, ?, ?, ?)",
                (rule_version, win_start, win_end, int(anchor_revision)),
            )
            row = self._conn.execute(
                "SELECT anchor_revision FROM window_anchors WHERE rule_version=? AND window_start_ms=? AND window_end_ms=?",
                (rule_version, win_start, win_end),
            ).fetchone()
            self._conn.commit()
            assert row is not None
            return int(row["anchor_revision"])
