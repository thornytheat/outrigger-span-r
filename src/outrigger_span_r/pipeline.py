"""End-to-end orchestration across all seven outrigger span ranking subsystems."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .chassis_audit import ChassisAuditService, generate_synthetic_candidates
from .load_normal import LoadNormalService, NormalizationSpec, load_normalization_specs
from .span_scorer import ScoringProfile, SpanScorerService, load_scoring_profiles
from .terrain_intake import (
    OutriggerCandidate,
    SurveyWindow,
    TerrainIntakeService,
    candidate_from_dict,
    slice_micro_batches,
)
from .tilt_veto import (
    TiltVetoService,
    VetoPolicy,
    load_veto_policy,
)
from .truck_journal import (
    RevisionConflictError,
    RuleRecord,
    TruckJournalService,
)


def _default_config_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "config"


def _l2_norm(vector: Sequence[float]) -> float:
    max_abs = max((abs(v) for v in vector), default=0.0)
    if max_abs == 0.0:
        return 0.0
    return max_abs * math.sqrt(math.fsum((v / max_abs) ** 2 for v in vector))


def _candidate_to_payload(c: OutriggerCandidate) -> dict[str, Any]:
    return {
        "incident_id": c.incident_id,
        "truck_unit": c.truck_unit,
        "brigade_id": c.brigade_id,
        "pad_config_id": c.pad_config_id,
        "survey_ts_ms": c.survey_ts_ms,
        "rule_version": c.rule_version,
        "jack_slots": [asdict(s) for s in c.jack_slots],
        "slope_deg": c.slope_deg,
        "wind_moment_knm": c.wind_moment_knm,
        "nominal_span_m": c.nominal_span_m,
        "lane_profile": c.lane_profile,
        "asymmetric_allowed": c.asymmetric_allowed,
        "counter_moment_ratio": c.counter_moment_ratio,
        "target_safety_rank": c.target_safety_rank,
        "shard_id": c.shard_id,
    }


class OutriggerRankingPipeline:
    """Coordinates intake, normalization, veto, exact reduction, scoring, journaling, and audit."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        config_dir: Path | None = None,
        default_rule_version: str = "fire-span-v2",
    ) -> None:
        cfg_dir = config_dir or _default_config_dir()
        profiles_file, limits_file = cfg_dir / "span_profiles.json", cfg_dir / "bearing_limits.json"
        self._norm_specs = load_normalization_specs(profiles_file, limits_file) if profiles_file.is_file() else {}
        self._scoring_profiles = load_scoring_profiles(profiles_file) if profiles_file.is_file() else {}
        self._veto_policy = load_veto_policy(limits_file) if limits_file.is_file() else VetoPolicy()

        self.intake = TerrainIntakeService()
        self.normalizer = LoadNormalService(self._norm_specs or None)
        self.veto = TiltVetoService(self._veto_policy)
        self.scorer = SpanScorerService(self._scoring_profiles or None, initial_rule_version=default_rule_version)
        self.journal = TruckJournalService(db_path=db_path)
        self.audit = ChassisAuditService(self._norm_specs or None, self._scoring_profiles or None, self._veto_policy)
        # Serializes rank submissions so concurrent idempotency-key collisions can only land once.
        self._submit_lock = threading.RLock()
        # Process-local memo of whole-window replays, keyed by window state fingerprint.
        self._window_replay_cache: dict[tuple, dict[str, Any]] = {}
        # Incremental exact-reduction cache: accumulator + verdict fingerprint per survey window.
        self._window_acc_cache: dict[tuple, dict[str, Any]] = {}
        # Per-window memo of the deterministic, sample-local intake -> normalize -> veto pipeline.
        self._window_pipe_cache: dict[tuple, dict[tuple, Any]] = {}
        # Per-window incrementally maintained ordered canonical-key sequence.
        self._window_seq_cache: dict[tuple, dict[str, Any]] = {}
        # Per-window memo of admission verdicts keyed by (open-alarm signature, canonical key).
        self._window_adm_cache: dict[tuple, dict[tuple, Any]] = {}
        # Process-local mirror of durable window ledger records keyed by canonical sample key.
        self._window_records_cache: dict[tuple, dict[tuple, Any]] = {}
        # Memoized ranked boards keyed by (admitted keys, frozen weights, admission statuses).
        self._board_cache: dict[tuple, Any] = {}

        profiles = list(self._scoring_profiles.values()) or [self.scorer.active_profile()]
        for profile in profiles:
            self.journal.ensure_profile(profile)
        self._sync_scorer_from_journal(default_rule_version)

    def close(self) -> None:
        self.journal.close()

    def _sync_scorer_from_journal(self, rule_version: str) -> RuleRecord:
        record = self.journal.get_rule(rule_version)
        if record is None:
            raise KeyError(f"Unknown safety rule_version: {rule_version}")
        if self.scorer.state.rule_version != rule_version:
            self.scorer.switch_rule_version(rule_version, weights=record.weights, revision=record.revision)
        else:
            self.scorer.restore_state(rule_version, record.weights, record.revision, self.scorer.state.step_count)
        return record

    def register_or_update_rule(
        self,
        *,
        rule_version: str,
        weights: Sequence[float],
        learning_rate: float = 0.065,
        l2_penalty: float = 0.0025,
        grad_clip_norm: float = 3.5,
        expected_revision: int | None = None,
        baselines: Sequence[float] | None = None,
        scales: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Register a new safety rule generation or update weights under optimistic lock."""
        profile = ScoringProfile(rule_version, learning_rate, l2_penalty, grad_clip_norm, tuple(float(w) for w in weights))
        record = self.journal.upsert_rule_with_lock(profile, expected_revision=expected_revision)
        self.scorer.register_profile(profile)
        if baselines is not None and scales is not None:
            self.normalizer.register_spec(NormalizationSpec(rule_version, tuple(float(b) for b in baselines), tuple(float(s) for s in scales)))
        elif rule_version not in self._norm_specs:
            base = self.normalizer.get_spec("fire-span-v2")
            self.normalizer.register_spec(NormalizationSpec(rule_version, base.baselines, base.scales))
        self.scorer.switch_rule_version(rule_version, weights=record.weights, revision=record.revision)
        return asdict(record)

    def _adjudicate(self, norm_batch, veto_res):
        """Apply shard-alarm gating on top of the sample-local veto decisions."""
        open_alarms = self.journal.open_alarm_shard_ids(norm_batch.rule_version)
        admission = self.veto.adjudicate_batch(norm_batch.samples, veto_res, open_alarms)
        if admission.alarms_opened:
            self.journal.open_shard_alarms(
                admission.alarms_opened, norm_batch.rule_version, reason="hard_safety_veto"
            )
        return admission

    def _ranked_board(self, norm_batch, veto_res, admission):
        """Build the board excluding held configurations; held items never enter ranking or training."""
        held_keys = frozenset(v.canonical_key for v in admission.verdicts if v.is_held)
        admitted_samples = tuple(s for s in norm_batch.samples if s.canonical_key not in held_keys)
        admitted_decisions = tuple(d for d in veto_res.decisions if d.canonical_key not in held_keys)
        board_key = (
            tuple(s.canonical_key for s in admitted_samples),
            self.scorer.state.weights,
            tuple((d.canonical_key, d.status) for d in admitted_decisions),
        )
        cached = self._board_cache.get(board_key)
        if cached is not None:
            return cached
        ranked = self.scorer.rank_candidates(admitted_samples, admitted_decisions)
        self._board_cache[board_key] = ranked
        return ranked

    def _evaluate_candidates(self, candidates: Sequence[OutriggerCandidate], rule_version: str, window):
        """Run intake -> normalization -> veto -> alarm-aware adjudication for one candidate set."""
        intake_batch = self.intake.ingest(candidates, window=window)
        norm_batch = self.normalizer.normalize_batch(
            intake_batch.samples, rule_version, require_matching_version=True
        )
        veto_res = self.veto.evaluate_batch(norm_batch.samples)
        admission = self._adjudicate(norm_batch, veto_res)
        return intake_batch, norm_batch, veto_res, admission

    def submit_ranking_batch(
        self,
        candidates: Sequence[OutriggerCandidate | Mapping[str, Any]],
        *,
        rule_version: str = "fire-span-v2",
        batch_id: str | None = None,
        idempotency_key: str | None = None,
        micro_batch_size: int = 4,
        window: SurveyWindow | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        """Run deterministic ranking and a single effective gradient step with WAL receipt semantics.

        With a survey window, every accepted sample is appended to a per-window ledger and the whole
        surviving window is re-anchored and replayed as one step: split batches, out-of-order
        arrivals, and retries therefore produce exactly the same weights and one whole-window board,
        while an idempotency key reused against a different window raises IdempotencyScopeConflictError.
        """
        parsed = [c if isinstance(c, OutriggerCandidate) else candidate_from_dict(dict(c)) for c in candidates]
        canonical_payloads = [_candidate_to_payload(c) for c in parsed]

        if idempotency_key is None:
            raw_sig = json.dumps({"rule": rule_version, "items": canonical_payloads}, sort_keys=True, ensure_ascii=False)
            idempotency_key = "idem-" + hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:16]
        if batch_id is None:
            batch_id = "batch-" + hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()[:12]

        window_pair = (window.start_ms, window.end_ms) if window is not None else None

        with self._submit_lock:
            cached = self.journal.get_receipt_by_idempotency(idempotency_key, expected_window=window_pair)
            if cached is not None:
                return {**cached.response_payload, "idempotent_replay": True}

            rule_rec = self._sync_scorer_from_journal(rule_version)
            lock_rev = rule_rec.revision if expected_revision is None else int(expected_revision)
            if lock_rev != rule_rec.revision:
                raise RevisionConflictError(f"Expected revision {lock_rev} != current {rule_rec.revision}")

            intake_batch, norm_batch, veto_res, admission = self._evaluate_candidates(parsed, rule_version, window)
            before_ranked = self._ranked_board(norm_batch, veto_res, admission)

            window_stats: dict[str, Any] = {}
            suppressed_count = 0
            if window is not None:
                accepted_payloads = [
                    payload
                    for cand, payload in zip(parsed, canonical_payloads)
                    if (cand.incident_id, cand.truck_unit, cand.pad_config_id, cand.survey_ts_ms)
                    in {s.canonical_key for s in intake_batch.samples}
                ]
                # The anchor is the rule revision at the window's first write; every later split or
                # retry re-evaluates the whole window from that same anchor so weights step once.
                self.journal.ensure_window_anchor(rule_version, window_pair, anchor_revision=lock_rev)
                new_sample_count = self.journal.upsert_window_samples(
                    rule_version=rule_version, window=window_pair, batch_id=batch_id, payloads=accepted_payloads,
                )
                suppressed_count = len(accepted_payloads) - new_sample_count
                replay = self._replay_window(rule_version, window)
                step = replay["step"]
                norm_batch = replay["norm_batch"]
                veto_res = replay["veto_res"]
                admission = replay["admission"]
                active_total, retracted_total = self.journal.window_sample_counts(rule_version, window_pair)
                anchor_record = self.journal.get_window_anchor(rule_version, window_pair)
                window_stats = {
                    "window_start_ms": window.start_ms,
                    "window_end_ms": window.end_ms,
                    "window_anchor_revision": anchor_record.revision if anchor_record else lock_rev,
                    "window_active_sample_count": active_total,
                    "window_retracted_sample_count": retracted_total,
                    "window_new_sample_count": new_sample_count,
                    "window_suppressed_duplicate_count": suppressed_count,
                }
            else:
                dec_map = {d.canonical_key: d for d in veto_res.decisions}
                norm_map = {s.canonical_key: s for s in norm_batch.samples}
                for chunk in slice_micro_batches(intake_batch.samples, max(1, micro_batch_size)):
                    self.scorer.accumulate_micro_batch(
                        tuple(norm_map[m.canonical_key] for m in chunk),
                        tuple(dec_map[m.canonical_key] for m in chunk),
                    )
                step = self.scorer.apply_accumulated_step()

            after_ranked = self._ranked_board(norm_batch, veto_res, admission)
            reconcile = self.audit.reconcile_rankings(before_ranked, after_ranked)

            response_body: dict[str, Any] = {
                "batch_id": batch_id,
                "idempotency_key": idempotency_key,
                "idempotent_replay": False,
                "rule_version": rule_version,
                "base_revision": lock_rev,
                "new_revision": step.new_revision,
                "accepted_count": intake_batch.accepted_count,
                "dropped_window_count": intake_batch.dropped_before_window + intake_batch.dropped_at_or_after_window,
                "padded_slots_masked": intake_batch.total_padded_slots_masked,
                "sentinel_replacements": norm_batch.sentinel_replacements,
                "vetoed_count": veto_res.vetoed_count,
                "protected_narrow_alley_count": veto_res.protected_narrow_alley_count,
                "quarantined_shards": list(veto_res.quarantined_shards),
                "admitted_to_board_count": admission.admitted_count,
                "held_vetoed_count": admission.held_vetoed_count,
                "held_missing_under_alarm_count": admission.held_missing_count,
                "released_narrow_alley_count": admission.released_narrow_alley_count,
                "open_alarm_shards": list(admission.open_alarm_shards),
                "rational_digest": step.reduction_report.rational_digest,
                "updated_weights": [round(w, 10) for w in step.updated_weights],
                "was_grad_clipped": step.was_clipped,
                "reconciliation": asdict(reconcile),
                "ranked_candidates": [
                    {
                        "rank": it.rank_position, "incident_id": it.incident_id, "truck_unit": it.truck_unit,
                        "pad_config_id": it.pad_config_id, "shard_id": it.shard_id,
                        "safety_probability": round(it.safety_probability, 8), "effective_weight": it.effective_weight,
                        "veto_status": it.veto_status, "vetoed": it.vetoed, "narrow_alley_preserved": it.narrow_alley_preserved,
                    }
                    for it in after_ranked
                ],
                "held_candidates": [
                    {
                        "incident_id": key[0], "truck_unit": key[1], "pad_config_id": key[2],
                        "survey_ts_ms": key[3], "shard_id": verdict.shard_id,
                        "admission_status": verdict.status, "reason": verdict.reason,
                    }
                    for key, verdict in sorted(
                        ((v.canonical_key, v) for v in admission.verdicts if v.is_held),
                        key=lambda pair: pair[0],
                    )
                ],
                **window_stats,
            }

            accepted_keys = {s.canonical_key for s in intake_batch.samples}
            accepted_payloads = [
                payload for cand, payload in zip(parsed, canonical_payloads)
                if (cand.incident_id, cand.truck_unit, cand.pad_config_id, cand.survey_ts_ms) in accepted_keys
            ]
            receipt, replayed = self.journal.commit_batch(
                batch_id=batch_id, idempotency_key=idempotency_key, rule_version=rule_version,
                expected_revision=lock_rev, updated_weights=step.updated_weights,
                sample_count=intake_batch.accepted_count, active_count=step.reduction_report.active_count,
                rational_digest=step.reduction_report.rational_digest, response_payload=response_body,
                shard_payloads=accepted_payloads, window=window_pair,
            )
            if not replayed:
                committed = self.journal.get_rule(rule_version)
                assert committed is not None
                self.scorer.restore_state(rule_version, committed.weights, committed.revision)
            return {**receipt.response_payload, "idempotent_replay": True} if replayed else response_body

    def _invalidate_window_cache(self, rule_version: str | None = None, window_pair: tuple[int, int] | None = None) -> None:
        """Drop cached replays after alarm/shard changes that would alter adjudication."""
        if rule_version is None and window_pair is None:
            self._window_replay_cache.clear()
            self._window_pipe_cache.clear()
            self._window_acc_cache.clear()
            self._window_seq_cache.clear()
            self._window_adm_cache.clear()
            self._window_records_cache.clear()
            return

        def _matches(key: tuple) -> bool:
            return (rule_version is None or key[0] == rule_version) and (
                window_pair is None or key[1] == window_pair
            )

        self._window_replay_cache = {k: v for k, v in self._window_replay_cache.items() if not _matches(k)}
        self._window_pipe_cache = {k: v for k, v in self._window_pipe_cache.items() if not _matches(k)}
        self._window_acc_cache = {k: v for k, v in self._window_acc_cache.items() if not _matches(k)}
        self._window_seq_cache = {k: v for k, v in self._window_seq_cache.items() if not _matches(k)}
        self._window_adm_cache = {k: v for k, v in self._window_adm_cache.items() if not _matches(k)}
        self._window_records_cache = {k: v for k, v in self._window_records_cache.items() if not _matches(k)}

    def _replay_window(self, rule_version: str, window: SurveyWindow) -> dict[str, Any]:
        """Restore the window anchor checkpoint and replay every surviving sample as one step.

        Two memo layers keep this linear in the number of samples:
        * identical window fingerprints (pure retries / duplicate re-submissions) return O(1);
        * sample-local intake/normalize/veto results are memoized by canonical key, so a growing
          window only runs the deterministic pre-processing on the newly added samples. The exact
          rational reduction itself is a single O(N) pass per call with no repeated merge shifts.
        """
        from .tilt_veto.contracts import VetoBatchResult

        window_pair = (window.start_ms, window.end_ms)
        active_total, retracted_total = self.journal.window_sample_counts(rule_version, window_pair)
        open_alarms = tuple(sorted(self.journal.open_alarm_shard_ids(rule_version)))
        fingerprint = (rule_version, window.start_ms, window.end_ms, active_total, retracted_total, open_alarms)
        cached = self._window_replay_cache.get(fingerprint)
        if cached is not None:
            # restore_state also zeroes any pending micro-batch accumulator.
            self.scorer.restore_state(
                rule_version, cached["step"].updated_weights, cached["step"].new_revision
            )
            return cached

        anchor = self.journal.get_window_anchor(rule_version, window_pair)
        if anchor is None:
            raise KeyError(f"Missing window anchor for {rule_version} {window}")
        # Process-local mirror of the SQLite window ledger (the DB remains the durable source of
        # truth); populated on upsert so growing-window replays avoid an O(N) SQL scan each call.
        mem = self._window_records_cache.setdefault((rule_version, window_pair), {})
        if len(mem) != active_total:
            mem.clear()
            for record in self.journal.load_window_samples(rule_version, window_pair):
                mem[record.canonical_key] = record
        records = tuple(mem.values())
        ledger_keys = set(mem.keys())

        self.scorer.restore_state(rule_version, anchor.weights, anchor.revision)

        # The intake -> normalize -> veto stages are sample-local and deterministic; memoize them
        # by canonical key so a growing window only parses and processes the newly added samples.
        pipe_cache = self._window_pipe_cache.setdefault((rule_version, window_pair), {})
        fresh_records = [r for r in records if r.canonical_key not in pipe_cache]
        if fresh_records:
            fresh_candidates = [candidate_from_dict(json.loads(r.payload_json)) for r in fresh_records]
            fresh_intake = self.intake.ingest(fresh_candidates, window=window)
            fresh_norm = self.normalizer.normalize_batch(
                fresh_intake.samples, rule_version, require_matching_version=True
            )
            fresh_veto = self.veto.evaluate_batch(fresh_norm.samples)
            for sample, decision in zip(fresh_norm.samples, fresh_veto.decisions):
                pipe_cache[sample.canonical_key] = (sample, decision)

        # Incrementally maintain the sorted canonical-key sequence via an O(k) merge instead of
        # re-sorting O(N) keys on every split.
        from heapq import merge

        seq_cache = self._window_seq_cache.setdefault((rule_version, window_pair), {})
        if fresh_records:
            new_keys = tuple(sorted(r.canonical_key for r in fresh_records))
            prev_keys = seq_cache.get("ordered_keys", ())
            seq_cache["ordered_keys"] = tuple(dict.fromkeys(merge(prev_keys, new_keys)))
        ordered_keys = tuple(k for k in seq_cache.get("ordered_keys", ()) if k in ledger_keys)
        norm_samples = tuple(pipe_cache[key][0] for key in ordered_keys)
        veto_decisions = tuple(pipe_cache[key][1] for key in ordered_keys)

        def _count(predicate, decisions: tuple = veto_decisions) -> int:
            return sum(1 for d in decisions if predicate(d))

        veto_res = VetoBatchResult(
            decisions=veto_decisions,
            vetoed_count=_count(lambda d: d.is_vetoed),
            downweighted_count=_count(lambda d: d.status.startswith("downweighted")),
            protected_narrow_alley_count=_count(lambda d: d.narrow_alley_preserved),
            quarantined_shards=tuple(sorted({d.shard_id for d in veto_decisions if d.is_vetoed})),
        )
        from .load_normal.contracts import NormalizedBatch

        norm_batch = NormalizedBatch(
            rule_version=rule_version,
            samples=norm_samples,
            sentinel_replacements=sum(s.missing_count for s in norm_samples),
            extreme_clamped_count=sum(1 for s in norm_samples if s.extreme_clamped),
            zero_variance_guarded=(),
        )

        # Admission is sample-local given the open-alarm set. First derive any alarms this batch
        # opens (hard vetoes) and persist them, then adjudicate every sample against the *final*
        # alarm signature so whole-batch and split executions gate missing points identically.
        prior_alarm_sig = tuple(sorted(self.journal.open_alarm_shard_ids(rule_version)))
        opening_shards = tuple(sorted({
            d.shard_id for d in veto_decisions if d.status == "quarantined_veto"
        }))
        if opening_shards:
            self.journal.open_shard_alarms(opening_shards, rule_version, reason="hard_safety_veto")
        alarm_sig = tuple(sorted(self.journal.open_alarm_shard_ids(rule_version)))

        adm_cache = self._window_adm_cache.setdefault((rule_version, window_pair), {})
        fresh_adm_keys = [key for key in ordered_keys if adm_cache.get(key, (None,))[0] != alarm_sig]
        if fresh_adm_keys:
            target_norm = tuple(pipe_cache[key][0] for key in fresh_adm_keys)
            target_veto = VetoBatchResult(
                decisions=tuple(pipe_cache[key][1] for key in fresh_adm_keys),
                vetoed_count=0, downweighted_count=0, protected_narrow_alley_count=0,
            )
            partial_adm = self.veto.adjudicate_batch(target_norm, target_veto, frozenset(alarm_sig))
            for verdict in partial_adm.verdicts:
                adm_cache[verdict.canonical_key] = (alarm_sig, verdict)
        from .tilt_veto.contracts import AdmissionBatchResult

        all_verdicts = tuple(adm_cache[key][1] for key in ordered_keys)
        admission = AdmissionBatchResult(
            verdicts=all_verdicts,
            admitted_count=sum(1 for v in all_verdicts if not v.is_held),
            held_vetoed_count=sum(1 for v in all_verdicts if v.status == "held_vetoed"),
            held_missing_count=sum(1 for v in all_verdicts if v.status == "held_missing_under_open_alarm"),
            released_narrow_alley_count=sum(
                1 for v in all_verdicts if v.reason == "system_adjudicated_narrow_alley_release"
            ),
            alarms_opened=opening_shards,
            open_alarm_shards=alarm_sig,
        )

        # Incremental additive exact reduction. The accumulator is reused as long as every
        # previously adjudicated sample keeps the same discrete admission status (continuous weights
        # already flow through the contributions). New samples are folded in O(k); only when an alarm
        # changes an existing sample's gating do we fall back to one full additive rebuild.
        current_verdicts = {v.canonical_key: v.status for v in admission.verdicts}
        prior = self._window_acc_cache.get((rule_version, window_pair))
        gating_unchanged = (
            prior is not None
            and prior["anchor_revision"] == anchor.revision
            and all(
                current_verdicts.get(key) == status
                for key, status in prior["verdict_by_key"].items()
            )
        )
        if gating_unchanged:
            assert prior is not None
            additive_acc = prior["accumulator"]
            seen_keys = set(additive_acc.sample_keys)
        else:
            from .jack_combiner import AdditiveWindowAccumulator

            additive_acc = AdditiveWindowAccumulator.empty(rule_version, len(anchor.weights))
            seen_keys = set()

        dec_map = {d.canonical_key: d for d in veto_res.decisions}
        norm_map = {s.canonical_key: s for s in norm_batch.samples}
        fresh_samples = tuple(
            norm_map[s.canonical_key] for s in norm_batch.samples if s.canonical_key not in seen_keys
        )
        if fresh_samples:
            fresh_decisions = tuple(dec_map[s.canonical_key] for s in fresh_samples)
            contributions = self.scorer.build_contributions(fresh_samples, fresh_decisions)
            additive_acc = additive_acc.add_contributions(contributions)

        report = additive_acc.finalize()
        from .span_scorer.contracts import StepOutcome

        prev_w, prev_rev = anchor.weights, anchor.revision
        raw_norm = 0.0
        if report.active_count == 0 or report.weight_total <= 0.0:
            updated_weights, new_revision, was_clipped, clipped_norm = prev_w, prev_rev, False, 0.0
        else:
            profile = self.scorer.active_profile()
            reg_g = tuple(g + profile.l2_penalty * w for g, w in zip(report.mean_gradient, prev_w))
            raw_norm = _l2_norm(reg_g)
            was_clipped = raw_norm > profile.grad_clip_norm
            scale = (profile.grad_clip_norm / raw_norm) if (was_clipped and raw_norm > 0.0) else 1.0
            updated_weights = tuple(
                w - profile.learning_rate * g * scale for w, g in zip(prev_w, reg_g)
            )
            clipped_norm = profile.grad_clip_norm if was_clipped else raw_norm
            new_revision = prev_rev + 1
        step = StepOutcome(
            rule_version, prev_rev, new_revision, prev_w, updated_weights,
            raw_norm if report.active_count else 0.0, clipped_norm, was_clipped, report,
        )
        self.scorer.restore_state(rule_version, updated_weights, new_revision)
        result = {
            "step": step,
            "intake_batch": None,
            "norm_batch": norm_batch,
            "veto_res": veto_res,
            "admission": admission,
        }
        self._window_acc_cache[(rule_version, window_pair)] = {
            "verdict_by_key": current_verdicts,
            "anchor_revision": anchor.revision,
            "accumulator": additive_acc,
            "sample_keys": tuple(s.canonical_key for s in norm_batch.samples),
        }
        # Keep only the latest replay per (rule, window) so cache memory stays O(window size).
        scope = (rule_version, window.start_ms, window.end_ms)
        for stale_key in [key for key in self._window_replay_cache if (key[0], key[1], key[2]) == scope]:
            del self._window_replay_cache[stale_key]
        self._window_replay_cache[fingerprint] = result
        return result

    def clear_shard_alarm(self, shard_id: str, reason: str, rule_version: str | None = None) -> dict[str, Any]:
        """Clear an open brigade-shard alarm after on-site investigation and re-adjudicate its samples."""
        version = rule_version or self.scorer.state.rule_version
        record = self.journal.clear_shard_alarm(shard_id, version, reason)
        self._invalidate_window_cache(rule_version=version)
        return {
            "shard_id": record.shard_id,
            "rule_version": record.rule_version,
            "status": record.status,
            "reason": reason,
            "cleared_at": record.cleared_at,
        }

    def list_shard_alarms(self, rule_version: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        return [asdict(r) for r in self.journal.list_shard_alarms(rule_version=rule_version, status=status)]

    def retract_brigade_shard(self, shard_id: str, reason: str = "late_survey_retraction") -> dict[str, Any]:
        """Retract a committed brigade shard and replay surviving shards from anchor checkpoint."""
        self._invalidate_window_cache()
        plan = self.journal.prepare_shard_retraction(shard_id=shard_id, reason=reason)
        self.scorer.restore_state(plan.rule_version, plan.anchor_weights, plan.anchor_revision)
        replayed_count = 0
        if plan.remaining_shard_payloads:
            surviving = [candidate_from_dict(item) for item in plan.remaining_shard_payloads]
            intake_batch = self.intake.ingest(surviving)
            norm_batch = self.normalizer.normalize_batch(intake_batch.samples, plan.rule_version)
            veto_res = self.veto.evaluate_batch(norm_batch.samples)
            self.scorer.accumulate_micro_batch(norm_batch.samples, veto_res.decisions)
            replayed_weights = self.scorer.apply_accumulated_step().updated_weights
            replayed_count = intake_batch.accepted_count
        else:
            replayed_weights = plan.anchor_weights

        updated_rule = self.journal.record_rollback_weights(plan.rule_version, replayed_weights, f"retract:{shard_id}")
        self.scorer.restore_state(updated_rule.rule_version, updated_rule.weights, updated_rule.revision)
        return {
            "retracted_shard_id": shard_id, "reason": reason, "rule_version": updated_rule.rule_version,
            "retracted_batches": list(plan.retracted_batches), "anchor_revision": plan.anchor_revision,
            "surviving_replayed_count": replayed_count, "new_revision": updated_rule.revision,
            "restored_weights": [round(w, 10) for w in updated_rule.weights],
        }

    def get_journal_snapshot(self, limit: int = 20) -> dict[str, Any]:
        """Return current rules, recent receipts, checkpoints, and WAL summary."""
        return {
            "summary": asdict(self.journal.summary()),
            "rules": [asdict(r) for r in self.journal.list_rules()],
            "recent_receipts": [
                {
                    "batch_id": r.batch_id, "idempotency_key": r.idempotency_key, "rule_version": r.rule_version,
                    "base_revision": r.base_revision, "new_revision": r.new_revision, "sample_count": r.sample_count,
                    "active_count": r.active_count, "rational_digest": r.rational_digest, "status": r.status,
                    "created_at": r.created_at,
                }
                for r in self.journal.list_receipts(limit=limit)
            ],
            "checkpoints": [asdict(c) for c in self.journal.list_checkpoints()[-limit:]],
        }

    def run_demo(self) -> dict[str, Any]:
        """Execute an end-to-end demonstration including ranking, five-mode parity, and rollback."""
        candidates = generate_synthetic_candidates(16, rule_version="fire-span-v2", seed=1422)
        window = SurveyWindow(candidates[0].survey_ts_ms, candidates[-1].survey_ts_ms + 1)
        batch_res = self.submit_ranking_batch(
            candidates, rule_version="fire-span-v2", batch_id="demo-batch-01",
            idempotency_key="demo-idem-01", micro_batch_size=3, window=window,
        )
        parity = self.audit.verify_five_mode_parity(candidates, "fire-span-v2", 3, window)
        return {
            "demo_batch": batch_res,
            "five_mode_parity": {
                "passed": parity.passed, "all_digests_match": parity.all_digests_match,
                "all_rankings_match": parity.all_rankings_match, "max_weight_diff": parity.max_weight_diff,
                "max_grad_diff": parity.max_grad_diff, "max_var_diff": parity.max_var_diff,
                "modes": [m.mode_name for m in parity.modes],
            },
            "journal": self.get_journal_snapshot(limit=5)["summary"],
        }

    def run_fault_replay(self) -> dict[str, Any]:
        """Replay cavity collapse, sentinel dropout, narrow alley rescue, and shard retraction."""
        candidates = generate_synthetic_candidates(12, rule_version="fire-span-v2", seed=99)
        target_shard = "shard-brigade-harbor"
        clean_only = [c for c in candidates if c.shard_id != target_shard]
        first = self.submit_ranking_batch(candidates, batch_id="fault-replay-full", idempotency_key="fault-replay-idem-1")
        retracted = self.retract_brigade_shard(target_shard, reason="false_positive_hydrant_sensor")

        ref = OutriggerRankingPipeline(db_path=":memory:")
        try:
            ref_res = ref.submit_ranking_batch(clean_only, batch_id="fault-replay-clean", idempotency_key="fault-replay-clean-idem")
        finally:
            ref.close()

        max_diff = max(abs(a - b) for a, b in zip(retracted["restored_weights"], ref_res["updated_weights"]))
        return {
            "initial_vetoed": first["vetoed_count"],
            "initial_narrow_alley_preserved": first["protected_narrow_alley_count"],
            "retracted_shard": target_shard,
            "rollback_weights": retracted["restored_weights"],
            "clean_reference_weights": ref_res["updated_weights"],
            "max_rollback_weight_diff": max_diff,
            "exact_rollback_match": max_diff == 0.0,
        }
