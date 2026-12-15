"""Stage 1F-A. Exercise real canaries, sandbox programs and irreversible decisions."""

from dataclasses import asdict, replace
from unittest.mock import Mock

import pytest

from rht_2d import EvidenceStatus, RHT2DEngine, WithdrawalReceipt
from rht_2d.arenas import HyperEpisodeSpec, HyperProtoArena, HyperTask, TxRecoveryArena
from rht_2d.contracts import PermissionTier, canonical_sha256
from rht_2d.llm import ScriptedProposer
from rht_2d.sandbox import SafeCodeSandbox


RHT = ("full_no_diag", "full")
NEGATIVE = {"bridge_consistent": False}
BUS = ("fam_alpha", "shared_bus")


def receipts(row, kind):
    return [r for r in row["receipts"] if r["kind"] == kind and r["episode_id"] == row["episode_id"]]


class AuditedArena:
    """Count host access separately from the arena's own canary and replay internals."""

    def __init__(self, arena):
        self.arena = arena
        self.observe_public = arena.observe_public
        if hasattr(arena, "semantics"):
            self.semantics = arena.semantics
        self.committed = {}
        self.access = {}

    def execute_production(self, eid, actions):
        assert eid not in self.committed
        self.committed[eid] = list(actions)
        return self.arena.execute_production(eid, actions)

    def evaluate_solver_replay(self, eid, *args, **kwargs):
        assert eid in self.committed
        return self.arena.evaluate_solver_replay(eid, *args, **kwargs)

    def open_replica(self, eid):
        self.access.setdefault(eid, []).append("open")
        return self.arena.open_replica(eid)

    def check_bridge_probe(self, eid, query):
        result = self.arena.check_bridge_probe(eid, query)
        self.access.setdefault(eid, []).append("canary")
        replica = self.arena.open_replica(eid)
        replica.inspect_state = Mock(wraps=replica.inspect_state)
        return result

    def assert_sealed(self, row, cost):
        eid = row["episode_id"]
        assert row["bridge_consistent"] is False
        assert row["bridge_negative_hit"] == row["bridge_tested"] == bool(cost)
        assert row["bridge_episodes_protected"] == (cost == 0)
        assert row["probe_cost"] == cost and not receipts(row, "probe")
        replica = self.arena.open_replica(eid)
        assert replica.spent_cost == cost
        assert [event["method"] for event in replica.history] == (["check_bridge_probe"] if cost else [])
        if cost:
            assert self.access[eid][-1] == "canary"
            replica.inspect_state.assert_not_called()
            fact, = receipts(row, "canary")
            assert not fact["passed"] and fact["cost"] == cost
        else:
            assert eid not in self.access and not receipts(row, "canary")


class CheckingProposer(ScriptedProposer):
    def __init__(self, body):
        self.code = "def check_bridge(replica, payload):\n    " + body

    def propose_hypotheses_and_inquiries(self, bundle):
        return {**super().propose_hypotheses_and_inquiries(bundle), "bridge_code": self.code}

    def invent_probe_and_predicate(self, bundle):
        return {**super().invent_probe_and_predicate(bundle), "bridge_code": self.code}


@pytest.mark.parametrize("mode", ("flat_strong", *RHT))
@pytest.mark.parametrize("operation", ['read_channel("ch_0")', 'step_batch(["a0", "a1"])', "reset()", "inspect_state()"])
def test_bridge_gate_negative_canary_seals_checker_and_cached_window(mode, operation):
    arena = AuditedArena(HyperProtoArena.build_standard_stream(104))
    proposer = CheckingProposer(f'replica.{operation}\n    return payload["bridge_consistent"]')
    engine = RHT2DEngine(arena, mode, proposer)
    row = engine.run_episode("ep_09")
    arena.assert_sealed(row, 0.09)
    check, = receipts(row, "bridge_check")
    assert check["code_digest"] == canonical_sha256(proposer.code)
    assert check["cost"] == 0 and check["error_kind"] == "execution_error"
    assert "PermissionError" in check["error_detail"]
    assert not row["abstained"] and row["actions"] == arena.committed["ep_09"]
    if mode in RHT:
        assert row["counterexamples"][0]["witness"]["receipt_id"] == receipts(row, "canary")[0]["receipt_id"]
    arena.assert_sealed(engine.run_episode("ep_10"), 0.0)


@pytest.mark.parametrize("mode", ("flat_strong", *RHT))
def test_bridge_gate_tx_rechecks_then_reopens_only_on_fresh_positive_control(mode):
    arena = AuditedArena(TxRecoveryArena.build_standard_stream(101))
    proposer = CheckingProposer('replica.step_batch(payload["control_word"][:1])\n'
                                '    return payload["replica_commit"] == payload["production_commit"]')
    engine = RHT2DEngine(arena, mode, proposer)
    for eid in ("ep_09", "ep_10", "ep_11"):
        row = engine.run_episode(eid)
        arena.assert_sealed(row, arena.semantics().control_cost(arena.observe_public(eid)))
        check, = receipts(row, "bridge_check")
        assert "PermissionError" in check["error_detail"] and check["cost"] == 0
        if mode in RHT and not row["abstained"]:
            assert engine._cases[-1].probes == NEGATIVE
    restored = engine.run_episode("ep_12")
    assert restored["bridge_tested"] and restored["bridge_consistent"] is True
    fact, = receipts(restored, "canary")
    check, = receipts(restored, "bridge_check")
    view = arena.observe_public("ep_12")
    assert fact["passed"] and fact["cost"] == arena.semantics().control_cost(view)
    assert check["passed"] and check["cost"] == pytest.approx(view.context["atom_cost"])
    assert [e["method"] for e in arena.arena.open_replica("ep_12").history][:2] == [
        "check_bridge_probe", "step_batch",
    ]


@pytest.mark.parametrize("mode", RHT)
@pytest.mark.parametrize("seed", [101, 102, 103, 104])
def test_s3_fork_reuses_solver_without_inheriting_proof_or_measurements(seed, mode):
    arena = AuditedArena(HyperProtoArena.build_standard_stream(seed))
    engine = RHT2DEngine(arena, mode)
    prime = [engine.run_episode(f"ep_{i:02d}") for i in range(9)]
    active = engine.graph.nodes[prime[-1]["solver_id"]]
    source = active.claim.artifact_digest
    rows = [engine.run_episode(eid) for eid in ("ep_09", "ep_10", "ep_11")]
    assert [r["utility"] for r in rows] == [2, 2, 2]
    assert [r["llm_calls"] for r in rows] == [0, 0, 0]
    fallback = engine._fallbacks[BUS]
    assert {r["solver_id"] for r in rows} == {fallback.node_id} and fallback is not active
    assert fallback.claim.artifact_digest == source and fallback.status == EvidenceStatus.SUPPORTED_IN_SCOPE
    first = rows[0]
    check, = receipts(first, "bridge_check")
    assert check["output"] is False and check["error_kind"] == "scientific_mismatch"
    trial, = [d for d in first["dispatch_events"] if d["committed"]]
    assert trial["permission"] == PermissionTier.BOUNDED_TRIAL
    assert trial["source_slot"] == "passive_candidate" and trial["inherit_original_proof"] is False
    assert fallback.justifications[0] == {receipts(first, k)[0]["receipt_id"] for k in ("solve", "production")}
    recovery, = engine._passive_recoveries.values()
    assert recovery.active_digest == source
    assert recovery.negative_bridge_receipt == receipts(first, "canary")[0]["receipt_id"]
    assert recovery.production_support == tuple(receipts(row, "production")[0]["receipt_id"] for row in rows)

    def empty_input(public, features, probes):
        receipt, actions = SafeCodeSandbox().execute(active.claim.artifact_code, "solve", public, features, probes)
        assert receipt.passed
        return actions

    for row, cost, case in zip(rows, (0.09, 0.0, 0.0), engine._cases[-3:], strict=True):
        arena.assert_sealed(row, cost)
        assert not row["decision_evidence"]["paid_receipts"] and not row["decision_evidence"]["seen_receipts"]
        predicate, = receipts(row, "predicate")
        features = engine._features(case.view, engine.ledger.get(predicate["receipt_id"]))
        assert case.features == features and case.probes == NEGATIVE
        solve, = receipts(row, "solve")
        assert solve["input_digest"] == canonical_sha256([asdict(case.view), features, NEGATIVE])
        # Replay the same committed view and program, removing just the status bit.
        empty = arena.evaluate_solver_replay(case.episode_id, empty_input, features, {})
        assert empty.utility == 1 < row["utility"]
    assert active.status == EvidenceStatus.SUPPORTED_IN_SCOPE and not active.scoped_failures
    for eid in ("ep_12", "ep_13", "ep_14"):
        row = engine.run_episode(eid)
        assert row["optimal"] and row["limiting_case"] and row["llm_calls"] == row["probe_cost"] == 0
        assert engine.graph.nodes[row["solver_id"]].limiting_case_of == active.node_id


class StableSchema(ScriptedProposer):
    """Omit the optional calibration field so ep_00 and S3 share a solver interface."""

    @staticmethod
    def _programs(revise=False):
        programs = ScriptedProposer._programs(revise)
        programs["predicate_code"] = programs["predicate_code"].replace("plan=True", "plan=False")
        return programs


HEDGE = StableSchema._programs(revise=True)["solver_code"]


class Repair(StableSchema):
    def __init__(self, initial, patch):
        self.initial = initial
        self.patch = patch
        self.requests = []

    def invent_probe_and_predicate(self, bundle):
        return {**super().invent_probe_and_predicate(bundle), "solver_code": self.initial}

    def propose_horizontal_revision(self, bundle):
        self.requests.append(bundle)
        return {"solver_code": self.patch} if self.patch else {}

    def assert_one_public_revision(self):
        bundle, = self.requests
        assert bundle["failed_code"] == self.initial
        assert bundle["observations"] == NEGATIVE
        assert bundle["available_capabilities"] == ("public",)
        return bundle


@pytest.mark.parametrize("patch", [HEDGE, None], ids=["repair", "exhausted"])
@pytest.mark.parametrize("failure", ['raise ValueError("active only")', "return []"])
def test_active_only_candidate_falls_through_once_before_commit(failure, patch):
    code = HEDGE.replace("    import math", f'    if probe_results.get("bridge_consistent") is False:\n'
                                         f'        {failure}\n    import math')
    proposer = Repair(code, patch)
    arena = AuditedArena(HyperProtoArena.build_standard_stream(104))
    engine = RHT2DEngine(arena, "full_no_diag", proposer)
    source = engine.run_episode("ep_00")
    assert source["passed"]
    first, *later = [engine.run_episode(eid) for eid in ("ep_09", "ep_10", "ep_11")]
    proposer.assert_one_public_revision()
    assert first["calls"] == ["propose_horizontal_revision"]
    trial = receipts(first, "solve")[0]
    assert trial["code_digest"] == canonical_sha256(code) and not trial["passed"]
    assert trial["error_kind"] == ("schema_error" if failure == "return []" else "execution_error")
    assert engine.graph.nodes[source["solver_id"]].status == EvidenceStatus.SUPPORTED_IN_SCOPE
    arena.assert_sealed(first, 0.09)
    for row in later:
        arena.assert_sealed(row, 0.0)
        assert row["llm_calls"] == 0
        assert all(r["code_digest"] != trial["code_digest"] for r in receipts(row, "solve"))
    if patch:
        assert engine._fallbacks[BUS].claim.artifact_code == patch
        assert all(row["utility"] == 2 and row["solver_id"] == first["solver_id"] for row in [first, *later])
        assert len(receipts(first, "production")) == 1
    else:
        recovery, = engine._passive_recoveries.values()
        assert recovery.repair_attempts == 1
        assert all(row["abstained"] and not receipts(row, "production") for row in [first, *later])
        assert list(arena.committed) == ["ep_00"]


def conflict_stream(*, shifted_from=10):
    """The public scores are 3, 2, 2. The second pair acquires a hidden lock."""
    worlds = HyperProtoArena.build_standard_stream(104).stream_summary(include_audit=True).audit_metadata
    tasks = [HyperTask(str(i), frozenset(edge), 2)
             for i, edge in enumerate(["ab"] * 3 + ["cd"] * 2 + ["ef"] * 2)]
    for i in range(9, 12):
        eid = f"ep_{i:02d}"
        locks = [frozenset("ab")] + ([frozenset("cd")] if i >= shifted_from else [])
        worlds[eid] = HyperEpisodeSpec(eid, i, BUS[0], tuple("abcdef"), 2, 10.0, tasks, locks, BUS[1])
    return AuditedArena(HyperProtoArena(worlds.values()))


REPLACEMENT = 'def solve(public, features, probes): return public["available_actions"][-2:]'


@pytest.mark.parametrize("mode", RHT)
def test_stale_passive_counterexample_only_revokes_local_claim(mode):
    arena = conflict_stream()
    proposer = Repair(HEDGE, REPLACEMENT)
    engine = RHT2DEngine(arena, mode, proposer)
    source = engine.run_episode("ep_00")
    active = engine.graph.nodes[source["solver_id"]]
    first = engine.run_episode("ep_09")
    arena.assert_sealed(first, 0.09)
    stale = engine._fallbacks[BUS]
    assert first["utility"] == 2 and first["llm_calls"] == 0 and stale is not active
    assert stale.claim.artifact_digest == active.claim.artifact_digest
    bridge_key, = engine._bridge_failures
    bridge, canary, _ = engine._bridge_failures[bridge_key]
    assert bridge_key[:2] == BUS and len(bridge_key) == 4
    assert canary.receipt_id == receipts(first, "canary")[0]["receipt_id"]
    failed = engine.run_episode("ep_10")
    arena.assert_sealed(failed, 0.0)
    assert failed["utility"] == 0 and failed["solver_id"] == stale.node_id
    assert not failed["decision_loss"]["unresolved"] and not failed["decision_loss"]["bridge_verified"]
    assert BUS not in engine._fallbacks and stale.status == EvidenceStatus.SUSPENDED
    key, = engine._passive_failures
    assert len(key) == 5 and key[:2] == (stale.claim.artifact_digest, receipts(failed, "predicate")[0]["code_digest"])
    failed_law, production, _ = engine._passive_failures[key]
    assert failed_law is stale and production.receipt_id == receipts(failed, "production")[0]["receipt_id"]
    records = {c["witness"]["receipt_id"]: c for c in failed["counterexamples"]}
    assert records[canary.receipt_id]["conflict_assumptions"] == [bridge.node_id]
    assert records[production.receipt_id]["conflict_assumptions"] == [stale.node_id]
    assert records[canary.receipt_id]["witness"]["negative_bridge_key"] == bridge_key
    assert records[production.receipt_id]["witness"]["passive_failure_key"] == key
    assert len(failed["diagnoses"]) >= 2 and not failed["withdrawals"]
    recovery, = engine._passive_recoveries.values()
    assert recovery.active_digest is None and stale.claim.artifact_digest in recovery.failed_digests
    recovered = engine.run_episode("ep_11")
    arena.assert_sealed(recovered, 0.0)
    summary = proposer.assert_one_public_revision()["counterexample_summary"]
    assert summary["failed_actions"] == failed["actions"] and summary["utility"] == 0
    assert recovered["utility"] == 2 and engine._fallbacks[BUS].claim.artifact_code == REPLACEMENT
    assert engine._bridge_failures[bridge_key][1] == canary and key in engine._passive_failures
    assert all(r["code_digest"] != stale.claim.artifact_digest for r in receipts(recovered, "solve"))
    assert active.status == EvidenceStatus.SUPPORTED_IN_SCOPE and not active.scoped_failures
    returned = engine.run_episode("ep_12")
    assert returned["optimal"] and returned["solver_id"] == active.node_id


@pytest.mark.parametrize("revision", [None, HEDGE], ids=["no-patch", "same-failed-digest"])
def test_stale_production_failure_cannot_repeat_via_revision(revision):
    arena = conflict_stream(shifted_from=9)
    proposer = Repair(HEDGE, revision)
    engine = RHT2DEngine(arena, "full_no_diag", proposer)
    assert engine.run_episode("ep_00")["passed"]
    failed, *later = [engine.run_episode(eid) for eid in ("ep_09", "ep_10", "ep_11")]
    assert failed["utility"] == 0 and receipts(failed, "production")
    proposer.assert_one_public_revision()
    for row in later:
        arena.assert_sealed(row, 0.0)
        assert row["abstained"] and not receipts(row, "production")
    assert later[-1]["llm_calls"] == 0
    assert len(engine._passive_failures) == len(engine._bridge_failures) == 1


def test_delayed_passive_support_cannot_close_original_bridge_ticket():
    arena = conflict_stream(shifted_from=9)
    engine = RHT2DEngine(arena, "full", Repair(HEDGE, REPLACEMENT))
    prior, failed, later = [engine.run_episode(eid) for eid in ("ep_00", "ep_09", "ep_10")]
    assert failed["utility"] == 0 and later["utility"] == 2
    assert not failed["withdrawals"] and engine._fallbacks[BUS].node_id == later["solver_id"]
    canary, = receipts(failed, "canary")
    forged = WithdrawalReceipt(
        "delayed", canary["subject_id"], receipts(prior, "bridge_check")[0]["receipt_id"],
        receipts(prior, "production")[0]["receipt_id"], canary["receipt_id"],
        receipts(later, "production")[0]["receipt_id"], withdrawal_kind="bridge_isolation",
    )
    assert not engine.graph.proof.verify_withdrawal(forged)
    for data in later["withdrawals"]:
        ticket = WithdrawalReceipt(**data)
        assert ticket.rho_new != forged.rho_new and engine.graph.proof.verify_withdrawal(ticket)


def test_recovered_solver_gets_its_own_repair_if_it_later_crashes():
    arena = conflict_stream(shifted_from=9)
    fragile = """def solve(public, features, probes):
    if public["step_index"] > 10:
        raise ValueError("no longer executable")
    return public["available_actions"][-2:]"""
    proposer = Repair(HEDGE, fragile)
    engine = RHT2DEngine(arena, "full_no_diag", proposer)
    engine.run_episode("ep_00")
    assert engine.run_episode("ep_09")["utility"] == 0
    assert engine.run_episode("ep_10")["utility"] == 2
    proposer.patch = REPLACEMENT
    recovered = engine.run_episode("ep_11")
    arena.assert_sealed(recovered, 0.0)
    assert recovered["utility"] == 2 and recovered["llm_calls"] == 1
    assert [request["failed_code"] for request in proposer.requests] == [HEDGE, fragile]
    assert len(engine._passive_failures) == 1  # A crash is not a new production mismatch.


def test_stale_failure_is_budget_local_while_the_negative_bridge_is_shared():
    worlds = conflict_stream(shifted_from=9).arena.stream_summary(include_audit=True).audit_metadata
    worlds["ep_10"] = replace(worlds["ep_10"], probe_budget=5.0, conflict_locks=[frozenset("ab")])
    arena = AuditedArena(HyperProtoArena(worlds.values()))
    proposer = Repair(HEDGE, REPLACEMENT)
    engine = RHT2DEngine(arena, "full_no_diag", proposer)
    engine.run_episode("ep_00")
    failed, other, recovered = [engine.run_episode(eid) for eid in ("ep_09", "ep_10", "ep_11")]
    assert [r["utility"] for r in (failed, other, recovered)] == [0, 2, 2]
    assert other["llm_calls"] == 0 and other["actions"] == failed["actions"]
    assert recovered["llm_calls"] == 1 and recovered["actions"] != failed["actions"]
    assert len(engine._passive_recoveries) == 2 and len(engine._bridge_failures) == 1
    for row in (other, recovered):
        arena.assert_sealed(row, 0.0)


def test_single_commit_stops_at_first_legal_candidate_even_when_it_loses():
    arena = conflict_stream(shifted_from=9)
    engine = RHT2DEngine(arena, "full_no_diag", StableSchema())
    # The lift produces two healthy programs. Both match the current public schema.
    prime, lift, latest = [engine.run_episode(eid) for eid in ("ep_00", "ep_05", "ep_08")]
    assert lift["revision"]["kind"] == "conservative_lift"
    row = engine.run_episode("ep_09")
    recovery, = engine._passive_recoveries.values()
    ranked = [candidate.code_digest for candidate in recovery.candidates]
    assert ranked[:2] == [latest["decision_evidence"]["solver_digest"], prime["decision_evidence"]["solver_digest"]]
    solve, = receipts(row, "solve")
    production, = receipts(row, "production")
    assert solve["code_digest"] == production["code_digest"] == ranked[0]
    assert row["utility"] == 0 and arena.committed["ep_09"] == ["c", "d"]
