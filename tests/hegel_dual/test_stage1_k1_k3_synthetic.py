"""Option 3B qualification on invented records and station graphs only."""

from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
from hashlib import sha256
from itertools import combinations

import pytest

from hegel_dual.adapters import PairedExecution
from hegel_dual.core.schema import ActionTuple, CoreState, canonical_json
from hegel_dual.stage0 import CostPlan
from hegel_dual.stage1 import k1_synthetic as k1, k2_synthetic as k2, k3_synthetic as k3
from hegel_dual.stage1.accounting import (
    COST_CATEGORIES, ArchiveAccessViolationError, ArchiveSealedView, BudgetExceededError,
    DeployableDescendantPolicy, PartitionGuard, PartitionViolationError, WorkLedger,
)


def _partition():
    return PartitionGuard({"w"}, {"c"}, {"d"}, {"u"})


@pytest.mark.parametrize("left,right", combinations(("witness", "confirmation", "adaptive", "unseen"), 2))
def test_every_pair_of_views_is_disjoint(left, right):
    guard = _partition()
    with pytest.raises(PartitionViolationError, match="HOLD") as error:
        replace(guard, **{left: getattr(guard, left) | getattr(guard, right)})
    assert error.value.verdict == "HOLD"


@pytest.mark.parametrize("change", [
    dict(plan=CostPlan(52, 1, 2)), dict(plan=CostPlan(51, 26, 1)), dict(blocks=24),
    dict(borrowed=1), dict(borrowed=False), dict(adaptive=set()), dict(unseen=["a", "a"]),
])
def test_confirmation_freeze_or_hold(change):
    guard = _partition()
    assert guard.plan == CostPlan(51, 1, 2) and guard.blocks == 25
    assert guard.plan.fixed_cost + guard.blocks * guard.plan.probe_cost == 51
    with pytest.raises(PartitionViolationError, match="HOLD"):
        replace(guard, **change)


def test_only_declared_adaptive_ids_can_train():
    original = {"d"}
    guard = replace(_partition(), adaptive=original)
    original.add("w")
    guard.require_adaptive("d")
    guard.require_unseen("u")
    for key in ("w", "c", "u", "outside"):
        with pytest.raises(PartitionViolationError):
            guard.require_adaptive(key)
    for key in ("w", "c", "d", "outside"):
        with pytest.raises(PartitionViolationError):
            guard.require_unseen(key)


def test_exact_prepaid_receipts_and_no_partial_charges():
    assert COST_CATEGORIES == ("discovery", "minimization", "compilation", "verification",
                               "indexing", "invalidation", "probe", "policy_update")
    ledger = WorkLedger(36)
    for cost, category in enumerate(COST_CATEGORIES, 1):
        ledger.charge(category, cost, detail="synthetic action")
    snapshot = ledger.receipts
    assert tuple(ledger.breakdown.values()) == tuple(range(1, 9))
    assert ledger.spent == 36 and ledger.remaining == 0
    with pytest.raises(FrozenInstanceError):
        snapshot[0].units = 2
    with pytest.raises(AttributeError):
        ledger.budget = 40
    with pytest.raises(BudgetExceededError):
        ledger.charge("verification")
    assert ledger.receipts == snapshot


@pytest.mark.parametrize("category,units", [
    ("free", 1), ("probe", 0), ("probe", -1), ("probe", True),
    ("probe", 1.0), ("probe", Fraction(1)), ("probe", 11),
])
def test_invalid_or_over_budget_actions_never_run(category, units):
    ledger = WorkLedger(10)
    with pytest.raises(BudgetExceededError):
        ledger.charge(category, units)
    assert not ledger.receipts and ledger.spent == 0


def test_deployment_has_no_loader_or_training_records():
    policy = DeployableDescendantPolicy("A", tuple(map(Fraction, (0, 1, 1))))
    assert policy.predict(Fraction(2)) == 3
    assert type(policy.archive) is ArchiveSealedView and ArchiveSealedView.__slots__ == ()
    for attempt in (lambda: policy.archive["row"], lambda: policy.archive.read("row"),
                    lambda: policy.archive.records, lambda: iter(policy.archive),
                    lambda: policy.archive.get("row")):
        with pytest.raises(ArchiveAccessViolationError):
            attempt()
    with pytest.raises(ArchiveAccessViolationError):
        DeployableDescendantPolicy("A", (Fraction(0), Fraction(1), {"row": 3}))
    with pytest.raises(ArchiveAccessViolationError):
        DeployableDescendantPolicy("B", preferred_channel=lambda: 1)
    with pytest.raises(FrozenInstanceError):
        policy.archive = {"row": 3}


@pytest.mark.parametrize("arena", ["A", "B"])
def test_k1_twin_visibility_transport_and_costs(arena):
    report = k1.run_k1_synthetic(arena)
    assert report.passed and report.transport_verified
    assert report.impossible_unknown == report.resolvable_separated == 10
    assert len({t.name for t in report.twins}) == 20
    for twin in report.twins:
        assert twin.preprobe_digests[0] == twin.preprobe_digests[1]
        assert set(twin.truth) == {True, False}
        assert twin.answers == (twin.truth if twin.resolvable else ("UNKNOWN", "UNKNOWN"))
    assert report.false_hard_exclusions == report.stale_authorizations == 0
    assert report.unauthorized_reads == report.unsupported_replay_values == report.parity_mismatches == 0
    assert report.spent == report.receipts[-1].cumulative <= report.budget
    assert set(COST_CATEGORIES[:6]) <= {r.category for r in report.receipts}
    assert sum(r.units for r in report.receipts if r.category == "probe") == 2 * 2 * 10
    assert {r.detail for r in report.receipts} >= {
        "live/REUSE_WITNESS", "wrong/REUSE_WITNESS", "stale/REUSE_WITNESS"}
    if arena == "A":
        assert [p.tier for p in report.predictions] == ["hinge", "affine", "median"]
        assert report.scaled_loss == Fraction(13, 27)
        assert report.predictions[-1].scaled_loss == Fraction(4, 3)
        assert all(p.shadow_loss == 0 for p in report.predictions)


def test_k1_denies_unfunded_observation_before_reveal():
    pair = PairedExecution(CoreState())
    action = ActionTuple("REQUEST_PROBE", "claim", probe_slot="third")
    with pytest.raises(BudgetExceededError):
        k1.paid_commit(pair, WorkLedger(1), action, lambda: pytest.fail("unpaid read"), "probe")
    assert not pair.state.audit


def test_k1_one_false_exclusion_fails_even_at_nine_of_ten(monkeypatch):
    diagnose = k1._diagnose

    def faulty(arena, name, prefix, response):
        if name == "synthetic-A-0-probe":
            return False
        return diagnose(arena, name, prefix, response)

    monkeypatch.setattr(k1, "_diagnose", faulty)
    report = k1.run_k1_synthetic("A")
    assert report.resolvable_separated == 9
    assert report.false_hard_exclusions == 1 and not report.passed


@pytest.mark.parametrize("arena", ["A", "B"])
def test_k2_transition_utility_and_full_denominator(arena):
    report = k2.run_k2_synthetic(arena)
    assert report.passed and tuple(report.arms) == k2.K2_ARMS
    full, fixed, sham, enlarged = report.arms.values()
    assert full.verified_transition and all(full.obligations.values())
    assert not any(v.verified_transition for v in (fixed, sham, enlarged))
    assert not all(sham.obligations.values())
    assert len(set(full.downstream_uses)) == 2
    assert full.downstream_uses == enlarged.downstream_uses
    assert not fixed.downstream_uses and not sham.downstream_uses
    assert full.utility == enlarged.utility > fixed.utility == sham.utility
    assert report.net_deltas[k2.ENLARGED] < 0  # Initial enlargement saves a compilation.
    for name, arm in report.arms.items():
        assert arm.budget == full.budget
        assert arm.spent == sum(r.units for r in arm.receipts) == sum(arm.breakdown.values())
        assert arm.spent <= arm.budget
        assert all(arm.breakdown[c] for c in
                   ("discovery", "minimization", "compilation", "verification", "indexing"))
        assert tuple(c.client_id for c in arm.clients) == tuple(c.client_id for c in full.clients)
        assert arm.utility == sum(c.utility for c in arm.clients) / len(arm.clients)
        assert report.utility_deltas[name] == full.utility - arm.utility
        assert report.net_deltas[name] == full.net_utility - arm.net_utility
        if name in (k2.FIXED, k2.SHAM):
            assert report.net_deltas[name] > 0
    if arena == "A":
        assert [c.utility for c in fixed.clients] == [Fraction(-1, 6), Fraction(-1, 12)]
        assert full.utility == 0 and len(full.clients) == 2
    else:
        assert all(arm.proof_aid_count == 3 for arm in report.arms.values())
        assert [c.client_id for c in full.clients] == ["east", "west", "north"]
        assert [c.method for c in full.clients] == ["assignment", "projection", "projection"]
        assert [c.method for c in fixed.clients] == ["assignment", "timeout", "timeout"]
        assert full.utility == 1 and fixed.utility == Fraction(1, 3)


def test_k2_rank_and_prepaid_obstruction_guards():
    assert k2.verify_hinge_transition((0, 1, 2), 1)["verified"]
    for xs, knot in (((0, 1, 1), 1), ((0, 1, 2), 0), ((0, 1, 2), 3)):
        assert not k2.verify_hinge_transition(xs, knot)["verified"]
    request, env = k2.repacking_fixture("unfunded", dict.fromkeys((1, 2, 3), (1, 2)))
    ledger = WorkLedger(1)
    with pytest.raises(BudgetExceededError):
        k2.verify_conflict_transition(request, env, ledger)
    assert ledger.spent == ledger.breakdown["discovery"] == 1


@pytest.fixture(scope="module")
def experiment():
    return k3.run_k3_synthetic()


def test_all_eleven_arms_have_matched_work_and_unseen_denominators(experiment):
    assert k3.K3_ARMS == (
        "hegel_dual_full", "exact_solver_containment_cache", "local_only",
        "flat_exact", "flat_strong", "open_loop", "replay_only_dream_rsi",
        "capability_routing_trinity", "one_shot_refit_same_pool",
        "masked_recursion", "value_withheld_probes",
    )
    seen = set()
    for group in experiment.groups:
        guard = group.partitions
        ids = guard.adaptive | guard.unseen | guard.confirmation | guard.witness
        assert seen.isdisjoint(ids)
        seen.update(ids)
        assert guard.plan == CostPlan(51, 1, 2) and guard.borrowed == 0
        assert tuple(group.arms) == k3.K3_ARMS
        for arm in group.arms.values():
            assert arm.budget == k3.K3_BUDGET >= arm.spent
            assert arm.spent == sum(arm.breakdown.values())
            paid = 0
            for item in arm.receipts:
                assert item.units > 0 and item.detail
                paid += item.units
                assert paid == item.cumulative
            assert set(arm.breakdown) == set(COST_CATEGORIES) and all(arm.breakdown.values())
            assert arm.breakdown["probe"] == 4
            assert len(arm.client_utilities) == len(guard.unseen) == 3
            assert len(arm.queries) == 2 and all(q.query_id in guard.adaptive for q in arm.queries)
            assert all(arm.transition) and len(arm.transition) == 5
            assert type(arm.policy.archive) is ArchiveSealedView
            with pytest.raises(ArchiveAccessViolationError):
                arm.policy.archive.read(arm.queries[0].query_id)
            if group.arena == "B":
                assert set(arm.client_utilities) <= {0, 1}
                assert arm.utility == arm.accuracy
            else:
                assert all(x <= 0 for x in arm.client_utilities)
        full, flat, batch = (group.arms[k] for k in
                             ("hegel_dual_full", "flat_exact", "one_shot_refit_same_pool"))
        assert full.engine_trace_sha256 == flat.engine_trace_sha256 == batch.engine_trace_sha256
        assert full.queries == flat.queries == batch.queries
        assert len(batch.decisions) == 1 and batch.decisions[0].reads == (0, 2)
        assert batch.spent == full.spent and batch.breakdown == full.breakdown
        assert batch.policy == full.policy == flat.policy
        # No synthetic frontier victory. The independently funded solver ties here.
        solver = group.arms["exact_solver_containment_cache"]
        assert solver.utility == full.utility and not solver.link_id
        assert any("cache" in r.detail or "containment" in r.detail for r in solver.receipts)
        for arm in ("local_only", "replay_only_dream_rsi", "capability_routing_trinity"):
            assert not group.arms[arm].link_id


def test_causal_counterfactuals_and_first_reader(experiment):
    for arena in ("A", "B"):
        groups = [g for g in experiment.groups if g.arena == arena]
        assert len({g.group_id for g in groups}) >= 2
        for group in groups:
            full, masked, withheld, fixed = (group.arms[k] for k in (
                "hegel_dual_full", "masked_recursion", "value_withheld_probes", "open_loop"))
            assert full.queries[0] == masked.queries[0]
            assert full.link_id == masked.link_id and full.link_id
            assert full.queries[1].query_id != masked.queries[1].query_id
            assert masked.queries[1].query_id == withheld.queries[1].query_id == fixed.queries[1].query_id
            assert all(q.value is None for q in withheld.queries)
            assert not any(d.reads for d in withheld.decisions)
            assert [r.cumulative for r in full.receipts if r.category == "probe"] == [
                r.cumulative for r in withheld.receipts if r.category == "probe"]
            trace = group.trace
            assert trace.causal_chain_verified and k3.verify_causal_trace(group)
            assert trace.first_differing_query_idx == full.queries[1].idx
            assert trace.query_id == full.queries[1].query_id
            assert trace.observed_value == full.queries[1].value
            reader = next(d for d in full.decisions if trace.first_differing_query_idx in d.reads)
            assert reader.idx == trace.first_decision_reading_idx > trace.first_differing_query_idx
            assert trace.decision_summary == reader.summary and full.policy != masked.policy
            assert trace.unseen_client_outcome_delta == full.utility - masked.utility > 0
            assert not k3.verify_causal_trace(replace(group, trace=replace(trace, observed_value=())))
            fabricated = replace(full, client_utilities=(Fraction(-1),) * 3)
            assert not k3.verify_causal_trace(replace(group, arms=group.arms | {"hegel_dual_full": fabricated}))


def test_independent_responders_and_failed_chain(experiment):
    assert not k3._needs_extension("A", (0, 1, 2))
    assert not k3._needs_extension("B", (1, 2))
    assert k3._needs_extension("A", (0, 1, 3))
    assert k3._needs_extension("B", (1, 2, 3))
    group = experiment.groups[0]
    arms = group.arms | {"masked_recursion": group.arms["hegel_dual_full"]}
    assert not k3._attribution(arms).causal_chain_verified
    bridge = k3._cycle_bridge(k3._Trial("B", 0))
    src, env = bridge.source, bridge.env_source
    assert k3._containment(src, env, src, env)
    assert not k3._containment(src, env, bridge.target, bridge.env_target)
    with pytest.raises(BudgetExceededError):
        k3.run_k3_synthetic(budget=1)


def test_offline_auditors_never_change_the_sealed_online_bytes(experiment):
    assert all(experiment.offline_credits)
    wire = canonical_json(tuple((g.group_id, g.arms, g.trace) for g in experiment.groups)).encode()
    assert experiment.online_bytes == wire
    assert experiment.phase2_trace_sealed == sha256(wire).hexdigest()
    for mode in ("all-reject", "mixed"):
        other = k3.run_k3_synthetic(offline_auditor=mode)
        assert other.phase2_trace_sealed == experiment.phase2_trace_sealed
        assert other.online_bytes == wire
        assert sum(other.offline_credits) == (0 if mode == "all-reject" else 2)
