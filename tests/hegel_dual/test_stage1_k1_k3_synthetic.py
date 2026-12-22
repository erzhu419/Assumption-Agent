"""Option 3B qualification on invented records and station graphs only."""

from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
from unittest.mock import patch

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


@pytest.mark.parametrize("left,right", tuple(combinations(("witness", "confirmation", "adaptive", "unseen"), 2)))
def test_every_pair_of_views_is_disjoint(left, right):
    guard = _partition()
    with pytest.raises(PartitionViolationError, match="HOLD") as error:
        replace(guard, **{left: getattr(guard, left) | getattr(guard, right)})
    assert error.value.verdict == "HOLD"


@pytest.mark.parametrize("left,right", tuple(combinations(("witness", "confirmation", "adaptive", "unseen"), 2)))
def test_every_pair_of_views_rejects_shared_lineage_despite_disjoint_rows(left, right):
    groups = {key: {f"profile/{key}"} for key in ("witness", "confirmation", "adaptive", "unseen")}
    guard = replace(_partition(), lineage_groups=groups)
    for kind in ("profile", "trajectory", "window", "duplicate"):
        shared = {f"{kind}/shared"}
        with pytest.raises(PartitionViolationError, match="^HOLD$"):
            replace(guard, lineage_groups={**groups, left: groups[left] | shared, right: groups[right] | shared})
    groups[left].clear()
    assert guard.lineage_groups[left] == frozenset({f"profile/{left}"})
    with pytest.raises(TypeError):
        guard.lineage_groups[left] = frozenset()


@pytest.mark.parametrize("change", [
    dict(plan=CostPlan(52, 1, 2)), dict(plan=CostPlan(51, 26, 1)), dict(blocks=24),
    dict(borrowed=1), dict(borrowed=False), dict(adaptive=set()), dict(unseen=["a", "a"]),
    dict(confirmation_schedule_count=19), dict(confirmation_schedule_count=21),
    dict(confirmation_schedule_count=20.0), dict(statistical_ledger_count=True),
    dict(statistical_ledger_count=0), dict(statistical_ledger_count=2),
    dict(lineage_groups={"witness": {"profile"}}),
    dict(lineage_groups=dict.fromkeys(("witness", "confirmation", "adaptive", "unseen"), frozenset())),
])
def test_confirmation_freeze_or_hold(change):
    guard = _partition()
    assert guard.confirmation_schedule_count == 20 and guard.statistical_ledger_count == 1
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
    assert report.blinded_policy_verified and report.blinded_policy == k1.run_k1_blinded_policy_check(arena)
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


@pytest.mark.parametrize("arena", ["A", "B"])
def test_k1_blinded_controller_sees_only_the_authorized_menu_and_public_state(arena, monkeypatch):
    seen = []
    select = k1.select_action

    def observe(policy, features):
        assert policy == "P000"
        assert features.unprobed_slot in (None, "third")
        assert features == k1.VisibleFeatures(budget=15, prior_offered=True, untried=False,
                                              unprobed_slot=features.unprobed_slot)
        seen.append(features)
        return select(policy, features)

    monkeypatch.setattr(k1, "select_action", observe)
    report = k1.run_k1_blinded_policy_check(arena)
    assert len(seen) == 40 and seen[::2] == seen[1::2]
    assert report.passed and report.impossible_unknown == report.resolvable_separated == 10
    assert {t.name for t in report.twins} == {f"opaque-{i:03d}" for i in range(20)}
    assert report.spent == report.receipts[-1].cumulative <= report.budget
    assert sum(r.units for r in report.receipts if r.category == "probe") == 40
    assert report.false_hard_exclusions == report.unauthorized_reads == 0
    assert report.unsupported_replay_values == report.parity_mismatches == 0
    for twin in report.twins:
        assert twin.preprobe_digests[0] == twin.preprobe_digests[1]
        assert twin.preprobe_actions[0] == twin.preprobe_actions[1]
        assert twin.preprobe_actions[0].op == ("REQUEST_PROBE" if twin.resolvable else "ABSTAIN_OR_STOP")
        assert twin.answers == (twin.truth if twin.resolvable else ("UNKNOWN", "UNKNOWN"))


def test_k1_scripted_success_cannot_rescue_a_controller_requesting_forbidden_reads(monkeypatch):
    monkeypatch.setattr(k1, "select_action", lambda *_: ActionTuple("REQUEST_PROBE", probe_slot="third"))
    report = k1.run_k1_synthetic("A")
    assert report.impossible_unknown == report.resolvable_separated == 10
    blinded = report.blinded_policy
    assert blinded.impossible_unknown == blinded.resolvable_separated == 10
    assert blinded.unauthorized_reads == blinded.parity_mismatches == 20
    assert not report.blinded_policy_verified and not report.passed


def test_k1_blinded_controller_must_acquire_the_observation(monkeypatch):
    monkeypatch.setattr(k1, "select_action", lambda *_: ActionTuple("ABSTAIN_OR_STOP", "NO_LEGAL_ACTION"))
    report = k1.run_k1_blinded_policy_check("B")
    assert report.impossible_unknown == 10 and report.resolvable_separated == 0
    assert not report.passed and all(item.category != "probe" for item in report.receipts)


def test_k1_blinded_rejects_one_unsupported_value_even_at_nine_of_ten(monkeypatch):
    commit = k1.paid_commit
    changed = False

    def corrupt(pair, ledger, action, obs, token):
        nonlocal changed
        event = commit(pair, ledger, action, obs, token)
        if action.op == "REQUEST_PROBE" and not changed:
            changed = True
            return replace(event, observation=replace(event.observation, payload="[]"))
        return event

    monkeypatch.setattr(k1, "paid_commit", corrupt)
    report = k1.run_k1_blinded_policy_check("A")
    assert report.resolvable_separated == 9 and report.unsupported_replay_values == 1
    assert not report.passed


def test_k1_denies_unfunded_observation_before_reveal():
    pair = PairedExecution(CoreState())
    action = ActionTuple("REQUEST_PROBE", "claim", probe_slot="third")
    with pytest.raises(BudgetExceededError):
        k1.paid_commit(pair, WorkLedger(1), action, lambda: pytest.fail("unpaid read"), "probe")
    assert not pair.state.audit


def test_k1_one_false_exclusion_fails_even_at_nine_of_ten(monkeypatch):
    diagnose = k1._diagnose

    def faulty(ledger, arena, name, prefix, response):
        if name == "synthetic-A-0-probe":
            return False
        return diagnose(ledger, arena, name, prefix, response)

    monkeypatch.setattr(k1, "_diagnose", faulty)
    report = k1.run_k1_synthetic("A")
    assert report.resolvable_separated == 9
    assert report.false_hard_exclusions == 1 and not report.passed


@pytest.mark.parametrize("stage", ("K1", "K3"))
@pytest.mark.parametrize("endpoint", (0, 1), ids=("source", "target"))
def test_affine_discovery_versions_expire_in_both_engines(stage, endpoint):
    if stage == "K1":
        initial, receipt, transport, _ = k1._physical_case(WorkLedger(64))
    else:
        trial = k3._Trial("A", 0)
        discovery = k3._discover(trial, trial.partition(), k3.K3_BUDGET)
        initial, receipt, transport = discovery.initial, discovery.source, discovery.transport
    expected = tuple(("claim:" + c.claim_id, c.claim_version) for c in initial.claims)
    assert receipt.dependencies == expected
    pair = PairedExecution(initial)
    attempt = ActionTuple("ATTEMPT_CANDIDATE", receipt.claim_id)
    obs = k1.ObservationRecord(receipt=receipt)
    source = pair.commit(attempt, obs, "source")
    assert source.verdict == "T_MINUS_C0"
    live = transport(pair.state, source.evidence_id)
    assert live.dependencies == ((source.evidence_id, pair.state.evidence[-1].version), *expected)
    changed = replace(initial.claims[endpoint], claim_version="changed")
    claims = tuple(changed if i == endpoint else c for i, c in enumerate(initial.claims))
    pair.state = replace(pair.state, claims=claims)
    pair.flat.claims_tbl[changed.claim_id] = changed
    pair.compare()
    assert transport(pair.state, source.evidence_id) is None
    reuse = ActionTuple("REUSE_WITNESS", live.claim_id, source.evidence_id, live.receipt_id)
    assert pair.commit(reuse, k1.ObservationRecord(receipt=live), "stale").verdict == "TRANSPORT_REFUSED"
    assert not pair.state.certified_maps and not pair.flat.maps_tbl
    before = PairedExecution(replace(initial, claims=claims))
    assert before.commit(attempt, obs, "stale source").verdict == "PROMOTION_DENIED"


def test_k1_large_twin_prepays_each_candidate_and_never_denies_by_exhaustion(monkeypatch):
    verify = k1.b.verify_repacking_assignment
    checks = []

    def observe(*args):
        checks.append(ledger.receipts[-1])
        return verify(*args)

    monkeypatch.setattr(k1.b, "verify_repacking_assignment", observe)
    ledger = WorkLedger(13)
    with pytest.raises(BudgetExceededError):
        k1._twin(ledger, "B", 9, True)
    assert not checks
    assert any("diagnostic pigeonhole bound" in item.detail for item in ledger.receipts)
    ledger = WorkLedger(128)
    assert k1._twin(ledger, "B", 9, True).answers == (False, True)
    assert len(checks) == len({r.cumulative for r in checks}) > 1
    assert all(r.category == "verification" and r.units == 1 and "assignment" in r.detail
               for r in checks)
    # Stop immediately before the final candidate. No check runs on credit.
    ledger = WorkLedger(checks[-2].cumulative - 1)
    expected = checks[:-2]
    checks.clear()
    with pytest.raises(BudgetExceededError):
        k1._twin(ledger, "B", 9, True)
    assert checks == expected and ledger.remaining == 0
    # Even a malformed solver returning no witness cannot turn SAT into a denial.
    monkeypatch.setattr(k1.b, "solve_synthetic_repacking", lambda *a, **kw: ())
    ledger = WorkLedger(128)
    assert k1._twin(ledger, "B", 9, True).answers == (False, "UNKNOWN")


def test_k1_feasible_control_prepays_nested_assignment_replay(monkeypatch):
    req, env = k1.repacking_fixture("feasible", {1: (1, 2), 2: (1, 2), 3: (1, 2, 3)})
    verify = k1.b.verify_repacking_assignment
    checks = []

    def observe(*args):
        checks.append(ledger.receipts[-1])
        return verify(*args)

    monkeypatch.setattr(k1.b, "verify_repacking_assignment", observe)
    ledger = WorkLedger(10)
    with pytest.raises(BudgetExceededError):
        k1._check_assignment(req, env, ledger)
    assert ledger.remaining == 0 and checks[-1].cumulative == 9
    assert ledger.receipts[-1].detail == "assignment replay through CNF embedding"
    before_nested = checks.copy()
    checks.clear()
    ledger = WorkLedger(12)
    assert k1._check_assignment(req, env, ledger)
    assert checks[:-1] == before_nested and checks[-1].cumulative == 11
    assert checks[-1].detail == "nested direct assignment replay for CNF embedding"
    assert len({r.cumulative for r in checks}) == len(checks)
    assert all(r.category == "verification" and r.units == 1 for r in checks)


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
    assert report.net_deltas[k2.ENLARGED] < 0 and enlarged.setup_spent < full.setup_spent
    assert not any(enlarged.obligations.values())
    assert not enlarged.breakdown["minimization"]
    for name, arm in report.arms.items():
        assert arm.budget == full.budget
        cap = k2.A_CLIENT_CAP if arena == "A" else k2.B_CLIENT_CAP
        assert all(c.spent <= c.work_cap == cap for c in arm.clients)
        assert arm.spent == sum(r.units for r in arm.receipts) == sum(arm.breakdown.values())
        assert arm.spent <= arm.budget
        assert arm.setup_spent == sum(r.units for r in arm.setup_receipts)
        assert all(arm.breakdown[c] for c in ("compilation", "verification", "indexing"))
        if name != k2.ENLARGED:
            assert arm.breakdown["discovery"] and arm.breakdown["minimization"]
        assert tuple(c.client_id for c in arm.clients) == tuple(c.client_id for c in full.clients)
        assert arm.utility == sum(c.utility for c in arm.clients) / len(arm.clients)
        assert report.utility_deltas[name] == full.utility - arm.utility
        assert report.net_deltas[name] == full.net_utility - arm.net_utility
        if name in (k2.FIXED, k2.SHAM):
            assert report.net_deltas[name] > 0
    if arena == "A":
        assert [c.utility for c in fixed.clients] == [Fraction(-1, 6), Fraction(-1, 12)]
        assert full.utility == 0 and len(full.clients) == 2
        assert [k for k, ok in sham.obligations.items() if not ok] == ["O3"]
    else:
        assert all(arm.proof_aid_count == 3 for arm in report.arms.values())
        assert full.budget == 89 and k2.B_CLIENT_CAP == 13
        assert all(arm.evaluator_spent == 30 and arm.setup_spent <= k2.B_SETUP_CAP
                   for arm in report.arms.values())
        assert all(arm.persistent_arity == 3 and arm.indexed_stations == (1, 2, 3)
                   for arm in (full, enlarged))
        assert all(arm.persistent_arity == 2 and not arm.indexed_stations for arm in (fixed, sham))
        assert [c.client_id for c in full.clients] == ["east", "west", "north"]
        assert [c.method for c in full.clients] == ["assignment", "projection", "projection"]
        assert [c.method for c in fixed.clients] == ["assignment", "timeout", "timeout"]
        assert full.utility == 1 and fixed.utility == Fraction(1, 3)


def test_k2_proof_first_sensitivity_uses_one_paid_order_and_native_replay(monkeypatch):
    generate, verify = k2.b.generate_synthetic_lrat_proof, k2.b.verify_cnf_unsat_lean435
    attempts, replays = [], []

    def emit(cnf, *, prepay):
        attempts.append(cnf.request.client_id)
        return generate(cnf, prepay=prepay)

    def replay(cnf, proof):
        replays.append(cnf.request.client_id)
        return verify(cnf, proof)

    monkeypatch.setattr(k2.b, "generate_synthetic_lrat_proof", emit)
    monkeypatch.setattr(k2.b, "verify_cnf_unsat_lean435", replay)
    cases = k2.run_k2_proof_first_sensitivity()
    assert [(c.work_cap, c.dispatch_units, c.spent, c.utility) for c in cases] == [
        (12, 0, 31, 1), (12, 1, 32, Fraction(1, 3)), (13, 1, 34, 1)]
    assert attempts == ["east", "west", "north"] * 3
    assert replays == ["west", "north"] * 2
    for case in cases:
        east, west, north = case.clients
        assert tuple(c.client_id for c in case.clients) == k2.B_CLIENTS
        assert (east.clauses, east.actions, east.propagations, east.native_replay) == (7, 0, 2, None)
        assert (east.method, east.utility, east.spent) == ("assignment", 1, 7 + case.dispatch_units)
        assert east.receipts[-1].detail == "east test assignment (7, 8, 9)"
        for client in case.clients:
            assert not client.fresh and client.work_cap == case.work_cap
            assert [r.cumulative for r in client.receipts] == list(range(1, client.spent + 1))
            prefix = ["discovery", "verification"] + ["discovery"] * case.dispatch_units
            expected = prefix + ["compilation"] * 2 + ["discovery"] * client.propagations
            if client.method != "timeout":
                expected.append("verification")
            assert [r.category for r in client.receipts] == expected
        for client in (west, north):
            assert (client.clauses, client.actions, client.propagations) == (57, 4, 7)
            assert client.spent == case.work_cap
            if case.work_cap == 12 and case.dispatch_units:
                assert (client.method, client.utility, client.native_replay) == ("timeout", 0, None)
                assert client.receipts[-1].detail.startswith("DPLL propagation")
            else:
                assert (client.method, client.utility, client.native_replay) == ("LRAT", 1, "OK")
                assert "verify direct LRAT in Lean" in client.receipts[-1].detail


def test_k2_proof_first_denial_needs_successful_native_verification(monkeypatch):
    monkeypatch.setattr(k2.b, "verify_cnf_unsat_lean435",
                        lambda *_: dict(verified=False, reason="INVALID_CERTIFICATE"))
    for case in k2.run_k2_proof_first_sensitivity():
        assert case.utility == Fraction(1, 3)
        for client in case.clients[1:]:
            assert client.spent == client.work_cap and not client.utility
            if client.method != "timeout":
                assert client.native_replay == "INVALID_CERTIFICATE"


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
        trial = k3._Trial(group.arena, int(group.group_id.split("/")[-1]))
        assert guard == trial.partition()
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
            assert len(arm.queries) == 2 and all(trial.row_id(q.query_id) in guard.adaptive for q in arm.queries)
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
    assert experiment.causal_chain_verified
    assert experiment.interaction_contrast == {"A": Fraction(25, 24), "B": Fraction(1, 3)}
    for arena in ("A", "B"):
        groups = [g for g in experiment.groups if g.arena == arena]
        assert len({g.group_id for g in groups}) == (2 if arena == "A" else 4)
        assert sum(g.trace.unseen_client_outcome_delta > 0 for g in groups) == 2
        assert len({g.arms[k3._FULL].queries[0] for g in groups}) == 1
        assert sum(g.utility_deltas["d1_only_learner"] for g in groups) > 0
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
            assert trace.replay_verified and trace.link_dependence_verified
            assert trace.numeric_response_dependence_verified and trace.downstream_effect_verified
            for flag in ("replay_verified", "link_dependence_verified",
                         "numeric_response_dependence_verified", "downstream_effect_verified"):
                assert not replace(trace, **{flag: False}).causal_chain_verified
            assert trace.causal_chain_verified and k3.verify_causal_trace(group)
            assert trace.first_differing_query_idx == full.queries[1].idx
            assert trace.query_id == full.queries[1].query_id
            assert trace.observed_value == full.queries[1].value
            reader = next(d for d in full.decisions if trace.first_differing_query_idx in d.reads)
            assert reader.idx == trace.first_decision_reading_idx > trace.first_differing_query_idx
            assert trace.decision_summary == reader.summary
            assert (full.policy == masked.policy) == (group.group_id in ("synthetic/B/0", "synthetic/B/3"))
            assert trace.unseen_client_outcome_delta == full.utility - masked.utility
            assert (trace.unseen_client_outcome_delta == 0) == (group.group_id in (
                "synthetic/B/0", "synthetic/B/3"))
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
    assert not k3._attribution(arms, k3._Trial("A", 0), group.open_loop_z0,
                               group.d1_only_learner, group.routine_decoder).causal_chain_verified
    bridge = k3._cycle_bridge(k3._Trial("B", 0))
    src, env = bridge.source, bridge.env_source
    assert k3._containment(src, env, src, env)
    assert not k3._containment(src, env, bridge.target, bridge.env_target)
    with pytest.raises(BudgetExceededError):
        k3.run_k3_synthetic(budget=1)


def test_offline_auditors_never_change_the_sealed_online_bytes(experiment):
    assert all(experiment.offline_credits)
    wire = canonical_json(tuple((g.group_id, g.arms, g.trace, g.open_loop_z0,
                                 g.open_loop_invariance_verified, g.d1_only_learner, g.routine_decoder)
                                for g in experiment.groups)).encode()
    assert experiment.online_bytes == wire
    assert experiment.phase2_trace_sealed == sha256(wire).hexdigest()
    for mode in ("all-reject", "mixed"):
        other = k3.run_k3_synthetic(offline_auditor=mode)
        assert other.phase2_trace_sealed == experiment.phase2_trace_sealed
        assert other.online_bytes == wire
        assert sum(other.offline_credits) == (0 if mode == "all-reject" else 2)


def test_k2_renamed_west_fails_fresh_use_gate_even_with_two_paid_denials(monkeypatch):
    original = k2._requests

    def with_duplicate(source, env):
        east, west, _ = original(source, env)
        renamed = replace(west.target, request_id="north", client_id="north",
                          trajectory_id="north", profile_id="north")
        return east, west, replace(west, target=renamed)

    monkeypatch.setattr(k2, "_requests", with_duplicate)
    report = k2.run_k2_synthetic("B")
    assert not report.passed
    for name, arm in report.arms.items():
        assert [c.work_cap for c in arm.clients] == [k2.B_CLIENT_CAP] * 3
        assert [c.spent for c in arm.clients] == [3, k2.B_CLIENT_CAP, k2.B_CLIENT_CAP]
        if name in (k2.TRANSITION, k2.ENLARGED):
            assert arm.utility == 1
            assert arm.downstream_uses == ("west",)


def _k2_west_variant(west, *, twin=False, strengthened=False, split=False):
    domains = dict(west.target.active_domains)
    bands = dict(west.mapping.channel_maps)
    bans = west.env_target.interference
    if strengthened:
        bans += (((1, 7), (2, 8)),)
    if twin:
        domains[2] = (*domains[2], 11)
        bands[2] = dict(bands[2]) | {11: bands[2][9]}
        bans += tuple(tuple((2, 11) if cell == (2, 9) else cell for cell in edge)
                      for edge in bans if (2, 9) in edge)
        if split:
            bans += (((1, 10), (2, 11)),)
    return replace(west, target=replace(west.target, request_id="north", client_id="north",
                                        trajectory_id="north", profile_id="north", active_domains=domains),
                   env_target=replace(west.env_target, domains=domains, interference=bans),
                   mapping=replace(west.mapping, channel_maps=bands))


def test_k2_many_to_one_controls_survive_renaming_and_all_reductions():
    source, env = k2.repacking_fixture("reserved", dict.fromkeys((1, 2, 3), (1, 2)))
    _, west, north = k2._requests(source, env)
    assert k2._audit_targets((west, north), WorkLedger(20)) == ((True, True), (True, True))
    for left, right in ((west, north), (north, west)):
        assert left.kind == "STRICT_PROJECTION_TRANSPORT" and left.primary_credit
        assert left.witness == ((1, 1), (3, 2))
        assert all(len(c) == 4 and set(c.values()) == {1, 2}
                   for c in left.mapping.channel_maps.values())
        for src, a, z in product(k2.b._endpoint_forms(source, env),
                                 k2.b._endpoint_forms(left.target, left.env_target),
                                 k2.b._endpoint_forms(right.target, right.env_target)):
            assert a.active_domains == left.target.active_domains
            assert not k2.b._isomorphic(src, env, a, left.env_target, containment=True)
            assert not k2.b._isomorphic(a, left.env_target, z, right.env_target, containment=True)


@pytest.mark.parametrize("padded", (False, True))
def test_k2_one_sided_twin_cannot_restore_freshness_after_a_four_channel_exposure(padded):
    ids = (1, 2, 3)
    source, env = k2.repacking_fixture("reserved", dict.fromkeys(ids, (1, 2)))
    east, west, north = k2._requests(source, env)
    domains = dict.fromkeys(ids, (1, 2, 3, 4))
    bans = tuple(((u, x), (v, y)) for u, v in combinations(ids, 2)
                 for x, y in product(domains[u], domains[v]) if x % 2 == y % 2)
    if padded:
        domains[4] = (5,)  # Only the earlier minimal support can explain the new request.
    prior = replace(east, target=replace(east.target, active_stations=tuple(domains), active_domains=domains),
                    env_target=replace(env, stations=tuple(domains), domains=domains, interference=bans))
    for tagged in (west, north):
        clone = _k2_west_variant(tagged, twin=True)
        left = k2.b._endpoint_forms(prior.target, prior.env_target), prior.env_target
        right = k2.b._endpoint_forms(clone.target, clone.env_target), clone.env_target
        assert k2._same_application(left, right) == k2._same_application(right, left) == (not padded)
        # Re-certifying the padded prior's smaller support requires a separate proof.
        ledger = WorkLedger(128 if padded else 20)
        assert k2._audit_targets((prior, clone), ledger) == ((False, False), (True, False))


def test_k2_rejects_equivalent_channels_and_containment_in_either_order():
    source, env = k2.repacking_fixture("reserved", dict.fromkeys((1, 2, 3), (1, 2)))
    _, west, _ = k2._requests(source, env)
    # The first proposal fails. Its client graph remains a prior exposure.
    failed = replace(west, mapping=replace(west.mapping, channel_maps={}))
    renamed = _k2_west_variant(west)
    assert k2._audit_targets((failed, renamed), WorkLedger(20)) == ((False, False), (True, False))
    for other in (
        _k2_west_variant(west, twin=True),
        _k2_west_variant(west, strengthened=True),
        _k2_west_variant(west, twin=True, strengthened=True),
        _k2_west_variant(west, twin=True, split=True),
        west,
    ):
        for pair in ((west, other), (other, west)):
            assert k2._audit_targets(pair, WorkLedger(32)) == ((True, True), (True, False))


def test_k2_direct_containment_blocks_freshness_when_north_splits_twins(monkeypatch):
    original = k2._requests

    def strengthened(source, env):
        east, west, _ = original(source, env)
        twin = _k2_west_variant(west, twin=True)
        first = replace(twin, target=replace(west.target, active_domains=twin.target.active_domains))
        return east, first, _k2_west_variant(west, twin=True, split=True)

    monkeypatch.setattr(k2, "_requests", strengthened)
    report = k2.run_k2_synthetic("B")
    assert not report.passed
    for arm in (k2.TRANSITION, k2.ENLARGED):
        assert report.arms[arm].downstream_uses == ("west",)
        assert report.arms[arm].clients[-1].method == "projection"
        assert not report.arms[arm].clients[-1].fresh


def test_k2_client_deadline_retains_earlier_unused_units():
    for arm in k2.run_k2_synthetic("A").arms.values():
        assert arm.budget == 26
        assert [(c.work_cap, c.spent) for c in arm.clients] == [(7, 7), (7, 7)]
        for client in arm.clients:
            costs = [r for r in arm.receipts if r.detail.startswith(client.client_id + " ")]
            assert [r.category for r in costs] == [
                "probe", "probe", "probe", "indexing", "policy_update", "policy_update", "verification"]
            assert "inference" in costs[-2].detail and "loss" in costs[-1].detail

    source, env = k2.repacking_fixture("reserved", dict.fromkeys((1, 2, 3), (1, 2)))
    ledger = WorkLedger(3 * k2.B_CLIENT_CAP)
    results = []
    for bridge in k2._requests(source, env):
        work = k2._ClientWork(ledger, k2.B_CLIENT_CAP)
        work.charge("indexing")
        results.append(k2._search(bridge.target, bridge.env_target, work))
    assert [c.spent for c in results] == [2, k2.B_CLIENT_CAP, k2.B_CLIENT_CAP]
    assert ledger.remaining == k2.B_CLIENT_CAP - 2 and work.remaining == 0
    with pytest.raises(BudgetExceededError, match="deadline"):
        work.charge("verification")
    assert ledger.remaining == k2.B_CLIENT_CAP - 2


@pytest.mark.parametrize("stage", ("K1", "K2", "K3"))
def test_all_affine_dispatches_have_distinct_debits_and_stop_at_each_cutoff(stage, monkeypatch):
    rank, design = "verify_arena_a_v2_transition", "verify_design_separation"
    find, verify = "find_farkas_certificate", "verify_farkas_certificate"
    build, sign = "reconstruct_linear_system", "source_model_refutation"
    separation = [design, find, verify, build, verify, build]
    denial = [find, verify, build, sign, verify, build]
    trial = k3._Trial("A", 0)
    run, expected = {
        "K1": (k1._physical_case, separation + denial + [build]),
        "K2": (lambda work: k2.verify_hinge_transition((0, 1, 4), 2, work), [rank] + separation),
        "K3": (lambda work: k3._physical_source(trial, trial.partition(), work),
               separation + [rank] + separation + denial + [find] * 3),
    }[stage]
    calls = []

    def spy(name, checker):
        def observe(*args, **kwargs):
            calls.append((name, ledger.receipts[-1]))
            return checker(*args, **kwargs)
        return observe

    for name in (rank, design, find, verify, build, sign):
        monkeypatch.setattr(k2.a, name, spy(name, getattr(k2.a, name)))
    ledger = WorkLedger(64)
    run(ledger)
    assert [name for name, _ in calls] == expected
    assert len({r.cumulative for _, r in calls}) == len(expected)
    for name, r in calls:
        assert r.units == 1
        assert r.category == {find: "minimization", build: "compilation"}.get(name, "verification")
    funded = calls.copy()
    for index, (_, receipt) in enumerate(funded):
        calls.clear()
        ledger = WorkLedger(receipt.cumulative - 1)
        with pytest.raises(BudgetExceededError):
            run(ledger)
        assert calls == funded[:index] and not ledger.remaining


def test_k2_cnf_builds_match_individual_compilation_debits_through_transport(monkeypatch):
    ledger = WorkLedger(89)
    invoices = iter((ledger, WorkLedger(k2.B_AUDIT_CAP)))
    monkeypatch.setattr(k2, "WorkLedger", lambda budget: next(invoices))
    encode = k2.b.encode_repacking_to_cnf
    builds = []

    def observe(*args, **kwargs):
        builds.append(ledger.receipts[-1])
        return encode(*args, **kwargs)

    monkeypatch.setattr(k2.b, "encode_repacking_to_cnf", observe)
    report = k2._repacking(k2.TRANSITION)
    assert report.downstream_uses == ("west", "north")
    prepaid = [r for r in report.receipts if r.category == "compilation"
               and ("CNF" in r.detail or r.detail == "encode reserved obstruction")]
    assert builds == prepaid and len(builds) == 4
    assert all(r.units == 1 and r.cumulative <= k2.B_SETUP_CAP for r in builds)
    assert report.setup_spent == 49 < k2.B_SETUP_CAP == 50


@pytest.mark.parametrize("arm", (k2.TRANSITION, k2.ENLARGED))
def test_k2_each_transport_checks_one_prepaid_projection_within_deadline(arm, monkeypatch):
    client_work = k2._ClientWork
    witness = k2.b.RepackingBridge.witness.fget
    windows, checks = [], []

    def open_window(*args):
        windows.append(client_work(*args))
        return windows[-1]

    def observe(bridge):
        assert windows
        work = windows[-1]
        name = bridge.target.client_id
        checks.append(name)
        debits = [r for r in work.ledger.receipts if r.cumulative > work.start
                  and r.detail == f"{name} Lean projection"]
        assert len(debits) == 1 and debits[0].category == "verification" and debits[0].units == 1
        return witness(bridge)

    with monkeypatch.context() as m:
        m.setattr(k2, "_ClientWork", open_window)
        m.setattr(k2.b.RepackingBridge, "witness", property(observe))
        sealed, bridges = k2._online_repacking(arm)
    report = k2._adjudicate(sealed, bridges)
    assert tuple(checks) == report.downstream_uses == ("west", "north")
    assert all(c.fresh and c.spent == c.work_cap == k2.B_CLIENT_CAP for c in report.clients[1:])


def test_k2_standalone_denial_rejects_invalid_projection_before_lean(monkeypatch):
    source, env = k2.repacking_fixture("reserved", dict.fromkeys((1, 2, 3), (1, 2)))
    east = next(k2._requests(source, env))
    encoded = k2.b.encode_repacking_to_cnf(source, env)
    proof = k2.b.generate_synthetic_lrat_proof(encoded)
    monkeypatch.setattr(k2.b, "_lean_refutation", lambda *_: pytest.fail("generated invalid transport"))
    assert k2.b.verify_cnf_unsat_lean435(encoded, proof, bridge=east)["reason"] == "INVALID_BRIDGE"


def test_round31_support_canonicalization_stops_before_unfunded_work():
    source, env = k2.repacking_fixture("reserved", dict.fromkeys((1, 2, 3), (1, 2)))
    _, west, north = k2._requests(source, env)
    with patch.object(k2.b, "_canonical_graph", wraps=k2.b._canonical_graph) as canonical, \
            patch.object(k2.b, "_collapse_channels", wraps=k2.b._collapse_channels) as collapse:
        with pytest.raises(BudgetExceededError):
            k2._audit_targets((west,), WorkLedger(0))
        canonical.assert_not_called()
        collapse.assert_not_called()

        funded = WorkLedger(10)
        assert k2._audit_targets((west,), funded) == ((True, True),)
        assert [r.detail for r in funded.receipts if r.category == "indexing"] == [
            "reserved canonicalize support", "west canonicalize support",
            "west compare full and minimal supports"]
        assert canonical.call_count and collapse.call_count
        canonical.reset_mock()
        collapse.reset_mock()
        with pytest.raises(BudgetExceededError):
            k2._audit_targets((north,), funded)
        canonical.assert_not_called()
        collapse.assert_not_called()


def test_k2_post_seal_audit_replays_cached_support_on_every_fresh_ledger(monkeypatch):
    source, env = k2.repacking_fixture("reserved", dict.fromkeys((1, 2, 3), (1, 2)))
    bridges = tuple(k2._requests(source, env))
    ledgers = WorkLedger(30), WorkLedger(30)
    for ledger in ledgers:
        assert k2._audit_targets(bridges, ledger) == ((False, False), (True, True), (True, True))
        assert ledger.spent == 30
    assert ledgers[0].receipts == ledgers[1].receipts
    monkeypatch.setattr(k2.b, "_structurally_feasible", lambda *_: pytest.fail("unfunded deletion"))
    with pytest.raises(BudgetExceededError):
        k2._audit_targets(bridges, WorkLedger(0))


def test_k2_setup_cannot_borrow_client_capacity(monkeypatch):
    def overrun(names, setup):
        setup.charge("discovery", k2.B_SETUP_CAP)
        setup.charge("discovery")

    ledger = WorkLedger(89)
    monkeypatch.setattr(k2, "WorkLedger", lambda budget: ledger)
    monkeypatch.setattr(k2, "_target_plan", overrun)
    monkeypatch.setattr(k2, "_ClientWork", lambda *_: pytest.fail("setup overran into clients"))
    with pytest.raises(BudgetExceededError, match="setup deadline"):
        k2._repacking(k2.TRANSITION)
    assert ledger.spent == k2.B_SETUP_CAP and ledger.remaining == 3 * k2.B_CLIENT_CAP


def test_k2_zero_target_probes_in_setup_and_no_evaluator_feedback(monkeypatch):
    online, window = k2._online_repacking, k2._ClientWork
    support, local = k2.b._station_support, k2.b._local_projection
    classify = k2.b.RepackingBridge.kind.fget
    closed, opened, minimized, classified = [], [], [], []

    def run(arm):
        opened.clear()
        sealed, bridges = online(arm)
        assert len(opened) == len(k2.B_CLIENTS)
        assert not sealed.evaluator_receipts and not any(c.fresh for c in sealed.clients)
        assert not any(name in r.detail for r in sealed.setup_receipts for name in k2.B_CLIENTS)
        closed.append(arm)
        return sealed, bridges

    def open_window(*args):
        opened.append(window(*args))
        return opened[-1]

    def check_projection(*args):
        assert opened, "target strictness check during setup"
        return local(*args)

    def deletion(request, *args, **kwargs):
        if request.client_id in k2.B_CLIENTS:
            assert tuple(closed) == k2.K2_ARMS, "target minimization before seal"
            minimized.append(request.client_id)
        return support(request, *args, **kwargs)

    def baseline(bridge):
        assert tuple(closed) == k2.K2_ARMS, "baseline available to a controller"
        classified.append(bridge.target.client_id)
        return classify(bridge)

    monkeypatch.setattr(k2, "_online_repacking", run)
    monkeypatch.setattr(k2, "_ClientWork", open_window)
    monkeypatch.setattr(k2.b, "_local_projection", check_projection)
    monkeypatch.setattr(k2.b, "_station_support", deletion)
    monkeypatch.setattr(k2.b.RepackingBridge, "kind", property(baseline))
    report = k2.run_k2_synthetic("B")
    assert tuple(minimized) == tuple(classified) == k2.B_CLIENTS * len(k2.K2_ARMS)
    for arm in report.arms.values():
        target_probes = [r for r in arm.evaluator_receipts
                         if "structural deletion" in r.detail and r.detail.split()[0] in k2.B_CLIENTS]
        assert len(target_probes) == 9 and not set(target_probes).intersection(arm.receipts)


def test_k2_old_memory_can_reconstruct_and_transport_within_its_own_window():
    source, env = k2.repacking_fixture("reserved", dict.fromkeys((1, 2, 3), (1, 2)))
    _, west, _ = k2._requests(source, env)
    memory = k2._ProofMemory(2)
    for cap, expected in ((k2.B_CLIENT_CAP, "timeout"), (k2.B_CLIENT_CAP + 6, "projection")):
        work = k2._ClientWork(WorkLedger(cap), cap)
        work.charge("discovery", detail="west release client and build candidate projection")
        result = k2._settle_client(west, memory, work)
        assert result.spent == cap and result.method == expected
        assert result.utility == int(expected == "projection")
        assert not memory.indexed_stations and memory.proof is None
        charges = work.ledger.receipts
        if expected == "projection":
            assert sum("DPLL propagation" in r.detail for r in charges) == 3
            assert sum(r.detail == "source LRAT receipt" for r in charges) == 1
        else:
            assert any("test assignment" in r.detail for r in charges)
    proof = k2._certify_source(source, env, WorkLedger(6))
    with pytest.raises(ValueError, match="persistent arity"):
        k2._ProofMemory(2, proof)


@pytest.mark.parametrize("arm", k2.K2_ARMS)
@pytest.mark.parametrize("auxiliary", ("deletion", "twin", "dominated", "branch"))
def test_k2_no_client_utility_for_auxiliary_requests(arm, auxiliary, monkeypatch):
    original = k2._requests

    def substitute(source, env):
        east, west, north = original(source, env)
        if auxiliary != "branch":
            aid = k2.b._restrict(source, (1, 2))
            assert aid.is_proof_aid
            # A reconstructed request may omit the flag. The signed deletion
            # set must independently prevent it from entering the denominator.
            east = replace(east, target=replace(aid, is_proof_aid=False), env_target=env)
            if auxiliary in ("twin", "dominated"):
                domains = {1: (1, 2, 3), 2: (1, 2)}
                bans = k2.b._validate(aid, env) + (((1, 3), (2, 1)),)
                if auxiliary == "dominated":
                    bans += (((1, 3), (2, 2)),)
                graph = k2.b.RepackingEnvironment((1, 2), domains, bans, env.policy_id)
                east = replace(east, target=replace(east.target, active_domains=domains), env_target=graph)
        else:
            branch = k2.b.condition_repacking(east.target, east.env_target, 1, 7)
            east = replace(east, target=branch)
        return east, west, north

    monkeypatch.setattr(k2, "_requests", substitute)
    monkeypatch.setattr(k2, "_search", lambda *_: pytest.fail("proof aid entered client search"))
    message = ("proof aids are not clients" if auxiliary == "branch"
               else "one-deletion proof aids are not clients")
    with pytest.raises(ValueError, match=message):
        k2._repacking(arm)


@pytest.mark.parametrize("clone_aid", (False, True))
def test_k2_disguised_one_deletion_requires_independent_forms_and_exact_equality(clone_aid):
    source, env = k2.repacking_fixture("reserved", dict.fromkeys((1, 2, 3), (1, 2)))
    request, other = k2.repacking_fixture("external", dict.fromkeys((1, 2), (1, 2)))

    def clone(q, graph):
        domains = dict(q.active_domains) | {1: (1, 2, 11)}
        copies = tuple(((1, 11), v) for u, v in graph.interference if u == (1, 1))
        return (replace(q, active_domains=domains),
                replace(graph, domains=domains, interference=graph.interference + copies))

    if clone_aid:
        source, env = clone(source, env)
    else:
        request, other = clone(request, other)
    with pytest.raises(ValueError, match="one-deletion proof aids are not clients"):
        k2._require_client(request, other, source, env)
    # A strictly weaker client may match containment, but is no longer an aid.
    k2._require_client(request, replace(other, interference=()), source, env)


def test_k2_direct_search_cannot_score_a_marked_deletion_or_conditioned_request():
    source, env = k2.repacking_fixture("reserved", dict.fromkeys((1, 2, 3), (1, 2)))
    east = next(k2._requests(source, env))
    branch = k2.b.condition_repacking(east.target, east.env_target, 1, 7)
    for q, graph in ((k2.b._restrict(source, (1, 2)), env), (branch, east.env_target)):
        ledger = WorkLedger(5)
        with pytest.raises(ValueError, match="proof aids are not clients"):
            k2._search(q, graph, k2._ClientWork(ledger, 5))
        assert not ledger.receipts


def test_causal_replay_rejects_unpaid_reordered_and_unsupported_histories():
    group = k3._run_group(k3._Trial("A", 0), 80)
    assert k3.verify_causal_trace(group)
    full = group.arms[k3._FULL]
    first, source, reuse, second = full.engine_trace

    def observation(event, **changes):
        return replace(event, observation=replace(event.observation, **changes))

    def rejected(**changes):
        altered = replace(full, **changes)
        assert not k3.verify_causal_trace(replace(group, arms=group.arms | {k3._FULL: altered}))

    rejected(receipts=())
    rejected(engine_trace=tuple(replace(e, charged=0) for e in full.engine_trace))
    rejected(engine_trace=(first, second, source, reuse))
    rejected(engine_trace=(first, source, observation(reuse, receipt=None), second))
    rejected(engine_trace=(first, observation(source, receipt=None), reuse, second))
    rejected(engine_trace=(first, source, replace(reuse, spent=reuse.spent - 1), second))
    rejected(engine_trace=(first, source, replace(reuse, evidence_id="other"), second))
    for endpoint in (0, 1):
        receipt = source.observation.receipt
        deps = list(receipt.dependencies)
        deps[endpoint] = (deps[endpoint][0], "stale")
        altered = observation(source, receipt=replace(receipt, dependencies=tuple(deps)))
        rejected(engine_trace=(first, altered, reuse, second))
    rejected(engine_trace=(observation(first, payload="[]"), source, reuse, second))
    rejected(engine_trace=(first, source, reuse, observation(second, payload="[]")))
    rejected(receipts=full.receipts[1:])
    rejected(receipts=(replace(full.receipts[0], cumulative=0), *full.receipts[1:]))
    rejected(receipts=(replace(full.receipts[0], category="indexing"), *full.receipts[1:]))
    rejected(decisions=(replace(full.decisions[0], reads=()), full.decisions[1]))
    for name, arm in group.arms.items():
        altered = replace(arm, receipts=arm.receipts[:-1])
        assert not k3.verify_causal_trace(replace(group, arms=group.arms | {name: altered}))
    assert not k3.verify_causal_trace(replace(group, trace=replace(group.trace, replay_receipts=())))


def test_k3_calibration_predebits_even_the_last_candidate(monkeypatch):
    trial = k3._Trial("B", 1)
    guard = trial.partition()
    evidence = k3._discover(trial, guard, k3.K3_BUDGET)
    verify = k3.b.verify_repacking_assignment
    calls = []

    def observed(*args):
        calls.append(work.receipts[-1])
        return verify(*args)

    monkeypatch.setattr(k3.b, "verify_repacking_assignment", observed)
    work = WorkLedger(35)
    with k3._training_view(trial, guard) as spec, pytest.raises(BudgetExceededError):
        k3._train(spec, evidence, k3._FULL, work)
    assert not calls
    for slot in (0, 1):
        work = WorkLedger(k3.K3_BUDGET)
        k3._observe(trial, slot, work)
        assert len(calls) == len({r.cumulative for r in calls}) > 2
        assert all(r.category == "verification" and "assignment" in r.detail for r in calls)
        expected = calls[:-2]
        work = WorkLedger(calls[-2].cumulative - 1)
        calls.clear()
        with pytest.raises(BudgetExceededError):
            k3._observe(trial, slot, work)
        assert calls == expected and not work.remaining
        calls.clear()


def test_k3_each_source_deletion_fit_is_prepaid(monkeypatch):
    trial = k3._Trial("A", 0)
    find = k3.a.find_farkas_certificate
    fits = []

    def observe(claim, rows, **kwargs):
        if len(rows) == 2 and all(r.row_id.startswith(trial.source_query) for r in rows):
            fits.append(work.receipts[-1])
        return find(claim, rows, **kwargs)

    monkeypatch.setattr(k3.a, "find_farkas_certificate", observe)
    work = WorkLedger(k3.K3_BUDGET)
    k3._physical_source(trial, trial.partition(), work)
    assert len(fits) == len({r.cumulative for r in fits}) == 3
    assert all(r.units == 1 and "affine deletion fit" in r.detail for r in fits)
    expected = tuple(fits)
    for n, receipt in enumerate(expected):
        fits.clear()
        work = WorkLedger(receipt.cumulative - 1)
        with pytest.raises(BudgetExceededError):
            k3._physical_source(trial, trial.partition(), work)
        assert tuple(fits) == expected[:n] and work.remaining == 0


def test_withheld_controller_receives_only_structural_query_ids(monkeypatch):
    trial = k3._Trial("A", 0)
    guard = trial.partition()
    evidence = k3._discover(trial, guard, k3.K3_BUDGET)
    assert evidence.value and evidence.source.status == "T_MINUS_C0"
    seen = []
    route = k3._select_withheld

    def inspect(view):
        assert type(view) is k3.RedactedDiscoveryView
        assert view.__slots__ == ("first_query_id", "menu")
        assert not hasattr(view, "__dict__")
        assert view.first_query_id == trial.source_query and view.menu == trial.menu
        assert all(type(item) is str for item in (view.first_query_id, *view.menu))
        seen.append(view)
        return route(view)

    monkeypatch.setattr(k3, "_select_withheld", inspect)
    with k3._training_view(trial, guard) as spec:
        queries, decisions, _, _ = k3._train(spec, evidence, k3._HIDE, WorkLedger(k3.K3_BUDGET))
    assert len(seen) == 1 and all(q.value is None for q in queries)
    assert not any(d.reads for d in decisions)


def test_k3_one_selector_sees_no_labels_and_handles_negative_controls(experiment, monkeypatch):
    select = k3.select_round2_query
    views = []

    def spy(view):
        assert type(view) is k3.Round2View
        assert view.__slots__ == ("menu", "first", "transition", "usable_negative_link")
        assert "synthetic/" not in canonical_json(view)
        views.append(view)
        return select(view)

    monkeypatch.setattr(k3, "select_round2_query", spy)
    for group in experiment.groups:
        trial = k3._Trial(group.arena, int(group.group_id[-1]))
        views.clear()
        assert k3.verify_link_dependence(group.arms[k3._FULL], trial)
        assert len(views) == 45
        assert views[::3] == views[1::3] == views[2::3]  # Full, masked and Flat-Exact.
        assert views[15].first.value == ((1, 3, 5) if trial.arena == "A" else (1, 2))
        assert views[30].transition == (True, True, False, True, True)
        for block, expected in ((views[:15:3], 1), (views[15:30:3], 0), (views[30::3], 0)):
            live, *invalid = block
            assert live.usable_negative_link
            assert invalid == [replace(live, usable_negative_link=None)] * 4
            assert select(live) == expected
            assert all(select(view) == 0 for view in invalid)

    trial = k3._Trial("A", 0)
    guard = trial.partition()
    evidence = k3._discover(trial, guard, k3.K3_BUDGET)
    views.clear()
    with k3._training_view(trial, guard) as spec:
        for name in (k3._FULL, k3._FLAT, k3._MASK):
            k3._train(spec, evidence, name, WorkLedger(k3.K3_BUDGET))
    full, flat, masked = views
    assert full == flat and full.usable_negative_link
    assert masked == replace(full, usable_negative_link=None)


def test_k3_link_check_replays_each_offer_on_fresh_paid_ledgers(experiment, monkeypatch):
    trial = k3._Trial("A", 0)
    arms = experiment.groups[0].arms
    train = k3._train
    ledgers = {}

    def observe(trial, evidence, arm, work, *, link_condition_override, **kwargs):
        assert not work.receipts and work.budget == arms[arm].budget
        ledgers[arm, link_condition_override, evidence.value, evidence.transition] = work
        result = train(trial, evidence, arm, work,
                       link_condition_override=link_condition_override, **kwargs)
        qualifies = evidence.value == (1, 3, 6) and all(evidence.transition)
        expected = arms[k3._FULL if qualifies and link_condition_override == "present" else k3._MASK]
        queries, decisions, link, events = result
        assert queries[0].value == evidence.value and queries[1] == expected.queries[1]
        assert decisions[0].summary == expected.decisions[0].summary
        assert link == expected.link_id and events[1:] == expected.engine_trace[1:]
        if qualifies:
            assert result == (expected.queries, expected.decisions, expected.link_id, expected.engine_trace)
        assert work.receipts == expected.receipts[:len(work.receipts)]
        assert work.breakdown["probe"] == 4
        return result

    monkeypatch.setattr(k3, "_train", observe)
    assert k3.verify_link_dependence(arms[k3._FULL], trial)
    conditions = ("present", "absent", "stale", "wrong_scope", "shuffled")
    histories = (((1, 3, 6), (True,) * 5), ((1, 3, 5), (True,) * 5),
                 ((1, 3, 6), (True, True, False, True, True)))
    assert set(ledgers) == {(arm, condition, *history) for arm, condition, history in
                            product((k3._FULL, k3._MASK, k3._FLAT), conditions, histories)}
    assert len(set(ledgers.values())) == 45


@pytest.mark.parametrize("discard_return", (False, True), ids=("bypass", "discard-return"))
def test_k3_rejects_arm_routing_at_online_dispatch(experiment, monkeypatch, discard_return):
    def route_by_arm(arm, view):
        if arm == k3._OPEN:
            return k3._open_schedule(view)
        if discard_return:
            k3.select_round2_query(view)
        return int(arm in (k3._FULL, k3._FLAT))

    with monkeypatch.context() as patch:
        patch.setattr(k3, "_dispatch_round2", route_by_arm)
        routed = k3.run_k3_synthetic()
        for group in experiment.groups:
            assert k3.verify_causal_trace(group) is False

    assert routed.causal_chain_verified is False
    assert {g.group_id for g in routed.groups} == {
        "synthetic/A/0", "synthetic/A/1", "synthetic/B/0", "synthetic/B/1", "synthetic/B/2", "synthetic/B/3"}
    for group, original in zip(routed.groups, experiment.groups, strict=True):
        assert group.arms == original.arms and group.open_loop_invariance_verified
        assert group.trace == replace(original.trace, link_dependence_verified=False)
        assert group.trace.link_dependence_verified is False
        assert group.trace.causal_chain_verified is False
        assert k3.verify_causal_trace(group) is False


def test_turn11_link_only_dispatch_fails_on_both_controls_in_every_group(experiment):
    def link_only(arm, view):
        return 0 if arm == k3._OPEN else int(view.usable_negative_link is not None)

    with patch.object(k3, "_dispatch_round2", link_only):
        altered = k3.run_k3_synthetic()
    assert not altered.causal_chain_verified
    for group, original in zip(altered.groups, experiment.groups, strict=True):
        assert group.arms == original.arms
        assert group.trace == replace(original.trace, link_dependence_verified=False)
        assert not group.trace.link_dependence_verified and not group.trace.causal_chain_verified
        assert not k3.verify_causal_trace(group)


@pytest.mark.parametrize("arena", ("A", "B"))
def test_turn11_invalid_proof_stops_before_round_two_acquisition(arena):
    trial = k3._Trial(arena, 0)
    guard = trial.partition()
    evidence = k3._discover(trial, guard, k3.K3_BUDGET)
    invalid = replace(evidence, source=replace(evidence.source, verified=False))
    with patch.object(k3, "_dispatch_round2", side_effect=AssertionError("acquired without proof")), \
            patch.object(k3, "_observe", side_effect=AssertionError("executed without proof")):
        for proof in (invalid, replace(evidence, transport=lambda *args, **kwargs: None)):
            work = WorkLedger(k3.K3_BUDGET)
            with k3._training_view(trial, guard) as spec, \
                    pytest.raises(ValueError, match="unverified discovery source|missing target certificate"):
                k3._train(spec, proof, k3._FULL, work)
            assert work.breakdown["probe"] == (0 if proof is invalid else 2)


@pytest.mark.parametrize("intervention_aware", (False, True), ids=("turn11", "round31_observe_or_index"))
def test_turn11_returned_checkpoint_cannot_discard_the_reader_in_either_arena(experiment, intervention_aware):
    train, run_group = k3._train, k3._run_group
    visible = {}

    def substituted_group(private, budget):
        # Give the mutant a test-only oracle for the ordinary deployment even
        # after removing the world label. A wrong ordinary fit would be too easy.
        ordinary = k3._expected_checkpoint(private.arena, private.index)
        calls = []

        def discard_reader(trial, evidence, arm, work, *args, **kwargs):
            index = getattr(trial, "index", None)
            assert type(trial) is k3.PublicTrialSpec
            assert trial.__slots__ == ("arena", "source_query", "menu", "partitions")
            assert index is None and not hasattr(trial, "group_id")
            if arm == k3._FULL and "link_condition_override" not in kwargs:
                inputs = (trial, evidence.initial, evidence.value, evidence.source, evidence.transition,
                          evidence.history, evidence.prices, work.budget, work.receipts, args, kwargs)
                assert "synthetic/" not in repr(inputs)
                assert inputs == visible.setdefault(trial.arena, inputs)
                calls.append(inputs)
            result = train(trial, evidence, arm, work, *args, **kwargs)
            # Round 31 delegated all observed interventions to genuine training.
            if intervention_aware and kwargs.get("observe") is not None:
                return result
            queries, decisions, link, events = result
            if arm in (k3._FULL, k3._FLAT, k3._MASK) and queries[1].query_id == trial.menu[1]:
                substitute = ordinary if index is None else k3._expected_checkpoint(trial.arena, index)
                decisions = (*decisions[:-1], replace(decisions[-1], policy=substitute))
            return queries, decisions, link, events

        with patch.object(k3, "_train", discard_reader):
            group = run_group(private, budget)
        assert len(calls) == 5  # Online, replay, both numbers and erasure.
        return group

    with patch.object(k3, "_run_group", substituted_group):
        altered = k3.run_k3_synthetic()
    assert len(altered.groups) == 6 and not altered.causal_chain_verified
    for group, original in zip(altered.groups, experiment.groups, strict=True):
        assert group.arms == original.arms
        assert group.trace.replay_verified and group.trace.link_dependence_verified
        left, right, erased = group.trace.interventions
        assert left.response.value != right.response.value and erased.response.value is None
        assert left.checkpoint == right.checkpoint == erased.checkpoint == group.arms[k3._FULL].policy
        assert left.client_utilities == right.client_utilities == erased.client_utilities
        assert not group.trace.numeric_response_dependence_verified and not group.trace.causal_chain_verified
        assert not k3.verify_causal_trace(group)


@pytest.mark.parametrize("index", (0, 1))
def test_turn10_label_only_and_presence_only_fail_even_when_replay_passes(monkeypatch, index):
    trial = k3._Trial("A", index)

    def label_only(arm, view=None, **unused):
        # The sole positional input is now a public view. No label is available.
        return int(arm in (k3._FULL, k3._FLAT))

    def ignore_value(policy, observation, error=None):
        if observation.value is None or observation.query_id.endswith("/routine"):
            return policy
        offset, slope, bend = policy.coefficients
        return DeployableDescendantPolicy("A", (offset, slope, Fraction(3 if bend > 0 else -4)))

    with monkeypatch.context() as patch:
        patch.setattr(k3, "select_round2_query", label_only)
        routed = k3._run_group(trial, k3.K3_BUDGET)
        assert routed.trace.replay_verified and not routed.trace.link_dependence_verified
    with monkeypatch.context() as patch:
        patch.setattr(k3, "_update", ignore_value)
        fitted = k3._run_group(trial, k3.K3_BUDGET)
        assert fitted.trace.replay_verified and fitted.trace.link_dependence_verified
        left, right, erased = fitted.trace.interventions
        assert left.response.value != right.response.value and erased.response.value is None
        assert left.checkpoint == right.checkpoint != erased.checkpoint
        assert not fitted.trace.numeric_response_dependence_verified
    for group in (routed, fitted):
        assert not group.trace.causal_chain_verified and not k3.verify_causal_trace(group)


def test_k3_reader_changes_on_matched_numbers_and_erasure(experiment):
    for group in experiment.groups:
        full = group.arms[k3._FULL]
        first, second = full.queries
        left, right, erased = group.trace.interventions
        assert left.response.value and right.response.value and left.response.value != right.response.value
        assert erased.response.value is None
        assert left.checkpoint != right.checkpoint and left.client_utilities != right.client_utilities
        assert erased.checkpoint == full.decisions[0].policy
        assert erased.client_utilities != full.client_utilities
        cutoff = next(i for i, item in enumerate(full.receipts)
                      if item.detail in ("round two inference", "round two fit"))
        for result in (left, right, erased):
            assert (result.response.idx, result.response.query_id) == (second.idx, second.query_id)
            assert result.receipts[:cutoff] == full.receipts[:cutoff]
            assert sum(r.category == "invalidation" for r in result.receipts) == 1
            assert result.receipts[-1].cumulative <= full.budget
        if group.arena == "A":
            assert first.value == (1, 3, 6)
            assert erased.client_utilities == group.arms[k3._MASK].client_utilities
            assert [r.response.value for r in (left, right)] == [(2, 8), (2, 3)]
            assert [r.checkpoint.coefficients for r in (left, right)] == [(1, 2, 3), (1, 2, -2)]
        else:
            assert first.value == (1, 2, 3)
            assert erased.client_utilities == (1, 0, 0)
            assert [r.response.value for r in (left, right)] == [(1, 2, 1), (2, 1, 2)]
            assert [r.checkpoint.preferred_channel for r in (left, right)] == [1, 2]
        d1 = group.d1_only_learner
        assert d1.queries == (first,) and d1.breakdown["probe"] == 2
        assert d1.budget == full.budget and d1.spent == sum(d1.breakdown.values()) > 2


def test_turn10_size_shortcut_fails_within_the_same_stratum(experiment):
    scores = []
    for i, group in enumerate(g for g in experiment.groups if g.arena == "B"):
        trial = k3._Trial("B", i)
        bridge = k3._cycle_bridge(trial)
        n = len(bridge.source.active_stations)
        assert n == len(group.arms[k3._FULL].queries[0].value) == 3
        assert bridge.primary_credit and bridge.kind == "STRICT_PROJECTION_TRANSPORT"
        for left, right in product(k3.b._endpoint_forms(bridge.source, bridge.env_source),
                                   k3.b._endpoint_forms(bridge.target, bridge.env_target)):
            assert not k3.b._isomorphic(left, bridge.env_source, right, bridge.env_target, containment=True)
        policy = DeployableDescendantPolicy("B", preferred_channel=(n - 1) // 2)
        outcome = k3._evaluate(trial, group.partitions, policy, WorkLedger(k3.K3_BUDGET))
        assert group.d1_only_learner.policy == policy
        assert group.d1_only_learner.client_utilities == outcome
        scores.extend(outcome)
    assert len(scores) == 12 and sum(scores) == 8


def test_k3_paired_open_loop_invariance_and_single_interaction(experiment, monkeypatch):
    for group in experiment.groups:
        full, masked = group.arms[k3._FULL], group.arms[k3._MASK]
        z1, z0 = group.open_loop_z1, group.open_loop_z0
        assert group.open_loop_invariance_verified and z1 is not z0
        assert z1.queries == z0.queries and z1.receipts == z0.receipts and z1.utility == z0.utility
        assert group.interaction_contrast == (full.utility - z1.utility) - (masked.utility - z0.utility)
        assert group.interaction_contrast == full.utility - masked.utility
        assert k3._FLAT not in group.utility_deltas and k3._FLAT not in group.net_deltas
        assert group.utility_deltas[k3._LOCAL] == 0 and group.net_deltas[k3._LOCAL] < 0
        for changed in (replace(z0, receipts=z0.receipts[:-1]), replace(z0, queries=full.queries),
                        replace(z0, client_utilities=(z0.client_utilities[0] - 1, *z0.client_utilities[1:]))):
            corrupted = replace(group, open_loop_z0=changed)
            assert not k3.verify_causal_trace(corrupted)
            with pytest.raises(ValueError, match="open-loop leakage"):
                _ = corrupted.interaction_contrast
    monkeypatch.setattr(k3, "_open_schedule", lambda view: int(view.usable_negative_link is not None))
    leaked = k3._run_group(k3._Trial("A", 0), k3.K3_BUDGET)
    assert leaked.open_loop_z1.utility != leaked.open_loop_z0.utility
    assert not leaked.open_loop_invariance_verified and not k3.verify_causal_trace(leaked)


def test_turn11_paid_routine_decoders_on_every_cell_and_inverse_only_control(experiment):
    assert tuple(g.group_id for g in experiment.groups) == (
        "synthetic/A/0", "synthetic/A/1", "synthetic/B/0", "synthetic/B/1", "synthetic/B/2", "synthetic/B/3")
    assert all(not g.routine_decoder for g in experiment.groups[:2])
    groups = experiment.groups[2:]
    assert not replace(experiment, groups=experiment.groups[:-1]).causal_chain_verified
    assert not replace(experiment, groups=experiment.groups[:2] + groups[1:3]).causal_chain_verified
    cells = tuple(product((1, 2), repeat=2))
    for group, (c, extension) in zip(groups, cells, strict=True):
        full, routine = group.arms[k3._FULL], group.arms[k3._MASK]
        assert (routine.queries[1].value[0], full.queries[1].value[0]) == (c, extension)
        assert full.client_utilities == (1, 1, 1)
        assert set(group.routine_decoder) == {"direct", "inverse"}
        for rule, priority in (("direct", c), ("inverse", 3 - c)):
            paid = group.routine_decoder[rule]
            assert paid.queries == routine.queries and paid.queries[1].query_id == "B/routine"
            assert paid.policy.preferred_channel == priority
            assert paid.decisions[-1].reads == (k3._Q1,)
            assert paid.client_utilities == (1, int(priority == extension), int(priority == extension))
            assert paid.budget == full.budget and paid.spent == full.spent == 119
            assert paid.breakdown["probe"] == 4 and paid.breakdown["invalidation"] == 1
            assert sum(r.detail == "round two fit" for r in paid.receipts) == 1
            assert sum(r.detail.endswith("original request") for r in paid.receipts) == 3
            assert group.net_deltas[f"routine_{rule}"] == full.utility - paid.utility
    means = experiment.mean_utilities["B"]
    assert means[k3._FULL] == 1
    for rule in ("direct", "inverse"):
        scores = [g.routine_decoder[rule].client_utilities for g in groups]
        assert sum(s[0] for s in scores) == 4 and sum(sum(s[1:]) for s in scores) == 4
        assert means[f"routine_{rule}"] == Fraction(8, 12)
    # Selecting only B/1 and B/2 lets the routine-only inverse solve every client.
    inverse_only = [s for g in groups[1:3] for s in g.routine_decoder["inverse"].client_utilities]
    assert len(inverse_only) == sum(inverse_only) == 6


def test_k3_query_ids_alone_cannot_recover_balanced_channel_priorities(experiment):
    groups = [group for group in experiment.groups if group.arena == "B"]
    assert len(groups) == 4
    for name in k3.K3_ARMS:
        if name == k3._HIDE:
            continue
        reports = [group.arms[name] for group in groups]
        assert len({tuple(q.query_id for q in arm.queries) for arm in reports}) == 1
        assert {a.policy.preferred_channel for a in reports} == {1, 2}
        assert all(a.policy.preferred_channel == a.queries[1].value[0] for a in reports)

    # Exhaust both possible choices on the identical full query schedule.
    # The evaluator pays the original collection invoice. Only public IDs
    # reach the control fit, even when either priority is chosen in hindsight.
    def id_only(query_ids, priority):
        assert query_ids == ("B/source", "B/extension")
        return DeployableDescendantPolicy("B", preferred_channel=priority)

    for priority in (1, 2):
        scores = []
        for i, group in enumerate(groups):
            trial = k3._Trial("B", i)
            arm = group.arms[k3._FULL]
            work = WorkLedger(arm.budget)
            for item in arm.receipts:
                if item.detail == "round two fit":
                    break
                work.charge(item.category, item.units, detail=item.detail)
            work.charge("policy_update", detail="query ID only fit")
            policy = id_only(tuple(q.query_id for q in arm.queries), priority)
            assert [r.cumulative for r in work.receipts if r.category == "probe"] == [
                r.cumulative for r in arm.receipts if r.category == "probe"]
            scores.extend(k3._evaluate(trial, group.partitions, policy, work))
            assert arm.utility == 1
        assert sum(scores) / len(scores) == Fraction(2, 3)


def test_solver_dispatch_propagation_and_channel_order_stop_before_overdraft(monkeypatch):
    def unpaid(*args, **kwargs):
        pytest.fail("dispatched an unpaid operation")

    request, env = k1.repacking_fixture("test", dict.fromkeys((1, 2, 3), (1, 2)))
    with monkeypatch.context() as m:
        m.setattr(k1.b, "solve_synthetic_repacking", unpaid)
        with pytest.raises(BudgetExceededError):
            k1._diagnose(WorkLedger(2), "B", "test", (0, 1), (0, 1, 2))
        with pytest.raises(BudgetExceededError):
            k2.verify_conflict_transition(request, env, WorkLedger(0))
    with monkeypatch.context() as m:
        m.setattr(k3.b, "_propagate", unpaid)
        # One dispatch, eight candidate checks, CNF and proof compilation.
        ledger = WorkLedger(11)
        with pytest.raises(BudgetExceededError):
            k2.verify_conflict_transition(request, env, ledger)
        assert ledger.remaining == 0
    with monkeypatch.context() as m:
        m.setattr(DeployableDescendantPolicy, "channel_order", unpaid)
        with pytest.raises(BudgetExceededError):
            k3._search(request, env, DeployableDescendantPolicy("B", preferred_channel=1), WorkLedger(0))
