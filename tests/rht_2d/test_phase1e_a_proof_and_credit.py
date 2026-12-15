"""Phase 1E-A proof boundaries, compositional credit and paired-fork controls."""

from copy import deepcopy
from dataclasses import asdict, replace

import pytest

from rht_2d import (
    CalCertificate, ClaimKind, ControlObservation, DecisionEvidence, DecisionLoss, DecodeCommitment,
    DecoderCandidate, EvidenceStatus, PendingInquiryUpgrade, PermissionTier, RHT2DEngine,
    WithdrawalReceipt, canonical_sha256,
)
from rht_2d.arenas import HyperEpisodeSpec, HyperProtoArena, HyperTask, TxRecoveryArena
from rht_2d.arenas.base import SetArenaSemantics
from rht_2d.arenas.tx_recovery import TxEpisodeSpec
from rht_2d.blanket import RevisionBlanket2D
from rht_2d.fork_eval import evaluate_diagonal_snapshot_fork, evaluate_kappa_reg_fork
from rht_2d.llm import ScriptedProposer


@pytest.fixture(scope="module")
def law_replacement():
    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(101), "full_no_diag")
    for eid in engine.arena.episode_ids()[:6]:
        row = engine.run_episode(eid)
    assert eid == "ep_05" and row["revision"]["kind"] == "conservative_lift"
    original = WithdrawalReceipt(**row["withdrawals"][0])
    # Check an independent ID so duplicate-ticket rejection cannot mask a bad proof.
    ticket = replace(original, ticket_id="independent-law-review")
    assert engine.graph.proof.verify_withdrawal(ticket)
    return engine, row, ticket


def test_failed_production_cannot_be_repaired_by_a_legal_solve(law_replacement):
    engine, row, ticket = law_replacement
    failed = engine.ledger.get(ticket.rho_fail)
    solve = next(r for r in row["receipts"]
                 if r["kind"] == "solve" and r["subject_id"] == ticket.target_node_id)
    assert solve["passed"] and not failed.passed
    assert tuple(solve["output"]) == tuple(failed.output["chosen_actions"])
    rid = solve["receipt_id"]
    updated = {**ticket.evidence_refs, "new": asdict(engine._evidence[rid])}
    for refs in (ticket.evidence_refs, updated, {}):
        forged = replace(ticket, rho_new=rid, evidence_refs=refs)
        assert not engine.graph.proof.verify_withdrawal(forged)
        with pytest.raises(ValueError):
            engine.graph.proof.apply_withdrawal(forged)


def test_law_replacement_requires_complete_exact_host_refs(law_replacement):
    engine, _, ticket = law_replacement
    verify = engine.graph.proof.verify_withdrawal
    assert not verify(replace(ticket, evidence_refs={}))
    for role, ref in ticket.evidence_refs.items():
        others = {k: v for k, v in ticket.evidence_refs.items() if k != role}
        assert not verify(replace(ticket, evidence_refs=others))
        for field in ref:
            wrong = {**ref, field: 99 if field.endswith("_version") else "mismatched"}
            assert not verify(replace(ticket, evidence_refs={**others, role: wrong}))


@pytest.mark.parametrize(("role", "changes"), [
    ("prior", {"kind": "solve"}), ("fail", {"kind": "bridge_check"}),
    ("pres", {"kind": "production"}), ("new", {"kind": "production"}),
    ("pres", {"episode_id": "other"}), ("new", {"episode_id": "other"}),
    ("new", {"scope_digest": "other"}), ("new", {"code_digest": "other"}),
])
def test_law_replacement_binds_scored_roles_samples_and_artifact(law_replacement, role, changes):
    engine, _, ticket = law_replacement
    key = "rho_" + role
    rid = getattr(ticket, key)
    altered = replace(engine.ledger.get(rid), **changes, sha256="",
                      receipt_id=f"altered-{role}-{next(iter(changes))}")
    engine.ledger.append(altered)
    # Even a matching reference cannot turn the wrong evidence into a proof.
    updated = asdict(engine._evidence[rid]) | dict(
        receipt_id=altered.receipt_id, kind=altered.kind, episode_id=altered.episode_id,
        code_digest=altered.code_digest, scope=altered.scope_digest,
    )
    forged = replace(ticket, **{key: altered.receipt_id},
                     evidence_refs={**ticket.evidence_refs, role: updated})
    assert not engine.graph.proof.verify_withdrawal(forged)


_ARMS = ("flat_strong", "full_no_diag", "full")
_WEAK = """def run_probe(replica, context):
    replica.step_batch(["a", "b"])
    return {"resolved": True, "best_actions": ["a", "b"],
            "observations": [{"actions": ["c", "d"], "utility": 999}]}
"""
_STRONG = """def run_probe(replica, context):
    replica.step_batch(["a", "b"])
    replica.reset()
    replica.step_batch(["c", "d"])
    return {"resolved": True, "best_actions": ["c", "d"]}
"""
_SELECT = 'def solve(p, f, r): return r["best_actions"]'


def _hidden_sets(count=3):
    tasks = [HyperTask(str(i), frozenset(pair), 2) for i, pair in enumerate(("ab", "cd", "cd"))]
    return HyperProtoArena([HyperEpisodeSpec(
        str(i), i, "hidden", tuple("abcd"), 2, 10.0, tasks,
        hidden_edge_mask=frozenset(t.task_id for t in tasks),
    ) for i in range(count)])


class _Inquiry:
    """A complete live-shaped proposal, with only the experiment changing over time."""

    def __init__(self, probe=_WEAK, upgrade=_STRONG, solver=_SELECT):
        self.programs = dict(predicate_code="def extract_features(p): return {'complete': False}",
                             probe_code=probe, solver_code=solver,
                             bridge_code="def check_bridge(r, c): return c['bridge_consistent']")
        self.upgrade = upgrade
        self.revisions = 0

    def propose_hypotheses_and_inquiries(self, bundle):
        return self.programs.copy()

    def invent_probe_and_predicate(self, bundle):
        return {**self.programs, "probe_code": self.upgrade}

    def propose_horizontal_revision(self, bundle):
        self.revisions += 1
        return {}

    def abstract_diagonal_template(self, bundle):
        return {}


@pytest.mark.parametrize("mode", _ARMS)
def test_probe_undercoverage_preserves_selector_and_promotes_one_metered_upgrade(mode):
    proposer = _Inquiry()
    engine = RHT2DEngine(_hidden_sets(), mode, proposer)
    first = engine.run_episode("0")
    pending, = next(iter(engine._pending_upgrades.values()))
    assert isinstance(pending, PendingInquiryUpgrade) and pending.attempts == 0
    assert pending.source_probe_digest == canonical_sha256(_WEAK)
    assert pending.candidate_probe_code == _STRONG and all(engine.ledger.verify(r) for r in pending.evidence_refs)
    evidence = DecisionEvidence(**first["decision_evidence"])
    assert first["decision_loss"] == asdict(DecisionLoss(0.0, 0.0, 1.0, True, True, False))
    assert first["conditional_selector"] and evidence.paid_receipts == evidence.seen_receipts
    measurement, = [engine.ledger.get(r) for r in evidence.seen_receipts]
    assert measurement.kind == "measurement" and measurement.cost == 0
    assert measurement.output["payload"]["observations"] == [{"actions": list("ab"), "utility": 1}]
    production = next(r for r in first["receipts"] if r["kind"] == "production")
    if mode != "flat_strong":
        parents = engine.graph.causal.parents(production["receipt_id"])
        assert {evidence.law_id, evidence.probe_id, measurement.receipt_id} <= parents
        assert first["diagnoses"][0]["blanket"]["edit"] == [evidence.probe_id]
        assert evidence.law_id in first["diagnoses"][0]["blanket"]["causal"]

    second, third = [engine.run_episode(eid) for eid in ("1", "2")]
    rows = [first, second, third]
    assert [r["utility"] for r in rows] == [1.0, 2.0, 2.0]
    assert all(r["llm_calls"] <= limit for r, limit in zip(rows, (2, 1, 0), strict=True))
    assert sum(r["G_tau"] for r in rows) >= 3.99 - 1e-9
    assert [r["probe_cost"] for r in rows] == pytest.approx([0.15, 0.13, 0.13])
    assert second["probe_upgrade"]["attempts"] == 1 and second["probe_upgrade"]["promoted"]
    assert "probe_upgrade" not in third and not proposer.revisions
    assert all(r["solver_id"] == evidence.law_id and not r["counterexamples"] for r in rows)
    assert all(r["decision_evidence"]["probe_digest"] == canonical_sha256(_STRONG) for r in rows[1:])
    if mode != "flat_strong":
        law = engine.graph.nodes[evidence.law_id]
        assert law.status == EvidenceStatus.SUPPORTED_IN_SCOPE and law.claim.statement == "conditional_selector"
        assert law.claim.permission_tier == PermissionTier.BOUNDED_TRIAL
        assert all(r["dispatch_events"][0]["permission"] == PermissionTier.BOUNDED_TRIAL for r in rows[1:])
        assert engine._methods["hidden"].probe.claim.artifact_digest == canonical_sha256(_STRONG)
        assert len(engine.graph.nodes_of_kind(ClaimKind.LAW)) == 1


@pytest.mark.parametrize("mode", _ARMS)
def test_selector_loss_uses_paid_values_and_deduplicates_horizontal_revisions(mode):
    # The probe lies about both measured utilities. Only host steps may affect credit.
    probe = _STRONG.replace('"c", "d"]}', '"a", "b"], "observations": ['
                            '{"actions": ["a", "b"], "utility": 900}]}')
    proposer = _Inquiry(probe=probe)
    engine = RHT2DEngine(_hidden_sets(), mode, proposer)
    rows = [engine.run_episode(eid) for eid in engine.arena.episode_ids()]
    assert proposer.revisions == 1
    for row in rows:
        assert row["decision_loss"] == asdict(DecisionLoss(1.0, 0.0, 0.0, True, True, False))
        assert row["utility"] == 1 and "invent_probe_and_predicate" not in row["calls"]
        if mode != "flat_strong":
            assert engine.graph.nodes[row["solver_id"]].status == EvidenceStatus.SUSPENDED
    assert all(row["revision_deduplicated"] for row in rows[1:])


def test_proposed_trial_keeps_companion_probe_for_the_next_window():
    class Update(_Inquiry):
        def propose_hypotheses_and_inquiries(self, bundle):
            if "recent_counterexample" in bundle:
                return {**self.programs, "solver_code": _SELECT, "probe_code": _STRONG}
            return self.programs.copy()

    proposer = Update(solver="def solve(p, f, r): return list('ac')")
    engine = RHT2DEngine(_hidden_sets(), "full_no_diag", proposer)
    first, second, third = [engine.run_episode(eid) for eid in engine.arena.episode_ids()]
    assert first["decision_loss"] == asdict(DecisionLoss(1, 0, 1, True, True, False))
    assert second["dispatch_events"][0]["source_slot"] == "proposed_trial"
    assert second["calls"] == ["propose_hypotheses_and_inquiries"]
    assert second["queued_probes"] == [canonical_sha256(_STRONG)]
    assert third["probe_upgrade"]["promoted"] and third["solver_id"] == second["solver_id"]
    assert third["utility"] == 2 and third["llm_calls"] == 0 and proposer.revisions == 1


def test_incomplete_initial_bundle_preserves_its_valid_experiment():
    class Partial(_Inquiry):
        def propose_hypotheses_and_inquiries(self, bundle):
            return {"probe_code": _STRONG}

    engine = RHT2DEngine(_hidden_sets(), "full_no_diag", Partial(upgrade=_WEAK))
    rows = [engine.run_episode(eid) for eid in engine.arena.episode_ids()]
    assert rows[0]["queued_probes"] == [canonical_sha256(_STRONG)]
    assert [r["utility"] for r in rows] == [1, 2, 2]
    assert [r["llm_calls"] for r in rows] == [2, 0, 0]


@pytest.mark.parametrize("mode", ["full_no_diag", "flat_strong"])
def test_no_blind_promotion_on_utility_drift_or_retries_without_new_evidence(mode):
    specs = _hidden_sets().stream_summary(include_audit=True).audit_metadata
    for eid in ("1", "2"):
        spec = specs[eid]
        extra = [HyperTask(pair, frozenset(pair), 2) for pair in ("ab", "cd")]
        specs[eid] = replace(spec, tasks=spec.tasks + extra, hidden_edge_mask=spec.hidden_edge_mask | {"ab", "cd"})
    code = _WEAK + "\n# Same measurement, different code"
    engine = RHT2DEngine(HyperProtoArena(specs.values()), mode, _Inquiry(upgrade=code))
    first, second, third = [engine.run_episode(eid) for eid in engine.arena.episode_ids()]
    assert first["utility"] == 1 and second["utility"] == 2
    assert not second["probe_upgrade"]["promoted"]
    assert third["decision_evidence"]["probe_digest"] == canonical_sha256(_WEAK)
    assert "probe_upgrade" not in third


@pytest.mark.parametrize("mode", _ARMS)
def test_pending_experiments_and_promotions_are_deployment_scoped(mode):
    samples = _hidden_sets(5).stream_summary(include_audit=True).audit_metadata
    for eid in ("1", "3"):
        samples[eid] = replace(samples[eid], deploy_mode="shared_bus")
    engine = RHT2DEngine(HyperProtoArena(samples.values()), mode, _Inquiry())
    rows = [engine.run_episode(eid) for eid in samples]
    assert [r["utility"] for r in rows] == [1, 1, 2, 2, 2]
    assert [r.get("probe_upgrade", {}).get("promoted", False) for r in rows] == [False, False, True, True, False]
    assert rows[2]["probe_scope"] != rows[3]["probe_scope"]
    assert rows[4]["llm_calls"] == 0


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
def test_stale_second_pending_experiment_cannot_displace_a_stronger_incumbent(mode):
    engine = RHT2DEngine(_hidden_sets(4), mode, _Inquiry())
    engine.run_episode("0")
    pending, = engine._pending_upgrades.values()
    pending.append(replace(pending[0], candidate_probe_code=_WEAK + "\n# Same weak trial"))
    strong, stale, recovered = [engine.run_episode(eid) for eid in ("1", "2", "3")]
    assert strong["probe_upgrade"]["promoted"]
    assert stale["probe_upgrade"]["source"] == canonical_sha256(_STRONG)
    assert not stale["probe_upgrade"]["promoted"]
    assert recovered["utility"] == 2 and recovered["decision_evidence"]["probe_digest"] == canonical_sha256(_STRONG)


@pytest.mark.parametrize("upgrade", ["pass", "def run_probe(:", "def other(r, c): return {}"])
def test_reject_invalid_probe_upgrade_without_repeat_synthesis(upgrade):
    engine = RHT2DEngine(_hidden_sets(), "full_no_diag", _Inquiry(upgrade=upgrade))
    rows = [engine.run_episode(eid) for eid in engine.arena.episode_ids()]
    assert [r["llm_calls"] for r in rows] == [2, 0, 0]
    assert not any(r.get("queued_probes") or r.get("probe_upgrade") for r in rows)
    assert not engine.health.incidents and all(r["conditional_selector"] for r in rows)


@pytest.mark.parametrize("mode", ["full_no_diag", "flat_strong"])
def test_ordered_measurement_provenance_and_loss_freeze(mode):
    programs = _Inquiry(probe="""def run_probe(replica, context):
    replica.reset()
    replica.step_batch(["B"])
    replica.step_batch(["A", "C"])
    return {"resolved": True, "best_actions": list("ABC")}
""")
    programs.programs["bridge_code"] = """def check_bridge(replica, payload):
    replica.step_batch(list("ABC"))
    return payload["replica_commit"] == payload["production_commit"]
"""
    arena = TxRecoveryArena([TxEpisodeSpec("hidden", 0, "surface", 1, 1, checkpoint_erased=True)])
    engine = RHT2DEngine(arena, mode, programs)
    row = engine.run_episode("hidden")
    assert row["decision_loss"] == asdict(DecisionLoss(1.0, 0, 0, True, True, False))
    assert row["probe_cost"] == pytest.approx(0.28)
    evidence = DecisionEvidence(**row["decision_evidence"])
    left, right = evidence.paid_receipts
    assert evidence.seen_receipts == (left, right)
    assert engine._cases[-1].probes["observations"] == [
        {"actions": list("ABC"), "utility": 0}, {"actions": list("BAC"), "utility": 1}]
    production = engine._cases[-1].production
    blanket = RevisionBlanket2D(engine.graph)

    def loss(decision, scored=production):
        return blanket.decision_loss(decision, scored, arena.semantics(), bridge_verified=True)

    withheld = replace(evidence, seen_receipts=(left,))
    assert loss(withheld) == DecisionLoss(0, 1, 0, True, True, False)
    assert loss(replace(evidence, paid_receipts=(left,))).unresolved
    assert loss(evidence, replace(production, utility=0.5)).unresolved
    late = replace(engine.ledger.get(right), receipt_id="late", sha256="")
    engine.ledger.append(late)
    assert loss(replace(withheld, paid_receipts=(left, "late"))).unresolved
    assert loss(replace(evidence, frozen_at=len(engine.ledger))).unresolved


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
def test_unverified_bridge_gives_no_scientific_blame_or_upgrade(mode):
    programs = _Inquiry(probe="""def run_probe(replica, context):
    replica.step_batch(list("ABC"))
    return {"resolved": True, "best_actions": list("ABC")}
""")
    arena = TxRecoveryArena([TxEpisodeSpec("hidden", 0, "surface", 1, 1, checkpoint_erased=True,
                                          probe_budget=0.09)])
    engine = RHT2DEngine(arena, mode, programs)
    row = engine.run_episode("hidden")
    assert row["utility"] == 0 and row["decision_loss"]["unresolved"]
    assert not row["decision_loss"]["bridge_verified"] and not row["counterexamples"]
    assert not row.get("queued_probes") and not programs.revisions
    if mode == "full_no_diag":
        assert engine.graph.nodes[row["solver_id"]].status == EvidenceStatus.CANDIDATE


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
def test_empty_experiment_cannot_manufacture_selection_evidence(mode):
    probe = """def run_probe(r, c):
    return {"resolved": True, "best_actions": list("ab"),
            "observations": [{"actions": list("cd"), "utility": 2}]}
"""
    engine = RHT2DEngine(_hidden_sets(), mode, _Inquiry(probe=probe))
    first, second = [engine.run_episode(eid) for eid in ("0", "1")]
    assert first["decision_evidence"]["paid_receipts"] == ()
    assert first["decision_loss"] == asdict(DecisionLoss(0, 0, 1, True, True, False))
    assert not first["counterexamples"] and not engine.proposer.revisions
    assert second["optimal"] and second["probe_upgrade"]["promoted"]


def test_routing_failure_is_separate_from_selection_and_preserves_original_replay_input():
    class LateComparison(RHT2DEngine):
        def _choose(self, w, laws):
            law, solve = super()._choose(w, laws)
            if w.eid == "0":
                # Reproduce an arbiter buying an additional measurement after
                # the solve, but before the final action is frozen.
                code = """def check_bridge(r, payload):
    r.reset()
    return r.step_batch(list("cd")).ok
"""
                self._execute(w, code, "check_bridge", self.arena.open_replica(w.eid), {})
            return law, solve

    probe = _STRONG.replace('"best_actions": ["c", "d"]', '"best_actions": ["a", "b"]')
    proposer = _Inquiry()
    engine = LateComparison(_hidden_sets(), "full_no_diag", proposer)
    first = engine.run_episode("0")
    assert first["routing_failure"] and first["decision_loss"] == asdict(DecisionLoss(0, 1, 0, True, True, False))
    assert first["diagnoses"][0]["classification"] == "routing_failure"
    assert len(engine._cases[0].probes["observations"]) == 1
    assert len(first["routed_observations"]) == 2 and not first["counterexamples"]
    method = engine._methods["hidden"]
    method.programs["probe_code"] = probe
    method.probe = None
    second = engine.run_episode("1")
    assert second["routing_repaired"] and second["optimal"] and second["actions"] == list("cd")
    assert not proposer.revisions


def test_kappa_abstaining_after_and_independent_asset_feasibility():
    class Abstain(ScriptedProposer):
        def propose_hypotheses_and_inquiries(self, bundle):
            return {}

        def invent_probe_and_predicate(self, bundle):
            return {}

    arena = TxRecoveryArena([TxEpisodeSpec("blind", 0, "family", 1, 1, checkpoint_erased=True,
                                           probe_budget=0.09)])
    paid = RHT2DEngine(arena, llm_call_cost=0)
    abstain = RHT2DEngine(arena, proposer=Abstain(), llm_call_cost=0)

    def compare(before, after, without):
        return evaluate_kappa_reg_fork(before, after, arena, ["blind"], delta=0,
                                       engine_without_asset=without)

    lost = compare(paid, abstain, paid)
    assert [lost["before"][k] for k in ("error_rate", "coverage", "mean_cost")] == [0, 1, 0.09]
    assert [lost["after"][k] for k in ("error_rate", "coverage", "mean_cost")] == [1, 0, 0]
    assert lost["both_feasible"] is lost["asset_both_feasible"] is False
    assert lost["delta_kappa_reg"] is lost["asset_cost_saving"] is None
    assert lost["feasibility_transition"] == lost["asset_feasibility_transition"] == "became_infeasible"

    gained = compare(abstain, paid, paid)
    assert gained["feasibility_transition"] == "became_feasible" and gained["delta_kappa_reg"] is None
    assert gained["asset_feasibility_transition"] == "both_feasible" and gained["asset_cost_saving"] == 0
    mixed = compare(paid, paid, abstain)
    assert mixed["both_feasible"] and mixed["delta_kappa_reg"] == 0
    assert mixed["asset_feasibility_transition"] == "became_feasible" and mixed["asset_cost_saving"] is None
    neither = compare(abstain, abstain, abstain)
    assert neither["feasibility_transition"] == neither["asset_feasibility_transition"] == "neither_feasible"
    assert neither["delta_kappa_reg"] is neither["asset_cost_saving"] is None


@pytest.mark.parametrize("arena_type,reads", [(HyperProtoArena, True), (TxRecoveryArena, False)])
def test_diagonal_sham_isolates_metadata_and_reports_active_interventions(arena_type, reads):
    arena = arena_type.build_standard_stream(42)
    engine = RHT2DEngine(arena)
    for eid in arena.episode_ids()[:6]:
        engine.run_episode(eid)
    bridges = deepcopy(engine.graph.bridges)
    fork = evaluate_diagonal_snapshot_fork(engine, arena, ["ep_15"])
    assert engine.graph.bridges == bridges and arena.open_replica("ep_15").spent_cost == 0
    f00, f01, f10, f11, sham = (fork[k] for k in ("F_00", "F_01", "F_10", "F_11", "F_sham"))
    assert fork["cells"] == [f00, f01, f10, f11]
    assert f00["resynthesized"] and not f00["effective_intervention"]
    assert f01["priority_changed_order"] and not f10["priority_changed_order"]
    assert f10["has_template"] and not sham["has_template"]
    assert not sham["transferred_priority"] and sham["template_visible"]
    for cell in (f10, sham):
        assert cell["invoked_transfer_program"] and cell["effective_intervention"]
        assert cell["read_template_fields"] is reads
    assert f10["episodes"][0]["calls"] == sham["episodes"][0]["calls"]

    def program_receipts(cell):
        return [(r["kind"], r["code_digest"]) for r in cell["episodes"][0]["receipts"]
                if r["kind"] in {"predicate", "bridge_check", "probe"}]

    assert program_receipts(f10) == program_receipts(sham)
    g00, g01, g10, g11, masked = (cell["G_tau"] for cell in (f00, f01, f10, f11, sham))
    assert fork["delta_package"] == pytest.approx(g10 - g00)
    assert fork["delta_metadata"] == pytest.approx(g10 - masked)
    assert fork["delta_metadata"] == pytest.approx(0.12 if reads else 0)
    assert fork["delta_priority"] == pytest.approx(g11 - g10)
    assert fork["I_TP"] == pytest.approx(g11 - g10 - g01 + g00)


def test_diagonal_fork_marks_inactive_interventions_on_an_empty_snapshot():
    arena = TxRecoveryArena.build_standard_stream(42)
    fork = evaluate_diagonal_snapshot_fork(RHT2DEngine(arena), arena, ["ep_00"])
    assert not any(fork[key] for key in ("has_template", "invoked_transfer_program", "read_template_fields",
                                        "priority_changed_order", "effective_intervention"))
    assert fork["resynthesized"]
    assert fork["delta_package"] == fork["delta_metadata"] == fork["delta_priority"] == fork["I_TP"] == 0


def _cal_proposer(code):
    class Program(ScriptedProposer):
        @staticmethod
        def _programs(revise=False):
            return {**ScriptedProposer._programs(revise), "probe_code": code}
    return Program()


@pytest.mark.parametrize("mode", _ARMS)
def test_zero_control_decode_cannot_certify_by_copying_the_passive_winner(mode):
    code = """def run_probe(replica, ctx):
    from itertools import combinations
    replica.read_channel(ctx["channel_ids"][0])
    candidates = list(combinations(ctx["public"]["available_actions"], ctx["public"]["action_budget"]))
    winner = candidates[ctx["features"]["calibration_key"]]
    return {"decoded": winner, "resolved": True, "calibration": {"ready": False}}
"""
    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(101), mode, _cal_proposer(code))
    row = engine.run_episode("ep_00")
    cert = engine.cal_certificates[row["family_tag"], 1]
    assert row["optimal"] and not row["cal_claimed"]
    assert not row["cal_certified"] and not row["cal_reused"] and not row["cal_helped"]
    assert not cert.ready and cert.status != "READY" and not cert.distinct_controls
    assert row["distinct_controls"] == 0
    assert not cert.validation_receipts and len(cert.measurement_receipts) == 1
    assert engine.ledger.get(cert.measurement_receipts[0]).output["cost"] == pytest.approx(0.04)
    assert "decode_commitment" not in row


@pytest.mark.parametrize("mode", _ARMS)
@pytest.mark.parametrize("report", ["decoded", "best_actions"])
def test_certified_decode_is_sealed_before_replica_verification(mode, report, monkeypatch):
    source = ScriptedProposer._programs()["probe_code"]
    code = source.replace(
        'return {"decoded": order[(signal - cal["offset"]) % count], "resolved": True}',
        'prediction = order[(signal - cal["offset"]) % count]\n'
        '            assert replica.step_batch(prediction).ok\n'
        f'            return {{"{report}": prediction, "resolved": True}}',
    )
    arena = HyperProtoArena.build_standard_stream(101)
    engine = RHT2DEngine(arena, mode, _cal_proposer(code))
    first, second = [engine.run_episode(eid) for eid in ("ep_00", "ep_01")]
    assert all(row["cal_applicable"] and row["control_eligible"] and row["control_acquired"]
               and row["distinct_control_added"] and not row["cal_reused"] for row in (first, second))
    assert not first["cal_certified"] and second["decoder_identified"] and second["cal_certified"]
    candidate, = engine.decoder_candidates.values()
    assert isinstance(candidate, DecoderCandidate) and len(set(candidate.fitted_controls)) == 2
    for rid in candidate.fitted_controls:
        assert engine.ledger.get(rid).kind == "calibration_control"
    replica = arena.open_replica("ep_02")
    step_batch = replica.step_batch
    prediction_receipts = []

    def verify(prediction):
        # Inspect the real ledger while the probe is still running, before returning any utility.
        prediction_receipts.extend(r for r in engine.credit.facts if r.kind == "decode_commitment")
        assert prediction_receipts[-1].output["predicted_action"] == tuple(prediction)
        return step_batch(prediction)

    monkeypatch.setattr(replica, "step_batch", verify)
    hidden = engine.run_episode("ep_02")
    assert hidden["optimal"] and hidden["probe_cost"] == pytest.approx(0.10)
    assert hidden["cal_certified"] and hidden["cal_reused"] and hidden["cal_helped"]
    assert not hidden["control_eligible"] and not hidden["control_acquired"]
    assert len(prediction_receipts) == 1
    commit = DecodeCommitment(**hidden["decode_commitment"])
    assert commit.committed_at > candidate.frozen_at
    assert commit.committed_at == engine.ledger.position(prediction_receipts[0].receipt_id)
    assert commit.committed_at < engine.ledger.position(commit.validation_receipt)
    assert engine.ledger.get(commit.validation_receipt).kind == "decode_verification"
    kinds = [r["kind"] for r in hidden["receipts"]]
    assert kinds.index("read_channel") < kinds.index("decode_commitment") < kinds.index("decode_verification")


@pytest.mark.parametrize("mode", _ARMS)
def test_live_hypothesis_collects_scoped_host_controls_without_a_private_output_schema(mode):
    code = """def run_probe(replica, ctx):
    for channel in ctx["channel_ids"]:
        replica.read_channel(channel)
    return {"resolved": True, "calibration": {"ready": False, "hypothesis": "still fitting"}}
"""
    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(101), mode, _cal_proposer(code))
    for eid in ("ep_00", "ep_01"):
        row = engine.run_episode(eid)
        assert row["control_acquired"] and row["distinct_control_added"] and not row["cal_certified"]
    controls, = engine.control_observations.values()
    assert len(controls) == len({c.winner for c in controls}) == 2
    for sample in controls:
        assert isinstance(sample, ControlObservation)
        assert engine.ledger.get(sample.control_receipt).output["payload"]["winner"] == sample.winner
        for (channel, signal), rid in zip(sample.channel_signals, sample.measurement_receipts, strict=True):
            receipt = engine.ledger.get(rid)
            assert receipt.passed and receipt.kind == "read_channel" and receipt.scope_digest == sample.scope_digest
            assert receipt.output["payload"]["channel_id"] == channel
            assert receipt.output["payload"]["encoded_signal"] == signal


@pytest.mark.parametrize("alter", ["code", "parameters"])
def test_decoder_changes_retain_raw_controls_but_cannot_inherit_ready(alter):
    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(101), "full_no_diag")
    first = engine.run_episode("ep_00")
    method = engine._methods[first["family_tag"]]
    method.programs["probe_code"] += "\n# unrelated edit before fitting"
    method.probe = None
    second = engine.run_episode("ep_01")
    assert second["cal_certified"]
    before = engine.cal_certificates[first["family_tag"], 1]
    key, = engine.control_observations
    samples = list(engine.control_observations[key])
    assert len(samples) == 2
    if alter == "code":
        method.programs["probe_code"] += "\n# changed after certification"
        method.probe = None
    else:
        engine._calibration_contexts[key]["offset"] += 1
    hidden = engine.run_episode("ep_02")
    assert engine.control_observations[key] == samples
    assert not hidden["cal_certified"] and not hidden["cal_reused"] and not hidden["cal_helped"]
    assert "decode_commitment" not in hidden
    after = engine.cal_certificates[first["family_tag"], 1]
    assert before.ready and not after.ready
    assert (before.decoder_digest != after.decoder_digest) == (alter == "code")
    assert (before.parameters_digest != after.parameters_digest) == (alter == "parameters")


@pytest.mark.parametrize("controls", [(), (("a", "b"),), (("a", "b"), ("a", "b"))])
def test_certificate_rejects_insufficient_distinct_controls(controls):
    with pytest.raises(ValueError, match="two distinct"):
        CalCertificate("decoder", 1, tuple("abc"), ("read",), controls, ("validation",), "scope",
                       ready=True, status="READY")


def test_only_measured_signals_candidates_and_frozen_parameters_reach_decoder(monkeypatch):
    calls = []
    decode = SetArenaSemantics.decode

    def isolated(signals, candidates, parameters):
        assert all(isinstance(k, str) and type(v) is int for k, v in signals.items())
        assert isinstance(candidates, tuple) and all(isinstance(a, str) for a in candidates)
        channel, offset = parameters
        assert isinstance(channel, str) and type(offset) is int
        calls.append((signals, candidates, parameters))
        return decode(signals, candidates, parameters)

    monkeypatch.setattr(SetArenaSemantics, "decode", staticmethod(isolated))
    arena = HyperProtoArena.build_standard_stream(101)
    engine = RHT2DEngine(arena, "full_no_diag")
    first, second, target = [engine.run_episode(eid) for eid in ("ep_00", "ep_01", "ep_02")]
    assert target["cal_helped"] and len(calls) == 3
    for row, (signals, candidates, params) in zip((first, second, target), calls, strict=True):
        view = arena.observe_public(row["episode_id"])
        assert candidates == view.available_actions and params == calls[0][2]
        measured = [r["output"]["payload"] for r in row["receipts"] if r["kind"] == "read_channel"]
        assert signals == {p["channel_id"]: p["encoded_signal"] for p in measured}


def test_step_before_read_cannot_be_credited_as_a_prospective_decode():
    code = ScriptedProposer._programs()["probe_code"].replace(
        'signal = replica.read_channel(cal["channel"])',
        'replica.step_batch(order[0])\n            signal = replica.read_channel(cal["channel"])',
    )
    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(101), "full_no_diag", _cal_proposer(code))
    _, visible, target = [engine.run_episode(eid) for eid in ("ep_00", "ep_01", "ep_02")]
    assert visible["cal_certified"] and target["optimal"]
    assert target["probe_cost"] == pytest.approx(0.10) and "decode_commitment" not in target
    assert not target["cal_reused"] and not target["cal_helped"]
