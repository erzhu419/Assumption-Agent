"""Host-side regressions for the Phase 1 review's five counterexamples."""

from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest

from rht_2d import (
    ArtifactHealthRegistry, ArtifactHealthState, ArtifactKey, EvidenceStatus, ExecutionReceipt,
    ExecutionScope, PermissionTier, RHT2DEngine, WithdrawalReceipt, canonical_sha256,
)
from rht_2d.arenas import HyperEpisodeSpec, HyperProtoArena, HyperTask
from rht_2d.credit import compute_paired_advantage, compute_synergy_metrics
from rht_2d.llm import ScriptedProposer
from rht_2d.runner import MODES, _s4_rates, run_multi_seed_suite
from rht_2d.sandbox import SafeCodeSandbox


def run(engine, n):
    return [engine.run_episode(eid) for eid in engine.arena.episode_ids()[:n]]


def receipts(row, kind):
    return [r for r in row["receipts"] if r["kind"] == kind]


def fact(episode, error="none"):
    return ExecutionReceipt("r" + episode, "solve", episode, "input", "digest", error == "none",
                            0.0, 0.0, None, error, error_detail=error if error != "none" else "")


def test_receipt_diagnostics_survive_success_and_preserve_legacy_digest():
    legacy = fact("0")
    assert legacy.sha256 == canonical_sha256(
        {k: v for k, v in vars(legacy).items()
         if k not in {"sha256", "error_detail", "subject_id", "scope_digest"}}, length=32,
    )
    sandbox = SafeCodeSandbox()
    failed, _ = sandbox.execute("def solve(p, f, r): return f['missing']", "solve", {}, {}, {},
                                subject_id="law", scope_digest="scope")
    passed, _ = sandbox.execute("def solve(p, f, r): return ['a']", "solve", {}, {}, {})
    assert passed.passed and passed.error_detail == sandbox.last_error == ""
    assert "missing" in sandbox.ledger.get(failed.receipt_id).error_detail
    assert replace(failed, sha256="", subject_id="unrelated").sha256 != failed.sha256


@pytest.mark.parametrize("error", ["schema_error", "execution_error"])
def test_health_caps_permissions_and_quarantines_only_matching_contract(error):
    health = ArtifactHealthRegistry()
    key = ArtifactKey("solve", "digest")
    scope = ExecutionScope(1, 1, "schema", (3,), "passive")
    assert health.effective_permission(PermissionTier.BOUNDED_TRIAL, key, scope) == PermissionTier.BOUNDED_TRIAL
    assert health.effective_permission(PermissionTier.VALIDATED_PRUNING, key, scope,
                                       PermissionTier.LOCAL_SOLVER_GUIDANCE, PermissionTier.BOUNDED_TRIAL
                                       ) == PermissionTier.BOUNDED_TRIAL
    incident = health.record_failure(key, scope, fact("0", error), phase="decision",
                                     source_slot="registered_law", law_id="old")
    assert incident.scope == scope and incident.artifact_key == key
    assert health.p_health(key, scope) == PermissionTier.RETRIEVE_CANDIDATE
    assert not health.is_admissible(key, scope)
    assert not any(health.expose(key, scope, str(i)) for i in range(1, 9))
    for alternative in (replace(scope, action_shape=(2,)), replace(scope, rep_version=2),
                        replace(scope, protocol_version=2), replace(scope, input_schema_digest="new"),
                        replace(scope, evidence_kind="probed"), replace(scope, bridge_scope="new")):
        assert health.get(key, alternative).state == ArtifactHealthState.HEALTHY
        assert health.p_health(key, alternative) == PermissionTier.VALIDATED_PRUNING
    assert health.is_admissible(replace(key, runtime_version="v2"), scope)
    assert health.is_admissible(replace(key, role="predicate"), scope)
    with pytest.raises(ValueError):
        health.record_failure(key, scope, fact("s", "scientific_mismatch"),
                              phase="decision", source_slot="pending_method")


def test_timeout_backoff_counts_matching_exposures_and_limits_half_open_trial():
    registry = ArtifactHealthRegistry()
    key = ArtifactKey("solve", "digest")
    scope = ExecutionScope(1, 1, "schema", (2,), "passive")
    i = 0
    assert registry.expose(key, scope, str(i))
    for count, delay in enumerate((1, 2, 4, 4), 1):
        registry.record_failure(key, scope, fact(str(i), "timeout"), phase="decision", source_slot="law")
        assert registry.get(key, scope).failure_count == count
        assert not registry.expose(key, scope, str(i))
        for step in range(1, delay + 1):
            i += 1
            registry.expose(key, replace(scope, action_shape=(3,)), str(i))
            assert not registry.is_admissible(key, scope)
            assert registry.expose(key, scope, str(i)) == (step == delay)
        assert registry.get(key, scope).state == ArtifactHealthState.HALF_OPEN
        assert registry.p_health(key, scope) == PermissionTier.BOUNDED_TRIAL
        assert not registry.expose(key, scope, str(i))
    registry.record_success(key, scope, fact(str(i)))
    assert registry.get(key, scope).state == ArtifactHealthState.HEALTHY
    assert registry.get(key, scope).failure_count == 0


BROKEN = "def solve(public,features,probe_results):\n    return features['missing']"


class BrokenSlot(ScriptedProposer):
    def invent_probe_and_predicate(self, bundle):
        return {**super().invent_probe_and_predicate(bundle), "solver_code": BROKEN}


def test_bad_pending_slot_is_evicted_and_repaired_once():
    class Repair(BrokenSlot):
        def propose_hypotheses_and_inquiries(self, bundle):
            if "failed_code" in bundle:
                assert bundle["failed_code"] == BROKEN
                assert bundle["actual_input_schema"] == sorted(bundle["features"])
                assert bundle["solver_errors"][0]["source_slot"] == "pending_method"
            return super().propose_hypotheses_and_inquiries(bundle)

    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(42), "full_no_diag", Repair())
    rows = run(engine, 8)
    first = rows[0]
    digest = canonical_sha256(BROKEN)
    failures = [r for row in rows for r in receipts(row, "solve") if r["code_digest"] == digest]
    assert len(failures) == 1 and failures[0]["error_kind"] == "execution_error"
    assert "missing" in failures[0]["error_detail"]
    assert first["solver_errors"][0]["digest"] == digest
    assert first["dispatch_events"][0]["recovered_by"] == "slot_repair"
    assert first["dispatch_events"][1]["permission"] == PermissionTier.BOUNDED_TRIAL
    assert engine.health.incidents[0].recovered_by == "slot_repair"
    assert "solver_code" not in engine._methods[first["family_tag"]].programs
    assert not first["counterexamples"] and first["optimal"]
    assert sum(row["abstained"] for row in rows) <= 1
    assert sum(row["G_tau"] for row in rows) > 8


def test_broken_digest_cannot_reenter_as_a_repair_or_create_a_nogood():
    class Repeat(BrokenSlot):
        def propose_hypotheses_and_inquiries(self, bundle):
            return {**super().propose_hypotheses_and_inquiries(bundle), "solver_code": BROKEN}

    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(), "horizontal_only", Repeat())
    first, second = run(engine, 2)
    assert first["abstained"] and second["abstained"]
    assert len(receipts(first, "solve")) == 1
    assert first["dispatch_events"][-1]["skipped"] and second["dispatch_events"][-1]["skipped"]
    assert not receipts(second, "solve")
    assert len(engine.health.incidents) == 1
    assert not engine.graph.counterexamples


def test_registered_laws_share_a_shape_failure_without_losing_scientific_support():
    class Pairs(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            programs = super().invent_probe_and_predicate(bundle)
            programs["solver_code"] = programs["solver_code"].replace("return best", "return best[:2]")
            return programs

        def propose_hypotheses_and_inquiries(self, bundle):
            if "solver_errors" in bundle:
                return self._programs(revise=True)
            return super().propose_hypotheses_and_inquiries(bundle)

    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(), "full_no_diag", Pairs())
    first = engine.run_episode("ep_15")
    node = engine.graph.nodes[first["solver_id"]]
    other = deepcopy(node)
    other.node_id, other.claim.claim_id = "other", "other-claim"
    engine.graph.add_node(other)
    repaired = engine.run_episode("ep_17")
    failed, skipped, trial = repaired["dispatch_events"]
    assert failed["error_kind"] == "schema_error" and failed["scope"]["action_shape"] == (3,)
    assert skipped["law_id"] == other.node_id and skipped["skipped"]
    assert trial["source_slot"] == "slot_repair" and repaired["optimal"]
    assert not receipts(repaired, "solve")[0]["passed"]
    assert node.status == other.status == EvidenceStatus.SUPPORTED_IN_SCOPE
    assert not engine.graph.counterexamples


@pytest.mark.parametrize("budget", [10.0, 0.13])
def test_silent_bridge_drift_rechecks_after_production_and_preserves_source(budget):
    tasks = [HyperTask(str(i), frozenset(p), 2) for i, p in enumerate(["ab"] * 3 + ["cd"] * 2)]
    arena = HyperProtoArena([
        HyperEpisodeSpec(str(i), i, "A", tuple("abcdef"), 2, budget if i else 10.0, tasks,
                         [frozenset("ab")] if i == 1 else [], "shared_bus", frozenset(t.task_id for t in tasks))
        for i in range(3)
    ])
    engine = RHT2DEngine(arena, "full_no_diag")
    first, drift = run(engine, 2)
    proof = drift["decision_proof"]
    law, bridge = proof["law_id"], proof["bridge_id"]
    assert first["solver_id"] == law and first["decision_proof"]["bridge_id"] == bridge
    assert not proof["bridge_tested_this_episode"] and proof["replica_predicted_utility"] == 3
    assert drift["utility"] == 1 and drift["max_possible_utility"] == 2
    assert drift["bridge_tested"]
    assert not drift["bridge_episodes_protected"]
    kinds = [r["kind"] for r in drift["receipts"]]
    assert kinds.index("production") < kinds.index("canary")
    assert receipts(drift, "canary")[0]["subject_id"] == bridge
    assert drift["probe_cost"] == pytest.approx(arena.open_replica("1").spent_cost)
    diagnosis, = drift["diagnoses"]
    assert engine.graph.nodes[law].status == EvidenceStatus.SUPPORTED_IN_SCOPE
    assert ("A", "shared_bus") not in engine._bridges
    if budget < 0.15:
        assert diagnosis["classification"] == "unresolved" and not drift["counterexamples"]
        assert drift["bridge_consistent"] is None and not drift["bridge_negative_hit"]
        return
    assert drift["bridge_negative_hit"] and drift["bridge_consistent"] is False
    assert diagnosis["classification"] == "bridge_mismatch"
    assert diagnosis["posterior"][bridge] > diagnosis["posterior"][law]
    assert engine.graph.nodes[bridge].status == EvidenceStatus.SUSPENDED
    assert drift["counterexamples"][0]["conflict_assumptions"] == [bridge]
    restored = engine.run_episode("2")
    assert restored["bridge_tested"] and restored["bridge_consistent"] and restored["optimal"]
    assert restored["solver_id"] == law and restored["decision_proof"]["bridge_id"] != bridge


def test_probe_cannot_self_certify_without_reading_a_channel():
    class Unverified(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            code = """def run_probe(replica, context):
    return {'resolved': True, 'calibration': {'ready': True, 'host_certified': True, 'status': 'READY'},
            'best_actions': context['public']['available_actions'][:2]}"""
            return {**super().invent_probe_and_predicate(bundle), "probe_code": code}

    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(), "full_no_diag", Unverified())
    for row in run(engine, 3):
        history = engine.arena.open_replica(row["episode_id"]).inspect_state()["history"]
        assert not any(r["method"] == "read_channel" for r in history)
        assert row["cal_claimed"] and not row["cal_certified"] and not row["cal_reused"]
        assert row["calibration"]["ready"] is row["calibration"]["host_certified"] is False
        assert row["calibration"]["status"] == "WAITING"
        assert receipts(row, "probe")[0]["output"]["calibration"]["ready"] is False
    assert not engine.cal_certificates["fam_alpha", 1].measurement_receipts
    assert row["regret"] is None and row["rho_bound"] is None
    assert row["bridge_tested"] and row["bridge_consistent"]
    posterior = row["diagnoses"][0]["posterior"]
    assert posterior[row["solver_id"]] > posterior[row["decision_proof"]["bridge_id"]]


def test_paid_controls_without_progress_go_dormant_but_the_probe_remains_available():
    class Stalled(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            code = """def run_probe(replica, context):
    if context['features'].get('complete'):
        replica.read_channel(context['channel_ids'][0])
        return {'calibration': {'ready': False}, 'resolved': True}
    batch = context['public']['available_actions'][:2]
    value = replica.step_batch(batch).payload['utility']
    return {'observations': [{'actions': batch, 'utility': value}], 'resolved': True}"""
            return {**super().invent_probe_and_predicate(bundle), "probe_code": code}

    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(), "full_no_diag", Stalled())
    first, second = run(engine, 2)
    assert first["calibration"]["status"] == "WAITING"
    cert = engine.cal_certificates["fam_alpha", 1]
    assert not cert.ready and cert.status == second["calibration"]["status"] == "DORMANT"
    assert len(cert.measurement_receipts) == 2 and not cert.distinct_controls
    assert all(engine.ledger.get(rid).kind == "read_channel" for rid in cert.measurement_receipts)
    visible = engine.run_episode("ep_12")
    assert visible["probe_cost"] == 0 and not receipts(visible, "probe")
    hidden = engine.run_episode("ep_02")
    assert receipts(hidden, "probe") and hidden["probe_cost"] >= 0.06


@pytest.fixture(scope="module")
def full():
    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(42), "full")
    return engine, run(engine, 20)


def test_controls_decode_and_certificate_reuse_are_host_verified(full):
    engine, rows = full
    assert not rows[0]["cal_certified"]
    assert rows[1]["cal_claimed"] and rows[1]["cal_certified"] and not rows[1]["cal_reused"]
    assert rows[2]["cal_reused"] and rows[2]["cal_helped"] and rows[2]["optimal"]
    assert not rows[15]["cal_certified"] and rows[16]["cal_certified"]
    alpha = engine.cal_certificates["fam_alpha", 1]
    beta = engine.cal_certificates["fam_beta", 1]
    assert alpha.valid_scope != beta.valid_scope
    for cert in (alpha, beta):
        assert cert.ready and len(set(cert.distinct_controls)) == 2
        assert len(cert.measurement_receipts) == 7
        assert all(engine.ledger.get(r).kind == "read_channel" for r in cert.measurement_receipts)
        assert all(engine.ledger.get(r).passed for r in cert.validation_receipts)
    assert receipts(rows[2], "production")[0]["receipt_id"] in alpha.validation_receipts


def test_cached_certificate_does_not_certify_a_zero_read_probe():
    class NoDecodeRead(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            programs = super().invent_probe_and_predicate(bundle)
            programs["probe_code"] = programs["probe_code"].replace(
                'signal = replica.read_channel(cal["channel"]).payload["encoded_signal"]', "signal = 9")
            return programs

    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(), "full_no_diag", NoDecodeRead())
    _, control, hidden = run(engine, 3)
    assert control["cal_certified"] and receipts(hidden, "probe")[0]["cost"] == 0
    assert not hidden["cal_certified"] and not hidden["cal_reused"] and not hidden["cal_helped"]
    assert hidden["calibration"]["ready"] is False


def test_one_correct_prediction_without_fitted_controls_cannot_validate_a_decoder():
    class Decode(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            code = """def run_probe(replica, context):
    signal = replica.read_channel(context['channel_ids'][1]).payload['encoded_signal']
    actions = context['public']['available_actions']
    return {'decoded': [actions[0], actions[signal - 4]], 'resolved': True,
            'calibration': {'ready': True}}"""
            return {**super().invent_probe_and_predicate(bundle), "probe_code": code}

    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(), "full_no_diag", Decode())
    row = engine.run_episode("ep_00")
    assert row["cal_claimed"] and not receipts(row, "probe")[0]["output"]["calibration"]["ready"]
    cert = engine.cal_certificates["fam_alpha", 1]
    assert row["optimal"] and not cert.distinct_controls
    assert not cert.ready and cert.status != "READY" and not row["cal_certified"]
    assert not cert.validation_receipts
    assert len(cert.measurement_receipts) == 1
    assert not row["cal_reused"]


def test_only_actual_canaries_count_as_negative_hits(full):
    _, rows = full
    assert [r["bridge_tested"] for r in rows[9:12]] == [True, False, False]
    assert [r["bridge_negative_hit"] for r in rows[9:12]] == [True, False, False]
    assert [r["bridge_episodes_protected"] for r in rows[9:12]] == [False, True, True]
    assert all(r["bridge_consistent"] is False for r in rows[9:12])


def test_four_way_receipts_bind_roles_and_targets(full):
    engine, rows = full
    verify = engine.graph.proof.verify_withdrawal
    target = rows[8]["solver_id"]

    def rid(i, kind):
        return receipts(rows[i], kind)[0]["receipt_id"]

    forged = WithdrawalReceipt("review", target, rid(0, "predicate"), rid(1, "predicate"),
                               rid(5, "production"), rid(2, "predicate"))
    assert rows[5]["solver_id"] != target
    assert not verify(forged)
    law = WithdrawalReceipt(**rows[5]["withdrawals"][0])
    bridge = WithdrawalReceipt(**rows[9]["withdrawals"][0])
    assert verify(law) and law.withdrawal_kind == "law_replacement"
    assert verify(bridge) and bridge.withdrawal_kind == "bridge_isolation"
    for ticket in (law, bridge):
        assert ticket.evidence_refs["fail"]["subject_id"] == ticket.target_node_id
        for role, ref in ticket.evidence_refs.items():
            assert ref["receipt_id"] == getattr(ticket, "rho_" + role)
            assert ref["subject_id"] and ref["scope"]
    assert not verify(replace(law, ticket_id="other-law", target_node_id=target))
    for role in ("rho_prior", "rho_pres", "rho_new"):
        assert not verify(replace(law, ticket_id="wrong-role", **{role: rid(0, "predicate")}))
    assert not verify(replace(law, ticket_id="other-prior", rho_prior=rid(8, "production")))
    assert not verify(replace(law, ticket_id="wrong-order", rho_pres=law.rho_new, rho_new=law.rho_pres))
    assert not verify(replace(bridge, ticket_id="wrong-bridge", target_node_id=rows[0]["decision_proof"]["bridge_id"]))
    assert not verify(replace(bridge, ticket_id="wrong-kind", rho_prior=rid(0, "predicate")))


def test_same_action_paired_credit_and_unverified_regret(full):
    engine, rows = full
    trial, mismatch, same = rows[0], rows[5], rows[17]
    assert trial["solver_disagreement"] is trial["rho_bound"] is trial["regret"] is None
    assert mismatch["utility"] < mismatch["max_possible_utility"]
    assert mismatch["regret"] is mismatch["rho_bound"] is None
    assert rows[12]["solver_disagreement"] == 0.0
    assert same["actions"] == same["baseline_action"]
    assert same["llm_cost"] == same["probe_cost"] == 0.0
    assert same["baseline_true_utility"] == same["utility"] == 9.0
    assert same["historical_estimate"] == pytest.approx(2.8)
    assert same["prediction_residual"] == pytest.approx(6.2)
    assert same["D_tau"] == same["D_tau_pair"] == engine.credit.settlements[17].advantage == 0.0
    assert compute_paired_advantage(9, 2, 8, 0.5) == -0.5


@pytest.mark.parametrize("unavailable", [True, False])
def test_alternate_baseline_scored_only_after_commit(unavailable):
    class FrozenAlternate(RHT2DEngine):
        def _freeze(self, w, actions=(), law_id=None):
            super()._freeze(w, ["a5", "a6"], law_id)

    arena = HyperProtoArena.build_standard_stream()
    engine = FrozenAlternate(arena, "flat_base")
    evaluate = arena.evaluate_solver_replay

    def score(*args):
        assert commit.call_count == 1
        if unavailable:
            raise ValueError("no score")
        return evaluate(*args)

    with patch.object(arena, "execute_production", wraps=arena.execute_production) as commit, \
            patch.object(arena, "evaluate_solver_replay", side_effect=score) as replay:
        row = engine.run_episode("ep_00")
    assert row["baseline_action"] != row["actions"] and replay.call_count == 1
    assert row["baseline_true_utility"] == (0.0 if unavailable else 1.0)
    assert row["D_tau_pair"] == pytest.approx(row["G_tau"] - row["baseline_true_utility"])


def test_suite_reports_local_interaction_cost_savings_and_clean_returns(monkeypatch):
    assert compute_synergy_metrics(2, 5, 6, 12, f11_local=11)["I_local"] == 2
    assert _s4_rates([dict(optimal=opt, llm_calls=calls, probe_cost=cost) for opt, calls, cost in
                      [(True, 0, 0), (True, 0, 1), (True, 1, 0), (False, 0, 0)]]) == {"R0": 0.5, "R00": 0.25}

    # Only trusted scripted code is run in-process for this report test.
    from rht_2d import sandbox

    def scripted(code, name, args, timeout):
        return "none", sandbox._invoke(code, name, args), ""

    monkeypatch.setattr(sandbox, "_pure_call", scripted)
    result = run_multi_seed_suite(MODES, [42, 43], ScriptedProposer, None)
    for report in result["per_seed"].values():
        scores = report["synergy"]
        assert scores["C_S5"] == scores["kappa_S5"]
        assert scores["I_local"] + scores["delta_D"] == pytest.approx(scores["I_VH"])
        assert scores["I_U"] + scores["I_cost_savings"] == pytest.approx(scores["I_VH"])
        for arm in ("full", "full_no_diag"):
            run = report["arms"][arm]
            assert [row["llm_calls"] for row in run["episodes"][9:12]] == [0, 0, 0]
            assert run["phases"]["S4"]["R00"] == run["summary"]["R0"] == 1.0
    aggregate = result["aggregate"]
    assert aggregate["synergy"]["I_VH"] == pytest.approx({"mean": 6.95, "std": 0.85})
    assert aggregate["S4"]["full"]["R00"] == {"mean": 1.0, "std": 0.0}
    assert aggregate["synergy_components"]["I_U"]["mean"] == pytest.approx(0)
    assert aggregate["synergy_components"]["I_cost_savings"]["mean"] == pytest.approx(6.95)
