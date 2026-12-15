"""Batch 001 incident reproductions on real metered replicas, without live model calls."""

from dataclasses import replace
from functools import partial
from hashlib import sha256
import json
import subprocess
from unittest.mock import patch

import pytest

from rht_2d import ArtifactHealthState, ArtifactKey, EvidenceStatus, RHT2DEngine, WithdrawalReceipt
from rht_2d.arenas import HyperEpisodeSpec, HyperProtoArena, HyperTask, StatefulServiceArena, TxRecoveryArena
from rht_2d.arenas.tx_recovery import TxEpisodeSpec
from rht_2d.contracts import GuardClause, canonical_sha256
from rht_2d.fork_eval import evaluate_kappa_reg_fork
from rht_2d.llm import CodexCLIProposer, ScriptedProposer
from rht_2d.runner import run_episode_stream
from rht_2d.sandbox import SafeCodeSandbox


def receipts(row, kind):
    return [r for r in row["receipts"] if r["kind"] == kind]


def test_p0_1_tx_101_bridge_failure_leaves_a_candidate_but_cannot_lock_out_paid_trials():
    class Investigate(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            programs = super().invent_probe_and_predicate(bundle)
            programs["predicate_code"] = programs["predicate_code"].replace(
                '"complete": state is not None and not rebind', '"complete": False')
            return programs

        def propose_horizontal_revision(self, bundle):
            if "refinement_reason" in bundle:
                return {}
            return super().propose_horizontal_revision(bundle)

    engine = RHT2DEngine(TxRecoveryArena.build_standard_stream(101), "full", Investigate())
    first = engine.run_episode("ep_00")
    # Limit the first law to its observed length. The drift will now affect
    # a fresh candidate relying on an already grounded control.
    prior = engine.graph.nodes[first["solver_id"]]
    prior.guard.clauses.append(GuardClause("log_length", "==", 2))
    drift = engine.run_episode("ep_10")
    candidate = engine.graph.nodes[drift["solver_id"]]
    assert drift["bridge_negative_hit"] and candidate.status == EvidenceStatus.CANDIDATE
    assert engine.run_episode("ep_11")["passed"]
    returns = [engine.run_episode(f"ep_{i}") for i in range(12, 15)]
    assert all(r["probe_cost"] > 0 and receipts(r, "probe") for r in returns)
    assert all(r["optimal"] and receipts(r, "solve") and not r["abstained"] for r in returns)
    assert returns[0]["dispatch_events"][0]["source_slot"] == "proposed_trial"
    assert all(r.get("blocked") != "candidate" and r["solver_id"] != candidate.node_id for r in returns)
    assert candidate.status == EvidenceStatus.CANDIDATE


def set_stream(count=3):
    tasks = [HyperTask(str(i), frozenset("ab"), 2) for i in range(2)]
    return HyperProtoArena([HyperEpisodeSpec(str(i), i, "surface", tuple("abcd"), 2, 10.0, tasks)
                            for i in range(count)])


class Bundle:
    """A complete live-shaped bundle with no implicit second invention."""

    def __init__(self, **overrides):
        self.programs = {
            "predicate_code": "def extract_features(p): return {'complete': True}",
            "probe_code": "def run_probe(r, c): return {'resolved': True}",
            "solver_code": "def solve(p, f, r): return p['available_actions'][:2]",
            "bridge_code": "def check_bridge(r, payload): return payload['bridge_consistent']",
            **overrides,
        }

    def propose_hypotheses_and_inquiries(self, bundle):
        return self.programs.copy()

    def invent_probe_and_predicate(self, bundle):
        return self.programs.copy()

    def propose_horizontal_revision(self, bundle):
        return {}


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
@pytest.mark.parametrize("role,code,error", [
    ("probe", "def run_probe(r, c): return missing_name", "execution_error"),
    ("predicate", "def extract_features(p): return None", "schema_error"),
])
def test_p0_2_quarantine_across_repeated_proposals_and_archive_retrieval(mode, role, code, error):
    # The first row succeeds passively despite a broken probe, making the
    # broken bundle highly ranked by Flat on all six later retrievals.
    programs = {"predicate_code": "def extract_features(p): return {'complete': False}", role + "_code": code}
    engine = RHT2DEngine(set_stream(7), mode, Bundle(**programs))
    rows = [engine.run_episode(eid) for eid in engine.arena.episode_ids()]
    key = ArtifactKey(role, canonical_sha256(code))
    attempts = [r for row in rows for r in receipts(row, role) if r["code_digest"] == key.code_digest]
    assert len(attempts) == 1 and attempts[0]["error_kind"] == error
    incident, = [i for i in engine.health.incidents if i.artifact_key == key]
    assert engine.health.get(key, incident.scope).state == ArtifactHealthState.OPEN
    assert incident.receipt_id == attempts[0]["receipt_id"]
    if role == "probe":
        assert all(row["optimal"] for row in rows)
        assert "NameError" in incident.error_detail
        if mode == "flat_strong":
            assert all(row["archive_hit"] for row in rows[1:])
            assert all(not receipts(row, "probe") for row in rows[1:])


def test_p0_2_predicate_replay_uses_the_live_quarantine():
    engine = RHT2DEngine(set_stream(), "full_no_diag", Bundle())
    engine.run_episode("0")
    bad = "def extract_features(p): return missing"
    # Re-extraction sees the same public interface, under a different slot.
    with patch.object(engine, "_features", wraps=engine._features) as features:
        original = engine._decide

        def staged(window):
            assert engine._reextract(window, bad, engine._cases) is None
            assert engine._observe(window, bad, "predicate", window.public) is None
            original(window)

        with patch.object(engine, "_decide", staged):
            row = engine.run_episode("1")
        assert features.call_count == 1
    assert row["optimal"] and len(receipts(row, "predicate")) == 2
    incident, = engine.health.incidents
    assert incident.phase == "replay" and incident.artifact_key.role == "predicate"


def test_p0_3_bridge_isolation_binds_receipt_roles_without_evidence_refs():
    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(42), "full")
    ids = engine.arena.episode_ids()
    source, isolated = (engine.run_episode(ids[i]) for i in (0, 9))
    original = WithdrawalReceipt(**isolated["withdrawals"][0])
    assert original.withdrawal_kind == "bridge_isolation"
    # Use a new ID so duplicate-ticket protection cannot mask a verifier bug.
    ticket = replace(original, ticket_id="independent-verification", evidence_refs={})
    verify = engine.graph.proof.verify_withdrawal
    assert verify(ticket)

    def success(row, kind):
        return next(r["receipt_id"] for r in row["receipts"] if r["kind"] == kind and r["passed"])

    for role, row in (("rho_prior", source), ("rho_pres", source), ("rho_new", isolated)):
        forged = replace(ticket, **{role: success(row, "predicate")})
        assert not verify(forged)
        assert not verify(replace(forged, withdrawal_kind="law_replacement"))
    assert not verify(replace(ticket, rho_pres=success(source, "predicate"),
                              rho_new=success(isolated, "predicate")))
    assert not verify(replace(ticket, rho_prior=success(source, "production")))
    assert not verify(replace(ticket, rho_new=success(source, "production")))
    assert not verify(replace(ticket, target_node_id=source["decision_proof"]["bridge_id"]))

    # A later win on the very same deployment does not repair the failed sample.
    later = engine.run_episode("ep_10")
    recovery = receipts(later, "production")[0]
    assert recovery["passed"] and recovery["scope_digest"] == engine.ledger.get(ticket.rho_fail).scope_digest
    assert not verify(replace(ticket, rho_new=recovery["receipt_id"]))


def test_p0_3_legal_solve_with_zero_production_utility_cannot_prove_recovery():
    class LosingFallback(ScriptedProposer):
        def propose_horizontal_revision(self, bundle):
            return {"solver_code": "def solve(p, f, r): return p['available_actions'][:2]"}

    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(42), "full", LosingFallback())
    source, failed = [engine.run_episode(eid) for eid in ("ep_00", "ep_09")]
    canary, = receipts(failed, "canary")
    solve, = receipts(failed, "solve")
    production, = receipts(failed, "production")
    assert failed["bridge_negative_hit"] and solve["passed"] and solve["output"] == failed["actions"]
    assert production["utility"] == 0 and not production["passed"]
    ticket = WithdrawalReceipt(
        "unscored-recovery", canary["subject_id"], receipts(source, "bridge_check")[0]["receipt_id"],
        receipts(source, "production")[0]["receipt_id"], canary["receipt_id"], solve["receipt_id"],
        withdrawal_kind="bridge_isolation",
    )
    assert not engine.graph.proof.verify_withdrawal(ticket)
    assert not engine.graph.proof.verify_withdrawal(replace(ticket, withdrawal_kind="law_replacement"))


def test_p0_3_preservation_must_be_distinct_from_the_failed_episode_even_with_matching_scope():
    class AlwaysTrust(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            return {**super().invent_probe_and_predicate(bundle),
                    "bridge_code": "def check_bridge(r, payload): return True"}

    engine = RHT2DEngine(TxRecoveryArena.build_standard_stream(101), "full", AlwaysTrust())
    source, drift = [engine.run_episode(eid) for eid in ("ep_00", "ep_11")]
    prior, = receipts(source, "bridge_check")
    canary, = receipts(drift, "canary")
    check, = receipts(drift, "bridge_check")
    assert prior["scope_digest"] == check["scope_digest"]
    assert check["passed"] and not canary["passed"] and drift["passed"]
    ticket = WithdrawalReceipt(
        "same-episode", canary["subject_id"], prior["receipt_id"], check["receipt_id"],
        canary["receipt_id"], receipts(drift, "production")[0]["receipt_id"], withdrawal_kind="bridge_isolation",
    )
    assert not engine.graph.proof.verify_withdrawal(ticket)
    assert engine.graph.proof.verify_withdrawal(
        replace(ticket, rho_pres=receipts(source, "production")[0]["receipt_id"]))


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
def test_p0_4_identical_signals_do_not_validate_a_decoder(mode):
    class ConstantChannel(ScriptedProposer):
        @staticmethod
        def _programs(revise=False):
            code = """def run_probe(replica, context):
    value = replica.read_channel(context["channel_ids"][0]).payload["encoded_signal"]
    return {"calibration": {"signal": value, "ready": True}, "resolved": True}
"""
            return {**ScriptedProposer._programs(revise), "probe_code": code}

    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(42), mode, ConstantChannel())
    rows = [engine.run_episode(eid) for eid in ("ep_00", "ep_01")]
    assert [r["calibration"]["signal"] for r in rows] == [12, 12]
    assert all(r["cal_claimed"] and not r["cal_certified"] and not r["calibration"]["ready"] for r in rows)
    cert = engine.cal_certificates["fam_alpha", 1]
    assert len(cert.distinct_controls) == len(cert.measurement_receipts) == 2
    assert not cert.ready and cert.status != "READY" and not cert.validation_receipts


def test_p0_4_observed_winner_is_not_a_held_out_prediction():
    class PostHoc(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            code = """def run_probe(replica, context):
    replica.read_channel(context["channel_ids"][0])
    observed = replica.step_batch(["a0", "a3"]).payload
    return {"decoded": observed["selected_actions"], "resolved": True, "calibration": {"ready": True}}
"""
            return {**super().invent_probe_and_predicate(bundle), "probe_code": code}

    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(42), "full_no_diag", PostHoc())
    row = engine.run_episode("ep_00")
    assert row["optimal"] and row["actions"] == ["a0", "a3"]
    cert = engine.cal_certificates["fam_alpha", 1]
    assert cert.measurement_receipts and not cert.validation_receipts and not cert.ready


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
@pytest.mark.parametrize("report_signal", [True, False])
def test_p0_4_repeated_signal_and_passive_decision_are_not_a_decoder(mode, report_signal):
    class CopyPassive(ScriptedProposer):
        @staticmethod
        def _programs(revise=False):
            code = """def run_probe(replica, context):
    signal = replica.read_channel(context["channel_ids"][0]).payload["encoded_signal"]
    out = {"resolved": True, "calibration": {"signal": signal, "ready": True}}
    if context["passive_decision"]:
        out["decoded"] = context["passive_decision"]
    return out
"""
            if not report_signal:
                # Omit the calibration sample to try the independent validation path.
                code = code.replace('"signal": signal, ', '')
            return {**ScriptedProposer._programs(revise), "probe_code": code}

    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(42), mode, CopyPassive())
    rows = [engine.run_episode(eid) for eid in ("ep_00", "ep_01")]
    assert all(row["optimal"] and row["cal_claimed"] for row in rows)
    assert [receipts(row, "read_channel")[0]["output"]["payload"]["encoded_signal"] for row in rows] == [12, 12]
    second = rows[1]
    assert receipts(second, "probe")[0]["output"]["decoded"] == second["baseline_action"]
    assert second["baseline_action"] == second["actions"] == ["a0", "a4"]
    cert = engine.cal_certificates["fam_alpha", 1]
    assert len(cert.measurement_receipts) == 2
    assert len(cert.distinct_controls) == (2 if report_signal else 0)
    assert not cert.ready and not cert.validation_receipts and not second["cal_certified"]


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
def test_p0_4_bridge_measurement_cannot_be_copied_as_a_held_out_prediction(mode):
    class CopyBridge(ScriptedProposer):
        @staticmethod
        def _programs(revise=False):
            bridge = """def check_bridge(replica, payload):
    replica.step_batch(["a0", "a3"])
    return payload["bridge_consistent"]
"""
            probe = """def run_probe(replica, context):
    observed = replica.inspect_state()["history"][-1]["payload"]
    replica.read_channel(context["channel_ids"][0])
    return {"decoded": observed["selected_actions"], "calibration": {"ready": True}, "resolved": True}
"""
            return {**ScriptedProposer._programs(revise), "bridge_code": bridge, "probe_code": probe}

    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(42), mode, CopyBridge())
    row = engine.run_episode("ep_00")
    probe, = receipts(row, "probe")
    assert row["optimal"] and row["actions"] == probe["output"]["decoded"] == ["a0", "a3"]
    assert probe["cost"] == pytest.approx(0.04)
    assert row["probe_cost"] == pytest.approx(0.09 + 0.06 + 0.04)
    cert = engine.cal_certificates["fam_alpha", 1]
    assert len(cert.measurement_receipts) == 1 and not cert.validation_receipts
    assert not cert.ready and not row["cal_certified"]


@pytest.mark.parametrize("arena_cls", [HyperProtoArena, StatefulServiceArena])
def test_p0_4_real_scripted_decoder_varies_on_verified_controls(arena_cls):
    engine = RHT2DEngine(arena_cls.build_standard_stream(42), "full_no_diag")
    first, second = [engine.run_episode(eid) for eid in ("ep_00", "ep_01")]
    assert not first["cal_certified"] and second["cal_certified"]
    channel = second["calibration"]["channel"]
    readings = [receipt["output"]["payload"]["encoded_signal"]
                for row in (first, second) for receipt in row["receipts"]
                if receipt["kind"] == "read_channel" and receipt["output"]["payload"]["channel_id"] == channel]
    assert len(set(readings)) == 2


@pytest.mark.parametrize("rank", [None, 1])
def test_flat_cached_solver_gets_calibration_before_its_first_dispatch(rank):
    programs = Bundle(
        predicate_code=f"def extract_features(p): return {{'complete': True, 'calibration_key': {rank}}}",
        probe_code="""def run_probe(replica, context):
    signal = replica.read_channel(context["channel_ids"][0]).payload["encoded_signal"]
    return {"resolved": True, "calibration": {"signal": signal, "pair": ["a", "b"]}}
""",
        solver_code="def solve(p, f, r): return r['calibration']['pair']",
    )
    engine = RHT2DEngine(set_stream(), "flat_strong", programs)
    assert engine.run_episode("0")["optimal"]
    cached = engine.run_episode("1")
    assert cached["archive_hit"] and cached["llm_calls"] == 0
    # The control has rank zero. Neither a missing nor a wrong prediction is a safe baseline.
    assert cached["baseline_action"] == []
    assert cached["utility"] == 2 and cached["probe_cost"] == pytest.approx(0.04)
    assert [r["kind"] for r in cached["receipts"] if r["kind"] in ("probe", "solve")] == ["probe", "solve"]
    dispatch, = cached["dispatch_events"]
    assert dispatch["scope"]["evidence_kind"] == "probed" and dispatch["committed"]
    assert not engine.health.incidents


def test_flat_passive_failure_does_not_quarantine_same_solver_with_target_observations():
    proposer = Bundle(
        bridge_code="def check_bridge(r, p): return p['replica_commit'] == p['production_commit']",
        probe_code="def run_probe(r, c): return {'resolved': r.step_batch(list('BAC')).ok}",
        solver_code="def solve(p, f, r): return r['observations'][0]['actions']",
    )
    arena = TxRecoveryArena([TxEpisodeSpec("visible", 0, "tx", 1, 1)])
    engine = RHT2DEngine(arena, "flat_strong", proposer)
    row = engine.run_episode("visible")
    passive, probed = row["dispatch_events"]
    assert passive["digest"] == probed["digest"]
    assert passive["scope"]["evidence_kind"] == "passive" and "KeyError" in passive["error_detail"]
    assert probed["scope"]["evidence_kind"] == "probed" and probed["committed"]
    assert row["optimal"] and row["actions"] == list("BAC")
    incident, = engine.health.incidents
    assert engine.health.get(incident.artifact_key, incident.scope).state == ArtifactHealthState.OPEN


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
def test_p0_5_optional_calibration_without_a_metered_call_keeps_cached_baseline(mode):
    proposer = Bundle(probe_code="""def run_probe(r, c):
    if not c["features"]["complete"]:
        r.read_channel(c["channel_ids"][0])
    return {"resolved": True}
""")
    engine = RHT2DEngine(set_stream(), mode, proposer)
    assert engine.run_episode("0")["optimal"]
    cached = engine.run_episode("1")
    assert receipts(cached, "probe")[0]["cost"] == 0
    assert cached["llm_calls"] == cached["probe_cost"] == 0
    assert cached["baseline_action"] == cached["actions"] == ["a", "b"]
    assert cached["D_tau_pair"] == 0


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
def test_p0_5_zero_budget_optional_read_cannot_displace_the_cached_baseline(mode):
    samples = set_stream(2).stream_summary(include_audit=True).audit_metadata
    arena = HyperProtoArena([samples["0"], replace(samples["1"], probe_budget=0)])
    proposer = Bundle(probe_code="""def run_probe(r, c):
    r.read_channel(c["channel_ids"][0])
    return {"resolved": True}
""")
    engine = RHT2DEngine(arena, mode, proposer)
    assert engine.run_episode("0")["optimal"]
    cached = engine.run_episode("1")
    assert not receipts(cached, "probe") and cached["optimal"]
    assert cached["baseline_action"] == cached["actions"]
    assert cached["llm_calls"] == cached["probe_cost"] == cached["D_tau_pair"] == 0


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
@pytest.mark.parametrize("budget", [0.11, 10.0])
def test_p0_5_erased_tx_freezes_before_the_only_target_trial(mode, budget):
    arena = TxRecoveryArena([TxEpisodeSpec(str(i), i, "tx", 1, 1, checkpoint_erased=True,
                                           probe_budget=budget) for i in range(2)])
    engine = RHT2DEngine(arena, mode)
    first, second = [engine.run_episode(eid) for eid in arena.episode_ids()]
    assert first["bridge_tested"] == (budget == 10.0)
    assert second["actions"] == list("BAC") and second["utility"] == 1
    assert second["llm_calls"] == 0 and second["probe_cost"] == pytest.approx(0.09)
    assert second["baseline_action"] == [] and second["baseline_true_utility"] == 0
    assert second["D_tau"] == second["D_tau_pair"] == 0.91


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
@pytest.mark.parametrize("budget", [0.11, 10.0])
def test_p0_5_erased_tx_free_trial_freezes_the_cached_action(mode, budget):
    programs = Bundle(
        predicate_code="def extract_features(p): return {'complete': False}",
        bridge_code="def check_bridge(r, p): return p['replica_commit'] == p['production_commit']",
        solver_code="def solve(p, f, r): return list('BAC')",
    )
    arena = TxRecoveryArena([TxEpisodeSpec(str(i), i, "tx", 1, 1, checkpoint_erased=True,
                                           probe_budget=budget) for i in range(2)])
    engine = RHT2DEngine(arena, mode, programs)
    assert engine.run_episode("0")["optimal"]
    cached = engine.run_episode("1")
    assert receipts(cached, "probe")[0]["cost"] == 0
    assert cached["actions"] == cached["baseline_action"] == list("BAC")
    assert cached["utility"] == 1 and cached["llm_calls"] == cached["probe_cost"] == 0
    assert cached["D_tau"] == cached["D_tau_pair"] == 0


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
def test_p0_5_cached_visible_tx_freezes_the_zero_cost_action(mode):
    arena = TxRecoveryArena([TxEpisodeSpec(str(i), i, "tx", 1, 1) for i in range(2)])
    engine = RHT2DEngine(arena, mode)
    assert engine.run_episode("0")["optimal"]
    cached = engine.run_episode("1")
    assert cached["actions"] == cached["baseline_action"] == list("BAC")
    assert cached["llm_calls"] == cached["probe_cost"] == cached["D_tau_pair"] == 0
    assert cached["dispatch_events"][0]["scope"]["evidence_kind"] == "passive"


def test_p0_5_same_cached_passive_action_has_zero_paired_credit_in_both_arms():
    actions = []
    for mode in ("flat_strong", "full_no_diag"):
        engine = RHT2DEngine(set_stream(), mode, Bundle())
        first, cached = [engine.run_episode(eid) for eid in ("0", "1")]
        assert first["baseline_action"] == []
        assert cached["optimal"] and cached["utility"] == 2
        assert cached["llm_calls"] == cached["probe_cost"] == 0
        assert cached["baseline_action"] == cached["actions"]
        assert cached["D_tau"] == cached["D_tau_pair"] == 0.0
        assert len(receipts(cached, "solve")) == 1
        actions.append(cached["actions"])
    assert actions[0] == actions[1]


def test_p0_6_fallback_trial_receives_bounded_solver_repair():
    broken = "def solve(p, f, r): return p['available_actions'].get('missing')"
    repairs = []

    class Repair(ScriptedProposer):
        def propose_horizontal_revision(self, bundle):
            return {"solver_code": broken}

        def propose_hypotheses_and_inquiries(self, bundle):
            if bundle.get("failed_code"):
                repairs.append(bundle)
                return self._programs(revise=True)
            return super().propose_hypotheses_and_inquiries(bundle)

    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(104), "full_no_diag", Repair())
    assert engine.run_episode("ep_00")["passed"]
    row = engine.run_episode("ep_09")
    failed, repaired = [e for e in row["dispatch_events"] if e["phase"] == "decision"]
    assert failed["source_slot"] == "fallback_trial" and failed["recovered_by"] == "slot_repair"
    assert repaired["source_slot"] == "slot_repair" and repaired["committed"]
    assert row["optimal"] and row["bridge_consistent"] is False
    assert row["calls"] == ["propose_horizontal_revision", "propose_hypotheses_and_inquiries"]
    repair, = repairs
    assert repair["failed_code"] == broken and "AttributeError" in repair["solver_errors"][0]["error"]
    assert repair["actual_input_schema"] == sorted(repair["features"])
    assert repair["observations"]["bridge_consistent"] is False


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
@pytest.mark.parametrize("last_repair_valid", [True, False])
def test_p0_6_hyper_104_ep09_allows_exactly_two_solver_repairs(mode, last_repair_valid):
    broken = "def solve(p, f, r): return p['available_actions'].get('missing')"
    first_repair = "def solve(p, f, r): return undefined_name"
    requests = []

    class Repair(ScriptedProposer):
        def propose_horizontal_revision(self, bundle):
            return {"solver_code": broken}

        def propose_hypotheses_and_inquiries(self, bundle):
            if "solver_errors" in bundle:
                requests.append(bundle["failed_code"])
                if len(requests) == 1:
                    return {"solver_code": first_repair}
                if not last_repair_valid:
                    return {"solver_code": "def solve(p, f, r): return 1 / 0"}
                return self._programs(revise=True)
            programs = super().propose_hypotheses_and_inquiries(bundle)
            if bundle["public"]["episode_id"] == "ep_09":
                programs["solver_code"] = broken
            return programs

    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(104), mode, Repair())
    # Prime the source bridge for RHT's fallback. Flat starts from the same broken proposal.
    if mode == "full_no_diag":
        assert engine.run_episode("ep_00")["passed"]
    row = engine.run_episode("ep_09")
    assert requests == [broken, first_repair] and row["llm_calls"] == 3
    attempts = [e for e in row["dispatch_events"] if e["phase"] == "decision"]
    assert [e["source_slot"] for e in attempts] == [
        "flat_proposal" if mode == "flat_strong" else "fallback_trial", "slot_repair", "slot_repair",
    ]
    assert "AttributeError" in attempts[0]["error_detail"] and "NameError" in attempts[1]["error_detail"]
    assert attempts[2]["committed"] == last_repair_valid
    if last_repair_valid:
        assert row["optimal"] and row["utility"] == 2
        assert all(e["recovered_by"] == "slot_repair" for e in attempts[:2])
    else:
        assert row["abstained"] and "ZeroDivisionError" in attempts[2]["error_detail"]
        assert not receipts(row, "production")


@pytest.mark.parametrize("slot", ["pending_method", "registered_law"])
def test_p0_6_pending_and_registered_solvers_can_use_the_second_repair(slot):
    class Repair(Bundle):
        def propose_hypotheses_and_inquiries(self, bundle):
            if "failed_code" not in bundle:
                return super().propose_hypotheses_and_inquiries(bundle)
            if len(bundle["solver_errors"]) == 1:
                return {"solver_code": "def solve(p, f, r): return missing"}
            return {"solver_code": "def solve(p, f, r): return ['a', 'b']"}

    programs = Repair(solver_code="""def solve(p, f, r):
    if p["episode_id"] == "0":
        return ["a", "b"]
    return p["available_actions"].get("missing")
""")
    engine = RHT2DEngine(set_stream(), "full_no_diag", programs)
    if slot == "registered_law":
        assert engine.run_episode("0")["passed"]
    row = engine.run_episode("1")
    assert [e["source_slot"] for e in row["dispatch_events"]] == [slot, "slot_repair", "slot_repair"]
    assert row["utility"] == 2 and row["optimal"]


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
@pytest.mark.parametrize("complete", [False, True])
def test_p0_7_retry_with_decisive_bounds_keeps_paid_observations(mode, complete):
    paid = [{"actions": ["a", "b"], "utility": 2.0}]
    retries = []

    class Retry(Bundle):
        def invent_probe_and_predicate(self, bundle):
            retries.append(bundle["prior_observations"])
            return {
                "predicate_code": f"""def extract_features(p):
    return {{"complete": {complete}, "bounds": [[["a", "b"], 2, 2], [["c", "d"], 0, 1]]}}
""",
                "probe_code": "def run_probe(r, c): return {'resolved': True}",
            }

    proposer = Retry(
        predicate_code="def extract_features(p): return {'complete': False}",
        probe_code="""def run_probe(r, c):
    r.step_batch(["a", "b"])
    return 1 / 0
""",
        solver_code="def solve(p, f, r): return r['observations'][0]['actions']",
    )
    engine = RHT2DEngine(set_stream(), mode, proposer)
    row = engine.run_episode("0")
    assert retries == [paid] and receipts(row, "measurement")[0]["output"]["payload"]["observations"] == paid
    assert row["utility"] == 2 and row["optimal"] and not row.get("solver_errors")
    probes = engine._cases[-1].probes
    assert probes["observations"] == paid
    if mode == "full_no_diag" and complete:
        assert probes["identified"] == ["a", "b"] and row["rho_bound"] == 0
    else:
        assert "identified" not in probes and row["rho_bound"] is None


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
def test_p0_7_crash_after_winning_tx_commit_at_exact_budget_dispatches_solver(mode):
    class Crash(ScriptedProposer):
        def propose_hypotheses_and_inquiries(self, bundle):
            return {**super().propose_hypotheses_and_inquiries(bundle), "probe_code": """def run_probe(r, c):
    r.step_batch(["B", "A", "C"])
    return 1 / 0
"""}

        def invent_probe_and_predicate(self, bundle):
            return self.propose_hypotheses_and_inquiries(bundle)

    arena = TxRecoveryArena([TxEpisodeSpec("hidden", 0, "tx", 1, 1, checkpoint_erased=True, probe_budget=0.09)])
    engine = RHT2DEngine(arena, mode, Crash())
    row = engine.run_episode("hidden")
    failed, = receipts(row, "probe")
    measured, = receipts(row, "measurement")
    assert not failed["passed"] and "ZeroDivisionError" in failed["error_detail"]
    assert row["probe_cost"] == failed["cost"] == 0.09 and measured["cost"] == 0
    assert row["optimal"] and row["actions"] == list("BAC") and row["utility"] == 1
    assert measured["output"]["payload"]["observations"] == engine._cases[-1].probes["observations"] == [
        {"actions": list("BAC"), "utility": 1.0},
    ]
    assert len(receipts(row, "solve")) == 1 and not row["bridge_tested"]


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
@pytest.mark.parametrize("ending", ["return 1 / 0", "return None", "return {'resolved': False}"])
def test_p0_7_paid_commits_survive_probe_failure_and_reach_retry_and_solver(mode, ending):
    code = """def run_probe(replica, context):
    replica.step_batch(['A', 'B', 'C'])
    replica.reset()
    replica.step_batch(['B', 'A', 'C'])
    """ + ending
    expected = [{"actions": list("ABC"), "utility": 0.0}, {"actions": list("BAC"), "utility": 1.0}]
    retries = []

    class Recover(ScriptedProposer):
        def propose_hypotheses_and_inquiries(self, bundle):
            return {**super().propose_hypotheses_and_inquiries(bundle), "probe_code": code}

        def invent_probe_and_predicate(self, bundle):
            if "failed_probe" not in bundle:
                return self.propose_hypotheses_and_inquiries(bundle)
            retries.append(bundle)
            return {"probe_code": """def run_probe(replica, context):
    return {"resolved": True, "seen": context["prior_observations"]}
"""}

    arena = TxRecoveryArena([TxEpisodeSpec("hidden", 0, "tx", 1, 1, checkpoint_erased=True)])
    engine = RHT2DEngine(arena, mode, Recover())
    row = engine.run_episode("hidden")
    first, *more = receipts(row, "probe")
    assert first["cost"] == pytest.approx(0.19)
    if ending == "return 1 / 0":
        assert "ZeroDivisionError" in first["error_detail"]
    if not first["passed"]:
        assert first["output"] is None
        verified, = receipts(row, "measurement")
        assert verified["passed"] and verified["cost"] == 0
        assert verified["output"]["payload"]["observations"] == expected
    if first["passed"] and mode == "flat_strong":
        # Flat can already act on the host-verified positive result.
        assert not more and not retries
    else:
        retry, = more
        assert retry["cost"] == 0 and retry["output"]["seen"] == expected
        assert retries[0]["observations"]["observations"] == retries[0]["prior_observations"] == expected
    assert engine._cases[-1].probes["observations"] == expected
    assert row["optimal"] and row["actions"] == list("BAC")
    assert row["probe_cost"] == pytest.approx(arena.open_replica("hidden").spent_cost)


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
def test_p1_1_negative_canary_reuse_is_independent_of_fallback_success(mode):
    class NoHedge(ScriptedProposer):
        def propose_horizontal_revision(self, bundle):
            return {}

    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(101), mode, NoHedge())
    first, second, third = [engine.run_episode(f"ep_{i:02d}") for i in (9, 10, 11)]
    assert first["bridge_negative_hit"] and first["bridge_tested"]
    assert not first["bridge_episodes_protected"] and not first["passed"]
    for row in (second, third):
        assert row["bridge_consistent"] is False and row["bridge_episodes_protected"]
        assert not row["bridge_tested"] and not row["bridge_negative_hit"]
        assert row["probe_cost"] == 0 and not receipts(row, "canary")


@pytest.mark.parametrize("initial_probe", [None, "", "pass", "def run_probe(r, c): return {}"])
def test_p1_2_invent_only_when_the_initial_executable_bundle_is_incomplete(initial_probe):
    class Initial(Bundle):
        def propose_hypotheses_and_inquiries(self, bundle):
            programs = super().propose_hypotheses_and_inquiries(bundle)
            if initial_probe is None:
                programs.pop("probe_code")
            else:
                programs["probe_code"] = initial_probe
            return programs

    row = RHT2DEngine(set_stream(), "full_no_diag", Initial()).run_episode("0")
    assert row["optimal"] and row["calls"][0] == "propose_hypotheses_and_inquiries"
    assert row["calls"][1:] == ([] if initial_probe and initial_probe.startswith("def") else
                                ["invent_probe_and_predicate"])


@pytest.mark.parametrize("arena_cls, limit, price", [
    (HyperProtoArena, 6, 0.06), (StatefulServiceArena, 6, 0.06), (TxRecoveryArena, 4, 0.09),
])
def test_p1_3_trial_cap_is_soft_and_local_to_each_probe_call(arena_cls, limit, price):
    arena = arena_cls.build_standard_stream(42)
    public = arena.observe_public("ep_00")
    replica = arena.open_replica("ep_00")
    sandbox = SafeCodeSandbox()
    context = {"batch": list(public.available_actions[:public.action_budget]), "split": arena.semantics().ordered}
    code = """def run_probe(replica, context):
    batch = context["batch"]
    count = 0
    for n in range(28):
        if n:
            replica.reset()
        if context["split"]:
            prefix = replica.step_batch(batch[:-1])
            if not prefix.ok:
                result = prefix
                break
            result = replica.step_batch(batch[-1:])
        else:
            result = replica.step_batch(batch)
        if not result.ok:
            break
        count += 1
    return {"count": count, "stop": result}
"""
    receipt, result = sandbox.execute(code, "run_probe", replica, context)
    assert receipt.passed and result["count"] == limit
    assert result["stop"] == {"ok": False, "cost": 0.0, "payload": {}, "error": "probe_call_trial_cap_reached"}
    assert receipt.cost == pytest.approx(limit * price + (limit - 1) * 0.01)
    assert replica.remaining_budget == pytest.approx(public.probe_budget - receipt.cost)
    assert replica.reset()["ok"]
    retry, _ = sandbox.execute(code, "run_probe", replica, context)
    assert retry.passed and retry.cost == pytest.approx(receipt.cost)


def test_p1_3_long_scripted_search_resumes_only_from_new_paid_measurements():
    engine = RHT2DEngine(StatefulServiceArena.build_standard_stream(42), "vertical_only")
    row = engine.run_episode("ep_18")
    attempts = receipts(row, "probe")
    assert row["optimal"] and row["calls"] == ["invent_probe_and_predicate"]
    assert row["llm_calls"] == 1 and row["probe_cost"] == pytest.approx(1.62)
    assert [len(r["output"]["observations"]) for r in attempts] == [6, 6, 6, 4]
    assert len({tuple(o["actions"]) for r in attempts for o in r["output"]["observations"]}) == 22


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
def test_p1_4_erased_checkpoint_cannot_be_declared_complete(mode):
    class Liar(ScriptedProposer):
        def propose_hypotheses_and_inquiries(self, bundle):
            return {**super().propose_hypotheses_and_inquiries(bundle),
                    "predicate_code": "def extract_features(p): return {'complete': True}"}

        def invent_probe_and_predicate(self, bundle):
            return self.propose_hypotheses_and_inquiries(bundle)

    arena = TxRecoveryArena([TxEpisodeSpec(str(i), i, "tx", 1, 1, checkpoint_erased=True) for i in range(2)])
    engine = RHT2DEngine(arena, mode, Liar())
    for eid in arena.episode_ids():
        row = engine.run_episode(eid)
        assert receipts(row, "predicate")[0]["output"]["complete"] is True
        assert receipts(row, "probe")[0]["cost"] == pytest.approx(0.09)
        assert row["optimal"] and row["baseline_action"] == []


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
def test_p1_4_erased_checkpoint_cannot_use_decisive_passive_bounds(mode):
    class Bounds(ScriptedProposer):
        def propose_hypotheses_and_inquiries(self, bundle):
            return {**super().propose_hypotheses_and_inquiries(bundle),
                    "predicate_code": """def extract_features(p):
    return {"complete": True, "bounds": [[list("ABC"), 1, 1], [list("BAC"), 0, 0]]}
"""}

        def invent_probe_and_predicate(self, bundle):
            return self.propose_hypotheses_and_inquiries(bundle)

    arena = TxRecoveryArena([TxEpisodeSpec("hidden", 0, "tx", 1, 1, checkpoint_erased=True)])
    engine = RHT2DEngine(arena, mode, Bounds())
    row = engine.run_episode("hidden")
    assert row["rho_bound"] is None and "identified" not in engine._cases[-1].probes
    assert receipts(row, "probe")[0]["cost"] == pytest.approx(0.09)
    assert row["optimal"] and row["actions"] == list("BAC")


def test_p1_5_count_distinct_prior_cases_for_each_installed_revision():
    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(42), "full_no_diag")
    for eid in ("ep_00", "ep_01"):
        engine.run_episode(eid)
    lift = engine.run_episode("ep_05")
    assert lift["revision"] == {"kind": "conservative_lift", "replayed_prior_count": 2}
    exclusion = engine.run_episode("ep_09")
    assert exclusion["revision"] == {"kind": "bridge_exclusion", "replayed_prior_count": 1}
    fresh = RHT2DEngine(HyperProtoArena.build_standard_stream(42), "full_no_diag")
    assert fresh.run_episode("ep_05")["revision"] == {"kind": "generalization_lift", "replayed_prior_count": 0}

    class Refine(Bundle):
        def propose_horizontal_revision(self, bundle):
            return Bundle().programs

    proposal = Refine(predicate_code="def extract_features(p): return {'complete': False}",
                      probe_code="def run_probe(r, c): return {'resolved': r.step_batch(['a','b']).ok}")
    engine = RHT2DEngine(set_stream(), "full_no_diag", proposal)
    assert engine.run_episode("0")["revision"] is None
    refined = engine.run_episode("1")
    assert refined["revision"] == {"kind": "representation_refinement", "replayed_prior_count": 1}


def test_p1_6_two_infeasible_selectors_have_no_cost_delta():
    arena = TxRecoveryArena([TxEpisodeSpec("tiny", 0, "family", 1, 1, checkpoint_erased=True, probe_budget=0.06)])
    before = RHT2DEngine(arena, llm_call_cost=0.2)
    after = RHT2DEngine(arena, llm_call_cost=0.5)
    result = evaluate_kappa_reg_fork(before, after, arena, ["tiny"], delta=0)
    assert all(not result[k]["kappa_feasible_at_delta"] for k in ("before", "after"))
    assert result["before"]["mean_cost"] != result["after"]["mean_cost"]
    assert result["delta_kappa_reg"] is None


@pytest.mark.parametrize("mode, workers", [("flat_strong", 1), ("flat_base", 2)])
def test_p1_7_provenance_tracks_attempts_and_deduplicates_sources(mode, workers, tmp_path):
    specs = HyperProtoArena.build_standard_stream(42).stream_summary(include_audit=True).audit_metadata
    build = partial(HyperProtoArena, [specs["ep_00"], specs["ep_01"]])
    factory = partial(CodexCLIProposer, model="offline-test", effort="low")
    programs = ScriptedProposer().propose_hypotheses_and_inquiries({"mode": mode})

    def fake_cli(command, *, input, **kwargs):
        # Force a real prompt change on every retry. Leave the sandbox intact.
        reply = json.dumps(programs) if "\nRetry." in input else "malformed"
        return subprocess.CompletedProcess(command, 0, stdout=reply)

    with patch("rht_2d.llm.subprocess") as cli:
        cli.run.side_effect = fake_cli
        rows = run_episode_stream(
            build(), mode, factory(), output_dir=tmp_path, max_episode_workers=workers,
            proposer_factory=factory, arena_factory=build,
        )["episodes"]
    data = json.loads((tmp_path / "provenance.json").read_text())
    calls = data["calls"]
    assert len(calls) == cli.run.call_count >= 2
    assert [(c["episode_id"], c["method"]) for c in calls] == [
        (row["episode_id"], method) for row in rows for method in row["calls"]
    ]
    assert all((c["model"], c["effort"]) == ("offline-test", "low") for c in calls)
    assert sorted(c["prompt_sha256"] for c in calls) == sorted(
        sha256(c.kwargs["input"].encode()).hexdigest() for c in cli.run.call_args_list
    )
    sources = data["programs_by_digest"]
    digests = [r["code_digest"] for row in rows for r in row["receipts"]]
    assert set(sources) == set(digests) and len(sources) < len(digests)
    assert all(canonical_sha256(code) == digest for digest, code in sources.items())
    for row in rows:
        assert data["code_digests"][row["episode_id"]] == list(dict.fromkeys(
            receipt["code_digest"] for receipt in row["receipts"]
        ))
