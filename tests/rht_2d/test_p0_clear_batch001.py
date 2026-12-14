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
    assert first["cost"] == pytest.approx(0.95)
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
    (HyperProtoArena, 6, 0.25), (StatefulServiceArena, 6, 0.25), (TxRecoveryArena, 4, 0.45),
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
    assert receipt.cost == pytest.approx(limit * price + (limit - 1) * 0.05)
    assert replica.remaining_budget == pytest.approx(public.probe_budget - receipt.cost)
    assert replica.reset()["ok"]
    retry, _ = sandbox.execute(code, "run_probe", replica, context)
    assert retry.passed and retry.cost == pytest.approx(receipt.cost)


def test_p1_3_long_scripted_search_resumes_only_from_new_paid_measurements():
    engine = RHT2DEngine(StatefulServiceArena.build_standard_stream(42), "vertical_only")
    row = engine.run_episode("ep_18")
    attempts = receipts(row, "probe")
    assert row["optimal"] and row["llm_calls"] == 2 and row["probe_cost"] == pytest.approx(6.90)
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
        assert receipts(row, "probe")[0]["cost"] == pytest.approx(0.45)
        assert row["optimal"] and row["baseline_action"] == []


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
    refined = RHT2DEngine(set_stream(), "full_no_diag", proposal).run_episode("0")
    assert refined["revision"] == {"kind": "representation_refinement", "replayed_prior_count": 0}


def test_p1_6_two_infeasible_selectors_have_no_cost_delta():
    arena = TxRecoveryArena([TxEpisodeSpec("tiny", 0, "family", 1, 1, checkpoint_erased=True, probe_budget=0.3)])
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
