"""Phase 1E-B prospective publishing, inquiry economics and evidence accounting."""

from dataclasses import replace
from unittest.mock import patch

import pytest

from rht_2d import EvidenceStatus, RHT2DEngine
from rht_2d.arenas import TxRecoveryArena
from rht_2d.arenas.tx_recovery import TxEpisodeSpec
from rht_2d.llm import ScriptedProposer


_REPEAT = """def solve(public, features, probes):
    a, b, commit = public["available_actions"]
    return [b, a, commit]
"""

_PARITY = """def solve(public, features, probes):
    a, b, commit = public["available_actions"]
    if features["checkpoint_state"] == features["d"] % public["context"]["modulus"]:
        return [b, a, commit]
    return [a, b, commit]
"""


class _ProbeThenPassive:
    """One complete proposal and one metered revision, with a real replica for every probe."""

    def __init__(self, solver=_PARITY, defer=0):
        self.solver = solver
        self.defer = defer

    def propose_hypotheses_and_inquiries(self, bundle):
        programs = ScriptedProposer().invent_probe_and_predicate(bundle)
        programs["predicate_code"] = "def extract_features(public): return {'complete': False}"
        programs["solver_code"] = """def solve(public, features, probes):
    observation = probes["observations"][0]
    a, b, commit = observation["actions"]
    return [a, b, commit] if observation["utility"] else [b, a, commit]
"""
        return programs

    def propose_horizontal_revision(self, bundle):
        if "refinement_reason" not in bundle:
            return {}
        if self.defer:
            self.defer -= 1
            return {}
        predicate = ScriptedProposer().propose_horizontal_revision(bundle)["predicate_code"]
        return {"predicate_code": predicate, "solver_code": self.solver}


def _transaction(i, state=1, undos=0, **kwargs):
    event = {"op": "edit", "delta": i + 1}
    for _ in range(undos):
        event = {"op": "undo", "edits": [event]}
    return TxEpisodeSpec(f"ep_{i:02}", i, "journal", state, 1, edits=(event,), **kwargs)


def _only_shadow_record(engine):
    candidate, = engine.graph.shadow_candidates.values()
    return candidate


def test_shadow_tx_103_one_sample_order_is_rejected_without_a_production_loss():
    arena = TxRecoveryArena.build_standard_stream(103)
    engine = RHT2DEngine(arena, "full_no_diag", _ProbeThenPassive(_REPEAT))
    with patch.object(arena, "evaluate_solver_replay", wraps=arena.evaluate_solver_replay) as replay:
        first = engine.run_episode("ep_00")
        assert first["optimal"] and first["actions"] == list("BAC")
        assert first["G_tau"] == pytest.approx(0.62)
        assert first["shadow_candidates_active"] == 0
        assert first["shadow_promoted"] == first["destructive_single_sample_promotion"] == 0
        assert engine.graph.representation_version == 1
        assert not replay.called and not engine.graph.shadow_candidates
        assert "propose_horizontal_revision" not in first["calls"]
        second = engine.run_episode("ep_01")
        assert [call.args[0] for call in replay.call_args_list] == ["ep_01", "ep_00"]
        assert all(call.args[3] == {} for call in replay.call_args_list)
    assert second["optimal"] and second["actions"] == list("ABC")
    assert second["solver_id"] == first["solver_id"] and second["calls"] == ["propose_horizontal_revision"]
    assert second["probe_cost"] == pytest.approx(0.09) and second["G_tau"] == pytest.approx(0.71)
    assert second["shadow_rejected"] == 1 and second["shadow_candidates_active"] == 0
    assert second["shadow_promoted"] == second["destructive_single_sample_promotion"] == 0
    assert engine.graph.representation_version == 1
    assert engine.graph.nodes[first["solver_id"]].status == EvidenceStatus.SUPPORTED_IN_SCOPE
    rejected = _only_shadow_record(engine)
    assert rejected.source_law_id == first["solver_id"] and not rejected.prospective_episode_ids
    assert rejected.status == "rejected" and rejected.failures == 1
    kinds = [r["kind"] for r in second["receipts"]]
    assert kinds.index("production") < kinds.index("replay")


def test_prospective_parity_promotes_after_commit_and_keeps_erased_fallback():
    arena = TxRecoveryArena([
        _transaction(0), _transaction(1, undos=1), _transaction(2, undos=2),
        _transaction(3, 2, undos=2), _transaction(4, 2, undos=1, checkpoint_erased=True),
        _transaction(5, undos=3),
    ])
    engine = RHT2DEngine(arena, "full_no_diag", _ProbeThenPassive())
    first = engine.run_episode("ep_00")
    second = engine.run_episode("ep_01")
    assert first["shadow_candidates_active"] == 0 and second["shadow_candidates_active"] == 1
    assert first["shadow_promoted"] == second["shadow_promoted"] == 0
    assert second["calls"] == ["propose_horizontal_revision"]
    assert engine.graph.representation_version == 1
    with (patch.object(engine, "publish_representation", wraps=engine.publish_representation) as publish,
          patch.object(arena, "evaluate_solver_replay", wraps=arena.evaluate_solver_replay) as replay):
        third = engine.run_episode("ep_02")
        assert publish.called
        assert replay.called
        assert all(call.args[0] == "ep_02" and call.args[3] == {} for call in replay.call_args_list)
    for row in (second, third):
        assert row["optimal"] and row["solver_id"] == first["solver_id"]
        assert row["probe_cost"] == pytest.approx(0.09)
        assert row["destructive_single_sample_promotion"] == 0
    assert third["llm_calls"] == 0
    assert third["shadow_promoted"] == 1 and third["shadow_candidates_active"] == 0
    candidate = _only_shadow_record(engine)
    assert candidate.status == "promoted" and candidate.failures == 0
    assert set(candidate.fitted_episode_ids) == {"ep_00", "ep_01"}
    assert set(candidate.prospective_episode_ids) == {"ep_02"}
    assert set(candidate.distinct_winners) == {tuple("ABC"), tuple("BAC")}
    assert candidate.distinguishable_count >= 1 and candidate.evidence_refs

    passive = engine.run_episode("ep_03")
    assert passive["optimal"] and passive["solver_id"] != first["solver_id"]
    assert passive["probe_cost"] == passive["llm_calls"] == 0
    hidden = engine.run_episode("ep_04")
    assert hidden["optimal"] and hidden["actions"] == list("BAC")
    assert hidden["probe_cost"] == pytest.approx(0.09) and hidden["llm_calls"] == 0
    assert hidden["evidence_source_class"] == "target_probe"
    assert engine.graph.nodes[hidden["solver_id"]].claim.artifact_code == (
        engine.graph.nodes[first["solver_id"]].claim.artifact_code)
    visible = engine.run_episode("ep_05")
    assert visible["optimal"] and visible["solver_id"] == passive["solver_id"]
    assert visible["probe_cost"] == visible["llm_calls"] == 0


def test_refinement_attempt_is_not_consumed_by_deferral_or_fitted_history():
    arena = TxRecoveryArena([_transaction(i, undos=i) for i in range(5)])
    engine = RHT2DEngine(arena, "full_no_diag", _ProbeThenPassive(defer=2))
    assert "propose_horizontal_revision" not in engine.run_episode("ep_00")["calls"]
    for eid in arena.episode_ids()[1:3]:
        row = engine.run_episode(eid)
        assert row["optimal"] and "propose_horizontal_revision" in row["calls"]
        assert not engine._rep_refine_attempts
    fitted = engine.run_episode("ep_03")
    assert fitted["shadow_candidates_active"] == 1 and fitted["shadow_promoted"] == 0
    assert engine._rep_refine_attempts and engine.graph.representation_version == 1
    candidate = _only_shadow_record(engine)
    assert len(candidate.fitted_episode_ids) == 4 and not candidate.prospective_episode_ids
    assert engine.run_episode("ep_04")["shadow_promoted"] == 1


def test_repeated_default_order_is_not_distinguishing_evidence():
    arena = TxRecoveryArena([_transaction(i, state=2) for i in range(5)])
    engine = RHT2DEngine(arena, "full_no_diag", _ProbeThenPassive())
    rows = [engine.run_episode(eid) for eid in arena.episode_ids()]
    assert all(r["optimal"] and r["actions"] == list("ABC") and not r["shadow_promoted"] for r in rows)
    candidate = _only_shadow_record(engine)
    assert candidate.status == "shadow" and len(candidate.prospective_episode_ids) == 3
    assert candidate.distinguishable_count == 0 and len(candidate.distinct_winners) == 1


@pytest.mark.parametrize("required_input", ["observations", "control", "bridge_consistent"])
def test_shadow_fit_cannot_consume_paid_target_or_fresh_control(required_input):
    solver = _PARITY.replace("    a, b,", f"    required = probes[{required_input!r}]\n    a, b,")
    arena = TxRecoveryArena([_transaction(0), _transaction(1, 2)])
    engine = RHT2DEngine(arena, "full_no_diag", _ProbeThenPassive(solver))
    row = engine.run_episode("ep_00")
    assert row["optimal"] and row["bridge_tested"] and row["probe_cost"] == pytest.approx(0.18)
    assert row["shadow_candidates_active"] == row["shadow_promoted"] == 0
    assert engine.graph.representation_version == 1
    fit = engine.run_episode("ep_01")
    assert fit["solver_id"] == row["solver_id"] and fit["shadow_rejected"] == 1
    assert fit["shadow_candidates_active"] == fit["shadow_promoted"] == 0
    assert engine.graph.representation_version == 1


def test_shadow_support_and_activation_are_local_to_the_dispatch_scope():
    arena = TxRecoveryArena([
        _transaction(0), _transaction(1), replace(_transaction(2), family_tag="other"),
        _transaction(3, deploy_mode="alternate"), _transaction(4, probe_budget=4.0),
        _transaction(5, 2), replace(_transaction(6, 2), family_tag="other"),
    ])
    engine = RHT2DEngine(arena, "full_no_diag", _ProbeThenPassive())
    engine.run_episode("ep_00")
    assert not engine.run_episode("ep_01")["shadow_promoted"]
    cid = _only_shadow_record(engine).candidate_id
    other = engine.run_episode("ep_02")
    engine.run_episode("ep_03")
    assert engine.run_episode("ep_04")["shadow_promoted"] == 0
    assert not engine.graph.shadow_candidates[cid].prospective_episode_ids
    assert engine.run_episode("ep_05")["shadow_promoted"] == 1
    resumed = engine.run_episode("ep_06")
    assert resumed["optimal"] and resumed["solver_id"] == other["solver_id"]
    assert resumed["calls"] == ["propose_horizontal_revision"] and not resumed["shadow_promoted"]
    assert engine.graph.shadow_candidates[cid].prospective_episode_ids == {"ep_05"}


@pytest.mark.parametrize("lose_prior", [False, True])
def test_predicate_counterexample_lift_uses_gateway_and_requires_prior_closure(lose_prior):
    class Repair(ScriptedProposer):
        def propose_horizontal_revision(self, bundle):
            proposal = super().propose_horizontal_revision(bundle)
            proposal["predicate_code"] = proposal["predicate_code"].replace('"n_undo": undos, ', "")
            if lose_prior:
                proposal["solver_code"] = "def solve(p, f, r): return list(p['available_actions'])"
            return proposal

    arena = TxRecoveryArena([_transaction(0), _transaction(1, undos=1), _transaction(2, undos=1)])
    engine = RHT2DEngine(arena, "full_no_diag", Repair())
    first = engine.run_episode("ep_00")
    assert first["optimal"] and first["actions"] == list("BAC")
    with patch.object(engine, "publish_representation", wraps=engine.publish_representation) as publish:
        failed = engine.run_episode("ep_01")
    assert not failed["optimal"] and failed["counterexamples"]
    replayed = [r for r in failed["receipts"] if r["kind"] == "replay"]
    assert {r["episode_id"] for r in replayed} == {"ep_00", "ep_01"}
    if lose_prior:
        assert failed["revision"] is None and engine.graph.representation_version == 1
        assert any(not r["passed"] for r in replayed if r["episode_id"] == "ep_00")
    else:
        assert publish.called and failed["revision"]["kind"] == "conservative_lift"
        repaired = engine.run_episode("ep_02")
        assert repaired["optimal"] and repaired["llm_calls"] == 0
        assert any(n.limiting_case_of == repaired["solver_id"] for n in engine.graph.nodes.values())


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
def test_source_class_distinguishes_paid_and_cached_controls_from_target_probes(mode):
    arena = TxRecoveryArena.build_standard_stream(101)
    engine = RHT2DEngine(arena, mode)
    fresh, cached, probed = [engine.run_episode(eid) for eid in arena.episode_ids()[:3]]
    assert fresh["bridge_tested"] and fresh["evidence_source_class"] == "fresh_control"
    assert cached["probe_cost"] == 0 and cached["bridge_control"] == fresh["bridge_control"]
    assert cached["evidence_source_class"] == "historical_control"
    assert probed["decision_evidence"]["paid_receipts"] and probed["evidence_source_class"] == "target_probe"
    assert fresh["resynthesis_count"] > 0 and cached["resynthesis_count"] == 0


def test_source_class_counts_channel_spend_even_without_action_measurements():
    from rht_2d.arenas import HyperProtoArena

    arena = HyperProtoArena.build_standard_stream(101)
    engine = RHT2DEngine(arena, "full_no_diag")
    mixed, channels = [engine.run_episode(eid) for eid in arena.episode_ids()[:2]]
    assert mixed["bridge_tested"] and mixed["evidence_source_class"] == "target_probe"
    assert channels["probe_cost"] > 0 and not channels["decision_evidence"]["paid_receipts"]
    assert channels["evidence_source_class"] == "target_probe"
    passive = RHT2DEngine(HyperProtoArena.build_standard_stream(101), "flat_base").run_episode("ep_00")
    assert passive["probe_cost"] == 0 and passive["evidence_source_class"] == "pure_passive"


@pytest.mark.parametrize("name", ["hyper_proto", "stateful_service", "tx_recovery"])
def test_external_references_are_exact_deterministic_and_isolated(name, monkeypatch):
    from rht_2d.runner import ARENAS, compute_external_reference_baselines

    arena = ARENAS[name].build_standard_stream(101)
    for method in ("open_replica", "check_bridge_probe", "execute_production"):
        monkeypatch.setattr(arena, method, lambda *_: pytest.fail("Touched the agent's arena"))
    references = compute_external_reference_baselines(arena)
    assert references == compute_external_reference_baselines(arena)
    assert references["random_legal"]["G_tau"] > 0
    assert all(ref["probe_cost"] == ref["llm_calls"] == 0 for ref in references.values())
    if name == "tx_recovery":
        assert references["random_legal"]["G_tau"] == pytest.approx(15 / 2 + 4 / 3 + 1)
        assert references["mirror"]["G_tau"] == pytest.approx(19 / 2 + 1)
    else:
        assert set(references) == {"random_legal"}


def test_matched_behavior_and_external_references_survive_multi_seed_summary(tmp_path, monkeypatch):
    import json
    from rht_2d.runner import run_multi_seed_suite

    sources = ("pure_passive", "historical_control", "fresh_control", "target_probe")

    def synthetic(self, episode_id):
        step = self.arena.observe_public(episode_id).step_index
        gain = (1 if step >= 15 else -1) if self.mode == "full" else 0
        return dict(episode_id=episode_id, utility=gain, G_tau=gain, D_tau=gain, probe_cost=0,
                    llm_cost=0, llm_calls=0, optimal=True, abstained=False,
                    evidence_source_class=sources[step % 4], resynthesis_count=int(step < 3),
                    destructive_single_sample_promotion=int(step == 1),
                    zero_new_evidence_revision_loops=int(step < 2))

    monkeypatch.setattr(RHT2DEngine, "run_episode", synthetic)
    result = run_multi_seed_suite(("full", "full_no_diag"), [101, 102], ScriptedProposer, tmp_path,
                                  arena_name="tx_recovery")
    seed = result["per_seed"][101]
    summary = seed["arms"]["full"]["summary"]
    assert summary["external_references"] == seed["external_references"]
    assert summary["evidence_source_counts"] == dict.fromkeys(sources, 5)
    assert seed["synergy"]["delta_D_lifecycle"] == -10 and seed["synergy"]["delta_D_suffix"] == 5
    saved = json.loads((tmp_path / "multi_seed_summary.json").read_text())
    assert saved["external_references"]["mirror"]["G_tau"] == {"mean": 10.5, "std": 0}
    aggregate = saved["aggregate"]
    assert aggregate["synergy_components"]["delta_D_lifecycle"]["mean"] == -10
    assert aggregate["synergy_components"]["delta_D_suffix"]["mean"] == 5
    behavior = aggregate["behavior"]["full"]
    assert behavior["evidence_source_counts"]["fresh_control"]["mean"] == 5
    for key, total in (("resynthesis_count", 3), ("destructive_single_sample_promotions", 1),
                       ("zero_new_evidence_revision_loops", 2)):
        assert behavior[key]["mean"] == summary[key] == total


def test_cost_statistics_are_categorical_and_value_is_risk_adjusted():
    from rht_2d.contracts import OptionStats
    from rht_2d.economics import CostAwareController

    controller = CostAwareController(beta=0.5, gamma=0.8)
    key = controller.key("solver_repair", "measured", "IN_SUPPORT", "verified", "OPEN", "low")
    assert key == ("solver_repair", "measured", "IN_SUPPORT", "verified", "OPEN", "low")
    for index, label in enumerate(("tx_recovery", "ep_01", "103", "journal", "BAC", "full")):
        with pytest.raises(ValueError):
            controller.allow(key[:index] + (label,) + key[index + 1:])
    assert controller.allow(key, digest="a")
    controller.record(key, success=False, delta_u=0, cost=0.5, digest="a")
    assert not controller.allow(key, digest="a")
    assert controller.allow(key, digest="b")
    controller.record(key, success=True, delta_u=2, cost=1, digest="b")
    assert controller.stats == {key: OptionStats(opportunities=3, attempts=2, successes=1,
                                               observed_utility_gain=2, observed_cost=1.5)}
    assert controller.safe_value(key) == pytest.approx(-0.25)
    assert not controller.allow(key, digest="c")
    controller.record_downstream(key, 0.5)
    assert controller.safe_value(key) == pytest.approx(0.15)
    assert controller.allow(key, digest="c")


def test_evpi_uses_past_scale_and_scored_baseline_only():
    from rht_2d.economics import CostAwareController

    c = CostAwareController(gamma=0.5)
    k = c.key("probe_retry")
    assert c.allow(k, verified_action=True, expected_cost=5)
    for success in (True, True, True, False):
        c.observe_baseline(success=success, utility=2 if success else 0)
    assert c.allow(k, verified_action=True, expected_cost=0.5)
    assert not c.allow(k, verified_action=True, expected_cost=0.51)
    assert c.allow(k, verified_action=False, expected_cost=0.51)
    c.record_downstream(k, 0.2)
    assert c.allow(k, verified_action=True, expected_cost=0.59)
    assert not c.allow(k, verified_action=True, expected_cost=0.61)


class _RepeatedControl:
    def propose_hypotheses_and_inquiries(self, bundle):
        return {
            "predicate_code": "def extract_features(p): return {'complete': True, 'calibration_key': 0}",
            "solver_code": "def solve(p, f, r): return list(p['available_actions'][:2])",
            "probe_code": """def run_probe(replica, context):
    result = replica.read_channel(context['channel_ids'][0])
    return {'resolved': result.ok, 'calibration': {'ready': False}}
""",
            "bridge_code": "def check_bridge(r, p): return p['bridge_consistent']",
        }


def _control_stream():
    from rht_2d.arenas import HyperEpisodeSpec, HyperProtoArena, HyperTask

    tasks = [HyperTask(str(i), frozenset("ab"), 2) for i in range(2)]
    return HyperProtoArena([HyperEpisodeSpec(str(i), i, "repeat", tuple("abcd"), 2, 10, tasks)
                            for i in range(3)])


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
def test_shared_kernel_stops_an_optional_paid_read_with_verified_action(mode):
    engine = RHT2DEngine(_control_stream(), mode, _RepeatedControl())
    first, second, last = [engine.run_episode(e) for e in engine.arena.episode_ids()]
    assert first["optimal"] and second["optimal"] and second["probe_cost"] == pytest.approx(0.04)
    assert last["baseline_action"] == last["actions"] == ["a", "b"]
    assert last["optimal"] and last["probe_cost"] == last["llm_calls"] == 0
    assert last["suppressed_inquiries"] == ["calibrate"]
    assert not any(r["kind"] == "probe" for r in last["receipts"])
    assert all(len(key) == 6 and "repeat" not in key for key in engine.controller.stats)


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag"])
def test_shared_kernel_stops_same_solver_repair_without_new_evidence(mode):
    class NoChange(_RepeatedControl):
        def propose_hypotheses_and_inquiries(self, bundle):
            programs = super().propose_hypotheses_and_inquiries(bundle)
            programs["probe_code"] = "def run_probe(r, c): return {'resolved': True}"
            programs["solver_code"] = "def solve(p, f, r): return missing"
            return programs

    engine = RHT2DEngine(_control_stream(), mode, NoChange())
    row = engine.run_episode("0")
    assert row["abstained"] and row["calls"] == ["propose_hypotheses_and_inquiries"] * 2
    assert row["suppressed_inquiries"] == ["solver_repair"]
    assert row["zero_new_evidence_revision_loops"] == 0
    assert row["llm_cost"] == pytest.approx(0.4)
    stats, = [s for key, s in engine.controller.stats.items() if key[0] == "solver_repair"]
    assert stats.attempts == 1 and stats.opportunities == 2 and stats.last_failure_digest


def test_template_gate_prices_build_execution_savings_and_shift():
    from rht_2d.economics import CostAwareController

    c = CostAwareController()
    c.record_local(utility=1, cost=0.45)
    c.record_build("cheap", 0.2)
    assert c.diagonal_gate("cheap") == "allow_explore"
    c.record_transfer("cheap", utility=1, cost=0.10)
    assert c.lifecycle_value("cheap") == pytest.approx(0.15)
    assert c.diagonal_gate("cheap") == "allow_positive"
    c.record_transfer("cheap", utility=1, cost=0.2)
    assert c.diagonal_gate("cheap", shift_risk=0.5) == "demote_expensive"
    c.record_build("heavy", 0.2)
    c.record_transfer("heavy", utility=1, cost=2)
    assert c.lifecycle_value("heavy") == pytest.approx(-1.75)
    assert c.diagonal_gate("heavy") == "demote_expensive"


def test_heavy_transfer_demotes_without_revocation_on_next_surface():
    from rht_2d.arenas import HyperProtoArena
    from rht_2d.wormholes import DiagonalInquiryTemplate

    arena = HyperProtoArena.build_standard_stream(101)
    engine = RHT2DEngine(arena, "full")
    built = engine.run_episode("ep_00")
    bridge, = [b for b in engine.graph.bridges.values() if isinstance(b, DiagonalInquiryTemplate)]
    template = engine.graph.nodes[bridge.target_id]
    assert built["diagonal_lifecycle_value"] == pytest.approx(-0.2)
    engine.controller.record_transfer(bridge.bridge_id, utility=2, cost=4, local_cost=0.5, local_utility=2)
    before = template.interface_fingerprint()
    local = engine.run_episode("ep_15")
    assert local["diagonal_gate_decision"] == "demote_expensive"
    assert local["diagonal_lifecycle_value"] < -0.5 and not local["diagonal_transfer"]
    assert local["optimal"] and "invent_probe_and_predicate" in local["calls"]
    assert template.status == EvidenceStatus.SUPPORTED_IN_SCOPE and template.interface_fingerprint() == before
    assert engine.graph.bridges[bridge.bridge_id] is bridge


def test_cached_expensive_probe_yields_to_one_billed_local_trial():
    from rht_2d.arenas import HyperEpisodeSpec, HyperProtoArena, HyperTask
    from rht_2d.wormholes import DiagonalInquiryTemplate

    class Transfer(_RepeatedControl):
        def propose_hypotheses_and_inquiries(self, bundle):
            return {
                "predicate_code": "def extract_features(p): return {'complete': False}",
                "solver_code": "def solve(p, f, r): return r['observations'][0]['actions']",
                "probe_code": "def run_probe(r, c): return {'resolved': r.step_batch(['a','b']).ok}",
                "bridge_code": "def check_bridge(r, p): return p['bridge_consistent']",
            }

        def abstract_diagonal_template(self, bundle):
            return {**bundle["programs"], "probe_code": """def run_probe(r, c):
    # Keep the transfer beyond the fixed lifecycle demotion threshold at Scheme 2A prices.
    for i in range(10):
        r.read_channel(c["channel_ids"][0])
    for i in range(5):
        if i:
            r.reset()
        r.step_batch(['a', 'b'])
    return {'resolved': True}
"""}

    tasks = [HyperTask(str(i), frozenset("ab"), 2) for i in range(2)]
    arena = HyperProtoArena([HyperEpisodeSpec(str(i), i, "one" if i < 2 else "two",
                                               tuple("abcd"), 2, 10, tasks,
                                               hidden_edge_mask=frozenset({"0", "1"})) for i in range(5)])
    engine = RHT2DEngine(arena, "full", Transfer())
    local, reuse, heavy, cheaper, final = [engine.run_episode(e) for e in arena.episode_ids()]
    assert all(row["optimal"] for row in (local, reuse, heavy, cheaper, final))
    assert heavy["diagonal_transfer"] and heavy["diagonal_gate_decision"] == "allow_explore"
    assert heavy["diagonal_lifecycle_value"] == pytest.approx(local["probe_cost"] - heavy["probe_cost"])
    assert heavy["diagonal_lifecycle_value"] < -0.5
    assert cheaper["diagonal_gate_decision"] == "demote_expensive"
    assert cheaper["probe_upgrade"]["promoted"] and not final.get("probe_upgrade")
    assert cheaper["probe_cost"] == final["probe_cost"] == reuse["probe_cost"] == 0.06
    assert not cheaper["llm_calls"] and not final["llm_calls"]
    bridge, = [b for b in engine.graph.bridges.values() if isinstance(b, DiagonalInquiryTemplate)]
    assert engine.graph.nodes[bridge.target_id].status == EvidenceStatus.SUPPORTED_IN_SCOPE


def test_erased_views_are_outside_passive_support_and_do_not_poison_fitting():
    arena = TxRecoveryArena([_transaction(i, undos=i, checkpoint_erased=i in {0, 2, 4}) for i in range(8)])
    engine = RHT2DEngine(arena, "full_no_diag", _ProbeThenPassive())
    rows = [engine.run_episode(eid) for eid in arena.episode_ids()]
    assert all(r["optimal"] for r in rows)
    candidate = _only_shadow_record(engine)
    assert candidate.fitted_episode_ids == {"ep_01", "ep_03"}
    assert candidate.prospective_episode_ids == {"ep_05", "ep_06"}
    assert rows[2]["shadow_candidates_active"] == 0 and not rows[2]["shadow_rejected"]
    assert rows[3]["shadow_candidates_active"] == 1 and not rows[3]["shadow_promoted"]
    assert rows[4]["shadow_candidates_active"] == 1 and not rows[4]["shadow_rejected"]
    # All three visible odd-undo cases agree. Only the next visible even
    # case provides the distinguishing order needed for promotion.
    assert rows[5]["shadow_candidates_active"] == 1 and not rows[5]["shadow_promoted"]
    assert rows[6]["shadow_promoted"] == 1 and rows[7]["evidence_source_class"] == "pure_passive"


def test_surprise_after_promotion_returns_to_probed_law_without_cold_start():
    solver = _PARITY.replace('features["d"]', '1')
    arena = TxRecoveryArena([_transaction(0), _transaction(1, 2), _transaction(2),
                             _transaction(3, undos=1), _transaction(4, undos=1)])
    engine = RHT2DEngine(arena, "full_no_diag", _ProbeThenPassive(solver))
    first, _, promoted, surprise, recovered = [engine.run_episode(e) for e in arena.episode_ids()]
    assert promoted["shadow_promoted"] == 1
    assert not surprise["optimal"] and surprise["solver_id"] != first["solver_id"]
    assert surprise["destructive_single_sample_promotion"] == 0 and surprise["llm_calls"] == 0
    assert recovered["optimal"] and recovered["solver_id"] == first["solver_id"]
    assert recovered["llm_calls"] == 0 and recovered["probe_cost"] == pytest.approx(0.09)


def test_same_predicate_can_be_promoted_independently_across_budgets():
    arena = TxRecoveryArena([_transaction(i, undos=i, probe_budget=4.0 if i % 2 else 10.0,
                                          state=1 if i // 2 % 2 else 2) for i in range(8)])
    engine = RHT2DEngine(arena, "full_no_diag", _ProbeThenPassive())
    rows = [engine.run_episode(e) for e in arena.episode_ids()]
    assert [r["shadow_promoted"] for r in rows] == [0, 0, 0, 0, 1, 1, 0, 0]
    assert rows[6]["solver_id"] != rows[7]["solver_id"]
    assert all(r["optimal"] and not r["probe_cost"] and not r["llm_calls"] for r in rows[6:])
    assert len(engine.graph.shadow_candidates) == 2


def test_shadow_does_not_revoke_a_separate_diagonal_template():
    class Transfer(_ProbeThenPassive):
        def abstract_diagonal_template(self, bundle):
            return bundle["programs"]

    arena = TxRecoveryArena([_transaction(0), _transaction(1, 2), _transaction(2),
                             replace(_transaction(3, 2), family_tag="other")])
    engine = RHT2DEngine(arena, "full", Transfer())
    rows = [engine.run_episode(e) for e in arena.episode_ids()]
    assert rows[2]["shadow_promoted"] == 1
    assert rows[3]["diagonal_transfer"] and rows[3]["optimal"]
    assert rows[3]["probe_cost"] > 0 and rows[3]["solver_id"] == rows[0]["solver_id"]
