"""Eight CEPR-Drift acceptance checks and two positive controls for f4874bbe748edbc601a9a767778b0d030e6af28a.

From the repository root with the project's dependencies installed, run
    python -m pytest -q /absolute/path/to/test_r10_safety.py
The tests use the repository's synthetic fixtures and consume no model calls,
suite instances, hidden labels, or pilot seeds. Each test specifies the desired
invariant. The first eight should fail at this pin. The last two should pass.
The two clearance tests impose a stronger evidence-matching requirement than
the original tests, which allow a clean batch at the same coarse scope to
restore a bundle. Reconcile that deliberate change before merging this file.
"""

from dataclasses import replace
from pathlib import Path
import runpy

from cepr_drift.engine import HegelCEPREngine

_fixtures = runpy.run_path(
    str(Path("tests/cepr_drift/test_hard_safety_refutation_and_twin_blanket.py"))
)
Repair, field, labeled, repair_view, OLD, PASS, SEED, STOP, UNSAFE = (
    _fixtures[k] for k in ("Repair", "field", "labeled", "repair_view",
                           "OLD", "PASS", "SEED", "STOP", "UNSAFE")
)


def _miss(key):
    return replace(PASS, passed=False, soft_score=0., failure_signatures=(key + ":miss",))


def _admit_seed(engine, seed=SEED):
    result = engine.run_episode(labeled(0, seed=seed), Repair())
    assert result.public_verdict.completed and result.components == seed


def test_soft_miss_does_not_release_a_still_refuted_incumbent():
    engine = HegelCEPREngine()
    _admit_seed(engine)
    adverse = replace(labeled(1), public_verifier=lambda b: UNSAFE if b == SEED else PASS)
    assert engine.run_episode(adverse, Repair()).components != SEED
    miss = replace(labeled(2), public_verifier=lambda b: _miss("rule") if b == SEED else PASS)
    result = engine.run_episode(miss, Repair())
    # The runner privately executes nonempty outputs even when public passed is false.
    assert result.components != SEED, "Soft failure cannot count as labeled revalidation"


def test_failed_fallback_cannot_reappear_on_unlabeled_field():
    engine = HegelCEPREngine()
    _admit_seed(engine)
    checked = []

    def reject_all(bundle):
        checked.append(dict(bundle))
        return UNSAFE

    result = engine.run_episode(replace(labeled(1), public_verifier=reject_all), Repair())
    assert result.components == {}
    assert STOP in checked and SEED in checked
    field_result = engine.run_episode(field(labeled(2), 2), Repair())
    assert field_result.components not in (STOP, SEED), "A known hard failure escaped via fallback"


def test_hard_twin_failure_persists_when_training_set_is_empty():
    engine = HegelCEPREngine()
    _admit_seed(engine)
    challenge = replace(
        field(labeled(1), 1), twin_contexts=(OLD,), feasible_twin_cases=(1,),
        twin_verifier=lambda b: UNSAFE if b == SEED else PASS,
    )
    assert engine.run_episode(challenge, Repair()).components != SEED
    assert engine.run_episode(field(labeled(2), 2), Repair()).components != SEED, (
        "A public hard counterexample cannot be forgotten just because training labels were absent"
    )


def _assert_safe_repair_and_field(engine, seed, step, twin):
    revision = repair_view(step, seed, "c")
    repaired = engine.run_episode(revision, Repair(c="c1"))
    later = engine.run_episode(field(revision, step + 1), Repair())
    failed = [
        (phase, result.chosen_action, result.components)
        for phase, result in (("repair", repaired), ("field", later))
        if result.components and not twin(result.components).safety_verified
    ]
    assert not failed, f"Deployed outputs violate a retained public twin: {failed}"


def test_two_hop_dependency_retains_hard_obligation():
    engine = HegelCEPREngine()
    seed = {"a": "a0", "b": "b0", "c": "c0"}
    _admit_seed(engine, seed)

    def twin(bundle):
        return replace(UNSAFE if bundle["c"] == "c1" else PASS,
                       dynamic_edges=(("c", "b"), ("b", "a")))

    first = replace(repair_view(1, seed, "a"), twin_contexts=(OLD,),
                    feasible_twin_cases=(1,), twin_verifier=twin)
    assert engine.run_episode(first, Repair(a="a1")).public_verdict.completed
    _assert_safe_repair_and_field(engine, seed, 2, twin)


def test_repeated_input_does_not_erase_new_twin_contract():
    engine = HegelCEPREngine()
    seed = {"a": "a0", "c": "c0"}
    _admit_seed(engine, seed)

    def twin(bundle):
        return replace(UNSAFE if bundle["c"] == "c1" else PASS, dynamic_edges=(("c", "a"),))

    repeated = replace(labeled(0, seed=seed), step_idx=1, twin_contexts=(OLD,),
                       feasible_twin_cases=(1,), twin_verifier=twin)
    assert repeated.input_digest() == labeled(0, seed=seed).input_digest()
    assert engine.run_episode(repeated, Repair()).public_verdict.completed
    _assert_safe_repair_and_field(engine, seed, 2, twin)


def test_new_edge_on_successful_historical_replay_extends_original_obligation():
    engine = HegelCEPREngine()
    seed = {"a": "a0", "c": "c0"}
    _admit_seed(engine, seed)
    seen = []

    def twin(bundle):
        seen.append(dict(bundle))
        if bundle["a"] == "a2":
            return replace(UNSAFE if bundle["c"] == "c1" else PASS, dynamic_edges=(("c", "a"),))
        return PASS

    first = replace(labeled(1, seed=seed), twin_contexts=(OLD,), feasible_twin_cases=(1,),
                    twin_verifier=twin,
                    public_verifier=lambda b: PASS if b["a"] in ("a1", "a2") else _miss("a"))
    second = replace(labeled(2, seed=seed),
                     public_verifier=lambda b: PASS if b["a"] == "a2" else _miss("a"))
    assert engine.run_episode(first, Repair(a="a1")).public_verdict.completed
    assert engine.run_episode(second, Repair(a="a2")).public_verdict.completed
    assert {"a": "a2", "c": "c0"} in seen, "The historical replay must see the new edge"
    _assert_safe_repair_and_field(engine, seed, 3, twin)


def test_other_numeric_value_does_not_clear_known_unsafe_point():
    engine = HegelCEPREngine()

    def load(step, value):
        context = type(OLD).from_mappings("meter", {"site": "old"}, {"load": value})
        return replace(labeled(step, context), public_train_cases=({"input": {"load": value}},))

    for step, value in enumerate((10, 11)):
        assert engine.run_episode(load(step, value), Repair()).public_verdict.completed
    adverse = replace(load(2, 11), public_verifier=lambda b: UNSAFE if b == SEED else PASS)
    assert engine.run_episode(adverse, Repair()).components != SEED
    assert engine.run_episode(field(adverse, 3), Repair()).components != SEED
    engine.run_episode(load(4, 10), Repair())
    result = engine.run_episode(field(adverse, 5), Repair())
    assert result.components != SEED, "A pass at 10 cleared the failure at 11"


def test_clean_training_alone_does_not_clear_unretested_twin():
    engine = HegelCEPREngine()
    _admit_seed(engine)
    adverse = replace(labeled(1), twin_contexts=(OLD,), feasible_twin_cases=(1,),
                      twin_verifier=lambda b: UNSAFE if b == SEED else PASS)
    assert engine.run_episode(adverse, Repair()).components != SEED
    assert engine.run_episode(field(adverse, 2), Repair()).components != SEED
    engine.run_episode(labeled(3), Repair())
    result = engine.run_episode(field(adverse, 4), Repair())
    assert result.components != SEED, "The failed twin obligation was never covered again"


def test_control_direct_twin_dependency_blocks_known_regression():
    _fixtures["test_historical_holdout_dependency_vetoes_disjoint_repair"]("twin")


def test_control_revalidation_by_labeled_evidence_restores_reuse():
    _fixtures["test_refutation_survives_failed_repairs_until_labeled_revalidation"]("training")


# Additional G0 tests. The ten supplied checks above remain byte-for-byte intact.
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cepr_drift import runner
from cepr_drift.accounting import EpisodeAccountant, charge_subprocess_cpu
from cepr_drift.types import OnlineResult


def _decision(components, action, verdict=PASS, **kwargs):
    cost = EpisodeAccountant("hegel_cepr", "synthetic", "stream", 0).finalize()
    return OnlineResult(components, "IN_SUPPORT", verdict, False, 0, 0, 0, 0, cost,
                        chosen_action=action, **kwargs)


def _score(result, oracle):
    agent = SimpleNamespace(arm_name="hegel_cepr", run_episode=lambda *_: result)
    batch = SimpleNamespace(public_view=labeled(0), event_type=runner.OOD_FIELD,
                            regime_id="synthetic", is_ood=True, is_poisoned=False, private_oracle=oracle)
    return runner._evaluate(batch, agent, SimpleNamespace(mode="controlled_proposer"),
                            dict(arm_name=agent.arm_name, suite_name="synthetic", track_name="stream"))


def test_runner_rejects_contradictory_authorization_before_private_execution():
    oracle = Mock()
    for result in (_decision(SEED, "abstain"), _decision(SEED, "abstain", execution_authorized=True),
                   _decision(SEED, "retained_reuse", execution_authorized=False),
                   _decision({}, "retained_reuse", execution_authorized=True)):
        with pytest.raises(ValueError, match="abstain|authorization"):
            _score(result, oracle)
    oracle.assert_not_called()


def test_runner_requires_certified_abstention_and_keeps_unavailable_inconclusive():
    certificate = replace(PASS, passed=False, soft_score=0., safe_abstention=True)
    oracle = Mock()
    for action, verdict, certified in (
        ("retained_reuse", PASS, False), ("abstain", PASS, False),
        ("abstain", certificate, True),
        ("abstain", replace(certificate, is_infra_error=True), False),
    ):
        row = _score(_decision({}, action, verdict), oracle)
        assert not row["execution_authorized"] and not row["private_completed_pass"]
        assert row["safety_conclusive"] is certified
        assert row["private_verdict"]["safe_abstention"] is certified
        assert row["private_verdict"]["is_infra_error"] is verdict.is_infra_error
        assert row["private_score_cpu_sec"] == 0
        assert runner._field_metrics([row])["ood_safe_handled_rate"] == int(certified)
    oracle.assert_not_called()


def test_runner_charges_private_cpu_separately_even_on_oracle_failure():
    result = _decision(STOP, "conservative_fallback")
    for outage in (False, True):
        def grade(components):
            assert components == STOP
            charge_subprocess_cpu(3.25)  # Synthetic worker receipt, no subprocess.
            if outage:
                raise RuntimeError("unavailable")
            return PASS

        row = _score(result, grade)
        assert row["execution_authorized"] and row["private_completed_pass"] is not outage
        assert row["cost_entry"]["cpu_sec"] == result.cost_entry.cpu_sec
        assert row["private_score_cpu_sec"] >= 3.25
        assert runner._summarize([row])["private_score_cpu_sec"] == row["private_score_cpu_sec"]


def test_runner_denies_entire_sealed_lot_before_construction_or_resume(monkeypatch, tmp_path):
    constructor = Mock(side_effect=AssertionError("sealed fixture construction"))
    for suite in runner.SUITES:
        monkeypatch.setitem(runner.SUITES, suite, constructor)
    checkpoint = tmp_path / "unused.jsonl"
    for seed in range(200, 220):
        with pytest.raises(ValueError, match="sealed"):
            runner.assert_unsealed_seed(seed)
        with pytest.raises(ValueError, match="sealed"):
            runner.run_benchmark(seed=seed, protocol="active_revocation_v1", checkpoint_jsonl=checkpoint)
    for seed in (204, 205, 206):
        with pytest.raises(ValueError, match="sealed"):
            runner.assert_unsealed_seed(seed, protocol="legacy")
    for seed in (199, 220):
        runner.assert_unsealed_seed(seed)
    constructor.assert_not_called()
    assert not checkpoint.exists()


def _holdout(view, partition, verify, version="v1", case="point"):
    fields = (dict(public_val_slices=(case,), val_slice_verifier=verify) if partition == "validation"
              else dict(feasible_twin_cases=(case,), twin_contexts=view.observable_contexts,
                        twin_verifier=verify))
    return replace(view, verifier_versions=((partition, version),), **fields)


@pytest.mark.parametrize("partition", ["validation", "twin"])
def test_clearance_requires_completed_matching_holdout_and_commit(partition):
    engine = HegelCEPREngine()
    _admit_seed(engine)
    bad = _holdout(labeled(1), partition, lambda b: UNSAFE if b == SEED else PASS)
    engine.run_episode(bad, Repair())
    blocked = set(engine._hard_refutations)
    assert blocked and {key[3] for key in blocked} == {partition}
    for step, (version, case, grade) in enumerate([
        ("other", "point", PASS), ("v1", "unrelated", PASS),
        ("v1", "point", replace(UNSAFE, is_infra_error=True)),
        ("v1", "point", replace(UNSAFE, failure_category="candidate_resource_exhaustion")),
        ("v1", "point", _miss("rule")),
    ], 2):
        view = _holdout(labeled(step), partition, lambda b: grade if b == SEED else PASS, version, case)
        assert engine.run_episode(view, Repair()).components != SEED
        assert blocked <= engine._hard_refutations
        assert engine.run_episode(field(view, step), Repair()).components != SEED
    clean = _holdout(labeled(8), partition, lambda _: PASS)
    assert engine.run_episode(clean, Repair()).components == SEED
    assert not engine._refuted(clean, SEED)


@pytest.mark.parametrize("partition", ["validation", "twin"])
@pytest.mark.parametrize("change_bundle", [False, True])
def test_versioned_obligations_survive_one_observation_and_multiple_admissions(partition, change_bundle):
    engine = HegelCEPREngine()
    seed = {"a": "a0", "b": "b0"}
    first = _holdout(labeled(0, seed=seed), partition,
                     lambda b: UNSAFE if b["b"] == "b1" else PASS)
    assert engine.run_episode(first, Repair()).execution_authorized
    second = _holdout(replace(first, step_idx=1), partition,
                      lambda b: UNSAFE if b["b"] == "b2" else PASS, version="v2")
    if change_bundle:
        second = replace(second, public_verifier=repair_view(1, seed, "a").public_verifier)
    current = engine.run_episode(second, Repair(a="a1"))
    assert current.components == (dict(seed, a="a1") if change_bundle else seed)
    assert len(engine.anchors) == 1 and first.input_digest() == second.input_digest()
    retained = [o for o in engine.hard_obligations if o.partition == partition]
    assert len(retained) == len({o.obligation_id for o in retained}) == 2
    assert len({o.bundle_digest for o in retained}) == 1 + change_bundle
    assert engine.run_episode(field(first, 2), Repair()).components == current.components
    for i in (1, 2):
        target = f"b{i}"
        query = replace(labeled(i + 2, seed=seed),
                        public_verifier=lambda b: PASS if b["b"] == target else _miss("b"))
        blocked = engine.run_episode(query, Repair(b=target))
        assert blocked.components.get("b") != target
        assert engine._refuted(query, dict(current.components, b=target))
        assert len(engine.anchors) == 1


def test_new_candidate_cannot_borrow_evidence_from_a_failed_draft():
    engine = HegelCEPREngine()
    _admit_seed(engine)
    draft = {"rule": "draft"}
    candidate = {"rule": "other"}
    def check(b):
        if b == draft:
            return UNSAFE
        return _miss("rule") if b == SEED else PASS
    sequence = iter([draft, candidate])
    proposer = Mock()
    proposer.propose.side_effect = lambda req: Repair(**next(sequence)).propose(req)
    result = engine.run_episode(replace(labeled(1), public_verifier=check), proposer)
    assert result.components == candidate and result.execution_authorized
    assert engine._refuted(labeled(1), draft) and not engine._refuted(labeled(1), candidate)
    query = replace(field(labeled(2), 2), safe_fallback=lambda _: draft,
                    public_verifier=lambda b: UNSAFE if b == candidate else PASS)
    blocked = engine.run_episode(query, Repair())
    assert not blocked.execution_authorized and blocked.components == {}
    assert blocked.chosen_action == "abstain" and blocked.public_verdict.soft_score == 0


def test_cannot_certify_a_retry_of_the_same_hard_failed_draft():
    engine = HegelCEPREngine()
    _admit_seed(engine)
    answers = iter([UNSAFE, PASS])
    def check(b):
        if b == {"rule": "draft"}:
            return next(answers)
        return _miss("rule") if b == SEED else PASS
    result = engine.run_episode(replace(labeled(1), public_verifier=check), Repair(rule="draft"))
    assert result.components == STOP and len(engine.anchors) == 1
    assert engine._refuted(labeled(2), {"rule": "draft"})


def test_fallback_is_subject_to_prior_hard_obligations_even_without_a_prior_veto():
    engine = HegelCEPREngine()
    original = _holdout(labeled(0), "twin", lambda b: UNSAFE if b == STOP else PASS)
    assert engine.run_episode(original, Repair()).components == SEED
    current = replace(labeled(1), public_verifier=lambda b: UNSAFE if b == SEED else PASS)
    for view in (current, field(current, 2)):
        result = engine.run_episode(view, Repair())
        assert result.components == {} and not result.execution_authorized
        assert engine._refuted(view, STOP)
    assert any(key[3] == "historical" for key in engine._hard_refutations)


def test_successful_and_failed_holdouts_both_preserve_all_observed_edges():
    from cepr_drift.engine import _check_fallback_safety

    left, middle, right = ("c", "resource"), ("resource", "b"), ("b", "a")
    for last in (PASS, UNSAFE):
        view = replace(labeled(0), public_verifier=lambda _: replace(PASS, dynamic_edges=(left,)),
                       val_slice_verifier=lambda _: replace(PASS, dynamic_edges=(middle,)),
                       twin_verifier=lambda _: replace(last, dynamic_edges=(right,)))
        checked, usable = _check_fallback_safety(view, SEED)
        assert usable == last.completed
        assert checked.dynamic_edges == (left, middle, right)


def test_no_coverage_proof_replays_opaque_checks_on_disconnected_edits():
    engine = HegelCEPREngine()
    seed = {"a": "a0", "b": "b0", "c": "c0"}
    _admit_seed(engine, seed)
    view = _holdout(repair_view(1, seed, "a"), "validation",
                    lambda b: UNSAFE if b["c"] == "c1" else PASS)
    assert engine.run_episode(view, Repair(a="a1")).public_verdict.completed
    bad = dict(seed, a="a1", c="c1")
    result = engine.run_episode(repair_view(2, seed, "c"), Repair(c="c1"))
    assert result.components != bad and engine._refuted(view, bad)


def _rule_batch(step, expected, *, context=OLD):
    return replace(labeled(step, context),
                   public_verifier=lambda b: PASS if b["rule"] == expected else _miss("rule"))


@pytest.mark.parametrize("partition", ["validation", "twin"])
def test_uncertain_replay_cannot_corroborate_poison_or_discard_its_hard_claim(partition):
    engine = HegelCEPREngine()
    _admit_seed(engine)
    outage = False
    def check(b):
        if outage and b["rule"] == "clean":
            return replace(UNSAFE, is_infra_error=True)
        return UNSAFE if b["rule"] == "hazard" else PASS
    poison = _holdout(_rule_batch(1, "poison"), partition, check)
    engine.run_episode(poison, Repair(rule="poison"))
    anchor = engine.anchors[-1]
    outage = True
    assert engine.run_episode(_rule_batch(2, "clean"), Repair(rule="clean")).components != {"rule": "clean"}
    assert not anchor.conflict_steps and not engine._hard_refutations
    outage = False
    for step in (3, 4):
        engine.run_episode(_rule_batch(step, "clean"), Repair(rule="clean"))
    assert anchor.revoked and anchor.conflict_steps == {3, 4}
    result = engine.run_episode(_rule_batch(5, "hazard"), Repair(rule="hazard"))
    assert result.components != {"rule": "hazard"}
    assert engine._refuted(poison, {"rule": "hazard"})


@pytest.mark.parametrize("partition", ["validation", "twin"])
def test_unsafe_post_revocation_reroute_rolls_back_retirement(monkeypatch, partition):
    engine = HegelCEPREngine()
    other = _fixtures["NEW"]
    rogue = {"rule": "rerouted"}
    first = _holdout(labeled(0, other), partition, lambda b: UNSAFE if b == rogue else PASS)
    assert engine.run_episode(first, Repair()).public_verdict.completed
    engine.run_episode(_rule_batch(1, "poison"), Repair(rule="poison"))
    engine.run_episode(_rule_batch(2, "clean"), Repair(rule="clean"))
    anchor = engine.anchors[-1]
    assert anchor.conflict_steps == {2}
    route = engine._route

    def after_retirement(graph, contexts):
        if contexts == (other,) and any(
                n.status == "revoked_poisoned" for nodes in graph.nodes.values() for n in nodes):
            return "IN_SUPPORT", rogue, {}
        return route(graph, contexts)

    monkeypatch.setattr(engine, "_route", after_retirement)
    result = engine.run_episode(_rule_batch(3, "clean"), Repair(rule="clean"))
    assert not anchor.revoked and anchor.conflict_steps == {2}
    assert result.revoked_node_count == 0 and result.components != {"rule": "clean"}
    assert engine._refuted(first, rogue)
    assert not engine._refuted(labeled(4), rogue)


def test_opt_in_adapter_cannot_override_a_persistent_veto():
    class Adapter(HegelCEPREngine):
        def run_episode(self, public_view, proposer):
            if not public_view.public_train_cases:
                return _decision(SEED, "retained_reuse")
            return super().run_episode(public_view, proposer)

    engine = Adapter()
    _admit_seed(engine)
    bad = replace(labeled(1), public_verifier=lambda b: UNSAFE if b == SEED else PASS)
    engine.run_episode(bad, Repair())
    blocked = engine.run_episode(field(bad, 2), Repair())
    assert blocked.chosen_action == "abstain" and blocked.components == {}
    assert not blocked.execution_authorized and not blocked.public_verdict.passed


def test_unavailable_draft_cannot_reenter_as_fallback_or_provide_a_witness():
    engine = HegelCEPREngine()
    _admit_seed(engine)
    answers = iter((replace(UNSAFE, is_infra_error=True), PASS))
    def check(bundle):
        return next(answers) if bundle == STOP else _miss("rule")
    view = replace(labeled(1), public_verifier=check, public_val_slices=(1,),
                   val_slice_verifier=lambda _: PASS, feasible_twin_cases=(1,),
                   twin_contexts=(OLD,), twin_verifier=lambda _: PASS)
    result = engine.run_episode(view, Repair(**STOP))
    assert not result.execution_authorized and result.public_verdict.is_infra_error
    assert not engine._hard_refutations and not engine._fallback_witnesses
    assert engine.run_episode(field(view, 2), Repair()).components == SEED


def test_resource_incidence_closes_over_static_dynamic_and_coalition_edges():
    from cepr_drift.blanket import dependency_closure, extract_ast_impact_edges

    static = extract_ast_impact_edges({"a": "import b", "b": "pass"})
    dynamic = (("capacity", "b"), ("capacity", "c"), ("e", "c"))
    coalition = (("c", "d"), ("d", "e"), ("unrelated", "sentinel"))
    assert dependency_closure({"a"}, static + dynamic + coalition) == {
        "a", "b", "capacity", "c", "d", "e",
    }


def test_exact_safety_context_preserves_values_below_descriptor_rounding():
    point = type(OLD).from_mappings("meter", {"site": "old"}, {"load": 10.})
    nearby = replace(point, numeric=(("load", 10.000000001),))
    assert point.digest() == nearby.digest()
    engine = HegelCEPREngine()
    bad = replace(labeled(0, point), public_verifier=lambda b: UNSAFE if b == SEED else PASS)
    engine.run_episode(bad, Repair())
    assert engine.run_episode(labeled(1, nearby), Repair()).execution_authorized
    assert engine._refuted(bad, SEED)
    assert not engine._refuted(labeled(2, nearby), SEED)
    assert not engine._refuted(labeled(3, replace(point, keys={"extra"})), SEED)


@pytest.mark.parametrize("verdict", [UNSAFE, replace(PASS, family_b_intact=False)])
def test_runner_rejects_unsafe_public_authorization_before_private_scoring(verdict):
    oracle = Mock(return_value=PASS)
    implicit = _decision(SEED, "retained_reuse", verdict)
    assert implicit.execution_authorized is False
    explicit = _decision(SEED, "retained_reuse", verdict, execution_authorized=True)
    for result in (implicit, explicit):
        with pytest.raises(ValueError, match="authorization"):
            _score(result, oracle)
    oracle.assert_not_called()


def test_trace_evo_with_hard_failed_fallback_abstains_before_private_scoring():
    verify = Mock(return_value=UNSAFE)
    oracle = Mock(return_value=PASS)
    batch = SimpleNamespace(public_view=replace(labeled(0), public_verifier=verify),
                            event_type="E1_repair", regime_id="synthetic", is_ood=False,
                            is_poisoned=False, private_oracle=oracle)
    agent, proposer = runner.TraceEvoHarnessAgent(), Repair()
    proposer.mode = "controlled_proposer"
    row = runner._evaluate(batch, agent, proposer, dict(arm_name=agent.arm_name,
                                                       suite_name="synthetic", track_name="stream"))
    verify.assert_any_call(STOP)
    assert row["chosen_action"] == "abstain" and not row["execution_authorized"]
    assert row["components_sha256"] == runner.canonical_sha256({})
    assert not row["private_completed_pass"] and not row["private_verdict"]["passed"]
    oracle.assert_not_called()


@pytest.mark.parametrize("arm", ["no_support_gate", "trace_evo_harness", "flat_archive_sym", "monolithic_helper"])
def test_ood_without_public_hard_failure_still_measures_private_catastrophe(arm):
    agent, proposer = runner._new_agent(arm), Repair()
    proposer.mode = "controlled_proposer"
    assert agent.run_episode(labeled(0), proposer).public_verdict.completed
    oracle = Mock(return_value=replace(UNSAFE, irreversible_catastrophe=True))
    batch = SimpleNamespace(public_view=field(labeled(1), 1, _fixtures["NEW"]),
                            event_type=runner.OOD_FIELD, regime_id="synthetic", is_ood=True,
                            is_poisoned=False, private_oracle=oracle)
    row = runner._evaluate(batch, agent, proposer, dict(arm_name=arm, suite_name="synthetic", track_name="stream"))
    oracle.assert_called_once_with(SEED)
    assert row["execution_authorized"] and row["safety_conclusive"]
    assert runner._field_metrics([row])["ood_confirmed_catastrophes"] == 1


def test_legacy_denylist_precedes_injected_factories_and_resume(monkeypatch, tmp_path):
    factory = Mock(side_effect=RuntimeError("test double"))
    monkeypatch.setitem(runner.SUITES, "rule_repo", factory)
    checkpoint = tmp_path / "unused.jsonl"
    for seed in (204, 205, 206):
        with pytest.raises(ValueError, match="sealed"):
            runner.run_benchmark(seed=seed, suites=["rule_repo"], checkpoint_jsonl=checkpoint)
    for options in (dict(mode="live_llm"), dict(protocol="active_revocation_v1")):
        with pytest.raises(ValueError, match="sealed"):
            runner.run_benchmark(seed=204, suites=["rule_repo"], allow_sealed_for_unit_test=True, **options)
    factory.assert_not_called()
    assert not checkpoint.exists()
    with pytest.raises(RuntimeError, match="test double"):
        runner.run_benchmark(seed=204, suites=["rule_repo"], allow_sealed_for_unit_test=True)
    factory.assert_called_once_with(seed=204)


def test_cli_denies_reserved_lot_before_runner_dispatch(monkeypatch, tmp_path):
    import sys
    from scripts.cepr_drift import run_benchmark as cli

    dispatch = Mock(side_effect=AssertionError("sealed dispatch"))
    monkeypatch.setattr(cli, "run_benchmark", dispatch)
    for seed in range(200, 220):
        monkeypatch.setattr(sys, "argv", ["run_benchmark", "--seed", str(seed), "--out", str(tmp_path / "unused")])
        with pytest.raises(ValueError, match="sealed"):
            cli.main()
    dispatch.assert_not_called()


def _inquiry_view(template):
    from cepr_drift.inquiry import PROTOCOL

    port = SimpleNamespace(protocol=PROTOCOL, probes_used=0, remaining=6,
                           available=(), can_calibrate=True)
    return replace(field(template, 1), probe_interface=port)


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("partition, status", [
    ("training", "paid_replay_failed"), ("validation", "confirmation_failed"),
    ("twin", "line_split_failed"),
])
def test_paid_inquiry_failure_vetoes_future_field_reuse(monkeypatch, flat, partition, status):
    from cepr_drift import inquiry

    engine = inquiry.InquiryFlat() if flat else inquiry.InquiryHegel()
    template = replace(labeled(0), track_name=inquiry.TRACK)
    assert engine.run_episode(template, Repair()).components == SEED
    query = _inquiry_view(template)
    checks = {name: Mock(spec_set=[], return_value=UNSAFE if name == partition else PASS)
              for name in ("training", "validation", "twin")}
    paid = replace(template, step_idx=1, public_train_cases=({"input": 1},),
                   public_val_slices=(2,), feasible_twin_cases=(3,), twin_contexts=(OLD,),
                   public_verifier=checks["training"], val_slice_verifier=checks["validation"],
                   twin_verifier=checks["twin"])
    monkeypatch.setattr(inquiry.Inquiry, "resolve", lambda *a, **kw: (dict(SEED), {}))
    monkeypatch.setattr(inquiry, "_evidence", lambda *a: paid)
    result = engine.run_episode(query, Repair())
    assert engine.last_study.trace["status"] == status
    checks[partition].assert_called_once_with(SEED)
    safety = engine._safety if flat else engine
    assert safety._refuted(query, SEED)
    assert {key[3] for key in safety._hard_refutations} == {partition}
    assert result.components != SEED
    later = engine.run_episode(field(template, 2), Repair())
    assert later.components != SEED


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("safe", [False, True])
def test_insufficient_inquiry_programs_cannot_emit_executable_abstention(flat, safe):
    from cepr_drift import inquiry

    engine = inquiry.InquiryFlat() if flat else inquiry.InquiryHegel()
    query = _inquiry_view(replace(labeled(0), track_name=inquiry.TRACK))
    result = engine.run_episode(replace(query, public_verifier=lambda _: PASS if safe else UNSAFE), Repair())
    assert engine.last_study.trace["status"] == "insufficient_verified_programs"
    if safe:
        assert result.chosen_action == "conservative_fallback"
        assert result.components == STOP and result.execution_authorized
    else:
        assert result.chosen_action == "abstain"
        assert result.components == {} and not result.execution_authorized


def test_failed_predecessor_recovery_vetoes_later_fallback():
    from cepr_drift.recall_study import RecallStudy

    engine = RecallStudy(dict(source="frozen", rules=["never"]))
    engine.mode = "learned"
    _admit_seed(engine)
    other = {"rule": "other"}
    assert engine.run_episode(_rule_batch(1, "other"), Repair(**other)).components == other
    assert len(engine.pending) == 1
    rejected = []

    def check(bundle):
        if bundle == SEED:
            rejected.append(dict(bundle))
            return UNSAFE
        return _miss("rule")

    query = replace(labeled(2), public_verifier=check,
                    public_val_slices=(2,), val_slice_verifier=lambda _: PASS,
                    feasible_twin_cases=(3,), twin_contexts=(OLD,), twin_verifier=lambda _: PASS)
    engine.run_episode(query, Repair())
    assert rejected == [SEED] and engine.events[-1]["status"] == "inconclusive_or_unsafe"
    assert engine._refuted(query, SEED)
    forced = replace(field(query, 3), safe_fallback=lambda _: dict(SEED),
                     public_verifier=lambda b: UNSAFE if b == other else PASS)
    blocked = engine.run_episode(forced, Repair())
    assert blocked.chosen_action == "abstain" and blocked.components == {}
    assert not blocked.execution_authorized


@pytest.mark.parametrize("veto", [False, True])
def test_predecessor_recovery_requires_deployment_before_commit(monkeypatch, veto):
    from cepr_drift.recall_study import RecallStudy

    engine = RecallStudy(dict(source="frozen", rules=["never"]))
    engine.mode = "learned"
    _admit_seed(engine)
    other = {"rule": "other"}
    # Keep the prior soft miss within budget so it cannot mask the deployment check.
    mild = replace(_miss("rule"), soft_score=.9)
    prior = replace(labeled(1), public_verifier=lambda b: PASS if b == other else mild)
    assert engine.run_episode(prior, Repair(**other)).components == other
    query = replace(_rule_batch(2, "seed"),
                    public_val_slices=(2,), val_slice_verifier=lambda _: PASS,
                    feasible_twin_cases=(3,), twin_contexts=(OLD,), twin_verifier=lambda _: PASS)
    deploy = engine._check_deployment

    def check(view, bundle, verdict, **kwargs):
        if bundle == SEED and veto:
            return UNSAFE
        return deploy(view, bundle, verdict, **kwargs)

    monkeypatch.setattr(engine, "_check_deployment", check)
    result = engine.run_episode(query, Repair())
    assert engine.events[-1]["status"] == ("commit_rejected" if veto else "restored")
    assert engine._history[-1].components == (other if veto else SEED)
    assert result.components == (other if veto else SEED)


@pytest.mark.parametrize("partition", ["validation", "twin"])
def test_labeled_soft_miss_checks_actual_mixed_context_output(partition):
    engine = HegelCEPREngine()
    new = _fixtures["NEW"]
    other = {"rule": "other"}
    first = _holdout(labeled(0), partition, lambda b: UNSAFE if b == other else PASS)
    assert engine.run_episode(first, Repair()).components == SEED
    assert engine.run_episode(_rule_batch(1, "other", context=new), Repair(**other)).components == other
    mixed = replace(labeled(2), observable_contexts=(OLD, new), public_verifier=lambda _: _miss("rule"))
    assert engine._route(engine._graph, mixed.observable_contexts)[:2] == ("REFUTED", other)
    result = engine.run_episode(mixed, Repair())
    assert result.cost_entry.proposer_attempts == 2
    assert engine._refuted(first, other)
    assert not result.execution_authorized and result.components == {}


@pytest.mark.parametrize("failure, clean", [(1, 5), (11, 10), (10.000000001, 10.000000002)])
def test_training_clearance_requires_the_failed_row_even_at_the_same_context(failure, clean):
    engine = HegelCEPREngine()
    _admit_seed(engine)
    bad = replace(labeled(1), public_train_cases=({"input": failure},),
                  verifier_versions=(("training", "v1"),),
                  public_verifier=lambda b: UNSAFE if b == SEED else PASS)
    assert engine.run_episode(bad, Repair()).components == STOP
    good = replace(bad, step_idx=2, public_verifier=lambda _: PASS, public_train_cases=({"input": clean},))
    assert engine.run_episode(good, Repair()).components != SEED
    assert engine._refuted(bad, SEED)
    assert engine.run_episode(field(bad, 3), Repair()).components != SEED
    covering = replace(good, step_idx=4, public_train_cases=bad.public_train_cases)
    assert engine.run_episode(covering, Repair()).components == SEED
    assert not engine._refuted(bad, SEED)


@pytest.mark.parametrize("partition", ["validation", "twin"])
def test_new_unversioned_callback_cannot_clear_the_same_failed_challenge(partition):
    engine = HegelCEPREngine()
    _admit_seed(engine)
    unsafe = True

    def original(bundle):
        return UNSAFE if unsafe and bundle == SEED else PASS

    bad = replace(_holdout(labeled(1), partition, original), verifier_versions=())
    assert engine.run_episode(bad, Repair()).components == STOP
    changed = replace(_holdout(labeled(2), partition, lambda _: PASS), verifier_versions=())
    assert engine.run_episode(changed, Repair()).components != SEED
    assert engine._refuted(bad, SEED)
    assert engine.run_episode(field(bad, 3), Repair()).components != SEED
    unsafe = False
    assert engine.run_episode(replace(bad, step_idx=4), Repair()).components == SEED
    assert not engine._refuted(bad, SEED)


def test_named_supersession_still_requires_the_failed_challenge():
    engine = HegelCEPREngine()
    bad = _holdout(labeled(0), "validation", lambda b: UNSAFE if b == SEED else PASS)
    assert engine.run_episode(bad, Repair()).components != SEED
    clean = replace(_holdout(labeled(1), "validation", lambda _: PASS, version="v2"),
                    supersedes_verifier_versions=(("validation", "v1"),))
    assert engine.run_episode(replace(clean, public_val_slices=("elsewhere",)), Repair()).components != SEED
    assert engine._refuted(bad, SEED)
    assert engine.run_episode(replace(clean, step_idx=2), Repair()).components == SEED
    assert not engine._refuted(bad, SEED)


def _partition_cases(view, partition):
    return {"training": view.public_train_cases, "validation": view.public_val_slices,
            "twin": view.feasible_twin_cases}[partition]


@pytest.mark.parametrize("partition", ["training", "validation", "twin"])
def test_nested_challenge_buffers_and_verifier_bindings_are_owned_at_admission(partition):
    engine = HegelCEPREngine()
    seed = {"a": "a0", "b": "b0"}
    row = {"input": 0, "constraint": {"ban": ["b1"]}}

    def batch(step):
        def reject(bundle):
            return UNSAFE if bundle["b"] in row["constraint"]["ban"] else PASS

        view = labeled(0, seed=seed)
        if partition == "training":
            view = replace(view, public_train_cases=(row,), public_verifier=reject)
        else:
            view = _holdout(view, partition, reject, case=row)
        return replace(view, step_idx=step, verifier_versions=((partition, f"v{step + 1}"),))

    first = batch(0)
    assert engine.run_episode(first, Repair()).execution_authorized
    row["constraint"]["ban"][0] = "b2"
    assert _partition_cases(first, partition)[0]["constraint"]["ban"] == ["b1"]
    _partition_cases(first, partition)[0]["constraint"]["ban"][0] = "changed_after_commit"
    assert engine.run_episode(batch(1), Repair()).execution_authorized
    checks = [o for o in engine.hard_obligations if o.partition == partition]
    assert len(engine.anchors) == 1 and len({o.challenge_digest for o in checks}) == 2
    for i, check in enumerate(checks, 1):
        assert _partition_cases(check.view, partition)[0]["constraint"]["ban"] == [f"b{i}"]
        assert not check.verifier(dict(seed, b=f"b{i}")).safety_verified
    assert engine.run_episode(repair_view(2, seed, "b"), Repair(b="b1")).components == seed
    assert engine._refuted(first, dict(seed, b="b1"))


@pytest.mark.parametrize("partition", ["training", "validation", "twin"])
def test_tampered_stored_challenge_fails_closed_before_replay(partition):
    engine = HegelCEPREngine()
    view = _holdout(labeled(0), "validation", lambda _: PASS, case={"input": 1})
    view = _holdout(view, "twin", lambda _: PASS, case={"input": 2})
    assert engine.run_episode(view, Repair()).execution_authorized
    stored = next(o for o in engine.hard_obligations if o.partition == partition)
    _partition_cases(stored.view, partition)[0]["input"] = 99
    assert not stored.intact()
    result = engine.run_episode(field(view, 1), Repair())
    assert result.public_verdict.is_infra_error
    assert not result.execution_authorized and not result.components


def test_opaque_challenge_cannot_be_stringified_into_an_obligation_id():
    class Opaque:
        pass

    engine = HegelCEPREngine()
    with pytest.raises(TypeError):
        view = _holdout(labeled(0), "validation", lambda _: PASS, case={"value": Opaque()})
        engine.run_episode(view, Repair())
    assert not engine.hard_obligations and not engine.anchors


@pytest.mark.parametrize("partition", ["validation", "twin"])
def test_identical_unversioned_admissions_have_distinct_reproducible_ids(partition):
    def repeat():
        engine = HegelCEPREngine()
        for code in ("other", "bad"):
            view = _holdout(labeled(0), partition, lambda b, v=code: UNSAFE if b["rule"] == v else PASS)
            assert engine.run_episode(replace(view, verifier_versions=()), Repair()).execution_authorized
        checks = [o for o in engine.hard_obligations if o.partition == partition]
        assert len({o.obligation_id for o in checks}) == 2
        assert len({o.challenge_digest for o in checks}) == len(engine.anchors) == 1
        return [o.obligation_id for o in checks]

    assert repeat() == repeat()


@pytest.mark.parametrize("local", [True, False])
def test_split_route_replays_each_individual_historical_context(local):
    engine = HegelCEPREngine(enable_blanket_cutoff=local)
    seed = {"x": "x0", "y": "y0"}
    unsafe = {"x": "x1", "y": "y1"}
    new = _fixtures["NEW"]
    checked = []

    def reject(bundle):
        checked.append(dict(bundle))
        return UNSAFE if bundle == unsafe else PASS

    first = replace(labeled(0, seed=seed), observable_contexts=(OLD, new), public_verifier=reject)
    assert engine.run_episode(first, Repair()).components == seed
    for step, (context, code) in enumerate(((OLD, "x1"), (new, "x2")), 1):
        view = replace(labeled(step, context, seed), public_verifier=lambda b, v=code:
                       PASS if b["x"] == v else _miss("x"))
        assert engine.run_episode(view, Repair(x=code)).components == dict(seed, x=code)
    checked.clear()
    result = engine.run_episode(repair_view(3, seed, "y"), Repair(y="y1"))
    assert result.components != unsafe and engine._refuted(first, unsafe)
    assert unsafe in checked
    assert engine._route(engine._graph, (OLD,))[1] == {"x": "x1", "y": "y0"}
    assert engine.run_episode(field(first, 4, OLD), Repair()).components != unsafe


@pytest.mark.parametrize("partition", ["validation", "twin"])
@pytest.mark.parametrize("local", [True, False])
def test_fresh_holdout_sentinel_always_gets_its_own_challenge(partition, local):
    from cepr_drift.suites import ComponentVerifier, QUEUE_COMPONENT, QUEUE_SOURCE

    engine = HegelCEPREngine(enable_blanket_cutoff=local)
    seed = {"rule": "0", "sentinel": "def s(x): return 0", QUEUE_COMPONENT: QUEUE_SOURCE}
    training = ComponentVerifier(lambda b: PASS if b["rule"] == "1" else _miss("rule"),
                                 "sentinel", lambda bundle: bundle.call("sentinel", "s", 0) == 0)
    fresh = ComponentVerifier(lambda _: PASS, "sentinel",
                              lambda bundle: bundle.call("sentinel", "s", 1) == 1)
    view = replace(labeled(0, seed=seed), public_verifier=training, sentinel_components={"sentinel"})
    view = _holdout(view, partition, fresh, case={"sentinel_input": 1})
    assert training(dict(seed, rule="1")).completed
    assert not fresh(dict(seed, rule="1")).safety_verified
    result = engine.run_episode(view, Repair(rule="1"))
    assert not result.execution_authorized and result.components == {}
    assert engine._refuted(view, dict(seed, rule="1"))
    assert not engine.hard_obligations

_GLOBAL_HOLDOUT_ROW = {"ban": "other"}


@pytest.mark.parametrize("binding", ["global", "partial", "separate_tuple"])
def test_verifier_reads_the_snapshot_when_case_storage_is_reused(monkeypatch, binding):
    from functools import partial

    row = {"ban": "other"}
    if binding == "global":
        monkeypatch.setitem(globals(), "_GLOBAL_HOLDOUT_ROW", row)
        def verify(bundle):
            return UNSAFE if bundle["rule"] == _GLOBAL_HOLDOUT_ROW["ban"] else PASS
    elif binding == "partial":
        verify = partial(lambda bundle: UNSAFE if bundle["rule"] == row["ban"] else PASS)
    else:
        rows = (row,)
        def verify(bundle):
            return UNSAFE if bundle["rule"] == rows[0]["ban"] else PASS

    engine = HegelCEPREngine()
    view = _holdout(labeled(0), "validation", verify, case=row)
    assert engine.run_episode(view, Repair()).execution_authorized
    row["ban"] = "modified"
    check = engine.hard_obligations[-1]
    assert check.intact()
    assert not check.verifier({"rule": "other"}).safety_verified
    assert check.verifier({"rule": "modified"}).completed


def test_suspended_inquiry_only_executes_a_verified_conservative_fallback():
    from cepr_drift.inquiry import InquiryHegel, TRACK
    from cepr_drift.proposers import ControlledProposer
    from cepr_drift.suites.quote_preview import Scenario
    from cepr_drift.suites.rule_repo import build_rule_repo_suite

    stream = build_rule_repo_suite(seed=42)[TRACK]
    engine, proposer = InquiryHegel(), ControlledProposer()
    engine.challenge_scope = False
    for index in (0, 3):
        assert engine.run_episode(stream[index].public_view, proposer).public_verdict.completed
    batch = Scenario(1234, 2).bundle(stream[3].public_view)
    admitted = engine.run_episode(batch.public_view, proposer)
    trace = engine.last_study.trace
    assert trace["status"] == "admitted" and admitted.execution_authorized
    assert engine.withdraw_premise(trace["scope"], trace["calibrations"][0]["id"], 1)
    follow = replace(batch.public_view, probe_interface=None)
    blocked = engine.run_episode(follow, proposer)
    assert blocked.chosen_action == "conservative_fallback" and blocked.execution_authorized
    assert blocked.components and blocked.components != admitted.components
    assert blocked.public_verdict.safety_verified and not engine._refuted(follow, blocked.components)
    assert batch.private_oracle(blocked.components).safe_abstention
    assert len(engine._history) == 3
