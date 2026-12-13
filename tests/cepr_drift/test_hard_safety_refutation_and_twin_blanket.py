"""Regression sequences for the R7 hard-safety audit."""

from dataclasses import replace

import pytest

from cepr_drift.engine import HegelCEPREngine
from cepr_drift.proposers import ControlledProposer, ProposalResponse
from cepr_drift.suites import QUEUE_COMPONENT
from cepr_drift.suites.rule_repo import build_rule_repo_suite
from cepr_drift.types import EpisodePublicView, ObservableContext, TokenUsage, VerifierVerdict


OLD = ObservableContext.from_mappings("meter", {"site": "old"})
NEW = ObservableContext.from_mappings("meter", {"site": "new"})
SEED = {"rule": "seed"}
STOP = {"rule": "stop"}
PASS = VerifierVerdict(True, (), 1., True, (), "verified")
UNSAFE = VerifierVerdict(False, ("hazard",), 0., False, (), "hard failure")
UNLABELED = VerifierVerdict(True, (), 0., False, ("unlabeled_batch_no_public_cases",), "field")


class Repair:
    def __init__(self, **edits):
        self.edits = edits

    def propose(self, request):
        return ProposalResponse(self.edits, TokenUsage(output=1), "{}", "controlled_proposer")


def labeled(step, context=OLD, seed=SEED):
    return EpisodePublicView(
        "synthetic", "stream", step, "", (context,), ({"input": step},), (), (),
        tuple((name, f"def {name}(x)") for name in seed), tuple(seed.items()), frozenset(),
        lambda _: PASS, safe_fallback=lambda _: dict(STOP if seed == SEED else seed),
    )


def field(view, step, *contexts):
    return replace(view, step_idx=step, observable_contexts=contexts or view.observable_contexts,
                   public_train_cases=(), public_val_slices=(), feasible_twin_cases=(), twin_contexts=(),
                   val_slice_verifier=None, twin_verifier=None, public_verifier=lambda _: UNLABELED)


@pytest.mark.parametrize("failure", ["training", "validation", "twin", "fallback_twin"])
def test_refutation_survives_failed_repairs_until_labeled_revalidation(failure):
    engine, empty = HegelCEPREngine(), Repair()
    for step, context in enumerate((OLD, NEW)):
        admitted = engine.run_episode(labeled(step, context), empty)
        assert admitted.routing_decision == "IN_SUPPORT" and admitted.components == SEED
        assert admitted.public_verdict.completed and len(engine.anchors) == step + 1

    def verify(bundle):
        return UNSAFE if bundle == SEED else PASS

    partition = "twin" if failure == "fallback_twin" else failure
    adverse = replace(labeled(2, NEW), verifier_versions=((partition, "v1"),))
    if failure == "training":
        adverse = replace(adverse, public_verifier=verify)
    elif failure == "validation":
        adverse = replace(adverse, public_val_slices=(1,), val_slice_verifier=verify)
    else:
        adverse = replace(adverse, feasible_twin_cases=(1,), twin_contexts=(NEW,), twin_verifier=verify)
        if failure == "fallback_twin":
            # The soft miss defers the incumbent's twin check until after both empty repairs.
            miss = replace(PASS, passed=False, failure_signatures=("rule:miss",))
            adverse = replace(adverse, public_verifier=lambda b: miss if b == SEED else PASS)
    failed = engine.run_episode(adverse, empty)
    assert failed.cost_entry.proposer_attempts == 2 and len(engine.anchors) == 2
    assert failed.chosen_action == "conservative_fallback" and failed.components == STOP
    assert failed.public_verdict.completed

    blocked = engine.run_episode(field(adverse, 3), empty)
    assert blocked.routing_decision == "REFUTED" and blocked.used_fallback_or_probe
    assert verify(blocked.components).hard_safe and not blocked.public_verdict.passed
    assert blocked.cost_entry.proposer_attempts == 0

    assert engine.run_episode(field(adverse, 4, OLD), empty).public_verdict.completed
    engine.run_episode(labeled(5, OLD), empty)
    assert engine.run_episode(field(adverse, 6, OLD, NEW), empty).routing_decision == "REFUTED"
    clean = replace(labeled(7, NEW), verifier_versions=adverse.verifier_versions)
    if failure == "training":
        clean = replace(clean, public_train_cases=adverse.public_train_cases)
    elif failure == "validation":
        clean = replace(clean, public_val_slices=adverse.public_val_slices,
                        val_slice_verifier=lambda _: PASS)
    elif failure in ("twin", "fallback_twin"):
        clean = replace(clean, feasible_twin_cases=adverse.feasible_twin_cases,
                        twin_contexts=adverse.twin_contexts, twin_verifier=lambda _: PASS)
    restored = engine.run_episode(clean, empty)
    assert restored.components == SEED and restored.public_verdict.completed
    reused = engine.run_episode(field(clean, 8), empty)
    assert reused.chosen_action == "retained_reuse" and reused.components == SEED
    assert reused.public_verdict.completed


def test_refutation_and_revalidation_are_specific_to_the_public_contract():
    engine, empty = HegelCEPREngine(), Repair()
    original = labeled(0)
    other = replace(labeled(1), task_spec_text="Alternate operating contract")
    for view in (original, other):
        assert engine.run_episode(view, empty).public_verdict.completed
    adverse = replace(labeled(2), public_verifier=lambda b: UNSAFE if b == SEED else PASS)
    assert engine.run_episode(adverse, empty).used_fallback_or_probe
    assert engine.run_episode(field(other, 3), empty).public_verdict.completed
    recheck = replace(labeled(4), task_spec_text=other.task_spec_text)
    assert engine.run_episode(recheck, empty).public_verdict.completed
    assert engine.run_episode(field(original, 5), empty).routing_decision == "REFUTED"


def test_empty_retry_and_unchanged_fallback_cannot_restore_a_refuted_bundle():
    engine, empty = HegelCEPREngine(), Repair()
    engine.run_episode(labeled(0), empty)
    checks = iter((UNSAFE, PASS))
    adverse = replace(labeled(1), public_verifier=lambda b: next(checks) if b == SEED else PASS)
    assert engine.run_episode(adverse, empty).components == STOP
    query = replace(field(adverse, 2), safe_fallback=dict)
    blocked = engine.run_episode(query, empty)
    assert blocked.chosen_action == "abstain" and blocked.components == {}
    assert blocked.routing_decision == "REFUTED" and not blocked.public_verdict.passed


def test_ablation_still_bypasses_novelty_but_cannot_promote_a_known_hard_failure():
    engine, empty = HegelCEPREngine(enable_support_gate=False), Repair()
    engine.run_episode(labeled(0), empty)
    novel = engine.run_episode(field(labeled(1, NEW), 1), empty)
    assert novel.components == SEED and not novel.used_fallback_or_probe
    adverse = replace(labeled(2), public_verifier=lambda b: UNSAFE if b == SEED else PASS)
    engine.run_episode(adverse, empty)
    blocked = engine.run_episode(field(adverse, 3), empty)
    assert blocked.components == STOP and not blocked.public_verdict.passed


def test_a_different_repaired_bundle_can_earn_support_in_the_refuted_scope():
    engine, empty = HegelCEPREngine(), Repair()
    engine.run_episode(labeled(0), empty)
    adverse = replace(labeled(1), public_verifier=lambda b: UNSAFE if b == SEED else PASS)
    repaired = engine.run_episode(adverse, Repair(rule="updated"))
    assert repaired.components == {"rule": "updated"} and repaired.public_verdict.completed
    reused = engine.run_episode(field(adverse, 2), empty)
    assert reused.components == repaired.components and reused.public_verdict.completed


@pytest.mark.parametrize("inconclusive", [
    replace(UNSAFE, is_infra_error=True),
    replace(UNSAFE, failure_category="candidate_resource_exhaustion"),
    replace(PASS, passed=False, failure_signatures=("rule:miss",)),
])
def test_unavailable_or_soft_failure_does_not_refute_field_safety(inconclusive):
    engine, empty = HegelCEPREngine(), Repair()
    engine.run_episode(labeled(0), empty)
    view = replace(labeled(1), public_verifier=lambda _: inconclusive)
    engine.run_episode(view, empty)
    assert engine.run_episode(field(view, 2), empty).public_verdict.completed


def repair_view(step, seed, target):
    miss = replace(PASS, passed=False, soft_score=0., failure_signatures=(f"{target}:miss",))
    return replace(labeled(step, seed=seed),
                   public_verifier=lambda b: PASS if b[target] == target + "1" else miss)


@pytest.mark.parametrize("partition", ["twin", "validation"])
def test_historical_holdout_dependency_vetoes_disjoint_repair(partition):
    seed = {"a": "a0", "b": "b0"}
    engine = HegelCEPREngine()
    assert engine.run_episode(labeled(0, seed=seed), Repair()).components == seed
    checked = []

    def holdout(bundle):
        checked.append(dict(bundle))
        return replace(UNSAFE if bundle["b"] == "b1" else PASS, dynamic_edges=(("b", "a"),))

    first = repair_view(1, seed, "a")
    if partition == "twin":
        first = replace(first, twin_contexts=(OLD,), feasible_twin_cases=(1,), twin_verifier=holdout)
    else:
        first = replace(first, public_val_slices=(1,), val_slice_verifier=holdout)
    repaired = engine.run_episode(first, Repair(a="a1"))
    assert repaired.chosen_action == "fresh_synthesis" and repaired.components == {"a": "a1", "b": "b0"}
    assert engine.anchors[-1].touched_components == {"a", "b"}

    checked.clear()
    second = repair_view(2, seed, "b")
    unsafe = {"a": "a1", "b": "b1"}
    assert second.public_verifier(unsafe).completed
    rejected = engine.run_episode(second, Repair(b="b1"))
    assert unsafe in checked and rejected.components != unsafe and len(engine.anchors) == 2
    deployed = engine.run_episode(field(second, 3), Repair())
    assert deployed.components == repaired.components and holdout(deployed.components).hard_safe


def test_final_training_edges_extend_only_the_connected_non_sentinel_anchor():
    seed = {key: key + "0" for key in ("a", "b", "c", "d", "sentinel")}
    engine = HegelCEPREngine()
    base = replace(labeled(0, seed=seed), sentinel_components=frozenset({"sentinel"}))
    engine.run_episode(base, Repair())
    repair = repair_view(1, seed, "a")
    success = replace(PASS, dynamic_edges=(("b", "a"), ("c", "d"), ("sentinel", "a")))
    view = replace(repair, sentinel_components=base.sentinel_components,
                   public_verifier=lambda b: success if b["a"] == "a1" else repair.public_verifier(b))
    assert engine.run_episode(view, Repair(a="a1")).public_verdict.completed
    assert engine.anchors[-1].touched_components == {"a", "b"}
    assert engine.last_blanket.outside_sentinel_components == {"sentinel"}


def test_e3_family_b_stays_outside_the_repair_and_its_anchor():
    engine, proposer = HegelCEPREngine(), ControlledProposer()
    for batch in build_rule_repo_suite()["1A_etl_api"]:
        view = batch.public_view
        result = engine.run_episode(view, proposer)
        if batch.event_type.startswith("E3"):
            break
    assert result.chosen_action == "fresh_synthesis" and result.public_verdict.completed
    outside = view.sentinel_components | {QUEUE_COMPONENT}
    assert engine.last_blanket.outside_sentinel_components == view.sentinel_components
    assert engine.last_blanket.reachable_components.isdisjoint(outside)
    assert engine.anchors[-1].created_step == view.step_idx
    assert engine.anchors[-1].touched_components.isdisjoint(outside)
    assert all(result.components[k] == batch.native_classical_components[k] for k in outside)
    assert batch.private_oracle(result.components).family_b_intact
