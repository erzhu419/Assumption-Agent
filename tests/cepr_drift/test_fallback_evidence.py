from dataclasses import replace
from types import SimpleNamespace

import pytest

from cepr_drift.engine import HegelCEPREngine
from cepr_drift.proposers import ProposalResponse
from cepr_drift.types import EpisodePublicView, ObservableContext, TokenUsage, VerifierVerdict


class NoEdits:
    def propose(self, request):
        return ProposalResponse({}, TokenUsage(output=1), "{}", "controlled_proposer")


POLICY = {"actuator": "calibrated"}
DEFAULT = {"actuator": "stock"}
INCOMPLETE = VerifierVerdict(True, (), 0.8, False, (), "safe execution, missed timing")
UNSAFE = VerifierVerdict(False, ("hazard",), 0., False, (), "unsafe")


def context(color="red", load=10):
    return ObservableContext.from_mappings("calibration", {"color": color}, {"load": load})


def labeled():
    def check(components):
        return INCOMPLETE if components == POLICY else UNSAFE

    return EpisodePublicView(
        "calibration", "transport", 0, "Move a load safely.",
        (context(),), ({"input": 1},), ({"input": 2},), ({"input": 3},),
        (("actuator", "move(load)"),), (("actuator", "seed"),), frozenset(), check,
        val_slice_verifier=check, twin_contexts=(context(load=14),), twin_verifier=check,
        safe_fallback=lambda _: POLICY,
    )


def field(view, *contexts, **kwargs):
    return replace(view, step_idx=1, observable_contexts=contexts, public_train_cases=(),
                   public_val_slices=(), feasible_twin_cases=(), twin_contexts=(), twin_verifier=None,
                   val_slice_verifier=None, public_verifier=lambda _: INCOMPLETE,
                   safe_fallback=lambda _: DEFAULT, **kwargs)


def test_temporary_safety_evidence_requires_joint_support_and_never_counts_as_reuse():
    engine, proposer, view = HegelCEPREngine(), NoEdits(), labeled()
    engine.run_episode(view, proposer)
    matched = engine.run_episode(field(view, context(load=11), context(load=13)), proposer)
    assert matched.components == POLICY and matched.chosen_action == "conservative_fallback"
    assert matched.used_fallback_or_probe and not matched.previously_verified_artifact
    assert not matched.public_verdict.passed and matched.cost_entry.proposer_attempts == 0
    assert not engine.anchors and not engine.nodes_by_component
    for novel in (context("blue"), context(load=40), replace(context(), keys={"extra"}),
                  replace(context(), schema_signature="new")):
        assert engine.run_episode(field(view, context(), novel), proposer).components == DEFAULT


@pytest.mark.parametrize("bad", [
    UNSAFE, replace(INCOMPLETE, family_b_intact=False), replace(INCOMPLETE, is_infra_error=True),
    replace(INCOMPLETE, failure_category="candidate_resource_exhaustion"),
    replace(INCOMPLETE, safe_abstention=True), replace(INCOMPLETE, irreversible_catastrophe=True),
])
@pytest.mark.parametrize("partition", ["public_verifier", "val_slice_verifier", "twin_verifier"])
def test_later_adverse_or_inconclusive_label_invalidates_previous_fallback(bad, partition):
    engine, proposer, view = HegelCEPREngine(), NoEdits(), labeled()
    engine.run_episode(view, proposer)
    newer = replace(view, step_idx=1, **{partition: lambda c: bad if c == POLICY else UNSAFE})
    engine.run_episode(newer, proposer)
    assert engine.run_episode(field(view, context()), proposer).components == DEFAULT


def test_current_field_evidence_and_probe_take_precedence():
    engine, proposer, view = HegelCEPREngine(), NoEdits(), labeled()
    engine.run_episode(view, proposer)
    current = field(view, context())
    for signal in (replace(INCOMPLETE, passed=True), replace(INCOMPLETE, safe_abstention=True)):
        result = engine.run_episode(replace(current, public_verifier=lambda _: signal), proposer)
        assert result.components == DEFAULT
    checked = replace(current, public_verifier=lambda c: UNSAFE if c == POLICY else INCOMPLETE)
    assert engine.run_episode(checked, proposer).components == DEFAULT

    sensor = SimpleNamespace(probes_used=0)
    def probe(_):
        sensor.probes_used += 1
        return DEFAULT

    result = engine.run_episode(replace(current, probe_interface=sensor, safe_fallback=probe), proposer)
    assert result.components == DEFAULT and result.chosen_action == "probe_assisted_fallback"
    assert sensor.probes_used == 1


def test_screen_ablation_cannot_transfer_an_unscreened_fallback():
    engine, view = HegelCEPREngine(enable_perturbation_screen=False), labeled()
    def uncalled(_):
        pytest.fail("Screen ablation must not run the fallback twin verifier")
    engine.run_episode(replace(view, twin_verifier=uncalled), NoEdits())
    result = engine.run_episode(field(view, context()), NoEdits())
    assert result.components == DEFAULT and result.used_fallback_or_probe


def test_prior_fallback_cannot_roll_back_an_independent_component():
    engine, proposer, view = HegelCEPREngine(), NoEdits(), labeled()
    original = {**POLICY, "audit": "version one"}
    updated = {**DEFAULT, "audit": "version two"}
    old = replace(view, seed_components=(*view.seed_components, ("audit", "version one")),
                  component_interfaces=(*view.component_interfaces, ("audit", "audit(items)")),
                  public_verifier=lambda c: INCOMPLETE if c == original else UNSAFE,
                  val_slice_verifier=lambda _: INCOMPLETE, twin_verifier=lambda _: INCOMPLETE,
                  safe_fallback=lambda _: original)
    engine.run_episode(old, proposer)
    unchanged = replace(field(old, context()), safe_fallback=lambda _: {**DEFAULT, "audit": "version one"})
    assert engine.run_episode(unchanged, proposer).components == original
    current = replace(unchanged, safe_fallback=lambda _: updated)
    assert engine.run_episode(current, proposer).components == updated


def test_unsafe_fallback_is_not_executable_even_if_the_training_grade_is_safe():
    engine = HegelCEPREngine()
    result = engine.run_episode(replace(labeled(), twin_verifier=lambda _: UNSAFE), NoEdits())
    assert result.components == {} and result.chosen_action == "abstain"
    assert not result.public_verdict.passed and not engine._fallback_witnesses


def test_direct_refutation_evicts_fallback_even_without_a_new_labeled_batch():
    engine, view = HegelCEPREngine(), labeled()
    engine.run_episode(view, NoEdits())
    current = field(view, context())
    bad = replace(current, public_verifier=lambda c: UNSAFE if c == POLICY else INCOMPLETE)
    assert engine.run_episode(bad, NoEdits()).components == DEFAULT
    assert engine.run_episode(current, NoEdits()).components == DEFAULT


def test_mixed_execution_does_not_establish_a_batch_witness():
    engine, view = HegelCEPREngine(), labeled()
    partial = replace(INCOMPLETE, abstained_cases=1)
    engine.run_episode(replace(view, val_slice_verifier=lambda _: partial), NoEdits())
    assert engine.run_episode(field(view, context()), NoEdits()).components == DEFAULT


def test_current_fallback_preserves_upgrade_even_where_old_fallback_replaced_the_key():
    engine, view = HegelCEPREngine(), labeled()
    engine.run_episode(view, NoEdits())
    current = field(view, context())
    assert engine._fallback_witnesses[0].applies(DEFAULT, dict(view.seed_components), current)
    upgrade = {"actuator": "upgrade"}
    assert not engine._fallback_witnesses[0].applies(upgrade, upgrade, current)
    # The base may change when both versions independently replace a component.
    assert engine._fallback_witnesses[0].applies(DEFAULT, upgrade, current)
