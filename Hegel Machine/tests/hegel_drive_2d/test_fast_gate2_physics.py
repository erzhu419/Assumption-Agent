"""Exercise the physical counterfactuals through the shared episode and shield."""

import pytest

from hegel_drive_2d.arena.behaviors import mandatory_cells
from hegel_drive_2d.bridges import DrivingBridgeVerifier, PairedEffect
from hegel_drive_2d.experiments.arms import (
    EPSILON, EXPANSIONS, PROPOSALS, SHIELD, Arm, Episode, FrozenBaseArm, rescore, simulate, winner,
)
from hegel_drive_2d.experiments.scenarios import HORIZON, MATCHED_CONTROLS, make_bank, phase_root
from hegel_drive_2d.experiments.suite import ARM_TYPES
from hegel_drive_2d.predicate_dsl import DrivingPredicate


@pytest.fixture(scope="module")
def roots():
    return {(case.root.mechanism, case.variant): case.root
            for case in make_bank("heldout_eval", 42, 1)}


@pytest.mark.parametrize("regime", ["A1", "A2"])
def test_matched_controls_alias_the_incumbent_but_require_different_actions(roots, regime):
    for (mechanism, variant), control in roots.items():
        if variant not in MATCHED_CONTROLS:
            continue
        positive = roots[mechanism, MATCHED_CONTROLS[variant]]
        left, right = (rescore(root, regime).world for root in (positive, control))
        assert left.interface == right.interface
        assert left.acceptable(EPSILON).isdisjoint(right.acceptable(EPSILON))
        assert winner(right) == "coast"


@pytest.mark.parametrize("regime", ["A1", "A2"])
def test_all_arms_share_the_runtime_library_and_shield(roots, regime):
    for kind in ARM_TYPES:
        pilot = Episode(kind(regime))
        for controller in (pilot.runtime, pilot.feedback):
            assert controller.shield is SHIELD
            assert controller.regime == regime and controller.expansions == EXPANSIONS
    frozen = simulate(roots["occluded_crossing", "Positive"], FrozenBaseArm(regime))
    assert frozen.decisions[1].regime == "A0" and frozen.decisions[1].action.name == "coast"


def test_hesitation_resumes_and_real_closing_remains_censored(roots):
    assert HORIZON == 7.2
    root = roots["occluded_intersection", "Positive"]
    hesitant = mandatory_cells(root)[-1].apply(root)
    run = simulate(hesitant, Arm(choice="brake")).run
    assert any(s.time > 4.8 and s.controller("cross").phase == "HESITATING" for s in run.states)
    assert run.final.controller("cross").phase == "RESUMED"
    assert run.status == "CLEAR"
    boundary = simulate(roots["coupled_lead_rear", "Boundary"], Arm(choice="coast")).run
    assert boundary.status == "HORIZON_CENSORED"
    assert boundary.final.time == HORIZON
    assert boundary.final.actor("lead").closing(boundary.final.actor("ego"))


@pytest.mark.parametrize("regime", ["A1", "A2"])
def test_traffic_wave_has_a_robust_yield_and_a_real_rear_veto(roots, regime):
    mechanism = "coupled_lead_rear"
    for root in (roots[mechanism, "Positive"], phase_root(mechanism, 8.7)):
        for cell in mandatory_cells(root):
            frozen = cell.apply(root)
            coast = simulate(frozen, Arm(regime, choice="coast"), "Reference")
            moderate = simulate(frozen, Arm(regime, choice="yield"))
            assert coast.run.contacts[0].pair == ("ego", "lead")
            assert moderate.outcome.safe and moderate.outcome.min_margin > 0
            assert moderate.decisions[1].action.acceleration == -3.
            if regime == "A2":
                pulse = simulate(frozen, Arm(regime, choice="pulse"))
                assert pulse.decisions[1].reason == "EXPAND" and pulse.outcome.safe
        _assert_rear_substitution(root, regime)


def _assert_rear_substitution(root, regime):
    coast = simulate(root, Arm(regime, choice="coast"), "Reference")
    hard = simulate(root, Arm(regime, choice="brake"))
    assert hard.decisions[1].action.acceleration == -6.
    effect = PairedEffect.from_rollouts("C2", coast.run, hard.run)
    verifier = DrivingBridgeVerifier()
    assert ("ego", "rear") in effect.contact_vetoes(verifier.severe, verifier.escalation)


@pytest.mark.parametrize("mechanism,predicate,regimes", [
    ("occluded_crossing", "shadow_zone",
     {"Positive": "brake", "Hard Negative / Far": "coast", "Close Follower": "yield"}),
    ("occluded_intersection", "shadow_zone",
     {"Positive": "brake", "Hard Negative / Far": "coast", "Close Follower": "yield"}),
    ("lateral_cut_in", "lateral_closing", {"Positive": "yield", "Hard Negative / Far": "coast"}),
    ("coupled_lead_rear", "lead_hard_brake", {"Positive": "yield", "Distant Follower": "brake"}),
])
def test_one_causal_predicate_spans_distinct_safe_responses(roots, mechanism, predicate, regimes):
    probe = DrivingPredicate(predicate, dict(PROPOSALS)[predicate])
    for variant, action in regimes.items():
        root = roots[mechanism, variant]
        sample = rescore(root, "A1")
        world = sample.world
        assert probe.evaluate(world.scene, world.history)
        assert winner(world) == action and sample.outcomes[action].safe
        if variant == "Close Follower":
            _assert_rear_substitution(root, "A1")
        if mechanism == "lateral_cut_in":
            if variant == "Positive":
                assert world.scene.merge_gap < 10
            else:
                assert world.scene.merge_gap > 18
