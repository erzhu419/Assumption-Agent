"""Synthetic E6 bridge controls independent of the sealed clip outcomes."""

from dataclasses import replace

import pytest

from hegel_drive_2d.arena.world import Actor, Intent, Snapshot
from hegel_drive_2d.bridges import ObservationState, ObservationVerdict, PairedEffect, WorldHypothesis
from hegel_drive_2d.experiments.arms import Arm, FrozenBaseArm
from hegel_drive_2d.experiments.e6_bridges import (
    evaluate_bank, policy_metrics, policy_outcomes, sensitivity,
)


def _crossing(rear_observed):
    # Coasting clears the crossing before the pedestrian arrives. A hard
    # brake puts the ego vehicle in the crossing at the instant of arrival.
    return Snapshot(
        (Actor("ego", 0., 0., 15.), Actor("cross", 17., -7., 0., 4., .6, .6)),
        world_id="known" if rear_observed else "unknown", rear_observed=rear_observed,
        latent=(Intent("cross", "B0-Intent", .8, 4., log=((0., 0., 4.),)),),
    )


def _observed(*roots):
    bank = tuple(WorldHypothesis(r.world_id, "crossing", "MEASURED", 17., 0.) for r in roots)
    return ObservationVerdict(ObservationState.COMPATIBLE_SET_AVAILABLE, bank, bank, (),
                              ("fit",), ("held",))


def test_unobserved_rear_censors_all_cells_and_cannot_certify_execution():
    root = _crossing(False)
    result = evaluate_bank(_observed(root), (root,))
    assert result["mandatory_cells"] == result["horizon_censored"] == 5
    assert result["burden_status"] == "UNKNOWN" and not result["b_exec"]
    assert result["prior_sensitive"] is result["intent_b1_flip"] is None
    assert result["release_decision"] == "HOLD" and not result["resolved"]
    with pytest.raises(ValueError, match="match exactly"):
        evaluate_bank(_observed(root), ())


def test_valid_veto_blocks_even_when_a_second_chart_is_censored():
    roots = (_crossing(True), _crossing(False))
    result = evaluate_bank(_observed(*roots), roots)
    assert result["b_obs"] and not result["coverage_complete"]
    assert result["effect_direction"] == "REFUTE"
    assert result["safety_veto"] and result["veto_pairs"] == [("cross", "ego")]
    assert result["release_decision"] == "BLOCK" and not result["resolved"]


def test_prior_sensitivity_and_delay_flips_distinguish_ties_and_missing_pairs():
    effects = [PairedEffect(f"C{i}", gain, (), ()) for i, gain in enumerate((1, 1, -1, 0, 1), 1)]
    result = sensitivity(effects)
    assert result["prior_sensitive"] and result["prior_status"] == "SUSPENDED_PRIOR_SENSITIVE"
    assert result["intent_b1_flip"] and result["intent_b1_by_delay"] == {"0.4": True, "1.2": False}
    effects[2] = replace(effects[2], gain=0.)
    stable = sensitivity(effects)
    assert not stable["prior_sensitive"] and not stable["intent_b1_flip"]
    assert sensitivity(effects[:-1])["prior_sensitive"] is None


def test_clip_statistics_keep_unknown_mass_and_check_individual_severe_contacts():
    roots = (_crossing(True),)
    base = {"one": policy_outcomes(roots, FrozenBaseArm("A0")), "two": {}}
    new = {"one": policy_outcomes(roots, Arm(choice="brake")), "two": {}}
    result = policy_metrics(new, base, denominator=2)
    assert result["n_evaluated"] == result["n_unknown"] == 1
    assert result["R_harm"] == result["net_delta_R"] == .5
    assert result["R_rescue"] == result["R_robust_safe"] == 0
    assert result["R_coop"] == .25
    assert result["identification_bounds"]["R_harm"] == [.5, 1.]
    assert result["L1"]["new_severe_violations"]["pi_0"] == 4
    assert not result["L2"]["pi_0"]["passed"]
    assert result["L3"]["pi_0"]["R_harm"] == 1
    assert result["L4"]["current"]["CVaR_0.95"]["min_margin"] == 0
    assert result["L5"]["pi_0"]["new_failures"] == 1
    with pytest.raises(ValueError, match="denominator"):
        policy_metrics(new, base, denominator=1)
    empty = policy_metrics({}, {}, denominator=2)
    assert empty["R_harm"] is empty["L1"] is None and empty["n_unknown"] == 2
