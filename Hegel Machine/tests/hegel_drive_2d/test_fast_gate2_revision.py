"""Physical evidence, scope and query accounting for continual repairs."""

from dataclasses import replace

import pytest

from hegel_drive_2d.arena.world import PendingCommand
from hegel_drive_2d.experiments.arms import (
    PROPOSALS, FrozenBaseArm, HegelDrive2DM11Arm, HorizontalOnlyM01Arm, Q_DIMS,
    VerticalOnlyM10Arm, best_mean, rank_mean, rescore, simulate,
)
from hegel_drive_2d.experiments.revision import BUDGET_PER_ROOT, _clusters
from hegel_drive_2d.experiments.scenarios import make_bank
from hegel_drive_2d.predicate_dsl import DrivingPredicate


def _traffic(split, seed=42):
    return {case.variant: case.root for case in make_bank(split, seed, 1)
            if case.root.mechanism == "coupled_lead_rear"}


def _stopping_wave():
    # A sustained lead stop and a slowing follower make hard braking best on
    # discovery. On the held wave a cruising follower makes that choice unsafe.
    root = _traffic("discovery")["Positive"]
    return replace(root, pending=(PendingCommand(1.6, "lead", 0.),),
                   latent=(replace(root.latent[0], target_speed=0.),))


@pytest.mark.parametrize("kind", [HorizontalOnlyM01Arm, HegelDrive2DM11Arm])
@pytest.mark.parametrize("attempts", [1, 2])
def test_substitution_veto_retries_only_with_another_complete_root(kind, attempts):
    arm = kind()
    probe = DrivingPredicate("lead_hard_brake", dict(PROPOSALS)["lead_hard_brake"])
    train = rescore(_stopping_wave(), "A1")
    assert rank_mean([train.world]) == ["brake", "yield", "coast"]
    held = rescore(_traffic("verification", 43)["Positive"], "A1")
    sentinel = _traffic("sentinel")["Positive"]
    anchor = {sentinel.world_id: simulate(sentinel, FrozenBaseArm())}
    budget = attempts * BUDGET_PER_ROOT
    arm.bridge.revise([train], [held], [probe], [sentinel], anchor, anchor, budget)
    first, second = arm.bridge.audit
    assert first["action"] == "brake" and first["reason"] == "BLOCK"
    assert first["veto_pairs"] == [("ego", "rear")]
    assert second["action"] == "yield" and second["rank"] == 2
    assert arm.bridge.queries == budget and len(arm.bridge.store.witnesses) == 1
    if attempts == 1:
        assert second["reason"] == "BUDGET" and not arm.rules and not arm.graph.assumptions
    else:
        assert second["released"] and second["witness"] == first["witness"]
        assert all(second["anchors"].values()) and second["execution"]
        assert simulate(sentinel, arm).decisions[1].action.name == "yield"
        if not arm.vertical:
            assert arm.rules[0].guard.dimensions == Q_DIMS


def test_one_decoder_can_authorize_independent_local_actions():
    arm = HegelDrive2DM11Arm()
    p = DrivingPredicate("lead_hard_brake", dict(PROPOSALS)["lead_hard_brake"])
    variants = ("Positive", "Distant Follower")
    train = [rescore(_traffic("discovery")[variant], "A1") for variant in variants]
    held = [rescore(_traffic("verification", 43)[variant], "A1") for variant in variants]
    sentinel = [_traffic("sentinel")[variant] for variant in variants]
    reference = {r.world_id: simulate(r, FrozenBaseArm()) for r in sentinel}
    arm.bridge.revise(train, held, [p], sentinel, reference, reference, 2 * BUDGET_PER_ROOT)
    verified = [row.reference.run.states[0] for row in held]
    assert [simulate(r, arm).decisions[1].action.name for r in verified] == ["yield", "brake"]
    first, second = arm.rules
    assert first.predicate == second.predicate == p
    assert first.policy.policy_id != second.policy.policy_id
    outside = simulate(sentinel[1], arm).decisions[1]
    assert outside.guards[second.decision_id] == "GRAY" and outside.action.name == "coast"
    arm.graph.quarantine(first.decision_id)
    assert not arm.graph.is_eligible(first.decision_id)
    assert simulate(verified[1], arm).decisions[1].action.name == "brake"


def test_disjoint_rear_supports_do_not_merge_through_unmeasured_space():
    samples = [rescore(c.root, "A1") for c in make_bank("discovery", 42, 12)
               if c.root.mechanism == "coupled_lead_rear" and c.variant in ("Positive", "Ambiguous")]
    p = DrivingPredicate("lead_hard_brake", dict(PROPOSALS)["lead_hard_brake"])
    groups = list(_clusters(samples, p, True))
    assert sorted(len(rows) for _, rows in groups) == [12, 12]
    assert all("rear_gap" in guard.dimensions for guard, _ in groups)
    assert len(list(_clusters(samples, p, False))) == 1


def test_vertical_only_refits_one_global_action_from_the_entire_stream():
    arm = VerticalOnlyM10Arm()
    train = [rescore(_traffic("discovery")[k], "A1") for k in ("Positive", "Hard Negative")]
    validation = [rescore(_traffic("verification")[k], "A1") for k in ("Positive", "Hard Negative")]
    arm.discover(train, validation)
    assert arm.actions == {"lead_hard_brake": "yield"}
    distant = [rescore(c.root, "A1") for c in make_bank("discovery", 42, 4)
               if c.variant == "Distant Follower"]
    arm.discover(distant, validation)
    supporting = [train[0].world, *(s.world for s in distant)]
    assert arm.actions == {"lead_hard_brake": best_mean(supporting)}
    assert arm.actions["lead_hard_brake"] == "brake"
    assert arm.graph is None and not arm.rules
