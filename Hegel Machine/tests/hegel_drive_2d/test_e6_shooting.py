"""Synthetic checks of the Dev-only proposal stream, detached witnesses and freeze."""

from dataclasses import replace

import pytest

from hegel_drive_2d.adapters.scene import Scene
from hegel_drive_2d.arena import tabs
from hegel_drive_2d.arena.world import PendingCommand, generate
from hegel_drive_2d.experiments import e6_shooting as shooting
from hegel_drive_2d.experiments.e6_policies import check_frozen, fit_policies
from hegel_drive_2d.experiments.scenarios import bottleneck
from hegel_drive_2d.predicate_dsl import DecisionInterface, DecisionWorld, PrefixInvarianceVerifier


@pytest.fixture
def donor():
    root = replace(generate("occluded_crossing", dt=.4),
                   pending=(PendingCommand(6., "ego", 0.),))
    return shooting.Donor("r0", "e0", "g0", 0, (root,))


def _discover(donor, arm):
    return shooting.discover((donor,), arm=arm, seed=42, quota=2, dev_ids=frozenset({"r0"}))


def test_matched_tube_quota_and_cost(donor, monkeypatch):
    root = donor.roots[0]
    far = replace(root, world_id="distant", pending=(),
                  actors=(root.actor("ego"), replace(root.actor("cross"), x=1000.)))
    donor = replace(donor, roots=(root, far))
    calls = []
    rollout = shooting.rollout

    def meter(*args, **kwargs):
        calls.append(kwargs["track"])
        return rollout(*args, **kwargs)

    monkeypatch.setattr(tabs, "rollout", meter)
    monkeypatch.setattr(shooting, "rollout", meter)
    reports = {}
    for arm in "ABC":
        calls.clear()
        roots, row, timing = _discover(donor, arm)
        reports[arm] = row
        assert len(roots) == row["accepted"] > 0
        assert row["proposals"] == len(roots) + sum(row["rejections"].values()) == 4
        assert row["simulation_evaluations"] == len(calls) <= row["simulation_budget"]
        assert row["query_cost"] == row["proposals"] + len(calls)
        assert all(c["proposals"] == 2 for c in row["per_chart"].values())
        assert timing["C_CPU_seconds"] > 0
        count = row["unique_verified_recoverable_conflicts"]
        assert timing["Y_alias"] == count / timing["C_CPU_seconds"]
        assert row["Y_alias_per_simulation"] == count / len(calls)
    assert len({r["simulation_budget"] for r in reports.values()}) == 1
    assert reports["A"]["design"]["terminal_tube"] is None
    assert reports["B"]["design"] == reports["C"]["design"]
    assert reports["C"]["rejections"]["CERTIFIED_NO_PREIMAGE"] == 2
    assert reports["C"]["rejections"]["FORWARD_INCONSISTENT"] > 0
    assert reports["B"]["rejections"]["SEARCH_BUDGET_EXHAUSTED"] > 0


def test_replay_and_takeover_preserve_state_and_strip_terminal_metadata(donor, monkeypatch):
    pairs, checks = [], []
    verify = PrefixInvarianceVerifier.verify

    def audit(run, raw, clean, cutoff):
        fields = {"terminal", "collision_time", "future_contact"}
        assert fields <= raw[0].keys() and fields.isdisjoint(clean[0])
        checks.append(verify(run, raw, clean, cutoff))

    def capture(*args):
        pair = tabs.takeover(*args)
        pairs.append(pair)
        return pair

    monkeypatch.setattr(PrefixInvarianceVerifier, "verify", audit)
    monkeypatch.setattr(shooting, "takeover", capture)
    roots, _, _ = _discover(donor, "C")
    assert roots and checks and all(checks)
    assert len(pairs) == len(roots) * 5
    for reference, candidate in pairs:
        fork = reference.states[0]
        assert fork == candidate.states[0] and fork.tick == 1
        assert fork.pending == donor.roots[0].pending
    assert any(a.contacts and b.status == "CLEAR" and a.final.actor("ego") != b.final.actor("ego")
               for a, b in pairs)


def test_no_heldout_or_duplicate_donors_or_descendants(donor, monkeypatch):
    with pytest.raises(ValueError, match="Dev-E6"):
        _discover(replace(donor, record_id="other"), "C")
    with pytest.raises(ValueError, match="Repeated"):
        shooting.discover((donor, donor), arm="B", seed=42, quota=1, dev_ids=frozenset({"r0"}))

    def duplicate(source, key, arm, rng, best):
        return replace(source, world_id=key, latent=tuple(replace(z, mode="B0-Intent")
                                                         for z in source.latent)), None

    monkeypatch.setattr(shooting, "_propose", duplicate)
    roots, report, _ = _discover(donor, "A")
    assert len(roots) == 1
    assert report["rejections"]["UNSUPPORTED_OR_UNRESOLVED"] == 1
    # The duplicate incurred a factual trial and five causal reconstructions.
    assert report["simulation_evaluations"] == shooting.SIMULATIONS_PER_SHOT + 6


def test_alias_yield_requires_recovery_separation_and_complete_evidence():
    scene = Scene(10., front_gap=50., rear_gap=40., occluder_gap=20.)
    interface = DecisionInterface(bottleneck(scene), shooting.LIBRARY, (), ())
    nominal = DecisionWorld(interface, scene, {"coast": 0., "brake": 1.})
    conflict = DecisionWorld(interface, replace(scene, conflict_zone_gap=30.),
                             {"coast": 1., "brake": 0.})
    baseline = (nominal, False, True)
    recoverable = (conflict, True, True)
    assert shooting._alias_count([baseline, recoverable, recoverable]) == 1
    for rejected in ((conflict, False, True), (conflict, True, False),
                     (replace(conflict, scene=scene), True, True)):
        assert shooting._alias_count([baseline, rejected]) == 0


def test_nonempty_policy_freeze_detects_training_bank_tampering(donor):
    roots, _, _ = _discover(donor, "A")
    models, manifest = fit_policies(roots, "A1")
    check_frozen(models, manifest)
    assert manifest["n_real"] == 1 and manifest["rows"]["discovery"] == 2
    models["Strong Flat"].bank.pop()
    with pytest.raises(ValueError, match="freeze"):
        check_frozen(models, manifest)
