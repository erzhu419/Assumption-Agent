"""Deterministic CPU contracts for the Layer 1.5 NAVSIM bridge."""
from __future__ import annotations

import ast
import gzip
import inspect
from itertools import count
import json
import lzma
from pathlib import Path
import pickle
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hegel_drive_2d.adapters.execution import KinematicLimits
from hegel_drive_2d.layer15 import bridge_e8 as bridge, features, rif_eval as rif
from hegel_drive_2d.layer15.cache_io import load_roots, load_replay
from hegel_drive_2d.layer15.continuation import evaluate_continuation
from hegel_drive_2d.predicate_dsl import PrefixInvarianceVerifier
from hegel_drive_2d.runtime_policy import KnowledgeGuard, LocalSupport
from run_fast_gate3_e8_layer15 import main


class Trap:
    def __init__(self, **fields):
        self.__dict__.update(fields)

    def __getattr__(self, key):
        if key in {"future_tracked_objects", "human_trajectory", "trajectory", "pdm_score"}:
            raise RuntimeError("Future field " + key)
        raise AttributeError(key)


def _actor(token, x, y, vx, vy=0., kind="VEHICLE"):
    return NS(track_token=token, tracked_object_type=NS(name=kind),
              box=NS(center=NS(x=x, y=y, heading=0.), length=4., width=1.8),
              velocity=NS(x=vx, y=vy))


def _frame(*actors):
    return NS(tracked_objects=NS(tracked_objects=list(actors)))


def _cache(near=True):
    lead = _actor("lead", 16. if near else 100., 0., 6.)
    return Trap(ego_state=NS(rear_axle=NS(x=0., y=0., heading=0.),
                             dynamic_car_state=NS(rear_axle_velocity_2d=NS(x=10., y=0.))),
                current_tracked_objects=[_frame(lead)],
                past_detections_tracks=[_frame(_actor("lead", lead.box.center.x-3., 0., 7.))],
                drivable_area_map=None, route_lane_ids=["lane"],
                centerline=np.array([[-20., 0.], [120., 0.]]))


def _wote(near=True):
    t = np.arange(1, 9)*.5
    poses = np.zeros((256, 8, 3), np.float32)
    poses[:, :, 0] = 10.*t
    poses[1, :, 0] -= .5*t**2
    rewards = np.zeros(256, np.float32)
    rewards[:2] = 1., .99 if near else .7
    return dict(all_trajectory=poses, final_rewards=rewards, im_rewards=np.full(256, 1./256, np.float32),
                sim_rewards=np.full((256, 5), .95, np.float32),
                ego_status=np.array([1, 0, 0, 0, 10, 0, 0, 0], np.float32))


def test_predecision_cache_guard_and_measurements():
    sample = _cache()
    actors = sample.current_tracked_objects[0].tracked_objects.tracked_objects
    actors.extend([_actor("rear", -11., 0., 12.), _actor("cross", 12., 4., 0., -2., "PEDESTRIAN")])
    sample.drivable_area_map = NS(tokens=["lane"], points_in_polygons=lambda p: (abs(p[:, 1]) <= 3.)[None])
    gt = features.extract_gt_predecision_features(sample)
    assert gt["lead_decel"] == 2 and gt["front_closing"] == 4 and gt["rear_closing"] == 2
    assert gt["longitudinal_ttc"] == pytest.approx(gt["front_gap"]/4)
    assert gt["crossing_ttc"] < 2 and gt["vru_lateral_closing"] == 2
    assert gt["drivable_clearance"] == pytest.approx(1.85) and gt["on_route"] == 1.
    for field in ("trajectory", "human_trajectory", "future_tracked_objects", "pdm_score"):
        with pytest.raises(RuntimeError, match="Denied"):
            getattr(features._Prefix(sample), field)
    for level in ("low", "medium", "high"):
        noise = features.perturb_gt_features(gt, level, np.random.default_rng(77))
        assert noise == features.perturb_gt_features(gt, level, np.random.default_rng(77))
        assert noise != gt


def test_deployable_prefix_and_kinematic_expansions():
    raw = _wote()
    assert tuple(inspect.signature(features.extract_deployable_wote_features).parameters) == tuple(raw)

    def run(rows, t):
        deploy = features.extract_deployable_wote_features(**rows[t]["raw"])
        return deploy["scene"], {k: a.tolist() for k, a in deploy["candidate"].items()}

    original = [dict(speed=10., raw=raw, terminal=False), dict(speed=20.)]
    changed = [dict(speed=10., raw=raw, terminal=True), dict(speed=0.)]
    assert PrefixInvarianceVerifier.verify(run, original, changed, 0)
    poses, parents, deploy = features.build_candidate_bank(**raw, regime="A2")
    np.testing.assert_array_equal(poses[:256], raw["all_trajectory"])
    assert len(poses) > 256 and (deploy["candidate"]["expanded"][256:] == 1.).all()
    extra = poses[256:]
    assert extra.shape[1:] == (8, 3) and (abs(extra[..., 1]) <= .61).all()
    assert extra[:, -1, 1].min() < 0. < extra[:, -1, 1].max()
    assert extra[:, -1, 0].min() < 30.
    speed = np.linalg.norm(np.diff(extra[..., :2], axis=1, prepend=0.), axis=2)/.5
    a = np.diff(speed, axis=1, prepend=10.)/.5
    limits = KinematicLimits()
    assert a.max() <= limits.max_acceleration and a.min() >= -limits.max_braking
    assert (speed <= limits.max_speed).all()
    assert (speed * abs(np.diff(extra[..., 2], axis=1, prepend=0.))/.5 <= limits.max_lateral_acceleration).all()
    np.testing.assert_array_equal(deploy["candidate"]["nc"], raw["sim_rewards"][parents, 0])
    assert deploy["scene"] == features.extract_deployable_wote_features(**raw)["scene"]


def test_world_model_headroom_and_distance_to_frozen_top():
    raw = _wote()
    raw["final_rewards"][1] = 2.
    raw["sim_rewards"][1] = [.91, .92, .3, .7, .4]
    raw["sim_rewards"][2, 1:3] = [.85, 1.]  # Unsafe progress must not set EP headroom.
    poses, parents, deploy = features.build_candidate_bank(**raw, regime="A2")
    sim = raw["sim_rewards"].astype(float)
    pdm = sim[:, 0] * sim[:, 1] * (sim[:, 2:] @ [5., 5., 2.]) / 12.
    scene, candidate = deploy["scene"], deploy["candidate"]
    assert scene["top_pdm"] == pytest.approx(pdm[1])
    assert scene["pdm_headroom"] == pytest.approx(pdm.max() - pdm[1])
    assert scene["dac_headroom"] == pytest.approx(.03, abs=1e-7)
    assert scene["nc_headroom"] == pytest.approx(.04, abs=1e-7)
    assert scene["ep_headroom"] == pytest.approx(.65)
    np.testing.assert_allclose(candidate["pdm_hat"], pdm[parents])
    distances = np.linalg.norm(poses[:, :, :2].astype(float) - poses[1, :, :2], axis=2)
    np.testing.assert_allclose(candidate["dist_base"], distances.mean(axis=1))


def test_rif_frozen_reference_and_response_signs(monkeypatch):
    calls, frozen = [], []

    class IDM:
        def simulate_environment(self, ego, cache):
            calls.append(ego)
            # An intruding vehicle induces extra yielding. A braking one needs less.
            response = .2 if ego[0] > 1. else .05 if ego[1] < 35. else .1
            return [response, response]

    def scorer(poses, policy):
        ego = (poses[-1, 1], poses[-1, 0])
        sequence = policy.simulate_environment(ego, None)
        if isinstance(policy, rif.FrozenDetectionsTrafficAgents):
            frozen.append(sequence)
        fixed = .5 + .02*ego[0]
        return [fixed + sequence[0]*(1.+.1*ego[0])]*6

    log = NS(simulate_environment=lambda ego, cache: [0., 0.])
    monkeypatch.setattr(rif, "_official_scorer", lambda cache: (scorer, None, log))
    monkeypatch.setattr(rif, "_idm_policy", lambda sampling, maps: IDM())
    base, brake = _wote()["all_trajectory"][:2]
    cut = base.copy()
    cut[:, 1] = np.linspace(0., 3., 8)
    result = rif.evaluate_rif(None, {"A": base, "brake": brake, "cut": cut, "dup": base})
    assert len(calls) == len(frozen) == 3
    assert calls.count((0., 40.)) == 1 and all(seq is frozen[0] for seq in frozen)
    for weights in (None, [1., 4.]):
        stats = rif.aggregate_rif([result, result], weights)
        for metric in rif.METRICS:
            assert stats["A"]["D_response"][metric] == 0.
            assert stats["brake"]["D_response"][metric] < 0. < stats["cut"]["D_response"][metric]
            for arm in stats.values():
                total = sum(arm[k][metric] for k in ("D_environment", "D_response", "D_frozen"))
                assert arm["I"][metric] - arm["R"][metric] == pytest.approx(total)


def test_only_first_15_ticks_fork_and_delayed_background_reacts():
    sample = _cache()
    sample.current_tracked_objects = [_frame(_actor("rear", -12., 0., 14.))]
    base, brake = _wote()["all_trajectory"][:2]
    changed = base.copy()
    changed[3:] = 999.
    result = evaluate_continuation(sample, {"A": base, "same_prefix": changed, "brake": brake})
    assert result["A"] == result["same_prefix"]
    assert result["A"] != result["brake"]
    assert result["A"]["B0-Intent"]["rear_risk"] == 1.
    assert result["A"]["B1"]["collision"] == 0.


@pytest.mark.parametrize("oracle,deploy,verdict", [
    (0., .8, "NO_POSITIVE_ORACLE_GAIN"), (-.1, .8, "NO_POSITIVE_ORACLE_GAIN"),
    (1., .39999, "INFO_ADAPTATION_REQUIRED"), (1., .40, "ITERATE_PERCEPTION_INTERFACE"),
    (1., .70, "PROCEED_TERMINAL_EVAL"),
])
def test_kill3a_boundaries(oracle, deploy, verdict):
    assert bridge.kill3a(oracle, deploy) == verdict


def test_explicit_split_roles_and_prefix_sample(tmp_path):
    roles = ["train_discovery"] * 20 + ["train_bridge"] * 2 + ["train_lockbox"] * 2
    roots = [dict(token=f"t{i}-{j}", parent_trip=f"p{i}", log_name=f"log{i}", split=role,
                  stratum="all", weight=1.) for j in range(2) for i, role in enumerate(roles)]
    path = tmp_path / "roots.json"
    path.write_text(json.dumps({"roots": roots}))
    folds, indices = bridge._folds(load_roots(path), 42)
    assert (folds, indices) == bridge._folds(roots, 42)
    assert len(folds["validation"]) == 3
    assert set(folds["validation"]) < set(folds["discovery"])
    assert indices["validation"] == [i for i, r in enumerate(roots) if r["parent_trip"] in folds["validation"]]
    for fold, role in (("discovery", "train_discovery"), ("bridge", "train_bridge"),
                       ("calibration", "train_lockbox")):
        assert indices[fold] == [i for i, r in enumerate(roots) if r["split"] == role]
    for source, target in ((0, 20), (0, 22), (20, 22)):
        invalid = roots.copy()
        invalid[target] = dict(roots[target], parent_trip=roots[source]["parent_trip"], log_name="extra")
        path.write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="parent trip"):
            load_roots(path)
        with pytest.raises(ValueError, match="parent trip"):
            bridge._folds(invalid, 42)
    path.write_text(json.dumps([dict(roots[0], split="train_calibration", parent_trip="c",
                                     token="extra", log_name="extra"), *roots]))
    with pytest.raises(ValueError, match="split"):
        load_roots(path)


def test_deployable_shortlist_interleaves_stable_ties_and_appends_expansions():
    fr, sim = np.zeros(259), np.zeros((259, 5))
    fr[[7, 9]], sim[[5, 7], 0], sim[[5, 8], 2] = 1., 1., 1.
    fr[256:], sim[256:] = 2., 2.
    ids = features.deployable_shortlist(fr, sim, 6)
    assert ids.dtype == np.int64 and ids.tolist() == [7, 5, 9, 8, 0, 1, 256, 257, 258]
    assert features.deployable_shortlist(fr[:256], sim[:256]).shape == (15,)
    np.testing.assert_array_equal(np.sort(features.deployable_shortlist(fr, sim, 300)), np.arange(259))


def test_braking_experts_use_realized_a2_motion():
    raw = _wote()
    raw["final_rewards"][1] = 2.
    raw["sim_rewards"][1] = [.92, .8, .4, .6, .95]
    bank = bridge._bank(raw, "A2", shortlist_k=15)
    c = bank.candidate
    assert len(bank.poses) > 256 and {"Brake_dx", "Brake_ttc"} <= set(bridge._POLICY_EXPERTS)
    np.testing.assert_array_equal(bank.shortlist[15:], np.arange(256, len(bank.poses)))
    dx = bank.poses[:, -1, 0].astype(float) - bank.poses[1, -1, 0]
    np.testing.assert_allclose(c["x_end_rel"], dx)
    np.testing.assert_allclose(bridge._rank(bank, "Brake_dx", {}),
                               c["final_reward"] + .8*np.log(c["nc"]*c["dac"]) - .08*dx)
    np.testing.assert_allclose(bridge._rank(bank, "Brake_ttc", {}),
                               c["final_reward"] + 1.5*np.log(c["nc"]*c["ttc"]) - .08*c["speed_end"])


def test_shortlist_ridge_and_repair_ignore_other_anchors():
    raw = _wote()
    raw["sim_rewards"][250, 0] = 1.
    bank = bridge._bank(raw, "A1", shortlist_k=15)
    assert 250 in bank.shortlist
    labels = np.full(256, np.nan)
    labels[bank.shortlist] = 0.

    def fit(nonlinear, score):
        labels[250] = score
        return bridge._ridge([(bank, labels)]*2, ["a", "b"], [1., 2.], nonlinear)

    for nonlinear in (False, True):
        assert np.linalg.norm(fit(nonlinear, 0.)) == 0.
        assert np.linalg.norm(fit(nonlinear, 1.)) > 0.
    raw["sim_rewards"][bank.shortlist, 1] = .2
    unsafe = bridge._bank(raw, "A1", shortlist_k=15)
    assert bridge._admissible(unsafe, 249)
    assert set(bridge._choices(unsafe, {}).values()) == {bank.base}


def test_gray_abstains_without_repair():
    guard = KnowledgeGuard(("speed", "safe_fraction"), (LocalSupport((9.2, 1.), (1., .1)),))
    policy = bridge.Policy("WoTE", (), None, {(): (guard, "unused")}, {})
    bank, pick, _, state, _ = bridge._deploy(_wote(), "A1", policy, {})
    assert state == "GRAY" and pick == bank.base


def test_shared_shield_rejects_unknown_rear_lateral_move_and_unsafe_heads():
    raw = _wote()
    poses = raw["all_trajectory"]
    poses[2, 2, 1] = .5
    sim = raw["sim_rewards"] = raw["sim_rewards"].astype(float)
    sim[3, 3], sim[4, 0], sim[5, 1] = .1, .89, .49
    sim[6, [0, 1, 3]] = [.9, .5, .5]
    t = np.arange(1, 4) * .5
    poses[7, :3, 0] -= 1.5*t**2  # -3 m/s²
    poses[8, 0, 0] = 6.         # +4 m/s²
    poses[9, 0, 0] = 2.5        # -10 m/s²
    poses[10, 0, 2] = .2        # 4 m/s² lateral
    poses[11, :3, 0] -= t**2    # -2 m/s²
    poses[11, 2, 1] = .25
    bank = bridge._bank(raw, "A1")
    for rear in (True, False):
        for i in (1, 6, 11):
            assert bridge._admissible(bank, i, rear_observed=rear)
        for i in (3, 4, 5, 8, 9, 10):
            assert not bridge._admissible(bank, i, rear_observed=rear)
    for i in (2, 7):
        assert bridge._admissible(bank, i, rear_observed=True)
        assert not bridge._admissible(bank, i, rear_observed=False)
    raw["ego_status"][4] = 50.
    poses[12, :3, 0] = 50.5*t
    assert not bridge._admissible(bridge._bank(raw, "A1"), 12)


def test_surround_shield_accepts_curved_turns():
    raw = _wote()
    # A 40 m radius turn at 10 m/s has 2.5 m/s² lateral acceleration.
    angle = np.arange(1, 9) * .5 * .25
    raw["all_trajectory"][2] = np.column_stack(
        (40.*np.sin(angle), 40.*(1.-np.cos(angle)), angle))
    # At 7, 4 and 1 m/s the stepwise braking is 6 m/s². The x-only
    # endpoint estimate incorrectly exceeds the 8 m/s² limit on this arc.
    yaw = np.array([.1, .2, .3])
    steps = np.array([3.5, 2., .5])[:, None] * np.column_stack((np.cos(yaw), np.sin(yaw)))
    turn = raw["all_trajectory"][3]
    turn[:3] = np.column_stack((np.cumsum(steps, axis=0), yaw))
    turn[3:] = turn[2]
    assert 2.*(turn[2, 0] - 15.)/1.5**2 < -KinematicLimits().max_braking
    bank = bridge._bank(raw, "A1")
    assert bank.poses[2, 2, 1] > KinematicLimits().max_offset
    assert bridge._admissible(bank, 2)
    assert bridge._admissible(bank, 2, rear_observed=True)
    assert bridge._admissible(bank, 3, rear_observed=True)
    assert not bridge._admissible(bank, 2, rear_observed=False)
    raw["all_trajectory"][0] = raw["all_trajectory"][2]
    assert bridge._admissible(bridge._bank(raw, "A1"), 2, rear_observed=False)


def test_ridge_uses_top_anchors_and_every_expansion():
    raw = _wote()
    raw["final_rewards"] = np.linspace(1., 0., 256)
    bank = bridge._bank(raw, "A2")
    assert bridge._design(bank, False).shape == (len(bank.poses), 14)
    assert bridge._design(bank, True).shape == (len(bank.poses), 32)

    def fit(labels):
        return bridge._ridge([(bank, labels)], ["one-trip"], [2.], nonlinear=True)

    labels = np.zeros(len(bank.poses))
    labels[32:256] = 1.
    np.testing.assert_array_equal(fit(labels), np.zeros(32))
    labels[-1] = 1.
    beta = fit(labels)
    assert np.linalg.norm(beta) > 0.
    np.testing.assert_allclose(fit(labels + 1.), beta, atol=1e-12)


def test_ridge_selects_penalty_on_disjoint_trips_and_refits_with_ht_weights():
    bank = bridge._bank(_wote(), "A1")
    # Only final_reward varies in the linear design, so the refit has a
    # closed-form coefficient. Each trip has two identical roots.
    fr = bank.candidate["final_reward"]
    variance = fr[:32].var()
    parents, weights = ["a", "b", "a", "b"], [3., 1., 3., 1.]
    aligned = [(bank, fr)]*4
    opposed = [(bank, fr), (bank, 1. - fr)]*2
    # Aligned rankings favor the smallest penalty. Opposing trips favor
    # maximum shrinkage, with the more heavily weighted trip winning the refit.
    assert bridge._ridge(aligned, parents, weights, False)[0] == pytest.approx(
        8.*variance / (8.*variance + 1.))
    assert bridge._ridge(opposed, parents, weights, False)[0] == pytest.approx(
        4.*variance / (8.*variance + 10000.))
    assert bridge._ridge(opposed, ["a"]*4, weights, False)[0] == pytest.approx(
        4.*variance / (8.*variance + 100.))


def test_parent_trip_clustered_bridge_release():
    bank = bridge._bank(_wote(), "A1")
    predicate = bridge.DrivingPredicate("eligible", "True", sensor="WoTE@1")

    def example(token, trip, gain, weight=1.):
        return bridge.Example(
            token=token, parent_trip=trip, bank=bank, gt={}, weight=weight,
            picks={"A": 0, "SharedShield": 0, "EP_boost": 2, "Brake_safe": 1},
            values={"A": .5, "SharedShield": .5, "EP_boost": .55, "Brake_safe": .55 + gain})

    def certify(gains, last_weight=1., trips=("a", "a", "a", "b", "c", "d")):
        graph = bridge.DrivingTheoryGraph()
        tracker = bridge.DrivingAmortizationTracker(graph.hybrid.credit)
        rows = [example("train", "train", .1)]
        held = [example(str(i), trip, gain, last_weight if trip == "d" else 1.)
                for i, (trip, gain) in enumerate(zip(trips, gains))]
        released = bridge._certify(graph, tracker, "select@1", "Brake_safe", "EP_boost",
                                   predicate, rows, held)
        assert len(tracker.proposals) == 1 and tracker.proposal_cost == len(held)
        assert graph.is_eligible("select@1") == released
        return released

    assert certify([.1]*5 + [-.06])  # One root falls below both anchors.
    assert not certify([.1]*5 + [-.06], trips=("a", "a", "a", "b", "c", "c"))
    assert not certify([-.1]*6)
    assert not certify([-.02]*6)  # Beats A, loses to the certified parent.
    assert not certify([.1]*5 + [-.06], last_weight=10.)
    assert certify([-.01]*5 + [.04], last_weight=10.)
    # The three positive roots share one trip. Root-wise SE would release this rule.
    assert not certify([.1]*3 + [-.06]*3)


def test_validation_selects_quartile_and_child_falls_back_to_global_expert():
    bank = bridge._bank(_wote(), "A1")

    def fold(name, n):
        rows = []
        for i in range(n):
            # The winning split isolates 15 discovery roots across four commands.
            scene = dict(bank.scene, score_gap=(i+.5)/n, safe_fraction=.68 if i >= .75*n else 1.)
            scene.update({f"command_{k}": float(k == i % 4) for k in range(4)})
            token = f"{name}-{i}"
            rows.append(bridge.Example(
                token=token, parent_trip=token, bank=bridge.Bank(bank.poses, scene, bank.candidate),
                gt={}, weight=1., picks={"A": 0, "SharedShield": 0, "EP_boost": 2, "Brake_safe": 1},
                values={"A": .5, "SharedShield": .5, "EP_boost": .6,
                        "Brake_safe": .9 if i < .25*n else .3}))
        return rows

    train, validation, held = fold("train", 60), fold("val", 20), fold("bridge", 24)
    policy, audit = bridge._fit_policy("WoTE", train, validation, held)
    assert audit["E_I"] > 0 and audit["coverage"] > 0
    assert policy.parent_cell[1] == "root@1" and len(policy.scopes) == 1
    assert len(policy.predicates) == 1
    child = bridge.Bank(bank.poses, dict(train[0].bank.scene), bank.candidate)
    expert, bits = policy.choose(child, child.scene)
    assert sum(bridge._bits(policy.predicates, r.scene("WoTE")) == bits for r in train) == 15
    assert expert == policy.vertical[bits] == "Brake_safe"
    assert policy.choose(train[-1].bank, train[-1].bank.scene)[0] == "EP_boost"
    horizontal, _ = bridge._fit_policy("WoTE", train, validation, held, horizontal_only=True)
    assert not horizontal.scopes and horizontal.choose(child, child.scene)[0] == "EP_boost"
    # Both points lie inside parent support. A gray child still abstains.
    child.scene["safe_fraction"] = .8
    assert policy.assess(child, bits) == ("GRAY", "A")
    child.scene["safe_fraction"] = .68
    assert policy.assess(child, bits) == ("ACTIVE", "EP_boost")
    child.scene["safe_fraction"] = 1.
    policy.graph.invalidate([policy.scopes[bits][1]])
    assert policy.assess(child, bits) == ("ACTIVE", "EP_boost")
    policy.graph.invalidate(["root@1"])
    assert policy.assess(child, bits) == ("OUT", "A")


def test_official_history_comfort_and_reference_parity():
    fields = dict(pdm_score=.7, no_at_fault_collisions=1., drivable_area_compliance=1.,
                  ego_progress=.4, time_to_collision_within_bound=.9, history_comfort=.2, comfort=.8)
    vector = rif._metric_vector((fields, None))
    assert vector == [.7, 1., 1., .4, .9, .2]
    with pytest.raises(ValueError, match="Reference scores"):
        rif.aggregate_rif([{"A": {"R": vector, "I": vector, "F": [0.]*6}}])


def _score(poses, near):
    return 1.-abs(float(poses[-1, 0])-(24. if near else 40.))/32.


def _mock_scorer(cache):
    near = cache.current_tracked_objects[0].tracked_objects.tracked_objects[0].box.center.x < 50.
    def score(poses, policy):
        traffic = policy.simulate_environment(poses, cache)
        return [_score(poses, near)+traffic[0], 1., 1., float(poses[-1, 0])/40., 1., 1.]
    return score, None, NS(simulate_environment=lambda poses, scene: [0.]*len(poses))


def _fixtures(directory):
    rows, raw, replay = [], [], []
    for i in range(16):
        near, token, log = i % 2 == 0, f"t{i}", f"log{i//2}"
        rows.append(dict(token=token, parent_trip=log, log_name=log, stratum="near" if near else "far",
                         weight=3 if near else 1, split="train_discovery" if i < 10 else "train_calibration"))
        sample = _wote(near)
        raw.append(sample)
        replay.append([_score(p, near) for p in sample["all_trajectory"]])
        path = directory / log / "unknown" / token / "metric_cache.pkl.gz"
        path.parent.mkdir(parents=True)
        with (gzip.open if near else lzma.open)(path, "wb") as stream:
            pickle.dump(_cache(near), stream)
    tokens = [r["token"] for r in rows]
    (directory/"roots.json").write_text(json.dumps({"roots": rows}))
    (directory/"kill.json").write_text(json.dumps({"kill1_verdict": "A1_PLUS_A2_HYBRID"}))
    batch = directory/"shard_0000"
    batch.mkdir()
    np.savez(batch/"batch_0000.npz", tokens=tokens, top1_index=np.zeros(len(rows), np.int64),
             **{k: np.stack([r[k] for r in raw]) for k in raw[0]})
    np.savez(directory/"replay.npz", tokens=tokens[::-1], pdm_score=np.array(replay[::-1], np.float32))
    return rows


def _pipeline(inputs, out, m, workers):
    def run(cmd, *opts):
        main([cmd, "--roots-json", str(inputs/"roots.json"), "--out-dir", str(out), *map(str, opts)])

    def shard(cmd, i, *opts):
        run(cmd, "--num-shards", m, "--shard-idx", i, "--workers", workers,
            "--metric-cache-dir", inputs, *opts)

    for i in reversed(range(m)):
        shard("extract-features-shard", i, "--cache-dir", inputs, "--kill1-json", inputs/"kill.json")
    run("merge-features", "--num-shards", m)
    run("fit-and-eval-replay", "--replay-npz", inputs/"replay.npz")
    for i in range(m):
        if i == m-1:
            with pytest.raises(ValueError, match="Missing R/I/F shard"):
                run("merge-e8", "--num-shards", m)
        shard("eval-rif-shard", i)
    run("merge-e8", "--num-shards", m)
    return (out/"fast_gate3_e8_summary.json").read_bytes()


def test_all_stages_replay_isolation_and_shard_parity(tmp_path, monkeypatch):
    rows = _fixtures(tmp_path)
    monkeypatch.setattr(rif, "_official_scorer", _mock_scorer)
    monkeypatch.setattr(rif, "_idm_policy", lambda sampling, maps: NS(
        simulate_environment=lambda poses, scene: [-.05]*len(poses)))
    # Supply a repeatable clock only to the test. Production measures perf_counter_ns.
    monkeypatch.setattr(bridge, "perf_counter_ns", count(step=100000).__next__)
    one = _pipeline(tmp_path, tmp_path/"one", 1, 1)
    many = _pipeline(tmp_path, tmp_path/"many", 3, 2)
    assert one == many
    summary = json.loads(one)
    assert set(summary["regimes"]) == {"A1", "A2"}
    assert summary["calibration_n"] == 6 and summary["max_replay_error"] == 0.
    for name, record in summary["regimes"].items():
        folds = record["folds"]
        parents = sum(folds.values(), [])
        assert len(set(parents)) == len(parents) == 5
        assert set(parents).isdisjoint(r["parent_trip"] for r in rows[10:])
        assert set(record["replay"]["raw"]["J"]) == set(bridge.ARMS)
        assert record["replay"]["raw"]["J"]["A"] == .75
        assert record["replay"]["ht"]["J"]["A"] == .625
        assert record["audit"]["D"]["E_I"] > 0 and record["audit"]["B"]["released"] > 0
        assert record["audit"]["D"]["online_prefix_checks"] == 2
        assert record["replay"]["ht"]["eta_transfer"] == pytest.approx(1.)
        assert record["replay"]["ht"]["kill3a"] == "PROCEED_TERMINAL_EVAL"
        assert record["rif"]["ht"]["A"]["D_response"]["score"] == 0.
        assert set(record["latency_ms"]) == set(bridge.TIMES)
        assert record["latency_ms"]["T_total"]["P95"] == pytest.approx(.6)
        for mode in ("B0-Intent", "B1"):
            assert set(record["non_degradation"][mode]["D"]) >= {"L1", "L2", "L3", "L4", "L5", "ht"}
            assert "Q" in record["continuation"]["ht"]["D"][mode]
    assert "real-perception-initialized hybrid closed-loop continuation" in (
        tmp_path/"many"/"fast_gate3_e8_report.md").read_text()
    with np.load(tmp_path/"one"/"e8_selected_trajectories.npz", allow_pickle=False) as archive:
        assert archive["trajectories"].shape == (6, 2, len(bridge.ARMS), 8, 3)
        assert archive["tokens"].tolist() == [r["token"] for r in rows[10:]]
        assert archive["indices"][:, 0].max() < 256
        assert archive["indices"][:, 1, bridge.ARMS.index("D")].max() >= 256
        before = archive["trajectories"].copy()
    labels = load_replay(tmp_path/"replay.npz", rows)
    labels[10:] = 1. - labels[10:]
    np.savez(tmp_path/"changed.npz", tokens=[r["token"] for r in rows], pdm_score=labels)
    main(["fit-and-eval-replay", "--roots-json", str(tmp_path/"roots.json"), "--out-dir",
          str(tmp_path/"one"), "--replay-npz", str(tmp_path/"changed.npz")])
    with np.load(tmp_path/"one"/"e8_selected_trajectories.npz") as changed:
        np.testing.assert_array_equal(before, changed["trajectories"])
    part = next((tmp_path/"many"/"rif_shards").glob("*.json"))
    receipt = json.loads(part.read_text())
    receipt["tokens_sha256"] = "stale"
    part.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="checksum"):
        main(["merge-e8", "--roots-json", str(tmp_path/"roots.json"), "--out-dir", str(tmp_path/"many"),
              "--num-shards", "3"])


def test_overlapping_parent_trip_rejected(tmp_path):
    rows = _fixtures(tmp_path)
    rows[10]["parent_trip"] = rows[0]["parent_trip"]
    path = tmp_path/"roots.json"
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="parent trip"):
        load_roots(path)


def test_lockbox_shortlist_pipeline_and_deferred_replay(tmp_path, monkeypatch):
    from hashlib import sha256
    from hegel_drive_2d.layer15 import shards

    roots = _fixtures(tmp_path)
    for i, row in enumerate(roots):
        row["split"] = "train_discovery" if i < 8 else "train_bridge" if i < 12 else "train_lockbox"
    path = tmp_path / "roots.json"
    path.write_text(json.dumps(roots))
    dev = [r["token"] for r in roots[:12]]
    out = tmp_path / "run"
    monkeypatch.setattr(rif, "_official_scorer", _mock_scorer)
    monkeypatch.setattr(rif, "_idm_policy", lambda sampling, maps: NS(
        simulate_environment=lambda poses, scene: [-.05]*len(poses)))

    def run(cmd, *options, dest=out):
        main([cmd, "--roots-json", str(path), "--out-dir", str(dest), *map(str, options)])

    def shard(cmd, k, *options, dest=out):
        run(cmd, "--num-shards", 3, "--shard-idx", k, "--metric-cache-dir", tmp_path,
            "--workers", 1, *options, dest=dest)

    for k in range(3):
        shard("extract-features-shard", k, "--cache-dir", tmp_path, "--action-regime", "both",
              dest=tmp_path)
    run("merge-features", "--num-shards", 3, dest=tmp_path)
    sources = ["--features-dir", tmp_path, "--shortlist-k", 15]
    with monkeypatch.context() as guard:
        read_cache = shards.read_metric_cache

        def dev_only(directory, root):
            assert root["token"] in dev
            return read_cache(directory, root)

        guard.setattr(shards, "read_metric_cache", dev_only)
        for k in (2, 1, 0):
            shard("score-shortlist-shard", k, *sources, "--dev-only", "--replay-npz", tmp_path/"replay.npz")
    merge = ["merge-shortlist-labels", "--dev-only", "--num-shards", 3]
    part = next((out/"shortlist_shards").glob("*.npz"))
    original = part.read_bytes()
    part.write_bytes(original + b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        run(*merge)
    part.write_bytes(original)
    run(*merge)
    labels_path = out/"e8_shortlist_labels.npz"
    receipt = json.loads(labels_path.with_suffix(".json").read_text())
    assert receipt["parity_ok"] and receipt["parity_n"] == 5 and receipt["parity_source"] == "batch"
    assert receipt["features_json_sha256"] == sha256((tmp_path/"e8_features.json").read_bytes()).hexdigest()
    with np.load(labels_path) as labels:
        assert labels["tokens"].tolist() == dev
        for field in ("shortlist_indices", "replay_scores", "idm_scores", "b0_collision",
                      "b1_collision", "b0_q", "b1_q"):
            assert labels[field].shape == (12, 15 + len(bridge._bank(_wote(), "A2").poses) - 256)
        np.testing.assert_allclose(labels["idm_scores"], labels["replay_scores"] - .05)
    fit = ["fit-and-eval-replay", *sources, "--shortlist-labels-npz", labels_path]
    with pytest.raises(ValueError, match="width"):
        run(*fit, "--shortlist-k", 14)
    run(*fit)
    with np.load(out/"e8_selected_trajectories.npz") as z:
        assert z["tokens"].tolist() == [r["token"] for r in roots[12:]]
        assert np.isnan(z["replay_scores"]).all()
        selected = z["indices"]
        np.testing.assert_array_equal(selected[:, :, bridge.ARMS.index("M_00")],
                                      selected[:, :, bridge.ARMS.index("SharedShield")])
        assert np.all((selected < 15) | (selected >= 256))
    for k in range(3):
        shard("eval-rif-shard", k)
    run("merge-e8", "--num-shards", 3)
    result = json.loads((out/"fast_gate3_e8_summary.json").read_text())
    assert result["eval_split"] == "train_lockbox" and result["calibration_n"] == 4
    assert result["max_replay_error"] is None and result["replay_parity_entries"] == 0
    for record in result["regimes"].values():
        audit = record["audit"]["D"]
        assert audit["discovery_n"] == 8 and audit["online_prefix_checks"] == 2
        assert audit["rule_diagnostics"]["root@1"]["n_clusters"] == 2
        assert record["replay"]["ht"]["J"]["A"] == .625
        assert record["idm"]["ht"]["J"]["A"] == pytest.approx(.575)
        assert record["root_level_if_diagnostics"]["total_entries"] == 4 * 6 * len(bridge.ARMS)
        for mode, key in (("R", "replay"), ("I", "idm")):
            stats, contrast = record[key]["ht"], record["paired_linear_contrast"][mode]
            assert contrast["n_clusters"] == 2
            assert contrast["mean"] == pytest.approx(stats["G_deploy"] - .7 * stats["G_oracle"])
            means = stats["J"]
            assert stats["I_VH"] == pytest.approx(means["D"] - means["M_01"] - means["M_10"] + means["M_00"])
    report = (out/"fast_gate3_e8_report.md").read_text()
    assert "train_lockbox" in report and "random_child_dropout" in report
    assert "delta_Q_B1 - delta_Q_B0" in report and "Delta_I(pi) = Delta_R(pi)" in report
    # Full replay only fills post-decision scores, including the exact A2 suffix.
    run(*fit, "--replay-npz", tmp_path/"replay.npz")
    with np.load(out/"e8_selected_trajectories.npz") as z:
        np.testing.assert_array_equal(selected, z["indices"])
        assert np.isfinite(z["replay_scores"]).all()


def test_shortlist_independent_scores_self_check_and_feature_binding(tmp_path, monkeypatch):
    _fixtures(tmp_path)
    calls = []

    def scorer(cache):
        score, sampling, replay = _mock_scorer(cache)

        def single(poses, policy):
            assert poses.shape == (8, 3)
            calls.append("R" if policy is replay else "I")
            return score(poses, policy)

        return single, sampling, replay

    monkeypatch.setattr(rif, "_official_scorer", scorer)
    monkeypatch.setattr(rif, "_idm_policy", lambda sampling, maps: NS(
        simulate_environment=lambda poses, scene: [0.]*len(poses)))
    base = ["--roots-json", str(tmp_path/"roots.json"), "--out-dir", str(tmp_path)]
    merge = [*base, "--num-shards", "1"]
    shard = [*merge, "--shard-idx", "0", "--metric-cache-dir", str(tmp_path)]
    main(["extract-features-shard", *shard, "--cache-dir", str(tmp_path)])
    main(["merge-features", *merge])
    main(["score-shortlist-shard", *shard, "--dev-only"])
    # Repeated poses still get independent calls, including the five-root replay canary.
    assert calls.count("R") == 15 * (10 + 5) and calls.count("I") == 15 * 10
    main(["merge-shortlist-labels", *merge, "--dev-only"])
    receipt = json.loads((tmp_path/"e8_shortlist_labels.json").read_text())
    assert receipt["parity_source"] == "repeat_single" and receipt["max_parity_diff"] == 0.
    manifest = tmp_path/"e8_features.json"
    manifest.write_text(manifest.read_text() + " ")
    with pytest.raises(ValueError, match="checksum"):
        main(["fit-and-eval-replay", *base, "--shortlist-labels-npz", str(tmp_path/"e8_shortlist_labels.npz")])


def test_multi_regime_discovery_and_clustered_release():
    bank = bridge._bank(_wote(), "A1", 15)
    predicate = bridge.DrivingPredicate("eligible", "True", sensor="WoTE@1")

    def row(i, r=.1, reactive=.1, b0=0, b1=0):
        def values(delta):
            return dict(A=.5, SharedShield=.51, EP_boost=.52, Brake_dx=.52 + delta)

        return bridge.Example(str(i), bank, {}, dict(A=0, SharedShield=0, EP_boost=2, Brake_dx=1),
                              values(.5*(r + reactive)), 2. if i == 0 else 1., str(i//2),
                              values(r), values(reactive), dict(A=0, Brake_dx=b0), dict(A=0, Brake_dx=b1))

    assert bridge._winner([row(0, -.023, .2)]) == "EP_boost"
    assert bridge._winner([row(0, .2, -.023)]) == "EP_boost"
    assert bridge._winner([row(0, -.021, .2)]) == "Brake_dx"
    assert bridge._winner([row(0, -.022, .2)]) == "Brake_dx"

    def certify(held):
        graph = bridge.DrivingTheoryGraph()
        tracker = bridge.DrivingAmortizationTracker(graph.hybrid.credit)
        diagnostics = {}
        ok = bridge._certify(graph, tracker, "select@1", "Brake_dx", "EP_boost", predicate,
                             [row(10)], held, diagnostics)
        detail = diagnostics["select@1"]
        assert detail["passed"] == ok == graph.is_eligible("select@1")
        return detail

    held = [row(i) for i in range(8)]
    passing = certify(held)
    assert passing["passed"] and passing["n_clusters"] == 4
    assert passing["n_eff_trip"] == pytest.approx(9**2 / (3**2 + 3 * 2**2))
    assert passing["mean_R"] == pytest.approx(.1) and passing["lcb_I"] == pytest.approx(.1)
    assert passing["mean_bal_vs_shield"] == pytest.approx(.11)
    assert not certify(held[:6])["passed"]
    for mode in ("b0", "b1"):
        veto = certify([row(0, **{mode: 1}), *held[1:]])
        assert not veto["passed"] and veto["v_severe_" + mode] == 1
    for r, reactive in ((-.0015, .2), (.2, -.0015)):
        assert not certify([row(i, r, reactive) for i in range(8)])["passed"]
    assert certify([row(i, -.0005, .2) for i in range(8)])["passed"]
    assert certify([row(i, -.001, .2) for i in range(8)])["passed"]
    uncertain = certify([row(i, -.11 if i < 2 else .06, .2) for i in range(8)])
    assert uncertain["mean_R"] > 0. and uncertain["lcb_R"] < -.001 and not uncertain["passed"]


def test_balanced_fit_never_indexes_lockbox_labels(monkeypatch):
    roots = [dict(token=str(i), parent_trip=str(i), weight=1., split=role)
             for i, role in enumerate(["train_discovery"]*30 + ["train_bridge"]*8 + ["train_lockbox"]*4)]
    raw = _wote()
    raw["sim_rewards"][0, 0] = .1  # A is outside the shield (catastrophic NC < 0.5) but remains the reference.
    gt = features.extract_gt_predecision_features(_cache())
    data = dict(gt_keys=np.array(list(gt)), gt=np.tile(list(gt.values()), (len(roots), 1)),
                **{k: np.stack([v]*len(roots)) for k, v in raw.items()})

    class DevOnly:
        def __init__(self, values):
            self.values = values

        def __getitem__(self, i):
            assert roots[i]["split"] != "train_lockbox"
            return self.values

    labels = dict(tokens=np.array([r["token"] for r in roots]),
                  shortlist_indices=np.tile(np.arange(15), (len(roots), 1)),
                  replay_scores=DevOnly(np.linspace(.2, .4, 15)),
                  idm_scores=DevOnly(np.linspace(.8, .6, 15)),
                  b0_collision=DevOnly(np.zeros(15)), b1_collision=DevOnly(np.zeros(15)))
    ridge = bridge._ridge
    fitted = []

    def fit(train, parents, weights, nonlinear):
        assert parents == [str(i) for i in range(30)]
        for bank, target in train:
            np.testing.assert_allclose(target[bank.shortlist], .5)
        fitted.append(nonlinear)
        return ridge(train, parents, weights, nonlinear)

    monkeypatch.setattr(bridge, "_ridge", fit)
    summary, decisions = bridge.fit_and_evaluate(roots, data, shortlist_k=15, shortlist_labels=labels)
    assert fitted == [False, True]
    assert summary["audit"]["D"]["discovery_n"] == 30
    assert summary["audit"]["vertical_transfer_status"] == summary["vertical_transfer_status"] == "UNIDENTIFIED"
    assert np.all(decisions["indices"][:, 0] == 0)
    assert np.all((decisions["indices"][:, 1:] > 0) & (decisions["indices"][:, 1:] < 15))
    labels["shortlist_indices"][0, 1] = 100
    with pytest.raises(ValueError, match="shortlist indices"):
        bridge.fit_and_evaluate(roots, data, shortlist_k=15, shortlist_labels=labels)


def test_frozen_transfer_matched_dropout_and_paired_contrast(monkeypatch):
    roots = [dict(token=str(i), parent_trip=str(i//2), weight=i+1) for i in range(8)]
    raw = _wote()
    gt = features.extract_gt_predecision_features(_cache())
    guard = KnowledgeGuard(("speed", "safe_fraction"), (LocalSupport((10., 1.), (1., .1)),))
    graph = NS(is_eligible=lambda key: True,
               recertification=NS(certificates={"child": NS(action_id="Brake_dx")}))
    predicate = bridge.DrivingPredicate("near", "public.front_gap < 30", sensor="GT@1")
    policies = {"B": bridge.Policy("GT", (predicate,), graph, {(True,): (guard, "child")}, {}),
                "D": bridge.Policy("WoTE", (), graph, {(): (guard, "child")}, {}),
                "M_01": bridge.Policy("WoTE", (), None, {}, {})}

    def noise(scene, level, rng):
        return dict(scene, front_gap=100. if scene["front_gap"] < 2 else 0.)

    monkeypatch.setattr(bridge, "perturb_gt_features", noise)

    def matrix(labels):
        return bridge.evaluate_frozen_transfer_matrix(
            roots, list(range(8)), lambda i: raw, lambda i: dict(gt, front_gap=i if i < 4 else 100.),
            labels, "A1", 9, policies, {}, 15)

    gains = np.arange(1., 9.) / 10.
    result = matrix(lambda i, bank: np.r_[0., gains[i], np.zeros(254)])
    assert result["vertical_transfer_status"] == "IDENTIFIED"
    control = [r for r in result["rows"] if r["input"] == "random_child_dropout"]
    assert len(control) == 3 and all(len(r["dropped_tokens"]) == 2 for r in control)
    low = next(r for r in result["rows"] if r["tree"] == "B" and r["input"] == "Low noise")
    assert low["child_to_parent_rate"] == control[0]["child_to_parent_rate"] == .25
    assert low["parent_to_child_rate"] == .5 and low["action_change_rate_vs_M01"] == .75
    assert control[0]["parent_to_child_rate"] == 0.
    contrast = result["paired_linear_contrast"]
    paired = gains.copy()
    paired[:4] *= .3
    weights = np.arange(1., 9.)
    mean = np.average(paired, weights=weights)
    residual = ((paired-mean)*weights).reshape(4, 2).sum(axis=1)
    se = np.sqrt(4./3. * (residual @ residual)) / weights.sum()
    assert contrast["mean"] == pytest.approx(mean)
    assert contrast["se"] == pytest.approx(se)
    assert contrast["lcb_95"] == pytest.approx(mean - 1.96*se)
    assert contrast["passed"]
    policies["D"].scopes.clear()
    unlabeled = matrix(None)
    assert unlabeled["vertical_transfer_status"] == "UNIDENTIFIED"
    assert all(r["raw"] is None and r["ht"] is None for r in unlabeled["rows"])
    assert control[0]["dropped_tokens"] == next(
        r["dropped_tokens"] for r in unlabeled["rows"] if r["input"] == "random_child_dropout")


def test_late_a2_and_adverse_bridge_evidence(tmp_path, monkeypatch):
    rows = _fixtures(tmp_path)
    base = ["--roots-json", str(tmp_path/"roots.json"), "--out-dir", str(tmp_path)]
    job = [*base, "--metric-cache-dir", str(tmp_path), "--num-shards", "1", "--shard-idx", "0"]
    main(["extract-features-shard", *job, "--cache-dir", str(tmp_path)])
    merge = ["merge-features", *base, "--num-shards", "1", "--action-regime", "both"]
    with pytest.raises(ValueError, match="Missing a2 shard"):
        main(merge)
    monkeypatch.setattr(rif, "_official_scorer", _mock_scorer)
    main(["score-a2-shard", *job])
    main(merge)
    with np.load(tmp_path/"e8_features.npz") as z:
        data = dict(z)
    assert not {"scores", "pdm_score", "future_tracked_objects", "trajectory"}.intersection(data)
    # Older Stage 1 banks lack the new derived features. Only raw WoTE and GT are needed.
    data = {k: data[k] for k in (*features.WOTE, "gt", "gt_keys")}
    labels = load_replay(tmp_path/"replay.npz", rows)
    _, folds = bridge._folds(rows, 77)
    labels[folds["bridge"]] = 1.-labels[folds["bridge"]]
    summary, result = bridge.fit_and_evaluate(rows, data, labels, "A1", 77)
    assert summary["audit"]["D"]["rejected"] == {"BLOCK": 1}
    assert summary["audit"]["D"]["released"] == 0
    assert summary["audit"]["D"]["parent_rejection"] == "BLOCK"
    assert summary["audit"]["D"]["total_rejected"] == {"BLOCK": 2}
    assert summary["audit"]["D"]["proposals"] == 2
    assert summary["replay"]["ht"]["kill3a"] == "NO_POSITIVE_ORACLE_GAIN"
    np.testing.assert_array_equal(result["indices"][:, -1], result["indices"][:, 0])


def test_python_39_syntax_and_runtime_type_checks():
    root = Path(__file__).resolve().parents[2]
    modules = list((root/"src/hegel_drive_2d/layer15").rglob("*.py"))
    modules.append(root/"scripts/run_fast_gate3_e8_layer15.py")
    for source in modules:
        tree = ast.parse(source.read_text(), filename=str(source), feature_version=(3, 9))
        assert any(isinstance(node, ast.ImportFrom) and node.module == "__future__"
                   and any(a.name == "annotations" for a in node.names) for node in tree.body)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("isinstance", "issubclass"):
                assert not any(isinstance(child, ast.BitOr) for child in ast.walk(node.args[1]))


def test_rif_positive_control_crossing_response(monkeypatch):
    times = np.arange(1, 9) * .5
    fast = _wote()["all_trajectory"][0]
    slow = fast.copy()
    slow[:, 0] *= .5
    # At 2 seconds the faster ego reaches x=20 just as the opponent crosses y=0.
    crossing = np.column_stack((np.full(8, 20.), 4. * times - 8.))
    yielding = crossing.copy()
    yielding[:, 1] = np.minimum(yielding[:, 1], -4.)

    class CrossingOpponent:
        def simulate_environment(self, ego, scene):
            approaching_fast = ego[0, 0] > 3.
            return yielding if approaching_fast == scene.yield_to_fast else crossing

    def scorer(scene):
        def score(ego, policy):
            opponent = policy.simulate_environment(ego, scene)
            clearance = np.linalg.norm(ego[:, :2] - opponent, axis=1)
            clear = float(clearance.min() > 2.)
            return [clear, clear, 1., 1., 1., 1.]

        return score, None, NS(simulate_environment=lambda ego, scene: crossing)

    monkeypatch.setattr(rif, "_official_scorer", scorer)
    monkeypatch.setattr(rif, "_idm_policy", lambda sampling, maps: CrossingOpponent())
    arms = {"A": slow, "D": fast}
    rescue = rif.evaluate_rif(NS(yield_to_fast=True), arms)
    assert rescue["A"]["I"] == rescue["A"]["F"]
    assert rescue["D"]["I"][:2] == [1., 1.] and rescue["D"]["F"][:2] == [0., 0.]
    response = rif.aggregate_rif([rescue])["D"]["D_response"]
    assert response["score"] == response["NC"] == 1.
    assert rif.root_level_if_diagnostics([rescue]) == dict(
        max_abs_diff=1., nonzero_count=2, total_entries=12, per_arm_max_abs_diff={"A": 0., "D": 1.})

    # Reverse which ego speed induces yielding. Equal and opposite responses cancel in the mean.
    harm = rif.evaluate_rif(NS(yield_to_fast=False), arms)
    assert rif.aggregate_rif([harm])["D"]["D_response"]["score"] == -1.
    assert rif.aggregate_rif([rescue, harm])["D"]["D_response"]["score"] == 0.
    audit = rif.root_level_if_diagnostics([rescue, harm])
    assert audit["nonzero_count"] == 4 and audit["total_entries"] == 24
    assert audit["max_abs_diff"] == audit["per_arm_max_abs_diff"]["D"] == 1.


def test_paired_transition_3x3_weighted_counts_and_censoring_bounds():
    from itertools import product
    from hegel_drive_2d.layer15.reporting import _non_degradation, _paired_transition_3x3

    def outcome(state):
        return dict(collision=state == "Collision", censored=state == "Censored",
                    contact_id="crossing", impact_speed=2., progress_loss=0., peak_braking=0.,
                    min_margin=0., intervention_rate=0., rear_risk=0.)

    states = ("Safe", "Collision", "Censored")
    pairs = list(product(states, repeat=2))
    weights = np.arange(1., 10.) ** 2
    anchor = [outcome(a) for a, _ in pairs]
    current = [outcome(c) for _, c in pairs]
    table = _paired_transition_3x3(current, anchor, weights)
    for (a, c), weight in zip(pairs, weights):
        assert table["raw_counts"][a][c] == 1
        assert table["ht_rates"][a][c] == pytest.approx(weight / weights.sum())
    assert table["confirmed_collision_rescue_ht"] == pytest.approx(16. / weights.sum())
    assert table["confirmed_new_collision_ht"] == pytest.approx(4. / weights.sum())
    assert table["censoring_resolution_ht"] == pytest.approx(49. / weights.sum())
    assert table["newly_censored_ht"] == pytest.approx(9. / weights.sum())
    assert table["censored_to_collision_ht"] == pytest.approx(64. / weights.sum())

    # Enumerate all 64 completions, including both endpoints of the last pair.
    def completions(rows):
        return product(*[(0, 1) if r["censored"] else (int(r["collision"]),) for r in rows])

    deltas = [np.average(np.array(c) - a, weights=weights)
              for c, a in product(completions(current), completions(anchor))]
    assert table["conservative_net_collision_bounds_ht"] == pytest.approx([min(deltas), max(deltas)])
    modes = ("B0-Intent", "B1")
    rows = [{arm: dict.fromkeys(modes, row) for arm, row in (("A", a), ("SharedShield", a), ("D", c))}
            for a, c in zip(anchor, current)]
    result = _non_degradation([str(i) for i in range(len(rows))], rows, weights)
    for mode in modes:
        for ref in ("pi_0", "pi_previous"):
            assert result[mode]["D"]["ht"][ref]["transition_3x3"] == table
