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
