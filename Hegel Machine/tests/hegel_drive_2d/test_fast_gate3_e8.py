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
    policy = bridge.Policy("WoTE", (), None, {(0,): (guard, "unused")}, {})
    bank, pick, _, state, _ = bridge._deploy(_wote(), "A1", policy, {})
    assert state == "GRAY" and pick == bank.base


def test_shared_shield_rejects_unknown_rear_lateral_move_and_unsafe_heads():
    raw = _wote()
    raw["all_trajectory"][2, 2, 1] = .5
    raw["sim_rewards"][3, 3] = .1
    bank = bridge._bank(raw, "A1")
    assert bridge._admissible(bank, 1)
    assert not bridge._admissible(bank, 2)
    assert not bridge._admissible(bank, 3)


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
    labels = load_replay(tmp_path/"replay.npz", rows)
    _, folds = bridge._folds(rows, 77)
    labels[folds["bridge"]] = 1.-labels[folds["bridge"]]
    summary, result = bridge.fit_and_evaluate(rows, data, labels, "A1", 77)
    assert summary["audit"]["D"]["rejected"] == {"BLOCK": 1}
    assert summary["audit"]["D"]["released"] == 0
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
