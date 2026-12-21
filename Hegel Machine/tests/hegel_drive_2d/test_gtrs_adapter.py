"""CPU checks for GTRS-Dense DEV qualification and its shard boundaries."""
from __future__ import annotations

import csv
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import gtrs_dev_export_shard as export_cli
import gtrs_dev_score_shard as score_cli
import run_gtrs_dev_qual as qual_cli
from hegel_drive_2d.layer15 import bridge_e8 as v1
from hegel_drive_2d.layer15 import gtrs_adapter as ga, shards


def test_gtrs_cli_native_sampling_resume_and_integrity(tmp_path, monkeypatch):
    splits = ("train_discovery", "train_bridge", "train_lockbox")
    roots = [dict(token=f"t{i}", log_name=f"log{i}", parent_trip=f"p{i}", stratum="s",
                  split=splits[i % 3], weight=1.) for i in range(6)]
    path = tmp_path / "roots.json"
    path.write_text(json.dumps({"roots": roots}))
    vocab_path, ckpt = tmp_path / "8192.npy", tmp_path / "gtrs_dense_vov.ckpt"
    vocab = np.zeros((8192, 40, 3), np.float32)
    vocab[:, :, 0] = np.arange(8192)[:, None] + np.arange(40) * .01
    np.save(vocab_path, vocab)
    ckpt.write_bytes(b"cpu fixture")
    monkeypatch.setattr(ga, "GTRS_CKPT_SHA256", shards._file_digest(ckpt))
    monkeypatch.setattr(ga, "GTRS_VOCAB8192_SHA256", shards._file_digest(vocab_path))
    monkeypatch.setenv("GTRS_CKPT", str(ckpt))
    monkeypatch.setenv("GTRS_VOCAB_NPY", str(vocab_path))
    monkeypatch.setenv("NUPLAN_MAPS_ROOT", str(tmp_path))
    inferred, calls = [], []

    def infer(rows, *args):
        for r in rows:
            inferred.append(r["token"])
            best = 5000 + int(r["token"][1:])
            imi = np.full(8192, -15.)
            imi[best] = -.01
            yield imi, dict.fromkeys(ga.GTRS_HEAD_KEYS, np.ones(8192)), np.zeros(8), best, 1.

    monkeypatch.setattr(export_cli, "_infer", infer)
    common = ["--roots-json", str(path), "--out-dir", str(tmp_path)]
    for k in (1, 0):
        argv = common + ["--num-shards", "2", "--shard-idx", str(k)]
        assert export_cli.main(argv) == export_cli.main(argv)
    assert len(inferred) == 6
    exported, bindings = ga.load_gtrs_exports(tmp_path, roots)
    assert bindings["export_parity_ok"] == 6 and bindings["prefix_checks_ok"] == 3
    np.testing.assert_array_equal(exported["shortlists"][:, 0], np.arange(5000, 5006))

    def module(name, **kwargs):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**kwargs))

    observation = SimpleNamespace()

    def pdm(scene, traj, sampling, simulator, scorer, policy):
        assert sampling.num_poses == 40 and sampling.interval_length == .1
        assert traj.trajectory_sampling is sampling and scene.observation is not observation
        anchor = int(traj.poses[0, 0])
        np.testing.assert_array_equal(traj.poses, vocab[anchor])
        calls.append(policy)
        if scene.token == "t2" and policy == "idm" and anchor == 2:
            raise AssertionError("simulated invalid map rail")
        return dict(pdm_score=.7, no_at_fault_collisions=1., drivable_area_compliance=1.,
                    ego_progress=.4, time_to_collision_within_bound=.9, history_comfort=.2)

    def continuation(cache, trajectories):
        assert trajectories["A"] is trajectories["c0"] and len(trajectories) == 16
        row = int(cache.token[1:])
        for i, anchor in enumerate(exported["shortlists"][row]):
            np.testing.assert_array_equal(trajectories[f"c{i}"], vocab[anchor, ga.GTRS_SAMP8])
        return {k: {"B0-Intent": dict(collision=0, Q=.8), "B1": dict(collision=1, Q=-1.)}
                for k in trajectories}

    planner = "navsim.planning.simulation.planner.pdm_planner."
    module("navsim.common.dataclasses", Trajectory=SimpleNamespace)
    module("navsim.evaluate.pdm_score", pdm_score=pdm)
    module(planner + "scoring.pdm_scorer", PDMScorer=lambda s: s)
    module(planner + "simulation.pdm_simulator", PDMSimulator=lambda s: s)
    module("navsim.traffic_agents_policies.log_replay_traffic_agents", LogReplayTrafficAgents=lambda s: "R")
    module("nuplan.planning.simulation.trajectory.trajectory_sampling", TrajectorySampling=SimpleNamespace)
    monkeypatch.setattr(score_cli, "read_metric_cache", lambda d, r: SimpleNamespace(
        token=r["token"], observation=observation))
    monkeypatch.setattr(score_cli.rif_eval, "_idm_policy", lambda sampling, maps: "idm")
    monkeypatch.setattr(score_cli, "evaluate_continuation", continuation)
    for k in range(3):
        argv = common + ["--num-shards", "3", "--shard-idx", str(k), "--workers", "1",
                         "--metric-cache-dir", str(tmp_path), "--maps-root", str(tmp_path),
                         "--export-dir", str(tmp_path), "--vocab-npy", str(vocab_path)]
        receipt = score_cli.main(argv)
        count = len(calls)
        assert score_cli.main(argv) == receipt and len(calls) == count
    scores, evidence = ga.load_gtrs_scores(tmp_path, roots, 3, exported, bindings)
    assert evidence["parity_n"] == 5 and evidence["max_replay_parity_diff"] == 0.
    assert calls.count("R") == (6 + 5 + 3) * 15
    assert scores["idm_valid"].tolist() == [True, True, False, True, True, True]
    assert np.isnan(scores["metrics_i"][2]).all() and np.isfinite(scores["metrics_r"]).all()
    assert scores["b1_collision"].all() and not scores["b0_collision"].any()
    score_path = tmp_path / "score_shards/gtrs_score_002_of_003.npz"
    score_path.write_bytes(score_path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        ga.load_gtrs_scores(tmp_path, roots, 3, exported, bindings)
    score_cli.main(argv)
    ga.load_gtrs_scores(tmp_path, roots, 3, exported, bindings)
    receipt_path = tmp_path / "export_shards/gtrs_export_000_of_002.json"
    receipt_path.write_text(json.dumps(dict(json.loads(receipt_path.read_text()), parity_ok=0)))
    with pytest.raises(ValueError, match="receipt"):
        ga.load_gtrs_exports(tmp_path, roots)


def _vocab():
    poses = np.zeros((8192, 8, 3))
    poses[:, -1, 0] = np.arange(8192, dtype=float) * 2.
    probs = {k: np.full(8192, .95) for k in ga.GTRS_HEAD_KEYS}
    return poses, probs


def test_native_score_and_full_stable_streams():
    poses, probs = _vocab()
    imi = np.full(8192, -20.)
    imi[[5200, 7800]] = -.7
    scores = ga.compute_native_gtrs_score(imi, **probs)
    np.testing.assert_allclose(scores, .03 * imi + 1.3 * np.log(.95) + 6. * np.log(17 * .95))
    np.testing.assert_allclose(ga.compute_gtrs_pdm_hat(**probs), .95**5)
    assert np.isfinite(ga.compute_native_gtrs_score(0., *([0.] * 7)))
    tied = ga.deployable_gtrs_shortlist(scores, probs, poses)
    assert tied[0] == 5200 and len(set(tied)) == 15 and 7800 in tied
    probs["ddc"][8100] = 1.
    probs["nc"][6400] = .97
    probs["ep"][6100] = 1.
    probs["nc"][1], probs["dac"][1] = 1., .1
    probs["ep"][2], probs["nc"][2] = 1., .88
    ids = ga.deployable_gtrs_shortlist(scores, probs, poses)
    assert ids[:5].tolist() == [5200, 8100, 6400, 6100, 7800]
    assert ids.dtype == np.int64 and len(np.unique(ids)) == 15
    np.testing.assert_array_equal(ids, ga.deployable_gtrs_shortlist(scores, probs, np.repeat(poses, 5, axis=1)))
    poses[8100, -1, 0] = poses[5200, -1, 0] + .8
    assert 8100 not in ga.deployable_gtrs_shortlist(scores, probs, poses)
    poses.fill(0.)
    poses[8100, -1, 0] = .8
    relaxed = ga.deployable_gtrs_shortlist(scores, probs, poses)
    assert relaxed[:2].tolist() == [5200, 8100] and len(set(relaxed)) == 15
    with pytest.raises(ValueError):
        ga.deployable_gtrs_shortlist(scores[:-1], probs, poses)
    with pytest.raises(ValueError):
        ga.deployable_gtrs_shortlist(scores, probs, poses, 0)


def test_scene_prefix_all_anchors_and_observation():
    poses, probs = _vocab()
    status = np.array([0, 1, 0, 0, 3., 4., 2., -1.])
    poses[:, -1, 0] = 2.5
    poses[4096::2, -1, 0] = 1.
    probs["ttc"][4096::2] = .4
    scores = np.zeros(8192)
    scores[6000], scores[8001] = 18., 12.

    def run(frames, t):
        return ga.extract_gtrs_scene_features(scores, probs, frames[t]["status"], poses)

    frame = dict(status=status, speed=5.)
    assert export_cli.PrefixInvarianceVerifier.verify(
        run, [dict(frame, terminal=True), dict(speed=2.)], [dict(frame, terminal=False), dict(speed=20.)], 0)
    scene = run([frame], 0)
    assert tuple(scene) == ga.GTRS_SCENE_KEYS
    assert scene["safe_frac_even"] == .5 and scene["safe_frac_odd"] == 1.
    assert scene["safe_fraction"] == .75 and scene["top_ttc"] == .4 and scene["score_gap"] == 1.
    assert scene["speed"] == 5. and scene["yaw_rate"] == -.44 and scene["accel"] == 2.
    assert scene["yaw"] == pytest.approx(np.arctan2(4., 3.))
    assert scene["brake_spread"] == pytest.approx(-.55)
    chart = ga._chart_gtrs(scene)
    assert chart.merge_lateral == pytest.approx(49.45) and chart.merge_speed == pytest.approx(49.56)
    row = SimpleNamespace(token="t", bank=SimpleNamespace(**scene))
    verifier = ga.DrivingBridgeVerifier(tolerance=.15)
    assert not ga._observation_gtrs(verifier, row).passed
    row.bank.safe_frac_odd = .6
    assert ga._observation_gtrs(verifier, row).passed
    status[4:6] = 0.
    assert run([frame], 0)["yaw_rate"] == run([frame], 0)["brake_spread"] == 0.


def _slate(signal=True):
    scene = dict.fromkeys(ga.GTRS_SCENE_KEYS, 0.)
    scene.update(speed=10., command_0=1., safe_fraction=.8, safe_frac_even=.79, safe_frac_odd=.81,
                 top_nc=.97, top_dac=.97, top_ttc=.97, top_ep=.25 if signal else .3)
    poses = np.zeros((15, 8, 3))
    poses[:, :, 0] = np.arange(1, 9)*5.
    poses[1, -1, 0] += 1.
    poses[2, 3:, 0] = np.arange(16, 21)
    heads = np.full((15, 10), .97)
    heads[:, 0], heads[:, 1], heads[:, 5] = -60., -10., .1
    heads[:3, 0], heads[:3, 5] = [12., 11.25, 6.], [scene["top_ep"], .6, .9]
    heads[:, -1] = ga.compute_gtrs_pdm_hat(*heads[:, 2:9].T)
    scene.update(top_pdm=heads[0, -1], score_gap=.125)
    return poses, scene, heads, np.arange(5000, 5015)


def test_bank_scale_and_shield():
    poses, scene, heads, ids = _slate()
    bank = ga.build_gtrs_bank(poses, scene, heads, ids)
    heads[:, 0] += 300.
    shifted = ga.build_gtrs_bank(poses, scene, heads, ids)
    assert bank.poses_8.dtype == np.float64 and bank.base == 0 and bank.incumbent == "SharedShield"
    np.testing.assert_array_equal(bank.shortlist, np.arange(15))
    assert bank.candidate["final_reward"][:3].tolist() == [0., -.125, -1.]
    np.testing.assert_array_equal(shifted.candidate["final_reward"], bank.candidate["final_reward"])
    picks = ga.gtrs_choices(bank)
    assert picks == ga.gtrs_choices(shifted) and tuple(picks) == ga.GTRS_POLICY_EXPERTS
    assert picks["A"] == picks["SharedShield"] == 0 and picks["EP_boost"] == 1 and picks["PureSim"] == 2
    c = bank.candidate
    for key, gap in (("nc", .01), ("dac", .01), ("ttc", .05)):
        c[key][1] = c[key][0] - gap
        assert ga.admissible_gtrs(bank, 1)
        c[key][1] -= .00001
        assert not ga.admissible_gtrs(bank, 1)
        c[key][1] = .97
    c["dac"][0], c["ttc"][0], c["nc"][0] = 0., 0., .5
    assert ga.admissible_gtrs(bank, 0)
    c["nc"][0] = .499
    assert not ga.admissible_gtrs(bank, 0) and ga.gtrs_choices(bank)["SharedShield"] == 1
    c["nc"][0] = .5
    poses[0, 0, 0] = 26.
    assert not ga.admissible_gtrs(bank, 0)
    for key, low in (("nc", .899), ("dac", .499), ("ttc", .499)):
        c[key][1] = low
        assert not ga.admissible_gtrs(bank, 1)
        c[key][1] = .97
    for axis, value in ((0, 6.), (0, 2.9), (2, .2)):
        original = poses[1, 0, axis]
        poses[1, 0, axis] = value
        assert not ga.admissible_gtrs(bank, 1)
        poses[1, 0, axis] = original
    poses[1, 3, 0] = 1000.
    assert ga.admissible_gtrs(bank, 1)
    assert ga._design_gtrs(bank, False).shape == (15, 18)
    assert ga._design_gtrs(bank, True).shape == (15, 36)


def _fixture():
    # Two conflicting winners. The global candidate fails the bridge. Only
    # the low-EP cell passes, the other incurs a new B1 collision.
    roots, slates, outcomes = [], [], []
    for split, trips, per_trip in (("train_discovery", 10, 8), ("train_bridge", 5, 8), ("train_lockbox", 10, 9)):
        for t in range(trips):
            for j in range(per_trip):
                signal = j % (3 if split == "train_lockbox" else 2) == 0
                roots.append(dict(token=f"t{len(roots)}", parent_trip=f"{split}/{t}", split=split,
                                  weight=1. + t % 2, log_name=f"log{len(roots)}", stratum="stratum"))
                slates.append(_slate(signal))
                outcomes.append([.5, .9, .3] if signal else [.5, .3 if split == "train_discovery" else .01, .9])
    n = len(roots)
    poses, scenes, heads, ids = zip(*slates)
    shared = dict(tokens=np.asarray(shards._tokens(roots)), shortlists=np.asarray(ids))
    export = dict(**shared, scene_keys=np.asarray(ga.GTRS_SCENE_KEYS), poses_8=np.asarray(poses, np.float32),
                  cand_heads=np.asarray(heads, np.float32), ego_status=np.zeros((n, 8), np.float32),
                  scene_values=np.asarray([list(s.values()) for s in scenes], np.float32))
    metrics = np.ones((n, 15, 6), np.float32)
    metrics[:, :, 0] = .2
    metrics[:, :3, 0] = outcomes
    scores = dict(**shared, metrics_r=metrics, metrics_i=metrics.copy(), idm_valid=np.ones(n, bool))
    for name in ("b0", "b1"):
        scores[name + "_collision"] = np.zeros((n, 15), np.int8)
        scores[name + "_q"] = np.ones((n, 15), np.float32)
    scores["b1_collision"][81, 2] = 1
    scores["metrics_i"][-1] = np.nan
    scores["idm_valid"][-1] = False
    return roots, export, scores


def test_dev_fit_and_equal_edit_freeze(tmp_path):
    roots, export, scores = _fixture()
    evidence = dict(adapter_frozen_pre_bridge=True, export_parity_ok=len(roots), score_parity_ok=True,
                    max_replay_parity_diff=1e-6)
    summary, policy, rows = ga.fit_and_qualify_gtrs_dev(roots, export, scores, provenance=evidence)
    assert summary["audit"]["D"]["discovery_n"] == 80 and summary["audit"]["D"]["prefix_checks"] == 16
    assert summary["audit"]["D"]["released_children"] == 1
    assert summary["audit"]["D"]["submitted_children"] == 2
    assert summary["informative_rejected_children"] == 1
    assert summary["verdict"] == "PASS_QUALIFICATION"
    assert summary["M10_edit_ratio"] == summary["G_edit_ratio"] == 3.
    assert summary["lockbox_invalid_idm_count"] == 1 and summary["invalid_idm_tokens"] == ["t209"]
    assert rows[-1]["D_minus_G_R"] is not None and rows[-1]["D_minus_G_Bal"] is rows[-1]["D_minus_G_I"] is None
    assert summary["edits"]["random"] == pytest.approx(30, abs=1e-7)
    assert summary["edits"]["D"] == summary["edits"]["head_nat"] == summary["edits"]["head_pdm"] == 30
    assert all(c == dict(k_s=3, E_s=9) for c in summary["per_trip"].values())
    assert summary["D_minus_head_nat_Bal_ht"] == 0.
    assert summary["D_minus_random_Bal_ht"] > 0 and summary["D_minus_head_pdm_Bal_ht"] > 0
    path = tmp_path / "gtrs_frozen_policy_v1.json"
    shards._write(path, policy)
    frozen = ga.load_gtrs_frozen_policy(path)
    for i, row in enumerate(rows, 120):
        bank = ga.build_gtrs_bank(export["poses_8"][i], dict(zip(ga.GTRS_SCENE_KEYS, export["scene_values"][i])),
                                  export["cand_heads"][i], export["shortlists"][i])
        picks, state, key = frozen.decide(bank)
        assert all(row[arm] == slot for arm, slot in picks.items())
        assert state == row["guard"] == "ACTIVE" and key == row["active_rejection"]
        if picks["D"] != picks["P"]:
            assert picks["G"] == picks["D"] == 1
        else:
            assert key and picks["G"] == picks["M_10"] == 2
    for speed, expected in ((13.2, "GRAY"), (15., "OUT")):
        bank.scene["speed"] = speed
        picks, state, key = frozen.decide(bank)
        assert state == expected and key is None and picks["G"] == picks["SharedShield"] == picks["P"]
    policy["ShortlistFixed"] = "A"
    with pytest.raises(ValueError, match="checksum"):
        ga.load_gtrs_frozen_policy(policy)


@pytest.mark.parametrize("split", ["navtest", "navhard", "train_calibration", "other"])
def test_dev_firewall_before_io(tmp_path, split):
    roots, _, _ = _fixture()
    roots[-1]["split"] = split
    with pytest.raises(ValueError, match="DEV only"):
        ga.fit_and_qualify_gtrs_dev(roots, {}, {})
    path = tmp_path / "roots.json"
    path.write_text(json.dumps(roots))
    with pytest.raises(ValueError, match="split|DEV"):
        export_cli.main(["--roots-json", str(path), "--out-dir", str(tmp_path),
                         "--num-shards", "2", "--shard-idx", "0"])


def test_split_and_pair_alignment():
    roots, export, labels = _fixture()
    roots[80]["parent_trip"] = roots[0]["parent_trip"]
    with pytest.raises(ValueError, match="Overlapping parent"):
        ga.fit_and_qualify_gtrs_dev(roots, export, labels)
    roots[80]["parent_trip"] = "new-trip"
    with pytest.raises(ValueError, match="token order"):
        ga.fit_and_qualify_gtrs_dev(roots, export, dict(labels, tokens=labels["tokens"][::-1]))
    with pytest.raises(ValueError, match="shortlists"):
        ga.fit_and_qualify_gtrs_dev(roots, export, dict(labels, shortlists=labels["shortlists"][:, ::-1]))
    labels["idm_valid"][-1] = True
    with pytest.raises(ValueError, match="IDM"):
        ga.fit_and_qualify_gtrs_dev(roots, export, labels)


@pytest.mark.parametrize("override,criterion", [
    ({"score_parity_ok": False}, "native_parity_100pct"),
    ({"max_replay_parity_diff": 1.01e-6}, "native_parity_100pct"),
    ({"export_parity_ok": 8999}, "native_parity_100pct"),
    ({"adapter_frozen_pre_bridge": False}, "adapter_frozen_pre_bridge"),
    ({"audit": {"D": {"released_children": 0}}}, "released_children_ge_1"),
    ({"n_lockbox_edits_D_vs_M01": 24}, "lockbox_child_edits_and_trips"),
    ({"n_lockbox_edit_trips_D_vs_M01": 7}, "lockbox_child_edits_and_trips"),
    ({"n_lockbox_edits_M10_vs_M01": 74}, "uncertified_edit_ratio_ge_3x"),
    ({"informative_rejected_children": 0}, "informative_rejected_children_ge_1"),
    ({"D_minus_random_Bal_ht": 0.}, "positive_dev_vs_equal_edit"),
    ({"D_minus_head_pdm_Bal_ht": -.1}, "positive_dev_vs_equal_edit"),
])
def test_binding_gate(override, criterion):
    base = dict(total_roots=9000, export_parity_ok=9000, score_parity_ok=True, max_replay_parity_diff=1e-6,
                adapter_frozen_pre_bridge=True, audit={"D": {"released_children": 1}},
                n_lockbox_edits_D_vs_M01=25, n_lockbox_edit_trips_D_vs_M01=8,
                n_lockbox_edits_M10_vs_M01=75, n_lockbox_edits_G_vs_M01=29,
                informative_rejected_children=1, D_minus_random_Bal_ht=.1, D_minus_head_pdm_Bal_ht=.01,
                D_minus_head_nat_Bal_ht=-.1)
    assert ga.evaluate_qualification_gate(base)["verdict"] == "PASS_QUALIFICATION"
    result = ga.evaluate_qualification_gate(dict(base, **override))
    assert result["verdict"] == "STOP_QUALIFICATION"
    assert len(result["criteria"]) == 7 and not result["criteria"][criterion]


def test_trip_ties_and_random_event_expectation():
    roots = [dict(token=k, parent_trip="trip", weight=w) for k, w in zip("zyx", (1., 1., 4.))]
    banks = [ga.build_gtrs_bank(*_slate()) for _ in roots]
    decisions = [(dict(P=0, G=1, D=int(i == 0), M_10=1), "ACTIVE", None) for i in range(3)]
    picks, random, design = ga._matched_controls(roots, banks, decisions)
    expected = min(range(3), key=lambda i: ga.sha256(roots[i]["token"].encode()).digest())
    assert np.flatnonzero(picks["head_nat"]).tolist() == np.flatnonzero(picks["head_pdm"]).tolist() == [expected]
    assert design["edits"]["random"] == 1.
    metrics = np.ones((3, 15, 6))
    metrics[:, 1, 0:2] = 0.
    collision = np.zeros((3, 15))
    collision[:, 1] = 1
    labels = dict(metrics_r=metrics, metrics_i=metrics, idm_valid=np.ones(3, bool),
                  b0_collision=collision, b1_collision=collision)
    paired, _ = ga._paired_audit(roots, labels, picks, random)
    contrasts = paired["random"]["Bal"]
    assert contrasts["delta"]["ht"] == pytest.approx(1/6)
    assert contrasts["delta"]["raw"] == pytest.approx(0.)
    assert contrasts["new_1_to_0"]["count"] == pytest.approx(2/3)
    assert contrasts["rescues_0_to_1"]["count"] == pytest.approx(2/3)
    assert paired["random"]["continuation"]["b0_severe_harms"]["count"] == pytest.approx(2/3)


def test_no_child_without_prebridge_support_and_frozen_lockbox():
    roots, export, labels = _fixture()
    # All high-EP bridge roots are OUT for that child. M_10 may still edit,
    # G cannot restore an expert which was never submitted for certification.
    export["scene_values"][81:120:2, ga.GTRS_SCENE_KEYS.index("speed")] = 22.
    result, frozen, rows = ga.fit_and_qualify_gtrs_dev(roots, export, labels)
    assert result["informative_rejected_children"] == 0
    assert all(row["D"] == row["G"] for row in rows)
    assert any(row["G"] != row["M_10"] for row in rows)
    assert result["verdict"] == "STOP_QUALIFICATION"
    for key in ("metrics_r", "metrics_i"):
        labels[key][120:-1, :, 0] = 1. - labels[key][120:-1, :, 0]
    altered, again, after = ga.fit_and_qualify_gtrs_dev(roots, export, labels)
    assert frozen == again and result["audit"] == altered["audit"]
    assert [[r[k] for k in ("D", "G", "head_nat", "head_pdm", "random_prob_G")] for r in rows] == [
        [r[k] for k in ("D", "G", "head_nat", "head_pdm", "random_prob_G")] for r in after]


def test_qualification_cli_reports_and_optional_gt(tmp_path, monkeypatch):
    roots, export, labels = _fixture()
    path = tmp_path / "roots.json"
    path.write_text(json.dumps(roots))
    argv = ["--roots-json", str(path), "--out-dir", str(tmp_path), "--export-dir", str(tmp_path),
            "--score-dir", str(tmp_path), "--num-export-shards", "1", "--num-score-shards", "1"]
    with pytest.raises(ValueError, match="9,000"):
        qual_cli.main(argv)
    monkeypatch.setattr(qual_cli, "_COHORT", (210, 90, 10))
    ga.save_gtrs_shard(tmp_path, "export", 0, 1, roots,
                       dict(export, parity_ok=len(roots), prefix_checks_ok=16, mean_infer_ms=1.), {})
    _, binding = ga.load_gtrs_exports(tmp_path, roots)
    binding.update(maps_root="maps", metric_cache_dir="cache")
    parity = dict(score_parity_ok=True, parity_n=5, max_replay_parity_diff=0., parity_source="repeat_single")
    with pytest.raises(ValueError, match="canary"):
        ga.save_gtrs_shard(tmp_path, "score", 0, 1, roots, labels, binding,
                           **dict(parity, max_replay_parity_diff=.001))
    ga.save_gtrs_shard(tmp_path, "score", 0, 1, roots, labels, binding, **parity)
    keys = (*v1._CHANNELS["GT"], "speed")
    gt = np.ones((len(roots), len(keys)))
    gt[:, 0] = export["scene_values"][:, ga.GTRS_SCENE_KEYS.index("top_ep")]
    np.savez(tmp_path / "gt.npz", tokens=export["tokens"], gt=gt, gt_keys=keys)
    summary = qual_cli.main(argv + ["--gt-features-npz", str(tmp_path / "gt.npz")])
    assert summary["verdict"] == "PASS_QUALIFICATION"
    assert summary["eta_transfer"]["Bal"]["ht"] == pytest.approx(1.)
    receipt = json.loads((tmp_path / "gtrs_dev_qualification_receipt.json").read_text())
    assert receipt["policy_sha256"] == shards._file_digest(tmp_path / "gtrs_frozen_policy_v1.json")
    report = (tmp_path / "gtrs_dev_qualification_report.md").read_text()
    assert "PASS_QUALIFICATION" in report and "t209" in report and "head_pdm" in report
    with (tmp_path / "gtrs_lockbox_equal_edit_audit.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 90 and rows[-1]["D_minus_A_I"] == "" and rows[-1]["D_minus_A_R"]
    # Any new export, even one with the same IDs, invalidates the old label binding.
    ga.save_gtrs_shard(tmp_path, "export", 0, 1, roots,
                       dict(export, parity_ok=len(roots), prefix_checks_ok=16, mean_infer_ms=2.), {})
    with pytest.raises(ValueError, match="receipt"):
        qual_cli.main(argv)


def test_unpaired_discovery_and_bridge_keep_replay_floors():
    roots, export, labels = _fixture()
    for i in (0, 80):
        roots[i]["weight"] = 1000.
        labels["metrics_i"][i] = np.nan
        labels["idm_valid"][i] = False
        labels["metrics_r"][i, 1, 0] = 0.
    # A single invalid-IDM discovery trip carries enough weight to disallow EP
    # on replay, despite a positive paired gain. It must remain in the denominator.
    result, _, _ = ga.fit_and_qualify_gtrs_dev(roots, export, labels)
    assert result["invalid_idm_tokens"] == ["t0", "t80", "t209"]
    assert result["audit"]["D"]["discovery_n"] == 80
    assert result["audit"]["D"]["released_children"] == 0
    # Restore only discovery. Now EP is proposed, and the unpaired bridge
    # replay alone prevents release. Paired I and Bal still look favorable.
    roots[0]["weight"] = 1.
    labels["idm_valid"][0] = True
    labels["metrics_r"][0, 1, 0] = .9
    labels["metrics_i"][0] = labels["metrics_r"][0]
    result, _, _ = ga.fit_and_qualify_gtrs_dev(roots, export, labels)
    diag = result["audit"]["D"]["rule_diagnostics"]
    ep = next(d for k, d in diag.items() if k != "root@1" and d["expert"] == "EP_boost")
    assert ep["invalid_idm_count"] == 1 and ep["mean_R"] < 0. < ep["mean_I"]
    assert ep["mean_bal"] > 0 and not ep["passed"]


def test_certified_parent_and_no_valid_lockbox_idm():
    roots, export, labels = _fixture()
    labels["idm_valid"][120:] = False
    labels["metrics_i"][120:] = np.nan
    for mode in ("metrics_r", "metrics_i"):
        labels[mode][81:120:2, 1, 0] = .4
    summary, policy, rows = ga.fit_and_qualify_gtrs_dev(roots, export, labels)
    assert policy["parent_cell"]["key"] == "root@1" and policy["parent_expert"] == "EP_boost"
    assert summary["lockbox_invalid_idm_count"] == 90
    assert summary["D_minus_random_Bal_ht"] is None and summary["verdict"] == "STOP_QUALIFICATION"
    assert all(r["P"] == r["D"] == 1 and r["D_minus_A_R"] is not None for r in rows)
    assert all(r["G"] == r["M_10"] == 2 for r in rows if r["active_rejection"])
    frozen = ga.load_gtrs_frozen_policy(policy)
    bank = ga.build_gtrs_bank(*_slate(False))
    bank.scene["safe_fraction"] = .6
    picks, state, key = frozen.decide(bank)
    assert state == "GRAY" and key is None and picks["G"] == picks["SharedShield"] == 0
