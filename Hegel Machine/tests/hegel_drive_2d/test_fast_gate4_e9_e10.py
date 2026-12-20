"""Synthetic-only Fast Gate 4 contracts. No NAVSIM installation or release data required."""
from __future__ import annotations

import ast
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from hegel_drive_2d.layer15 import bridge_e8, features, shards
from hegel_drive_2d.layer2 import (
    NAVSIM_COMMIT, WOTE_COMMIT, clopper_pearson_upper, file_sha256, json_bytes, pins,
)
from hegel_drive_2d.layer2 import e9_policy_runner as e9, e10_halos_eval as halos
from hegel_drive_2d.layer2 import navhard_two_stage_agg as agg
from run_fast_gate4_e9_navsim import main as navsim
from run_fast_gate4_e10_halos import main as vector


def _record(token, score, start=0., end=0., comfort=1.):
    return dict(token=token, valid=True, endpoint_x=end, endpoint_y=0., start_point_x=start,
                start_point_y=0., start_time=.5 if token.endswith("n") else 0.,
                multiplicative_metrics_prod=score, weighted_metrics=[1., 1., 1., 1., 0.],
                weighted_metrics_array=[5., 5., 2., 2., 2.], two_frame_extended_comfort=comfort,
                no_at_fault_collisions=1., drivable_area_compliance=1., history_comfort=1.,
                time_to_collision_within_bound=1., ego_progress=score, driving_direction_compliance=1.,
                traffic_light_compliance=1., lane_keeping=1., log_name="log")


MAPPING = {("n", "p"): [("1n", "1p"), ("2n", "2p")]}


def test_concentrated_distinct_weights_exact_products_and_sign_flip():
    # The reference's previous frame points at branch two. Candidate reverses both.
    distance = np.sqrt(.2*np.log(99.))
    base = [_record(t, 1. if i < 2 else .4, start=distance if i >= 4 else 0.,
                    end=distance if i == 1 else 0.) for i, t in enumerate(("n", "p", "1n", "1p", "2n", "2p"))]
    pi = [dict(r, multiplicative_metrics_prod=s) for r, s in zip(base, (1., .6, .1, .8, .9, .2))]
    pi[0]["endpoint_x"], pi[1]["endpoint_x"] = distance, 0.
    # Different comfort from A and different now/prev scores. Freezing must only move weights.
    for r in pi[:2]:
        r["two_frame_extended_comfort"] = 0.
    result = agg.aggregate_two_stage(MAPPING, pi[::-1], base)
    group = result["groups"][0]
    assert group["weights_now"] == pytest.approx([.01, .99])
    assert group["weights_prev"] == pytest.approx([.99, .01])
    assert group["weights_prev_reference"] == pytest.approx([.01, .99])
    s2, prev = .01*.1+.99*.9, .99*.8+.01*.2
    fixed = (.99*.1+.01*.9 + .6*(.01*.8+.99*.2)) * .5 * 14/16
    official = (s2+.6*prev) * .5 * 14/16
    assert result["J_official"] == pytest.approx(official)
    assert result["J_fixed"] == pytest.approx(fixed)
    assert result["Delta_weight"] == pytest.approx(official-fixed)
    assert result["J_stage1"] == pytest.approx(.8 * 14/16)
    assert result["J_stage2"] == pytest.approx(.5*(s2+prev))
    assert result["J_reference"] == pytest.approx(.4)
    assert result["sign_disagreement_count"] == 1
    assert result["uniform_fallback_rate"] == 0.
    assert set(result["N_eff_branch"]) == {"mean", "median", "min"}
    assert list(result["N_eff_branch"].values()) == pytest.approx([1/(.99**2+.01**2)]*3)
    assert pi[2]["weighted_metrics"][-1] == 0.
    assert agg.aggregate_two_stage(MAPPING, pi, pi)["sign_disagreement_count"] == 0


@pytest.mark.parametrize("distance", [1.e6, float("nan")])
def test_uniform_one_side_invalid_accounting_and_frozen_fallback(distance):
    rows = [_record(t, 1., start=2. if t.startswith("2") else 0.)
            for t in ("n", "p", "1n", "1p", "2n", "2p")]
    rows[0]["endpoint_x"] = distance
    report = agg.aggregate_two_stage({**MAPPING, ("missing", "m"): [("a", "b")]}, rows)
    assert report["uniform_fallback_count"] == 1 and report["uniform_fallback_rate"] == .5
    assert report["valid_mapping_count"] == report["invalid_mapping_count"] == 1
    assert report["groups"][0]["weights_now"] == [.5, .5]
    assert report["N_eff_branch"]["mean"] == pytest.approx(1.5)
    assert report["Delta_weight"] == 0.
    rows[1]["valid"] = False
    assert agg.aggregate_two_stage(MAPPING, rows)["J_official"] is None


def test_frame_alignment_and_one_stage_omits_first_comfort():
    rows = [_record(t, 1.) for t in ("n", "p", "1n", "1p", "2n", "2p")]
    for row in rows:
        del row["two_frame_extended_comfort"]
        row["ego_simulated_states"] = np.arange(41)[:, None]
    calls = []

    def comfort(current, previous, seconds):
        calls.append(1)
        np.testing.assert_array_equal(seconds, np.arange(36)*.1)
        assert current.shape == previous.shape == (1, 36, 1)
        np.testing.assert_array_equal(current+5, previous)
        return np.array([False])

    assert agg.aggregate_two_stage(MAPPING, rows, comfort_fn=comfort)["J_official"] == (14/16)**2
    assert len(calls) == 3
    pair = e9.one_stage(rows[:2], comfort_fn=comfort)
    assert pair["n"]["score"] == 14/16 and pair["p"]["score"] == 1.
    assert pair["p"]["two_frame_extended_comfort"] is None


def test_clopper_pearson_population_limit_and_fallback(monkeypatch):
    assert clopper_pearson_upper(0, 120) == pytest.approx(1.-.05**(1./120))
    assert clopper_pearson_upper(0, 120) == pytest.approx(.024655401055656334)
    assert clopper_pearson_upper(0, 0) is None
    assert clopper_pearson_upper(7, 7) == 1.
    with pytest.raises(ValueError):
        clopper_pearson_upper(5, 4)
    monkeypatch.setitem(sys.modules, "scipy.stats", None)
    assert clopper_pearson_upper(1, 10) == pytest.approx(.3941633024365047)
    assert clopper_pearson_upper(99, 100) == pytest.approx(.95**.01)


def test_paired_bootstrap_trip_sampling_and_incremental_gain():
    values = {a: np.array([.5, .5, .4]) for a in e9.ARMS}
    values.update(M_01=np.array([.6, .6, .5]), M_10=np.array([.6, .6, .5]),
                  D=np.array([.6, .6, 1.]), StrongFlat=np.array([.7, .7, .6]))
    result = e9.paired_inference(values, ["p", "p", "q"], 500)
    assert result["I_VH"] == pytest.approx((-.1-.1+.4)/3)
    assert result["strongest_comparator"] == "StrongFlat"
    assert result["incremental_gain"] == pytest.approx(.2/3)
    assert result["paired_vs_A"]["D"]["bootstrap_ci95"] == pytest.approx([.1, .6])
    assert result["bootstrap_ci95"]["incremental_gain"] == pytest.approx([-.1, .4])
    assert result == e9.paired_inference(values, ["p", "p", "q"], 500)


def _wote(unsafe=True):
    t = np.arange(1, 9)*.5
    poses = np.zeros((256, 8, 3), np.float32)
    poses[:, :, 0] = 10*t
    poses[1, :, 0] -= .5*t**2
    sim = np.full((256, 5), .95, np.float32)
    if unsafe:
        sim[0, 0] = .1
    return dict(all_trajectory=poses, final_rewards=np.linspace(1., 0., 256, dtype=np.float32),
                im_rewards=np.full(256, 1./256, np.float32), sim_rewards=sim,
                ego_status=np.array([1, 0, 0, 0, 10, 0, 0, 0], np.float32))


def _root(i, split, prefix="dev"):
    return dict(token=f"{prefix}{i}", split=split, stratum="nominal" if i % 2 else "hard",
                weight=1., log_name=f"{prefix}log{i}", parent_trip=f"{prefix}trip{i}")


def _dump(path, value):
    path.write_bytes(json_bytes(value))
    return path


def _tensors(raw, n):
    return {k: np.stack([v]*n) for k, v in raw.items()}


@pytest.fixture
def e8_archive(tmp_path):
    """Actually run the E8 archive writer. Preserve its exact receipts and selected rows."""
    d = tmp_path / "e8"
    d.mkdir()
    roles = ["train_discovery"]*6 + ["train_bridge"]*4 + ["train_lockbox"]*2
    roots = [_root(i, role) for i, role in enumerate(roles)]
    dev = roots[:-2]
    root_path = _dump(d / "roots.json", {"dataset": "navtrain", "roots": roots})
    data = _tensors(_wote(), len(roots))
    gt = features.extract_gt_predecision_features(dict(ego_state=dict(velocity=[10., 0.])))
    path = d / shards.FEATURES
    np.savez(path, tokens=shards._tokens(roots), gt_keys=list(gt),
             gt=np.tile(list(gt.values()), (len(roots), 1)), **data)
    receipt = _dump(path.with_suffix(".json"), dict(shards._metadata(roots, roots),
                    regime="A1", features_sha256=file_sha256(path)))
    labels = d / shards.SHORTLIST_LABELS
    ids = bridge_e8._bank(_wote(), "A1", 15).shortlist
    scores = np.tile(np.where(ids == 1, .90, .30), (len(dev), 1))
    zeros = np.zeros_like(scores)
    np.savez(labels, tokens=shards._tokens(dev), counts=[15]*len(dev), poses_sha256=[""]*len(dev),
             shortlist_indices=np.tile(ids, (len(dev), 1)), replay_scores=scores, idm_scores=scores,
             b0_collision=zeros, b1_collision=zeros, b0_q=zeros, b1_q=zeros)
    _dump(labels.with_suffix(".json"), dict(shards._metadata(roots, dev), shortlist_k=15,
          dev_only=True, features_json_sha256=file_sha256(receipt), sha256=file_sha256(labels),
          parity_ok=True, parity_n=5, max_parity_diff=0., parity_source="repeat_single"))
    shards.fit_and_eval_replay(SimpleNamespace(roots_json=root_path, features_dir=d, out_dir=d,
                               replay_npz=None, shortlist_labels_npz=labels, action_regime="A1",
                               seed=12, shortlist_k=15))
    return d / shards.REPLAY, root_path


def test_e8_pin_exact_archive_reproduction_no_memory_writeback(e8_archive):
    path, roots = e8_archive
    digest = sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="SHA-256"):
        e9.load_frozen_policy(path, roots, expected_sha256="0"*64)
    policy = e9.load_frozen_policy(path, roots, expected_sha256=digest)
    assert policy.policy_sha256 == digest and policy.shortlist_k == 15
    assert set(policy.coefficients) == {"StrongFlat", "CalibratedReward"}
    assert len(policy.memory.actions) == 10 and not policy.memory.vectors.flags.writeable
    snapshot = policy.memory.vectors.tobytes()
    out = e9.infer_root(_wote(), policy)
    assert set(out) == set(e9.ARMS)
    assert out["M_00"]["index"] == 1 and out["A"]["index"] == 0
    assert out["EvoAD_Frozen_Matched"]["route"]["neighbors"] == 5
    assert out["EvoAD_Frozen_Matched"]["index"] == 1
    with np.load(path.parent / shards.SELECTED) as data:
        for arm in e9.ARMS[:-1]:
            j = data["arms"].tolist().index(arm)
            assert out[arm]["index"] == data["indices"][0, 0, j]
            np.testing.assert_array_equal(out[arm]["trajectory"], data["trajectories"][0, 0, j])
            assert out[arm]["deterministic"] and out[arm]["latency_ms"] > 0.
    assert policy.memory.vectors.tobytes() == snapshot
    altered = json.loads(path.read_bytes())
    altered["regimes"]["A1"]["audit"]["ShortlistFixed"]["expert"] = "invalid"
    _dump(path, altered)
    with pytest.raises(ValueError, match="drift"):
        e9.load_frozen_policy(path, roots)


def test_archive_byte_tamper_rejected(e8_archive):
    path, roots = e8_archive
    label_path = path.parent / shards.SHORTLIST_LABELS
    label_path.write_bytes(label_path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="label SHA"):
        e9.load_frozen_policy(path, roots)


@pytest.mark.parametrize("split", ["navtest", "navhard", "navhard_two_stage", "train_lockbox", "unknown"])
def test_track_b_and_dev_memory_leakage_rejected_before_reads(split, tmp_path):
    row = _root(0, split)
    with pytest.raises(ValueError, match="navtrain"):
        e9.build_failure_memory([row], [], {})
    policy = SimpleNamespace(training_roots=())
    for bad in (row, dict(row, split="train_stream", dataset=split),
                dict(row, split="train_stream", source_split=split)):
        with pytest.raises(ValueError, match="navtrain"):
            e9.run_track_b([bad], policy, None, None)
    with pytest.raises(ValueError, match="navtrain"):
        e9.build_failure_memory([_root(0, "train_discovery", "navtest")], [], {})
    manifest = _dump(tmp_path/"bad.json", dict(dataset_split="navhard", roots=[_root(0, "train_stream")]))
    with pytest.raises(ValueError):
        e9.read_roots(manifest)


def test_upstream_pins_checked(monkeypatch):
    assert NAVSIM_COMMIT == "0a380a9063d7162ec93d0f51e9990ebac585f720"
    assert WOTE_COMMIT == "298957c128a91d41a1c6075bd0bb6e7e845e093f"
    monkeypatch.setattr("subprocess.check_output", lambda *a, **k: NAVSIM_COMMIT+"\n")
    assert pins("checkout")["navsim_checkout"]["head"] == NAVSIM_COMMIT
    with pytest.raises(ValueError, match="checkout mismatch"):
        pins(wote_checkout="checkout")


def _job(tmp_path, split, e8_archive, n=6):
    path, development = e8_archive
    rows = [_root(i, split, "synthetic") for i in range(n)]
    batch = tmp_path / "cache" / "shard_0000"
    batch.mkdir(parents=True)
    np.savez(batch / "batch_0000.npz", tokens=shards._tokens(rows), top1_index=np.zeros(n, np.int64),
             **_tensors(_wote(split != "train_stream"), n))
    dataset = "navtrain" if split == "train_stream" else split
    roots = _dump(tmp_path/"roots.json", dict(dataset=dataset, roots=rows))
    out = tmp_path / "out"
    base = ["--roots-json", str(roots), "--out-dir", str(out)]
    inputs = ["--cache-dir", str(batch.parent), "--policy-json", str(path),
              "--navtrain-roots-json", str(development), "--policy-sha256", file_sha256(path)]
    return base, inputs, out


@pytest.fixture
def synthetic_score(monkeypatch):
    calls = []

    def score(cache, poses, frame, maps, traffic_mode=None):
        calls.append((cache.token, frame, traffic_mode, poses.tobytes()))
        value = .9 if poses[-1, 0] < 39. else .3
        return dict(_record(cache.token, value), log_name=cache.log_name, frame_type=frame,
                    start_time=.5 if int(cache.token[-1]) % 2 == 0 else 0.)

    monkeypatch.setattr(e9, "_metric_cache", lambda directory, root: SimpleNamespace(**root))
    monkeypatch.setattr(e9, "official_score", score)
    return calls


@pytest.mark.parametrize("two", [False, True])
def test_terminal_cli_strided_round_trip(tmp_path, e8_archive, synthetic_score, two):
    base, inputs, out = _job(tmp_path, "navhard_two_stage" if two else "navtest", e8_archive)
    kind = "two-stage" if two else "one-stage"
    base.extend(["--num-shards", "2"])
    mapping = [["synthetic0", "synthetic1", [["synthetic2", "synthetic3"], ["synthetic4", "synthetic5"]]]]
    extra = ["--mappings-json", str(_dump(tmp_path/"pairs.json", dict(reactive_all_mapping=mapping)))] if two else []
    for i in (1, 0):
        shard = [*base, "--shard-idx", str(i)]
        navsim(["infer-policy-shard", *shard, *inputs, "--workers", "2"])
        navsim(["score-"+kind+"-shard", *shard, "--metric-cache-dir", str(tmp_path/"metrics"), *extra])
    merge = ["merge-"+kind, *base, *extra, "--bootstrap-repetitions", "100", "--workers", "2"]
    navsim(merge)
    assert len(synthetic_score) == len(set(synthetic_score)) == 12
    for token, frame, mode, _ in synthetic_score:
        assert frame == ("SYNTHETIC" if two and int(token[-1]) >= 2 else "ORIGINAL")
        assert mode == ("reactive" if two else "non_reactive")
    prefix = "fast_gate4_e9_" + kind.replace("-", "_")
    summary_path = out / (prefix+"_summary.json")
    summary = json.loads(summary_path.read_bytes())
    receipt = json.loads((out / (prefix+"_receipt.json")).read_bytes())
    assert receipt["summary_sha256"] == file_sha256(summary_path)
    assert receipt["navsim_commit"] == NAVSIM_COMMIT and receipt["wote_commit"] == WOTE_COMMIT
    assert summary["policy_sha256"] == file_sha256(e8_archive[0])
    assert summary["J"]["A"] == pytest.approx(.09 if two else .3)
    assert summary["J"]["M_00"] == pytest.approx(.81 if two else .9)
    assert set(summary["metrics"]["D"]) == set(e9.METRICS)
    assert set(summary["latency_ms"]) == set(e9.ARMS)
    assert set(summary["latency_ms"]["A"]) == {"P50", "P95", "P99", "Max", "fraction_over_5ms"}
    assert summary["retention"]["L3"]["passed"] and summary["retention"]["L5"]["passed"]
    if two:
        assert summary["two_stage"]["D"]["N_eff_branch"]["min"] == 2.
        assert summary["two_stage"]["D"]["J_fixed"] == pytest.approx(.81)
        assert summary["retention"]["L2"]["population_ucb95"] is None
    else:
        l2 = summary["retention"]["L2"]
        assert l2["n"] == 3 and l2["deterministic_zero_harm"] and l2["population_ucb95"] > 0
    part = next(out.glob("e9_infer_*.json.gz"))
    part.write_bytes(part.read_bytes()+b"stale")
    with pytest.raises(ValueError, match="SHA-256"):
        navsim(merge)


def test_track_b_multiround_equal_feedback_disjoint_and_native_par(tmp_path, e8_archive, synthetic_score):
    base, inputs, out = _job(tmp_path, "train_stream", e8_archive)
    args = ["run-track-b-dev-stream", *base, *inputs, "--metric-cache-dir", str(tmp_path/"metrics"),
            "--capacity", "1"]
    navsim(args)
    report = json.loads((out/"fast_gate4_e9_track_b_summary.json").read_bytes())
    assert not report["ranked_with_track_a"] and report["reflection_rounds"] == 3
    assert set(report["arms"]) == set(e9.TRACK_B)
    for arm in report["arms"].values():
        assert arm["feedback_calls"] == 16*6
        assert [row["n"] for row in arm["rounds"]] == [2, 2, 2]
        assert [row["memory_before"] for row in arm["rounds"]] == [0, 1, 1]
    par = report["arms"][e9.TRACK_B[-1]]
    assert par["authority"] == "A2_PAR_NATIVE" and par["rounds"][1]["routes"] == {"PAR": 2}
    assert report["arms"][e9.TRACK_B[0]]["rounds"][1]["routes"] == {"cell": 2}
    assert report["arms"][e9.TRACK_B[1]]["rounds"][1]["routes"] == {"retrieved": 2}
    assert any(38. == np.frombuffer(pose, float).reshape(-1, 3)[-1, 0] for _, _, _, pose in synthetic_score)
    path = Path(base[1])
    manifest = json.loads(path.read_bytes())
    manifest["roots"][2]["parent_trip"] = "devtrip0"
    _dump(path, manifest)
    with pytest.raises(ValueError, match="overlapping"):
        navsim(args)


def _license(root, value=True):
    return _dump(root/"EVAL_ONLY_LICENSE_GUARD.json", dict(eval_only_no_training=value))


@pytest.mark.parametrize("guard", [None, False, 1, "malformed"])
def test_halos_permission_precedes_scene_or_manifest_reads(tmp_path, guard):
    if guard is not None:
        path = _license(tmp_path, guard)
        if guard == "malformed":
            path.write_text("bad")
    with pytest.raises(PermissionError):
        halos.load_scene(tmp_path, "missing")
    with pytest.raises(PermissionError):
        vector(["eval-halos-shard", "--halos-dir", str(tmp_path),
                "--out-dir", str(tmp_path.parent/"output"), "--policy-json", "no-file"])


def _scene(root, name, lead=23., n=61):
    d = root/"releases"/"26.12"/"scenes"/name
    d.mkdir(parents=True)
    t = np.arange(n)*.1
    us = (1670000000000000 + np.arange(n)*100000).tolist()
    matrices = np.tile(np.eye(4), (n, 1, 1))
    # Face world +y, so a global y displacement must become ego-frame x.
    matrices[:, :2, :2] = [[0., -1.], [1., 0.]]
    matrices[:, 1, 3] = 5*t
    rig = dict(rig_bbox=dict(centroid=[0, 0, 0], dim=[4, 2, 1.5]), T_rig_worlds=matrices.tolist(),
               T_rig_world_timestamps_us=us)
    _dump(d/"rig_trajectories.json", {"rig_trajectories": [rig]})
    poses = [[0., lead, 0., 0., 0., np.sqrt(.5), np.sqrt(.5)] for _ in t]
    tracks = dict(tracks_id=["car"]*n, tracks_poses=poses, tracks_timestamps_us=us,
                  tracks_flags=[0]*n, tracks_label_class=["vehicle"]*n)
    chunk = dict(tracks_data=tracks, cuboidtracks_data={"cuboids_dims": [[4., 2., 1.5]]*n})
    return _dump(d/"sequence_tracks.json", {"dummy_chunk_id": chunk})


def test_halos_bitwise_prefix_invariance_hazard_and_kinematic_bank(tmp_path):
    _license(tmp_path)
    tracks = _scene(tmp_path, "case")
    policy = {"predicates": [dict(feature="front_min_ttc", op="<", threshold=3., action=0)]}
    scene = halos.load_scene(tmp_path, "case")
    before = halos.decide(scene, policy)
    assert before["t0"] == 1.
    assert before["features"]["front_min_gap"] == pytest.approx(14.)
    assert before["features"]["front_min_ttc"] == pytest.approx(2.8)
    assert before["features"]["closing_speed"] == pytest.approx(5.)
    assert before["predicate_bits"] == (True,) and not before["abstained"]
    paths = halos.candidate_bank(before["features"])
    assert paths.shape == (15, 8, 3)
    delta = np.diff(paths, axis=1, prepend=0.)
    speed = np.linalg.norm(delta[:, :, :2], axis=2)/.5
    accel = np.diff(speed, axis=1, prepend=5.)/.5
    assert accel.min() >= -8. and accel.max() <= 3.
    assert np.max(np.abs(delta[:, :, 2])*speed/.5) <= 3.
    assert set(paths[7:, -1, 1].tolist()) == {-1.2, -.6, .6, 1.2}
    payload = json.loads(tracks.read_bytes())
    rows = payload["dummy_chunk_id"]["tracks_data"]["tracks_poses"]
    for j in range(11, len(rows)):
        rows[j] = [500.+j, -j, 2., 0., 0., 0., 1.]
    _dump(tracks, payload)
    changed = halos.load_scene(tmp_path, "case")
    after = halos.decide(changed, policy)
    assert json_bytes(before) == json_bytes(after)
    assert paths.tobytes() == halos.candidate_bank(after["features"]).tobytes()
    assert halos.evaluate_scene(scene, policy)["arms"]["LoggedEgo"]["collision"]
    assert not halos.evaluate_scene(changed, policy)["arms"]["LoggedEgo"]["collision"]


def test_halos_missing_wote_abstains_and_truncated_horizon(tmp_path):
    _license(tmp_path)
    _scene(tmp_path, "short", n=32)
    scene = halos.load_scene(tmp_path, "short")
    fields = ["S_NC", "S_DAC", "S_EP", "S_TTC", "final_rewards", "top_nc", "top_ttc", "headroom_ep"]
    selected = {k: "public.front_gap < 4" for k in fields}
    selected["speed"] = "public.speed < 10"
    policy = dict(regimes={"A1": dict(audit={"D": dict(selected=selected, decisions={})})})
    outcome = halos.evaluate_scene(scene, policy)
    assert outcome["horizon_s"] == pytest.approx(2.1)
    assert outcome["arms"]["LoggedEgo"]["progress_m"] == pytest.approx(10.5)
    assert all(outcome["predicate_status"][k] == "UNAVAILABLE_IN_VECTOR_MODE" for k in fields)
    assert outcome["predicate_status"]["speed"] == "EXECUTABLE" and outcome["abstained"]
    picks = outcome["selections"]
    assert picks["HegelDrive2D_Vector"] == picks["VectorSharedShield"]


def test_halos_read_only_sharded_merge_accounting_and_receipts(tmp_path):
    root, out = tmp_path/"release", tmp_path/"output"
    root.mkdir()
    _license(root)
    _scene(root, "valid", lead=90.)
    _scene(root, "brief", n=12)
    _scene(root, "malformed").write_text("{}")
    with (root/"manifest.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("artifact_uuid", "source_clip_id", "scenario_tags", "path", "bytes", "sha256"))
        for uuid in ("valid", "missing", "malformed", "brief"):
            writer.writerow((uuid, "clip"+uuid, '["road","crossing"]', uuid, 0, ""))
    before = {p: file_sha256(p) for p in root.rglob("*") if p.is_file()}
    policy = _dump(tmp_path/"policy.json", dict(predicates=["top_nc",
                    dict(feature="ego_speed", op=">", threshold=1., action=1)]))
    base = ["--halos-dir", str(root), "--policy-json", str(policy), "--num-shards", "2", "--workers", "2"]
    with pytest.raises(PermissionError):
        vector(["eval-halos-shard", *base, "--out-dir", str(root/"nested")])
    base.extend(["--out-dir", str(out)])
    for i in (0, 1):
        vector(["eval-halos-shard", *base, "--shard-idx", str(i)])
    vector(["merge-halos", *base])
    name = "fast_gate4_e10_halos"
    receipt = json.loads((out/(name+"_receipt.json")).read_bytes())
    report = (out/(name+"_report.md")).read_text()
    path = out/(name+"_summary.json")
    summary = json.loads(path.read_bytes())
    assert summary["n_total"] == 4 and summary["n_evaluated"] == 1 and summary["n_excluded"] == 3
    assert {r["artifact_uuid"] for r in summary["exclusions"]} == {"missing", "brief", "malformed"}
    assert receipt["summary_sha256"] == file_sha256(path) and receipt["policy_sha256"] == file_sha256(policy)
    assert set(summary["arms"]) == set(halos.ARMS)
    assert summary["predicate_coverage"] == .5 and summary["abstention_rate"] == 1.
    assert summary["by_scenario_tag"]["road"]["arms"]["LoggedEgo"]["collision_ucb95"] == pytest.approx(.95)
    assert summary["protocol_label"] == "vectorized_kinematic_replay_eval_non_visual"
    assert "18.4%" in report and "UNAVAILABLE_IN_VECTOR_MODE" in report
    assert all(key in report and key in summary for key in halos.PROTOCOL)
    shard = next(out.glob("*00000_of_00002.json"))
    assert json.loads(shard.read_bytes())["rows"][0]["t0"] == 1.5
    assert before == {p: file_sha256(p) for p in root.rglob("*") if p.is_file()}
    shard.write_bytes(shard.read_bytes() + b" ")
    with pytest.raises(ValueError, match="shard"):
        vector(["merge-halos", *base])


def test_fast_gate4_python39_syntax_and_runtime_checks():
    root = Path(__file__).resolve().parents[2]
    files = [*sorted((root/"src/hegel_drive_2d/layer2").glob("*.py")),
             *sorted((root/"scripts").glob("run_fast_gate4_*.py")), Path(__file__)]
    assert len(files) == 7
    for source in files:
        tree = ast.parse(source.read_text(), filename=str(source), feature_version=(3, 9))
        assert any(isinstance(node, ast.ImportFrom) and node.module == "__future__"
                   and any(a.name == "annotations" for a in node.names) for node in tree.body)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("isinstance", "issubclass"):
                assert not any(isinstance(child, ast.BitOr) for child in ast.walk(node.args[1]))


def test_halos_off_grid_contact_affects_only_replay(tmp_path):
    _license(tmp_path)
    _scene(tmp_path, "case", lead=200.)
    scene = halos.load_scene(tmp_path, "case")
    policy = {"predicates": []}
    obstacle = np.array([[1.55, 0., 7.75, np.pi/2, 4., 2.]])
    changed = halos.SceneData(scene.time, scene.pose, scene.centroid, scene.dims, (*scene.tracks, obstacle))
    assert halos.decide(changed, policy) == halos.decide(scene, policy)
    report = halos.evaluate_scene(changed, policy)
    assert all(row["collision"] for row in report["arms"].values())


def test_missing_cache_invalidates_whole_group(monkeypatch, tmp_path):
    def missing(directory, root):
        raise FileNotFoundError(root["token"])

    monkeypatch.setattr(e9, "_metric_cache", missing)
    row = e9.score_root((dict(token="n"), dict.fromkeys(e9.ARMS), "ORIGINAL", tmp_path, None))
    assert not row["records"][0]["valid"] and set(row["assignment"]) == set(e9.ARMS)
    records = [row["records"][0], *[_record(t, .3) for t in ("p", "1n", "1p", "2n", "2p")]]
    result = agg.aggregate_two_stage(MAPPING, records)
    assert result["invalid_mapping_count"] == 1 and result["J_official"] is None


def test_navsim_adapter_and_scene_aggregator_calls(monkeypatch):
    """Stub the external import boundary, leaving the E9 adapter and delegation intact."""
    import pandas as pd

    def module(name, **attrs):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))

    planner = "navsim.planning.simulation.planner.pdm_planner."
    calls = []

    def pdm(scene, traj, sampling, simulator, scorer, traffic):
        assert sampling.num_poses == 40 and sampling.interval_length == .1
        assert scorer.human_penalty_filter is True
        assert scene.observation is not cache.observation
        assert traj.poses.shape == (8, 3)
        calls.append(traffic)
        record = _record("n", .75)
        return pd.DataFrame([record]), np.zeros((41, 11))

    module("navsim.common.dataclasses", Trajectory=SimpleNamespace)
    module("navsim.evaluate.pdm_score", pdm_score=pdm)
    module(planner+"scoring.pdm_scorer", PDMScorerConfig=SimpleNamespace,
           PDMScorer=lambda sampling, config: config)
    module(planner+"simulation.pdm_simulator", PDMSimulator=lambda sampling: sampling)
    module("navsim.traffic_agents_policies.log_replay_traffic_agents", LogReplayTrafficAgents=lambda s: "replay")
    module("nuplan.common.actor_state.state_representation", StateSE2=lambda *args: args)
    module("nuplan.common.geometry.convert", relative_to_absolute_poses=lambda p, q: [
        SimpleNamespace(x=p.x+q[0][0], y=p.y+q[0][1])])
    module("nuplan.planning.simulation.trajectory.trajectory_sampling", TrajectorySampling=SimpleNamespace)
    monkeypatch.setattr(e9.rif_eval, "_idm_policy", lambda sampling, maps: "idm")
    cache = SimpleNamespace(log_name="log", timepoint=SimpleNamespace(time_s=12.), observation=SimpleNamespace(),
                            ego_state=SimpleNamespace(rear_axle=SimpleNamespace(x=8., y=2.)))
    for frame in ("ORIGINAL", "SYNTHETIC"):
        cache.scene_type = SimpleNamespace(name=frame)
        record = e9.official_score(cache, _wote()["all_trajectory"][0], frame)
        assert record["endpoint_x"] == 48. and record["endpoint_y"] == 2.
        assert record["start_point_x"] == 8. and record["start_time"] == 12.
    assert calls == ["replay", "idm"]

    class SceneAggregator:
        def __init__(self, now_frame, previous_frame, second_stage, score_df, proposal_sampling, sigma_squared):
            assert (now_frame, previous_frame) == ("n", "p")
            assert second_stage == MAPPING["n", "p"] and score_df.index.name == "token"
            assert score_df.loc["1n", "ego_simulated_states"].shape == (41, 11)
            assert proposal_sampling.interval_length == sigma_squared == .1
            self.tokens = score_df.index

        def aggregate_scores(self):
            calls.append("aggregate")
            return pd.DataFrame([dict(token=t, weight=.5, two_frame_extended_comfort=0.) for t in self.tokens])

    module(planner+"scoring.scene_aggregator", SceneAggregator=SceneAggregator)
    rows = [dict(record, token=t) for t in ("n", "p", "1n", "1p", "2n", "2p")]
    assert agg.aggregate_two_stage(MAPPING, rows)["J_official"] == pytest.approx((.75*14/16)**2)
    assert calls[-1] == "aggregate"


def test_failure_memory_thresholds_and_authority():
    raw = _wote(False)
    bank = bridge_e8._bank(raw, "A1", 15)
    roots = [_root(i, "train_bridge") for i in range(4)]
    labels = np.zeros((4, 15))
    labels[:, :2] = [[.80, .90], [.70, .749], [.70, .75], [.50, .99]]
    collision = np.zeros_like(labels)
    collision[3, 1] = 1.
    data = dict(tokens=np.asarray(shards._tokens(roots)), shortlist_indices=np.tile(bank.shortlist, (4, 1)),
                replay_scores=labels, idm_scores=labels, b0_collision=collision, b1_collision=collision)
    memory = e9.build_failure_memory(roots, [bank]*4, data)
    action, n = memory.retrieve(bank)
    assert len(memory.actions) == n == 1 and e9._repair(bank, action, {}) == 1
    # An episodic preference cannot force an unsafe anchor on a later input.
    raw["sim_rewards"][1, 0] = .1
    guarded = bridge_e8._bank(raw, "A1", 15)
    assert e9._repair(guarded, action, {}) in guarded.shortlist
    assert e9._repair(guarded, action, {}) != 1


def test_retention_observed_equality_and_vetoes():
    decisions = [{a: dict(deterministic=True, latency_ms=1.) for a in e9.ARMS} for _ in range(120)]
    decisions[0]["D"].update(deterministic=False, latency_ms=5.)
    rows = [dict(nominal=True) for _ in decisions]
    scores = dict(A=np.ones(120), D=np.ones(120))
    audit = e9._retention(rows, scores, decisions, e9._latencies(decisions), 1, False)
    assert audit["L2"]["exact_equal_count"] == 120 and audit["L2"]["passed"]
    assert audit["L2"]["population_ucb95"] == pytest.approx(.024655401055656334)
    assert all(not audit[k]["passed"] for k in ("L3", "L4", "L5"))
    scores["D"][0] = .5
    audit = e9._retention(rows, scores, decisions, e9._latencies(decisions), 0, False)
    assert audit["L2"]["k"] == 1 and not audit["L2"]["passed"]
    assert audit["L2"]["population_ucb95"] > 1./120

