"""Offline DEV-Criticality-v1 geometry, causal observations and sealed panel tests."""
import ast
from collections import Counter
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from hegel_contingency import dev_criticality_v1 as dev, dev_manifest_v2 as dev2
from hegel_contingency.contingency_arms import UnifiedPolicyWorkerServer
from hegel_contingency.ipc_protocol import encode_msg, make_packet_digest, make_step, validate_step

with patch.object(sys, "path", sys.path.copy()):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/hegel_contingency"))
    import build_dev_criticality_v1_manifest as builder
    import evaluate_dev_criticality_v1 as evaluator
    import run_carla_dev12_matrix as matrix


def xmls():
    return [StringIO("<routes>" + "".join(
        f'<route town="{dev.TOWNS[i % 4]}"><waypoint x="{i}" y="{-1000 - n}"/></route>'
        for i in range(n)) + "</routes>") for n in (220, 4)]


def corridor(road, y=None, town="Town12", n=38):
    return dict(town=town, route=[[5. * j, 50. * road if y is None else y, 0.] for j in range(n)],
                rotations=[[0., 0., 0.]] * n, lane_widths=[3.5] * n, sign=1,
                adjacent_m=3.5, emergence_m=3.5, road_ids=[road] * n)


@pytest.fixture(scope="module")
def excluded():
    return dev2.build_manifest_v2([corridor(i, n=36) for i in range(29)], official_xmls=xmls())


def candidates():
    return [corridor(i, town=t) for t in ("Town12", "Town13") for i in range(50, 72)]


@pytest.fixture(scope="module")
def small(excluded):
    return dev.build_manifest_criticality_v1(candidates(), excluded_manifest=excluded, official_xmls=xmls(),
                                             n_dev=3, n_replication=3)


def test_discovery_excludes_every_v2_family_and_transitive_spatial_bridge(excluded):
    assert {r["partition"] for r in excluded["corridors"]} == set(dev2.PARTITIONS)
    # Reuse every v2 road well outside its original spatial component.
    rows = [corridor(i, 5000. + 50. * i) for i in range(29)]
    rows.extend([corridor(80, 1420.), corridor(81, 1440.), corridor(82, 1465.),
                 corridor(83, -1004.), corridor(84, 7000.), corridor(85, 7010.)])

    def generate(road_map, points):
        assert points == 12
        return road_map

    eligible = dev.discover_corridors_criticality_v1(
        [("Town12", rows), ("Town13", [corridor(0)])], xmls(), candidate_fn=generate, excluded_manifest=excluded)
    assert {(r["town"], tuple(r["family_road_ids"])) for r in eligible} == {
        ("Town12", (82,)), ("Town12", (84, 85)), ("Town13", (0,))}
    assert all(len(group) == 1 for group in dev2._components(excluded["corridors"] + eligible))
    with pytest.raises(ValueError, match="insufficient disjoint"):
        dev.build_manifest_criticality_v1(eligible, excluded_manifest=excluded)


def test_prospective_crossing_balance_and_seals(tmp_path, excluded):
    data = dev.build_manifest_criticality_v1(candidates(), excluded_manifest=excluded, official_xmls=xmls())
    assert data == dev.build_manifest_criticality_v1(reversed(candidates()), excluded_manifest=excluded,
                                                    official_xmls=xmls())
    assert data["schema"] == "dev-criticality/1"
    assert data["excluded_manifest_sha256"] == excluded["sha256"]
    assert data["excluded_family_uids"] == sorted(c["family_uid"] for c in excluded["corridors"])
    assert data["strata_spec"] == dev.STRATA
    assert len(data["corridors"]) == 36 and len(data["scenarios"]) == 144
    assert len({s["variant_uid"] for s in data["scenarios"]}) == 144
    assert len({s["twin_uid"] for s in data["scenarios"]}) == 144
    for p, n in zip(dev.PARTITIONS, (24, 12)):
        rows = [r for r in data["corridors"] if r["partition"] == p]
        assert len(rows) == n
        for s in dev.STRATA:
            assert Counter(r["town"] for r in rows if r["criticality_stratum"] == s) == {
                "Town12": n // 6, "Town13": n // 6}
        for row in rows:
            scenarios = [s for s in data["scenarios"] if s["family_uid"] == row["family_uid"]]
            assert tuple(s["mechanism"] for s in scenarios) == dev.MECHANISMS
            for s in scenarios:
                assert s["criticality_profile"] == dev.STRATA[row["criticality_stratum"]]
                assert (s["prehistory_s"], s["geometry_prehistory_s"]) == (3.5, 4.5)
                assert 5. * len(row["upstream_extension"]["route"]) - s["criticality_profile"]["ego_speed_mps"] * 3.5 >= 4.
    path = tmp_path / "criticality.json"
    dev.save_manifest_criticality_v1(path, data)
    dev.save_manifest_criticality_v1(path, data)
    assert dev.load_manifest_criticality_v1(path, official_xmls=xmls()) == data
    with pytest.raises(ValueError, match="FIREWALL_VIOLATION"):
        dev.load_manifest_criticality_v1(tmp_path / "halos-366.json")
    with pytest.raises(ValueError, match="frozen"):
        dev.save_manifest_criticality_v1(path, dev.build_manifest_criticality_v1(
            data["corridors"], excluded_manifest=excluded, n_dev=3, n_replication=0))


@pytest.mark.parametrize("mutate", [
    lambda d: d["scenarios"][0]["criticality_profile"].update(obs_delay_s=.05),
    lambda d: d["corridors"][0].update(criticality_stratum="S2"),
    lambda d: d["excluded_family_uids"].pop(),
    lambda d: d.update(excluded_manifest_sha256="a" * 64),
    lambda d: d.update(corridor_sha256="f" * 64),
    lambda d: d.update(scenario_sha256="f" * 64),
])
def test_replay_rejects_tampering_even_with_recomputed_outer_seal(tmp_path, small, mutate):
    path = tmp_path / "criticality.json"
    altered = deepcopy(small)
    mutate(altered)
    del altered["sha256"]
    altered["sha256"] = make_packet_digest(altered)
    path.write_text(encode_msg(altered))
    with pytest.raises(ValueError, match="seal"):
        dev.load_manifest_criticality_v1(path)


def test_geometry_counts_and_profile_validation(small, excluded):
    with pytest.raises(ValueError, match="upstream"):
        dev.build_manifest_criticality_v1([corridor(50, n=37)], excluded_manifest=excluded, official_xmls=xmls())
    row = deepcopy(next(r for r in small["corridors"] if r["criticality_stratum"] == "S2"))
    row["upstream_extension"]["route"].pop()
    with pytest.raises(ValueError, match="upstream"):
        dev.build_crossed_scenarios_criticality_v1([row])
    for counts in ((1, 3), (3, 2), (0, 0), (3, -3)):
        with pytest.raises(ValueError, match="multiples"):
            dev.build_manifest_criticality_v1(small["corridors"], excluded_manifest=excluded,
                                               n_dev=counts[0], n_replication=counts[1])
    with pytest.raises(ValueError, match="profile"):
        matrix._root_physics(dict(criticality_profile=dev.STRATA["S1"], criticality_stratum="S2"))
    with pytest.raises(ValueError, match="profile"):
        matrix._root_physics(dict(criticality_profile=dict(dev.STRATA["S0"], obs_delay_s=False),
                                  criticality_stratum="S0"))


def test_cpu_builder_cli(tmp_path, excluded, monkeypatch, capsys):
    for module in (dev, matrix, builder):
        ast.parse(Path(module.__file__).read_text(), feature_version=(3, 8))
    old, new = tmp_path / "v2.json", tmp_path / "new.json"
    dev2.save_manifest_v2(old, excluded)
    paths = [tmp_path / "one.xml", tmp_path / "two.xml"]
    for path, stream in zip(paths, xmls()):
        path.write_text(stream.read())
    monkeypatch.setattr(matrix, "_xodr_map", lambda directory, town: town)
    monkeypatch.setattr(matrix, "_v2_candidates", lambda town, n: [r for r in candidates() if r["town"] == town])
    assert builder.main(["--xodr-root", str(tmp_path), "--official-xmls", *map(str, paths),
                         "--exclude-manifest-v2", str(old), "--out-manifest", str(new)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["sha256"] == dev.load_manifest_criticality_v1(new)["sha256"]
    assert summary["total_corridors"] == 36
    assert summary["partitions"]["dev_criticality"]["strata"]["S2"] == {"Town12": 4, "Town13": 4}


def test_partition_guards_precede_io_and_default_excludes_tail(monkeypatch):
    critical = ["--manifest-criticality-v1", "missing"]
    with pytest.raises(ValueError, match="allow-sealed-replication"):
        matrix.main([*critical, "--partition", "replication_sealed"])
    with pytest.raises(ValueError, match="allow-sealed-replication"):
        evaluator.main([*critical, "--partition", "replication_sealed", "--b0-shards", "b",
                        "--b0-emg-shards", "e"])
    dev.assert_partition_allowed("replication_sealed", allow_sealed_replication=True)
    for extras in (["--partition", "discover"], ["--partition", "dev_criticality", "--manifest-v2", "old"],
                   ["--partition", "dev_criticality", "--roots-cache", "old"],
                   ["--partition", "dev_criticality", "--regimes", "E,T"]):
        with pytest.raises(SystemExit):
            matrix.main(critical + extras)
    with pytest.raises(SystemExit):
        matrix.main(["--manifest-v2", "old", "--partition", "dev_criticality"])
    run = Mock()
    monkeypatch.setattr(matrix, "_run_matrix", run)
    assert matrix.main([*critical, "--partition", "dev_criticality", "--out-jsonl", "fake"]) == 0
    assert run.call_args.args[0].regimes == "E,N,R,E_R"


def test_legacy_defaults_episode_isolation_and_launch(small):
    assert matrix._root_physics({}) == dict(ego_speed_mps=13., rear_speed_mps=14., obs_delay_s=0.,
                                            ped_speed_mps=2.4, cross_speed_mps=6., lead_speed_mps=13.,
                                            is_criticality=False)
    roots = matrix._partition_roots(small, "dev_criticality")
    s2 = next(r for r in roots if r["criticality_stratum"] == "S2")
    legacy = {k: v for k, v in s2.items() if not k.startswith("criticality_")}
    api = SimpleNamespace(Location=SimpleNamespace, Rotation=SimpleNamespace, Transform=Mock())
    world = Mock()
    world.get_settings.side_effect = lambda: SimpleNamespace(synchronous_mode=False)
    world.get_actors.return_value = []
    args = SimpleNamespace(tm_port=8000, worker_python="python3.11")
    with patch.object(matrix.fixtures, "verify_corridor_transparent_triggers", return_value=[]), \
            patch.object(matrix.fixtures, "detect_largemap_ray_origin_at_point", return_value=(0., 0.)), \
            patch.object(matrix._Episode, "spawn"), patch.object(matrix._Episode, "close"):
        for root, speed in ((s2, 16.), (legacy, 13.), (roots[4], 15.)):
            run = dict(name="probe", seed=42, prehistory_s=3.5)
            with matrix._episode(api, Mock(), world, args, root, run) as episode:
                assert episode.min_speed_limit_mps == episode.base_speed_limit_mps == speed
                assert run["start_m"] == 60. - speed * 3.5
                assert matrix._Episode.base_speed_limit_mps == 13.
                if root is legacy:
                    assert not any(k.startswith("criticality_") for k in run)
                else:
                    assert run["criticality_profile"] == root["criticality_profile"]
                    assert run["criticality_profile"] is not root["criticality_profile"]
                episode.observe = lambda: (observation(0, 25.), set())
                step, _ = matrix._corridor_observation(episode)
                validate_step(step)
                assert step["ego"]["speed_limit_mps"] == speed
    assert matrix._GapFollower(1.3, 17.).step(16., 18.) == 17.


@pytest.mark.parametrize("stratum,ego,rear,ped,cross", [
    ("S0", 13., 14., 2.4, 6.), ("S1", 15., 16., 2.8, 7.), ("S2", 16., 17., 3.2, 8.)])
def test_launch_clearance_and_hazard_targets(stratum, ego, rear, ped, cross):
    root = dict(mechanism="lead_hard_brake", adjacent_m=3.5, criticality_stratum=stratum,
                criticality_profile=dev.STRATA[stratum])
    start = 60. - ego * 3.5
    own, lead, follower = Mock(), Mock(), Mock()
    own.get_speed_limit.return_value = 54.
    own.bounding_box.extent.x = 2.3
    lead.get_transform.return_value.rotation.yaw = 0.
    lane = SimpleNamespace(transform=SimpleNamespace(rotation=SimpleNamespace(yaw=0.),
                                                    get_right_vector=lambda: 1.))
    e = SimpleNamespace(run=dict(prehistory_s=3.5, reference_m=60., start_m=start, config={}),
                        ego=own, api=Mock(), client=Mock(), path=[lane] * 38, sign=1, scripted=[],
                        base_speed_limit_mps=ego, gap=lambda a: 21.5, position=lambda a: (20., 1.),
                        spawn=Mock(side_effect=[Mock(), lead, follower]), settle=Mock(), tick=Mock(), policy=Mock())
    e.client.apply_batch_sync.return_value = [SimpleNamespace(error=False)]
    with patch.object(matrix.fixtures, "speed", side_effect=lambda a: rear if a is follower else ego):
        matrix._setup(e, root, True)
    assert e.tick.call_args.args[1] == [(own, ego), (lead, ego), (follower, rear)]
    rear_x = e.spawn.call_args.args[2]
    assert rear_x == pytest.approx(start - 21.5 - matrix.fixtures.SPINUP_TICKS * .05 - 4.6)
    assert rear_x >= -45. and e.run["controller_speed_limit_mps"] == ego
    phys = matrix._root_physics(root)
    assert matrix._hazard(e, "lead_hard_brake", lead, None, phys) == [(lead, ego)]
    assert matrix._hazard(e, "adj_cut_in", lead, 10., phys) == [(lead, ego)]
    assert matrix._hazard(e, "occ_cross_emerg", lead, 1., phys) == [(lead, cross)]
    matrix._hazard(e, "occ_ped_dart", lead, 1., phys)
    assert e.api.WalkerControl.call_args.kwargs["speed"] == ped


def observation(i, speed, deficit=0.):
    ego = dict(speed_mps=speed - deficit, speed_limit_mps=speed, lateral_offset_m=0., accel_mps2=0.,
               yaw_rad=0., curvature_inv_m=0., red_light_stop_dist_m=None)
    return make_step(i * 50_000_000, ego, [], [], [], [[10., 0.]], [])


@pytest.mark.parametrize("stratum,delay", [(None, 0), ("S0", 0), ("S1", 3), ("S2", 6)])
def test_causal_fifo_observations_and_symmetric_coupling(stratum, delay):
    root = dict(mechanism="occ_ped_dart", prehistory_s=3.5)
    if stratum:
        root.update(criticality_stratum=stratum, criticality_profile=dev.STRATA[stratum])
    speed = matrix._root_physics(root)["ego_speed_mps"]
    van, actor = SimpleNamespace(id=1), SimpleNamespace(id=2)

    def simulate(arm):
        run = dict(origin_m=0., rays=[dict(frame=0, actor_id=2, hits=[dict(van_hit=True)])])
        e = SimpleNamespace(frame=0, ego=object(), path=[], run=run, sign=1, base_speed_limit_mps=speed,
                            position=lambda a: (e.frame * .05 * speed, 0.))
        raw, delivered = [], []

        def observe():
            i = e.frame
            candidate = (1, "front", dict(kind="occluder", gap_m=20. - i * .05, lateral_m=3., speed_mps=0.))
            step = matrix.fixtures.observable_step(i * 50_000_000, observation(i, speed)["ego"], [[10., 0.]],
                                                   [candidate], lambda a: True)
            raw.append(deepcopy(step))
            return step, {1, 2} if i >= 81 else {1}

        def drive(step, target_velocities):
            delivered.append(step)
            e.frame += 1
            return dict(u_applied=dict(brake=0.))

        e.observe, e.drive = observe, drive
        with patch.object(matrix, "_setup", return_value=(van, actor)), \
                patch.object(matrix, "_hazard", return_value=[]), \
                patch.object(matrix, "_lane_footprint", return_value=(0., True)):
            matrix._rollout(e, root, "E", "native")
        timeline = run["timeline"]
        assert timeline["launch_frame"] == 93
        assert timeline["first_los_frame"] == 81
        if delay:
            assert timeline["obs_delay_ticks"] == delay
            assert timeline["obs_delay_s"] == pytest.approx(delay * .05)
            assert timeline["first_delivered_los_frame"] == 81 + delay
        else:
            assert not {"obs_delay_ticks", "obs_delay_s", "first_delivered_los_frame"}.intersection(timeline)
            assert raw == delivered
        for i, step in enumerate(delivered):
            validate_step(step)
            old = raw[max(0, i - delay)]
            assert step["visible_front_tracks"] == old["visible_front_tracks"]
            assert step["front_cues"] == old["front_cues"]
            for packet, before in zip(step["packets"], raw[i]["packets"]):
                assert packet["capture_ns"] == packet["arrival_ns"] == step["decision_ns"]
                if packet["sensor"] == "front":
                    assert packet["digest"] == make_packet_digest(dict(tracks=old["visible_front_tracks"],
                                                                     cues=old["front_cues"]))
                else:
                    assert packet == before
        _, decisions = worker_trace(arm, delivered[:12], pulse=0.)
        return dict(trace=matrix._trace(decisions, arm), safe=True, contacts=set())

    assert matrix._couple(simulate("B0"), simulate("B0_emg")).coupled_through_divergence


def worker_trace(arm, observations, pulse, start_frame=0):
    config = dict(matrix.fixtures.F08_CONFIG, arm=arm, follower_tail=True, library_version="v2")
    worker = UnifiedPolicyWorkerServer()
    ack = worker.handle(dict(cmd="reset", config=config, mode="contingency", episode_id="test"))
    decisions = []
    for i, step in enumerate(observations):
        offer = worker.handle(step)
        applied = dict(throttle=0., steer=0., brake=pulse if not i else 0., gear=1, hand_brake=False,
                       reverse=False, manual_gear_shift=False)
        receipt = worker.handle(dict(cmd="feedback", applied=applied))
        decision = dict(observation=step, receipt=receipt, offered_trace=offer["trace_digest"])
        if start_frame is not None:
            decision.update(frame=start_frame + i, applied_frame=start_frame + i + 1)
        decisions.append(decision)
    return dict(ack, config=config), decisions


def synthetic_rows(manifest, arm):
    """Twelve scenarios, 157 real worker receipts per run, scripted impacts."""
    cache = {}
    pulse = {"B0": 0., "B0_emg": .01, "B5": .2, "G6": .1}[arm]
    for root in matrix._partition_roots(manifest, "dev_criticality"):
        profile, stratum = root["criticality_profile"], root["criticality_stratum"]
        rid, speed = root["root_id"], profile["ego_speed_mps"]
        if stratum not in cache:
            steps = [observation(i, speed, .5 if i and arm == "G6" else 0.) for i in range(157)]
            # Geometry-free replay diagnostics have no simulated CARLA frame origin.
            diagnostic = "scenario_sha256" not in manifest and "route" not in root and "variant_uid" not in root
            reset, decisions = worker_trace(arm, steps, pulse, start_frame=None if diagnostic else 10)
            seal = matrix.policy_seal(arm, reset["config"])
            cache[stratum] = (reset, decisions, seal)
        reset, decisions, seal = cache[stratum]
        for regime in evaluator.REGIMES:
            timeline = dict(observation_start_frame=10, first_los_frame=91,
                            rear_response_delay_s=matrix.REAR_DELAYS.get(regime), rear_speed_error_mps=0.,
                            rear_prebrake_error_mps=0., ego_brake_frame=None, rear_brake_frame=None)
            if profile["obs_delay_s"]:
                ticks = round(profile["obs_delay_s"] / .05)
                timeline.update(obs_delay_ticks=ticks, obs_delay_s=profile["obs_delay_s"],
                                first_delivered_los_frame=91 + ticks)
            collisions = []
            if regime in ("E", "E_R") and ((arm == "B0" and stratum != "S0")
                                            or (arm == "B0_emg" and stratum == "S2")):
                collisions.append(dict(frame=120, other_actor_id=2))
            if arm == "B5" and rid == 0 and regime == "N":
                collisions.append(dict(frame=120, other_actor_id=2))
            if arm == "B5" and rid == 8 and regime == "E_R":
                collisions.extend([dict(frame=120, other_actor_id=2), dict(frame=160, other_actor_id=3)])
            run = dict(reset, decisions=decisions, source_manifest_digest=manifest["sha256"],
                       seed=matrix.fixtures.SEED + rid, actors=dict(ego=1, hazard=2, rear=3),
                       versions=dict(client="0.9.15", server="0.9.15"), follower_cohort="irreversible_legacy",
                       prehistory_s=3.5, criticality_profile=profile, criticality_stratum=stratum,
                       controller_speed_limit_mps=speed, timeline=timeline, collisions=collisions)
            metrics = dict(script_executed=True, completed=True, legal=True, follower_tracking_ok=True,
                           timeout=False, ticks=len(decisions), horizon_seconds=.05 * len(decisions))
            yield dict(root_id=rid, mechanism=root["mechanism"], root=root, regime=regime, run=run,
                       timing="exogenous", seal=seal, arm=arm, safe=not collisions, status="PASS", metrics=metrics)


def test_read_only_paired_evaluation_cli_and_frontier(tmp_path, small):
    manifest, both, emergency, candidate, report, md = [
        tmp_path / name for name in ("data.json", "base.jsonl", "ref.jsonl", "g6.jsonl", "report.json", "report.md")]
    dev.save_manifest_criticality_v1(manifest, small)
    for path, arms in ((both, ("B0", "B5")), (emergency, ("B0_emg",)), (candidate, ("G6",))):
        with path.open("w") as stream:
            for arm in arms:
                for row in synthetic_rows(small, arm):
                    stream.write(encode_msg(row))
    argv = ["--manifest-criticality-v1", str(manifest), "--b0-b5-shards", str(both),
            "--b0-emg-shards", str(emergency), "--arm", "G6_v4_matched=" + str(candidate)]
    with pytest.raises(SystemExit):
        evaluator.main(argv + ["--out-json", str(both)])
    assert evaluator.main(argv + ["--out-json", str(report), "--out-md", str(md)]) == 0
    data = json.loads(report.read_text())
    assert data["manifest_sha256"] == small["sha256"] and data["post_emergency_physx_drift_count"] == 0
    assert "G6_v4_matched" in md.read_text() and "C_completion" in md.read_text()
    all_rows = data["overall"]
    assert all_rows["families"] == 3 and all_rows["scenarios"] == 12
    for r in ("E", "E_R"):
        assert all_rows["headroom"][r]["scenarios"] == {"R0": 4, "R1": 4, "R2": 4}
        assert all_rows["headroom"][r]["families"] == {"R0": 1, "R1": 1, "R2": 1}
    assert all_rows["arms"]["B0"]["safety"]["E"]["safe"] == 4
    assert all_rows["arms"]["B0_emg"]["safety"]["E_R"]["safe"] == 8
    assert all_rows["arms"]["B5"]["safety"]["N"]["safe"] == 11
    for vs in ("vs_b0", "vs_b0_emg"):
        change = all_rows["arms"]["B5"][vs]
        assert (change["H_full"], change["primary_harms"], change["secondary_harms"]) == (2, 1, 1)
        assert change["losses"] == 1
        rescued = all_rows["arms"]["G6_v4_matched"][vs]
        assert (rescued["r2_rescues"], rescued["r2_families"]) == (8, 1)
        assert rescued["wins"] == (16 if vs == "vs_b0" else 8)
        assert rescued["H_full"] == 0
        rows = all_rows["frontier"][vs]
        assert [p["eps_n"] for p in rows] == [.01, .025, .05, .075, .10]
        assert [p["winner"] for p in rows] == ["B0_emg"] * 2 + ["G6_v4_matched"] * 3
        assert not any(p["arms"]["B5"]["admissible"] for p in rows)
    assert all_rows["frontier"]["vs_b0"][0]["arms"]["B0"]["admissible"]
    assert not all_rows["frontier"]["vs_b0_emg"][0]["arms"]["B0"]["admissible"]
    for i, speed in enumerate((13., 15., 16.)):
        group = data["strata"][f"S{i}"]
        assert group["headroom"]["E"]["scenarios"][f"R{i}"] == 4
        assert group["los_delay"]["mean_ticks"] == i * 3
        assert group["los_delay"]["mean_seconds"] == pytest.approx(i * .15)
        trial = group["arms"]["G6_v4_matched"]
        assert trial["c_n"] == trial["c_r"] == pytest.approx((156 * .5 / speed + .1) / 157)
        for regime in ("N", "R"):
            vector = trial["full_horizon_burden"][regime]
            assert vector["C_progress"] == pytest.approx(156 * .5 / (157 * speed))
            assert vector["C_brake"] == pytest.approx(.1 / 157)
            assert vector["full_horizon_scalar"] == pytest.approx(trial["c_n"])
            assert vector["C_completion"] == vector["C_jerk"] == vector["C_steer"] == vector["C_lateral"] == 0.


def test_missing_rows_mixed_sources_wrong_root_and_delay_fail_closed(tmp_path, small, monkeypatch):
    path = tmp_path / "criticality.json"
    dev.save_manifest_criticality_v1(path, small)
    first, second = list(synthetic_rows(small, "B0"))[:2]

    def reject(rows, message):
        monkeypatch.setattr(matrix, "iter_jsonl", lambda p: iter(rows))
        with pytest.raises(ValueError, match=message):
            evaluator.evaluate(path, b0_shards=["b0"], b5_shards=["b5"], b0_emg_shards=["emg"])

    reject([first], "incomplete")
    reject([first, first], "duplicate")
    reject([first, dict(second, seal=dict(second["seal"], sources={"changed": "f" * 64}))], "inconsistent sources")
    reject([dict(first, root=dict(first["root"], criticality_stratum="S1"))], "unexpected")
    reject([dict(first, run=dict(first["run"], criticality_profile=dev.STRATA["S1"]))], "disagrees with root")
    reject([dict(first, regime="T")], "unexpected")
    wrong_clock = deepcopy(first)
    step = wrong_clock["run"]["decisions"][1]["observation"]
    next(p for p in step["packets"] if p["sensor"] == "front")["capture_ns"] -= 1
    reject([wrong_clock], "front packet clock")
    timeline = first["run"]["timeline"]
    timeline["first_delivered_los_frame"] = timeline["first_los_frame"] + 1
    reject([first], "delivered LOS")


def test_los_bootstrap_and_end_censoring():
    timeline = dict(observation_start_frame=40, first_los_frame=40, first_delivered_los_frame=40,
                    obs_delay_s=.30, obs_delay_ticks=6)
    run = dict(timeline=timeline, decisions=[None] * 10)
    assert evaluator._los_delay(run, dev.STRATA["S2"]) == dict(bootstrap=True, ticks=0, censored=False)
    timeline.update(first_los_frame=48, first_delivered_los_frame=None)
    assert evaluator._los_delay(run, dev.STRATA["S2"]) == dict(bootstrap=False, ticks=None, censored=True)


def test_b0_coupling_is_strict_and_f10_only_reconciles_late_emergency_drift():
    from hegel_contingency.contracts import Command, Observation, Packet
    from hegel_contingency.receipts import CommandReceipt, TickReceipt

    def trial(brake, drift=None):
        trace = []
        for i in range(5):
            command = Command(0., 0., float(brake and i >= 2))
            reason = "visible_emergency" if brake and i >= 2 else "base"
            receipt = CommandReceipt.create(command, command, command, command, reason, "ACTIVE")
            packet = Packet("speed", i, i, ("b" if i == drift else "a") * 64)
            trace.append(TickReceipt(Observation(i, (packet,)), receipt, "f" * 64))
        return dict(trace=trace, safe=True, contacts=set(),
                    decision_rel_frames=tuple(range(5)), applied_rel_frames=tuple(range(1, 6)))

    def check(regime, drift, **options):
        return evaluator._couple_panel({("0", regime, "exogenous"): {
            "B0": trial(False), "B0_emg": trial(True), "T3": trial(True, drift)}}, **options)

    with pytest.raises(ValueError, match="uncoupled B0 vs"):
        check("E_R", 2)
    with pytest.raises(ValueError, match="uncoupled B0_emg vs"):
        check("E", 4)
    with pytest.raises(ValueError, match="POST_EMERGENCY_OUTCOME_EQUIVALENT"):
        check("E_R", 4)
    audit, = check("E_R", 4, allow_diagnostic_f10=True)
    assert audit["grants_admission_or_certification_authority"] is False
    assert audit["raw_failure_tick"] == 4 and audit["b0_divergence_tick"] == 2
