"""Offline CARLA scheduling, depth evidence, IPC reset and shard equivalence tests."""
from contextlib import nullcontext
from copy import deepcopy
import gzip
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest

from hegel_contingency.ipc_protocol import encode_msg, make_packet_digest
from hegel_contingency.tree_schema import EMPTY_TREE
from test_dev_criticality_v1 import (corridor, dev, evaluator, excluded, matrix, observation,
                                     small, synthetic_rows)


PROOF = [dict(point=[1., 2., 3.], camera_dist_m=4., rendered_depth_m=10.)]
VERSIONS = dict(server="0.9.15", client="0.9.15")
API = NS(Location=NS, Rotation=NS, Transform=lambda location, rotation=None: NS(location=location, rotation=rotation))


def world(town, no_rendering=False):
    w = Mock()
    w.get_map.return_value.name = "/Maps/" + town
    w.get_actors.return_value = []
    w.settings = NS(synchronous_mode=False, no_rendering_mode=no_rendering)
    w.get_settings.side_effect = lambda: deepcopy(w.settings)
    w.apply_settings.side_effect = lambda st: setattr(w, "settings", st)
    return w


@pytest.mark.parametrize("reload,legacy", [(True, False), (False, False), (False, True)])
def test_no_rendering_load_preserves_async_and_reapplies_after_reset(reload, legacy):
    before, after = world("Town12" if reload else "Town01"), world("Town12")
    client = Mock()
    client.get_world.return_value = before
    client.load_world.return_value = client.reload_world.return_value = after
    if legacy:
        client.load_world.side_effect = lambda town: after
    assert matrix._load_town(client, "Town12", fresh=True, no_rendering=True) is after
    for w in (before, after):
        assert w.settings.no_rendering_mode and not w.settings.synchronous_mode
    if reload:
        client.reload_world.assert_called_once_with(False)
    elif legacy:
        assert client.load_world.call_args.args == ("Town12",)
    else:
        client.load_world.assert_called_once_with("Town12", reset_settings=False)
    before.settings.synchronous_mode = True
    with pytest.raises(AssertionError, match="idle"):
        matrix._load_town(client, "Town12", no_rendering=True)


def test_depth_camera_rendering_is_temporary(monkeypatch):
    w = world("Town12", True)
    point = NS(x=5., y=0., z=1.)
    w.cast_ray.return_value = [NS(label="NONE", location=point)]
    origin = NS(x=0., y=0., z=1., distance=lambda loc: 5.)
    monkeypatch.setattr(matrix.fixtures, "transformed", lambda *_: origin)
    camera = w.spawn_actor.return_value
    camera.listen.side_effect = lambda put: put(NS(raw_data=b"\xff" * (64 * 64 * 4)))
    proof = matrix.fixtures.verify_corridor_transparent_triggers(API, w, [Mock()] * 23, 1)
    assert proof[0]["rendered_depth_m"] == 1000.
    assert [(s.args[0].synchronous_mode, s.args[0].no_rendering_mode)
            for s in w.apply_settings.call_args_list] == [(True, False), (False, True)]
    camera.destroy.assert_called_once()


def test_floor_drop_rejected_before_spinup():
    e = Mock(run={}, ego_spawn_transform=NS(location=NS(z=6.25)))
    e.ego.get_location.return_value.z = 3.99
    with pytest.raises(matrix._PhysXT0Mismatch, match="dropped through largemap floor"):
        matrix._setup(e, dict(mechanism="lead_hard_brake", adjacent_m=3.5), False)
    e.settle.assert_called_once()
    e.tick.assert_not_called()


def proof_row(town="Town12", uid="road", triggers=PROOF):
    root = dict(corridor(1, town=town), corridor_uid=uid, root_id=0)
    return dict(status="PASS", root=root, run=dict(verified_transparent_triggers=triggers, versions=VERSIONS))


def test_offline_trigger_cache_and_no_camera_on_cpu(tmp_path, monkeypatch):
    a, b, dest = [tmp_path / name for name in ("a.jsonl", "b.jsonl.gz", "proofs.json")]
    row = proof_row()
    a.write_text(encode_msg(row) + encode_msg(dict(row, status="FAIL", run={})))
    with b.open("ab") as stream:
        for item in (row, proof_row("Town13", triggers=[]), dict(status="PASS", run={})):
            matrix._append_jsonl_row(stream, item, True)
    monkeypatch.setattr(matrix, "_connect", lambda args: pytest.fail("offline export connected"))
    assert matrix.main(["--in-jsonl", str(a), str(b), "--export-corridor-triggers-cache", str(dest)]) == 0
    data = json.loads(dest.read_text())
    assert data.pop("sha256") == make_packet_digest(data)
    assert data["schema"] == "corridor-triggers-cache/1"
    assert data["provenance"] == dict(carla_versions=[VERSIONS], source_count=3)
    args_list = []
    monkeypatch.setattr(matrix, "_run_matrix", args_list.append)
    matrix.main(["--no-rendering-rollout", "--corridor-triggers-cache", str(dest),
                 "--require-cached-triggers", "--out-jsonl", str(tmp_path / "out")])
    args, = args_list
    assert matrix._policy_config(args, "B0") == dict(matrix.fixtures.F08_CONFIG, arm="B0", follower_tail=True)
    monkeypatch.setattr(matrix._Episode, "spawn", Mock())
    monkeypatch.setattr(matrix.fixtures, "verify_corridor_transparent_triggers",
                        lambda *a, **k: pytest.fail("CPU attempted depth camera"))
    local = {}
    for town, expected in (("Town12", PROOF), ("Town13", []), ("Town12", PROOF)):
        w, run = world(town), dict(name="test", seed=7)
        with matrix._episode(API, Mock(), w, args, proof_row(town)["root"], run, local) as e:
            assert e.transparent_triggers == expected
            if expected:
                e.transparent_triggers[0]["point"][0] = -2.
        assert [(s.args[0].synchronous_mode, s.args[0].no_rendering_mode)
                for s in w.apply_settings.call_args_list] == [(False, True), (True, True), (False, True)]
        local.clear()
    for change, message in ((dict(corridor_uid="other"), "missing certified"),
                            (dict(upstream_extension=dict(route=[[1, 0, 0]])), "geometry mismatch")):
        root = dict(row["root"], **change)
        with pytest.raises(ValueError, match=message), matrix._episode(
                API, Mock(), w, args, root, {}, {matrix._corridor_cache_key(root): "[]"}):
            pass


@pytest.mark.parametrize("change", ["geometry", "proof"])
def test_conflicting_evidence_leaves_previous_export_intact(tmp_path, change):
    path, dest = tmp_path / "in.jsonl", tmp_path / "cache.json"
    other = deepcopy(proof_row())
    if change == "geometry":
        other["root"]["route"][0][0] += 1.
    else:
        other["run"]["verified_transparent_triggers"][0]["camera_dist_m"] = 3.
    path.write_text(encode_msg(proof_row()) + encode_msg(other))
    dest.write_text("previous")
    with pytest.raises(ValueError, match="conflicting"):
        matrix._export_corridor_triggers_cache([path], dest)
    assert dest.read_text() == "previous"


def test_cache_rejects_bad_seal_and_resealed_malformed_entries(tmp_path):
    path, dest = tmp_path / "in.jsonl", tmp_path / "cache.json"
    path.write_text(encode_msg(proof_row()))
    matrix._export_corridor_triggers_cache([path], dest)
    data = json.loads(dest.read_text())
    data["entries"]["Town12:road"]["triggers"] = [{"point": [1]}]
    dest.write_text(encode_msg(data))
    with pytest.raises(ValueError, match="seal"):
        matrix._load_corridor_triggers_cache(dest)
    del data["sha256"]
    matrix._write_sealed_json(dest, data)
    with pytest.raises(ValueError, match="invalid transparent"):
        matrix._load_corridor_triggers_cache(dest)


@pytest.mark.parametrize("flags", [
    ["--require-cached-triggers"], ["--export-corridor-triggers-cache", "cache"],
    ["--export-corridor-triggers-cache", "cache", "--in-jsonl", "a", "--out-jsonl", "b"],
    ["--arm-batch-json", "batch", "--aggregate-only"],
    ["--arm-batch-json", "batch", "--out-jsonl", "out"],
    ["--arm-batch-json", "batch", "--continuation-request-json", "anchor"],
    ["--arm-batch-json", "batch", "--export-corridor-triggers-cache", "cache", "--in-jsonl", "a"],
])
def test_separate_collection_modes(flags):
    with pytest.raises(SystemExit):
        matrix.main(flags)


def write_batch(path, entries):
    path.write_text(encode_msg(dict(schema="arm-batch/1", entries=entries)))
    return ["--arm-batch-json", str(path)]


@pytest.mark.parametrize("change", [
    dict(label="base"), dict(arm="unknown"), dict(out_jsonl="same.gz"), dict(telemetry_dir="same.gz"),
    dict(out_jsonl="tree.json"), dict(tree_json="same.gz"), dict(tree_json="halos_eval_only/tree"),
    dict(out_jsonl="bench2drive220/output"), dict(wait_mode="unlisted"), dict(clean_projection=1),
])
def test_bad_batch_rejected_before_server(tmp_path, monkeypatch, change):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(matrix, "_connect", lambda _: pytest.fail("connected before validation"))
    first = dict(label="base", arm="B0", out_jsonl="same.gz", tree_json="tree.json")
    second = dict(label="tree", arm="HEGEL_TREE", out_jsonl="second.gz")
    with pytest.raises(ValueError):
        matrix.main(write_batch(tmp_path / "batch", [first, dict(second, **change)]))


def test_batch_one_load_per_town_b0_first_resume_independent_seals_and_gzip(tmp_path, monkeypatch):
    trees = [tmp_path / name for name in ("a.json", "b.json")]
    for i, tree in enumerate(trees):
        tree.write_text(json.dumps(EMPTY_TREE, indent=i))
    paths = [tmp_path / name for name in ("a.jsonl.gz", "b.jsonl", "base.jsonl.gz")]
    entries = [dict(label="a", arm="HEGEL_TREE", tree_json=str(trees[0]), out_jsonl=str(paths[0]),
                    wait_mode="full_wait", conditional_recovery=False),
               dict(label="b", arm="HEGEL_TREE", tree_json=None, out_jsonl=str(paths[1])),
               dict(label="base", arm="B0", out_jsonl=str(paths[2]))]
    cli = write_batch(tmp_path / "batch", entries) + [
        "--tree-json", str(trees[1]), "--no-rendering-rollout", "--roots", "1,0",
        "--regimes", "N", "--library-version", "v2", "--wait-mode", "masked_wait"]
    roots = [dict(corridor(i), root_id=i, mechanism="lead_hard_brake") for i in range(2)]
    connect = Mock(return_value=(API, None, VERSIONS))
    load = Mock(return_value=NS())
    monkeypatch.setattr(matrix, "_connect", connect)
    monkeypatch.setattr(matrix, "discover_firewalled_dev12_roots", lambda *a, **k: roots)
    monkeypatch.setattr(matrix, "_load_town", load)
    calls, pools = [], []

    def episode(api, client, w, args, root, run, *, transparent_cache):
        pools.append(args.worker_pool)
        return nullcontext(NS(run=run, path=args.out_jsonl))

    def rollout(e, root, regime, timing, *, expected_t0_obs):
        rid = root["root_id"]
        step = observation(0, 13. + rid)
        assert expected_t0_obs == (None if e.path == paths[2] else encode_msg(step))
        calls.append((rid, e.path))
        e.run["decisions"] = [dict(observation=step)]
        return dict(script_executed=True, completed=True)

    monkeypatch.setattr(matrix, "_episode", episode)
    monkeypatch.setattr(matrix, "_rollout", rollout)
    monkeypatch.setattr(matrix, "_adjudicate", lambda *_: True)
    assert matrix.main(cli) == 0
    load.assert_called_once_with(None, "Town12", fresh=True, no_rendering=True)
    assert calls == [(rid, paths[i]) for rid in (0, 1) for i in (2, 0, 1)]
    assert len(set(pools)) == 1
    a, b, base = [list(matrix.iter_jsonl(p)) for p in paths]
    assert [len(a), len(b), len(base)] == [2, 2, 2]
    assert a[0]["seal"]["settings"]["tree_file_sha256"] != b[0]["seal"]["settings"]["tree_file_sha256"]
    assert a[0]["run"]["config"]["wait_mode"] == "full_wait"
    assert a[0]["run"]["config"]["conditional_recovery"] is False
    assert b[0]["run"]["config"]["wait_mode"] == "masked_wait"
    assert matrix._load_t0_reference(paths[2])[(1, "N", "exogenous")] == encode_msg(observation(0, 14.))
    # Resume one missing row per tree, including a plain last row missing its newline.
    member = gzip.compress(encode_msg(a[0]).encode())
    paths[0].write_bytes(member)
    paths[1].write_text(encode_msg(b[1]).rstrip())
    frozen = paths[2].read_bytes()
    calls.clear()
    load.reset_mock()
    matrix.main(cli + ["--resume"])
    load.assert_called_once()
    assert calls == [(0, paths[1]), (1, paths[0])]
    assert paths[2].read_bytes() == frozen
    for path in paths:
        assert sorted(r["root_id"] for r in matrix.iter_jsonl(path)) == [0, 1]
    assert paths[0].read_bytes().startswith(member)
    assert json.loads(gzip.decompress(paths[0].read_bytes()[len(member):]))["root_id"] == 1
    connect.reset_mock()
    matrix.main(cli + ["--resume"])
    connect.assert_not_called()


def test_single_shard_gzip_failure_then_retry_and_resume(tmp_path, monkeypatch):
    path = tmp_path / "out.jsonl.gz"
    cli = ["--out-jsonl", str(path), "--arms", "B5", "--roots", "0", "--regimes", "E"]
    roots = [dict(root_id=0, mechanism="lead_hard_brake", town="Town12")]
    monkeypatch.setattr(matrix, "discover_firewalled_dev12_roots", lambda *a, **k: roots)
    monkeypatch.setattr(matrix, "_connect", lambda _: (API, None, VERSIONS))
    monkeypatch.setattr(matrix, "_load_town", lambda *a, **k: NS())
    monkeypatch.setattr(matrix, "_episode", lambda *a, **k: nullcontext(NS()))
    monkeypatch.setattr(matrix, "_adjudicate", lambda *_: True)
    monkeypatch.setattr(matrix, "_rollout", Mock(side_effect=[RuntimeError("aborted"),
                                                             matrix._PhysXT0Mismatch("floor"), {}]))
    with pytest.raises(RuntimeError, match="aborted"):
        matrix.main(cli)
    first = path.read_bytes()
    assert json.loads(gzip.decompress(first))["status"] == "FAIL"
    matrix.main(cli + ["--resume"])
    assert json.loads(gzip.decompress(path.read_bytes()[len(first):]))["status"] == "PASS"
    failed, passed = matrix.iter_jsonl(path)
    assert failed["status"] == "FAIL" and passed["run"]["physx_t0_retries"] == 1


WORKER_PYTHON = shutil.which("python3.11") or sys.executable


def transaction(worker, config):
    reset = dict(cmd="reset", mode="contingency", config=config, episode_id="episode")
    replies = [worker.request(reset)]
    for i in range(3):
        offer = worker.request(observation(i, 13.))
        replies.extend([offer, worker.request(dict(cmd="feedback", applied=offer["u_selected"]))])
    # plan_ms is measured with perf_counter_ns and varies even between cold workers.
    for reply in replies[1:]:
        assert reply.pop("plan_ms") >= 0.
    return "".join(map(encode_msg, replies)).encode()


@pytest.mark.parametrize("tree_worker", [False, True])
def test_real_process_reset_matches_cold_worker_byte_for_byte(tmp_path, tree_worker):
    script = Path(matrix.__file__) if tree_worker else matrix.WORKER_SCRIPT
    if tree_worker:
        tree = tmp_path / "tree.json"
        tree.write_text(encode_msg(EMPTY_TREE))
        configs = [dict(arm="HEGEL_TREE", tree_json_path=str(tree), discover_prior_probe=flag)
                   for flag in (True, False)]
    else:
        configs = [dict(arm="B5"), dict(arm="B0")]
    pool = matrix._WorkerPool()
    try:
        for config in configs:
            with matrix.WorkerProcessClient(WORKER_PYTHON, script) as cold:
                expected = transaction(cold, config)
            worker = pool.acquire(WORKER_PYTHON, script)
            if config == configs[0]:
                original = worker
            assert worker is original
            assert transaction(worker, config) == expected
            pool.release(WORKER_PYTHON, str(script), worker)
    finally:
        pool.close_all()
    assert original._closed and original.process.poll() == 0


def test_episode_evicts_worker_on_rpc_or_cleanup_failure(monkeypatch):
    pool = matrix._WorkerPool()
    args = NS(worker_python=WORKER_PYTHON, tm_port=8000, worker_pool=pool)
    root = proof_row()["root"]
    monkeypatch.setattr(matrix._Episode, "spawn", Mock())
    monkeypatch.setattr(matrix._Episode, "position", lambda *_: (0., 0.))
    monkeypatch.setattr(matrix.fixtures, "verify_corridor_transparent_triggers", lambda *a, **k: [])
    clients = []
    try:
        for failure in ("none", "rpc", "cleanup"):
            error = {"none": nullcontext(), "rpc": pytest.raises(RuntimeError),
                     "cleanup": pytest.raises(AssertionError, match="cleanup failed")}[failure]
            with error, matrix._episode(API, Mock(), world("Town12"), args, root, dict(name="test", seed=7)) as e:
                e.ego = Mock()
                e.policy("contingency", dict(arm="B0"))
                clients.append(e.worker)
                if failure == "rpc":
                    e.worker.request(dict(cmd="reset", episode_id="episode", mode="contingency",
                                          config=dict(arm="INVALID")))
                if failure == "cleanup":
                    e.actors["ego"] = Mock()
                    e.actors["ego"].destroy.return_value = False
        assert clients[0] is clients[1] and clients[1] is not clients[2]
        assert all(c._closed for c in clients)
    finally:
        pool.close_all()


def test_combined_gzip_criticality_coupling_exclusions_and_report(tmp_path, small):
    manifest, shard, report, markdown = [tmp_path / name for name in
                                         ("manifest.json", "all.jsonl.gz", "scores.json", "scores.md")]
    dev.save_manifest_criticality_v1(manifest, small)
    with shard.open("ab") as stream:
        for arm in ("B5", "B0", "B0_emg"):
            for row in synthetic_rows(small, arm):
                if row["root_id"] in (0, 8):
                    matrix._append_jsonl_row(stream, row, True)
    argv = ["--manifest-criticality-v1", str(manifest), "--b0-b5-emg-shards", str(shard),
            "--exclude-roots", "9-11,1-7", "--out-json", str(report), "--out-md", str(markdown)]
    with patch.object(evaluator, "_couple_panel", wraps=evaluator._couple_panel) as couple:
        assert evaluator.main(argv) == 0
    couple.assert_called_once()
    summary = matrix.aggregate_jsonl(shard, partition="dev_criticality", expected_manifest=manifest,
                                     regimes="E,N,R,E_R", timings="exogenous")
    assert len(summary["arms"]["B5"]["pairs"]) == 8
    result = json.loads(report.read_text())
    assert result["overall"]["scenarios"] == 2 and len(result["strata"]) == 2
    assert set(result["policies"]) == {"B0", "B5", "B0_emg"}
    ids = sorted(set(range(12)) - {0, 8})
    assert result["excluded_roots"] == ids
    fields = ("root_id", "family_uid", "town", "criticality_stratum", "mechanism")
    roots = matrix._partition_roots(small, "dev_criticality")
    assert result["excluded_metadata"] == [{key: roots[i][key] for key in fields} for i in ids]
    assert "Roots excluded before rollout: " + ", ".join(map(str, ids)) in markdown.read_text()
    with pytest.raises(ValueError, match="unexpected"):
        evaluator.evaluate(manifest, b0_b5_emg_shards=[shard], exclude_roots={0})
    with pytest.raises(ValueError, match="incomplete"):
        evaluator.evaluate(manifest, b0_b5_emg_shards=[shard])


@pytest.mark.parametrize("spec", ["12", "0-11", "3-1", "2,,3", "1-12"])
def test_invalid_exclusions_fail_before_reading_shards(small, spec):
    with pytest.raises(ValueError, match="excluded|empty"):
        evaluator._selected_roots(small, "dev_criticality", spec)


@pytest.mark.parametrize("flags", [
    ["--b0-shards", "b0"], ["--b0-b5-shards", "base"],
    ["--b0-b5-emg-shards", "all", "--b0-emg-shards", "emg"],
    ["--b0-b5-emg-shards", "all", "--b5-shards", "b5"],
    ["--b0-b5-emg-shards", "all", "--b0-shards", "b0"],
])
def test_baseline_group_cli_guards(flags):
    with pytest.raises(SystemExit):
        evaluator.main(["--manifest-criticality-v1", "manifest", *flags])


def test_continuations_share_tree_worker_and_write_exclusive_gzip(tmp_path, monkeypatch):
    from test_v4_carla_dev29_and_telemetry import design, logged_tick

    tree, manifest, request, output, cache, source = [tmp_path / name for name in (
        "tree.json", "manifest.json", "anchor.json", "branches.jsonl.gz", "cache.json", "gpu.jsonl")]
    tree.write_text(encode_msg(EMPTY_TREE))
    data = design(1)
    manifest.write_text(encode_msg(data))
    root = matrix._partition_roots(data, "discover")[0]
    source.write_text(encode_msg(dict(proof_row(triggers=[]), root=root)))
    matrix._export_corridor_triggers_cache([source], cache)
    step = logged_tick("B0")["observation"]

    def tick(send):
        offer = send(step)
        receipt = send(dict(cmd="feedback", applied=offer["u_selected"]))
        return dict(observation=step, receipt=receipt, offered_trace=offer["trace_digest"])

    config = dict(matrix.fixtures.F08_CONFIG, arm="HEGEL_TREE", tree_json_path=str(tree),
                  follower_tail=True, library_version="v2", discover_prior_probe=True)
    incumbent = matrix._tree_worker()
    incumbent.handle(dict(cmd="reset", mode="contingency", episode_id="episode", config=config))
    policies = list(matrix.bank.continuation_policies("v2"))[:2]
    request.write_text(encode_msg(dict(root_id=root["root_id"], regime="E", timing="exogenous",
                                       anchor_tick=0, anchor_trace_decisions=[tick(incumbent.handle)],
                                       policies=policies)))
    workers = []

    def rollout(e, root, regime, timing, *, expected_t0_obs):
        assert expected_t0_obs == encode_msg(step)
        e.ego, e.position = Mock(), lambda _: (0., 0.)
        e.policy("contingency", e.run["config"])
        workers.append(e.worker)
        e.run["timeline"] = {}
        e.run["decisions"].append(tick(e.worker.request))
        return dict(completed=True, legal=True, script_executed=True, follower_tracking_ok=True, timeout=False)

    monkeypatch.setattr(matrix, "_v2_manifest", lambda *_: data)
    monkeypatch.setattr(matrix, "_connect", lambda _: (API, Mock(), VERSIONS))
    load = Mock(return_value=world(root["town"]))
    monkeypatch.setattr(matrix, "_load_town", load)
    monkeypatch.setattr(matrix._Episode, "spawn", Mock())
    monkeypatch.setattr(matrix, "_rollout", rollout)
    cli = ["--manifest-v2", str(manifest), "--tree-json", str(tree), "--library-version", "v2",
           "--discover-prior-probe", "--worker-python", WORKER_PYTHON, "--no-rendering-rollout",
           "--corridor-triggers-cache", str(cache), "--require-cached-triggers",
           "--continuation-request-json", str(request), "--continuation-out-jsonl", str(output)]
    assert matrix.main(cli) == 0
    assert load.call_count == 1 and load.call_args.kwargs["no_rendering"]
    assert workers[0] is workers[1] and workers[0]._closed
    assert [row["policy"] for row in matrix.iter_jsonl(output)] == policies
    with pytest.raises(FileExistsError):
        matrix.main(cli)
