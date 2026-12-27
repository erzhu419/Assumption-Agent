"""Offline integration tests of V4.1 collection, Discover and held-out evaluation."""
import ast
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest

import test_v4_carla_dev29_and_telemetry as fixtures
from hegel_contingency.contact_adjudication import extract_contact_profile
from hegel_contingency.contracts import Command, Observation, Packet
from hegel_contingency.receipts import CommandReceipt, EpisodeCouplingOutcome, TickReceipt
from hegel_contingency.tree_schema import EMPTY_TREE

screen = fixtures.screen
loop = screen.loop
matrix = loop.matrix


def _contact_run(*events):
    actors = dict(ego=1, cross=7, rear=9)
    collisions = [dict(frame=100 + tick, actor_id=1, other_actor_id=actors.get(role, 99))
                  for role, tick in events]
    return dict(timeline=dict(observation_start_frame=100), actors=actors, collisions=collisions)


def test_matrix_python38_evaluator_syntax():
    package = matrix.SRC / "hegel_contingency"
    modules = ("__init__", "canonical", "contact_adjudication", "continuation_bank", "dev_manifest_v2",
               "firewall", "ipc_protocol", "tree_identity", "tree_schema", "tree_telemetry")
    for path in (Path(matrix.__file__), Path(matrix.fixtures.__file__), *(package / f"{m}.py" for m in modules)):
        tree = ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 8))
        for node in ast.walk(tree):
            assert not isinstance(node, (ast.Match, ast.BitOr)), path
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                assert node.value.id not in {"dict", "tuple", "list", "set", "frozenset"}, path


def test_matrix_wait_modes_bind_worker_reset_and_policy_seal(tmp_path, monkeypatch):
    tree = loop._write(tmp_path / "tree.json", dict(EMPTY_TREE, library_version="v2"))
    parsed = []
    monkeypatch.setattr(matrix, "_run_matrix", parsed.append)
    digests = {}
    for mode in (None, "full_wait", "masked_wait", "policy_wait"):
        option = ["--wait-mode", mode] if mode else []
        matrix.main(["--tree-json", str(tree), "--out-jsonl", str(tmp_path / "out.jsonl"),
                     "--action-consistent", *option])
        args = parsed[-1]
        assert args.wait_mode == (mode or "full_wait")
        for arm in (loop.ARM, "G6", "B0", "B0_emg", "B5"):
            config = matrix._policy_config(args, arm)
            expected = mode if arm in (loop.ARM, "G6") else None
            assert config.get("wait_mode") == expected
            seal = matrix.policy_seal(arm, config)
            assert seal["settings"].get("wait_mode") == expected
            if arm != loop.ARM:
                continue
            worker = matrix._tree_worker()
            ack = worker.handle(dict(cmd="reset", mode="contingency", episode_id="wait", config=config))
            assert worker.executor.wait_mode == (mode or "full_wait")
            assert matrix._recorded_seal(arm, dict(ack, config=config), seal).digest()
            digests[mode] = ack["settings_digest"]
        args.action_consistent = False
        assert "wait_mode" not in matrix._policy_config(args, "G6")
    assert digests[None] == digests["full_wait"]
    assert len(set(digests.values())) == 3


def test_continuation_inherits_incumbent_wait_and_rejects_mismatch(tmp_path, monkeypatch):
    tree = loop._write(tmp_path / "tree.json", dict(EMPTY_TREE, library_version="v2"))
    manifest = loop._write(tmp_path / "manifest.json", fixtures.design(1))
    config = dict(matrix.fixtures.F08_CONFIG, arm=loop.ARM, tree_json_path=str(tree), follower_tail=True,
                  library_version="v2", wait_mode="masked_wait", discover_prior_probe=True)
    worker = matrix._tree_worker()
    worker.handle(dict(cmd="reset", mode="contingency", episode_id="incumbent", config=config))
    step = fixtures.logged_tick("B0")["observation"]
    offer = worker.handle(step)
    receipt = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
    trace = [dict(observation=step, receipt=receipt, offered_trace=offer["trace_digest"])]
    request = loop._write(tmp_path / "anchor.json", dict(root_id=0, regime="E", timing="exogenous",
                          anchor_tick=0, anchor_trace_decisions=trace, policies=["PASS"]))
    cli = ["--manifest-v2", str(manifest), "--tree-json", str(tree), "--discover-prior-probe",
           "--worker-python", sys.executable,
           "--continuation-request-json", str(request), "--continuation-out-jsonl", str(tmp_path / "out.jsonl")]
    monkeypatch.setattr(matrix, "_v2_manifest", lambda *_: json.loads(manifest.read_bytes()))
    monkeypatch.setattr(matrix, "_connect", lambda _: (None, None, {}))
    monkeypatch.setattr(matrix, "_load_town", lambda *args, **kwargs: None)

    def stop_at_rollout(args, root, name, regime, branch_config, *rest):
        assert branch_config["wait_mode"] == "masked_wait"
        raise RuntimeError("reached verified branch reset")

    monkeypatch.setattr(matrix, "_new_run", stop_at_rollout)
    with pytest.raises(ValueError, match="wait"):
        matrix.main([*cli, "--wait-mode", "full_wait"])
    with pytest.raises(RuntimeError, match="reached verified branch reset"):
        matrix.main(cli)


def test_loaded_contact_profile_preserves_all_raw_impacts_and_motion(tmp_path):
    run = _contact_run(("cross", 0), ("rear", 10), ("cross", 1), ("external", 20))
    config = dict(matrix.fixtures.F08_CONFIG, arm="B0", follower_tail=True)
    seal = matrix.policy_seal("B0", config)
    run.update(config=config, native_backend=seal["native_backend"], prior_sha256=None, seed=1,
               decisions=[fixtures.logged_tick("B0")])
    row = dict(root_id=1, root=dict(family_uid="family"), mechanism="occ_ped_dart", regime="N",
               timing="exogenous", arm="B0", status="PASS", safe=False, run=run, seal=seal)
    path = tmp_path / "reference.jsonl"
    path.write_text(json.dumps(row) + "\n")
    raw = []
    panels, _, _, _ = matrix._load_panels([path], raw_harms=raw)
    trial = panels["1", "N", "exogenous"]["B0"]
    assert [entry["contact"] for entry in raw] == run["collisions"]
    assert trial["contacts"] == {"cross", "rear", "external"}
    assert trial["contact_profile"] == extract_contact_profile(run)
    assert trial["contact_profile"].primary_roles == {"cross"}
    assert trial["motion"].ticks == 1
    assert trial["motion"].brake == [run["decisions"][0]["receipt"]["u_applied"]["brake"]]
    assert matrix._couple(trial, dict(trial, contacts={"cross"})).reason == "outcome_mismatch"


def test_continuation_attributes_late_preparation_despite_rerouting_and_emergency():
    policy = "LIGHT_ZERO_FULL"

    def tick(reason, *, selected=False, emergency=False, path="0"):
        receipt = dict(continuation_policy=policy if path == "0" else None, node_path=path,
                       selected_contract_id="light" if selected else None, owner_leaf="0" if selected else None,
                       raw_route_status="REQUEST", leaf_support_state="ACTIVE", phase="BASE",
                       trigger_activate=selected, trigger_reason=reason, j_imm=1. if selected else None,
                       emergency_active=emergency, u_base=fixtures.control(),
                       u_applied=fixtures.control(.4 if selected or emergency else 0.))
        return dict(receipt=receipt, observation=dict(ego=dict(speed_mps=13., lateral_offset_m=0.)))

    branch = [tick("prefix"), tick("defer"), tick("monitor", selected=True, emergency=True),
              tick("held", selected=True, path="1"), tick("held", selected=True, path="1")]
    info = matrix._continuation_telemetry(branch, 1, "0", {"status": "FEASIBLE"})
    assert info["selected"] is info["selected_at_anchor"] is False
    assert info["ever_selected_by_target_leaf"] is True
    assert info["immediate_feasible_ticks"] == info["trigger_passed_ticks"] == 1
    assert info["owned_preparation_ticks"] == 3 and info["applied_preparation_ticks"] == 2
    assert info["monitor_override"] and info["first_applied_divergence"] == 2
    assert info["first_owned_divergence_tick"] == 3 and info["owner_applied_without_emergency"]
    assert info["trigger_reason_counts"] == {"defer": 1, "monitor": 1, "held": 2}
    monitor_only = matrix._continuation_telemetry(branch[:3], 1, "0", {"status": "FEASIBLE"})
    assert not monitor_only["owner_applied_without_emergency"]
    assert monitor_only["applied_preparation_ticks"] == 0
    assert monitor_only["first_owned_divergence_tick"] is None


@pytest.fixture(scope="module")
def _heldout():
    """Build the same sealed worker trajectories as the legacy engineering screen."""
    class HeldOut(fixtures.EngineeringScreenTests):
        pass

    try:
        HeldOut.setUpClass()
        yield HeldOut()
    finally:
        HeldOut.doClassCleanups()


def _emergency_reference(example):
    args = SimpleNamespace(library_version="v2", prior_model_json=None,
                           rear_mode="hard_stop_legacy", clean_projection=False)
    config = matrix._policy_config(args, "B0_emg")
    seal = matrix.policy_seal("B0_emg", config)
    worker = fixtures.UnifiedPolicyWorkerServer()
    ack = worker.handle(dict(cmd="reset", mode="contingency", episode_id="emergency", config=config))
    decisions = []
    for i, tick in enumerate(example.runs["B0"]["decisions"]):
        step = tick["observation"]
        offer = worker.handle(step)
        receipt = worker.handle(dict(cmd="feedback", applied=tick["receipt"]["u_applied"]))
        decisions.append(dict(frame=100 + i, applied_frame=101 + i,
                              observation=step, receipt=receipt, offered_trace=offer["trace_digest"]))
    return dict(ack, config=config, decisions=decisions), seal


def test_screen_matches_sealed_emergency_shard_across_both_partitions(
        _heldout, tmp_path, monkeypatch, capsys):
    case = _heldout
    run, seal = _emergency_reference(case)
    digest = matrix._recorded_seal("B0_emg", run, seal).digest()
    directory = shutil.copytree(case.folder, tmp_path / "discover")
    ledger_path = directory / "ledger.json"
    ledger = dict(case.ledger, b0_emg_seal_digest=digest, monitor_version="predictive_v1",
                  conditional_recovery=True)
    ledger_path.write_text(json.dumps(ledger))
    shards = {"emergency": []}
    for name in ("selection", "unopened_confirmation"):
        shards[name] = list(case.rows(name))
        for row in shards[name]:
            row["attempt_uid"] = f'{name}-{row["root_id"]}-{row["regime"]}-{row["arm"]}'
            row["run"]["timeline"]["observation_start_frame"] = 100
            row["run"]["decisions"] = [
                dict(tick, frame=100 + i, applied_frame=101 + i)
                for i, tick in enumerate(row["run"]["decisions"])
            ]
            for event in row["run"]["collisions"]:
                event["frame"] = 170
            if row["arm"] == "B0":
                shards["emergency"].append(dict(row, arm="B0_emg", attempt_uid=row["attempt_uid"] + "_emg",
                                                seal=seal, run=dict(row["run"], **run)))
    monkeypatch.setattr(matrix, "iter_jsonl", lambda path: iter(shards[Path(path).name]))

    # Each fixture arm reuses a single immutable trace for every manifest cell.
    # Verify each distinct trace with the native validator once per settings digest.
    verify_trace, verified = matrix._trace, {}

    def replay(decisions, *args, **options):
        key = id(decisions), args, tuple(sorted(options.items()))
        if key not in verified:
            verified[key] = verify_trace(decisions, *args, **options)
        return verified[key]

    monkeypatch.setattr(matrix, "_trace", replay)
    cli = ["--discover-dir", str(directory), "--manifest-v2", str(case.manifest),
           "--official-xmls", *map(str, case.xmls), "--selection-shard", "selection",
           "--confirmation-shard", "unopened_confirmation", "--b0-emg-shard", "emergency"]
    assert screen.main(cli) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "PASSED_ENGINEERING_SCREEN"
    assert report["b0_emg_seal_digest"] == digest
    assert report["vs_b0_emg"] == dict(selection=report["selection_vs_b0_emg"],
                                       confirmation=report["confirmation_vs_b0_emg"])
    for field, expected in (("selection_vs_b0_emg", 16), ("confirmation_vs_b0_emg", 48)):
        comparison = report[field]
        assert len(comparison["wins"]) == expected
        assert all(w.endswith("/E/exogenous") for w in comparison["wins"])
        assert comparison["losses"] == comparison["protected_harms"] == []
        assert comparison["d_e"] == 1. and comparison["d_er"] == 0.

    inputs = (directory, case.manifest, case.xmls, [Path("selection")],
              [Path("unopened_confirmation")], [Path("emergency")])
    ledger_path.write_text(json.dumps(dict(ledger, b0_emg_seal_digest="0" * 64)))
    with pytest.raises(ValueError, match="B0_emg"):
        screen.evaluate_screen(*inputs)
    ledger_path.write_text(json.dumps(ledger))
    # Without any applied divergence, a changed contact outcome must fail coupling.
    changed = next(row for row in shards["emergency"] if row["regime"] == "E")
    changed["safe"] = True
    changed["run"]["collisions"] = []
    with pytest.raises(ValueError, match="uncoupled"):
        screen.evaluate_screen(*inputs)


def test_screen_sees_earlier_first_collision_with_identical_contact_roles():
    def trial(tick):
        return dict(safe=False, family_uid="family", contacts={"cross"}, rescue_eligible=True,
                    contact_profile=extract_contact_profile(_contact_run(("cross", tick))))

    panel = {"B0": trial(18), loop.ARM: trial(17)}
    candidate, base, _ = screen._outcomes({("47", "E_R", "exogenous"): panel})
    assert base[0].contact_profile.first_tick == 18
    assert candidate[0].contact_profile.first_tick == 17
    assert candidate[0].protected_harm


def test_screen_recomputes_emergency_secondary_harm_when_both_add_contacts():
    def trial(*events):
        profile = extract_contact_profile(_contact_run(*events))
        return dict(safe=False, family_uid="family", contacts=profile.all_roles,
                    contact_profile=profile, rescue_eligible=True)

    first = ("cross", 3)
    panel = {"B0": trial(first), "B0_emg": trial(first, ("rear", 8)),
             loop.ARM: trial(first, ("external", 9))}
    comparison = screen._vs_emergency({("47", "E_R", "exogenous"): panel})
    assert comparison["protected_harms"] == comparison["secondary_harms"] == ["47/E_R/exogenous"]
    assert not comparison["primary_harms"] and not comparison["losses"]


def test_staged_screen_replays_only_last_formal_winner(_heldout, tmp_path):
    case = _heldout
    folder = shutil.copytree(case.folder, tmp_path / "discover")
    winner = screen._read(folder / "round_0.json")
    admitted = screen._read(folder / "T_1.json")
    search = dict(admitted, root=dict(test=dict(feature="heavy", ge=1),
                                     no=admitted["root"], yes=admitted["root"]))
    support = loop._fit_support(search, [], {}, "v2")
    loop._write(folder / "T_2.json", search)
    raw_support = loop._write(folder / "leaf_support_2.json", support)
    later = dict(round=1, status="SEARCH_CANDIDATE", tree_sha256=loop.tree_digest(search),
                 support_sha256=loop._digest(raw_support), policy_digest="e" * 64)
    path = loop._write(folder / "round_1.json", later)
    record = dict(round=1, status=later["status"], sha256=loop._digest(path), file=path.name)
    ledger = dict(case.ledger, rounds=[*case.ledger["rounds"], record], search_mode="staged_search_v1",
                  admitted_status=winner["status"], admitted_round=1, admitted_policy_digest=case.digest,
                  admitted_tree=admitted, admitted_support=screen._read(folder / "leaf_support_1.json"),
                  tree_sha256=later["tree_sha256"], leaf_support_sha256=later["support_sha256"],
                  search_tree=search, search_support=support, search_tree_sha256=later["tree_sha256"])
    (folder / "ledger.json").write_text(json.dumps(ledger))
    _, entry, digest = screen._admission(folder, case.data)
    assert entry.status == "ADMITTED_FOR_DEV" and digest == case.digest

    ledger.update(admitted_status="SEARCH_CANDIDATE", admitted_tree=search, admitted_support=support,
                  admitted_policy_digest=later["policy_digest"], admitted_round=2)
    (folder / "ledger.json").write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="admission|admitted"):
        screen.evaluate_screen(folder, case.manifest, case.xmls, [], [])


@pytest.mark.parametrize("field,changed", [
    ("wait_mode", "masked_wait"), ("guard_version", "phase_local_support_v1"),
    ("budget_schema", "physical_only"), ("b0_emg_sha256", "1" * 64),
    ("anchor_version", "causal_opportunity_v1"), ("proposal_version", "safety_constrained_v1"),
    ("search_mode", "staged_search_v1"), ("stasis_cache", "verified_stasis_v1"),
    ("proposer_backend", "codex_cli"), ("proposer_budget", 127), ("dry_run_replay", True),
])
def test_comparison_rejects_protocol_drift(tmp_path, monkeypatch, field, changed):
    from test_v4_reaudit_ledger import _discover

    first, _, ledger = _discover(tmp_path, monkeypatch, 3)
    second = shutil.copytree(first, tmp_path / "second")
    ledger["arm_name"] = second.name
    path = second / "ledger.json"
    path.write_text(json.dumps(ledger))
    assert len(screen.compare_aulc_dirs([first, second])["arms"]) == 2
    assert ledger.get(field) != changed
    ledger[field] = changed
    path.write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="mismatch|protocol"):
        screen.compare_aulc_dirs([first, second])


def _discover_args(tmp_path, manifest, tree, *extra):
    xmls = []
    for name, source in zip(("routes.xml", "val.xml"), fixtures.official_xmls()):
        path = tmp_path / name
        path.write_text(source.read())
        xmls.append(str(path))
    path = tmp_path / "manifest.json"
    fixtures.dev.save_manifest_v2(path, manifest)
    init = loop._write(tmp_path / "initial.json", tree)
    return loop.parse_args([
        "--init-tree-json", str(init), "--manifest-v2", str(path), "--official-xmls", *xmls,
        "--b0-b5-shard", str(tmp_path / "references.jsonl"), "--arm-name", "first",
        "--out-dir", str(tmp_path / "out"), *extra])


def _write_discover_shards(args, manifest, tree):
    """Run real reset, step and feedback for each policy on one fixed observation sequence."""
    from test_contingency_arms_and_firewall import logged_step, step

    roots = matrix._partition_roots(manifest, "discover")[::4]
    versions = dict(client="0.9.15", server="0.9.15")
    cohort = "irreversible_legacy"
    metrics = dict(script_executed=True, legal=True, completed=True, timeout=False,
                   follower_tracking_ok=True, ticks=157, horizon_seconds=156 * .05)
    steps = [step(i, gap=25. if i == 30 else None) for i in range(157)]
    options = SimpleNamespace(prior_model_json=None, library_version="v2", tree_json=args.init_tree_json,
                              rear_mode="hard_stop_legacy", clean_projection=False, partition="discover",
                              wait_mode=args.wait_mode)

    def simulate(config):
        worker = matrix._tree_worker() if config["arm"] == loop.ARM else fixtures.UnifiedPolicyWorkerServer()
        ack = worker.handle(dict(cmd="reset", mode="contingency", episode_id="offline", config=config))
        return dict(ack, config=config, decisions=[logged_step(worker, frame) for frame in steps])

    def contacts(root, regime, *, secondary=False):
        events = []
        if root == roots[0] and regime == "E":
            events.append(("cross", 90))
            if secondary:
                events.append(("rear", 119))
        raw = _contact_run(*events)
        raw["timeline"].update(ego_brake_frame=None, rear_brake_frame=None,
                               rear_response_delay_s=matrix.REAR_DELAYS.get(regime),
                               rear_speed_error_mps=0., rear_prebrake_error_mps=0.)
        return raw

    def write(path, *arms):
        with path.open("x") as stream:
            for arm in arms:
                config = matrix._policy_config(options, arm)
                seal = matrix.policy_seal(arm, config)
                trace = simulate(config)
                for root in roots:
                    for regime in loop.REGIMES:
                        run = dict(trace, seed=matrix.fixtures.SEED + root["root_id"], versions=versions,
                                   prehistory_s=root["prehistory_s"], source_manifest_digest=manifest["sha256"],
                                   follower_cohort=cohort, **contacts(root, regime))
                        row = dict(root_id=root["root_id"], root=root, regime=regime, arm=arm,
                                   mechanism=root["mechanism"], timing="exogenous", status="PASS",
                                   metrics=metrics, safe=not run["collisions"], run=run, seal=seal)
                        stream.write(matrix.encode_msg(row))
        return trace

    write(args.b0_b5_shard, "B0", "B5")
    options.discover_prior_probe = True
    probe = write(args.support_bank_shard, loop.ARM)
    towns = {str(r["root_id"]): r["town"] for r in roots}
    samples = [s for root in roots for s in loop._sample_rows(dict(root=root, run=probe))]
    support = loop.tree_guard.fit_phase_local_leaf_support(
        samples, compiled=loop.compile_tree(tree), training_roots=towns, root_to_town=towns)
    assert support["leaves"][""]["eligible"]
    options.leaf_support_json = loop._write(args.dry_run_replay / "support.json", support)
    options.discover_prior_probe = False
    incumbent = write(args.dry_run_replay / "incumbent_0.jsonl", loop.ARM)
    trace = incumbent["decisions"]
    tick = loop.choose_anchor_v2(trace)
    assert tick == 30
    root = roots[0]
    with (args.dry_run_replay / "continuations_0.jsonl").open("x") as stream:
        for policy in loop.bank.continuation_policies("v2"):
            branch = simulate(dict(incumbent["config"], continuation_policy=policy,
                                   continuation_anchor=tick, continuation_leaf_path=""))["decisions"]
            digest = loop.bank.verify_common_prefix(trace, branch, tick)
            for regime in ("E", "N", "R"):
                raw = contacts(root, regime, secondary=policy != "PASS")
                safe = not raw["collisions"]
                outcome = matrix._continuation_outcome(safe, metrics, raw["collisions"],
                                                       anchor_receipt=branch[tick]["receipt"])
                telemetry = matrix._continuation_telemetry(branch, tick, "", outcome, policy)
                stream.write(matrix.encode_msg(dict(
                    world_id=f"{root['root_id']}/{regime}/exogenous", root_id=root["family_uid"],
                    scenario_id=root["root_id"], partition="discover", timing="exogenous", regime=regime,
                    policy=policy, library_version="v2", tree_sha256=incumbent["tree_sha256"],
                    anchor_tick=tick, prefix_digest=digest, branch_trace=branch, versions=versions,
                    follower_cohort=cohort, source_manifest_digest=manifest["sha256"], safe=safe,
                    metrics=metrics, **raw, **outcome, **telemetry)))


def test_offline_pass_bank_and_verified_stasis_replay(tmp_path, monkeypatch):
    tree = dict(EMPTY_TREE, library_version="v2")
    manifest = fixtures.design(4)
    args = _discover_args(
        tmp_path, manifest, tree, "--roots", "0,4,8,12", "--dry-run-replay",
        "--support-bank-shard", str(tmp_path / "empty_probe.jsonl"),
        "--guard-version", "phase_local_support_v1", "--wait-mode", "masked_wait",
        "--proposal-version", "safety_constrained_v1", "--anchor-version", "causal_opportunity_v1",
        "--search-mode", "staged_search_v1", "--stasis-cache", "verified_stasis_v1",
        "--physical-budget-horizon", "150")
    _write_discover_shards(args, manifest, tree)
    calls, loads, bindings = [], [], []
    native_run = loop.DiscoverPanel.run
    native_evidence = loop._discover_evidence
    native_read = matrix.iter_jsonl

    def read(path):
        loads.append(path.name)
        return native_read(path)

    def record_run(self, stem, *args, **options):
        calls.append(stem)
        return native_run(self, stem, *args, **options)

    def record_evidence(k, options, panel, proposer, parent, path, support, cache):
        if k == 1:
            bindings.append((cache, options, panel, proposer, parent, support))
        return native_evidence(k, options, panel, proposer, parent, path, support, cache)

    monkeypatch.setattr(matrix, "iter_jsonl", read)
    monkeypatch.setattr(loop.DiscoverPanel, "run", record_run)
    monkeypatch.setattr(loop, "_discover_evidence", record_evidence)
    ledger = loop.run_loop(args)
    assert calls == ["incumbent_0", "continuations_0"]
    assert loads.count("incumbent_0.jsonl") == loads.count("continuations_0.jsonl") == 3
    assert ledger["support_bank_sha256"] == loop._digest(args.support_bank_shard)
    assert ledger["budget_schema"] == "logical-and-physical/1"
    assert ledger["cumulative_rollouts"] == [0, 37, 74, 111]
    assert ledger["physical_rollouts"] == [0, 37, 37, 37]
    assert ledger["cache_saved_rollouts"] == [0, 0, 37, 74]
    assert ledger["stasis_from_round"] == 0 and ledger["first_full_admission_budget"] == 16
    assert ledger["admitted_status"] == "QUALIFIED_T0"
    assert screen._admission(args.out_dir, manifest)[1].status == "QUALIFIED_T0"
    rows = list(screen._discover_rounds(args.out_dir, ledger))
    source = rows[0]
    assert source["execution_mode"] == "DRY_RUN_REPLAY"
    assert source["full_horizon_burden"]["incumbent"]["N"]["C_completion"] == 0
    assert source["burden_legacy_v1"]["incumbent"] == {"N": 0., "R": 0.}
    assert set(source["raw_shard_sha256"]) == {"incumbent", "continuations"}
    assert {r["regime"] for r in source["evidence"]} == {"E", "N", "R"}
    failure = next(r for r in source["evidence"] if r["regime"] == "E")
    assert not failure["incumbent_safe"] and not failure["policy_safe"]["PASS"]
    assert not failure["policy_new_harm"]["PASS"] and failure["policy_new_harm"]["FIRM_AWAY_EARLY"]
    for k, row in enumerate(rows[1:], 1):
        assert row["execution_mode"] == "VERIFIED_STASIS_REPLAY" and row["source_round"] == 0
        assert row["status"] == "NO_ADMISSIBLE_PROPOSAL"
        assert row["new_physical_rollouts"] == 0 and row["new_independent_evidence"] is False
        for key in ("cache_key", "request_digest", "evidence_digest", "proposal_state", "incumbent",
                    "evidence", "diagnoses", "proposals", "search_tree_sha256", "support_sha256"):
            assert row[key] == source[key]
        assert loop._digest(args.out_dir / f"leaf_support_{k + 1}.json") == source["support_sha256"]
        assert screen._read(args.out_dir / f"T_{k + 1}.json") == tree
    other = shutil.copytree(args.out_dir, tmp_path / "other")
    (other / "ledger.json").write_text(json.dumps(dict(ledger, arm_name="other")))
    report = screen.compare_aulc_dirs([args.out_dir, other])
    assert report["B_common_physical"] == 150 and report["B_common"] == 111
    assert report["arms"]["other"]["AULC_physical"] == ledger["AULC_physical"]
    assert report["arms"]["first"]["AULC_search_primary_v1"] == ledger["AULC_search_primary_v1"]

    # Refit a different tree on the same verified observations, ignoring all original leaf IDs.
    cache, options, panel, proposer, parent, support = bindings[0]
    split = dict(tree, root=dict(test=dict(feature="heavy", ge=1), yes=tree["root"], no=tree["root"]))
    routed = panel.probe("offline", split, None)
    assert routed["leaves"]["0"]["n_families"] == 0
    assert routed["leaves"]["1"]["n_families"] == 4
    assert routed["leaves"]["1"]["status"] == "ACTIVE_ELIGIBLE"
    assert panel.cost == 111 and calls == ["incumbent_0", "continuations_0"]
    assert loop._replay_paths(*bindings[0])
    drift = SimpleNamespace(**dict(vars(options), wait_mode="policy_wait"))
    assert not loop._replay_paths(cache, drift, panel, proposer, parent, support)
    revised = loop._write(tmp_path / "changed.json", dict(screen._read(support), grid_bp=250))
    assert not loop._replay_paths(cache, options, panel, proposer, parent, revised)
    assert not loop._replay_paths(dict(cache, status="REJECTED"), *bindings[0][1:])
    untried = dict(cache["proposal_state"], untried_authorized_patches=1)
    assert not loop._replay_paths(dict(cache, proposal_state=untried), *bindings[0][1:])
    with pytest.raises(ValueError, match="tree file changed"):
        native_evidence(2, options, panel, proposer, parent, revised, support, cache)
    for name, (original, expected) in cache["shards"].items():
        corrupt = tmp_path / f"{name}_tampered.jsonl"
        corrupt.write_bytes(original.read_bytes() + b"\n")
        altered = dict(cache, shards=dict(cache["shards"], **{name: (corrupt, expected)}))
        with pytest.raises(ValueError, match="raw shard digest mismatch"):
            loop._replay_paths(altered, *bindings[0][1:])


def test_causal_anchor_opportunity_approach_and_unactionable_prefix():
    def tick(overlap, **kw):
        receipt = dict(history_ready=True, bound=True, leaf_support_state="ACTIVE", route_status="PASS",
                       snapshot=dict(overlap_bp=overlap, edge_proximity_bp=9300), phase="BASE", j_base=0.,
                       j_imm_full=.5, w_wait_full=.5, emergency_active=False)
        return dict(receipt=dict(receipt, **kw))

    before = [tick(8000), tick(1000, j_imm_full=1., leaf_support_state="GRAY"),
              tick(1500, j_imm_full=1., library_complete=False), tick(7000, j_imm_full=.5 + 1e-9)]
    approach = [*before, tick(6000, w_wait_full=None), tick(4500, j_imm_full=None)]
    assert loop._choose_anchor(before) == 0 and loop.choose_anchor_v2(before) is None
    assert loop.choose_anchor_v2(approach) == 4
    assert loop.choose_anchor_v2([*approach, tick(3500, j_imm_full=.51), tick(1500, j_imm_full=.9)]) == 6
    interrupted = tick(8700, u_selected=fixtures.control(.7), u_base=fixtures.control())
    assert loop.choose_anchor_v2([*before, interrupted, tick(5000, j_imm_full=1.)]) is None


def test_sentinel_panel_keeps_verified_win_and_one_prespecified_benign_pair(monkeypatch):
    panel = object.__new__(loop.DiscoverPanel)
    panel.args = SimpleNamespace(proposal_version="safety_constrained_v1", stasis_cache="none")
    panel.version, panel.emergency_reference, panel.reference = "v2", None, {}
    trials = {}
    step = fixtures.logged_tick("B0")
    motion = matrix.telemetry.reference_motion(dict(decisions=[step] * 157, prehistory_s=3.5, completed=True))
    for rid in ("44", "47", "48", "60"):
        for regime in loop.REGIMES:
            key = rid, regime, "exogenous"
            safe = not (regime == "E" and rid in ("44", "47"))
            base = dict(family_uid="B" if rid in ("47", "48") else rid, safe=safe, motion=motion,
                        contacts=set() if safe else {"cross"})
            panel.reference[key] = {"B0": base}
            trial = dict(base, safe=True, contacts=set()) if rid == "47" else dict(base)
            if rid == "60" and regime == "N":
                # Charge a large but fully observed benign effort.
                trial["motion"] = matrix.telemetry.reference_motion(
                    dict(decisions=[dict(step, receipt=dict(step["receipt"], u_applied=fixtures.control(1.)))] * 157,
                         prehistory_s=3.5, completed=True))
            trials[key] = {loop.ARM: trial}

    def load(*args, anchors, **kwargs):
        anchors.update({key: [dict(receipt=dict(node_path=""))] for key in trials if key[:2] != ("44", "E")})
        return trials

    monkeypatch.setattr(panel, "_load", load)
    monkeypatch.setattr(panel, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(matrix, "_couple", lambda *args: SimpleNamespace(coupled_through_divergence=True))
    _, requests, skipped = panel.evaluate("incumbent", EMPTY_TREE, None, None, collect_anchors=True)
    assert panel.no_actionable_anchors == skipped == ["44/E/exogenous"]
    requested = [r["world_id"] for r in requests]
    assert len(requested) == len(set(requested)) == 6
    assert set(requested) == {"44/N/exogenous", "44/R/exogenous", "47/E/exogenous",
                              "47/N/exogenous", "47/R/exogenous", "60/N/exogenous"}
    assert panel.burden_vectors["60/N/exogenous"]["C_brake"] > .05
    panel.args.proposal_version = "legacy_v0"
    _, requests, skipped = panel.evaluate("incumbent", EMPTY_TREE, None, None, collect_anchors=True)
    assert [r["world_id"] for r in requests] == ["60/N/exogenous"]


def test_proposer_reauthenticates_constrained_evidence_including_sentinel_safety():
    from dataclasses import asdict

    policy = "LIGHT_ZERO_FULL"
    mode = "safety_constrained_v1"
    evidence = []
    for root, regime, target, loss in (("44", "E", 1., 0.), ("47", "E", 0., 0.), ("47", "N", 0., .0038)):
        world = f"{root}/{regime}/exogenous"
        records = []
        for p in loop.bank.continuation_policies("v1"):
            args = (loop.bank.FEASIBLE, loss, True) if p == policy else (loop.bank.INFEASIBLE,)
            records.append(asdict(loop.bank.ContinuationRecord(world, root, 30, "a" * 64, p, *args)))
        evidence.append(dict(world_id=world, group_key=(loop.tree_digest(EMPTY_TREE), ""), snapshot={},
                             partition="discover", regime=regime, library_version="v1", current_loss=target,
                             records=records, incumbent_safe=not target, family_id=root,
                             policy_safe={policy: True}, policy_new_harm={policy: False}))
    assert loop._diagnose_group("", evidence, "v1", return_bundle=True).actionable is None
    bundle = loop._diagnose_group("", evidence, "v1", proposal_mode=mode, return_bundle=True)
    assert bundle.actionable.replacement_policy == policy
    proposer = loop._proposer(SimpleNamespace(rounds=3, proposer_backend="deterministic"))
    result = loop._propose(proposer, EMPTY_TREE, [bundle], evidence, "v1", mode)
    assert result["root"]["leaf"] == loop.bank.continuation_action(policy, "v1")
    evidence[1]["policy_new_harm"][policy] = True
    assert loop._diagnose_group("", evidence, "v1", proposal_mode=mode, return_bundle=True).actionable is None
    with pytest.raises(ValueError, match="unbound residual"):
        loop._propose(proposer, EMPTY_TREE, [bundle], evidence, "v1", mode)


@pytest.mark.parametrize("repair_secondary", [False, True])
def test_staged_search_does_not_admit_inherited_secondary_contact(tmp_path, monkeypatch, repair_secondary):
    manifest = fixtures.design(2)
    roots = matrix._partition_roots(manifest, "discover")[::4]
    tree = dict(EMPTY_TREE, library_version="v2")
    split = dict(tree, root=dict(test=dict(feature="heavy", ge=1), no=tree["root"], yes=tree["root"]))
    args = _discover_args(tmp_path, manifest, tree, "--rounds", "2", "--search-mode", "staged_search_v1")
    args.b0_b5_shard.touch()
    panel = object.__new__(loop.DiscoverPanel)
    panel.out, panel.cost = args.out_dir, 0
    panel.manifest_digest, panel.reference_digest = manifest["sha256"], loop._digest(args.b0_b5_shard)
    panel.seal_digests = dict(B0="0" * 64, B5="5" * 64)
    panel.stack = ("irreversible_legacy", dict(client="0.9.15", server="0.9.15"), {}, "a" * 40)
    panel.execution_options = ("predictive_v1", True)
    panel.b5, panel.noncontact_failures = set(), set()
    panel.last_trials = {}
    empty = extract_contact_profile(_contact_run())
    cross = extract_contact_profile(_contact_run(("cross", 70)))
    wreck = extract_contact_profile(_contact_run(("cross", 70), ("rear", 104)))
    panel.b0 = []
    for root in roots:
        for regime in loop.REGIMES:
            safe = regime != "E" and not (regime == "E_R" and root == roots[1])
            panel.b0.append(loop.tree_promotion.DevEpisodeOutcome(
                f"{root['root_id']}/{regime}/exogenous", root["family_uid"], regime, safe,
                contact_profile=empty if safe else cross))
    panel.keys = {tuple(e.episode_id.split("/")) for e in panel.b0}
    coupled = EpisodeCouplingOutcome(True, True, 53, None, "applied_divergence")
    panel.parent_coupling = panel.emergency_coupling = {e.episode_id: coupled for e in panel.b0}
    incumbent = [replace(e, contact_profile=wreck, protected_harm=True) if not e.safe and e.regime == "E_R"
                 else replace(e, safe=True, contact_profile=empty) if e.regime == "E" and e.root_id == roots[1]["family_uid"]
                 else e for e in panel.b0]
    panel.b0_emg = incumbent
    child = [replace(e, safe=True, contact_profile=empty) if e.regime == "E" else e for e in incumbent]
    rescued = [replace(e, safe=True, protected_harm=False, contact_profile=empty) for e in child]

    def probe(stem, tree, path):
        panel.cost += len(panel.keys)
        return loop._fit_support(tree, [], {}, "v2")

    def evaluate(stem, doc, *args, **kwargs):
        panel.cost += len(panel.keys)
        if stem == "incumbent_1":
            assert doc == split
        panel.policy_digest = ("b" if doc == split else "a") * 64
        return {"incumbent_0": incumbent, "candidate_0": child, "incumbent_1": child,
                "candidate_1": rescued}[stem], [], []

    panel.evaluate, panel.probe = evaluate, probe
    panel.diagnose = lambda *args: ([], [])
    edits = iter((split, tree if repair_secondary else None))
    monkeypatch.setattr(loop, "DiscoverPanel", lambda _: panel)
    monkeypatch.setattr(loop, "_propose", lambda *args: next(edits))
    ledger = loop.run_loop(args)
    first = screen._read(args.out_dir / "round_0.json")
    assert first["status"] == "SEARCH_CANDIDATE" and first["promotion"]["status"] == "REJECTED"
    assert first["promotion"]["failed_gates"] == ["b0_protected_harm"]
    assert first["search_advancement"]["unresolved_b0_secondary_harms"] == ["4/E_R/exogenous"]
    assert not first["search_advancement"]["vs_b0_emg"]["protected_harms"]
    assert first["search_tree"] == split and first["admitted_status"] == "B0_FALLBACK"
    assert first["unresolved_secondary_harm_count"] == 1 and first["admitted_round"] is None
    assert first["admitted_support"] is first["admitted_tree"] is None
    assert screen._read(args.out_dir / "T_1.json") == split
    assert screen._read(args.out_dir / "leaf_support_1.json") == first["search_support"]
    assert first["AULC"] == "-inf" and first["AULC_admitted"] == 0.
    assert first["search_primary_curve"] == [[0, .25], [32, .5]]
    assert first["AULC_search_primary_v1"] == .375
    if repair_secondary:
        assert ledger["admitted_status"] == "ADMITTED_FOR_DEV"
        assert ledger["first_full_admission_budget"] == 56 and ledger["admitted_round"] == 2
        assert ledger["admitted_tree"] == tree and ledger["unresolved_secondary_harm_count"] == 0
        assert screen._admission(args.out_dir, manifest)[1].status == "ADMITTED_FOR_DEV"
    else:
        assert ledger["search_tree"] == split and ledger["search_tree_sha256"] == loop.tree_digest(split)
        assert ledger["admitted_status"] == "B0_FALLBACK" and ledger["first_full_admission_budget"] is None
        assert ledger["AULC_admitted"] == 0. and ledger["unresolved_secondary_harm_count"] == 1
        with pytest.raises(ValueError, match="admission"):
            screen.evaluate_screen(args.out_dir, args.manifest_v2, args.official_xmls, [], [])


@pytest.mark.parametrize("control", ["u_selected", "u_applied"])
def test_support_bank_stops_before_emergency_and_rejects_unexplained_intervention(control):
    panel = object.__new__(loop.DiscoverPanel)
    panel.version = "v2"
    receipt = dict(history_ready=True, bound=True, route_status="PASS", j_base=1., phase="BASE",
                   snapshot=dict(overlap_bp=3900, edge_proximity_bp=8800), occluder_sign=1,
                   emergency_active=False, selected_contract_id=None, owner_leaf=None, trigger_activate=False,
                   u_base=fixtures.control(), u_selected=fixtures.control(), u_applied=fixtures.control())
    obs = fixtures.logged_tick("B0")["observation"]
    decisions = [dict(receipt=dict(receipt), observation=obs) for _ in range(3)]
    decisions[1]["receipt"].update(emergency_active=True, u_applied=fixtures.control(1.))
    row = dict(root=dict(root_id=0, family_uid="corridor"),
               run=dict(config=dict(library_version="v2"), decisions=decisions))
    assert list(panel._bank_observations(row)) == [("0", "corridor", receipt["snapshot"], 1)]
    decisions[0]["receipt"][control] = fixtures.control(.5)
    with pytest.raises(ValueError, match="intervention-free"):
        list(panel._bank_observations(row))


def test_phase_local_probe_without_bank_uses_verified_rollout_and_wait_mode(tmp_path, monkeypatch):
    args = _discover_args(tmp_path, fixtures.design(1), EMPTY_TREE, "--guard-version", "phase_local_support_v1",
                          "--library-version", "v1", "--wait-mode", "policy_wait")
    panel = object.__new__(loop.DiscoverPanel)
    panel.args, panel.out, panel.cost, panel.version = args, args.out_dir, 0, "v1"
    panel.stack, panel.towns = ("irreversible_legacy",), {"0": "Town06"}
    key = ("0", "N", "exogenous")
    panel.keys, panel.reference = {key}, {key: {"B0": {}}}
    commands = []
    monkeypatch.setattr(loop.subprocess, "run", lambda cmd, check: commands.append(cmd))
    monkeypatch.setattr(matrix, "_couple", lambda *args: SimpleNamespace(coupled_through_divergence=True))

    def probe(path, arms, *, tree, samples):
        assert path == args.out_dir / "T_0_probe.jsonl"
        samples.append(loop.tree_guard.LeafGuardSample("0", ("tree",), "", (4500, 8000), "family"))
        return {key: {loop.ARM: {}}}

    monkeypatch.setattr(panel, "_load", probe)
    support = panel.probe("T_0", EMPTY_TREE, args.init_tree_json)
    assert panel.cost == 1 and support["geometry_version"] == "phase-local-support/1"
    assert support["leaves"][""]["n_families"] == 1
    command, = commands
    assert command[command.index("--wait-mode") + 1] == "policy_wait"
    assert "--discover-prior-probe" in command


def test_support_bank_firewall_precedes_any_matrix_read(tmp_path):
    args = _discover_args(tmp_path, fixtures.design(1), EMPTY_TREE,
                          "--support-bank-shard", str(tmp_path / "halos_eval_only" / "bank.jsonl"))
    with pytest.raises(ValueError, match="FIREWALL_VIOLATION"):
        loop.run_loop(args)


def _f10_trial(emergency=100, *, drift=None, length=195, impulse=None):
    cruise, brake = Command(0., 0., 0.), Command(0., 0., 1.)
    base = CommandReceipt.create(cruise, cruise, cruise, cruise, "base", "ACTIVE")
    stop = CommandReceipt.create(cruise, brake, brake, brake, "visible_emergency", "ACTIVE")
    trace = []
    for i in range(length):
        ns = i * 50_000_000
        packet = Packet("speed", ns, ns, ("b" if i == drift else "a") * 64)
        receipt = stop if emergency is not None and i >= emergency else base
        trace.append(TickReceipt(Observation(ns, (packet,)), receipt, "f" * 64))
    run = _contact_run() if impulse is None else _contact_run(("cross", 120))
    if impulse is not None:
        run["collisions"][0]["impulse_norm"] = impulse
    profile = extract_contact_profile(dict(run, decisions=trace))
    return dict(trace=trace, safe=not profile.event_count, contacts=set(profile.all_roles),
                contact_profile=profile, rescue_eligible=bool(profile.event_count),
                decision_rel_frames=tuple(range(length)), applied_rel_frames=tuple(range(1, length + 1)))


@pytest.fixture
def drift_pair():
    base, ref, trial = _f10_trial(None), _f10_trial(), _f10_trial(drift=146, length=194)
    b0, direct = matrix._couple(base, trial.copy()), matrix._couple(ref, trial.copy())
    assert b0.first_divergence_tick == 100
    assert direct == EpisodeCouplingOutcome(False, False, None, 146, "observation_mismatch")
    return base, ref, trial, b0, direct


def test_f10_preserves_traces_and_already_coupled_results(drift_pair):
    base, ref, trial, b0, direct = drift_pair
    assert loop._reconcile_post_emergency_physx_drift(None, None, None, None, b0) == (b0, None)
    ref["contact_profile"] = trial["contact_profile"] = None
    result, audit = loop._reconcile_post_emergency_physx_drift(*drift_pair)
    assert result == EpisodeCouplingOutcome(
        False, False, None, 146, "POST_EMERGENCY_OUTCOME_EQUIVALENT")
    assert audit == dict(b0_divergence_tick=100, raw_failure_tick=146, raw_reason="observation_mismatch",
                         status=result.reason, grants_admission_or_certification_authority=False,
                         ref_contacts=dict(all_roles=[]), trial_contacts=dict(all_roles=[]),
                         safe=True, ref_len=195, trial_len=194)
    assert matrix._couple(ref, trial.copy()) == direct
    assert matrix._couple(base, ref.copy()) == b0
    trial["contacts"] = {"rear"}
    assert loop._reconcile_post_emergency_physx_drift(*drift_pair) == (direct, None)


@pytest.mark.parametrize("tick,reason", [(99, "observation_mismatch"), (100, "observation_mismatch"),
                                         (194, "unmatched_end"), (195, "outcome_mismatch")])
def test_f10_requires_a_strictly_later_observation_mismatch(drift_pair, tick, reason):
    direct = EpisodeCouplingOutcome(False, False, None, tick, reason)
    assert loop._reconcile_post_emergency_physx_drift(*drift_pair[:4], direct) == (direct, None)


@pytest.mark.parametrize("side", ["ref", "trial"])
@pytest.mark.parametrize("fault", ["uncoupled", "no_divergence", "missing_trace", "short_trace",
                                   "base_at_emergency", "tree_before", "tree_after"])
def test_f10_requires_two_complete_emergency_only_traces(drift_pair, side, fault):
    base, ref, trial, b0, direct = drift_pair
    row = ref if side == "ref" else trial
    trace = row["trace"]
    if fault == "uncoupled":
        trace[99] = _f10_trial(drift=99)["trace"][99]
    elif fault == "no_divergence":
        row["trace"] = base["trace"]
        row["decision_rel_frames"] = base["decision_rel_frames"]
        row["applied_rel_frames"] = base["applied_rel_frames"]
    elif fault == "missing_trace":
        del row["trace"]
    elif fault == "short_trace":
        row["trace"] = trace[:100]
    else:
        tick = {"base_at_emergency": 100, "tree_before": 56, "tree_after": -1}[fault]
        reason = "base" if tick == 100 else "tree_override"
        trace[tick] = replace(trace[tick], receipt=replace(trace[tick].receipt, arbitration_reason=reason))
    if side == "trial" and fault in ("uncoupled", "no_divergence"):
        b0 = matrix._couple(base, trial.copy())
    assert loop._reconcile_post_emergency_physx_drift(base, ref, trial, b0, direct) == (direct, None)


def test_f10_requires_matching_independent_b0_divergence_ticks(drift_pair):
    base, _, trial, b0, direct = drift_pair
    ref = _f10_trial(99)
    assert matrix._couple(base, ref.copy()).first_divergence_tick == 99
    assert loop._reconcile_post_emergency_physx_drift(base, ref, trial, b0, direct) == (direct, None)


def test_f10_native_b0_failure_vetoes_even_two_successful_direct_pairs(monkeypatch):
    key = ("0", "E_R", "exogenous")
    base = dict(_f10_trial(None), family_uid="family")
    trial = _f10_trial(drift=99)
    ref = _f10_trial(56)
    panel = object.__new__(loop.DiscoverPanel)
    panel.reference = {key: {"B0": base}}
    panel.emergency_reference = {key: {"B0_emg": ref}}
    trials = {key: {loop.ARM: trial}}
    monkeypatch.setattr(panel, "_load", lambda *args, **kwargs: trials)
    with pytest.raises(ValueError, match="uncoupled Discover probe"):
        panel._verify_probe(trials)
    outcomes, _, _ = panel.evaluate("candidate", None, None, None, replay_shard="candidate.jsonl",
                                    parent_trials={key: ref})
    assert not outcomes[0].verified
    for pairs in (panel.parent_coupling, panel.emergency_coupling):
        assert pairs[loop._name(key)].first_divergence_tick == 56
    assert panel.post_emergency_physx_drift == {"parent_coupling": {}, "emergency_coupling": {}}
    assert matrix._couple(base, trial.copy()).coupling_failure_tick == 99


@pytest.mark.parametrize("field,value", [
    ("all_roles", ["rear"]), ("primary_roles", ["rear"]), ("first_tick", 121),
    ("first_tick_by_role", [["cross", 121]]), ("event_count", 2), ("window_roles", []),
    ("safe", True), ("safe", None), ("contact_profile", None), ("contact_profile", {}),
])
def test_f10_requires_identical_contact_semantics(field, value):
    base = _f10_trial(None)
    ref, trial = _f10_trial(impulse=3.), _f10_trial(drift=151, impulse=3.0000001, length=194)
    trial["contact_profile"] = trial["contact_profile"].to_dict()
    b0, direct = matrix._couple(base, trial.copy()), matrix._couple(ref, trial.copy())
    assert loop._reconcile_post_emergency_physx_drift(base, ref, trial, b0, direct)[1]["safe"] is False
    target = trial if field in trial else trial["contact_profile"]
    target[field] = value
    assert loop._reconcile_post_emergency_physx_drift(base, ref, trial, b0, direct) == (direct, None)


@pytest.mark.parametrize("regime", ["N", "R"])
def test_f10_benign_burden_limit_is_inclusive_and_symmetric(drift_pair, monkeypatch, regime):
    _, ref, trial, _, direct = drift_pair
    monkeypatch.setattr(loop, "_burden", lambda base, motion: motion)
    ref["motion"], trial["motion"] = 0., 1e-4
    assert loop._reconcile_post_emergency_physx_drift(*drift_pair, regime=regime)[1] is not None
    for left, right in ((0., .000101), (.000101, 0.), (0., float("nan"))):
        ref["motion"], trial["motion"] = left, right
        assert loop._reconcile_post_emergency_physx_drift(*drift_pair, regime=regime) == (direct, None)


@pytest.mark.parametrize("propose", [False, True])
def test_f10_round_audits_and_engineering_replay(tmp_path, monkeypatch, propose):
    manifest = fixtures.design(1)
    tree = dict(EMPTY_TREE, library_version="v2")
    split = dict(tree, root=dict(test=dict(feature="heavy", ge=1), no=tree["root"], yes=tree["root"]))
    args = _discover_args(tmp_path, manifest, tree, "--dry-run-replay", "--roots", "0", "--rounds", "2",
                          "--search-mode", "staged_search_v1", "--b0-emg-shard", str(tmp_path / "emg.jsonl"))
    args.b0_b5_shard.touch()
    args.b0_emg_shard.touch()
    benign = _f10_trial(None)
    benign["motion"] = matrix.telemetry.reference_motion(
        dict(decisions=[fixtures.logged_tick("B0")] * 195, prehistory_s=3.5, completed=True))
    native = dict(N=benign, R=benign, E=_f10_trial(None, impulse=1.), E_R=_f10_trial(None, impulse=2.))
    emergency = dict(native, E_R=_f10_trial(impulse=3.))
    incumbent = dict(native, E_R=_f10_trial(drift=146, impulse=3.0000001))
    candidate = dict(native, E=_f10_trial(56), E_R=_f10_trial(drift=151, length=194, impulse=3.0000002))
    # The next incumbent has no late mismatch. Its audit must start empty.
    rows = dict(emg=emergency, incumbent_0=incumbent, candidate_0=candidate,
                incumbent_1=dict(emergency, E=candidate["E"]) if propose else emergency)

    def load(panel, path, arms, **kwargs):
        panel.stack = ("irreversible_legacy", dict(client="0.9.15", server="0.9.15"), {}, "a" * 40)
        panel.execution_options = ("predictive_v1", True)
        panel.seal_digests = dict(B0="0" * 64, B5="5" * 64, B0_emg="e" * 64)
        panel.policy_digest = loop.tree_digest(kwargs["tree"]) if "tree" in kwargs else None
        trials = {}
        for key in sorted(panel.keys):
            family = panel.roots[key[0]]["family_uid"]
            if path == args.b0_b5_shard:
                base = dict(native[key[1]], family_uid=family)
                trials[key] = dict(B0=base, B5=dict(base, coupling=matrix._couple(base, base.copy())))
            else:
                arm, = arms
                trials[key] = {arm: dict(rows.get(path.stem, native)[key[1]], family_uid=family)}
        return trials

    edits = iter((split if propose else None, None))
    monkeypatch.setattr(loop.DiscoverPanel, "_load", load)
    monkeypatch.setattr(loop, "_propose", lambda *args: next(edits))
    ledger = loop.run_loop(args)
    first, second = screen._discover_rounds(args.out_dir, ledger)
    world = "0/E_R/exogenous"
    contacts = dict(first_tick=120, first_tick_by_role=[["cross", 120]], primary_roles=["cross"], event_count=1)
    raw = dict(b0_divergence_tick=100, raw_failure_tick=146, raw_reason="observation_mismatch",
               status="POST_EMERGENCY_OUTCOME_EQUIVALENT", grants_admission_or_certification_authority=False,
               ref_contacts=contacts, trial_contacts=contacts,
               safe=False, ref_len=195, trial_len=195)
    assert first["incumbent_post_emergency_physx_drift"] == {
        "parent_coupling": {}, "emergency_coupling": {world: raw}}
    assert [e["episode_id"] for e in first["incumbent_b0_emg"] if not e["verified"]] == [world]
    assert first["t0_qualification"]["status"] == "REJECTED"
    assert "unverified_emergency_pair" in first["t0_qualification"]["failed_gates"]
    assert second["incumbent_post_emergency_physx_drift"] == {"parent_coupling": {}, "emergency_coupling": {}}
    assert "post_emergency_physx_drift" not in second
    if propose:
        for label, tick in (("parent_coupling", 146), ("emergency_coupling", 151)):
            assert first[label][world] == dict(
                coupled_through_divergence=False, diverged=False, first_divergence_tick=None,
                coupling_failure_tick=tick, reason=raw["status"])
        assert first["post_emergency_physx_drift"] == {
            "parent_coupling": {world: dict(raw, trial_len=194)},
            "emergency_coupling": {world: dict(raw, raw_failure_tick=151, trial_len=194)}}
        for rows in (first["candidate"], first["b0_emg"]):
            assert [e["episode_id"] for e in rows if not e["verified"]] == [world]
        assert "incomplete_panel" in first["search_advancement"]["failed_gates"]
        assert first["status"] == "REJECTED"
    else:
        assert "post_emergency_physx_drift" not in first
    assert ledger["admitted_status"] == "B0_FALLBACK"
    with pytest.raises(ValueError, match="no seal-bound Discover admission"):
        screen._admission(args.out_dir, manifest)
    assert screen._verified_admitted_curve(args.out_dir, ledger)[0] == ledger["admitted_curve"]
