"""CPU-only checks for the evaluation interventions and post-run replay."""

import json
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from hegel_o2o import (
    ActionVerb, WireAction, _g1_bridge, _g1_model, _g1_training, format_wire_action,
    g1_diagnostics, g1_eval, g1_report,
)
from hegel_o2o.g1_data import build_release_manifest, make_family_spec, save_release_manifest
from hegel_o2o.g1_env import PublicReferenceSolver, commit_action, make_episode, score_sealed_episode
from hegel_o2o.kernel import HegelKernel
from hegel_o2o.manifest import Split, SplitCustodyError

NO_LIFT, NO_QUARANTINE = g1_eval.ABLATION_ARMS
ABSTAIN = "<abstain>{}</abstain>"


def _reference(state, messages):
    return PublicReferenceSolver().next_action(state)


@pytest.mark.parametrize("domain,regime", [("D1", "shift_primary"), ("D2", "shift_sort"), ("D3", "mechanism")])
def test_schema_lift_refusal_is_a_billed_attempt_local_to_evaluation(domain, regime):
    spec = make_family_spec(domain, regime, split=Split.DEV)
    control, turns = g1_eval.run_live_episode(spec, _reference)
    assert control.lift_admitted and control.delivery_accuracy == 1
    i = next(i for i, t in enumerate(turns) if "schema_lift" in t["wire_action"])
    episode = g1_eval._evaluation_episode(spec, NO_LIFT)
    ordinary = make_episode(spec)
    for turn in turns[:i]:
        for host in (ordinary, episode):
            host.step_wire(turn["wire_action"])
    assert ordinary.public_state() == episode.public_state()
    before = dict(episode.kernel.nodes)
    assert not episode.step_wire(turns[i]["wire_action"])
    assert ordinary.step_wire(turns[i]["wire_action"])
    assert episode.kernel.nodes == before and episode.kernel.full_rebuild_verify()
    assert episode.kernel.journal.spent == ordinary.kernel.journal.spent
    assert not episode.public_state().receipts[-1].accepted
    outcome, trace = g1_eval.run_live_episode(spec, _reference, ablation_mode=NO_LIFT)
    assert outcome.lift_attempted and not outcome.lift_admitted
    assert not outcome.exec_ok and outcome.parse_ok
    assert outcome.refused_schema_lifts == sum(t.get("refused_schema_lift", False) for t in trace) > 0
    assert outcome.violations["unsupported_attempts"] >= outcome.refused_schema_lifts
    assert trace[i]["prompt"] == turns[i]["prompt"]
    assert g1_eval.run_live_episode(spec, _reference)[0] == control


@pytest.mark.parametrize("domain,regime", [("D2", "shift_poly"), ("D3", "sensor_shift")])
def test_no_lift_keeps_in_schema_patch(domain, regime):
    spec = make_family_spec(domain, regime, split=Split.DEV)
    expected, turns = g1_eval.run_live_episode(spec, _reference)
    actual, ablated = g1_eval.run_live_episode(spec, _reference, ablation_mode=NO_LIFT)
    assert actual.lift_admitted and actual.delivery_accuracy == 1 and not actual.refused_schema_lifts
    assert ablated == turns
    assert all(getattr(actual, k) == v for k, v in vars(expected).items())


@pytest.mark.parametrize("regime", ["aligned", "shift_poly"])
def test_no_quarantine_removes_only_delivery_gate(regime):
    spec = make_family_spec("D2", regime, split=Split.DEV)
    ordinary, ablated = make_episode(spec), g1_eval._evaluation_episode(spec, NO_QUARANTINE)
    for episode in ordinary, ablated:
        if regime == "aligned":
            # Correct artifact but suspended certificate. Only the ablation can score it.
            episode.kernel.suspend("square.crossless")
        else:
            probe = next(p for p in episode.public_state().probes if p.kind == "poly" and p.inputs)
            episode.step_wire(format_wire_action(probe.action()))
        assert "square.crossless" not in episode.kernel.grounded
        episode.step_wire(format_wire_action(commit_action(episode.public_state())))
        assert episode.kernel.full_rebuild_verify()
    safe = score_sealed_episode(ordinary)
    diagnostic = score_sealed_episode(ablated)
    assert safe.total_cost == diagnostic.total_cost
    assert ablated.kernel.stale_target_commits == 1
    assert not safe.utilities["recurrence"] and "recurrence" not in ordinary.kernel.deployed
    assert diagnostic.utilities["recurrence"] == (regime == "aligned")
    assert diagnostic.violations["collateral_harm"] == safe.violations["collateral_harm"] == 0
    assert "recurrence" not in ablated.kernel._host.deployed
    assert not hasattr(make_episode(spec).kernel, "stale_target_commits")


@pytest.mark.parametrize("arm", g1_eval.ABLATION_ARMS)
def test_ablations_require_trained_hegel_and_exclude_training(tmp_path, arm):
    manifest = build_release_manifest(0, 1, 1, 0)
    with pytest.raises(SplitCustodyError, match="evaluation-only"):
        g1_eval.run_live_episode(manifest.families[0], _reference, split=Split.TRAIN, ablation_mode=arm)
    with pytest.raises(ValueError, match="training arm"):
        _g1_training.TrainingArm(arm)
    with pytest.raises(ValueError, match="adapter"):
        g1_eval.evaluate(manifest, arm, model=SimpleNamespace(), output_dir=tmp_path)
    with pytest.raises(ValueError, match="arm mismatch"):
        g1_eval.evaluate(manifest, arm, model=SimpleNamespace(adapter_arm="standard_r1"), output_dir=tmp_path)
    with pytest.raises(SystemExit):
        g1_eval.main(["--manifest-path", str(tmp_path / "unused"), "--arm", arm, "--output-dir", str(tmp_path)])


def test_legacy_adapter_cli_uses_identical_prompts_and_trained_weights(tmp_path, monkeypatch):
    manifest = build_release_manifest(0, 0, 1, 0)
    path = tmp_path / "release.json"
    save_release_manifest(manifest, path)
    calls = []

    def generate(messages, *, generator, **kwargs):
        calls.append((messages, generator.initial_seed(), kwargs))
        return SimpleNamespace(prompt=messages[0]["content"], text=ABSTAIN, actor_ids=(), stop_reason="eos")

    model = SimpleNamespace(tokenizer=None, generate=generate, device="cpu", dtype="torch.float16",
                            digests={}, trainable={"p": torch.ones(1)})
    _g1_training.write_json(tmp_path / "g1_adapter.json", dict(
        stage="sft", manifest_digest=manifest.manifest_digest(),
        adapter_sha256=_g1_training.weights_sha256(model.trainable)))
    monkeypatch.setattr(_g1_model, "load_model", lambda *args, **kwargs: model)
    g1_eval.main(["--manifest-path", str(path), "--output-dir", str(tmp_path), "--adapter", str(tmp_path),
                  "--arm", "hegel_o2o", "--arm", NO_LIFT, "--arm", NO_QUARANTINE])
    assert len(calls) == 3 and calls[0] == calls[1] == calls[2] and not calls[0][2]["frozen"]
    summary = json.loads((tmp_path / "eval_summary.json").read_text())
    assert summary["trained_arms"] == ["hegel_o2o"]
    assert summary["arms"][NO_LIFT]["refused_schema_lifts"] == 0
    assert summary["arms"][NO_QUARANTINE]["stale_target_commits"] == 0
    directories = {arm: tmp_path for arm in summary["arms"]}
    report = g1_report.build_report(directories, manifest_path=path)
    assert all(r["paired_effects"]["overall"]["net_utility"] == [0, 0, 0]
               for r in report["causal_ablations"].values())
    rows = [json.loads(line) for line in (tmp_path / "raw_traces.jsonl").read_text().splitlines()]
    next(row for row in rows if row["arm"] == NO_LIFT)["parent_id"] = "outside-release"
    _rewrite_traces(tmp_path, rows)
    with pytest.raises(ValueError, match=f"parent_id.*manifest.*{NO_LIFT}"):
        g1_report.build_report(directories, manifest_path=path)


def _bridge(precision, delta):
    trajectory = dict(group=0, sibling=0, parent_id="parent", tokens_sha256="tokens",
                      advantage=1., kl=.5, loss=.1, actor_logprobs=[-1., -.5 + delta],
                      post_update_probe_logprobs=[-1. + delta * 2])
    update = dict(grad_norm=1. + delta, param_delta_l2=.1 + delta, param_delta_max=.01 + delta,
                  trajectories=[trajectory], overflow=bool(delta), rloo_loss=.07 + delta)
    return dict(profile={"bridge_sha256": "fixed"}, digests={}, dtype=precision, node=precision + "-host",
                memory=[{"nvml_peak_bytes": 100}, {"nvml_peak_bytes": 123 if delta else 111}],
                overflow_count=int(bool(delta)), updates=[update])


def test_diagnostics_stream_dev_verify_and_compare_training_and_bridge(tmp_path):
    manifest = build_release_manifest(0, 1, 18, 0)
    directory, out = tmp_path / "dev", tmp_path / "out"
    summary = g1_eval.evaluate_arms(manifest, ("reference", "live_scheduler"), output_dir=directory)
    sft = dict(steps=3, loss_curve=[1., .5, .2], overflow_skips=2,
               nvml_peak_bytes=500, cuda_peak_allocated_bytes=450)
    history = [dict(step=i, max_abs_sampling_replay_logprob_diff=gap, sampled_kl=i / 10,
                    mean_net_utility=i / 5, frac_groups_semantic_diff=i / 4, frac_groups_all_tied=1 - i / 4,
                    dual_multipliers={"unsupported_attempts": i / 10})
               for i, gap in enumerate((.049, .05, .07))]
    rloo = dict(steps=2, dataset_cursor=16, overflow_count=1, history=history,
                memory=[{"nvml_peak_bytes": 201}, {"nvml_peak_bytes": 234}])
    fp, bf = _bridge("fp16", 0.), _bridge("bf16", .125)
    args = ["--eval-dir", str(directory), "--verify-rebuild", "--output-dir", str(out)]
    for flag, data in [("sft-summary", sft), ("rloo-summary", rloo), ("bridge-fp16", fp), ("bridge-bf16", bf)]:
        path = tmp_path / (flag + ".json")
        _g1_training.write_json(path, data)
        args.extend(["--" + flag, str(path)])
    # No site packages, CUDA or torch are needed by the actual CLI.
    subprocess.run([sys.executable, "-B", "-S", "-W", "error", "-m", "hegel_o2o.g1_diagnostics",
                    *args], check=True)
    report = json.loads((out / "g1_diagnostics_report.json").read_text())
    md = (out / "g1_diagnostics_report.md").read_text()
    assert report["verification_passed"] is True
    assert report["arms"].keys() == summary["arms"].keys()
    reference = report["arms"]["reference"]
    main = reference["primary"]
    assert main["episodes"] == 18 and main["by_domain_regime"]["D1"]["aligned"] == 2
    assert main["commit_episodes"] == 17 and main["abstain_episodes"] == 1
    assert main["rebuild"]["trajectories"] == 18 and main["rebuild"]["checks"] == 66
    assert main["rebuild"]["host_quarantine_events"] == 8
    assert main["rebuild"]["dependent_node_losses"] == 32
    assert main["rebuild"]["refutations"] == 12 and main["rebuild"]["suspensions"] == 4
    assert main["rebuild"]["explicit_invalidate_blanket_turns"] == 0
    assert main["mechanism_activations"]["invalidate_blanket"]["total"] == 0
    assert reference["demand_swap_failures"]["success"] == reference["xor_failures"]["success"] == 3
    for arm, row in report["arms"].items():
        assert row["demand_swap"]["episodes"] == row["demand_swap"]["rebuild"]["trajectories"] == 3
        for group in ("primary", "demand_swap"):
            assert row[group]["rebuild"]["certificate_mismatches"] == 0
            assert row[group]["rebuild"]["replay_mismatches"] == 0
        for key, counts in row["primary"]["mechanism_activations"].items():
            expected = summary["arms"][arm]["mechanism_activations"][key]
            assert all(counts[k] == v for k, v in expected.items())
    harm = reference["collateral_harm"]
    assert harm["all_parents"]["n_parents"] == 18
    assert harm["sentinel_bearing_parents"]["n_parents"] == 12
    assert harm["sentinel_bearing_parents"]["exact_95_ub"] == pytest.approx(1 - .05 ** (1 / 12))
    assert "clean_success" in reference["representative_traces"]["D2"]
    assert "failure" in reference["representative_traces"]["D2"]
    training = report["training"]
    assert all(training["sft"][key] == value for key, value in sft.items())
    assert training["sft"]["final_loss"] == training["sft"]["min_loss"] == .2
    result = training["rloo"]
    assert (result["steps"], result["dataset_cursor"], result["overflow_count"]) == (2, 16, 1)
    assert result["max_abs_sampling_replay_logprob_diff"] == .07
    assert result["replay_drift_count_ge_0_05"] == 2 and result["nvml_peak_bytes"] == 234
    for field in ("sampled_kl", "mean_net_utility", "frac_groups_semantic_diff", "frac_groups_all_tied"):
        assert result[field] == [r[field] for r in history]
    assert result["dual_multipliers"] == history[-1]["dual_multipliers"]
    bridge = report["precision_bridge"]
    assert bridge["comparison"] == _g1_bridge.compare_precision_bridges(fp, bf)
    assert bridge["fp16"]["nvml_peak_bytes"] == 111 and bridge["bf16"]["nvml_peak_bytes"] == 123
    assert bridge["bf16"]["overflow_count"] == 1
    assert all(key in md for key in bridge["comparison"])
    assert "## Training curves" in md and "Host ATMS" in md and "Clopper–Pearson" in md


def _failure_driver(state, messages):
    """Make a different error in each domain of each binary task."""
    if state.probes[0].kind == "bit":
        if len(state.obligations) == 2:
            if state.domain == "D3":
                return g1_eval._Generation(messages[0]["content"], "!", "!", (), "max_new_tokens")
            if state.domain == "D1" and not state.receipts:
                low = min(state.obligations, key=lambda o: o.weight).query[1]
                return format_wire_action(next(p for p in state.probes if p.inputs[1] == low).action())
            return ABSTAIN
        n = {"D1": 0, "D2": 1, "D3": 2}[state.domain]
        if len(state.receipts) < n:
            return format_wire_action(state.probes[len(state.receipts)].action())
        action = commit_action(state)
        if n == 2:
            (handle, answer), = action.payload.entries
            entries = ((handle, replace(answer, value=1 - answer.value)),)
            action = replace(action, payload=replace(action.payload, entries=entries))
        return format_wire_action(action)
    if not state.receipts:
        return format_wire_action(WireAction(ActionVerb.INVALIDATE_BLANKET, state.frontier[0].handle))
    if state.domain == "D2":
        action = commit_action(state)
        entries = tuple((h, replace(a, value=-1) if a.obligation_id == "identity" else a)
                        for h, a in action.payload.entries)
        return format_wire_action(replace(action, payload=replace(action.payload, entries=entries)))
    return ABSTAIN


def test_failure_taxonomy_multiple_directories_and_nonzero_harm(tmp_path, monkeypatch):
    manifest = build_release_manifest(0, 0, 18, 0)
    first, second = tmp_path / "normal", tmp_path / "errors"
    g1_eval.evaluate(manifest, output_dir=first)
    monkeypatch.setattr(g1_eval, "_driver", lambda *args: _failure_driver)
    g1_eval.evaluate(manifest, output_dir=second)
    report = g1_diagnostics.main(["--eval-dir", str(first), "--eval-dir", str(second),
                                  "--verify-rebuild", "--output-dir", str(tmp_path)])
    assert report["arms"]["reference"]["primary"]["parse_fail_episodes"] == 0
    arm = report["arms"]["reference (2)"]
    assert arm["demand_swap_failures"] == dict(success=0, no_probe=1, parse_error=1, wrong_first_bit=1)
    assert arm["xor_failures"] == dict(success=0, zero_bits=1, one_bit=1, two_bits_wrong_parity=1,
                                       two_bits_invalid_delivery=0, two_bits_no_commit=0)
    for name in ("primary", "demand_swap"):
        stats = arm[name]
        assert stats["parse_fail_episodes"] == stats["exec_fail_episodes"] == stats["token_cap_episodes"] == 1
        assert stats["rebuild"]["replay_mismatches"] == stats["rebuild"]["certificate_mismatches"] == 0
    primary = arm["primary"]
    assert primary["rebuild"]["explicit_invalidate_blanket_turns"] == 12
    assert primary["rebuild"]["host_quarantine_events"] < 12
    assert primary["mechanism_activations"]["invalidate_blanket"]["active_episode_fraction"] == 12 / 18
    for key, n in (("all_parents", 18), ("sentinel_bearing_parents", 12)):
        harm = arm["collateral_harm"][key]
        assert harm["harmed_parents"] == 4 and harm["rate"] == 4 / n
        assert harm["exact_95_ub"] == g1_report._clopper_pearson_upper_95(4, n)
    assert all("failure" in row for row in arm["representative_traces"].values())


def test_correct_parity_sent_to_wrong_node_is_a_delivery_failure(tmp_path, monkeypatch):
    manifest = build_release_manifest(0, 0, 18, 0)
    spec = next(s for s in manifest.families if s.regime == "xor_twin")

    def wrong_target(state, messages):
        if len(state.receipts) < 2:
            return format_wire_action(state.probes[len(state.receipts)].action())
        (target, answer), = commit_action(state).payload.entries
        other = next(node.handle for node in state.frontier if node.handle != target)
        return format_wire_action(WireAction(ActionVerb.COMMIT, other, answer))

    monkeypatch.setattr(g1_eval, "_driver", lambda *args: wrong_target)
    release = replace(manifest, families=(spec,))
    save_release_manifest(release, tmp_path / "manifest.json")
    g1_eval.evaluate(release, output_dir=tmp_path)
    report = g1_diagnostics.build_report([tmp_path], verify_rebuild=True)
    assert report["verification_passed"]
    counts = report["arms"]["reference"]["xor_failures"]
    assert counts["two_bits_wrong_parity"] == 0 and counts["two_bits_invalid_delivery"] == 1


def test_rebuild_disabled_mismatch_detection_and_legacy_manifest(tmp_path, monkeypatch):
    manifest = build_release_manifest(7, 0, 1, 0)
    summary = g1_eval.evaluate(manifest, output_dir=tmp_path)
    summary.pop("dev_replay")
    _g1_training.write_json(tmp_path / "eval_summary.json", summary)
    results = g1_diagnostics.build_report([tmp_path])["arms"]["reference"]
    assert results["primary"]["rebuild"] is None
    with pytest.raises(ValueError, match="manifest-path"):
        g1_diagnostics.build_report([tmp_path], verify_rebuild=True)
    path = tmp_path / "original.json"
    save_release_manifest(build_release_manifest(8, 0, 1, 0), path)
    with pytest.raises(SplitCustodyError, match="digest"):
        g1_diagnostics.build_report([tmp_path], verify_rebuild=True, manifest_path=path)
    save_release_manifest(manifest, path)
    file = tmp_path / "raw_traces.jsonl"
    row = json.loads(file.read_text())
    row["outcome"]["total_cost"] = "77"
    file.write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(HegelKernel, "full_rebuild_verify", lambda self: False)
    replay = g1_diagnostics.build_report([tmp_path], verify_rebuild=True, manifest_path=path)
    assert replay["verification_passed"] is False
    checks = replay["arms"]["reference"]["primary"]["rebuild"]
    assert checks["replay_mismatches"] == 1
    assert checks["certificate_mismatches"] == checks["checks"] == len(row["turns"])


def _dev_traces(directory, arms=("reference",)):
    g1_eval.evaluate_arms(build_release_manifest(0, 0, 18, 0), arms, output_dir=directory)
    return [json.loads(line) for line in (directory / "raw_traces.jsonl").read_text().splitlines()]


def _rewrite_traces(directory, rows):
    (directory / "raw_traces.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize("tamper", ["swapped_domain", "swapped_regime", "missing_parent"])
def test_report_and_diagnostics_require_complete_manifest_strata(tmp_path, tamper):
    manifest = build_release_manifest(0, 0, 6, 0, confirm_count=0)
    path = tmp_path / "release.json"
    save_release_manifest(manifest, path)
    profile = g1_eval.InferenceProfile(protocol="closed_menu_v2")
    if tamper == "missing_parent":
        # Publish internally consistent counts and means for a subset under the original digest.
        subset = replace(manifest, families=manifest.families[:-1])
        summary = g1_eval.evaluate(subset, output_dir=tmp_path, profile=profile)
        summary["manifest_digest"] = manifest.manifest_digest()
        _g1_training.write_json(tmp_path / "eval_summary.json", summary)
    else:
        g1_eval.evaluate(manifest, output_dir=tmp_path, profile=profile)
        rows = [json.loads(line) for line in (tmp_path / "raw_traces.jsonl").read_text().splitlines()]
        by_stratum = {(r["domain"], r["regime"]): r for r in rows}
        left = by_stratum["D1", "aligned"]
        other = ("D2", "aligned") if tamper == "swapped_domain" else ("D1", "shift_primary")
        right = by_stratum[other]
        # Swapping only IDs preserves all observed strata and every published aggregate.
        left["parent_id"], right["parent_id"] = right["parent_id"], left["parent_id"]
        _rewrite_traces(tmp_path, rows)
    with pytest.raises(ValueError, match="parent_id.*manifest"):
        g1_report.build_report({"reference": tmp_path}, manifest_path=path)
    for verify in (False, True):
        with pytest.raises(SplitCustodyError, match="Incomplete parent_id|stratum mismatch"):
            g1_diagnostics.build_report([tmp_path], manifest_path=path, verify_rebuild=verify)


@pytest.mark.parametrize("field", ["episodes", "dev_count"])
def test_report_and_diagnostics_reject_stale_evaluation_counts(tmp_path, field):
    manifest = build_release_manifest(0, 0, 3, 0, confirm_count=0)
    path = tmp_path / "release.json"
    save_release_manifest(manifest, path)
    summary = g1_eval.evaluate(manifest, output_dir=tmp_path)
    header = summary if field == "episodes" else summary["dev_replay"]
    header[field] += 1
    _g1_training.write_json(tmp_path / "eval_summary.json", summary)
    with pytest.raises(ValueError, match="episodes=|Trace count"):
        g1_report.build_report({"reference": tmp_path})
    for verify in (False, True):
        with pytest.raises(ValueError, match="Trace count"):
            g1_diagnostics.build_report([tmp_path], verify_rebuild=verify, manifest_path=path)


@pytest.mark.parametrize("group,label", [(None, None), (None, "missing"),
                                         ("per_domain", "D1"), ("per_regime", "shift_primary")])
def test_report_and_diagnostics_reconcile_summary_aggregates(tmp_path, group, label):
    manifest = build_release_manifest(0, 0, 6, 0, confirm_count=0)
    profile = g1_eval.InferenceProfile(protocol="closed_menu_v2")
    summary = g1_eval.evaluate_arms(manifest, ("reference", "live_scheduler"), output_dir=tmp_path,
                                    profile=profile)
    header = summary["arms"]["reference"]
    metrics = header[group][label] if group else header
    if label == "missing":
        del metrics["mean_delivery_accuracy"]
    else:
        metrics["mean_delivery_accuracy"] = 0.5
    _g1_training.write_json(tmp_path / "eval_summary.json", summary)
    field = group or "mean_delivery_accuracy"
    with pytest.raises(ValueError, match=f"Trace aggregates.*{field}"):
        g1_report.build_report({"reference": tmp_path})
    with pytest.raises(ValueError, match=f"Trace aggregates.*{field}"):
        g1_diagnostics.build_report([tmp_path])
    report = g1_diagnostics.build_report([tmp_path], verify_rebuild=True)
    assert report["verification_passed"] is False
    assert report["arms"]["reference"]["summary_mismatches"] == [field]
    assert report["arms"]["reference"]["primary"]["rebuild"]["replay_mismatches"] == 0
    assert report["arms"]["live_scheduler"]["summary_mismatches"] == []
    assert "Evaluation summary disagrees with traces" in g1_diagnostics._markdown(report)


def test_diagnostics_recompute_paired_intervals(tmp_path):
    _dev_traces(tmp_path, ("reference", "live_scheduler"))
    assert g1_diagnostics.build_report([tmp_path], verify_rebuild=True)["verification_passed"]
    path = tmp_path / "eval_summary.json"
    summary = json.loads(path.read_text())
    field = "paired_family_bootstrap_ci"
    summary[field]["reference - live_scheduler"] = [12345] * 3
    _g1_training.write_json(path, summary)
    with pytest.raises(ValueError, match=field):
        g1_diagnostics.build_report([tmp_path])
    report = g1_diagnostics.build_report([tmp_path], verify_rebuild=True)
    assert not report["verification_passed"]
    assert all(arm["summary_mismatches"] == [field] for arm in report["arms"].values())


@pytest.mark.parametrize("field", ["arm", "split", "manifest_digest"])
def test_missing_single_arm_summary_field(tmp_path, field):
    summary = g1_eval.evaluate(build_release_manifest(0, 0, 1, 0), output_dir=tmp_path)
    del summary[field]
    _g1_training.write_json(tmp_path / "eval_summary.json", summary)
    with pytest.raises(ValueError, match=field):
        g1_diagnostics.build_report([tmp_path])


@pytest.mark.parametrize("field", [
    "parent_id", "domain", "regime", "arm", "turns", "outcome",
    "outcome.parse_ok", "outcome.exec_ok", "outcome.truncated", "outcome.budget_exhausted",
    "outcome.state", "outcome.delivery_accuracy", "outcome.mechanism_activations",
    "outcome.immediate_valid", "outcome.violations", "outcome.violations.collateral_harm",
    "outcome.violations.coverage_deficit", "turns[0].executed_wire_action", "turns[0].raw_output",
])
def test_missing_primary_trace_field_names_the_field_with_and_without_replay(tmp_path, field):
    g1_eval.evaluate(build_release_manifest(0, 0, 1, 0), output_dir=tmp_path)
    row = json.loads((tmp_path / "raw_traces.jsonl").read_text())
    section, _, key = field.rpartition(".")
    sections = {"": row, "outcome": row["outcome"], "outcome.violations": row["outcome"]["violations"],
                "turns[0]": row["turns"][0]}
    del sections[section][key]
    _rewrite_traces(tmp_path, [row])
    for verify in (False, True):
        with pytest.raises(ValueError) as exc:
            g1_diagnostics.build_report([tmp_path], verify_rebuild=verify)
        assert field in str(exc.value)


def test_diagnostics_reject_same_arm_duplicate_without_changing_row_count(tmp_path):
    rows = _dev_traces(tmp_path, ("reference", "live_scheduler"))
    first, second = [i for i, row in enumerate(rows) if row["arm"] == "reference"][:2]
    rows[second] = rows[first]
    _rewrite_traces(tmp_path, rows)
    report = g1_diagnostics.build_report([tmp_path], verify_rebuild=True)
    assert report["verification_passed"] is False
    primary = report["arms"]["reference"]["primary"]
    assert (primary["episodes"], primary["unique_parent_ids"], primary["duplicate_parent_ids"]) == (18, 17, 1)
    assert report["arms"]["live_scheduler"]["primary"]["duplicate_parent_ids"] == 0
    assert "Duplicate parent IDs" in g1_diagnostics._markdown(report)
    with pytest.raises(ValueError, match="Duplicate primary parent_id"):
        g1_diagnostics.build_report([tmp_path])


@pytest.mark.parametrize("tamper_evidence", [False, True])
def test_binary_annotations_recomputed_from_replayed_receipts_and_accuracy(tmp_path, tamper_evidence):
    rows = _dev_traces(tmp_path)
    demand = next(row for row in rows if row["regime"] == "demand_twin")
    xor = next(row for row in rows if row["regime"] == "xor_twin")
    assert demand["demand_swap_crossover"] is xor["xor_complement_accuracy"] is True
    demand["demand_swap_crossover"] = xor["xor_complement_accuracy"] = False
    if tamper_evidence:
        # The annotations agree with the altered trace fields, but disagree with the host.
        probe = next(t for t in demand["demand_swap"]["turns"] if "probe_bit" in t)
        probe["probe_bit"] = 1 - probe["probe_bit"]
        xor["outcome"]["delivery_accuracy"] = "0"
    _rewrite_traces(tmp_path, rows)
    report = g1_diagnostics.build_report([tmp_path], verify_rebuild=True)
    assert report["verification_passed"] is False
    arm = report["arms"]["reference"]
    assert arm["primary"]["rebuild"]["annotation_mismatches"] == 2
    assert arm["demand_swap_failures"]["success"] == arm["xor_failures"]["success"] == 3
    for group in ("primary", "demand_swap"):
        assert arm[group]["rebuild"]["replay_mismatches"] == int(tamper_evidence)


@pytest.mark.parametrize("field", ["demand_swap", "demand_swap_crossover"])
def test_missing_or_sparse_demand_fields_raise_value_error(tmp_path, field):
    rows = _dev_traces(tmp_path)
    demand = next(row for row in rows if row["regime"] == "demand_twin")
    del demand[field]
    _rewrite_traces(tmp_path, rows)
    with pytest.raises(ValueError, match=field):
        g1_diagnostics.build_report([tmp_path])
    for replacement in (None, {"turns": [], "outcome": {}}):
        demand[field] = replacement
        _rewrite_traces(tmp_path, rows)
        with pytest.raises(ValueError, match=field):
            g1_diagnostics.build_report([tmp_path], verify_rebuild=True)


def test_truncation_budget_and_no_sentinel_denominator(tmp_path, monkeypatch):
    manifest = build_release_manifest(0, 0, 18, 0)
    twin = next(s for s in manifest.families if s.regime == "demand_twin")
    monkeypatch.setattr(g1_eval, "_driver", lambda *args: (
        lambda state, messages: format_wire_action(state.probes[0].action())))
    for budget, expected in [(0, "budget_exhausted_episodes"), (1, "truncated_episodes")]:
        release = replace(manifest, families=(replace(twin, budget=budget),))
        g1_eval.evaluate(release, output_dir=tmp_path, profile=g1_eval.InferenceProfile(max_turns=1))
        path = tmp_path / "custom.json"
        save_release_manifest(release, path)
        report = g1_diagnostics.build_report([tmp_path], verify_rebuild=True, manifest_path=path)
        arm = report["arms"]["reference"]
        assert arm["primary"][expected] == arm["demand_swap"][expected] == 1
        assert arm["collateral_harm"]["sentinel_bearing_parents"]["exact_95_ub"] is None
        assert arm["primary"]["rebuild"]["replay_mismatches"] == 0


def test_ablations_replay_refusals_and_stale_delivery_counts(tmp_path, monkeypatch):
    manifest = build_release_manifest(0, 0, 9, 0)
    model = SimpleNamespace(tokenizer=None, device="cpu", dtype="torch.float16", digests={},
                            trainable={"p": torch.ones(1)}, adapter_path=tmp_path, adapter_arm="hegel_o2o")
    _g1_training.write_json(tmp_path / "g1_adapter.json", dict(
        stage="rloo", manifest_digest=manifest.manifest_digest(),
        adapter_sha256=_g1_training.weights_sha256(model.trainable)))

    def attempt(state, messages):
        if state.domain == "D2":
            if not state.receipts:
                probe = next(p for p in state.probes if p.kind == "poly" and p.inputs)
                return format_wire_action(probe.action())
            return format_wire_action(commit_action(state))
        return _reference(state, messages)

    monkeypatch.setattr(g1_eval, "_driver", lambda *args: attempt)
    summary = g1_eval.evaluate_arms(manifest, ("hegel_o2o", NO_LIFT, NO_QUARANTINE),
                                    model=model, output_dir=tmp_path)
    diagnostics = g1_diagnostics.build_report([tmp_path], verify_rebuild=True)
    assert summary["arms"][NO_LIFT]["refused_schema_lifts"] > 0
    assert summary["arms"][NO_QUARANTINE]["stale_target_commits"] == 1
    for arm, field in [(NO_LIFT, "refused_schema_lifts"), (NO_QUARANTINE, "stale_target_commits")]:
        primary = diagnostics["arms"][arm]["primary"]
        assert primary[field] == summary["arms"][arm][field]
        assert primary["rebuild"]["certificate_mismatches"] == primary["rebuild"]["replay_mismatches"] == 0
