"""CPU coverage for closed-menu prompts, demand interventions and host replay."""

import json
from dataclasses import replace
from fractions import Fraction as F
from types import SimpleNamespace

import pytest
import torch

from hegel_o2o import _g1_model, _g1_training, format_wire_action, g1_diagnostics, g1_eval, g1_report
from hegel_o2o._g1_option_a import INSTRUCTIONS
from hegel_o2o.g1_data import _plain, build_release_manifest, save_release_manifest
from hegel_o2o.g1_env import PublicReferenceSolver, make_episode, score_sealed_episode
from hegel_o2o.manifest import Split, SplitCustodyError


PROFILE = g1_eval.InferenceProfile(protocol="closed_menu_v2")
ABSTAIN = "<abstain>{}</abstain>"


def _dev(count):
    return build_release_manifest(0, 0, count, 0, confirm_count=0)


def _rows(path):
    return [json.loads(line) for line in (path / "raw_traces.jsonl").read_text().splitlines()]


def test_binding_and_strict_counts_preserve_primary_dev_denominators(tmp_path):
    summary = g1_eval.evaluate(_dev(256), output_dir=tmp_path, profile=PROFILE)
    rows = _rows(tmp_path)
    demand = [r for r in rows if r["regime"] == "demand_twin"]
    assert len(rows) == summary["episodes"] == 256
    assert len(demand) == summary["binding_demand_crossover_n"] == 45
    assert sum(r["demand_swap_strict"] for r in demand) == summary["demand_swap_strict_n"] == 5
    assert summary["demand_swap_strict_crossover"] == summary["binding_demand_crossover"] == 1
    assert summary["binding_demand_mean_first_action_regret"] == 0
    for row in demand:
        assert row["binding_demand_crossover"] and F(row["binding_demand_first_action_regret"]) == 0
        pair = row["binding_demand_pair"]
        a, b = pair["binding_demand_original"], pair["binding_demand_swapped"]
        assert a["turns"][0]["probe_bit"] != b["turns"][0]["probe_bit"]
        for trace in (a, b):
            assert trace["outcome"]["state"] == "SEALED_COMMITTED"
            assert F(trace["outcome"]["total_cost"]) == F(1, 5)
            assert " B=1/5 " in trace["turns"][0]["prompt"]
    for key in ("net_utility", "delivery_accuracy"):
        assert summary["mean_" + key] == pytest.approx(float(sum(F(r["outcome"][key]) for r in rows) / 256))
    report = g1_diagnostics.main(["--eval-dir", str(tmp_path), "--verify-rebuild",
                                  "--output-dir", str(tmp_path)])
    assert report["verification_passed"]
    diagnostics = json.loads((tmp_path / "diagnostics.json").read_text())["arms"]["reference"]
    assert diagnostics["binding_demand_pair"]["rebuild"]["trajectories"] == 90
    assert diagnostics["binding_demand_pair"]["rebuild"]["checks"] == 180
    assert diagnostics["sentinel_bearing_harm"] == dict(
        n_parents=166, harmed_parents=0, rate=0, exact_95_ub=pytest.approx(1 - .05 ** (1 / 166)))


@pytest.mark.parametrize("failure", ["low_first", "invalid", "no_probe", "over_budget"])
def test_binding_regret_uses_optimal_continuation_even_when_submission_fails(tmp_path, monkeypatch, failure):
    release = _dev(12)
    spec = next(p for p in release.families if p.regime == "demand_twin")
    release = replace(release, families=(spec,))
    save_release_manifest(release, tmp_path / "manifest.json")
    baseline = g1_eval.evaluate(release, output_dir=tmp_path / "baseline")

    def policy(state, messages):
        if state.remaining_budget == F(1, 5):
            if failure == "invalid":
                return g1_eval._Generation(messages[0]["content"], "invalid", "", ())
            if failure == "no_probe":
                return ABSTAIN
            if failure == "low_first":
                low = min(state.obligations, key=lambda o: o.weight).query[1]
                return format_wire_action(next(p for p in state.probes if p.inputs[1] == low).action())
        if failure == "over_budget" and state.remaining_budget <= F(1, 10):
            return format_wire_action(state.probes[0].action())
        return PublicReferenceSolver().next_action(state)

    monkeypatch.setattr(g1_eval, "_driver", lambda *args: policy)
    summary = g1_eval.evaluate(release, output_dir=tmp_path, profile=PROFILE)
    row, = _rows(tmp_path)
    assert not row["binding_demand_crossover"]
    lo, hi = sorted(o.weight for o in spec.obligations_spec)
    expected = F(1, 2) + hi / (2 * (hi + lo)) - spec.lambda_c / 10
    if failure == "low_first":
        expected = (hi - lo) / (2 * (hi + lo))
    if failure == "over_budget":
        expected = 0
        assert row["binding_demand_pair"]["binding_demand_original"]["outcome"]["budget_exhausted"]
    assert F(row["binding_demand_first_action_regret"]) == expected
    assert summary["binding_demand_mean_first_action_regret"] == float(expected)
    for field in ("mean_net_utility", "mean_delivery_accuracy", "parse_rate", "exec_rate"):
        assert summary[field] == baseline[field]
    assert g1_diagnostics.build_report([tmp_path], verify_rebuild=True)["verification_passed"]


def _neural_model(*, syntax_only=False):
    def generate(messages, *, arm, protocol, frozen, **kwargs):
        assert protocol == "closed_menu_v2"
        assert kwargs.get("syntax_only", False) is syntax_only
        assert frozen == (arm in ("base_cot", "frozen_hegel_tree"))
        tag = "reason" if arm == "base_cot" else "calc"
        return SimpleNamespace(prompt=messages[0]["content"], text=f"<{tag}>x</{tag}>" + ABSTAIN,
                               actor_ids=(1, 2), stop_reason="wire_complete")

    return SimpleNamespace(generate=generate, device="cpu", tokenizer=None, digests={},
                           dtype=torch.float32, trainable={"p": torch.ones(1)})


@pytest.mark.parametrize("batch_size", [1, 2])
def test_cli_syntax_only_matches_neural_arms_and_preserves_raw_track(tmp_path, monkeypatch, batch_size):
    manifest = tmp_path / "manifest.json"
    save_release_manifest(_dev(2), manifest)
    arms = ("frozen_hegel_tree", "base_cot", "standard_r1", "flat_memory")
    calls = []

    def generate(messages, *, arm, protocol, **options):
        assert protocol == PROFILE.protocol
        calls.append((arm, options.get("syntax_only")))
        mem = '<mem>{"op":"NOOP"}</mem>' if arm == "flat_memory" else ""
        return SimpleNamespace(prompt=messages[0]["content"], text=mem + ABSTAIN, actor_ids=(1,),
                               stop_reason="wire_complete")

    model = _neural_model()
    model.generate = generate
    model.generate_batch = lambda requests, **kw: [generate(messages, **kw) for messages in requests]
    monkeypatch.setattr(_g1_model, "load_model", lambda *args, **kwargs: model)
    monkeypatch.setitem(g1_report.BOOTSTRAP, "n_boot", 10)
    args = ["--manifest-path", str(manifest), "--protocol", PROFILE.protocol,
            "--eval-batch-size", str(batch_size)]
    for arm in arms:
        args.extend(["--arm", arm])
    raw, constrained = tmp_path / "raw", tmp_path / "constrained"
    for directory, flags in ((raw, []), (constrained, ["--syntax-only-constraint"])):
        calls.clear()
        g1_eval.main([*args, "--output-dir", str(directory), *flags])
        assert set(calls) == {(arm, True if flags else None) for arm in arms}
        summary = json.loads((directory / "eval_summary.json").read_text())
        assert summary["profile"].get("syntax_only") is (True if flags else None)
        report = g1_report.build_report({arm: directory for arm in arms})
        assert report["same_inference_profile"] and report.get("syntax_only", False) is bool(flags)
        assert ("syntax-only decoding" in g1_report._markdown(report)) is bool(flags)
    with pytest.raises(ValueError, match="separate reports"):
        g1_report.build_report({arms[0]: constrained, arms[1]: raw})
    with pytest.raises(ValueError, match="separate output"):
        g1_eval.main([*args, "--output-dir", str(raw), "--syntax-only-constraint"])
    with pytest.raises(ValueError, match="separate output"):
        g1_eval.main([*args, "--output-dir", str(constrained)])


def test_syntax_only_requires_closed_menu_v2_and_a_boolean(tmp_path, capsys):
    assert not g1_eval.InferenceProfile().syntax_only
    with pytest.raises(ValueError, match="profile"):
        g1_eval.InferenceProfile(syntax_only=True)
    with pytest.raises(ValueError, match="profile"):
        replace(PROFILE, syntax_only=1)
    with pytest.raises(SystemExit):
        g1_eval.main(["--manifest-path", "unused", "--output-dir", str(tmp_path), "--syntax-only-constraint"])
    assert "--syntax-only-constraint requires --protocol closed_menu_v2" in capsys.readouterr().err


@pytest.mark.parametrize("syntax_only", [False, True])
def test_linear_base_frozen_tree_and_ablations_share_exact_interfaces(tmp_path, syntax_only):
    release, model = _dev(1), _neural_model(syntax_only=syntax_only)
    tree = ("hegel_o2o", "frozen_hegel_tree", *g1_eval.ABLATION_ARMS)
    stamp = dict(stage="sft", manifest_digest=release.manifest_digest(),
                 adapter_sha256=_g1_training.weights_sha256(model.trainable))
    _g1_training.write_json(tmp_path / "g1_adapter.json", stamp)
    opts = dict(model=model, adapter_path=tmp_path, output_dir=tmp_path,
                profile=replace(PROFILE, syntax_only=syntax_only))
    with pytest.raises(ValueError, match="protocol"):
        g1_eval.evaluate_arms(release, tree, **opts)
    stamp.update(protocol=PROFILE.protocol, shared_dataset_sha256="f" * 64)
    _g1_training.write_json(tmp_path / "g1_adapter.json", stamp)
    result = g1_eval.evaluate_arms(release, (*tree, "base_cot"), **opts)
    assert result["shared_dataset_sha256"] == stamp["shared_dataset_sha256"]
    turns = {row["arm"]: row["turns"][0] for row in _rows(tmp_path)}
    hegel = turns["hegel_o2o"]
    assert hegel["prompt"].startswith(INSTRUCTIONS["hegel_o2o"] + "\n") and " p=" in hegel["prompt"]
    assert all(turns[arm] == hegel for arm in tree)
    assert turns["base_cot"]["prompt"].startswith(INSTRUCTIONS["base_cot"] + "\n")
    assert " p=" not in turns["base_cot"]["prompt"]
    assert all(t["wire_action"] == t["executed_wire_action"] == ABSTAIN for t in turns.values())
    assert g1_diagnostics.build_report([tmp_path], verify_rebuild=True)["verification_passed"]


def test_raw_parity_and_binding_annotations_are_verified_independently(tmp_path):
    g1_eval.evaluate(_dev(12), "frozen_hegel_tree", output_dir=tmp_path, model=_neural_model(), profile=PROFILE)
    rows = _rows(tmp_path)
    row = next(r for r in rows if r["regime"] == "demand_twin")
    for trace in (row, row["demand_swap"], *row["binding_demand_pair"].values()):
        trace["turns"][0]["raw_output"] += "trailing"
    row["binding_demand_crossover"] = True
    row["binding_demand_first_action_regret"] = "0"
    row["demand_swap_strict"] = not row["demand_swap_strict"]
    (tmp_path / "raw_traces.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = g1_diagnostics.build_report([tmp_path], verify_rebuild=True)
    assert not report["verification_passed"]
    arm = report["arms"]["frozen_hegel_tree"]
    for group, count in (("primary", 1), ("demand_swap", 1), ("binding_demand_pair", 2)):
        assert arm[group]["raw_to_wire_mismatches"] == arm[group]["rebuild"]["replay_mismatches"] == count
    assert arm["primary"]["rebuild"]["annotation_mismatches"] == 1
    assert arm["binding_demand_pair"]["rebuild"]["annotation_mismatches"] == 2


@pytest.mark.parametrize("end", ["commit", "abstain", "max_turns", "parse", "exec", "budget"])
def test_replay_rejects_rescored_truncation_in_all_views(tmp_path, monkeypatch, end):
    release = _dev(12)
    spec = next(p for p in release.families if p.regime == "demand_twin")
    if end == "budget":
        spec = replace(spec, budget=F(1, 5))
    release = replace(release, families=(spec,))
    save_release_manifest(release, tmp_path / "manifest.json")

    def policy(state, messages):
        if end == "commit":
            return PublicReferenceSolver().next_action(state)
        if end == "abstain":
            return ABSTAIN
        if end == "parse":
            return g1_eval._Generation(messages[0]["content"], "invalid", "", ())
        probe = state.probes[0]
        if end == "exec":
            probe = replace(probe, handle="unknown")
        return format_wire_action(probe.action())

    monkeypatch.setattr(g1_eval, "_driver", lambda *args: policy)
    profile = replace(PROFILE, max_turns=1) if end == "max_turns" else PROFILE
    g1_eval.evaluate(release, output_dir=tmp_path, profile=profile)
    assert g1_diagnostics.build_report([tmp_path], verify_rebuild=True)["verification_passed"]
    row, = _rows(tmp_path)
    traces = row, row["demand_swap"], *row["binding_demand_pair"].values()
    specs = spec, g1_eval._swap_demand(spec), *g1_eval._binding_views(spec)
    for trace, view in zip(traces, specs, strict=True):
        # Tamper with every dependent score too, keeping all submitted wires intact.
        host = make_episode(view)
        for turn in trace["turns"]:
            if "error" in turn:
                with pytest.raises((ValueError, PermissionError, KeyError)):
                    host.step_wire(turn["wire_action"])
            else:
                host.step_wire(turn["wire_action"])
        assert trace["outcome"]["truncated"] is (end == "max_turns")
        assert trace["outcome"]["parse_ok"] is (end != "parse")
        assert ("error" in trace["turns"][-1]) is (end in ("parse", "exec", "budget"))
        assert host.budget_exhausted is (end == "budget")
        host.truncated = not trace["outcome"]["truncated"]
        trace["outcome"] = _plain(score_sealed_episode(host))
    (tmp_path / "raw_traces.jsonl").write_text(json.dumps(row) + "\n")
    report = g1_diagnostics.build_report([tmp_path], verify_rebuild=True)
    assert not report["verification_passed"]
    for group, count in (("primary", 1), ("demand_swap", 1), ("binding_demand_pair", 2)):
        assert report["arms"]["reference"][group]["rebuild"]["replay_mismatches"] == count


@pytest.mark.parametrize("limit", [1, 3])
def test_replay_checks_turn_count_against_inference_profile(tmp_path, limit):
    summary = g1_eval.evaluate(_dev(1), output_dir=tmp_path, profile=replace(PROFILE, max_turns=2))
    row, = _rows(tmp_path)
    assert len(row["turns"]) == 2 and row["outcome"]["truncated"]
    summary["profile"]["max_turns"] = limit
    _g1_training.write_json(tmp_path / "eval_summary.json", summary)
    report = g1_diagnostics.build_report([tmp_path], verify_rebuild=True)
    assert not report["verification_passed"]
    assert report["arms"]["reference"]["primary"]["rebuild"]["replay_mismatches"] == 1


@pytest.mark.parametrize("before_turn", [1, 2])
def test_prompt_overflow_replays_modern_and_unversioned_traces(tmp_path, monkeypatch, before_turn):
    def policy(state, messages):
        if len(state.receipts) + 1 == before_turn:
            raise g1_eval.TokenBudgetError("Prompt exceeds token budget")
        return PublicReferenceSolver().next_action(state)

    monkeypatch.setattr(g1_eval, "_driver", lambda *args: policy)
    summary = g1_eval.evaluate(_dev(1), output_dir=tmp_path)
    row, = _rows(tmp_path)
    assert row["prompt_overflow"] and row["outcome"]["truncated"] and len(row["turns"]) == before_turn - 1
    assert g1_diagnostics.build_report([tmp_path], verify_rebuild=True)["verification_passed"]
    del row["prompt_overflow"]
    (tmp_path / "raw_traces.jsonl").write_text(json.dumps(row) + "\n")
    assert not g1_diagnostics.build_report([tmp_path], verify_rebuild=True)["verification_passed"]
    del summary["profile"]["protocol"]
    _g1_training.write_json(tmp_path / "eval_summary.json", summary)
    assert g1_diagnostics.build_report([tmp_path], verify_rebuild=True)["verification_passed"]


@pytest.mark.parametrize("protocol", [None, "legacy"])
@pytest.mark.parametrize("marker", ["binding_demand_pair", "demand_swap_strict", "calc", "swap_calc",
                                    "retrieval_truncations"])
def test_diagnostics_rejects_downgraded_v2_traces(tmp_path, protocol, marker):
    summary = g1_eval.evaluate(_dev(12), output_dir=tmp_path, profile=PROFILE)
    rows = _rows(tmp_path)
    for row in rows:
        if row["regime"] != "demand_twin":
            continue
        for field in ("binding_demand_pair", "demand_swap_strict", "binding_demand_crossover",
                      "binding_demand_first_action_regret"):
            if field != marker:
                del row[field]
        if marker in ("calc", "swap_calc"):
            trace = row if marker == "calc" else row["demand_swap"]
            trace["turns"][0]["raw_output"] = "  <calc>1 + 1</calc>" + ABSTAIN
        if marker == "retrieval_truncations":
            row["turns"][0][marker] = 0
    (tmp_path / "raw_traces.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if protocol is None:
        del summary["profile"]["protocol"]
    else:
        summary["profile"]["protocol"] = protocol
    _g1_training.write_json(tmp_path / "eval_summary.json", summary)
    for verify in (False, True):
        with pytest.raises(ValueError, match="protocol"):
            g1_diagnostics.build_report([tmp_path], verify_rebuild=verify)


def test_v2_split_custody_precedes_loading_or_running_an_episode(tmp_path):
    with pytest.raises(ValueError, match="profile"):
        g1_eval.InferenceProfile(protocol="other")
    for split in (Split.LOCKED_PILOT, Split.CONFIRM):
        with pytest.raises(SplitCustodyError, match="DEV"):
            g1_eval.evaluate(None, output_dir=tmp_path, profile=PROFILE, split=split, allow_locked_pilot=True)


@pytest.mark.parametrize("profile_protocol", [None, "legacy"])
def test_merge_rejects_downgraded_profile_before_manifest_load(tmp_path, monkeypatch, profile_protocol):
    manifest = tmp_path / "manifest.json"
    save_release_manifest(_dev(1), manifest)
    g1_eval.main(["--manifest-path", str(manifest), "--output-dir", str(tmp_path),
                  "--protocol", PROFILE.protocol, "--shard-index", "0", "--num-shards", "1"])
    path = tmp_path / "shard_0_of_1.json"
    header = json.loads(path.read_text())
    header["protocol"] = PROFILE.protocol
    if profile_protocol is None:
        del header["profile"]["protocol"]
    else:
        header["profile"]["protocol"] = profile_protocol
    _g1_training.write_json(path, header)
    monkeypatch.setattr(g1_eval, "load_release_manifest", lambda _: pytest.fail("premature manifest load"))
    with pytest.raises(ValueError, match="protocol"):
        g1_eval.merge_eval_shards(tmp_path, tmp_path / "merged", manifest=manifest)


@pytest.mark.parametrize("protocol,syntax_only", [("legacy", False), ("closed_menu_v2", False),
                                                  ("closed_menu_v2", True)])
def test_cli_merge_matches_serial_with_archived_and_versioned_profile(tmp_path, protocol, syntax_only):
    manifest, shards, merged = tmp_path / "manifest.json", tmp_path / "shards", tmp_path / "merged"
    release = _dev(12)
    save_release_manifest(release, manifest)
    flags = ["--syntax-only-constraint"] if syntax_only else []
    for i in range(2):
        g1_eval.main(["--manifest-path", str(manifest), "--output-dir", str(shards), "--protocol", protocol,
                      "--shard-index", str(i), "--num-shards", "2", *flags])
        if protocol == "legacy":
            header = shards / f"shard_{i}_of_2.json"
            data = json.loads(header.read_text())
            del data["profile"]["protocol"]
            if i == 1:
                data["profile"]["syntax_only"] = False
            _g1_training.write_json(header, data)
    g1_eval.main(["--manifest-path", str(manifest), "--output-dir", str(merged),
                  "--merge-shards", str(shards)])
    profile = g1_eval.InferenceProfile(protocol=protocol, syntax_only=syntax_only)
    serial = g1_eval.evaluate(release, output_dir=tmp_path, profile=profile)
    assert json.loads((merged / "eval_summary.json").read_text()) == serial
    assert _rows(merged) == _rows(tmp_path)
