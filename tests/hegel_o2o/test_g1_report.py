"""Gate G1b provenance, locked selection and one-sided guardrail checks."""

import json
from dataclasses import asdict

import pytest

from hegel_o2o import g1_eval, g1_report
from hegel_o2o.g1_data import build_release_manifest, save_release_manifest
from hegel_o2o.manifest import Split


PRIMARY = "hegel_o2o"
R2_CHECK = "primary_vs_strongest_learned_r2_ci_positive"


def _evaluation(path, arm, *, split="locked_pilot", utility=.7, n=64, harmed=0):
    directory = path / arm
    directory.mkdir()
    summary = dict(arm=arm, manifest_digest="release", split=split, episodes=n, dtype="torch.float16")
    if arm not in g1_eval.PUBLIC_POLICIES:
        summary["profile"] = asdict(g1_eval.InferenceProfile())
    if arm in (PRIMARY, "standard_r1", "flat_memory"):
        summary.update(trained_arms=[arm], adapter_sha256=f"adapter-{arm}")
    if arm == "flat_memory":
        summary["flat_memory_bank_sha256"] = "a" * 64
    (directory / "eval_summary.json").write_text(json.dumps(summary))
    with (directory / "raw_traces.jsonl").open("w") as stream:
        for i in range(n):
            outcome = dict(net_utility=utility, delivery_accuracy=.9 if arm == PRIMARY else .7,
                           total_cost=.3, violations=dict(coverage_deficit=0, collateral_harm=int(i < harmed)))
            row = dict(arm=arm, parent_id=f"p{i:03}", domain="D1", regime="shifted", outcome=outcome)
            stream.write(json.dumps(row) + "\n")
    return directory


@pytest.fixture
def comparisons(tmp_path, monkeypatch):
    # Keep fixture draws small. Most of these contrasts have constant differences.
    monkeypatch.setitem(g1_report.BOOTSTRAP, "n_boot", 10)

    def create(*, split="locked_pilot", flat_utility=.65):
        utilities = {PRIMARY: .7, "standard_r1": .6, "flat_memory": flat_utility,
                     "frozen_hegel_tree": .5, "base_cot": .4, "live_scheduler": .55}
        return {arm: _evaluation(tmp_path, arm, split=split, utility=u) for arm, u in utilities.items()}

    return create


@pytest.mark.parametrize("arm,field,value", [
    ("standard_r1", "trained_arms", None),
    ("flat_memory", "trained_arms", "flat_memory"),
    ("flat_memory", "adapter_sha256", ""),
    ("flat_memory", "flat_memory_bank_sha256", None),
    ("flat_memory", "flat_memory_bank_sha256", "   "),
    ("flat_memory", "flat_memory_bank_sha256", 123),
    ("standard_r1", "adapter_sha256", None),
    (PRIMARY, "adapter_sha256", "  "),
    (PRIMARY, "trained_arms", None),
])
def test_missing_provenance_is_descriptive_only(comparisons, arm, field, value):
    dirs = comparisons()
    path = dirs[arm] / "eval_summary.json"
    summary = json.loads(path.read_text())
    if value is None:
        del summary[field]
    else:
        summary[field] = value
    path.write_text(json.dumps(summary))
    rival = "standard_r1" if arm == PRIMARY else arm
    report = g1_report.build_report(dirs, selected_rival=rival)
    assert report["arms"][arm]["trained"] is False
    assert "adapter_sha256" not in report["arms"][arm]
    assert report["comparisons"][rival]["r2"]["net_utility"][1] > 0
    assert report["gate_g1b_checks"][R2_CHECK] is None
    assert not report["confirmatory_eligible"] and not report["confirmatory_pass"]


def test_unverified_flat_memory_blocks_confirmation_even_when_r1_selected(comparisons):
    dirs = comparisons()
    path = dirs["flat_memory"] / "eval_summary.json"
    summary = json.loads(path.read_text())
    del summary["flat_memory_bank_sha256"]
    path.write_text(json.dumps(summary))
    report = g1_report.build_report(dirs, selected_rival="standard_r1")
    assert report["gate_g1b_checks"]["vs_flat_memory_stale_error_reduction_40pct"] is None
    assert not report["confirmatory_eligible"] and not report["confirmatory_pass"]


@pytest.mark.parametrize("split", ["dev", "locked_pilot", "confirm"])
def test_uniformly_truncated_cohort_is_rejected(comparisons, split):
    dirs = comparisons(split=split)
    for directory in dirs.values():
        path = directory / "eval_summary.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "episodes": 256}))
    with pytest.raises(ValueError, match="episodes=256.*64 unique parent_id"):
        g1_report.build_report(dirs, selected_rival="standard_r1")


def test_each_arm_must_declare_its_unique_parent_count(comparisons):
    dirs = comparisons()
    path = dirs["live_scheduler"] / "eval_summary.json"
    summary = json.loads(path.read_text())
    del summary["episodes"]
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="live_scheduler.*episodes"):
        g1_report.build_report(dirs, selected_rival="standard_r1")


def test_manifest_verifies_exact_cohort_and_multi_arm_episode_counts(tmp_path):
    manifest = build_release_manifest(train_count=0, dev_count=1, locked_pilot_count=2)
    path = tmp_path / "manifest.json"
    save_release_manifest(manifest, path)
    arms = ("reference", "live_scheduler")
    summary = g1_eval.evaluate_arms(manifest, arms, output_dir=tmp_path,
                                    split=Split.LOCKED_PILOT, allow_locked_pilot=True)
    args = ["--manifest-path", str(path), "--output-dir", str(tmp_path / "report")]
    for arm in arms:
        args.extend(["--eval-dir", f"{arm}={tmp_path}"])
    assert g1_report.main(args)["n_parents"] == 2

    # A repeated trajectory cannot replace an absent parent, even across all arms.
    traces = tmp_path / "raw_traces.jsonl"
    original = traces.read_text()
    first = json.loads(original.splitlines()[0])["parent_id"]
    traces.write_text("".join(line * 2 for line in original.splitlines(keepends=True)
                              if json.loads(line)["parent_id"] == first))
    with pytest.raises(ValueError, match="episodes=2.*1 unique parent_id"):
        g1_report.main(args)
    traces.write_text(original.replace(first, "different"))
    with pytest.raises(ValueError, match="parent_id.*manifest"):
        g1_report.main(args)
    traces.write_text(original)
    summary["arms"]["live_scheduler"]["episodes"] = 1
    (tmp_path / "eval_summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="live_scheduler.*episodes=1"):
        g1_report.main(args)
    summary["arms"]["live_scheduler"]["episodes"] = 2
    (tmp_path / "eval_summary.json").write_text(json.dumps(summary))
    other = build_release_manifest(seed=7, train_count=0, dev_count=1, locked_pilot_count=2)
    save_release_manifest(other, path)
    with pytest.raises(ValueError, match="manifest_digest"):
        g1_report.main(args)


@pytest.mark.parametrize("field,value", [
    ("max_turns", 1), ("max_new_tokens", 128), ("greedy", False), ("temperature", .25),
    ("seed", 2), ("precision", "fp16"), ("seed", None),
])
def test_full_neural_profile_parity_required(comparisons, field, value):
    dirs = comparisons()
    path = dirs["base_cot"] / "eval_summary.json"
    summary = json.loads(path.read_text())
    if value is None:
        del summary["profile"][field]
    else:
        summary["profile"][field] = value
    path.write_text(json.dumps(summary))
    report = g1_report.build_report(dirs, selected_rival="standard_r1")
    assert report["same_precision_profile"] and not report["same_inference_profile"]
    assert any(field in w and "base_cot" in w for w in report["profile_warnings"])
    assert "Inference profile warning" in g1_report._markdown(report)
    assert not report["confirmatory_eligible"] and not report["confirmatory_pass"]


@pytest.mark.parametrize("split", ["locked_pilot", "confirm"])
def test_no_selection_on_locked_data_and_no_reranking(comparisons, split):
    dirs = comparisons(split=split, flat_utility=.8)
    descriptive = g1_report.build_report(dirs)
    assert descriptive["gate_g1b_checks"][R2_CHECK] is None
    assert descriptive["dev_selected_rival"] is None
    assert descriptive["strongest_learned_rival"] is None
    assert not descriptive["confirmatory_eligible"] and not descriptive["confirmatory_pass"]
    assert descriptive["comparisons"]["flat_memory"]["r2"]["net_utility"][2] < 0
    assert descriptive["comparisons"]["standard_r1"]["r2"]["net_utility"][1] > 0

    selected = g1_report.build_report(dirs, selected_rival="standard_r1")
    assert selected["dev_selected_rival"] == "standard_r1"
    assert selected["gate_g1b_checks"][R2_CHECK] is True
    assert selected["missing_confirmatory_arms"] == []
    assert selected["same_inference_profile"] and not selected["profile_warnings"]
    assert selected["confirmatory_eligible"] and selected["confirmatory_pass"]
    other = g1_report.build_report(dirs, selected_rival="flat_memory")
    assert other["gate_g1b_checks"][R2_CHECK] is False and not other["confirmatory_pass"]


def test_mixed_precision_blocks_even_when_all_effects_pass(comparisons, tmp_path):
    dirs = comparisons()
    path = dirs["flat_memory"] / "eval_summary.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "dtype": "torch.bfloat16"}))
    args = ["--output-dir", str(tmp_path / "report"), "--selected-rival", "flat_memory"]
    for arm, directory in dirs.items():
        args.extend(["--eval-dir", f"{arm}={directory}"])
    report = g1_report.main(args)
    assert report["gate_g1b_checks"][R2_CHECK] is True
    assert not report["confirmatory_pass"] and not report["same_precision_profile"]
    assert any("fp16" in warning and "bf16" in warning for warning in report["precision_warnings"])


def test_requested_precision_cannot_replace_missing_observed_dtype(comparisons):
    dirs = comparisons()
    for arm, directory in dirs.items():
        if arm in g1_eval.PUBLIC_POLICIES:
            continue
        path = directory / "eval_summary.json"
        summary = json.loads(path.read_text())
        summary["profile"]["precision"] = "fp16"
        if arm == "standard_r1":
            del summary["dtype"]
        path.write_text(json.dumps(summary))
    report = g1_report.build_report(dirs, selected_rival="standard_r1")
    assert report["same_inference_profile"] and not report["same_precision_profile"]
    assert any("standard_r1" in w and "dtype" in w for w in report["precision_warnings"])
    assert not report["confirmatory_pass"]


@pytest.mark.parametrize("missing", [
    "base_cot", "standard_r1", "flat_memory", "frozen_hegel_tree", "live_scheduler", PRIMARY,
])
def test_missing_required_comparison_blocks_pass(comparisons, missing):
    dirs = comparisons()
    del dirs[missing]
    primary = "standard_r1" if missing == PRIMARY else PRIMARY
    rival = "standard_r1" if missing == "flat_memory" else "flat_memory"
    report = g1_report.build_report(dirs, primary_arm=primary, selected_rival=rival)
    assert report["missing_confirmatory_arms"] == [missing]
    assert not report["confirmatory_eligible"] and not report["confirmatory_pass"]
    assert report["comparisons"][rival]["r2"]["n_parents"] == 64
    if missing == "frozen_hegel_tree":
        assert report["gate_g1b_checks"]["vs_frozen_hegel_tree_plus_4pp"] is None


def test_two_arm_descriptive_report_without_hegel(comparisons):
    dirs = comparisons()
    subset = {arm: dirs[arm] for arm in ("base_cot", "live_scheduler")}
    default = g1_report.build_report(subset)
    assert default["primary_arm"] == "base_cot" and not default["confirmatory_pass"]
    assert default["comparisons"]["live_scheduler"]["overall"]["net_utility"] == pytest.approx([-.15] * 3)
    with pytest.raises(ValueError, match="Missing primary arm"):
        g1_report.build_report(subset, primary_arm=PRIMARY)
    report = g1_report.build_report(subset, primary_arm="live_scheduler")
    assert report["missing_confirmatory_arms"] == ["standard_r1", "flat_memory", "frozen_hegel_tree", PRIMARY]
    assert report["comparisons"]["base_cot"]["overall"]["net_utility"] == pytest.approx([.15] * 3)
    assert not report["confirmatory_eligible"] and not report["confirmatory_pass"]
    markdown = g1_report._markdown(report)
    assert all(f"`{arm}`" in markdown for arm in report["missing_confirmatory_arms"])


def test_shifted_only_is_secondary_to_r2(comparisons):
    dirs = comparisons()
    regimes = ("shifted", "shift_primary", "demand_twin", "xor_twin", "confounded", "aligned")
    for arm, directory in dirs.items():
        traces = directory / "raw_traces.jsonl"
        rows = [json.loads(line) for line in traces.read_text().splitlines()]
        for i, row in enumerate(rows):
            row["regime"] = regimes[i] if i < len(regimes) else "confounded"
            if arm == "standard_r1" and i < 2:
                row["outcome"]["net_utility"] = (.8, .9)[i]
        traces.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = g1_report.build_report(dirs, selected_rival="standard_r1")
    contrast = report["comparisons"]["standard_r1"]
    assert report["n_shifted_only_parents"] == contrast["shifted_only"]["n_parents"] == 2
    expected = g1_report.paired_family_bootstrap_ci(
        {"p000": .7, "p001": .7}, {"p000": .8, "p001": .9}, **g1_report.BOOTSTRAP)
    assert contrast["shifted_only"]["net_utility"] == pytest.approx(expected)
    assert contrast["r2"]["n_parents"] == 63
    assert report["gate_g1b_checks"][R2_CHECK] is True
    assert report["confirmatory_pass"]
    markdown = g1_report._markdown(report)
    assert "| `standard_r1` | shifted_only | 2 |" in markdown
    assert "| `standard_r1` | shifted |" not in markdown


def test_one_sided_harm_bound_and_sparse_guard(tmp_path):
    directory = _evaluation(tmp_path, PRIMARY, n=256, harmed=7)
    report = g1_report.build_report({PRIMARY: directory})
    assert report["n_collateral_harm_parents"] == 7
    assert report["collateral_harm_ci"][2] == 13 / 256
    assert report["collateral_harm_boot_95_ub"] == 12 / 256
    assert report["collateral_harm_exact_95_ub"] == pytest.approx(.050744242596126, abs=1e-14)
    assert report["collateral_harm_95_ub"] == report["collateral_harm_exact_95_ub"]
    assert report["gate_g1b_checks"]["collateral_harm_ub_lt_0_05"] is False
    assert g1_report._clopper_pearson_upper_95(1, 1) == 1
    assert g1_report._clopper_pearson_upper_95(0, 1) == pytest.approx(.95)


def test_bootstrap_can_dominate_and_repeated_parent_counts_once(tmp_path):
    directory = _evaluation(tmp_path, PRIMARY, n=10, harmed=9)
    traces = directory / "raw_traces.jsonl"
    repeat = json.loads(traces.read_text().splitlines()[0])
    repeat["outcome"]["violations"]["collateral_harm"] = 0
    with traces.open("a") as stream:
        stream.write(json.dumps(repeat) + "\n")
    report = g1_report.build_report({PRIMARY: directory})
    assert report["n_parents"] == 10 and report["n_collateral_harm_parents"] == 9
    assert report["collateral_harm_exact_95_ub"] == pytest.approx(.95 ** .1)
    assert report["collateral_harm_95_ub"] == report["collateral_harm_boot_95_ub"] == 1


def test_causal_ablations_are_paired_separately_from_confirmation(tmp_path, comparisons):
    dirs = comparisons()
    assert tuple(g1_report.CONFIRMATORY_ARMS) == (
        "base_cot", "standard_r1", "flat_memory", "frozen_hegel_tree", "live_scheduler", PRIMARY)
    assert g1_report.ABLATION_ARMS == ("hegel_o2o_no_lift", "hegel_o2o_no_quarantine")
    no_lift, no_quarantine = g1_report.ABLATION_ARMS
    for arm in g1_report.ABLATION_ARMS:
        dirs[arm] = _evaluation(tmp_path, arm, utility=.45)
        meta = dirs[arm] / "eval_summary.json"
        meta.write_text(json.dumps(dict(json.loads(meta.read_text()), trained_arms=[PRIMARY],
                                        adapter_sha256=f"adapter-{PRIMARY}")))
    for arm, directory in dirs.items():
        traces = directory / "raw_traces.jsonl"
        rows = [json.loads(line) for line in traces.read_text().splitlines()]
        for i, row in enumerate(rows):
            row.update(domain=f"D{i % 3 + 1}", regime="shift_primary" if i < 12 else "demand_twin")
            if arm in g1_report.ABLATION_ARMS:
                row["outcome"].update(stale_target_commits=int(arm == no_quarantine and i < 4),
                                      refused_schema_lifts=int(arm == no_lift and i < 7))
                row["demand_swap"] = {"outcome": {"stale_target_commits": 9}}
                if i >= 12:
                    row["outcome"]["net_utility"] = .7
        traces.write_text("".join(json.dumps(row) + "\n" for row in rows))
    primary_dirs = {arm: dirs[arm] for arm in g1_report.CONFIRMATORY_ARMS}
    control = g1_report.build_report(primary_dirs, selected_rival="standard_r1")
    assert control["confirmatory_pass"]
    out = tmp_path / "report"
    args = ["--output-dir", str(out), "--selected-rival", "standard_r1"]
    for arm, directory in dirs.items():
        args.extend(["--eval-dir", f"{arm}={directory}"])
    g1_report.main(args)
    full = json.loads((out / "g1_comparison_report.json").read_text())
    diagnostics = full.pop("causal_ablations")
    assert full == control
    assert diagnostics[no_lift]["refused_schema_lifts"] == 7
    assert diagnostics[no_quarantine]["stale_target_commits"] == 4
    for result in diagnostics.values():
        effects = result["paired_effects"]
        assert effects["shifted_only"]["n_parents"] == 12
        assert effects["shifted_only"]["net_utility"] == pytest.approx([.25] * 3)
        assert effects["overall"]["net_utility"][0] == pytest.approx(.25 * 12 / 64)
        for domain in ("D1", "D2", "D3"):
            assert effects["shifted_by_domain"][domain]["n_parents"] == 4
    table, section = (out / "g1_comparison_table.md").read_text().split("## Causal ablations")
    assert no_lift not in table and no_quarantine not in table
    assert f"| `{no_lift}` | D3 shifted | 4 |" in section
    assert f"| `{no_quarantine}` | shifted_only | 12 |" in section


def test_unmatched_ablation_does_not_change_gate_or_replace_primary(tmp_path, comparisons):
    arm = "hegel_o2o_no_lift"
    dirs = {arm: _evaluation(tmp_path, arm), **comparisons()}
    meta = dirs[arm] / "eval_summary.json"
    meta.write_text(json.dumps(dict(json.loads(meta.read_text()), trained_arms=[PRIMARY],
                                    adapter_sha256="other", dtype="torch.bfloat16")))
    report = g1_report.build_report(dirs, selected_rival="standard_r1")
    assert report["confirmatory_pass"] and report["same_precision_profile"]
    assert report["causal_ablations"][arm]["paired_effects"] is None
    assert "adapter_sha256 mismatch" in g1_report._markdown(report)
    with pytest.raises(ValueError, match="ablation"):
        g1_report.build_report(dirs, primary_arm=arm)
    del dirs[PRIMARY]
    report = g1_report.build_report(dirs, selected_rival="standard_r1")
    assert report["missing_confirmatory_arms"] == [PRIMARY]
    assert not report["confirmatory_pass"] and report["primary_arm"] != arm
