"""Closed-menu report checks and DEV-only engineering screens."""

import json
from dataclasses import asdict
from fractions import Fraction as F

import pytest

from hegel_o2o import g1_eval, g1_report


HEGEL = "hegel_o2o"
FROZEN = "frozen_hegel_tree"
FLAT_GATE = "vs_flat_memory_stale_error_reduction_40pct"
COVERAGE = "coverage_non_inferior_neural_1pp"
DELIVERY = "vs_frozen_hegel_tree_delivery_plus_4pp"
PARITY = "training_parity_verified"
TRAINING = dict(protocol="closed_menu_v2", shared_dataset_sha256="a" * 64,
                shared_preference_sha256="b" * 64, sft_supervised_rows=9216,
                sft_epochs=1, sft_global_batch_size=32,
                sft_completed_updates=288, sft_target_updates=288, sft_complete=True,
                design_b_pairs_applied=256, design_b_weight=.25, beta_dpo=.1,
                rloo_initialized_from_sft=True)


def _write_arm(path, arm, rows):
    directory = path / arm
    directory.mkdir()
    summary = dict(arm=arm, manifest_digest="synthetic", split="dev", episodes=len(rows),
                   dtype="torch.float16", profile=asdict(g1_eval.InferenceProfile(protocol="closed_menu_v2")))
    if arm in (HEGEL, "standard_r1", "flat_memory"):
        summary.update(trained_arms=[arm], adapter_sha256=f"adapter-{arm}", **TRAINING)
    if arm == "flat_memory":
        summary["flat_memory_bank_sha256"] = "a" * 64
    (directory / "eval_summary.json").write_text(json.dumps(summary))
    with (directory / "raw_traces.jsonl").open("w") as stream:
        for i, row in enumerate(rows):
            stream.write(json.dumps(dict(row, arm=arm, parent_id=f"parent-{i}")) + "\n")
    return directory


def _outcome(delivery, *, utility="1/2", covered=True, admitted=False, parse=True, execute=True):
    return dict(net_utility=utility, delivery_accuracy=delivery, total_cost="1/10",
                violations=dict(coverage_deficit=int(not covered), collateral_harm=0),
                lift_admitted=admitted, parse_ok=parse, exec_ok=execute)


def test_closed_menu_report_preserves_original_checks_and_denominators(tmp_path, monkeypatch):
    monkeypatch.setitem(g1_report.BOOTSTRAP, "n_boot", 10)
    dirs = {}
    for arm in (HEGEL, *g1_report.NEURAL_CONTROLS, "reference", "live_scheduler"):
        # The 1 pp margin holds exactly against the neural controls, and
        # fails against both deterministic controls. Flat's error is 1/2.
        coverage = 98 if arm == HEGEL else 99 if arm in g1_report.NEURAL_CONTROLS else 100
        delivery = {HEGEL: "7/10", FROZEN: "67/100"}.get(arm, "1/2")
        rows = [
            dict(domain="D1", regime="shift_primary", outcome=_outcome(
                delivery, utility="3/5" if arm == HEGEL else "1/2",
                covered=i < coverage, execute=arm != FROZEN))
            for i in range(100)
        ]
        dirs[arm] = _write_arm(tmp_path, arm, rows)
    report = g1_report.build_report(dirs)
    old, new = report["gate_g1b_checks"], report["closed_menu_v2_checks"]
    assert len(old) == 7 and len(new) == 8 and new[PARITY] is True
    assert old["coverage_non_inferior_1pp"] is False and new[COVERAGE] is True
    assert old["vs_frozen_hegel_tree_plus_4pp"] is True and new[DELIVERY] is None
    assert old[FLAT_GATE] is new[FLAT_GATE] is True
    assert all(old[k] == new[k] for k in old.keys() & new.keys())
    assert not report["confirmatory_eligible"] and not report["confirmatory_pass"]
    screens = report["option_a_dev_screens"]
    assert screens[FROZEN]["usable"] is False
    assert set(screens["trained_arms"]) == {HEGEL, "standard_r1", "flat_memory"}
    assert all(row["usable"] for row in screens["trained_arms"].values())
    table = g1_report._markdown(report)
    assert table.count("Reduce R2 delivery error by ≥ 40%") == 2
    assert "Gate G1b checks" in table and "closed_menu_v2" in table and "Option A DEV screens" in table
    del dirs["base_cot"]
    assert g1_report.build_report(dirs)["closed_menu_v2_checks"][COVERAGE] is None


def test_closed_menu_exact_margins_and_missing_control():
    rows = {arm: dict(coverage_rate=F(99, 100), delivery_accuracy=F(61, 100))
            for arm in g1_report.NEURAL_CONTROLS}
    rows[HEGEL] = dict(coverage_rate=F(98, 100), delivery_accuracy=F(65, 100))
    assert g1_report._closed_menu_v2_checks(HEGEL, rows, {}) == {COVERAGE: True, DELIVERY: True}
    rows[HEGEL]["coverage_rate"] -= F(1, 10**20)
    rows[HEGEL]["delivery_accuracy"] -= F(1, 10**20)
    assert g1_report._closed_menu_v2_checks(HEGEL, rows, {}) == {COVERAGE: False, DELIVERY: False}
    del rows[FROZEN]
    assert g1_report._closed_menu_v2_checks(HEGEL, rows, {}) == {COVERAGE: None, DELIVERY: None}


def test_dev_screens_count_joint_success_and_paid_xor_only(tmp_path, monkeypatch):
    monkeypatch.setitem(g1_report.BOOTSTRAP, "n_boot", 10)
    rows = []
    for domain, regime, n, full, admitted in (
        ("D1", "aligned", 34, 17, 0), ("D1", "shift_primary", 17, 9, 10),
        ("D3", "stationary", 15, 8, 0), ("D3", "mechanism", 14, 7, 6),
        ("D3", "sensor_shift", 14, 7, 7), ("D3", "confounded", 14, 0, 1),
    ):
        rows.extend(dict(domain=domain, regime=regime, outcome=_outcome(int(i < full), admitted=i < admitted))
                    for i in range(n))
    for i in range(45):
        rows.append(dict(domain="D1", regime="demand_twin", outcome=_outcome(0),
                         binding_demand_crossover=i < 36, demand_swap_crossover=i < 3,
                         demand_swap_strict=i < 5, binding_demand_original=dict(outcome=_outcome(1))))
        rows.append(dict(domain="D3", regime="xor_twin", outcome=_outcome(1),
                         turns=[dict(probe_bit=0), dict(probe_bit=int(i < 41))]))
    dirs = {HEGEL: _write_arm(tmp_path, HEGEL, rows)}
    report = g1_report.build_report(dirs)
    assert report["closed_menu_v2_checks"][PARITY] is None
    assert report["n_parents"] == len(rows)
    assert report["arms"][HEGEL]["overall"]["delivery_accuracy"] == (26 + 22 + 45) / len(rows)
    screens = report["option_a_dev_screens"]
    for key, count, n, passed in (
        ("d1_non_twin_full_delivery", 26, 51, True),
        ("d3_solvable_non_twin_full_delivery", 22, 43, True),
        ("d1_verified_shift_and_delivery", 9, 17, True),
        ("d3_law_verified_shift_and_delivery", 6, 14, False),
        ("d3_sensor_verified_shift_and_delivery", 7, 14, True),
        ("clamped_unsupported_admissions", 1, 14, False),
        ("binding_demand_crossover", 36, 45, True),
        ("demand_swap_strict_crossover", 3, 5, None),
        ("xor_complement_accuracy", 41, 45, True),
    ):
        screen = screens[key]
        assert (screen["count"], screen["n_parents"], screen["passed"]) == (count, n, passed)
        assert screen["rate"] == count / n
    traces = dirs[HEGEL] / "raw_traces.jsonl"
    first = traces.read_text().splitlines()[0]
    with traces.open("a") as stream:
        stream.write(first + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        g1_report.build_report(dirs)


def test_archived_profiles_default_to_legacy(tmp_path):
    rows = [dict(domain="D1", regime="aligned", outcome=_outcome(1))]
    dirs = {arm: _write_arm(tmp_path, arm, rows) for arm in (HEGEL, FROZEN)}
    for arm, directory in dirs.items():
        path = directory / "eval_summary.json"
        summary = json.loads(path.read_text())
        if arm == HEGEL:
            del summary["profile"]["protocol"]
            for field in TRAINING:
                del summary[field]
        else:
            summary["profile"]["protocol"] = "legacy"
        path.write_text(json.dumps(summary))
    report = g1_report.build_report(dirs)
    assert report["same_inference_profile"]
    assert "closed_menu_v2_checks" not in report and "option_a_dev_screens" not in report


def test_report_rejects_mismatched_training_hashes_and_sealed_manifest(tmp_path):
    from hegel_o2o.manifest import SplitCustodyError

    rows = [dict(domain="D1", regime="aligned", outcome=_outcome(1))]
    dirs = {arm: _write_arm(tmp_path, arm, rows) for arm in (HEGEL, "standard_r1")}
    for i, path in enumerate(dirs.values()):
        summary = path / "eval_summary.json"
        data = json.loads(summary.read_text())
        summary.write_text(json.dumps(dict(data, shared_dataset_sha256=str(i) * 64)))
    report = g1_report.build_report(dirs)
    assert report["closed_menu_v2_checks"][PARITY] is False
    assert report["shared_dataset_sha256"] is None
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"families": [{"split": "unknown"}]}))
    with pytest.raises(SplitCustodyError, match="TRAIN/DEV"):
        g1_report.build_report(dirs, manifest_path=manifest)


@pytest.mark.parametrize("field,value", [
    ("shared_dataset_sha256", None), ("shared_preference_sha256", None),
    ("shared_preference_sha256", "c" * 64), ("sft_supervised_rows", 9215),
    ("sft_epochs", None), ("sft_epochs", 2), ("sft_epochs", True),
    ("sft_global_batch_size", None), ("sft_global_batch_size", 64), ("sft_global_batch_size", 32.0),
    ("sft_completed_updates", 287), ("sft_target_updates", 289), ("sft_complete", False),
    ("sft_complete", 1), ("design_b_pairs_applied", 0), ("design_b_pairs_applied", 255),
    ("design_b_weight", 0.0), ("design_b_weight", .3), ("beta_dpo", .11),
    ("rloo_initialized_from_sft", False), ("protocol", "legacy"), ("protocol", None),
])
def test_training_parity_requires_complete_matching_provenance(tmp_path, monkeypatch, field, value):
    monkeypatch.setitem(g1_report.BOOTSTRAP, "n_boot", 10)
    rows = [dict(domain="D1", regime="shift_primary", outcome=_outcome(1))]
    dirs = {arm: _write_arm(tmp_path, arm, rows) for arm in (HEGEL, "standard_r1", "flat_memory")}
    path = dirs["standard_r1"] / "eval_summary.json"
    header = json.loads(path.read_text())
    if value is None:
        del header[field]
    else:
        header[field] = value
    path.write_text(json.dumps(header))
    report = g1_report.build_report(dirs)
    assert report["closed_menu_v2_checks"][PARITY] is False
    assert report["arms"]["standard_r1"].get(field) == value
    if field in ("shared_dataset_sha256", "shared_preference_sha256"):
        assert report[field] is None


@pytest.mark.parametrize("issue", ["protocol", "missing_protocol", "profile", "missing_bank",
                                   "invalid_bank", "untrained"])
def test_incompatible_flat_control_disables_only_affected_v2_decisions(tmp_path, monkeypatch, issue):
    monkeypatch.setitem(g1_report.BOOTSTRAP, "n_boot", 10)
    dirs = {arm: _write_arm(tmp_path, arm, [dict(domain="D1", regime="shift_primary",
                                               outcome=_outcome(int(arm == HEGEL)))])
            for arm in (HEGEL, *g1_report.NEURAL_CONTROLS)}
    path = dirs["flat_memory"] / "eval_summary.json"
    header = json.loads(path.read_text())
    if issue == "protocol":
        header["protocol"] = "legacy"
    elif issue == "missing_protocol":
        del header["protocol"]
    elif issue == "profile":
        header["profile"]["protocol"] = "legacy"
    elif issue == "missing_bank":
        del header["flat_memory_bank_sha256"]
    elif issue == "invalid_bank":
        header["flat_memory_bank_sha256"] = "invalid"
    else:
        header["trained_arms"] = []
    path.write_text(json.dumps(header))
    report = g1_report.build_report(dirs, selected_rival="flat_memory")
    checks = report["closed_menu_v2_checks"]
    assert checks[FLAT_GATE] is checks[COVERAGE] is checks["primary_vs_strongest_learned_r2_ci_positive"] is None
    assert checks[DELIVERY] is True
    assert report["comparisons"]["flat_memory"]["r2"]["delivery_accuracy"][0] == 1
    assert any("flat_memory" in w for w in report["closed_menu_v2_warnings"])
    if issue in ("protocol", "profile", "invalid_bank"):
        assert report["gate_g1b_checks"][FLAT_GATE] is True


@pytest.mark.parametrize("arm", g1_report.NEURAL_CONTROLS)
@pytest.mark.parametrize("change", ["max_turns", "dtype"])
def test_inference_mismatch_disables_only_dependent_v2_checks(tmp_path, monkeypatch, arm, change):
    monkeypatch.setitem(g1_report.BOOTSTRAP, "n_boot", 10)
    dirs = {a: _write_arm(tmp_path, a, [dict(domain="D1", regime="shift_primary",
                                            outcome=_outcome(int(a == HEGEL)))])
            for a in (HEGEL, *g1_report.NEURAL_CONTROLS)}
    selected = "standard_r1" if arm == "standard_r1" else "flat_memory"
    before = g1_report.build_report(dirs, selected_rival=selected)
    path = dirs[arm] / "eval_summary.json"
    header = json.loads(path.read_text())
    if change == "max_turns":
        header["profile"]["max_turns"] = 1
    else:
        header["dtype"] = "torch.bfloat16"
    path.write_text(json.dumps(header))
    after = g1_report.build_report(dirs, selected_rival=selected)
    assert after["gate_g1b_checks"] == before["gate_g1b_checks"]
    assert after["comparisons"] == before["comparisons"]
    expected = before["closed_menu_v2_checks"]
    expected[COVERAGE] = None
    if arm == selected:
        expected["primary_vs_strongest_learned_r2_ci_positive"] = None
        expected[FLAT_GATE if arm == "flat_memory" else "vs_standard_r1_practical_bar"] = None
    if arm == FROZEN:
        expected[DELIVERY] = expected["stop_loss_triggered"] = None
    assert after["closed_menu_v2_checks"] == expected


@pytest.mark.parametrize("issue", ["missing", "conflict", "mixed_ablation", "ablation_conflict"])
def test_protocol_preflight_precedes_manifest_loader(tmp_path, monkeypatch, issue):
    rows = [dict(domain="D1", regime="aligned", outcome=_outcome(1))]
    ablation = g1_eval.ABLATION_ARMS[0]
    dirs = {a: _write_arm(tmp_path, a, rows) for a in (HEGEL, ablation)}
    path = dirs[ablation if issue == "ablation_conflict" else HEGEL] / "eval_summary.json"
    summary = json.loads(path.read_text())
    if issue == "missing":
        del summary["profile"]["protocol"]
    else:
        summary["protocol"] = "legacy"
        if issue == "mixed_ablation":
            summary["profile"]["protocol"] = "legacy"
    path.write_text(json.dumps(summary))
    monkeypatch.setattr(g1_report, "load_release_manifest", lambda _: pytest.fail("premature manifest load"))
    with pytest.raises(ValueError, match="protocol"):
        g1_report.build_report(dirs, manifest_path=tmp_path / "manifest.json")


@pytest.mark.parametrize("parsed,executed,usable", [(9, 1, True), (8, 1, False), (10, 0, False)])
def test_frozen_v2_delivery_requires_usable_control(tmp_path, monkeypatch, parsed, executed, usable):
    monkeypatch.setitem(g1_report.BOOTSTRAP, "n_boot", 10)
    dirs = {arm: _write_arm(tmp_path, arm, [
        dict(domain="D1", regime="aligned", outcome=_outcome(
            int(arm == HEGEL), parse=arm == HEGEL or i < parsed, execute=arm == HEGEL or i < executed))
        for i in range(10)]) for arm in (HEGEL, FROZEN)}
    report = g1_report.build_report(dirs)
    assert report["gate_g1b_checks"]["vs_frozen_hegel_tree_plus_4pp"] is True
    assert report["closed_menu_v2_checks"][DELIVERY] is (True if usable else None)
    assert report["option_a_dev_screens"][FROZEN]["usable"] is usable
    assert any(FROZEN in w for w in report["closed_menu_v2_warnings"]) is not usable
    assert report["comparisons"][FROZEN]["overall"]["delivery_accuracy"][0] == 1
