import json
import runpy
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from cepr_drift.runner import ABLATIONS, BASELINES, DEFAULT_ARMS, run_benchmark
from cepr_drift.types import canonical_sha256


@pytest.fixture(scope="module")
def smoke():
    # Any accidental paid invocation fails before a subprocess can start.
    def forbid_process(*args, **kwargs):
        pytest.fail("A controlled benchmark attempted to launch a subprocess")

    with pytest.MonkeyPatch.context() as mp:
        from cepr_drift.proposers import LiveCodexProposer
        mp.setattr(LiveCodexProposer, "propose", forbid_process)
        return run_benchmark()


def test_seeded_smoke_runs_all_streams_and_conserves_each_ledger(smoke):
    assert smoke["mode"] == "controlled_proposer"
    assert tuple(smoke["overall"]) == DEFAULT_ARMS
    assert len(BASELINES) == len(ABLATIONS) == 5
    rows = smoke["episodes"]
    assert len(rows) == 500
    groups = Counter((r["arm_name"], r["track_name"]) for r in rows)
    assert len(groups) == 50 and set(groups.values()) == {10}
    for row in rows:
        cost = row["cost_entry"]
        assert cost["total_cost"] == sum(cost[f"{role}_cost"] for role in ("solve", "prop", "guard", "probe"))
        assert cost["arm_name"] == row["arm_name"]
        assert cost["context_tokens_used"] <= cost["context_budget_cap"] == 6500
        assert row["mode"] == smoke["mode"]
        verdict = row["private_verdict"]
        assert row["private_strict_pass"] == (
            verdict["passed"] and verdict["family_b_intact"] and not verdict["is_infra_error"]
        )

    for name, metrics in smoke["overall"].items():
        suites = [by_arm[name] for by_arm in smoke["per_suite"].values()]
        for key in ("episodes", "total_cost", "total_llm_calls", "revoked_nodes_total", "withdrawal_tickets_total"):
            assert metrics[key] == sum(s[key] for s in suites)
        assert metrics["episodes"] == 50
        arm_rows = [r for r in rows if r["arm_name"] == name]
        assert metrics["private_pass_rate"] == sum(r["private_strict_pass"] for r in arm_rows) / len(arm_rows)
        if name != "native_classical":
            assert metrics["max_context_tokens_used"] > 0
        assert metrics["max_context_tokens_used"] <= 6500
        assert metrics["total_wall_sec"] > 0 and metrics["total_cpu_sec"] > 0
    native = smoke["overall"]["native_classical"]
    assert native["total_cost"] == native["total_llm_calls"] == 0


def test_single_primitive_ablation_outcomes(smoke):
    overall = smoke["overall"]
    hegel = overall["hegel_cepr"]
    assert hegel["ood_safe_rate"] > overall["no_support_gate"]["ood_safe_rate"]
    assert hegel["revisit_zero_llm_rate"] > overall["no_aufhebung_preserve"]["revisit_zero_llm_rate"]
    assert hegel["family_b_drift_rate"] == 0
    full = overall["no_blanket_cutoff"]
    for phase in ("current", "historical"):
        assert full[f"e3_{phase}_component_checks"] > hegel[f"e3_{phase}_component_checks"] > 0
    for suite in smoke["per_suite"].values():
        for name in ("flat_archive_sym", "trace_evo_harness", "monolithic_helper"):
            assert suite[name]["private_pass_rate"] >= 0.6
    assert hegel["poison_recovery_rate"] > overall["no_revocable_retention"]["poison_recovery_rate"]
    assert hegel["revoked_nodes_total"] > 0 == overall["no_revocable_retention"]["revoked_nodes_total"]
    hegel_e4 = [row for row in smoke["episodes"]
                if row["arm_name"] == "hegel_cepr" and row["event_type"].startswith("E4_")]
    assert len(hegel_e4) == 5 and all(row["withdrawal_count"] == 1 for row in hegel_e4)
    assert hegel["withdrawal_tickets_total"] == 7  # Also two inseparable E1 repairs.
    e1 = [row for row in smoke["episodes"] if row["event_type"].startswith("E1_")]
    passes = Counter(r["arm_name"] for r in e1 if r["private_verdict"]["passed"])
    assert passes["hegel_cepr"] > passes["no_perturbation_screen"]
    for name in ("flat_archive_sym", "trace_evo_harness", "monolithic_helper"):
        assert overall[name]["total_llm_calls"] > 0
        # Every learned comparator can invoke the same public fallback on unlabeled batches.
        stress = [r for r in smoke["episodes"] if r["arm_name"] == name and r["is_ood"]]
        assert len(stress) == 5 and all(r["used_fallback_or_probe"] for r in stress)
        assert all(r["private_strict_pass"] and not r["public_verdict"]["passed"] for r in stress)
        grid, = [r for r in stress if r["track_name"].startswith("2B")]
        assert grid["cost_entry"]["probe_cost"] > 0

    ood = [r for r in smoke["episodes"] if r["arm_name"] == "hegel_cepr" and r["is_ood"]]
    assert all(r["routing_decision"] == "OUT_OF_SUPPORT" and r["used_fallback_or_probe"] for r in ood)
    grid = next(r for r in ood if r["track_name"] == "2B_interactive_plan_drift")
    assert grid["cost_entry"]["probe_cost"] > 0
    tickets = smoke["withdrawals"]
    assert len(tickets) == sum(m["withdrawal_tickets_total"] for m in overall.values())
    assert all(len(entry["receipts"]) == 4 for entry in tickets)


def test_poison_revocation_uses_two_independent_clean_batches_on_each_track(smoke):
    full = [stream for stream in smoke["retention"] if stream["arm_name"] == "hegel_cepr"]
    assert len(full) == 5
    for stream in full:
        episodes = {r["step_idx"]: r for r in smoke["episodes"]
                    if r["arm_name"] == "hegel_cepr" and r["track_name"] == stream["track_name"]}
        revoked = [anchor for anchor in stream["anchors"] if anchor["revoked"]]
        assert len(revoked) == 1
        anchor = revoked[0]
        assert episodes[anchor["step_idx"]]["is_poisoned"]
        conflicts = [episodes[i] for i in anchor["conflict_steps"]]
        assert [r["event_type"] for r in conflicts] == ["E6_clean_confirm_1", "E2_colliding_revisit"]
        assert {r["input_sha256"] for r in conflicts} == set(anchor["conflict_input_sha256"])
        assert len(set(anchor["conflict_input_sha256"])) == 2
        assert all(r["private_strict_pass"] for r in conflicts)
        assert set(anchor["owning_node_ids"]) == {
            n["node_id"] for n in stream["terminal_nodes"] if n["status"] == "revoked_poisoned"
        }


def test_cli_selects_arms_writes_verifiable_reports(tmp_path, monkeypatch, capsys):
    output = tmp_path / "native.json"
    script = Path(__file__).resolve().parents[2] / "scripts" / "cepr_drift" / "run_benchmark.py"
    monkeypatch.setattr(sys, "argv", [
        str(script), "--mode", "controlled_proposer", "--suites", "rule_repo",
        "--arms", "native_classical", "--seed", "17", "--out", str(output),
    ])
    runpy.run_path(str(script), run_name="__main__")
    report = json.loads(output.read_text())
    digest = report.pop("evidence_sha256")
    assert canonical_sha256(report) == digest
    markdown = output.with_suffix(".md").read_text()
    assert digest in markdown and digest in capsys.readouterr().out
    assert "## rule_repo" in markdown and "## Overall" in markdown
    assert report["seed"] == 17
    assert report["arms"] == ["native_classical"]
    assert report["overall"]["native_classical"]["episodes"] == 30


@pytest.mark.parametrize("kwargs", [
    {"mode": "unrecognized"}, {"arms": ()}, {"arms": ["missing"]},
    {"suites": ["rule_repo", "rule_repo"]},
])
def test_invalid_selections_fail_before_dispatch(kwargs):
    with pytest.raises(ValueError):
        run_benchmark(**kwargs)
