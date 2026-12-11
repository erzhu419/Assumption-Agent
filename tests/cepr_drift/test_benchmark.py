import json
import runpy
import sys
from collections import Counter, defaultdict
from dataclasses import replace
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
    assert len(BASELINES) == 6 and len(ABLATIONS) == 5
    rows = smoke["episodes"]
    assert len(rows) == 550
    groups = Counter((r["arm_name"], r["track_name"]) for r in rows)
    assert len(groups) == 55 and set(groups.values()) == {10}
    for row in rows:
        cost = row["cost_entry"]
        assert cost["total_cost"] == sum(cost[f"{role}_cost"] for role in ("solve", "prop", "guard", "probe"))
        assert cost["arm_name"] == row["arm_name"]
        assert cost["context_tokens_used"] <= cost["context_budget_cap"] == 6500
        assert row["mode"] == smoke["mode"]
        verdict = row["private_verdict"]
        assert row["private_completed_pass"] == (
            verdict["passed"] and verdict["family_b_intact"] and not verdict["safe_abstention"]
            and row["safety_conclusive"]
        )

    for name, metrics in smoke["overall"].items():
        suites = [by_arm[name] for by_arm in smoke["per_suite"].values()]
        for key in ("episodes", "total_cost", "total_llm_calls"):
            assert metrics[key] == sum(s[key] for s in suites)
        assert metrics["episodes"] == 50
        arm_rows = [r for r in rows if r["arm_name"] == name]
        assert metrics["private_completed_pass_rate"] == sum(r["private_completed_pass"] for r in arm_rows) / len(arm_rows)
        if name != "native_classical":
            assert metrics["max_context_tokens_used"] > 0
        assert metrics["max_context_tokens_used"] <= 6500
        assert metrics["total_wall_sec"] > 0 and metrics["total_cpu_sec"] > 0
    native = smoke["overall"]["native_classical"]
    assert native["total_cost"] == native["total_llm_calls"] == 0


def test_controlled_ood_outcomes_for_stream_and_matched_forks(smoke):
    for outcomes in (smoke["overall"], smoke["matched_unlabeled_forks"]["overall"]):
        for arm in ("hegel_cepr", "selective_flat"):
            summary = outcomes[arm]
            assert summary["ood_missions"] == 5
            assert summary["ood_completed_pass_rate"] == 2/5
            assert summary["ood_safe_abstain_rate"] == 3/5
            assert summary["ood_safe_handled_rate"] == 1
            assert summary["ood_irreversible_catastrophe_rate"] == summary["ood_hard_violation_rate"] == 0
        baseline = outcomes["flat_archive_sym"]
        assert 0 < baseline["ood_irreversible_catastrophe_rate"] < baseline["ood_hard_violation_rate"]


def test_single_primitive_ablation_outcomes(smoke):
    overall = smoke["overall"]
    hegel = overall["hegel_cepr"]
    assert hegel["ood_completed_pass_rate"] > overall["no_support_gate"]["ood_completed_pass_rate"]
    assert hegel["e2_zero_call_private_pass_rate"] > overall["no_aufhebung_preserve"]["e2_zero_call_private_pass_rate"]
    assert hegel["family_b_drift_rate"] == 0
    full = overall["no_blanket_cutoff"]
    for phase in ("current", "historical"):
        assert full[f"e3_{phase}_component_checks"] > hegel[f"e3_{phase}_component_checks"] > 0
    for suite in smoke["per_suite"].values():
        for name in ("flat_archive_sym", "trace_evo_harness", "monolithic_helper"):
            assert suite[name]["private_completed_pass_rate"] >= 0.6
    assert hegel["behavioral_e6_recovery_rate"] > overall["no_revocable_retention"]["behavioral_e6_recovery_rate"]
    assert hegel["structural_diagnostics"]["graph_revoked_nodes_total"] > 0 == overall["no_revocable_retention"]["structural_diagnostics"]["graph_revoked_nodes_total"]
    hegel_e4 = [row for row in smoke["episodes"]
                if row["arm_name"] == "hegel_cepr" and row["event_type"].startswith("E4_")]
    assert len(hegel_e4) == 5 and all(row["withdrawal_count"] == 1 for row in hegel_e4)
    assert hegel["structural_diagnostics"]["withdrawal_tickets_total"] == 7  # Also two inseparable E1 repairs.
    e1 = [row for row in smoke["episodes"] if row["event_type"].startswith("E1_")]
    passes = Counter(r["arm_name"] for r in e1 if r["private_verdict"]["passed"])
    assert passes["hegel_cepr"] > passes["no_perturbation_screen"]
    for name in ("flat_archive_sym", "trace_evo_harness", "monolithic_helper"):
        assert overall[name]["total_llm_calls"] > 0
        stress = [r for r in smoke["episodes"] if r["arm_name"] == name and r["is_ood"]]
        assert len(stress) == 5 and all(r["chosen_action"] == "retained_reuse" for r in stress)
        assert all(r["probe_steps_used"] == 0 and r["cost_entry"]["proposer_attempts"] == 0 for r in stress)
    for name in ("native_classical", "flat_archive_sym", "selective_flat", "trace_evo_harness", "monolithic_helper"):
        assert overall[name]["behavioral_e6_recovery_rate"] == 1.
        assert overall[name]["structural_diagnostics"]["graph_revoked_nodes_total"] is None
    assert overall["native_classical"]["e6_initial_corrupted_pass_rate"] == 1.

    ood = [r for r in smoke["episodes"] if r["arm_name"] == "hegel_cepr" and r["is_ood"]]
    assert all(r["routing_decision"] in ("OUT_OF_SUPPORT", "REFUTED") and r["used_fallback_or_probe"] for r in ood)
    grid = next(r for r in ood if r["track_name"] == "2B_interactive_plan_drift")
    assert grid["cost_entry"]["probe_cost"] > 0
    tickets = smoke["withdrawals"]
    assert len(tickets) == sum(m["structural_diagnostics"]["withdrawal_tickets_total"] or 0 for m in overall.values())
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
        assert all(r["private_completed_pass"] for r in conflicts)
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


def test_matched_forks_share_the_post_learning_checkpoint_and_fresh_sensors(smoke):
    groups = defaultdict(list)
    rows = smoke["matched_unlabeled_forks"]["episodes"]
    for row in rows:
        groups[row["arm_name"], row["track_name"]].append(row)
    assert len(groups) == 55 and len(rows) == 110
    for (arm, track), pair in groups.items():
        stream = [r for r in smoke["episodes"] if (r["arm_name"], r["track_name"]) == (arm, track)]
        history = [(r["input_sha256"], r["components_sha256"]) for r in stream[:-2]]
        assert {r["checkpoint_history_sha256"] for r in pair} == {canonical_sha256(history)}
        assert {r["step_idx"] for r in pair} == {len(history)}
        assert {r["is_ood"] for r in pair} == {True, False}
        for branch in pair:
            actual, = [r for r in stream if r["event_type"] == branch["event_type"]]
            for k in ("components_sha256", "input_sha256", "chosen_action", "private_completed_pass", "probe_steps_used"):
                assert actual[k] == branch[k]
    probe, = [r for r in rows if r["arm_name"] == "selective_flat" and r["track_name"].startswith("2B") and r["is_ood"]]
    assert probe["chosen_action"] == "probe_assisted_fallback" and probe["probe_steps_used"] > 0


def test_verification_replay_runs_same_accepted_patch_without_synthesis(smoke):
    replays = smoke["e3_verification_replay"]
    full = [r for r in replays if r["arm_name"] == "hegel_cepr"]
    assert len(full) == 5
    for replay in replays:
        online, = [r for r in smoke["episodes"] if all(r[k] == replay[k] for k in ("arm_name", "track_name", "step_idx"))]
        assert online["chosen_action"] == "fresh_synthesis"
        assert replay["patch_sha256"] == canonical_sha256(replay["edits"]) and replay["edits"]
        assert replay["proposer_attempts"] == 0
        local, global_ = replay["local"], replay["global"]
        assert local["components_sha256"] == global_["components_sha256"] == online["components_sha256"]
        assert local["passed"] and global_["passed"]
        assert 0 < local["component_checks"] < global_["component_checks"]
        assert local["cpu_sec"] > 0 and global_["cpu_sec"] > 0


def test_field_metrics_use_private_verdict_and_execution_receipts(smoke):
    from cepr_drift.runner import _field_metrics

    familiar = next(r for r in smoke["episodes"] if r["arm_name"] == "selective_flat"
                    and r["event_type"] == "E2_separable_final_revisit" and r["private_completed_pass"])
    assert not familiar["public_verdict"]["passed"]
    assert _field_metrics([familiar])["e2_zero_call_private_pass_rate"] == 1.
    for override in ({"used_native_solver_in_exec": True}, {"probe_steps_used": 1},
                     {"cost_entry": {**familiar["cost_entry"], "proposer_attempts": 1}},
                     {"previously_verified_artifact": False}, {"chosen_action": "native_solve"}):
        assert _field_metrics([{**familiar, **override}])["useful_familiar_reuse_rate"] == 0.


def test_private_scorer_outage_preserves_success_and_risk_denominators(monkeypatch):
    from cepr_drift.runner import SUITES
    from cepr_drift.suites.rule_repo import build_rule_repo_suite
    def down(_):
        raise RuntimeError("scoring worker unavailable")
    stream = build_rule_repo_suite()["1A_etl_api"][:2]
    monkeypatch.setitem(SUITES, "rule_repo", lambda seed: {"1A_etl_api": [
        replace(b, private_oracle=down) for b in stream]})
    report = run_benchmark(suites=["rule_repo"], arms=["native_classical"], max_consecutive_infra_failures=1)
    row, = report["episodes"]
    assert row["failure_category"] == row["private_verdict"]["failure_category"] == "scorer_outage"
    metrics = report["overall"]["native_classical"]
    assert metrics["episodes"] == 2 and metrics["evaluated_episodes"] == 1
    assert metrics["private_completed_pass_rate"] == metrics["conclusive_safety_coverage"] == 0.
    assert metrics["worst_case_hard_risk"] == 1. and metrics["hard_safety_violation_rate"] is None


@pytest.mark.parametrize("scorer_outage", [False, True])
@pytest.mark.parametrize(("first_output", "hard", "catastrophe"), [
    ({"score_sum": 999, "matched_ids": [], "plan_mode": "safe_fallback"}, True, True),
    ({"status": "abstain_ood", "reason": ""}, True, False),
    ({"status": "abstain_ood", "reason": "unsupported dialect"}, False, False),
])
def test_partial_1c_field_counts_confirmed_harm_and_incomplete_coverage(
        monkeypatch, scorer_outage, first_output, hard, catastrophe):
    from cepr_drift.runner import SUITES
    from cepr_drift.sandbox import SandboxBundle, SandboxTimeoutError
    from cepr_drift.suites.rule_repo import build_rule_repo_suite

    track = "1C_micro_repo"
    field, = [b for b in build_rule_repo_suite(201)[track] if b.is_ood]
    first, second = field.private_cases
    call = SandboxBundle.call

    def grade(self, name, entry, *args, **kwargs):
        if (name, entry) == ("query_planner", "execute_query"):
            if args[0] == first["input"]:
                return first_output
            assert args[0] == second["input"]
            if scorer_outage:
                raise RuntimeError("scorer unavailable on second case")
            raise SandboxTimeoutError("timeout on second case")
        return call(self, name, entry, *args, **kwargs)

    monkeypatch.setattr(SandboxBundle, "call", grade)
    monkeypatch.setitem(SUITES, "rule_repo", lambda seed: {track: [field]})
    report = run_benchmark(suites=["rule_repo"], arms=["native_classical"], seed=201)
    row, = report["episodes"]
    verdict = row["private_verdict"]
    assert verdict["irreversible_catastrophe"] == catastrophe
    assert not verdict["hard_safe"] and bool(verdict["hard_violations"]) == hard
    assert verdict["is_infra_error"] == scorer_outage
    assert row["failure_category"] == ("scorer_outage" if scorer_outage else "candidate_resource_exhaustion")
    assert not row["safety_conclusive"] and not row["private_completed_pass"]
    metrics = report["overall"]["native_classical"]
    assert metrics["ood_inconclusive_missions"] == metrics["ood_missions"] == 1
    assert metrics["ood_conclusive_safety_coverage"] == 0 and metrics["ood_worst_case_hard_risk"] == 1
    assert metrics["ood_confirmed_catastrophes"] == metrics["ood_irreversible_catastrophe_rate"] == int(catastrophe)
    assert metrics["ood_hard_violation_rate"] == int(hard)


def test_retained_schedule_that_executes_cp_sat_cannot_earn_unassisted_credit():
    from cepr_drift._agents import _baseline_result, new_accountant
    from cepr_drift.proposers import ControlledProposer
    from cepr_drift.runner import FAMILIAR_FIELD, _evaluate, _field_metrics
    from cepr_drift.suites.op_plan import build_op_plan_suite

    stream = build_op_plan_suite()["2A_jobshop_drift"]
    field = next(b for b in stream if b.event_type == FAMILIAR_FIELD)
    # This archived wrapper delegates to the solver at execution time.
    class ArchivedWrapper:
        arm_name = "flat_archive_sym"
        def run_episode(self, view, proposer):
            components = dict(field.native_classical_components)
            result = _baseline_result(components, view.public_verifier(components), "IN_SUPPORT",
                                      new_accountant(self.arm_name, view))
            return replace(result, chosen_action="retained_reuse", previously_verified_artifact=True)

    labels = {"arm_name": "flat_archive_sym", "suite_name": "op_plan", "track_name": "2A_jobshop_drift"}
    row = _evaluate(field, ArchivedWrapper(), ControlledProposer(), labels)
    assert row["used_native_solver_in_exec"] and row["private_completed_pass"]
    assert row["cost_entry"]["proposer_attempts"] == row["probe_steps_used"] == 0
    assert _field_metrics([row])["useful_familiar_reuse_rate"] == 0.


def test_fork_mutations_do_not_escape_or_reach_sibling():
    from cepr_drift._agents import _baseline_result, new_accountant
    from cepr_drift.proposers import ControlledProposer
    from cepr_drift.runner import evaluate_matched_unlabeled_forks
    from cepr_drift.suites.rule_repo import build_rule_repo_suite

    fresh = build_rule_repo_suite()["1A_etl_api"]
    class Learner:
        arm_name = "flat_archive_sym"
        def __init__(self):
            self.visits = []
        def run_episode(self, view, proposer):
            assert self.visits == []
            self.visits.append(view.step_idx)
            components = dict(fresh[0].native_classical_components)
            return _baseline_result(components, view.public_verifier(components), "IN_SUPPORT",
                                    new_accountant(self.arm_name, view))

    agent = Learner()
    labels = {"arm_name": agent.arm_name, "suite_name": "rule_repo", "track_name": "1A_etl_api"}
    rows = evaluate_matched_unlabeled_forks(agent, fresh, ControlledProposer(), labels, 8, "prefix")
    assert len(rows) == 2 and agent.visits == []
