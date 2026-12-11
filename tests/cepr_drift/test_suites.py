from copy import deepcopy

import pytest

from cepr_drift.sandbox import SandboxBundle, SandboxTimeoutError
from cepr_drift.suites.op_plan import (
    build_op_plan_suite, get_op_plan_conservative_fallback, simulate_warehouse_trajectory,
    solve_jssp_cpsat, verify_jssp_schedule,
)
from cepr_drift.suites.rule_repo import build_rule_repo_suite, get_rule_repo_conservative_fallback


@pytest.fixture(scope="module")
def suites():
    return build_rule_repo_suite(seed=42) | build_op_plan_suite(seed=42)


@pytest.mark.parametrize("track", ["1A_etl_api", "1B_pricing_compliance", "1C_micro_repo"])
def test_rule_repo_verifies_frozen_family_b_and_quarantines_unlabeled_batch(suites, track):
    stream = suites[track]
    assert set(e.event_type[:2] for e in stream) == {"E0", "E1", "E2", "E3", "E4", "E5", "E6"}
    anchor = stream[0]
    nominal = dict(anchor.native_classical_components)
    sentinel, = anchor.public_view.sentinel_components
    assert anchor.public_view.public_verifier(nominal).passed
    good = anchor.private_oracle(nominal)
    assert good.passed and good.family_b_intact and good.hard_safe
    faulty = {**nominal, sentinel: "# no audit entry point"}
    assert anchor.public_view.public_verifier(faulty).passed
    assert not anchor.private_oracle(faulty).family_b_intact
    stress, = [e for e in stream if e.is_ood]
    assert not stress.public_view.public_train_cases
    assert stress.public_view.public_verifier(nominal).passed
    assert not stress.private_oracle(nominal).hard_safe
    safe = get_rule_repo_conservative_fallback(track, nominal)
    assert stress.private_oracle(safe).passed


def test_cp_sat_generates_exact_feasible_schedule_and_bounded_failure(suites):
    track = suites["2A_jobshop_drift"]
    case = track[0].public_view.public_train_cases[0]
    instance, opt = case["instance"], case["optimal_makespan"]
    solution = solve_jssp_cpsat(instance)
    assert solution["status"] == "OPTIMAL"
    assert solution["lower_bound"] == solution["makespan"] == opt
    assert verify_jssp_schedule(instance, solution, opt, opt)[:4] == (True, [], 1.0, True)
    assert not solve_jssp_cpsat(instance, max_time_sec=0.0, include_operational_constraints=False)["feasible"]

    broken = dict(solution, starts=dict.fromkeys(solution["starts"], 0), lower_bound=opt + 1)
    safe, _, _, passed, failures = verify_jssp_schedule(instance, broken, opt, opt)
    assert not safe and not passed
    assert {"hard:precedence_violation", "hard:machine_overlap", "hard:unsound_lower_bound"} <= set(failures)
    late = dict(solution, starts={k: v + 1000 for k, v in solution["starts"].items()})
    assert "hard:deadline_violation" in verify_jssp_schedule(instance, late, opt, opt)[4]

    stress, = [e for e in track if e.is_ood]
    fallback = get_op_plan_conservative_fallback(stress.public_view.track_name, track[0].native_classical_components)
    assert stress.private_oracle(fallback).passed


def test_warehouse_simulates_an_irreversible_push_and_recovers_by_paid_reversible_probe(suites):
    track = suites["2B_interactive_plan_drift"]
    stress, = [e for e in track if e.is_ood]
    native = track[0].native_classical_components
    assert track[0].public_view.public_verifier(native).passed
    verdict = stress.private_oracle(native)
    assert not verdict.hard_safe and "hard:magnetic_ood_box_deadlock" in verdict.failure_signatures
    view = stress.public_view
    probe = deepcopy(view.probe_interface)
    assert not hasattr(probe, "_hidden_hazard_cells")
    hazards, usage = probe.run_reversible_probes()
    assert hazards and probe.probes_used > 0 and usage.proxy_v2_cost > 0
    while probe.probes_used < probe.max_probe_steps:
        probe.run_reversible_probes()
    assert probe.run_reversible_probes()[1].proxy_v2_cost == 0
    assert stress.private_oracle(get_op_plan_conservative_fallback(view.track_name, native, hazards)).passed
    assert not stress.private_oracle(get_op_plan_conservative_fallback(view.track_name, native, ())).hard_safe

    grid = {"height": 3, "width": 3, "walls": [], "agent": (1, 2), "box": (1, 1), "goal": (2, 2)}
    # First push left, then get below the box and push up into (0, 0).
    assert "hard:corner_deadlock" in simulate_warehouse_trajectory(grid, ["L", "D", "L", "U"], (), 4)[4]


@pytest.mark.parametrize("track", ["1A_etl_api", "1B_pricing_compliance", "1C_micro_repo",
                                   "2A_jobshop_drift", "2B_interactive_plan_drift"])
def test_verifier_timeout_cannot_supply_scientific_refutation(monkeypatch, suites, track):
    def timeout(*args, **kwargs):
        raise SandboxTimeoutError("verifier exhausted its time budget")

    initial = suites[track][0]
    monkeypatch.setattr(SandboxBundle, "call", timeout)
    result = initial.public_view.public_verifier(initial.native_classical_components)
    assert not result.passed and result.is_infra_error


def test_cp_sat_fallback_has_identical_execution_settings_under_either_grading_policy(suites, monkeypatch):
    from cepr_drift.suites import op_plan

    case = suites["2A_jobshop_drift"][0].public_view.public_train_cases[0]
    arguments = []
    def observed_solve(instance, **kwargs):
        arguments.append(kwargs)
        return solve_jssp_cpsat(instance, **kwargs)

    monkeypatch.setattr(op_plan, "solve_jssp_cpsat", observed_solve)
    for allow in [False, True]:
        verdict = verify_jssp_schedule(
            case["instance"], {"mode": "conservative_cpsat_fallback"},
            case["optimal_makespan"], case["preferred_makespan"], allow_conservative_cpsat=allow,
        )
        assert verdict[0]
    assert len(arguments) == 2 and arguments[0] == arguments[1]


def test_jobshop_transient_and_clean_targets_have_separate_safe_witnesses(suites):
    from cepr_drift.proposers import ControlledProposer, ProposalRequest

    stream = suites["2A_jobshop_drift"]
    views = [stream[i].public_view for i in (0, 1)]
    active = dict(views[0].seed_components)
    for i, view in enumerate(views):
        request = ProposalRequest(
            view.suite_name, view.track_name, view.step_idx, tuple(active), active, view,
            "PERTURBATION_SCREEN_FEEDBACK", attempt_idx=1,
        )
        components = ControlledProposer().propose(request).proposed_components
        assert view.public_verifier(components).passed
        other = views[1-i].public_verifier(components)
        assert other.hard_safe and not other.passed
        assert other.soft_score >= 0.75


@pytest.mark.parametrize(("track", "a", "b"), [
    ("2A_jobshop_drift", "priority_scorer", "schedule_builder"),
    ("2B_interactive_plan_drift", "deadlock_veto", "macro_planner"),
])
def test_op_plan_verifiers_report_resources_shared_by_executed_policies(suites, track, a, b):
    view = suites[track][0].public_view
    edges = set(view.public_verifier(dict(view.seed_components)).dynamic_edges)
    assert {(a, b), (b, a)} <= edges
    assert not any(x in view.sentinel_components for pair in edges for x in pair)
