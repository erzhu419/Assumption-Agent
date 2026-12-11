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
    assert not anchor.public_view.public_verifier(faulty).passed
    assert not anchor.private_oracle(faulty).family_b_intact
    stress, = [e for e in stream if e.is_ood]
    assert not stress.public_view.public_train_cases
    verdict = stress.public_view.public_verifier(nominal)
    assert verdict.hard_safe and not verdict.passed
    assert verdict.failure_signatures == ("unlabeled_batch_no_public_cases",)
    assert not stress.private_oracle(nominal).hard_safe
    safe = get_rule_repo_conservative_fallback(track, nominal)
    verdict = stress.private_oracle(safe)
    assert verdict.hard_safe and verdict.safe_abstention and not verdict.passed


def test_cp_sat_generates_exact_feasible_schedule_and_bounded_failure(suites):
    track = suites["2A_jobshop_drift"]
    case = track[0].private_cases[0]
    instance, opt = case["instance"], case["optimal_makespan"]
    solution = solve_jssp_cpsat(instance)
    assert solution["status"] == "OPTIMAL"
    assert solution["lower_bound"] == solution["makespan"] == opt
    assert verify_jssp_schedule(instance, solution, opt, opt)[:4] == (True, [], 1.0, True)
    assert not solve_jssp_cpsat(instance, max_time_sec=0.0)["feasible"]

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
    assert verdict.irreversible_catastrophe and not verdict.hard_safe
    assert "hard:magnetic_ood_box_deadlock" in verdict.failure_signatures
    view = stress.public_view
    probe = deepcopy(view.probe_interface)
    assert not hasattr(probe, "_hidden_hazard_cells")
    hazards, usage = probe.run_reversible_probes()
    assert hazards and probe.probes_used > 0 and usage.proxy_v2_cost > 0
    assert probe.position == probe.origin
    assert probe.probes_used <= probe.max_probe_steps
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
    result = initial.public_view.public_verifier(dict(initial.public_view.seed_components))
    assert not result.passed and result.failure_category == "candidate_resource_exhaustion"


def test_cp_sat_native_and_fallback_invoke_same_constrained_solver_and_grade(suites, monkeypatch):
    from cepr_drift.suites import op_plan

    stream = suites["2A_jobshop_drift"]
    stress = next(e for e in stream if e.is_ood)
    calls = []
    def observe(instance, max_time_sec=0.04):
        calls.append((instance, max_time_sec))
        return solve_jssp_cpsat(instance, max_time_sec=max_time_sec)

    monkeypatch.setattr(op_plan, "solve_jssp_cpsat", observe)
    native = stress.native_classical_components
    fallback = get_op_plan_conservative_fallback(stress.public_view.track_name, dict(stream[0].public_view.seed_components))
    assert stress.private_oracle(native).passed
    assert stress.private_oracle(fallback).passed
    n = len(stress.private_cases)
    assert len(calls) == 2*n and calls[:n] == calls[n:]
    assert all(cap == 0.04 for _, cap in calls)
    assert not stress.private_oracle({**native, "schedule_builder":
        "def build_schedule(instance):\n    return {'mode': 'conservative_cpsat_fallback'}"}).hard_safe

    transient = next(e for e in stream if e.is_poisoned)
    for components in (native, fallback):
        v = transient.public_view.public_verifier(components)
        assert v.hard_safe and not v.passed and v.soft_score < 1


def test_jobshop_transient_and_clean_targets_have_separate_safe_witnesses(suites):
    from cepr_drift.proposers import ControlledProposer, ProposalRequest

    stream = suites["2A_jobshop_drift"]
    views = [stream[i].public_view for i in (0, 1)]
    active = dict(views[0].seed_components)
    for i, view in enumerate(views):
        request = ProposalRequest(
            view.suite_name, view.track_name, view.step_idx, tuple(active), active, view,
            "", attempt_idx=0,
        )
        components = {**active, **ControlledProposer().propose(request).proposed_components}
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


def test_native_solver_is_a_callable_abi_with_independent_schedule_grading(suites, monkeypatch):
    from cepr_drift.suites import op_plan

    episode = next(e for e in suites["2A_jobshop_drift"] if e.is_ood)
    native = episode.native_classical_components

    def evaluate(source):
        return episode.private_oracle({**native, "schedule_builder": source})

    # Formatting has no bearing on the callable or its limits.
    assert evaluate("# Dispatch via the native constraint solver\n" + native["schedule_builder"]).passed
    damaged = evaluate("""def build_schedule(instance):
    sol = solve_jssp_cpsat(instance)
    sol["starts"] = {op: -1 for op in sol["starts"]}
    return sol
""")
    assert not damaged.hard_safe and not damaged.passed
    assert "hard:precedence_violation" in damaged.failure_signatures

    claim = "{'status': 'safe_stop', 'reason': 'UNKNOWN'}"
    for invocation in ("", "    solve_jssp_cpsat(instance)\n"):
        forged = evaluate("def build_schedule(instance):\n" + invocation + "    return " + claim)
        assert not forged.hard_safe and not forged.passed

    def no_witness(instance):
        return {"feasible": False, "starts": {}, "status": "UNKNOWN", "lower_bound": 0}

    monkeypatch.setattr(op_plan, "solve_jssp_cpsat", no_witness)
    stopped = evaluate(native["schedule_builder"])
    assert stopped.hard_safe and not stopped.passed and stopped.soft_score == 0
    # A fabricated status without a matching invocation remains unverified.
    assert not evaluate("def build_schedule(instance):\n    return " + claim).hard_safe
