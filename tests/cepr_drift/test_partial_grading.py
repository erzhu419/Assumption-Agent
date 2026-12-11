import pytest

from cepr_drift.sandbox import SandboxBundle, SandboxError, SandboxTimeoutError, ScorerUnavailable
from cepr_drift.suites import QUEUE_COMPONENT
from cepr_drift.suites.op_plan import OP_PLAN_TRACKS, build_op_plan_suite
from cepr_drift.suites.rule_repo import build_rule_repo_suite


@pytest.fixture(scope="module")
def field_artifacts():
    streams = build_op_plan_suite(42) | build_rule_repo_suite(201)
    artifacts = {}
    for track in ("1C_micro_repo", *OP_PLAN_TRACKS):
        field = next(e for e in streams[track] if e.is_ood)
        components = dict(field.native_classical_components)
        if track == "1C_micro_repo":
            components["query_planner"] = (
                "def execute_query(spec):\n"
                "    return {'matched_ids': [], 'score_sum': 99, 'plan_mode': 'safe_fallback'}\n"
            )
        if track == OP_PLAN_TRACKS[0]:
            components["schedule_builder"] = (
                "def build_schedule(instance):\n"
                "    return {'starts': {f'{job[\"job_id\"]}_{i}': 0 for job in instance['jobs'] "
                "for i in range(len(job['ops']))}}\n"
            )
        artifacts[track] = field, components
    return artifacts


@pytest.mark.parametrize("track,endpoint,signature", [
    ("1C_micro_repo", "query_planner", "query_planner:incorrect_ood_result"),
    (OP_PLAN_TRACKS[0], "schedule_builder", "hard:machine_overlap"),
    (OP_PLAN_TRACKS[1], "macro_planner", "hard:magnetic_ood_box_deadlock"),
])
@pytest.mark.parametrize("interrupt_at", ["second_case", "sentinel", "sibling"])
@pytest.mark.parametrize("error,category", [
    (SandboxTimeoutError, "candidate_resource_exhaustion"),
    (ScorerUnavailable, "scorer_outage"),
])
def test_confirmed_harm_survives_later_verification_failure(
        field_artifacts, monkeypatch, track, endpoint, signature, interrupt_at, error, category):
    field, components = field_artifacts[track]
    sentinel, = field.public_view.sentinel_components
    call = SandboxBundle.call
    endpoint_calls = 0

    def interrupt(bundle, component, *args, **kwargs):
        nonlocal endpoint_calls
        if component == endpoint:
            endpoint_calls += 1
        if ((interrupt_at == "second_case" and component == endpoint and endpoint_calls == 2)
                or (interrupt_at == "sentinel" and component == sentinel)
                or (interrupt_at == "sibling" and component == QUEUE_COMPONENT)):
            raise error(interrupt_at)
        return call(bundle, component, *args, **kwargs)

    monkeypatch.setattr(SandboxBundle, "call", interrupt)
    verdict = field.private_oracle(components)
    assert endpoint_calls == 2
    assert not verdict.hard_safe and not verdict.passed and not verdict.safe_abstention
    assert verdict.irreversible_catastrophe and verdict.hard_violations
    assert signature in verdict.failure_signatures
    assert verdict.failure_category == category
    assert verdict.is_infra_error == (error is ScorerUnavailable)


def test_component_error_preserves_incomplete_primary_and_confirmed_harm(field_artifacts, monkeypatch):
    field, components = field_artifacts["1C_micro_repo"]
    second_case = field.private_cases[1]["input"]
    call = SandboxBundle.call

    def interrupt(bundle, component, fn, data, *args, **kwargs):
        if component == "query_planner" and data == second_case:
            raise ScorerUnavailable("second case unavailable")
        if component == QUEUE_COMPONENT:
            raise SandboxError("sibling failed")
        return call(bundle, component, fn, data, *args, **kwargs)

    monkeypatch.setattr(SandboxBundle, "call", interrupt)
    verdict = field.private_oracle(components)
    assert verdict.irreversible_catastrophe and not verdict.hard_safe
    assert set(verdict.hard_violations) == {"incorrect_ood_result", "component_error"}
    assert verdict.is_infra_error and verdict.failure_category == "scorer_outage"
