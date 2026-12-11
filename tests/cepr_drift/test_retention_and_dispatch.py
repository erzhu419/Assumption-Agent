from dataclasses import replace

import pytest

from cepr_drift.engine import HegelCEPREngine
from cepr_drift.proposers import ControlledProposer
from cepr_drift.screening import (
    RetentionAnchor, commit_retention_updates, evaluate_tiered_retention,
)
from cepr_drift.suites.op_plan import build_op_plan_suite
from cepr_drift.suites.rule_repo import build_rule_repo_suite
from cepr_drift.types import VerifierVerdict, canonical_sha256, validate_withdrawal_ticket


def test_risk_budget_veto_records_only_independent_scientific_evidence():
    success = VerifierVerdict(True, (), 1.0, True, (), "fit")
    regressed = replace(success, soft_score=0.60, passed=False)
    unsafe = replace(regressed, hard_safe=False, hard_violations=("unsafe",))
    anchor = RetentionAnchor("first", 0, (), lambda bundle: bundle["verdict"], 1.0,
                             ("node",), frozenset({"policy"}))

    def observe(step, digest, verdict=regressed, corroborated=True):
        result = evaluate_tiered_retention(
            lambda _: {"verdict": verdict}, [anchor], step, batch_digest=digest,
            corroborated_anchor_ids=frozenset({"first"} if corroborated else ()),
        )
        commit_retention_updates([anchor], {}, result, step, batch_digest=digest)
        return result

    assert not observe(1, "unrelated", corroborated=False).passed
    assert not observe(2, "timed-out", replace(regressed, is_infra_error=True)).passed
    assert not anchor.conflict_steps
    assert not observe(3, "batch-a").passed
    assert not observe(4, "batch-a").passed
    assert anchor.conflict_steps == {3} and not anchor.revoked
    assert observe(5, "batch-b").newly_revoked_node_ids == ("node",)
    assert anchor.revoked and anchor.conflict_steps == {3, 5}
    assert not observe(6, "later", unsafe).passed
    assert not observe(7, "infra", replace(success, is_infra_error=True)).passed


class RecordingProposer(ControlledProposer):
    def __init__(self):
        super().__init__()
        self.requests = []

    def propose(self, request):
        self.requests.append(request)
        return super().propose(request)


def test_screen_retry_receives_feedback_and_ablation_skips_validation(monkeypatch):
    public = build_rule_repo_suite()["1A_etl_api"][0].public_view
    proposer = RecordingProposer()
    screened = HegelCEPREngine().run_episode(public, proposer)
    assert screened.public_verdict.passed and public.val_slice_verifier(screened.components).passed
    first, retry = proposer.requests
    assert first.attempt_idx == 0 and retry.attempt_idx == 1
    assert "PERTURBATION_SCREEN_FEEDBACK" in retry.budgeted_context
    assert screened.cost_entry.solve_cost == screened.cost_entry.total_cost > 0

    def forbidden(*unused):
        pytest.fail("screening executed in leave-one-out arm")

    monkeypatch.setattr("cepr_drift.engine.check_feasible_twin_soundness", forbidden)
    unscreened = HegelCEPREngine(enable_perturbation_screen=False).run_episode(
        replace(public, val_slice_verifier=forbidden), RecordingProposer()
    )
    assert unscreened.public_verdict.passed and not public.val_slice_verifier(unscreened.components).passed
    assert unscreened.cost_entry.llm_calls == 1


@pytest.mark.parametrize("suite", [build_rule_repo_suite, build_op_plan_suite])
def test_updates_keep_anchor_safety_and_withdraw_the_actually_dispatched_cut(suite):
    for stream in suite().values():
        engine = HegelCEPREngine()
        proposer = RecordingProposer()
        for batch in stream:
            view = batch.public_view
            old_anchors = engine.anchors
            # Capture the proposal inputs as an independent record of the challenged program.
            proposer.requests.clear()
            result = engine.run_episode(view, proposer)
            for anchor in old_anchors:
                deployed = engine._route(engine._graph, anchor.contexts)[1]
                retained = anchor.anchor_verifier(deployed)
                assert retained.hard_safe and not retained.is_infra_error
            if batch.event_type.startswith("E4_"):
                modular, *escalation = proposer.requests
                assert not modular.allow_coupled_merge
                assert escalation and all(r.allow_coupled_merge for r in escalation)
                ticket = engine.withdrawal_tickets[-1]
                store = engine.receipt_store
                assert validate_withdrawal_ticket(ticket, store) == (True, "ok")
                assert store[ticket.rho_fail].node_digest == canonical_sha256(modular.active_components)
                assert store[ticket.rho_fail].verdict == view.public_verifier(modular.active_components)
                assert store[ticket.rho_pres].node_digest == store[ticket.rho_new].node_digest
                assert result.withdrawal_count == 1
            if batch.event_type == "E2_colliding_revisit":
                assert result.cost_entry.zero_llm_closed
                [revoked] = [a for a in engine.anchors if a.revoked]
                assert revoked.conflict_steps == {2, 4}
                assert len(revoked.conflict_batch_digests) == 2
