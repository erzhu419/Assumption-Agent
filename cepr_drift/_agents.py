"""Public online results, prompt assembly, and per-episode accounting."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
import json

from cepr_drift.accounting import EpisodeAccountant, SymmetricContextBudget
from cepr_drift.proposers import ProposalRequest, ProposalResponse, ProposerBackend, ProposerError, pack_synthesis_prompt
from cepr_drift.types import CostLedgerEntry, CostRole, EpisodePublicView, RoutingDecision, VerifierVerdict

CONTEXT_BUDGET = SymmetricContextBudget(max_tokens=6500)


@dataclass(frozen=True)
class OnlineResult:
    components: dict[str, str]
    routing_decision: RoutingDecision
    public_verdict: VerifierVerdict
    used_fallback_or_probe: bool
    active_node_count: int
    preserved_node_count: int
    revoked_node_count: int
    withdrawal_count: int
    cost_entry: CostLedgerEntry
    chosen_action: str = "retained_reuse"
    previously_verified_artifact: bool = False


def new_accountant(arm_name: str, view: EpisodePublicView) -> EpisodeAccountant:
    return EpisodeAccountant(arm_name, view.suite_name, view.track_name, view.step_idx,
                             context_budget_cap=CONTEXT_BUDGET.max_tokens)


def _serialize(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def propose_update(
    view: EpisodePublicView,
    proposer: ProposerBackend,
    accountant: EpisodeAccountant,
    active: Mapping[str, str],
    targets: Iterable[str],
    *,
    feedback: str = "",
    diagnostics: Mapping | None = None,
    verdict: VerifierVerdict | None = None,
    attempt_idx: int = 0,
    allow_coupled_merge: bool = False,
    proposal_kind: str = "patch",
    memory: str = "",
    role: CostRole = "prop",
) -> ProposalResponse:
    """Meter the entire prompt, including source, retrieval, examples and feedback."""
    target_ids = tuple(sorted(active))
    focus = tuple(sorted(set(targets)))
    instruction = (
        f"Synthesize deterministic Python for {view.suite_name}/{view.track_name}. "
        f"Repair focus: {', '.join(focus)} ({proposal_kind}). "
        f"Cross-component rewiring allowed: {allow_coupled_merge}. "
        'Return sparse edits. Omitted components retain their current implementation.'
    )
    trace = ""
    if verdict is not None:
        trace = _serialize({
            "summary": verdict.trace_summary,
            "failures": verdict.failure_signatures,
            "hard_violations": verdict.hard_violations,
            "edges": verdict.dynamic_edges,
        })
    diagnostic_source = diagnostics.get("source") if diagnostics else None
    examples = {
        "training": ("Public examples", view.public_train_cases),
        "validation": ("Validation slices", view.public_val_slices),
        "twin": ("Feasible twin cases", view.feasible_twin_cases),
    }
    priority_examples = []
    if diagnostic_source in examples:
        title, cases = examples.pop(diagnostic_source)
        priority_examples.append((title, _serialize(cases)))
    prior_attempts = accountant.proposer_attempts
    live = getattr(proposer, "mode", None) == "live_llm"
    sections = []
    try:
        prompt, used = pack_synthesis_prompt(view, active, target_ids, instruction, [
            ("Validation diagnostics", _serialize(diagnostics) if diagnostics else ""),
            *priority_examples,
            ("Revision feedback", feedback),
            ("Verifier", trace),
            ("Public specification", view.task_spec_text),
            ("Observations", _serialize([ctx.to_canonical_dict() for ctx in view.observable_contexts])),
            *((title, _serialize(cases)) for title, cases in examples.values()),
            ("Retrieved history", memory),
        ], surviving=sections)

        def on_attempt(receipts, cpu):
            accountant.record_attempt(role, receipts, used, live=live, cpu=cpu)

        request = ProposalRequest(
            view.suite_name, view.track_name, view.step_idx, target_ids, dict(active), view, prompt,
            last_verdict=verdict, attempt_idx=attempt_idx, allow_coupled_merge=allow_coupled_merge,
            proposal_kind=proposal_kind, prompt_is_complete=True, diagnostics=diagnostics or {},
            on_attempt=on_attempt,
        )
        response = proposer.propose(request)
    except ProposerError as exc:
        if accountant.proposer_attempts == prior_attempts and exc.attempts:
            accountant.record_attempt(role, exc.call_receipts, used, live=live, cpu=exc.subprocess_cpu_sec,
                                      attempts=exc.attempts, unmetered_attempts=exc.unmetered_attempts)
        if exc.attempts:
            accountant.record_delivery(exc.output_bytes, exc.schema_modes, sections)
        exc.cost_entry = accountant.finalize(zero_llm_closed=False)
        raise
    if accountant.proposer_attempts == prior_attempts:
        accountant.record_attempt(role, response.call_receipts or (response.token_usage,), used, live=live,
                                  cpu=response.subprocess_cpu_sec, attempts=response.attempts,
                                  unmetered_attempts=response.unmetered_attempts)
    accountant.record_delivery(response.output_bytes if response.output_bytes is not None else len(response.raw_response.encode()),
                               response.schema_modes, sections)
    permitted = {k: v for k, v in response.proposed_components.items() if k in target_ids}
    return replace(response, proposed_components=permitted)


def _baseline_result(components: dict[str, str], verdict: VerifierVerdict,
                     decision: RoutingDecision, accountant: EpisodeAccountant) -> OnlineResult:
    ledger = accountant.finalize(zero_llm_closed=verdict.passed and accountant.llm_calls == 0)
    return OnlineResult(dict(components), decision, verdict, False, len(components), 0, 0, 0, ledger)


def _rank(verdict: VerifierVerdict) -> tuple[bool, bool, float]:
    return verdict.hard_safe, verdict.passed, verdict.soft_score
