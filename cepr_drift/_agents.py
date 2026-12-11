"""Public online results, prompt assembly, and per-episode accounting."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
import json

from cepr_drift.accounting import EpisodeAccountant, SymmetricContextBudget
from cepr_drift.proposers import ProposalRequest, ProposalResponse, ProposerBackend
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
    verdict: VerifierVerdict | None = None,
    attempt_idx: int = 0,
    allow_coupled_merge: bool = False,
    proposal_kind: str = "patch",
    memory: str = "",
    role: CostRole = "prop",
) -> ProposalResponse:
    """Meter the entire prompt, including source, retrieval, examples and feedback."""
    target_ids = tuple(sorted(set(targets)))
    instruction = (
        f"Synthesize deterministic Python for {view.suite_name}/{view.track_name}. "
        f"Update {', '.join(target_ids)} ({proposal_kind}). "
        f"Cross-component rewiring allowed: {allow_coupled_merge}. "
        'Return JSON {"components": {"component_name": "source"}}.'
    )
    trace = ""
    if verdict is not None:
        trace = _serialize({
            "summary": verdict.trace_summary,
            "failures": verdict.failure_signatures,
            "hard_violations": verdict.hard_violations,
            "edges": verdict.dynamic_edges,
        })
    prompt, used = CONTEXT_BUDGET.pack_sections([
        ("Task", instruction),
        ("Revision feedback", feedback),
        ("Verifier", trace),
        ("Public specification", view.task_spec_text),
        ("Interfaces", _serialize(view.component_interfaces)),
        ("Observations", _serialize([ctx.to_canonical_dict() for ctx in view.observable_contexts])),
        ("Public examples", _serialize(view.public_train_cases)),
        ("Current components", _serialize(dict(active))),
        ("Retrieved history", memory),
    ])
    request = ProposalRequest(
        view.suite_name, view.track_name, view.step_idx, target_ids, dict(active), view, prompt,
        last_verdict=verdict, attempt_idx=attempt_idx, allow_coupled_merge=allow_coupled_merge,
        proposal_kind=proposal_kind, prompt_is_complete=True,
    )
    response = proposer.propose(request)
    for usage in response.call_receipts or (response.token_usage,):
        accountant.record_usage(role, usage, is_llm_call=True, context_tokens_used=used)
    accountant.add_subprocess_cpu_sec(response.subprocess_cpu_sec)
    permitted = {k: v for k, v in response.proposed_components.items() if k in target_ids}
    return replace(response, proposed_components=permitted)


def _baseline_result(components: dict[str, str], verdict: VerifierVerdict,
                     decision: RoutingDecision, accountant: EpisodeAccountant) -> OnlineResult:
    ledger = accountant.finalize(zero_llm_closed=verdict.passed and accountant.llm_calls == 0)
    return OnlineResult(dict(components), decision, verdict, False, len(components), 0, 0, 0, ledger)


def _rank(verdict: VerifierVerdict) -> tuple[bool, bool, float]:
    return verdict.hard_safe, verdict.passed, verdict.soft_score
