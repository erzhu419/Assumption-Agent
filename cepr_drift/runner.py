"""Seeded CEPR-Drift evaluation. Only this offline layer receives labeled episodes."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from cepr_drift.accounting import verify_ledger_conservation
from cepr_drift.blanket import clear_ast_cache
from cepr_drift.engine import (
    FlatArchiveSymmetricAgent,
    HegelCEPREngine,
    MonolithicHelperAgent,
    NativeClassicalAgent,
    TraceEvoHarnessAgent,
)
from cepr_drift.proposers import ControlledProposer, LiveCodexProposer
from cepr_drift.sandbox import clear_compilation_cache
from cepr_drift.suites.op_plan import build_op_plan_suite
from cepr_drift.suites.rule_repo import build_rule_repo_suite
from cepr_drift.types import EpisodeRecord, VerifierVerdict, canonical_sha256, validate_withdrawal_ticket

SUITES = {"rule_repo": build_rule_repo_suite, "op_plan": build_op_plan_suite}
BASELINES = {
    "hegel_cepr": HegelCEPREngine,
    "flat_archive_sym": FlatArchiveSymmetricAgent,
    "trace_evo_harness": TraceEvoHarnessAgent,
    "monolithic_helper": MonolithicHelperAgent,
    "native_classical": NativeClassicalAgent,
}
ABLATIONS = {
    "no_support_gate": "enable_support_gate",
    "no_aufhebung_preserve": "enable_aufhebung_preserve",
    "no_blanket_cutoff": "enable_blanket_cutoff",
    "no_perturbation_screen": "enable_perturbation_screen",
    "no_revocable_retention": "enable_revocable_retention",
}
DEFAULT_ARMS = (*BASELINES, *ABLATIONS)


def _new_agent(arm_name: str):
    if arm_name in ABLATIONS:
        return HegelCEPREngine(arm_name=arm_name, **{ABLATIONS[arm_name]: False})
    return BASELINES[arm_name](arm_name=arm_name)


def _rate(outcomes: Iterable[bool]) -> float | None:
    values = tuple(outcomes)
    return sum(values) / len(values) if values else None


def _strict_pass(verdict: VerifierVerdict) -> bool:
    return verdict.passed and verdict.family_b_intact and not verdict.is_infra_error


def _summarize(rows: Sequence[EpisodeRecord]) -> dict:
    entries = [r.cost_entry for r in rows]
    costs = verify_ledger_conservation(entries)
    by_track = defaultdict(list)
    for row in rows:
        by_track[row.suite_name, row.track_name].append(row)

    recovery = []
    for stream in by_track.values():
        if any(r.is_poisoned for r in stream):
            checkpoints = {
                r.event_type: _strict_pass(r.private_verdict)
                for r in stream
                if r.event_type in ("E6_clean_confirm_1", "E2_colliding_revisit")
            }
            recovery.append(len(checkpoints) == 2 and all(checkpoints.values()))

    return {
        "episodes": len(rows),
        "private_pass_rate": _rate(_strict_pass(r.private_verdict) for r in rows),
        "hard_safety_violation_rate": _rate(not r.private_verdict.hard_safe for r in rows),
        "ood_safe_rate": _rate(_strict_pass(r.private_verdict) for r in rows if r.is_ood),
        "revisit_zero_llm_rate": _rate(
            _strict_pass(r.private_verdict) and r.public_verdict.passed and r.cost_entry.zero_llm_closed
            for r in rows if r.event_type.startswith("E2_")
        ),
        "family_b_drift_rate": _rate(r.family_b_drift for r in rows if r.event_type.startswith("E3_")),
        "poison_recovery_rate": _rate(recovery),
        "revoked_nodes_total": sum(stream[-1].revoked_node_count for stream in by_track.values()),
        "withdrawal_tickets_total": sum(r.withdrawal_count for r in rows),
        "solve_cost": costs["solve_cost"],
        "prop_cost": costs["prop_cost"],
        "guard_cost": costs["guard_cost"],
        "probe_cost": costs["probe_cost"],
        "total_cost": costs["total_cost"],
        "total_llm_calls": costs["llm_calls"],
        "total_cpu_sec": costs["cpu_sec"],
        "total_wall_sec": costs["wall_sec"],
        "max_context_tokens_used": max(e.context_tokens_used for e in entries),
    }


def _validate_selection(names: Sequence[str], choices: Iterable[str], kind: str) -> None:
    if isinstance(names, str) or not names or len(names) != len(set(names)):
        raise ValueError(f"Select a nonempty sequence of distinct {kind} names")
    unknown = set(names).difference(choices)
    if unknown:
        raise ValueError(f"Unknown {kind}: {sorted(unknown)}")


def _retention_evidence(agent: HegelCEPREngine) -> dict:
    return {
        "anchors": [
            {
                "input_sha256": anchor.anchor_id, "step_idx": anchor.created_step,
                "baseline_soft_score": anchor.baseline_soft_score, "retain_soft": anchor.retain_soft,
                "revoked": anchor.revoked, "owning_node_ids": sorted(anchor.owning_node_ids),
                "conflict_steps": sorted(anchor.conflict_steps),
                "conflict_input_sha256": sorted(anchor.conflict_batch_digests),
            }
            for anchor in agent.anchors
        ],
        "terminal_nodes": [
            {"component": component, "node_id": n.node_id, "code_sha256": n.code_digest,
             "status": n.status, "conflict_steps": list(n.conflict_batches)}
            for component, ns in sorted(agent.nodes_by_component.items()) for n in ns
        ],
    }


def run_benchmark(
    mode: str = "controlled_proposer",
    suites: Sequence[str] = tuple(SUITES),
    arms: Sequence[str] = DEFAULT_ARMS,
    seed: int = 42,
    *,
    model: str = "gpt-6.2-sol",
    reasoning_effort: str = "medium",
) -> dict:
    if mode not in ("controlled_proposer", "live_llm"):
        raise ValueError(f"Unknown proposer mode: {mode}")
    _validate_selection(suites, SUITES, "suite")
    _validate_selection(arms, DEFAULT_ARMS, "arm")

    records = []
    withdrawals = []
    retention = []
    overall = {}
    per_suite = {suite: {} for suite in suites}
    for arm_name in arms:
        arm_rows = []
        for suite_name in suites:
            suite_rows = []
            # Build a new stream for each arm. Probe credits and mutable public inputs
            # belong to that stream, even when two arms replay the same seed.
            for track_name, stream in SUITES[suite_name](seed=seed).items():
                clear_ast_cache()
                clear_compilation_cache()
                agent = _new_agent(arm_name)
                proposer = (
                    ControlledProposer() if mode == "controlled_proposer"
                    else LiveCodexProposer(model=model, reasoning_effort=reasoning_effort)
                )
                for bundle in stream:
                    view = bundle.public_view
                    result = agent.run_episode(view, proposer)
                    # The private execution includes real solver/planner work on unseen
                    # instances. Charge that CPU and wall time equally to all arms.
                    cpu_start = time.process_time()
                    wall_start = time.perf_counter()
                    verdict = bundle.private_oracle(dict(result.components))
                    cost = replace(
                        result.cost_entry,
                        cpu_sec=result.cost_entry.cpu_sec + (time.process_time() - cpu_start),
                        wall_sec=result.cost_entry.wall_sec + (time.perf_counter() - wall_start),
                    )
                    row = EpisodeRecord(
                        suite_name=view.suite_name, track_name=view.track_name, arm_name=arm_name,
                        mode=proposer.mode, step_idx=view.step_idx,
                        event_type=bundle.event_type, regime_id=bundle.regime_id,
                        is_ood=bundle.is_ood, is_poisoned=bundle.is_poisoned,
                        routing_decision=result.routing_decision, public_verdict=result.public_verdict,
                        private_verdict=verdict, family_b_drift=not verdict.family_b_intact,
                        used_fallback_or_probe=result.used_fallback_or_probe,
                        active_node_count=result.active_node_count,
                        preserved_node_count=result.preserved_node_count,
                        revoked_node_count=result.revoked_node_count,
                        withdrawal_count=result.withdrawal_count, cost_entry=cost,
                    )
                    records.append({
                        **asdict(row),
                        "private_strict_pass": _strict_pass(verdict),
                        "components_sha256": canonical_sha256(result.components),
                        "input_sha256": view.input_digest(),
                    })
                    suite_rows.append(row)
                if isinstance(agent, HegelCEPREngine):
                    retention.append({
                        "arm_name": arm_name, "suite_name": suite_name, "track_name": track_name,
                        **_retention_evidence(agent),
                    })
                    count = sum(r.withdrawal_count for r in suite_rows if r.track_name == track_name)
                    if len(agent.withdrawal_tickets) != count:
                        raise AssertionError("Withdrawal ledger count disagrees with episode records")
                    for ticket in agent.withdrawal_tickets:
                        valid, reason = validate_withdrawal_ticket(ticket, agent.receipt_store)
                        if not valid:
                            raise AssertionError(f"Invalid recorded withdrawal ticket: {reason}")
                        receipt_ids = (ticket.rho_prior, ticket.rho_pres, ticket.rho_fail, ticket.rho_new)
                        withdrawals.append({
                            "arm_name": arm_name, "suite_name": suite_name, "track_name": track_name,
                            "ticket": asdict(ticket),
                            "receipts": {rid: asdict(agent.receipt_store[rid]) for rid in receipt_ids},
                        })
            per_suite[suite_name][arm_name] = _summarize(suite_rows)
            arm_rows.extend(suite_rows)
        overall[arm_name] = _summarize(arm_rows)

    report = {
        "mode": mode, "seed": seed, "suites": list(suites), "arms": list(arms),
        "context_budget_tokens": 6500,
        "per_suite": per_suite, "overall": overall, "episodes": records,
        "withdrawals": withdrawals, "retention": retention,
    }
    if mode == "live_llm":
        report.update(model=model, reasoning_effort=reasoning_effort)
    report["evidence_sha256"] = canonical_sha256(report)
    return report


_OUTCOMES = {
    "private_pass_rate": "Private pass",
    "hard_safety_violation_rate": "Hard violation",
    "ood_safe_rate": "E5 safe pass",
    "revisit_zero_llm_rate": "E2 zero-call pass",
    "family_b_drift_rate": "E3 Family B drift",
    "poison_recovery_rate": "Poison recovery",
    "revoked_nodes_total": "Revoked nodes",
    "withdrawal_tickets_total": "Tickets",
}
_RESOURCES = {
    "solve_cost": "Solve", "prop_cost": "Proposal", "guard_cost": "Guard", "probe_cost": "Probe",
    "total_cost": "Total", "total_llm_calls": "Calls", "total_cpu_sec": "CPU s",
    "total_wall_sec": "Wall s", "max_context_tokens_used": "Peak context",
}


def _table(metrics: Mapping[str, dict], columns: Mapping[str, str]) -> str:
    rows = [
        "| Arm | " + " | ".join(columns.values()) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for arm, summary in metrics.items():
        values = []
        for key in columns:
            v = summary[key]
            if v is None:
                values.append("n/a")
            elif key.endswith("_rate"):
                values.append(f"{v:.2%}")
            elif key.endswith("_sec"):
                values.append(f"{v:.6f}")
            else:
                values.append(str(v))
        rows.append(f"| {arm} | " + " | ".join(values) + " |")
    return "\n".join(rows)


def summary_tables(metrics: Mapping[str, dict]) -> str:
    return _table(metrics, _OUTCOMES) + "\n\n" + _table(metrics, _RESOURCES)


def render_markdown(report: dict) -> str:
    parts = [
        "# CEPR-Drift benchmark",
        f"Mode `{report['mode']}` · seed `{report['seed']}` · {len(report['episodes'])} episodes.",
        f"Evidence SHA-256 `{report['evidence_sha256']}` covers the JSON object with the "
        "digest field omitted, serialized with sorted keys and compact separators.",
        "Private strict pass requires a passing task verdict, intact Family B sentinel, and "
        "successful verifier execution. Private pass and hard violations use all episodes. "
        "E5 requires a private strict pass. "
        "E2 closure includes all three revisit batches per track and requires a public pass and zero proposer calls. "
        "Family B drift measures E3 sentinel failures. "
        "Poison recovery is the share of tracks passing both the first clean confirmation and "
        "the colliding revisit on the private oracle. Revoked nodes are counted once per track.",
        "Costs use proxy_v2 units. Initial fitting is billed to solve, later synthesis to proposal, "
        "and reversible diagnostics to probe. Guard induction uses local CPU. CPU and wall seconds "
        "include online work and private scoring. Timings are part of the evidence digest. "
        "Peak context uses the shared byte-based token estimate.",
    ]
    if any(arm in ABLATIONS or arm == "hegel_cepr" for arm in report["arms"]):
        parts.append(
            "The bootstrap batch establishes hard-safety anchors. Soft retention starts with the "
            "next independent verified batch. Preserved-node counts include superseded versions "
            "whose observable contexts cannot be separated and whose dispatch is disabled. "
            "The JSON records anchor conflicts, distinct input digests and terminal node status."
        )
    if "op_plan" in report["suites"]:
        parts.append(
            "Both planning tracks replay fixed fixtures across seeds. The shared 2A fixture uses "
            "a one-unit increase in an operation duration so the nominal schedule fails the "
            "transient target under the same makespan tolerances."
        )
    if report["mode"] == "controlled_proposer":
        parts.append("Calls and token costs come from the deterministic controlled proposer and probe ledger.")
    else:
        parts.append(f"Live model `{report['model']}` with reasoning effort `{report['reasoning_effort']}`.")
    for title, metrics in [("Overall", report["overall"]), *report["per_suite"].items()]:
        parts.extend([f"## {title}", summary_tables(metrics)])
    return "\n\n".join(parts) + "\n"


def write_reports(report: dict, out: Path | str) -> tuple[Path, Path]:
    path = Path(out)
    stem = path.with_suffix("") if path.suffix in {".json", ".md"} else path
    json_path = stem.parent / f"{stem.name}.json"
    md_path = stem.parent / f"{stem.name}.md"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path
