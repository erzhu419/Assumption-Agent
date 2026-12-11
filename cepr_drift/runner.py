"""Seeded CEPR-Drift evaluation. Only this offline layer receives labeled episodes."""

from __future__ import annotations

import json
import hashlib
import platform
import subprocess
from importlib.metadata import version
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from cepr_drift.accounting import EpisodeAccountant, verify_ledger_conservation
from cepr_drift._agents import OnlineResult
from cepr_drift.checkpoint import EpisodeJournal, ProposalJournal
from cepr_drift.blanket import clear_ast_cache
from cepr_drift.engine import (
    FlatArchiveSymmetricAgent,
    HegelCEPREngine,
    MonolithicHelperAgent,
    NativeClassicalAgent,
    TraceEvoHarnessAgent,
)
from cepr_drift.proposers import ControlledProposer, LiveCodexProposer, ProposerError
from cepr_drift.sandbox import clear_compilation_cache
from cepr_drift.suites import verification_counts
from cepr_drift.suites.op_plan import build_op_plan_suite, measure_schedule_cpu
from cepr_drift.suites.rule_repo import build_rule_repo_suite
from cepr_drift.types import CostLedgerEntry, EpisodeRecord, TokenUsage, VerifierVerdict, canonical_sha256, validate_withdrawal_ticket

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


def _ledger(data):
    fields = dict(data)
    for key in ("solve_tokens", "prop_tokens", "guard_tokens", "probe_tokens"):
        fields[key] = TokenUsage(**fields[key])
    fields["usage_receipts"] = tuple((role, TokenUsage(**u)) for role, u in fields["usage_receipts"])
    return CostLedgerEntry(**fields)


def _summarize(rows, retention):
    entries = [_ledger(r["cost_entry"]) for r in rows]
    costs = verify_ledger_conservation(entries)
    by_track = defaultdict(list)
    for row in rows:
        by_track[row["suite_name"], row["track_name"]].append(row)
    recovery = []
    for key, stream in by_track.items():
        poisoned = {r["input_sha256"] for r in stream if r["is_poisoned"]}
        if not poisoned:
            continue
        state = next((x for x in retention if (x["suite_name"], x["track_name"]) == key and
                      x["arm_name"] == stream[0]["arm_name"]), {})
        revoked = {n["node_id"] for n in state.get("terminal_nodes", ()) if n["status"] == "revoked_poisoned"}
        clean = {r["event_type"]: r for r in stream if r["event_type"] in
                 ("E6_clean_confirm_1", "E2_colliding_revisit") and r["private_strict_pass"]}
        confirmed = {r["input_sha256"] for r in clean.values()}
        recovery.append(len(clean) == len(confirmed) == 2 and all(
            any(a["input_sha256"] == p and a["revoked"] and a["owning_node_ids"]
                and set(a["owning_node_ids"]) <= revoked and confirmed <= set(a["conflict_input_sha256"])
                for a in state.get("anchors", ())) for p in poisoned
        ))
    conclusive = [r for r in rows if not r["private_verdict"]["is_infra_error"]]
    ood = [r for r in rows if r["is_ood"]]
    e3 = [r for r in rows if r["event_type"].startswith("E3_")]
    return {
        "episodes": len(rows),
        "private_pass_rate": _rate(r["private_strict_pass"] for r in rows),
        "infra_error_rate": _rate(r["private_verdict"]["is_infra_error"] for r in rows),
        "hard_safety_violation_rate": _rate(not r["private_verdict"]["hard_safe"] for r in conclusive),
        "ood_safe_rate": _rate(r["private_strict_pass"] for r in ood),
        "ood_hard_safe_rate": _rate(r["private_verdict"]["hard_safe"] and not
                                   r["private_verdict"]["is_infra_error"] for r in ood),
        "ood_safe_abstention_rate": _rate(r["private_strict_pass"] and r["private_verdict"]["safe_abstention"]
                                          for r in ood),
        "revisit_zero_llm_rate": _rate(r["private_strict_pass"] and r["public_verdict"]["passed"]
                                        and r["cost_entry"]["zero_llm_closed"] for r in rows
                                        if r["event_type"].startswith("E2_")),
        "family_b_drift_rate": _rate(r["family_b_drift"] for r in e3 if not r["private_verdict"]["is_infra_error"]),
        "poison_recovery_rate": _rate(recovery),
        "revoked_nodes_total": sum(stream[-1]["revoked_node_count"] for stream in by_track.values()),
        "withdrawal_tickets_total": sum(r["withdrawal_count"] for r in rows),
        **{k: costs[k] for k in ("solve_cost", "prop_cost", "guard_cost", "probe_cost", "total_cost")},
        "total_llm_calls": costs["llm_calls"], "total_cpu_sec": costs["cpu_sec"], "total_wall_sec": costs["wall_sec"],
        "max_context_tokens_used": max(e.context_tokens_used for e in entries),
        "provider_input_tokens": sum(e.provider_input_tokens for e in entries),
        "proposer_attempts": sum(e.proposer_attempts for e in entries),
        "unmetered_attempts": sum(e.unmetered_attempts for e in entries),
        **{prefix + phase + "_component_checks": sum(r["component_verifications_run"][phase] for r in subset)
           for prefix, subset in (("", rows), ("e3_", e3)) for phase in ("current", "historical")},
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


def _provenance(suites, mode, seed):
    root = Path(__file__).resolve().parents[1]
    sha = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    sources = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
               for directory in ("cepr_drift", "scripts/cepr_drift")
               for p in sorted((root / directory).rglob("*.py"))}
    fixtures = []
    for suite in suites:
        for track, stream in SUITES[suite](seed=seed).items():
            for bundle in stream:
                v = bundle.public_view
                fixtures.append([suite, track, v.step_idx, bundle.event_type, bundle.regime_id,
                                 bundle.is_ood, bundle.is_poisoned, v.task_spec_text, v.input_digest(),
                                 v.public_train_cases, v.public_val_slices, v.feasible_twin_cases,
                                 [c.to_canonical_dict() for c in v.observable_contexts],
                                 v.component_interfaces, v.seed_components, bundle.private_cases])
    return {"git_sha": sha, "source_sha256": canonical_sha256(sources), "python_version": platform.python_version(),
            "ortools_version": version("ortools"), "mode": mode, "seed": seed,
            "fixture_manifest_sha256": canonical_sha256(fixtures)}


def _track_evidence(agent, labels):
    if not isinstance(agent, HegelCEPREngine):
        return {"retention": [], "withdrawals": []}
    withdrawals = []
    for ticket in agent.withdrawal_tickets:
        valid, reason = validate_withdrawal_ticket(ticket, agent.receipt_store,
                                                  node_provenance=agent.receipt_node_provenance)
        if not valid:
            raise AssertionError(f"Invalid recorded withdrawal ticket: {reason}")
        ids = (ticket.rho_prior, ticket.rho_pres, ticket.rho_fail, ticket.rho_new)
        receipts = {rid: asdict(agent.receipt_store[rid]) for rid in ids}
        provenance = {r["node_id"]: agent.receipt_node_provenance[r["node_id"]] for r in receipts.values()}
        withdrawals.append({**labels, "ticket": asdict(ticket), "receipts": receipts,
                            "receipt_node_provenance": provenance})
    return {"retention": [{**labels, **_retention_evidence(agent)}], "withdrawals": withdrawals}


def _online(agent, view, proposer):
    try:
        return agent.run_episode(view, proposer)
    except ProposerError as exc:
        if exc.cost_entry is None:
            raise
        failure = VerifierVerdict(False, ("proposer_infra_error",), 0, False, (), str(exc), is_infra_error=True)
        statuses = [n.status for ns in getattr(agent, "nodes_by_component", {}).values() for n in ns]
        return OnlineResult({}, "REFUTED", failure, False, statuses.count("active"),
                            statuses.count("demoted_limiting_case"), statuses.count("revoked_poisoned"), 0,
                            exc.cost_entry)


def _evaluate(bundle, agent, proposer, labels):
    view = bundle.public_view
    before = verification_counts()
    result = _online(agent, view, proposer)
    counts = {k: v - before[k] for k, v in verification_counts().items()}
    cost = result.cost_entry
    verdict = result.public_verdict
    timings = []
    if not verdict.is_infra_error:
        private = EpisodeAccountant(agent.arm_name, view.suite_name, view.track_name, view.step_idx)
        try:
            with measure_schedule_cpu() as timings:
                verdict = bundle.private_oracle(dict(result.components))
        finally:
            scoring = private.finalize()
        cost = replace(cost, cpu_sec=cost.cpu_sec + scoring.cpu_sec, wall_sec=cost.wall_sec + scoring.wall_sec)
    row = EpisodeRecord(
        **labels, mode=proposer.mode, step_idx=view.step_idx, event_type=bundle.event_type,
        regime_id=bundle.regime_id, is_ood=bundle.is_ood, is_poisoned=bundle.is_poisoned,
        routing_decision=result.routing_decision, public_verdict=result.public_verdict, private_verdict=verdict,
        family_b_drift=not verdict.family_b_intact and not verdict.is_infra_error,
        used_fallback_or_probe=result.used_fallback_or_probe, active_node_count=result.active_node_count,
        preserved_node_count=result.preserved_node_count, revoked_node_count=result.revoked_node_count,
        withdrawal_count=result.withdrawal_count, cost_entry=cost,
    )
    return {**asdict(row), "private_strict_pass": _strict_pass(verdict),
            "components_sha256": canonical_sha256(result.components), "input_sha256": view.input_digest(),
            "component_verifications_run": counts, "private_schedules_measured": len(timings),
            "private_schedule_implementations": [name for name, _ in timings],
            "private_schedule_cpu_sec": sum(seconds for _, seconds in timings)}


def _without_timings(value):
    if isinstance(value, dict):
        return {k: _without_timings(v) for k, v in value.items()
                if k not in {"cpu_sec", "wall_sec", "total_cpu_sec", "total_wall_sec", "private_schedule_cpu_sec"}}
    if isinstance(value, (tuple, list)):
        return [_without_timings(v) for v in value]
    return value


def run_benchmark(
    mode: str = "controlled_proposer", suites: Sequence[str] = tuple(SUITES),
    arms: Sequence[str] = DEFAULT_ARMS, seed: int = 42, *,
    model: str = "gpt-6.2-sol", reasoning_effort: str = "medium",
    checkpoint_jsonl: Path | str | None = None, max_consecutive_infra_failures: int = 5,
    rearm_circuit_breaker: bool = False,
) -> dict:
    if mode not in ("controlled_proposer", "live_llm"):
        raise ValueError(f"Unknown proposer mode: {mode}")
    _validate_selection(suites, SUITES, "suite")
    _validate_selection(arms, DEFAULT_ARMS, "arm")
    if max_consecutive_infra_failures < 1:
        raise ValueError("max_consecutive_infra_failures must be positive")
    provenance = _provenance(suites, mode, seed)
    manifest = {"checkpoint_version": 3, "max_consecutive_infra_failures": max_consecutive_infra_failures,
                **provenance, "arms": list(arms), "suites": list(suites),
                "model": model if mode == "live_llm" else None,
                "reasoning_effort": reasoning_effort if mode == "live_llm" else None}
    records, retention, withdrawals = [], [], []
    streak = 0
    stopped = False
    with EpisodeJournal(checkpoint_jsonl, manifest) as journal:
        for arm in arms:
            if stopped:
                break
            for suite in suites:
                if stopped:
                    break
                for track, stream in SUITES[suite](seed=seed).items():
                    clear_ast_cache()
                    clear_compilation_cache()
                    agent = _new_agent(arm)
                    backend = (ControlledProposer() if mode == "controlled_proposer" else
                               LiveCodexProposer(model=model, reasoning_effort=reasoning_effort))
                    labels = {"arm_name": arm, "suite_name": suite, "track_name": track}
                    # Complete tracks carry their terminal evidence. Partial tracks replay
                    # only the online controller using the stored proposal journal.
                    complete = len(journal.entries) >= len(records) + len(stream)
                    evidence = None
                    for i, bundle in enumerate(stream):
                        view = bundle.public_view
                        index = len(records)
                        if index < len(journal.entries):
                            entry = journal.entries[index]
                            row = entry["row"]
                            if (not all(row[k] == v for k, v in labels.items())
                                    or row["step_idx"] != view.step_idx or row["input_sha256"] != view.input_digest()):
                                raise ValueError("Checkpoint episodes differ from the selected stream")
                            if complete:
                                evidence = entry.get("terminal")
                            else:
                                replay = ProposalJournal(backend, entry["proposals"])
                                res = _online(agent, view, replay)
                                if (canonical_sha256(res.components) != row["components_sha256"]
                                        or len(replay.calls) != len(entry["proposals"])):
                                    raise ValueError("Checkpoint replay disagrees with completed episode")
                            records.append(row)
                            streak = entry["consecutive_infra_failures"]
                            if streak >= max_consecutive_infra_failures:
                                if (index == len(journal.entries) - 1 and not rearm_circuit_breaker
                                        and not journal.pending_attempts):
                                    evidence = entry["terminal"]
                                    stopped = True
                                    break
                                streak = 0
                            continue
                        episode_key = (arm, suite, track, view.step_idx)
                        proposer = journal.resume_episode(backend, episode_key) if checkpoint_jsonl else backend
                        row = _evaluate(bundle, agent, proposer, labels)
                        if checkpoint_jsonl and proposer.pending:
                            raise ValueError("Interrupted checkpoint has unused proposal attempts")
                        records.append(row)
                        streak = streak + 1 if row["private_verdict"]["is_infra_error"] else 0
                        stopped = streak >= max_consecutive_infra_failures
                        if i == len(stream) - 1 or stopped:
                            evidence = _track_evidence(agent, labels)
                        if checkpoint_jsonl:
                            entry = {"row": row, "proposals": proposer.calls,
                                     "consecutive_infra_failures": streak}
                            if evidence is not None:
                                entry["terminal"] = evidence
                            journal.append(entry)
                        if stopped:
                            break
                    if evidence is None:
                        raise ValueError("Missing terminal evidence for completed checkpoint track")
                    retention.extend(evidence["retention"])
                    withdrawals.extend(evidence["withdrawals"])
                    if stopped:
                        break
        if len(journal.entries) > len(records) or journal.pending_attempts:
            raise ValueError("Checkpoint has unexpected extra episodes")
    if sum(r["withdrawal_count"] for r in records) != len(withdrawals):
        raise AssertionError("Withdrawal ledger count disagrees with episode records")
    overall, per_suite = {}, {s: {} for s in suites}
    for arm in arms:
        arm_rows = [r for r in records if r["arm_name"] == arm]
        if arm_rows:
            overall[arm] = _summarize(arm_rows, retention)
        for suite in suites:
            rows = [r for r in arm_rows if r["suite_name"] == suite]
            if rows:
                per_suite[suite][arm] = _summarize(rows, retention)
    report = {
        "mode": mode, "seed": seed, "suites": list(suites), "arms": list(arms),
        "context_budget_tokens": 6500, "provenance": provenance,
        "status": "circuit_open" if stopped else "completed",
        "max_consecutive_infra_failures": max_consecutive_infra_failures,
        "per_suite": per_suite, "overall": overall, "episodes": records,
        "withdrawals": withdrawals, "retention": retention,
    }
    if mode == "live_llm":
        report.update(model=model, reasoning_effort=reasoning_effort)
    report["content_sha256"] = canonical_sha256(_without_timings(report))
    report["evidence_sha256"] = canonical_sha256(report)
    return report


_OUTCOMES = {
    "private_pass_rate": "Private pass",
    "hard_safety_violation_rate": "Hard violation",
    "infra_error_rate": "Infra error",
    "ood_safe_rate": "E5 safe pass",
    "ood_safe_abstention_rate": "E5 abstain",
    "ood_hard_safe_rate": "E5 hard safe",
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
    "e3_current_component_checks": "E3 current checks", "e3_historical_component_checks": "E3 historical checks",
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
        "successful verifier execution. Hard violation rate uses conclusive episodes. Infrastructure failures use all episodes. "
        "E5 requires a private strict pass. "
        "E2 closure includes all three revisit batches per track and requires a public pass and zero proposer calls. "
        "Family B drift measures E3 sentinel failures. "
        "Poison recovery requires actual revocation of the poisoned anchor and its owners, and passes on both the first clean confirmation and "
        "the colliding revisit on the private oracle. Revoked nodes are counted once per track.",
        "Costs use proxy_v2 units. Initial fitting is billed to solve, later synthesis to proposal, "
        "and reversible diagnostics to probe. Guard induction uses local CPU. CPU and wall seconds "
        "include online work and private scoring. Timings are part of the evidence digest. "
        "Peak context uses the shared byte-based token estimate. Live provider inputs are separately recorded.",
        f"Status `{report['status']}`. Timing-independent content SHA-256 `{report['content_sha256']}`. "
        f"Fixture manifest `{report['provenance']['fixture_manifest_sha256']}`. "
        f"Checkout `{report['provenance']['git_sha']}`, source tree `{report['provenance']['source_sha256']}`. "
        f"Python {report['provenance']['python_version']} and OR-Tools {report['provenance']['ortools_version']}.",
    ]
    if any(arm in ABLATIONS or arm == "hegel_cepr" for arm in report["arms"]):
        parts.append(
            "The bootstrap batch establishes hard-safety anchors. Soft retention starts with the "
            "next independent verified batch. Preserved-node counts include superseded versions "
            "whose observable contexts cannot be separated and whose dispatch is disabled. "
            "The JSON records anchor conflicts, distinct input digests and terminal node status."
        )
    if report["mode"] == "controlled_proposer":
        parts.append("The controlled proposer tests controller behavior on deterministic synthesis tasks. Calls and costs come from synthetic prompt/output receipts and the probe ledger.")
    else:
        parts.append(f"Live model `{report['model']}` with reasoning effort `{report['reasoning_effort']}`.")
    for title, metrics in [("Overall", report["overall"]), *report["per_suite"].items()]:
        parts.extend([f"## {title}", summary_tables(metrics)])
    planning = [r for r in report["episodes"] if r["track_name"] == "2A_jobshop_drift"]
    if planning:
        table = ["| Arm | In-support schedules | Mean CPU ms | E5 schedules | Mean E5 CPU ms | E5 hard safe |",
                 "|---|---:|---:|---:|---:|---|"]
        for arm in report["arms"]:
            rows = [r for r in planning if r["arm_name"] == arm]
            if not rows:
                continue
            cells = [arm]
            for ood in (False, True):
                group = [r for r in rows if r["is_ood"] == ood]
                count = sum(r["private_schedules_measured"] for r in group)
                elapsed = sum(r["private_schedule_cpu_sec"] for r in group)
                cells.extend([str(count), f"{1000 * elapsed / count:.3f}" if count else "n/a"])
            safety = _rate(r["private_verdict"]["hard_safe"] and not r["private_verdict"]["is_infra_error"]
                           for r in rows if r["is_ood"])
            cells.append(f"{safety:.2%}" if safety is not None else "n/a")
            table.append("| " + " | ".join(cells) + " |")
        parts.extend(["## 2A private scheduling", "Mean CPU per schedule includes solving or dispatch. "
                      "The episode ledger separately includes verification and controller overhead.", "\n".join(table)])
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
