#!/usr/bin/env python3
"""Audit a V3-C1 same-state study and evaluate the pre-locked Gate 1 criteria."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
import statistics
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rht_2d.applicability import ApplicabilityLedger, ReuseOffer, evaluate_applicability_gate
from scripts.analyze_phase2_confirmation import (
    MAIN_EPISODES, PHASES, PHASE_BY_EPISODE, T1, TX, _check, _exact_row,
    _read, _reconcile_live_calls, _telemetry, compute_paired_contrast,
)
from scripts.run_phase2_confirmation import _write_atomic, write_json_atomic

_PRICE_UNIT = Fraction(1, 100)
_LLM_CALL_COST = Fraction(1, 5)
_LOCKED_SEEDS = {111, 112, 113, 114}
_AUDIT_ERRORS = (OSError, ValueError, KeyError, TypeError, ArithmeticError, IndexError, AttributeError)


@dataclass(frozen=True)
class _Outcome:
    payoff: Fraction
    cost: Fraction
    optimal: int
    probe_cost: Fraction
    llm_calls: int

    @classmethod
    def read(cls, row):
        # Recover price ticks before any differences, including the cost of revisions.
        _, probes, llm_cost, payoff = _exact_row(row)
        _check(probes >= 0 and (probes / _PRICE_UNIT).denominator == 1
               and llm_cost == row["llm_calls"] * _LLM_CALL_COST, "invalid cost")
        _check(type(row["optimal"]) is bool, "invalid optimality flag")
        return cls(payoff, probes + llm_cost, int(row["optimal"]), probes, row["llm_calls"])


@dataclass(frozen=True)
class _Pair:
    episode_id: str
    gate: int | None
    on: _Outcome
    off: _Outcome

    @classmethod
    def read(cls, record):
        eligible = record["eligible"]
        _check(type(eligible) is bool and eligible == (record["off_row"] is not None),
               "eligibility and OFF presence differ")
        on = _Outcome.read(record["on_row"])
        if not eligible:
            return cls(record["episode_id"], None, on, on)
        gate = record["gate_decision"]["g_i"]
        _check(type(gate) is int and gate in (0, 1), "invalid gate bit")
        return cls(record["episode_id"], gate, on, _Outcome.read(record["off_row"]))

    def deltas(self):
        return dict(delta_G=self.on.payoff - self.off.payoff,
                    delta_opt=self.on.optimal - self.off.optimal,
                    delta_cost=self.on.cost - self.off.cost)


def _contrast(values):
    """Exact contrasts, including exact ties and LOSO signs at the decision boundary."""
    result = compute_paired_contrast(values, values, tie_tol=0)
    n = len(values)
    total = sum(values.values())
    result["exact"] = dict(
        mean=str(total / n), median=str(statistics.median(values.values())),
        per_seed_diffs={str(seed): str(x) for seed, x in values.items()},
        leave_one_seed_out_means={str(seed): str((total - x) / (n - 1)) if n > 1 else None
                                  for seed, x in values.items()},
    )
    return result


def _effects(pairs, p):
    # The denominator includes every scheduled episode. p is always the pooled
    # probability for this arena, including in the phase and seed partitions.
    selection = gain = quality = Fraction()
    for pair in pairs:
        if pair.gate is None:
            continue
        delta = pair.on.payoff - pair.off.payoff
        selection += (pair.gate - p) * delta
        if not pair.gate:
            gain -= delta
            quality += pair.off.optimal - pair.on.optimal
    n = len(pairs)
    return dict(V_select=selection / n, delta_G_gated=gain / n, delta_opt_gated=quality / n)


def _paired(pairs):
    if not pairs:
        return dict(n=0, on=None, off=None, delta_G=None, delta_cost=None, delta_opt=None)
    n = len(pairs)

    def means(rows):
        return dict(G_tau=float(sum(r.payoff for r in rows) / n),
                    cost=float(sum(r.cost for r in rows) / n),
                    error_rate=float(Fraction(sum(1 - r.optimal for r in rows), n)),
                    probe_cost=float(sum(r.probe_cost for r in rows) / n),
                    llm_calls=float(Fraction(sum(r.llm_calls for r in rows), n)))

    deltas = [pair.deltas() for pair in pairs]
    exact = {key: sum((d[key] for d in deltas), Fraction()) / n for key in deltas[0]}
    return dict(n=n, on=means([pair.on for pair in pairs]), off=means([pair.off for pair in pairs]),
                exact={key: str(value) for key, value in exact.items()},
                **{key: float(value) for key, value in exact.items()})


def _breakdown(pairs):
    eligible = [pair for pair in pairs if pair.gate is not None]
    p = Fraction(sum(pair.gate for pair in eligible), len(eligible)) if eligible else None
    rate = Fraction(len(eligible), len(pairs))
    return dict(n=len(pairs), n_eligible=len(eligible), eligibility_rate=float(rate), eligibility_rate_exact=str(rate),
                p=float(p) if p is not None else None, p_exact=str(p) if p is not None else None,
                paired=_paired(eligible),
                by_gate={str(g): _paired([pair for pair in eligible if pair.gate == g]) for g in (0, 1)})


def summarize_arena(streams):
    """Summarize full 20-episode streams keyed by seed, without reading any files."""
    _check(streams, "missing seed streams")
    for rows in streams.values():
        _check([r["episode_id"] for r in rows] == MAIN_EPISODES, "invalid 20-episode schedule")
    data = {seed: list(map(_Pair.read, rows)) for seed, rows in streams.items()}
    pairs = [pair for stream in data.values() for pair in stream]
    result = _breakdown(pairs)
    # With no opportunities every treatment difference vanishes and p is undefined.
    p = Fraction(result["p_exact"] or 0)
    per_seed = {seed: _effects(stream, p) for seed, stream in data.items()}
    for key in ("V_select", "delta_G_gated", "delta_opt_gated"):
        result[key] = _contrast({seed: effects[key] for seed, effects in per_seed.items()})
    for g in (0, 1):
        slots = sorted({pair.episode_id for pair in pairs if pair.gate == g})
        result[f"slots_g{g}"] = slots
        result[f"distinct_slots_g{g}"] = len(slots)
    result["phases"] = {}
    for phase, span in PHASES.items():
        group = [pair for stream in data.values() for pair in stream[span]]
        effects = _effects(group, p)
        result["phases"][phase] = dict(
            **_breakdown(group), **{key: float(x) for key, x in effects.items()},
            exact={key: str(x) for key, x in effects.items()})
    return result


def _jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _asset_key(asset):
    # A single law can be dispatched through either passive route.
    role, identity, digest = (asset[k] for k in ("role", "identity", "impl_digest"))
    if role in ("promoted_passive", "passive_candidate"):
        role = "registered_law"
    _check(role in ("method", "registered_law", "diagonal", "trial_cache")
           and all(isinstance(x, str) and x for x in (identity, digest)), "invalid historical asset")
    return role, identity, digest


def _read_offer(asset, scope):
    offer = ReuseOffer(**{**asset, "scope": tuple(asset["scope"])})
    _check(offer.scope == scope and isinstance(offer.source_deploy, str)
           and offer.evidence_mode in ("passive", "sealed_passive", "active")
           and type(asset["admission_ok"]) is bool and type(asset["conflict_or_refuted"]) is bool,
           "invalid reuse scope, mode or admission flags")
    return offer


def _settle(record, trace, signature, scope, ledger, historical):
    """Advance only from settled ON history. A registered candidate need not have succeeded."""
    eid = trace["episode_id"]
    committed, settled = record["committed_assets"], record["settled_assets"]
    passed, abstained = trace["passed"], trace["abstained"]
    _check(type(passed) is bool and type(abstained) is bool
           and isinstance(committed, list) and isinstance(settled, list)
           and bool(committed) == (passed and not abstained), f"{eid} inconsistent committed assets")
    if committed:
        roles = {asset["role"] for asset in committed}
        _check({"method", "registered_law"} <= roles and len(roles) == len(committed),
               f"{eid} missing or duplicated committed asset")
    evidence = trace["decision_evidence"]
    receipts = {(r["kind"], r["subject_id"], r["code_digest"]) for r in trace["receipts"] if r["passed"]}
    winners = []
    for asset in committed:
        winner = _read_offer(asset, scope)
        role, identity, digest = _asset_key(asset)
        if role == "method":
            valid = identity == evidence["predicate_id"] and ("predicate", identity, digest) in receipts
        elif role == "diagonal":
            valid = trace["diagonal_transfer"] and (role, identity, digest) in historical
        elif role == "trial_cache":
            valid = digest == evidence["solver_digest"] and (role, identity, digest) in historical
        else:
            valid = (identity == evidence["law_id"] and digest == evidence["solver_digest"]
                     and ("production", identity, digest) in receipts)
        _check(valid, f"{eid} committed asset disagrees with ON execution")
        winners.append(winner)
    ledger.record_committed(winners, signature, passed=passed, abstained=abstained)
    historical.update(map(_asset_key, settled))
    historical.update(map(_asset_key, committed))


def _audit_pair(record, trace, ledger, historical):
    pair = _Pair.read(record)
    eid = pair.episode_id
    _check(record["on_row"] == trace and record["phase"] == PHASE_BY_EPISODE[eid],
           f"{eid} trace or phase mismatch")
    signature = record["x_i"]
    _check(_sha256(record["snapshot_digest"]) and isinstance(signature, dict)
           and signature["control_eligible"] is trace["control_eligible"]
           and {"numeric_maps", "record_lists", "action_count", "action_budget",
                "deploy_mode", "host_passive_coverage"} <= signature.keys(),
           f"{eid} missing snapshot or public signature")
    # Restore immutable structural keys after the JSON round trip.
    signature = dict(signature, record_lists=tuple(
        dict(r, path=tuple(r["path"]), leaf_arities=tuple(r["leaf_arities"]),
             container_tag_parity=tuple(map(tuple, r["container_tag_parity"])))
        for r in signature["record_lists"]))
    scope = trace["family_tag"], signature["deploy_mode"]
    offer, gate = record["offer"], record["gate_decision"]
    if pair.gate is None:
        _check(offer is None and gate is None, f"{eid} unexpected offer or decision")
    else:
        _check(_asset_key(offer) in historical, f"{eid} reuse offer lacks prior ON provenance")
        offer = _read_offer(offer, scope)
        _check(all(record["off_row"][key] == trace[key]
                   for key in ("step_index", "family_tag", "control_eligible")),
               f"{eid} inconsistent ON/OFF public state")
        a, h, c, d = (gate[k] for k in ("A_i", "H_pos", "C_i", "D_i"))
        allow = bool(a and h and not c and not d)
        _check(all(type(x) is bool for x in (a, h, c, d))
               and a is offer.admission_ok and c is offer.conflict_or_refuted
               and gate["allow"] is allow and pair.gate == int(allow),
               f"{eid} inconsistent gate decision")
        expected = evaluate_applicability_gate(
            offer, signature, ledger, admission_ok=offer.admission_ok, conflict_or_refuted=offer.conflict_or_refuted)
        _check(gate == dict(asdict(expected), reasons=list(expected.reasons)), f"{eid} gate replay mismatch")
    for name, expected in pair.deltas().items():
        _check(Fraction(str(record[name])) == expected, f"{eid} {name} mismatch")
    _settle(record, trace, signature, scope, ledger, historical)


def _audit_calls(directory, manifest, provenance, totals, seen, safety):
    from scripts.run_v3_c1_study import fold_attempt_journal

    live = manifest["mode"] == "live"
    physical = fold_attempt_journal(_jsonl(directory / "attempts.jsonl"))
    safety["physical_calls"] += len(physical)
    safety["outcome_unknown"] += sum(c["outcome_unknown"] for c in physical)
    calls = provenance["calls"]
    _check(all(c["physical"] is live for c in calls)
           and physical == (calls if live else []), "physical attempt journal mismatch")
    safety["simulated_calls"] += 0 if live else len(calls)
    for call in physical:
        attempt = call["attempt_id"]
        _check(attempt and attempt not in seen, "duplicate physical attempt ID")
        seen.add(attempt)
        _check(call["attempt_state"] == "released" and call["outcome_unknown"] is False
               and call["account"] in manifest["accounts"] and _sha256(call["prompt_sha256"])
               and call["model"] == manifest["model"] and call["effort"] == manifest["effort"]
               and type(call["ok"]) is bool and call["timeout"] is call["error"].startswith("timeout after ")
               and math.isfinite(call["elapsed_sec"]) and call["elapsed_sec"] >= 0
               and call["failovers"] in (0, 1) and call["rate_limits"] in (0, 1), "physical receipt")
        totals[call["account"]].update(
            calls=1, ok=int(call["ok"]), errors=int(not call["ok"]), timeouts=int(call["timeout"]),
            failovers=call["failovers"], rate_limits=call["rate_limits"], outcome_unknown=0)
    return calls


def _audit_stream(root, unit, manifest, totals, seen, safety):
    directory = root / unit
    status = _read(directory / "status.json")
    provenance = _read(directory / "provenance.json")
    calls = _audit_calls(directory, manifest, provenance, totals, seen, safety)
    _check(status["status"] == "completed" and status["unit"] == provenance["unit"] == unit,
           "incomplete or misidentified stream")
    _check(provenance["model_version"] == manifest["model"] and provenance["effort"] == manifest["effort"],
           "model or effort mismatch")
    records = _jsonl(directory / "counterfactuals.jsonl")
    trace = _jsonl(directory / "trace.jsonl")
    _check([r["episode_id"] for r in records] == MAIN_EPISODES
           and [r["step_index"] for r in trace] == list(range(len(MAIN_EPISODES))),
           "incomplete schedule")
    _check(len({r["snapshot_digest"] for r in records}) == len(records), "duplicate pre-decision snapshot")
    _check(provenance["settled_assets"] == {r["episode_id"]: r["settled_assets"] for r in records},
           "settled asset lineage mismatch")
    expected = []
    programs = {"on": {}, "off": {}}
    ledger, historical, executed = ApplicabilityLedger(), set(), set()
    for record, reference in zip(records, trace):
        _audit_pair(record, reference, ledger, historical)
        eid = record["episode_id"]
        # New bindings can share an earlier implementation. A diagonal package
        # is registered as a whole and has no individual execution receipt.
        executed.update((r["kind"], r["code_digest"]) for r in reference["receipts"] if r["passed"])
        for asset in record["settled_assets"]:
            role, _, digest = _asset_key(asset)
            kind = "predicate" if role == "method" else "solve"
            _check(role == "diagonal" or (kind, digest) in executed, f"{eid} missing ON receipt for asset")
        for branch in programs:
            row = record[branch + "_row"]
            if row is None:
                continue
            _check(row["mode"] == "full" and row["episode_id"] == eid
                   and row["llm_calls"] == len(row["calls"]), f"{eid} {branch} identity or billing")
            _telemetry(safety, row)
            safety[branch + "_episodes"] += 1
            safety[branch + "_calls"] += row["llm_calls"]
            expected.extend((branch, eid, method) for method in row["calls"])
            programs[branch][eid] = list(dict.fromkeys(r["code_digest"] for r in row["receipts"]))
    _check(expected == [(c["branch"], c["episode_id"], c["method"]) for c in calls],
           "ON/OFF call lineage mismatch")
    _check(programs == provenance["program_digests"], "program digest lineage mismatch")
    for doc in (provenance, status):
        for branch in programs:
            _check(doc[branch + "_episodes"] == len(programs[branch]), "branch episode count")
        _check(doc["episodes"] == sum(map(len, programs.values())), "episode count")
        _check(doc["llm_calls"] == doc["billed_calls"] == len(calls)
               and doc["physical_calls"] == sum(c["physical"] for c in calls)
               and doc["outcome_unknown_calls"] == 0, "billing totals")
    return records


def _audit(root, manifest):
    from scripts.run_v3_c1_study import MAX_EPISODES, is_blind_seed, validate_schedule

    arenas, seeds = manifest["arenas"], manifest["seeds"]
    _check(manifest["mode"] in ("live", "scripted"), "invalid study mode")
    _check(validate_schedule(seeds, arenas, mode=manifest["mode"]) == manifest["max_episodes"],
           "episode cap mismatch")
    units = {f"{arena}/seed_{seed}": (arena, seed) for arena in arenas for seed in seeds}
    errors, seen = [], set()
    totals, streams = defaultdict(Counter), defaultdict(dict)
    safety = Counter(physical_calls=0, simulated_calls=0, llm_calls=0, outcome_unknown=0, post_neg_io=0,
                     on_episodes=0, off_episodes=0, on_calls=0, off_calls=0, total_episodes=0)
    directories = {str(d.relative_to(root)) for d in root.glob("*/seed_*")}
    discovered = set(directories)
    try:
        order = _jsonl(root / "run_order.jsonl")
        discovered.update(e["unit"] for e in order)
        starts = Counter(e["unit"] for e in order if e["event"] == "started")
        _check(starts == Counter(units.keys()) and all(e["unit"] in units for e in order),
               "expected a single start for every stream")
        _check(directories == units.keys(), "unexpected or missing stream directory")
    except _AUDIT_ERRORS as exc:
        errors.append(f"Stream schedule ({exc})")
    for unit, (arena, seed) in units.items():
        try:
            streams[arena][seed] = _audit_stream(root, unit, manifest, totals, seen, safety)
        except _AUDIT_ERRORS as exc:
            errors.append(f"{unit} ({exc})")

    safety["billed_calls"] = safety["llm_calls"]
    try:
        stats = _read(root / "account_pool_stats.json")
        report = _read(root / "run_summary.json")
        _check(stats.pop("reconciliation_errors", []) == [] and report["reconciliation_errors"] == [],
               "persistent account pool reconciliation errors")
        if manifest["mode"] == "live":
            _reconcile_live_calls(manifest, dict(safety, account_pool_stats=stats), totals, errors)
            _check(manifest["accounts"] and all(
                s["in_flight"] == 0 and 0 <= s["max_in_flight"] <= manifest["per_account_workers"]
                for s in stats.values()), "account pool concurrency or outstanding calls")
        else:
            _check(stats == {} and manifest["accounts"] == [] and safety["physical_calls"] == 0
                   and safety["simulated_calls"] == safety["billed_calls"], "scripted billing mismatch")
        _check(report["incomplete"] == 0 and not report["incomplete_units"]
               and report["completed"] + report["skipped_completed"] == len(units), "incomplete study")
        _check(report["episodes"] == safety["total_episodes"] <= MAX_EPISODES
               and report["outcome_unknown_calls"] == safety["outcome_unknown"]
               and all(report[key] == safety[key] for key in
                       ("on_episodes", "off_episodes", "physical_calls", "billed_calls")), "run totals mismatch")
    except _AUDIT_ERRORS as exc:
        errors.append(f"Run accounting ({exc})")
    # The validated manifest excludes both holdouts. Check for unlisted
    # attempts too, without opening any such stream or constructing a world.
    observed = {name.rsplit("/seed_", 1)[-1] for name in discovered if isinstance(name, str)}
    blind = {abs(int(s)) for s in observed if s.removeprefix("-").isdecimal() and is_blind_seed(int(s))}
    complete = sum(map(len, streams.values()))
    integrity = dict(safety, errors=errors, complete=not errors and complete == len(units),
                     completed_units=complete, expected_units=len(units), blind_seeds=len(blind))
    return {a: summarize_arena(s) for a, s in streams.items() if s}, integrity


_CRITERIA = {
    "selection": "Mean V_select > 0 in both arenas",
    "loso": "All four leave-one-seed-out means > 0 in both arenas",
    "payoff": "Mean gated payoff change > 0 in both arenas",
    "quality": "Mean gated optimality change ≥ −0.025 in both arenas",
    "selectivity": "0.05 < p < 0.95 and at least three slots per gate value in both arenas",
    "integrity": "Full accounting, equal physical and billed calls, no safety violations",
}


def evaluate_gate_1(arenas, integrity, manifest):
    """Decide from exact values. A rehearsal cannot authorize a confirmation."""
    locked = (manifest["mode"] == "live" and set(manifest["seeds"]) == _LOCKED_SEEDS
              and set(manifest["arenas"]) == {T1, TX}
              and manifest["model"] == "gpt-6.2-sol" and manifest["effort"] == "low")

    def both(test):
        return set(arenas) == {T1, TX} and all(test(a) for a in arenas.values())

    def stable(a):
        loso = a["V_select"]["exact"]["leave_one_seed_out_means"]
        return len(loso) == 4 and all(Fraction(x) > 0 for x in loso.values())

    criteria = dict(
        selection=both(lambda a: Fraction(a["V_select"]["exact"]["mean"]) > 0),
        loso=both(stable),
        payoff=both(lambda a: Fraction(a["delta_G_gated"]["exact"]["mean"]) > 0),
        quality=both(lambda a: Fraction(a["delta_opt_gated"]["exact"]["mean"]) >= -Fraction(1, 40)),
        selectivity=both(lambda a: a["p_exact"] is not None
                         and Fraction(1, 20) < Fraction(a["p_exact"]) < Fraction(19, 20)
                         and min(a["distinct_slots_g0"], a["distinct_slots_g1"]) >= 3),
        integrity=(integrity["complete"] and not integrity["errors"]
                   and integrity["physical_calls"] == integrity["billed_calls"]
                   and integrity["outcome_unknown"] == integrity["post_neg_io"] == integrity["blind_seeds"] == 0),
    )
    go = locked and all(criteria.values())
    return dict(go=go, decision="GO" if go else "NO-GO", locked_design=locked, criteria=criteria)


def analyze(root: Path) -> dict:
    root = Path(root)
    manifest = _read(root / "manifest.json")
    arenas, integrity = _audit(root, manifest)
    return dict(manifest=manifest, integrity=integrity, arenas=arenas,
                gate_1=evaluate_gate_1(arenas, integrity, manifest))


def _fmt(number):
    return "—" if number is None else f"{number:.6f}"


def markdown(summary):
    gate, audit, manifest = summary["gate_1"], summary["integrity"], summary["manifest"]
    lines = ["# V3-C1 same-state ON/OFF study", "",
             f"**Gate 1 {gate['decision']}** · {manifest['mode']} · seeds {', '.join(map(str, manifest['seeds']))}",
             "", f"Recorded {audit['on_episodes']} ON and {audit['off_episodes']} OFF episodes, "
             f"{audit['physical_calls']} physical calls, {audit['billed_calls']} billed calls "
             f"({audit['simulated_calls']} simulated), {audit['outcome_unknown']} unknown outcomes "
             f"and {audit['post_neg_io']} post-negative I/O violations. "
             f"Found {audit['blind_seeds']} holdout seeds and {len(audit['errors'])} integrity errors.", ""]
    if not gate["locked_design"]:
        lines += ["This run is outside the locked live design. Its results are descriptive.", ""]
    lines += [f"- {'PASS' if gate['criteria'][k] else 'FAIL'} — {label}" for k, label in _CRITERIA.items()]
    if audit["errors"]:
        lines += ["", "## Integrity errors", ""] + [f"- {error}" for error in audit["errors"]]
    lines += ["", "Effects use all 20 slots per seed and the pooled acceptance rate among eligible offers "
              "in each arena. Gated changes estimate immediate gains over the V2 reference. "
              "Intervals use a two-sided Student t distribution and are omitted for degenerate contrasts."]
    for name, data in summary["arenas"].items():
        lines += ["", f"## {name}", "",
                  f"{data['n_eligible']} of {data['n']} episodes eligible, p = {_fmt(data['p'])}. "
                  f"Accepted in {data['distinct_slots_g1']} slots and rejected in {data['distinct_slots_g0']}.",
                  "", "| Effect | Mean | Median | Sample SD | 95% CI | W/T/L |",
                  "|---|---:|---:|---:|---|---|"]
        for effect in ("V_select", "delta_G_gated", "delta_opt_gated"):
            result = data[effect]
            ci = result["ci_95_two_sided"]
            interval = "—" if ci is None else f"[{_fmt(ci[0])}, {_fmt(ci[1])}]"
            wtl = "/".join(str(result["win_tie_loss"][k]) for k in ("wins", "ties", "losses"))
            lines.append(f"| {effect} | {_fmt(result['mean'])} | {_fmt(result['median'])} | "
                         f"{_fmt(result['sample_sd_ddof1'])} | {interval} | {wtl} |")
        lines += ["", "| Seed | V_select | LOSO mean | ΔG gated | ΔOpt gated |", "|---|---:|---:|---:|---:|"]
        for seed, value in data["V_select"]["per_seed_diffs"].items():
            lines.append(f"| {seed} | {_fmt(value)} | {_fmt(data['V_select']['leave_one_seed_out_means'][seed])} "
                         f"| {_fmt(data['delta_G_gated']['per_seed_diffs'][seed])} "
                         f"| {_fmt(data['delta_opt_gated']['per_seed_diffs'][seed])} |")
        lines += ["", "| Gate | Pairs | Mean G ON | Mean G OFF | ΔG | Error ON | Error OFF | Cost ON | Cost OFF |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for g, stats in data["by_gate"].items():
            on, off = stats["on"] or {}, stats["off"] or {}
            values = (on.get("G_tau"), off.get("G_tau"), stats["delta_G"], on.get("error_rate"),
                      off.get("error_rate"), on.get("cost"), off.get("cost"))
            lines.append(f"| {g} | {stats['n']} | " + " | ".join(map(_fmt, values)) + " |")
        lines += ["", "| Phase | Eligible | p | ΔG ON−OFF | V_select | ΔG gated | ΔOpt gated |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for phase, stats in data["phases"].items():
            values = (stats["p"], stats["paired"]["delta_G"], stats["V_select"],
                      stats["delta_G_gated"], stats["delta_opt_gated"])
            lines.append(f"| {phase} | {stats['n_eligible']}/{stats['n']} | " + " | ".join(map(_fmt, values)) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    root = parser.parse_args(argv).input_dir
    summary = analyze(root)
    write_json_atomic(root / "v3_c1_summary.json", summary)
    _write_atomic(root / "v3_c1_report.md", markdown(summary).encode())
    return summary


if __name__ == "__main__":
    result = main()
    print(json.dumps(result["gate_1"], allow_nan=False))
    sys.exit(0 if result["integrity"]["complete"] else 1)
