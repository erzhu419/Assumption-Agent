#!/usr/bin/env python3
"""Run V2 reference trajectories and their first-offer counterfactuals.

Each stream is one durable unit. Reopening the same output directory recovers
receipts and starts only units that have never been attempted.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import asdict
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import threading
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))

from rht_2d.engine import RHT2DEngine
from rht_2d.llm import DEFAULT_POOL_ACCOUNTS, CodexAccountPool, CodexCLIProposer, ScriptedProposer
from scripts.analyze_phase2_confirmation import PHASE_BY_EPISODE, _exact_row
from scripts.run_phase2_confirmation import (
    ARENAS, EPISODES, _append_durable, _attempt_counts, _exclusive_output, _read, _resume_journal,
    _sha, _utc, _write_atomic, fold_attempt_journal as _fold, write_json_atomic,
)


MAX_EPISODES = 320
LIVE_SEEDS_BY_VERSION = {
    "v3_c1": (111, 112, 113, 114),
    "v3_c1b": (115, 116, 117, 118),
}


def is_blind_seed(seed: int) -> bool:
    # Random aliases opposite signs of an integer.
    return abs(seed) in range(201, 209) or abs(seed) in range(301, 309)


def validate_schedule(seeds, arenas, *, mode="scripted", gate_version="v3_c1"):
    if not seeds or any(type(s) is not int or s <= 0 or is_blind_seed(s) for s in seeds):
        raise ValueError("Only positive, non-blind development seeds are permitted")
    if gate_version not in LIVE_SEEDS_BY_VERSION:
        raise ValueError("Unknown gate version")
    allowed = LIVE_SEEDS_BY_VERSION[gate_version]
    if mode == "live" and not set(seeds).issubset(allowed):
        raise ValueError(f"Live seeds for {gate_version} must be drawn from {allowed}")
    if not arenas or not set(arenas) <= ARENAS.keys():
        raise ValueError("Unknown arena")
    if len(set(seeds)) != len(seeds) or len(set(arenas)) != len(arenas):
        raise ValueError("Duplicate seed or arena")
    limit = len(seeds) * len(arenas) * 40
    if limit > MAX_EPISODES:
        raise ValueError(f"Schedule exceeds the {MAX_EPISODES}-episode cap")
    return limit


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("scripted", "live"), default="scripted")
    parser.add_argument("--seeds")
    parser.add_argument("--gate-version", choices=tuple(LIVE_SEEDS_BY_VERSION), default="v3_c1")
    parser.add_argument("--arenas", default=",".join(ARENAS))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--effort", default="low")
    parser.add_argument("--accounts", default=",".join(DEFAULT_POOL_ACCOUNTS))
    parser.add_argument("--accounts-root", type=Path)
    parser.add_argument("--per-account-workers", type=int, default=8)
    parser.add_argument("--max-workers", type=int, default=24)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    try:
        args.seeds = (list(LIVE_SEEDS_BY_VERSION[args.gate_version]) if args.seeds is None
                      else [int(s) for s in args.seeds.split(",")])
        args.arenas = [a.strip() for a in args.arenas.split(",")]
        args.max_episodes = validate_schedule(args.seeds, args.arenas, mode=args.mode,
                                              gate_version=args.gate_version)
    except ValueError as exc:
        parser.error(str(exc))
    args.accounts = [a.strip() for a in args.accounts.split(",")] if args.mode == "live" else []
    if any(a.lower() in ("", "none", "reconciliation_errors") for a in args.accounts):
        parser.error("Live execution requires an account pool")
    if min(args.per_account_workers, args.max_workers) < 1:
        parser.error("Worker limits must be positive")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Timeout must be positive and finite")
    args.output_dir = args.output_dir.resolve()
    if args.output_dir.is_relative_to(ROOT / "rht_2d"):
        parser.error("Cannot write inside the core")
    return args


def fold_attempt_journal(events):
    """Validate branch attribution even for the release recorded by the pool."""
    events = list(events)
    identities = {}
    for e in events:
        identity = (e["branch"], e["episode_id"], e["method"])
        if (e["branch"] not in ("on", "off") or e["physical"] is not True
                or identities.setdefault(e["attempt_id"], identity) != identity):
            raise ValueError("Invalid attempt journal branch or proposal identity")
    return _fold(events)


# The audit sink belongs to the worker. Neither a deepcopy of the engine nor a
# copy of its call ledger owns the receipts for the shared pool.
_proposal = ContextVar("v3_c1_proposal")
_branch = ContextVar("v3_c1_branch")


class _RecordingEngine(RHT2DEngine):
    def _propose(self, w, method, **context):
        token = _proposal.set(dict(episode_id=w.eid, method=method))
        try:
            return super()._propose(w, method, **context)
        finally:
            _proposal.reset(token)


class _RecordingProposer(CodexCLIProposer):
    def _attempt(self, command, prompt, alias):
        path, branch, eid = _branch.get()
        attempt = _proposal.get()
        if attempt["episode_id"] != eid:
            raise ValueError("Attempt outside its scheduled branch")
        attempt.update(branch=branch, attempt_id=uuid.uuid4().hex, physical=True)
        _append_durable(path, dict(**attempt, phase="started", started_at_utc=_utc(),
                                   account=alias, model=self.model, effort=self.effort,
                                   prompt_sha256=_sha(prompt.encode("utf-8"))))
        result = super()._attempt(command, prompt, alias)
        call = result[0]
        _append_durable(path, dict(**attempt, phase="returned", returned_at_utc=_utc(),
                                   **asdict(call), elapsed_sec=call.latency_sec,
                                   timeout=call.error.startswith("timeout after "),
                                   estimated_tokens=call.estimated_tokens, failovers=0, rate_limits=0))
        attempt["returned"] = True
        return result


class _RecordingPool(CodexAccountPool):
    def release(self, alias, **outcome):
        super().release(alias, **outcome)
        attempt = _proposal.get({})
        if attempt.pop("returned", False):
            path, _, _ = _branch.get()
            _append_durable(path, dict(**attempt, phase="released", released_at_utc=_utc(),
                                       account=alias, failovers=int(outcome.get("failed_over", False)),
                                       rate_limits=int(outcome.get("rate_limited", False))))


def _json_fraction(value):
    if isinstance(value, Fraction):
        return str(value)
    raise TypeError(f"Unserializable signature field {type(value)}")


def _pair(result):
    on, off = result["on_row"], result["off_row"]
    eid = result["episode_id"]
    if result["eligible"] != (off is not None) or (eid == EPISODES[0] and off is not None):
        raise ValueError("Unexpected fork eligibility")
    _, on_probe, on_llm, on_gain = _exact_row(on)
    _, off_probe, off_llm, off_gain = _exact_row(off or on)
    return dict(result, phase=PHASE_BY_EPISODE[eid],
                x_i=json.loads(json.dumps(result["x_i"], default=_json_fraction, allow_nan=False)),
                delta_G=float(on_gain - off_gain), delta_opt=int(on["optimal"]) - int((off or on)["optimal"]),
                delta_cost=float(on_probe + on_llm - off_probe - off_llm))


class _Stream:
    def __init__(self, args, pool, arena, seed):
        self.args, self.pool, self.arena, self.seed = args, pool, arena, seed
        self.key = f"{arena}/seed_{seed}"
        self.path = args.output_dir / self.key
        self.journal = self.path / "attempts.jsonl"
        self.status = self.path / "status.json"
        self.provenance = self.path / "provenance.json"
        self.programs = {}
        self.digests = {"on": {}, "off": {}}
        self.settled_assets = {}
        self.billed = []

    def _record(self, branch, eid, row, sources):
        if (row["episode_id"] != eid or eid in self.digests[branch]
                or row["llm_calls"] != len(row["calls"])):
            raise ValueError("Invalid episode identity or billing")
        self.billed.extend((branch, eid, method) for method in row["calls"])
        ids = list(dict.fromkeys(r["code_digest"] for r in row["receipts"]))
        self.digests[branch][eid] = ids
        self.programs.update({d: sources[d] for d in ids if d in sources})

    def execute(self):
        args = self.args
        validate_schedule([self.seed], [self.arena], mode=args.mode, gate_version=args.gate_version)
        arena = ARENAS[self.arena].build_standard_stream(self.seed)
        proposer = (_RecordingProposer(model=args.model, effort=args.effort, timeout_sec=args.timeout,
                                       account_pool=self.pool) if self.pool else ScriptedProposer())
        engine = _RecordingEngine(arena, mode="full", seed=self.seed, proposer=proposer,
                                  applicability_gate_version=args.gate_version)
        for eid in EPISODES:
            programs = {}

            def enter(branch, branch_engine):
                if branch != ("off" if programs else "on") or branch in programs:
                    raise ValueError("Out-of-order or repeated continuation")
                if branch == "off" and eid not in self.digests["on"]:
                    raise ValueError("OFF started before ON settled")
                _branch.set((self.journal, branch, eid))
                programs[branch] = branch_engine.programs_by_digest

            def settle_on(row):
                self._record("on", eid, row, programs["on"])
                _append_durable(self.path / "trace.jsonl", row)

            token = _branch.set(None)
            try:
                result = engine.run_episode_with_counterfactual(
                    eid, branch_callback=enter, on_settled=settle_on)
            finally:
                _branch.reset(token)
            pair = _pair(result)
            if pair["episode_id"] != eid or list(programs) != (["on", "off"] if pair["eligible"] else ["on"]):
                raise ValueError("Unexpected branch lineage")
            if pair["eligible"]:
                self._record("off", eid, pair["off_row"], programs["off"])
            self.settled_assets[eid] = pair["settled_assets"]
            _append_durable(self.path / "counterfactuals.jsonl", pair)
            if not args.quiet:
                print(f"{self.key} {eid} eligible={pair['eligible']} delta_G={pair['delta_G']}",
                      file=sys.stderr, flush=True)

    def finish(self, *, error=None, recovered=False, warnings=None):
        if recovered and self.provenance.exists():
            provenance = _read(self.provenance)
            counts = {k: provenance[k] for k in ("llm_calls", "billed_calls", "physical_calls",
                                                 "outcome_unknown_calls", "episodes", "on_episodes", "off_episodes")}
        else:
            # Recover settled rows in billing order, including a final ON
            # whose OFF continuation or pair write was interrupted.
            records = self.path / "counterfactuals.jsonl"
            if recovered and records.exists():
                for pair in _resume_journal(records, warnings):
                    self.settled_assets[pair["episode_id"]] = pair["settled_assets"]
                    for branch in ("on", "off"):
                        if pair[f"{branch}_row"] is not None:
                            self._record(branch, pair["episode_id"], pair[f"{branch}_row"], {})
            trace = self.path / "trace.jsonl"
            if recovered and trace.exists():
                for row in _resume_journal(trace, warnings):
                    if row["episode_id"] not in self.digests["on"]:
                        self._record("on", row["episode_id"], row, {})
            events = _resume_journal(self.journal, warnings) if self.journal.exists() else []
            calls = fold_attempt_journal(events)
            if not self.pool:
                calls = [dict(branch=b, episode_id=e, method=m, physical=False, account=None,
                              model=self.args.model, effort=self.args.effort) for b, e, m in self.billed]
            on, off = len(self.digests["on"]), len(self.digests["off"])
            counts = dict(on_episodes=on, off_episodes=off, episodes=on + off,
                          llm_calls=len(self.billed), billed_calls=len(self.billed), **_attempt_counts(calls))
            provenance = dict(unit=self.key, model_version=self.args.model, effort=self.args.effort,
                              calls=calls, recovered=recovered, program_digests=self.digests,
                              programs_by_digest=self.programs, settled_assets=self.settled_assets, **counts)
            write_json_atomic(self.provenance, provenance)
            if not error and self.pool:
                receipts = [(c["branch"], c["episode_id"], c["method"]) for c in calls]
                if (receipts != self.billed or len(receipts) != counts["physical_calls"]
                        or any(c["attempt_state"] != "released" for c in calls)):
                    error = "Physical attempts disagree with settled branch calls"
        state = "incomplete_error" if error else "completed"
        status = _read(self.status) if self.status.exists() else {"unit": self.key}
        status.update(status=state, finished_at_utc=_utc(), error=error, **counts)
        write_json_atomic(self.status, status)
        return status


def _prepare(args, pool):
    manifest = dict(mode=args.mode, gate_version=args.gate_version, seeds=args.seeds,
                    arenas=args.arenas, model=args.model,
                    effort=args.effort, accounts=args.accounts, accounts_root=str(pool.accounts_root) if pool else None,
                    per_account_workers=args.per_account_workers, max_workers=args.max_workers,
                    timeout_sec=args.timeout, max_episodes=args.max_episodes,
                    driver_digest=_sha(Path(__file__).read_bytes()),
                    core_digest=_sha(b"".join(p.read_bytes() for p in sorted((ROOT / "rht_2d").rglob("*.py")))))
    path = args.output_dir / "manifest.json"
    if path.exists():
        previous = _read(path)
        if any(previous.get(k) != v for k, v in manifest.items()):
            raise RuntimeError("Cannot resume a different V3-C1 study")
    elif any(args.output_dir.iterdir()):
        raise RuntimeError("Refusing a non-empty output directory without a manifest")
    else:
        write_json_atomic(path, dict(manifest, started_at_utc=_utc()))
        _write_atomic(args.output_dir / "run_order.jsonl", b"")


def _reserve_live(root, pool, pending):
    """Reserve each live stream once across output directories sharing this pool."""
    registry = pool.accounts_root / ".rht_2d_v3_c1"
    owner = dict(output_dir=str(root), manifest_sha256=_sha((root / "manifest.json").read_bytes()))
    with _exclusive_output(registry):
        path = registry / "reservations.json"
        reservations = _read(path) if path.exists() else {}
        for unit in pending:
            if reservations.setdefault(unit.key, owner) != owner:
                raise RuntimeError(f"Live stream already reserved by another study: {unit.key}")
        write_json_atomic(path, reservations)


def _save_stats(root, pool, units, *, baseline=None):
    """Rebuild durable totals, including interrupted calls from earlier processes."""
    live = pool.snapshot_stats() if pool else {}
    path = root / "account_pool_stats.json"
    previous = _read(path) if path.exists() else {}
    errors = list(previous.get("reconciliation_errors", []))
    summary = root / "run_summary.json"
    if summary.exists():
        errors.extend(_read(summary).get("reconciliation_errors", []))
    stats = {alias: dict(calls=0, ok=0, errors=0, timeouts=0, failovers=0, rate_limits=0, outcome_unknown=0,
                         in_flight=s["in_flight"],
                         max_in_flight=max(s["max_in_flight"], previous.get(alias, {}).get("max_in_flight", 0)))
             for alias, s in live.items()}
    for unit in units:
        if unit.provenance.exists():
            for call in _read(unit.provenance)["calls"]:
                if call["physical"]:
                    record = stats[call["account"]]
                    record["calls"] += 1
                    record["ok" if call["ok"] else "errors"] += 1
                    record["timeouts"] += int(call["timeout"])
                    record["outcome_unknown"] += int(call["outcome_unknown"])
                    for key in ("failovers", "rate_limits"):
                        record[key] += call[key]
    # Compare a final snapshot or a previous terminal report on resume.
    # In-flight snapshots can include calls without durable provenance yet.
    if baseline is not None or summary.exists():
        for alias, snapshot in live.items():
            for key in ("calls", "ok", "errors", "rate_limits", "failovers"):
                expected = (baseline[alias][key] + snapshot[key] if baseline is not None
                            else previous.get(alias, {}).get(key))
                if stats[alias][key] != expected:
                    errors.append(f"Pool accounting mismatch for {alias} {key}: "
                                  f"pool={expected}, provenance={stats[alias][key]}")
            if snapshot["in_flight"]:
                errors.append(f"Pool accounting mismatch for {alias} in_flight={snapshot['in_flight']}")
    if errors:
        stats["reconciliation_errors"] = list(dict.fromkeys(errors))
    write_json_atomic(path, stats)
    return stats


def main(argv=None):
    args = parse_args(argv)
    root = args.output_dir
    pool = (_RecordingPool(args.accounts, per_account_concurrency=args.per_account_workers,
                           accounts_root=args.accounts_root) if args.mode == "live" else None)
    with _exclusive_output(root):
        _prepare(args, pool)
        units = [_Stream(args, pool, arena, seed) for arena in args.arenas for seed in args.seeds]
        warnings = []
        order = root / "run_order.jsonl"
        prior = {e["unit"] for e in _resume_journal(order, warnings)} if order.exists() else set()
        lock = threading.Lock()

        def event(unit, name):
            with lock:
                _append_durable(order, dict(unit=unit.key, event=name, timestamp_utc=_utc()))
                if pool and name in ("completed", "incomplete_error"):
                    # Once all receipts are durable a mismatch is conclusive,
                    # even if the process exits before writing the summary.
                    baseline = previous if all(u.provenance.exists() for u in units) else None
                    _save_stats(root, pool, units, baseline=baseline)

        pending = []
        summary = Counter(completed=0, skipped_completed=0, skipped_incomplete=0, executed_episodes=0)
        for unit in units:
            if unit.key not in prior and not unit.path.exists():
                pending.append(unit)
                continue
            state = _read(unit.status)["status"] if unit.status.exists() else None
            if state not in ("completed", "incomplete_error") or not unit.provenance.exists():
                state = unit.finish(error="Interrupted stream. No retry permitted.",
                                    recovered=True, warnings=warnings)["status"]
            label = "skipped_completed" if state == "completed" else "skipped_incomplete"
            summary[label] += 1
            event(unit, label)
        previous = _save_stats(root, pool, units)
        if pool and pending:
            if previous.get("reconciliation_errors"):
                raise RuntimeError("; ".join(previous["reconciliation_errors"]))
            _reserve_live(root, pool, pending)

        def run(unit):
            unit.path.mkdir(parents=True, exist_ok=False)
            for name in ("attempts.jsonl", "trace.jsonl", "counterfactuals.jsonl"):
                _write_atomic(unit.path / name, b"")
            write_json_atomic(unit.status, dict(unit=unit.key, status="running", started_at_utc=_utc()))
            event(unit, "started")
            error = None
            try:
                unit.execute()
            except Exception:
                error = traceback.format_exc()
            status = unit.finish(error=error, warnings=warnings)
            event(unit, status["status"])
            return status

        with ThreadPoolExecutor(max_workers=args.max_workers) as workers:
            for status in workers.map(run, pending):
                summary["executed_episodes"] += status["episodes"]
                summary["completed"] += int(status["status"] == "completed")
        stats = _save_stats(root, pool, units, baseline=previous)
        incomplete = []
        for unit in units:
            status = _read(unit.status)
            if status["status"] != "completed":
                incomplete.append(unit.key)
            for k in ("episodes", "on_episodes", "off_episodes", "physical_calls", "billed_calls",
                      "outcome_unknown_calls"):
                summary[k] += status[k]
        errors = stats.get("reconciliation_errors", [])
        report = dict(summary, finished_at_utc=_utc(), incomplete=len(incomplete),
                      incomplete_units=incomplete, warnings=warnings, reconciliation_errors=errors)
        write_json_atomic(root / "run_summary.json", report)
        if errors:
            raise RuntimeError("; ".join(errors))
        return report


if __name__ == "__main__":
    result = main()
    print(json.dumps(result, allow_nan=False))
    sys.exit(int(bool(result["incomplete"])))
