"""Run paired RHT-2D streams and summarize external returns and inquiry costs."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from functools import partial
from itertools import combinations, permutations
import json
import math
from pathlib import Path
import statistics
import sys
import threading
from typing import TextIO

from .arenas import HyperProtoArena, StatefulServiceArena, TxRecoveryArena
from .contracts import InteractiveArena
from .credit import compute_distinguish_cost_delta, compute_synergy_metrics, summarize_behavior
from .engine import CORE_MODES, MODES, RHT2DEngine
from .llm import (
    DEFAULT_PER_ACCOUNT_CONCURRENCY, DEFAULT_POOL_ACCOUNTS,
    CodexAccountPool, CodexCLIProposer, LLMProposer, ScriptedProposer,
)


ARENAS = {"hyper_proto": HyperProtoArena, "stateful_service": StatefulServiceArena,
          "tx_recovery": TxRecoveryArena}

# Evaluation bins belong to the standard stream. No phase labels reach the engine.
_PHASES = {"S1": (0, 5), "S2": (5, 9), "S3": (9, 12), "S4": (12, 15), "S5": (15, 20)}
_STATELESS = ("flat_base", "vertical_only")
_ARM_METRICS = ("utility", "optimal_rate", "probe_cost", "llm_calls", "G_tau")
_SYNERGY_METRICS = ("I_VH", "phi_V", "phi_H", "delta_D", "delta_kappa")
_SYNERGY_COMPONENTS = ("I_local", "I_U", "I_cost_savings", "delta_D_lifecycle", "delta_D_suffix")
_BEHAVIOR_METRICS = (
    "resynthesis_count", "destructive_single_sample_promotions", "zero_new_evidence_revision_loops",
    "shadow_candidates_active", "shadow_promoted", "shadow_rejected",
)
_ORG_METRICS = ("delta_org_full", "delta_org_local", "opt_diff_full", "opt_diff_local")
_S4_RATES = ("R0", "R00")
_PROGRESS_LOCK = threading.Lock()


def compute_external_reference_baselines(arena: InteractiveArena) -> dict:
    """Exact evaluator-only expectations, scoring a detached copy after the stream.

    Uniform actions are complete sets or commit-ending words. Average within
    each episode first, so larger action spaces receive no additional weight.
    Protocol-only adapters need not expose evaluator snapshots.
    """
    arena_type = next((cls for cls in ARENAS.values() if isinstance(arena, cls)), None)
    if arena_type is None:
        return {}
    snapshot = arena.stream_summary(include_audit=True)
    evaluator = arena_type(snapshot.audit_metadata.values())
    scores = {"random_legal": []}
    if isinstance(evaluator, TxRecoveryArena):
        scores["mirror"] = []
    for view in snapshot.public_views:
        actions = view.available_actions
        if isinstance(evaluator, TxRecoveryArena):
            commit = (view.context["commit_op"],)
            prefix = tuple(token for token in actions if token != commit[0])
            choices = {
                "random_legal": (order + commit for order in permutations(prefix)),
                "mirror": (prefix + commit, prefix[::-1] + commit),
            }
        else:
            choices = {"random_legal": combinations(actions, view.action_budget)}
        for policy, legal in choices.items():
            outcomes = [evaluator.execute_production(view.episode_id, choice) for choice in legal]
            scores[policy].append((statistics.fmean(o.utility for o in outcomes),
                                   statistics.fmean(o.optimal for o in outcomes)))
    return {
        policy: {
            "G_tau": math.fsum(u for u, _ in episodes),
            "optimal_rate": statistics.fmean(p for _, p in episodes) if episodes else 0.0,
            "probe_cost": 0.0, "llm_calls": 0,
        }
        for policy, episodes in scores.items()
    }


def _summarize(rows: list[dict]) -> dict:
    totals = {key: math.fsum(row[key] for row in rows)
              for key in ("utility", "G_tau", "D_tau", "probe_cost", "llm_cost")}
    return {
        **totals,
        **summarize_behavior(rows),
        "episodes": len(rows),
        "optimal_rate": sum(row["optimal"] for row in rows) / len(rows) if rows else 0.0,
        "abstentions": sum(row["abstained"] for row in rows),
        "llm_calls": sum(row["llm_calls"] for row in rows),
        "cost": totals["probe_cost"] + totals["llm_cost"],
    }


def _s4_rates(rows: list[dict]) -> dict[str, float]:
    """Use every scheduled return episode in the denominator, including abstentions."""
    optimal_without_calls = [row for row in rows if row["optimal"] and row["llm_calls"] == 0]
    return {
        "R0": len(optimal_without_calls) / len(rows),
        "R00": sum(row["probe_cost"] == 0 for row in optimal_without_calls) / len(rows),
    }


def _write_summary(directory: Path, report: dict, filename: str = "summary.json") -> None:
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    (directory / filename).write_text(text + "\n", encoding="utf-8")


def run_episode_stream(
    arena: InteractiveArena,
    mode: str = "full",
    proposer: LLMProposer | None = None,
    seed: int = 42,
    output_dir: str | Path | None = None,
    *,
    proposer_factory: Callable[[], LLMProposer] | None = None,
    arena_factory: Callable[[], InteractiveArena] | None = None,
    max_episode_workers: int = 1,
    progress_stream: TextIO | None = None,
) -> dict:
    """Report completions immediately and flush the contiguous trace in arena order."""
    return _run_stream(
        arena, mode, proposer, seed, output_dir, proposer_factory=proposer_factory,
        arena_factory=arena_factory, max_episode_workers=max_episode_workers, progress_stream=progress_stream,
    )


def _run_stream(
    arena: InteractiveArena, mode: str, proposer: LLMProposer | None, seed: int, output_dir: str | Path | None,
    *, proposer_factory: Callable[[], LLMProposer] | None, arena_factory: Callable[[], InteractiveArena] | None,
    max_episode_workers: int, progress_stream: TextIO | None, episode_slots: threading.BoundedSemaphore | None = None,
    arena_name: str | None = None,
) -> dict:
    parallel = (max_episode_workers > 1 and mode in _STATELESS
                and arena_factory is not None and proposer_factory is not None)
    if not parallel:
        engine = RHT2DEngine(arena, mode=mode, proposer=proposer, seed=seed)
    directory = Path(output_dir) if output_dir is not None else None
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    pending: dict[int, tuple[dict, list[dict], dict[str, str]]] = {}
    provenance = {"calls": [], "code_digests": {}, "programs_by_digest": {}}
    slots = episode_slots or nullcontext()

    def execute(worker: RHT2DEngine, episode_id: str) -> tuple[dict, list[dict], dict[str, str]]:
        # A proposer may have an existing ledger. Include only this episode's
        # attempts, including retries whose prompts differ from the original.
        ledger = getattr(worker.proposer, "call_ledger", ())
        start = len(ledger)
        row = worker.run_episode(episode_id)
        if not directory:
            return row, [], {}
        calls = []
        for i, method in enumerate(row.get("calls", ()), start):
            call = ledger[i] if i < len(ledger) else worker.proposer
            calls.append(dict(
                episode_id=episode_id, method=method, model=getattr(call, "model", None),
                effort=getattr(call, "effort", None), prompt_sha256=getattr(call, "prompt_sha256", None),
            ))
        digests = dict.fromkeys(r["code_digest"] for r in row.get("receipts", ()))
        return row, calls, {d: worker.programs_by_digest[d] for d in digests}

    def complete(index: int, row: dict, calls: list[dict], programs: dict[str, str]) -> None:
        if progress_stream is not None:
            with _PROGRESS_LOCK:
                print(f"seed={seed} {mode} {row['episode_id']} G_tau={row['G_tau']:.2f}"
                      f" llm_calls={row['llm_calls']}", file=progress_stream, flush=True)
        pending[index] = row, calls, programs
        while len(rows) in pending:
            ready, attempts, sources = pending.pop(len(rows))
            rows.append(ready)
            if trace:
                provenance["calls"].extend(attempts)
                provenance["code_digests"][ready["episode_id"]] = list(sources)
                provenance["programs_by_digest"].update(sources)
                print(json.dumps(ready, ensure_ascii=False, allow_nan=False), file=trace, flush=True)

    with ((directory / "trace.jsonl").open("w", encoding="utf-8") if directory else nullcontext()) as trace:
        if parallel:
            episode_ids = list(arena.episode_ids())

            def isolated(episode_id: str) -> tuple[dict, list[dict], dict[str, str]]:
                with slots:
                    worker = RHT2DEngine(arena_factory(), mode=mode, proposer=proposer_factory(), seed=seed)
                    return execute(worker, episode_id)

            workers = min(max_episode_workers, max(1, len(episode_ids)))
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {executor.submit(isolated, eid): i for i, eid in enumerate(episode_ids)}
                for future in as_completed(futures):
                    complete(futures[future], *future.result())
        else:
            for index, episode_id in enumerate(arena.episode_ids()):
                with slots:
                    result = execute(engine, episode_id)
                complete(index, *result)

    summary = _summarize(rows)
    summary["external_references"] = compute_external_reference_baselines(arena)
    phases = {}
    if len(rows) == _PHASES["S5"][1]:
        phases = {name: _summarize(rows[start:end]) for name, (start, end) in _PHASES.items()}
        start, end = _PHASES["S4"]
        rates = _s4_rates(rows[start:end])
        phases["S4"].update(rates)
        summary.update(rates, C_S5=phases["S5"]["cost"])
    report = {"mode": mode, "seed": seed, "summary": summary, "phases": phases}
    if arena_name is not None:
        report["arena"] = arena_name
    if directory:
        _write_summary(directory, provenance, "provenance.json")
        _write_summary(directory, report)
    return {**report, "episodes": rows}


run_stream = run_episode_stream


def _classic_synergy(arms: dict) -> dict:
    """Use stream totals for F. Legacy kappa_S5 denotes realized S5 expenditure."""
    def interaction(key: str) -> float:
        values = {mode: run["summary"][key] for mode, run in arms.items()}
        return values["full"] - values["vertical_only"] - values["horizontal_only"] + values["flat_base"]

    payoffs = {mode: run["summary"]["G_tau"] for mode, run in arms.items()}
    costs = {mode: arms[mode]["phases"].get("S5", {}).get("cost")
             for mode in ("full", "full_no_diag", "vertical_only")}
    scores = {
        "F00": payoffs["flat_base"], "F10": payoffs["vertical_only"],
        "F01": payoffs["horizontal_only"], "F11": payoffs["full"],
        "F11_local": payoffs["full_no_diag"],
    }
    comparable = costs["full_no_diag"] is not None and costs["full"] is not None
    metrics = compute_synergy_metrics(
        scores["F00"], scores["F10"], scores["F01"], scores["F11"], scores["F11_local"],
        kappa_before=costs["full_no_diag"] if comparable else None,
        kappa_after=costs["full"] if comparable else None,
    )
    metrics["delta_D"] = metrics.pop("Delta_D")
    if None not in costs.values():
        vertical = compute_distinguish_cost_delta(costs["vertical_only"], costs["full"])
        metrics.update(C_S5=costs, kappa_S5=costs, delta_kappa_vs_vertical_only=vertical["delta_kappa"])
    return {
        **scores, **metrics,
        "I_U": interaction("utility"), "I_cost_savings": -interaction("cost"),
    }


def _run_pairs(
    modes: Sequence[str], directories: dict[int, Path | None], factory: Callable[[], LLMProposer],
    max_arm_workers: int, max_episode_workers: int, progress_stream: TextIO | None,
    arena_name: str = "hyper_proto",
) -> dict:
    """Schedule all seed/arm pairs together and collect results in input order."""
    if arena_name not in ARENAS:
        raise ValueError(f"Unknown arena {arena_name!r}")
    arena_type = ARENAS[arena_name]
    pairs = [(seed, mode) for seed in directories for mode in modes]
    # Nested stateless executors must not multiply the suite's worker budget.
    slots = None
    if max_arm_workers > 1 and max_episode_workers > 1:
        slots = threading.BoundedSemaphore(max(max_arm_workers, max_episode_workers))

    def run_arm(pair: tuple[int, str]) -> dict:
        seed, mode = pair
        directory = directories[seed]
        build = partial(arena_type.build_standard_stream, seed)
        parallel = mode in _STATELESS and max_episode_workers > 1
        return _run_stream(
            build(), mode, None if parallel else factory(), seed, directory / mode if directory else None,
            arena_factory=build, proposer_factory=factory, max_episode_workers=max_episode_workers,
            progress_stream=progress_stream, episode_slots=slots, arena_name=arena_name,
        )

    if max_arm_workers > 1 and len(pairs) > 1:
        with ThreadPoolExecutor(max_workers=min(max_arm_workers, len(pairs))) as executor:
            runs = dict(zip(pairs, executor.map(run_arm, pairs), strict=True))
    else:
        runs = {pair: run_arm(pair) for pair in pairs}
    return {seed: {mode: runs[seed, mode] for mode in modes} for seed in directories}


def _synergy(arms: dict) -> dict:
    """Keep the original factorial fixed and report independent matched contrasts."""
    metrics = _classic_synergy(arms) if set(CORE_MODES) <= set(arms) else {}
    if "full" in arms and "full_no_diag" in arms:
        full, local = arms["full"], arms["full_no_diag"]
        metrics["delta_D_lifecycle"] = full["summary"]["G_tau"] - local["summary"]["G_tau"]
        full_suffix = full["phases"].get("S5", {}).get("G_tau")
        local_suffix = local["phases"].get("S5", {}).get("G_tau")
        if full_suffix is not None and local_suffix is not None:
            metrics["delta_D_suffix"] = full_suffix - local_suffix
    if "flat_strong" in arms:
        flat = arms["flat_strong"]["summary"]
        for mode, label in (("full", "full"), ("full_no_diag", "local")):
            if mode in arms:
                summary = arms[mode]["summary"]
                metrics[f"delta_org_{label}"] = summary["G_tau"] - flat["G_tau"]
                metrics[f"opt_diff_{label}"] = summary["optimal_rate"] - flat["optimal_rate"]
    return metrics


def _seed_report(seed: int, arms: dict, directory: Path | None, account_pool: CodexAccountPool | None,
                 arena_name: str = "hyper_proto") -> dict:
    report = {"seed": seed, "arena": arena_name, "synergy": _synergy(arms),
              "external_references": next(iter(arms.values()))["summary"]["external_references"]}
    if account_pool is not None:
        report["pool_stats"] = account_pool.snapshot_stats()
    if directory:
        summaries = {mode: {k: v for k, v in run.items() if k != "episodes"} for mode, run in arms.items()}
        _write_summary(directory, {**report, "arms": summaries})
    return {**report, "arms": arms}


def _run_arms(
    modes: Sequence[str], seed: int, factory: Callable[[], LLMProposer], output_dir: str | Path | None,
    *,
    arena_name: str = "hyper_proto",
    max_arm_workers: int = 1,
    max_episode_workers: int = 1,
    account_pool: CodexAccountPool | None = None,
    progress_stream: TextIO | None = None,
) -> dict:
    directory = Path(output_dir) if output_dir is not None else None
    arms = _run_pairs(modes, {seed: directory}, factory, max_arm_workers, max_episode_workers,
                      progress_stream, arena_name)
    return _seed_report(seed, arms[seed], directory, account_pool, arena_name)


def run_synergy_suite(
    seed: int = 42,
    proposer_factory: Callable[[], LLMProposer] | None = None,
    output_dir: str | Path | None = None,
    *,
    arena_name: str = "hyper_proto",
    max_arm_workers: int = 1,
    max_episode_workers: int = 1,
    account_pool: CodexAccountPool | None = None,
    progress_stream: TextIO | None = None,
) -> dict:
    """Compare all six arms, constructing an independent proposer for each."""
    return _run_arms(
        MODES, seed, proposer_factory or ScriptedProposer, output_dir, arena_name=arena_name,
        max_arm_workers=max_arm_workers, max_episode_workers=max_episode_workers,
        account_pool=account_pool, progress_stream=progress_stream,
    )


run_ablation_suite = run_synergy_suite


def _aggregate(modes: Sequence[str], reports: dict[int, dict]) -> dict:
    def stats(values: list[float]) -> dict[str, float]:
        return {"mean": statistics.fmean(values), "std": statistics.pstdev(values)}

    # Phase-specific statistics require the same phase in every matched stream.
    arms = {}
    behavior = {}
    rates = {}
    for mode in modes:
        runs = [report["arms"][mode] for report in reports.values()]
        arms[mode] = {key: stats([run["summary"][key] for run in runs]) for key in _ARM_METRICS}
        costs = [run["phases"].get("S5", {}).get("cost") for run in runs]
        if None not in costs:
            arms[mode]["S5_cost"] = stats(costs)
        behavior[mode] = {key: stats([run["summary"][key] for run in runs]) for key in _BEHAVIOR_METRICS}
        evidence = [run["summary"]["evidence_source_counts"] for run in runs]
        behavior[mode]["evidence_source_counts"] = {
            source: stats([counts[source] for counts in evidence]) for source in evidence[0]
        }
        rates[mode] = {key: stats([run["summary"][key] for run in runs]) for key in _S4_RATES
                       if all(key in run["summary"] for run in runs)}
    available = set.intersection(*(set(report["synergy"]) for report in reports.values()))
    synergy = {}
    if set(CORE_MODES) <= set(modes):
        synergy = {key: stats([report["synergy"][key] for report in reports.values()])
                   for key in _SYNERGY_METRICS if key in available}
    components = {key: stats([report["synergy"][key] for report in reports.values()])
                  for key in _SYNERGY_COMPONENTS if key in available}
    organization = {key: stats([report["synergy"][key] for report in reports.values()])
                    for key in _ORG_METRICS if key in available}
    references = [report["external_references"] for report in reports.values()]
    return {
        "arms": arms, "synergy": synergy, "synergy_components": components,
        "behavior": behavior,
        "external_references": {
            name: {key: stats([ref[name][key] for ref in references]) for key in metrics}
            for name, metrics in references[0].items()
        },
        "organization": organization,
        "S4": rates, "C_S5": {mode: arms[mode]["S5_cost"] for mode in modes if "S5_cost" in arms[mode]},
    }


def run_multi_seed_suite(
    modes: Sequence[str], seeds: Sequence[int], factory: Callable[[], LLMProposer], output_dir: str | Path | None,
    *,
    arena_name: str = "hyper_proto",
    max_workers: int = 1,
    parallel_stateless_episodes: bool = True,
    account_pool: CodexAccountPool | None = None,
    progress_stream: TextIO | None = None,
) -> dict:
    """Run paired streams and report means and population standard deviations across seeds."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and distinct")
    if not modes or len(set(modes)) != len(modes) or not set(modes) <= set(MODES):
        raise ValueError(f"modes must contain distinct names from {', '.join(MODES)}")
    if max_workers < 1:
        raise ValueError("max_workers must be positive")
    episode_workers = max_workers if parallel_stateless_episodes else 1
    if len(seeds) == 1:
        return _run_arms(
            modes, seeds[0], factory, output_dir, arena_name=arena_name, max_arm_workers=max_workers,
            max_episode_workers=episode_workers, account_pool=account_pool, progress_stream=progress_stream,
        )

    root = Path(output_dir) if output_dir is not None else None
    directories = {seed: root / f"seed_{seed}" if root else None for seed in seeds}
    arms = _run_pairs(modes, directories, factory, max_workers, episode_workers, progress_stream, arena_name)
    # The pool spans seeds. Only the combined report can attribute its counters accurately.
    reports = {seed: _seed_report(seed, arms[seed], directories[seed], None, arena_name) for seed in seeds}
    summary = {"seeds": list(seeds), "aggregate": _aggregate(modes, reports)}
    if account_pool is not None:
        summary["pool_stats"] = account_pool.snapshot_stats()
    # The original HyperProto file has a fixed root schema. All tracks
    # include the reference table under aggregate as well.
    references = summary["aggregate"]["external_references"]
    if arena_name != "hyper_proto":
        summary.update(arena=arena_name, external_references=references)
    if root:
        _write_summary(root, summary, "multi_seed_summary.json")
    return {**summary, "arena": arena_name, "external_references": references, "per_seed": reports}


def _print_seed(mode_name: str, result: dict) -> None:
    print(f"RHT-2D  {mode_name}  seed={result['seed']}  arena={result['arena']}")
    print(f"{'Arm':<17} {'Utility':>8} {'Optimal':>8} {'Probe cost':>11} {'LLM calls':>10} {'G_tau':>9}"
          f" {'S5 cost':>9} {'R0':>8} {'R00':>8}")
    for mode, run in result["arms"].items():
        totals = run["summary"]
        suffix = f"{totals['C_S5']:9.2f}" if "C_S5" in totals else f"{'n/a':>9}"
        rates = "".join(f" {totals[k]:8.1%}" if k in totals else f" {'n/a':>8}" for k in _S4_RATES)
        print(f"{mode:<17} {totals['utility']:8.2f} {totals['optimal_rate']:8.1%}"
              f" {totals['probe_cost']:11.2f} {totals['llm_calls']:10d} {totals['G_tau']:9.2f}"
              f" {suffix}{rates}")
    if result["synergy"]:
        keys = (*_SYNERGY_METRICS, *_SYNERGY_COMPONENTS, "delta_kappa_vs_vertical_only", *_ORG_METRICS)
        print("  ".join(f"{key}={result['synergy'][key]:.4f}" for key in keys if key in result["synergy"]))


def _print_aggregate(aggregate: dict) -> None:
    def cell(stats: dict) -> str:
        return f"{stats['mean']:.2f} ± {stats['std']:.2f}"

    print("Multi-seed aggregate (mean ± population std)")
    keys = (*_ARM_METRICS, "S5_cost", *_S4_RATES)
    print(f"{'Arm':<17}" + "".join(f"{key:>16}" for key in keys))
    for mode, metrics in aggregate["arms"].items():
        values = {**metrics, **aggregate["S4"][mode]}
        print(f"{mode:<17}" + "".join(f"{cell(values[key]) if key in values else 'n/a':>16}" for key in keys))
    if aggregate["synergy"] or aggregate["synergy_components"] or aggregate["organization"]:
        synergy = {**aggregate["synergy"], **aggregate["synergy_components"], **aggregate["organization"]}
        print("  ".join(f"{key}={cell(value)}" for key, value in synergy.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arena", choices=tuple(ARENAS), default="hyper_proto")
    parser.add_argument("--mode", choices=("scripted", "live"), default="scripted")
    parser.add_argument("--model", default="gpt-6.3-astra")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", help="Comma-separated integer seeds, overriding --seed")
    parser.add_argument("--arms", default=",".join(MODES), help="Comma-separated arms to run")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--accounts", help=f"Live account aliases (default {','.join(DEFAULT_POOL_ACCOUNTS)}). "
                        "Use 'none' or an empty string for single-router execution")
    parser.add_argument("--accounts-root", type=Path, help="Account directory (default CODEX_ACCOUNTS_ROOT or ~/.codex-accounts)")
    parser.add_argument("--per-account-workers", type=int, default=DEFAULT_PER_ACCOUNT_CONCURRENCY)
    parser.add_argument("--max-workers", type=int, help="Total worker limit (default pool capacity or 1)")
    parser.add_argument("--no-parallel-episodes", action="store_true", help="Run each arm's episodes sequentially")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-episode progress on stderr")
    args = parser.parse_args()
    modes = tuple(name.strip() for name in args.arms.split(","))
    if len(set(modes)) != len(modes) or not set(modes) <= set(MODES):
        parser.error(f"--arms must contain distinct names from {', '.join(MODES)}")
    try:
        seeds = [args.seed] if args.seeds is None else [int(s) for s in args.seeds.split(",")]
    except ValueError:
        parser.error("--seeds requires comma-separated integers")
    if len(set(seeds)) != len(seeds):
        parser.error("--seeds must contain distinct seeds")
    if args.per_account_workers < 1 or (args.max_workers is not None and args.max_workers < 1):
        parser.error("Worker limits must be positive")

    pool = None
    factory = ScriptedProposer
    if args.mode == "live":
        accounts = DEFAULT_POOL_ACCOUNTS
        if args.accounts is not None:
            accounts = () if args.accounts.strip().lower() in ("", "none") else tuple(
                name.strip() for name in args.accounts.split(",")
            )
        if accounts:
            try:
                pool = CodexAccountPool(accounts, per_account_concurrency=args.per_account_workers,
                                        accounts_root=args.accounts_root)
            except ValueError as exc:
                parser.error(str(exc))
        factory = partial(CodexCLIProposer, model=args.model, effort=args.effort,
                          timeout_sec=args.timeout, account_pool=pool)

    result = run_multi_seed_suite(
        modes, seeds, factory, args.output_dir, arena_name=args.arena,
        max_workers=args.max_workers or (pool.max_concurrency if pool else 1),
        parallel_stateless_episodes=not args.no_parallel_episodes, account_pool=pool,
        progress_stream=None if args.quiet else sys.stderr,
    )
    if len(seeds) == 1:
        _print_seed(args.mode, result)
    else:
        for report in result["per_seed"].values():
            _print_seed(args.mode, report)
        _print_aggregate(result["aggregate"])
    if pool is not None:
        fields = ("calls", "ok", "errors", "failovers", "max_in_flight")
        print("Codex account pool")
        for alias, stats in result["pool_stats"].items():
            print(f"{alias:<18} " + "  ".join(f"{key}={stats[key]}" for key in fields))


if __name__ == "__main__":
    main()
