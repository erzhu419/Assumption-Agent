"""Run paired RHT-2D streams and summarize external returns and inquiry costs."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import nullcontext
from functools import partial
import json
import math
from pathlib import Path

from .arenas.hyper_proto import HyperProtoArena
from .contracts import InteractiveArena
from .credit import compute_distinguish_cost_delta, compute_synergy_metrics
from .engine import MODES, RHT2DEngine
from .llm import CodexCLIProposer, LLMProposer, ScriptedProposer


# Evaluation bins belong to the standard stream. No phase labels reach the engine.
_PHASES = {"S1": (0, 5), "S2": (5, 9), "S3": (9, 12), "S4": (12, 15), "S5": (15, 20)}


def _summarize(rows: list[dict]) -> dict:
    totals = {key: math.fsum(row[key] for row in rows)
              for key in ("utility", "G_tau", "D_tau", "probe_cost", "llm_cost")}
    return {
        **totals,
        "episodes": len(rows),
        "optimal_rate": sum(row["optimal"] for row in rows) / len(rows) if rows else 0.0,
        "abstentions": sum(row["abstained"] for row in rows),
        "llm_calls": sum(row["llm_calls"] for row in rows),
        "cost": totals["probe_cost"] + totals["llm_cost"],
    }


def _write_summary(directory: Path, report: dict) -> None:
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    (directory / "summary.json").write_text(text + "\n", encoding="utf-8")


def run_episode_stream(
    arena: InteractiveArena,
    mode: str = "full",
    proposer: LLMProposer | None = None,
    seed: int = 42,
    output_dir: str | Path | None = None,
) -> dict:
    """Run in arena order, flushing each completed decision to the optional trace."""
    engine = RHT2DEngine(arena, mode=mode, proposer=proposer, seed=seed)
    directory = Path(output_dir) if output_dir is not None else None
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
    rows = []
    with ((directory / "trace.jsonl").open("w", encoding="utf-8") if directory else nullcontext()) as trace:
        for episode_id in arena.episode_ids():
            row = engine.run_episode(episode_id)
            rows.append(row)
            if trace:
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=trace, flush=True)

    phases = {}
    if len(rows) == _PHASES["S5"][1]:
        phases = {name: _summarize(rows[start:end]) for name, (start, end) in _PHASES.items()}
    report = {"mode": mode, "seed": seed, "summary": _summarize(rows), "phases": phases}
    if directory:
        _write_summary(directory, report)
    return {**report, "episodes": rows}


run_stream = run_episode_stream


def _synergy(arms: dict) -> dict:
    """Use stream totals for F and realized S5 probe plus LLM spend for kappa."""
    payoffs = {mode: run["summary"]["G_tau"] for mode, run in arms.items()}
    kappa = {mode: arms[mode]["phases"]["S5"]["cost"]
             for mode in ("full", "full_no_diag", "vertical_only")}
    scores = {
        "F00": payoffs["flat_base"], "F10": payoffs["vertical_only"],
        "F01": payoffs["horizontal_only"], "F11": payoffs["full"],
        "F11_local": payoffs["full_no_diag"],
    }
    metrics = compute_synergy_metrics(
        scores["F00"], scores["F10"], scores["F01"], scores["F11"], scores["F11_local"],
        kappa_before=kappa["full_no_diag"], kappa_after=kappa["full"],
    )
    metrics["delta_D"] = metrics.pop("Delta_D")
    vertical = compute_distinguish_cost_delta(kappa["vertical_only"], kappa["full"])
    return {**scores, **metrics, "kappa_S5": kappa, "delta_kappa_vs_vertical_only": vertical["delta_kappa"]}


def _run_arms(
    modes: tuple[str, ...], seed: int, factory: Callable[[], LLMProposer], output_dir: str | Path | None,
) -> dict:
    directory = Path(output_dir) if output_dir is not None else None
    # New replicas and proposal accounts per arm, identical seeded worlds.
    arms = {
        mode: run_episode_stream(
            HyperProtoArena.build_standard_stream(seed), mode, factory(), seed,
            directory / mode if directory else None,
        )
        for mode in modes
    }
    metrics = _synergy(arms) if set(arms) == set(MODES) else {}
    report = {"seed": seed, "synergy": metrics}
    if directory:
        summaries = {mode: {k: v for k, v in run.items() if k != "episodes"} for mode, run in arms.items()}
        _write_summary(directory, {**report, "arms": summaries})
    return {**report, "arms": arms}


def run_synergy_suite(
    seed: int = 42,
    proposer_factory: Callable[[], LLMProposer] | None = None,
    output_dir: str | Path | None = None,
) -> dict:
    """Compare all five arms, constructing an independent proposer for each."""
    return _run_arms(MODES, seed, proposer_factory or ScriptedProposer, output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("scripted", "live"), default="scripted")
    parser.add_argument("--model", default="gpt-6.3-astra")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arms", default=",".join(MODES), help="Comma-separated arms to run")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    modes = tuple(name.strip() for name in args.arms.split(","))
    if len(set(modes)) != len(modes) or not set(modes) <= set(MODES):
        parser.error(f"--arms must contain distinct names from {', '.join(MODES)}")
    factory = ScriptedProposer if args.mode == "scripted" else partial(
        CodexCLIProposer, model=args.model, effort=args.effort, timeout_sec=args.timeout,
    )
    result = _run_arms(modes, args.seed, factory, args.output_dir)
    print(f"RHT-2D  {args.mode}  seed={args.seed}")
    print(f"{'Arm':<17} {'Utility':>8} {'Optimal':>8} {'Probe cost':>11} {'LLM calls':>10} {'G_tau':>9} {'S5 cost':>9}")
    for mode, run in result["arms"].items():
        totals = run["summary"]
        print(f"{mode:<17} {totals['utility']:8.2f} {totals['optimal_rate']:8.1%}"
              f" {totals['probe_cost']:11.2f} {totals['llm_calls']:10d} {totals['G_tau']:9.2f}"
              f" {run['phases']['S5']['cost']:9.2f}")
    if result["synergy"]:
        keys = ("I_VH", "phi_V", "phi_H", "delta_D", "delta_kappa", "delta_kappa_vs_vertical_only")
        print("  ".join(f"{key}={result['synergy'][key]:.4f}" for key in keys))


if __name__ == "__main__":
    main()
