"""Run paired DiscoverPhysics experiments and score their sealed evaluation panels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import math
import os
from pathlib import Path
from statistics import fmean
from time import perf_counter

# One process per independent block. The fits only use small dense matrices.
if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np

from .controller import ARMS, Controller
from .models import clear_caches, predict_mean
from .simulator import CANDIDATES, FORCED, PREFIX, REPLAY, TIMES, WORLDS, Environment, seed_streams


MODES = ("replay", "active")
STARTS = ("split", "pooled")
CHECKPOINTS = (8, 12, 16, 20)
CELLS = ("near_low", "near_high", "transition_low", "transition_high", "far_low", "far_high")
FULL = "RRHT-Full"
COMPARATORS = ("Flat-BMD-Open", "Tree-FrozenAncestor")
TARGETS = ("extra_dimensions", "yukawa")
METRICS = ("L", "L_crossed", "L_t20", "rollouts_used", "wall_ms", "edits_accepted",
           "pool_events", "fit_failures")


def cell_errors(prediction, truth, designs):
    """Normalize by each cell's total displacement from its exact initial positions."""
    initial = np.array([(d.r0 * math.cos(d.angle), d.r0 * math.sin(d.angle)) for d in designs])
    numerator = np.square(prediction - truth).reshape(6, -1).sum(axis=1)
    denominator = np.square(truth - initial[:, None, :]).reshape(6, -1).sum(axis=1)
    return numerator / np.maximum(denominator, 1e-12)


def endpoints(errors):
    values = np.log(1e-4 + np.asarray(errors))
    if values.shape != (4, 6) or not np.isfinite(values).all():
        raise ValueError("Expected four checkpoints with six finite cell losses each")
    return {"L": float(values.mean()), "L_crossed": float(values[:, [1, 4]].mean()),
            "L_t20": float(values[-1].mean())}


def _episode(env, mode, start, arm, keys):
    started = perf_counter()
    agent = Controller(arm, start, env.sigma_obs, np.random.default_rng(keys[0]))
    errors, queries = [], []
    for i in range(20):
        if mode == "replay":
            design = REPLAY[i]
        elif i < len(PREFIX):
            design = PREFIX[i]
        elif i in FORCED:
            design = FORCED[i]
        else:
            design = agent.choose(i)
            if design not in CANDIDATES:
                raise ValueError("Controller selected a design outside the candidate set")
        queries.append([design.r0, design.q, design.v_tan, design.angle])
        agent.predict(design, i, t_start=0.)
        agent.observe(env.observe(i, design))
        if i + 1 in CHECKPOINTS:
            # Only the external scorer sees the panel. Its RNG is independent of acquisition.
            rng = np.random.default_rng(keys[1 + len(errors)])
            mean = predict_mean(agent.posterior(), env.panel, TIMES, rng, agent.meter)
            errors.append(cell_errors(mean, env.truth, env.panel))
    if not 0 <= agent.meter.used <= 65_536:
        raise RuntimeError("Invalid rollout charge")
    return {
        "mode": mode, "start": start, "arm": arm,
        **endpoints(errors), "E_tc": np.asarray(errors).tolist(),
        "rollouts_used": agent.meter.used, "wall_ms": (perf_counter() - started) * 1e3,
        "edits_accepted": agent.edits_accepted, "pool_events": agent.pool_events,
        "fit_failures": agent.fit_failures, "gate_events": agent.gate_events, "queries": queries,
    }


def run_block(seed, world, modes=MODES):
    """Reuse noiseless truth and numerical work across arms with independent ledgers."""
    clear_caches()
    env = Environment(world, seed)
    keys = seed_streams(seed)[2].integers(2**63, size=1 + len(CHECKPOINTS))
    return [
        {"seed": seed, "world": world, **_episode(env, mode, start, arm, keys)}
        for mode, start, arm in product(modes, STARTS, ARMS)
    ]


def run_sweep(seeds=8, workers=None, modes=MODES, *, progress=False):
    jobs = list(product(range(seeds), WORLDS, (modes,)))
    if workers is None:
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        workers = min(20, available or 1)
    if workers == 1:
        return [row for job in jobs for row in run_block(*job)]
    rows = []
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        for i, block in enumerate(pool.map(run_block, *zip(*jobs)), 1):
            rows.extend(block)
            if progress and (i == 1 or i % len(WORLDS) == 0):
                print(f"{i}/{len(jobs)} seed and world pairs in {perf_counter() - started:.1f}s",
                      flush=True)
    return rows


def _gate(world, split, pooled, seeds):
    d, p = split["D"], pooled["D"]
    if world in TARGETS:
        checks = {
            "split": d >= math.log(1 / 0.85),
            "wins": split["wins"] >= math.ceil(0.75 * seeds),
            "interaction": d - p >= math.log(1.10),
            "crossed": split["D_crossed"] > 0,
        }
    else:
        checks = {"pooled": p >= -math.log(1.05)}
    return {
        "D_split": d, "D_pooled": p, "interaction": d - p,
        "wins_split": split["wins"], "crossed_split": split["D_crossed"],
        "checks": checks, "passed": all(checks.values()),
    }


def summarize(rows, seeds):
    """Pair by explicit seed, independent of process scheduling and row order."""
    index = {(r["mode"], r["world"], r["start"], r["arm"], r["seed"]): r for r in rows}
    expected = seeds * len(MODES) * len(WORLDS) * len(STARTS) * len(ARMS)
    if len(index) != len(rows) or len(rows) != expected:
        raise ValueError("Expected one run for each mode, world, start, arm and seed")
    rollouts = [r["rollouts_used"] for r in rows]
    summary = {
        "seeds": seeds, "runs": len(rows), "checkpoints": CHECKPOINTS, "cells": CELLS,
        "rollouts": {"min": min(rollouts), "max": max(rollouts), "total": sum(rollouts)},
        "resources": {}, "metrics": {}, "gates": {}, "passed": {},
    }
    for mode in MODES:
        subset = [r for r in rows if r["mode"] == mode]
        summary["resources"][mode] = {
            "runs": len(subset),
            "rollouts": sum(r["rollouts_used"] for r in subset),
            "fit_failures": sum(r["fit_failures"] for r in subset),
        }
        summary["metrics"][mode] = metrics = {}
        summary["gates"][mode] = gates = {}
        for world in WORLDS:
            metrics[world] = stats = {}
            for start in STARTS:
                stats[start] = {}
                full = [index[mode, world, start, FULL, s] for s in range(seeds)]
                for arm in ARMS:
                    runs = [index[mode, world, start, arm, s] for s in range(seeds)]
                    stats[start][arm] = result = {
                        m: fmean(r[m] for r in runs) for m in METRICS
                    }
                    if arm != FULL:
                        for m in ("L", "L_crossed", "L_t20"):
                            result["D" + m[1:]] = fmean(
                                r[m] - f[m] for r, f in zip(runs, full)
                            )
                        result["wins"] = sum(r["L"] > f["L"] for r, f in zip(runs, full))
            gates[world] = {
                arm: _gate(world, stats["split"][arm], stats["pooled"][arm], seeds)
                for arm in COMPARATORS
            }
        summary["passed"][mode] = all(g["passed"] for group in gates.values() for g in group.values())
    return summary


def _verdict(passed):
    return "PASS" if passed else "FAIL"


def gate_report(summary):
    n = summary["seeds"]
    lines = [
        "## Stop-loss gate", "",
        "Positive paired differences (comparator minus RRHT-Full) favor RRHT-Full. "
        "All comparisons must pass in each mode. Extra dimensions and Yukawa require "
        f"split gain ≥ log(1/0.85), at least {math.ceil(0.75*n)}/{n} split wins, "
        "split minus pooled gain ≥ log(1.10) and positive split gain on crossed cells. "
        "The other worlds require pooled gain ≥ −log(1.05).", "",
    ]
    if n != 8:
        lines += ["This run uses the 75% win threshold provisionally. The decision needs eight seeds.", ""]
    for mode, groups in summary["gates"].items():
        lines += [
            f"### {mode.title()} — {_verdict(summary['passed'][mode])}", "",
            "| World | Comparator | Split | Wins | Pooled | Split − pooled | Crossed | Verdict | Failed checks |",
            "|---|---|---:|---:|---:|---:|---:|---|---|",
        ]
        for world, arms in groups.items():
            for arm, g in arms.items():
                failed = ", ".join(k for k, ok in g["checks"].items() if not ok)
                lines.append(
                    f"| {world} | {arm} | {g['D_split']:+.6f} | {g['wins_split']}/{n} | "
                    f"{g['D_pooled']:+.6f} | {g['interaction']:+.6f} | {g['crossed_split']:+.6f} "
                    f"| {_verdict(g['passed'])} | {failed or '—'} |"
                )
        lines.append("")
    return "\n".join(lines)


def markdown(summary):
    r = summary["rollouts"]
    lines = [
        "# DiscoverPhysics parameter-sharing screen", "",
        f"{summary['runs']:,} runs across {summary['seeds']} paired seeds. "
        f"Rollouts ranged from {r['min']:,} to {r['max']:,} per run, totaling {r['total']:,}. "
        "Every controller received the calibrated observation standard deviation. "
        "The external scorer used noiseless trajectories. Rollout totals include "
        "predictions on the panel and charge cached calculations at their standalone cost. "
        "Generating shared environment data is excluded.", "",
        "All integrations used Yoshida-4 with a step of 0.005 and softening of 0.05. "
        "The controllers refitted on the full observation history every four queries. "
        "The sensor standard deviation was 0.05 times the square root of the benchmark "
        "variance. Forecast scores used the linearized Laplace predictive covariance. "
        "The clutter arm mixed in 5% Gaussian contamination at ten times the sensor scale. "
        "Each free design decision and each panel mean used 64 joint model and parameter draws.", "",
        "Birth odds used retrospective Laplace evidence while preserving existing odds. "
        "The flat pool kept its eight highest-weight laws active and continued to score "
        "retired laws. Trees conditioned on the admitted root and descendants. Only an "
        "advantage above log(2) over two future queries admitted an edit. The event records "
        "give the checkpoint before those queries. Per-run wall times reflect cache reuse "
        "and concurrent execution.", "",
        gate_report(summary),
        "## Mean losses and paired contrasts", "",
        "Lower losses are better. L averages log(0.0001 + normalized squared error) "
        "across six cells and checkpoints 8, 12, 16 and 20. Crossed uses near high-q "
        "and far low-q. Terminal uses checkpoint 20. The raw file lists the individual "
        "errors in the checkpoint and cell order given in summary.json.", "",
    ]
    for mode, groups in summary["metrics"].items():
        lines += [
            f"### {mode.title()}", "",
            "| World | Start | Arm | L | Crossed | Terminal | D | Wins | Rollouts | Edits | Pools | Failed fits |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for world, starts in groups.items():
            for start, arms in starts.items():
                for arm, a in arms.items():
                    d = f"{a['D']:+.6f}" if arm != FULL else "—"
                    lines.append(
                        f"| {world} | {start} | {arm} | {a['L']:.6f} | {a['L_crossed']:.6f} "
                        f"| {a['L_t20']:.6f} | {d} | {a.get('wins', '—')} | {a['rollouts_used']:.1f} "
                        f"| {a['edits_accepted']:.2f} | {a['pool_events']:.2f} | {a['fit_failures']:.2f} |"
                    )
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args(argv)
    if args.seeds < 1 or (args.workers is not None and args.workers < 1):
        parser.error("Seed and worker counts must be positive")
    started = perf_counter()
    rows = run_sweep(args.seeds, args.workers, progress=True)
    summary = summarize(rows, args.seeds)
    summary["sweep_seconds"] = perf_counter() - started
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, data in (("raw_runs.json", rows), ("summary.json", summary)):
        (args.out / filename).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    (args.out / "summary.md").write_text(markdown(summary), encoding="utf-8")
    print(gate_report(summary))
    print(f"{len(rows):,} runs in {summary['sweep_seconds']:.2f} seconds")
    print("Rollout equivalents", json.dumps(summary["rollouts"]))


if __name__ == "__main__":
    main()
