"""Paired stakeout experiments and seed-level uncertainty estimates."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .baselines import AGENTS
from .env import SCENARIOS, GridSpec, PublicObservation, generate_episode


FULL = "RRHT_Full"
BOOTSTRAP_DRAWS = 10_000
PERFORMANCE = (
    "hit_overall", "hit_early_1_15", "hit_mid_16_30", "hit_late_31_60",
    "log_score_overall", "log_score_late",
)
NUMERIC = PERFORMANCE + ("refactors_accepted", "final_num_leaves", "wall_ms")
LABELS = ("Hit", "Hit 1–15", "Hit 16–30", "Hit 31–60", "Log", "Log 31–60",
          "Refactors", "Leaves", "ms")


def _check_step(grid, action, prediction):
    """Keep checks enabled even when running Python with optimization."""
    if (action.shape != (grid.budget,) or action.dtype.kind not in "iu"
            or action.min() < 0 or action.max() >= grid.size
            or grid.hard[action].any() or np.unique(action).size != grid.budget):
        raise AssertionError("Invalid stakeout action")
    if (prediction.shape != (grid.size,) or prediction.dtype.kind not in "fiu"
            or not np.isfinite(prediction).all() or prediction.min() < 0
            or prediction[grid.hard].any()
            or abs(prediction.sum() - 1.0) > 1e-6):
        raise AssertionError("Invalid predictive distribution")


def _mean(window):
    return float(window.mean()) if window.size else None


def episode_seeds(trial):
    """Derive independent, reproducible streams, shared across paired scenarios.

    Pass only generated integers to the two consumers. A child SeedSequence
    object would also disclose its parent's entropy and spawn key.
    """
    private, public = np.random.SeedSequence(trial).spawn(2)
    return (int.from_bytes(private.generate_state(4).tobytes(), "little"),
            int.from_bytes(public.generate_state(4).tobytes(), "little"))


def run_episode(agent, grid, episode, agent_seed):
    """Score the hidden target. Reveal only public reports and binary feedback."""
    if grid.hard[episode.targets].any() or grid.hard[episode.reports].any():
        raise AssertionError("Obstacle in private trajectory")
    hits = np.empty(len(episode.contexts), dtype=bool)
    scores = np.empty(len(hits))
    start = perf_counter_ns()
    agent.reset(grid, agent_seed)
    for t, z in enumerate(episode.contexts):
        action, prediction = agent.act(t, z)
        action, prediction = np.asarray(action), np.asarray(prediction)
        _check_step(grid, action, prediction)
        target = episode.targets[t]
        hits[t] = (action == target).any()
        scores[t] = math.log(max(prediction[target], 1e-12))
        agent.observe(PublicObservation(t, z, int(episode.reports[t]), bool(hits[t])))
    elapsed = perf_counter_ns() - start
    tree = getattr(agent, "tree", None)
    events = getattr(agent, "events", [])
    return {
        "hit_overall": _mean(hits),
        "hit_early_1_15": _mean(hits[:15]),
        "hit_mid_16_30": _mean(hits[15:30]),
        "hit_late_31_60": _mean(hits[30:60]),
        "log_score_overall": _mean(scores),
        "log_score_late": _mean(scores[30:60]),
        "refactors_accepted": len(events),
        "refactor_events": events,
        "final_root_feature": None if tree is None or tree.root is None else int(tree.root),
        "final_num_leaves": 1 if tree is None else int(tree.num_leaves),
        "wall_ms": elapsed / 1e6,
    }


def _sign_p(wins, losses):
    """Exact two-sided binomial sign test, conditioning on non-ties."""
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / (1 << n))


def _aggregate(samples, metrics, bootstrap):
    """Samples have axes (seed, agent, metric). Each draw resamples whole seeds."""
    n = len(samples)
    means = samples.mean(axis=0)
    se = samples.std(axis=0, ddof=1) / math.sqrt(n) if n > 1 else np.zeros_like(means)
    agents = {}
    for i, name in enumerate(AGENTS):
        stats = dict.fromkeys(NUMERIC)
        for j, metric in enumerate(metrics):
            stats[metric] = {"mean": float(means[i, j]), "se": float(se[i, j])}
        agents[name] = stats

    outcomes = [m for m in metrics if m in PERFORMANCE]
    values = samples[:, :, :len(outcomes)]
    ref = list(AGENTS).index(FULL)
    deltas = values[:, ref:ref + 1] - values
    draws = np.einsum("bs,sam->bam", bootstrap, deltas)
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    paired = {}
    for i, name in enumerate(AGENTS):
        if name == FULL:
            continue
        tests = dict.fromkeys(PERFORMANCE)
        for j, metric in enumerate(outcomes):
            d = deltas[:, i, j]
            # Equal macro hit rates can differ by a floating-point rounding error.
            wins, losses = int((d > 1e-12).sum()), int((d < -1e-12).sum())
            tests[metric] = {
                "mean_diff": float(d.mean()),
                "ci95": [float(lo[i, j]), float(hi[i, j])],
                "wins": wins, "losses": losses, "ties": n - wins - losses,
                "p": _sign_p(wins, losses),
            }
        paired[name] = tests
    return {"agents": agents, "paired": paired}


def summarize(rows, seeds, horizon):
    """Average scenarios within seed before computing macro SEs and paired tests."""
    index = {(r["scenario"], r["seed"], r["agent"]): r for r in rows}
    metrics = [m for m in NUMERIC if rows[0][m] is not None]
    results = np.array([
        [[[index[s, seed, name][m] for m in metrics] for name in AGENTS]
         for seed in range(seeds)]
        for s in SCENARIOS
    ])
    # Multinomial multiplicities encode sampling n seeds with replacement.
    rng = np.random.default_rng(0)
    bootstrap = rng.multinomial(seeds, np.full(seeds, 1 / seeds), BOOTSTRAP_DRAWS) / seeds
    return {
        "seeds": seeds, "horizon": horizon, "bootstrap_draws": BOOTSTRAP_DRAWS,
        "scenarios": {s: _aggregate(values, metrics, bootstrap)
                      for s, values in zip(SCENARIOS, results)},
        "macro": _aggregate(results.mean(axis=0), metrics, bootstrap),
    }


def markdown(summary):
    groups = {"Macro average": summary["macro"], **summary["scenarios"]}
    lines = [
        "# Paired stakeout results", "",
        f"Each scenario uses {summary['seeds']} paired seeds and {summary['horizon']} steps. "
        "Macro results average the scenarios within each seed.", "",
        "Cells show mean ± sample standard error across seeds (set to zero for one seed). "
        "Hits are fractions. Log scores use the natural log of the true cell's predicted "
        "probability with a floor of 1e-12. Higher values are better for both measures. "
        "A dash marks an empty window.", "",
        "All four factorial controls check closed splits after ten reports. FrozenTopo fixes "
        "that topology. ClosedLib excludes local KDEs. RRHT_Full permits both revisions "
        "and local KDEs. OrdinaryBayes_FullTree accumulates unit-weight log likelihood "
        "between the same structural migrations.", "",
        "Structure selection uses three folds of alternating two-report blocks, with "
        "leave-one-out for the initial closed check. Each fold fits its own KDE, mixture "
        "weights and adaptive prior. Events record cross-validated selection and a separate "
        "check of the deployed weights, densities and migration cost. Structural log losses "
        "are capped at 9 nats. Root codes 0 through 3 refer "
        "to day type, hour bin, spurious cue and zone signal, respectively.", "",
    ]
    for title, group in groups.items():
        lines.extend([f"## {title}", "", "| Agent | " + " | ".join(LABELS) + " |",
                      "|---|" + "---:|" * len(LABELS)])
        for name, stats in group["agents"].items():
            cells = []
            for metric in NUMERIC:
                stat = stats[metric]
                cells.append("—" if stat is None else f"{stat['mean']:.3f} ± {stat['se']:.3f}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend([
        "## Paired tests", "",
        f"Differences are {FULL} minus each comparator. Percentile intervals use "
        f"{summary['bootstrap_draws']:,} paired bootstrap draws. W / L / T counts "
        "wins, losses and ties by seed. The exact two-sided binomial sign test "
        "excludes ties (absolute difference ≤ 1e-12).", "",
    ])
    for title, group in groups.items():
        lines.extend([f"### {title}", "",
                      "| Comparator | Measure | Mean difference | 95% CI | W / L / T | p |",
                      "|---|---|---:|---:|---:|---:|"])
        for name, tests in group["paired"].items():
            for metric, label in zip(PERFORMANCE, LABELS):
                test = tests[metric]
                if test is None:
                    continue
                lo, hi = test["ci95"]
                lines.append(
                    f"| {name} | {label} | {test['mean_diff']:+.4f} | [{lo:+.4f}, {hi:+.4f}] "
                    f"| {test['wins']} / {test['losses']} / {test['ties']} | {test['p']:.4g} |"
                )
        lines.append("")
    return "\n".join(lines)


def run_sweep(seeds=60, horizon=60):
    """Use one immutable trajectory for all policies within each paired trial."""
    grid = GridSpec()
    rows = []
    for scenario in SCENARIOS:
        for seed in range(seeds):
            env_seed, agent_seed = episode_seeds(seed)
            episode = generate_episode(grid, scenario, env_seed, horizon)
            for name, factory in AGENTS.items():
                rows.append({"scenario": scenario, "agent": name, "seed": seed,
                             **run_episode(factory(), grid, episode, agent_seed)})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=60)
    parser.add_argument("--out", type=Path, default=Path("workflow/01_trackA_proto/results_60seeds_v2"))
    args = parser.parse_args(argv)
    if args.seeds < 1 or args.horizon < 1:
        parser.error("--seeds and --horizon must both be positive")
    rows = run_sweep(args.seeds, args.horizon)
    summary = summarize(rows, args.seeds, args.horizon)
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, data in (("raw_episodes.json", rows), ("summary.json", summary)):
        (args.out / filename).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    (args.out / "summary.md").write_text(markdown(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
