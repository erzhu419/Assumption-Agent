"""Reproduce the paired CPU sweeps and write machine-readable and Markdown reports."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from . import domain_a_interdiction as roads
from . import domain_b_discovery as physics

DEFAULT_OUT = Path("workflow/01_dual_domain_proto/results_v3")
DRAWS = 10_000
A_METRICS = ("overall_hit", "cold_start_hit", "late_hit", "post_shift_hit",
             "cvar10_seed_hit", "worst_window_hit", "worst_regime_coverage",
             "cuts", "runtime_s", "expansions", "alpha")
B_METRICS = ("L", "total", "fit_rollouts", "score_rollouts", "cut_cost",
             "eval_rollouts", "cuts", "alpha")


def _bootstrap(values, draws, tail=False):
    """Summarize [arm, seed], resampling whole seed columns jointly."""
    def statistic(v):
        if tail:
            k = (v.shape[-1] + 9) // 10
            v = np.partition(v, k-1, axis=-1)[..., :k]
        return v.mean(axis=-1)

    point = statistic(values)
    samples = statistic(values[:, draws])
    ci = np.quantile(samples[0] - samples, [0.025, 0.975], axis=1)
    return [dict(mean=float(value), full_minus_arm=float(point[0]-value),
                 ci95=ci[:, i].tolist()) for i, value in enumerate(point)]


def _road_groups(rows, seeds, draws):
    indexed = {(r["scenario"], r["arm"], r["seed"]): r for r in rows}
    if len(indexed) != len(rows) or len(rows) != len(roads.SCENARIOS)*len(roads.ARMS)*seeds:
        raise ValueError("Expected one row for every scenario, arm and seed")
    results = {}
    for group in ("Pooled", *roads.SCENARIOS):
        selected = roads.SCENARIOS if group == "Pooled" else [group]
        table = {arm: {} for arm in roads.ARMS}
        for metric in A_METRICS:
            tail = metric == "cvar10_seed_hit"
            key = "overall_hit" if tail else metric
            valid = [g for g in selected if indexed[g, roads.ARMS[0], 0][key] is not None]
            if not valid:
                continue
            values = np.array([[[indexed[g, arm, seed][key] for g in valid]
                                for seed in range(seeds)] for arm in roads.ARMS]).mean(axis=2)
            for arm, item in zip(roads.ARMS, _bootstrap(values, draws, tail)):
                table[arm][metric] = item
        results[group] = table
    return results


def _outcomes(full, comparator):
    """Count exact paired L comparisons from Full's perspective."""
    return dict(wins=int(np.count_nonzero(full < comparator)),
                ties=int(np.count_nonzero(full == comparator)),
                losses=int(np.count_nonzero(full > comparator)))


def _screening_counts(runs):
    hard = Counter(reason for r in runs for reason in r["cut_reasons"].values())
    steps = [step for r in runs for step in r["checkpoints"]]
    retired = sum(len(r["retired_grids"]) for r in runs)
    return dict(
        records=len(runs), hard_cuts=dict(hard), retired_grids=retired,
        repeat_retirements=retired-sum(len(set(r["retired_grids"])) for r in runs),
        deferred_events=sum(len(step["deferred"]) for step in steps),
        fitted_while_deferred=sum(len(set(step["deferred"]).intersection(step["new_fits"]))
                                  for step in steps))


def _physics_summary(rows, seeds, draws, perms_b):
    """Use seed as the sampling unit even when each seed has many shuffles."""
    arms, worlds = physics.ARMS, physics.WORLDS
    indexed = {(r["world"], r["arm"], r["seed"], r["permutation"]): r for r in rows}
    expected = len(worlds)*seeds*((len(arms)-1)*perms_b + 1)
    if len(indexed) != expected or len(rows) != expected:
        raise ValueError("Expected each capped search once and one Oracle per world and seed")
    times = [str(t) for t in physics.CHECKPOINTS]
    groups = {}
    for group in ("Pooled", *worlds):
        selected = worlds if group == "Pooled" else [group]
        # The common Oracle is repeated only for pairing in this view.
        pairs = [[[indexed[g, arm, s, None if arm == arms[-1] else p] for p in range(perms_b)]
                  for s in range(seeds) for g in selected] for arm in arms]
        table = {arm: {} for arm in arms}
        for metric in B_METRICS:
            values = np.array([[[r[metric] for r in shuffles] for shuffles in runs]
                               for runs in pairs]).reshape(len(arms), seeds, len(selected), perms_b)
            by_permutation = values.mean(axis=2)
            by_seed = by_permutation.mean(axis=2)
            by_world = values.mean(axis=(1, 3))
            stats = [_bootstrap(by_permutation[:, :, p], draws) for p in range(perms_b)]
            for i, item in enumerate(_bootstrap(by_seed, draws)):
                arm = arms[i]
                table[arm][metric] = item
                each = item["by_permutation"] = [items[i] for items in stats]
                if metric == "L":
                    item["win_tie_loss"] = _outcomes(values[0], values[i])
                    item["seed_win_tie_loss"] = _outcomes(by_seed[0], by_seed[i])
                    if group == "Pooled":
                        item["world_win_tie_loss"] = _outcomes(by_world[0], by_world[i])
                    for p, estimate in enumerate(each):
                        estimate["win_tie_loss"] = _outcomes(values[0, ..., p], values[i, ..., p])
                    for key in ("mean", "full_minus_arm"):
                        means = [estimate[key] for estimate in each]
                        item[key + "_range"] = [min(means), max(means)]

        for arm, runs in zip(arms, pairs):
            result = table[arm]
            alpha = np.array([[[step["alpha"] for step in r["checkpoints"]]
                               for r in shuffles] for shuffles in runs])
            result["alpha_trajectory"] = dict(zip(times, alpha.mean(axis=(0, 1)).tolist()))
            result["alpha_by_permutation"] = [dict(zip(times, trajectory))
                                              for trajectory in alpha.mean(axis=0).tolist()]
            result["oracle_compute_ratio"] = table[arms[-1]]["total"]["mean"]/result["total"]["mean"]
            aligned = [(a, o) for run, oracle in zip(runs, pairs[-1]) for a, o in zip(run, oracle)]
            matched = [(a, o) for a, o in aligned if a["L"] <= o["L"]]
            result["matched_pairs"] = len(matched)
            result["n_pairs"] = len(aligned)
            result["matched_compute_ratio"] = (
                sum(o["total"] for _, o in matched)/sum(a["total"] for a, _ in matched)
                if matched else None)
        groups[group] = table

    diagnostics = {}
    for arm in arms:
        runs = [r for r in rows if r["arm"] == arm]
        diagnostics[arm] = _screening_counts(runs)
        if arm != arms[-1]:
            diagnostics[arm]["by_permutation"] = [
                _screening_counts([r for r in runs if r["permutation"] == p])
                for p in range(perms_b)]
    return dict(groups=groups, diagnostics=diagnostics)


def summarize(rows, domain, seeds, *, subsets=physics.SUBSETS, perms_b=5):
    draws = np.random.default_rng(1729).integers(seeds, size=(DRAWS, seeds))
    summary = dict(domain=domain, seeds=seeds, runs=len(rows), bootstrap_draws=DRAWS,
                   contrast="DualPrior-Full minus arm")
    if domain == "a":
        summary["groups"] = _road_groups(rows, seeds, draws)
    else:
        if set(r["subset"] for r in rows) != set(subsets):
            raise ValueError("Mismatch between requested and measured library subsets")
        summary.update(permutations=list(range(perms_b)), checkpoints=list(physics.CHECKPOINTS),
                       win_tie_loss_unit="Full lower, equal or higher L by world, seed and permutation",
                       oracle_searches=len(physics.WORLDS)*seeds,
                       capped_searches=sum(r["arm"] != physics.ARMS[-1] for r in rows),
                       subsets={name: _physics_summary([r for r in rows if r["subset"] == name],
                                                       seeds, draws, perms_b) for name in subsets})
    return summary


def _table(headers, rows):
    return ["| " + " | ".join(line) + " |" for line in
            [headers, ["---"]*len(headers), *rows]]


def _number(value):
    return "—" if value is None else f"{value:.5f}"


def _delta(item):
    if item is None:
        return "—"
    low, high = item["ci95"]
    return f"{item['full_minus_arm']:+.5f} [{low:+.5f}, {high:+.5f}]"


def _road_report(summary):
    lines = ["Higher hit rates are better. The cold period covers rounds 1–10. "
             "Post-shift covers rounds 16–40 in S3 and 18–40 in S5. CVaR averages "
             "the lowest 10% of seed scores, rounded up, within each bootstrap draw. "
             "Worst windows slide one round at a time. Worst regime coverage uses the "
             "lowest mean conditional hit probability across latent regimes, scored "
             "after patrol selection. Runtime excludes shared map and library setup. "
             "Cuts count unreachable regime and report pairs per episode.", "",
             "Full and Flat-UniformBayes+Expansion share a four-report surprise alarm "
             "and a two-center highway proposal. Flat-UniformBayes and "
             "DualPrior-Full-NoExpansion disable those proposals.", "",
             "Adaptive patrols use a **support-restricted epsilon-contamination set**. "
             "Each regime permits (1 − ε)P + εR for arbitrary R on its support. "
             "Since the support contains more than eight nodes, R can avoid the patrol. "
             "The minimum capture probability is (1 − ε)P(A) before policy smoothing. "
             "This guarantee covers only that subset of the TV ball. Static-DRO-Global "
             "uses a separate fixed TV radius of 0.05.", ""]
    for group, table in summary["groups"].items():
        headers = ["Arm", *A_METRICS, "Δ overall_hit [95% CI]"]
        rows = [[arm, *[_number(stats.get(key, {}).get("mean")) for key in A_METRICS],
                 _delta(stats["overall_hit"])] for arm, stats in table.items()]
        lines += [f"## {group}", "", *_table(headers, rows), ""]
        keys = [k for k in A_METRICS[1:7] if k in next(iter(table.values()))]
        comparisons = [[arm, *[_delta(stats[k]) for k in keys]]
                       for arm, stats in list(table.items())[1:]]
        lines += _table(["Full minus arm", *keys], comparisons) + [""]
    return lines


def _interval(bounds):
    return "[" + ", ".join(_number(v) for v in bounds) + "]"


def _wtl(counts):
    return "/".join(str(counts[key]) for key in ("wins", "ties", "losses"))


def _screening_table(diagnostics):
    headers = ["Arm", "ID", "Records", "Nonfinite", "Finite over limit", "Domain invalid",
               "Deferral events", "Fitted from queue", "Grids retired", "Repeats"]
    rows = []
    for arm, totals in diagnostics.items():
        for label, counts in [("All", totals), *enumerate(totals.get("by_permutation", []))]:
            reasons = counts["hard_cuts"]
            rows.append([arm, str(label), str(counts["records"]),
                         *[str(reasons.get(k, 0)) for k in
                           ("nonfinite", "force_limit_exceeded", "domain_invalid")],
                         *[str(counts[key]) for key in ("deferred_events", "fitted_while_deferred",
                                                        "retired_grids", "repeat_retirements")]])
    return _table(headers, rows)


def _physics_tables(group, table, permutations):
    checkpoints = [f"α at {t}" for t in physics.CHECKPOINTS]

    def trajectory(values):
        return [f"{values[str(t)]:.7g}" for t in physics.CHECKPOINTS]

    headers = ["Arm", "L", "Δ L [95% CI]", "W/T/L", "Seed W/T/L"]
    if group == "Pooled":
        headers.append("World W/T/L")
    rows = []
    for arm, stats in table.items():
        loss = stats["L"]
        row = [arm, _number(loss["mean"]), _delta(loss), _wtl(loss["win_tie_loss"]),
               _wtl(loss["seed_win_tie_loss"])]
        if group == "Pooled":
            row.append(_wtl(loss["world_win_tie_loss"]))
        rows.append([*row, _interval(loss["mean_range"]), _interval(loss["full_minus_arm_range"]),
                     *trajectory(stats["alpha_trajectory"])])
    lines = [f"### {group}", "", "#### Loss and mean alpha", "",
             *_table([*headers, "L range", "Δ L range", *checkpoints], rows), ""]

    costs = ("total", "fit_rollouts", "score_rollouts", "cut_cost", "eval_rollouts", "cuts")
    headers = ["Arm", *costs, "Oracle/arm", "Matched pairs", "Matched ratio"]
    rows = [[arm, *[_number(stats[key]["mean"]) for key in costs],
             _number(stats["oracle_compute_ratio"]), f"{stats['matched_pairs']}/{stats['n_pairs']}",
             _number(stats["matched_compute_ratio"])] for arm, stats in table.items()]
    lines += ["#### Mean costs and Oracle comparison", "", *_table(headers, rows), ""]

    headers = ["ID", "Arm", "L", "Δ L [95% CI]", "W/T/L", "Total", *checkpoints]
    rows = []
    for p in permutations:
        for arm, stats in table.items():
            loss = stats["L"]["by_permutation"][p]
            total = stats["total"]["by_permutation"][p]["mean"]
            rows.append([str(p), arm, _number(loss["mean"]), _delta(loss),
                         _wtl(loss["win_tie_loss"]), _number(total),
                         *trajectory(stats["alpha_by_permutation"][p])])
    return lines + ["#### By permutation", "", *_table(headers, rows), ""]


def _physics_report(summary):
    lines = [
        f"{summary['capped_searches']} capped searches and {summary['oracle_searches']} "
        "exhaustive searches. Each exhaustive search fits the union once. Its records "
        "use each library's own fit costs and posterior, shared across permutations.", "",
        "Lower L is better. Each cell averages squared 2D distance across 8 trajectories "
        "and 10 observations. L averages log(0.0001 + error) over 6 cells and 4 checkpoints. "
        "Total counts fitting, query scoring and 0.001 per analytic point. External "
        "predictions are metered separately. Shared simulator generation is excluded.", "",
        "Shuffle seeds are 4831 plus the permutation ID. The plausible78 library retains "
        "the same relative order after removing six variants each of outward_exp, pole, "
        "log_pole, inner_log, outer_root, time_exp and time_exp2. The dogma_stress160 "
        "library adds 28 classical anchors and 54 non-textbook compositions to plausible78, "
        "bringing the anchor count from 8 to 36.", "",
        "Permutations are averaged within seed before resampling. Ranges span permutation "
        "means. W/T/L counts lower, exactly equal and higher unrounded L for Full against "
        "each arm across paired world, seed and permutation combinations. Seed and world "
        "counts compare means within each seed and each world respectively. Matched pairs count "
        "world, seed and permutation combinations where the arm reaches or beats Oracle L. "
        "Oracle/arm divides aggregate search costs. The matched ratio conditions on those "
        "successful pairs only.", "",
        "Full, NoReverseCut, MDLOnly and FixedPrior retain a simplicity weight of "
        "exp(−0.12 × complexity). The textbook weight is 5 for classical anchors and 1 "
        "otherwise. MDLOnly sets alpha to zero and FixedPrior keeps it at one. NoPrior "
        "and both flat arms omit both weights. Only active fits with textbook weight "
        "above 1 enter the anchor group. The contradiction test uses squared error per "
        "coordinate divided by observation variance on successive batches of "
        "8, 4, 4 and 4 trajectories. New fits use their prefix fit residuals. Retained fits "
        "predict the new batch. Full and NoReverseCut multiply alpha by exp(−1.5 c) where "
        "c is the positive part of best anchor loss minus best active loss minus 0.5. "
        "With no active anchor, alpha stays unchanged.", "",
        "Weak residuals move candidates to the back of the fitting queue for one checkpoint. "
        "The quadrature and nonlinear noise margins are empirical. Deferral events count "
        "all flagged checks, including retained fits. Hard cuts require invalid force "
        "evaluations at every shape probe. The finite limit applies at minimum amplitude. "
        "A failed fixed grid is retired separately because every later prefix includes "
        "the same failed trajectories.", "",
        "The C++17 Yoshida kernel is checked against a NumPy reference on the five true "
        "laws and the added stress library forms. Pole and time-exponential proposals "
        "can amplify roundoff substantially even on finite paths. Nonfinite integrations "
        "fail the corresponding parameter point. Finite sensitivity can still affect model fits.", ""]
    for subset, results in summary["subsets"].items():
        lines += [f"## {subset}", "", "### Screening and grid failures", "",
                  *_screening_table(results["diagnostics"]), ""]
        for group, table in results["groups"].items():
            lines += _physics_tables(group, table, summary["permutations"])
    return lines


def report(summary):
    is_a = summary["domain"] == "a"
    title = "A — Road-network interdiction" if is_a else "B — Mechanistic discovery"
    lines = [f"# Domain {title}", "",
             f"{summary['runs']} result records, {summary['seeds']} paired seeds, "
             f"{summary['elapsed_s']:.2f} seconds elapsed.", "",
             "Differences are Full minus the indicated arm with paired percentile 95% "
             "intervals from 10,000 seed resamples. Pooled estimates average groups within "
             "each seed before resampling. All differences and intervals are in the JSON report.", ""]
    lines += _road_report(summary) if is_a else _physics_report(summary)
    return "\n".join(lines)


def _run(domain, seeds, out, subsets, perms_b):
    start = perf_counter()
    if domain == "a":
        worker, tasks = roads.run_seed, list(range(seeds))
    else:
        physics._kernel()  # Compile once before creating the CPU worker pool.
        worker = physics.run_world
        tasks = [(world, seed, subsets, perms_b)
                 for seed in range(seeds) for world in physics.WORLDS]
    workers = min(len(tasks), len(os.sched_getaffinity(0)), 16 if domain == "a" else 20)
    print(f"Running domain {domain.upper()} on {workers} workers", flush=True)
    with threadpool_limits(limits=1), ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(worker, tasks) for row in batch]
    summary = summarize(rows, domain, seeds, subsets=subsets, perms_b=perms_b)
    summary["elapsed_s"] = perf_counter()-start
    markdown = report(summary)
    for suffix, data in (("raw", rows), ("summary", summary)):
        (out / f"domain_{domain}_{suffix}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / f"domain_{domain}_summary.md").write_text(markdown, encoding="utf-8")
    print(f"Domain {domain.upper()} pooled across {len(rows)} runs in "
          f"{summary['elapsed_s']:.2f} s", flush=True)
    keys = (["overall_hit", "cold_start_hit", "late_hit", "post_shift_hit", "cvar10_seed_hit"]
            if domain == "a" else ["L", "total", "cut_cost", "eval_rollouts"])
    tables = {"All scenarios": summary} if domain == "a" else summary["subsets"]
    for label, item in tables.items():
        table = item["groups"]["Pooled"]
        print(label, flush=True)
        print("\n".join(_table(["Arm", *keys, "Full minus arm [95% CI]"],
                              [[arm, *[_number(row[k]["mean"]) for k in keys], _delta(row[keys[0]])]
                               for arm, row in table.items()])), flush=True)
    print(f"Per-group tables and raw data written under {out}\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("a", "b", "both"), default="both")
    parser.add_argument("--seeds-a", type=int, default=30)
    parser.add_argument("--seeds-b", type=int, default=8)
    parser.add_argument("--perms-b", type=int, default=5)
    parser.add_argument("--library-subset", choices=(*physics.SUBSETS, "all"), default="all")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if min(args.seeds_a, args.seeds_b, args.perms_b) < 1:
        parser.error("Seed and permutation counts must be positive")
    subsets = physics.SUBSETS if args.library_subset == "all" else (args.library_subset,)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for domain, seeds in (("a", args.seeds_a), ("b", args.seeds_b)):
        if args.domain in ("both", domain):
            _run(domain, seeds, args.out_dir, subsets, args.perms_b)


if __name__ == "__main__":
    main()
