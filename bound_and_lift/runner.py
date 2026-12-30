"""Phase-0 CPU sweeps. Run with python3 -m bound_and_lift.runner --help.

Keep module imports stdlib-only. Spawn re-imports this module before running
the worker initializer, and importing even core.types would initialize NumPy.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import sys
import time
import traceback
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import fmean, pstdev
from tempfile import NamedTemporaryFile
from typing import Any


DEADLINES = {"1a": 180, "1b": 600, "2": 180, "3": 2400}
INSTANCE_SEED = 0  # Search seeds vary independently of the physical draw.


def _single_thread() -> None:
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"


@lru_cache(maxsize=1)
def _init_highs() -> None:
    """Grid bounds use HiGHS, which has its own process-wide thread pool."""
    from scipy.optimize import OptimizeWarning, linprog

    # SciPy passes solver-specific options through to HiGHS with a warning.
    # Initialize its pool before the first budgeted grid LP in this process.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Unrecognized options detected: .*threads.*",
                                OptimizeWarning)
        result = linprog([1.0], bounds=[(0, 1)], method="highs", options={"threads": 1})
    if not result.success:
        raise RuntimeError(f"Cannot initialize single-threaded HiGHS: {result.message}")


def _opamp_instances(split: str, n: int, seed: int):
    import numpy as np
    from .arenas.arena2_opamp import generate_instance

    # The op-amp exposes only a single-draw API. Use the wing/grid split convention.
    rng = np.random.default_rng([seed, *split.encode()])
    return [generate_instance(rng) for _ in range(n)]


def _adapter(arena: str):
    if arena == "1a":
        from .arenas.arena1a_rijke import RijkeArena, generate_instances
        return RijkeArena, generate_instances
    if arena == "1b":
        from .arenas.arena1b_wing import WingArena, generate_instances
        return WingArena, generate_instances
    if arena == "2":
        from .arenas.arena2_opamp import Arena2Adapter
        return Arena2Adapter, _opamp_instances
    if arena == "3":
        from .arenas.arena3_grid import GridArena, generate_instances
        _init_highs()
        return GridArena, generate_instances
    raise ValueError(f"Unknown arena {arena!r}")


def _options(args) -> dict:
    if args.arena == "1b":
        return {"continuous_union": args.continuous_union}
    if args.arena == "3":
        return {"backend": "native", "stock_controls_fixed": args.stock_controls_fixed,
                "zero_existing_charge": args.zero_existing_charge}
    return {}


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique sibling names also allow independent shards to publish progress.
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                             prefix=f".{path.name}.", suffix=".tmp", delete=False)
    try:
        with tmp:
            tmp.write(content)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _write_json(path: Path, data: dict) -> None:
    _atomic_write(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def _read_json(path: Path) -> dict:
    def reject(token):
        raise ValueError(f"Invalid JSON number {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _durations(samples: list[float]) -> dict:
    import numpy as np

    p50, p95 = np.percentile(samples, [50, 95])
    return {"mean_sec": fmean(samples), "p50_sec": float(p50), "p95_sec": float(p95),
            "max_sec": max(samples)}


def _timing(args) -> int:
    import numpy as np
    from .core import CertStatus, run_arm

    constructor, generate = _adapter(args.arena)
    instance, = generate("dev", 1, args.seed)
    instance_id = getattr(instance, "instance_id", f"opamp-dev-{args.seed}-0")
    options = _options(args)
    start = time.process_time()
    arena = constructor(instance, **options)
    boxes = list(arena.get_boxes())
    init_sec = time.process_time() - start
    rng = np.random.default_rng(args.seed)
    plain, proofs = [], []
    failures = unknowns = witnesses = verified_rows = 0
    prove = getattr(arena, "prove_resource_rows", None)
    for i in range(args.n_evals):
        if i % len(boxes) == 0:
            rng.shuffle(boxes)
        box = boxes[i % len(boxes)]
        lifts = [s for s in box.supports if s]
        support = () if i % 2 == 0 else lifts[rng.integers(len(lifts))]
        candidate = arena.sample_candidate(box, support, rng)
        if candidate is None:
            raise ValueError(f"Exhausted support {support} in {box.box_id}")

        start = time.process_time()
        arena.evaluate(candidate, extract_cert=False)
        plain.append(time.process_time() - start)

        start = time.process_time()
        ev = arena.evaluate(candidate, extract_cert=True)
        cert = ev.violation_cert
        rows = list(cert.resource_rows) if cert else []
        if not ev.g_ok and cert is not None and prove is not None:
            rows.extend(prove(candidate, cert))
        proofs.append(time.process_time() - start)

        # Count each physical observation once, with the engine's status rules.
        if ev.status == CertStatus.UNKNOWN:
            unknowns += 1
        elif not ev.feasible:
            failures += 1
        elif ev.status == CertStatus.VERIFIED:
            witnesses += 1
        verified_rows += sum(row.status == CertStatus.VERIFIED for row in rows)

    deadline = DEADLINES[args.arena]
    probe_sec = min(5.0, deadline / 30)
    rival = run_arm(arena, "D_domain_rival", instance_id=instance_id, seed=args.seed,
                    cpu_deadline_sec=probe_sec)
    _write_json(args.out, {
        "arena": args.arena, "model_version": arena.model_version, "units": arena.units,
        "instance_id": instance_id, "seed": args.seed, "options": options,
        "n_evals": args.n_evals, "init_sec": init_sec, "eval_no_proof": _durations(plain),
        "eval_with_proof": _durations(proofs), "n_failures": failures,
        "n_unknowns": unknowns, "n_verified_witnesses": witnesses,
        "n_verified_rows": verified_rows, "cpu_deadline_sec": deadline,
        "projected_evals_at_deadline": int(deadline / fmean(proofs)),
        "domain_rival_probe": {"deadline": probe_sec, "feasible": rival.feasible,
                               "n_evals": rival.ledger.n_evals,
                               "returned_value": rival.returned_value},
    })
    return 0


@dataclass(frozen=True)
class _Task:
    arena: str
    split: str
    instance: Any
    instance_id: str
    instance_index: int
    seed: int
    arm: str
    deadline: float
    options: dict
    design: dict
    path: Path


def _tasks(args):
    _, generate = _adapter(args.arena)
    instances = generate(args.split, args.n_instances, INSTANCE_SEED)
    options = _options(args)
    design = {"n_instances": args.n_instances, "seeds": args.seeds, "arms": args.arms}
    combinations = product(enumerate(instances), args.seeds, args.arms)
    for index, ((i, instance), seed, arm) in enumerate(combinations):
        if index % args.num_shards != args.shard_index:
            continue
        key = getattr(instance, "instance_id", f"opamp-{args.split}-{INSTANCE_SEED}-{i}")
        path = args.out_dir / "runs" / f"{key}__s{seed}__{arm}.json"
        yield _Task(args.arena, args.split, instance, key, i, seed, arm,
                    args.cpu_deadline, options, design, path)


def _same_deadline(a: float, b: float) -> bool:
    return math.isclose(a, b, abs_tol=1e-9, rel_tol=0)


def _resumable(task: _Task) -> bool:
    try:
        data = _read_json(task.path)
        return (data["arm"] == task.arm and data["seed"] == task.seed
                and data["instance_id"] == task.instance_id
                and _same_deadline(data["ledger"]["cpu_deadline_sec"], task.deadline))
    except (FileNotFoundError, IsADirectoryError, ValueError, KeyError, TypeError):
        return False


def _cut_record(cut) -> dict:
    data = asdict(cut)
    # Preserve certified emptiness and the no-incumbent sentinel in strict JSON.
    for key in ("upper_bound", "incumbent_value"):
        if data[key] == -math.inf:
            data[key] = "-Infinity"
    return data


def _run_one(task: _Task) -> None:
    from .core import run_arm, verify_cuts_against_oracle

    constructor, _ = _adapter(task.arena)
    arena = constructor(task.instance, **task.options)
    result = run_arm(arena, task.arm, instance_id=task.instance_id, seed=task.seed,
                     cpu_deadline_sec=task.deadline)
    # No metadata collection, oracle calls or disk I/O inside the arm budget.
    boxes = arena.get_boxes()
    upper = max((b.initial_upper_bound for b in boxes if math.isfinite(b.initial_upper_bound)),
                default=None)
    audit = None
    oracle = getattr(arena, "oracle_best_for_box", None)
    if oracle is not None:
        needed = {cut.box_id for cut in result.cuts if not cut.shadow_only}
        values = {b.box_id: oracle(b) for b in boxes if b.box_id in needed}
        audit = verify_cuts_against_oracle(result, values)
    _write_json(task.path, {
        "arena": task.arena, "model_version": arena.model_version, "units": arena.units,
        "split": task.split, "instance_id": task.instance_id, "instance_index": task.instance_index,
        "seed": task.seed, "arm": task.arm, "options": task.options, "design": task.design,
        "initial_upper_bound": upper, "no_solution_floor": arena.no_solution_floor,
        "returned_value": result.returned_value, "best_verified_value": result.best_verified_value,
        "best_verified_witness_id": result.best_verified_witness_id,
        "best_numerical_value": result.best_numerical_value, "feasible": result.feasible,
        "first_feasible_cpu_sec": result.first_feasible_cpu_sec,
        "ledger": {**asdict(result.ledger), "total_cpu_sec": result.ledger.total_cpu_sec},
        "pruned_box_ids": result.pruned_box_ids,
        "counterfactual_pruned_box_ids": result.counterfactual_pruned_box_ids,
        "cuts": [_cut_record(c) for c in result.cuts],
        "resource_rows": [asdict(row) for row in result.resource_rows], "oracle_audit": audit,
    })


def _progress(done: int, total: int) -> None:
    message = json.dumps({"current": done, "total": total, "unit": "run"})
    if path := os.environ.get("SCHEDULEURM_PROGRESS_FILE"):
        _atomic_write(Path(path), message + "\n")
    print("SCHEDULEURM_PROGRESS", message, flush=True)


def _run(args) -> int:
    (args.out_dir / "runs").mkdir(parents=True, exist_ok=True)
    tasks = list(_tasks(args))
    pending = [task for task in tasks if not (args.resume and _resumable(task))]
    total = len(tasks)
    done = total - len(pending)
    failed = 0
    if done or not pending:
        _progress(done, total)
    if not pending:
        return 0

    def complete(task: _Task, exc: BaseException | None = None) -> None:
        nonlocal done, failed
        if exc is not None:
            failed += 1
            error = {"arena": task.arena, "instance_id": task.instance_id, "seed": task.seed,
                     "arm": task.arm, "error": repr(exc),
                     "traceback": "".join(traceback.format_exception(exc))}
            with (args.out_dir / "errors.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(error) + "\n")
            print(f"{task.path.name} failed: {exc}", file=sys.stderr, flush=True)
        done += 1
        _progress(done, total)

    if args.workers == 1:
        for task in pending:
            try:
                _run_one(task)
            except Exception as exc:
                complete(task, exc)
            else:
                complete(task)
    else:
        with ProcessPoolExecutor(max_workers=args.workers,
                                 mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_single_thread) as pool:
            futures = {}
            for task in pending:
                try:
                    futures[pool.submit(_run_one, task)] = task
                except Exception as exc:  # The pool may have broken during submission.
                    complete(task, exc)
            for future in as_completed(futures):
                complete(futures[future], future.exception())
    return int(failed > 0)


_CPU_FIELDS = ("relaxation_sec", "eval_base_sec", "eval_lift_sec", "cert_sec",
               "proof_sec", "opt_overhead_sec", "total_cpu_sec", "overrun_cpu_sec")
_COUNTS = {
    "mean_cuts": "n_cuts",
    "mean_cuts_before_first_feas": "n_cuts_before_first_feasible",
    "mean_shadow_cuts": "n_shadow_cuts",
    "mean_res_rows": "n_resource_rows",
    "mean_failures": "n_failures",
    "mean_unknowns": "n_unknowns",
}


def _read_runs(directory: Path, arena: str):
    """Group by physical instance and arm, retaining the seed for pairing."""
    from .core import ARM_NAMES

    groups = defaultdict(dict)
    ids, seeds, arms = {}, set(), set()
    expected_n = 0
    metadata = None
    feasible, bounds = [], []
    for path in sorted((directory / "runs").glob("*.json")):
        try:
            row = _read_json(path)
            key, i, arm, seed = (row[k] for k in ("instance_id", "instance_index", "arm", "seed"))
            if row["arena"] != arena or arm not in ARM_NAMES:
                raise ValueError("unexpected arena or arm")
            settings = {k: row[k] for k in ("arena", "model_version", "units", "split", "options")}
            run_deadline = row["ledger"]["cpu_deadline_sec"]
            if metadata is None:
                metadata = settings
                deadline = run_deadline
            if metadata != settings or not _same_deadline(deadline, run_deadline):
                raise ValueError("mixed models, splits, options, units or deadlines")
            if ids.setdefault(i, key) != key or seed in groups[key, arm]:
                raise ValueError("conflicting instance index or duplicate instance/arm/seed")
            # Include the planned axes so even a completely absent arm is visible.
            design = row.get("design", {})
            expected_n = max(expected_n, design.get("n_instances", 0), i + 1)
            arms.update(design.get("arms", []))
            seeds.update(design.get("seeds", []))
            arms.add(arm)
            seeds.add(seed)
            if row["feasible"]:
                feasible.append(row["returned_value"])
            bound = row.get("initial_upper_bound")
            if bound is not None and math.isfinite(bound):
                bounds.append(bound)
            # The cut evidence can be much larger than the scalar metrics.
            groups[key, arm][seed] = {k: row[k] for k in (
                "returned_value", "feasible", "best_verified_value", "first_feasible_cpu_sec",
                "ledger", "oracle_audit",
            )}
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid run {path}: {exc}") from exc

    if metadata is None:
        raise ValueError(f"No run JSON files in {directory / 'runs'}")
    if len(set(ids.values())) != len(ids):
        raise ValueError("An instance ID occurs at more than one index")
    missing = [
        {"instance_index": i, "instance_id": ids.get(i), "seed": seed, "arm": arm}
        for i, seed, arm in product(range(expected_n), sorted(seeds), sorted(arms))
        if seed not in groups.get((ids.get(i), arm), {})
    ]
    metadata["cpu_deadline_sec"] = deadline
    metadata["matrix"] = {
        "complete": not missing, "missing": missing, "n_instances": expected_n,
        "seeds": sorted(seeds), "arms": sorted(arms),
        "n_expected": expected_n * len(arms) * len(seeds),
        "n_runs": sum(map(len, groups.values())),
    }
    metadata["normalization"] = {
        "floor": min(feasible, default=None), "ceiling": max(bounds or feasible, default=None),
        "infeasible": -1.0,
    }
    return metadata, groups


def _arm_summary(instances: list[dict], normalization: dict) -> dict:
    """Take means twice so an instance with extra seeds has no extra weight."""
    floor, ceiling = normalization["floor"], normalization["ceiling"]

    def utility(run):
        if not run["feasible"]:
            return normalization["infeasible"]
        if ceiling == floor:
            return 1.0
        return max(0.0, min(1.0, (run["returned_value"] - floor) / (ceiling - floor)))

    def instance_means(metric):
        for runs in instances:
            values = [v for r in runs.values() if (v := metric(r)) is not None]
            if values:
                yield fmean(values)

    def mean(metric):
        values = list(instance_means(metric))
        return fmean(values) if values else None

    returned = list(instance_means(lambda r: r["returned_value"]))
    metrics = {
        "n_instances": len(instances), "n_runs": sum(map(len, instances)),
        "mean_returned": fmean(returned), "std_returned": pstdev(returned),
        "mean_norm_u": mean(utility), "feas_rate": mean(lambda r: r["feasible"]),
        "verified_rate": mean(lambda r: r["best_verified_value"] is not None),
        "mean_first_feas_cpu": mean(lambda r: r["first_feasible_cpu_sec"]),
        "false_cut_flags": sum(r["ledger"]["n_false_cut_flags"]
                               for runs in instances for r in runs.values()),
        "n_oracle_audits": sum(r["oracle_audit"] is not None
                               for runs in instances for r in runs.values()),
    }
    for key, field in _COUNTS.items():
        metrics[key] = mean(lambda r: r["ledger"][field])
    for field in _CPU_FIELDS:
        metrics[field] = mean(lambda r: r["ledger"][field])
    return metrics


def _paired(groups, arms):
    """Use the same seeds within each instance for every arm in a contrast family."""
    values = {a: [] for a in arms}
    failures = {a: [] for a in arms}
    counts = {"n_instances": 0, "n_matched_seeds": 0}
    for key in sorted({key for key, _ in groups}):
        cells = {a: groups.get((key, a), {}) for a in arms}
        common = set.intersection(*(set(runs) for runs in cells.values()))
        if not common:
            continue
        counts["n_instances"] += 1
        counts["n_matched_seeds"] += len(common)
        for arm, runs in cells.items():
            values[arm].append(fmean(runs[s]["returned_value"] for s in common))
            failures[arm].append(fmean(runs[s]["ledger"]["n_failures"] for s in common))
    return values, failures, counts


def _summarize(args) -> int:
    from .core import ARM_NAMES
    from .core.stats import (
        empirical_crossover_threshold, factorial_interaction, paired_max_t_bootstrap,
    )

    report, groups = _read_runs(args.in_dir, args.arena)
    by_arm = defaultdict(list)
    for (_, arm), runs in groups.items():
        by_arm[arm].append(runs)
    report["arms"] = {
        arm: _arm_summary(by_arm[arm], report["normalization"])
        for arm in ARM_NAMES if arm in by_arm
    }

    full, rival = "M_full", "P_feasible_first"
    params = {"n_boot": 10_000, "seed": 0}
    report["contrasts"] = {}
    report["bootstrap"] = None
    if full in by_arm and len(by_arm) > 1:
        scores, _, counts = _paired(groups, report["arms"])
        report["bootstrap"] = {**params, **counts, "critical_value": None}
        if counts["n_instances"]:
            contrasts = [(full, a) for a in scores if a != full]
            result = paired_max_t_bootstrap(scores, contrasts, **params)
            report["bootstrap"]["critical_value"] = result["critical_value"]
            report["contrasts"] = {f"{a} vs {b}": stats
                                   for (a, b), stats in result["contrasts"].items()}

    for name, treatment in (("I", full), ("I_route", "M_no_res_fb")):
        arms = (treatment, "A1_bound_only", "A2_cert_routing", "B2_flat_joint")
        scores, _, counts = _paired(groups, arms)
        report[name] = None
        if counts["n_instances"]:
            report[name] = {**counts, **factorial_interaction(*scores.values(), **params)}

    values, failures, counts = _paired(groups, (full, rival))
    report["crossover"] = counts
    report["c_fail_dagger"] = None
    if counts["n_instances"]:
        report["c_fail_dagger"] = empirical_crossover_threshold(
            values[full], failures[full], values[rival], failures[rival])
    _write_json(args.out_json, report)
    _atomic_write(args.out_md, _markdown(report))
    return 0


def _fmt(value) -> str:
    return "—" if value is None else f"{value:.6g}"


def _markdown(report: dict) -> str:
    matrix, norm, units = report["matrix"], report["normalization"], report["units"]
    state = "Complete" if matrix["complete"] else "**Incomplete**"
    lines = [
        f"# Arena {report['arena']} · {report['model_version']}", "",
        f"{report['split']} split, {report['cpu_deadline_sec']:g} CPU seconds per run. "
        f"Native objective units are {units}.", "",
        f"{state} matrix with {matrix['n_runs']} of {matrix['n_expected']} runs.",
    ]
    if matrix["missing"]:
        lines.extend(["", "Missing runs by instance index, seed and arm", ""])
        for gap in matrix["missing"]:
            lines.append(f"- {gap['instance_index']}, {gap['seed']}, `{gap['arm']}`")

    def arm_table(title, headings, fields):
        lines.extend(["", f"## {title}", "", f"| Arm | {headings} |",
                      "|:---|" + "---:|" * len(fields)])
        for arm, row in report["arms"].items():
            cells = " | ".join(_fmt(row[k]) for k in fields)
            lines.append(f"| `{arm}` | {cells} |")

    arm_table("Arm summary",
              f"Instances | Runs | Mean ({units}) | SD | Mean norm. U | Feasible | Verified "
              "| First feasible (s)",
              ("n_instances", "n_runs", "mean_returned", "std_returned", "mean_norm_u",
               "feas_rate", "verified_rate", "mean_first_feas_cpu"))
    lines.extend([
        "", "Each instance has equal weight after averaging its observed seeds. "
        "SD is the population standard deviation of instance means. "
        "Verified rates count runs with a verified witness. "
        "First-feasible times include successes only.",
    ])
    if norm["floor"] is None:
        lines.append("No run found a feasible design. All runs score −1.")
    elif norm["floor"] == norm["ceiling"]:
        lines.append("The floor and ceiling coincide. Feasible runs score 1 and others score −1.")
    else:
        lines.append(f"Feasible utility ranges from 0 at {_fmt(norm['floor'])} to 1 at "
                     f"{_fmt(norm['ceiling'])} {units}. Infeasible runs score −1.")
    arm_table("Search diagnostics",
              "Cuts | Before feasible | Shadow cuts | Resource rows | Failures | Unknowns "
              "| False flags | Audits",
              (*_COUNTS, "false_cut_flags", "n_oracle_audits"))
    lines.extend(["", "False-cut flags and oracle audits are totals. "
                  "Other diagnostic counts are means."])
    arm_table("Mean CPU time in seconds",
              "Relaxation | Base | Lift | Certificate | Proof | Overhead | Total | Overrun",
              _CPU_FIELDS)
    lines.extend(["", f"## Paired contrasts ({units})", "",
                  "Each comparison uses shared seeds within each matched instance."])
    if report["contrasts"]:
        boot = report["bootstrap"]
        lines.extend([
            f"Simultaneous max-t intervals use {boot['n_boot']:,} resamples "
            f"with seed {boot['seed']} (matched instances = {boot['n_instances']}, "
            f"matched instance-seed pairs = {boot['n_matched_seeds']}).", "",
            "| Contrast | Difference | SE | 95% CI | Adjusted p |",
            "|:---|---:|---:|:---|---:|",
        ])
        for pair, row in report["contrasts"].items():
            lo, hi = row["ci"]
            lines.append(f"| `{pair}` | {row['mean_diff']:.6g} | {row['se']:.6g} | "
                         f"[{lo:.6g}, {hi:.6g}] | {row['p_max_t']:.6g} |")
    else:
        lines.append("No matched comparison with `M_full` is available.")
    lines.extend(["", "## Interactions and Proposition C", ""])
    for name in ("I", "I_route"):
        item = report[name]
        if item is None:
            lines.append(f"- `{name}` is unavailable without all four paired arms.")
        else:
            lo, hi = item["ci"]
            lines.append(f"- `{name}` = {item['interaction']:.6g} {units} "
                         f"(95% CI [{lo:.6g}, {hi:.6g}], {item['n_instances']} instances).")
    n = report["crossover"]["n_instances"]
    crossing = report["c_fail_dagger"]
    if crossing is not None:
        lines.append(f"- c_fail† = {crossing:.6g} {units} per failure ({n} instances).")
    elif n:
        lines.append("- c_fail† is undefined because the mean failure counts are equal.")
    else:
        lines.append("- c_fail† requires paired `M_full` and `P_feasible_first` runs.")
    return "\n".join(lines) + "\n"


def _positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def _seeds(value: str) -> list[int]:
    seeds = [int(s) for s in value.split(",")]
    if min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("expected distinct nonnegative seeds")
    return seeds


def _arms(value: str) -> list[str]:
    from .core import ARM_NAMES

    if value == "all":
        return list(ARM_NAMES)
    arms = [a.strip() for a in value.split(",")]
    if len(set(arms)) != len(arms) or not set(arms).issubset(ARM_NAMES):
        raise argparse.ArgumentTypeError("choose distinct arms from " + ", ".join(ARM_NAMES))
    return arms


def main(argv: list[str] | None = None) -> int:
    _single_thread()  # Also inherited by spawn before it unpickles any arena instance.
    parser = argparse.ArgumentParser(description="Bound-and-Lift Phase-0 CPU sweeps")
    commands = parser.add_subparsers(required=True)
    timing = commands.add_parser("timing", help="measure evaluation and proof CPU on one dev draw")
    run = commands.add_parser("run", help="run an equal-budget sweep or shard")
    summary = commands.add_parser("summarize", help="report seed-averaged outcomes and paired tests")
    for command in (timing, run, summary):
        command.add_argument("--arena", required=True, choices=DEADLINES)
    for command in (timing, run):
        command.add_argument("--continuous-union", action="store_true", help="1b only")
        command.add_argument("--stock-controls-fixed", action="store_true", help="3 only")
        command.add_argument("--zero-existing-charge", action="store_true", help="3 only")
    timing.set_defaults(action=_timing)
    timing.add_argument("--n-evals", type=_positive, default=30)
    timing.add_argument("--seed", type=int, default=0)
    timing.add_argument("--out", type=Path, required=True)

    run.set_defaults(action=_run)
    run.add_argument("--split", choices=("dev", "eval"), required=True)
    run.add_argument("--n-instances", type=_positive, required=True)
    run.add_argument("--seeds", type=_seeds, default="0", help="comma-separated search seeds")
    run.add_argument("--arms", type=_arms, default="all", help="all or comma-separated arm names")
    run.add_argument("--cpu-deadline", type=float, help="CPU seconds per arm (default by arena)")
    run.add_argument("--workers", type=_positive, default=1)
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--resume", action="store_true",
                     help="reuse matching arm, seed, instance and deadline in a directory "
                          "dedicated to these arena options")
    run.add_argument("--shard-index", type=int, default=0)
    run.add_argument("--num-shards", type=_positive, default=1)

    summary.set_defaults(action=_summarize)
    summary.add_argument("--in-dir", type=Path, required=True)
    summary.add_argument("--out-json", type=Path, required=True)
    summary.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == _run:
        if not 0 <= args.shard_index < args.num_shards:
            parser.error("require 0 <= shard-index < num-shards")
        if args.cpu_deadline is None:
            args.cpu_deadline = DEADLINES[args.arena]
        if not 0 <= args.cpu_deadline < math.inf:
            parser.error("cpu-deadline must be finite and nonnegative")
    if args.action == _timing and args.seed < 0:
        parser.error("seed must be nonnegative")
    try:
        return args.action(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
