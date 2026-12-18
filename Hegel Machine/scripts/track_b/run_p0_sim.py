"""Run the offline Track B simulation. No Remote Lab services or credentials."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
import json
import os
from pathlib import Path
import secrets
import sys

# Avoid nested BLAS thread pools across independent planning jobs.
if __name__ == "__main__":
    for library in ("OPENBLAS", "MKL", "OMP"):
        os.environ[library + "_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Hegel Machine" / "src"))

import numpy as np

from hegel_machine.track_b.blind_proxy import (
    ISOLATION_SCOPE, audit_controller_no_clock_imports, progressive_leakage_check,
    verify_transcript_invariance,
)
from hegel_machine.track_b.controllers import UNCERTAINTY
from hegel_machine.track_b.power_sim import (
    NI_METHOD, STRESSES, analytical_crossover, calibrate_type_i, crossover_power, forced_plans,
    larger_design_power, run_forced, run_scenario, train_periodic,
)
from hegel_machine.track_b.protocol import (
    ARM_LABELS, FAULT_PRIOR, PROTOCOL_ID, STATES, Streams, create_salted_commitment,
    session_plans, transition_matrix, verify_salted_commitment,
)
from hegel_machine.track_b.simulator import calibrate_pilot, pilot_from_calibration


CROSS_SIZES = (20, 30, 40)


def design(seed, full):
    """Regenerate every randomization slot, including the reserve queue."""
    streams = Streams.from_seed([seed, 2])
    return {
        "master_seed": seed, "full": full,
        "changing": session_plans(streams, 50 if full else 10, transition_matrix()),
        "stationary": session_plans(streams, 10, np.eye(4)),
        "planning": session_plans(streams, 200 if full else 10, transition_matrix()),
        "forced_planning": forced_plans(streams, 120 if full else 24),
        "forced": forced_plans(streams, max(CROSS_SIZES)),
        "larger": {str(n): session_plans(streams, n, transition_matrix())
                   for n in (500, 1000)} if full else {},
    }


def _null(n, seed, reps):
    return calibrate_type_i(n, np.random.default_rng(seed), replicates=reps)


def simulate(mode="fast", seed=20261218, workers=5, pilot_calibration=None):
    full = mode == "full"
    sizes = (30, 40, 50) if full else (10,)
    draws, reps = (10_000, 10_000) if full else (500, 128)
    regimes = STRESSES if full else STRESSES[:1]
    controllers_audited = audit_controller_no_clock_imports()
    if not controllers_audited:
        raise RuntimeError("Bundled controller failed the no-clock AST audit")
    if pilot_calibration is None:
        pilot = calibrate_pilot(seed)
        source = "Synthetic pilot. All clocks and nuisance laws are assumptions."
    else:
        try:
            data = json.loads(Path(pilot_calibration).read_text(encoding="utf-8"))
            pilot = pilot_from_calibration(data, seed)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid pilot calibration {pilot_calibration} ({exc})") from exc
        source = (f"Pilot calibration ({pilot.diagnostics['pilot_mode']}). "
                  f"Remaining synthetic assumptions include {pilot.diagnostics['synthetic_assumptions']}.")
    prediction = analytical_crossover(pilot.model)
    periodic, tuning = train_periodic(pilot, [seed, 1], 40 if full else 10)
    manifest = design(seed, full)
    salt = secrets.token_bytes(32)
    digest = create_salted_commitment(manifest, salt)
    streams = Streams.from_seed([seed, 3])
    planning = run_forced(pilot, manifest["forced_planning"], streams.analysis, draws)
    analysis_seeds = streams.analysis.integers(2**63, size=len(regimes) + len(sizes)).tolist()

    executor = ProcessPoolExecutor(max_workers=workers) if full and workers > 1 else nullcontext()
    with executor as pool:
        def submit(fn, *args):
            return pool.submit(fn, *args) if pool else fn(*args)

        def collect(jobs):
            return {k: v.result() for k, v in jobs.items()} if pool else jobs

        cross_jobs = {str(n): submit(crossover_power, planning, n, seed, reps, draws)
                      for n in CROSS_SIZES}
        larger_jobs = {n: submit(larger_design_power, pilot, slots, periodic, [seed, 5, int(n)], reps)
                       for n, slots in manifest["larger"].items()}
        null_jobs = {str(n): submit(_null, n, analysis_seeds[-i], reps)
                     for i, n in enumerate(sizes, 1)}
        candidates = collect(cross_jobs)
        n_cross = next((n for n in CROSS_SIZES if candidates[str(n)]["power_gate"]), None)
        # If no size qualifies, report a descriptive check at the largest
        # candidate and leave the powered combined budget unavailable.
        slots = manifest["forced"][:n_cross or max(CROSS_SIZES)]
        crossover = run_forced(pilot, slots, streams.analysis, draws)
        crossover.update(candidates=candidates, minimum_powered_N_cross=n_cross,
                         power_gate=n_cross is not None)
        core = {name: manifest[name] for name in ("changing", "stationary", "planning")}
        scenarios = collect({
            s: submit(run_scenario, pilot, core, periodic, s, analysis_seeds[i], sizes,
                      reps, draws, planning["billed_seconds"], n_cross)
            for i, s in enumerate(regimes)
        })
        nulls, larger = collect(null_jobs), collect(larger_jobs)
    if not all(verify_salted_commitment(x, salt, digest) for x in (manifest, design(seed, full))):
        raise RuntimeError("Revealed schedule differs from the commitment")
    invariant = verify_transcript_invariance(pilot, int(streams.controller.integers(2**62)))
    leakage = progressive_leakage_check(pilot, int(streams.environment.integers(2**62)),
                                        per_class=512 if full else 48)
    checks = {}
    for n, run in scenarios["nominal"]["designs"].items():
        power = run["power"]
        gate = {
            "gaussian_type_i": nulls[n]["type_i_gate"],
            "empirical_type_i": power["empirical_null"]["type_i_gate"],
            "sparse_spike_type_i": nulls[n]["sparse_spike_null"]["rate"] <= .055,
            "joint_power": power["power_gate"],
            "transcript_invariance": invariant,
            "crossover": crossover["passed"],
            "crossover_power": crossover["power_gate"],
        }
        checks[n] = {**gate, "passed": full and all(gate.values())}
    return {
        "protocol": PROTOCOL_ID, "mode": mode, "credits_spent": 0, "live_calls": 0,
        "assumptions": {
            "source": source, "isolation": ISOLATION_SCOPE,
            "tracking": NI_METHOD,
            "inference": "Power is conditional on a separate paired closed-loop block sample.",
            "planning": "Two-opportunity rollout with three Gaussian quadrature nodes per channel.",
            "timing": "All coordinates are per delivery. Billed totals include startup and outages.",
            "allocation": "Nested Williams cycles, shared schedules across stresses, fresh controller per arm.",
            "failure": "Missing private references use loss bounds 0 and 1. Primary scores use 1. "
                       "Only verified startup outages use reserves.",
            "stationary": "The public transition kernel is identity, with the same initial fault prior.",
            "misspecified_prior": "Only this stress uses a wrong prior and transition model.",
            "benchmarks": "Offline benchmark costs are excluded from the five-arm budget.",
            "forced": "Fixed fault and common aligned scored check. Unit deliveries follow the first batch.",
        },
        "calibration": {**asdict(pilot.model), "gamma_star": pilot.model.gamma,
                        "q0": 1., "checks": pilot.diagnostics, "prediction": prediction},
        "nominal_checks": checks, "training": tuning, "states": STATES, "prior": FAULT_PRIOR,
        "arm_labels": ARM_LABELS, "larger_design_sensitivity": larger,
        "transition_matrix": transition_matrix().tolist(), "uncertainty_alarm": UNCERTAINTY,
        "commitment": {"sha256": digest, "verified": True, "reveal_seed": seed,
                       "reveal_salt_hex": salt.hex(), "generator": "design(seed, mode == 'full')"},
        "audit": {"transcript_invariant": invariant, "controller_no_clock_imports": controllers_audited,
                  "isolation_scope": ISOLATION_SCOPE, **leakage},
        "forced_crossover": crossover, "type_i": nulls, "scenarios": scenarios,
    }


def summary(report):
    cal = report["calibration"]
    cross = report["forced_crossover"]
    audit = report["audit"]
    nominal = report["scenarios"]["nominal"]["designs"]
    plan = next(iter(nominal.values()))["power"]
    lines = [
        "# Track B offline simulation", "",
        f"Mode **{report['mode']}**. No live calls or credits spent.",
        report["assumptions"]["source"],
        "", "## Pilot inputs and prediction", "",
        f"Healthy routine s0 = {cal['s0']:.4f} s. At q0 = 1, gamma* = {cal['gamma_star']:.4f}/s.",
        f"Gain = {cal['alpha_hw']:.5f}, extinction = {cal['k_ext']:.5f}, "
        f"matched offset = {cal['d_match']:.3f} degrees.",
        f"Chosen macro `{cal['primitive']}`. Predicted K* = {cal['prediction']['K_star']:.3f}.",
        f"Periodic training chose period {report['training']['period']} and phase {report['training']['phase']}.",
        "", "## Forced diagnostic versus deferral", "",
        f"Sign reversal passed = **{cross['passed']}** over {cross['blocks']} paired blocks.",
        "A is the difference in J per delivery, defer minus probe. Each bound is one-sided.",
        "", "| K | Predicted A | Mean A | 95% LCB | 95% UCB |", "|---|---:|---:|---:|---:|",
    ]
    for k, r in cross["by_k"].items():
        lines.append(f"| {k} | {cal['prediction']['predicted_A'][k]:.5f} | {r['mean']:.5f} "
                     f"| {r['lcb95']:.5f} | {r['ucb95']:.5f} |")
    delta = cross["interaction"]
    lines.extend([
        "", f"Interaction = {delta['mean']:.5f} with bounds {delta['lcb95']:.5f} and {delta['ucb95']:.5f}.",
        "", "### Separate forced substudy", "",
        f"Planning uses {plan['replicates']:,} trials and {cross['bootstrap_draws']:,} bootstrap draws "
        "per trial on complete six-path blocks. The smallest tested N_cross with joint "
        "power LCB ≥ 0.80 is evaluated on fresh blocks. Each block includes one startup.",
        "", "| N_cross | Power for both signs | 95% LCB | p95 credits | USD with 15% reserve |",
        "|---:|---:|---:|---:|---:|",
    ])
    for n, candidate in cross["candidates"].items():
        power, cost = candidate["power"], candidate["budget"]
        lines.append(f"| {n} | {power['rate']:.2%} | {power['lcb95']:.2%} | "
                     f"{cost['p95_credits']} | {cost['p95_usd_with_reserve']:.2f} |")
    selected = cross["minimum_powered_N_cross"]
    lines.extend([
        "", f"Minimum powered N_cross = {selected}." if selected is not None else
        "No candidate meets the power target. The largest design is shown descriptively.",
        "", "## Paired trial and planning checks", "",
        "H2 requires H1. G and R (Trigger-Only) share residual and uncertainty alarms. "
        "Power uses independent simulated session pools and includes both H2 strata.",
        f"Core planning uses {plan['replicates']:,} trials, {plan['inner_draws']} bootstrap draws "
        "for superiority and an analytical tracking bound. The power target is a lower "
        "Monte Carlo bound of at least 0.80. Maximum null rejection must be at most 0.055.",
        "Projected academic prices assume USD 0.016 per second before tax and 15% held in reserve.",
        "Core cost includes ten stationary sessions and excludes the forced substudy. "
        "The benchmark uses Gaussian superiority contrasts and bounded uniform tracking.", "",
        "| Stress | Shift N | H1 | H2 | H3a | Joint power | LCB | Benchmark null max "
        "| Empirical null max | Core p95 credits | USD with reserve |",
        "|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    raw = []
    for stress, scenario in report["scenarios"].items():
        for n, run in scenario["designs"].items():
            inf, power, cost = run["inference"], run["power"], run["budget"]["core"]
            lines.append(f"| {stress} | {n} | {inf['H1']['passed']} | {inf['H2']['passed']} | "
                         f"{inf['H3a']['passed']} | {power['joint_power']:.4f} | {power['lcb95']:.4f} | "
                         f"{report['type_i'][n]['max_type_i']:.4f} | "
                         f"{power['empirical_null']['max_type_i']:.4f} | {cost['p95_credits']} | "
                         f"{cost['p95_usd_with_reserve']:.2f} |")
            for r in run["changing"].values():
                prices = " | ".join(f"{v:.4f}" for v in r["fixed_policy_J_op"].values())
                raw.append(f"| {stress} | {n} | {r['label']} | {r['tracking_loss']:.4f} | "
                           f"{r['operational_seconds']:.4f} | {r['diagnostic_seconds']:.4f} | "
                           f"{r['billed_seconds']:.4f} | {prices} |")
    lines.extend(["", "### Nominal tracking and joint power sensitivity", "",
                  f"{NI_METHOD}. The primary margin is 0.03. The 0.05 margin and larger designs "
                  "are for planning only. Larger designs resample fresh complete Williams cycles.",
                  "Joint power requires H1 and all three H2 conditions. The NI null rates measure "
                  "rejection directly, before any earlier gate. The spike law is 97.5% zero and "
                  "2.5% +0.25, centered at 0.03.", "",
                  "| N | Margin | H1 power | NI power | H2 conditions | Joint power | Joint LCB | "
                  "Empirical NI Type I at 0.03 | Spike Type I at 0.03 |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    powers = {n: run["power"] for n, run in nominal.items()}
    powers.update(report["larger_design_sensitivity"])
    for n, power in powers.items():
        empirical = power["empirical_null"]["long_tracking_NI"]["rate"]
        spike = report["type_i"].get(n, power)["sparse_spike_null"]
        for margin, row in power["ni_sensitivity"].items():
            lines.append(f"| {n} | {margin} | {power['h1_power']:.2%} | {row['long_tracking_NI']['rate']:.2%} | "
                         f"{row['H2_conditions']['rate']:.2%} | {row['joint']['rate']:.2%} | "
                         f"{row['joint']['lcb95']:.2%} | {empirical:.2%} | {spike['rate']:.2%} |")
    for n, power in report["larger_design_sensitivity"].items():
        null = power["empirical_null"]
        endpoint = report["arm_labels"].get(null["worst_case"], null["worst_case"])
        lines.append(f"\nAt N = {n} the largest empirical Type I rate is {null['max_type_i']:.2%} "
                     f"for {endpoint}. Type I gate passed = **{null['type_i_gate']}**.")
    lines.extend(["", "### Nominal checks", ""])
    if report["mode"] == "fast":
        lines.append("Smoke checks cannot qualify a design.")
    else:
        for n, gate in report["nominal_checks"].items():
            power = report["scenarios"]["nominal"]["designs"][n]["power"]
            null = power["empirical_null"]
            tail = power["long_tracking_tail"]
            tracking = nominal[n]["inference"]["H2"]["long_loss"]
            failures = [name for name, ok in gate.items() if name != "passed" and not ok]
            status = "Checks passed" if gate["passed"] else "Failed " + ", ".join(failures)
            endpoint = report["arm_labels"].get(null["worst_case"], null["worst_case"])
            lines.append(f"- N = {n}. **{status}**. Observed tracking UCB = {tracking['ucb95']:.5f}. "
                         f"Largest empirical rejection rate {null['max_type_i']:.2%} for {endpoint}. "
                         f"Estimated chance of sampling no block with a long-batch loss difference "
                         f"above 0.10 is {tail['probability_none_in_trial']:.1%}.")
            combined = nominal[n]["budget"].get("including_forced_substudy")
            if combined:
                lines.append(f"  Combined p95 with N_cross = {selected} and reserve is "
                             f"USD {combined['p95_usd_with_reserve']:.2f}.")
    lines.extend([
        "", "## Information audit", "",
        audit["isolation_scope"],
        f"Bundled controller AST audit passed = **{audit['controller_no_clock_imports']}**.",
        f"Paired transcript invariance passed = **{audit['transcript_invariant']}**.",
        f"Balanced accuracy on {audit['held_out_sessions']} held-out sessions appears below.",
        "", "| Public information | Calibrated | Quadratic discriminant |", "|---|---:|---:|",
    ])
    for name, stage in audit["stages"].items():
        if "qda" in stage:
            lines.append(f"| {name} | {stage['calibrated']['balanced_accuracy']:.4f} "
                         f"| {stage['qda']['balanced_accuracy']:.4f} |")
    lines.extend([
        "", "## Changing sessions by arm", "",
        "Loss and seconds are per delivery. The last five columns reprice fixed trajectories at multiples of gamma*.",
        "", "| Stress | N | Arm | Loss | Operational s | Diagnostic s | Billed s | 0.25 | 0.5 | 1 | 2 | 4 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|", *raw,
        "", f"Verified schedule commitment `{report['commitment']['sha256']}`.", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fast", "full"), default="fast")
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--pilot-calibration", type=Path, metavar="PATH",
                        help="Use an optical pilot_calibration.json from a dry run or live pilot")
    parser.add_argument("--no-write", action="store_true",
                        help="Return JSON with embedded Markdown on stdout even in full mode")
    args = parser.parse_args()
    if args.workers < 1 or args.seed < 0:
        parser.error("Use a positive worker count and nonnegative seed")
    try:
        result = simulate(args.mode, args.seed, args.workers, args.pilot_calibration)
    except ValueError as exc:
        parser.error(str(exc))
    md = summary(result)
    if args.mode == "fast" or args.no_write:
        print(json.dumps({**result, "summary_md": md}, allow_nan=False))
    else:
        folder = Path(os.environ.get("TRACK_B_SIM_OUTPUT_DIR", ROOT / "workflow" / "01_p0_sim"))
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "p0_sim_report.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (folder / "p0_sim_summary.md").write_text(md, encoding="utf-8")
        print(md)


if __name__ == "__main__":
    main()

