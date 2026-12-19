"""Standalone offline Stage P1 statistical contract for Track B C3."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for library in ("OPENBLAS", "MKL", "OMP"):
        os.environ[library + "_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Hegel Machine" / "src"))

import numpy as np

from hegel_machine.track_b import power_sim as ps
from hegel_machine.track_b.blind_proxy import (
    audit_controller_no_clock_imports, verify_transcript_invariance,
)
from hegel_machine.track_b.protocol import (
    ARMS, LEAN_ARMS, PROTOCOL_ID, STATES, Streams, session_plans, transition_matrix,
)
from hegel_machine.track_b.simulator import billing_overhead, calibrate_pilot, run2_mk2_profile


REGIMES = {"dc_1p5_m1": (.015, 1), "pwm_4p67_m4": (.0467, 4)}
STRESSES = ps.P1_STRESSES
GRID = (1, 4, 12)
HALF = (1, 1, 2, 10)
SIZES = (30, *ps.P1_CROSS_SIZES)
BILLING = {"IR": (0., 0.), "IR_plus_0.50": (.5, 0.), "IR_plus_1.00": (1., 0.),
           "VIS_fallback": (0., .896)}
HIERARCHY = {
    "primary_confirmatory": "Forced crossover IUT, U95[A(1)] < 0 and L95[A(K_high)] > 0",
    "key_secondary": ["G vs P on J_op", "G vs R jointly on J_op and short-batch tau",
                      "H1 conjunction against P, C and F"],
    "safety": ["Mean long-batch NI, Maurer–Pontil U95(G − R) < 0.03",
               "Exact binomial tail risk, Pr(G − R > 0.10) < 0.10"],
    "mechanistic_negative_control": ["Concealed H3a, U95(J_G − J_C) < 0.02",
                                     "Matched H3b, passive adaptation and active renewal"],
}


@dataclass(frozen=True)
class Design:
    population_blocks: int
    trials: int
    variation_trials: int
    bootstrap_draws: int
    guard_trials: int
    inference_draws: int
    training_sessions: int


DESIGNS = {
    "fast": Design(16, 200, 100, 60, 500, 400, 10),
    "full": Design(600, 10_000, 2000, 200, 50_000, 10_000, 40),
}


def _population(pilot, seed, regime, stress, population, design):
    # Calendar, within-block order, day, noise and controller streams are
    # disjoint across all populations, regimes and stresses.
    key = [seed, 10, regime, STRESSES.index(stress), population]
    streams = Streams.from_seed(key)
    slots = ps.stratified_forced_plans(streams, design.population_blocks)
    law = ps.run_forced(pilot, slots, streams.analysis, draws=design.bootstrap_draws,
                        batch_sizes=GRID, gate_initial_step=True, stress=stress,
                        execution_mode=ps.P1_EXECUTION, stratified=True)
    return {**law, "seed": key}


def _combine(laws):
    metadata = {key: laws[0][key] for key in ("calibration_fingerprint", "stress", "execution_mode",
                                             "probe_angle_deg", "deliveries_per_path")}
    if any(law[key] != value for law in laws for key, value in metadata.items()):
        raise ValueError("Cannot pool incompatible physical designs")
    return {**metadata, **{key: [row for law in laws for row in law[key]]
                           for key in ("paired_A", "billed_seconds", "states", "requests")}}


def _guard_envelope(laws, seed, regime, design):
    """Use one frozen pair of widths per design across all four scenarios."""
    guards = {}
    for n in SIZES:
        fitted = [ps.forced_boundary_guard(
            laws[stress][0], n, np.random.default_rng([seed, 11, regime, i, n]),
            stratified=n != 30, replicates=design.guard_trials, tail=.025,
        ) for i, stress in enumerate(STRESSES)]
        guards[str(n)] = np.max(fitted, axis=0).tolist()
    return guards


def _compare(laws, guards, seed, regime, stress, design):
    def compare(law, i, trials):
        return {str(n): ps.forced_power_and_calibration(
            law, n, np.random.default_rng([seed, 12, regime, STRESSES.index(stress), i, n]),
            stratified=n != 30, batch_sizes=GRID, replicates=trials,
            draws=design.bootstrap_draws, guard=guards[str(n)],
        ) for n in SIZES}

    # The first population fits the floor. Only the two independent
    # replications contribute to the headline estimates and selection.
    validation = _combine(laws[1:])
    fingerprint = validation["calibration_fingerprint"]
    estimates = compare(validation, 3, design.trials)
    populations = []
    for i, law in enumerate(laws):
        results = compare(law, i, design.variation_trials)
        populations.append({
            "calibration_fingerprint": law["calibration_fingerprint"], "stress": law["stress"],
            "role": "fit" if not i else "validation", "seed": law["seed"],
            "blocks": law["blocks"], "stratum_counts": law["stratum_counts"],
            "verified_outages": law["verified_outages"],
            "failed_prefix_paths": law["failed_prefix_paths"],
            "failed_deliveries": law["failed_deliveries"],
            "mean_A": np.mean(law["paired_A"], axis=0).tolist(),
            "by_n": {n: {"calibration_fingerprint": row["calibration_fingerprint"],
                         "stress": row["stress"],
                         "power": row["power"], "boundary_type_i": row["boundary_type_i"],
                         "unguarded_power": row["unguarded"]["power"],
                         "unguarded_boundary_type_i": row["unguarded"]["boundary_type_i"]}
                     for n, row in results.items()},
        })
    x = np.array(validation["paired_A"])
    states = np.array(validation["states"])
    variation = {}
    for n in estimates:
        lcbs = [p["by_n"][n]["power"]["lcb95"] for p in populations]
        variation[n] = {"calibration_fingerprint": fingerprint,
                        "min_lcb95": min(lcbs), "max_lcb95": max(lcbs)}
    return {
        "calibration_fingerprint": fingerprint, "stress": validation["stress"],
        "by_n": estimates, "populations": populations, "population_variation": variation,
        "mean_A": x.mean(axis=0).tolist(),
        "mean_A_by_fault": {s: x[states == s].mean(axis=0).tolist() for s in STATES[1:]},
        "power_gate_by_n": {n: row["power_gate"] for n, row in estimates.items()},
    }


def _core(pilot, seed, design):
    kernel = transition_matrix()
    opts = dict(batch_halves=HALF, balance_second_half=True)
    periodic, training = ps.train_periodic(pilot, [seed, 1], design.training_sessions, **opts,
                                            long_k=10, gate_initial_step=True)
    # Preserve the ten Turn 5 stationary slots after the original 50-session manifest.
    streams = Streams.from_seed([seed, 2])
    base = session_plans(streams, 50, kernel, **opts)
    stationary = session_plans(streams, 10, np.eye(4), **opts)
    controls = ps.stationary_control_study(pilot, stationary, np.random.default_rng([seed, 20261219]),
                                            draws=design.inference_draws)
    slots = {"five_arm": base + session_plans(streams, 10, kernel, **opts),
             "lean": session_plans(Streams.from_seed([seed, 21]), 60, kernel, arms=LEAN_ARMS, **opts)}
    rows = {}
    for key, plans in slots.items():
        blocks = [ps.run_block(pilot, s, kernel, "nominal", periodic, long_k=10,
                               gate_initial_step=True) for s in plans]
        rows[key] = [[b.bill(), *ps.billing_counts(b.outcomes.values())] for b in blocks]
        if key == "five_arm":
            j, tau, loss = ps._endpoints(blocks, pilot.model.gamma)
    differences = loss[:, ps.G] - loss[:, ps.R]
    contrasts = ps._contrasts(j, tau, loss)
    intervals = ps.studentized_bootstrap(contrasts[:, :-1], np.random.default_rng([seed, 22]),
                                         design.inference_draws)
    gp, gc, gf, gr, short = intervals
    bound = float(ps.empirical_bernstein_ucb(differences))
    return {
        "stationary": controls, "periodic_training": training,
        "sessions": len(j), "long_k": 10, "deliveries_per_arm": 28,
        "williams_cycle_rows": {"five_arm": 2 * len(ARMS), "lean": 2 * len(LEAN_ARMS)},
        "key_secondary": {
            "J_P_minus_G": gp, "J_C_minus_G": gc, "J_F_minus_G": gf,
            "J_R_minus_G": gr, "short_tau_R_minus_G": short,
            "G_vs_P": gp["lcb95"] > 0, "G_vs_R_joint": min(gr["lcb95"], short["lcb95"]) > 0,
            "H1": all(r["lcb95"] > 0 and r["p_positive"] < .05 for r in (gp, gc, gf)),
        },
        "mean_NI": {"method": ps.NI_METHOD, "margin": ps.DELTA_NI,
                    "mean": float(differences.mean()), "ucb95": bound, "passed": bound < ps.DELTA_NI},
        "tail_risk": ps.exact_tail_risk_safety(differences),
        "G_minus_R_long_loss": differences.tolist(),
    }, rows


def _billing(rows, controls, law, seed, trials):
    """Joint p95 of randomized core cycles, stationary slots and forced strata."""
    rng = np.random.default_rng([seed, 23])

    def resample(pool, count):
        return pool[rng.integers(len(pool), size=(trials, count))].sum(axis=1)

    stationary = np.array(controls["billing_seconds_requests_deliveries"])
    forced = np.column_stack((law["billed_seconds"], law["requests"],
                              np.full(len(law["requests"]), 2 * len(GRID) * law["deliveries_per_path"])))
    shared = resample(stationary, len(stationary))
    for state, n in zip(STATES[1:], (8, 8, 16), strict=True):
        shared += resample(forced[np.array(law["states"]) == state], n)
    result = {name: {"request_increment_s": req, "mean_request_s": .13 + req,
                     "evaluator_increment_s": ev} for name, (req, ev) in BILLING.items()}
    for key, arms in (("five_arm", ARMS), ("lean", LEAN_ARMS)):
        cycles = np.asarray(rows[key]).reshape(-1, 2 * len(arms), 3).sum(axis=1)
        seconds, requests, deliveries = (shared + resample(cycles, len(cycles))).T
        for name, (req, ev) in BILLING.items():
            total = seconds + billing_overhead(requests, deliveries, request_overhead_s=req,
                                               evaluator_overhead_s=ev)
            result[name][key] = {**ps._costs(total), "mean_requests": float(requests.mean()),
                                 "deliveries": int(deliveries[0])}
    return result


def simulate(mode="fast", seed=20261218, workers=5):
    design = DESIGNS[mode]
    pilots = {name: calibrate_pilot(seed, run2_mk2_profile(*profile, probe_angle_deg=35.))
              for name, profile in REGIMES.items()}
    ast_ok = audit_controller_no_clock_imports()
    replay = {name: all(verify_transcript_invariance(pilot, seed, long_k=k, gate_initial_step=gated)
                        for k, gated in ((10, True), (10, False), (12, True), (16, True)))
              for name, pilot in pilots.items()}
    if not ast_ok or not all(replay.values()):
        raise RuntimeError("Controller isolation audit failed")

    regimes = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # Interleave the two profiles and spread the longer PWM jobs across workers.
        tasks = {(name, s, i): pool.submit(_population, pilots[name], seed, r, s, i, design)
                 for i in range(3) for s in STRESSES for r, name in reversed(list(enumerate(pilots)))}
        core_jobs = {name: pool.submit(_core, pilot, seed, design) for name, pilot in pilots.items()}
        laws, jobs = {}, {}
        for r, (name, pilot) in enumerate(pilots.items()):
            laws[name] = {s: [tasks[name, s, i].result() for i in range(3)] for s in STRESSES}
            fingerprint = ps.calibration_fingerprint(pilot)
            if any(law["calibration_fingerprint"] != fingerprint or law["stress"] != stress
                   for stress, group in laws[name].items() for law in group):
                raise ValueError("Planning population does not match the calibration and stress")
            guards = _guard_envelope(laws[name], seed, r, design)
            jobs[name] = {s: pool.submit(_compare, laws[name][s], guards, seed, r, s, design)
                          for s in STRESSES}
        for r, (name, pilot) in enumerate(pilots.items()):
            core, rows = core_jobs[name].result()
            table = {s: jobs[name][s].result() for s in STRESSES}
            evidence = {s: t["by_n"] for s, t in table.items()}
            raw = {s: {n: row["unguarded"] for n, row in group.items()}
                   for s, group in evidence.items()}
            selection = ps.select_p1_design(pilot, evidence=evidence)
            # One independent illustrative trial at the billing design. It
            # never enters the pools, guard, choice of N or projected cost.
            trial = Streams.from_seed([seed, 24, r])
            example = ps.run_forced(
                pilot, ps.stratified_forced_plans(trial, 32), trial.analysis, design.inference_draws,
                batch_sizes=GRID, gate_initial_step=True, execution_mode=ps.P1_EXECUTION,
                stratified=True, guard=evidence["nominal"]["32"]["guard"],
            )
            billing = _billing(rows, core["stationary"], _combine(laws[name]["nominal"][1:]),
                               seed, design.trials)
            regimes[name] = {
                "calibration_fingerprint": selection["calibration_fingerprint"],
                "profile": pilot.diagnostics["hardware_profile"], "model": asdict(pilot.model),
                "curve": ps.dimensionless_crossover(pilot.model), "stresses": table,
                "selection": selection, "core": core, "billing": billing,
                "unguarded_selection": ps.select_p1_design(pilot, evidence=raw),
                "illustrative_trial": example,
                "slow_tail_qualified_sizes": [
                    n for n in ps.P1_CROSS_SIZES if evidence["slow_tail_timing"][str(n)]["power_gate"]
                    and evidence["slow_tail_timing"][str(n)]["boundary_type_i"]["type_i_gate"]],
            }

    return {
        "protocol": PROTOCOL_ID, "mode": mode, "seed": seed, "candidate": "C3_k10_phi35",
        "live_calls": 0, "credits_spent": 0, "network_calls": 0, "credential_reads": 0,
        "execution_mode": ps.P1_EXECUTION, "endpoint_hierarchy": HIERARCHY,
        "audit": {"controller_no_clock_imports": ast_ok, "transcript_invariant": replay},
        "design": {**asdict(design), "planning_populations": 3, "grid": GRID, "half": HALF,
                   "stratified": ps.P1_CROSS_SIZES, "unstratified": 30, "guard_quantile": .975,
                   "guard_fit_population": 1, "validation_populations": [2, 3],
                   "guard_rule": "Maximum per-endpoint width across stress laws in population 1",
                   "selector": "Use calibrated 35 or 45 degrees. Choose K=12 if 12 ≥ 2 K*, else 16. "
                               "Minimize worst p95 among sizes meeting both gates under all stresses.",
                   "billing": {"changing": 60, "stationary": 10, "stratified_forced": 32,
                               "reserve": .15, "usd_per_credit": .016, "boot_seconds": 26.6}},
        "binomial_operating_characteristics": {
            str(n): {k: v for k, v in ps.exact_tail_risk_safety(np.zeros(n)).items()
                     if k in ("size", "power_at_0.01", "power_at_0.025", "max_passing_events")}
            for n in (40, 50, 60, 61)},
        "regimes": regimes,
    }


def summary(report):
    design = report["design"]
    regimes = report["regimes"]
    lines = [
        "# Track B Stage P1 statistical contract", "",
        f"Offline {report['mode']} simulation of C3_k10_phi35 with seed {report['seed']}. "
        "No hardware, credential or network access. Zero credits spent. "
        "The controller AST and transcript replay audits passed.", "",
        "## Endpoint hierarchy", "",
    ]
    for key, value in HIERARCHY.items():
        detail = value if isinstance(value, str) else ". ".join(value)
        lines.append(f"- **{key.replace('_', ' ').capitalize()}** — {detail}.")
    lines.extend([
        "", "## Forced crossover", "",
        "Each six-path block shares a latent session and fault. Its randomized positions 0–5 have "
        "independent measurement and timing innovations. The aligned check is scored on every path. "
        "All paths retain 16 deliveries, including failures. A(K) is defer minus probe.", "",
        f"Each regime and stress uses three independent populations of {design['population_blocks']} "
        "blocks with fixed A+, A− and B proportions of 25%, 25% and 50%. U30 resamples whole blocks "
        "without fixing counts. S24, S32 and S40 preserve the proportions in both the trial and the "
        "paired studentized bootstrap. The interval for each endpoint is one-sided.", "",
        "Small trials can miss rare timing or tracking losses. The additional safeguard only widens "
        "the two tested limits. Population 1 estimates the 97.5th percentile of each favorable signed "
        f"mean error using {design['guard_trials']:,} trials. For each size, the largest width across "
        "stresses is frozen separately by endpoint and noise profile. Populations 2 and 3 form the "
        "independent validation pool. The raw results retain the original 95% bootstrap limits.", "",
        f"Each cell shows **raw / safeguarded** 95% lower bounds on joint power. "
        f"Estimates use {design['trials']:,} trials and {design['bootstrap_draws']} inner draws. "
        "Binomial bounds describe Monte Carlo uncertainty conditional on the empirical planning law.", "",
        "| Profile | Stress | U30 | S24 | S32 | S40 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for name, case in regimes.items():
        for stress, data in case["stresses"].items():
            cells = [f"{v['unguarded']['power']['lcb95']:.2%} / {v['power']['lcb95']:.2%}"
                     for v in data["by_n"].values()]
            lines.append(f"| {name} | {stress} | " + " | ".join(cells) + " |")
    lines.extend(["", "### Planning population variation", "",
                  f"Ranges span all three separate population estimates with {design['variation_trials']:,} "
                  "trials each. These include the fitting population and describe sensitivity only.", "",
                  "| Profile | Stress | U30 | S24 | S32 | S40 |", "|---|---|---:|---:|---:|---:|"])
    for name, case in regimes.items():
        for stress, data in case["stresses"].items():
            cells = [f"{v['min_lcb95']:.1%}–{v['max_lcb95']:.1%}"
                     for v in data["population_variation"].values()]
            lines.append(f"| {name} | {stress} | " + " | ".join(cells) + " |")
    lines.extend([
        "", "### Boundary Type-I calibration", "",
        "Each marginal is shifted to zero in turn, retaining the other marginal and paired dependence. "
        "Both signs must pass. Entries give the maximum rejection rate over the four validation stresses. "
        "The cutoff is 5.5% for each boundary. These simulations do not establish uniform control.", "",
        "| Profile | Design | Raw low | Raw high | Guarded low | Guarded high |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for name, case in regimes.items():
        for n in SIZES:
            rows = [t["by_n"][str(n)] for t in case["stresses"].values()]
            cells = [max((r["unguarded"] if raw else r)["boundary_type_i"][key]["rate"]
                         for r in rows) for raw in (True, False) for key in ("low_zero", "high_zero")]
            lines.append(f"| {name} | {'U' if n == 30 else 'S'}{n} | "
                         + " | ".join(f"{v:.2%}" for v in cells) + " |")
    lines.extend(["", "### Design selection", "", design["selector"], "",
                  "Qualification requires all four stresses with matching calibration fingerprints. "
                  "Nominal-only results are exploratory.", "",
                  "| Profile | Calibration fingerprint (SHA-256) |", "|---|---|"])
    for name, case in regimes.items():
        lines.append(f"| {name} | `{case['calibration_fingerprint']}` |")
    lines.append("")
    for name, case in regimes.items():
        selected = case["selection"]["N_cross"]
        original = case["unguarded_selection"]["N_cross"]
        sizes = ", ".join(map(str, case["slow_tail_qualified_sizes"])) or "no size"
        slow = case["stresses"]["slow_tail_timing"]["by_n"]["40"]["unguarded"]
        size = slow["boundary_type_i"]["max_type_i"]
        lines.append(f"- **{name}** — Under slow timing, {sizes} met the 80% power LCB and both "
                     f"Type-I gates with the safeguard. Raw S40 had {slow['power']['lcb95']:.2%} "
                     f"power LCB and {size:.2%} worst boundary rejection. Across all stresses the raw test selected "
                     f"{original or 'no design'} and the safeguarded test selected {selected or 'no design'}.")
    lines.extend(["", f"An independent illustrative 32-block trial uses {design['inference_draws']:,} "
                  "bootstrap draws and contributes to neither selection nor power.", "",
                  "| Profile | U95[A(1)] | L95[A(12)] | Safeguarded IUT |", "|---|---:|---:|---|"])
    for name, case in regimes.items():
        trial = case["illustrative_trial"]
        lines.append(f"| {name} | {trial['by_k']['1']['ucb95']:.4f} | "
                     f"{trial['by_k']['12']['lcb95']:.4f} | {'pass' if trial['passed'] else 'fail'} |")
    lines.extend([
        "", "## Secondary evidence and safety", "",
        "Each row uses 60 changing five-arm sessions. Differences in long-batch tracking loss are "
        "session means over both K=10 batches, G minus R. A harm event requires a difference "
        "strictly above 0.10. The exact binomial calculation assumes independent equal-risk events. "
        "That assumption needs validation under balanced allocation. The harm threshold and risk "
        "margin require independent justification. The mean and frequency claims are separate.", "",
        "| Profile | G vs P | G vs R joint | H1 | Mean D | Mean U95 | Harm | p-value | Risk U95 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for name, case in regimes.items():
        core = case["core"]
        ni, tail = core["mean_NI"], core["tail_risk"]
        flags = ["pass" if core["key_secondary"][key] else "fail"
                 for key in ("G_vs_P", "G_vs_R_joint", "H1")]
        lines.append(f"| {name} | " + " | ".join(flags)
                     + f" | {ni['mean']:.5f} | {ni['ucb95']:.5f} | {tail['harm_events']}/{tail['n']} "
                       f"| {tail['p_value']:.5f} | {tail['ucb95']:.2%} |")
    lines.extend(["", "| N | Maximum passing events | Size at 10% | Power at 1% | Power at 2.5% |",
                  "|---:|---:|---:|---:|---:|"])
    for n, row in report["binomial_operating_characteristics"].items():
        lines.append(f"| {n} | {row['max_passing_events']} | {row['size']:.2%} | "
                     f"{row['power_at_0.01']:.2%} | {row['power_at_0.025']:.2%} |")
    lines.extend([
        "", "## Stationary controls", "",
        "The ten physical schedules are constant. Controllers receive the usual deployment prior. "
        "H3a gates the initial G purchase. H3b replays identical initial information for G, C and "
        "G_no_renewal. Counts and diagnostic seconds are post-initial totals across ten sessions.", "",
        "| Profile | H3a mean G−C | H3a U95 | H3a | H3b arm | Probes | Seconds | Mean loss | Mean J_op |",
        "|---|---:|---:|---|---|---:|---:|---:|---:|",
    ])
    for name, case in regimes.items():
        station = case["core"]["stationary"]
        a = station["H3a"]
        for arm, row in station["H3b"]["arms"].items():
            lines.append(f"| {name} | {a['mean']:.5f} | {a['ucb95']:.5f} | "
                         f"{'pass' if a['passed'] else 'fail'} | {arm} | {row['post_initial_probes']} | "
                         f"{row['post_initial_diagnostic_seconds']:.2f} | {row['mean_tracking_loss']:.5f} "
                         f"| {row['mean_J_op']:.5f} |")
    lines.extend([
        "", "## Billing sensitivity", "",
        "Joint p95 USD includes 60 changing sessions, ten stationary sessions with all five control "
        "trajectories, and 32 stratified forced blocks. The full core uses six ten-row Williams cycles "
        "and lean G/P/R uses ten six-row cycles. Projections resample complete changing cycles, "
        "stationary sessions and fault strata, then sum before taking the quantile. Startup is 26.6 s "
        "per session or forced block. Prices use USD 0.016 per second divided by 0.85 for reserve.", "",
        "Baseline batch and probe submissions already average 0.13 s. The network increments apply "
        "to each submission. VIS adds 0.896 s per delivery as a fixed billing sensitivity for both "
        "profiles. The IR and VIS costs alone do not validate evaluator accuracy.", "",
        "| Profile | Scenario | Five arms | Lean G/P/R |", "|---|---|---:|---:|",
    ])
    for name, case in regimes.items():
        for scenario, row in case["billing"].items():
            lines.append(f"| {name} | {scenario} | {row['five_arm']['p95_usd_with_reserve']:.2f} "
                         f"| {row['lean']['p95_usd_with_reserve']:.2f} |")
    lines.extend([
        "", "## Physical prediction", "",
        "Λ(K) = K Δℓ / (γ* τ_probe) = K / K*. Holding the calibration fixed, the one-sided "
        "35° to 45° shift adds 20° of round-trip travel. The second angle is a prediction.", "",
        "| Profile | Angle | τ (s) | K* | Λ(1) | Λ(4) | Λ(12) | ΔK* from 35° |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, case in regimes.items():
        curve = case["curve"]
        for phi, row in curve["by_angle"].items():
            shift = row["K_star"] - curve["by_angle"]["35"]["K_star"]
            cells = " | ".join(f"{v:.4f}" for v in row["Lambda"].values())
            lines.append(f"| {name} | +{phi}° | {row['probe_seconds']:.4f} | {row['K_star']:.4f} "
                         f"| {cells} | {shift:+.4f} |")
    lines.extend(["", "These are simulated planning estimates. They do not authorize hardware use "
                  "or establish physical qualification.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=DESIGNS, default="fast")
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1 or args.seed < 0:
        parser.error("Use a nonnegative seed and a positive number of workers")
    report = simulate(args.mode, args.seed, args.workers)
    markdown = summary(report)
    if args.mode == "fast":
        print(json.dumps({**report, "summary_md": markdown}, allow_nan=False))
        return
    folder = ROOT / "workflow" / "01_p0_sim"
    encoded = json.dumps(report, indent=2, allow_nan=False)
    (folder / "p1_statistical_contract_report.json").write_text(encoded + "\n", encoding="utf-8")
    (folder / "p1_statistical_contract_summary.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
