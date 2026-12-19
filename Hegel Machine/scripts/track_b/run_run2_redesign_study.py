"""Offline Track B design recovery under Run-2 Light Tunnel Mk2 mechanics."""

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

from hegel_machine.track_b.blind_proxy import (
    audit_controller_no_clock_imports, verify_transcript_invariance,
)
from hegel_machine.track_b.power_sim import (
    DELTA_NI, FAST_DRAWS, NI_METHOD, STRESSES, analytical_crossover, calibrate_type_i,
    crossover_power, empirical_bernstein_ucb, forced_plans, run_forced, run_scenario,
    train_periodic,
)
from hegel_machine.track_b.protocol import (
    ARM_LABELS, PROTOCOL_ID, Streams, session_plans, transition_matrix,
)
from hegel_machine.track_b.simulator import _STEP, calibrate_pilot, run2_mk2_profile, transmission


@dataclass(frozen=True)
class Candidate:
    batch_sizes: tuple[int, ...]
    batch_halves: tuple[int, ...]
    probe_angle_deg: float
    gate_initial_step: bool = True
    total_forced_deliveries: int = 16


CANDIDATES = {
    "C0_legacy_grid_gated": Candidate((1, 2, 4), (1, 1, 2, 4), 45.),
    "C1_k10_phi45": Candidate((1, 4, 10), (1, 1, 2, 10), 45.),
    "C2_k8_phi35": Candidate((1, 4, 10), (1, 1, 2, 8), 35.),
    "C3_k10_phi35": Candidate((1, 4, 12), (1, 1, 2, 10), 35.),
}
REGIMES = {"dc_1p5_m1": (.015, 1), "pwm_4p67_m4": (.0467, 4),
           "dc_1p0_m1": (.010, 1), "pwm_4p67_m6": (.0467, 6)}
PRIMARY = ("dc_1p5_m1", "pwm_4p67_m4")
SENSITIVITY = ("dc_1p5_m1", "dc_1p0_m1", "pwm_4p67_m6")
ALPHAS = (.30, .50, .65)
SIZES = (30, 40, 50)
CROSS_SIZES = (20, 30, 40)


@dataclass(frozen=True)
class Design:
    training: int
    core_planning: int
    forced_planning: int
    replicates: int
    forced_power_draws: int
    inference_draws: int


DESIGNS = {
    "fast": Design(10, 20, 16, 128, 100, 500),
    "full": Design(40, 200, 120, 2000, 1000, 10_000),
}


@dataclass
class CommandAudit:
    """Evaluator-only checks over executed paths, including fallback deliveries."""

    command_bound_deg: float
    imposed_deg: float
    deliveries: int = 0
    a_deliveries: int = 0
    max_abs_command_deg: float = 0.
    out_of_domain: int = 0
    inadmissible_proposals: int = 0
    single_slip_violations: int = 0

    def __call__(self, episode, states):
        self.inadmissible_proposals += episode.failures.policy_failures.count("inadmissible command")
        for row, state in zip(episode.history, states, strict=True):
            sign = int(state == "A_plus") - int(state == "A_minus")
            offset = sign * self.imposed_deg
            for p in row.commands:
                self.deliveries += 1
                self.max_abs_command_deg = max(self.max_abs_command_deg, abs(p))
                self.out_of_domain += int(abs(p) > self.command_bound_deg)
                if sign:
                    self.a_deliveries += 1
                    steps = round((p + offset) / _STEP) - round(p / _STEP)
                    self.single_slip_violations += int(abs(_STEP * steps - offset) >= 1e-12)


def _calibration(pilot, spec):
    m, d = pilot.model, pilot.diagnostics
    phi = m.probe_angle_deg
    response = transmission(np.array([0., m.d_match, -m.d_match, 0.]) - phi, m.k_ext)
    response[-1] *= m.alpha_hw
    return {
        "s_0": m.s0, "gamma_star": m.gamma, "tau_probe": m.probe_seconds, "model": asdict(m),
        "prediction": analytical_crossover(m, spec.batch_sizes, spec.total_forced_deliveries),
        "diagnostic_macros": d["diagnostic_macros"], "boot_seconds": d["boot_seconds"],
        "d_match_continuous_deg": d["d_match_continuous_deg"], "imposed_deg": d["imposed_deg"],
        "command_bound_deg": d["command_bound_deg"], "domain_at_least_35_deg": d["command_bound_deg"] >= 35,
        "min_four_state_gap": float(np.diff(np.sort(response)).min()),
        "probe_motor_steps": round(phi / _STEP), "probe_optical_deg": round(phi / _STEP) * _STEP,
        "timed_round_trip_deg_per_angle": 2 * phi, "ir_validation": d["ir_validation"],
    }


def _forced(pilot, spec, design, seed, streams, stress, audit):
    # Common random numbers across candidates. Held-out blocks never enter the planning law.
    planning = forced_plans(streams, design.forced_planning)
    held_out = forced_plans(streams, max(CROSS_SIZES))
    rng = np.random.default_rng([seed, 3])

    def evaluate(slots):
        return run_forced(
            pilot, slots, rng, design.inference_draws, batch_sizes=spec.batch_sizes,
            total_forced_deliveries=spec.total_forced_deliveries, gate_initial_step=spec.gate_initial_step,
            stress=stress, audit=audit,
        )

    law = evaluate(planning)
    powers = {str(n): crossover_power(law, n, seed, design.replicates, design.forced_power_draws,
                                      batch_sizes=spec.batch_sizes) for n in CROSS_SIZES}
    powered = next((n for n in CROSS_SIZES if powers[str(n)]["power_gate"]), None)
    result = evaluate(held_out[:powered or max(CROSS_SIZES)])
    result.update(candidates=powers, minimum_powered_N_cross=powered,
                  planning_outages=law["verified_outages"], planning_failed_prefixes=law["failed_prefix_blocks"])
    return result, law["billed_seconds"]


def _case(name, regime, alpha, stress, design, seed, tuning=None):
    spec = CANDIDATES[name]
    profile = run2_mk2_profile(*REGIMES[regime], alpha_hw=alpha, probe_angle_deg=spec.probe_angle_deg)
    pilot = calibrate_pilot(seed, profile=profile)
    calibration = _calibration(pilot, spec)
    audit = CommandAudit(calibration["command_bound_deg"], calibration["imposed_deg"])
    long_k = max(spec.batch_halves)
    options = dict(long_k=long_k, gate_initial_step=spec.gate_initial_step)
    ast_ok = audit_controller_no_clock_imports()
    invariant = verify_transcript_invariance(pilot, seed, **options)
    if not (ast_ok and invariant):
        raise RuntimeError(f"Controller isolation failed for {name} in {regime}")

    # Use the same nominal fit for every stress, including the wrong-prior stress.
    options.update(batch_sizes=spec.batch_sizes, audit=audit)
    halves = dict(batch_halves=spec.batch_halves, balance_second_half=True)
    if tuning is None:
        _, tuning = train_periodic(pilot, [seed, 1], design.training, **halves, **options)
    periodic = (tuning["period"], tuning["phase"])
    streams = Streams.from_seed([seed, 2])
    kernel = transition_matrix()
    manifest = {
        "changing": session_plans(streams, max(SIZES), kernel, **halves),
        "stationary": session_plans(streams, 10, np.eye(4), **halves),
        "planning": session_plans(streams, design.core_planning, kernel, **halves),
    }
    forced, bills = _forced(pilot, spec, design, seed, streams, stress, audit)
    powered = forced["minimum_powered_N_cross"]
    analysis_seed = int(np.random.default_rng([seed, 5]).integers(2**63))
    scenario = run_scenario(
        pilot, manifest, periodic, stress, analysis_seed, SIZES, design.replicates,
        design.inference_draws, bills, powered, benchmarks=False, **options,
    )
    if audit.out_of_domain or audit.inadmissible_proposals or audit.single_slip_violations:
        raise RuntimeError(f"Invalid commands for {name} in {regime}, {stress}: {audit}")
    for row in scenario["designs"].values():
        row["J_op"] = {arm: x["fixed_policy_J_op"]["1.0"] for arm, x in row["changing"].items()}
    return {
        "candidate": name, "noise_regime": regime, "profile": asdict(profile), "stress": stress,
        "deliveries_per_session": 2 * sum(spec.batch_halves), "long_k": long_k,
        "calibration": calibration, "periodic_training": tuning, "forced_crossover": forced,
        "core": scenario["designs"], "stationary": scenario["stationary"],
        "audit": {"controller_no_clock_imports": ast_ok, "transcript_invariant": invariant,
                  **asdict(audit)},
    }


def _gates(case, nulls):
    cross = case["forced_crossover"]
    for n, row in case["core"].items():
        power = row["power"]
        empirical = power["empirical_null"]["max_type_i"]
        spike = nulls[n]["sparse_spike_null"]["rate"]
        row["type_i"] = {"empirical_max": empirical, "sparse_spike": spike, "max": max(empirical, spike)}
        row["gates"] = {
            "joint_power": power["power_gate"], "empirical_type_i": empirical <= .055,
            "sparse_spike_type_i": spike <= .055, "gaussian_type_i": nulls[n]["type_i_gate"],
            "reversal": cross["passed"], "forced_power": cross["minimum_powered_N_cross"] is not None,
            "domain_at_least_35_deg": case["calibration"]["domain_at_least_35_deg"],
        }
        row["passed"] = all(row["gates"].values())


def _usd(row, combined=False):
    key = "including_forced_substudy" if combined else "core"
    return row["budget"].get(key, {}).get("p95_usd_with_reserve")


def _select(matrix):
    """Compare the worst regime at a common core N. Keep a failed screen explicit."""
    qualified, fallback = [], []
    # Only break exact ties in the objective in the order C3, C2, C1, C0.
    for preference, name in enumerate(reversed(CANDIDATES)):
        pair = matrix[name]
        cross = [case["forced_crossover"] for case in pair.values()]
        for n in (30, 40):
            rows = [case["core"][str(n)] for case in pair.values()]
            joint = min(row["power"]["lcb95"] for row in rows)
            if (all(row["passed"] for row in rows)
                    and all(c["minimum_powered_N_cross"] <= 30 for c in cross)):
                qualified.append((-joint, max(_usd(row, True) for row in rows), preference, name, n))
            if n == 40:
                # No qualification by substitution of another endpoint. This ranking
                # only chooses a diagnostic follow-up if the entire screen fails.
                forced = min(c["candidates"]["30"]["power"]["lcb95"] for c in cross)
                cost = max(_usd(row, True) or float("inf") for row in rows)
                fallback.append((-forced, -joint, cost, preference, name, n))
    name, n = min(qualified or fallback)[-2:]
    return {
        "winner": name if qualified else None, "part2_candidate": name, "N": n,
        "exploratory": not qualified,
        "rule": "Require all planning gates in both regimes at a common N ≤ 40 and powered "
                "N_cross ≤ 30 per regime. Maximize the smaller joint LCB, then minimize the larger "
                "combined p95 cost. Resolve exact ties in order C3, C2, C1, C0.",
        "fallback": "If none qualifies, explore the largest worst-regime forced LCB at 30, "
                    "then the joint LCB at 40, then lower powered combined cost.",
    }


def simulate(mode="fast", seed=20261218, workers=5):
    design = DESIGNS[mode]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def submit(name, regime, alpha=.50, stress="nominal", tuning=None):
            return pool.submit(_case, name, regime, alpha, stress, design, seed, tuning)

        jobs = {(name, r): submit(name, r) for name in CANDIDATES for r in PRIMARY}
        # The Gaussian benchmark and sparse-spike law depend on N alone.
        nulls = {str(n): calibrate_type_i(n, np.random.default_rng([seed, 6, n]), design.replicates)
                 for n in SIZES}

        def collect(job):
            case = job.result()
            _gates(case, nulls)
            return case

        matrix = {name: {r: collect(jobs[name, r]) for r in PRIMARY} for name in CANDIDATES}
        selection = _select(matrix)
        name = selection["part2_candidate"]
        selected = matrix[name]
        gains = {(r, a): submit(name, r, a) for r in SENSITIVITY for a in ALPHAS
                 if not (r in selected and a == .50)}
        stresses = {(r, s): submit(name, r, stress=s, tuning=selected[r]["periodic_training"])
                    for r in PRIMARY for s in STRESSES if s != "nominal"}
        stress = {r: {s: selected[r] if s == "nominal" else collect(stresses[r, s])
                      for s in STRESSES} for r in PRIMARY}
        alpha = {r: {f"{a:.2f}": collect(gains[r, a]) if (r, a) in gains else selected[r]
                     for a in ALPHAS} for r in SENSITIVITY}

    return {
        "protocol": PROTOCOL_ID, "mode": mode, "seed": seed, "live_calls": 0, "credits_spent": 0,
        "source": "Run-2 lt-aeon-dlpv standard v1.1", "arm_labels": ARM_LABELS,
        "design": {**asdict(design), "core_power_draws": FAST_DRAWS, "stationary_N": 10,
                   "N": SIZES, "N_cross": CROSS_SIZES, "ni_method": NI_METHOD, "delta_ni": DELTA_NI,
                   "tied_tracking_ucb95": {str(n): float(empirical_bernstein_ucb(np.zeros(n))) for n in SIZES}},
        "candidates": {name: asdict(spec) for name, spec in CANDIDATES.items()},
        "type_i_benchmarks": nulls, "part1": matrix, "selection": selection,
        "part2": {"stress": stress, "alpha_hw": alpha},
    }


def _money(value):
    return "—" if value is None else f"{value:.2f}"


def _power(rate, lower):
    return f"{rate:.4f} / {lower:.4f}"


def _decisions(row):
    return " / ".join("pass" if row["inference"][h]["passed"] else "fail" for h in ("H1", "H2", "H3a"))


def _robustness(case, n):
    cross = case["forced_crossover"]
    row = case["core"][str(n)]
    power = row["power"]
    forced = cross["candidates"]["30"]["power"]
    return [f"{case['calibration']['prediction']['K_star']:.3f}", cross["minimum_powered_N_cross"] or "—",
            _power(forced["rate"], forced["lcb95"]), "pass" if cross["passed"] else "fail",
            f"{power['h1_power']:.4f}", f"{power['component_power']['long_tracking_NI']:.4f}",
            _power(power["joint_power"], power["lcb95"]), f"{row['type_i']['max']:.2%}",
            _money(_usd(row)), _money(_usd(row, True))]


def summary(report):
    selection, design = report["selection"], report["design"]
    target, n = selection["part2_candidate"], selection["N"]
    pairs = [(name, regime, case) for name, pair in report["part1"].items()
             for regime, case in pair.items()]
    stress, gains = report["part2"]["stress"], report["part2"]["alpha_hw"]
    lines = ["# Track B Run-2 design recovery study", "",
             f"{report['protocol']} · {report['mode']} · seed {report['seed']} · offline only · "
             "zero live calls, network calls, credential reads or credits spent.", ""]

    def table(header, rows):
        lines.extend(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)])
        for row in rows:
            lines.append("| " + " | ".join(map(str, row)) + " |")
        lines.append("")

    if selection["exploratory"]:
        lines.append(f"**No candidate qualified.** Part 2 explores {target} at N = {n}.")
    else:
        lines.append(f"**{target} qualified at N = {n}.**")
    nominal = list(report["part1"][target].values())
    best = max(row["power"]["lcb95"] for _, _, c in pairs for row in c["core"].values())
    lines.extend(["", f"The highest joint H1+H2 power LCB across the nominal matrix was {best:.2%}. "
                  "For the Part 2 candidate, the nominal forced LCB at 30 blocks was "
                  + " and ".join(f"{c['forced_crossover']['candidates']['30']['power']['lcb95']:.2%} "
                                 f"in {c['noise_regime']}" for c in nominal) + "."])
    lines.extend(["", selection["rule"] + " " + selection["fallback"], ""])
    tied = design["tied_tracking_ucb95"]
    lines.extend([
        f"H2 requires a one-sided 95% tracking upper bound below {design['delta_ni']:.2f}. "
        f"With identical long-batch losses in every session, the empirical Bernstein bound is "
        f"{tied['30']:.4f}, {tied['40']:.4f} and {tied['50']:.4f} at N = 30, 40 and 50. "
        "At these sizes, G needs a large tracking advantage over R to pass.", "",
        "## Part 1 · Nominal comparison at assumed hardware gain 0.50", "",
        "All candidates price G's first opportunity. Each session has two four-request halves. "
        "Both halves have five early and five late long requests per Williams cycle. "
        "The forced paths always contain 16 deliveries including the aligned check.", "",
    ])
    table(["Candidate", "Forced K", "Half", "Deliveries", "Angle", "Timed round trip"],
          ([name, ", ".join(map(str, c["batch_sizes"])), ", ".join(map(str, c["batch_halves"])),
            2 * sum(c["batch_halves"]), f"{c['probe_angle_deg']:g}°", f"{2*c['probe_angle_deg']:g}°"]
           for name, c in report["candidates"].items()))

    rows = []
    for name, r, case in pairs:
        cal, audit = case["calibration"], case["audit"]
        macros = cal["diagnostic_macros"]
        rows.append([name[:2], r, f"{cal['s_0']:.5f}", f"{cal['tau_probe']:.5f}", f"{cal['gamma_star']:.5f}",
                     f"{cal['prediction']['K_star']:.4f}", f"{cal['min_four_state_gap']:.4f}",
                     f"{macros['one_sided']['accuracy']:.2%}", f"{macros['two_sided']['accuracy']:.2%}",
                     audit["single_slip_violations"], audit["out_of_domain"]])
    lines.extend(["### Calibrated diagnostic", "",
                  "Accuracy covers 128 held-out trials per macro, equally divided across four states. "
                  "The gap uses the fitted model at the commanded angle. A 35° command reaches "
                  "311 motor steps (34.9875°) and 45° reaches 400 steps. Timing uses commanded travel.", ""])
    table(["ID", "Noise", "s₀ (s)", "Probe (s)", "γ* (/s)", "K*", "Min gap", "One-sided",
           "Two-sided", "Slip errors", "Outside domain"], rows)

    lines.extend(["### Forced crossover", "",
                  "A(K) is mean J_op for DeferNow minus ProbeNow. A reversal requires the low-K upper "
                  "95% bound below zero, the high-K lower bound above zero and a positive high-minus-low "
                  "interaction. The independent evaluation uses the smallest powered N_cross, or 40 "
                  "descriptively if none qualifies.", ""])
    rows, costs = [], []
    for name, r, case in pairs:
        forced = case["forced_crossover"]
        values = list(forced["by_k"].values())
        rows.append([name[:2], r, forced["blocks"], *(f"{q['mean']:+.5f}" for q in values),
                     f"{values[0]['ucb95']:+.5f}", f"{values[-1]['lcb95']:+.5f}",
                     f"{forced['interaction']['mean']:+.5f}", "pass" if forced["passed"] else "fail"])
        cost_row = [name[:2], r, forced["minimum_powered_N_cross"] or "—"]
        for size in CROSS_SIZES:
            estimate = forced["candidates"][str(size)]
            rate = estimate["power"]
            cost_row.extend([_power(rate["rate"], rate["lcb95"]),
                             _money(estimate["budget"]["p95_usd_with_reserve"])])
        costs.append(cost_row)
    table(["ID", "Noise", "N_cross", "A(low)", "A(mid)", "A(high)", "Low UCB", "High LCB",
           "Interaction", "Reversal"], rows)
    lines.extend(["Paired power entries show the estimate / one-sided 95% Monte Carlo lower bound. "
                  "All USD amounts are reserve-inclusive p95 projections. A dash means no powered size.", ""])
    table(["ID", "Noise", "Min N_cross", "Power / LCB 20", "USD 20", "Power / LCB 30", "USD 30",
           "Power / LCB 40", "USD 40"], costs)

    lines.extend(["### Five-arm changing sessions", "",
                  "Lower J_op is better. H1 tests G against P, C and F jointly. H2 also requires lower "
                  "J_op and less short-batch diagnostic time than R plus long-batch tracking "
                  "noninferiority (NI). H3a compares C with G in ten stationary sessions.", ""])
    scores, power = [], []
    for name, r, case in pairs:
        for size, row in case["core"].items():
            key = [name[:2], r, size]
            p, null = row["power"], row["type_i"]
            scores.append([*key, *(f"{row['J_op'][a]:.5f}" for a in "GPFCR"), _decisions(row),
                           f"{row['inference']['H2']['long_loss']['ucb95']:.4f}"])
            power.append([*key, f"{p['h1_power']:.4f}", f"{p['component_power']['long_tracking_NI']:.4f}",
                          _power(p["joint_power"], p["lcb95"]), f"{null['empirical_max']:.2%}",
                          f"{null['sparse_spike']:.2%}", _money(_usd(row)), _money(_usd(row, True))])
    table(["ID", "Noise", "N", "G", "P", "F", "C", "R", "H1 / H2 / H3a", "NI UCB"], scores)
    lines.extend(["The Type I threshold is 5.5% for each null. Combined cost adds the minimum "
                  "powered forced size to N changing and ten stationary five-arm sessions.", ""])
    table(["ID", "Noise", "N", "H1 power", "NI power", "Joint / LCB", "Empirical max", "Spike",
           "Core USD", "Combined USD"], power)

    lines.extend([f"## Part 2 · {target} at N = {n}", "",
                  "Forced power uses a common 30 blocks. The reversal and combined cost use the "
                  "minimum powered size as in Part 1. Without a powered size, the reversal is "
                  "descriptive at 40 blocks and the combined cost is unavailable. "
                  "Stress applies to both core and forced sessions. "
                  "Periodic schedules stay fixed at their nominal fits.", ""])
    header = ["K*", "Min N_cross", "Forced / LCB 30", "Reversal", "H1 power", "NI power",
              "Joint / LCB", "Max Type I", "Core USD", "Combined USD"]
    table(["Noise", "Stress", *header],
          ([r, s, *_robustness(case, n)] for r, group in stress.items() for s, case in group.items()))
    lines.extend(["### Hardware gain uncertainty", "",
                  "The DC gain remains unmeasured. Each gain setting is recalibrated using the same "
                  "synthetic innovations. The command bound must reach 35° for hardware "
                  "qualification. A narrower simulated domain still enforces its own safety limit.", ""])
    table(["Noise", "Gain", "Bound (°)", *header],
          ([r, a, f"{case['calibration']['command_bound_deg']:.3f}", *_robustness(case, n)]
           for r, group in gains.items() for a, case in group.items()))
    high = [group["0.65"] for group in gains.values()]
    long_k = high[0]["long_k"]
    stars = [case["calibration"]["prediction"]["K_star"] for case in high]
    high_powers = [case["forced_crossover"]["candidates"]["30"]["power"]["lcb95"] for case in high]
    for label, groups in (("stress", stress), ("gain", gains)):
        cases = [c for g in groups.values() for c in g.values()]
        powered = sum(c["forced_crossover"]["candidates"]["30"]["power_gate"] for c in cases)
        joint = sum(c["core"][str(n)]["power"]["power_gate"] for c in cases)
        lines.extend([f"Of {len(cases)} {label} cases, {powered} reached the 80% forced power LCB "
                      f"at 30 blocks and {joint} reached the 80% joint LCB at N = {n}.", ""])
    lines.extend([
        f"At gain 0.65, analytical K* ranges from {min(stars):.2f} to {max(stars):.2f} "
        f"against core K_long = {long_k}. The smallest forced LCB at 30 blocks is "
        f"{min(high_powers):.4f}. "
        + ("Larger batches warrant a separate test. These runs cannot establish a required size."
           if max(stars) >= long_k or min(high_powers) < .8 else
           "The analytical crossover remains below K_long. It does not establish joint power."), "",
    ])
    # The two nominal cases and the primary 0.50 sensitivity are reused verbatim.
    audits = [c["audit"] for _, _, c in pairs]
    audits.extend(c["audit"] for group in stress.values() for s, c in group.items() if s != "nominal")
    audits.extend(c["audit"] for r, group in gains.items() for a, c in group.items()
                  if r not in PRIMARY or a != "0.50")
    lines.extend([
        "## Checks and interpretation", "",
        f"All {len(audits)} distinct simulations passed the controller AST and transcript replay checks. "
        f"Among {sum(a['a_deliveries'] for a in audits):,} angular-fault deliveries there were "
        f"{sum(a['single_slip_violations'] for a in audits)} slip violations. "
        f"Among {sum(a['deliveries'] for a in audits):,} executed commands there were "
        f"{sum(a['out_of_domain'] for a in audits)} outside the domain. The audit includes training, "
        "planning, evaluation, controls and forced interventions.", "",
        "The Run-2 lt-aeon-dlpv profile uses visible extinction 0.00352, 0.009854 s/degree, "
        "0.11917 s frame cadence, center −1.9125° and a random ±0.10° residual per session. "
        "Startup costs 26.6 s per session or six-path forced block. Combined p95 uses the "
        "resampled sum at USD 0.016/s divided by 0.85 for reserve.", "",
        f"Periodic tuning used {design['training']} sessions. The disjoint planning pools contained "
        f"{design['core_planning']} core and {design['forced_planning']} forced blocks. "
        f"Each power estimate uses {design['replicates']:,} trials with {design['core_power_draws']} "
        f"core and {design['forced_power_draws']:,} forced bootstrap draws. Held-out inference uses "
        f"{design['inference_draws']:,} draws. Exact binomial bounds describe Monte Carlo error "
        "conditional on these pools. Optical noise, drift, private IR and timing variability remain "
        "simulated. This study does not qualify hardware or authorize live use.", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=DESIGNS, default="fast")
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1 or args.seed < 0:
        parser.error("Use a nonnegative seed and positive worker count")
    report = simulate(args.mode, args.seed, args.workers)
    markdown = summary(report)
    if args.mode == "fast":
        print(json.dumps({**report, "summary_md": markdown}, allow_nan=False))
        return
    folder = ROOT / "workflow" / "01_p0_sim"
    folder.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(report, indent=2, allow_nan=False)
    (folder / "run2_redesign_study_report.json").write_text(encoded + "\n", encoding="utf-8")
    (folder / "run2_redesign_study_summary.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
