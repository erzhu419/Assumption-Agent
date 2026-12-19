"""Offline Track B Run-2 sensitivity replay. Fast mode prints JSON with embedded Markdown."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import partial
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
    audit_controller_no_clock_imports, progressive_leakage_check, verify_transcript_invariance,
)
from hegel_machine.track_b.power_sim import (
    FAST_DRAWS, analytical_crossover, crossover_power, forced_plans, run_forced,
    run_scenario, train_periodic,
)
from hegel_machine.track_b.protocol import (
    ARMS, ARM_LABELS, PROTOCOL_ID, Streams, session_plans, transition_matrix,
)
from hegel_machine.track_b.simulator import (
    _STEP, calibrate_pilot, run2_mk2_profile, transmission,
)


CASES = {
    "dc_1p0_m1": (.010, 1, 0.),
    "dc_1p5_m1": (.015, 1, 0.),
    "pwm_4p67_m4": (.0467, 4, 0.),
    "pwm_4p67_m6": (.0467, 6, 0.),
    "pwm_4p67_m9": (.0467, 9, 0.),
    "pwm_4p67_m6_rho15": (.0467, 6, .15),
}
CROSS_SIZES = (20, 30, 40)
COST_N_CROSS = 30


@dataclass(frozen=True)
class Design:
    training: int
    core_planning: int
    forced_planning: int
    replicates: int
    forced_power_draws: int
    inference_draws: int
    leakage_per_class: int


DESIGNS = {
    "fast": Design(10, 20, 16, 128, 100, 500, 48),
    "full": Design(40, 200, 120, 2000, 1000, 10_000, 2048),
}


def _audit_commands(pilot, plans, blocks):
    """Replay the five trial arms' executed commands against the declared geometry."""
    bound = pilot.diagnostics["command_bound_deg"]
    imposed = pilot.diagnostics["imposed_deg"]
    deliveries = outside = a_deliveries = violations = 0
    max_command = 0.
    for plan, block in zip(plans, blocks, strict=True):
        for arm in ARMS:  # Exclude the two offline benchmarks.
            batches = block["arms"][arm]["commands"]
            for state, commands in zip(plan.states, batches, strict=True):
                sign = int(state == "A_plus") - int(state == "A_minus")
                for p in commands:
                    deliveries += 1
                    max_command = max(max_command, abs(p))
                    outside += int(abs(p) > bound)
                    if sign:
                        a_deliveries += 1
                        # Independently check joint rounding against the signed slip.
                        shifted = round((p + sign * pilot.model.d_match) / _STEP)
                        slip = _STEP * (shifted - round(p / _STEP))
                        violations += int(abs(slip - sign * imposed) >= 1e-12)
    return dict(deliveries=deliveries, max_abs_command_deg=max_command, out_of_domain=outside,
                a_deliveries=a_deliveries, single_slip_violations=violations)


def _audit(pilot, profile, seed, per_class, fixed_sign):
    audited = audit_controller_no_clock_imports()
    invariant = verify_transcript_invariance(pilot, seed)
    if not audited or not invariant:
        raise RuntimeError("Controller isolation check failed")
    leakage = progressive_leakage_check(pilot, seed, per_class=per_class)
    result = dict(controller_no_clock_imports=audited, transcript_invariant=invariant,
                  aligned_stage="first_check", **leakage)
    d = pilot.diagnostics["imposed_deg"]
    e = profile.residual_center_error_deg
    gap = abs(transmission(d + e, profile.k_ext) - transmission(-d + e, profile.k_ext))
    result["fixed_sign_ideal_gap"] = float(gap)
    result["fixed_sign_gap_in_sd"] = float(gap / (profile.alpha_hw * profile.sigma_eff))
    # Hold the pilot fit, sessions and frame innovations fixed. The audit
    # still trains and evaluates on disjoint sessions for every variant.
    variants = {"zero": replace(profile, residual_center_error_deg=0.)}
    if fixed_sign:
        variants.update(fixed_plus=replace(profile, center_sign=1),
                        fixed_minus=replace(profile, center_sign=-1))
    result["aligned_controls"] = {}
    for name, variant in variants.items():
        diagnostics = {**pilot.diagnostics, "hardware_profile": asdict(variant)}
        check = progressive_leakage_check(replace(pilot, diagnostics=diagnostics), seed, per_class)
        result["aligned_controls"][name] = check["stages"]["first_check"]
    return result


def _case(name, *, seed, design):
    cv, m, rho = CASES[name]
    profile = run2_mk2_profile(cv, m, lag1_rho=rho)
    pilot = calibrate_pilot(seed, profile=profile)
    model = pilot.model
    prediction = analytical_crossover(model)

    # Each case replays the same independent training, planning and test slots.
    periodic, tuning = train_periodic(pilot, [seed, 1], design.training)
    streams = Streams.from_seed([seed, 2])
    kernel = transition_matrix()
    manifest = {
        "changing": session_plans(streams, 40, kernel),
        "stationary": session_plans(streams, 10, np.eye(4)),
        "planning": session_plans(streams, design.core_planning, kernel),
    }
    planning_slots = forced_plans(streams, design.forced_planning)
    held_out = forced_plans(streams, max(CROSS_SIZES))
    analysis = Streams.from_seed([seed, 3])
    planning = run_forced(pilot, planning_slots, analysis.analysis, design.inference_draws)
    candidates = {str(n): crossover_power(planning, n, seed, design.replicates,
                                           design.forced_power_draws) for n in CROSS_SIZES}
    powered = next((n for n in CROSS_SIZES if candidates[str(n)]["power_gate"]), None)
    forced = run_forced(pilot, held_out[:powered or max(CROSS_SIZES)], analysis.analysis,
                        design.inference_draws)
    forced.update(minimum_powered_N_cross=powered, candidates=candidates)
    # Price the same 30-block addition even if no crossover size qualifies.
    # This is a cost comparison independent of the observed sign or power.
    replay = run_scenario(
        pilot, manifest, periodic, "nominal", int(analysis.analysis.integers(2**63)), (40,),
        design.replicates, design.inference_draws, planning["billed_seconds"], COST_N_CROSS,
    )
    scenario = replay["designs"]["40"]
    arms = {}
    for arm in "GPFCR":
        row = scenario["changing"][arm]
        arms[arm] = dict(J_op=row["fixed_policy_J_op"]["1.0"], tracking_loss=row["tracking_loss"],
                         operational_s=row["operational_seconds"], diagnostic_s=row["diagnostic_seconds"],
                         probes=row["probes"], failed_deliveries=row["failed_deliveries"],
                         reference_failures=row["reference_failures"])
    best = min("PFCR", key=lambda arm: arms[arm]["J_op"])
    audit = _audit(pilot, profile, int(analysis.environment.integers(2**62)),
                   design.leakage_per_class, name == "dc_1p0_m1")
    audit["changing_commands"] = _audit_commands(pilot, manifest["changing"], replay["raw"]["changing"])
    return {
        "profile": asdict(profile),
        "calibration": {
            "s_0": model.s0, "tau_probe": model.probe_seconds, "gamma_star": model.gamma,
            "sigma_eff": profile.sigma_eff, "model": asdict(model), "prediction": prediction,
            "diagnostic_macros": pilot.diagnostics["diagnostic_macros"],
            "washout_seconds": pilot.diagnostics["washout_seconds"],
            "ir_validation": pilot.diagnostics["ir_validation"],
            "boot_seconds": pilot.diagnostics["boot_seconds"],
            "d_match_continuous_deg": pilot.diagnostics["d_match_continuous_deg"],
            "imposed_deg": pilot.diagnostics["imposed_deg"],
            "command_bound_deg": pilot.diagnostics["command_bound_deg"],
            "routine_seconds": pilot.diagnostics["routine_seconds"],
            "timing_assumptions": pilot.diagnostics["synthetic_timing_assumptions"],
        },
        "forced_crossover": forced,
        "core": {
            "N": 40, "stationary_N": 10, "arms": arms, "best_baseline": best,
            "G_beats_all": arms["G"]["J_op"] < arms[best]["J_op"],
            "inference": scenario["inference"], "power": scenario["power"],
            "budget": scenario["budget"], "periodic_training": tuning,
        },
        "audit": audit,
    }


def simulate(mode="fast", seed=20261218, workers=5):
    design = DESIGNS[mode]
    execute = partial(_case, seed=seed, design=design)
    if workers == 1:
        cases = {key: execute(key) for key in CASES}
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(CASES))) as pool:
            cases = dict(zip(CASES, pool.map(execute, CASES), strict=True))
    return {
        "protocol": PROTOCOL_ID, "mode": mode, "seed": seed, "live_calls": 0, "credits_spent": 0,
        "source": "lt-aeon-dlpv standard v1.1, L0-v2.1 eb9c3710-d456-4b8c-add6-81cb8f90aa05",
        "design": {**asdict(design), "core_power_draws": FAST_DRAWS, "cost_N_cross": COST_N_CROSS},
        "arm_labels": ARM_LABELS, "cases": cases,
    }


def _usd(core, combined=False):
    key = "including_forced_substudy" if combined else "core"
    return core["budget"][key]["p95_usd_with_reserve"]


def summary(report):
    cases, design = report["cases"], report["design"]
    reversals = sum(c["forced_crossover"]["passed"] for c in cases.values())
    wins = sum(c["core"]["G_beats_all"] for c in cases.values())
    commands = [c["audit"]["changing_commands"] for c in cases.values()]
    center = cases["dc_1p0_m1"]["profile"]["calibrated_center_deg"]
    lines = [
        "# Track B Run-2 hardware sensitivity", "",
        f"{report['protocol']} · {report['mode']} replay · seed {report['seed']}. "
        "Offline simulation with zero live calls and zero credits spent.",
        f"Hardware inputs come from {report['source']}. The DC outcomes remain hypothetical.",
        "",
        f"**{reversals} of {len(cases)} cases passed the forced sign reversal.** "
        f"Hegel-Live had lower mean J_op than all four baselines in **{wins} of {len(cases)}** cases.",
        "", f"Across the five arms in changing sessions, {sum(c['single_slip_violations'] for c in commands):,} "
        f"of {sum(c['a_deliveries'] for c in commands):,} A± deliveries violated single-slip invariance. "
        f"{sum(c['out_of_domain'] for c in commands):,} of {sum(c['deliveries'] for c in commands):,} "
        f"commands exceeded the symmetric bounds for the {center:+.4f}° motor center.",
        "", "The synthetic VIS and IR phases coincide. L2 hardware qualification evaluates the "
        "measured 0.604° VIS–IR phase separation, which this replay excludes.",
        "", "## Calibration and forced diagnostic value", "",
        "A(K) is mean J_op for DeferNow minus ProbeNow. Positive values favor probing. "
        "A reversal requires the upper 95% bound at K = 1 below zero and the lower 95% "
        "bound at K = 4 above zero. K* is the analytical prediction before policy evaluation. "
        "Probe time is the median for the least expensive validated macro, including restoration.",
        "",
        "| Case | Effective CV | s₀ (s) | Probe (s) | γ* (/s) | K* | A(1) | A(2) | A(4) | Reversal |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, case in cases.items():
        cal, cross = case["calibration"], case["forced_crossover"]
        effects = " | ".join(f"{cross['by_k'][k]['mean']:+.6f}" for k in ("1", "2", "4"))
        lines.append(f"| {name} | {cal['sigma_eff']:.4%} | {cal['s_0']:.6f} | {cal['tau_probe']:.6f} "
                     f"| {cal['gamma_star']:.6f} | {cal['prediction']['K_star']:.6f} | {effects} "
                     f"| {cross['passed']} |")
    if all(c["calibration"]["model"]["primitive"] == "one_sided" for c in cases.values()):
        lines.extend(["", "All six calibrations selected the one-sided +45° probe."])
    lines.extend([
        "", "## Power and reserve-inclusive p95 costs", "",
        "The smallest N_cross among 20, 30 and 40 with a one-sided 95% power lower bound ≥ 0.80 determines "
        "the independent forced evaluation. If none qualifies, the 40-block evaluation is descriptive. "
        "Power and cost columns below use 30 forced blocks for a common comparison.",
        "",
        "| Case | Minimum N_cross | Power at 30 | 95% LCB | Forced USD | Core USD | Combined USD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for name, case in cases.items():
        cross, core = case["forced_crossover"], case["core"]
        at30 = cross["candidates"][str(COST_N_CROSS)]
        lines.append(f"| {name} | {cross['minimum_powered_N_cross'] or 'None'} "
                     f"| {at30['power']['rate']:.4f} | {at30['power']['lcb95']:.8f} "
                     f"| {at30['budget']['p95_usd_with_reserve']:.2f} | {_usd(core):.2f} "
                     f"| {_usd(core, True):.2f} |")
    lines.extend([
        "", "Core includes 40 changing and 10 stationary five-arm sessions. Combined adds 30 "
        "six-path sessions and uses the p95 of the resampled sum. Each session pays one 26.6 s boot "
        "on the billing ledger only. Costs assume USD 0.016 per second divided by 0.85 for reserve.",
        "", "### Savings from single-frame DC", "",
        "| PWM alternative | Core USD saved at 1% | Combined USD saved at 1% "
        "| Core USD saved at 1.5% | Combined USD saved at 1.5% |", "|---|---:|---:|---:|---:|",
    ])
    for name, case in cases.items():
        if case["profile"]["averaging_m"] > 1:
            savings = [_usd(case["core"], combined) - _usd(cases[dc]["core"], combined)
                       for dc in ("dc_1p0_m1", "dc_1p5_m1") for combined in (False, True)]
            lines.append(f"| {name} | " + " | ".join(f"{v:.2f}" for v in savings) + " |")
    lines.extend([
        "", "## Five-arm comparison", "",
        "Lower J_op is better. H1 compares G with P, C and F. H2 requires H1, two advantages "
        "over R and long-batch tracking noninferiority. H3a uses the ten stationary controls. "
        "Joint power covers H1 and H2 conditional on the simulated planning pool.",
        "", "| Case | G J_op | Best baseline | Baseline J_op | H1 | H2 | H3a | Joint power | 95% LCB |",
        "|---|---:|---|---:|---|---|---|---:|---:|",
    ])
    for name, case in cases.items():
        core = case["core"]
        best, arms, power = core["best_baseline"], core["arms"], core["power"]
        passed = " | ".join(str(core["inference"][h]["passed"]) for h in ("H1", "H2", "H3a"))
        lines.append(f"| {name} | {arms['G']['J_op']:.6f} | {best} | {arms[best]['J_op']:.6f} "
                     f"| {passed} | {power['joint_power']:.4f} | {power['lcb95']:.4f} |")
    tuning = [case["core"]["periodic_training"] for case in cases.values()]
    if all((t["period"], t["phase"]) == (9, 8) for t in tuning):
        lines.extend(["", "Periodic-Opt selected the no-probe schedule in every case. "
                      "F and P therefore used the same policy in different randomized periods. "
                      "Their small score differences reflect timing and observation noise."])
    lines.extend([
        "", "### Per-delivery means in changing sessions", "",
        "| Case | Arm | J_op | Tracking loss | Operational s | Diagnostic s | Failed deliveries |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for name, case in cases.items():
        for arm, row in case["core"]["arms"].items():
            lines.append(f"| {name} | {ARM_LABELS[arm]} | {row['J_op']:.6f} | {row['tracking_loss']:.6f} "
                         f"| {row['operational_s']:.6f} | {row['diagnostic_s']:.6f} "
                         f"| {row['failed_deliveries']} |")

    dc = cases["dc_1p0_m1"]["audit"]
    controls = dc["aligned_controls"]
    observed = dc["stages"]["first_check"]["qda"]
    lines.extend([
        "", "## Can one aligned observation reveal the fault?", "",
        "Three-class chance accuracy is 33.33%. Signed A accuracy has a 50% chance level. "
        "The first check contains an independent task preview and one averaged visible reading. "
        "All six controller AST and transcript replay checks passed.",
        "",
        f"At 1% CV, a consistent 0.10° residual gives an ideal A+ versus A− gap of "
        f"{dc['fixed_sign_ideal_gap']:.5f} aligned units ({dc['fixed_sign_gap_in_sd']:.2f} SD). "
        f"QDA reached {observed['balanced_accuracy']:.2%} with a random sign per session "
        f"and {controls['zero']['qda']['balanced_accuracy']:.2%} at zero error. "
        "A random sign exchanges the two angular classes across sessions and can conceal "
        "a persistent bias. The fixed-sign controls keep the same calibration and random draws.",
        "", "| Centering at 1% CV | Calibrated | QDA | QDA signed A |",
        "|---|---:|---:|---:|",
    ])
    for label, stage in (("Zero", controls["zero"]), ("Random ±0.10°", dc["stages"]["first_check"]),
                         ("Fixed +0.10°", controls["fixed_plus"]), ("Fixed −0.10°", controls["fixed_minus"])):
        lines.append(f"| {label} | {stage['calibrated']['balanced_accuracy']:.2%} "
                     f"| {stage['qda']['balanced_accuracy']:.2%} | {stage['qda']['signed_A_accuracy']:.2%} |")
    lines.extend([
        "", "Motor rounding and gain calibration can separate A from B even at zero error. "
        "The comparison below changes only the residual angle after calibration.",
        "", "| Case | Continuous match | Imposed slip | Command bound | Zero-error QDA | Random ±0.10° QDA |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, case in cases.items():
        audit = case["audit"]
        zero = audit["aligned_controls"]["zero"]["qda"]["balanced_accuracy"]
        random_sign = audit["stages"]["first_check"]["qda"]["balanced_accuracy"]
        cal = case["calibration"]
        lines.append(f"| {name} | {cal['d_match_continuous_deg']:.6f}° | {cal['imposed_deg']:.4f}° "
                     f"| ±{cal['command_bound_deg']:.6f}° "
                     f"| {zero:.2%} | {random_sign:.2%} |")
    lines.extend([
        "", f"Each entry below gives calibrated / QDA balanced accuracy over {dc['held_out_sessions']:,} "
        "held-out sessions per case. The ±2° moves are scored operating actions. The final column "
        "includes the active diagnostic.",
        "", "| Case | Metadata | Aligned | 2 aligned | 3 aligned | 4 aligned | +2° | ±2° | Probe |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, case in cases.items():
        stages = case["audit"]["stages"]
        scores = [" / ".join(f"{stages[key][method]['balanced_accuracy']:.4f}"
                             for method in ("calibrated", "qda"))
                  for key in ("metadata", "first_check", "passive_2", "passive_3", "passive_history",
                              "dual_plus_two", "dual_control", "active_probe")]
        lines.append(f"| {name} | " + " | ".join(scores) + " |")
    lines.extend([
        "", "## Replay assumptions", "",
        "- The simulator rounds the command before adding the fixed slip in 0.1125° steps. "
        "It resolves half-step ties before applying either slip sign. The symmetric command bound "
        "reserves the larger of the continuous match and imposed slip plus the absolute motor center.",
        "- Extinction ratios are 0.00352 visible and 0.00648 IR. The assumed detector gain is 0.50. "
        "ADC scales, private IR noise, drift, latency jitter and administration remain synthetic.",
        "- Both motors use the pol_1 estimate of 0.009854 s/degree. The healthy L4 timing trace "
        "alternates alignment and ±35°. Each command pays 0.25 s plus a 0.11917 s first frame. "
        "Each extra frame adds exactly 0.11917 s per delivery or diagnostic angle. "
        "Restoration pays return travel, a command and one timing frame.",
        "- Effective CV uses the finite AR(1) mean variance before ADC rounding. The final PWM case "
        "uses lag-one correlation 0.15. Other cases use independent innovations.",
        f"- Periodic tuning used {design['training']} sessions. Planning used {design['core_planning']} "
        f"core and {design['forced_planning']} forced sessions, separate from evaluation. "
        f"Power uses {design['replicates']:,} Monte Carlo trials with {design['forced_power_draws']:,} "
        f"forced and {design['core_power_draws']} core inner draws. Observed intervals use "
        f"{design['inference_draws']:,} whole-session bootstrap draws.",
        "- This sensitivity analysis does not qualify hardware or authorize a live run.", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=DESIGNS, default="fast")
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--no-write", action="store_true", help="Print JSON and embedded Markdown only")
    args = parser.parse_args()
    if args.seed < 0 or args.workers < 1:
        parser.error("Use a nonnegative seed and positive worker count")
    report = simulate(args.mode, args.seed, args.workers)
    markdown = summary(report)
    if args.mode == "fast" or args.no_write:
        print(json.dumps({**report, "summary_md": markdown}, allow_nan=False))
    else:
        encoded = json.dumps(report, indent=2, allow_nan=False)
        folder = ROOT / "workflow" / "01_p0_sim"
        folder.mkdir(exist_ok=True, parents=True)
        (folder / "run2_hardware_sensitivity_report.json").write_text(encoded + "\n", encoding="utf-8")
        (folder / "run2_hardware_sensitivity_summary.md").write_text(markdown, encoding="utf-8")
        print(markdown)


if __name__ == "__main__":
    main()
