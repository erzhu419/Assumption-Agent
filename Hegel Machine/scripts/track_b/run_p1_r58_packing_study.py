"""Rebuild the offline Turn 17 cost and power screen from sealed local evidence."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json

import numpy as np

from hegel_machine.track_b.p0_closure import (
    CHILD_DIR, PILOT_DIR, build_p0_closure, price_wait_variants, validate_inactive_p1_ledger,
)
from hegel_machine.track_b.p1_planning import (
    ADAPTIVE, LOCKED, PACKING, PAIR_RISK, REQUEST_FLOOR_S, P1Design, engineering_bridge,
    fresh_path_cost, packing_cost, verify_packing_csv,
)
from hegel_machine.track_b.p1_study import ASSUMPTIONS, STRESSES, run_comparison
from hegel_machine.track_b.simulator import load_engineering_planning_import

REF = PILOT_DIR / "attachments_gpt_trackb_r17b"
CSV = REF / "TrackB_Turn17_Packing.csv"
SCREEN = REF / "TrackB_Turn17_Bundle_extracted/TrackB_Turn17_Screen.json"
OUTPUT = PILOT_DIR / "78_r58_packing_and_cost_report"


def checked_inputs():
    closure = build_p0_closure()
    directory = PILOT_DIR / "closures"
    if json.loads((directory / "p0_optical_closure_v1.json").read_bytes()) != closure:
        raise ValueError("Published P0 closure differs from local verification")
    ledger = json.loads((directory / "p1_budget_ledger_inactive_v1.json").read_bytes())
    validate_inactive_p1_ledger(ledger)
    variants = price_wait_variants()
    engineering = load_engineering_planning_import(PILOT_DIR / CHILD_DIR / "pilot_calibration.json")
    reference = json.loads(SCREEN.read_bytes())
    checks = reference["checks"]
    if (reference["calibration_sha256"] != engineering.calibration_sha256
            or reference["commit"] != closure["executed_commit"]
            or checks["n_grid_entries_checked"] != engineering.n_grid_entries_checked
            or checks["session"] != engineering.session_id):
        raise ValueError("Inconsistent Turn 17 provenance")
    np.testing.assert_allclose(
        [engineering.s_0, engineering.gamma_star, engineering.s_base, engineering.delta_ell_phys,
         engineering.delta_ell_observed, engineering.K_star_phys, engineering.K_star_movement],
        [checks["s0"], checks["gamma"], checks["base"], checks["physical"], checks["observed"],
         checks["curves"]["one_sided_delta_ell_phys"]["K_star"], checks["movement_adjusted_Kstar"]],
        atol=1e-11, rtol=1e-11)
    rows = verify_packing_csv(CSV)
    return engineering, dict(
        scope="Exploratory offline primary comparisons only", qualified_for_p1=False, authorized=False,
        network_calls=0, credits_spent=0, closure=closure, ledger=ledger, wait_variants=variants,
        engineering=asdict(engineering), packing_rows_verified=rows, packing_sha256=sha256(CSV.read_bytes()).hexdigest(),
        engineering_bridge=engineering_bridge(), fresh_locked_separate_paths=fresh_path_cost((2, 3), 48),
        imputed_scenario_labels=ASSUMPTIONS,
    )


def economy_costs(m):
    """Three Turn 17b four-request, zero-extra-wait Risk 1 sensitivities."""
    return {
        label: packing_cost(m, device_assumption=device, requests_per_pair=4, overhead_s_per_request=h)
        for label, device, h in (("nominal", "nominal_model_mean", 1.6),
                                 ("slow", "slow_model_mean", 1.6),
                                 ("conservative_overhead", "nominal_model_mean", REQUEST_FLOOR_S))
    }


def compare(engineering, options):
    designs = {"A": P1Design(ADAPTIVE), **{f"B m={m}": P1Design(LOCKED, m) for m in PACKING}}
    rows = {}
    for name, design in designs.items():
        row = run_comparison(engineering, design, **options)
        m = design.pairs_per_booking
        row["cost"] = fresh_path_cost() if design.adaptive else packing_cost(m)
        row["pair_risk_cost"] = None if design.adaptive else packing_cost(m, risk_model=PAIR_RISK)
        if not design.adaptive:
            row["compressed_cost_only"] = packing_cost(m, requests_per_pair=4)
            row["economy_costs"] = economy_costs(m)
        rows[name] = row
    return rows


def render(report):
    opts = report["simulation"]
    closure = report["closure"]
    e = report["engineering"]
    rows = report["comparisons"]
    adaptive = rows["A"]["stresses"]
    two, four = rows["B m=2"], rows["B m=4"]
    screened = sum(row["passes_all_screening_gates"] for row in rows.values())
    risk1_saving = two["cost"]["with_400_bridge_incl_reserve"] - four["cost"]["with_400_bridge_incl_reserve"]
    risk2_extra = (four["pair_risk_cost"]["with_400_bridge_incl_reserve"]
                   - two["pair_risk_cost"]["with_400_bridge_incl_reserve"])
    lines = [
        "# Turn 17 offline packing and cost study", "",
        "**Hold P1.** This exploratory screen grants no spending or hardware authority. "
        "No network calls or purchases were made. No design was locked.", "",
        f"Custody is {closure['archive_verification_status']} across {closure['verified_file_count']}/68 files "
        f"in ten generations. Runner source status is `{closure['runner_source_verification_status']}`. "
        "P0 used all 1,000 gross credits and 516 net. Reset refunds of 120 give "
        "880 effective gross for audit. The final debit was 130 − 76 = 54. "
        "The wallet moved from 538 to 484. The separate inactive P1 ledger permits zero reservations.", "",
        "## What changes with packing", "",
        f"Moving from two to four pairs saves {risk1_saving} credits under booking-level risk. "
        f"It costs {risk2_extra} more under pair-level risk and halves the number of independent "
        "bookings. With eight pairs, only six bookings remain, or three independent days under day clustering. "
        f"Across all stresses, {screened} of {len(rows)} plans passed both screens.", "",
        f"Adaptive A(1) averaged {adaptive['nominal']['mean_effect'][0]:+.4f} under nominal conditions "
        f"and {adaptive['doubled_noise_drift']['mean_effect'][0]:+.4f} under doubled noise and drift. "
        f"The fitted K=1 safeguard requires an estimated effect below −{rows['A']['guard'][0]:.4f} "
        "even before considering the bootstrap limit. The reported power measures a joint sign claim. "
        "A successful locked comparison would answer a different question about continued alignment.", "",
        "## Conservative funding and power", "",
        f"All {report['packing_rows_verified']} CSV cases matched exactly. Design B uses five requests per pair. "
        "The main rows use "
        f"{REQUEST_FLOOR_S} s per request, 24 s per locked pair or 12 s per adaptive path, "
        "4 s conditioning per path and zero incremental waits. This last assumption leaves washout unknown. "
        "Credits include the 400 bridge and 15% reserve. Risk 1 loses 5% of bookings. "
        "Risk 2 loses a whole booking on any of its independent 5% pair failures.", "",
        "| Plan | Bookings | Extra slots R1 / R2 | Credits R1 / R2 | R1 gap after 484 | Nominal power | Slow power (lower 95%) | Slow Type I low / high | Slow effective N low / high |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in rows.items():
        nominal, slow = (result["stresses"][s] for s in ("nominal", "slow_tail_timing"))
        cost, risk = result["cost"], result["pair_risk_cost"]
        low, high = slow["effective_n_by_endpoint"]
        p, b = slow["power"], slow["boundary_type_i"]
        f2 = risk["extra_booking_count_p95"] if risk else "—"
        c2 = risk["with_400_bridge_incl_reserve"] if risk else "—"
        lines.append(f"| {name} | {result['bookings']} | {cost['extra_booking_count_p95']} / {f2} "
                     f"| {cost['with_400_bridge_incl_reserve']} / {c2} | {cost['topup_if_484_available']} "
                     f"| {nominal['power']['rate']:.2%} | {p['rate']:.2%} ({p['lcb95']:.2%}) "
                     f"| {b['low_zero']['rate']:.2%} / {b['high_zero']['rate']:.2%} | {low:.1f} / {high:.1f} |")
    lines.extend([
        "", "A estimates adaptive A(K) from 24 matched blocks of four fresh sessions. The scored prefix "
        "is followed by a K-batch and 15−K feedback decisions. Minimum requests are 16, 17, 5 and 6. "
        "Later probes are billed in simulation and excluded from the illustrative caps. "
        "B estimates D_lock(K) from 48 paired 12-delivery paths. Both arms have independent scored prefixes. "
        "Only the diagnostic arm classifies once and applies a fixed remedy. K=1 and 12 share the same "
        "path. K=4, 5 and 6 are descriptive. Both contrasts use the comparator minus intervention "
        "loss plus charged device time divided by 16. Their scientific interpretations differ.", "",
        "B m=1 uses one fresh booking per pair. m=2 is the proposed default, m=4 the economy comparison "
        "and m=8 stress only. The additional 96-opening locked comparator costs "
        f"{report['fresh_locked_separate_paths']['with_400_bridge_incl_reserve']} credits under Risk 1. "
        "Five submissions per pair remain the default. A four-request price assumes the prefix and "
        "probe can share one submission without an intervening decision. Both paths wait for release "
        "before any committed service.", "",
        "Caps include 5 s pre-opening, 27 s boot and 6 s cleanup once per session. The p95 count of "
        "losses uses the negative binomial with success probability 0.95 or 0.95^m. "
        "The conditional financing examples charge every extra slot at full cap. They cannot establish "
        "a joint p95 liability, actual debit, sufficient liquidity or admission. The 1.6 s and model-mean "
        "rows are sensitivities. The 520 bridge is an alternative to 400. Neither includes Wind or five arms.", "",
        "### Four-request economy sensitivity", "",
        "The first two price columns allow 1.6 s per request. The third keeps the nominal modeled "
        "device time and restores the 4.48349 s planning floor. All prices use Risk 1, zero extra wait, "
        "the 400-credit bridge and 15% reserve. Compression remains conditional on safety and release "
        "timing. The power calculations use the five-request design.", "",
        "| Plan | 4 requests, 5.109 s | 4 requests, 8.570 s | 4 requests, 5.109 s at planning floor | 5 requests, 24 s at planning floor |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, result in rows.items():
        if "economy_costs" in result:
            prices = [*result["economy_costs"].values(), result["cost"]]
            lines.append(f"| {name} | " + " | ".join(f"{p['with_400_bridge_incl_reserve']:,}" for p in prices) + " |")
    lines.extend([
        "", "## Funded replacement sensitivity under Risk 1", "",
        "The zero-replacement diagnostic requires every original booking to succeed. The funded "
        "scenarios preassign the priced extra slots to missing bookings in original calendar order. "
        "Each slot can fail independently with probability 5%. If any assigned booking is still missing "
        "after the last reserve, the trial counts as no claim for power and both nulls. Completed "
        "observations remain in the accounting. No automatic retries occur.", "",
        "Exact completion uses the negative-binomial CDF. The simulated completion and unconditional "
        "joint rejection rates use the same slot losses for nominal and slow timing. Parentheses show "
        "one-sided 95% lower bounds on simulated power. The size columns give the worst simulated "
        "boundary rate. These estimates assume independent, identically distributed matched replacements "
        "without added day, admission or spending constraints. Risk 2 remains a funding sensitivity.", "",
        "| Plan | Bookings + reserve | No reserve completed | Exact funded completion | Simulated funded completion | Exhausted trials | Nominal power (lower) | Slow power (lower) | Worst size nominal / slow |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, result in rows.items():
        stresses = result["stresses"]
        bare = stresses["exogenous_5pct_failure"]
        nominal = stresses["exogenous_5pct_funded_reserve"]
        slow = stresses["slow_tail_5pct_funded_reserve"]
        audit = nominal["missing"]
        lines.append(f"| {name} | {result['bookings']} + {audit['extra_booking_count_p95']} "
                     f"| {bare['completion_rate']:.2%} | {audit['model_completion_probability']:.2%} "
                     f"| {nominal['completion_rate']:.2%} | {audit['reserve_exhausted_trials']} "
                     f"| {nominal['power']['rate']:.2%} ({nominal['power']['lcb95']:.2%}) "
                     f"| {slow['power']['rate']:.2%} ({slow['power']['lcb95']:.2%}) "
                     f"| {nominal['boundary_type_i']['max_type_i']:.2%} / {slow['boundary_type_i']['max_type_i']:.2%} |")
    lines.extend([
        "", "## Stress results", "",
        f"Seed {opts['seed']}, {opts['replicates']} outer trials, {opts['draws']} paired bootstrap-t draws, "
        f"{opts['pool_blocks']} adaptive validation blocks per distinct sensor or policy law. "
        "Adaptive power is conditional on finite pools of randomized Williams squares. Locked paths use "
        "fresh simulation conditional on one balanced randomized calendar per stress and stage. "
        "All assumptions are exploratory. The JSON records the frozen fingerprints, stress inputs, "
        "timing, classified floor events, partial paths, conditional full-data results and Monte Carlo limits.", "",
        "Whole bookings are resampled within strata defined by fault and treatment-order composition, "
        "intact four-session blocks for A, and "
        "whole balanced days under day effects. Both endpoints share each draw and retain 1:1:2 fault "
        "weights. Effective N divides pooled within-fault variance by trial-mean variance at each endpoint. "
        "It can exceed the pair count under balancing. The cluster count controls resampling.", "",
        "One-sided lower limits on (−effect₁, effect₁₂) must both exceed zero. Safeguards take the "
        "componentwise maximum 97.5th percentile of centered errors in disjoint nominal, doubled and slow "
        "training runs. Boundary checks translate each empirical mean to zero and preserve the other margin. "
        "The size screen uses the worst marginal, one-margin joint or corner rejection. Screens require "
        "a one-sided exact power lower bound ≥80% and size ≤5.5%. These fast draws and translated nulls "
        "cannot establish confirmatory calibration. Incomplete calendars count as no claim, with no automatic "
        "replacement. The power column excludes timing admission. The adjusted column also counts any "
        "booking cap excess or request reaching 54 s as unsuccessful. This leaves a modeled 6 s watchdog "
        "margin. Only the two funded scenarios use the preassigned reserve slots.", "",
        "| Stress | Plan | Clusters | Complete | Power | Lower 95% | Adjusted | Low null | High null | Worst size | Pass both |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for stress in STRESSES:
        for name, result in rows.items():
            s = result["stresses"][stress]
            p, b = s["power"], s["boundary_type_i"]
            passed = "yes" if s["power_gate"] and s["size_gate"] else "no"
            lines.append(f"| {stress} | {name} | {s['independent_clusters']} | {s['completion_rate']:.2%} "
                         f"| {p['rate']:.2%} | {p['lcb95']:.2%} | {s['admission_adjusted_power']['rate']:.2%} "
                         f"| {b['low_zero']['rate']:.2%} "
                         f"| {b['high_zero']['rate']:.2%} | {b['max_type_i']:.2%} | {passed} |")
    lines.extend(["", "### Imputed sensitivities", ""])
    lines.extend(f"- **{label}** — {detail}." for label, detail in ASSUMPTIONS.items())
    lines.extend([
        "", "## Interrupted C3-v5 engineering evidence", "",
        f"The {e['custody_verification_mode']} import checked {e['n_grid_entries_checked']} grid entries, "
        "three ordered traces, 51 rows and 339 operations. "
        f"s₀ = {e['s_0']}, γ* = {e['gamma_star']} and the motion-adjusted service intercept is {e['s_base']} s. "
        f"One- and two-sided times are {e['tau_one_sided']} and {e['tau_two_sided']} s. "
        f"Physical and observed benefits are {e['delta_ell_phys']} and {e['delta_ell_observed']}. "
        f"The one-sided physical crossing is {e['K_star_phys']}. Including the remedy move gives "
        f"{e['K_star_movement']}. Neither is an adaptive power calculation.", "",
        "The historical UserError remains `unattributed_provider_error`. No provider cause or motor "
        "outcome can be inferred. No validated washout histories returned. L2 reference, paired timing "
        "and reset qualification remain missing. The original wire had 120 SET and 21 MSR operations. "
        "The full operation and wire digests, response positions and score windows are in the JSON.", "",
        "| Fourth request | Requests | Ops | Frames | Waits | Wait s | Baseline s | Stressed s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key, v in report["wait_variants"].items():
        lines.append(f"| {key} | {v['request_count']} | {v['operation_count']} | {v['planned_frames']} "
                     f"| {v['wait_count']} | {v['programmed_wait_s']} | {v['baseline_s']:.6f} | {v['stressed_s']:.6f} |")
    lines.extend(["", "Removing every wait also alters the hot challenge. Five requests change inter-history timing.",
                  "", "The inactive bridge allocates 90, 110, 110 and 90 credits to conditioning, two reversed "
                  "reference days and timed feedback. It requires 471 credits including reserve. "
                  "The 84 gross credits outside the bridge remain unallocated. Independent reset and evaluator "
                  "qualification, actual feedback timing and a separately authorized budget remain prerequisites.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--replicates", type=int, default=1200)
    parser.add_argument("--draws", type=int, default=199)
    parser.add_argument("--pool-blocks", type=int, default=144)
    options = vars(parser.parse_args())
    engineering, report = checked_inputs()
    report.update(simulation=options, comparisons=compare(engineering, options))
    for suffix, data in ((".json", json.dumps(report, indent=2, allow_nan=False) + "\n"),
                         (".md", render(report))):
        path = OUTPUT.with_suffix(suffix)
        if path.is_symlink() or path.exists() and path.stat().st_nlink != 1:
            raise ValueError("Unsafe output path")
        path.write_text(data, encoding="utf-8")
    print(f"Verified {report['packing_rows_verified']} packing rows. Wrote {OUTPUT.name}.md and .json.")


if __name__ == "__main__":
    main()
