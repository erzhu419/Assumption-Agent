"""Serialize strict JSON, plot grids, and summarize the operational decision."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from .arms import PRIMITIVE_DURATION
from .phase import plot_phase_diagrams
from .scenarios import DT, HORIZON
from .suite import FULL, GENERIC, kill_2, run_e5_bridge_and_completion, run_regime


def _write_json(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _plot(phase, path):
    # Font discovery order is machine-dependent. Keep the private font cache
    # out of the reproducible artifact directory and respect configured caches.
    if "MPLCONFIGDIR" in os.environ:
        return plot_phase_diagrams(phase, path)
    with TemporaryDirectory(prefix="fg2-mpl-") as cache:
        os.environ["MPLCONFIGDIR"] = cache
        try:
            return plot_phase_diagrams(phase, path)
        finally:
            os.environ.pop("MPLCONFIGDIR", None)


def _report(summary):
    lines = [
        "# HegelDrive-2D Fast Gate 2",
        "",
        f"V3.2.1 | {summary['mode']} | seed {summary['seed']}",
        "",
        "## Kill-2 verdict",
        "",
        f"**{summary['kill_2']['verdict']}** across the requested regimes. "
        "A failed completion audit falls back to the kinematic set. "
        "All checks below are required for a pass.",
        "",
        "Smoke counts are diagnostic. The one-sided bounds describe the paired sample "
        "under the assumptions below.",
        "",
        "## Measurement design",
        "",
        "- Four stratified cohorts use separate random streams. Verification has separate "
        "feature and release folds. Empty-shadow siblings are E2 controls only in held-out evaluation.",
        "- Q quantizes speed in 5 m/s bins and front gap in 10 m bins capped at 40 m. "
        "The other bits indicate a nearby occluder, a lateral neighbor and a close follower. "
        "Thresholds are 32 m, 2.5 m and 16 m respectively.",
        f"- Each encounter offers a {PRIMITIVE_DURATION:g} s library primitive after {DT:g} s of observation. "
        f"A2 also allows shorter or gentler profiles. Every tick rechecks the shield through {HORIZON:g} s. "
        "Frozen Base coasts with mandatory A3 protection. Base + Shared Shield first tries a library substitute.",
        "- Unavoidable minimum-deficit fallback ticks are logged even when no control clears the shield. "
        "Censored outcomes remain uncertified. Progress loss is relative to coasting.",
        "- J averages the clear indicator minus half the sum of squared impact speeds normalized "
        "by 10 m/s, 0.20 times progress loss, 0.05 times peak braking divided by 8 m/s², "
        "and 0.05 times the intervention fraction.",
        "- Primary comparisons use passive intent. Behavior rates use matched assignments. "
        "Dependence counts any safety flip. Cooperation averages directional rescue at 0.4 and 1.2 s. "
        "Robust safety requires every tested cell to clear.",
        "- Bridge gains are squared impact speed reductions. The finite-bank lower bound "
        "allocates half the mass uniformly and half to the worst cell. Both sentinel anchors "
        "must avoid severe regressions, lost safety and lower mean utility.",
        "- Attribution charges training rollout queries per evaluation root. Amortization compares "
        "controller ticks for exhaustive action search and policy reuse. Neither measures wall-clock speed.",
        "- L2 checks one-sided paired Student bounds on the pre-declared nominal (Hard Negative) "
        "cohort against the declared margins (outcome-independent, T32-compliant). Full-cohort "
        "collision and rear-risk bounds must also be nonpositive against both anchors. L5 uses "
        "one-sided exact binomial bounds under an independent-trial model. Stratified, "
        "nuisance-matched roots limit population interpretation. The minimum margin tail uses the lowest 5%.",
    ]
    for regime, r in summary["regimes"].items():
        e2, e3, e4, faults, completion = (r[k] for k in ("E2", "E3", "E4", "E5a", "E5b"))
        verdict = r["kill_2"]
        lines.extend(["", f"## {regime}", "", "### Kill-2 checks", "",
                      "| Criterion | Result |", "|---|---|"])
        for key, passed in verdict["checks"].items():
            lines.append(f"| {key} | {'Pass' if passed else 'Fail'} |")
        hidden = e2["hidden_twins"]
        visible = e2["slices"]["visibility_limited"]
        negative = e2["slices"]["harmless_occluder"]
        lines.extend([
            "", "### E2 aliasing and E3 interaction", "",
            f"Hidden twins diverged on {hidden['divergences']} of {hidden['comparisons']} "
            f"shared ticks. M_11 ambiguous error was {e2['unrecoverable']['error_rate'][FULL]:.3f}. "
            f"Visibility-limited collision rate was {visible[FULL]['collision']:.3f}. "
            f"Harmless-occluder progress loss was {negative[FULL]['progress_loss']:.3f} "
            f"for M_11 and {negative[GENERIC]['progress_loss']:.3f} for generic caution.",
            "", f"I_VH was {e3['I_VH']:.5f}. M_11 released "
            f"{len(r['bridges'][FULL]['authorized'])} of {len(r['bridges'][FULL]['proposals'])} proposals.",
            "", "### E4 policy comparison", "",
            "| Arm | J | Collision | Censored | Dependence | Cooperation | Robust safety |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for name, v in e4["arms"].items():
            lines.append(f"| {name} | {v['J']:.5f} | {v['collision']:.3f} | {v['censored']} | "
                         f"{v['R_dep']:.3f} | {v['R_coop']:.3f} | {v['R_robust_safe']:.3f} |")
        lines.extend(["", f"Discovery gain was {e4['discovery_gain']:.5f}. "
                      f"Revision gain was {e4['revision_gain']:.5f}.",
                      "", "### E5 bridge faults and completion", "",
                      f"Attribution accuracy was {faults['attribution_accuracy']:.3f}. "
                      f"False release rate was {faults['false_release_rate']:.3f}. "
                      f"The completion decision selected {verdict['completion_mode']}.",
                      "", "| Mode | Coverage | Effect coverage | False release |",
                      "|---|---:|---:|---:|"])
        for name, v in completion["modes"].items():
            lines.append(f"| {name} | {v['R_cover']:.3f} | {v['R_effect_cover']:.3f} | "
                         f"{v['R_FA_release']:.3f} |")
        lines.extend(["", "### E7 continual retention", "",
                      "| Arm | A | A' | Change | Both anchors pass |", "|---|---:|---:|---:|---|"])
        for name, v in r["E7"]["revisit"].items():
            lines.append(f"| {name} | {v['before']['J']:.5f} | {v['after']['J']:.5f} | "
                         f"{v['delta_J']:.5f} | {v['dual_anchor_pass']} |")
        stats = r["non_degradation"][FULL]
        lines.extend(["", "### M_11 paired safety audit", "",
                      f"L1 covers {stats['L1']['n']} sentinel roots. L2 uses {stats['n']} roots "
                      "for full-cohort safety. Columns marked U give 95% upper bounds.", "",
                      "| Anchor | L1 new severe | L2 nominal n | Nominal pass | Collision U "
                      "| Rear risk U | L2 pass |",
                      "|---|---:|---:|---|---:|---:|---|"])
        for name, v in stats["L2"].items():
            safety = v["full_cohort_safety"]["UCB_95"]
            lines.append(f"| {name} | {stats['L1']['new_severe_violations'][name]} | "
                         f"{v['nominal_n']} | {v['nominal_passed']} | {safety['collision']:.5f} | "
                         f"{safety['rear_risk']:.5f} | {v['passed']} |")
        lines.extend(["", "| L2 nominal metric | Margin | pi_0 U | pi_previous U |",
                      "|---|---:|---:|---:|"])
        for metric, margin in stats["L2"]["pi_0"]["epsilon"].items():
            lines.append(f"| {metric} | {margin:g} | {stats['L2']['pi_0']['UCB_95'][metric]:.5f} | "
                         f"{stats['L2']['pi_previous']['UCB_95'][metric]:.5f} |")
        lines.extend(["", "| L3 anchor | Rescue | Harm | Net change | Failure given safe |",
                      "|---|---:|---:|---:|---:|"])
        for name, v in stats["L3"].items():
            prob = v["Pr(F_t=1|F_0=0)"]
            conditional = "Undefined" if prob is None else f"{prob:.5f}"
            lines.append(f"| {name} | {v['R_rescue']:.5f} | {v['R_harm']:.5f} | "
                         f"{v['net_delta_R']:.5f} | {conditional} |")
        lines.extend(["", "| L4 CVaR 0.95 | Peak braking | Minimum margin | Progress loss |",
                      "|---|---:|---:|---:|"])
        for name, row in stats["L4"].items():
            v = row["CVaR_0.95"]
            lines.append(f"| {name} | {v['peak_braking']:.5f} | {v['min_margin']:.5f} | "
                         f"{v['progress_loss']:.5f} |")
        lines.extend(["", "| L5 anchor | Win | Tie | Loss | Trade-off | New failures | Exact p_U |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for name, v in stats["L5"].items():
            lines.append(f"| {name} | {v['Win']} | {v['Tie']} | {v['Loss']} | {v['Trade-off']} | "
                         f"{v['new_failures']} | {v['p_U']:.5f} |")
        phase = r["phase_diagrams"]
        lines.extend(["", "### M_11 joint robust safety volumes", "",
                      "| Chart | Physical fraction | Reference fraction |",
                      "|---|---:|---:|"])
        for name, volume in phase["joint_robust"].items():
            lines.append(f"| {name} | {volume['SafeVol_physical']:.3f} | {volume['SafeVol_ref']:.3f} |")
        lines.extend(["", f"[Phase grid and per-behavior statuses]({phase['grid']})"])
        if phase["png"]:
            lines.extend(["", f"![Counterfactual safety regions]({phase['png']})"])
    return "\n".join(lines) + "\n"


def run_suite(out_dir, *, mode="smoke", action_regime="both", workers=1, seed=42):
    """Parallelize independent action regimes. Never seed or aggregate by worker ID."""
    if workers < 1:
        raise ValueError("Expected at least one worker")
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    names = ("A1", "A2") if action_regime == "both" else (action_regime,)
    if workers == 1:
        runs = [run_regime(name, seed, mode) for name in names]
        diagnostic = run_e5_bridge_and_completion(seed, mode)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(names) + 1)) as pool:
            jobs = [pool.submit(run_regime, name, seed, mode) for name in names]
            audit = pool.submit(run_e5_bridge_and_completion, seed, mode)
            runs = [job.result() for job in jobs]
            diagnostic = audit.result()
    regimes = {}
    for name, (result, phase) in zip(names, runs):
        grid = f"phase_diagram_{name}.json"
        png = f"phase_diagram_{name}.png"
        _write_json(path / grid, phase)
        plotted = _plot(phase, path / png)
        result.update(diagnostic)
        joint = {chart: {k: data["facets"]["Joint Robust"][FULL][k]
                         for k in ("SafeVol_physical", "SafeVol_ref")}
                 for chart, data in phase["charts"].items()}
        result["phase_diagrams"] = dict(grid=grid, png=png if plotted else None, joint_robust=joint)
        result["kill_2"] = kill_2(result)
        regimes[name] = result
    passed = all(row["kill_2"]["passed"] for row in regimes.values())
    summary = dict(version="V3.2.1", seed=seed, mode=mode, regimes=regimes,
                   kill_2=dict(passed=passed, verdict="PASS" if passed else "FAIL",
                               failed={k: r["kill_2"]["failed"] for k, r in regimes.items()}))
    _write_json(path / "fast_gate2_summary.json", summary)
    (path / "fast_gate2_report.md").write_text(_report(summary), encoding="utf-8")
    return summary
