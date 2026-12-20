"""Controlled Layer 1 single-donor 3-arm E6-TABS ablation (Arm A vs Arm B vs Arm C).

Reuses the exact frozen E6 discovery (`e6_shooting.discover`) and policy fitting
(`e6_policies.fit_policies` + shared nominal/Hard-Negative fleet background bank)
on verified Layer 1 single-accident donors (`n_real = 1` per donor, equal budget,
equal physical ranges, identical terminal tube for Arms B and C), followed by
one-shot sealed blind confirmation on disjoint Test-L1 encounters.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import fmean, stdev

from hegel_drive_2d.arena.world import MECHANISMS, RuleDeviation
from hegel_drive_2d.bridges import ObservationState
from hegel_drive_2d.experiments.arms import (
    EPSILON, PROPOSALS, FrozenBaseArm, HegelDrive2DM11Arm, StrongFlatArm,
    StrongFlatDenseArm, VerticalOnlyM10Arm, HorizontalOnlyM01Arm,
    BaseSharedShieldArm, rescore,
)
from hegel_drive_2d.experiments.e6_bilibili import DELTAS, DEV, TEST, Event
from hegel_drive_2d.experiments.e6_bridges import policy_metrics, policy_outcomes
from hegel_drive_2d.experiments.e6_policies import fit_policies
from hegel_drive_2d.experiments.e6_shooting import Donor, discover
from hegel_drive_2d.experiments.e6_tabs import SELECTION, select_arm
from hegel_drive_2d.experiments.scenarios import classify_visibility, make_bank
from hegel_drive_2d.predicate_dsl import ConflictGraphDiscoverer, DrivingPredicate

MECH_ID = {m: i for i, m in enumerate(MECHANISMS)}


def _build_dev_and_test(seed: int, count: int):
    dev_cases = [c for c in make_bank("discovery", seed, count) if c.variant != "Empty"]
    test_cases = [c for c in make_bank("heldout_eval", seed + 100, count) if c.variant != "Empty"]

    donors = []
    nominal_fleet = []
    dev_eval_events = []
    idx = 0
    for c in dev_cases:
        idx += 1
        ep = 1000 + idx
        rid = f"l1_dev_{idx:04d}"
        if c.variant.startswith("Hard Negative"):
            # Shared nominal/hard-negative fleet background (identical across Arms A, B, C).
            nominal_fleet.append(replace(c.root, world_id=f"E6/{ep}/{rid}/A/0/999"))
        elif c.variant in ("Positive", "Close Follower", "Urban", "Distant Follower") and c.root.latent:
            donors.append(Donor(rid, f"evt_{rid}", f"grp_{rid}", ep, (c.root,)))
        if c.root.latent:
            dev_eval_events.append(Event(
                {"record_id": rid, "event_id": f"evt_{rid}", "split_group": f"grp_{rid}",
                 "episode": ep, "split": DEV, "variant": c.variant, "mechanism": c.root.mechanism},
                (c.root,),
            ))

    test_events = []
    tidx = 0
    for c in test_cases:
        if not c.root.latent:
            continue
        tidx += 1
        ep = 5000 + tidx
        rid = f"l1_test_{tidx:04d}"
        test_events.append(Event(
            {"record_id": rid, "event_id": f"evt_{rid}", "split_group": f"grp_{rid}",
             "episode": ep, "split": TEST, "variant": c.variant, "mechanism": c.root.mechanism,
             "visibility_tier": classify_visibility(c.root),
             "delta_rule": DELTAS[0] if c.root.delta_rule == RuleDeviation() else DELTAS[1]},
            (c.root,),
        ))
    return tuple(donors), tuple(nominal_fleet), tuple(dev_eval_events), tuple(test_events)


def _fleet_alias_count(accepted, nominal_fleet, regime="A1"):
    """Count unique verified recoverable conflicts formed against the shared fleet background."""
    worlds = [rescore(r, regime).world for r in (*accepted, *nominal_fleet)]
    if len(worlds) < 2:
        return 0
    graph = ConflictGraphDiscoverer(worlds, worlds, epsilon=EPSILON)
    probes = tuple(DrivingPredicate(*spec) for spec in PROPOSALS)
    sigs = [(tuple(p.evaluate(w.scene, w.history) for p in probes), w.acceptable(EPSILON)) for w in worlds]
    n_acc = len(accepted)
    # Count only unique recoverable conflict signatures involving at least one generated shot.
    return len({
        (worlds[i].interface, frozenset((sigs[i], sigs[j])))
        for i, j in graph.edges
        if (i < n_acc or j < n_acc)
        and any(a is not None and b is not None and a != b for a, b in zip(sigs[i][0], sigs[j][0]))
    })


def _eval_models(events, models):
    base_name = FrozenBaseArm.name
    outcomes = {name: {e.row["record_id"]: policy_outcomes(e.roots, arm) for e in events}
                for name, arm in models.items()}
    base = outcomes[base_name]
    metrics = {}
    for name, bank in outcomes.items():
        m = policy_metrics(bank, base, denominator=len(events))
        m["net_safety"] = m["R_rescue"] - m["R_harm"] if m["n_evaluated"] else 0.0
        metrics[name] = m
    return metrics


def run_single_seed(seed: int, count: int, quota: int) -> dict:
    donors, nominal_fleet, dev_events, test_events = _build_dev_and_test(seed, count)
    dev_ids = frozenset(d.record_id for d in donors)
    all_episodes = tuple(sorted({d.episode for d in donors} | {int(r.world_id.split("/")[1]) for r in nominal_fleet}))

    arm_reports = {}
    arm_models = {}
    for arm in ("A", "B", "C"):
        accepted, report, timing = discover(donors, arm=arm, seed=seed, quota=quota, dev_ids=dev_ids)
        # Tag shared nominal fleet with this arm id strictly for partition compatibility;
        # identical physical roots are supplied to every arm.
        fleet_for_arm = tuple(replace(r, world_id=r.world_id.replace("/A/", f"/{arm}/")) for r in nominal_fleet)
        combined = (*accepted, *fleet_for_arm)
        conflicts = _fleet_alias_count(accepted, fleet_for_arm, regime="A1")
        models_a1, _ = fit_policies(combined, "A1", episodes=all_episodes)
        models_a2, _ = fit_policies(combined, "A2", episodes=all_episodes)
        arm_models[arm] = {"A1": models_a1, "A2": models_a2}
        dev_a1 = _eval_models(dev_events, models_a1)

        by_mech = defaultdict(lambda: [0, 0])
        for cv in report["per_chart"].values():
            mech = cv["world_id"].split("/")[2]
            by_mech[mech][0] += cv["accepted"]
            by_mech[mech][1] += cv["proposals"]

        cpu_s = timing["C_CPU_seconds"]
        sims = report["simulation_evaluations"]
        arm_reports[arm] = {
            "proposals": report["proposals"],
            "accepted": report["accepted"],
            "acceptance_rate": report["acceptance_rate"],
            "per_mechanism_acceptance": {m: round(a / max(1, p), 4) for m, (a, p) in sorted(by_mech.items())},
            "simulations": sims,
            "simulation_budget": report["simulation_budget"],
            "cpu_s": round(cpu_s, 4),
            "unique_verified_recoverable_conflicts": conflicts,
            "Y_alias_per_cpu_s": round(conflicts / cpu_s, 4) if cpu_s > 0 else 0.0,
            "Y_alias_per_1k_sims": round(1000.0 * conflicts / sims, 4) if sims > 0 else 0.0,
            "rejections": report["rejections"],
            "dev_A1_M11_net_safety": dev_a1["M_11"]["net_safety"],
            "dev_A1_M11_rescue": dev_a1["M_11"]["R_rescue"],
            "dev_A1_M11_harm": dev_a1["M_11"]["R_harm"],
            "dev_A1_StrongFlat_net_safety": dev_a1["Strong Flat"]["net_safety"],
            "dev_A1_StrongFlatDense_net_safety": dev_a1["Strong Flat + Informative Densification"]["net_safety"],
        }

    scores = {k: arm_reports[k]["dev_A1_M11_net_safety"] for k in ("A", "B", "C")}
    selected = select_arm(scores)
    delta_tabs = scores["C"] - scores["B"]

    # One-shot blind confirmation of the Dev-selected arm on sealed Test-L1.
    test_confirm = {
        reg: _eval_models(test_events, arm_models[selected][reg])
        for reg in ("A1", "A2")
    }
    return {
        "seed": seed,
        "n_dev_donors": len(donors),
        "n_shared_nominal_fleet": len(nominal_fleet),
        "n_dev_eval": len(dev_events),
        "n_test_eval": len(test_events),
        "selected_arm": selected,
        "decision": SELECTION[selected],
        "Delta_TABS": round(delta_tabs, 5),
        "arms": arm_reports,
        "sealed_test_confirmation": {
            reg: {
                name: {k: m[k] for k in ("R_rescue", "R_harm", "net_safety", "R_coop", "R_robust_safe")}
                for name, m in reg_m.items()
            }
            for reg, reg_m in test_confirm.items()
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--quota", type=int, default=12)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    runs = [run_single_seed(s, args.count, args.quota) for s in args.seeds]
    agg_arms = {}
    for arm in ("A", "B", "C"):
        def ms(key):
            vals = [r["arms"][arm][key] for r in runs]
            return {"mean": round(fmean(vals), 5), "std": round(stdev(vals), 5) if len(vals) > 1 else 0.0}
        agg_arms[arm] = {
            k: ms(k) for k in (
                "acceptance_rate", "simulations", "unique_verified_recoverable_conflicts",
                "Y_alias_per_cpu_s", "Y_alias_per_1k_sims",
                "dev_A1_M11_net_safety", "dev_A1_StrongFlat_net_safety",
            )
        }
    summary = {
        "seeds": args.seeds,
        "count": args.count,
        "quota": args.quota,
        "decisions_by_seed": {str(r["seed"]): r["decision"] for r in runs},
        "Delta_TABS_mean": round(fmean(r["Delta_TABS"] for r in runs), 5),
        "aggregate_arms": agg_arms,
        "runs": runs,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "e6_tabs_l1_3seed_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "decisions_by_seed": summary["decisions_by_seed"],
        "Delta_TABS_mean": summary["Delta_TABS_mean"],
        "aggregate_arms": summary["aggregate_arms"],
        "seed42_sealed_test_A1": runs[0]["sealed_test_confirmation"]["A1"],
    }, indent=2))


if __name__ == "__main__":
    main()
