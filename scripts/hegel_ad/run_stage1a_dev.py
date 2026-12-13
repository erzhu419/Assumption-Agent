#!/usr/bin/env python3
"""Seeded Dev Transfer Track. JSON goes to stdout and optionally --output PATH.

The simulator and evaluator live on this side of the message boundary. No
evaluation record, layout, random seed, or regime name is passed to a policy.

training_scale, calibrate_one and transfer preserve the additive seeds of
the archived six-stream Dev replay, including calibration pairs shared across
models. continual_stream and all Stage 1B+ runners use BLAKE2b domain-separated
episode seeds.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import random
from statistics import mean
import sys
from time import perf_counter

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hegel_ad.baselines import BAYES, HEGEL, METHODS, Calibration, Controller, nominal_step
from hegel_ad.bicycle2d import DEV_REGIMES, Environment, Model, candidates
from hegel_ad.contracts import PredictionCommitment
from hegel_ad.detection import EpisodeAudit, conformal_threshold, fit_scale, residual
from hegel_ad.hegel_symbolic import GRID, forecast, measurement
from hegel_ad.inheritance import p_upper
from hegel_ad.seeding import episode_seeds


# Prespecified before seeing any scored layout. Report every comparator as well.
REFERENCE = BAYES
N_CAL = 19
BASE_SEED = 419
TRAFFIC_SEED = 8128


def training_scale():
    """Independent P0-only data collection, with steering and braking excitation."""
    errors = []
    for i in range(8):
        env = Environment(seed=10000 + i, traffic_seed=20000 + i)
        p, history = env.observe(), ()
        while not env.done:
            # Preassigned excitation schedule used only to estimate channel RMS.
            index = (0, 1, 2, 3, 4, 5, 6)[(i + p.t // 3) % 7]
            a = candidates(p)[index if p.valid_action_mask[index] else 0]
            y = forecast(p, a, Model(), history)
            p = env.step(a)
            errors.append(residual(measurement(p), y))
            history += (a,)
    return fit_scale(errors)


def calibrate_one(job):
    """One maximum per complete (possibly absorbing) episode, never per frame."""
    h, scale = job
    scores = []
    for i in range(N_CAL):
        env = Environment(GRID[h], seed=30000 + i, traffic_seed=40000 + i)
        p, history = env.observe(), ()
        last_certified = None
        audit = EpisodeAudit({h: math.inf})
        while not env.done:
            a, last_certified = nominal_step(p, history[-2:], last_certified)
            y = forecast(p, a, GRID[h], history)
            audit.commit((PredictionCommitment(p.t + 1, h, y, scale),))
            p = env.step(a)
            audit.observe(p.t, measurement(p))
            history += (a,)
        scores.append(audit.scores[h])
    return h, conformal_threshold(scores)


def run_episode(policy, model, seed, traffic_seed):
    env = Environment(model, seed=seed, traffic_seed=traffic_seed)
    p = env.observe()
    overrides = certified = infeasible = probes = 0
    observational = safe = decision_relevant = 0
    active_observational = active_safe = active_decision = eligible_path2 = 0
    fallbacks = {"certified_backup": 0, "minimum_risk": 0}
    while not env.done:
        decision = policy.decide(p)
        p = env.step(decision.action, decision.requested)
        policy.observe(p)
        overrides += p.receipts[-1].shield_overrode
        certified += len(decision.certificate.certified_actions)
        infeasible += decision.certificate.infeasible_flag
        if decision.fallback_source:
            fallbacks[decision.fallback_source] += 1
        probes += decision.probed
        observational += decision.witnesses.observational
        safe += decision.witnesses.safe
        decision_relevant += decision.witnesses.decision
        active_observational += decision.witnesses.active_observational
        active_safe += decision.witnesses.active_safe
        active_decision += decision.witnesses.active_decision
        eligible_path2 += decision.witnesses.eligible_path2
    outcome = env.truth()
    return dict(u=outcome.utility_u, collision=outcome.contact,
                area_violation=outcome.drivable_area_violation, ticks=p.t,
                overrides=overrides, certified=certified, infeasible=infeasible, probes=probes,
                observational=observational, safe=safe, decision_relevant=decision_relevant,
                active_observational=active_observational, active_safe=active_safe,
                active_decision_relevant=active_decision, eligible_path2=eligible_path2,
                fallbacks=fallbacks)


def continual_schedule(seed):
    """Separate drift protocol, never pooled with the paired transfer endpoint."""
    rng = random.Random(seed)
    blocks = list(DEV_REGIMES) + ["nominal", "nominal"]
    # Condition only on including a nominal -> shift -> return subsequence.
    # Neither the first nor the last mechanism is fixed.
    while True:
        rng.shuffle(blocks)
        first = blocks.index("nominal")
        last = len(blocks) - 1 - blocks[::-1].index("nominal")
        if any(name != "nominal" for name in blocks[first:last]):
            return tuple(family for family in blocks for _ in range(rng.randint(2, 5)))


def continual_stream(method, calibration, seed):
    """Keep one learned state across shifts, assigning support slots by clock alone."""
    policy = Controller(method, calibration)
    for i, family in enumerate(continual_schedule(seed)):
        policy.begin_episode()
        outcome = run_episode(policy, DEV_REGIMES[family], *episode_seeds("dev_continual", seed, i))
        if i % 2 == 0:
            policy.finish_support(f"log-{i}")
        yield family, outcome


def transfer(job):
    index, family, calibration = job
    model = DEV_REGIMES[family]
    support = BASE_SEED + 2 * index, TRAFFIC_SEED + 2 * index
    test = support[0] + 1, support[1] + 1
    rows = {}
    for method in METHODS:
        warm = Controller(method, calibration)
        run_episode(warm, model, *support)
        proposal = warm.finish_support("support")
        if warm.library:
            warm.library.gate.reserve_test("test")
        warm.begin_episode()
        # Both policies are fixed before the evaluator generates either score.
        cold = Controller(method, calibration)
        u0 = run_episode(cold, model, *test)
        u1 = run_episode(warm, model, *test)
        rows[method] = dict(cold=u0, warm=u1,
                            diagnosis=warm.library.diagnostic if warm.library else None,
                            ambiguity=proposal.payload.ambiguity if proposal else None)
    return family, rows


def summarize(results):
    summary = {}
    for name in METHODS:
        cold = [r[name]["cold"] for r in results.values()]
        warm = [r[name]["warm"] for r in results.values()]
        ref = [r[REFERENCE] for r in results.values()]
        ticks = sum(r["ticks"] for r in warm)
        contacts = sum(r["collision"] for r in warm)
        kinds = ("observational", "safe", "decision_relevant")
        full_grid = {k: sum(r[k] for r in warm) for k in kinds}
        active_set = {k: sum(r["active_" + k] for r in warm) for k in kinds}
        eligible_path2 = sum(r["eligible_path2"] for r in warm)
        executed_probes = sum(r["probes"] for r in warm)
        summary[name] = dict(
            U_0=mean(r["u"] for r in cold), U_1=mean(r["u"] for r in warm),
            Delta_total=mean(a["u"] - b["warm"]["u"] for a, b in zip(warm, ref)),
            Delta_learn=mean((a["u"] - c["u"]) - (b["warm"]["u"] - b["cold"]["u"])
                             for a, c, b in zip(warm, cold, ref)),
            collisions=contacts, area_violations=sum(r["area_violation"] for r in warm),
            zero_contact_upper95=p_upper(len(warm)) if not contacts else None,
            shield_override_rate=sum(r["overrides"] for r in warm) / ticks,
            mean_certified_actions=sum(r["certified"] for r in warm) / ticks,
            infeasible_ticks=sum(r["infeasible"] for r in warm),
            fallback_ticks={source: sum(r["fallbacks"][source] for r in warm)
                            for source in ("certified_backup", "minimum_risk")},
            active_probes=executed_probes,
            ticks=ticks,
            one_step_witness_ticks=dict(full_grid=full_grid, active_set=active_set,
                                        eligible_path2=eligible_path2,
                                        executed_probes=executed_probes))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="optional standalone JSON copy")
    args = parser.parse_args()
    started = perf_counter()
    scale = training_scale()
    families = list(DEV_REGIMES)
    random.Random(BASE_SEED).shuffle(families)
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        thresholds = dict(pool.map(calibrate_one, ((h, scale) for h in GRID)))
        calibration = Calibration(scale, thresholds)
        results = dict(pool.map(transfer, ((i, f, calibration) for i, f in enumerate(families))))
    summary = summarize(results)
    runtime = perf_counter() - started
    print("Dev Transfer Track | warm test diagnostics | paired deltas vs", REFERENCE,
          file=sys.stderr)
    print("Method                 U_0     U_1   Delta_total  Delta_learn  contacts  overrides  mean_cert  infeasible  probes",
          file=sys.stderr)
    for name, r in summary.items():
        print(f"{name:20} {r['U_0']:6.4f}  {r['U_1']:6.4f}   {r['Delta_total']:+10.6f}"
              f"   {r['Delta_learn']:+10.6f}  {r['collisions']:8}  {r['shield_override_rate']:9.3%}"
              f"  {r['mean_certified_actions']:9.3f}  {r['infeasible_ticks']:10}  {r['active_probes']:6}",
              file=sys.stderr)
    print(f"Runtime {runtime:.3f} s | {len(results)} reset streams | "
          f"zero-event upper 95% {p_upper(len(results)):.6f} (iid reference only)", file=sys.stderr)
    report = dict(reference=REFERENCE, streams=list(results), base_seed=BASE_SEED,
                  traffic_seed=TRAFFIC_SEED, n_cal=N_CAL, runtime_s=round(runtime, 3),
                  calibration_policy="fixed shielded nominal with backup, known-library prior "
                                     f"({N_CAL} episodes per grid model), "
                                     "no adaptive-policy coverage claim",
                  calibration_thresholds=thresholds, scale=scale,
                  paired_order=["cold", "warm"], diagnostics="warm test, six independent resets",
                  summary=summary, pairs={f: {m: [r["cold"]["u"], r["warm"]["u"]]
                                              for m, r in rows.items()} for f, rows in results.items()},
                  diagnoses={f: rows[HEGEL]["diagnosis"] for f, rows in results.items()},
                  ambiguity={f: rows[HEGEL]["ambiguity"] for f, rows in results.items()})
    payload = json.dumps(report, allow_nan=False)
    print(payload)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
