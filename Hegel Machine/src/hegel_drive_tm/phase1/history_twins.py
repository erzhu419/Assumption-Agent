"""Fixed-terminal decision variation. Only committed-driver data enter the sampler."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import math
from time import process_time

import numpy as np

from . import alt_sim, fibers, policies_v3
from .policies_v3 import ACTIONS_V3

OUTCOMES = ("A_collision", "W_collision", "W_task", "optimal_action", "safe_actions",
            "task_actions")
LOCK = {
    "bootstrap": dict(draws=10000, seed=20261221, unit="parent", interval="percentile 95%"),
    "primary": "R_F W_collision disagreement per multi-history target, including unsupported "
               "histories in the target denominator with no credit for unsupported pairs",
    "optimal": "among robust collision-safe actions, prefer robust task success, then largest "
               "worst margin, least worst comfort cost, then bank order. Diagnostic only",
    "safe_sets": "intersect over all responses. Report unsolvable histories separately",
    "prefix": "exact observations and executed ego commands through tick 20 on committed A",
    "visibility": "first peer observation on committed A, no sighting right censored",
    "predicates": policies_v3.LOCK["predicates"],
    "deadline": "latest delayed R_F issue still rescuing a W_collision-positive history, "
                "or latest successful robust intervention on a colliding A for other pairs. "
                "Earlier deadline across histories, strictly earlier public bits only. "
                "No certified switch counts as unresolved.",
    "E3": "replay every decision-discordant target with all histories, actions and responses. "
          "Survival means W_collision still disagrees on the original target",
    "bars": dict(targets=400, two=250, four=150, parents=15, disagreement=.10,
                 lcb_exclusive=.05, mechanisms=2, survival=.50),
    "stop": "integrity failure, or sufficient support and zero primary disagreement or survival",
    "hold": "partial run or remaining gate shortfall",
}


def optimal_action(world):
    """Retrospective ranking, never an input to a rollout."""
    def rank(action):
        outcomes = [row[action] for row in world["modes"].values()]
        return (action not in world["task_actions"], -min(o["progress_margin_m"] for o in outcomes),
                max(o["comfort"] for o in outcomes), ACTIONS_V3.index(action))

    return min(world["safe_actions"], key=rank, default=None)


def intersections(sets):
    """Separate individual infeasibility from disagreement requiring three histories."""
    sets = list(map(set, sets))
    common = set.intersection(*sets) if sets else set()
    triples = []
    for i, j, k in combinations(range(len(sets)), 3):
        a, b, c = sets[i], sets[j], sets[k]
        if a & b and a & c and b & c and not a & b & c:
            triples.append([i, j, k])
    return dict(common=sorted(common), empty=bool(sets) and not common,
                individually_unsolvable=sum(not a for a in sets),
                conflict=bool(sets) and all(sets) and not common, higher_order=triples)


def _eligible(w):
    return w["supported"] and w["feasible"] and not any(
        o["censored"] for mode in w["modes"].values() for o in mode.values())


def _invariance(worlds):
    commands = {}
    violations = 0
    for w in worlds:
        for mode in w["modes"].values():
            for action, outcome in mode.items():
                key = outcome["public_prefix_hash"], action
                value = outcome["takeover_command"]
                violations += int(commands.setdefault(key, value) != value)
    return violations


def _deadline(block, eta, world, action):
    # One-tick FIFO. Do not assume monotonicity in the delay.
    tau = min(m["A"]["tau"] for m in world["modes"].values() if m["A"]["collision"])
    upper = min(98, math.ceil(10*tau)-2)
    tried = 0
    for tick in range(upper, 20, -1):
        candidate = policies_v3.evaluate(block, eta, ("A", action), takeover_tick=tick)
        tried += 1
        if action in candidate["safe_actions"]:
            return tick, tried
    return 20, tried


def _pairs(worlds):
    pairs = []
    for i, j in combinations(range(len(worlds)), 2):
        a, b = worlds[i], worlds[j]
        if not (_eligible(a) and _eligible(b)):
            continue
        changes = [k for k in OUTCOMES if a[k] != b[k]]
        # Absence of a solution is reported as such, not as a different optimum.
        if "optimal_action" in changes and None in (a["optimal_action"], b["optimal_action"]):
            changes.remove("optimal_action")
        pairs.append(dict(i=i, j=j, different=changes,
                          identical_prefix=a["public_prefix_hash"] == b["public_prefix_hash"]))
    return pairs


def _observability(block, histories, worlds, pairs):
    cache = {}
    for pair in pairs:
        if not pair["different"]:
            continue
        indices = pair["i"], pair["j"]
        deadlines = []
        for i in indices:
            w = worlds[i]
            if not w["A_collision"] or not w["safe_actions"]:
                continue
            if "W_collision" in pair["different"]:
                actions = ["R_F"] if w["W_collision"] else []
            else:
                actions = w["safe_actions"]
            if actions:
                for action in actions:
                    if (i, action) not in cache:
                        cache[i, action] = _deadline(block, histories[i]["eta"], w, action)
                deadlines.append(max(cache[i, action][0] for action in actions))
        limit = min(deadlines, default=None)
        a, b = (worlds[i]["predicates"] for i in indices)
        first = {}
        if limit is not None:
            for tick, (p, q) in enumerate(zip(a[:limit], b[:limit])):
                for key in p:
                    if p[key] != q[key]:
                        first.setdefault(key, tick)
        pair.update(last_effective_tick=limit, first_predicate_difference=first,
                    distinguishable=bool(first))
    return [dict(history=i, action=a, tick=t, delayed_replays=n)
            for (i, a), (t, n) in sorted(cache.items())]


def _describe(block, histories, simulator):
    worlds = [simulator.evaluate(block, h["eta"]) for h in histories]
    for w in worlds:
        w["optimal_action"] = optimal_action(w)
    pairs = _pairs(worlds)
    deadlines = (_observability(block, histories, worlds, pairs)
                 if simulator is policies_v3 else [])
    for world in worlds:
        bits = world.pop("predicates")
        world["predicate_changes"] = [[t, p] for t, p in enumerate(bits) if not t or p != bits[t-1]]
    visible = [w["first_visible_tick"] for w in worlds if w["first_visible_tick"] is not None]
    valid = [w for w in worlds if _eligible(w)]
    changes = {key: sum(key in pair["different"] for pair in pairs) for key in OUTCOMES}
    rates = {key: count / len(pairs) if pairs else None for key, count in changes.items()}
    discordant = [p for p in pairs if p["different"]]
    prefix = (sum(p["identical_prefix"] for p in discordant) / len(discordant)
              if discordant else None)
    distinguishable = (sum(p["distinguishable"] for p in discordant) / len(discordant)
                       if discordant and simulator is policies_v3 else None)
    safe = intersections([w["safe_actions"] for w in valid])
    task = intersections([w["task_actions"] for w in valid])
    return dict(worlds=worlds, pairs=pairs, deadlines=deadlines, changes=changes,
                pair_rates=rates, identical_prefix_fraction=prefix,
                distinguishable_fraction=distinguishable,
                discordant=any(changes.values()), eligible=len(valid),
                valid_indices=[i for i, w in enumerate(worlds) if _eligible(w)],
                safe=safe, task=task, prefix_violations=_invariance(worlds),
                visibility=dict(censored=len(worlds)-len(visible),
                                range_ticks=max(visible)-min(visible) if len(visible)>1 else None,
                                sd_ticks=float(np.std(visible)) if len(visible)>1 else None))


def study_target(block, z, canary=False):
    """Freeze the whole fiber before scoring. E3 never influences admission."""
    start = process_time()
    diagnostics = {}
    histories = fibers.histories(block, z, diagnostics)
    primary = _describe(block, histories, policies_v3)
    checkpoint = process_time()
    alternate = None
    if primary["discordant"] or canary:
        alternate = _describe(block, histories, alt_sim)
    return dict(token=block.token, parent=block.parent, stratum=block.stratum, target=z,
                diagnostics=diagnostics, histories=histories, v3=primary, E3=alternate,
                v3_cpu_s=checkpoint-start, E3_cpu_s=process_time()-checkpoint)


def _measures(row):
    """Numerator and denominator contributed by a target to each estimand."""
    primary, alt = row["v3"], row["E3"]
    n = len(row["histories"])
    pairs = primary["pairs"]
    multi = int(n >= 2)
    metrics = dict(two=(multi, 1), four=(n >= 4, 1), histories=(n, 1),
                   empty_fiber=(not n, 1), unevaluable=(n-primary["eligible"], n),
                   visibility_censored=(primary["visibility"]["censored"], n))
    for key in ("range_ticks", "sd_ticks"):
        value = primary["visibility"][key]
        metrics["visibility_" + key] = (value or 0., value is not None)
    for key in ("safe", "task"):
        for field in ("empty", "conflict", "higher_order"):
            # J over the whole fiber is undefined with unresolved members.
            complete = multi and primary["eligible"] == n
            metrics[key+"_"+field] = (complete and bool(primary[key][field]), complete)
    for key in OUTCOMES:
        count = primary["changes"][key]
        metrics[key] = (count > 0, multi)
        metrics["E3_"+key] = (bool(count and alt and alt["changes"][key]), count > 0)
        metrics["pair_"+key] = (count, len(pairs))
        metrics["D_hist_"+key] = (count / len(pairs) if pairs else 0., bool(pairs))
    for key in ("any", "W_collision", "W_task"):
        group = [p for p in pairs if p["different"] and (key == "any" or key in p["different"])]
        for attr in ("identical_prefix", "distinguishable"):
            metrics[key+"_"+attr] = (sum(p[attr] for p in group), len(group))
        metrics[key+"_unresolved"] = (sum(not p["distinguishable"] for p in group), len(group))
        metrics[key+"_no_deadline"] = (sum(p["last_effective_tick"] is None for p in group), len(group))
    metrics["E3_any"] = (bool(primary["discordant"] and alt and alt["discordant"]),
                         primary["discordant"])
    return metrics


def _bootstrap(rows):
    parents = sorted({r["parent"] for r in rows})
    indices = {parent: i for i, parent in enumerate(parents)}
    settings = LOCK["bootstrap"]
    draws = np.random.default_rng(settings["seed"]).integers(
        len(parents), size=(settings["draws"], len(parents)))
    contributions = {}
    for row in rows:
        for name, value in _measures(row).items():
            if name not in contributions:
                contributions[name] = np.zeros((len(parents), 2))
            contributions[name][indices[row["parent"]]] += value
    output = {}
    for key, counts in contributions.items():
        num, den = counts.sum(axis=0)
        n, d = counts[draws].sum(axis=1).T
        defined = d > 0
        rates = n[defined] / d[defined]
        output[key] = dict(numerator=float(num), denominator=int(den),
                           rate=float(num / den) if den else None,
                           ci95=np.percentile(rates, [2.5, 97.5]).tolist() if den else None,
                           defined_draws=len(rates))
    return output


def gate(summary):
    bars = LOCK["bars"]
    rate, survival = (summary["metrics"][key] for key in ("W_collision", "E3_W_collision"))
    checks = dict(
        integrity=not (summary["invalid_witnesses"] or summary["prefix_violations"]
                       or summary["execution_mismatches"]),
        complete=summary["targets"] == bars["targets"] and summary["full_allocation"]
                 and not summary["missing_E3"],
        two=summary["two"] >= bars["two"], four=summary["four"] >= bars["four"],
        parents=summary["parents"] >= bars["parents"],
        disagreement=(rate["rate"] or 0.) >= bars["disagreement"],
        lower_bound=bool(rate["ci95"] and rate["ci95"][0] > bars["lcb_exclusive"]),
        mechanisms=summary["discordant_mechanisms"] >= bars["mechanisms"],
        survival=(survival["rate"] or 0.) >= bars["survival"],
    )
    support = all(checks[k] for k in ("complete", "two", "four", "parents"))
    if not checks["integrity"] or (support and not survival["numerator"]):
        decision = "STOP"
    else:
        decision = "GO" if all(checks.values()) else "HOLD"
    return dict(decision=decision, checks=checks, failed=[k for k, ok in checks.items() if not ok])


def summarize(rows):
    if not rows or len({r["token"] for r in rows}) != len(rows):
        raise ValueError("need a nonempty set of independent terminal targets")
    slots = Counter((r["parent"], r["stratum"]) for r in rows)
    cohorts = [r[k] for r in rows for k in ("v3", "E3") if r[k] is not None]
    eligible = [r for r in rows if len(r["histories"]) >= 2]
    discordant = [r for r in rows if r["v3"]["changes"]["W_collision"]]
    summary = dict(
        targets=len(rows), histories=sum(len(r["histories"]) for r in rows),
        full_allocation=len(slots) == 100 and set(slots.values()) == {4}
                        and len({r["parent"] for r in rows}) == 25
                        and {r["stratum"] for r in rows} == set(range(4)),
        two=len(eligible), four=sum(len(r["histories"]) >= 4 for r in rows),
        parents=len({r["parent"] for r in eligible}),
        discordant_mechanisms=len({r["stratum"] for r in discordant}),
        discordant_parents=len({r["parent"] for r in discordant}),
        E3_targets=sum(r["E3"] is not None for r in rows),
        missing_E3=sum(r["v3"]["discordant"] and r["E3"] is None for r in rows),
        invalid_witnesses=sum(r["diagnostics"]["invalid_witnesses"] for r in rows),
        prefix_violations=sum(c["prefix_violations"] for c in cohorts),
        execution_mismatches=sum(o["status"] == "REPLAY_MISMATCH" for c in cohorts
                                 for w in c["worlds"] for mode in w["modes"].values()
                                 for o in mode.values()),
        histogram=dict(Counter(len(r["histories"]) for r in rows)),
        hit_patterns=dict(Counter(w["hit_pattern"] for r in rows for w in r["v3"]["worlds"])),
        metrics=_bootstrap(rows),
    )
    summary["by_stratum"] = {}
    for kind in range(4):
        sample = [r for r in rows if r["stratum"] == kind]
        summary["by_stratum"][kind] = dict(
            targets=len(sample), two=sum(len(r["histories"]) >= 2 for r in sample),
            four=sum(len(r["histories"]) >= 4 for r in sample),
            W_collision=sum(bool(r["v3"]["changes"]["W_collision"]) for r in sample),
            W_task=sum(bool(r["v3"]["changes"]["W_task"]) for r in sample))
    summary["gate"] = gate(summary)
    return summary

