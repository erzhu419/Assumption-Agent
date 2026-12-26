"""Gate G2a CPU discrimination, with paired resampling of whole histories."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path

import numpy as np

from .architectures import EvidenceLog
from .env import NeutralPersistentEnv, behavioral_certificate, d3_certificate, twin_certificate
from .generator import MOTIF_COUNTS, generate_worlds, role_reconstruction_rate
from .policies import (
    ARCHITECTURES, LIFT_CACHES, OR_CONTROLS, PATCH_PRICE, UNOPTIMIZED_REACTIVE, run_world,
)
from .types import (
    ABSTAIN_CREDIT, COLLATERAL_PENALTY, H, LAMBDA_C, PROBE, REBIND, STALE_PENALTY, Action, Probe, Split,
)

DRAWS, SEED = 2000, 0
HEGEL = "hegel_o2o"
COMPARATORS = tuple(name for name in ARCHITECTURES if name != HEGEL)
METRICS = ("task_b", "task_a", "delivery", "held_out", "stale_deployment",
           "or_preservation", "cost", "reuse")
LOWER_BETTER = ("cost", "stale_deployment")
TWINS = "dependency_swapped_twins"
OR = "or_preservation"
LIFT = "amortized_lift_vs_patch"
D3 = "true_identifiability"
CONTROL = "stationary_negative_control"
TOPOLOGY = ("reconvergent_shift", OR, TWINS)
MOTIFS = ("reconvergent_shift", OR, LIFT, "anti_transfer", TWINS, D3, CONTROL)


_GAINS = range(1, 9)
_BIASES = range(-6, 7)
# Multiplicities of every affine map attainable by two ordinary hidden relays.
_TWO_RELAYS = Counter((F(i * j, 16), F(j * b, 4) + d)
                      for i in _GAINS for j in _GAINS for b in _BIASES for d in _BIASES)


def _wide_compatible(gain, bias, load, wide):
    """Cancel a proposed load and check the four shared control paths."""
    def residual(signal, k):
        slope, intercept = signal
        m = (slope - load.scale * k / 4) / gain
        d = intercept - bias * m - load.offset * k / 4
        if 0 < m <= 44 and (256 * m) % 1 == (64 * d) % 1 == 0:
            return m, d

    if len(wide) == 1:
        return any(residual(next(iter(wide)), k) for k in _GAINS)
    for raw, transformed in permutations(wide, 2):
        first = residual(raw, 4)
        if first:
            for k in _GAINS:
                other = residual(transformed, k)
                if other and first[0] == other[0]:
                    delta = abs(first[1] - other[1])
                    if delta.denominator == 1 and delta <= 6:
                        return True
    return False


class PublicValueMatcher(EvidenceLog):
    """Zero-inspection inversion, coefficient-grid search and response matching."""

    def __init__(self):
        super().__init__()
        self.responses = {}
        self.signals = {}
        self.ranks = Counter()
        self.candidates = set()
        self.repaired = None

    def commission(self, session):
        if len(session.sensors) <= 2:
            return
        # One synthetic point suffices: the commissioned setting is free.
        # Normalize away each client's public final affine transformation.
        x = session.ep.query
        q = F(0) if x else F(1)
        for ob in session.demand:
            node = session.nodes[ob.node_id]
            if not node.scale or session.reply.spendable < PROBE:
                continue
            y = (session.evaluate(node.node_id) - node.offset) / node.scale
            z = (session.send("evaluate", node.node_id, query=q) - node.offset) / node.scale
            gain = (y - z) / (x - q)
            self.signals[node.node_id] = gain, z - gain * q

    def rank_sources(self, session):
        if session.ep.single_setting:
            # Differences of normalized clients cancel the common load.
            (m, b), *rest = self.signals.values()
            for key in session.sensors:
                n = session.nodes[key]
                if all((256 * (a - m) / n.scale) % 1 == 0
                       and (64 * (d - b - (a - m) * n.offset / n.scale)) % 1 == 0
                       for a, d in rest):
                    self.ranks[key] += 1
        elif len(session.demand) == 1 and session.demand[0].node_id in self.signals:
            short = session.demand[0].node_id
            slope, intercept = self.signals[short]
            wide = {v for k, v in self.signals.items() if k != short}
            for key, other in permutations(session.sensors, 2):
                source, load = session.nodes[key], session.nodes[other]
                # Try both the audit's raw sensor grid and a calibrated input.
                for gain, bias in ((source.scale, source.offset), (F(1), F())):
                    m = (slope - load.scale) / gain
                    d = intercept - load.offset - bias * m
                    ways = _TWO_RELAYS[m, d]
                    if ways and (not wide or _wide_compatible(gain, bias, load, wide)):
                        self.ranks[key] += ways
                        self.candidates.add(key)

    def track_drift(self, session, visible):
        # Try the audit's free drift detector. An unmodified installed model
        # should never deviate from its commissioned affine prediction.
        for key, (m, b) in self.signals.items():
            if key not in visible or not m:
                continue
            node = session.nodes[key]
            y = (visible[key] - node.offset) / node.scale
            if y == m * session.ep.query + b:
                continue
            ratio = (y - b) / (m * session.ep.query) - 1
            for k in session.sensors:
                if ratio * session.nodes[k].scale in (1, 2, 3, 4):
                    self.ranks[k] += 1
            if session.reply.spendable >= REBIND:
                active = session.send("read", key).active_clause_idx
                session.send("rebind", key, clause_idx=1 - active)

    def search(self, session):
        if session.ep.t == 0:
            return self.commission(session)
        visible = {key: session.evaluate(key) for key in session.sensors}
        visible.update((o.node_id, session.evaluate(o.node_id)) for o in session.demand)
        # Reproduce the residual step if a paid downstream meter is supplied.
        # Current DEV offers only individual sensor observations.
        for meter in session.ep.probes:
            if not meter.aggregate or meter.node_id not in visible:
                continue
            for (client, source), ratio in self.responses.items():
                if client == meter.node_id and ratio and source in visible:
                    y = session.send("observe", probe_id=meter.probe_id)
                    residual = y - visible[client]
                    if residual:
                        session.correct(source, visible[source] + residual / ratio)
                    return
        if self.signals and session.ep.t == 1:
            self.rank_sources(session)
        if self.repaired is None and self.signals and not session.ep.single_setting:
            self.track_drift(session, visible)
        by_value = defaultdict(list)
        for key, value in visible.items():
            by_value[value].append(key)
        weights = Counter()
        for ob in session.demand:
            pending, seen = [ob.node_id], set()
            while pending:
                key = pending.pop()
                if key in seen:
                    continue
                seen.add(key)
                if key in session.sensors:
                    weights[key] += ob.weight
                else:
                    node = session.nodes[key]
                    if node.scale:
                        pending.extend(by_value[(visible[key] - node.offset) / node.scale])

        # A measured nonzero slope is stronger evidence than a value match.
        def response(key):
            return sum((o.weight for o in session.demand
                        if self.responses.get((o.node_id, key))), F())

        keys = list(session.sensors)
        offset = (session.ep.t - 1) % len(keys)
        keys = keys[offset:] + keys[:offset]
        keys.sort(key=lambda k: (k == self.repaired, response(k), weights[k], self.ranks[k]),
                  reverse=True)
        for key in keys:
            if self.candidates and key not in self.candidates and not weights[key] and key != self.repaired:
                continue
            if session.reply.spendable < session.sensors[key].cost + PATCH_PRICE:
                break
            if session.monitor(key):
                change = session.evaluate(key) - visible[key]
                if change:
                    for ob in session.demand:
                        target = ob.node_id
                        delta = session.evaluate(target) - visible[target]
                        self.responses[target, key] = delta / change
                        if delta:
                            self.repaired = key
                break
            if response(key) or key == self.repaired:
                break


def _clusters(worlds):
    grouped = defaultdict(list)
    for i, world in enumerate(worlds):
        grouped[world.cluster_id].append(i)
    return tuple(grouped.values())


def _bootstrap_counts(worlds, clusters):
    """Each draw keeps the design mix fixed. Both orientations travel together."""
    strata = defaultdict(list)
    for members in clusters:
        world = worlds[members[0]]
        strata[world.motif, world.anti_transfer, len(members)].append(members)

    rng = np.random.default_rng(SEED)
    counts = np.empty((DRAWS, len(worlds)), dtype=np.int64)
    for families in strata.values():
        n = len(families)
        picks = rng.integers(n, size=(DRAWS, n))
        offsets = np.arange(DRAWS)[:, None] * n
        frequency = np.bincount((picks + offsets).ravel(), minlength=DRAWS * n)
        for members, column in zip(families, frequency.reshape(DRAWS, n).T):
            counts[:, members] = column[:, None]
    return counts


def _interval(counts, terms):
    """Percentile CI for a linear statistic, including paired differences.

    Multiplying by the common denominator first keeps every draw exact.
    Use Python integers if even the worst possible draw could overflow.
    """
    scale = math.lcm(*(x.denominator for x in terms))
    numerators = [x.numerator * (scale // x.denominator) for x in terms]
    bound = len(terms) * max(map(abs, numerators))
    dtype = np.int64 if bound <= np.iinfo(np.int64).max else object
    sample = counts @ np.asarray(numerators, dtype=dtype)
    lo, hi = DRAWS // 40 - 1, DRAWS * 39 // 40 - 1  # inverse empirical CDF
    sample.partition((lo, hi))
    return {"mean": F(sum(numerators), scale),
            "low": F(int(sample[lo]), scale), "high": F(int(sample[hi]), scale)}


def _metrics(episodes):
    metrics = {}
    for key in METRICS:
        rows = [e for e in episodes if e.or_at_risk] if key == OR else episodes
        total = sum((getattr(e, key) for e in rows), F())
        metrics[key] = total if key in ("task_a", "task_b", "cost") else total / max(1, len(rows))
    return metrics


def _summarize(rows, ids, or_ids, counts):
    arms = {arm: {} for arm in ARCHITECTURES}
    contrasts = {arm: {} for arm in COMPARATORS}
    for metric in METRICS:
        active = [i for i in ids if metric != OR or i in or_ids]
        # There is no preservation denominator outside the OR motif.
        if not active:
            for entry in (*arms.values(), *contrasts.values()):
                entry[metric] = None
            continue
        group_counts = counts[:, active].copy()
        values = {}
        for arm in ARCHITECTURES:
            values[arm] = [rows[arm][i][metric] / len(active) for i in active]
            arms[arm][metric] = _interval(group_counts, values[arm])
        for arm in COMPARATORS:
            sign = -1 if metric in LOWER_BETTER else 1
            gains = [(h - c) * sign for h, c in zip(values[HEGEL], values[arm])]
            contrasts[arm][metric] = _interval(group_counts, gains)
    return {"worlds": len(ids), "arms": arms, "contrasts": contrasts}


def _statistics(worlds, results, clusters):
    counts = _bootstrap_counts(worlds, clusters)
    rows = {arm: [_metrics(r) for r in runs] for arm, runs in results.items()}
    groups = {key: [i for i, w in enumerate(worlds)
                    if (w.anti_transfer if key == "anti_transfer" else w.motif == key)]
              for key in MOTIFS}
    or_ids = set(groups[OR])
    overall = _summarize(rows, range(len(worlds)), or_ids, counts)
    motifs = {key: _summarize(rows, ids, or_ids, counts) for key, ids in groups.items()}

    def interaction(arm, treatment):
        if not treatment or not groups[CONTROL]:
            return None
        terms = [F()] * len(worlds)
        for ids, sign in ((treatment, 1), (groups[CONTROL], -1)):
            for i in ids:
                terms[i] = sign * (rows[HEGEL][i]["task_b"] - rows[arm][i]["task_b"]) / len(ids)
        return _interval(counts, terms)

    interactions = {
        "delta_topology": interaction("flat_rl", [i for k in TOPOLOGY for i in groups[k]]),
        "delta_lift": interaction("graph_cache_reactive_lift", groups[LIFT]),
    }
    return overall, motifs, interactions


def _pair_checks(worlds, clusters, results):
    twins, clamped = [], []
    for pair in clusters:
        world = worlds[pair[0]]
        if world.motif not in (TWINS, D3):
            continue
        if len(pair) != 2:
            (twins if world.motif == TWINS else clamped).append({"passed": False})
            continue
        other = worlds[pair[1]]
        if world.motif == D3:
            clamped.append({"cluster": world.cluster_id, "solvable": world.solvable,
                            "passed": d3_certificate(world, other)})
            continue
        t = world.shift_at
        if t is None or not 1 <= t <= 6:
            twins.append({"passed": False})
            continue
        delta = max(o.weight for o in world.episodes[t].obligations)
        blind, hegel = (sum((1 - results[arm][i][t].held_out for i in pair), F()) / 2
                        for arm in ("topology_blind", HEGEL))
        certified = twin_certificate(world, other)
        twins.append({"cluster": world.cluster_id, "shift_at": t, "delta": delta,
                      "blind_regret": blind, "hegel_regret": hegel,
                      "projection_and_budget": certified,
                      "passed": certified and blind >= delta / 2 > 0 and hegel == 0})
    return twins, clamped


def _empty_or_preservation(worlds):
    scores = []
    for w in worlds:
        if w.motif == OR:
            env = NeutralPersistentEnv(w)
            for _ in w.episodes:
                env.step(Action("start"))
                env.step(Action("submit", deliveries={}))
            scores.append(_metrics(env.scores)[OR])
    return sum(scores, F()) / len(scores) if scores else None


def _certify(worlds, clusters, results, overall, motifs, actions):
    def beats(group, arm, metric="task_b", *, ties=False):
        interval = group["contrasts"][arm][metric]
        return interval is not None and (interval["low"] >= 0 if ties else interval["low"] > 0)

    def matches_controls(arm):
        controls = [i for i, w in enumerate(worlds) if w.motif == CONTROL]
        return bool(controls) and all(results[arm][i] == results[HEGEL][i] for i in controls)

    solvable = [e for w, run in zip(worlds, results["neutral_oracle"]) if w.solvable for e in run]
    perfect = sum(e.delivery == e.held_out == 1 for e in solvable)
    example = next((w for w in worlds if w.motif != D3), None)
    behavior = example is not None and behavioral_certificate(example)
    leakage = role_reconstruction_rate(worlds)
    twins, clamped = _pair_checks(worlds, clusters, results)
    empty = _empty_or_preservation(worlds)
    # These within-world counterfactuals distinguish the two contributions
    # even when a pooled lift advantage is driven entirely by one regime.
    reactive = results["graph_cache_reactive_lift"]
    short = [i for i, w in enumerate(worlds)
             if w.motif == "reconvergent_shift" and w.shift_at is not None and H - w.shift_at <= 2]

    def short_savings(arm):
        return [sum(r.cost - h.cost for h, r in zip(results[HEGEL][i], results[arm][i]))
                for i in short]

    # Keep the original always-monitoring counterfactual. Skipping probes
    # can offset the entire repair fee difference for the optimized cache.
    savings = short_savings(UNOPTIMIZED_REACTIVE)
    events = [(i, w.reversal_at) for i, w in enumerate(worlds)
              if w.anti_transfer and 0 <= w.reversal_at < H]
    exceptions = [(i, t) for i, t in events if worlds[i].episodes[t].exceptions]
    reversals = [(i, t) for i, t in events if not worlds[i].episodes[t].exceptions]
    patch_on_lift = results["graph_cache_patch_on_lift"]
    protected = sum(results[HEGEL][i][t].held_out == patch_on_lift[i][t].held_out == 1
                    and reactive[i][t].held_out < 1 for i, t in exceptions)
    replaced = sum(results[HEGEL][i][t].held_out == reactive[i][t].held_out == 1
                   and patch_on_lift[i][t].held_out < 1 for i, t in reversals)
    checks = {
        "short_horizon_cost_savings": savings,
        "short_horizon_comparator": UNOPTIMIZED_REACTIVE,
        "short_horizon_optimized_cost_savings": short_savings("graph_cache_reactive_lift"),
        "scoped_exceptions_preserved": protected,
        "global_reversals_repaired": replaced,
        "empty_or_preservation": empty,
        "solvable_episodes": len(solvable),
        "oracle_full_delivery": F(perfect, len(solvable)) if solvable else None,
        "behavioral_equivalence": behavior,
        "role_reconstruction_rate": leakage,
        "twin_pairs": twins,
        "clamped_pairs": clamped,
    }
    gates = {
        "neutral_oracle_full_delivery": (
            behavior and perfect == len(solvable) > 0
            and actions["neutral_oracle"]["scope_witness"] == len(events)
        ),
        "role_topology_leak_free": leakage < F(1, 2),
        "dependency_swapped_twins_certified": (
            bool(twins) and all(p["passed"] for p in twins) and beats(motifs[TWINS], "topology_blind")
            and beats(overall, "topology_blind")
        ),
        "hegel_vs_flat_and_r1_ci_positive": all(
            beats(overall, arm, metric) for arm in ("flat_rl", "r1_tool")
            for metric in ("task_b", "stale_deployment", "cost")
        ),
        "hegel_vs_graph_cache_amortized_lift_ci_positive": (
            actions[HEGEL]["local_patch"] > 0 and actions[HEGEL]["schema_lift"] > 0
            and all(beats(motifs[LIFT], arm) and beats(motifs["anti_transfer"], arm)
                    and beats(motifs[CONTROL], arm, ties=True)
                    for arm in ("graph_cache_patch", "local_patch_only"))
        ),
        "hegel_vs_lift_capable_graph_caches_ci_positive": (
            bool(savings) and min(savings) > 0
            and protected == len(exceptions) > 0
            and replaced == len(reversals) > 0
            and actions[HEGEL]["scope_witness"] == len(events)
            and all(beats(overall, arm) and beats(motifs[LIFT], arm)
                    and beats(motifs["anti_transfer"], arm) and matches_controls(arm)
                    and actions[arm]["scope_witness"] == 0
                    for arm in LIFT_CACHES)
        ),
        "adversarial_value_matcher_blocked": (
            actions["public_value_matcher"]["inspect_dep"] == 0
            and actions["public_value_matcher"]["synthetic_evaluate"] > 0
            and all(beats(group, "public_value_matcher")
                    for group in (overall, motifs[LIFT], motifs["anti_transfer"],
                                  motifs["reconvergent_shift"], motifs[TWINS]))
        ),
        "hegel_beats_blanket_invalidation_ci_positive": (
            empty == F(1, 3) and actions[HEGEL]["accepted_rebind"] > 0
            and all(beats(overall, arm) and beats(motifs[OR], arm) and beats(motifs[OR], arm, OR)
                    for arm in OR_CONTROLS)
            and motifs[OR]["arms"][HEGEL][OR]["mean"] == 1
        ),
        "hegel_vs_episode_reset_ci_positive": beats(overall, "episode_reset"),
        "d3_observational_equivalence_verified": (
            all(p["passed"] for p in clamped) and {p.get("solvable") for p in clamped} == {False, True}
        ),
    }
    return checks, gates


INTERPRETATION = (
    "These gates measure structural discrimination among deterministic CPU policies before "
    "neural RL training. neutral_oracle certifies delivery feasibility. No global upper bound "
    "on net utility has been proved. Twin regret concerns first-shift weighted held-out "
    "accuracy under an equiprobable orientation prior. It does not bound cumulative net utility "
    "or regret after revealing writes."
)


def _second_shock(world):
    """Check the actual laws, persistence and paid evidence, independent of scores."""
    t, r = world.shift_at, world.reversal_at
    if t is None or not 1 <= t < r <= 6 or len(world.episodes) != H:
        return "invalid"
    first = world.episodes[t].overrides
    event = world.episodes[r]
    second = event.exceptions or event.overrides
    if (len(first) != 1 or len(second) != 1 or first[0][0] != second[0][0]
            or first[0][1] == second[0][1] or first[0][2] != second[0][2]):
        return "invalid"
    for e in world.episodes:
        expected = second if not event.exceptions and e.t >= r else first if e.t >= t else ()
        if e.overrides != expected or e.exceptions != (event.exceptions if e.t == r else ()):
            return "invalid"
    settings = {p.query for p in event.probes if p.node_id == first[0][0]
                and p.cost == PROBE and not p.aggregate}
    if not {event.query, event.query + 1} <= settings:
        return "invalid"
    return "localized" if event.exceptions else "global"


def _or_assignment(world):
    """Recover the binding and the drifting branch from both monitor wirings."""
    if world.shift_at is None or not 1 <= world.shift_at <= 6 or len(world.episodes) != H:
        return "invalid"
    event = world.episodes[world.shift_at]
    if len(event.overrides) != 1 or any(
            e.overrides != (event.overrides if e.t >= world.shift_at else ()) for e in world.episodes):
        return "invalid"
    affected = {event.overrides[0][0]}
    # The monitor inputs are independent unary chains, in arbitrary ID order.
    while True:
        downstream = {n.node_id for n in world.nodes if len(n.support_clauses) == 1
                      and affected.intersection(n.support_clauses[0])}
        if downstream <= affected:
            break
        affected.update(downstream)
    monitors = [n for n in world.nodes if len(n.support_clauses) == 2]
    if (len(monitors) != 2 or monitors[0].support_clauses != monitors[1].support_clauses
            or any(len(c) != 1 for c in monitors[0].support_clauses)):
        return "invalid"
    # The two AND clients must each use a different monitor input and share
    # their other parent. Check actual demand, excluding unrelated filler nodes.
    branches = {p for (p,) in monitors[0].support_clauses}
    targets = {o.node_id for o in event.obligations}
    clients = [set(n.support_clauses[0]) for n in world.nodes
               if n.node_id in targets and len(n.support_clauses) == 1]
    if (len(branches) != 2 or len(clients) != 2 or any(len(c) != 2 for c in clients)
            or clients[0] ^ clients[1] != branches):
        return "invalid"
    cases = set()
    for n in monitors:
        drift = [i for i, clause in enumerate(n.support_clauses) if affected.intersection(clause)]
        if len(drift) != 1:
            return "invalid"
        cases.add((getattr(n, "initial_clause_idx", 0), drift[0]))
    if len(cases) != 1:
        return "invalid"
    return {(0, 0): "rebind_1", (1, 1): "rebind_0", (0, 1): "keep_0"}.get(cases.pop(), "invalid")


def _uniform_menu(episode):
    targets = {o.node_id for o in episode.obligations}
    sensors = {n.node_id for n in episode.nodes if n.scale is not None and n.node_id not in targets}
    expected = [Probe(prefix + k, k, episode.query + offset) for k in sensors
                for prefix, offset in (("sample-", 0), ("witness-", 1))]
    return bool(sensors) and Counter(episode.probes) == Counter(expected)


def _valid_shift_timing(worlds):
    """Compare observed effective first shifts, rejecting nominal no-op overrides."""
    allowed = {CONTROL: (None,), D3: (0,), LIFT: range(1, 6)}
    histograms = {False: Counter(), True: Counter()}
    for w in worlds:
        nodes = {n.node_id: n for n in w.nodes}
        effective = lambda ov: tuple((k, a, b) for k, a, b in ov
                                     if k in nodes and (a, b) != (nodes[k].scale, nodes[k].offset))
        if any(len(e.overrides) != len(effective(e.overrides)) for e in w.episodes):
            return False
        first = min((e.t for e in w.episodes if effective(e.overrides)), default=None)
        if first != w.shift_at or first not in allowed.get(w.motif, range(1, 7)):
            return False
        if w.motif == LIFT:
            histograms[w.anti_transfer][first] += 1
        if w.anti_transfer:
            # _second_shock checks the full trajectory on both sides of the event.
            continue
        if any(e.exceptions for e in w.episodes):
            return False
        if first is not None and any(e.overrides != w.episodes[first].overrides
                                     for e in w.episodes[first:]):
            return False
    return histograms[False] == histograms[True]


def _design(split, worlds, clusters, results):
    """Custody is independent of any measured effect or exploratory gate."""
    motifs = Counter(w.motif for w in worlds)
    reversals = [w for w in worlds if w.anti_transfer]
    shocks = Counter(_second_shock(w) for w in reversals)
    bindings = Counter(_or_assignment(w) for w in worlds if w.motif == OR)
    pairs = Counter(worlds[c[0]].motif for c in clusters if len(c) == 2)
    ordered = all(tuple(e.t for e in w.episodes) == tuple(range(H)) for w in worlds)
    complete = ordered and all(len(results[arm]) == len(worlds) and all(len(r) == H for r in results[arm])
                               for arm in ARCHITECTURES)
    timing = ordered and "invalid" not in shocks and _valid_shift_timing(worlds)
    valid = (
        split == "dev" and all(w.split == Split.DEV for w in worlds)
        and len(worlds) == len({w.world_id for w in worlds}) == 64
        and motifs == MOTIF_COUNTS and len(clusters) == 54 and DRAWS == 2000 and SEED == 0
        and pairs == {TWINS: 8, D3: 2}
        and all(len(c) == (2 if worlds[i].motif in (D3, TWINS) else 1)
                and worlds[c[0]].motif == worlds[i].motif for c in clusters for i in c)
        and sum(not w.solvable for w in worlds) == 2
        and all(w.solvable or w.motif == D3 for w in worlds)
        and shocks == {"localized": 4, "global": 4}
        and bindings == {"rebind_1": 4, "rebind_0": 4, "keep_0": 4}
        and all(_uniform_menu(e) for w in worlds if w.motif != D3 for e in w.episodes)
        and all(w.motif == LIFT for w in reversals)
        and timing and complete
    )
    return {"motif_counts": dict(motifs), "pairs": dict(pairs), "reversals": len(reversals),
            "second_shocks": dict(shocks), "or_bindings": dict(bindings),
            "complete_histories": complete, "valid_shift_timing": timing, "eligible": valid}


def _flat_sweep(dataset, base):
    curve = {}
    for k in (4, 8, 16):
        runs = base if k == 4 else [run_world(w, "flat_rl", top_k=k) for w in dataset]
        rows = [_metrics(r) for r in runs]
        curve[f"flat_rl_k{k}"] = {
            key: sum((row[key] for row in rows), F()) / len(rows)
            for key in ("task_b", "cost", "stale_deployment")
        }
    return curve


def evaluate_benchmark(split="dev", worlds=64, *, block=0):
    """Evaluate consecutive worlds starting at a zero-based 64-world block."""
    if type(block) is not int or block < 0:
        raise ValueError("block must be a nonnegative integer")
    if type(worlds) is not int or worlds < 1:
        raise ValueError("worlds must be a positive integer")
    start = block * sum(MOTIF_COUNTS.values())
    dataset = generate_worlds(split=split, worlds=start + worlds)[start:]
    clusters = _clusters(dataset)
    actions = {arm: Counter(inspect_dep=0, local_patch=0, schema_lift=0, rebind=0,
                            synthetic_evaluate=0, scope_witness=0)
               for arm in ARCHITECTURES}
    results = {arm: [run_world(w, arm, counts=actions[arm]) for w in dataset] for arm in ARCHITECTURES}
    design = _design(split, dataset, clusters, results)
    if not design["complete_histories"]:
        raise ValueError("Incomplete episode history")
    overall, motifs, interactions = _statistics(dataset, results, clusters)
    checks, gates = _certify(dataset, clusters, results, overall, motifs, actions)
    exploratory = len(gates) == 10 and all(gates.values())
    official = design["eligible"] and exploratory
    return {
        "split": split, "worlds": len(dataset), "episodes": sum(len(w.episodes) for w in dataset),
        "design": design, "interpretation": INTERPRETATION,
        "scoring": {"lambda_c": LAMBDA_C, "stale_penalty": STALE_PENALTY,
                    "collateral_penalty": COLLATERAL_PENALTY, "abstain_credit": ABSTAIN_CREDIT,
                    "c_eval_synth": PROBE},
        "bootstrap": {"draws": DRAWS, "seed": SEED, "clusters": len(clusters),
                      "method": "paired percentile 95% CI by parent, stratified by motif and reversal"},
        "overall": overall, "by_motif": motifs, "interactions": interactions,
        "action_counts": {arm: dict(counts) for arm, counts in actions.items()},
        "flat_capacity_sweep": _flat_sweep(dataset, results["flat_rl"]),
        "checks": checks, "gates": gates, "exploratory_pass": exploratory,
        "official_signoff": official, "G2A_CPU_DISCRIMINATION_PASS": official,
    }


run_benchmark = evaluate_benchmark


def _number(value):
    scaled = round(value * 10000)
    whole, part = divmod(abs(scaled), 10000)
    return f"{'-' if scaled < 0 else ''}{whole}.{part:04d}"


def _cell(interval):
    if interval is None:
        return "—"
    mean, lo, hi = (_number(interval[key]) for key in ("mean", "low", "high"))
    return f"{mean} [{lo}, {hi}]"


def _markdown(report):
    boot, checks, gates = report["bootstrap"], report["checks"], report["gates"]
    counts = report["action_counts"]
    shocks = report["design"]["second_shocks"]
    bindings = report["design"]["or_bindings"]
    lines = [
        "# Gate G2a CPU structural discrimination",
        "",
        f"**G2A_CPU_DISCRIMINATION_PASS = {report['G2A_CPU_DISCRIMINATION_PASS']}** "
        f"({sum(gates.values())}/{len(gates)} gates)",
        "",
        f"official_signoff = {report['official_signoff']} · exploratory_pass = {report['exploratory_pass']}",
        "",
        f"{report['split']} · {report['worlds']} worlds · {report['episodes']} episodes per arm · "
        f"{report['design']['pairs'].get(TWINS, 0)} twin pairs · "
        f"{report['design']['pairs'].get(D3, 0)} clamped pairs · {report['design']['reversals']} second shocks",
        "",
        f"Brackets show 95% percentile intervals from {boot['draws']:,} paired bootstrap draws "
        f"with seed {boot['seed']}. The {boot['clusters']} parent clusters retain all episodes and "
        "both worlds of each pair. Resampling preserves motif and reversal counts.",
        "",
        "Task B, Task A and cost are mean cumulative totals per world. Other columns are "
        "mean episode rates. OR preservation averages post-shift rates per OR world. Reversal worlds also "
        "count toward the full amortized lift group.",
        "",
        f"Utility discounts costs by {LAMBDA_C}. Task B subtracts {STALE_PENALTY} times the "
        f"stale share and {COLLATERAL_PENALTY} times the damaged OR demand. Evidence-backed "
        f"abstention earns {ABSTAIN_CREDIT} before costs and counts as zero delivery. Reuse "
        "counts correct held-out demand served through an earlier lift.",
        "",
        report["interpretation"],
        "",
        f"Mixed workloads include {shocks.get('localized', 0)} one-setting exceptions and "
        f"{shocks.get('global', 0)} persistent global reversals. Every non-clamped world offers "
        "paid observations at x and x+1 per sensor. Each OR branch feeds one AND client. "
        "The OR worlds require switching to clause 1 in "
        f"{bindings.get('rebind_1', 0)} worlds, switching to clause 0 in {bindings.get('rebind_0', 0)} "
        f"and keeping clause 0 in {bindings.get('keep_0', 0)}.",
        "",
        f"Shift schedules and matched first-shift histograms verified = "
        f"{report['design']['valid_shift_timing']}.",
        "",
        "Current-query evaluation runs the installed predictor for free on public targets, "
        "sensor roots and nodes inspected this episode. Only held-out deployment connects "
        "OR monitors to live feeds. "
        f"Off-query evaluations cost {PROBE} each. The public value matcher combines a paid "
        "synthetic point with the free current point to normalize client laws and rank sensors "
        "using the coefficient grid. Hidden control relays are calibrated to prevent identification "
        "from nominal signals alone, including measurements across episodes.",
        "",
        "Hegel, the oracle, the reactive and patch-on-lift caches and all three OR controls skip "
        "monitoring after a sensor lift while the set of public obligation IDs remains unchanged "
        "since commissioning. The unoptimized reactive control continues monitoring. "
        "The two patch-only controls test the same restriction with different memory implementations. "
        "The flat_rl baseline retrieves four records per demand batch.",
        "",
        "Gains compare Hegel with each listed architecture. Positive values favor Hegel. "
        "Cost and stale deployment gains are reductions. Gate decisions use exact fractions.",
        "",
        "## Acceptance gates",
        "",
        *(f"- {'PASS' if passed else 'FAIL'} `{name}`" for name, passed in gates.items()),
        "",
        f"Oracle full delivery over {checks['solvable_episodes']} solvable episodes was "
        f"{checks['oracle_full_delivery']}. The role reconstruction rate was "
        f"{checks['role_reconstruction_rate']}. Empty-delivery OR preservation was "
        f"{checks['empty_or_preservation']}.",
        "",
        f"Hegel preserved all held-out outputs in {checks['scoped_exceptions_preserved']} "
        "localized cases where reactive lifting failed and "
        f"{checks['global_reversals_repaired']} global reversals where patching failed.",
        "",
        "Short-horizon cost savings per world (cache cost minus Hegel cost) include probes. "
        "The gate retains the original always-monitoring control. Skipping probes after a lift "
        "can offset or exceed Hegel's savings on repair fees.",
        "",
        f"- `{checks['short_horizon_comparator']}` "
        f"{', '.join(map(str, checks['short_horizon_cost_savings'])) or 'unavailable'}",
        "- `graph_cache_reactive_lift` "
        f"{', '.join(map(str, checks['short_horizon_optimized_cost_savings'])) or 'unavailable'}",
        "",
        "## Action counts",
        "",
        "Writes and switches count accepted actions. Inspections, synthetic evaluations and "
        "off-query sensor witnesses count purchases. Witnesses exclude clamp interventions.",
        "",
        "| Architecture | inspect_dep | synthetic_evaluate | scope_witness | local_patch | schema_lift | rebind |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *(f"| {arm} | {c['inspect_dep']} | {c['synthetic_evaluate']} | {c['scope_witness']} | "
          f"{c['local_patch']} | {c['schema_lift']} | "
          f"{c.get('accepted_rebind', 0)} |" for arm, c in counts.items()),
        "",
        "## Flat memory capacity sweep",
        "",
        "| Retrieval | Task B | Cost | Stale deployment |",
        "|---|---:|---:|---:|",
        *(f"| {arm} | {row['task_b']} | {row['cost']} | {row['stale_deployment']} |"
          for arm, row in report["flat_capacity_sweep"].items()),
        "",
        "## Twin certificate",
        "",
        "Twin regret measures the weighted held-out accuracy loss at the first shift. "
        "A blind actor can buy one lift, but cannot also buy a diagnostic patch. "
        "The two feasible root repairs succeed on opposite orientations.",
        "",
        "| Pair | Delta / 2 | Blind regret | Hegel regret | Certified |",
        "|---:|---:|---:|---:|---|",
        *(f"| {i} | {pair['delta'] / 2} | {pair['blind_regret']} | {pair['hegel_regret']} "
          f"| {pair['passed']} |" for i, pair in enumerate(checks["twin_pairs"], 1) if "delta" in pair),
        "",
        "## Task B interactions",
        "",
        f"- Topology against flat memory on reconvergence, OR and twins, adjusted for stationary "
        f"controls, was {_cell(report['interactions']['delta_topology'])}.",
        f"- Lift against graph_cache_reactive_lift on recurring worlds, adjusted for stationary controls, "
        f"was {_cell(report['interactions']['delta_lift'])}.",
    ]
    for name, group in (("Overall", report["overall"]), *report["by_motif"].items()):
        if not group["worlds"]:
            continue
        lines.extend(["", f"## {name} ({group['worlds']} worlds)"])
        for key, title in (("arms", "Architecture"), ("contrasts", "Gain over")):
            lines.extend([
                "", f"| {title} | Task B | Task A | Delivery | Held out | Stale | OR | Cost | Reuse |",
                "|---|" + "---:|" * len(METRICS),
            ])
            for arm, row in group[key].items():
                cells = " | ".join(_cell(row[k]) for k in METRICS)
                lines.append(f"| {arm} | {cells} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    report = run_benchmark(args.split, args.worlds)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "g2a_cpu_benchmark_report"
    path.with_suffix(".json").write_text(json.dumps(report, default=str, indent=2) + "\n",
                                        encoding="utf-8")
    md = _markdown(report)
    path.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md.split("\n## reconvergent_shift", 1)[0])
    return 0 if report["G2A_CPU_DISCRIMINATION_PASS"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
