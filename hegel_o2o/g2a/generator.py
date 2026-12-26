"""Deterministic parent sampling. No actor receives a seed, motif, pair ID or orientation."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from random import Random

from hegel_o2o.manifest import SplitCustodyError

from .types import (
    H, INTERVENTION, EpisodeSpec, NodeInfo, NodeSpec, Obligation, PersistentWorldSpec, Probe, Split,
)


# A DEV block has 64 worlds in 54 parent clusters. The 16 twin worlds are
# eight pairs, and four clamped worlds supply two more paired clusters.
MOTIF_COUNTS = {
    "reconvergent_shift": 12,
    "or_preservation": 12,
    "amortized_lift_vs_patch": 16,
    "dependency_swapped_twins": 16,
    "true_identifiability": 4,
    "stationary_negative_control": 4,
}


def _digest(*parts: object) -> str:
    return hashlib.sha256("|".join(map(str, ("g2a", *parts))).encode()).hexdigest()


@dataclass(frozen=True)
class _Monitor(NodeSpec):
    """Private initial wiring. The actor can read its current binding."""

    initial_clause_idx: int


def _assignment(split, block, motif, index, cases):
    """Shuffle a balanced block independently of wiring and shock timing."""
    order = list(cases) * 4
    Random(_digest(split.value, block, motif, "assignment")).shuffle(order)
    return order[index]


def _timing(split, block, motif, index):
    """Balance first-shift hazards independently of the reversal indicator."""
    if motif == "stationary_negative_control":
        return None, None
    if motif == "true_identifiability":
        return 0, None
    rng = Random(_digest(split.value, block, motif, "timing"))
    if motif == "amortized_lift_vs_patch":
        # A later reversal must still fit by t=6. Both strata have exactly the
        # same first-shift histogram, independently shuffled across parents.
        times = list(range(1, 6))
        times += rng.sample(times, 3)
        reverse = index % 2
        order = Random(_digest(split.value, block, motif, reverse, "order"))
        order.shuffle(times)
        shift = times[index // 2]
        hazard = Random(_digest(split.value, block, motif, index, "reversal"))
        return shift, hazard.randint(shift + 1, 6) if reverse else None
    times = list(range(1, 7))
    if motif == "dependency_swapped_twins":
        times += rng.sample(times, 2)
        index //= 2
    else:
        times *= 2
    rng.shuffle(times)
    return times[index], None


def _sample(split: Split, motif: str, index: int, block: int) -> PersistentWorldSpec:
    twins = motif == "dependency_swapped_twins"
    clamped = motif == "true_identifiability"
    recurring = motif == "amortized_lift_vs_patch"
    single_setting = motif == "reconvergent_shift"
    paired = twins or clamped
    cluster = _digest(split.value, block, motif, index // 2 if paired else index)
    rng = Random(cluster)
    shift, reversal = _timing(split, block, motif, index)
    global_reversal = reversal is not None and _assignment(
        split, block, motif, index // 2, (False, True))
    # Replicate the *same* observable role vector across independent hidden wirings.
    roles_rng = Random(_digest(split.value, block, motif, index // (8 if twins else 4), "roles"))
    size = roles_rng.randint(32, 44)
    roles = [roles_rng.choice(("filter", "channel", "unit", "register")) for _ in range(size)]
    names = [f"n{i:02d}" for i in range(size)]
    rng.shuffle(names)
    nodes: dict[str, NodeSpec] = {}
    levels: dict[str, int] = {}
    depth = rng.randint(3, 5)

    def add(*clauses, law=None, initial=None):
        name = names[len(nodes)]
        levels[name] = 1 + max((levels[p] for c in clauses for p in c), default=-1)
        gain, bias = law or (F(rng.randint(1, 8), 4), F(rng.randint(-6, 6)))
        args = (name, roles[int(name[1:])], gain, bias, clauses)
        nodes[name] = NodeSpec(*args) if initial is None else _Monitor(*args, initial)
        return name

    def chain(source, length):
        for _ in range(length):
            if source == a and (single_setting or recurring or motif == "stationary_negative_control"):
                # Draw the commissioned relay output independently of the raw
                # sensor. Otherwise even two *on-query* evaluations in different
                # episodes fingerprint the source via the coefficient grid.
                sensor = nodes[source]
                gain = F(rng.randint(1, 8), 4) / sensor.scale
                bias = F(rng.randint(-6, 6)) - gain * sensor.offset
                source = add((source,), law=(gain, bias))
            else:
                source = add((source,))
        return source

    scales = rng.sample(range(1, 17), 8)
    offsets = rng.sample(range(-12, 13), 8)
    roots = [add(law=(F(k, 4), F(bias))) for k, bias in zip(scales, offsets)]
    a, b, c = roots[:3]
    shifted = (a, b) if twins else (a,)
    load_roots = ()
    short_client = None
    if twins or motif == "or_preservation":
        # Distinct raw sensors and independent relay chains can still supply
        # the same nominal calibrated signal. Keep both branches in both twins.
        target_gain, target_bias = F(rng.randint(1, 8), 3), F(rng.randint(-5, 5))

        def calibrated(source, length):
            gain, bias = nodes[source].scale, nodes[source].offset
            for _ in range(length - 1):
                source = add((source,))
                relay = nodes[source]
                gain, bias = relay.scale * gain, relay.scale * bias + relay.offset
            k = target_gain / gain
            return add((source,), law=(k, target_bias - k * bias))

        if twins:
            # Only one downstream premise differs. Equal depths keep the
            # subsequent random attachment pool invariant to the swap.
            length = rng.randint(1, depth - 1)
            pair = calibrated(a, length), calibrated(b, length)
            high = chain(pair[index % 2], depth - length)
            demand = [Obligation(high, F(4, 5)), Obligation(c, F(1, 5))]
            roots = [a, b]
        else:
            initial, drift = _assignment(split, block, motif, index, ((0, 0), (1, 1), (0, 1)))
            left = calibrated(a, rng.randint(2, 4))
            right = calibrated(b, rng.randint(2, 4))
            shifted = ((a, b)[drift],)
            clients = [add((left,), (right,), initial=initial) for _ in range(2)]
            # Each monitor input also supplies one AND client, independently of drift.
            for branch in rng.sample((left, right), 2):
                clients.append(add(tuple(rng.sample((branch, c), 2))))
            demand = [Obligation(k, F(1, 4)) for k in clients]
    elif clamped:
        ell, rate = F(rng.randint(2, 5)), F(rng.randint(5, 9))
        relays = [chain(a, 1) for _ in range(2)]
        chain(rng.choice(relays), depth - 1)
        demand = [Obligation(a, F(1))]
        roots = [a]
    else:
        # Every downstream workload combines a reconvergent control signal
        # with an independent load. At most 19 paid rows cover the entire DAG
        # upstream of the demand batch within the shared commissioning budget.
        load_roots = (c,)
        if single_setting:
            lengths = [rng.randint(2, 4) for _ in range(3)]
            count = rng.randint(4, 6)
            lanes = [chain(a, n) for n in lengths]
            reference = chain(c, rng.randint(1, min(3, 19 - count - sum(lengths))))
        else:
            # The first requests exercise a shorter path than later batches.
            # Commission both at t=0, including in the stationary control.
            lengths = rng.choice(([3, 3, 3, 4], [2, 3, 4, 4]))
            rng.shuffle(lengths)
            count = 4
            prefix = chain(a, 2)
            short_client = add(tuple(rng.sample([prefix, c], 2)))
            lanes = [chain(prefix, lengths[0] - 2), *(chain(a, n) for n in lengths[1:])]
            reference = chain(c, 1)
        demand = []
        for _ in range(count):
            if single_setting:
                parents = [reference, *rng.sample(lanes, rng.randint(2, len(lanes)))]
            else:
                # The full batch consumes all four channels. Different clients
                # combine these with either the raw or the transformed load.
                parents = [rng.choice((reference, c)), *lanes]
            rng.shuffle(parents)
            demand.append(Obligation(add(tuple(parents)), F(1, count)))

    while len(nodes) < size:
        pool = [k for k, level in levels.items() if level < depth]
        add(tuple(rng.sample(pool, rng.choice((1, 1, 2, 3)))))
    rng.shuffle(demand)
    rng.shuffle(roots)
    by_id = tuple(nodes[k] for k in sorted(nodes))
    # Leave x+1 distinct from every held-out setting and subsequent demand.
    queries = rng.sample(range(10, 400, 2), 3 * H)
    changed = tuple((k, nodes[k].scale + rng.randint(1, 4), nodes[k].offset) for k in shifted)
    # Both scopes have the same law at the point of contradiction. Only a
    # different setting distinguishes a one-off exception from a new regime.
    second = ((a, nodes[a].scale / rng.randint(3, 97), nodes[a].offset),)
    solvable = not clamped or index < 2
    episodes = []
    for t in range(H):
        x, u, v = map(F, queries[3 * t:3 * t + 3])
        obligations = tuple(demand)
        if short_client is not None:
            if t == 0:
                batch = [short_client, *(o.node_id for o in demand)]
                rng.shuffle(batch)
                obligations = tuple(Obligation(k, F(1, len(batch))) for k in batch)
            elif t < H // 2:
                obligations = (Obligation(short_client, F(1)),)
        visible = set(roots) | {o.node_id for o in obligations}
        public = tuple(NodeInfo(n.node_id, n.role, n.scale, n.offset) if n.node_id in visible
                       else NodeInfo(n.node_id, n.role, None, None) for n in by_id)
        budget = F(37, 50) if twins and t else F(43, 50)
        overrides = changed if shift is not None and t >= shift else ()
        if global_reversal and t >= reversal:
            overrides = second
        probes = [Probe("sample-" + k, k, x) for k in roots]
        if not clamped:
            # The presence of a scope witness cannot identify a second-shock workload.
            probes.extend(Probe("witness-" + k, k, x + 1) for k in roots)
            rng.shuffle(probes)
        else:
            budget = F(91, 100) if solvable else F(9, 50)
            probes = [Probe("clamp-" + k, k, ell) for k in (a, *relays)]
            if solvable:
                probes.append(Probe("release", a, 2 * ell, INTERVENTION))
            overrides = ((a, rate, F()),) if index % 2 == 0 else ((a, F(), rate * ell),)
        hidden = (F(-rng.randint(1, 10)), F(rng.randint(1, 9), 7), F())
        episodes.append(EpisodeSpec(
            t=t, nodes=public, query=x, obligations=obligations, probes=tuple(probes),
            budget=budget, clamp=ell if clamped else None, single_setting=single_setting,
            held_out=(u, v), verification=hidden, overrides=overrides, load_roots=load_roots,
            exceptions=second if t == reversal and not global_reversal else (),
        ))
    return PersistentWorldSpec(_digest(cluster, index), cluster, split, motif, by_id,
                               tuple(episodes), shift, reversal, solvable)


def generate_worlds(split: str | Split = Split.DEV, worlds: int = 64, *,
                    allow_sealed: bool = False) -> tuple[PersistentWorldSpec, ...]:
    """Sample deterministic 64-world blocks. Only custody tests may open sealed_confirm."""
    try:
        split = Split(split.lower())
    except (ValueError, AttributeError) as exc:
        raise SplitCustodyError("Unsupported G2a split") from exc
    if split == Split.SEALED_CONFIRM and allow_sealed is not True:
        raise SplitCustodyError("Sealed G2a parents require explicit custody-test access")
    if type(worlds) is not int or worlds < 1:
        raise ValueError("worlds must be a positive integer")
    layout = [(motif, i) for motif, n in MOTIF_COUNTS.items() for i in range(n)]
    return tuple(_sample(split, *layout[i % len(layout)], i // len(layout)) for i in range(worlds))


def role_reconstruction_rate(worlds: tuple[PersistentWorldSpec, ...]) -> F:
    """Best in-sample exact-vector lookup, including even a memorizing classifier."""
    groups = defaultdict(Counter)
    for w in worlds:
        signature = w.motif, tuple(n.role for n in w.nodes)
        groups[signature][tuple(n.support_clauses for n in w.nodes)] += 1
    return F(sum(max(c.values()) for c in groups.values()), len(worlds))
