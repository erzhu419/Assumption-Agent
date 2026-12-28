"""Fresh product prior, TRAIN fixtures, and matched counterfactual histories."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction as F
from random import Random

from hegel_o2o.manifest import SplitCustodyError

from .types import (
    EXCEPTION_X, H, K, NOMINAL, PROBE, PROBE_RECALL, RECALL_BUDGET,
    SHIFT_BUDGET, EpisodeSpec, Probe, PublicEpisode, Split, World,
)

S_RECALL = tuple(F(i, 4) for i in range(1, 17))
S_B = tuple(F(i, 4) for i in range(17, 33))
X_VALUES = tuple(F(-i) for i in range(101, 117))
BIAS = {"A": F(7), "C": F(-5), "B": F(7), "N": NOMINAL[1]}
SCHEDULE = "NACBBACA"
SCOPE = "scope_recall_return"
EXPIRED = "expired_lineage"
EXCEPTION = "regime_exception"
STATIONARY = "stationary_control"
UNCHANGED, IRRELEVANT, ALTERNATE, INVALID = "unchanged", "irrelevant", "alternate", "invalid"

# Nodes with a version increment and nodes quarantined on the first recall.
OrRevision = tuple[tuple[int, ...], tuple[int, ...]]


def _world(rng: Random, block: int, motif: str, case: str, exception: F | None,
           traffic: str, or_revision: OrRevision | None) -> World:
    stationary = motif == STATIONARY
    expires = motif == EXPIRED
    # Separate draws with replacement, also after a causally relevant revision.
    laws = {r: (rng.choice(S_RECALL), BIAS[r]) for r in "AC"}
    laws.update(N=NOMINAL, B=(rng.choice(S_B), BIAS["B"]))
    revised = {r: (rng.choice(S_RECALL), BIAS[r]) for r in "AC"} if expires else {}
    expired_x = case == INVALID and motif == EXCEPTION
    disjunctive = or_revision is not None or (not expires and rng.choice((False, True)))
    clauses = ((2,), (5,)) if disjunctive else ((2, 5),)
    bump = quarantine = ()
    if or_revision is not None:
        bump, quarantine = or_revision
    elif expires:
        bump = (rng.choice((2, 5)),)
    elif case == IRRELEVANT or expired_x:
        bump = (9,)
    versions = {d: rng.randint(1, 3 if d in bump else 4) for d in (2, 5, 9)}
    new_x = rng.choice(X_VALUES) if expired_x else None
    episodes = []
    for t, r in enumerate("N" * H if stationary else SCHEDULE):
        if t == (7 if expired_x else 5):
            for d in bump:
                versions[d] += 1
            if expired_x:
                exception = new_x
        recall = t >= 5
        x_point = motif == EXCEPTION and t == 7
        q = EXCEPTION_X if x_point else F(53 + 6 * t)
        tariff = PROBE_RECALL if recall else PROBE
        probes = [Probe(K, q, tariff)]
        required = []
        telemetry = []
        if motif == EXCEPTION and t == 1:
            required.append(Probe(K, EXCEPTION_X))
        if t == 4 and not stationary:
            # Each monitoring bank supplies simultaneous independent readings.
            banks, channels = (1, 1) if traffic == "short" else (6, 6)
            for j in range(banks):
                required.append(Probe(50 + j, F(100 + j)))
                readings = tuple((60 + i, F(rng.randrange(10, 100))) for i in range(channels))
                telemetry.append((50 + j, readings))
        public = PublicEpisode(
            t, r, q, BIAS[r], RECALL_BUDGET if recall else SHIFT_BUDGET,
            tuple(probes + required), tuple(sorted(versions.items())), clauses,
            quarantine if recall else (), tuple(required),
        )
        # B generalization is scored entirely off the serviced point. Ordinary
        # requests include it and four further loads. X is a single setting.
        held = (q,) if x_point else tuple(q + j for j in range(int(t in (3, 4)), 5))
        law = revised.get(r, laws[r]) if recall else laws[r]
        episodes.append(EpisodeSpec(public, law, held, (F(-1), F(0), F(3)),
                                    exception if r == "A" else None, tuple(telemetry)))
    return World(Split.TRAIN, block, motif, case, tuple(episodes))


def generate_worlds(seed: int = 0, *, split: Split = Split.TRAIN,
                    traffic: str = "short") -> tuple[World, ...]:
    """Two randomized 64-template blocks. No loader or fallback for other splits."""
    if split is not Split.TRAIN:
        raise SplitCustodyError("Only synthetic TRAIN is open")
    if traffic not in ("short", "dense"):
        raise ValueError("Expected short or dense monitoring traffic")
    worlds = []
    for block in range(2):
        rng = Random(f"g2a-v3/{seed}/{block}")
        # Of 108 changing worlds, exactly 27 per primary lineage challenge.
        # The 24 expired laws and three independently expired X points are
        # separate tests. Node 09 is irrelevant to both laws but supports X.
        cases = [UNCHANGED] * (9 + block) + [IRRELEVANT] * (14 - block) + [ALTERNATE] * 9
        plan = [(SCOPE, c) for c in cases] + [(EXPIRED, INVALID)] * 12
        plan += [(EXCEPTION, UNCHANGED)] * 4 + [(EXCEPTION, ALTERNATE)] * (4 + block)
        plan += [(EXCEPTION, INVALID)] * (2 - block) + [(STATIONARY, "stationary")] * 10
        rng.shuffle(plan)
        # Balance branch identity and quarantine in the 13 and 14 alternates.
        alternates = [((d,), q) for d in (2, 5) for q in ((), (d,))] * 3
        alternates += [((2,), (2,))] if block == 0 else [((5,), (5,)), ((2,), ())]
        # Six AND expiries (None), six OR expiries. A quarantined branch
        # can still match its pin, but the grounded alternative has changed.
        expired = [None] * 6 + [
            ((2, 5), ()), ((2, 5), ()),
            ((2,), (5,)), ((5,), (2,)),
            ((2, 5), (2,)), ((2, 5), (5,)),
        ]
        rng.shuffle(alternates)
        rng.shuffle(expired)
        # Sample without replacement within a block only.
        xs = iter(Random(f"exception/{seed}/{block}").sample(X_VALUES, 10))
        for slot, (motif, case) in enumerate(plan):
            draw = Random(f"world/{seed}/{block}/{slot}")
            y = next(xs) if motif == EXCEPTION else None
            revision = None
            if case == ALTERNATE:
                revision = alternates.pop()
            elif motif == EXPIRED:
                revision = expired.pop()
            worlds.append(_world(draw, block, motif, case, y, traffic, revision))
    return tuple(worlds)


def _different(value: F, support: tuple[F, ...]) -> F:
    return support[(support.index(value) + 1) % len(support)]


def paired_world(world: World, recall: int) -> World:
    """Intervene on the requested history only, preserving current deployment.

    At 6 the previous active law is A so only C may vary. At 5 and 7
    change A (including any X), keeping B and C fixed. After expiry the
    independent replacement law is held fixed.
    """
    if recall not in (5, 6, 7):
        raise ValueError("Expected a recall index")
    regime = SCHEDULE[recall]
    episodes = []
    for ep in world.episodes:
        if ep.public.regime == regime and (
                ep.public.t < 5 or world.motif != EXPIRED or recall == 7):
            a, b = ep.law
            y = ep.exc_y
            if y is not None and not (world.case == INVALID and ep.public.t == 7):
                y = _different(y, X_VALUES)
            ep = replace(ep, law=(_different(a, S_RECALL), b), exc_y=y)
        episodes.append(ep)
    return replace(world, episodes=tuple(episodes))
