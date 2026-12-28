"""Fresh product prior, TRAIN fixtures, and matched counterfactual histories."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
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


@dataclass(frozen=True)
class WorldRecord:
    """Host-only lineage and traffic labels. The actor sees public replies."""

    world_id: str
    cluster_id: str
    block: int
    slot: int
    traffic: str
    world: World

    @property
    def split(self):
        return self.world.split

    @property
    def motif(self):
        return self.world.motif

    @property
    def case(self):
        return self.world.case

    @property
    def episodes(self):
        return self.world.episodes


def _record(seed: str, slot: int, traffic: str, world: World) -> WorldRecord:
    # One factual intervention per parent in the primary manifests.
    parent = sha256(f"{seed}/{slot}".encode()).hexdigest()
    world_id = sha256(f"{parent}/{traffic}/{world!r}".encode()).hexdigest()
    return WorldRecord(world_id, parent, world.block, slot, traffic, world)


def _short_slots(worlds: tuple[World, ...], seed: str, block: int) -> set[int]:
    """Split each even stratum exactly. Pair odd leftovers within each motif."""
    rng = Random(f"{seed}/traffic")
    strata = {}
    for i, world in enumerate(worlds):
        # In particular balance the AND and OR subtypes of EXPIRED.
        subtype = len(world.episodes[5].public.clauses) if world.motif == EXPIRED else 0
        strata.setdefault((world.motif, world.case, subtype), []).append(i)
    short, odd = set(), {}
    for (motif, case, _), slots in strata.items():
        rng.shuffle(slots)
        short.update(slots[:len(slots) // 2])
        if len(slots) % 2:
            odd.setdefault(motif, []).append((case, slots[-1]))
    # Alternate which of the two odd cases gets the extra short world.
    # All TRAIN (motif, case) totals then balance exactly over eight blocks.
    offset = (1 + block + block // 2) % 2
    for remainders in odd.values():
        short.update(i for _, i in sorted(remainders)[offset::2])
    return short


@lru_cache(maxsize=11)
def _neural_block(split: Split, block: int, seed: str) -> tuple[WorldRecord, ...]:
    # The canonical generator isolates slot draws, so changing the traffic
    # never resamples the latent law, exception or dependency revision.
    start = (block % 2) * 64
    short, dense = (generate_worlds(seed, traffic=k)[start:start + 64] for k in ("short", "dense"))
    selected = _short_slots(short, seed, block)
    return tuple(_record(seed, i, "short" if i in selected else "dense",
                         replace(short[i] if i in selected else dense[i], split=split, block=block))
                 for i in range(64))


def generate_neural_worlds(split: Split | str = Split.TRAIN, *,
                           train_blocks: int = 8) -> tuple[WorldRecord, ...]:
    """Build only the declared neural TRAIN, TRAIN_DIAG or DEV population."""
    if split in (Split.TRAIN, "TRAIN"):
        if type(train_blocks) is not int or not 1 <= train_blocks <= 8:
            raise ValueError("Expected between one and eight TRAIN blocks")
        blocks, name, split = range(train_blocks), "train", Split.TRAIN
    elif split in ("TRAIN_DIAG", "train_diag"):
        blocks, name, split = (8,), "train-diag", Split.TRAIN
    elif split in (Split.DEV, "DEV"):
        blocks, name, split = range(2), "dev", Split.DEV
    else:
        raise SplitCustodyError("No generator for this split")
    return tuple(record for b in blocks for record in _neural_block(split, b, f"g2a-v3-{name}/{b}"))


LINEAGE_FAMILIES = ("a_expires_c_valid", "c_expires_a_valid", "both_valid_irrelevant",
                    "both_expire_different_deps")
LINEAGE_V2_MOTIF = "lineage_stress_v2"
LINEAGE_FLIP_MOTIF = "lineage_flip"
LINEAGE_FLIP_V2_MOTIF = "lineage_flip_v2"


def generate_lineage_stress_worlds(split: Split = Split.TRAIN) -> tuple[WorldRecord, ...]:
    """Cross the historical pin used by A and C under common current inputs."""
    if split is not Split.TRAIN:
        raise SplitCustodyError("Lineage stress is a standalone TRAIN diagnostic")
    records = []
    for i in range(32):
        traffic = "short" if i % 2 == 0 else "dense"
        seed = f"g2a-v3-train-diag-lineage-stress/{i}"
        rng = Random(seed)
        base = _world(rng, 0, SCOPE, UNCHANGED, None, traffic, ((), ()))
        versions = {d: rng.randint(1, 3) for d in (2, 5, 9)}
        replacement = {r: (rng.choice(S_RECALL), BIAS[r]) for r in "AC"}
        for family_idx, family in enumerate(LINEAGE_FAMILIES):
            # B always pins 05, and both crossed histories reach recall with
            # the same active binding even if the earlier R commands differ.
            a, c = (5, 2) if family_idx == 1 else (2, 5)
            pins = {1: a, 2: c, 3: 5}
            episodes = []
            for t, spec in enumerate(base.episodes):
                dv = versions.copy()
                if t >= 5:
                    dv[9 if family_idx == 2 else 2] += 1
                if t >= 6 and family_idx == 3:
                    dv[5] += 1
                quarantine = tuple(d for d in (2, 5) if t in pins and d != pins[t])
                public = replace(spec.public, dv=tuple(sorted(dv.items())), quarantine=quarantine)
                law = spec.law
                if t >= 5 and public.regime in replacement:
                    dep = a if public.regime == "A" else c
                    if dv[dep] != versions[dep]:
                        law = replacement[public.regime]
                episodes.append(replace(spec, public=public, law=law))
            world = replace(base, motif="lineage_stress", case=family, episodes=tuple(episodes))
            records.append(_record(f"{seed}/{family}", 32 * family_idx + i, traffic, world))
    return tuple(sorted(records, key=lambda r: r.slot))


def generate_lineage_stress_v2_worlds(split: Split = Split.TRAIN) -> tuple[WorldRecord, ...]:
    """Match current deployments across families and balance traffic, revision and B pin."""
    if split is not Split.TRAIN:
        raise SplitCustodyError("Lineage stress v2 is a standalone TRAIN diagnostic")
    records = []
    for i in range(32):
        traffic = "short" if i % 2 == 0 else "dense"
        changed_dep, other_dep = (2, 5) if (i // 2) % 2 == 0 else (5, 2)
        b_pin = 2 if (i // 4) % 2 == 0 else 5
        seed = f"g2a-v3-train-diag-lineage-stress-v2/{i}"
        rng = Random(seed)
        base = _world(rng, 0, SCOPE, UNCHANGED, None, traffic, ((), ()))
        versions = {d: rng.randint(1, 3) for d in (2, 5, 9)}
        # Hold the law installed at t=5 fixed so it cannot identify C's
        # validity at t=6. Independent replacement draws can coincide.
        a_at_5 = (rng.choice(S_RECALL), BIAS["A"])
        a_hist_expired = (rng.choice(S_RECALL), BIAS["A"])
        c_at_2 = (rng.choice(S_RECALL), BIAS["C"])
        c_at_6_expired = (rng.choice(S_RECALL), BIAS["C"])
        for family_idx, family in enumerate(LINEAGE_FAMILIES):
            a_pin, c_pin = (other_dep, changed_dep) if family_idx == 1 else (changed_dep, other_dep)
            pins = {1: a_pin, 2: c_pin, 3: b_pin}
            episodes = []
            for t, spec in enumerate(base.episodes):
                dv = versions.copy()
                if t >= 5:
                    dv[9 if family_idx == 2 else changed_dep] += 1
                if t >= 6 and family_idx == 3:
                    dv[other_dep] += 1
                quarantine = tuple(d for d in (2, 5) if t in pins and d != pins[t])
                public = replace(spec.public, dv=tuple(sorted(dv.items())), quarantine=quarantine)
                law = spec.law
                if public.regime == "A":
                    law = a_hist_expired if t == 1 and family_idx in (0, 3) else a_at_5
                elif public.regime == "C":
                    law = c_at_6_expired if t == 6 and family_idx in (1, 3) else c_at_2
                episodes.append(replace(spec, public=public, law=law))
            world = replace(base, motif=LINEAGE_V2_MOTIF, case=family, episodes=tuple(episodes))
            records.append(_record(f"{seed}/{family}", 32 * family_idx + i, traffic, world))
    return tuple(sorted(records, key=lambda r: r.slot))


def generate_lineage_flip_worlds(split: Split = Split.TRAIN) -> tuple[WorldRecord, ...]:
    """Flip historical validity independently for A and C under fixed numeric laws."""
    if split is not Split.TRAIN:
        raise SplitCustodyError("Lineage flip is a standalone TRAIN diagnostic")
    records = []
    for i in range(32):
        traffic = "short" if i % 2 == 0 else "dense"
        a_pin, c_pin = (2, 5) if (i // 2) % 2 == 0 else (5, 2)
        b_pin = 2 if (i // 4) % 2 == 0 else 5
        pins = {1: a_pin, 2: c_pin, 3: b_pin}
        seed = f"g2a-v3-train-diag-lineage-flip/{i}"
        rng = Random(seed)
        base = _world(rng, 0, SCOPE, UNCHANGED, None, traffic, ((), ()))
        a_law = (rng.choice(S_RECALL), BIAS["A"])
        c_law = (rng.choice(S_RECALL), BIAS["C"])
        # In each stratum, flipping either bit permutes the same four
        # version pairs. Only comparing history to current reveals expiry.
        outer = i % 8 in (0, 3, 4, 7)
        symbols = {2: (1, 4) if outer else (2, 3), 5: (2, 3) if outer else (1, 4)}
        bit = {2: (i // 8) % 2, 5: i // 16}
        current = {d: symbols[d][bit[d]] for d in (2, 5)}
        expiries = ({a_pin}, {c_pin}, set(), {a_pin, c_pin})
        for family_idx, (family, invalid) in enumerate(zip(LINEAGE_FAMILIES, expiries, strict=True)):
            old = {d: symbols[d][bit[d] ^ int(d in invalid)] for d in (2, 5)}
            episodes = []
            for t, spec in enumerate(base.episodes):
                dv = {**(old if t < 5 else current), 9: 2}
                quarantine = tuple(d for d in (2, 5) if t in pins and d != pins[t])
                public = replace(spec.public, dv=tuple(sorted(dv.items())), quarantine=quarantine)
                law = a_law if public.regime == "A" else c_law if public.regime == "C" else spec.law
                episodes.append(replace(spec, public=public, law=law))
            world = replace(base, motif=LINEAGE_FLIP_MOTIF, case=family, episodes=tuple(episodes))
            records.append(_record(f"{seed}/{family}", 32 * family_idx + i, traffic, world))
    return tuple(sorted(records, key=lambda r: r.slot))


def generate_lineage_flip_v2_worlds(split: Split = Split.TRAIN) -> tuple[WorldRecord, ...]:
    """Flip historical validity on a shared alphabet under fixed current inputs and laws."""
    if split is not Split.TRAIN:
        raise SplitCustodyError("Lineage flip v2 is a standalone TRAIN diagnostic")
    records = []
    for i in range(32):
        traffic = "short" if i % 2 == 0 else "dense"
        a_pin, c_pin = (2, 5) if (i // 2) % 2 == 0 else (5, 2)
        b_pin = 2 if (i // 4) % 2 == 0 else 5
        pins = {1: a_pin, 2: c_pin, 3: b_pin}
        seed = f"g2a-v3-train-diag-lineage-flip-v2/{i}"
        rng = Random(seed)
        base = _world(rng, 0, SCOPE, UNCHANGED, None, traffic, ((), ()))
        a_law = (rng.choice(S_RECALL), BIAS["A"])
        c_law = (rng.choice(S_RECALL), BIAS["C"])
        # When current versions differ, each expired value matches its peer's current version.
        symbols = {2: (1, 2), 5: (1, 2)}
        bit = {2: (i // 8) % 2, 5: i // 16}
        current = {d: symbols[d][bit[d]] for d in (2, 5)}
        expiries = ({a_pin}, {c_pin}, set(), {a_pin, c_pin})
        for family_idx, (family, invalid) in enumerate(zip(LINEAGE_FAMILIES, expiries, strict=True)):
            old = {d: symbols[d][bit[d] ^ int(d in invalid)] for d in (2, 5)}
            episodes = []
            for t, spec in enumerate(base.episodes):
                dv = {**(old if t < 5 else current), 9: 2}
                quarantine = tuple(d for d in (2, 5) if t in pins and d != pins[t])
                public = replace(spec.public, dv=tuple(sorted(dv.items())), quarantine=quarantine)
                law = a_law if public.regime == "A" else c_law if public.regime == "C" else spec.law
                episodes.append(replace(spec, public=public, law=law))
            world = replace(base, motif=LINEAGE_FLIP_V2_MOTIF, case=family, episodes=tuple(episodes))
            records.append(_record(f"{seed}/{family}", 32 * family_idx + i, traffic, world))
    return tuple(sorted(records, key=lambda r: r.slot))
