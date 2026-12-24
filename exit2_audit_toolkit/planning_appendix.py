"""Planning algebra and closed, invented allocation fixtures only.

The replay accepts three named cases. Each uses a single synthetic arena,
13 folds, one-day embargo, bounded integer dates, ASCII IDs and predeclared
distinct classes with no alias, conflict or dependency edges. Assume complete
history, isolated fits and views, fixed causal settings and a sealed K2.
There is no roster input, acquisition, allocation search or repair.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from math import comb

from .schema import EvidenceLayer, canonical_json_bytes, rational, require, sha256_bytes


def tail(n, k, p):
    """Inclusive binomial upper tail with exact arithmetic."""
    p = rational(p)
    require(type(n) is int and type(k) is int and 0 <= k <= n and 0 <= p <= 1,
            "invalid binomial parameters")
    return sum(comb(n, j) * p**j * (1-p)**(n-j) for j in range(k, n+1))


@dataclass(frozen=True)
class _Offer:
    slot: str
    stage: int
    fold: int
    owner: str
    clients: int
    release_days: tuple
    last_input_day: int
    decision_day: int

    def identifiers(self):
        # The declaring class and slot uniquely name every invented manifest.
        prefix = f"{self.owner}/{self.slot}"
        return ({f"{prefix}/client/{j}" for j in range(self.clients)}
                | {f"{prefix}/release/{j}" for j in range(len(self.release_days))}
                | {f"{prefix}/component"})


def _invented_schedule():
    # Protected W1..W3 split ten pairs 4/3/3. I and R are the twin rosters,
    # T the neutral reserves, C the corruption generator, P the paid steps.
    def offer(slot, stage, fold, owner, clients, releases):
        first = 100 * (stage + 1) + 3 * fold
        return _Offer(slot, stage, fold, owner, clients, tuple(range(first, first + releases)),
                      first + 1, first + 4)

    protected = (("W1", 0, 8), ("W2", 0, 6), ("W3", 0, 6), ("I1", 0, 20),
                 ("R1", 0, 20), ("T1", 0, 2), ("T2", 0, 2), ("C1", 0, 8*13),
                 ("P1", 1, 2), ("U1", 2, 1), ("U2", 3, 1), ("P2", 4, 2))
    rows = [offer(slot, stage, 0, f"protected/{slot}", count, min(count, 2))
            for slot, stage, count in protected]
    for fold in range(1, 14):
        # Alternate the two large development blocks. Folds 1 and 4 have
        # disjoint D1/D2 histories. Each fold uses all four development classes.
        roles = (("Cal", 1), ("Nested", 1), ("D1", 20), ("D2", 20))
        for index, (role, count) in enumerate(roles):
            owner = f"dev/{(index + 2 * (fold % 2)) % 4}"
            rows.append(offer(f"{role}/{fold}", index + 5, fold, owner, count,
                              2 if role == "D1" else 1))
        rows.append(offer(f"Eval/{fold}", 9, fold, f"held/{fold}", 10, 2))
    # This unused alternative belongs to the same class as selected Eval/1.
    dormant = offer("Eval/2", 9, 2, "held/1", 10, 2)
    return tuple(sorted(rows, key=lambda row: (row.stage, row.slot))), dormant


def replay_synthetic_allocation(case="clean"):
    """Check simultaneous stages against all previous stages and frozen Eval claims."""
    rows, dormant = _invented_schedule()
    prior = ()
    if case == "chronological_conflict":
        # U1's result now arrives after U2's input cutoff. Both releases still fit.
        cutoff = next(r.last_input_day for r in rows if r.slot == "U2")
        rows = tuple(replace(r, decision_day=cutoff+1) if r.slot == "U1" else r for r in rows)
    elif case == "dormant_eval_prior_exposure":
        prior = (f"{dormant.owner}/{dormant.slot}/component",)
    else:
        require(case == "clean", "only the three invented cases are supported")

    ownership = defaultdict(set)
    releases = defaultdict(list)
    frozen_eval = set()
    for r in rows + (dormant,):
        releases[r.owner].extend(r.release_days)
        ownership[r.owner].update(r.identifiers() | {r.owner})
        if r.stage == 9:
            frozen_eval.update(r.identifiers())
    require(all(len(days) == len(set(days)) for days in releases.values()),
            "ambiguous synthetic release chronology")
    require(dormant.release_days[-1] <= dormant.last_input_day < dormant.decision_day - 1,
            "dormant Eval unavailable")
    protected = [r.owner for r in rows if r.stage < 5]
    held = [r.owner for r in rows if r.stage == 9]
    dev = Counter()
    for r in rows:
        if 5 <= r.stage < 9:
            dev[r.owner] += r.clients
    require(len(set(protected + held)) == len(protected) + len(held) == 25
            and set(dev).isdisjoint(protected + held) and len(dev) == 4, "class overlap")
    for fold in range(1, 14):
        require(len({r.owner for r in rows if r.fold == fold}) == 5, "fold overlap")
    require(len({r.owner for r in rows if r.fold in (1, 4) and r.stage >= 7}) == 6,
            "causal history overlap")
    positions = sum(r.clients for r in rows)
    require(positions == 850 and max(dev.values()) == 146 and len(ownership) == 29,
            "synthetic sizing mismatch")

    exposed = set(prior)
    latest = defaultdict(int)
    errors, trace = [], []
    for stage in range(10):
        batch = [r for r in rows if r.stage == stage]
        disclosed = set()
        for r in batch:
            ids = r.identifiers()
            if r.release_days[-1] > r.last_input_day or r.last_input_day + 1 >= r.decision_day:
                errors.append(f"{r.slot} violates release availability or embargo")
            # All protected results precede every fold. Within a stage the
            # results arrive simultaneously and cannot feed each other.
            predecessor = max(latest[0], latest[r.fold])
            if predecessor > r.last_input_day or predecessor + 1 >= r.decision_day:
                errors.append(f"{r.slot} has an unavailable predecessor")
            if ids & (exposed | disclosed) or (stage != 9 and ids & frozen_eval):
                errors.append(f"{r.slot} reuses a client, release or component")
            if (stage < 5 or stage == 9) and exposed & ownership[r.owner]:
                errors.append(f"{r.slot} has prior class exposure")
            disclosed.update(ids | {r.owner})
        before = len(exposed)
        exposed.update(disclosed)
        for r in batch:
            latest[r.fold] = max(latest[r.fold], r.decision_day)
        trace.append(dict(stage=stage, slots=[r.slot for r in batch],
                          exposed_before=before, exposed_after=len(exposed)))
    inputs = dict(schedule=rows, dormant_eval=dormant, prior=prior)
    return dict(accepted=not errors, violations=errors, stage_trace=trace, inputs=inputs,
                input_sha256=sha256_bytes(canonical_json_bytes(inputs)),
                classes=len(ownership), positions=positions, development_loads=dict(dev))


def run_planning_appendix():
    q = p = e = Fraction(19, 20)
    m = Fraction(1, 100)
    params = dict(arenas=2, protected=12, groups=13, development=4, slots_per_arena=32,
                  alpha=Fraction(1, 20), minimum_wins=10, fair_sign=Fraction(1, 2),
                  comparators=7, metrics=2, sign_gates=28, engineering_gates=2,
                  q=q, p=p, e=e, m=m, rho=0, perfect_matching_given_counts=True)
    minimum = params["protected"] + params["groups"] + params["development"]
    require(minimum == 29 and 2 * minimum == 58, "design arithmetic")
    ten = tail(13, 10, params["fair_sign"])
    nine = tail(13, 9, params["fair_sign"])
    require(ten <= params["alpha"] < nine, "fair-sign threshold")
    gates = params["arenas"] * params["comparators"] * params["metrics"]
    require(gates == params["sign_gates"], "contrast count")
    one_frame = tail(params["slots_per_arena"], minimum, q)
    count_only = one_frame**params["arenas"]
    signs = tail(params["groups"], params["minimum_wins"], p)**gates
    combined = count_only * signs * e**params["engineering_gates"] * (1-m)
    count_digits = round(count_only * 10**10)
    combined_digits = round(combined * 10**10)
    require(count_digits == 8578362673 and combined_digits == 7025786510
            and round(combined * 10**8) == 70257865, "independent planning scenario")
    replay = {name: replay_synthetic_allocation(name) for name in
              ("clean", "chronological_conflict", "dormant_eval_prior_exposure")}
    require(replay["clean"]["accepted"]
            and replay["chronological_conflict"]["violations"] == ["U2 has an unavailable predecessor"]
            and replay["dormant_eval_prior_exposure"]["violations"] ==
            ["Eval/1 has prior class exposure"], "synthetic chronology controls")
    return dict(
        evidence_layer=EvidenceLayer.SCENARIO_ALGEBRA,
        q1_live_screens="HOLD_EXCLUDED_FROM_PAPER", empirical_supply_or_power_implied=False,
        allocation_mode="STRICT_GLOBAL_DISJOINT", parameters=params,
        minimum_per_arena=minimum, minimum_total=2*minimum, sign_tail_10=ten, sign_tail_9=nine,
        one_frame=one_frame, count_only=count_only, sign_passes=signs, combined=combined,
        count_only_10dp=f"0.{count_digits:010d}", combined_10dp=f"0.{combined_digits:010d}",
        assumptions=[
            "Independent slot retention q within and between frames. Assume perfect matching given counts.",
            "Independent groups, contrasts and arenas with strict win probability p. Ties lose.",
            "Independent per-arena engineering pass probability e and one shared omission risk m.",
            "Dependence, selection or common fit effects can invalidate these products.",
            "All parameters are hypothetical. No measured supply, empirical power or live validation.",
        ],
        synthetic_envelope=[
            "One invented arena with fixed classes, ASCII identifiers and bounded integer days.",
            "No aliases or dependency edges. History is complete and all Eval offers are frozen.",
            "Assume isolated fits and views, fixed causal settings in folds 1 and 4 and K2 sealed.",
            "Eight bases with four views and two natural streams per Eval. One-day embargo.",
        ],
        synthetic_allocation=replay)
