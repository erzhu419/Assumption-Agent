"""Locked, paired parent inference for the IDM side of Round 3.

Only complete panels are eligible for inference. Incomplete panels can supply
upper bounds on attainable counts, never an early decision to advance.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import math

import numpy as np
from scipy.stats import t

SEED, PARENTS, DRAWS = 20261222, 25, 10000
LOCK = dict(seed=SEED, parents=PARENTS, draws=DRAWS, quantile=.05,
            critical=float(t.ppf(.95, df=24)), inference="paired parent, one-sided",
            bootstrap="numpy.random.default_rng(20261222).integers(25, size=(10000,25))")
RULES = ("U", "S", "D")


@lru_cache(maxsize=1)
def _indices():
    ix = np.random.default_rng(SEED).integers(PARENTS, size=(DRAWS, PARENTS))
    ix.setflags(write=False)
    return ix


def paired(values):
    """Input is one difference (or one absolute rate) per sorted parent."""
    x = np.asarray(values, dtype=np.float64)
    if x.shape != (PARENTS,) or not np.isfinite(x).all():
        raise ValueError("need exactly 25 finite parent estimates")
    mean = math.fsum(x)/PARENTS
    se = float(x.std(ddof=1)/math.sqrt(PARENTS))
    p05 = float(np.percentile(x[_indices()].mean(axis=1), 5))
    lower = mean - LOCK["critical"]*se
    deletions = [math.fsum(np.delete(x, i))/(PARENTS-1) for i in range(PARENTS)]
    return dict(mean=mean, SE=se, bootstrap_p05=p05, t_lower=lower, L=min(p05, lower),
                lopo_positive=min(deletions) > 0, lopo=deletions, parent_values=x.tolist())


def efficiency(y1, cpu1, y0, cpu0, r):
    if not all(math.isfinite(v) for v in (y1, cpu1, y0, cpu0, r)):
        return False
    return (min(cpu1, cpu0, r) > 0 and y1 > 0 and y0 >= 0
            and y1*cpu0 >= r*y0*cpu1)


def _decision(checks, *, futility=False, **detail):
    failed = [k for k, ok in checks.items() if not ok]
    decision = ("FUTILITY_STOP" if futility else "FAIL") if failed else "PASS"
    return dict(decision=decision, checks=checks, failed=failed, **detail)


def gate_b0(overlap):
    if overlap["slots"] != 400 or overlap["planner_calls"]:
        raise ValueError("B0 requires 400 planner-blind slots")
    return _decision({k: overlap["D_distinct"][k] >= 12 for k in ("S", "U")},
                     futility=True, distinct=overlap["D_distinct"])


def _allocation(rows, per_cell):
    counts = Counter((r["parent"], r["stratum"]) for r in rows)
    if (len(counts) != 100 or set(counts.values()) != {per_cell} or
            len({p for p, _ in counts}) != PARENTS or
            set(s for _, s in counts) != set(range(4)) or
            len({r["token"] for r in rows}) != len(rows)):
        raise ValueError("incomplete or duplicated frozen allocation")


def _by_parent(rows, fn):
    cells = defaultdict(lambda: defaultdict(list))
    for row in rows:
        cells[row["parent"]][row["token"]].append(float(fn(row)))
    return [math.fsum(math.fsum(v)/len(v) for v in cells[p].values())/len(cells[p])
            for p in sorted(cells)]


def _panel(rows, arm):
    data = [r for r in rows if r["arm"] == arm]
    keys = {(r["parent"], r["stratum"], r["token"], r["replicate"]) for r in data}
    _allocation([r for r in data if r["replicate"] == 0], 5)
    expected = {(p, s, tok, i) for p, s, tok, rep in keys if rep == 0 for i in range(8)}
    if keys != expected or len(keys) != len(data):
        raise ValueError("missing or duplicated replicate in " + arm)
    return sorted(data, key=lambda r: (r["parent"], r["stratum"], r["token"], r["replicate"]))


def _support(rows):
    donors = {r["token"] for r in rows}
    mechanism = {s: len({r["token"] for r in rows if r["stratum"] == s}) for s in range(4)}
    return dict(n=len(rows), donors=len(donors), parents=len({r["parent"] for r in rows}),
                mechanisms=mechanism)


def contrast(rows, arm, control, ratio=1.25):
    one, zero = (_panel(rows, a) for a in (arm, control))
    joint = []
    for r, c in zip(one, zero):
        if any(r[k] != c[k] for k in ("token", "parent", "stratum", "replicate", "first_id")):
            raise ValueError("unpaired crossover")
        joint.append(dict(token=r["token"], parent=r["parent"], stratum=r["stratum"],
                          diff=int(r["B5_ego"])-int(c["B5_ego"])))
    overall = paired(_by_parent(joint, lambda r: r["diff"]))
    other = paired(_by_parent([r for r in joint if r["stratum"] != 0], lambda r: r["diff"]))
    counts = [sum(bool(r["B5_ego"]) for r in panel) for panel in (one, zero)]
    costs = [math.fsum(r["primary_total_cpu_s"] for r in panel) for panel in (one, zero)]
    logged = all(math.isfinite(r["primary_total_cpu_s"]) and r["primary_total_cpu_s"] > 0
                 for panel in (one, zero) for r in panel)
    gain = (counts[0]-counts[1] >= 40 and overall["L"] > 0 and overall["lopo_positive"]
            and other["mean"] > 0 and other["lopo_positive"])
    efficient, parity = (logged and efficiency(counts[0], costs[0], counts[1], costs[1], r)
                          for r in (ratio, 1.))
    return dict(arm=arm, control=control, overall=overall, nonstraight=other, counts=counts,
                primary_cpu_s=costs, gain=gain, efficiency=efficient, parity=parity,
                noninferior=overall["L"] > -.01, superior=gain and efficient,
                eligible=[sum(bool(r["eligible"]) for r in p) for p in (one, zero)],
                failed=[sum(not r["n"] for r in p) for p in (one, zero)])


def gate_a_idm(rows):
    hits = [r for r in _panel(rows, "F_D") if r["B5_ego"]]
    support = _support(hits)
    primary, incumbent = (contrast(rows, "F_D", c) for c in ("F_S", "F_L"))
    hard = sum(bool(r["in_D_band"] and r["in_D_band_fine"]) for r in hits)
    task = sum(bool(r["B_task_ego"]) for r in hits)
    return _decision(dict(gain=primary["gain"], efficiency=primary["efficiency"],
                          incumbent=incumbent["noninferior"], donors=support["donors"] >= 60,
                          parents=support["parents"] >= 15,
                          mechanisms=sum(n >= 5 for n in support["mechanisms"].values()) >= 2,
                          fine_band=hard*2 >= len(hits), task=task*2 >= len(hits)),
                     support=support, hard_hits=hard, task_hits=task,
                     primary=primary, incumbent=incumbent)


def legacy_idm(rows):
    matched, timing = (contrast(rows, a, "F_S") for a in ("F_L", "F_L_notime"))
    return _decision(dict(matched=matched["gain"], timing=timing["gain"]),
                     matched=matched, timing=timing)


def gate_c_idm(rows):
    def rank(arm, controls):
        comparisons = {c: contrast(rows, arm, c) for c in controls}
        win = all(v["superior"] for v in comparisons.values())
        match = all(v["noninferior"] and v["parity"] for v in comparisons.values())
        return dict(comparisons=comparisons, superiority=win, coverage_match=match,
                    retire=not (win or match))
    primary = rank("H_D", ("F_D", "Z_D", "F_L"))
    forward = contrast(rows, "F_D", "H_D")
    label = ("inverse_superior" if primary["superiority"] else
             "coverage_match" if primary["coverage_match"] else
             "forward_superior" if forward["superior"] else "inconclusive")
    return _decision(dict(inverse_superiority=primary["superiority"]), classification=label,
                     primary=primary, forward=forward, historical=rank("H_L", ("F_L", "Z_L")))


def gate_b1(rows, *, before_scoring=False):
    _allocation(rows, 4)
    counts, checks = {}, {}
    for rule in RULES:
        selected = [r for r in rows if r[rule]["four"]]
        support = counts[rule] = _support(selected)
        checks[rule] = (len(selected) >= 300 and support["parents"] >= 20 and
                        min(support["mechanisms"].values()) >= 50)
    return _decision(checks, support=counts, futility=before_scoring)


def possible_b1(slots, generated):
    """Upper envelope from actual completed fibers and remaining anchor identities.

    A missing anchor can never supply four histories. For a not-yet-constructed
    anchor assume success, preserving exact ties with the reference selectors.
    """
    done = {r["token"]: r for r in generated}
    upper = []
    for slot in slots:
        row = done.get(slot["token"])
        if row is None:
            row = {k: slot[k] for k in ("parent", "stratum", "token")}
            for rule, anchor in slot["selected"].items():
                row[rule] = dict(four=bool(anchor), anchor=anchor and anchor["anchor_hash"])
        upper.append(row)
    checks = gate_b1(upper, before_scoring=True)["checks"]
    distinct = {k: sum(r["D"]["four"] and r["D"]["anchor"] != r[k]["anchor"]
                       for r in upper) for k in ("U", "S")}
    for k in distinct:
        checks["distinct_"+k] = distinct[k] >= 12
    return _decision(checks, futility=True, distinct_upper=distinct, constructed=len(done))


def gate_b2_idm(rows):
    _allocation(rows, 4)
    positive = [r for r in rows if r["D"]["discordant"]]
    support = _support(positive)
    rate = paired(_by_parent(rows, lambda r: r["D"]["discordant"]))
    checks = dict(count=len(positive) >= 40, lower=rate["L"] > .05,
                  parents=support["parents"] >= 10,
                  mechanisms=sum(n >= 5 for n in support["mechanisms"].values()) >= 2)
    contrasts = {}
    for k in ("S", "U"):
        c = contrasts[k] = paired(_by_parent(
            rows, lambda r: int(r["D"]["discordant"])-int(r[k]["discordant"])))
        checks[k] = (len(positive)-sum(r[k]["discordant"] for r in rows) >= 12 and
                     c["L"] > 0 and c["lopo_positive"])
    return _decision(checks, contrasts=contrasts, rate=rate, support=support)


def gate_b3_idm(rows):
    _allocation(rows, 4)
    positives = [r["D"] for r in rows if r["D"]["discordant"]]
    retained = sum(p["w_survived"] for p in positives)
    return _decision(dict(oriented_pair=bool(positives) and 2*retained >= len(positives)),
                     positives=len(positives), retained=retained,
                     collision_change=sum(p["collision_change"] for p in positives),
                     fallback_only=sum(p["fallback_only"] for p in positives))


def gate_b4_idm(rows):
    _allocation(rows, 4)
    pairs = [r for r in rows if r["D"]["disjoint"]]
    support = _support(pairs)
    joint = sum(bool(p["discordant"] and p["task_survived"] and p["usable"])
                for p in (r["D"] for r in pairs))
    return _decision(dict(disjoint=len(pairs) >= 20, parents=support["parents"] >= 10,
                          mechanisms=sum(n > 0 for n in support["mechanisms"].values()) >= 2,
                          usable=joint >= 10), joint=joint, support=support,
                     scope="IDM bank only, joint planner decision pending Stage 3B")


def futility_a(rows):
    """Upper bounds after complete donor batches. Unknown outcomes all favor D."""
    d = [r for r in rows if r["arm"] == "F_D"]
    s = [r for r in rows if r["arm"] == "F_S"]
    hits = [r for r in d if r["B5_ego"]]
    remaining = 4000-len(d)
    if len(d) != len(s) or len(d) % 8 or remaining <= 0:
        return []
    return [k for k, possible in dict(
        gain=len(hits)+remaining-sum(r["B5_ego"] for r in s) >= 40,
        donors=_support(hits)["donors"]+remaining//8 >= 60,
        task=2*sum(r["B_task_ego"] for r in hits)+remaining >= len(hits),
        band=2*sum(r["in_D_band"] and r["in_D_band_fine"] for r in hits)+remaining >= len(hits)
    ).items() if not possible]


def futility_b(rows):
    """Only irreversible shortfalls, leaving unmeasured endpoints unknown."""
    remaining = 400-len(rows)
    if remaining <= 0:
        return []
    d = [r["D"] for r in rows]
    n = sum(p["discordant"] for p in d)
    possible = dict(positive=n+remaining >= 40,
                    survival=2*sum(p["w_survived"] for p in d)+remaining >= n,
                    disjoint=sum(p["disjoint"] for p in d)+remaining >= 20,
                    usable=sum(p["discordant"] and p["task_survived"] and p["usable"]
                               for p in d)+remaining >= 10)
    for k in RULES:
        possible["support_"+k] = sum(r[k]["four"] for r in rows)+remaining >= 300
        if k != "D":
            possible["gain_"+k] = n-sum(r[k]["discordant"] for r in rows)+remaining >= 12
    return [k for k, ok in possible.items() if not ok]
