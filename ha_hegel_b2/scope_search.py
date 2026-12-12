"""Search a human-specified repair family on exposed validation exercise 016.

Internally the two integer coefficients are FOUR times their actual values.
A probe (t,d) is a projective representative of (x-b,b-a) in dimension one.
There are no proof scripts, positive labels or privileged witnesses in the search.
"""
from hashlib import sha256
from itertools import product
import json
from math import comb, gcd
from pathlib import Path
import sys

from .cohort import CACHE_PATH, load_validation
from .refutation_replay import check_axioms, negated
from .temporal_lemma import lean

GRID = list(product(range(-8, 9), repeat=2))
PROBES = sorted([(1, 0)] + [(t, d) for d in range(1, 11) for t in range(-10, 11)
                            if gcd(t, d) == 1],
                key=lambda s: (max(map(abs, s)), sum(map(abs, s)), s))
SOURCE = (4, 0)


def verdict(lhs, rhs):
    if lhs == rhs:
        return "agree"
    return "forward" if lhs else "reverse"


def reduced(pair, probe):
    p, q = pair
    t, d = probe
    z = p*t + q*d
    if z == 0:
        return "inapplicable"
    return verdict(abs(t+d) == 2*abs(t), 2*abs(3*t-d) == abs(z))


def coordinates(pair, probe):
    # The common factor six makes the radius and center integral.
    p, q = pair
    t, d = probe
    a, b, c, x = 0, 6*d, 8*d, 6*(t+d)
    span = abs(p*(x-b) + q*(b-a))
    r = span // 6
    if 6*r != span or 3*c != 4*b - a:
        raise ArithmeticError("invalid construction")
    return a, b, c, x, r


def original(pair, probe):
    a, b, c, x, r = coordinates(pair, probe)
    if r <= 0:
        return "inapplicable"
    return verdict(abs(x-a) == 2*abs(x-b), abs(x-c) == r)


def count_covers(masks, target, limit):
    """Exact distribution over subsets of distinct probes, without replacement."""
    states = [{0: 1}] + [{} for _ in range(limit)]
    for mask in masks:
        for k in range(limit, 0, -1):
            for old, n in states[k-1].items():
                cover = old | mask
                states[k][cover] = states[k].get(cover, 0) + n
    out = []
    for k, row in enumerate(states):
        if sum(row.values()) != comb(len(masks), k):
            raise ArithmeticError("coverage count mismatch")
        out.append([k, row.get(target, 0), sum(row.values())])
    return out


def search():
    table = {}
    for s in PROBES:
        table[s] = [reduced(c, s) for c in GRID]
        if table[s] != [original(c, s) for c in GRID]:
            raise ArithmeticError("coordinate mismatch")
    vacuous = [c for i, c in enumerate(GRID)
               if all(labels[i] == "inapplicable" for labels in table.values())]
    live = {i for i, c in enumerate(GRID) if c not in vacuous}
    failures = {s: {i for i in live if labels[i] in ("forward", "reverse")}
                for s, labels in table.items()}
    def remaining(probes):
        return [GRID[i] for i in sorted(live.difference(*(failures[s] for s in probes)))]

    seen, chosen, trace = set(), [], []
    for _ in range(4):
        s = max(PROBES, key=lambda x: len(failures[x]-seen))
        new = failures[s]-seen
        if not new:
            break
        chosen.append(s)
        seen.update(new)
        trace.append(dict(probe=s, eliminated=len(new), remaining=len(live-seen),
                          direction=sorted({table[s][i] for i in new})))
    masks = [sum(1 << i for i in group) for group in failures.values()]
    target = sum(1 << i for i in set().union(*failures.values()))
    forward = [GRID[i] for i in sorted(live)
               if not any(labels[i] == "forward" for labels in table.values())]
    witness = next(s for s in chosen if GRID.index(SOURCE) in failures[s])
    survivors = remaining(PROBES)
    return dict(mode="exposed_one_dimensional", coefficient_denominator=4,
                pair_count=len(GRID), n_probes=len(PROBES), coordinates_checked=len(GRID)*len(PROBES),
                vacuous=vacuous, steps=trace, exhaustive=survivors, retained=remaining(chosen),
                forward_only=forward, first_probes=PROBES[:len(chosen)],
                first_count=len(remaining(PROBES[:len(chosen)])),
                withdrawals=[dict(omit=s, remaining=remaining([x for x in chosen if x != s]))
                             for s in chosen],
                subsets_size_cover_total=count_covers(masks, target, len(chosen)),
                original_witness=dict(probe=witness, coordinates=coordinates(SOURCE, witness),
                                      direction=original(SOURCE, witness)),
                probes=PROBES, eliminations_hex=[hex(m) for m in masks], grid_order=GRID)


def validation_row():
    if not CACHE_PATH.is_file():
        raise FileNotFoundError("local validation cache required")
    row, = [r for r in load_validation() if r["name"] == "exercise_1_19"]
    if "(h₃ : 3 * r = 2 * ‖x - b‖)" not in row["formal_statement"]:
        raise ValueError("unexpected source")
    return row


def certificate(row, coords):
    a, b, c, x, r = coords
    return row["header"] + f"""
theorem searched_refutation : {negated(row)} := by
  intro claim
  let v : ℝ → EuclideanSpace ℝ (Fin 1) := fun r => (fun _ => r)
  have dist (a b : ℝ) : ‖v a - v b‖ = |a - b| := by
    simp [EuclideanSpace.norm_eq, PiLp.sub_apply, v, Real.norm_eq_abs, Real.sqrt_sq_eq_abs]
  have h := claim 1 (v ({a})) (v ({b})) (v ({c})) (v ({x})) ({r}) (by norm_num)
    (by ext i; norm_num [v, PiLp.smul_apply, PiLp.sub_apply])
    (by norm_num [dist])
  norm_num [dist] at h
#print axioms searched_refutation
"""


def run(dest):
    result = search()
    row = validation_row()
    source = certificate(row, result["original_witness"]["coordinates"])
    output = lean(source)
    result["axioms"] = check_axioms(output, ["searched_refutation"])
    result["declaration_sha256"] = sha256(row["formal_statement"].encode()).hexdigest()
    result["source_sha256"] = sha256(source.encode()).hexdigest()
    (dest / "Searched.lean").write_text(source)
    (dest / "kernel.txt").write_text(output)
    (dest / "scope.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
