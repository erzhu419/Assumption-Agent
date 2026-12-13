"""Offline design bounds. Group labels are for auditing, never planner inputs."""
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import process_time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cepr_drift.identification import ACTIONS, INITIAL, RULES, TABLE, WORLDS, Planner, scopes
from cepr_drift.scope_challenge import terms


def group(rule):
    sizes = sorted(map(len, terms(rule, (1, 2, 4))))
    if sizes in ([], [1], [2]):
        return 0
    return 1 if sizes == [1, 1] else 2


def skyline(points):
    # In descending first coordinate, dominance only needs the last two.
    kept = []
    for p in sorted(set(points), reverse=True):
        if not any(y >= p[1] and z >= p[2] for _, y, z in kept):
            kept.append(p)
    return tuple(kept)


ZERO = ((0, 0, 0),)


def coverage(left=5):
    """Compute the exact achievable frontier, including asymmetric subtrees."""
    def action_front(state, n, action):
        by_value = {}
        for i in state:
            by_value.setdefault(TABLE[action][i], []).append(i)
        if len(by_value) == 1:
            return ()
        points = ZERO
        for branch in by_value.values():
            child = solve(tuple(branch), n-1)
            points = skyline((x+a, y+b, z+c) for x,y,z in points for a,b,c in child)
        return points

    @lru_cache(None)
    def solve(state, n):
        survivors = scopes(state)
        if len(survivors) == 1:
            k = group(next(iter(survivors)))
            return (tuple(len(state) if i == k else 0 for i in range(3)),)
        if n == 0:
            return ZERO
        return skyline([*ZERO, *(v for a in ACTIONS for v in action_front(state, n, a))])

    if left < 1:
        raise ValueError("positive horizon required")
    rows = {a: action_front(INITIAL, left, a) for a in ACTIONS}
    result = solve(INITIAL, left)
    states = solve.cache_info().currsize
    solve.cache_clear()
    return dict(worlds=[sum(group(r) == i for r, _ in WORLDS) for i in range(3)],
                roots=rows, frontier=result, states=states)


def verify(result, left=5):
    """Independent scalar Bellman implementation on the same public table."""
    checks = {}
    for ws in ((1, 1, 1), (120, 1, 1), (1, 120, 1), (1, 1, 120), (3, 7, 1)):
        objective = max(sum(a*b for a,b in zip(v, ws)) for v in result["frontier"])
        planner = Planner(weights=tuple(ws[group(r)] for r in RULES))
        value = planner.choose(planner.initial, left).identified_mass
        assert value == objective, (ws, objective, value)
        checks[str(ws)] = value
        planner.choose.cache_clear()
    return checks


if __name__ == "__main__":
    start = process_time()
    report = coverage()
    report["scalar"] = verify(report)
    report["cpu_seconds"] = process_time() - start
    print(json.dumps(report))
