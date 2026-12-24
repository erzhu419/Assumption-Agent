"""Exact finite-panel economics. All prices and rewards use the same work unit.

Matrices are client -> action -> (verified solve indicator, pre-prefix reward).
Sequences of actions are in tie order. Block plans are independent. Coupling
across blocks would require extra state in the recurrence.
"""
from collections import deque
from fractions import Fraction as F
from itertools import product

from .schema import (
    CertificateVerdict as V, EvidenceLayer as L, certificate, frac_record, rational, require,
)


def fixed_champions(matrix, direct_actions):
    """Evaluate both objectives with independent ties broken by menu order."""
    require(matrix and direct_actions, "empty fixed comparison")
    scores = {a: {"solves": sum(row[a][0] for row in matrix.values()),
                  "reward": sum(rational(row[a][1]) for row in matrix.values())}
              for a in direct_actions}
    result = {"fixed_scores": scores}
    for metric, key in (("solves", "solve"), ("reward", "utility")):
        top = max(x[metric] for x in scores.values())
        tied = [a for a in direct_actions if scores[a][metric] == top]
        result[f"best_fixed_{key}_champion"] = tied[0]
        result[f"{key}_ties"] = tied
    return result


def price_test(thresholds, prices, k):
    """Test paired prices directly and certify the strict uniform-price boundary."""
    ts = list(map(rational, thresholds))
    require(ts and type(k) is int and 0 <= k <= len(ts), "invalid breadth")
    ps = (list(map(rational, prices)) if isinstance(prices, (tuple, list))
          else [rational(prices)] * len(ts))
    require(len(ts) == len(ps) and min(ps) >= 0, "invalid prices")
    mean = sum(ts) / len(ts)
    kth = sorted(ts, reverse=True)[k - 1] if k else None
    limit = min(mean, kth) if k else mean
    gains = [t - p for t, p in zip(ts, ps)]
    positive = sum(g > 0 for g in gains)
    passed = sum(gains) > 0 and positive >= k
    # At equality either the sum is zero or fewer than k exceed the price.
    equality = sum(t - limit for t in ts) > 0 and sum(t > limit for t in ts) >= k
    require(not equality, "weak inequality at price boundary")
    if len(set(ps)) == 1:
        require(passed == (ps[0] < limit), "uniform ceiling equivalence")
    return dict(thresholds=ts, prices=ps, mean=mean, kth_largest=kth,
                uniform_price_ceiling=limit, equality_passes=equality,
                block_net=gains, total_paid_gain=sum(gains), positive_blocks=positive,
                passed=passed)


def _passes(state, reward, solves, breadth):
    return state[0] >= solves and state[1] >= breadth and reward > 0


def dp_joint_frontier(blocks, min_extra_solves, min_positive_blocks):
    """One dict per plan, with extra_solves, net_reward and optional witness data.

    Condition on the last plan. It adds a fixed solve count, positivity bit
    and reward. For a given predecessor pair no lower reward can improve the
    extension. Induction from (0,0) therefore retains every reachable pair's
    optimum. Ties use the first predecessor in sorted order, then plan order.
    """
    require(type(min_extra_solves) is int and type(min_positive_blocks) is int
            and blocks and 0 <= min_positive_blocks <= len(blocks), "invalid DP thresholds")
    plans = []
    layers = [[dict(extra_solves=0, positive_blocks=0, reward=F(0), parent=None)]]
    for block in blocks:
        require(block and all(type(p["extra_solves"]) is int for p in block), "invalid block plans")
        options = [dict(p, net_reward=rational(p["net_reward"])) for p in block]
        plans.append(options)
        cells = {}
        for prev in layers[-1]:
            s, b = prev["extra_solves"], prev["positive_blocks"]
            for index, plan in enumerate(options):
                net = plan["net_reward"]
                key = (s + plan["extra_solves"], b + (net > 0))
                val = prev["reward"] + net
                if key not in cells or val > cells[key]["reward"]:
                    cells[key] = dict(extra_solves=key[0], positive_blocks=key[1], reward=val,
                                      parent={"pair": [s, b], "plan_index": index})
        layers.append([cells[key] for key in sorted(cells)])
    passing = [key for key in cells if _passes(key, cells[key]["reward"],
                                                min_extra_solves, min_positive_blocks)]
    witness = None
    if passing:
        best = max(sorted(passing), key=lambda key: cells[key]["reward"])
        path = []
        state = best
        for layer in reversed(layers[1:]):
            parent = next(cell["parent"] for cell in layer if
                          (cell["extra_solves"], cell["positive_blocks"]) == state)
            path.append(parent["plan_index"])
            state = tuple(parent["pair"])
        require(state == (0, 0), "invalid parent chain")
        witness = dict(plan_indices=path[::-1], extra_solves=best[0], positive_blocks=best[1],
                       total_paid_gain=cells[best]["reward"])
    return dict(block_plans=plans, layers=layers, min_extra_solves=min_extra_solves,
                min_positive_blocks=min_positive_blocks, feasible=bool(passing), witness=witness)


def verify_frontier(frontier, *, exhaustive=False):
    """Independently check reachability, Bellman inequalities and attaining parents.

    Accept either an in-memory frontier or its decoded JSON. Exhaustive mode
    compares every prefix optimum with the Cartesian product. Check the legal
    block menu and its invoices against the claim separately.
    """
    def amount(x):
        if not isinstance(x, dict):
            return rational(x)
        exact = rational(x["exact"])
        require(x == frac_record(exact), "inconsistent reward record")
        return exact

    layers = [[dict(c, reward=amount(c["reward"])) for c in layer] for layer in frontier["layers"]]
    blocks = [[dict(p, net_reward=amount(p["net_reward"])) for p in block]
              for block in frontier["block_plans"]]
    require(all(type(p["extra_solves"]) is int for block in blocks for p in block),
            "non-integral solve count")
    previous = {(0, 0): F(0)}
    require(len(layers) == len(blocks) + 1 and
            layers[0] == [dict(extra_solves=0, positive_blocks=0, reward=0, parent=None)],
            "invalid frontier base")
    for depth, options in enumerate(blocks, 1):
        layer = layers[depth]
        values = {(c["extra_solves"], c["positive_blocks"]): c["reward"] for c in layer}
        require(len(values) == len(layer) and options, "duplicate cells or missing plans")
        for cell in layer:
            parent = cell["parent"]
            s, b = parent["pair"]
            idx = parent["plan_index"]
            require((s, b) in previous and 0 <= idx < len(options), "unreachable parent")
            p = options[idx]
            require((s + p["extra_solves"], b + (p["net_reward"] > 0),
                     previous[s, b] + p["net_reward"]) ==
                    (cell["extra_solves"], cell["positive_blocks"], cell["reward"]),
                    "parent does not attain cell")
        for (s, b), reward in previous.items():
            for p in options:
                key = s + p["extra_solves"], b + (p["net_reward"] > 0)
                require(key in values and values[key] >= reward + p["net_reward"],
                        "missing or suboptimal frontier cell")
        if exhaustive:
            brute = {}
            for path in product(*blocks[:depth]):
                key = sum(p["extra_solves"] for p in path), sum(p["net_reward"] > 0 for p in path)
                total = sum(p["net_reward"] for p in path)
                brute[key] = max(brute.get(key, total), total)
            require(values == brute, "prefix enumeration mismatch")
        previous = values
    smin, k = frontier["min_extra_solves"], frontier["min_positive_blocks"]
    passes = {key: v for key, v in previous.items() if _passes(key, v, smin, k)}
    w = frontier["witness"]
    require(frontier["feasible"] is bool(passes) and bool(passes) == (w is not None),
            "incorrect verdict")
    if w is not None:
        indices = w["plan_indices"]
        require(len(indices) == len(blocks) and
                all(0 <= i < len(opts) for opts, i in zip(blocks, indices)), "invalid policy")
        chosen = [opts[i] for opts, i in zip(blocks, indices)]
        key = sum(p["extra_solves"] for p in chosen), sum(p["net_reward"] > 0 for p in chosen)
        require(key in passes and key == (w["extra_solves"], w["positive_blocks"])
                and sum(p["net_reward"] for p in chosen) == amount(w["total_paid_gain"]) == passes[key],
                "invalid passing witness")
    return True


def menu_extension(old_oracle, old_direct, new_oracle, new_direct):
    o, d, bigger_o, bigger_d = map(rational, (old_oracle, old_direct, new_oracle, new_direct))
    require(bigger_o >= o and bigger_d >= d, "not a menu extension")
    change = (bigger_o - bigger_d) - (o - d)
    require(change == (bigger_o - o) - (bigger_d - d), "menu identity")
    return dict(old_headroom=o-d, new_headroom=bigger_o-bigger_d,
                delta_oracle=bigger_o-o, delta_direct=bigger_d-d, delta_headroom=change)


def _retain_hits(hits, capacities):
    """Maximum matching of formerly covered clients to capacitated columns."""
    held = {a: set() for a in capacities}
    assigned = {}
    for root in hits:
        queue = deque([root])
        parent = {}
        while queue:
            i = queue.popleft()
            for a in hits[i]:
                if a in parent:
                    continue
                parent[a] = i
                if len(held[a]) < capacities[a]:
                    while True:
                        j = parent[a]
                        held[a].add(j)
                        old = assigned.get(j)
                        assigned[j] = a
                        if old is None:
                            break
                        held[old].remove(j)
                        a = old
                    queue.clear()
                    break
                queue.extend(sorted(held[a], key=str))
    return held


def cell_flip_distance(matrix, direct, oracle, min_extra_solves):
    """Minimum binary cell edits to reach a union-minus-fixed solve margin.

    Dropping a formerly covered row cannot help. Restoring its entire row
    increases the union by one and the fixed maximum by at most one. For a
    target union U, each direct column must be trimmed to U-margin. Keep as
    many original ones as possible, using matching to preserve the maximum
    number of distinct rows. Every remaining row needed costs one new bit
    and, when the columns are full, the removal of one redundant hit.
    """
    require(matrix and direct and oracle and type(min_extra_solves) is int, "invalid solve matrix")
    actions = list(dict.fromkeys([*oracle, *direct]))
    cols = {a: {i for i in matrix if matrix[i][a]} for a in actions}
    require(all(row[a] in (0, 1) for row in matrix.values() for a in actions), "non-binary cell")
    hits = {i: [a for a in oracle if i in cols[a]] for i in matrix}
    covered = [i for i in hits if hits[i]]
    gaps = [i for i in hits if not hits[i]]
    fixed = max(len(cols[a]) for a in direct)
    gap = len(covered) - fixed
    if gap >= min_extra_solves:
        return dict(initial_gap=gap, distance=0, witness=[],
                    scope="deterministic binary edits, no error probabilities")
    best = None
    # Prefer closing the entire deficit by assigning uncovered clients to
    # low-count actions. If that attains the lower bound, no trim is needed.
    preferred = fixed + min_extra_solves
    sizes = range(max(len(covered), min_extra_solves), len(matrix) + 1)
    for u in sorted(sizes, key=lambda size: abs(size - preferred)):
        cap = {a: u - min_extra_solves if a in direct else len(matrix) for a in actions}
        if sum(cap[a] for a in oracle) < u:
            continue
        removals = sum(max(0, len(cols[a]) - cap[a]) for a in actions)
        if best is not None and removals + u - len(covered) >= len(best):
            continue
        keep = _retain_hits(hits, cap)
        # Reserve one slot per missing row before retaining duplicate hits.
        spare = sum(cap[a] for a in oracle) - u
        for a in actions:
            for i in matrix:
                if len(keep[a]) == cap[a]:
                    break
                if i in cols[a] and i not in keep[a] and (a not in oracle or spare):
                    keep[a].add(i)
                    spare -= int(a in oracle)
        for i in covered + gaps[:u-len(covered)]:
            if not any(i in keep[a] for a in oracle):
                a = min((a for a in oracle if len(keep[a]) < cap[a]), key=lambda a: len(keep[a]))
                keep[a].add(i)
        edits = [dict(client_id=i, action=a, solved=int(i in keep[a]))
                 for i in matrix for a in actions if (i in keep[a]) != (i in cols[a])]
        require(len(set.union(*(keep[a] for a in oracle))) == u and
                u - max(len(keep[a]) for a in direct) >= min_extra_solves, "invalid flip witness")
        if best is None or len(edits) < len(best):
            best = edits
        if len(best) == max(0, min_extra_solves - gap):
            break  # A single edit changes the gap by at most one.
    return dict(initial_gap=gap, distance=None if best is None else len(best), witness=best,
                scope="deterministic binary edits, no error probabilities")


def rectangular_bound(intervals, direct, plans):
    """Optimize over supplied policies independent of the interval realization.

    A plan maps each client to one action. A shared cell cancels. Setting every
    chosen cell high and all others low optimizes all comparisons at once.
    """
    bounds = {i: {a: tuple(map(rational, pair)) for a, pair in row.items()}
              for i, row in intervals.items()}
    require(bounds and direct and all(lo <= hi for row in bounds.values()
                                      for lo, hi in row.values()), "invalid intervals")
    best = None
    for plan in plans:
        require(plan.keys() == bounds.keys(), "incomplete plan")
        margins = {a: sum((row[plan[i]][1] - row[a][0] for i, row in bounds.items()
                           if plan[i] != a), F()) for a in direct}
        value = min(margins.values())
        if best is None or value > best["bound"]:
            best = dict(bound=value, plan=plan, differences=margins)
    require(best is not None, "empty policy set")
    best["corner"] = {i: {a: pair[int(a == best["plan"][i])] for a, pair in row.items()}
                      for i, row in bounds.items()}
    return best


def _uncertainty_control():
    actions = ("A", "B")
    intervals = {i: dict.fromkeys(actions, (0, 1)) for i in ("x", "y")}
    policies = [dict(zip(intervals, p)) for p in product(actions, repeat=2)]
    result = rectangular_bound(intervals, actions, policies)
    corners = []
    coupled = []
    for bits in product((0, 1), repeat=4):
        matrix = dict(zip(product(intervals, actions), bits))
        best = max(sum(matrix[i, p[i]] for i in intervals) for p in policies)
        gain = best - max(sum(matrix[i, a] for i in intervals) for a in actions)
        corners.append(gain)
        if len(set(bits)) == 1:
            coupled.append(gain)
    require(max(corners) == result["bound"] == 1 and max(coupled) == 0, "corner comparison")
    return dict(intervals=intervals, rectangular=result, corners=corners,
                coupled_law="All four cells equal one common unknown in [0,1].",
                coupled_max=max(coupled))


def shared_work_bound(setup, failed, winning, switching, W, V):
    """First success at the last listed node, with explicit post-setup costs.

    Failure costs include all detection, wasted proof and verification work.
    W prices a standalone route and V is proposed skippable verification.
    Coverage, valid cutoffs and memory feasibility are assumed separately.
    """
    d, s, overhead, w, v = map(rational, (setup, winning, switching, W, V))
    failures = list(map(rational, failed))
    require(min([d, s, overhead, w, v, *failures]) >= 0, "negative DAG cost")
    k = len(failures) + 1
    route_bound = d + sum(failures) + s + overhead
    allowed = s <= w-d and all(f <= w-d-v for f in failures)
    proposed = k*w - (k-1)*(d+v) + overhead
    if allowed:
        require(route_bound <= proposed, "invalid shared-work savings")
    return dict(setup_once=d, failures=failures, winner_including_check=s, switches=overhead,
                first_success_route=k, general_bound=route_bound, standalone=w,
                proposed_skipped_verification=v, special_premises_met=allowed,
                special_bound=proposed if allowed else None, proposed_value=proposed)


def _shared_control(verify_failure):
    # A common setup has a single owner. Every node depends on its predecessor.
    events = [("setup", 3), ("fail_1_search_and_detect", 5)]
    if verify_failure:
        events.append(("fail_1_check", 2))
    events += [("switch_1", 1), ("fail_2_search_and_detect", 5), ("switch_2", 1),
               ("winning_search", 5), ("final_check", 2)]
    result = shared_work_bound(3, [5 + 2*verify_failure, 5], 7, 2, 10, 2)
    invoice = sum(x for _, x in events)
    require(invoice == result["general_bound"], "DAG invoice")
    if verify_failure:
        require(not result["special_premises_met"] and invoice > result["proposed_value"],
                "unearned savings")
    else:
        require(invoice == result["special_bound"], "last success equality")
    return dict(events=events, invoice=invoice, **result)


def _menu_controls():
    # Reward columns for three clients, including the proposed new action C.
    def compare(c, direct_only=False):
        columns = {"A": [4, 0, 0], "B": [0, 4, 0], "C": c}
        old = ["A", "B"]
        def oracle(menu):
            return sum(max(columns[a][i] for a in menu) for i in range(3))
        def direct(menu):
            return max(sum(columns[a]) for a in menu)
        before = oracle(columns if direct_only else old)
        result = menu_extension(before, direct(old), oracle(columns), direct(columns))
        return dict(columns=columns, **result)
    increase = compare([0, 0, 4])
    decrease = compare([3, 3, 0])
    restriction = compare([3, 3, 0], True)
    before, after = (restriction[k]-3 for k in ("old_headroom", "new_headroom"))
    require(increase["delta_headroom"] > 0 > decrease["delta_headroom"] and
            restriction["delta_headroom"] < 0 and before > 0 > after, "menu sensitivity")
    restriction.update(price=3, asymmetric_paid=before, matched_paid=after)
    return dict(both_increase=increase, both_decrease=decrease, direct_only=restriction)


def run_gate3():
    # Cap 3, reward 6 and full-cap misses.
    matrix = {i: {"A": (1, 3), "B": (1, 6) if i != "w" else (0, -3)}
              for i in "xyzw"}
    champions = fixed_champions(matrix, ["A", "B"])
    require(champions["best_fixed_solve_champion"] == "A" and
            champions["best_fixed_utility_champion"] == "B", "champion separation")
    blocks = [[dict(action=a, extra_solves=y-row["A"][0], net_reward=r-row["B"][1])
               for a, (y, r) in row.items()] for row in matrix.values()]
    split = dp_joint_frontier(blocks, 0, 1)
    # Each individual margin has a witness which fails the other two.
    trap = dp_joint_frontier([[dict(extra_solves=s, net_reward=r) for s, r in b] for b in
                              [[(2, -1), (1, 2), (0, 7)], [(0, 3), (1, -1), (0, -1)],
                               [(0, -5)]]], 2, 2)
    trap["single_margin_witnesses"] = dict(solves=[0, 0, 0], utility=[2, 2, 0], breadth=[1, 0, 0])
    for case in (split, trap):
        verify_frontier(case, exhaustive=True)
    maxima = {k: max(c[k] for c in trap["layers"][-1])
              for k in ("extra_solves", "positive_blocks", "reward")}
    require(split["feasible"] and not trap["feasible"] and maxima["reward"] > 0
            and min(maxima["extra_solves"], maxima["positive_blocks"]) >= 2, "joint trap")
    return dict(champions=champions, matrix=matrix, split_champion_frontier=split,
                joint_infeasibility_trap=trap, separate_maxima=maxima, exhaustive_prefix_checks=True,
                uniform=price_test([7, 4, 1], 4, 2), unequal=price_test([7, 4, 1], [3, 2, 3], 2),
                menus=_menu_controls(), uncertainty=_uncertainty_control(),
                last_route_success=_shared_control(False),
                mandatory_failed_check=_shared_control(True),
                certificate=certificate("independent_block_trap", "III", V.IMPOSSIBLE,
                                        L.THEOREM_CHECKS, ["Independent listed plans only"],
                                        trap, ["No attainable cell clears all three margins."]))

