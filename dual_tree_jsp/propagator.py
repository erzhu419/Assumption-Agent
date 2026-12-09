"""Classical deadline propagation for nonpreemptive, unit-capacity job shops."""

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import groupby
from math import inf
from numbers import Integral

from .instances import JSPInstance, guard_unsealed

INF = inf


@dataclass(frozen=True)
class FixpointResult:
    infeasible: bool
    proven_lb: int | float
    reason: str
    heads: tuple[int, ...]
    tails: tuple[int, ...]
    deduced_arcs: frozenset[tuple[int, int]]
    iterations: int


def _integer(x):
    return type(x) is int or (isinstance(x, Integral) and not isinstance(x, bool))


def validate_arcs(inst, arcs):
    guard_unsealed(inst)
    checked = set()
    n = len(inst.ops)
    for u, v in arcs:
        if (not _integer(u) or not _integer(v) or not (0 <= u < n and 0 <= v < n)
                or u == v or inst.machine_of[u] != inst.machine_of[v]):
            raise ValueError("expected a directed pair of distinct operations on one machine")
        checked.add((int(u), int(v)))
    return frozenset(checked)


def _graph(inst, arcs):
    succ = [[] for _ in inst.ops]
    indegree = [0] * len(succ)
    for job in inst.job_ops:
        for u, v in zip(job, job[1:]):
            succ[u].append(v)
            indegree[v] += 1
    for u, v in arcs:
        succ[u].append(v)
        indegree[v] += 1
    return succ, indegree


def _dag(inst, succ, indegree, heads, tails, reach):
    """Propagate external time floors through the DAG and compute reachability."""
    degree = indegree.copy()
    order = [u for u, d in enumerate(degree) if d == 0]
    p = inst.dur
    for u in order:  # Kahn queue, appended in topological order.
        end = heads[u] + p[u]
        for v in succ[u]:
            if heads[v] < end:
                heads[v] = end
            degree[v] -= 1
            if degree[v] == 0:
                order.append(v)
    if len(order) != len(degree):
        return False
    for u in reversed(order):
        mask = 0
        for v in succ[u]:
            tail = p[v] + tails[v]
            if tails[u] < tail:
                tails[u] = tail
            mask |= (1 << v) | reach[v]
        reach[u] = mask
    return True


def _jps(machine, r, p, q):
    """Jackson's preemptive greatest-tail-first schedule, split at releases."""
    releases = sorted(machine, key=r.__getitem__)
    index = now = bound = 0
    ready = []
    while index < len(releases) or ready:
        if not ready:
            now = max(now, r[releases[index]])
        while index < len(releases) and r[releases[index]] <= now:
            j = releases[index]
            heappush(ready, (-q[j], p[j]))
            index += 1
        neg_q, remaining = heappop(ready)
        run = remaining
        if index < len(releases):
            run = min(run, r[releases[index]] - now)
        now += run
        if run < remaining:
            heappush(ready, (neg_q, remaining - run))
        else:
            bound = max(bound, now - neg_q)
    return bound


def classical_lower_bound(inst: JSPInstance, arcs):
    """Unconditional longest-path and exact preemptive one-machine lower bound."""
    guard_unsealed(inst)
    succ, indegree = _graph(inst, validate_arcs(inst, arcs))
    n = len(inst.ops)
    r, q = [0] * n, [0] * n
    if not _dag(inst, succ, indegree, r, q, [0] * n):
        return INF
    # Every singleton is among the machine head/work/tail subsets.
    return max(_jps(machine, r, inst.dur, q) for machine in inst.machine_ops)


def _detect(machine, r, p, q, deadline, new_r, new_q, arcs):
    predecessors = {u: set() for u in machine}
    successors = {u: set() for u in machine}
    for k, i in enumerate(machine):
        for j in machine[k + 1:]:
            work = p[i] + p[j]
            ij = r[i] + work + q[j]
            ji = r[j] + work + q[i]
            if min(ij, ji) > deadline:
                return min(ij, ji)
            if ij > deadline:
                before, after = j, i
            elif ji > deadline:
                before, after = i, j
            else:
                continue
            arcs.add((before, after))
            predecessors[after].add(before)
            successors[before].add(after)

    # ECT of a set is its release-ordered non-idling completion time.
    # Use two common sorted orders so all subset sweeps together cost O(n²).
    r_order = sorted(machine, key=r.__getitem__)
    q_order = sorted(machine, key=q.__getitem__)
    for i in machine:
        if predecessors[i]:
            ect = 0
            for j in r_order:
                if j in predecessors[i]:
                    ect = max(ect, r[j]) + p[j]
            new_r[i] = max(new_r[i], ect)
        if successors[i]:
            ect = 0
            for j in q_order:
                if j in successors[i]:
                    ect = max(ect, q[j]) + p[j]
            new_q[i] = max(new_q[i], ect)
    return None


def _edge_finding(machine, r, p, q, deadline, new_r, arcs, reverse=False):
    """All primal task intervals (swap r and q for dual edge finding), O(n²).

    At fixed tail threshold b, Omega(a) contains jobs with r >= a, q >= b.
    A passing interval must have q[i] < b since JPS has checked overload.
    For a > r[i], replacing a by r[i] adds work and preserves the test.
    Thus it suffices to find the *first* a <= r[i] for which

        a + work(Omega(a)) > deadline - b - p[i].

    This largest passing set dominates the arcs and ECT of every smaller
    passing set. Query in decreasing p[i] order: the right-hand side only
    grows, so a single forward cursor per b finds all first crossings.
    """
    n = len(machine)
    by_r = sorted(machine, key=r.__getitem__)
    by_q = sorted(machine, key=q.__getitem__)
    by_p = sorted(machine, key=p.__getitem__, reverse=True)
    envelope = [0] * n
    ect_suffix = [0] * n
    # At q[j] = b, all relevant tail thresholds b' <= b have been swept.
    # Their union for target i is r[j] >= min(cutoffs[i]); emit each arc once.
    cutoffs = {}
    for b, level in groupby(by_q, key=q.__getitem__):
        if b == q[by_q[0]]:
            continue
        work = ect = 0
        for a in range(n - 1, -1, -1):
            j = by_r[a]
            if q[j] >= b:
                work += p[j]
                ect = max(ect, r[j] + work)
            envelope[a] = r[j] + work if work else -inf
            ect_suffix[a] = ect
        if ect + p[by_p[0]] + b > deadline:
            a = 0
            for i in by_p:
                if q[i] >= b:
                    continue
                threshold = deadline - b - p[i]
                while a < n and envelope[a] <= threshold:
                    a += 1
                if a == n:
                    break
                lo = r[by_r[a]]
                if lo <= r[i]:
                    cutoffs[i] = min(lo, cutoffs.get(i, lo))
                    new_r[i] = max(new_r[i], ect_suffix[a])
        if cutoffs:
            for j in level:
                for i, lo in cutoffs.items():
                    if r[j] >= lo:
                        arcs.add((i, j) if reverse else (j, i))


def classical_fixpoint(inst: JSPInstance, arcs, deadline: int) -> FixpointResult:
    guard_unsealed(inst)
    if not _integer(deadline):
        raise ValueError("deadline must be an integer")
    deadline = int(deadline)
    original = validate_arcs(inst, arcs)
    succ, indegree = _graph(inst, original)
    n = len(inst.ops)
    r, q, reach = [0] * n, [0] * n, [0] * n
    added = set()
    iterations = 0

    def result(infeasible, lb, reason):
        # All changes after pass 1 are valid conditional on makespan <= D.
        # A feasible schedule above D can violate them, even a derived cycle.
        if iterations > 1:
            lb = min(lb, deadline + 1)
        return FixpointResult(infeasible, lb, reason, tuple(r), tuple(q),
                              frozenset(added), iterations)

    while True:
        iterations += 1
        if not _dag(inst, succ, indegree, r, q, reach):
            return result(True, INF, "cycle")
        bound = max(r[u] + inst.dur[u] + q[u] for u in inst.ops)
        if bound > deadline:
            return result(True, bound, "longest_path")

        unordered_machines = []
        for machine in inst.machine_ops:
            ordered = sorted(machine, key=r.__getitem__)
            if all((reach[u] >> v) & 1 for u, v in zip(ordered, ordered[1:])):
                # A complete chain already carries every subset's work to its
                # last operation; DAG heads/tails dominate every machine rule.
                continue
            unordered_machines.append(machine)
            bound = max(bound, _jps(machine, r, inst.dur, q))
        if bound > deadline:
            return result(True, bound, "single_machine_jps")

        new_r, new_q, inferred = r.copy(), q.copy(), set()
        for machine in unordered_machines:
            conflict = _detect(machine, r, inst.dur, q, deadline, new_r, new_q, inferred)
            if conflict is not None:
                return result(True, conflict, "detectable_precedence_conflict")
        for machine in unordered_machines:
            _edge_finding(machine, r, inst.dur, q, deadline, new_r, inferred)
            _edge_finding(machine, q, inst.dur, r, deadline, new_q, inferred, reverse=True)

        changed = new_r != r or new_q != q
        for u, v in inferred:
            if (reach[u] >> v) & 1:
                continue
            succ[u].append(v)
            indegree[v] += 1
            added.add((u, v))
            changed = True
        if not changed:
            # Expose all fixed same-machine relations, including paths via
            # other machines. Callers may identify unresolved pairs directly.
            added.update((u, v) for machine in inst.machine_ops for u in machine
                         for v in machine if (reach[u] >> v) & 1 and (u, v) not in original)
            return result(False, bound, "fixpoint")
        r, q = new_r, new_q
