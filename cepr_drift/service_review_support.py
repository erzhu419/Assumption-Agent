"""Outcome-blind check for a four-row witness of adaptive review capacity.

A schedule row has three pairs (prefix, local, external). Each slot is a
nonempty receipt ID or None for a masked slot. IDs can recur across rows.
The returned markings are a satisfiability proof, never predictions.
"""
from itertools import combinations


def _check(row):
    if len(row) != 3 or any(len(pair) != 2 for pair in row):
        raise ValueError('expected a prefix and two review pairs')
    if any(j is not None and (not isinstance(j, str) or not j)
           for pair in row for j in pair):
        raise ValueError('expected receipt ids or a masked slot')


def witness(a, b, c, d):
    """Can local distinguish a,b and external distinguish c,d simultaneously?

    Collapse forced equalities. Each of three required pair differences
    needs just one differing coordinate. Any choices of possible differences
    create at most three inequality edges. Such a simple graph always admits
    three colors (its minimum degree, and that of every subgraph, is <=2).
    A masked slot is a fixed fourth symbol outside this graph.
    """
    rows = a, b, c, d
    for row in rows:
        _check(row)
    ids = {j for row in rows for pair in row for j in pair if j is not None}
    root = {j: j for j in ids}

    def rep(j):
        if j is None:
            return None
        while root[j] != j:
            j = root[j]
        return j

    for left, right in ((a[0], b[0]), (a[2], b[2]), (c[0], d[0]), (c[1], d[1])):
        for x, y in zip(left, right):
            if (x is None) != (y is None):
                return None
            if x is not None:
                root[rep(x)] = rep(y)
    graph = {rep(j): set() for j in ids}
    for left, right in ((a[1], b[1]), (c[2], d[2]), (a[0], c[0])):
        for x, y in zip(left, right):
            i, j = rep(x), rep(y)
            if i == j:
                continue
            if None not in (i, j):
                graph[i].add(j)
                graph[j].add(i)
            break
        else:
            return None
    # With <= 3 edges, only the center of a star can have degree > 2.
    # Coloring by descending degree colors that center first.
    color = {}
    for i in sorted(graph, key=lambda j: (-len(graph[j]), j)):
        used = {color[j] for j in graph[i] if j in color}
        color[i] = next(x for x in (-1, 0, 1) if x not in used)
    return {j: color[rep(j)] for j in sorted(ids)}


def capacity(rows):
    """Count distinct ordered pairs of unordered pairs, collapsing duplicates."""
    groups = {}
    for i, row in rows.items():
        _check(row)
        key = tuple(tuple(pair) for pair in row)
        groups.setdefault(key, []).append(i)
    pairs = list(combinations(groups, 2))
    first = None
    patterns = count = 0
    for a, b in pairs:
        for c, d in pairs:
            if c in (a, b) or d in (a, b):
                continue
            proof = witness(a, b, c, d)
            if proof is None:
                continue
            patterns += 1
            count += len(groups[a]) * len(groups[b]) * len(groups[c]) * len(groups[d])
            if first is None:
                first = dict(rows=[groups[k][0] for k in (a, b, c, d)], symbols=proof)
    return dict(rows=len(rows), types=len(groups), patterns=patterns,
                combinations=count, first=first)
