"""Finite positive scope closure for a three-field research instrument.

Join and meet are operations on guards, never on account amounts. Normalizing
the eight-entry truth vectors removes redundant nested exceptions. The parent
is assumed at the empty setting. Negation and price-dependent exceptions are
outside this declared language.
"""
from functools import lru_cache


@lru_cache(maxsize=1)
def positive_scopes():
    atoms = {sum(1 << m for m in range(8) if m & bit) for bit in (1, 2, 4)}
    known = atoms | {0}
    while True:
        extended = {out for a in known for b in known for out in (a | b, a & b)}
        if known == extended:
            return tuple(sorted(known))
        known = extended


def terms(scope, fields):
    """Minimal sufficient feature sets. A term subsuming a larger term wins."""
    return tuple(tuple(key for i, key in enumerate(fields) if m & (1 << i))
                 for m in range(1, 8) if scope & (1 << m)
                 and not any(n & m == n and scope & (1 << n) for n in range(1, m)))


def challenge(readings, available):
    """Each reading gives a logical mask and all compatible parent bits."""
    remaining = [rule for rule in positive_scopes()
                 if all(((rule >> m) & 1) in bits for m, bits in readings)]
    questions = []
    for m in available:
        n = sum((rule >> m) & 1 for rule in remaining)
        if 0 < n < len(remaining):
            questions.append((max(n, len(remaining) - n), m))
    return dict(remaining=remaining, next_mask=min(questions)[1] if questions else None)
