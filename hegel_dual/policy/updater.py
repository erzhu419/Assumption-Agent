"""Closed-episode signed scoring, with both views evaluated on the same choices."""

from collections.abc import Iterable
from dataclasses import replace
from fractions import Fraction
from itertools import combinations

from ..core.schema import Episode, UpdaterResult
from .policies import POLICIES, mask_training_view


def combine_episode_multisets(d1: Iterable[Episode], d2: Iterable[Episode]) -> tuple[Episode, ...]:
    return tuple(replace(e, tag=f"{block}/{e.tag}") for block, episodes in (("D1", d1), ("D2", d2))
                 for e in episodes)


def update_policy(incumbent_id: str, episodes: Iterable[Episode], z: int) -> UpdaterResult:
    if incumbent_id not in POLICIES or z not in (0, 1):
        raise ValueError("unknown incumbent or training view")
    tables = [{p: Fraction() for p in POLICIES} for _ in range(2)]
    for episode in episodes:
        if not episode.decisions:
            continue
        weight = (episode.reward - episode.baseline) / len(episode.decisions)
        for decision in episode.decisions:
            for view, table in enumerate(tables):
                x = mask_training_view(decision.features, view)
                for pid, choose in POLICIES.items():
                    if choose(x) == decision.action:
                        table[pid] += weight

    scores = tables[z]
    best = max(scores.values())
    tied = tuple(sorted((p for p in scores if scores[p] == best),
                        key=lambda p: (p != incumbent_id, p)))
    shifts = {p: tables[1][p] - tables[0][p] for p in POLICIES}
    deltas = {f"{p}-{q}": shifts[p] - shifts[q] for p, q in combinations(POLICIES, 2)}
    return UpdaterResult(scores, tied, tied[0], deltas)
