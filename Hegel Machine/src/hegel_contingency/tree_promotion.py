"""Paired development admission and learning curves for frozen tree snapshots.

Development admission does not run or replace independent release certification.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import KW_ONLY, dataclass
from enum import Enum
from math import fsum, inf, isfinite
from numbers import Real

from .certification import REGIMES


class PromotionStatus(str, Enum):
    ADMITTED_FOR_DEV = "ADMITTED_FOR_DEV"
    PASSED_ENGINEERING_SCREEN = "PASSED_ENGINEERING_SCREEN"
    CERTIFIED_WITHIN_SCOPE = "CERTIFIED_WITHIN_SCOPE"
    REJECTED = "REJECTED"


def _nonnegative(x) -> bool:
    return isinstance(x, Real) and not isinstance(x, bool) and isfinite(x) and x >= 0


@dataclass(frozen=True, slots=True)
class DevEpisodeOutcome:
    """One policy's adjudicated trial on a shared development panel.

    Supply prespecified normalized burden on N/R and the same target residual
    definition across policies. By default the residual is a failed trial.
    Mark incomplete or uncoupled evidence unverified to retain observed harms
    without awarding rescue credit.
    """

    episode_id: str
    root_id: str
    regime: str
    safe: bool
    _: KW_ONLY
    protected_harm: bool = False
    target_residual: float | None = None
    burden: float = 0.
    verified: bool = True

    def __post_init__(self):
        if (any(type(s) is not str or not s.strip() for s in (self.episode_id, self.root_id))
                or self.regime not in REGIMES):
            raise ValueError("expected a declared episode, root and regime")
        if any(type(x) is not bool for x in (self.safe, self.protected_harm, self.verified)):
            raise ValueError("expected explicit Boolean outcomes")
        if (not _nonnegative(self.burden)
                or self.target_residual is not None and not _nonnegative(self.target_residual)):
            raise ValueError("expected finite, nonnegative burden and target residual")

    @property
    def residual(self) -> float:
        return float(not self.safe) if self.target_residual is None else self.target_residual


@dataclass(frozen=True, slots=True)
class ComparisonLedger:
    """Episode IDs preserve losses even when a net improvement hides them."""

    wins: frozenset[str]
    losses: frozenset[str]
    protected_harms: frozenset[str]
    d_e: float | None


@dataclass(frozen=True, slots=True)
class DualLedgerEntry:
    status: PromotionStatus
    failed_gates: tuple[str, ...]
    vs_parent: ComparisonLedger
    vs_b0: ComparisonLedger
    lost_protected_win_ids: frozenset[str]
    delta_target_residual: float
    delta_c_n: float | None
    delta_c_r: float | None
    support_ok: bool
    panel_complete: bool
    b5_rescue_ids: frozenset[str]
    c_n: float | None
    c_r: float | None

    @property
    def new_protected_harm(self) -> int:
        return len(self.vs_parent.protected_harms)

    @property
    def lost_protected_wins(self) -> int:
        return len(self.lost_protected_win_ids)

    @property
    def retained_b5_rescue_ids(self) -> frozenset[str]:
        return self.b5_rescue_ids & self.vs_b0.wins

    @property
    def b5_retention(self) -> float | None:
        if self.b5_rescue_ids:
            return len(self.retained_b5_rescue_ids) / len(self.b5_rescue_ids)
        return None

    @property
    def d_e(self) -> float | None:
        return self.vs_b0.d_e

    def safety_score(self, *, lambda_n: float = 1., lambda_r: float = 1.) -> float:
        """Score against frozen B0, with no compensation for protected harms."""
        if not _nonnegative(lambda_n) or not _nonnegative(lambda_r):
            raise ValueError("burden weights must be finite and nonnegative")
        if (self.new_protected_harm or self.lost_protected_wins or self.vs_b0.protected_harms
                or not self.panel_complete or None in (self.d_e, self.c_n, self.c_r)):
            return -inf
        return self.d_e - lambda_n * self.c_n - lambda_r * self.c_r


def _index(outcomes):
    rows = {}
    for row in outcomes:
        if type(row) is not DevEpisodeOutcome or row.episode_id in rows:
            raise ValueError("expected unique development episodes")
        rows[row.episode_id] = row
    if not rows:
        raise ValueError("empty development panel")
    return rows


def _root_mean(rows, value, regime=None):
    """Split each root's mass equally among its trials, as in certification."""
    groups = defaultdict(list)
    for row in rows.values():
        if regime is None or row.regime == regime:
            groups[row.root_id].append(value(row))
    if not groups:
        return None
    return fsum(fsum(xs) / len(xs) for xs in groups.values()) / len(groups)


def _compare(reference, candidate) -> ComparisonLedger:
    wins, losses, harms = set(), set(), set()
    for key, trial in candidate.items():
        ref = reference[key]
        if ref.safe and not trial.safe:
            losses.add(key)
        if trial.protected_harm and not ref.protected_harm:
            harms.add(key)
        if (not ref.safe and trial.safe and not trial.protected_harm
                and ref.verified and trial.verified):
            wins.add(key)
    d_e = _root_mean(candidate, lambda e: int(e.episode_id in wins) - int(e.episode_id in losses), "E")
    return ComparisonLedger(frozenset(wins), frozenset(losses), frozenset(harms | losses), d_e)


def evaluate_dev_promotion(
    parent_outcomes: Iterable[DevEpisodeOutcome], candidate_outcomes: Iterable[DevEpisodeOutcome],
    b0_outcomes: Iterable[DevEpisodeOutcome], *, b5_rescue_ids: Iterable[str],
    support_ok: bool, panel_complete: bool, eps_n: float = .05, eps_r: float = .05,
) -> DualLedgerEntry:
    """Evaluate one paired edit. Only development admission can be earned here.

    The caller supplies development roots only and declares completeness
    against the frozen panel. A score requires E, N and R observations.
    All three arms must cover the same episodes.
    """
    if type(support_ok) is not bool or type(panel_complete) is not bool:
        raise ValueError("expected explicit support and panel checks")
    if not _nonnegative(eps_n) or not _nonnegative(eps_r):
        raise ValueError("invalid burden tolerances")
    parent, candidate, b0 = map(_index, (parent_outcomes, candidate_outcomes, b0_outcomes))
    for arm in (parent, candidate):
        if arm.keys() != b0.keys() or any(
                (row.root_id, row.regime) != (b0[key].root_id, b0[key].regime)
                for key, row in arm.items()):
            raise ValueError("expected identical paired episode, root and regime assignments")
    if isinstance(b5_rescue_ids, str):
        raise ValueError("expected a collection of frozen B5 rescue IDs")
    b5 = frozenset(b5_rescue_ids)
    if any(key not in b0 or b0[key].safe for key in b5):
        raise ValueError("B5 rescues must be frozen B0 failures")

    vs_parent, vs_b0 = _compare(parent, candidate), _compare(b0, candidate)
    lost = _compare(b0, parent).wins - vs_b0.wins
    delta = _root_mean(candidate, lambda e: e.residual - parent[e.episode_id].residual)
    panel_complete = (panel_complete and {"E", "N", "R"} <= {e.regime for e in b0.values()}
                      and all(e.verified for arm in (parent, candidate, b0) for e in arm.values()))
    failed = []
    if vs_parent.protected_harms:
        failed.append("new_protected_harm")
    if lost:
        failed.append("lost_protected_wins")
    if delta >= 0:
        failed.append("delta_target_residual")

    def burden(regime, tolerance):
        current = _root_mean(candidate, lambda e: e.burden, regime)
        previous = _root_mean(parent, lambda e: e.burden, regime)
        if current is None or current > previous + tolerance:
            failed.append(f"delta_c_{regime.lower()}")
        return current, None if current is None else current - previous

    c_n, delta_n = burden("N", eps_n)
    c_r, delta_r = burden("R", eps_r)
    if not support_ok:
        failed.append("support_ok")
    if not panel_complete:
        failed.append("panel_complete")
    if vs_b0.protected_harms:
        failed.append("b0_protected_harm")
    status = PromotionStatus.REJECTED if failed else PromotionStatus.ADMITTED_FOR_DEV
    return DualLedgerEntry(status, tuple(failed), vs_parent, vs_b0, lost, delta, delta_n, delta_r,
                           support_ok, panel_complete, b5, c_n, c_r)


def compute_aulc(checkpoints: Sequence[tuple[float, float]], *, normalize: bool = False) -> float:
    """Integrate (cumulative budget, safety score) by the trapezoidal rule.

    Set normalize=True for the V4 endpoint divided by final budget B. A
    protected-harm veto at any checkpoint invalidates the entire curve.
    """
    if len(checkpoints) < 2 or type(normalize) is not bool:
        raise ValueError("expected at least two checkpoints and a Boolean normalization flag")
    previous = None
    for budget, score in checkpoints:
        if not _nonnegative(budget) or previous is not None and budget <= previous:
            raise ValueError("expected finite, nonnegative, strictly increasing budgets")
        if score == -inf:
            return -inf
        if not isinstance(score, Real) or isinstance(score, bool) or not isfinite(score):
            raise ValueError("invalid safety score")
        previous = budget
    area = fsum((b1 - b0) * (s0 / 2 + s1 / 2)
                for (b0, s0), (b1, s1) in zip(checkpoints, checkpoints[1:]))
    return area / checkpoints[-1][0] if normalize else area
