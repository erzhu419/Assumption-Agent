"""Paired admission, engineering screening and release of frozen tree snapshots.

Development admission does not run or replace independent release certification.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import KW_ONLY, dataclass, fields
from enum import Enum
from math import fsum, inf, isfinite
from numbers import Real

from .certification import (
    REGIMES, CertificationVerdict, ExposureBoundResult, RegimeCertificationReport,
)
from .contact_adjudication import ContactProfile, compare_contact_profiles
from .continuation_bank import DISCOVER_REGIMES, DevelopmentScope, _require_discover
from .contracts import _digest


class PromotionStatus(str, Enum):
    QUALIFIED_T0 = "QUALIFIED_T0"
    SEARCH_CANDIDATE = "SEARCH_CANDIDATE"
    REPAIR_ONLY = "REPAIR_ONLY"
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
    contact_profile: ContactProfile | None = None

    def __post_init__(self):
        if (any(type(s) is not str or not s.strip() for s in (self.episode_id, self.root_id))
                or self.regime not in REGIMES):
            raise ValueError("expected a declared episode, root and regime")
        if any(type(x) is not bool for x in (self.safe, self.protected_harm, self.verified)):
            raise ValueError("expected explicit Boolean outcomes")
        if isinstance(self.contact_profile, dict):
            object.__setattr__(self, "contact_profile", ContactProfile.from_dict(self.contact_profile))
        if self.contact_profile is not None and (type(self.contact_profile) is not ContactProfile
                                                 or self.safe and self.contact_profile.event_count):
            raise ValueError("invalid contact profile or collision marked safe")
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
    d_er: float | None = None
    primary_harms: frozenset[str] = frozenset()
    secondary_harms: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class DualLedgerEntry:
    status: PromotionStatus
    failed_gates: tuple[str, ...]
    vs_parent: ComparisonLedger
    vs_b0: ComparisonLedger
    lost_protected_win_ids: frozenset[str]
    delta_target_residual: float | None
    delta_c_n: float | None
    delta_c_r: float | None
    support_ok: bool
    panel_complete: bool
    b5_rescue_ids: frozenset[str]
    c_n: float | None
    c_r: float | None
    root_ids: frozenset[str] = frozenset()
    vs_b0_emg: ComparisonLedger | None = None
    scope: DevelopmentScope | None = None
    evidence_errors: tuple[str, ...] = ()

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

    @property
    def d_er(self) -> float | None:
        return self.vs_b0.d_er

    def balanced_safety_score(self, *, lambda_n: float = 1., lambda_r: float = 1.) -> float:
        score = self.safety_score(lambda_n=lambda_n, lambda_r=lambda_r)
        if self.d_er is None or score == -inf:
            return score
        return .5 * self.d_e + .5 * self.d_er - lambda_n * self.c_n - lambda_r * self.c_r

    def safety_score(self, *, lambda_n: float = 1., lambda_r: float = 1.) -> float:
        """Score against frozen B0, with no compensation for protected harms."""
        if not _nonnegative(lambda_n) or not _nonnegative(lambda_r):
            raise ValueError("burden weights must be finite and nonnegative")
        if (self.new_protected_harm or self.lost_protected_wins or self.vs_b0.protected_harms
                or not self.panel_complete or None in (self.d_e, self.c_n, self.c_r)):
            return -inf
        return self.d_e - lambda_n * self.c_n - lambda_r * self.c_r


def _index(outcomes, *, allow_empty=False):
    if outcomes is None:
        raise ValueError("missing development panel")
    rows = {}
    for row in outcomes:
        if type(row) is not DevEpisodeOutcome or row.episode_id in rows:
            raise ValueError("expected unique development episodes")
        rows[row.episode_id] = row
    if not rows and not allow_empty:
        raise ValueError("empty development panel")
    return rows


def _paired_index(reference, outcomes, *, allow_missing=False):
    rows = _index(outcomes, allow_empty=allow_missing)
    if (not allow_missing and rows.keys() != reference.keys()) or any(
            key not in reference
            or (row.root_id, row.regime) != (reference[key].root_id, reference[key].regime)
            for key, row in rows.items()):
        raise ValueError("expected identical paired episode, root and regime assignments")
    return rows


def _development_panels(partition, scope, *panels):
    """Check the declared boundary before consuming any training evidence."""
    _require_discover(partition, scope)
    allowed = DISCOVER_REGIMES if scope is None else scope.regime_set
    for panel in panels:
        rows = None if panel is None else tuple(panel)
        for row in rows or ():
            if not isinstance(row, DevEpisodeOutcome):
                raise ValueError("expected unique development episodes")
            if row.regime not in allowed:
                raise ValueError("SEALED_WITNESS_VIOLATION: regime outside the development scope")
            if scope is not None:
                scope.assert_family_allowed(row.root_id)
        yield rows


def _covers_regimes(b0, scope):
    required = {"E", "N", "R"}
    if scope is None:
        return required <= {e.regime for e in b0.values()}
    required.update(scope.regime_set)
    by_family = defaultdict(set)
    for episode in b0.values():
        by_family[episode.root_id].add(episode.regime)
    return all(required <= regimes for regimes in by_family.values())


def _root_mean(rows, value, regime=None):
    """Split each root's mass equally among its trials, as in certification."""
    groups = defaultdict(list)
    for row in rows.values():
        if regime is None or row.regime == regime:
            groups[row.root_id].append(value(row))
    if not groups:
        return None

    def average(values):
        # Preserve a constant panel exactly. Rounding the sum before division
        # can turn twelve identical 0.05 burdens into 0.05000000000000001.
        if all(v == values[0] for v in values):
            return float(values[0])
        return fsum(values) / len(values)

    return average([average(xs) for xs in groups.values()])


def _compare(reference, candidate) -> ComparisonLedger:
    wins, losses, harms = set(), set(), set()
    primary, secondary = set(), set()
    for key, trial in candidate.items():
        ref = reference[key]
        if ref.safe and not trial.safe:
            losses.add(key)
        if ref.contact_profile is not None and trial.contact_profile is not None:
            cmp = compare_contact_profiles(ref.contact_profile, trial.contact_profile,
                                           ref_safe=ref.safe, cand_safe=trial.safe)
            if cmp.full_horizon_regression:
                harms.add(key)
            if cmp.primary_regression:
                primary.add(key)
            elif cmp.secondary_regression:
                secondary.add(key)
        elif trial.protected_harm and not ref.protected_harm:
            harms.add(key)
        if (not ref.safe and trial.safe and not trial.protected_harm
                and ref.verified and trial.verified):
            wins.add(key)
    d_e = _root_mean(candidate, lambda e: int(e.episode_id in wins) - int(e.episode_id in losses), "E")
    d_er = _root_mean(candidate, lambda e: int(e.episode_id in wins) - int(e.episode_id in losses), "E_R")
    return ComparisonLedger(frozenset(wins), frozenset(losses), frozenset(harms | losses), d_e, d_er,
                            frozenset(primary), frozenset(secondary))


def frozen_b5_rescue_ids(
    b0_outcomes: Iterable[DevEpisodeOutcome], b5_outcomes: Iterable[DevEpisodeOutcome],
    *, partition: str = "discover", scope: DevelopmentScope | None = None,
) -> frozenset[str]:
    """Collect verified, harm-free B5 wins before examining the candidate."""
    b0_outcomes, b5_outcomes = _development_panels(partition, scope, b0_outcomes, b5_outcomes)
    b0 = _index(b0_outcomes)
    return _compare(b0, _paired_index(b0, b5_outcomes)).wins


def _b5_reference(b0, b5_rescue_ids, b5_outcomes):
    if isinstance(b5_rescue_ids, str) or (b5_rescue_ids is None and b5_outcomes is None):
        raise ValueError("expected B5 outcomes or frozen B5 rescue IDs")
    supplied = None if b5_rescue_ids is None else frozenset(b5_rescue_ids)
    if supplied is not None and any(key not in b0 or b0[key].safe for key in supplied):
        raise ValueError("B5 rescues must be frozen B0 failures")
    if b5_outcomes is None:
        return supplied, True
    b5 = _paired_index(b0, b5_outcomes)
    rescues = _compare(b0, b5).wins
    if supplied is not None and supplied != rescues:
        raise ValueError("supplied rescue IDs disagree with frozen B5 outcomes")
    return rescues, all(e.verified for e in b5.values())


def _clocked(*panels):
    return all(e.contact_profile is not None for panel in panels if panel is not None for e in panel)


def _emergency_reference(b0, trial, b0_emg_outcomes, required, failed, *, scope=None, parent=(),
                         require_repair_clocks=False):
    """Keep measured harms visible even when the emergency panel is unverified."""
    errors = ()
    clock_failure = False
    # Old Discover replays can have no emergency comparator and no clocks.
    # A single clock on any arm rules out falling back to Boolean comparisons.
    any_clock = any(e.contact_profile is not None
                    for arm in (b0.values(), trial.values(), parent, b0_emg_outcomes)
                    if arm is not None for e in arm)
    need_clocks = (required or require_repair_clocks or any_clock
                   or (b0_emg_outcomes is not None and scope is not None))
    # Repair additionally measures role-specific violations against native B0.
    if need_clocks and not _clocked(
            trial.values(), parent, b0_emg_outcomes, b0.values() if require_repair_clocks else None):
        error = "missing_emergency_contact_clock"
        # Legacy Boolean-only callers use failed_gates for measured failures.
        # A wholly unclocked panel has no timing evidence to evaluate. Reject
        # it as an input error while retaining its Boolean comparisons.
        if not any_clock and scope is None and not require_repair_clocks and b0_emg_outcomes is not None:
            errors = (error,)
        else:
            failed.append(error)
            clock_failure = True
    if b0_emg_outcomes is None:
        if required:
            failed.append("missing_emergency_reference")
        return None, not required and not clock_failure, errors
    b0_emg_map = _paired_index(b0, b0_emg_outcomes)
    verified = all(e.verified for e in b0_emg_map.values())
    if not verified:
        failed.append("unverified_emergency_pair")
    emergency = _compare(b0_emg_map, trial)
    if emergency.protected_harms:
        failed.append("b0_emg_protected_harm")
    return emergency, verified and not clock_failure, errors


def evaluate_t0_qualification(
    t0_outcomes: Iterable[DevEpisodeOutcome], b0_outcomes: Iterable[DevEpisodeOutcome], *,
    b5_rescue_ids: Iterable[str] | None = None, b5_outcomes: Iterable[DevEpisodeOutcome] | None = None,
    b0_emg_outcomes: Iterable[DevEpisodeOutcome] | None = None,
    require_b0_emg: bool = False,
    support_ok: bool, panel_complete: bool, eps_n: float = .05, eps_r: float = .05,
    partition: str = "discover", scope: DevelopmentScope | None = None,
) -> DualLedgerEntry:
    """Qualify the initial guarded tree against native B0 at absolute burden limits."""
    if type(support_ok) is not bool or type(panel_complete) is not bool:
        raise ValueError("expected explicit support and panel checks")
    if not _nonnegative(eps_n) or not _nonnegative(eps_r):
        raise ValueError("invalid burden tolerances")
    b0_outcomes, t0_outcomes, b5_outcomes, b0_emg_outcomes = _development_panels(
        partition, scope, b0_outcomes, t0_outcomes, b5_outcomes, b0_emg_outcomes)
    require_b0_emg = require_b0_emg or partition == "dev_criticality"
    b0 = _index(b0_outcomes)
    trial = _paired_index(b0, t0_outcomes, allow_missing=True)
    if b5_rescue_ids is None and b5_outcomes is None:
        b5_rescue_ids = ()
    rescues, b5_verified = _b5_reference(b0, b5_rescue_ids, b5_outcomes)
    failed = []
    emergency, emg_verified, errors = _emergency_reference(
        b0, trial, b0_emg_outcomes, require_b0_emg, failed, scope=scope)
    complete = (panel_complete and b5_verified and emg_verified and trial.keys() == b0.keys()
                and _covers_regimes(b0, scope)
                and all(e.verified for arm in (b0, trial) for e in arm.values()))
    vs_b0 = _compare(b0, trial)
    c_n = _root_mean(trial, lambda e: e.burden, "N")
    c_r = _root_mean(trial, lambda e: e.burden, "R")
    failed.extend(name for name, bad in (
        ("b0_protected_harm", vs_b0.protected_harms), ("c_n", c_n is None or c_n > eps_n),
        ("c_r", c_r is None or c_r > eps_r), ("support_ok", not support_ok),
        ("incomplete_panel", not complete)) if bad)
    status = PromotionStatus.REJECTED if failed or errors else PromotionStatus.QUALIFIED_T0
    return DualLedgerEntry(status, tuple(failed), _compare(trial, trial), vs_b0, frozenset(),
                           None, None, None, support_ok, complete and not errors, rescues, c_n, c_r,
                           frozenset(e.root_id for e in b0.values()), emergency, scope, errors)


def evaluate_dev_promotion(
    parent_outcomes: Iterable[DevEpisodeOutcome], candidate_outcomes: Iterable[DevEpisodeOutcome],
    b0_outcomes: Iterable[DevEpisodeOutcome], *, b5_rescue_ids: Iterable[str] | None = None,
    b5_outcomes: Iterable[DevEpisodeOutcome] | None = None,
    b0_emg_outcomes: Iterable[DevEpisodeOutcome] | None = None,
    require_b0_emg: bool = False, require_repair_clocks: bool = False,
    support_ok: bool, panel_complete: bool, eps_n: float = .05, eps_r: float = .05,
    partition: str = "discover", scope: DevelopmentScope | None = None,
) -> DualLedgerEntry:
    """Evaluate one paired edit. Only development admission can be earned here.

    The caller supplies development roots only and declares completeness
    against the frozen panel. A score requires E, N and R observations.
    Supply the frozen B5 panel or a previously frozen set of rescue IDs.
    Missing candidate rows receive no rescue credit and veto admission.
    """
    if type(support_ok) is not bool or type(panel_complete) is not bool:
        raise ValueError("expected explicit support and panel checks")
    if not _nonnegative(eps_n) or not _nonnegative(eps_r):
        raise ValueError("invalid burden tolerances")
    b0_outcomes, parent_outcomes, candidate_outcomes, b5_outcomes, b0_emg_outcomes = _development_panels(
        partition, scope, b0_outcomes, parent_outcomes, candidate_outcomes, b5_outcomes, b0_emg_outcomes)
    require_b0_emg = require_b0_emg or partition == "dev_criticality"
    b0 = _index(b0_outcomes)
    parent = _paired_index(b0, parent_outcomes)
    candidate = _paired_index(b0, candidate_outcomes, allow_missing=True)
    rescues, b5_verified = _b5_reference(b0, b5_rescue_ids, b5_outcomes)
    failed = []
    emergency, emg_verified, errors = _emergency_reference(
        b0, candidate, b0_emg_outcomes, require_b0_emg, failed, scope=scope, parent=parent.values(),
        require_repair_clocks=require_repair_clocks)
    panel_complete = panel_complete and b5_verified and emg_verified

    vs_parent, vs_b0 = _compare(parent, candidate), _compare(b0, candidate)
    lost = _compare(b0, parent).wins - vs_b0.wins
    delta = _root_mean(candidate, lambda e: e.residual - parent[e.episode_id].residual)
    panel_complete = (panel_complete and candidate.keys() == b0.keys()
                      and _covers_regimes(b0, scope)
                      and all(e.verified for arm in (parent, candidate, b0) for e in arm.values()))
    if vs_parent.protected_harms:
        failed.append("new_protected_harm")
    if lost:
        failed.append("lost_protected_wins")
    if delta is None or delta >= 0:
        failed.append("delta_target_residual")

    def burden(regime, tolerance):
        current = _root_mean(candidate, lambda e: e.burden, regime)
        previous = _root_mean(parent, lambda e: e.burden, regime)
        if current is None or current > tolerance:
            failed.append(f"absolute_c_{regime.lower()}")
        if current is None or previous is None or current > previous + tolerance:
            failed.append(f"delta_c_{regime.lower()}")
        return current, None if current is None else current - previous

    c_n, delta_n = burden("N", eps_n)
    c_r, delta_r = burden("R", eps_r)
    if not support_ok:
        failed.append("support_ok")
    if not panel_complete:
        failed.append("incomplete_panel")
    if vs_b0.protected_harms:
        failed.append("b0_protected_harm")
    status = PromotionStatus.REJECTED if failed or errors else PromotionStatus.ADMITTED_FOR_DEV
    return DualLedgerEntry(status, tuple(failed), vs_parent, vs_b0, lost, delta, delta_n, delta_r,
                           support_ok, panel_complete and not errors, rescues, c_n, c_r,
                           frozenset(e.root_id for e in b0.values()), emergency, scope, errors)


Violation = tuple[str, str, str, str]


def violation_set(outcomes, b0_outcomes, b0_emg_outcomes=None) -> frozenset[Violation]:
    """Keep each comparator and every new role distinct, even on a shared episode.

    A missing candidate episode contributes no evidence. The separate formal
    completeness check always vetoes advancement of a partial panel.
    """
    b0 = _index(b0_outcomes)
    if any(row.regime not in DISCOVER_REGIMES for row in b0.values()):
        raise ValueError("SEALED_WITNESS_VIOLATION: non-development regime")
    trial = _paired_index(b0, outcomes, allow_missing=True)
    references = {"B0": b0}
    if b0_emg_outcomes is not None:
        references["B0_emg"] = _paired_index(b0, b0_emg_outcomes)
        if not _clocked(trial.values(), b0.values(), references["B0_emg"].values()):
            raise ValueError("missing_emergency_contact_clock")
    violations = set()
    for name, reference in references.items():
        for key, row in trial.items():
            ref = reference[key]
            if ref.contact_profile is None or row.contact_profile is None:
                if ref.safe and not row.safe:
                    violations.add((key, name, "safe_loss", "safe"))
                if row.protected_harm and not ref.protected_harm:
                    violations.add((key, name, "protected_harm", "any"))
                continue
            cmp = compare_contact_profiles(ref.contact_profile, row.contact_profile,
                                           ref_safe=ref.safe, cand_safe=row.safe)
            if cmp.safe_loss:
                violations.add((key, name, "safe_loss", "safe"))
            # An earlier first collision is a primary regression even for
            # the same role. Bind it to the affected first-contact roles.
            primary = row.contact_profile.primary_roles if cmp.first_earlier else cmp.new_primary_roles
            violations.update((key, name, "primary_role", role) for role in primary)
            violations.update((key, name, "secondary_role", role) for role in cmp.new_secondary_roles)
    return frozenset(violations)


@dataclass(frozen=True, kw_only=True)
class SearchAdvancementEntry(DualLedgerEntry):
    """Search diagnostics. Engineering screening still requires a formal entry."""

    unresolved_b0_secondary_harms: frozenset[str]
    admitted_eligible: bool
    formal_failed_gates: tuple[str, ...]
    parent_violations: frozenset[Violation] = frozenset()
    candidate_violations: frozenset[Violation] = frozenset()


def _search_vetoes(entry):
    # Only explicitly adjudicated secondary-only episodes can be carried forward.
    # Boolean-only comparisons, including mixed panels, retain their full veto.
    b0 = entry.vs_b0
    return tuple(name for name, bad in (
        ("safe_loss", entry.vs_parent.losses),
        ("b0_primary_harm", b0.primary_harms or b0.protected_harms - b0.secondary_harms),
        ("new_protected_harm", entry.vs_parent.protected_harms),
        ("b0_emg_protected_harm", entry.vs_b0_emg and entry.vs_b0_emg.protected_harms),
        ("missing_emergency_reference", "missing_emergency_reference" in entry.failed_gates),
        ("missing_emergency_contact_clock", "missing_emergency_contact_clock" in entry.failed_gates
         or "missing_emergency_contact_clock" in entry.evidence_errors),
        ("lost_protected_wins", entry.lost_protected_win_ids),
        ("support_ok", not entry.support_ok),
        ("incomplete_panel", not entry.panel_complete),
    ) if bad)


def _search_improvement(formal, parent):
    paired = formal.vs_parent
    extreme_delta = (paired.d_e or 0.) + (paired.d_er or 0.)
    if extreme_delta == 0. and formal.panel_complete:
        previous_cost = sum(_root_mean(parent, lambda e: e.burden, regime) for regime in ("N", "R"))
        return formal.c_n + formal.c_r < previous_cost - 1e-9
    return extreme_delta > 0.


def _search_entry(formal, status, failed, **diagnostics):
    evidence = {f.name: getattr(formal, f.name) for f in fields(formal)
                if f.name not in ("status", "failed_gates")}
    return SearchAdvancementEntry(
        status=status, failed_gates=failed, unresolved_b0_secondary_harms=formal.vs_b0.secondary_harms,
        admitted_eligible=formal.status == PromotionStatus.ADMITTED_FOR_DEV,
        formal_failed_gates=formal.failed_gates, **diagnostics, **evidence)


def evaluate_search_advancement(
    parent_outcomes: Iterable[DevEpisodeOutcome], candidate_outcomes: Iterable[DevEpisodeOutcome],
    b0_outcomes: Iterable[DevEpisodeOutcome], *, b5_rescue_ids: Iterable[str] | None = None,
    b5_outcomes: Iterable[DevEpisodeOutcome] | None = None,
    b0_emg_outcomes: Iterable[DevEpisodeOutcome] | None = None,
    require_b0_emg: bool = False,
    support_ok: bool, panel_complete: bool, eps_n: float = .05, eps_r: float = .05,
    partition: str = "discover", scope: DevelopmentScope | None = None,
) -> SearchAdvancementEntry:
    """Advance the search tree while preserving the independent admission verdict."""
    _require_discover(partition, scope)
    parent = _index(parent_outcomes)
    if b5_rescue_ids is None and b5_outcomes is None:
        b5_rescue_ids = ()
    formal = evaluate_dev_promotion(
        parent.values(), candidate_outcomes, b0_outcomes, b5_rescue_ids=b5_rescue_ids, b5_outcomes=b5_outcomes,
        b0_emg_outcomes=b0_emg_outcomes, support_ok=support_ok, panel_complete=panel_complete,
        eps_n=eps_n, eps_r=eps_r, partition=partition, scope=scope, require_b0_emg=require_b0_emg)
    failed = _search_vetoes(formal)
    if not _search_improvement(formal, parent):
        failed += ("search_objective",)
    return _search_entry(formal, PromotionStatus.REJECTED if failed else PromotionStatus.SEARCH_CANDIDATE,
                         failed)


def evaluate_repair_advancement(
    parent_outcomes: Iterable[DevEpisodeOutcome], candidate_outcomes: Iterable[DevEpisodeOutcome],
    b0_outcomes: Iterable[DevEpisodeOutcome], *, b5_rescue_ids: Iterable[str] | None = None,
    b5_outcomes: Iterable[DevEpisodeOutcome] | None = None,
    b0_emg_outcomes: Iterable[DevEpisodeOutcome] | None = None,
    require_b0_emg: bool = False,
    support_ok: bool, panel_complete: bool, eps_n: float = .05, eps_r: float = .05,
    partition: str = "discover", scope: DevelopmentScope | None = None,
) -> SearchAdvancementEntry:
    """Permit verified progress on inherited harms without conferring admission."""
    _require_discover(partition, scope)
    parent, trial, b0 = tuple(parent_outcomes), tuple(candidate_outcomes), tuple(b0_outcomes)
    emergency = None if b0_emg_outcomes is None else tuple(b0_emg_outcomes)
    if b5_rescue_ids is None and b5_outcomes is None:
        b5_rescue_ids = ()
    formal = evaluate_dev_promotion(
        parent, trial, b0, b5_rescue_ids=b5_rescue_ids, b5_outcomes=b5_outcomes,
        b0_emg_outcomes=emergency, require_b0_emg=require_b0_emg, require_repair_clocks=True,
        support_ok=support_ok, panel_complete=panel_complete, eps_n=eps_n, eps_r=eps_r,
        partition=partition, scope=scope)
    if "missing_emergency_contact_clock" in formal.failed_gates:
        return _search_entry(formal, PromotionStatus.REJECTED, formal.failed_gates)
    before = violation_set(parent, b0, emergency)
    after = violation_set(trial, b0, emergency)
    status, failed = formal.status, ()
    if status != PromotionStatus.ADMITTED_FOR_DEV:
        failed = tuple(name for name, bad in (
            ("support_ok", not formal.support_ok),
            ("incomplete_panel", not formal.panel_complete),
            ("missing_emergency_reference", "missing_emergency_reference" in formal.failed_gates),
            ("unverified_emergency_pair", "unverified_emergency_pair" in formal.failed_gates),
            ("safe_loss", formal.vs_parent.losses),
            ("new_protected_harm", formal.vs_parent.protected_harms),
            ("lost_protected_wins", formal.lost_protected_win_ids),
            ("new_violation", not after.issubset(before)),
            ("search_objective", len(after) >= len(before) and not _search_improvement(formal, _index(parent))),
        ) if bad)
        if not failed:
            status = PromotionStatus.REPAIR_ONLY
    return _search_entry(formal, status, failed, parent_violations=before, candidate_violations=after)


def compute_primary_search_score(entry: DualLedgerEntry) -> float:
    """AULC_search_primary_v1 uses the frozen balanced weights and search vetoes."""
    if _search_vetoes(entry) or None in (entry.d_e, entry.c_n, entry.c_r):
        return -inf
    safety = entry.d_e if entry.d_er is None else .5 * entry.d_e + .5 * entry.d_er
    return safety - entry.c_n - entry.c_r


@dataclass(frozen=True, slots=True)
class EngineeringScreenEntry:
    status: PromotionStatus
    policy_digest: str | None = None


def has_formal_admission(entry: DualLedgerEntry) -> bool:
    """Only the formal ledger may authorize access to the engineering screen."""
    return (type(entry) is DualLedgerEntry
            and entry.status in (PromotionStatus.ADMITTED_FOR_DEV, PromotionStatus.QUALIFIED_T0)
            and not entry.failed_gates and not entry.evidence_errors and entry.support_ok
            and entry.panel_complete and bool(entry.root_ids))


def evaluate_engineering_screen(
    dev_entry: DualLedgerEntry, selection_outcomes: Iterable[DevEpisodeOutcome],
    confirmation_outcomes: Iterable[DevEpisodeOutcome], b0_confirm: Iterable[DevEpisodeOutcome],
    b5_confirm: Iterable[DevEpisodeOutcome], *, min_b5_retention: float = .70,
    eps_n: float = .05, eps_r: float = .05, policy_digest: str | None = None,
) -> EngineeringScreenEntry:
    """Screen an admitted policy on separate selection and confirmation roots.

    Selection must cover E/N/R. On the five-regime confirmation panel require
    a positive observed E improvement, bounded N/R burden and B5 retention
    within each regime with rescues. A screen without a frozen policy digest
    is diagnostic only and cannot authorize release.
    """
    if (not _nonnegative(min_b5_retention) or not .70 <= min_b5_retention <= 1
            or not _nonnegative(eps_n) or not _nonnegative(eps_r)):
        raise ValueError("invalid engineering screen tolerances")
    rejected = EngineeringScreenEntry(PromotionStatus.REJECTED, policy_digest)
    if not has_formal_admission(dev_entry):
        return rejected
    try:
        selection = _index(selection_outcomes)
        b0 = _index(b0_confirm)
        candidate = _paired_index(b0, confirmation_outcomes)
        b5 = _paired_index(b0, b5_confirm)
    except ValueError:
        return rejected
    selected = {e.root_id for e in selection.values()}
    confirmed = {e.root_id for e in b0.values()}
    if (dev_entry.root_ids & (selected | confirmed) or selected & confirmed
            or not {"E", "N", "R"} <= {e.regime for e in selection.values()}
            or {e.regime for e in b0.values()} != set(REGIMES)
            or any(not e.verified for arm in (selection, b0, candidate, b5) for e in arm.values())
            or any(e.protected_harm for arm in (selection, candidate) for e in arm.values())):
        return rejected

    ledger = _compare(b0, candidate)
    rescues = _compare(b0, b5).wins
    if ledger.protected_harms or ledger.d_e <= 0 or not rescues:
        return rejected
    for regime in REGIMES:
        ids = {key for key in rescues if b0[key].regime == regime}
        if ids and len(ids & ledger.wins) / len(ids) < min_b5_retention:
            return rejected
    for regime, limit in (("N", eps_n), ("R", eps_r)):
        delta = _root_mean(candidate, lambda e: e.burden - b0[e.episode_id].burden, regime)
        if delta > limit:
            return rejected
    return EngineeringScreenEntry(PromotionStatus.PASSED_ENGINEERING_SCREEN, policy_digest)


def evaluate_release_certification(
    screen_entry: EngineeringScreenEntry, certificate: CertificationVerdict,
) -> PromotionStatus:
    """Require an approved independent verdict for the screened policy."""
    if (type(screen_entry) is not EngineeringScreenEntry
            or screen_entry.status is not PromotionStatus.PASSED_ENGINEERING_SCREEN
            or type(certificate) is not CertificationVerdict or certificate.approved is not True
            or type(screen_entry.policy_digest) is not str or not screen_entry.policy_digest
            or screen_entry.policy_digest != certificate.policy_digest
            or certificate.failed_gates != () or type(certificate.regime_reports) is not dict
            or set(certificate.regime_reports) != set(REGIMES)
            or type(certificate.exposure_bound) is not ExposureBoundResult
            or certificate.exposure_bound.conditional_harm_unknown):
        return PromotionStatus.REJECTED
    try:
        _digest(certificate.policy_digest)
    except ValueError:
        return PromotionStatus.REJECTED
    # Reports are held in a mutable dictionary even on a frozen verdict.
    rescues = retained = 0
    for regime, report in certificate.regime_reports.items():
        if (type(report) is not RegimeCertificationReport or report.regime != regime
                or not 0 < report.n_roots <= report.n_episodes
                or report.protected_harm_count or report.newly_lost
                or not 0 <= report.harm_ucb <= report.delta_limit <= 1
                or regime == "E" and not report.delta_lower > 0
                or not 0 <= report.retained_b5_rescues <= report.b5_rescues <= report.n_episodes
                or report.b5_rescues and report.b5_rescue_retention < .70):
            return PromotionStatus.REJECTED
        rescues += report.b5_rescues
        retained += report.retained_b5_rescues
    if not rescues or certificate.b5_retention != retained / rescues:
        return PromotionStatus.REJECTED
    return PromotionStatus.CERTIFIED_WITHIN_SCOPE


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


def compute_admitted_aulc(checkpoints: Sequence[tuple[float, float]], *,
                          final_budget: float | None = None, normalize: bool = True) -> float:
    """Hold each admitted score until the next decision. Native B0 earns zero before admission."""
    if not checkpoints or type(normalize) is not bool:
        raise ValueError("expected admitted checkpoints and a Boolean normalization flag")
    previous, held = 0., 0.
    intervals = []
    for budget, score in checkpoints:
        if not _nonnegative(budget) or budget < previous:
            raise ValueError("expected finite nondecreasing rollout budgets")
        if not isinstance(score, Real) or isinstance(score, bool) or not isfinite(score):
            raise ValueError("expected a finite admitted score")
        intervals.append((budget - previous) * held)
        previous, held = budget, score
    end = previous if final_budget is None else final_budget
    if not _nonnegative(end) or end <= 0 or end < previous:
        raise ValueError("expected positive final budget covering all admissions")
    area = fsum([*intervals, (end - previous) * held])
    return area / end if normalize else area
