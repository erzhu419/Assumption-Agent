"""Paired admission, engineering screening and release of frozen tree snapshots.

Development admission does not run or replace independent release certification.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import KW_ONLY, dataclass, fields, replace
from enum import Enum
from math import fsum, inf, isfinite
from numbers import Real
from types import MappingProxyType

from .canonical import canonical_digest
from .certification import (
    REGIMES, CertificationVerdict, ExposureBoundResult, RegimeCertificationReport,
)
from .contact_adjudication import (
    ContactProfile, HarmAtom, compare_contact_profiles, contact_prefix_before, contact_signature,
    extract_harm_atoms, serialize_harm_atoms,
)
from .continuation_bank import DISCOVER_REGIMES, DevelopmentScope, _require_discover
from .contracts import _digest
from .receipts import EpisodeCouplingOutcome, verified_rescue
from .selection_v4 import (
    GEOMETRY_EVIDENCE_DIRECTORY, HISTORICAL_ONLY_MANIFEST_SHA256, TURN14_CARLA_CENSUS_SHA256,
    TURN14_CARLA_SOURCE, TURN14_TOWN13_UIDS,
)


class PromotionStatus(str, Enum):
    QUALIFIED_T0 = "QUALIFIED_T0"
    SEARCH_CANDIDATE = "SEARCH_CANDIDATE"
    REPAIR_ONLY = "REPAIR_ONLY"
    ADMITTED_FOR_DEV = "ADMITTED_FOR_DEV"
    QUALIFIED_STANDALONE_OVERLAY = "QUALIFIED_STANDALONE_OVERLAY"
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
    # Optional per-reference evidence used only for incremental screening.
    legal: bool | None = None
    rescue_eligible: bool | None = None
    diverged: bool | None = None  # Applied divergence against native B0.
    diverged_vs_emg: bool | None = None
    first_divergence_tick: int | None = None
    first_divergence_applied_frame: int | None = None
    emg_divergence_tick: int | None = None
    emg_divergence_applied_frame: int | None = None

    def __post_init__(self):
        if (any(type(s) is not str or not s.strip() for s in (self.episode_id, self.root_id))
                or self.regime not in REGIMES):
            raise ValueError("expected a declared episode, root and regime")
        if any(type(x) is not bool for x in (self.safe, self.protected_harm, self.verified)):
            raise ValueError("expected explicit Boolean outcomes")
        if any(x is not None and type(x) is not bool
               for x in (self.legal, self.rescue_eligible, self.diverged, self.diverged_vs_emg)):
            raise ValueError("expected optional Boolean evidence")
        for decision, applied in ((self.first_divergence_tick, self.first_divergence_applied_frame),
                                  (self.emg_divergence_tick, self.emg_divergence_applied_frame)):
            if (decision is not None and (type(decision) is not int or decision < 0)
                    or applied is not None and (type(applied) is not int or decision is None or applied < decision)):
                raise ValueError("invalid development divergence clock")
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


def _compare(reference, candidate, *, native=False, frozen_b5=False) -> ComparisonLedger:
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
        # A native clock cannot attest to a comparison against a parent or M.
        # Preserve Boolean-only historical snapshots with no timing evidence.
        timed = trial.diverged is not None or trial.first_divergence_tick is not None
        profiled = ref.contact_profile is not None or trial.contact_profile is not None
        if (native and timed) or (frozen_b5 and (timed or profiled)):
            if _eligible_rescue(ref, trial, trial.diverged):
                wins.add(key)
        elif (not ref.safe and trial.safe and not trial.protected_harm
              and ref.rescue_eligible is not False and ref.verified and trial.verified):
            wins.add(key)
    d_e = _root_mean(candidate, lambda e: int(e.episode_id in wins) - int(e.episode_id in losses), "E")
    d_er = _root_mean(candidate, lambda e: int(e.episode_id in wins) - int(e.episode_id in losses), "E_R")
    return ComparisonLedger(frozenset(wins), frozenset(losses), frozenset(harms | losses), d_e, d_er,
                            frozenset(primary), frozenset(secondary))


def frozen_b5_rescue_ids(
    b0_outcomes: Iterable[DevEpisodeOutcome], b5_outcomes: Iterable[DevEpisodeOutcome],
    *, partition: str = "discover", scope: DevelopmentScope | None = None,
    require_clocks: bool = False,
) -> frozenset[str]:
    """Only unscoped historical summaries with opaque IDs may lack event clocks."""
    b0_outcomes, b5_outcomes = _development_panels(partition, scope, b0_outcomes, b5_outcomes)
    b0 = _index(b0_outcomes)
    strict = require_clocks or scope is not None or partition != "discover" or any("/" in key for key in b0)
    return _b5_reference(b0, None, b5_outcomes, require_clocks=strict)[0]


def _b5_reference(b0, b5_rescue_ids, b5_outcomes, *, require_clocks=True):
    if isinstance(b5_rescue_ids, str) or (b5_rescue_ids is None and b5_outcomes is None):
        raise ValueError("expected B5 outcomes or frozen B5 rescue IDs")
    supplied = None if b5_rescue_ids is None else frozenset(b5_rescue_ids)
    if supplied is not None and any(key not in b0 or b0[key].safe for key in supplied):
        raise ValueError("B5 rescues must be frozen B0 failures")
    if b5_outcomes is None:
        return supplied, True
    b5 = _paired_index(b0, b5_outcomes)
    if require_clocks:
        rescues = frozenset(k for k, ref in b0.items() if _eligible_rescue(ref, b5[k], b5[k].diverged))
    else:
        rescues = _compare(b0, b5, frozen_b5=True).wins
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
    rescues, b5_verified = _b5_reference(b0, b5_rescue_ids, b5_outcomes,
                                         require_clocks=scope is not None or partition != "discover")
    failed = []
    emergency, emg_verified, errors = _emergency_reference(
        b0, trial, b0_emg_outcomes, require_b0_emg, failed, scope=scope)
    complete = (panel_complete and b5_verified and emg_verified and trial.keys() == b0.keys()
                and _covers_regimes(b0, scope)
                and all(e.verified for arm in (b0, trial) for e in arm.values()))
    vs_b0 = _compare(b0, trial, native=True)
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
    rescues, b5_verified = _b5_reference(b0, b5_rescue_ids, b5_outcomes,
                                         require_clocks=scope is not None or partition != "discover")
    failed = []
    emergency, emg_verified, errors = _emergency_reference(
        b0, candidate, b0_emg_outcomes, require_b0_emg, failed, scope=scope, parent=parent.values(),
        require_repair_clocks=require_repair_clocks)
    panel_complete = panel_complete and b5_verified and emg_verified

    vs_parent, vs_b0 = _compare(parent, candidate), _compare(b0, candidate, native=True)
    lost = _compare(b0, parent, native=True).wins - vs_b0.wins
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


admit_dev_candidate = evaluate_dev_promotion


OVERLAY_PROTOCOL_VERSION = "incremental-overlay-v1"
OVERLAY_PROTOCOL_SPEC = {
    "version": OVERLAY_PROTOCOL_VERSION,
    "references": {"B": "B0", "M": "B0_emg"},
    "harm": "full horizon, zero onset tolerance, including earlier shared-role contact",
    "atom": ("family_uid", "episode_id", "regime", "actor_role", "kind"),
    "gates": ("H_M(T) empty", "H_B(T) subset H_B(M)", "complete direct pairs", "support",
              "N/R legal", "c_n <= eps_n", "c_r <= eps_r", "delta_e_vs_emg > 0"),
    "required_regimes": ("E", "E_R", "N", "R"),
    "direct": ("native_to_emergency", "native_to_candidate", "emergency_to_candidate"),
    "when_present": ("native_to_b5", "parent_to_candidate"),
    "accepted_reasons": ("applied_divergence", "no_divergence"),
    "burden": "profile-normalized vs B, equal family weights",
    "defaults": {"eps_n": .05, "eps_r": .05, "min_b5_retention": None},
    "gain": "equal-family net wins, eligible failures and verified direct applied divergence",
    "retention": "per-regime native B5 rescues retained on E and E_R",
    "score": "0.5*delta_e_vs_emg + 0.5*delta_er_vs_emg - c_n - c_r, veto = -inf",
}
OVERLAY_PROTOCOL_DIGEST = canonical_digest(OVERLAY_PROTOCOL_SPEC)

OVERLAY_PROTOCOL_V2_VERSION = "incremental-overlay-v2"
OVERLAY_PROTOCOL_V2_SPEC = {
    **OVERLAY_PROTOCOL_SPEC,
    "version": OVERLAY_PROTOCOL_V2_VERSION,
    "direct": (*OVERLAY_PROTOCOL_SPEC["direct"], "native_to_b5"),
    "when_present": ("parent_to_candidate",),
    "chronology": ("equal protected contact history before applied frame",
                   "equal protected endpoints without divergence",
                   "decision < reference contact and applied <= reference contact"),
    "retention": {
        "denominator": "verified native B0 to B5 rescues in E and E_R",
        "option_b": ("d_E > 0", "10*n_E >= 7*d_E", "10*(n_E+n_ER) >= 7*(d_E+d_ER)",
                     "retain every verified emergency rescue in the E_R denominator"),
        "option_a": ("d_E > 0", "10*n_E >= 7*d_E", "10*n_ER >= 7*d_ER"),
        "binding": ("unopened_confirmation", "certification"),
    },
    "selection_rank": ("descending net credited E + E_R", "ascending unrounded c_n + c_r",
                       "ascending original policy seal"),
    "joint_95": {"harm_confidence": .995, "efficacy_confidence": .975, "exposure_confidence": .95},
}
OVERLAY_PROTOCOL_V2_DIGEST = canonical_digest(OVERLAY_PROTOCOL_V2_SPEC)

_RETENTION_REGIMES = ("E", "E_R")


class _RetentionMap(dict):
    """Read-only dict with immutable values, compatible with dataclasses.asdict."""

    def _readonly(self, *args, **kwargs):
        raise TypeError("read-only retention report")

    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _readonly

    def __deepcopy__(self, memo):
        return type(self)(self)


@dataclass(frozen=True, slots=True)
class RetentionReport:
    """Native B5 rescue identities with both predeclared retention decisions."""

    denominator_ids_by_regime: dict[str, tuple[str, ...]]
    retained_ids_by_regime: dict[str, tuple[str, ...]]
    emergency_common_ids_by_regime: dict[str, tuple[str, ...]]
    lost_emergency_er_ids: tuple[str, ...]
    newly_retained_er_ids: tuple[str, ...]
    er_opportunity_ids: tuple[str, ...]
    rho_new_er: float | None
    pooled_numerator: int
    pooled_denominator: int
    pooled_ratio: float | None
    ratios_by_regime: dict[str, float | None]
    d_e_status: str
    d_er_status: str
    incremental_B_pass: bool
    strict_A_pass: bool
    failed_gates: tuple[str, ...]
    strict_A_failed_gates: tuple[str, ...]

    def __post_init__(self):
        for name in ("denominator_ids_by_regime", "retained_ids_by_regime",
                     "emergency_common_ids_by_regime", "ratios_by_regime"):
            object.__setattr__(self, name, _RetentionMap(getattr(self, name)))

    def episode_ids(self, regime: str) -> frozenset[str]:
        """Collect all retention claims for the corresponding assignment panel."""
        ids = frozenset(self.denominator_ids_by_regime.get(regime, ())).union(
            self.retained_ids_by_regime.get(regime, ()), self.emergency_common_ids_by_regime.get(regime, ()))
        if regime == "E_R":
            ids = ids.union(self.lost_emergency_er_ids, self.newly_retained_er_ids, self.er_opportunity_ids)
        return ids

    def to_dict(self) -> dict:
        def encode(value):
            if isinstance(value, Mapping):
                return {key: encode(v) for key, v in value.items()}
            return list(value) if isinstance(value, tuple) else value

        return {f.name: encode(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping) -> RetentionReport:
        """Recompute every summary and decision from the three identity sets."""
        if not isinstance(data, Mapping) or set(data) != {f.name for f in fields(cls)}:
            raise ValueError("invalid retention report fields")
        report = compute_overlay_retention_report(
            denominator_ids_by_regime=data["denominator_ids_by_regime"],
            candidate_ids_by_regime=data["retained_ids_by_regime"],
            emergency_ids_by_regime=data["emergency_common_ids_by_regime"])
        if canonical_digest(report.to_dict()) != canonical_digest(data):
            raise ValueError("inconsistent retention report")
        return report


def _verified_ids(reference, outcomes, regime):
    return {k for k, ref in reference.items() if ref.regime == regime and k in outcomes
            and _eligible_rescue(ref, outcomes[k], outcomes[k].diverged)}


def compute_overlay_retention_report(
    b0_outcomes=None, b5_outcomes=None, b0_emg_outcomes=None, candidate_outcomes=None, *,
    denominator_ids_by_regime=None, candidate_ids_by_regime=None, emergency_ids_by_regime=None,
) -> RetentionReport:
    """Use either four aligned DEV panels or three native-relative verified win sets.

    The certification adapter supplies the latter after checking each direct edge.
    Candidate omissions can never reduce the B5 denominator.
    """
    panels = (b0_outcomes, b5_outcomes, b0_emg_outcomes, candidate_outcomes)
    ids = (denominator_ids_by_regime, candidate_ids_by_regime, emergency_ids_by_regime)
    if any(panel is not None for panel in panels):
        if any(group is not None for group in ids):
            raise ValueError("supply panels or verified ID sets exclusively")
        native = _index(b0_outcomes)
        b5 = _paired_index(native, b5_outcomes)
        emergency = _paired_index(native, b0_emg_outcomes)
        candidate = _paired_index(native, candidate_outcomes, allow_missing=True)
        ids = tuple({r: _verified_ids(native, arm, r) for r in _RETENTION_REGIMES}
                    for arm in (b5, candidate, emergency))

    def checked(group):
        if not isinstance(group, Mapping) or set(group) != set(_RETENTION_REGIMES):
            raise ValueError("expected E and E_R rescue ID sets")
        result = {}
        for regime, values in group.items():
            if (not isinstance(values, (tuple, list, set, frozenset))
                    or any(type(k) is not str or not k.strip() for k in values)
                    or len(set(values)) != len(values)):
                raise ValueError("invalid rescue IDs")
            result[regime] = set(values)
        return result

    denominator, candidate, emergency = map(checked, ids)
    if ((denominator["E"] | candidate["E"] | emergency["E"])
            & (denominator["E_R"] | candidate["E_R"] | emergency["E_R"])):
        raise ValueError("rescue ID reused across regimes")
    retained = {r: group & candidate[r] for r, group in denominator.items()}
    common = {r: group & emergency[r] for r, group in denominator.items()}
    lost = common["E_R"] - retained["E_R"]
    new = retained["E_R"] - common["E_R"]
    opportunities = denominator["E_R"] - common["E_R"]
    d_e, d_er = (len(denominator[r]) for r in _RETENTION_REGIMES)
    n_e, n_er = (len(retained[r]) for r in _RETENTION_REGIMES)
    n, d = n_e + n_er, d_e + d_er
    baseline = tuple(gate for gate, bad in (
        ("d_E_zero", not d_e), ("E:b5_retention", 10 * n_e < 7 * d_e)) if bad)
    pooled = ("b5_retention",) if not d or 10 * n < 7 * d else ()
    option_b = baseline + pooled + (("emergency_er_b5_preservation",) if lost else ())
    option_a = baseline + (("E_R:b5_retention",) if 10 * n_er < 7 * d_er else ()) + pooled

    def ordered(groups):
        return {r: tuple(sorted(groups[r])) for r in _RETENTION_REGIMES}

    return RetentionReport(
        denominator_ids_by_regime=ordered(denominator), retained_ids_by_regime=ordered(retained),
        emergency_common_ids_by_regime=ordered(common), lost_emergency_er_ids=tuple(sorted(lost)),
        newly_retained_er_ids=tuple(sorted(new)), er_opportunity_ids=tuple(sorted(opportunities)),
        rho_new_er=len(new) / len(opportunities) if opportunities else None,
        pooled_numerator=n, pooled_denominator=d, pooled_ratio=n / d if d else None,
        ratios_by_regime={"E": n_e / d_e if d_e else None, "E_R": n_er / d_er if d_er else None},
        d_e_status="OK" if d_e else "INCONCLUSIVE_NO_PASS",
        d_er_status="OK" if d_er else "NA_NO_REAR_COVERAGE_CLAIM",
        incremental_B_pass=not option_b, strict_A_pass=not option_a,
        failed_gates=option_b, strict_A_failed_gates=option_a)


@dataclass(frozen=True, slots=True)
class IncrementalOverlayVerdict:
    """A standalone qualification never authorizes native HEGEL admission."""

    status: PromotionStatus
    failed_gates: tuple[str, ...]
    overlay_score: float
    delta_e_vs_emg: float | None
    delta_er_vs_emg: float | None
    c_n: float | None
    c_r: float | None
    uncoupled_pairs: int
    missing_pairs: int
    native_zero_harm_passed: bool
    native_harm_count: int
    emg_native_harm_count: int
    extra_native_harm_atoms: frozenset[HarmAtom]
    incremental_harm_atoms: frozenset[HarmAtom]
    native_harm_atoms: frozenset[HarmAtom]
    m_native_harm_atoms: frozenset[HarmAtom]
    b5_native_retention: dict | None
    protocol_version: str = OVERLAY_PROTOCOL_VERSION
    protocol_digest: str = OVERLAY_PROTOCOL_DIGEST
    retention_report: RetentionReport | None = None
    net_verified_E: int = 0
    net_verified_ER: int = 0

    def to_dict(self) -> dict:
        result = {f.name: getattr(self, f.name) for f in fields(self)}
        result["status"] = self.status.value
        result["failed_gates"] = list(self.failed_gates)
        if self.retention_report is not None:
            result["retention_report"] = self.retention_report.to_dict()
        if self.overlay_score == -inf:
            result["overlay_score"] = "-inf"
        for key in ("extra_native_harm_atoms", "incremental_harm_atoms",
                    "native_harm_atoms", "m_native_harm_atoms"):
            result[key] = serialize_harm_atoms(result[key])
        return result


def _eligible_rescue(ref, trial, diverged, *, emergency=False):
    """Use a direct receipt or its verified projection on a DEV outcome."""
    if ref.contact_profile is None or trial.contact_profile is None:
        return False
    eligible = ref.rescue_eligible
    if eligible is None:
        eligible = bool(ref.contact_profile.all_roles)
    if type(diverged) is EpisodeCouplingOutcome:
        coupling = diverged
    else:
        decision = trial.emg_divergence_tick if emergency else trial.first_divergence_tick
        applied = trial.emg_divergence_applied_frame if emergency else trial.first_divergence_applied_frame
        if diverged is not True or decision is None:
            return False
        coupling = EpisodeCouplingOutcome(True, True, decision, None, "applied_divergence", applied)
    return verified_rescue(
        reference_safe=ref.safe, candidate_safe=trial.safe, rescue_eligible=eligible,
        protected_harm=trial.protected_harm, coupling=coupling,
        ref_first_contact_tick=ref.contact_profile.first_tick,
        reference_verified=ref.verified, candidate_verified=trial.verified)


def compute_b5_native_retention(b0_outcomes, b5_outcomes, candidate_outcomes, *,
                                regimes=("E", "E_R")) -> dict:
    """Freeze D_r against native B0 before examining any candidate rescues.

    Explicit applied divergence is required on both comparisons. Missing
    candidate rows receive zero credit and cannot shrink the denominator.
    """
    if isinstance(regimes, str):
        raise ValueError("expected a sequence of retention regimes")
    b0 = _index(b0_outcomes)
    b5 = _paired_index(b0, b5_outcomes)
    trial = _paired_index(b0, candidate_outcomes, allow_missing=True)
    result = {}
    for regime in regimes:
        if regime not in REGIMES or regime in result:
            raise ValueError("expected distinct known retention regimes")
        ids = _verified_ids(b0, b5, regime)
        retained = ids & _verified_ids(b0, trial, regime)
        result[regime] = dict(denominator=len(ids), retained=len(retained),
                              rho=len(retained) / len(ids) if ids else None,
                              denominator_ids=sorted(ids), retained_ids=sorted(retained))
    return result


def _consistent_endpoints(ref, trial, receipt):
    left, right = ref.contact_profile, trial.contact_profile
    if not receipt.diverged:
        return ref.safe == trial.safe and contact_signature(left) == contact_signature(right)
    if left is None or right is None:
        return True  # Missing clocks are a separate mandatory veto.
    applied = receipt.first_divergence_applied_frame
    if applied is None:
        return False
    if contact_prefix_before(left, applied) != contact_prefix_before(right, applied):
        return False
    # A decision on the contact frame itself cannot explain a rescue.
    return (ref.safe or not trial.safe or left.first_tick is None and ref.rescue_eligible is False
            or receipt.precedes_contact(left.first_tick))


def _overlay_pair_evidence(b0, emergency, trial, b5, receipts):
    """Validate direct receipts per comparison, without transitive coupling."""
    pairs = {"native_to_emergency": (b0, emergency), "native_to_candidate": (b0, trial),
             "emergency_to_candidate": (emergency, trial)}
    if b5 is not None:
        pairs["native_to_b5"] = b0, b5
    # A policy's generic verified flag cannot attest to any particular edge.
    if receipts is None:
        receipts = {}
    if not isinstance(receipts, Mapping):
        raise ValueError("expected direct receipts by comparator and episode")
    if "parent_to_candidate" in receipts:
        pairs["parent_to_candidate"] = b0, trial  # Parent identities match the frozen panel.
    if receipts.keys() - pairs.keys():
        raise ValueError("unexpected overlay comparator")

    missing = uncoupled = 0
    for name, (left, right) in pairs.items():
        rows = receipts.get(name)
        if rows is None:
            rows = {}
        if not isinstance(rows, Mapping) or rows.keys() - b0.keys():
            raise ValueError("unexpected overlay pair identities")
        for key in b0:
            if key not in left or key not in right:
                missing += 1
                continue
            receipt = rows.get(key)
            if receipt is None:
                missing += 1
                diverged = False
            else:
                if isinstance(receipt, Mapping):
                    try:
                        receipt = EpisodeCouplingOutcome(**receipt)
                    except TypeError as exc:
                        raise ValueError("invalid overlay pair fields") from exc
                if type(receipt) is not EpisodeCouplingOutcome:
                    raise ValueError("expected direct coupling receipt")
                # Reject historical F10 receipts even when their coupled flag
                # was set before the diagnostic-only rule took effect, and
                # reject contradictory no_divergence receipts with changed safety.
                reason = "applied_divergence" if receipt.diverged else "no_divergence"
                consistent = (receipt.diverged or left[key].safe == right[key].safe
                              if name == "parent_to_candidate"
                              else _consistent_endpoints(left[key], right[key], receipt))
                timed = not receipt.diverged or receipt.first_divergence_applied_frame is not None
                coupled = receipt.coupled_through_divergence and receipt.reason == reason and consistent and timed
                uncoupled += not coupled
                diverged = coupled and receipt.diverged
            decision = receipt.first_divergence_tick if diverged else None
            applied = receipt.first_divergence_applied_frame if diverged else None
            if name == "emergency_to_candidate":
                trial[key] = replace(trial[key], diverged_vs_emg=diverged, emg_divergence_tick=decision,
                                     emg_divergence_applied_frame=applied)
            elif name in ("native_to_candidate", "native_to_b5", "native_to_emergency"):
                right[key] = replace(right[key], diverged=diverged, first_divergence_tick=decision,
                                     first_divergence_applied_frame=applied)
    return missing, uncoupled


def _panel_atoms(reference, outcomes):
    atoms = set()
    for key in outcomes.keys() & reference.keys():
        ref, row = reference[key], outcomes[key]
        if ref.contact_profile is not None and row.contact_profile is not None:
            atoms.update(extract_harm_atoms(key, row.root_id, row.regime, ref.contact_profile, row.contact_profile,
                                            ref_safe=ref.safe, cand_safe=row.safe))
    return frozenset(atoms)


def qualify_standalone_overlay(
    b0_outcomes: Iterable[DevEpisodeOutcome], b0_emg_outcomes: Iterable[DevEpisodeOutcome],
    candidate_outcomes: Iterable[DevEpisodeOutcome], *, b5_outcomes: Iterable[DevEpisodeOutcome] | None = None,
    pair_couplings: Mapping | None = None, uncoupled_pairs: int = 0, missing_pairs: int = 0,
    eps_n: float = .05, eps_r: float = .05, support_ok: bool = True, panel_complete: bool = True,
    min_b5_retention: float | None = None, retention_contract: str | None = None,
    b5_retention_report: RetentionReport | None = None,
) -> IncrementalOverlayVerdict:
    """Evaluate an overlay against M while retaining the independent native verdict.

    Candidate burden must already be computed against B0 at the root profile
    speed. Supply direct pair receipts by comparator and episode ID and
    explicit legality evidence for every N/R candidate episode. V2 uses
    descriptive retention on DEV/Selection and binding Option B (or the
    separate Option A diagnostic) on complete Confirmation panels.
    """
    if (type(support_ok) is not bool or type(panel_complete) is not bool
            or any(type(n) is not int or n < 0 for n in (missing_pairs, uncoupled_pairs))
            or not _nonnegative(eps_n) or not _nonnegative(eps_r)
            or min_b5_retention is not None and (not _nonnegative(min_b5_retention) or min_b5_retention > 1)):
        raise ValueError("invalid overlay gates")
    if (retention_contract not in (None, "descriptive", "option_b", "option_a")
            or retention_contract is not None and min_b5_retention is not None):
        raise ValueError("invalid overlay retention contract")
    b0 = _index(b0_outcomes)
    emg = _paired_index(b0, b0_emg_outcomes, allow_missing=True)
    trial = _paired_index(b0, candidate_outcomes, allow_missing=True)
    b5 = None if b5_outcomes is None else _paired_index(b0, b5_outcomes, allow_missing=True)
    if retention_contract is not None and b5 is None:
        b5 = {}  # A missing V2 comparison arm cannot masquerade as d_E = 0.
    missing, uncoupled = _overlay_pair_evidence(b0, emg, trial, b5, pair_couplings)
    # Caller summaries can also cover cells missing from the native panel.
    missing_pairs = max(missing_pairs, missing)
    uncoupled_pairs = max(uncoupled_pairs, uncoupled)
    panel_complete = (panel_complete and {"E", "E_R", "N", "R"} <= {e.regime for e in b0.values()}
                      and all(e.verified for arm in (b0, emg, trial, b5 or {}) for e in arm.values()))
    clocked = _clocked(b0.values(), emg.values(), trial.values(), (b5 or {}).values())
    incremental = _panel_atoms(emg, trial)
    native = _panel_atoms(b0, trial)
    inherited = _panel_atoms(b0, emg)
    extra = native - inherited

    paired = {k: row for k, row in trial.items() if k in emg}
    net = {k: int(_eligible_rescue(emg[k], row, row.diverged_vs_emg, emergency=True))
           - int(emg[k].safe and not row.safe) for k, row in paired.items()}
    delta_e, delta_er = (_root_mean(paired, lambda row: net[row.episode_id], r) for r in _RETENTION_REGIMES)
    net_e, net_er = (sum(net[k] for k in paired if paired[k].regime == r) for r in _RETENTION_REGIMES)
    c_n, c_r = (_root_mean(trial, lambda e: e.burden, r) for r in ("N", "R"))
    illegal = any(row.legal is not True for row in trial.values() if row.regime in ("N", "R"))
    retention = report = None
    if b5 is not None and b5.keys() == b0.keys():
        retention = compute_b5_native_retention(b0.values(), b5.values(), trial.values())
        if emg.keys() == b0.keys():
            report = compute_overlay_retention_report(
                denominator_ids_by_regime={r: row["denominator_ids"] for r, row in retention.items()},
                candidate_ids_by_regime={r: row["retained_ids"] for r, row in retention.items()},
                emergency_ids_by_regime={r: _verified_ids(b0, emg, r) for r in _RETENTION_REGIMES})
    if b5_retention_report is not None and b5_retention_report != report:
        raise ValueError("supplied retention report disagrees with direct pair evidence")
    ratios = [row["rho"] for row in (retention or {}).values() if row["denominator"]]
    failed = tuple(name for name, bad in (
        ("missing_contact_clock", not clocked),
        ("incremental_harm", incremental),
        ("extra_native_harm_atoms", extra),
        ("c_n", c_n is None or c_n > eps_n),
        ("c_r", c_r is None or c_r > eps_r),
        ("legality", illegal),
        ("uncoupled_pairs", uncoupled_pairs),
        ("missing_pairs", missing_pairs),
        ("incomplete_panel", not panel_complete or delta_er is None),
        ("support_ok", not support_ok),
        ("delta_e_vs_emg", delta_e is None or delta_e <= 0),
        ("b5_native_retention", min_b5_retention is not None and (not ratios or min(ratios) < min_b5_retention)),
    ) if bad)
    if report is not None and retention_contract in ("option_b", "option_a"):
        failed += report.failed_gates if retention_contract == "option_b" else report.strict_A_failed_gates
    status = PromotionStatus.REJECTED if failed else PromotionStatus.QUALIFIED_STANDALONE_OVERLAY
    score = -inf if failed else .5 * delta_e + .5 * delta_er - c_n - c_r
    return IncrementalOverlayVerdict(
        status, failed, score, delta_e, delta_er, c_n, c_r, uncoupled_pairs, missing_pairs,
        not native and clocked and not missing_pairs and not uncoupled_pairs and panel_complete,
        len(native), len(inherited), extra, incremental, native, inherited, retention,
        protocol_version=OVERLAY_PROTOCOL_VERSION if retention_contract is None else OVERLAY_PROTOCOL_V2_VERSION,
        protocol_digest=OVERLAY_PROTOCOL_DIGEST if retention_contract is None else OVERLAY_PROTOCOL_V2_DIGEST,
        retention_report=report, net_verified_E=net_e, net_verified_ER=net_er)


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
            violations.update((key, name, "earlier_secondary", role)
                              for role, _, _ in cmp.earlier_role_onsets
                              if not cmp.first_earlier or role not in row.contact_profile.primary_roles)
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

    ledger = _compare(b0, candidate, native=True)
    rescues = _compare(b0, b5, native=True).wins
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
            or certificate.exposure_bound.n_coupling_failures != 0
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


# This is a separate prospective contract. Never mutate the historical specs.
OVERLAY_PROTOCOL_V3_VERSION = "incremental-overlay-v3"
OVERLAY_PROTOCOL_V3_SPEC = {
    **{k: v for k, v in OVERLAY_PROTOCOL_V2_SPEC.items() if k not in ("retention", "selection_rank")},
    "version": OVERLAY_PROTOCOL_V3_VERSION,
    "retention": {
        **OVERLAY_PROTOCOL_V2_SPEC["retention"],
        "binding": ("replication_sealed", "unopened_confirmation", "certification"),
    },
    "selection": {
        "schema": "fresh-selection-v3/1", "strata": {"S0": 8, "S1": 8, "S2": 8},
        "roster": ("B0", "B0_emg", "B5", "empty_v3_T1", "V4.2"),
        "parent": "preserve every safe T1 episode, verify E rescues over M and T1 in >=2 families",
        "insufficient_headroom": "INCONCLUSIVE_PARENT_HEADROOM",
        "clearance_m": 150., "traffic_light_clearance_m": 40., "geometry_prehistory_s": 4.5,
    },
    "ordered_stages": ("selection_v3", "replication_sealed", "unopened_confirmation", "certification"),
    "families_roots_cells": {
        "selection_v3": (24, 96, 384), "replication_sealed": (12, 48, 192),
        "unopened_confirmation": (12, 48, 240), "certification": (120, 480, 2400),
    },
    "qualification_protocol_digest": OVERLAY_PROTOCOL_V2_DIGEST,
    "mechanisms_per_family": 4,
    "regimes": {"selection_v3": DISCOVER_REGIMES, "replication_sealed": DISCOVER_REGIMES,
                "unopened_confirmation": REGIMES, "certification": REGIMES},
    "stage_pins": "four distinct active containers, seven assignment projections with fixed DEV exclusions",
    "backend": {"HC_LATTICE_BACKEND": "c99_lattice_v1", "HC_REQUIRE_NATIVE_BACKEND": "1",
                "fallback_allowed": False},
    "observations": {"include_lane_geometry": True, "default_follower_cohort": "continuous_gap_delayed"},
    "receipt_signature": "Ed25519 over the canonical digest of every stage receipt",
    "trajectory_evidence": "observed decision and applied frames, signed trajectory digest and full contact events",
    "certification_min_net_E": 120,
}
OVERLAY_PROTOCOL_V3_DIGEST = canonical_digest(OVERLAY_PROTOCOL_V3_SPEC)


OVERLAY_PROTOCOL_V4_VERSION = "overlay-protocol-v4/1"
OVERLAY_PROTOCOL_V4_SPEC = {
    "version": OVERLAY_PROTOCOL_V4_VERSION,
    "predecessor_digest": OVERLAY_PROTOCOL_V3_DIGEST,
    "selection": {
        "roster": ("B0", "B0_emg", "B5", "empty_v3_T1", "V5.2"),
        "optional_matched_comparators": ("V4.2", "V5_full"),
        "strata": {"1A": {"S0": 8, "S1": 8, "S2": 8}, "1B": {"S0": 5, "S1": 5, "S2": 5}},
        "regimes": DISCOVER_REGIMES,
        "mechanisms_per_family": 4,
        "headroom": "E families with an eligible parent contact failure",
        "gain": "E families with a strict rescue of both parent and M on the same episode",
        "minimum_families": 2,
        "max_lost_parent_episodes": 0,
        "verdict_order": ("invalid_panel", "protection_and_burden", "headroom", "dual_rescue", "pass"),
    },
    "edges": ("STRICT_CAUSAL", "COMMON_PRIMARY_ONLY", "UNRESOLVED"),
    "chronology": "decision < contact and applied <= contact, gear included in feedback",
    "credit": "strict direct edges only for rescue, retention and exposure",
    "harm": "full observed horizon, verified incremental harm and upper(V) subset lower(M) vs B0",
    "followup_ticks": 40,
    "burden": {"eps_n": .050, "eps_r": .050, "horizon_ticks": 87,
               "gate": "equal-family legacy profile vs B0", "completion": "finalized metrics"},
    "certification": {"allocation": "joint_95", "retention": "option_b"},
    "signature": "Ed25519 over canonical digest",
}
OVERLAY_PROTOCOL_V4_DIGEST = canonical_digest(OVERLAY_PROTOCOL_V4_SPEC)


OVERLAY_PROTOCOL_V4_2_VERSION = "overlay-protocol-v4/2"
OVERLAY_PROTOCOL_V4_2_SPEC = {
    **OVERLAY_PROTOCOL_V4_SPEC,
    "version": OVERLAY_PROTOCOL_V4_2_VERSION,
    "predecessor_digest": OVERLAY_PROTOCOL_V4_DIGEST,
    "registration": "overlay-registration-v4/2",
    "adjudicator_version": "overlay-adjudicator-v4/2",
    "stage_1b_designs": {
        "stage_1b_15": {"towns": {"Town11": 7, "Town12": 2, "Town13": 6},
                        "strata": {"S0": 5, "S1": 5, "S2": 5}, "source": "opendrive"},
        "stage_1b_15_2c": {"towns": {"Town11": 6, "Town12": 2, "Town13": 7},
                           "strata": {"S0": 5, "S1": 5, "S2": 5}, "source": "opendrive+carla_map_linked",
                           "replace_slot": 4, "replacement_stratum": "S1", "rank": "first eligible by _rank"},
        "stage_1b_12_2a": {"towns": {"Town11": 6, "Town12": 2, "Town13": 4},
                           "strata": {"S0": 4, "S1": 4, "S2": 4}, "source": "opendrive",
                           "drop_slots": (4, 12, 14)},
    },
    "automatic_stage3": False,
    "chronology": "first divergent offer < attributable FIFO/clipped application <= reference contact",
    "actuation": "both arms through contact, measured FIFO initialization, queued and clipped controls, full worker trace",
    "paired_actuation": "identical FIFO delay, launch hold and effective caps throughout the episode",
    "actuation_source_tick": "both raw u_selected and clipped commands differ at the source of the first physical change",
    "unexplained_actuation": "UNRESOLVED, no rescue, retention or exposure credit",
    "benign": "absolute N/R safe, legal, completed, no timeout and zero C_completion",
    "noncompletion": {"all_arms": "STOP_INVALID_PANEL", "candidate": "STOP_NO_WINNER"},
    "attempts": "unique retained UIDs, one PASS per cell, explicit zero-contact FAIL and DISCARDED retries",
    "attempt_manifest": "producer ledger per shard, exact row digests, contiguous per-cell indices and predecessor UIDs",
    "attempt_reconciliation": "bidirectional retry metadata and counts, all supplied telemetry, including resumed attempts",
    "decision_sidecar": "reconcile every directly reconstructible decision field on every retained attempt",
    "follower_cohort": "one registered model across all arms, regimes, attempts, DEV panels and downstream stages",
    "geometry": "canonical selection-v4-carla-map-crossval/2, one pass per registered corridor UID, zero rollouts",
    "selection-v4/2": "preserve retained slots and scenarios, replay directed road, lane section and junction "
                      "links between all samples, including every intervening connector in disjointness",
    "historical_only_manifest_sha256": HISTORICAL_ONLY_MANIFEST_SHA256,
    "town13_replacement": {
        "census_sha256": TURN14_CARLA_CENSUS_SHA256, "producer": TURN14_CARLA_SOURCE,
        "corridor_uids": TURN14_TOWN13_UIDS,
        "rule": "authenticate and rank all eight, bind all observations and rejection reasons, "
                "permit 2A only after sealed exhaustion",
    },
    "geometry_commitment": {
        "schema": "selection-v4-geometry-evidence/1",
        "directory_at_head": GEOMETRY_EVIDENCE_DIRECTORY,
        "bind": "canonical cross-validation digest, manifest, census, raw probe, maps, XML, exclusions and candidates",
    },
    "geometry_inventory": "bind each corridor's peers, exclusions, traffic lights and official route counts "
                          "to the selection manifest, zero official routes only in allowed unlisted towns",
    "geometry_evidence": "canonical receipt and corridor seals, producer thresholds and nonnegative margins, "
                         "adjacent Z error <= 0.75 m, no failures or shared roads including official vertices and infill",
    "backend": {"backend_id": "c99_lattice_v1", "fallback_policy": "strict_fail_closed"},
    "dev_roots_min_safe_E": {"dev_criticality": (84, 81), "discover": (48, 48), "dev_stress": (72, 67)},
    # dev_stress_factorial_v1_manifest.json reuses 18 opened DEV families.
    # The assignment map includes the entire runnable root for each local ID.
    "dev_stress_manifest_pin": {
        "sha256": "b6b107526ce25e9e908c11fc9feba3e7c0b1faaac7fbaae012a1ce081bad13d2",
        "scenario_sha256": "4b1c75c71169c384cc8a499b83e6959488e485d19a62bb4ba381d31941023d26",
        "assignment_map_digest": "000732e72a16ec219e96f37f89dbc764d6a47950551f46298378e78c5d44ced1",
        "root_families_digest": "e93b7b9a752c661684d402934a9342718e43406ddc3ffdb4faf03f377fa750a1",
    },
    "dev": "signed five-arm replay, no criticality E collision, incremental or extra native harm or lost T1",
    "dev_diagnostic": "exact DEV episode and edge coverage, verified exposure and resolved containment, "
                      "diagnostic only",
    "authorization": "replay the sealed selection manifest, downstream projections, all signed DEV panels and "
                     "three signed ancestors, exact candidate seal and all 2400 certification assignments",
    "final_panel": "only matrix adjudication of raw trajectories and producer attempts may approve, "
                   "all arms legal, tracked, completed without timeout, absolute benign safety and burden gates",
    "certification": {"allocation": "joint_95", "claims": "five regime harm bounds and E efficacy",
                      "separate_exposure_confidence": .95, "retention": "option_b"},
    "ordered_stages": ("selection_v4", "replication_sealed", "unopened_confirmation", "certification"),
    "downstream_roster": ("B0", "B0_emg", "B5", "V5.2"),
    "downstream_families": {"replication_sealed": 12, "unopened_confirmation": 12, "certification": 120},
    "regimes": {"selection_v4": DISCOVER_REGIMES, "replication_sealed": DISCOVER_REGIMES,
                "unopened_confirmation": REGIMES, "certification": REGIMES},
    "downstream": "positive net verified E and binding Option B at each stage",
    "certification_min_net_E": 120,
}
OVERLAY_PROTOCOL_V4_2_DIGEST = canonical_digest(OVERLAY_PROTOCOL_V4_2_SPEC)


def _frozen_workers_v43():
    """Independent DEV and prospective pins for the deployed empty_v3_T1 stack."""
    tree = "ad2924638c98ac4b4ef092151890b067e9fd5cf168dc0c9ffcfa947df0511fa8"
    support = "d17812bfb5d26f6a9baee77d27a4a8a8282d537d4c85788f378f00977d30e25f"
    base = dict(ego_brake_mps2=6., ego_delay_s=.3, follower_brake_mps2=5., follower_delay_s=1.3,
                follower_tail=True)
    predictive = dict(base, conditional_recovery=True, monitor_version="predictive_v1",
                      rear_mode="candidate_conditioned")
    v3 = dict(predictive, library_version="v3", lane_verifier_version="actual_v1")
    parent = dict(v3, arm="HEGEL_TREE", action_consistent=True, clean_projection=True, require_full_history=True,
                  wait_mode="masked_wait", tree_sha256=tree, tree_file_sha256=tree, leaf_support_sha256=support)
    revision = dict(parent, enable_owned_revision=True, enable_protective_handoff=True, revision_cost=0.,
                    revision_yield_bank=True)
    full = dict(revision, enable_track_memory=True, enable_v5_hidden_physics=True, enable_v5_locus_latch=True,
                enable_v5_unified_initiation=True)
    return {
        "settings": {
            "B0": dict(base, arm="B0"),
            "B0_emg": dict(v3, arm="B0_emg", clean_projection=False),
            "B5": dict(predictive, arm="B5", library_version="v2"),
            "empty_v3_T1": parent, "V4.2": revision, "V5_full": full,
        },
        "settings_digest": {
            "B0": "3e20f2e9f4179c71021415da4ccbe16c2490ea28b23ed2c8084086e6e0d6ce6a",
            "B0_emg": "b9cf65cf6a02f3008b335dbc7f17eda09413400dd4844aff24409f00c945de2c",
            "B5": "c91f03bce5c152b9755fdb732d2e47b96750da396cebad5bc391b4fb32d88e80",
            "empty_v3_T1": "6bbb1e2981f5aee10ae96df6ce65a8c8659b811eb65f0ad19b191a73026d603d",
            "V4.2": "315b7d2f9347b79a94aa551d66a4aa6316ffad6a62bf436125a69bfdaf953ec5",
            "V5_full": "7b7b6444be54df0f0978dfe90c21ca03e789adb6d1f511ce99569bd6e13f03b9",
        },
        "authority_mode": "CALIBRATED_GUARD",
        "tree_artifacts": {
            "tree_sha256": tree, "tree_file_sha256": tree, "support_digest": support,
            "leaf_support_digest": "463f43d43921d0c52e4db496f1ead600f75ce19017fbd5e8aa70fa6856a532b1",
            "compiled_bytecode_digest": "a3de312e2a25cf0734df3c5c66a0adac7580daebd65d67e9434938a825c23a69",
        },
    }


# Stage 1B uses the retained slots and stratum counts in stage_1b_designs.
# The inherited selection rule still requires two same-episode dual rescues
# in distinct families. The second burden threshold adds no candidate.
OVERLAY_PROTOCOL_V4_3_VERSION = "overlay-protocol-v4/3"
OVERLAY_PROTOCOL_V4_3_SPEC = {
    **OVERLAY_PROTOCOL_V4_2_SPEC,
    "version": OVERLAY_PROTOCOL_V4_3_VERSION,
    "frozen_workers": _frozen_workers_v43(),
    "predecessor_digest": OVERLAY_PROTOCOL_V4_2_DIGEST,
    "registration": "overlay-registration-v4/3",
    "adjudicator_version": "overlay-adjudicator-v4/3",
    "candidate": "V5_full",
    "parent": "empty_v3_T1",
    "alternative_promotable_candidate_count": 0,
    "parameter_search_allowed": False,
    "automatic_stage3": False,
    "selection": {
        **OVERLAY_PROTOCOL_V4_2_SPEC["selection"],
        "roster": ("B0", "B0_emg", "B5", "empty_v3_T1", "V5_full"),
        "optional_matched_comparators": ("V4.2",),
        "alternative_promotable_candidate_count": 0,
    },
    "stage_mode": "stage_1b_12_2a",
    "stage_1b_designs": {
        "stage_1b_12_2a": {
            **OVERLAY_PROTOCOL_V4_2_SPEC["stage_1b_designs"]["stage_1b_12_2a"],
            "families": 12, "roots": 48,
        },
    },
    "downstream_roster": ("B0", "B0_emg", "B5", "V5_full"),
    "original_benchmark": {
        "eps_n": .050, "eps_r": .050, "historical_dev_criticality_status": "FAILED_N_BUDGET",
        "report_on_every_panel": True,
    },
    "prospective_operating_point": {
        "eps_n": .055, "eps_r": .050, "provenance": "DEV_INFORMED_PRE_HOLDOUT", "binding_for_v4_3": True,
    },
    "burden": {
        **OVERLAY_PROTOCOL_V4_2_SPEC["burden"],
        "eps_n": .055, "eps_r": .050, "original_eps_n": .050,
        "report_pass_50_and_pass_55": True, "report_full_horizon_burden": True,
    },
    "noncompletion": {"common_benign": "STOP_INVALID_PANEL", "candidate_benign": "STOP_NO_WINNER"},
    "final_panel": {
        "authority": "signed matrix adjudication of raw trajectories and producer attempts only",
        "evidence_integrity": "complete decisions through terminal snapshot, verified follower tracking, "
                              "contact profiles, resolved coupling and secondary harm follow-up",
        "invalid_evidence": "STOP_INVALID_PANEL",
        "nonbenign_regimes": ("E", "E_R", "T"),
        "observed_failure": "retain collision or registered timeout in the denominator with all observed harms",
        "registered_timeout": "observed through the final tick of prehistory plus 12 seconds",
        "zero_contact_timeout": "unsafe candidate, ineligible comparator, no rescue credit",
        "contact_rescue": "registered attribution and STRICT_CAUSAL chronology required even after timeout",
        "illegal_uncollided_reference": "STOP_INVALID_PANEL",
        "historical_all_arm_completion_sensitivity": True,
    },
    "dev_diagnostic": "rehearse final evidence integrity, observed failures, historical completion, "
                      "common primary exposure and native containment without granting certification",
}
OVERLAY_PROTOCOL_V4_3_DIGEST = canonical_digest(OVERLAY_PROTOCOL_V4_3_SPEC)


# The acquisition record and its admissible interpretations change together.
# Historical contracts and their digests remain independently replayable.
OVERLAY_PROTOCOL_V4_4_VERSION = "overlay-protocol-v4/4"
PRE_DIVERGENCE_PHYSX_TOLERANCE_V44 = MappingProxyType({
    "ego": MappingProxyType({"pos_m": 1e-4, "vel_mps": 1e-4, "rot_deg": 1e-4, "ang_vel_rps": 1e-3}),
    "non_ego": MappingProxyType({"pos_m": 1e-3, "vel_mps": 1e-3, "rot_deg": 1e-3, "ang_vel_rps": 5e-2}),
    "impulse": MappingProxyType({"rel": 1e-5, "abs": 1e-3}),
})
_IMPULSE_RULE_V44 = (
    "unsigned line-of-action canonicalization of each 3D normal_impulse and raw_impulses vector removes "
    "UE4 PhysX rigid-body pointer-order sign negation by making the first nonzero component positive and "
    "normalizing signed zero, preserving all three components, exact Euclidean magnitude, 3D line of action "
    "and relative signs"
)
OVERLAY_PROTOCOL_V4_4_SPEC = {
    **deepcopy(OVERLAY_PROTOCOL_V4_3_SPEC),
    "version": OVERLAY_PROTOCOL_V4_4_VERSION,
    "predecessor_digest": OVERLAY_PROTOCOL_V4_3_DIGEST,
    "registration": "overlay-registration-v4/4",
    "adjudicator_version": "overlay-adjudicator-v4/4",
    "prospective_operating_point": {
        "eps_n": .055, "eps_r": .050, "provenance": "DEV_INFORMED_PRE_HOLDOUT", "binding_for_v4_4": True,
    },
    "edges": (*OVERLAY_PROTOCOL_V4_3_SPEC["edges"], "IMPACT_INTERVAL_AMBIGUITY"),
    "chronology": "relative applied frame f = selection tick + FIFO delay + 1",
    "harm": "episode-local joint containment over the complete evidence horizon",
    "attempts": "retain every START, checkpoint and FINISH, first complete equivalent PASS only",
    "dev_diagnostic": "both signed compatibility rehearsals bind registration",
    "certification": {**OVERLAY_PROTOCOL_V4_3_SPEC["certification"], "max_exposure_harm": .25,
                      "exposure_gate": "factorized exposure-harm upper bound <= 0.25"},
    "legality_semantics": {
        "clock": "all applied poses relative to observation start, ego and scene contacts separate",
        "footprint": "v4/3 oriented box at nearest 3D lane sample, historical 0.10 m tolerance",
        "full_required": "N, R and every collision-free trajectory",
        "invalid": "missing or inconsistent pose, contact or signed excess chronology",
        "binding": "first illegal frame before or at first ego contact",
        "post_contact_only": "strictly later with nonempty pre-contact tolerated excess <= 0 m "
                             "(raw <= 0.10 m), retain raw maxima before and after contact",
        "departure_veto": "applied difference before candidate exit and any of legal emergency, earlier exit, "
                          "post-contact raw excess greater by more than 1e-6 m, or incremental harm",
        "sensitivity": "report all historical full-horizon departures",
    },
    "joint_harm_containment": {
        "witness": "signed exact role-normalized scenario, FIFO, applied controls, gear, states, "
                   "ego and scene callbacks, terminal clocks, legality and uncensored follow-up",
        "physical_evidence": "all non-ego roles instrumented, three finite normal_impulse components per ego "
                             "and scene callback including each raw_impulses entry, role-aligned poses, "
                             "linear and angular velocities, box parameters and complete typed actor commands, "
                             + _IMPULSE_RULE_V44,
        "actor_commands": {
            "vehicle": "normalized float throttle, brake, steer, boolean hand_brake, reverse, manual_gear_shift, "
                       "integer gear",
            "pedestrian": "finite float speed, three finite float direction components, boolean jump",
        },
        "scope": "physical identity of emergency and candidate eliminates only duplicated harm uncertainty",
        "lower": "uncensored strict native to emergency atoms, or secondary_role and earlier_secondary "
                 "strictly after a verified common-primary FIFO policy effect",
        "unresolved": "unverified candidate edge, disputed inherited atom or censored relevant follow-up",
        "aggregate": "union episode excesses, unresolved before violated before contained",
    },
    "applied_contact_boundary": {
        "prefix": "exact actor roles, missing_actor_ids, actor commands, extent, box_offset, IPC observations, "
                  "u_applied, gear and canonical contacts before the applied effect",
        "pre_divergence_physx_tolerance": {
            role: dict(limits) for role, limits in PRE_DIVERGENCE_PHYSX_TOLERANCE_V44.items()},
        "tolerance_scope": "causal edges only, per component before f (entire matched horizon if no f), "
                           "angles modulo 360 degrees, canonical 3D impulse vectors within registered float32 ULP "
                           "tolerance (exact ticks, channels, roles and multiplicities), exact states and callbacks "
                           "for identity, clipping and recovery",
        "shared_primary": {"f<c": "STRICT_CAUSAL", "f=c": "IMPACT_INTERVAL_AMBIGUITY",
                           "f>c": "COMMON_PRIMARY_ONLY"},
        "non_strict": "no rescue, retention or exposure credit, preserve independent strict comparisons",
        "ineffective_selection": "verified symmetric clipping and identical physical tapes imply no divergence",
        "unexplained": "UNRESOLVED",
    },
    "attempt_recovery_policy": {
        "schema": "attempt-manifest-v4/4", "max_infra_retries_per_cell": 2, "checkpoint_interval": 20,
        "max_startup_discards_per_cell": 8,
        "max_pre_divergence_physx_retries_per_cell": 16,
        "checkpoint": "drain all sensors before tick 0, seal at 0, each interval, each contact tick and final tick, "
                      "bind both drained watermarks and checkpoint_chain_digest in FINISH, "
                      "a callback behind a sealed watermark forces an invalid FINISH",
        "startup": "STARTUP_BEFORE_EXPOSURE only with zero ticks, no contacts and no uncertain RPC effect, "
                   "matching startup_discard_reason and raw error in row, FINISH and attempt inventory",
        "startup_discard_reasons": ("physx_t0_mismatch", "actor_floor_drop", "carla_infra_startup_failure"),
        "pre_divergence_physx_bistability": (
            "PRE_DIVERGENCE_PHYSX_BISTABILITY_ZERO_CONTACT permits a symmetric discard only with zero contacts "
            "and no uncertain RPC effect, bit-identical observations and selected and applied controls through "
            "t-1 against an already frozen PASS reference, and a differing observation at t > 0. Retain the "
            "complete START, checkpoints and FINISH with reference UID, arm, tick and error. Independently "
            "verify raw traces and inventory. Neither discard class consumes the infrastructure retry budget."
        ),
        "server_confirmed_rpc_timeout": (
            "After a drive timeout, read-only world.get_snapshot() must confirm prev_frame (not applied) or "
            "prev_frame + 1 (applied with complete actor snapshot and worker feedback). Drain callbacks "
            "before re-raising into symmetric INFRA_TIMEOUT_* physical and contact prefix recovery. A dead "
            "server, unexpected frame or incomplete confirmation remains UNOBSERVED_FINAL_RPC_EFFECT."
        ),
        "calibration": "separate durable calibration UID and timestamp per setup, at most three attempts",
        "recoverable": ("INFRA_TIMEOUT_ZERO_CONTACT", "INFRA_TIMEOUT_CONTACT_BEARING"),
        "prefix": "exact typed actor and applied commands, role-aligned states and all individual "
                  "three-component role-frame callback impulses, " + _IMPULSE_RULE_V44,
        "fail_closed": ("CONTROLLER_OR_MODEL_EXCEPTION", "MISSING_OR_ORPHAN_ATTEMPT",
                        "UNOBSERVED_FINAL_RPC_EFFECT"),
    },
    "post_contact_observation": {
        "task": "latch outcome and burden at first registered terminal tick A",
        "evidence": "live ego callback drain at A, same closed loop through max(A, c + 40), reconcile at close",
        "followup_applied_frames": 40, "censoring": "any censored mandatory arm invalidates every prospective stage",
    },
    "dev_registration_readiness": {
        "panels": ("dev_criticality", "discover", "dev_stress"),
        "required": "signed qualification, both compatibility gates, valid attempts, matched execution and policies",
        "zero": ("unresolved_binding_edges", "incremental_harm_atoms", "extra_native_harm_atoms", "LostT1"),
        "exposure": "coupling failure family one-sided 95% upper bound <= 0.25 and zero observed incremental harm",
        "geometry_manifest_sha256": "0f6190f64a06bd6f5682ecc5fc9b83ae33d7f52977e7fa22ebd8978db4c5979f",
        "geometry_commitment_sha256": "6d0fd561465daa39d690a226f2b85524641f975af5fa6e2732f2fe7db98b7291",
    },
}
OVERLAY_PROTOCOL_V4_4_DIGEST = canonical_digest(OVERLAY_PROTOCOL_V4_4_SPEC)


def evaluate_inherited_harm_containment_v4(
    *, h_upper_candidate: frozenset, h_lower_reference: frozenset,
    incremental_harm_verified: bool, secondary_uncertainty_can_flip: bool,
) -> dict:
    """Never use uncertain reference harm to excuse an observed candidate harm."""
    extra = h_upper_candidate - h_lower_reference
    if incremental_harm_verified is not True or secondary_uncertainty_can_flip is not False:
        status = "UNRESOLVED"
    else:
        status = "VIOLATED" if extra else "CONTAINED"
    return dict(status=status, extra_atoms=extra)


def _rescue_endpoint_v4(arm):
    """Return the observed onset and eligibility separately from the safety label."""
    profile = arm.get("contact_profile")
    if isinstance(profile, Mapping):
        profile = ContactProfile.from_dict(profile)
    tick = profile.first_tick if profile is not None else arm.get("first_contact_tick")
    if tick is not None and (type(tick) is not int or tick < 0 or arm["safe"]):
        raise ValueError("invalid rescue contact clock")
    timeout = arm.get("zero_contact_timeout", tick is None and arm.get("timeout") is True)
    if type(timeout) is not bool or timeout and tick is not None:
        raise ValueError("invalid zero-contact timeout")
    eligible = (not arm["safe"] and tick is not None and not timeout
                and arm.get("rescue_eligible", True) is True)
    return tick, timeout, eligible


def _edge_exclusion_v4(raw, tick):
    from .receipts import DirectEdgeEvidenceV4
    if raw is None:
        return "missing_direct_edge"
    if isinstance(raw, Mapping):
        raw = DirectEdgeEvidenceV4.from_dict(raw)
    if type(raw) is not DirectEdgeEvidenceV4:
        raise ValueError("expected v4 direct edge evidence")
    outcome = raw.coupling
    if tick is not None and (outcome.first_divergence_applied_frame is not None
                             and outcome.first_divergence_applied_frame > tick
                             or raw.first_mismatch_tick is not None and raw.first_mismatch_tick >= tick):
        return "post_contact_divergence"
    if raw.classification != "STRICT_CAUSAL":
        return "non_strict_coupling"
    if raw.rescue_credit_allowed is not True or not outcome.precedes_contact(tick):
        return "rescue_credit_disallowed"
    if raw.strict_receipt["ref_first_contact_tick"] != tick:
        return "reference_contact_mismatch"
    return None


def classify_family_rescue_decomposition_v4(episodes, *, parent_arm, candidate_arm, m_arm="B0_emg") -> dict:
    """Decompose one regime's ledger without joining wins across episodes.

    Accept an episode-ID mapping or rows carrying episode_id. Each row has a
    family_uid, arms keyed by policy, and edges named as in the panel reader.
    An excluded episode stays in the audit even if a sibling qualifies.
    """
    if len({parent_arm, candidate_arm, m_arm}) != 3:
        raise ValueError("expected three distinct arm identities")
    improved, restored, verified, headroom = set(), set(), set(), set()
    details, exclusions = {}, {}
    rows = episodes.items() if isinstance(episodes, Mapping) else ((r["episode_id"], r) for r in episodes)
    for episode, row in rows:
        family, arms, edges = row["family_uid"], row["arms"], row.get("edges", {})
        if (any(type(k) is not str or not k.strip() for k in (family, episode))
                or episode in details or row.get("episode_id", episode) != episode):
            raise ValueError("missing or duplicate rescue episode identity")
        p, v, m = (arms[name] for name in (parent_arm, candidate_arm, m_arm))
        if any(type(a["safe"]) is not bool for a in (p, v, m)):
            raise ValueError("expected explicit Boolean arm safety")
        p_tick, p_timeout, p_eligible = _rescue_endpoint_v4(p)
        m_tick, m_timeout, m_eligible = _rescue_endpoint_v4(m)
        _rescue_endpoint_v4(v)
        if p_eligible:
            headroom.add(family)
        improvement = v["safe"] and not p["safe"]
        restoration = improvement and m["safe"]
        reasons, by_edge = [], {}
        if improvement:
            improved.add(family)
            if restoration:
                restored.add(family)
                reasons.append("m_already_safe_restoration_only")
            if not p_eligible:
                reasons.append("parent_zero_contact_timeout" if p_timeout else "parent_ineligible_contact")
            if not m["safe"] and not m_eligible:
                reasons.append("m_zero_contact_timeout" if m_timeout else "m_ineligible_contact")
            if not restoration:
                for name, tick in (("parent_to_candidate", p_tick), ("emergency_to_candidate", m_tick)):
                    # A zero-contact failure has no causal clock to compare.
                    reason = _edge_exclusion_v4(edges.get(name), tick) if tick is not None else None
                    if reason:
                        by_edge[name] = reason
                        if reason not in reasons:
                            reasons.append(reason)
            if reasons:
                exclusions[episode] = reasons
            else:
                verified.add(family)
        details[episode] = dict(family_uid=family, Y_V=v["safe"], Y_P=p["safe"], Y_M=m["safe"],
                                parent_improvement=improvement, restored_emergency_safe=restoration,
                                verified_dual_reference_rescue=improvement and not reasons,
                                exclusion_reasons=reasons, edge_exclusions=by_edge)
    return dict(parent_improvement_families=sorted(improved),
                restored_emergency_safe_families=sorted(restored),
                verified_dual_reference_rescue_families=sorted(verified),
                parent_headroom_families=sorted(headroom),
                episode_details=details, set_difference_exclusions=exclusions)
