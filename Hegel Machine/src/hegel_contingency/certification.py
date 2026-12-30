"""Offline paired confirmation of a frozen policy on independent root families.

Inference assumes identically sampled independent families. Within a regime,
each root has equal mass and splits it uniformly over its paired trials. The
exposure estimand is any harm in a whole confirmation family, counting a
shared root only once across regimes.
Use a representative panel for population claims, never mix in stress samples.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from math import expm1, fsum, isclose, log, log1p, sqrt
from statistics import stdev
from typing import TYPE_CHECKING

from .canonical import canonical_digest
from .contact_adjudication import HarmAtom, deserialize_harm_atoms, serialize_harm_atoms
from .contracts import _digest
from .dev_criticality_v1 import MECHANISMS, STRATA
from .receipts import DirectEdgeEvidenceV4, EpisodeCouplingOutcome, verified_rescue
from .seal import PARTS, PolicySeal

if TYPE_CHECKING:
    from .tree_promotion import RetentionReport


REGIMES = ("E", "N", "R", "E_R", "T")
# The first allocation spends .005 in each regime and .025 on E superiority.
# Exposure is reported separately in both designs.
JOINT_95_CERT_ALLOCATION = dict(harm_confidence=.995, efficacy_confidence=.975,
                                exposure_confidence=.95)
SEPARATE_99_95_CERT_ALLOCATION = dict(harm_confidence=.99, efficacy_confidence=.95,
                                      exposure_confidence=.95)


def _counts(k: int, n: int) -> None:
    if type(k) is not int or type(n) is not int or not 0 <= k <= n:
        raise ValueError("expected integer counts 0 <= k <= n")


def _alpha(confidence: float) -> float:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between zero and one")
    return 1 - confidence


def _cdf_exceeds(k: int, n: int, p: float, confidence: float, alpha: float) -> bool:
    """Compare the binomial CDF to alpha without factorials or tiny p**n.

    Set mass at the mode to one, sum both tails by ratios of adjacent
    probabilities, then cancel the common normalization. The total omitted
    mass is negligible relative to the smaller of the two tails.
    """
    mode = min(n, int((n + 1) * p))
    cutoff = min(confidence, alpha) * 1e-24
    mass = [0., 0.]  # index 0 for X <= k, index 1 for X > k
    mass[mode > k] = 1.
    term = 1.
    for i in range(mode, 0, -1):
        term *= (i * (1 - p)) / ((n - i + 1) * p)
        if term * n <= cutoff:
            break
        mass[i - 1 > k] += term
    term = 1.
    for i in range(mode, n):
        term *= ((n - i) * p) / ((i + 1) * (1 - p))
        if term * n <= cutoff:
            break
        mass[i + 1 > k] += term
    return mass[0] * confidence > mass[1] * alpha


def _upper(k: int, n: int, confidence: float, alpha: float) -> float:
    # Keep both probabilities to avoid losing a small tail to 1 - (1 - x).
    if k == n:
        return 1.
    if k == 0:
        return -expm1((log(alpha) if alpha < .5 else log1p(-confidence)) / n)
    lo, hi = 0., 1.
    for _ in range(60):
        p = (lo + hi) / 2
        if p == lo or p == hi:
            break
        if _cdf_exceeds(k, n, p, confidence, alpha):
            lo = p
        else:
            hi = p
    return hi


def clopper_pearson_upper(k: int, n: int, confidence: float = .95) -> float:
    """One-sided exact binomial upper limit. Empty samples yield one."""
    _counts(k, n)
    return _upper(k, n, confidence, _alpha(confidence))


def clopper_pearson_lower(k: int, n: int, confidence: float = .95) -> float:
    """One-sided lower limit by exchanging successes and failures."""
    _counts(k, n)
    return 1 - _upper(n - k, n, confidence, _alpha(confidence))


@dataclass(frozen=True, slots=True)
class ExposureBoundResult:
    n_total: int
    n_coupled_exposed: int
    n_exposed_harm: int
    n_coupling_failures: int
    joint_confidence: float
    term_confidence: float
    ucb_A: float
    ucb_H_given_A: float
    ucb_coupling_failure: float
    ucb_harm: float
    conditional_harm_unknown: bool


def exposure_factorized_harm_bound(
    n_total: int, n_coupled_exposed: int, n_exposed_harm: int,
    n_coupling_failures: int, joint_confidence: float = .95,
    *, coupling_guaranteed_by_design: bool = False,
) -> ExposureBoundResult:
    """Bonferroni upper bound for coupled exposure plus failed coupling.

    A and failed coupling are disjoint subsets of the full denominator.
    The two-term case assumes coupling by design. Observing zero failures
    alone does not prove that assumption for a new population.
    """
    _counts(n_coupling_failures, n_total)
    if type(coupling_guaranteed_by_design) is not bool:
        raise ValueError("coupling_guaranteed_by_design must be a boolean")
    if coupling_guaranteed_by_design and n_coupling_failures:
        raise ValueError("observed coupling failure contradicts structural coupling guarantee")
    _counts(n_coupled_exposed, n_total - n_coupling_failures)
    _counts(n_exposed_harm, n_coupled_exposed)
    alpha = _alpha(joint_confidence) / (2 if coupling_guaranteed_by_design else 3)
    exposure = _upper(n_coupled_exposed, n_total, 1 - alpha, alpha)
    conditional = _upper(n_exposed_harm, n_coupled_exposed, 1 - alpha, alpha)
    failure = 0. if coupling_guaranteed_by_design else _upper(
        n_coupling_failures, n_total, 1 - alpha, alpha)
    return ExposureBoundResult(
        n_total, n_coupled_exposed, n_exposed_harm, n_coupling_failures,
        joint_confidence, 1 - alpha, exposure, conditional, failure,
        min(1., exposure * conditional + failure), n_coupled_exposed == 0,
    )


@dataclass(frozen=True, slots=True)
class PairedEpisodeOutcome:
    """Adjudicated full-horizon pair. A protected harm may occur even if both fail."""

    episode_id: str
    root_id: str
    regime: str
    parent_safe: bool
    candidate_safe: bool
    b5_rescued: bool
    coupling: EpisodeCouplingOutcome
    protected_harm: bool = False
    # The old native-only API did not record eligibility or causal clocks.
    # Missing evidence is distinguishable from an explicit eligible failure.
    rescue_eligible: bool | None = None
    ref_first_contact_tick: int | None = None

    def __post_init__(self):
        if (self.regime not in REGIMES or
                any(type(s) is not str or not s.strip() for s in (self.episode_id, self.root_id))):
            raise ValueError("expected a declared regime, episode and root")
        if (type(self.coupling) is not EpisodeCouplingOutcome or
                (self.rescue_eligible is not None and type(self.rescue_eligible) is not bool) or
                any(type(v) is not bool for v in (self.parent_safe, self.candidate_safe,
                    self.b5_rescued, self.protected_harm))):
            raise ValueError("explicit paired outcomes and applied-command audit required")
        if self.ref_first_contact_tick is not None and (
                type(self.ref_first_contact_tick) is not int or self.ref_first_contact_tick < 0):
            raise ValueError("invalid reference contact tick")
        if self.parent_safe and self.b5_rescued:
            raise ValueError("B5 rescue requires a parent failure")
        if (self.coupling.coupled_through_divergence and not self.coupling.diverged
                and (self.parent_safe != self.candidate_safe or self.protected_harm)):
            raise ValueError("changed outcome without divergence requires a coupling failure")

    @property
    def win(self) -> bool:
        return not self.parent_safe and self.candidate_safe

    @property
    def loss(self) -> bool:
        return self.parent_safe and not self.candidate_safe

    @property
    def harm(self) -> bool:
        return self.loss or self.protected_harm


@dataclass(frozen=True, slots=True)
class RegimeCertificationReport:
    regime: str
    n_episodes: int
    n_roots: int
    newly_protected: frozenset[str]
    newly_lost: frozenset[str]
    delta_m: float | None
    cluster_se: float | None
    delta_lower: float
    delta_upper: float
    protected_harm_count: int
    harmed_roots: int
    harm_ucb: float
    delta_limit: float
    candidate_rescues: int
    b5_rescues: int
    retained_b5_rescues: int

    @property
    def b5_rescue_retention(self) -> float | None:
        """Fraction of B5-rescued episodes also rescued by the verified candidate."""
        return self.retained_b5_rescues / self.b5_rescues if self.b5_rescues else None


@dataclass(frozen=True, slots=True)
class CertificationVerdict:
    approved: bool
    policy_digest: str
    failed_gates: tuple[str, ...]
    regime_reports: dict[str, RegimeCertificationReport]
    exposure_bound: ExposureBoundResult
    b5_retention: float


def _verified_win(pair: PairedEpisodeOutcome) -> bool:
    return verified_rescue(
        reference_safe=pair.parent_safe, candidate_safe=pair.candidate_safe,
        rescue_eligible=pair.rescue_eligible, protected_harm=pair.harm, coupling=pair.coupling,
        ref_first_contact_tick=pair.ref_first_contact_tick)


def _raw_rescue(pair: PairedEpisodeOutcome) -> bool:
    """Check a claimed transition before requiring its missing evidence."""
    return (pair.win and pair.rescue_eligible is not False and not pair.harm
            and _direct_coupled(pair.coupling) and pair.coupling.diverged)


def _missing_causal_clock(pair: PairedEpisodeOutcome) -> bool:
    return ((not pair.parent_safe and pair.rescue_eligible is not False
             and pair.ref_first_contact_tick is None)
            or (pair.coupling.diverged and pair.coupling.first_divergence_applied_frame is None))


def _late_divergence(pair: PairedEpisodeOutcome) -> bool:
    return (pair.win and pair.coupling.diverged and pair.ref_first_contact_tick is not None
            and not pair.coupling.precedes_contact(pair.ref_first_contact_tick))


def _valid_rescue_claim(pair: PairedEpisodeOutcome) -> bool:
    """Keep incomplete or late claims for a failed audit without counting them."""
    return _verified_win(pair) or (_raw_rescue(pair) and (
        _missing_causal_clock(pair) or _late_divergence(pair)))


def _report(regime: str, rows: list[PairedEpisodeOutcome], harm_confidence: float,
            efficacy_confidence: float, limit: float,
            native_rescues: Mapping[str, tuple[bool, bool]] | None) -> RegimeCertificationReport:
    wins = set()
    losses = frozenset(e.episode_id for e in rows if e.loss)
    candidate_count = b5_count = retained_b5_rescues = 0
    by_root = defaultdict(list)
    for e in rows:
        # Only the original native-only component API accepts historical
        # clockless receipts. Incremental panels always supply native_rescues.
        if (native_rescues is None and e.ref_first_contact_tick is None
                and e.coupling.first_divergence_applied_frame is None):
            verified_win = _raw_rescue(e)
        else:
            verified_win = _verified_win(e)
        if verified_win:
            wins.add(e.episode_id)
        # Superiority can be emergency-relative. Rescue retention always
        # uses the intersection on the native reference's episode IDs.
        b5, candidate = ((e.b5_rescued, verified_win) if native_rescues is None
                         else native_rescues[e.episode_id])
        candidate_count += candidate
        b5_count += b5
        retained_b5_rescues += b5 and candidate
        by_root[e.root_id].append(int(verified_win) - int(e.loss))
    changes = [sum(values) / len(values) for values in by_root.values()]
    n = len(changes)
    delta = fsum(changes) / n if n else None
    se = stdev(changes) / sqrt(n) if n > 1 else None
    # Each root mean lies in [-1, 1]. One-sided Hoeffding limits remain
    # conservative even when the observed cluster variance vanishes.
    lower, upper = -1., 1.
    if n:
        radius = sqrt(-2 * log1p(-efficacy_confidence) / n)
        lower, upper = max(-1., delta - radius), min(1., delta + radius)
    # Any harm in a family upper-bounds that family's fraction of losses.
    harmed = len({e.root_id for e in rows if e.harm})
    return RegimeCertificationReport(
        regime, len(rows), n, frozenset(wins), losses, delta, se, lower, upper,
        sum(e.harm for e in rows), harmed, clopper_pearson_upper(harmed, n, harm_confidence), limit,
        candidate_count, b5_count, retained_b5_rescues,
    )


def _direct_coupled(coupling: EpisodeCouplingOutcome) -> bool:
    """Reject historical F10 or diagnostic receipts even if coupled was serialized True."""
    expected = "applied_divergence" if coupling.diverged else "no_divergence"
    return bool(coupling.coupled_through_divergence and coupling.reason == expected)


def _exposure(rows: Collection[PairedEpisodeOutcome], confidence: float, *,
              coupling_guaranteed_by_design: bool) -> ExposureBoundResult:
    roots = {e.root_id for e in rows}
    failed = {e.root_id for e in rows if not _direct_coupled(e.coupling)}
    exposed = {e.root_id for e in rows if e.coupling.diverged} - failed
    harmed = {e.root_id for e in rows if e.harm}
    # Observed failures invalidate the design guarantee. Report the full
    # three-term bound alongside the rejection, even if a guarantee was claimed.
    if failed and coupling_guaranteed_by_design is True:
        coupling_guaranteed_by_design = False
    return exposure_factorized_harm_bound(
        len(roots), len(exposed), len(exposed & harmed), len(failed), confidence,
        coupling_guaranteed_by_design=coupling_guaranteed_by_design,
    )


def certify_composed_policy(
    seal: PolicySeal, episodes: Iterable[PairedEpisodeOutcome], *,
    delta_by_regime: Mapping[str, float], protected_regimes: Collection[str] = REGIMES,
    discovery_roots: Collection[str] = (), min_b5_retention: float = .70,
    confidence: float = .95, joint_confidence: float = .95,
    max_exposure_harm: float | None = None,
    coupling_guaranteed_by_design: bool = False,
    harm_confidence: float | None = None, efficacy_confidence: float | None = None,
    exposure_confidence: float | None = None,
) -> CertificationVerdict:
    """Evaluate five marginal regime gates and a joint exposure bound.

    Freeze loss limits before confirmation. The extreme regime must improve
    at the stated one-sided confidence. All regimes are protected by default.
    The default budget for any harm across a family is the union bound
    obtained by adding the regime budgets. A separate cap can be specified.
    Coupling uncertainty is included unless coupling is guaranteed by design.
    Rescue retention counts B5 rescues replicated on the same episodes.
    Check it in each regime with a B5 reference and over the complete panel.
    Only verified, harm-free wins count for superiority and rescue credit.
    Harm and efficacy default to confidence. Exposure defaults to joint_confidence.
    """
    if type(seal) is not PolicySeal:
        raise TypeError("confirmation requires a complete policy seal")
    return _certify(
        seal.digest(), episodes, delta_by_regime=delta_by_regime, protected_regimes=protected_regimes,
        discovery_roots=discovery_roots, min_b5_retention=min_b5_retention,
        harm_confidence=confidence if harm_confidence is None else harm_confidence,
        efficacy_confidence=confidence if efficacy_confidence is None else efficacy_confidence,
        exposure_confidence=joint_confidence if exposure_confidence is None else exposure_confidence,
        max_exposure_harm=max_exposure_harm, coupling_guaranteed_by_design=coupling_guaranteed_by_design,
    )


def _certify(
    policy_digest: str, episodes: Iterable[PairedEpisodeOutcome], *,
    delta_by_regime: Mapping[str, float], protected_regimes: Collection[str],
    discovery_roots: Collection[str], min_b5_retention: float,
    harm_confidence: float, efficacy_confidence: float, exposure_confidence: float,
    max_exposure_harm: float | None, coupling_guaranteed_by_design: bool,
    native_rescues: Mapping[str, tuple[bool, bool]] | None = None,
    exposure_failure_bound_v44: bool = False,
) -> CertificationVerdict:
    _digest(policy_digest)
    for confidence in (harm_confidence, efficacy_confidence, exposure_confidence):
        _alpha(confidence)
    protected = set(protected_regimes)
    if (set(delta_by_regime) != set(REGIMES) or not protected.issubset(REGIMES)
            or any(not 0 <= v <= 1 for v in delta_by_regime.values())
            or not .70 <= min_b5_retention <= 1
            or (max_exposure_harm is not None and not 0 <= max_exposure_harm <= 1)):
        raise ValueError("invalid regime or release threshold")
    rows = tuple(episodes)
    if len({e.episode_id for e in rows}) != len(rows):
        raise ValueError("duplicate paired episode")
    if (isinstance(discovery_roots, str)
            or set(discovery_roots).intersection(e.root_id for e in rows)):
        raise ValueError("confirmation and discovery roots must be disjoint")
    failed, reports = [], {}
    for r in REGIMES:
        subset = [e for e in rows if e.regime == r]
        report = reports[r] = _report(r, subset, harm_confidence, efficacy_confidence,
                                      delta_by_regime[r], native_rescues)
        if not subset:
            failed.append(f"{r}:missing")
            continue
        if r == "E" and report.delta_lower <= 0:
            failed.append("E:superiority")
        if r in protected and report.protected_harm_count:
            failed.append(f"{r}:observed_harm")
        if report.harm_ucb > report.delta_limit:
            failed.append(f"{r}:harm_ucb")
        ratio = report.b5_rescue_retention
        # Incremental overlays use the centralized ID-based retention contract.
        if native_rescues is None and ratio is not None and ratio < min_b5_retention:
            failed.append(f"{r}:b5_retention")

    exposure = _exposure(rows, exposure_confidence,
                         coupling_guaranteed_by_design=coupling_guaranteed_by_design)
    if exposure.conditional_harm_unknown:
        failed.append("no_coupled_exposure")
    if max_exposure_harm is None:
        max_exposure_harm = min(1., fsum(delta_by_regime.values()))
    # The /4 exposure gate uses the exact family failure count. Preserve
    # the historical factorized estimate alongside it as a sensitivity.
    upper = (clopper_pearson_upper(exposure.n_coupling_failures, exposure.n_total, exposure_confidence)
             if exposure_failure_bound_v44 else exposure.ucb_harm)
    if upper > max_exposure_harm:
        failed.append("exposure_harm_ucb")
    b5 = sum(report.b5_rescues for report in reports.values())
    retained = sum(report.retained_b5_rescues for report in reports.values())
    retention = retained / b5 if b5 else 0.
    if native_rescues is None:
        if not b5:
            failed.append("no_b5_rescues")
        elif retention < min_b5_retention:
            failed.append("b5_retention")
    if exposure.n_coupling_failures and not exposure_failure_bound_v44:
        failed.append("uncoupled_pairs")
    return CertificationVerdict(not failed, policy_digest, tuple(failed), reports, exposure, retention)


@dataclass(frozen=True, slots=True)
class DualReferenceEpisodeOutcome:
    """Direct applied-command receipts for one frozen candidate.

    The B5 pair's b5_rescued flag records eligibility of the native failure.
    It earns denominator credit only with a verified native-to-B5 rescue.
    Integrated certification also requires the native-to-emergency edge.
    """

    native_pair: PairedEpisodeOutcome
    emergency_pair: PairedEpisodeOutcome
    b5_native_pair: PairedEpisodeOutcome
    candidate_native_rescue: bool
    incremental_harm_atoms: frozenset[HarmAtom]
    native_harm_atoms: frozenset[HarmAtom]
    m_native_harm_atoms: frozenset[HarmAtom]
    family_uid: str
    policy_seal_digest: str
    emergency_native_pair: PairedEpisodeOutcome | None = None
    emergency_native_rescue: bool | None = None
    assignment_identity: tuple | None = None
    late_divergence_comparison: bool = field(init=False)

    def __post_init__(self):
        _digest(self.policy_seal_digest)
        pairs = self.native_pair, self.emergency_pair, self.b5_native_pair
        edge = self.emergency_native_pair
        if edge is not None:
            pairs += (edge,)
        if (type(self.family_uid) is not str or not self.family_uid.strip()
                or any(type(p) is not PairedEpisodeOutcome for p in pairs)
                or len({(p.episode_id, p.root_id, p.regime) for p in pairs}) != 1
                or self.native_pair.parent_safe != self.b5_native_pair.parent_safe
                or self.native_pair.candidate_safe != self.emergency_pair.candidate_safe):
            raise ValueError("inconsistent dual-reference episode")
        # Check every raw win, including edges that would otherwise disappear
        # from the B5 denominator or the emergency preservation obligation.
        object.__setattr__(self, "late_divergence_comparison", any(_late_divergence(p) for p in pairs))
        base, b5 = self.native_pair, self.b5_native_pair
        if any(p.rescue_eligible != base.rescue_eligible or p.ref_first_contact_tick != base.ref_first_contact_tick
               for p in (b5, edge) if p is not None):
            raise ValueError("inconsistent native reference eligibility or contact tick")
        if (b5.b5_rescued and not _valid_rescue_claim(b5)
                or base.regime in ("E", "E_R") and _verified_win(b5) and not b5.b5_rescued):
            raise ValueError("inconsistent b5_rescued flag")
        if self.assignment_identity is not None and (
                type(self.assignment_identity) is not tuple or len(self.assignment_identity) != 8):
            raise ValueError("expected eight certification assignment fields")
        if self.emergency_native_rescue is not None and type(self.emergency_native_rescue) is not bool:
            raise ValueError("expected a Boolean emergency native rescue")
        if edge is not None:
            if (edge.parent_safe != self.native_pair.parent_safe
                    or edge.candidate_safe != self.emergency_pair.parent_safe):
                raise ValueError("inconsistent native-to-emergency safety")
            rescue = _verified_win(edge)
            if (self.emergency_native_rescue is not None and self.emergency_native_rescue != rescue
                    and not (_late_divergence(edge) and _raw_rescue(edge))):
                raise ValueError("inconsistent native-to-emergency rescue")
            object.__setattr__(self, "emergency_native_rescue", rescue)
        # Historical post-emergency reconciliations could set coupled=True.
        # Only the two direct outcomes of the applied-command audit qualify.
        for pair in pairs:
            if pair.coupling.coupled_through_divergence and not _direct_coupled(pair.coupling):
                raise ValueError("expected direct applied-command coupling")
        key = self.native_pair.episode_id, self.family_uid, self.native_pair.regime
        for atoms in (self.incremental_harm_atoms, self.native_harm_atoms, self.m_native_harm_atoms):
            if type(atoms) is not frozenset or any(
                    type(a) is not HarmAtom or (a.episode_id, a.family_uid, a.regime) != key for a in atoms):
                raise ValueError("expected immutable harm atoms bound to this family and episode")
        if (type(self.candidate_native_rescue) is not bool or self.candidate_native_rescue
                and (not _valid_rescue_claim(base) or self.native_harm_atoms)):
            raise ValueError("native rescue requires a verified harm-free native win")


@dataclass(frozen=True, slots=True)
class IncrementalOverlayCertificationVerdict(CertificationVerdict):
    incremental_harm_atoms: frozenset[HarmAtom]
    native_harm_atoms: frozenset[HarmAtom]
    m_native_harm_atoms: frozenset[HarmAtom]
    design_proof_token: str | None
    retention_report: RetentionReport | None = None
    retention_contract: str = "option_b"
    harm_confidence: float = .995
    efficacy_confidence: float = .975
    exposure_confidence: float = .95
    coupling_guaranteed_by_design: bool = False
    max_exposure_harm: float = .25
    protocol_digest: str | None = None
    assignment_digest: str | None = None
    assignment_map_digest: str | None = None
    assignment_map_verified: bool = False
    four_edges_verified: bool = False
    causal_clocks_verified: bool = False

    @property
    def extra_native_harm_atoms(self) -> frozenset[HarmAtom]:
        return self.native_harm_atoms - self.m_native_harm_atoms

    def to_dict(self) -> dict:
        return serialize_cert_verdict(self)

    def validate_statistics(self, *, expected_assignment_map_digest: str | None = None,
                            expected_assignment_map: Mapping[str, tuple] | None = None) -> None:
        """Rebuild statistics and gates from the evidence at each trust boundary."""
        from .tree_promotion import OVERLAY_PROTOCOL_V2_DIGEST, RetentionReport

        _digest(self.policy_digest)
        if (self.protocol_digest != OVERLAY_PROTOCOL_V2_DIGEST
                or self.retention_contract not in ("option_a", "option_b")
                or type(self.failed_gates) is not tuple or len(set(self.failed_gates)) != len(self.failed_gates)
                or self.approved is not (self.failed_gates == ())
                or any(type(flag) is not bool for flag in (
                    self.assignment_map_verified, self.four_edges_verified, self.causal_clocks_verified,
                    self.coupling_guaranteed_by_design))):
            raise ValueError("inconsistent certification attestations")
        if self.assignment_map_verified:
            _digest(self.assignment_map_digest)
        if (self.assignment_map_verified != (self.assignment_map_digest is not None)
                or self.assignment_digest != self.assignment_map_digest
                or expected_assignment_map_digest is not None
                and self.assignment_map_digest != expected_assignment_map_digest):
            raise ValueError("certification assignment digest mismatch")
        assignments = None
        if expected_assignment_map is not None:
            assignments = _checked_assignments(expected_assignment_map)
            if canonical_digest(assignments) != self.assignment_map_digest:
                raise ValueError("certification assignment digest mismatch")
        if self.coupling_guaranteed_by_design and (
                type(self.design_proof_token) is not str or not self.design_proof_token.strip()):
            raise ValueError("structural coupling requires a design proof token")
        for confidence in (self.harm_confidence, self.efficacy_confidence, self.exposure_confidence):
            _alpha(confidence)
        if (type(self.regime_reports) is not dict or set(self.regime_reports) != set(REGIMES)
                or type(self.retention_report) is not RetentionReport
                or type(self.exposure_bound) is not ExposureBoundResult
                or any(type(atoms) is not frozenset or any(type(a) is not HarmAtom for a in atoms)
                       for atoms in (self.incremental_harm_atoms, self.native_harm_atoms, self.m_native_harm_atoms))
                or type(self.max_exposure_harm) not in (float, int) or not 0 <= self.max_exposure_harm <= 1):
            raise ValueError("invalid incremental certification reports")
        retention = RetentionReport.from_dict(self.retention_report.to_dict())
        if not _same_stat(self.b5_retention, retention.pooled_ratio or 0.):
            raise ValueError("inconsistent pooled B5 retention")
        failed = set(retention.failed_gates if self.retention_contract == "option_b"
                     else retention.strict_A_failed_gates)
        exposure = self.exposure_bound
        if self.assignment_map_verified and exposure.n_total != _COHORT_FAMILIES:
            raise ValueError("incomplete certification exposure cohort")
        expected = exposure_factorized_harm_bound(
            exposure.n_total, exposure.n_coupled_exposed, exposure.n_exposed_harm, exposure.n_coupling_failures,
            self.exposure_confidence, coupling_guaranteed_by_design=self.coupling_guaranteed_by_design)
        if (self.four_edges_verified and expected.n_coupling_failures
                or any(not _same_stat(getattr(exposure, name), value) for name, value in asdict(expected).items())):
            raise ValueError("inconsistent certification exposure bound")
        if expected.conditional_harm_unknown:
            failed.add("no_coupled_exposure")
        if expected.ucb_harm > self.max_exposure_harm:
            failed.add("exposure_harm_ucb")
        if expected.n_coupling_failures or self.assignment_map_verified and not self.four_edges_verified:
            failed.add("uncoupled_pairs")
        if self.extra_native_harm_atoms:
            failed.add("native_harm_containment")
        causal_failures = {"missing_causal_clock", "missing_rescue_eligibility",
                           "late_divergence_comparison"}.intersection(self.failed_gates)
        if "late_divergence_comparison" in causal_failures:
            if self.four_edges_verified:
                raise ValueError("late divergence contradicts direct edge verification")
            failed.add("uncoupled_pairs")
        if self.causal_clocks_verified == bool(causal_failures):
            raise ValueError("inconsistent causal clock attestation")
        failed.update(causal_failures)
        # Legacy component verdicts may use root/regime throughout. Registered
        # assignments always include the exogenous timing segment.
        id_width = 3 if self.assignment_map_verified else None
        winning_families = set()
        for regime, report in self.regime_reports.items():
            if type(report) is not RegimeCertificationReport or report.regime != regime:
                raise ValueError("inconsistent certification regime")
            if self.assignment_map_verified and (report.n_roots != _COHORT_FAMILIES
                    or report.n_episodes != _COHORT_FAMILIES * len(MECHANISMS)):
                raise ValueError("incomplete certification cohort")
            _validate_regime(report, self.harm_confidence, self.efficacy_confidence, retention)
            id_width = _validate_episode_ids(report, id_width, retention, assignments)
            if self.assignment_map_verified:
                winning_families.update(_validate_family_changes(report, assignments))
            if report.n_roots > exposure.n_total:
                raise ValueError("inconsistent certification family count")
            if report.n_roots < exposure.n_total:
                failed.add("panel_incomplete")
            if not report.n_episodes:
                failed.add(f"{regime}:missing")
                continue
            # A coupled family can account for at most one win per mechanism.
            per_family = report.n_episodes // report.n_roots
            if len(report.newly_protected) > exposure.n_coupled_exposed * per_family:
                raise ValueError("too few coupled exposed families for verified wins")
            if regime == "E" and report.delta_lower <= 0:
                failed.add("E:superiority")
            if report.protected_harm_count:
                failed.add(f"{regime}:observed_harm")
            if report.harm_ucb > report.delta_limit:
                failed.add(f"{regime}:harm_ucb")
        if len(winning_families) > exposure.n_coupled_exposed:
            raise ValueError("too few coupled exposed families for verified wins")
        if exposure.n_exposed_harm > sum(r.harmed_roots for r in self.regime_reports.values()):
            raise ValueError("exposed harms exceed observed harmed families")
        # These vetoes also depend on raw edges or family counts that the
        # legacy component summaries do not contain.
        raw_vetoes = {"missing_native_harm_atoms"}
        if not self.assignment_map_verified:
            raw_vetoes.update({"uncoupled_pairs", "panel_incomplete", "family_assignment"})
        if not failed <= set(self.failed_gates) <= failed | raw_vetoes:
            raise ValueError("inconsistent certification gates")

    @classmethod
    def from_dict(cls, data: Mapping, *, expected_assignment_map_digest: str | None = None,
                  expected_assignment_map: Mapping[str, tuple] | None = None
                  ) -> IncrementalOverlayCertificationVerdict:
        """Restore typed immutable sets and verify all derived JSON fields."""
        from .tree_promotion import RetentionReport

        try:
            fields = dict(data)
            fields.pop("extra_native_harm_atoms")  # Recomputed and checked below.
            for name in _ATOM_FIELDS:
                fields[name] = deserialize_harm_atoms(fields[name])
            fields["failed_gates"] = tuple(fields["failed_gates"])
            fields["exposure_bound"] = ExposureBoundResult(**fields["exposure_bound"])
            if fields["retention_report"] is not None:
                fields["retention_report"] = RetentionReport.from_dict(fields["retention_report"])
            reports = {}
            for regime, report in fields["regime_reports"].items():
                reports[regime] = RegimeCertificationReport(**dict(
                    report, newly_protected=frozenset(report["newly_protected"]),
                    newly_lost=frozenset(report["newly_lost"])))
            fields["regime_reports"] = reports
            verdict = cls(**fields)
            verdict.validate_statistics(expected_assignment_map_digest=expected_assignment_map_digest,
                                        expected_assignment_map=expected_assignment_map)
            if canonical_digest(verdict.to_dict()) != canonical_digest(data):
                raise ValueError("noncanonical incremental verdict")
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("invalid incremental certification verdict") from exc
        return verdict


_ATOM_FIELDS = ("incremental_harm_atoms", "native_harm_atoms", "m_native_harm_atoms")


def _same_stat(actual, expected) -> bool:
    if type(expected) is float:
        return type(actual) in (int, float) and isclose(actual, expected, rel_tol=0., abs_tol=1e-12)
    return type(actual) is type(expected) and actual == expected


def _validate_episode_ids(report, width, retention, assignments):
    """One schema per verdict and at most one outcome per root within a regime."""
    roots = set()
    ids = report.newly_protected | report.newly_lost | retention.episode_ids(report.regime)
    for key in ids:
        parts = key.split("/") if type(key) is str else ()
        if (len(parts) not in (2, 3) or width is not None and len(parts) != width
                or parts[1] != report.regime or len(parts) == 3 and parts[2] != "exogenous"):
            raise ValueError("inconsistent certification episode schema")
        width = len(parts)
        root = parts[0]
        if (not root.strip() or root in roots
                or report.n_episodes == len(_COHORT_ROOTS) and root not in _COHORT_ROOTS):
            raise ValueError("invalid or duplicate certification root")
        roots.add(root)
        if assignments is not None and (key not in assignments or assignments[key][4] != report.regime):
            raise ValueError("unassigned certification episode")
    return width


def _validate_family_changes(report, assignments):
    """Replay the registered equal-weight family means, including unchanged families."""
    def family(key):
        if assignments is not None:
            return assignments[key][0]
        # The cohort adapter assigns consecutive mechanism roots to each slot.
        return int(key.partition("/")[0]) // len(MECHANISMS)

    net = Counter(family(key) for key in report.newly_protected)
    winners = set(net)
    net.subtract(family(key) for key in report.newly_lost)
    changes = [value / len(MECHANISMS) for value in net.values()]
    changes.extend([0.] * (report.n_roots - len(net)))
    if not _same_stat(report.cluster_se, stdev(changes) / sqrt(report.n_roots)):
        raise ValueError("inconsistent certification cluster standard error")
    return winners


def _validate_regime(report, harm_confidence, efficacy_confidence, retention):
    """The registered cohort has equal family sizes in every regime."""
    r, n = report, report.n_episodes
    _counts(r.n_roots, n)
    _counts(r.protected_harm_count, n)
    _counts(r.harmed_roots, r.protected_harm_count)
    _counts(r.candidate_rescues, n)
    _counts(r.b5_rescues, n)
    _counts(r.retained_b5_rescues, min(r.b5_rescues, r.candidate_rescues))
    wins, losses = r.newly_protected, r.newly_lost
    if (type(wins) is not frozenset or type(losses) is not frozenset
            or wins & losses or len(wins) + len(losses) > n
            or len(losses) > r.protected_harm_count
            or bool(n) != bool(r.n_roots) or bool(r.protected_harm_count) != bool(r.harmed_roots)
            or type(r.delta_limit) not in (float, int) or not 0 <= r.delta_limit <= 1):
        raise ValueError("inconsistent regime counts or episode IDs")
    if (r.b5_rescues != len(retention.denominator_ids_by_regime.get(r.regime, ()))
            or r.retained_b5_rescues != len(retention.retained_ids_by_regime.get(r.regime, ()))):
        raise ValueError("inconsistent B5 retention counts")
    if not wins.isdisjoint(retention.emergency_common_ids_by_regime.get(r.regime, ())):
        raise ValueError("emergency rescue contradicts emergency-relative win")
    harm = clopper_pearson_upper(r.harmed_roots, r.n_roots, harm_confidence)
    delta, lower, upper = None, -1., 1.
    if n:
        delta = (len(wins) - len(losses)) / n
        radius = sqrt(-2 * log1p(-efficacy_confidence) / r.n_roots)
        lower, upper = max(-1., delta - radius), min(1., delta + radius)
    if (not _same_stat(r.harm_ucb, harm) or not _same_stat(r.delta_m, delta)
            or not _same_stat(r.delta_lower, lower) or not _same_stat(r.delta_upper, upper)
            or (r.n_roots < 2 and r.cluster_se is not None)
            or (r.n_roots >= 2 and (type(r.cluster_se) not in (float, int)
                                   or not 0 <= r.cluster_se <= 1 / sqrt(r.n_roots - 1) + 1e-9))):
        raise ValueError("inconsistent regime statistics")


def serialize_cert_verdict(verdict: CertificationVerdict) -> dict:
    """Emit stable JSON lists for episode and atom sets, including derived harms."""
    if type(verdict) not in (CertificationVerdict, IncrementalOverlayCertificationVerdict):
        raise TypeError("expected a certification verdict")
    reports = {
        k: dict(asdict(r), newly_protected=sorted(r.newly_protected), newly_lost=sorted(r.newly_lost))
        for k, r in verdict.regime_reports.items()
    }
    data = dict(approved=verdict.approved, policy_digest=verdict.policy_digest,
                failed_gates=list(verdict.failed_gates), regime_reports=reports,
                exposure_bound=asdict(verdict.exposure_bound), b5_retention=verdict.b5_retention)
    if type(verdict) is IncrementalOverlayCertificationVerdict:
        for name in (*_ATOM_FIELDS, "extra_native_harm_atoms"):
            data[name] = serialize_harm_atoms(getattr(verdict, name))
        report = verdict.retention_report
        data.update(design_proof_token=verdict.design_proof_token,
                    retention_report=report.to_dict() if report is not None else None,
                    retention_contract=verdict.retention_contract,
                    harm_confidence=verdict.harm_confidence, efficacy_confidence=verdict.efficacy_confidence,
                    exposure_confidence=verdict.exposure_confidence,
                    coupling_guaranteed_by_design=verdict.coupling_guaranteed_by_design,
                    max_exposure_harm=verdict.max_exposure_harm,
                    protocol_digest=verdict.protocol_digest, assignment_digest=verdict.assignment_digest,
                    assignment_map_digest=verdict.assignment_map_digest,
                    assignment_map_verified=verdict.assignment_map_verified,
                    four_edges_verified=verdict.four_edges_verified,
                    causal_clocks_verified=verdict.causal_clocks_verified)
    return data


_ASSIGNMENT_FIELDS = ("family_uid", "corridor_uid", "root_id", "mechanism", "regime", "timing",
                      "criticality_stratum", "profile_digest")
_COHORT_FAMILIES = 120
_COHORT_ROOTS = frozenset(str(i) for i in range(_COHORT_FAMILIES * len(MECHANISMS)))
_COHORT_CELLS = len(_COHORT_ROOTS) * len(REGIMES)


def _checked_assignments(expected: Mapping) -> dict[str, tuple]:
    """Snapshot the prospective design before consuming any trial records."""
    if not isinstance(expected, Mapping) or len(expected) != _COHORT_CELLS:
        raise ValueError("expected a complete certification assignment map")
    assignments, families, roots, cells = {}, {}, {}, set()
    for episode_id, entry in expected.items():
        if isinstance(entry, Mapping) and set(entry) == set(_ASSIGNMENT_FIELDS):
            entry = tuple(entry[k] for k in _ASSIGNMENT_FIELDS)
        if type(entry) is not tuple or len(entry) != len(_ASSIGNMENT_FIELDS):
            raise ValueError("expected eight certification assignment fields")
        family, corridor, root, mechanism, regime, timing, stratum, profile = entry
        if type(root) is int:
            root = str(root)
        _digest(profile)
        if (any(type(s) is not str or not s.strip() for s in (family, corridor, root, stratum))
                or regime not in REGIMES or timing != "exogenous" or mechanism not in MECHANISMS
                or stratum not in STRATA or episode_id != f"{root}/{regime}/{timing}"):
            raise ValueError("invalid certification episode assignment")
        physical = corridor, stratum
        instance = family, mechanism, profile
        if (families.setdefault(family, physical) != physical
                or roots.setdefault(root, instance) != instance):
            raise ValueError("inconsistent physical family or mechanism assignment")
        cells.add((family, mechanism, regime))
        assignments[episode_id] = (family, corridor, root, mechanism, regime, timing, stratum, profile)
    # Every cell is a member of the 120 x 4 x 5 Cartesian product. Requiring
    # all 2,400 distinct cells enforces all four mechanisms for every family.
    if (len(families) != _COHORT_FAMILIES or len({v[0] for v in families.values()}) != len(families)
            or len(roots) != len(families) * len(MECHANISMS) or len(cells) != _COHORT_CELLS):
        raise ValueError("invalid certification family, corridor or mechanism coverage")
    if Counter(stratum for _, stratum in families.values()) != dict.fromkeys(STRATA, 40):
        raise ValueError("expected 40 certification families in each stratum")
    return assignments


def assignment_map_digest(expected: Mapping) -> str:
    """Hash the validated, normalized eight-field assignments, independent of row order."""
    return canonical_digest(_checked_assignments(expected))


def certify_incremental_overlay_policy(
    seal: PolicySeal, episodes: Iterable[DualReferenceEpisodeOutcome], *,
    delta_by_regime: Mapping[str, float], discovery_roots: Collection[str] = (),
    min_b5_retention: float = .70, harm_confidence: float = .995,
    efficacy_confidence: float = .975, exposure_confidence: float = .95,
    max_exposure_harm: float | None = None, coupling_guaranteed_by_design: bool = False,
    design_proof_token: str | None = None,
    expected_episode_ids: Collection[str] | None = None,
    expected_assignment_map: Mapping[str, tuple | Mapping] | None = None,
    require_emergency_native_pair: bool = False,
    require_causal_clocks: bool = True,
    retention_contract: str = "option_b",
) -> IncrementalOverlayCertificationVerdict:
    """Certify incremental safety, efficacy and exposure against B0_emg.

    Family means determine superiority. Any incremental harm in a family
    counts against the regime bound. B5 retention stays native-relative on
    E and E_R, even when B0_emg already rescued the same episode. A design
    proof token identifies the caller's independent coupling proof. Supply
    the complete assignment map and require all four direct receipts for
    integrated certification. ID-only panels support legacy component tests.
    """
    from .tree_promotion import OVERLAY_PROTOCOL_V2_DIGEST, compute_overlay_retention_report

    if type(seal) is not PolicySeal:
        raise TypeError("confirmation requires a complete policy seal")
    if retention_contract not in ("option_a", "option_b") or min_b5_retention != .70:
        raise ValueError("invalid incremental retention contract or threshold")
    if type(require_emergency_native_pair) is not bool or type(require_causal_clocks) is not bool:
        raise ValueError("expected Boolean causal clock and emergency native pair requirements")
    if coupling_guaranteed_by_design and (
            type(design_proof_token) is not str or not design_proof_token.strip()):
        raise ValueError("structural coupling requires a design proof token")
    assignments = None
    if expected_assignment_map is not None:
        assignments = _checked_assignments(expected_assignment_map)
        require_emergency_native_pair = True
        if expected_episode_ids is None:
            expected_episode_ids = assignments.keys()
    if not require_causal_clocks and not require_emergency_native_pair:
        raise ValueError("incremental certification requires causal clocks")
    if (not expected_episode_ids or isinstance(expected_episode_ids, str)
            or any(type(key) is not str or not key.strip() for key in expected_episode_ids)):
        raise ValueError("a nonempty expected episode panel is required")
    expected = frozenset(expected_episode_ids)
    if len(expected) != len(expected_episode_ids):
        raise ValueError("duplicate expected episode IDs")
    if assignments is not None and expected != assignments.keys():
        raise ValueError("expected episode IDs disagree with the certification assignment map")
    digest = seal.digest()
    emergency_rows, rescues, families = [], {}, {}
    family_counts = defaultdict(int)
    denominator_ids, candidate_ids, emergency_ids = (
        {"E": set(), "E_R": set()} for _ in range(3))
    incremental, native, inherited = set(), set(), set()
    uncoupled = missing_native_atoms = missing_edge = missing_clock = missing_eligibility = False
    late_divergence = False
    for row in episodes:
        if type(row) is not DualReferenceEpisodeOutcome or row.policy_seal_digest != digest:
            raise ValueError("dual-reference episode does not match the policy seal")
        base, emergency, b5 = row.native_pair, row.emergency_pair, row.b5_native_pair
        if base.episode_id in rescues:
            raise ValueError("duplicate paired episode")
        if assignments is not None:
            entry = assignments.get(base.episode_id)
            if (entry is None or row.assignment_identity != entry
                    or (entry[0], entry[2], entry[4]) != (row.family_uid, base.root_id, base.regime)):
                raise ValueError("episode identity does not match the expected assignment")
        edge = row.emergency_native_pair
        if require_emergency_native_pair and (edge is None or not _direct_coupled(edge.coupling)):
            raise ValueError("required emergency_native_pair is missing or uncoupled")
        if families.setdefault(base.root_id, row.family_uid) != row.family_uid:
            raise ValueError("one confirmation root cannot represent multiple families")
        family_counts[row.family_uid, base.regime] += 1
        missing_edge |= edge is None
        late_divergence |= row.late_divergence_comparison
        uncoupled |= row.late_divergence_comparison
        for pair in (base, emergency, b5, edge):
            if pair is not None:
                uncoupled |= not _direct_coupled(pair.coupling)
                missing_clock |= _missing_causal_clock(pair)
                missing_eligibility |= not pair.parent_safe and pair.rescue_eligible is None
        missing_native_atoms |= base.harm and not row.native_harm_atoms
        incremental.update(row.incremental_harm_atoms)
        native.update(row.native_harm_atoms)
        inherited.update(row.m_native_harm_atoms)
        emergency_rows.append(replace(
            emergency, root_id=row.family_uid, b5_rescued=False,
            protected_harm=emergency.protected_harm or bool(row.incremental_harm_atoms)))
        denominator = base.regime in denominator_ids and _verified_win(b5)
        retained = row.candidate_native_rescue and _verified_win(base)
        rescues[base.episode_id] = denominator, retained
        if base.regime in denominator_ids:
            if denominator:
                denominator_ids[base.regime].add(base.episode_id)
            if retained:
                candidate_ids[base.regime].add(base.episode_id)
            if edge is not None and _verified_win(edge):
                emergency_ids[base.regime].add(base.episode_id)
    if set(discovery_roots).intersection(families):
        raise ValueError("confirmation and discovery roots must be disjoint")
    if expected != rescues.keys():
        raise ValueError("dual-reference records do not cover the expected episode panel")
    retention = compute_overlay_retention_report(
        denominator_ids_by_regime=denominator_ids, candidate_ids_by_regime=candidate_ids,
        emergency_ids_by_regime=emergency_ids)
    verdict = _certify(
        digest, emergency_rows, delta_by_regime=delta_by_regime, protected_regimes=REGIMES,
        discovery_roots=discovery_roots, min_b5_retention=min_b5_retention,
        harm_confidence=harm_confidence, efficacy_confidence=efficacy_confidence,
        exposure_confidence=exposure_confidence, max_exposure_harm=max_exposure_harm,
        coupling_guaranteed_by_design=coupling_guaranteed_by_design, native_rescues=rescues,
    )
    failed = list(verdict.failed_gates)
    failed.extend(retention.failed_gates if retention_contract == "option_b" else retention.strict_A_failed_gates)
    family_ids = set(families.values())
    if any(len({family_counts[f, r] for r in REGIMES}) != 1 for f in family_ids):
        failed.append("panel_incomplete")
    # Even a legacy ID-only full panel cannot treat mechanism roots as
    # independent families. Exact identity still requires the manifest map.
    if len(expected) == _COHORT_CELLS and (
            len(family_ids) != _COHORT_FAMILIES or len(families) != _COHORT_FAMILIES * len(MECHANISMS)
            or any(n != len(MECHANISMS) for n in family_counts.values())):
        failed.append("family_assignment")
    if uncoupled and "uncoupled_pairs" not in failed:
        failed.append("uncoupled_pairs")
    if late_divergence:
        failed.append("late_divergence_comparison")
    if missing_clock:
        failed.append("missing_causal_clock")
    if missing_eligibility:
        failed.append("missing_rescue_eligibility")
    if missing_native_atoms:
        failed.append("missing_native_harm_atoms")
    if not native <= inherited:
        failed.append("native_harm_containment")
    map_digest = canonical_digest(assignments) if assignments is not None else None
    return IncrementalOverlayCertificationVerdict(
        not failed, digest, tuple(failed), verdict.regime_reports, verdict.exposure_bound,
        verdict.b5_retention, frozenset(incremental), frozenset(native), frozenset(inherited),
        design_proof_token, retention_report=retention, retention_contract=retention_contract,
        harm_confidence=harm_confidence, efficacy_confidence=efficacy_confidence,
        exposure_confidence=exposure_confidence,
        coupling_guaranteed_by_design=coupling_guaranteed_by_design and not verdict.exposure_bound.n_coupling_failures,
        max_exposure_harm=min(1., fsum(delta_by_regime.values())) if max_exposure_harm is None else max_exposure_harm,
        protocol_digest=OVERLAY_PROTOCOL_V2_DIGEST,
        assignment_digest=map_digest, assignment_map_digest=map_digest,
        assignment_map_verified=assignments is not None,
        four_edges_verified=not missing_edge and not uncoupled,
        causal_clocks_verified=not missing_clock and not missing_eligibility and not late_divergence,
    )


@dataclass(frozen=True, slots=True)
class IncrementalOverlayCertificationVerdictV4(CertificationVerdict):
    """Keep observed harms separate from the evidence admitted for inheritance."""

    protocol_digest: str
    assignment_map_digest: str | None
    direct_edge_digest: str
    retention_report: RetentionReport
    incremental_harm_atoms: frozenset[HarmAtom]
    native_harm_atoms: frozenset[HarmAtom]
    m_native_harm_atoms: frozenset[HarmAtom]
    extra_native_harm_atoms: frozenset[HarmAtom]
    common_primary_only_edges: tuple[tuple[str, str], ...]
    unresolved_edges: tuple[tuple[str, str], ...]
    impact_interval_edges: tuple[tuple[str, str], ...] | None = None
    exposure_failure_families: tuple[str, ...] | None = None

    @property
    def status(self) -> str:
        if self.unresolved_edges or "unresolved_harm_containment" in self.failed_gates:
            return "UNRESOLVED"
        return "APPROVED" if self.approved else "REJECTED"

    def to_dict(self) -> dict:
        result = serialize_cert_verdict(CertificationVerdict(
            self.approved, self.policy_digest, self.failed_gates, self.regime_reports,
            self.exposure_bound, self.b5_retention))
        for name in (*_ATOM_FIELDS, "extra_native_harm_atoms"):
            result[name] = serialize_harm_atoms(getattr(self, name))
        if self.exposure_failure_families is not None:
            count = len(self.exposure_failure_families)
            upper = clopper_pearson_upper(count, self.exposure_bound.n_total, .95)
            result.update(impact_interval_edges=[list(k) for k in self.impact_interval_edges],
                          exposure_failure_families=list(self.exposure_failure_families),
                          exposure_failure_ucb_95=upper, exposure_bound_compatible=upper <= .25,
                          zero_exposure_failures=count == 0)
        return dict(result, status=self.status, protocol_digest=self.protocol_digest,
                    assignment_map_digest=self.assignment_map_digest,
                    direct_edge_digest=self.direct_edge_digest,
                    retention_report=self.retention_report.to_dict(),
                    common_primary_only_edges=[list(k) for k in self.common_primary_only_edges],
                    unresolved_edges=[list(k) for k in self.unresolved_edges])


_CERT_EDGES_V4 = {
    "native_to_candidate": "native_pair",
    "emergency_to_candidate": "emergency_pair",
    "native_to_b5": "b5_native_pair",
    "native_to_emergency": "emergency_native_pair",
}


def verify_geometry_replay_v4(registration, *, selection_manifest=None):
    """Check the complete Stage 1B cross-validation receipt at every prospective gate."""
    from .ipc_protocol import decode_msg, encode_msg
    from .overlay_v4 import _verified_selection_bindings
    from .selection_v4 import (
        _committed_geometry_evidence_v4, geometry_evidence_bundle_v4, geometry_inventory_v4,
        require_prospective_geometry_v4,
    )

    receipt = registration.get("external_geometry_replay_receipt") if isinstance(registration, Mapping) else None
    if not isinstance(receipt, dict):
        raise ValueError("missing external geometry replay receipt")
    require_prospective_geometry_v4(registration.get("manifest_sha256"))
    expected = geometry_evidence_bundle_v4(receipt)
    rows = receipt["corridors"]
    proof_fields = ("excluded_manifest_digests", "total_unique_excluded_corridor_uids", "borrowed_cert_reserves")
    map_fields = ("opendrive_sha256_by_town", "official_xml_sha256")
    if (registration.get("stage") != "1B" or receipt.get("all_passed", receipt.get("all_15_passed")) is not True
            or any(k not in receipt for k in (*proof_fields, *map_fields))
            or receipt.get("manifest_sha256") != registration.get("manifest_sha256")
            or receipt["sha256"] != registration.get("external_geometry_replay_digest")):
        raise ValueError("failed, unsealed or mismatched Stage 1B geometry replay")
    for key in ("manifest_sha256", "census_sha256", "carla_map_probe_sha256"):
        _digest(receipt.get(key))
    # The receipt and its summary can both be re-sealed by the caller. Rebuild
    # every pin from the original sealed design, even at manifest-free gates.
    doc = registration.get("selection_manifest")
    if not isinstance(doc, dict) or selection_manifest is not None and selection_manifest != doc:
        raise ValueError("missing or mismatched registered geometry manifest")
    bindings = decode_msg(_verified_selection_bindings(encode_msg(doc)))
    for field, value in bindings.items():
        if registration.get(field) != value:
            raise ValueError("mismatched registered geometry projection: " + field)
    inventory = geometry_inventory_v4(doc)
    if ([r["corridor_uid"] for r in rows] != list(inventory)
            or any(any(r.get(k) != v for k, v in inventory[r["corridor_uid"]].items()) for r in rows)):
        raise ValueError("geometry corridor counts or identities disagree with the registered inventory")
    if (any(receipt[k] != doc[k] for k in ("stage_mode", *map_fields))
            or any(receipt[k] != doc["exclusion_proof"][k] for k in proof_fields)):
        raise ValueError("geometry replay disagrees with the Selection-v4 manifest")
    # Bind every reconstructed margin and road intersection, not just the
    # inventory. No registration field can nominate the independent pin.
    if (expected.get("candidates_sha256") != doc.get("revision", {}).get("candidates_sha256")
            or canonical_digest(registration.get("geometry_evidence_bundle")) != canonical_digest(expected)
            or canonical_digest(_committed_geometry_evidence_v4(doc["sha256"])) != canonical_digest(expected)):
        raise ValueError("geometry replay differs from committed raw cross-validation evidence")


def _cert_containment_v4(native=None, inherited=None, inherited_lower=None, uncertain_edges=None, *, ledger_v44=None):
    """Apply identical conservative bounds to certification and the DEV rehearsal."""
    from .tree_promotion import evaluate_inherited_harm_containment_v4

    if ledger_v44 is not None:
        from .overlay_v4 import _joint_summary_v44, evaluate_episode_joint_containment_v44

        return _joint_summary_v44(evaluate_episode_joint_containment_v44(key, cell)
                                  for key, cell in ledger_v44.items())

    return evaluate_inherited_harm_containment_v4(
        h_upper_candidate=frozenset(native), h_lower_reference=frozenset(inherited_lower),
        incremental_harm_verified="emergency_to_candidate" not in uncertain_edges,
        secondary_uncertainty_can_flip=("native_to_candidate" in uncertain_edges
                                        or bool(native & (inherited - inherited_lower))))


def certify_incremental_overlay_policy_v4(
    seal: PolicySeal, episodes: Iterable[DualReferenceEpisodeOutcome], *,
    direct_edges: Mapping[str, Mapping[str, DirectEdgeEvidenceV4 | Mapping]],
    delta_by_regime: Mapping[str, float], discovery_roots: Collection[str] = (),
    expected_episode_ids: Collection[str] | None = None,
    expected_assignment_map: Mapping[str, tuple | Mapping] | None = None,
    harm_confidence: float = .995, efficacy_confidence: float = .975,
    exposure_confidence: float = .95, max_exposure_harm: float | None = None,
    protocol_version: str = "overlay-protocol-v4/1",
    registration: Mapping | None = None,
    selection_lock=None, expected_lock_digest=None, replication_report=None, confirmation_report=None,
) -> IncrementalOverlayCertificationVerdictV4:
    """Certify historical v4/1 pairs. Prospective versions require matrix adjudication.

    Paired summaries omit final trajectories and independently recorded attempts.
    Even valid signed ancestors cannot authorize the current panel. Use
    overlay_v4.evaluate_overlay_stage_v4("certification", ...) for a prospective verdict.
    """
    from .tree_promotion import (
        OVERLAY_PROTOCOL_V4_DIGEST, OVERLAY_PROTOCOL_V4_VERSION,
        OVERLAY_PROTOCOL_V4_2_VERSION, OVERLAY_PROTOCOL_V4_3_VERSION, OVERLAY_PROTOCOL_V4_4_VERSION,
    )

    prospective = protocol_version in (OVERLAY_PROTOCOL_V4_2_VERSION, OVERLAY_PROTOCOL_V4_3_VERSION,
                                       OVERLAY_PROTOCOL_V4_4_VERSION)
    if not prospective and protocol_version != OVERLAY_PROTOCOL_V4_VERSION:
        raise ValueError("unknown v4 certification protocol")
    if type(seal) is not PolicySeal:
        raise TypeError("confirmation requires a complete policy seal")
    digest = seal.digest()
    ancestors = (selection_lock, expected_lock_digest, replication_report, confirmation_report)
    if prospective or registration is not None:
        from . import overlay_v4

        reg = overlay_v4.validate_overlay_registration_v4(registration)
        if protocol_version != reg["protocol_version"]:
            raise ValueError("registration requires explicit " + reg["protocol_version"])
        if digest != reg["candidate_policy_seal"] or seal.code_commit != reg["executable_commit"]:
            raise ValueError("candidate policy seal differs from the registration")
        if (expected_assignment_map is None or delta_by_regime != dict.fromkeys(REGIMES, .05)
                or dict(harm_confidence=harm_confidence, efficacy_confidence=efficacy_confidence,
                        exposure_confidence=exposure_confidence) != JOINT_95_CERT_ALLOCATION
                or max_exposure_harm not in (None, .25)):
            raise ValueError("expected the complete pinned assignment and joint-95 limits")
        assignments = _checked_assignments(expected_assignment_map)
        if canonical_digest(assignments) != reg["cert_assignment_map_digest"]:
            raise ValueError("assignment map differs from the registered certification cohort")
        overlay_v4._chain(reg, "certification", *ancestors)
        raise ValueError(protocol_version + " requires final matrix adjudication of raw trajectories and "
                         "producer attempt inventory via overlay_v4.evaluate_overlay_stage_v4('certification', ...)")
    if any(a is not None for a in ancestors):
        raise ValueError("unknown v4 certification protocol")
    statistics = compute_incremental_overlay_statistics_v4(
        seal, episodes, direct_edges=direct_edges, delta_by_regime=delta_by_regime, discovery_roots=discovery_roots,
        expected_episode_ids=expected_episode_ids, expected_assignment_map=expected_assignment_map,
        harm_confidence=harm_confidence, efficacy_confidence=efficacy_confidence,
        exposure_confidence=exposure_confidence, max_exposure_harm=max_exposure_harm)
    return IncrementalOverlayCertificationVerdictV4(
        approved=not statistics["failed_gates"], protocol_digest=OVERLAY_PROTOCOL_V4_DIGEST, **statistics)


def compute_incremental_overlay_statistics_v4(
    seal: PolicySeal, episodes: Iterable[DualReferenceEpisodeOutcome], *,
    direct_edges: Mapping[str, Mapping[str, DirectEdgeEvidenceV4 | Mapping]],
    delta_by_regime: Mapping[str, float], discovery_roots: Collection[str] = (),
    expected_episode_ids: Collection[str] | None = None,
    expected_assignment_map: Mapping[str, tuple | Mapping] | None = None,
    harm_confidence: float = .995, efficacy_confidence: float = .975,
    exposure_confidence: float = .95, max_exposure_harm: float | None = None,
    ledger_v44: Mapping | None = None,
) -> dict:
    """Compute paired statistics only, without approval or a release protocol.

    The emergency edge controls superiority and exposure. The three native
    edges control B5 retention. A common collision cannot establish a rescue
    or inherited harm. Absolute safety and completion require the raw ledger.
    """
    if type(seal) is not PolicySeal:
        raise TypeError("confirmation requires a complete policy seal")
    digest = seal.digest()
    assignments = _checked_assignments(expected_assignment_map) if expected_assignment_map is not None else None
    if dict(harm_confidence=harm_confidence, efficacy_confidence=efficacy_confidence,
            exposure_confidence=exposure_confidence) != JOINT_95_CERT_ALLOCATION:
        raise ValueError("v4 requires the registered joint-95 certification allocation")
    if assignments is not None and expected_episode_ids is None:
        expected_episode_ids = assignments.keys()
    if (not expected_episode_ids or isinstance(expected_episode_ids, str)
            or any(type(k) is not str or not k.strip() for k in expected_episode_ids)):
        raise ValueError("a nonempty expected episode panel is required")
    expected = frozenset(expected_episode_ids)
    if (len(expected) != len(expected_episode_ids)
            or assignments is not None and expected != assignments.keys()):
        raise ValueError("duplicate or inconsistent expected episode IDs")
    if (not isinstance(direct_edges, Mapping) or direct_edges.keys() - _CERT_EDGES_V4.keys()
            or any(not isinstance(group, Mapping) or group.keys() - expected
                   for group in direct_edges.values())):
        raise ValueError("invalid comparator or episode in v4 direct evidence")
    return _paired_statistics_v4(
        digest, episodes, direct_edges=direct_edges, expected=expected, assignments=assignments,
        assignment_digest=canonical_digest(assignments) if assignments is not None else None,
        delta_by_regime=delta_by_regime, discovery_roots=discovery_roots,
        harm_confidence=harm_confidence, efficacy_confidence=efficacy_confidence,
        exposure_confidence=exposure_confidence, max_exposure_harm=max_exposure_harm, ledger_v44=ledger_v44)


def _paired_statistics_v4(digest, episodes, *, direct_edges, expected, assignments, assignment_digest,
                          delta_by_regime, discovery_roots, harm_confidence, efficacy_confidence,
                          exposure_confidence, max_exposure_harm, ledger_v44=None):
    """Apply the same statistical gates to raw adjudication and signed compact replay."""
    from .tree_promotion import compute_overlay_retention_report

    v44 = ledger_v44 is not None
    if v44:
        from . import overlay_v4

        if set(expected) != ledger_v44.keys() or max_exposure_harm not in (None, .25):
            raise ValueError("inconsistent v4/4 episode ledger or exposure limit")

    emergency_rows, rescues, families = [], {}, {}
    family_counts = Counter()
    evidence = {name: {} for name in _CERT_EDGES_V4}
    common, impact, unresolved = set(), set(), set()
    incremental, native, inherited, inherited_lower = set(), set(), set(), set()
    denominator, retained, emergency_wins = ({"E": set(), "E_R": set()} for _ in range(3))
    vetoes = set()
    for row in episodes:
        if type(row) is not DualReferenceEpisodeOutcome or row.policy_seal_digest != digest:
            raise ValueError("dual-reference episode does not match the policy seal")
        base, emergency = row.native_pair, row.emergency_pair
        episode, regime, family = base.episode_id, base.regime, row.family_uid
        if episode not in expected or episode in rescues:
            raise ValueError("unexpected or duplicate paired episode")
        if assignments is not None:
            entry = assignments[episode]
            if row.assignment_identity != entry or (entry[0], entry[2], entry[4]) != (family, base.root_id, regime):
                raise ValueError("episode identity does not match the expected assignment")
        if families.setdefault(base.root_id, family) != family:
            raise ValueError("one confirmation root cannot represent multiple families")
        family_counts[family, regime] += 1

        strict, wins = set(), set()
        observed_harms = {"native_to_candidate": row.native_harm_atoms,
                          "emergency_to_candidate": row.incremental_harm_atoms,
                          "native_to_emergency": row.m_native_harm_atoms}
        if v44:
            cell = overlay_v4._live_cell_v44(ledger_v44[episode])
            joint = overlay_v4.evaluate_episode_joint_containment_v44(episode, cell)
            if (cell["family_uid"] != family or cell["regime"] != regime
                    or row.native_harm_atoms != joint["native_atoms"]
                    or row.m_native_harm_atoms != joint["inherited_atoms"]
                    or row.incremental_harm_atoms != joint["incremental_atoms"]):
                raise ValueError("paired harm observations disagree with the v4/4 ledger")
            unresolved.update((label, episode) for label in overlay_v4._binding_edges_v44(cell, joint))
            if overlay_v4._departure_v44(cell, joint)["binding_failure"]:
                vetoes.add("legality")
            for arm_name, arm in cell["arms"].items():
                if overlay_v4._final_arm_issues(arm_name, arm, regime, overlay_v4._CANDIDATE_44, v44=True):
                    vetoes.add("invalid_final_panel")
                if overlay_v4._legality_decision_v44(arm, regime)["binding_failure"]:
                    vetoes.add("legality")
                if regime in ("N", "R") and (not arm["completed"]
                                             or arm_name == overlay_v4._CANDIDATE_44 and not arm["safe"]):
                    vetoes.add("benign_failure")
        for name, field_name in _CERT_EDGES_V4.items():
            pair = getattr(row, field_name)
            edge = direct_edges.get(name, {}).get(episode)
            if isinstance(edge, Mapping):
                edge = DirectEdgeEvidenceV4.from_dict(edge)
            if edge is not None and type(edge) is not DirectEdgeEvidenceV4:
                raise ValueError("expected direct v4 edge evidence")
            if v44 and edge != cell["edges"][name]:
                raise ValueError("direct evidence disagrees with the v4/4 ledger")
            if not v44 and edge and edge.strict_receipt.get("schema") == "direct-edge-v4/4":
                raise ValueError("v4/4 comparisons require joint physical evidence")
            evidence[name][episode] = edge.evidence_digest if edge else None
            if (edge is None or pair is None or edge.classification == "UNRESOLVED"
                    or edge.coupling != pair.coupling
                    or edge.strict_receipt.get("ref_first_contact_tick") != pair.ref_first_contact_tick
                    or _missing_causal_clock(pair) or _late_divergence(pair)
                    or pair.parent_safe and pair.ref_first_contact_tick is not None
                    or not pair.parent_safe and pair.rescue_eligible is None):
                unresolved.add((name, episode))
                continue
            if edge.classification in ("COMMON_PRIMARY_ONLY", "IMPACT_INTERVAL_AMBIGUITY"):
                if pair.parent_safe or pair.candidate_safe or edge.common_primary_tick != pair.ref_first_contact_tick:
                    unresolved.add((name, episode))
                elif edge.classification == "IMPACT_INTERVAL_AMBIGUITY":
                    impact.add((name, episode))
                else:
                    common.add((name, episode))
                continue
            if (name == "emergency_to_candidate" and not edge.exposure_verified
                    or not pair.coupling.diverged and observed_harms.get(name)):
                unresolved.add((name, episode))
                continue
            strict.add(name)
            if _verified_win(pair) and not observed_harms.get(name):
                if edge.rescue_credit_allowed and (name == "emergency_to_candidate" or edge.retention_credit_allowed):
                    wins.add(name)
                else:
                    # A forbidden native win must never silently shrink a denominator.
                    unresolved.add((name, episode))

        incremental.update(row.incremental_harm_atoms)
        native.update(row.native_harm_atoms)
        inherited.update(row.m_native_harm_atoms)
        if "native_to_emergency" in strict:
            inherited_lower.update(row.m_native_harm_atoms)
        if base.harm and not row.native_harm_atoms:
            vetoes.add("missing_native_harm_atoms")

        # Count unverified exposure as a coupling failure for the entire family.
        # The projection is local to the bound. Raw receipts remain untouched.
        coupling = emergency.coupling
        if "emergency_to_candidate" not in strict and _direct_coupled(coupling):
            coupling = EpisodeCouplingOutcome(False, False, None, 0, "unverified_v4_exposure")
        emergency_rows.append(replace(
            emergency, root_id=family, coupling=coupling, b5_rescued=False,
            rescue_eligible="emergency_to_candidate" in wins,
            protected_harm=emergency.protected_harm or bool(row.incremental_harm_atoms)))
        b5 = regime in denominator and "native_to_b5" in wins
        candidate = row.candidate_native_rescue and "native_to_candidate" in wins
        rescues[episode] = b5, candidate
        if regime in denominator:
            if b5:
                denominator[regime].add(episode)
            if candidate:
                retained[regime].add(episode)
            if "native_to_emergency" in wins:
                emergency_wins[regime].add(episode)

    if expected != rescues.keys():
        raise ValueError("dual-reference records do not cover the expected episode panel")
    if set(discovery_roots).intersection(families):
        raise ValueError("confirmation and discovery roots must be disjoint")
    family_ids = set(families.values())
    if any(len({family_counts[f, r] for r in REGIMES}) != 1 for f in family_ids):
        vetoes.add("panel_incomplete")
    if len(expected) == _COHORT_CELLS and assignment_digest is None:
        vetoes.add("missing_assignment_map")
    if unresolved:
        vetoes.add("unresolved_direct_edge")
    containment = _cert_containment_v4(native, inherited, inherited_lower, {name for name, _ in common | unresolved},
                                       ledger_v44=ledger_v44)
    if containment["status"] == "UNRESOLVED":
        vetoes.add("unresolved_harm_containment")
    elif containment["status"] != "CONTAINED":
        vetoes.add("native_harm_containment")
    retention = compute_overlay_retention_report(
        denominator_ids_by_regime=denominator, candidate_ids_by_regime=retained,
        emergency_ids_by_regime=emergency_wins)
    stats = _certify(
        digest, emergency_rows, delta_by_regime=delta_by_regime, protected_regimes=REGIMES,
        discovery_roots=discovery_roots, min_b5_retention=.70, native_rescues=rescues,
        harm_confidence=harm_confidence, efficacy_confidence=efficacy_confidence,
        exposure_confidence=exposure_confidence, max_exposure_harm=max_exposure_harm,
        coupling_guaranteed_by_design=False, exposure_failure_bound_v44=v44)
    failed = stats.failed_gates + retention.failed_gates + tuple(sorted(vetoes))
    diagnostics = {}
    if v44:
        failures = tuple(sorted({e.root_id for e in emergency_rows if not _direct_coupled(e.coupling)}))
        diagnostics.update(impact_interval_edges=tuple(sorted(impact)), exposure_failure_families=failures)
    return dict(policy_digest=digest, failed_gates=failed, regime_reports=stats.regime_reports,
                exposure_bound=stats.exposure_bound, b5_retention=stats.b5_retention,
                assignment_map_digest=assignment_digest,
                direct_edge_digest=canonical_digest(evidence), retention_report=retention,
                incremental_harm_atoms=frozenset(incremental), native_harm_atoms=frozenset(native),
                m_native_harm_atoms=frozenset(inherited), extra_native_harm_atoms=containment["extra_atoms"],
                common_primary_only_edges=tuple(sorted(common)), unresolved_edges=tuple(sorted(unresolved)),
                **diagnostics)


def _matrix_pairs_v4(ledger, candidate, digest, roots):
    """Project the four direct comparisons used by both certificate paths."""
    from . import overlay_screen as screen

    direct = {name: {k: cell["edges"][name] for k, cell in ledger.items()} for name in _CERT_EDGES_V4}
    couplings = {n: {k: edge.coupling for k, edge in group.items()} for n, group in direct.items()}
    panels = {tuple(k.split("/")): {(screen.TREE if n == candidate else n): dict(arm, family_uid=c["family_uid"])
                                    for n, arm in c["arms"].items()} for k, c in ledger.items()}
    return screen._dual_rows(panels, couplings, digest, roots), direct


def _verify_compact_certification_v4(receipt, ledger, score):
    """Rebuild the complete nested verdict from the signed per-episode evidence."""
    from .tree_promotion import OVERLAY_PROTOCOL_V4_3_SPEC, OVERLAY_PROTOCOL_V4_4_VERSION

    verdict = receipt.get("incremental_certification")
    if not isinstance(verdict, dict) or len(ledger) != _COHORT_CELLS:
        raise ValueError("missing v4/3 certification verdict or incomplete panel")
    candidate = receipt["candidate"]
    digest = receipt["policy_seals"][candidate]
    assignment_digest = receipt.get("cert_assignment_map_digest")
    _digest(assignment_digest)
    episodes, direct = _matrix_pairs_v4(ledger, candidate, digest, roots=None)
    # The registered root-family map has already been replayed. The full
    # eight-field assignment is checked against the manifest at adjudication.
    stats = _paired_statistics_v4(
        digest, episodes, direct_edges=direct, expected=ledger.keys(), assignments=None,
        ledger_v44=ledger if receipt.get("protocol_version") == OVERLAY_PROTOCOL_V4_4_VERSION else None,
        assignment_digest=assignment_digest, delta_by_regime=dict.fromkeys(REGIMES, .05),
        discovery_roots=(), max_exposure_harm=.25, **JOINT_95_CERT_ALLOCATION)
    e = stats["regime_reports"]["E"]
    net = len(e.newly_protected) - len(e.newly_lost)
    if (stats["failed_gates"] or stats["incremental_harm_atoms"] or stats["extra_native_harm_atoms"]
            or stats["retention_report"].to_dict() != score["retention_report"]
            or receipt.get("cert_allocation") != "joint_95" or net != score["net_verified_E"]
            or receipt.get("W_net") != net or net < OVERLAY_PROTOCOL_V4_3_SPEC["certification_min_net_E"]):
        raise ValueError("failed v4/3 certification statistics")
    expected = IncrementalOverlayCertificationVerdictV4(
        approved=True, protocol_digest=receipt["protocol_digest"], **stats)
    if canonical_digest(verdict) != canonical_digest(expected.to_dict()):
        raise ValueError("contradictory v4/3 certification verdict")


@dataclass(frozen=True, slots=True)
class _ProspectiveBinding:
    protocol_version: str
    protocol_digest: str
    registration_digest: str

    def __post_init__(self):
        from .overlay_v4 import _protocol

        _, expected = _protocol(self.protocol_version)
        if self.protocol_digest != expected:
            raise ValueError("wrong prospective protocol digest")
        _digest(self.registration_digest)

    @classmethod
    def from_registration(cls, reg):
        return cls(reg["protocol_version"], reg["protocol_digest"], canonical_digest(reg))


class PolicyRegistry:
    """In-memory release state keyed by the entire PolicySeal digest.

    Dependencies are previously registered policy digests. Re-registering a
    seal never clears quarantine, changes its dependencies or restores a
    revoked component. Historical registrations accept component verdicts.
    Prospective revisions pin one immutable registration and require replay
    of the signed final matrix. A seal cannot move between namespaces.
    """

    def __init__(self):
        self._seals: dict[str, PolicySeal] = {}
        self._status: dict[str, str] = {}
        self._prospective: dict[str, _ProspectiveBinding] = {}
        self._dependencies: dict[str, frozenset[str]] = {}
        self._revoked: set[tuple[str, str]] = set()

    def register(self, seal: PolicySeal, *, dependencies: Iterable[str] = (), registration=None,
                 protocol_version=None, protocol_digest=None, registration_digest=None) -> str:
        """Supply the complete prospective registration or its three independent pins."""
        if type(seal) is not PolicySeal:
            raise TypeError("registration requires a complete policy seal")
        digest = seal.digest()
        binding = None
        if any(pin is not None for pin in (protocol_version, protocol_digest, registration_digest)):
            binding = _ProspectiveBinding(protocol_version, protocol_digest, registration_digest)
        if registration is not None:
            from .overlay_v4 import validate_overlay_registration_v4

            reg = validate_overlay_registration_v4(registration)
            actual = _ProspectiveBinding.from_registration(reg)
            if ((binding is not None and binding != actual) or reg["candidate_policy_seal"] != digest
                    or seal.code_commit != reg["executable_commit"]):
                raise ValueError("candidate or pins differ from prospective registration")
            binding = actual
        required = frozenset(dependencies)
        if digest in self._seals:
            if self._prospective.get(digest) != binding:
                raise ValueError("cannot change the protocol or registration of a frozen revision")
            if self._dependencies[digest] != required:
                raise ValueError("cannot change dependencies of a frozen revision")
            return digest
        if not required.issubset(self._seals):
            raise ValueError("unregistered policy dependency")
        if (self._revoked.intersection(seal.components)
                or any(self.status(d) in ("INVALIDATED", "QUARANTINED") for d in required)):
            raise ValueError("revoked dependency")
        self._seals[digest] = seal
        if binding is not None:
            self._prospective[digest] = binding
        self._dependencies[digest] = required
        self._status[digest] = "REGISTERED"
        return digest

    def status(self, policy_digest: str) -> str:
        return self._status[policy_digest]

    def record_verdict(self, verdict: CertificationVerdict) -> None:
        """Historical component approvals cannot release a prospective revision."""
        from .tree_promotion import OVERLAY_PROTOCOL_V2_DIGEST, OVERLAY_PROTOCOL_V3_DIGEST, OVERLAY_PROTOCOL_V4_DIGEST

        accepted = {
            CertificationVerdict: (None,),
            IncrementalOverlayCertificationVerdict: (None, OVERLAY_PROTOCOL_V2_DIGEST, OVERLAY_PROTOCOL_V3_DIGEST),
            IncrementalOverlayCertificationVerdictV4: (OVERLAY_PROTOCOL_V4_DIGEST,),
        }
        if (getattr(verdict, "protocol_digest", None) not in accepted.get(type(verdict), ())
                or verdict.policy_digest in self._prospective):
            raise ValueError("prospective certification requires a signed final matrix certificate")
        digest = verdict.policy_digest
        self._record(digest, verdict.approved, verdict.failed_gates)

    def record_matrix_certificate(self, report, *, registration, manifest, episodes, attempt_manifest,
                                  selection_lock, expected_lock_digest, replication_report, confirmation_report) -> None:
        """Verify the Ed25519 signature, ancestors and raw final panel before release."""
        from . import overlay_v4
        from .overlay_screen import read_document

        reg = read_document(registration)
        if not isinstance(reg, dict) or not {"candidate_policy_seal", "protocol_version", "protocol_digest"} <= reg.keys():
            raise ValueError("missing prospective registration")
        digest = reg["candidate_policy_seal"]
        _digest(digest)
        binding = self._prospective.get(digest)
        if binding is None or binding != _ProspectiveBinding.from_registration(reg):
            raise ValueError("unregistered prospective candidate or registration")
        row = overlay_v4.validate_overlay_stage_report_v4(
            "certification", report, reg, manifest=manifest, episodes=episodes, attempt_manifest=attempt_manifest,
            selection_lock=selection_lock, expected_lock_digest=expected_lock_digest,
            replication_report=replication_report, confirmation_report=confirmation_report)
        candidate = reg.get("candidate", overlay_v4._V)
        verdict = row.get("incremental_certification")
        if (row.get("status") != "PASSED_OVERLAY_CERTIFICATION_V4" or row.get("failed_gates") != []
                or row.get("protocol_version", overlay_v4.OVERLAY_PROTOCOL_V4_2_VERSION) != binding.protocol_version
                or row.get("protocol_digest") != binding.protocol_digest
                or row.get("registration_digest") != binding.registration_digest
                or row.get("winner_name") != candidate or row.get("policy_seals", {}).get(candidate) != digest
                or self._seals[digest].code_commit != reg["executable_commit"]
                or not isinstance(verdict, dict) or verdict.get("approved") is not True
                or verdict.get("status") != "APPROVED" or verdict.get("failed_gates") != []
                or verdict.get("protocol_digest") != binding.protocol_digest or verdict.get("policy_digest") != digest):
            raise ValueError("missing or failed final matrix certification")
        self._record(digest, verdict["approved"], verdict["failed_gates"])

    def _record(self, digest, approved, failed_gates):
        if self.status(digest) not in ("REGISTERED", "CERTIFIED"):
            raise ValueError("revision is quarantined or invalidated")
        if not approved:
            self.quarantine(digest)
        elif failed_gates or any(self.status(d) != "CERTIFIED" for d in self._dependencies[digest]):
            raise ValueError("cannot release with failed gates or uncertified dependencies")
        else:
            self._status[digest] = "CERTIFIED"

    def _revoke(self, digests: Iterable[str], status: str) -> None:
        for digest in digests:
            if self.status(digest) != "INVALIDATED":
                self._status[digest] = status
        # Registration order is topological since dependencies must already exist.
        for child, required in self._dependencies.items():
            if any(self.status(d) in ("INVALIDATED", "QUARANTINED") for d in required):
                self._status[child] = "INVALIDATED"

    def quarantine(self, policy_digest: str) -> None:
        self._revoke((policy_digest,), "QUARANTINED")

    def invalidate(self, policy_digest: str) -> None:
        self._revoke((policy_digest,), "INVALIDATED")

    def invalidate_component(self, name: str, component_digest: str) -> None:
        """Revoke an exact version of a component across all stacks using it."""
        if name not in PARTS:
            raise ValueError("unknown policy component")
        _digest(component_digest)
        part = (name, component_digest)
        self._revoked.add(part)
        affected = (d for d, seal in self._seals.items() if part in seal.components)
        self._revoke(affected, "INVALIDATED")
