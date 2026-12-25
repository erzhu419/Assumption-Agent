"""Offline paired confirmation of a frozen policy on independent root families.

Inference assumes identically sampled independent families. Within a regime,
each root has equal mass and splits it uniformly over its paired trials. The
exposure estimand is any harm in a whole confirmation family, counting a
shared root only once across regimes.
Use a representative panel for population claims, never mix in stress samples.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from math import expm1, fsum, log, log1p, sqrt
from statistics import stdev

from .contact_adjudication import HarmAtom
from .contracts import _digest
from .receipts import EpisodeCouplingOutcome
from .seal import PARTS, PolicySeal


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

    def __post_init__(self):
        if (self.regime not in REGIMES or
                any(type(s) is not str or not s.strip() for s in (self.episode_id, self.root_id))):
            raise ValueError("expected a declared regime, episode and root")
        if (type(self.coupling) is not EpisodeCouplingOutcome or
                any(type(v) is not bool for v in
                    (self.parent_safe, self.candidate_safe, self.b5_rescued, self.protected_harm))):
            raise ValueError("explicit paired outcomes and applied-command audit required")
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
    return (pair.win and pair.coupling.coupled_through_divergence
            and pair.coupling.diverged and not pair.harm)


def _report(regime: str, rows: list[PairedEpisodeOutcome], harm_confidence: float,
            efficacy_confidence: float, limit: float,
            native_rescues: Mapping[str, tuple[bool, bool]] | None) -> RegimeCertificationReport:
    wins = set()
    losses = frozenset(e.episode_id for e in rows if e.loss)
    candidate_count = b5_count = retained_b5_rescues = 0
    by_root = defaultdict(list)
    for e in rows:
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
    return _certify(
        seal, episodes, delta_by_regime=delta_by_regime, protected_regimes=protected_regimes,
        discovery_roots=discovery_roots, min_b5_retention=min_b5_retention,
        harm_confidence=confidence if harm_confidence is None else harm_confidence,
        efficacy_confidence=confidence if efficacy_confidence is None else efficacy_confidence,
        exposure_confidence=joint_confidence if exposure_confidence is None else exposure_confidence,
        max_exposure_harm=max_exposure_harm, coupling_guaranteed_by_design=coupling_guaranteed_by_design,
    )


def _certify(
    seal: PolicySeal, episodes: Iterable[PairedEpisodeOutcome], *,
    delta_by_regime: Mapping[str, float], protected_regimes: Collection[str],
    discovery_roots: Collection[str], min_b5_retention: float,
    harm_confidence: float, efficacy_confidence: float, exposure_confidence: float,
    max_exposure_harm: float | None, coupling_guaranteed_by_design: bool,
    native_rescues: Mapping[str, tuple[bool, bool]] | None = None,
) -> CertificationVerdict:
    if type(seal) is not PolicySeal:
        raise TypeError("confirmation requires a complete policy seal")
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
        if ratio is not None and ratio < min_b5_retention:
            failed.append(f"{r}:b5_retention")

    exposure = _exposure(rows, exposure_confidence,
                         coupling_guaranteed_by_design=coupling_guaranteed_by_design)
    if exposure.conditional_harm_unknown:
        failed.append("no_coupled_exposure")
    if max_exposure_harm is None:
        max_exposure_harm = min(1., fsum(delta_by_regime.values()))
    if exposure.ucb_harm > max_exposure_harm:
        failed.append("exposure_harm_ucb")
    b5 = sum(report.b5_rescues for report in reports.values())
    retained = sum(report.retained_b5_rescues for report in reports.values())
    retention = retained / b5 if b5 else 0.
    if not b5:
        failed.append("no_b5_rescues")
    elif retention < min_b5_retention:
        failed.append("b5_retention")
    if exposure.n_coupling_failures:
        failed.append("uncoupled_pairs")
    return CertificationVerdict(not failed, seal.digest(), tuple(failed), reports, exposure, retention)


@dataclass(frozen=True, slots=True)
class DualReferenceEpisodeOutcome:
    """Three independent applied-command receipts for one frozen candidate.

    The B5 pair's b5_rescued flag records eligibility of the native failure.
    It earns denominator credit only with a verified native-to-B5 rescue.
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

    def __post_init__(self):
        _digest(self.policy_seal_digest)
        pairs = self.native_pair, self.emergency_pair, self.b5_native_pair
        if (type(self.family_uid) is not str or not self.family_uid.strip()
                or any(type(p) is not PairedEpisodeOutcome for p in pairs)
                or len({(p.episode_id, p.root_id, p.regime) for p in pairs}) != 1
                or self.native_pair.parent_safe != self.b5_native_pair.parent_safe
                or self.native_pair.candidate_safe != self.emergency_pair.candidate_safe):
            raise ValueError("inconsistent dual-reference episode")
        # Historical post-emergency reconciliations could set coupled=True.
        # Only the two direct outcomes of the applied-command audit qualify.
        for pair in pairs:
            receipt = pair.coupling
            reason = "applied_divergence" if receipt.diverged else "no_divergence"
            if receipt.coupled_through_divergence and receipt.reason != reason:
                raise ValueError("expected direct applied-command coupling")
        key = self.native_pair.episode_id, self.family_uid, self.native_pair.regime
        for atoms in (self.incremental_harm_atoms, self.native_harm_atoms, self.m_native_harm_atoms):
            if type(atoms) is not frozenset or any(
                    type(a) is not HarmAtom or (a.episode_id, a.family_uid, a.regime) != key for a in atoms):
                raise ValueError("expected immutable harm atoms bound to this family and episode")
        if (type(self.candidate_native_rescue) is not bool or self.candidate_native_rescue
                and (not _verified_win(self.native_pair) or self.native_harm_atoms)):
            raise ValueError("native rescue requires a verified harm-free native win")


@dataclass(frozen=True, slots=True)
class IncrementalOverlayCertificationVerdict(CertificationVerdict):
    incremental_harm_atoms: frozenset[HarmAtom]
    native_harm_atoms: frozenset[HarmAtom]
    m_native_harm_atoms: frozenset[HarmAtom]
    design_proof_token: str | None

    @property
    def extra_native_harm_atoms(self) -> frozenset[HarmAtom]:
        return self.native_harm_atoms - self.m_native_harm_atoms


def certify_incremental_overlay_policy(
    seal: PolicySeal, episodes: Iterable[DualReferenceEpisodeOutcome], *,
    delta_by_regime: Mapping[str, float], discovery_roots: Collection[str] = (),
    min_b5_retention: float = .70, harm_confidence: float = .995,
    efficacy_confidence: float = .975, exposure_confidence: float = .95,
    max_exposure_harm: float | None = None, coupling_guaranteed_by_design: bool = False,
    design_proof_token: str | None = None,
    expected_episode_ids: Collection[str] | None = None,
) -> IncrementalOverlayCertificationVerdict:
    """Certify incremental safety, efficacy and exposure against B0_emg.

    Family means determine superiority. Any incremental harm in a family
    counts against the regime bound. B5 retention stays native-relative on
    E and E_R, even when B0_emg already rescued the same episode. A design
    proof token identifies the caller's independent coupling proof. The
    required expected_episode_ids must come from the preassigned panel to
    detect missing trials even when all three arms are absent.
    """
    if type(seal) is not PolicySeal:
        raise TypeError("confirmation requires a complete policy seal")
    if coupling_guaranteed_by_design and (
            type(design_proof_token) is not str or not design_proof_token.strip()):
        raise ValueError("structural coupling requires a design proof token")
    if (not expected_episode_ids or isinstance(expected_episode_ids, str)
            or any(type(key) is not str or not key.strip() for key in expected_episode_ids)):
        raise ValueError("a nonempty expected episode panel is required")
    expected = frozenset(expected_episode_ids)
    if len(expected) != len(expected_episode_ids):
        raise ValueError("duplicate expected episode IDs")
    digest = seal.digest()
    emergency_rows, rescues, families = [], {}, {}
    family_counts = defaultdict(int)
    incremental, native, inherited = set(), set(), set()
    uncoupled = missing_native_atoms = False
    for row in episodes:
        if type(row) is not DualReferenceEpisodeOutcome or row.policy_seal_digest != digest:
            raise ValueError("dual-reference episode does not match the policy seal")
        base, emergency, b5 = row.native_pair, row.emergency_pair, row.b5_native_pair
        if families.setdefault(base.root_id, row.family_uid) != row.family_uid:
            raise ValueError("one confirmation root cannot represent multiple families")
        family_counts[row.family_uid, base.regime] += 1
        uncoupled |= any(not p.coupling.coupled_through_divergence for p in (base, emergency, b5))
        missing_native_atoms |= base.harm and not row.native_harm_atoms
        incremental.update(row.incremental_harm_atoms)
        native.update(row.native_harm_atoms)
        inherited.update(row.m_native_harm_atoms)
        emergency_rows.append(replace(
            emergency, root_id=row.family_uid, b5_rescued=False,
            protected_harm=emergency.protected_harm or bool(row.incremental_harm_atoms)))
        denominator = base.regime in ("E", "E_R") and b5.b5_rescued and _verified_win(b5)
        rescues[base.episode_id] = denominator, row.candidate_native_rescue
    if set(discovery_roots).intersection(families):
        raise ValueError("confirmation and discovery roots must be disjoint")
    if expected != rescues.keys():
        raise ValueError("dual-reference records do not cover the expected episode panel")
    verdict = _certify(
        seal, emergency_rows, delta_by_regime=delta_by_regime, protected_regimes=REGIMES,
        discovery_roots=discovery_roots, min_b5_retention=min_b5_retention,
        harm_confidence=harm_confidence, efficacy_confidence=efficacy_confidence,
        exposure_confidence=exposure_confidence, max_exposure_harm=max_exposure_harm,
        coupling_guaranteed_by_design=coupling_guaranteed_by_design, native_rescues=rescues,
    )
    failed = list(verdict.failed_gates)
    if any(len({family_counts[f, r] for r in REGIMES}) != 1 for f in set(families.values())):
        failed.append("panel_incomplete")
    if uncoupled and "uncoupled_pairs" not in failed:
        failed.append("uncoupled_pairs")
    if missing_native_atoms:
        failed.append("missing_native_harm_atoms")
    if not native <= inherited:
        failed.append("native_harm_containment")
    return IncrementalOverlayCertificationVerdict(
        not failed, digest, tuple(failed), verdict.regime_reports, verdict.exposure_bound,
        verdict.b5_retention, frozenset(incremental), frozenset(native), frozenset(inherited),
        design_proof_token,
    )


class PolicyRegistry:
    """In-memory release state keyed by the entire PolicySeal digest.

    Dependencies are previously registered policy digests. Re-registering a
    seal never clears quarantine, changes its dependencies or restores a
    revoked component. A revision must obtain its own confirmation verdict.
    """

    def __init__(self):
        self._seals: dict[str, PolicySeal] = {}
        self._status: dict[str, str] = {}
        self._dependencies: dict[str, frozenset[str]] = {}
        self._revoked: set[tuple[str, str]] = set()

    def register(self, seal: PolicySeal, *, dependencies: Iterable[str] = ()) -> str:
        if type(seal) is not PolicySeal:
            raise TypeError("registration requires a complete policy seal")
        digest = seal.digest()
        required = frozenset(dependencies)
        if digest in self._seals:
            if self._dependencies[digest] != required:
                raise ValueError("cannot change dependencies of a frozen revision")
            return digest
        if not required.issubset(self._seals):
            raise ValueError("unregistered policy dependency")
        if (self._revoked.intersection(seal.components)
                or any(self.status(d) in ("INVALIDATED", "QUARANTINED") for d in required)):
            raise ValueError("revoked dependency")
        self._seals[digest] = seal
        self._dependencies[digest] = required
        self._status[digest] = "REGISTERED"
        return digest

    def status(self, policy_digest: str) -> str:
        return self._status[policy_digest]

    def record_verdict(self, verdict: CertificationVerdict) -> None:
        digest = verdict.policy_digest
        if self.status(digest) not in ("REGISTERED", "CERTIFIED"):
            raise ValueError("revision is quarantined or invalidated")
        if not verdict.approved:
            self.quarantine(digest)
        elif verdict.failed_gates or any(self.status(d) != "CERTIFIED"
                                         for d in self._dependencies[digest]):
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
