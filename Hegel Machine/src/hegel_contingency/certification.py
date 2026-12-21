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
from dataclasses import dataclass
from math import expm1, fsum, log, log1p, sqrt
from statistics import stdev

from .contracts import _digest
from .receipts import EpisodeCouplingOutcome
from .seal import PARTS, PolicySeal


REGIMES = ("E", "N", "R", "E_R", "T")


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


def _report(regime: str, rows: list[PairedEpisodeOutcome], confidence: float,
            limit: float) -> RegimeCertificationReport:
    wins = set()
    losses = frozenset(e.episode_id for e in rows if e.loss)
    retained_b5_rescues = 0
    by_root = defaultdict(list)
    for e in rows:
        verified_win = (e.win and e.coupling.coupled_through_divergence
                        and e.coupling.diverged and not e.harm)
        if verified_win:
            wins.add(e.episode_id)
            retained_b5_rescues += int(e.b5_rescued)
        by_root[e.root_id].append(int(verified_win) - int(e.loss))
    changes = [sum(values) / len(values) for values in by_root.values()]
    n = len(changes)
    delta = fsum(changes) / n if n else None
    se = stdev(changes) / sqrt(n) if n > 1 else None
    # Each root mean lies in [-1, 1]. One-sided Hoeffding limits remain
    # conservative even when the observed cluster variance vanishes.
    lower, upper = -1., 1.
    if n:
        radius = sqrt(-2 * log1p(-confidence) / n)
        lower, upper = max(-1., delta - radius), min(1., delta + radius)
    # Any harm in a family upper-bounds that family's fraction of losses.
    harmed = len({e.root_id for e in rows if e.harm})
    return RegimeCertificationReport(
        regime, len(rows), n, frozenset(wins), losses, delta, se, lower, upper,
        sum(e.harm for e in rows), harmed, clopper_pearson_upper(harmed, n, confidence), limit,
        len(wins), sum(e.b5_rescued for e in rows), retained_b5_rescues,
    )


def _exposure(rows: Collection[PairedEpisodeOutcome], confidence: float, *,
              coupling_guaranteed_by_design: bool) -> ExposureBoundResult:
    roots = {e.root_id for e in rows}
    failed = {e.root_id for e in rows if not e.coupling.coupled_through_divergence}
    exposed = {e.root_id for e in rows if e.coupling.diverged} - failed
    harmed = {e.root_id for e in rows if e.harm}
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
    """
    if type(seal) is not PolicySeal:
        raise TypeError("confirmation requires a complete policy seal")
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
        report = reports[r] = _report(r, subset, confidence, delta_by_regime[r])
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

    exposure = _exposure(rows, joint_confidence,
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
    return CertificationVerdict(not failed, seal.digest(), tuple(failed), reports, exposure, retention)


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
