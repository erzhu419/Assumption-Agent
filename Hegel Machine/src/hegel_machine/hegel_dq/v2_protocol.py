"""Offline v2 decision, prediction, acquisition and evaluation contracts.

As in v1, True denotes a qualified sample. Probabilities in the action
contract are for the complementary event (disqualification).
"""

from __future__ import annotations

import math
import os
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.special import betaincinv


@dataclass(frozen=True)
class ActionDecision:
    decision: Literal["accept", "reject", "defer"]
    p_disqualified: float
    slack_interval: tuple[float, float]
    decision_time: float
    fail_closed_fallback: bool = False

    def __post_init__(self):
        lo, hi = self.slack_interval
        if (
            self.decision not in ("accept", "reject", "defer")
            or not 0 <= self.p_disqualified <= 1
            or not lo <= hi
            or not math.isfinite(self.decision_time)
        ):
            raise ValueError("Invalid action, probability, slack interval or decision time")


@dataclass(frozen=True)
class ExplanationReport:
    family: str
    kinetic_estimate: dict[str, tuple[float, float]]
    fixture_state: dict[str, float]
    structural_adequate: bool
    abstained: bool = False


@dataclass(frozen=True)
class PredictiveCommitment:
    target_intervention: str
    signed_intervals: dict[str, tuple[float, float]]
    falsifier: str
    preserved_limiting_case: str

    def __post_init__(self):
        if any(not lo <= hi for lo, hi in self.signed_intervals.values()):
            raise ValueError("Invalid predictive interval")


@dataclass(frozen=True)
class TransferPlan:
    affected_siblings: tuple[int, ...]
    unchanged_siblings: tuple[int, ...]
    predicted_actions: dict[int, str]
    changed_premises: tuple[str, ...]
    validity_window: float

    def __post_init__(self):
        if set(self.affected_siblings).intersection(self.unchanged_siblings):
            raise ValueError("A sibling cannot be both affected and unchanged")
        if not self.validity_window >= 0:
            raise ValueError("Invalid transfer lifetime")


@dataclass(frozen=True)
class V2Verdict:
    actions: tuple[ActionDecision, ...]
    explanations: tuple[ExplanationReport, ...]
    commitments: tuple[PredictiveCommitment, ...]
    transfer: TransferPlan | None
    cost_breakdown: dict[str, float]


TARIFFS = ((1.0, 1.0, 0.25), (5.0, 1.0, 0.25), (10.0, 1.0, 0.25))


def _check_costs(*costs):
    if any(not math.isfinite(c) or c < 0 for c in costs):
        raise ValueError("Costs must be finite and nonnegative")


def decide_from_uncertainty_set(
    slack_lower: float,
    slack_upper: float,
    p_disq: float,
    decision_time: float,
    c_fa=1.0,
    c_fr=1.0,
    c_d=0.25,
    *,
    bayes=False,
) -> ActionDecision:
    """Apply a strict sign certificate, or explicitly choose posterior Bayes risk.

    The robust rule defers on contact with zero. Bayes ties favour deferral
    when optimal, then rejection. Neither rule requires a mechanism claim.
    """
    _check_costs(c_fa, c_fr, c_d)
    if bayes:
        accept, reject = c_fa * p_disq, c_fr * (1 - p_disq)
        if c_d <= min(accept, reject):
            decision = "defer"
        else:
            decision = "accept" if accept < reject else "reject"
    else:
        decision = "accept" if slack_lower > 0 else "reject" if slack_upper < 0 else "defer"
    return ActionDecision(decision, p_disq, (slack_lower, slack_upper), decision_time)


@dataclass(frozen=True)
class ChronologicalProbeEvent:
    probe: str
    indices: tuple[int, ...]
    acquisition_time: float
    availability_time: float
    cost_components: dict[str, float]
    evidence_id: str
    shared_scope: tuple[int, ...]
    expiry_time: float
    parent_state_hash: str
    deadline: float


class ChronologicalChannel:
    """Evaluator-owned append-only receipts for one campaign.

    Log a local measurement with its indices, or a shared measurement with
    empty indices and an explicit scope. Every acquisition is charged once,
    including failed sessions. The channel owns copies of receipts and
    readings and never carries a handle to the full archive.
    """

    _components = ("acquisition", "delay", "compute", "calls")

    def __init__(self):
        self._clock = -math.inf
        self._log = {}
        self._invalid = set()

    @property
    def events(self) -> tuple[ChronologicalProbeEvent, ...]:
        return tuple(deepcopy(event) for event, _ in self._log.values())

    @property
    def cost_breakdown(self) -> dict[str, float]:
        return {
            key: math.fsum(e.cost_components.get(key, 0.0) for e, _ in self._log.values())
            for key in self._components
        }

    def log(self, event: ChronologicalProbeEvent, value, *, valid=True):
        if not event.evidence_id or event.evidence_id in self._log:
            raise ValueError("Missing or duplicate evidence ID")
        if not event.probe or not event.parent_state_hash:
            raise ValueError("Missing probe or parent state")
        if bool(event.indices) == bool(event.shared_scope):
            raise ValueError("Specify local indices or a nonempty shared scope")
        scope = event.indices or event.shared_scope
        if len(set(scope)) != len(scope) or any(
            not isinstance(i, (int, np.integer)) or i < 0 for i in scope
        ):
            raise ValueError("Invalid sibling scope")
        if (
            not math.isfinite(event.acquisition_time)
            or not math.isfinite(event.availability_time)
            or not self._clock <= event.acquisition_time <= event.availability_time
            or math.isnan(event.deadline)
            or math.isnan(event.expiry_time)
        ):
            raise ValueError("Invalid or backdated acquisition")
        if event.cost_components.keys() - self._components:
            raise ValueError("Unknown cost component")
        _check_costs(*event.cost_components.values())
        self._log[event.evidence_id] = deepcopy(event), deepcopy(value)
        self._clock = event.acquisition_time
        if not isinstance(valid, (bool, np.bool_)) or not valid or value is None:
            self.invalidate(event.evidence_id)

    def invalidate(self, evidence_id: str):
        if evidence_id not in self._log:
            raise ValueError("Unlogged evidence")
        self._invalid.add(evidence_id)

    def read(self, evidence_id: str, decision_time: float, index=None, *, parent_state_hash=None):
        if evidence_id not in self._log:
            raise ValueError("Unlogged evidence")
        event, value = self._log[evidence_id]
        if not math.isfinite(decision_time) or decision_time < self._clock:
            raise ValueError("Invalid or backdated decision")
        # Failed requests also consume time. An expired session cannot be
        # revived by retrying the read with an earlier decision timestamp.
        self._clock = decision_time
        if decision_time < event.availability_time:
            raise ValueError("Evidence is not yet available")
        if decision_time > min(event.expiry_time, event.deadline):
            raise ValueError("Expired evidence or missed deadline")
        if evidence_id in self._invalid:
            raise ValueError("Invalidated evidence")
        if parent_state_hash is not None and parent_state_hash != event.parent_state_hash:
            raise ValueError("Evidence belongs to a different parent state")
        if event.shared_scope or index is not None:
            if index not in (event.shared_scope or event.indices):
                raise ValueError("Sibling outside evidence scope")
        return deepcopy(value)


def _qualified(y_true):
    if not isinstance(y_true, (bool, np.bool_)):
        raise ValueError("Score only adjudicated Boolean outcomes")
    return bool(y_true)


def action_loss(decision, y_true, c_fa=1.0, c_fr=1.0, c_d=0.25) -> float:
    """Loss on an eligible decision, where True means qualified."""
    _check_costs(c_fa, c_fr, c_d)
    y = _qualified(y_true)
    if isinstance(decision, ActionDecision):
        decision = decision.decision
    if decision == "defer":
        return c_d
    if decision == "accept":
        return 0.0 if y else c_fa
    if decision == "reject":
        return c_fr if y else 0.0
    raise ValueError("Unknown action")


def multi_tariff_loss(decision, y_true) -> tuple[float, ...]:
    return tuple(action_loss(decision, y_true, *costs) for costs in TARIFFS)


def serious_false_acceptance_rate(actions, y_true) -> float | None:
    """Fraction accepted among disqualified samples, including deferrals."""
    negative = [
        a.decision if isinstance(a, ActionDecision) else a
        for a, y in zip(actions, y_true, strict=True)
        if y is not None and not _qualified(y)
    ]
    return negative.count("accept") / len(negative) if negative else None


def matched_coverage_risk(actions, y_true, coverage, c_fa=1.0, c_fr=1.0) -> float:
    """Conditional risk after retaining the most confident covered decisions.

    Coverage is relative to all adjudicated samples. Uniformly thinning ties
    at the cutoff avoids making the result depend on presentation order.
    """
    pairs = [(a, y) for a, y in zip(actions, y_true, strict=True) if y is not None]
    groups = {}
    for a, y in pairs:
        if a.decision != "defer":
            confidence = a.p_disqualified if a.decision == "reject" else 1 - a.p_disqualified
            groups.setdefault(confidence, []).append(action_loss(a, y, c_fa, c_fr))
    covered = sum(map(len, groups.values()))
    if not pairs or not 0 < coverage <= covered / len(pairs):
        raise ValueError("Coverage must be positive and attainable")
    k = remaining = min(coverage * len(pairs), covered)
    total = 0.0
    for _, losses in sorted(groups.items(), reverse=True):
        take = min(remaining, len(losses))
        total += take * math.fsum(losses) / len(losses)
        remaining -= take
        if not remaining:
            break
    return total / k


def clopper_pearson_upper(errors: int, n: int, confidence=0.95) -> float:
    """One-sided exact binomial upper confidence limit."""
    if not (
        isinstance(errors, (int, np.integer))
        and isinstance(n, (int, np.integer))
        and n > 0
        and 0 <= errors <= n
    ):
        raise ValueError("Expected integer counts with 0 <= errors <= n and n positive")
    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence level")
    if errors == 0:
        return -math.expm1(math.log1p(-confidence) / n)
    return 1.0 if errors == n else float(betaincinv(errors + 1, n - errors, confidence))


def paired_cluster_bootstrap(left, right, clusters, *, draws=2000, seed=20261218) -> dict:
    """Paired difference of observation means with whole-cluster resampling."""
    totals, sizes = Counter(), Counter()
    for a, b, key in zip(left, right, clusters, strict=True):
        totals[key] += float(a) - float(b)
        sizes[key] += 1
    n = len(totals)
    if not n or draws < 1 or not all(map(math.isfinite, totals.values())):
        raise ValueError("Require finite pairs, clusters and positive draws")
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    replicates = (weights @ list(totals.values())) / (weights @ list(sizes.values()))
    return {
        "estimate": math.fsum(totals.values()) / sum(sizes.values()),
        "ci95": np.quantile(replicates, [0.025, 0.975]).tolist(),
        "clusters": n,
        "draws": draws,
    }


def _event_brier(probability, event):
    if not 0 <= probability <= 1:
        raise ValueError("Expected a probability")
    return (float(probability) - bool(event)) ** 2


def brier_score(p_disqualified: float, y_true: bool) -> float:
    return _event_brier(p_disqualified, not _qualified(y_true))


def interval_coverage(commitment: PredictiveCommitment, observed: dict[str, float]) -> float:
    """Score all committed observables. Missing measurements count as misses."""
    bounds = commitment.signed_intervals
    if not bounds:
        raise ValueError("No committed intervals")
    return sum(
        k in observed and math.isfinite(observed[k]) and lo <= observed[k] <= hi
        for k, (lo, hi) in bounds.items()
    ) / len(bounds)


def score_commitment(commitment, observed, p_positive) -> dict:
    """Use separately committed sign probabilities, never inferred from intervals."""
    if not commitment.signed_intervals or p_positive.keys() != commitment.signed_intervals.keys():
        raise ValueError("Require a sign probability for every committed variable")
    if any(k not in observed or not math.isfinite(observed[k]) for k in p_positive):
        raise ValueError("Brier scoring requires adjudicated signs")
    scores = [_event_brier(p, observed[k] > 0) for k, p in p_positive.items()]
    return {
        "brier": math.fsum(scores) / len(scores),
        "interval_coverage": interval_coverage(commitment, observed),
    }


def dev_data_dir(data_dir=None) -> Path:
    """Resolve the offline data root in an ordinary checkout or linked worktree."""
    explicit = data_dir or os.environ.get("HEGEL_DQ_DATA_DIR")
    if explicit:
        return Path(explicit)
    checkout = Path(__file__).resolve().parents[4]
    local = checkout / "data" / "hegel_dq"
    if not local.is_dir() and checkout.parent.name == ".worktrees":
        return checkout.parent.parent / "data" / "hegel_dq"
    return local


def decompose_v1_domain(benchmark) -> dict:
    """Replay the frozen blind evaluator and express v1 loss in quarter units."""
    from .comparators import COMPARATORS, MENUS, calibrate
    from .run_phase1_dev import FULL, HORIZ, NEITHER, VERT, _counts, _validate_dev, evaluate

    _validate_dev(benchmark)
    domain = benchmark.domain
    calibration = calibrate(domain, benchmark.calibration)
    totals, strata = {}, {}
    for cls in COMPARATORS:
        arm, name = cls(), cls.__name__
        total = Counter()
        for episode in benchmark.episodes:
            verdict, ledger = evaluate(arm, domain, calibration, episode)
            counts = _counts(episode, verdict, ledger)
            counts["loss_quarters"] = 4 * counts.pop("loss")
            counts["false_reject"] = counts["wrong"] - counts["serious"]
            counts["eligible_defers"] = counts["eligible"] - counts["covered"]
            for action, label in (("accept", True), ("reject", False), ("defer", None)):
                counts[action] = verdict.decisions.count(label)
            for probe in MENUS[domain]:
                counts[f"cost_{probe}"] = sum(r["cost"] for r in ledger if r["probe"] == probe)
            if any(v != int(v) for v in counts.values()):
                raise ValueError("Non-integral v1 decomposition")
            row = {k: int(v) for k, v in counts.items()}
            strata.setdefault(episode.stratum, {}).setdefault(name, Counter()).update(row)
            total.update(row)
        totals[name] = dict(total)
    scored = totals[FULL]["scored"]
    contributions = {
        stratum: (
            rows[HORIZ]["loss_quarters"]
            + rows[VERT]["loss_quarters"]
            - rows[FULL]["loss_quarters"]
            - rows[NEITHER]["loss_quarters"]
        )
        for stratum, rows in strata.items()
    }
    return {
        "totals": totals,
        "by_stratum": {
            key: {arm: dict(row) for arm, row in rows.items()} for key, rows in strata.items()
        },
        "interaction_quarters_by_stratum": contributions,
        "I_HV": sum(contributions.values()) / (4 * scored),
    }


def decompose_v1_dev_report(data_dir=None) -> dict:
    """Read only the existing calibration/dev bank. Never generate a cache."""
    from threadpoolctl import threadpool_limits

    from .coupled_benchmark import build_benchmarks

    root = dev_data_dir(data_dir)
    bank = root / "derived" / f"phase1_dev_dfn_v1_{version('pybamm')}.json"
    if not bank.is_file():
        raise FileNotFoundError(bank)
    with threadpool_limits(limits=1):
        domains = {b.domain: decompose_v1_domain(b) for b in build_benchmarks(root)}
    return {"split": "dev", "domains": domains}
