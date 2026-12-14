"""External window accounting and local credit signals for RHT-2D.

Only a settled window contributes an external reward to the policy. Option
values, intervention diagnostics, asset values and HER are alternative views
of the evidence and must never be added to that reward.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import combinations
import math
from typing import Any

from .contracts import CounterexampleRecord, ExecutionReceipt, KleeneValue


def summarize_behavior(rows: list[dict]) -> dict:
    """Count realized behavior across memory organizations, including abstentions."""
    sources = Counter(row.get("evidence_source_class", "pure_passive") for row in rows)
    return {
        "evidence_source_counts": {kind: sources[kind] for kind in (
            "pure_passive", "historical_control", "fresh_control", "target_probe"
        )},
        "shadow_candidates_active": rows[-1].get("shadow_candidates_active", 0) if rows else 0,
        "destructive_single_sample_promotions": sum(
            row.get("destructive_single_sample_promotion", 0) for row in rows
        ),
        **{key: sum(row.get(key, 0) for row in rows) for key in (
            "shadow_promoted", "shadow_rejected", "resynthesis_count", "zero_new_evidence_revision_loops"
        )},
    }


def _nonnegative(x: float) -> float:
    if not math.isfinite(x) or x < 0:
        raise ValueError("expected a finite nonnegative cost or weight")
    return x


def _discount(x: float) -> float:
    if not 0 <= x <= 1:
        raise ValueError("discount must be in [0, 1]")
    return x


def external_window_payoff(
    utilities: Iterable[float],
    costs: Iterable[float],
    risk_losses: Iterable[float],
    gamma: float = 0.95,
    lambda_c: float = 1.0,
    lambda_r: float = 1.0,
) -> float:
    """Return G_tau. Enter all costs at one decision instant in the same row."""
    _discount(gamma)
    _nonnegative(lambda_c)
    _nonnegative(lambda_r)
    rows = zip(utilities, costs, risk_losses, strict=True)
    return math.fsum(
        gamma**t * (u - lambda_c * _nonnegative(c) - lambda_r * _nonnegative(loss))
        for t, (u, c, loss) in enumerate(rows)
    )


def external_advantage(actual_payoff: float, baseline_payoff: float) -> float:
    """The comparison is with the pre-proposal safe policy, even on falsification."""
    if not math.isfinite(actual_payoff) or not math.isfinite(baseline_payoff):
        raise ValueError("window payoffs must be finite")
    return actual_payoff - baseline_payoff


def compute_paired_advantage(
    actual_utility: float, actual_cost: float, baseline_utility: float, baseline_cost: float = 0.0,
) -> float:
    """Compare actual and frozen actions scored on the same episode, net of each policy's costs."""
    return external_advantage(
        actual_utility - _nonnegative(actual_cost),
        baseline_utility - _nonnegative(baseline_cost),
    )


def evaluate_option_nvoi(pre_value: float, post_value: float, step_costs: Iterable[float]) -> float:
    """Net information value of an entire experiment at one decision instant."""
    return post_value - pre_value - math.fsum(_nonnegative(c) for c in step_costs)


@dataclass(frozen=True)
class InquiryOptionRecord:
    option_id: str
    pre_value: float
    post_value: float
    step_costs: tuple[float, ...]

    @property
    def nvoi(self) -> float:
        return evaluate_option_nvoi(self.pre_value, self.post_value, self.step_costs)

    def q_value(self, gamma: float = 0.95, step_rewards: Iterable[float] | None = None) -> float:
        """Semi-Markov return for an option whose steps advance economic time."""
        rewards = (0.0,) * len(self.step_costs) if step_rewards is None else step_rewards
        running = external_window_payoff(rewards, self.step_costs, (0.0,) * len(self.step_costs), gamma)
        return running + gamma ** len(self.step_costs) * self.post_value


def grouped_counterfactual_shapley(
    player_groups: dict[str, list[str]],
    coalition_value_fn: Callable[[frozenset[str]], float],
) -> dict[str, float]:
    """Replay each coalition of *group IDs* once, splitting shares among members.

    Intended for local games with 6–8 independent interventions. A clone
    changes only the final split, never the set of replayed interventions.
    """
    groups = tuple(player_groups)
    n = len(groups)
    members = [p for group in groups for p in player_groups[group]]
    if any(not players for players in player_groups.values()) or len(set(members)) != len(members):
        raise ValueError("groups must be nonempty and their players disjoint")
    values = {
        frozenset(coalition): coalition_value_fn(frozenset(coalition))
        for size in range(n + 1)
        for coalition in combinations(groups, size)
    }
    shares = {}
    for group, players in player_groups.items():
        share = math.fsum(
            (values[others | {group}] - value) / (n * math.comb(n - 1, len(others)))
            for others, value in values.items() if group not in others
        )
        for player in players:
            shares[player] = share / len(players)
    return shares


@dataclass(frozen=True)
class DiagnosticProbe:
    """Each fault state maps to a deterministic observation or a likelihood row.

    A state may itself be a joint fault set, e.g. frozenset({"A", "B"}).
    """

    probe_id: str
    cost: float
    outcomes: Mapping[Hashable, Hashable | Mapping[Hashable, float]]


def _check_distribution(probs: Mapping[Hashable, float]) -> None:
    if not math.isclose(math.fsum(_nonnegative(p) for p in probs.values()), 1.0):
        raise ValueError("probabilities must sum to one")


def select_diagnostic_probe_by_voi(
    belief_probs: Mapping[Hashable, float],
    candidate_probes: Iterable[DiagnosticProbe],
    repair_value_fn: Callable[[dict[Hashable, float]], float],
    lambda_c: float = 1.0,
) -> list[tuple[str, float]]:
    """Rank (probe ID, net VoI) best first, retaining negative scores for audit.

    repair_value_fn returns the optimal repair value under a belief. Zero
    probability states remain in each posterior for a consistent action set.
    """
    _nonnegative(lambda_c)
    _check_distribution(belief_probs)
    before = repair_value_fn(dict(belief_probs))
    ranking = []
    for probe in candidate_probes:
        joint = defaultdict(dict)
        for state, prior in belief_probs.items():
            if not prior:
                continue
            outcome = probe.outcomes[state]
            row = outcome if isinstance(outcome, Mapping) else {outcome: 1.0}
            _check_distribution(row)
            for obs, likelihood in row.items():
                weight = prior * likelihood
                if weight:
                    joint[obs][state] = weight
        expected = 0.0
        for weights in joint.values():
            mass = math.fsum(weights.values())
            posterior = {s: weights.get(s, 0.0) / mass for s in belief_probs}
            expected += mass * repair_value_fn(posterior)
        ranking.append((probe.probe_id, expected - before - lambda_c * _nonnegative(probe.cost)))
    return sorted(ranking, key=lambda item: (-item[1], item[0]))


@dataclass
class AssetLedgerEntry:
    """One aggregate marginal contribution per economic time step after build."""

    asset_id: str
    build_step: int
    build_cost: float
    _uses: dict[int, tuple[float, float, float]] = field(default_factory=dict, init=False)

    def record_use(
        self, step: int, delta_utility: float = 0.0, delta_cost: float = 0.0, maintenance_cost: float = 0.0
    ) -> None:
        """Positive delta_cost denotes a saving relative to operating without the asset."""
        if step <= self.build_step or step in self._uses:
            raise ValueError("each contribution needs a unique step after asset construction")
        self._uses[step] = (delta_utility, delta_cost, _nonnegative(maintenance_cost))

    def value(self, as_of: int | None = None, gamma: float = 0.95, lambda_c: float = 1.0) -> float:
        _discount(gamma)
        _nonnegative(lambda_c)
        if as_of is not None and as_of < self.build_step:
            return 0.0
        return -_nonnegative(self.build_cost) + math.fsum(
            gamma ** (step - self.build_step) * (du + lambda_c * dc - maintenance)
            for step, (du, dc, maintenance) in self._uses.items()
            if as_of is None or step <= as_of
        )


def nogood_pruning_dividend(
    baseline_expected_verify_cost: float, actual_verify_cost: float, false_prune_loss: float
) -> float:
    """Net saving for one baseline opportunity, regardless of candidate multiplicity."""
    return (
        _nonnegative(baseline_expected_verify_cost)
        - _nonnegative(actual_verify_cost)
        - _nonnegative(false_prune_loss)
    )


def classify_horizontal_failure(
    support_status: str, *, bridge_ok: bool | KleeneValue = True, kq_collision: bool = False
) -> str:
    """Triage a failed deployment using SupportEnvelope.classify.

    Gray-zone deployment is a routing violation even when its bridge also
    failed. An in-support collision reopens vertical inquiry before revision.
    """
    if support_status == "UNKNOWN_GRAY_ZONE":
        return "gray_zone_routing_violation"
    if bridge_ok is False or bridge_ok == KleeneValue.FALSE:
        return "bridge_mismatch"
    if bridge_ok is not True and bridge_ok != KleeneValue.TRUE:
        raise ValueError("resolve bridge uncertainty before assigning blame")
    if support_status in ("OUT_OF_SUPPORT", "REFUTED_OUT_OF_BOUNDS"):
        return "guard_overreach"
    if support_status != "IN_SUPPORT":
        raise ValueError(f"unknown support status {support_status!r}")
    return "kq_in_support_collision" if kq_collision else "mechanism_failure"


def her_relabel_record(kind: str, verification: ExecutionReceipt) -> dict[str, Any]:
    """Relabel the verified claim in a receipt's {kind, claim, verified} output.

    Successful code execution alone gives no evidence that a subgoal held.
    """
    if kind not in {"subscope", "necessary_condition", "lemma"}:
        raise ValueError("HER only accepts a subscope, necessary condition or lemma")
    evidence = verification.output
    if (
        not verification.passed or verification.error_kind != "none"
        or not isinstance(evidence, dict) or evidence.get("verified") is not True
        or evidence.get("kind") != kind or not evidence.get("claim")
    ):
        raise ValueError("the subgoal needs successful verification")
    return {
        "kind": kind,
        "receipt_id": verification.receipt_id,
        "claim": deepcopy(evidence["claim"]),
        "external_utility": 0.0,
    }


@dataclass(frozen=True)
class WindowCredit:
    window_id: str
    baseline_payoff: float
    actual_payoff: float
    action: str
    family: str | None
    regime: str
    regime_count: int
    detector_id: str | None
    detector_diagnostic_score: float | None

    @property
    def advantage(self) -> float:
        return external_advantage(self.actual_payoff, self.baseline_payoff)


class CreditLedger2D:
    """Append-only evidence snapshots and once-only, baseline-anchored settlements.

    Freeze the expected payoff of the cached safe action before generating
    proposals. Settle the *joint* action (including all proposal and probe
    costs) once. Regime IDs are inferred policy contexts, independent of
    economic step numbers and evidence timestamps.
    """

    def __init__(
        self,
        gamma: float = 0.95,
        policy_decay: float = 0.95,
        lambda_c: float = 1.0,
        context_similarity: Callable[[str, str], float] | None = None,
    ):
        self.gamma = _discount(gamma)
        self.policy_decay = _discount(policy_decay)
        self.lambda_c = _nonnegative(lambda_c)
        self.context_similarity = context_similarity or (lambda current, past: float(current == past))
        self.assets: dict[str, AssetLedgerEntry] = {}
        self._facts: list[ExecutionReceipt | CounterexampleRecord] = []
        self._baselines: dict[str, float] = {}
        self._settled: dict[str, WindowCredit] = {}
        self._counts: Counter[str] = Counter()

    def record_fact(self, fact: ExecutionReceipt | CounterexampleRecord) -> None:
        self._facts.append(deepcopy(fact))

    @property
    def facts(self) -> tuple[ExecutionReceipt | CounterexampleRecord, ...]:
        # Frozen receipts can still contain nested mutable dictionaries.
        return deepcopy(tuple(self._facts))

    def asset_value(self, asset_id: str, as_of: int | None = None) -> float:
        return self.assets[asset_id].value(as_of, self.gamma, self.lambda_c)

    def freeze_baseline(self, window_id: str, baseline_payoff: float) -> None:
        if window_id in self._baselines:
            raise ValueError("baseline already frozen")
        if not math.isfinite(baseline_payoff):
            raise ValueError("baseline payoff must be finite")
        self._baselines[window_id] = baseline_payoff

    def settle_window(
        self,
        window_id: str,
        actual_payoff: float,
        *,
        action: str,
        regime: str,
        family: str | None = None,
        detector_id: str | None = None,
        detector_diagnostic_score: float | None = None,
        baseline_true_utility: float | None = None,
    ) -> WindowCredit:
        """Use a paired score for the frozen, zero-cost action when available.

        The pre-proposal estimate stays frozen even when the scorer can
        evaluate that action on the committed episode.
        """
        if window_id not in self._baselines or window_id in self._settled:
            raise ValueError("settlement requires an open window with a frozen baseline")
        baseline = self._baselines[window_id] if baseline_true_utility is None else baseline_true_utility
        if not math.isfinite(baseline):
            raise ValueError("baseline payoff must be finite")
        if not math.isfinite(actual_payoff):
            raise ValueError("actual payoff must be finite")
        if detector_diagnostic_score is not None:
            if not detector_id or not math.isfinite(detector_diagnostic_score):
                raise ValueError("diagnostic feedback needs a detector and a finite score")
        self._counts[regime] += 1
        record = WindowCredit(
            window_id, baseline, actual_payoff, action, family,
            regime, self._counts[regime], detector_id, detector_diagnostic_score,
        )
        self._settled[window_id] = record
        return record

    @property
    def settlements(self) -> tuple[WindowCredit, ...]:
        return tuple(self._settled.values())

    def policy_weight(self, record: WindowCredit, current_regime: str) -> float:
        similarity = _nonnegative(self.context_similarity(current_regime, record.regime))
        age = self._counts[record.regime] - record.regime_count
        return similarity * self.policy_decay**age

    def detector_score(self, detector_id: str, regime: str) -> float | None:
        """Local diagnostic accuracy, never an input to external policy returns."""
        total = mass = 0.0
        for record in self._settled.values():
            if record.detector_id == detector_id and record.detector_diagnostic_score is not None:
                weight = self.policy_weight(record, regime)
                total += weight * record.detector_diagnostic_score
                mass += weight
        return total / mass if mass else None

    def score_action(
        self, action: str, regime: str, *, family: str | None = None,
        beta: float = 1.0, prior_strength: float = 1.0,
    ) -> float:
        """Contextual UCB with a bounded prior from sibling options.

        Set beta=0 to query the expected external advantage alone. Each
        sibling contributes only to the prior, never to direct observations.
        """
        _nonnegative(beta)
        _nonnegative(prior_strength)
        total = mass = sibling_total = sibling_mass = context_mass = 0.0
        for record in self._settled.values():
            weight = self.policy_weight(record, regime)
            context_mass += weight
            if record.action == action:
                total += weight * record.advantage
                mass += weight
            elif family is not None and family == record.family:
                sibling_total += weight * record.advantage
                sibling_mass += weight
        if sibling_mass:
            strength = min(prior_strength, sibling_mass)
            total += strength * (sibling_total / sibling_mass)
            mass += strength
        mean = total / mass if mass else 0.0
        return mean + beta * math.sqrt(2 * math.log1p(context_mass) / (1 + mass))


def compute_dual_axis_synergy(
    f00: float, f10: float, f01: float, f11: float, f11_no_diag: float | None = None
) -> dict[str, float]:
    """Report diagonal transfer value only when local reinvention was measured."""
    interaction = f11 - f10 - f01 + f00
    result = {
        "I_VH": interaction,
        "phi_V": f10 - f00 + interaction / 2,
        "phi_H": f01 - f00 + interaction / 2,
    }
    if f11_no_diag is not None:
        result["Delta_D"] = f11 - f11_no_diag
    return result


def compute_distinguish_cost_delta(kappa_before: float, kappa_after: float) -> dict[str, Any]:
    """Positive delta means cheaper discrimination. Two blind spots give zero gain."""
    if not (kappa_before >= 0 and kappa_after >= 0):
        raise ValueError("distinguishing costs must be nonnegative or positive infinity")
    return {
        "delta_kappa": 0.0 if kappa_before == kappa_after else kappa_before - kappa_after,
        "became_distinguishable": math.isinf(kappa_before) and math.isfinite(kappa_after),
        "became_indistinguishable": math.isfinite(kappa_before) and math.isinf(kappa_after),
    }


def compute_synergy_metrics(
    f00: float, f10: float, f01: float, f11: float, f11_local: float | None = None,
    *, kappa_before: float | None = None, kappa_after: float | None = None,
) -> dict[str, Any]:
    """Track 1 summary. Kappa requires paired experiment costs in addition to payoffs."""
    metrics = compute_dual_axis_synergy(f00, f10, f01, f11, f11_local)
    if f11_local is not None:
        metrics["I_local"] = f11_local - f10 - f01 + f00
    if kappa_before is not None and kappa_after is not None:
        metrics.update(compute_distinguish_cost_delta(kappa_before, kappa_after))
    elif kappa_before is not None or kappa_after is not None:
        raise ValueError("supply both distinguishing costs")
    return metrics
