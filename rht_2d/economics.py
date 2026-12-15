"""Ex-ante scheduling using only historical host measurements.

The controller has no arena, proposer or proof-graph handle. A rejection
changes scheduling only. Billing always belongs to the execution kernel.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable
from dataclasses import dataclass, field
from math import isfinite, sqrt

from .contracts import ArtifactHealthState, OptionStats


OptionKey = tuple[str, str, str, str, str, str]
_REPAIRS = {"probe_retry", "solver_repair", "probe_repair", "predicate_repair", "revision", "refinement"}
_AXES = (
    _REPAIRS | {"probe", "calibrate", "probe_upgrade", "compare_solvers"},
    {"none", "passive", "measured", "control"},
    {"IN_SUPPORT", "UNKNOWN_GRAY_ZONE", "OUT_OF_SUPPORT", "REFUTED_OUT_OF_BOUNDS"},
    {"unknown", "verified", "failed"},
    {state.value for state in ArtifactHealthState},
    {"low", "high"},
)


def _cost(value: float) -> float:
    if not isfinite(value) or value < 0:
        raise ValueError("Expected a finite nonnegative cost")
    return value


@dataclass(frozen=True)
class _History:
    count: int = 0
    utility: float = 0.0
    cost: float = 0.0

    def adding(self, utility: float, cost: float) -> _History:
        if not isfinite(utility):
            raise ValueError("Expected finite utility")
        return _History(self.count + 1, self.utility + utility, self.cost + _cost(cost))

    def means(self) -> tuple[float, float]:
        return self.utility / self.count, self.cost / self.count


@dataclass
class _Template:
    build_cost: float = 0.0
    net_gain: float = 0.0
    uses: int = 0
    failures: int = 0
    # Keep one-time opening costs separate from steady-state execution.
    transfer: dict[Hashable, _History] = field(default_factory=dict)
    comparator: dict[Hashable, _History] = field(default_factory=dict)
    context_failures: dict[Hashable, int] = field(default_factory=dict)

    @property
    def value(self) -> float:
        return self.net_gain - self.build_cost


class CostAwareController:
    """Bound exploration, then charge an uncertainty penalty on empirical gains."""

    def __init__(self, *, beta: float = 1.0, gamma: float = 0.95):
        if not 0 <= gamma <= 1 or not isfinite(beta) or beta < 0:
            raise ValueError("Invalid discount or uncertainty penalty")
        self.beta, self.gamma = beta, gamma
        self.stats: dict[OptionKey, OptionStats] = {}
        self._failed: dict[OptionKey, dict[str, None]] = defaultdict(dict)
        self._gain_m2: dict[OptionKey, float] = defaultdict(float)
        self.utility_scale: float | None = None
        self._baseline_count = self._baseline_successes = 0
        self._local: dict[Hashable, _History] = defaultdict(_History)
        self._templates: dict[str, _Template] = defaultdict(_Template)

    @staticmethod
    def key(operation_kind: str, evidence_availability: str = "none",
            support_class: str = "UNKNOWN_GRAY_ZONE", bridge_state: str = "unknown",
            artifact_health: str = "HEALTHY", uncertainty_bucket: str = "high") -> OptionKey:
        key = (operation_kind, evidence_availability, support_class, bridge_state,
               artifact_health, uncertainty_bucket)
        if any(value not in allowed for value, allowed in zip(key, _AXES, strict=True)):
            raise ValueError("Unknown inquiry category")
        return key

    def _bucket(self, key: OptionKey) -> OptionStats:
        if not isinstance(key, tuple) or len(key) != len(_AXES):
            raise ValueError("Expected a six-axis inquiry key")
        return self.stats.setdefault(self.key(*key), OptionStats())

    def observe_baseline(self, *, success: bool | None, utility: float) -> None:
        """Settle a production receipt, counting baseline trials only when scored."""
        if not isfinite(utility):
            raise ValueError("Expected finite utility")
        self.utility_scale = max(self.utility_scale or 0.0, utility)
        if success is not None:
            self._baseline_count += 1
            self._baseline_successes += int(success)

    def record(self, key: OptionKey, *, success: bool, delta_u: float, cost: float,
               digest: str = "") -> None:
        """Record one actual attempt against a frozen comparator."""
        if not isfinite(delta_u):
            raise ValueError("Expected a finite observed gain")
        stats = self._bucket(key)
        stats.observed_cost += _cost(cost)
        old_mean = stats.observed_utility_gain / max(1, stats.attempts)
        stats.attempts += 1
        stats.successes += int(success)
        stats.observed_utility_gain += delta_u
        new_mean = stats.observed_utility_gain / stats.attempts
        self._gain_m2[key] += (delta_u - old_mean) * (delta_u - new_mean)
        stats.last_failure_digest = None if success else digest or None
        if digest:
            failed = self._failed[key]
            failed.pop(digest, None)
            if not success:
                failed[digest] = None
                if len(failed) > 128:
                    del failed[next(iter(failed))]

    def record_downstream(self, key: OptionKey, savings: float) -> None:
        if not isfinite(savings):
            raise ValueError("Expected finite savings")
        stats = self._bucket(key)
        stats.downstream_uses += 1
        stats.downstream_savings += savings

    def _reuse_value(self, stats: OptionStats) -> float:
        return self.gamma * stats.downstream_savings / max(1, stats.downstream_uses)

    def safe_value(self, key: OptionKey) -> float:
        stats = self._bucket(key)
        n = max(1, stats.attempts)
        sigma = sqrt(max(0.0, self._gain_m2[key] / n))
        return ((stats.observed_utility_gain - stats.observed_cost) / n
                - self.beta * sigma + self._reuse_value(stats))

    def allow(self, key: OptionKey, *, digest: str = "", expected_cost: float | None = None,
              verified_action: bool = False, baseline_success: float | None = None) -> bool:
        """Check an optional purchase before spending. The digest covers evidence only."""
        stats = self._bucket(key)
        price = (stats.observed_cost / max(1, stats.attempts) if expected_cost is None
                 else _cost(expected_cost))
        stats.opportunities += 1
        if digest and digest in self._failed.get(key, ()):
            return False
        p = baseline_success
        if p is None and self._baseline_count >= 3:
            # Use the empirical rate once both outcomes have been observed.
            # At either boundary use the Laplace posterior predictive instead
            # of assigning zero probability to the unseen outcome.
            n, wins = self._baseline_count, self._baseline_successes
            p = wins / n if 0 < wins < n else (wins + 1) / (n + 2)
        if p is not None and not 0 <= p <= 1:
            raise ValueError("Invalid baseline probability")
        if verified_action and self._baseline_count >= 3 and p is not None and self.utility_scale is not None:
            if price > (1 - p) * self.utility_scale + self._reuse_value(stats):
                return False
        # A fresh witness may require a repair even after the exploration budget.
        if not verified_action and key[0] in _REPAIRS and digest and stats.last_failure_digest:
            return True
        return stats.attempts < 2 or self.safe_value(key) > 0

    def record_build(self, template_id: str, cost: float) -> None:
        self._templates[template_id].build_cost += _cost(cost)

    def record_local(self, *, utility: float, cost: float, context: Hashable = "default") -> None:
        self._local[context] = self._local[context].adding(utility, cost)

    def record_transfer(self, template_id: str, *, utility: float, cost: float,
                        local_utility: float | None = None, local_cost: float | None = None,
                        context: Hashable = "default", success: bool = True) -> None:
        """Compare with a scored local action or freeze the prior local receipt means.

        Without either comparator the use supplies a payoff sample only. Never
        impute a gain from an unavailable counterfactual.
        """
        if (local_utility is None) != (local_cost is None):
            raise ValueError("Local utility and cost must be supplied together")
        if local_utility is None and self._local[context].count:
            local_utility, local_cost = self._local[context].means()
        template = self._templates[template_id]
        updated = template.transfer.get(context, _History()).adding(utility, cost)
        if local_utility is not None and local_cost is not None:
            prior = template.comparator.get(context, _History())
            template.comparator[context] = prior.adding(local_utility, local_cost)
            template.net_gain += (utility - local_utility) - (cost - local_cost)
        template.transfer[context] = updated
        template.uses += 1
        if not success:
            template.failures += 1
            template.context_failures[context] = template.context_failures.get(context, 0) + 1

    def lifecycle_value(self, template_id: str) -> float:
        return self._templates[template_id].value

    def diagonal_gate(self, template_id: str, *, shift_risk: float | None = None,
                      context: Hashable = "default") -> str:
        template = self._templates[template_id]
        if template.comparator and template.uses and template.value < -0.5:
            return "demote_expensive"
        local = self._local.get(context)
        if not local or not local.count:
            local = template.comparator.get(context)
        if context not in template.transfer:
            return "allow_explore"
        if not local:
            history = template.transfer[context]
            if history.count < 2:
                return "allow_explore"
            u_t, c_t = history.means()
            risk = _cost(shift_risk or 0.0)
            if template.context_failures.get(context, 0) == 0 and u_t - c_t - risk > 0:
                return "allow_explore"
            return "demote_expensive"
        u_t, c_t = template.transfer[context].means()
        u_l, c_l = local.means()
        if shift_risk is None:
            shift_risk = template.failures / template.uses * (self.utility_scale or 0.0)
        q_transfer = u_t - c_t - _cost(shift_risk)
        q_local = u_l - c_l
        if c_t > 1.5 * c_l and q_transfer < q_local:
            return "demote_expensive"
        if q_transfer >= q_local:
            return "allow_positive"
        return "allow_explore" if template.transfer[context].count < 2 else "demote_expensive"
