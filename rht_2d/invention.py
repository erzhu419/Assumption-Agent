"""Decision identifiability, option arbitration and counterexample compilation."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from itertools import combinations
from math import inf, isfinite
from typing import Any, Literal

from rht_2d.contracts import ExecutionReceipt, PermissionTier, ProbeResult

Predicate = Callable[[Any], Any]


def _regret_rows(utilities: dict[str, dict[str, float]]) -> list[dict[str, float]]:
    if not utilities or not all(utilities.values()):
        raise ValueError("At least one rival and one action are required")
    actions = next(iter(utilities.values())).keys()
    rows = []
    for row in utilities.values():
        if row.keys() != actions or not all(map(isfinite, row.values())):
            raise ValueError("Each rival must give finite utilities for the same actions")
        best = max(row.values())
        if not isfinite(best - min(row.values())):
            raise ValueError("Regret exceeds the numerical range")
        rows.append({a: best - value for a, value in row.items()})
    return rows


def _worst_regrets(rows: list[dict[str, float]]) -> dict[str, float]:
    return {a: max(row[a] for row in rows) for a in rows[0]}


def compute_minimax_decision_regret(
    rival_utilities: dict[str, dict[str, float]],
) -> tuple[float, str]:
    """Return pure minimax regret and the lexicographically first minimizer."""
    worst = _worst_regrets(_regret_rows(rival_utilities))
    return min((loss, action) for action, loss in worst.items())


def compute_decision_regret(
    rivals: Iterable[str], actions: Iterable[str], utility_fn: Callable[[str, str], float],
) -> tuple[float, str]:
    """Evaluate the same criterion directly from a utility function."""
    actions = tuple(actions)
    return compute_minimax_decision_regret(
        {r: {a: utility_fn(r, a) for a in actions} for r in rivals}
    )


def compute_randomized_decision_regret(
    rival_utilities: dict[str, dict[str, float]],
) -> tuple[float, dict[str, float]]:
    """Optional mixed-policy check for small games, separate from pure execution.

    For positive regret set x = policy / regret. Maximize sum(x) subject to
    R x <= 1 and x >= 0, where R contains the per-rival regrets. The identity
    slack basis starts feasible. Rational pivots and Bland's rule handle ties.
    """
    rows = _regret_rows(rival_utilities)
    actions = sorted(rows[0])
    for a in actions:
        if all(row[a] == 0 for row in rows):
            return 0.0, {a: 1.0}

    n, m = len(actions), len(rows)
    basis = list(range(n, n + m))
    tableau = [
        [Fraction(row[a]) for a in actions] + [Fraction(i == j) for j in range(m)] + [Fraction(1)]
        for i, row in enumerate(rows)
    ]
    objective = [Fraction(-1)] * n + [Fraction(0)] * (m + 1)
    while True:
        entering = next((j for j, v in enumerate(objective[:-1]) if v < 0), None)
        if entering is None:
            break
        _, _, i = min(
            (row[-1] / row[entering], basis[k], k)
            for k, row in enumerate(tableau) if row[entering] > 0
        )
        pivot = [v / tableau[i][entering] for v in tableau[i]]
        for row in [*tableau, objective]:
            factor = row[entering]
            if factor and row is not tableau[i]:
                row[:] = [v - factor * p for v, p in zip(row, pivot)]
        tableau[i], basis[i] = pivot, entering
    total = objective[-1]
    return float(1 / total), {
        actions[j]: float(row[-1] / total)
        for j, row in zip(basis, tableau) if j < n and row[-1] > 0
    }


@dataclass(frozen=True)
class ArbitrationOption:
    """A candidate with externally assessed admissibility and net economic value.

    Cost constrains feasibility. Q_ext already includes the expected costs.
    An inquiry may represent an entire multi-step or transferred option.
    """

    name: str
    kind: Literal["execute", "inquiry", "invention", "revision", "abstain"] = "inquiry"
    q_ext: float = 0.0
    explore: float = 0.0
    delta_l_model: float = 0.0
    cost: float = 0.0
    separates_rivals: bool = True
    rooted: bool = True
    permission_tier: PermissionTier = PermissionTier.BOUNDED_TRIAL
    required_permission: PermissionTier = PermissionTier.BOUNDED_TRIAL
    preserves_history: bool = True
    safe: bool = True

    def __post_init__(self) -> None:
        estimates = self.q_ext, self.explore, self.delta_l_model, self.cost
        if not all(map(isfinite, estimates)) or self.cost < 0:
            raise ValueError("Option estimates must be finite and costs non-negative")
        if self.name in ("InventProbe", "InventPredicate") and self.kind != "invention":
            raise ValueError("Invention options require kind='invention'")
        if self.name == "Abstain" and self.kind != "abstain":
            raise ValueError("Abstain requires kind='abstain'")

    def admissible(self, budget: float) -> bool:
        return (
            self.rooted and self.safe and self.preserves_history
            and self.permission_tier >= self.required_permission
            and 0 <= self.cost <= budget
        )


@dataclass(frozen=True)
class ArbitrationDecision:
    action: str
    regret: float
    admissible: tuple[str, ...]
    scores: dict[str, float]


def arbitrate(
    rival_utilities: dict[str, dict[str, float]],
    options: Iterable[ArbitrationOption] = (),
    *,
    tau_regret: float = 0.0,
    budget: float = inf,
    beta_t: float = 0.0,
    lambda_m: float = 1.0,
    allow_invention: bool = True,
    horizontal_failure: str | None = None,
) -> ArbitrationDecision:
    """Filter epistemically first, then maximize Q_ext + beta Explore - lambda MDL.

    Without explicit execution options, utility columns denote authorized actions.
    Explicit invention options replace the default InventProbe, even if denied.
    An in-support K_Q collision routes open decisions back to vertical inquiry.
    Abstention has zero value unless the caller supplies its opportunity value.
    """
    if not budget >= 0 or any(not isfinite(v) or v < 0 for v in (tau_regret, beta_t, lambda_m)):
        raise ValueError("Budget, tolerance and economic weights must be non-negative")
    worst = _worst_regrets(_regret_rows(rival_utilities))
    rho, best = min((v, a) for a, v in worst.items())
    options = tuple(options)
    if not any(o.kind == "execute" for o in options):
        options += (ArbitrationOption(best, "execute"),)
    if not any(o.kind == "invention" for o in options):
        options += (ArbitrationOption("InventProbe", "invention"),)
    duplicate = len({o.name for o in options}) != len(options)
    if duplicate or sum(o.kind == "abstain" for o in options) > 1:
        raise ValueError("Provide unique option names and at most one abstention")

    eligible = [o for o in options if o.admissible(budget)]
    admitted = [o for o in eligible if o.kind == "execute" and worst.get(o.name, inf) <= tau_regret]
    if not admitted and budget > 0:
        inquiries = [o for o in eligible if o.kind == "inquiry" and o.separates_rivals]
        admitted.extend(inquiries)
        if not inquiries and rho > tau_regret and allow_invention:
            admitted.extend(o for o in eligible if o.kind == "invention")
        if horizontal_failure != "kq_in_support_collision":
            admitted.extend(o for o in eligible if o.kind == "revision")
    abstain = next((o for o in eligible if o.kind == "abstain"), None)
    admitted.append(abstain or ArbitrationOption("Abstain", "abstain"))
    scores = {o.name: o.q_ext + beta_t * o.explore - lambda_m * o.delta_l_model for o in admitted}
    if not all(map(isfinite, scores.values())):
        raise ValueError("Economic score exceeds the numerical range")
    return ArbitrationDecision(max(scores, key=scores.get), rho, tuple(scores), scores)


def compute_predicate_mdl_delta(
    pred_code_len: float, bridge_cost: float, exc_after: float, exc_before: float,
) -> float:
    """Negative values compress the exception history including the bridge."""
    if any(not isfinite(v) or v < 0 for v in (pred_code_len, bridge_cost, exc_after, exc_before)):
        raise ValueError("Description lengths and bridge cost must be finite and non-negative")
    return pred_code_len + bridge_cost + exc_after - exc_before


class InformationLevel(str, Enum):
    REORGANIZATION = "REORGANIZATION"
    INFO_RECOVERY = "INFO_RECOVERY"
    ACTIVE_ACQUISITION = "ACTIVE_ACQUISITION"


@dataclass(frozen=True)
class CompiledSuffix:
    suffix: tuple[Any, ...]
    probe: Callable[[Any], Any]
    predicate: Predicate | None
    level: InformationLevel
    mdl_delta: float | None
    probe_cost: float | None

    @property
    def promote(self) -> bool:
        """Only compress history after both predictive and full MDL checks."""
        return self.predicate is not None and self.mdl_delta is not None and self.mdl_delta < 0

    @property
    def template(self) -> dict[str, Any]:
        """Abstract away surface names, preserving order and repeated operations."""
        slots = []
        pattern = []
        for op in self.suffix:
            if op not in slots:
                slots.append(op)
            pattern.append(slots.index(op))
        return {
            "operation_slots": pattern,
            "information_level": self.level.value,
            "requires_reset": True,
            "requires_bridge_check": True,
        }


class _InvalidMeasurement(ValueError):
    """A replay fault cannot serve as a distinguishing observation."""


class DistinguishingSuffixCompiler:
    """Compile a replayable counterexample into an active test and possible predictor.

    The caller supplies deterministic replay on a fresh history and trusted
    projections exposing only pre-decision information. Predicate candidates
    receive these projections and never see the replay state or its outcome.
    """

    def __init__(
        self,
        run: Callable[[Any, tuple[Any, ...]], Any],
        *,
        passive_view: Callable[[Any], Any],
        raw_view: Callable[[Any], Any] | None = None,
    ) -> None:
        self.run = run
        self.passive_view = passive_view
        self.raw_view = raw_view

    def _measure(self, history: Any, suffix: tuple[Any, ...]) -> tuple[Any, float | None]:
        result = self.run(deepcopy(history), deepcopy(suffix))
        cost = None
        if isinstance(result, ProbeResult):
            if not result.ok or result.error:
                raise _InvalidMeasurement(result.error or "Probe failed")
            result, cost = result.payload, result.cost
        elif isinstance(result, ExecutionReceipt):
            valid = result.passed and result.error_kind == "none"
            if not valid and result.error_kind != "scientific_mismatch":
                raise _InvalidMeasurement(result.error_kind)
            result, cost = result.output, result.cost
        if result is None or (isinstance(result, float) and not isfinite(result)):
            raise _InvalidMeasurement("Missing or invalid observation")
        if cost is not None and (not isfinite(cost) or cost < 0):
            raise _InvalidMeasurement("Invalid measurement cost")
        return result, cost

    def _witness(
        self, left: Any, right: Any, steps: tuple[Any, ...],
    ) -> tuple[tuple[Any, Any], float | None] | None:
        x, cx = self._measure(left, steps)
        y, cy = self._measure(right, steps)
        if x == y or x != self._measure(left, steps)[0] or y != self._measure(right, steps)[0]:
            return None
        return (x, y), max((c for c in (cx, cy) if c is not None), default=None)

    def _minimize(
        self, left: Any, right: Any, suffix: Iterable[Any],
    ) -> tuple[tuple[Any, ...], tuple[Any, Any], float | None]:
        steps = tuple(suffix)
        original = self._witness(left, right, steps)
        if original is None:
            raise ValueError("Original suffix must distinguish the witnesses reproducibly")
        for size in range(len(steps)):
            for candidate in combinations(steps, size):
                try:
                    witness = self._witness(left, right, candidate)
                except _InvalidMeasurement:
                    continue
                if witness is not None:
                    return candidate, *witness
        return steps, *original

    def minimize_suffix(self, left: Any, right: Any, suffix: Iterable[Any]) -> tuple[Any, ...]:
        """Shortest order-preserving subsequence by exact search on short traces."""
        return self._minimize(left, right, suffix)[0]

    def compile(
        self,
        left: Any,
        right: Any,
        suffix: Iterable[Any],
        *,
        predicate: Predicate | None = None,
        synthesize_predicate: Callable[[dict[str, Any]], Predicate | None] | None = None,
        validation_histories: Iterable[Any] = (),
        mdl_delta: float | None = None,
        probe_cost: float | None = None,
    ) -> CompiledSuffix:
        """Try cheap prediction first and retain the paid probe on any alias.

        Supply a predictor or a synthesis callback that turns a projected
        witness bundle into a predictor (e.g. via a proposer and sandbox).
        The callback never sees held-out examples. Without an explicit cost
        estimate, use the larger reported witness cost.
        """
        if predicate is not None and synthesize_predicate is not None:
            raise ValueError("Supply either a predicate or a synthesis callback")
        if mdl_delta is not None and not isfinite(mdl_delta):
            raise ValueError("The MDL change must be finite")
        if probe_cost is not None and (not isfinite(probe_cost) or probe_cost < 0):
            raise ValueError("Probe cost must be finite and non-negative")
        steps, observations, measured_cost = self._minimize(left, right, suffix)
        if probe_cost is None:
            probe_cost = measured_cost

        def probe(history: Any) -> Any:
            return self._measure(history, steps)[0]

        if predicate is not None or synthesize_predicate is not None:
            cases = (left, right, *validation_histories)
            labels = [*observations, *(probe(h) for h in cases[2:])]
            for level, view in (
                (InformationLevel.REORGANIZATION, self.passive_view),
                (InformationLevel.INFO_RECOVERY, self.raw_view),
            ):
                if view is None:
                    continue
                try:
                    inputs = [view(deepcopy(h)) for h in cases]
                except (LookupError, TypeError, ValueError):
                    continue
                # Equal inputs with unequal labels rule out *every* passive predictor.
                if any(
                    inputs[i] == inputs[j] and labels[i] != labels[j]
                    for i, j in combinations(range(len(cases)), 2)
                ):
                    continue
                candidate = predicate
                if synthesize_predicate is not None:
                    bundle = {
                        "information_level": level.value,
                        "suffix": steps,
                        "examples": [
                            {"input": x, "observation": y} for x, y in zip(inputs[:2], observations)
                        ],
                    }
                    candidate = synthesize_predicate(deepcopy(bundle))
                if candidate is None:
                    continue
                try:
                    if not all(candidate(x) == y for x, y in zip(inputs, labels)):
                        continue
                except (LookupError, TypeError, ValueError):
                    continue

                def predict(history: Any) -> Any:
                    return candidate(view(deepcopy(history)))

                return CompiledSuffix(steps, probe, predict, level, mdl_delta, probe_cost)
        return CompiledSuffix(
            steps, probe, None, InformationLevel.ACTIVE_ACQUISITION, mdl_delta, probe_cost
        )
