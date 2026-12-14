"""Shared arena contracts and accounting for resettable, budgeted probes."""

from __future__ import annotations

from abc import abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Callable, Generic, TypeVar

from rht_2d.contracts import EpisodePublicView, InteractiveArena, ProbeResult, ReplicaSandbox

__all__ = ["InteractiveArena", "ReplicaSandbox", "BudgetedReplicaBase", "StreamSummarySpec"]

Audit = TypeVar("Audit")


@dataclass(frozen=True)
class StreamSummarySpec(Generic[Audit]):
    """Evaluation-side stream manifest. Only individual public views go to agents."""

    public_views: tuple[EpisodePublicView, ...]
    audit_metadata: dict[str, Audit] = field(default_factory=dict, repr=False)


def action_error(actions: list[str] | tuple[str, ...], available: tuple[str, ...],
                 limit: int, previous: tuple[str, ...] = ()) -> str:
    """Validate the entire transition before changing state or charging for it."""
    if not isinstance(actions, (list, tuple)) or not actions:
        return "invalid_actions"
    if len(previous) + len(actions) > limit:
        return "action_budget_exceeded"
    if any(not isinstance(a, str) or a not in available for a in actions):
        return "unknown_action"
    if len(set(actions)) != len(actions) or set(previous).intersection(actions):
        return "duplicate_action"
    return ""


class BudgetedReplicaBase(ReplicaSandbox):
    """One episode account. Batches accumulate until a paid reset.

    Subclasses supply observations for the cumulative action sequence and
    channels. Extra probes (e.g. production canaries) use the same _probe path.
    Invalid and unaffordable calls are logged, cost zero and reveal no payload.
    """

    STEP_COST = 0.25
    CHANNEL_COST = 0.15
    RESET_COST = 0.05

    def __init__(self, actions: tuple[str, ...], action_budget: int, probe_budget: float,
                 channel_ids: tuple[str, ...]) -> None:
        self._actions = actions
        self._limit = action_budget
        self._channels = channel_ids
        self._budget = Decimal(str(probe_budget))
        if not self._budget.is_finite() or self._budget < 0:
            raise ValueError("probe_budget must be finite and nonnegative")
        self._spent = Decimal(0)
        self._selected: tuple[str, ...] = ()
        self._history: list[dict[str, Any]] = []

    @property
    def spent_cost(self) -> float:
        return float(self._spent)

    @property
    def remaining_budget(self) -> float:
        return float(self._budget - self._spent)

    @property
    def history(self) -> list[dict[str, Any]]:
        return deepcopy(self._history)

    def inspect_state(self) -> dict[str, Any]:
        return {
            "selected_actions": self._selected,
            "spent_cost": self.spent_cost,
            "remaining_budget": self.remaining_budget,
            "history": self.history,
        }

    def _probe(self, method: str, args: Any, cost: float,
               observe: Callable[[], dict[str, Any]], error: str = "") -> ProbeResult:
        charge = Decimal(str(cost))
        if not charge.is_finite() or charge < 0:
            raise ValueError("invalid probe cost")
        if not error and self._spent + charge > self._budget:
            error = "probe_budget_exceeded"
        if error:
            result = ProbeResult(False, 0.0, {}, error)
        else:
            self._spent += charge
            result = ProbeResult(True, cost, observe())
        self._history.append({
            "method": method, "args": deepcopy(args), "ok": result.ok,
            "cost": result.cost, "payload": deepcopy(result.payload), "error": result.error,
        })
        return result

    def reset(self) -> dict[str, Any]:
        def clear() -> dict[str, Any]:
            self._selected = ()
            return {"selected_actions": self._selected}

        result = self._probe("reset", (), self.RESET_COST, clear)
        return {"ok": result.ok, "cost": result.cost, "error": result.error, **result.payload}

    def step_batch(self, actions: list[str] | tuple[str, ...]) -> ProbeResult:
        error = action_error(actions, self._actions, self._limit, self._selected)

        def advance() -> dict[str, Any]:
            selected = self._selected + tuple(actions)
            payload = self._step_payload(selected)
            self._selected = selected
            return payload

        return self._probe("step_batch", actions, self.STEP_COST, advance, error)

    def read_channel(self, channel_id: str) -> ProbeResult:
        error = "" if channel_id in self._channels else "unknown_channel"
        return self._probe("read_channel", channel_id, self.CHANNEL_COST,
                           lambda: self._channel_payload(channel_id), error)

    @abstractmethod
    def _step_payload(self, selected: tuple[str, ...]) -> dict[str, Any]:
        """Measure the replica after applying the given sequence since reset."""

    @abstractmethod
    def _channel_payload(self, channel_id: str) -> dict[str, Any]:
        """Read one diagnostic channel."""
