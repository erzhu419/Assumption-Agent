"""Shared arena contracts and accounting for resettable, budgeted probes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import combinations
from typing import Any, Callable, Generic, TypeVar

from rht_2d.contracts import EpisodePublicView, InteractiveArena, ProbeResult, ReplicaSandbox

__all__ = [
    "ArenaSemantics", "SetArenaSemantics", "InteractiveArena", "ReplicaSandbox",
    "BudgetedReplicaBase", "StreamSummarySpec",
]

Audit = TypeVar("Audit")
PublicView = EpisodePublicView | dict[str, Any]
Actions = list[str] | tuple[str, ...]


def public_fields(view: PublicView) -> dict[str, Any]:
    """Read the same public fields on host views and their serialized copies."""
    return view if isinstance(view, dict) else vars(view)


class ArenaSemantics(ABC):
    """Public rules for interpreting decisions, measurements and controls."""

    ordered: bool = False
    recheck_bridge: bool = False

    @abstractmethod
    def validate(self, public_view: PublicView, actions: Actions) -> str | None:
        """Return a production validation error, or None for a legal decision."""

    def action_key(self, actions: Actions) -> tuple[str, ...]:
        return tuple(actions) if self.ordered else tuple(sorted(actions))

    @abstractmethod
    def passive_coverage(self, public_view: PublicView, extracted_features: dict[str, Any]) -> bool:
        """Whether the public observations cover the inputs for passive inference."""

    def has_passive_structure(self, public_view: PublicView, extracted_features: dict[str, Any]) -> bool:
        """Partial evidence may still support a fallback on some surfaces."""
        return self.passive_coverage(public_view, extracted_features)

    def channel_ids(self, public_view: PublicView) -> tuple[str, ...]:
        return ()

    def passive_control(self, public_view: PublicView, features: dict) -> tuple[str, ...]:
        """Verify a control declared by the predicate before any channel read."""
        return ()

    def visible_control(self, public_view: PublicView) -> tuple[str, ...]:
        """Return a publicly verifiable winner independently of proposed features."""
        return ()

    def verified_control(self, public_view: PublicView, raw: dict, signals: dict) -> tuple[str, ...]:
        """Return a verified channel calibration decision, if supported."""
        return ()

    @staticmethod
    def decoder_parameters(raw: dict) -> tuple:
        """Project a proposal onto the parameters accepted by the isolated decoder."""
        return ()

    @staticmethod
    def decode(measured_signals: dict[str, int], public_candidate_space: tuple[str, ...],
               frozen_parameters: tuple) -> tuple[str, ...]:
        """Only these three values are available at fit and prediction time."""
        return ()

    def bridge_query(self, public_view: PublicView) -> dict[str, Any]:
        return {}

    def control_cost(self, public_view: PublicView) -> float:
        """Quote the cost of bridge_query on this surface."""
        return 0.0

    def control_applies(self, public_view: PublicView, control: dict | None) -> bool:
        """Check any restrictions beyond the family's deployment scope."""
        return True

    def reserve_target(self, public_view: PublicView, features: dict, remaining: float) -> bool:
        return False

    def bridge_contrast(self, query: dict[str, Any], probe_result: ProbeResult) -> bool | None:
        """Agreement for the tested control only. Missing evidence stays unknown."""
        if not probe_result.ok or probe_result.error:
            return None
        payload = probe_result.payload
        if "bridge_consistent" in payload:
            value = payload["bridge_consistent"]
            return value if isinstance(value, bool) else None
        replica = payload.get("replica_commit")
        production = payload.get("production_commit")
        if all(isinstance(bit, int) and bit in (0, 1) for bit in (replica, production)):
            return replica == production
        return None

    @abstractmethod
    def public_contract(self) -> dict[str, Any]:
        """Describe the public API, legal actions and prices for proposal prompts."""


@dataclass(frozen=True)
class StreamSummarySpec(Generic[Audit]):
    """Evaluation-side stream manifest. Only individual public views go to agents."""

    public_views: tuple[EpisodePublicView, ...]
    audit_metadata: dict[str, Audit] = field(default_factory=dict, repr=False)


def action_error(actions: Actions, available: tuple[str, ...], limit: int,
                 previous: tuple[str, ...] = (), *, complete: bool = False) -> str:
    """Validate the entire transition before changing state or charging for it."""
    if not isinstance(actions, (list, tuple)) or not actions:
        return "invalid_actions"
    if len(previous) + len(actions) > limit:
        return "action_budget_exceeded"
    if any(not isinstance(a, str) or a not in available for a in actions):
        return "unknown_action"
    if len(set(actions)) != len(actions) or set(previous).intersection(actions):
        return "duplicate_action"
    if complete and len(previous) + len(actions) != limit:
        return "incomplete_action_set"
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
    BRIDGE_COST = 0.35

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


class SetArenaSemantics(ArenaSemantics):
    """Unordered decisions and incidence logs shared by the two set arenas."""

    def validate(self, public_view: PublicView, actions: Actions) -> str | None:
        view = public_fields(public_view)
        return action_error(actions, view["available_actions"], view["action_budget"], complete=True) or None

    def passive_coverage(self, public_view: PublicView, extracted_features: dict[str, Any]) -> bool:
        view = public_fields(public_view)
        events = view["raw_passive_log"].get("partial_incidence_events")
        count = view["coarse_features"].get("num_tasks")
        return isinstance(events, list) and isinstance(count, int) and count > 0 and len(events) == count

    def has_passive_structure(self, public_view: PublicView, extracted_features: dict[str, Any]) -> bool:
        log = public_fields(public_view)["raw_passive_log"]
        return any(log.get(key) for key in ("partial_incidence_events", "events", "dependencies"))

    def channel_ids(self, public_view: PublicView) -> tuple[str, ...]:
        return tuple(public_fields(public_view)["context"].get("channel_ids") or ())

    def _pair_control(self, public_view: PublicView) -> tuple[tuple[str, ...], int, int] | None:
        """Check a visible pair control in the public candidate order, including ties."""
        view = public_fields(public_view)
        events = view["raw_passive_log"].get("partial_incidence_events", ())
        if (view["action_budget"] != 2 or not self.passive_coverage(view, {})
                or view["coarse_features"].get("deficit_histogram") != {2: len(events)}
                or any(len(e["actions"]) != 2 for e in events)):
            return None
        weights = Counter(self.action_key(e["actions"]) for e in events)
        order = list(combinations(view["available_actions"], 2))
        rank = max(range(len(order)), key=lambda i: weights[self.action_key(order[i])])
        return order[rank], rank, len(order)

    def passive_control(self, public_view: PublicView, features: dict) -> tuple[str, ...]:
        proposed = features.get("calibration_key")
        control = self._pair_control(public_view) if type(proposed) is int else None
        return control[0] if control and proposed == control[1] else ()

    def visible_control(self, public_view: PublicView) -> tuple[str, ...]:
        control = self._pair_control(public_view)
        return control[0] if control else ()

    def verified_control(self, public_view: PublicView, raw: dict, signals: dict) -> tuple[str, ...]:
        control = self._pair_control(public_view) if signals else None
        if not control:
            return ()
        winner, rank, count = control
        if "rank" in raw:
            offsets = {ch: (signal - rank) % count for ch, signal in signals.items()
                       if type(signal) is int}
            if (raw["rank"] != rank or raw.get("count") != count
                    or not offsets or raw.get("offsets") != offsets):
                return ()
            if "channel" in raw:
                channel = raw["channel"]
                if (not isinstance(channel, str) or channel not in offsets
                        or raw.get("offset") != offsets[channel]):
                    return ()
        elif type(raw.get("signal")) is not int or raw["signal"] not in signals.values():
            return ()
        return winner

    @staticmethod
    def decoder_parameters(raw: dict) -> tuple:
        channel, offset = raw.get("channel"), raw.get("offset")
        return (channel, offset) if isinstance(channel, str) and type(offset) is int else ()

    @staticmethod
    def decode(measured_signals: dict[str, int], public_candidate_space: tuple[str, ...],
               frozen_parameters: tuple) -> tuple[str, ...]:
        if not frozen_parameters:
            return ()
        channel, offset = frozen_parameters
        signal = measured_signals.get(channel)
        if type(signal) is not int:
            return ()
        order = list(combinations(public_candidate_space, 2))
        return order[(signal - offset) % len(order)] if order else ()

    def bridge_query(self, public_view: PublicView) -> dict[str, Any]:
        return {"invariant": "replica_matches_production"}

    def control_cost(self, public_view: PublicView) -> float:
        return BudgetedReplicaBase.BRIDGE_COST

    def public_contract(self) -> dict[str, Any]:
        return {
            "arena": "set", "ordered": self.ordered,
            "actions": "Select exactly action_budget distinct available_actions. Order is immaterial.",
            "passive_log": "partial_incidence_events may cover some or all of num_tasks.",
            "api": {
                "step_batch": "Append distinct actions up to the budget. Returns cumulative utility.",
                "read_channel": "Use a context.channel_ids entry to read an encoded signal.",
                "reset": "Clear selected actions.", "inspect_state": "Inspect actions, history and budget.",
            },
            "pricing": {
                "step_batch": BudgetedReplicaBase.STEP_COST, "read_channel": BudgetedReplicaBase.CHANNEL_COST,
                "reset": BudgetedReplicaBase.RESET_COST, "inspect_state": 0, "bridge": BudgetedReplicaBase.BRIDGE_COST,
            },
            "bridge": "The host supplies a boolean bridge_consistent in the control payload.",
        }
