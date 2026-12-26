"""Causal planner interfaces, four-command audit records and paired exposure."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Protocol, runtime_checkable

from .canonical import _canonical, canonical_digest
from .contracts import Command, Decision, Observation, Tick, _digest


@dataclass(frozen=True, slots=True)
class CommandReceipt:
    """Use create for new decisions. Verify imported digests against the causal log."""

    u_base: Command
    u_proposed: Command
    u_selected: Command
    u_applied: Command
    arbitration_reason: str
    guard_state: str
    trace_digest: str

    def __post_init__(self):
        if any(type(c) is not Command for c in
               (self.u_base, self.u_proposed, self.u_selected, self.u_applied)):
            raise TypeError("expected four command records")
        if type(self.arbitration_reason) is not str or not self.arbitration_reason.strip():
            raise ValueError("missing arbitration reason")
        if self.guard_state not in ("ACTIVE", "GRAY", "OUT", "BYPASSED"):
            raise ValueError("unknown guard state")
        _digest(self.trace_digest)

    @classmethod
    def create(cls, u_base: Command, u_proposed: Command, u_selected: Command,
               u_applied: Command, arbitration_reason: str, guard_state: str, *,
               causal_state: Mapping[str, object] | None = None) -> CommandReceipt:
        """Include features, masks, active cells, posterior and next memory in causal_state."""
        digest = canonical_digest({
            "schema": "command/1", "u_base": asdict(u_base), "u_proposed": asdict(u_proposed),
            "u_selected": asdict(u_selected), "u_applied": asdict(u_applied),
            "arbitration_reason": arbitration_reason, "guard_state": guard_state,
            "causal_state": causal_state,
        })
        return cls(u_base, u_proposed, u_selected, u_applied, arbitration_reason, guard_state, digest)

    def verify_trace(self, *, causal_state: Mapping[str, object] | None = None) -> None:
        expected = self.create(self.u_base, self.u_proposed, self.u_selected, self.u_applied,
                               self.arbitration_reason, self.guard_state, causal_state=causal_state)
        if self.trace_digest != expected.trace_digest:
            raise AssertionError("command path or causal state differs from trace digest")


@dataclass(frozen=True, slots=True)
class TickReceipt:
    observation: Observation
    receipt: CommandReceipt
    controller_memory_digest: str

    def __post_init__(self):
        if type(self.observation) is not Observation or type(self.receipt) is not CommandReceipt:
            raise TypeError("expected observation and command receipt")
        _digest(self.controller_memory_digest)

    def as_tick(self) -> Tick:
        """Project the request sent to the actuator and its result for existing replay checks."""
        r = self.receipt
        return Tick(self.observation, Decision(r.u_selected, r.u_applied, r.trace_digest))


@dataclass(frozen=True, slots=True)
class EpisodeCouplingOutcome:
    coupled_through_divergence: bool
    diverged: bool
    first_divergence_tick: int | None
    coupling_failure_tick: int | None
    reason: str
    first_divergence_applied_frame: int | None = None

    def __post_init__(self):
        if (type(self.coupled_through_divergence) is not bool or type(self.diverged) is not bool
                or type(self.reason) is not str or not self.reason.strip()
                or (self.diverged and not self.coupled_through_divergence)):
            raise ValueError("invalid coupling outcome")
        for occurred, tick in ((self.diverged, self.first_divergence_tick),
                               (not self.coupled_through_divergence, self.coupling_failure_tick)):
            if occurred != (tick is not None) or (occurred and (type(tick) is not int or tick < 0)):
                raise ValueError("inconsistent event tick")
        applied = self.first_divergence_applied_frame
        if applied is not None and (not self.diverged or type(applied) is not int
                                    or applied < self.first_divergence_tick):
            raise ValueError("inconsistent divergence applied frame")

    @property
    def applied_frame(self) -> int | None:
        """Legacy receipts use the frame immediately after the decision."""
        if self.diverged and self.first_divergence_applied_frame is None:
            return self.first_divergence_tick + 1
        return self.first_divergence_applied_frame

    def precedes_contact(self, first_tick: int | None, *, require_applied_frame: bool = True) -> bool:
        """Both clocks are relative to the arm's own observation start."""
        if not self.diverged or type(first_tick) is not int:
            return False
        applied = self.applied_frame if require_applied_frame is False else self.first_divergence_applied_frame
        return (applied is not None and self.first_divergence_tick < first_tick
                and applied <= first_tick)


def verified_rescue(*, reference_safe: bool, candidate_safe: bool, rescue_eligible: bool,
                    protected_harm: bool, coupling: EpisodeCouplingOutcome,
                    ref_first_contact_tick: int | None = None,
                    reference_verified: bool = True, candidate_verified: bool = True) -> bool:
    """Credit an eligible failure only on a direct, causally prior intervention."""
    if (reference_verified is not True or reference_safe is not False or rescue_eligible is not True
            or candidate_verified is not True or candidate_safe is not True or protected_harm is not False
            or type(coupling) is not EpisodeCouplingOutcome or not coupling.coupled_through_divergence
            or not coupling.diverged or coupling.reason != "applied_divergence"):
        return False
    return coupling.precedes_contact(ref_first_contact_tick)


def analyze_applied_divergence(base_trace: Sequence[TickReceipt],
                               candidate_trace: Sequence[TickReceipt]) -> EpisodeCouplingOutcome:
    """Compare zero-based ticks through the first applied change on a coupled prefix."""
    if not base_trace and not candidate_trace:
        raise ValueError("empty traces")
    for i, (a, b) in enumerate(zip(base_trace, candidate_trace)):
        if a.observation != b.observation:
            return EpisodeCouplingOutcome(False, False, None, i, "observation_mismatch")
        if a.receipt.u_applied != b.receipt.u_applied:
            return EpisodeCouplingOutcome(True, True, i, None, "applied_divergence")
    if len(base_trace) != len(candidate_trace):
        end = min(len(base_trace), len(candidate_trace))
        return EpisodeCouplingOutcome(False, False, None, end, "unmatched_end")
    return EpisodeCouplingOutcome(True, False, None, None, "no_divergence")


def verify_disabled_noop(base_trace: Sequence[TickReceipt],
                         disabled_trace: Sequence[TickReceipt]) -> None:
    """Bypass metadata may differ. Require identical observations, controls and next memory."""
    if not base_trace or len(base_trace) != len(disabled_trace):
        raise AssertionError("disabled replay needs equal, nonempty traces")
    for i, (a, b) in enumerate(zip(base_trace, disabled_trace)):
        if a.observation != b.observation:
            raise AssertionError(f"disabled observation changed at tick {i}")
        if _canonical(asdict(a.receipt.u_applied)) != _canonical(asdict(b.receipt.u_applied)):
            raise AssertionError(f"disabled applied command changed at tick {i}")
        if a.controller_memory_digest != b.controller_memory_digest:
            raise AssertionError(f"disabled controller memory changed at tick {i}")


@runtime_checkable
class PlannerAdapter(Protocol):
    def propose(self, observation: Observation) -> Command: ...
    def apply_feedback(self, applied_control: Command) -> None: ...
    def reset(self, episode_id: str) -> None: ...


@runtime_checkable
class ContingencyExecutor(Protocol):
    def evaluate(self, observation: Observation, base_plan: Command) -> CommandReceipt: ...
    def advance(self, applied_control: Command) -> None: ...


@runtime_checkable
class EvaluationRecorder(Protocol):
    """Evaluator only. World truth must stay outside the planner and executor."""

    def record_world_snapshot(self, frame: int, snapshot: Mapping) -> None: ...
    def record_collision(self, event: object) -> None: ...
