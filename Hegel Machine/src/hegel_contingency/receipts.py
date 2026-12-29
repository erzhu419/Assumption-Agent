"""Causal planner interfaces, four-command audit records and paired exposure."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, fields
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


_COUPLING_FIELDS = tuple(f.name for f in fields(EpisodeCouplingOutcome))
_GEAR_ONLY = "autonomous_transmission_state_divergence"
_UNEXPLAINED = "unexplained_physical_divergence"
_LAUNCH_MISMATCH = "launch_queue_mismatch"
_POST_DIVERGENCE = "unexplained_post_divergence_actuation"
_ASYMMETRIC_LIMITS = "asymmetric_actuation_limits"
_UNATTRIBUTED = (_GEAR_ONLY, _UNEXPLAINED, _LAUNCH_MISMATCH, _POST_DIVERGENCE, _ASYMMETRIC_LIMITS)


class ActuationMismatchV4(ValueError):
    def __init__(self, tick, reason):
        self.tick, self.reason = tick, reason
        super().__init__(f"{reason} at FIFO tick {tick}")


def _effective_limits_v4(limits, tick=0):
    """A unit cap is the identity on every normalized Command channel."""
    if (not isinstance(limits, Mapping) or limits.keys() - {"brake", "throttle", "steer"}
            or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in limits.values())):
        raise ActuationMismatchV4(tick, _UNEXPLAINED)
    return tuple(sorted((key, float(cap)) for key, cap in limits.items() if cap < 1))


@dataclass(frozen=True, slots=True)
class ActuationFIFOV4:
    """Replay the matrix's measured launch hold, delayed offers and magnitude caps."""

    delay: int
    limits: tuple[tuple[str, float], ...]
    launch: Command | None

    @classmethod
    def from_sources(cls, *sources):
        from .tree_telemetry import DT

        if not all(isinstance(s, Mapping) for s in sources):
            raise ActuationMismatchV4(0, _UNEXPLAINED)

        def first(key, default):
            return next((s[key] for s in sources if key in s), default)

        delay = first("actuation_delay_ticks", 0)
        limits = _effective_limits_v4(first("actuation_limits", {}))
        launch = first("launch_control", None)
        if type(delay) is not int or delay < 0:
            raise ActuationMismatchV4(0, _UNEXPLAINED)
        for source in sources:
            ticks = source.get("actuation_delay_ticks", delay)
            seconds = source.get("actuation_delay_s", delay * DT)
            if "actuation_limits" in source and _effective_limits_v4(source["actuation_limits"]) != limits:
                raise ActuationMismatchV4(0, _ASYMMETRIC_LIMITS)
            if (type(ticks) is not int or ticks != delay
                    or type(seconds) not in (int, float) or not abs(seconds - delay * DT) <= 1e-9):
                raise ActuationMismatchV4(0, _UNEXPLAINED)
            if source.get("launch_control", launch) != launch:
                raise ActuationMismatchV4(0, _LAUNCH_MISMATCH)
        try:
            return cls(delay, limits, None if launch is None else Command(**launch))
        except (TypeError, ValueError) as exc:
            raise ActuationMismatchV4(0, _LAUNCH_MISMATCH) from exc

    @classmethod
    def from_row(cls, row):
        run = row["run"]
        if not run["decisions"]:
            raise ValueError("empty episode")
        initial = run["decisions"][0]
        fifo = cls.from_sources(run["timeline"], run, row, run.get("criticality_profile") or {},
                                initial, initial["receipt"])
        # Clipping is fixed for the episode, including any declarations after contact.
        for tick, step in enumerate(run["decisions"]):
            for record in (step, step["receipt"]):
                if ("actuation_limits" in record
                        and _effective_limits_v4(record["actuation_limits"], tick) != fifo.limits):
                    raise ActuationMismatchV4(tick, _ASYMMETRIC_LIMITS)
        return fifo

    def require_symmetric(self, other):
        if self.limits != other.limits:
            raise ActuationMismatchV4(0, _ASYMMETRIC_LIMITS)
        if self.delay != other.delay or self.delay and self.launch != other.launch:
            raise ActuationMismatchV4(0, _LAUNCH_MISMATCH)

    def verify(self, decisions, *, physical=None, contact=None):
        """Retain the first change's source while checking every application through contact."""
        from .tree_telemetry import control_diverged

        # Feedback cannot establish its own provenance. The matrix samples
        # the launch command before populating the delay queue.
        if self.delay and self.launch is None:
            raise ActuationMismatchV4(0, _LAUNCH_MISMATCH)
        launch = asdict(self.launch) if self.launch else None
        source = None
        stop = len(decisions) if contact is None else min(len(decisions), contact + 1)
        for tick in range(stop):
            step = decisions[tick]
            selected = launch if tick < self.delay else decisions[tick - self.delay]["receipt"]["u_selected"]
            expected = selected
            if self.limits:
                expected = dict(selected)
                for key, cap in self.limits:
                    expected[key] = min(cap, max(-cap, selected[key]))
            actual = step["receipt"]["u_applied"]
            manual = expected.get("manual_gear_shift", False)
            if (control_diverged(expected, actual) or manual != actual.get("manual_gear_shift", False)
                    or manual and expected.get("gear") != actual.get("gear")
                    or not _queue_matches_v4(step, selected, expected)):
                reason = _LAUNCH_MISMATCH if tick < self.delay else _UNEXPLAINED
                if physical is not None and tick > physical:
                    reason = _POST_DIVERGENCE
                raise ActuationMismatchV4(tick, reason)
            if tick == physical:
                if tick < self.delay:
                    raise ActuationMismatchV4(tick, _LAUNCH_MISMATCH)
                source = tick - self.delay, expected
        # Decision d applies at relative frame d+1, including a terminal contact.
        if contact is not None and len(decisions) < contact:
            raise ActuationMismatchV4(len(decisions), _UNEXPLAINED)
        return source


def _queue_matches_v4(step, selected, expected):
    """Check both copies of optional queue metadata with the worker's command defaults."""
    try:
        for record in (step, step["receipt"]):
            if "u_queued" in record and Command(**record["u_queued"]) != Command(**selected):
                return False
            if "u_clipped" in record and Command(**record["u_clipped"]) != Command(**expected):
                return False
    except (TypeError, ValueError):
        return False
    return True


def _strict_chronology_v4(outcome, receipt):
    """The first policy difference may be clipped away before a later offer takes effect."""
    kind = receipt.get("divergence_kind")
    if not outcome.diverged:
        return kind in (None, "none") and receipt.get("actuation_source_tick") is None
    source = receipt.get("actuation_source_tick")
    applied, contact = outcome.first_divergence_applied_frame, receipt.get("ref_first_contact_tick")
    return (kind == "policy_command_divergence" and type(source) is int and applied is not None
            and outcome.first_divergence_tick <= source < applied
            and (contact is None or outcome.precedes_contact(contact)))


def _coupling_from_metadata(data):
    try:
        return EpisodeCouplingOutcome(**{k: data[k] for k in _COUPLING_FIELDS if k in data})
    except TypeError as exc:
        raise ValueError("incomplete direct coupling receipt") from exc


@dataclass(frozen=True, slots=True)
class DirectEdgeEvidenceV4:
    """Endpoint permissions on one direct comparison, on relative frame clocks."""

    classification: str
    strict_receipt: dict
    prefix_end_applied_frame: int | None
    first_mismatch_tick: int | None
    common_primary_tick: int | None
    common_primary_roles: tuple[str, ...]
    primary_verified: bool
    suffix_verified: bool
    rescue_credit_allowed: bool
    retention_credit_allowed: bool
    exposure_verified: bool
    evidence_digest: str

    def __getattribute__(self, name):
        value = object.__getattribute__(self, name)
        # Keep the ordinary dict wire format, including any nested metadata.
        return deepcopy(value) if name == "strict_receipt" else value

    @property
    def coupling(self) -> EpisodeCouplingOutcome:
        return _coupling_from_metadata(self.strict_receipt)

    def __post_init__(self):
        receipt = self.strict_receipt
        if type(receipt) is not dict:
            raise ValueError("expected serialized direct coupling metadata")
        object.__setattr__(self, "strict_receipt", receipt)
        outcome = self.coupling
        c, mismatch, end = self.common_primary_tick, self.first_mismatch_tick, self.prefix_end_applied_frame
        roles = self.common_primary_roles
        if (any(t is not None and (type(t) is not int or t < 0)
                for t in (c, mismatch, end, receipt.get("ref_first_contact_tick"),
                          receipt.get("actuation_source_tick")))
                or type(roles) is not tuple or any(type(r) is not str or not r.strip() for r in roles)
                or roles != tuple(sorted(set(roles)))):
            raise ValueError("invalid direct edge clocks or primary roles")
        flags = (self.primary_verified, self.suffix_verified, self.rescue_credit_allowed,
                 self.retention_credit_allowed, self.exposure_verified)
        if any(type(v) is not bool for v in flags):
            raise ValueError("expected explicit Boolean endpoint permissions")
        if self.classification == "COMMON_PRIMARY_ONLY":
            # No suffix or inheritance assertion is available on this edge.
            if (flags != (True, False, False, False, False) or outcome.diverged or outcome.reason == "no_divergence"
                    or c is None or not roles or end is None or end < c or mismatch is None or mismatch < c
                    or receipt.get("ref_first_contact_tick", c) != c
                    or any(t is not None and t < c for t in
                           (outcome.first_divergence_tick, outcome.coupling_failure_tick))):
                raise ValueError("invalid common-primary evidence")
        elif self.classification == "STRICT_CAUSAL":
            if (c is not None or roles or not self.primary_verified or not self.suffix_verified
                    or not outcome.coupled_through_divergence
                    or outcome.reason != ("applied_divergence" if outcome.diverged else "no_divergence")
                    or not _strict_chronology_v4(outcome, receipt) or end is None
                    or outcome.diverged and (outcome.first_divergence_applied_frame is None
                                             or end < outcome.first_divergence_applied_frame - 1
                                             or mismatch != outcome.first_divergence_tick)
                    or not outcome.diverged and mismatch is not None
                    or (self.rescue_credit_allowed or self.retention_credit_allowed)
                    and not outcome.precedes_contact(receipt.get("ref_first_contact_tick"))):
                raise ValueError("invalid strict causal evidence or credit chronology")
        elif self.classification == "UNRESOLVED":
            if any(flags) or roles or c is not None:
                raise ValueError("unresolved edge cannot attest to an endpoint")
        else:
            raise ValueError("unknown v4 evidence classification")
        if self.classification != "UNRESOLVED" and (
                receipt.get("divergence_kind") == _GEAR_ONLY or outcome.reason in _UNATTRIBUTED):
            raise ValueError("unattributed actuation cannot establish coupling")
        _digest(self.evidence_digest)
        payload = self.to_dict()
        payload.pop("evidence_digest")
        if canonical_digest(payload) != self.evidence_digest:
            raise ValueError("direct edge evidence digest mismatch")

    def to_dict(self) -> dict:
        return dict(asdict(self), common_primary_roles=list(self.common_primary_roles))

    @classmethod
    def from_dict(cls, data: Mapping) -> DirectEdgeEvidenceV4:
        if (not isinstance(data, Mapping) or set(data) != {f.name for f in fields(cls)}
                or not isinstance(data["common_primary_roles"], (tuple, list))):
            raise ValueError("invalid direct edge evidence fields")
        return cls(**dict(data, common_primary_roles=tuple(data["common_primary_roles"])))


def build_direct_edge_evidence_v4(
    *, strict_receipt, ref_contact=None, cand_contact=None, ref_safe=None, cand_safe=None,
    scenario_identity_match=False, observations_match=False, earlier_scene_contact_mismatch=None,
    prefix_end_applied_frame=None, first_mismatch_tick=None, divergence_kind=None,
    ref_first_contact_tick=None, actuation_source_tick=None,
) -> DirectEdgeEvidenceV4:
    """Authorize only endpoints supported by the measured prefix and both contact logs.

    observations_match covers feedback as well as sensor packets through the
    decision generating the relevant application or common contact frame.
    """
    from .contact_adjudication import ContactProfile, contact_prefix_before, contact_signature

    def profile(value):
        return ContactProfile.from_dict(value) if isinstance(value, Mapping) else value

    ref, cand = profile(ref_contact), profile(cand_contact)
    if any(p is not None and type(p) is not ContactProfile for p in (ref, cand)):
        raise ValueError("invalid direct edge contact profile")
    if any(s is not None and type(s) is not bool for s in (ref_safe, cand_safe)):
        raise ValueError("invalid direct edge safety label")
    c = ref.first_tick if ref is not None else ref_first_contact_tick
    if ref_first_contact_tick is not None and c != ref_first_contact_tick:
        raise ValueError("conflicting reference contact clocks")
    data = (asdict(strict_receipt) if type(strict_receipt) is EpisodeCouplingOutcome
            else dict(strict_receipt))
    outcome = _coupling_from_metadata(data)
    kind = data.get("divergence_kind") if divergence_kind is None else divergence_kind
    # An applied-only legacy receipt supplies neither the selected intervention
    # nor its FIFO origin. Do not infer either from its physical change clock.
    if actuation_source_tick is None:
        actuation_source_tick = data.get("actuation_source_tick")
    if (data.get("divergence_kind", kind) != kind or data.get("ref_first_contact_tick", c) != c
            or data.get("actuation_source_tick", actuation_source_tick) != actuation_source_tick):
        raise ValueError("conflicting direct edge metadata")
    data.update(ref_first_contact_tick=c, divergence_kind=kind, actuation_source_tick=actuation_source_tick)
    end, mismatch = prefix_end_applied_frame, first_mismatch_tick
    applied = outcome.first_divergence_applied_frame
    prefix_ok = (scenario_identity_match is True and observations_match is True
                 and earlier_scene_contact_mismatch is False and kind != _GEAR_ONLY
                 and outcome.reason not in _UNATTRIBUTED
                 and not (ref_safe is True and c is not None)
                 and not (cand_safe is True and cand is not None and cand.first_tick is not None))
    same_primary = (ref is not None and cand is not None and c is not None
                    and c == cand.first_tick and bool(ref.primary_roles)
                    and ref.primary_roles == cand.primary_roles)
    strict = (prefix_ok and outcome.coupled_through_divergence and end is not None
              and _strict_chronology_v4(outcome, data))
    if outcome.diverged:
        strict = (strict and outcome.reason == "applied_divergence" and applied is not None
                  and mismatch == outcome.first_divergence_tick
                  and end >= applied - 1
                  and contact_prefix_before(ref, applied) == contact_prefix_before(cand, applied)
                  and not (same_primary and applied == c and outcome.first_divergence_tick == c - 1))
    else:
        strict = (strict and outcome.reason == "no_divergence" and mismatch is None
                  and ref is not None and cand is not None and contact_signature(ref) == contact_signature(cand)
                  and ref_safe == cand_safe)
    common = (not strict and prefix_ok and same_primary and not outcome.diverged and outcome.reason != "no_divergence"
              and ref.raw_events is not None and cand.raw_events is not None
              and end is not None and end >= c and mismatch is not None and mismatch >= c
              and all(t is None or t >= c for t in
                      (outcome.first_divergence_tick, outcome.coupling_failure_tick)))
    credit = (strict and outcome.precedes_contact(c) and cand_safe is not False
              and (cand is None or cand.first_tick is None))
    payload = dict(
        classification="STRICT_CAUSAL" if strict else "COMMON_PRIMARY_ONLY" if common else "UNRESOLVED",
        strict_receipt=data, prefix_end_applied_frame=end, first_mismatch_tick=mismatch,
        common_primary_tick=c if common else None,
        common_primary_roles=tuple(sorted(ref.primary_roles)) if common else (),
        primary_verified=bool(strict or common), suffix_verified=strict,
        rescue_credit_allowed=credit, retention_credit_allowed=credit, exposure_verified=strict)
    return DirectEdgeEvidenceV4(**payload, evidence_digest=canonical_digest(payload))
