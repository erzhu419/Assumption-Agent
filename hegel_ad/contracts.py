"""Versioned messages. The policy boundary accepts only validated sensor packets.

Time is in decision ticks. effective_t records the actuator interface receipt,
never the hidden time at which the plant responds to the command.
"""

from dataclasses import dataclass, fields
from math import isfinite
from typing import ClassVar

SCHEMA_VERSION = "1.0"


class _Message:
    __slots__ = ()
    schema_version: ClassVar[str] = SCHEMA_VERSION


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _tick(t):
    return type(t) is int and t >= 0


def _number(x):
    return type(x) in (int, float) and isfinite(x)


def _vector(xs, size=None):
    return (type(xs) is tuple and (size is None or len(xs) == size)
            and all(_number(x) for x in xs))


@dataclass(frozen=True, slots=True)
class CrossBackendAction(_Message):
    accel_mps2: float
    steer_or_lane: float
    duration_s: float
    mode: str

    def __post_init__(self):
        _require(_vector((self.accel_mps2, self.steer_or_lane, self.duration_s))
                 and self.duration_s > 0 and type(self.mode) is str and bool(self.mode),
                 "invalid action")


@dataclass(frozen=True, slots=True)
class CommandReceipt(_Message):
    t: int
    pre_shield_action: CrossBackendAction
    post_shield_action: CrossBackendAction
    status: str
    shield_overrode: bool
    effective_t: int | None

    def __post_init__(self):
        _require(_tick(self.t) and type(self.status) is str
                 and self.status in ("accepted", "clamped", "rejected")
                 and type(self.shield_overrode) is bool, "invalid receipt")
        _require((self.effective_t is None and self.status == "rejected")
                 or (_tick(self.effective_t) and self.effective_t >= self.t),
                 "invalid effective time")
        for a in (self.pre_shield_action, self.post_shield_action):
            _require(type(a) is CrossBackendAction, "invalid receipt action")
            a.__post_init__()


@dataclass(frozen=True, slots=True)
class ObservationPacket(_Message):
    t: int
    x: float
    y: float
    psi: float
    vx: float
    vy: float
    r: float
    delta_meas: float
    a_meas: float
    neighbors: tuple[tuple[float, float, float, float], ...] = ()
    lane_bounds: tuple[float, float] = (-5.55, 5.55)
    valid_action_mask: tuple[bool, ...] = (True,) * 7
    receipts: tuple[CommandReceipt, ...] = ()
    lane_max_speed_mps: float = 18.0
    next_tls: tuple[bool, float, str] = (False, 0.0, "")

    @property
    def ego(self) -> tuple[float, ...]:
        return self.x, self.y, self.psi, self.vx, self.vy, self.r, self.delta_meas, self.a_meas

    def __post_init__(self):
        _require(_tick(self.t) and _vector(self.ego, 8), "invalid telemetry")
        _require(type(self.neighbors) is tuple and all(_vector(n, 4) for n in self.neighbors),
                 "expected only relative neighbor kinematics")
        _require(_vector(self.lane_bounds, 2) and self.lane_bounds[0] < self.lane_bounds[1],
                 "invalid lane bounds")
        _require(type(self.valid_action_mask) is tuple
                 and all(type(b) is bool for b in self.valid_action_mask), "invalid action mask")
        _require(type(self.receipts) is tuple, "invalid receipts")
        for receipt in self.receipts:
            _require(type(receipt) is CommandReceipt, "invalid nested receipt")
            receipt.__post_init__()
            _require(receipt.t <= self.t and
                     (receipt.effective_t is None or receipt.effective_t <= self.t),
                     "unarrived receipt")
        _require(_number(self.lane_max_speed_mps) and self.lane_max_speed_mps > 0,
                 "invalid lane speed limit")
        _require(type(self.next_tls) is tuple and len(self.next_tls) == 3
                 and type(self.next_tls[0]) is bool
                 and _number(self.next_tls[1]) and self.next_tls[1] >= 0
                 and type(self.next_tls[2]) is str
                 and (self.next_tls == (False, 0.0, "") if not self.next_tls[0]
                      else (len(self.next_tls[2]) == 1 and self.next_tls[2] in "rygGuOos")),
                 "invalid signal state")


def validate_observation_packet(packet) -> ObservationPacket:
    """Closed schema, including nested values. Reject subclasses with side channels."""
    if type(packet) is dict:
        allowed = {f.name for f in fields(ObservationPacket)}
        _require(packet.keys() <= allowed, "unknown observation field")
        try:
            return ObservationPacket(**packet)
        except TypeError as exc:
            raise ValueError("incomplete observation") from exc
    _require(type(packet) is ObservationPacket, "untrusted observation type or attributes")
    packet.__post_init__()
    return packet


@dataclass(frozen=True, slots=True)
class PredictionCommitment(_Message):
    t: int
    model_id: str
    y_hat: tuple[float, ...]
    scale_L: tuple[float, ...]  # diagonal, fixed for the episode

    def __post_init__(self):
        _require(_tick(self.t) and type(self.model_id) is str and bool(self.model_id)
                 and _vector(self.y_hat) and bool(self.y_hat)
                 and _vector(self.scale_L, len(self.y_hat)) and min(self.scale_L) > 0,
                 "invalid one-step prediction")


@dataclass(frozen=True, slots=True)
class EvidenceNode(_Message):
    node_id: str
    kind: str
    valid_from_t: int
    provenance_ids: tuple[str, ...] = ()
    status: str = "active"

    def __post_init__(self):
        _require(type(self.node_id) is str and bool(self.node_id)
                 and self.kind in ("obs", "val", "law", "memo", "cert", "sensor_cal")
                 and _tick(self.valid_from_t)
                 and type(self.provenance_ids) is tuple
                 and all(type(p) is str and p for p in self.provenance_ids)
                 and self.status in ("active", "provisional", "revoked"), "invalid evidence")


@dataclass(frozen=True, slots=True)
class DependencyEdge(_Message):
    source_id: str
    target_id: str

    def __post_init__(self):
        _require(bool(self.source_id) and bool(self.target_id) and self.source_id != self.target_id,
                 "invalid dependency")


@dataclass(frozen=True, slots=True)
class CertifiedActionSet(_Message):
    t: int
    certified_actions: tuple[CrossBackendAction, ...]
    common_backup_id: str | None
    infeasible_flag: bool
    probe_allowed: bool

    def __post_init__(self):
        _require(_tick(self.t) and type(self.certified_actions) is tuple
                 and all(type(a) is CrossBackendAction for a in self.certified_actions)
                 and self.infeasible_flag is (not self.certified_actions)
                 and (self.infeasible_flag or bool(self.common_backup_id))
                 and (not self.probe_allowed or len(self.certified_actions) >= 2),
                 "inconsistent certificate")


@dataclass(frozen=True, slots=True)
class EvalTruthRecord(_Message):
    """Evaluator output. No method on a controller takes this type."""

    true_regime: str
    contact: bool
    drivable_area_violation: bool
    min_clearance_m: float
    min_ttc_s: float
    progress_m: float
    utility_u: float
    t_info: int | None
    t_last: int | None
    wrong_way: bool = False
    red_light_violation: bool = False
    valid_trial: bool = True

    def __post_init__(self):
        violations = (self.contact, self.drivable_area_violation, self.wrong_way,
                      self.red_light_violation)
        _require(all(type(v) is bool for v in violations) and type(self.valid_trial) is bool,
                 "hard violations and valid_trial must be boolean")
        _require(0 <= self.utility_u <= 1
                 and ((self.valid_trial and not any(violations)) or self.utility_u == 0),
                 "invalid utility")
