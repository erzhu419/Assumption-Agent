"""Closed-loop SUMO 1.27.1 driving on the RESCO Cologne8 corridor.

The harness owns the adapter. Pass only the observation and arrived command
receipts to a policy. Evaluator snapshots travel separately to eval_sink.
The decision clock starts at insertion (tick 0), independent of SUMO time.
"""

import os
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from hashlib import sha256
from importlib.util import find_spec
from math import inf, isclose, isfinite
from pathlib import Path
from typing import ClassVar
from xml.etree import ElementTree

import libsumo as sumo

from .bicycle2d import CONTROL_DT, LANE_SHIFTS, LANE_WIDTH, MODES, candidates
from .contracts import (
    CommandReceipt, CrossBackendAction, ObservationPacket, validate_observation_packet,
)
from .detection import conformal_threshold, fit_scale, residual, window_statistic
from .seeding import derive_seed


def _default_cfg() -> str:
    override = os.environ.get("HEGEL_SUMO_CFG")
    if override:
        return str(Path(override).expanduser())
    relative = Path("nets/RESCO/cologne8/cologne8.sumocfg")
    local = Path.home() / "mine_code/sumo-rl/sumo_rl" / relative
    if local.is_file():
        return str(local)
    # Locate packaged data without importing sumo_rl or its training stack.
    spec = find_spec("sumo_rl")
    if spec is not None and spec.submodule_search_locations:
        for root in spec.submodule_search_locations:
            candidate = Path(root) / relative
            if candidate.is_file():
                return str(candidate)
    return str(local)  # Explicit cfg paths still work without a default installation.


DEFAULT_CFG = _default_cfg()
DEFAULT_ROUTE = ("-186623965#18", "-186623965#16", "-186623965#14")
DT = 0.1
EGO = "ego"
EGO_LENGTH = 4.3
LANE_CHANGE_MODE = 0
SCHEMA_VERSION = "1.0"
_MODE_DELTAS = dict(zip(MODES, LANE_SHIFTS, strict=True))
SUMO_CHANNELS = (0, 1, 3, 7)  # distance, discrete lane center, speed, acceleration
SUMO_ZERO_TOL = 1e-9  # SI units, before scale fitting or standardization


def sumo_map_hashes(cfg=DEFAULT_CFG) -> dict[str, str]:
    """Hash the configuration and the network and demand files it actually names."""
    path = Path(cfg).expanduser()
    config = path.read_bytes()
    root = ElementTree.fromstring(config)
    hashes = {"sumocfg": sha256(config).hexdigest()}
    for key, tag in (("net.xml", "net-file"), ("rou.xml", "route-files")):
        element = root.find(f"input/{tag}")
        name = element.get("value", "").strip() if element is not None else ""
        if not name or "," in name:
            raise ValueError(f"expected one {tag} input in {path}")
        hashes[key] = sha256((path.parent / name).read_bytes()).hexdigest()
    return hashes


def _finite(x):
    return type(x) in (float, int) and isfinite(x)


@dataclass(frozen=True, slots=True)
class SumoAction:
    schema_version: ClassVar[str] = SCHEMA_VERSION
    accel_mps2: float
    lane_delta: int = 0

    def __post_init__(self):
        if not _finite(self.accel_mps2):
            raise ValueError("accel_mps2 must be finite")
        if type(self.lane_delta) is not int or self.lane_delta not in (-1, 0, 1):
            raise ValueError("lane_delta must be -1, 0 or 1")

    def to_contract_dict(self, *, duration_s=DT):
        if self.lane_delta:
            side = "left" if self.lane_delta == 1 else "right"
            mode = "brake_" + side if self.accel_mps2 < 0 else side
        elif self.accel_mps2 < 0:
            # Midpoint of the shared mild (-2) and hard (-6) brake commands.
            mode = "hard_brake" if self.accel_mps2 <= -4 else "mild_brake"
        else:
            mode = "hold"
        return dict(accel_mps2=self.accel_mps2, steer_or_lane=self.lane_delta,
                    duration_s=duration_s, mode=mode)


def action_to_sumo(action: CrossBackendAction) -> SumoAction:
    """A shared mode specifies the lane maneuver even with continuous steering."""
    if type(action) is not CrossBackendAction:
        raise TypeError("expected CrossBackendAction")
    delta = _MODE_DELTAS.get(action.mode, round(action.steer_or_lane))
    return SumoAction(action.accel_mps2, delta)


def sumo_forecast(packet, action, model, history, *, dim=None):
    """Predict the nominal 0.2 s SUMO command using only the visible prefix.

    The bicycle grid's tire and actuator variants share one response under
    setSpeed/changeLane. SUMO updates distance with each new speed and reports
    acceleration from the last simulator step, including when braking to zero.
    """
    if not isclose(action.duration_s, CONTROL_DT):
        raise ValueError("expected a 0.2 s SUMO controller action")
    command = action_to_sumo(action)
    accel = min(3., max(-6., command.accel_mps2))
    x, speed = packet.x, packet.vx
    for _ in range(2):
        previous = speed
        speed = max(0., previous + DT * accel)
        x += DT * speed
    y = packet.y + command.lane_delta * LANE_WIDTH
    values = (x, y, 0., speed, 0., 0., 0., (speed - previous) / DT)
    return values + (0.,) if dim == 9 or len(packet.neighbors) >= 2 else values


def replay_sumo(trace, calibration, *, audit=None):
    """Replay raw packet/action/arrival records with the native SUMO calibration.

    Controller traces already carry the shared prediction. For plain imported
    transitions, reconstruct it from the pre-step packet and executed command.
    The native response has no history or grid-model dependence.
    """
    from .baselines import _SharedForecastTransition
    from .hegel_symbolic import GRID, replay

    if (calibration.predictor is not sumo_forecast or calibration.active_channels != SUMO_CHANNELS
            or calibration.zero_tol != SUMO_ZERO_TOL):
        raise ValueError("expected native SUMO calibration")
    steps = tuple(_SharedForecastTransition(
        step.packet, step.action, step.arrived,
        sumo_forecast(step.packet, step.action, GRID["nominal"], (), dim=len(calibration.scale)),
        calibration.zero_tol) for step in trace)
    return replay(steps, calibration.scale, calibration.thresholds, audit=audit,
                  active_channels=calibration.active_channels, predictor=calibration.predictor)


@dataclass(frozen=True, slots=True)
class _NativeTraffic:
    """Fixed social-driver intervention recorded in the replay metadata."""

    lc_assertive: float = 2.0
    impatience: float = 0.8
    tau_s: float = 0.65


@dataclass(frozen=True, slots=True)
class SumoShiftSpec:
    """Separate experimental channels. Brake delay and cap are adapter interventions."""

    shift_kind: str = "nominal"
    brake_lag_steps: int = 0
    max_decel_mps2: float = 6.0
    native_traffic: _NativeTraffic | None = field(init=False, default=None)

    def __post_init__(self):
        if self.shift_kind not in ("nominal", "adapter_ego", "sumo_native_traffic"):
            raise ValueError("unknown SUMO shift")
        if type(self.brake_lag_steps) is not int or self.brake_lag_steps < 0:
            raise ValueError("brake_lag_steps must be a nonnegative integer")
        if not _finite(self.max_decel_mps2) or not 0 < self.max_decel_mps2 <= 6:
            raise ValueError("max_decel_mps2 must be in (0, 6]")
        changed = self.brake_lag_steps > 0 or self.max_decel_mps2 < 6
        if changed != (self.shift_kind == "adapter_ego"):
            raise ValueError("only adapter_ego requires a brake delay or reduced deceleration cap")
        if self.shift_kind == "sumo_native_traffic":
            object.__setattr__(self, "native_traffic", _NativeTraffic())

    @property
    def validation_scope(self):
        return {
            "nominal": "nominal",
            "adapter_ego": "cross_network_traffic_transfer",
            "sumo_native_traffic": "sumo_native_interaction_shift",
        }[self.shift_kind]


@dataclass(frozen=True, slots=True)
class SumoEpisodeReceipt:
    """Harness-only replay inputs and insertion outcome, including blocked starts."""

    cfg: str
    route: tuple[str, ...]
    seed: int
    begin_time: float
    warmup_steps: int
    depart_lane: int
    depart_pos_m: float
    depart_speed_mps: float
    speed_mode: int
    lane_change_mode: int
    shift: SumoShiftSpec
    validation_scope: str
    departure_blocked: bool
    control_substeps: int = 1


@dataclass(frozen=True, slots=True)
class SumoNeighbor:
    """Relative velocity always means other minus ego."""

    present: bool
    bumper_gap_m: float
    rel_speed_mps: float


@dataclass(frozen=True, slots=True)
class SumoTLS:
    present: bool
    dist_m: float
    state_char: str


_NO_NEIGHBOR = SumoNeighbor(False, 0.0, 0.0)
_NO_TLS = SumoTLS(False, 0.0, "")
_NEIGHBORS = ("lead", "left_lead", "right_lead", "follow", "left_follow", "right_follow")


@dataclass(frozen=True, slots=True)
class SumoObservation:
    schema_version: ClassVar[str] = SCHEMA_VERSION
    t: int
    speed_mps: float
    accel_mps2: float
    distance_m: float
    lane_index: int
    lane_pos_m: float
    lane_length_m: float
    lane_max_speed_mps: float
    lead: SumoNeighbor
    left_lead: SumoNeighbor
    right_lead: SumoNeighbor
    follow: SumoNeighbor
    left_follow: SumoNeighbor
    right_follow: SumoNeighbor
    next_tls: SumoTLS
    can_lane_left: bool
    can_lane_right: bool

    def to_contract_dict(self, *, receipts: tuple[CommandReceipt, ...] = ()):
        """P0-02 road coordinates with fixed leader and adjacent vehicle roles."""
        validate_observation(self)

        def relative(other, dy, sign=1):
            if not other.present:
                return 120.0, dy, 0.0, 0.0
            # The stock Cologne cars have equal lengths. TTC retains native gaps.
            return sign * (other.bumper_gap_m + EGO_LENGTH), dy, other.rel_speed_mps, 0.0

        adjacent = ((self.left_lead, LANE_WIDTH, 1), (self.right_lead, -LANE_WIDTH, 1),
                    (self.left_follow, LANE_WIDTH, -1), (self.right_follow, -LANE_WIDTH, -1))
        nearest = min((item for item in adjacent if item[0].present),
                      key=lambda item: item[0].bumper_gap_m, default=None)
        neighbors = (relative(self.lead, 0.0),)
        if nearest is not None:
            neighbors += (relative(*nearest),)
        # Lane indices and all relative offsets use the same tracker grid.
        # Physical lane widths remain internal to SUMO.
        left, right = self.can_lane_left, self.can_lane_right
        center = min(self.lane_index - 1, 1) * LANE_WIDTH
        third_lane = self.lane_index >= 2 or (self.lane_index == 1 and left)
        tls = self.next_tls
        return dict(t=self.t, x=self.distance_m, y=center,
                    psi=0.0, vx=self.speed_mps, vy=0.0, r=0.0,
                    delta_meas=0.0, a_meas=self.accel_mps2,
                    neighbors=neighbors,
                    lane_bounds=(-1.5 * LANE_WIDTH, (1.5 if third_lane else .5) * LANE_WIDTH),
                    valid_action_mask=(True, True, True, left, right, left, right),
                    receipts=receipts, lane_max_speed_mps=self.lane_max_speed_mps,
                    next_tls=(tls.present, tls.dist_m, tls.state_char))


def validate_observation(obs: SumoObservation | dict) -> SumoObservation:
    """Validate the complete native sensor schema, including nested values."""
    if type(obs) is dict:
        data = obs.copy()
        try:
            for name in _NEIGHBORS:
                if type(data[name]) is dict:
                    data[name] = SumoNeighbor(**data[name])
            if type(data["next_tls"]) is dict:
                data["next_tls"] = SumoTLS(**data["next_tls"])
            obs = SumoObservation(**data)
        except (KeyError, TypeError) as exc:
            raise ValueError("unknown or missing observation field") from exc
    if type(obs) is not SumoObservation:
        raise ValueError("untrusted observation type")
    if (type(obs.t) is not int or obs.t < 0
            or type(obs.lane_index) is not int or obs.lane_index < 0
            or type(obs.can_lane_left) is not bool or type(obs.can_lane_right) is not bool
            or not all(map(_finite, (obs.speed_mps, obs.accel_mps2, obs.distance_m,
                                     obs.lane_pos_m, obs.lane_length_m, obs.lane_max_speed_mps)))):
        raise ValueError("invalid ego sensor or action mask")
    for name in _NEIGHBORS:
        n = getattr(obs, name)
        if (type(n) is not SumoNeighbor or type(n.present) is not bool
                or not _finite(n.bumper_gap_m) or not _finite(n.rel_speed_mps)
                or (not n.present and n != _NO_NEIGHBOR)):
            raise ValueError("invalid relative neighbor")
    tls = obs.next_tls
    if (type(tls) is not SumoTLS or type(tls.present) is not bool
            or not _finite(tls.dist_m) or type(tls.state_char) is not str
            or (tls.present and (len(tls.state_char) != 1 or tls.state_char not in "rRyYgGuosO"))
            or (not tls.present and tls != _NO_TLS)):
        raise ValueError("invalid current signal")
    return obs


@dataclass(frozen=True, slots=True)
class SumoCommandReceipt:
    """Keep upstream shielding, adapter bounds, and measured response distinct."""

    schema_version: ClassVar[str] = SCHEMA_VERSION
    t: int
    pre_shield_action: SumoAction
    requested: SumoAction
    applied: SumoAction
    status: str
    speed_mode: int
    lane_change_mode: int
    realized_accel_mps2: float | None
    lane_change_acknowledged: bool

    def to_contract_dict(self, action_type=dict, *, duration_s=DT):
        """Pass CrossBackendAction as action_type for direct CommandReceipt construction."""
        def convert(action):
            return action_type(**action.to_contract_dict(duration_s=duration_s))

        return dict(t=self.t, pre_shield_action=convert(self.pre_shield_action),
                    post_shield_action=convert(self.applied),
                    status=self.status, shield_overrode=self.pre_shield_action != self.requested,
                    effective_t=self.t)


@dataclass(frozen=True, slots=True)
class SumoEvalTruth:
    """Cumulative evaluator-only events. No lateral jerk is inferred from a lane jump."""

    schema_version: ClassVar[str] = SCHEMA_VERSION
    t: int
    shift_kind: str
    validation_scope: str
    departure_blocked: bool
    collision: bool = False
    red_light_violation: bool = False
    dac_invalid_lane_requests: int = 0
    dac_unlawful_lane_transitions: int = 0
    ego_teleports: int = 0
    emergency_stops: int = 0
    min_clearance_m: float = inf
    min_ttc_s: float = inf
    longitudinal_jerk_mps3: float | None = None
    max_abs_longitudinal_jerk: float = 0.0
    progress_m: float = 0.0
    route_completed: bool = False
    utility_u: float = 0.0
    score_name: str = field(init=False, default="CustomClosedLoopScore")
    custom_closed_loop_score: float = field(init=False)
    nc: bool = field(init=False)

    def __post_init__(self):
        """Gate utility on legal requests and the scout's 1.5 s TTC threshold."""
        if self.departure_blocked:
            object.__setattr__(self, "utility_u", 0.0)
        passed = not self.dac_invalid_lane_requests and self.min_ttc_s >= 1.5
        object.__setattr__(self, "custom_closed_loop_score", self.utility_u if passed else 0.0)
        object.__setattr__(self, "nc", not self.collision)

    def to_contract_dict(self, *, t_info=None, t_last=None):
        return dict(true_regime=self.shift_kind, contact=self.collision,
                    drivable_area_violation=bool(self.dac_unlawful_lane_transitions),
                    wrong_way=False, red_light_violation=self.red_light_violation,
                    min_clearance_m=self.min_clearance_m, min_ttc_s=self.min_ttc_s,
                    progress_m=self.progress_m, utility_u=self.utility_u,
                    t_info=t_info, t_last=t_last, valid_trial=not self.departure_blocked)


def _neighbor(pair, ego_speed, *, behind=False):
    if not pair or not pair[0]:
        return _NO_NEIGHBOR
    other, gap = pair
    v = sumo.vehicle
    return SumoNeighbor(True, gap + v.getMinGap(other if behind else EGO),
                        v.getSpeed(other) - ego_speed)


def _lane_mask(lane, index):
    if lane.startswith(":"):
        return False, False
    # getBestLanes is indexed from the right. Field 4 is allowsContinuation.
    best = sumo.vehicle.getBestLanes(EGO)
    vehicle_class = sumo.vehicle.getVehicleClass(EGO)

    def allowed(delta):
        target = index + delta
        return (0 <= target < len(best) and best[target][4]
                and vehicle_class not in sumo.lane.getDisallowed(best[target][0])
                and vehicle_class in sumo.lane.getChangePermissions(lane, delta))

    return allowed(1), allowed(-1)


def _observe(t):
    v = sumo.vehicle
    lane = v.getLaneID(EGO)
    index = v.getLaneIndex(EGO)
    speed = v.getSpeed(EGO)
    signals = v.getNextTLS(EGO)
    tls = SumoTLS(True, signals[0][2], signals[0][3]) if signals else _NO_TLS

    def adjacent(pairs, *, behind=False):
        return _neighbor(pairs[0] if pairs else None, speed, behind=behind)

    return validate_observation(SumoObservation(
        t, speed, v.getAcceleration(EGO), v.getDistance(EGO), index,
        v.getLanePosition(EGO), sumo.lane.getLength(lane), sumo.lane.getMaxSpeed(lane),
        _neighbor(v.getLeader(EGO), speed),
        adjacent(v.getLeftLeaders(EGO)), adjacent(v.getRightLeaders(EGO)),
        _neighbor(v.getFollower(EGO), speed, behind=True),
        adjacent(v.getLeftFollowers(EGO), behind=True),
        adjacent(v.getRightFollowers(EGO), behind=True),
        tls, *_lane_mask(lane, index),
    ))


def _ttc(gap, closing):
    if gap <= 0.0:
        return 0.0
    return gap / closing if closing > 0.0 else inf


def _margins(obs, lane_delta=0, *, just_changed=False):
    """Monitor both ends of the current gap and any pending target gap."""
    relevant = [(obs.lead, -1), (obs.follow, 1)]
    if just_changed:
        lane_delta = 0  # The target is now the observed lane.
    if lane_delta == 1:
        relevant.extend(((obs.left_lead, -1), (obs.left_follow, 1)))
    elif lane_delta == -1:
        relevant.extend(((obs.right_lead, -1), (obs.right_follow, 1)))
    clearance = ttc = inf
    for other, sign in relevant:
        if not other.present:
            continue
        # A signed bumper overlap in the sensor corresponds to zero clearance.
        gap = max(0.0, other.bumper_gap_m)
        clearance = min(clearance, gap)
        ttc = min(ttc, _ttc(gap, sign * other.rel_speed_mps))
    return clearance, ttc


def _leader_gap(follower, leader, reported):
    v = sumo.vehicle
    gap = reported + v.getMinGap(follower)
    if reported <= 0.0:
        # SUMO can clip the reported gap at zero across connectors. Driving
        # distance is front to front, including when the leader is internal.
        d = v.getDrivingDistance(follower, v.getRoadID(leader), v.getLanePosition(leader))
        if d >= 0.0:
            gap = min(gap, d - v.getLength(leader))
    return max(0.0, gap)


def _reaches_lane(other, target):
    lane = sumo.vehicle.getLaneID(other)
    # getNextLinks skips the connector already being traversed.
    return (lane == target
            or (lane.startswith(":") and any(link[0] == target for link in sumo.lane.getLinks(lane)))
            or any(link[0] == target for link in sumo.vehicle.getNextLinks(other)))


def _evaluation_margins(obs, lane_delta=0, *, just_changed=False):
    """Keep extended lookups and other vehicles' planned routes out of _observe."""
    clearance, ttc = _margins(obs, lane_delta, just_changed=just_changed)
    v = sumo.vehicle

    def include(gap, closing):
        nonlocal clearance, ttc
        clearance = min(clearance, gap)
        ttc = min(ttc, _ttc(gap, closing))

    pair = v.getLeader(EGO, max(200.0, 5.0 * obs.speed_mps))
    if pair and pair[0]:
        include(_leader_gap(EGO, *pair), obs.speed_mps - v.getSpeed(pair[0]))

    target = None
    if lane_delta and not just_changed:
        leaders = v.getLeftLeaders(EGO) if lane_delta == 1 else v.getRightLeaders(EGO)
        followers = v.getLeftFollowers(EGO) if lane_delta == 1 else v.getRightFollowers(EGO)
        for leader, reported in leaders:
            include(_leader_gap(EGO, leader, reported), obs.speed_mps - v.getSpeed(leader))
        for follower, reported in followers:
            include(_leader_gap(follower, EGO, reported), v.getSpeed(follower) - obs.speed_mps)
        edge = v.getRoadID(EGO)
        if not edge.startswith(":"):
            target = f"{edge}_{obs.lane_index + lane_delta}"

    for other in v.getIDList():
        if other == EGO:
            continue
        speed = v.getSpeed(other)
        horizon = max(200.0, 5.0 * speed)
        pair = v.getLeader(other, horizon)
        if pair and pair[0] == EGO:
            include(_leader_gap(other, *pair), speed - obs.speed_mps)
        if target:
            # A nearer follower can mask a faster one on a different connector.
            d = v.getDrivingDistance(other, edge, obs.lane_pos_m)
            if 0.0 <= d <= horizon and _reaches_lane(other, target):
                include(max(0.0, d - v.getLength(EGO)), speed - obs.speed_mps)
    return clearance, ttc


@dataclass(frozen=True, slots=True)
class _EgoEvents:
    collision: bool
    arrived: bool
    emergency_stop: bool


def _ego_events() -> _EgoEvents:
    """Read lifecycle events before making any queries on a possibly removed ego."""
    sim = sumo.simulation
    if EGO in sim.getStartingTeleportIDList():
        raise AssertionError("ego teleported despite collision.action warn")
    collision = any(EGO in (c.collider, c.victim) for c in sim.getCollisions())
    if collision != (EGO in sim.getCollidingVehiclesIDList()):
        raise AssertionError("inconsistent SUMO collision telemetry")
    return _EgoEvents(collision, EGO in sim.getArrivedIDList(),
                      EGO in sim.getEmergencyStoppingVehiclesIDList())


def _connection_lanes(via, dst):
    """Collect the crossed link's internal lanes and exits, stopping at each exit."""
    lanes = {dst}
    pending = deque([via] if via else [])
    while pending:
        cur = pending.popleft()
        if cur in lanes:
            continue
        lanes.add(cur)
        for item in sumo.lane.getLinks(cur):
            # libsumo 1.27.1 puts approachedInternal at index 4 after hasFoe.
            # Also accept the layout with approachedInternal at index 3.
            for lane in (item[0], *item[3:5]):
                if isinstance(lane, str) and lane.startswith(":"):
                    pending.append(lane)
            if item[0] and not item[0].startswith(":"):
                lanes.add(item[0])
    return lanes


def _red_entry(incoming, outgoing, approach):
    if incoming.startswith(":") or not approach:
        return False
    source_edge = sumo.lane.getEdgeID(incoming)
    if outgoing is not None and sumo.lane.getEdgeID(outgoing) == source_edge:
        return False
    # getNextTLS may already point downstream. Sample the crossed signal
    # *after* the step, even if SUMO removed ego on a short final edge.
    tls = approach[0][0]
    lights = sumo.trafficlight
    states = lights.getRedYellowGreenState(tls)
    if outgoing is None:
        link = approach[0][1]
        return link >= 0 and states[link].lower() == "r"
    # A simultaneous lane change can select a sibling's connection. Prefer
    # the actual incoming lane when more than one link reaches the same exit.
    sibling = None
    for link, connections in enumerate(lights.getControlledLinks(tls)):
        for src, dst, via in connections:
            if sumo.lane.getEdgeID(src) != source_edge:
                continue
            if outgoing in _connection_lanes(via, dst):
                if src == incoming:
                    return states[link].lower() == "r"
                if sibling is None:
                    sibling = link
    return sibling is not None and states[sibling].lower() == "r"


class SumoAdapter:
    """One process-global libsumo session, owned exclusively by a with block.

    Entering starts a fresh episode. reset() repeats all startup and warmup
    steps. An absent initial observation means the requested spawn was blocked.
    Each decision spans control_substeps SUMO ticks unless the episode ends.
    """

    action_to_sumo = staticmethod(action_to_sumo)

    def __init__(self, *, cfg=DEFAULT_CFG, route=DEFAULT_ROUTE, seed=42,
                 begin_time=25200, warmup_steps=0, speed_mode=96,
                 depart_lane=0, depart_pos_m=25.0, depart_speed_mps=6.0,
                 shift=SumoShiftSpec(), control_substeps: int = 1,
                 eval_sink: Callable[[SumoEvalTruth], None] | None = None):
        if type(speed_mode) is not int or not 0 <= speed_mode <= 127:
            raise ValueError("speed_mode must be a seven-bit integer")
        if type(warmup_steps) is not int or warmup_steps < 0:
            raise ValueError("warmup_steps must be a nonnegative integer")
        if type(control_substeps) is not int or control_substeps < 1:
            raise ValueError("control_substeps must be a positive integer")
        if not route or type(depart_lane) is not int or depart_lane < 0:
            raise ValueError("invalid route or departure lane")
        if (not all(map(_finite, (begin_time, depart_pos_m, depart_speed_mps)))
                or depart_speed_mps < 0 or type(seed) is not int):
            raise ValueError("invalid SUMO initialization")
        self.episode_receipt = SumoEpisodeReceipt(
            str(cfg), tuple(route), seed, begin_time, warmup_steps,
            depart_lane, depart_pos_m, depart_speed_mps, speed_mode,
            LANE_CHANGE_MODE, shift, shift.validation_scope, False, control_substeps,
        )
        self._eval_sink = eval_sink
        self._decision_dt = control_substeps * DT
        self._last_contract_receipt: CommandReceipt | None = None
        self._active = False
        self.observation: SumoObservation | None = None
        self.done = True

    def __enter__(self):
        if self._active or sumo.isLoaded():
            raise RuntimeError("libsumo already has an active session")
        self._active = True
        self.reset()
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._active:
            self._active = False
            self.done = True
            if sumo.isLoaded():
                sumo.close()

    def reset(self) -> SumoObservation | None:
        if not self._active:
            raise RuntimeError("use SumoAdapter as a context manager")
        try:
            if sumo.isLoaded():
                sumo.close()
            self._start()
        except BaseException:
            # __exit__ is not called on a failed __enter__.
            self.close()
            raise
        return self.observation

    def _advance(self):
        sumo.simulationStep()
        traffic = self.episode_receipt.shift.native_traffic
        if traffic is None:
            return
        v = sumo.vehicle
        for social in sumo.simulation.getDepartedIDList():
            if social != EGO:
                v.setParameter(social, "laneChangeModel.lcAssertive", str(traffic.lc_assertive))
                v.setTau(social, traffic.tau_s)
        # SUMO recomputes impatience each step. Keep this intervention
        # active for all surrounding vehicles, including warmup traffic.
        for social in v.getIDList():
            if social != EGO:
                v.setImpatience(social, traffic.impatience)

    def _start(self):
        self._last_contract_receipt = None
        p = self.episode_receipt
        sumo.start([
            "sumo", "-c", p.cfg, "--seed", str(p.seed), "--begin", str(p.begin_time),
            "--step-length", str(DT), "--no-warnings", "--no-step-log",
            "--duration-log.disable", "--collision.action", "warn",
            "--collision.check-junctions", "true", "--collision.mingap-factor", "0",
            "--time-to-teleport", "-1",
        ])
        sumo.route.add("ego_route", p.route)
        for _ in range(p.warmup_steps):
            self._advance()
        v = sumo.vehicle
        v.add(EGO, "ego_route", typeID="pkw", depart="now", departLane=str(p.depart_lane),
              departPos=str(p.depart_pos_m), departSpeed=str(p.depart_speed_mps))
        self._advance()
        events = _ego_events()
        blocked = EGO not in v.getIDList() and not events.arrived
        self.episode_receipt = replace(p, departure_blocked=blocked)
        self.observation = None
        self.done = blocked or events.collision or events.arrived
        self._brakes = deque([0.0] * p.shift.brake_lag_steps)
        gap = ttc = inf
        if not blocked and not events.arrived:
            v.setSpeedMode(EGO, p.speed_mode)
            v.setLaneChangeMode(EGO, p.lane_change_mode)
            v.setSpeedFactor(EGO, 1.0)
            if (v.getSpeedMode(EGO), v.getLaneChangeMode(EGO)) != (p.speed_mode, p.lane_change_mode):
                raise RuntimeError("SUMO did not apply the requested control modes")
            obs = self.observation = _observe(0)
            self._start_distance = obs.distance_m
            end = sumo.lane.getLength(p.route[-1] + "_0")
            self._route_length = v.getDrivingDistance(EGO, p.route[-1], end)
            if self._route_length <= 0:
                raise ValueError("route end unreachable from departure lane")
            gap, ttc = _evaluation_margins(obs)
        if events.collision:
            gap, ttc = min(gap, 0.0), 0.0
        self._record(SumoEvalTruth(
            0, p.shift.shift_kind, p.validation_scope, blocked,
            collision=events.collision, route_completed=events.arrived,
            emergency_stops=int(events.emergency_stop), min_clearance_m=gap, min_ttc_s=ttc,
        ))

    def _record(self, truth):
        self._truth = truth
        if self._eval_sink is not None:
            self._eval_sink(truth)

    def contract_observation(self) -> ObservationPacket | None:
        if self.observation is None:
            return None
        receipts = (self._last_contract_receipt,) if self._last_contract_receipt else ()
        return validate_observation_packet(self.observation.to_contract_dict(receipts=receipts))

    def _actuate(self, obs, command):
        # Delay only the brake channel. A delayed brake takes priority over
        # simultaneous throttle. No shift information enters the command log.
        self._brakes.append(min(command.accel_mps2, 0.0))
        brake = max(self._brakes.popleft(), -self.episode_receipt.shift.max_decel_mps2)
        accel = brake if brake < 0 else max(command.accel_mps2, 0.0)
        sumo.vehicle.setSpeed(EGO, max(0.0, obs.speed_mps + DT * accel))
        if command.lane_delta:
            sumo.vehicle.changeLane(EGO, obs.lane_index + command.lane_delta, DT)

    def step(self, action: SumoAction, *, pre_action: SumoAction | None = None
             ) -> tuple[SumoObservation | None, SumoCommandReceipt]:
        """Execute one post-shield action, retaining any upstream proposal.

        An invalid lateral request leaves longitudinal control active.
        """
        if pre_action is None:
            pre_action = action
        if type(action) is not SumoAction or type(pre_action) is not SumoAction:
            raise TypeError("expected SumoAction")
        receipt, truth = self._execute(action, pre_action)
        self._last_contract_receipt = CommandReceipt(**receipt.to_contract_dict(
            action_type=CrossBackendAction, duration_s=self._decision_dt))
        self._record(truth)
        return self.observation, receipt

    def step_contract(self, post_action: CrossBackendAction, *,
                      pre_action: CrossBackendAction | None = None
                      ) -> tuple[ObservationPacket | None, CommandReceipt]:
        """Require a matching decision clock and preserve the controller's command."""
        if pre_action is None:
            pre_action = post_action
        command = self.action_to_sumo(post_action)
        if not isclose(post_action.duration_s, self._decision_dt):
            raise ValueError(f"action duration_s={post_action.duration_s} does not match "
                             f"SUMO decision period {self._decision_dt} s (control_substeps)")
        native, truth = self._execute(command, self.action_to_sumo(pre_action))
        post = replace(post_action, accel_mps2=native.applied.accel_mps2)
        receipt = CommandReceipt(native.t, pre_action, post, native.status,
                                 shield_overrode=pre_action != post_action, effective_t=native.t)
        self._last_contract_receipt = receipt
        self._record(truth)
        return self.contract_observation(), receipt

    def _execute(self, action: SumoAction, pre_action: SumoAction
                 ) -> tuple[SumoCommandReceipt, SumoEvalTruth]:
        before = self.observation
        if self.done or before is None:
            raise RuntimeError("cannot step an inactive or terminated episode")
        invalid = ((action.lane_delta == 1 and not before.can_lane_left)
                   or (action.lane_delta == -1 and not before.can_lane_right))
        command = SumoAction(min(3.0, max(-6.0, action.accel_mps2)),
                             0 if invalid else action.lane_delta)
        status = "rejected" if invalid else "clamped" if command != action else "accepted"
        truth = replace(self._truth, t=before.t + 1,
                        dac_invalid_lane_requests=self._truth.dac_invalid_lane_requests + invalid)
        p = self.episode_receipt
        after, truth, acknowledged = self._substep(before, command, truth)
        for _ in range(1, p.control_substeps):
            if self.done:
                break
            # Continue the longitudinal command without reissuing a lane change.
            after, truth, _ = self._substep(after, SumoAction(command.accel_mps2), truth)
        self.observation = after
        receipt = SumoCommandReceipt(
            before.t, pre_action, action, command, status, p.speed_mode, p.lane_change_mode,
            after.accel_mps2 if after is not None else None, acknowledged,
        )
        return receipt, truth

    def _substep(self, before, command, truth):
        """Sample events, margins and actuator dynamics at the SUMO physics rate."""
        v = sumo.vehicle
        incoming, approach = v.getLaneID(EGO), v.getNextTLS(EGO)
        pre_margins = _evaluation_margins(before, command.lane_delta)
        self._actuate(before, command)
        self._advance()
        events = _ego_events()
        self.done = events.collision or events.arrived
        if not events.arrived and EGO not in v.getIDList():
            raise RuntimeError("ego disappeared without arrival or teleport")
        after = None if events.arrived else _observe(truth.t)
        lane = None if events.arrived else v.getLaneID(EGO)
        red = _red_entry(incoming, lane, approach)
        acknowledged = unlawful = False
        if after is not None:
            delta = after.lane_index - before.lane_index
            acknowledged = command.lane_delta != 0 and delta == command.lane_delta
            # A junction may renumber lanes without a lateral maneuver.
            if delta and not acknowledged:
                unlawful = sumo.lane.getEdgeID(incoming) == sumo.lane.getEdgeID(lane)

        truth = self._evaluate(truth, before, after, events, pre_margins, command.lane_delta,
                               acknowledged=acknowledged, red=red, unlawful=unlawful)
        return after, truth, acknowledged

    def _evaluate(self, old, before, after, events, pre_margins, lane_delta, *,
                  acknowledged, red, unlawful):
        gap, ttc = pre_margins
        jerk = None
        peak_jerk = old.max_abs_longitudinal_jerk
        progress = self._route_length
        if after is not None:
            post_gap, post_ttc = _evaluation_margins(after, lane_delta, just_changed=acknowledged)
            gap, ttc = min(gap, post_gap), min(ttc, post_ttc)
            jerk = (after.accel_mps2 - before.accel_mps2) / DT
            peak_jerk = max(peak_jerk, abs(jerk))
            progress = max(0.0, after.distance_m - self._start_distance)
        if events.collision:
            gap, ttc = min(gap, 0.0), 0.0
        red = red or old.red_light_violation
        violations = old.dac_unlawful_lane_transitions + unlawful
        utility = 0.0 if events.collision or red or violations else min(1.0, progress / self._route_length)
        return replace(
            old, collision=events.collision, red_light_violation=red,
            dac_unlawful_lane_transitions=violations,
            emergency_stops=old.emergency_stops + events.emergency_stop,
            min_clearance_m=min(old.min_clearance_m, gap), min_ttc_s=min(old.min_ttc_s, ttc),
            longitudinal_jerk_mps3=jerk, max_abs_longitudinal_jerk=peak_jerk,
            progress_m=progress,
            route_completed=events.arrived, utility_u=utility,
        )


def _sumo_errors(seed, lane, speed, ticks, maneuver):
    """One complete real episode on the nominal plant, forecast before stepping."""
    from .baselines import nominal_step
    from .hegel_symbolic import GRID, measurement

    with SumoAdapter(seed=seed, depart_lane=lane, depart_speed_mps=speed,
                     control_substeps=2) as env:
        if env.done:
            raise ValueError("incomplete SUMO calibration episode")
        packet = env.contract_observation()
        history, backup = (), None
        # Change across and back, then exercise both brakes and release.
        sequence = (3 + lane, 4 - lane, 1, 0, 2, 0)
        for tick in range(ticks):
            if maneuver:
                action = candidates(packet)[sequence[tick % len(sequence)]]
            else:
                action, backup = nominal_step(packet, history[-2:], backup)
            prediction = sumo_forecast(packet, action, GRID["nominal"], history, dim=9)
            packet, receipt = env.step_contract(action)
            if env.done or receipt.status != "accepted":
                raise ValueError("invalid SUMO calibration transition")
            errors = residual(measurement(packet, dim=9), prediction, zero_tol=SUMO_ZERO_TOL)
            yield tuple(e if j in SUMO_CHANNELS else 0. for j, e in enumerate(errors))
            history += (action,)


def calibrate_sumo(*, n_train=4, n_cal=19, ticks=10):
    """Fit the nominal Cologne8 audit on independent SUMO 0.2 s episodes.

    Fit scales on braking and lane-change excitation. Take the largest
    whole-episode split-conformal cutoff across both lanes and both the
    pre-alarm policy and the excitation schedule. Every grid label shares
    this nominal interface forecast, with no per-tire SUMO efficacy claim.
    """
    from .baselines import Calibration
    from .hegel_symbolic import GRID

    if any(type(n) is not int or n < 1 for n in (n_train, n_cal, ticks)):
        raise ValueError("positive SUMO episode counts and duration required")
    seeds = set()

    def episodes(split, lane, count, maneuver):
        for i in range(count):
            # SUMO's seed option accepts a signed 32-bit integer.
            seed = derive_seed(split, lane, i, "traffic", "motion") % (2**31)
            speed_seed = derive_seed(split, lane, i, "ego", "speed")
            if seed in seeds or speed_seed in seeds or seed == speed_seed:
                raise AssertionError("SUMO seed collision")
            seeds.update((seed, speed_seed))
            speed = 5. + 6. * speed_seed / 2**64
            yield _sumo_errors(seed, lane, speed, ticks, maneuver)

    scale = fit_scale(error for lane in (0, 1)
                      for run in episodes("sumo-scale", lane, n_train, True) for error in run)
    cutoffs = []
    for lane in (0, 1):
        for split, maneuver in (("sumo-nominal", False), ("sumo-maneuver", True)):
            scores = []
            for run in episodes(split, lane, n_cal, maneuver):
                scores.append(window_statistic(
                    tuple(e / s for e, s in zip(errors, scale, strict=True)) for errors in run))
            cutoffs.append(conformal_threshold(scores))
    return Calibration(scale, dict.fromkeys(GRID, max(cutoffs)),
                       active_channels=SUMO_CHANNELS, predictor=sumo_forecast,
                       zero_tol=SUMO_ZERO_TOL)
