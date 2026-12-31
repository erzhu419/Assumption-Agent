"""Finite, weighted preparation policies in metres along the native path."""
from dataclasses import dataclass
from math import atan, hypot, isfinite, sqrt
from typing import Optional, Tuple

from .actuator_envelope import BrakingPlantEnvelope
from .curved_path import PreventiveContract, retime_polyline_arclength
from .native_preview import CandidateAction, ControlCommand
from .occlusion_loci import OCCLUDED_WITH_SUPPORT


@dataclass(frozen=True)
class WeightedContract(PreventiveContract):
    weight: float = 1.
    speed_cap_mps: Optional[float] = None

    def __post_init__(self):
        super().__post_init__()
        if (not isfinite(self.weight) or self.weight <= 0. or
                self.speed_cap_mps is not None and
                (not isfinite(self.speed_cap_mps) or self.speed_cap_mps < 0.)):
            raise ValueError("invalid resolution or speed cap")

    def retime(self, trajectory_xy):
        """Sample the original spatial polyline at the new arc lengths."""
        return retime_polyline_arclength(trajectory_xy, self, include_origin=False,
                                         v_cap=self.speed_cap_mps)


def _segment_speeds(obs):
    path = obs.native_trajectory_xy
    if not path:
        return (obs.ego.speed_mps,)
    return tuple(2.*hypot(x-u, y-v) for (u, v), (x, y) in zip(((0., 0.),) + path, path))


class VisibilitySpeedEnvelope:
    """Design 2A. Reserve the front overhang and conflict radius by default."""

    def __init__(self, actuator_envelope=None, *, tau_react=.30, d_reserve=None):
        self.plant = actuator_envelope if actuator_envelope is not None else BrakingPlantEnvelope()
        if (not isfinite(tau_react) or tau_react < 0 or
                d_reserve is not None and (not isfinite(d_reserve) or d_reserve < 0)):
            raise ValueError("invalid visibility reserve")
        self.tau_react = tau_react
        self.d_reserve = d_reserve

    def speed_cap(self, obs, loci) -> float:
        b = self.plant.b_lower(obs.ego.speed_mps, 1.)
        bt = b*self.tau_react
        cap = float("inf")
        for locus in loci:
            if locus.support_status != OCCLUDED_WITH_SUPPORT:
                continue
            reserve = self.d_reserve
            if reserve is None:
                reserve = obs.ego.length_m/2 + locus.conflict_radius_m
            d = max(0., locus.path_arc_s_m - reserve)
            cap = min(cap, sqrt(bt*bt + 2.*b*d) - bt)
        return cap

    def build(self, obs, loci) -> Optional[WeightedContract]:
        cap = self.speed_cap(obs, loci)
        speeds = _segment_speeds(obs)
        if cap >= max(obs.ego.speed_mps, max(speeds)):
            return None
        # The core PID retimer accepts a smooth delta-v contract. Finish the
        # ramp within the first waypoint interval. Its exact mean there is
        # 90% of the terminal loss, and 100% on every subsequent segment.
        dv = max((speeds[0]-cap)/.9, max(speeds)-cap, obs.ego.speed_mps-cap)
        return WeightedContract(dv, duration_fraction=.2/len(speeds), contract_id="viscap",
                                speed_cap_mps=cap)


def build_contingency_candidates(obs, loci, actuator_envelope=None) -> Tuple[WeightedContract, ...]:
    """Quadrature over distinct speed-loss cells plus supported offset choices."""
    active = [l for l in loci if l.support_status == OCCLUDED_WITH_SUPPORT]
    if not active:
        return ()
    ego = obs.ego
    v = ego.speed_mps
    plant = actuator_envelope if actuator_envelope is not None else BrakingPlantEnvelope()
    b = plant.b_lower(v, 1.)
    room = min(l.path_arc_s_m-l.conflict_radius_m-ego.length_m/2 for l in active)
    stop = room <= (.30+.40)*v + v*v/(2*b)
    maximum = max(v, max(_segment_speeds(obs)))
    if maximum <= 0.:
        return ()
    # Saturation can round to the same %g ID as the preceding grid point.
    # Keep its first loss before computing cell widths. A stop has its own ramp.
    cells = {}
    for dv in (1.5, 2.5, 4.5, 6.):
        loss = min(dv, maximum)
        if stop and loss == maximum:
            break
        cells.setdefault("yield/dv%g" % loss, loss)
    if stop:
        cells["stop_before"] = maximum
    losses = list(cells.values())
    offsets = []
    if ego.geometry_valid:
        for side in sorted({l.lateral_side for l in active}):
            y = -.35*side
            margin = min(y-ego.left_boundary_m, ego.right_boundary_m-y) - ego.width_m/2
            if margin >= .25:
                offsets.append(y)
    # Voronoi widths over [0, max loss]. A lateral direction gets one cell,
    # independent of the number of objects or duplicate sampled rows.
    edges = [0.] + [(a+b)/2 for a, b in zip(losses, losses[1:])] + [losses[-1]]
    span = losses[-1] + len(offsets)
    result = []
    for (name, dv), lo, hi in zip(cells.items(), edges, edges[1:]):
        stopping = name == "stop_before"
        result.append(WeightedContract(dv, duration_fraction=.25 if stopping else .5,
                                       contract_id=name, weight=(hi-lo)/span))
    for y in offsets:
        result.append(WeightedContract(0., y, .5, "offset/%+.2f" % y, 1./span))
    return tuple(result)


def direct_action(obs, contract, actuator_envelope):
    """Track S maps the same requested speed loss and offset to a first pedal.

    A direct planner has no trajectory PID. Use the conservative plant for
    the mean ramp deceleration and a lookahead steering correction. Preserve
    a stronger native brake, and leave native steering on longitudinal rows.
    """
    throttle, brake, steer = obs.native_command
    v = obs.ego.speed_mps
    if contract.lateral:
        lookahead = max(6., 1.5*v)
        steer += atan(2.*obs.ego.wheelbase_m*contract.lateral/lookahead**2)/.7
    else:
        duration = max(.2, 3.*contract.duration_fraction)
        loss = contract.delta_v
        if contract.speed_cap_mps is not None:
            loss = max(0., v-contract.speed_cap_mps)
        brake = max(brake, loss/(duration*actuator_envelope.b_lower(v, 1.)))
        throttle = 0.
    return CandidateAction(contract.contract_id, ControlCommand(throttle, brake, steer),
                           contract.speed_cap_mps)
