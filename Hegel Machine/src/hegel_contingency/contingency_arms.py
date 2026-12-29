"""Track S comparators and matched, causal 20 Hz contingency policies.

The worker accepts hc-ipc/1. Run as a module or pass this file directly to
WorkerProcessClient. Evaluation metadata, scripted mechanisms and world state
are deliberately absent from the interface.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from functools import wraps
import hashlib
from itertools import zip_longest
import math
from pathlib import Path
import sys
from time import perf_counter_ns

if __name__ == "__main__":
    sys.modules["carla"] = None
    if not __package__:  # -I -B -u path/to/contingency_arms.py
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        __package__ = "hegel_contingency"

import numpy as np

from ._native_kernel import get_native_backend_seal
from .boundary import minimum_rear_gap
from .braking_profile import (
    V52_LOW_SPEED_BRAKE_THRESHOLD_MPS, BrakingProfile, legacy_trapezoid_drop,
    V52_REAR_STRONG_LOW_SPEED_BRAKE_MPS2, preventive_brake_capacity, stop_distance, stop_duration, stop_segments,
    stop_speed,
)
from .contracts import Command, _digest
from .firewall import assert_no_forbidden_eval_path
from .guard import ManeuverPhase, RegularizedKnowledgeGuard, SupportRegion
from .ipc_protocol import SCHEMA_VERSION, decode_msg, encode_msg, validate_request
from .lattice import (
    BASE, DELAYS, GRID, GRID_V2, GRID_V3, CorridorObstacle, Feasibility, KinematicEnvelope, NestedPolicyLibrary,
    OccluderBox, PreventiveContract, RearFollowerState, SceneGeometry, build_nested_delay_library,
    committed_front_contact, committed_lane_ok, committed_rear_gap, continuous_gap_follower_min_gap,
    evaluate_backward_library, recovery_lane_ok, _committed_lane_ok, _lateral_windows, _profiles,
    _FOLLOWER_TAIL_TICKS, _ROUND_OFF_M, _clear_sightlines, _follower_horizons, _library_from_rows,
    _tracking_envelope, _usable_tick, _visibility_times,
)
from .locus_arrival import ArrivalState, OBSERVATION_AGE_S
from .locus_features import (
    B3ResidualModel, bind_front_history, extract_causal_locus_tensor, track_s_history_to_frames,
)
from .receipts import CommandReceipt, canonical_digest
from .revision_verifier import (
    V5_YIELD_LEVELS, _rear_switches, _reveal,
    RevisionOverlay, combined_profile, combined_profile_extrema, evaluate_owned_revision_bank, front_box_bounds,
    is_strengthening, is_yield_authority, revised_front_contact, revised_lane_ok,
    revised_monitor_windows, revised_rear_gap,
)
from .seal import PolicySeal
from .track_s import (
    DT, FrontPriorModel, PolicyWorkerServer, TrackSConfig, TrackSContingencyExecutor,
    TrackSObservation, TrackSPlanner, _clip, _pursuit,
)
from .tree_identity import canonical_leaf_uid
from .triggers import (
    ARMS, WAIT_MODES, TriggerInputs, TriggerThresholds, evaluate_action_consistent_trigger, evaluate_trigger,
)


_ALIASES = {"B3_fixture_rule": "B3", "Bsim_fixture": "Bsim", "Bretrieval_fixture": "Bretrieval"}
_UNSET = object()
_R8_SWITCHES = ("enable_v52_certified_recovery", "enable_v52_obligation_monitor")
_V52_SWITCHES = ("enable_v52_shared_profile", "enable_v52_arrival_window", "enable_v52_early_handback",
                 *_R8_SWITCHES)


class _ArmRegistry(tuple):
    """Iteration preserves the frozen Day-1 panel. Membership includes opt-in arms."""

    @property
    def names(self):
        return tuple(self) + ("B0_emg", "HEGEL_TREE", *_ALIASES)

    def __contains__(self, arm):
        return arm in self.names


ALL_ARMS = _ArmRegistry(("B0", "B1", "B1+", "B2", "B3", "Bsim", "B4a", "B4b",
                         "B4c", "B5", "Bforward", "Bretrieval") + ARMS)
_GUARDED = ("G6", "Bforward", "Bretrieval", "Bsim", "HEGEL_TREE")
_HEURISTIC = ("B1", "B1+", "B2", "B3")
_UNGUARDED_G6 = ("B4a", "B4b", "B4c")
_NO_REAR = ("B4a", "B4c")
_LONGITUDINAL = tuple(q for q in GRID if q.lateral == 0.)
_GRID = {q.contract_id: q for q in GRID_V3}
_FULL_FIRM_IDS = frozenset(q.contract_id for q in GRID_V3
                           if q.duration_fraction == 1. and q.delta_v >= 2.)
_HORIZON = 2.5
_V52_GEAR_ZERO_BRAKE_MPS2 = 3.65
_MONITOR_HORIZON = 3.
_MONITOR_RANGE = 35.
_MONITOR_HALF_WIDTH = 1.05
_TRACK_DIMENSIONS = {  # longitudinal length, lateral radius in metres
    "vehicle": (4.5, 1.), "occluder": (5.5, 1.),
    "pedestrian": (.8, .4), "cyclist": (1.8, .5),
}
_MONITOR_TICKS = np.arange(round(_MONITOR_HORIZON / DT) + 1) * DT
_TICK_NS = round(DT * 1e9)


def _track_dimensions(kind):
    return _TRACK_DIMENSIONS.get(kind, _TRACK_DIMENSIONS["vehicle"])


def _closest(tracks):
    return min(tracks, key=lambda t: t["gap_m"], default=None)


def _front(obs):
    visible = _closest(t for t in obs.visible_front_tracks if t.get("kind") != "occluder")
    box = _closest(t for t in obs.visible_front_tracks
                   if t.get("kind") == "occluder" and t["gap_m"] <= 45.)
    return visible, box


def _matched_front_track(track, obs, previous):
    # hc-ipc/1 reports scalar speed and no track IDs. Match by class and
    # proximity only over consecutive frames. Never read an evaluator role.
    if previous is None:
        return None
    dt = (obs.decision_ns - previous.decision_ns) * 1e-9
    if not 0. < dt <= 2 * DT:
        return None
    y = track.get("lateral_m", 0.)
    peers = (p for p in previous.visible_front_tracks
             if p.get("kind", "vehicle") == track.get("kind", "vehicle"))
    p = min(peers, key=lambda t: math.hypot(t["gap_m"] - track["gap_m"],
                                            t.get("lateral_m", 0.) - y), default=None)
    if (p and abs(p["gap_m"] - track["gap_m"]) <= 1. + dt * (track["speed_mps"] + obs.ego["speed_mps"])
            and abs(y - p.get("lateral_m", 0.)) <= .25 + dt * track["speed_mps"]):
        return p
    return None


def _lateral_velocity(track, obs, previous):
    if "v_y" in track:
        return track["v_y"]
    speed = track["speed_mps"]
    y = track.get("lateral_m", 0.)
    p = _matched_front_track(track, obs, previous)
    if p is not None:
        dt = (obs.decision_ns - previous.decision_ns) * 1e-9
        dy = y - p.get("lateral_m", 0.)
        vy = (dy + obs.ego["lateral_offset_m"] - previous.ego["lateral_offset_m"]) / dt
        # Differencing lateral samples can leave a small residual speed
        # in the longitudinal component of a pure crossing.
        if math.isclose(abs(vy), speed, rel_tol=1.e-13):
            return math.copysign(speed, vy)
        return _clip(vy, speed)
    if y and track.get("kind") in ("pedestrian", "cyclist", "cut_in"):
        return -math.copysign(speed, y)
    return 0.


def _imminent_visible_threat(obs, previous, config=TrackSConfig()):
    """Check closing traffic and first corridor entry within the 28 m monitor."""
    for track in obs.visible_front_tracks:
        if track.get("kind") == "occluder" or track["gap_m"] > 28.:
            continue
        y = track.get("lateral_m", 0.)
        if abs(y) <= 1.8:
            if track.get("kind") in ("pedestrian", "cyclist"):
                return True
            vy = _lateral_velocity(track, obs, previous)
            vx = math.sqrt(max(0., track["speed_mps"]**2 - vy**2))
            v = obs.ego["speed_mps"]
            closing = v - vx
            # Relative stopping distance under equal braking. A lead pulling
            # away or holding station does not consume any closing distance.
            stopping_dist = closing * (config.ego_delay_s + (v + vx) / (2 * config.ego_brake_mps2))
            if closing > .5 or (closing > 0. and track["gap_m"] <= stopping_dist):
                return True
            continue
        if abs(y) <= 3.5:
            vy = _lateral_velocity(track, obs, previous)
            # Test first entry, even if the actor crosses both edges in 2 s.
            if y * vy < -.3 and (abs(y) - 1.8) / abs(vy) <= 2.:
                return True
    return False


def _corridor_tracks(obs, previous, ego, *, lateral_pad=None, horizon=_MONITOR_HORIZON, bounds=None):
    """Visible tracks in or entering the padded monitor corridor."""
    pad = _MONITOR_HALF_WIDTH + (ego or KinematicEnvelope()).pos_margin_y
    if lateral_pad is not None:
        pad += lateral_pad
    for track in obs.visible_front_tracks:
        if lateral_pad is None and track["gap_m"] > _MONITOR_RANGE:
            continue
        kind = track.get("kind", "vehicle")
        _, radius = _track_dimensions(kind)
        corridor_half_y = pad + radius
        y = track.get("lateral_m", 0.)
        vy = 0. if kind == "occluder" else _lateral_velocity(track, obs, previous)
        if bounds is not None:
            low, high = bounds[2] - radius - _ROUND_OFF_M, bounds[3] + radius + _ROUND_OFF_M
            entering = not low <= y <= high
            if entering and not (y < low <= y + vy*horizon or y > high >= y + vy*horizon):
                continue
        else:
            entering = abs(y) > corridor_half_y
            if entering and not (y * vy < 0. and abs(y) - corridor_half_y <= abs(vy) * horizon):
                continue
        vx = math.sqrt(max(0., track["speed_mps"]**2 - vy**2))
        yield track, kind, vx, entering


def _predictive_monitor_prefilter(obs, previous, config, ego=None, *, prep=None, profile=None,
                                  v42_geometry=False, v42_monitor=False, horizon=None):
    """Admit possible corridor entries over the entire predictive sweep."""
    speed = obs.ego["speed_mps"]
    close_gap = speed * (config.ego_delay_s + DT) + 1.
    if v42_monitor or v42_geometry:
        # Even a very late entry can intersect a stopped ego. Direction
        # still excludes receding tracks outside the padded corridor.
        horizon = math.inf
    elif horizon is None:
        horizon = _MONITOR_HORIZON
    # The legacy 35 m limit can cut off a V4.2 stop even when the packet
    # only supports the legacy vehicle width.
    lateral_pad = _ROUND_OFF_M if v42_monitor else None
    if prep is not None or v42_geometry:
        if ego is None:
            ego = _ego_envelope(obs.ego, config, "actual_v1") if v42_geometry else KinematicEnvelope()
        shift = max(abs(prep.contract.lateral), abs(prep.effective_lateral)) if prep is not None else 0.
        if profile is not None and (profile.lat0 or profile.lat1):
            lo, hi = profile.y_range(0., profile.T)
            lag = prep.y0 - profile.y_anchor
            shift = max(shift, ego.y0 - lo - min(0., lag), hi + max(0., lag) - ego.y0)
        _, _, left, right = front_box_bounds(ego, profile)
        # Admit both the shifted path and the straight fallback, even after
        # handback clears the preparation. Include the rotated faces too.
        half = abs(ego.box_offset_y) + .5 * ego.width + max(ego.pos_margin_y, ego.lateral_tracking_margin_m)
        legacy_half = _MONITOR_HALF_WIDTH + ego.pos_margin_y
        if not v42_geometry or not ego.lane_geometry_valid or ego.lane_verifier_version != "actual_v1":
            half = max(half, legacy_half)
        lateral_pad = shift + max(half, -left, right) - legacy_half + _ROUND_OFF_M
    for track, kind, vx, entering in _corridor_tracks(obs, previous, ego, lateral_pad=lateral_pad, horizon=horizon):
        if (lateral_pad is not None or entering or kind != "vehicle" or speed > vx or vx == 0.
                or track["gap_m"] <= close_gap):
            return True
    return False


def _slowing_lead(obs, previous, ego, *, v42_geometry=False, v42_monitor=False, horizon=_MONITOR_HORIZON):
    """A measured speed loss rules out relaxing the current brake."""
    if previous is None:
        return False
    bounds = (front_box_bounds(ego) if v42_geometry and ego is not None
              and ego.lane_verifier_version == "actual_v1" and ego.lane_geometry_valid else None)
    for track, kind, vx, _ in _corridor_tracks(obs, previous, ego, bounds=bounds, horizon=horizon,
                                              lateral_pad=_ROUND_OFF_M if v42_geometry or v42_monitor else None):
        if kind != "vehicle" and not (kind == "cyclist" and vx > 0.):
            continue
        prior = _matched_front_track(track, obs, previous)
        if prior is not None and prior["speed_mps"] > track["speed_mps"]:
            return True
    return False


def _tail(config, follower_tail):
    return ((config.follower_brake_mps2, config.follower_delay_s + .3),) if follower_tail else ()


def _has_lane_geometry(state):
    # Partial packets remain valid hc-ipc/1 observations, but cannot
    # authorize a shift with assumed lane or vehicle dimensions.
    required = ("lane_width_m", "left_boundary_m", "right_boundary_m", "relative_heading_rad",
                "ego_half_length_m", "ego_half_width_m", "ego_box_offset_x_m",
                "ego_box_offset_y_m", "ego_box_yaw_rad")
    return state.get("geometry_valid") is True and all(k in state for k in required)


def _ego_envelope(state, config, lane_verifier_version, *, side_blocked=False):
    geometry = {}
    if lane_verifier_version == "actual_v1":
        geometry["side_blocked"] = side_blocked
        geometry["lane_geometry_valid"] = _has_lane_geometry(state)
        if geometry["lane_geometry_valid"]:
            geometry.update(length=2. * state["ego_half_length_m"], width=2. * state["ego_half_width_m"],
                            y_min=state["left_boundary_m"], y_max=state["right_boundary_m"],
                            box_offset_x=state["ego_box_offset_x_m"], box_offset_y=state["ego_box_offset_y_m"],
                            box_yaw_rad=state["ego_box_yaw_rad"], psi0=state["relative_heading_rad"])
    return KinematicEnvelope(v0=state["speed_mps"], a0=state["accel_mps2"],
                             y0=state["lateral_offset_m"], max_decel=config.ego_brake_mps2,
                             rho=config.ego_delay_s, lane_verifier_version=lane_verifier_version, **geometry)


def observation_to_scene_geometry(
    observation: TrackSObservation, config: TrackSConfig = TrackSConfig(), *,
    follower_tail: bool = False, previous: TrackSObservation | None = None,
    rear_mode: str = "hard_stop_legacy", lane_verifier_version: str = "legacy",
) -> SceneGeometry | None:
    """Build a lane-frame scene, or None when there is no observed front locus.

    Longitudinal measurements are bumper gaps. The lattice origin is the ego
    centre. A visible actor has already been revealed, even with a van nearby.
    """
    if rear_mode not in ("hard_stop_legacy", "candidate_conditioned"):
        raise ValueError("invalid rear mode")
    ego = _ego_envelope(observation.ego, config, lane_verifier_version,
                        side_blocked=bool(observation.visible_side_tracks))
    visible, van = _front(observation)

    # The primary box gates line of sight only for a hidden actor. An already
    # visible actor is revealed now, but every parked box still blocks motion.
    def solid(track):
        s = ego.length / 2 + track["gap_m"]
        y = ego.y0 + track.get("lateral_m", 0.)
        length, radius = _track_dimensions(track.get("kind", "vehicle"))
        return OccluderBox(s, s + length, y - radius, y + radius)

    primary = van if visible is None else None
    box = solid(primary) if primary is not None else None
    extra_solids = tuple(
        solid(t) for t in observation.visible_front_tracks if t is not primary and (
            t.get("kind") == "occluder" or (t.get("kind", "vehicle") == "vehicle" and t["speed_mps"] == 0.))
    )
    if visible is not None:
        kind = visible.get("kind", "vehicle")
        length, radius = _track_dimensions(kind)
        vy = _lateral_velocity(visible, observation, previous)
        y = ego.y0 + visible.get("lateral_m", 0.)
        s = ego.length / 2 + visible["gap_m"]
        # Keep the near face at an immediate stop. The far face covers the
        # sweep through T, so rolling recovery also needs the actor's speed.
        vx = math.sqrt(max(0., visible["speed_mps"]**2 - vy**2))
        obstacle = CorridorObstacle(s, s + length + vx * _HORIZON, y - radius, y + radius,
                                    v_y=vy, v_x=vx)
    elif box is not None:
        y = ego.y0 + van.get("lateral_m", 0.)
        # Unseen pedestrian starts immediately beyond the van, crosses from
        # its far lateral edge through the near edge at walking speed.
        sign = math.copysign(1., y)
        edge = y + sign
        x = box.s_hi + 1.
        obstacle = CorridorObstacle(x, x + .8, edge - .4, edge + .4, v_y=-sign * 1.5)
    else:
        return None
    rear, additional_rears = _scene_rears(observation, config, rear_mode, follower_tail)
    return SceneGeometry(ego, obstacle, rear, box, _HORIZON, additional_rears, extra_solids)


def _scene_rears(observation, config, rear_mode, follower_tail):
    rear = None
    additional_rears = ()
    follower = _closest(observation.visible_rear_tracks)
    if follower:
        clock = "candidate_evidence" if rear_mode == "candidate_conditioned" else "origin"
        rear = RearFollowerState(follower["gap_m"], follower["speed_mps"],
                                 config.follower_brake_mps2, config.follower_delay_s,
                                 config.rear_buffer_m, _tail(config, follower_tail), clock)
        if rear_mode == "candidate_conditioned":
            additional_rears = tuple(replace(rear, gap0=t["gap_m"], v_f=t["speed_mps"])
                                     for t in observation.visible_rear_tracks if t is not follower)
    return rear, additional_rears


def _extra_front_obstacles(obs, previous, scene) -> tuple[CorridorObstacle, ...]:
    """Mirror the primary visible track's lane coordinates and swept far face."""
    primary, _ = _front(obs)
    obstacles = []
    for track in obs.visible_front_tracks:
        if track is primary or track.get("kind") == "occluder":
            continue
        length, radius = _track_dimensions(track.get("kind", "vehicle"))
        vy = _lateral_velocity(track, obs, previous)
        vx = math.sqrt(max(0., track["speed_mps"]**2 - vy**2))
        s = .5 * scene.ego.length + track["gap_m"]
        y = scene.ego.y0 + track.get("lateral_m", 0.)
        obstacles.append(CorridorObstacle(s, s + length + vx * scene.T, y - radius, y + radius,
                                          v_y=vy, v_x=vx))
    return tuple(obstacles)


def _features(obs):
    """Frozen B3 rule and front features. No rear/side input, labels or clock."""
    visible, van = _front(obs)
    track = visible or van
    gap = track["gap_m"] if track else 60.
    lateral = track.get("lateral_m", 0.) if track else 0.
    speed = obs.ego["speed_mps"]
    closing = max(0., speed - track["speed_mps"]) if track else 0.
    cue = FrontPriorModel.score(obs.visible_front_tracks, obs.front_cues)
    ttc = gap / closing if closing else math.inf
    urgency = max(0., 1. - ttc / 4.)
    b3 = min(1., max(cue, .6 * cue + .6 * urgency))
    return dict(speed_mps=speed, gap_m=gap, lateral_m=lateral, abs_lateral_m=abs(lateral),
                closing_mps=closing, cue_score=cue, urgency=urgency, b3_score=b3,
                occluder=float(van is not None), visible=float(visible is not None)), ttc


# DEV calibration anchors from DAY1_CARLA_8FIXTURES_RECEIPT.md. These are
# cue scores, not estimated crash probabilities or video-training outcomes.
_F04_SCORE = .7346535010229095
_F04_GAP = (1. - _F04_SCORE) * 30. / .4
_F05_REVEAL = 27 * DT
# Normalized closing rate, range, visibility and associated DEV cue score.
_PROTOTYPES = np.array([
    (0., 1., 0., 0.),  # clear F02
    (0., (24.5 - 5.5) / 45., 0., 1. - .4 * 19. / 30.),  # parked F05
    (7. / 14., 24. / 45., 0., 1. - .4 * 24. / 30.),  # approach F06
    (12. / 14., _F04_GAP / 45., 0., _F04_SCORE),
    (13. / 14., 20. / 45., 0., 1. - .4 * 20. / 30.),  # F08
    (0., 24. / 45., 1., 1. - 24. / 55.),  # revealed F05
])


def _sim_prior(f):
    # Fit a stopping-distance ratio to F04, using F05's reveal delay and
    # F08's braking envelope. No external weights enter this comparator.
    def need(v):
        return v * (_F05_REVEAL + .3) + v**2 / 12.
    slope = _F04_SCORE * (_F04_GAP + 6.5) / need(12.)
    return min(1., slope * need(f["closing_mps"]) / (f["gap_m"] + 6.5))


def _retrieval_prior(f):
    key = (f["closing_mps"] / 14., f["gap_m"] / 45., f["visible"])
    dist = np.linalg.norm(_PROTOTYPES[:, :3] - key, axis=1)
    idx = np.argsort(dist, kind="stable")[:3]
    return float(np.average(_PROTOTYPES[idx, 3], weights=1. / np.maximum(dist[idx], 1e-6)))


def _front_window(history):
    """Sample the 16 endpoint-inclusive 10 Hz slots with at most 100 ms of hold."""
    now_ns = history[-1][0]
    sampled = []
    index = -1
    for j in range(16):
        target = now_ns - (15 - j) * 100_000_000
        while index + 1 < len(history) and history[index + 1][0] <= target:
            index += 1
        if index >= 0 and target - history[index][0] <= 100_000_000:
            sampled.append(history[index][1])
        else:
            sampled.append({"visible_front_tracks": [], "front_cues": []})
    return sampled


class _ResidualPrior:
    """B3 residual prior supporting both legacy linear JSON and b3-residual/1 exports."""

    def __init__(self, path):
        assert_no_forbidden_eval_path(path)
        # Parse the very same bytes reported to the evaluator, even on a file swap.
        data = Path(path).read_bytes()
        self.file_sha256 = hashlib.sha256(data).hexdigest()
        text = data.decode("utf-8")
        model = decode_msg(text)
        if model.get("schema") == "b3-residual/1":
            self._locus_model = B3ResidualModel.from_json(text)
            self.names = ()
            return
        self._locus_model = None
        weights = model.get("weights", model.get("coef"))
        if isinstance(weights, dict):
            self.names = tuple(weights)
            weights = list(weights.values())
        else:
            self.names = tuple(model.get("feature_names", model.get("features", ())))
        self.weights = np.asarray(weights, float).reshape(-1)
        self.bias = float(model.get("bias", model.get("intercept", 0.)))
        self.mean = np.broadcast_to(np.asarray(model.get("mean", 0.), float), self.weights.shape)
        self.scale = np.broadcast_to(np.asarray(model.get("scale", model.get("std", 1.)), float),
                                     self.weights.shape)
        if (not self.names or len(self.names) != len(self.weights) or not math.isfinite(self.bias)
                or not np.isfinite([self.weights, self.mean, self.scale]).all()
                or np.any(self.scale <= 0)):
            raise ValueError("invalid B3 residual model")

    def score(self, features, history=(), *, clean_projection=False, tensor=None):
        if self._locus_model is not None:
            if tensor is None:
                if not history:
                    raise ValueError("b3-residual/1 prior requires causal front history")
                frames = track_s_history_to_frames(_front_window(history), clean_projection=clean_projection)
                tensor = extract_causal_locus_tensor(frames)
            return float(self._locus_model.score(tensor))
        try:
            x = np.array([features[key] for key in self.names])
        except KeyError as exc:
            raise ValueError("unknown prior feature %s" % exc) from exc
        p = min(1. - 1e-6, max(1e-6, features["b3_score"]))
        z = math.log(p / (1. - p)) + self.bias + float(((x - self.mean) / self.scale) @ self.weights)
        return 1. / (1. + math.exp(-_clip(z, 60.)))


def _guard(config):
    """Default DEV operating envelope, replaceable by frozen fitted regions."""
    opts = dict(config or {})
    dimensions = tuple(opts.pop("dimensions", ("speed_mps", "gap_m", "abs_lateral_m")))
    if "regions" in opts:
        regions = tuple(SupportRegion(**{k: v for k, v in row.items() if k != "whitener"})
                        for row in opts.pop("regions"))
    else:
        # A hand-specified diagonal envelope around the F08 launch. The
        # independent root count is one, not the number of repeated frames.
        regions = (SupportRegion(("occluded",), (13., 20., 3.5), "van", 1, 1.,
                                 np.diag([13.**2, 32.**2, 4.**2])),
                   SupportRegion(("visible",), (13., 16., 1.), "direct", 1, 1.,
                                 np.diag([15.**2, 30.**2, 5.**2])))
    return RegularizedKnowledgeGuard(dimensions, regions, **opts)


def _fresh(obs, sensor):
    return any(p.sensor == sensor and p.capture_ns == obs.decision_ns for p in obs.packets)


def _record_rear_sample(history, obs, previous_ns):
    """Return the fresh, unambiguous approach before appending this tick's sample."""
    single = len(obs.visible_rear_tracks) == 1 and _fresh(obs, "rear") and _fresh(obs, "speed")
    if not single or previous_ns is None or obs.decision_ns - previous_ns != _TICK_NS:
        history.clear()
    prior = tuple(history)
    if single:
        history.append((obs.ego["speed_mps"], obs.visible_rear_tracks[0]["gap_m"]))
    return prior


def _swept_clear(obs, ego, shift):
    """Conservative lateral sweep of the reference shift, positive to the right.

    The quintic stays between its endpoints. Side packets lack signed
    longitudinal positions, so reserve the entire occupied side throughout
    the maneuver, even when a vehicle might pass before the shift finishes.
    """
    if not _fresh(obs, "lidar") or any("lateral_m" not in t for t in obs.visible_side_tracks):
        return None
    pad = ego.width / 2 + ego.pos_margin_y
    lo, hi = sorted((ego.y0, ego.y0 + shift))
    return int(ego.y_min <= lo - pad and hi + pad <= ego.y_max
               and TrackSContingencyExecutor._side_clear(obs, shift))


def _side_filtered(library, obs, *, ego=None, contracts_by_id=_GRID):
    """Preserve the grid and policy identities while excluding occupied sides."""
    if ego is None and not obs.visible_side_tracks:
        return library
    clear = {0.: True}
    for shift in {contracts_by_id[key].lateral for key in library.contracts} - {0.}:
        clear[shift] = (TrackSContingencyExecutor._side_clear(obs, shift) if ego is None
                        else _swept_clear(obs, ego, shift))
    if all(clear.values()):
        return library
    allowed = {key for key in library.contracts if clear[contracts_by_id[key].lateral]}
    # Missing coverage cannot be used as a proof against a waiting policy.
    complete = library.complete and all(clear[contracts_by_id[q].lateral] is not None for q in library.contracts)
    pools = {d: {k: v for k, v in pool.items() if v[0] in allowed}
             for d, pool in library.pools.items()}
    benign = {k: library.benign_utilities[k] for k in pools[0.]} if library.benign_utilities else {}
    latest = max((d for d, pool in pools.items() if len(pool) > 1), default=None)
    return replace(library, pools=pools, benign_utilities=benign, latest_feasible_delay=latest,
                   complete=complete)


def _best_now(library: NestedPolicyLibrary, prior: float | None, *, contracts_by_id=_GRID):
    pools = library.pools if prior is None else library.weighted_pools(prior)[0]
    # pools[0] also contains every delayed policy and a base/mitigation slot.
    now = (pools[0.][r.policy_id] for r in library.evaluations
           if r.delay_s == 0. and r.contract_id != BASE and r.policy_id in pools[0.])
    best = max(now, key=lambda row: (row[1], -abs(contracts_by_id[row[0]].lateral)), default=None)
    return contracts_by_id[best[0]] if best else None


def _option_loss_500(library: NestedPolicyLibrary) -> float | None:
    """Compare exact start times. The nested pools also include later starts."""
    if not library.complete:
        return None
    feasible = {0.: set(), .5: set()}
    for row in library.evaluations:
        if (row.delay_s in feasible and row.contract_id != BASE
                and row.status == Feasibility.FEASIBLE and row.reason != "base_override"
                and row.policy_id in library.pools[row.delay_s]):
            feasible[row.delay_s].add(row.contract_id)
    now, later = feasible[0.], feasible[.5]
    return 1. - len(now & later) / len(now) if now else None


def _quintic(u):
    t = max(0., min(1., u))
    return max(0., min(1., t**3 * (10. + t * (-15. + 6. * t))))


def _trapezoid_dv(t, dv, max_decel, j_max):
    """Cumulative speed drop under symmetric jerk ramps and an optional deceleration hold."""
    return legacy_trapezoid_drop(t, dv, max_decel, j_max)


def _command_accel(command, config):
    return 3. * command.throttle - config.ego_brake_mps2 * command.brake


def _limit_accel(base, target_accel, config, *, brake_gain: float | None = None):
    """Preserve any stronger Track S response, including at handoff."""
    if target_accel < 0. and brake_gain is not None and 0. < brake_gain < config.ego_brake_mps2:
        # Compare pedals here: the nominal gain would overstate BASE braking.
        brake = min(1., max(base.brake, -target_accel / brake_gain))
        if brake == base.brake and base.throttle == 0.:
            return base
        return replace(base, throttle=0., brake=brake)
    if target_accel >= 3. * base.throttle - config.ego_brake_mps2 * base.brake:
        return base
    return replace(base, throttle=max(0., target_accel / 3.),
                   brake=min(1., max(0., -target_accel / config.ego_brake_mps2)))


class _LongitudinalMotion:
    """Piecewise constant acceleration, clamped at rest, then constant terminal speed."""

    def __init__(self, speed, schedule=(), *, command_start=0.):
        segments = []
        t = x = 0.
        self.braking_onset = math.inf
        for duration, accel in schedule:
            if duration <= 0.:
                continue
            moving = min(duration, speed / -accel) if accel < 0. else duration
            if moving:
                if t >= command_start and accel <= -.5:
                    self.braking_onset = min(self.braking_onset, t)
                segments.append((t, x, speed, accel))
                x += moving * (speed + .5 * accel * moving)
                speed = max(0., speed + accel * moving)
            if moving < duration:
                speed = 0.
                segments.append((t + moving, x, 0., 0.))
            t += duration
        segments.append((t, x, speed, 0.))
        self.t, self.x, self.v, self.a = np.asarray(segments, float).T

    @classmethod
    def strong_brake(cls, speed, schedule, b_high_max, *, speed_cap=math.inf,
                     b_low_max=V52_REAR_STRONG_LOW_SPEED_BRAKE_MPS2,
                     threshold=V52_LOW_SPEED_BRAKE_THRESHOLD_MPS):
        """Replay nominal pedals with the strong gain, even inside a FIFO slot."""
        initial = speed
        segments = []
        for duration, accel in schedule:
            if duration <= 0.:
                continue
            if accel > 0.:
                high = min(duration, max(0., speed_cap - speed) / accel)
                tail = 0.
            elif accel < 0.:
                # The low-speed spike occurs even during pedal release.
                # Proportional scaling would overstate the remaining
                # travel at partial brake. Preserve stronger measurements.
                tail = min(accel, -max(b_low_max, b_high_max))
                high = min(duration, max(0., speed - threshold) / -accel)
            else:
                high, tail = duration, 0.
            if high:
                segments.append((high, accel))
            if high < duration:
                segments.append((duration - high, tail))
            speed = max(0., speed + high * accel + (duration - high) * tail)
        return cls(initial, segments)

    def sample(self, times):
        i = np.searchsorted(self.t, times, side="right") - 1
        u = times - self.t[i]
        v = self.v[i] + self.a[i] * u
        return self.x[i] + .5 * u * (self.v[i] + v), np.maximum(0., v)

    def travel_at(self, t):
        """Travel to one finite window boundary, including fractional FIFO slots."""
        i = bisect_right(self.t, t) - 1
        u = t - self.t[i]
        return float(self.x[i] + u * (self.v[i] + .5 * u * self.a[i]))

    def relative_range(self, other, start, end, grid=()):
        """Exact relative extrema, including velocity crossings between sample ticks."""
        times = np.unique(np.concatenate((self.t, other.t, (start, end), grid)))
        times = times[(times >= start) & (times <= end)]
        x, v = self.sample(times)
        y, w = other.sample(times)
        distance, rate = x - y, v - w
        i = np.flatnonzero(rate[:-1] * rate[1:] < 0.)
        if i.size:
            roots = -rate[i] * np.diff(times)[i] / np.diff(rate)[i]
            distance = np.concatenate((distance, distance[i] + .5 * roots * rate[i]))
        return float(distance.min()), float(distance.max())

    def front_margin(self, actor, start, end, lo, hi, *, stop_before_only: bool = False):
        left, right = self.relative_range(actor, start, end, _MONITOR_TICKS)
        if stop_before_only:
            return lo - right
        return max(lo - right, left - hi, .5 * (lo - hi))


@dataclass(frozen=True, slots=True)
class _FrontEnvelope:
    """Shortest and longest travel across delay and braking bounds, plus the actual FIFO."""

    slow: _LongitudinalMotion
    fast: _LongitudinalMotion
    pending: _LongitudinalMotion

    def front_margin(self, actor, start, end, lo, hi, *, stop_before_only: bool = False):
        _, right = self.fast.relative_range(actor, start, end, _MONITOR_TICKS)
        if stop_before_only:
            return min(lo - right, self.pending.front_margin(actor, start, end, lo, hi, stop_before_only=True))
        # All schedules must clear the same face during this overlap.
        # Independent endpoint margins could certify opposite sides.
        left, _ = self.slow.relative_range(actor, start, end, _MONITOR_TICKS)
        interval = max(lo - right, left - hi, .5 * (lo - hi))
        actual = self.pending.front_margin(actor, start, end, lo, hi)
        return min(interval, actual)


def _weak_accel(accel, scale):
    return accel * scale if accel < 0. else accel


def _delay_schedule(obs, delay, queued_accels, *, horizon=math.inf):
    """Replay applied commands oldest first, never assuming stronger braking than measured."""
    observed = obs.ego["accel_mps2"]
    if not queued_accels or max(queued_accels) <= observed:
        return [(min(delay, horizon), observed)]
    # At startup only the final slots have feedback. Hold the measurement
    # until the oldest known command reaches the actuator.
    start = max(0., delay - len(queued_accels) * DT)
    schedule = [(min(start, horizon), observed)]
    for i, queued in enumerate(queued_accels, 1):
        if start >= horizon:
            break
        end = max(0., delay - (len(queued_accels) - i) * DT)
        schedule.append((min(end, horizon) - start, max(observed, queued)))
        start = end
    return schedule


def _rear_delay_schedule(obs, delay, queued_accels, *, horizon=math.inf):
    """Use the stronger brake in each known slot, with the same clock as the front queue."""
    observed = obs.ego["accel_mps2"]
    if not queued_accels or min(queued_accels) >= observed:
        return [(min(delay, horizon), observed)]
    return _fifo_delay_schedule(obs, delay, tuple(min(observed, a) for a in queued_accels), horizon=horizon)


def _fifo_delay_schedule(obs, delay, queued_accels, *, horizon=math.inf):
    """Align the newest slot to delay, using the measurement only for missing history."""
    # Work back from the exact delay. With ceil(delay / DT) known slots,
    # the first ends at the fractional remainder (20 ms for a 220 ms FIFO).
    start = max(0., delay - len(queued_accels) * DT)
    schedule = [(min(start, horizon), obs.ego["accel_mps2"])]
    for i, queued in enumerate(queued_accels, 1):
        if start >= horizon:
            break
        end = max(0., delay - (len(queued_accels) - i) * DT)
        schedule.append((min(end, horizon) - start, queued))
        start = end
    return schedule


def _v42_stop_horizon(obs, config, fast, *, front_stop_decel: float | None = None,
                      low_speed_brake_threshold_mps: float = 0.0):
    """Ordinary lookahead for traffic with no lateral motion."""
    delay = config.ego_delay_s
    peak = obs.ego["speed_mps"] + delay * max(0., obs.ego["accel_mps2"], *fast) + 3. * DT
    brake = config.ego_brake_mps2
    stop = delay + DT + stop_duration(peak, min(brake, front_stop_decel or brake),
                                     brake, low_speed_brake_threshold_mps)
    return max(_MONITOR_HORIZON, stop + 2.)


def _monitor_box_bounds(ego, profile):
    if ego.lane_verifier_version == "actual_v1" and ego.lane_geometry_valid:
        return front_box_bounds(ego, profile)
    # Keep the conservative monitor box when the packet lacks actual geometry.
    half = .5 * ego.length
    pad = _MONITOR_HALF_WIDTH + ego.pos_margin_y
    return half - 4.8 - ego.pos_margin_s, half + ego.pos_margin_s, -pad, pad


def _v42_sweep_horizon(obs, previous, config, fast, scene=None, *, include_hidden=False,
                       prep=None, profile=None, front_stop_decel: float | None = None, bounds=None, v52=False,
                       low_speed_brake_threshold_mps: float = 0.0):
    """Keep the held acceleration valid through every possible lateral exit.

    This only sets the final motion knot. Each actor gets its own exact
    overlap windows, independent of the length of the fixed sampling grid.
    """
    horizon = _v42_stop_horizon(obs, config, fast, front_stop_decel=front_stop_decel,
                                low_speed_brake_threshold_mps=low_speed_brake_threshold_mps)
    ego = scene.ego if scene else _ego_envelope(obs.ego, config, "actual_v1")
    _, _, left, right = bounds or _monitor_box_bounds(ego, profile)
    if profile is not None and prep is not None:
        low, high = profile.y_range(0., profile.T)
        lag = prep.y0 - profile.y_anchor
        left += min(0., low - ego.y0 + min(0., lag))
        right += max(0., high - ego.y0 + max(0., lag))

    def exit_time(y_lo, y_hi, vy, onset=0.):
        edge = left - y_hi - _ROUND_OFF_M if vy < 0. else right - y_lo + _ROUND_OFF_M
        return onset + edge / vy

    for track in obs.visible_front_tracks:
        kind = track.get("kind", "vehicle")
        vy = 0. if kind == "occluder" else _lateral_velocity(track, obs, previous)
        if vy and (not v52 or abs(vy) >= .3):
            y = track.get("lateral_m", 0.)
            _, radius = _track_dimensions(kind)
            leave = exit_time(y - radius, y + radius, vy)
            horizon = max(horizon, min(leave, _MONITOR_HORIZON + 4.) if v52 else leave)
    if include_hidden and scene is not None:
        o = scene.obstacle
        if o is not None and o.v_y and (not v52 or abs(o.v_y) >= .3):
            leave = exit_time(o.y_lo - ego.y0, o.y_hi - ego.y0, o.v_y, o.t_onset)
            horizon = max(horizon, min(o.t_clear, leave, _MONITOR_HORIZON + 4. if v52 else math.inf))
    return horizon


def _arrival_horizon(horizon, sweeps, ego):
    for o in sweeps:
        if o.v_y:
            exit_y = ego.y_min - o.y_hi if o.v_y < 0. else ego.y_max - o.y_lo
            horizon = max(horizon, min(o.t_clear, o.t_onset + exit_y / o.v_y))
    return horizon


def _scheduled_motion(obs, delay, schedule, accel, ramp, *, command_start, horizon=_MONITOR_HORIZON,
                      speed_cap=None, max_decel=6., low_speed_brake_threshold_mps: float = 0.0):
    remaining = max(0., horizon - delay)
    for command in ramp:
        schedule.append((min(DT, remaining), command))
        remaining = max(0., remaining - DT)
    split_stop = low_speed_brake_threshold_mps > 0. and 0. < -accel < max_decel
    if split_stop or (speed_cap is not None and accel > 0.):
        # The switch speed includes the unmodified FIFO and issued prefix.
        speed = obs.ego["speed_mps"]
        for duration, a in schedule:
            speed = max(0., speed + duration * a)
        if split_stop:
            duration, _ = stop_segments(speed, -accel, max_decel, low_speed_brake_threshold_mps)
            tail = -max_decel
        else:
            duration = max(0., speed_cap - speed) / accel
            tail = 0.
        span = min(remaining, duration)
        schedule.append((span, accel))
        remaining -= span
        accel = tail
    schedule.append((remaining, accel))
    return _LongitudinalMotion(obs.ego["speed_mps"], schedule, command_start=command_start)


def _release_switches(scene, motion, targets):
    """First usable observation on the accelerating path, including the actuator delay."""
    ego = scene.ego
    switches = set()
    for target in targets:
        views = [replace(scene, obstacle=target, occluder=box) for box in scene.solids]

        def visible(rows, times):
            x, _ = motion.sample(times)
            clear = np.ones_like(times, dtype=bool)
            for view in views:
                # Use the lane edge toward the solid to cover a returning
                # centre and its tracking error throughout the lane change.
                eye = ego.y_max if view.occluder.y_lo > ego.y0 else ego.y_min
                clear &= _clear_sightlines(view, x, eye, times)
            return clear[None, :]

        reveal, = _visibility_times(views[0], 1, visible)
        if not math.isfinite(reveal):
            return ()
        switch = float(_usable_tick(reveal)) + ego.sigma + ego.rho
        if switch > motion.t[-1]:
            return ()
        switches.add(switch)
    return tuple(sorted(switches))


def _release_switch_bank(scene, motions, targets, acquisition_lag_s=0.):
    """Use each continuation's own sightline on the 50 Hz observation clock."""
    ego = scene.ego
    lag_ticks = math.ceil(acquisition_lag_s / DT)
    switches = [set() for _ in motions]
    positions = {}
    for target in targets:
        views = [replace(scene, obstacle=target, occluder=box) for box in scene.solids]

        def visible(rows, times):
            # All three crossing speeds query the same observation grid.
            key = rows.tobytes(), times.tobytes()
            if key not in positions:
                positions[key] = np.asarray([motions[i].sample(times)[0] for i in rows])
            x = positions[key]
            clear = np.ones_like(x, dtype=bool)
            for view in views:
                eye = ego.y_max if view.occluder.y_lo > ego.y0 else ego.y_min
                clear &= _clear_sightlines(view, x, eye, times)
            return clear

        reveals = _visibility_times(views[0], len(motions), visible)
        if not np.isfinite(reveals).all():
            return ()
        # Geometry is at decision time. A future sensor reveal can take
        # additional ticks to reach the planner before actuation starts.
        for i, tick in enumerate(np.rint(_usable_tick(reveals) / DT).astype(int)):
            if (tick + lag_ticks) * DT + ego.sigma + ego.rho > motions[i].t[-1]:
                return ()
            switches[i].update(k * DT + ego.sigma + ego.rho for k in range(tick, tick + lag_ticks + 1))
    return tuple(tuple(sorted(row)) for row in switches)


def _release_rear_margins(obs, config, motions, switch_bank, history):
    """Batch the Cartesian set of observable handback STOPs without copying each prefix."""
    brake = config.ego_brake_mps2
    low = max(brake, V52_REAR_STRONG_LOW_SPEED_BRAKE_MPS2)
    threshold = V52_LOW_SPEED_BRAKE_THRESHOLD_MPS
    if any(min(m.v) <= 0. for m in motions):
        # A stopped prefix might restart. Keep its actual braking evidence.
        profiles = [_release_stop(m, at, brake, low, threshold)
                    for m, stops in zip(motions, switch_bank, strict=True) for at in stops]
        return _monitor_rear_margins(obs, config, profiles, history, batch_stops=True)

    # Each switch clips its own FIFO's pre-reveal trajectory, followed by
    # three knots (brake, low-speed transition, rest) for analytic extrema.
    rows = np.repeat(np.arange(len(motions)), list(map(len, switch_bank)))
    switch = np.concatenate(switch_bank)
    prefix, onset = _rear_stop_knots(motions)
    knots = np.empty((4, len(rows), prefix.shape[2] + 3))
    knots[:, :, :-3] = prefix[:, rows, :]
    t, x, v, a = knots[:, :, :-3]
    after = t >= switch[:, None]
    slot = np.arange(len(rows)), np.maximum(0, (~after).sum(axis=1) - 1)
    duration = switch - t[slot]
    speed = v[slot] + a[slot] * duration
    position = x[slot] + .5 * duration * (v[slot] + speed)
    t[:] = np.minimum(t, switch[:, None])
    x[:] = np.where(after, position[:, None], x)
    v[:] = np.where(after, speed[:, None], v)
    high_time, cut = stop_segments(speed, brake, low, threshold)
    transition = switch + high_time
    middle = position + high_time * (speed - .5 * brake * high_time)
    end = transition + cut / low
    final = middle + cut**2 / (2. * low)
    knots[:3, :, -3] = switch, position, speed
    knots[:3, :, -2] = transition, middle, cut
    knots[:3, :, -1] = end, final, 0. * speed
    knots[3, :, -3:] = -brake, -low, 0.
    bank = knots, np.minimum(onset[rows], switch[:, None])

    # The delayed follower still gets its own settling budget per row.
    counts = np.maximum(len(_MONITOR_TICKS), np.ceil((end - 1.e-12) / DT).astype(int) + 1)
    ticks = np.arange(counts.max()) * DT
    px, pv = np.asarray([p.sample(ticks) for p in motions]).transpose(1, 0, 2)
    elapsed = ticks - switch[:, None]
    high_t = np.clip(elapsed, 0., high_time[:, None])
    low_t = np.clip(ticks - transition[:, None], 0., (cut / low)[:, None])
    positions = (position[:, None] + high_t * (speed[:, None] - .5 * brake * high_t)
                 + low_t * (cut[:, None] - .5 * low * low_t))
    speeds = np.where(ticks < transition[:, None], speed[:, None] - brake * high_t,
                      np.maximum(0., cut[:, None] - low * low_t))
    positions = np.where(elapsed < 0., px[rows], positions)
    speeds = np.where(elapsed < 0., pv[rows], np.where(ticks >= end[:, None], 0., speeds))
    gaps = np.full(len(rows), math.inf)
    for rear in obs.visible_rear_tracks:
        for delay in (config.follower_delay_s, config.follower_delay_s + .3):
            speed, gap = rear["speed_mps"], rear["gap_m"]
            analytic = gap + _stopped_rear_minima(bank, speed, delay, config.follower_brake_mps2)
            continuous = continuous_gap_follower_min_gap(
                positions, speeds, gap, speed, delay, config.follower_brake_mps2, DT, history, sample_counts=counts)
            gaps = np.minimum(gaps, np.minimum(analytic, continuous))
    return (gaps - (config.rear_buffer_m + .1)).tolist()


def _release_stop(motion, switch, gain, brake, threshold):
    """Keep the exact FIFO, ramp and capped cruise up to a fractional STOP clock."""
    prefix = []
    for i, start in enumerate(motion.t):
        if start >= switch:
            break
        prefix.append((min(switch, motion.t[i + 1]) - start, motion.a[i]))
    _, speed = motion.sample(switch)
    high, low = stop_segments(float(speed), gain, brake, threshold)
    prefix.extend(((high, -gain), (low / brake, -brake)))
    stopped = _LongitudinalMotion(motion.v[0], prefix)
    stopped.v[-1] = 0.
    return stopped


def _monitor_motion(obs, config, accel, ramp=(), queued_accels=(), *, horizon=_MONITOR_HORIZON):
    """Apply the candidate only after the commands already in flight."""
    delay = config.ego_delay_s
    schedule = _delay_schedule(obs, delay, queued_accels, horizon=horizon)
    return _scheduled_motion(obs, delay, schedule, accel, ramp, command_start=min(delay, horizon), horizon=horizon)


def _rear_schedules(obs, config, slow, *fifos):
    """Follower settlement need not be monotone in the in-flight braking."""
    schedules = [_rear_delay_schedule(obs, config.ego_delay_s, slow)]
    for fifo in fifos:
        if fifo is not None:
            schedule = _fifo_delay_schedule(obs, config.ego_delay_s, fifo)
            if schedule not in schedules:
                schedules.append(schedule)
    return schedules


def _rear_monitor_motion(obs, config, accel, ramp=(), queued_accels=(), *, schedule=None, speed_cap=None,
                         strong_brake=False):
    """In-flight braking also supplies evidence to the following vehicle."""
    delay = config.ego_delay_s
    # The V4.2 replay must reach the command even if the queue itself
    # occupies the entire normal monitor interval.
    horizon = _MONITOR_HORIZON if delay + DT <= _MONITOR_HORIZON else delay + _MONITOR_HORIZON
    if schedule is None:
        schedule = _rear_delay_schedule(obs, delay, queued_accels)
    if strong_brake:
        speed = obs.ego["speed_mps"]
        cap = speed_cap or max(speed, obs.ego.get("speed_limit_mps") or speed)
        slots = [*schedule, *((DT, a) for a in ramp)]
        tail = max(0., horizon - delay - len(ramp) * DT)
        if accel <= -config.ego_brake_mps2:
            # A high-speed STOP can outlast the ordinary three-second sweep.
            motion = _LongitudinalMotion.strong_brake(speed, slots, config.ego_brake_mps2, speed_cap=cap)
            brake = config.ego_brake_mps2
            return _release_stop(motion, motion.t[-1], brake, max(brake, V52_REAR_STRONG_LOW_SPEED_BRAKE_MPS2),
                                 V52_LOW_SPEED_BRAKE_THRESHOLD_MPS)
        slots.append((tail, accel))
        return _LongitudinalMotion.strong_brake(speed, slots, config.ego_brake_mps2, speed_cap=cap)
    return _scheduled_motion(obs, delay, list(schedule), accel, ramp, command_start=0., horizon=horizon,
                             speed_cap=speed_cap)


def _rear_stop_motion(obs, config, schedule, command, profile, switch, *, strong_brake=False):
    """Resume the absolute STOP clock after the FIFO and the issued command."""
    brake = config.ego_brake_mps2
    budget = profile.T + _FOLLOWER_TAIL_TICKS * DT
    start = config.ego_delay_s + DT
    if not math.isfinite(switch) or max(start, switch) > budget:
        return None
    prefix = [*schedule, (DT, command)]
    if switch > start:
        # Keep the fractional last interval when the switch is off-grid.
        times = np.arange(math.ceil((switch - start) / DT)) * DT + start
        times = np.append(times[times < switch - 1.e-12], switch)
        speeds = np.maximum(0., profile.v(times))
        durations = np.diff(times)
        prefix.extend(zip(durations, np.diff(speeds) / durations))
    # The pending commands can leave more speed than the nominal profile
    # at the switch. Brake the executable trajectory all the way to rest.
    if strong_brake:
        speed = obs.ego["speed_mps"]
        cap = max(speed, obs.ego.get("speed_limit_mps") or speed)
        motion = _LongitudinalMotion.strong_brake(speed, prefix, brake, speed_cap=cap)
        stopped = _release_stop(motion, motion.t[-1], brake, max(brake, V52_REAR_STRONG_LOW_SPEED_BRAKE_MPS2),
                                V52_LOW_SPEED_BRAKE_THRESHOLD_MPS)
        return stopped if stopped.t[-1] <= budget else None
    motion = _LongitudinalMotion(obs.ego["speed_mps"], prefix)
    stop = motion.t[-1] + motion.v[-1] / brake
    if not math.isfinite(stop) or stop > budget:
        return None
    horizon = max(_MONITOR_HORIZON, math.ceil(stop / DT) * DT)
    prefix.append((horizon - motion.t[-1], -brake))
    stopped = _LongitudinalMotion(obs.ego["speed_mps"], prefix)
    # Even exact-grid stops can leave a rounded positive speed at the last knot.
    stopped.v[-1] = 0.
    return stopped


def _monitor_front_margins(obs, previous, scene, profiles, prep=None, *, config=None, coasting=False,
                           queued_accels=(), v42_geometry=False, extra_front_obstacles=(), profile=None,
                           v42_monitor=False, horizon=None, stopping=False, include_hidden=True,
                           coast_response=None, hidden_only=False, stop_before_only: bool = False,
                           hidden_sweeps=(), allow_hidden_rolling=True, recovery_bounds=None, v52=False):
    """Signed separation at simultaneous lateral overlap for the selected obstacles."""
    if scene is not None:
        ego = scene.ego
    elif v42_geometry:
        # A distant parked box can be visible beyond the scene builder's
        # occlusion range. The actual vehicle still has to clear it.
        ego = _ego_envelope(obs.ego, config or TrackSConfig(), "actual_v1")
    else:
        ego = KinematicEnvelope()
    if config is None:
        config = TrackSConfig(ego_brake_mps2=ego.max_decel, ego_delay_s=ego.rho)
    if horizon is None:
        horizon = _v42_stop_horizon(obs, config, queued_accels) if v42_monitor else _MONITOR_HORIZON
    brake = config.ego_brake_mps2
    margins = [math.inf] * len(profiles)
    pad = _MONITOR_HALF_WIDTH + ego.pos_margin_y
    lateral = None
    revised = prep is not None and prep.revision is not None and prep.effective_lateral != 0.
    if v42_geometry or v42_monitor:
        if prep is not None and prep.effective_lateral:
            elapsed = (obs.decision_ns - prep.start_ns) / 1e9
            if scene is not None:
                profile = profile or combined_profile(scene, prep, elapsed)
        bounds = recovery_bounds or _monitor_box_bounds(ego, profile)
    elif revised:
        elapsed = (obs.decision_ns - prep.start_ns) / 1e9
        tracked = replace(ego, width=2. * _MONITOR_HALF_WIDTH, y0=obs.ego["lateral_offset_m"])
    elif prep is not None and prep.effective_lateral:
        # Work in the current ego frame. Cover the observed tracking lag
        # and the commanded quintic with the same envelope as the verifier.
        elapsed = (obs.decision_ns - prep.start_ns) / 1e9
        p = _profiles((GRID[0], prep.contract), (0.,), _HORIZON, 0., None)
        lateral = replace(p, start=p.start - elapsed)
        shift = prep.contract.lateral * _quintic(elapsed / p.duration[1])
        tracked = _tracking_envelope(replace(ego, width=2. * _MONITOR_HALF_WIDTH, y0=-shift),
                                     prep.y0 - obs.ego["lateral_offset_m"])

    def overlaps(gap, length, low_y, high_y, vy, onset, clear):
        if v42_geometry or v42_monitor:
            # A stopped ego occupies its final box indefinitely. A moving
            # crosser has a finite geometric exit even without a clear time.
            start = onset
            # A near-longitudinal lead also has a constant-speed tail after
            # the final motion knot. Do not extrapolate it for minutes.
            crossing = v42_monitor and vy and (not v52 or abs(vy) >= .3)
            end = clear if crossing else min(clear, max(horizon, onset) if stopping else horizon)
            if start > end:
                return
            if prep is not None and prep.effective_lateral:
                obstacle = CorridorObstacle(gap, gap + length, low_y, high_y, t_onset=start,
                                            v_y=vy, t_clear=end)
                yield from revised_monitor_windows(ego, prep, elapsed, obstacle, scene.T if scene else _HORIZON,
                                                   profile=profile, bounds=bounds)
                return
            low, high = bounds[2] - high_y - _ROUND_OFF_M, bounds[3] - low_y + _ROUND_OFF_M
            if vy:
                entry, leave = sorted((onset + low / vy, onset + high / vy))
                start, end = max(start, entry), min(clear if stopping else end, leave)
            elif not low <= 0. <= high:
                return
            if start <= end:
                yield start, end
            return
        if revised or lateral is not None:
            obstacle = CorridorObstacle(gap, gap + length, low_y, high_y, v_y=vy,
                                        t_clear=_MONITOR_HORIZON)
            if revised:
                yield from revised_monitor_windows(tracked, prep, elapsed, obstacle, _HORIZON)
                return
            sweep_scene = SceneGeometry(tracked, obstacle, T=_MONITOR_HORIZON)
            indices, first, last = _lateral_windows(sweep_scene, lateral, obstacle)
            yield from zip(first[indices == 1], last[indices == 1])
            return
        start, end = 0., _MONITOR_HORIZON
        if vy:
            entry, leave = sorted(((-pad - high_y) / vy, (pad - low_y) / vy))
            start, end = max(start, entry), min(end, leave)
            if start > end:
                return
        elif low_y > pad or high_y < -pad:
            return
        yield start, end

    def sweep(gap, length, low_y, high_y, vx, vy, *, kind=None, onset=0., clear=math.inf):
        # gap_m is already bumper-to-bumper. The far face also includes
        # the full ego length for clearing the actor before lateral entry.
        lo, hi = gap - ego.pos_margin_s, gap + length + 4.8 + ego.pos_margin_s
        if v42_geometry or v42_monitor:
            # front_box_bounds is centered on the box longitudinally. The
            # measured gap already includes the offset to its front bumper.
            ref = gap + .5 * ego.length - vx * onset
            lo, hi = ref - bounds[1], ref + length - bounds[0]
        forecasts = [(_LongitudinalMotion(vx), profiles)]
        if kind in ("vehicle", "cyclist") and vx > 0.:
            # The lead can brake immediately. Keep the coasting trajectory
            # too, since it can be the binding far face during lateral entry.
            responses = profiles
            if (kind == "vehicle" and coasting and previous is None and vy == 0.
                    and vx >= obs.ego["speed_mps"]):
                # On first sight allow one coast tick only if we can still stop
                # behind a lead that brakes now. Never relax a braking command.
                response = coast_response or _monitor_motion(
                    obs, config, -brake, ramp=(0.,), queued_accels=queued_accels, horizon=horizon)
                responses = [response, *profiles[1:]]
            braking = max(horizon, vx / brake) if v42_monitor and vy else horizon
            forecasts.append((_LongitudinalMotion(vx, ((braking, -brake),)), responses))
        for start, end in overlaps(gap, length, low_y, high_y, vy, onset, clear):
            for actor, responses in forecasts:
                for i, profile in enumerate(responses):
                    margin = profile.front_margin(actor, start, end, lo, hi, stop_before_only=stop_before_only)
                    margins[i] = min(margins[i], margin)

    def sweep_obstacle(obstacle):
        sweep(obstacle.s_lo - .5 * ego.length, obstacle.s_hi - obstacle.s_lo,
              obstacle.y_lo - ego.y0, obstacle.y_hi - ego.y0, obstacle.v_x, obstacle.v_y,
              onset=obstacle.t_onset, clear=obstacle.t_clear)

    if include_hidden and hidden_sweeps:
        # Each connected window must clear the same face for every brake
        # gain and FIFO. Travel is nondecreasing, so the two endpoints
        # suffice for a crossing with a stationary longitudinal interval.
        motions = []
        for motion in profiles:
            if isinstance(motion, _FrontEnvelope):
                slow, fast = motion.slow, motion.fast
            else:
                slow = fast = motion
            may_pass = (allow_hidden_rolling and not stop_before_only and not (fast.a > 0.).any())
            motions.append((slow, fast, may_pass))
        for o in hidden_sweeps:
            near, far = o.s_lo - bounds[1], o.s_hi - bounds[0]
            windows = overlaps(o.s_lo, o.s_hi - o.s_lo, o.y_lo - ego.y0, o.y_hi - ego.y0,
                               o.v_y, o.t_onset, o.t_clear)
            for a, b in windows:
                for i, (slow, fast, may_pass) in enumerate(motions):
                    margin = near - fast.travel_at(b)
                    if may_pass or far < 0.:
                        margin = max(margin, slow.travel_at(a) - far)
                    margins[i] = min(margins[i], margin)
    if hidden_only:
        # The comparison with BASE must not be decided by a visible box.
        if not hidden_sweeps and scene is not None and scene.occluder is not None:
            sweep_obstacle(scene.obstacle)
        return margins

    for track in obs.visible_front_tracks:
        kind = track.get("kind", "vehicle")
        solid = kind == "occluder" or (kind == "vehicle" and track["speed_mps"] == 0.)
        if not (v42_geometry or v42_monitor) and not solid and track["gap_m"] > _MONITOR_RANGE:
            continue
        length, radius = _track_dimensions(kind)
        y = track.get("lateral_m", 0.)
        vy = 0. if solid else _lateral_velocity(track, obs, previous)
        vx = 0. if solid else math.sqrt(max(0., track["speed_mps"]**2 - vy**2))
        sweep(track["gap_m"], length, y - radius, y + radius, vx, vy, kind=kind)
    if scene is not None:
        if ((v42_geometry and prep is None and scene.occluder is None)
                or (include_hidden and not hidden_sweeps and (v42_monitor or v42_geometry)
                    and scene.occluder is not None)):
            # Protective sweeps include the modeled crosser. Visible arbitration
            # only uses it to guard braking in physical fallback.
            for obstacle in (scene.obstacle, *extra_front_obstacles):
                if obstacle is None:
                    continue
                sweep_obstacle(obstacle)
        for box in (scene.occluder, *scene.extra_solids):
            if box is not None:
                sweep(box.s_lo - ego.length / 2, box.s_hi - box.s_lo,
                      box.y_lo - ego.y0, box.y_hi - ego.y0, 0., 0.)
    return margins


def _rear_stop_knots(profiles):
    """Pad at rest so all follower realizations can share the ego knots."""
    knots = np.empty((4, len(profiles), max(len(p.t) for p in profiles)))
    for row, p in enumerate(profiles):
        n = len(p.t)
        knots[:, row, :n] = p.t, p.x, p.v, p.a
        knots[:, row, n:] = knots[:, row, n-1:n]
    return knots, np.array([p.braking_onset for p in profiles])[:, None]


def _stopped_rear_minima(bank, speed, delay, brake):
    """Vectorized exact relative minima for independent trajectories ending at rest.

    For each ego interval, an interior minimum can only be a zero of
    relative velocity on the follower's coast or brake segment. Both
    velocities are continuous at the follower switch. After follower
    rest the gap cannot decrease. Also test all ego knots and final rest.
    """
    (t, x, v, a), onset = bank
    reaction = onset + delay
    braking = np.clip(t - reaction, 0., speed / brake)
    gap = x - speed * np.minimum(t, reaction) - braking * (speed - .5 * brake * braking)
    final = x[:, -1] - speed * (reaction[:, 0] + .5 * speed / brake)
    result = np.minimum(gap.min(axis=1), final)
    # Solve on each quadratic, checking that the root lies inside
    # both its ego interval and the corresponding follower segment.
    duration = np.diff(t, append=t[:, -1:], axis=1)
    for b in (0., brake):
        rate = v - speed + b * (t - reaction)
        slope = a + b
        u = -rate / np.where(slope > 0., slope, 1.)
        valid = (slope > 0.) & (u > 0.) & (u < duration)
        if b:
            valid &= (t + u >= reaction) & (t + u <= reaction + speed / brake)
        else:
            valid &= t + u <= reaction
        root_gap = x - speed * t + .5 * b * (t - reaction)**2 + .5 * u * rate
        result = np.minimum(result, np.where(valid, root_gap, math.inf).min(axis=1))
    return result


def _monitor_rear_margins(obs, config, profiles, history, *, batch_stops=False):
    """Sweep the monitor interval, any triggered braking tail, and continuous settling."""
    gaps = np.full(len(profiles), math.inf)
    if obs.visible_rear_tracks:
        ticks = _MONITOR_TICKS
        horizons = [_MONITOR_HORIZON] * len(profiles)
        options = {}
        if any(p.t[-1] > _MONITOR_HORIZON + 1.e-12 for p in profiles):
            # A long STOP must not extend a different row's settling budget.
            counts = np.array([max(len(ticks), math.ceil((p.t[-1] - 1.e-12) / DT) + 1)
                               for p in profiles])
            ticks = np.arange(counts.max()) * DT
            horizons = ticks[counts - 1]
            options["sample_counts"] = counts
        positions, speeds = np.asarray([p.sample(ticks) for p in profiles]).transpose(1, 0, 2)
        brake = config.follower_brake_mps2
        relative_minima = {}
        batch_stops = (batch_stops and len(profiles) > 4
                       and all(p.v[-1] == 0. and math.isfinite(p.braking_onset) for p in profiles))
        if batch_stops:
            bank = _rear_stop_knots(profiles)
        for rear in obs.visible_rear_tracks:
            gap, speed = rear["gap_m"], rear["speed_mps"]
            for delay in (config.follower_delay_s, config.follower_delay_s + .3):
                # Only the analytic relative travel is gap-independent. Each
                # follower still needs a separate delayed headway replay.
                key = speed, delay
                if key not in relative_minima and batch_stops:
                    relative_minima[key] = _stopped_rear_minima(bank, speed, delay, brake)
                elif key not in relative_minima:
                    minima = []
                    followers = {}
                    for profile, horizon in zip(profiles, horizons, strict=True):
                        reaction = profile.braking_onset + delay
                        if reaction not in followers:
                            schedule = ((reaction, 0.), (speed / brake, -brake)) if math.isfinite(reaction) else ()
                            followers[reaction] = _LongitudinalMotion(speed, schedule)
                        end = max(horizon, reaction + speed / brake) if math.isfinite(reaction) else horizon
                        minima.append(profile.relative_range(followers[reaction], 0., end)[0])
                    relative_minima[key] = minima
                analytic = [gap + delta for delta in relative_minima[key]]
                continuous = continuous_gap_follower_min_gap(
                    positions, speeds, gap, speed, delay, brake, DT, history, **options)
                gaps = np.minimum(gaps, np.minimum(analytic, continuous))
    return (gaps - (config.rear_buffer_m + .1)).tolist()


def _executable_rear_margins(obs, config, targets, queued_accels, history, actual_fifo=None,
                             *feedback_fifos, suffixes=(), strong_brake=False):
    """Bound each applied command under a hold, a one-tick pulse and any owned suffix."""
    if not obs.visible_rear_tracks:
        return [math.inf] * len(targets)
    if any(p is None for p in suffixes):
        return [-math.inf] * len(targets)
    schedules = _rear_schedules(obs, config, queued_accels, actual_fifo, *feedback_fifos)
    options = dict(strong_brake=True) if strong_brake else {}
    profiles = []
    indices = {}
    for target in targets:
        if target in indices:
            continue
        start = len(profiles)
        for schedule in schedules:
            profiles.append(_rear_monitor_motion(obs, config, target, schedule=schedule, **options))
            if target != 0.:
                profiles.append(_rear_monitor_motion(obs, config, 0., (target,), schedule=schedule, **options))
        profiles.extend(suffixes)
        indices[target] = slice(start, len(profiles))
    margins = _monitor_rear_margins(obs, config, profiles, history)
    # A missing or unsettled replay cannot certify either continuation.
    if len(margins) != len(profiles):
        return [-math.inf] * len(targets)
    bounded = [m if math.isfinite(m) else -math.inf for m in margins]
    return [min(bounded[indices[target]]) for target in targets]


@dataclass(frozen=True, slots=True)
class RecoveryCertificate:
    """One issue followed by a concrete backup. The final full brake holds to rest."""

    owner_epoch: int
    locus_digest: str
    observation_ns: int
    guard_deadline_ns: int
    command_prefix: tuple[Command, ...]
    backup_commands: tuple[Command, ...]
    queue_digest: str
    envelope_digest: str
    front_margin_m: float
    rear_margin_m: float
    lane_margin_m: float
    side_margin_m: float
    progress_gain_m: float


@dataclass(frozen=True, slots=True)
class _Obligation:
    locus_uid: str
    state: str = "BASE_UNCOMMITTED"
    owner_epoch: int = 0
    created_ns: int | None = None
    retired_ns: int | None = None
    retirement_reason: str | None = None
    brake_gain: float | None = None
    guard_deadline_ns: int | None = None

    @property
    def active(self):
        return self.created_ns is not None and self.retired_ns is None


def _finite_margin(value):
    return float(value) if math.isfinite(value) else None


def _stop_speed_ceiling(distance, gain, brake, threshold, delay=0.):
    """Invert delay*v + stop_distance(v) at the two continuous branches."""
    low = threshold if gain < brake else 0.
    tail = low * low / (2. * brake)
    if distance <= tail + delay * low:
        return math.sqrt((brake * delay)**2 + 2. * brake * max(0., distance)) - brake * delay
    return math.sqrt((gain * delay)**2 + low * low + 2. * gain * (distance - tail)) - gain * delay


def _pulse_bank(previous, ceiling, step, gain):
    """Finite physical accelerations before the first full-brake decision.

    A row ends just *before* -gain. A fractional final slew lands exactly on
    the requested peak or brake. Equal rows after clipping share a replay.
    """
    rows = {}
    for peak, extra in [*((0., k) for k in (0, 1, 4, 8, 12, 16, 20)), (.25, 0), (.5, 0), (.5, 1),
                        *((a, k) for a in (1., 2., 3.) for k in range(5))]:
        peak = min(peak, ceiling)
        accel = previous
        ramp = []
        while abs(peak - accel) > step:
            accel += math.copysign(step, peak - accel)
            ramp.append(accel)
        ramp.extend([peak] * (1 + extra))
        accel = peak
        while accel - step > -gain + 1.e-12:
            accel -= step
            ramp.append(accel)
        rows[tuple(ramp)] = None
    return tuple(rows)


def _pulse_metrics(rows, x, v, previous, ceiling, gain, brake, threshold):
    """Vectorize exact tick integrals, stop tails and local capped progress."""
    lengths = np.fromiter(map(len, rows), int)
    horizon = round(1. / DT)
    a = np.full((len(rows), max(horizon, lengths.max())), -gain, dtype=float)
    for i, row in enumerate(rows):
        a[i, :len(row)] = row
    k = np.arange(a.shape[1])
    before = k < lengths[:, None]
    # A weak initial brake can reach rest before the ramp turns positive.
    # Remove accumulated deficits so a restart has no negative speed debt.
    raw = v + np.cumsum(a * DT, axis=1)
    speeds = raw - np.minimum(0., np.minimum.accumulate(raw, axis=1))
    start = np.column_stack((np.full(len(rows), v), speeds[:, :-1]))
    moving = np.where(a >= 0., DT, np.minimum(DT, start / np.maximum(1.e-30, -a)))
    distances = np.sum(np.where(before, moving * (start + .5 * a * moving), 0.), axis=1)
    switch_v = start[np.arange(len(rows)), np.minimum(lengths, a.shape[1]-1)]
    switch_v = np.where(lengths == a.shape[1], speeds[:, -1], switch_v)
    stop = x + distances + stop_distance(switch_v, gain, brake, threshold)
    if threshold:
        # Full braking below v_c can be stronger than the last slew slot.
        elapsed = (k + 1 - lengths[:, None]) * DT
        speeds = np.where(before, speeds, stop_speed(switch_v[:, None], gain, brake, threshold,
                                                     elapsed=elapsed))
    base = np.maximum(0., v + (k[:horizon] + 1) * ceiling * DT)
    progress = np.minimum(speeds[:, :horizon], base).sum(axis=1) * DT
    jerk = np.diff(a[:, :horizon], axis=1, prepend=previous) / DT
    score = progress - DT * (1.e-4 * (a[:, :horizon]**2).sum(axis=1) + 1.e-5 * (jerk**2).sum(axis=1))
    return stop, speeds.max(axis=1), progress, score


@dataclass(frozen=True, slots=True)
class ExecutionEnvelope:
    """Physical authority granted for one owned maneuver, on its original clock."""

    owner_epoch: int
    start_ns: int
    handback_s: float
    profile_kind: str
    effective_delta_v: float
    brake_lower_mps2: float
    brake_upper_mps2: float
    jerk_limit_mps3: float
    authority_mode: str
    owned_profile: BrakingProfile
    revision_profile: BrakingProfile | None = None
    # Later evidence travels with the epoch without changing the originally
    # granted profile or either physical limit.
    evidenced_brake_mps2: float | None = None

    @property
    def available_brake_mps2(self):
        return self.evidenced_brake_mps2 or self.brake_lower_mps2

    def __post_init__(self):
        active = self.revision_profile or self.owned_profile
        if (type(self.owner_epoch) is not int or self.owner_epoch < 0
                or type(self.start_ns) is not int or self.start_ns < 0
                or not all(map(math.isfinite, (self.handback_s, self.effective_delta_v, self.brake_lower_mps2,
                                               self.brake_upper_mps2, self.jerk_limit_mps3)))
                or self.authority_mode not in ("nominal", "degraded_escalated", "extended_fallback")
                or self.profile_kind != active.mode
                or self.revision_profile is not None and active.mode != "residual_trapezoid"
                or not 0. < self.brake_lower_mps2 <= self.brake_upper_mps2
                or (self.evidenced_brake_mps2 is not None
                    and not 0. < self.evidenced_brake_mps2 <= self.brake_lower_mps2)
                or not 0. < self.jerk_limit_mps3
                or not 0. <= self.effective_delta_v or not 0. <= self.handback_s):
            raise ValueError("invalid execution envelope")


@dataclass(frozen=True, slots=True)
class _Preparation:
    contract: PreventiveContract
    start_ns: int
    v0: float
    a0: float
    y0: float
    braking_ns: int | None = None
    override_s: float | None = None
    continuation_mode: str = "STOP"
    handback_s: float = _HORIZON
    revision: RevisionOverlay | None = None
    lateral_dropped: bool = False
    protective_decel_mps2: float | None = None
    speed_floor_mps: float | None = None
    execution_envelope: ExecutionEnvelope | None = None

    @property
    def effective_lateral(self):
        if self.lateral_dropped or self.protective_decel_mps2 is not None:
            return 0.
        if self.revision is not None:
            # A straight endpoint can still have a nonzero intervening sweep.
            return (self.contract.lateral + self.revision.lateral) or self.contract.lateral
        return self.contract.lateral

    def causal_state(self):
        state = {k: v for k, v in asdict(self).items()
                 if v is not None and (k != "lateral_dropped" or v)}
        if self.revision is not None:
            state["revision"] = {k: v for k, v in state["revision"].items() if v is not None}
        return state

    def stop_due(self, obs, config):
        if self.continuation_mode != "STOP":
            return False
        deadline = self.revision.override_s if self.revision is not None else self.override_s
        elapsed = (obs.decision_ns - self.start_ns) / 1e9
        # The next emergency command must wait for this tick as well as the FIFO.
        return deadline is not None and elapsed >= deadline - config.ego_delay_s - DT - 1.e-12

    def command(self, obs, base, config, *, average_anchor=True, queued_dv=0.,
                prev_accel=None, j_max=KinematicEnvelope().j_max, brake_gain: float | None = None):
        envelope = self.execution_envelope
        if envelope is not None:
            brake_gain = min(brake_gain or envelope.brake_upper_mps2, envelope.available_brake_mps2)
            j_max = envelope.jerk_limit_mps3
        if self.protective_decel_mps2 is not None:
            floor = self.speed_floor_mps or 0.
            speed = max(0., obs.ego["speed_mps"] + queued_dv)
            if envelope is not None:
                # Request the protective deceleration at the weak gain, but
                # bound the pedal at the strongest permitted actuator response.
                cap = max(0., speed - floor) / (DT * envelope.brake_upper_mps2)
                pedal = min(-self.protective_decel_mps2 / brake_gain, cap)
                return _limit_accel(base, -pedal * config.ego_brake_mps2, config)
            taper = DT if brake_gain is not None else max(.25, DT)
            accel = 0. if speed <= floor + 1.e-9 else max(
                self.protective_decel_mps2, (floor - speed) / taper)
            # No lateral overlay or positive throttle during the hold.
            return _limit_accel(base, accel, config, brake_gain=brake_gain)

        # Average feedforward over the next actuation tick on the absolute preparation clock.
        elapsed = (obs.decision_ns - self.start_ns) * 1e-9
        q = self.contract
        duration = q.duration_fraction * _HORIZON
        start = _quintic(elapsed / duration)
        end = _quintic((elapsed + DT) / duration)
        anchor = self.a0 if elapsed < _HORIZON else 0.
        if average_anchor and elapsed < _HORIZON < elapsed + DT:
            anchor *= (_HORIZON - elapsed) / DT
        rev = self.revision
        if envelope is not None and envelope.profile_kind != "quintic":
            # A residual replaces the remaining longitudinal curve. The two
            # lateral clocks continue unchanged, including across the splice.
            profile = envelope.owned_profile
            if rev is None:
                drop_start, drop_end = profile.drop(elapsed), profile.drop(elapsed + DT)
            else:
                t = (obs.decision_ns - rev.start_ns) / 1e9
                splice = (rev.start_ns - self.start_ns) / 1e9
                residual = envelope.revision_profile

                def drop(z, relative):
                    if residual is not None and relative >= 0.:
                        return profile.drop(splice) + residual.drop(relative)
                    return profile.drop(z) + rev.delta_v * _quintic(relative / rev.duration_s)

                drop_start, drop_end = drop(elapsed, t), drop(elapsed + DT, t + DT)
            target = max(0., self.v0 + self.a0 * min(elapsed, _HORIZON) - drop_start)
            accel = anchor - (drop_end - drop_start) / DT + .95 * (target - obs.ego["speed_mps"])
            if prev_accel is not None:
                step = j_max * DT
                accel = min(prev_accel + step, max(prev_accel - step, accel))
            command = _limit_accel(base, accel, config, brake_gain=brake_gain)
            if self.effective_lateral:
                offset = self.y0 + q.lateral * end
                if rev is not None:
                    offset += rev.lateral * _quintic((t + DT) / rev.duration_s)
                command = replace(command, steer=_clip(base.steer + _pursuit(obs, offset) - _pursuit(obs)))
            return command
        if rev is not None:
            t = (obs.decision_ns - rev.start_ns) / 1e9
            u = _quintic(t / rev.duration_s)
            w = _quintic((t + DT) / rev.duration_s)
            target = max(0., self.v0 + self.a0 * min(elapsed, _HORIZON) - q.delta_v * start - rev.delta_v * u)
            feedforward = anchor - (q.delta_v * (end-start) / DT + rev.delta_v * (w-u) / DT)
            accel = feedforward + .95 * (target - obs.ego["speed_mps"])
            if prev_accel is not None:
                # Limit feedback and feedforward together, before BASE can brake harder.
                step = j_max * DT
                accel = min(prev_accel + step, max(prev_accel - step, accel))
            command = (_limit_accel(base, accel, config, brake_gain=brake_gain)
                       if q.delta_v or rev.delta_v or elapsed >= _HORIZON else base)
            if self.effective_lateral:
                offset = self.y0 + q.lateral * end + rev.lateral * w
                command = replace(command, steer=_clip(base.steer + _pursuit(obs, offset) - _pursuit(obs)))
            return command
        if (envelope is None and brake_gain is not None and 0. < brake_gain < config.ego_brake_mps2
                and q.delta_v > 3. and 1.875 * q.delta_v / duration > brake_gain):
            # The quintic peak exceeds the available brake. Keep the lateral clock unchanged.
            drop_start = _trapezoid_dv(elapsed, q.delta_v, brake_gain, j_max)
            drop_end = _trapezoid_dv(elapsed + DT, q.delta_v, brake_gain, j_max)
            target = max(0., self.v0 + self.a0 * min(elapsed, _HORIZON) - drop_start)
            feedforward = anchor - (drop_end - drop_start) / DT
        else:
            target = max(0., self.v0 + self.a0 * min(elapsed, _HORIZON) - q.delta_v * start)
            feedforward = anchor - q.delta_v * (end - start) / DT
        accel = feedforward + .95 * (target - obs.ego["speed_mps"])
        if q.delta_v > 3. and prev_accel is not None:
            # A gain update can switch an in-flight yield back to the quintic.
            step = j_max * DT
            accel = min(prev_accel + step, max(prev_accel - step, accel))
        command = (_limit_accel(base, accel, config, brake_gain=brake_gain)
                   if q.delta_v or elapsed >= _HORIZON else base)
        if q.lateral and not self.lateral_dropped:
            offset = self.y0 + q.lateral * end
            command = replace(command, steer=_clip(base.steer + _pursuit(obs, offset) - _pursuit(obs)))
        return command


def _leaf_authority(compiled, support):
    """Freeze eligible actions at reset. A split has no implicit parent action.

    A support document binds tree_sha256 and compiled_bytecode_digest to
    'leaves' keyed by path or UID. Optional 'ancestors' use the same keys
    and counts plus a separately calibrated 'action' in the tree grammar.
    """
    from .tree_compile import action_masks

    if (not isinstance(support, dict) or compiled is None
            or support.get("tree_sha256") != compiled.tree_sha256
            or support.get("compiled_bytecode_digest") != compiled.compiled_bytecode_digest):
        raise ValueError("leaf support must match tree_sha256 and compiled_bytecode_digest")
    leaves = support.get("leaves", support)
    ancestors = support.get("ancestors", leaves)
    if not isinstance(leaves, dict) or not isinstance(ancestors, dict):
        raise ValueError("expected leaf support mappings")

    def eligible(bank, path):
        uid = canonical_leaf_uid(compiled.tree_sha256, path)
        if uid in bank and path in bank:
            raise ValueError("duplicate support for the same path and UID")
        row = bank.get(uid, bank.get(path))
        if (isinstance(row, dict) and row.get("eligible") is True
                and type(row.get("n_families")) is int and row["n_families"] >= 4
                and type(row.get("n_towns")) is int and row["n_towns"] >= 2):
            return row
        return None

    actions = {}
    for path in compiled.leaf_paths:
        if eligible(leaves, path):
            actions[path] = (path, None)
            continue
        for depth in reversed(range(len(path))):
            parent = path[:depth]
            row = eligible(ancestors, parent)
            if row and "action" in row:
                masks = action_masks(row["action"], library_version=compiled.library_version)
                actions[path] = (parent, masks)
                break
    return actions


class _TreePolicy:
    """Load and compile once per episode. The router has no actuator access."""

    def __init__(self, path, library_version):
        assert_no_forbidden_eval_path(path)
        try:
            from . import tree_compile, tree_runtime, tree_schema
        except ImportError as exc:
            raise ValueError("a configured HEGEL_TREE requires the tree compiler and runtime") from exc
        data = Path(path).read_bytes()
        self.file_sha256 = hashlib.sha256(data).hexdigest()
        tree = tree_schema.parse(data)
        self.compiled = tree_compile.compile_tree(tree, library_version=library_version,
                                                 upgrade_v2=library_version == "v3")
        self.runtime = tree_runtime
        self.ownership = tree_runtime.ManeuverOwnershipTracker()


@dataclass(frozen=True, slots=True)
class TreeAuthority:
    """Authority recorded by the worker and replayable without its local files."""

    settings_digest: str
    authority_mode: str
    compiled_bytecode_digest: str | None
    leaf_support_digest: str | None
    enable_v52_shared_profile: bool = False
    enable_v52_arrival_window: bool = False
    enable_v52_early_handback: bool = False
    enable_v52_certified_recovery: bool = False
    enable_v52_obligation_monitor: bool = False

    def __post_init__(self):
        _digest(self.settings_digest)
        for key in _V52_SWITCHES:
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be boolean")
        if self.authority_mode not in ("CALIBRATED_GUARD", "DISCOVER_PRIOR_PROBE"):
            raise ValueError("unknown tree authority mode")
        for digest in (self.compiled_bytecode_digest, self.leaf_support_digest):
            if digest is not None:
                _digest(digest)

    def bind_policy_seal(self, policy: PolicySeal) -> PolicySeal:
        parts = dict(policy.components)
        binding = dict(
            guard=parts["guard"], settings=self.settings_digest, authority_mode=self.authority_mode,
            compiled_bytecode_digest=self.compiled_bytecode_digest, leaf_support_digest=self.leaf_support_digest)
        binding.update({key: True for key in _V52_SWITCHES if getattr(self, key)})
        parts["guard"] = canonical_digest(binding)
        return replace(policy, components=tuple(parts.items()))


def bind_comparator_policy_seal(policy: PolicySeal, settings_digest: str) -> PolicySeal:
    """Bind the comparator's executed settings at collection and replay."""
    _digest(settings_digest)
    parts = dict(policy.components)
    parts["arbitration"] = canonical_digest(dict(arbitration=parts["arbitration"], settings=settings_digest))
    return replace(policy, components=tuple(parts.items()))


def _timed_step_phase(key):
    """Count a phase only inside the current instrumented evaluate call."""
    def decorate(method):
        @wraps(method)
        def timed(self, *args, **kwargs):
            timing = self._step_timing
            if timing is None:
                return method(self, *args, **kwargs)
            start = perf_counter_ns()
            result = method(self, *args, **kwargs)
            timing[key] += (perf_counter_ns() - start) / 1e6
            return result
        return timed
    return decorate


class UnifiedContingencyExecutor(TrackSContingencyExecutor):
    """One instance per episode. Only applied feedback changes planner memory."""

    @classmethod
    def from_reset_config(cls, config, mode="contingency", *, revision_yield_bank: bool = False,
                          enable_track_memory: bool = False, enable_v5_hidden_physics: bool = False,
                          enable_v5_locus_latch: bool = False, enable_v5_unified_initiation: bool = False,
                          enable_v52_shared_profile: bool = False, enable_v52_arrival_window: bool = False,
                          enable_v52_early_handback: bool = False, enable_v52_certified_recovery: bool = False,
                          enable_v52_obligation_monitor: bool = False):
        """Use the same physical parameters and policy defaults for execution and replay."""
        options = config.copy()
        arm = options.pop("arm", "B0" if mode == "base" else "G6")
        keys = ("prior_model_path", "thresholds", "guard_config", "follower_tail",
                "action_consistent", "rear_mode", "library_version", "clean_projection",
                "require_full_history", "tree_json_path", "leaf_support", "leaf_support_path",
                "discover_prior_probe", "allow_learned_residual", "monitor_version",
                "conditional_recovery", "wait_mode", "lane_verifier_version", "enable_owned_revision",
                "enable_protective_handoff", "revision_cost")
        extra = {k: options.pop(k) for k in keys if k in options}
        for key, default in dict(revision_yield_bank=revision_yield_bank,
                                 enable_track_memory=enable_track_memory,
                                 enable_v5_hidden_physics=enable_v5_hidden_physics,
                                 enable_v5_locus_latch=enable_v5_locus_latch,
                                 enable_v5_unified_initiation=enable_v5_unified_initiation,
                                 enable_v52_shared_profile=enable_v52_shared_profile,
                                 enable_v52_arrival_window=enable_v52_arrival_window,
                                 enable_v52_early_handback=enable_v52_early_handback,
                                 enable_v52_certified_recovery=enable_v52_certified_recovery,
                                 enable_v52_obligation_monitor=enable_v52_obligation_monitor).items():
            if type(default) is not bool:
                raise ValueError(f"{key} must be boolean")
            extra[key] = options.pop(key, default)
        return cls(arm, TrackSConfig(**options), **extra)

    def __init__(self, arm="G6", config=TrackSConfig(), *, prior_model_path=None,
                 thresholds=None, guard_config=None, follower_tail=False,
                 action_consistent: bool = False, rear_mode: str = "hard_stop_legacy",
                 library_version: str = "v1", clean_projection: bool = False,
                 require_full_history: bool = False, tree_json_path: str | Path | None = None,
                 leaf_support_path: str | Path | None = None, leaf_support: dict | None = None,
                 discover_prior_probe: bool = False, allow_learned_residual: bool = False,
                 monitor_version: str = "legacy_v0", conditional_recovery: bool | None = None,
                 wait_mode: str = "full_wait", lane_verifier_version: str = "legacy",
                 enable_owned_revision: bool = False, enable_protective_handoff: bool = False,
                 revision_cost: float = 0.0, revision_yield_bank: bool = False,
                 enable_track_memory: bool = False, enable_v5_hidden_physics: bool = False,
                 enable_v5_locus_latch: bool = False, enable_v5_unified_initiation: bool = False,
                 enable_v52_shared_profile: bool = False, enable_v52_arrival_window: bool = False,
                 enable_v52_early_handback: bool = False, enable_v52_certified_recovery: bool = False,
                 enable_v52_obligation_monitor: bool = False):
        predictive = monitor_version == "predictive_v1"
        if conditional_recovery is None:
            # An explicit False permits the V4 ablation with only the shared monitor.
            conditional_recovery = predictive
        if (arm not in ALL_ARMS or rear_mode not in ("hard_stop_legacy", "candidate_conditioned")
                or library_version not in ("v1", "v2", "v3")
                or lane_verifier_version not in ("legacy", "actual_v1")
                or monitor_version not in ("legacy_v0", "predictive_v1")
                or any(type(v) is not bool for v in (follower_tail, action_consistent, conditional_recovery,
                                                      clean_projection, require_full_history,
                                                      discover_prior_probe, allow_learned_residual,
                                                      enable_owned_revision, enable_protective_handoff))):
            raise ValueError("invalid arm or execution options")
        if type(revision_cost) not in (float, int) or not math.isfinite(revision_cost) or revision_cost < 0.:
            raise ValueError("revision_cost must be finite and nonnegative")
        if type(revision_yield_bank) is not bool:
            raise ValueError("revision_yield_bank must be boolean")
        if revision_yield_bank and arm != "HEGEL_TREE":
            raise ValueError("revision_yield_bank is only supported on HEGEL_TREE")
        if type(enable_v52_shared_profile) is not bool:
            raise ValueError("enable_v52_shared_profile must be boolean")
        if enable_v52_shared_profile:
            # A standalone master switch includes the owned and protective
            # transitions required to respond to degraded physical authority.
            enable_owned_revision = enable_protective_handoff = True
        if revision_yield_bank and not enable_owned_revision:
            raise ValueError("revision_yield_bank requires enable_owned_revision=True")
        v5 = dict(enable_track_memory=enable_track_memory, enable_v5_hidden_physics=enable_v5_hidden_physics,
                  enable_v5_locus_latch=enable_v5_locus_latch,
                  enable_v5_unified_initiation=enable_v5_unified_initiation,
                  enable_v52_shared_profile=enable_v52_shared_profile,
                  enable_v52_arrival_window=enable_v52_arrival_window,
                  enable_v52_early_handback=enable_v52_early_handback,
                  enable_v52_certified_recovery=enable_v52_certified_recovery,
                  enable_v52_obligation_monitor=enable_v52_obligation_monitor)
        for key, enabled in v5.items():
            if type(enabled) is not bool:
                raise ValueError(f"{key} must be boolean")
            if enabled and arm != "HEGEL_TREE" and not (
                    key == "enable_track_memory" and arm in ("B0_emg", "B5", "G6")):
                raise ValueError(f"{key} is not supported on {arm}")
        self.enable_v52_shared_profile = enable_v52_shared_profile
        self.enable_v52_arrival_window = enable_v52_arrival_window
        self.enable_v52_early_handback = enable_v52_early_handback
        self.enable_v52_certified_recovery = enable_v52_certified_recovery
        self.enable_v52_obligation_monitor = enable_v52_obligation_monitor
        self._r8_enabled = enable_v52_certified_recovery or enable_v52_obligation_monitor
        self._use_arrival = enable_v52_arrival_window or self._r8_enabled
        self._v52_enabled = enable_v52_shared_profile or self._use_arrival or enable_v52_early_handback
        if self._r8_enabled:
            self._recovery_certificate: RecoveryCertificate | None = None
            self._obligations: dict[str, _Obligation] = {}
        if self._use_arrival:
            self._arrival_state = ArrivalState()
        if self._use_arrival or enable_v52_early_handback:
            self._arrival_release = None
        if self._v52_enabled:
            self._recovery_floor = None
        if self._use_arrival or enable_v52_early_handback:
            # Both require the signed recovery ramp and the physical FIFO.
            enable_protective_handoff = True
        self._owner_epoch = 0
        self._recovery_envelope = None
        if enable_v52_shared_profile:
            enable_v5_hidden_physics = enable_v5_unified_initiation = True
            v5.update(enable_v5_hidden_physics=True, enable_v5_unified_initiation=True)
        self.enable_track_memory = enable_track_memory
        self.enable_v5_hidden_physics = enable_v5_hidden_physics
        self.enable_v5_locus_latch = enable_v5_locus_latch
        self.enable_v5_unified_initiation = enable_v5_unified_initiation
        self._v5_enabled = any(v5.values())
        self._track_memory: list[dict] = []
        self._measured_brake_decel: float | None = None
        self._measured_brake_gear: int | None = None
        self._v5_last_issued_gain: float | None = None
        self._locus_veto_latched = False
        self._v5_degraded_monitor_latched = False
        self._fallback_hidden_veto = False
        self._v5_extended_fallback = False
        self._locus_absent_ticks = 0
        self._last_occluder_gap: float | None = None
        enable_protective_handoff = enable_protective_handoff or enable_v5_locus_latch
        self.enable_owned_revision = enable_owned_revision
        self.enable_protective_handoff = enable_protective_handoff
        self.revision_yield_bank = revision_yield_bank
        self.revision_cost = float(revision_cost)
        self._use_v42_fifos = enable_owned_revision or enable_protective_handoff or enable_v5_hidden_physics
        predictive = predictive or self._use_v42_fifos
        if action_consistent and arm not in ("G6", "HEGEL_TREE"):
            raise ValueError("action_consistent is only valid for G6 and HEGEL_TREE")
        if wait_mode not in WAIT_MODES:
            raise ValueError("invalid wait_mode")
        if tree_json_path is not None and arm != "HEGEL_TREE":
            raise ValueError("tree_json_path requires HEGEL_TREE")
        if arm != "HEGEL_TREE" and (leaf_support_path is not None or leaf_support is not None
                                   or discover_prior_probe or allow_learned_residual):
            raise ValueError("tree authority options require HEGEL_TREE")
        if arm == "HEGEL_TREE" and prior_model_path is not None and not allow_learned_residual:
            raise ValueError("HEGEL_TREE disables learned linear residual by default; "
                             "set allow_learned_residual=True for explicit ablation")
        if leaf_support_path is not None:
            if leaf_support is not None:
                raise ValueError("supply only one of leaf_support_path and leaf_support")
            assert_no_forbidden_eval_path(leaf_support_path)
            leaf_support = decode_msg(Path(leaf_support_path).read_bytes())
        super().__init__("base" if arm == "B0" else "contingency", config)
        self.arm = arm
        self.policy = arm = _ALIASES.get(arm, arm)
        tree_arm = arm == "HEGEL_TREE"
        self.monitor_version = monitor_version
        self.lane_verifier_version = lane_verifier_version
        self.conditional_recovery = conditional_recovery
        self.action_consistent = tree_arm or action_consistent
        self.wait_mode = wait_mode
        self.rear_mode = "candidate_conditioned" if tree_arm or predictive or conditional_recovery else rear_mode
        self.clean_projection = tree_arm or clean_projection
        self.require_full_history = tree_arm or require_full_history or (predictive and arm == "B0_emg")
        self.tree = _TreePolicy(tree_json_path, library_version) if tree_json_path is not None else None
        if self.tree:
            self.tree.compiled.verify_identity()
        self.tree_sha256 = self.tree.compiled.tree_sha256 if self.tree else None
        self.library_version = self.tree.compiled.library_version if self.tree else library_version
        self.compiled_bytecode_digest = self.tree.compiled.compiled_bytecode_digest if self.tree else None
        self.authority_mode = "DISCOVER_PRIOR_PROBE" if discover_prior_probe else "CALIBRATED_GUARD"
        self._authority = {}
        self._leaf_guards = self._leaf_active_region = None
        if leaf_support is not None:
            self._authority = _leaf_authority(self.tree.compiled if self.tree else None, leaf_support)
            if self.authority_mode == "CALIBRATED_GUARD":
                from .tree_guard import load_leaf_guards
                self._leaf_guards = load_leaf_guards(self.tree.compiled, leaf_support)
        self.leaf_support_digest = canonical_digest(leaf_support) if leaf_support is not None else None
        self.grid = {"v1": GRID, "v2": GRID_V2, "v3": GRID_V3}[self.library_version]
        self.common_monitor = (predictive or self.action_consistent or self.rear_mode == "candidate_conditioned"
                               or self.clean_projection or self.require_full_history
                               or self.library_version in ("v2", "v3") or arm == "B0_emg")
        self.follower_tail = follower_tail
        self.thresholds = (thresholds if isinstance(thresholds, TriggerThresholds)
                           else TriggerThresholds(**(thresholds or {})))
        if prior_model_path is not None:
            assert_no_forbidden_eval_path(prior_model_path)
        use_model = arm in _UNGUARDED_G6 + ("G1", "G4", "G6", "Bforward", "HEGEL_TREE")
        self.model = _ResidualPrior(prior_model_path) if use_model and prior_model_path else None
        self.prior_sha256 = self.model.file_sha256 if self.model else None
        self.guard = _guard(guard_config) if arm in _GUARDED else None
        settings = dict(
            arm=self.arm, config=asdict(config), thresholds=asdict(self.thresholds),
            guard=asdict(self.guard) if self.guard else None, follower_tail=follower_tail,
            prior_sha256=self.prior_sha256)
        if self.common_monitor:
            settings.update(monitor_version=monitor_version, conditional_recovery=conditional_recovery,
                            action_consistent=self.action_consistent, rear_mode=self.rear_mode,
                            clean_projection=self.clean_projection,
                            require_full_history=self.require_full_history,
                            library_version=self.library_version, tree_sha256=self.tree_sha256,
                            tree_file_sha256=self.tree.file_sha256 if self.tree else None)
        if tree_arm:
            settings.update(self.authority_settings(), allow_learned_residual=allow_learned_residual)
        # Preserve the frozen settings digest for the original full-bank rule.
        if wait_mode != "full_wait":
            settings["wait_mode"] = wait_mode
        if lane_verifier_version != "legacy":
            settings["lane_verifier_version"] = lane_verifier_version
        if enable_owned_revision or enable_protective_handoff:
            settings.update(enable_owned_revision=enable_owned_revision,
                            enable_protective_handoff=enable_protective_handoff)
            if enable_owned_revision:
                settings["revision_cost"] = self.revision_cost
        if revision_yield_bank:
            settings["revision_yield_bank"] = True
        settings.update({key: True for key, enabled in v5.items() if enabled})
        self.settings = settings
        self.settings_digest = canonical_digest(settings)
        self.active_region = self.previous = self.preparation = None
        self._recovery_side = 0.
        self._recovery_mode = None
        self._handoff_rearm_required = False
        self._front_history = []
        self._queued_accels = deque(maxlen=max(1, round(config.ego_delay_s / DT)))
        if self._use_v42_fifos:
            # Worker reset constructs a new executor. Even a zero-delay
            # actuator needs the last issue for the next revision tick.
            self._v42_last_issued_accel = None
            slots = math.ceil(config.ego_delay_s / DT)
            self._v42_pending_accels = deque(maxlen=slots)
            self._v42_applied_accels = deque(maxlen=slots)
            if self.enable_v5_hidden_physics:
                self._v5_brake_window = deque(maxlen=slots + 1)
            if self.enable_v52_shared_profile:
                self._v52_brake_samples = deque(maxlen=4)
        max_delay = config.follower_delay_s + (.3 if follower_tail or predictive or conditional_recovery else 0.)
        self._rear_history = deque(maxlen=round(max_delay / DT))
        self._prior_rear_history = ()
        self.owner_leaf = None
        self._clear_telemetry()
        self._record_step_timing = False
        self._step_timing = self.last_step_timing = None
        self.enable_v42_telemetry(False)

    # Only episode data crosses a checkpoint. In particular the compiled tree,
    # its modules and the training support stay bound to the reset settings.
    _EPISODE_FIELDS = (
        "_obligations", "_recovery_certificate",
        "_arrival_state", "_arrival_release", "_recovery_floor", "machine", "previous", "last_applied",
        "active_region", "_leaf_active_region",
        "preparation", "_owner_epoch", "owner_leaf", "_recovery_envelope", "_recovery_side",
        "_recovery_mode", "_handoff_rearm_required", "_front_history", "_rear_history",
        "_prior_rear_history", "_track_memory", "_measured_brake_decel", "_measured_brake_gear",
        "_queued_accels", "_v42_pending_accels", "_v42_applied_accels", "_v42_last_issued_accel",
        "_v5_brake_window", "_v52_brake_samples", "_v5_last_issued_gain",
        "_locus_veto_latched", "_locus_absent_ticks",
        "_last_occluder_gap", "_v5_degraded_monitor_latched", "_fallback_hidden_veto",
        "_v5_extended_fallback", "front_prior_score", "rear_feasible", "rear_min_gap_m",
    )

    def snapshot_state(self):
        """Independent in-memory checkpoint, including pending and applied FIFO samples."""
        return deepcopy(dict(settings_digest=self.settings_digest,
                             enable_v52_shared_profile=self.enable_v52_shared_profile,
                             **{key: True for key in _R8_SWITCHES if getattr(self, key)},
                             episode={k: getattr(self, k) for k in self._EPISODE_FIELDS if hasattr(self, k)},
                             ownership=self.tree.ownership if self.tree else None))

    def restore_state(self, snapshot):
        """Restore an episode only into an identically configured executor."""
        if (snapshot["settings_digest"] != self.settings_digest
                or snapshot["enable_v52_shared_profile"] is not self.enable_v52_shared_profile
                or any(snapshot.get(key, False) is not getattr(self, key) for key in _R8_SWITCHES)
                or set(snapshot["episode"]) != {k for k in self._EPISODE_FIELDS if hasattr(self, k)}
                or (snapshot["ownership"] is None) != (self.tree is None)):
            raise ValueError("incompatible executor snapshot")
        state = deepcopy(snapshot)
        self._clear_telemetry()
        self.__dict__.update(state["episode"])
        if self.tree:
            self.tree.ownership = state["ownership"]

    def enable_v42_telemetry(self, enabled: bool = True) -> None:
        """Local diagnostics only, independent of settings, receipts and replay."""
        self._record_v42 = enabled
        self.last_v42_telemetry = None

    def enable_step_timing(self, enabled: bool = True) -> None:
        """Expose the last complete tick locally, outside policy settings and receipts."""
        self._record_step_timing = enabled
        self.last_step_timing = None

    def advance(self, applied_control: Command) -> None:
        super().advance(applied_control)
        # The driver may be reporting a command issued several ticks ago.
        accel = _command_accel(applied_control, self.config)
        self._queued_accels.append(accel)
        if self._use_v42_fifos:
            self._v42_applied_accels.append(accel)
        if self.enable_v5_hidden_physics:
            self._v5_brake_window.append(accel)
        if self.enable_v52_shared_profile and applied_control.gear != self._measured_brake_gear:
            self._v52_brake_samples.clear()
        if self.enable_v52_shared_profile and self._measured_weak():
            # Gear feedback can expose a weaker measurement made before the grant.
            self._latch_brake_decel(self._front_stop_decel())

    def _update_track_memory(self, obs, dt):
        """Match live tracks one-to-one, returning only short-lived monitor predictions."""
        if not 0. < dt <= 2. * DT:
            self._track_memory.clear()
        speed = obs.ego["speed_mps"]
        ego_dy = (obs.ego["lateral_offset_m"] - self.previous.ego["lateral_offset_m"]
                  if self.previous is not None else 0.)
        unmatched = [
            dict(e, raw_gap_m=e["raw_gap_m"] - (speed - e["vx"]) * dt,
                 lateral_m=e["lateral_m"] + e["vy"] * dt - ego_dy, age_ticks=e["age_ticks"] + 1)
            for e in self._track_memory
        ]
        live = []
        for track in obs.visible_front_tracks:
            kind = track.get("kind", "vehicle")
            if kind == "occluder":
                continue
            gap, y, v = track["gap_m"], track.get("lateral_m", 0.), track["speed_mps"]
            eligible = ((math.hypot(e["raw_gap_m"] - gap, e["lateral_m"] - y), i)
                        for i, e in enumerate(unmatched) if e["kind"] == kind
                        and abs(e["raw_gap_m"] - gap) <= 2.5 + dt * (speed + v)
                        and abs(e["lateral_m"] - y) <= 1. + dt * v)
            match = min(eligible, default=None)
            if match is not None:
                unmatched.pop(match[1])
            vy = _lateral_velocity(track, obs, self.previous)
            live.append(dict(kind=kind, age_ticks=0, raw_gap_m=gap, last_seen_gap_m=gap,
                             lateral_m=y, speed_mps=v, vy=vy, vx=math.sqrt(max(0., v**2 - vy**2))))
        ghosts = []
        for e in unmatched:
            y = e["lateral_m"]
            if (1 <= e["age_ticks"] <= 8 and e["last_seen_gap_m"] <= 16. and e["raw_gap_m"] >= -1.
                    and (abs(y) <= 2.8 or (y * e["vy"] < -.2 and abs(y) <= 3.8))):
                live.append(e)
                ghosts.append(dict(kind=e["kind"], gap_m=max(0., e["raw_gap_m"]), lateral_m=y,
                                   speed_mps=e["speed_mps"], v_y=e["vy"]))
        self._track_memory = live
        return tuple(ghosts)

    def _update_brake_decel(self, obs, dt):
        previous, applied = self.previous, self.last_applied
        pedal, sustained = (.45, .42) if self.enable_v52_shared_profile else (.90, .85)
        # The measured speed change starts one tick before the current delay window.
        window = self._v5_brake_window
        if (previous is None or not 0. < dt <= 1.5 * DT or not _fresh(obs, "speed")
                or not _fresh(previous, "speed") or applied.brake < pedal or applied.throttle > .01
                or previous.ego["speed_mps"] < 6.5
                or (self.enable_v52_shared_profile and (dt != DT or obs.ego["speed_mps"] < 6.5))
                or len(window) < window.maxlen or not all(a <= -sustained * self.config.ego_brake_mps2 for a in window)):
            if self.enable_v52_shared_profile:
                self._v52_brake_samples.clear()
            return
        dv = obs.ego["speed_mps"] - previous.ego["speed_mps"]
        dv_dt = dv / dt
        if self.enable_v52_shared_profile or dv_dt <= -.5:
            floor = 3.2 if self.enable_v52_shared_profile else 3.5
            if self.enable_v52_shared_profile:
                # Integrate up to two 10 Hz physics cycles. The first eligible
                # interval still gives immediate evidence, even at zero response.
                samples = self._v52_brake_samples
                samples.append((dt, dv, applied.brake))
                response = -sum(d for _, d, _ in samples) / sum(t * b for t, _, b in samples)
                if len(samples) > 2:
                    # If both halves of the latest cycle disprove the certified
                    # gain, older strong braking must not mask a sustained loss.
                    best = max(-d / (t * b) for t, d, b in (samples[-2], samples[-1]))
                    if best < _V52_GEAR_ZERO_BRAKE_MPS2:
                        response = min(response, best)
            else:
                response = -dv_dt / applied.brake
            estimate = min(self.config.ego_brake_mps2, max(floor, response))
            prior = self._measured_brake_decel
            if self._measured_brake_gear is not None and applied.gear != self._measured_brake_gear:
                prior = None
            # Accept weaker evidence immediately. Only recovery is smoothed.
            if self.enable_v52_shared_profile and prior is not None and estimate < prior:
                prior = None
            self._measured_brake_decel = estimate if prior is None else .5 * prior + .5 * estimate
            self._measured_brake_gear = applied.gear
            if self.enable_v52_shared_profile:
                gain = self._front_stop_decel() if self._measured_weak() else self.config.ego_brake_mps2
                self._latch_brake_decel(gain, fresh=True)

    def _measured_weak(self):
        return (self._measured_brake_decel is not None and self._measured_brake_decel < 4.8
                and (self._measured_brake_gear is None or self.last_applied.gear == self._measured_brake_gear))

    def _latch_brake_decel(self, gain, *, fresh=False):
        """Only a fresh measured response can relax evidence within the active epoch."""
        prep = self.preparation
        envelope = prep.execution_envelope if prep else self._recovery_envelope
        if envelope is None or gain is None:
            return
        evidence = min(gain, envelope.brake_lower_mps2 if fresh else envelope.available_brake_mps2)
        if evidence != envelope.available_brake_mps2 or (
                self._measured_weak() and envelope.evidenced_brake_mps2 is None):
            if evidence == envelope.brake_upper_mps2:
                evidence = None
            updated = replace(envelope, evidenced_brake_mps2=evidence)
            if prep is not None:
                self.preparation = replace(prep, execution_envelope=updated)
            else:
                self._recovery_envelope = updated

    def _front_stop_decel(self) -> float | None:
        if not self.enable_v5_hidden_physics:
            return None
        gear_zero = self.last_applied.gear == 0
        measured = self._measured_brake_decel
        if self._measured_brake_gear is not None and self.last_applied.gear != self._measured_brake_gear:
            measured = None
        degraded = measured is not None and measured < 4.8
        if not gear_zero and not degraded:
            return None
        b = self.config.ego_brake_mps2
        if gear_zero:
            b = min(b, _V52_GEAR_ZERO_BRAKE_MPS2 if self.enable_v52_shared_profile else 3.8)
        floor = 3.2 if self.enable_v52_shared_profile else 3.5
        return min(b, max(floor, measured)) if degraded else b

    def _v5_fallback_mode(self) -> bool:
        """True when degraded hidden-crossing physics is scoped to extended-yield fallback."""
        return (self.enable_v5_hidden_physics
                and self.enable_v5_unified_initiation
                and self.enable_owned_revision)

    def _with_envelope(self, prep, brake_gain, authority_mode):
        """Stage authority without mutating the owner, its clock or its revision count."""
        previous = prep.execution_envelope
        upper = self.config.ego_brake_mps2
        lower = min(brake_gain or upper, previous.available_brake_mps2 if previous else upper)
        q, rev = prep.contract, prep.revision
        jerk = KinematicEnvelope().j_max
        owned = (previous.owned_profile if previous else BrakingProfile(
            q.delta_v, q.duration_fraction * _HORIZON, preventive_brake_capacity(lower, prep.a0, upper), upper, jerk))
        residual = rev.revision_profile if rev else None
        active = residual or owned
        if active.completion_duration > active.duration:
            splice = (rev.start_ns - prep.start_ns) / 1.e9 if residual else 0.
            prep = replace(prep, handback_s=max(prep.handback_s, splice + active.completion_duration))
        evidence = previous.evidenced_brake_mps2 if previous else None
        if self._measured_weak():
            evidence = min(lower, self._front_stop_decel())
        envelope = ExecutionEnvelope(
            previous.owner_epoch if previous else self._owner_epoch + 1, prep.start_ns, prep.handback_s,
            active.mode, q.delta_v + (rev.delta_v if rev else 0.),
            lower, upper, jerk, authority_mode, owned, residual,
            min(lower, evidence) if evidence is not None else None)
        return replace(prep, execution_envelope=envelope)

    def _owned_front_stop_decel(self, prep) -> float | None:
        """A transient gear change cannot relax a committed braking bound."""
        if self.enable_v52_shared_profile:
            gain = self._front_stop_decel()
            envelope = prep.execution_envelope if prep is not None else self._recovery_envelope
            if prep is not None:
                total_dv = prep.contract.delta_v + (prep.revision.delta_v if prep.revision else 0.)
                degraded = total_dv > 3. or (envelope is not None and (
                    envelope.authority_mode in ("extended_fallback", "degraded_escalated")
                    or envelope.evidenced_brake_mps2 is not None))
            else:
                degraded = ((envelope is not None and envelope.available_brake_mps2 < envelope.brake_upper_mps2)
                            or (self._v5_degraded_monitor_latched and gain is not None))
            if not (degraded or self._measured_weak()):
                return None
            if envelope is not None:
                return min(gain or envelope.brake_upper_mps2, envelope.available_brake_mps2)
            return gain
        if not self.enable_v5_hidden_physics:
            return None
        if self._v5_fallback_mode() and (prep is None or prep.contract.delta_v <= 3.):
            return None
        return self._front_stop_decel()

    def _stop_threshold(self, gain):
        if self.enable_v52_shared_profile and gain is not None and gain < self.config.ego_brake_mps2:
            return V52_LOW_SPEED_BRAKE_THRESHOLD_MPS
        return 0.

    def _front_stop_options(self, gain):
        options = dict(front_stop_decel=gain)
        threshold = self._stop_threshold(gain)
        if threshold:
            options["low_speed_brake_threshold_mps"] = threshold
        return options

    def _update_arrival_locus(self, obs):
        ego = _ego_envelope(obs.ego, self.config, "actual_v1")
        self._arrival_state = self._arrival_state.advance(obs, ego, age_containment=self._r8_enabled)
        if self._r8_enabled:
            self._advance_obligations(obs)

    def _advance_obligations(self, obs):
        """Associate evidence before routing. A detection alone creates no duty to brake."""
        now = obs.decision_ns
        arrival = self._arrival_state
        self._r8["front_measurement_age_bound_s"] = arrival.measurement_age_bound_s
        for box in arrival.loci:
            uid = box.locus_uid
            if uid not in self._obligations or (
                    self._obligations[uid].retirement_reason == "informative_negative"
                    and not box.occlusion_cleared):
                self._obligations[uid] = _Obligation(uid)
        for uid, reason in arrival.retirements:
            old = self._obligations[uid]
            if old.retired_ns is None:
                self._obligations[uid] = replace(old, state="CLEARED", retired_ns=now, retirement_reason=reason)
        if self.preparation and self.machine.phase in (ManeuverPhase.PREPARING, ManeuverPhase.COMMITTED):
            self._bind_obligations(obs, self.machine.phase, self.preparation)

    def _bind_obligations(self, obs, phase, prep, *, transfer=False):
        """Only a grant binds a locus. Keep its weakest evidenced brake through handoff."""
        owned = phase in (ManeuverPhase.PREPARING, ManeuverPhase.COMMITTED)
        now = obs.decision_ns
        gain = self._owned_front_stop_decel(prep) or self.config.ego_brake_mps2
        for box in self._arrival_state.loci:
            uid = box.locus_uid
            old = self._obligations[uid]
            if box.occlusion_cleared:
                continue
            if old.retirement_reason == "verified_transfer" and not owned:
                continue
            if owned:
                state = ("CAPPED_RECOVERY" if self._recovery_certificate else
                         "REVISION" if self.revision_applied else
                         "INITIATION" if prep.start_ns == now else "OWNED")
                old = replace(old, state=state, owner_epoch=self._owner_epoch, retired_ns=None,
                              retirement_reason=None, created_ns=old.created_ns if old.active else now)
            elif old.active:
                # A preview transfers to a separately verified handback. Its
                # successor must still cover the same sweeps at arbitration.
                old = (replace(old, state="CLEARED", retired_ns=now, retirement_reason="verified_transfer")
                       if transfer else replace(old, state="BASE_WITH_OBLIGATION"))
            if old.active or old.retirement_reason == "verified_transfer":
                deadline = old.guard_deadline_ns
                if self._recovery_certificate:
                    deadline = self._recovery_certificate.guard_deadline_ns
                self._obligations[uid] = replace(old, brake_gain=min(old.brake_gain or gain, gain),
                                                 guard_deadline_ns=deadline)

    def _monitored_loci(self):
        return tuple(b for b in self._arrival_state.loci if not b.occlusion_cleared and (
            self._obligations[b.locus_uid].active or
            self._obligations[b.locus_uid].retirement_reason == "verified_transfer"))

    def _record_obligations(self, obs, selected, state):
        cert = self._recovery_certificate
        if cert:
            applied = cert.observation_ns == obs.decision_ns and selected == cert.command_prefix[0]
            self._r8["recovery_applied"] = applied
            if not applied:
                self._r8["recovery_rejection_reason"] = "arbitration"
                self._recovery_certificate = None
        covered = self._monitored_loci()
        if self.monitor_record and self.monitor_record["unresolved_conflict"]:
            self._r8["unresolved_conflict"] = True
        if self._r8["unresolved_conflict"]:
            for box in covered:
                duty = self._obligations[box.locus_uid]
                if self._unresolved_loci and duty.locus_uid not in self._unresolved_loci:
                    continue
                self._obligations[box.locus_uid] = replace(
                    duty, state="UNRESOLVED", retired_ns=None, retirement_reason=None)
        loci = covered or self._arrival_state.loci
        if loci:
            duty = self._obligations[min(loci, key=lambda b: (
                b.locus_uid not in self._unresolved_loci, b.s_near)).locus_uid]
        else:
            duty = next((d for d in self._obligations.values() if d.retired_ns == obs.decision_ns), None)
        if duty:
            self._r8.update(locus_uid=duty.locus_uid, owner_epoch=duty.owner_epoch, obligation_state=duty.state,
                            obligation_created_ns=duty.created_ns, obligation_retired_ns=duty.retired_ns,
                            retirement_reason=duty.retirement_reason, guard_deadline_ns=duty.guard_deadline_ns)
        state["obligations"] = [asdict(d) for d in self._obligations.values()]
        state["recovery_certificate"] = asdict(self._recovery_certificate) if self._recovery_certificate else None

    def _hidden_sweeps(self):
        return self._arrival_state.hidden_sweeps() if self._use_arrival else ()

    def _arrival_options(self, gain):
        sweeps = self._hidden_sweeps()
        return dict(hidden_sweeps=sweeps, allow_hidden_rolling=gain is None and not self._r8_enabled) if sweeps else {}

    def _protection_scene(self, obs, scene, arrival=None):
        """Retain physical occupancy separately from the live feature and guard channels."""
        if not self._use_arrival:
            return scene
        arrival = arrival or self._arrival_state
        if not arrival.loci:
            return scene
        solids = arrival.solids
        if scene is not None:
            scene = replace(scene, extra_solids=scene.extra_solids + tuple(s for s in solids if s not in scene.solids))
            if scene.occluder is None or any(not box.occlusion_cleared for box in arrival.loci):
                return scene
            # A censored detection can outlast the shadow. Keep the parked
            # box itself as the primary obstacle, without a virtual crosser.
            box = scene.occluder
            return replace(scene, obstacle=CorridorObstacle(box.s_lo, box.s_hi, box.y_lo, box.y_hi),
                           occluder=None, extra_solids=scene.solids)
        sweeps = arrival.hidden_sweeps()
        if not solids and not sweeps:
            return None
        ego = _ego_envelope(obs.ego, self.config, "actual_v1", side_blocked=bool(obs.visible_side_tracks))
        rear, others = _scene_rears(obs, self.config, self.rear_mode, self.follower_tail)
        if rear is not None:
            rear = replace(rear, prior_history=self._prior_rear_history)
        if sweeps:
            return SceneGeometry(ego, sweeps[0], rear, solids[0] if solids else None, _HORIZON, others, solids[1:])
        box = solids[0]
        obstacle = CorridorObstacle(box.s_lo, box.s_hi, box.y_lo, box.y_hi)
        return SceneGeometry(ego, obstacle, rear, None, _HORIZON, others, solids)

    def _observe_locus(self, obs):
        _, van = _front(obs)
        if self._use_arrival and self._arrival_state.loci:
            self._locus_absent_ticks = 0
            if van is not None:
                self._last_occluder_gap = van["gap_m"]
            return
        if van is None:
            self._locus_absent_ticks += 1
            if self._locus_absent_ticks >= 4:
                self._locus_veto_latched = False
                self._v5_degraded_monitor_latched = False
                self._last_occluder_gap = None
        else:
            if self._last_occluder_gap is not None and van["gap_m"] > self._last_occluder_gap + 10.:
                self._locus_veto_latched = False
                self._v5_degraded_monitor_latched = False
            self._locus_absent_ticks = 0
            self._last_occluder_gap = van["gap_m"]

    def _v42_delay_slots(self, obs, *, brake_scale=1.):
        """Align offers and feedback at the newest tick, including a fractional oldest slot."""
        applied, pending = reversed(self._v42_applied_accels), reversed(self._v42_pending_accels)
        if brake_scale < 1.:
            # Scale commands before padding: measured acceleration is already physical.
            applied = (_weak_accel(a, brake_scale) for a in applied)
            pending = (_weak_accel(a, brake_scale) for a in pending)
        slots = tuple(zip_longest(applied, pending, fillvalue=obs.ego["accel_mps2"]))
        return slots[::-1]

    def _v42_delay_bounds(self, obs):
        observed = obs.ego["accel_mps2"]
        slots = self._v42_delay_slots(obs)
        fast = tuple(max(observed, a, b) for a, b in slots)
        slow = tuple(min(observed, a, b) for a, b in slots)
        return fast, slow

    def _front_delay_schedule(self, obs, fast, scale):
        if scale < 1.:
            # Rebuild from nominal commands. The measured acceleration in fast is already physical.
            observed = obs.ego["accel_mps2"]
            fast = tuple(max(observed, a, b) for a, b in self._v42_delay_slots(obs, brake_scale=scale))
        return _delay_schedule(obs, self.config.ego_delay_s, fast)

    def _v42_rear_fifos(self):
        # Offers are in flight. Feedback can represent those same offers
        # or older deliveries. Preserve the legacy replay as well as its
        # full fractional history when the legacy queue rounded down.
        fifos = [self._v42_pending_accels]
        for feedback in (self._queued_accels, self._v42_applied_accels):
            if feedback not in fifos:
                fifos.append(feedback)
        return fifos

    def _queued_braking_dv(self, obs, *, brake_gain=_UNSET):
        """Reserve the stronger brake in each FIFO slot without borrowing future throttle."""
        if self.enable_v52_shared_profile:
            # Queue entries are already expressed at the upper gain. Only
            # the front STOP check may count on the weaker braking response.
            brake_gain = self.config.ego_brake_mps2
        elif brake_gain is _UNSET:
            brake_gain = self._front_stop_decel()
        scale = brake_gain / self.config.ego_brake_mps2 if brake_gain is not None else 1.
        queued = tuple(min(a, b) for a, b in self._v42_delay_slots(obs, brake_scale=scale))
        schedule = _fifo_delay_schedule(obs, self.config.ego_delay_s, queued)
        return sum(duration * min(0., accel) for duration, accel in schedule)

    def authority_settings(self):
        if self.arm != "HEGEL_TREE":
            return {}
        settings = dict(authority_mode=self.authority_mode, compiled_bytecode_digest=self.compiled_bytecode_digest,
                        leaf_support_digest=self.leaf_support_digest)
        settings.update({key: True for key in _V52_SWITCHES if getattr(self, key)})
        return settings

    def bind_policy_seal(self, policy: PolicySeal) -> PolicySeal:
        """Bind the deployed worker settings to its arbitration or tree authority."""
        if self.arm == "B0":
            return policy
        if self.arm != "HEGEL_TREE":
            return bind_comparator_policy_seal(policy, self.settings_digest)
        return TreeAuthority(self.settings_digest, **self.authority_settings()).bind_policy_seal(policy)

    def _clear_telemetry(self):
        if self._r8_enabled:
            self._unresolved_loci = set()
            self._r8 = dict(
                locus_uid=None, owner_epoch=self._owner_epoch, obligation_state="BASE_UNCOMMITTED",
                obligation_created_ns=None, obligation_retired_ns=None, retirement_reason=None,
                front_measurement_age_bound_s=None, guard_deadline_ns=None,
                binding_crossing_speed_mps=None, binding_crossing_window=None, binding_fifo_uid=None,
                margin_held_m=None, margin_pulse_stop_m=None, margin_certified_suffix_m=None,
                margin_rear_strong_brake_m=None, candidate_count=0, feasible_candidate_count=0,
                recovery_selected=False, recovery_applied=False, recovery_rejection_reason=None,
                unresolved_conflict=False)
        self.revision_applied = False
        self._legacy_stop_fallback = False
        self.protective_handoff_mode = self._revision_decision = self._physical_checks = None
        self._active_thresholds = self.thresholds
        self.trigger_activate = False
        self.vop_d = self.vop_b0 = self.raw_shrinkage = 0.
        self.selected_contract_id = None
        self.trigger_reason = "no_locus"
        self.trigger_status = "PASS"
        self.node_path = self.route_status = self.mask = None
        self.leaf_uid = self.authority_path = self.leaf_support_state = None
        self.history_ready = self.emergency_active = False
        self.monitor_record = self.continuation_mode = self.physically_feasible = None
        self.history_valid_count = 0
        self.j_base = self.j_imm = self.j_000 = self.j_025 = self.j_050 = self.w_wait_full = None
        self.library_complete = self._wait_decision = None
        self.hard_stop_rear_gap_m = self.rear_margin_m = None
        self._immediate = {}
        self._front_raw = {}
        self._bound = False
        self._sign = 0
        self.snapshot = {}
        self.parity = (dict(false_safe=[], false_unsafe=[], parity_unresolved=[], parity_checked=0)
                       if self.arm == "Bforward" else {})

    def _rear_gap(self, obs):
        c = self.config
        ego = (obs.ego["speed_mps"], c.ego_brake_mps2, c.ego_delay_s)
        variants = ((c.follower_brake_mps2, c.follower_delay_s),) + _tail(c, self.follower_tail)
        return min((minimum_rear_gap(t["gap_m"], ego, (t["speed_mps"], b, delay))[0]
                    for t in obs.visible_rear_tracks for b, delay in variants), default=None)

    def _record_rear(self, obs, scene):
        """Bind only consecutive 20 Hz samples of an unambiguous rear track."""
        previous_ns = self.previous.decision_ns if self.previous else None
        self._prior_rear_history = _record_rear_sample(self._rear_history, obs, previous_ns)
        if scene is not None and scene.rear is not None:
            scene = replace(scene, rear=replace(scene.rear, prior_history=self._prior_rear_history))
        return scene

    def telemetry(self, *, causal_state=False):
        tree = (dict(leaf_uid=self.leaf_uid, authority_path=self.authority_path,
                     leaf_support_state=self.leaf_support_state, **self.authority_settings())
                if self.arm == "HEGEL_TREE" else {})
        # Replay compares the default policy's offer digest byte for byte.
        # Publish its added diagnostics without changing its causal state.
        if tree and (not causal_state or self.wait_mode != "full_wait"):
            tree.update(wait_mode=self.wait_mode, library_complete=self.library_complete)
            for key in ("j_imm_full", "full_wait_utility", "masked_wait_utility", "executable_wait_utility",
                        "phantom_wait_gap", "best_wait_policy_id", "best_wait_contract_id",
                        "best_wait_delay_s", "best_wait_utility", "best_wait_allowed_by_leaf",
                        "best_immediate_masked_id", "best_immediate_masked_utility"):
                tree[key] = getattr(self._wait_decision, key, None)
        if self.enable_owned_revision or self.enable_protective_handoff:
            tree.update(revision_count=self.tree.ownership.revision_count if self.tree else 0,
                        revision_applied=self.revision_applied, protective_handoff_mode=self.protective_handoff_mode)
        if self._r8_enabled and not causal_state:
            tree["r8"] = self._r8.copy()
        return dict(tree_sha256=self.tree_sha256, node_path=self.node_path, owner_leaf=self.owner_leaf,
                    **tree,
                    route_status=self.route_status, mask=self.mask, trigger_status=self.trigger_status,
                    history_ready=self.history_ready, history_valid_count=self.history_valid_count, bound=self._bound,
                    hard_stop_rear_gap_m=self.hard_stop_rear_gap_m, rear_margin_m=self.rear_margin_m,
                    j_base=self.j_base, j_imm=self.j_imm, j_000=self.j_000, j_025=self.j_025, j_050=self.j_050,
                    w_wait_full=self.w_wait_full, emergency_active=self.emergency_active,
                    monitor_record=self.monitor_record, physically_feasible=self.physically_feasible,
                    continuation_mode=self.continuation_mode)

    def _record_front(self, obs):
        """Count exact sensor epochs. A real empty frame counts, a held frame does not."""
        history = self._front_history
        if not self.require_full_history or _fresh(obs, "front"):
            history.append((obs.decision_ns, {
                "visible_front_tracks": [dict(t) for t in obs.visible_front_tracks],
                "front_cues": [dict(c) for c in obs.front_cues],
            }))
        while history and history[0][0] < obs.decision_ns - 2_000_000_000:
            history.pop(0)
        slots = dict(history)
        times = [obs.decision_ns - j * 100_000_000 for j in range(15, -1, -1)]
        self.history_valid_count = sum(t in slots for t in times)
        self.history_ready = self.history_valid_count == 16
        if self.arm == "HEGEL_TREE":
            empty = dict(visible_front_tracks=[], front_cues=[])
            frames = track_s_history_to_frames([slots.get(t, empty) for t in times], clean_projection=True)
            tensor, self._front_raw, self._sign, source = bind_front_history(
                frames, obs.visible_front_tracks, history_valid_count=self.history_valid_count)
            visible, van = _front(obs)
            self._bound = source is not None and source is (visible or van)
            return tensor
        return None

    def _prior(self, features, tensor):
        if self.require_full_history and not self.history_ready:
            return features["urgency"]
        if self.policy == "Bsim":
            return _sim_prior(features)
        if self.policy == "Bretrieval":
            return _retrieval_prior(features)
        if self.model:
            return self.model.score(features, self._front_history, clean_projection=self.clean_projection,
                                    tensor=tensor)
        return features["b3_score"]

    def _heuristic(self, obs, features):
        cue = bool(features["occluder"] or any(c["kind"] == "occluder" for c in obs.front_cues))
        adjacent = any(abs(t.get("lateral_m", 0.)) > 2. for t in obs.visible_front_tracks)
        if self.arm == "B2":
            active = cue or adjacent or bool(obs.visible_side_tracks or obs.front_cues)
        elif self.policy == "B3":
            active = self.front_prior_score >= self.thresholds.gamma_threat
        else:
            active = cue and (features["gap_m"] <= 30. or bool(obs.front_cues))
        self.trigger_activate = active
        self.trigger_reason = "heuristic" if active else "threshold_missed"
        if active:
            delta = {"B1": 1., "B1+": 1., "B2": 3., "B3": 2.}[self.policy]
            return PreventiveContract(self.policy, delta, 0., .6)
        return None

    def _v3_features(self, obs, scene, library):
        """Physical margins for the same fresh front locus used by the verifier."""
        visible, van = _front(obs)
        speed = obs.ego["speed_mps"]
        margin = ((visible or van)["gap_m"] - speed * self.config.ego_delay_s
                  - speed ** 2 / (2. * self.config.ego_brake_mps2))
        values = {"stop_margin_m": margin}
        if not _fresh(obs, "rear"):
            return values
        if scene.rear and library is not None:
            # Evaluations retain side-blocked policies even after pool filtering.
            rear = max((r.rear_margin for r in self._immediate.values()
                        if r.delay_s == 0. and r.contract_id in _FULL_FIRM_IDS
                        and r.status == Feasibility.FEASIBLE and r.policy_id in library.pools[0.]
                        and math.isfinite(r.rear_margin)), default=None)
            if rear is not None:
                values["full_rear_margin_m"] = rear
        if library is not None and _fresh(obs, "lidar"):
            loss = _option_loss_500(library)
            if loss is not None:
                values["opt_loss_500"] = loss
        return values

    @_timed_step_phase("tree_route_ms")
    def _route(self, obs, scene, vop500, library=None):
        """All predicates refer to the common channel, before any leaf restriction."""
        if self.tree is None:
            # No configured tree is the empty PASS root, including before
            # the optional compiler package has been installed.
            self.node_path, self.mask, self.route_status = "", 0, "PASS"
            return self.thresholds
        raw = self._front_raw.copy()
        if self.model and self.history_ready:
            raw["priority_bp"] = self.front_prior_score
        if scene and _fresh(obs, "speed") and _fresh(obs, "front"):
            for key, shift in (("left_clear", -.4), ("right_clear", .4)):
                clear = _swept_clear(obs, scene.ego, shift)
                if clear is not None:
                    raw[key] = clear
            ref = self._immediate.get("dv1/y0/full")
            if (scene.rear and _fresh(obs, "rear") and ref and math.isfinite(ref.rear_margin)
                    and ref.status != Feasibility.SEARCH_UNRESOLVED):
                raw["rear_ref_mm"] = ref.rear_margin
            if vop500 is not None and _fresh(obs, "rear") and _fresh(obs, "lidar"):
                raw["vop500_bp"] = vop500
            if self.library_version == "v3":
                raw.update(self._v3_features(obs, scene, library))
        runtime = self.tree.runtime
        self.snapshot = (runtime.quantize_snapshot(raw, library_version="v3")
                         if self.library_version == "v3" else runtime.quantize_snapshot(raw))
        route = runtime.route(self.tree.compiled, self.snapshot, self._sign)
        if self._leaf_guards is not None:
            from .tree_guard import assess_leaf_guard
            route, self.leaf_support_state, self._leaf_active_region = assess_leaf_guard(
                self._leaf_guards, route, self.snapshot, self._leaf_active_region)
        self.node_path, self.mask, self.route_status = route.path, route.mask, route.status
        if route.status != "UNKNOWN":
            self.leaf_uid = canonical_leaf_uid(self.tree_sha256, route.path)
        if route.status != "REQUEST":
            return self.thresholds
        self.authority_path = route.path
        gamma_b, gamma_d = route.gamma_b_bp, route.gamma_d_bp
        if self.authority_mode == "CALIBRATED_GUARD":
            self.authority_path, masks = self._authority.get(route.path, (None, None))
            if masks is not None:
                # Never give an unsupported child's mask or thresholds to its parent.
                self.mask, gamma_b, gamma_d = masks[self._sign + 1], masks[3], masks[4]
            if self.authority_path is None or not self.mask:
                self.mask, self.route_status = 0, "UNSUPPORTED_LEAF_PASS"
                return self.thresholds
        return replace(self.thresholds, gamma_b=max(self.thresholds.gamma_b, gamma_b / 10_000),
                       gamma_d=max(self.thresholds.gamma_d, gamma_d / 10_000))

    def _decision_scene(self, obs, previous, *, owned):
        """Use measured geometry for V4.2 ownership in both execution and diagnostic replay."""
        geometry = self.lane_verifier_version
        if owned and (self.enable_owned_revision or self.enable_protective_handoff) and _has_lane_geometry(obs.ego):
            geometry = "actual_v1"
        return observation_to_scene_geometry(obs, self.config, follower_tail=self.follower_tail,
                                             previous=previous, rear_mode=self.rear_mode,
                                             lane_verifier_version=geometry)

    def _library_physics(self, front_stop_decel=_UNSET, *, routing=False):
        """Only a degraded stop envelope rules out rolling past a hidden crossing."""
        if front_stop_decel is _UNSET:
            front_stop_decel = self._front_stop_decel()
        physics = dict(conditional_recovery=self.conditional_recovery, **self._front_stop_options(front_stop_decel),
                       allow_hidden_rolling=not (self.enable_v5_hidden_physics and front_stop_decel is not None))
        if self.enable_v52_shared_profile:
            physics["use_executable_profile"] = True
        if self._use_arrival and not routing:
            physics.update(self._arrival_options(front_stop_decel))
        return physics

    @_timed_step_phase("library_ms")
    def _verified_library(self, obs, scene, *, contracts=None, front_stop_decel=_UNSET,
                          follower_horizons=None, routing=False):
        """The same grid, physical verification and side filter for execution and replay."""
        arm = self.policy
        if arm in _NO_REAR and self.rear_mode == "hard_stop_legacy":
            scene = replace(scene, rear=None)
        if contracts is None:
            contracts = _LONGITUDINAL if arm in ("B4a", "B4b") else self.grid
        physics = self._library_physics(front_stop_decel, routing=routing)
        if self._use_arrival and not routing:
            scene = self._protection_scene(obs, scene)
        if follower_horizons is not None:
            physics["follower_horizons"] = follower_horizons
        library = build_nested_delay_library(scene, contracts=contracts, forward=arm == "Bforward", **physics)
        if arm == "Bforward":
            # Compare identical observations, including after any control
            # divergence. Only the forward verdicts drive this arm.
            backward = build_nested_delay_library(scene, contracts=contracts, **physics)
            for b, f in zip(backward.evaluations, library.evaluations, strict=True):
                if b.policy_id != f.policy_id:
                    raise AssertionError("different verifier grids")
                if Feasibility.SEARCH_UNRESOLVED in (b.status, f.status):
                    self.parity["parity_unresolved"].append(b.policy_id)
                    continue
                self.parity["parity_checked"] += 1
                if b.status != f.status:
                    key = "false_safe" if b.status == Feasibility.FEASIBLE else "false_unsafe"
                    self.parity[key].append(b.policy_id)
        return _side_filtered(library, obs, ego=scene.ego if self.common_monitor else None,
                              contracts_by_id={q.contract_id: q for q in contracts})

    def _score_library(self, library, prior):
        self._immediate.update((r.contract_id, r) for r in library.evaluations if r.delay_s == 0.)
        pools, self.j_base = library.weighted_pools(prior)
        best = {d: max(u for _, u in bank.values()) for d, bank in pools.items()}
        self.j_000 = best[0.]
        self.j_025, self.j_050 = best.get(.25), best[.5]
        self.w_wait_full = max(u for d, u in best.items() if d > 0.)
        return pools

    def _allowed_standard_ids(self):
        return {q.contract_id for i, q in enumerate(self.grid[1:]) if self.mask & (1 << i)}

    def _standard_trigger_options(self, pools, thresholds, guard_active, wait_mode):
        # Use only the presently authorized mask at each prospective delay.
        mask, policy_masks = self.mask, None
        if self.library_version == "v3" and mask is not None:
            # The integer interface is limited to 28 bits. Named contracts apply to every delay.
            mask = self._allowed_standard_ids()
        elif wait_mode == "policy_wait" and mask is not None:
            policy_masks = {d: mask for d in pools if d > 0.}
        return dict(mask=mask, thresholds=thresholds, guard_active=guard_active,
                    wait_mode=wait_mode, policy_wait_masks=policy_masks)

    def _unified_initiation_active(self):
        """Keep standalone initiation available, but leave healthy V5 approaches on the standard grid."""
        return self.enable_v5_unified_initiation and (
            not self.enable_v5_hidden_physics or self._front_stop_decel() is not None)

    def _standard_library(self, obs, scene):
        """Route on the V4.2 grid when degraded braking is reserved for yield fallback."""
        unified = self._unified_initiation_active()
        # The tree's quantized margins must always come from the live channel.
        options = {"routing": True} if self._use_arrival else {}
        if unified and self._v5_fallback_mode():
            return self._verified_library(obs, scene, front_stop_decel=None, **options), unified, self._front_stop_decel()
        return self._verified_library(obs, scene, **options), unified, None

    def _initiation_expansion(self, obs, scene, library, decision, *, fallback_decel, rearm_required):
        """Probe degraded feasibility without changing nominal scores or immediate rows."""
        split = self.enable_v52_shared_profile and fallback_decel is not None
        horizons = None
        if fallback_decel is not None:
            if rearm_required:
                return None
            if decision.activate:
                # Gear alone is not evidence against a standard grant.
                if not split or not self._measured_weak():
                    return None
                # The nominal tree features and mask are already fixed. From
                # here on only a degraded, executable bank can authorize a start.
            # Check the standard STOP bank before opening extended yields.
            if split:
                yields = self._initiation_yield_grid()[1:]
                if not yields and not decision.activate:
                    return None
                rear_physics = self._library_physics(fallback_decel)
                rear_physics.pop("low_speed_brake_threshold_mps", None)
                horizons = _follower_horizons(scene, tuple(self.grid) + yields, **rear_physics)
            degraded_lib = self._verified_library(obs, scene, front_stop_decel=fallback_decel,
                                                  **({"follower_horizons": horizons} if horizons else {}))
            # A newly feasible off-mask shift cannot protect the next
            # decision if its entire margin is spent during this tick.
            authorized = self._allowed_standard_ids() if split else ()
            any_std_stop = any(r.delay_s == 0. and r.contract_id != BASE
                               and r.policy_id in degraded_lib.pools[0.]
                               and r.status == Feasibility.FEASIBLE and r.continuation_mode == "STOP"
                               and (not split or r.contract_id in authorized or r.front_margin > scene.ego.v0 * DT)
                               for r in degraded_lib.evaluations)
            if not degraded_lib.complete or any_std_stop or (split and not yields):
                if decision.activate:
                    return (), degraded_lib, degraded_lib, self._allowed_standard_ids()
                return None
        elif not library.complete or decision.contract_id is not None:
            return None
        if split:
            incremental = self._verified_library(obs, scene, contracts=(self.grid[0],) + yields,
                                                 front_stop_decel=fallback_decel, follower_horizons=horizons)
            # A stable sort restores delay-major order, standard then yield.
            # Keep exactly one BASE and rebuild the original nested insertion order.
            rows = degraded_lib.evaluations + incremental.evaluations[1:]
            rows = tuple(sorted(rows, key=lambda row: row.delay_s))
            contracts = tuple(self.grid) + yields
            expanded = _library_from_rows(contracts, DELAYS, rows, scene.T)
            expanded = _side_filtered(expanded, obs, ego=scene.ego,
                                      contracts_by_id={q.contract_id: q for q in contracts})
        else:
            yields = self._initiation_yield_grid()[1:]
            if not yields:
                return None
            expanded = self._verified_library(
                obs, scene, contracts=tuple(self.grid) + yields,
                front_stop_decel=fallback_decel if fallback_decel is not None else _UNSET)
        return yields, *self._initiation_banks(expanded, yields)

    def _initiation_yield_grid(self):
        # The trigger's built-in straight-ahead tie breaker knows only V2 IDs.
        offsets = sorted({q.lateral for i, q in enumerate(self.grid[1:])
                          if self.mask & (1 << i) and q.delta_v == 3.}, key=abs)
        return (self.grid[0],) + tuple(
            PreventiveContract(f"dv{dv:g}/y{lat:g}/yield", dv, lat, 1.)
            for dv in V5_YIELD_LEVELS for lat in offsets)

    def _initiation_banks(self, library, yields):
        """Apply the same yield reserve at each start time, retaining raw immediate diagnostics."""
        reserve = {q.contract_id: 1.5 + self.config.ego_delay_s * q.delta_v for q in yields}
        if self.enable_v52_shared_profile:
            gain = self._front_stop_decel()
            threshold = self._stop_threshold(gain)
            if threshold:
                # The low-speed STOP credit can establish feasibility. Do not
                # count it as spare high-speed preparation distance as well.
                # A lone hard yield could otherwise mask a timely gentler one.
                credit = .5 * threshold**2 * (1. / gain - 1. / self.config.ego_brake_mps2)
                reserve = {key: margin + credit for key, margin in reserve.items()}
        rows = [r for r in library.evaluations if r.contract_id in reserve]
        robust_now = any(r.delay_s == 0. and r.policy_id in library.pools[0.]
                         and r.front_margin >= reserve[r.contract_id] for r in rows)

        def admissible(row):
            if row.policy_id not in library.pools[0.]:
                return False
            if robust_now:
                return row.front_margin >= reserve[row.contract_id]
            return row.front_margin > 0.

        def without(excluded):
            if not excluded:
                return library
            # Each policy belongs to every suffix up to its execution delay.
            pools = {d: {k: v for k, v in pool.items() if k not in excluded}
                     for d, pool in library.pools.items()}
            benign = {k: v for k, v in library.benign_utilities.items() if k not in excluded}
            latest = max((d for d, pool in pools.items() if len(pool) > 1), default=None)
            return replace(library, pools=pools, benign_utilities=benign, latest_feasible_delay=latest,
                           evaluations=tuple(r for r in library.evaluations if r.policy_id not in excluded))

        rejected = {r.policy_id for r in rows if not admissible(r)}
        rejected_waits = {r.policy_id for r in rows if r.delay_s > 0. and r.policy_id in rejected}
        return without(rejected_waits), without(rejected), self._allowed_standard_ids() | reserve.keys()

    def _lattice(self, obs, scene, guard, ttc):
        if scene is None:
            if self.arm == "HEGEL_TREE":
                self._route(obs, None, None)
            return None
        arm = self.policy
        contract_map = {q.contract_id: q for q in self.grid}
        library, unified_initiation, fallback_decel = self._standard_library(obs, scene)
        prior = self.front_prior_score
        pools = self._score_library(library, prior)
        if self.action_consistent:
            thresholds = self.thresholds
            if arm == "HEGEL_TREE":
                thresholds = self._route(obs, scene, self.j_000 - self.j_050 if library.complete else None,
                                         library)
                self._active_thresholds = thresholds
            # Keep full-bank diagnostics even on PASS and already-owned ticks.
            trigger_options = self._standard_trigger_options(pools, thresholds, guard == "ACTIVE", self.wait_mode)
            decision = evaluate_action_consistent_trigger(library, prior, **trigger_options)
            self.library_complete = library.complete
            self._wait_decision = decision
            if arm == "HEGEL_TREE":
                if self.route_status != "REQUEST":
                    self.trigger_reason = "tree_" + self.route_status.lower()
                    return None
                if not self._bound:
                    self.trigger_reason = "unbound_locus"
                    return None
                if not self.tree.ownership.can_start:
                    self.trigger_reason = "maneuver_owned"
                    return None
                if self._r8_enabled and self._hidden_sweeps() and guard == "ACTIVE":
                    # The tree still routes on its trained live features. Only
                    # the age-contained disconnected windows can grant a start.
                    library = self._verified_library(obs, scene, front_stop_decel=None if fallback_decel else _UNSET)
                    pools = self._score_library(library, prior)
                    decision = evaluate_action_consistent_trigger(
                        library, prior, **self._standard_trigger_options(pools, thresholds, True, self.wait_mode))
                    self.library_complete = library.complete
                    self._wait_decision = decision
                if unified_initiation and guard == "ACTIVE":
                    expansion = self._initiation_expansion(
                        obs, scene, library, decision, fallback_decel=fallback_decel,
                        rearm_required=self._handoff_rearm_required)
                    if expansion is not None:
                        yields, library, candidates, allowed = expansion
                        contract_map.update((q.contract_id, q) for q in yields)
                        pools = self._score_library(library, prior)
                        decision = evaluate_action_consistent_trigger(
                            candidates, prior, mask=allowed, thresholds=thresholds,
                            guard_active=guard == "ACTIVE", wait_mode=self.wait_mode)
                        # Causal anchor diagnostics use the unrestricted immediate bank.
                        decision = replace(decision, j_imm_full=max(
                            (pools[0.][r.policy_id][1] for r in self._immediate.values()
                             if r.contract_id != BASE and r.policy_id in pools[0.]), default=None))
                        self.library_complete = library.complete
                        self._wait_decision = decision
            self.physically_feasible = decision.contract_id is not None
            self.j_imm = decision.u_imm
            self.vop_b0, self.vop_d = decision.vop_b0, decision.vop_d
            self.trigger_status, self.trigger_reason = decision.status, decision.reason
            self.trigger_activate = decision.activate
            if (unified_initiation and decision.activate and scene.occluder is not None
                    and scene.rear is None and self._immediate[decision.contract_id].continuation_mode != "STOP"):
                self.trigger_activate = self.physically_feasible = False
                self.trigger_status, self.trigger_reason = "PASS", "no_immediate_stop_contract"
                return None
            return contract_map[decision.contract_id] if decision.activate else None
        self.j_imm = max((pools[0.][r.policy_id][1] for r in self._immediate.values()
                          if r.contract_id != BASE and r.policy_id in pools[0.]), default=None)
        if arm == "B5":
            # Earliest feasible intervention with no trigger threshold.
            candidate = _best_now(library, None, contracts_by_id=contract_map)
            self.trigger_activate = candidate is not None
            self.trigger_reason = "earliest_feasible" if candidate else "no_immediate_contract"
            return candidate
        signal = "G6" if arm in _GUARDED + _UNGUARDED_G6 else arm
        inputs = TriggerInputs(ttc, prior, library, guard == "ACTIVE")
        decision = evaluate_trigger(signal, inputs, self.thresholds)
        self.vop_d, self.vop_b0 = decision.vop_d, decision.vop_b0
        self.raw_shrinkage = decision.raw_shrinkage
        candidate = _best_now(library, prior if signal == "G6" else None, contracts_by_id=contract_map)
        self.trigger_activate = decision.activate
        self.trigger_reason = decision.reason
        if self.trigger_activate and candidate is None:
            self.trigger_reason = "no_immediate_contract"
        return candidate if self.trigger_activate else None

    def _offer(self, obs, base, proposed, selected, reason, guard, state):
        if self._use_v42_fifos:
            state.update(v42_pending_accels=tuple(self._v42_pending_accels),
                         v42_applied_accels=tuple(self._v42_applied_accels),
                         v42_last_issued_accel=self._v42_last_issued_accel)
            self._v42_last_issued_accel = _command_accel(selected, self.config)
            self._v42_pending_accels.append(self._v42_last_issued_accel)
            if self.enable_v5_hidden_physics:
                state["v5_last_issued_gain"] = self._v5_last_issued_gain
                issued_gain = (self._owned_front_stop_decel(self.preparation) if self.enable_v52_shared_profile
                               else self._front_stop_decel())
                self._v5_last_issued_gain = issued_gain or self.config.ego_brake_mps2
        if self._record_v42:
            self._record_diagnostics(obs, base, proposed, selected, reason, guard)
        # Commit the full decision without duplicating it in every logged step.
        self.bindings = dict(observation_digest=canonical_digest(dict(cmd="step", **asdict(obs))),
                             front_history_digest=canonical_digest(self._front_history),
                             prior_sha256=self.prior_sha256)
        if self.arm != "B0":
            self.bindings["settings_digest"] = self.settings_digest
        self.decision_state_digest = canonical_digest(state)
        return CommandReceipt.create(
            base, proposed, selected, selected, reason, guard,
            causal_state=dict(self.bindings, decision_state_digest=self.decision_state_digest))

    def _record_diagnostics(self, obs, base, proposed, selected, reason, guard):
        """Capture the original veto separately from the final disposition."""
        checks = self._physical_checks or {}
        failed = [key for key, passed in checks.items() if not passed]
        decision = self._revision_decision
        revision = dict(revision_count=self.tree.ownership.revision_count if self.tree else 0,
                        revision_applied=self.revision_applied, evaluated=decision is not None)
        if decision is not None:
            revision.update({name: getattr(decision, name) for name in (
                "j_keep", "j_wait_025", "j_wait_050", "j_wait", "j_rev", "vop_rev", "vop_rev_keep",
                "vop_rev_050", "complete", "activate")})
            revision.update(keep_status=decision.keep_eval.status.value, keep_reason=decision.keep_eval.reason,
                            target_contract_id=decision.best_eval.target.contract_id if decision.best_eval else None,
                            preempted=sum(r.preempted for r in decision.evaluations),
                            unresolved=sum(r.status == Feasibility.SEARCH_UNRESOLVED
                                           for r in (decision.keep_eval, *decision.evaluations)))
        prep = self.preparation
        self.last_v42_telemetry = dict(
            tree=dict(node_path=self.node_path, authority_path=self.authority_path, mask=self.mask,
                      owner_leaf=self.owner_leaf, route_status=self.route_status, guard=guard, bound=self._bound,
                      history_ready=self.history_ready, leaf_support_state=self.leaf_support_state),
            shadow_decision=dict(trigger_status=self.trigger_status, trigger_reason=self.trigger_reason,
                                 activate=getattr(self._wait_decision, "activate", self.trigger_activate),
                                 contract_id=getattr(self._wait_decision, "contract_id", None),
                                 j_base=self.j_base, j_imm=getattr(self._wait_decision, "u_imm", self.j_imm),
                                 j_025=self.j_025, j_050=self.j_050, w_wait_full=self.w_wait_full,
                                 complete=self.library_complete),
            revision=revision, physical_checks=dict(checks),
            continuation=dict(continuation_mode=self.continuation_mode,
                              protective_handoff_mode=self.protective_handoff_mode,
                              lateral_dropped=bool(prep and prep.lateral_dropped),
                              preparation=prep.causal_state() if prep else None),
            execution=dict(decision_ns=obs.decision_ns, phase=self.machine.phase.value,
                           selected_contract_id=self.selected_contract_id, arbitration_reason=reason,
                           physically_feasible=self.physically_feasible, u_base=asdict(base),
                           u_proposed=asdict(proposed), u_selected=asdict(selected),
                           monitor_record=self.monitor_record.copy() if self.monitor_record else None),
            failure_attribution=dict(failed_constraints=failed, emergency_active=self.emergency_active,
                                     unresolved_conflict=bool(self.monitor_record and
                                                              self.monitor_record["unresolved_conflict"])))
        if self._r8_enabled:
            self.last_v42_telemetry["r8"] = self._r8.copy()
        if self._v5_enabled:
            self.last_v42_telemetry["v5_non_intervention_reason"] = self._v5_non_intervention_code()

    def _v5_non_intervention_code(self):
        """Classify the actual intervention gate, including vetoes after the shadow trigger."""
        checks = self._physical_checks or {}
        if self.trigger_reason == "stale_observation" or not checks.get("sensors_fresh", True):
            return "STALE_OBSERVATION"
        for key, code in (("lane_ok", "LANE_VETO"), ("side_ok", "SIDE_VETO"), ("rear_ok", "REAR_VETO"),
                          ("front_ok", "VISIBLE_FRONT_VETO")):
            if not checks.get(key, True):
                return code
        if self.emergency_active:
            return "VISIBLE_FRONT_VETO"
        if self.trigger_reason == "locus_latched":
            return "LOCUS_LATCHED"
        if self.previous is None or not any(_front(self.previous)):
            return "NO_OBSERVABLE_LOCUS"
        if self.route_status == "UNSUPPORTED_LEAF_PASS":
            return "UNSUPPORTED_LEAF"
        if self.trigger_activate:
            return "ACTIVATE"
        if self.trigger_reason == "no_immediate_contract" and self.mask:
            # The side filter removes policies from pools but retains verified rows.
            allowed = self._allowed_standard_ids()
            reasons = {r.reason for key, r in self._immediate.items() if key in allowed or key.endswith("/yield")}
            if "verified" in reasons:
                return "SIDE_VETO"
            if reasons - {"dynamics"} == {"road"}:
                return "LANE_VETO"
            if reasons - {"dynamics"} == {"rear"}:
                return "REAR_VETO"
        return {
            "no_locus": "NO_OBSERVABLE_LOCUS",
            "unbound_locus": "NO_OBSERVABLE_LOCUS",
            "history_not_ready": "STALE_OBSERVATION",
            "maneuver_owned": "MANEUVER_OWNED",
            "SEARCH_UNRESOLVED": "SEARCH_UNRESOLVED",
            "no_immediate_contract": "NO_IMMEDIATE_STOP_CONTRACT",
            "no_immediate_stop_contract": "NO_IMMEDIATE_STOP_CONTRACT",
            "delayed_option_superior": "WAIT_SUPERIOR",
            "insufficient_base_gain": "INSUFFICIENT_BASE_GAIN",
            "insufficient_delay_gain": "INSUFFICIENT_DELAY_GAIN",
        }.get(self.trigger_reason, "GUARD_INACTIVE")

    def _certificate_bindings(self, obs, scene, prep, base):
        obstacle = asdict(scene.obstacle)
        obstacle["t_clear"] = _finite_margin(scene.obstacle.t_clear)
        return dict(
            locus_digest=canonical_digest((asdict(obs), asdict(scene.ego), obstacle,
                                           [asdict(b) for b in scene.solids], asdict(self._arrival_state))),
            queue_digest=canonical_digest((tuple(self._v42_pending_accels), tuple(self._v42_applied_accels),
                                           tuple(self._queued_accels), self._v42_last_issued_accel,
                                           self._prior_rear_history)),
            envelope_digest=canonical_digest((prep.causal_state(), self._owned_front_stop_decel(prep),
                                              asdict(base), self.settings_digest)))

    def _certificate_matches(self, cert, obs, scene, prep, base, command):
        return (cert is not None and cert is self._recovery_certificate
                and prep is not None and scene is not None and self.enable_v52_certified_recovery
                and cert.owner_epoch == self._owner_epoch and cert.observation_ns == obs.decision_ns
                and command == cert.command_prefix[0] and cert.front_margin_m > _ROUND_OFF_M
                and min(cert.rear_margin_m, cert.side_margin_m, cert.lane_margin_m) >= 0.
                and all(getattr(cert, k) == v for k, v in self._certificate_bindings(obs, scene, prep, base).items()))

    def _crossing_limit(self, ego, bounds, targets):
        """Stop on the near side throughout every connected occupancy window."""
        limit = math.inf
        for o in targets:
            left, right = ego.y0 + bounds[2], ego.y0 + bounds[3]
            if o.v_y:
                a, b = sorted(((left - o.y_hi - _ROUND_OFF_M) / o.v_y,
                               (right - o.y_lo + _ROUND_OFF_M) / o.v_y))
                start, end = max(o.t_onset, a + o.t_onset), min(o.t_clear, b + o.t_onset)
                if start > end:
                    continue
            elif o.y_hi < left or o.y_lo > right:
                continue
            else:
                start, end = o.t_onset, o.t_clear
            if o.s_lo - bounds[1] < limit:
                limit = o.s_lo - bounds[1]
                self._r8.update(binding_crossing_speed_mps=abs(o.v_y),
                                binding_crossing_window=(start, _finite_margin(end)))
        return limit

    def _recovery_incumbent(self, obs, prep, base, owned, gain, step):
        """Replay the remaining owned issues up to STOP on the original clock.

        Hold the local planner reference fixed. Predict feedback from the
        pending FIFO and already projected issues only. Row zero supplies
        the progress comparator, never authority to extend the new guard.
        """
        delay = self.config.ego_delay_s
        scale = gain / self.config.ego_brake_mps2
        queue = _fifo_delay_schedule(obs, delay, tuple(_weak_accel(a, scale) for a in self._v42_pending_accels))
        row = []
        current, issue = obs, owned
        for k in range(1, round(1./DT) + 1):
            accel = 3.*issue.throttle - gain*issue.brake
            row.append(accel)
            if prep.stop_due(current, self.config):
                break
            now = obs.decision_ns + k*_TICK_NS
            if now - prep.start_ns >= prep.handback_s * 1.e9:
                break
            queue.append((DT, accel))
            motion = _LongitudinalMotion(obs.ego["speed_mps"], queue)
            current = replace(obs, decision_ns=now, ego=dict(obs.ego, speed_mps=float(motion.sample(k*DT)[1])))
            issue = prep.command(current, base, self.config, prev_accel=accel, brake_gain=gain)
        while row[-1] - step > -gain + 1.e-12:
            row.append(row[-1] - step)
        return tuple(row)

    def _certify_recovery(self, obs, scene, prep, base):
        """Replan within the current grant, rechecking the stored suffix as row zero."""
        old = self._recovery_certificate
        info = self._r8

        def reject(reason):
            info["recovery_rejection_reason"] = reason
            return None

        if self.machine.phase not in (ManeuverPhase.PREPARING, ManeuverPhase.COMMITTED) or prep is None:
            return reject("no_owner")
        if prep.protective_decel_mps2 is not None or (
                prep.revision is not None and obs.decision_ns < prep.revision.start_ns):
            return reject("protected_or_pending")
        if not all(_fresh(obs, s) for s in ("front", "speed", "rear", "lidar")):
            return reject("stale")
        if scene is None or self.lane_verifier_version != "actual_v1" or not _has_lane_geometry(obs.ego):
            return reject("geometry")
        if _front(obs)[0] is not None or any(t["age_ticks"] for t in self._track_memory):
            return reject("visible_or_memory")
        if any(t["speed_mps"] > .5 for t in obs.visible_front_tracks):
            return reject("moving_occluder")
        owned = self._owned_command(obs, scene, prep, base)
        if old is None and (owned.brake or owned.throttle >= base.throttle):
            return reject("preventive")
        if old and (old.owner_epoch != self._owner_epoch or old.observation_ns + _TICK_NS != obs.decision_ns):
            return reject("discontinuity")
        ego = scene.ego
        config = self.config
        brake, delay = config.ego_brake_mps2, config.ego_delay_s
        gain = self._owned_front_stop_decel(prep) or brake
        threshold = self._stop_threshold(gain)
        ceiling = min(3., _command_accel(base, config))
        previous = self._v42_last_issued_accel
        if previous is None:
            previous = ego.a0
        else:
            previous = _weak_accel(previous, (self._v5_last_issued_gain or gain) / brake)
        step = ego.j_max * DT
        if (ceiling < 0. or previous > ceiling + step or previous < -brake or step <= 0.
                or base.reverse or base.hand_brake):
            return reject("base_limit")
        speed_cap = max(ego.v0, obs.ego.get("speed_limit_mps") or ego.v0)
        fast, slow = self._v42_delay_bounds(obs)
        upper = self._front_delay_schedule(obs, fast, gain / brake)
        fifo = _LongitudinalMotion(ego.v0, upper)
        x, v = float(fifo.x[-1]), float(fifo.v[-1])
        # Use the verified return to lane centre. Cover rotating corners and
        # any emergency steering cancellation through the whole lane width.
        bounds = self._recovery_bounds(ego, gain, (base,))
        sweeps = self._hidden_sweeps()
        if not sweeps and not old:
            return reject("no_crossing")
        targets = (*sweeps, *self._arrival_state.late_crossings())
        if scene.obstacle.v_x:
            return reject("moving_obstacle")
        if scene.occluder is not None or scene.obstacle.v_y:
            targets += (scene.obstacle,)
        limit = self._crossing_limit(ego, bounds, targets)
        for solid in scene.solids:
            if (solid.y_hi >= ego.y0 + bounds[2] - _ROUND_OFF_M
                    and solid.y_lo <= ego.y0 + bounds[3] + _ROUND_OFF_M
                    and solid.s_hi >= bounds[0] - _ROUND_OFF_M):
                limit = min(limit, solid.s_lo - bounds[1])
        stop_line = obs.ego["red_light_stop_dist_m"]
        if stop_line is not None:
            limit = min(limit, stop_line - 2.)

        # A stored backup already includes the final full pedal. On the
        # terminal tick it repeats until a verified release or a new hazard.
        if old:
            incumbent = tuple(3.*c.throttle - gain*c.brake for c in old.backup_commands[:-1])
            remaining = max(0, (old.guard_deadline_ns - obs.decision_ns) // _TICK_NS)
        else:
            incumbent = self._recovery_incumbent(obs, prep, base, owned, gain, step)
            deadline = min((d.guard_deadline_ns for d in self._obligations.values()
                            if d.active and d.guard_deadline_ns is not None), default=None)
            remaining = math.inf if deadline is None else max(0, (deadline-obs.decision_ns)//_TICK_NS)
        bank = _pulse_bank(previous, ceiling, step, gain) if remaining else ()
        rows = (incumbent, *(row for row in bank if row != incumbent))
        info["candidate_count"] = len(rows)
        if v > _stop_speed_ceiling(limit - x, gain, brake, threshold) + 1.e-12:
            return reject("stop_ceiling")
        stops, speeds, progress, scores = _pulse_metrics(rows, x, v, previous, ceiling, gain, brake, threshold)
        feasible = [i for i, row in enumerate(rows)
                    if len(row) <= remaining and limit - stops[i] > _ROUND_OFF_M
                    and speeds[i] <= speed_cap + 1.e-12
                    and (not row or (max(row) <= ceiling + 1.e-12 and abs(row[0]-previous) <= step + 1.e-12))]
        if not feasible:
            return reject("front_or_slew")
        if not all(self._side_clear(obs, shift) for shift in (0., -ego.y0, -base.steer, -owned.steer)):
            return reject("side")
        peak = float(max(ego.v0, v, max(speeds[feasible])))
        # Verify the actual pose and the maximum speed available to any
        # prefix. This covers the same returning reference for all rows.
        if not (self._recovery_lane_ok(ego, prep) and self._recovery_lane_ok(replace(ego, v0=peak), prep)):
            return reject("lane")
        _, _, left, right = front_box_bounds(ego)
        # Use straight steering throughout the backup, including its full
        # brake. Bound the centre drift and corner rotation over its entire
        # travel in addition to the actual_v1 return/STOP checks.
        curvature = abs(obs.ego["curvature_inv_m"])
        rotation = abs(ego.box_offset_x) + .5 * math.hypot(ego.length, ego.width)
        lateral_room = min(ego.y0 + left - ego.y_min, ego.y_max - ego.y0 - right)
        lane_margins = lateral_room - stops * (abs(ego.psi0) + curvature * (rotation + .5*stops))
        feasible = [i for i in feasible if lane_margins[i] >= 0.]
        if not feasible:
            return reject("lane")
        # Immediate emergency is a shared prefix. A failed settlement
        # excludes the entire bank before the more expensive suffixes.
        if obs.visible_rear_tracks:
            rear, uid = self._certified_rear_margin(obs, scene, (), upper, speed_cap)
            if rear < 0.:
                info.update(margin_rear_strong_brake_m=_finite_margin(rear), binding_fifo_uid=uid)
                return reject("rear")

        def pedal(a):
            return replace(base, steer=0., throttle=min(base.throttle, max(0., a/3.)),
                           brake=min(1., max(0., -a/gain)))

        # The terminal STOP bounds every earlier switch, including a
        # fractional reveal. All admissible targets here have stationary
        # longitudinal faces. The fast FIFO dominates pointwise and full
        # braking cannot increase either x or v relative to a later switch.
        # Replay both extremes with the actual clipped pedal sequence.
        if not obs.visible_rear_tracks:
            info["feasible_candidate_count"] = len(feasible)
        for i in sorted(feasible, key=lambda j: -scores[j]):
            row = rows[i]
            if i == 0:
                if not old:
                    continue
                commands = old.backup_commands
                if not all(self._side_clear(obs, c.steer) for c in commands):
                    continue
            else:
                if ((0 in feasible and (progress[i] <= progress[0] + 1.e-10 or scores[i] <= scores[0]))
                        or (not old and row[0] <= incumbent[0] + 1.e-12)):
                    continue
                commands = (*map(pedal, row), pedal(-gain))
            accels = tuple(_command_accel(c, config) for c in commands[:-1])
            horizon = delay + len(accels)*DT + speed_cap/gain + DT
            short = _scheduled_motion(obs, delay, _rear_delay_schedule(obs, delay, slow), -brake,
                                      accels, command_start=delay, horizon=horizon)
            long = _scheduled_motion(obs, delay, list(upper), -gain,
                                     tuple(_weak_accel(a, gain/brake) for a in accels),
                                     command_start=delay, horizon=horizon, max_decel=brake,
                                     low_speed_brake_threshold_mps=threshold)
            margin = float(limit - max(short.x[-1], long.x[-1]))
            if min(margin, limit - stops[i]) <= _ROUND_OFF_M or max(short.v[-1], long.v[-1]) > 1.e-10:
                continue
            rear, uid = self._certified_rear_margin(obs, scene, accels, upper, speed_cap)
            info.update(margin_rear_strong_brake_m=_finite_margin(rear), binding_fifo_uid=uid or "fast")
            if rear < 0.:
                continue
            if obs.visible_rear_tracks:
                info["feasible_candidate_count"] += 1
            # Freeze the latest certified full-brake decision in this bank.
            # Without followers every front-admissible row has the same
            # lateral certificate. The selected backup can brake earlier.
            guard_slots = len(row) if obs.visible_rear_tracks or old else max(len(rows[j]) for j in feasible if j)
            deadline = old.guard_deadline_ns if old else obs.decision_ns + min(remaining, guard_slots)*_TICK_NS
            info.update(guard_deadline_ns=deadline, recovery_selected=True,
                        margin_certified_suffix_m=_finite_margin(margin))
            return RecoveryCertificate(
                self._owner_epoch, observation_ns=obs.decision_ns, guard_deadline_ns=deadline,
                command_prefix=commands[:1], backup_commands=commands[1:] or commands,
                front_margin_m=margin if math.isfinite(margin) else sys.float_info.max,
                rear_margin_m=rear if math.isfinite(rear) else sys.float_info.max,
                lane_margin_m=float(lane_margins[i]), side_margin_m=0., progress_gain_m=float(progress[i]-progress[0]),
                **self._certificate_bindings(obs, scene, prep, base))
        return reject("rear_or_no_progress")

    def _executable_front_margins(self, obs, scene, targets, fast, slow, *, horizon, include_hidden,
                                  v42_geometry=True, prep=None, profile=None, coasting=False,
                                  stop_only=False, extra_front_obstacles=(), hidden_only=False,
                                  front_stop_decel: float | None = None, stop_before_only: bool = False,
                                  recovery_bounds=None, low_speed_brake_threshold_mps: float = 0.0,
                                  monitored_sweeps=None, diagnostics=None):
        """Check held commands and the stop still available after one executable tick."""
        config = self.config
        delay, brake = config.ego_delay_s, config.ego_brake_mps2
        weaker_stop = front_stop_decel is not None and front_stop_decel < brake
        scale = front_stop_decel / brake if weaker_stop else 1.
        # Held pedals can take longer than the emergency STOP to reach a
        # visible actor. Preserve their full original observation horizon.
        lookahead = _v42_stop_horizon(obs, config, fast, front_stop_decel=front_stop_decel,
                                      low_speed_brake_threshold_mps=low_speed_brake_threshold_mps if stop_only else 0.)
        if low_speed_brake_threshold_mps and not stop_only:
            horizon = max(horizon, lookahead)
        options = dict(config=config, queued_accels=fast, v42_monitor=True, v42_geometry=v42_geometry,
                       include_hidden=include_hidden, extra_front_obstacles=extra_front_obstacles,
                       horizon=lookahead,
                       hidden_only=hidden_only, stop_before_only=stop_before_only, recovery_bounds=recovery_bounds,
                       v52=self._v52_enabled)
        if (self._r8_enabled and scene is not None and scene.occluder is None
                and _front(obs)[0] is None and scene.obstacle in self._hidden_sweeps()):
            # On dropout the shadow can outlive the van itself. Avoid
            # counting the synthetic primary a second time as a visible
            # track. v42_monitor still uses the measured rotating box.
            options["v42_geometry"] = False
        if include_hidden and self._use_arrival:
            arrivals = self._arrival_options(front_stop_decel)
            if monitored_sweeps is not None:
                arrivals = dict(hidden_sweeps=monitored_sweeps, allow_hidden_rolling=False)
            options.update(arrivals)
            if arrivals:
                ego = scene.ego if scene else _ego_envelope(obs.ego, config, "actual_v1")
                horizon = _arrival_horizon(horizon, arrivals["hidden_sweeps"], ego)
        pending = _fifo_delay_schedule(obs, delay, self._v42_pending_accels)
        lower = upper = pending
        if slow != fast:
            lower = _rear_delay_schedule(obs, delay, slow)
        if slow != fast or weaker_stop:
            upper = self._front_delay_schedule(obs, fast, scale)

        speed_cap = None
        if self._v52_enabled:
            speed = scene.ego.v0 if scene else obs.ego["speed_mps"]
            speed_cap = max(speed, obs.ego.get("speed_limit_mps") or speed)

        def motion(accel, ramp=(), *, stopping=False):
            threshold = low_speed_brake_threshold_mps if stopping and weaker_stop else 0.

            def replay(schedule, continuation=accel, commands=ramp):
                return _scheduled_motion(obs, delay, list(schedule), continuation, commands,
                                         command_start=delay, horizon=horizon,
                                         max_decel=brake, low_speed_brake_threshold_mps=threshold,
                                         speed_cap=speed_cap if continuation > 0. else None)

            actual = replay(pending)
            if slow == fast and not weaker_stop:
                return actual
            # Passage needs the shortest travel. Yielding must allow for weak
            # braking throughout the FIFO, the issued tick and the continuation.
            shortest = actual if slow == fast else replay(lower)
            fast_accel = -front_stop_decel if stopping and weaker_stop else _weak_accel(accel, scale)
            longest = replay(upper, fast_accel, tuple(_weak_accel(a, scale) for a in ramp))
            return _FrontEnvelope(shortest, longest, actual)

        # An emergency override drops the preventive steering. Sweep
        # every emergency continuation on the straight path.
        stops = {a: motion(-brake, (a,), stopping=True) for a in dict.fromkeys(targets)
                 if stop_only or a > -brake or weaker_stop}
        held = [] if stop_only else [motion(a) for a in targets]
        keep = int(bool(held) and prep is not None and prep.effective_lateral != 0. and targets[0] > -brake)
        margins = []
        if keep:
            margins = _monitor_front_margins(
                obs, self.previous, scene, held[:1], prep, profile=profile,
                coasting=coasting, coast_response=stops.get(0.), **options)
        straight = _monitor_front_margins(
            obs, self.previous, scene, [*held[keep:], *stops.values()], stopping=stop_only,
            coasting=coasting and not keep, coast_response=stops.get(0.), **options)
        split = len(held) - keep
        stop_margins = dict(zip(stops, straight[split:], strict=True))
        if stop_only:
            return [stop_margins[a] for a in targets]
        margins.extend(straight[:split])
        if diagnostics is not None:
            diagnostics.update(margin_held_m=_finite_margin(margins[0]),
                               margin_pulse_stop_m=_finite_margin(stop_margins.get(targets[0], margins[0])))
        for i, target in enumerate(targets):
            if target in stop_margins:
                margins[i] = min(margins[i], stop_margins[target])
        return margins

    def _obligation_margins(self, obs, scene, targets, fast, slow, horizon, duties, options, finite_owned):
        """Separate attainable stop reserve from a hypothetical perpetual hold."""
        bounds = _monitor_box_bounds(scene.ego, None)
        groups = {b.locus_uid: tuple(b.hidden_sweeps(obs.decision_ns, self._arrival_state.lateral_band))
                  for b in duties}
        sweeps = tuple(o for group in groups.values() for o in group)
        self._crossing_limit(scene.ego, bounds, sweeps)
        args = dict(horizon=horizon, include_hidden=True, hidden_only=True, stop_before_only=True,
                    monitored_sweeps=sweeps, **options)
        pulse = self._executable_front_margins(obs, scene, targets, fast, slow, stop_only=True, **args)
        self._r8["margin_pulse_stop_m"] = _finite_margin(pulse[0])
        if not self._r8["binding_fifo_uid"]:
            self._r8["binding_fifo_uid"] = "fast"
        if pulse[-1] <= _ROUND_OFF_M:
            # Even immediate full braking fails. Withhold safety credit.
            # The outer monitor still checks all visible forecasts, parked
            # boxes, rear alternatives and any stronger required braking.
            self._r8["unresolved_conflict"] = True
            if len(groups) == 1:
                self._unresolved_loci.update(groups)
                return None
            # A lost stop at the nearest crossing cannot discharge a
            # second, still recoverable crossing farther down the road.
            for uid, group in groups.items():
                args["monitored_sweeps"] = group
                emergency, = self._executable_front_margins(
                    obs, scene, targets[-1:], fast, slow, stop_only=True, **args)
                if emergency <= _ROUND_OFF_M:
                    self._unresolved_loci.add(uid)
            remaining = tuple(o for uid, group in groups.items() if uid not in self._unresolved_loci for o in group)
            if not remaining:
                return None
            args["monitored_sweeps"] = remaining
            pulse = self._executable_front_margins(obs, scene, targets, fast, slow, stop_only=True, **args)
        held = self._executable_front_margins(obs, scene, targets, fast, slow, diagnostics=self._r8, **args)
        # The absolute guard survives a change in maneuver phase or a
        # measurement that invalidates the earlier jerk-limited stopping
        # curve. Only a verified transfer can replace that deadline.
        if any(duty.active and duty.guard_deadline_ns is not None and obs.decision_ns >= duty.guard_deadline_ns
               and duty.locus_uid not in self._unresolved_loci
               for duty in (self._obligations[uid] for uid in groups)):
            return [m if a <= targets[-1] else -math.inf for m, a in zip(pulse, targets, strict=True)]
        if finite_owned and pulse[0] > _ROUND_OFF_M:
            # The owned suffix was independently verified this tick.
            # Require the additional executable one-tick emergency reserve.
            held[0] = pulse[0]
            self._r8["margin_certified_suffix_m"] = _finite_margin(pulse[0])
        return [min(a, b) for a, b in zip(held, pulse, strict=True)]

    @_timed_step_phase("monitor_ms")
    def _shared_predictive_monitor(self, obs, base_plan, candidate_command, scene, prep=None, *,
                                   include_hidden: bool = False, degraded_hidden: bool = True,
                                   finite_owned=False, enforce_duties=False):
        """Apply one shared longitudinal arbitration after all preventive choices."""
        config = self.config
        record = dict(monitor_version=self.monitor_version, prefilter_triggered=False,
                      selected_mode="pass", unresolved_conflict=False,
                      front_margin_m=None, rear_margin_m=None, override_applied=False)
        ego = scene.ego if scene else None
        brake = config.ego_brake_mps2
        if self._r8_enabled and self._certificate_matches(
                self._recovery_certificate, obs, scene, prep, base_plan, candidate_command):
            cert = self._recovery_certificate
            # All obstacles, including stored solids and the complete rear
            # bank, are bound to this very observation and issued command.
            # Report held/pulse counterfactuals without voting on them.
            fast, slow = self._v42_delay_bounds(obs)
            self._executable_front_margins(
                obs, scene, (_command_accel(candidate_command, config),), fast, slow,
                horizon=_MONITOR_HORIZON, include_hidden=True, stop_before_only=True, diagnostics=self._r8,
                **self._front_stop_options(self._owned_front_stop_decel(prep)))
            record.update(prefilter_triggered=True, selected_mode="CAPPED_RECOVERY",
                          front_margin_m=cert.front_margin_m, rear_margin_m=self.rear_margin_m)
            return candidate_command, record
        # The original command's one-tick reserve does not transfer to a
        # gentler yield chosen here for a follower.
        active_owner = prep is not None or self._recovery_envelope is not None
        reserve_hidden = bool(
            (active_owner or include_hidden) and (
                (self._use_arrival and self._arrival_state.loci)
                or (scene is not None and scene.occluder is not None and (
                    self._use_arrival or self.enable_v52_shared_profile or self.enable_v52_early_handback))))
        duties = ()
        if self.enable_v52_obligation_monitor or enforce_duties:
            duties = self._monitored_loci()
            # Route uncommitted evidence to the lattice only. Retain all
            # physical boxes in the shared monitor even on a lost scan.
            reserve_hidden, include_hidden = bool(duties), False
        # Keep B0_emg's shared prefix, but retain weak braking after a veto returns control to BASE.
        use_degraded_monitor = (prep is not None or include_hidden or reserve_hidden or self._locus_veto_latched
                                or self._handoff_rearm_required or self._v5_degraded_monitor_latched)
        front_stop_decel = None
        if use_degraded_monitor:
            front_stop_decel = (self._owned_front_stop_decel(prep) if self.enable_v52_shared_profile
                                else self._front_stop_decel())
            if duties:
                bound = min(self._obligations[b.locus_uid].brake_gain for b in duties)
                if bound < (front_stop_decel or brake):
                    front_stop_decel = bound
        weaker_stop = front_stop_decel is not None and front_stop_decel < brake
        stored_solids = self._r8_enabled and bool(self._arrival_state.solids)
        v42_monitor = stored_solids or weaker_stop or (
            self._use_v42_fifos and (prep is not None or include_hidden or reserve_hidden))
        v42_geometry = v42_monitor and self.lane_verifier_version == "actual_v1"
        horizon = _MONITOR_HORIZON
        fast = self._queued_accels
        profile = None
        if v42_monitor and prep is not None and prep.effective_lateral and scene is not None:
            profile = combined_profile(scene, prep, (obs.decision_ns - prep.start_ns) / 1e9)
        if not stored_solids and not include_hidden and not reserve_hidden and not _predictive_monitor_prefilter(
                obs, self.previous, config, ego, prep=prep if v42_monitor else None,
                profile=profile, v42_geometry=v42_geometry, v42_monitor=v42_monitor, horizon=horizon):
            return candidate_command, record
        if v42_monitor:
            fast, slow = self._v42_delay_bounds(obs)
            stop_options = self._front_stop_options(front_stop_decel)
            split_hidden = (include_hidden and weaker_stop and not degraded_hidden
                            and not reserve_hidden and not self._use_arrival)
            horizon = _v42_sweep_horizon(obs, self.previous, config, fast, scene,
                                         include_hidden=(include_hidden or reserve_hidden) and not split_hidden,
                                         prep=prep, profile=profile, **stop_options,
                                         v52=self._v52_enabled)
        accel = 3. * candidate_command.throttle - brake * candidate_command.brake
        # A lone nonclosing lead may pass the broad gap check on first sight.
        # Under equal braking and no acceleration, the most a coast tick plus
        # the delay can consume is v * (DT + delay), even if the lead brakes now.
        if (not v42_monitor and self.previous is None and not self._queued_accels and accel == 0.
                and ego is not None and ego.a0 <= 0. and len(obs.visible_front_tracks) == 1):
            lead, = obs.visible_front_tracks
            if (lead.get("kind", "vehicle") == "vehicle" and lead.get("v_y", 0.) == 0.
                    and 0. < ego.v0 <= lead["speed_mps"]
                    and lead["gap_m"] > ego.v0 * (config.ego_delay_s + DT) + ego.pos_margin_s):
                return candidate_command, record
        modes = ("base", "yield1", "yield2", "yield3", "emergency")
        targets = tuple(max(target, -brake) for target in (accel, -1.5, -3., -4.5, -brake))
        shifted = v42_geometry and prep is not None and prep.effective_lateral != 0.
        if v42_monitor:
            front = self._executable_front_margins(
                obs, scene, targets, fast, slow, horizon=horizon, include_hidden=include_hidden and not split_hidden,
                v42_geometry=v42_geometry, prep=prep, profile=profile, coasting=accel == 0.,
                **stop_options)
            if duties:
                hidden = self._obligation_margins(
                    obs, scene, targets, fast, slow, horizon, duties, stop_options, finite_owned)
                if hidden is not None:
                    front = [min(v, h) for v, h in zip(front, hidden, strict=True)]
            elif reserve_hidden:
                # Without a hidden sweep, preserve the verified command and
                # check only alternatives that would relax its braking.
                indices = (range(len(targets)) if include_hidden else
                           [i for i in range(1, len(targets)) if targets[i] > accel])
                if indices:
                    hidden = self._executable_front_margins(
                        obs, scene, tuple(targets[i] for i in indices), fast, slow, horizon=horizon,
                        include_hidden=True, hidden_only=True, stop_only=True,
                        v42_geometry=v42_geometry, **stop_options)
                    for i, margin in zip(indices, hidden, strict=True):
                        front[i] = min(front[i], margin)
            elif split_hidden:
                # Standard fallback keeps V4.2 crossing physics while visible obstacles retain weak braking.
                hidden_horizon = _v42_sweep_horizon(
                    obs, self.previous, config, fast, scene, include_hidden=True,
                    prep=prep, profile=profile, front_stop_decel=None, v52=self._v52_enabled)
                hidden = self._executable_front_margins(
                    obs, scene, targets, fast, slow, horizon=hidden_horizon, include_hidden=True, hidden_only=True,
                    v42_geometry=v42_geometry, prep=prep, profile=profile, coasting=accel == 0.,
                    front_stop_decel=None)
                front = [min(v, h) for v, h in zip(front, hidden, strict=True)]
            rear = _executable_rear_margins(obs, config, targets, slow, self._prior_rear_history,
                                            *self._v42_rear_fifos(), **self._rear_options())
        else:
            profiles = [_monitor_motion(obs, config, target, queued_accels=self._queued_accels)
                        for target in targets]
            front = _monitor_front_margins(
                obs, self.previous, scene, profiles, prep, config=config, coasting=accel == 0.,
                queued_accels=self._queued_accels)
            rear = _monitor_rear_margins(obs, config, profiles, self._prior_rear_history)
        front_safe = [i for i, margin in enumerate(front) if margin > (_ROUND_OFF_M if v42_monitor else 0.)]
        stop = obs.ego["red_light_stop_dist_m"]
        if accel < 0. and _slowing_lead(obs, self.previous, ego, v42_geometry=v42_geometry,
                                        v42_monitor=v42_monitor, horizon=horizon):
            front_safe = [i for i in front_safe if targets[i] <= accel]
        elif accel < 0. and stop is not None:
            # Preserve Track S's two-metre stop buffer. A weaker command must
            # leave enough distance for the longest stop at the next decision.
            stop_brake = front_stop_decel or brake
            scale = stop_brake / brake if weaker_stop else 1.
            schedule = self._front_delay_schedule(obs, fast, scale)

            def can_stop(target):
                motion = _LongitudinalMotion(obs.ego["speed_mps"], [*schedule, (DT, _weak_accel(target, scale))])
                threshold = self._stop_threshold(stop_brake)
                distance = (stop_distance(motion.v[-1], stop_brake, brake, threshold) if threshold
                            else motion.v[-1]**2 / (2. * stop_brake))
                return motion.x[-1] + distance <= stop - 2.

            front_safe = [i for i in front_safe if targets[i] <= accel or can_stop(targets[i])]
        joint = [i for i in front_safe if rear[i] >= 0.]
        if joint:
            # Preserve an admissible command exactly. Otherwise try the
            # gentlest joint yield, even if Track S requested full braking.
            i = joint[0]
        elif front_safe:
            i = max(front_safe, key=lambda k: (rear[k], targets[k]))
        else:
            i = modes.index("emergency")
        command = candidate_command
        if modes[i] != "base":
            command = replace(command, throttle=max(0., targets[i] / 3.),
                              brake=min(1., max(0., -targets[i] / config.ego_brake_mps2)))
        # hc-ipc/1 forbids infinities. An unbounded or unsettled margin has
        # no finite reading, and a failed joint check is always explicit.
        conflict = not joint or ((self.enable_v52_obligation_monitor or enforce_duties)
                                 and self._r8["unresolved_conflict"])
        record.update(prefilter_triggered=True, selected_mode=modes[i], unresolved_conflict=conflict,
                      front_margin_m=front[i] if math.isfinite(front[i]) else None,
                      rear_margin_m=rear[i] if math.isfinite(rear[i]) else None,
                      override_applied=command != candidate_command or (shifted and i != 0))
        if self._r8_enabled and self._unresolved_loci:
            # The stop-before set was empty for these loci. Preserve the
            # incumbent only if it passed the visible/solid and remaining
            # crossing checks. A loss of feasibility earns no safety credit.
            record["mitigation"] = "visible_safety"
        return command, record

    def _rear_check(self, obs, scene, prep, recovering, ramp_profiles=None):
        """Check the contract being executed, including when the current request changes."""
        self.hard_stop_rear_gap_m = self._rear_gap(obs)
        if self.rear_mode == "hard_stop_legacy":
            self.rear_min_gap_m = self.hard_stop_rear_gap_m
            self.rear_feasible = (self.rear_min_gap_m is None or
                                  self.rear_min_gap_m >= self.config.rear_buffer_m)
            return self.rear_feasible or self.arm == "B1" or self.arm in _NO_REAR
        self.rear_min_gap_m = None
        self.rear_feasible = True
        if not _fresh(obs, "rear"):
            self.rear_feasible = False
        elif not obs.visible_rear_tracks:
            return True
        elif ramp_profiles is not None:
            margins = _monitor_rear_margins(obs, self.config, ramp_profiles, self._prior_rear_history)
            complete = len(margins) == len(ramp_profiles) and all(map(math.isfinite, margins))
            margin = min(margins) if complete else -math.inf
            self.rear_feasible = margin >= 0.
            if math.isfinite(margin):
                self.rear_margin_m = margin
                self.rear_min_gap_m = margin + self.config.rear_buffer_m + .1
        elif recovering:
            # No lattice preparation owns the ramp's longitudinal profile.
            self.rear_min_gap_m = self.hard_stop_rear_gap_m
            self.rear_feasible = self.rear_min_gap_m >= self.config.rear_buffer_m
        elif prep is None:
            # No contract was selected. Do not certify a rear margin for
            # a non-existent preparation, or veto B0 on that basis.
            self.rear_feasible = None
            return True
        else:
            q = prep.contract
            elapsed = (obs.decision_ns - prep.start_ns) / 1e9
            # The original STOP clock can also be later than today's
            # causal response. Replay both, even before the first revision.
            revised = (prep.execution_envelope is not None or prep.revision is not None or prep.lateral_dropped
                       or ((self.enable_owned_revision or self.enable_protective_handoff)
                           and prep.continuation_mode == "STOP" and prep.override_s is not None))
            if revised and scene is None:
                self.rear_feasible = False
                return False
            if (revised or elapsed > 0.) and scene is not None:
                if revised:
                    gap, margin = revised_rear_gap(
                        scene, prep, elapsed, conditional_recovery=self.conditional_recovery, with_margin=True,
                        **self._arrival_options(self._owned_front_stop_decel(prep)),
                        extra_front_obstacles=_extra_front_obstacles(obs, self.previous, scene))
                else:
                    age = None if prep.braking_ns is None else (obs.decision_ns - prep.braking_ns) / 1e9
                    gap = committed_rear_gap(scene, q, elapsed, prep.a0, age, prep.override_s,
                                             continuation_mode=prep.continuation_mode,
                                             conditional_recovery=self.conditional_recovery, initial_y=prep.y0)
                    margin = gap - (scene.rear.buffer_m + scene.ego.pos_margin_s)
                self.rear_feasible = False
                if math.isfinite(gap):
                    self.rear_min_gap_m = gap
                    self.rear_margin_m = margin
                    self.rear_feasible = self.rear_margin_m >= 0. and gap > 0.
                return self.rear_feasible
            row = self._immediate.get(q.contract_id)
            if self.policy in _HEURISTIC and scene and not self.action_consistent:
                row = evaluate_backward_library(scene, (GRID[0], q), (0.,))[1]
            self.rear_feasible = False
            if row and row.status != Feasibility.SEARCH_UNRESOLVED and math.isfinite(row.rear_margin):
                self.rear_min_gap_m = row.rear_gap
                self.rear_margin_m = row.rear_margin
                self.rear_feasible = row.rear_margin >= 0.
        return self.rear_feasible

    def _rear_options(self):
        return dict(strong_brake=True) if self._r8_enabled else {}

    def _command_rear_check(self, obs, scene, prep, command, recovering=False, ramp_profiles=None):
        """Check both the owned reference and the command the actuator will receive."""
        # A protective brake has replaced the old quintic. Its own hold
        # and one-tick release below are the executable continuations.
        bounded = prep is not None and prep.protective_decel_mps2 is not None
        if not self._rear_check(obs, scene, None if bounded else prep, recovering, ramp_profiles):
            return False
        # A ramp out of a hidden veto must also clear a held or delayed first command.
        if (not (self.enable_owned_revision or self.enable_protective_handoff
                 or self.enable_v5_hidden_physics or self._fallback_hidden_veto)
                or (prep is None and not recovering) or not obs.visible_rear_tracks):
            return True
        if not recovering and scene is None:
            self.rear_feasible = False
            return False

        config = self.config
        actual = _command_accel(command, config)
        _, slow = self._v42_delay_bounds(obs)
        fifos = self._v42_rear_fifos()
        suffixes = []
        if not recovering and not bounded:
            # Also resume the owned suffix on its absolute clock. During
            # recovery _rear_check already swept the actual handback ramp.
            elapsed = (obs.decision_ns - prep.start_ns) / 1e9
            profile = combined_profile(scene, prep, elapsed)
            schedules = _rear_schedules(obs, config, slow, *fifos)
            if prep.continuation_mode == "STOP":
                switches = _rear_switches(scene, prep, elapsed, _reveal(scene, profile, self.conditional_recovery))
                suffixes = [_rear_stop_motion(obs, config, schedule, actual, profile, switch, **self._rear_options())
                            for schedule in schedules for switch in switches]
            else:
                ramp = np.diff(profile.v(config.ego_delay_s + _MONITOR_TICKS)) / DT
                if np.any(ramp[1:]):
                    ramp[0] = actual
                    suffixes = [_rear_monitor_motion(obs, config, 0., ramp, schedule=s, **self._rear_options())
                                for s in schedules]
        margin, = _executable_rear_margins(
            obs, config, (actual,), slow, self._prior_rear_history, *fifos, suffixes=suffixes, **self._rear_options())
        if not math.isfinite(margin):
            self.rear_min_gap_m = self.rear_margin_m = None
            self.rear_feasible = False
            return False
        self.rear_feasible = margin >= 0.
        if self.rear_margin_m is None or margin < self.rear_margin_m:
            self.rear_margin_m = margin
            self.rear_min_gap_m = margin + config.rear_buffer_m + .1
        return self.rear_feasible

    def _recovery_commands(self, obs, base, prep, guard, complete, bounded_command=None):
        """Preview the machine without stepping it. Re-anchor on actual feedback each tick."""
        remaining = self.machine._next_recovery_ticks(guard, complete)
        if not remaining:
            return ()
        config = self.config
        last = self.last_applied
        start = _command_accel(last, config)
        end = _command_accel(base, config)
        floor = prep.speed_floor_mps if prep is not None else self._recovery_floor
        if prep is not None and prep.protective_decel_mps2 is not None:
            if bounded_command is None:
                gain = self._owned_front_stop_decel(prep)
                bounded_command = prep.command(
                    obs, base, config, brake_gain=gain, queued_dv=self._queued_braking_dv(obs, brake_gain=gain))
            start = max(start, _command_accel(bounded_command, config))
        if floor is not None:
            # A shared envelope admits the stronger brake as well. Reserve
            # that drop through the FIFO and each intermediate ramp tick.
            envelope = prep.execution_envelope if prep else self._recovery_envelope
            gain = envelope.brake_upper_mps2 if envelope else self._owned_front_stop_decel(prep)
            scale = (gain or config.ego_brake_mps2) / config.ego_brake_mps2
            speed = obs.ego["speed_mps"] + self._queued_braking_dv(obs, brake_gain=gain)
        commands = []
        for j in range(1, remaining + 1):
            steer = (self.machine.next_recovery_steer(guard, last, base, complete=complete)
                     if j == 1 else last.steer + (base.steer - last.steer) * j / (remaining + 1))
            accel = start + (end - start) * j / (remaining + 1)
            if floor is not None:
                accel = max(accel, min(0., (floor - speed) / (DT * scale)))
            command = _limit_accel(replace(base, steer=steer), accel, config)
            if floor is not None:
                speed += DT * _weak_accel(_command_accel(command, config), scale)
            commands.append(command)
        return tuple(commands)

    @staticmethod
    def _recovery_bounds(ego, gain, commands):
        """Cover both the returning vehicle and the final BASE monitor box."""
        rear, front, left, right = _monitor_box_bounds(ego, None)
        if gain is None:
            # On release the unowned monitor can return to its fixed box.
            pad = _MONITOR_HALF_WIDTH + ego.pos_margin_y
            left, right = min(left, -pad), max(right, pad)
            rear = min(rear, .5 * ego.length - 4.8 - ego.pos_margin_s)
        if ego.y0 or ego.psi0 or any(c.steer for c in commands):
            # Endpoint boxes miss rotated corners during the quintic return.
            # The lane certificate bounds the whole swept width. A corner
            # radius bounds both longitudinal faces at any intervening yaw.
            radius = .5 * math.hypot(ego.length, ego.width) + ego.pos_margin_s
            rear, front = min(rear, -radius), max(front, radius)
            left, right = min(left, ego.y_min - ego.y0), max(right, ego.y_max - ego.y0)
        return rear, front, left, right

    def _certified_rear_margin(self, obs, scene, accels, fast_queue, speed_cap):
        """Check the scheduled STOP and every executable emergency switch.

        For *any* physical continuation, _usable_tick(reveal) is k*DT.
        Enumerating all such k up to full braking contains its exact
        switch independently of geometry. After full braking a reveal
        cannot change the pedal. Include the offset clock too when the
        sensor latency differs from an integer number of decision ticks.
        """
        if not obs.visible_rear_tracks:
            return math.inf, None
        config = self.config
        delay, brake = config.ego_delay_s, config.ego_brake_mps2
        _, slow = self._v42_delay_bounds(obs)
        schedules = _rear_schedules(obs, config, slow, *self._v42_rear_fifos())
        if fast_queue not in schedules:
            schedules.append(fast_queue)
        switches = {delay + i * DT for i in range(len(accels) + 1)}
        if scene is not None:
            offset = scene.ego.sigma + scene.ego.rho
            guard = delay + len(accels) * DT
            if offset != delay:
                switches.update(offset + i * DT for i in range(max(0, math.ceil((guard - offset) / DT))))
        switches = sorted(switches)
        low = max(brake, V52_REAR_STRONG_LOW_SPEED_BRAKE_MPS2)
        prefix = [(DT, a) for a in accels]
        profiles = []
        for queue in schedules:
            # A padding slot absorbs sub-ulp disagreement between the sum
            # of durations and the absolute final switch.
            motion = _LongitudinalMotion.strong_brake(
                obs.ego["speed_mps"], [*queue, *prefix, (DT, 0.)], brake, speed_cap=speed_cap)
            profiles.extend(_release_stop(motion, at, brake, low, V52_LOW_SPEED_BRAKE_THRESHOLD_MPS)
                            for at in switches)
        margins = _monitor_rear_margins(obs, config, profiles, self._prior_rear_history, batch_stops=True)
        if len(margins) != len(profiles):
            return -math.inf, None
        bounded = [m if math.isfinite(m) else -math.inf for m in margins]
        i = min(range(len(bounded)), key=bounded.__getitem__)
        return bounded[i], canonical_digest(schedules[i // len(switches)])

    def _preview_early_handback(self, obs, base_plan, scene, prep, *, guard="ACTIVE", monitor_obs=None):
        """Certify the remaining ramp, BASE and a STOP at every prefix, without acquiring authority."""
        if self.lane_verifier_version != "actual_v1" or not _has_lane_geometry(obs.ego):
            return False
        if not all(_fresh(obs, sensor) for sensor in ("front", "speed", "rear", "lidar")):
            return False
        visible, van = _front(obs)
        ahead = van is not None and van["gap_m"] > 0.
        if ahead:
            if (not self.enable_v52_early_handback or visible is not None or scene is None
                    or any(t["age_ticks"] for t in self._track_memory)
                    or scene.occluder is None or scene.obstacle is None or prep is None
                    or prep.protective_decel_mps2 is not None
                    or (prep.revision is not None and obs.decision_ns < prep.revision.start_ns)):
                return False
            owned = self._owned_command(obs, scene, prep, base_plan)
            elapsed = (obs.decision_ns - prep.start_ns) / 1.e9
            finished = (prep.revision is None and prep.contract.delta_v <= 3.
                        and elapsed >= prep.contract.duration_fraction * _HORIZON)
            if owned.brake or not (0. < owned.throttle < base_plan.throttle or finished):
                return False
        config = self.config
        sweeps = ()
        if self._use_arrival or ahead:
            # A standalone C2 check still needs all crossing speeds, even
            # when the executor does not retain an arrival history.
            arrival = self._arrival_state if self._use_arrival else ArrivalState()
            # A standalone preview may precede the real observation update.
            # Project it locally and never advance the episode twice.
            if not arrival.history or arrival.history[-1].end_ns < obs.decision_ns:
                arrival = arrival.advance(obs, _ego_envelope(obs.ego, config, "actual_v1"),
                                          age_containment=self._r8_enabled)
            scene = self._protection_scene(obs, scene, arrival)
            sweeps = arrival.hidden_sweeps()
            if ahead and not sweeps:
                return False
            if van is not None and not ahead and sweeps:
                # A censored zero gap alone cannot clear the far face.
                return False
        # In R8 an empty packet cannot erase a retained occlusion.
        clear_scan = not obs.visible_front_tracks and not (self._r8_enabled and sweeps)
        if clear_scan:
            sweeps = ()
        if scene and (scene.ego.lane_verifier_version != "actual_v1" or not scene.ego.lane_geometry_valid):
            return False
        ego = _ego_envelope(obs.ego, config, "actual_v1", side_blocked=bool(obs.visible_side_tracks))
        if not self._recovery_lane_ok(ego, prep):
            return False
        ramp = self._recovery_commands(obs, base_plan, prep, guard, True)
        commands = (*ramp, base_plan)
        if not self._side_clear(obs, -ego.y0) or any(
                not self._side_clear(obs, c.steer) or not self._side_clear(obs, c.steer - base_plan.steer)
                for c in commands):
            return False
        if monitor_obs is None:
            ghosts = tuple(dict(kind=t["kind"], gap_m=max(0., t["raw_gap_m"]), lateral_m=t["lateral_m"],
                                speed_mps=t["speed_mps"], v_y=t["vy"])
                           for t in self._track_memory if t["age_ticks"])
            monitor_obs = obs
            if ghosts and not obs.visible_rear_tracks:
                monitor_obs = replace(obs, visible_front_tracks=obs.visible_front_tracks + ghosts)
        if ahead and _front(monitor_obs)[0] is not None:
            return False
        fast, slow = self._v42_delay_bounds(obs)
        gain = self._owned_front_stop_decel(prep)
        brake, delay = config.ego_brake_mps2, config.ego_delay_s
        scale = (gain or brake) / brake
        if not clear_scan and not sweeps and scene is not None and scene.occluder is not None:
            sweeps = (scene.obstacle,)
        # Use the same swept faces to set the motion horizon and to measure
        # contact. Otherwise a late lateral exit could truncate BASE throttle.
        bounds = self._recovery_bounds(ego, gain, commands)
        threshold = self._stop_threshold(gain)
        horizon = _v42_sweep_horizon(monitor_obs, self.previous, config, fast, scene,
                                     include_hidden=not clear_scan, **self._front_stop_options(gain),
                                     bounds=bounds, v52=self._v52_enabled)
        switch = delay + len(commands) * DT
        horizon = max(_arrival_horizon(horizon, sweeps, ego),
                      switch + stop_duration(ego.v0 + 3. * switch, gain or brake, brake, threshold))
        slow_queue = _rear_delay_schedule(obs, delay, slow)
        fast_queue = self._front_delay_schedule(obs, fast, scale)
        speed_cap = max(ego.v0, obs.ego.get("speed_limit_mps") or ego.v0)
        accels = tuple(_command_accel(c, config) for c in commands)
        # Include the visible monitor's hold and pulse alternatives at each
        # decision as well as the exact ramp. The last hold is BASE itself.
        profiles = []
        replays = []
        for i, accel in enumerate(accels):
            if i == len(ramp):
                base_index = len(replays)
            replays.append((accels[:i], accel))
            if accel:
                replays.append((accels[:i+1], 0.))
        # Separate the R7 monitor alternatives from emergency prefixes.
        rear_replays = tuple(replays)
        replays.extend((accels[:i], -brake) for i in range(len(accels) + 1))
        for index, (prefix, tail) in enumerate(replays):
            shortest = _scheduled_motion(obs, delay, list(slow_queue), tail, prefix,
                                         command_start=0., horizon=horizon, speed_cap=speed_cap)
            longest = _scheduled_motion(obs, delay, list(fast_queue), _weak_accel(tail, scale),
                                        tuple(_weak_accel(a, scale) for a in prefix),
                                        max_decel=brake,
                                        low_speed_brake_threshold_mps=threshold if index >= len(rear_replays) else 0.,
                                        command_start=0., horizon=horizon, speed_cap=speed_cap)
            profiles.append(_FrontEnvelope(shortest, longest, shortest))
        if ahead:
            # Only the visible world is swept under uninterrupted BASE.
            # At an occlusion, prove a full stop before the nearest crossing
            # on every ramp prefix and at every causal reveal instead.
            targets = (scene.obstacle, *sweeps, *arrival.late_crossings())
            cruise = profiles[base_index]
            if self._r8_enabled:
                lag = min(OBSERVATION_AGE_S[1], arrival.measurement_age_bound_s)
                queues = _rear_schedules(obs, config, slow, *self._v42_rear_fifos())
                if fast_queue not in queues:
                    queues.append(fast_queue)
                cruises = [cruise.fast, cruise.slow]
                for queue in queues:
                    schedule = [*queue, *((DT, a) for a in accels[:-1]),
                                (horizon - delay - (len(accels) - 1) * DT, accels[-1])]
                    cruises.append(_LongitudinalMotion.strong_brake(
                        ego.v0, schedule, brake, speed_cap=speed_cap))
                    cruises.append(_scheduled_motion(
                        obs, delay, list(queue), _weak_accel(accels[-1], scale),
                        tuple(_weak_accel(a, scale) for a in accels[:-1]),
                        command_start=0., horizon=horizon, speed_cap=speed_cap))
                clocks = _release_switch_bank(scene, cruises, targets, lag)
                # Check the longest-travel envelope at every possible
                # switch, including later reveals on a slower queue.
                switches = sorted({at for row in clocks for at in row})
            else:
                switches = _release_switches(scene, cruise.fast, targets)
            if not switches:
                return False
            for at in switches:
                shortest = _release_stop(cruise.slow, at, brake, brake, 0.)
                longest = _release_stop(cruise.fast, at, gain or brake, brake, threshold)
                profiles.append(_FrontEnvelope(shortest, longest, shortest))
            near = min(o.s_lo for o in targets) - bounds[1]
            if not all(p.fast.v[-1] <= 1.e-12 and near - p.fast.x[-1] > _ROUND_OFF_M
                       for p in profiles[len(rear_replays):]):
                return False
        margins = _monitor_front_margins(
            monitor_obs, self.previous, scene, profiles, config=config, v42_monitor=True,
            v42_geometry=scene is None, horizon=horizon, v52=self._v52_enabled,
            include_hidden=not clear_scan and not ahead, hidden_sweeps=sweeps,
            allow_hidden_rolling=gain is None and not self._r8_enabled,
            recovery_bounds=bounds)
        if not all(m > _ROUND_OFF_M for m in margins):
            return False
        if not obs.visible_rear_tracks:
            return True
        # A stronger brake is dangerous for the follower. Replay every
        # actually observed FIFO too, since settlement is non-monotone.
        if self._r8_enabled:
            # Check all emergency prefixes (including immediate and final
            # STOP) before considering unrestricted BASE.
            margin, _ = self._certified_rear_margin(obs, scene, accels, fast_queue, speed_cap)
            if margin < 0.:
                return False
        schedules = _rear_schedules(obs, config, slow, *self._v42_rear_fifos())
        if fast_queue not in schedules:
            schedules.append(fast_queue)
        if self._r8_enabled:
            # Recompute visibility for each FIFO/continuation pair. The
            # emergency prefixes already have a full brake through rest.
            continuing = []
            for queue in schedules:
                for prefix, tail in rear_replays:
                    schedule = [*queue, *((DT, a) for a in prefix),
                                (horizon - delay - len(prefix) * DT, tail)]
                    motion = _LongitudinalMotion.strong_brake(
                        ego.v0, schedule, brake, speed_cap=speed_cap)
                    continuing.append(motion)
            margins = _monitor_rear_margins(obs, config, continuing, self._prior_rear_history)
            if len(margins) != len(continuing) or not all(math.isfinite(m) and m >= 0. for m in margins):
                return False
            if not ahead:
                return True
            switch_bank = _release_switch_bank(scene, continuing, targets, lag)
            if not switch_bank:
                return False
            margins = _release_rear_margins(obs, config, continuing, switch_bank, self._prior_rear_history)
            return len(margins) == sum(map(len, switch_bank)) and all(math.isfinite(m) and m >= 0. for m in margins)
        rear_profiles = [_rear_monitor_motion(obs, config, tail, prefix, schedule=queue, speed_cap=speed_cap)
                         for queue in schedules for prefix, tail in rear_replays]
        if ahead:
            for queue in schedules:
                motion = _scheduled_motion(obs, delay, list(queue), accels[-1], accels[:-1],
                                           command_start=0., horizon=horizon, speed_cap=speed_cap)
                rear_profiles.extend(_release_stop(motion, at, brake, brake, 0.) for at in switches)
        margins = _monitor_rear_margins(obs, config, rear_profiles, self._prior_rear_history)
        return len(margins) == len(rear_profiles) and all(math.isfinite(m) and m >= 0. for m in margins)

    def _recovery_lane_ok(self, ego, prep):
        if self.enable_v52_shared_profile:
            gain = self._owned_front_stop_decel(prep)
            if gain is not None:
                ego = replace(ego, max_decel=gain)
        return recovery_lane_ok(ego)

    def _lane_check(self, obs, scene, prep, recovering_lateral):
        """Check the preparation offered this tick, including its first command."""
        if prep is not None and (prep.revision is not None or prep.lateral_dropped
                                 or (prep.execution_envelope is not None and prep.effective_lateral)):
            ego = scene.ego if scene else _ego_envelope(
                obs.ego, self.config, self.lane_verifier_version, side_blocked=bool(obs.visible_side_tracks))
            if prep.lateral_dropped:
                return self._recovery_lane_ok(ego, prep)
            # With no front locus, verify the lane against the original clock.
            if scene is None:
                scene = SceneGeometry(ego, CorridorObstacle(0., 1., -1., 1.), T=_HORIZON)
            elapsed = (obs.decision_ns - prep.start_ns) / 1e9
            return (revised_lane_ok(scene, prep, elapsed, conditional_recovery=self.conditional_recovery,
                                    use_executable_profile=self.enable_v52_shared_profile,
                                    front_stop_decel=self._owned_front_stop_decel(prep),
                                    side_clear_fn=lambda s: _swept_clear(obs, ego, s))
                    and (not recovering_lateral or self._recovery_lane_ok(ego, prep)))
        owned = prep is not None and prep.effective_lateral != 0.
        if self.lane_verifier_version != "actual_v1" or not (owned or recovering_lateral):
            return True
        if not _has_lane_geometry(obs.ego):
            return False
        ego = scene.ego if scene else _ego_envelope(
            obs.ego, self.config, self.lane_verifier_version, side_blocked=bool(obs.visible_side_tracks))
        if owned:
            elapsed = (obs.decision_ns - prep.start_ns) / 1e9
            schedule = dict(initial_accel=prep.a0, override_s=prep.override_s,
                            continuation_mode=prep.continuation_mode,
                            conditional_recovery=self.conditional_recovery)
            fits = (committed_lane_ok(scene, prep.contract, elapsed, prep.y0, **schedule) if scene else
                    _committed_lane_ok(ego, _HORIZON, prep.contract, elapsed, prep.y0, **schedule))
            if not fits:
                return False
        return not recovering_lateral or self._recovery_lane_ok(ego, prep)

    def _front_solid_check(self, obs, scene, prep):
        """Veto demonstrated front contact even when a different leaf now routes."""
        if not self.common_monitor or prep is None:
            return True
        if self._use_arrival and self._arrival_state.loci:
            if scene is None:
                scene = self._protection_scene(obs, None)
        elif self.machine.phase not in (ManeuverPhase.PREPARING, ManeuverPhase.COMMITTED):
            return True
        if scene is None:
            return True
        elapsed = (obs.decision_ns - prep.start_ns) / 1e9
        stop_decel = self._owned_front_stop_decel(prep)
        legacy_scene = None
        if self.enable_owned_revision or self.enable_protective_handoff:
            if (self._use_arrival or prep.execution_envelope is not None or self.arm != "HEGEL_TREE"
                    or prep.revision is not None or prep.lateral_dropped):
                return revised_front_contact(
                    scene, prep, elapsed, conditional_recovery=self.conditional_recovery,
                    use_executable_profile=self.enable_v52_shared_profile, **self._front_stop_options(stop_decel),
                    **self._arrival_options(stop_decel),
                    extra_front_obstacles=_extra_front_obstacles(obs, self.previous, scene)) is False
            # Certify the unrevised tree suffix with T1's configured geometry.
            # The revision bank and shared monitor keep the measured box.
            if scene.ego.lane_verifier_version != self.lane_verifier_version:
                legacy_scene = observation_to_scene_geometry(
                    obs, self.config, follower_tail=self.follower_tail, previous=self.previous,
                    rear_mode=self.rear_mode, lane_verifier_version=self.lane_verifier_version)
                legacy_scene = replace(legacy_scene, rear=scene.rear, additional_rears=scene.additional_rears)
        contact = committed_front_contact(
            legacy_scene or scene, prep.contract, elapsed, prep.a0, prep.y0, prep.override_s,
            continuation_mode=prep.continuation_mode, conditional_recovery=self.conditional_recovery,
            **self._front_stop_options(stop_decel))
        if contact is not None:
            return not contact
        if prep.continuation_mode != "STOP":
            # A restarted STOP row cannot certify a different owned suffix.
            return elapsed >= prep.handback_s
        # An immediate row restarts the quintic. Only use it when the owned
        # suffix could not be evaluated. Unresolved rows carry a sentinel -inf.
        fallback_scene = legacy_scene or scene
        row = self._immediate.get(prep.contract.contract_id)
        if legacy_scene is not None or (row is None and self.enable_v5_unified_initiation):
            # The cached rows may use a different box or omit an owned yield contract.
            contracts = (self.grid[0], prep.contract)
            library = build_nested_delay_library(
                fallback_scene, contracts=contracts, delays=(0.,), **self._library_physics(stop_decel))
            library = _side_filtered(library, obs, ego=fallback_scene.ego if self.common_monitor else None,
                                     contracts_by_id={q.contract_id: q for q in contracts})
            row = library.evaluations[1]
        if fallback_scene.ego.lane_verifier_version == "legacy":
            self._legacy_stop_fallback = True
        if row is None or row.status != Feasibility.PHYSICALLY_INFEASIBLE:
            return True
        return row.front_margin >= 0. and row.reason not in ("front", "occluder", "solid", "benign_solid")

    def _executable_stop_clear(self, obs, scene, command, *, include_hidden: bool = True,
                               front_stop_decel: float | None = None, recovery_bounds=None,
                               low_speed_brake_threshold_mps: float = 0.0):
        """Reserve a straight emergency stop after the queue and this exact command tick."""
        if scene is None and not obs.visible_front_tracks and not self._hidden_sweeps():
            return True
        fast, slow = self._v42_delay_bounds(obs)
        horizon = _v42_sweep_horizon(obs, self.previous, self.config, fast, scene, include_hidden=include_hidden,
                                     low_speed_brake_threshold_mps=low_speed_brake_threshold_mps,
                                     front_stop_decel=front_stop_decel, bounds=recovery_bounds, v52=self._v52_enabled)
        margin, = self._executable_front_margins(
            obs, scene, (_command_accel(command, self.config),), fast, slow,
            horizon=horizon, include_hidden=include_hidden, stop_only=True, front_stop_decel=front_stop_decel,
            low_speed_brake_threshold_mps=low_speed_brake_threshold_mps,
            extra_front_obstacles=_extra_front_obstacles(obs, self.previous, scene) if scene else (),
            recovery_bounds=recovery_bounds)
        return margin > _ROUND_OFF_M

    def _protective_front_checks(self, obs, scene, base, targets, *, front_stop_decel: float | None = None,
                                 low_speed_brake_threshold_mps: float = 0.0):
        """Require visible clearance and a better executable stop at the crossing."""
        fast, slow = self._v42_delay_bounds(obs)
        options = dict(front_stop_decel=front_stop_decel, low_speed_brake_threshold_mps=low_speed_brake_threshold_mps)
        visible = self._executable_front_margins(
            obs, scene, targets, fast, slow, include_hidden=False,
            horizon=_v42_sweep_horizon(obs, self.previous, self.config, fast, scene,
                                       **options, v52=self._v52_enabled),
            **options,
            extra_front_obstacles=_extra_front_obstacles(obs, self.previous, scene))
        # Compare one command tick followed by the same emergency stop.
        # Holding throttle until the rear bumper clears a future crossing
        # would credit BASE for accelerating through the pedestrian's path.
        # V5 compares near-face clearance even when both stops overshoot the midpoint.
        baseline, *hidden = self._executable_front_margins(
            obs, scene, (_command_accel(base, self.config), *targets), fast, slow,
            horizon=_v42_sweep_horizon(obs, self.previous, self.config, fast, scene, include_hidden=True,
                                       **options, v52=self._v52_enabled),
            include_hidden=True, hidden_only=True, stop_only=True, **options,
            stop_before_only=front_stop_decel is not None)
        return [clear > _ROUND_OFF_M and math.isfinite(baseline) and math.isfinite(margin)
                and margin > baseline + _ROUND_OFF_M
                for clear, margin in zip(visible, hidden, strict=True)]

    def _accept_handoff(self, mode, prep, command, margin):
        self.rear_feasible = True
        self.rear_margin_m = margin if math.isfinite(margin) else None
        self.rear_min_gap_m = margin + self.config.rear_buffer_m + .1 if math.isfinite(margin) else None
        return mode, prep, command

    def _without_shift(self, obs, base, command, stale_lidar):
        steer = base.steer if not stale_lidar and self._side_clear(obs, base.steer) else 0.
        return replace(command, steer=steer)

    def _owned_command(self, obs, scene, prep, base, *, average_anchor=True):
        # Consecutive issues are one tick apart, even under delayed feedback.
        # Only seed from real feedback if no command has been issued yet.
        previous = self._v42_last_issued_accel
        if previous is None and self._queued_accels:
            previous = _command_accel(self.last_applied, self.config)
        brake_gain = self._owned_front_stop_decel(prep)
        # Standard V5_full preparations keep the nominal V4.2 reference through revisions.
        use_physical_gain = self.enable_v52_shared_profile or not (
            self._v5_fallback_mode() and prep.contract.delta_v <= 3.)
        gain = (self._v5_last_issued_gain
                if self._v42_last_issued_accel is not None and self._v5_last_issued_gain is not None
                else brake_gain)
        if use_physical_gain and previous is not None and gain is not None and gain < self.config.ego_brake_mps2:
            previous = _weak_accel(previous, gain / self.config.ego_brake_mps2)
        return prep.command(obs, base, self.config, average_anchor=average_anchor,
                            prev_accel=previous, brake_gain=brake_gain,
                            j_max=scene.ego.j_max if scene else KinematicEnvelope().j_max)

    def _arrival_wait_limit(self, obs, scene, command, gain, *, profile):
        """Check the proposed revision waits against the hidden STOP reserve."""
        config = self.config
        fast, _ = self._v42_delay_bounds(obs)
        fifo = self._front_delay_schedule(obs, fast, gain / config.ego_brake_mps2)
        waits = (.25, .5)
        prefix = np.diff(profile.v(np.arange(round(.5 / DT) + 1) * DT)) / DT
        prefix[0] = 3. * command.throttle - gain * command.brake
        # Both arms reserve the same wait before spending the last revision.
        sweeps = self._hidden_sweeps()
        horizon = _arrival_horizon(_v42_stop_horizon(obs, config, fast, **self._front_stop_options(gain)),
                                   sweeps, scene.ego)
        motions = [_scheduled_motion(obs, config.ego_delay_s, list(fifo), -gain, prefix[:round(delay / DT)],
                                     max_decel=config.ego_brake_mps2,
                                     low_speed_brake_threshold_mps=self._stop_threshold(gain),
                                     command_start=config.ego_delay_s, horizon=horizon) for delay in waits]
        margins = _monitor_front_margins(
            obs, self.previous, scene, motions, config=config, v42_monitor=True, hidden_only=True,
            hidden_sweeps=sweeps, allow_hidden_rolling=False, horizon=horizon)
        safe = 0.
        for delay, margin in zip(waits, margins, strict=True):
            if not margin > _ROUND_OFF_M:
                break
            safe = delay
        return safe

    def _replacement_clear(self, obs, scene, prep, base, monitor_obs):
        """Validate a staged revision with the actual pedal and both FIFOs.

        The original preparation and owner still govern this tick if any of
        these checks fail. A rejected proposal cannot publish rear diagnostics.
        """
        command = self._owned_command(obs, scene, prep, base)
        if not _fresh(obs, "lidar") and (command.steer or prep.effective_lateral):
            return False
        if not all(self._side_clear(obs, shift) for shift in (
                prep.effective_lateral, command.steer, command.steer - base.steer)):
            return False
        if self.lane_verifier_version == "actual_v1" and command.brake == 1.:
            command = self._without_shift(obs, base, command, not _fresh(obs, "lidar"))
        if not (self._lane_check(obs, scene, prep, False) and self._front_solid_check(obs, scene, prep)
                and self._executable_stop_clear(obs, scene, command, include_hidden=False,
                                               **self._front_stop_options(self._owned_front_stop_decel(prep)))):
            return False
        rear = self.rear_min_gap_m, self.rear_margin_m, self.rear_feasible
        try:
            if not self._command_rear_check(obs, scene, prep, command):
                return False
        finally:
            self.rear_min_gap_m, self.rear_margin_m, self.rear_feasible = rear
        due = (scene.occluder is not None and self._owned_front_stop_decel(prep) is not None
               and prep.stop_due(obs, self.config) and command.throttle > 0.)
        selected, monitor = self._shared_predictive_monitor(
            monitor_obs, base, command, scene, prep, include_hidden=due)
        return selected == command and not monitor["unresolved_conflict"]

    def _revision_bank(self, obs, scene, prep, elapsed, allowed, base, gain, *,
                       yield_bank, escalate_yield, check_wait):
        options = self._arrival_options(gain)
        if check_wait and options:
            options["max_hidden_wait_s"] = self._arrival_wait_limit(
                obs, scene, self._owned_command(obs, scene, prep, base), gain,
                profile=combined_profile(scene, prep, elapsed))
        if self.enable_v52_shared_profile:
            options["use_executable_profile"] = True
        return evaluate_owned_revision_bank(
            scene, prep, elapsed, allowed, leaf_path=self.authority_path, prior=self.front_prior_score,
            thresholds=self._active_thresholds, revision_cost=self.revision_cost,
            allow_yield_bank=yield_bank, allow_v5_yield_escalation=escalate_yield,
            **self._front_stop_options(gain if prep.contract.delta_v > 3. or self.enable_v52_shared_profile else None),
            owned_continuation_mode=prep.continuation_mode,
            extra_front_obstacles=_extra_front_obstacles(obs, self.previous, scene),
            conditional_recovery=self.conditional_recovery,
            side_clear_fn=lambda s: _swept_clear(obs, scene.ego, s), **options)

    def _handoff_eligible(self, prep, front_ok, rear_ok):
        # C01 has no revision bank. Both arms require a longitudinal veto.
        # A restarted legacy STOP alone does not prove owned suffix contact.
        return ((prep.execution_envelope is not None or prep.revision is not None
                 or (self.enable_v5_locus_latch and prep.contract.delta_v > 3.)
                 or not self.enable_owned_revision)
                and (not rear_ok or (not front_ok and not self._legacy_stop_fallback)))

    def _protective_handoff(self, obs, base_plan, scene, prep, *, front_ok, rear_ok, side_ok, lane_ok):
        """Verify a straight continuation independently of the vetoed preparation."""
        if not self._handoff_eligible(prep, front_ok, rear_ok):
            return None
        if not all(_fresh(obs, sensor) for sensor in ("front", "speed", "rear")):
            return None
        config = self.config
        if self.lane_verifier_version == "actual_v1" and not _has_lane_geometry(obs.ego):
            return None
        ego = scene.ego if scene else _ego_envelope(
            obs.ego, config, self.lane_verifier_version, side_blocked=bool(obs.visible_side_tracks))
        if not self._recovery_lane_ok(ego, prep):
            return None
        front_stop_decel = self._owned_front_stop_decel(prep)
        stop_options = self._front_stop_options(front_stop_decel)
        straight = self._without_shift(obs, base_plan, base_plan, not _fresh(obs, "lidar"))
        if prep.effective_lateral and not (lane_ok and side_ok) and not prep.stop_due(obs, config):
            longitudinal = replace(prep, lateral_dropped=True)
            command = self._owned_command(obs, scene, longitudinal, straight)
            if (self._side_clear(obs, command.steer) and self._front_solid_check(obs, scene, longitudinal)
                    and self._executable_stop_clear(obs, scene, command, **stop_options)):
                previous = self.rear_min_gap_m, self.rear_margin_m, self.rear_feasible
                if self._command_rear_check(obs, scene, longitudinal, command):
                    return "KEEP_LONGITUDINAL", longitudinal, command
                # Failed alternatives must not replace the owned rear diagnostics.
                self.rear_min_gap_m, self.rear_margin_m, self.rear_feasible = previous

        if scene is None:
            return None
        owned_command = None
        if self._use_arrival and not front_ok and prep.protective_decel_mps2 is None:
            owned_command = self._owned_command(obs, scene, prep, Command(1., 0., 0.))
        dv = prep.contract.delta_v + (prep.revision.delta_v if prep.revision else 0.)
        floor = max(0., prep.v0 - dv)
        queued_dv = self._queued_braking_dv(obs, brake_gain=front_stop_decel)
        banks = []
        # A failed early preview cannot disable a separately verified handoff.
        # A finished preparation cannot restart braking via the straight
        # bank either. Keep independent relief for a rear veto available.
        if not front_ok and (owned_command is None or owned_command.throttle == 0.):
            targets = (-1.5, -3., -4.5)
            if prep.execution_envelope is not None:
                # These targets are already in upper-gain acceleration units.
                limit = min(0., (floor - (obs.ego["speed_mps"] + queued_dv)) / DT)
                targets = tuple(max(a, limit) for a in targets)
            banks.append(("BOUNDED_DECEL", targets))
        if not rear_ok:
            banks.append(("YIELD_RELEASE", (0., -.5, -1.)))
        fast, slow = self._v42_delay_bounds(obs)
        horizon = _v42_sweep_horizon(obs, self.previous, config, fast, scene, include_hidden=True,
                                     **stop_options, v52=self._v52_enabled)
        for mode, targets in banks:
            # _limit_accel can retain stronger base braking. Check the exact
            # command that will be sent, including that brake and the queue.
            commands = [_limit_accel(straight, max(a, -config.ego_brake_mps2), config) for a in targets]
            accels = [_command_accel(c, config) for c in commands]
            front = self._executable_front_margins(
                obs, scene, accels, fast, slow, horizon=horizon, include_hidden=True, **stop_options,
                extra_front_obstacles=_extra_front_obstacles(obs, self.previous, scene))
            rear = _executable_rear_margins(obs, config, accels, slow, self._prior_rear_history,
                                            *self._v42_rear_fifos(), **self._rear_options())
            # Only the no-overlap and no-follower sentinels may be unbounded.
            # An unsettled continuous follower (-inf) invalidates the bank.
            if (any(not math.isfinite(x) and x != math.inf for x in front)
                    or any(not math.isfinite(x) and (x != math.inf or obs.visible_rear_tracks) for x in rear)):
                return None
            for command, clearance, margin in zip(commands, front, rear, strict=True):
                if clearance > _ROUND_OFF_M and margin >= 0.:
                    return self._accept_handoff(mode, None, command, margin)

        # No strictly clear continuation. Only an active brake may trade
        # a remaining *virtual* crossing deficit for an improved stop.
        if (front_ok or not rear_ok or not lane_ok or (scene.occluder is None and not self._hidden_sweeps())
                or scene.obstacle is None
                or not _fresh(obs, "lidar")
                or not self._side_clear(obs, straight.steer)):
            return None
        if prep.protective_decel_mps2 is None:
            # BASE braking cannot grant longitudinal authority to a lateral
            # shift or make a coasting preparation appear to be braking.
            if not (prep.contract.delta_v > 0. or (prep.revision and prep.revision.delta_v > 0.)):
                return None
            if owned_command is None:
                owned_command = self._owned_command(obs, scene, prep, Command(1., 0., 0.))
            gain = front_stop_decel or config.ego_brake_mps2
            if 3. * owned_command.throttle - gain * owned_command.brake >= -.5:
                # A jerk-limited issue can still be weak when the active
                # crossing has already consumed the queued emergency stop.
                if not (self._use_arrival and owned_command.throttle == 0.
                        and owned_command.brake > 0. and self._hidden_sweeps()
                        and not self._executable_stop_clear(obs, scene, owned_command, **stop_options)):
                    return None
        options = []
        # When the speed floor exhausts the STOP reserve, retain ownership
        # of an emergency pedal for one tick. Re-test the original floor on
        # the next observation so braking can relax as soon as it is safe.
        if self._v52_enabled and prep.protective_decel_mps2 is not None:
            hold = prep.command(obs, straight, config, queued_dv=queued_dv, brake_gain=front_stop_decel)
            if hold.brake < .9 and not self._executable_stop_clear(
                    obs, scene, hold, include_hidden=True, **stop_options):
                emergency = replace(straight, throttle=0., brake=1.)
                if (self._executable_stop_clear(obs, scene, emergency,
                                                include_hidden=self._use_arrival, **stop_options)
                        and self._command_rear_check(obs, scene, prep, emergency)):
                    return "BOUNDED_DECEL", prep, emergency
                return None
        for target in (-5., -4.5, -3.5, -2.5):
            bounded = replace(prep, lateral_dropped=True, speed_floor_mps=floor,
                              protective_decel_mps2=max(target, -config.ego_brake_mps2))
            command = bounded.command(obs, straight, config, queued_dv=queued_dv, brake_gain=front_stop_decel)
            options.append((bounded, command))
        if (self._use_arrival and self._hidden_sweeps() and options[0][1].brake < .9
                and not self._executable_stop_clear(obs, scene, options[0][1], **stop_options)):
            # On entry the floor may clip every target. Test a one-tick
            # emergency against the same visible, hidden and rear checks.
            emergency = replace(straight, throttle=0., brake=1.)
            if self._executable_stop_clear(obs, scene, emergency, **stop_options):
                options.append((options[0][0], emergency))
        accels = tuple(_command_accel(cmd, config) for _, cmd in options)
        safe = self._protective_front_checks(obs, scene, straight, accels, **stop_options)
        rear = _executable_rear_margins(obs, config, accels, slow, self._prior_rear_history,
                                        *self._v42_rear_fifos(), **self._rear_options())
        for (bounded, command), clear, margin in zip(options, safe, rear, strict=True):
            if clear and margin >= 0. and (math.isfinite(margin) or not obs.visible_rear_tracks):
                # Do not re-admit a floor-limited command just vetoed below.
                if (self._v52_enabled and command.brake < .9
                        and not self._executable_stop_clear(obs, scene, command, include_hidden=True, **stop_options)):
                    continue
                return self._accept_handoff("BOUNDED_DECEL", bounded, command, margin)
        return None

    def evaluate(self, observation, base_plan, *, controller_memory_digest=None):
        if not self._record_step_timing:
            return self._evaluate_step(observation, base_plan, controller_memory_digest=controller_memory_digest)
        start = perf_counter_ns()
        self.last_step_timing = None
        self._step_timing = dict(tree_route_ms=0., library_ms=0., monitor_ms=0.)
        try:
            receipt = self._evaluate_step(observation, base_plan, controller_memory_digest=controller_memory_digest)
            self._step_timing["total_step_ms"] = (perf_counter_ns() - start) / 1e6
            self.last_step_timing = self._step_timing
            return receipt
        finally:
            self._step_timing = None

    def _evaluate_step(self, observation, base_plan, *, controller_memory_digest=None):
        obs = observation
        state = dict(schema=SCHEMA_VERSION, settings=self.settings_digest,
                     memory_before=controller_memory_digest)
        if self.arm == "B0":
            return self._offer(obs, base_plan, base_plan, base_plan, "base", "BYPASSED", state)
        self._clear_telemetry()
        v42 = self.enable_owned_revision or self.enable_protective_handoff
        monitor_obs = obs
        if self._use_arrival:
            self._update_arrival_locus(obs)
            state["v52_arrival"] = asdict(self._arrival_state)
            if self._r8_enabled:
                state["prior_recovery_certificate"] = (
                    asdict(self._recovery_certificate) if self._recovery_certificate else None)
        if self.enable_track_memory or self.enable_v5_hidden_physics or self.enable_v52_early_handback or self._r8_enabled:
            dt = (obs.decision_ns - self.previous.decision_ns) * 1e-9 if self.previous is not None else DT
            if self.enable_track_memory or self.enable_v52_early_handback or self._r8_enabled:
                ghosts = self._update_track_memory(obs, dt)
                state["v5_track_memory"] = self._track_memory
                if ghosts and not obs.visible_rear_tracks:
                    monitor_obs = replace(obs, visible_front_tracks=obs.visible_front_tracks + ghosts)
            if self.enable_v5_hidden_physics:
                self._update_brake_decel(obs, dt)
                state["v5_brake_window"] = tuple(self._v5_brake_window)
                state["v5_measured_brake_decel"] = self._measured_brake_decel
                state["v5_measured_brake_gear"] = self._measured_brake_gear
        brake_gain = self._front_stop_decel() if self.enable_v5_hidden_physics else None
        if self.enable_v52_shared_profile:
            brake_gain = self._owned_front_stop_decel(self.preparation)
            state.update(owner_epoch=self._owner_epoch, v52_brake_samples=tuple(self._v52_brake_samples),
                         recovery_envelope=asdict(self._recovery_envelope) if self._recovery_envelope else None)
        degraded_brake = brake_gain is not None
        latch_active = self.enable_v5_locus_latch and (not self.enable_v5_hidden_physics or degraded_brake)
        if self.enable_v5_locus_latch or self.enable_v5_hidden_physics:
            self._observe_locus(obs)
            if not latch_active:
                self._locus_veto_latched = False
        if not degraded_brake:
            self._v5_degraded_monitor_latched = False
        sensors_fresh = all(_fresh(obs, sensor) for sensor in ("front", "speed", "rear"))
        stale_lidar = v42 and not _fresh(obs, "lidar")
        predictive = self.monitor_version == "predictive_v1" or self._use_v42_fifos
        if predictive or self.conditional_recovery:
            state["queued_accels"] = tuple(self._queued_accels)
        if self.arm == "B0_emg" and not predictive:
            self.hard_stop_rear_gap_m = self._rear_gap(obs)
            self.emergency_active = _imminent_visible_threat(monitor_obs, self.previous, self.config)
            command = replace(base_plan, throttle=0., brake=1.) if self.emergency_active else base_plan
            reason = "visible_emergency" if self.emergency_active else "base"
            state.update(previous_front=asdict(self.previous) if self.previous else None)
            self.previous = obs
            return self._offer(obs, base_plan, command, command, reason, "BYPASSED", state)
        tensor = self._record_front(obs)
        features, ttc = _features(obs)
        self.front_prior_score = self._prior(features, tensor)
        owned = self.machine.phase in (ManeuverPhase.PREPARING, ManeuverPhase.COMMITTED)
        scene = self._decision_scene(obs, self.previous, owned=owned)
        if self.rear_mode == "candidate_conditioned" or predictive:
            scene = self._record_rear(obs, scene)
            state["rear_history"] = self._prior_rear_history
        guard = "ACTIVE" if scene else "OUT"
        if self.guard:
            category = ("visible",) if features["visible"] else ("occluded",) if scene else ("none",)
            guard, self.active_region, _ = self.guard.assess(category, features, self.active_region)
        heuristic = self.policy in _HEURISTIC and not self.action_consistent
        if self.arm == "B0_emg":
            candidate = None
        elif heuristic:
            candidate = self._heuristic(obs, features)
            guard = "ACTIVE" if candidate else "OUT"
        else:
            candidate = self._lattice(obs, scene, guard, ttc)
        uses_prior = (self.action_consistent or self.policy in _GUARDED + _UNGUARDED_G6
                      or self.policy in ("B3", "G1", "G4"))
        if self.route_status == "UNSUPPORTED_LEAF_PASS":
            self.trigger_reason = "unsupported_leaf"
        elif self.require_full_history and uses_prior and not self.history_ready:
            self.trigger_activate = False
            self.trigger_status, self.trigger_reason = "PASS", "history_not_ready"
            candidate = None
        elif (self.common_monitor or v42) and not sensors_fresh:
            self.trigger_activate = False
            self.trigger_status, self.trigger_reason = "PASS", "stale_observation"
            candidate = None
        elif self.trigger_activate:
            self.trigger_status = "ACTIVATE"

        scene = self._protection_scene(obs, scene)
        # The worker reports insufficient leaf support as OUT in the receipt.
        # It ends the start window without cancelling an owned maneuver.
        command_guard = "OUT" if self.route_status == "UNSUPPORTED_LEAF_PASS" else guard
        if command_guard != "ACTIVE":
            self._handoff_rearm_required = False
        machine = self.machine
        if latch_active and self._locus_veto_latched and machine.phase == ManeuverPhase.BASE:
            clear_row = self._immediate.get(candidate.contract_id) if candidate is not None else None
            if (clear_row is not None and degraded_brake and self.enable_v5_unified_initiation
                    and self.enable_owned_revision and candidate.delta_v <= 3. and scene is not None):
                # Standard initiation uses nominal scores. Recheck only the proposed STOP for rearm.
                check_lib = self._verified_library(obs, scene, contracts=(self.grid[0], candidate),
                                                   front_stop_decel=brake_gain)
                clear_row = next((r for r in check_lib.evaluations
                                  if r.delay_s == 0. and r.contract_id == candidate.contract_id), None)
            if (clear_row is not None and clear_row.status == Feasibility.FEASIBLE
                    and clear_row.continuation_mode == "STOP" and clear_row.front_margin > 0.):
                self._locus_veto_latched = False
            else:
                self.trigger_activate = False
                self.trigger_status, self.trigger_reason = "PASS", "locus_latched"
                candidate = None
        elif self._handoff_rearm_required and machine.phase == ManeuverPhase.BASE:
            if candidate is not None:
                self.trigger_activate = False
                self.trigger_status, self.trigger_reason = "PASS", "handoff_cooldown"
                candidate = None

        # Commit the duration and reference once. A later trigger miss does
        # not reset progress or cancel an already selected safe maneuver.
        prep = self.preparation
        if machine.phase == ManeuverPhase.BASE and candidate and guard == "ACTIVE":
            ego = obs.ego
            row = self._immediate.get(candidate.contract_id)
            override_s = None
            if row and self.rear_mode == "candidate_conditioned" and math.isfinite(row.reveal_time):
                override_s = row.reveal_time + scene.ego.sigma + scene.ego.rho
            prep = _Preparation(candidate, obs.decision_ns, ego["speed_mps"],
                                ego["accel_mps2"] if not heuristic else 0.,
                                ego["lateral_offset_m"], override_s=override_s,
                                continuation_mode=row.continuation_mode if row else "STOP",
                                handback_s=row.handback_s if row else _HORIZON)
        if self.enable_v52_shared_profile and prep is not None and prep.execution_envelope is None:
            # A first grant has no owner at the start of this tick.
            brake_gain = self._owned_front_stop_decel(prep)
            mode = ("extended_fallback" if prep.contract.delta_v > 3. else
                    "degraded_escalated" if self._measured_weak() else "nominal")
            prep = self._with_envelope(prep, brake_gain, mode)
            degraded_brake = brake_gain is not None
        if (prep and self.rear_mode == "candidate_conditioned" and prep.braking_ns is None
                and _fresh(obs, "speed")):
            previous = self.previous
            speed_drop = (previous and previous.decision_ns >= prep.start_ns and _fresh(previous, "speed")
                          and obs.decision_ns - previous.decision_ns == _TICK_NS
                          and previous.ego["speed_mps"] - obs.ego["speed_mps"] >= .5 * DT)
            if obs.ego["accel_mps2"] <= -.5 or speed_drop:
                prep = replace(prep, braking_ns=obs.decision_ns)
        extended_owned = prep is not None and prep.contract.delta_v > 3.
        degraded_standard = (self.enable_v52_shared_profile and degraded_brake and prep is not None
                             and not extended_owned and prep.protective_decel_mps2 is None
                             and prep.revision is None)
        pending_revision = None
        prior_certificate = self._recovery_certificate if self._r8_enabled else None
        was_capped = prior_certificate is not None
        capped_duty = self.enable_v52_certified_recovery and any(
            d.active and d.guard_deadline_ns is not None for d in self._obligations.values())
        if (not was_capped and self.enable_owned_revision and self.arm == "HEGEL_TREE" and owned and prep is not None
                and prep.revision is None and prep.protective_decel_mps2 is None
                and self.tree and self.tree.ownership.revision_count < 1
                and guard == "ACTIVE" and self.route_status == "REQUEST" and self._bound and scene is not None
                and sensors_fresh
                and (not self.require_full_history or self.history_ready)):
            elapsed = (obs.decision_ns - prep.start_ns) / 1e9
            # A weak KEEP can require a stronger authorized FIRM yield even
            # when the original tree requested only a standard preparation.
            escalate_standard = degraded_standard and (
                not self._front_solid_check(obs, scene, prep)
                or not combined_profile_extrema(combined_profile(
                    scene, prep, elapsed, use_executable_profile=True, front_stop_decel=brake_gain
                )).ok(scene.ego, brake_limit=brake_gain))
            escalate_yield = (self.enable_v5_unified_initiation and extended_owned) or escalate_standard
            yield_bank = self.revision_yield_bank or escalate_standard
            # KEEP and ordinary strengthening retain nominal authority. Only
            # open a second bank when neither has an immediate feasible row.
            fallback_gain = (self._front_stop_decel() if self.enable_v52_shared_profile and yield_bank
                             and not extended_owned and brake_gain is None else None)
            fallback_escalate = escalate_yield or prep.contract.delta_v < 3.
            allowed = tuple(q for i, q in enumerate(self.grid[1:])
                            if self.mask & (1 << i) and not (prep.lateral_dropped and q.lateral)
                            and (is_strengthening(prep.contract, q)
                                 or (yield_bank and is_yield_authority(
                                     prep.contract, q, allow_v5_yield_escalation=escalate_yield
                                     or (fallback_gain is not None and prep.contract.delta_v < 3.)))))
            if allowed and elapsed < min(scene.T - scene.ego.sigma, prep.handback_s):
                revision_gain = brake_gain
                decision = self._revision_bank(
                    obs, scene, prep, elapsed, allowed, base_plan, revision_gain,
                    yield_bank=yield_bank and fallback_gain is None, escalate_yield=escalate_yield,
                    check_wait=escalate_standard)
                if (fallback_gain is not None and decision.complete and decision.best_eval is None
                        and decision.keep_eval.status != Feasibility.FEASIBLE
                        and any(q.delta_v == 3. for q in allowed)):
                    revision_gain = fallback_gain
                    decision = self._revision_bank(
                        obs, scene, prep, elapsed, allowed, base_plan, revision_gain,
                        yield_bank=True, escalate_yield=fallback_escalate, check_wait=True)
                self._revision_decision = decision
                if not self._revision_decision.complete:
                    self.trigger_status, self.trigger_reason, self.trigger_activate = "PASS", "SEARCH_UNRESOLVED", False
                if self._revision_decision.activate:
                    revision = self._revision_decision.overlay
                    replacement = replace(prep, revision=revision, continuation_mode=revision.continuation_mode,
                                          handback_s=revision.handback_s)
                    if self.enable_v52_shared_profile:
                        mode = ("degraded_escalated" if degraded_standard or (
                                    not extended_owned and prep.contract.delta_v + revision.delta_v > 3.)
                                else prep.execution_envelope.authority_mode)
                        replacement = self._with_envelope(replacement, revision_gain, mode)
                        if self._replacement_clear(obs, scene, replacement, base_plan, monitor_obs):
                            pending_revision = replacement
                            prep = replacement
                            degraded_brake = self._owned_front_stop_decel(prep) is not None
                    else:
                        prep = replacement
                        self.owner_leaf = self.tree.ownership.revise(self.authority_path, max_revisions=1)
                        self.revision_applied = True
        # A bounded hold may outlive its clock while the van is still ahead.
        bounded = owned and prep is not None and prep.protective_decel_mps2 is not None
        timer_complete = bool(prep and obs.decision_ns - prep.start_ns >= prep.handback_s * 1e9
                              and not heuristic)
        releasing = self.enable_v52_early_handback and (
            (owned and prep is not None) or machine.phase in (ManeuverPhase.RECOVERING, ManeuverPhase.PHYSICAL_FALLBACK))
        releasing = releasing or (was_capped and not self._hidden_sweeps())
        preview_ok = releasing and self._preview_early_handback(
            obs, base_plan, scene, prep, guard=guard, monitor_obs=monitor_obs)
        cert = None
        if self.enable_v52_certified_recovery:
            if not preview_ok and pending_revision is None:
                cert = self._certify_recovery(obs, scene, prep, base_plan)
            self._recovery_certificate = cert
        complete = preview_ok or (timer_complete and cert is None and not was_capped and not capped_duty)
        if releasing:
            state.update(v52_release_clear=preview_ok, recovery_floor_mps=self._recovery_floor)
        owned_brake_gain = self._owned_front_stop_decel(prep)
        owned_degraded_brake = owned_brake_gain is not None
        stop_options = self._front_stop_options(owned_brake_gain) if owned_degraded_brake else {}
        hidden_crossing = (self._r8_enabled or not (preview_ok and not obs.visible_front_tracks)) and (
            bool(self._hidden_sweeps()) or (
                scene is not None and scene.occluder is not None and scene.obstacle is not None))
        clear_approach = ((self._use_arrival or self.enable_v52_early_handback)
                          and hidden_crossing and sensors_fresh and not stale_lidar
                          and _front(monitor_obs)[0] is None and not any(t["age_ticks"] for t in self._track_memory))
        virtual_only = self._use_arrival and clear_approach
        floor_release = False
        matched_hold = False
        if bounded:
            # A matching BASE command (including coast) cannot strictly
            # improve the hidden margin. Verify the handback ramp instead.
            bounded_command = prep.command(obs, base_plan, self.config,
                                           queued_dv=self._queued_braking_dv(obs, brake_gain=owned_brake_gain),
                                           brake_gain=owned_brake_gain)
            matched_hold = scene is not None and scene.occluder is not None and bounded_command == base_plan
            floor_release = virtual_only and timer_complete and (matched_hold or (
                prep.speed_floor_mps is not None and obs.ego["speed_mps"] <= prep.speed_floor_mps))
            # The hidden crossing is still ahead at the van's rear bumper.
            complete = complete or scene is None or scene.occluder is None or matched_hold
            if virtual_only and bounded_command.brake > 0. and not matched_hold and not floor_release:
                # A timer alone cannot retire an active brake above the floor.
                complete = False
            if (self._v52_enabled and complete and hidden_crossing and not preview_ok
                    and not self._executable_stop_clear(obs, scene, bounded_command, **stop_options)):
                # At the floor a stronger pedal buys a certificate only if
                # the emergency itself still stops short of the crossing.
                complete = floor_release and not self._executable_stop_clear(
                    obs, scene, replace(bounded_command, throttle=0., brake=1.), **stop_options)
        retain_hold = bounded and self._v52_enabled and hidden_crossing
        transition_guard = "ACTIVE" if cert or (retain_hold and not complete) else guard
        ramp = machine.next_recovery_steer(transition_guard, self.last_applied, base_plan, complete=complete)
        self.continuation_mode = prep.continuation_mode if prep else self._recovery_mode
        proposed = base_plan
        ramp_profiles = None
        stale_control = ((v42 and not sensors_fresh and (prep is not None or ramp is not None))
                         or (bounded and stale_lidar))
        if cert:
            proposed = cert.command_prefix[0]
            self.continuation_mode = "CAPPED_RECOVERY"
        elif stale_control:
            # A trigger miss alone does not invalidate an owned preparation.
            # Discard both the old command and any pending handback ramp.
            self.rear_feasible = False
            self.rear_min_gap_m = self.rear_margin_m = None
        elif ramp is not None and (releasing or self._use_arrival or (
                self._v52_enabled and (bounded or self._recovery_floor is not None))):
            commands = self._recovery_commands(obs, base_plan, prep, guard, complete,
                                               bounded_command if bounded else None)
            proposed = commands[0]
            if obs.visible_rear_tracks:
                _, slow = self._v42_delay_bounds(obs)
                accelerations = tuple(_command_accel(c, self.config) for c in commands)
                ramp_profiles = [_rear_monitor_motion(
                    obs, self.config, _command_accel(base_plan, self.config), accelerations, schedule=s, **self._rear_options())
                    for s in _rear_schedules(obs, self.config, slow, *self._v42_rear_fifos())]
        elif ramp is not None:
            # Interpolate signed acceleration to avoid simultaneous throttle
            # and brake. Use the same handoff interval as the steering ramp.
            remaining = machine._next_recovery_ticks(guard, complete)
            last = self.last_applied
            a = 3. * last.throttle - self.config.ego_brake_mps2 * last.brake
            b = 3. * base_plan.throttle - self.config.ego_brake_mps2 * base_plan.brake
            if bounded:
                # A previous, stronger brake cannot be carried through
                # the floor by the first handback command or its replay.
                a = max(a, _command_accel(bounded_command, self.config))
            proposed = _limit_accel(replace(base_plan, steer=ramp), a + (b - a) / (remaining + 1),
                                    self.config)
            if predictive or self.conditional_recovery:
                # Check the actual handback ramp, including stronger base braking,
                # instead of replacing a moving continuation with a hard stop.
                accelerations = [min(b, a + (b - a) * j / (remaining + 1))
                                 for j in range(1, remaining + 1)]
                if self._use_v42_fifos:
                    accelerations[0] = _command_accel(proposed, self.config)
                    _, slow = self._v42_delay_bounds(obs)
                    ramp_profiles = [_rear_monitor_motion(obs, self.config, b, accelerations, schedule=s, **self._rear_options())
                                     for s in _rear_schedules(obs, self.config, slow, *self._v42_rear_fifos())]
                else:
                    ramp_profiles = [_monitor_motion(obs, self.config, b, accelerations, self._queued_accels)]
        elif bounded:
            proposed = bounded_command
        elif prep is not None and ((v42 and owned) or self.enable_v5_hidden_physics):
            proposed = self._owned_command(obs, scene, prep, base_plan, average_anchor=v42)
        elif prep:
            proposed = prep.command(obs, base_plan, self.config, average_anchor=v42, brake_gain=owned_brake_gain)
        straight_hold = self.enable_protective_handoff and (
            (prep is not None and prep.lateral_dropped) or (ramp is not None and self._recovery_side == 0.))
        blocked_ramp = (self._v52_enabled and ramp is not None and not self._side_clear(obs, proposed.steer))
        if ((straight_hold and not self._side_clear(obs, proposed.steer))
                or (stale_lidar and (straight_hold or ramp is not None))):
            proposed = replace(proposed, steer=0.)
        # Full braking drops the shift even without a monitor override.
        # Keep the original proposal for audit, but verify the executable steering.
        if (was_capped and not (cert or preview_ok or stale_control) and ramp is None
                and self._r8["recovery_rejection_reason"] == "front_or_slew"):
            # A new speed sample can invalidate the long, smooth tail.
            # Preserve its first issue when it is more restrictive, subject
            # to fresh lane, rear, and one-tick + emergency checks below.
            backup = prior_certificate.backup_commands[0]
            if _command_accel(backup, self.config) <= _command_accel(proposed, self.config):
                proposed = backup
        checked = proposed
        if not cert and v42 and self.lane_verifier_version == "actual_v1" and proposed.brake == 1.:
            checked = self._without_shift(obs, base_plan, proposed, stale_lidar)
        if cert:
            rear_ok = self.rear_feasible = True
            self.rear_margin_m = self._r8["margin_rear_strong_brake_m"]
            self.rear_min_gap_m = (self.rear_margin_m + self.config.rear_buffer_m + .1
                                   if self.rear_margin_m is not None else None)
        else:
            rear_ok = not stale_control and self._command_rear_check(
                obs, scene, prep, checked, ramp is not None, ramp_profiles)
        recovery_tick = (self._use_arrival or releasing) and (
            ramp is not None or machine.phase == ManeuverPhase.RECOVERING)
        if preview_ok or cert:
            front_ok = True
        elif recovery_tick:
            # Check visible actors and parked solids through the final BASE
            # tick. A virtual crossing alone must not restart recovery.
            ego = _ego_envelope(obs.ego, self.config, "actual_v1")
            bounds = self._recovery_bounds(ego, owned_brake_gain, (checked, base_plan))
            front_ok = (sensors_fresh and not stale_lidar and self._executable_stop_clear(
                monitor_obs, scene, checked, include_hidden=False, recovery_bounds=bounds, **stop_options))
            # End the emergency once the queued ramp command again leaves
            # a safe stop. A live van alone cannot justify further braking.
            if (front_ok and self._use_arrival and machine.phase == ManeuverPhase.PHYSICAL_FALLBACK
                    and self._fallback_hidden_veto and (self._v42_last_issued_accel or 0.) < 0.
                    and features["occluder"] and hidden_crossing and obs.ego["speed_mps"] > 7.
                    and not self._executable_stop_clear(monitor_obs, scene, checked, include_hidden=True,
                                                        recovery_bounds=bounds, **stop_options)):
                front_ok = False
        elif bounded:
            # The retired quintic no longer owns either longitudinal or
            # lateral motion. Check the straight command and its stop.
            front_ok = self._executable_stop_clear(obs, scene, checked, include_hidden=False, **stop_options)
            # Only a hidden crossing needs a strictly better stop than BASE.
            if front_ok and ramp is None and not stale_control and hidden_crossing:
                front_ok, = self._protective_front_checks(
                    obs, scene, base_plan, (_command_accel(checked, self.config),), **stop_options)
                if self._v52_enabled and checked.brake < .9:
                    # Before expiry keep the floor command if neither it
                    # nor full braking can recover a stop. The visible and
                    # relative-to-BASE checks above must still have passed.
                    if front_ok and not self._executable_stop_clear(obs, scene, checked, **stop_options):
                        front_ok = (virtual_only and not checked.brake and prep.speed_floor_mps is not None
                                    and obs.ego["speed_mps"] <= prep.speed_floor_mps
                                    and not self._executable_stop_clear(
                                        obs, scene, replace(checked, throttle=0., brake=1.), **stop_options))
        else:
            front_ok = self._front_solid_check(obs, scene, prep)
        # The degraded suffix is a reason to seek new authority. Until the
        # replacement passes, retain a standard owner only for the exact tick
        # whose queued command still leaves a verified emergency stop.
        # A straight backup for the old suffix cannot certify a turning ramp.
        check_suffix = cert is None and prep is not None and not bounded and not recovery_tick
        if check_suffix and ((self.enable_v52_shared_profile and owned_degraded_brake)
                             or (self._use_arrival and hidden_crossing)):
            # A verified suffix already covers the hidden crossing, including
            # any lateral motion that a straight one-tick backup would drop.
            backup_clear = self._executable_stop_clear(
                obs, scene, checked, include_hidden=not (front_ok and self.enable_v52_shared_profile), **stop_options)
            if (not front_ok and backup_clear and degraded_standard and prep.revision is None
                    and not prep.lateral_dropped and hidden_crossing):
                # Only a virtual crossing may defer to the one-tick backup.
                # Keep the swept check for every observed solid and live track.
                primary = (scene.obstacle,) if scene.occluder is None else ()
                visible = (*primary, *_extra_front_obstacles(obs, self.previous, scene), *scene.solids)
                front_ok = revised_front_contact(
                    scene, prep, (obs.decision_ns - prep.start_ns) / 1e9,
                    conditional_recovery=self.conditional_recovery, extra_front_obstacles=visible,
                    extras_only=True, **stop_options, use_executable_profile=True) is False
            front_ok = front_ok and backup_clear
            # A weaker measurement can make an already granted curve
            # untrackable. Keep the envelope immutable and hand off in place.
            if (front_ok and scene is not None and prep.execution_envelope is not None
                    and owned_brake_gain is not None and owned_brake_gain < prep.execution_envelope.brake_lower_mps2):
                remaining = combined_profile(scene, prep, (obs.decision_ns - prep.start_ns) / 1e9)
                front_ok = combined_profile_extrema(remaining).min_a_long >= -owned_brake_gain - 1.e-12
        hidden_stop_due = (owned_degraded_brake and hidden_crossing and prep is not None
                           and not bounded and prep.stop_due(obs, self.config))
        if front_ok and self._use_v42_fifos and check_suffix:
            unrevised_tree_owned = (owned and self.arm == "HEGEL_TREE"
                                    and prep.revision is None and not prep.lateral_dropped
                                    and proposed.brake < 1.)
            unrevised_tree_lateral = unrevised_tree_owned and prep.effective_lateral != 0.
            # KEEP needs the executable stop even on a rolling release.
            if prep.lateral_dropped:
                front_ok = (not prep.stop_due(obs, self.config)
                            and self._executable_stop_clear(obs, scene, checked, include_hidden=True, **stop_options))
            elif hidden_stop_due:
                # A due emergency stop drops even an unrevised lateral shift.
                front_ok = self._executable_stop_clear(obs, scene, checked, include_hidden=True, **stop_options)
            elif (not unrevised_tree_lateral and prep.continuation_mode == "STOP"
                  and (prep.override_s is not None
                       or (prep.revision is not None and prep.revision.override_s is not None))):
                front_ok = self._executable_stop_clear(obs, scene, checked, include_hidden=False, **stop_options)
                # Once the active STOP is due, its anchored switch can
                # precede the earliest brake that can reach the actuator.
                # Only an extended yield can hand off before the first owned revision.
                if (front_ok and prep.stop_due(obs, self.config)
                        and scene is not None and scene.occluder is not None
                        and not (unrevised_tree_owned and self.enable_owned_revision
                                 and not (self.enable_v5_locus_latch and extended_owned))):
                    front_ok = self._executable_stop_clear(obs, scene, checked, include_hidden=True, **stop_options)
        # Retain the historical binary override only for legacy policies.
        protecting = (machine.phase in (ManeuverPhase.PREPARING, ManeuverPhase.COMMITTED)
                      or candidate is not None)
        binary_monitor = self.common_monitor or self.enable_track_memory
        self.emergency_active = (not predictive
                                 and (binary_monitor or (not heuristic and rear_ok and protecting))
                                 and _imminent_visible_threat(monitor_obs, self.previous, self.config))
        if self.emergency_active:
            proposed = replace(proposed, throttle=0., brake=1.)

        delta_steer = proposed.steer - base_plan.steer
        side = prep.effective_lateral if prep and not cert else 0.
        if ramp is not None:
            # Even a sub-threshold ramp can still carry an active lateral shift.
            side = self._recovery_side if self._recovery_side * delta_steer > 0. else 0.
        neutral_delta = delta_steer == 0. if v42 else abs(delta_steer) <= 1e-3
        side_ok = self._side_clear(obs, side) and (neutral_delta or self._side_clear(obs, delta_steer))
        if straight_hold:
            side_ok = self._side_clear(obs, proposed.steer)
        if blocked_ramp:
            side_ok = False
        if (self.common_monitor or v42) and side and not _fresh(obs, "lidar"):
            side_ok = False
        if v42 and (prep is not None or ramp is not None) and proposed.steer != 0.:
            side_ok = side_ok and not stale_lidar and self._side_clear(obs, proposed.steer)
        recovering_lateral = recovery_tick or (
            (ramp is not None or machine.phase == ManeuverPhase.RECOVERING)
            and (stale_lidar or self._recovery_side != 0. or abs(delta_steer) > 1e-6))
        lane_ok = cert is not None or preview_ok or self._lane_check(obs, scene, prep, recovering_lateral)
        physical_ok = not stale_control and lane_ok and (
            (rear_ok and front_ok and side_ok) or (prep is None and ramp is None and not recovery_tick))
        original_physical_ok = physical_ok
        handoff_reason = None
        prior_prep = prep
        if self._record_v42 or self.enable_protective_handoff:
            # Report the failed dominance of the owned hold even when the
            # independently checked BASE recovery ramp is physically clear.
            self._physical_checks = dict(front_ok=front_ok and not matched_hold, rear_ok=rear_ok,
                                         side_ok=side_ok, lane_ok=lane_ok)
        if stale_control:
            if self._physical_checks is not None:
                self._physical_checks["sensors_fresh"] = False
            if self.enable_protective_handoff:
                self.protective_handoff_mode = "PHYSICAL_FALLBACK"
        elif self.enable_protective_handoff and owned and prep is not None and not physical_ok:
            handoff = None
            if self._handoff_eligible(prep, front_ok, rear_ok) and not (recovery_tick or (bounded and ramp is not None)):
                handoff = self._protective_handoff(obs, base_plan, scene, prep, **self._physical_checks)
            if handoff is None:
                self.protective_handoff_mode = "PHYSICAL_FALLBACK"
            else:
                self.protective_handoff_mode, prep, proposed = handoff
                handoff_reason = "protective_handoff_" + self.protective_handoff_mode.lower()
                physical_ok = lane_ok = True
                side = 0.
                if prep is None:
                    complete = True
                    self.continuation_mode = self.protective_handoff_mode
        if prep is not None and prep.protective_decel_mps2 is not None and physical_ok and ramp is None:
            self.continuation_mode = self.protective_handoff_mode = "BOUNDED_DECEL"
        if prep is not None or ramp is not None or not lane_ok or handoff_reason:
            self.physically_feasible = physical_ok
        phase = machine.step(transition_guard, physical_ok, start=prep is not None,
                             commit=prep is not None, complete=complete)
        fallback = phase == ManeuverPhase.PHYSICAL_FALLBACK
        if self._v52_enabled:
            if phase == ManeuverPhase.BASE:
                self._recovery_floor = None
            elif prior_prep is not None:
                self._recovery_floor = prior_prep.speed_floor_mps
        prior_extended = prior_prep is not None and prior_prep.contract.delta_v > 3.
        if self.enable_v52_shared_profile:
            envelope = prior_prep.execution_envelope if prior_prep else self._recovery_envelope
            if phase in (ManeuverPhase.PREPARING, ManeuverPhase.COMMITTED):
                if prep is pending_revision and self.tree:
                    self.owner_leaf = self.tree.ownership.revise(self.authority_path, max_revisions=1)
                    self.revision_applied = True
                self._owner_epoch = prep.execution_envelope.owner_epoch
            # Keep the previous authority through arbitration of the last
            # ramp tick, including a direct transition back to BASE.
            if phase in (ManeuverPhase.RECOVERING, ManeuverPhase.PHYSICAL_FALLBACK):
                self._recovery_envelope = envelope
            prior_extended = prior_extended or bool(envelope and envelope.authority_mode == "degraded_escalated")
        elif self._r8_enabled and phase == ManeuverPhase.PREPARING and not owned:
            self._owner_epoch += 1
        prior_degraded = self._owned_front_stop_decel(prior_prep) is not None
        # An emerging actor can end leaf support and clear cooldown on the same tick.
        if (degraded_brake and owned and prior_prep is not None
                and phase in (ManeuverPhase.RECOVERING, ManeuverPhase.PHYSICAL_FALLBACK)):
            self._v5_degraded_monitor_latched = True
        if self.enable_v5_hidden_physics:
            state["v5_degraded_monitor_latched"] = self._v5_degraded_monitor_latched
            # Fallback clears the preparation, so later ticks cannot repeat its front check.
            self._fallback_hidden_veto = degraded_brake and fallback and (
                (prior_degraded and not front_ok) or self._fallback_hidden_veto)
            state["v5_fallback_hidden_veto"] = self._fallback_hidden_veto
            # A first-tick side or rear veto can discard the yield before ownership starts.
            self._v5_extended_fallback = (
                phase in (ManeuverPhase.PHYSICAL_FALLBACK, ManeuverPhase.RECOVERING)
                and (prior_extended or (prior_degraded and not self._v5_fallback_mode())
                     or self._v5_extended_fallback))
            state["v5_extended_fallback"] = self._v5_extended_fallback
        if latch_active and (prior_extended or not self.enable_owned_revision):
            # A protective hold can stay COMMITTED after the original veto.
            if owned and prior_prep is not None and (
                    handoff_reason is not None or not original_physical_ok
                    or (bounded and phase in (ManeuverPhase.PHYSICAL_FALLBACK, ManeuverPhase.RECOVERING))):
                self._locus_veto_latched = True
        # V5 also consumes the active window on an unrevised standard fallback.
        elif (v42 and owned and prior_prep is not None and command_guard == "ACTIVE"
                and phase in (ManeuverPhase.RECOVERING, ManeuverPhase.PHYSICAL_FALLBACK)
                and (handoff_reason or prior_prep.revision is not None
                     or prior_prep.lateral_dropped or bounded
                     or (self._v5_enabled and not prior_extended and fallback))):
            self._handoff_rearm_required = True
        if self.enable_v5_locus_latch:
            state["v5_locus_veto_latched"] = self._locus_veto_latched
        if self.enable_v5_locus_latch or self.enable_v5_hidden_physics:
            state.update(v5_locus_absent_ticks=self._locus_absent_ticks,
                         v5_last_occluder_gap=self._last_occluder_gap)
        if self._handoff_rearm_required:
            state["handoff_rearm_required"] = True
        if self.tree:
            self.owner_leaf = self.tree.ownership.update(phase.value, self.authority_path)
        self._recovery_side = side if phase != ManeuverPhase.PHYSICAL_FALLBACK else 0.
        self._recovery_mode = self.continuation_mode if phase == ManeuverPhase.RECOVERING else None
        selected, reason = base_plan, "base"
        self.preparation = None
        if phase in (ManeuverPhase.PREPARING, ManeuverPhase.COMMITTED):
            self.preparation = prep
            self.selected_contract_id = prep.revision.target_contract_id if prep.revision else prep.contract.contract_id
            selected, reason = proposed, "preventive_braking"
        elif phase == ManeuverPhase.RECOVERING:
            selected, reason = proposed, "recovery_handoff"
        elif phase == ManeuverPhase.PHYSICAL_FALLBACK:
            reason = "physical_veto" if not front_ok else "side_blocked"
            if not rear_ok:
                reason = "rear_gap_reject"
            into_solid = not front_ok and prep is not None and base_plan.steer * prep.effective_lateral > 0.
            if not lane_ok:
                # Leave longitudinal arbitration to the shared monitor below.
                selected = replace(base_plan, steer=0.)
                reason = "physical_veto"
            elif stale_lidar or into_solid or ((v42 or abs(base_plan.steer) > 1e-3)
                                               and not self._side_clear(obs, base_plan.steer)):
                selected = replace(base_plan, steer=0.)
            if stale_control:
                reason = "stale_observation"
        elif not rear_ok:
            reason = "rear_gap_reject"
        if handoff_reason:
            reason = handoff_reason
        if self._r8_enabled:
            self._bind_obligations(obs, phase, prior_prep)
        if predictive:
            monitor_prep = self.preparation
            if self._use_v42_fifos and prior_prep is not None and (fallback or handoff_reason):
                # The rejected shift no longer owns steering. Retain actual
                # box geometry for the straight command's final arbitration.
                monitor_prep = replace(prior_prep, lateral_dropped=True)
            elif self._use_v42_fifos and ramp is not None:
                # Recovery has released ownership. Monitor the straight ramp
                # with the same box and actuator queue through its final tick.
                ego = obs.ego
                monitor_prep = _Preparation(GRID[0], obs.decision_ns, ego["speed_mps"],
                                            ego["accel_mps2"], ego["lateral_offset_m"],
                                            execution_envelope=self._recovery_envelope)
            if was_capped and not (cert or preview_ok):
                # New observations can invalidate a stored backup. Use its
                # emergency branch at the first decision that sees the change.
                if self._r8["recovery_rejection_reason"] in ("visible_or_memory", "stale", "geometry"):
                    selected = replace(selected, throttle=0., brake=1.)
            if self.enable_v52_obligation_monitor or cert or capped_duty:
                finite_owned = bool(self.preparation and physical_ok and selected == proposed
                                    and not bounded and not handoff_reason and not cert
                                    and self.preparation.continuation_mode == "STOP")
                selected, self.monitor_record = self._shared_predictive_monitor(
                    monitor_obs, base_plan, selected, scene, monitor_prep,
                    finite_owned=finite_owned or (preview_ok and physical_ok and selected == proposed),
                    enforce_duties=capped_duty)
            else:
                # A rear or side veto can restore even a coasting BASE command.
                # A due STOP also needs clearance for throttle held beyond the first tick.
                check_throttle = hidden_stop_due and selected.throttle > 0.
                degraded_hidden_fallback = degraded_brake and (
                    prior_degraded or self._v5_extended_fallback or self._fallback_hidden_veto or self._locus_veto_latched)
                check_fallback = fallback and (
                    degraded_hidden_fallback or _command_accel(selected, self.config) < 0.
                    or (self._v52_enabled and bounded and not front_ok)
                    or (latch_active and ((not front_ok and (prior_extended or not self.enable_owned_revision))
                                          or self._locus_veto_latched)))
                # A safe ramp does not retire a live crossing. Continue checking
                # BASE while the same degraded maneuver's occluder is in view.
                reserve_required = owned_degraded_brake and (
                    self._recovery_envelope is not None or (
                        self._use_arrival and self._v5_degraded_monitor_latched
                        and phase == ManeuverPhase.BASE and features["occluder"]))
                # Recheck the actual braking ramp one tick at a time. Holding a
                # taper indefinitely could reimpose an unnecessary emergency.
                check_ramp = ramp is not None and (not reserve_required or selected.throttle > 0.)
                include_hidden = self._use_v42_fifos and hidden_crossing and (
                    check_fallback or check_throttle or (releasing and fallback)
                    or (self._use_arrival and (fallback or check_ramp)))
                if (reserve_required and hidden_crossing
                        and not self._executable_stop_clear(obs, scene, selected, **stop_options)):
                    # No preparation owns the ramp. A transient gear change or the
                    # final BASE release cannot erase its weak emergency reserve.
                    include_hidden = degraded_hidden_fallback = True
                if self._use_arrival or self.enable_v52_early_handback:
                    # A ramp is re-anchored on feedback every tick. Do not
                    # arbitrate it as a perpetual throttle hold into the van.
                    _, van = _front(obs)
                    if not clear_approach or self.preparation is not None:
                        self._arrival_release = None
                    elif preview_ok and phase == ManeuverPhase.RECOVERING and van is not None and van["gap_m"] > 0.:
                        self._arrival_release = "recourse"
                    elif floor_release and phase == ManeuverPhase.RECOVERING:
                        self._arrival_release = "floor"
                    elif (virtual_only and owned and prior_prep is not None and not bounded and ramp is None
                          and not owned_degraded_brake and proposed.throttle > 0.
                          and not front_ok and rear_ok and lane_ok and side_ok and fallback):
                        self._arrival_release = "accelerating"
                    elif self._use_arrival and any(
                            box.first_seen_ns == obs.decision_ns for box in self._arrival_state.loci):
                        self._arrival_release = None
                    if self._arrival_release and (include_hidden or self._arrival_release == "recourse"):
                        include_hidden = (not self._executable_stop_clear(obs, scene, selected, **stop_options)
                                          and (self._arrival_release == "recourse" or self._executable_stop_clear(
                                              obs, scene, replace(selected, throttle=0., brake=1.), **stop_options)))
                    if phase == ManeuverPhase.BASE and (self._arrival_release != "floor"
                                                        or not self._v5_degraded_monitor_latched):
                        self._arrival_release = None
                    state["v52_arrival_release"] = self._arrival_release
                selected, self.monitor_record = self._shared_predictive_monitor(
                    monitor_obs, base_plan, selected, scene, monitor_prep, include_hidden=include_hidden,
                    degraded_hidden=degraded_hidden_fallback or hidden_stop_due or not self._v5_fallback_mode())
            self.emergency_active = self.monitor_record["override_applied"]
            if self.emergency_active:
                reason = "visible_emergency"
                if self.protective_handoff_mode == "PHYSICAL_FALLBACK":
                    self.protective_handoff_mode = "SHARED_MONITOR"
            if self.monitor_record["prefilter_triggered"] and (
                    self.emergency_active or self.monitor_record["unresolved_conflict"]):
                self.continuation_mode = self.monitor_record["selected_mode"]
                self.physically_feasible = (not stale_control and lane_ok
                                            and not self.monitor_record["unresolved_conflict"])
                self.rear_margin_m = self.monitor_record["rear_margin_m"]
                self.rear_min_gap_m = (self.rear_margin_m + self.config.rear_buffer_m + .1
                                       if self.rear_margin_m is not None else None)
                self.rear_feasible = (self.rear_margin_m >= 0. if self.rear_margin_m is not None
                                      else not obs.visible_rear_tracks)
        elif binary_monitor and self.emergency_active:
            # PASS, UNKNOWN, a physical veto, and a cold prior cannot disable
            # this longitudinal override. Preserve the selected safe steering.
            selected = replace(selected, throttle=0., brake=1.)
            reason = "visible_emergency"

        if (self.lane_verifier_version == "actual_v1" and (not cert or self.emergency_active)
                and phase in (ManeuverPhase.PREPARING, ManeuverPhase.COMMITTED, ManeuverPhase.RECOVERING)
                and (self.emergency_active or selected.brake == 1.)):
            # Drop the shift or handoff on the same tick as the override.
            # Keep the monitor's longitudinal decision and the original proposal for audit.
            selected = self._without_shift(obs, base_plan, selected, stale_lidar)

        if (v42 and phase != ManeuverPhase.BASE and (phase == ManeuverPhase.PHYSICAL_FALLBACK or handoff_reason
                     or self.emergency_active or selected.brake == 1.)
                and selected.steer != 0. and (stale_lidar or not self._side_clear(obs, selected.steer))):
            selected = replace(selected, steer=0.)

        if self._r8_enabled:
            if (preview_ok and physical_ok and selected == proposed and not self.emergency_active
                    and not (self.monitor_record and self.monitor_record["unresolved_conflict"])):
                self._bind_obligations(obs, phase, prior_prep, transfer=True)
            self._record_obligations(obs, selected, state)
        if self.common_monitor:
            state.update(telemetry=self.telemetry(causal_state=True), snapshot=self.snapshot, bound=self._bound,
                         occluder_sign=self._sign)
        state.update(features=features, region=self.active_region,
                     prior=self.front_prior_score, rear_min_gap_m=self.rear_min_gap_m, side_clear=side_ok,
                     trigger=self.trigger_activate, trigger_reason=self.trigger_reason,
                     vop_d=self.vop_d, vop_b0=self.vop_b0, raw_shrinkage=self.raw_shrinkage,
                     preparation=prep.causal_state() if prep else None,
                     last_applied=asdict(self.last_applied),
                     recovery={**asdict(machine), "phase": phase.value, "side": self._recovery_side},
                     previous_front=asdict(self.previous) if self.previous else None)
        self.previous = obs
        receipt = self._offer(obs, base_plan, proposed, selected, reason, command_guard, state)
        if phase == ManeuverPhase.BASE:
            self._recovery_envelope = None
        return receipt


class UnifiedPolicyWorkerServer(PolicyWorkerServer):
    """Reuse Track S packet validation, feedback sealing and PID transitions."""

    def handle(self, message):
        if isinstance(message, dict) and message.get("cmd") == "reset":
            validate_request(message)
            executor = UnifiedContingencyExecutor.from_reset_config(message["config"], message["mode"])
            native_backend = get_native_backend_seal()
            planner = TrackSPlanner(executor.config)
            planner.reset(message["episode_id"])
            self.planner, self.executor = planner, executor
            self.pending = None
            self._seen = set()
            self._last_ns = -1
            return dict(ok=True, schema=SCHEMA_VERSION, arm=executor.arm, prior_sha256=executor.prior_sha256,
                        settings_digest=executor.settings_digest, native_backend=native_backend,
                        tree_file_sha256=executor.tree.file_sha256 if executor.tree else None,
                        tree_sha256=executor.tree_sha256, library_version=executor.library_version,
                        **executor.authority_settings())
        if isinstance(message, dict) and message.get("cmd") == "step":
            self._start = perf_counter_ns()
        else:
            validate_request(message)
        return super().handle(message)

    def _response(self, receipt):
        e = self.executor
        reply = super()._response(receipt)
        if e.enable_v5_unified_initiation and e.enable_owned_revision and e.enable_v5_hidden_physics:
            # Diagnostic replay has no tree or ownership tracker. Capture the routed gain gates
            # and the cooldown even on ticks where there was no candidate to suppress.
            if e._active_thresholds != e.thresholds:
                reply["v5_initiation_thresholds"] = dict(gamma_b=e._active_thresholds.gamma_b,
                                                          gamma_d=e._active_thresholds.gamma_d)
            if e._handoff_rearm_required:
                reply["handoff_rearm_required"] = True
        if e.route_status == "UNSUPPORTED_LEAF_PASS":
            reply.update(command_guard_state=receipt.guard_state, guard_state="INSUFFICIENT_SUPPORT")
        if e.arm != "B0" and (e.arm != "B0_emg" or e.monitor_version == "predictive_v1"):
            reply["controller_memory_digest"] = canonical_digest(dict(
                planner=reply["controller_memory_digest"],
                front_history_digest=e.bindings["front_history_digest"]))
        if self.pending is not None:
            self.plan_ms = (perf_counter_ns() - self._start) / 1e6
            self._offered_trace = receipt.trace_digest
        else:
            # Track S has committed the actual feedback. Seal the extended memory
            # and the same observation and prior as the pre-actuation offer.
            state = dict(e.bindings, decision=self._offered_trace,
                         memory_after=reply["controller_memory_digest"])
            reply["trace_digest"] = CommandReceipt.create(
                receipt.u_base, receipt.u_proposed, receipt.u_selected, receipt.u_applied,
                receipt.arbitration_reason, receipt.guard_state, causal_state=state).trace_digest
        return dict(reply, arm=e.arm, plan_ms=self.plan_ms, **e.bindings,
                    decision_state_digest=e.decision_state_digest,
                    trigger_activate=e.trigger_activate, trigger_reason=e.trigger_reason,
                    vop_b0=e.vop_b0, vop_d=e.vop_d, raw_shrinkage=e.raw_shrinkage,
                    selected_contract_id=e.selected_contract_id, phase=e.machine.phase.value,
                    **e.telemetry(), **e.parity)


def serve_unified_stdio(stdin=sys.stdin, stdout=sys.stdout):
    server = UnifiedPolicyWorkerServer()
    for line in stdin:
        try:
            message = decode_msg(line)
            reply = server.handle(message)
        except (TypeError, ValueError, OverflowError, OSError) as exc:
            reply = {"ok": False, "error": str(exc)}
        stdout.write(encode_msg(reply))
        stdout.flush()
        if reply["ok"] and message["cmd"] == "shutdown":
            return


if __name__ == "__main__":
    serve_unified_stdio()
