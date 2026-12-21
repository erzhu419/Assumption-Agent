"""Track S comparators and matched, causal 20 Hz contingency policies.

The worker accepts hc-ipc/1. Run as a module or pass this file directly to
WorkerProcessClient. Evaluation metadata, scripted mechanisms and world state
are deliberately absent from the interface.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, replace
import hashlib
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

from .boundary import minimum_rear_gap
from .contracts import Command, _digest
from .firewall import assert_no_forbidden_eval_path
from .guard import ManeuverPhase, RegularizedKnowledgeGuard, SupportRegion
from .ipc_protocol import SCHEMA_VERSION, decode_msg, encode_msg, validate_request
from .lattice import (
    BASE, GRID, GRID_V2, CorridorObstacle, Feasibility, KinematicEnvelope, NestedPolicyLibrary, OccluderBox,
    PreventiveContract, RearFollowerState, SceneGeometry, build_nested_delay_library,
    committed_front_contact, committed_rear_gap, evaluate_backward_library,
)
from .locus_features import (
    B3ResidualModel, bind_front_history, extract_causal_locus_tensor, track_s_history_to_frames,
)
from .receipts import CommandReceipt, canonical_digest
from .seal import PolicySeal
from .track_s import (
    DT, FrontPriorModel, PolicyWorkerServer, TrackSConfig, TrackSContingencyExecutor,
    TrackSObservation, TrackSPlanner, _clip, _pursuit,
)
from .tree_identity import canonical_leaf_uid
from .triggers import (
    ARMS, TriggerInputs, TriggerThresholds, evaluate_action_consistent_trigger, evaluate_trigger,
)


_ALIASES = {"B3_fixture_rule": "B3", "Bsim_fixture": "Bsim", "Bretrieval_fixture": "Bretrieval"}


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
_GRID = {q.contract_id: q for q in GRID_V2}
_HORIZON = 2.5
_TICK_NS = round(DT * 1e9)


def _closest(tracks):
    return min(tracks, key=lambda t: t["gap_m"], default=None)


def _front(obs):
    visible = _closest(t for t in obs.visible_front_tracks if t.get("kind") != "occluder")
    box = _closest(t for t in obs.visible_front_tracks
                   if t.get("kind") == "occluder" and t["gap_m"] <= 45.)
    return visible, box


def _lateral_velocity(track, obs, previous):
    # hc-ipc/1 reports scalar speed and no track IDs. Match by class and
    # proximity only over consecutive frames. Never read an evaluator role.
    if "v_y" in track:
        return track["v_y"]
    speed = track["speed_mps"]
    y = track.get("lateral_m", 0.)
    if previous is not None:
        dt = (obs.decision_ns - previous.decision_ns) * 1e-9
        if 0. < dt <= 2 * DT:
            peers = [p for p in previous.visible_front_tracks if p.get("kind") == track.get("kind")]
            if peers:
                p = min(peers, key=lambda t: math.hypot(t["gap_m"] - track["gap_m"],
                                                        t.get("lateral_m", 0.) - y))
                dy = y - p.get("lateral_m", 0.)
                if (abs(p["gap_m"] - track["gap_m"]) <= 1. + dt * (speed + obs.ego["speed_mps"])
                        and abs(dy) <= .25 + dt * speed):
                    return _clip((dy + obs.ego["lateral_offset_m"]
                                  - previous.ego["lateral_offset_m"]) / dt, speed)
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


def _tail(config, follower_tail):
    return ((config.follower_brake_mps2, config.follower_delay_s + .3),) if follower_tail else ()


def observation_to_scene_geometry(
    observation: TrackSObservation, config: TrackSConfig = TrackSConfig(), *,
    follower_tail: bool = False, previous: TrackSObservation | None = None,
    rear_mode: str = "hard_stop_legacy",
) -> SceneGeometry | None:
    """Build a lane-frame scene, or None when there is no observed front locus.

    Longitudinal measurements are bumper gaps. The lattice origin is the ego
    centre. A visible actor has already been revealed, even with a van nearby.
    """
    if rear_mode not in ("hard_stop_legacy", "candidate_conditioned"):
        raise ValueError("invalid rear mode")
    state = observation.ego
    ego = KinematicEnvelope(v0=state["speed_mps"], a0=state["accel_mps2"],
                            y0=state["lateral_offset_m"], max_decel=config.ego_brake_mps2,
                            rho=config.ego_delay_s)
    visible, van = _front(observation)

    # The primary box gates line of sight only for a hidden actor. An already
    # visible actor is revealed now, but every parked box still blocks motion.
    def solid(track):
        s = ego.length / 2 + track["gap_m"]
        y = ego.y0 + track.get("lateral_m", 0.)
        length = 5.5 if track.get("kind") == "occluder" else 4.5
        return OccluderBox(s, s + length, y - 1., y + 1.)

    primary = van if visible is None else None
    box = solid(primary) if primary is not None else None
    extra_solids = tuple(
        solid(t) for t in observation.visible_front_tracks if t is not primary and (
            t.get("kind") == "occluder" or (t.get("kind", "vehicle") == "vehicle" and t["speed_mps"] == 0.))
    )
    if visible is not None:
        kind = visible.get("kind", "vehicle")
        length, radius = {"pedestrian": (.8, .4), "cyclist": (1.8, .5)}.get(kind, (4.5, 1.))
        vy = _lateral_velocity(visible, observation, previous)
        y = ego.y0 + visible.get("lateral_m", 0.)
        s = ego.length / 2 + visible["gap_m"]
        # The lattice translates only in y. Enclose the longitudinal sweep
        # including an immediate stop at the currently observed near face.
        vx = math.sqrt(max(0., visible["speed_mps"]**2 - vy**2))
        obstacle = CorridorObstacle(s, s + length + vx * _HORIZON, y - radius, y + radius, v_y=vy)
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
    return SceneGeometry(ego, obstacle, rear, box, _HORIZON, additional_rears, extra_solids)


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
        self.digest = canonical_digest(model)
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


def _side_filtered(library, obs, *, ego=None):
    """Preserve the grid and policy identities while excluding occupied sides."""
    if ego is None and not obs.visible_side_tracks:
        return library
    clear = {0.: True}
    for shift in (-.4, .4):
        clear[shift] = (TrackSContingencyExecutor._side_clear(obs, shift) if ego is None
                        else _swept_clear(obs, ego, shift))
    if all(clear.values()):
        return library
    allowed = {q.contract_id for q in GRID_V2 if clear[q.lateral]}
    # Missing coverage cannot be used as a proof against a waiting policy.
    complete = library.complete and all(clear[_GRID[q].lateral] is not None for q in library.contracts)
    pools = {d: {k: v for k, v in pool.items() if v[0] in allowed}
             for d, pool in library.pools.items()}
    benign = {k: library.benign_utilities[k] for k in pools[0.]} if library.benign_utilities else {}
    latest = max((d for d, pool in pools.items() if len(pool) > 1), default=None)
    return replace(library, pools=pools, benign_utilities=benign, latest_feasible_delay=latest,
                   complete=complete)


def _best_now(library: NestedPolicyLibrary, prior: float | None):
    pools = library.pools if prior is None else library.weighted_pools(prior)[0]
    # pools[0] also contains every delayed policy and a base/mitigation slot.
    now = (pools[0.][r.policy_id] for r in library.evaluations
           if r.delay_s == 0. and r.contract_id != BASE and r.policy_id in pools[0.])
    best = max(now, key=lambda row: (row[1], -abs(_GRID[row[0]].lateral)), default=None)
    return _GRID[best[0]] if best else None


def _quintic(u):
    t = max(0., min(1., u))
    return max(0., min(1., t**3 * (10. + t * (-15. + 6. * t))))


def _limit_accel(base, accel, config):
    """Preserve any stronger Track S response, including at handoff."""
    if accel >= 3. * base.throttle - config.ego_brake_mps2 * base.brake:
        return base
    return replace(base, throttle=max(0., accel / 3.),
                   brake=min(1., max(0., -accel / config.ego_brake_mps2)))


@dataclass(frozen=True, slots=True)
class _Preparation:
    contract: PreventiveContract
    start_ns: int
    v0: float
    a0: float
    y0: float
    braking_ns: int | None = None
    override_s: float | None = None

    def command(self, obs, base, config):
        # Track the same absolute reference as lattice._prefix. Average
        # feedforward over the next actuation tick gives a smooth first step.
        elapsed = (obs.decision_ns - self.start_ns) * 1e-9
        q = self.contract
        duration = q.duration_fraction * _HORIZON
        start = _quintic(elapsed / duration)
        end = _quintic((elapsed + DT) / duration)
        target = max(0., self.v0 + self.a0 * min(elapsed, _HORIZON) - q.delta_v * start)
        feedforward = (self.a0 if elapsed < _HORIZON else 0.) - q.delta_v * (end - start) / DT
        accel = feedforward + .95 * (target - obs.ego["speed_mps"])
        command = _limit_accel(base, accel, config) if q.delta_v else base
        if q.lateral:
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
        self.compiled = tree_compile.compile_tree(tree, library_version=library_version)
        self.runtime = tree_runtime
        self.ownership = tree_runtime.ManeuverOwnershipTracker()


@dataclass(frozen=True, slots=True)
class TreeAuthority:
    """Authority recorded by the worker and replayable without its local files."""

    settings_digest: str
    authority_mode: str
    compiled_bytecode_digest: str | None
    leaf_support_digest: str | None

    def __post_init__(self):
        _digest(self.settings_digest)
        if self.authority_mode not in ("CALIBRATED_GUARD", "DISCOVER_PRIOR_PROBE"):
            raise ValueError("unknown tree authority mode")
        for digest in (self.compiled_bytecode_digest, self.leaf_support_digest):
            if digest is not None:
                _digest(digest)

    def bind_policy_seal(self, policy: PolicySeal) -> PolicySeal:
        parts = dict(policy.components)
        parts["guard"] = canonical_digest(dict(
            guard=parts["guard"], settings=self.settings_digest, authority_mode=self.authority_mode,
            compiled_bytecode_digest=self.compiled_bytecode_digest, leaf_support_digest=self.leaf_support_digest))
        return replace(policy, components=tuple(parts.items()))


class UnifiedContingencyExecutor(TrackSContingencyExecutor):
    """One instance per episode. Only applied feedback changes planner memory."""

    def __init__(self, arm="G6", config=TrackSConfig(), *, prior_model_path=None,
                 thresholds=None, guard_config=None, follower_tail=False,
                 action_consistent: bool = False, rear_mode: str = "hard_stop_legacy",
                 library_version: str = "v1", clean_projection: bool = False,
                 require_full_history: bool = False, tree_json_path: str | Path | None = None,
                 leaf_support_path: str | Path | None = None, leaf_support: dict | None = None,
                 discover_prior_probe: bool = False, allow_learned_residual: bool = False):
        if (arm not in ALL_ARMS or rear_mode not in ("hard_stop_legacy", "candidate_conditioned")
                or library_version not in ("v1", "v2")
                or any(type(v) is not bool for v in (follower_tail, action_consistent,
                                                      clean_projection, require_full_history,
                                                      discover_prior_probe, allow_learned_residual))):
            raise ValueError("invalid arm or execution options")
        if action_consistent and arm not in ("G6", "HEGEL_TREE"):
            raise ValueError("action_consistent is only valid for G6 and HEGEL_TREE")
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
        self.action_consistent = tree_arm or action_consistent
        self.rear_mode = "candidate_conditioned" if tree_arm else rear_mode
        self.clean_projection = tree_arm or clean_projection
        self.require_full_history = tree_arm or require_full_history
        self.tree = _TreePolicy(tree_json_path, library_version) if tree_json_path is not None else None
        if self.tree:
            self.tree.compiled.verify_identity()
        self.tree_sha256 = self.tree.compiled.tree_sha256 if self.tree else None
        self.library_version = self.tree.compiled.library_version if self.tree else library_version
        self.compiled_bytecode_digest = self.tree.compiled.compiled_bytecode_digest if self.tree else None
        self.authority_mode = "DISCOVER_PRIOR_PROBE" if discover_prior_probe else "CALIBRATED_GUARD"
        self._authority = {}
        if leaf_support is not None:
            self._authority = _leaf_authority(self.tree.compiled if self.tree else None, leaf_support)
        self.leaf_support_digest = canonical_digest(leaf_support) if leaf_support is not None else None
        self.grid = GRID_V2 if self.library_version == "v2" else GRID
        self.common_monitor = (self.action_consistent or self.rear_mode == "candidate_conditioned"
                               or self.clean_projection or self.require_full_history
                               or self.library_version == "v2" or arm == "B0_emg")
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
            model=self.model.digest if self.model else None, prior_sha256=self.prior_sha256)
        if self.common_monitor:
            settings.update(action_consistent=self.action_consistent, rear_mode=self.rear_mode,
                            clean_projection=self.clean_projection,
                            require_full_history=self.require_full_history,
                            library_version=self.library_version, tree_sha256=self.tree_sha256,
                            tree_file_sha256=self.tree.file_sha256 if self.tree else None)
        if tree_arm:
            settings.update(self.authority_settings(), allow_learned_residual=allow_learned_residual)
        self.settings_digest = canonical_digest(settings)
        self.active_region = self.previous = self.preparation = None
        self._recovery_side = 0.
        self._front_history = []
        max_delay = config.follower_delay_s + (.3 if follower_tail else 0.)
        self._rear_history = deque(maxlen=round(max_delay / DT))
        self.owner_leaf = None
        self._clear_telemetry()

    def authority_settings(self):
        if self.arm != "HEGEL_TREE":
            return {}
        return dict(authority_mode=self.authority_mode, compiled_bytecode_digest=self.compiled_bytecode_digest,
                    leaf_support_digest=self.leaf_support_digest)

    def bind_policy_seal(self, policy: PolicySeal) -> PolicySeal:
        """Bind the deployed tree's authority to the existing guard component."""
        if self.arm != "HEGEL_TREE":
            return policy
        return TreeAuthority(self.settings_digest, **self.authority_settings()).bind_policy_seal(policy)

    def _clear_telemetry(self):
        self.trigger_activate = False
        self.vop_d = self.vop_b0 = self.raw_shrinkage = 0.
        self.selected_contract_id = None
        self.trigger_reason = "no_locus"
        self.trigger_status = "PASS"
        self.node_path = self.route_status = self.mask = None
        self.leaf_uid = self.authority_path = None
        self.history_ready = self.emergency_active = False
        self.history_valid_count = 0
        self.j_base = self.j_imm = self.j_000 = self.j_025 = self.j_050 = self.w_wait_full = None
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
        single = len(obs.visible_rear_tracks) == 1 and _fresh(obs, "rear") and _fresh(obs, "speed")
        if not single or not self.previous or obs.decision_ns - self.previous.decision_ns != _TICK_NS:
            self._rear_history.clear()
        if single:
            if scene is not None:
                scene = replace(scene, rear=replace(scene.rear, prior_history=tuple(self._rear_history)))
            self._rear_history.append((obs.ego["speed_mps"], obs.visible_rear_tracks[0]["gap_m"]))
        return scene

    def telemetry(self):
        tree = (dict(leaf_uid=self.leaf_uid, authority_path=self.authority_path, **self.authority_settings())
                if self.arm == "HEGEL_TREE" else {})
        return dict(tree_sha256=self.tree_sha256, node_path=self.node_path, owner_leaf=self.owner_leaf,
                    **tree,
                    route_status=self.route_status, mask=self.mask, trigger_status=self.trigger_status,
                    history_ready=self.history_ready, history_valid_count=self.history_valid_count,
                    hard_stop_rear_gap_m=self.hard_stop_rear_gap_m, rear_margin_m=self.rear_margin_m,
                    j_base=self.j_base, j_imm=self.j_imm, j_000=self.j_000, j_025=self.j_025, j_050=self.j_050,
                    w_wait_full=self.w_wait_full, emergency_active=self.emergency_active)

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

    def _route(self, obs, scene, vop500):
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
        runtime = self.tree.runtime
        self.snapshot = runtime.quantize_snapshot(raw)
        route = runtime.route(self.tree.compiled, self.snapshot, self._sign)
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

    def _lattice(self, obs, scene, guard, ttc):
        if scene is None:
            if self.arm == "HEGEL_TREE":
                self._route(obs, None, None)
            return None
        arm = self.policy
        if arm in _NO_REAR and self.rear_mode == "hard_stop_legacy":
            scene = replace(scene, rear=None)
        contracts = _LONGITUDINAL if arm in ("B4a", "B4b") else self.grid
        library = build_nested_delay_library(scene, contracts=contracts, forward=arm == "Bforward")
        if arm == "Bforward":
            # Compare identical observations, including after any control
            # divergence. Only the forward verdicts drive this arm.
            backward = build_nested_delay_library(scene, contracts=contracts)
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
        library = _side_filtered(library, obs, ego=scene.ego if self.common_monitor else None)
        self._immediate = {r.contract_id: r for r in library.evaluations if r.delay_s == 0.}
        prior = self.front_prior_score
        pools, self.j_base = library.weighted_pools(prior)
        best = {d: max(u for _, u in bank.values()) for d, bank in pools.items()}
        self.j_000 = best[0.]
        self.j_025, self.j_050 = best.get(.25), best[.5]
        self.w_wait_full = max(u for d, u in best.items() if d > 0.)
        if self.action_consistent:
            thresholds = self.thresholds
            if arm == "HEGEL_TREE":
                thresholds = self._route(obs, scene, best[0.] - self.j_050 if library.complete else None)
                if self.route_status != "REQUEST":
                    self.trigger_reason = "tree_" + self.route_status.lower()
                    return None
                if not self._bound:
                    self.trigger_reason = "unbound_locus"
                    return None
                if not self.tree.ownership.can_start:
                    self.trigger_reason = "maneuver_owned"
                    return None
            decision = evaluate_action_consistent_trigger(
                library, prior, mask=self.mask, thresholds=thresholds, guard_active=guard == "ACTIVE")
            self.j_imm = decision.u_imm
            self.vop_b0, self.vop_d = decision.vop_b0, decision.vop_d
            self.trigger_status, self.trigger_reason = decision.status, decision.reason
            self.trigger_activate = decision.activate
            return _GRID[decision.contract_id] if decision.activate else None
        self.j_imm = max((pools[0.][r.policy_id][1] for r in self._immediate.values()
                          if r.contract_id != BASE and r.policy_id in pools[0.]), default=None)
        if arm == "B5":
            # Earliest feasible intervention with no trigger threshold.
            candidate = _best_now(library, None)
            self.trigger_activate = candidate is not None
            self.trigger_reason = "earliest_feasible" if candidate else "no_immediate_contract"
            return candidate
        signal = "G6" if arm in _GUARDED + _UNGUARDED_G6 else arm
        inputs = TriggerInputs(ttc, prior, library, guard == "ACTIVE")
        decision = evaluate_trigger(signal, inputs, self.thresholds)
        self.vop_d, self.vop_b0 = decision.vop_d, decision.vop_b0
        self.raw_shrinkage = decision.raw_shrinkage
        candidate = _best_now(library, prior if signal == "G6" else None)
        self.trigger_activate = decision.activate
        self.trigger_reason = decision.reason
        if self.trigger_activate and candidate is None:
            self.trigger_reason = "no_immediate_contract"
        return candidate if self.trigger_activate else None

    def _offer(self, obs, base, proposed, selected, reason, guard, state):
        # Commit the full decision without duplicating it in every logged step.
        self.bindings = dict(observation_digest=canonical_digest(dict(cmd="step", **asdict(obs))),
                             front_history_digest=canonical_digest(self._front_history),
                             prior_sha256=self.prior_sha256)
        self.decision_state_digest = canonical_digest(state)
        return CommandReceipt.create(
            base, proposed, selected, selected, reason, guard,
            causal_state=dict(self.bindings, decision_state_digest=self.decision_state_digest))

    def _rear_check(self, obs, scene, prep, recovering):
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
            if elapsed > 0. and scene is not None:
                age = None if prep.braking_ns is None else (obs.decision_ns - prep.braking_ns) / 1e9
                gap = committed_rear_gap(scene, q, elapsed, prep.a0, age, prep.override_s)
                self.rear_feasible = False
                if math.isfinite(gap):
                    self.rear_min_gap_m = gap
                    self.rear_margin_m = gap - (scene.rear.buffer_m + scene.ego.pos_margin_s)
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

    def _front_solid_check(self, obs, scene, prep):
        """Veto demonstrated front contact even when a different leaf now routes."""
        if (not self.common_monitor or prep is None or scene is None
                or self.machine.phase not in (ManeuverPhase.PREPARING, ManeuverPhase.COMMITTED)):
            return True
        elapsed = (obs.decision_ns - prep.start_ns) / 1e9
        contact = committed_front_contact(scene, prep.contract, elapsed, prep.a0, prep.y0, prep.override_s)
        if contact is not None:
            return not contact
        # An immediate row restarts the quintic. Only use it when the owned
        # suffix could not be evaluated. Unresolved rows carry a sentinel -inf.
        row = self._immediate.get(prep.contract.contract_id)
        if row is None or row.status != Feasibility.PHYSICALLY_INFEASIBLE:
            return True
        return row.front_margin >= 0. and row.reason not in ("front", "occluder", "solid", "benign_solid")

    def evaluate(self, observation, base_plan, *, controller_memory_digest=None):
        obs = observation
        state = dict(schema=SCHEMA_VERSION, settings=self.settings_digest,
                     memory_before=controller_memory_digest)
        if self.arm == "B0":
            return self._offer(obs, base_plan, base_plan, base_plan, "base", "BYPASSED", state)
        self._clear_telemetry()
        if self.arm == "B0_emg":
            self.hard_stop_rear_gap_m = self._rear_gap(obs)
            self.emergency_active = _imminent_visible_threat(obs, self.previous, self.config)
            command = replace(base_plan, throttle=0., brake=1.) if self.emergency_active else base_plan
            reason = "visible_emergency" if self.emergency_active else "base"
            state.update(previous_front=asdict(self.previous) if self.previous else None)
            self.previous = obs
            return self._offer(obs, base_plan, command, command, reason, "BYPASSED", state)
        tensor = self._record_front(obs)
        features, ttc = _features(obs)
        self.front_prior_score = self._prior(features, tensor)
        scene = observation_to_scene_geometry(obs, self.config, follower_tail=self.follower_tail,
                                              previous=self.previous, rear_mode=self.rear_mode)
        if self.rear_mode == "candidate_conditioned":
            scene = self._record_rear(obs, scene)
            state["rear_history"] = scene.rear.prior_history if scene and scene.rear else ()
        guard = "ACTIVE" if scene else "OUT"
        if self.guard:
            category = ("visible",) if features["visible"] else ("occluded",) if scene else ("none",)
            guard, self.active_region, _ = self.guard.assess(category, features, self.active_region)
        heuristic = self.policy in _HEURISTIC and not self.action_consistent
        if heuristic:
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
        elif self.common_monitor and not all(_fresh(obs, s) for s in ("front", "speed", "rear")):
            self.trigger_activate = False
            self.trigger_status, self.trigger_reason = "PASS", "stale_observation"
            candidate = None
        elif self.trigger_activate:
            self.trigger_status = "ACTIVATE"

        # Commit the duration and reference once. A later trigger miss does
        # not reset progress or cancel an already selected safe maneuver.
        machine = self.machine
        prep = self.preparation
        if machine.phase == ManeuverPhase.BASE and candidate and guard == "ACTIVE":
            ego = obs.ego
            row = self._immediate.get(candidate.contract_id)
            override_s = None
            if row and self.rear_mode == "candidate_conditioned" and math.isfinite(row.reveal_time):
                override_s = row.reveal_time + scene.ego.sigma + scene.ego.rho
            prep = _Preparation(candidate, obs.decision_ns, ego["speed_mps"],
                                ego["accel_mps2"] if not heuristic else 0.,
                                ego["lateral_offset_m"], override_s=override_s)
        if (prep and self.rear_mode == "candidate_conditioned" and prep.braking_ns is None
                and _fresh(obs, "speed")):
            previous = self.previous
            speed_drop = (previous and previous.decision_ns >= prep.start_ns and _fresh(previous, "speed")
                          and obs.decision_ns - previous.decision_ns == _TICK_NS
                          and previous.ego["speed_mps"] - obs.ego["speed_mps"] >= .5 * DT)
            if obs.ego["accel_mps2"] <= -.5 or speed_drop:
                prep = replace(prep, braking_ns=obs.decision_ns)
        complete = bool(prep and obs.decision_ns - prep.start_ns >= _HORIZON * 1e9
                        and not heuristic)
        ramp = machine.next_recovery_steer(guard, self.last_applied, base_plan, complete=complete)
        rear_ok = self._rear_check(obs, scene, prep, ramp is not None)
        front_ok = self._front_solid_check(obs, scene, prep)
        proposed = base_plan
        if ramp is not None:
            # Interpolate signed acceleration to avoid simultaneous throttle
            # and brake. Use the same handoff interval as the steering ramp.
            remaining = machine._next_recovery_ticks(guard, complete)
            last = self.last_applied
            a = 3. * last.throttle - self.config.ego_brake_mps2 * last.brake
            b = 3. * base_plan.throttle - self.config.ego_brake_mps2 * base_plan.brake
            proposed = _limit_accel(replace(base_plan, steer=ramp), a + (b - a) / (remaining + 1),
                                    self.config)
        elif prep:
            proposed = prep.command(obs, base_plan, self.config)
        # At reveal the lattice's emergency brake takes over longitudinal control.
        protecting = (machine.phase in (ManeuverPhase.PREPARING, ManeuverPhase.COMMITTED)
                      or candidate is not None)
        self.emergency_active = ((self.common_monitor or (not heuristic and rear_ok and protecting))
                                 and _imminent_visible_threat(obs, self.previous, self.config))
        if self.emergency_active:
            proposed = replace(proposed, throttle=0., brake=1.)

        delta_steer = proposed.steer - base_plan.steer
        side = prep.contract.lateral if prep else 0.
        if ramp is not None:
            # Even a sub-threshold ramp can still carry an active lateral shift.
            side = self._recovery_side if self._recovery_side * delta_steer > 0. else 0.
        side_ok = self._side_clear(obs, side) and (
            abs(delta_steer) <= 1e-3 or self._side_clear(obs, delta_steer)
        )
        if self.common_monitor and side and not _fresh(obs, "lidar"):
            side_ok = False
        physical_ok = (rear_ok and front_ok and side_ok) or (prep is None and ramp is None)
        phase = machine.step(guard, physical_ok, start=prep is not None,
                             commit=prep is not None, complete=complete)
        if self.tree:
            self.owner_leaf = self.tree.ownership.update(phase.value, self.authority_path)
        self._recovery_side = side if phase != ManeuverPhase.PHYSICAL_FALLBACK else 0.
        selected, reason = base_plan, "base"
        self.preparation = None
        if phase in (ManeuverPhase.PREPARING, ManeuverPhase.COMMITTED):
            self.preparation = prep
            self.selected_contract_id = prep.contract.contract_id
            selected, reason = proposed, "preventive_braking"
        elif phase == ManeuverPhase.RECOVERING:
            selected, reason = proposed, "recovery_handoff"
        elif phase == ManeuverPhase.PHYSICAL_FALLBACK:
            reason = "physical_veto" if not front_ok else "side_blocked"
            if not rear_ok:
                reason = "rear_gap_reject"
            into_solid = not front_ok and base_plan.steer * prep.contract.lateral > 0.
            if into_solid or (abs(base_plan.steer) > 1e-3 and not self._side_clear(obs, base_plan.steer)):
                selected = replace(base_plan, steer=0.)
        elif not rear_ok:
            reason = "rear_gap_reject"
        if self.common_monitor and self.emergency_active:
            # PASS, UNKNOWN, a physical veto, and a cold prior cannot disable
            # this longitudinal override. Preserve the selected safe steering.
            selected = replace(selected, throttle=0., brake=1.)
            reason = "visible_emergency"

        if self.common_monitor:
            state.update(telemetry=self.telemetry(), snapshot=self.snapshot, bound=self._bound,
                         occluder_sign=self._sign)
        state.update(features=features, region=self.active_region,
                     prior=self.front_prior_score, rear_min_gap_m=self.rear_min_gap_m, side_clear=side_ok,
                     trigger=self.trigger_activate, trigger_reason=self.trigger_reason,
                     vop_d=self.vop_d, vop_b0=self.vop_b0, raw_shrinkage=self.raw_shrinkage,
                     preparation={k: v for k, v in asdict(prep).items() if v is not None} if prep else None,
                     last_applied=asdict(self.last_applied),
                     recovery={**asdict(machine), "phase": phase.value, "side": self._recovery_side},
                     previous_front=asdict(self.previous) if self.previous else None)
        self.previous = obs
        # CommandReceipt has a fixed guard vocabulary. Keep OUT in its trace
        # and expose the specific cause on both worker responses.
        if self.route_status == "UNSUPPORTED_LEAF_PASS":
            guard = "OUT"
        return self._offer(obs, base_plan, proposed, selected, reason, guard, state)


class UnifiedPolicyWorkerServer(PolicyWorkerServer):
    """Reuse Track S packet validation, feedback sealing and PID transitions."""

    def handle(self, message):
        if isinstance(message, dict) and message.get("cmd") == "reset":
            validate_request(message)
            options = message["config"].copy()
            arm = options.pop("arm", "B0" if message["mode"] == "base" else "G6")
            keys = ("prior_model_path", "thresholds", "guard_config", "follower_tail",
                    "action_consistent", "rear_mode", "library_version", "clean_projection",
                    "require_full_history", "tree_json_path", "leaf_support", "leaf_support_path",
                    "discover_prior_probe", "allow_learned_residual")
            extra = {k: options.pop(k) for k in keys if k in options}
            config = TrackSConfig(**options)
            executor = UnifiedContingencyExecutor(arm, config, **extra)
            planner = TrackSPlanner(config)
            planner.reset(message["episode_id"])
            self.planner, self.executor = planner, executor
            self.pending = None
            self._seen = set()
            self._last_ns = -1
            return dict(ok=True, schema=SCHEMA_VERSION, arm=arm, prior_sha256=executor.prior_sha256,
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
        if e.route_status == "UNSUPPORTED_LEAF_PASS":
            reply.update(command_guard_state=receipt.guard_state, guard_state="INSUFFICIENT_SUPPORT")
        if e.arm not in ("B0", "B0_emg"):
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
