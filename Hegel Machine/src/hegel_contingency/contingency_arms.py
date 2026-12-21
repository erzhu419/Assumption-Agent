"""Track S comparators and matched, causal 20 Hz contingency policies.

The worker accepts hc-ipc/1. Run as a module or pass this file directly to
WorkerProcessClient. Evaluation metadata, scripted mechanisms and world state
are deliberately absent from the interface.
"""
from __future__ import annotations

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
from .contracts import Command
from .firewall import assert_no_forbidden_eval_path
from .guard import ManeuverPhase, RegularizedKnowledgeGuard, SupportRegion
from .ipc_protocol import SCHEMA_VERSION, decode_msg, encode_msg, validate_request
from .lattice import (
    BASE, GRID, CorridorObstacle, Feasibility, KinematicEnvelope, NestedPolicyLibrary, OccluderBox,
    PreventiveContract, RearFollowerState, SceneGeometry, build_nested_delay_library,
)
from .locus_features import (
    B3ResidualModel, extract_causal_locus_tensor, track_s_history_to_frames,
)
from .receipts import CommandReceipt, canonical_digest
from .track_s import (
    DT, FrontPriorModel, PolicyWorkerServer, TrackSConfig, TrackSContingencyExecutor,
    TrackSObservation, TrackSPlanner, _clip, _pursuit,
)
from .triggers import ARMS, TriggerInputs, TriggerThresholds, evaluate_trigger


ALL_ARMS = ("B0", "B1", "B1+", "B2", "B3", "Bsim", "B4a", "B4b",
            "B4c", "B5", "Bforward", "Bretrieval") + ARMS
_GUARDED = ("G6", "Bforward", "Bretrieval", "Bsim")
_HEURISTIC = ("B1", "B1+", "B2", "B3")
_UNGUARDED_G6 = ("B4a", "B4b", "B4c")
_NO_REAR = ("B4a", "B4c")
_LONGITUDINAL = tuple(q for q in GRID if q.lateral == 0.)
_GRID = {q.contract_id: q for q in GRID}
_HORIZON = 2.5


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


def _imminent_visible_threat(obs, previous):
    """A revealed actor within 28 m occupies or will enter the corridor within 2 s."""
    for track in obs.visible_front_tracks:
        if track.get("kind") == "occluder" or track["gap_m"] > 28.:
            continue
        y = track.get("lateral_m", 0.)
        if abs(y) <= 1.8:
            return True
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
) -> SceneGeometry | None:
    """Build a lane-frame scene, or None when there is no observed front locus.

    Longitudinal measurements are bumper gaps. The lattice origin is the ego
    centre. A visible actor has already been revealed, even with a van nearby.
    """
    state = observation.ego
    ego = KinematicEnvelope(v0=state["speed_mps"], a0=state["accel_mps2"],
                            y0=state["lateral_offset_m"], max_decel=config.ego_brake_mps2,
                            rho=config.ego_delay_s)
    visible, van = _front(observation)
    box = None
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
    elif van is not None:
        s = ego.length / 2 + van["gap_m"]
        y = ego.y0 + van.get("lateral_m", 0.)
        box = OccluderBox(s, s + 5.5, y - 1., y + 1.)
        # Unseen pedestrian starts immediately beyond the van, crosses from
        # its far lateral edge through the near edge at walking speed.
        sign = math.copysign(1., y)
        edge = y + sign
        x = box.s_hi + 1.
        obstacle = CorridorObstacle(x, x + .8, edge - .4, edge + .4, v_y=-sign * 1.5)
    else:
        return None
    rear = None
    follower = _closest(observation.visible_rear_tracks)
    if follower:
        rear = RearFollowerState(follower["gap_m"], follower["speed_mps"],
                                 config.follower_brake_mps2, config.follower_delay_s,
                                 config.rear_buffer_m, _tail(config, follower_tail))
    return SceneGeometry(ego, obstacle, rear, box, _HORIZON)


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

    def score(self, features, history=()):
        if self._locus_model is not None:
            if not history:
                raise ValueError("b3-residual/1 prior requires causal front history")
            frames = track_s_history_to_frames(_front_window(history))
            return float(self._locus_model.score(extract_causal_locus_tensor(frames)))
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


def _side_filtered(library, obs):
    """Preserve the grid and policy identities while excluding occupied sides."""
    if not obs.visible_side_tracks:
        return library
    allowed = {q.contract_id for q in GRID if TrackSContingencyExecutor._side_clear(obs, q.lateral)}
    pools = {d: {k: v for k, v in pool.items() if v[0] in allowed}
             for d, pool in library.pools.items()}
    benign = {k: library.benign_utilities[k] for k in pools[0.]}
    latest = max((d for d, pool in pools.items() if len(pool) > 1), default=None)
    return replace(library, pools=pools, benign_utilities=benign, latest_feasible_delay=latest)


def _best_now(library: NestedPolicyLibrary, prior: float | None):
    pools = library.pools if prior is None else library.weighted_pools(prior)[0]
    # pools[0] also contains every delayed policy and a base/mitigation slot.
    now = (pools[0.][r.policy_id] for r in library.evaluations
           if r.delay_s == 0. and r.contract_id != BASE and r.policy_id in pools[0.])
    best = max(now, key=lambda row: (row[1], -abs(_GRID[row[0]].lateral)), default=None)
    return _GRID[best[0]] if best else None


def _quintic(u):
    t = max(0., min(1., u))
    return t**3 * (10. + t * (-15. + 6. * t))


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
        command = _limit_accel(base, accel, config)
        if q.lateral:
            offset = self.y0 + q.lateral * end
            command = replace(command, steer=_clip(base.steer + _pursuit(obs, offset) - _pursuit(obs)))
        return command


class UnifiedContingencyExecutor(TrackSContingencyExecutor):
    """One instance per episode. Only applied feedback changes planner memory."""

    def __init__(self, arm="G6", config=TrackSConfig(), *, prior_model_path=None,
                 thresholds=None, guard_config=None, follower_tail=False):
        if arm not in ALL_ARMS or type(follower_tail) is not bool:
            raise ValueError("invalid arm or follower tail")
        super().__init__("base" if arm == "B0" else "contingency", config)
        self.arm = arm
        self.follower_tail = follower_tail
        self.thresholds = (thresholds if isinstance(thresholds, TriggerThresholds)
                           else TriggerThresholds(**(thresholds or {})))
        if prior_model_path is not None:
            assert_no_forbidden_eval_path(prior_model_path)
        use_model = arm in _UNGUARDED_G6 + ("G1", "G4", "G6", "Bforward")
        self.model = _ResidualPrior(prior_model_path) if use_model and prior_model_path else None
        self.prior_sha256 = self.model.file_sha256 if self.model else None
        self.guard = _guard(guard_config) if arm in _GUARDED else None
        self.settings_digest = canonical_digest(dict(
            arm=arm, config=asdict(config), thresholds=asdict(self.thresholds),
            guard=asdict(self.guard) if self.guard else None, follower_tail=follower_tail,
            model=self.model.digest if self.model else None, prior_sha256=self.prior_sha256))
        self.active_region = self.previous = self.preparation = None
        self._recovery_side = 0.
        self._front_history = []
        self._clear_telemetry()

    def _clear_telemetry(self):
        self.trigger_activate = False
        self.vop_d = self.vop_b0 = self.raw_shrinkage = 0.
        self.selected_contract_id = None
        self.trigger_reason = "no_locus"
        self.parity = (dict(false_safe=[], false_unsafe=[], parity_unresolved=[], parity_checked=0)
                       if self.arm == "Bforward" else {})

    def _rear_gap(self, obs):
        c = self.config
        ego = (obs.ego["speed_mps"], c.ego_brake_mps2, c.ego_delay_s)
        variants = ((c.follower_brake_mps2, c.follower_delay_s),) + _tail(c, self.follower_tail)
        return min((minimum_rear_gap(t["gap_m"], ego, (t["speed_mps"], b, delay))[0]
                    for t in obs.visible_rear_tracks for b, delay in variants), default=None)

    def _prior(self, features):
        if self.arm == "Bsim":
            return _sim_prior(features)
        if self.arm == "Bretrieval":
            return _retrieval_prior(features)
        return self.model.score(features, self._front_history) if self.model else features["b3_score"]

    def _heuristic(self, obs, features):
        cue = bool(features["occluder"] or any(c["kind"] == "occluder" for c in obs.front_cues))
        adjacent = any(abs(t.get("lateral_m", 0.)) > 2. for t in obs.visible_front_tracks)
        if self.arm == "B2":
            active = cue or adjacent or bool(obs.visible_side_tracks or obs.front_cues)
        elif self.arm == "B3":
            active = self.front_prior_score >= self.thresholds.gamma_threat
        else:
            active = cue and (features["gap_m"] <= 30. or bool(obs.front_cues))
        self.trigger_activate = active
        self.trigger_reason = "heuristic" if active else "threshold_missed"
        if active:
            delta = {"B1": 1., "B1+": 1., "B2": 3., "B3": 2.}[self.arm]
            return PreventiveContract(self.arm, delta, 0., .6)
        return None

    def _lattice(self, obs, scene, guard, ttc):
        if scene is None:
            return None
        arm = self.arm
        if arm in _NO_REAR:
            scene = replace(scene, rear=None)
        contracts = _LONGITUDINAL if arm in ("B4a", "B4b") else GRID
        library = build_nested_delay_library(scene, contracts=contracts, forward=arm == "Bforward")
        if arm == "Bforward":
            # Compare identical observations, including after any control
            # divergence. Only the forward verdicts drive this arm.
            backward = build_nested_delay_library(scene)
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
        library = _side_filtered(library, obs)
        if arm == "B5":
            # Earliest feasible intervention with no trigger threshold.
            candidate = _best_now(library, None)
            self.trigger_activate = candidate is not None
            self.trigger_reason = "earliest_feasible" if candidate else "no_immediate_contract"
            return candidate
        prior = self.front_prior_score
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

    def evaluate(self, observation, base_plan, *, controller_memory_digest=None):
        obs = observation
        state = dict(schema=SCHEMA_VERSION, settings=self.settings_digest,
                     memory_before=controller_memory_digest)
        if self.arm == "B0":
            return self._offer(obs, base_plan, base_plan, base_plan, "base", "BYPASSED", state)
        self._clear_telemetry()
        self._front_history.append((obs.decision_ns, {
            "visible_front_tracks": [dict(t) for t in obs.visible_front_tracks],
            "front_cues": [dict(c) for c in obs.front_cues],
        }))
        while self._front_history[0][0] < obs.decision_ns - 2_000_000_000:
            self._front_history.pop(0)
        features, ttc = _features(obs)
        self.front_prior_score = self._prior(features)
        self.rear_min_gap_m = self._rear_gap(obs)
        self.rear_feasible = (self.rear_min_gap_m is None or
                              self.rear_min_gap_m >= self.config.rear_buffer_m)
        rear_ok = self.rear_feasible or self.arm == "B1" or self.arm in _NO_REAR
        scene = observation_to_scene_geometry(obs, self.config, follower_tail=self.follower_tail,
                                              previous=self.previous)
        guard = "ACTIVE" if scene else "OUT"
        if self.guard:
            category = ("visible",) if features["visible"] else ("occluded",) if scene else ("none",)
            guard, self.active_region, _ = self.guard.assess(category, features, self.active_region)
        if self.arm in _HEURISTIC:
            candidate = self._heuristic(obs, features)
            guard = "ACTIVE" if candidate else "OUT"
        else:
            candidate = self._lattice(obs, scene, guard, ttc)

        # Commit the duration and reference once. A later trigger miss does
        # not reset progress or cancel an already selected safe maneuver.
        machine = self.machine
        prep = self.preparation
        if machine.phase == ManeuverPhase.BASE and candidate and guard == "ACTIVE":
            ego = obs.ego
            prep = _Preparation(candidate, obs.decision_ns, ego["speed_mps"],
                                ego["accel_mps2"] if self.arm not in _HEURISTIC else 0.,
                                ego["lateral_offset_m"])
        complete = bool(prep and obs.decision_ns - prep.start_ns >= _HORIZON * 1e9
                        and self.arm not in _HEURISTIC)
        ramp = machine.next_recovery_steer(guard, self.last_applied, base_plan, complete=complete)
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
        if (self.arm not in _HEURISTIC and rear_ok and protecting
                and _imminent_visible_threat(obs, self.previous)):
            proposed = Command(0., proposed.steer, 1.)

        delta_steer = proposed.steer - base_plan.steer
        side = prep.contract.lateral if prep else 0.
        if ramp is not None:
            # Even a sub-threshold ramp can still carry an active lateral shift.
            side = self._recovery_side if self._recovery_side * delta_steer > 0. else 0.
        side_ok = self._side_clear(obs, side) and (
            abs(delta_steer) <= 1e-3 or self._side_clear(obs, delta_steer)
        )
        physical_ok = (rear_ok and side_ok) or (prep is None and ramp is None)
        phase = machine.step(guard, physical_ok, start=prep is not None,
                             commit=prep is not None, complete=complete)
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
            reason = "rear_gap_reject" if not rear_ok else "side_blocked"
            if abs(base_plan.steer) > 1e-3 and not self._side_clear(obs, base_plan.steer):
                selected = replace(base_plan, steer=0.)
        elif not rear_ok:
            reason = "rear_gap_reject"

        state.update(features=features, region=self.active_region,
                     prior=self.front_prior_score, rear_min_gap_m=self.rear_min_gap_m, side_clear=side_ok,
                     trigger=self.trigger_activate, trigger_reason=self.trigger_reason,
                     vop_d=self.vop_d, vop_b0=self.vop_b0, raw_shrinkage=self.raw_shrinkage,
                     preparation=asdict(prep) if prep else None, last_applied=asdict(self.last_applied),
                     recovery={**asdict(machine), "phase": phase.value, "side": self._recovery_side},
                     previous_front=asdict(self.previous) if self.previous else None)
        self.previous = obs
        return self._offer(obs, base_plan, proposed, selected, reason, guard, state)


class UnifiedPolicyWorkerServer(PolicyWorkerServer):
    """Reuse Track S packet validation, feedback sealing and PID transitions."""

    def handle(self, message):
        if isinstance(message, dict) and message.get("cmd") == "reset":
            validate_request(message)
            options = message["config"].copy()
            arm = options.pop("arm", "B0" if message["mode"] == "base" else "G6")
            extra = {k: options.pop(k) for k in ("prior_model_path", "thresholds", "guard_config",
                                                 "follower_tail") if k in options}
            config = TrackSConfig(**options)
            executor = UnifiedContingencyExecutor(arm, config, **extra)
            planner = TrackSPlanner(config)
            planner.reset(message["episode_id"])
            self.planner, self.executor = planner, executor
            self.pending = None
            self._seen = set()
            self._last_ns = -1
            return dict(ok=True, schema=SCHEMA_VERSION, arm=arm, prior_sha256=executor.prior_sha256)
        if isinstance(message, dict) and message.get("cmd") == "step":
            self._start = perf_counter_ns()
        else:
            validate_request(message)
        return super().handle(message)

    def _response(self, receipt):
        e = self.executor
        reply = super()._response(receipt)
        if e.arm != "B0":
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
                    **e.parity)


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
