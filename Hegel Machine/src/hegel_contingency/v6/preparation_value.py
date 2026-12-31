"""Causal finite-policy comparison and execution through the V6 visible shield."""
from dataclasses import dataclass, replace
from math import hypot, isfinite
from types import MappingProxyType
from typing import Optional, Tuple

import numpy as np

from .actuator_envelope import CARLA_DELAY_TICKS, BrakingPlantEnvelope
from .contingency_bank import (
    VisibilitySpeedEnvelope, WeightedContract, build_contingency_candidates, direct_action,
)
from .curved_path import sample_path_pose_and_curvature
from .execution_receipt import OPPORTUNITY_STAGES, V6TickReceipt
from .information_model import InformationTimingModel
from .native_preview import DirectControlPreviewer, VadNativePreviewer
from .occlusion_loci import (
    OCCLUDED_WITH_SUPPORT, extract_occlusion_loci, physical_emergence_bank,
    signed_conflict_gaps, signed_physical_gaps,
)
from .swept_footprint import _follower
from .visible_shield import VisibleShield, _with_dropouts


# turn21_carla0915_actuation_chronology.json, steps 86–93. Allow four
# ticks for emergency brake buildup, independently of pedal transport.
BRAKE_ONSET_LAG_S = 0.20
WAIT_DELAYS = (0.25, 0.50)
PREPARATION_STAGES = (
    "perception_supported", "occlusion_locus_detected", "conflict_reachable",
    "waiting_loses_feasibility", "preparation_feasible", "preparation_preferred",
    "native_command_changed", "applied_control_changed",
)
_H = .05
_FIFO = max(CARLA_DELAY_TICKS)
_T = np.arange(81)*_H
_WAIT = np.array((0.,) + WAIT_DELAYS)[:, None, None]


@dataclass(frozen=True)
class LossWeights:
    contact: float = 8.
    severity: float = 4.
    rear: float = 10.
    legal: float = 5.
    progress: float = .30
    comfort: float = .08

    def __post_init__(self):
        if any(not isfinite(w) or w < 0 for w in vars(self).values()):
            raise ValueError("loss weights must be finite and nonnegative")


def robust_cvar_loss(empty, hazard, prior_prob_bounds, *, alpha=.90, risk_weight=.25):
    """Exact worst E + lambda CVaR for a two-point ambiguity interval.

    Both terms are monotone in the mass on the larger loss. The upper
    tail includes just enough of the smaller atom to fill 1 - alpha.
    """
    low, high = prior_prob_bounds
    if (not 0. <= low <= high <= 1. or not 0. <= alpha < 1.
            or not isfinite(risk_weight) or risk_weight < 0):
        raise ValueError("invalid probability or risk aversion")
    empty, hazard = np.asarray(empty), np.asarray(hazard)
    worst_mass = np.where(hazard >= empty, high, 1.-low)
    mean_mass = worst_mass + risk_weight*np.minimum(1., worst_mass/(1.-alpha))
    return (1.+risk_weight)*np.minimum(empty, hazard) + mean_mass*np.abs(hazard-empty)


def resolution_weights(contracts):
    """Split each physical cell's mass among duplicates, independent of row ID."""
    keys = [(c.delta_v, c.lateral, c.duration_fraction, getattr(c, "speed_cap_mps", None))
            for c in contracts]
    counts = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    return np.array([getattr(c, "weight", 1.)/counts[k] for c, k in zip(contracts, keys)])


@dataclass(frozen=True)
class PreparationValue:
    contract: Optional[WeightedContract] = None
    vop_t: float = 0.
    delta_a: Tuple[float, float] = (0., 0.)
    j_prep: float = 0.
    j_wait: Tuple[float, float] = (0., 0.)
    critical_deadline: bool = False
    preferred: bool = False
    loses_feasibility: bool = False

    @property
    def delta_a_max(self):
        return max(self.delta_a)


def _take(values, indices):
    return np.take_along_axis(values, indices[..., None], axis=-1)


def _integrate(speed):
    arc = np.zeros_like(speed)
    np.cumsum((speed[..., 1:]+speed[..., :-1])*(_H/2), axis=-1, out=arc[..., 1:])
    return arc


def _path_poses(obs, arc, offsets):
    path = obs.native_trajectory_xy or obs.route_waypoints_local
    if not path:
        return arc, offsets, np.zeros_like(arc)
    # The six predicted waypoints may end before the comparison horizon.
    # Continue the last nonstationary tangent instead of clamping the ego.
    end = path[-1]
    start = next((p for p in reversed(path[:-1]) if p != end), (0., 0.))
    dx, dy = end[0]-start[0], end[1]-start[1]
    length = (dx*dx+dy*dy)**.5
    if not length:
        return arc, offsets, np.zeros_like(arc)
    extension = (end[0]+dx*200./length, end[1]+dy*200./length)
    x, y, yaw, _ = sample_path_pose_and_curvature(path+(extension,), arc)
    return x-offsets*np.sin(yaw), y+offsets*np.cos(yaw), yaw


def _prefix(obs, history, b, contracts, commands):
    """Root trajectories with one tick of onset uncertainty, shared across worlds."""
    v = obs.ego.speed_mps
    native = 3.*obs.native_command[0] - b*obs.native_command[1]
    # The last column is never preparing. It is available to both wait
    # optimizations, including a pass before the crossing window.
    acceleration = np.array([3.*u.throttle-b*u.brake for u in commands] + [native])[None, :, None]
    # CARLA 0.9.15 (turn21_carla0915_actuation_chronology.json) releases a
    # brake immediately. Use the greater of d=0 and d=1 acceleration in the
    # first interval, so the old pedal cannot subsidize a throttle release.
    previous = (3.*history[-1][0] - b*history[-1][1] if history else
                min(3., max(0., obs.ego.accel_mps2)))
    first = np.where(_WAIT > 0., native, acceleration)
    v_pending = np.maximum(0., v + _H*np.maximum(previous, first))
    loss = np.array([c.delta_v for c in contracts]+[0.])[None, :, None]
    offset = np.array([c.lateral for c in contracts]+[0.])[None, :, None]
    elapsed = np.maximum(0., _T-_FIFO*_H)
    active = np.maximum(0., elapsed-_WAIT)
    v_start = np.maximum(0., v_pending + native*np.minimum(elapsed, _WAIT))
    # Hold the executable first pedal up to the requested loss, then coast.
    # A native brake remains in force when the request is no stronger.
    change = acceleration*active
    change = np.where(acceleration < min(0., native), np.maximum(change, -loss), change)
    speed = np.maximum(0., v_start+change)
    speed[..., 0] = v
    u = np.minimum(1., active/1.5)
    offsets = offset*u**3*(10.+u*(-15.+6.*u))
    return speed, _integrate(speed), offsets, native


def _branches(speed, arc, reveal, b, native):
    """Two continuations with a common prefix through confirmation + actuation.

    Resolution during a mandatory wait cannot revoke a queued native command.
    Both hold-course passage and full yielding are available after resolution.
    """
    ticks = np.ceil(np.minimum(reveal, _T[-1])/_H - 1e-10).astype(int)
    k = np.minimum(len(_T)-1, _FIFO + np.maximum(ticks, np.rint(_WAIT[..., 0]/_H).astype(int)))
    return _continuations(speed, arc, k, b, native)


def _continuations(speed, arc, k, b, native):
    """Continue the same root trajectory up to each absolute switch tick."""
    after = np.maximum(0., _T - _T[k][..., None])
    v0, d0 = _take(speed, k), _take(arc, k)

    def continue_with(a, lag_s=0.):
        elapsed, start = after, d0
        if lag_s:
            # Coast at the switch speed until emergency braking takes effect.
            coast = np.minimum(after, lag_s)
            elapsed = after - coast
            start = d0 + v0*coast
        if a < 0:
            elapsed = np.minimum(elapsed, v0/-a)
        v = np.where(after > 0., np.maximum(0., v0+a*elapsed), speed)
        d = np.where(after > 0., start + elapsed*(v0+.5*a*elapsed), arc)
        return v, d

    return continue_with(native), continue_with(-b, lag_s=BRAKE_ONSET_LAG_S)


def _rear_limit(obs):
    limit = None
    for tr in obs.tracks:
        if not _follower(tr, obs.ego, obs.measurement_age_s):
            continue
        x, vx = tr.center_xy[0], tr.velocity_xy[0]
        dt = np.minimum(np.maximum(_T-1.3, 0.), vx/5.)
        demand = (x + (tr.length_m + obs.ego.length_m)/2 + tr.pos_sigma_m
                  + vx*np.minimum(_T, 1.3) + dt*(vx-2.5*dt))
        limit = demand if limit is None else np.maximum(demand, limit)
    return limit


def _contact_loss(speed, contact, weights):
    # Interpolate on the first overlapping visit, including contacts
    # shorter than a simulator tick and entries after a disjoint safe pass.
    tick = np.minimum(contact, _T[-1])/_H
    k = np.minimum(tick.astype(int), len(_T)-2)
    impact_speed = (_take(speed, k)[..., 0]*(1.-(tick-k))
                    + _take(speed, k+1)[..., 0]*(tick-k))
    return np.isfinite(contact)*(weights.contact + weights.severity*(impact_speed/8.)**2)


def _common_loss(ego, branch, offsets, reference, rear, weights):
    """Costs independent of crossing location, emergence and information."""
    speed, arc = branch
    rear_hit = False if rear is None else np.any(arc <= rear, axis=-1)
    stop = min((d for d in (ego.red_light_stop_dist_m, ego.stop_sign_dist_m) if d is not None),
               default=np.inf)
    legal = ((arc[..., -1] > stop) |
             (speed.max(axis=-1) > max(ego.speed_limit_mps, ego.speed_mps)+1e-8))
    progress = np.maximum(0., reference-arc[..., -1])/max(1., reference)
    # Integrated acceleration variation is total absolute jerk. Ignore
    # pending commands shared by all continuations.
    accel = np.diff(speed[..., _FIFO:], axis=-1)/_H
    comfort = np.abs(np.diff(accel, axis=-1)).sum(axis=-1)/10. + np.abs(offsets[..., -1])
    common = (weights.rear*rear_hit + weights.legal*legal + weights.progress*progress
              + weights.comfort*comfort)
    return common, rear_hit | legal


def _world_loss(obs, locus, branch, offsets, reveal, reference, rear, weights):
    """Path A couples the crossing window to each trajectory's reveal."""
    speed, arc = branch
    x, y, yaw = _path_poses(obs, arc, offsets)
    _, contact = signed_conflict_gaps(_T, x, y, yaw, locus, reveal, length_m=obs.ego.length_m,
                                     width_m=obs.ego.width_m, return_contact=True)
    common, violation = _common_loss(obs.ego, branch, offsets, reference, rear, weights)
    return common, common + _contact_loss(speed, contact, weights), ~violation & np.isinf(contact)


def _physical_contacts(obs, locus, branch, offsets, enter, leave, first, row, col, k, roots):
    """Switches after the last crossing share the root's exact contact times."""
    end = min(len(_T), int(np.searchsorted(_T, leave[-1])) + 1)
    early = (k >= first[row, col, 0]) & (k < end-1)
    # Each root has a final no-switch row. Use that one row for every
    # switch too late to affect any crossing, including censored clocks.
    inspect = np.concatenate((roots, np.flatnonzero(early)))
    # Reject unreachable windows before projecting thousands of poses onto
    # a curved route. The centre's distance is bounded by arc plus offset.
    # A constant-twist interval bows at most half its chord off the segment,
    # whose length is at most one speed step plus two lateral offsets.
    ego = obs.ego
    radius = .5*hypot(ego.length_m, ego.width_m) + locus.conflict_radius_m
    margin = 2.*np.max(np.abs(offsets[..., -1])) + .5*_H*(ego.speed_mps + 3.*_T[-1])
    reach = hypot(*locus.conflict_xy) - radius - margin
    possible = branch[1][inspect, end-1] >= reach
    contact = np.full((len(inspect), len(enter)), np.inf)
    if possible.any():
        ids = inspect[possible]
        # Include the interval straddling the earliest possible contact.
        arc = branch[1][ids, :end]
        start = max(0, int((arc >= reach).argmax(axis=-1).min())-1)
        x, y, yaw = _path_poses(obs, arc[:, start:], offsets[ids, start:end])
        _, contact[possible] = signed_physical_gaps(
            _T[start:end], x, y, yaw, locus, enter, leave, length_m=ego.length_m,
            width_m=ego.width_m, return_contact=True)
    out = contact[:len(roots)].reshape(first.shape)[row, col]
    out[early] = contact[len(roots):]
    return out


def _separated_losses(obs, estimates, speed, arc, offsets, b, native, reference, rear, weights):
    """Optimize over nested sets of switches on a shared 20 Hz time grid.

    Each world permits every switch at or after its information time and
    mandatory wait, plus the onset tick. Switching at the horizon keeps the
    root throughout. Delaying information can only remove alternatives.
    """
    worlds = []
    for locus, reveal in estimates:
        emergence, enter, leave = physical_emergence_bank(locus, horizon_s=_T[-1])
        info = np.maximum(np.broadcast_to(reveal, speed.shape[:-1])[..., None], emergence)
        ticks = np.ceil(np.minimum(np.maximum(_WAIT, info), _T[-1])/_H - 1e-10).astype(int)
        worlds.append((locus, enter, leave, np.minimum(ticks + _FIFO, len(_T)-1)))
    # Materialize each reachable switch only once, across all loci. The
    # chronological switch rows for each (wait, root) are contiguous.
    earliest = np.minimum.reduce([first[..., :1] for _, _, _, first in worlds])
    row, col, k = np.nonzero(np.arange(len(_T)) >= earliest)
    roots = np.flatnonzero(k == len(_T)-1)
    starts = np.r_[0, 1 + roots[:-1]]
    hold, brake = _continuations(speed[row, col], arc[row, col], k, b, native)
    lateral = offsets[row, col]
    common = [_common_loss(obs.ego, branch, lateral, reference, rear, weights)
              for branch in (hold, brake)]
    # A negative observation cannot rule out a later emergence at any locus.
    # Each (wait, root) has one empty continuation, chosen from the native
    # switches after *all* final observation ticks, including actuation.
    empty_first = np.maximum.reduce([first[..., -1] for _, _, _, first in worlds])
    empty = np.where(k >= empty_first[row, col], common[0][0], np.inf)
    clear_cost = np.minimum.reduceat(empty, starts).reshape(empty_first.shape)
    for locus, enter, leave, first in worlds:
        # A positive observation permits recourse at this world's own tick.
        # Its options always include continuing along the shared empty path.
        allowed = k[:, None] >= first[row, col]
        hazard = np.full(allowed.shape, np.inf)
        feasible = np.zeros_like(allowed)
        for branch, (cost, violation) in zip((hold, brake), common):
            contact = _physical_contacts(obs, locus, branch, lateral, enter, leave,
                                         first, row, col, k, roots)
            loss = cost[:, None] + _contact_loss(branch[0][:, None, :], contact, weights)
            np.minimum(hazard, loss, where=allowed, out=hazard)
            feasible |= allowed & ~violation[:, None] & np.isinf(contact)
        optimal = np.minimum.reduceat(hazard, starts, axis=0).reshape(first.shape)
        reachable = np.logical_or.reduceat(feasible, starts, axis=0).reshape(first.shape)
        yield clear_cost, optimal.max(axis=-1), reachable.all(axis=-1)


def evaluate_preparation(obs, loci, contracts, actuator_envelope=None, *, timing_model=None,
                         commands=None, history=None, weights=LossWeights(), eta_t=.05,
                         eps_a=.05, alpha=.90, risk_weight=.25,
                         separate_physical_clock=False) -> PreparationValue:
    """Optimize over the finite bank, with worst-case loss across supported loci.

    Columns are root actions. Conditional recourse may depend on the resolved
    crossing, but the root (including its wait) is shared over all worlds.
    The final, independent two-plant swept verification belongs to the shield.
    """
    active = tuple(l for l in loci if l.support_status == OCCLUDED_WITH_SUPPORT)
    if not active or not contracts:
        return PreparationValue()
    plant = actuator_envelope if actuator_envelope is not None else BrakingPlantEnvelope()
    clock = timing_model if timing_model is not None else InformationTimingModel()
    if commands is None:
        commands = tuple(direct_action(obs, c, plant).command for c in contracts)
    if len(commands) != len(contracts):
        raise ValueError("expected one preview per contract")
    if history is None:
        history = obs.applied_command_history
    b = plant.b_lower(obs.ego.speed_mps, 1.)
    speed, arc, offsets, native = _prefix(obs, history, b, contracts, commands)
    x, y, _ = _path_poses(obs, arc, offsets)
    reference = float(arc[0, -1, -1])
    rear = _rear_limit(obs)
    mass = resolution_weights(contracts)
    costs = np.zeros(speed.shape[:-1])
    delta = np.zeros(2)
    deadline = False
    ks = _FIFO + np.rint(_WAIT[:, 0, 0]/_H).astype(int)
    v_wait = speed[0, -1, ks]
    stopping = arc[0, -1, ks] + v_wait*BRAKE_ONSET_LAG_S + v_wait**2/(2.*b)
    estimates = [(locus, clock.estimate_bank(obs, locus, _T, x, y, plant)) for locus in active]
    if separate_physical_clock:
        separated = _separated_losses(obs, estimates, speed, arc, offsets, b, native,
                                      reference, rear, weights)
    for locus, reveal in estimates:
        if separate_physical_clock:
            empty, hazard, feasible = next(separated)
        else:
            clear, brake = _branches(speed, arc, reveal, b, native)
            empty, passage, through_ok = _world_loss(
                obs, locus, clear, offsets, reveal, reference, rear, weights)
            _, yield_loss, yield_ok = _world_loss(
                obs, locus, brake, offsets, reveal, reference, rear, weights)
            hazard = np.minimum(passage, yield_loss)
            feasible = through_ok | yield_ok
        objective = robust_cvar_loss(empty, hazard, locus.prior_prob_bounds,
                                     alpha=alpha, risk_weight=risk_weight)
        np.maximum(costs, objective, out=costs)
        measure = feasible[:, :-1] @ mass
        np.maximum(delta, measure[0]-measure[1:], out=delta)
        entry = locus.path_arc_s_m - obs.ego.length_m/2 - locus.conflict_radius_m
        deadline |= bool(stopping[0] <= entry < stopping[-1])

    best = int(costs[0, :-1].argmin())
    immediate = float(costs[0, best])
    wait = tuple(map(float, costs[1:].min(axis=1)))
    vop = min(wait) - immediate
    return PreparationValue(contracts[best], vop, tuple(map(float, delta)), immediate, wait,
                            deadline, vop > eta_t, deadline or bool(delta.max() > eps_a))


@dataclass(frozen=True)
class ContingencyReceipt(V6TickReceipt):
    """A V6 receipt with typed planning evidence alongside the core stages."""

    def __post_init__(self):
        chain = dict(self.opportunity_chain)
        for key in PREPARATION_STAGES:
            if type(chain.get(key)) is not bool:
                raise ValueError("invalid preparation stage")
        if (chain["first_rejection_stage"] not in PREPARATION_STAGES + (None,)
                or type(chain["active_loci_count"]) is not int or chain["active_loci_count"] < 0
                or not all(isfinite(chain[k]) for k in ("vop_t", "delta_a_max"))):
            raise ValueError("invalid preparation evidence")
        # Let the unmodified core validate its own nine flags and every
        # execution invariant before sealing the extended immutable mapping.
        object.__setattr__(self, "opportunity_chain", {k: chain[k] for k in OPPORTUNITY_STAGES})
        super().__post_init__()
        object.__setattr__(self, "opportunity_chain", MappingProxyType(chain))


def _physical_veto(shield, obs, history, plant, proposal, standard):
    """Never put an infeasible preventive command in the mitigation pool."""
    tracks = _with_dropouts(obs, shield._previous)
    _, _, sweep, road, terminal = shield._verify(
        obs, tracks, history, plant, (proposal,)+standard, first_only=True)
    if sweep.visible_reason[0] or sweep.rear_reason[0]:
        return sweep.visible_reason[0] or sweep.rear_reason[0]
    if road[0] <= 0:
        return "road/boundary"
    return terminal[0]


class _PolicyPreview:
    """Bind the shield's reference slot to a previously previewed policy.

    VisibleShield always prefers its feasible reference. A gated preparation
    therefore becomes the *policy* reference for verification. The original
    native action remains an alternative. Only names/order change here.
    Commit resolves the slot back to the exact original PID fork by identity.
    """

    def __init__(self, previewer, standard, winner):
        self.previewer = previewer
        self.winner = winner
        self.original = standard
        self.actions = standard
        if winner is not None:
            self.original = (winner,) + standard
            self.actions = (replace(winner, action_id="a_base"),
                            replace(standard[0], action_id="a_native")) + standard[1:]

    def preview(self, obs, *, v_cap, preventive):
        if preventive != (() if self.winner is None else (self.winner,)):
            raise ValueError("policy differs from preview")
        return self.actions

    def commit(self, selected):
        index = next(i for i, action in enumerate(self.actions) if selected is action)
        return self.previewer.commit(self.original[index])

    @property
    def u_feedback(self):
        return self.previewer.u_feedback

    def original_id(self, name):
        if self.winner is not None:
            if name == "a_base":
                return self.winner.action_id
            if name == "a_native":
                return "a_base"
        return name


class V6Controller:
    """One episode, one preview bank and one VisibleShield commitment per tick."""

    _CLOCKS = {"geom": "geometric", "full": "survival",
               "full_fixed_delay": "fixed_delay", "full_shuffled": "shuffled",
               "geom_sep": "geometric", "full_sep": "survival",
               "full_sep_fixed_delay": "fixed_delay", "full_sep_shuffled": "shuffled"}

    def __init__(self, mode="full", previewer=None, *, actuator_envelope=None, timing_model=None,
                 eta_t=.05, eps_a=.05, seed=0, weights=LossWeights(), alpha=.90, risk_weight=.25):
        if mode not in ("emg", "viscap") and mode not in self._CLOCKS:
            raise ValueError("unknown V6 controller mode")
        if not all(isfinite(v) and v >= 0. for v in (eta_t, eps_a, risk_weight)) or not 0 <= alpha < 1:
            raise ValueError("invalid preparation gate or risk parameters")
        self.mode = mode
        self.separate_physical_clock = "_sep" in mode
        self.previewer = previewer if previewer is not None else DirectControlPreviewer()
        self.shield = VisibleShield(self.previewer, plant=actuator_envelope)
        self.timing_model = timing_model or InformationTimingModel(
            self._CLOCKS.get(mode, "geometric"), seed=seed)
        self.eta_t, self.eps_a = eta_t, eps_a
        self.weights, self.alpha, self.risk_weight = weights, alpha, risk_weight
        self.last_value = PreparationValue()
        self.last_loci = ()

    def step(self, obs) -> V6TickReceipt:
        shield = self.shield
        loci = extract_occlusion_loci(obs)
        active = tuple(l for l in loci if l.support_status == OCCLUDED_WITH_SUPPORT)
        perception = bool(active or (not loci and obs.ego.geometry_valid))
        flags = dict(observed=perception, occluder=bool(loci), conflict=bool(active),
                     reachable=bool(active))
        value, contracts = PreparationValue(), ()
        # Leave low-speed launches and pulse termination entirely to G1.
        if (self.mode != "emg" and active and obs.ego.speed_mps > shield.release.low_speed_mps
                and shield.release.state == "BASE"):
            history, plant = shield._forecast(obs)
            if self.mode == "viscap":
                cap = VisibilitySpeedEnvelope(plant).build(obs, active)
                if cap is not None:
                    contracts = (cap,)
                    value = PreparationValue(cap, preferred=True, loses_feasibility=True)
            else:
                contracts = build_contingency_candidates(obs, active, plant)

        policy = proposal = winner = None
        changed = feasible = False
        veto = ""
        if contracts:
            extras = contracts if isinstance(self.previewer, VadNativePreviewer) else tuple(
                direct_action(obs, c, plant) for c in contracts)
            # Above the launch range v_cap <= 1 can never create a creep row.
            bank = self.previewer.preview(obs, v_cap=1., preventive=extras)
            standard, proposed = bank[:-len(extras)], bank[-len(extras):]
            if (not standard or standard[0].command.as_tuple() != obs.native_command
                    or any(a.action_id != c.contract_id for a, c in zip(proposed, contracts))):
                raise AssertionError("preview lost native or contract identity")
            if self.mode != "viscap":
                value = evaluate_preparation(
                    obs, active, contracts, plant, timing_model=self.timing_model,
                    commands=tuple(a.command for a in proposed), history=history,
                    eta_t=self.eta_t, eps_a=self.eps_a, weights=self.weights,
                    alpha=self.alpha, risk_weight=self.risk_weight,
                    separate_physical_clock=self.separate_physical_clock)
            proposal = proposed[contracts.index(value.contract)]
            changed = proposal.command != standard[0].command
            if value.loses_feasibility:
                veto = _physical_veto(shield, obs, history, plant, proposal, standard)
                feasible = not veto
                if feasible and value.preferred and changed:
                    winner = proposal
            policy = _PolicyPreview(self.previewer, standard, winner)
            shield.previewer = policy

        try:
            raw = shield.tick(obs, preventive=() if winner is None else (winner,),
                              opportunity_chain=flags, policy_reference=winner)
        finally:
            shield.previewer = self.previewer
        self.last_loci, self.last_value = loci, value
        evidence = vars(raw).copy()
        reasons = dict(raw.first_rejection_reason_by_candidate)
        action_id = raw.selected_action_id
        if winner is not None:
            action_id = policy.original_id(action_id)
            reasons = {policy.original_id(k): v for k, v in reasons.items()}
            # Restore the native-control baseline.
            # No verified/issued/feedback command is ever rewritten.
            base = standard[0].command
            evidence.update(u_base=base, overlay_override=raw.u_issued != base)
            if raw.shield_status == "BASE_PASS":
                evidence["shield_status"] = "SHIELD_MODULATED"
            shield._last_action = action_id
        if veto:
            reasons[proposal.action_id] = veto
        selected = winner is not None and winner.action_id == action_id
        verified = winner is not None and winner.action_id not in reasons
        if selected and not verified:
            raise AssertionError("rejected preparation entered mitigation")
        chain = dict(raw.opportunity_chain)
        chain.update(proposed=bool(value.preferred and value.loses_feasibility and changed),
                     verified=verified, selected=selected,
                     issued=selected, feedback=selected, perception_supported=perception,
                     occlusion_locus_detected=bool(loci), conflict_reachable=bool(active),
                     waiting_loses_feasibility=value.loses_feasibility,
                     preparation_feasible=feasible, preparation_preferred=value.preferred,
                     native_command_changed=changed, applied_control_changed=evidence["overlay_override"],
                     vop_t=value.vop_t, delta_a_max=value.delta_a_max, active_loci_count=len(active))
        chain["first_rejection_stage"] = next((k for k in PREPARATION_STAGES if not chain[k]), None)
        return ContingencyReceipt(**dict(evidence, selected_action_id=action_id,
                                         candidate_contract_ids=tuple(c.contract_id for c in contracts),
                                         first_rejection_reason_by_candidate=reasons,
                                         opportunity_chain=chain))
