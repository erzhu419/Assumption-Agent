"""Causal finite-policy comparison and execution through the V6 visible shield."""
from copy import copy
from dataclasses import dataclass, replace
from math import hypot, isfinite
from types import MappingProxyType
from typing import Optional, Tuple

import numpy as np

from ..canonical import canonical_digest
from .actuator_envelope import CARLA_DELAY_TICKS, BrakingPlantEnvelope
from .contingency_bank import (
    VisibilitySpeedEnvelope, WeightedContract, build_contingency_candidates, direct_action,
)
from .crossing_clearance import (
    BRAKE_ONSET_LAG_S, evaluate_crossing_clearance, verify_joint_continuations,
)
from .curved_path import sample_path_pose_and_curvature
from .execution_receipt import OPPORTUNITY_STAGES, V6TickReceipt
from .information_model import InformationTimingModel
from .native_preview import CandidateAction, ControlCommand, DirectControlPreviewer, VadNativePreviewer
from .occlusion_loci import (
    OCCLUDED_WITH_SUPPORT, extract_occlusion_loci, physical_emergence_bank,
    signed_conflict_gaps, signed_physical_gaps,
)
from .swept_footprint import _follower
from .visible_shield import VisibleShield, _with_dropouts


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
_AFTER = np.maximum(0., _T - _T[:, None])
_COAST = np.minimum(_AFTER, BRAKE_ONSET_LAG_S)
_BRAKING = _AFTER - _COAST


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


def _distinct_indices(contracts, commands, native_command=None):
    """Keep the first contract for each executable command outside the native column."""
    if len(commands) != len(contracts):
        raise ValueError("expected one preview per contract")
    native_key = tuple(round(x, 4) for x in native_command) if native_command is not None else None
    representatives = {}
    for i, command in enumerate(commands):
        key = tuple(round(x, 4) for x in command.as_tuple())
        if key != native_key:
            representatives.setdefault(key, i)
    return tuple(representatives.values())


def resolution_weights(contracts, *, commands=None):
    """Split each physical cell's mass among duplicates, independent of row ID."""
    if commands is not None:
        # Recompute the original Voronoi quadrature after executable
        # deduplication. A distinct cap subdivides speed cells, it does
        # not add a unit of probability. Coincident losses share a cell.
        indices = _distinct_indices(contracts, commands)
        cells = {}
        offsets = {}
        for i in indices:
            c = contracts[i]
            if c.lateral:
                offsets.setdefault(round(c.lateral, 3), []).append(i)
            else:
                cells.setdefault(c.delta_v, []).append(i)
        losses = sorted(cells)
        maximum = losses[-1] if losses else 0.
        edges = [0.] + [(a+b)/2 for a, b in zip(losses, losses[1:])] + [maximum]
        mass = np.zeros(len(contracts))
        for dv, lo, hi in zip(losses, edges, edges[1:]):
            mass[cells[dv]] = (hi-lo)/len(cells[dv])
        for rows in offsets.values():
            mass[rows] = 1./len(rows)
        return mass/(maximum + len(offsets) or 1.)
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
    j_m: float = 0.
    safety_gain: bool = False
    witness_tail_id: str = ""
    rejections: Tuple[Tuple[str, str], ...] = ()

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


def _switch_costs(ego, speed, arc, offsets, row, col, k, b, native, reference, rear, weights):
    """Evaluate _common_loss from prefix statistics and constant-acceleration tails.

    An entire 81-point rollout per switch is unnecessary. After the switch,
    speed is monotone and acceleration is constant until the final fractional
    stopping interval. Its total variation telescopes between those endpoints.
    """
    v0, d0 = speed[row, col, k], arc[row, col, k]
    peak = np.maximum.accumulate(speed, axis=-1)[row, col, k]
    accel = np.diff(speed, axis=-1)/_H
    prior = accel[row, col, k-1]
    variation = np.zeros_like(speed)
    variation[..., _FIFO+2:] = np.abs(np.diff(accel[..., _FIFO:], axis=-1)).cumsum(axis=-1)
    prefix = variation[row, col, k]
    stop = min((d for d in (ego.red_light_stop_dist_m, ego.stop_sign_dist_m) if d is not None),
               default=np.inf)
    # Only ticks where a follower could catch even the earliest full stop
    # require an explicit distance comparison.
    check = ()
    if rear is not None:
        dt = np.minimum(_T, ego.speed_mps/b)
        check = np.flatnonzero(rear >= dt*(ego.speed_mps-.5*b*dt)-1e-9)

    def cost(a, brake):
        coast = _COAST[k, -1] if brake else 0.
        elapsed = (_BRAKING if brake else _AFTER)[k, -1]
        end_speed = np.maximum(0., v0+a*elapsed)
        moving = np.minimum(elapsed, v0/-a) if a < 0 else elapsed
        end = d0 + v0*coast + moving*(v0+.5*a*moving)
        legal = ((end > stop) | (np.maximum(peak, end_speed)
                                  > max(ego.speed_limit_mps, ego.speed_mps)+1e-8))
        progress = np.maximum(0., reference-end)/max(1., reference)
        first = np.maximum(a, -v0/_H)
        last = np.maximum(a, -np.maximum(0., v0+a*(elapsed-_H))/_H)
        jump = np.abs(prior if brake else prior-first)
        jerk = prefix + np.where((k > _FIFO) & (k < len(_T)-1), jump, 0.)
        jerk += np.where(elapsed > 1e-10, np.abs(first-last) + (np.abs(first) if brake else 0.), 0.)
        comfort = jerk/10. + np.abs(offsets[row, col, -1])
        rear_hit = False
        if len(check):
            ticks = k[:, None]
            delay = _COAST[ticks, check] if brake else 0.
            dt = (_BRAKING if brake else _AFTER)[ticks, check]
            v = v0[:, None]
            if a < 0.:
                dt = np.minimum(dt, v/-a)
            tail = d0[:, None] + v*delay + dt*(v+.5*a*dt)
            root = arc[row[:, None], col[:, None], check]
            rear_hit = np.any(np.where(check <= ticks, root, tail) <= rear[check], axis=-1)
        common = (weights.rear*rear_hit + weights.legal*legal + weights.progress*progress
                  + weights.comfort*comfort)
        return common, rear_hit | legal

    return cost(native, False), cost(-b, True)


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


def _contact_loss(speed, contact, weights, *, start=0):
    # Interpolate on the first overlapping visit, including contacts
    # shorter than a simulator tick and entries after a disjoint safe pass.
    tick = np.minimum(contact, _T[start+speed.shape[-1]-1])/_H - start
    k = np.minimum(tick.astype(int), speed.shape[-1]-2)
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


def _response_contacts(obs, locus, speed, arc, offsets, enter, leave, first, row, col, k,
                       b, native, weights, straight):
    """Only sample switches that can affect the physical crossing interval."""
    end = min(len(_T)-1, int(np.searchsorted(_T, leave[-1])))
    ego = obs.ego
    margin = (.5*hypot(ego.length_m, ego.width_m) + locus.conflict_radius_m
              + 2.*np.max(np.abs(offsets[..., -1])) + .5*_H*(ego.speed_mps+3.*_T[-1]))
    reach = hypot(*locus.conflict_xy)-margin
    # Bound every continuation by accelerating immediately from its
    # switch state. A root is its own bound at the last physical tick.
    dt = _AFTER[:end+1, end]
    upper = arc[..., :end+1] + dt*(speed[..., :end+1] + .5*max(0., native)*dt)
    if upper.max() < reach:
        return None
    # Every later switch has exactly the no-switch contact and impact
    # speed. Omit worlds too late to switch, keeping one row per root.
    early = (k < end) & (k >= first.min(axis=-1)[row, col])
    inspect = np.flatnonzero(early | (k == len(_T)-1))
    lookup = np.flatnonzero(k[inspect] == len(_T)-1).reshape(first.shape[:-1])[row, col]
    lookup[early] = np.flatnonzero(k[inspect] < end)
    reachable = upper[row[inspect], col[inspect], np.minimum(k[inspect], end)] >= reach
    if not reachable.any():
        return None
    ids = inspect[reachable]
    r, c, switch = row[ids], col[ids], k[ids]
    # Retain the sample immediately before the earliest possible contact.
    start = max(0, int(np.searchsorted(_T*(ego.speed_mps+1.5*_T), reach))-1)
    span = slice(start, end+1)
    prefix = _T[span] <= _T[switch, None]
    v0, d0 = speed[r, c, switch, None], arc[r, c, switch, None]
    lateral = offsets[r, c, span]
    result = []
    for a, elapsed, origin in ((native, _AFTER[switch, span], d0),
                               (-b, _BRAKING[switch, span], d0 + v0*_COAST[switch, span])):
        if a < 0.:
            np.minimum(elapsed, v0/-a, out=elapsed)
        distance = np.where(prefix, arc[r, c, span], origin+elapsed*(v0+.5*a*elapsed))
        velocity = np.where(prefix, speed[r, c, span], np.maximum(0., v0+a*elapsed))
        if straight:
            x, y, yaw = distance, lateral, 0.
        else:
            x, y, yaw = _path_poses(obs, distance, lateral)
        _, hit = signed_physical_gaps(_T[span], x, y, yaw, locus, enter, leave,
                                      length_m=ego.length_m, width_m=ego.width_m, return_contact=True)
        contact = np.full((len(inspect), len(enter)), np.inf)
        penalty = np.zeros_like(contact)
        contact[reachable] = hit
        penalty[reachable] = _contact_loss(velocity[:, None, :], hit, weights, start=start)
        result.append((contact[lookup], penalty[lookup]))
    return result


def _grouped_response(ticks, allowed, starts, responses):
    """Minimize over a single (switch, pedal) for each observation history.

    Rows enumerate absolute switch times, columns enumerate physical worlds.
    Reduce the contact term *inside* each information set before choosing a
    response. Common loss and legal/rear violations are already per row.
    """
    # Usually ordered by emergence. A shuffled clock can change that order.
    order = None
    if np.any(ticks[:, 1:] < ticks[:, :-1]):
        order = ticks.argsort(axis=1)
        ticks = np.take_along_axis(ticks, order, axis=1)
        allowed = np.take_along_axis(allowed, order, axis=1)
    boundary = np.ones_like(allowed)
    boundary[:, 1:] = ticks[:, 1:] != ticks[:, :-1]
    groups = np.flatnonzero(boundary)
    inverse = boundary.cumsum()-1

    def worst(values):
        return np.maximum.reduceat(values.ravel(), groups)[inverse].reshape(ticks.shape)

    best = np.full(ticks.shape, np.inf)
    severity = np.zeros_like(best)
    feasible = np.zeros_like(allowed)
    for cost, violation, contact, penalty in responses:
        if order is not None:
            penalty = np.take_along_axis(penalty, order, axis=1)
            contact = np.take_along_axis(contact, order, axis=1)

        shared = worst(penalty)
        loss = cost[:, None] + shared
        use = allowed & (loss < best)
        np.copyto(best, loss, where=use)
        np.copyto(severity, shared, where=use)
        feasible |= allowed & ~violation[:, None] & ~worst(np.isfinite(contact))
    optimal = np.minimum.reduceat(best, starts, axis=0)
    # Equal costs choose the first switch, then hold ahead of brake. Keep
    # the severity of this very response for the safety-gain witness.
    lengths = np.diff(np.append(starts, len(best)))
    matching = best == np.repeat(optimal, lengths, axis=0)
    first = np.minimum.reduceat(np.where(matching, np.arange(len(best))[:, None],
                                        len(best)), starts, axis=0)
    selected = np.take_along_axis(severity, first, axis=0)
    reachable = np.logical_or.reduceat(feasible, starts, axis=0)
    return optimal.max(axis=1), reachable.all(axis=1), selected.max(axis=1)


def _separated_losses(obs, estimates, speed, arc, offsets, b, native, reference, rear, weights,
                      *, post_emergence_clock=False):
    """Optimize over nested sets of switches on a shared 20 Hz time grid.

    Each world permits every switch at or after its information time and
    mandatory wait, plus the onset tick. The final row always means no
    switch. A delay preserving or coarsening observation groups can only
    remove alternatives.
    """
    worlds = []
    for locus, reveal in estimates:
        emergence, enter, leave = physical_emergence_bank(locus, horizon_s=_T[-1])
        if post_emergence_clock:
            # Group on the actual observation tick, before the wait or FIFO.
            # Infinity is never an observation, even on the final grid point.
            observed = np.ceil(reveal/_H - 1e-10)
            first = np.maximum(observed, np.rint(_WAIT/_H)) + _FIFO
        else:
            info = np.maximum(np.broadcast_to(reveal, speed.shape[:-1])[..., None], emergence)
            ticks = np.ceil(np.minimum(np.maximum(_WAIT, info), _T[-1])/_H - 1e-10).astype(int)
            first = np.minimum(ticks + _FIFO, len(_T)-1)
            observed = None
        worlds.append((locus, enter, leave, first, observed))
    # Materialize each reachable switch only once, across all loci. The
    # chronological switch rows for each (wait, root) are contiguous.
    earliest = np.minimum.reduce([w[3].min(axis=-1, keepdims=True) for w in worlds])
    grid = np.arange(len(_T))
    row, col, k = np.nonzero((grid >= earliest) | (grid == len(_T)-1))
    roots = np.flatnonzero(k == len(_T)-1)
    starts = np.r_[0, 1 + roots[:-1]]
    if post_emergence_clock:
        path = obs.native_trajectory_xy or obs.route_waypoints_local
        straight = all(y == 0. and x >= prev[0]
                       for prev, (x, y) in zip(((0., 0.),)+path, path))
        common = _switch_costs(obs.ego, speed, arc, offsets, row, col, k, b, native,
                               reference, rear, weights)
    else:
        hold, brake = _continuations(speed[row, col], arc[row, col], k, b, native)
        lateral = offsets[row, col]
        common = [_common_loss(obs.ego, branch, lateral, reference, rear, weights)
                  for branch in (hold, brake)]
    # A negative observation cannot rule out a later emergence at any locus.
    # Each (wait, root) has one empty continuation, chosen from the native
    # switches after *all* final observation ticks, including actuation.
    empty_first = np.maximum.reduce([w[3].max(axis=-1) for w in worlds])
    no_switch = k == len(_T)-1
    empty = np.where(no_switch | (k >= empty_first[row, col]), common[0][0], np.inf)
    clear_cost = np.minimum.reduceat(empty, starts).reshape(empty_first.shape)
    for locus, enter, leave, first, observed in worlds:
        # A positive observation permits recourse at this world's own tick.
        # Its options always include continuing along the shared empty path.
        allowed = no_switch[:, None] | (k[:, None] >= first[row, col])
        if post_emergence_clock:
            contacts = _response_contacts(obs, locus, speed, arc, offsets, enter, leave,
                                          first, row, col, k, b, native, weights, straight)
            if contacts is None:
                # With zero contact the latest information tick has the
                # smallest policy set and therefore the largest loss.
                valid = allowed.all(axis=-1)
                cost = np.where(valid, np.minimum(common[0][0], common[1][0]), np.inf)
                ok = valid & ~(common[0][1] & common[1][1])
                results = (np.minimum.reduceat(cost, starts), np.logical_or.reduceat(ok, starts),
                           np.zeros(len(starts)))
            else:
                responses = [loss + outcome for loss, outcome in zip(common, contacts)]
                results = _grouped_response(observed[row, col], allowed, starts, responses)
            yield (clear_cost,) + tuple(a.reshape(clear_cost.shape) for a in results)
            continue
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


def _safety_gain(outcomes, best, waiting, costs, binding_cost):
    """Require a strict gain at some active locus for each comparator binding VoP."""
    for ref in ((0, -1), waiting):
        if ref is None or costs[ref] > binding_cost + 1e-9:
            continue
        if not any(severity[0, best] < severity[ref] - 1e-6 or
                   (feasible[0, best] and not feasible[ref]) for feasible, severity in outcomes):
            return False
    return True


def _best_wait(obs, tracks, history, plant, alternatives, costs, clear, delays):
    """Certify delayed roots in cost order, including the unprepared root.

    A native prefix changes the stopping problem. An immediate certificate
    cannot be reused. At each delay the first passing policy is its exact
    minimum, with the original bank order breaking ties.
    """
    ranked = [iter(np.argsort(np.where(ok, cost, np.inf), kind="stable"))
              for ok, cost in zip(clear[1:], costs[1:])]
    wait = [np.inf]*len(WAIT_DELAYS)
    waiting = None
    pending = list(range(len(wait)))
    while pending:
        checks = []
        for i in pending:
            j = next(ranked[i], None)
            if j is not None and clear[i+1, j]:
                checks.append((i, j))
        if not checks:
            break
        witnesses = verify_joint_continuations(
            obs, tracks, history, plant, tuple(alternatives[j] for _, j in checks),
            wait_delays_s=tuple(WAIT_DELAYS[i] for i, _ in checks), delay_ticks_set=delays)
        pending = []
        for (i, j), witness in zip(checks, witnesses):
            if not witness.admissible:
                pending.append(i)
                continue
            wait[i] = float(costs[i+1, j])
            if waiting is None or (wait[i], i+1) < (costs[waiting], waiting[0]):
                waiting = (i+1, j)
    return tuple(wait), waiting


def evaluate_preparation_v62(obs, loci, contracts, actuator_envelope=None, *, timing_model=None,
                             commands=None, history=None, weights=LossWeights(), eta_t=.05,
                             eps_a=.05, alpha=.90, risk_weight=.25, tracks=None,
                             crossing_clearance=True, delay_ticks_set=CARLA_DELAY_TICKS,
                             physical_veto=None) -> PreparationValue:
    """Path B with an emergency-only reference and admissible delayed roots.

    The caller previews M first. Above launch speed a verified M is exactly
    the native command. Delayed policies execute M up to their decision time.
    """
    active = tuple(l for l in loci if l.support_status == OCCLUDED_WITH_SUPPORT)
    if not active or not contracts:
        return PreparationValue()
    plant = actuator_envelope if actuator_envelope is not None else BrakingPlantEnvelope()
    clock = timing_model if timing_model is not None else InformationTimingModel("survival")
    tracks = obs.tracks if tracks is None else tracks
    history = obs.applied_command_history if history is None else history
    if commands is None:
        commands = tuple(direct_action(obs, c, plant).command for c in contracts)
    unique = _distinct_indices(contracts, commands, obs.native_command)
    if not unique:
        return PreparationValue()
    contracts = tuple(contracts[i] for i in unique)
    commands = tuple(commands[i] for i in unique)
    actions = tuple(CandidateAction(c.contract_id, u) for c, u in zip(contracts, commands))
    base = CandidateAction("a_base", ControlCommand(*obs.native_command))
    b = plant.b_lower(obs.ego.speed_mps, 1.)
    speed, arc, offsets, native = _prefix(obs, history, b, contracts, commands)
    shape = speed.shape[:-1]
    reference = float(arc[0, -1, -1])
    # Check the same moving actors and the same supported crossing zones
    # for the immediate bank and both banks after a native prefix.
    clear = np.ones(shape, dtype=bool)
    clearance = ()
    if crossing_clearance:
        scene = obs if history == obs.applied_command_history else replace(
            obs, applied_command_history=history)
        clearance = evaluate_crossing_clearance(
            scene, tracks, arc[0, -1], arc[:, :-1].reshape(-1, len(_T)), plant,
            delay_ticks_set=delay_ticks_set)
        clear[:, :-1] = np.array([z.admissible for z in clearance]).reshape(len(_WAIT), -1)

    joint = verify_joint_continuations(obs, tracks, history, plant, actions,
                                       delay_ticks_set=delay_ticks_set)
    rejects = {}
    for j, (a, witness) in enumerate(zip(actions, joint)):
        if not clear[0, j]:
            reason = clearance[j].reason
        else:
            reason = witness.reason
        if reason:
            rejects[a.action_id] = reason
            clear[0, j] = False

    x, y, _ = _path_poses(obs, arc, offsets)
    estimates = [(l, clock.estimate_bank_from_emergence(
        obs, l, _T, x, y, physical_emergence_bank(l, horizon_s=_T[-1])[0], plant)) for l in active]
    separated = _separated_losses(obs, estimates, speed, arc, offsets, b, native, reference,
                                  _rear_limit(obs), weights, post_emergence_clock=True)
    costs = np.zeros(shape)
    outcomes = []
    mass = resolution_weights(contracts, commands=commands)
    delta = np.zeros(2)
    deadline = False
    ks = _FIFO + np.rint(_WAIT[:, 0, 0]/_H).astype(int)
    v_wait = speed[0, -1, ks]
    stopping = arc[0, -1, ks] + v_wait*BRAKE_ONSET_LAG_S + v_wait**2/(2.*b)
    for locus, (empty, hazard, feasible, severity) in zip(active, separated):
        objective = robust_cvar_loss(empty, hazard, locus.prior_prob_bounds,
                                     alpha=alpha, risk_weight=risk_weight)
        np.maximum(costs, objective, out=costs)
        outcomes.append((feasible, severity))
        # Retain the historical latent feasibility and deadline diagnostics.
        measure = feasible[:, :-1] @ mass
        np.maximum(delta, measure[0]-measure[1:], out=delta)
        entry = locus.path_arc_s_m - obs.ego.length_m/2 - locus.conflict_radius_m
        deadline |= bool(stopping[0] <= entry < stopping[-1])

    wait, waiting = _best_wait(obs, tracks, history, plant, actions+(base,), costs, clear,
                               delay_ticks_set)
    # A split verification in the frozen shield can still veto a partial
    # pedal. Keep looking until the cheapest compatible action is found.
    best = None
    for j in np.argsort(costs[0, :-1], kind="stable"):
        if not clear[0, j]:
            continue
        reason = physical_veto(actions[j], joint[j]) if physical_veto else ""
        if reason:
            rejects[actions[j].action_id] = reason
            continue
        best = j
        break
    j_m = float(costs[0, -1])
    diagnostics = dict(j_m=j_m, j_wait=wait, delta_a=tuple(map(float, delta)),
                       critical_deadline=deadline, loses_feasibility=deadline or bool(delta.max() > eps_a),
                       rejections=tuple(rejects.items()))
    if best is None:
        return PreparationValue(**diagnostics)
    immediate = float(costs[0, best])
    binding_cost = min(j_m, min(wait))
    vop = binding_cost - immediate
    return PreparationValue(contracts[best], vop, j_prep=immediate, preferred=vop > eta_t,
                            safety_gain=_safety_gain(outcomes, best, waiting, costs, binding_cost),
                            witness_tail_id=joint[best].witness_tail_id, **diagnostics)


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


class _ReferencePreview:
    """Expose the native bank to a private shield copy without touching PID state."""

    def __init__(self, standard):
        self.standard = standard

    def preview(self, obs, *, v_cap, preventive):
        return self.standard

    def commit(self, selected):
        self.u_feedback = selected.command
        return self.u_feedback


def _native_passes(shield, obs, tracks, history, plant, standard):
    """Above launch speed the shield always takes a passing native action."""
    _, _, sweep, road, terminal = shield._verify(
        obs, tracks, history, plant, standard, first_only=True)
    if sweep.visible_reason[0] or road[0] <= 0. or terminal[0]:
        return False
    if sweep.rear_reason[0]:
        # Only the frozen shield decides if a rear rejection is exempt.
        # tick copies its own release and plant before making any updates.
        shadow = copy(shield)
        shadow.previewer = _ReferencePreview(standard)
        return shadow.tick(obs).shield_status == "BASE_PASS"
    return True


class V6Controller:
    """One episode, one preview bank and one VisibleShield commitment per tick."""

    _V62 = ("full_v62", "full_v62_no_clear", "full_v62_wlf_gate")
    _CLOCKS = {"geom": "geometric", "full": "survival",
               "full_fixed_delay": "fixed_delay", "full_shuffled": "shuffled",
               "geom_sep": "geometric", "full_sep": "survival",
               "full_sep_fixed_delay": "fixed_delay", "full_sep_shuffled": "shuffled",
               **dict.fromkeys(_V62, "survival")}

    def __init__(self, mode="full", previewer=None, *, actuator_envelope=None, timing_model=None,
                 eta_t=.05, eps_a=.05, seed=0, weights=LossWeights(), alpha=.90, risk_weight=.25):
        if mode not in ("emg", "viscap") and mode not in self._CLOCKS:
            raise ValueError("unknown V6 controller mode")
        if not all(isfinite(v) and v >= 0. for v in (eta_t, eps_a, risk_weight)) or not 0 <= alpha < 1:
            raise ValueError("invalid preparation gate or risk parameters")
        self.mode = mode
        self.separate_physical_clock = "_sep" in mode or mode in self._V62
        self.previewer = previewer if previewer is not None else DirectControlPreviewer()
        self.shield = VisibleShield(self.previewer, plant=actuator_envelope)
        self.timing_model = timing_model or InformationTimingModel(
            self._CLOCKS.get(mode, "geometric"), seed=seed)
        self.eta_t, self.eps_a = eta_t, eps_a
        self.weights, self.alpha, self.risk_weight = weights, alpha, risk_weight
        self.last_value = PreparationValue()
        self.last_loci = ()

    def binding_metadata(self) -> dict:
        """Bind the effective policy, clock (including fitted coefficients) and bank."""
        v62 = self.mode in self._V62
        flags = dict(post_emergence_clock=v62, joint_continuation=v62,
                     grouped_responses=v62, safety_gain=v62, deduplicate_viscap=v62,
                     crossing_clearance=v62 and self.mode != "full_v62_no_clear",
                     wlf_gate=self.mode == "full_v62_wlf_gate")
        config = dict(mode=self.mode, separate_physical_clock=bool(self.separate_physical_clock),
                      eta_t=self.eta_t, eps_a=self.eps_a, alpha=self.alpha,
                      risk_weight=self.risk_weight, weights=vars(self.weights),
                      delay_ticks_set=self.shield.delay_ticks_set, brake_onset_lag_s=BRAKE_ONSET_LAG_S,
                      wait_delays=WAIT_DELAYS, v62_flags=flags)
        clock = self.timing_model
        timing = dict(mode=clock.mode, reveal_clearance_m=clock.reveal_clearance_m,
                      confirmation_latency_s=clock.confirmation_latency_s,
                      fixed_delay_s=clock.fixed_delay_s, coefficients=clock.coefficients.tolist(),
                      seed=clock.seed)
        return dict(effective_controller_mode=self.mode,
                    separate_physical_clock=bool(self.separate_physical_clock),
                    controller_config_digest=canonical_digest(config),
                    timing_model_digest=canonical_digest(timing),
                    candidate_bank_digest=canonical_digest(
                        "v62_design_a_with_viscap" if v62 else "v61_bank"))

    def step(self, obs) -> V6TickReceipt:
        shield = self.shield
        v62 = self.mode in self._V62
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
                if v62:
                    cap = VisibilitySpeedEnvelope(plant).build(obs, active)
                    if cap is not None:
                        contracts += (cap,)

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
            if v62:
                tracks = _with_dropouts(obs, shield._previous)
                keep = _distinct_indices(contracts, tuple(a.command for a in proposed), obs.native_command)
                contracts = tuple(contracts[i] for i in keep)
                proposed = tuple(proposed[i] for i in keep)
                if _native_passes(shield, obs, tracks, history, plant, standard):
                    followers = any(_follower(t, obs.ego, obs.measurement_age_s) for t in tracks)

                    def compatible(action, witness):
                        if (witness.witness_tail_id == "sustained_partial"
                                or followers and .05 < action.command.brake < 1.):
                            return _physical_veto(shield, obs, history, plant, action, standard)
                        return ""

                    value = evaluate_preparation_v62(
                        obs, active, contracts, plant, timing_model=self.timing_model,
                        commands=tuple(a.command for a in proposed), history=history, tracks=tracks,
                        eta_t=self.eta_t, eps_a=self.eps_a, weights=self.weights,
                        alpha=self.alpha, risk_weight=self.risk_weight,
                        crossing_clearance=self.mode != "full_v62_no_clear",
                        delay_ticks_set=shield.delay_ticks_set, physical_veto=compatible)
                    if value.contract is not None:
                        proposal = proposed[contracts.index(value.contract)]
                        changed = feasible = True
                        if (value.preferred and value.safety_gain and
                                (self.mode != "full_v62_wlf_gate" or value.loses_feasibility)):
                            winner = proposal
            elif self.mode != "viscap":
                value = evaluate_preparation(
                    obs, active, contracts, plant, timing_model=self.timing_model,
                    commands=tuple(a.command for a in proposed), history=history,
                    eta_t=self.eta_t, eps_a=self.eps_a, weights=self.weights,
                    alpha=self.alpha, risk_weight=self.risk_weight,
                    separate_physical_clock=self.separate_physical_clock)
            if not v62:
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
        reasons.update(value.rejections)
        selected = winner is not None and winner.action_id == action_id
        verified = winner is not None and winner.action_id not in reasons
        if selected and not verified:
            raise AssertionError("rejected preparation entered mitigation")
        chain = dict(raw.opportunity_chain)
        if v62:
            chain.update(safety_gain=value.safety_gain, critical_deadline=value.critical_deadline,
                         witness_tail_id=value.witness_tail_id)
        gain = value.safety_gain if v62 else value.loses_feasibility
        chain.update(proposed=bool(winner is not None or (value.preferred and gain and changed)),
                     verified=verified, selected=selected,
                     issued=selected, feedback=selected, perception_supported=perception,
                     occlusion_locus_detected=bool(loci), conflict_reachable=bool(active),
                     waiting_loses_feasibility=value.loses_feasibility,
                     preparation_feasible=feasible, preparation_preferred=value.preferred,
                     native_command_changed=changed, applied_control_changed=evidence["overlay_override"],
                     vop_t=value.vop_t, delta_a_max=value.delta_a_max, active_loci_count=len(active))
        chain["first_rejection_stage"] = None if selected else next(
            (k for k in PREPARATION_STAGES if not chain[k]), None)
        return ContingencyReceipt(**dict(evidence, selected_action_id=action_id,
                                         candidate_contract_ids=tuple(c.contract_id for c in contracts),
                                         first_rejection_reason_by_candidate=reasons,
                                         opportunity_chain=chain))
