"""Finite reduced-order surrogate feasibility certificate and decision information.

One common feedback policy tracks a fixed lane target across the enumerated
scenarios for a two-second horizon. The terminal checks do not establish
recursive invariance of the 10-state plant or cover unmodeled disturbances.
"""
from functools import lru_cache
from math import cos, erf, exp, fsum, isclose, isfinite, log, sin, sqrt

import numpy as np

from .bicycle2d import (
    ACCEL_BIAS, A_LAG, A_RATE, CF, CONTROL_DT, CR, G, LANE_WIDTH, LENGTH, LF,
    LR, MASS, MODES, STEER_LAG, STEER_RATE, WHEELBASE, WIDTH, Model, factorial_models,
    tracker,
)
from .contracts import CertifiedActionSet, CrossBackendAction, validate_observation_packet

_BACKUPS = ("brake", "left", "right")
BACKUP_HORIZON_TICKS = 10  # Includes the certified first action.
_TRAFFIC_ACCEL = (0., -2., -5.)  # m/s², including emergency braking
_MODE_INDEX = {mode: i for i, mode in enumerate(MODES)}
_ENVELOPE = factorial_models()
_SHIELDS = {
    # The P0 engineering arm deliberately excludes emergency braking and
    # off-nominal dynamics. Only S1 covers the full modeled braking range.
    "s0_fixed": ((Model(),), (0., -2.)),
    "s1_full": (_ENVELOPE, _TRAFFIC_ACCEL),
}
_UNDERSTEER = MASS / WHEELBASE * (LR / CF - LF / CR)


def shield_envelope(shield_regime: str = "s1_full"):
    """Fixed common model and traffic scenarios, independent of the live library."""
    if shield_regime not in _SHIELDS:
        raise ValueError(f"unknown shield regime {shield_regime!r}")
    return _SHIELDS[shield_regime]


def common_backup(safe_continuations):
    """Intersect the sets of policies, never the sets of action prefixes."""
    if not safe_continuations:
        return None
    return min(set.intersection(*(set(row) for row in safe_continuations.values())),
               default=None)


def minimum_risk(actions):
    """Fallback on infeasibility, without attaching a certificate."""
    return min(actions, key=lambda a: (a.accel_mps2, abs(a.steer_or_lane)),
               default=CrossBackendAction(-6., 0., CONTROL_DT, "hard_brake"))


def _lag(x, request, tau, rate):
    change = (request - x) * (1 - exp(-CONTROL_DT / tau))
    return x + change.clip(-rate * CONTROL_DT, rate * CONTROL_DT)


def _targets(p, actions):
    lane = round(p.y / LANE_WIDTH)
    offsets = [1 if a.mode.endswith("left") else -1 if a.mode.endswith("right") else 0
               for a in actions]
    return np.clip(lane + np.asarray(offsets), -1, 1) * LANE_WIDTH


def _safety(p, motion, turn, delay, cap, vx0, vy0, certify, traffic_accel):
    """Intersect swept hard constraints across all ticks, then check B_f."""
    x, y, v, vy = motion
    # Bound lateral OBB support by half width plus the projected half length.
    angle = np.maximum(abs(vy[:-1]), abs(vy[1:])) / np.maximum(.01, np.minimum(v[:-1], v[1:]))
    radius = WIDTH / 2 + .12 + LENGTH / 2 * np.minimum(1., angle)
    low = np.minimum(y[:-1], y[1:]) - radius
    high = np.maximum(y[:-1], y[1:]) + radius
    safe = ((low > p.lane_bounds[0]) & (high < p.lane_bounds[1])).all(axis=0)
    drift = vy[-1] * (.25 + delay + abs(vy[-1]) / (2 * cap))
    safe &= low[-1] + np.minimum(drift, 0.) > p.lane_bounds[0]
    safe &= high[-1] + np.maximum(drift, 0.) < p.lane_bounds[1]
    # Place disturbances next to time for a contiguous reduction over both.
    # The central planning estimate uses coasting only.
    x, v = x[:, None], v[:, None]
    low, high = low[:, None], high[:, None]
    t = (CONTROL_DT * np.arange(BACKUP_HORIZON_TICKS + 1)).reshape(-1, 1, 1, 1, 1, 1, 1)
    accel = np.asarray(traffic_accel if certify else (0.,), dtype=float).reshape(
        1, -1, 1, 1, 1, 1, 1)
    risk = 0.
    for i, (dx, dy, dvx, dvy) in enumerate(p.neighbors):
        speed = max(0., vx0 + dvx)
        # Stop at zero speed even when braking ends between control ticks.
        stop = np.divide(speed, -accel, out=np.full_like(accel, np.inf), where=accel < 0.)
        duration = np.minimum(t, stop)
        nv = np.maximum(0., speed + accel * duration)
        nx = dx + .5 * (speed + nv) * duration
        ny = p.y + dy
        if i == 1:
            ny = ny + np.clip(turn - ny, -1.8 * t, 1.8 * t)
        else:
            ny = ny + (vy0 + dvy) * t
        # Piecewise-linear relative centers. Pairwise projection bounds
        # cover entire segments, including changes of longitudinal ordering.
        ny_rate = abs(ny[1:] - ny[:-1]) / CONTROL_DT
        n_radius = WIDTH / 2 + LENGTH / 2 * np.minimum(1., ny_rate / np.maximum(.01, nv[1:]))
        lateral = np.maximum(low - np.maximum(ny[:-1], ny[1:]),
                             np.minimum(ny[:-1], ny[1:]) - high)
        dx_rel = nx - x
        # Both endpoints must be clear on the same side. Only the terminal
        # check needs the numerical gap for all braking disturbances.
        ahead = dx_rel > LENGTH + .4
        behind = dx_rel < -(LENGTH + .4)
        clear = (lateral > n_radius) | (ahead[:-1] & ahead[1:]) | (behind[:-1] & behind[1:])
        gap = np.minimum(dx_rel[-2], dx_rel[-1]) - (LENGTH + .4)
        closing_end = np.maximum(v[-1] - nv[-1], 0.)
        reserve = closing_end * (delay + A_LAG + closing_end / (2 * np.minimum(cap, 6.)))
        clear[-1] &= ((lateral[-1] - n_radius[-1] > abs(drift))
                      | (behind[-2] & behind[-1]) | (gap > reserve))
        safe &= clear.all(axis=(0, 1))
        if not certify:
            # Soft time-headway loss guides proactive lane changes.
            gap = np.minimum(dx_rel[:-1], dx_rel[1:]) - (LENGTH + .4)
            closing = np.maximum(v[1:] - nv[1:], 0.)
            cost = np.where((lateral - n_radius < .45) & (dx_rel[1:] > 0.),
                            1. - gap / (2. + v[1:] + closing), 0.)
            risk = np.maximum(risk, cost[:, 0].max(axis=0))
    return safe, risk


def _rollout(p, actions, models, history, *, certify, turn_targets=None,
             traffic_accel=_TRAFFIC_ACCEL):
    """Batch axes [model, action, policy, state, singleton].

    B_t has the center and two speed/drift error corners incl. a possible actuator
    sensor offset. W contains coasting and braking traffic. Body footprints
    are enlarged for measurement uncertainty. K uses swept interval hulls of
    both trajectories over each tick. B_f requires remaining on the road
    after arresting lateral drift and room to arrest closing speed against
    coasting traffic after transport and lag. The planner uses the identical
    prediction equations, continuing each maneuver in the central estimate.
    """
    dt = CONTROL_DT
    shape = (-1, 1, 1, 1, 1)
    cap = G * np.array([m.mu for m in models]).reshape(shape)
    coupled = np.array([m.coupling == "circle" for m in models]).reshape(shape)
    delay = np.array([m.delay for m in models]).reshape(shape) / dt
    if (delay > 2.).any():
        raise ValueError("delay exceeds two-tick prediction envelope")
    if turn_targets is None:
        turn_targets = tuple(0. if m.behavior == "aggressive_cutin" else LANE_WIDTH
                             for m in models)
    if len(turn_targets) != len(models):
        raise ValueError("one turn target per model required")
    turn = np.asarray(turn_targets).reshape(shape)
    # All rows within a policy column use the same controller.
    request = np.array([a.accel_mps2 for a in actions])[None, :, None, None, None]
    steer = np.array([a.steer_or_lane for a in actions])[None, :, None, None, None]
    if certify:
        corner = np.array([-1., 0., 1.])[:, None]
        lane = round(p.y / LANE_WIDTH)
        target = np.clip(lane + np.array([0, 1, -1]), -1, 1) * LANE_WIDTH
        target = target[:, None, None]
        braking = np.array([-6., -2., -2.])[:, None, None]
    else:
        corner = 0.
        target = _targets(p, actions)[None, :, None, None, None]
        braking = request

    x, y = 0., p.y + .02 * corner
    vx0 = p.vx * cos(p.psi) - p.vy * sin(p.psi)
    vy0 = p.vx * sin(p.psi) + p.vy * cos(p.psi)
    v = np.maximum(0., vx0 + .05 * corner)
    lateral_v = vy0 + .05 * corner
    yaw_rate = p.r
    accel = p.a_meas + .04 * corner - ACCEL_BIAS * (corner < 0.)
    delta = p.delta_meas
    motion = np.empty((4, BACKUP_HORIZON_TICKS + 1, len(models), len(actions),
                       len(_BACKUPS) if certify else 1, np.size(corner), 1))
    X, Y, V, VY = motion
    X[0], Y[0], V[0], VY[0] = x, y, v, lateral_v
    # Approximate input transport by its exact average over a control tick.
    previous = [(a.accel_mps2, a.steer_or_lane) for a in history[-2:]]
    previous = [(0., 0.)] * (2 - len(previous)) + previous
    recent = np.clip(delay, 0., 1.)
    older = np.clip(delay - 1., 0., 1.)
    for step in range(BACKUP_HORIZON_TICKS):
        gain = WHEELBASE / np.maximum(5., v)**2 + _UNDERSTEER
        if step:
            request = braking
            steer = ((2 * (target - y) - 2.6 * lateral_v) * gain - .065 * yaw_rate).clip(-.12, .12)
        (a2, d2), (a1, d1) = previous
        u = request + recent * (a1 - request) + older * (a2 - a1)
        w = steer + recent * (d1 - steer) + older * (d2 - d1)
        previous = [(a1, d1), (request, steer)]
        a_next = _lag(accel, u, A_LAG, A_RATE)
        d_next = _lag(delta, w, STEER_LAG, STEER_RATE)
        # Quasi-steady understeering bicycle with a combined acceleration cap.
        ax, ay = .5 * (accel + a_next), .5 * (delta + d_next) / gain
        ratio = np.maximum(1., np.hypot(ax, ay) / cap)
        ax = np.where(coupled, ax / ratio, np.clip(ax, -cap, cap))
        ay = np.where(coupled, ay / ratio, np.clip(ay, -cap, cap))
        accel, delta = a_next, d_next
        v_next = np.maximum(0., v + dt * ax)
        yaw_rate = ay / np.maximum(v, 2.)
        vy_next = (lateral_v + dt * ay) * np.minimum(v_next / 2., 1.)
        x_next = x + .5 * dt * (v + v_next)
        y_next = y + .5 * dt * (lateral_v + vy_next)

        x, y, v, lateral_v = x_next, y_next, v_next, vy_next
        X[step+1], Y[step+1], V[step+1], VY[step+1] = x, y, v, lateral_v
    safe, risk = _safety(p, motion, turn, delay * dt, cap, vx0, vy0, certify, traffic_accel)
    if certify:
        return safe.all(axis=(3, 4))  # still separate by model, action, backup
    score = x / 40. - risk - .05 * abs(y - target) - .04 * abs(lateral_v) - 2. * ~safe
    return score[:, :, 0, 0, 0]


@lru_cache(maxsize=4096)
def score_grid(packet, actions, models, history=()):
    """Finite-horizon values aligned with models, then actions."""
    return tuple(map(tuple, _rollout(packet, actions, models, history, certify=False).tolist()))


def score_actions(packet, actions, model, history=()):
    return score_grid(packet, actions, (model,), history)[0]


def _available(packet, action):
    i = _MODE_INDEX.get(action.mode)
    return i is not None and i < len(packet.valid_action_mask) and packet.valid_action_mask[i]


def safe_continuations(packet, action, models, history=(), *, turn_targets=None,
                       traffic_accel=_TRAFFIC_ACCEL):
    """Per-model witnesses for auditing the common-backup quantifier."""
    if not _available(packet, action):
        return tuple(() for _ in models)
    rows = _rollout(packet, (action,), models, history, certify=True, turn_targets=turn_targets,
                    traffic_accel=traffic_accel)
    return tuple(tuple(name for name, ok in zip(_BACKUPS, row[0]) if ok) for row in rows)


def certify(packet, actions, history=(), *, models=None, turn_targets=None,
            traffic_accel=None, shield_regime: str = "s1_full"):
    """Find a common backup per action in the finite surrogate envelope."""
    default_models, default_accel = shield_envelope(shield_regime)
    return _certify(packet, actions, history, default_models if models is None else models,
                    turn_targets, default_accel if traffic_accel is None else traffic_accel)


@lru_cache(maxsize=4096)
def _certify(packet, actions, history, models, turn_targets, traffic_accel):
    """Cache the resolved envelope, including both independent scenario axes."""
    validate_observation_packet(packet)
    if not traffic_accel or not all(isfinite(a) and a <= 0. for a in traffic_accel):
        raise ValueError("expected nonempty finite traffic braking scenarios")
    actions = tuple(a for a in actions if _available(packet, a))
    accepted = []
    witnesses = []
    if models and actions:
        rows = _rollout(packet, actions, models, history, certify=True, turn_targets=turn_targets,
                        traffic_accel=traffic_accel)
        # Universal over models BEFORE taking the existential over backups.
        for action, mask in zip(actions, rows.all(axis=0)):
            if mask.any():
                accepted.append(action)
                witnesses.append(_BACKUPS[int(mask.argmax())])
    # Backup lookup in certified-action order. Each witness works for the
    # entire envelope for its own first command.
    return CertifiedActionSet(packet.t, tuple(accepted), ",".join(witnesses) or None,
                              not accepted, len(accepted) > 1)


certify.cache_info = _certify.cache_info
certify.cache_clear = _certify.cache_clear


def backup_action(certificate, first_action, start, current):
    """Evaluate the chosen witness from the initial and current sensor packets."""
    index = certificate.certified_actions.index(first_action)
    name = certificate.common_backup_id.split(",")[index]
    lane = round(start.y / LANE_WIDTH) + {"brake": 0, "left": 1, "right": -1}[name]
    target = max(-1, min(1, lane)) * LANE_WIDTH
    steer = tracker(current.y, current.psi, current.vx, current.vy, current.r, target)
    return CrossBackendAction(-6. if name == "brake" else -2., steer, CONTROL_DT,
                              "hard_brake" if name == "brake" else name)


def binary_likelihoods(means, sigma):
    """Binary observation from thresholding a Gaussian at the midrange."""
    if not isfinite(sigma) or sigma <= 0:
        raise ValueError("positive scale required")
    threshold = (max(means) + min(means)) / 2
    low = (.5 * (1 + erf((threshold - m) / (sqrt(2) * sigma))) for m in means)
    return tuple((p, 1 - p) for p in low)


def information_gain(likelihood, classes, weights):
    """I(C;Y), marginalizing models sharing the same optimal safe action C."""
    if not likelihood or len(likelihood) != len(weights) or len(classes) != len(weights):
        raise ValueError("one likelihood and decision class per model")
    total = fsum(weights)
    if total <= 0 or any(w < 0 or not isfinite(w) for w in weights):
        raise ValueError("invalid model weights")
    marginal = [0.] * len(likelihood[0])
    joint = {}
    for row, label, weight in zip(likelihood, classes, weights):
        if (len(row) != len(marginal) or not isclose(fsum(row), 1.)
                or any(p < 0 or not isfinite(p) for p in row)):
            raise ValueError("invalid predictive distribution")
        counts = joint.setdefault(label, [0.] * len(row))
        for j, p in enumerate(row):
            mass = (weight / total) * p
            counts[j] += mass
            marginal[j] += mass
    if len(joint) == 1:
        return 0.
    return fsum(p * log((p / fsum(row)) / marginal[j]) for row in joint.values()
                for j, p in enumerate(row) if p > 0.)


def choose_probe(certificate, passive_action, likelihoods, classes, weights, costs,
                 *, penalty=1., epsilon=.01):
    """Exploit passive excitation unless a certified action strictly improves."""
    if certificate.infeasible_flag:
        return minimum_risk(())
    actions = certificate.certified_actions
    if passive_action not in actions:
        raise ValueError("passive alternative must be certified")
    if not certificate.probe_allowed or len(set(classes)) <= 1:
        return passive_action
    if penalty < 0 or epsilon < 0:
        raise ValueError("nonnegative penalty and margin required")
    values = {a: information_gain(likelihoods[a], classes, weights) - penalty * costs[a]
              for a in actions}
    best = max(actions, key=values.get)
    return best if values[best] > values[passive_action] + epsilon else passive_action
