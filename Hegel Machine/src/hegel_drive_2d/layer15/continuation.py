"""Shared-observation, real-perception-initialized hybrid closed-loop continuation.

Each row of the rollout is a separate (arm, behavior) world. The ego controller
sees only instantaneous vector tracks and the shared route. B0-Intent holds
measured velocity. B1 brakes after a delayed looming cue in its own world.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from .features import field, initial_ego, tracks


LABEL = "real-perception-initialized hybrid closed-loop continuation"
MODES = ("B0-Intent", "B1")
DT, HANDOVER, HORIZON, DELAY = 0.1, 15, 40, 8  # Tick duration in seconds, then tick indices.


def _unit(yaw):
    return np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)


def _dot(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class _Route:
    """Project rear axles onto the piecewise linear PDM centerline in map coordinates."""

    def __init__(self, centerline):
        points = field(centerline, "discrete_path", centerline)
        if points is None:
            raise ValueError("Missing route centerline")
        xy = np.array([(field(p, "x"), field(p, "y")) if field(p, "x") is not None
                       else p[:2] for p in points], dtype=float)
        if len(xy) < 2 or not np.isfinite(xy).all():
            raise ValueError("Expected a finite route centerline")
        self.xy = xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-8]]
        if len(self.xy) < 2:
            raise ValueError("Expected a nonzero centerline length")
        segments = np.diff(self.xy, axis=0)
        self.lengths = np.linalg.norm(segments, axis=1)
        self.axes = segments / self.lengths[:, None]
        self.s = np.r_[0., self.lengths.cumsum()]

    def project(self, rear):
        delta = rear[:, None, :] - self.xy[:-1]
        along = np.clip(_dot(delta, self.axes), 0., self.lengths)
        residual = delta - along[..., None] * self.axes
        i = _dot(residual, residual).argmin(axis=1)
        return self.s[i] + along[np.arange(len(i)), i]

    def target(self, rear, lookahead):
        s = self.project(rear) + lookahead
        return np.column_stack([np.interp(s, self.s, coord) for coord in self.xy.T])


def _prefix(poses, origin, yaw, speed):
    """Sample the first three 2 Hz knots at 10 Hz without reading later knots."""
    knots = np.zeros((len(poses), 4, 3))
    for i, trajectory in enumerate(poses):
        if np.shape(trajectory) != (8, 3):
            raise ValueError("Expected an (8, 3) trajectory")
        knots[i, 1:] = trajectory[:3]
    if not np.isfinite(knots).all():
        raise ValueError("Non-finite first segment")
    # Joining constant-speed chords would produce artificial 10 Hz braking spikes.
    # Estimate endpoint velocities using only information up to the handover.
    secant = np.diff(knots[..., :2], axis=1) / .5
    tangent = np.empty_like(knots[..., :2])
    tangent[:, 0] = [speed, 0.]
    tangent[:, 1:3] = (secant[:, :-1] + secant[:, 1:]) / 2.
    tangent[:, 3] = 1.5 * secant[:, 2] - .5 * secant[:, 1]
    for side in (slice(None, -1), slice(1, None)):
        tangent[:, side] = np.clip(tangent[:, side], np.minimum(0., 3 * secant),
                                   np.maximum(0., 3 * secant))
    times = np.arange(4) * .5
    spline = CubicHermiteSpline(times, knots[..., :2], tangent, axis=1)
    samples = (np.arange(HANDOVER) + 1) * DT
    xy = spline(samples) @ np.stack((_unit(yaw), _unit(yaw + np.pi / 2))) + origin
    speed = np.linalg.norm(spline(samples, 1), axis=-1)
    angle = np.array([np.interp(samples, times, np.unwrap(row)) for row in knots[..., 2]])
    return np.concatenate((xy, (angle + yaw)[..., None], speed[..., None]), axis=-1)


def _overlap_time(position, radius, delta, growth=0.):
    """First simultaneous overlap on all four box axes with linear motion."""
    # Each face imposes an affine inequality gap + rate * t <= 0.
    gaps = np.concatenate((position - radius, -position - radius), axis=-1)
    rates = np.concatenate((delta - growth, -delta - growth), axis=-1)
    times = -gaps / np.where(rates == 0., 1., rates)
    lower = np.where(rates < 0., times, 0.).max(axis=-1)
    upper = np.where(rates > 0., times, np.inf).min(axis=-1)
    blocked = ((rates == 0.) & (gaps > 0.)).any(axis=-1)
    return np.where(blocked | (lower > upper), np.inf, lower)


@dataclass
class _Observation:
    position: np.ndarray
    radius: np.ndarray
    velocity: np.ndarray
    ttc: np.ndarray


def _observe(rear, yaw, speed, vehicle, xy, velocity, boxes):
    half_length, half_width, offset = vehicle
    axes, lengths, widths = boxes
    forward = _unit(yaw)[:, None, :]
    relative = xy - (rear[:, None, :] + offset * forward)

    def project(vector):
        return np.stack((_dot(forward, vector), _cross(forward, vector),
                         _dot(axes, vector), _cross(axes, vector)), axis=-1)

    c, s = abs(_dot(forward, axes)), abs(_cross(forward, axes))
    radius = np.stack((half_length + c * lengths + s * widths,
                       half_width + s * lengths + c * widths,
                       lengths + c * half_length + s * half_width,
                       widths + s * half_length + c * half_width), axis=-1)
    position = project(relative)
    relative_velocity = project(velocity - speed[:, None, None] * forward)
    return _Observation(position, radius, relative_velocity,
                        _overlap_time(position, radius, relative_velocity))


def _control(route, rear, yaw, speed, target_speed, observation):
    """Pure pursuit, IDM car following and a one-second emergency clearance check."""
    x, y = observation.position[..., 0], observation.position[..., 1]
    lead = (x > 0) & (abs(y) < observation.radius[..., 1] + .3)
    gap = np.maximum(.1, x - observation.radius[..., 0])
    closing = -observation.velocity[..., 0]
    desired_gap = 2. + speed[:, None] * np.maximum(0., 1.4 + closing / (2 * np.sqrt(6.)))
    penalty = np.where(lead, (desired_gap / gap)**2, 0.).max(axis=1, initial=0.)
    acceleration = 2. * (1. - (speed / target_speed)**4 - penalty)
    emergency = ((x > 0.) & (observation.ttc <= 1.)).any(axis=1)
    acceleration = np.where(emergency, -8., np.clip(acceleration, -5., 2.))
    new_speed = np.maximum(0., speed + DT * acceleration)
    average = (new_speed + speed) / 2
    direction = route.target(rear, np.maximum(5., speed)) - rear
    curvature = 2. * _cross(_unit(yaw), direction) / np.maximum(1., _dot(direction, direction))
    max_rate = np.minimum(.6, 3. / np.maximum(average, .1))
    turn = DT * np.clip(curvature * average, -max_rate, max_rate)
    new_rear = rear + (DT * average)[:, None] * _unit(yaw + turn / 2.)
    return new_rear, yaw + turn, new_speed, emergency


def evaluate_continuation(metric_cache, trajectories):
    """Return per-arm, per-mode Q and paired safety diagnostics over four seconds.

    Q follows the Layer 1 utility. Margin is a lower bound on box separation
    capped at 100 m. Unresolved one-second closing conflicts at 4 s are censored.
    """
    if "A" not in trajectories:
        raise ValueError("Missing reference arm A")
    state = field(metric_cache, "ego_state")
    x, y, heading, initial_speed = initial_ego(state)
    params = field(field(state, "car_footprint"), "vehicle_parameters")
    # Pacifica defaults are for lightweight fixtures without vehicle metadata.
    vehicle = (field(params, "length", 5.176) / 2, field(params, "width", 2.297) / 2,
               field(params, "rear_axle_to_center", 1.461))
    route = _Route(field(metric_cache, "centerline"))
    detections = field(metric_cache, "current_tracked_objects")
    if detections is None:
        raise ValueError("Missing current tracked objects")
    actors = sorted(tracks(detections), key=lambda a: (a.token, a.x, a.y))
    ids = [a.token or f"anonymous-{i}" for i, a in enumerate(actors)]
    boxes = (_unit([a.heading for a in actors]), np.array([a.length / 2 for a in actors]),
             np.array([a.width / 2 for a in actors]))
    worlds = [(arm, mode) for arm in trajectories for mode in MODES]
    n = len(worlds)
    prefix = _prefix(trajectories.values(), (x, y), heading, initial_speed).repeat(len(MODES), axis=0)
    rear = np.tile([x, y], (n, 1))
    yaw, speed = np.full(n, heading), np.full(n, initial_speed)
    start = route.project(rear)
    xy = np.tile(np.array([(a.x, a.y) for a in actors]).reshape(-1, 2), (n, 1, 1))
    velocity = np.tile(np.array([(a.vx, a.vy) for a in actors]).reshape(-1, 2), (n, 1, 1))
    if not all(np.isfinite(a).all() for a in (vehicle, rear, speed, xy, velocity, *boxes)):
        raise ValueError("Non-finite continuation state")
    reactive = np.array([mode == "B1" for _, mode in worlds])[:, None]
    due = np.full((n, len(actors)), HORIZON + 1)
    hit = np.full(n, -1)
    contacts = [[] for _ in worlds]
    contact_tick = np.full(n, HORIZON)
    margin = np.full(n, 100.)
    impact, rear_risk, peak, overrides = np.zeros((4, n))
    previous = None
    for tick in range(HORIZON + 1):
        obs = _observe(rear, yaw, speed, vehicle, xy, velocity, boxes)
        gap = (abs(obs.position) - obs.radius).max(axis=-1)
        margin = np.minimum(margin, gap.min(axis=1, initial=100.))
        if previous is None:
            fraction = np.where(gap <= 0., 0., np.inf)
        else:
            # Interpolate signed face separations to catch between-tick crossings.
            fraction = _overlap_time(previous.position, previous.radius,
                                     obs.position - previous.position, obs.radius - previous.radius)
        rows = np.flatnonzero((hit < 0) & (fraction <= 1.).any(axis=1))
        for i in rows:
            # L1 needs every actor pair at the first contact, including ties.
            simultaneous = np.flatnonzero(fraction[i] <= fraction[i].min() + 1e-9)
            severity = np.linalg.norm(obs.velocity[i, simultaneous, :2], axis=1)
            contacts[i] = [[ids[j], float(v)] for j, v in zip(simultaneous, severity)]
            hit[i], contact_tick[i] = simultaneous[severity.argmax()], tick
            impact[i] = severity.max()
            rear_risk[i] = (obs.position[i, simultaneous, 0] < 0.).any()
        if tick == HORIZON:
            break
        previous = obs
        active = hit < 0
        if tick < HANDOVER:
            new_rear, new_yaw = prefix[:, tick, :2], prefix[:, tick, 2]
            new_speed = prefix[:, tick, 3]
        else:
            new_rear, new_yaw, new_speed, override = _control(
                route, rear, yaw, speed, max(5., initial_speed), obs)
            overrides += active & override
        # Cue only from the observed state, before either party moves this tick.
        center = rear + vehicle[2] * _unit(yaw)
        approaching = _dot(velocity, xy - center[:, None, :]) < 0.
        cue = reactive & approaching & (obs.ttc <= 2.)
        due = np.where(cue, np.minimum(due, tick + DELAY), due)
        braking = np.where(tick >= due, 5., 0.)
        factor = np.maximum(0., 1. - DT * braking / np.maximum(1e-8, np.linalg.norm(velocity, axis=2)))
        xy = xy + DT * velocity * (1. + factor[..., None]) / 2.
        velocity = velocity * factor[..., None]
        peak = np.maximum(peak, np.where(active, (speed - new_speed) / DT, 0.))
        rear = np.where(active[:, None], new_rear, rear)
        yaw, speed = np.where(active, new_yaw, yaw), np.where(active, new_speed, speed)

    progress = route.project(rear) - start
    coast = initial_speed * HORIZON * DT
    loss = np.clip(1. - progress / coast, 0., 1.) if coast > 0 else np.zeros(n)
    rate = overrides / np.maximum(1, contact_tick)
    censored = (hit < 0) & (obs.ttc <= 1.).any(axis=1)
    cost = np.array([sum((v / 10.)**2 for _, v in pairs) for pairs in contacts])
    q = ((hit < 0) & ~censored).astype(float) - .5 * cost
    q -= .20 * loss + .05 * peak / 8. + .05 * rate
    results = {arm: {} for arm in trajectories}
    for i, (arm, mode) in enumerate(worlds):
        results[arm][mode] = dict(
            Q=float(q[i]), collision=float(hit[i] >= 0), censored=float(censored[i]),
            contact_id=ids[hit[i]] if hit[i] >= 0 else "", impact_speed=float(impact[i]),
            progress_loss=float(loss[i]), peak_braking=float(peak[i]), rear_risk=float(rear_risk[i]),
            min_margin=0. if hit[i] >= 0 else float(margin[i]), intervention_rate=float(rate[i]),
        )
        if len(contacts[i]) > 1:
            results[arm][mode]["simultaneous_contacts"] = contacts[i]
    return results
