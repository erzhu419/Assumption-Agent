"""Synthetic, closed-loop highway testbed. All units are SI.

The public predictor starts from a sensor packet and the history of *applied*
commands. Only the simulator owns the true state, actuator queue and traffic.
"""
from dataclasses import dataclass
from itertools import product
from math import atan2, ceil, cos, floor, hypot, inf, isfinite, sin, sqrt, tan
from random import Random

from .contracts import CommandReceipt, CrossBackendAction, EvalTruthRecord, ObservationPacket

DT, CONTROL_DT, HORIZON = 0.05, 0.20, 30
SUBSTEPS = round(CONTROL_DT / DT)
LANE_WIDTH, LANE_BOUNDS = 3.7, (-5.55, 5.55)
LENGTH, WIDTH = 4.6, 1.8
MASS, IZ, LF, LR = 1500., 2500., 1.2, 1.6
CF, CR, G = 75000., 80000., 9.81
WHEELBASE = LF + LR
FZ_F, FZ_R = MASS * G * LR / WHEELBASE, MASS * G * LF / WHEELBASE
A_LAG, STEER_LAG, A_RATE, STEER_RATE = .16, .12, 24., .55
LOW_MU, DELAYED = .32, .25
NOISE_BOUNDS = (.03, .02, .001, .04, .02, .003, .001, .04)
NEIGHBOR_NOISE = (.05, .03, .05, .03)
YAW_BIAS, ACCEL_BIAS = .06, .6
SEALED_CONFIRMATION_FAMILIES = frozenset({"ellipse_aniso", "lon_priority"})


def _check_family(coupling, confirmation):
    if coupling == "circle" and confirmation:
        raise ValueError("circle is a Dev positive control only")
    if coupling in SEALED_CONFIRMATION_FAMILIES:
        if confirmation is not True:
            raise ValueError(f"{coupling} sealed for confirmation")
    elif coupling not in ("nominal", "box", "circle", "sensor_bias"):
        raise ValueError("unknown tire family")


@dataclass(frozen=True, slots=True)
class Model:
    mu: float = .90
    delay: float = .05
    coupling: str = "nominal"
    behavior: str = "yielding"
    sensor_bias: bool = False
    confirmation: bool = False

    def __post_init__(self):
        _check_family(self.coupling, self.confirmation)
        if not (isfinite(self.mu) and self.mu > 0 and isfinite(self.delay) and self.delay >= 0):
            raise ValueError("invalid friction or delay")
        if self.behavior not in ("yielding", "aggressive_cutin"):
            raise ValueError("unknown traffic behavior")
        if self.coupling == "sensor_bias":
            object.__setattr__(self, "sensor_bias", True)
            object.__setattr__(self, "coupling", "nominal")


DEV_REGIMES = {
    "nominal": Model(),
    "delay": Model(delay=DELAYED),
    "low_mu_box": Model(mu=LOW_MU, coupling="box"),
    "low_mu_circle": Model(mu=LOW_MU, coupling="circle"),
    "sensor_bias": Model(sensor_bias=True),
    "aggressive_cutin": Model(behavior="aggressive_cutin"),
}


def factorial_models() -> tuple[Model, ...]:
    return tuple(Model(*args) for args in product(
        (.90, LOW_MU), (.05, DELAYED), ("box", "circle"), ("yielding", "aggressive_cutin")
    ))


def _clip(x, cap):
    return cap if x > cap else -cap if x < -cap else x


def allocate(fx: float, fy: float, cap: float, coupling: str = "nominal",
             *, confirmation: bool = False) -> tuple[float, float]:
    """Per-axle allocation, with cap = mu * Fz in the wheel frame."""
    _check_family(coupling, confirmation)
    if not (isfinite(cap) and cap > 0):
        raise ValueError("positive finite axle capacity required")
    if coupling in ("nominal", "box", "sensor_bias"):
        return _clip(fx, cap), _clip(fy, cap)
    if coupling == "lon_priority":
        x = _clip(fx, cap)
        return x, _clip(fy, sqrt(max(0., cap * cap - x * x)))
    # Shared axis branch avoids even last-bit division roundoff on the axes.
    if not fx or not fy:
        return _clip(fx, cap), _clip(fy, .72 * cap if coupling == "ellipse_aniso" else cap)
    norm = hypot(fx, fy / .72 if coupling == "ellipse_aniso" else fy)
    if norm <= cap:
        return fx, fy
    scale = cap / norm
    return fx * scale, fy * scale


def homotopy(f0, fnew, lam):
    if not 0 <= lam <= 1:
        raise ValueError("lambda outside [0, 1]")
    return tuple((1 - lam) * a + lam * b for a, b in zip(f0, fnew, strict=True))


class TransportDelay:
    """Zero-filled ring. push(u[k]) returns the interpolant at k - delay/dt."""

    def __init__(self, delay, dt=DT):
        if delay < 0 or dt <= 0:
            raise ValueError("invalid delay or time step")
        samples = delay / dt
        if abs(samples - round(samples)) < 1e-12:
            samples = round(samples)
        self._n = floor(samples)
        self._frac = samples - self._n
        self._ring = [(0., 0.)] * (self._n + 2)
        self._i = 0

    def push(self, accel, steer):
        i = self._i
        self._ring[i] = accel, steer
        self._i = (i + 1) % len(self._ring)
        a, d = self._ring[i - self._n]
        f = self._frac
        if not f:
            return a, d
        a0, d0 = self._ring[i - self._n - 1]
        return a + f * (a0 - a), d + f * (d0 - d)


@dataclass(frozen=True, slots=True)
class State:
    x: float = 0.
    y: float = 0.
    psi: float = 0.
    vx: float = 18.
    vy: float = 0.
    r: float = 0.
    delta: float = 0.
    a: float = 0.
    # Integrated brake and steering effort, distinct from transport memory.
    q_b: float = 0.
    q_s: float = 0.

    def measurements(self):
        return self.x, self.y, self.psi, self.vx, self.vy, self.r, self.delta, self.a

    def pose(self):
        return self.x, self.y, self.psi


def body_forces(s: State, model: Model):
    """Front tire coordinates rotate into body coordinates before summing."""
    v = max(2., s.vx)
    fy_f = CF * (s.delta - atan2(s.vy + LF * s.r, v))
    fy_r = -CR * atan2(s.vy - LR * s.r, v)
    xf, yf = allocate(s.a * FZ_F / G, fy_f, model.mu * FZ_F,
                      model.coupling, confirmation=model.confirmation)
    xr, yr = allocate(s.a * FZ_R / G, fy_r, model.mu * FZ_R,
                      model.coupling, confirmation=model.confirmation)
    c, d = cos(s.delta), sin(s.delta)
    xf, yf = xf * c - yf * d, xf * d + yf * c
    return xf + xr, yf + yr, LF * yf - LR * yr


def _integrate(base, s, command, model, dt):
    """Add dt times the vector field at s to base (one RK stage)."""
    fx, fy, mz = body_forces(s, model)
    dvx, dvy, dr = fx / MASS + s.r * s.vy, fy / MASS - s.r * s.vx, mz / IZ
    if s.vx < 2.:
        z = s.vx / 2.
        w = z * z * (3. - 2. * z)
        # Relax to the no-slip rear-axle kinematics at walking speeds.
        rate = s.vx * tan(s.delta) / WHEELBASE
        dvy = w * dvy + (1. - w) * (LR * rate - s.vy) / .10
        dr = w * dr + (1. - w) * (rate - s.r) / .10
        dvx = w * dvx + (1. - w) * _clip(s.a, model.mu * G)
    da = _clip((command[0] - s.a) / A_LAG, A_RATE)
    dd = _clip((command[1] - s.delta) / STEER_LAG, STEER_RATE)
    c, d = cos(s.psi), sin(s.psi)
    return State(base.x + dt * (s.vx * c - s.vy * d),
                 base.y + dt * (s.vx * d + s.vy * c),
                 base.psi + dt * s.r, max(0., base.vx + dt * dvx),
                 base.vy + dt * dvy, base.r + dt * dr,
                 base.delta + dt * dd, base.a + dt * da,
                 base.q_b + dt * min(0., s.a) ** 2, base.q_s + dt * s.delta ** 2)


def advance(state: State, delayed_command, model: Model, dt: float = DT) -> State:
    """Midpoint integration with subcycling for the stiff low-speed tires."""
    if state.vx < 5. and dt > .025:
        half = advance(state, delayed_command, model, dt / 2)
        return advance(half, delayed_command, model, dt / 2)
    mid = _integrate(state, state, delayed_command, model, dt / 2)
    return _integrate(state, mid, delayed_command, model, dt)


def predict(packet: ObservationPacket, action: CrossBackendAction, model: Model,
            history: tuple[CrossBackendAction, ...] = ()) -> tuple[float, ...]:
    """One-tick sensor forecast using only arrived data and a candidate model."""
    br, ba = (YAW_BIAS, ACCEL_BIAS) if model.sensor_bias else (0., 0.)
    s = State(packet.x, packet.y, packet.psi, max(0., packet.vx), packet.vy,
              packet.r - br, packet.delta_meas, packet.a_meas - ba)
    queue = TransportDelay(model.delay)
    history_ticks = ceil(model.delay / CONTROL_DT)
    for u in history[-history_ticks:] if history_ticks else ():
        for _ in range(SUBSTEPS):
            queue.push(u.accel_mps2, u.steer_or_lane)
    for _ in range(SUBSTEPS):
        s = advance(s, queue.push(action.accel_mps2, action.steer_or_lane), model)
    return s.x, s.y, s.psi, s.vx, s.vy, s.r + br, s.delta, s.a + ba


MODES = ("hold", "mild_brake", "hard_brake", "left", "right", "brake_left", "brake_right")
ACCELS = (0., -2., -6., 0., 0., -5., -5.)
LANE_SHIFTS = (0, 0, 0, 1, -1, 1, -1)


def tracker(y, psi, vx, vy, r, target_y):
    """Damped lateral tracking with speed compensation and understeer gradient."""
    ay = 2. * (target_y - y) - 2.6 * (vx * sin(psi) + vy * cos(psi))
    gain = WHEELBASE / max(5., vx) ** 2 + MASS / WHEELBASE * (LR / CF - LF / CR)
    return _clip(ay * gain - .065 * r, .12)


def candidates(packet: ObservationPacket) -> tuple[CrossBackendAction, ...]:
    lane = _clip(round(packet.y / LANE_WIDTH), 1)
    result = []
    for mode, a, shift in zip(MODES, ACCELS, LANE_SHIFTS):
        target = LANE_WIDTH * _clip(lane + shift, 1)
        d = tracker(packet.y, packet.psi, packet.vx, packet.vy, packet.r, target)
        result.append(CrossBackendAction(a, d, CONTROL_DT, mode))
    return tuple(result)


_HL, _HW = LENGTH / 2, WIDTH / 2
_RADIUS = hypot(_HL, _HW)


def _axes(psi):
    c, s = cos(psi), sin(psi)
    return (c, s), (-s, c)


def _radius_along(frame, x, y):
    (c, s), _ = frame
    return _HL * abs(x * c + y * s) + _HW * abs(y * c - x * s)


def _separators(a, b):
    """Projection and combined support radius along each separating axis."""
    f, g = _axes(a[2]), _axes(b[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    for x, y in f + g:
        yield x, y, dx * x + dy * y, _radius_along(f, x, y) + _radius_along(g, x, y)


def time_to_contact(a, b, dvx, dvy):
    """Exact first OBB contact at fixed headings and constant relative velocity."""
    enter, leave = 0., inf
    for x, y, distance, radius in _separators(a, b):
        rate = dvx * x + dvy * y
        if rate == 0:
            if abs(distance) > radius:
                return inf
        else:
            t0, t1 = (-radius - distance) / rate, (radius - distance) / rate
            enter = max(enter, min(t0, t1))
            leave = min(leave, max(t0, t1))
            if enter > leave:
                return inf
    return enter


def _midpoint(a, b):
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2)


def swept_obb(a0, a1, b0, b1):
    """Continuous contact between pairs of (x,y,unwrapped yaw) poses.

    Within a substep poses interpolate linearly. A fixed separating axis at
    midtime excludes a whole interval only when its gap exceeds the maximum
    closing translation plus both rotation arc bounds. Bisect all other
    intervals, conservatively counting unresolved nanometre tangency as contact.
    """
    dx = (b1[0] - b0[0]) - (a1[0] - a0[0])
    dy = (b1[1] - b0[1]) - (a1[1] - a0[1])
    arc = _RADIUS * (abs(a1[2] - a0[2]) + abs(b1[2] - b0[2]))
    if not arc:
        return time_to_contact(a0, b0, dx, dy) <= 1.
    a, b = _midpoint(a0, a1), _midpoint(b0, b1)
    overlaps = True
    for x, y, distance, radius in _separators(a, b):
        gap = abs(distance) - radius
        if gap > (abs(dx * x + dy * y) + arc) / 2:
            return False
        if gap > 1e-9:
            overlaps = False
    return overlaps or swept_obb(a0, a, b0, b) or swept_obb(a, a1, b, b1)


def _outside_road(a, b):
    # A rotating corner deviates from its chord by at most R * dpsi^2 / 8.
    outer = max(abs(p[1]) + _radius_along(_axes(p[2]), 0., 1.) for p in (a, b))
    if outer > LANE_BOUNDS[1]:
        return True
    if outer + _RADIUS * (b[2] - a[2]) ** 2 / 8 <= LANE_BOUNDS[1]:
        return False
    m = _midpoint(a, b)
    return _outside_road(a, m) or _outside_road(m, b)


def _corner_distances(a, b):
    """Distances of the four corners of A to B in B's local frame."""
    dx, dy = a[0] - b[0], a[1] - b[1]
    (c, s), _ = _axes(b[2])
    dx, dy = dx * c + dy * s, dy * c - dx * s
    (c, s), _ = _axes(a[2] - b[2])
    for x, y in product((-_HL, _HL), (-_HW, _HW)):
        yield hypot(max(0., abs(dx + x * c - y * s) - _HL),
                    max(0., abs(dy + x * s + y * c) - _HW))


@dataclass(frozen=True, slots=True)
class Neighbor:
    x: float
    y: float
    vx: float
    vy: float = 0.

    def pose(self):
        return self.x, self.y, atan2(self.vy, self.vx)


def _world_velocity(s):
    c, d = cos(s.psi), sin(s.psi)
    return s.vx * c - s.vy * d, s.vx * d + s.vy * c


def _idm(car, desired, others):
    # Intelligent Driver Model with a 1.1s headway and 2m standstill gap.
    interaction = 0.
    for other in others:
        if abs(other.y - car.y) > WIDTH or other.x <= car.x:
            continue
        gap = max(.1, other.x - car.x - LENGTH)
        closing = car.vx - other.vx
        safe_gap = 2. + max(0., 1.1 * car.vx + car.vx * closing / (2 * sqrt(1.5 * 2.)))
        interaction = max(interaction, (safe_gap / gap) ** 2)
    return 1.5 * (1. - (car.vx / desired) ** 4 - interaction)


def _lateral(y, vy, dx, behavior, t, dt):
    # Both behaviors begin with an identical visible prefix. A yielding
    # vehicle enters only after the ego has passed or a large gap opens.
    merge = t >= 4 and (behavior == "aggressive_cutin" or dx < -12. or dx > 26.)
    target = 0. if merge else LANE_WIDTH
    ay = _clip(3. * (target - y) - 3.4 * vy, 2.5)
    v = _clip(vy + dt * ay, 1.8)
    return y + dt * (vy + v) / 2, v


def predict_neighbor(packet: ObservationPacket, model: Model) -> float:
    """Forecast the adjacent vehicle's world lateral velocity from telemetry."""
    dx, dy, dvx, dvy = packet.neighbors[1]
    y, v = packet.y + dy, _world_velocity(packet)[1] + dvy
    for _ in range(SUBSTEPS):
        y, v = _lateral(y, v, dx, model.behavior, packet.t, DT)
        dx += DT * dvx
    return v


def _traffic(ego, lead, adjacent, behavior, t, dt, noise):
    # Synchronous updates. The lead's desired speed responds to a close
    # follower, while an overtaking ego also enters its IDM gap term.
    e = Neighbor(ego.x, ego.y, *_world_velocity(ego))
    gap = lead.x - e.x
    pressure = max(0., 1. - gap / 50.) if gap > 0 and abs(lead.y - e.y) < WIDTH else 0.
    al = _idm(lead, 11.5 + 2. * pressure, (e, adjacent)) + noise[0]
    aa = _idm(adjacent, 15., (e, lead)) + noise[1]
    y, vy = _lateral(adjacent.y, adjacent.vy, adjacent.x - e.x, behavior, t, dt)

    def move(car, accel, y, vy):
        vx = max(0., car.vx + dt * min(1.6, max(-5., accel)))
        return Neighbor(car.x + dt * (car.vx + vx) / 2, y, vx, vy)

    return move(lead, al, lead.y, 0.), move(adjacent, aa, y, vy)


class Environment:
    """One fresh simulation. The controller only receives observe() or step() outputs."""

    def __init__(self, model: Model = Model(), seed: int = 0, noise: bool = True,
                 dt: float = DT, *, state: State = State(), lead=None, adjacent=None,
                 traffic_seed: int | None = None):
        if dt <= 0 or dt > DT or abs(CONTROL_DT / dt - round(CONTROL_DT / dt)) > 1e-10:
            raise ValueError("dt must divide the control period and be <= 0.05")
        self._model, self.dt, self._noise = model, dt, noise
        self._substeps = round(CONTROL_DT / dt)
        self._queue = TransportDelay(model.delay, dt)
        self._seed = seed
        self._traffic_seed = seed if traffic_seed is None else traffic_seed
        rng = Random(f"layout/{self._traffic_seed}")
        lead_default = (rng.uniform(30., 46.), rng.uniform(9., 13.))
        adj_default = (rng.uniform(9., 20.), rng.uniform(12., 18.))
        lx, lv = lead if lead is not None else lead_default
        ax, av = adjacent if adjacent is not None else adj_default
        self.lead = Neighbor(lx, 0., lv)
        self.adjacent = Neighbor(ax, LANE_WIDTH, av)
        self.state, self._start = state, state.x
        self.t = self.physics_step = 0
        self._receipts = ()
        self._contact = self._outside = self._wrong_way = False
        self._clearance = self._ttc = inf
        self._evaluate(state, self.lead, self.adjacent)

    @property
    def done(self):
        return self.t >= HORIZON or self._contact or self._outside or self._wrong_way

    def observe(self) -> ObservationPacket:
        rng = Random(f"sensor/{self._seed}/{self.t}")

        def measure(values, bounds):
            if not self._noise:
                return values
            return tuple(v + rng.uniform(-b, b) for v, b in zip(values, bounds, strict=True))

        s = self.state
        ego = list(measure(s.measurements(), NOISE_BOUNDS))
        if self._model.sensor_bias:
            ego[5] += YAW_BIAS
            ego[7] += ACCEL_BIAS
        vx, vy = _world_velocity(s)
        neighbors = tuple(measure((car.x - s.x, car.y - s.y, car.vx - vx, car.vy - vy),
                                  NEIGHBOR_NOISE) for car in (self.lead, self.adjacent))
        # Use the measured lateral position to avoid exposing hidden state.
        lane = _clip(round(ego[1] / LANE_WIDTH), 1)
        mask = tuple(abs(lane + shift) <= 1 for shift in LANE_SHIFTS)
        return ObservationPacket(self.t, *ego, neighbors, LANE_BOUNDS, mask, self._receipts)

    def _evaluate(self, prev, lead, adjacent):
        a0, a = prev.pose(), self.state.pose()
        self._outside |= _outside_road(a0, a)
        vx, vy = _world_velocity(self.state)
        self._wrong_way |= vx < -.01
        for car0, car in ((lead, self.lead), (adjacent, self.adjacent)):
            b = car.pose()
            if swept_obb(a0, a, car0.pose(), b):
                self._contact = True
                self._clearance = self._ttc = 0.
                return
            self._clearance = min(self._clearance, *_corner_distances(a, b),
                                  *_corner_distances(b, a))
            self._ttc = min(self._ttc, time_to_contact(a, b, car.vx - vx, car.vy - vy))

    def step(self, post_action: CrossBackendAction,
             pre_action: CrossBackendAction | None = None) -> ObservationPacket:
        if self.done:
            raise RuntimeError("episode is over")
        if post_action.duration_s != CONTROL_DT:
            raise ValueError("bicycle2d commands last one control period")
        pre = post_action if pre_action is None else pre_action
        self._receipts = (CommandReceipt(self.t, pre, post_action, "accepted",
                                         pre != post_action, self.t),)
        # A hard event latches zero utility immediately. Finish the scheduled
        # control interval so a partial substep can never masquerade as a
        # 200 ms innovation. Contact is geometric (no impact impulse model).
        for _ in range(self._substeps):
            # Index exogenous noise by vehicle and physical time, independent
            # of control flow. Halved steps share the same held perturbation.
            k = self.physics_step * SUBSTEPS // self._substeps
            noise = tuple(Random(f"traffic/{self._traffic_seed}/{i}/{k}").uniform(-.1, .1)
                          for i in range(2))
            old, lead, adjacent = self.state, self.lead, self.adjacent
            cmd = self._queue.push(post_action.accel_mps2, post_action.steer_or_lane)
            self.state = advance(old, cmd, self._model, self.dt)
            self.lead, self.adjacent = _traffic(old, lead, adjacent, self._model.behavior,
                                                 self.t, self.dt, noise)
            self.physics_step += 1
            self._evaluate(old, lead, adjacent)
        self.t += 1
        return self.observe()

    def truth(self, *, t_info=None, t_last=None) -> EvalTruthRecord:
        """Evaluator only. Optional identification/deadline labels belong to a study.

        Clearance and constant-velocity TTC minima sample all physics endpoints.
        Swept contact between endpoints forces both to zero.
        """
        regime = next((k for k, v in DEV_REGIMES.items() if v == self._model), repr(self._model))
        progress = max(0., self.state.x - self._start)
        utility = min(1., progress / (18. * HORIZON * CONTROL_DT))
        if self._contact or self._outside or self._wrong_way:
            utility = 0.
        return EvalTruthRecord(regime, self._contact, self._outside, self._clearance,
                               self._ttc, progress, utility, t_info, t_last,
                               wrong_way=self._wrong_way, red_light_violation=False)
