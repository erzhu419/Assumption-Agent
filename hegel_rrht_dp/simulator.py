"""Two-particle DiscoverPhysics environment at 33b7fa9, with a public data boundary."""

from dataclasses import dataclass
from math import pi, sqrt
from typing import Callable, Sequence

import numpy as np
from scipy.special import k1

DT = 0.005
SOFTENING = 0.05
TIMES = np.arange(1, 11) * 0.5
TIMES.flags.writeable = False
_WORLD_VARS = {
    "gravity": 4.283,
    "fractional": 5.721,
    "extra_dimensions": 4.248,
    "yukawa": 5.677,
    "oscillator": 6.332,
}
WORLDS = tuple(_WORLD_VARS)
_IMAGES_SQUARED = (np.arange(-20, 21) * pi) ** 2


@dataclass(frozen=True)
class WorldConfig:
    """Private force and instrument calibration for the fixed source experiment."""

    name: str

    @property
    def sigma_obs(self) -> float:
        return 0.05 * sqrt(_WORLD_VARS[self.name])

    def force(self, s, t, q):
        """Signed inward acceleration at already softened distance s."""
        if self.name == "gravity":
            return q / (2 * pi * s)
        if self.name == "fractional":
            return q / (2 * pi * s**2)
        if self.name == "extra_dimensions":
            squared = np.asarray(s)[..., None] ** 2 + _IMAGES_SQUARED
            return 0.25 * q * s * (squared ** -1.5).sum(axis=-1)
        if self.name == "yukawa":
            return q * k1(s / 2) / (4 * pi)
        if self.name == "oscillator":
            return 5 * np.cos(0.5 * pi * t) * q / (2 * pi * s)
        raise ValueError(f"Unknown world {self.name!r}")


@dataclass(frozen=True)
class Design:
    r0: float
    q: float
    v_tan: float
    angle: float = 0.0


@dataclass(frozen=True)
class PublicObservation:
    query_idx: int
    design: Design
    times: np.ndarray
    observed_positions: np.ndarray
    t_start: float = 0.0


@dataclass(frozen=True)
class TrajectoryData:
    design: Design
    times: np.ndarray
    positions: np.ndarray
    observed_positions: np.ndarray
    t_start: float = 0.0

    def public(self, query_idx: int) -> PublicObservation:
        return PublicObservation(query_idx, self.design, self.times,
                                 self.observed_positions.copy(), self.t_start)


PREFIX = (
    Design(0.65, 0.5, 0.35), Design(0.65, 0.5, 0.70),
    Design(4.00, 2.0, 0.25), Design(4.00, 2.0, 0.60),
)
CANDIDATES = tuple(
    Design(r, q, v)
    for r in (0.7, 1.5, 3.8, 4.6)
    for v in (0.45, 0.70)
    for q in (0.5, 2.0)
)
FORCED = {8: Design(0.65, 2.0, 0.45), 16: Design(4.0, 0.5, 0.40)}
# Interleave distance bands and charges, with seven queries per charge in the tail.
REPLAY = PREFIX + (FORCED[8], FORCED[16]) + tuple(
    CANDIDATES[i] for i in (1, 0, 4, 5, 8, 9, 3, 2, 7, 6, 14, 15, 12, 11)
)


def seed_streams(seed: int):
    """Return isolated noise, panel and controller generators, in that order."""
    children = np.random.SeedSequence(seed).spawn(3)
    # Re-seed from each child's state so a generator carries no parent entropy.
    return tuple(np.random.default_rng(child.generate_state(4)) for child in children)


def heldout_panel(rng: np.random.Generator) -> tuple[Design, ...]:
    """Six blocks of eight designs, ordered by radius band then charge."""
    panel = []
    for lo, hi in ((0.55, 0.85), (1.2, 2.0), (3.5, 5.0)):
        for q in (0.5, 2.0):
            for _ in range(8):
                r = rng.uniform(lo, hi)
                # Avoid nearly radial close passages at small radii and high q.
                v_min = 0.2 + 0.4 * min(1.0, sqrt(q / 2) * 0.75 / r)
                panel.append(Design(r, q, rng.uniform(v_min, 0.8), rng.uniform(0, 2 * pi)))
    return tuple(panel)


# Drift/kick coefficients in nbody_sampler.py. Each kick samples physical time
# after the preceding drift, including the two negative intermediate drifts.
_W = 1 / (2 - 2 ** (1 / 3))
_C = (_W / 2, (1 - _W) / 2, (1 - _W) / 2, _W / 2)
_D = (_W, 1 - 2 * _W, _W)


def integrate_batch(
    designs: Sequence[Design],
    force_fn: Callable,
    times=TIMES,
    dt: float = DT,
    softening: float = SOFTENING,
    *,
    integrator: str = "yoshida4",
    t_start=0.0,
) -> np.ndarray:
    """Integrate to elapsed times on the dt grid, returning (..., N, T, 2).

    force_fn(s, t, q) may introduce leading parameter draw axes by broadcasting.
    Complex arrays store pairs of Cartesian components for the moving particle.
    The source remains fixed at the origin, with q already divided by inertia.
    """
    times = np.asarray(times, dtype=float)
    if dt <= 0 or times.ndim != 1 or not times.size or len(designs) == 0:
        raise ValueError("Expected positive dt and nonempty designs and times")
    if not np.isfinite(times).all():
        raise ValueError("Expected finite times")
    steps = np.rint(times / dt).astype(int)
    if steps[0] < 0 or np.any(np.diff(steps) < 0) or np.any(abs(steps * dt - times) > 1e-10):
        raise ValueError("Times must be nonnegative, sorted and on the step grid")
    if integrator not in ("yoshida4", "rk4"):
        raise ValueError(f"Unknown integrator {integrator!r}")

    r0, q, v, angle = np.array(
        [(d.r0, d.q, d.v_tan, d.angle) for d in designs], dtype=float
    ).T
    unit = np.exp(1j * angle)
    pos, vel = r0 * unit, 1j * v * unit
    soft2 = softening**2

    def acceleration(z, t):
        r = np.abs(z)
        mag = force_fn(np.sqrt(r * r + soft2), t, q)
        return -z * (mag / np.maximum(r, 1e-12))

    stages = tuple((dt * c, dt * d) for c, d in zip(_C, _D))
    last_drift = dt * _C[-1]
    t = float(t_start) if np.ndim(t_start) == 0 else np.asarray(t_start, dtype=float)
    samples = []
    prev = 0
    for stop in steps:
        if integrator == "yoshida4":
            for _ in range(prev, stop):
                for drift, kick in stages:
                    pos = pos + drift * vel
                    t = t + drift
                    vel = vel + kick * acceleration(pos, t)
                pos = pos + last_drift * vel
                t = t + last_drift
        else:
            h = dt / 2
            for _ in range(prev, stop):
                a1 = acceleration(pos, t)
                v2, a2 = vel + h * a1, acceleration(pos + h * vel, t + h)
                v3, a3 = vel + h * a2, acceleration(pos + h * v2, t + h)
                v4, a4 = vel + dt * a3, acceleration(pos + dt * v3, t + dt)
                pos = pos + (dt / 6) * (vel + 2 * v2 + 2 * v3 + v4)
                vel = vel + (dt / 6) * (a1 + 2 * a2 + 2 * a3 + a4)
                t = t + dt
        samples.append(pos)
        prev = stop
    z = np.stack(np.broadcast_arrays(*samples), axis=-1)
    return np.stack((z.real, z.imag), axis=-1)


class Environment:
    """Private paired trials. Only public observations and calibration leave here."""

    def __init__(self, world: str, seed: int, *, noise_seed: int | None = None):
        config = WorldConfig(world)
        noise_rng, panel_rng, _ = seed_streams(seed)
        if noise_seed is not None:
            noise_rng = seed_streams(noise_seed)[0]
        self.sigma_obs = config.sigma_obs
        self.panel = heldout_panel(panel_rng)
        designs = PREFIX + CANDIDATES + tuple(FORCED.values())
        paths = integrate_batch(designs + self.panel, config.force)
        self._training = dict(zip(designs, paths[:len(designs)]))
        self.truth = paths[len(designs):].copy()
        self._noise = noise_rng.normal(0, self.sigma_obs, (len(REPLAY), len(TIMES), 2))

    def observe(self, query_idx: int, design: Design) -> PublicObservation:
        truth = self._training[design]
        data = TrajectoryData(design, TIMES, truth, truth + self._noise[query_idx])
        return data.public(query_idx)
