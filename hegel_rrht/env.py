"""Public map and observations, plus the runner's private episode generator.

Cells are indexed by 20*y + x. A report is revealed only after the stakeout.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from typing import ClassVar

import numpy as np


SCENARIOS = (
    "S1_PriorAligned",
    "S2_NoisyOutliers",
    "S3_WrongEarlySplit",
    "S4_PriorViolated_Supermarket",
    "S5_OpenWorldShift",
)
FEATURES = ("day_type", "hour_bin", "cue_spurious", "zone_signal")
TEMPLATE_NAMES = ("FootLazy", "MotoArterial", "CarHighway")
Context = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class PublicObservation:
    t: int
    z_t: Context
    o_t: int
    hit_t: bool


def _normalize(weights: np.ndarray) -> np.ndarray:
    return weights / weights.sum(axis=-1, keepdims=True)


def _gaussian(distance_squared: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-distance_squared / (2 * sigma**2))


def _residential(xy: np.ndarray, anchor: tuple[int, int], free: np.ndarray) -> np.ndarray:
    return _normalize(_gaussian(((xy - anchor) ** 2).sum(axis=1), 1.8) * free)


@dataclass(frozen=True, slots=True, eq=False)
class GridSpec:
    """Fixed public geometry and hypotheses shared across all runs."""

    width: ClassVar[int] = 20
    size: ClassVar[int] = width**2
    budget: ClassVar[int] = 25
    anchor: ClassVar[tuple[int, int]] = (4, 5)
    anchor2: ClassVar[tuple[int, int]] = (15, 15)
    epsilon_mkt: ClassVar[float] = 0.02

    xy: np.ndarray = field(init=False)
    hard: np.ndarray = field(init=False)
    feasible: np.ndarray = field(init=False)
    arterial: np.ndarray = field(init=False)
    market: np.ndarray = field(init=False)
    uniform: np.ndarray = field(init=False)
    templates: np.ndarray = field(init=False)
    pi_human: np.ndarray = field(init=False)
    spatial_prior: np.ndarray = field(init=False)

    def __post_init__(self):
        y, x = np.divmod(np.arange(self.size), self.width)
        xy = np.column_stack((x, y))
        # A river with three crossings, plus a restricted block.
        river = ((x == 7) | (x == 8)) & ~np.isin(y, (4, 10, 15))
        hard = river | ((16 <= x) & (x <= 18) & (8 <= y) & (y <= 9))
        free = ~hard
        market = (13 <= x) & (x <= 17) & (2 <= y) & (y <= 6) & free
        # epsilon_mkt is total feasible market mass. Redistribute the remainder
        # uniformly over other feasible cells, keeping every free cell possible.
        spatial_prior = (self.epsilon_mkt * _normalize(market)
                         + (1 - self.epsilon_mkt) * _normalize(free & ~market))
        dx, dy = abs(x - 10), abs(y - 10)
        arterial = ((dx == 0) | (dy == 0)) & free
        outer = arterial & (np.maximum(dx, dy) >= 5)
        outer_d2 = ((xy[:, None] - xy[outer]) ** 2).sum(axis=2).min(axis=1)
        central = _gaussian(dx**2 + dy**2, 4.5)
        templates = np.stack((
            _residential(xy, self.anchor, free),
            _normalize(_gaussian(np.minimum(dx, dy) ** 2, 1.1) * central * free),
            _normalize(_gaussian(outer_d2, 1.4) * free),
        ))

        for name, array in (
            ("xy", xy),
            ("hard", hard),
            ("feasible", np.flatnonzero(free)),
            ("arterial", arterial),
            ("market", market),
            ("uniform", _normalize(free)),
            ("templates", templates),
            ("pi_human", np.array([0.32, 0.32, 0.32, 0.04])),
            ("spatial_prior", spatial_prior),
        ):
            array.flags.writeable = False
            object.__setattr__(self, name, array)

    @lru_cache(maxsize=8)
    def kernel(self, sigma: float) -> np.ndarray:
        """Row i gives a normalized feasible-cell kernel centered on report i."""
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be positive and finite")
        x, y = self.xy.T
        d2 = (np.subtract.outer(x, x[self.feasible]) ** 2
              + np.subtract.outer(y, y[self.feasible]) ** 2)
        d2 -= d2.min(axis=1, keepdims=True)
        k = np.zeros((self.size, self.size))
        k[:, self.feasible] = _normalize(_gaussian(d2, sigma))
        k.flags.writeable = False
        return k


@dataclass(frozen=True, slots=True, eq=False)
class Episode:
    """Paired private data for the evaluator. Agents only see one context at a time."""

    contexts: tuple[Context, ...]
    targets: np.ndarray
    reports: np.ndarray


def _jitter_neighbors(grid: GridSpec, targets: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """Choose the largest independent uniform draw among valid axial neighbors."""
    x, y = grid.xy[targets].T
    in_bounds = np.column_stack((x > 0, x < grid.width - 1, y > 0, y < grid.width - 1))
    neighbors = targets[:, None] + np.array([-1, 1, -grid.width, grid.width])
    # Test obstacles only for in-bounds directions, preserving one draw per cell.
    valid = np.zeros_like(in_bounds)
    valid[in_bounds] = ~grid.hard[neighbors[in_bounds]]
    direction = np.where(valid, draws, -np.inf).argmax(axis=1)
    return neighbors[np.arange(len(targets)), direction]


def generate_episode(grid: GridSpec, scenario: str, env_seed: int, horizon: int = 60) -> Episode:
    """Split the private environment seed into horizon-invariant random streams."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    mechanism, context, latent, noise, clutter = np.random.default_rng(env_seed).spawn(5)
    z = context.integers(2, size=(horizon, 4))
    free = ~grid.hard
    x, y = grid.xy.T
    if scenario in SCENARIOS[:2]:
        # Pair targets and noise draws across S1 and S2 as well as across agents.
        p = _normalize(grid.templates[mechanism.integers(3)] * ~grid.market)
        eta = 0.02 if scenario == SCENARIOS[0] else 0.20
    elif scenario == SCENARIOS[2]:
        early = z[:12]
        early[:, 2] = early[:, 0] ^ (mechanism.random(len(early)) >= 0.90)
        secondary = _residential(grid.xy, grid.anchor2, free)
        p = np.stack((grid.templates[1], secondary))[z[:, 0]]
        eta = 0.02
    elif scenario == SCENARIOS[3]:
        d2 = (x - 15) ** 2 + (y - 4) ** 2
        insider = _normalize(_gaussian(d2, 1.6) * grid.market)
        # A small fraction of trips are en route on nearby access roads.
        access = _normalize(_gaussian(d2, 3.0) * grid.arterial)
        p = 0.975 * insider + 0.025 * access
        eta = 0.05
    elif scenario == SCENARIOS[4]:
        diagonal = (abs(x - y) <= 1) & (3 <= x) & (x <= 9) & free
        opposite = (abs(x + y - 19) <= 1) & (11 <= x) & (x <= 17) & free
        p = _normalize(np.stack((diagonal, opposite)))[z[:, 1]]
        p[:25] = grid.templates[0]
        eta = 0.03
    else:
        raise ValueError(f"Unknown scenario {scenario!r}")

    # Inverse CDF sampling supports both a single law and one law per time step.
    cdf = p.cumsum(axis=-1)
    targets = (latent.random((horizon, 1)) * cdf[..., -1:] >= cdf).sum(axis=1)
    draws = noise.random((horizon, 6))
    jittered = _jitter_neighbors(grid, targets, draws[:, 2:])
    reports = np.where(draws[:, 1] < 0.15, jittered, targets)
    reports = np.where(draws[:, 0] < eta, clutter.choice(grid.feasible, horizon), reports)
    targets.flags.writeable = reports.flags.writeable = False
    return Episode(tuple(map(tuple, z.tolist())), targets, reports)
