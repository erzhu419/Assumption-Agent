"""Private M2 simulators and exact public-history Bellman references.

Episode setup, drift injection and the DP tables belong to the offline harness.
Only public views, rewards and metered scalar readings enter the controller.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import math
from random import Random

from hegel_machine.cognition.m13_calibration_graph import SensorModelFamily
from m13_pilot_environments import EpisodeSeed, ExactValues, HORIZON, READ_COST


def _episode_key(seed: EpisodeSeed, episode: int) -> tuple:
    return (seed(episode) if callable(seed) else seed, episode)


def _draw(key: tuple, stream: str, counter: int = 0) -> Random:
    """Address each draw independently, even when sensor and world share a seed."""
    address = json.dumps((*key, stream, counter), separators=(",", ":"))
    return Random(sha256(address.encode()).digest())


class NoisySharedGainInstrument:
    """One persistent signed gain with a shared offset within each episode."""

    model_family = SensorModelFamily.SHARED_GAIN

    def __init__(self, gain: float, *, sigma: float = 0, seed: EpisodeSeed):
        if not math.isfinite(gain) or not math.isfinite(sigma) or sigma < 0:
            raise ValueError("Expected finite gain and nonnegative sensor noise")
        self._gain = gain
        self._sigma = sigma
        self._seed = seed
        self._episode = 0
        self._open = False
        self._count = 0
        self._channels = (0.0, 0.0)

    def start_episode(self, share: float):
        if not 0 <= share <= 1:
            raise ValueError("Share outside [0, 1]")
        self._start((share, 1 - share))

    def _start(self, channels):
        """Use the same simulator hook as the original two-channel pilot."""
        self._key = _episode_key(self._seed, self._episode)
        self._episode += 1
        self._offset = _draw(self._key, "offset").uniform(-1, 1)
        self._channels = tuple(map(float, channels))
        self._count = 0
        self._open = True

    @property
    def window_open(self) -> bool:
        return self._open

    @property
    def read_count(self) -> int:
        return self._count

    @property
    def cost(self) -> F:
        return READ_COST * self._count

    def _response(self, level):
        return self._gain * level

    def _read(self, level):
        if not self._open:
            raise RuntimeError("Reading window closed")
        error = _draw(self._key, "sensor", self._count).gauss(0, self._sigma)
        self._count += 1
        return self._offset + self._response(level) + error

    def read_channel(self, idx: int) -> float:
        if type(idx) is not int or idx not in (0, 1):
            raise ValueError("Invalid channel")
        return self._read(self._channels[idx])

    def read_reference(self, level: float) -> float:
        if not 0 <= level <= 1:
            raise ValueError("Reference outside [0, 1]")
        return self._read(float(level))


class AdditiveCrossedInstrument(NoisySharedGainInstrument):
    """The installation effect and cell-specific deviation both change slope."""

    model_family = SensorModelFamily.ADDITIVE_CROSSED

    def __init__(self, gain: float, *, installation_offset: float, eta: float = 0,
                 sigma: float = 0, seed: EpisodeSeed):
        super().__init__(gain + installation_offset + eta, sigma=sigma, seed=seed)


class NonlinearDriftingInstrument(NoisySharedGainInstrument):
    """A monotone warp preserves the two endpoints but changes interior levels."""

    model_family = SensorModelFamily.NONLINEAR_DRIFTING

    def __init__(self, gain: float, *, eta: float, sigma: float = 0, seed: EpisodeSeed):
        super().__init__(gain, sigma=sigma, seed=seed)
        if not -1 < eta < 1:
            raise ValueError("The warp must be strictly monotone")
        self._eta = eta

    def _response(self, level):
        return self._gain * (level + self._eta * level * (1 - level))

    def apply_drift(self, new_gain: float):
        if not math.isfinite(new_gain):
            raise ValueError("Expected a finite replacement gain")
        self._gain = new_gain


_INITIAL = tuple((x, 20 - x) for x in (3, 7, 10, 13, 17))
_ALLOCATIONS = ((14, 0), (7, 7), (0, 14))


def _after_service(state, action, shock):
    return tuple(max(0, x - d) + w for x, d, w in zip(state[:2], _ALLOCATIONS[action], shock))


class _MagnitudeEnv:
    """Twenty initial units. Both tasks expose only the total and step index."""

    initial: tuple
    shocks: tuple
    share_support = tuple(F(x, 20) for x, _ in _INITIAL)

    def __init__(self, instrument: NoisySharedGainInstrument, *, seed: EpisodeSeed):
        self._instrument = instrument
        self._seed = seed
        self._episode = 0
        self.reset()

    def reset(self) -> dict:
        self._key = _episode_key(self._seed, self._episode)
        self._episode += 1
        self._state = _draw(self._key, "initial").choice(self.initial)
        self._step = 0
        loads = self._state[:2]
        self._instrument._start(tuple(F(x, sum(loads)) for x in loads))
        return self.public_view()

    def public_view(self) -> dict:
        return {"step": self._step, "total": float(sum(self._state[:2]))}

    def step(self, action: int) -> tuple[dict, F, bool]:
        if self._step >= HORIZON:
            raise RuntimeError("Episode finished")
        if type(action) is not int or action not in (0, 1, 2):
            raise ValueError("Invalid action")
        self._instrument._open = False
        shock = _draw(self._key, "process", self._step).choice(self.shocks)
        self._state, reward = self.transition(self._state, action, shock)
        self._step += 1
        return self.public_view(), reward, self._step == HORIZON

    @classmethod
    def initial_action_values(cls) -> tuple:
        """First-action returns by revealed initial share with later shocks hidden."""
        return tuple(_bellman(cls, (state,), HORIZON) for state in cls.initial)


class MagnitudeStorageEnv(_MagnitudeEnv):
    """Drain up to 14 units before independent inflows of 2 or 7 in each tank.

    Tank capacities are 18 and 19. A stored unit costs one and overflow costs
    four and five respectively. Normalize costs by the initial volume.
    """

    initial = _INITIAL
    shocks = tuple(product((2, 7), repeat=2))

    @staticmethod
    def transition(state, action, shock):
        x, y = _after_service(state, action, shock)
        levels = min(x, 18), min(y, 19)
        cost = sum(levels) + 4 * (x - levels[0]) + 5 * (y - levels[1])
        return levels, 1 - F(cost, 20)


class MagnitudeQueueEnv(_MagnitudeEnv):
    """Serve up to 14 jobs before ten arrivals concentrated in a random lane.

    Pay one per job waiting and one more for changing the service allocation.
    """

    initial = tuple((*loads, None) for loads in _INITIAL)
    shocks = ((2, 8), (8, 2))

    @staticmethod
    def transition(state, action, shock):
        loads = _after_service(state, action, shock)
        cost = sum(loads) + (state[2] not in (None, action))
        return (*loads, action), 1 - F(cost, 20)


@lru_cache(None)
def _bellman(env: type[_MagnitudeEnv], belief: tuple, remaining: int) -> tuple:
    """Each repeated state carries one equally likely history in the posterior.

    Only observed totals and rewards split a belief. Maximize once within each
    successor belief to avoid giving the controller access to hidden arrivals.
    """
    values = []
    for action in range(len(_ALLOCATIONS)):
        groups = defaultdict(list)
        total = F(0)
        for state, shock in product(belief, env.shocks):
            successor, reward = env.transition(state, action, shock)
            total += reward
            groups[sum(successor[:2]), reward].append(successor)
        if remaining > 1:
            for group in groups.values():
                total += len(group) * max(_bellman(env, tuple(sorted(group)), remaining - 1))
        values.append(total / (len(belief) * len(env.shocks)))
    return tuple(values)


def _solve(env: type[_MagnitudeEnv]) -> ExactValues:
    return ExactValues(max(_bellman(env, env.initial, HORIZON)),
                       sum(map(max, env.initial_action_values())) / len(env.initial))


def solve_exact_dp_magnitude_storage() -> ExactValues:
    return _solve(MagnitudeStorageEnv)


def solve_exact_dp_magnitude_queue() -> ExactValues:
    return _solve(MagnitudeQueueEnv)
