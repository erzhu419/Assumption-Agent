"""Private pilot simulators and exact public-history Bellman references.

Only public_view(), step() feedback and the two scalar read results belong on
the agent side of the boundary. Simulator objects and DP states stay offline.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import math
from random import Random
from typing import Callable, NamedTuple


EpisodeSeed = str | Callable[[int], str]


READ_COST = F(3, 100)
HORIZON = 3


class LinearChannelInstrument:
    """One persistent signed gain. A new episode draws an independent offset."""

    def __init__(self, gain: float, *, seed: EpisodeSeed) -> None:
        if not math.isfinite(gain) or gain == 0:
            raise ValueError("A finite nonzero gain is required")
        self._gain = gain
        self._episode_seed = seed if callable(seed) else None
        self._episode = 0
        self._rng = Random(0 if callable(seed) else f"offset/{seed}")
        self._channels = ()
        self._open = False
        self._count = 0

    def _start(self, channels: tuple[F, F]) -> None:
        if self._episode_seed:
            self._rng.seed(self._episode_seed(self._episode))
            self._episode += 1
        self._channels = channels
        self._offset = self._rng.uniform(-1, 1)
        self._count = 0
        self._open = True

    @property
    def cost(self) -> F:
        return READ_COST * self._count

    def _read(self, level: float) -> float:
        if not self._open or self._count >= 4:
            raise RuntimeError("Reading window closed or four readings exhausted")
        self._count += 1
        return self._offset + self._gain * level

    def read_channel(self, channel_idx: int) -> float:
        if type(channel_idx) is not int or channel_idx not in (0, 1):
            raise ValueError("Invalid channel")
        return self._read(float(self._channels[channel_idx]))

    def read_reference(self, ref_level: float) -> float:
        if not 0 <= ref_level <= 1:
            raise ValueError("Reference must lie in [0, 1]")
        return self._read(float(ref_level))


class _Feedback(NamedTuple):
    state: tuple
    reward: F


class _Environment:
    initial: tuple
    shocks: tuple

    def __init__(self, instrument: LinearChannelInstrument, *, seed: EpisodeSeed) -> None:
        self._instrument = instrument
        self._episode_seed = seed if callable(seed) else None
        self._episode = 0
        self._rng = Random(0 if callable(seed) else f"world/{seed}")
        self.reset()

    def reset(self) -> dict:
        if self._episode_seed:
            self._rng.seed(self._episode_seed(self._episode))
            self._episode += 1
        self._state = self._rng.choice(self.initial)
        self._step = 0
        values = self._state[:2]
        self._instrument._start(tuple(F(x, sum(values)) for x in values))
        return self.public_view()

    def public_view(self) -> dict:
        return {"step": self._step, "total": float(sum(self._state[:2]))}

    def step(self, action: int) -> tuple[dict, F, bool]:
        if self._step >= HORIZON:
            raise RuntimeError("Episode finished")
        if type(action) is not int or action not in (0, 1):
            raise ValueError("Invalid action")
        self._instrument._open = False
        self._state, reward = self.transition(self._state, action, self._rng.choice(self.shocks))
        self._step += 1
        return self.public_view(), reward, self._step == HORIZON


class CoupledStorageEnv(_Environment):
    """Drain before the independent inflows. Feedback is total volume and reward.

    v_i = max(0, x_i - 1[i=a]/2) + inflow_i, x'_i = min(1, v_i).
    With O = sum(v_i - x'_i), S = sum(x'_i), reward is 1 - c O - d S.
    The optimal three-step expected (sum O, sum S) pairs are
    (11/256, 857/256) and (0, 25/8) for passive and revealed histories.
    Solve c*11/256 + d*857/256 = 53/128 and d*25/8 = 29/80.
    The DP below re-optimizes both actions at every feedback history.
    """

    initial = ((F(1, 4), F(3, 4)), (F(3, 4), F(1, 4)))
    shocks = tuple(product((F(1, 8), F(3, 8)), repeat=2))

    @staticmethod
    def transition(state, action, shock) -> _Feedback:
        volumes = tuple(max(0, x - F(i == action, 2)) + shock[i] for i, x in enumerate(state))
        levels = tuple(min(F(1), v) for v in volumes)
        overflow = sum(volumes) - sum(levels)
        reward = 1 - F(1647, 2750) * overflow - F(29, 250) * sum(levels)
        return _Feedback(levels, reward)


class DeadlineQueueEnv(_Environment):
    """State is (urgent0, urgent1, young0, young1, last action).

    Initially no young jobs. Serve oldest first with capacity 2, or 1 on
    switching. Unserved urgent jobs expire, surviving young jobs age, and
    a fresh pair of young jobs enters a uniformly chosen queue. Only urgent
    total and reward are observed. Reward = 1 - expired/4. The first action
    loses 5/2 or 2 jobs in expectation. In step two, staying can clear the
    entire batch with probability 1/2. Otherwise two age and a switch can
    save one at step three. Expected additional expirations are thus 1/2.
    """

    initial = ((1, 3, 0, 0, None), (3, 1, 0, 0, None))
    shocks = ((2, 0), (0, 2))

    @staticmethod
    def transition(state, action, shock) -> _Feedback:
        previous = state[4]
        capacity = 2 if previous in (None, action) else 1
        served = min(capacity, state[action])
        expired = sum(state[:2]) - served
        young = list(state[2:4])
        young[action] = max(0, young[action] - (capacity - served))
        return _Feedback((*young, *shock, action), 1 - F(expired, 4))


@dataclass(frozen=True)
class ExactValues:
    passive: F
    revealed: F

    @property
    def voi(self) -> F:
        return self.revealed - self.passive

    @property
    def net(self) -> F:
        return self.voi - 2 * READ_COST


def _solve(env: type[_Environment]) -> ExactValues:
    """Keep multiplicities of equally probable histories within each posterior.

    Maximize outside each belief's expectation. Only the initial belief changes
    in the revealed case. Later shocks remain hidden in both optimizations.
    """
    @lru_cache(None)
    def value(belief: tuple, remaining: int) -> F:
        returns = []
        for action in (0, 1):
            groups = defaultdict(list)
            total = F(0)
            for state, shock in product(belief, env.shocks):
                successor, reward = env.transition(state, action, shock)
                total += reward
                groups[sum(successor[:2]), reward].append(successor)
            if remaining > 1:
                for group in groups.values():
                    total += len(group) * value(tuple(sorted(group)), remaining - 1)
            returns.append(total / (len(belief) * len(env.shocks)))
        return max(returns)

    return ExactValues(value(env.initial, HORIZON),
                       sum(value((s,), HORIZON) for s in env.initial) / len(env.initial))


def solve_exact_dp_storage() -> ExactValues:
    return _solve(CoupledStorageEnv)


def solve_exact_dp_queue() -> ExactValues:
    return _solve(DeadlineQueueEnv)
