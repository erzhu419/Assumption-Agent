"""Private two-approach traffic simulator and public-history reference decisions.

Only public_view(), step feedback and paid scalar readings cross the boundary.
The simulator state, scenario generator and belief oracle are offline objects.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
import json
import math
from statistics import NormalDist
from typing import Callable, Sequence


Pair = tuple[int, int]
Measurement = str | tuple[str, F | float, int]
ACTIONS = (1, 2, 3)
CHANNELS = ("q0", "q1", "n0", "n1", "f0", "f1")
REGIMES = ("normal", "demand", "capacity", "spillback")
READ_COST = F(3, 100)


def _integer(x: int, minimum: int = 0) -> int:
    if type(x) is not int or x < minimum:
        raise ValueError(f"Expected an integer >= {minimum}")
    return x


def _rational(x) -> F:
    if type(x) not in (F, int, float) or (type(x) is float and not math.isfinite(x)):
        raise ValueError("Expected a finite scalar")
    return F(str(x)) if type(x) is float else F(x)


def _cost(x) -> F:
    value = _rational(x)
    if value < 0:
        raise ValueError("Negative cost")
    return value


def _pair(xs: Pair) -> Pair:
    if len(xs) != 2:
        raise ValueError("Expected two branches")
    return _integer(xs[0]), _integer(xs[1])


def _counter(seed: str | int, episode: int, stream: str, counter: int) -> int:
    payload = json.dumps([seed, episode, stream, counter], separators=(",", ":"))
    return int.from_bytes(sha256(payload.encode()).digest(), "big")


@dataclass(frozen=True)
class TrafficState:
    """One hidden trajectory hypothesis. Arrivals after the given trace are zero.

    f is the last completed transfer, initially zero. The detector offset at
    clock t is offset + drift*t. The installation term is shared across gains.
    """

    q: Pair
    n: Pair
    c: Pair = (3, 3)
    r: Pair = (3, 3)
    K: Pair = (3, 3)
    arrivals: tuple[Pair, ...] = ()
    offset: F = F(0)
    gains: tuple[F, F] = (F(1), F(1))
    drift: F = F(0)
    installation: F = F(0)
    f: Pair = (0, 0)
    t: int = 0
    k_prev: int = 2
    prev_reward: F = F(0)
    q_scale: int = 6
    f_scale: int = 3

    def __post_init__(self):
        for name in ("q", "n", "c", "r", "K", "f"):
            object.__setattr__(self, name, _pair(getattr(self, name)))
        if min(self.K) < 1 or any(n > k for n, k in zip(self.n, self.K)):
            raise ValueError("Invalid downstream storage or occupancy")
        object.__setattr__(self, "arrivals", tuple(_pair(a) for a in self.arrivals))
        _integer(self.t)
        _integer(self.q_scale, 1)
        _integer(self.f_scale, 1)
        if _integer(self.k_prev) not in ACTIONS:
            raise ValueError("Invalid previous action")
        for name in ("offset", "drift", "installation", "prev_reward"):
            object.__setattr__(self, name, _rational(getattr(self, name)))
        gains = tuple(map(_rational, self.gains))
        if len(gains) != 2 or any(g + self.installation == 0 for g in gains):
            raise ValueError("Expected two nonzero effective gains")
        object.__setattr__(self, "gains", gains)

    @property
    def N(self) -> int:
        return sum(self.q) + sum(self.n)

    @property
    def D(self) -> int:
        return sum(min(n, r) for n, r in zip(self.n, self.r))

    def public_view(self) -> dict:
        return dict(N=self.N, D=self.D, k_prev=self.k_prev, prev_reward=float(self.prev_reward),
                    t=self.t)

    def transition(self, k: int) -> TrafficState:
        if _integer(k) not in ACTIONS:
            raise ValueError("Invalid green split")
        arrivals = self.arrivals[self.t] if self.t < len(self.arrivals) else (0, 0)
        q, n, f = [], [], []
        for i, green in enumerate((k, 4 - k)):
            d = min(self.n[i], self.r[i])
            space = self.K[i] - self.n[i] + d
            flow = min(self.q[i], green, self.c[i], space)
            q.append(self.q[i] - flow + arrivals[i])
            n.append(self.n[i] - d + flow)
            f.append(flow)
        assert sum(q) + sum(n) == self.N + sum(arrivals) - self.D
        reward = F(sum(min(x, r) for x, r in zip(n, self.r)), 6)
        return replace(self, q=tuple(q), n=tuple(n), f=tuple(f), t=self.t + 1,
                       k_prev=k, prev_reward=reward)

    def response(self, measurement: Measurement) -> F:
        """Noise-free detector mean shared by the simulator and likelihoods."""
        if measurement in CHANNELS:
            kind, index = measurement
            branch = int(index)
            scale = {"q": self.q_scale, "n": self.K[branch], "f": self.f_scale}[kind]
            level = F(getattr(self, kind)[branch], scale)
        elif (isinstance(measurement, tuple) and len(measurement) == 3
              and measurement[0] == "reference"):
            _, level, branch = measurement
            level = _rational(level)
            if _integer(branch) > 1 or not 0 <= level <= 1:
                raise ValueError("Invalid reference branch or level")
        else:
            raise ValueError("Unknown measurement")
        return self.offset + self.t * self.drift + (self.gains[branch] + self.installation) * level


@dataclass(frozen=True)
class TrafficObjective:
    """Normalized utility is the negative accumulated traffic loss divided by scale."""

    dt: F = F(1)
    lambda_s: F = F(0)
    lambda_T: F = F(1)
    scale: F = F(100)

    def __post_init__(self):
        for name in ("dt", "lambda_s", "lambda_T", "scale"):
            object.__setattr__(self, name, _cost(getattr(self, name)))
        if not self.dt or not self.scale:
            raise ValueError("Expected positive duration and normalization scale")

    def loss(self, state: TrafficState, k: int) -> F:
        return self.dt * state.N + self.lambda_s * abs(k - state.k_prev)


@dataclass(frozen=True)
class TrafficOutcome:
    raw_loss: F
    utility: F
    measurement_cost: F
    perturbation_cost: F
    proposal_cost: F


class ArterialBottleneckEnv:
    """One irreversible trajectory. Pulse steps incur the same traffic loss as control."""

    def __init__(self, state: TrafficState, *, seed: str | int = 0, sigma: float = 0,
                 objective: TrafficObjective = TrafficObjective(),
                 read_cost: F = READ_COST, perturb_cost: F = F(0)):
        self._state = state
        self._seed = seed
        self._sigma = float(_cost(sigma))
        self._objective = objective
        self._read_cost = _cost(read_cost)
        self._perturb_cost = _cost(perturb_cost)
        self._reads = self._pulses = 0
        self._loss = self._proposal_cost = F(0)

    @property
    def state(self) -> TrafficState:
        """Offline inspection only."""
        return self._state

    def public_view(self) -> dict:
        return self._state.public_view()

    def _read(self, measurement: Measurement) -> F | float:
        mean = self._state.response(measurement)
        self._reads += 1
        if not self._sigma:
            return mean
        # Midpoints keep the inverse CDF strictly inside (0, 1).
        bits = _counter(self._seed, self._state.t, "read", self._reads) >> 204
        return float(mean) + self._sigma * NormalDist().inv_cdf((bits + 0.5) / 2**52)

    def read_channel(self, channel_name: str) -> F | float:
        if channel_name not in CHANNELS:
            raise ValueError("Unknown channel")
        return self._read(channel_name)

    def read_reference(self, level: F | float, branch: int = 0) -> F | float:
        return self._read(("reference", level, branch))

    def step(self, k: int) -> tuple[dict, F]:
        successor = self._state.transition(k)
        self._loss += self._objective.loss(self._state, k)
        self._state = successor
        return self.public_view(), successor.prev_reward

    def step_perturb(self, k_action: int, duration: int = 1) -> F:
        reward = F(0)
        for _ in range(_integer(duration, 1)):
            reward += self.step(k_action)[1]
            self._pulses += 1
        return reward

    def wait(self, duration: int = 1) -> F:
        return sum((self.step(2)[1] for _ in range(_integer(duration, 1))), F(0))

    def primitives(self, branch: int = 0) -> dict[str, Callable]:
        """Numeric ObservationContract callbacks with CHANNELS indices and a reference branch."""
        if _integer(branch) > 1:
            raise ValueError("Unknown reference branch")

        def channel(index: int) -> float:
            if _integer(index) >= len(CHANNELS):
                raise ValueError("Unknown channel")
            return float(self.read_channel(CHANNELS[index]))

        return {
            "read_channel": channel,
            "read_reference": lambda level: float(self.read_reference(level, branch)),
            "step_perturb": lambda k, duration: float(self.step_perturb(k, duration)),
            "wait": lambda duration: float(self.wait(duration)),
        }

    def record_proposal(self, cost: F) -> None:
        self._proposal_cost += _cost(cost)

    def outcome(self) -> TrafficOutcome:
        loss = self._loss + self._objective.lambda_T * self._state.N
        return TrafficOutcome(loss, -loss / self._objective.scale, self._reads * self._read_cost,
                              self._pulses * self._perturb_cost, self._proposal_cost)


@dataclass(frozen=True)
class FamilyCScenarioGenerator:
    """Counter-addressed draws allow paired comparisons across controls and sensors."""

    seed: str | int = 0
    horizon: int = 8
    max_storage: int = 7
    max_queue: int = 12
    arrival_support: tuple[int, ...] = (0, 1, 2)
    demand_boost: int = 2

    def __post_init__(self):
        _integer(self.horizon, 1)
        _integer(self.max_storage, 3)
        _integer(self.max_queue, 1)
        _integer(self.demand_boost, 1)
        if not self.arrival_support:
            raise ValueError("Empty arrival support")
        object.__setattr__(self, "arrival_support", tuple(map(_integer, self.arrival_support)))

    def sample(self, index: int, *, regime: str | None = None, drift: bool | None = None,
               mirror: bool | None = None) -> TrafficState:
        _integer(index)

        def draw(stream: str, size: int, counter: int = 0) -> int:
            return _counter(self.seed, index, stream, counter) % size

        if regime is None:
            regime = REGIMES[draw("regime", len(REGIMES))]
        if drift is None:
            drift = bool(draw("drift", 2))
        if mirror is None:
            mirror = bool(draw("mirror", 2))
        if regime not in REGIMES or type(drift) is not bool or type(mirror) is not bool:
            raise ValueError("Invalid scenario controls")

        def orient(xs):
            return xs[::-1] if mirror else xs

        K = tuple(3 + draw("storage", self.max_storage - 2, i) for i in range(2))
        q = tuple(draw("queue", self.max_queue + 1, i) for i in range(2))
        n = tuple(draw("occupancy", k + 1, i) for i, k in enumerate(K))
        c = r = (3, 3)
        if regime == "capacity":
            c = (1 + draw("capacity", 2), 3)
        if regime == "spillback":
            n = (K[0], n[1])
            r = (draw("exit", 2), 3)
        support = self.arrival_support
        boost = self.demand_boost if regime == "demand" else 0
        arrivals = tuple(orient((support[draw("arrival0", len(support), t)] + boost,
                                 support[draw("arrival1", len(support), t)]))
                         for t in range(self.horizon))
        gains = tuple(F((1 - 2 * draw("sign", 2, i)) * (2 + draw("gain", 5, i)), 4)
                      for i in range(2))
        slope = F(1 - 2 * draw("drift_sign", 2), 100) if drift else F(0)
        return TrafficState(orient(q), orient(n), orient(c), orient(r), orient(K), arrivals,
                            offset=F(draw("offset", 201) - 100, 100), gains=orient(gains),
                            drift=slope)

    def capacity_pair(self, index: int) -> tuple[TrafficState, TrafficState]:
        """Move only the bottleneck. No queue measurement distinguishes the pair."""
        state = self.sample(index, regime="capacity", mirror=False)
        return state, replace(state, c=state.c[::-1])


@dataclass(frozen=True)
class AliasingWitness:
    states: tuple[TrafficState, ...]
    payoffs: tuple[tuple[F, ...], ...]
    optimal_actions: tuple[int, ...]
    differences: tuple[F, ...]
    protocol_actions: tuple[int, ...]
    V_passive: F
    V_revealed: F
    VOI_C: F
    NVOI_C: F


def family_c_aliasing_witness(offset: F = F(2, 7)) -> AliasingWitness:
    """Evaluate all three allocations and decode a paid difference at unit gain."""
    states = (
        TrafficState((6, 1), (2, 1), offset=offset),
        TrafficState((5, 2), (2, 1), c=(2, 3), offset=offset),
        TrafficState((3, 3), (3, 1), r=(2, 3), offset=offset),
    )
    payoffs = tuple(tuple(s.transition(k).prev_reward for k in ACTIONS) for s in states)
    optimal = tuple(ACTIONS[row.index(max(row))] for row in payoffs)
    passive = max(map(sum, zip(*payoffs))) / len(states)
    revealed = sum(map(max, payoffs)) / len(states)
    policy = {F(s.q[0], s.q_scale): k for s, k in zip(states, optimal)}
    trials = tuple(ArterialBottleneckEnv(s) for s in states)
    differences = tuple(env.read_channel("q0") - env.read_reference(0) for env in trials)
    actions = tuple(policy[d] for d in differences)
    net = sum(row[ACTIONS.index(k)] - env.outcome().measurement_cost
              for row, k, env in zip(payoffs, actions, trials)) / len(states)
    return AliasingWitness(states, payoffs, optimal, differences, actions,
                           passive, revealed, revealed - passive, net - passive)


@dataclass(frozen=True)
class NegativeControlWitness:
    states: tuple[TrafficState, ...]
    extreme_discharges: tuple[Pair, ...]
    V_passive: F
    V_clairvoyant: F
    queue_probe_voi: F


def family_c_negative_control_witness() -> NegativeControlWitness:
    """Enumerate policies indexed by public D1, with and without initial side information."""
    states = tuple(TrafficState((6, 6), (1, 1), c=c) for c in ((1, 3), (3, 1)))
    discharges = tuple(tuple(s.transition(k).D for s in states) for k in (1, 3))

    def value(labels) -> F:
        total = F(0)
        for label in set(labels):
            group = [s for s, key in zip(states, labels) if key == label]
            scores = []
            for k in ACTIONS:
                feedback = defaultdict(list)
                first = 0
                for state in group:
                    successor = state.transition(k)
                    first += successor.D
                    feedback[successor.D].append(successor)
                second = 0
                for posterior in feedback.values():
                    second += max(sum(s.transition(a).D for s in posterior) for a in ACTIONS)
                scores.append(first + second)
            total += max(scores)
        return total / (6 * len(states))

    passive = value((None, None))
    probe = value(tuple(s.q for s in states))
    return NegativeControlWitness(states, discharges, passive,
                                  value(tuple(s.c for s in states)), probe - passive)


def gaussian_bin_probabilities(mean: float, sigma: float,
                               bin_edges: Sequence[float]) -> tuple[float, ...]:
    """Mass in the common bins, with implicit infinite lower and upper endpoints."""
    edges = tuple(map(float, bin_edges))
    if (not math.isfinite(mean) or not math.isfinite(sigma) or sigma <= 0
            or any(not math.isfinite(x) for x in edges)
            or any(a >= b for a, b in zip(edges, edges[1:]))):
        raise ValueError("Expected finite mean, positive sigma and increasing finite edges")
    normal = NormalDist(float(mean), float(sigma))
    cumulative = (0.0, *(normal.cdf(x) for x in edges), 1.0)
    return tuple(b - a for a, b in zip(cumulative, cumulative[1:]))


def tv_coupling_bound(horizon: int, reads: int, epsilon: float, reward_range: float) -> float:
    """Use the total read cap over the trajectory and the range of cumulative payoff."""
    if not 0 <= epsilon <= 1 or not math.isfinite(reward_range) or reward_range < 0:
        raise ValueError("Invalid total variation or payoff range")
    return (_integer(horizon) + _integer(reads)) * epsilon * reward_range


def solve_family_c_belief_dp(
    states: Sequence[TrafficState], horizon: int, *, prior: Sequence[F] | None = None,
    reads: int = 0, measurements: Sequence[Measurement] = ("q0",), read_cost: F = READ_COST,
    sigma: float = 0, bin_edges: Sequence[float] = (), objective: TrafficObjective | None = None,
) -> F | float:
    """Optimize over public histories with up to reads paid samples per decision.

    The prior covers complete hidden hypotheses, including offsets and future
    arrival paths. Only the public projection or a paid observation splits a
    belief. Each measurement is a channel name or ("reference", level, branch).
    By default optimize summed diagnostic throughput. Passing an objective
    selects longitudinal utility including the final inventory penalty.
    """
    _integer(horizon)
    _integer(reads)
    read_cost = _cost(read_cost)
    states = tuple(states)
    if not states or not math.isfinite(sigma) or sigma < 0:
        raise ValueError("Expected a nonempty prior and finite nonnegative sigma")
    weights = ((F(1, len(states)),) * len(states) if prior is None
               else tuple(map(_cost, prior)))
    if len(weights) != len(states) or sum(weights) != 1:
        raise ValueError("Expected one probability per state, summing to one")
    measurements = tuple(measurements)
    edges = tuple(bin_edges)
    if sigma and not edges:
        raise ValueError("Noisy measurements require shared bin edges")

    @lru_cache(None)
    def likelihood(state, measurement):
        mean = state.response(measurement)
        if not sigma:
            return ((mean, F(1)),)
        return tuple(enumerate(gaussian_bin_probabilities(mean, sigma, edges)))

    @lru_cache(None)
    def transition(state, k):
        return state.transition(k)

    def continuation(outcomes, h, left):
        groups = defaultdict(lambda: defaultdict(F))
        for observation, state, mass in outcomes:
            if mass:
                groups[observation][state] += mass
        expected = F(0)
        for group in groups.values():
            probability = sum(group.values())
            posterior = tuple((s, p / probability) for s, p in group.items())
            expected += probability * value(posterior, h, left)
        return expected

    @lru_cache(None)
    def value(belief, h, left):
        if h == 0:
            if objective is None:
                return F(0)
            return -objective.lambda_T * sum(p * s.N for s, p in belief) / objective.scale
        scores = []
        for k in ACTIONS:
            immediate = F(0)
            outcomes = []
            for s, p in belief:
                successor = transition(s, k)
                reward = (successor.prev_reward if objective is None
                          else -objective.loss(s, k) / objective.scale)
                immediate += p * reward
                outcomes.append((tuple(successor.public_view().values()), successor, p))
            scores.append(immediate + continuation(outcomes, h - 1, reads))
        if left:
            for measurement in measurements:
                outcomes = ((y, s, p * conditional) for s, p in belief
                            for y, conditional in likelihood(s, measurement))
                scores.append(continuation(outcomes, h, left - 1) - read_cost)
        return max(scores)

    initial = ((tuple(s.public_view().values()), s, p) for s, p in zip(states, weights))
    return continuation(initial, horizon, reads)
