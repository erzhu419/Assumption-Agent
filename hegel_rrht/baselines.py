"""Matched policies with access only to the shared grid and public reports."""

from typing import Protocol

import numpy as np

from .env import Context, GridSpec, PublicObservation
from .rrht import RRHT, high_mass_support, stakeout


class Agent(Protocol):
    def reset(self, grid_spec: GridSpec, agent_seed: int) -> None: ...

    def act(self, t: int, z_t: Context) -> tuple[np.ndarray, np.ndarray]: ...

    def observe(self, obs: PublicObservation) -> None: ...


class GreedyNoReg:
    """Choose the latest report's most likely component, including a cell MLE."""

    def reset(self, grid_spec, agent_seed):
        self.grid = grid_spec
        self.counts = np.zeros(grid_spec.size)
        self.n = 0
        self.winner = int(grid_spec.pi_human[:3].argmax())

    def act(self, t, z_t):
        p = self.counts / self.n if self.winner == 3 else self.grid.templates[self.winner]
        return stakeout(self.grid, p), p

    def observe(self, obs):
        # Score the empirical MLE *before* fitting the new point.
        cell = obs.o_t
        self.winner = int(self.grid.templates[:, cell].argmax())
        if self.n and self.counts[cell] / self.n > self.grid.templates[self.winner, cell]:
            self.winner = 3
        self.counts[cell] += 1
        self.n += 1


class HardReversePrune:
    """Update the surviving templates by Bayes' rule with irreversible pruning."""

    def reset(self, grid_spec, agent_seed):
        self.grid = grid_spec
        self.rng = np.random.default_rng(agent_seed)
        self.pi = grid_spec.pi_human[:3].copy()
        self.pi /= self.pi.sum()
        self.support = np.zeros_like(grid_spec.templates, dtype=bool)
        for i, p in enumerate(grid_spec.templates):
            self.support[i, high_mass_support(p)] = True

    def act(self, t, z_t):
        if not self.pi.any():
            # Randomize this all-tied action uniformly without favoring map edges.
            action = self.rng.choice(self.grid.feasible, self.grid.budget, replace=False)
            return action, self.grid.uniform
        p = self.pi @ self.grid.templates
        return stakeout(self.grid, p), p

    def observe(self, obs):
        cell = obs.o_t
        self.pi *= self.support[:, cell] * self.grid.templates[:, cell]
        mass = self.pi.sum()
        if mass:
            self.pi /= mass


class ClosedBayes_IMM:
    """Three persistent modes, each with an explicit uniform report channel."""

    p_stay = 0.95
    alpha_clutter = 0.05

    def reset(self, grid_spec, agent_seed):
        self.grid = grid_spec
        self.pi = grid_spec.pi_human[:3].copy()
        self.pi /= self.pi.sum()
        self.transition = np.full((3, 3), (1 - self.p_stay) / 2)
        np.fill_diagonal(self.transition, self.p_stay)
        self.likelihood = ((1 - self.alpha_clutter) * grid_spec.templates
                           + self.alpha_clutter * grid_spec.uniform)

    def act(self, t, z_t):
        # The stakeout targets the latent cell. Only the report has clutter.
        p = self.pi @ self.grid.templates
        return stakeout(self.grid, p), p

    def observe(self, obs):
        posterior = self.pi * self.likelihood[:, obs.o_t]
        posterior /= posterior.sum()
        self.pi = posterior @ self.transition


class OnlineKDE_NonParam:
    """Pool a global KDE with four context KDEs by discounted validation scores.

    Each binary feature defines a pair of kernels. Each conditional estimate
    borrows one effective sample from the global KDE. The global estimate has
    a small uniform pseudocount for novel reports. A rolling one-step-ahead
    log score determines each feature's weight, with equal initial weights.
    """

    gamma_kde = 0.92
    sigma_kde = 1.6
    temp = 1.0

    def reset(self, grid_spec, agent_seed):
        self.grid = grid_spec
        self.kernel = grid_spec.kernel(self.sigma_kde)
        self.sums = np.zeros((9, grid_spec.size))
        self.mass = np.zeros(9)
        self.scores = np.zeros(5)

    @staticmethod
    def _rows(z):
        # Row 0 is pooled. Rows (1, 2), (3, 4), ... store each binary split.
        return [0] + [1 + 2 * feature + bit for feature, bit in enumerate(z)]

    def _forecasts(self, rows):
        p = self.sums[rows]  # advanced indexing creates a copy
        p[0] += 0.25 * self.grid.uniform
        p[0] /= self.mass[0] + 0.25
        p[1:] += p[0]
        p[1:] /= self.mass[rows[1:], None] + 1
        return p

    def act(self, t, z_t):
        weights = np.exp((self.scores - self.scores.max()) / self.temp)
        p = (weights / weights.sum()) @ self._forecasts(self._rows(z_t))
        return stakeout(self.grid, p), p

    def observe(self, obs):
        rows = self._rows(obs.z_t)
        held_out = self._forecasts(rows)[:, obs.o_t]
        self.scores *= self.gamma_kde
        self.scores += np.log(held_out)
        self.sums *= self.gamma_kde
        self.mass *= self.gamma_kde
        self.sums[rows] += self.kernel[obs.o_t]
        self.mass[rows] += 1


class OnlineKDE_Strong(OnlineKDE_NonParam):
    """Context weighting selected on the audit's separate seeds 60–119."""

    gamma_kde = 0.97
    sigma_kde = 2.0
    temp = 0.4


class FixedPriorTree(RRHT):
    def __init__(self):
        super().__init__(fixed_prior=True)


class RRHT_NoPrior(RRHT):
    def __init__(self):
        super().__init__(lambda_0=0.0)


class RRHT_NoKL_MatchedTemp(RRHT):
    def __init__(self):
        super().__init__(lambda_kl=0.0, tau=self.default_tau + self.default_lambda_kl)


class OrdinaryBayes_FullTree(RRHT):
    """Unit-weight cumulative log likelihood between shared tree migrations."""

    def __init__(self):
        super().__init__(lambda_kl=1.0, lambda_0=0.0, tau=0.0, ordinary_bayes=True)


class RRHT_FrozenTopo_ClosedLib(RRHT):
    def __init__(self):
        super().__init__(frozen_topology=True, open_kde=False)


class RRHT_Refactor_ClosedLib(RRHT):
    def __init__(self):
        super().__init__(open_kde=False)


class RRHT_FrozenTopo_OpenKDE(RRHT):
    def __init__(self):
        super().__init__(frozen_topology=True)


class RRHT_Full(RRHT):
    pass


AGENTS = {agent.__name__: agent for agent in (
    GreedyNoReg, HardReversePrune, FixedPriorTree, ClosedBayes_IMM,
    OnlineKDE_NonParam, OnlineKDE_Strong, RRHT_NoPrior, RRHT_NoKL_MatchedTemp,
    OrdinaryBayes_FullTree, RRHT_FrozenTopo_ClosedLib, RRHT_Refactor_ClosedLib,
    RRHT_FrozenTopo_OpenKDE, RRHT_Full,
)}
