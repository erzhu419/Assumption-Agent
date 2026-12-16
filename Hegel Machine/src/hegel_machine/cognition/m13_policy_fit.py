"""Step-local Bayesian linear action values from completed public trajectories."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from math import isfinite, sqrt, tanh
import re

import numpy as np

from .m13_contracts import PolicyContract


@dataclass(frozen=True)
class TransitionRecord:
    """A pre-action observation and its realized outcome, stamped at execution."""

    trial_id: str
    instrument_handle: str
    calibration_version: int
    control_sig: str
    step: int
    total: float
    previous: int
    prev_reward: float
    z_hat: float | None
    action: int
    reward: float
    return_to_go: float
    quarantined: bool = False

    def __post_init__(self):
        if not all(type(x) is str and x for x in
                   (self.trial_id, self.instrument_handle, self.control_sig)):
            raise ValueError("Missing transition provenance")
        if (type(self.step) is not int or self.step < 0
                or type(self.calibration_version) is not int or self.calibration_version < 0
                or type(self.quarantined) is not bool):
            raise ValueError("Invalid transition stamp")
        if (type(self.action) is not int or self.action not in (0, 1)
                or type(self.previous) is not int
                or self.previous not in ((0, 1) if self.step else (-1,))):
            raise ValueError("Invalid action history")
        values = (self.total, self.prev_reward, self.reward, self.return_to_go)
        if self.z_hat is not None:
            values += (self.z_hat,)
        if any(type(x) not in (float, int) or not isfinite(x) for x in values):
            raise ValueError("Nonfinite transition data")


_FEATURES = ("bias", "align", "abs_z", "stay", "total", "total_stay", "prev_reward_stay")
_COEFFICIENT = re.compile(r"map_step[0-9]+_(?:" + "|".join(_FEATURES) + ")")


def _features(total, previous, prev_reward, z_hat, action):
    # Independent step blocks are equivalent to one step-indicator design matrix.
    z = 0.0 if z_hat is None else z_hat
    stay = 0 if previous == -1 else (1 if previous == action else -1)
    return np.array([1, (1 - 2 * action) * z, abs(z), stay, total, total * stay,
                     prev_reward * stay], dtype=float)


def _contrast(previous, z_hat, action):
    if previous != -1:
        return 1 if action == previous else -1
    if not z_hat:
        return 0
    return 1 if (1 - 2 * action) * z_hat > 0 else -1


@dataclass(frozen=True)
class ActionValueFit:
    weights: np.ndarray
    covariance: np.ndarray

    def predict(self, phi):
        """Return the posterior mean and variance of a value or linear contrast."""
        return float(phi @ self.weights), max(0.0, float(phi @ self.covariance @ phi))


def _weighted_ridge(rows, ridge):
    """Unit weight per realized trial, isotropic zero prior, plug-in residual noise."""
    design = np.array([_features(r.total, r.previous, r.prev_reward, r.z_hat, r.action)
                       for r in rows])
    returns = np.array([r.return_to_go for r in rows])
    identity = np.eye(design.shape[1])
    precision = design.T @ design + ridge * identity
    solution = np.linalg.solve(precision, np.column_stack((design.T @ returns, identity)))
    weights = solution[:, 0]
    residual = returns - design @ weights
    noise_variance = float(residual @ residual) / len(rows)
    return ActionValueFit(weights, noise_variance * solution[:, 1:])


class EmpiricalPolicyFitter:
    """One contrast budget per evidence pool, independent of calibration revisions.

    Rebuild every step block from the supplied clean pool before each episode.
    The proposal supplies the prior vote. Only parameters named
    map_step{index}_{feature} are fitted. Missing blocks revert to the zero prior
    even if the input contract was itself fitted before a quarantine.
    """

    def __init__(self, *, ridge=0.1, kappa=0.8):
        if not isfinite(ridge) or ridge <= 0 or not isfinite(kappa) or kappa < 0:
            raise ValueError("Invalid prior precision or uncertainty threshold")
        self.ridge = ridge
        self.kappa = kappa
        self.probe_used = False
        self._rows = {}
        self.fits = {}

    def update_policy_parameters(self, policy: PolicyContract,
                                 clean_transitions: Iterable[TransitionRecord]) -> PolicyContract:
        rows = defaultdict(list)
        seen = set()
        for row in clean_transitions:
            if row.quarantined or row.control_sig != policy.environment_family:
                continue
            key = (row.trial_id, row.step)
            if key in seen:
                raise ValueError("Duplicate transition")
            seen.add(key)
            rows[row.step].append(row)
        self._rows = dict(rows)
        self.fits = {t: _weighted_ridge(block, self.ridge) for t, block in rows.items()}
        parameters = {k: 0.0 if _COEFFICIENT.fullmatch(k) else v for k, v in policy.parameters.items()}
        for step, fit in self.fits.items():
            for name, weight in zip(_FEATURES, fit.weights):
                parameters[f"map_step{step}_{name}"] = float(weight)
        return replace(policy, parameters=parameters, version=policy.version + 1)

    def _probe_warranted(self, row, direction, confidence):
        if row.step == 0:
            # Sign-symmetric initial shock test: probe once only when Step-0
            # reward drops sharply below the rest of the episode's average.
            remaining = sum(r.trial_id == row.trial_id for t, block in self._rows.items()
                            if t > row.step for r in block)
            if not remaining:
                return False
            after = (row.return_to_go - row.reward) / remaining
            return after - row.reward > (0.55 + 0.15 * confidence) * abs(after)
        if direction > 0:
            # Test persistence only if its relative reward decline exceeds
            # the bounded score margin. Small fluctuations need no intervention.
            before, after = row.prev_reward, row.reward
        else:
            # A switch can pay immediately but lose utility later in the trial.
            remaining = sum(r.trial_id == row.trial_id for t, block in self._rows.items()
                            if t > row.step for r in block)
            if not remaining:
                return False
            before, after = row.reward, (row.return_to_go - row.reward) / remaining
        return before - after > confidence * abs(after)

    def select_action(self, scores: Mapping[str, float], public_view: Mapping,
                      z_hat: float | None, *, allow_probe: bool = True) -> int:
        """Test a missing contrast once, then require a resolved posterior advantage."""
        step, previous = public_view["step"], public_view["previous"]
        preferred = int(scores["1"] > scores["0"])
        direction = _contrast(previous, z_hat, preferred)
        rows = self._rows.get(step, ())
        if not direction or not rows:
            return preferred
        observed = {_contrast(r.previous, r.z_hat, r.action) for r in rows}
        if not {-1, 1} <= observed:
            confidence = abs(tanh(scores["1"] - scores["0"]))
            if (allow_probe and not self.probe_used and direction in observed
                    and self._probe_warranted(rows[-1], direction, confidence)):
                self.probe_used = True
                return 1 - preferred
            return preferred

        state = (public_view["total"], previous, public_view["reward"], z_hat)
        difference = _features(*state, 1) - _features(*state, 0)
        # Computing the variance of the difference retains the cross-covariance.
        advantage, variance = self.fits[step].predict(difference)
        if abs(advantage) > self.kappa * sqrt(variance):
            return int(advantage > 0)
        return preferred
