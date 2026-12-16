"""Proposal-guided centered ridge regression with uncertainty-gated overrides."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from math import erfc, exp, hypot, isfinite, pi, sqrt
import re

import numpy as np

from .m13_contracts import EvidenceVerdict, PolicyContract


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
    verdict: EvidenceVerdict = EvidenceVerdict.VERIFIED

    def __post_init__(self):
        if not all(type(x) is str and x for x in
                   (self.trial_id, self.instrument_handle, self.control_sig)):
            raise ValueError("Missing transition provenance")
        if (type(self.step) is not int or self.step < 0
                or type(self.calibration_version) is not int or self.calibration_version < 0
                or type(self.quarantined) is not bool):
            raise ValueError("Invalid transition stamp")
        verdict = EvidenceVerdict.REJECTED if self.quarantined else EvidenceVerdict(self.verdict)
        object.__setattr__(self, "verdict", verdict)
        object.__setattr__(self, "quarantined", verdict is EvidenceVerdict.REJECTED)
        if (type(self.action) is not int or self.action not in (0, 1)
                or type(self.previous) is not int
                or self.previous not in ((0, 1) if self.step else (-1,))):
            raise ValueError("Invalid action history")
        values = (self.total, self.prev_reward, self.reward, self.return_to_go)
        if self.z_hat is not None:
            values += (self.z_hat,)
        if any(type(x) not in (float, int) or not isfinite(x) for x in values):
            raise ValueError("Nonfinite transition data")

    @property
    def is_verified(self) -> bool:
        return self.verdict is EvidenceVerdict.VERIFIED


_BASELINE = ("bias", "total", "abs_z", "prev_reward")
_FEATURES = _BASELINE + ("action", "align", "stay", "total_stay", "prev_reward_stay")
_COEFFICIENT = re.compile(r"map_step[0-9]+_(?:" + "|".join(_FEATURES) + ")")


def _features(total, previous, prev_reward, z_hat, action):
    """Raw state baseline followed by a contrast whose sum over actions is zero."""
    z = 0.0 if z_hat is None else z_hat
    sign = 2 * action - 1
    stay = 0 if previous == -1 else sign * (2 * previous - 1)
    return np.array([1, total, abs(z), prev_reward, sign, -sign * z, stay,
                     total * stay, prev_reward * stay], dtype=float)


def _center_reward(features, origin):
    # Translating raw previous reward also shears the penalized stay column.
    # Use the same training origin for the main effect and its interaction.
    centered = np.array(features, dtype=float, copy=True)
    centered[..., 3] -= origin * centered[..., 0]
    centered[..., 8] -= origin * centered[..., 6]
    return centered


def _contrast(previous, z_hat, action):
    if previous != -1:
        return 1 if action == previous else -1
    if not z_hat:
        return 0
    return 1 if (1 - 2 * action) * z_hat > 0 else -1


@dataclass(frozen=True)
class ActionValueFit:
    """Step-local coefficients and inverse-curvature uncertainty in centered units."""

    weights: np.ndarray
    covariance: np.ndarray
    reward_origin: float
    noise_variance: float
    effective_dof: float

    @property
    def theta(self):
        return self.weights[len(_BASELINE):]

    def predict(self, phi):
        """Predict a raw feature vector or linear contrast with its fitted variance."""
        phi = _center_reward(phi, self.reward_origin)
        return float(phi @ self.weights), max(0.0, float(phi @ self.covariance @ phi))

    def predict_contrast(self, total, previous, prev_reward, z_hat):
        """Return Q(1) minus Q(0) and its variance, retaining cross-covariance."""
        state = total, previous, prev_reward, z_hat
        return self.predict(_features(*state, 1) - _features(*state, 0))


def _weighted_ridge(rows, ridge):
    """Project out the unpenalized baseline, then ridge-fit the residual contrast."""
    design = np.array([_features(r.total, r.previous, r.prev_reward, r.z_hat, r.action)
                       for r in rows])
    origin = float(design[:, 3].mean())
    design = _center_reward(design, origin)
    baseline, psi = np.split(design, [len(_BASELINE)], axis=1)
    returns = np.array([r.return_to_go for r in rows], dtype=float)
    level = returns.mean()
    y = returns - level

    # Center nuisance columns before the SVD so constants cannot share the
    # intercept. The cutoff removes roundoff in nearly constant decoded shares.
    offsets = baseline.mean(axis=0)
    offsets[0] = 0
    inverse = np.linalg.pinv(baseline - offsets, rcond=1e-10)
    inverse[0] -= offsets @ inverse
    coupling = inverse @ psi
    x = psi - baseline @ coupling
    target = y - baseline @ (inverse @ y)
    gram = x.T @ x
    identity = np.eye(psi.shape[1])
    precision = gram + ridge * identity
    curvature = np.linalg.solve(precision, identity)
    theta = curvature @ (x.T @ target)
    beta = inverse @ (y - psi @ theta)
    residual = y - baseline @ beta - psi @ theta
    beta[0] += level

    # Trace of the full smoother, including the unpenalized baseline rank.
    dof = float(np.trace(inverse @ baseline) + np.trace(curvature @ gram))
    noise = max(1e-4, float(residual @ residual) / max(1, len(rows) - dof))
    transform = np.vstack((-coupling, identity))
    covariance = transform @ curvature @ transform.T
    covariance[:len(beta), :len(beta)] += inverse @ inverse.T
    return ActionValueFit(np.r_[beta, theta], noise * covariance, origin, noise, dof)


def compute_contrast_evsi(mean: float, sigma_delta: float, noise_variance: float = 0) -> float:
    """Gaussian one-sample approximation to the value of learning an action gap.

    For a noisy observation of the gap, the updated mean has standard deviation
    tau before observing the sample. Integrate the positive part of that mean
    and subtract the best current value. Only differences enter this calculation.
    """
    if (not all(map(isfinite, (mean, sigma_delta, noise_variance)))
            or sigma_delta < 0 or noise_variance < 0):
        raise ValueError("Invalid contrast uncertainty")
    if not sigma_delta:
        return 0.0
    tau = sigma_delta * (sigma_delta / hypot(sigma_delta, sqrt(noise_variance)))
    if not tau:
        return 0.0
    z = abs(mean) / tau
    return max(0.0, tau * exp(-z * z / 2) / sqrt(2 * pi) - abs(mean) * erfc(z / sqrt(2)) / 2)


class EmpiricalPolicyFitter:
    """One contrast budget per evidence pool, independent of calibration revisions.

    Rebuild every step block from the supplied clean pool before each episode.
    The proposal supplies the initial vote. Only parameters named
    map_step{index}_{feature} are fitted. Missing blocks revert to zero
    even if the input contract was itself fitted before a quarantine.
    """

    def __init__(self, *, ridge=0.1, kappa=0.8):
        if not isfinite(ridge) or ridge <= 0 or not isfinite(kappa) or kappa < 0:
            raise ValueError("Invalid ridge penalty or uncertainty threshold")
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
            if not row.is_verified or row.control_sig != policy.environment_family:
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

    def select_action(self, scores: Mapping[str, float], public_view: Mapping,
                      z_hat: float | None, *, allow_probe: bool = True) -> int:
        """Acquire a missing contrast once, then require a resolved advantage."""
        step, previous = public_view["step"], public_view["previous"]
        preferred = int(scores["1"] > scores["0"])
        direction = _contrast(previous, z_hat, preferred)
        rows = self._rows.get(step, ())
        if not direction or not rows:
            return preferred
        observed = {_contrast(r.previous, r.z_hat, r.action) for r in rows} - {0}
        fit = self.fits[step]
        advantage, variance = fit.predict_contrast(
            public_view["total"], previous, public_view["reward"], z_hat,
        )
        if not {-1, 1} <= observed:
            if allow_probe and not self.probe_used and direction in observed:
                # Both terms are in payoff units. A paired contrast has two
                # independent reward errors in this one-sample approximation.
                value = compute_contrast_evsi(advantage, sqrt(variance), 2 * fit.noise_variance)
                opportunity_cost = max(0.0, (2 * preferred - 1) * advantage)
                if value > opportunity_cost:
                    self.probe_used = True
                    return 1 - preferred
            return preferred

        if abs(advantage) > self.kappa * sqrt(variance):
            return int(advantage > 0)
        return preferred
