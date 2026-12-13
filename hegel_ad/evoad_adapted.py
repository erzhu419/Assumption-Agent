"""Closed-loop EvoAD-inspired episodic memory adapted to bicycle2d.

This is not an exact NAVSIM reproduction. Following Yang et al. (arXiv:
2610.23886v1, §§3.2–3.5), keep a scalar champion, retrieve by cosine, and
condition residual refinement on completed feedback. Here the frozen future
encoder is a nominal dynamics forecast, the set feature is mean-centered,
and analytic FiLM modulates scores over the existing discrete action library.
There are no trained BEV weights, extra trajectories, or simulator queries.
"""
from math import isfinite
from typing import NamedTuple

import numpy as np

from .baselines import (
    BASE, MODELS, Controller, Decision, _fallback_action, _forecasts, best, valid_candidates,
)
from .bicycle2d import CONTROL_DT, HORIZON, LANE_WIDTH, MODES
from .contracts import PredictionCommitment, validate_observation_packet
from .detection import route
from .hegel_symbolic import GRID, forecast, measurement
from .shield import certify, score_grid


class NominalReranker(Controller):
    """Shared scoring hook for the two nominal-parent controls.

    Keep Controller's observation audit, feedback and backup lifecycle. Reserve
    a bounded number of nominal forecasts per valid action for refinement and
    the full grid for the executed command. Omit the grid-wide witness diagnostic.
    """

    def __init__(self, calibration, *, shield_regime="s0_fixed"):
        super().__init__(BASE, calibration, shield_regime=shield_regime)

    def refine(self, packet, actions, history, nominal):
        return nominal

    def decide(self, packet):
        if self._pending or self._finished:
            raise ValueError("previous action outstanding or episode already closed")
        if self.corrupted:
            return self._fallback()
        try:
            p = validate_observation_packet(packet)
            actions = valid_candidates(p)
        except ValueError:
            return self._fallback()
        dim = len(self.calibration.scale)
        if (not actions or p.t != self.audit.t or not self.audit.scores
                or (self.trace and p != self.trace[-1].arrived)
                or len(measurement(p, dim=dim)) != dim):
            return self._fallback()

        history = self._history[-2:]
        cert = certify(p, actions, history, shield_regime=self.shield_regime)
        nominal = score_grid(p, actions, MODELS, history)[0]
        values = self.refine(p, actions, history, nominal)
        requested = best(actions, values, actions)
        source = None
        if cert.infeasible_flag:
            action, source = _fallback_action(p, actions, self._last_certified)
            if source == "minimum_risk":
                self._last_certified = None
        else:
            action = best(actions, values, cert.certified_actions)
            self._last_certified = cert, action, p

        path = route(self.audit.scores, self.audit.thresholds,
                     {"nominal": None if source else action})
        predictions = _forecasts(p, action, history, dim, self.calibration.predictor or forecast)
        batch = tuple(PredictionCommitment(p.t + 1, h, y, self.calibration.scale)
                      for h, y in predictions.items())
        self.audit.commit(batch)
        decision = Decision(requested, action, cert, batch, path, False, fallback_source=source)
        self._pending = p, decision
        return decision


class Experience(NamedTuple):
    scene_key: tuple[float, ...]
    action_mode: str
    step_t: int
    realized_score: float
    outcome_summary: tuple[float, float]  # remaining progress rate, shield intervention


def _latent(p, a, predicted):
    x, y, psi, vx, vy, r, delta, accel = predicted[:8]
    return np.array(((x - p.x) / 4., y - p.y, (psi - p.psi) / .05, vx - p.vx,
                     vy / 2., r / .4, delta / .12, accel / 6.,
                     a.accel_mps2 / 6., a.steer_or_lane / .12))


def _key(p, action, latent, center):
    # Two fixed roles, with absent roles padded. Centering against the current
    # candidate set lets the same motion encode different relative advantages.
    ego = np.asarray(p.ego) / (100., 4., .15, 18., 2., .4, .12, 6.)
    neighbors = np.zeros((2, 4))
    for i, role in enumerate(p.neighbors[:2]):
        neighbors[i] = role
    neighbors /= (25., 4., 6., 2.)
    mode = np.asarray([m == action.mode for m in MODES], dtype=float)
    phi = np.concatenate((ego, neighbors.ravel(), mode, latent, latent - center))
    return tuple((phi / np.linalg.norm(phi)).tolist())


class EvoADAdapted(NominalReranker):
    """Each instance owns its memory. Only finish_episode can install feedback."""

    def __init__(self, calibration, *, shield_regime="s0_fixed", top_k=5, sim_thresh=.8):
        if type(top_k) is not int or top_k < 1 or not 0. <= sim_thresh <= 1.:
            raise ValueError("invalid cosine retrieval parameters")
        self.top_k, self.sim_thresh = top_k, sim_thresh
        super().__init__(calibration, shield_regime=shield_regime)
        self.method = "EvoAD-Adapted"
        self.reset_memory()

    def begin_episode(self):
        super().begin_episode()
        self._centers = []
        self.retrieval_ticks = self.refined_ticks = 0

    def reset_memory(self):
        self._episodes = {}
        self._attempts = {}
        self.memory = ()
        self._keys = None
        self.begin_episode()

    def _retrieve(self, keys):
        """Cosine Top-K per candidate, with deterministic ties and a feedback mask."""
        sims = np.clip(np.asarray(keys) @ self._keys.T, -1., 1.)
        indices = np.argsort(-sims, axis=1, kind="stable")[:, :self.top_k]
        for row, hits in zip(sims, indices, strict=True):
            yield [(float(row[j]), self.memory[j]) for j in hits if row[j] >= self.sim_thresh]

    @staticmethod
    def _par(action, value, hits):
        # FiLM gain and bias depend on completed utility, subsequent loss of
        # speed and interventions. Reward successful matching maneuvers. If the
        # precedent stalled, favor a coasting alternative to repeating it.
        if not hits:
            return value
        similarity = np.array([sim for sim, _ in hits])
        weights = np.exp(25. * (similarity - 1.))
        weights /= weights.sum()
        gamma = beta = 0.
        for weight, (_, item) in zip(weights, hits, strict=True):
            progress, intervention = item.outcome_summary
            quality = item.realized_score * progress * (1. - .5 * intervention)
            match = float(item.action_mode == action.mode)
            gamma += weight * .08 * quality * match
            beta += weight * (.12 * quality * match
                              + .25 * (1. - quality) * (1. - match) * (action.accel_mps2 == 0.))
        confidence = float(weights @ similarity) ** 4
        return float(value + confidence * (gamma * value + beta))

    def _explore(self, p, actions, refined):
        """Try coherent maneuvers only after an exact, observed reset.

        A short right pass, its left counterpart and a delayed right pass
        target progress lost behind a lead. Release the lane request on
        crossing the divider so hold tracks the new lane center. The score
        bonus scales with the champion's remaining utility deficit.
        """
        start = self.trace[0].packet if self.trace else p
        attempt = self._attempts.get(start, 0)
        if attempt not in (1, 2, 3):
            return
        champion = self._episodes[start][0].realized_score
        direction = 1 if attempt == 2 else -1
        onset = 3 if attempt == 3 else 0
        if p.t < onset + 12:
            target = "hold"
            if p.t >= onset and direction * p.y < LANE_WIDTH / 2:
                target = "left" if direction > 0 else "right"
            for j, action in enumerate(actions):
                if action.mode == target:
                    refined[j] += min(1., 4. * (1. - champion))

    def refine(self, packet, actions, history, nominal):
        latents = [_latent(packet, a, forecast(packet, a, GRID["nominal"], history))
                   for a in actions]
        center = np.mean(latents, axis=0)
        self._centers.append(center)
        if not self.memory:
            return nominal
        keys = [_key(packet, a, z, center) for a, z in zip(actions, latents, strict=True)]
        hits = tuple(self._retrieve(keys))
        self.retrieval_ticks += any(hits)
        refined = [self._par(a, value, matches)
                   for a, value, matches in zip(actions, nominal, hits, strict=True)]
        self._explore(packet, actions, refined)
        # Union over original and refined scores, collapsed by command identity.
        # The final argmax in decide is restricted to certified actions.
        union = tuple(max(old, new) for old, new in zip(nominal, refined, strict=True))
        self.refined_ticks += union != nominal
        return union

    def finish_episode(self, utility, *, terminal=False):
        """Accept the evaluator's terminal scalar once. Ties keep the old episode."""
        n = len(self.trace)
        if (self.corrupted or not n or n > HORIZON or type(utility) not in (int, float)
                or not isfinite(utility) or not 0. <= utility <= 1.
                or (n < HORIZON and (terminal is not True or utility != 0.))):
            raise ValueError("need a completed episode and valid utility")
        super().finish_support(None)
        start = self.trace[0].packet
        self._attempts[start] = self._attempts.get(start, 0) + 1
        if start in self._episodes and utility <= self._episodes[start][0].realized_score:
            return False
        entries = []
        for step, batch, center in zip(self.trace, self.audit.log, self._centers, strict=True):
            p, a = step.packet, step.action
            predicted = next(item.y_hat for item in batch if item.model_id == "nominal")
            key = _key(p, a, _latent(p, a, predicted), center)
            progress = (self.trace[-1].arrived.x - p.x) / (18. * CONTROL_DT * (n - p.t))
            summary = (min(1., max(0., progress)), float(step.arrived.receipts[-1].shield_overrode))
            entries.append(Experience(key, a.mode, p.t, utility, summary))
        self._episodes[start] = tuple(entries)
        self.memory = tuple(item for episode in self._episodes.values() for item in episode)
        self._keys = np.asarray([item.scene_key for item in self.memory])
        return True
