"""Causal controllers for the paired parameter-sharing experiment."""

from dataclasses import dataclass
from math import log

import numpy as np
from scipy.special import logsumexp

from .models import (KERNELS, PROPOSALS, SEEDS, RolloutMeter, acquisition,
                     fit_models, forecast_bank, initial, log_predictive)
from .simulator import CANDIDATES, FORCED, PREFIX, TIMES, PublicObservation

ARMS = (
    "RRHT-Full", "Flat-BMD-Open", "Tree-FrozenAncestor", "Tree-LockFirst",
    "Tree-ClutterBayes", "Tree-GeistConserved", "GBOED-FixedLibrary",
)
Key = tuple[str, str]


class EvidenceLedger:
    """One account per canonical (kernel, sharing) pair, including retired laws.

    At birth use the historical Laplace evidence ratio of newborns to the
    existing pool. Split that much mass off the *whole* pool, preserving all
    existing posterior odds. Subsequent updates use prequential scores only.
    Each possible canonical pair has a fixed share of the reference measure.
    """

    def __init__(self, geist=False):
        self.geist = geist
        self.base_measure = {(k, s): 1 / (2 * len(KERNELS)) for k in KERNELS
                             for s in ("pooled", "split_q")}
        self.log_mass = {}
        self.cumulative = {}

    def admit(self, laws):
        new = [k for k in laws if k not in self.log_mass]
        if not new:
            return "duplicate"
        evidence = {k: laws[k].log_marginal + log(self.base_measure[k]) for k in laws}
        old = [k for k in laws if k in self.log_mass]
        # A lock can leave a dormant root. Allocate births only against the
        # still-eligible branch's share of the old ledger.
        anchor = (logsumexp([evidence[k] for k in old])
                  - logsumexp([self.log_mass[k] for k in old])) if old else 0.
        for k in new:
            self.log_mass[k] = evidence[k] - anchor
            self.cumulative[k] = 0.
        self._normalize()
        return "ok"

    def _normalize(self):
        z = logsumexp(list(self.log_mass.values()))
        for key in self.log_mass:
            self.log_mass[key] -= z

    def update(self, scores):
        for key, score in scores.items():
            self.cumulative[key] += score
            previous = self.log_mass[key]
            if self.geist:
                # KL to the previous posterior and to a conserved reference.
                # lambda_prior = 0, lambda_kl = 2, tau = 0.2.
                previous = (score + 2 * previous + 0.2 * log(self.base_measure[key])) / 2.2
            else:
                previous += score
            self.log_mass[key] = previous
        self._normalize()

    def weights(self, keys=None):
        keys = sorted(self.log_mass if keys is None else keys)
        a = np.array([self.log_mass[k] for k in keys])
        w = np.exp(np.maximum(a - a.max(), -700.))
        return dict(zip(keys, w / w.sum()))


@dataclass
class EditGate:
    t: int
    incumbent: Key
    challenger: Key
    gain: float = 0.


class Controller:
    """All arms share the fit engine, acquisition, measurement and data boundary."""

    def __init__(self, arm, start, sigma_obs, rng):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm, self.sigma, self.rng = arm, sigma_obs, rng
        self.sharing = {"split": "split_q", "pooled": "pooled"}[start]
        self.flat = arm == "Flat-BMD-Open"
        self.fixed = arm == "GBOED-FixedLibrary"
        self.clutter = arm == "Tree-ClutterBayes"
        self.locked = self.fixed or arm == "Tree-FrozenAncestor"
        self.meter = RolloutMeter()
        self.ledger = EvidenceLedger(arm == "Tree-GeistConserved")
        self.history = []
        self.laws = {(k, self.sharing): initial(k, self.sharing) for k in SEEDS}
        self.active = set(self.laws)
        self.ledger.admit(self.laws)
        self.pending_gate = self._prediction = None
        self.gate_events = []
        self.edits_accepted = self.pool_events = self.fit_failures = 0
        self._bank = forecast_bank(self.laws.values(), PREFIX, self.meter)

    def posterior(self):
        """Compile the live tree conditional on its accepted root, or the flat pool."""
        return tuple((self.laws[k], w) for k, w in self.ledger.weights(self.active).items())

    def choose(self, query_idx):
        if query_idx != len(self.history):
            raise RuntimeError("Design decisions must be made in sequence")
        scores = acquisition(self.posterior(), CANDIDATES, self.sigma, self.rng,
                             self.meter, clutter=self.clutter)
        return CANDIDATES[int(scores.argmax())]

    def predict(self, design, query_idx, t_start=0.):
        if query_idx != len(self.history) or self._prediction is not None:
            raise RuntimeError("Expected one prediction per query in sequence")
        if t_start or design not in self._bank:
            bank = forecast_bank(self.laws.values(), (design,), self.meter, t_start)
        else:
            bank = self._bank
        self._prediction = query_idx, design, t_start, bank[design]

    def observe(self, obs: PublicObservation):
        if (self._prediction is None or
                self._prediction[:3] != (obs.query_idx, obs.design, obs.t_start)
                or not np.array_equal(obs.times, TIMES)):
            raise RuntimeError("Observation requires a matching prior prediction")
        scores = {k: log_predictive(f, obs.observed_positions, self.sigma, self.clutter)
                  for k, f in self._prediction[3].items()}
        self._prediction = None
        self.history.append(obs)
        t = len(self.history)
        if self.pending_gate is not None:
            gate = self.pending_gate
            gate.gain += float(scores[gate.challenger] - scores[gate.incumbent])
            if t == gate.t + 2:
                self._resolve(gate)
        self.ledger.update(scores)
        if t in PROPOSALS or t == 20:
            self._checkpoint(t)
        if self.flat:
            # Retire outside the top eight. Continue scoring the archive
            # prequentially so it can revive as soon as the evidence changes.
            self.active = set(sorted(self.laws, key=self.ledger.log_mass.get, reverse=True)[:8])

    def _resolve(self, gate):
        accepted = gate.gain > log(2)
        self.gate_events.append({**vars(gate), "accepted": accepted})
        self.pending_gate = None
        if accepted:
            kernel, sharing = gate.challenger
            self.pool_events += int(self.sharing == "split_q" and sharing == "pooled")
            self.edits_accepted += 1
            self.sharing = sharing
            # Move the admitted descendants together when changing the root.
            # Canonical ledger entries survive either direction of this rewrite.
            self.active = {(k, sharing) for k, _ in self.active} | {(kernel, sharing)}
            if self.arm == "Tree-LockFirst":
                self.locked = True

    def _checkpoint(self, t):
        # Fit both seed sides before the first pooling/re-splitting proposal.
        if t == 4 and not self.locked:
            self.laws = fit_models(self.laws, self.history, self.sigma, {}, self.meter)
        kernels = list(dict.fromkeys(k for k, _ in self.laws))
        if t in PROPOSALS and not self.fixed:
            kernels.extend(PROPOSALS[t])
        roots = (self.sharing,) if self.locked else ("pooled", "split_q")
        keys = [(k, s) for k in kernels for s in roots]
        if t == 20 and not self.flat:
            # No further nomination or design decision can use unadmitted laws.
            keys = sorted(self.active)
        self.laws = fit_models(keys, self.history, self.sigma, self.laws, self.meter,
                               inherit=not self.flat, steps=6 if t <= 12 else 5)
        self.fit_failures += sum(h.fit_status == "fit_failed" for h in self.laws.values())
        self.ledger.admit(self.laws)
        if t == 20:
            return
        if not (self.fixed or self.flat):
            incumbent = max(sorted(self.active), key=self.ledger.log_mass.get)
            # Nominate the strongest retrospective change outside the admitted
            # subtree, including the same kernel with its other sharing rule.
            challenger = max((k for k in self.laws if k not in self.active),
                             key=lambda k: self.laws[k].log_marginal)
            self.pending_gate = EditGate(t, incumbent, challenger)
        menu = CANDIDATES + tuple(FORCED.values())
        self._bank = forecast_bank(self.laws.values(), menu, self.meter)
