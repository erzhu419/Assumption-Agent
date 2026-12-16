"""Offline coupled M2c hidden faults, announced validity notices and clean controls."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from functools import lru_cache, partial
from hashlib import sha256
from itertools import permutations, product
import json
import math
import os
import sys
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
from scipy.special import betaincinv, stdtr, stdtrit
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT / "src"))

from hegel_machine.cognition.m13_calibration_graph import (
    BipartiteCalibrationGraph, CalibrationCellObservation, Cell, LaplacianExperimentPlanner,
)
from hegel_machine.cognition.m13_contracts import EvidenceVerdict
from hegel_machine.cognition.m13_credit import EconomicEntry
from hegel_machine.cognition.m13_observation_design import (
    AdaptiveChannelReader, MECHANISM_HYPOTHESES, MechanismUncertaintyFilter,
)
from hegel_machine.cognition.m13_transport import M13DependencyBlanket
from m13_family_c_traffic import ArterialBottleneckEnv
from m13_m2_environments import AdditiveCrossedInstrument
import run_m13_m2a_sweeps as m2a


M0, M1, M2, M3, M4 = ABLATIONS = (
    "M0_no_monitor", "M1_diagnose_only", "M2_targeted_invalidate_only",
    "M3_full_wipe", "M4_targeted_repair",
)
EVSI = "G_11_mech_evsi"
LOCAL, LAP = "F_01_inc_local", "F_01_inc_laplacian"
ARMS = ("F_01_bundle", "F_01_scan", "F_01_scan_laplacian", LOCAL, LAP, *ABLATIONS, EVSI)
REPLAY = (M2, M3, M4)
CONTRASTS = ((M4, M0), (M4, M3), (M4, LOCAL), (EVSI, LOCAL), (M4, LAP))
FORKS = ("clean", "unannounced", "announced")
REGIMES = ("abrupt_cal_reversal", "gradual_cal_drift", "hidden_policy_shift")
CONTROL = "clean"
BUDGETS = m2a.BUDGETS
STEM = "m2a_unannounced_fault"
DEFAULT_DIR = PROJECT / Path("docs/evidence/m13_m2a_unannounced_faults")
CUSUM_ALLOWANCE = .5
CUSUM_LIMIT = 3.
SD_FLOOR = .04
REFERENCE_Z = 3.5
ENVELOPE_Z = 3.5
POLICY_ODDS = 300
DRIFT_ROUNDS = 6


@dataclass(frozen=True, slots=True)
class PublicRoundView:
    t: int
    cell: Cell
    schedule_remaining: tuple[Cell, ...]


@dataclass(frozen=True)
class PublicDesign(m2a.Stream):
    schedule_key: str = ""

    @property
    def key(self):
        return self.schedule_key


@dataclass(frozen=True)
class Stream:
    matching: int
    T: int
    sigma: float
    regime: str
    variant: str = "unannounced"
    seed: str | None = None

    @property
    def root_key(self):
        return self.seed or f"unannounced/{self.matching}/{self.T}/{self.sigma}"

    @property
    def key(self):
        return f"{self.root_key}/{self.regime}/{self.variant}"

    @property
    def design(self):
        return PublicDesign(self.matching, self.T, self.sigma, 0., schedule_key=self.root_key)


def streams():
    return [Stream(*s) for s in product(range(6), (24, 48), (.06, .12), REGIMES)]


def clean_streams(prefix="clean_cal", count=300):
    return [Stream(j % 6, 36, (.06, .12)[j // 6 % 2], REGIMES[0], CONTROL, f"{prefix}/{j}")
            for j in range(count)]


@dataclass(frozen=True, slots=True)
class ValidityNotice:
    kind: str
    target: str


class World:
    """Exogenous addresses exclude both treatment and fault type."""

    def __init__(self, spec: Stream):
        if spec.variant not in FORKS or spec.regime not in REGIMES:
            raise ValueError("Unknown world fork")
        self.spec = spec
        root = spec.root_key
        self.cells = spec.design.schedule()
        self.gains = {}
        for i in m2a.INSTRUMENTS:
            rng = Random(m2a.digest(root, "gain", i))
            self.gains[i] = rng.choice((-1, 1)) * round(rng.uniform(.8, 1.6), 4)
        self.install = {f: round(Random(m2a.digest(root, "installation", f)).uniform(-.18, .18), 4)
                        for f in m2a.FAMILIES}
        self.onset = Random(m2a.digest(root, "onset")).randint(spec.T // 3, 2 * spec.T // 3)
        self.kind = "policy" if spec.regime == "hidden_policy_shift" else "calibration"
        population = m2a.FAMILIES if self.kind == "policy" else m2a.INSTRUMENTS
        self.target = Random(m2a.digest(root, "target")).choice(population)
        self.physics_seeds, self.channel_seeds, self.reference_seeds = (
            tuple(m2a.digest(root, t, label) for t in range(spec.T))
            for label in ("physics", "channels", "reference"))
        self.fingerprint = m2a.digest(self.cells, self.gains, self.install, self.onset, self.target,
                                      self.physics_seeds, self.channel_seeds, self.reference_seeds)

    def notice(self, t):
        if self.spec.variant == "announced" and t == self.onset:
            return ValidityNotice(self.kind, self.target)
        return None

    def view(self, t):
        return PublicRoundView(t, self.cells[t], self.cells[t + 1:])

    def affected(self, t, cell):
        return self.spec.variant != CONTROL and t >= self.onset and self.target in cell

    def gain(self, t, instrument):
        g = self.gains[instrument]
        if self.spec.variant == CONTROL or self.target != instrument or t < self.onset:
            return g
        if self.spec.regime == "gradual_cal_drift":
            return g * (1 - 2 * min(1., (t - self.onset + 1) / DRIFT_ROUNDS))
        return -g

    def device(self, t, cell, seed):
        i, f = cell
        return AdditiveCrossedInstrument(self.gain(t, i), installation_offset=self.install[f],
                                         sigma=self.spec.sigma, seed=seed)

    def reference(self, t, cell, pair=0):
        sensor = self.device(t, cell, m2a.digest(self.reference_seeds[t], cell, pair))
        sensor.start_episode(.5)
        return sensor.read_reference

    def episode(self, t):
        """Keep the physical first action and subsequent public-history rollout private."""
        cell = self.cells[t]
        family = cell[1]
        physics, channels = self.physics_seeds[t], self.channel_seeds[t]
        device = self.device(t, cell, channels)
        env = m2a.ENVS[family]
        if env is ArterialBottleneckEnv:
            state = Random(m2a.digest(physics, "initial")).choice(m2a.WITNESS.states)
            device.start_episode(state.q[0] / state.q_scale)
            plant = env(state, seed=physics)
        else:
            plant = env(device, seed=physics)
        used = False

        def rollout(command):
            nonlocal used
            if used:
                raise RuntimeError("Outcome already consumed")
            used = True
            action = 2 - command if self.kind == "policy" and self.affected(t, cell) else command
            if env is ArterialBottleneckEnv:
                return float(plant.step(action + 1)[1])
            continuation = m2a.control(family)[2]
            history, total = (), Fraction(0)
            while True:
                view, reward, done = plant.step(action)
                total += reward
                if done:
                    return float(total)
                history += ((action, view["total"], reward),)
                action = continuation[history]

        return lambda j: device.read_channel(j), rollout


@lru_cache(None)
def return_distribution(family):
    """Exact public return masses and second moments under the M2a continuation."""
    env = m2a.ENVS[family]
    _, q, policy = m2a.control(family)
    masses = {}
    for j, action in np.ndindex(q.shape):
        if env is ArterialBottleneckEnv:
            masses.setdefault(float(q[j, action]), np.zeros_like(q))[j, action] = 1.
            continue
        for shocks in product(env.shocks, repeat=m2a.HORIZON):
            state, a, history, total = env.initial[j], action, (), Fraction(0)
            for k, shock in enumerate(shocks):
                state, reward = env.transition(state, a, shock)
                total += reward
                if k + 1 < m2a.HORIZON:
                    history += ((a, sum(state[:2]), reward),)
                    a = policy[history]
            table = masses.setdefault(float(total), np.zeros_like(q))
            table[j, action] += 1 / len(env.shocks)**m2a.HORIZON
    if not np.allclose(sum(u * p for u, p in masses.items()), q):
        raise AssertionError("Public continuation mismatch")
    return masses, sum(u**2 * p for u, p in masses.items())


@dataclass(frozen=True)
class Forecast:
    mean: float
    sd: float
    alternative: float
    posterior: np.ndarray
    physical_action: int
    masses: dict

    def log_evidence(self, utility):
        """Log likelihood ratio for the other actuator polarity, conditional on paid data."""
        probabilities = self.posterior @ self.masses[utility]
        a = self.physical_action
        return math.log(max(1e-15, probabilities[2 - a])) - math.log(max(1e-15, probabilities[a]))


def forecast(family, polarity, action, posterior):
    masses, second = return_distribution(family)
    q = m2a.control(family)[1]
    a = 2 - action if polarity else action
    mean = float(posterior @ q[:, a])
    sd = math.sqrt(max(0., float(posterior @ second[:, a]) - mean**2))
    return Forecast(mean, sd, float(posterior @ q[:, 2 - a]), posterior, a, masses)


def posterior_for(family, raw, slope, variance, sigma):
    """Reinterpret the already purchased channels without acquiring another observation."""
    support, q, _ = m2a.control(family)
    if not raw or not slope:
        return np.full(len(support), 1 / len(support))
    reader = AdaptiveChannelReader(support, slope, q, sigma=sigma, gain_variance=variance)
    return reader.posterior_after_first(*raw) if len(raw) == 1 else reader.posterior_after_pair(*raw)


def slope_z(obs, old):
    return abs(obs.slope_estimate - old[0]) / math.sqrt(obs.variance + old[1])


def outside_envelope(raw, support, estimate, sigma):
    """Test both the bounded common offset and the discrete complementary contrasts."""
    if not raw:
        return False
    gain, variance = estimate
    for j, y in enumerate(raw):
        levels = [1 - x if j else x for x in support]
        if all(abs(y - gain*x) > 1 + ENVELOPE_Z * math.sqrt(sigma**2 + variance*x*x)
               for x in levels):
            return True
    if len(raw) == 2:
        difference = raw[0] - raw[1]
        return all(abs(difference - gain*z) > ENVELOPE_Z * math.sqrt(2*sigma**2 + variance*z*z)
                   for z in (2*x - 1 for x in support))
    return False


@dataclass(frozen=True)
class Alarm:
    t: int
    cell: Cell
    old: tuple[float, float] | None
    reason: str
    policy_evidence: tuple | None = None
    evsi: float | None = None
    shortfall_evidence: tuple[float, float] = (0., 0.)


class ResidualMonitor:
    """Public one-sided CUSUMs. A reference agreement alone cannot flip a policy."""

    def __init__(self, policy_odds=POLICY_ODDS):
        self.policy_odds = policy_odds
        self.sums = Counter()
        self.evidence = Counter()

    def observe(self, view, prediction, utility, estimate, envelope, raw):
        i, family = view.cell
        z = (prediction.mean - utility) / max(prediction.sd, SD_FLOOR)
        for key in view.cell:
            self.sums[key] = max(0., self.sums[key] + z - CUSUM_ALLOWANCE)
        # Neutral commands give identical likelihoods under both polarities.
        llr = prediction.log_evidence(utility)
        self.evidence[family] = max(0., self.evidence[family] + llr)
        supported = (z > 0 and llr > 0 and prediction.alternative < prediction.mean
                     and self.evidence[family] > math.log(self.policy_odds))
        if envelope or max(self.sums[i], self.sums[family]) > CUSUM_LIMIT or supported:
            cusum = self.sums[i], self.sums[family]
            self.sums[i] = self.sums[family] = 0.
            evidence = (raw, prediction.physical_action, utility) if supported else None
            return Alarm(view.t, view.cell, estimate, "envelope" if envelope else "shortfall", evidence, shortfall_evidence=cusum)
        return None

    @staticmethod
    def persists(alarm, fresh, sigma):
        """Require the observed shortfall to survive re-decoding with the agreeing pair."""
        if not alarm.policy_evidence:
            return False
        raw, a, u = alarm.policy_evidence
        family = alarm.cell[1]
        posterior = posterior_for(family, raw, fresh.slope_estimate, fresh.variance, sigma)
        check = forecast(family, False, a, posterior)
        return u < check.mean and check.alternative < check.mean and check.log_evidence(u) > 0

    def classify(self, alarm, fresh, sigma):
        if alarm.old:
            if slope_z(fresh, alarm.old) > REFERENCE_Z:
                return "calibration"
            if self.persists(alarm, fresh, sigma):
                return "policy"
        return None

    def reset(self, cell, wipe):
        if wipe:
            self.__init__(self.policy_odds)
        else:
            for key in cell:
                self.sums[key] = 0.
            self.evidence[cell[1]] = 0.


class MechanismMonitor(ResidualMonitor):
    """One four-state filter per instrument/family pair, with public evidence only."""

    def __init__(self, price, policy_odds=POLICY_ODDS):
        super().__init__(policy_odds)
        self.price = price
        self.filters = {}
        # Model the independent reference as a binary test. Use the nominal
        # two-sided Gaussian tail and working powers for a changed channel
        # and a less specific structural discrepancy.
        tail = math.erfc(REFERENCE_Z / math.sqrt(2))
        self.outcomes = {m: (1 - p, p) for m, p in
                         zip(MECHANISM_HYPOTHESES, (tail, .8, tail, .1))}

    def condition(self, cell, likelihoods, *, advance):
        belief = self.filters[cell]
        if advance:
            return belief.update(likelihoods)
        # Within-round readings condition on the same latent mechanism.
        updated = MechanismUncertaintyFilter(belief.pi, states=belief.states)
        pi = updated.update(likelihoods)
        updated.transition_matrix = belief.transition_matrix
        self.filters[cell] = updated
        return pi

    def update(self, cell, shortfall, reversal, envelope, cycle, cusum=(0., 0.), *, advance=True):
        if cell not in self.filters:
            prior = (.97, .012, .012, .006)
            transition = .8 * np.eye(4) + .2 * np.array(prior)
            self.filters[cell] = MechanismUncertaintyFilter(
                dict(zip(MECHANISM_HYPOTHESES, prior)), transition)
        # The public CUSUM is the maximized log likelihood ratio for a
        # persistent one-SD shortfall. Mix competing return models in
        # probability space so one unusual return is not counted twice.
        z_llr = min(8., 2 * shortfall - 2)
        sudden = math.exp(z_llr) + math.exp(min(8., reversal))
        instrument, family = (min(8., x) for x in cusum)
        measurement = math.log((sudden + math.exp(instrument)) / 3)
        decision = math.log((sudden + math.exp(family)) / 3)
        # The envelope tests the sensor independently of the return model.
        flag = 6. if envelope or cycle else 0.
        scores = (0., measurement + flag, decision, z_llr + (5. if cycle else flag / 2))
        return self.condition(cell, dict(zip(MECHANISM_HYPOTHESES, scores)), advance=advance)

    @staticmethod
    @lru_cache(None)
    def wrong_command_loss(family):
        q = m2a.control(family)[1]
        return float(np.mean(q.max(axis=1) - q[np.arange(len(q)), 2 - q.argmax(axis=1)]))

    def before_action(self, view, estimate):
        # No realized return yet. A fresh pair can re-decode the paid channels
        # for the current action, including the last visit to this scope.
        self.update(view.cell, 1., 0., True, False)
        alarm = Alarm(view.t, view.cell, estimate, "pre_action_envelope")
        return self.offer(alarm, (view.cell, *view.schedule_remaining))

    def observe(self, view, prediction, utility, estimate, envelope, raw, cycle=None, *,
                envelope_seen=False, spent=False, deferred=False):
        residual = super().observe(view, prediction, utility, estimate, envelope, raw)
        z = (prediction.mean - utility) / max(prediction.sd, SD_FLOOR)
        reversal = prediction.log_evidence(utility)
        if residual and residual.policy_evidence:
            reversal = self.evidence[view.cell[1]]
        self.update(view.cell, z, reversal, envelope, cycle and cycle.cell == view.cell,
                    residual.shortfall_evidence if residual else (0., 0.), advance=not envelope_seen)
        if spent:
            return None
        alarm = cycle or residual or Alarm(view.t, view.cell, estimate, "mechanism")
        if alarm.cell != view.cell:
            # An off-cell calibration has no associated return observation.
            self.update(alarm.cell, 1., 0., False, True)
        # A queued pair is read after action t+1 and first usable at t+2.
        return self.offer(alarm, view.schedule_remaining[1:] if deferred else view.schedule_remaining)

    def offer(self, alarm, remaining):
        if alarm.old is None:
            return None
        i, f = alarm.cell
        pi = self.filters[alarm.cell].pi
        m = math.fsum(self.wrong_command_loss(b) for a, b in remaining if a == i)
        d = self.wrong_command_loss(f) * sum(b == f for _, b in remaining)
        cost = 2 * self.price
        if pi["measurement_change"] * m + pi["decision_change"] * d <= cost:
            return None  # Even perfect information cannot cover its price.
        belief = self.filters[alarm.cell]
        failed = None

        def reference_outcome(mechanism, moments, index):
            # The filter exposes the outcome index through its per-branch state
            # update. This binary test leaves the Gaussian moments unchanged.
            nonlocal failed
            failed = bool(index)
            return moments

        def losses(state):
            # Keep is always feasible. Only failure unlocks recalibration,
            # and only agreement with policy evidence unlocks reversal.
            rows = ((0., m, d), (m, 0., m + d), (d, m + d, 0.), (0., m, d))
            actions = (0,)
            if state is not belief:
                if failed:
                    actions = (0, 1)
                elif alarm.policy_evidence:
                    actions = (0, 2)
            return {key: tuple(row[j] for j in actions) for key, row in zip(MECHANISM_HYPOTHESES, rows)}

        value = belief.diagnostic_evsi(self.outcomes, losses, cost, state_update=reference_outcome)
        return replace(alarm, evsi=value) if value > 0 else None

    def classify(self, alarm, fresh, sigma):
        if alarm.old is None:
            return None
        failed = slope_z(fresh, alarm.old) > REFERENCE_Z
        likelihoods = {k: math.log(row[int(failed)]) for k, row in self.outcomes.items()}
        pi = self.condition(alarm.cell, likelihoods, advance=False)
        if failed and pi["measurement_change"] > .5:
            return "calibration"
        if not failed and pi["decision_change"] > .5 and self.persists(alarm, fresh, sigma):
            return "policy"
        return None

    def reset(self, cell, wipe):
        if wipe:
            self.__init__(self.price, self.policy_odds)
        else:
            super().reset(cell, False)
            self.filters.pop(cell, None)


class FlatTable(BipartiteCalibrationGraph):
    """Nine versioned sufficient statistics. No dependency or policy graph."""

    def __init__(self):
        super().__init__(incremental=True)
        self.live = {}
        self.epochs = dict.fromkeys(m2a.INSTRUMENTS, 1)
        self.scans = 0

    def check(self):
        if self.verification_budget is not None and self.verification_ops >= self.verification_budget:
            raise m2a.Exhausted
        self.verification_ops += 1

    def _verify(self, obs):
        self.check()
        return (obs.verdict is EvidenceVerdict.VERIFIED
                and obs.version == self.epochs[obs.instrument_id])

    def _active(self):
        return self.live

    def add_observation(self, obs):
        if not super().add_observation(obs):
            raise ValueError("Rejected or duplicate measurement")
        self.live[obs.cell] = self._cells[obs.cell]
        return True

    def drift(self, instrument, epoch):
        self.epochs[instrument] = epoch
        for f in m2a.FAMILIES:
            self.live.pop((instrument, f), None)
        self._fit = None


class DeferredBlanket(M13DependencyBlanket):
    """Split the blanket's atomic ancestor cut from metered obligation refresh."""

    def __init__(self, pending):
        super().__init__()
        self.pending = pending

    def quarantine(self, node, previous, *, on_reverify=None):
        # is_eligible walks the ancestors, so cached verdicts fail closed immediately.
        self._revoked.add(node)
        self.pending.append(node)
        return previous


@dataclass(frozen=True)
class ReplayStep:
    alarm: Alarm | None
    request: Alarm | None
    decision: str | None
    proposed: float | bool | None
    pending: Alarm | None


class Controller(m2a.Controller):
    """All calibration versions and policy orientations originate inside the agent."""

    def __init__(self, design, arm, budget, *, policy_odds=POLICY_ODDS):
        if arm not in ARMS:
            raise ValueError(arm)
        graph_arm = arm in ABLATIONS or arm == EVSI
        super().__init__(design, "G_11" if graph_arm else arm, budget)
        self.arm = arm
        self.pending_revocations = deque()
        self.pending_checks = deque()
        self.pending_install = deque()
        if graph_arm:
            self.graph.blanket = DeferredBlanket(self.pending_revocations)
        if arm in (LOCAL, LAP):
            self.graph = FlatTable()
            self.planner = LaplacianExperimentPlanner(self.graph, prior_variance=m2a.PRIOR_VARIANCE)
            self.laplacian = arm == LAP
            self.indexed = False
        self.keyed = self.indexed or self.bundle or arm in (LOCAL, LAP)
        self.monitor = None if arm == M0 else ResidualMonitor(policy_odds)
        if arm == EVSI:
            self.monitor = MechanismMonitor(self.price, policy_odds)
        self.polarity = dict.fromkeys(m2a.FAMILIES, False)
        self.generations = Counter()
        self.pending = None
        self.diagnostics = []
        self.repairs = []
        self.trace = []
        self.rebuild = set()
        self.repair_charges = []
        self.sources = set()

    def signature(self, cell):
        i, f = cell
        return f, self.polarity[f], i if self.bundle else None, self.generations[f]

    def lookup_policy(self, cell):
        signature = self.signature(cell)
        graph = self.graph
        policy = None
        if self.keyed:
            graph.check()
            record = self.index.get(signature)
            if record and record.eligible():
                key = f"policy/{record.policy.built}"
                if not self.indexed or graph.blanket.is_eligible(key, graph.verdicts):
                    policy = record.policy
        else:
            self.work["archive_scans"] += 1
            for record in self.bindings:
                graph.check()
                if record.eligible() and record.policy.signature == signature:
                    policy = record.policy
        return policy or m2a.Policy(signature, len(self.log))

    def install(self, obs: CalibrationCellObservation):
        if self.bundle:
            self.graph.check()
            old = self.local.get(obs.cell)
            if old and old.version == obs.version:
                count = old.n_trials + 1
                obs = replace(obs, n_trials=count,
                              measurement_unit_ids=old.measurement_unit_ids + obs.measurement_unit_ids,
                              slope_estimate=(old.slope_estimate * old.n_trials + obs.slope_estimate) / count)
            self.local[obs.cell] = obs
        else:
            self.graph.add_observation(obs)
        self.sources.add(("calibration", *obs.cell))

    def charge_rebuild(self, key, cost):
        if key in self.rebuild:
            self.rebuild.remove(key)
            self.repair_charges.append(cost)

    def invalidate(self, kind, cell):
        """Cut independent source roots, leaving immutable receipts and work counters intact."""
        i, f = cell
        wipe = self.arm == M3
        instruments = m2a.INSTRUMENTS if wipe else (i,) if kind == "calibration" else ()
        families = m2a.FAMILIES if wipe else (f,) if kind == "policy" else ()
        removed = {k for k in self.sources if (k[0] == "calibration" and k[1] in instruments)
                   or (k[0] == "policy" and k[1] in families)}
        self.sources -= removed
        self.rebuild.update(removed)
        for instrument in instruments:
            # RoundGraph.drift quarantines the old version via M13DependencyBlanket.
            self.graph.drift(instrument, self.graph.epochs[instrument] + 1)
            self.graph._fit = None
            for key in tuple(self.local):
                if key[0] == instrument:
                    del self.local[key]
        for family in families:
            self.generations[family] += 1
            self.polarity[family] = None if kind == "policy" and family == f else False
            for signature in tuple(self.index):
                if signature[0] == family:
                    record = self.index.pop(signature)
                    if self.indexed:
                        self.graph.blanket.quarantine(f"policy/{record.policy.built}", self.graph.verdicts)
        if self.monitor:
            self.monitor.reset(cell, wipe)
        if self.pending and (self.pending.cell[0] in instruments or self.pending.cell[1] in families):
            self.pending = None
            self.work["superseded"] += 1
        return sorted(removed)

    def drain(self, boundary):
        """Advance exactly one charged check at a time, retaining the unfinished head."""
        graph = self.graph
        while self.pending_revocations or self.pending_checks:
            if not self.pending_checks:
                node = self.pending_revocations.popleft()
                self.pending_checks.extend(sorted(graph.blanket.compute_impacted_set({node})))
                continue
            graph.check()
            graph.verdicts[self.pending_checks.popleft()] = False
        while self.pending_install:
            obs, event, version = self.pending_install[0]
            target = event["target"]
            if obs is not None:
                if version != graph.epochs[target]:
                    self.pending_install.popleft()
                    continue
                self.install(obs)
                self.rebuild.discard(("calibration", *obs.cell))
            else:
                if version != self.generations[target]:
                    self.pending_install.popleft()
                    continue
                graph.check()
                self.polarity[target] = event["theta_proposed"]
            event.update(t_installed=boundary, theta_installed=event["theta_proposed"])
            self.pending_install.popleft()

    def diagnose(self, t, alarm, reference, replay=None):
        i, f = alarm.cell
        graph = self.graph
        fresh, _ = self.meter.calibrate(t, alarm.cell, graph.epochs[i], reference, self.sigma)
        self.repair_charges.append(2 * self.price)
        z = slope_z(fresh, alarm.old) if alarm.old else None
        kind = replay.decision if replay else self.monitor.classify(alarm, fresh, self.sigma)
        boundary = t if alarm.reason == "pre_action_envelope" else t + 1
        check = dict(t=t, boundary=boundary, alarm_t=alarm.t, cell=alarm.cell, reason=alarm.reason,
                     old=alarm.old, fresh=(fresh.slope_estimate, fresh.variance),
                     slope_z=z, decision=kind, unit=fresh.measurement_unit_ids[0])
        if self.arm == EVSI:
            check.update(evsi=alarm.evsi, pi=self.monitor.filters[alarm.cell].pi)
        self.diagnostics.append(check)
        if kind is None or self.arm == M1:
            return kind, None
        cal = kind == "calibration"
        before = round(alarm.old[0], 10) if cal else self.polarity[f]
        proposed = replay.proposed if replay else fresh.slope_estimate if cal else not before
        available = sorted(self.sources)
        removed = self.invalidate(kind, alarm.cell)
        event = dict(t_diagnosed=t, t_installed=None, boundary=boundary, kind=kind, cell=alarm.cell,
                     retained=sorted(self.sources),
                     target=i if cal else f, removed=removed, available=available,
                     theta_before=before, theta_proposed=proposed, theta_installed=None)
        self.repairs.append(event)
        if self.arm != M2:
            version = graph.epochs[i] if cal else self.generations[f]
            obs = replace(fresh, version=version) if cal else None
            self.pending_install.append((obs, event, version))
        try:
            self.drain(boundary)
        except m2a.Exhausted:
            self.work["deferred_installs"] += int(self.arm != M2)
        return kind, proposed

    def apply_notice(self, notice, cell):
        # Public validity changes precede planning. No slope observation is gifted.
        if notice.kind == "calibration":
            self.invalidate("calibration", (notice.target, cell[1]))
        else:
            self.invalidate("policy", (cell[0], notice.target))
            self.polarity[notice.target] = True

    def acquire(self, view, policy, failed, get_reference, reserved=False):
        """Check a newly closed cycle before it can contaminate the trusted fit."""
        cell, graph = view.cell, self.graph
        estimate = None
        edge = None
        alarm = None
        try:
            if not failed:
                estimate = self.estimate(cell, policy)
        except m2a.Exhausted:
            failed = True
        if self.pending or reserved:
            return estimate, edge, failed, alarm
        edge, _ = self.plan(view.t, cell, estimate, fallback=failed)
        if edge is None:
            return estimate, edge, failed, alarm
        old = estimate if edge == cell else self.estimate(edge, policy)
        obs, _ = self.meter.calibrate(view.t, edge, graph.epochs[edge[0]],
                                      get_reference(edge), self.sigma)
        self.charge_rebuild(("calibration", *edge), 2 * self.price)
        # The squared independent innovation is a one-degree-of-freedom chi-square test.
        if self.monitor and old and slope_z(obs, old) > REFERENCE_Z:
            return estimate, edge, failed, Alarm(view.t, edge, old, "innovation")
        local = (obs.slope_estimate, obs.variance) if edge == cell else None
        if failed:
            return local, edge, True, None
        try:
            self.install(obs)
            estimate = self.estimate(cell, policy)
            if self.monitor and not self.bundle:
                if graph._cells[edge].is_local_override or not graph.diagnose_cycles().additivity_consistent:
                    alarm = Alarm(view.t, edge, old or (obs.slope_estimate, obs.variance), "cycle")
        except m2a.Exhausted:
            failed, estimate = True, local
        return estimate, edge, failed, alarm

    def run_round(self, view, read_channel, get_reference, rollout, notice=None, replay=None):
        t, cell = view.t, view.cell
        if t != len(self.log) or self.cells[t:] != (cell, *view.schedule_remaining):
            raise ValueError("Unexpected public schedule")
        i, family = cell
        graph, meter = self.graph, self.meter
        start, before = graph.verification_ops, len(meter.trials.receipts)
        graph.verification_budget = None if self.cap is None else start + self.cap
        graph.snapshot = None
        self.bad_cycle = failed = False
        if notice:
            self.apply_notice(notice, cell)
        try:
            self.drain(t)
            policy = self.lookup_policy(cell)
        except m2a.Exhausted:
            failed = True
            policy = m2a.Policy(self.signature(cell), t)
        policy_key = ("policy", family, policy.signature[2])
        passive = self.polarity[family] is None
        if policy.built == t and not passive:
            meter.credit.record(EconomicEntry(f"fit/{t}", str(t), c_probe=m2a.SYNTHESIS, step=t + 1))
            self.work["syntheses"] += 1
            self.charge_rebuild(policy_key, m2a.SYNTHESIS)

        reserved = replay is not None and replay.request is not None
        estimate, edge, failed, cycle = self.acquire(view, policy, failed, get_reference, reserved)
        support, utilities = m2a.control(family)[0], policy.utilities
        posterior = np.full(len(support), 1 / len(support))
        raw = []
        if not passive and estimate and m2a.benefit(cell, self.sigma, estimate[1], self.price, estimate[0]):
            reader = AdaptiveChannelReader(support, round(estimate[0], 10), utilities, sigma=self.sigma,
                                           gain_variance=round(estimate[1], 12), read_cost=self.price)
            result = reader.read(lambda j: meter.read(f"use/{t}", t, cell, graph.epochs[i],
                                                       "channel", read_channel, j))
            raw = [result.raw_0] if result.read_count == 1 else [result.raw_0, result.raw_1]
            posterior = np.asarray(result.posterior)
        envelope = outside_envelope(raw, support, estimate, self.sigma)
        early = None
        envelope_seen = self.arm == EVSI and envelope and edge is None and not self.pending
        if envelope_seen:
            early = self.monitor.before_action(view, estimate)
            envelope = False  # The filter has already consumed this evidence.
            if early:
                kind, proposed = self.diagnose(t, early, get_reference(cell))
                if kind == "calibration":
                    slope, variance = self.diagnostics[-1]["fresh"]
                    posterior = posterior_for(family, raw, slope, variance, self.sigma)
        action = 1 if passive else int(np.argmax(posterior @ utilities))
        prediction = forecast(family, self.polarity[family], action, posterior)
        utility = rollout(action)
        record = m2a.Binding(cell, policy, graph.epochs[i], EvidenceVerdict.VERIFIED, t, action, utility)
        record = replace(record, seal=record.checksum())
        self.bindings.append(record)
        if not passive:
            self.sources.add(policy_key)
        if self.keyed and not passive:
            self.index[policy.signature] = record
        if self.indexed and not passive and policy.built == t:
            key = f"policy/{t}"
            graph.blanket.add_obligation(key, (str(policy.signature),))
            graph.verdicts[key] = record.eligible()
        meter.credit.record(EconomicEntry(f"return/{t}", str(t), utility=utility, step=t + 1))

        if early:
            alarm = request = early
            self.monitor.observe(view, prediction, utility, estimate, False, raw, envelope_seen=True, spent=True)
        else:
            alarm = request = kind = proposed = None
        if replay:
            alarm, request = replay.alarm, replay.request
            self.pending = None
        elif self.monitor and not early:
            deferred = self.pending is not None or edge is not None
            if self.arm == EVSI:
                alarm = self.monitor.observe(view, prediction, utility, estimate, envelope, raw, cycle,
                                             envelope_seen=envelope_seen, deferred=deferred)
            else:
                residual = self.monitor.observe(view, prediction, utility, estimate, envelope, raw)
                alarm = cycle or residual
            request = self.pending if deferred else alarm
            self.pending = alarm if deferred else None
        self.work["alarms"] += int(alarm is not None)
        self.work["diagnostic_evsi_triggers"] += int(alarm is not None and alarm.evsi is not None)
        if request and not early:
            kind, proposed = self.diagnose(t, request, get_reference(request.cell), replay)
        if replay:
            self.work["superseded"] += int(alarm is not None and alarm != request and not replay.pending)
            self.pending = replay.pending
        self.trace.append(ReplayStep(alarm, request, kind, proposed, self.pending))
        new_receipts = meter.trials.receipts[before:]
        reads = len(new_receipts)
        reference_units = [r.trial_id for r in new_receipts if r.protocol_id == "reference"]
        if reference_units and (len(reference_units) != 2 or len(set(reference_units)) != 1):
            raise AssertionError("Expected at most one complete reference pair")
        ops = graph.verification_ops - start
        if reads > 4 or (self.cap is not None and ops > self.cap):
            raise AssertionError("Exceeded round allowance")
        self.work["fail_closed"] += int(failed)
        self.work["N_read"] += reads
        self.work["max_ops"] = max(self.work["max_ops"], ops)
        self.log.append(dict(action=action, U=utility, raw=raw, posterior=posterior, edge=edge,
                             ops=ops, reads=reads, failed=failed, mean=prediction.mean, sd=prediction.sd,
                             alarm=alarm.reason if alarm else None))

    def finish(self):
        ledger, trials = self.meter.credit, self.meter.trials
        payoff = ledger.payoff()
        calls = sum(e.llm_calls for e in ledger.events)
        work = self.work
        cost = work["syntheses"] * m2a.SYNTHESIS + work["N_read"] * self.price
        paid = {e.event_id for e in ledger.events if e.exploratory and e.c_probe == self.price}
        receipts = {r.receipt_id for r in trials.receipts}
        if (calls or paid != receipts or len(paid) != work["N_read"] or len(trials.receipts) != work["N_read"]
                or len(trials.independent_trials) != len(trials.receipts)
                or work["alarms"] != len(self.diagnostics) + work["superseded"] + int(bool(self.pending))
                or not math.isclose(payoff.C, cost, abs_tol=1e-12)
                or self.graph.verification_ops != sum(r["ops"] for r in self.log)):
            raise AssertionError("Economic, receipt or verification mismatch")
        return dict(U=payoff.U, C=payoff.C, G=payoff.G, llm_calls=calls,
                    verification_ops=self.graph.verification_ops, matrix_rebuilds=self.planner.matrix_rebuilds,
                    archive_scans=self.graph.scans + work["archive_scans"], fail_closed=work["fail_closed"],
                    max_ops=work["max_ops"], N_read=work["N_read"], syntheses=work["syntheses"],
                    alarms=work["alarms"], diagnostic_pairs=len(self.diagnostics),
                    diagnostic_evsi_triggers=work["diagnostic_evsi_triggers"],
                    lost_receipts=len(paid - receipts),
                    deferred_installs=work["deferred_installs"], superseded=work["superseded"],
                    pending_alarms=int(bool(self.pending)),
                    budget_violations=sum(r["reads"] > 4 or (self.cap is not None and r["ops"] > self.cap)
                                          for r in self.log),
                    repair_cost=math.fsum(self.repair_charges), repairs=self.repairs)


def execute(world, agent, replay=None):
    for t in range(len(world.cells)):
        channel, rollout = world.episode(t)
        agent.run_round(world.view(t), channel, lambda cell: world.reference(t, cell), rollout,
                        world.notice(t), replay[t] if replay else None)
    return agent


def stale_regret(world, t, decision):
    """Offline Bayes regret at the same information budget, correcting only the faulty axis."""
    i, family = world.cells[t]
    q = m2a.control(family)[1]
    if world.kind == "policy":
        q = q[:, ::-1]
        posterior = decision["posterior"]
    else:
        slope = world.gain(t, i) + world.install[family]
        posterior = posterior_for(family, decision["raw"], slope, 0., world.spec.sigma)
    scores = posterior @ q
    return float(scores.max() - scores[decision["action"]])


def valid_install(world, event):
    """Check the installed parameter at its first decision boundary (last t at censoring)."""
    theta = event["theta_installed"]
    if (theta is None or event["t_installed"] is None or world.spec.variant == CONTROL
            or event["t_diagnosed"] < world.onset
            or (event["kind"], event["target"]) != (world.kind, world.target)):
        return False
    if event["kind"] == "policy":
        return theta is True
    t = min(event["t_installed"], world.spec.T - 1)
    i, f = event["cell"]
    true_slope = world.gain(t, i) + world.install[f]
    return bool(theta * true_slope > 0 and abs(theta - true_slope) <= 3 * math.sqrt(2) * world.spec.sigma)


def score(world, agent):
    """Match the public diagnosis, installation and retained sources to truth offline."""
    result = agent.finish()
    clean = world.spec.variant == CONTROL
    onset, horizon = world.onset, world.spec.T
    scope = (world.kind, world.target)
    diagnoses = [d for d in agent.diagnostics if d["decision"]]
    correct = [d for d in diagnoses if not clean and d["t"] >= onset
               and d["decision"] == world.kind and world.target in d["cell"]]
    boundary = correct[0]["boundary"] if correct else None
    lag = boundary - onset if correct else None
    affected = [t for t, c in enumerate(world.cells) if world.affected(t, c)]
    exposed = [t for t in affected if t < (boundary or horizon)]
    regrets = {t: stale_regret(world, t, agent.log[t]) for t in affected}
    invalidated = collateral = available = retained = 0
    installations = []
    for event in agent.repairs:
        active = not clean and event["t_diagnosed"] >= onset
        unaffected = {key for key in event["available"] if not active or key[:2] != scope}
        available += len(unaffected)
        retained += len(unaffected.intersection(event["retained"]))
        invalidated += len(event["removed"])
        collateral += sum(not active or key[:2] != scope for key in event["removed"])
        if (active and (event["kind"], event["target"]) == scope
                and event["t_installed"] is not None):
            installations.append(event)
    valid = [valid_install(world, e) for e in installations]
    installed = next((e["t_installed"] for e, ok in zip(installations, valid) if ok), None)
    recovery = agent.log[installed:] if installed is not None else []
    # A second correct update during a continuing drift is not a spurious recurrence.
    def direction(event):
        return event["theta_installed"] > 0

    recurrence = any(not valid[k] and direction(e) != direction(installations[k - 1])
                     for k, e in enumerate(installations) if k)
    n_installed = sum(e["t_installed"] is not None for e in agent.repairs)
    result.update(
        detections=int(bool(correct)), time_to_detect_fault=lag,
        restricted_mean_detection_time=None if clean else lag if correct else horizon - onset,
        diagnoses=len(diagnoses), correct_diagnoses=len(correct),
        installations=n_installed, valid_installations=sum(valid),
        successful_installations=int(bool(valid and valid[-1])), recurrences=int(recurrence),
        affected_visits=len(affected), downstream_affected_before_detect=len(exposed),
        pre_detection_stale_regret=math.fsum(regrets[t] for t in exposed),
        full_window_stale_regret=math.fsum(regrets.values()),
        post_repair_recovery_utility=math.fsum(r["U"] for r in recovery),
        recovery_rounds=len(recovery), invalidations=invalidated, collateral_invalidations=collateral,
        unaffected_available=available, unaffected_retained=retained,
        unaffected_capability_retention=retained / available if available else 1.,
        collateral_invalidation_rate=collateral / invalidated if invalidated else 0.,
        incorrect_repairs=n_installed - sum(valid), diagnostics=agent.diagnostics,
    )
    return result


def run_stream(spec, budget, arms=ARMS, *, matched=False, policy_odds=POLICY_ODDS):
    world = World(spec)
    results = {}
    for arm in arms:
        agent = execute(world, Controller(spec.design, arm, budget, policy_odds=policy_odds))
        results[arm] = score(world, agent)
        if arm == M4:
            trace = agent.trace
    if budget == "generous" and M4 in results:
        for arm in (LAP, "F_01_scan_laplacian"):
            if arm in results:
                for metric in ("U", "C", "G", "repairs"):
                    if results[M4][metric] != results[arm][metric]:
                        raise AssertionError(f"Generous parity failed for {spec.key}, {arm}, {metric}")
    row = dict(**asdict(spec), budget=budget, root=spec.root_key, world=world.fingerprint,
               onset=world.onset, target=world.target, kind=world.kind, arms=results)
    if matched:
        replay = {}
        for arm in REPLAY:
            agent = execute(world, Controller(spec.design, arm, budget, policy_odds=policy_odds), trace)
            replay[arm] = score(world, agent)
            if agent.trace != trace or agent.diagnostics != results[M4]["diagnostics"]:
                raise AssertionError(f"Unmatched diagnostic replay for {spec.key}, {arm}")
        if replay[M4] != results[M4]:
            raise AssertionError("M4 self-replay changed outcomes")
        row["replay"] = replay
        row["alarm_times"] = [t for t, step in enumerate(trace) if step.alarm]
    return row


BOOTSTRAP_DRAWS = 4096
BOOTSTRAP_SEED = 0x4D3243
SAFETY = ("llm_calls", "budget_violations", "lost_receipts")


@lru_cache(None)
def resamples(n):
    return np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(BOOTSTRAP_DRAWS, n))


def paired(rows, deltas):
    """Average within each root before inference. All roots have the same regime count."""
    clusters = {}
    for row, delta in zip(rows, deltas, strict=True):
        clusters.setdefault(row["root"], []).append(delta)
    x = np.array([math.fsum(v) / len(v) for v in clusters.values()])
    n = len(x)
    mean = math.fsum(x) / n
    se = float(x.std(ddof=1)) / math.sqrt(n) if n > 1 and np.ptp(x) else 0.
    width = float(stdtrit(n - 1, .975)) * se if se else 0.
    wins, losses = sum(d > 1e-12 for d in deltas), sum(d < -1e-12 for d in deltas)
    w, l = int(sum(x > 1e-12)), int(sum(x < -1e-12))
    return dict(mean=mean, total=math.fsum(deltas), roots=n, wins=wins, losses=losses,
                ties=len(rows) - wins - losses, root_wins=w, root_losses=l,
                t_ci95=[mean - width, mean + width],
                bootstrap_ci95=np.quantile(x[resamples(n)].mean(axis=1), [.025, .975]).tolist(),
                t_p_one=float(stdtr(n - 1, -mean / se)) if se else None,
                sign_p_one=float(binomtest(w, w + l, alternative="greater").pvalue) if w + l else 1.)


def upper95(k, n):
    return 1. if k == n else float(betaincinv(k + 1, n - k, .95))


def summarize(rows, *, source="arms"):
    n = len(rows)
    rounds = sum(r["T"] for r in rows)
    controls = rows[0]["variant"] == CONTROL
    totals = {}
    for arm in rows[0][source]:
        entries = [r[source][arm] for r in rows]
        a = totals[arm] = {k: sum(r[k] for r in entries) for k in (
            "detections", "diagnoses", "correct_diagnoses", "successful_installations",
            "installations", "valid_installations", "recurrences", "affected_visits",
            "downstream_affected_before_detect", "recovery_rounds", "invalidations",
            "collateral_invalidations", "unaffected_available", "unaffected_retained",
            "incorrect_repairs", "verification_ops", "matrix_rebuilds", "fail_closed",
            "archive_scans", "N_read", "syntheses", "alarms", "diagnostic_pairs",
            "diagnostic_evsi_triggers", "deferred_installs", "superseded", "pending_alarms", *SAFETY)}
        for k in ("U", "C", "G", "full_window_stale_regret", "pre_detection_stale_regret",
                  "repair_cost", "post_repair_recovery_utility"):
            a[k] = math.fsum(r[k] for r in entries)
        a["macro"] = {k: math.fsum(r[source][arm][k] / r["T"] for r in rows) / n for k in "UCG"}
        a["max_ops"] = max(r["max_ops"] for r in entries)
        a["repairs"] = sum(len(r["repairs"]) for r in entries)
        a["collateral_invalidation_rate"] = a["collateral_invalidations"] / max(a["invalidations"], 1)
        a["unaffected_capability_retention"] = (a["unaffected_retained"] / a["unaffected_available"]
                                                if a["unaffected_available"] else 1.)
        if controls:
            alarms = sum(r["alarms"] > 0 for r in entries)
            repairs = sum(r["installations"] > 0 for r in entries)
            a.update(false_alarm_streams=alarms, false_repair_streams=repairs,
                     stream_false_alarm_rate=alarms / n, round_false_alarm_rate=a["alarms"] / rounds,
                     stream_false_repair_rate=repairs / n,
                     round_false_repair_rate=a["installations"] / rounds,
                     false_repair_upper95=upper95(repairs, n))
        else:
            lags = [r["time_to_detect_fault"] for r in entries if r["detections"]]
            a.update(detection_rate=len(lags) / n,
                     conditional_detection_lag=sum(lags) / len(lags) if lags else None,
                     restricted_mean_detection_time=sum(r["restricted_mean_detection_time"]
                                                        for r in entries) / n,
                     attribution_accuracy=a["correct_diagnoses"] / a["diagnoses"] if a["diagnoses"] else None,
                     successful_installation_rate=a["successful_installations"] / n,
                     installation_accuracy=(a["valid_installations"] / a["installations"]
                                            if a["installations"] else None),
                     recurrence_rate=a["recurrences"] / len(lags) if lags else None)
    return dict(streams=n, opportunities=rounds, arms=totals)


def coupled_effects(hidden, clean, announced):
    def effect(values):
        return dict(G=paired(hidden, values),
                    G_per_round=paired(hidden, [x / r["T"] for r, x in zip(hidden, values)]))

    did = {}
    for a, b in CONTRASTS:
        def gap(r):
            return r["arms"][a]["G"] - r["arms"][b]["G"]
        did[f"{a} - {b}"] = effect([gap(r) - gap(clean[r["root"], r["regime"]]) for r in hidden])
    cost = {arm: effect([announced[r["root"], r["regime"]]["arms"][arm]["G"]
                         - r["arms"][arm]["G"] for r in hidden]) for arm in ARMS}
    return dict(fault_did=did, cost_of_hiddenness=cost)


def paired_rows(hidden, clean, announced):
    """Keep all three payoffs and the M4 trace without duplicating round journals."""
    for r in hidden:
        key = r["root"], r["regime"]
        c, a = clean[key], announced[key]
        if not c["world"] == r["world"] == a["world"]:
            raise AssertionError("Uncoupled treatment")
        arms = {}
        for name, values in r["arms"].items():
            arms[name] = dict(G=values["G"], clean_G=c["arms"][name]["G"],
                              announced_G=a["arms"][name]["G"],
                              lag=values["time_to_detect_fault"], max_ops=values["max_ops"],
                              success=values["successful_installations"],
                              stale_regret=values["full_window_stale_regret"])
        yield dict(root=r["root"], T=r["T"], regime=r["regime"], world=r["world"], onset=r["onset"],
                   target=r["target"], arms=arms,
                   replay_G={k: v["G"] for k, v in r["replay"].items()},
                   alarm_times=r["alarm_times"],
                   diagnoses=[[d["alarm_t"], d["t"], d["cell"], d["decision"]]
                              for d in r["arms"][M4]["diagnostics"]],
                   evsi_checks=[dict(t=d["t"], cell=d["cell"], value=d["evsi"], pi=d["pi"],
                                     decision=d["decision"], reason=d["reason"])
                                for d in r["arms"][EVSI]["diagnostics"]],
                   repairs={name: [{k: v for k, v in e.items() if k not in ("available", "retained")}
                                   for e in r["arms"][name]["repairs"]] for name in ARMS})


def evaluate(job):
    spec, budget = job
    return run_stream(spec, budget, (M4, EVSI) if spec.seed else ARMS,
                      matched=spec.variant == "unannounced")


WORKERS = min(24, os.cpu_count() or 1)


def calibrate_monitor_thresholds(map_fn=map):
    """Replay the two policy thresholds on balanced, development-only clean roots."""
    specs = clean_streams("clean_dev", 60)
    arms = (M4, EVSI)
    limit = .02
    candidates = []
    for odds in (100, 300):
        run = partial(run_stream, budget="restricted", arms=arms, policy_odds=odds)
        rows = list(map_fn(run, specs))
        worlds = [r["world"] for r in rows]
        if len(set(worlds)) != len(specs):
            raise AssertionError("Duplicated development world")
        outcomes = {}
        for arm in arms:
            repaired = [r["seed"] for r in rows if r["arms"][arm]["installations"]]
            outcomes[arm] = dict(false_repair_worlds=repaired, false_repair_streams=len(repaired),
                                 stream_false_repair_rate=len(repaired) / len(specs))
        candidates.append(dict(policy_odds=odds, arms=outcomes))
    selected = min(c["policy_odds"] for c in candidates
                   if all(a["stream_false_repair_rate"] <= limit for a in c["arms"].values()))
    return dict(seed_pattern="clean_dev/0..59", streams=len(specs), budget="restricted", T=36,
                per_matching_noise=5, worlds_sha256=m2a.digest(worlds), candidates=candidates,
                selection_rule="Lowest odds with stream false-repair rate at or below the limit for both arms",
                limit=limit, selected_policy_odds=selected)


def run_benchmark(workers=WORKERS):
    specs = streams()
    controls = [replace(s, variant=CONTROL) for s in specs]
    announced = [replace(s, variant="announced") for s in specs]
    jobs = list(product(specs + announced + controls, BUDGETS))
    jobs.extend((spec, "restricted") for spec in clean_streams())
    with threadpool_limits(limits=1):
        for family in m2a.FAMILIES:
            return_distribution(family)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            development = calibrate_monitor_thresholds(pool.map)
            if development["selected_policy_odds"] != POLICY_ODDS:
                raise AssertionError("Clean development selection differs from the frozen policy odds")
            results = list(pool.map(evaluate, jobs))
    stress = [r for r in results if r["seed"]]
    if len({r["world"] for r in stress}) != 300:
        raise AssertionError("Duplicated stress world")
    calibration = summarize(stress)
    calibration["false_repair_worlds"] = {
        arm: [r["seed"] for r in stress if r["arms"][arm]["installations"]] for arm in (M4, EVSI)}
    calibration.update(seed_pattern="clean_cal/0..299", budget="restricted", T=36,
                       per_matching_noise=25, worlds_sha256=m2a.digest([r["world"] for r in stress]))
    safety = {k: sum(a[k] for r in results for field in ("arms", "replay")
                     for a in r.get(field, {}).values()) for k in SAFETY}
    data = dict(arms=ARMS, matchings=tuple(permutations(m2a.FAMILIES)), regimes=REGIMES,
                detector=dict(allowance=CUSUM_ALLOWANCE, limit=CUSUM_LIMIT, sd_floor=SD_FLOOR,
                              envelope_z=ENVELOPE_Z, reference_z=REFERENCE_Z, policy_odds=POLICY_ODDS,
                              hypotheses=MECHANISM_HYPOTHESES),
                safety=safety, primary={}, announced={}, controls={}, matched_replay={},
                paired_streams={}, clean_development=development, clean_calibration=calibration)
    for budget in BUDGETS:
        rows = [r for r in results if not r["seed"] and r["budget"] == budget]
        hidden = [r for r in rows if r["variant"] == "unannounced"]
        clean = {(r["root"], r["regime"]): r for r in rows if r["variant"] == CONTROL}
        distinct = {}
        for (root, _), row in clean.items():
            if distinct.setdefault(root, row)["arms"] != row["arms"]:
                raise AssertionError("Latent fault type changed a clean run")
        public = {(r["root"], r["regime"]): r for r in rows if r["variant"] == "announced"}
        data["paired_streams"][budget] = list(paired_rows(hidden, clean, public))
        data["controls"][budget] = summarize(list(distinct.values()))
        data["announced"][budget] = summarize(list(public.values()))
        replay = data["matched_replay"][budget] = summarize(hidden, source="replay")
        replay["paired"] = {arm: paired(hidden, [r["replay"][M4]["G"] - r["replay"][arm]["G"]
                                                for r in hidden]) for arm in (M2, M3)}
        primary = data["primary"][budget] = summarize(hidden)
        primary.update(coupled_effects(hidden, clean, public))
        primary["paired"] = {
            arm: {k: paired(hidden, [(r["arms"][M4][k] - r["arms"][arm][k]) / r["T"]
                                    for r in hidden]) for k in "UCG"}
            for arm in ARMS if arm != M4}
        primary["by_regime"] = {}
        for regime in REGIMES:
            subset = [r for r in hidden if r["regime"] == regime]
            part = primary["by_regime"][regime] = summarize(subset)
            part.update(coupled_effects(subset, clean, public))
    return data


def serialize(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"


def report(data):
    lines = ["# M2c paired hidden faults", "",
             "Each budget covers 72 unannounced faults, 72 announced counterparts and 24 distinct "
             "clean controls. The three regimes share each of 24 roots. M4 is G_11. "
             "G is realized utility U minus paid cost C. Higher G is better."]

    def row(*cells):
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")

    def table(title, *columns):
        lines.extend(["", f"### {title}", ""])
        row(*columns)
        row(*(["---"] * len(columns)))

    def fmt(x):
        return "—" if x is None else f"{x:.5f}"

    def pct(x):
        return "—" if x is None else f"{x:.2%}"

    def interval(pair):
        return f"[{fmt(pair[0])}, {fmt(pair[1])}]"

    def contrast(label, e):
        row(label, fmt(e["mean"]), interval(e["t_ci95"]), interval(e["bootstrap_ci95"]),
            f'{e["wins"]}/{e["ties"]}/{e["losses"]}', f'{e["sign_p_one"]:.5g}')

    def clean_table(title, group):
        table(title, "Arm", "Alarm rounds", "Alarm/round", "Streams flagged", "Alarm/stream",
              "Repair rounds", "Repair/round", "Streams repaired", "Repair/stream", "95% upper")
        for arm, a in group["arms"].items():
            row(arm, a["alarms"], pct(a["round_false_alarm_rate"]), a["false_alarm_streams"],
                pct(a["stream_false_alarm_rate"]), a["installations"], pct(a["round_false_repair_rate"]),
                a["false_repair_streams"], pct(a["stream_false_repair_rate"]), pct(a["false_repair_upper95"]))

    dev = data["clean_development"]
    lines.extend(["", "## Clean development", "",
                  f"This replay selects POLICY_ODDS = {dev['selected_policy_odds']} on "
                  f"{dev['streams']} separate roots ({dev['seed_pattern']}). Each has {dev['T']} "
                  f"rounds under {dev['budget']} verification, with {dev['per_matching_noise']} "
                  "roots per matching and noise level. We take the lowest candidate for which "
                  f"both arms install a false repair on at most {pct(dev['limit'])} of streams. "
                  "All other thresholds stay fixed. The replay runs before evaluation and does "
                  "not establish how the threshold was chosen in earlier runs."])
    table("Development false repairs", "Policy odds", "Arm", "Streams repaired", "Repair/stream")
    for candidate in dev["candidates"]:
        for arm, a in candidate["arms"].items():
            row(candidate["policy_odds"], arm, f'{a["false_repair_streams"]}/{dev["streams"]}',
                pct(a["stream_false_repair_rate"]))

    lines.extend(["", "## Clean calibration", "",
                  "The stress run uses independent counter roots clean_cal/0 through clean_cal/299, "
                  "36 rounds each, restricted verification, and 25 roots per matching and noise level. "
                  "All 10,800 rounds enter the round rates. Each stream counts once for the stream "
                  "rates even when a repair recurs. The upper limit is the exact one-sided 95% "
                  "Clopper–Pearson bound on the probability of at least one false installation."])
    clean_table("300 fresh clean streams", data["clean_calibration"])

    effect_columns = ("Mean ΔG", "95% t CI", "95% bootstrap CI", "W/T/L", "One-sided sign p")
    for budget, group in data["primary"].items():
        lines.extend(["", f"## {budget.capitalize()} verification"])
        table("Payoff and work over hidden faults", "Arm", "U", "C", "G", "Mean G/T",
              "Reads", "Verification ops", "Max/round", "Matrix rebuilds", "Failed closed", "Deferred")
        for arm, a in group["arms"].items():
            row(arm, *(fmt(a[k]) for k in "UCG"), fmt(a["macro"]["G"]), a["N_read"],
                a["verification_ops"], a["max_ops"], a["matrix_rebuilds"], a["fail_closed"],
                a["deferred_installs"])

        table("Detection", "Arm", "Alarms", "EVSI triggers", "Pairs", "Detected", "Rate",
              "Conditional lag", "Restricted mean time", "Correct diagnoses", "Attribution")
        for arm, a in group["arms"].items():
            row(arm, a["alarms"], a["diagnostic_evsi_triggers"], a["diagnostic_pairs"],
                f'{a["detections"]}/72', pct(a["detection_rate"]), fmt(a["conditional_detection_lag"]),
                fmt(a["restricted_mean_detection_time"]), f'{a["correct_diagnoses"]}/{a["diagnoses"]}',
                pct(a["attribution_accuracy"]))

        table("Recovery", "Arm", "Successful streams", "Valid installs", "Recurrence", "Regret before",
              "Full regret", "Retention", "Collateral", "Repair spend", "Recovery U", "Recovery rounds")
        for arm, a in group["arms"].items():
            row(arm, pct(a["successful_installation_rate"]),
                f'{a["valid_installations"]}/{a["installations"]}', pct(a["recurrence_rate"]),
                fmt(a["pre_detection_stale_regret"]), fmt(a["full_window_stale_regret"]),
                pct(a["unaffected_capability_retention"]), pct(a["collateral_invalidation_rate"]),
                fmt(a["repair_cost"]), fmt(a["post_repair_recovery_utility"]), a["recovery_rounds"])

        table("Fault-specific difference in differences", "Arm A − arm B", *effect_columns)
        for name, effects in group["fault_did"].items():
            contrast(name, effects["G"])
        table("Cost of hiddenness, announced minus hidden", "Arm", *effect_columns)
        for arm, effects in group["cost_of_hiddenness"].items():
            contrast(arm, effects["G"])

        replay = data["matched_replay"][budget]
        table("Replay of M4 alarm and diagnosis times", "Arm", "Alarms", "Pairs", "Detected",
              "G", "M4 − arm per stream", "Full regret", "Retention", "Collateral")
        for arm, a in replay["arms"].items():
            row(arm, a["alarms"], a["diagnostic_pairs"], a["detections"], fmt(a["G"]),
                fmt(replay["paired"][arm]["mean"] if arm != M4 else 0.), fmt(a["full_window_stale_regret"]),
                pct(a["unaffected_capability_retention"]), pct(a["collateral_invalidation_rate"]))

        table("Hidden faults by regime", "Regime", "Arm", "G", "EVSI triggers", "Detected",
              "Lag", "Restricted mean time", "Attribution", "Successful streams", "Full regret")
        for regime, part in group["by_regime"].items():
            for arm, a in part["arms"].items():
                row(regime, arm, fmt(a["G"]), a["diagnostic_evsi_triggers"], f'{a["detections"]}/24',
                    fmt(a["conditional_detection_lag"]), fmt(a["restricted_mean_detection_time"]),
                    pct(a["attribution_accuracy"]), pct(a["successful_installation_rate"]),
                    fmt(a["full_window_stale_regret"]))
        table("Interactions by regime", "Regime and contrast", *effect_columns)
        for regime, part in group["by_regime"].items():
            for name, effects in part["fault_did"].items():
                contrast(f"{regime} {name}", effects["G"])
        clean_table("24 coupled clean controls, 864 rounds", data["controls"][budget])

    lines.extend(["", "## Design and interpretation", "",
        "Each root unannounced/{matching}/{T}/{sigma} fixes the schedule, signed gains, installation "
        "offsets, onset, target draw, physics, channels and reference noise. The six matchings cross "
        "T of 24 or 48 with σ of 0.06 or 0.12. Each first half shuffles six observed cells, each "
        "second half three held-out cells. The three clean trajectories must agree exactly. "
        "The selected coordinate is an instrument for calibration and a family for policy. "
        "The clean fork leaves the latent intervention inactive. Onset is uniform from T/3 to 2T/3 "
        "inclusive. Reversal negates the gain immediately. Drift reaches its negative over six "
        "rounds. A policy shift reverses the first command. Only the announced fork supplies a "
        "validity notice at onset, before planning. All arms can then retire the affected calibration "
        "and buy a new one or switch to the other binary command mapping. The notice contains no "
        "slope. Hidden and clean rounds expose time, cell and remaining schedule, plus paid readings "
        "and the realized return.", "",
        "Scalar reads cost 0.03 and synthesis costs 0.06. The per-round limit is one reference pair "
        "and two channel reads. Restricted verification allows 9 + ceil(√T) checks per round. "
        "Generous verification is uncapped. The bundle caches per cell. Both local flat planners "
        "count future visits, with acquisition confined to the current cell. Laplacian planning "
        "also prices off-cell experiments. The raw scans recheck history. The incremental flat arms "
        "use a keyed policy cache and nine versioned GLS statistics without a dependency blanket. "
        "Every generous trajectory checks M4 payoff and repair parity with both Laplacian flat arms. "
        "Equal outcomes give no evidence of a payoff advantage over that comparator.", "",
        "M0 has no monitor. M1 pays for diagnosis alone. M2 retires the implicated source and permits "
        "ordinary reacquisition or a passive neutral command for unknown polarity. M3 wipes all "
        "sources before repair. M4 repairs the implicated source. Revocation changes epoch or policy "
        "generation immediately. The blanket blocks descendants while checks and admission resume "
        "under subsequent budgets. The matched experiment reserves M4’s diagnostic slots and "
        "replays its alarms, cells, diagnoses and proposals, including inconclusive checks. Each "
        "arm repays the same physical pair and controls its own recovery. M4 self-replay must "
        "reproduce all scores.", "",
        f"The public CUSUM uses standardized return shortfall with SD floor {SD_FLOOR}, allowance "
        f"{CUSUM_ALLOWANCE} and limit {CUSUM_LIMIT}. The channel envelope and independent reference "
        f"cutoffs are {ENVELOPE_Z} and {REFERENCE_Z} SD. The crossed cycle guard uses α = 0.01. "
        f"Policy repair requires cumulative opposite-command odds above {POLICY_ODDS} and a "
        "corroborating return after re-decoding with the fresh pair. A deferred alarm gets the "
        "next reference slot unless superseded by revocation.", "",
        "Mechanism EVSI tracks stable, measurement, decision and structural states per cell. "
        "Each update retains 80% of the previous distribution and mixes in 20% of the prior "
        "(0.97, 0.012, 0.012, 0.006). Working likelihoods combine shortfall, public command "
        "likelihood, accumulated evidence, envelope and cycle consistency. The binary reference "
        "test uses a Gaussian null tail and assumed powers 0.8 for measurement change and 0.1 "
        "for structural discrepancy. Only a failed reference allows recalibration. An agreeing "
        "reference allows policy reversal with corroboration. Expected decision losses use the "
        "public mean regret of reversing the best command over visits that can benefit from the "
        "result. After action t, these begin at t + 1 for an immediate diagnostic and t + 2 "
        "for a queued pair read after action t + 1. Positive EVSI after paying 0.06 "
        "triggers a request. An envelope violation can trigger before acting, when the current "
        "decision can still benefit. A confirmed repair also requires posterior mass above 0.5 "
        "on the proposed cause. These are working assumptions. The pre-action EVSI design "
        "was refined during benchmark development, "
        "so fault-stream comparisons are exploratory.", "",
        "The private scorer uses the first correct post-onset diagnosis. Before-action checks "
        "have boundary t, after-action checks t + 1. Misses contribute T − onset to restricted "
        "mean time. Attribution divides correct diagnoses by all conclusive diagnoses. Success "
        "requires the last installed target parameter to be correct at its first usable boundary "
        "(capped at T − 1), divided by all fault streams. Polarity must be reversed. A calibrated "
        "slope must match the sign of gain plus installation offset and be within 3√2 σ. "
        "Recurrence counts detected streams with a subsequent wrong flip on that target. "
        "A dash marks an empty denominator.", "",
        "Regret uses the same paid observations with only the faulty slope or command mapping "
        "corrected. The full window includes every affected visit from onset through T − 1, even "
        "after detection. Retention counts unaffected calibration cells and policy sources "
        "surviving each cut divided by those available just before it. Empty cuts retain all. "
        "Collateral divides unaffected removals by all removals, with zero for no removals. "
        "Repair spend includes diagnostics and first replacement purchases. Recovery utility "
        "starts at the first truth-valid installation.", "",
        "The interaction is (G_A − G_B) hidden minus (G_A − G_B) clean. Cost of hiddenness is "
        "G announced minus G hidden. Tables report mean stream totals, with G/T results also in "
        "JSON. W/T/L counts paired streams at tolerance 1e−12. Inference uses 24 independent "
        "root averages to account for shared controls. The t intervals and percentile bootstrap "
        f"intervals use 95% coverage, with {BOOTSTRAP_DRAWS:,} whole-root resamples and seed "
        f"{BOOTSTRAP_SEED}. The unadjusted one-sided exact sign test favors positive effects, "
        "omits tied roots and returns 1 for all ties.", "",
        f"Safety checks found {data['safety']['llm_calls']} live LLM calls, "
        f"{data['safety']['budget_violations']} budget violations and "
        f"{data['safety']['lost_receipts']} lost physical receipts."])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    start = perf_counter()
    data = run_benchmark(args.workers)
    payload = serialize(data)
    if len(payload.encode()) >= 2_000_000:
        raise AssertionError("Summary exceeds size limit")
    markdown = report(data)
    args.out_dir.mkdir(exist_ok=True, parents=True)
    (args.out_dir / f"{STEM}_summary.json").write_text(payload, encoding="utf-8")
    (args.out_dir / f"{STEM}_report.md").write_text(markdown, encoding="utf-8")
    print(f"Benchmark completed in {perf_counter() - start:.6f} s")
    print("Summary SHA-256", sha256(payload.encode()).hexdigest())


if __name__ == "__main__":
    main()
