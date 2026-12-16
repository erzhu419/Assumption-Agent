"""Offline M2a hidden faults. Run from Hegel Machine with PYTHONPATH=src:scripts."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from hegel_machine.cognition.m13_calibration_graph import CalibrationCellObservation, Cell
from hegel_machine.cognition.m13_contracts import EvidenceVerdict
from hegel_machine.cognition.m13_credit import EconomicEntry
from hegel_machine.cognition.m13_observation_design import AdaptiveChannelReader
from m13_family_c_traffic import ArterialBottleneckEnv
from m13_m2_environments import AdditiveCrossedInstrument
import run_m13_m2a_sweeps as m2a


ARMS = ("F_01_bundle", "F_01_scan", "F_01_scan_laplacian",
        "G_11_no_quarantine", "G_11_full_wipe", "G_11")
REGIMES = ("abrupt_cal_reversal", "gradual_cal_drift", "hidden_policy_shift")
CONTROL = "fault_free"
BUDGETS = m2a.BUDGETS
STEM = "m2a_unannounced_fault"
DEFAULT_DIR = Path("docs/evidence/m13_m2a_unannounced_faults")
CUSUM_ALLOWANCE = .5
CUSUM_LIMIT = 3.
SD_FLOOR = .04
REFERENCE_Z = 3.5
ENVELOPE_Z = 3.5
POLICY_ODDS = 100
DRIFT_ROUNDS = 6


@dataclass(frozen=True, slots=True)
class PublicRoundView:
    t: int
    cell: Cell
    schedule_remaining: tuple[Cell, ...]


@dataclass(frozen=True)
class Stream:
    matching: int
    T: int
    sigma: float
    regime: str

    @property
    def key(self):
        return f"unannounced/{self.matching}/{self.T}/{self.sigma}/{self.regime}"

    @property
    def design(self):
        # The public schedule is identical across hidden treatments and controls.
        return m2a.Stream(self.matching, self.T, self.sigma, 0.)


def streams():
    return [Stream(*s) for s in product(range(6), (24, 48), (.06, .12), (*REGIMES, CONTROL))]


class World:
    """Private simulator and counter addresses. Only callbacks and views cross the boundary."""

    def __init__(self, spec: Stream):
        self.spec = spec
        self.cells = spec.design.schedule()
        self.gains = {}
        for i in m2a.INSTRUMENTS:
            rng = Random(m2a.digest(spec.key, "gain", i))
            self.gains[i] = rng.choice((-1, 1)) * round(rng.uniform(.8, 1.6), 4)
        self.install = {f: round(Random(m2a.digest(spec.key, "installation", f)).uniform(-.18, .18), 4)
                        for f in m2a.FAMILIES}
        self.onset = self.target = self.kind = None
        if spec.regime != CONTROL:
            self.onset = Random(m2a.digest(spec.key, "onset")).randint(spec.T // 3, 2 * spec.T // 3)
            self.kind = "policy" if spec.regime == "hidden_policy_shift" else "calibration"
            population = m2a.FAMILIES if self.kind == "policy" else m2a.INSTRUMENTS
            self.target = Random(m2a.digest(spec.key, "target")).choice(population)
        self.seeds = [(m2a.digest(spec.key, t, "physics"), m2a.digest(spec.key, t, "channels"))
                      for t in range(spec.T)]
        self.fingerprint = m2a.digest(self.cells, self.gains, self.install, self.seeds,
                                      self.onset, self.target, spec.regime, DRIFT_ROUNDS)

    def view(self, t):
        return PublicRoundView(t, self.cells[t], self.cells[t + 1:])

    def affected(self, t, cell):
        return self.onset is not None and t >= self.onset and self.target in cell

    def gain(self, t, instrument):
        g = self.gains[instrument]
        if self.target != instrument or t < self.onset:
            return g
        if self.spec.regime == "gradual_cal_drift":
            return g * (1 - 2 * min(1., (t - self.onset + 1) / DRIFT_ROUNDS))
        return -g

    def device(self, t, cell, seed):
        i, f = cell
        return AdditiveCrossedInstrument(self.gain(t, i), installation_offset=self.install[f],
                                         sigma=self.spec.sigma, seed=seed)

    def reference(self, t, cell, pair=0):
        sensor = self.device(t, cell, m2a.digest(self.spec.key, t, "reference", cell, pair))
        sensor.start_episode(.5)
        return sensor.read_reference

    def episode(self, t):
        """Keep the physical first action and subsequent public-history rollout private."""
        cell = self.cells[t]
        family = cell[1]
        physics, channels = self.seeds[t]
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
            action = 2 - command if self.target == family and t >= self.onset else command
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


class ResidualMonitor:
    """Public one-sided CUSUMs. A reference agreement alone cannot flip a policy."""

    def __init__(self):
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
                     and self.evidence[family] > math.log(POLICY_ODDS))
        if envelope or max(self.sums[i], self.sums[family]) > CUSUM_LIMIT or supported:
            self.sums[i] = self.sums[family] = 0.
            evidence = (raw, prediction.physical_action, utility) if supported else None
            return Alarm(view.t, view.cell, estimate, "envelope" if envelope else "shortfall", evidence)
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

    def reset(self, cell, wipe):
        if wipe:
            self.__init__()
        else:
            for key in cell:
                self.sums[key] = 0.
            self.evidence[cell[1]] = 0.


class Controller(m2a.Controller):
    """Reuse the M2a estimator, planner, metering and verification machinery.

    The static design specifies only a matching, horizon, noise and common tariffs.
    All calibration versions and policy orientations originate inside the agent.
    """

    def __init__(self, design, arm, budget):
        super().__init__(design, "G_11" if arm.startswith("G_11") else arm, budget)
        self.arm = arm
        self.monitor = None if arm == "G_11_no_quarantine" else ResidualMonitor()
        self.polarity = dict.fromkeys(m2a.FAMILIES, False)
        self.generations = Counter()
        self.pending = None
        self.pending_install = None
        self.diagnostics = []
        self.repairs = []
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
        if self.indexed or self.bundle:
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
        wipe = self.arm == "G_11_full_wipe"
        instruments = m2a.INSTRUMENTS if wipe else (i,) if kind == "calibration" else ()
        families = m2a.FAMILIES if wipe else (f,) if kind == "policy" else ()
        removed = {k for k in self.sources if (k[0] == "calibration" and k[1] in instruments)
                   or (k[0] == "policy" and k[1] in families)}
        self.sources -= removed
        self.rebuild.update(removed)
        for instrument in instruments:
            # RoundGraph.drift quarantines the old version via M13DependencyBlanket.
            self.graph.drift(instrument, self.graph.epochs[instrument] + 1)
            for key in tuple(self.local):
                if key[0] == instrument:
                    del self.local[key]
        for family in families:
            self.generations[family] += 1
            self.polarity[family] = False
            for signature in tuple(self.index):
                if signature[0] == family:
                    record = self.index.pop(signature)
                    if self.indexed:
                        self.graph._revoke(f"policy/{record.policy.built}")
        self.monitor.reset(cell, wipe)
        if self.pending and (self.pending.cell[0] in instruments or self.pending.cell[1] in families):
            self.pending = None
            self.work["superseded"] += 1
        return sorted(removed)

    def install_repair(self, boundary):
        """A failed admission leaves the paid observation queued and the old version cut."""
        obs, event = self.pending_install
        self.install(obs)
        self.rebuild.discard(("calibration", *obs.cell))
        event["installed_at"] = boundary
        self.pending_install = None

    def diagnose(self, t, alarm, reference):
        i, f = alarm.cell
        graph = self.graph
        fresh, _ = self.meter.calibrate(t, alarm.cell, graph.epochs[i], reference, self.sigma)
        self.repair_charges.append(2 * self.price)
        z = slope_z(fresh, alarm.old) if alarm.old else None
        kind = None
        if z is not None and z > REFERENCE_Z:
            kind = "calibration"
        elif z is not None and self.monitor.persists(alarm, fresh, self.sigma):
            kind = "policy"
        self.diagnostics.append(dict(t=t, alarm_t=alarm.t, cell=alarm.cell, reason=alarm.reason,
                                     old=alarm.old, fresh=(fresh.slope_estimate, fresh.variance),
                                     slope_z=z, decision=kind, unit=fresh.measurement_unit_ids[0]))
        if kind is None:
            return
        new_polarity = not self.polarity[f]
        removed = self.invalidate(kind, alarm.cell)
        event = dict(boundary=t + 1, kind=kind, target=i if kind == "calibration" else f,
                     removed=removed, installed_at=None)
        self.repairs.append(event)
        if kind == "calibration":
            self.pending_install = replace(fresh, version=graph.epochs[i]), event
            self.install_repair(t + 1)
        else:
            self.polarity[f] = new_polarity
            event["installed_at"] = t + 1

    def acquire(self, view, policy, failed, get_reference):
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
        if self.pending:
            return estimate, edge, failed, alarm
        edge, _ = self.plan(view.t, cell, estimate, fallback=failed or self.arm == "F_01_scan")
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

    def run_round(self, view, read_channel, get_reference, rollout):
        t, cell = view.t, view.cell
        if t != len(self.log) or self.cells[t:] != (cell, *view.schedule_remaining):
            raise ValueError("Unexpected public schedule")
        i, family = cell
        graph, meter = self.graph, self.meter
        start, before = graph.verification_ops, len(meter.trials.receipts)
        graph.verification_budget = None if self.cap is None else start + self.cap
        graph.snapshot = None
        self.bad_cycle = failed = False
        try:
            if self.pending_install:
                self.install_repair(t)
            policy = self.lookup_policy(cell)
        except m2a.Exhausted:
            failed = True
            policy = m2a.Policy(self.signature(cell), t)
        policy_key = ("policy", family, policy.signature[2])
        if policy.built == t:
            meter.credit.record(EconomicEntry(f"fit/{t}", str(t), c_probe=m2a.SYNTHESIS, step=t + 1))
            self.work["syntheses"] += 1
            self.charge_rebuild(policy_key, m2a.SYNTHESIS)

        estimate, edge, failed, cycle = self.acquire(view, policy, failed, get_reference)
        support, utilities = m2a.control(family)[0], policy.utilities
        posterior = np.full(len(support), 1 / len(support))
        raw = []
        if estimate and m2a.benefit(cell, self.sigma, estimate[1], self.price, estimate[0]):
            reader = AdaptiveChannelReader(support, round(estimate[0], 10), utilities, sigma=self.sigma,
                                           gain_variance=round(estimate[1], 12), read_cost=self.price)
            result = reader.read(lambda j: meter.read(f"use/{t}", t, cell, graph.epochs[i],
                                                       "channel", read_channel, j))
            raw = [result.raw_0] if result.read_count == 1 else [result.raw_0, result.raw_1]
            posterior = np.asarray(result.posterior)
        action = int(np.argmax(posterior @ utilities))
        prediction = forecast(family, self.polarity[family], action, posterior)
        envelope = outside_envelope(raw, support, estimate, self.sigma)
        utility = rollout(action)
        record = m2a.Binding(cell, policy, graph.epochs[i], EvidenceVerdict.VERIFIED, t, action, utility)
        record = replace(record, seal=record.checksum())
        self.bindings.append(record)
        self.sources.add(policy_key)
        if self.indexed or self.bundle:
            self.index[policy.signature] = record
        if self.indexed and policy.built == t:
            key = f"policy/{t}"
            graph.blanket.add_obligation(key, (str(policy.signature),))
            graph.verdicts[key] = record.eligible()
        meter.credit.record(EconomicEntry(f"return/{t}", str(t), utility=utility, step=t + 1))

        alarm = None
        if self.monitor:
            residual = self.monitor.observe(view, prediction, utility, estimate, envelope, raw)
            alarm = cycle or residual
            self.work["alarms"] += int(alarm is not None)
            # One pair per round. Give an outstanding request the next reference slot.
            request = self.pending or (alarm if edge is None else None)
            self.pending = alarm if self.pending or edge else None
            if request:
                try:
                    self.diagnose(t, request, get_reference(request.cell))
                except m2a.Exhausted:
                    if not self.pending_install:
                        raise
                    self.work["deferred_installs"] += 1
        reads = len(meter.trials.receipts) - before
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
        if (calls or len(trials.receipts) != work["N_read"]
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
                    deferred_installs=work["deferred_installs"], superseded=work["superseded"],
                    pending_alarms=int(bool(self.pending)),
                    budget_violations=sum(r["reads"] > 4 or (self.cap is not None and r["ops"] > self.cap)
                                          for r in self.log),
                    repair_cost=math.fsum(self.repair_charges), repairs=self.repairs)


def execute(world, agent):
    for t in range(len(world.cells)):
        channel, rollout = world.episode(t)
        agent.run_round(world.view(t), channel, lambda cell: world.reference(t, cell), rollout)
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


def score(world, agent):
    """Match confirmations to private truth only after the complete online run."""
    result = agent.finish()
    repairs = result["repairs"]
    correct = [r for r in repairs if r["kind"] == world.kind and r["target"] == world.target
               and r["boundary"] > world.onset]
    boundary = correct[0]["boundary"] if correct else None
    lag = boundary - world.onset if correct else None
    exposed = [t for t in range(boundary or world.spec.T) if world.affected(t, world.cells[t])]
    installed = correct[0]["installed_at"] if correct else None
    recovery = agent.log[installed:] if installed is not None else []
    discarded = sum(len(r["removed"]) for r in repairs)
    collateral = sum(key[:2] != (world.kind, world.target) or r["boundary"] <= world.onset
                     for r in repairs for key in r["removed"])
    result.update(
        detections=int(bool(correct)), time_to_detect_fault=lag,
        downstream_affected_before_detect=len(exposed),
        exposed_channel_reads=sum(len(agent.log[t]["raw"]) for t in exposed),
        exposed_noncentral_commands=sum(agent.log[t]["action"] != 1 for t in exposed),
        exposed_shortfalls=sum(agent.log[t]["U"] < agent.log[t]["mean"] for t in exposed),
        cumulative_stale_belief_regret=math.fsum(stale_regret(world, t, agent.log[t]) for t in exposed),
        post_repair_recovery_utility=math.fsum(r["U"] for r in recovery) if recovery else None,
        recovery_rounds=len(recovery), invalidations=discarded, collateral_invalidations=collateral,
        collateral_invalidation_rate=collateral / discarded if discarded else 0.,
        incorrect_repairs=len(repairs) - len(correct), diagnostics=agent.diagnostics,
    )
    return result


def run_stream(spec, budget, arms=ARMS):
    world = World(spec)
    results = {}
    for arm in arms:
        agent = execute(world, Controller(spec.design, arm, budget))
        results[arm] = score(world, agent)
    if budget == "generous" and {"G_11", "F_01_scan_laplacian"} <= results.keys():
        for metric in ("U", "C", "G", "repairs"):
            if results["G_11"][metric] != results["F_01_scan_laplacian"][metric]:
                raise AssertionError(f"Generous parity failed for {spec.key}, {metric}")
    return dict(**asdict(spec), budget=budget, stream=spec.key, world=world.fingerprint,
                onset=world.onset, target=world.target, kind=world.kind, arms=results)


def summarize(rows):
    """Keep control alarm denominators separate from fault detection denominators."""
    n = len(rows)
    horizons = np.array([row["T"] for row in rows])
    rounds = int(horizons.sum())
    controls = rows[0]["regime"] == CONTROL
    totals = {}
    for arm in ARMS:
        entries = [row["arms"][arm] for row in rows]
        a = totals[arm] = {k: sum(r[k] for r in entries) for k in (
            "detections", "downstream_affected_before_detect", "recovery_rounds",
            "invalidations", "collateral_invalidations", "incorrect_repairs",
            "verification_ops", "matrix_rebuilds", "fail_closed", "archive_scans",
            "N_read", "syntheses", "alarms", "diagnostic_pairs", "deferred_installs",
            "superseded", "pending_alarms", "llm_calls", "budget_violations")}
        for k in ("U", "C", "G", "cumulative_stale_belief_regret", "repair_cost"):
            a[k] = math.fsum(r[k] for r in entries)
        a["macro"] = {k: math.fsum(r[k] / t for r, t in zip(entries, horizons)) / n for k in "UCG"}
        a["max_ops"] = max(r["max_ops"] for r in entries)
        a["repairs"] = sum(len(r["repairs"]) for r in entries)
        a["collateral_invalidation_rate"] = a["collateral_invalidations"] / max(a["invalidations"], 1)
        if controls:
            a.update(false_alarm_rate=a["alarms"] / rounds, false_alarms_per_stream=a["alarms"] / n,
                     unnecessary_repair_cost=a["repair_cost"])
        else:
            lags = [r["time_to_detect_fault"] for r in entries if r["detections"]]
            recovery = math.fsum(r["post_repair_recovery_utility"] or 0. for r in entries)
            a.update(detection_rate=len(lags) / n, time_to_detect_fault=sum(lags),
                     mean_detection_lag=sum(lags) / len(lags) if lags else None,
                     post_repair_recovery_utility=recovery if a["recovery_rounds"] else None,
                     recovery_per_round=recovery / a["recovery_rounds"] if a["recovery_rounds"] else None)
    rng = np.random.default_rng(m2a._BOOTSTRAP_SEED)
    indices = rng.integers(n, size=(m2a._BOOTSTRAP_DRAWS, n))
    paired = {
        arm: {k: m2a._paired([r["arms"]["G_11"][k] - r["arms"][arm][k] for r in rows],
                             horizons, indices, lower=k == "C") for k in "UCG"}
        for arm in ARMS if arm != "G_11"
    }
    return dict(streams=n, opportunities=rounds, arms=totals, paired=paired)


def run_benchmark(workers=min(12, os.cpu_count() or 1)):
    specs = streams()
    jobs = list(product(BUDGETS, specs))
    with threadpool_limits(limits=1):
        for family in m2a.FAMILIES:
            return_distribution(family)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_stream, [s for _, s in jobs], [b for b, _ in jobs]))
    fingerprints = {r["stream"]: r["world"] for r in results}
    if (len(set(fingerprints.values())) != len(specs)
            or any(r["world"] != fingerprints[r["stream"]] for r in results)):
        raise AssertionError("World mismatch or duplicated exogenous stream")
    primary, controls = {}, {}
    for budget in BUDGETS:
        rows = [r for r in results if r["budget"] == budget]
        faults = [r for r in rows if r["regime"] != CONTROL]
        primary[budget] = summarize(faults)
        controls[budget] = summarize([r for r in rows if r["regime"] == CONTROL])
        primary[budget]["by_regime"] = {
            regime: summarize([r for r in faults if r["regime"] == regime]) for regime in REGIMES
        }
    return dict(arms=ARMS, matchings=m2a.MATCHINGS, regimes=REGIMES,
                detector=dict(allowance=CUSUM_ALLOWANCE, limit=CUSUM_LIMIT, sd_floor=SD_FLOOR,
                              envelope_z=ENVELOPE_Z, reference_z=REFERENCE_Z, policy_odds=POLICY_ODDS),
                safety={k: sum(a[k] for r in results for a in r["arms"].values())
                        for k in ("llm_calls", "budget_violations")},
                primary=primary, controls=controls, paired_streams=results)


def report(data):
    lines = ["# M2a unannounced fault benchmark", "", "## Headline results", "",
             "Each budget covers 72 hidden faults in 2,592 rounds and 24 fault-free controls in "
             "864 separate rounds. Payoff contrasts subtract the named comparator from G_11. "
             "The intervals below are paired 95% t intervals."]

    def table(*columns):
        lines.extend(["", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)])

    def row(*values):
        lines.append("| " + " | ".join(map(str, values)) + " |")

    def fmt(x):
        return "—" if x is None else f"{x:.6f}"

    def interval(bounds):
        return f"[{bounds[0]:.6f}, {bounds[1]:.6f}]"

    def wtl(effect):
        return "/".join(str(effect[k]) for k in ("wins", "ties", "losses"))

    table("Budget", "Comparator", "ΔU/T", "ΔC/T", "ΔG/T", "95% CI for ΔG/T", "G W/T/L")
    for budget, group in data["primary"].items():
        for arm in ("F_01_scan_laplacian", "G_11_no_quarantine", "G_11_full_wipe"):
            effects = group["paired"][arm]
            row(budget, arm, *(fmt(effects[k]["mean"]) for k in "UCG"),
                interval(effects["G"]["t_ci95"]), wtl(effects["G"]))

    table("G_11 budget", "Detected", "Mean lag", "Affected", "Stale regret", "Repair cost",
          "Collateral", "Recovery U", "Control alarms")
    for budget, group in data["primary"].items():
        a = group["arms"]["G_11"]
        controls = data["controls"][budget]
        row(budget, f"{a['detections']}/{group['streams']}", fmt(a["mean_detection_lag"]),
            a["downstream_affected_before_detect"], fmt(a["cumulative_stale_belief_regret"]),
            fmt(a["repair_cost"]), f"{a['collateral_invalidations']}/{a['invalidations']}",
            fmt(a["post_repair_recovery_utility"]),
            f"{controls['arms']['G_11']['alarms']}/{controls['opportunities']}")

    lines.extend(["", "## Detection limits", "",
                  "The following restricted G_11 streams ended without a correct diagnosis. "
                  "Counts cover affected visits from onset through the horizon. A central command "
                  "has the same effect under either polarity. An unread sensor cannot produce an "
                  "envelope violation. A shortfall counts any return below its forecast, even if "
                  "the accumulated evidence stayed below the alarm threshold."])
    table("Regime", "Matching", "T", "σ", "Target", "Onset", "Visits", "Channel reads",
          "Noncentral commands", "Shortfalls")
    for r in data["paired_streams"]:
        a = r["arms"]["G_11"]
        if r["budget"] == "restricted" and r["onset"] is not None and not a["detections"]:
            row(r["regime"], r["matching"], r["T"], r["sigma"], r["target"], r["onset"],
                a["downstream_affected_before_detect"], a["exposed_channel_reads"],
                a["exposed_noncentral_commands"], a["exposed_shortfalls"])

    lines.extend(["", "Under restricted verification, flat scans often exhaust their allowance "
                  "and buy fresh local measurements. This can keep stale regret low even when "
                  "there is no verified old slope to support a diagnosis. The cost of those "
                  "measurements and policy synthesis enters C.", "",
                  "## Protocol and interpretation", "",
                  "The six missing matchings cross T = 24 or 48, sensor noise σ = 0.06 or 0.12, "
                  "and three fault regimes. Each design also has an independent clean control. "
                  "The known M2a schedule shuffles the six observed cells in the first half and "
                  "the three held-out cells in the second. Each regime has distinct SHA-256 addresses "
                  "for gains, installations, fault selection, physics, channels and references. "
                  "Arms and budgets share every address within a stream. Extra reads cannot advance "
                  "the physical process.", "",
                  "Signed gain magnitudes are uniform on [0.8, 1.6] and additive installation effects "
                  "on [−0.18, 0.18], rounded to four decimals. The simulator draws one target uniformly "
                  "and an inclusive zero-based onset in [T/3, 2T/3]. Abrupt reversal negates the "
                  f"instrument gain. Drift moves linearly to its negative over {DRIFT_ROUNDS} rounds "
                  "starting at onset and then holds. A policy shift persistently reverses the selected "
                  "family’s first command. Storage and queue sum three rewards under the M2a public-history "
                  "continuation. Traffic uses next discharge divided by six on the three aliasing states.", "",
                  "Only the round index, cell and remaining schedule are announced. The controller "
                  "receives paid readings and the realized return. Before acting it forecasts the mean "
                  "and standard deviation of that return using the channel posterior and exact process "
                  "shock enumeration. The one-sided instrument and family CUSUMs accumulate standardized "
                  f"shortfall with SD floor {SD_FLOOR}, allowance {CUSUM_ALLOWANCE} and threshold "
                  f"{CUSUM_LIMIT}. The monitor also checks the bounded offset and complementary signal "
                  f"envelopes at {ENVELOPE_Z} SD, independent reference innovations and the M2a χ² "
                  "cycle guard at α = 0.01.", "",
                  "An alarm reserves a metered reference pair on the flagged cell immediately after "
                  "the outcome or in the next round if the slot was occupied. A pre-admission innovation "
                  "withholds the suspect pair pending this independent check. Cycle alerts take priority "
                  "when signals coincide. A diagnostic without an eligible prior stays inconclusive. "
                  f"A slope difference above {REFERENCE_Z} combined standard errors replaces the "
                  "instrument version. For an agreeing pair, reversal requires a shortfall favoring the "
                  f"opposite command, a running log likelihood ratio above log({POLICY_ODDS}) since its last minimum, "
                  "and corroboration when the same paid channels are decoded with the diagnostic slope. "
                  "Only that family’s policy mapping changes. A confirmed invalidation cancels outstanding "
                  "alarms on the retired source. Repeated repairs are possible during continuing drift.", "",
                  "F_01_bundle stores local cell bundles. F_01_scan buys myopic local calibrations. "
                  "F_01_scan_laplacian and all three graph arms use the same M2a Laplacian planner and "
                  "adaptive reader with no announced hazard. The flat scans reverify historical records "
                  "and rebuild the crossed fit each round. Indexed arms use the M2a dependency blanket. "
                  "G_11_no_quarantine disables the monitor. G_11_full_wipe revokes every active calibration "
                  "and policy on confirmation. G_11 cuts only the implicated root and its dependents.", "",
                  "Each scalar costs 0.03 and each policy synthesis costs 0.06. A round permits one "
                  "reference pair and up to two channel reads. Generous verification is uncapped. "
                  "Restricted verification allows 9 + ceil(√T) checks per round. An incomplete scan "
                  "discards uncertified results and permits a fresh local pair or passive action. "
                  "An exhausted post-outcome admission queues the paid pair before the next scan while "
                  "the old source remains revoked. Rebuild counts include hypothetical bridge solves.", "",
                  "## Scoring", "",
                  "The offline scorer matches the first confirmation with the correct cause and target "
                  "after onset. Detection at the end of round t has boundary t + 1. Lag counts elapsed "
                  "rounds from onset, including that action. Mean lag is conditional on detection. "
                  "Affected visits count all rounds using the targeted instrument or family up to that "
                  "boundary, including passive decisions. Misses contribute exposure through T. "
                  "An em dash indicates no detected events or no remaining recovery rounds.", "",
                  "Stale regret sums the expected action-value gap on those visits. The scorer corrects "
                  "only the faulty slope or actuator polarity with the same purchased readings. It has "
                  "no extra channel observations or future shocks. Recovery U sums all realized returns "
                  "from the first correct installation onward. Compare it alongside recovery rounds "
                  "because time at risk differs between arms.", "",
                  "Repair cost is the portion of C spent on diagnostics, including inconclusive checks, "
                  "and the first repurchase or resynthesis of each invalidated source. Collateral is "
                  "the fraction of removed calibration cells and cached policies outside the actual "
                  "fault scope, zero for empty cuts. The control false-alarm rate counts all flagged "
                  "rounds, including checks that led to no repair. All control repair spending is "
                  "unnecessary.", "",
                  "G equals U minus C. Each paired difference is divided by its horizon before averaging "
                  f"over streams. The percentile bootstrap uses {m2a._BOOTSTRAP_DRAWS:,} shared draws "
                  f"of whole streams with seed {m2a._BOOTSTRAP_SEED}. Wins favor lower C and higher U "
                  "and G. Exact two-sided sign tests omit ties within 1e−12 of zero in stream totals "
                  "and return 1 for all ties. P-values are unadjusted. The JSON also includes one-sided "
                  "tests, t tests, control contrasts, regime contrasts and per-stream evidence.", "",
                  f"The run recorded {data['safety']['llm_calls']} live LLM calls and "
                  f"{data['safety']['budget_violations']} budget violations. Every generous stream "
                  "passed exact payoff and repair parity against the full Laplacian scan."])

    for budget, group in data["primary"].items():
        lines.extend(["", f"## {budget.capitalize()} verification", "", "### Hidden-fault payoff and work"])
        table("Arm", "U", "C", "G", "Mean U/T", "Mean C/T", "Mean G/T", "Scalar reads",
              "Verification ops", "Matrix rebuilds", "Fail closed", "Deferred admissions")
        for arm in ARMS:
            a = group["arms"][arm]
            row(arm, *(fmt(d[k]) for d in (a, a["macro"]) for k in "UCG"), a["N_read"],
                a["verification_ops"], a["matrix_rebuilds"], a["fail_closed"], a["deferred_installs"])

        lines.extend(["", "### Hidden-fault detection and recovery"])
        table("Arm", "Alarms", "Pairs", "Detected", "Rate", "Mean lag", "Affected", "Stale regret",
              "Repairs", "Incorrect", "Repair cost", "Collateral", "Recovery rounds", "Recovery U", "U/round")
        for arm in ARMS:
            a = group["arms"][arm]
            row(arm, a["alarms"], a["diagnostic_pairs"], a["detections"], f"{a['detection_rate']:.2%}",
                fmt(a["mean_detection_lag"]), a["downstream_affected_before_detect"],
                fmt(a["cumulative_stale_belief_regret"]), a["repairs"], a["incorrect_repairs"],
                fmt(a["repair_cost"]), f"{a['collateral_invalidation_rate']:.2%}", a["recovery_rounds"],
                fmt(a["post_repair_recovery_utility"]), fmt(a["recovery_per_round"]))

        lines.extend(["", "### Paired hidden-fault contrasts"])
        table("Comparator", "Effect", "Mean", "95% t CI", "95% bootstrap CI", "W/T/L", "Sign p")
        for arm, effects in group["paired"].items():
            for k in "UCG":
                s = effects[k]
                row(arm, f"Δ{k}/T", fmt(s["mean"]), interval(s["t_ci95"]),
                    interval(s["bootstrap_ci95"]), wtl(s), f"{s['sign_p_two']:.6g}")

        lines.extend(["", "### By fault regime"])
        table("Regime", "Arm", "Detected", "Mean lag", "Affected", "Stale regret", "Repair cost",
              "Collateral", "Recovery U", "Mean G/T")
        for regime, part in group["by_regime"].items():
            for arm in ARMS:
                a = part["arms"][arm]
                row(regime, arm, f"{a['detections']}/{part['streams']}", fmt(a["mean_detection_lag"]),
                    a["downstream_affected_before_detect"], fmt(a["cumulative_stale_belief_regret"]),
                    fmt(a["repair_cost"]), f"{a['collateral_invalidation_rate']:.2%}",
                    fmt(a["post_repair_recovery_utility"]), fmt(a["macro"]["G"]))

        lines.extend(["", "### Fault-free controls"])
        table("Arm", "Alarms", "Alarms/stream", "Alarms/round", "Repairs", "Unnecessary cost",
              "U", "C", "G", "Verification ops", "Matrix rebuilds", "Fail closed")
        for arm in ARMS:
            a = data["controls"][budget]["arms"][arm]
            row(arm, a["alarms"], fmt(a["false_alarms_per_stream"]), f"{a['false_alarm_rate']:.3%}",
                a["repairs"], fmt(a["unnecessary_repair_cost"]), *(fmt(a[k]) for k in "UCG"),
                a["verification_ops"], a["matrix_rebuilds"], a["fail_closed"])
    return "\n".join(lines) + "\n"


def serialize(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()
    start = perf_counter()
    data = run_benchmark(args.workers)
    payload = serialize(data)
    markdown = report(data)
    args.out_dir.mkdir(exist_ok=True, parents=True)
    (args.out_dir / f"{STEM}_summary.json").write_text(payload, encoding="utf-8")
    (args.out_dir / f"{STEM}_report.md").write_text(markdown, encoding="utf-8")
    print(f"Benchmark completed in {perf_counter() - start:.6f} s")
    print("Summary SHA-256", sha256(payload.encode()).hexdigest())


if __name__ == "__main__":
    main()
