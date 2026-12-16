"""Offline M2a continual sweeps. Run from Hegel Machine with PYTHONPATH=src:scripts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import permutations, product
import json
import math
import os
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
from scipy.special import ndtr, stdtr, stdtrit
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from hegel_machine.cognition.m13_calibration_graph import (
    BipartiteCalibrationGraph, CalibrationCellObservation, LaplacianExperimentPlanner,
)
from hegel_machine.cognition.m13_contracts import (
    EvidenceVerdict, IndependentTrialLedger, MeasurementReceipt,
)
from hegel_machine.cognition.m13_credit import EconomicEntry, M13CreditLedger
from hegel_machine.cognition.m13_investigation import (
    InvestigationObligation, InvestigationStatus, RecursiveInvestigationExecutor,
)
from hegel_machine.cognition.m13_observation_design import (
    AdaptiveChannelReader, ExperimentalOption, select_experimental_option,
)
from hegel_machine.cognition.m13_transport import M13DependencyBlanket
from m13_family_c_traffic import ArterialBottleneckEnv, family_c_aliasing_witness
from m13_m2_environments import (
    AdditiveCrossedInstrument, MagnitudeQueueEnv, MagnitudeStorageEnv,
    NoisySharedGainInstrument, NonlinearDriftingInstrument,
)
from m13_pilot_environments import HORIZON


ARMS = ("F_00_bundle", "F_01_bundle", "F_00_scan", "F_01_scan",
        "F_01_scan_laplacian", "H_10", "G_11")
INSTRUMENTS = ("inst_0", "inst_1", "inst_2")
FAMILIES = ("Fam_A", "Fam_B", "Fam_C")
CELLS = tuple(product(INSTRUMENTS, FAMILIES))
MATCHINGS = tuple(permutations(FAMILIES))
BUDGETS = ("generous", "restricted")
DELETIONS = ("binding_deletion", "evidence_deletion", "dependency_deletion",
             "calibration_deletion", "policy_deletion")
TARIFFS = (.015, .03, .06)
BIASES = {"exact": 0, "moderate": 1, "severe": 6}
SENSORS = ("Inst_A", "Inst_B", "Inst_C")
SYNTHESIS = .06
PRIOR_VARIANCE = 2.
ENVS = dict(zip(FAMILIES, (MagnitudeStorageEnv, MagnitudeQueueEnv, ArterialBottleneckEnv)))
WITNESS = family_c_aliasing_witness()
STEM = "m2a_zero_llm_sweep"


def digest(*parts):
    payload = json.dumps(parts, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class Stream:
    matching: int
    T: int
    sigma: float
    p_fault: float
    sensor: str = "Inst_B"
    misspec: str = "exact"
    tariff: float = .03
    field_span: float = 1.

    @property
    def key(self):
        # Treatments never enter the counter address.
        return f"m2a/{self.matching}/{self.T}/{self.sigma}/{self.p_fault}"

    @property
    def targets(self):
        return tuple(zip(INSTRUMENTS, MATCHINGS[self.matching]))

    @property
    def observed(self):
        return tuple(c for c in CELLS if c not in self.targets)

    def schedule(self):
        order = []
        for cells in (self.observed, self.targets):
            for _ in range(self.T // (2 * len(cells))):
                order.extend(Random(digest(self.key, len(order), "order")).sample(cells, len(cells)))
        return tuple(order)


def streams(*, quick=False):
    return [Stream(*s) for s in product(range(6), (12, 24, 48),
                                        (.12,) if quick else (0., .06, .12), (.10, .40))]


@lru_cache(None)
def control(family):
    """Exact first-action returns under a common public continuation policy.

    Each branch retains its initial label for scoring only. At steps 1 and 2
    the action maximizes pooled return within each public history, even for a
    controller which bought a signal at step 0. Enumerate each shock once.
    """
    env = ENVS[family]
    policy = {}
    if env is ArterialBottleneckEnv:
        support = tuple(s.q[0] / s.q_scale for s in WITNESS.states)
        return support, np.array(WITNESS.payoffs, float), policy

    def solve(belief, history, left):
        values = [[Fraction(0) for _ in range(3)] for _ in belief]
        for action in range(3):
            groups = defaultdict(list)
            for j, state in enumerate(belief):
                for shock in env.shocks:
                    after, reward = env.transition(state, action, shock)
                    groups[sum(after[:2]), reward].append((j, after))
                    values[j][action] += reward
            if left > 1:
                for obs, group in groups.items():
                    key = (*history, (action, *obs))
                    continuation = solve([x for _, x in group], key, left - 1)
                    totals = list(map(sum, zip(*continuation)))
                    best = policy[key] = totals.index(max(totals))
                    for (j, _), row in zip(group, continuation):
                        values[j][action] += row[best]
        return [[v / len(env.shocks) for v in row] for row in values]

    return tuple(map(float, env.share_support)), np.array(solve(env.initial, (), HORIZON), float), policy


def warp(x, mode):
    """Symmetric piecewise-linear shape. The complementary level remains 1-f(x)."""
    if x > .5:
        return 1 - warp(1 - x, mode)
    return x + mode * (2 / 3) * min(x, .5 - x)


class PiecewiseInstrument(NonlinearDriftingInstrument):
    def _response(self, level):
        return self._gain * warp(level, self._eta)


@dataclass(frozen=True)
class Notice:
    cell: tuple
    epoch: int
    reversed_controls: bool


class World:
    """Private harness. The controller receives only the schedule, notices and paid callbacks."""

    def __init__(self, spec):
        self.spec = spec
        self.cells = spec.schedule()
        self.gains = {}
        for i in INSTRUMENTS:
            g = Random(digest(spec.key, "gain", i))
            self.gains[i] = g.choice((-1, 1)) * round(g.uniform(.8, 1.6), 4)
        self.install = {f: round(Random(digest(spec.key, "installation", f)).uniform(-.18, .18), 4)
                        for f in FAMILIES}
        self.defect = Random(digest(spec.key, "defect")).choice(spec.observed)
        self.notices = []
        self.faults = Counter()
        self.epochs = []
        self.seeds = []
        versions = dict.fromkeys(INSTRUMENTS, 1)
        for t, cell in enumerate(self.cells):
            event = Random(digest(spec.key, t, 0, "fault")).random()
            # A first baseline episode precedes the Bernoulli fault process.
            calibration = t > 0 and event < spec.p_fault / 2
            policy = t > 0 and spec.p_fault / 2 <= event < spec.p_fault
            if spec.sensor == "Inst_C" and t == spec.T // 2:
                calibration, policy = True, False
            self.faults["calibration"] += int(calibration)
            self.faults["policy"] += int(policy)
            versions[cell[0]] += int(calibration)
            self.epochs.append(versions.copy())
            self.notices.append(Notice(cell, versions[cell[0]], policy))
            self.seeds.append((digest(spec.key, t, 0, "physics"), digest(spec.key, t, 0, "channel")))
        self.fingerprint = digest(self.seeds, [vars(n) for n in self.notices], self.gains,
                                  self.install, spec.sensor, self.defect, spec.misspec, spec.field_span)

    def instrument(self, t, cell, seed):
        i, f = cell
        epoch = self.epochs[t][i]
        gain = self.gains[i] * (-1)**(epoch - 1)
        kw = dict(seed=seed, sigma=self.spec.sigma)
        if self.spec.sensor == "Inst_A":
            return NoisySharedGainInstrument(gain, **kw)
        if self.spec.sensor == "Inst_C":
            mode = Random(digest(self.spec.key, cell, epoch, "shape")).choice((-.999, .999))
            device = PiecewiseInstrument(self.gains[i], eta=mode, **kw)
            device.apply_drift(gain)
            return device
        # One perturbed observed edge contributes half its bias to each missing contrast.
        eta = 2 * self.spec.sigma * BIASES[self.spec.misspec] if cell == self.defect else 0.
        return AdditiveCrossedInstrument(gain, installation_offset=self.install[f], eta=eta, **kw)

    def reference(self, t, cell, pair=0, *, design="online"):
        sensor = self.instrument(t, cell, digest(self.spec.key, t, pair, design, "reference", cell))
        sensor.start_episode(.5)
        return sensor.read_reference

    def episode(self, t):
        """Return paid channel access and a one-shot public-feedback rollout."""
        cell = self.cells[t]
        family = cell[1]
        physics, channels = self.seeds[t]
        device = self.instrument(t, cell, channels)
        env = ENVS[family]
        if env is ArterialBottleneckEnv:
            state = Random(digest(physics, "initial")).choice(WITNESS.states)
            # A dual-output occupancy transducer measures q0/6 and its complement.
            device.start_episode(state.q[0] / state.q_scale)
            traffic = env(state, seed=physics)

            def rollout(action):
                return float(traffic.step(action + 1)[1])
        else:
            plant = env(device, seed=physics)
            policy = control(family)[2]

            def rollout(action):
                history, total = (), Fraction(0)
                while True:
                    view, reward, done = plant.step(action)
                    total += reward
                    if done:
                        return float(total)
                    history += ((action, view["total"], reward),)
                    action = policy[history]

        return device.read_channel, lambda a: rollout(2 - a if self.notices[t].reversed_controls else a)


@lru_cache(32768)
def protocol_value(family, sigma, gain, variance, price, mode):
    """Conservative ENVOI for the adaptive reader via two feasible fixed protocols.

    Integrate exact Gaussian bin masses for the difference, and the uniform
    offset convolved with a Gaussian for channel zero. Maximizing within bins
    is a lower bound on the continuous adaptive policy's expected utility.
    """
    support, q, _ = control(family)
    s = np.asarray([warp(x, mode) for x in support] if mode else support)
    baseline = q.mean(axis=0).max()

    def value(cdf):
        likelihood = np.diff(cdf, axis=1, prepend=0., append=1.)
        return float((likelihood.T @ q).max(axis=1).sum() / len(q) - baseline)

    def primitive(x):
        return x * ndtr(x) + np.exp(-.5 * x**2) / math.sqrt(2 * math.pi)

    centers = gain * s[:, None]
    edges = np.unique(np.r_[centers - 1, centers + 1])
    dx = edges - centers
    sd = np.sqrt(sigma**2 + variance * s[:, None]**2)
    if not sigma and not variance:
        cdf = np.clip((dx + 1) / 2, 0, 1)
    else:
        cdf = .5 * sd * (primitive((dx + 1) / sd) - primitive((dx - 1) / sd))
    single = value(cdf)
    z = 2 * s[:, None] - 1
    knots = np.sort(gain * z.ravel())
    margin = (knots[1:] + knots[:-1]) / 2 - gain * z
    sd = np.sqrt(2 * sigma**2 + variance * z**2)
    paired = value(ndtr(margin / np.maximum(sd, 1e-14)))
    return max(single - price, paired - 2 * price, 0.)


def benefit(cell, sigma, variance, price, gain=1.2, mode=0.):
    # The design uses the prior mean magnitude until a verified slope is available.
    if variance >= PRIOR_VARIANCE or not gain:
        return 0.
    if mode is None:
        return sum(benefit(cell, sigma, variance, price, gain, m) for m in (-.999, .999)) / 2
    return protocol_value(cell[1], sigma, round(abs(gain), 3), round(variance, 8), price, mode)


class Exhausted(Exception):
    """An incomplete scan cannot certify any reusable result."""


class RoundGraph(BipartiteCalibrationGraph):
    """Share one verified fit within a round, expiring it on every admission.

    A flat fit is always rebuilt on the first query of a new round. Indexed
    admissions remain eligible until a public version change revokes them.
    """

    def __init__(self, indexed):
        super().__init__(incremental=indexed, blanket=M13DependencyBlanket() if indexed else None)
        self.epochs = dict.fromkeys(INSTRUMENTS, 1)
        self.live = {}
        self.snapshot = None
        self.scans = 0
        self.obligations = 0
        self.quarantines = 0
        self.verdicts = {}

    def check(self):
        if self.verification_budget is not None and self.verification_ops >= self.verification_budget:
            raise Exhausted
        self.verification_ops += 1
        self.obligations += 1

    def _verify(self, obs):
        if self.verification_budget is not None and self.verification_ops >= self.verification_budget:
            raise Exhausted
        return super()._verify(obs) and obs.version == self.epochs[obs.instrument_id]

    def _revoke(self, node):
        if self.incremental and self.blanket.is_eligible(node, {node: True}):
            self.verdicts = self.blanket.quarantine(node, self.verdicts,
                                                      on_reverify=lambda _: self.check())

    def _active(self):
        if self.incremental:
            return self.live
        self.scans += 1
        return super()._active()

    def _snapshot(self):
        if self.snapshot is None:
            self.snapshot = super()._snapshot()
        return self.snapshot

    def add_observation(self, obs):
        if not super().add_observation(obs):
            raise ValueError("Rejected or duplicate measurement")
        if self.incremental:
            self.live[obs.cell] = self._cells[obs.cell]
            self.blanket.add_obligation("validate/" + obs.node, (obs.node,))
            self.verdicts["validate/" + obs.node] = True
        self.snapshot = None
        return True

    def drift(self, instrument, epoch):
        old = self.epochs[instrument]
        self.epochs[instrument] = epoch
        if self.incremental:
            version = self.instrument_node(instrument, old)
            try:
                self._revoke(version)
            finally:
                # Always cut stale sources, including on interrupted verification.
                for c in tuple(self.live):
                    if c[0] == instrument:
                        del self.live[c]
                        self.quarantines += 1
        self.snapshot = None


class Meter:
    """Debit before each physical scalar. A reference pair is one independent unit."""

    def __init__(self, price):
        self.price = price
        self.credit = M13CreditLedger()
        self.trials = IndependentTrialLedger()

    def read(self, unit, t, cell, epoch, op, fn, arg):
        key = f"{unit}/{op}/{arg}"
        self.credit.record(EconomicEntry(key, unit, c_probe=self.price, exploratory=True, step=t + 1))
        value = float(fn(arg))
        self.trials.append(MeasurementReceipt(
            key, op, cell[0], epoch, epoch, unit, unit, unit, t, None,
            (f"{op}({arg})",), {"family": cell[1]}, {op: value}, None, self.price, False))
        return value

    def calibrate(self, t, cell, epoch, reference, sigma, nonlinear=False, pair=0, span=1.):
        unit = f"{t}/{cell[0]}/{cell[1]}/pair/{pair}"
        mode = None
        if nonlinear:
            # The two endpoint responses coincide for both shapes. The child
            # resolves the interior ambiguity before the parent binds a decoder.
            root = InvestigationObligation(unit, None, 1, "recover gain and shape",
                                           ("inward", "outward"), ("separate interior levels",),
                                           ("reference",), (), 3, 3 * self.price, 3)
            executor = RecursiveInvestigationExecutor(root, instrument_id=cell[0],
                                                       credit=self.credit, trials=self.trials)
            zero, one = (executor.read("reference", reference, x) for x in (0., 1.))
            child = InvestigationObligation(unit + "/child", unit, 2, "quarter interval shape",
                                            root.competing_hypotheses, ("nearest response",),
                                            root.allowed_protocol_ids, executor.receipt_ids,
                                            1, self.price, 1)
            frame = executor.reserve_child_budget(child)
            quarter = executor.read("reference", reference, .25, frame=frame)
            shape = min((-.999, .999), key=lambda m: abs(quarter - zero - (one-zero)*warp(.25, m)))
            result = executor.finish(InvestigationStatus.RESOLVED, posterior=(("shape", shape),))
            mode = dict(result.posterior_summary)["shape"]
            executor.finish(result.status, posterior=(("slope", one-zero), ("shape", mode)))
        else:
            zero, one = (self.read(unit, t, cell, epoch, "reference", reference, x) for x in (0., span))
        return CalibrationCellObservation(*cell, (one - zero)/span, 2*(sigma/span)**2, 1, epoch, (unit,)), mode


@dataclass(frozen=True)
class Policy:
    signature: tuple
    built: int

    @property
    def utilities(self):
        _, q, _ = control(self.signature[0])
        return q[:, ::-1] if self.signature[1] else q


@dataclass(frozen=True)
class Binding:
    cell: tuple
    policy: Policy
    epoch: int
    verdict: EvidenceVerdict
    step: int
    action: int
    utility: float
    seal: str = ""

    def checksum(self):
        return digest(self.cell, self.epoch, self.step, self.action, self.utility,
                      self.policy.signature, self.policy.built, self.verdict)

    def eligible(self):
        return self.verdict is EvidenceVerdict.VERIFIED and self.seal == self.checksum()


class Controller:
    """One arm, a persistent execution journal and a per-round verification cap."""

    def __init__(self, spec, arm, verification_budget):
        self.arm = arm
        self.cells = spec.schedule()
        self.observed = spec.observed
        self.price = spec.tariff
        self.spans = {c: 1. if c in spec.observed or spec.sensor == "Inst_C" else spec.field_span
                      for c in CELLS}
        self.sigma = spec.sigma
        self.p_fault = spec.p_fault
        self.sensor = spec.sensor
        self.active = arm.startswith("F_01") or arm == "G_11"
        self.bundle = arm.endswith("bundle")
        self.laplacian = arm in ("G_11", "F_01_scan_laplacian")
        self.indexed = arm in ("G_11", "H_10")
        self.cap = {"generous": None, "restricted": 9 + math.ceil(math.sqrt(spec.T))}[verification_budget]
        self.graph = RoundGraph(self.indexed)
        self.planner = LaplacianExperimentPlanner(self.graph, prior_variance=PRIOR_VARIANCE)
        self.meter = Meter(self.price)
        self.bindings = []
        self.index = {}
        self.shapes = {}
        self.local = {}
        self.work = Counter()
        self.log = []
        self.forbidden = None

    def lookup(self, notice):
        """Each execution record certifies a policy independently of its decoder."""
        i, family = notice.cell
        signature = (family, notice.reversed_controls, i if self.bundle else None)
        if self.indexed or self.bundle:
            self.graph.check()
            record = self.index.get(signature)
            policy = record.policy if record and record.eligible() else None
            if policy and self.indexed:
                key = f"policy/{policy.built}"
                if not self.graph.blanket.is_eligible(key, self.graph.verdicts):
                    policy = None
        else:
            self.work["archive_scans"] += 1
            policy = None
            for record in self.bindings:
                self.graph.check()
                self.work["bindings_scanned"] += 1
                if record.eligible() and record.policy.signature == signature:
                    policy = record.policy
        return policy or Policy(signature, len(self.log))

    def estimate(self, cell, policy):
        if self.bundle:
            obs = self.local.get(cell)
            if obs and obs.version == self.graph.epochs[cell[0]]:
                self.graph.check()
                return obs.slope_estimate, obs.variance
            return None
        if self.forbidden == (cell, policy.built):
            local = self.graph.live.get(cell)
            return (local.slope_estimate, local.variance) if local else None
        post = self.graph.posterior(*cell, model_family=self.sensor)
        if post.negative_transfer_flagged:
            self.bad_cycle = True
            self.work["stale" if not post.identifiable else "guard"] += 1
            if post.source != "local_only":
                return None
        if post.identifiable:
            if self.indexed:
                key = self.graph.prediction_node(*cell)
                if not self.graph.blanket.is_eligible(key, {key: True}):
                    return None
            self.work[post.source] += 1
            return post.mean, post.variance
        return None

    def plan(self, t, cell, estimate, *, fallback=False):
        """Choose between deferred use, local confirmation and multi-cell experiments.

        Forecast all scheduled visits before the next calibration break.
        A local pair remains available later at its normal price. Only credit
        the improvement over that option.
        """
        price, sigma = self.price, self.sigma

        def tau2(c):
            return 2 * (sigma / self.spans[c])**2

        cal_price = price * (3 if self.sensor == "Inst_C" else 2)
        gain, v = estimate or (1.2, PRIOR_VARIANCE)
        shape = 0.
        if self.sensor == "Inst_C":
            shape = self.shapes[cell] if estimate else None
        current = benefit(cell, sigma, v, price, gain, shape)
        options = [ExperimentalOption("measure_adaptive", current + 2*price, cost=2*price)]
        future = Counter()
        if not fallback:
            survival = 1.
            for k in range(t + 1, len(self.cells)):
                survival *= 1 - self.p_fault / 2
                future[self.cells[k]] += survival

        def updated(c, x):
            trial = tau2(c)
            if x >= PRIOR_VARIANCE:
                return trial
            return x * trial / (x + trial) if x else 0.

        def risk(c, x):
            now = benefit(c, sigma, x, price, mode=shape)
            # A deferred pair is bought at most once per forecast cell.
            later = benefit(c, sigma, updated(c, x), price, mode=shape) - cal_price / max(future[c], 1.)
            return -max(now, later)

        offers = []
        # Crossed reductions are valid only for the additive model. An
        # untrusted cycle is never used to value a transferable calibration.
        if (self.laplacian and not fallback and self.sensor == "Inst_B"
                and (not self.forbidden or cell != self.forbidden[0])
                and not self.bad_cycle and future):
            cells = self.observed if t < len(self.cells)//2 else CELLS
            if cell not in future:
                future[cell] = 0.
            candidates = {c: (max(tau2(c), 1e-14), cal_price) for c in cells}
            ranked = self.planner.rank(candidates, future, risk, explore_budget=cal_price)
            variances = {c: min(PRIOR_VARIANCE, self.graph.variance(*c)) for c in future}
            # One future reference slot can also buy the leading offer. Credit
            # only incremental coverage of the future targets after allowing
            # that substitute. Overlapping variance reductions do not stack.
            best = ranked[0]
            for offer in ranked:
                if offer.edge is None:
                    continue
                after = max(0., v - offer.variance_reductions.get(cell, 0.))
                extra = offer.value + cal_price
                if best.value > 0:
                    overlap = []
                    for c, drop in offer.variance_reductions.items():
                        shared = min(drop, best.variance_reductions.get(c, 0.))
                        if shared:
                            before = variances[c]
                            saved = risk(c, before) - risk(c, max(0., before - shared))
                            overlap.append(future[c] * saved)
                    extra -= min(math.fsum(overlap), best.value)
                offers.append((offer.edge, after, extra))
        if all(edge != cell for edge, _, _ in offers):
            after = updated(cell, v)
            extra = future[cell] * (risk(cell, v) - risk(cell, after))
            offers.append((cell, after, extra))

        edges = {}
        for edge, after, extra in sorted(offers):
            # A fresh local reading is also usable when the old cell is revoked.
            if edge == cell:
                after = min(after, updated(cell, v))
            value = benefit(cell, sigma, after, price, gain, shape)
            label = "/".join(edge)
            edges[label] = edge
            options.append(ExperimentalOption("calibrate_only", continuation_value=round(extra, 12),
                                              cost=cal_price, option_id=label))
            if value:
                options.append(ExperimentalOption("calibrate_and_measure", value + 2*price,
                                                  round(extra, 12), cal_price + 2*price, label + "+use"))
        decision = select_experimental_option(options, explore_budget=round(cal_price + 2*price, 8),
                                              current_decision_need=True,
                                              future_reusable_need=bool(future))
        return edges.get(decision.chosen_option.removesuffix("+use")), decision.chosen_option

    def run_round(self, notice, read_channel, get_reference, rollout):
        t, cell = len(self.log), notice.cell
        assert self.cells[t] == cell
        graph, meter = self.graph, self.meter
        start = graph.verification_ops
        graph.verification_budget = None if self.cap is None else start + self.cap
        graph.snapshot = None
        before = len(meter.trials.receipts)
        self.bad_cycle = failed = False
        drift = graph.epochs[cell[0]] != notice.epoch
        # Epoch tags and actuator schemas are public before action. They carry
        # neither the replacement gain nor any hidden traffic or load state.
        if drift or notice.reversed_controls:
            self.work["N_faults_detected"] += 1
        estimate = policy = None
        try:
            if drift:
                graph.drift(cell[0], notice.epoch)
            policy = self.lookup(notice)
            if self.active:
                estimate = self.estimate(cell, policy)
        except Exhausted:
            failed = True
            if policy is None:
                signature = (cell[1], notice.reversed_controls, cell[0] if self.bundle else None)
                policy = Policy(signature, t)
        synthesis = SYNTHESIS if policy.built == t else 0.
        if synthesis:
            meter.credit.record(EconomicEntry(f"fit/{t}", str(t), c_probe=synthesis, step=t + 1))
        utilities = policy.utilities
        action = int(np.argmax(utilities.mean(axis=0)))
        choice, edge, measured = "abstain", None, False
        if self.active:
            edge, choice = self.plan(t, cell, estimate, fallback=failed)
            if edge is not None:
                obs, mode = meter.calibrate(t, edge, graph.epochs[edge[0]], get_reference(edge),
                                             self.sigma, self.sensor == "Inst_C", span=self.spans[edge])
                if mode is not None:
                    self.shapes[edge] = mode
                    self.work["depth2"] += 1
                if edge != cell:
                    self.work["nonlocal"] += 1
                if edge == cell:
                    estimate = obs.slope_estimate, obs.variance
                    if self.forbidden == (cell, policy.built):
                        self.forbidden = None  # The fresh decoder is a different binding.
                if not failed:
                    try:
                        if self.bundle:
                            graph.check()
                            old = self.local.get(cell)
                            if old and old.version == obs.version:
                                count = old.n_trials + 1
                                obs = replace(obs, n_trials=count,
                                              measurement_unit_ids=old.measurement_unit_ids + obs.measurement_unit_ids,
                                              slope_estimate=(old.slope_estimate*old.n_trials + obs.slope_estimate)/count)
                            self.local[cell] = obs
                        else:
                            graph.add_observation(obs)
                        estimate = self.estimate(cell, policy)
                    except Exhausted:
                        failed = True
                        estimate = (obs.slope_estimate, obs.variance) if edge == cell else None
            if self.indexed and t == len(self.cells)//2 - 1:
                self.work["cycle_complete"] = int(all(c in graph.live for c in self.observed))
            if failed:
                self.work["fail_closed"] += 1
                # Only a purchased current local pair can support measurement.
                if estimate and edge != cell:
                    raise AssertionError("Unsafe fallback")
            if estimate and benefit(cell, self.sigma, estimate[1], self.price, estimate[0],
                                    self.shapes.get(cell, 0.)):
                support = control(cell[1])[0]
                if self.sensor == "Inst_C":
                    support = tuple(warp(x, self.shapes[cell]) for x in support)
                reader = AdaptiveChannelReader(support, round(estimate[0], 10), utilities,
                                               sigma=self.sigma, gain_variance=round(estimate[1], 12),
                                               read_cost=self.price)
                result = reader.read(lambda j: meter.read(f"use/{t}", t, cell, notice.epoch,
                                                          "channel", read_channel, j))
                action, measured = result.action, True
                self.work["N_adaptive_early_stops"] += int(result.read_count == 1)
            self.work["N_cal_only"] += int(edge is not None and not measured)
        elif failed:
            self.work["fail_closed"] += 1
        self.work["abstain"] += int(not measured and edge is None)
        utility = rollout(action)
        record = Binding(cell, policy, notice.epoch, EvidenceVerdict.VERIFIED, t, action, utility)
        record = replace(record, seal=record.checksum())
        self.bindings.append(record)
        if self.indexed or self.bundle:
            self.index[policy.signature] = record
        if self.indexed and synthesis:
            key = f"policy/{policy.built}"
            graph.blanket.add_obligation(key, (str(policy.signature),))
            graph.verdicts[key] = record.eligible()
        meter.credit.record(EconomicEntry(f"return/{t}", str(t), utility=utility, step=t + 1))
        reads = len(meter.trials.receipts) - before
        ops = graph.verification_ops - start
        if (reads > (5 if self.sensor == "Inst_C" else 4)
                or (self.cap is not None and ops > self.cap)):
            raise AssertionError("Exceeded round budget")
        self.work["N_read"] += reads
        self.work["max_ops"] = max(self.work["max_ops"], ops)
        self.log.append(dict(action=action, choice=choice, edge=edge, measured=measured,
                             variance=estimate[1] if estimate else PRIOR_VARIANCE,
                             reads=reads, ops=ops, failed=failed, U=utility, C=reads*self.price+synthesis))

    def finish(self):
        payoff = self.meter.credit.payoff()
        receipts = self.meter.trials.receipts
        calls = sum(e.llm_calls for e in self.meter.credit.events)
        if (calls or len(receipts) != self.work["N_read"]
                or len(receipts) != len(self.meter.trials.independent_trials)
                or not math.isclose(payoff.C, math.fsum(r["C"] for r in self.log), abs_tol=1e-12)):
            raise AssertionError("Economic or receipt mismatch")
        if self.graph.verification_ops != sum(r["ops"] for r in self.log):
            raise AssertionError("Unaccounted verification work")
        families = {}
        for f in FAMILIES:
            rows = [r for c, r in zip(self.cells, self.log) if c[1] == f]
            u, c = (math.fsum(r[m] for r in rows) for m in "UC")
            families[f] = dict(U=u, C=c, G=u-c, opportunities=len(rows))
        w = self.work.copy()
        w["verification_ops"] = self.graph.verification_ops
        w["matrix_rebuilds"] = self.planner.matrix_rebuilds
        w["archive_scans"] += self.graph.scans
        w["obligations_reverified"] = self.graph.obligations
        w["quarantines"] = self.graph.quarantines
        metrics = (*_WORK, "guard", "nonlocal", "depth2", "quarantines", "max_ops",
                   "direct_pool", "gls_crossed", "local_only", "stale", "cycle_complete")
        return dict(U=payoff.U, C=payoff.C, G=payoff.G, families=families,
                    llm_calls=calls, budget_violations=0, **{k: w[k] for k in metrics})


def execute(world, controller, end=None):
    for t in range(len(controller.log), end or len(world.cells)):
        channel, rollout = world.episode(t)
        controller.run_round(world.notices[t], channel, lambda edge: world.reference(t, edge), rollout)
    return controller


def return_counts(world, log):
    """Score first returns from the factual public sequence and realized acquisitions."""
    counts = Counter()
    last_seen = {}
    last_fault = -1
    reversed_families = set()
    repaired = set()
    epochs = dict.fromkeys(INSTRUMENTS, 1)
    for t, (notice, decision) in enumerate(zip(world.notices, log, strict=True)):
        i, f = notice.cell
        drift = epochs[i] != notice.epoch
        if drift or notice.reversed_controls:
            last_fault = t
        if notice.reversed_controls:
            reversed_families.add(f)
        elif f in reversed_families:
            counts["original_policy"] += 1
            reversed_families.remove(f)
        if drift:
            epochs[i] = notice.epoch
        elif (i, notice.epoch) in repaired:
            counts["repaired_instrument"] += 1
            repaired.remove((i, notice.epoch))
        elif not notice.reversed_controls and notice.cell in last_seen:
            previous, epoch = last_seen[notice.cell]
            if previous < last_fault < t and epoch == notice.epoch:
                counts["unaffected_cell"] += 1
        last_seen[notice.cell] = t, notice.epoch
        if decision["edge"]:
            j = decision["edge"][0]
            if epochs[j] > 1:
                repaired.add((j, epochs[j]))
    return counts


def run_stream(spec, verification_budget="generous", *, arms=ARMS, timings=None):
    world = World(spec)
    results = {}
    for family in FAMILIES:
        control(family)
    for name in arms:
        protocol_value.cache_clear()
        start = perf_counter()
        agent = execute(world, Controller(spec, name, verification_budget))
        results[name] = agent.finish()
        if timings is not None:
            timings[name] = (perf_counter() - start) * 1000
        if results[name]["N_faults_detected"] != sum(world.faults.values()):
            raise AssertionError("Unmatched fault notice")
        if name == "G_11":
            results[name]["returns"] = return_counts(world, agent.log)
    return dict(**vars(spec), world=world.fingerprint, faults=world.faults, arms=results)



_WORK = ("verification_ops", "matrix_rebuilds", "archive_scans", "bindings_scanned",
         "obligations_reverified", "N_read", "N_cal_only", "N_adaptive_early_stops",
         "N_faults_detected", "time_to_detect_fault", "downstream_affected_before_detect",
         "fail_closed", "abstain")
_COMPARATORS = ("F_01_scan_laplacian", "F_01_scan", "F_01_bundle")
_BOOTSTRAP_DRAWS = 4096
_BOOTSTRAP_SEED = 0x4D3241


def _interaction(arms):
    return math.fsum((arms["G_11"]["G"], -arms["H_10"]["G"],
                      -arms["F_01_scan"]["G"], arms["F_00_scan"]["G"]))


def _paired(deltas, horizons, indices, *, lower=False):
    """Resample whole streams after normalizing each paired contrast by its horizon."""
    x = np.asarray(deltas) / horizons
    n = len(x)
    mean = math.fsum(x) / n
    se = float(x.std(ddof=1)) / math.sqrt(n) if n > 1 and np.ptp(x) else 0.
    width = float(stdtrit(n - 1, .975)) * se if se else 0.
    direction = -1 if lower else 1
    wins = sum(int(direction * d > 1e-12) for d in deltas)
    losses = sum(int(direction * d < -1e-12) for d in deltas)
    non_ties = wins + losses
    return {
        "mean": mean, "total": math.fsum(deltas), "max_abs_stream_delta": max(map(abs, deltas)),
        "t_ci95": [mean - width, mean + width] if n > 1 else None,
        "bootstrap_ci95": np.quantile(x[indices].mean(axis=1), [.025, .975]).tolist(),
        "wins": wins, "ties": n - non_ties, "losses": losses,
        "t_p_two": float(2 * stdtr(n - 1, -abs(mean) / se)) if se else None,
        "t_p_one": float(stdtr(n - 1, -direction * mean / se)) if se else None,
        "sign_p_two": float(binomtest(wins, non_ties).pvalue) if non_ties else 1.,
        "sign_p_one": float(binomtest(wins, non_ties, alternative="greater").pvalue)
        if non_ties else 1.,
    }


def _rollup(rows, family=None):
    totals = {}
    for arm in ARMS:
        entries = [r["arms"][arm] for r in rows]
        if family:
            entries = [e["families"][family] for e in entries]
            sizes = [e["opportunities"] for e in entries]
        else:
            sizes = [r["T"] for r in rows]
        totals[arm] = {m: math.fsum(e[m] for e in entries) for m in "UCG"}
        totals[arm]["macro"] = {
            m: math.fsum(e[m] / t for e, t in zip(entries, sizes)) / len(entries) for m in "UCG"
        }
        if not family:
            totals[arm].update({k: sum(e[k] for e in entries) for k in _WORK})
    return {"streams": len(rows), "opportunities": sum(sizes), "arms": totals,
            "interaction": _interaction(totals)}


def summarize_primary(rows):
    """Summarize one verification budget, preserving the costs' original sign."""
    summary = _rollup(rows)
    horizons = np.asarray([r["T"] for r in rows])
    rng = np.random.default_rng(_BOOTSTRAP_SEED)
    indices = rng.integers(len(rows), size=(_BOOTSTRAP_DRAWS, len(rows)))
    summary["paired"] = {
        arm: {m: _paired([r["arms"]["G_11"][m] - r["arms"][arm][m] for r in rows],
                         horizons, indices, lower=m == "C") for m in "UCG"}
        for arm in _COMPARATORS
    }
    summary["interaction"] = _paired([_interaction(r["arms"]) for r in rows], horizons, indices)
    strata = summary["strata"] = {}
    for axis in ("T", "sigma", "p_fault"):
        strata[axis] = {str(v): _rollup([r for r in rows if r[axis] == v])
                        for v in sorted({r[axis] for r in rows})}
    strata["family"] = {f: _rollup(rows, f) for f in FAMILIES}
    return summary


def primary_markdown(primary, timings):
    """Keep observed elapsed times separate from deterministic inference."""
    lines = []

    def table(header):
        lines.extend(["", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)])

    def row(*cells):
        lines.append("| " + " | ".join(map(str, cells)) + " |")

    def interval(bounds):
        return f"[{bounds[0]:.6f}, {bounds[1]:.6f}]" if bounds else "n/a"

    def p(x):
        return f"{x:.5g}" if x is not None else "n/a"

    lines.append(f"### {primary['streams']} streams and {primary['opportunities']} opportunities")
    table(("Arm", "Total U", "Total C", "Total G", "Mean U/T", "Mean C/T", "Mean G/T"))
    for arm, a in primary["arms"].items():
        row(arm, *(f"{values[m]:.6f}" for values in (a, a["macro"]) for m in "UCG"))

    lines.extend(["", "### Paired effects", "",
                  "Each contrast subtracts the named arm from G_11. Interaction is G_11 − H_10 "
                  "− F_01_scan + F_00_scan on net payoff. The mean and both 95% intervals "
                  "weight streams equally after dividing by T. The percentile bootstrap uses "
                  f"{_BOOTSTRAP_DRAWS:,} shared stream resamples with seed {_BOOTSTRAP_SEED}. "
                  "Wins and one-sided tests favor lower C and higher U, G and interaction. "
                  "The exact sign test drops ties within 1e−12 of zero in stream totals "
                  "(p = 1 for all ties). Constant samples have undefined t-test p-values. "
                  "All p-values are unadjusted."])
    table(("Comparator", "Effect", "Total", "Mean", "t CI", "Bootstrap CI", "W/T/L",
           "t p (two)", "t p (one)", "Sign p (two)", "Sign p (one)"))
    for arm, effects in (*primary["paired"].items(), ("Interaction", {"I_HV(G)": primary["interaction"]})):
        for m, s in effects.items():
            row(arm, m, f"{s['total']:.6f}", f"{s['mean']:.6f}", interval(s["t_ci95"]),
                interval(s["bootstrap_ci95"]), f"{s['wins']}/{s['ties']}/{s['losses']}",
                *(p(s[k]) for k in ("t_p_two", "t_p_one", "sign_p_two", "sign_p_one")))

    lines.extend(["", "### Work and decisions", "",
                  "Wall times are summed worker milliseconds and vary between runs. "
                  "Lag is the sum of delays over detected faults."])
    table(("Arm", "Verification ops", "Rebuilds", "Scans", "Bindings scanned",
           "Obligations reverified", "Wall ms", "Fail closed"))
    for arm, a in primary["arms"].items():
        row(arm, *(a[k] for k in _WORK[:5]), f"{sum(t[arm] for t in timings.values()):.2f}",
            a["fail_closed"])
    table(("Arm", "Reads", "Calibration only", "Early stops", "Faults detected",
           "Lag", "Affected before detection", "Abstain"))
    for arm, a in primary["arms"].items():
        row(arm, *(a[k] for k in _WORK[5:11]), a["abstain"])

    lines.extend(["", "### Work by horizon", "",
                  "Savings compare G_11 with F_01_scan_laplacian at the same horizon."])
    table(("T", "Arm", "Verification ops", "Rebuilds", "Scans", "Bindings scanned",
           "Obligations reverified", "Wall ms", "Ops saved", "Rebuilds saved"))
    for t, group in primary["strata"]["T"].items():
        scan = group["arms"]["F_01_scan_laplacian"]
        for arm in ("F_01_scan_laplacian", "G_11"):
            a = group["arms"][arm]
            row(t, arm, *(a[k] for k in _WORK[:5]), f"{timings[int(t)][arm]:.2f}",
                *(f"{1 - a[k] / scan[k]:.2%}" if arm == "G_11" and scan[k] else "—"
                  for k in _WORK[:2]))

    lines.extend(["", "### Cumulative outcomes by stratum", "",
                  "Each arm column reports U / C / G. Each axis partitions the same opportunities."])
    table(("Axis", "Level", "Opportunities", *ARMS, "I_HV(G)"))
    for axis, groups in primary["strata"].items():
        for level, group in groups.items():
            row(axis, level, group["opportunities"],
                *(" / ".join(f"{group['arms'][arm][m]:.4f}" for m in "UCG") for arm in ARMS),
                f"{group['interaction']:.4f}")
    return lines + [""]


def boundary(spec):
    """Independent, balanced reference experiment at the initial calibration epoch.

    The online arm can leave edges unobserved or buy unequal sample sizes.
    This separate diagnostic fixes n=3 and m=1 with unit spans throughout.
    Only the offline scorer knows the true target slopes.
    """
    world = World(spec)
    meter = Meter(spec.tariff)
    graph = BipartiteCalibrationGraph()
    for cell in spec.observed:
        for k in range(3):
            ref = world.reference(0, cell, k, design="boundary")
            obs, _ = meter.calibrate(0, cell, 1, ref, spec.sigma, pair=k)
            if not graph.add_observation(obs):
                raise AssertionError("Duplicate diagnostic unit")
    diagnostic = graph.diagnose_cycles()
    tau2 = 2 * spec.sigma**2
    errors = Counter()
    for cell in spec.targets:
        estimate = graph.posterior(*cell)
        # Recover the unguarded GLS contrast even for an overdispersed posterior.
        if (diagnostic.dof != 1 or not estimate.identifiable
                or not math.isclose(graph.variance(*cell), tau2 / 2, abs_tol=1e-12)):
            raise AssertionError("Invalid balanced cycle")
        ref = world.reference(0, cell, design="boundary")
        local, _ = meter.calibrate(0, cell, 1, ref, spec.sigma)
        truth = world.gains[cell[0]] + world.install[cell[1]]
        crossed = (estimate.mean - truth)**2
        fresh = (local.slope_estimate - truth)**2
        errors["crossed"] += crossed / 3
        errors["local"] += fresh / 3
        errors["guarded"] += (fresh if estimate.negative_transfer_flagged else crossed) / 3
    return dict(errors, rejected=int(not diagnostic.additivity_consistent),
                reads=len(meter.trials.receipts), cost=meter.credit.payoff().C)


def delete_asset(agent, intervention, target, source):
    """Withdraw one transferable asset. Existing purchases are never refunded."""
    graph = agent.graph
    signature = (target[1], False, None)
    if signature not in agent.index:
        signature = (target[1], True, None)
    if intervention == "binding_deletion":
        agent.forbidden = target, agent.index[signature].policy.built
    elif intervention == "dependency_deletion":
        agent.indexed = graph.incremental = False
        agent.index.clear()
        graph.blanket = None
        graph.live.clear()
        graph.verdicts.clear()
    elif intervention == "policy_deletion":
        record = agent.index.pop(signature)
        agent.bindings = [b for b in agent.bindings if b.policy != record.policy]
    elif intervention in ("calibration_deletion", "evidence_deletion"):
        removed = ({source} if intervention == "evidence_deletion" else
                   {c for c in graph.live if c[0] == target[0]})
        # An intervention is scoped to the frozen evidence. Future independent
        # units on the same cell and epoch are still admissible.
        graph._archive = [r for r in graph._archive if r.cell not in removed]
        for c in removed:
            graph._cells.pop(c)
            graph.live.pop(c)
            graph._checks.pop(c, None)
    else:
        raise ValueError("Unknown intervention")
    if intervention not in ("binding_deletion", "policy_deletion"):
        graph.snapshot = graph._fit = None
        graph._predictions.clear()
        graph._pooled_predictions.clear()


def interventions(spec):
    """Replay the same matched suffix from six independent copies of one prefix."""
    world = World(spec)
    cut = spec.T // 2
    prefix = execute(world, Controller(spec, "G_11", "restricted"), cut)
    graph = prefix.graph
    # Select a reachable held-out contrast and one contributing evidence block
    # using only the frozen public graph. The offline selector edits a copy.
    selection = deepcopy(graph)
    selection.verification_budget = None
    target = None
    for cell in world.cells[cut:cut + 3]:
        post = selection.posterior(*cell)
        if post.identifiable and not post.negative_transfer_flagged:
            target = cell
            break
    if target is None:
        target = next(c for c in spec.targets if any(r[0] == c[0] for r in graph.live))
    planner = LaplacianExperimentPlanner(selection)
    source = max(graph.live, key=lambda c: (planner.variance_reduction(target, c, 2*spec.sigma**2),
                                             c[0] == target[0], c))
    baseline = execute(world, deepcopy(prefix))
    base = baseline.finish()
    effects = {}
    for name in DELETIONS:
        clone = deepcopy(prefix)
        delete_asset(clone, name, target, source)
        result = execute(world, clone).finish()
        if clone.log[:cut] != baseline.log[:cut] or clone.cap != baseline.cap:
            raise AssertionError("Counterfactual changed prefix or budget")
        pairs = list(zip(baseline.log[cut:], clone.log[cut:], strict=True))
        effects[name] = {
            **{"delta_" + m + "_tr": base[m] - result[m] for m in "UCG"},
            "decisions_changed": sum(b["action"] != a["action"] for a, b in pairs),
            "protocols_changed": sum((b["choice"], b["reads"]) != (a["choice"], a["reads"])
                                     for a, b in pairs),
            "variance_increase": math.fsum(b["variance"] - a["variance"] for a, b in pairs),
            "extra_reads": result["N_read"] - base["N_read"],
            "fail_closed": sum(b["failed"] for _, b in pairs),
            "max_ops": result["max_ops"], "budget_violations": result["budget_violations"],
            "llm_calls": result["llm_calls"],
        }
    return dict(stream=spec.key, world=world.fingerprint, prefix=digest(prefix.log),
                cut=cut, cap=prefix.cap, target=target, source=source, effects=effects)


def _evaluate(job):
    spec, budget = job
    timing = {}
    row = run_stream(spec, budget, timings=timing)
    return row, timing


def _sensitivity(rows):
    summary = _rollup(rows)
    for name in ARMS:
        for metric in ("guard", "nonlocal", "depth2", "quarantines", "direct_pool", "gls_crossed", "cycle_complete"):
            summary["arms"][name][metric] = sum(r["arms"][name][metric] for r in rows)
    return summary


def _diagnostics(specs, pool):
    tau2 = 2 * specs[0].sigma**2
    out = {}
    for label, factor in BIASES.items():
        records = list(pool.map(boundary, [replace(s, misspec=label) for s in specs]))
        out[label] = dict(streams=len(records), n=3, m=1, tau2=tau2,
                          bias=factor * math.sqrt(tau2 / 2), mse_boundary=math.sqrt(tau2 / 2),
                          predicted_ratio=(1 + factor**2) / 2,
                          **{key: math.fsum(r[key] for r in records) / len(records)
                             for key in ("crossed", "guarded", "local")},
                          **{key: sum(r[key] for r in records) for key in ("rejected", "reads", "cost")})
    return out


def run_sweep(*, full, workers):
    """Share identical treatment cells across slices, never across arms or budgets."""
    primary_specs = streams(quick=not full)
    slices = streams(quick=True)
    designs = {"primary": primary_specs}
    treatments = {}
    if full:
        designs["quarter_span"] = [replace(s, field_span=.25) for s in primary_specs]
        for axis, levels in (("tariff", TARIFFS), ("misspec", BIASES), ("sensor", SENSORS)):
            treatments[axis] = {str(x): [replace(s, **{axis: x}) for s in slices] for x in levels}
    jobs = dict.fromkeys((s, b) for specs in designs.values() for s in specs for b in BUDGETS)
    jobs.update(dict.fromkeys((s, "generous") for levels in treatments.values()
                              for specs in levels.values() for s in specs))
    for family in FAMILIES:
        control(family)
    with threadpool_limits(limits=1), ProcessPoolExecutor(max_workers=workers) as pool:
        results = dict(zip(jobs, pool.map(_evaluate, jobs), strict=True))
        if full:
            diagnostic = _diagnostics(slices, pool)
            trials = list(pool.map(interventions, slices))

    safety = Counter(llm_calls=0, budget_violations=0)
    for (s, b), (row, _) in results.items():
        arms = row["arms"]
        if b == "generous":
            for m in "UCG":
                if abs(arms["G_11"][m] - arms["F_01_scan_laplacian"][m]) >= 1e-12:
                    raise AssertionError(f"Unmatched payoff on {s}, {m}")
        elif row["world"] != results[s, "generous"][0]["world"]:
            raise AssertionError("Unmatched world")
        for record in arms.values():
            for metric in ("llm_calls", "budget_violations"):
                safety[metric] += record[metric]
            if not math.isclose(record["G"], record["U"] - record["C"], abs_tol=1e-12):
                raise AssertionError("Invalid payoff")
    summary = dict(mode="full" if full else "quick", safety=dict(safety),
                   distinct_online_stream_budgets=len(results), arms=ARMS, matchings=MATCHINGS)
    timings = {}
    for design, specs in designs.items():
        summary[design], timings[design] = {}, {}
        for budget in BUDGETS:
            pairs = [results[s, budget] for s in specs]
            rows = [r for r, _ in pairs]
            group = summarize_primary(rows)
            group["faults"] = dict(sum((r["faults"] for r in rows), Counter()))
            group["returns"] = dict(sum((r["arms"]["G_11"]["returns"] for r in rows), Counter()))
            group["cycle_complete"] = sum(r["arms"]["G_11"]["cycle_complete"] for r in rows)
            group["nonlocal"] = sum(r["arms"]["G_11"]["nonlocal"] for r in rows)
            group["interaction_by_noise"] = {
                str(sigma): math.fsum(_interaction(r["arms"]) / r["T"] for r in rows
                                      if r["sigma"] == sigma) / sum(r["sigma"] == sigma for r in rows)
                for sigma in sorted({s.sigma for s in specs})}
            summary[design][budget] = group
            timings[design][budget] = {
                t: {a: sum(tm[a] for r, tm in pairs if r["T"] == t) for a in ARMS}
                for t in sorted({s.T for s in specs})}
    # Compact paired records allow independent verification of every primary CI.
    summary["paired_streams"] = [
        dict(stream=s.key, world=row["world"], budget=b, field_span=s.field_span,
             totals={a: [v[m] for m in "UCG"] for a, v in row["arms"].items()})
        for (s, b), (row, _) in results.items() if s in primary_specs or
        (full and s in designs["quarter_span"])]
    if full:
        summary["sensitivity"] = {
            axis: {level: _sensitivity([results[s, "generous"][0] for s in specs])
                   for level, specs in levels.items()} for axis, levels in treatments.items()}
        summary["boundary"] = diagnostic
        summary["interventions"] = {
            name: {k: (max if k == "max_ops" else sum)(row["effects"][name][k] for row in trials)
                   for k in trials[0]["effects"][name]} for name in DELETIONS}
        summary["frozen_prefixes"] = trials
        for r, s in zip(trials, slices, strict=True):
            if r["world"] != results[s, "restricted"][0]["world"]:
                raise AssertionError("Unmatched causal stream")
            for effect in r["effects"].values():
                if effect["max_ops"] > r["cap"] or effect["budget_violations"] or effect["llm_calls"]:
                    raise AssertionError("Unsafe causal replay")
    return summary, timings


def report(data, timings, elapsed, workers):
    primary = data["primary"]
    lines = [
        "# M2a crossed continual sweeps", "",
        f"The {data['mode']} run used {workers} workers and took {elapsed:.6f} s through "
        "simulation, aggregation and JSON archival. Process startup and Markdown output are excluded. "
        "Only this report contains timing observations. The JSON contains deterministic estimates.", "",
        f"The audit recorded {data['safety']['llm_calls']} live LLM calls and "
        f"{data['safety']['budget_violations']} budget violations. Every generous-budget stream "
        "passed the 1e−12 U, C and G parity checks against the full Laplacian scan. "
        "An exhausted verification allowance counts as a safe fallback, separately from violations.",
        "", "## Main findings", "",
        "| Design | Budget | ΔU/T | ΔC/T | ΔG/T | I_HV(G)/T | Interaction 95% t CI |",
        "|---|---|---|---|---|---|---|"]
    for design in ("primary", "quarter_span"):
        if design not in data:
            continue
        for budget, group in data[design].items():
            effect = group["paired"]["F_01_scan_laplacian"]
            interaction = group["interaction"]
            lo, hi = interaction["t_ci95"]
            lines.append(f"| {design} | {budget} | " +
                         " | ".join(f"{effect[m]['mean']:.6f}" for m in "UCG") +
                         f" | {interaction['mean']:.6f} | [{lo:.6f}, {hi:.6f}] |")
    lines.extend(["", "The Δ columns compare G_11 to F_01_scan_laplacian. The four-world "
                  "interaction uses the myopic F_01_scan. All entries are stream means per opportunity."])
    lines.extend(["", "### Primary interaction by noise", "",
                  "| Sensor σ | Generous I_HV(G)/T | Restricted I_HV(G)/T |", "|---|---|---|"])
    for sigma, value in primary["generous"]["interaction_by_noise"].items():
        other = primary["restricted"]["interaction_by_noise"][sigma]
        lines.append(f"| {sigma} | {value:.9f} | {other:.9f} |")
    if "quarter_span" in data:
        lines.extend(["", "The primary factorial uses unit-span references everywhere. The generous "
                      "interaction changes sign across noise levels. The quarter-span follow-up was "
                      "added during development after a negative generous result. It shortens the "
                      "available reference interval on held-out cells to "
                      "[0, 0.25] for every arm, multiplying the local slope variance by 16. "
                      "Both generous interaction intervals include zero. The acquisition results are "
                      "exploratory and do not establish an unconditional benefit from planning. "
                      "The restricted comparison also includes the cost of rebuilding policies after incomplete scans."])
    lines.extend(["", "## Protocol", "",
                  "Each missing matching selects three targets. The first half of T consists of shuffled "
                  "passes over the other six cells and the second half visits only the targets. "
                  "The schedule is known. Calibration can reach the six training cells before the cut "
                  "and all nine thereafter. Each origin uses independent SHA-256 addresses for physical "
                  "resets, process shocks, channels and reference pairs. Signed gain magnitudes are uniform "
                  "on [0.8, 1.6] and installation effects on [−0.18, 0.18], rounded to four places. "
                  "Actions can change trajectories. Buying extra reads cannot change exogenous draws.", "",
                  "Storage and queue utility is the realized sum of three rewards. Exact finite-state "
                  "tables enumerate all shocks. Only the first decision uses paid information. "
                  "Subsequent actions use pooled public totals and rewards. Traffic samples the three "
                  "equiprobable demand, capacity and spillback states with identical public N and D. "
                  "The external dual-channel detector measures q0/6 and its complement. Traffic utility "
                  "is next discharge divided by six, with zero arrivals in this one-step witness.", "",
                  "After one baseline episode, the stated fault probability is split equally between "
                  "a persistent instrument sign change and a one-episode actuator reversal. Epoch stamps "
                  "and actuator schemas announce these changes before action. Detection lag and prior "
                  "exposure therefore equal zero by design. This measures version handling and return "
                  "to original or repaired assets, without testing hidden change-point detection.", "",
                  "C charges 0.06 per newly compiled public control policy and the listed tariff per "
                  "scalar receipt. Policies are reusable across instruments with a matching action "
                  "schema except in bundle arms. Each round allows one calibration and at most two "
                  "channel reads. The local nonlinear protocol adds a third calibration scalar. "
                  "The restricted allowance is 9 + ceil(√T) verification operations per round. "
                  "One operation checks a binding certificate, a calibration record or an affected "
                  "obligation. Scans include partially completed passes. An incomplete pass discards "
                  "unverified results and allows a fresh local pair or passive action. The same "
                  "synthesis price applies if a policy cannot be verified.", "",
                  "The planner prices Gaussian slope uncertainty with the better of two binned policies "
                  "using channel zero or a channel difference. The lookup rounds gain magnitude to 0.001 "
                  "and variance to 1e−8. Unknown gains use the prior mean magnitude 1.2 for planning. "
                  "The reader uses the fitted posterior and continuous conditional VOI for the actual "
                  "second-read decision. The forecast weights scheduled visits by survival to the next "
                  "calibration break, allows a later local pair and discounts coverage overlapping the best "
                  "deferred graph experiment. This is an approximate continuation model. "
                  "The graph uses a 1e−14 planning variance for noiseless offers and exact zero in inference.", "",
                  "Matrix counts include hypothetical bridge solves. Each arm starts with the same static "
                  "control tables and an empty protocol cache. Worker timings include simulated control "
                  "and concurrent scheduling overhead. Their sum can exceed elapsed time.", ""])
    for budget, group in primary.items():
        lines.extend([f"## Primary factorial with {budget} verification", "",
                      f"G_11 completed the full observed cycle before handoff in {group['cycle_complete']} "
                      f"of {group['streams']} streams and purchased {group['nonlocal']} off-cell pairs. "
                      "Other fits may be trees or disconnected. The design balances visits, while "
                      "actual calibration sample sizes depend on ENVOI and revocations.", "",
                      f"The schedule contained {group['faults']['calibration']} gain changes and "
                      f"{group['faults']['policy']} actuator reversals. G_11 returned to "
                      f"{group['returns']['unaffected_cell']} unchanged cells after intervening faults, "
                      f"visited a changed instrument {group['returns']['repaired_instrument']} times "
                      "after a new reference purchase and resumed the original actuator schema "
                      f"{group['returns']['original_policy']} times after reversals.", ""])
        lines.extend(primary_markdown(group, timings["primary"][budget]))
    if "sensitivity" in data:
        lines.extend(sensitivity_markdown(data))
        for budget, group in data["quarter_span"].items():
            lines.extend([f"## Exploratory quarter-span factorial with {budget} verification", ""])
            lines.extend(primary_markdown(group, timings["quarter_span"][budget]))
    return "\n".join(lines).rstrip() + "\n"


def sensitivity_markdown(data):
    lines = ["## Sensitivity slices", "",
             "Each level reruns the policy on the same 36 streams at σ = 0.12, crossing all "
             "six matchings, three horizons and two fault probabilities under generous verification. "
             "Identical baseline cells are shared across slices. Tables show cumulative values. "
             "Abstention means no purchase. The JSON includes work and economic totals for every arm.", "",
             "| Axis | Level | G_11 U | C | G | Reads | Abstentions | Calibration only | Early stops | "
             "Guard flags | Direct pools | Quarantined cells | Depth-2 |",
             "|" + "---|" * 13]
    for axis, levels in data["sensitivity"].items():
        for label, group in levels.items():
            a = group["arms"]["G_11"]
            lines.append(f"| {axis} | {label} | " + " | ".join(f"{a[m]:.6f}" for m in "UCG") +
                         " | " + " | ".join(str(a[m]) for m in
                           ("N_read", "abstain", "N_cal_only", "N_adaptive_early_stops",
                            "guard", "direct_pool", "quarantines", "depth2")) + " |")
    lines.extend(["", "Inst_A pools direct instrument references. Inst_C adds an abrupt change at "
                  "handoff and a symmetric piecewise-linear response. Two endpoint references leave "
                  "the interior shape ambiguous. A reserved child buys a quarter-level reference and "
                  "the parent uses its nearest shape in the channel likelihood. Every active arm has "
                  "the same option. Counts refer to actual child probes.", "",
                  "### Theorem B and negative transfer", "",
                  "One observed edge has a slope perturbation of twice the listed absolute target bias. "
                  "The online guard count above includes flagged posterior queries and local overrides, "
                  "excluding stale-version denials. An unseen-only defect cannot be detected before a local check. "
                  "An incomplete cycle also limits protection.", "",
                  "The separate balanced audit uses fresh, metered unit-span references in the initial epoch. "
                  "Each stream buys n = 3 independent pairs per observed edge and m = 1 per target. "
                  "None enter online decisions. At τ² = 2σ² = 0.0288, crossed variance is 3τ²/(2n) = 0.0144 "
                  "and the MSE tie occurs at absolute bias 0.12. The analytic ratio divides "
                  "crossed MSE by local MSE. Empirical errors average all three targets. The guarded "
                  "estimate uses the paid local reference when the cycle test rejects at α = 0.01.", "",
                  "| Regime | Bias | Analytic ratio | Rejected / 36 | Crossed MSE | Local MSE | Guarded MSE | Reads | C |",
                  "|---|---|---|---|---|---|---|---|---|"])
    for label, d in data["boundary"].items():
        lines.append(f"| {label} | {d['bias']:.2f} | {d['predicted_ratio']:.2f} | {d['rejected']} | "
                     f"{d['crossed']:.6f} | {d['local']:.6f} | {d['guarded']:.6f} | "
                     f"{d['reads']} | {d['cost']:.2f} |")
    lines.extend(["", "## Frozen-prefix interventions", "",
                  "Each of the 36 restricted streams forks after its training half. Selection uses a "
                  "reachable held-out contrast where possible and the observed source with greatest "
                  "predicted variance reduction. The binding cut blocks one decoder-policy pair until "
                  "local repair. The evidence cut removes one source block. The calibration cut removes "
                  "the target instrument’s frozen calibration blocks. The policy cut permits recompilation. "
                  "The dependency cut expunges the index and requires a fresh scan each round.", "",
                  "Δ subtracts the intervened suffix from the factual suffix. Changes count first actions "
                  "and acquisition protocols separately. Variance and reads subtract factual from intervened. "
                  "Variance is the sum of decision-time posterior variances, using the planner prior of 2 "
                  "when no safe estimate exists. Negative extra reads can reflect abstention. All totals "
                  "preserve the same verification cap and the original prefix payments.", "",
                  "| Cut | ΔU_tr | ΔC_tr | ΔG_tr | Actions changed | Protocols changed | Variance increase | Extra reads | Fallbacks |",
                  "|---|---|---|---|---|---|---|---|---|"])
    for name, d in data["interventions"].items():
        lines.append(f"| {name} | {d['delta_U_tr']:.6f} | {d['delta_C_tr']:.6f} | "
                     f"{d['delta_G_tr']:.6f} | {d['decisions_changed']} | {d['protocols_changed']} | "
                     f"{d['variance_increase']:.6f} | {d['extra_reads']} | {d['fail_closed']} |")
    return lines + [""]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/evidence/m13_m2a_zero_llm_sweeps"))
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()
    start = perf_counter()
    data, timings = run_sweep(full=args.full, workers=args.workers)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, allow_nan=False, sort_keys=True, indent=2) + "\n"
    (args.out_dir / f"{STEM}_summary.json").write_text(payload, encoding="utf-8")
    markdown = report(data, timings, perf_counter() - start, args.workers)
    (args.out_dir / f"{STEM}_report.md").write_text(markdown, encoding="utf-8")
    print(f"{data['mode']} sweep completed in {perf_counter() - start:.6f} s")
    for budget, group in data["primary"].items():
        effect = group["paired"]["F_01_scan_laplacian"]
        print(budget, *(f"Δ{m}/T={effect[m]['mean']:.9f}" for m in "UCG"),
              f"I_HV(G)/T={group['interaction']['mean']:.9f}")
    print("Summary SHA-256", sha256(payload.encode()).hexdigest())


if __name__ == "__main__":
    main()
