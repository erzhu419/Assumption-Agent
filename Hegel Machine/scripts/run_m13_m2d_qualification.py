"""M2d paired qualification. Run with --mock for the offline preflight.

The private tape owns physics, actuator polarity, and the numerical reference.
A proposer sees only a serialization of past public evidence. Every controller
uses a separate posterior, monitor, verification queue and economic ledger.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from functools import cached_property, lru_cache
import json
import math
from pathlib import Path
from random import Random
import sys
from time import perf_counter, thread_time

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hegel_machine.cognition.m13_calibration_graph import (
    DecisionMarginCertificate, IncrementalRecertificationIndex,
)
from m13_m2d_compiler import (
    NUMBER_LIMIT, M2dProposalPackage, PublicSourceContext, build_m2d_proposer_prompt, compile_m2d_proposal,
    polynomial_bounds,
)
from m13_m2d_journal import MODELS, ArmLedger, AttemptJournal, Receipt
import run_m13_m2a_sweeps as m2a
import run_m13_unannounced_fault_benchmark as m2c


FAMILIES, INSTRUMENTS, CELLS = m2a.FAMILIES, m2a.INSTRUMENTS, m2a.CELLS
INDEX = {c: j for j, c in enumerate(CELLS)}
LAP, GRAPH, ORACLE = "F_01_inc_laplacian", "G_11", "Oracle_NoModel_Numerical"
TRACK_A = ("F_00_inc", "F_01_inc_local", LAP, "F_01_inc_margin", "H_10", GRAPH,
           "G_11_no_margin", "M0", "M3", "M4", "M4_early", "EVSI", ORACLE)
TRACK_B = (LAP, GRAPH)
STAGES = ("track_a_block1", "track_a_full", "track_b", "all")
T, PREFIX, WARMUP, OPS, REBUILD = 36, 18, 12, 15, 4
Z_CRIT = 1.96
FAULTS = ("clean", *m2c.REGIMES)
CONDITIONS = ((.06, 1.), (.06, .5), (.12, 1.), (.12, .5))


@dataclass(frozen=True)
class Root:
    index: int
    matching: int
    fault: str
    sigma: float
    target_span: float
    root_key: str

    @property
    def block(self):
        return f"block_{1 + self.index // 12}"

    @cached_property
    def targets(self):
        return tuple(zip(INSTRUMENTS, m2a.MATCHINGS[self.matching]))

    @cached_property
    def schedule(self):
        return m2c.PublicDesign(self.matching, T, self.sigma, 0., schedule_key=self.root_key).schedule()

    def span(self, cell):
        return self.target_span if cell in self.targets else 1.


# Each matching also receives all four faults. The two assignments have no
# empty fault x precision strata, even though each block has only 12 roots.
_FAULT_INDEX = (2, 1, 3, 2, 0, 3, 3, 0, 1, 0, 2, 1, 0, 2, 0, 3, 1, 0, 1, 3, 2, 1, 3, 2)
ROOTS = tuple(Root(j, j % 6, FAULTS[k], *CONDITIONS[(j + j // 12) % 4],
                   f"m2d_qual_v2_root_{j:02d}") for j, k in enumerate(_FAULT_INDEX))


def world_for(root, fork):
    if root.fault == "clean" and fork != "clean":
        raise ValueError("Clean controls have only the clean fork")
    regime = root.fault if root.fault != "clean" else m2c.REGIMES[0]
    return m2c.World(m2c.Stream(root.matching, T, root.sigma, regime, fork, root.root_key))


@dataclass(frozen=True, slots=True)
class Estimate:
    slope: float
    variance: float
    span: float


def reference_variance(sigma, span):
    if span not in (.5, 1.) or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Invalid reference design")
    return 2 * sigma**2 / span**2


def acquire(read_reference, sigma, span):
    variance = reference_variance(sigma, span)
    low, high = read_reference(0.), read_reference(span)
    return Estimate((high - low) / span, variance, span)


def planner_variance(sigma, span):
    return reference_variance(sigma, span)


def slope_z(fresh, old):
    if fresh.span != old.span:
        raise AssertionError("Diagnostic reference span changed")
    return abs(fresh.slope - old.slope) / math.sqrt(fresh.variance + old.variance)


def check_spans(acquisition, planner, diagnostic, scorer):
    if acquisition not in (.5, 1.) or not acquisition == planner == diagnostic == scorer:
        raise AssertionError("Reference span mismatch across acquisition, planner, diagnosis and scoring")


def valid_install(fresh, true_slope, sigma, span):
    variance = reference_variance(sigma, span)
    if fresh.span != span or not math.isclose(fresh.variance, variance):
        raise AssertionError("Scorer received inconsistent reference precision")
    return fresh.slope * true_slope > 0 and abs(fresh.slope - true_slope) <= 3 * math.sqrt(variance)


def preflight_spans():
    """Exercise both sides of the scorer cutoff before reserving any proposal."""
    for sigma, span in CONDITIONS:
        fresh = acquire(lambda level: .25 + 1.25 * level, sigma, span)
        var = 2 * sigma**2 / span**2
        old = Estimate(1., var, span)
        check_spans(fresh.span, span, old.span, span)
        if (fresh.slope != 1.25 or not math.isclose(planner_variance(sigma, span), var)
                or not math.isclose(slope_z(fresh, old), .25 / math.sqrt(2 * var))
                or not valid_install(fresh, 1.25 + 2.99 * math.sqrt(var), sigma, span)
                or valid_install(fresh, 1.25 + 3.01 * math.sqrt(var), sigma, span)):
            raise AssertionError("Inconsistent reference precision")


def _features(family, span, measured=True):
    # Initial public total is constant within each of the three families.
    return dict(step=0, previous=-1, total=10 if family == "Fam_C" else 20,
                has_measurement=measured, span=span)


def public_source_history(root, family):
    """Balanced prior observations on a unit bench, independent of every online draw."""
    env = m2a.ENVS[family]
    rows = []
    for k in range(18):
        address = (root.root_key, "public_source_history_v2", family, k)
        physics = m2a.digest(*address, "physics")
        device = m2a.AdditiveCrossedInstrument(
            1., installation_offset=0., sigma=root.sigma, seed=m2a.digest(*address, "channels"))
        action = k % 3
        if family == "Fam_C":
            state = Random(m2a.digest(physics, "initial")).choice(m2a.WITNESS.states)
            device.start_episode(state.q[0] / state.q_scale)
            plant = env(state, seed=physics)
        else:
            plant = env(device, seed=physics)
        z = device.read_channel(0) - device.read_channel(1)
        if family == "Fam_C":
            total = plant.step(action + 1)[1]
        else:
            continuation = m2a.control(family)[2]
            history, total, command = (), Fraction(0), action
            while True:
                view, reward, done = plant.step(command)
                total += reward
                if done:
                    break
                history += ((command, view["total"], reward),)
                command = continuation[history]
        rows.append((action, round(float(total), 5), round(z, 5)))
    return tuple(rows)


def _source_rows(context):
    """Measured public observations with the applicable features at collection."""
    bench = _features(context.family_id, 1.)
    for action, reward, z in context.historical_source_evidence:
        yield action, reward, z, bench
    for _, action, public, reward, z in context.source_evidence_summary:
        if z is not None:
            yield action, reward, z, public


@dataclass(frozen=True)
class Warmup:
    contexts: dict
    observations: tuple
    actions: tuple
    rewards: tuple
    reads: int


def warmup(world, root):
    """Two complete source cycles precede even the earliest possible intervention."""
    evidence = defaultdict(list)
    observations, actions, rewards = [], [], []
    for t in range(WARMUP):
        cell = world.cells[t]
        family = cell[1]
        span = root.span(cell)
        fresh = acquire(world.reference(t, cell), root.sigma, span)
        read, rollout = world.episode(t)
        diff = read(0) - read(1)
        z = diff / fresh.slope if abs(fresh.slope) >= .05 else None
        action = len(evidence[family]) % 3
        reward = rollout(action)
        evidence[family].append((t, action, _features(family, span, z is not None), reward, z))
        observations.append((cell, fresh))
        actions.append(action)
        rewards.append(reward)
    schedule = tuple((t, *cell) for t, cell in enumerate(world.cells))
    contexts = {f: PublicSourceContext(f, schedule, tuple(evidence[f]), root.target_span,
                                       historical_source_evidence=public_source_history(root, f))
                for f in FAMILIES}
    return Warmup(contexts, tuple(observations), tuple(actions), tuple(rewards), 4 * WARMUP)


class Tape:
    """Immutable exogenous draws, reused only within a root and fork.

    Calls to these readers are charged even when another replay has already
    sampled that address. Utility lookup and continuation stay on this side.
    """
    def __init__(self, root, world):
        self.root, self.world = root, world
        self.channels = lru_cache(None)(self._channels)
        self.reference = lru_cache(None)(self._reference)
        self.reward = lru_cache(None)(self._reward)
        self.numerical = lru_cache(None)(self._numerical)

    def _channels(self, t):
        read, _ = self.world.episode(t)
        return read(0), read(1)

    def _reference(self, t, cell, pair, span):
        return acquire(self.world.reference(t, cell, pair), self.root.sigma, span)

    def _reward(self, t, action):
        return self.world.episode(t)[1](action)

    def installation(self, t, cell, fresh):
        truth = self.world.gain(t, cell[0]) + self.world.install[cell[1]]
        return valid_install(fresh, truth, self.root.sigma, self.root.span(cell))

    def _numerical(self, t, estimate, raw):
        """Private numerical reference with the same noisy, purchased channel pair."""
        family = self.world.cells[t][1]
        posterior = m2c.posterior_for(family, raw, estimate.slope, estimate.variance, self.root.sigma)
        return int(np.argmax(posterior @ m2a.control(family)[1]))


@dataclass(frozen=True)
class Rights:
    planner: str
    early: bool
    margin: bool
    priority: bool
    monitor: str
    indexed: bool


def rights(arm, track="A"):
    if arm not in (TRACK_A if track == "A" else TRACK_B):
        raise ValueError("Unknown arm")
    passive = arm in ("F_00_inc", "H_10")
    planner = "passive" if passive else "local" if arm == "F_01_inc_local" else "crossed"
    evsi = arm in (GRAPH, "G_11_no_margin", "EVSI")
    early = evsi or arm in ("M4_early", "F_01_inc_margin") or track == "B"
    margin = arm in ("F_01_inc_margin", GRAPH) or track == "B"
    monitor = "none" if passive or arm in ("M0", ORACLE) else "evsi" if evsi else "threshold"
    return Rights(planner, early, margin, margin, monitor, arm.startswith(("G_", "H_")))


# Project cell means through the additive instrument/family incidence matrix.
# Disconnected components carry independent diffuse offsets, which cancel
# exactly for every identifiable contrast.
_DESIGN = np.array([[float(i == a) for a in INSTRUMENTS] +
                    [-float(f == b) for b in FAMILIES] for i, f in CELLS])


@lru_cache(maxsize=512)
def _projection(weights, local):
    x = np.eye(9) if local else _DESIGN
    normal = x.T @ (np.asarray(weights)[:, None] * x)
    inverse = np.linalg.pinv(normal, hermitian=True)
    projection = x @ inverse @ x.T
    null = np.eye(len(normal)) - inverse @ normal
    covariance = projection + 2. * x @ null @ x.T
    return projection, (covariance + covariance.T) / 2


class Calibration:
    """Independent-pair GLS. Rebuild only on topology changes or revocations."""
    def __init__(self, observations, local):
        self.local = local
        self.weights = np.zeros(9)
        self.totals = np.zeros(9)
        self.version = 0
        for cell, obs in observations:
            j = INDEX[cell]
            self.weights[j] += 1 / obs.variance
            self.totals[j] += obs.slope / obs.variance
        self.rebuild()

    def rebuild(self):
        projection, self.cov = _projection(tuple(self.weights), self.local)
        self.mu = projection @ self.totals
        self.version += 1

    def invalidate(self, instrument, wipe=False):
        for j, cell in enumerate(CELLS):
            if wipe or cell[0] == instrument:
                self.weights[j] = self.totals[j] = 0.
        self.rebuild()

    def update(self, cell, obs):
        j = INDEX[cell]
        self.weights[j] += 1 / obs.variance
        self.totals[j] += obs.slope / obs.variance
        col = self.cov[:, j]
        if col[j] > 1.:  # newly connected contrast
            self.rebuild()
        else:
            scale = col / (col[j] + obs.variance)
            self.mu = self.mu + scale * (obs.slope - self.mu[j])
            self.cov = self.cov - np.outer(scale, col)
            self.version += 1

    def get(self, cell, span):
        j = INDEX[cell]
        return Estimate(float(self.mu[j]), max(0., float(self.cov[j, j])), span)


def normal_split(mean, sd, thresholds, values):
    """Exact Gaussian integral of successive constant pieces, including both tails."""
    if sd == 0:
        return values[sum(mean >= x for x in thresholds)]
    terms = []
    left = -math.inf
    for right, value in zip((*thresholds, math.inf), values):
        a, b = (left - mean) / sd, (right - mean) / sd
        mass = math.erfc(a / math.sqrt(2)) - math.erfc(b / math.sqrt(2)) if a > 0 else (
            math.erfc(-b / math.sqrt(2)) - math.erfc(-a / math.sqrt(2)))
        terms.append(.5 * value * mass)
        left = right
    return math.fsum(terms)


class Planner:
    """Price a new pair against all remaining public uses of the contracted policy.

    For empirical latent z, Yx-Yy = g*z + noise. Conditional on the current
    GLS state the decoded contrast has variance (z² Pjj + 2 sigma²)/mu_j².
    Integrate the certified action (or passive fallback) before and after each
    rank-one covariance update. No hidden reward or gain enters the forecast.
    """
    def __init__(self, contexts, spans, sigma, packages):
        self.sigma, self.spans = sigma, spans
        self.noise = np.array([planner_variance(sigma, spans[c]) for c in CELLS])
        self.profiles = {}
        for f, package in packages.items():
            if not package:
                continue
            samples = tuple(z for _, _, z, _ in _source_rows(contexts[f])) or (0.,)
            for s in set(spans.values()):
                public = _features(f, s)
                cuts, _ = package.intervals(public)
                crossings = package.score_crossings(public)
                profile = []
                for z in samples:
                    scores = package.scores(z, public)
                    profile.append((z, tuple(score - scores[package.passive_action] for score in scores)))
                self.profiles[f, s] = (cuts, profile, package.coefficients(public),
                                       package.passive_action, crossings)
        self.cache = {}
        self.last_version = None

    @staticmethod
    @lru_cache(maxsize=4096)
    def _certified_intervals(coefficients, passive, cuts, crossings, mean, se):
        """Partition decoded z by every possible change in the strict certificate."""
        radius = Z_CRIT * se
        lo_factor = abs(mean) / (abs(mean) + radius)
        hi_factor = abs(mean) / (abs(mean) - radius)
        # Both signs of z and mean give the same two band endpoints, up to order.
        edges = set(cuts)
        for c in crossings:
            edges.update((c / lo_factor, c / hi_factor))
        edges = sorted(edges)
        thresholds, actions = [], []
        for a, b in zip([-math.inf, *edges], [*edges, math.inf]):
            if math.isinf(a):
                z = 0. if math.isinf(b) else b - max(1., abs(b))
            elif math.isinf(b):
                z = a + max(1., abs(a))
            else:
                z = (a + b) / 2
            # A winning tangency blocks deployment, a tie between losers does not.
            bounds = polynomial_bounds(coefficients, z, mean, se, Z_CRIT)
            action = bounds.action if bounds.certified else passive
            if not actions or action != actions[-1]:
                if actions:
                    thresholds.append(a)
                actions.append(action)
        return tuple(thresholds), tuple(actions)

    def value(self, j, mean, variance):
        cell = CELLS[j]
        profile = cell[1], self.spans[cell]
        key = (profile, mean, variance)
        if key not in self.cache:
            se = math.sqrt(variance)
            if abs(mean) <= max(.05, Z_CRIT * se) or profile not in self.profiles:
                return 0.
            cuts, samples, coefficients, passive, crossings = self.profiles[profile]
            edges, actions = self._certified_intervals(coefficients, passive, cuts, crossings, mean, se)
            value = sum(normal_split(z, math.sqrt(z*z*variance + 2*self.sigma**2)/abs(mean),
                                     edges, tuple(gains[a] for a in actions))
                        for z, gains in samples) / len(samples)
            self.cache[key] = max(0., value - .06)  # two channel reads
        return self.cache[key]

    def select(self, state, cell, remaining):
        """Choose the most valuable calibration edge, including the option to wait."""
        here = INDEX[cell]
        if state.cov[here, here] > 1. or abs(state.mu[here]) < .05:
            return cell
        # The covariance update is independent of the outcome. For a fixed
        # posterior, only the remaining visit counts change between rounds.
        if self.last_version != (state, state.version):
            self.last_version = state, state.version
            self.benefits = {}
        visits = Counter(INDEX[c] for c in remaining)
        best, choice = .06, None
        for k in (here,) if state.local else range(9):
            if k not in self.benefits:
                denom = state.cov[k, k] + self.noise[k]
                values = self.benefits[k] = {}
                for j in visits:
                    reduction = float(state.cov[j, k]**2 / denom)
                    if reduction > 1e-12:
                        mean, var = float(state.mu[j]), float(state.cov[j, j])
                        values[j] = (self.value(j, mean, max(0., var - reduction))
                                     - self.value(j, mean, var))
            gain = sum(visits[j] * v for j, v in self.benefits[k].items())
            if gain > best:
                best, choice = gain, CELLS[k]
        return choice


@dataclass
class Task:
    cell: tuple
    package: M2dProposalPackage
    signal: float
    public: dict
    certificate: DecisionMarginCertificate | None = None
    anchor: tuple | None = None
    posterior_version: int = -1

    @cached_property
    def dependencies(self):
        return tuple(dict.fromkeys((*self.package.dependencies, *self.cell)))

    def priority_gain(self, estimate):
        """Integrate benefit over fallback at D/g thresholds and the pole g=0."""
        g = estimate.slope
        if abs(g) < .05:
            return 0.
        scores = self.package.scores(self.signal / g, self.public)
        cuts, actions = self.package.intervals(self.public)
        edges = sorted({0., *(self.signal / c for c in cuts if c)})
        gains = []
        for a, b in zip([-math.inf, *edges], [*edges, math.inf]):
            x = b - 1 if math.isinf(a) else a + 1 if math.isinf(b) else (a + b) / 2
            j = sum(self.signal / x >= c for c in cuts) if x else 0
            gains.append(max(0., scores[actions[j]] - scores[self.package.passive_action]))
        return normal_split(g, math.sqrt(estimate.variance), edges, gains)

    def reconstruct(self, pending, estimate):
        g, se = estimate.slope, math.sqrt(estimate.variance)
        self.anchor = None
        if abs(g) <= max(.05, Z_CRIT * se):
            return replace(pending, status="REVOKED")
        z = self.package.decode(self.signal, 0., g)
        bounds = self.package.bounds(z, g, se, self.public, z_crit=Z_CRIT)
        if not bounds.certified:
            return replace(pending, status="REVOKED")
        self.anchor = (self.signal, g, se, bounds)
        return replace(pending, status="CERTIFIED", action_id=str(bounds.action),
                       margin=bounds.margin, uncertainty_bound=bounds.uncertainty_bound,
                       # The additive contrast has unit absolute derivative
                       # at its two endpoints. GLS covariance couples the fit.
                       sensitivity_by_dep={d: bounds.sensitivity if d in self.cell else 0.
                                           for d in pending.dependencies},
                       second_order_coeff=bounds.second_order_coeff)

    def renew(self, estimate, ids):
        """D'/g' = D/(g' D/D'). Transport slope and SE back to the proven interval."""
        if not self.anchor or not self.signal or abs(estimate.slope) <= .05:
            return False
        signal, g, se, bounds = self.anchor
        scale = signal / self.signal
        delta = abs(scale * estimate.slope - g)
        new_se = abs(scale) * math.sqrt(estimate.variance)
        if not scale or delta + Z_CRIT * new_se > Z_CRIT * se:
            return False
        # Containment keeps each rival's derivative bounds valid. The limiting
        # rival can change after transport, so compare each gap with its own drop.
        renewed = []
        for r in bounds.rivals:
            margin = r.margin - r.sensitivity * delta - .5 * r.curvature * delta**2
            bound = .5 * Z_CRIT * r.sensitivity * new_se
            if not margin > 2 * bound:
                return False
            renewed.append((margin, bound))
        margin, bound = min(renewed, key=lambda pair: pair[0] - 2 * pair[1])
        old = self.certificate
        self.certificate = replace(old, margin=margin, uncertainty_bound=bound,
                                   posterior_ids=ids, version=old.version + 1)
        return True


class Verifier:
    """One measured decision per cell. Reprice pending work on each boundary."""
    def __init__(self, access, ledger, budget):
        self.access, self.ledger, self.budget = access, ledger, budget
        self.tasks = {}
        self.by_premise = defaultdict(set)
        self.versions = Counter()
        self.ops = self.max_ops = self.invalid = self.checks = self.deployments = 0
        self.queued = self.peak_pending = 0

    def spend(self, cost=1):
        if self.budget is not None and self.ops + cost > self.budget:
            return False
        self.ops += cost
        self.max_ops = max(self.max_ops, self.ops)
        self.ledger.verification_ops += cost
        return True

    def ids(self, task, state):
        return {d: f"{d}/{self.versions[d]}/gls/{state.version}" for d in task.dependencies}

    def revoke(self, dependency):
        self.versions[dependency] += 1
        if self.access.indexed:
            affected = tuple(self.by_premise[dependency])
        else:
            affected = tuple(c for c, task in self.tasks.items() if dependency in task.dependencies)
        for c in affected:
            task = self.tasks.pop(c)
            if self.access.indexed:
                for d in task.dependencies:
                    self.by_premise[d].discard(c)

    def decide(self, cell, package, raw, public, state, spans):
        signal = raw[0] - raw[1]
        target = self.tasks.get(cell)
        if not target or target.package is not package or target.public != public:
            if self.access.indexed and target:
                for d in target.dependencies:
                    self.by_premise[d].discard(cell)
            target = self.tasks[cell] = Task(cell, package, signal, public)
        target.signal = signal
        queue = IncrementalRecertificationIndex()
        pending = {}
        for c, task in self.tasks.items():
            old = task.certificate
            if c != cell and old and task.posterior_version == state.version:
                continue
            if self.access.indexed and task.posterior_version == -1:
                for d in task.dependencies:
                    self.by_premise[d].add(c)
            task.posterior_version = state.version
            ids = self.ids(task, state)
            estimate = state.get(c, spans[c])
            if self.access.margin and old and old.status == "CERTIFIED" and self.spend():
                self.checks += 1
                if task.renew(estimate, ids):
                    self.ledger.renewals_saved += 1
                    continue
            task.certificate = None
            gain = task.priority_gain(estimate) if self.access.priority else 0.
            deps = task.dependencies
            key = "/".join(c)
            record = DecisionMarginCertificate(
                key, "pending", 0., deps, 0., dict.fromkeys(deps, 0.), 0.,
                expected_regret=0., revalidation_cost=float(REBUILD), posterior_ids=ids,
                status="NEEDS_RECERTIFICATION", eligibility_gain=gain)
            pending[key] = (task, estimate)
            queue.register(record)
        self.queued += len(pending)
        self.peak_pending = max(self.peak_pending, len(pending))

        def revalidate(record):
            task, estimate = pending[record.cert_id]
            return task.reconstruct(record, estimate)

        limit = None if self.budget is None else (self.budget - self.ops) // REBUILD
        done = queue.drain_priority_queue(revalidate, budget_ops=limit)
        for key in done:
            pending[key][0].certificate = queue.certificates[key]
        if not self.spend(REBUILD * len(done)):
            raise AssertionError("Recertification queue overspent")
        self.ledger.full_recertifications += len(done)
        cert = target.certificate
        if not cert or cert.status != "CERTIFIED":
            return None
        g = state.get(cell, spans[cell]).slope
        if (cert.posterior_ids != self.ids(target, state) or cert.margin <= 2 * cert.uncertainty_bound
                or abs(g) < .05 or int(cert.action_id) != package.action(package.decode(*raw, g), public)):
            self.invalid += 1
            return None
        self.deployments += 1
        return int(cert.action_id)


@dataclass(frozen=True)
class Proposal:
    receipt: Receipt
    package: M2dProposalPackage | None
    fallback_reason: str | None

    @property
    def first_pass_valid(self):
        return self.package is not None and self.fallback_reason is None


def propose(journal, track, root, model, arm, context, revision=False):
    tag = "revision" if revision else context.family_id
    owner = "A" if track == "canary" else track
    key = f"{owner}_{root.index:02d}_{model}_{arm}_{tag}"
    prompt = build_m2d_proposer_prompt(context)
    if any(word in prompt for word in ("root_key", "m2d_qual_root", "m2d_qual_v2_root",
                                       "schedule_key", "onset", "fault",
                                       "abrupt", "gradual", "hidden_policy", root.root_key)):
        raise AssertionError("Private material in public prompt")
    receipt = journal.propose(key, prompt, model, track=track)
    reason = receipt.status
    if receipt.status == "ok":
        try:
            return Proposal(receipt, compile_m2d_proposal(receipt.proposal, context), None)
        except ValueError as exc:
            reason = str(exc)
            # The only mechanical repair is a numeric constant instead of
            # its expression string. Never synthesize a missing score.
            policy = receipt.proposal.get("policy")
            if isinstance(policy, dict) and any(type(v) in (int, float) for v in policy.values()):
                normalized = {k: str(v) if type(v) in (int, float) else v for k, v in policy.items()}
                try:
                    package = compile_m2d_proposal(dict(receipt.proposal, policy=normalized), context)
                    return Proposal(receipt, package, "revalidated_numeric_constant")
                except ValueError:
                    pass
    return Proposal(receipt, None, reason)


class Revision:
    """Only a primary trajectory can spend the arm's one revision slot."""
    def __init__(self, journal, root, model, arm):
        self.args = journal, "B", root, model, arm
        self.proposal = self.trigger = None

    def conditional(self, primary, t, context):
        recent = context.revision_context["observed_recent_transitions"]
        if recent and recent[-1][0] > t:
            raise ValueError("Revision includes an unobserved transition")
        trigger = t, build_m2d_proposer_prompt(context)
        if self.trigger is None and primary:
            self.proposal = propose(*self.args, context, revision=True)
            self.trigger = trigger
        # A replay cannot borrow a proposal conditioned on a different history.
        return self.proposal if self.trigger == trigger else None


class Monitor(m2c.MechanismMonitor):
    """The diagnostic loss is determined by the contracted scores alone."""
    def __init__(self, packages, contexts):
        super().__init__(.03)
        self.loss = {}
        for f, package in packages.items():
            if package:
                scores = [package.scores(z, public) for _, _, z, public in _source_rows(contexts[f])]
                self.loss[f] = sum(abs(row[0] - row[2]) for row in scores) / max(1, len(scores))

    def wrong_command_loss(self, family):
        return self.loss.get(family, 0.)

    def worth_pair(self, t, cell, remaining, z_res, policy_llr, cusum, envelope, persistent, old,
                   *, innovation=False):
        self.update(cell, z_res, policy_llr, envelope, innovation, cusum=cusum)
        alarm = m2c.Alarm(t, cell, (old.slope, old.variance), "public",
                          (policy_llr,) if persistent else None, shortfall_evidence=cusum)
        return self.offer(alarm, remaining) is not None


def _residual_scale(package, context):
    errors = [(reward - package.scores(z, public)[action])**2
              for action, reward, z, public in _source_rows(context)]
    rmse = math.sqrt(math.fsum(errors) / len(errors)) if errors else .4
    return max(.15, min(1., 1.2 * rmse))


def _persists(package, fresh, raw, action, reward, public):
    if abs(fresh.slope) < .05:
        return False
    scores = package.scores(package.decode(*raw, fresh.slope), public)
    nominal, alternative = scores[action], scores[2 - action]
    return (nominal > alternative + .1 and reward < nominal
            and abs(alternative - reward) < abs(nominal - reward))


class Replay:
    """An arm owns its observer state and can only spend against its own budget."""
    def __init__(self, tape, warm, proposals, arm, budget, revision, primary):
        self.tape, self.warm, self.arm = tape, warm, arm
        self.budget, self.revision, self.primary = budget, revision, primary
        self.access = rights(arm, "B" if revision else "A")
        self.schedule, self.sigma = tape.world.cells, tape.root.sigma
        self.spans = {c: tape.root.span(c) for c in CELLS}
        self.state = Calibration(warm.observations, self.access.planner == "local")
        self.ledger = ArmLedger(N_read=warm.reads)
        self.verify = Verifier(self.access, self.ledger, budget)
        self.failures = Counter()
        self.cusum_inst, self.cusum_fam = Counter(), Counter()
        self.policy_llr, self.policy_hits = Counter(), Counter()
        self.packages, self.polarity = {}, dict.fromkeys(FAMILIES, False)
        self.actions, self.rewards = list(warm.actions), list(warm.rewards)
        self.recent = defaultdict(list)
        self.pre_checks, self.repairs = [], []
        self.innovation = None
        self.requests = []
        self.diagnostics = self.calibrations = self.channel_pairs = 0
        self.revised = False
        self.initial = {f: p.package for f, p in proposals.items()} if arm != ORACLE else {}
        if arm != ORACLE:
            for family, result in proposals.items():
                self.consume(family, result)
            for family, result in proposals.items():
                if result.fallback_reason == "V_decoder failed":
                    self.revise(WARMUP, family, {})
                    break
        self.refresh()

    def consume(self, family, result):
        self.requests.append(result.receipt.request_id)
        self.ledger.charge(result.receipt)
        # One admission check, plus a second pass for normalized constants.
        if not self.verify.spend(1 + int(result.fallback_reason == "revalidated_numeric_constant")):
            self.failures["admission_budget"] += 1
            self.packages[family] = None
            return
        if result.fallback_reason:
            self.failures[result.fallback_reason] += 1
        self.packages[family] = result.package

    def refresh(self):
        # Horizontal transport retains one family policy node and a binding
        # from each installation. Flat arms materialize a cell-indexed table.
        if self.access.indexed:
            self.bindings = {c: c[1] for c in CELLS}
        else:
            self.bindings = {c: self.packages.get(c[1]) for c in CELLS}
        self.sigma_r = {f: _residual_scale(p, self.warm.contexts[f])
                        for f, p in self.packages.items() if p}
        self.planner = Planner(self.warm.contexts, self.spans, self.sigma, self.packages)
        self.monitor = Monitor(self.packages, self.warm.contexts) if self.access.monitor == "evsi" else None

    def revise(self, t, family, evidence):
        if self.revision and not self.revised:
            public = dict(evidence, observed_recent_transitions=self.recent[family])
            context = replace(self.warm.contexts[family], revision_context=public)
            result = self.revision.conditional(self.primary, t, context)
            if result:
                self.revised = True
                self.consume(family, result)
                self.verify.revoke(family)
                return True
        return False

    def reference(self, t, cell, pair):
        self.ledger.N_read += 2
        self.calibrations += 1
        span = self.spans[cell]
        fresh = self.tape.reference(t, cell, pair, span)
        check_spans(fresh.span, self.planner.spans[cell], span, self.tape.root.span(cell))
        if not math.isclose(self.planner.noise[INDEX[cell]], fresh.variance):
            raise AssertionError("Planned precision differs from purchased pair")
        return fresh

    def reset(self, dependency):
        wipe = self.arm == "M3"
        if wipe or dependency in INSTRUMENTS:
            self.state.invalidate(dependency, wipe)
        if wipe:
            self.verify.tasks.clear()
            self.verify.by_premise.clear()
            for counts in (self.cusum_inst, self.cusum_fam, self.policy_llr, self.policy_hits):
                counts.clear()
            self.polarity = dict.fromkeys(FAMILIES, False)
        elif dependency in INSTRUMENTS:
            self.cusum_inst[dependency] = 0.
        else:
            self.clear_family(dependency)
        self.verify.revoke(dependency)

    def clear_family(self, family):
        self.cusum_fam[family] = self.policy_llr[family] = 0.
        self.policy_hits[family] = 0

    def observe(self, cell, scores, action, reward):
        """Update the shared public shortfall and reversal tests once per measured outcome."""
        if scores is None:
            return 0., False
        instrument, family = cell
        sd = self.sigma_r[family]
        nominal, alternative = scores[action], scores[2 - action]
        z_res = max(-4., min(4., (nominal - reward) / sd))
        for counts, key in ((self.cusum_inst, instrument), (self.cusum_fam, family)):
            counts[key] = max(0., counts[key] + z_res - .5)
        if action == 1:
            return z_res, False
        raw_llr = ((reward - nominal)**2 - (reward - alternative)**2) / (2 * sd**2)
        llr = max(-4., min(4., raw_llr))
        self.policy_llr[family] = max(0., self.policy_llr[family] + llr)
        support = llr > .25 and nominal > alternative + .1 and reward < nominal
        if not self.policy_llr[family]:
            self.policy_hits[family] = 0
        elif support:
            self.policy_hits[family] += 1
        return z_res, support and self.policy_llr[family] >= 3. and self.policy_hits[family] >= 2

    def diagnose(self, t, cell, envelope, z_res=0., persistent=False, *, early=False,
                 raw=None, action=None, reward=None, public=None):
        """Use one independently addressed pair. No private target or onset test."""
        # Keep the observation intact for revision even when the early check
        # has already used this round's opportunity to act on it.
        alarm = envelope and (early or not self.access.early)
        instrument, family = cell
        cusum = self.cusum_inst[instrument], self.cusum_fam[family]
        innovation = not early and cell == self.innovation
        post_alarm = not early and (innovation or persistent or max(cusum) > 3.5)
        if self.access.monitor == "none" or not (alarm or post_alarm):
            return
        boundary = t if early else t + 1
        old = self.state.get(cell, self.spans[cell])
        if self.monitor and not self.monitor.worth_pair(
                t, cell, self.schedule[boundary:], z_res, self.policy_llr[family], cusum,
                alarm, persistent, old, innovation=innovation):
            return
        if not self.verify.spend():
            self.failures["diagnostic_budget"] += 1
            return
        self.diagnostics += 1
        fresh = self.reference(t, cell, 1 if early else 2)
        if cell == self.innovation:
            self.innovation = None
        if slope_z(fresh, old) > m2c.REFERENCE_Z:
            self.reset(instrument)
            self.clear_family(family)
            self.repairs.append((t, boundary, cell, "calibration", fresh))
        elif not early and persistent:
            self.check_policy(t, cell, fresh, raw, action, reward, public, z_res, envelope)
        self.state.update(cell, fresh)

    def check_policy(self, t, cell, fresh, raw, action, reward, public, z_res, envelope):
        family = cell[1]
        if not _persists(self.packages[family], fresh, raw, action, reward, public):
            self.policy_llr[family] = 0.
            self.policy_hits[family] = 0
            return
        self.reset(family)
        if self.revise(t, family, {"residual_z": z_res, "envelope_violation": envelope}):
            self.refresh()
        else:
            self.polarity[family] = not self.polarity[family]
        installed = self.packages[family], self.polarity[family]
        self.repairs.append((t, t + 1, cell, "policy", installed))

    def reversal_installed(self, cell, installed=None):
        """Compare effective commands to the shifted source contract at installation."""
        f = cell[1]
        old = self.initial[f]
        new, polarity = installed if installed is not None else (self.packages[f], self.polarity[f])
        if old is None or new is None:
            return False

        def command(action):
            return 2 - action if polarity else action

        fallback = command(new.passive_action)
        if fallback != 2 - old.passive_action:
            return False

        def winner(coeffs, z):
            zf = Fraction(z)
            fc = [tuple(Fraction(v) for v in row) for row in coeffs]
            for i in range(3):
                if all(
                    (fc[i][0] - fc[j][0]) + zf * ((fc[i][1] - fc[j][1]) + (fc[i][2] - fc[j][2]) * zf) > 0
                    for j in range(3) if j != i
                ):
                    return i
            return None

        # Only the scorer sees the latent support. Noise can take decoded z
        # outside [-1, 1], so cover both tails of the compiler's numeric domain.
        support = {2*x - 1 for x in m2a.control(f)[0]}
        changed = False
        for span in {s for c, s in self.spans.items() if c[1] == f}:
            view = _features(f, span)
            old_coeffs = old.coefficients(view)
            new_coeffs = new.coefficients(view)
            cuts = set(old.score_crossings(view)) | set(new.score_crossings(view))
            points = sorted({-NUMBER_LIMIT, NUMBER_LIMIT, *(x for x in cuts if abs(x) < NUMBER_LIMIT)})
            # Probe the open intervals separately from latent support. Equivalent
            # score scalings can round the same crossing to adjacent floats.
            probes = support.copy()
            for a, b in zip(points, points[1:]):
                midpoint = (a+b)/2
                if a < midpoint < b:
                    probes.add(midpoint)
            for z in probes:
                before = winner(old_coeffs, z)
                after = winner(new_coeffs, z)
                if before is None or after is None:
                    if before != after:
                        return False
                    continue
                if command(after) != 2 - before:
                    return False
                changed |= before != command(after) or old.passive_action != fallback
        return changed

    def measured(self, t, cell, package):
        _, family = cell
        # The last source cycle closes each observed edge with a paid pair.
        # Subsequent offers are priced jointly over the remaining literal schedule.
        edge = cell if t < PREFIX else self.planner.select(self.state, cell, self.schedule[t:])
        if edge and self.verify.spend():
            fresh = self.reference(t, edge, 0)
            # As in M2c, quarantine an inconsistent planned pair before it
            # contaminates the fit. Only an independent diagnostic can repair it.
            old = self.state.get(edge, self.spans[edge])
            if self.access.monitor != "none" and slope_z(fresh, old) > m2c.REFERENCE_Z:
                self.innovation = edge
            else:
                self.state.update(edge, fresh)
        span = self.spans[cell]
        estimate = self.state.get(cell, span)
        if self.arm != ORACLE and self.planner.value(INDEX[cell], estimate.slope, estimate.variance) <= 0.:
            return package.passive_action, None
        self.channel_pairs += 1
        self.ledger.N_read += 2
        raw = self.tape.channels(t)
        if self.arm == ORACLE:
            return self.tape.numerical(t, estimate, raw), None
        envelope = m2c.outside_envelope(raw, (0., .15, .35, .5, .65, .85, 1.),
                                        (estimate.slope, estimate.variance), self.sigma)
        if self.access.early:
            self.pre_checks.append(t)
            self.diagnose(t, cell, envelope, early=True)
            estimate = self.state.get(cell, span)
        public = _features(family, span)
        action = self.verify.decide(cell, package, raw, public, self.state, self.spans)
        if action is None:
            self.failures["uncertified_or_deferred"] += 1
            action = package.passive_action
        z = scores = None
        if abs(estimate.slope) >= .05:
            z = package.decode(*raw, estimate.slope)
            scores = package.scores(z, public)
        return action, (envelope, scores, z, raw, public)

    def step(self, t):
        if t != WARMUP:
            self.verify.ops = 0
        cell = self.schedule[t]
        family = cell[1]
        notice = self.tape.world.notice(t)
        if notice:
            self.reset(notice.target)
            if notice.kind == "policy":
                self.polarity[notice.target] = True
        binding = self.bindings[cell]
        package = self.packages[binding] if self.access.indexed else binding
        evidence = None
        if package is None and self.arm != ORACLE:
            action = 1
            self.verify.spend()
            self.failures["safe_default"] += 1
        elif self.access.planner == "passive":
            action = package.action(None)
        else:
            action, evidence = self.measured(t, cell, package)
        command = 2 - action if self.polarity[family] else action
        reward = self.tape.reward(t, command)
        self.actions.append(command)
        self.rewards.append(reward)
        if self.innovation and (self.innovation != cell or not evidence):
            self.diagnose(t, self.innovation, False)
        if evidence and self.access.monitor != "none":
            envelope, scores, z, raw, public = evidence
            if self.revision and not self.revised:
                view = dict(public, has_measurement=z is not None)
                self.recent[family].append((t, command, view, reward, z))
            z_res, persistent = self.observe(cell, scores, action, reward)
            self.diagnose(t, cell, envelope, z_res, persistent,
                          raw=raw, action=action, reward=reward, public=public)
        self.innovation = None

    def finish(self):
        # All comparisons with simulator truth occur after the final action.
        world, v = self.tape.world, self.verify
        hits = []
        successful = False
        for t, boundary, cell, kind, value in self.repairs:
            if boundary >= T or not world.affected(t, cell) or world.kind != kind:
                continue
            successful = (self.reversal_installed(cell, value) if kind == "policy"
                          else self.tape.installation(boundary, cell, value))
            if successful:
                hits.append(boundary)
        return dict(**self.ledger.as_dict(math.fsum(self.rewards)), actions=self.actions,
                    request_ids=self.requests, fallback_reason=dict(self.failures),
                    pre_action_checks=self.pre_checks, diagnostic_pairs=self.diagnostics,
                    reference_pairs=self.calibrations, channel_pairs=self.channel_pairs, repairs=len(self.repairs),
                    valid_installations=len(hits), successful_installation=successful,
                    recovery_lag=min(hits)-world.onset if hits else None,
                    max_ops=v.max_ops, scalar_margin_checks=v.checks, queued=v.queued,
                    peak_pending=v.peak_pending, certified_deployments=v.deployments,
                    invalid_certified_deployments=v.invalid, transfer_U=math.fsum(self.rewards[PREFIX:]))


def _campaign(journal, roots, track, workers, rows, results, timing):
    """Batch independent initial requests. Replay in a fixed order across worker counts."""
    if not roots:
        return
    arms = TRACK_A if track == "A" else TRACK_B
    owners = ("shared",) if track != "B" else TRACK_B
    families = FAMILIES[:1] if track == "canary" else FAMILIES
    tapes, warm = {}, {}
    for root in roots:
        forks = ("clean",) if root.fault == "clean" or track == "canary" else (
            "unannounced", "clean", "announced")
        group = tapes[root] = {s: Tape(root, world_for(root, s)) for s in forks}
        if len({t.world.fingerprint for t in group.values()}) != 1:
            raise AssertionError("Forks differ in their exogenous inputs")
        warm[root] = warmup(group["clean"].world, root)

    def dispatch(job):
        root, model, owner, family = job
        return propose(journal, track, root, model, owner, warm[root].contexts[family])

    jobs = [(root, model, owner, f) for root in roots for model in journal.models
            for owner in owners for f in families]
    if track == "A" and roots[0].index == 0 and journal.canary_models:
        if journal.canary_models != set(journal.models) or not all(
                _healthy(dispatch((roots[0], model, "shared", families[0]))) for model in journal.models):
            raise RuntimeError("Canary incomplete or failed. Block 1 was not released")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        initial = dict(zip(jobs, pool.map(dispatch, jobs)))
    results.extend((root.index, proposal) for (root, _, _, _), proposal in initial.items())
    if track == "canary":
        return
    for root in roots:
        for model in journal.models:
            for arm in arms:
                owner = "shared" if track == "A" else arm
                proposals = {f: initial[root, model, owner, f] for f in families}
                revision = Revision(journal, root, model, arm) if track == "B" else None
                primary = True
                for fork, tape in tapes[root].items():
                    for budget in (OPS, None):
                        wall, cpu = perf_counter(), thread_time()
                        run = Replay(tape, warm[root], proposals, arm, budget, revision, primary)
                        for t in range(WARMUP, T):
                            run.step(t)
                        elapsed = dict(cpu_sec=thread_time()-cpu, wall_sec=perf_counter()-wall)
                        timing.append(elapsed)
                        if not journal.mock:
                            run.ledger.cpu_sec, run.ledger.wall_sec = elapsed.values()
                        rows.append(dict(root=root.index, model=model, arm=arm, track=track, fork=fork,
                                         budget=budget, **run.finish()))
                        primary = False
                if revision and revision.proposal:
                    results.append((root.index, revision.proposal))


def _healthy(proposal):
    receipt = proposal.receipt
    return (receipt.status == "ok" and receipt.cli_model_bound and proposal.first_pass_valid
            and receipt.completed_turns == 1 and not receipt.incomplete_usage
            and (receipt.returned_model is None
                 or receipt.returned_model.lower() == receipt.requested_model.lower()))


def _audit(physical, rows, results):
    ids = {r["request_id"] for r in physical["receipts"]}
    used = {key for row in rows for key in row["request_ids"]}
    requested = {p.receipt.request_id for _, p in results}
    missing = (used | requested) - ids
    unmatched = (requested ^ used) if rows else set()
    return dict(leaks=sum(r["tool_activity"] for r in physical["receipts"]),
                model_mismatches=physical["model_mismatches"],
                invalid_certified_deployments=sum(r["invalid_certified_deployments"] for r in rows),
                lost_receipts=physical["lost_receipts"] + len(missing),
                budget_violations=physical["budget_violations"] + sum(
                    (r["budget"] is not None and r["max_ops"] > r["budget"])
                    or r["N_LLM"] > (3 if r["track"] == "A" else 4) for r in rows),
                unaccounted_attempts=physical["unaccounted_attempts"] + abs(
                    physical["physical_attempts"] - physical["billed_attempts"])
                + len(unmatched) + len(results) - len(requested))


def _gate_one(results, audit):
    block = [p for i, p in results if i < 12 and p.receipt.track == "A"]
    by_model = Counter(p.receipt.requested_model for p in block)
    valid = sum(p.first_pass_valid for p in block)
    usable = sum(p.package is not None for p in block)
    return dict(expected=72, attempted=len(block), by_model=dict(by_model),
                first_pass_valid=valid, usable=usable,
                minimum_first_pass=65, minimum_usable=69, **audit,
                passed=by_model == dict.fromkeys(MODELS, 36) and valid >= 65 and usable >= 69
                and not any(audit.values()))


def _scorecard(track, rows, physical, audit):
    """Paired estimates use one primary fork per root. Report shadow results separately."""
    sample = [r for r in rows if r["track"] == track]
    arms = TRACK_A if track == "A" else TRACK_B
    totals, paired, recovery = [], [], []
    for model in MODELS:
        for budget in (OPS, None):
            subset = [r for r in sample if r["model"] == model and r["budget"] == budget]
            if not subset:
                continue
            lookup = {(r["root"], r["fork"], r["arm"]): r for r in subset}
            primary = [(i, fork) for i, fork, arm in lookup if arm == GRAPH and
                       fork == ("clean" if ROOTS[i].fault == "clean" else "unannounced")]
            hidden = [i for i, fork in primary if fork == "unannounced"]
            for arm in arms:
                selected = [lookup[i, fork, arm] for i, fork in primary]
                fields = ("U", "C", "G", "transfer_U", "C_tok", "N_LLM", "N_read", "verification_ops",
                          "full_recertifications", "renewals_saved", "certified_deployments",
                          "repairs", "valid_installations", "successful_installation")
                totals.append(dict(model=model, arm=arm, budget=budget, n=len(selected),
                                   **{k: sum(r[k] for r in selected) for k in fields}))
                if hidden:
                    recovered = [lookup[i, "unannounced", arm]["recovery_lag"] for i in hidden
                                 if lookup[i, "unannounced", arm]["successful_installation"]]
                    recovery.append(dict(
                        model=model, arm=arm, budget=budget, fault_roots=len(hidden),
                        recovered=len(recovered),
                        mean_lag=sum(recovered) / len(recovered) if recovered else None,
                        false_repair_roots=sum(lookup[i, "clean", arm]["repairs"] > 0 for i, _ in primary),
                        mean_hiddenness_cost=math.fsum(lookup[i, "announced", arm]["G"]
                                                       - lookup[i, "unannounced", arm]["G"]
                                                       for i in hidden) / len(hidden)))
                if arm == GRAPH:
                    continue

                def delta(i, fork, field="G"):
                    return lookup[i, fork, GRAPH][field] - lookup[i, fork, arm][field]

                paired.append(dict(model=model, budget=budget, comparator=arm, n=len(selected),
                                   **{f"mean_delta_{k}": math.fsum(delta(i, f, k) for i, f in primary)
                                      / len(primary) for k in ("G", "U", "C", "verification_ops",
                                                               "transfer_U", "full_recertifications")},
                                   wins=sum(delta(i, f) > 0 for i, f in primary),
                                   fault_did=(math.fsum(delta(i, "unannounced") - delta(i, "clean")
                                                        for i in hidden)/len(hidden) if hidden else None)))
    n = physical["by_track"].get(track, 0)
    expected = {(r.index, f, a, m, b) for r in ROOTS for f in
                (("clean",) if r.fault == "clean" else m2c.FORKS)
                for a in arms for m in MODELS for b in (OPS, None)}
    actual = {(r["root"], r["fork"], r["arm"], r["model"], r["budget"]) for r in sample}
    complete = actual == expected and len(actual) == len(sample) and (
        n == 144 if track == "A" else 288 <= n <= 384)
    integrity = complete and not any(audit.values())
    # The supplied qualification contract has no effect-size or statistical
    # cutoff for Gate 2 or 3. Preserve that distinction in machine-readable form.
    return dict(track=track, attempts=n, complete=complete, integrity_passed=integrity, recovery=recovery,
                attempt_cap=144 if track == "A" else 384, expected_replays=len(expected),
                observed_replays=len(sample),
                passed=False if not integrity else None,
                status=("incomplete" if not complete else "failed" if not integrity
                        else "awaiting_scientific_thresholds"), totals=totals, paired=paired)


def _report(summary, prefix):
    gate, physical = summary["gate_1"], summary["physical_ledger"]
    mode = "offline mock" if summary["mock"] else "live"
    lines = [f"# M2d qualification ({mode})", "",
             f"Stage `{summary['stage']}` used {physical['physical_attempts']} reservations "
             f"and {physical['live_calls']} live calls.",
             f"The CLI reported {physical['completed_turns']} completed turns, "
             f"{physical['extra_turns']} extra turns and "
             f"{physical['total_transport_retries']} transport retries.",
             "Attempt counts measure CLI reservations. Provider billing for retries is unknown. "
             "Token limits are checked on reported usage.", ""]
    if summary["canary"] is not None:
        lines.extend([f"Canary health check {'passed' if summary['canary']['passed'] else 'failed'}.", ""])
    lines.extend(["## Gate 1", "",
                  f"Block 1 has {gate['first_pass_valid']}/72 first-pass valid (minimum 65) and "
                  f"{gate['usable']}/72 usable packages (minimum 69).",
                  f"Gate 1 {'passed' if gate['passed'] else 'incomplete' if gate['attempted'] < 72 else 'failed'}.",
                  "", "| Safety check | Count |", "|---|---:|"])
    lines.extend(f"| {key.replace('_', ' ')} | {value} |" for key, value in summary["audit"].items())
    for j in (2, 3):
        card = summary[f"gate_{j}"]
        lines.extend(["", f"## Gate {j} (Track {card['track']})", "",
                      f"Status is {card['status'].replace('_', ' ')}. "
                      f"Recorded {card['attempts']}/{card['attempt_cap']} physical attempts "
                      f"and {card['observed_replays']}/{card['expected_replays']} replays.", ""])
        if card["paired"]:
            lines.extend(["Each row compares G_11 with a matched arm on the primary fork. "
                          "Positive differences favor G_11 for utility and net payoff.", "",
                          "| Model | Ops | Comparator | Roots | Mean ΔU | Mean ΔC | Mean ΔG | Wins |",
                          "|---|---:|---|---:|---:|---:|---:|---:|"])
            for r in card["paired"]:
                lines.append(f"| {r['model']} | {r['budget'] or 'unlimited'} | {r['comparator']} | "
                             f"{r['n']} | {r['mean_delta_U']:.5f} | {r['mean_delta_C']:.5f} | "
                             f"{r['mean_delta_G']:.5f} | {r['wins']} |")
    lines.extend(["", "Primary cost is 0.20 per proposal plus 0.03 per scalar read. "
                  "Token cost and verification work are reported separately.",
                  "No statistical pass thresholds were supplied for Gates 2 and 3.",
                  f"Per-replay CPU and wall times are in {prefix}_timing.json in ledger order. "
                  "Mock summaries zero these fields for deterministic comparison."])
    return "\n".join(lines) + "\n"


def run_qualification(out_dir, *, stage, mock, models=MODELS, workers=4, canary=False, root_count=None):
    preflight_spans()
    if stage not in STAGES or workers < 1:
        raise ValueError("Invalid qualification stage or worker count")
    if root_count is not None and (not mock or not 1 <= root_count <= 24):
        raise ValueError("Reduced campaigns are for offline smoke tests only")
    out = Path(out_dir)
    assignment = [dict(**asdict(r), block=r.block) for r in ROOTS]
    roots = ROOTS[:root_count]
    models = tuple(models)
    if canary:
        stage = "canary"
    elif len(roots) >= 12 and (stage != "track_b" or not mock) and set(models) != set(MODELS):
        raise ValueError("Gate 1 requires both qualification models")
    directory = out / "journal"
    with AttemptJournal(directory, stage=stage, models=models, assignment=assignment, mock=mock) as journal:
        rows, results, timing = [], [], []

        def batch(selected, track):
            _campaign(journal, selected, track, workers, rows, results, timing)

        def checkpoint():
            safety = _audit(journal.physical_ledger(), rows, results)
            if stage != "track_b" and len(roots) < 12:  # Reduced offline smoke tests only.
                return not any(safety.values())
            return _gate_one(results, safety)["passed"]

        if canary:
            batch(roots[:1], "canary")
        elif stage == "track_b":
            # Recompute the checkpoint from the sealed journal.
            # Track B can replay but never dispatch a missing Track A request.
            prior_a = sum(r.track == "A" for r in journal.attempts.values())
            if prior_a or not mock:
                if prior_a < 72:
                    raise RuntimeError("Track B requires the completed Gate 1 journal")
                batch(ROOTS[:12], "A")
            if not prior_a or checkpoint():
                batch(roots, "B")
        else:
            batch(roots[:12], "A")
            if stage != "track_a_block1" and checkpoint():
                batch(roots[12:], "A")
                if stage == "all" and checkpoint():
                    batch(roots, "B")
        physical = journal.physical_ledger()
        audit = _audit(physical, rows, results)
        health = None
        if canary:
            health = dict(passed=len(results) == len(models) and not any(audit.values())
                          and all(_healthy(p) for _, p in results))
        summary = dict(stage=stage, mock=mock, models=list(models), canary=health,
                       assignment=assignment, audit=audit, physical_ledger=physical,
                       counterfactual_arm_ledger=rows,
                       proposals=[dict(request_id=p.receipt.request_id, root=i,
                                       first_pass_valid=p.first_pass_valid,
                                       normalized=p.fallback_reason == "revalidated_numeric_constant",
                                       usable=p.package is not None, fallback_reason=p.fallback_reason)
                                  for i, p in results],
                       gate_1=_gate_one(results, audit), gate_2=_scorecard("A", rows, physical, audit),
                       gate_3=_scorecard("B", rows, physical, audit))
        # Preserve bit-reproducibility of mock results. Timings follow ledger row order.
        prefixes = [f"m2d_{stage}" + (f"_{models[0]}" if len(models) == 1 else "")]
        if stage == "all" and len(roots) == len(ROOTS) and len(models) == 2:
            prefixes.append("m2d_qualification")
        encoded = json.dumps(summary, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
        durations = json.dumps(timing, allow_nan=False) + "\n"
        for prefix in prefixes:
            (out / f"{prefix}_timing.json").write_text(durations)
            (out / f"{prefix}_summary.json").write_text(encoded)
            (out / f"{prefix}_report.md").write_text(_report(summary, prefix), encoding="utf-8")
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--canary", action="store_true")
    args = parser.parse_args(argv)
    summary = run_qualification(args.out_dir, stage=args.stage, models=args.models.split(","),
                                mock=args.mock, workers=args.workers, canary=args.canary)
    print(json.dumps(dict(stage=summary["stage"], attempts=summary["physical_ledger"]["physical_attempts"],
                          canary=summary["canary"], gate_1=summary["gate_1"]), sort_keys=True))
    if args.canary:
        return int(not summary["canary"]["passed"])
    return int(any(summary["audit"].values()) or (
        summary["gate_1"]["attempted"] == 72 and not summary["gate_1"]["passed"]))


if __name__ == "__main__":
    sys.exit(main())
