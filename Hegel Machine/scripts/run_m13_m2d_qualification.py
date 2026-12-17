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
    mock_m2d_proposal, polynomial_bounds,
)
from m13_m2d_journal import MODELS, ArmLedger, AttemptJournal, Receipt, SealedTrackA
import run_m13_m2a_sweeps as m2a
import run_m13_unannounced_fault_benchmark as m2c


FAMILIES, INSTRUMENTS, CELLS = m2a.FAMILIES, m2a.INSTRUMENTS, m2a.CELLS
INDEX = {c: j for j, c in enumerate(CELLS)}
LAP, GRAPH, ORACLE = "F_01_inc_laplacian", "G_11", "Oracle_NoModel_Numerical"
TRACK_A = ("F_00_inc", "F_01_inc_local", LAP, "F_01_inc_margin", "H_10", GRAPH,
           "G_11_no_margin", "M0", "M3", "M4", "M4_early", "EVSI", ORACLE)
TRACK_B = (LAP, GRAPH)
RIDGE = "PublicRidge_G11"
CONTROLS = ("F_01_inc_evsi", "F_01_inc_margin_scope_veto", "G_11_current_only", RIDGE)
PUBLIC_SUPPORTS = {
    "Fam_A": (0., .15, .35, .5, .65, .85, 1.),
    "Fam_B": (0., .15, .35, .5, .65, .85, 1.),
    "Fam_C": (0., .5, 5/6, 1.),
}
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
    current_only: bool = False
    scope_veto: bool = False


def rights(arm, track="A"):
    if track == "A" and arm in CONTROLS:
        if arm == "F_01_inc_evsi":
            return replace(rights(GRAPH), indexed=False)
        if arm == "F_01_inc_margin_scope_veto":
            return replace(rights("F_01_inc_margin"), scope_veto=True)
        if arm == "G_11_current_only":
            return replace(rights(GRAPH), current_only=True, margin=False, priority=False)
        return rights(GRAPH)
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
        candidates = set(crossings)
        # The numerical verifier treats a nearly zero minimum as ambiguous,
        # even when the exact polynomial has no real crossing.
        for i, row in enumerate(coefficients):
            for other in coefficients[:i]:
                a, b, c = (x-y for x, y in zip(row, other))
                if c and abs(a - b*b/(4*c)) <= 1e-9 * (1 + abs(a)):
                    candidates.add(-b / (2*c))
        for c in candidates:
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
        self.blocked_current = self.background_ops = 0
        self.diagnostic_reserve = 0

    def spend(self, cost=1, *, reserve=0):
        if self.budget is not None and self.ops + cost + reserve > self.budget:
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
        if self.access.current_only:
            self.tasks.clear()
            self.by_premise.clear()
        target = self.tasks.get(cell)
        if not target or target.package is not package or target.public != public:
            if self.access.indexed and target:
                for d in target.dependencies:
                    self.by_premise[d].discard(cell)
            target = self.tasks[cell] = Task(cell, package, signal, public)
        target.signal = signal
        queue = IncrementalRecertificationIndex()
        pending = {}

        # The current decision has a deadline now. Only cached signals compete
        # for the residual budget by eligibility gain.
        def prepare(task, reserve=0):
            c = task.cell
            old = task.certificate
            if c != cell and old and task.posterior_version == state.version:
                return None
            if self.access.indexed and task.posterior_version == -1:
                for d in task.dependencies:
                    self.by_premise[d].add(c)
            task.posterior_version = state.version
            ids = self.ids(task, state)
            estimate = state.get(c, spans[c])
            if self.access.margin and old and old.status == "CERTIFIED" and self.spend(reserve=reserve):
                self.checks += 1
                if task.renew(estimate, ids):
                    self.ledger.renewals_saved += 1
                    return None
            task.certificate = None
            gain = task.priority_gain(estimate) if self.access.priority else 0.
            deps = task.dependencies
            key = "/".join(c)
            record = DecisionMarginCertificate(
                key, "pending", 0., deps, 0., dict.fromkeys(deps, 0.), 0.,
                expected_regret=0., revalidation_cost=float(REBUILD), posterior_ids=ids,
                status="NEEDS_RECERTIFICATION", eligibility_gain=gain)
            return record, estimate

        current = prepare(target)
        if current:
            if self.spend(REBUILD):
                self.ledger.full_recertifications += 1
                target.certificate = target.reconstruct(*current)
            else:
                self.blocked_current += 1
        after_current = self.ops
        # Preserve the current round's possible post-action diagnostics.
        reserve = self.diagnostic_reserve
        for c, task in self.tasks.items():
            if c != cell and (work := prepare(task, reserve)):
                record, estimate = work
                pending[record.cert_id] = (task, estimate)
                queue.register(record)
        queued = int(bool(current)) + len(pending)
        self.queued += queued
        self.peak_pending = max(self.peak_pending, queued)

        def revalidate(record):
            task, estimate = pending[record.cert_id]
            return task.reconstruct(record, estimate)

        limit = None if self.budget is None else max(0, self.budget - self.ops - reserve) // REBUILD
        done = queue.drain_priority_queue(revalidate, budget_ops=limit)
        for key in done:
            pending[key][0].certificate = queue.certificates[key]
        if not self.spend(REBUILD * len(done)):
            raise AssertionError("Recertification queue overspent")
        self.ledger.full_recertifications += len(done)
        self.background_ops += self.ops - after_current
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
    normalization_attempted: bool = False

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
            policy = receipt.proposal.get("policy") if isinstance(receipt.proposal, dict) else None
            if isinstance(policy, dict) and any(type(v) in (int, float) for v in policy.values()):
                normalized = {k: str(v) if type(v) in (int, float) else v for k, v in policy.items()}
                try:
                    package = compile_m2d_proposal(dict(receipt.proposal, policy=normalized), context)
                    return Proposal(receipt, package, "revalidated_numeric_constant", True)
                except ValueError:
                    return Proposal(receipt, None, reason, True)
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
        self.V_diag = 0.
        self.refit(packages, contexts)

    def refit(self, packages, contexts):
        self.loss = {}
        for f, package in packages.items():
            if package:
                scores = [package.scores(z, public) for _, _, z, public in _source_rows(contexts[f])]
                self.loss[f] = sum(abs(row[0] - row[2]) for row in scores) / max(1, len(scores))

    def wrong_command_loss(self, family):
        return self.loss.get(family, 0.)

    def worth_pair(self, t, cell, remaining, z_res, policy_llr, cusum, envelope, persistent, old,
                   *, innovation=False, revision_cost=0.):
        self.update(cell, z_res, policy_llr, envelope, innovation, cusum=cusum)
        alarm = m2c.Alarm(t, cell, (old.slope, old.variance), "public",
                          (policy_llr,) if persistent else None, shortfall_evidence=cusum)
        return self.offer(alarm, remaining, revision_cost) is not None

    def offer(self, alarm, remaining, revision_cost=0.):
        """Binary-test EVSI, including negative offers for the abstention audit."""
        instrument, family = alarm.cell
        pi = self.filters[alarm.cell].pi
        measurement = math.fsum(self.wrong_command_loss(f) for i, f in remaining if i == instrument)
        decision = self.wrong_command_loss(family) * sum(f == family for _, f in remaining)

        def saving(mechanism, outcome, exposure):
            # Relative to KEEP, repair saves exposure on a correct diagnosis
            # and loses it on any other state. Integrate joint branch mass.
            mass = math.fsum(p * self.outcomes[k][outcome] for k, p in pi.items())
            correct = pi[mechanism] * self.outcomes[mechanism][outcome]
            return exposure * max(0., 2 * correct - mass)

        value = saving("measurement_change", 1, measurement)
        if alarm.policy_evidence:
            value += saving("decision_change", 0, decision)
        self.V_diag = value - 2 * self.price - pi["decision_change"] * revision_cost
        return replace(alarm, evsi=self.V_diag) if self.V_diag > 0 else None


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
    def __init__(self, tape, warm, proposals, arm, budget, revision, primary, *,
                 force_alarm=None, withhold_revision=False):
        self.tape, self.warm, self.arm = tape, warm, arm
        self.budget, self.revision, self.primary = budget, revision, primary
        self.access = rights(arm, "B" if revision else "A")
        self.schedule, self.sigma = tape.world.cells, tape.root.sigma
        self.spans = {c: tape.root.span(c) for c in CELLS}
        self.supports = PUBLIC_SUPPORTS
        self.state = Calibration(warm.observations, self.access.planner == "local")
        self.ledger = ArmLedger(N_read=warm.reads)
        self.verify = Verifier(self.access, self.ledger, budget)
        self.deployments = []
        self.zero_ref_first_visits = 0
        self.declines = []
        self.force_alarm = force_alarm
        self.forced = False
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
        self.proposals, self.withhold_revision = proposals, withhold_revision
        self.revision_lifecycle = []
        self.revision_attempted = self.revision_admitted = self.revision_installed = 0
        self.revision_declined_no_future_use = self.revision_deferred_budget = 0
        self.revision_action = self.revision_status = self.install_boundary = None
        self.monitor = None
        self.initial = {f: p.package for f, p in proposals.items()} if arm != ORACLE else {}
        if arm != ORACLE:
            for family, result in proposals.items():
                self.consume(family, result)
            for family, result in proposals.items():
                if result.fallback_reason == "V_decoder failed":
                    self.revise(WARMUP, family, {}, pre_action=True)
                    break
        if not self.revision_installed:
            self.refresh()

    def consume(self, family, result, *, reserved=False):
        if self.arm != RIDGE:
            self.requests.append(result.receipt.request_id)
            self.ledger.charge(result.receipt)
        # One admission check, plus a second pass for normalized constants.
        normalized = result.normalization_attempted or result.fallback_reason == "revalidated_numeric_constant"
        cost = int(not reserved) + int(normalized)
        if cost and not self.verify.spend(cost):
            if reserved:
                raise AssertionError("Reserved admission was unavailable")
            self.failures["admission_budget"] += 1
            self.packages[family] = None
            return False
        if result.fallback_reason:
            self.failures[result.fallback_reason] += 1
        if result.package is None:
            self.packages.setdefault(family, None)
            return False
        self.packages[family] = result.package
        return True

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
        if self.monitor:
            self.monitor.refit(self.packages, self.warm.contexts)
        elif self.access.monitor == "evsi":
            self.monitor = Monitor(self.packages, self.warm.contexts)

    def revise(self, t, family, evidence, *, pre_action=False):
        if not self.revision or self.revised:
            return False
        boundary = t if pre_action else t + 1
        visits = sum(f == family for _, f in self.schedule[boundary:])
        event = dict(t=t, family=family, remaining_visits=visits)
        if not visits:
            self.revision_declined_no_future_use += 1
            self.revision_lifecycle.append(dict(event, status="declined_no_future_use"))
            return False
        if self.verify.budget is not None and self.verify.ops + 2 > self.verify.budget:
            self.revision_deferred_budget += 1
            self.revision_lifecycle.append(dict(event, status="deferred_admission_budget"))
            return False
        if self.withhold_revision:
            # Reconstruct the no-installation branch without consulting a journal.
            if (boundary, family) == self.withhold_revision:
                self.revised = True
            return False
        public = dict(evidence, observed_recent_transitions=self.recent[family])
        incumbent = self.packages[family]
        if incumbent:
            public.update(incumbent_policy=dict(incumbent.policy),
                          incumbent_passive_action=incumbent.passive_action)
        context = replace(self.warm.contexts[family], revision_context=public)
        # Each replay owns its verifier. Hold two slots across synchronous
        # dispatch, billing the second only when normalization was necessary.
        if self.primary and not self.verify.spend():
            raise AssertionError("Admission reservation failed before dispatch")
        result = self.revision.conditional(self.primary, t, context)
        if result is None:  # No matching primary trigger for this shadow.
            if self.primary:
                raise AssertionError("Primary revision returned no receipt")
            return False
        self.revised = True
        self.revision_attempted = 1
        if not self.consume(family, result, reserved=self.primary):
            self.revision_status = "attempted_rejected"
            self.revision_lifecycle.append(dict(event, status="failed_validation"))
            return False
        self.revision_admitted = self.revision_installed = 1
        self.revision_action = result.package.revision_action
        self.revision_status = "installed"
        self.install_boundary = boundary, family
        self.revision_lifecycle.append(dict(event, status="installed", action=self.revision_action))
        self.verify.revoke(family)
        self.clear_family(family)
        self.refresh()
        return True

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
        remaining = self.schedule[boundary:]
        direct = sum(i == instrument or f == family for i, f in remaining)
        if self.access.scope_veto and not direct:
            return
        old = self.state.get(cell, self.spans[cell])
        force = False
        if self.monitor and not self.monitor.worth_pair(
                t, cell, remaining, z_res, self.policy_llr[family], cusum,
                alarm, persistent, old, innovation=innovation,
                revision_cost=.20 if self.revision and not self.revised and persistent else 0.):
            event = dict(t=t, cell=cell, early=early, remaining_direct_visits=direct,
                         V_diag=self.monitor.V_diag,
                         prefix_reads=self.ledger.N_read, prefix_ops=self.ledger.verification_ops,
                         decline_reason="nonpositive_evsi" if direct else "no_direct_visits")
            self.declines.append(event)
            if self.force_alarm != event:
                return
            force = True
        if not self.verify.spend():
            self.failures["diagnostic_budget"] += 1
            return
        self.forced |= force
        self.diagnostics += 1
        fresh = self.reference(t, cell, 1 if early else 2)
        if cell == self.innovation:
            self.innovation = None
        if slope_z(fresh, old) > m2c.REFERENCE_Z:
            self.reset(instrument)
            self.clear_family(family)
            if self.monitor:
                self.monitor.filters.pop(cell, None)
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
        if self.revision:
            if not self.revise(t, family, {"residual_z": z_res, "envelope_violation": envelope}):
                return
        else:
            self.reset(family)
            self.polarity[family] = not self.polarity[family]
        if self.monitor:
            self.monitor.filters.pop(cell, None)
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

        def winner(fc, z):
            zf = Fraction(z)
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
            old_coeffs = old.exact_coefficients(view)
            new_coeffs = new.exact_coefficients(view)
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
        envelope = m2c.outside_envelope(raw, self.supports[family],
                                        (estimate.slope, estimate.variance), self.sigma)
        if self.access.early:
            self.pre_checks.append(t)
            self.diagnose(t, cell, envelope, early=True)
            estimate = self.state.get(cell, span)
        public = _features(family, span)
        self.verify.diagnostic_reserve = (int(self.access.monitor != "none")
                                          + int(self.innovation is not None and self.innovation != cell))
        action = self.verify.decide(cell, package, raw, public, self.state, self.spans)
        if action is None:
            self.failures["uncertified_or_deferred"] += 1
            action = package.passive_action
        else:
            self.deployments.append((t, package, raw, public, estimate, action))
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
        pairs_before = self.calibrations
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

        if t >= PREFIX and cell not in self.schedule[PREFIX:t] and self.calibrations == pairs_before:
            self.zero_ref_first_visits += 1

    def _revision_outcome(self):
        """Score the installed suffix against retaining the incumbent on the same tape."""
        if self.install_boundary is None:
            return dict(post_revision_U=None, post_revision_incumbent_U=None,
                        post_revision_stale_regret=None, post_revision_valid=False)
        start, family = self.install_boundary
        keep = Replay(self.tape, self.warm, self.proposals, self.arm, self.budget,
                      self.revision, False, withhold_revision=self.install_boundary)
        for t in range(WARMUP, T):
            keep.step(t)
        if keep.actions[:start] != self.actions[:start]:
            raise AssertionError("Incumbent counterfactual diverged before installation")
        actual = math.fsum(self.rewards[start:])
        baseline = math.fsum(keep.rewards[start:])
        stale = None
        if self.tape.world.spec.variant == "unannounced":
            # As in Gate 2, stale regret compares matched announced and hidden
            # utilities. A shadow can only reuse the exact original trigger.
            root = self.tape.root
            announced = Replay(Tape(root, world_for(root, "announced")), self.warm, self.proposals,
                               self.arm, self.budget, self.revision, False)
            for t in range(WARMUP, T):
                announced.step(t)
            stale = math.fsum(announced.rewards[start:]) - actual
        return dict(post_revision_U=actual, post_revision_incumbent_U=baseline,
                    post_revision_stale_regret=stale, post_revision_valid=actual >= baseline,
                    post_revision_family_U=math.fsum(self.rewards[t] for t in range(start, T)
                                                     if self.schedule[t][1] == family))

    def _certificate_audit(self):
        """Offline only. Re-decode the purchased signal using the realized gain."""
        world = self.tape.world
        outside = changed = inside = unusable = 0
        for t, package, raw, public, estimate, action in self.deployments:
            i, f = self.schedule[t]
            truth = world.gain(t, i) + world.install[f]
            missed = abs(truth - estimate.slope) > Z_CRIT * math.sqrt(estimate.variance)
            outside += int(missed)
            if abs(truth) <= 1e-8:
                unusable += 1
                continue
            differs = package.action((raw[0] - raw[1]) / truth, public) != action
            changed += int(differs)
            inside += int(differs and not missed)
        return dict(gain_outside=outside, true_gain_disagreement=changed,
                    in_interval_disagreement=inside, unusable_true_gain=unusable,
                    empirical_gain_coverage=1 - outside / len(self.deployments) if self.deployments else None)

    def finish(self):
        # All comparisons with simulator truth occur after the final action.
        world, v = self.tape.world, self.verify
        hits = []
        successful = exact = False
        conclusive = correct = unaffected = collateral = 0
        for t, boundary, cell, kind, value in self.repairs:
            # Count cell bindings, not posterior version changes due to GLS.
            axis = 0 if kind == "calibration" else 1
            for other in CELLS:
                if not world.affected(t, other):
                    unaffected += 1
                    collateral += int(self.arm == "M3" or other[axis] == cell[axis])
            conclusive += int(boundary < T)
            if kind == "policy":
                exact = self.reversal_installed(cell, value)
            if boundary >= T or not world.affected(t, cell) or world.kind != kind:
                continue
            correct += 1
            successful = exact if kind == "policy" else self.tape.installation(boundary, cell, value)
            if successful:
                hits.append(boundary)
        return dict(**self.ledger.as_dict(math.fsum(self.rewards)), actions=self.actions,
                    request_ids=self.requests, fallback_reason=dict(self.failures),
                    pre_action_checks=self.pre_checks, diagnostic_pairs=self.diagnostics,
                    reference_pairs=self.calibrations, channel_pairs=self.channel_pairs, repairs=len(self.repairs),
                    zero_ref_first_visits=self.zero_ref_first_visits, conclusive_repairs=conclusive,
                    correct_attributions=correct, unaffected_scopes=unaffected, collateral_resets=collateral,
                    unaffected_retention=1 - collateral / unaffected if unaffected else 1.,
                    valid_installations=len(hits), successful_installation=successful,
                    revision_lifecycle=self.revision_lifecycle, revision_status=self.revision_status,
                    revision_action=self.revision_action, revision_attempted=self.revision_attempted,
                    revision_admitted=self.revision_admitted, revision_installed=self.revision_installed,
                    revision_declined_no_future_use=self.revision_declined_no_future_use,
                    revision_deferred_budget=self.revision_deferred_budget,
                    exact_reversal_installed=exact, **self._revision_outcome(), **self._certificate_audit(),
                    recovery_lag=min(hits)-world.onset if hits else None,
                    blocked_current=v.blocked_current, background_ops=v.background_ops,
                    max_ops=v.max_ops, scalar_margin_checks=v.checks, queued=v.queued,
                    peak_pending=v.peak_pending, certified_deployments=v.deployments,
                    invalid_certified_deployments=v.invalid, transfer_U=math.fsum(self.rewards[PREFIX:]))


def _public_ridge(contexts):
    """Fit the same public rows with no journal entry or model tariff."""
    proposals = {}
    for f, ctx in contexts.items():
        scores = mock_m2d_proposal(build_m2d_proposer_prompt(ctx))
        receipt = Receipt(f, "A", RIDGE, "offline", "", "", status="ok")
        proposals[f] = Proposal(receipt, compile_m2d_proposal(scores, ctx), None)
    return proposals


def _run_steps(run):
    for t in range(WARMUP, T):
        run.step(t)
    return run.finish()


def _forced_acceptance(run, row):
    """Intervene on one decline at a time, leaving every other decision endogenous."""
    for event in run.declines:
        forced = Replay(run.tape, run.warm, run.proposals, GRAPH, run.budget, None, False,
                        force_alarm=event)
        result = _run_steps(forced)
        stop = event["t"] + int(not event["early"])
        if (not forced.forced or forced.actions[:stop] != run.actions[:stop]
                or forced.rewards[:stop] != run.rewards[:stop]):
            raise AssertionError("Forced diagnostic missed its original prefix")
        yield dict(event, root=row["root"], model=row["model"], fork=row["fork"], budget=run.budget,
                   baseline_G=row["G"], forced_G=result["G"],
                   delta_G_forced_accept=result["G"] - row["G"],
                   delta_U=result["U"] - row["U"], delta_C=result["C"] - row["C"],
                   blocked_current=result["blocked_current"],
                   invalid_certified_deployments=result["invalid_certified_deployments"],
                   in_interval_disagreement=result["in_interval_disagreement"])


def _campaign(journal, roots, track, workers, rows, results, timing, *, sealed=False):
    """Batch independent initial requests. Replay in a fixed order across worker counts."""
    if not roots:
        return
    arms = TRACK_A if track == "A" else TRACK_B
    if sealed:
        arms += CONTROLS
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
        ridge = _public_ridge(warm[root].contexts) if sealed else None
        for model in journal.models:
            for arm in arms:
                owner = "shared" if track == "A" else arm
                proposals = ridge if arm == RIDGE else {f: initial[root, model, owner, f] for f in families}
                revision = Revision(journal, root, model, arm) if track == "B" else None
                primary = True
                for fork, tape in tapes[root].items():
                    for budget in (OPS, None):
                        wall, cpu = perf_counter(), thread_time()
                        run = Replay(tape, warm[root], proposals, arm, budget, revision, primary)
                        result = _run_steps(run)
                        elapsed = dict(cpu_sec=thread_time()-cpu, wall_sec=perf_counter()-wall)
                        timing.append(elapsed)
                        if not journal.mock and not sealed:
                            result.update(elapsed)
                        row = dict(root=root.index, model=model, arm=arm, track=track, fork=fork,
                                   budget=budget, **result)
                        if sealed and arm == GRAPH:
                            row["forced_acceptance"] = list(_forced_acceptance(run, row))
                            if primary:
                                # Isolate the scheduler change from the new Fam_C envelope.
                                legacy = Replay(tape, warm[root], proposals, arm, budget, None, True)
                                legacy.supports = dict.fromkeys(FAMILIES, PUBLIC_SUPPORTS["Fam_A"])
                                prior = _run_steps(legacy)
                                row["original_support"] = {k: prior[k] for k in
                                    ("G", "U", "N_read", "actions", "diagnostic_pairs",
                                     "blocked_current", "invalid_certified_deployments",
                                     "in_interval_disagreement")}
                        rows.append(row)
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


def _gate_two_metrics(lookup, primary, hidden, arm):
    """Use the original Gate 2 denominators, including all no-read first visits."""
    main = [lookup[i, fork, arm] for i, fork in primary]
    faults = [lookup[i, "unannounced", arm] for i in hidden]

    def stale(a):
        return math.fsum(lookup[i, "announced", a]["U"] - lookup[i, "unannounced", a]["U"]
                         for i in hidden)

    def extra_pairs(a):
        return sum(lookup[i, "unannounced", a]["reference_pairs"]
                   - lookup[i, "unannounced", "M0"]["reference_pairs"] for i in hidden)

    def total(key):
        return sum(row[key] for row in main)

    def reduction(value, baseline):
        return 1 - value / baseline if baseline > 0 else None

    stale_u, baseline_u = stale(arm), stale("M0")
    pairs, baseline_pairs = extra_pairs(arm), extra_pairs("M3")
    scopes, resets = total("unaffected_scopes"), total("collateral_resets")
    correct = sum(row["correct_attributions"] for row in faults)
    conclusive = sum(row["conclusive_repairs"] for row in faults)
    zero_ref = total("zero_ref_first_visits")
    deployed, outside = total("certified_deployments"), total("gain_outside")
    delta = math.fsum(row["G"] - lookup[row["root"], row["fork"], "F_00_inc"]["G"] for row in main)
    metrics = dict(
        hidden_roots=len(hidden), detected=sum(row["repairs"] > 0 for row in faults),
        installed=sum(row["successful_installation"] for row in faults),
        correct_attributions=correct, conclusive_repairs=conclusive,
        attribution_accuracy=correct / conclusive if conclusive else None,
        primary_clean_roots=len(main)-len(hidden),
        primary_clean_fp=sum(row["repairs"] > 0 for row in main if row["fork"] == "clean"),
        all_clean_fp=sum(lookup[i, "clean", arm]["repairs"] > 0 for i, _ in primary),
        stale_regret_U=stale_u, M0_stale_regret_U=baseline_u,
        stale_regret_reduction=reduction(stale_u, baseline_u),
        extra_reference_pairs=pairs, M3_extra_reference_pairs=baseline_pairs,
        repair_spending_reduction=reduction(pairs, baseline_pairs),
        zero_ref_first_visits=zero_ref, target_first_visits=3*len(main),
        zero_ref_transfer=zero_ref / (3*len(main)),
        invalid_certified_deployments=total("invalid_certified_deployments"),
        delta_G_vs_passive=delta, beats_passive=delta > 0,
        unaffected_scopes=scopes, collateral_resets=resets,
        unaffected_retention=1 - resets / scopes if scopes else 1.,
        gain_outside=outside, empirical_gain_coverage=1 - outside / deployed if deployed else None,
        true_gain_disagreement=total("true_gain_disagreement"), unusable_true_gain=total("unusable_true_gain"),
        in_interval_disagreement=total("in_interval_disagreement"),
        background_ops=total("background_ops"), blocked_current=total("blocked_current"),
        max_ops=max(row["max_ops"] for row in main), diagnostic_pairs=total("diagnostic_pairs"))
    if arm == RIDGE:
        metrics["tariffs"] = [
            dict(N_LLM_per_root=n, C=total("C") + .20*n*len(main),
                 G=total("G") - .20*n*len(main), delta_G_vs_passive=delta - .20*n*len(main))
            for n in (0, 3)]
    if arm == GRAPH:
        effects = [e["delta_G_forced_accept"] for row in main for e in row["forced_acceptance"]]
        metrics["abstention"] = dict(declined=len(effects), delta_G_forced_accept=math.fsum(effects),
                                     saved=sum(x < -1e-12 for x in effects),
                                     lost=sum(x > 1e-12 for x in effects),
                                     neutral=sum(abs(x) <= 1e-12 for x in effects))
    return metrics


def _expected_replays(arms):
    return {(r.index, f, a, m, b) for r in ROOTS for f in
            (("clean",) if r.fault == "clean" else m2c.FORKS)
            for a in arms for m in MODELS for b in (OPS, None)}


def _replay_key(row):
    return tuple(row[k] for k in ("root", "fork", "arm", "model", "budget"))


def _scorecard(track, rows, physical, audit, *, controls=False):
    """Paired estimates use one primary fork per root. Report shadow results separately."""
    sample = [r for r in rows if r["track"] == track]
    arms = TRACK_A if track == "A" else TRACK_B
    if controls:
        arms += CONTROLS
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
                          "repairs", "valid_installations", "successful_installation",
                          "revision_attempted", "revision_admitted", "revision_installed",
                          "revision_declined_no_future_use", "revision_deferred_budget",
                          "exact_reversal_installed", "post_revision_valid")
                totals.append(dict(model=model, arm=arm, budget=budget, n=len(selected),
                                   **{k: sum(r[k] for r in selected) for k in fields}))
                if controls:
                    totals[-1].update(_gate_two_metrics(lookup, primary, hidden, arm))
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
    expected = _expected_replays(arms)
    actual = {_replay_key(r) for r in sample}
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


def _safe_output(out, source, prefix):
    """Reject aliases into the archive before creating any output."""
    if out.resolve().is_relative_to(Path(source).resolve()):
        raise ValueError("Output must be outside sealed Track A")
    for suffix in ("summary.json", "report.md", "timing.json"):
        dest = out / f"{prefix}_{suffix}"
        if dest.is_symlink() or (dest.exists() and dest.stat().st_nlink > 1):
            raise ValueError("Refusing linked report path")


def _scheduler_comparisons(rows, archive):
    """Separate the deadline change from the public support correction."""
    grid = {_replay_key(row): row for row in rows}
    comparisons = {}
    for model in MODELS:
        counts = Counter()
        for root in ROOTS:
            i, fork = root.index, "clean" if root.fault == "clean" else "unannounced"
            row = grid[i, fork, GRAPH, model, OPS]
            old = row["original_support"]
            prior = archive[i, fork, GRAPH, model, None]
            counts["original_support_G"] += old["G"]
            counts["archived_unlimited_G"] += prior["G"]
            counts["original_support_matches_archive"] += int(all(
                old[k] == prior[k] for k in ("actions", "N_read", "G", "diagnostic_pairs")))
            counts["original_support_blocked"] += old["blocked_current"]
            counts["support_extra_pairs"] += row["diagnostic_pairs"] - old["diagnostic_pairs"]
            for arm, budget, key in ((GRAPH, None, "matches_unlimited"),
                                     ("G_11_current_only", OPS, "matches_current_only"),
                                     ("F_01_inc_evsi", OPS, "matches_flat_evsi")):
                other = grid[i, fork, arm, model, budget]
                counts[key] += int(all(row[k] == other[k] for k in
                    ("actions", "G", "N_read", "diagnostic_pairs", "repairs", "certified_deployments")))
        comparisons[model] = dict(counts)
    return comparisons


def _sealed_report(summary):
    def pct(x):
        return "—" if x is None else f"{x:.2%}"

    card = summary["gate_2"]
    audit = summary["audit"]
    lines = ["# M2d.2.1 sealed Track A replay", "",
             f"Reused {summary['first_pass_valid']}/{summary['predecessor_track_a_attempts']} "
             "first-pass valid proposals from "
             f"`{summary['predecessor_track_a_git_head']}` with zero live calls.",
             f"Ordered receipt SHA-256 `{summary['ordered_A_receipts_sha256']}`.",
             f"Summary SHA-256 `{summary['predecessor_track_a_summary_sha256']}`.", "",
             f"Replayed {card['observed_replays']}/{card['expected_replays']} trajectories across "
             "13 original arms and four controls, with 15 operations per round and unlimited shadows.",
             f"Recorded {audit['invalid_certified_deployments']} invalid deployments, "
             f"{audit['in_interval_disagreement']} in-interval disagreements and "
             f"{audit['blocked_current']} blocked current decisions.",
             f"Forced one diagnostic in each of {len(summary['forced_acceptance'])} separate replays "
             "across all forks and budgets.", "",
             "Tables use the primary fork of each of 24 roots. The ridge fit uses only the same "
             "18 historical and four warmup rows per family. Its second price charges three proposals "
             "per root for comparison. All other costs and actions stay fixed.", ""]
    for model, check in summary["scheduler_comparisons"].items():
        lines += [f"## {model}", "",
                  f"With the original public support, the 15-op scheduler earned "
                  f"{check['original_support_G']:.3f} against {check['archived_unlimited_G']:.3f} "
                  f"archived unlimited, matching {check['original_support_matches_archive']}/24 roots. "
                  f"The change in diagnostic pairs from the corrected Fam_C support was "
                  f"{check['support_extra_pairs']:+d}. With the corrected support, G_11 matched "
                  f"unlimited on {check['matches_unlimited']}/24 roots, flat EVSI on "
                  f"{check['matches_flat_evsi']}/24 and current-only on {check['matches_current_only']}/24.", ""]
        for budget in (OPS, None):
            totals = [r for r in card["totals"] if r["model"] == model and r["budget"] == budget]
            lines += [f"### {budget or 'Unlimited'} operations per round", "",
                      "| Arm | U | C | G | ΔG vs passive | Ops | Background ops | Certified | Invalid | "
                      "In-interval errors | Gain coverage | True-gain errors | Retention |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for r in totals:
                for price in r.get("tariffs", [r]):
                    tag = f" (N_LLM={price['N_LLM_per_root']})" if "tariffs" in r else ""
                    lines.append(
                        f"| {r['arm']}{tag} | {r['U']:.3f} | {price['C']:.3f} | {price['G']:.3f} | "
                        f"{price['delta_G_vs_passive']:+.3f} | {r['verification_ops']} | {r['background_ops']} | "
                        f"{r['certified_deployments']} | {r['invalid_certified_deployments']} | "
                        f"{r['in_interval_disagreement']} | {pct(r['empirical_gain_coverage'])} | "
                        f"{r['true_gain_disagreement']} | {pct(r['unaffected_retention'])} |")
            lines += ["", "| Arm | Detected /18 | Installed /18 | Correct / conclusive | Clean FP /6 | "
                      "All clean FP /24 | Stale U | Reduction vs M0 | Extra pairs | Reduction vs M3 | "
                      "Zero-ref first visits /72 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for r in totals:
                lines.append(f"| {r['arm']} | {r['detected']} | {r['installed']} | "
                             f"{r['correct_attributions']}/{r['conclusive_repairs']} "
                             f"({pct(r['attribution_accuracy'])}) | {r['primary_clean_fp']} | {r['all_clean_fp']} | "
                             f"{r['stale_regret_U']:.3f} | {pct(r['stale_regret_reduction'])} | "
                             f"{r['extra_reference_pairs']} | {pct(r['repair_spending_reduction'])} | "
                             f"{r['zero_ref_first_visits']} ({pct(r['zero_ref_transfer'])}) |")
            effect = next(r["abstention"] for r in totals if r["arm"] == GRAPH)
            lines += ["", f"G_11 declined {effect['declined']} alarms. Abstaining saved payoff on "
                      f"{effect['saved']}, lost payoff on {effect['lost']} and tied on {effect['neutral']}. "
                      f"The sum of individual forced-acceptance ΔG values was "
                      f"{effect['delta_G_forced_accept']:+.3f}.", ""]
    lines += ["## Scoring conventions", "",
              "Detection counts hidden roots with any repair. Attribution counts correct scope and kind "
              "among repairs usable before the horizon. Clean false positives count roots with any repair. "
              "Stale U is announced utility minus unannounced utility. Extra pairs are reference pairs "
              "above M0 on the same 18 hidden roots. Arms buying fewer pairs than M0 have negative "
              "extra pairs and reductions above 100%. First visits count rounds with no reference purchase.",
              "", "Retention counts unaffected source and target cells that escaped reset across repairs. "
              "With no exposed cells it defaults to 100%. Coverage uses the realized gain on certified "
              "deployments. True-gain errors count changes on re-decoding the purchased signal. "
              "A dash indicates an undefined fraction.", "",
              "Each intervention forces only its selected alarm after the same prefix. "
              "ΔG is forced minus observed payoff. Sums describe separate interventions, "
              "which can interact if applied together. The JSON records each event.", ""]
    return "\n".join(lines)


def replay_sealed_track_a(sealed_dir, out_dir, *, workers=4):
    preflight_spans()
    out, prefix = Path(out_dir), "m2d_sealed_track_a_replay"
    _safe_output(out, sealed_dir, prefix)
    assignment = [dict(**asdict(r), block=r.block) for r in ROOTS]
    source = SealedTrackA(sealed_dir, assignment)
    saved = source.summary["counterfactual_arm_ledger"]
    archive = {_replay_key(row): row for row in saved if row["track"] == "A"}
    if len(archive) != len(saved) or archive.keys() != _expected_replays(TRACK_A):
        raise ValueError("Incomplete sealed Track A replay grid")
    rows, results = [], []
    _campaign(source, ROOTS, "A", workers, rows, results, [], sealed=True)
    physical = source.summary["physical_ledger"]
    audit = _audit(physical, rows, results)
    interventions = [event for row in rows for event in row.get("forced_acceptance", ())]
    probes = [row["original_support"] for row in rows if "original_support" in row]
    audit["invalid_certified_deployments"] += sum(
        r["invalid_certified_deployments"] for r in interventions + probes)
    audit["in_interval_disagreement"] = sum(r["in_interval_disagreement"] for r in rows + interventions + probes)
    audit["blocked_current"] = sum(r["blocked_current"] for r in rows + interventions + probes)
    gate = _scorecard("A", rows, physical, audit, controls=True)
    for row in rows:
        row.pop("forced_acceptance", None)
    summary = dict(stage="replay_sealed_track_a", live_calls=0, **source.metadata,
                   ordered_A_receipts_sha256=source.metadata["predecessor_track_a_receipts_sha256"],
                   first_pass_valid=sum(p.first_pass_valid for _, p in results),
                   original_replays=len(archive), control_replays=len(rows)-len(archive),
                   scheduler_comparisons=_scheduler_comparisons(rows, archive), audit=audit,
                   gate_1=_gate_one(results, audit), gate_2=gate, forced_acceptance=interventions,
                   counterfactual_arm_ledger=rows)
    encoded = json.dumps(summary, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    report = _sealed_report(summary)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{prefix}_summary.json").write_text(encoded, encoding="utf-8")
    (out / f"{prefix}_report.md").write_text(report, encoding="utf-8")
    return summary


def run_qualification(out_dir, *, stage, mock, models=MODELS, workers=4, canary=False, root_count=None,
                      predecessor_track_a: Path | None = None):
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
    if predecessor_track_a is not None:
        _safe_output(out, predecessor_track_a, "m2d_track_b")
    with AttemptJournal(directory, stage=stage, models=models, assignment=assignment, mock=mock,
                        predecessor_track_a=predecessor_track_a) as journal:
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
                batch(ROOTS if predecessor_track_a is not None else ROOTS[:12], "A")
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
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage", choices=STAGES)
    mode.add_argument("--replay-sealed-track-a", type=Path)
    parser.add_argument("--predecessor-track-a", type=Path)
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--canary", action="store_true")
    args = parser.parse_args(argv)
    if args.predecessor_track_a and (args.stage != "track_b" or args.canary):
        parser.error("--predecessor-track-a requires --stage track_b without --canary")
    if args.replay_sealed_track_a:
        if args.canary or args.mock or args.models != ",".join(MODELS):
            parser.error("Sealed replay reads both archived models without a canary or mock dispatch")
        summary = replay_sealed_track_a(args.replay_sealed_track_a, args.out_dir, workers=args.workers)
        print(_sealed_report(summary))
        return int(not summary["gate_2"]["integrity_passed"])
    summary = run_qualification(args.out_dir, stage=args.stage, models=args.models.split(","),
                                mock=args.mock, workers=args.workers, canary=args.canary,
                                predecessor_track_a=args.predecessor_track_a)
    print(json.dumps(dict(stage=summary["stage"], attempts=summary["physical_ledger"]["physical_attempts"],
                          canary=summary["canary"], gate_1=summary["gate_1"]), sort_keys=True))
    if args.canary:
        return int(not summary["canary"]["passed"])
    return int(any(summary["audit"].values()) or (
        summary["gate_1"]["attempted"] == 72 and not summary["gate_1"]["passed"]))


if __name__ == "__main__":
    sys.exit(main())
