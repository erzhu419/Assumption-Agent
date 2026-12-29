"""Paired road-network interdiction with an observation-only defender."""

from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, laplacian

from .core import DualPriorEngine, ReverseFeasibility

N, T, B = 400, 40, 8
MODES = ("foot", "moto", "car")
SCENARIOS = (
    "S1_RationalNormal", "S2_AnomalousInsider", "S3_RegimeSwitch",
    "S4_NoisyDrifting", "S5_OpenWorldCorridor",
)
ARMS = (
    "DualPrior-Full", "DualPrior-NoPolicyReg", "DualPrior-NoPrior",
    "DualPrior-FixedPrior", "DualPrior-TimeDecayPrior", "DualPrior-NoReverseCut",
    "Static-DRO-Global", "Flat-GraphKDE", "Flat-UniformBayes",
    "Flat-UniformBayes+Expansion", "DualPrior-Full-NoExpansion",
)


@dataclass(frozen=True, eq=False)
class RoadGraph:
    """Public map. Each edge and its class and costs appear once."""

    xy: np.ndarray
    edges: np.ndarray
    road_class: np.ndarray
    costs: dict
    adjacency: csr_matrix
    dist: dict
    zone: np.ndarray
    hub_nodes: np.ndarray
    payoff: np.ndarray
    exposure: np.ndarray
    outside_option_gap: np.ndarray


def _symmetric(edges, values):
    half = csr_matrix((values, edges.T), shape=(N, N))
    return half + half.T


def build_graph(seed=0):
    rng = np.random.default_rng(seed)
    grid = np.arange(N).reshape(20, 20)
    y, x = np.divmod(grid.ravel(), 20)
    xy = np.column_stack((x, y)) + rng.uniform(0.39, 0.61, size=(N, 2))

    # The grid is connected by construction. At most one diagonal in any
    # convex cell keeps the straight-line embedding planar after jitter.
    horizontal = np.column_stack((grid[:, :-1].ravel(), grid[:, 1:].ravel()))
    vertical = np.column_stack((grid[:-1].ravel(), grid[1:].ravel()))
    edges = np.vstack((horizontal, vertical))
    highway = np.isin(y[edges[:, 0]], [3, 16]) & (y[edges[:, 0]] == y[edges[:, 1]])
    classes = np.where(highway, 0, rng.choice([1, 2], len(edges), p=[0.7, 0.3]))
    shortcuts = []
    for row, col in np.ndindex(19, 19):
        node = grid[row, col]
        if row == col:
            diagonal, kind = (node, node + 21), 0
        elif row + col == 18:
            diagonal, kind = (node + 1, node + 20), 0
        elif rng.random() < 0.14:
            diagonal, kind = (node, node + 21), 1
        else:
            continue
        shortcuts.append((*diagonal, kind))
    shortcuts = np.asarray(shortcuts)
    edges = np.vstack((edges, shortcuts[:, :2]))
    classes = np.concatenate((classes, shortcuts[:, 2]))

    road_class = np.array(["highway", "secondary", "alley"])[classes]
    length = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)
    adjacency = _symmetric(edges, np.ones(len(edges)))
    costs, dist = {}, {}
    for mode, rates in zip(MODES, [[1.18, 1, 0.98], [0.61, 0.75, 1.13], [0.43, 0.70, 1.45]]):
        costs[mode] = length * np.asarray(rates)[classes]
        dist[mode] = dijkstra(_symmetric(edges, costs[mode]), directed=False)

    zone = np.full(N, "residential", dtype="U14")
    zone[(x < 4) & (y > 9)] = "industrial"
    zone[edges[classes == 0]] = "corridor"
    hub_nodes = grid[8:12, 7:13].ravel()
    zone[hub_nodes] = "commercial_hub"
    gap = rng.uniform(0.6, 1.4, N)
    gap[zone == "industrial"] *= 0.5
    gap[hub_nodes] -= 2.0
    payoff = rng.uniform(0.5, 3.0, N)
    exposure = rng.uniform(0.2, 1.5, N)
    exposure[hub_nodes] = rng.uniform(0.9, 1.5, len(hub_nodes))
    return RoadGraph(xy, edges, road_class, costs, adjacency, dist, zone, hub_nodes,
                     payoff, exposure, gap)


@dataclass(frozen=True)
class _Incidents:
    """Private simulator output. Only the evaluator can see all four fields."""

    truth: np.ndarray
    reported: np.ndarray
    probability: np.ndarray
    regime: np.ndarray


def simulate(graph, scenario, seed):
    """Draw the entire private stream once for replay by every arm."""
    rng = np.random.default_rng([seed, SCENARIOS.index(scenario), 731])
    normal = rng.choice(np.flatnonzero(graph.outside_option_gap > 0))
    insider = rng.choice(graph.hub_nodes)
    mode = rng.integers(3)
    switched_mode = (mode + rng.integers(1, 3)) % 3
    roads = rng.permutation([3, 16]) * 20
    ends = [rng.integers(2) * 21, 399 - rng.integers(2) * 21]
    effort = rng.uniform(0.48, 1.35)
    rationality = rng.uniform(1.05, 2.1)
    reach = rng.uniform(0.85, 1.15) * np.array([5.4, 4.4, 3.9])
    utility = graph.payoff - rng.uniform(0.35, 0.9) * graph.exposure
    outliers = (graph.payoff >= np.quantile(graph.payoff, 0.9)).astype(float)
    outliers /= outliers.sum()
    probabilities = np.empty((T, N))
    truth, reported, regime = np.empty((3, T), dtype=int)
    for t in range(T):
        anchor, travel = normal, mode
        if scenario == SCENARIOS[1]:
            anchor = insider
        elif scenario == SCENARIOS[2]:
            if t < 15:
                anchor = roads[0] + 4
            else:
                anchor, travel = roads[1] + 15, switched_mode
        elif scenario == SCENARIOS[3]:
            anchor = roads[0] + 6 + t // 5
        elif scenario == SCENARIOS[4] and t >= 17:
            anchor, travel = ends[(t - 17) % 2], 2
        regime[t] = N * travel + anchor
        distance = graph.dist[MODES[travel]][anchor]
        logits = rationality * (utility - effort * distance)
        logits[distance > reach[travel]] = -np.inf
        p = np.exp(logits - logits.max())
        p /= p.sum()
        if scenario == SCENARIOS[3]:
            p = 0.8 * p + 0.2 * outliers
        probabilities[t] = p
        v = truth[t] = rng.choice(N, p=p)
        reported[t] = rng.choice(graph.adjacency[v].indices) if rng.random() < 0.1 else v
    return _Incidents(truth, reported, probabilities, regime)


def _attractiveness(graph):
    # Public, heuristic risk proxy shared by the parametric and flat arms.
    weights = graph.payoff ** 2 / (0.5 + graph.exposure)
    return weights / weights.sum()


@dataclass(frozen=True)
class _Library:
    mass: np.ndarray
    emissions: np.ndarray
    support: np.ndarray | None
    prior: np.ndarray
    hub: np.ndarray


@lru_cache(maxsize=2)
def _library(graph, restricted):
    """The same 400 anchors x 3 modes x 3 effort scales for every mixture."""
    scales = np.array([0.55, 1.05, 1.85])  # lazy, moderate, mobile
    radii = np.array([[3.8, 5.2, 7.5], [3.3, 4.5, 6.0], [3.2, 4.0, 5.0]])
    dist = np.stack([graph.dist[m] for m in MODES])
    mass = np.exp(-dist[:, None] / scales[None, :, None, None]) * _attractiveness(graph)
    support = None
    if restricted:
        # Each mode must have at least one escape node beyond any B patrols.
        minimum = np.partition(dist, B, axis=2)[:, :, B].max(axis=1)
        radii = np.maximum(radii, minimum[:, None])
        support = dist[:, None] <= radii[:, :, None, None]
        mass *= support
        support = support.reshape(-1, N).astype(float)
    mass = mass.reshape(-1, N)
    mass /= mass.sum(axis=1, keepdims=True)
    # A generic noisy graph channel, independent of the simulator likelihood.
    degree = graph.adjacency.sum(axis=1).A1
    emissions = 0.85 * mass.T + 0.15 * (graph.adjacency @ (mass.T / degree[:, None]))
    return _Library(mass, np.ascontiguousarray(emissions), support,
                    np.tile(np.exp(1.8 * graph.outside_option_gap), 9),
                    np.tile(graph.zone == "commercial_hub", 9))


@lru_cache(maxsize=1)
def _heat_kernels(graph):
    """Continuous-time heat diffusion on the weighted road Laplacian."""
    conductance = 1.0 / np.mean(list(graph.costs.values()), axis=0)
    matrix = laplacian(_symmetric(graph.edges, conductance)).toarray()
    eigenvalues, vectors = np.linalg.eigh(matrix / matrix.diagonal().mean())
    diffusion = np.exp(-np.array([0.03, 0.35, 1.5, 6.0])[:, None] * eigenvalues)
    kernels = np.maximum((vectors * diffusion[:, None, :]) @ vectors.T, 0.0)
    kernels = np.concatenate((kernels, kernels * _attractiveness(graph)))
    return kernels / kernels.sum(axis=2, keepdims=True)


class _GraphKDE:
    """Tune bandwidth, payoff tilt and recency by prequential log score."""

    decay = np.array([0.65, 0.85, 0.96, 1.0])

    def __init__(self, graph):
        self.kernels = _heat_kernels(graph)
        self.base = _attractiveness(graph)
        self.score = np.zeros((len(self.kernels), len(self.decay)))
        self.mass = np.zeros((*self.score.shape, N))
        self.forecasts = np.broadcast_to(self.base, self.mass.shape)

    def predict(self):
        weights = np.exp(self.score - self.score.max())
        return np.einsum("ij,ijk->k", weights / weights.sum(), self.forecasts)

    def observe(self, node):
        self.score += np.log(self.forecasts[:, :, node])
        self.mass *= self.decay[None, :, None]
        self.mass += self.kernels[:, node, None, :]
        self.forecasts = self.mass + 2 * self.base
        self.forecasts /= self.forecasts.sum(axis=2, keepdims=True)


class Defender:
    """A policy with access to one public map and a stream of past reports."""

    def __init__(self, graph, arm):
        if arm not in ARMS:
            raise ValueError(f"Unknown patrol arm {arm!r}")
        self.graph, self.arm = graph, arm
        self.base = _attractiveness(graph)
        self.counts = np.zeros(N)
        self.previous = None
        self.pairs = []
        self.engine = None
        if arm == "Flat-GraphKDE":
            self.kde = _GraphKDE(graph)
            return
        if arm == "Static-DRO-Global":
            return

        self.flat = arm in ("Flat-UniformBayes", "Flat-UniformBayes+Expansion")
        self.allow_expansion = arm not in ("Flat-UniformBayes", "DualPrior-Full-NoExpansion")
        self.library = _library(graph, not self.flat and arm != "DualPrior-NoReverseCut")
        mode = {
            "DualPrior-NoPrior": "no_prior", "DualPrior-FixedPrior": "fixed",
            "DualPrior-TimeDecayPrior": "time_decay",
        }.get(arm, "contradiction")
        self.engine = DualPriorEngine(
            self.library.prior, prior_mode="no_prior" if self.flat else mode,
            gamma=0.9, delta_0=1.0,
            kappa_c=1.5, surprise_threshold=0.36, surprise_window=4,
        )
        self.support = None
        if self.library.support is not None:
            check = ReverseFeasibility(True, "", self.library.support.size, self.library.support)
            self.support = self.engine.reverse(check).support
        self.q = self.engine.posterior()
        self.effective = np.zeros_like(self.q)
        self.reports = []
        self.highway = np.unique(graph.edges[graph.road_class == "highway"])
        self.surprise = False

    def _expand(self):
        """Propose a two-center raid from the most separated recent highway reports."""
        distance = self.graph.dist["car"]
        recent = distance[self.reports[-4:]][:, self.highway]
        nodes = self.highway[recent.argmin(axis=1)]
        separations = distance[np.ix_(nodes, nodes)]
        i, j = np.unravel_index(separations.argmax(), separations.shape)
        # Index the moderate car branch in the shared library.
        pair = tuple(sorted((7 * N + nodes[i], 7 * N + nodes[j])))
        if i == j or pair in self.pairs:
            return
        self.pairs.append(pair)
        self.engine.extend([self.library.prior[list(pair)].mean()])
        n = self.counts.sum()
        if self.support is not None:
            n = np.maximum(*self.support[list(pair)]) @ self.counts
        self.effective = np.append(self.effective, n)

    def _mixture_mass(self, weights):
        """Mix singleton forecasts and the same equal-weight pairs used for reporting."""
        m = len(self.library.prior)
        mass = np.einsum("i,ij->j", weights[:m], self.library.mass)
        for w, (i, j) in zip(weights[m:], self.pairs):
            mass += 0.5 * w * (self.library.mass[i] + self.library.mass[j])
        return mass

    def _robust_scores(self):
        """Exact minimax scores for a support-restricted epsilon-contamination set.

        Center each regime on empirical counts inside its support with six
        pseudo-observations from the public risk proxy. The admissible laws
        (1-rho)P + rho R allow arbitrary R on that support and retain at least
        (1-rho)P pointwise. This is a subset of the radius-rho TV ball.
        Every support has more than B nodes, so R can avoid all B patrols.
        Worst capture is (1-rho)P(A) per regime before policy regularization.
        """
        rho = 0.4 / np.sqrt(1 + self.effective) + 0.2 * self.surprise
        weights = self.q * (1 - rho) / (6 + self.effective)
        proxy = self._mixture_mass(weights)
        if self.support is None:
            empirical = weights.sum()
        else:
            m = len(self.library.prior)
            empirical = np.einsum("i,ij->j", weights[:m], self.support)
            for w, (i, j) in zip(weights[m:], self.pairs):
                empirical += w * np.maximum(self.support[i], self.support[j])
        return 6 * proxy + empirical * self.counts

    def patrol(self):
        if self.arm == "Flat-GraphKDE":
            scores = self.kde.predict()
        elif self.arm == "Static-DRO-Global":
            # Fixed TV ball of radius .05 about the global empirical forecast.
            # Worst capture is max(P(A) - .05, 0), maximized by the same top B.
            scores = self.counts + 2 * self.base
        elif self.flat:
            scores = self._mixture_mass(self.q)
        else:
            scores = self._robust_scores()
            regularize = self.arm != "DualPrior-NoPolicyReg"
            scores = self.engine.policy(
                scores / scores.sum(), self.previous,
                policy_kl_beta=0.12 if regularize else 0.0,
                policy_entropy_tau=0.05 if regularize else 0.0,
            )
            self.previous = scores
        return np.argsort(-scores, kind="stable")[:B]

    def observe(self, node):
        if self.arm == "Flat-GraphKDE":
            self.kde.observe(node)
            return
        if self.arm == "Static-DRO-Global":
            self.counts[node] += 1
            return

        self.reports.append(node)
        self.counts *= 0.9
        self.counts[node] += 1
        emission = self.library.emissions[node]
        hub = self.library.hub
        if self.pairs:
            emission = np.r_[emission, emission[self.pairs].mean(axis=1)]
            hub = np.r_[hub, hub[self.pairs].mean(axis=1)]
        feasible = None
        if self.support is not None:
            # Only exclude a CURRENT regime if even a one-hop reporting
            # error cannot explain the node. A later regime can return.
            feasible = self.engine.reverse_mask(emission > 0, "unreachable_report", emission.size)
            inside = self.support[:, node]
            if self.pairs:
                inside = np.r_[inside, inside[self.pairs].max(axis=1)]
            self.effective = 0.9 * self.effective + inside
        else:
            self.effective[:] = self.counts.sum()

        # Predict through a symmetric Markov transition (8% reset hazard).
        # Only the evidence ledger enters this recursion, never alpha * log h.
        # Normalizing by the model mean gives a neutral score of 0 at birth.
        ledger = self.engine.monitor.cum_score
        evidence = (0.92 * np.exp(ledger) + 0.08) * emission
        evidence /= evidence.mean()
        increment = np.log(np.maximum(evidence, 1e-100)) - ledger
        # Bound the geographic residual at one. An inconsistent hub report
        # can lift the loss beyond this tolerance and unload the soft prior.
        relative = np.maximum(emission / emission.max(), 1e-100)
        loss = np.minimum(-np.log(relative) / 6, 1)
        loss += abs(hub.astype(float) - float(self.graph.zone[node] == "commercial_hub"))
        self.engine.update(loss, log_evidence=increment)
        self.surprise = self.engine.monitor.alarm
        if self.surprise and self.allow_expansion:
            self._expand()
        if feasible is not None and len(feasible) < len(self.effective):
            feasible = np.append(feasible, feasible[list(self.pairs[-1])].any())
        self.q = self.engine.posterior(active=feasible)


def run_episode(graph, arm, incidents):
    """Score decisions before revealing reports. Time only the online loop."""
    defender = Defender(graph, arm)
    patrols = np.empty((T, B), dtype=int)
    start = perf_counter()
    for t, report in enumerate(incidents.reported):
        patrols[t] = defender.patrol()
        defender.observe(int(report))
    elapsed = perf_counter() - start
    hits = (patrols == incidents.truth[:, None]).any(axis=1)
    expected = np.take_along_axis(incidents.probability, patrols, axis=1).sum(axis=1)
    worst = min(expected[incidents.regime == r].mean() for r in np.unique(incidents.regime))
    engine = defender.engine
    return dict(
        arm=arm, overall_hit=float(hits.mean()), cold_start_hit=float(hits[:10].mean()),
        late_hit=float(hits[10:].mean()), worst_window_hit=float(
            np.lib.stride_tricks.sliding_window_view(hits, 10).mean(axis=1).min()),
        worst_regime_coverage=float(worst), runtime_s=elapsed,
        cuts=int(engine.cuts) if engine else 0,
        cut_cost=float(engine.cut_cost) if engine else 0.0,
        alpha=float(engine.monitor.alpha_t) if engine else 0.0,
        expansions=len(defender.pairs), hits=hits.astype(int).tolist(),
    )


def run_seed(seed):
    graph = build_graph(seed)
    rows = []
    for scenario in SCENARIOS:
        incidents = simulate(graph, scenario, seed)
        shift = {SCENARIOS[2]: 15, SCENARIOS[4]: 17}.get(scenario)
        for arm in ARMS:
            row = run_episode(graph, arm, incidents)
            post = float(np.mean(row["hits"][shift:])) if shift is not None else None
            row.update(seed=seed, scenario=scenario, post_shift_hit=post)
            rows.append(row)
    return rows
