"""Decision-specific designs for stationary, rectangular bias and independent noise.

The single-decision cost is exact for divisible Gaussian effort and a hard
budget. Shared designs use a fixed Bonferroni allocation. Local Jacobian
diagnostics alone make no claim about global identifiability.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from heapq import heappop, heappush
from numbers import Integral

import numpy as np
from scipy import sparse
from scipy.linalg import solve_triangular, subspace_angles
from scipy.optimize import brentq, linprog, lsq_linear
from scipy.sparse.csgraph import connected_components
from scipy.special import ndtr, ndtri


def _quantile(alpha: float) -> float:
    if not 0 < alpha < 0.5:
        raise ValueError("alpha must be in (0, 0.5)")
    return float(-ndtri(alpha))


def _positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class ComparisonEdge:
    name: str
    u: int
    v: int
    bias_bound: float
    sigma: float
    cost: float

    def __post_init__(self):
        if not math.isfinite(self.bias_bound) or self.bias_bound < 0:
            raise ValueError("bias_bound must be finite and nonnegative")
        _positive(self.sigma, "sigma")
        _positive(self.cost, "cost")


@dataclass(frozen=True)
class FixedCountResult:
    feasible: bool
    radius: float
    flow: np.ndarray | None  # None only when no supported unit flow exists.


@dataclass(frozen=True)
class DualPotentialResult:
    r: float
    theta: np.ndarray

    def information_budget(self, budget: float) -> float:
        if not budget >= 0:
            raise ValueError("budget must be nonnegative")
        if not self.r or not budget:
            return 0.0
        amplitude = math.sqrt(budget) * float(self.r)
        return amplitude * amplitude

    def error_lower_bound(self, budget: float) -> float:
        return float(ndtr(-math.sqrt(self.information_budget(budget))))


@dataclass(frozen=True)
class MinimaxBudgetResult:
    budget: float
    counts: np.ndarray
    path: tuple[int, ...]  # Ordered edge indices from source to destination.
    flow: np.ndarray
    dual: DualPotentialResult


@dataclass(frozen=True)
class SharedDecisionResult:
    feasible: bool
    budget: float
    counts: np.ndarray
    alpha_alloc: tuple[float, ...]
    flows: tuple[np.ndarray, ...]


def crossover_budget(B1: float, S1: float, B2: float, S2: float, alpha: float) -> float | None:
    """Switch in resolvable margin at fixed error, only for a strict tradeoff."""
    z = _quantile(alpha)
    if (B1 > B2 and S1 < S2) or (B1 < B2 and S1 > S2):
        return (z * (S2 - S1) / (B1 - B2)) ** 2
    return None


_TOLERANCES = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}


def _integer_units(values):
    """Lift binary floats to a common power-of-two denominator without rounding."""
    ratios = [float(x).as_integer_ratio() for x in values]
    unit = max((d for _, d in ratios), default=1)
    return [n * (unit // d) for n, d in ratios], unit


def _assess_flow(b, sigma, counts, flow, margin, z):
    """Return radius and the count multiplier needed to certify this flow."""
    used = flow != 0
    if (counts[used] <= 0).any():
        return math.inf, math.inf
    bias = b[used] * np.abs(flow[used])
    noise = z * math.hypot(*(sigma[used] / np.sqrt(counts[used]) * flow[used]))
    radius = math.fsum([noise, *bias])
    # Also compare before adding the bias, which might round away a tiny excess.
    slack = math.fsum([margin, *-bias])
    if slack <= 0:
        return radius, math.inf
    if radius <= margin and noise <= slack:
        return radius, 1.0
    ratio = noise / slack
    return radius, math.nextafter(ratio * ratio, math.inf)


def _allocate_flow(b, sigma, cost, flow, margin, z):
    """Cauchy–Schwarz allocation, checked in the original measurement units."""
    used = flow != 0
    slack = math.fsum([margin, *(-b[used] * np.abs(flow[used]))])
    price = np.sqrt(cost[used])
    price /= price.max()
    noise = sigma[used] * np.abs(flow[used]) / slack
    counts = np.zeros_like(cost)
    counts[used] = z**2 * math.fsum(noise * price) * (noise / price)
    # Round effort outwards if converting the tight solution lost an ulp.
    while True:
        _, factor = _assess_flow(b, sigma, counts, flow, margin, z)
        if factor == 1:
            return math.fsum(cost[used] * counts[used]), counts
        if not math.isfinite(factor):
            raise ArithmeticError("required counts exceed floating-point range")
        counts[used] = np.nextafter(counts[used] * factor, math.inf)


@dataclass(frozen=True)
class MeasurementNetwork:
    num_nodes: int
    edges: tuple[ComparisonEdge, ...]
    node_names: tuple[str, ...] | None = None

    def __post_init__(self):
        if not isinstance(self.num_nodes, Integral) or self.num_nodes < 1:
            raise ValueError("num_nodes must be a positive integer")
        if self.node_names is not None and len(self.node_names) != self.num_nodes:
            raise ValueError("provide one name per node")
        for e in self.edges:
            self._check_pair(e.u, e.v)

    def _check_pair(self, src: int, dst: int) -> None:
        if src == dst or any(
            not isinstance(v, Integral) or not 0 <= v < self.num_nodes for v in (src, dst)
        ):
            raise ValueError("expected distinct node indices in the network")

    def _incidence(self) -> sparse.csr_matrix:
        cols = [v for e in self.edges for v in (e.u, e.v)]
        rows = np.repeat(np.arange(len(self.edges)), 2)
        return sparse.csr_matrix(
            (np.tile([1.0, -1.0], len(self.edges)), (rows, cols)),
            shape=(len(self.edges), self.num_nodes),
        )

    def incidence_matrix(self) -> np.ndarray:
        return self._incidence().toarray()

    def _parameters(self):
        return (
            np.array([e.bias_bound for e in self.edges], dtype=float),
            np.array([e.sigma for e in self.edges], dtype=float),
            np.array([e.cost for e in self.edges], dtype=float),
        )

    def _adjacency(self):
        neighbors = [[] for _ in range(self.num_nodes)]
        for i, edge in enumerate(self.edges):
            neighbors[edge.u].append((edge.v, i))
            neighbors[edge.v].append((edge.u, i))
        return neighbors

    def _dijkstra(self, neighbors, src, dst, lengths):
        """Keep edge indices for parallel comparisons and preserve integer distances."""
        dist = [math.inf] * self.num_nodes
        dist[src] = 0
        parent = {}
        queue = [(0, src)]
        while queue:
            d, u = heappop(queue)
            if u == dst:
                path = []
                while u != src:
                    u, i = parent[u]
                    path.append(i)
                return tuple(reversed(path)), dist
            if d > dist[u]:
                continue
            for v, i in neighbors[u]:
                cost = d + lengths[i]
                if cost < dist[v]:
                    dist[v] = cost
                    parent[v] = u, i
                    heappush(queue, (cost, v))
        return None, dist

    def _shortest_path(self, src, dst, lengths) -> tuple[int, ...] | None:
        return self._dijkstra(self._adjacency(), src, dst, lengths)[0]

    def _path_flow(self, src, path):
        flow = np.zeros(len(self.edges))
        v = src
        for i in path:
            e = self.edges[i]
            flow[i] = 1.0 if v == e.u else -1.0
            v = e.v if v == e.u else e.u
        return flow

    def solve_dual_lp(self, src: int, dst: int, margin: float) -> DualPotentialResult:
        """Minimize r under |B theta| <= b + r s, including disconnected graphs."""
        return self._separate_pair(src, dst, margin)[0]

    def _separate_pair(self, src, dst, margin):
        """Exact fractional shortest path, with one Dijkstra search per ratio.

        A path shorter than m proves that its (m - B) / S strictly improves
        the current lower bound. At termination the last improving path is
        tight and clipped distances from dst certify the matching upper bound.
        Use integer cross-products so even adding r*s to b cannot lose a gap.
        """
        self._check_pair(src, dst)
        _positive(margin, "margin")
        neighbors = self._adjacency()
        (m, *bias), b_unit = _integer_units([margin, *(e.bias_bound for e in self.edges)])
        noise, n_unit = _integer_units(e.sigma for e in self.edges)
        prices, c_unit = _integer_units(math.sqrt(e.cost) for e in self.edges)
        s = [a * b for a, b in zip(noise, prices)]
        num, den, path = 0, 1, ()
        while True:
            lengths = [b * den + num * a for b, a in zip(bias, s)]
            candidate, dist = self._dijkstra(neighbors, dst, src, lengths)
            if dist[src] >= m * den:
                # All unsettled vertices are at least m away, including unreachable ones.
                theta = np.array([min(d, m * den) / (b_unit * den) for d in dist])
                numerator, denominator = num * n_unit * c_unit, den * b_unit
                r = numerator / denominator
                # The adaptive error bound requires an upper bound on r.
                a, d = r.as_integer_ratio()
                if a * denominator < numerator * d:
                    r = math.nextafter(r, math.inf)
                return DualPotentialResult(r, theta), path
            path = candidate[::-1]
            num = m - sum(bias[i] for i in path)
            den = sum(s[i] for i in path)

    def exhaustive_path_separation(self, src: int, dst: int, margin: float) -> float:
        """Independent simple-path check of the dual optimum, limited to small graphs."""
        self._check_pair(src, dst)
        _positive(margin, "margin")
        if self.num_nodes > 8:
            raise ValueError("exhaustive cross-check requires at most 8 nodes")
        neighbors = self._adjacency()

        def visit(u, seen, path):
            if u == dst:
                slack = math.fsum([margin, *(-e.bias_bound for e in path)])
                scale = math.fsum(e.sigma * math.sqrt(e.cost) for e in path)
                return max(0.0, slack / scale)
            best = 0.0
            for v, i in neighbors[u]:
                if v not in seen:
                    best = max(best, visit(v, seen | {v}, path + [self.edges[i]]))
            return best

        return visit(src, {src}, [])

    def minimum_resolvable_margin(self, src: int, dst: int, budget: float, alpha: float) -> float:
        self._check_pair(src, dst)
        z = _quantile(alpha)
        if not budget >= 0:
            raise ValueError("budget must be nonnegative")
        if budget == 0:
            return math.inf
        b, sigma, cost = self._parameters()
        lengths = b + z * sigma * (np.sqrt(cost) / math.sqrt(budget))
        path = self._shortest_path(src, dst, lengths)
        return math.inf if path is None else math.fsum(lengths[i] for i in path)

    def solve_minimax_budget(
        self, src: int, dst: int, margin: float, alpha: float
    ) -> MinimaxBudgetResult:
        """Recover a tight path at the LP optimum and allocate effort by Cauchy–Schwarz."""
        z = _quantile(alpha)
        dual, path = self._separate_pair(src, dst, margin)
        b, sigma, cost = self._parameters()
        if not path:
            return MinimaxBudgetResult(math.inf, np.zeros_like(b), (), np.zeros_like(b), dual)
        flow = self._path_flow(src, path)
        budget, counts = _allocate_flow(b, sigma, cost, flow, margin, z)
        return MinimaxBudgetResult(budget, counts, path, flow, dual)

    def _pair_contrast(self, src, dst):
        self._check_pair(src, dst)
        h = np.zeros(self.num_nodes)
        h[src], h[dst] = 1, -1
        return h

    def check_fixed_counts(
        self, counts: Sequence[float], src: int, dst: int, margin: float, alpha: float
    ) -> FixedCountResult:
        """Find the minimum radius, even when the requested test fails.

        The support function of the bias box plus the z-noise ellipsoid is
        the objective in (1). Its dual maximizes the contrast t in that sum.
        At the boundary the least-squares residual gives the supporting flow.
        """
        h = self._pair_contrast(src, dst)
        _positive(margin, "margin")
        z = _quantile(alpha)
        n = np.asarray(counts, dtype=float)
        b, sigma, _ = self._parameters()
        if n.shape != b.shape or not np.isfinite(n).all() or (n < 0).any():
            raise ValueError("provide one finite nonnegative count per edge")
        sd = np.divide(sigma, np.sqrt(n), out=np.full_like(n, np.inf), where=n > 0)
        path = self._shortest_path(src, dst, b + z * sd)
        if path is None:
            return FixedCountResult(False, math.inf, None)
        idx = list(path)
        upper = math.fsum(b[idx]) + z * math.hypot(*sd[idx])
        used = n > 0
        components = _components(self._incidence()[used])
        # A forest has a unique supported flow, even with paid branches
        # outside the path. Avoid introducing any current on those branches.
        if np.count_nonzero(used) == self.num_nodes - len(components):
            flow = self._path_flow(src, path)
        else:
            # Work in units of a feasible path radius, even for tiny signals.
            profile = _Profile(self.incidence_matrix(), b, sigma, h, upper)

            def gap(t):
                return math.hypot(*(np.sqrt(n) * profile.residual(n, t, components))) - z

            t = brentq(gap, 0.0, 2 * profile.target, xtol=1e-15, rtol=1e-15)
            flow = profile.flow(n, profile.residual(n, t, components))
        radius, factor = _assess_flow(b, sigma, n, flow, margin, z)
        return FixedCountResult(factor == 1, radius, flow)

    def solve_shared_decisions_tree(
        self, contrasts, alpha_alloc=None, integer=False, *, alpha=0.05
    ) -> SharedDecisionResult:
        """Use the common allocation solver on a tree with unique contrast flows."""
        if len(self.edges) != self.num_nodes - 1 or len(_components(self._incidence())) != 1:
            raise ValueError("expected a connected tree")
        return self.solve_shared_decisions_general(contrasts, alpha_alloc, integer, alpha=alpha)

    def solve_shared_decisions_general(
        self, contrasts, alpha_alloc=None, integer=False, *, alpha=0.05
    ) -> SharedDecisionResult:
        """Minimize shared cost at fixed per-decision errors summing to at most alpha.

        Each item is (h, margin) or (src, dst, margin), optionally followed by
        its error limit. Otherwise pass alpha_alloc or use equal Bonferroni.
        Each admissible potential supplies a linear cut in the *same* counts.
        Only violated cuts need to be generated. Integer mode solves the
        resulting mixed-integer masters to zero relative objective gap.
        """
        _quantile(alpha)
        decisions, errors = [], []
        for item in contrasts:
            if isinstance(item[0], Integral):
                src, dst, m, *error = item
                h = self._pair_contrast(src, dst)
            else:
                vector, m, *error = item
                h = np.asarray(vector, dtype=float)
                if h.shape != (self.num_nodes,) or not np.isfinite(h).all() or not h.any():
                    raise ValueError("expected a finite nonzero node contrast")
            _positive(m, "margin")
            if len(error) > 1:
                raise ValueError("expected at most one error limit per contrast")
            decisions.append((h, m))
            errors.extend(error)
        k = len(decisions)
        if not k or (errors and alpha_alloc is not None):
            raise ValueError("provide contrasts and at most one error allocation")
        limits = tuple(alpha_alloc) if alpha_alloc is not None else tuple(errors or [alpha / k] * k)
        if len(limits) != k or math.fsum(limits) > alpha + math.ulp(alpha):
            raise ValueError("allocate one error limit per contrast within the family budget")
        z = np.array([_quantile(a) for a in limits])
        b, sigma, cost = self._parameters()
        impossible = SharedDecisionResult(False, math.inf, np.zeros_like(cost), limits, ())
        incidence = self._incidence()
        components = _components(incidence)
        if any(_unbalanced(h, components) is not None for h, _ in decisions):
            return impossible

        pairs = []
        for h, m in decisions:
            src, dst = int(h.argmax()), int(h.argmin())
            pair = (src, dst) if h[src] == 1 and h[dst] == -1 and np.count_nonzero(h) == 2 else None
            if pair is not None:
                if k == 1 and not integer:
                    answer = self.solve_minimax_budget(*pair, m, limits[0])
                    if not answer.path:
                        return impossible
                    return SharedDecisionResult(
                        True, answer.budget, answer.counts, limits, (answer.flow,)
                    )
                if not self.solve_dual_lp(*pair, m).r:
                    return impossible
            else:
                flow = _separate_contrast(incidence, h, m, b, sigma, cost)
                if flow is None:
                    return impossible
                if k == 1 and not integer:
                    budget, counts = _allocate_flow(b, sigma, cost, flow, m, z[0])
                    return SharedDecisionResult(True, budget, counts, limits, (flow,))
            pairs.append(pair)

        B = incidence.toarray()
        profiles = [_Profile(B, b, sigma, h, m) for h, m in decisions]
        n = np.zeros_like(cost)
        cuts, excluded = [], []
        objective = cost / cost.max()
        for _ in range(512):
            components = _components(incidence[n > 0])
            residuals = [p.residual(n, p.target, components) for p in profiles]
            rows = (np.array(residuals) / z[:, None]) ** 2
            information = rows @ n
            # The tolerance only selects candidates for a primal check. It can
            # never certify a rounded design or relax a decision margin.
            if information.min() >= 1 - 1e-9:
                flows, multiplier = [], 1.0
                for j, ((_, m), pair) in enumerate(zip(decisions, pairs)):
                    if integer and pair is not None:
                        fixed = self.check_fixed_counts(n, *pair, m, limits[j])
                        if not fixed.feasible:
                            multiplier = math.inf
                            break
                        flow = fixed.flow
                    else:
                        flow = profiles[j].flow(n, residuals[j])
                        _, factor = _assess_flow(b, sigma, n, flow, m, z[j])
                        multiplier = max(multiplier, factor)
                    flows.append(flow)
                if multiplier == 1:
                    return SharedDecisionResult(True, math.fsum(cost * n), n, limits, tuple(flows))
                if integer:
                    # Resolve even a sub-tolerance violation without assuming
                    # which comparison should receive the next observation.
                    excluded.append(n)
                else:
                    if not math.isfinite(multiplier) or multiplier > 1 + 1e-8:
                        raise RuntimeError("shared primal and dual witnesses disagree")
                    n *= multiplier
                    continue
            else:
                cuts.extend(rows[information < 1 - 1e-9])
            n = _solve_master(objective, cuts, integer, excluded)
        raise RuntimeError("shared design did not close its optimality gap")


def _components(incidence):
    """Node sets of the supported graph, including isolated vertices."""
    _, labels = connected_components(incidence.T @ incidence, directed=False)
    return np.split(labels.argsort(kind="stable"), np.cumsum(np.bincount(labels))[:-1])


def _unbalanced(h, components):
    for nodes in components:
        total = math.fsum(h[nodes])
        # Allow only representation error relative to this component's own
        # mass. In particular an isolated nonzero entry always fails.
        if abs(total) > math.ulp(1.0) * math.fsum(np.abs(h[nodes])):
            return nodes, total
    return None


def _check_conservation(B, flow, h):
    error = np.max(np.abs(B.T @ flow - h))
    if not error <= 1e-15 * math.hypot(*h):
        raise RuntimeError("witness violates flow conservation")


def _minimum_cost_flow(B, h, weights):
    """Solve transshipment with normalized demand and edge prices."""
    # A free signed flow is the difference of two nonnegative directed flows.
    # Scale demands and costs separately, keeping the incidence entries +/-1.
    unit = 2.0**20
    demand = h / np.max(np.abs(h)) * unit
    prices = weights / weights.max() * unit
    result = linprog(
        np.tile(prices, 2),
        A_eq=sparse.hstack((B.T, -B.T)),
        b_eq=demand,
        options=_TOLERANCES,
    )
    if not result.success:
        raise RuntimeError(result.message)
    pos, neg = np.split(result.x, 2)
    flow = (pos - neg) / unit * np.max(np.abs(h))
    _check_conservation(B, flow, h)
    theta = result.eqlin.marginals
    if np.max(np.abs(B @ theta) - prices) > 8 * math.ulp(unit) or not math.isclose(
        result.fun, demand @ theta, rel_tol=1e-15, abs_tol=0
    ):
        raise RuntimeError("inconsistent minimum-cost flow primal and dual witnesses")
    return flow


def _separate_contrast(B, h, margin, b, sigma, cost):
    """Generalize fractional shortest paths to a balanced node demand.

    Each step minimizes (b + r*s)'|w| with B'w = h. Recompute the slack
    from the witness outside HiGHS, never from an LP feasibility status.
    The common price normalization cancels in the ratio iteration.
    """
    s = sigma * (np.sqrt(cost) / math.sqrt(cost.max()))
    weights = b if b.any() else s
    best, r = None, 0.0
    while True:
        flow = _minimum_cost_flow(B, h, weights)
        slack = math.fsum([margin, *(-b * np.abs(flow))])
        ratio = slack / math.fsum(s * np.abs(flow))
        if ratio <= r:
            return best
        if not b.any():
            return flow
        best, r = flow, ratio
        weights = b + r * s


def _solve_master(objective, cuts, integer, excluded):
    """Minimize normalized cost under the accumulated information inequalities."""
    A = np.asarray(cuts)
    if integer:
        # No single count needs to contribute more than one unit to a cut.
        A = np.minimum(A, 1.0)
        effort = 1.0
        rhs = 1e6
    else:
        # Start in spend units, normalized by the strongest single-cut lower
        # bound. Equilibrate columns for edges with much higher precision so
        # their squared signal-to-noise ratios stay in the solver's range.
        effort = np.max(1 / (A / objective).max(axis=1)) / objective
        scaling = np.maximum(1.0, A.max(axis=0) * effort / 1e6)
        effort /= scaling
        objective = 1.0 / scaling
        objective *= min(1.0 / objective.min(), 1e6)
        rhs = 1.0
    A = -A * effort * rhs
    targets = np.full(len(cuts), -rhs)
    size = len(objective)
    for rejected in excluded:
        # By monotonicity, a feasible integer design must increase at least
        # one count relative to this rejected design. Auxiliary integers y
        # express n_i >= (rejected_i + 1) y_i and sum(y) >= 1.
        A = np.block(
            [
                [A, np.zeros((len(A), size))],
                [-np.eye(size, len(objective)), np.diag(rejected + 1)],
                [np.zeros((1, len(objective))), -np.ones((1, size))],
            ]
        )
        targets = np.r_[targets, np.zeros(size), -1]
        objective = np.r_[objective, np.zeros(size)]
    master = linprog(
        objective,
        A_ub=A,
        b_ub=targets,
        integrality=int(integer),
        method="highs",
        options={**_TOLERANCES, "mip_rel_gap": 0.0},
    )
    if not master.success:
        raise RuntimeError(master.message)
    if integer:
        return np.rint(master.x[:size]).astype(int)
    # Check the lower bound against the dual of the scaled covering LP.
    prices = master.ineqlin.marginals
    if np.max(A.T @ prices - objective) > 1e-9 or not math.isclose(
        master.fun, targets @ prices, rel_tol=1e-9
    ):
        raise RuntimeError("inconsistent allocation LP primal and dual witnesses")
    return np.maximum(master.x, 0) * effort


class _Profile:
    """Project a fixed contrast onto the bias box in the count-weighted metric.

    F(t) = min_{h' theta = t, |d| <= b} sum n_e ((B theta - d)_e / sigma_e)^2.
    Equation (1) holds iff F(m) >= z². For each theta the closest d is just
    clipping. Keeping d explicit gives a convex bounded linear least squares
    problem. Eliminate one potential and ground each supported component.
    """

    def __init__(self, B, b, sigma, h, margin):
        # Power-of-two changes of units preserve even a one-ulp margin gap.
        self.B, self.h = B, h
        self.h_scale = math.ldexp(1.0, math.frexp(np.max(np.abs(h)))[1] - 1)
        unit = math.ldexp(1.0, math.frexp(margin / self.h_scale)[1] - 1)
        self.target = margin / self.h_scale / unit
        self.b, self.sigma = b / unit, sigma / unit

    def residual(self, n, t, components):
        """Return signed standardized residuals, including on unmeasured edges."""
        unbalanced = _unbalanced(self.h, components)
        if unbalanced is not None:
            # The contrast is invisible on this support. A constant potential
            # on one component supplies an exact zero-information cut.
            nodes, total = unbalanced
            offset = self.B[:, nodes].sum(axis=1) * (t / (total / self.h_scale))
        else:
            h = self.h / self.h_scale
            pivot = int(np.argmax(np.abs(h)))
            grounds = [nodes[0] if nodes[0] != pivot else nodes[1] for nodes in components]
            free = np.delete(np.arange(len(h)), [pivot, *grounds])
            base = self.B[:, pivot] / h[pivot]
            design = self.B[:, free] - base[:, None] * h[free]
            offset = t * base
            active = n > 0
            A = design[active]
            scale = np.sqrt(n[active]) / self.sigma[active]
            scale /= scale.max()
            bias = self.b[active]
            movable = np.flatnonzero(bias)
            limits = np.r_[np.full(A.shape[1], np.inf), bias[movable]]
            if A.shape[1]:
                # Omit zero-width bounds (bias-free comparisons).
                box = np.zeros((len(A), len(movable)))
                box[movable, np.arange(len(movable))] = -1
                fit = lsq_linear(
                    np.column_stack((A, box)) * scale[:, None],
                    -offset[active] * scale,
                    bounds=(-limits, limits),
                    method="bvls",
                    tol=1e-13,
                )
                if not fit.success:
                    raise RuntimeError(fit.message)
                offset = offset + design @ fit.x[: A.shape[1]]
        return (offset - np.clip(offset, -self.b, self.b)) / self.sigma

    def flow(self, n, residual):
        # Stationarity in the free potentials implies B' current = lambda h.
        current = n * residual / self.sigma
        h = self.h / self.h_scale
        factor = (self.B.T @ current) @ h / (h @ h)
        if factor <= 0:
            raise RuntimeError("unable to resolve a nonzero supporting flow")
        flow = current / factor * self.h_scale
        # Remove least-squares roundoff only on supported edges. Check the
        # corrected primal flow independently of the optimizing potential.
        active = n > 0
        error = self.h - self.B.T @ flow
        if error.any():
            flow[active] += np.linalg.lstsq(self.B[active].T, error, rcond=None)[0]
        _check_conservation(self.B, flow, self.h)
        return flow


@dataclass(frozen=True)
class SchurDiagnosticResult:
    schur: np.ndarray
    eigenvalues: np.ndarray
    min_nonzero_singular_value: float | None
    principal_angles: np.ndarray
    physical_rank: int
    nuisance_rank: int
    rank: int
    physical_rank_deficient: bool
    nuisance_rank_deficient: bool
    rank_deficient: bool
    nullspace: np.ndarray
    gauge_vectors: np.ndarray


def local_schur_diagnostic(
    J_phys: np.ndarray, J_nuis: np.ndarray, cov: np.ndarray | None = None, rtol: float = 1e-9
) -> SchurDiagnosticResult:
    """Whiten and project, using the original physical scale to detect cancellation.

    Stack real and imaginary rows jointly for complex responses. Columns of
    nullspace are physical directions lost after projection. Columns of
    gauge_vectors are full (physical, nuisance) shifts annihilating [G N].
    The minimum singular value refers to (I-P_N)G, before squaring. Angles
    between the nonzero column spaces are in radians, smallest first.
    """
    if not 0 < rtol < 1:
        raise ValueError("rtol must be in (0, 1)")
    if any(np.iscomplexobj(a) for a in (J_phys, J_nuis, cov)):
        raise ValueError("stack real and imaginary observations before whitening")
    G, N = np.asarray(J_phys, dtype=float), np.asarray(J_nuis, dtype=float)
    if G.ndim != 2 or N.ndim != 2 or not G.size or G.shape[0] != N.shape[0]:
        raise ValueError("expected matched Jacobian matrices with physical columns")
    joint = np.column_stack((G, N))
    if not np.isfinite(joint).all():
        raise ValueError("Jacobians must be finite")
    if cov is not None:
        cov = np.asarray(cov, dtype=float)
        if cov.shape != (len(G), len(G)) or not np.allclose(cov, cov.T, rtol=1e-12, atol=0):
            raise ValueError("cov must be symmetric and match the observation count")
        if not np.isfinite(cov).all():
            raise ValueError("cov must be finite")
        joint = solve_triangular(np.linalg.cholesky(cov), joint, lower=True)
        G, N = np.hsplit(joint, [G.shape[1]])

    def decompose(A, scale=None):
        # Keep all right singular vectors, even for wide matrices.
        U, s, Vt = np.linalg.svd(A, full_matrices=A.shape[0] < A.shape[1])
        cutoff = rtol * (s.max(initial=0) if scale is None else scale)
        rank = int(np.count_nonzero(s > cutoff))
        return U[:, :rank], s[:rank], Vt[rank:].T

    Qg, sg, _ = decompose(G)
    Qn, sn, nuisance_null = decompose(N)
    residual = G - Qn @ (Qn.T @ G)
    _, singular, nullspace = decompose(residual, sg.max(initial=0))
    # Lift the projected physical nullspace with minimum-norm compensating
    # nuisance shifts. A single cutoff on [G N] could mistake a unit change
    # on one axis for a gauge when the other axis has much larger units.
    shifts = -np.linalg.pinv(N, rcond=rtol) @ (G @ nullspace)
    gauges = np.block(
        [
            [nullspace, np.zeros((G.shape[1], nuisance_null.shape[1]))],
            [shifts, nuisance_null],
        ]
    )
    gauges /= np.linalg.norm(gauges, axis=0)
    angles = np.sort(subspace_angles(Qg, Qn)) if len(sg) and len(sn) else np.empty(0)
    eigenvalues = np.pad(singular[::-1] ** 2, (nullspace.shape[1], 0))
    return SchurDiagnosticResult(
        schur=residual.T @ residual,
        eigenvalues=eigenvalues,
        min_nonzero_singular_value=float(singular[-1]) if len(singular) else None,
        principal_angles=angles,
        physical_rank=len(sg),
        nuisance_rank=len(sn),
        rank=len(singular),
        physical_rank_deficient=len(sg) < G.shape[1],
        nuisance_rank_deficient=len(sn) < N.shape[1],
        rank_deficient=bool(nullspace.shape[1]),
        nullspace=nullspace,
        gauge_vectors=gauges,
    )


def paired_power_sample_size(
    effect: float = 0.10, discordance: float = 0.30, alpha: float = 0.05, power: float = 0.80
) -> int:
    """Normal planning approximation for independent paired binary decisions."""
    if not 0 < effect <= discordance <= 1 or not 0 < power < 1 or not 0 < alpha < 1:
        raise ValueError("invalid paired planning parameters")
    z = _quantile(alpha / 2) + ndtri(power)
    return math.ceil(z**2 * (discordance - effect**2) / effect**2)


def zero_event_sample_size(limit: float = 0.01, alpha: float = 0.05) -> int:
    """Smallest n with a one-sided zero-event upper bound strictly below limit."""
    if not 0 < limit < 1 or not 0 < alpha < 1:
        raise ValueError("limit and alpha must be probabilities")
    survival = 1 - limit
    if survival == 1:
        # The complement itself rounds to one. Keep the rate in log1p units.
        return math.floor(math.log(alpha) / math.log1p(-limit)) + 1
    n = math.floor(math.log(alpha) / math.log(survival)) + 1
    while survival**n >= alpha:
        n += 1
    while n > 1 and survival ** (n - 1) < alpha:
        n -= 1
    return n


def run_phase0_analytic_controls() -> dict:
    """Five dimensionless controls. All outcomes are computed from observable designs."""
    m, alpha = 0.75, 0.05
    direct = ComparisonEdge("direct", 0, 3, 0.35, 1.0, 1.0)
    chain = tuple(ComparisonEdge(str(i), i, i + 1, 0.01, 0.55, 1.0) for i in range(3))
    crossed = MeasurementNetwork(4, chain)
    single = MeasurementNetwork(4, (direct,))
    two_path = MeasurementNetwork(4, (direct, *chain))
    passive = MeasurementNetwork(4, (ComparisonEdge("passive", 0, 3, 0.005, 1, 1), *chain))

    k, g = 2.0, 3.0
    u = np.linspace(-1.0, 1.0, 9)
    jac = np.column_stack((g * u, k * u, np.ones_like(u)))
    ungrounded = local_schur_diagnostic(jac[:, :1], jac[:, 1:])
    reference = np.vstack((jac, [0, 1, 1]))  # Independently known input, reading g + b.
    grounded = local_schur_diagnostic(reference[:, :1], reference[:, 1:])
    floating = MeasurementNetwork(3, chain[:1]).solve_minimax_budget(0, 2, m, alpha)
    anchored = MeasurementNetwork(3, chain[:2]).solve_minimax_budget(0, 2, m, alpha)
    n = np.ceil(anchored.counts)
    error = ndtr((0.02 - m) / (0.55 * np.sqrt(np.sum(1 / n))))

    # Best affine recalibration of the incumbent and best one-mode law.
    y = 2 * u + 0.4 * u**2

    def lack_of_fit(design):
        fit = np.linalg.lstsq(design, y, rcond=None)[0]
        return float(np.linalg.norm(y - design @ fit))

    drift = lack_of_fit(np.column_stack((u, np.ones_like(u))))
    incumbent = lack_of_fit(u[:, None])
    unresolved = min(drift, incumbent) > 1e-10
    return {
        "two_path_crossover": {
            "crossover_budget": crossover_budget(0.35, 1, 0.03, 1.65, alpha),
            "direct_radius": single.minimum_resolvable_margin(0, 3, 15, alpha),
            "crossed_radius": crossed.minimum_resolvable_margin(0, 3, 15, alpha),
            "best_radius": two_path.minimum_resolvable_margin(0, 3, 15, alpha),
            "direct_error": single.solve_dual_lp(0, 3, m).error_lower_bound(15),
            "crossed_error": crossed.solve_dual_lp(0, 3, m).error_lower_bound(15),
            "direct_integer_cost": single.solve_shared_decisions_general(
                [(0, 3, m)], integer=True
            ).budget,
            "crossed_integer_cost": crossed.solve_shared_decisions_tree(
                [(0, 3, m)], integer=True
            ).budget,
        },
        "impossible_common_gain": {
            "rank": ungrounded.rank,
            "gauge_vectors": ungrounded.gauge_vectors.tolist(),
            "budget": floating.budget,
            "error_lower_bound": floating.dual.error_lower_bound(15),
        },
        "positive_reference_rescue": {
            "rank": grounded.rank,
            "budget": anchored.budget,
            "integer_error": float(error),
        },
        "identifiable_passive": {
            "path": passive.solve_minimax_budget(0, 3, m, alpha).path,
            "radius": passive.minimum_resolvable_margin(0, 3, 15, alpha),
        },
        "model_inadequacy_only": {
            "affine_residual": drift,
            "one_mode_residual": incumbent,
            "verdict": "UNRESOLVED_STRUCTURAL_INADEQUACY" if unresolved else "MODEL_COMPATIBLE",
        },
    }
