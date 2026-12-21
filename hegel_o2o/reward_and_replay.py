"""Exact finite calibration, downstream utility and train-only paired replay."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass, field
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from multiprocessing import get_context
from multiprocessing.util import Finalize
from random import Random
from threading import Lock

from .domains.base import DomainAdapter, ObservationView, Split, SplitCustodyError
from .kernel import BudgetExceeded, ObservationJournal
from .manifest import ExperimentManifest
from .types import (
    ActionVerb, EvidenceKind, ProbeQuery, WireAction, exact,
)

STATE = tuple(product((0, 1), repeat=2))
A = tuple(a for a, b in STATE)
B = tuple(b for a, b in STATE)
PARITY = tuple(a ^ b for a, b in STATE)
FAIR = (F(1, 4),) * 4


def finite_bellman(clients, tests, budget, prior, *, remaining=None, lambda_c=F(1)):
    """Return exact value and all optimal first moves on a finite binary task.

    The depth limit is a number of probes. The optional remaining budget is
    monetary and constrains every path, independently of expected penalties.
    """
    prior = tuple(map(exact, prior))
    clients = tuple((tuple(y), exact(w)) for y, w in clients)
    tests = {key: (tuple(x), exact(c)) for key, (x, c) in tests.items()}
    if (sum(prior) != 1 or min(prior) < 0 or type(budget) is not int or budget < 0
            or exact(lambda_c) < 0 or "stop" in tests
            or (remaining is not None and exact(remaining) < 0)):
        raise ValueError("Invalid prior, action or budget")
    for vector, price in (*clients, *tests.values()):
        if len(vector) != len(prior) or price < 0 or set(vector) - {0, 1}:
            raise ValueError("Invalid vector or price")

    @lru_cache(None)
    def mass(cell):
        return sum((prior[i] for i in cell), F())

    @lru_cache(None)
    def solve(cell, menu, depth, funds):
        def split(vector):
            return tuple(tuple(i for i in cell if vector[i] == bit) for bit in (0, 1))

        total = mass(cell)
        scores = {"stop": sum((w * max(map(mass, split(y))) for y, w in clients), F()) / total}
        if depth:
            for key in menu:
                x, price = tests[key]
                if funds is not None and price > funds:
                    continue
                after = None if funds is None else funds - price
                rest = tuple(k for k in menu if k != key)
                scores[key] = sum(
                    mass(part) * solve(part, rest, depth - 1, after)[0]
                    for part in split(x) if part
                ) / total - lambda_c * price
        best = max(scores.values())
        return best, tuple(sorted(k for k in scores if scores[k] == best))

    return solve(tuple(i for i, p in enumerate(prior) if p), tuple(sorted(tests)), budget, remaining)


def optimum(clients, tests, budget, prior=FAIR):
    """Analyst-only historical oracle using raw weights and raw payout prices.

    Episode planning and evaluation use normalized weights instead.
    """
    if len(prior) != len(STATE):
        raise ValueError("Expected four worlds")
    return finite_bellman(clients, tests, budget, prior)


def demand(m, n, c):
    """Historical raw payout fixture. A normalized debit p costs (m + n) * p here."""
    return optimum([(A, m), (B, n)], {"a": (A, c), "b": (B, c)}, 1)


def complement(k, cost=F(1, 10)):
    return optimum([(PARITY, 1)], {"a": (A, cost), "b": (B, cost)}, k)


def common_plans(receipts, feasible):
    if not receipts or len(receipts) != len(feasible):
        raise ValueError("One receipt and plan set required per world")
    cells = {}
    for receipt, plans in zip(receipts, feasible):
        if receipt in cells:
            cells[receipt].intersection_update(plans)
        else:
            cells[receipt] = set(plans)
    return cells


def compute_downstream_utility(
    manifest: ExperimentManifest, outcomes: Mapping[str, F | bool],
    journal: ObservationJournal, lambda_c: F = F(1),
) -> F:
    """Score all frozen clients and debit the bound episode journal exactly once."""
    if type(manifest) is not ExperimentManifest or type(journal) is not ObservationJournal:
        raise SplitCustodyError("Scoring requires a frozen experiment and its host journal")
    spent = manifest.expenditure(journal)
    clients = manifest.obligations
    if outcomes.keys() - {o.obligation_id for o in clients} or exact(lambda_c) < 0:
        raise ValueError("Unknown client or negative cost multiplier")

    def utility(client):
        value = outcomes.get(client.obligation_id, 0)
        return F(int(value)) if type(value) is bool else exact(value)

    gross = sum(o.weight * utility(o) for o in clients)
    denominator = sum(o.weight for o in clients)
    return gross / denominator - lambda_c * spent


@dataclass(frozen=True)
class ConstraintSpec:
    """The G0 projection interval applies to every multiplier at every use."""

    keys: frozenset[str] = field(init=False, default=frozenset((
        "collateral_harm", "unsupported_attempts", "coverage_deficit",
    )))
    lower: F = field(init=False, default=F(0))
    upper: F = field(init=False, default=F(5))

    def validate(self, violations, multipliers):
        if violations.keys() != self.keys or multipliers.keys() != self.keys:
            raise ValueError("Supply the complete frozen constraint set")
        for key in sorted(self.keys):
            nu = exact(multipliers[key])
            if not self.lower <= nu <= self.upper:
                raise ValueError("Multiplier outside the frozen interval")
            yield key, exact(violations[key]), nu


CONSTRAINTS = ConstraintSpec()


def compute_lagrangian_surrogate(j_val: F, violations: Mapping[str, F],
                                 dual_multipliers: Mapping[str, F]) -> F:
    terms = CONSTRAINTS.validate(violations, dual_multipliers)
    return exact(j_val) - sum(g * nu for _, g, nu in terms)


def update_dual_multipliers(dual_multipliers: Mapping[str, F], violations: Mapping[str, F],
                            step_size: F, upper_bound: F = CONSTRAINTS.upper) -> dict[str, F]:
    if exact(step_size) < 0 or exact(upper_bound) != CONSTRAINTS.upper:
        raise ValueError("Invalid projected dual step or altered multiplier bound")
    return {k: min(CONSTRAINTS.upper, max(CONSTRAINTS.lower, nu + step_size * g))
            for k, g, nu in CONSTRAINTS.validate(violations, dual_multipliers)}


def compute_rloo_advantages(scores: Sequence[F]) -> tuple[F, ...]:
    values = tuple(map(exact, scores))
    n = len(values)
    if n < 2:
        raise ValueError("Need sibling trajectories")
    total = sum(values)
    return tuple(score - (total - score) / (n - 1) for score in values)


loo = compute_rloo_advantages


@dataclass(frozen=True)
class BranchResult:
    evidence: EvidenceKind
    value: F | None
    cost: F
    remaining_budget: F | None


@dataclass(frozen=True)
class ForkResult:
    left: BranchResult
    right: BranchResult

    @property
    def delta(self) -> F | None:
        if self.left.value is None or self.right.value is None:
            return None
        return self.left.value - self.right.value


Policy = Callable[[ObservationView, tuple[tuple[ProbeQuery, int], ...], Random, F | None],
                  ProbeQuery | tuple[int, ...]]


def _release_snapshot(channel, process):
    """Stop the snapshot before multiprocessing joins its children at exit."""
    with channel, closing(process):
        try:
            channel.send(None)
        except OSError:
            pass  # The snapshot already exited.
        process.join()


class CounterfactualForkReplay:
    """A cache lives only for one frozen train episode and its continuation.

    A policy receives the public view, paid receipts, matched random stream
    and remaining funds. A terminal vector is scored by the private simulator.
    Supported single-use probes are deterministic, independent interventions.
    The policy must use the supplied RNG and keep state in process-local memory.
    Call close() to release the snapshot process before garbage collection.
    """

    def __init__(self, simulator: DomainAdapter, family: str, rng: Random, mu: Policy, *,
                 cached_queries: Iterable[ProbeQuery], lambda_c: F = F(1)):
        if simulator.split is not Split.TRAIN:
            raise SplitCustodyError("Only train simulations can be forked")
        simulator.manifest.check(simulator.kernel.tariffs, simulator.obligations)
        if exact(lambda_c) < 0:
            raise ValueError("Negative price multiplier")
        self._snapshot = deepcopy(simulator)
        self._rng_state = rng.getstate()
        if not callable(mu):
            raise TypeError("Expected a continuation policy")
        self._family = family
        self._lambda = exact(lambda_c)
        self._view = self._snapshot.observe(family, lambda_c=self._lambda)
        task = simulator.manifest.decision_family(simulator._parent_id, family)
        self._cache = {q: task.tests[q.name][simulator._world] for q in cached_queries
                       if q in self._view.probes}
        self._pairs = 0
        self._start_snapshot(mu)

    def _start_snapshot(self, mu):
        # Fork now to freeze globals, helper defaults, classes and closure cells
        # together. Only descendants of this snapshot ever invoke the policy.
        context = get_context("fork")
        self._lock = Lock()
        self._channel, server = context.Pipe()
        snapshot = context.Process(target=self._serve_snapshot, args=(server, mu))
        with server:
            snapshot.start()
        self._cleanup = Finalize(self, _release_snapshot, (self._channel, snapshot),
                                 exitpriority=0)

    def close(self):
        with self._lock:
            self._cleanup()

    def _serve_snapshot(self, server, policy):
        self._channel.close()
        self._policy = policy
        with server:
            while True:
                try:
                    request = server.recv()
                except EOFError:
                    return
                if request is None:
                    return
                try:
                    result = self._fork_worker(*request)
                except Exception as error:
                    result = error
                server.send(result)

    def _branch(self, action: ProbeQuery | WireAction) -> BranchResult:
        simulator = self._snapshot
        kernel = simulator.kernel
        mu = self._policy
        rng = Random(0)
        rng.setstate(self._rng_state)
        before = simulator.manifest.expenditure(kernel.journal)
        receipts = [(q, entry.outcome) for entry in kernel.journal.entries
                    if entry.kind == "observation" for q in self._view.probes
                    if (q.name, q.arguments) == (entry.target_id, entry.payload)]
        used = {q for q, _ in receipts}

        def result(gross=None):
            cost = simulator.manifest.expenditure(kernel.journal) - before
            if gross is None:
                return BranchResult(EvidenceKind.UNKNOWN, None, cost, kernel.remaining_budget)
            return BranchResult(EvidenceKind.FINITE_WITNESS, gross - self._lambda * cost,
                                cost, kernel.remaining_budget)

        try:
            if isinstance(action, WireAction):
                if action.verb == ActionVerb.ABSTAIN:
                    kernel.execute(action)
                    return result(F())
                if action.verb != ActionVerb.PROBE:
                    return result()
                action = action.payload
            if not isinstance(action, ProbeQuery):
                return result()
            while isinstance(action, ProbeQuery):
                if action in used or action not in self._cache:
                    return result()
                # The ordinary host path charges exactly once, including on cache hits.
                value = kernel._paid_probe(action, self._cache.__getitem__)
                used.add(action)
                receipts.append((action, value))
                action = mu(self._view, tuple(receipts), rng, kernel.remaining_budget)
        except BudgetExceeded:
            return result()
        if (not isinstance(action, tuple) or len(action) != len(self._view.weights)
                or any(type(bit) is not int or bit not in (0, 1) for bit in action)):
            return result()
        simulator.seal_family(self._family, action, self._lambda)
        utility = simulator.evaluate_family(self._family, action, self._lambda)
        cost = kernel.journal.total_spend - before
        return BranchResult(EvidenceKind.FINITE_WITNESS, utility + self._lambda * before,
                            cost, kernel.remaining_budget)

    def _run_worker(self, sender, action):
        with sender:
            try:
                sender.send(self._branch(action))
            except Exception as error:
                sender.send(error)

    def _fork_worker(self, action):
        """Give each branch a private copy of the original snapshot."""
        context = get_context("fork")
        receiver, sender = context.Pipe(duplex=False)
        worker = context.Process(target=self._run_worker, args=(sender, action))
        with receiver, sender, closing(worker):
            worker.start()
            sender.close()
            try:
                result = receiver.recv()
            finally:
                worker.join()
            if worker.exitcode:
                raise RuntimeError("Isolated continuation failed")
            return result

    def _isolated_branch(self, action):
        self._channel.send((action,))
        result = self._channel.recv()
        if isinstance(result, Exception):
            raise result
        return result

    def fork(self, a: ProbeQuery | WireAction, b: ProbeQuery | WireAction) -> ForkResult:
        with self._lock:
            if self._channel.closed:
                raise ValueError("Replay closed")
            if self._snapshot.split is not Split.TRAIN:
                raise SplitCustodyError("Only train simulations can be forked")
            if self._pairs >= 256:
                raise ValueError("Train fork limit exceeded")
            self._pairs += 1
            return ForkResult(self._isolated_branch(a), self._isolated_branch(b))
