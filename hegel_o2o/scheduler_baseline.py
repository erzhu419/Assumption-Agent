"""Public finite-belief scheduler, privileged calibration and priced controls."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from typing import Callable

from .domains.base import DomainAdapter, ObservationView
from .kernel import HegelKernel, RebuildResult
from .manifest import DecisionFamily
from .reward_and_replay import A, B, PARITY, finite_bellman
from .types import EpisodeState, EpistemicNode, ProbeQuery, exact


def _receipts(adapter, view):
    queries = {q.name: q for q in view.probes}
    return tuple((queries[e.target_id], e.outcome) for e in adapter.kernel.journal.entries
                 if e.kind == "observation" and e.target_id in queries and not e.payload)


class _Planner:
    """Normalize client weights before applying utility costs and monetary limits."""

    def __init__(self, model, view, receipts, remaining):
        self.remaining = remaining
        self.lambda_c = view.lambda_c
        self.prices = {q.name: p for q, p in zip(view.probes, view.probe_prices, strict=True)}
        tests = dict(model.tests)
        prior = model.prior
        for query, outcome in receipts:
            if query not in view.probes:
                raise ValueError("Receipt outside the declared probe menu")
            vector = model.tests[query.name]
            posterior = tuple(p if bit == outcome else F() for p, bit in zip(prior, vector))
            mass = sum(posterior)
            if not mass:
                raise ValueError("Impossible receipt under the declared model")
            prior = tuple(p / mass for p in posterior)
            tests.pop(query.name, None)
        denominator = sum(w for _, w in model.clients)
        clients = tuple((vector, w / denominator) for vector, w in model.clients)
        self.belief = DecisionFamily(clients, tests, prior)

    def _plan(self, depth):
        tests = {name: (vector, self.prices[name]) for name, vector in self.belief.tests.items()}
        return finite_bellman(self.belief.clients, tests, depth, self.belief.prior,
                              remaining=self.remaining, lambda_c=self.lambda_c)

    def one_step_evsi_policy(self):
        return self._plan(1)

    def bounded_depth2_policy(self):
        return self._plan(2)


class ExactOracleCalibrator(_Planner):
    """Privileged analyst-only G0 Bellman oracle with true targets and prevalence."""

    def __init__(self, adapter: DomainAdapter, family: str, *, lambda_c=F(1)):
        view = adapter.observe(family, lambda_c=lambda_c)
        super().__init__(adapter.decision_family(family), view, _receipts(adapter, view),
                         adapter.kernel.remaining_budget)


class DeterministicScheduler(_Planner):
    """Algorithmic rival using only the actor view, paid receipts and available funds."""

    def __init__(self, view: ObservationView, receipts=(), remaining=None):
        if not isinstance(view, ObservationView) or len(view.probes) != 2:
            raise ValueError("Expected the public finite task projection")
        tests = dict(zip((q.name for q in view.probes), (A, B), strict=True))
        if view.estimated_operation == "linked":
            targets = tuple(tests[name] for name in view.client_probe_aliases)
        elif view.estimated_operation == "parity":
            targets = (PARITY,)
        else:
            raise ValueError("Unsupported public task semantics")
        clients = tuple(zip(targets, view.weights, strict=True))
        estimate = DecisionFamily(clients, tests, view.estimated_prior)
        super().__init__(estimate, view, receipts, remaining)

    def choose(self, depth: int) -> ProbeQuery | tuple[int, ...]:
        """Prefer stopping on ties, then use lexical probe order and modal decisions."""
        _, choices = self._plan(depth)
        if "stop" not in choices:
            return self.belief.queries[choices[0]]
        return tuple(int(sum(p * bit for p, bit in zip(self.belief.prior, y)) > F(1, 2))
                     for y, _ in self.belief.clients)


@dataclass(frozen=True)
class Decision:
    probes: tuple[ProbeQuery, ...]
    decisions: tuple[int, ...]
    cumulative_episode_utility: F
    continuation_utility: F


def run_scheduler(adapter: DomainAdapter, family: str, depth=2, *, lambda_c=F(1)) -> Decision:
    """Host driver. Only the host can execute probes, seal vectors and compute utility."""
    if depth not in (1, 2) or exact(lambda_c) < 0:
        raise ValueError("Invalid depth or cost coefficient")
    kernel = adapter.kernel
    before = adapter.manifest.expenditure(kernel.journal)
    probes = []
    if kernel.state is EpisodeState.ACTIVE:
        view = adapter.observe(family, lambda_c=lambda_c)
        for left in range(depth, -1, -1):
            policy = DeterministicScheduler(view, _receipts(adapter, view), kernel.remaining_budget)
            action = policy.choose(left)
            if isinstance(action, tuple):
                adapter.seal_family(family, action, lambda_c)
                break
            adapter.probe(action)
            probes.append(action)
    decisions = kernel.terminal_decisions
    cumulative = adapter.evaluate_family(family, decisions, lambda_c)
    return Decision(tuple(probes), decisions, cumulative, cumulative + lambda_c * before)


class FullRebuildBaseline:
    def __init__(self, kernel: HegelKernel):
        self.kernel = kernel

    def run(self) -> RebuildResult:
        self.kernel.charge("rebuild")
        return self.kernel.full_rebuild()


@dataclass(frozen=True)
class FlatVerification:
    passed: frozenset[str]
    contradicted: frozenset[str]
    spend: F


class FlatNoBlanketControl:
    """Check each artifact independently and account for every direct verdict.

    The host quarantines contradictions immediately. Only the flat verifier
    determines the direct pass set. Deployment still requires host approval.
    """

    def __init__(self, kernel: HegelKernel):
        self.kernel = kernel

    def run(self, contradicts: Callable[[EpistemicNode], bool]) -> FlatVerification:
        passed, failed = set(), set()
        spend = F()
        records = [self.kernel.archive[key, node.version] for key, node in self.kernel.nodes.items()]
        for node in sorted(records, key=lambda n: n.node_id):
            verdict, price = self.kernel.check_direct(node, contradicts)
            spend += price
            (failed if verdict else passed).add(node.node_id)
        return FlatVerification(frozenset(passed), frozenset(failed), spend)
