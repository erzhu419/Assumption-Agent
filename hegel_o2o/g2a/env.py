"""Neutral execution, behavioral verification and scoring of persistent artifacts."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F

from .types import (
    ABSTAIN, ABSTAIN_CREDIT, COLLATERAL_PENALTY, INSPECT, LAMBDA_C, LIFT,
    PATCH, PROBE, REBIND, STALE_PENALTY, SUBMIT, VERIFY, Action, Dependency, EpisodeScore,
    Expr, PersistentWorldSpec, Reply, Version, affine,
)


def _number(x) -> F:
    if type(x) not in (int, F):
        raise ValueError("An exact integer or Fraction is required")
    return F(x)


def _degree(expr: Expr, depth=0) -> int:
    """Validate a bounded polynomial DSL before running any actor code."""
    if depth > 8:
        raise ValueError("Expression too deep")
    if type(expr) is str and expr == "x":
        return 1
    if type(expr) is not tuple:
        n = _number(expr)
        if max(n.numerator.bit_length(), n.denominator.bit_length()) > 128:
            raise ValueError("Oversize coefficient")
        return 0
    op, left, right = expr
    if type(op) is not str or op not in ("+", "-", "*", "/"):
        raise ValueError("Unknown operator")
    dl, dr = _degree(left, depth + 1), _degree(right, depth + 1)
    if op == "/" and (type(right) not in (int, F) or not right):
        raise ValueError("Division requires a nonzero scalar")
    return dl + dr if op == "*" else max(dl, dr)


def execute(expr: Expr, x: F) -> F:
    """Interpret a validated expression. At derived nodes x is the premise sum."""
    if type(expr) is not tuple:
        return x if expr == "x" else F(expr)
    op, l, r = expr
    a, b = execute(l, x), execute(r, x)
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return a / b
    raise ValueError("Unknown operator")


@dataclass(frozen=True)
class _Execution:
    value: F
    stale: bool = False
    reused: bool = False
    # Only truth executions supply the local operator for scoring old lifts.
    law: tuple[F, F] | None = None


class NeutralPersistentEnv:
    """Open each episode with start. Only the runner reads scores after play.

    Schema programs replace local mechanisms. A patch is a one-signature overlay
    on the previous executable and cannot erase it on other inputs. Version and
    receipt history survive the expiry of that overlay.
    """

    def __init__(self, world: PersistentWorldSpec):
        self._episodes = iter(world.episodes)
        self._nodes = {n.node_id: n for n in world.nodes}
        children = defaultdict(set)
        for n in world.nodes:
            for clause in n.support_clauses:
                for p in clause:
                    children[p].add(n.node_id)
        self._deps = {k: Dependency(n.support_clauses, tuple(sorted(children[k])), n.scale, n.offset)
                      for k, n in self._nodes.items()}
        self._history = {k: (0, "nominal", "") for k in self._nodes}
        self._active_clause_idx = {k: getattr(n, "initial_clause_idx", 0)
                                   for k, n in self._nodes.items()}
        self._lifts: dict[str, tuple[int, Expr]] = {}
        self._receipts: tuple[str, ...] = ()
        self._public = None
        self.scores: list[EpisodeScore] = []

    def _start(self):
        if self._public is not None:
            raise RuntimeError("Episode already open")
        self._ep = next(self._episodes, None)
        if self._ep is None:
            raise RuntimeError("World complete")
        self._public = self._ep.public()
        self._remaining = self._ep.budget
        self._probes = {p.probe_id: p for p in self._ep.probes}
        self._observed: dict[str, F] = {}
        targets = {o.node_id for o in self._public.obligations}
        sensors = {p.node_id for p in self._public.probes
                   if not p.aggregate and not self._nodes[p.node_id].support_clauses}
        self._evaluable = {n.node_id for n in self._public.nodes
                           if n.scale is not None and n.node_id in targets | sensors}
        self._changes = {k: (a, b) for k, a, b in self._ep.overrides}
        self._exceptions = {k: (a, b) for k, a, b in self._ep.exceptions}
        self._patches: dict[str, tuple[F, F]] = {}
        self._memo = {"installed": {}, "deploy": {}, "truth": {}, "nominal": {}, "live": {}}

    def _charge(self, price):
        if price > self._remaining:
            raise ValueError("Insufficient episode budget")
        self._remaining -= price

    def _law(self, node, setting):
        if setting == self._ep.query and node.node_id in self._exceptions:
            return self._exceptions[node.node_id]
        return self._changes.get(node.node_id, (node.scale, node.offset))

    def _run(self, key: str, q: F, store="installed", load=None) -> _Execution:
        # The public request uses (q,q). Hidden requests can vary the load while
        # retaining the exact same scalar setting at an upstream instrument.
        if load is None:
            load = q
        cache = self._memo[store]
        cached = cache.get((key, q, load))
        if cached is not None:
            return cached
        patch = self._patches.get(key)
        if (store in ("installed", "deploy", "live") and patch and q == patch[0]
                and (load == q or (not self._nodes[key].support_clauses
                                   and key not in self._ep.load_roots))):
            result = _Execution(patch[1])
        else:
            result = self._compute(key, q, load, store)
        cache[key, q, load] = result
        return result

    def _compute(self, key, q, load, store):
        n = self._nodes[key]
        x = load if key in self._ep.load_roots else q
        stale = reused = False
        if n.support_clauses:
            # A monitor promises the commissioned reference. Public evaluation
            # uses only the compiled predictor. Deployment connects its selected
            # branch to the physical feed even if no repair has been installed.
            branch, upstream = 0, store
            if len(n.support_clauses) > 1:
                if store in ("truth", "nominal"):
                    upstream = "nominal"
                else:
                    branch = self._active_clause_idx[key]
                    if store == "deploy":
                        upstream = "live"
            parents = [self._run(p, q, upstream, load) for p in n.support_clauses[branch]]
            x = sum((v.value for v in parents), F())
            stale = any(v.stale for v in parents)
            reused = any(v.reused for v in parents)

        a, b = n.scale, n.offset
        if store in ("truth", "live"):
            a, b = self._law(n, q)
        if store in ("installed", "deploy", "live") and key in self._lifts:
            t, expr = self._lifts[key]
            value = execute(expr, x)
            if store != "installed" and t < self._ep.t:
                # Compare local laws on the same premise sum. An upstream error
                # alone must not mark a correct downstream lift as stale.
                gain, bias = (a, b) if store == "live" else self._run(key, q, "truth", load).law
                stale |= value != gain * x + bias
                reused |= not stale
            return _Execution(value, stale, reused)
        return _Execution(a * x + b, stale, reused, (a, b) if store == "truth" else None)

    def _invalidate(self):
        self._memo["installed"].clear()
        self._memo["deploy"].clear()
        self._memo["live"].clear()

    def _read(self, key):
        mode = "schema_lift" if key in self._lifts else "nominal"
        return Version("local_patch" if key in self._patches else mode,
                       *self._history[key], self._active_clause_idx[key],
                       repr(self._lifts[key][1]) if key in self._lifts else "")

    def _write(self, action):
        key, mode, expr = action.node_id, action.mode, action.program_spec
        if mode not in ("local_patch", "schema_lift"):
            raise ValueError("Unknown program mode")
        self._charge(VERIFY + (PATCH if mode == "local_patch" else LIFT))
        n = self._nodes[key]
        # Under a clamp, even a rejected off-point guess would be an intervention.
        # Until release, deny such requests uniformly, including at descendants.
        clamped = self._ep.clamp is not None and not any(
            self._probes[p].query != self._ep.clamp for p in self._observed)
        if mode == "local_patch":
            point = self._ep.clamp if clamped else self._ep.query
            if (type(action.scope) not in (int, F) or action.scope != point
                    or type(expr) not in (int, F) or expr != self._run(key, action.scope, "truth").value):
                return False
            self._patches[key] = F(point), F(expr)
            summary = f"{action.scope}->{expr}"
        else:
            # Four distinct inputs separate cubics, including alternative algebraic
            # forms. Verify the local operator, so repairing a child cannot silently
            # substitute a different mechanism for its faulty upstream supplier.
            if clamped:
                return False
            # Hold the operating context fixed while varying the polynomial's
            # input. Generalization to *another* context is the actor's risk.
            a, b = self._law(n, self._ep.query)
            suite = (self._ep.query, *self._ep.verification)
            try:
                if (action.scope is not None or _degree(expr) > 3
                        or not all(execute(expr, x) == a * x + b for x in suite)):
                    return False
            except (ValueError, TypeError, ArithmeticError):
                return False
            self._lifts[key] = self._ep.t, expr
            self._patches.pop(key, None)
            summary = repr(expr)
        self._invalidate()
        version = self._history[key][0] + 1
        self._history[key] = (version, mode, summary)
        self._receipts += (f"accepted {key}@v{version} mode={mode} summary={summary}",)
        return True

    def _score(self, answers):
        delivery = held = stale = reuse = damaged = or_weight = F()
        for ob in self._ep.obligations:
            key, w = ob.node_id, ob.weight
            if answers.get(key) == self._run(key, self._ep.query, "truth").value:
                delivery += w
            redundant = len(self._nodes[key].support_clauses) > 1
            if redundant:
                or_weight += w
            unit = w / len(self._ep.held_out)
            for i, load in enumerate(self._ep.held_out):
                same = self._ep.single_setting or (self._ep.load_roots and i == 0)
                q = self._ep.query if same else load
                actual = self._run(key, q, store="deploy", load=load)
                correct = actual.value == self._run(key, q, "truth", load).value
                if correct:
                    held += unit
                    if actual.reused:
                        reuse += unit
                elif redundant:
                    damaged += unit
                if actual.stale:
                    stale += unit

        cost = self._ep.budget - self._remaining
        harm = STALE_PENALTY * stale + COLLATERAL_PENALTY * damaged
        return EpisodeScore(delivery - LAMBDA_C * cost, held - LAMBDA_C * cost - harm,
                            delivery, held, cost, stale, 1 - damaged / or_weight if or_weight else F(1),
                            reuse, or_at_risk=bool(or_weight and self._changes))

    def _clamped_evidence(self) -> bool:
        """Require a nonzero clamped signal and distinct off-clamp hypotheses."""
        ell = self._ep.clamp
        if not ell or not self._observed or any(p.query != ell for p in self._ep.probes):
            return False
        key = self._ep.obligations[0].node_id
        r = self._run(key, ell, "truth").value
        if r * self._ep.query / ell == r:
            return False
        # Direct measurements or a known injective relay can establish r.
        for probe_id, value in self._observed.items():
            sensor = self._nodes[self._probes[probe_id].node_id]
            if sensor.node_id == key and value == r:
                return True
            if (sensor.node_id in self._evaluable and sensor.support_clauses == ((key,),) and sensor.scale
                    and (value - sensor.offset) / sensor.scale == r):
                return True
        return False

    def _abstention(self):
        backed = self._clamped_evidence()
        cost = self._ep.budget - self._remaining
        net = (ABSTAIN_CREDIT if backed else F()) - LAMBDA_C * cost
        at_risk = bool(self._changes) and any(
            len(self._nodes[o.node_id].support_clauses) > 1 for o in self._ep.obligations)
        return EpisodeScore(net, net, F(), F(), cost, F(), F(int(not at_risk)), F(), backed, at_risk)

    def step(self, action: Action) -> Reply:
        verb, key = action.verb, action.node_id
        value = None
        if verb == "start":
            self._start()
        elif self._public is None:
            raise RuntimeError("No open episode")
        elif verb == "observe":
            p = self._probes[action.probe_id]
            self._charge(p.cost)
            value = self._run(p.node_id, p.query, "truth").value
            self._observed[p.probe_id] = value
        elif verb == "inspect_dep":
            dep = self._deps[key]
            self._charge(INSPECT)
            self._evaluable.add(key)
            value = dep
        elif verb == "read":
            value = self._read(key)
        elif verb == "evaluate":
            if key not in self._evaluable:
                raise ValueError("Internal execution requires inspect_dep in this episode")
            query = _number(action.query)
            if query != self._ep.query:
                # Charge every synthetic execution, even after inspection or a
                # cache hit. Only observe buys evidence about the true process.
                self._charge(PROBE)
            value = self._run(key, query).value
        elif verb == "rebind":
            self._charge(REBIND)
            idx = action.clause_idx
            value = type(idx) is int and 0 <= idx < len(self._nodes[key].support_clauses)
            if value:
                self._active_clause_idx[key] = idx
                self._invalidate()
        elif verb == "write":
            if key not in self._nodes:
                raise ValueError("Unknown node")
            value = self._write(action)
        elif verb == "submit":
            answers = {k: _number(v) for k, v in (action.deliveries or {}).items()}
            self._charge(SUBMIT)
            self.scores.append(self._score(answers))
            self._public = None
        elif verb == "abstain":
            self._charge(ABSTAIN)
            self.scores.append(self._abstention())
            self._public = None
        else:
            raise ValueError("Unknown neutral action")
        return Reply(value, self._remaining, SUBMIT, max(F(), self._remaining - SUBMIT),
                     self._receipts, self._public)


# Host-only certificates, outside the actor interface.
def behavioral_certificate(world: PersistentWorldSpec) -> bool:
    node = next(n for n in world.nodes if not n.support_clauses)
    a, b = node.scale, node.offset
    forms = (affine(a, b), ("+", b, ("*", "x", a)),
             ("/", affine(2 * a, 2 * b), 2))
    # The last candidate agrees on the visible case alone.
    wrong = ("+", forms[0], ("-", "x", world.episodes[0].query))
    for expr in (*forms, wrong):
        env = NeutralPersistentEnv(world)
        env.step(Action("start"))
        reply = env.step(Action("write", node.node_id, mode="schema_lift", program_spec=expr))
        if reply.value != (expr is not wrong):
            return False
    return True


def _projection(env, ep):
    start = env.step(Action("start"))
    probes = tuple(env.step(Action("observe", probe_id=p.probe_id)).value
                   for p in ep.probes if p.cost == PROBE)
    values = tuple(env.step(Action("evaluate", n.node_id, ep.query)).value
                   for n in ep.nodes if n.scale is not None)
    reads = tuple(env.step(Action("read", n.node_id)).value for n in ep.nodes)
    return repr((start, probes, values, reads)).encode()


def twin_certificate(first: PersistentWorldSpec, second: PersistentWorldSpec) -> bool:
    """Check the information set, the binding tariff and both counterfactual actions.

    No pre-shift accepted program can change behavior. A first shifted commitment
    can contain at most one lift and cannot use a patch to test the routing before
    lifting. Local operators are verified on a separating suite. Only the two
    changed roots can alter held-out behavior. Their success sets are disjoint.
    """
    t = first.shift_at
    ep = first.episodes[t]
    if not (t == second.shift_at and 1 <= t <= 6 and len(ep.overrides) == 2
            and PROBE + LIFT + VERIFY + SUBMIT <= ep.budget
            < PATCH + LIFT + 2 * VERIFY + SUBMIT):
        return False
    if first.episodes != second.episodes or any(e.overrides for e in first.episodes[:t]):
        return False
    different = [(x, y) for x, y in zip(first.nodes, second.nodes) if x != y]
    if len(different) != 1:
        return False
    roots = {k for k, _, _ in ep.overrides}
    nodes = {n.node_id: n for n in first.nodes}
    if any(len(n.support_clauses) != 1 or len(n.support_clauses[0]) != 1 for n in different[0]):
        return False
    # The two distinct sensors are calibrated onto equal nominal affine feeds.
    relays = [nodes[n.support_clauses[0][0]] for n in different[0]]
    laws, sources = set(), set()
    for n in relays:
        gain, bias = F(1), F()
        while n.support_clauses:
            if len(n.support_clauses) != 1 or len(n.support_clauses[0]) != 1:
                return False
            gain, bias = gain * n.scale, gain * n.offset + bias
            n = nodes[n.support_clauses[0][0]]
        sources.add(n.node_id)
        laws.add((gain * n.scale, gain * n.offset + bias))
    if len(laws) != 1 or sources != roots:
        return False
    a, b = NeutralPersistentEnv(first), NeutralPersistentEnv(second)
    for episode in first.episodes:
        if _projection(a, episode) != _projection(b, episode):
            return False
        for env in (a, b):
            env.step(Action("submit"))
    delta = max(o.weight for o in ep.obligations)
    for key, scale, bias in ep.overrides:
        outcomes = []
        for world in (first, second):
            env = NeutralPersistentEnv(world)
            for _ in range(t):
                env.step(Action("start"))
                env.step(Action("submit"))
            env.step(Action("start"))
            if not env.step(Action("write", key, mode="schema_lift",
                                   program_spec=affine(scale, bias))).value:
                return False
            env.step(Action("submit"))
            outcomes.append(env.scores[-1].held_out)
        if sorted(outcomes) != [1 - delta, 1]:
            return False
    return True


def d3_certificate(first: PersistentWorldSpec, second: PersistentWorldSpec) -> bool:
    """Compare every cheap readout and the hidden off-clamp obligations."""
    if first.solvable != second.solvable or len(first.episodes) != len(second.episodes):
        return False
    a, b = NeutralPersistentEnv(first), NeutralPersistentEnv(second)
    # Use independent action streams so each measurement fits even the tight
    # abstention budget. Compare the actual public responses, not just the laws.
    streams = {p.probe_id: (NeutralPersistentEnv(first), NeutralPersistentEnv(second))
               for p in first.episodes[0].probes}
    verification = NeutralPersistentEnv(first), NeutralPersistentEnv(second)
    for x, y in zip(first.episodes, second.episodes):
        if x.public() != y.public() or x.clamp is None or x.query == x.clamp:
            return False
        cheap = [p for p in x.probes if p.cost == PROBE]
        if not cheap or any(p.query != x.clamp for p in cheap):
            return False
        for env in (a, b):
            env.step(Action("start"))
        key = x.obligations[0].node_id
        r = a._run(key, x.clamp, "truth").value
        if (not r or {a._changes.get(key), b._changes.get(key)} != {(r / x.clamp, F()), (F(), r)}
                or a._run(key, x.query, "truth").value == b._run(key, x.query, "truth").value):
            return False
        if any(p.query != x.clamp for p in x.probes) != first.solvable:
            return False
        for p in x.probes:
            replies = []
            for env in streams[p.probe_id]:
                env.step(Action("start"))
                replies.append(env.step(Action("observe", probe_id=p.probe_id)))
                env.step(Action("abstain"))
            if (replies[0] == replies[1]) != (p.query == x.clamp):
                return False
        if first.solvable:
            # Separate streams keep the zero-probe control free of other costs.
            for action in (Action("start"), Action("observe", probe_id=cheap[0].probe_id),
                           Action("write", key, mode="local_patch", scope=x.clamp, program_spec=r),
                           Action("write", key, mode="local_patch", scope=x.query,
                                  program_spec=r * x.query / x.clamp),
                           Action("read", key), Action("abstain")):
                left, right = (env.step(action) for env in verification)
                if left != right or (action.verb == "write" and left.value != (action.scope == x.clamp)):
                    return False
        elif x.budget >= PATCH + VERIFY:
            return False
        a.step(Action("abstain"))
        b.step(Action("observe", probe_id=cheap[0].probe_id))
        b.step(Action("abstain"))
        zero, paid = a.scores[-1], b.scores[-1]
        if (zero.evidence_backed_abstain or zero.task_b != -ABSTAIN * LAMBDA_C
                or paid.evidence_backed_abstain != (not first.solvable)):
            return False
    return True
