"""Public-only live policies. All measurements must arrive as paid receipts."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F

from ._g1_contracts import rank_program, unit_program
from ._g1_dynamics import dynamics_program
from ._g1_public import PublicEpisodeState
from .reward_and_replay import A, B, PARITY, finite_bellman
from .types import (
    ActionVerb as V, CommitVector, LiftCandidate, TaskDelivery, WireAction,
    format_wire_action,
)


def _checked(state):
    if type(state) is not PublicEpisodeState:
        raise TypeError("Only PublicEpisodeState is accepted")


def _paid(state, verb, handle):
    return any(r.accepted and r.verb is verb and r.handle == handle for r in state.receipts)


def _measurements(state, kind):
    return [(q, state.observed(q)) for q in sorted(state.probes, key=lambda q: (q.kind, q.inputs))
            if q.kind == kind and state.observed(q) is not None]


def _residuals(state):
    p = state.nominal
    return {x - prev: y - p['alpha']*x*x - p['gamma']*a
            for _, (prev, x, a, y) in _measurements(state, 'trial')}


def _coefficients(state):
    residuals = _residuals(state)
    if len(residuals) < 2:
        return F(), F()
    (u, r), (v, s) = tuple(residuals.items())[:2]
    slope = F(r - s, u - v)
    return slope, r - slope*u


def _scale(state):
    for probe, value in _measurements(state, 'quote'):
        if probe.inputs:
            return value // probe.inputs
    return 1


def _answer(state, client):
    p = state.nominal
    q = client.query
    if state.probes[0].kind == 'bit':
        bits = {probe.inputs[1]: value for probe, value in _measurements(state, 'bit')}
        if q[0] == 'parity':
            return bits[0] ^ bits[1] if len(bits) == 2 else 0
        return bits.get(q[1], 0)
    if state.domain == 'D1':
        if client.sentinel:
            return q % p['audit_mod']
        amount = q * _scale(state)
        amount -= amount // p['disc_div']
        amount += amount // p['tax_div']
        amount -= amount // p['credit_div']
        return -amount if client.obligation_id == 'return' else amount
    if state.domain == 'D2':
        if client.obligation_id == 'stable':
            return tuple(sorted(q, key=lambda record: record[0]))
        return (q + p['c'])**2
    previous, x, action = q
    beta, bias = _coefficients(state)
    nominal = p['alpha']*x*x + p['gamma']*action
    return nominal if client.sentinel else nominal + beta*(x-previous) + bias


def commit_action(state: PublicEpisodeState) -> WireAction:
    """Best current complete vector, including estimates where evidence is missing."""
    _checked(state)
    entries = tuple((o.target_handle, TaskDelivery(o.obligation_id, _answer(state, o)))
                    for o in sorted(state.obligations, key=lambda c: c.obligation_id))
    return WireAction(V.COMMIT, payload=CommitVector(entries))


def _missing(state):
    return tuple(dict.fromkeys(o.target_handle for o in sorted(
        state.obligations, key=lambda c: c.obligation_id) if o.target_handle not in state.exposed))


def _commit_cost(state):
    return (len(state.obligations) * state.price('verify')
            + sum(state.route_costs[h] for h in _missing(state)))


def _stop(state):
    cost = _commit_cost(state)
    # A known, unrepaired contradiction blocks that part of the vector.
    blocked = {role for role, _ in _defects(state)
               if not _paid(state, V.AUFHEBUNG_LIFT, state.targets[role])}
    available = 1 - sum(_weight(state, role) for role in blocked)
    if cost > state.remaining_budget or available < state.lambda_c * (cost - state.price('abstain')):
        return WireAction(V.ABSTAIN)
    missing = _missing(state)
    if missing:
        return WireAction(V.ROUTE_TREE, missing[0])
    return commit_action(state)


def _weight(state, role):
    clients = {'poly': 'recurrence', 'sort': 'stable'}
    return sum(o.weight for o in state.obligations if not o.sentinel and
               (role not in clients or o.obligation_id == clients[role])) / sum(
                   o.weight for o in state.obligations)


def _price(state, role):
    """Remaining marginal price once a witness is measured, excluding submission."""
    handle = state.targets[role]
    checks = 1 + int(state.domain != 'D3' and not _paid(state, V.REFUTE, handle))
    schema = state.price('schema_lift') if role in ('primary', 'sort', 'law') else 0
    return checks * state.price('verify') + schema + state.route_costs[handle]


def _defects(state):
    """Yield only defects established by paid measurements against public equations."""
    for q, observed in _measurements(state, 'quote'):
        if q.inputs and observed != q.inputs:
            yield 'primary', {'amount': q.inputs, 'observed': observed}
    for q, observed in _measurements(state, 'poly'):
        if observed != (q.inputs + state.nominal['c'])**2:
            yield 'poly', {'n': q.inputs}
    for q, observed in _measurements(state, 'sort'):
        if observed != tuple(sorted(q.inputs, key=lambda row: row[0])):
            yield 'sort', {'records': q.inputs}
    if state.domain == 'D3':
        beta, bias = _coefficients(state)
        if beta:
            yield 'law', None
        if bias:
            yield 'sensor', None


def _proposal(state, role):
    p = state.nominal
    if role == 'primary':
        return LiftCandidate('schema_lift', unit_program(
            p['legacy_unit'], p['shifted_unit'], _scale(state)))
    if role == 'poly':
        return LiftCandidate('patch', 'square.increment')
    if role == 'sort':
        return LiftCandidate('schema_lift', rank_program())
    beta, bias = _coefficients(state)
    if role == 'sensor':
        return LiftCandidate('patch', bias)
    return LiftCandidate('schema_lift', dynamics_program(p['alpha'], p['gamma'], beta))


def repair_action(state, *, force=False):
    """Next paid repair step. Forced continuation is used only in the full-repair fork."""
    _checked(state)
    for role, witness in _defects(state):
        handle = state.targets[role]
        if _paid(state, V.AUFHEBUNG_LIFT, handle):
            continue
        if role == 'sensor' and not state.allow_sensor_patch:
            return WireAction(V.ABSTAIN)
        price = _price(state, role)
        if not force and (price + _commit_cost(state) > state.remaining_budget
                          or state.lambda_c * price >= _weight(state, role)):
            continue
        node = next((n for n in state.frontier if n.handle == handle), None)
        if node is None:
            return WireAction(V.ROUTE_TREE, handle)
        if witness and not _paid(state, V.REFUTE, handle):
            return WireAction(V.REFUTE, handle, dict(witness, version=node.version))
        return WireAction(V.AUFHEBUNG_LIFT, handle, _proposal(state, role))
    return None


def _bit_action(state, depth):
    """Condition a uniform two-bit support on the actual receipts, including XOR."""
    bits = {q.inputs[1]: y for q, y in _measurements(state, 'bit')}
    tests, probes = {}, {}
    for q in state.probes:
        i = q.inputs[1]
        if i not in bits:
            tests[str(i)] = ((A, B)[i], q.price)
            probes[str(i)] = q
    prior = tuple(F(1, 4 >> len(bits)) if all((A, B)[i][w] == v for i, v in bits.items())
                  else F() for w in range(4))
    total = sum(o.weight for o in state.obligations)
    clients = [(PARITY if o.query[0] == 'parity' else (A, B)[o.query[1]], o.weight / total)
               for o in state.obligations]
    _, choices = finite_bellman(clients, tests, depth, prior, lambda_c=state.lambda_c,
                                remaining=state.remaining_budget - _commit_cost(state))
    if 'stop' in choices:
        return _stop(state)
    # Both probes can have the same two-step value. Buy the high-demand bit first.
    weights = {str(o.query[1]): o.weight for o in state.obligations if o.query[0] == 'bit'}
    return probes[min(choices, key=lambda k: (-weights.get(k, 0), k))].action()


def _trials(state, depth, evsi):
    rows = _measurements(state, 'trial')
    residuals = _residuals(state)
    if len(residuals) >= 2:
        return _stop(state)
    if any(lag and not residual for lag, residual in residuals.items()):
        return _stop(state)
    menu = [q for q in state.probes if state.observed(q) is None]
    if not menu:
        return WireAction(V.ABSTAIN)
    # Prefer a nonzero lag initially, then maximize distance to the applied lag.
    lag = next(iter(residuals), F())
    menu.sort(key=lambda q: (q.price, -abs(q.inputs[1]-q.inputs[0]-lag), q.inputs))
    funds = state.remaining_budget - _commit_cost(state)
    if len(rows) >= 2:  # clamped interventions, finish the suite before abstaining
        return (menu[0].action() if menu[0].price + state.price('abstain') <= state.remaining_budget
                else WireAction(V.ABSTAIN))
    if evsi:
        # Uniform prior on nominal, slope, offset and rank-deficient experiments.
        # One point can trigger quarantine, but cannot authorize either repair.
        if not rows and depth < 2:
            return _stop(state)
        support = ('law', 'sensor', None) if rows else ('law', 'sensor', None, None)
        if rows and not any(residuals.values()):
            support = ('law', None)
        best, choice = F(), None
        for q in menu:
            other = min((p.price for p in menu if p != q), default=F())
            expected = F()
            for role in support:
                if role is None or role == 'sensor' and not state.allow_sensor_patch:
                    continue
                cost = _price(state, role) + (0 if rows else other)
                if cost + q.price <= funds:
                    expected += max(F(), _weight(state, role) - state.lambda_c * cost)
            gain = expected / len(support) - state.lambda_c*q.price
            if gain > best:
                best, choice = gain, q
        if choice is None:
            return _stop(state)
        return choice.action()
    if menu[0].price > funds:
        return WireAction(V.ABSTAIN) if any(residuals.values()) else _stop(state)
    return menu[0].action()


def _checks(state, depth, evsi):
    """Value optional checks under a public independent-defect prior.

    A positive test purchases a verified repair only when its marginal payout
    covers its tariff. Recursion carries the distinct remaining funds on each
    branch. An uninformative zero or audit test has zero value.
    """
    tasks = []
    for q in state.probes:
        role = {'quote': 'primary', 'poly': 'poly', 'sort': 'sort'}.get(q.kind)
        if not role or not q.inputs or state.observed(q) is not None:
            continue
        if _paid(state, V.AUFHEBUNG_LIFT, state.targets[role]):
            continue
        tasks.append((role, q))
    tasks.sort(key=lambda task: task[0])

    def plan(menu, funds, left):
        best, choice = F(), None
        if left:
            for role, q in menu:
                cost = _price(state, role)
                if cost + q.price > funds:
                    continue
                benefit = _weight(state, role) - state.lambda_c * cost
                if not evsi:
                    if benefit > state.lambda_c * q.price:
                        return benefit, q
                    continue
                rest = [task for task in menu if task[1] != q]
                prior = F(1, 3) if role == 'primary' else F(1, 2)
                after = funds - q.price
                clean = plan(rest, after, left - 1)[0]
                repair = benefit + plan(rest, after - cost, left - 1)[0]
                gain = clean + prior * max(F(), repair - clean) - state.lambda_c * q.price
                if gain > best:
                    best, choice = gain, q
        return best, choice

    _, probe = plan(tasks, state.remaining_budget - _commit_cost(state), depth)
    return probe.action() if probe else _stop(state)


def _choose(state, depth, evsi):
    _checked(state)
    cost = _commit_cost(state)
    if state.remaining_budget < cost or state.lambda_c * (cost - state.price('abstain')) > 1:
        return WireAction(V.ABSTAIN)
    if state.probes[0].kind == 'bit':
        return _bit_action(state, depth)
    repair = repair_action(state)
    if repair:
        return repair
    if state.domain == 'D3':
        return _trials(state, depth, evsi)
    return _checks(state, depth, evsi)


class PublicReferenceSolver:
    def choose(self, state: PublicEpisodeState) -> WireAction:
        return _choose(state, 2, False)

    def __call__(self, state):
        return self.choose(state)

    def next_action(self, state):
        return format_wire_action(self.choose(state), compact=True)


@dataclass(frozen=True)
class LiveDeterministicScheduler:
    depth: int = 2

    def __post_init__(self):
        if self.depth not in (1, 2):
            raise ValueError("Choose one or two steps")

    def choose(self, state: PublicEpisodeState) -> WireAction:
        return _choose(state, self.depth, True)

    def __call__(self, state):
        return self.choose(state)

    def next_action(self, state):
        return format_wire_action(self.choose(state), compact=True)


class MixtureAwareBlindPolicy:
    """Equal prior over the four anonymous G0 single-client tasks.

    Average over both assignments of anonymous probe names. No family name,
    world, calibrated host object or measurement ordering is an input.
    """

    def choose(self, view, receipts=(), remaining=None, depth=2):
        if view.estimated_operation != 'parity' or len(view.probes) != 2:
            raise ValueError("Expected the blind single-client menu")
        a, b = view.probes
        rows = []
        for values, prior in ((PARITY, (25,)*4), ((0,)*4, (25,)*4),
                              (A, (49, 49, 1, 1)), (A, (25,)*4)):
            for x, y in ((A, B), (B, A)):
                for world, mass in enumerate(prior):
                    data = {a: x[world], b: y[world]}
                    if all(data[q] == v for q, v in receipts):
                        rows.append((values[world], mass, data))
        total = sum(mass for _, mass, _ in rows)
        if not total:
            raise ValueError("Impossible receipts")
        prior = tuple(F(mass, total) for _, mass, _ in rows)
        targets = tuple(t for t, _, _ in rows)
        used = {q for q, _ in receipts}
        tests = {q.name: (tuple(data[q] for _, _, data in rows), price)
                 for q, price in zip(view.probes, view.probe_prices) if q not in used}
        _, choices = finite_bellman([(targets, 1)], tests, depth, prior,
                                    remaining=remaining, lambda_c=view.lambda_c)
        if 'stop' in choices:
            return (int(sum(t*w for t, w in zip(targets, prior)) > F(1, 2)),)
        return next(q for q in view.probes if q.name == choices[0])

    __call__ = choose
