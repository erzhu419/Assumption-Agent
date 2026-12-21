"""D1. Executable Python contracts for a small checkout service."""

from __future__ import annotations

import ast
import inspect
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType

from ..manifest import EXTERNAL_OBLIGATIONS
from ..schema_lift import Field, SchemaAST, SchemaError, d1_schema_fixture as schema_fixture, eval_ast
from ..types import EpistemicNode, EvidenceKind
from .base import DomainAdapter, VerificationResult, redundant_support_nodes
from .d1_pricing import (
    backup, default_route, discount, primary, quote, subtotal, tax, total, valid,
)


def preview(amount: int, unit: str, call) -> int:
    return call("cart.total")


def credit(amount: int, unit: str, call) -> int:
    return call("invoice.preview") // 20


def net(amount: int, unit: str, call) -> int:
    return call("invoice.preview") - call("invoice.credit")


def debit(amount: int, unit: str, call) -> int:
    if not call("dispatch.default"):
        raise ValueError("Unavailable default route")
    return call("invoice.net")


def refund(amount: int, unit: str, call) -> int:
    return -call("payments.debit")


def audit_quote(amount: int, unit: str, call) -> int:
    return call("units.backup")


def checksum(amount: int, unit: str, call) -> int:
    return call("audit.quote") % 97


def archive(amount: int, unit: str, call) -> int:
    return call("audit.checksum")


# Trusted primitives can call only the dependencies declared by their artifact.
_OPERATIONS = MappingProxyType({
    "units.backup": backup, "units.valid": valid,
    "dispatch.default": default_route, "cart.quote": quote, "cart.discount": discount,
    "cart.subtotal": subtotal, "tax.amount": tax, "cart.total": total,
    "invoice.preview": preview, "invoice.credit": credit, "invoice.net": net,
    "payments.debit": debit, "payments.refund": refund,
    "audit.quote": audit_quote, "audit.checksum": checksum, "audit.archive": archive,
})
_PRIMARY = "units.primary"


@dataclass(frozen=True)
class Contract:
    name: str
    calls: tuple[str, ...]
    guard: str | None

    def certificate(self) -> EpistemicNode:
        return EpistemicNode(
            self.name,
            artifact=self,
            support_clauses=(self.calls,) if self.calls else (),
            scope_guard_id=self.guard,
            namespace_tags=(self.name.partition(".")[0],),
        )


def _contracts():
    """Extract literal dependency calls from trusted host operations."""
    for key, fn in _OPERATIONS.items():
        calls = set()
        for node in ast.walk(ast.parse(inspect.getsource(fn))):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "ValueError":
                    continue
                if not (isinstance(node.func, ast.Name) and node.func.id == "call"
                        and len(node.args) == 1 and isinstance(node.args[0], ast.Constant)
                        and node.args[0].value in (*_OPERATIONS, _PRIMARY)):
                    raise ValueError("D1 requires literal calls to known operations")
                calls.add(node.args[0].value)
        guard = "dispatch.default" if "dispatch.default" in calls else None
        calls.discard(guard)
        yield Contract(key, tuple(sorted(calls)), guard)


CONTRACTS = tuple(_contracts())


def _invoke(nodes, name, amount, unit, candidate=None):
    """Resolve every nested invocation from one immutable graph snapshot."""
    @cache
    def run(key):
        artifact = candidate if candidate is not None and key == _PRIMARY else nodes[key].artifact
        if isinstance(artifact, SchemaAST):
            return eval_ast(artifact, {"amount": amount, "unit": unit})
        if not isinstance(artifact, Contract) or artifact.name != key:
            raise ValueError("Invalid service artifact")

        def call(dependency):
            if dependency not in artifact.calls and dependency != artifact.guard:
                raise ValueError("Undeclared service dependency")
            return run(dependency)

        return _OPERATIONS[artifact.name](amount, unit, call)

    return run(name)


def _expected(obligation, unit):
    """External checkout specification, independent of every local computation."""
    _, amount = obligation.query
    if obligation.untouched_sentinel:
        return amount % 97
    gross = primary(amount, unit)
    subtotal = gross - gross // 10
    total = subtotal + subtotal // 5
    value = total - total // 20
    return -value if obligation.obligation_id == "return" else value


class D1Contracts(DomainAdapter):
    domain = "D1"
    probe_names = ("zero", "quote", "archive")
    public_channels = ("amount", "historical_quote")
    obligations = EXTERNAL_OBLIGATIONS[domain]

    def __init__(self, parent_id: str = "g0", *, unit: str = "dollar", **kwargs):
        super().__init__(parent_id, **kwargs)
        self.mutate_upstream(unit)

    def mutate_upstream(self, unit: str) -> None:
        if unit not in ("cent", "dollar"):
            raise ValueError("Invalid upstream unit")
        self._unit = unit

    def _nodes(self):
        yield EpistemicNode(_PRIMARY, artifact=SchemaAST(Field("amount"), ("amount",)),
                            namespace_tags=("units",))
        yield from (contract.certificate() for contract in CONTRACTS)
        yield from redundant_support_nodes(_PRIMARY, "units.valid", "units.backup")

    def _observables(self):
        return {"amount": 25, "historical_quote": 0}

    def _measure(self, world, index):
        unit = "dollar" if (world >> (1 - index)) & 1 else "cent"
        return int(primary(1, unit) != 1)

    def _read(self, name):
        nodes = dict(self.kernel.nodes)
        if name == "archive":
            sentinel = next(o for o in self.frozen_obligations if o.untouched_sentinel)
            with self.kernel.probe_case(nodes[sentinel.query[0]], sentinel.query):
                actual = _invoke(nodes, *sentinel.query, self._unit)
                self._record_case(nodes, *sentinel.query, actual == _expected(sentinel, self._unit))
            return actual
        amount = 3 if name == "quote" else 0
        observed = primary(amount, self._unit)
        inputs = {"amount": amount, "unit": self._unit}
        with self.kernel.probe_case(nodes[_PRIMARY], (amount, observed), inputs=inputs):
            matches = _invoke(nodes, "cart.quote", amount, self._unit) == observed
            self._record_case(nodes, "cart.quote", amount, matches)
        return observed

    def decode_witness(self, target, payload):
        if (target != _PRIMARY or set(payload) != {"amount", "observed"}
                or any(type(v) is not int or v.bit_length() > 64 for v in payload.values())):
            raise ValueError("Invalid D1 price witness")
        return payload["amount"], payload["observed"]

    def _check_witness(self, target, witness):
        amount, observed = witness
        if target != _PRIMARY or primary(amount, self._unit) != observed:
            return False
        try:
            return _invoke(self.kernel.nodes, target, amount, self._unit) != observed
        except SchemaError:
            return True

    def _find_counterexample(self, node):
        for obligation in self.frozen_obligations:
            target, amount = obligation.query
            if node.node_id == _PRIMARY and not obligation.untouched_sentinel:
                witness = amount, primary(amount, self._unit)
                if self._contradicts(_PRIMARY, witness):
                    return witness
            elif node.node_id == target:
                value = _invoke(self.kernel.nodes, target, amount, self._unit)
                if value != _expected(obligation, self._unit):
                    return amount, value
        return None

    def _clients(self, nodes, obligations, candidate=None):
        return {o.obligation_id: _invoke(nodes, *o.query, self._unit, candidate) == _expected(o, self._unit)
                for o in obligations}

    def _record_case(self, nodes, target, amount, matches):
        if matches:
            self.kernel.record_verdict(nodes[target], EvidenceKind.FINITE_WITNESS, amount)
            return None
        witness = (amount, primary(amount, self._unit))
        if target != "audit.archive" and _invoke(nodes, _PRIMARY, amount, self._unit) != witness[1]:
            target = _PRIMARY
        else:
            witness = (amount, _invoke(nodes, target, amount, self._unit))
        self.kernel.record_verdict(nodes[target], EvidenceKind.DISPROVED, witness)
        return target, witness

    def _check(self):
        self.kernel.charge("verify", _PRIMARY)
        nodes = dict(self.kernel.nodes)
        clients = self._clients(nodes, self.frozen_obligations)
        failures = {}
        for obligation in self.frozen_obligations:
            failure = self._record_case(nodes, *obligation.query, clients[obligation.obligation_id])
            if failure:
                # Keep one representative per node in the summary and all cases in the journal.
                failures.setdefault(*failure)
        if not failures:
            self.kernel.record_verdict(nodes[_PRIMARY], EvidenceKind.BOUNDED_PASS)
        return clients, tuple(failures.items())

    def check_clients(self) -> dict[str, bool]:
        """Execute and account for the entire external contract, including the sentinel."""
        return self._check()[0]

    def verify(self) -> VerificationResult:
        _, failures = self._check()
        kind = EvidenceKind.DISPROVED if failures else EvidenceKind.BOUNDED_PASS
        return self._result(kind, failures, targets=(_PRIMARY,))

    def _verify_lift(self, original, candidate, witnesses, obligations, probes):
        if original.node_id != _PRIMARY:
            return False
        nodes = dict(self.kernel.nodes)
        sentinel = next(o for o in obligations if o.untouched_sentinel)
        node = nodes[sentinel.query[0]]
        if not self._check_sentinel(node, sentinel.query):
            return False
        def inputs(amount, observed):
            # Nonzero quotes identify the historical unit. For (0, 0) replay
            # dollars here as the legacy suite already checks cents at zero.
            unit = "cent" if amount and observed == amount else "dollar"
            if primary(amount, unit) != observed:
                raise ValueError("Invalid historical price")
            return {"amount": amount, "unit": unit}

        live = tuple(inputs(*witness) for witness in witnesses)
        if not schema_fixture().verify_live(candidate.artifact, live, previous=original.artifact,
                                            mode=candidate.mode, probes=probes):
            return False
        clients = self._clients(nodes, (o for o in obligations if not o.untouched_sentinel),
                                candidate.artifact)
        return all(clients.values())

    def _verify_delivery(self, node, delivery):
        for o in self.frozen_obligations:
            if delivery.obligation_id == o.obligation_id and node.node_id == o.query[0]:
                value = _invoke(self.kernel.nodes, *o.query, self._unit)
                expected = _expected(o, self._unit)
                if value != expected:
                    self._record_case(dict(self.kernel.nodes), *o.query, False)
                return type(delivery.value) is int and value == expected == delivery.value
        return False
