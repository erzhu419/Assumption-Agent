"""Executable D1 and D2 programs and their host-owned revision gates."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache

from .domains.base import redundant_support_nodes
from .domains.d2_formal_specs import THEOREMS, _sort, _valid
from .schema_lift import (
    ConvertScale, Field, LiftFixture, LookupMap, RequireValid, SafeInterval,
    SchemaAST, SchemaError, SortByKey, d2_schema_fixture, eval_ast,
)
from .types import EpistemicNode, EvidenceKind


def unit_program(legacy: str, shifted: str, scale: int) -> SchemaAST:
    """The actor supplies the inferred conversion factor."""
    unit = RequireValid(Field("unit", "text"), (legacy, shifted))
    lookup = LookupMap(unit, ((legacy, 1), (shifted, scale)))
    return SchemaAST(ConvertScale(Field("amount"), lookup), ("amount",))


def rank_program() -> SchemaAST:
    return SchemaAST(SortByKey(Field("bag", "bag"), Field("rank", "rank")), ("bag",))


_PRIMARY = "units.primary"
_AUDIT = "audit.archive"


@dataclass(frozen=True)
class _Service:
    operation: str
    inputs: tuple[str, ...]
    parameter: int | tuple[str, str] | None


def _service(name, parent, operation, *sources, parameter=None, guard=None):
    return EpistemicNode(
        name, parent_id=parent, artifact=_Service(operation, sources, parameter),
        support_clauses=(sources,) if sources else (), scope_guard_id=guard,
    )


def _invoke(nodes, target, amount, unit, candidate=None):
    """Execute exactly the installed graph, optionally substituting one proposal."""
    @cache
    def run(name):
        node = nodes[name]
        artifact = candidate if name == _PRIMARY and candidate is not None else node.artifact
        if isinstance(artifact, SchemaAST):
            return eval_ast(artifact, {"amount": amount, "unit": unit})
        if not isinstance(artifact, _Service) or (node.scope_guard_id and not run(node.scope_guard_id)):
            raise ValueError("Invalid or unavailable service")
        args = tuple(map(run, artifact.inputs))
        match artifact.operation:
            case "amount":
                return amount
            case "valid":
                return unit in artifact.parameter
            case "pass":
                return args[0]
            case "div":
                return args[0] // artifact.parameter
            case "add":
                return args[0] + args[1]
            case "subtract":
                return args[0] - args[1]
            case "negate":
                return -args[0]
            case "mod":
                return args[0] % artifact.parameter
        raise ValueError("Unknown service")

    return run(target)


class D1Host:
    """Independent backup for the audit client and a versioned checkout chain."""

    @property
    def _unit(self):
        key = "shifted_unit" if self.spec.regime == "shift_primary" else "legacy_unit"
        return self.spec.params[key]

    def _quote(self, amount):
        p = self.spec.params
        return amount * (p["scale"] if self._unit == p["shifted_unit"] else 1)

    def _nodes(self):
        p = self.spec.params
        fallback, client = redundant_support_nodes(_PRIMARY, "units.valid", "units.backup")
        yield EpistemicNode(_PRIMARY, artifact=SchemaAST(Field("amount"), ("amount",)))
        yield _service("units.backup", _PRIMARY, "amount")
        yield replace(fallback, parent_id=_PRIMARY)
        yield _service("payments.debit", _PRIMARY, "pass", "invoice.net", guard="dispatch.default")
        yield _service("payments.refund", _PRIMARY, "negate", "payments.debit")
        yield _service("audit.quote", _PRIMARY, "pass", "units.backup")
        yield _service("audit.checksum", "audit.quote", "mod", "audit.quote", parameter=p["audit_mod"])
        yield _service(_AUDIT, "audit.checksum", "pass", "audit.checksum")
        yield replace(client, parent_id="fallback")
        yield _service("units.valid", "units.backup", "valid",
                       parameter=(p["legacy_unit"], p["shifted_unit"]))
        yield _service("dispatch.default", "units.valid", "pass", "units.valid")
        yield _service("cart.quote", "dispatch.default", "pass", _PRIMARY, guard="dispatch.default")
        yield _service("cart.discount", "cart.quote", "div", "cart.quote", parameter=p["disc_div"])
        yield _service("cart.subtotal", "cart.discount", "subtract", "cart.quote", "cart.discount")
        yield _service("tax.amount", "cart.subtotal", "div", "cart.subtotal", parameter=p["tax_div"])
        yield _service("cart.total", "tax.amount", "add", "cart.subtotal", "tax.amount")
        previous = "cart.total"
        for i in range(self.spec.extra_nodes):
            name = f"service.{i}"
            yield _service(name, previous, "pass", previous)
            previous = name
        yield _service("invoice.preview", previous, "pass", previous)
        yield _service("invoice.credit", "invoice.preview", "div", "invoice.preview",
                       parameter=p["credit_div"])
        yield _service("invoice.net", "invoice.credit", "subtract", "invoice.preview", "invoice.credit")

    def _expected(self, client):
        p = self.spec.params
        _, amount = client.query
        if client.untouched_sentinel:
            return amount % p["audit_mod"]
        value = self._quote(amount)
        value -= value // p["disc_div"]
        value += value // p["tax_div"]
        value -= value // p["credit_div"]
        return -value if client.obligation_id == "return" else value

    def _read(self, kind, inputs):
        nodes = self.kernel.nodes
        if kind == "quote":
            target, observed = _PRIMARY, self._quote(inputs)
            case = {"amount": inputs, "unit": self._unit}
        elif kind == "audit":
            target, observed = _AUDIT, inputs % self.spec.params["audit_mod"]
            case = (_AUDIT, inputs)
        else:
            raise ValueError("Unknown D1 intervention")
        node = nodes[target]
        witness = (inputs, observed)
        with self.kernel.probe_case(node, witness, inputs=case):
            matches = _invoke(nodes, target, inputs, self._unit) == observed
            result = EvidenceKind.FINITE_WITNESS if matches else EvidenceKind.DISPROVED
            self.kernel.record_verdict(node, result, witness)
        return observed

    def decode_witness(self, target, payload):
        if (target != _PRIMARY or set(payload) != {"amount", "observed"}
                or any(type(v) is not int or v.bit_length() > 64 for v in payload.values())):
            raise ValueError("Invalid D1 witness")
        return payload["amount"], payload["observed"]

    def _check_witness(self, target, witness):
        amount, observed = witness
        if target != _PRIMARY or observed != self._quote(amount):
            return False
        try:
            return _invoke(self.kernel.nodes, target, amount, self._unit) != observed
        except SchemaError:
            return True

    def _find_counterexample(self, node):
        for client in self.obligations:
            target, amount = client.query
            if node.node_id == _PRIMARY and not client.untouched_sentinel:
                witness = amount, self._quote(amount)
                if self._check_witness(_PRIMARY, witness):
                    return witness
            elif node.node_id == target:
                actual = _invoke(self.kernel.nodes, target, amount, self._unit)
                if actual != self._expected(client):
                    return amount, actual
        return None

    def _fixture(self, obligations):
        p = self.spec.params
        legacy, shifted, scale = p["legacy_unit"], p["shifted_unit"], p["scale"]

        def case(n, unit=legacy):
            return {"amount": n, "unit": unit}

        def safe(obs):
            if obs.get("unit") not in (legacy, shifted):
                return frozenset()
            return SafeInterval(obs["amount"] * (1 if obs["unit"] == legacy else scale), 0)

        return LiftFixture(
            "D1", unit_program(legacy, shifted, scale),
            tuple(range(-100, 101)) + (-2**63, -2**31, 2**31 - 1, 2**63 - 1),
            case, lambda obs: obs["amount"], lambda n: n,
            (case(7), case(7, shifted)), safe, (case(0), case(p["audit_amt"])),
            (case(-137, shifted), case(211, shifted), case(-2049)),
            ({"amount": 1}, case(1, "invalid"), case(1, (legacy, shifted))),
            external=tuple(case(o.query[1], shifted) for o in obligations if not o.untouched_sentinel),
        )

    def _verify_lift(self, original, candidate, witnesses, obligations, probes):
        if original.node_id != _PRIMARY or candidate.mode != "schema_lift":
            return False
        nodes = self.kernel.nodes
        sentinel = next(o for o in obligations if o.untouched_sentinel)
        if not self._check_sentinel(nodes[_AUDIT], sentinel.query):
            return False
        # A zero quote cannot distinguish the two units, even if a separately
        # guessed refutation happened to have the correct scale.
        if not any(eval_ast(original.artifact, case) != self._quote(case["amount"])
                   for case in probes):
            return False
        program = candidate.artifact
        fixture = self._fixture(obligations)
        if (not isinstance(program, SchemaAST) or program.canonicalize() != fixture.ast.canonicalize()
                or any(self._quote(n) != value for n, value in witnesses)):
            return False
        live = tuple({"amount": n, "unit": self._unit} for n, _ in witnesses)
        if not fixture.verify_live(program, live, previous=original.artifact,
                                   mode=candidate.mode, probes=probes):
            return False
        return all(_invoke(nodes, *o.query, self._unit, program) == self._expected(o)
                   for o in obligations)

    def _verify_delivery(self, node, delivery):
        for o in self.obligations:
            if delivery.obligation_id == o.obligation_id and node.node_id == o.query[0]:
                value = _invoke(self.kernel.nodes, *o.query, self._unit)
                if value != self._expected(o):
                    amount = o.query[1]
                    witness = amount, self._quote(amount)
                    if not o.untouched_sentinel and self._check_witness(_PRIMARY, witness):
                        self.kernel.record_verified_contradiction(self.kernel.nodes[_PRIMARY], witness)
                    else:
                        self.kernel.record_verified_contradiction(node, (amount, value))
                    return False
                return type(delivery.value) is int and delivery.value == value
        return False


_IDENTITY, _POLY, _RANKED, _SORT = THEOREMS


class D2Host:
    """Separate repair paths for an exact polynomial and stable tie ordering."""

    def _nodes(self):
        poly = _POLY if self.spec.regime in ("shift_poly", "shift_both") else _IDENTITY
        order = _SORT if self.spec.regime in ("shift_sort", "shift_both") else _RANKED
        for key, artifact in ((_POLY, poly), (_SORT, order), (_IDENTITY, _IDENTITY), (_RANKED, _RANKED)):
            yield EpistemicNode(key, artifact=artifact, parent_id=None if key == _POLY else _POLY,
                                evidence_kind=EvidenceKind.BOUNDED_PASS)
        yield EpistemicNode("algorithm.step", parent_id=_POLY, support_clauses=((_POLY,),))
        yield EpistemicNode("algorithm.stable", parent_id=_POLY, support_clauses=((_SORT,),))
        previous = "algorithm.step"
        for i in range(self.spec.extra_nodes):
            name = f"lemma.{i}"
            yield EpistemicNode(name, parent_id=previous, support_clauses=((previous,),))
            previous = name
        yield EpistemicNode("client", parent_id=previous, support_clauses=((previous, "algorithm.stable"),))
        fallback, client = redundant_support_nodes(_SORT, _IDENTITY, _RANKED)
        yield replace(fallback, parent_id=_RANKED)
        yield replace(client, parent_id="fallback")

    def _execute(self, target, example, artifact):
        if target in (_POLY, _IDENTITY):
            if artifact not in (_IDENTITY, _POLY):
                raise ValueError("Invalid polynomial")
            c = self.spec.params["c"]
            rhs = example**2 + c**2 + (2 * c * example if artifact == _IDENTITY else 0)
            return rhs, rhs == (example + c)**2
        result = _sort(artifact, example)
        return result, _valid(example, result)

    def _read(self, kind, inputs):
        target = {"sort": _SORT, "poly": _POLY}[kind]
        node = self.kernel.nodes[target]
        with self.kernel.probe_case(node, inputs):
            value, valid = self._execute(target, inputs, node.artifact)
            result = EvidenceKind.FINITE_WITNESS if valid else EvidenceKind.DISPROVED
            self.kernel.record_verdict(node, result, inputs)
        return value

    def decode_witness(self, target, payload):
        if target in (_POLY, _IDENTITY) and set(payload) == {"n"}:
            n = payload["n"]
            if type(n) is int and n.bit_length() <= 64:
                return n
        if target in (_SORT, _RANKED) and set(payload) == {"records"}:
            rows = payload["records"]
            if (type(rows) is tuple and 2 <= len(rows) <= 4
                    and all(type(row) is tuple and len(row) == 2 and type(row[0]) is int
                            and row[0].bit_length() <= 64 and type(row[1]) is str
                            and len(row[1]) == 1 for row in rows)
                    and len({label for _, label in rows}) == len(rows)):
                return rows
        raise ValueError("Invalid D2 witness")

    def _check_witness(self, target, witness):
        try:
            return not self._execute(target, witness, self.kernel.nodes[target].artifact)[1]
        except SchemaError:
            return True

    def _find_counterexample(self, node):
        for o in self.obligations:
            target, example = o.query
            if target == node.node_id and self._check_witness(target, example):
                return example
        return None

    def _verify_lift(self, original, candidate, witnesses, obligations, probes):
        target = original.node_id
        sentinel = next(o for o in obligations if o.untouched_sentinel)
        if not self._check_sentinel(self.kernel.nodes[_IDENTITY], sentinel.query):
            return False
        if not any(self._check_witness(target, example) for example in probes):
            return False
        artifact = candidate.artifact
        external = tuple(o.query[1] for o in obligations if o.query[0] == target)
        if target == _SORT:
            fixture = d2_schema_fixture()
            if (candidate.mode != "schema_lift" or not isinstance(artifact, SchemaAST)
                    or artifact.canonicalize() != fixture.ast.canonicalize()):
                return False
            cases = tuple(map(fixture.embed, external))
            fixture = replace(fixture, external=cases,
                              held_out=tuple(o for o in fixture.held_out if o not in cases))
            previous = original.artifact if isinstance(original.artifact, SchemaAST) else None
            if not fixture.verify_live(artifact, tuple(map(fixture.embed, witnesses)),
                                       previous=previous, mode=candidate.mode,
                                       probes=tuple(map(fixture.embed, probes))):
                return False
        elif not (target == _POLY and candidate.mode == "patch" and artifact == _IDENTITY):
            return False
        return all(self._execute(target, example, artifact)[1]
                   for example in witnesses + probes + external)

    def _verify_delivery(self, node, delivery):
        for o in self.obligations:
            target, example = o.query
            if delivery.obligation_id != o.obligation_id or node.node_id != target:
                continue
            value, valid = self._execute(target, example, node.artifact)
            if not valid:
                self.kernel.record_verified_contradiction(node, example)
                return False
            if target == _SORT:
                return _valid(example, delivery.value) and value == delivery.value
            return type(delivery.value) is int and value == delivery.value
        return False
