"""D2. Execute pinned conjectures and replay concrete refutations."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
from time import monotonic

from ..manifest import EXTERNAL_OBLIGATIONS
from ..schema_lift import SchemaAST, SchemaError, d2_schema_fixture as schema_fixture, eval_ast
from ..types import EpistemicNode, EvidenceKind
from .base import DomainAdapter, VerificationResult, redundant_support_nodes


THEOREMS = ("square.increment", "square.crossless", "sort.ranked", "sort.lexical")


def _sides(artifact: str, n):
    if artifact not in THEOREMS[:2]:
        raise ValueError("Unknown polynomial")
    right = n * n + 1
    if artifact == "square.increment":
        right += 2 * n
    return (n + 1) ** 2, right


def _sort(artifact, records):
    bag = tuple(sorted(records))
    if artifact == "sort.lexical":
        return bag
    rank = {v: i for i, v in enumerate(records)}
    if isinstance(artifact, SchemaAST):
        return eval_ast(artifact, {"bag": bag, "rank": rank})
    if artifact != "sort.ranked":
        raise ValueError("Unknown sorting algorithm")
    return tuple(sorted(bag, key=lambda item: (item[0], rank[item])))


def _valid(records, answer):
    """Check both the stable forward specification and inverse rank recovery."""
    if (type(answer) is not tuple or len(answer) != len(records)
            or any(type(row) is not tuple or len(row) != 2 or type(row[0]) is not int
                   or type(row[1]) is not str for row in answer)
            or sorted(answer) != sorted(records)):
        return False
    rank = {v: i for i, v in enumerate(records)}
    if tuple(sorted(answer, key=rank.get)) != records:
        return False
    return all(
        a[0] < b[0] or (a[0] == b[0] and rank[a] < rank[b])
        for a, b in zip(answer, answer[1:])
    )


def _cases():
    for size in (2, 3):
        for keys in product(range(3), repeat=size):
            yield from permutations(zip(keys, "abc"))


def _contradicts(name, example, artifact=None) -> bool:
    if name not in THEOREMS:
        raise ValueError("Unknown conjecture")
    if artifact is None:
        artifact = name
    if name.startswith("square."):
        if type(example) is not int:
            raise ValueError("Invalid polynomial input")
        left, right = _sides(artifact, example)
        return left != right
    if type(example) is not tuple:
        raise ValueError("Invalid record sequence")
    return not _valid(example, _sort(artifact, example))


def _backend(use_z3):
    if use_z3:
        try:
            import z3
        except ModuleNotFoundError as error:
            if error.name != "z3":
                raise
        else:
            return "z3"
    return "sympy"


@dataclass(frozen=True)
class ConjectureResult:
    kind: EvidenceKind
    counterexample: object = None
    backend: str = "sympy"


def check_conjecture(name: str, *, timeout_ms: int | None = None,
                     use_z3: bool = False, artifact=None) -> ConjectureResult:
    """Exhaust the declared finite scope first. Only symbolic proof promotes it."""
    if name not in THEOREMS:
        raise ValueError("Unknown conjecture")
    if artifact is None:
        artifact = name
    backend = _backend(use_z3)

    def result(kind, witness=None):
        return ConjectureResult(kind, witness, backend)

    deadline = None if timeout_ms is None else monotonic() + timeout_ms / 1000
    algebra = name.startswith("square.")
    for example in (range(-5, 6) if algebra else _cases()):
        if deadline is not None and monotonic() >= deadline:
            return result(EvidenceKind.TIMEOUT)
        if _contradicts(name, example, artifact):
            return result(EvidenceKind.DISPROVED, example)
    if not algebra:
        return result(EvidenceKind.BOUNDED_PASS)

    if backend == "z3":
        import z3

        solver = z3.Solver()
        if deadline is not None:
            solver.set(timeout=max(1, int((deadline - monotonic()) * 1000)))
        n = z3.Int("n")
        left, right = _sides(artifact, n)
        solver.add(left != right)
        outcome = solver.check()
        if outcome == z3.sat:
            return result(EvidenceKind.DISPROVED, solver.model()[n].as_long())
        if outcome == z3.unknown:
            kind = EvidenceKind.TIMEOUT if "timeout" in solver.reason_unknown() else EvidenceKind.UNKNOWN
            return result(kind)
        proved = outcome == z3.unsat
    else:
        import sympy

        left, right = _sides(artifact, sympy.Symbol("n", integer=True))
        proved = sympy.expand(left - right) == 0
    if deadline is not None and monotonic() >= deadline:
        return result(EvidenceKind.TIMEOUT)
    return result(EvidenceKind.PROVED if proved else EvidenceKind.BOUNDED_PASS)


class D2FormalSpecs(DomainAdapter):
    domain = "D2"
    probe_names = ("base", "step", "ties")
    public_channels = ("scope_size", "initial")
    obligations = EXTERNAL_OBLIGATIONS[domain]

    def _nodes(self):
        for name in THEOREMS:
            yield EpistemicNode(name, artifact=name, evidence_kind=EvidenceKind.BOUNDED_PASS)
        yield EpistemicNode("algorithm.step", support_clauses=(("square.crossless",),))
        yield EpistemicNode("algorithm.stable", support_clauses=(("sort.lexical",),))
        yield EpistemicNode("client", support_clauses=(("algorithm.step", "algorithm.stable"),))
        yield from redundant_support_nodes("sort.lexical", "square.increment", "sort.ranked")

    def _observables(self):
        return {"scope_size": 3, "initial": 0}

    def _measure(self, world, index):
        # These synthetic calibration worlds never execute a live proposition.
        if index == 0:
            left, right = _sides("square.crossless", world // 2)
            return int(left != right)
        rows = ((world % 2, "b"), (1, "a"))
        return int(not _valid(rows, tuple(sorted(rows))))

    def _read(self, name):
        if name == "ties":
            target, witness = "sort.lexical", ((0, "b"), (0, "a"))
        else:
            target, witness = "square.crossless", int(name == "step")
        with self.kernel.probe_case(self.kernel.nodes[target], witness):
            return int(not self._check_case(target, witness))

    def decode_witness(self, target, payload):
        if target in THEOREMS[:2] and set(payload) == {"n"}:
            n = payload["n"]
            if type(n) is int and -5 <= n <= 5:
                return n
        if target in THEOREMS[2:] and set(payload) == {"records"}:
            rows = payload["records"]
            if (type(rows) is tuple and len(rows) in (2, 3)
                    and all(type(row) is tuple and len(row) == 2 and type(row[0]) is int
                            and row[0] in range(3) and type(row[1]) is str for row in rows)
                    and sorted(label for _, label in rows) == list("abc"[:len(rows)])):
                return rows
        raise ValueError("Invalid D2 conjecture witness")

    def _check_witness(self, target, witness):
        try:
            return _contradicts(target, witness, self.kernel.nodes[target].artifact)
        except SchemaError:
            return True

    def _find_counterexample(self, node):
        if node.node_id == "square.increment":
            _, example = next(o.query for o in self.frozen_obligations if o.untouched_sentinel)
            return example if _contradicts(node.node_id, example, node.artifact) else None
        if node.node_id in THEOREMS:
            return check_conjecture(node.node_id, artifact=node.artifact).counterexample
        return None

    def _check_case(self, target, witness):
        node = self.kernel.nodes[target]
        failed = _contradicts(target, witness, node.artifact)
        kind = EvidenceKind.DISPROVED if failed else EvidenceKind.FINITE_WITNESS
        self.kernel.record_verdict(node, kind, witness)
        return not failed

    def check_clients(self):
        clients = {}
        for obligation in self.frozen_obligations:
            target, witness = obligation.query
            self.kernel.charge("verify", target)
            clients[obligation.obligation_id] = self._check_case(target, witness)
        return clients

    def verify(self, *, timeout_ms: int | None = None, use_z3: bool = False) -> VerificationResult:
        results = {}
        failures = []
        for target in THEOREMS:
            self.kernel.charge("verify", target)
            node = self.kernel.nodes[target]
            result = check_conjecture(target, timeout_ms=timeout_ms, use_z3=use_z3,
                                      artifact=node.artifact)
            results[target] = result
            self.kernel.record_verdict(node, result.kind, result.counterexample, backend=result.backend)
            if result.kind is EvidenceKind.DISPROVED:
                failures.append((target, result.counterexample))
        self.results = results
        kinds = {r.kind for r in results.values()}
        verdict = next((k for k in (EvidenceKind.DISPROVED, EvidenceKind.TIMEOUT, EvidenceKind.UNKNOWN)
                        if k in kinds), EvidenceKind.BOUNDED_PASS)
        return self._result(verdict, tuple(failures), backend=results["square.increment"].backend,
                            targets=THEOREMS)

    def _verify_lift(self, original, candidate, witnesses, obligations, probes):
        target = original.node_id
        sentinel = next(o for o in obligations if o.untouched_sentinel)
        name, example = sentinel.query
        if not self._check_sentinel(self.kernel.nodes[name], example):
            return False
        if target == "sort.lexical":
            fixture = schema_fixture()
            live = tuple(map(fixture.embed, witnesses))
            previous = original.artifact if isinstance(original.artifact, SchemaAST) else None
            if not fixture.verify_live(candidate.artifact, live, previous=previous, mode=candidate.mode,
                                       probes=tuple(map(fixture.embed, probes))):
                return False
        elif not (target == "square.crossless" and candidate.mode == "patch"
                  and candidate.artifact == "square.increment"):
            return False
        if any(_contradicts(target, w, candidate.artifact) for w in witnesses + probes):
            return False
        verdict = check_conjecture(target, artifact=candidate.artifact).kind
        if verdict not in (EvidenceKind.PROVED, EvidenceKind.BOUNDED_PASS):
            return False
        # Recurrence and stable sorting can be repaired independently.
        for obligation in obligations:
            name, example = obligation.query
            if name == target and _contradicts(name, example, candidate.artifact):
                return False
        return True

    def _verify_delivery(self, node, delivery):
        for o in self.frozen_obligations:
            target, witness = o.query
            if delivery.obligation_id == o.obligation_id and node.node_id == target:
                if not self._check_case(target, witness):
                    return False
                if target.startswith("square."):
                    return type(delivery.value) is int and delivery.value == _sides(node.artifact, witness)[0]
                return _valid(witness, delivery.value) and delivery.value == _sort(node.artifact, witness)
        return False
