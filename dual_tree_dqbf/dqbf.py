"""DQDIMACS ingestion, the offline split firewall and independent proof replay.

Rows use the order of the universal prefix. Observations use dep_tuples[v].
A decision tree is a Boolean leaf or (universal variable, low, high).
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time

from pysat.solvers import Solver


DATA = Path(__file__).resolve().parents[1] / "dual_tree_data" / "dqbf"
SOURCE_DIR = DATA / "ramsey_repo" / "testcases" / "dqdimacs"
DEV_DIR = DATA / "dqbf_benchmarks" / "benchmarks" / "original" / "dqbf20"
PEDANT = DATA / "pedant_py" / "pedant"
SEALED_SUBSTRINGS = ("succgraph", "succ_graph", "succinct", "clique", "hamilton", "coloring")


class InvalidCertificateError(ValueError):
    """An alleged proof was malformed or failed independent SAT replay."""


def guard_unsealed(path_or_name):
    if any(word in str(path_or_name).casefold() for word in SEALED_SUBSTRINGS):
        raise RuntimeError("SEALED_TARGET_VIOLATION")


def _allowed_path(path):
    guard_unsealed(path)
    resolved = Path(path).resolve()
    guard_unsealed(resolved)
    return resolved


@dataclass(frozen=True)
class _Formula:
    univ: tuple
    outputs: tuple
    full_vars: tuple
    dep_tuples: dict
    clauses: tuple
    out_lit: int | None
    gate_clauses: tuple
    dep_positions: dict = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        pos = {v: i for i, v in enumerate(self.univ)}
        object.__setattr__(self, "dep_positions", {
            v: tuple(pos[u] for u in self.dep_tuples[v]) for v in self.outputs
        })

    @property
    def nvars(self):
        return max((*self.univ, *self.outputs, *self.full_vars), default=0)


@dataclass(frozen=True)
class AnonymousDQBFInstance(_Formula):
    """Online interface: a short identifier and formula-derived data only."""
    anon_id: str
    tseitin_verified: bool

    def online_view(self):
        return self


@dataclass(frozen=True)
class DQBFInstance(_Formula):
    payload_sha256: str
    tseitin_verified: bool = False

    @property
    def anon_id(self):
        return self.payload_sha256[:16]

    def online_view(self):
        return AnonymousDQBFInstance(self.univ, self.outputs, self.full_vars,
                                     self.dep_tuples, self.clauses, self.out_lit,
                                     self.gate_clauses, self.anon_id, self.tseitin_verified)


def parse_dqdimacs(path, *, verify=True):
    path = _allowed_path(path)
    payload = path.read_bytes()
    universals, dependencies, clauses, pending = [], {}, [], []
    declared = set()
    header = None
    matrix_started = False
    for line in payload.splitlines():
        words = line.split()
        if not words or words[0] == b"c":
            continue
        kind = words[0]
        if kind == b"p":
            if header or len(words) != 4 or words[1] != b"cnf":
                raise ValueError("bad DQDIMACS header")
            header = tuple(map(int, words[2:]))
            if min(header) < 0:
                raise ValueError("negative header count")
            continue
        if header is None:
            raise ValueError("missing DQDIMACS header")
        if kind in (b"a", b"e", b"d"):
            values = tuple(map(int, words[1:]))
            if matrix_started or not values or values[-1] != 0:
                raise ValueError("invalid prefix")
            ids = values[:-1]
            if any(v <= 0 or v > header[0] for v in ids) or len(ids) != len(set(ids)):
                raise ValueError("invalid variable ID in prefix")
            new = ids[:1] if kind == b"d" else ids
            if declared.intersection(new):
                raise ValueError("redeclared variable")
            declared.update(new)
            if kind == b"a":
                universals.extend(ids)
            elif kind == b"e":
                dependencies.update(dict.fromkeys(ids, tuple(universals)))
            else:
                if not ids or not set(ids[1:]).issubset(universals):
                    raise ValueError("invalid explicit dependency")
                dependencies[ids[0]] = ids[1:]
            continue
        matrix_started = True
        for raw in words:
            lit = int(raw)
            if lit == 0:
                clauses.append(tuple(pending))
                pending = []
            else:
                if abs(lit) not in declared:
                    raise ValueError("unquantified matrix variable")
                pending.append(lit)
    if pending or header is None or header[1] != len(clauses):
        raise ValueError("incomplete DQDIMACS matrix")

    units = [clause for clause in clauses if len(clause) == 1]
    out = units[0][0] if len(units) == 1 else None
    all_u = set(universals)
    full = tuple(sorted(v for v, dep in dependencies.items() if set(dep) == all_u))
    outs = tuple(sorted(dependencies.keys() - set(full)))
    inst = DQBFInstance(tuple(universals), outs, full, dependencies, tuple(clauses),
                        out, tuple(c for c in clauses if out is None or c != (out,)),
                        sha256(payload).hexdigest())
    return replace(inst, tseitin_verified=True) if verify and verify_tseitin_circuit(inst) else inst


def _gate_totality(inst):
    """Certify totality by a constructive extension in wire-ID order.

    Each gate's clauses mentioning the positive/negative wire have residuals.
    Every conflicting pair of residual demands must have complementary literals:
    no preceding valuation can force both polarities. This also handles XOR/ITE.
    """
    wires = set(inst.full_vars)
    signs = defaultdict(lambda: ([], []))
    stratified = True
    for clause in inst.gate_clauses:
        literals = frozenset(clause)
        if any(-lit in literals for lit in literals):
            continue
        wire = max((abs(lit) for lit in literals if abs(lit) in wires), default=0)
        if not wire:
            stratified = False
            break
        lit = wire if wire in literals else -wire
        signs[wire][lit > 0].append(literals - {lit})
    if stratified:
        for neg, pos in signs.values():
            if any(all(-lit not in b for lit in a) for a in neg for b in pos):
                stratified = False
                break
    if stratified:
        return True
    # An exact fallback accepts small, semantically total non-topological encodings.
    free = inst.univ + inst.outputs
    if len(free) > 12:
        return False
    with Solver(name="cd195", bootstrap_with=inst.gate_clauses) as solver:
        return all(solver.solve(assumptions=[v if b else -v for v, b in zip(free, bits)])
                   for bits in product((0, 1), repeat=len(free)))


def verify_tseitin_circuit(inst):
    units = [c for c in inst.clauses if len(c) == 1]
    if (inst.out_lit is None or units != [(inst.out_lit,)]
            or inst.gate_clauses != tuple(c for c in inst.clauses if len(c) != 1)
            or not _gate_totality(inst)):
        return False
    # Two copies share exactly (x,y). Check the first possible differing wire.
    # Exchanging copies covers the opposite orientation. Only add an equality
    # after UNSAT has established it, keeping the large acyclic miters tractable.
    offset = inst.nvars
    wires = set(inst.full_vars)
    with Solver(name="cd195", bootstrap_with=inst.gate_clauses) as solver:
        for clause in inst.gate_clauses:
            solver.add_clause([lit + (offset if lit > 0 else -offset)
                               if abs(lit) in wires else lit for lit in clause])
        for v in inst.full_vars:
            if solver.solve(assumptions=[v, -(offset + v)]):
                return False
            solver.add_clause([-v, offset + v])
            solver.add_clause([v, -(offset + v)])
    return True


def observation(inst, v, row):
    return tuple(row[i] for i in inst.dep_positions[v])


def _is_bit(value):
    return type(value) in (bool, int) and value in (0, 1)


def _bits(values, width, message):
    if (not isinstance(values, Sequence) or isinstance(values, (bytes, str))
            or len(values) != width or not all(map(_is_bit, values))):
        raise InvalidCertificateError(message)
    return tuple(map(int, values))


def checked_row(inst, row):
    if isinstance(row, Mapping):
        if set(row) != set(inst.univ):
            raise InvalidCertificateError("row must cover the entire universal prefix")
        row = tuple(row[v] for v in inst.univ)
    return _bits(row, len(inst.univ), "invalid universal row")


def checked_commitments(inst, commitments):
    if commitments is None:
        return {}
    if not isinstance(commitments, Mapping):
        raise InvalidCertificateError("expected commitment mapping")
    out = {}
    for key, bit in commitments.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise InvalidCertificateError("invalid commitment cell")
        v, obs = key
        if type(v) != int or v not in inst.outputs or not _is_bit(bit):
            raise InvalidCertificateError("invalid commitment variable or value")
        out[v, _bits(obs, len(inst.dep_tuples[v]), "invalid observation")] = int(bit)
    return out


def verify_grounded_unsat(inst, rows, commitments=None):
    commitments = checked_commitments(inst, commitments)
    # IDs and clauses are rebuilt here. No activation literals, SAT assumptions,
    # grounder tables, cached verdicts, or search solver enter this verifier.
    atoms = {}
    def atom(key):
        return atoms.setdefault(key, len(atoms) + 1)

    with Solver(name="cd195") as replay:
        for cell, bit in commitments.items():
            var = atom(("policy", cell))
            replay.add_clause([var if bit else -var])
        for row in dict.fromkeys(checked_row(inst, w) for w in rows):
            inputs = dict(zip(inst.univ, row))
            renaming = {v: atom(("policy", (v, observation(inst, v, row))))
                        for v in inst.outputs}
            renaming.update({v: atom(("wire", v, row)) for v in inst.full_vars})
            for clause in inst.clauses:
                grounded = []
                for lit in clause:
                    v = abs(lit)
                    if v in inputs:
                        if inputs[v] == (lit > 0):
                            break
                    else:
                        grounded.append(renaming[v] if lit > 0 else -renaming[v])
                else:
                    replay.add_clause(grounded)
        if replay.solve():
            raise InvalidCertificateError("grounded expansion is satisfiable")
    return True


def _encode_policy(inst, trees, solver):
    if not isinstance(trees, Mapping) or set(trees) != set(inst.outputs):
        raise InvalidCertificateError("expected one decision tree per output")
    true = inst.nvars + 1
    solver.add_clause([true])
    fresh = true
    for v in inst.outputs:
        memo, visiting = {}, set()
        allowed = set(inst.dep_tuples[v])

        def encode(tree):
            nonlocal fresh
            if _is_bit(tree):
                return true if tree else -true
            if not isinstance(tree, (tuple, list)) or len(tree) != 3:
                raise InvalidCertificateError("malformed decision tree")
            identity = id(tree)
            if identity in visiting:
                raise InvalidCertificateError("cyclic decision tree")
            if identity in memo:
                return memo[identity]
            split, low, high = tree
            if type(split) != int or split not in allowed:
                raise InvalidCertificateError("decision tree split violates dependency")
            visiting.add(identity)
            lo, hi = encode(low), encode(high)
            visiting.remove(identity)
            fresh += 1
            result = fresh
            solver.add_clause([split, -result, lo])
            solver.add_clause([split, result, -lo])
            solver.add_clause([-split, -result, hi])
            solver.add_clause([-split, result, -hi])
            memo[identity] = result
            return result

        root = encode(trees[v])
        solver.add_clause([-v, root])
        solver.add_clause([v, -root])


def policy_counterexample(inst, trees):
    if not inst.tseitin_verified:
        raise InvalidCertificateError("counterexample miter requires total, unique gates")
    with Solver(name="cd195", bootstrap_with=inst.gate_clauses) as solver:
        solver.configure({"seed": 0})
        _encode_policy(inst, trees, solver)
        if solver.solve(assumptions=[-inst.out_lit]):
            positive = {lit for lit in solver.get_model() if lit > 0}
            return tuple(int(v in positive) for v in inst.univ)
    return None


def verify_complete_policy(inst, decision_trees, commitments=None):
    commitments = checked_commitments(inst, commitments)
    # policy_counterexample constructs a fresh miter and validates the entire
    # tree, including unreachable branches with an illegal dependency.
    if policy_counterexample(inst, decision_trees) is not None:
        raise InvalidCertificateError("candidate policy admits a counterexample")
    for (v, obs), b in commitments.items():
        assignment = dict(zip(inst.dep_tuples[v], obs))
        node = decision_trees[v]
        while not _is_bit(node):
            node = node[2] if assignment[node[0]] else node[1]
        if node != b:
            raise InvalidCertificateError("policy violates commitment")
    return True


def _split_record(path, stratum):
    inst = parse_dqdimacs(path, verify=False)
    deps = {frozenset(dep) for dep in inst.dep_tuples.values()}
    # Normalize order, sign-preserving literal sets and duplicate clauses. This
    # is a syntactic twin check; it does not claim graph isomorphism.
    canonical = (sorted(inst.univ),
                 sorted((v, sorted(d)) for v, d in inst.dep_tuples.items()),
                 sorted(set(tuple(sorted(set(c))) for c in inst.clauses)))
    return dict(path=str(path), filename=path.name, stratum=stratum,
                anon_id=inst.anon_id, payload_sha256=inst.payload_sha256,
                normalized_sha256=sha256(repr(canonical).encode()).hexdigest(),
                n_univ=len(inst.univ), n_outputs=len(inst.outputs), n_dep_sets=len(deps),
                n_incomp_pairs=sum(not a <= b and not b <= a for a, b in combinations(deps, 2)))


def audit_splits(output_dir=None):
    """Return the offline manifest and optionally write split_audit.json.

    Only the two named public directories are enumerated. The sealed directory
    has no inventory step. Path-bearing records must stay in the harness.
    """
    source, dev, source_aliases, dev_aliases = [], [], [], []
    def add_unique(record, records, seen, aliases):
        key = record["payload_sha256"]
        if key in seen:
            aliases.append(dict(filename=record["filename"], retained=seen[key],
                                payload_sha256=key))
        else:
            seen[key] = record["filename"]
            records.append(record)

    seen_source, seen_dev = {}, {}
    for path in sorted(_allowed_path(SOURCE_DIR).glob("*.dqdimacs")):
        add_unique(_split_record(path, "ramsey"), source, seen_source, source_aliases)
    buckets = defaultdict(list)
    for path in _allowed_path(DEV_DIR).glob("bloem_*.dqdimacs"):
        guard_unsealed(path)
        match = re.match(r"^bloem_(ifm_amba|amba|bs|cnt|genbuf|mv|stay)(?=\d)", path.name)
        if match:
            label = "amba" if match[1] == "ifm_amba" else match[1]
            buckets[label].append(path)
    ranks = {}
    for label in ("amba", "bs", "cnt", "genbuf", "mv", "stay"):
        key = lambda path: sha256(f"dqbf20/{path.name}".encode()).hexdigest()
        ranked = sorted(buckets[label], key=key)
        ranks[label] = [p.name for p in ranked[:3]]
        for path in ranked[:3]:
            record = _split_record(path, label)
            record["selection_sha256"] = key(path)
            add_unique(record, dev, seen_dev, dev_aliases)

    overlap = seen_source.keys() & seen_dev.keys()
    normalized = {r["normalized_sha256"] for r in source} & {
        r["normalized_sha256"] for r in dev}
    if overlap or normalized:
        raise RuntimeError("source/development overlap")
    if not source or not dev or any(not ranks[label] for label in ranks):
        raise ValueError("incomplete public source/development inventory")
    if len({r["anon_id"] for r in (*source, *dev)}) != len(source) + len(dev):
        raise ValueError("public payloads collide on the frozen anonymous identifier")
    report = dict(source=source, dev=dev, source_aliases=source_aliases,
                  dev_aliases=dev_aliases, selected_before_dedup=ranks,
                  n_source=len(source), n_dev=len(dev), payload_overlap=len(overlap),
                  normalized_overlap=len(normalized), sealed_firewall_mode="path_and_name_guard_unopened")
    if output_dir is not None:
        destination = _allowed_path(output_dir)
        destination.mkdir(exist_ok=True, parents=True)
        (destination / "split_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def _write_guarded(inst, guard, path):
    def line(ids):
        return " ".join(map(str, (*ids, 0))) + "\n"

    with path.open("w", encoding="ascii") as stream:
        stream.write(f"p cnf {inst.nvars} {len(inst.clauses) + len(guard)}\n")
        stream.write("a " + line(inst.univ))
        for v in inst.outputs:
            stream.write("d " + line((v, *inst.dep_tuples[v])))
        if inst.full_vars:
            stream.write("e " + line(inst.full_vars))
        for clause in inst.clauses:
            stream.write(line(clause))
        for (v, obs), bit in guard.items():
            mismatch = tuple(-u if b else u for u, b in zip(inst.dep_tuples[v], obs))
            stream.write(line((*mismatch, v if bit else -v)))


def _pedant_trees(inst, model_path, deadline):
    """Decode a native model as Boolean functions on legal dependencies.

    Binate outputs are recursively Shannon-expanded, choosing a visible bit on
    which the two polarity models differ. Constant cofactors terminate early.
    The candidate subsequently has to pass the ordinary independent verifier.
    """
    clauses = []
    for line in model_path.read_text("ascii").splitlines():
        if line.startswith(("p", "c")) or not line.strip():
            continue
        ints = tuple(map(int, line.split()))
        if not ints or ints[-1] != 0:
            raise ValueError("malformed native model")
        clauses.append(ints[:-1])
    with Solver(name="cd195", bootstrap_with=clauses) as solver:
        def model(assumptions):
            while time.monotonic() < deadline:
                solver.conf_budget(256)
                result = solver.solve_limited(assumptions=assumptions)
                if result is not None:
                    return set(solver.get_model() or ()) if result else None
            raise TimeoutError

        def extract(v, remaining, cube):
            low = model([*cube, -v])
            if low is None:
                return True
            high = model([*cube, v])
            if high is None:
                return False
            # A cofactor with dozens of irrelevant dependency bits should not
            # branch on arbitrary differences in the two SAT assignments.
            # The core of an opposite-polarity query identifies a sufficient
            # input cube. Its intersection with the differences has a split
            # relevant to the model's value whenever the output is defined.
            differences = [u for u in remaining if (u in low) != (u in high)]
            if len(differences) > 1:
                witness = [u if u in high else -u for u in remaining]
                if model([*cube, *witness, -v]) is None:
                    support = {abs(lit) for lit in solver.get_core() or ()}
                    differences = [u for u in differences if u in support]
            pivot = next(iter(differences), None)
            if pivot is None:
                # The model may underspecify a function. This is just a candidate.
                return False
            others = tuple(u for u in remaining if u != pivot)
            a = extract(v, others, (*cube, -pivot))
            b = extract(v, others, (*cube, pivot))
            return a if a == b else (pivot, a, b)

        return {v: extract(v, tuple(sorted(inst.dep_tuples[v])), ()) for v in inst.outputs}


def _verify_pedant_witness(inst, model, guard, deadline):
    try:
        trees = _pedant_trees(inst, model, deadline)
        if time.monotonic() >= deadline:
            raise TimeoutError
        verify_complete_policy(inst, trees, guard)
        if time.monotonic() >= deadline:
            raise TimeoutError
        return {"policy_verified": True, "decision_trees": trees}
    except TimeoutError:
        return {"policy_verified": False, "witness_status": "TIMEOUT"}
    except (ValueError, OSError, RecursionError):
        return {"policy_verified": False, "witness_status": "UNVERIFIED"}


def solve_with_pedant(inst, commitments=None, timeout_s=30.0, *, with_policy=False):
    """Offline native benchmark. with_policy requests a separately checked witness."""
    start = time.monotonic()
    deadline = start + max(0, timeout_s)
    guard = checked_commitments(inst, commitments)
    rc, status = None, "ERR"
    extra = {}
    with tempfile.TemporaryDirectory() as directory:
        inp, model = Path(directory, "i.dqdimacs"), Path(directory, "model.cnf")
        _write_guarded(inst, guard, inp)
        argv = [str(PEDANT), str(inp)]
        if with_policy:
            argv.append(str(model))
            extra["policy_verified"] = False
        try:
            result = subprocess.run(argv, cwd=directory, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    timeout=max(0.0, deadline - time.monotonic()))
            rc = result.returncode
            status = {10: "SAT", 20: "UNSAT"}.get(rc, "ERR")
            if time.monotonic() >= deadline:
                status = "TIMEOUT"
        except subprocess.TimeoutExpired:
            status = "TIMEOUT"
        except OSError:
            status = "ERR"
        if status == "SAT" and with_policy and inst.tseitin_verified:
            from .runtime import bounded_call
            remaining = deadline - time.monotonic()
            # The independent SAT miter can block in native code during replay.
            witness, usage = bounded_call(_verify_pedant_witness, (inst, model, guard, deadline),
                                          {}, remaining, remaining)
            if (usage["status"] == "TIMEOUT" or time.monotonic() >= deadline or
                    (witness and witness.get("witness_status") == "TIMEOUT")):
                status = "TIMEOUT"
                extra["witness_status"] = "TIMEOUT"
            elif usage["status"] != "OK":
                status = "ERR"
            else:
                extra.update(witness)
    return dict(status=status, wall_s=time.monotonic()-start, rc=rc, **extra)
