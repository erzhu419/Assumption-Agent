"""Grounded obstruction certificates, bounded-row CEGAR, and typed row proposals."""

from collections import Counter, deque
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import combinations, islice, permutations
import json
import signal
from time import process_time

from pysat.solvers import Solver

from .dqbf import (InvalidCertificateError, checked_commitments, checked_row,
                   verify_grounded_unsat)


def observation(inst, row, v):
    return tuple(row[i] for i in inst.dep_positions[v])


def _signed(atom, bit):
    return atom if bit else -atom


def _new_solver(clauses=()):
    solver = Solver(name="cd195", bootstrap_with=clauses)
    solver.configure({"seed": 0})
    return solver


def _tick(deadline):
    if deadline is not None and process_time() >= deadline:
        raise TimeoutError("SAT CPU allowance exhausted")


def _solve(solver, assumptions=(), deadline=None):
    if deadline is None:
        return solver.solve(assumptions=list(assumptions))
    while True:
        _tick(deadline)
        solver.conf_budget(128)
        outcome = solver.solve_limited(assumptions=list(assumptions))
        _tick(deadline)
        if outcome is not None:
            return outcome


class RowGrounder:
    """One cell variable per observation, and private full variables per row."""

    def __init__(self, inst, commitments=None, deadline=None):
        self.inst = inst
        self.deadline = deadline
        self.commitments = checked_commitments(inst, commitments or {})
        self.solver = _new_solver()
        self.rows = []
        self.cell_atoms = {}
        self._top = 0
        self.replay_cpu_s = 0.0
        self._row_acts = {}
        self._guard_acts = {}
        self._local_full = {}
        self._positions = {u: i for i, u in enumerate(inst.univ)}
        for cell, value in self.commitments.items():
            atom = self._cell_atom(cell)
            act = self._fresh()
            self._guard_acts[cell] = act
            self.solver.add_clause([-act, _signed(atom, value)])

    def _fresh(self):
        self._top += 1
        return self._top

    def _cell_atom(self, cell):
        if cell not in self.cell_atoms:
            self.cell_atoms[cell] = self._fresh()
        return self.cell_atoms[cell]

    def add_row(self, row):
        _tick(self.deadline)
        row = checked_row(self.inst, row)
        if row in self._row_acts:
            return False
        act = self._fresh()
        self._row_acts[row] = act
        self.rows.append(row)
        atoms = {}
        for v in self.inst.outputs:
            obs = tuple(row[self._positions[u]] for u in self.inst.dep_tuples[v])
            atoms[v] = self._cell_atom((v, obs))
        full = {v: self._fresh() for v in self.inst.full_vars}
        self._local_full[row] = full
        atoms.update(full)
        for clause in self.inst.clauses:
            result = [-act]
            for lit in clause:
                v = abs(lit)
                if v in atoms:
                    result.append(_signed(atoms[v], lit > 0))
                elif row[self._positions[v]] == (lit > 0):
                    break
            else:
                self.solver.add_clause(result)
        return True

    def _assumptions(self):
        return [*self._row_acts.values(), *self._guard_acts.values()]

    def is_unsat(self):
        return not _solve(self.solver, self._assumptions(), self.deadline)

    def model_cells(self):
        if self.is_unsat():
            raise ValueError("inconsistent row expansion")
        return self._cells_in_model(set(self.solver.get_model() or ()))

    def _cells_in_model(self, model):
        return {cell: int(atom in model) for cell, atom in self.cell_atoms.items()}

    def forced_cells(self):
        """Propagate activations, then test the opposite model bit for completeness."""
        active = self._assumptions()
        if not _solve(self.solver, active, self.deadline):
            return {}
        model = set(self.solver.get_model() or ())
        ok, trail = self.solver.propagate(assumptions=active)
        if not ok:
            raise RuntimeError("propagation contradicted a SAT model")
        propagated = set(trail)
        forced = {}
        for cell, atom in self.cell_atoms.items():
            sign = _signed(atom, atom in model)
            if sign in propagated or not _solve(self.solver, [*active, -sign], self.deadline):
                forced[cell] = int(sign > 0)
        return forced

    def is_cell_two_way(self, v, obs):
        cell = (v, tuple(obs))
        checked_commitments(self.inst, {cell: 0})
        atom = self._cell_atom(cell)
        active = self._assumptions()
        return all(_solve(self.solver, [*active, lit], self.deadline)
                   for lit in (atom, -atom))

    def minimize_unsat_core(self):
        if not self.is_unsat():
            raise InvalidCertificateError("cannot minimize a satisfiable expansion")
        core = list(self.solver.get_core() or ())
        for act in tuple(core):
            trial = [a for a in core if a != act]
            if not _solve(self.solver, trial, self.deadline):
                core = trial
        used = set(core)
        rows = tuple(w for w, act in self._row_acts.items() if act in used)
        guard = {c: self.commitments[c] for c, a in self._guard_acts.items() if a in used}
        replay_start = process_time()
        try:
            verify_grounded_unsat(self.inst, rows, guard)
        finally:
            self.replay_cpu_s += process_time() - replay_start
        _tick(self.deadline)
        return rows, guard

    def close(self):
        self.solver.delete()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


@dataclass
class CliffNode:
    node_id: int
    rows: tuple
    commitments: dict
    width: int
    depth: int
    provenance: object
    parent_links: tuple
    original_guard: dict
    removed_guard: dict
    replay_cpu_s: float


class CliffAntiTreeDQBF:
    def __init__(self, inst, deadline=None):
        self.inst = inst
        self.deadline = deadline
        self.nodes = []
        self.edges = []

    def record(self, rows, commitments, provenance=None, parent_links=()):
        parent_links = tuple(parent_links)
        if any(i not in range(len(self.nodes)) for i in parent_links):
            raise ValueError("unknown premise")
        with RowGrounder(self.inst, commitments, self.deadline) as ground:
            for row in rows:
                ground.add_row(row)
            core_rows, guard = ground.minimize_unsat_core()
            original = ground.commitments.copy()
        depth = 1 + max((self.nodes[i].depth for i in parent_links), default=-1)
        removed = {k: b for k, b in original.items() if k not in guard}
        node = CliffNode(len(self.nodes), core_rows, guard, len(core_rows), depth,
                         provenance, parent_links, original, removed, ground.replay_cpu_s)
        self.nodes.append(node)
        if removed:
            self.edges.append({"kind": "guard_relaxation", "node": node.node_id,
                               "from_guard": original, "to_guard": guard.copy()})
        return node

    def resolve(self, node0, node1, cell, parent_guard=None):
        children = (node0, node1)
        for n in children:
            if n.node_id not in range(len(self.nodes)) or self.nodes[n.node_id] is not n:
                raise InvalidCertificateError("unregistered premise")
        if {n.original_guard.get(cell) for n in children} != {0, 1}:
            raise InvalidCertificateError("premises must cover both split values")
        common = {} if parent_guard is None else checked_commitments(self.inst, parent_guard)
        if cell in common:
            raise InvalidCertificateError("resolution parent fixes the pivot")
        for n in children:
            for c, value in n.commitments.items():
                if c != cell:
                    if parent_guard is None:
                        common.setdefault(c, value)
                    if common.get(c) != value:
                        raise InvalidCertificateError("incompatible premise guard")
        ids = tuple(n.node_id for n in children)
        rows = tuple(dict.fromkeys((*node0.rows, *node1.rows)))
        parent = self.record(rows, common, "binary_resolution", ids)
        self.edges.append({"kind": "binary_resolution", "split": cell,
                           "premises": ids, "conclusion": parent.node_id})
        return parent


class _Outer:
    """Shared indicators for row bits, strict order, and observation equalities."""

    def __init__(self, inst, k, solver):
        self.inst = inst
        self.solver = solver
        self.top = 0
        self.truth = self.new()
        solver.add_clause([self.truth])
        self.rows = [{u: self.new() for u in inst.univ} for _ in range(k)]
        self.eq = {}
        self.guard_match = {}
        self.predicates = {}
        for a, b in combinations(range(k), 2):
            same = {}
            for u in inst.univ:
                x, y = self.rows[a][u], self.rows[b][u]
                e = self.new()
                for clause in ([-e, -x, y], [-e, x, -y], [e, x, y], [e, -x, -y]):
                    solver.add_clause(clause)
                same[u] = e
            if b == a + 1:
                prefix = self.truth
                for u in inst.univ:
                    solver.add_clause([-prefix, -self.rows[a][u], self.rows[b][u]])
                    prefix = self.conj((prefix, same[u]))
                solver.add_clause([-prefix])
            for deps in {tuple(inst.dep_tuples[v]) for v in inst.outputs}:
                self.eq[a,b,deps] = self.conj(same[u] for u in deps)

    def new(self):
        self.top += 1
        return self.top

    def conj(self, literals):
        lits = set(literals)
        lits.discard(self.truth)
        if -self.truth in lits or any(-a in lits for a in lits):
            return -self.truth
        if not lits:
            return self.truth
        if len(lits) == 1:
            return lits.pop()
        gate = self.new()
        for lit in sorted(lits):
            self.solver.add_clause([-gate, lit])
        self.solver.add_clause([gate, *(-lit for lit in sorted(lits))])
        return gate

    def valid_input(self, i, values, full):
        """An exact circuit predicate for fixed outputs (a sufficient cube for general CNF)."""
        inst = self.inst
        key = (i, values, full)
        if key in self.predicates:
            return self.predicates[key]
        wires = self.rows[i].copy()
        wires.update({v: _signed(self.truth, b) for v, b in zip(inst.outputs, values)})
        if inst.tseitin_verified:
            wires.update({v: self.new() for v in inst.full_vars})
            for clause in inst.gate_clauses:
                self.solver.add_clause([_signed(wires[abs(l)], l > 0) for l in clause])
            predicate = _signed(wires[abs(inst.out_lit)], inst.out_lit > 0)
        else:
            wires.update({v: _signed(self.truth, b) for v, b in zip(inst.full_vars, full)})
            clauses = (-self.conj(-_signed(wires[abs(l)], l > 0) for l in clause)
                       for clause in inst.clauses)
            predicate = self.conj(clauses)
        self.predicates[key] = predicate
        return predicate

    def incompatibilities(self, values, commitments):
        block = set()
        for a, b in combinations(range(len(values)), 2):
            for j, v in enumerate(self.inst.outputs):
                if values[a][j] != values[b][j]:
                    block.add(self.eq[a,b,tuple(self.inst.dep_tuples[v])])
        for i, row_values in enumerate(values):
            for j, v in enumerate(self.inst.outputs):
                for (out, obs), value in commitments.items():
                    if v != out or row_values[j] == value:
                        continue
                    key = (i, tuple(self.inst.dep_tuples[v]), obs)
                    if key not in self.guard_match:
                        self.guard_match[key] = self.conj(
                            _signed(self.rows[i][u], bit)
                            for u, bit in zip(self.inst.dep_tuples[v], obs))
                    block.add(self.guard_match[key])
        return sorted(block)


class _Projection:
    """Minimize a satisfying input cube with fixed output behavior."""

    def __init__(self, inst):
        self.inst = inst
        self.cache = {}
        if inst.tseitin_verified:
            self.solver = _new_solver((*inst.gate_clauses, (-inst.out_lit,)))
        else:
            # Negate CNF exactly: choose a clause and falsify each literal.
            self.solver = _new_solver()
            top = max((*inst.univ, *inst.outputs, *inst.full_vars), default=0)
            slots = []
            for j, clause in enumerate(inst.clauses, top+1):
                slots.append(j)
                for lit in clause:
                    self.solver.add_clause([-j, -lit])
            self.solver.add_clause(slots)

    def cube(self, row, values, full, deadline):
        key = (row, values, full)
        if key in self.cache:
            return self.cache[key]
        inst = self.inst
        fixed = [_signed(v,b) for v,b in zip(inst.outputs, values)]
        fixed.extend(_signed(v,b) for v,b in zip(inst.full_vars, full))
        x = [_signed(u,b) for u,b in zip(inst.univ, row)]
        if _solve(self.solver, [*fixed, *x], deadline):
            raise InvalidCertificateError("invalid local witness for row projection")
        core = set(self.solver.get_core() or ())
        cube = [l for l in x if l in core]
        for lit in list(cube):
            trial = [a for a in cube if a != lit]
            if not _solve(self.solver, [*fixed, *trial], deadline):
                cube = trial
        self.cache[key] = tuple(cube)
        return cube

    def close(self):
        self.solver.delete()


def _audit_width(inst, commitments, k, proj, deadline, stats):
    with _new_solver() as solver:
        outer = _Outer(inst, k, solver)
        while _solve(solver, deadline=deadline):
            stats["candidate_tuples"] += 1
            model = set(solver.get_model() or ())
            rows = [tuple(int(bits[u] in model) for u in inst.univ) for bits in outer.rows]
            with RowGrounder(inst, commitments, deadline) as inner:
                for row in rows:
                    inner.add_row(row)
                if inner.is_unsat():
                    verify_grounded_unsat(inst, rows, commitments)
                    _tick(deadline)
                    return rows
                m = set(inner.solver.get_model() or ())
                cells = inner._cells_in_model(m)
                values = [tuple(cells[v, observation(inst, row, v)] for v in inst.outputs)
                          for row in rows]
                full = [() if inst.tseitin_verified else tuple(
                    int(inner._local_full[row][v] in m) for v in inst.full_vars) for row in rows]
            mismatch = outer.incompatibilities(values, commitments)
            cube_clause = list(mismatch)
            behavior_clause = list(mismatch)
            for i, row in enumerate(rows):
                cube = proj.cube(row, values[i], full[i], deadline)
                cube_clause.extend(-_signed(outer.rows[i][abs(l)], l > 0) for l in cube)
                behavior_clause.append(-outer.valid_input(i, values[i], full[i]))
            # Any tuple retaining these cubes AND compatible values has a policy extension.
            solver.add_clause(cube_clause)
            # More generally, block the entire verified behavior class, even across cubes.
            solver.add_clause(behavior_clause)
        return None


def _check_small(inst, commitments, max_k, time_cap_s):
    start = process_time()
    end = start + time_cap_s
    stats = {"candidate_tuples": 0, "proved_through": 0}
    proj = None
    try:
        _tick(end)
        proj = _Projection(inst)
        for k in range(1, max_k + 1):
            rows = _audit_width(inst, commitments, k, proj, end, stats)
            _tick(end)
            if rows is not None:
                return dict(stats, status="FOUND_SMALL", k=k, witness_rows=rows,
                            cpu_s=process_time()-start)
            stats["proved_through"] = k
        return dict(stats, status="PROVEN_NO_SMALL", k=max_k, witness_rows=[],
                    cpu_s=process_time()-start)
    except TimeoutError:
        return dict(stats, status="UNKNOWN", k=None, witness_rows=[], cpu_s=process_time()-start)
    finally:
        if proj:
            proj.close()


def check_small_obstruction(inst, commitments, max_k=4, time_cap_s=10.0, *, in_process=False):
    """Resolve the bounded existential query, failing closed at the CPU cap.

    Online formula/mining workers already carry a kernel timer. Run in that
    same worker to charge SAT CPU to its ledger. Standalone callers receive
    the same hard limit even during initialization or independent replay.
    """
    if max_k < 1:
        raise ValueError("max_k must be positive")
    commitments = checked_commitments(inst, commitments)
    args = (inst, commitments, max_k, time_cap_s)
    if in_process or signal.getitimer(signal.ITIMER_PROF)[0] > 0:
        return _check_small(*args)
    from .runtime import bounded_call
    result, usage = bounded_call(_check_small, args, {}, time_cap_s)
    if usage["status"] == "TIMEOUT":
        return dict(status="UNKNOWN", candidate_tuples=None, proved_through=0, k=None,
                    witness_rows=[], cpu_s=usage["cpu_s"])
    if usage["status"] == "ERR":
        raise RuntimeError(usage["error"])
    return result


def check_xor(inst, rows, commitments=None, deadline=None, *, cache=None):
    """Eliminate GF(2) equations from the complete affine hull of each row."""
    commitments = checked_commitments(inst, commitments or {})
    rows = tuple(dict.fromkeys(checked_row(inst, row) for row in rows))
    if cache is None:
        cache = {}
    indices, basis, wires = {}, {}, {}
    next_var = max((*inst.univ, *inst.outputs, *inst.full_vars), default=0)

    def insert(cells, rhs):
        mask = 0
        for cell in cells:
            i = indices.setdefault(cell, len(indices))
            mask ^= 1 << i
        while mask:
            i = mask.bit_length() - 1
            if i not in basis:
                basis[i] = (mask, rhs)
                return True
            vector, value = basis[i]
            mask ^= vector
            rhs ^= value
        return not rhs

    def wire(solver, normal):
        nonlocal next_var
        if normal not in wires:
            variables = [v for j, v in enumerate(inst.outputs) if normal & (1 << j)]
            a = variables[0]
            for b in variables[1:]:
                next_var += 1
                t = next_var
                for c in ([-a,-b,-t], [a,b,-t], [-a,b,t], [a,-b,t]):
                    solver.add_clause(c)
                a = t
            wires[normal] = a
        return wires[normal]

    def output_mask(solver):
        pos = set(solver.get_model() or ())
        return sum(1 << j for j, v in enumerate(inst.outputs) if v in pos)

    def affine_hull(solver, assumptions):
        if not _solve(solver, assumptions, deadline):
            return None
        origin = output_mask(solver)
        normals = [1 << j for j in range(len(inst.outputs))]
        # Intersect with the orthogonal complement of each new difference.
        # Termination leaves exactly the linear equations valid at this row.
        while True:
            for n in normals:
                rhs = (n & origin).bit_count() % 2
                violation = _signed(wire(solver, n), 1-rhs)
                if _solve(solver, list(dict.fromkeys([*assumptions, violation])), deadline):
                    delta = origin ^ output_mask(solver)
                    normals = [m ^ n if (m & delta).bit_count() % 2 else m
                               for m in normals if m != n]
                    break
            else:
                break
        return [(n, (n & origin).bit_count() % 2) for n in normals]

    for cell, value in commitments.items():
        insert([cell], value)
    with _new_solver(inst.clauses) as solver:
        for row in rows:
            _tick(deadline)
            cells = [(v, observation(inst, row, v)) for v in inst.outputs]
            applicable = tuple(_signed(c[0], commitments[c]) for c in cells if c in commitments)
            key = (inst.anon_id, row, applicable)
            if key not in cache:
                inputs = [_signed(v, b) for v, b in zip(inst.univ, row)]
                cache[key] = affine_hull(solver, [*inputs, *applicable])
            equations = cache[key]
            if equations is None:
                return verify_grounded_unsat(inst, [row], commitments)
            for n, rhs in equations:
                if not insert((c for j, c in enumerate(cells) if n & (1 << j)), rhs):
                    return verify_grounded_unsat(inst, rows, commitments)
    return False


@dataclass(frozen=True)
class RowTransitionStep:
    from_step_idx: int
    keep_role: int
    diff_role: int
    prefer_commit_role: int | None = None
    target_polarity_hint: int | None = None


@dataclass(frozen=True)
class ObstructionPattern:
    n_roles: int
    relations: tuple
    committed_role_counts: tuple
    steps: tuple

    def __post_init__(self):
        n = self.n_roles
        inverse = {"equal": "equal", "subset": "superset", "superset": "subset",
                   "incomparable": "incomparable"}
        if (n not in (2, 3, 4) or len(self.relations) != n
                or any(len(row) != n for row in self.relations)
                or len(self.committed_role_counts) != n
                or any(type(c) is not int or c < 0 for c in self.committed_role_counts)):
            raise ValueError("invalid role dimensions or commitment counts")
        for i, row in enumerate(self.relations):
            if row[i] != "equal" or any(inverse.get(r) != self.relations[j][i]
                                        for j, r in enumerate(row)):
                raise ValueError("invalid dependency relations")
        if not 1 <= len(self.steps) <= 10:
            raise ValueError("invalid motif size")
        for index, step in enumerate(self.steps):
            if (step.from_step_idx not in range(index + 1)
                    or step.keep_role not in range(n) or step.diff_role not in range(n)
                    or step.keep_role == step.diff_role
                    or step.prefer_commit_role not in (None, *range(n))
                    or step.target_polarity_hint not in (None, 0, 1)):
                raise ValueError("invalid motif transition")

    def to_dict(self):
        return dict(n_roles=self.n_roles, relations=[list(row) for row in self.relations],
                    committed_role_counts=list(self.committed_role_counts),
                    steps=[asdict(step) for step in self.steps])

    @classmethod
    def from_dict(cls, record):
        return cls(record["n_roles"], tuple(map(tuple, record["relations"])),
                   tuple(record["committed_role_counts"]),
                   tuple(RowTransitionStep(**s) for s in record["steps"]))

    def executable_signature(self):
        # The query uses the polarity hint, but neither the source commitment
        # counts nor the preferred commitment role affects matching or execution.
        steps = [(s.from_step_idx, s.keep_role, s.diff_role, s.target_polarity_hint)
                 for s in self.steps]
        return json.dumps((self.n_roles, self.relations, steps), separators=(",", ":"))

    @property
    def key(self):
        return sha256(self.executable_signature().encode()).hexdigest()[:16]

    @property
    def pattern_id(self):
        return self.key


def _relation(a, b):
    if a == b:
        return "equal"
    if a < b:
        return "subset"
    if b < a:
        return "superset"
    return "incomparable"


def _bfs_steps(observations, roles, guard, relation):
    """Traverse shared-observation edges, recording one typed transition per arrival."""
    n = len(observations)
    edges = [[] for _ in range(n)]
    for i, j in combinations(range(n), 2):
        oi, oj = observations[i], observations[j]
        common = [r for r in range(len(roles)) if oi[r] is not None and oj[r] is not None]
        keeps = [r for r in common if oi[r] == oj[r]]
        diffs = [r for r in common if oi[r] != oj[r]]
        for start, end in ((i, j), (j, i)):
            for a in keeps:
                for b in diffs:
                    if relation[a][b] == "incomparable":
                        edges[start].append((a, b, end))
    # A row with many shared observations and a guarded endpoint is a useful anchor.
    strengths = [sum((v, obs) in guard for v, obs in zip(roles, row))
                 for row in observations]
    connected = [i for i in range(n) if edges[i]]
    if not connected:
        return ()
    root = max(connected, key=lambda i: (strengths[i], len(edges[i])))
    queue = deque([(root, 0, None)])
    seen = {root}
    steps = []
    while queue and len(steps) < 9:
        i, slot, last_keep = queue.popleft()
        ordered = sorted(edges[i], key=lambda e: (e[0] == last_keep, -strengths[e[2]],
                                                   e[:2], -len(edges[e[2]]), e[2]))
        for keep, diff, j in ordered:
            if j in seen:
                continue
            seen.add(j)
            keep_cell = (roles[keep], observations[j][keep])
            diff_cell = (roles[diff], observations[j][diff])
            prefer = diff if diff_cell in guard else (keep if keep_cell in guard else None)
            steps.append(RowTransitionStep(slot, keep, diff, prefer, guard.get(diff_cell)))
            queue.append((j, len(steps), keep))
            if len(steps) == 9:
                break
    return tuple(steps)


def _canonical_motif(active, deps, obs, commitments, counts):
    # Relabel the incidence graph before freezing. Role indexes always refer
    # to this schema's ordering, including indexes in the transition sequence.
    candidates = []
    for roles in permutations(active):
        rel = tuple(tuple(_relation(deps[v], deps[o]) for o in roles) for v in roles)
        observations = list(zip(*(obs[v] for v in roles)))
        steps = _bfs_steps(observations, roles, commitments, rel)
        if steps:
            pattern = ObstructionPattern(len(roles), rel, tuple(counts[v] for v in roles), steps)
            candidates.append((-len(steps), pattern.executable_signature(), pattern))
    return min(candidates, key=lambda x: x[:2])[2] if candidates else None


def _equal_pairs(observations):
    return sum(count * (count-1) // 2 for count in Counter(observations).values())


def _proof_observations(inst, rows, commitments):
    """Identify row/output occurrences whose policy-cell ties support the refutation."""
    # First give each row independent copies of all outputs and wires. Each
    # assumption then ties one local output to its shared observation cell.
    # Removing a tie leaves that output free on the row. A deletion-minimal
    # UNSAT set of ties excludes unused outputs, including those appearing in
    # asserted gates whose clauses are already satisfied on this core.
    top = len(rows) * inst.nvars
    cells, occurrences = {}, {}
    with _new_solver() as solver:
        for i, row in enumerate(rows):
            offset = i * inst.nvars
            for var, bit in zip(inst.univ, row):
                solver.add_clause([_signed(offset + var, bit)])
            for clause in inst.clauses:
                solver.add_clause([_signed(offset + abs(lit), lit > 0) for lit in clause])
            for var in inst.outputs:
                obs = observation(inst, row, var)
                cell = (var, obs)
                if cell not in cells:
                    top += 1
                    cells[cell] = top
                    if cell in commitments:
                        solver.add_clause([_signed(top, commitments[cell])])
                top += 1
                occurrences[top] = (i, var, obs)
                local, shared = offset + var, cells[cell]
                solver.add_clause([-top, -local, shared])
                solver.add_clause([-top, local, -shared])
        if solver.solve(assumptions=list(occurrences)):
            raise InvalidCertificateError("cannot extract a motif from a satisfiable expansion")
        core = list(solver.get_core() or ())
        for selector in tuple(core):
            trial = [a for a in core if a != selector]
            if not solver.solve(assumptions=trial):
                core = trial
    active = {}
    for selector in core:
        i, var, obs = occurrences[selector]
        active.setdefault(var, [None] * len(rows))[i] = obs
    return active


def extract_patterns(inst, rows, commitments):
    """Extract the full motif and its witnessed incomparable two-role submotifs."""
    rows = tuple(sorted(set(checked_row(inst, row) for row in rows)))
    if len(rows) < 2:
        return []
    commitments = checked_commitments(inst, commitments)
    obs = _proof_observations(inst, rows, commitments)
    outputs = sorted(obs)
    deps = {v: frozenset(inst.dep_tuples[v]) for v in outputs}
    counts = Counter(v for v, _ in commitments)
    weights = Counter()
    pairs = []
    for v, other in combinations(outputs, 2):
        if _relation(deps[v], deps[other]) != "incomparable":
            continue
        common = [(a, b) for a, b in zip(obs[v], obs[other]) if a is not None and b is not None]
        shared = (_equal_pairs(a for a, _ in common) + _equal_pairs(b for _, b in common)
                  - 2 * _equal_pairs(common))
        if shared:
            weights[v] += shared
            weights[other] += shared
            pairs.append((v, other))
    active = sorted(weights, key=lambda v: (-counts[v], -weights[v], v))[:4]
    if len(active) < 2:
        return []
    patterns = {}
    groups = dict.fromkeys(tuple(sorted(g)) for g in (active, *pairs))
    for roles in groups:
        motif = _canonical_motif(roles, deps, obs, commitments, counts)
        if motif:
            patterns[motif.key] = motif
    return list(patterns.values())


def extract_pattern(inst, rows, commitments):
    return next(iter(extract_patterns(inst, rows, commitments)), None)


def role_bindings(inst, pattern, limit=4):
    """Lazily match incremental subpatterns without enumerating the full prefix."""
    deps = {v: frozenset(inst.dep_tuples[v]) for v in inst.outputs}

    def extend(prefix):
        if len(prefix) == pattern.n_roles:
            yield prefix
        else:
            role = len(prefix)
            for v in sorted(deps):
                if v not in prefix and all(_relation(deps[other], deps[v]) ==
                                           pattern.relations[j][role]
                                           for j, other in enumerate(prefix)):
                    yield from extend((*prefix, v))

    return tuple(islice(extend(()), limit))


def excluded_observations(inst, diff, anchor_row, visited_obs):
    history = tuple(visited_obs.get(diff, ()))
    return tuple(sorted({observation(inst, anchor_row, diff), *history[-16:]}))


def propose_coupled_row(inst, grounder, role_to_out, step_spec, anchor_row,
                        visited_obs, forced_map):
    """Find an observable row where flipping just the diff output changes F."""
    if not inst.tseitin_verified:
        return None
    keep = role_to_out[step_spec.keep_role]
    diff = role_to_out[step_spec.diff_role]
    if keep == diff:
        return None
    anchor = checked_row(inst, anchor_row)
    match = observation(inst, anchor, keep)
    deps = inst.dep_tuples[diff]
    # Bad and good evaluations share x and every non-diff policy bit. The good
    # copy uses the opposite diff bit; this eliminates vacuous bad evaluations.
    upper = max((*inst.univ, *inst.outputs, *inst.full_vars))
    shifted = {v: upper+i for i, v in enumerate(inst.full_vars, 1)}

    def flipped(lit):
        v = abs(lit)
        return -lit if v == diff else _signed(shifted.get(v, v), lit > 0)

    with _new_solver(inst.gate_clauses) as solver:
        solver.add_clause([-inst.out_lit])
        for clause in inst.gate_clauses:
            solver.add_clause([flipped(l) for l in clause])
        solver.add_clause([flipped(inst.out_lit)])
        for u, b in zip(inst.dep_tuples[keep], match):
            solver.add_clause([_signed(u, b)])
        for obs in excluded_observations(inst, diff, anchor, visited_obs):
            solver.add_clause([-_signed(u, b) for u, b in zip(deps, obs)])
        for (v, obs), value in forced_map.items():
            if v != diff:
                solver.add_clause([*[-_signed(u,b) for u,b in zip(inst.dep_tuples[v], obs)],
                                   _signed(v,value)])
        if step_spec.target_polarity_hint is not None:
            solver.add_clause([_signed(diff, step_spec.target_polarity_hint)])
        if not _solve(solver, deadline=grounder.deadline):
            return None
        m = set(solver.get_model() or ())
        return tuple(int(u in m) for u in inst.univ)
