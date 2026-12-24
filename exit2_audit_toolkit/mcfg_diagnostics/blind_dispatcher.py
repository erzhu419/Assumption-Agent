"""A single cold attempt on an anonymous, ordered collection of typed rules.

The scope index owns the structural scan and all lazy prefix projections.
Search and provisional derivations are charged even when a route is abandoned.
Only the terminal certificate is emitted. All routes share one original CNF.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from math import comb, prod

from .types_and_tariff import (
    ATTEMPT_CANDIDATE_UNITS, COLD_CAP_UNITS, BlindMCFGTarget, BudgetExceeded,
    ExecutionRecord, MeteredLedger, reconstruct_mcfg_cnf, verify_mcfg_assignment,
    verify_positive_rup_lrat,
)


class _LocalWitness(Exception):
    """A proposed contradictory subsystem has a model."""


class _Cutoff(Exception):
    """A bounded search has used its slice of the common budget."""


def _bits(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


class _Index:
    """Keep CNF positions in original presentation order, including split tables."""

    def __init__(self, x, ledger):
        self.ledger = ledger
        self.cutoff = None
        self.domains = d = x.option_domains
        n = len(d)
        self.bill("tuple_inspect", n + 2)
        self.bill("index_op", 5 * n)
        self.degree = [0] * n
        self.neighbors = [set() for _ in d]
        self.incident = [[] for _ in d]
        self.alo, self.offset = [], []
        var = cid = 1
        # Includes dispatch, both verifier calls, header, variables, one-hot
        # clauses and pins. Inspecting the floor itself is an additional cost.
        self.bill("param_op", 6 + 5 * n)
        entry = ATTEMPT_CANDIDATE_UNITS + 5 + 7*n + len(x.visible_options) + 8*len(x.request_pins)
        for size in d:
            pairs = comb(size, 2)
            self.alo.append(cid)
            self.offset.append(var)
            cid += 1 + pairs
            var += size
            entry += 5*size + 8*pairs
        cid += len(x.request_pins)

        self.arities = Counter()
        self.by_mask = defaultdict(list)
        self.masks = {}
        self.sources = {}
        self.projections = {}
        occurrences = Counter()
        support = None
        for table in x.hard_tables:
            scope = table.scope
            a = len(scope)
            self.bill("tuple_inspect", 2 + a)
            self.bill("index_op", 2 + a)
            self.bill("param_op", 3 + 2*a)
            self.arities[a] += 1
            occurrences[scope] += 1
            bound = (4 + a) * prod(d[i] for i in scope)
            support = bound if support is None else min(support, bound)
            for i in scope:
                self.degree[i] += 1
            if a == 2:
                self.bill("index_op", 2)
                i, j = scope
                self.neighbors[i].add(j)
                self.neighbors[j].add(i)
            if occurrences[scope] == 1:
                self.bill("index_op", 2 + a)
                mask = sum(1 << i for i in scope)
                self.masks[scope] = mask
                self.by_mask[mask].append(scope)
                for i in scope:
                    self.incident[i].append(scope)
        self.bill("index_op", n)
        self.histogram = Counter(self.degree)

        for table in x.hard_tables:
            self.bill("index_op", 3)
            self.bill("param_op", 9)
            scope, rows = table.scope, table.forbidden_tuples
            shared = occurrences[scope] > 1
            a = len(scope)
            entry += 4 + a + (1 + a + shared)*len(rows)
            first = cid
            if shared:
                ids = self.sources.setdefault(scope, {})
                for row in rows:
                    self.bill("tuple_inspect")
                    self.bill("index_op")
                    if row not in ids:
                        self.bill("index_op")
                        ids[row] = cid
                        cid += 1
            else:
                self.sources[scope] = (first, rows)
                cid += len(rows)
            entry += (2 + 3*a)*(cid - first)
        self.base_size = cid - 1
        self.entry = entry
        self.support_bound = entry + (0 if x.request_pins else support or 0)

    def check_slice(self, count):
        # All search, construction and projection primitives cost one unit.
        if self.cutoff is not None and self.ledger.spent_units + count > self.cutoff:
            raise _Cutoff

    def bill(self, op, count=1):
        self.check_slice(count)
        self.ledger.charge("inspection", "scope_index", op, count)

    def projection(self, scope, last):
        """Index a relation once per queried orientation, shared across routes.

        A prefix lookup returns a mapping from blocked values to the first
        original clause ID. No dependence on the names of the source tables.
        """
        self.bill("cache_op")
        key = scope, last
        if key not in self.projections:
            self.bill("index_op", 2 + len(scope))
            k = scope.index(last)
            coords = scope[:k] + scope[k+1:]
            source = self.sources[scope]
            if isinstance(source, dict):
                items = source.items()
            else:
                start, rows = source
                items = ((row, pos) for pos, row in enumerate(rows, start))
            groups = defaultdict(dict)
            for row, cid in items:
                # Inspect the row, extract the two key parts, install the pair.
                self.bill("tuple_inspect")
                self.bill("index_op", 3 if k == len(coords) else 4)
                prefix = row[:k] if k == len(coords) else row[:k] + row[k+1:]
                groups[prefix][row[k]] = cid
            self.projections[key] = coords, groups
        return self.projections[key]

    def blocks(self, width):
        """Enumerate only visible small subsystems, ordered before their search."""
        self.bill("index_op", 1 + len(self.by_mask))
        masks = [m for m in self.by_mask if m.bit_count() == width]
        unions = set()
        adjacent = defaultdict(set)
        common = (1 << len(self.domains)) - 1
        for a in masks:
            self.bill("param_op")
            common &= a
        for a, b in combinations(masks, 2):
            self.bill("param_op", 2)
            union = a | b
            size = union.bit_count()
            if size == 5 or (width == 3 and size == 4):
                self.bill("index_op")
                unions.add(union)
            if width == 3 and size == 5:
                self.bill("index_op", 2)
                adjacent[a].add(b)
                adjacent[b].add(a)

        if width == 3 and common and len(masks) >= 10:
            # All edges share a guard. A K5 is ten pairs with this guard.
            for guard in _bits(common):
                rest = [i for i in range(len(self.domains)) if i != guard]
                self.bill("index_op", len(self.domains))
                for clique in combinations(rest, 5):
                    self.bill("param_op", 5)
                    union = (1 << guard) | sum(1 << i for i in clique)
                    self.bill("index_op", len(masks))
                    edges = [m for m in masks if not m & ~union]
                    if len(edges) == 10:
                        yield (guard, *clique), edges

        if width == 3 and not common:
            # Three pairwise intersecting triples with six vertices determine
            # the fourth by XOR if each vertex is to occur exactly twice.
            for a in masks:
                # Traverse in input order, including ties between candidate blocks.
                for b in masks:
                    self.bill("index_op")
                    if b <= a or b not in adjacent[a]:
                        continue
                    self.bill("index_op", 1 + min(len(adjacent[a]), len(adjacent[b])))
                    shared = adjacent[a] & adjacent[b]
                    self.bill("param_op", 1 + len(shared)*len(shared).bit_length())
                    for c in sorted(shared):
                        self.bill("param_op", 4)
                        if c <= b or (a | b | c).bit_count() != 6:
                            continue
                        last = a ^ b ^ c
                        self.bill("index_op")
                        if last > c and last in self.by_mask:
                            self.bill("index_op", 6)
                            fixed = (a & b) | (a & c) | (b & c)
                            yield (*_bits(fixed), *_bits(last)), (a, b, c, last)

        ranked = []
        for union in unions:
            self.bill("index_op", len(masks))
            edges = [m for m in masks if not m & ~union]
            if len(edges) >= (3 if width == 4 else 4):
                self.bill("index_op")
                ranked.append((-len(edges), union, edges))
        if ranked:
            self.bill("param_op", len(ranked)*len(ranked).bit_length())
        for _, union, edges in sorted(ranked):
            self.bill("index_op", union.bit_count())
            yield tuple(_bits(union)), edges


class _Attempt:
    def __init__(self, target):
        self.target = target
        self.ledger = MeteredLedger()
        self.trace = []
        self.cnf = None
        self.index = None

    def select(self, route, reason):
        self.route = route
        self.search("param_op")
        self.trace.append({"route": route, "reason": reason})

    def search(self, op, count=1):
        self.index.check_slice(count)
        self.ledger.charge("search", self.route, op, count)

    def build(self, op, count=1):
        self.index.check_slice(count)
        self.ledger.charge("construction", self.route, op, count)

    def original(self):
        if self.cnf is None:
            self.cnf = reconstruct_mcfg_cnf(self.target, charge=self.ledger.cnf_charge)
        return self.cnf

    def settle_sat(self, witness):
        if verify_mcfg_assignment(self.target, witness, self.ledger):
            return self.ledger.finish("SAT", self.trace, witness)
        return self.ledger.finish("INVALID_CERTIFICATE", self.trace)

    def settle_unsat(self, steps):
        base = self.original()
        self.build("index_op", len(steps))
        proof = tuple(steps)
        for _, clause, hints in proof:
            self.ledger.charge("emission", self.route, "proof_symbol", 1 + len(clause) + len(hints))
        valid, _ = verify_positive_rup_lrat(
            base["num_vars"], base["clauses"], proof, charge=self.ledger.rup_charge)
        if valid:
            return self.ledger.finish("UNSAT", self.trace, proof)
        return self.ledger.finish("INVALID_CERTIFICATE", self.trace)

    def miss(self, reason, **extra):
        binding = {"reason": reason, **extra}
        if self.index is not None:
            binding.update(entry_units=self.index.entry, support_bound_units=self.index.support_bound)
        return self.ledger.finish("BUDGET_EXHAUSTED", self.trace, cap_binding_reason=binding)

    def run(self):
        self.ledger.charge("dispatch", "portfolio", "ATTEMPT_CANDIDATE")
        self.index = idx = _Index(self.target, self.ledger)
        idx.bill("param_op", 4)
        if idx.support_bound > COLD_CAP_UNITS:
            self.select("verifier_floor", "mandatory original-CNF entry or support exceeds cap")
            self.search("failure_charge")
            return self.miss("entry_floor" if idx.entry > COLD_CAP_UNITS else "support_floor")
        if 2 in idx.arities:
            self.select("binary_degree_cdcl", "binary scopes give a public neighbor priority")
            return _CDCL(self, binary=True).solve()
        width = 3 if 3 in idx.arities else 4 if set(idx.arities) == {4} else None
        if width:
            for order, edges in idx.blocks(width):
                if width == 4:
                    method = "four_ary_5block_elim"
                else:
                    method = "ternary_structured_elim"
                self.select(method, f"{len(edges)} scopes on ordered options {order}")
                try:
                    steps = self.eliminate(order, edges)
                except _LocalWitness:
                    self.search("failure_charge")
                    self.trace[-1]["result"] = "local_witness"
                    continue
                return self.settle_unsat(steps)
        self.select("typed_mrv_sat_search", "no surviving local contradiction, seek a typed witness")
        # Include even lazy index construction in the bounded search slice.
        idx.cutoff = min(self.ledger.spent_units + 30_000, COLD_CAP_UNITS - 1_000)
        try:
            witness = self.typed_search()
        except _Cutoff:
            witness = None
            self.trace[-1]["result"] = "cutoff"
        finally:
            idx.cutoff = None
        if witness is not None:
            return self.settle_sat(witness)
        self.search("failure_charge")
        self.select("cdcl_jw_restarts", "typed search returned no witness, require original-CNF proof")
        return _CDCL(self, binary=False).solve()

    def eliminate(self, order, edges):
        """Negative-prefix clauses by finite-domain elimination.

        Each blocked value needs one original or recursively derived premise.
        When only one value survives, fold its forcing hints into this step
        and continue. In particular two dense four-ary tables can force the
        last two coordinates from just three decisions. ALO closes each split.
        """
        idx = self.index
        self.search("index_op", 2*len(order) + len(edges))
        position = {i: k for k, i in enumerate(order)}
        finished = defaultdict(list)
        for edge in edges:
            for scope in idx.by_mask[edge]:
                self.search("index_op", 1 + len(scope))
                last = max(scope, key=position.get)
                finished[last].append(idx.projection(scope, last))
        values = [0] * len(idx.domains)
        steps = []

        def derive(depth):
            initial = depth
            hints = []
            while depth < len(order):
                self.search("index_op", 3)
                i = order[depth]
                size = idx.domains[i]
                blocked = {}
                for coords, groups in finished[i]:
                    self.search("index_op", 1 + len(coords))
                    hits = groups.get(tuple(values[j] for j in coords))
                    if hits:
                        self.search("index_op", len(hits))
                        blocked.update(hits)
                        if len(blocked) == size:
                            break
                self.search("tuple_inspect", size)
                allowed = [v for v in range(size) if v not in blocked]
                self.build("index_op", len(blocked) + 1)
                hints.extend(blocked.values())
                if len(allowed) == 1:
                    self.search("clause_propagate")
                    hints.append(idx.alo[i])
                    values[i] = allowed[0]
                    depth += 1
                    continue
                for v in allowed:
                    self.search("index_op")
                    values[i] = v
                    child = derive(depth + 1)
                    self.search("replay_step")
                    self.build("index_op")
                    hints.append(child)
                hints.append(idx.alo[i])
                self.build("conflict_analyze")
                self.build("index_op", 1 + 2*initial)
                clause = tuple(-idx.offset[j] - values[j] for j in order[:initial])
                cid = idx.base_size + 1 + len(steps)
                steps.append((cid, clause, tuple(hints)))
                return cid
            raise _LocalWitness

        derive(0)
        return steps

    def typed_search(self):
        """MRV with incidence tie-breaks, forward filtering and cached prefix masks."""
        idx = self.index
        x = self.target
        n = len(idx.domains)
        self.search("param_op", 2*n + 2)
        masks = [(1 << d) - 1 for d in idx.domains]
        values = [0] * n
        cache = {}

        def restrict(current, scope, i):
            coords, groups = idx.projection(scope, i)
            self.search("index_op", len(coords) + 1)
            prefix = tuple(values[j] for j in coords)
            key = scope, i, prefix
            self.search("cache_op")
            if key not in cache:
                bans = groups.get(prefix, {})
                self.search("param_op", 1 + 2*len(bans))
                cache[key] = sum(1 << v for v in bans)
            self.search("param_op")
            current[i] &= ~cache[key]
            return current[i] != 0

        for i, value in x.request_pins:
            self.search("index_op", 2)
            masks[i] = 1 << value
        for scope in idx.masks:
            self.search("index_op")
            if len(scope) == 1 and not restrict(masks, scope, scope[0]):
                return None

        def visit(free, current):
            if not free:
                self.build("index_op", n)
                return tuple(values)
            self.search("index_op", 2*free.bit_count())
            self.search("param_op", 2*free.bit_count())
            i = min(_bits(free), key=lambda j: (current[j].bit_count(), -idx.degree[j]))
            self.search("param_op", 4)
            pending = free ^ (1 << i)
            choices = current[i]
            first = 1 << x.default_values[i]
            for v in (*_bits(choices & first), *_bits(choices & ~first)):
                self.search("tuple_inspect")
                self.search("index_op", n + 1)
                values[i] = v
                following = current.copy()
                for scope in idx.incident[i]:
                    self.search("index_op")
                    self.search("param_op", 2)
                    rest = pending & idx.masks[scope]
                    if rest.bit_count() == 1 and not restrict(following, scope, rest.bit_length()-1):
                        self.search("conflict_analyze")
                        break
                else:
                    result = visit(pending, following)
                    if result is not None:
                        return result
                self.search("replay_step")
            return None

        return visit((1 << n) - 1, masks)


class _CDCL:
    """Two watches, positive decisions, first UIP and geometric restarts.

    JW weights initialize the activity. Scaling the conflict increment by
    1/0.95 implements VSIDS decay without sweeping all variables. Binary
    priority is a bounded initial ordering over this same paid database.
    """

    def __init__(self, attempt, *, binary):
        self.attempt = attempt
        self.pay = attempt.search
        self.binary = binary
        self.cnf = attempt.original()
        self.n = n = self.cnf["num_vars"]
        self.pay("index_op", 5*(n + 1))
        self.rows = [None]
        self.steps = []
        self.watch = defaultdict(dict)
        self.value = [0] * (n + 1)
        self.depth = [0] * (n + 1)
        self.reason = [0] * (n + 1)
        self.activity = [0.0] * (n + 1)
        self.priority = [0] * (n + 1)
        if binary:
            self.pay("map_check", n)
            for (opt, _), var in self.cnf["var_id"].items():
                self.priority[var] = len(attempt.index.neighbors[opt])
        self.trail = []
        self.head = self.level = 0
        self.bump = 1.0

    def install(self, clause):
        cid = len(self.rows)
        self.pay("index_op")
        self.pay("literal_inspect", len(clause))
        self.pay("param_op", 1 + len(clause))
        self.rows.append(list(clause))
        weight = 2.0 ** (-len(clause))
        for lit in clause:
            self.activity[abs(lit)] += weight
        if len(clause) >= 2:
            self.pay("index_op", 2)
            for lit in clause[:2]:
                self.watch[lit][cid] = None
        return cid

    def push(self, lit, cause):
        if cause:
            self.pay("clause_propagate")
        self.pay("index_op")
        var = abs(lit)
        self.value[var], self.depth[var], self.reason[var] = lit, self.level, cause
        self.trail.append(lit)

    def propagate(self):
        while self.head < len(self.trail):
            self.pay("literal_inspect")
            false = -self.trail[self.head]
            self.head += 1
            self.pay("index_op", 1 + len(self.watch[false]))
            for cid in tuple(self.watch[false]):
                row = self.rows[cid]
                self.pay("literal_inspect", 2)
                if row[0] == false:
                    row[0], row[1] = row[1], row[0]
                other = row[0]
                if self.value[abs(other)] == other:
                    continue
                for pos in range(2, len(row)):
                    self.pay("literal_inspect")
                    lit = row[pos]
                    if self.value[abs(lit)] != -lit:
                        self.pay("index_op", 2)
                        row[1], row[pos] = lit, false
                        del self.watch[false][cid]
                        self.watch[lit][cid] = None
                        break
                else:
                    if self.value[abs(other)]:
                        return cid
                    self.push(other, cid)
        return None

    def analyze(self, conflict):
        # Resolve all used root implications too. Reversing these reasons
        # then ending with the conflict is an explicit forward unit replay.
        self.pay("conflict_analyze")
        cut = set()
        reverse = []

        def include(cid, resolved):
            self.attempt.build("index_op")
            reverse.append(cid)
            self.pay("literal_inspect", len(self.rows[cid]))
            for lit in self.rows[cid]:
                if lit != resolved and lit not in cut:
                    self.pay("param_op")
                    self.activity[abs(lit)] += self.bump
                    cut.add(lit)

        include(conflict, 0)
        for pivot in reversed(self.trail):
            self.pay("conflict_analyze")
            if -pivot not in cut:
                continue
            var = abs(pivot)
            here = self.depth[var]
            if here:
                if here != self.level:
                    continue
                self.pay("literal_inspect", len(cut))
                if sum(self.depth[abs(l)] == here for l in cut) == 1:
                    continue
            self.pay("conflict_analyze")
            cut.remove(-pivot)
            include(self.reason[var], pivot)

        self.pay("param_op")
        self.bump /= 0.95
        if self.bump > 1e100:
            self.pay("param_op", self.n + 1)
            for v in range(1, self.n + 1):
                self.activity[v] *= 1e-100
            self.bump *= 1e-100
        if cut:
            self.pay("literal_inspect", len(cut))
            self.pay("param_op", len(cut)*len(cut).bit_length())
        clause = tuple(sorted(cut, key=lambda lit: (-self.depth[abs(lit)], abs(lit))))
        self.attempt.build("index_op", 1 + len(clause) + len(reverse))
        self.steps.append((len(self.rows), clause, tuple(reversed(reverse))))
        return clause

    def backtrack(self, level):
        while self.trail:
            self.pay("literal_inspect")
            v = abs(self.trail[-1])
            if self.depth[v] <= level:
                break
            self.pay("replay_step")
            self.trail.pop()
            self.value[v] = self.depth[v] = self.reason[v] = 0
        self.level = level
        self.head = min(self.head, len(self.trail))

    def assignment(self):
        result = []
        for i, size in enumerate(self.attempt.target.option_domains):
            for v in range(size):
                self.attempt.build("index_op")
                if self.value[self.cnf["var_id"][i, v]] > 0:
                    result.append(v)
                    break
        return tuple(result)

    def solve(self):
        conflict = None
        for clause in self.cnf["clauses"]:
            cid = self.install(clause)
            if len(clause) == 1 and conflict is None:
                self.pay("literal_inspect")
                lit = clause[0]
                if self.value[abs(lit)] == -lit:
                    conflict = cid
                elif not self.value[abs(lit)]:
                    self.push(lit, cid)

        conflicts, restart = 0, 32
        while True:
            conflict = conflict or self.propagate()
            if conflict is None:
                self.pay("index_op", self.n)
                free = [v for v in range(1, self.n + 1) if not self.value[v]]
                if not free:
                    return self.attempt.settle_sat(self.assignment())
                self.pay("index_op", len(free))
                key = self.activity.__getitem__
                if self.binary:
                    def key(v):
                        return self.priority[v], self.activity[v]
                self.level += 1
                self.push(max(free, key=key), 0)
                continue

            self.pay("param_op", 2)
            conflicts += 1
            learned = self.analyze(conflict)
            if not learned:
                return self.attempt.settle_unsat(self.steps)
            jump = 0
            if len(learned) > 1:
                self.pay("literal_inspect")
                jump = self.depth[abs(learned[1])]
            if self.binary and conflicts >= 8:
                self.pay("failure_charge")
                self.binary = False
                self.attempt.select("cdcl_jw_restarts", "binary priority conflict limit, reuse watched database")
                restart = conflicts
            self.backtrack(jump)
            self.pay("literal_inspect")
            self.push(learned[0], self.install(learned))
            if conflicts >= restart:
                self.pay("param_op", 2)
                restart = restart * 3 // 2 + 16
                self.backtrack(0)
            conflict = None


def dispatch(target: BlindMCFGTarget) -> ExecutionRecord:
    """No IDs, external state, labels, oracle calls or access to an archive."""
    if type(target) is not BlindMCFGTarget:
        raise TypeError("dispatch requires a BlindMCFGTarget")
    attempt = _Attempt(target)
    try:
        return attempt.run()
    except BudgetExceeded as exc:
        return attempt.miss(exc.reason, refused_op=exc.refused_op, refused_count=exc.refused_count)
