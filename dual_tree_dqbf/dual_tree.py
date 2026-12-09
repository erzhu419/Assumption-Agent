"""Frozen source-free search and the seven matched, anonymous online arms."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import permutations
import json
import random
import time

from .dqbf import (InvalidCertificateError, observation, policy_counterexample,
                   verify_complete_policy)
from .obstructions import (CliffAntiTreeDQBF, ObstructionPattern, RowGrounder,
                           RowTransitionStep, check_small_obstruction, check_xor,
                           propose_coupled_row, role_bindings)

BASELINE = "Baseline_SourceFree"
TARGET = "Target_Only_Adaptive"
STATIC = "Static_Indexed_Union"
FULL = "Bidirectional_Adaptive_Docking"
PLUS = "T+_Only"
MINUS = "T−_Only"
SHUFFLED = "Shuffled_Donor"
ARMS = (BASELINE, TARGET, STATIC, FULL, PLUS, MINUS, SHUFFLED)


def freeze_guard(commitments):
    return tuple(sorted((v, tuple(obs), int(b)) for (v, obs), b in commitments.items()))


def thaw_guard(guard):
    return {(v, tuple(obs)): int(b) for v, obs, b in guard}


@dataclass(frozen=True)
class Snapshot:
    known_rows: tuple
    P: tuple
    pivot_cell: tuple

    def to_dict(self):
        return dict(known_rows=self.known_rows, P=self.P, pivot_cell=self.pivot_cell)

    @classmethod
    def from_dict(cls, data):
        v, obs = data["pivot_cell"]
        return cls(tuple(tuple(w) for w in data["known_rows"]),
                   freeze_guard(thaw_guard(data["P"])), (v, tuple(obs)))


def build_decision_tree(dep_tuple, labels, *, preferred_index=None):
    """Minimize within-child minority labels, tie-breaking on universal ID."""
    dep_tuple = tuple(dep_tuple)

    def build(examples, available):
        if not examples:
            return False
        ones = sum(bit for _, bit in examples)
        if ones == 0 or ones == len(examples):
            return bool(ones)
        scores = []
        for i in available:
            n_high = sum(obs[i] for obs, _ in examples)
            high_ones = sum(bit for obs, bit in examples if obs[i])
            low_ones = ones - high_ones
            errors = (min(high_ones, n_high - high_ones) +
                      min(low_ones, len(examples) - n_high - low_ones))
            scores.append((errors, i != preferred_index, dep_tuple[i], i))
        i = min(scores)[-1]
        rest = tuple(j for j in available if j != i)
        lo = [(obs, bit) for obs, bit in examples if not obs[i]]
        hi = [(obs, bit) for obs, bit in examples if obs[i]]
        return (dep_tuple[i], build(lo, rest), build(hi, rest))

    return build(list(labels.items()), tuple(range(len(dep_tuple))))


def _relative_stump(deps, labels, fragments):
    if not deps:
        return None
    for f in fragments:
        n, source_pos = f["dep_arity"], f["relative_index"]
        if n < 1 or not 0 <= source_pos < n:
            continue
        i = round(source_pos * (len(deps) - 1) / max(1, n - 1))
        lo, hi = bool(f["low"]), bool(f["high"])
        if lo != hi and all((hi if obs[i] else lo) == bit for obs, bit in labels.items()):
            return (deps[i], lo, hi)
    return None


def fit_policy(inst, grounder, positives=()):
    """Fit every known SAT cell, including commitments outside the sampled rows."""
    table = grounder.model_cells()
    labels = defaultdict(dict)
    for (v, obs), bit in {**table, **grounder.commitments}.items():
        labels[v][obs] = bit
    trees = {}
    for v in sorted(inst.outputs):
        deps = inst.dep_tuples[v]
        candidate = _relative_stump(deps, labels[v], positives)
        trees[v] = candidate if candidate is not None else build_decision_tree(deps, labels[v])
    return trees


def find_cex(inst, trees):
    # A fresh CaDiCaL process state uses the frozen deterministic default seed.
    return policy_counterexample(inst, trees)


def first_two_way(inst, grounder, row):
    for v in sorted(inst.outputs):
        obs = observation(inst, v, row)
        if (v, obs) not in grounder.commitments and grounder.is_cell_two_way(v, obs):
            return v, obs
    return None


def collect_dev_snapshots(inst, max_decisions=32, *, audit_branch=None, timeout_s=30.0, checkpoint=None):
    """Walk feasible audited branches. Only the Snapshot objects cross into Stage 3."""
    inst = inst.online_view()
    if audit_branch is None:
        from .offline import sibling_audit
        audit_branch = sibling_audit
    snapshots, audit_records = [], []
    known, guard = [], {}
    if checkpoint:
        checkpoint((snapshots, audit_records))
    while len(snapshots) < max_decisions:
        with RowGrounder(inst, guard) as g:
            for w in known:
                g.add_row(w)
            while not g.is_unsat():
                trees = fit_policy(inst, g)
                row = find_cex(inst, trees)
                if row is None:
                    verify_complete_policy(inst, trees, guard)
                    return snapshots, audit_records
                if row in known:
                    raise InvalidCertificateError("baseline policy disagrees with its training row")
                g.add_row(row)
                known.append(row)
                if g.is_unsat():
                    return snapshots, audit_records
                pivot = first_two_way(inst, g, row)
                if pivot is not None:
                    break
            else:
                return snapshots, audit_records
        snap = Snapshot(tuple(known), freeze_guard(guard), pivot)
        records = {str(bit): audit_branch(inst, {**guard, pivot: bit}, timeout_s=timeout_s)
                   for bit in (0, 1)}
        winners = []
        for bit in (0, 1):
            audit = records[str(bit)]
            if audit["status"] == "SAT" and audit.get("trees") is not None:
                verify_complete_policy(inst, audit["trees"], {**guard, pivot: bit})
                audit["verified"] = True
                winners.append(bit)
        # A native SAT verdict suffices for a feasible descent. Eligibility
        # requires a checked complete witness and a confirmed opposite loss.
        feasible = [b for b in (0, 1) if records[str(b)]["status"] == "SAT"]
        descent = (winners or feasible or [None])[0]
        audit_records.append(dict(parent=len(snapshots), branches=records, descent_bit=descent,
                                  eligible=any(records[str(1-b)]["status"] == "UNSAT"
                                               for b in winners)))
        snapshots.append(snap)
        if checkpoint:
            checkpoint((snapshots, audit_records))
        if descent is None:
            break
        guard[pivot] = descent
    return snapshots, audit_records


def mine_ramsey_donor_bank(*args, **kwargs):
    from .mining import mine_ramsey_donor_bank as mine
    return mine(*args, **kwargs)


def _digest(obj):
    return sha256(json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()).hexdigest()[:20]


def _policy_key(trees):
    return tuple(sorted(trees.items()))


class _Exhausted(Exception):
    pass


class _Ledger:
    def __init__(self, cap, seconds, result, checkpoint):
        self.start = time.process_time()
        self.deadline = self.start + seconds
        self.cap = cap
        self.result = result
        self.memo = {}
        self.xor_cache = {}
        self.checkpoint = checkpoint
        self.observe = None

    @property
    def elapsed(self):
        return time.process_time() - self.start

    def save(self):
        if self.observe is not None:
            self.observe()
        self.result["cpu_s"] = self.elapsed
        timing = self.result["timing"]
        timing["proof_search_excluding_replay"] = max(0., sum(timing[k] for k in
            ("proof", "proof_reuse", "resolution")) - timing["proof_replay"])
        if self.checkpoint is not None:
            self.checkpoint(self.result)

    def check(self):
        if time.process_time() >= self.deadline:
            raise _Exhausted

    @contextmanager
    def timing(self, tag):
        start = time.process_time()
        try:
            yield
        finally:
            self.result["timing"][tag] += time.process_time() - start

    def query(self, key, kind, call):
        self.check()
        if key in self.memo:
            self.result["cache_hits"] += 1
            return self.memo[key], False
        if self.result["paid"] >= self.cap:
            raise _Exhausted
        self.result["paid"] += 1
        self.result["paid_by_kind"][kind] += 1
        self.save()  # A killed native call has already spent this acquisition.
        with self.timing(kind):
            answer = call()
        self.check()
        self.memo[key] = answer
        return answer, True


@dataclass(frozen=True)
class _Embedding:
    source: str | None
    binding: tuple
    steps: tuple


def _indexed_plans(inst, patterns, arm):
    if arm in (BASELINE, PLUS):
        return ()
    plans = []
    if arm != TARGET:
        for data in patterns[:32]:
            pattern = ObstructionPattern.from_dict(data)
            steps = tuple(pattern.steps)
            if not steps:
                continue
            if arm == SHUFFLED:
                # Permute the transferable roles in the transition signature;
                # keep the same target embeddings, library size and query cost.
                rng = random.Random(pattern.pattern_id)
                perm = list(range(pattern.n_roles))
                rng.shuffle(perm)
                if perm == list(range(pattern.n_roles)):
                    perm = perm[1:] + perm[:1]
                steps = tuple(RowTransitionStep(s.from_step_idx, perm[s.keep_role],
                              perm[s.diff_role], perm[s.prefer_commit_role]
                              if s.prefer_commit_role is not None else None,
                              s.target_polarity_hint) for s in steps)
            for binding in role_bindings(inst, pattern, limit=4):
                plans.append(_Embedding(pattern.pattern_id, tuple(binding), steps))

    # Classical, target-only alternating requests are available to all the
    # negative-search arms, including a static union with no compatible donor.
    deps = {v: set(inst.dep_tuples[v]) for v in inst.outputs}
    for a, b in permutations(sorted(inst.outputs), 2):
        if deps[a] - deps[b] and deps[b] - deps[a]:
            steps = (RowTransitionStep(0, 0, 1, 1, None),
                     RowTransitionStep(1, 1, 0, 0, None))
            plans.append(_Embedding(None, (a, b), steps))
    return tuple(plans)


@dataclass
class _Branch:
    bit: int
    ground: RowGrounder
    done: bool = False
    paid: int = 0
    cpu_s: float = 0.0
    cex: set = field(default_factory=set)
    forced: dict = field(default_factory=dict)
    hot: set = field(default_factory=set)
    anchor: tuple | None = None
    chains: dict = field(default_factory=dict)
    counts: Counter = field(default_factory=Counter)
    yields: Counter = field(default_factory=Counter)
    source_rows: dict = field(default_factory=dict)
    forward_rows: set = field(default_factory=set)
    pending_yield: int | None = None
    cursor: int = 0
    negative_left: int = 0
    small_done: bool = False
    algebraic_loss: bool = False
    symbolic_rows: tuple | None = None
    node: object = None
    pending_flip: dict | None = None
    cached_node: object = None


def _candidate(ground, inst, fragments, ledger):
    with ledger.timing("positive_update"):
        return fit_policy(inst, ground, fragments)


def _value(inst, output, tree, row):
    dep = inst.dep_positions[output]
    values = dict(zip(inst.dep_tuples[output], (row[i] for i in dep)))
    while isinstance(tree, (list, tuple)):
        split, lo, hi = tree
        tree = hi if values[split] else lo
    return int(tree)


def _request_options(inst, branch, plans, ledger):
    visited = {v: list(dict.fromkeys(observation(inst, v, row) for row in branch.ground.rows))
               for v in inst.outputs}
    options = []
    for offset in range(min(4, len(plans))):
        index = (branch.cursor + offset) % len(plans)
        plan = plans[index]
        step_idx, chain = branch.chains.get(index, (0, [branch.anchor]))
        spec = plan.steps[step_idx]
        anchor = chain[spec.from_step_idx]
        keep, diff = plan.binding[spec.keep_role], plan.binding[spec.diff_role]
        obs = observation(inst, keep, anchor)
        excluded = tuple(sorted(set(visited[diff][-16:])))
        stable = tuple(sorted((c, b) for c, b in branch.forced.items() if c[0] != diff))
        key = ("row_query", keep, diff, obs, excluded, stable, spec.target_polarity_hint)
        # Keep the frozen ordering for exact ties; all feedback comes from this
        # live branch. Distinct semantic keys distinguish actual solver calls.
        live_obs = observation(inst, keep, branch.anchor)
        score = (int((keep, obs) in branch.hot and obs == live_obs),
                 int((keep, obs) in branch.forced),
                 branch.yields[index] / max(1, branch.counts[index]))
        options.append((index, spec, chain, step_idx, key, score, visited))
    return options


def _coupled(inst, branch, plans, ledger, adaptive, events, parent):
    with ledger.timing("retrieval"):
        options = _request_options(inst, branch, plans, ledger)
        # Indexed plans can instantiate the same query. Reusing it is cheap;
        # compare the next paid selections after removing memoized requests.
        fresh = [o for o in options if o[4] not in ledger.memo]
        pool = fresh or options
        static = pool[0]
        chosen = max(pool, key=lambda o: o[5]) if adaptive else static
        index, step, chain, step_idx, key, _, visited = chosen
        plan = plans[index]
    query_start = time.process_time()
    row, paid = ledger.query(key, "row_query", lambda: propose_coupled_row(
        inst, branch.ground, plan.binding, step, chain[step.from_step_idx],
        visited, branch.forced))
    if paid and row is None:
        ledger.result["failed_proposals"] += 1
        ledger.result["timing"]["failed_row_proposals"] += time.process_time() - query_start
    changed = paid and key != static[4] and plan.source is not None and adaptive
    if paid:
        branch.counts[index] += 1
    branch.pending_yield = index
    branch.cursor = (branch.cursor + 1) % len(plans)
    branch.negative_left -= 1
    new = row is not None and branch.ground.add_row(row)
    if new and paid and plan.source:
        branch.source_rows[row] = plan.source
    if new and step_idx + 1 < len(plan.steps):
        branch.chains[index] = (step_idx + 1, [*chain, row])
    else:
        branch.chains.pop(index, None)
    if changed:
        ledger.result["tplus_to_tminus_changes"] += 1
        if new:
            branch.forward_rows.add(row)
    events.append(dict(kind="coupled", parent=parent, bit=branch.bit, paid=paid,
                       at=ledger.result["paid"], query=_digest(key),
                       fixed_query=_digest(static[4]), changed=changed, novel=bool(new),
                       binding=plan.binding, step=step_idx, score=chosen[5], fixed_score=static[5],
                       row=row, anchor=chain[step.from_step_idx], pattern_id=plan.source))
    return new


def _positive_step(inst, branch, positives, ledger, parent, parent_start, events, fixed_events):
    trees = _candidate(branch.ground, inst, positives, ledger)
    key = ("cex", _policy_key(trees))
    start = ledger.result["paid"]
    event = dict(kind="positive_choice", parent=parent, bit=branch.bit,
                 parent_paid=start - parent_start, at=start, policy=_digest(key))
    events.append(event)
    row, paid = ledger.query(key, "cex", lambda: find_cex(inst, trees))
    event.update(row=row, paid=paid)
    veto = branch.pending_flip
    if veto is not None:
        # Use only recorded concrete candidates of the frozen control. Its
        # trace is instrumentation and never becomes arm state or solver data.
        fixed = next((e for e in fixed_events if e["parent"] == parent and
                      e["parent_paid"] >= veto["parent_paid"]), None)
        if fixed and fixed["bit"] == veto["bit"]:
            ledger.result["tminus_to_tplus_changes"] += 1
            veto["reverse_changes"] = 1
            veto["fixed_positive"] = fixed
            veto["next_positive"] = event.copy()
        branch.pending_flip = None
    if row is None:
        # Includes dependency and current-guard checks in a fresh solver.
        with ledger.timing("policy_replay"):
            verify_complete_policy(inst, trees, branch.ground.commitments)
        ledger.result["whole_decision"] = "SAT"
        ledger.result["wins"].append(dict(parent=parent, bit=branch.bit,
                                          trees=trees, cpu_s=ledger.elapsed))
        branch.done = True
        return False
    if not branch.ground.add_row(row):
        raise InvalidCertificateError("candidate failed on an already fitted row")
    if paid:
        branch.cex.add(row)
    branch.anchor = row
    branch.negative_left = 2
    # Retain the conflicting candidate until the new grounded forced cells
    # have been identified; these are the observations driving the next query.
    branch.hot = {(v, observation(inst, v, row)) for v in inst.outputs
                  if (v, observation(inst, v, row)) in branch.forced and
                  _value(inst, v, trees[v], row) != branch.forced[(v, observation(inst, v, row))]}
    labels = None if branch.ground.is_unsat() else branch.ground.model_cells()
    if labels is not None:
        for v in inst.outputs:
            cell = (v, observation(inst, v, row))
            if _value(inst, v, trees[v], row) != labels[cell]:
                branch.hot.add(cell)
    return True


def _solve_parent(inst, snap, parent, plans, fragments, arm, ledger, dag, fixed_events):
    result, events = ledger.result, ledger.result["events"]
    parent_cpu_start = time.process_time()
    parent_start = result["paid"]
    exposure = {"cpu_s": 0., "bits": {}}
    result["parent_exposure"][str(parent)] = exposure
    active = None

    def observe():
        now = time.process_time()
        exposure["cpu_s"] = result["index_cpu_s"] + now - parent_cpu_start
        for b in branches:
            extra = now - active[1] if active is not None and active[0] is b else 0.0
            exposure["bits"][str(b.bit)] = b.cpu_s + extra

    root = snap is None
    guard = {} if root else thaw_guard(snap.P)
    branches = []
    ledger.observe = observe
    try:
        for bit in range(1 if root else 2):
            init_start = time.process_time()
            commitments = guard if root else {**guard, snap.pivot_cell: bit}
            g = RowGrounder(inst, commitments, deadline=ledger.deadline)
            branches.append(_Branch(bit, g))
            for row in (() if root else snap.known_rows):
                g.add_row(row)
            if not root and g.is_unsat():
                raise InvalidCertificateError("snapshot pivot was not two-way")
            # Reapply previously verified weaker guards, charging a cache hit.
            # Search history may reduce work but never creates a new strict hit.
            branches[-1].cached_node = next((node for node in dag.nodes
                                      if node.commitments.items() <= commitments.items()), None)
            branches[-1].cpu_s += time.process_time() - init_start
        bit = 0
        quantum = 0
        while not all(b.done for b in branches):
            ledger.check()
            branch = branches[bit]
            if branch.done:
                bit = 1 - bit
                quantum = 0
                continue
            peer = None if root else branches[1-bit]
            g = branch.ground
            start, paid0 = time.process_time(), result["paid"]
            active = branch, start
            new = False
            move_to_peer = False
            if branch.cached_node is not None or branch.algebraic_loss or g.is_unsat():
                if branch.cached_node is not None:
                    ancestor = branch.cached_node
                    with ledger.timing("proof_reuse"):
                        node = dag.record(ancestor.rows, g.commitments, "guard_subsumption",
                                          parent_links=(ancestor.node_id,))
                    result["cache_hits"] += 1
                    fresh = False
                else:
                    rows = branch.symbolic_rows or tuple(g.rows)
                    key = ("proof", freeze_guard(g.commitments), tuple(sorted(rows)))
                    node, fresh = ledger.query(key, "proof", lambda: dag.record(
                        rows, g.commitments, provenance={"kind": "target_grounded",
                                                         "parent": parent, "bit": bit}))
                branch.node, branch.done = node, True
                if fresh or branch.cached_node is not None:
                    result["timing"]["proof_replay"] += node.replay_cpu_s
                pattern_ids = sorted({branch.source_rows[w] for w in node.rows
                                      if w in branch.source_rows})
                veto = dict(parent=parent, bit=bit, rows=node.rows, guard=freeze_guard(node.commitments),
                            pattern_ids=pattern_ids, width=node.width, depth=node.depth,
                            paid=result["paid"], branch_paid=branch.paid + result["paid"] - paid0,
                            parent_paid=result["paid"] - parent_start, fresh=fresh,
                            distinct_cex=len(branch.cex), cpu_s=ledger.elapsed,
                            parent_cpu_s=result["index_cpu_s"] + time.process_time() - parent_cpu_start,
                            branch_cpu_s=branch.cpu_s + time.process_time() - start,
                            forward_changes=len(set(node.rows) & branch.forward_rows),
                            reverse_changes=0, node_id=node.node_id, parent_links=node.parent_links,
                            original_guard=freeze_guard(node.original_guard),
                            relaxed_cells=freeze_guard(node.removed_guard), provenance=node.provenance)
                if not root:
                    result["vetoes"].append(veto)
                else:
                    result["root_proof"] = veto
                if not node.commitments:
                    result["whole_decision"] = "UNSAT"
                if peer is not None and peer.node is not None:
                    resolution_key = ("resolution", branch.node.node_id, peer.node.node_id, snap.pivot_cell)
                    parent_node, acquired = ledger.query(resolution_key, "resolution", lambda:
                        dag.resolve(branch.node, peer.node, snap.pivot_cell, guard))
                    if acquired:
                        result["timing"]["proof_replay"] += parent_node.replay_cpu_s
                    if not parent_node.commitments:
                        result["whole_decision"] = "UNSAT"
                    result["resolved"].append(dict(parent=parent, rows=parent_node.rows,
                                         guard=freeze_guard(parent_node.commitments),
                                         depth=parent_node.depth, children=parent_node.parent_links,
                                         node_id=parent_node.node_id, pivot=snap.pivot_cell,
                                         original_guard=freeze_guard(parent_node.original_guard),
                                         relaxed_cells=freeze_guard(parent_node.removed_guard)))
                elif peer is not None and not peer.done:
                    # Replayable conflict rows give a legal training set on
                    # the opposite pivot. Its candidate is constructed afresh.
                    for w in node.rows:
                        peer.ground.add_row(w)
                    peer.pending_flip = veto if arm == FULL and fresh and quantum < 31 else None
                    peer.negative_left = 0
                ledger.save()
                move_to_peer = True
            elif (arm not in (BASELINE, PLUS) and branch.anchor is not None and
                  not branch.small_done and branch.pending_flip is None):
                branch.small_done = True
                # Online classical control is much smaller than the separate
                # post-hoc max_k=4 audit. All negative-search arms get it.
                allowance = min(1.0, (ledger.deadline - time.process_time()) / 10)
                audit, _ = ledger.query(("small", freeze_guard(g.commitments)), "small",
                         lambda: check_small_obstruction(inst, g.commitments, max_k=3,
                                                        time_cap_s=max(0., allowance), in_process=True))
                events.append(dict(kind="small", parent=parent, bit=bit, status=audit["status"]))
                if audit["status"] == "FOUND_SMALL":
                    branch.symbolic_rows = tuple(map(tuple, audit["witness_rows"]))
                    for w in branch.symbolic_rows:
                        g.add_row(w)
                    branch.algebraic_loss = True
            elif plans and branch.anchor is not None and branch.negative_left > 0:
                with ledger.timing("propagation"):
                    forced = g.forced_cells()
                added = set(forced) - set(branch.forced)
                branch.hot.update(added)
                if branch.pending_yield is not None:
                    branch.yields[branch.pending_yield] += len(added)
                branch.forced = forced
                new = _coupled(inst, branch, plans, ledger, arm != STATIC, events, parent)
            else:
                new = _positive_step(inst, branch, fragments, ledger, parent, parent_start,
                                     events, fixed_events)
            if new and arm not in (BASELINE, PLUS):
                with ledger.timing("xor"):
                    branch.algebraic_loss = check_xor(inst, g.rows, g.commitments, deadline=ledger.deadline,
                                                      cache=ledger.xor_cache)
            if new and branch.pending_yield is not None and branch.negative_left == 0:
                branch.pending_yield = None
            branch.cpu_s += time.process_time() - start
            active = None
            branch.paid += result["paid"] - paid0
            quantum += 1
            if peer is not None and (move_to_peer or branch.done or
                    (quantum >= 32 and not peer.done and not branch.algebraic_loss and not g.is_unsat())):
                bit = 1 - bit
                quantum = 0
    finally:
        observe()
        ledger.observe = None
        for branch in branches:
            branch.ground.close()


def run_arm(inst, snapshots, arm, bank, cpu_s=60.0, max_acquisitions=256, *,
            checkpoint=None, fixed_replay=None):
    """One shared formula-arm budget for all frozen parents and both signs."""
    inst = inst.online_view()
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm}")
    result = dict(arm=arm, anon_id=inst.anon_id, cpu_s=0., paid=0, cache_hits=0,
                  invalid_certs=0, failed_proposals=0, whole_decision=None, wins=[], vetoes=[], resolved=[],
                  events=[], parent_exposure={}, index_cpu_s=0., timing=Counter(), paid_by_kind=Counter(),
                  tplus_to_tminus_changes=0, tminus_to_tplus_changes=0, stop="EXHAUSTED")
    ledger = _Ledger(max_acquisitions, cpu_s, result, checkpoint)
    dag = CliffAntiTreeDQBF(inst, deadline=ledger.deadline)
    fixed_events = [e for e in (fixed_replay or {}).get("events", ())
                    if e.get("kind") == "positive_choice" and e.get("paid") is True]
    ledger.save()
    try:
        with ledger.timing("retrieval"):
            plans = _indexed_plans(inst, bank.get("patterns", []), arm)
            fragments = bank.get("positives", []) if arm in (FULL, PLUS, STATIC, SHUFFLED) else []
        result["index_cpu_s"] = result["timing"]["retrieval"]
        if not snapshots:
            _solve_parent(inst, None, -1, plans, fragments, arm, ledger, dag, fixed_events)
        for parent, snapshot in enumerate(snapshots):
            ledger.check()
            snap = Snapshot.from_dict(snapshot) if isinstance(snapshot, dict) else snapshot
            _solve_parent(inst, snap, parent, plans, fragments, arm, ledger, dag, fixed_events)
            ledger.save()
    except (_Exhausted, TimeoutError):
        result["stop"] = "CPU_LIMIT" if time.process_time() >= ledger.deadline else "ACQUISITION_LIMIT"
    except InvalidCertificateError as error:
        result["invalid_certs"] += 1
        result["stop"] = "INVALID_CERTIFICATE"
        result["error"] = str(error)
    ledger.save()
    return result
