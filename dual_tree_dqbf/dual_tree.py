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
                           excluded_observations, propose_coupled_row, role_bindings)

BASELINE = "Baseline_SourceFree"
TARGET = "Target_Only_Adaptive"
STATIC = "Static_Indexed_Union"
FULL = "Bidirectional_Adaptive_Docking"
PLUS = "T+_Only"
MINUS = "T−_Only"
SHUFFLED = "Shuffled_Donor"
ARMS = (BASELINE, TARGET, STATIC, FULL, PLUS, MINUS, SHUFFLED)
MAX_SNAPSHOTS = 32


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


def collect_dev_snapshots(inst, max_decisions=MAX_SNAPSHOTS, *, checkpoint=None):
    """Freeze the deterministic source-free trace, retaining CEX rows on backtrack."""
    inst = inst.online_view()
    snapshots, known, alternatives = [], [], []
    guard = {}
    while len(snapshots) < min(max_decisions, MAX_SNAPSHOTS):
        with RowGrounder(inst, guard) as g:
            for row in known:
                g.add_row(row)
            while True:
                if g.is_unsat():
                    if not alternatives:
                        return snapshots
                    guard = alternatives.pop()
                    break
                trees = fit_policy(inst, g)
                row = find_cex(inst, trees)
                if row is None:
                    verify_complete_policy(inst, trees, guard)
                    return snapshots
                if row in known:
                    raise InvalidCertificateError("baseline policy disagrees with its training row")
                known.append(row)
                g.add_row(row)
                if g.is_unsat():
                    continue
                pivot = first_two_way(inst, g, row)
                if pivot is None:
                    continue
                snapshots.append(Snapshot(tuple(known), freeze_guard(guard), pivot))
                if checkpoint:
                    checkpoint(snapshots)
                descent = int(g.model_cells()[pivot])
                alternatives.append({**guard, pivot: 1 - descent})
                guard = {**guard, pivot: descent}
                break
    return snapshots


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
        self.result["worker_cpu_s"] = time.process_time()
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
    positive: RowGrounder | None = None
    positive_live: bool = True
    incoming_rows: tuple = ()
    done: bool = False
    paid: int = 0
    cpu_s: float = 0.0
    cap_hit: bool = False
    cex: set = field(default_factory=set)
    forced: dict = field(default_factory=dict)
    hot: set = field(default_factory=set)
    anchor: tuple | None = None
    chains: dict = field(default_factory=dict)
    counts: Counter = field(default_factory=Counter)
    yields: Counter = field(default_factory=Counter)
    source_rows: dict = field(default_factory=dict)
    feedback: dict | None = None
    forward_rows: dict = field(default_factory=dict)
    pending_yield: int | None = None
    cursor: int = 0
    negative_left: int = 0
    small_done: bool = False
    algebraic_loss: bool = False
    symbolic_rows: tuple | None = None
    node: object = None
    pending_flip: dict | None = None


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


def _next_request(inst, branch, plans, memo, adaptive, anchor, hot, forced, rows):
    """Pure selection. The live and counterfactual calls share history, plans and memo."""
    if anchor is None:
        return None
    visited = {v: list(dict.fromkeys(observation(inst, v, row) for row in rows))
               for v in inst.outputs}
    def option(index):
        plan = plans[index]
        step_idx, chain = branch.chains.get(index, (0, [anchor]))
        spec = plan.steps[step_idx]
        request_anchor = chain[spec.from_step_idx]
        keep, diff = plan.binding[spec.keep_role], plan.binding[spec.diff_role]
        obs = observation(inst, keep, request_anchor)
        excluded = excluded_observations(inst, diff, request_anchor, visited)
        stable = tuple(sorted((c, b) for c, b in forced.items() if c[0] != diff))
        key = ("row_query", keep, diff, obs, excluded, stable, spec.target_polarity_hint)
        # Keep the frozen ordering for exact ties; all feedback comes from this
        # live branch. Distinct semantic keys distinguish actual solver calls.
        live_obs = observation(inst, keep, anchor)
        score = (int((keep, obs) in hot and obs == live_obs),
                 int((keep, obs) in forced),
                 branch.yields[index] / max(1, branch.counts[index]))
        return index, spec, chain, step_idx, key, score, visited

    # Keep indexed priority within each window. A memoized window cannot
    # conceal the actual next paid query in a later window.
    fallback = None
    for start in range(0, len(plans), 4):
        window = [option((branch.cursor + offset) % len(plans))
                  for offset in range(start, min(start + 4, len(plans)))]
        fresh = [candidate for candidate in window if candidate[4] not in memo]
        pool = fresh or window
        selected = max(pool, key=lambda o: o[5]) if adaptive else pool[0]
        if fresh:
            return selected
        if fallback is None:
            fallback = selected
    return fallback


def _coupled(inst, branch, plans, ledger, arm, events, parent):
    with ledger.timing("retrieval"):
        rows = branch.ground.rows
        chosen = _next_request(inst, branch, plans, ledger.memo, arm != STATIC,
                               branch.anchor, branch.hot, branch.forced, rows)
        feedback = branch.feedback
        counter = None
        if arm == FULL and feedback and feedback["at"] == ledger.result["paid"]:
            # Hide only the fresh CEX and its forced-cell delta. Rank with the
            # identical adaptive selector, including its historical yields.
            counter = _next_request(inst, branch, plans, ledger.memo, True,
                                    feedback["prior_anchor"], feedback["prior_hot"],
                                    feedback["prior_forced"], [w for w in rows if w != feedback["row"]])
        counter_paid_key = counter[4] if counter and counter[4] not in ledger.memo else None
        index, step, chain, step_idx, key, _, visited = chosen
        plan = plans[index]
    query_start = time.process_time()
    row, paid = ledger.query(key, "row_query", lambda: propose_coupled_row(
        inst, branch.ground, plan.binding, step, chain[step.from_step_idx],
        visited, branch.forced))
    if paid and row is None:
        ledger.result["failed_proposals"] += 1
        ledger.result["timing"]["failed_row_proposals"] += time.process_time() - query_start
    if paid:
        branch.counts[index] += 1
    branch.feedback = None
    branch.pending_yield = index
    branch.cursor = (branch.cursor + 1) % len(plans)
    # When every plan is cached, consume that answer and return to T+.
    # A later round will start with its own candidate and feedback.
    branch.negative_left = branch.negative_left - 1 if paid else 0
    new = row is not None and branch.ground.add_row(row)
    if new and paid and plan.source:
        branch.source_rows[row] = plan.source
    if new and step_idx + 1 < len(plan.steps):
        branch.chains[index] = (step_idx + 1, [*chain, row])
    else:
        branch.chains.pop(index, None)
    event = dict(kind="coupled", parent=parent, bit=branch.bit, paid=paid,
                 at=ledger.result["paid"], query=_digest(key), novel=bool(new),
                 without_feedback_query=_digest(counter_paid_key) if counter_paid_key else None,
                 changed=False, binding=plan.binding, step=step_idx, row=row,
                 anchor=chain[step.from_step_idx], pattern_id=plan.source)
    events.append(event)
    if paid and new and counter_paid_key is not None and key != counter_paid_key:
        event.update(feedback_row=feedback["row"], feedback_at=feedback["at"])
        branch.forward_rows[row] = event  # Await inclusion in a checked obstruction.
    return new


def _choose_bit(branches, priority, *, positive=False, omit_proof=None):
    """Pick the first live positive branch in the shared round-robin order."""
    for offset in range(len(branches)):
        bit = (priority + offset) % len(branches)
        b = branches[bit]
        if positive and not b.positive_live:
            continue
        if not b.done or (omit_proof is not None and b.node is omit_proof):
            return bit
    return None


def _positive_step(inst, branch, positives, ledger, parent, parent_start, events,
                   branches, priority, track_feedback):
    trees = _candidate(branch.positive, inst, positives, ledger)
    key = ("cex", _policy_key(trees))
    start = ledger.result["paid"]
    event = dict(kind="positive_choice", parent=parent, bit=branch.bit,
                 parent_paid=start - parent_start, at=start, policy=_digest(key))
    events.append(event)
    veto = branch.pending_flip
    if veto is not None:
        # Same queue and priority as the actual dispatch. Withhold just this
        # checked veto, leaving every other branch decision in place.
        without = _choose_bit(branches, priority, positive=True, omit_proof=branches[veto["bit"]].node)
    row, paid = ledger.query(key, "cex", lambda: find_cex(inst, trees))
    event.update(row=row, paid=paid)
    if veto is not None:
        if without == veto["bit"] and paid:
            ledger.result["tminus_to_tplus_changes"] += 1
            veto.update(reverse_changes=1, without_proof_positive=without,
                        next_positive=event.copy(), priority_bit=priority)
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
    branch.feedback = None
    if track_feedback and paid and branch.anchor is not None and row not in branch.ground.rows:
        # Capture the channel input before adding w*. Delayed propagation of
        # older negative rows cannot masquerade as new T+ forced cells.
        with ledger.timing("propagation"):
            prior_forced = branch.ground.forced_cells()
        branch.feedback = dict(at=ledger.result["paid"], row=row,
                               prior_anchor=branch.anchor,
                               prior_hot=branch.hot.copy(), prior_forced=prior_forced)
        branch.forced = prior_forced
    if not branch.positive.add_row(row):
        raise InvalidCertificateError("candidate failed on an already fitted row")
    if branch.positive is not branch.ground:
        branch.ground.add_row(row)
    branch.positive_live = not branch.positive.is_unsat()
    if paid:
        branch.cex.add(row)
    branch.anchor = row
    branch.negative_left = 2
    branch.pending_yield = None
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


def _solve_parent(inst, snap, parent, plans, fragments, arm, ledger, dag):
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
            running = active is not None and active[0] is b
            extra = now - active[1] if running else 0.0
            acquired = result["paid"] - active[2] if running else 0
            if running and (active[1] < ledger.deadline <= now or
                            (acquired and result["paid"] == ledger.cap)):
                b.cap_hit = True
            exposure["bits"][str(b.bit)] = dict(cpu_s=b.cpu_s + extra, paid=b.paid + acquired,
                                                cap_hit=b.cap_hit)
        result["active_branch"] = dict(parent=parent, bit=active[0].bit) if active else None

    root = snap is None
    guard = {} if root else thaw_guard(snap.P)
    branches = []
    ledger.observe = observe
    try:
        for bit in range(1 if root else 2):
            init_start = time.process_time()
            commitments = guard if root else {**guard, snap.pivot_cell: bit}
            b = _Branch(bit, None)
            branches.append(b)
            active = b, init_start, result["paid"]
            ledger.save()
            b.ground = g = RowGrounder(inst, commitments, deadline=ledger.deadline)
            # T+ keeps the candidate it could actually extend without T−'s
            # verdict. An unchecked negative search row is private to T−.
            b.positive = (g if arm in (BASELINE, PLUS) else
                          RowGrounder(inst, commitments, deadline=ledger.deadline))
            for row in (() if root else snap.known_rows):
                g.add_row(row)
                if b.positive is not g:
                    b.positive.add_row(row)
            if not root and g.is_unsat():
                raise InvalidCertificateError("snapshot pivot was not two-way")
            observe()
            b.cpu_s += time.process_time() - init_start
            active = None
            ledger.save()
        priority = 0
        quantum = 0
        while (bit := _choose_bit(branches, priority)) is not None:
            ledger.check()
            branch = branches[bit]
            peer = None if root else branches[1-bit]
            g = branch.ground
            start, paid0 = time.process_time(), result["paid"]
            active = branch, start, paid0
            ledger.save()
            new = False
            if branch.incoming_rows:
                for row in branch.incoming_rows:
                    g.add_row(row)
                    if branch.positive is not g:
                        branch.positive.add_row(row)
                branch.positive_live = not branch.positive.is_unsat()
                branch.incoming_rows = ()
            with ledger.timing("proof_reuse"):
                ancestor = next((n for n in dag.nodes if n.commitments.items() <= g.commitments.items()), None)
            if ancestor is not None or branch.algebraic_loss or g.is_unsat():
                if ancestor is not None:
                    node = ancestor
                    result["cache_hits"] += 1
                    fresh = False
                else:
                    rows = branch.symbolic_rows or tuple(g.rows)
                    key = ("proof", freeze_guard(g.commitments), tuple(sorted(rows)))
                    node, fresh = ledger.query(key, "proof", lambda: dag.record(
                        rows, g.commitments, provenance={"kind": "target_grounded",
                                                         "parent": parent, "bit": bit}))
                branch.node, branch.done = node, True
                if fresh:
                    result["timing"]["proof_replay"] += node.replay_cpu_s
                forward = [branch.forward_rows[w] for w in node.rows
                           if fresh and w in branch.forward_rows]
                for event in forward:
                    event.update(changed=True, proof_node_id=node.node_id)
                result["tplus_to_tminus_changes"] += len(forward)
                pattern_ids = sorted({branch.source_rows[w] for w in node.rows
                                      if w in branch.source_rows})
                veto = dict(parent=parent, bit=bit, rows=node.rows, guard=freeze_guard(node.commitments),
                            pattern_ids=pattern_ids, width=node.width, depth=node.depth,
                            paid=result["paid"], branch_paid=branch.paid + result["paid"] - paid0,
                            parent_paid=result["paid"] - parent_start, fresh=fresh,
                            distinct_cex=len(branch.cex), cpu_s=ledger.elapsed,
                            parent_cpu_s=result["index_cpu_s"] + time.process_time() - parent_cpu_start,
                            branch_cpu_s=branch.cpu_s + time.process_time() - start,
                            forward_changes=len(forward), forward_queries=[e["at"] for e in forward],
                            reverse_changes=0, node_id=node.node_id, parent_links=node.parent_links,
                            original_guard=freeze_guard(node.original_guard),
                            relaxed_cells=freeze_guard(node.removed_guard), provenance=node.provenance)
                if not root:
                    result["vetoes"].append(veto)
                else:
                    result["root_proof"] = veto
                if not node.commitments:
                    result["whole_decision"] = "UNSAT"
                if (peer is not None and peer.node is not None and
                        all(snap.pivot_cell in n.commitments for n in (node, peer.node))):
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
                    peer.incoming_rows = node.rows
                    peer.pending_flip = veto if arm == FULL and fresh else None
                    peer.negative_left = 0
                ledger.save()
            elif (arm not in (BASELINE, PLUS) and branch.anchor is not None and
                  not branch.small_done):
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
                new = _coupled(inst, branch, plans, ledger, arm, events, parent)
            else:
                # At a positive dispatch the same queue orders feasible T+
                # candidates for the observed and counterfactual choices.
                assert _choose_bit(branches, priority, positive=True) == bit
                new = _positive_step(inst, branch, fragments, ledger, parent, parent_start,
                                     events, branches, priority, bool(plans))
            if new and arm not in (BASELINE, PLUS):
                with ledger.timing("xor"):
                    branch.algebraic_loss = check_xor(inst, g.rows, g.commitments, deadline=ledger.deadline,
                                                      cache=ledger.xor_cache)
            if new and branch.pending_yield is not None and branch.negative_left == 0:
                branch.pending_yield = None
            observe()
            branch.cpu_s += time.process_time() - start
            active = None
            branch.paid += result["paid"] - paid0
            quantum += 1
            if peer is not None and quantum >= 32:
                priority = 1 - priority
                quantum = 0
            next_bit = _choose_bit(branches, priority)
            if next_bit is not None and next_bit != bit:
                # Publish an idle checkpoint before entering the next sibling.
                # A hard kill during its setup cannot be charged to this bit.
                ledger.save()
    finally:
        observe()
        result["active_branch"] = None
        ledger.observe = None
        ledger.save()
        for branch in branches:
            if branch.ground is not None:
                branch.ground.close()
            if branch.positive is not None and branch.positive is not branch.ground:
                branch.positive.close()


def run_arm(inst, snapshots, arm, bank, cpu_s=60.0, max_acquisitions=256, *,
            checkpoint=None):
    """One shared formula-arm budget for all frozen parents and both signs."""
    inst = inst.online_view()
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm}")
    result = dict(arm=arm, anon_id=inst.anon_id, cpu_s=0., paid=0, cache_hits=0,
                  invalid_certs=0, failed_proposals=0, whole_decision=None, wins=[], vetoes=[], resolved=[],
                  events=[], parent_exposure={}, active_branch=None, index_cpu_s=0.,
                  timing=Counter(), paid_by_kind=Counter(),
                  tplus_to_tminus_changes=0, tminus_to_tplus_changes=0, stop="EXHAUSTED")
    ledger = _Ledger(max_acquisitions, cpu_s, result, checkpoint)
    dag = CliffAntiTreeDQBF(inst, deadline=ledger.deadline)
    ledger.save()
    try:
        with ledger.timing("retrieval"):
            plans = _indexed_plans(inst, bank.get("patterns", []), arm)
            fragments = bank.get("positives", []) if arm in (FULL, PLUS, STATIC, SHUFFLED) else []
        result["index_cpu_s"] = result["timing"]["retrieval"]
        if not snapshots:
            _solve_parent(inst, None, -1, plans, fragments, arm, ledger, dag)
        for parent, snapshot in enumerate(snapshots):
            ledger.check()
            snap = Snapshot.from_dict(snapshot) if isinstance(snapshot, dict) else snapshot
            _solve_parent(inst, snap, parent, plans, fragments, arm, ledger, dag)
            ledger.save()
    except (_Exhausted, TimeoutError):
        result["stop"] = "CPU_LIMIT" if time.process_time() >= ledger.deadline else "ACQUISITION_LIMIT"
    except InvalidCertificateError as error:
        result["invalid_certs"] += 1
        result["stop"] = "INVALID_CERTIFICATE"
        result["error"] = str(error)
    ledger.save()
    return result
