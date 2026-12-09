"""Budgeted depth-two proof search on a common, verified critical-block task."""

import heapq
import random
from collections import defaultdict
from dataclasses import fields
from time import process_time

from .instances import guard_unsealed
from .propagator import classical_fixpoint
from .resolution import (
    InvalidBoundError, LeafRefutation, ProofSkeleton, SplitRefutation,
    StructuralContext, extract_proof_structure, is_unresolved, order_closure,
    proof_to_dict, verify_resolution_proof,
)
from .scheduling import solve_under_partial_order


DONOR = "Donor_DualTree_Skeleton"
RANDOM = "Random_Eligible"
GENERIC = "Generic_Target_Only"
POLICY_NAMES = (DONOR, RANDOM, GENERIC)


def _frozen(x):
    return tuple(_frozen(v) for v in x) if isinstance(x, (list, tuple)) else x


def _key(fragment):
    record = fragment["skeleton"]
    return ProofSkeleton(*(_frozen(record[f.name]) for f in fields(ProofSkeleton)))


def _whole_keys(fragments, cross_branch):
    branches = []
    positive_branches = []
    for fragment in fragments:
        branch = (_key(fragment), fragment["root_follows_incumbent"])
        branches.append(branch)
        positive_branches.append((*branch, tuple(fragment["positive_order"])))
    relation = positive_order = None
    if cross_branch is not None:
        relation = (cross_branch["same_second_pivot"], _key(cross_branch))
        positive_order = tuple(cross_branch["positive_order"])
    return ((tuple(sorted(branches)), relation),
            (tuple(sorted(positive_branches)), relation, positive_order))


class _BankIndex:
    def __init__(self, bank):
        self.support = defaultdict(set)
        self.positive_support = defaultdict(set)
        self.whole_proofs = defaultdict(set)
        self.whole_positive = defaultdict(set)
        self.role_shapes = set()
        for receipt in (bank or {}).get("records", ()):
            source_id = receipt["source_id"]
            for fragment in receipt["fragments"]:
                key = _key(fragment)
                self.support[key].add(source_id)
                self.positive_support[key, tuple(fragment["positive_order"])].add(source_id)
                self.role_shapes.add((key.same_machine, key.block_roles))
            whole, positive = _whole_keys(receipt["fragments"], receipt.get("cross_branch"))
            self.whole_proofs[whole].add(source_id)
            self.whole_positive[positive].add(source_id)


def _random_pairs(pairs, seed):
    """Partial Fisher-Yates on the N*(N-1) directed index pairs."""
    rng = random.Random(seed)
    n = len(pairs)
    remaining = n * (n - 1)
    swaps = {}
    while remaining:
        pos = rng.randrange(remaining)
        value = swaps.get(pos, pos)
        remaining -= 1
        tail = swaps.pop(remaining, remaining)
        if pos != remaining:
            swaps[pos] = tail
        a, b = divmod(value, n - 1)
        yield pairs[a], pairs[b + (b >= a)]


def _generic_pairs(pairs, ctx):
    """Merge sorted rows of descending joint head/work/tail tightness."""
    tight = {p: max(ctx.tightness(p), ctx.tightness(p[::-1])) for p in pairs}
    ordered = sorted(pairs, key=lambda p: (-tight[p], p))

    def entry(p, j):
        q = ordered[j]
        return -(tight[p] + tight[q]), -tight[p], p, q, j

    queue = [entry(p, 0) for p in ordered]
    heapq.heapify(queue)
    while queue:
        _, _, p, q, j = heapq.heappop(queue)
        if j + 1 < len(ordered):
            heapq.heappush(queue, entry(p, j + 1))
        if p != q:
            yield p, q


def _donor_pairs(pairs, ctx, index):
    if not index.support:
        yield from _generic_pairs(pairs, ctx)
        return
    matched = []
    roles = {p: ctx.pivot_features(p)[0] for p in pairs}
    machine = ctx.inst.machine_of
    for first in pairs:
        for second in pairs:
            if first == second:
                continue
            shape = (machine[first[0]] == machine[second[0]], (roles[first], roles[second]))
            if shape not in index.role_shapes:
                continue
            skeleton, positive = ctx.describe(first, second)
            support = index.support.get(skeleton)
            if not support:
                continue
            incidences = len(skeleton.job_chain_couplings) + len(skeleton.shared_roles) + skeleton.same_machine
            positive_support = len(index.positive_support.get((skeleton, positive), ()))
            matched.append((-incidences, -len(support), -positive_support, first, second))
    matched.sort()
    used = set()
    for _, _, _, first, second in matched:
        used.add((first, second))
        yield first, second
    for pair in _generic_pairs(pairs, ctx):
        if pair not in used:
            yield pair


class _BudgetSpent(Exception):
    pass


class _Ledger:
    def __init__(self, inst, block, limit):
        self.inst = inst
        self.block = block
        self.cache = dict(block.initial_probes)
        self.initial = len(self.cache)
        if self.initial > limit or self.cache.get(frozenset()) != block.root:
            raise ValueError("inconsistent common preparation ledger or check cap")
        self.limit = limit
        self.checks = self.initial
        self.replays = 0
        self.closed_singles = set()
        self.first_shaving_check = None
        for index, (path, fp) in enumerate(self.cache.items(), 1):
            self._track_single(path, fp, index)

    def _track_single(self, path, fp, index):
        if len(path) == 1 and fp.infeasible:
            arc, = path
            if arc[::-1] in self.closed_singles and self.first_shaving_check is None:
                self.first_shaving_check = index
            self.closed_singles.add(arc)

    def charge(self):
        if self.checks >= self.limit:
            raise _BudgetSpent
        self.checks += 1

    def replay_charge(self):
        self.charge()
        self.replays += 1

    def probe(self, path):
        if path not in self.cache:
            self.charge()
            self.cache[path] = classical_fixpoint(self.inst, self.block.base_arcs | path, self.block.deadline)
            self._track_single(path, self.cache[path], self.checks)
        return self.cache[path]


def _leaf(path, deadline, fp):
    return LeafRefutation(path, deadline, fp.proven_lb, fp.reason)


def _split(pivot, children):
    left, right = children
    return SplitRefutation(pivot, left, right, min(left.proven_lb, right.proven_lb))


class _PivotSearch:
    """Shares verified corners across candidate pairs; each live side may use a different pivot."""
    def __init__(self, inst, block, ledger):
        self.inst = inst
        self.block = block
        self.ledger = ledger
        self.desc = {}
        self.children = {}
        self.depth_one = set()
        self.withheld = False

    def try_pair(self, first, second):
        if first in self.depth_one:
            return None
        if first not in self.children:
            children = []
            for arc in (first, first[::-1]):
                path = frozenset([arc])
                fp = self.ledger.probe(path)
                if fp.infeasible:
                    children.append(_leaf(path, self.block.deadline, fp))
                else:
                    children.append(None)
                    self.desc[arc] = order_closure(self.inst, self.block.base_arcs | path | frozenset(fp.deduced_arcs))
            if all(children):
                self.depth_one.add(first)
                return None
            self.children[first] = children

        children = self.children[first]
        for i, arc in enumerate((first, first[::-1])):
            if children[i] is not None or not is_unresolved(self.desc[arc], second):
                continue
            leaves = []
            for orient in (second, second[::-1]):
                path = frozenset([arc, orient])
                # Reserve fresh independent replays before the last query that
                # could complete a tree. Other pairs can still use the budget.
                sibling = children[1 - i]
                if leaves and sibling is not None:
                    replays = 7 if isinstance(sibling, SplitRefutation) else 5
                    needed = replays + int(path not in self.ledger.cache)
                    if self.ledger.limit - self.ledger.checks < needed:
                        self.withheld = True
                        break
                corner = self.ledger.probe(path)
                if not corner.infeasible:
                    break
                leaves.append(_leaf(path, self.block.deadline, corner))
            if len(leaves) == 2:
                children[i] = _split(second, leaves)
        if all(children):
            return _split(first, children)
        return None


def run_policy(inst, block, policy, bank=None, max_checks=256, seed=42):
    """Replay a complete certificate inside this arm's cap, then obtain an exact CP decision."""
    guard_unsealed(inst)
    if policy not in POLICY_NAMES or type(max_checks) is not int or not 0 < max_checks <= 256:
        raise ValueError("invalid policy or check cap")
    if block.root.infeasible:
        raise ValueError("expected a live block")
    t0 = process_time()
    ledger = _Ledger(inst, block, max_checks)
    pairs = sorted(set(block.eligible_pairs))
    ctx = StructuralContext(inst, block.root, block.deadline, block.critical_block, block.incumbent.starts)
    index = _BankIndex(bank) if policy == DONOR else None
    if policy == DONOR:
        candidates = _donor_pairs(pairs, ctx, index)
    elif policy == RANDOM:
        candidates = _random_pairs(pairs, seed)
    else:
        candidates = _generic_pairs(pairs, ctx)
    result = dict(policy=policy, hit=False, depth=None, proven_lb=None, hit_check=None,
                  source_matched=False, source_ids=[], positive_source_ids=[],
                  fragments=[], cross_branch=None, proof=None, invalid_bounds=0, cp_status=None,
                  status="eligible_pairs_exhausted", initial_checks=ledger.initial,
                  initial_cpu_s=block.initial_cpu_s, replay_cpu_s=0.0, cp_cpu_s=0.0)
    search = _PivotSearch(inst, block, ledger)
    root_desc = order_closure(inst, block.base_arcs | frozenset(block.root.deduced_arcs))
    if not all(is_unresolved(root_desc, p) for p in pairs):
        raise ValueError("eligible set contains fixed pivots")
    try:
        for first, second in candidates:
            proof = search.try_pair(first, second)
            if proof is None:
                continue
            t = process_time()
            depth, _ = verify_resolution_proof(inst, block.base_arcs, block.deadline, proof,
                                               min_depth=2, on_check=ledger.replay_charge)
            result["replay_cpu_s"] = process_time() - t
            t = process_time()
            decision = solve_under_partial_order(inst, block.base_arcs, block.deadline)
            result["cp_cpu_s"] = process_time() - t
            if decision.status in ("FEASIBLE", "OPTIMAL"):
                raise InvalidBoundError("exact CP-SAT found a schedule below the claimed bound")
            if decision.status != "INFEASIBLE":
                raise RuntimeError(f"CP-SAT did not confirm a proof: {decision.status}")
            fragments, cross_branch = extract_proof_structure(
                inst, proof, block.root, block.deadline, block.critical_block, block.incumbent.starts)
            source_ids, positive_ids = set(), set()
            if index is not None:
                whole, positive = _whole_keys(fragments, cross_branch)
                source_ids = index.whole_proofs.get(whole, set())
                positive_ids = index.whole_positive.get(positive, set())
            data = proof_to_dict(proof)
            result.update(hit=True, depth=depth, proven_lb=data["proven_lb"], hit_check=ledger.checks,
                          fragments=fragments, cross_branch=cross_branch, proof=data, source_ids=sorted(source_ids),
                          source_matched=bool(source_ids), positive_source_ids=sorted(positive_ids),
                          cp_status=decision.status, status="verified")
            break
    except _BudgetSpent:
        result["status"] = "check_cap"
    if not result["hit"]:
        if ledger.checks == ledger.limit:
            result["status"] = "check_cap"
        elif search.withheld:
            result["status"] = "insufficient_remaining_checks_for_replay"
    result.update(checks=ledger.checks, replay_checks=ledger.replays,
                  search_checks=ledger.checks-ledger.replays-ledger.initial,
                  depth_one_roots=len(search.depth_one), first_shaving_check=ledger.first_shaving_check,
                  eligible_pairs=len(pairs),
                  cpu_s=block.initial_cpu_s + (process_time()-t0))
    return result
