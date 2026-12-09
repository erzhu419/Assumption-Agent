"""Independent replay of binary machine-order proofs and their structural features."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from itertools import product
from math import inf

from .instances import guard_unsealed
from .propagator import classical_fixpoint


class InvalidBoundError(ValueError):
    pass


@dataclass(frozen=True)
class LeafRefutation:
    added_arcs: frozenset
    deadline: int
    proven_lb: int | float
    reason: str

    def __post_init__(self):
        object.__setattr__(self, "added_arcs", frozenset(tuple(a) for a in self.added_arcs))


@dataclass(frozen=True)
class SplitRefutation:
    pivot: tuple
    left_child: ResolutionNode
    right_child: ResolutionNode
    proven_lb: int | float

    def __post_init__(self):
        object.__setattr__(self, "pivot", tuple(self.pivot))


ResolutionNode = LeafRefutation | SplitRefutation


def _bound_value(value):
    if type(value) is int or (type(value) is float and value == inf):
        return value
    raise InvalidBoundError("invalid lower bound")


def _valid_pair(inst, arc):
    return (isinstance(arc, (list, tuple)) and len(arc) == 2
            and all(type(i) is int and 0 <= i < len(inst.ops) for i in arc)
            and arc[0] != arc[1] and inst.machine_of[arc[0]] == inst.machine_of[arc[1]])


def order_closure(inst, arcs):
    """Descendant bit sets. The caller has a live acyclic fixpoint."""
    guard_unsealed(inst)
    n = len(inst.ops)
    succ = [set() for _ in range(n)]
    for job in inst.job_ops:
        for u, v in zip(job, job[1:]):
            succ[u].add(v)
    for u, v in arcs:
        succ[u].add(v)
    degrees = [0] * n
    for targets in succ:
        for v in targets:
            degrees[v] += 1
    topo = [u for u in range(n) if not degrees[u]]
    for u in topo:
        for v in succ[u]:
            degrees[v] -= 1
            if degrees[v] == 0:
                topo.append(v)
    if len(topo) != n:
        raise InvalidBoundError("claimed live guard contains a cycle")
    desc = [0] * n
    for u in reversed(topo):
        for v in succ[u]:
            desc[u] |= (1 << v) | desc[v]
    return desc


def is_unresolved(desc, pivot):
    u, v = pivot
    return not ((desc[u] >> v) & 1 or (desc[v] >> u) & 1)


def verify_resolution_proof(inst, base_arcs, deadline, proof, *, min_depth=0, on_check=None):
    """Replay every node from the guard; return (exact depth, exact verified bound).

    The optional hook counts a call immediately before it runs. A caller cannot
    substitute a cached or fabricated propagation result through this interface.
    """
    guard_unsealed(inst)
    try:
        base = tuple(base_arcs)
        if type(deadline) is not int or not all(_valid_pair(inst, a) for a in base):
            raise InvalidBoundError("invalid guard")
        base = frozenset(tuple(a) for a in base)
    except TypeError as exc:
        raise InvalidBoundError("invalid guard") from exc

    def replay(node, path):
        if not isinstance(node, (LeafRefutation, SplitRefutation)):
            raise InvalidBoundError("unrecognized proof node")
        bound = _bound_value(node.proven_lb)
        if bound <= deadline:
            raise InvalidBoundError("claimed bound does not refute the deadline")
        if on_check is not None:
            on_check()
        fp = classical_fixpoint(inst, base | path, deadline)
        if isinstance(node, LeafRefutation):
            if (type(node.deadline) is not int or node.deadline != deadline
                    or not all(_valid_pair(inst, a) for a in node.added_arcs)
                    or node.added_arcs != path or not fp.infeasible
                    or node.reason != fp.reason or bound != fp.proven_lb):
                raise InvalidBoundError("leaf replay mismatch")
            return 0, bound

        if fp.infeasible:
            raise InvalidBoundError("split reached after classical refutation")
        if not _valid_pair(inst, node.pivot):
            raise InvalidBoundError("invalid resolution pivot")
        desc = order_closure(inst, base | path | frozenset(fp.deduced_arcs))
        if not is_unresolved(desc, node.pivot):
            raise InvalidBoundError("pivot already ordered by guard or propagation")
        ld, lb = replay(node.left_child, path | {node.pivot})
        rd, rb = replay(node.right_child, path | {node.pivot[::-1]})
        if bound != min(lb, rb):
            raise InvalidBoundError("split lower bound disagrees with children")
        return 1 + max(ld, rd), bound

    depth, bound = replay(proof, frozenset())
    if depth < min_depth:
        raise InvalidBoundError("proof below required resolution depth")
    return depth, bound


def proof_to_dict(proof):
    bound = "inf" if proof.proven_lb == inf else proof.proven_lb
    if isinstance(proof, LeafRefutation):
        return dict(added_arcs=[list(a) for a in sorted(proof.added_arcs)], deadline=proof.deadline,
                    proven_lb=bound, reason=proof.reason)
    return dict(pivot=list(proof.pivot), proven_lb=bound, left=proof_to_dict(proof.left_child),
                right=proof_to_dict(proof.right_child))


def proof_from_dict(data):
    try:
        lb = inf if data["proven_lb"] == "inf" else _bound_value(data["proven_lb"])
        if "pivot" in data:
            return SplitRefutation(data["pivot"], proof_from_dict(data["left"]),
                                   proof_from_dict(data["right"]), lb)
        return LeafRefutation(data["added_arcs"], data["deadline"], lb, data["reason"])
    except (KeyError, TypeError, RecursionError) as exc:
        raise InvalidBoundError("malformed serialized proof") from exc


@dataclass(frozen=True, order=True)
class ProofSkeleton:
    same_machine: bool
    shared_op: bool
    shared_roles: tuple
    job_chain_couplings: tuple
    coupling_roles: tuple
    both_in_critical_block: bool
    block_roles: tuple
    tightness_bucket: tuple

    @property
    def skeleton_id(self):
        encoded = json.dumps(self.as_record(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("ascii")).hexdigest()

    def as_record(self):
        """JSON-native primitives for reproducible in-memory and on-disk matching."""
        def normalize(x):
            return [normalize(v) for v in x] if isinstance(x, tuple) else x
        return {k: normalize(v) for k, v in asdict(self).items()}


class StructuralContext:
    """Precompute per-pivot features once for a stabilized block."""

    def __init__(self, inst, root, deadline, critical_block, starts):
        guard_unsealed(inst)
        self.inst = inst
        self.root = root
        self.deadline = deadline
        self.critical = frozenset(critical_block)
        self.block_machines = {inst.machine_of[u] for u in self.critical}
        self.near = {u for v in self.critical for u in inst.job_ops[inst.job_of[v]]
                     if abs(inst.step_of[u] - inst.step_of[v]) == 1}
        self.starts = starts
        self.features = {}

    def tightness(self, pivot):
        a, b = pivot
        return self.root.heads[a] + self.inst.dur[a] + self.inst.dur[b] + self.root.tails[b]

    def pivot_features(self, pivot):
        if pivot in self.features:
            return self.features[pivot]
        if all(u in self.critical for u in pivot):
            role = "inside"
        elif self.critical.intersection(pivot):
            role = "touches_block"
        elif self.inst.machine_of[pivot[0]] in self.block_machines:
            role = "same_machine"
        elif self.near.intersection(pivot):
            role = "adjacent_job_step"
        else:
            role = "outside"
        # Four intervals [0,.75), [.75,.90), [.90,1), [1,infinity).
        def bucket(p):
            t = 100 * self.tightness(p)
            return sum(t >= threshold * self.deadline for threshold in (75, 90, 100))
        oriented = (pivot, pivot[::-1])
        buckets = tuple(bucket(p) for p in oriented)
        positive = tuple(int(self.starts[p[0]] < self.starts[p[1]]) for p in oriented)
        self.features[pivot] = role, buckets, positive
        return self.features[pivot]

    def describe(self, first, second):
        """Minimize role-labelled structure over independent endpoint swaps.

        The incumbent ordering breaks ties *only* among automorphisms of the
        canonical structure. Instance IDs never appear in the representation.
        """
        inst = self.inst
        role1, b1, pos1 = self.pivot_features(first)
        role2, b2, pos2 = self.pivot_features(second)
        shared = [(i, j) for i, x in enumerate(first) for j, y in enumerate(second) if x == y]
        links = []
        for i, x in enumerate(first):
            for j, y in enumerate(second):
                delta = inst.step_of[y] - inst.step_of[x]
                if inst.job_of[x] == inst.job_of[y] and 0 < abs(delta) <= 3:
                    links.append((i, j, 1 if delta > 0 else -1, abs(delta)))
        couplings = tuple(sorted((d, n) for _, _, d, n in links))
        def encoding(flips):
            a, b = flips
            return (tuple(sorted((i ^ a, j ^ b) for i, j in shared)),
                    tuple(sorted((i ^ a, j ^ b, d, n) for i, j, d, n in links)),
                    ((b1[a], b1[1-a]), (b2[b], b2[1-b])),
                    (pos1[a], pos2[b]))
        shared_roles, coupling_roles, buckets, order = min(map(encoding, product(range(2), repeat=2)))
        skeleton = ProofSkeleton(inst.machine_of[first[0]] == inst.machine_of[second[0]],
                                 bool(shared), shared_roles, couplings, coupling_roles,
                                 role1 == role2 == "inside", (role1, role2), buckets)
        return skeleton, order


def extract_proof_structure(inst, proof, root_fixpoint, deadline, critical_block, starts):
    """Describe the root-to-child fragments and the relation between child pivots."""
    guard_unsealed(inst)
    if not isinstance(proof, SplitRefutation) or root_fixpoint.infeasible:
        raise InvalidBoundError("a live root split is required")
    ctx = StructuralContext(inst, root_fixpoint, deadline, critical_block, starts)
    out = []
    for arc, child in ((proof.pivot, proof.left_child), (proof.pivot[::-1], proof.right_child)):
        if isinstance(child, SplitRefutation):
            skeleton, order = ctx.describe(proof.pivot, child.pivot)
            out.append(dict(skeleton=skeleton.as_record(), skeleton_id=skeleton.skeleton_id,
                            positive_order=list(order),
                            root_follows_incumbent=bool(starts[arc[0]] < starts[arc[1]])))
    if not out:
        raise InvalidBoundError("no second pivot in proof")
    cross_branch = None
    if len(out) == 2:
        left, right = proof.left_child.pivot, proof.right_child.pivot
        # Label the branches by the incumbent so reversing the root exchanges
        # tree positions without changing the directed job-chain relation.
        first, second = (left, right) if out[0]["root_follows_incumbent"] else (right, left)
        relation, order = ctx.describe(first, second)
        cross_branch = dict(same_second_pivot=(left == right),
                            skeleton=relation.as_record(), positive_order=list(order))
    return out, cross_branch


def extract_fragments(inst, proof, root_fixpoint, deadline, critical_block, starts):
    """Extract one fragment per live child of an independently verified proof."""
    fragments, _ = extract_proof_structure(inst, proof, root_fixpoint, deadline, critical_block, starts)
    return fragments
