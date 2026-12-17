"""Signed, anchor-relative renewal of versioned decision certificates.

The caller supplies verified derivatives, error budgets and Lipschitz bounds on
the whole connecting envelope. A displacement already includes the nominal
shift and the joint uncertainty. Only a full rebuild changes the anchor.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from fractions import Fraction
from functools import cached_property
from graphlib import TopologicalSorter
from itertools import chain, product
from threading import RLock
from time import perf_counter_ns

import numpy as np

Scalar = int | np.integer | Decimal | Fraction | float | np.floating


def _fraction(value: Scalar) -> Fraction:
    """Convert a finite input without first narrowing it to a Python float."""
    if isinstance(value, Fraction):
        # Fraction can retain NumPy integers that overflow during later arithmetic.
        return Fraction(int(value.numerator), int(value.denominator))
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value))
    try:
        # Includes Decimal and NumPy's extended-precision binary floats.
        num, den = value.as_integer_ratio()
        return Fraction(int(num), int(den))
    except (AttributeError, OverflowError, ValueError) as exc:
        raise ValueError("expected a finite real scalar") from exc


def _coordinates(values, ndim=1):
    # Object dtype prevents NumPy promotion of mixed integer/float sequences.
    a = np.asarray(values, dtype=object)
    if a.ndim != ndim or not a.size:
        raise ValueError(f"expected a nonempty finite {ndim}D array")
    if ndim == 1:
        return tuple(map(_fraction, a))
    return tuple(tuple(map(_fraction, row)) for row in a)


class _SnapshotArray:
    """Keep only immutable exact coordinates. Expose detached NumPy copies."""

    def __init__(self, ndim=1):
        self.ndim = ndim

    def __set_name__(self, owner, name):
        self.storage = "_" + name

    def __set__(self, instance, values):
        object.__setattr__(instance, self.storage, _coordinates(values, self.ndim))

    def __get__(self, instance, owner=None):
        if instance is None:
            raise AttributeError  # Required dataclass field, no default value.
        values = getattr(instance, self.storage)
        flat = values if self.ndim == 1 else chain.from_iterable(values)
        # dataclasses.replace also reads this attribute. Its result must
        # round-trip exactly, including when binary64 cannot store an entry.
        dtype = np.float64 if all(x == _float(x) for x in flat) else object
        result = np.array(values, dtype=dtype, order="C", copy=True)
        result.setflags(write=False)
        return result


def _nonnegative(value):
    value = _fraction(value)
    if value < 0:
        raise ValueError("expected a finite nonnegative bound")
    return value


@dataclass(frozen=True, order=True)
class PremiseRef:
    kind: str
    key: str
    version: int

    def __post_init__(self):
        if self.kind not in {
            "concept",
            "law",
            "guard",
            "decoder",
            "policy",
            "channel_evidence",
            "discrepancy_bound",
        }:
            raise ValueError("unknown premise kind")
        if not self.key or type(self.version) is not int or self.version < 0:
            raise ValueError("expected a premise key and nonnegative integer version")


@dataclass(frozen=True)
class ObligationSpec:
    obligation_id: str
    L0: Scalar
    grad: np.ndarray = _SnapshotArray()
    hessian_bound: Scalar
    lipschitz_bound: Scalar
    e_num: Scalar = 0.0
    e_disc: Scalar = 0.0
    e_bridge: Scalar = 0.0

    def __post_init__(self):
        object.__setattr__(self, "L0", _fraction(self.L0))
        for name in ("hessian_bound", "lipschitz_bound", "e_num", "e_disc", "e_bridge"):
            object.__setattr__(self, name, _nonnegative(getattr(self, name)))
        if not self.lipschitz_bound:
            raise ValueError("need a positive Lipschitz bound")

    @cached_property
    def errors(self):
        return self.e_num + self.e_disc + self.e_bridge

    @cached_property
    def threshold(self):
        return (self.L0 - self.errors) / self.lipschitz_bound


@dataclass(frozen=True)
class DecisionCertificate:
    decision_id: str
    group_id: str
    action: str
    fallback_action: str
    dep: tuple[PremiseRef, ...]
    negative_guards: tuple[PremiseRef, ...]
    anchor_theta: np.ndarray = _SnapshotArray()
    obligations: tuple[ObligationSpec, ...]
    structural_hash: str
    eligible: bool = True

    def __post_init__(self):
        for name in ("dep", "negative_guards", "obligations"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not all(isinstance(p, PremiseRef) for p in self.dep + self.negative_guards):
            raise ValueError("dependencies must be versioned premises")
        if any(ref.kind != "guard" for ref in self.negative_guards):
            raise ValueError("negative guards must be guard references")
        if not self.obligations or any(
            len(ob._grad) != len(self._anchor_theta) for ob in self.obligations
        ):
            raise ValueError("each decision needs obligations in the anchor coordinates")


# Use exact input ratios for dot products and squared distances.
# In particular a square outside binary64 range can have a finite contribution
# after multiplication by M. Round irrational roots upward before cancellation.
def _dot(x, y):
    return sum((a * b for a, b in zip(x, y, strict=True)), Fraction())


def _sqrt_upper(q):
    if not q:
        return Fraction()
    n, d = q.numerator, q.denominator
    a, b = math.isqrt(n), math.isqrt(d)
    if a * a == n and b * b == d:
        return Fraction(a, b)
    bits = max(0, 112 + (d.bit_length() - n.bit_length()) // 2)
    n <<= 2 * bits
    root = math.isqrt(n // d)
    return Fraction(root + (root * root * d < n), 1 << bits)


def _float(q):
    try:
        return float(q)
    except OverflowError:
        return math.inf if q > 0 else -math.inf


class DisplacementSet:
    """Support takes a direction, so the signed debit calls it with -grad."""

    @property
    def dimension(self):
        return len(self._center)

    def _support(self, direction):
        raise NotImplementedError

    @cached_property
    def _radius_squared(self):
        raise NotImplementedError

    def support(self, direction) -> float:
        return _float(self._support(_coordinates(direction)))

    def max_norm_squared(self) -> float:
        return _float(self._radius_squared)

    def max_norm(self) -> float:
        return _float(_sqrt_upper(self._radius_squared))


@dataclass(frozen=True)
class BoxSet(DisplacementSet):
    center: np.ndarray = _SnapshotArray()
    half_widths: np.ndarray = _SnapshotArray()

    def __post_init__(self):
        if len(self._center) != len(self._half_widths) or min(self._half_widths) < 0:
            raise ValueError("need one nonnegative half-width per dimension")

    @cached_property
    def _coordinates(self):
        return tuple(zip(self._center, self._half_widths))

    def _support(self, direction):
        return sum(
            x * c + abs(x) * r for x, (c, r) in zip(direction, self._coordinates, strict=True)
        )

    @cached_property
    def _radius_squared(self):
        return sum((abs(c) + r) ** 2 for c, r in self._coordinates)


@dataclass(frozen=True)
class PolytopeSet(DisplacementSet):
    vertices: np.ndarray = _SnapshotArray(2)

    @property
    def dimension(self):
        return len(self._vertices[0])

    def _support(self, direction):
        return max(_dot(direction, v) for v in self._vertices)

    @cached_property
    def _radius_squared(self):
        return max(_dot(v, v) for v in self._vertices)


def _ellipse_radius_squared(c, rows):
    """Solve the 2D trust-region dual, including singular and hard cases.

    For B = AA^T, minimize t(1 + c^T z), z = (tI-B)^-1 c, above
    lambda_max(B). Its derivative is 1 - z^T B z. Every feasible dual
    iterate bounds the primal even when the minimizer is at the pole.
    """
    x, y = c
    a, b, d = _dot(rows[0], rows[0]), _dot(*rows), _dot(rows[1], rows[1])
    if not a + d:
        return _dot(c, c)
    if not x and not y:
        return (a + d + _sqrt_upper((a - d) ** 2 + 4 * b * b)) / 2
    # The initial upper endpoint also bounds the objective by Cauchy-Schwarz.
    lo, hi = Fraction(), 2 * (a + d + _dot(c, c))
    bound = hi
    for _ in range(72):
        t = (lo + hi) / 2
        det = (t - a) * (t - d) - b * b
        if t <= a or det <= 0:
            lo = t
            continue
        u, v = ((t - d) * x + b * y) / det, ((t - a) * y + b * x) / det
        if a * u * u + 2 * b * u * v + d * v * v > 1:
            lo = t
        else:
            hi = t
            bound = min(bound, t * (1 + x * u + y * v))
    return bound


def _spectral_upper(rows):
    """Certify a scaled SVD estimate against the smaller exact Gram matrix."""
    scale = max(abs(x) for row in rows for x in row)
    if not scale:
        return Fraction()
    if len(rows) > len(rows[0]):
        rows = tuple(zip(*rows))
    gram = [[_dot(x, y) for y in rows] for x in rows]
    if all(not v for i, row in enumerate(gram) for j, v in enumerate(row) if i != j):
        return _sqrt_upper(max(row[i] for i, row in enumerate(gram)))

    def certifies(sigma):
        # Positive leading pivots prove sigma² I - Gram is positive definite.
        # A rounded-down singular value can never pass this check.
        shifted = [[-v for v in row] for row in gram]
        for i, row in enumerate(shifted):
            pivot = row[i] + sigma * sigma
            if pivot <= 0:
                return False
            for j in range(i + 1, len(rows)):
                factor = shifted[j][i] / pivot
                for k in range(i + 1, len(rows)):
                    shifted[j][k] -= factor * row[k]
        return True

    # Binary64 only seeds the search. Acceptance uses the exact Gram matrix.
    normalized = np.array([[float(x / scale) for x in row] for row in rows])
    estimate = scale * _fraction(np.linalg.norm(normalized, ord=2))
    step = estimate / 2**50
    while not certifies(estimate):
        estimate += step
        step *= 2
    return estimate


@dataclass(frozen=True)
class EllipsoidSet(DisplacementSet):
    center: np.ndarray = _SnapshotArray()
    shape_matrix: np.ndarray = _SnapshotArray(2)

    def __post_init__(self):
        if len(self._center) != len(self._shape_matrix):
            raise ValueError("shape matrix must map into the center's subspace")

    def _support(self, direction):
        projection = tuple(_dot(direction, col) for col in zip(*self._shape_matrix))
        linear = _dot(direction, self._center)
        squared = _dot(projection, projection)
        radius = _sqrt_upper(squared)
        if linear < 0 and radius:
            # Rationalize nearly cancelling terms, using the appropriate
            # side of the root enclosure for the sign of the numerator.
            residual = squared - linear**2
            denominator = (squared / radius if residual > 0 else radius) - linear
            return residual / denominator
        return linear + radius

    @cached_property
    def _radius_squared(self):
        c = self._center
        if len(c) == 1:
            row = self._shape_matrix[0]
            return (abs(c[0]) + _sqrt_upper(_dot(row, row))) ** 2
        if len(c) == 2:
            return _ellipse_radius_squared(c, self._shape_matrix)
        # Triangle bound with a scaled spectral norm for larger subspaces.
        return (_sqrt_upper(_dot(c, c)) + _spectral_upper(self._shape_matrix)) ** 2


@dataclass(frozen=True)
class ObligationRenewalResult:
    renewed: bool
    reason: str
    debit: Fraction | float
    remaining_slack: Fraction | float


def evaluate_obligation_renewal(
    ob: ObligationSpec, D: DisplacementSet, bridge_valid: bool, extra_bridge_error: Scalar = 0.0
) -> ObligationRenewalResult:
    if not bridge_valid:
        return ObligationRenewalResult(False, "MISSING_STRUCTURAL_BRIDGE", math.inf, -math.inf)
    debit = D._support(tuple(-x for x in ob._grad)) + ob.errors + _nonnegative(extra_bridge_error)
    if ob.hessian_bound:
        debit += ob.hessian_bound * D._radius_squared / 2
    slack = ob.L0 - debit
    renewed = slack > 0
    return ObligationRenewalResult(
        renewed, "RENEWED" if renewed else "INSUFFICIENT_MARGIN", debit, slack
    )


Rebuild = Callable[[DecisionCertificate], DecisionCertificate | None]
Domain = DisplacementSet | Mapping[tuple[Scalar, ...], DisplacementSet]
Bridge = bool | tuple[bool, Scalar]


@dataclass(frozen=True)
class GroupProof:
    members: frozenset[str]
    anchor: tuple[Fraction, ...] | None
    group_threshold: Fraction
    clean: bool

    def __post_init__(self):
        if self.anchor is not None:
            object.__setattr__(self, "anchor", tuple(map(_fraction, self.anchor)))
        object.__setattr__(self, "group_threshold", _fraction(self.group_threshold))

    @classmethod
    def summarize(cls, members, certificates):
        rows = [certificates[k] for k in members]
        anchors = {c._anchor_theta for c in rows}
        threshold = min(ob.threshold for c in rows for ob in c.obligations)
        return cls(
            members,
            anchors.pop() if len(anchors) == 1 else None,
            threshold,
            all(c.eligible for c in rows),
        )

    def proves(self, D):
        return (
            self.clean
            and self.anchor is not None
            and D is not None
            and len(self.anchor) == D.dimension
            and self.group_threshold > 0
            and D._radius_squared < self.group_threshold**2
        )


@dataclass
class _Impact:
    # Posting lists belong to the index. A revision only takes references to
    # them. Expanding a successful group into decision IDs is optional.
    postings: list[tuple[int, Counter]] = field(default_factory=list)
    guards: list[Counter] = field(default_factory=list)
    structural: list[Counter] = field(default_factory=list)

    def __contains__(self, key):
        return any(key in ids for _, ids in self.postings)

    def ids(self):
        if len(self.postings) == 1:
            return self.postings[0][1].keys()
        return dict.fromkeys(k for _, ids in self.postings for k in ids).keys()


@dataclass(frozen=True)
class RevisionResult:
    """ID sets expand only on inspection, outside the constant-time proof."""

    _affected: dict[str, _Impact] = field(repr=False)
    group_hits: frozenset[str]
    checked: frozenset[str]
    rebuilt: frozenset[str]
    abstained: frozenset[str]
    pending: bool = False
    check_ns: int = field(default=0, compare=False)

    @property
    def groups_affected(self):
        return len(self._affected)

    @cached_property
    def affected(self):
        return frozenset(k for impact in self._affected.values() for k in impact.ids())

    @cached_property
    def renewed(self):
        return frozenset() if self.pending else self.affected - self.rebuilt - self.abstained

    @cached_property
    def slot_counts(self):
        result = Counter()
        for impact in self._affected.values():
            for weight, posting in impact.postings:
                for k, slots in posting.items():
                    result[k] += weight * slots
        return dict(result)


class _DependencyIndex:
    """Edges point from premise to consumer. Each edge occurrence is a slot."""

    def __init__(self, edges, flat):
        self.edges = {p: tuple(children) for p, children in edges.items()}
        graph = TopologicalSorter()
        for p, children in self.edges.items():
            graph.add(p)
            for child in children:
                graph.add(child, p)
        self.order = tuple(graph.static_order())
        self.rank = {p: i for i, p in enumerate(self.order)}
        self.flat = flat
        self.ancestors = {}
        if flat:
            # Materialize the transitive inverted table once for the clone.
            self.ancestors = {p: Counter([p]) for p in self.order}
            for p in self.order:
                for child in self.edges.get(p, ()):
                    self.ancestors[child].update(self.ancestors[p])

    def build(self, certificates):
        self.active = defaultdict(lambda: defaultdict(Counter))
        self.negative = defaultdict(lambda: defaultdict(Counter))
        self.structures = defaultdict(lambda: defaultdict(Counter))
        self.groups = defaultdict(Counter)
        for k, c in certificates.items():
            g = c.group_id
            self.groups[g][k] = self.structures[c.structural_hash][g][k] = 1
            for refs, index in ((c.dep, self.active), (c.negative_guards, self.negative)):
                for p in refs:
                    for source, count in self.ancestors.get(p, {p: 1}).items():
                        index[source][g][k] += count

    def affected(self, roots, structural_changes, group_events, certificates):
        counts = Counter(roots)
        if not self.flat:
            # Traverse just the reachable DAG, then combine all incoming
            # path counts before propagating a node's invocation slots.
            reached = set()
            stack = list(roots)
            while stack:
                p = stack.pop()
                if p in self.edges and p not in reached:
                    reached.add(p)
                    stack.extend(self.edges[p])
            for p in sorted(reached, key=self.rank.__getitem__):
                for child in self.edges[p]:
                    counts[child] += counts[p]
        result = defaultdict(_Impact)
        for p, weight in counts.items():
            for g, ids in self.active.get(p, {}).items():
                result[g].postings.append((weight, ids))
            for g, ids in self.negative.get(p, {}).items():
                result[g].postings.append((weight, ids))
                result[g].guards.append(ids)
        for change in structural_changes:
            targets = dict(self.structures.get(change, {}))
            if change in certificates:
                g = certificates[change].group_id
                targets[g] = targets.get(g, Counter()) | Counter([change])
            if change in self.groups:
                targets[change] = self.groups[change]
            for g, ids in targets.items():
                result[g].postings.append((1, ids))
                result[g].structural.append(ids)
        for g in group_events:
            if g in self.groups:
                result[g].postings.append((1, self.groups[g]))
        return dict(result)


def _bridge(status):
    valid, error = status if isinstance(status, tuple) else (status, 0.0)
    if type(valid) is not bool:
        raise ValueError("bridge status must be a boolean or (boolean, error)")
    return valid, _nonnegative(error)


def _domain(domains, anchor):
    if isinstance(domains, Mapping):
        return domains.get(anchor)
    return domains if anchor is not None else None


def _normalize_anchors(domains):
    if not isinstance(domains, Mapping):
        return domains
    # An extended-precision NumPy scalar may hash like a rounded float and
    # compare unequal to its exact Fraction. Normalize lookup keys once.
    normalized = {_coordinates(anchor): D for anchor, D in domains.items()}
    return normalized if len(normalized) == len(domains) else None


class _Controller:
    """Serialized writers, concurrent readers and a pre-publication revocation barrier.

    Superseding an exact live reference advances its version by one. Edges and
    repeated invocation slots retain their identity. Read access materializes
    current versions without rewriting all leaves on a group hit.

    A rebuild receives the revoked certificate and returns a fully verified
    replacement with the same decision and group IDs, or None to abstain.
    """

    _flat = False
    _lazy = False
    _coarse = False

    def __init__(
        self,
        certificates: Sequence[DecisionCertificate],
        edges: Mapping[PremiseRef, Sequence[PremiseRef]] | None = None,
        *,
        group_proofs: bool = True,
    ):
        self._state = RLock()
        self._writer = RLock()
        self._blocked = {}
        self._pending = {}
        self._certs = {c.decision_id: c for c in certificates}
        if len(self._certs) != len(certificates):
            raise ValueError("duplicate decision ID")
        self._index = _DependencyIndex(edges or {}, self._flat)
        self._index.build(self._certs)
        self._versions = {}
        self._sources = defaultdict(set)
        for p in (*self._index.order, *self._index.active, *self._index.negative):
            self._register(p)
        self._proofs = {}
        self._group_proofs = group_proofs and not (self._lazy or self._coarse)
        for g in self._index.groups:
            self._summarize(g)

    def _register(self, p):
        if p not in self._versions:
            self._versions[p] = p
            self._sources[p].add(p)

    def _summarize(self, g):
        if not (self._lazy or self._coarse):
            self._proofs[g] = GroupProof.summarize(frozenset(self._index.groups[g]), self._certs)

    def group_proof(self, group_id: str) -> GroupProof:
        with self._state:
            proof = self._proofs[group_id]
            return replace(proof, clean=False) if group_id in self._blocked else proof

    def certificate(self, decision_id: str) -> DecisionCertificate:
        """Return a point-in-time immutable snapshot without triggering lazy work."""
        with self._state:
            c = self._certs[decision_id]
            revoked = decision_id in self._pending or decision_id in self._blocked.get(
                c.group_id, ()
            )
            deps = tuple(self._versions[p] for p in c.dep)
            guards = tuple(self._versions[p] for p in c.negative_guards)
            if not revoked and deps == c.dep and guards == c.negative_guards:
                return c
            return replace(c, dep=deps, negative_guards=guards, eligible=c.eligible and not revoked)

    def read(self, decision_id: str) -> str:
        c = self.certificate(decision_id)
        return c.action if c.eligible else c.fallback_action

    def _advance(self, superseded):
        # Gather sources first so consecutive version numbers in a single
        # transaction cannot advance the same slot twice.
        changes = [(p, self._sources.pop(p, ())) for p in set(superseded)]
        for p, sources in changes:
            if sources:
                new = replace(p, version=p.version + 1)
                self._sources[new].update(sources)
                for source in sources:
                    self._versions[source] = new

    def _canonical_refs(self, refs, previous):
        # Distinct DAG nodes can reach the same visible version. Preserve a
        # surviving slot's original edges even across a full recomputation.
        result = []
        for i, p in enumerate(refs):
            sources = self._sources.get(p, ())
            if len(sources) > 1:
                if i < len(previous) and previous[i] in sources:
                    result.append(previous[i])
                    continue
                raise ValueError("ambiguous version on a new dependency slot")
            if not sources:
                if p in self._versions:
                    raise ValueError("rebuild returned a superseded dependency")
                self._register(p)
            result.append(next(iter(self._sources[p])))
        return tuple(result)

    def _publish(self, replacements):
        if not replacements:
            return
        changed_groups = set()
        canonical = {}
        for k, new in replacements.items():
            old = self._certs[k]
            if new is None or not new.eligible:
                new = replace(self.certificate(k), eligible=False)
            # A requested visible ref can equal the old internal key while
            # denoting a different slot after a simultaneous version advance.
            canonical[k] = replace(
                new,
                dep=self._canonical_refs(new.dep, old.dep),
                negative_guards=self._canonical_refs(new.negative_guards, old.negative_guards),
            )
            changed_groups.add(old.group_id)
        self._certs.update(canonical)
        self._index.build(self._certs)
        for g in changed_groups:
            self._summarize(g)

    def _rebuild(self, k, fn):
        old = self.certificate(k)
        new = fn(old) if fn is not None else None
        if new is not None and (new.decision_id != k or new.group_id != old.group_id):
            raise ValueError("rebuild changed the decision or group ID")
        return new

    def commit_revision(
        self,
        superseded: Sequence[PremiseRef],
        activated_negative_guards: Sequence[PremiseRef],
        structural_changes: set[str],
        displacement_by_group: Mapping[str, Domain],
        bridge_status_by_group: Mapping[str, Bridge],
        rebuild_fn: Rebuild | None,
    ) -> RevisionResult:
        """Commit a revision. Structural edits can name groups, hashes or decisions.

        With no premise or structural events, displacement keys name the revised
        groups. Otherwise they supply context only. For split anchors supply
        {group: {tuple(anchor_theta): D}}. Missing or ambiguous D fails closed.
        A structural edit needs an explicit true bridge. An optional error in
        (True, error) is charged in addition to the stored anchor budgets.
        """
        with self._writer:
            with self._state:
                if self._blocked:
                    raise RuntimeError("nested revision")
                statuses = {g: _bridge(b) for g, b in bridge_status_by_group.items()}
                events = set(superseded) | set(activated_negative_guards)
                roots = {s for p in events for s in self._sources.get(p, ())}
                group_events = {g for g, (ok, _) in statuses.items() if not ok}
                if not events and not structural_changes:
                    group_events.update(displacement_by_group)
                impacts = self._index.affected(roots, structural_changes, group_events, self._certs)
                self._blocked = impacts
                self._advance(superseded)
                if self._lazy:
                    for impact in impacts.values():
                        self._pending.update(dict.fromkeys(impact.ids(), rebuild_fn))
                    self._blocked = {}
                    return RevisionResult(
                        impacts, frozenset(), frozenset(), frozenset(), frozenset(), True
                    )

            # Callback reads, including from other threads, now see every
            # affected decision revoked until all results publish together.
            try:
                result, changes = self._resolve(
                    impacts, displacement_by_group, statuses, rebuild_fn
                )
                with self._state:
                    self._publish(changes)
                    self._blocked = {}
                return result
            except BaseException:
                with self._state:
                    self._publish({k: None for impact in impacts.values() for k in impact.ids()})
                    self._blocked = {}
                raise

    def _resolve(self, impacts, domains, statuses, rebuild_fn):
        hits, checked, rebuilt, abstained = set(), set(), set(), set()
        failed = []
        check_ns = 0
        changes = {}
        for g, impact in impacts.items():
            proof = self._proofs.get(g)
            valid, extra = statuses.get(g, (True, 0.0))
            envelope = _normalize_anchors(domains.get(g))
            if (
                self._group_proofs
                and proof
                and not impact.guards
                and not impact.structural
                and valid
                and not extra
                and proof.proves(_domain(envelope, proof.anchor))
            ):
                hits.add(g)
                continue

            for k in impact.ids():
                c = self._certs[k]
                structural = any(k in ids for ids in impact.structural)
                guarded = any(k in ids for ids in impact.guards)
                if (
                    not self._coarse
                    and c.eligible
                    and not guarded
                    and valid
                    and (not structural or g in statuses)
                ):
                    anchor = c._anchor_theta
                    if proof and proof.anchor is None and not isinstance(envelope, Mapping):
                        D = None
                    else:
                        D = _domain(envelope, anchor)
                    if D is not None and D.dimension == len(anchor):
                        checked.add(k)
                        start = perf_counter_ns()
                        passed = all(
                            evaluate_obligation_renewal(ob, D, True, extra).renewed
                            for ob in c.obligations
                        )
                        check_ns += perf_counter_ns() - start
                        if passed:
                            if extra:
                                # Carry a new bridge debit forward to the next
                                # revision, without moving the verified anchor.
                                changes[k] = replace(
                                    self.certificate(k),
                                    eligible=True,
                                    obligations=tuple(
                                        replace(ob, e_bridge=ob.e_bridge + extra)
                                        for ob in c.obligations
                                    ),
                                )
                            continue
                failed.append(k)
        # Equal callback order matters even with a limited rebuild budget.
        for k in sorted(failed):
            new = changes[k] = self._rebuild(k, rebuild_fn)
            (rebuilt if new is not None and new.eligible else abstained).add(k)
        return (
            RevisionResult(
                impacts,
                frozenset(hits),
                frozenset(checked),
                frozenset(rebuilt),
                frozenset(abstained),
                check_ns=check_ns,
            ),
            changes,
        )


class LiveDepBlanket(_Controller):
    """Propagate versioned changes topologically through the live DAG."""


class MatchedIndexedClone(_Controller):
    """Flat source-to-decision postings with identical proof and routing rules."""

    _flat = True


class CoarseFullRebuildController(_Controller):
    """Perform a full verification for every affected key."""

    _coarse = True


class LazyOnDemandController(_Controller):
    """Defer work to the latest invalidation's callback on first demand.

    The callback must verify against current state at read time, including
    changes to newly routed premises since invalidation.
    """

    _lazy = True

    def read(self, decision_id: str) -> str:
        with self._state:
            if self._blocked or decision_id not in self._pending:
                return super().read(decision_id)
        with self._writer:
            with self._state:
                if decision_id not in self._pending or self._blocked:
                    return super().read(decision_id)
                c = self._certs[decision_id]
                self._blocked = {c.group_id: {decision_id}}
                fn = self._pending[decision_id]
            try:
                new = self._rebuild(decision_id, fn)
                with self._state:
                    self._publish({decision_id: new})
                    del self._pending[decision_id]
            finally:
                with self._state:
                    self._blocked = {}
            return super().read(decision_id)


# Gate G1b. All reference calculations and workloads are local and deterministic.
def _dense_envelopes():
    axis = np.linspace(-1, 1, 65)
    square = np.array(list(product(axis, repeat=2)))
    weights = (square + 1) / 2
    weights = weights[weights.sum(axis=1) <= 1]
    angle = np.arange(128) * (2 * math.pi / 128)
    circle = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    disk = np.concatenate([r * circle for r in np.linspace(0, 1, 33)])
    for scale, offset in product((0.02, 0.09, 0.21), (-1, 0, 1)):
        c = scale * np.array([offset, -offset / 2])
        widths = scale * np.array([1, 0.75])
        A = scale * np.array([[1, 0.25], [0.5, 0.75]])
        v = c + scale * np.array([[-1, -0.5], [0.25, 1], [1, -1]])
        for domain, grid in (
            (BoxSet(c, widths), c + square * widths),
            (EllipsoidSet(c, A), c + disk @ A.T),
            (PolytopeSet(v), v[0] + weights @ (v[1:] - v[0])),
        ):
            # All these stress probes lie strictly beyond the circumscribed ball.
            yield domain, grid, 2.5 * domain.max_norm() * circle


def _differential_audit():
    # F(theta) = limit - p(x) - y²/4, x = theta_1 - theta_2,
    # y = theta_1 + theta_2. The two orthogonal rows have squared norm 2.
    # Each model supplies p, p' and a bound on |p''| for |x| <= b.
    models = {
        "quadratic": (lambda x: x * x / 2 + 0.4 * x, lambda x: x + 0.4, lambda b: 1),
        "cubic": (lambda x: x**3 + 0.4 * x, lambda x: 3 * x * x + 0.4, lambda b: 6 * b),
        "exponential": (np.exp, math.exp, math.exp),
        "butler_volmer": (
            lambda x: 2 * np.sinh(x),
            lambda x: 2 * math.cosh(x),
            lambda b: 2 * math.sinh(b),
        ),
    }
    premise = PremiseRef("law", "kinetics", 0)
    certificates, domains, minima, outside = [], {}, {}, {}
    points = 0
    for D, grid, probes in _dense_envelopes():
        radius = D.max_norm()
        for anchor, (name, (p, derivative, curvature)) in product(
            ((0.15, -0.1), (-0.3, 0.2)), models.items()
        ):
            x, y = anchor[0] - anchor[1], sum(anchor)
            dx = derivative(x)
            M = 2 * max(0.5, curvature(abs(x) + 2 * radius))
            grad = np.array([-dx - y / 2, dx - y / 2])
            L = math.hypot(*grad) + M * radius

            def recompute(theta):
                a, b = theta.T
                return p(a - b) + (a + b) ** 2 / 4

            internal = recompute(anchor + grid)
            external = recompute(anchor + probes)
            for margin in (0.03, 0.12, 0.4, 1.2):
                k = str(len(certificates))
                limit = float(p(x) + y * y / 4) + margin
                ob = ObligationSpec(name, margin, grad, M, L, 0.001, 0.002, 0.001)
                certificates.append(
                    DecisionCertificate(
                        k,
                        k,
                        "run",
                        "stop",
                        (premise,),
                        (),
                        anchor,
                        (ob,),
                        name,
                    )
                )
                domains[k] = D
                # Adverse realization of the three independent error allowances.
                minima[k] = float(np.min(limit - internal - 0.004))
                outside[k] = limit - external - 0.004
                points += len(internal)

    def trial(controller, group_proofs=True):
        engine = controller(certificates, group_proofs=group_proofs)
        return engine.commit_revision([premise], [], set(), domains, {}, None)

    live = trial(LiveDepBlanket)
    clone = trial(MatchedIndexedClone)
    signed = trial(LiveDepBlanket, group_proofs=False)
    renewed = live.renewed
    violations = sum(int(np.count_nonzero(outside[k] <= 0)) for k in renewed)
    trials = sum(len(outside[k]) for k in renewed)
    return {
        "cases": len(certificates),
        "families": list(models),
        "grid_evaluations": points,
        "forced_unsafe": sum(value <= 0 for value in minima.values()),
        "renewed": len(renewed),
        "group_hits": len(live.group_hits),
        "in_envelope_unsound": sum(
            minima[k] <= 0 for k in renewed | signed.renewed | clone.renewed
        ),
        "clone_mismatches": len(renewed ^ clone.renewed),
        "leaf_mismatches": len(renewed ^ signed.renewed),
        "out_of_envelope_trials": trials,
        "out_of_envelope_violations": violations,
        "out_of_envelope_violation_rate": violations / trials if trials else None,
    }


def _edge_audit(controller):
    p = PremiseRef("concept", "state", 0)
    guard = PremiseRef("guard", "emergency", 0)
    ob = ObligationSpec("safety", 1, [-1], 0, 1)
    c = DecisionCertificate("a", "g", "go", "wait", (p,), (guard,), [0], (ob,), "s")
    sibling = replace(c, decision_id="b")
    zero = {"g": BoxSet([0], [0])}
    engine = controller([c, sibling])
    stale = []

    def reroute(old):
        for key in ("a", "b"):
            stale.append(engine.certificate(key).eligible or engine.read(key) != "wait")
        return replace(old, action="stop", negative_guards=(), dep=(guard,), eligible=True)

    activated = engine.commit_revision([], [guard], set(), zero, {}, reroute)
    guard_ok = activated.rebuilt == {"a", "b"} and engine.read("a") == "stop"
    changed = engine.commit_revision([], [], {"s"}, zero, {}, None)
    structural_ok = changed.abstained == {"a", "b"} and engine.read("a") == "wait"

    engine = controller([c])
    rebuild_steps = []
    for i in range(1, 51):
        position = i * 0.03
        old = engine.certificate("a")
        D = BoxSet([position - old.anchor_theta[0]], [0])

        def recompute(revoked):
            rebuild_steps.append(i)
            # Once 1-theta changes sign, verify the opposing action at theta.
            rival = replace(ob, L0=position - 1, grad=[1])
            return replace(
                revoked, action="stop", anchor_theta=[position], obligations=(rival,), eligible=True
            )

        engine.commit_revision(old.dep, [], set(), {"g": D}, {}, recompute)

    correlated = PolytopeSet([[1, 1], [2, 2]])
    rival = ObligationSpec("rival", 0.75, [1, -1], 0.125, 2)
    signed = evaluate_obligation_renewal(rival, correlated, True)
    unsigned = float(np.max(np.abs(correlated.vertices) @ np.abs(rival.grad)))
    unsigned += rival.hessian_bound * correlated.max_norm_squared() / 2
    return {
        "guard_rebuilt": guard_ok,
        "missing_bridge_abstained": structural_ok,
        "mid_revision_reads": len(stale),
        "stale_reads": sum(stale),
        "shifts": 50,
        "rebuild_steps": rebuild_steps,
        "final_action": engine.read("a"),
        "signed_debit": float(signed.debit),
        "unsigned_debit": unsigned,
        "signed_advantage": signed.renewed and unsigned >= rival.L0,
    }


def _regression_checks(controller):
    """Require exact boundary decisions and guard rerouting for G1b admission."""
    p = PremiseRef("channel_evidence", "sensor", 0)
    g0 = PremiseRef("guard", "G", 0)
    g1 = replace(g0, version=1)
    ob = ObligationSpec("safety", 1, [-1], 0, 1)
    a = DecisionCertificate("A", "g", "run", "stop", (p,), (g0,), [0], (ob,), "s")
    b = replace(a, decision_id="B", negative_guards=(g1,))
    checks = {}
    extended = (
        np.longdouble(1) + np.longdouble(2) ** -54
        if np.finfo(np.longdouble).nmant >= 54
        else 1 + Fraction(1, 2**54)
    )
    for name, x, margin, error, slack in (
        ("int64", np.int64(2**53 + 1), np.int64(2**53 + 2), 1.5, Fraction(-1, 2)),
        ("extended_precision", extended, 1 + 2**-52, 7 * 2**-55, Fraction(-1, 2**55)),
        ("tiny_slack", 0, 1, 1 - Fraction(1, 2**1076), Fraction(1, 2**1076)),
    ):
        test = replace(ob, L0=margin, e_num=error)
        cert = replace(a, obligations=(test,))
        checks[name] = True
        for D in (BoxSet([x], [0]), EllipsoidSet([x], [[0]]), PolytopeSet([[x]])):
            result = evaluate_obligation_renewal(test, D, True)
            checks[name] &= result.remaining_slack == slack and result.renewed == (slack > 0)
            for groups in (True, False):
                engine = controller([cert], group_proofs=groups)
                rev = engine.commit_revision([p], [], set(), {"g": D}, {}, None)
                checks[name] &= ("A" in rev.renewed) == (slack > 0)

    engine = controller([a, b])
    engine.commit_revision(
        [g0, g1], [], set(), {}, {}, lambda c: replace(c, negative_guards=(g1,), eligible=True)
    )
    checks["guard_rerouting"] = all(
        engine.certificate(k).negative_guards == (g1,) and engine.read(k) == "run"
        for k in ("A", "B")
    )

    def abstain(_):
        checks["guard_rerouting"] &= engine.read("A") == engine.read("B") == "stop"

    rev = engine.commit_revision([], [g1], set(), {"g": BoxSet([0], [0])}, {}, abstain)
    checks["guard_rerouting"] &= (
        rev.abstained == {"A", "B"} and engine.read("A") == engine.read("B") == "stop"
    )
    return checks


def _exhaustive_routes():
    """Independent reachability oracle for every subset of six simultaneous edits."""
    a, b = (PremiseRef("concept", name, 0) for name in ("a", "b"))
    law, decoder, policy, guard = (
        PremiseRef(kind, kind, 0) for kind in ("law", "decoder", "policy", "guard")
    )
    edges = {a: (law, law), b: (law,), law: (decoder,), decoder: (policy,)}
    ob = ObligationSpec("safety", 1, [1], 0, 1)
    rows = [
        DecisionCertificate("x", "g", "on", "off", (policy, policy), (guard,), [0], (ob,), "h"),
        DecisionCertificate("y", "g", "on", "off", (b,), (), [0], (ob,), "i"),
    ]
    mismatches = cases = 0
    for mask in product((False, True), repeat=6):
        superseded = [p for p, active in zip((a, b, law, decoder, policy), mask) if active]
        activated = [guard] if mask[-1] else []
        expected = ({"x"} if any(mask) else set()) | ({"y"} if mask[1] else set())
        for cls in (LiveDepBlanket, MatchedIndexedClone):
            engine = cls(rows, edges)
            rev = engine.commit_revision(
                superseded, activated, set(), {"g": BoxSet([0], [0])} if any(mask) else {}, {}, None
            )
            mismatches += int(
                rev.affected != expected
                or rev.renewed != expected - ({"x"} if activated else set())
                or rev.slot_counts.get("x", 0) != 4 * mask[0] + 2 * sum(mask[1:5]) + mask[5]
                or engine.read("x") != ("off" if activated else "on")
            )
        cases += 1
    return {"cases": cases, "mismatches": mismatches}


_REGIMES = (
    "single_current_query",
    "low_fanout",
    "broad_common_shift",
    "threshold_heavy_burst",
    "repeated_multi_hop_siblings",
)


def _workload(regime):
    """Sixteen revisions of eight groups, each containing twelve decisions."""
    common = PremiseRef("concept", "common", 0)
    edges = defaultdict(list)
    rows, limits = [], {}
    groups = tuple(str(i) for i in range(8))
    pairs = [PremiseRef("concept", f"pair{i}", 0) for i in range(4)]
    for i, g in enumerate(groups):
        law, decoder, policy = (PremiseRef(kind, g, 0) for kind in ("law", "decoder", "policy"))
        edges[common].append(law)
        edges[pairs[i // 2]].extend((law, law))
        edges[law].append(decoder)
        edges[decoder].append(policy)
        for j in range(12):
            key = f"{g}/{j}"
            limits[key] = 0.14 + 0.014 * j + 0.004 * i
            ob = ObligationSpec("rival", limits[key], [-1], 0.25, 1.2)
            rows.append(
                DecisionCertificate(
                    key,
                    g,
                    "run",
                    "stop",
                    (policy, policy),
                    (),
                    [0],
                    (ob,),
                    "quadratic",
                )
            )

    versions = Counter()
    episodes = []
    possible_anchors = {0.0}
    for step in range(16):
        changed, source = groups, common
        queries = tuple(limits)
        if regime == "single_current_query":
            position = (0.13, 0.25, 0.21, 0.3)[step % 4]
            queries = (queries[(step * 17) % len(rows)],)
        elif regime == "low_fanout":
            g = groups[step % len(groups)]
            changed, source = (g,), PremiseRef("policy", g, 0)
            position = 0.16 + 0.005 * step
            queries = (f"{g}/1", f"{g}/9")
        elif regime == "broad_common_shift":
            position = 0.006 * (step + 1)
        elif regime == "threshold_heavy_burst":
            position = (0.11, 0.29, 0.15, 0.32)[step % 4]
        else:
            pair = step // 4
            changed, source = groups[2 * pair : 2 * pair + 2], pairs[pair]
            position = (0.03, 0.17, 0.18, 0.26)[step % 4]
            queries = tuple(f"{g}/{j}" for g in changed for j in range(12)) * 2
        event = replace(source, version=versions[source])
        versions[source] += 1
        # All controllers receive identical possible anchor-to-current shifts.
        envelope = {(a,): BoxSet([position - a], [0]) for a in possible_anchors}
        episodes.append((event, {g: envelope for g in changed}, position, queries))
        possible_anchors.add(position)
    return rows, edges, limits, episodes


def _measure_workload(regime, controller):
    rows, edges, limits, episodes = _workload(regime)
    engine = controller(rows, edges)
    rebuilds = rebuild_ns = checked = check_ns = hits = attempts = affected = 0
    times, reads, history, actions = [], [], [], []
    expected = {k: "run" for k in limits}
    wrong_actions = 0

    for source, domains, position, queries in episodes:

        def rebuild(old, x=position):
            nonlocal rebuilds, rebuild_ns
            start = perf_counter_ns()
            rebuilds += 1
            # Full recomputation of the currently winning signed margin.
            gap = limits[old.decision_id] - x - 0.125 * x * x
            action, sign = ("run", 1) if gap > 0 else ("stop", -1)
            ob = ObligationSpec("rival", abs(gap), [-sign * (1 + 0.25 * x)], 0.25, 1.2)
            new = replace(old, action=action, anchor_theta=[x], obligations=(ob,), eligible=True)
            rebuild_ns += perf_counter_ns() - start
            return new

        start = perf_counter_ns()
        rev = engine.commit_revision([source], [], set(), domains, {}, rebuild)
        answers = []
        for key in queries:
            query_start = perf_counter_ns()
            answers.append(engine.read(key))
            reads.append(perf_counter_ns() - query_start)
        times.append(perf_counter_ns() - start)

        # Independent oracle and ID materialization are outside the timer.
        for row in rows:
            if row.group_id in domains:
                expected[row.decision_id] = (
                    "run" if limits[row.decision_id] > position + position**2 / 8 else "stop"
                )
        wrong_actions += sum(a != expected[k] for k, a in zip(queries, answers))
        if controller in (LiveDepBlanket, MatchedIndexedClone):
            actions.extend(engine.read(k) for k in limits)
            wrong_actions += sum(a != e for a, e in zip(actions[-len(rows) :], expected.values()))
            history.append(
                (
                    rev.affected,
                    rev.renewed,
                    rev.rebuilt,
                    rev.abstained,
                    rev.checked,
                    rev.group_hits,
                    rev.slot_counts,
                )
            )
        affected += len(rev.affected)
        checked += len(rev.checked)
        check_ns += rev.check_ns
        hits += len(rev.group_hits)
        attempts += rev.groups_affected

    # Baseline N is a complete catalog rebuild on every revision. H includes
    # indexing, group proofs, invalidation, publication and requested reads.
    N = len(rows) * len(episodes)
    r, f = rebuilds / N, checked / N
    c_chk = check_ns / checked / 1e6 if checked else 0.0
    H = (sum(times) - check_ns - rebuild_ns) / 1e6
    metrics = {
        "N": N,
        "revisions": len(episodes),
        "queries": len(reads),
        "affected": affected,
        "rebuilt": rebuilds,
        "checked": checked,
        "r": r,
        "f": f,
        "c_chk_ms": c_chk,
        "H_ms": H,
        "speedup": {cost: 1 / (r + f * c_chk / cost + H / (N * cost)) for cost in (1, 50, 1000)},
        "wall_ms": sum(times) / 1e6,
        "p50_ms": float(np.percentile(times, 50)) / 1e6,
        "p95_ms": float(np.percentile(times, 95)) / 1e6,
        "query_p50_ms": float(np.percentile(reads, 50)) / 1e6,
        "query_p95_ms": float(np.percentile(reads, 95)) / 1e6,
        "group_hits": hits,
        "affected_groups": attempts,
        "group_hit_rate": hits / attempts if attempts else 0.0,
        "wrong_actions": wrong_actions,
    }
    return metrics, actions, history


def _demand_audit(regime):
    controllers = {}
    for name, cls in (
        ("LiveDepBlanket", LiveDepBlanket),
        ("MatchedIndexedClone", MatchedIndexedClone),
        ("LazyOnDemand", LazyOnDemandController),
        ("CoarseFullRebuild", CoarseFullRebuildController),
    ):
        controllers[name], actions, history = _measure_workload(regime, cls)
        if cls is LiveDepBlanket:
            reference, renewals = actions, history
        elif cls is MatchedIndexedClone:
            decisions = sum(a == b for a, b in zip(reference, actions, strict=True))
            matched = sum(a == b for a, b in zip(renewals, history, strict=True))
    return {
        "controllers": controllers,
        "decisions_compared": len(reference),
        "decision_equivalence": decisions / len(reference),
        "renewal_set_equivalence": matched / len(renewals),
    }


def run_g1b_audit() -> dict:
    """Run the offline gate. Counts are deterministic, measured times can vary.

    Workload p50/p95 cover commit plus demand per revision. Query percentiles
    include deferred rebuilds. Speedups substitute the indicated millisecond
    solver costs into the measured overhead model, without sleeping or I/O.
    """
    differential = _differential_audit()
    exhaustive = _exhaustive_routes()
    edges = _edge_audit(LiveDepBlanket)
    regressions = _regression_checks(LiveDepBlanket)
    clone_regressions = _regression_checks(MatchedIndexedClone)
    edge_parity = edges == _edge_audit(MatchedIndexedClone) and regressions == clone_regressions
    workloads = {regime: _demand_audit(regime) for regime in _REGIMES}
    passed = (
        differential["in_envelope_unsound"] == 0
        and differential["clone_mismatches"] == differential["leaf_mismatches"] == 0
        and differential["out_of_envelope_trials"] > 0
        and exhaustive["mismatches"] == 0
        and edge_parity
        and all(regressions.values())
        and edges["guard_rebuilt"]
        and edges["missing_bridge_abstained"]
        and edges["mid_revision_reads"]
        and edges["stale_reads"] == 0
        and edges["rebuild_steps"] == [34]
        and edges["final_action"] == "stop"
        and edges["signed_advantage"]
        and all(
            w["decision_equivalence"] == w["renewal_set_equivalence"] == 1
            and all(m["wrong_actions"] == 0 for m in w["controllers"].values())
            for w in workloads.values()
        )
    )
    return {
        "passed": passed,
        "in_envelope_unsound": differential["in_envelope_unsound"],
        "out_of_envelope_violation_rate": differential["out_of_envelope_violation_rate"],
        "differential": differential,
        "exhaustive": exhaustive,
        "edge_cases": edges,
        "regression_checks": regressions,
        "edge_parity": edge_parity,
        "workloads": workloads,
        "live_llm_calls": 0,
        "network_calls": 0,
    }
