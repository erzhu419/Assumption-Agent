"""DESIGN_ONLY. Exact, in-memory allocation of whole lineages to frozen client blocks.

Nothing here authenticates a roster or awards study credit. Inputs are declarations
of supply, dependencies and release times, including the excluded rows. There is
no data acquisition, solver interface, outcome field or execution authority.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, fields
from enum import Enum
from fractions import Fraction
from itertools import combinations
from math import comb


HYPOTHETICAL_SIZING_WITNESS_ONLY = "HYPOTHETICAL_SIZING_WITNESS_ONLY"
CONDITIONS = ("Valid", "Scope", "Corrupt", "None")


class Mode(str, Enum):
    STRICT_GLOBAL_DISJOINT = "STRICT_GLOBAL_DISJOINT"
    ISOLATED_CROSS_FIT = "ISOLATED_CROSS_FIT"


class Role(str, Enum):
    K0_WITNESS_GROUP = "K0_WITNESS_GROUP"
    TWIN_IMPOSSIBLE_ROSTER = "TWIN_IMPOSSIBLE_ROSTER"
    TWIN_RESOLVABLE_ROSTER = "TWIN_RESOLVABLE_ROSTER"
    TRANSITION_NEUTRAL_RESERVE = "TRANSITION_NEUTRAL_RESERVE"
    TRANSITION_PAID_REDISCOVERY = "TRANSITION_PAID_REDISCOVERY"
    CORRUPTION_GENERATOR = "CORRUPTION_GENERATOR"
    K2_FRESH_UTILITY = "K2_FRESH_UTILITY"
    EVAL = "Eval"
    CAL = "Cal"
    D1 = "D1"
    D2 = "D2"
    NESTED_TUNING = "Nested_Tuning"


FIT = (Role.CAL, Role.NESTED_TUNING, Role.D1, Role.D2)
ORDINARY = FIT + (Role.EVAL,)
CHAIN = (Role.D1, Role.D2, Role.EVAL)


def _canonical_mode(mode) -> bool:
    return type(mode) is Mode and any(mode is choice for choice in Mode)


@dataclass(frozen=True, order=True)
class Slot:
    role: Role
    index: int  # One-based fold for ordinary roles, protected position otherwise.

    def __post_init__(self):
        if not isinstance(self.role, Role) or type(self.index) is not int or self.index < 1:
            raise ValueError("invalid role or position")

    @property
    def protected(self) -> bool:
        return self.role not in ORDINARY

    def __str__(self):
        return f"{self.role.value}[{self.index}]"


def _valid_design(raw: dict) -> bool:
    groups, folds, split = raw["groups"], raw["causal_folds"], raw["k0_split"]
    return (_canonical_mode(raw["mode"]) and type(groups) is int and groups >= 5
            and type(raw["bases_per_group"]) is int and raw["bases_per_group"] >= 8
            and type(raw["natural_per_group"]) is int and raw["natural_per_group"] >= 2
            and type(raw["embargo_days"]) is int and raw["embargo_days"] >= 0
            and type(folds) is tuple and len(folds) == 2
            and all(type(f) is int and 1 <= f <= groups for f in folds) and folds[0] != folds[1]
            and type(split) is tuple and len(split) >= 3
            and all(type(n) is int and n > 0 for n in split) and sum(split) == 10)


@dataclass(frozen=True)
class AllocationSpec:
    groups: int = 5
    mode: Mode = Mode.STRICT_GLOBAL_DISJOINT
    causal_folds: tuple[int, int] = (1, 4)
    embargo_days: int = 1
    bases_per_group: int = 8
    natural_per_group: int = 2
    k0_split: tuple[int, ...] = (4, 3, 3)

    def __post_init__(self):
        if not _valid_design(vars(self)):
            raise ValueError("invalid allocation design")

    @property
    def protected_slots(self) -> tuple[Slot, ...]:
        return _protected_slots(self)

    @property
    def slots(self) -> tuple[Slot, ...]:
        return _required_slots(self)


def _protected_slots(spec: AllocationSpec) -> tuple[Slot, ...]:
    counts = (
        (Role.K0_WITNESS_GROUP, len(spec.k0_split)),
        (Role.TWIN_IMPOSSIBLE_ROSTER, 1),
        (Role.TWIN_RESOLVABLE_ROSTER, 1),
        (Role.TRANSITION_NEUTRAL_RESERVE, 2),
        (Role.TRANSITION_PAID_REDISCOVERY, 2),  # K2 setup and separate K3 rediscovery
        (Role.CORRUPTION_GENERATOR, 1),
        (Role.K2_FRESH_UTILITY, 2),
    )
    return tuple(Slot(role, i + 1) for role, count in counts for i in range(count))


def _required_slots(spec: AllocationSpec) -> tuple[Slot, ...]:
    """Derive demands from the design fields, independent of caller-supplied properties."""
    return _protected_slots(spec) + tuple(
        Slot(role, f) for f in range(1, spec.groups + 1) for role in ORDINARY
    )


def exclusive_lower_bound(spec: AllocationSpec, mode: Mode) -> tuple[Slot, ...]:
    """A clique of incompatible uses. The paper construction attains this bound."""
    if not _canonical_spec(spec) or not _canonical_mode(mode):
        raise ValueError("invalid allocation design or mode")
    evaluation = tuple(Slot(Role.EVAL, f + 1) for f in range(spec.groups))
    if mode == Mode.STRICT_GLOBAL_DISJOINT:
        ordinary = evaluation + tuple(Slot(role, 1) for role in FIT)
    elif spec.groups < 6:
        ordinary = tuple(Slot(role, f) for f in spec.causal_folds for role in CHAIN)
    else:
        ordinary = evaluation
    return _protected_slots(spec) + ordinary


def fair_sign_tail(positives: int, groups: int) -> Fraction:
    """One-sided inclusive tail under independent fair signs, with no ties."""
    if (type(groups) is not int or type(positives) is not int
            or not 0 <= positives <= groups or groups == 0):
        raise ValueError("invalid sign counts")
    return Fraction(sum(comb(groups, i) for i in range(positives, groups + 1)), 2**groups)


@dataclass(frozen=True)
class Revision:
    key: str
    day: int
    parent: str | None


@dataclass(frozen=True)
class Block:
    """One indivisible offer for one slot. Days are integer public calendar days.

    Revision keys enumerate all occupied releases, oldest first. Client IDs are
    canonical native positions. Each client has one closed owner across the
    roster and inherits the block's release manifest and the first occupied
    revision's day as its first availability. Offers for the same client may
    differ in last_input_day and decision_day.

    Components include all other dependency IDs (including full roots, supports
    and aids). These three namespaces and lineage names are disjoint across the
    roster. The last input day includes predecessor results. Views are indexed
    by matched base.
    """
    slot: Slot
    clients: tuple[str, ...]
    revisions: tuple[str, ...]
    last_input_day: int
    decision_day: int
    components: frozenset[str]
    views: tuple[tuple[str, ...], ...] = ()
    natural_streams: int = 0
    unmodified_pairs: int = 0


@dataclass(frozen=True)
class Lineage:
    name: str
    revisions: tuple[Revision, ...]
    blocks: tuple[Block, ...]
    rejected: bool = False
    quarantined: bool = False
    prior_exposures: frozenset[str] = frozenset()


@dataclass(frozen=True)
class DependencyEdge:
    left: str
    right: str
    reason: str
    resolved: bool = True


@dataclass(frozen=True)
class Roster:
    lineages: tuple[Lineage, ...]
    dependencies: tuple[DependencyEdge, ...] = ()
    incompatibility_edges: tuple[tuple[str, str], ...] = ()
    isolated_fits: bool = False
    isolated_views: bool = False
    fixed_chain_settings: bool = False
    k2_sealed: bool = False
    exposure_prefix_complete: bool = False
    label: str = "UNVERIFIED_DESIGN_INPUT"
    # Materialize the fixed flag in every instance, including dataclass replacements.
    verified_real_roster: bool = field(default_factory=bool, init=False)


@dataclass(frozen=True, order=True)
class Placement:
    slot: Slot
    lineage: str


Assignment = tuple[Placement, ...]


@dataclass(frozen=True)
class AllocationAuditResult:
    violations: tuple[str, ...]
    # All uses of each closed class, including overlaps across sealed fits.
    uses: tuple[tuple[str, tuple[Slot, ...]], ...]

    @property
    def valid(self) -> bool:
        return not self.violations


@dataclass(frozen=True)
class FailingSubset:
    """Inclusion-minimal. The exact simultaneous rank is len(slots) - 1."""
    slots: tuple[Slot, ...]
    candidate_classes: tuple[str, ...]
    maximum_independent_candidates: int
    kind: str
    deletion_witnesses: tuple[tuple[Slot, Assignment], ...]

    @property
    def maximum_fillable_slots(self) -> int:
        return len(self.slots) - 1


@dataclass(frozen=True)
class CapacityFeasibilityReport:
    """Only a completed search over valid declarations can prove a deficit."""

    label: str
    closed_classes: tuple[tuple[str, ...], ...]
    excluded_classes: tuple[str, ...]
    maximum_independent_set: tuple[str, ...]
    minimum_strict: int
    minimum_cross_fit: int
    required_classes: int
    assignment: Assignment | None
    audit: AllocationAuditResult | None
    certificate: FailingSubset | None
    invalid_input: bool = False
    verified_real_roster: bool = field(default=False, init=False)

    @property
    def usable_independent_classes(self) -> int:
        return len(self.maximum_independent_set)

    @property
    def feasible(self) -> bool:
        return not self.invalid_input and self.audit is not None and self.audit.valid

    @property
    def status(self) -> str:
        if self.invalid_input:
            return "INVALID_INPUT"
        if self.feasible:
            return "FEASIBLE"
        if self.audit is None and self.certificate is None:
            return "UNRESOLVED_INCOMPLETE_SEARCH"
        return "INFEASIBLE"


_RECORD_KEYS = {
    cls: frozenset(f.name for f in fields(cls))
    for cls in (AllocationSpec, Roster, Lineage, Revision, Block, Slot, DependencyEdge, Placement)
}


def _record(value, cls) -> bool:
    """Reject overrides and missing instance fields, even those with class defaults."""
    if type(value) is not cls:
        return False
    raw = vars(value)
    return (type(raw) is dict and all(type(key) is str for key in raw)
            and raw.keys() == _RECORD_KEYS[cls])


def _canonical_spec(spec: AllocationSpec) -> bool:
    return _record(spec, AllocationSpec) and _valid_design(vars(spec))


def _identifier(value) -> bool:
    return type(value) is str and bool(value) and value.strip() == value


def _canonical_slot(slot: Slot) -> bool:
    return (_record(slot, Slot) and type(slot.role) is Role
            and any(slot.role is role for role in Role) and type(slot.index) is int and slot.index >= 1)


def _assignment_error(assignment: Assignment) -> str | None:
    if type(assignment) is not tuple:
        return "NONCANONICAL_DECLARATION_TYPE: Assignment"
    for p in assignment:
        if not _record(p, Placement) or not _canonical_slot(p.slot) or type(p.lineage) is not str:
            return "NONCANONICAL_DECLARATION_TYPE: Placement"
    return None


def _lineage_error(row: Lineage) -> str | None:
    if (not _record(row, Lineage) or not _identifier(row.name)
            or type(row.rejected) is not bool or type(row.quarantined) is not bool
            or type(row.blocks) is not tuple):
        return "invalid lineage declaration"
    if type(row.prior_exposures) is not frozenset or not all(map(_identifier, row.prior_exposures)):
        return f"{row.name}: invalid exposure prefix"
    if type(row.revisions) is not tuple:
        return f"{row.name}: invalid revision declaration"
    for rev in row.revisions:
        if (not _record(rev, Revision) or not _identifier(rev.key) or type(rev.day) is not int
                or (rev.parent is not None and not _identifier(rev.parent))):
            return f"{row.name}: invalid revision declaration"
    offered = set()
    for block in row.blocks:
        if (not _record(block, Block) or not _canonical_slot(block.slot)
                or type(block.last_input_day) is not int or type(block.decision_day) is not int
                or type(block.natural_streams) is not int or type(block.unmodified_pairs) is not int
                or type(block.views) is not tuple
                or any(type(view) is not tuple or any(type(v) is not str for v in view)
                       for view in block.views)):
            return f"{row.name}: invalid block declaration"
        if block.slot in offered:
            return f"{row.name}: duplicate block offer"
        offered.add(block.slot)
        for values, kind in ((block.clients, tuple), (block.revisions, tuple), (block.components, frozenset)):
            if type(values) is not kind or not all(map(_identifier, values)):
                return f"{row.name}: invalid ledger or identifier"
    return None


def _new_pair(left, right, names, seen) -> bool:
    # Names have already passed the identifier check. Compare raw endpoints
    # here, since distinct names may later collapse into one closed class.
    if (type(left) is not str or type(right) is not str
            or left not in names or right not in names or left == right):
        return False
    pair = frozenset((left, right))
    if pair in seen:
        return False
    seen.add(pair)
    return True


def _structure_error(roster: Roster) -> str | None:
    """Validate the whole roster, including dormant offers, before graph construction."""
    if (not _record(roster, Roster) or type(roster.lineages) is not tuple
            or type(roster.dependencies) is not tuple or type(roster.incompatibility_edges) is not tuple
            or type(roster.label) is not str or roster.verified_real_roster is not False
            or any(type(flag) is not bool for flag in (
                roster.isolated_fits, roster.isolated_views, roster.fixed_chain_settings,
                roster.k2_sealed, roster.exposure_prefix_complete))):
        return "invalid roster declaration"
    names = set()
    for row in roster.lineages:
        error = _lineage_error(row)
        if error:
            return error
        if row.name in names:
            return "duplicate lineage name"
        names.add(row.name)
    dependencies = set()
    for edge in roster.dependencies:
        if (not _record(edge, DependencyEdge) or type(edge.resolved) is not bool
                or not _identifier(edge.reason) or not _new_pair(edge.left, edge.right, names, dependencies)):
            return "invalid or duplicate dependency declaration"
    conflicts = set()
    for edge in roster.incompatibility_edges:
        if (type(edge) is not tuple or len(edge) != 2
                or not _new_pair(edge[0], edge[1], names, conflicts)):
            return "invalid or duplicate incompatibility edge"
    return None


def _ordered(revisions: tuple[Revision, ...]) -> bool:
    """Check ancestry after validating the individual records."""
    keys = tuple(r.key for r in revisions)
    return (len(keys) >= 2 and len(set(keys)) == len(keys)
            and revisions[0].parent is None
            and all(a.day < b.day and b.parent == a.key
                    for a, b in zip(revisions, revisions[1:])))


class _Graph:
    """Close a preflighted roster before applying exclusions or contracting conflicts."""

    def __init__(self, roster: Roster):
        rows = {row.name: row for row in roster.lineages}
        self.lineage_names = set(rows)
        self.blocks = {}
        # Index declarations before exclusions. An ancestor need not occupy a block,
        # and the same release can be declared on several rows of a closed class.
        self.revision_rows = defaultdict(set)
        self.revision_blocks = defaultdict(set)
        self.clients = defaultdict(set)
        self.components = defaultdict(set)
        self.invalid_chains = set()
        self.days = {}
        offer_ids = defaultdict(set)
        eval_ids = defaultdict(set)
        adjacent = {name: set() for name in rows}
        bad = set()
        owners = {}
        metadata = {}
        conflicting_revisions = set()
        for row in rows.values():
            if row.rejected or row.quarantined:
                bad.add(row.name)
            self.days[row.name] = {}
            for rev in row.revisions:
                # Identifiable keys still close dependencies through excluded rows.
                for key in (rev.key, rev.parent):
                    if key is None:
                        continue
                    self.revision_rows[key].add(row.name)
                    other = owners.setdefault(key, row.name)
                    adjacent[row.name].add(other)
                    adjacent[other].add(row.name)
                self.days[row.name][rev.key] = rev.day
                if metadata.setdefault(rev.key, rev) != rev:
                    conflicting_revisions.add(rev.key)
            if not _ordered(row.revisions):
                self.invalid_chains.add(row.name)
            for block in row.blocks:
                placement = Placement(block.slot, row.name)
                self.blocks[placement] = block
                for keys, index in (
                    (block.revisions, self.revision_blocks),
                    (block.clients, self.clients),
                    (block.components, self.components),
                ):
                    for key in keys:
                        index[key].add(placement)
                        offer_ids[row.name].add(key)
                        if block.slot.role == Role.EVAL:
                            eval_ids[row.name].add(key)

        for key in conflicting_revisions:
            self.invalid_chains.update(self.revision_rows[key])

        # Each claim points to the indivisible offer, hence to its owner, occupied
        # revision chain and availability. Freeze even offers that will be excluded.
        self.eval_offers = {p for p in self.blocks if p.slot.role == Role.EVAL}
        self.eval_clients = self._eval_claims(self.clients)
        self.eval_revisions = self._eval_claims(self.revision_blocks)
        self.eval_components = self._eval_claims(self.components)

        for edge in roster.dependencies:
            adjacent[edge.left].add(edge.right)
            adjacent[edge.right].add(edge.left)
            if not edge.resolved:
                bad.update((edge.left, edge.right))

        self.root = {}
        self.members = defaultdict(list)
        self.history = defaultdict(set)
        self.prior = set()
        for name in sorted(rows):
            stack = [name]
            while stack:
                current = stack.pop()
                if current in self.root:
                    continue
                self.root[current] = name
                self.members[name].append(current)
                self.history[name].update(rows[current].prior_exposures)
                self.prior.update(rows[current].prior_exposures)
                stack.extend(adjacent[current])

        # First use covers every member's declarations, including unused offers
        # and ancestors that never occupy a block. Excluded rows still supply history.
        self.class_revisions = defaultdict(set)
        for key, names in self.revision_rows.items():
            for name in names:
                self.class_revisions[self.root[name]].add(key)
        self.class_members = {}
        self.class_offer_ids = {}
        self.class_identifiers = {}
        self.eval_ownership = {}
        for root, members in self.members.items():
            self.class_members[root] = set(members)
            self.class_offer_ids[root] = {key for name in members for key in offer_ids[name]}
            identity = frozenset(self.class_revisions[root] | self.class_members[root])
            self.class_identifiers[root] = identity | self.class_offer_ids[root]
            # Eval history covers every Eval offer, including dormant aliases.
            # K2 above also protects unused offers for all other roles.
            self.eval_ownership[root] = identity.union(*(eval_ids[name] for name in members))

        self.excluded = {self.root[name] for name in bad | self.invalid_chains}
        self.conflicts = {root: set() for root in self.members}
        for left, right in roster.incompatibility_edges:
            a, b = self.root[left], self.root[right]
            if a == b:
                self.excluded.add(a)
            self.conflicts[a].add(b)
            self.conflicts[b].add(a)
        self.usable = set(self.members) - self.excluded

    def _eval_claims(self, index):
        return {key: claims for key, offers in index.items()
                if (claims := self.eval_offers.intersection(offers))}

    def maximum(self, candidates=None) -> tuple[str, ...]:
        """Exact maximum independent set by include/exclude with an upper bound."""
        best = ()

        def visit(remaining, taken):
            nonlocal best
            if len(taken) + len(remaining) <= len(best):
                return
            degrees = {v: len(self.conflicts[v] & remaining) for v in remaining}
            isolated = {v for v, degree in degrees.items() if not degree}
            taken = taken | isolated
            remaining = remaining - isolated
            if not remaining:
                best = tuple(sorted(taken))
                return
            pivot = min(remaining, key=lambda v: (-degrees[v], v))
            rest = remaining - {pivot}
            visit(rest - self.conflicts[pivot], taken | {pivot})
            visit(rest, taken)

        visit(self.usable if candidates is None else self.usable & candidates, set())
        return best


def _clients_required(slot: Slot, spec: AllocationSpec) -> int:
    streams = spec.bases_per_group + spec.natural_per_group
    if slot.role == Role.K0_WITNESS_GROUP:
        return 2 * spec.k0_split[slot.index - 1]
    return {
        Role.TWIN_IMPOSSIBLE_ROSTER: 20,
        Role.TWIN_RESOLVABLE_ROSTER: 20,
        Role.TRANSITION_NEUTRAL_RESERVE: 2,
        Role.TRANSITION_PAID_REDISCOVERY: 2,
        Role.CORRUPTION_GENERATOR: spec.groups * spec.bases_per_group,
        Role.K2_FRESH_UTILITY: 1,
        Role.CAL: 1,
        Role.NESTED_TUNING: 1,
        Role.D1: 2 * streams,
        Role.D2: 2 * streams,
        Role.EVAL: streams,
    }[slot.role]


def _stage(slot: Slot) -> int:
    if slot.role == Role.TRANSITION_PAID_REDISCOVERY:
        return 1 if slot.index == 1 else 4
    if slot.role == Role.K2_FRESH_UTILITY:
        return 1 + slot.index
    if slot.protected:
        return 0
    return 5 + ORDINARY.index(slot.role)


def _exclusive(a: Slot, b: Slot, spec: AllocationSpec) -> bool:
    if a.protected or b.protected or a.index == b.index:
        return True
    if a.role == b.role == Role.EVAL:
        return True
    if Role.EVAL in (a.role, b.role) and spec.mode == Mode.STRICT_GLOBAL_DISJOINT:
        return True
    return (a.index in spec.causal_folds and b.index in spec.causal_folds
            and a.role in CHAIN and b.role in CHAIN)


def _revision_errors(p: Placement, key: str, graph: _Graph, spec: AllocationSpec, *, occupied: bool):
    block = graph.blocks[p]
    held_out = key in graph.eval_revisions and (not occupied or p.slot.role != Role.EVAL)
    for name in sorted(graph.revision_rows.get(key, ())):
        day = graph.days[name].get(key)
        if (held_out or day is None or day > block.last_input_day
                or day + spec.embargo_days >= block.decision_day):
            yield f"FUTURE_OR_HELDOUT_REVISION_DEPENDENCY: {key} ({name}, day {day})"


def _schedule_errors(block: Block, last_release: int, spec: AllocationSpec):
    if (block.last_input_day < last_release
            or block.last_input_day + spec.embargo_days >= block.decision_day):
        yield "input availability or embargo"


def _provenance_errors(p: Placement, graph: _Graph, spec: AllocationSpec):
    block = graph.blocks[p]
    if (p.lineage in graph.invalid_chains or not block.clients or not block.components
            or len(set(block.clients)) != len(block.clients)):
        yield "invalid client or release declaration"
        return
    dates = graph.days[p.lineage]
    if (not block.revisions or len(block.revisions) > len(block.clients)
            or any(key not in dates for key in block.revisions)):
        yield "missing or unbound revision"
        return
    days = [dates[key] for key in block.revisions]
    if days != sorted(set(days)):
        yield "unordered occupied revisions"
    elif p.slot.role == Role.EVAL:
        # All Eval claims are frozen, including their proposed availability.
        yield from _schedule_errors(block, days[-1], spec)


def _namespace_errors(graph: _Graph, spec: AllocationSpec):
    """Check global identifiers and ownership even for unused or excluded offers."""
    releases = graph.revision_rows.keys() | graph.revision_blocks.keys()
    for key in sorted(graph.lineage_names & (releases | graph.clients.keys() | graph.components.keys())):
        yield f"CROSS_FIELD_LINEAGE_NAME_COLLISION: {key}"
    for ledger, reserved, violation in (
        (graph.components, releases | graph.clients.keys(), "CROSS_FIELD_REVISION_OR_CLIENT_ID_IN_COMPONENTS"),
        (graph.clients, releases, "CROSS_FIELD_REVISION_ID_IN_CLIENTS"),
    ):
        for key in sorted(ledger.keys() & reserved):
            for p in sorted(ledger[key]):
                yield f"{p.slot} {p.lineage}: {violation}: {key}"
                for error in _revision_errors(p, key, graph, spec, occupied=False):
                    yield f"{p.slot} {p.lineage}: {error}"

    for claims in (graph.eval_clients, graph.eval_revisions, graph.eval_components):
        for key, offers in sorted(claims.items()):
            if len({graph.root[p.lineage] for p in offers}) > 1:
                yield f"AMBIGUOUS_EVAL_OWNERSHIP: {key}"
    # Validate each offer once. The first occupied release fixes availability,
    # independently of when this particular offer would be used.
    bindings = {}
    for p, block in sorted(graph.blocks.items()):
        if not block.clients and p not in graph.eval_offers:
            continue  # No client claim. The slot quota is checked at placement.
        issues = tuple(_provenance_errors(p, graph, spec))
        if issues:
            bindings[p] = None
            if p in graph.eval_offers:
                yield f"{p.slot} {p.lineage}: invalid Eval ownership or availability"
            for issue in issues:
                yield f"{p.slot} {p.lineage}: {issue}"
        else:
            bindings[p] = tuple((key, graph.days[p.lineage][key]) for key in block.revisions)

    for client, offers in sorted(graph.clients.items()):
        if len({graph.root[p.lineage] for p in offers}) != 1:
            yield f"AMBIGUOUS_CLIENT_OWNERSHIP: {client}"
        manifests = {bindings[p] for p in offers}
        if None in manifests or len(manifests) != 1:
            yield f"INCONSISTENT_CLIENT_PROVENANCE: {client}"


def _block_errors(p: Placement, graph: _Graph, roster: Roster, spec: AllocationSpec):
    slot, name = p.slot, p.lineage
    if name not in graph.root:
        yield "unknown lineage"
        return
    root = graph.root[name]
    if root in graph.excluded:
        yield "excluded class or invalid revision ancestry"
        return
    if p not in graph.blocks:
        yield "no native block offered for slot"
        return
    block = graph.blocks[p]
    role = slot.role
    if role in ORDINARY:
        if roster.isolated_fits is not True:
            yield "fit isolation unverified"
        if roster.k2_sealed is not True:
            yield "K2 results or settings unsealed"
        if slot.index in spec.causal_folds and roster.fixed_chain_settings is not True:
            yield "causal settings not fixed independently"
    if role == Role.TRANSITION_PAID_REDISCOVERY and slot.index == 2 and roster.k2_sealed is not True:
        yield "K2 results or settings unsealed"
    if role in (Role.K2_FRESH_UTILITY, Role.EVAL) and roster.exposure_prefix_complete is not True:
        yield "exposure prefix incomplete"
    if role == Role.K2_FRESH_UTILITY and (
            graph.history[root] or not graph.prior.isdisjoint(graph.class_identifiers[root])):
        yield "first use lost in closed lineage"
    if (len(set(block.clients)) != len(block.clients)
            or len(block.clients) != _clients_required(slot, spec) or not block.components):
        yield "native client quota, identity or component ledger"
        return
    if not block.revisions or any(key not in graph.days[name] for key in block.revisions):
        yield "missing or unbound revision"
        return
    if (role in (Role.K0_WITNESS_GROUP, Role.TRANSITION_NEUTRAL_RESERVE,
                 Role.TRANSITION_PAID_REDISCOVERY, Role.D1) and len(block.revisions) < 2):
        yield "missing old/new revisions"
    if role != Role.EVAL:
        # Filter only this offer, so another candidate for the slot may still work.
        held_out = ((graph.eval_clients.keys() & block.clients)
                    | (graph.eval_revisions.keys() & block.revisions)
                    | (graph.eval_components.keys() & block.components))
        for key in sorted(held_out):
            yield f"DORMANT_OR_HELDOUT_EVAL_CLIENT_OR_COMPONENT_DEPENDENCY: dependency overlap at {key}"
        class_exposed = slot.protected and (
            not graph.prior.isdisjoint(graph.class_revisions[root])
            or not graph.prior.isdisjoint(graph.class_members[root])
        )
        exposed = (class_exposed or not graph.prior.isdisjoint(block.clients)
                   or not graph.prior.isdisjoint(block.components)
                   or not graph.prior.isdisjoint(block.revisions))
    else:
        # Only the recorded prefix is tested here. Scheduled ancestral fits
        # separately prove their chronology and avoid all frozen Eval claims.
        exposed = not graph.prior.isdisjoint(graph.eval_ownership[root])
    if exposed:
        yield "prior root, support or auxiliary exposure"
    if role == Role.EVAL:
        if (not roster.isolated_views or block.natural_streams != spec.natural_per_group
                or len(block.views) != spec.bases_per_group
                or any(view != CONDITIONS for view in block.views)):
            yield "matched bases, four isolated conditions or natural streams"
    if role == Role.K0_WITNESS_GROUP:
        # Preassign one untouched pair in each of the first two independent groups.
        if not int(slot.index <= 2) <= block.unmodified_pairs <= spec.k0_split[slot.index - 1]:
            yield "unmodified K0 quota"
    for key in block.revisions:
        yield from _revision_errors(p, key, graph, spec, occupied=True)
    # Global provenance established strict release order for this client manifest.
    yield from _schedule_errors(block, graph.days[name][block.revisions[-1]], spec)


def _pair_errors(p: Placement, q: Placement, graph: _Graph, spec: AllocationSpec):
    if (_stage(p.slot), p) > (_stage(q.slot), q):
        p, q = q, p
    a, b = p.slot, q.slot
    left, right = graph.root[p.lineage], graph.root[q.lineage]
    x, y = graph.blocks[p], graph.blocks[q]
    if right in graph.conflicts[left]:
        yield "incompatible closed classes"
    if left == right and _exclusive(a, b, spec):
        if a.protected or b.protected:
            yield "protected class reused"
        elif a.index == b.index:
            yield "within-fold overlap"
        elif a.role == b.role == Role.EVAL:
            yield "repeated Eval class"
        elif Role.EVAL in (a.role, b.role) and spec.mode == Mode.STRICT_GLOBAL_DISJOINT:
            yield "global Eval/fit overlap"
        else:
            yield "causal chain histories overlap"
    if (set(x.clients).intersection(y.clients) or set(x.revisions).intersection(y.revisions)
            or x.components.intersection(y.components)):
        yield "client, revision or dependency overlap"

    if _stage(a) < _stage(b):
        if b.role == Role.K2_FRESH_UTILITY:
            # The earlier choice discloses one block. First use protects the entire later class.
            earlier_exposed = set(x.clients) | set(x.revisions) | set(x.components) | {p.lineage, left}
            if not earlier_exposed.isdisjoint(graph.class_identifiers[right]):
                yield "scheduled earlier exposure of protected K2 class"
        # Protected results feed all folds. Other results feed their own fold.
        if a.protected or a.index == b.index:
            if x.decision_day > y.last_input_day:
                yield "predecessor result after last input"
            if x.decision_day + spec.embargo_days >= y.decision_day:
                yield "consumer order or result embargo"
    if left == right and a.role in FIT and b.role == Role.EVAL:
        chain = graph.days[q.lineage]
        if (x.revisions[-1] not in chain or x.decision_day >= chain[y.revisions[0]]
                or x.decision_day + spec.embargo_days >= y.decision_day):
            yield "future revision or unproved train-to-Eval ancestry"


def verify_allocation(roster: Roster, assignment: Assignment, spec: AllocationSpec) -> AllocationAuditResult:
    """Replay raw placements from scratch, without trusting any search or capacity result."""
    if not _canonical_spec(spec):
        return AllocationAuditResult(("invalid allocation design",), ())
    error = _assignment_error(assignment) or _structure_error(roster)
    if error:
        return AllocationAuditResult((error,), ())
    graph = _Graph(roster)
    errors = list(_namespace_errors(graph, spec))
    if errors:
        return AllocationAuditResult(tuple(errors), ())
    expected = set(_required_slots(spec))
    seen = set()
    uses = defaultdict(list)
    valid = []
    for p in sorted(assignment):
        if p.slot not in expected:
            errors.append(f"{p.slot}: unexpected slot")
            continue
        if p.slot in seen:
            errors.append(f"{p.slot}: duplicate slot")
        seen.add(p.slot)
        problems = tuple(_block_errors(p, graph, roster, spec))
        errors.extend(f"{p.slot} {p.lineage}: {msg}" for msg in problems)
        if not problems:
            uses[graph.root[p.lineage]].append(p.slot)
            valid.append(p)
    errors.extend(f"{slot}: missing slot" for slot in sorted(expected - seen))
    for p, q in combinations(valid, 2):
        errors.extend(f"{p.slot} {p.lineage} / {q.slot} {q.lineage}: {msg}"
                      for msg in _pair_errors(p, q, graph, spec))
    return AllocationAuditResult(tuple(errors), tuple((k, tuple(uses[k])) for k in sorted(uses)))


class _IncompleteSearch(Exception):
    """The next placement would exceed the shared search budget."""


class _Search:
    """Finite search over whole offers. A missing offer cannot be synthesized."""

    def __init__(self, graph: _Graph, roster: Roster, spec: AllocationSpec,
                 max_search_nodes: int | None = None):
        self.graph = graph
        self.spec = spec
        self.remaining_nodes = max_search_nodes
        self.slots = _required_slots(spec)
        self.domains = {s: [] for s in self.slots}
        for p in sorted(graph.blocks):
            if p.slot in self.domains and not any(_block_errors(p, graph, roster, spec)):
                self.domains[p.slot].append(p)
        self.compatibility = {}
        self.cliques = [exclusive_lower_bound(spec, spec.mode)]
        self.capacity = {}
        protected = _protected_slots(spec)
        for f in range(1, spec.groups + 1):
            evaluations = range(1, spec.groups + 1) if spec.mode == Mode.STRICT_GLOBAL_DISJOINT else (f,)
            self.cliques.append(protected + tuple(Slot(role, f) for role in FIT)
                                + tuple(Slot(Role.EVAL, i) for i in evaluations))

    def compatible(self, p: Placement, q: Placement) -> bool:
        key = (p, q) if p < q else (q, p)
        if key not in self.compatibility:
            self.compatibility[key] = not any(_pair_errors(p, q, self.graph, self.spec))
        return self.compatibility[key]

    def find(self, slots: tuple[Slot, ...]) -> Assignment | None:
        # A spare outside the offered domains cannot fill a deficient clique.
        for clique in self.cliques:
            active = [s for s in clique if s in slots]
            roots = frozenset(self.graph.root[p.lineage] for s in active for p in self.domains[s])
            if roots not in self.capacity:
                self.capacity[roots] = len(self.graph.maximum(roots))
            if self.capacity[roots] < len(active):
                return None

        def extend(domains):
            if not domains:
                return ()
            slot = min(domains, key=lambda s: len(domains[s]))
            for p in domains[slot]:
                if self.remaining_nodes is not None:
                    if self.remaining_nodes == 0:
                        raise _IncompleteSearch
                    self.remaining_nodes -= 1
                remaining = {}
                for other, options in domains.items():
                    if other != slot:
                        choices = [q for q in options if self.compatible(p, q)]
                        if not choices:
                            break
                        remaining[other] = choices
                else:
                    suffix = extend(remaining)
                    if suffix is not None:
                        return (p,) + suffix
            return None

        return extend({s: self.domains[s] for s in slots})

    def minimal_failure(self, slots: tuple[Slot, ...]) -> FailingSubset:
        # Feasibility is downward closed under projection onto a subset of demands.
        core = slots
        witnesses = {}
        for slot in slots:
            smaller = tuple(s for s in core if s != slot)
            solution = self.find(smaller)
            if solution is None:
                core = smaller
            else:
                witnesses[slot] = solution
        candidates = {self.graph.root[p.lineage] for s in core for p in self.domains[s]}
        alpha = len(self.graph.maximum(candidates))
        clique = all(_exclusive(a, b, self.spec) for a, b in combinations(core, 2))
        kind = "HALL_CLASS_DEFICIT" if clique and alpha < len(core) else "SIMULTANEOUS_SLOT_DEFICIT"
        deletions = tuple((s, tuple(p for p in witnesses[s] if p.slot in core)) for s in core)
        return FailingSubset(core, tuple(sorted(candidates)), alpha, kind, deletions)


def check_capacity_feasibility(roster: Roster, spec: AllocationSpec, *,
                               max_search_nodes: int | None = None) -> CapacityFeasibilityReport:
    """Decide capacity, counting attempted placements across search and certificate construction."""
    if max_search_nodes is not None and (type(max_search_nodes) is not int or max_search_nodes < 0):
        raise ValueError("max_search_nodes must be a nonnegative integer or None")
    error = _structure_error(roster) if _canonical_spec(spec) else "invalid allocation design"
    if error:
        return CapacityFeasibilityReport(
            Roster.label, (), (), (), 0, 0, 0,
            None, AllocationAuditResult((error,), ()), None, invalid_input=True,
        )
    graph = _Graph(roster)
    classes = tuple(tuple(sorted(v)) for v in graph.members.values())
    excluded = tuple(sorted(graph.excluded))
    errors = tuple(_namespace_errors(graph, spec))
    if errors:
        return CapacityFeasibilityReport(
            roster.label, classes, excluded, (), 0, 0, 0,
            None, AllocationAuditResult(errors, ()), None, invalid_input=True,
        )
    strict = exclusive_lower_bound(spec, Mode.STRICT_GLOBAL_DISJOINT)
    cross = exclusive_lower_bound(spec, Mode.ISOLATED_CROSS_FIT)
    required = strict if spec.mode == Mode.STRICT_GLOBAL_DISJOINT else cross
    maximum = graph.maximum()
    assignment = audit = certificate = None
    search = _Search(graph, roster, spec, max_search_nodes)
    try:
        if len(maximum) < len(required):
            certificate = search.minimal_failure(required[:len(maximum) + 1])
        else:
            assignment = search.find(search.slots)
            if assignment is None:
                certificate = search.minimal_failure(search.slots)
    except _IncompleteSearch:
        # An interrupted branch proves neither a deficit nor a complete witness.
        assignment = certificate = None
    if assignment is not None:
        audit = verify_allocation(roster, assignment, spec)
        if not audit.valid:
            raise AssertionError(audit.violations)
    return CapacityFeasibilityReport(
        roster.label, classes, excluded, maximum, len(strict), len(cross), len(required),
        assignment, audit, certificate,
    )


@dataclass(frozen=True)
class NecessaryBound:
    slots: tuple[Slot, ...]
    usable_independent_classes: int

    @property
    def required_classes(self) -> int:
        return len(self.slots)

    @property
    def impossible(self) -> bool:
        return self.usable_independent_classes < self.required_classes


def turn16_bounds(roster: Roster) -> tuple[NecessaryBound, NecessaryBound]:
    """Alternative §2 relaxations, granting unlimited native supply to each usable class."""
    error = _structure_error(roster)
    if error:
        raise ValueError(error)
    alpha = len(_Graph(roster).maximum())
    common = tuple(Slot(role, 1) for role in FIT) + tuple(
        Slot(Role.TRANSITION_NEUTRAL_RESERVE, i) for i in (1, 2)
    )
    global_eval = tuple(Slot(Role.EVAL, i) for i in range(1, 6))
    single_fold = (Slot(Role.EVAL, 1),) + tuple(Slot(Role.K2_FRESH_UTILITY, i) for i in (1, 2))
    witnesses = tuple(Slot(Role.K0_WITNESS_GROUP, i) for i in (1, 2, 3))
    return (NecessaryBound(common + global_eval, alpha),
            NecessaryBound(common + single_fold + witnesses, alpha))


def _invented_lineage(name: str, slots: tuple[Slot, ...], spec: AllocationSpec) -> Lineage:
    """Distinct fictitious releases and canonical positions for each offered block."""
    revisions = []
    blocks = []
    spacing = spec.embargo_days + 2
    order = sorted(_required_slots(spec), key=lambda s: (_stage(s), s))
    for slot in sorted(slots, key=order.index):
        prefix = f"{name}/{slot}"
        day = (1 + order.index(slot)) * 4 * spacing
        count = _clients_required(slot, spec)
        keys = []
        for offset in range(min(count, 2)):
            key = f"{prefix}/r{offset}"
            revisions.append(Revision(key, day + offset, revisions[-1].key if revisions else None))
            keys.append(key)
        evaluation = slot.role == Role.EVAL
        blocks.append(Block(
            slot, tuple(f"{prefix}/c{i}" for i in range(count)), tuple(keys),
            day + 1, day + 1 + spacing, frozenset({f"{prefix}/component"}),
            (CONDITIONS,) * spec.bases_per_group if evaluation else (),
            spec.natural_per_group if evaluation else 0,
            int(slot.role == Role.K0_WITNESS_GROUP and slot.index <= 2),
        ))
    if len(revisions) == 1:
        revisions.insert(0, Revision(f"{name}/ancestor", 0, None))
        revisions[1] = Revision(revisions[1].key, revisions[1].day, revisions[0].key)
    return Lineage(name, tuple(revisions), tuple(blocks))


def hypothetical_sizing_witness(spec: AllocationSpec) -> tuple[Roster, Assignment]:
    """Construct an upper bound independently of search. No row denotes an actual lead."""
    if not _canonical_spec(spec):
        raise ValueError("invalid allocation design")
    names = {
        Role.K0_WITNESS_GROUP: "W", Role.TWIN_IMPOSSIBLE_ROSTER: "I",
        Role.TWIN_RESOLVABLE_ROSTER: "R", Role.TRANSITION_NEUTRAL_RESERVE: "T",
        Role.TRANSITION_PAID_REDISCOVERY: "P", Role.CORRUPTION_GENERATOR: "C",
        Role.K2_FRESH_UTILITY: "U",
    }
    offers = defaultdict(list)
    for slot in _protected_slots(spec):
        offers[names[slot.role] + str(slot.index)].append(slot)

    # Put the two preregistered causal folds three positions apart in the cycle.
    first, second = spec.causal_folds
    cycle = [i for i in range(1, max(6, spec.groups) + 1) if i not in spec.causal_folds]
    cycle.insert(0, first)
    cycle.insert(3, second)
    for f in range(1, spec.groups + 1):
        offers[f"F{f}"].append(Slot(Role.EVAL, f))
        if spec.mode == Mode.ISOLATED_CROSS_FIT:
            start = cycle.index(f) + 1
            fitted = [cycle[(start + i) % len(cycle)] for i in range(4)]
        else:
            fitted = list(range(spec.groups + 1, spec.groups + 5))
            if f == second:
                fitted = fitted[2:] + fitted[:2]
        for i, role in zip(fitted, (Role.D1, Role.D2, Role.CAL, Role.NESTED_TUNING)):
            offers[f"F{i}"].append(Slot(role, f))

    roster = Roster(
        tuple(_invented_lineage(name, tuple(slots), spec) for name, slots in offers.items()),
        isolated_fits=True, isolated_views=True, fixed_chain_settings=True, k2_sealed=True,
        exposure_prefix_complete=True, label=HYPOTHETICAL_SIZING_WITNESS_ONLY,
    )
    assignment = tuple(Placement(slot, name) for name, slots in offers.items() for slot in slots)
    return roster, assignment


def fcc_static_roster() -> Roster:
    """Turn 16 graph premises only. No regional client inventory or tuple selection."""
    rows = tuple(Lineage(
        name, (Revision(name + "/old", 1, None), Revision(name + "/new", 2, name + "/old")),
        (), quarantined=name == "region_08",
    ) for name in (f"region_{i:02d}" for i in range(1, 13)))
    return Roster(rows, incompatibility_edges=(
        ("region_01", "region_08"), ("region_04", "region_08"), ("region_07", "region_12"),
    ), label="FCC_STATIC_UPPER_BOUND_ONLY")
