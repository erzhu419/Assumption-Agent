"""Independent, chronological replay of declared paper allocations.

Only the input data types are shared with the allocator. The digest commits to
the declarations and chosen schedule. It cannot authenticate their provenance.
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass
from hashlib import sha256

from .lineage_role_allocation import (
    AllocationSpec, Assignment, Block, DependencyEdge, Lineage, Mode, Placement, Revision, Role, Roster, Slot,
)


@dataclass(frozen=True)
class StageTrace:
    """Counts of distinct disclosed identifiers on each side of a stage."""

    stage: int
    placements: Assignment
    exposed_before: int
    exposed_after: int


@dataclass(frozen=True)
class OracleAuditResult:
    """Noncanonical declarations cannot bind a digest, even if a schedule is feasible."""

    valid: bool
    violations: tuple[str, ...]
    binding_digest: str
    stage_trace: tuple[StageTrace, ...]


def _schedule(spec: AllocationSpec) -> dict[Slot, tuple[int, int]]:
    """Reconstruct the required stages and client counts from design parameters."""
    plan = {
        Slot(Role.K0_WITNESS_GROUP, i): (0, 2 * pairs)
        for i, pairs in enumerate(spec.k0_split, 1)
    }
    plan.update({
        Slot(Role.TWIN_IMPOSSIBLE_ROSTER, 1): (0, 20),
        Slot(Role.TWIN_RESOLVABLE_ROSTER, 1): (0, 20),
        Slot(Role.TRANSITION_NEUTRAL_RESERVE, 1): (0, 2),
        Slot(Role.TRANSITION_NEUTRAL_RESERVE, 2): (0, 2),
        Slot(Role.CORRUPTION_GENERATOR, 1): (0, spec.groups * spec.bases_per_group),
        Slot(Role.TRANSITION_PAID_REDISCOVERY, 1): (1, 2),
        Slot(Role.K2_FRESH_UTILITY, 1): (2, 1),
        Slot(Role.K2_FRESH_UTILITY, 2): (3, 1),
        Slot(Role.TRANSITION_PAID_REDISCOVERY, 2): (4, 2),
    })
    streams = spec.bases_per_group + spec.natural_per_group
    for fold in range(1, spec.groups + 1):
        plan[Slot(Role.CAL, fold)] = (5, 1)
        plan[Slot(Role.NESTED_TUNING, fold)] = (6, 1)
        plan[Slot(Role.D1, fold)] = (7, 2 * streams)
        plan[Slot(Role.D2, fold)] = (8, 2 * streams)
        plan[Slot(Role.EVAL, fold)] = (9, streams)
    return plan


def _identifier(key):
    return type(key) is str and bool(key) and key.strip() == key


def _canonical_revision(record):
    if type(record) is not Revision:
        return False
    fields = vars(record)
    return (_identifier(fields.get("key")) and type(fields.get("day")) is int
            and "parent" in fields and (fields["parent"] is None or _identifier(fields["parent"])))


def _chain_valid(revisions):
    if len(revisions) < 2:
        return False
    seen = set()
    parent = day = None
    for rev in revisions:
        if rev.key in seen or rev.parent != parent or (day is not None and rev.day <= day):
            return False
        seen.add(rev.key)
        parent, day = rev.key, rev.day
    return True


def _missing_pair(block):
    return (block.slot.role in (Role.K0_WITNESS_GROUP, Role.TRANSITION_NEUTRAL_RESERVE,
                                Role.TRANSITION_PAID_REDISCOVERY, Role.D1)
            and len(block.revisions) < 2)


class _Declarations:
    """Index the entire supply before considering any requested placements."""

    def __init__(self, roster, spec, errors):
        rows = {row.name: row for row in roster.lineages}
        if len(rows) != len(roster.lineages) or not all(map(_identifier, rows)):
            errors.append("ambiguous lineage names")
        adjacent = {name: set() for name in rows}
        invalid = set()
        release_owner = {}
        declarers = defaultdict(set)
        metadata = {}
        inconsistent = set()
        releases, clients, components = set(), set(), set()
        self.offers = {}
        invalid_ledgers = set()
        self.days = defaultdict(dict)
        self.prior = set()
        self.contents = defaultdict(set)
        self.eval_claims = defaultdict(set)
        identities = defaultdict(set)
        malformed = set()
        for row in roster.lineages:
            name = row.name
            if type(row.prior_exposures) is not frozenset or not all(map(_identifier, row.prior_exposures)):
                errors.append(f"{name}: invalid exposure prefix")
            else:
                self.prior.update(row.prior_exposures)
            if row.rejected is not False or row.quarantined is not False:
                invalid.add(name)
            # Keep identifiable releases in the closure even on malformed rows.
            declared = row.revisions if type(row.revisions) in (tuple, list) else ()
            revisions = tuple(filter(_canonical_revision, declared))
            if type(row.revisions) is not tuple or len(revisions) != len(declared):
                errors.append(f"{name}: invalid revision declaration")
                malformed.add(name)
            elif not _chain_valid(revisions):
                malformed.add(name)
            for rev in declared:
                for key in (getattr(rev, "key", None), getattr(rev, "parent", None)):
                    if not _identifier(key):
                        continue
                    releases.add(key)
                    identities[name].add(key)
                    other = release_owner.setdefault(key, name)
                    adjacent[name].add(other)
                    adjacent[other].add(name)
            for rev in revisions:
                declarers[rev.key].add(name)
                self.days[name][rev.key] = rev.day
                value = (rev.day, rev.parent)
                if metadata.setdefault(rev.key, value) != value:
                    inconsistent.add(rev.key)
            for block in row.blocks:
                key = block.slot, name
                if key in self.offers:
                    errors.append(f"{block.slot} {name}: duplicate offer")
                self.offers[key] = block
                for values, kind, ledger in (
                    (block.clients, tuple, clients), (block.components, frozenset, components),
                    (block.revisions, tuple, releases),
                ):
                    if type(values) is not kind or not all(map(_identifier, values)):
                        errors.append(f"{block.slot} {name}: invalid identifier ledger")
                        invalid_ledgers.add(key)
                        continue
                    ledger.update(values)
                    self.contents[key].update(values)
                if block.slot.role == Role.EVAL:
                    # The reference retains the declaring row, its occupied
                    # revisions and the dates of this particular offer.
                    for identifier in self.contents[key]:
                        self.eval_claims[identifier].add(key)

        for key in inconsistent:
            malformed.update(declarers[key])
        if rows.keys() & (releases | clients | components):
            errors.append("CROSS_FIELD_LINEAGE_NAME_COLLISION")
        if releases & (clients | components) or clients & components:
            errors.append("cross-field client, release or component collision")
        for edge in roster.dependencies:
            if edge.left not in rows or edge.right not in rows:
                errors.append("unknown dependency endpoint")
                continue
            adjacent[edge.left].add(edge.right)
            adjacent[edge.right].add(edge.left)
            if edge.resolved is not True or not _identifier(edge.reason):
                invalid.update((edge.left, edge.right))

        self.owner = {}
        self.members = defaultdict(set)
        self.identity = defaultdict(set)
        self.history = defaultdict(set)
        self.identifiers = defaultdict(set)
        for root in sorted(rows):
            if root in self.owner:
                continue
            queue = deque([root])
            self.owner[root] = root
            while queue:
                name = queue.popleft()
                self.members[root].add(name)
                self.identity[root].add(name)
                self.identity[root].update(identities[name])
                if rows[name].prior_exposures:
                    self.history[root].add(name)
                for neighbor in adjacent[name]:
                    if neighbor not in self.owner:
                        self.owner[neighbor] = root
                        queue.append(neighbor)
            self.identifiers[root].update(self.identity[root])
        for key, identifiers in self.contents.items():
            self.identifiers[self.owner[key[1]]].update(identifiers)

        self.excluded = {self.owner[name] for name in invalid | malformed}
        self.conflicts = set()
        for left, right in roster.incompatibility_edges:
            if left not in rows or right not in rows:
                errors.append("unknown conflict endpoint")
                continue
            a, b = self.owner[left], self.owner[right]
            if a == b:
                self.excluded.add(a)
            self.conflicts.add(frozenset((a, b)))

        # Include dormant claims from every declaring row, even if excluded.
        owned = {root: ids.copy() for root, ids in self.identity.items()}
        for identifier, claims in sorted(self.eval_claims.items()):
            owners = {self.owner[name] for _, name in claims}
            if len(owners) > 1:
                errors.append(f"AMBIGUOUS_EVAL_OWNERSHIP: {identifier}")
            for root in owners:
                owned[root].add(identifier)
        self.eval_ownership = {root: frozenset(ids) for root, ids in owned.items()}

        # Each client inherits the offer's ordered releases. The first release
        # gives its first availability, while decision_day can vary by offer.
        bindings = {}
        for key, block in sorted(self.offers.items()):
            slot, name = key
            # A broken release ledger cannot erase an identifiable client claim.
            native = (set(filter(_identifier, block.clients))
                      if type(block.clients) in (tuple, list, set, frozenset) else set())
            ledger = None
            if (key not in invalid_ledgers and name not in malformed and native
                    and block.components and len(native) == len(block.clients)):
                ledger = self._manifest(name, block)
            # Only Eval offers must clear the embargo before placement.
            if slot.role == Role.EVAL and (
                    ledger is None or not self.available(name, block, spec.embargo_days)):
                errors.append(f"{slot} {name}: invalid Eval ownership or availability")
                ledger = None
            for client in native:
                owner, manifest = bindings.setdefault(client, (self.owner[name], ledger))
                if owner != self.owner[name]:
                    errors.append(f"AMBIGUOUS_CLIENT_OWNERSHIP: {client}")
                if ledger is None or manifest != ledger:
                    errors.append(f"INCONSISTENT_CLIENT_PROVENANCE: {client}")

    def _manifest(self, name, block):
        """Bind each occupied release to its day on the declaring row."""
        if not 1 <= len(block.revisions) <= len(block.clients):
            return None
        releases = []
        for key in block.revisions:
            day = self.days[name].get(key)
            if type(day) is not int or (releases and day <= releases[-1][1]):
                return None
            releases.append((key, day))
        return tuple(releases)

    def available(self, name, block, embargo):
        """Check the schedule against the already ordered manifest."""
        return (type(block.last_input_day) is int and type(block.decision_day) is int
                and self.days[name][block.revisions[-1]] <= block.last_input_day
                and block.decision_day > block.last_input_day + embargo)


def _binding(roster, spec, plan, data, assignment):
    """Normalize unordered inputs, retaining all ordered manifests and chains."""
    # An unused offer can have an invalid schedule. JSON may erase a day
    # subclass or fail to encode it, so leave that roster unbound.
    if any(type(block.last_input_day) is not int or type(block.decision_day) is not int
           for block in data.offers.values()):
        return ""

    def encode(value):
        if isinstance(value, (set, frozenset)):
            return sorted(value, key=str)
        return vars(value)

    rows = [dict(vars(row), blocks=sorted(row.blocks, key=lambda b: b.slot))
            for row in sorted(roster.lineages, key=lambda r: r.name)]
    edges = sorted((*sorted((e.left, e.right)), e.reason, e.resolved) for e in roster.dependencies)
    conflicts = sorted(sorted(edge) for edge in roster.incompatibility_edges)
    manifest = {
        "arena_label": roster.label,
        "design": spec,
        "slots": sorted(plan.items()),
        "closed_classes": sorted(sorted(group) for group in data.members.values()),
        "excluded_classes": sorted(data.excluded),
        "prior_exposure_count": len(data.prior),
        "roster": dict(vars(roster), lineages=rows, dependencies=edges, incompatibility_edges=conflicts),
        "assignment": sorted(assignment),
    }
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":"), default=encode)
    return sha256(raw.encode("utf-8")).hexdigest()


def _offer_issues(placement, stage, quota, roster, spec, data):
    slot, name = placement.slot, placement.lineage
    key = slot, name
    block = data.offers[key]
    if data.owner[name] in data.excluded:
        yield "excluded class"
    if stage >= 5:
        if roster.isolated_fits is not True:
            yield "fit isolation unverified"
        if slot.index in spec.causal_folds and roster.fixed_chain_settings is not True:
            yield "causal settings not fixed"
    if stage >= 4 and roster.k2_sealed is not True:
        yield "K2 unsealed"
    if slot.role in (Role.K2_FRESH_UTILITY, Role.EVAL) and roster.exposure_prefix_complete is not True:
        yield "incomplete exposure history"
    if len(block.clients) != quota or len(set(block.clients)) != quota or not block.components:
        yield "invalid native client quota or component manifest"
        return
    if not data.available(name, block, spec.embargo_days):
        yield "invalid occupied releases or embargo"
    if _missing_pair(block):
        yield "missing old/new releases"
    if slot.role == Role.K0_WITNESS_GROUP:
        minimum = 1 if slot.index <= 2 else 0
        if (type(block.unmodified_pairs) is not int
                or not minimum <= block.unmodified_pairs <= quota // 2):
            yield "invalid unmodified K0 pair count"
    if slot.role == Role.EVAL:
        if (roster.isolated_views is not True or type(block.views) is not tuple
                or block.views != (("Valid", "Scope", "Corrupt", "None"),) * spec.bases_per_group
                or type(block.natural_streams) is not int
                or block.natural_streams != spec.natural_per_group):
            yield "invalid matched views or natural streams"
    elif not data.contents[key].isdisjoint(data.eval_claims):
        yield "use of a frozen Eval identifier"


def _class_issues(placement, used, plan, spec, data):
    """Check a new use against the classes and folds already occupied."""
    slot, name = placement.slot, placement.lineage
    root = data.owner[name]
    if any(frozenset((root, other)) in data.conflicts for other in used):
        yield "incompatible closed classes"
    for previous in used.get(root, ()):
        earlier = previous.slot
        if plan[earlier][0] < 5:
            yield "protected class reused"
        elif earlier.index == slot.index:
            yield "within-fold reuse"
        elif earlier.role == Role.EVAL:
            yield "repeated Eval class"
        elif (earlier.index in spec.causal_folds and slot.index in spec.causal_folds
              and plan[earlier][0] >= 7 and plan[slot][0] >= 7):
            yield "causal chain reuse"
        elif slot.role == Role.EVAL:
            if spec.mode == Mode.STRICT_GLOBAL_DISJOINT:
                yield "strict Eval class reused"
                continue
            fit = data.offers[earlier, previous.lineage]
            evaluation = data.offers[slot, name]
            chain = data.days[name]
            if (fit.revisions[-1] not in chain or fit.decision_day >= chain[evaluation.revisions[0]]
                    or fit.decision_day + spec.embargo_days >= evaluation.decision_day):
                yield "unproved train-to-Eval ancestry or embargo"


def oracle_verify_allocation(roster: Roster, assignment: Assignment,
                             spec: AllocationSpec) -> OracleAuditResult:
    """Replay declarations in simultaneous stages, without searching for repairs."""
    if (type(roster) is not Roster or type(roster.lineages) is not tuple
            or type(roster.dependencies) is not tuple
            or any(type(edge) is not DependencyEdge for edge in roster.dependencies)
            or any(type(row) is not Lineage or type(row.blocks) is not tuple for row in roster.lineages)
            or any(type(block) is not Block or type(block.slot) is not Slot
                   for row in roster.lineages for block in row.blocks)):
        return OracleAuditResult(False, ("invalid declaration type",), "", ())
    if type(assignment) is not tuple:
        return OracleAuditResult(False, ("NONCANONICAL_DECLARATION_TYPE: Assignment",), "", ())
    for placement in assignment:
        if (type(placement) is not Placement or type(vars(placement).get("slot")) is not Slot
                or type(vars(placement).get("lineage")) is not str):
            return OracleAuditResult(False, ("NONCANONICAL_DECLARATION_TYPE: Placement",), "", ())
    errors = []
    plan = _schedule(spec)
    data = _Declarations(roster, spec, errors)
    if errors:
        # A malformed declaration cannot bind a schedule. In particular, vars()
        # could serialize an imitation revision exactly like a canonical one.
        return OracleAuditResult(False, tuple(sorted(errors)), "", ())
    batches = defaultdict(list)
    missing = set(plan)
    for placement in sorted(assignment):
        slot = placement.slot
        if slot not in plan:
            errors.append(f"{slot}: unexpected slot")
        elif slot not in missing:
            errors.append(f"{slot}: duplicate slot")
        else:
            missing.remove(slot)
            batches[plan[slot][0]].append(placement)
    errors.extend(f"{slot}: missing slot" for slot in sorted(missing))

    trace = []
    cumulative_exposed = set(data.prior)
    used = defaultdict(list)
    # Protected decisions are predecessors of every fold. Other decisions
    # constrain only their own fold. A batch cannot depend on its own results.
    decisions = defaultdict(list)
    for stage in range(10):
        disclosed = set()
        completed = []
        for placement in batches[stage]:
            slot, name = placement.slot, placement.lineage
            key = slot, name
            label = f"{slot} {name}"
            if key not in data.offers:
                errors.append(f"{label}: missing offer")
                continue
            issues = tuple(_offer_issues(placement, stage, plan[slot][1], roster, spec, data))
            if issues:
                errors.extend(f"{label}: {issue}" for issue in issues)
                continue

            root = data.owner[name]
            contents = data.contents[key]
            if not contents.isdisjoint(cumulative_exposed) or not contents.isdisjoint(disclosed):
                errors.append(f"{label}: prior or simultaneous client, revision or component use")
            if slot.role == Role.K2_FRESH_UTILITY and (
                    data.history[root] or not cumulative_exposed.isdisjoint(data.identifiers[root])):
                errors.append(f"{label}: K2 first use lost in closed lineage")
            if stage < 5 or slot.role == Role.EVAL:
                # Only isolated Eval may follow scheduled fits in its own class.
                # Each such fit must separately prove its ancestry below.
                cross_fit = slot.role == Role.EVAL and spec.mode == Mode.ISOLATED_CROSS_FIT
                history = data.prior if cross_fit else cumulative_exposed
                protected = data.eval_ownership[root] if slot.role == Role.EVAL else data.identity[root]
                if not history.isdisjoint(protected):
                    errors.append(f"{label}: prior class exposure")
            errors.extend(f"{label}: {issue}" for issue in _class_issues(placement, used, plan, spec, data))
            used[root].append(placement)

            block = data.offers[key]
            latest = max(decisions[None] + decisions[slot.index], default=None)
            if latest is not None and (latest > block.last_input_day
                                       or latest + spec.embargo_days >= block.decision_day):
                errors.append(f"{label}: predecessor unavailable or under embargo")
            completed.append((None if stage < 5 else slot.index, block.decision_day))
            disclosed.update(contents)
            disclosed.update((name, root))

        before = len(cumulative_exposed)
        cumulative_exposed.update(disclosed)
        trace.append(StageTrace(stage, tuple(batches[stage]), before, len(cumulative_exposed)))
        for fold, day in completed:
            decisions[fold].append(day)

    digest = _binding(roster, spec, plan, data, assignment)
    return OracleAuditResult(not errors, tuple(errors), digest, tuple(trace))
