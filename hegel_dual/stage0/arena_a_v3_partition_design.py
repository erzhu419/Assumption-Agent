"""Arena A v3.0 DESIGN_ONLY. Verify invented parent metadata entirely in memory.

Identifiers are globally scoped. The caller supplies the complete synthetic
dependency relation. No graph calculation can attest to an omitted dependency.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations
from math import comb
from types import MappingProxyType

from . import CostPlan
from .k0_admission import CrossingPower, prospective_crossing_power


EDGE_REASONS = frozenset({
    "physical_device_or_rig", "physical_site_or_farm", "common_shock_block",
    "acquisition_campaign", "shared_calibration_fit", "overlapping_window",
    "derived_lineage", "duplicate_record",
})
VIEWS = MappingProxyType({
    "K0_C0_WITNESS_VIEW": ("witness",),
    "CONFIRMATION_STAT_VIEW": ("confirmation",),
    "ADAPTIVE_DISCOVERY_VIEW": ("adaptive_r1", "adaptive_r2", "nested_tuning"),
    "UNSEEN_EVAL_VIEW": ("unseen_eval",),
})
ROLES = tuple(role for view in VIEWS.values() for role in view)
_PRECEDENCE = (
    ("witness", "adaptive_r1"), ("calibration", "adaptive_r1"),
    ("adaptive_r1", "adaptive_r2"), ("adaptive_r2", "unseen_eval"),
    ("nested_tuning", "unseen_eval"),
)
K_MIN = 8
CONFIRMATION_PLAN = CostPlan(budget=25, fixed_cost=1, probe_cost=2)
_FEASIBLE = "V3_DESIGN_FEASIBLE"
_TOO_FEW = "STOP_INSUFFICIENT_INDEPENDENT_COMPONENTS"
_NO_ALLOCATION = "STOP_NO_SIMULTANEOUS_ALLOCATION"


def _identifier(value: str) -> bool:
    return type(value) is str and bool(value) and value.strip() == value


def _check_ids(ids: tuple[str, ...], *, allow_empty: bool = False) -> None:
    if (type(ids) is not tuple or (not ids and not allow_empty) or not all(map(_identifier, ids))
            or len(set(ids)) != len(ids)):
        raise ValueError("expected distinct, nonempty immutable identifiers")


@dataclass(frozen=True, slots=True)
class ParentUnitSpec:
    """An acquisition parent with core IDs first, then challenge IDs. Times are days."""

    unit_id: str
    core_rows: int
    challenge_rows: int
    min_time: int
    max_time: int
    row_ids: tuple[str, ...]

    def __post_init__(self):
        _check_ids(self.row_ids)
        if (not _identifier(self.unit_id)
                or any(type(n) is not int for n in (
                    self.core_rows, self.challenge_rows, self.min_time, self.max_time))
                or min(self.core_rows, self.challenge_rows) < 0
                or self.core_rows + self.challenge_rows != len(self.row_ids)
                or self.min_time > self.max_time):
            raise ValueError("inconsistent parent metadata")


@dataclass(frozen=True, slots=True)
class DependencyEdge:
    left: str
    right: str
    reason: str


@dataclass(frozen=True, slots=True)
class ProjectDesignSpec:
    project_id: str
    source_ids: tuple[str, ...]
    units: tuple[ParentUnitSpec, ...]
    edges: tuple[DependencyEdge, ...] = ()
    temporal: bool = False
    lag_embargo_days: int = 0
    requires_calibration_pool: bool = False
    exclusive_groups: tuple[str, ...] = ()

    def __post_init__(self):
        _check_ids(self.source_ids)
        _check_ids(self.exclusive_groups, allow_empty=True)
        if (not _identifier(self.project_id)
                or type(self.units) is not tuple or type(self.edges) is not tuple
                or any(type(u) is not ParentUnitSpec for u in self.units)
                or any(type(e) is not DependencyEdge for e in self.edges)
                or type(self.temporal) is not bool or type(self.requires_calibration_pool) is not bool
                or type(self.lag_embargo_days) is not int or self.lag_embargo_days < 0
                or self.lag_embargo_days and not self.temporal):
            raise ValueError("inconsistent project metadata")


@dataclass(frozen=True, slots=True)
class ParentComponent:
    unit_ids: tuple[str, ...]
    row_ids: tuple[str, ...]
    core_rows: int
    challenge_rows: int
    min_time: int
    max_time: int
    edge_reasons: tuple[str, ...]

    @property
    def component_id(self) -> str:
        return self.unit_ids[0]

    @property
    def unit_count(self) -> int:
        return len(self.unit_ids)

    @property
    def has_core_and_challenge(self) -> bool:
        return min(self.core_rows, self.challenge_rows) > 0

    @property
    def capacity(self) -> tuple[int, ...]:
        return 1, self.core_rows, self.challenge_rows, int(self.has_core_and_challenge)


def _connected(nodes, neighbors):
    """Yield sorted components, including isolated nodes, in canonical order."""
    unseen = set(nodes)
    for start in sorted(unseen):
        if start not in unseen:
            continue
        stack, members = [start], []
        unseen.remove(start)
        while stack:
            node = stack.pop()
            members.append(node)
            for other in neighbors[node]:
                if other in unseen:
                    unseen.remove(other)
                    stack.append(other)
        yield tuple(sorted(members))


def _edge_keys(edges):
    """Reject repeated declarations within one candidate, including reversals."""
    seen = set()
    for edge in edges:
        if (type(edge) is not DependencyEdge or not _identifier(edge.reason)
                or edge.reason not in EDGE_REASONS):
            raise ValueError("unknown dependency reason")
        a, b = edge.left, edge.right
        if not _identifier(a) or not _identifier(b) or a == b:
            raise ValueError("invalid dependency endpoints")
        key = (min(a, b), max(a, b), edge.reason)
        if key in seen:
            raise ValueError("duplicate undirected edge")
        seen.add(key)
    return seen


def _component(group, min_time, max_time, edge_reasons):
    return ParentComponent(
        tuple(u.unit_id for u in group), tuple(row for u in group for row in u.row_ids),
        sum(u.core_rows for u in group), sum(u.challenge_rows for u in group),
        min_time, max_time, edge_reasons,
    )


def _global_component_index(
    declarations: Iterable[tuple[Iterable[ParentUnitSpec], Iterable[DependencyEdge]]],
) -> dict[str, ParentComponent]:
    """Close every parent and edge declaration before screening any candidate."""
    parents, rows, links = {}, set(), set()
    for units, edges in declarations:
        local_ids = set()
        for unit in units:
            if type(unit) is not ParentUnitSpec or unit.unit_id in local_ids:
                raise ValueError("invalid parent or duplicate unit ownership")
            local_ids.add(unit.unit_id)
            if unit.unit_id in parents:
                if parents[unit.unit_id] != unit:
                    raise ValueError("inconsistent alias parent metadata")
                continue
            if not rows.isdisjoint(unit.row_ids):
                raise ValueError("duplicate row ownership across distinct parent units")
            parents[unit.unit_id] = unit
            rows.update(unit.row_ids)
        links.update(_edge_keys(edges))

    neighbors, reasons = defaultdict(set), defaultdict(set)
    for a, b, reason in links:
        if a not in parents or b not in parents:
            raise ValueError("invalid dependency endpoints")
        neighbors[a].add(b)
        neighbors[b].add(a)
        reasons[a].add(reason)

    index = {}
    for ids in _connected(parents, neighbors):
        group = tuple(parents[name] for name in ids)
        component = _component(
            group, min(u.min_time for u in group), max(u.max_time for u in group),
            tuple(sorted({r for name in ids for r in reasons[name]})),
        )
        for name in ids:
            index[name] = component
    return index


def _project_components(
    units: Iterable[ParentUnitSpec], index: Mapping[str, ParentComponent],
) -> tuple[ParentComponent, ...]:
    """Count only owned parents, retaining the global time span and reasons."""
    # The first owned ID determines projection order even when the global root is external.
    groups = defaultdict(list)
    for unit in sorted(units, key=lambda u: u.unit_id):
        groups[index[unit.unit_id].component_id].append(unit)
    components = []
    for root, group in groups.items():
        whole = index[root]
        if len(group) == whole.unit_count:
            components.append(whole)
        else:
            components.append(_component(group, whole.min_time, whole.max_time, whole.edge_reasons))
    return tuple(components)


def build_parent_dependency_graph(
    units: Iterable[ParentUnitSpec], edges: Iterable[DependencyEdge], *,
    projects: Iterable[ProjectDesignSpec] = (),
) -> tuple[ParentComponent, ...]:
    """Project closure onto the given units. Supply the full roster for portfolio use."""
    units = tuple(units)
    declarations = [(units, edges)]
    declarations.extend((p.units, p.edges) for p in projects)
    return _project_components(units, _global_component_index(declarations))


@dataclass(frozen=True, slots=True)
class PoolRequirements:
    """One role's floors. A paired component supports both strata individually."""

    min_components: int = 1
    min_core: int = 1
    min_challenge: int = 1
    min_paired: int = 0

    def __post_init__(self):
        if (any(type(n) is not int for n in self.floors)
                or min(self.floors[:3]) < 1 or self.min_paired < 0):
            raise ValueError("invalid role floors")

    @property
    def floors(self) -> tuple[int, ...]:
        return self.min_components, self.min_core, self.min_challenge, self.min_paired


Requirements = PoolRequirements | Mapping[str, PoolRequirements]


def _requirements(spec, requirements):
    roles = ROLES + (("calibration",) if spec.requires_calibration_pool else ())
    if type(requirements) is PoolRequirements:
        return dict.fromkeys(roles, requirements)
    if (not isinstance(requirements, Mapping) or not set(roles) <= set(requirements)
            or set(requirements) - {*ROLES, "calibration"}
            or any(type(v) is not PoolRequirements for v in requirements.values())):
        raise ValueError("missing or invalid role requirements")
    return {role: requirements[role] for role in roles}


@dataclass(frozen=True, slots=True)
class AllocationWitness:
    project_id: str
    status: str
    pools: Mapping[str, tuple[str, ...]]

    def __post_init__(self):
        pools = dict(self.pools)
        for role, ids in pools.items():
            if not _identifier(role):
                raise ValueError("invalid role")
            _check_ids(ids)
        object.__setattr__(self, "pools", MappingProxyType(pools))


def _precedence(spec, roles):
    if not spec.temporal:
        return ()
    return tuple((a, b) for a, b in _PRECEDENCE if a in roles and b in roles)


def _disjoint(groups):
    identities = [
        ({c.component_id for c in group}, {u for c in group for u in c.unit_ids},
         {r for c in group for r in c.row_ids})
        for group in groups
    ]
    return all(a.isdisjoint(b) for x, y in combinations(identities, 2)
               for a, b in zip(x, y, strict=True))


def verify_six_pool_allocation_witness(
    project_spec: ProjectDesignSpec, witness: AllocationWitness, requirements: Requirements,
    *, projects: Iterable[ProjectDesignSpec] = (),
) -> bool:
    """Replay memberships and support bounds with all supplied candidate dependencies."""
    graph = build_parent_dependency_graph(project_spec.units, project_spec.edges, projects=projects)
    floors = _requirements(project_spec, requirements)
    return _verify_allocation(project_spec, witness, floors, graph)


def _verify_allocation(project_spec, witness, floors, graph):
    if (type(witness) is not AllocationWitness or witness.status != _FEASIBLE
            or witness.project_id != project_spec.project_id or witness.pools.keys() != floors.keys()):
        return False
    index = {c.component_id: c for c in graph}
    groups = {}
    for role, ids in witness.pools.items():
        if not ids or len(set(ids)) != len(ids) or not index.keys() >= set(ids):
            return False
        group = groups[role] = tuple(index[name] for name in ids)
        totals = map(sum, zip(*(c.capacity for c in group), strict=True))
        if any(n < floor for n, floor in zip(totals, floors[role].floors, strict=True)):
            return False
    views = [tuple(c for r in roles for c in groups[r]) for roles in VIEWS.values()]
    if not _disjoint(groups.values()) or not _disjoint(views):
        return False
    return all(max(c.max_time for c in groups[a]) + project_spec.lag_embargo_days
               <= min(c.min_time for c in groups[b]) for a, b in _precedence(project_spec, groups))


def _search(spec, components, requirements):
    """Exact depth-first search with suffix bounds and equivalent-state pruning.

    Each step consumes a whole component or skips it. Assignments that reduce
    no deficit can only tighten time constraints, so omitting them is safe.
    """
    roles = tuple(requirements)
    if spec.temporal:
        # Place predecessors first and leave the time-independent cohort until last.
        roles = tuple(r for r in ("witness", "calibration", "adaptive_r1", "adaptive_r2",
                                  "nested_tuning", "unseen_eval", "confirmation") if r in requirements)
    arcs = tuple((roles.index(a), roles.index(b)) for a, b in _precedence(spec, roles))
    needs = tuple(requirements[role].floors for role in roles)
    capacities = [(0, 0, 0, 0)]
    for c in reversed(components):
        capacities.append(tuple(x + y for x, y in zip(capacities[-1], c.capacity, strict=True)))
    capacities.reverse()
    bounds = ((None, None),) * len(roles)
    stack = [(0, needs, bounds, ((),) * len(roles))]
    seen = set()
    while stack:
        i, needs, bounds, assigned = stack.pop()
        if not any(map(any, needs)):
            return dict(zip(roles, assigned, strict=True))
        state = (i, needs, bounds)
        if state in seen:
            continue
        seen.add(state)
        if any(sum(column) > available for column, available in
               zip(zip(*needs, strict=True), capacities[i], strict=True)):
            continue
        c = components[i]
        if spec.temporal and any(upper is not None and upper < c.min_time and any(needs[k])
                                 for k, (_, upper) in enumerate(bounds)):
            continue
        stack.append((i + 1, needs, bounds, assigned))
        for k in reversed(range(len(roles))):
            earliest, latest = bounds[k]
            if ((earliest is not None and c.min_time < earliest)
                    or (latest is not None and c.max_time > latest)):
                continue
            deficit = tuple(max(0, d - n) for d, n in zip(needs[k], c.capacity, strict=True))
            if deficit == needs[k]:
                continue
            limits = list(bounds)
            for a, b in arcs:
                if k == a:
                    lower, upper = limits[b]
                    after = c.max_time + spec.lag_embargo_days
                    limits[b] = (after if lower is None else max(after, lower), upper)
                if k == b:
                    lower, upper = limits[a]
                    before = c.min_time - spec.lag_embargo_days
                    limits[a] = (lower, before if upper is None else min(before, upper))
            remaining, chosen = list(needs), list(assigned)
            remaining[k] = deficit
            chosen[k] += (c.component_id,)
            stack.append((i + 1, tuple(remaining), tuple(limits), tuple(chosen)))
    return None


def allocate_six_pools(
    project_spec: ProjectDesignSpec, requirements: Requirements,
    *, projects: Iterable[ProjectDesignSpec] = (),
) -> AllocationWitness:
    """Allocate intact components, including dependencies from the supplied roster."""
    graph = build_parent_dependency_graph(project_spec.units, project_spec.edges, projects=projects)
    return _allocate(project_spec, _requirements(project_spec, requirements), graph)


def _allocate(project_spec, floors, graph):
    if len(graph) < sum(max(r.min_components, r.min_paired) for r in floors.values()):
        return AllocationWitness(project_spec.project_id, _TOO_FEW, {})
    if project_spec.temporal:
        graph = sorted(graph, key=lambda c: (c.min_time, c.max_time, c.component_id))
    pools = _search(project_spec, graph, floors)
    if pools is None:
        return AllocationWitness(project_spec.project_id, _NO_ALLOCATION, {})
    result = AllocationWitness(project_spec.project_id, _FEASIBLE, pools)
    if not _verify_allocation(project_spec, result, floors, graph):
        raise ValueError("allocation failed independent replay")
    return result


@dataclass(frozen=True, slots=True)
class MatchedBundle:
    project_id: str
    slot: int
    kind: str
    j: int | None
    evidence_components: tuple[str, ...]
    eval_components: tuple[str, ...]

    def __post_init__(self):
        if type(self.slot) is not int or (self.j is not None and type(self.j) is not int):
            raise ValueError("invalid bundle index")
        if type(self.evidence_components) is not tuple or type(self.eval_components) is not tuple:
            raise ValueError("immutable bundle membership required")


@dataclass(frozen=True, slots=True)
class OuterFold:
    held_out: str
    training: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class V3PortfolioAudit:
    status: str
    candidates: tuple[ProjectDesignSpec, ...]
    requirements: Requirements
    allocations: tuple[AllocationWitness, ...]
    exclusions: tuple[tuple[str, str], ...]
    outer_folds: tuple[OuterFold, ...] = ()
    bundles: tuple[MatchedBundle, ...] = ()
    natural_streams: tuple[str, ...] = ()
    impossible_twins: tuple[str, ...] = ()
    resolvable_twins: tuple[str, ...] = ()
    reserved_transitions: tuple[str, ...] = ()

    def __post_init__(self):
        for roster in (self.candidates, self.allocations, self.exclusions, self.outer_folds,
                       self.bundles, self.natural_streams, self.impossible_twins,
                       self.resolvable_twins, self.reserved_transitions):
            if type(roster) is not tuple:
                raise ValueError("immutable portfolio rosters required")
        if isinstance(self.requirements, Mapping):
            object.__setattr__(self, "requirements", MappingProxyType(dict(self.requirements)))


def _project_lineages(projects, index):
    """Resolve physical lineage transitively, independently of catalog alternatives."""
    neighbors, owners = defaultdict(set), {}
    for i, project in enumerate(projects):
        for kind, ids in (
            ("project", (project.project_id,)), ("source", project.source_ids),
            ("component", (index[u.unit_id].component_id for u in project.units)),
        ):
            for name in ids:
                first = owners.setdefault((kind, name), i)
                neighbors[i].add(first)
                neighbors[first].add(i)
    return {i: group[0] for group in _connected(range(len(projects)), neighbors) for i in group}


def _is_c0(position, slot):
    """Both the admitted project position and the slot are one-based."""
    return (position + slot) % 2 == 0


def _extra(position):
    # Ten extra challenge blocks and ten slots in each supplementary roster.
    return 2 if position <= 2 else 1


def _portfolio_floors(spec, requirements, position):
    floors = _requirements(spec, requirements)
    statistical = sum(not _is_c0(position, slot) for slot in range(1, 6))
    extra = _extra(position)
    for role, count in (
        ("witness", 5 - statistical),
        ("confirmation", statistical * CONFIRMATION_PLAN.max_probes),
        ("unseen_eval", 5 + extra + 3 * extra + 1),
    ):
        req = floors[role]
        floors[role] = replace(req, min_components=max(req.min_components, count))
    unseen = floors["unseen_eval"]
    floors["unseen_eval"] = replace(unseen, min_paired=max(unseen.min_paired, 5 + extra))
    return floors


def _reserve_slots(position, graph, allocation, bundles, rosters):
    """Bind actual components to every slot, including out-of-denominator uses."""
    pools = allocation.pools
    paired = {c.component_id for c in graph if c.has_core_and_challenge}
    evaluation = iter(sorted(pools["unseen_eval"], key=lambda name: name not in paired))
    exact = iter(pools["witness"])
    statistical = iter(pools["confirmation"])
    j = sum(b.kind == "S-" for b in bundles)
    extra = _extra(position)
    for slot in range(1, 6):
        blocks = tuple(next(evaluation) for _ in range(1 + (slot <= extra)))
        if _is_c0(position, slot):
            kind, index, evidence = "C0", None, (next(exact),)
        else:
            j += 1
            kind, index = "S-", j
            evidence = tuple(next(statistical) for _ in range(CONFIRMATION_PLAN.max_probes))
        bundles.append(MatchedBundle(allocation.project_id, slot, kind, index, evidence, blocks))
    for roster, count in zip(rosters, (extra, extra, extra, 1), strict=True):
        roster.extend(next(evaluation) for _ in range(count))


def _assemble(projects, requirements):
    index = _global_component_index((p.units, p.edges) for p in projects)
    lineages = _project_lineages(projects, index)
    occupied_exclusive_groups: set[str] = set()
    chosen, exclusions, allocations = set(), [], []
    bundles = []
    rosters = ([], [], [], [])
    for i, spec in enumerate(projects):
        if occupied_exclusive_groups.intersection(spec.exclusive_groups):
            exclusions.append((spec.project_id, "EXCLUSIVE_GROUP_OCCUPIED"))
            continue
        if lineages[i] in chosen:
            exclusions.append((spec.project_id, "SHARED_PROJECT_LINEAGE"))
            continue
        position = len(allocations) + 1
        floors = _portfolio_floors(spec, requirements, position)
        graph = _project_components(spec.units, index)
        allocation = _allocate(spec, floors, graph)
        if allocation.status != _FEASIBLE:
            exclusions.append((spec.project_id, allocation.status))
            continue
        _reserve_slots(position, graph, allocation, bundles, rosters)
        chosen.add(lineages[i])
        occupied_exclusive_groups.update(spec.exclusive_groups)
        allocations.append(allocation)
        if len(allocations) == K_MIN:
            break

    common = (projects, requirements, tuple(allocations), tuple(exclusions))
    if len(allocations) < K_MIN:
        return V3PortfolioAudit("STOP_INSUFFICIENT_PRIMARY_LINEAGES", *common)
    ids = tuple(a.project_id for a in allocations)
    folds = tuple(OuterFold(p, tuple(q for q in ids if q != p)) for p in ids)
    if (len(set(ids)) != K_MIN or {f.held_out for f in folds} != set(ids)
            or any(len(f.training) != 7 or set(f.training) != set(ids) - {f.held_out} for f in folds)
            or len(bundles) != 40 or any(sum(b.project_id == p for b in bundles) != 5 for p in ids)
            or sum(b.kind == "C0" for b in bundles) != 20
            or [b.j for b in bundles if b.kind == "S-"] != list(range(1, 21))
            or tuple(map(len, rosters)) != (10, 10, 10, 8)):
        raise ValueError("incomplete portfolio")
    evaluation = [c for b in bundles for c in b.eval_components]
    reserved = [c for roster in rosters for c in roster]
    if len(evaluation) != 50 or len(set(evaluation + reserved)) != 50 + len(reserved):
        raise ValueError("insufficient distinct challenge blocks or reserved clients")
    return V3PortfolioAudit(_FEASIBLE, *common, folds, tuple(bundles), *map(tuple, rosters))


@dataclass(frozen=True, slots=True)
class ComponentPowerAudit:
    status: str
    # Each row contains the experiment-wide j, law name and exact first-crossing result.
    cases: tuple[tuple[int, str, CrossingPower], ...]
    sign_tails: Mapping[int, Fraction]


_LAWS = MappingProxyType({
    "distribution": MappingProxyType({0: Fraction(1, 5), 1: Fraction(4, 5)}),
    "population": MappingProxyType({0: 6, 1: 6}),
})


def _crossing(j, name, law, stake):
    plan = CONFIRMATION_PLAN
    result = prospective_crossing_power(
        **{name: law}, j=j, m_j=1, p=Fraction(1, 10), stake=stake,
        budget=plan.budget, fixed_cost=plan.fixed_cost, probe_cost=plan.probe_cost,
    )
    if result.power is None or result.n != plan.max_probes:
        raise ValueError("inexact or truncated component power design")
    return result


def _component_power(portfolio, stake, laws):
    if not isinstance(laws, Mapping) or not laws or set(laws) - {"distribution", "population"}:
        raise ValueError("provide distribution and/or population")
    alternatives = []
    for name, law in laws.items():
        if not isinstance(law, Mapping) or not law:
            raise ValueError("missing alternative")
        if name == "population" and (any(type(v) is not int or v <= 0 for v in law.values())
                                     or sum(law.values()) != CONFIRMATION_PLAN.max_probes):
            raise ValueError("finite population must match the paid component cohort")
        alternatives.append((name, dict(law)))
    confirmation = {a.project_id: set(a.pools["confirmation"]) for a in portfolio.allocations}
    cases, spent = [], set()
    for bundle in portfolio.bundles:
        if bundle.kind != "S-":
            continue
        ids = bundle.evidence_components
        if (len(ids) != CONFIRMATION_PLAN.max_probes or len(set(ids)) != len(ids)
                or not spent.isdisjoint(ids) or not set(ids) <= confirmation[bundle.project_id]):
            raise ValueError("invalid or reused confirmation component")
        spent.update(ids)
        for name, law in alternatives:
            cases.append((bundle.j, name, _crossing(bundle.j, name, law, stake)))
    tails = {k: Fraction(sum(comb(K_MIN, i) for i in range(k, K_MIN + 1)), 2**K_MIN)
             for k in (6, 7, 8)}
    passed = all(result.power >= Fraction(9, 10) for _, _, result in cases)
    return ComponentPowerAudit("PASS" if passed else "HOLD", tuple(cases), MappingProxyType(tails))


def compute_v3_component_power_audit(
    portfolio_witness: V3PortfolioAudit, *, alpha=0.05, stake=Fraction(40, 9), laws=_LAWS,
) -> ComponentPowerAudit:
    """Replay the full roster before testing supplied synthetic alternatives.

    The Stage-0 spending function fixes alpha. Reject requests to change it.
    A distribution maps losses to probabilities. A population maps them to
    positive integer counts for sampling without replacement.
    """
    if Fraction(str(alpha)) != Fraction(1, 20):
        raise ValueError("the single Stage-0 ledger fixes alpha at 0.05")
    if (type(portfolio_witness) is not V3PortfolioAudit or portfolio_witness.status != _FEASIBLE
            or portfolio_witness != _assemble(portfolio_witness.candidates,
                                              portfolio_witness.requirements)):
        raise ValueError("incomplete or altered portfolio witness")
    return _component_power(portfolio_witness, stake, laws)


def audit_v3_portfolio_design(
    projects: Iterable[ProjectDesignSpec], requirements: Requirements,
) -> V3PortfolioAudit:
    """Select the first eight structurally qualified lineages in the supplied order."""
    if isinstance(projects, (Mapping, Set)):
        raise ValueError("supply projects in declared priority order")
    candidates = tuple(projects)
    if any(type(p) is not ProjectDesignSpec for p in candidates):
        raise ValueError("invalid project specification")
    portfolio = _assemble(candidates, requirements)
    if portfolio.status == _FEASIBLE:
        power = _component_power(portfolio, Fraction(40, 9), _LAWS)
        if power.status != "PASS":
            return replace(portfolio, status="STOP_INSUFFICIENT_COMPONENT_POWER")
    return portfolio
