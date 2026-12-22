"""Offline synthetic checks for the Arena A v3.0 design witness."""

from collections import Counter
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

import pytest

from hegel_dual.stage0 import arena_a_v3_partition_design as design
from hegel_dual.stage0.arena_a_v3_partition_design import (
    CONFIRMATION_PLAN, EDGE_REASONS, ROLES, VIEWS, DependencyEdge, ParentUnitSpec,
    PoolRequirements, ProjectDesignSpec, allocate_six_pools, audit_v3_portfolio_design,
    build_parent_dependency_graph, compute_v3_component_power_audit,
    verify_six_pool_allocation_witness,
)


MINIMUM = PoolRequirements()
PASS = "V3_DESIGN_FEASIBLE"
TOO_FEW = "STOP_INSUFFICIENT_INDEPENDENT_COMPONENTS"
POSITION_FLOORS = (44, 55, 40, 51, 40, 51, 40, 51)
P8_GROUP = "P8_INDUSTRIAL_SENSOR"
WIND_GROUP = "WIND_SCADA_FEDERATION"


def _unit(name, core=1, challenge=1, start=0, end=None):
    rows = tuple(f"{name}/row-{r}" for r in range(core + challenge))
    return ParentUnitSpec(name, core, challenge, start, start if end is None else end, rows)


def _project(name, count=60, **kwargs):
    units = tuple(_unit(f"{name}/u{i:03}", start=5*i, end=5*i+1) for i in range(count))
    return ProjectDesignSpec(name, (f"{name}/source",), units, **kwargs)


def _cluster(spec, count, reason):
    edges = tuple(DependencyEdge(spec.units[i % count].unit_id, u.unit_id, reason)
                  for i, u in enumerate(spec.units) if i >= count)
    return replace(spec, edges=edges)


def _alias(name, left, right, reason):
    edge = DependencyEdge(left.unit_id, right.unit_id, reason)
    return ProjectDesignSpec(name, (f"{name}/source",), (left, right), (edge,))


@pytest.fixture(scope="module")
def threshold_projects():
    return tuple(_project(f"P{i}", n) for i, n in enumerate(POSITION_FLOORS, start=1))


@pytest.fixture(scope="module")
def projects():
    panel = []
    for i in range(8):
        spec = _project(f"fixture-{i}", temporal=i == 1, lag_embargo_days=3 if i == 1 else 0,
                        requires_calibration_pool=i == 1)
        edge = DependencyEdge(spec.units[-2].unit_id, spec.units[-1].unit_id, "derived_lineage")
        panel.append(replace(spec, edges=(edge,)))
    return tuple(panel)


@pytest.fixture(scope="module")
def portfolio(projects):
    return audit_v3_portfolio_design(projects, MINIMUM)


def test_transitive_graph_is_order_and_orientation_invariant():
    assert EDGE_REASONS == {
        "physical_device_or_rig", "physical_site_or_farm", "common_shock_block",
        "acquisition_campaign", "shared_calibration_fit", "overlapping_window",
        "derived_lineage", "duplicate_record",
    }
    units = tuple(_unit(str(i), i, 9-i, 10-i, 10+i) for i in range(9)) + (_unit("z"),)
    edges = tuple(DependencyEdge(str(i), str(i+1), r) for i, r in enumerate(sorted(EDGE_REASONS)))
    graph = build_parent_dependency_graph(units, edges)
    assert graph == build_parent_dependency_graph(
        reversed(units), (DependencyEdge(e.right, e.left, e.reason) for e in reversed(edges)))
    merged, isolated = graph
    assert merged.component_id == "0" and merged.unit_count == 9
    assert (merged.core_rows, merged.challenge_rows, len(merged.row_ids)) == (36, 45, 81)
    assert merged.has_core_and_challenge and (merged.min_time, merged.max_time) == (2, 18)
    assert merged.edge_reasons == tuple(sorted(EDGE_REASONS))
    assert isolated.unit_count == 1 and isolated.edge_reasons == ()


@pytest.mark.parametrize("left,right,reason", (
    ("x", "y", "year"), ("x", "z", "derived_lineage"), ("x", "x", "duplicate_record"),
))
def test_invalid_edges_stop(left, right, reason):
    with pytest.raises(ValueError):
        build_parent_dependency_graph((_unit("x"), _unit("y")), (DependencyEdge(left, right, reason),))


def test_duplicate_units_rows_and_reversed_duplicate_edge_rejected():
    x, y = _unit("x"), _unit("y")
    for units in ((x, x), (x, replace(y, row_ids=x.row_ids))):
        with pytest.raises(ValueError, match="ownership"):
            build_parent_dependency_graph(units, ())
    with pytest.raises(ValueError, match="undirected"):
        build_parent_dependency_graph((x, y), (DependencyEdge("x", "y", "common_shock_block"),
                                               DependencyEdge("y", "x", "common_shock_block")))


@pytest.mark.parametrize("change", (
    {"core_rows": True}, {"challenge_rows": -1}, {"core_rows": 0}, {"max_time": -1},
    {"unit_id": ""}, {"row_ids": ("x", "x")}, {"row_ids": ["x", "y"]},
))
def test_inconsistent_metadata_rejected(change):
    with pytest.raises(ValueError):
        replace(_unit("sample"), **change)


@pytest.mark.parametrize("groups", ([], ["P8"], "P8", ("",), (" P8",), (1,), ("P8", "P8")))
def test_exclusive_groups_require_distinct_immutable_identifiers(groups):
    with pytest.raises(ValueError, match="identifiers"):
        _project("invalid", 1, exclusive_groups=groups)


@pytest.mark.parametrize("name,total,blocks,reason", (
    ("hydraulic-states", 36, 1, "physical_device_or_rig"),
    ("wind-turbines", 36, 3, "physical_site_or_farm"),
    ("co-located-sensors", 49, 3, "common_shock_block"),
))
def test_common_parent_collapses_nominal_groups(name, total, blocks, reason):
    spec = _cluster(_project(name, total), blocks, reason)
    assert len(build_parent_dependency_graph(spec.units, spec.edges)) == blocks
    stopped = allocate_six_pools(spec, MINIMUM)
    assert stopped.status == TOO_FEW and not stopped.pools
    assert not verify_six_pool_allocation_witness(spec, stopped, MINIMUM)


def test_recurring_station_years_and_row_ordinals_cannot_split_city_shocks():
    units = tuple(_unit(f"station-{s}/ordinal-{year}", start=year*365)
                  for year, s in product(range(4), range(12)))
    spec = _cluster(ProjectDesignSpec("invented-Beijing", ("city",), units), 12,
                    "physical_site_or_farm")
    assert len(build_parent_dependency_graph(spec.units, spec.edges)) == 12
    shocks = tuple(DependencyEdge(units[s % 3].unit_id, units[s].unit_id, "common_shock_block")
                   for s in range(3, 12))
    spec = replace(spec, edges=spec.edges + shocks)
    assert [c.unit_count for c in build_parent_dependency_graph(units, spec.edges)] == [16]*3
    assert allocate_six_pools(spec, MINIMUM).status == TOO_FEW


def test_solver_backtracks_to_protect_unique_challenge_support():
    spec = _project("scarce", 6)
    spec = replace(spec, units=(_unit("a", challenge=6),) + spec.units[1:])
    floors = dict.fromkeys(ROLES, MINIMUM)
    floors["unseen_eval"] = PoolRequirements(min_challenge=6)
    witness = allocate_six_pools(spec, floors)
    assert witness.status == PASS and witness.pools["unseen_eval"] == ("a",)
    assert verify_six_pool_allocation_witness(spec, witness, floors)
    assert allocate_six_pools(replace(spec, units=spec.units[::-1]), floors) == witness
    floors["adaptive_r2"] = PoolRequirements(min_challenge=2)
    assert allocate_six_pools(spec, floors).status == "STOP_NO_SIMULTANEOUS_ALLOCATION"


def test_split_strata_can_jointly_meet_role_floors():
    spec = _project("mixed", 5)
    spec = replace(spec, units=spec.units + (_unit("a", 4, 0), _unit("b", 0, 5)))
    floors = dict.fromkeys(ROLES, MINIMUM)
    floors["confirmation"] = PoolRequirements(2, 4, 5)
    witness = allocate_six_pools(spec, floors)
    assert set(witness.pools["confirmation"]) == {"a", "b"}
    assert verify_six_pool_allocation_witness(spec, witness, floors)
    floors["confirmation"] = replace(floors["confirmation"], min_components=3)
    assert allocate_six_pools(spec, floors).status == TOO_FEW
    with pytest.raises(ValueError):
        allocate_six_pools(spec, {"witness": MINIMUM})


@pytest.mark.parametrize("role,field", tuple(product(ROLES, ("min_core", "min_challenge"))))
def test_each_role_must_independently_cover_both_strata(role, field):
    spec = _project("strata", 6)
    witness = allocate_six_pools(spec, MINIMUM)
    missing = witness.pools[role][0]
    units = tuple(u if u.unit_id != missing else _unit(missing, int(field != "min_core"),
                                                        int(field != "min_challenge"))
                  for u in spec.units)
    deficient = replace(spec, units=units)
    assert not verify_six_pool_allocation_witness(deficient, witness, MINIMUM)
    assert allocate_six_pools(deficient, MINIMUM).status == "STOP_NO_SIMULTANEOUS_ALLOCATION"


@pytest.mark.parametrize("first,second", tuple(combinations(ROLES, 2)))
def test_all_fifteen_incompatible_role_pairs_reject_shared_components(first, second):
    spec = _project("overlap", 6)
    witness = allocate_six_pools(spec, MINIMUM)
    pools = {**witness.pools, second: witness.pools[first]}
    assert not verify_six_pool_allocation_witness(spec, replace(witness, pools=pools), MINIMUM)


def test_independent_calibration_cannot_borrow_from_another_view():
    spec = _project("cal", 6, requires_calibration_pool=True)
    assert allocate_six_pools(spec, MINIMUM).status == TOO_FEW
    spec = _project("cal", 7, requires_calibration_pool=True)
    witness = allocate_six_pools(spec, MINIMUM)
    assert verify_six_pool_allocation_witness(spec, witness, MINIMUM)
    for role in ROLES:
        pools = {**witness.pools, "calibration": witness.pools[role]}
        assert not verify_six_pool_allocation_witness(spec, replace(witness, pools=pools), MINIMUM)


def test_temporal_precedence_honors_exact_boundary_and_rejects_one_day_shortfall():
    spec = _project("clock", 7, temporal=True, lag_embargo_days=4, requires_calibration_pool=True)
    witness = allocate_six_pools(spec, MINIMUM)
    assert witness.status == PASS
    r1, r2 = (witness.pools[role][0] for role in ("adaptive_r1", "adaptive_r2"))
    index = {u.unit_id: u for u in spec.units}
    assert index[r1].max_time + 4 == index[r2].min_time
    changed = tuple(replace(u, min_time=u.min_time-1) if u.unit_id == r2 else u for u in spec.units)
    assert not verify_six_pool_allocation_witness(replace(spec, units=changed), witness, MINIMUM)
    swapped = {**witness.pools, "adaptive_r1": (r2,), "adaptive_r2": (r1,)}
    assert not verify_six_pool_allocation_witness(spec, replace(witness, pools=swapped), MINIMUM)
    assert allocate_six_pools(replace(spec, lag_embargo_days=50), MINIMUM).status != PASS


def test_same_dates_only_allow_spatial_generalization_with_positive_lag():
    spec = _project("same-day", 6)
    spec = replace(spec, units=tuple(_unit(u.unit_id) for u in spec.units))
    assert allocate_six_pools(spec, MINIMUM).status == PASS
    forward = replace(spec, temporal=True, lag_embargo_days=1)
    assert allocate_six_pools(forward, MINIMUM).status == "STOP_NO_SIMULTANEOUS_ALLOCATION"


def test_witness_cannot_relabel_unknown_components_or_change_its_role_set():
    spec = _project("forgery", 6)
    witness = allocate_six_pools(spec, MINIMUM)
    for pools in ({**witness.pools, "witness": ("unknown",)}, {**witness.pools, "extra": ("x",)},
                  {r: ids for r, ids in witness.pools.items() if r != "adaptive_r2"}):
        assert not verify_six_pool_allocation_witness(spec, replace(witness, pools=pools), MINIMUM)
    with pytest.raises(TypeError):
        witness.pools["confirmation"] = ()
    with pytest.raises(FrozenInstanceError):
        spec.project_id = "tampered"


def _check_pairs(groups, graph, expected):
    pairs = tuple(combinations(groups.values(), 2))
    assert len(pairs) == expected
    for left, right in pairs:
        assert left.isdisjoint(right)
        for field in ("row_ids", "unit_ids"):
            a, b = ({item for c in group for item in getattr(graph[c], field)}
                    for group in (left, right))
            assert a and b and a.isdisjoint(b)


def test_portfolio_all_six_view_pairs_and_fifteen_pool_pairs(projects, portfolio):
    assert portfolio.status == PASS and not portfolio.exclusions
    assert len(portfolio.allocations) == 8
    for spec, allocation in zip(projects, portfolio.allocations, strict=True):
        assert verify_six_pool_allocation_witness(spec, allocation, MINIMUM)
        graph = {c.component_id: c for c in build_parent_dependency_graph(spec.units, spec.edges)}
        assert len(graph) == 59 and sum(c.unit_count for c in graph.values()) == 60
        pools = {role: set(allocation.pools[role]) for role in ROLES}
        views = {name: set().union(*(pools[r] for r in roles)) for name, roles in VIEWS.items()}
        _check_pairs(pools, graph, 15)
        _check_pairs(views, graph, 6)
        if spec.requires_calibration_pool:
            assert set(allocation.pools["calibration"]).isdisjoint(set().union(*views.values()))


def test_portfolio_folds_bundles_and_reserved_components(projects, portfolio):
    ids = {p.project_id for p in projects}
    assert len(portfolio.outer_folds) == 8
    assert {fold.held_out for fold in portfolio.outer_folds} == ids
    for fold in portfolio.outer_folds:
        assert len(fold.training) == 7 and set(fold.training) == ids - {fold.held_out}
    bundles = portfolio.bundles
    assert Counter(b.project_id for b in bundles) == dict.fromkeys(ids, 5)
    assert Counter(b.kind for b in bundles) == {"C0": 20, "S-": 20}
    assert [b.j for b in bundles if b.kind == "S-"] == list(range(1, 21))
    assert len({(b.project_id, b.slot) for b in bundles}) == 40
    ownership = {a.project_id: a.pools for a in portfolio.allocations}
    spent, evaluation = [], []
    for b in bundles:
        pools = ownership[b.project_id]
        role = "confirmation" if b.kind == "S-" else "witness"
        assert len(b.evidence_components) == (CONFIRMATION_PLAN.max_probes if b.kind == "S-" else 1)
        assert set(b.evidence_components) <= set(pools[role])
        assert set(b.eval_components) <= set(pools["unseen_eval"])
        spent.extend(b.evidence_components)
        evaluation.extend(b.eval_components)
    assert len(set(spent)) == len(spent) == 260
    assert len(set(evaluation)) == len(evaluation) == 50
    extras = (portfolio.natural_streams, portfolio.impossible_twins,
              portfolio.resolvable_twins, portfolio.reserved_transitions)
    assert tuple(map(len, extras)) == (10, 10, 10, 8)
    combined = set(evaluation).union(*extras)
    assert len(combined) == 88 and combined.isdisjoint(spent)
    assert combined <= {c for pools in ownership.values() for c in pools["unseen_eval"]}


@pytest.mark.parametrize("position,slot", tuple(product(range(1, 9), range(1, 6))))
def test_one_based_bundle_label_and_statistical_index(projects, portfolio, position, slot):
    ordinal = (position - 1) * 5 + slot
    bundle = portfolio.bundles[ordinal - 1]
    assert (bundle.project_id, bundle.slot) == (projects[position - 1].project_id, slot)
    if (position + slot) % 2 == 0:
        assert bundle.kind == "C0"
        assert bundle.j is None
    else:
        assert bundle.kind == "S-"
        assert bundle.j == ordinal // 2


def test_paid_components_power_and_exact_sign_calibration(portfolio):
    audit = compute_v3_component_power_audit(portfolio)
    assert audit.status == "PASS" and len(audit.cases) == 40
    assert audit.sign_tails == {6: Fraction(37, 256), 7: Fraction(9, 256), 8: Fraction(1, 256)}
    assert {(j, name) for j, name, _ in audit.cases} == set(
        product(range(1, 21), ("distribution", "population")))
    for j, _, result in audit.cases:
        assert result.n == CONFIRMATION_PLAN.max_probes == 12
        assert result.power == result.lower_bound >= Fraction(9, 10)
        assert result.threshold == 20*j*(j+1)
    assert {law: r.power for j, law, r in audit.cases if j == 20} == {
        "distribution": Fraction(228651008, 244140625), "population": Fraction(461, 462)}


def test_no_inflation_by_shared_source_id_or_transitive_alias(projects):
    duplicate = replace(projects[-1], source_ids=projects[0].source_ids + ("another",))
    seven = projects[:-1] + (duplicate,)
    audit = audit_v3_portfolio_design(seven, MINIMUM)
    assert audit.status == "STOP_INSUFFICIENT_PRIMARY_LINEAGES"
    assert len(audit.allocations) == 7 and audit.exclusions == ((duplicate.project_id,
                                                                "SHARED_PROJECT_LINEAGE"),)
    alias = replace(_project("alias"), source_ids=("another",))
    assert audit_v3_portfolio_design(seven + (alias,), MINIMUM).status == audit.status
    with pytest.raises(ValueError, match="portfolio"):
        compute_v3_component_power_audit(audit)


@pytest.mark.parametrize("change", (
    {"core_rows": 0, "challenge_rows": 2}, {"min_time": -1}, {"max_time": 2},
    {"row_ids": ("new-core", "new-challenge")},
))
def test_inconsistent_alias_metadata_rejected_even_in_unused_reserve(projects, change):
    duplicate = replace(projects[0].units[0], **change)
    reserve = ProjectDesignSpec("reserve", ("reserve",), (duplicate,))
    with pytest.raises(ValueError, match="^inconsistent alias parent metadata$"):
        audit_v3_portfolio_design(projects + (reserve,), MINIMUM)


def test_single_row_collision_across_distinct_parents_rejected(projects):
    last = projects[-1]
    rows = (last.units[0].row_ids[0], projects[0].units[0].row_ids[1])
    duplicate = replace(last.units[0], row_ids=rows)
    tampered = replace(last, units=(duplicate,) + last.units[1:])
    with pytest.raises(ValueError, match="^duplicate row ownership across distinct parent units$"):
        audit_v3_portfolio_design(projects[:-1] + (tampered,), MINIMUM)


@pytest.mark.parametrize("link", ("shared_parent", "cross_project_edge"))
def test_global_component_implies_shared_lineage(projects, link):
    first, last = projects[0], projects[-1]
    if link == "shared_parent":
        last = replace(last, units=(first.units[0],) + last.units[1:])
    else:
        edge = DependencyEdge(first.units[0].unit_id, last.units[0].unit_id, "common_shock_block")
        first = replace(first, edges=first.edges + (edge,))
    audit = audit_v3_portfolio_design((first, *projects[1:-1], last, _project("R1")), MINIMUM)
    assert audit.status == PASS
    assert audit.exclusions == ((last.project_id, "SHARED_PROJECT_LINEAGE"),)
    assert audit.allocations[-1].project_id == "R1"
    assert compute_v3_component_power_audit(audit).status == "PASS"


def test_six_pools_alone_cannot_fund_portfolio_or_buy_power_with_rows(projects):
    small = _project("abundant-rows", 39)
    small = replace(small, units=tuple(_unit(u.unit_id, 100, 100) for u in small.units))
    assert allocate_six_pools(small, MINIMUM).status == PASS
    audit = audit_v3_portfolio_design(projects[:7] + (small,), MINIMUM)
    assert audit.status == "STOP_INSUFFICIENT_PRIMARY_LINEAGES"
    assert audit.exclusions == ((small.project_id, TOO_FEW),)


def test_first_qualified_reserve_is_used_and_denominator_is_frozen(projects):
    failed = _cluster(_project("collapsed", 36), 3, "common_shock_block")
    candidates = (failed,) + projects + (_project("extra-reserve"),)
    audit = audit_v3_portfolio_design(candidates, MINIMUM)
    assert audit.status == PASS and audit.exclusions == (("collapsed", TOO_FEW),)
    assert tuple(f.held_out for f in audit.outer_folds) == tuple(p.project_id for p in projects)


def test_p5_failure_admits_only_one_p8_alternative_then_r1():
    primaries = tuple(_project(f"P{i}", 3 if i == 5 else 60) for i in range(1, 8))
    p8a = _project("P8A", exclusive_groups=(P8_GROUP,))
    p8b = _project("P8B", exclusive_groups=(P8_GROUP, WIND_GROUP))
    candidates = (*primaries, p8a, p8b, _project("R1"))
    audit = audit_v3_portfolio_design(candidates, MINIMUM)
    assert audit.status == PASS
    assert audit.exclusions == (("P5", TOO_FEW), ("P8B", "EXCLUSIVE_GROUP_OCCUPIED"))
    assert tuple(a.project_id for a in audit.allocations) == (
        "P1", "P2", "P3", "P4", "P6", "P7", "P8A", "R1",
    )
    assert compute_v3_component_power_audit(audit).status == "PASS"

    unrestricted = (*primaries, p8a, replace(p8b, exclusive_groups=(WIND_GROUP,)), candidates[-1])
    both = audit_v3_portfolio_design(unrestricted, MINIMUM)
    assert both.allocations[-1].project_id == "P8B"
    with pytest.raises(ValueError, match="altered"):
        compute_v3_component_power_audit(replace(both, candidates=candidates))


@pytest.mark.parametrize("p8a_count,admitted,excluded", (
    (3, ("P8B", "R4"), (("P8A", TOO_FEW), ("R3", "EXCLUSIVE_GROUP_OCCUPIED"))),
    (60, ("P8A", "R3"), (("P8B", "EXCLUSIVE_GROUP_OCCUPIED"),)),
))
def test_only_admitted_p8b_occupies_wind_federation(projects, p8a_count, admitted, excluded):
    p8a = _project("P8A", p8a_count, exclusive_groups=(P8_GROUP,))
    p8b = _project("P8B", exclusive_groups=(P8_GROUP, WIND_GROUP))
    r3 = _project("R3", exclusive_groups=(WIND_GROUP,))
    audit = audit_v3_portfolio_design((*projects[:6], p8a, p8b, r3, _project("R4")), MINIMUM)
    assert audit.status == PASS and audit.exclusions == excluded
    assert tuple(a.project_id for a in audit.allocations[-2:]) == admitted
    assert compute_v3_component_power_audit(audit).status == "PASS"


def test_r2_hydrology_alternatives_can_fill_only_one_vacancy(projects):
    group = ("R2_HYDROLOGY_RESERVE",)
    chile = _project("CAMELS-CL", exclusive_groups=group)
    usa = _project("CAMELS-US", exclusive_groups=group)
    audit = audit_v3_portfolio_design((*projects[:6], chile, usa, _project("R3")), MINIMUM)
    assert audit.status == PASS
    assert audit.exclusions == (("CAMELS-US", "EXCLUSIVE_GROUP_OCCUPIED"),)
    assert tuple(a.project_id for a in audit.allocations[-2:]) == ("CAMELS-CL", "R3")
    assert compute_v3_component_power_audit(audit).status == "PASS"


def test_priority_and_immutable_rosters_are_required(projects, portfolio):
    with pytest.raises(ValueError, match="priority"):
        audit_v3_portfolio_design(set(projects), MINIMUM)
    with pytest.raises(ValueError, match="immutable"):
        replace(portfolio, candidates=list(projects))
    with pytest.raises(ValueError, match="bundle index"):
        replace(portfolio.bundles[0], slot=True)


def test_exact_component_floor_and_independent_calibration(threshold_projects):
    audit = audit_v3_portfolio_design(threshold_projects, MINIMUM)
    assert audit.status == PASS
    assert tuple(sum(map(len, a.pools.values())) for a in audit.allocations) == POSITION_FLOORS
    calibrated = replace(threshold_projects[-1], requires_calibration_pool=True)
    short = threshold_projects[:-1] + (calibrated,)
    stopped = audit_v3_portfolio_design(short, MINIMUM)
    assert stopped.status == "STOP_INSUFFICIENT_PRIMARY_LINEAGES"
    assert stopped.exclusions == (("P8", TOO_FEW),)


def test_failed_alias_closes_calibration_edge_before_p1_allocation(threshold_projects):
    p1 = threshold_projects[0]
    baseline = audit_v3_portfolio_design(threshold_projects, MINIMUM)
    allocation = baseline.allocations[0]
    assert "P1/u000" in allocation.pools["witness"]
    assert "P1/u003" in allocation.pools["confirmation"]

    alias = _alias("failed", p1.units[0], p1.units[3], "shared_calibration_fit")
    candidates = (alias, *threshold_projects)
    graph = build_parent_dependency_graph(p1.units, p1.edges, projects=candidates)
    assert len(graph) == 43
    assert graph[0].unit_ids == ("P1/u000", "P1/u003")
    assert not verify_six_pool_allocation_witness(p1, allocation, MINIMUM, projects=candidates)
    stopped = audit_v3_portfolio_design(candidates, MINIMUM)
    assert stopped.status == "STOP_INSUFFICIENT_PRIMARY_LINEAGES"
    assert stopped.exclusions[:2] == (("failed", TOO_FEW), ("P1", TOO_FEW))

    # An unused reserve after eight apparent successes must also invalidate local replay.
    forged = replace(baseline, candidates=threshold_projects + (alias,))
    with pytest.raises(ValueError, match="altered"):
        compute_v3_component_power_audit(forged)


@pytest.mark.parametrize("split_path", (False, True))
def test_three_hop_aliases_preserve_global_times_and_local_capacity(threshold_projects, split_path):
    p1 = threshold_projects[0]
    left, right = p1.units[0], p1.units[3]
    x, y = _unit("A", 12, 9, start=-50), _unit("B", 7, 20, start=500)
    aliases = (
        _alias("first", left, x, "overlapping_window"),
        _alias("middle", x, y, "shared_calibration_fit"),
        _alias("last", y, right, "derived_lineage"),
    )
    if split_path:
        candidates = (aliases[0], *threshold_projects, *aliases[1:])
    else:
        edges = tuple(alias.edges[0] for alias in aliases)
        bridge = ProjectDesignSpec("bridge", ("bridge",), (left, x, y, right), edges)
        candidates = (*threshold_projects, bridge)
    graph = build_parent_dependency_graph(p1.units[::-1], p1.edges, projects=candidates)
    assert len(graph) == 43
    merged = graph[0]
    assert merged.unit_ids == (left.unit_id, right.unit_id)
    assert merged.row_ids == left.row_ids + right.row_ids
    assert (merged.core_rows, merged.challenge_rows) == (2, 2)
    assert (merged.min_time, merged.max_time) == (-50, 500)
    assert merged.edge_reasons == (
        "derived_lineage", "overlapping_window", "shared_calibration_fit",
    )
    stopped = audit_v3_portfolio_design(candidates, MINIMUM)
    assert stopped.status == "STOP_INSUFFICIENT_PRIMARY_LINEAGES"
    assert ("P1", TOO_FEW) in stopped.exclusions


def test_duplicate_undirected_edges_allowed_only_between_candidates(threshold_projects):
    p1 = threshold_projects[0]
    left, right = p1.units[:2]
    alias = _alias("alias", left, right, "derived_lineage")
    reverse = _alias("reverse", right, left, "derived_lineage")
    other = DependencyEdge(left.unit_id, right.unit_id, "overlapping_window")
    reverse = replace(reverse, edges=reverse.edges + (other,))
    graph = build_parent_dependency_graph(p1.units, (), projects=(alias, reverse))
    assert len(graph) == 43
    assert graph[0].edge_reasons == ("derived_lineage", "overlapping_window")
    duplicate = replace(reverse, edges=reverse.edges + alias.edges)
    with pytest.raises(ValueError, match="duplicate undirected edge"):
        audit_v3_portfolio_design(threshold_projects + (duplicate,), MINIMUM)


def test_external_window_restricts_temporal_allocation_and_replay():
    spec = _project("clock", 6, temporal=True, lag_embargo_days=4)
    local = allocate_six_pools(spec, MINIMUM)
    assert local.pools["witness"] == ("clock/u000",)
    external = _unit("external", start=-10, end=100)
    alias = _alias("reserve", spec.units[0], external, "overlapping_window")
    projects = (spec, alias)
    assert not verify_six_pool_allocation_witness(spec, local, MINIMUM, projects=projects)
    closed = allocate_six_pools(spec, MINIMUM, projects=projects)
    assert closed.status == PASS and closed.pools["confirmation"] == ("clock/u000",)
    assert verify_six_pool_allocation_witness(spec, closed, MINIMUM, projects=projects)


def test_external_challenge_rows_cannot_fund_an_owned_core_only_component():
    spec = _project("sparse", 6)
    local = allocate_six_pools(spec, MINIMUM)
    core_only = _unit(spec.units[0].unit_id, challenge=0)
    spec = replace(spec, units=(core_only, *spec.units[1:]))
    alias = _alias("reserve", core_only, _unit("external", challenge=20), "derived_lineage")
    projects = (spec, alias)
    assert not verify_six_pool_allocation_witness(spec, local, MINIMUM, projects=projects)
    stopped = allocate_six_pools(spec, MINIMUM, projects=projects)
    assert stopped.status == "STOP_NO_SIMULTANEOUS_ALLOCATION"


def test_scope_reservations_use_globally_paired_components(threshold_projects):
    p1 = _project("P1", 45)
    units = list(p1.units)
    for i in (30, *range(37, 44)):
        units[i] = _unit(units[i].unit_id, challenge=0)
    units[44] = _unit(units[44].unit_id, core=0)
    p1 = replace(p1, units=tuple(units))
    # Exactly seven unseen components are paired, including 37 joined to 44.
    reserve = _alias("reserve", units[37], units[44], "shared_calibration_fit")
    audit = audit_v3_portfolio_design((p1, *threshold_projects[1:], reserve), MINIMUM)
    assert audit.status == PASS
    blocks = {c for b in audit.bundles if b.project_id == "P1" for c in b.eval_components}
    assert blocks == {units[i].unit_id for i in range(31, 38)}
    assert compute_v3_component_power_audit(audit).status == "PASS"


@pytest.mark.parametrize("attack", ("repeat", "short", "other_bundle", "other_pool", "wrong_j"))
def test_power_replays_ownership_before_using_paid_components(portfolio, attack):
    bundles = list(portfolio.bundles)
    first, second = bundles[1], bundles[3]
    ids = first.evidence_components
    bad = {
        "repeat": replace(first, evidence_components=ids[:-1] + ids[:1]),
        "short": replace(first, evidence_components=ids[:-1]),
        "other_bundle": replace(first, evidence_components=second.evidence_components),
        "other_pool": replace(first, evidence_components=ids[:-1] + bundles[0].evidence_components),
        "wrong_j": replace(first, j=2),
    }
    bundles[1] = bad[attack]
    with pytest.raises(ValueError, match="altered"):
        compute_v3_component_power_audit(replace(portfolio, bundles=tuple(bundles)))


def test_power_cannot_ignore_tampered_fold_or_reserved_roster(portfolio):
    first, *others = portfolio.outer_folds
    contaminated = replace(first, training=first.training[:-1] + (first.held_out,))
    for forged in (replace(portfolio, outer_folds=(contaminated, *others)),
                   replace(portfolio, impossible_twins=portfolio.resolvable_twins)):
        with pytest.raises(ValueError, match="altered"):
            compute_v3_component_power_audit(forged)


def test_weak_alternative_holds_and_invalid_designs_fail_closed(portfolio):
    powerless = compute_v3_component_power_audit(portfolio, laws={"distribution": {0: 1}})
    assert powerless.status == "HOLD"
    assert all(r.power == 0 for _, _, r in powerless.cases)
    for kwargs in ({"alpha": 0.1}, {"stake": 11}, {"laws": {}},
                   {"laws": {"population": {1: 11}}}, {"laws": {"population": {1: 13}}},
                   {"laws": {"distribution": {1: 0.5}}}, {"laws": {"unknown": {1: 1}}}):
        with pytest.raises(ValueError):
            compute_v3_component_power_audit(portfolio, **kwargs)
    with pytest.raises(TypeError):
        compute_v3_component_power_audit(
            portfolio, laws={"distribution": {False: Fraction(1, 5), True: Fraction(4, 5)}})


def test_no_credit_for_pruned_recursion(monkeypatch, portfolio):
    def pruned(**kwargs):
        return design.CrossingPower(12, Fraction(40), None, Fraction(99, 100), None)

    monkeypatch.setattr(design, "prospective_crossing_power", pruned)
    with pytest.raises(ValueError, match="inexact"):
        compute_v3_component_power_audit(portfolio)


def test_prospective_design_and_freezes_are_explicit():
    root = Path(__file__).resolve().parents[2]
    doc = root / "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_A_V3_0.md"
    text = doc.read_text(encoding="utf-8")
    for phrase in (
        "ARENA_A_V3_STATUS = DESIGN_ONLY", "ARENA_A_V3_REAL_DATA_ACQUISITION = HOLD",
        "K0_V2_JOINT_VERDICT = HOLD_PERMANENT", "ARENA_A_V2_STATUS = K0_OPPORTUNITY_PASS_FROZEN",
        "K1_K3_UNLOCK = HOLD", "LIVE_LLM_SPEND = ZERO", "37/256", "S-_stat !=> T-_C0",
        "Even sums of one-based project position and slot receive C0; odd sums receive S-.",
        ", ".join(map(str, POSITION_FLOORS)), P8_GROUP, WIND_GROUP, "R2_HYDROLOGY_RESERVE",
    ):
        assert phrase in text
