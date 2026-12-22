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


@pytest.mark.parametrize("field", ("unit_id", "row_ids"))
def test_cross_project_identity_collision_blocks_eighth_fold(projects, field):
    last = projects[-1]
    duplicate = replace(last.units[0], **{field: getattr(projects[0].units[0], field)})
    tampered = replace(last, units=(duplicate,) + last.units[1:])
    audit = audit_v3_portfolio_design(projects[:-1] + (tampered,), MINIMUM)
    assert audit.status == "STOP_INSUFFICIENT_PRIMARY_LINEAGES"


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


def test_priority_and_immutable_rosters_are_required(projects, portfolio):
    with pytest.raises(ValueError, match="priority"):
        audit_v3_portfolio_design(set(projects), MINIMUM)
    with pytest.raises(ValueError, match="immutable"):
        replace(portfolio, candidates=list(projects))
    with pytest.raises(ValueError, match="bundle index"):
        replace(portfolio.bundles[0], slot=True)


def test_exact_component_floor_and_independent_calibration():
    counts = (44, 55, 40, 51, 40, 51, 40, 51)
    projects = tuple(_project(f"threshold-{i}", n) for i, n in enumerate(counts))
    audit = audit_v3_portfolio_design(projects, MINIMUM)
    assert audit.status == PASS
    assert tuple(sum(map(len, a.pools.values())) for a in audit.allocations) == counts
    short = projects[:-1] + (replace(projects[-1], requires_calibration_pool=True),)
    stopped = audit_v3_portfolio_design(short, MINIMUM)
    assert stopped.status == "STOP_INSUFFICIENT_PRIMARY_LINEAGES"
    assert stopped.exclusions == ((projects[-1].project_id, TOO_FEW),)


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
    ):
        assert phrase in text
