"""Offline Cycle 30B checks. All station sets and proof obligations are invented."""

from dataclasses import replace
from itertools import combinations
from math import comb

import pytest

from hegel_dual.stage0 import arena_b_v22_scale_ladder as ladder


TRIO = ["Classical.choice", "Quot.sound", "propext"]
CHECKER = "Std.Tactic.BVDecide.LRAT.check_sound"
STOP = "STOP_INSUFFICIENT_INDEPENDENT_REGIONS"


def candidate(i, **changes):
    return replace(ladder.RegionCandidate(
        f"r{i}", i, frozenset({i}), parent_run_ids=frozenset({f"run{i}"}),
        profile_ids=frozenset({f"profile{i}"}), seed_ids=frozenset({f"seed{i}"}),
        derived_request_ids=frozenset({f"request{i}"}), lineage_resolved=True,
        derived_requests_audited=True), **changes)


def test_missing_ancestry_defaults_to_unresolved():
    roster = [ladder.RegionCandidate(str(i), i, {i}) for i in range(5)]
    assert all(not c.lineage_resolved and not c.derived_requests_audited for c in roster)
    result = ladder.select_independent_regions(roster)
    assert result.status == STOP and result.graph.disqualified == {str(i) for i in range(5)}


@pytest.mark.parametrize(("field", "value"), [
    ("parent_run_ids", set()),
    ("profile_ids", set()),
    ("seed_ids", set()),
    ("derived_requests_audited", False),
])
def test_missing_one_ancestry_requirement_disqualifies_region(field, value):
    roster = [candidate(i) for i in range(5)]
    roster[0] = replace(roster[0], **{field: value})
    result = ladder.select_independent_regions(roster)
    assert result.status == STOP and result.graph.disqualified == {"r0"}


def test_empty_derived_request_inventory_requires_explicit_audit():
    roster = [candidate(i, derived_request_ids=set()) for i in range(5)]
    assert ladder.select_independent_regions(roster).status == "SELECTED"
    roster[0] = replace(roster[0], derived_requests_audited=False)
    assert ladder.select_independent_regions(roster).status == STOP


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("station_ids", {1, 2}, "shared_station"),
    ("boundary_partner_stations", {1}, "cross_boundary_ban"),
    ("parent_run_ids", {"run1"}, "parent_run"),
    ("profile_ids", {"profile1"}, "profile"),
    ("seed_ids", {"seed1"}, "seed"),
    ("derived_request_ids", {"request1"}, "derived_request"),
])
def test_one_overlap_alone_blocks_selection(field, value, reason):
    roster = [candidate(1), candidate(2, **{field: value}), candidate(3), candidate(4), candidate(5)]
    graph = ladder.build_region_conflict_graph(roster)
    assert graph.edges == {("r1", "r2")}
    assert graph.conflict_reasons["r1", "r2"] == {reason}
    assert ladder.build_region_conflict_graph(reversed(roster)) == graph
    stopped = ladder.select_independent_regions(roster)
    assert stopped.status == STOP and stopped.region_ids == ()
    selected = ladder.select_independent_regions([*roster, candidate(6)])
    assert selected.region_ids == ("r1", "r3", "r4", "r5", "r6")
    assert selected.graph.edges == graph.edges


def test_boundary_ban_from_either_side_and_all_ancestry_edges_preserved():
    a = candidate(1, boundary_partner_stations={2, 99})
    b = candidate(2, seed_ids={"seed1"}, profile_ids={"profile1"}, parent_run_ids={"run1"})
    c = candidate(3, boundary_partner_stations={99})
    graph = ladder.build_region_conflict_graph((a, b, c))
    # Merely referencing the same outside station does not create a cut edge.
    assert graph.edges == {("r1", "r2")}
    assert graph.conflict_reasons["r1", "r2"] == {"cross_boundary_ban", "profile", "seed", "parent_run"}
    assert ladder.select_independent_regions((a, candidate(2)), 2).status == STOP


def test_exclude_unresolved_and_empty_even_when_highest_priority():
    roster = [candidate(0, lineage_resolved=False, boundary_partner_stations={3}),
              candidate(1, station_ids=set()), *(candidate(i) for i in range(2, 6))]
    stopped = ladder.select_independent_regions(roster)
    assert stopped.status == STOP
    assert stopped.graph.disqualified == {"r0", "r1"}
    assert stopped.graph.edges == {("r0", "r3")}
    assert ladder.select_independent_regions([*roster, candidate(6)]).region_ids == (
        "r2", "r3", "r4", "r5", "r6")
    for n in range(5):
        assert ladder.select_independent_regions(candidate(i) for i in range(n)).status == STOP


def test_priority_ties_are_input_independent_and_exact_search_can_skip_first():
    roster = [candidate(0, boundary_partner_stations={1, 2}), *(candidate(i) for i in range(1, 6))]
    chosen = ladder.select_independent_regions(reversed(roster))
    assert chosen.status == "SELECTED" and chosen.conflict_check == ()
    assert chosen.region_ids == ("r1", "r2", "r3", "r4", "r5")
    ties = [candidate(i, selection_rank=1) for i in range(6)] + [candidate(9, selection_rank=0)]
    for order in (ties, reversed(ties), ties[2:] + ties[:2]):
        assert ladder.select_independent_regions(order).region_ids == ("r0", "r1", "r2", "r3", "r9")


def test_exact_priority_against_exhaustive_oracle_on_all_five_vertex_graphs():
    pairs = tuple(combinations(range(5), 2))
    order = (4, 0, 3, 1, 2)
    for mask in range(1 << len(pairs)):
        edges = {edge for bit, edge in enumerate(pairs) if mask & (1 << bit)}
        roster = [candidate(i, selection_rank=order.index(i),
                            boundary_partner_stations={v for u, v in edges if u == i}) for i in range(5)]
        solution = next((group for group in combinations(order, 3)
                         if not edges.intersection(combinations(sorted(group), 2))), None)
        selected = ladder.select_independent_regions(roster, 3)
        assert selected.status == ("SELECTED" if solution else STOP)
        assert selected.region_ids == tuple(sorted(f"r{i}" for i in solution or ()))


@pytest.mark.parametrize("count", [0, -1, 1.0, True])
def test_reject_invalid_quota(count):
    with pytest.raises(ValueError, match="positive"):
        ladder.select_independent_regions([], count)


def test_ambiguous_descriptors_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        ladder.build_region_conflict_graph([candidate(1), candidate(2, region_id="r1")])
    with pytest.raises(ValueError, match="outside"):
        candidate(1, boundary_partner_stations={1})
    with pytest.raises(ValueError, match="station"):
        candidate(1, station_ids={True})
    with pytest.raises(ValueError, match="lineage"):
        candidate(1, lineage_resolved=1)
    with pytest.raises(ValueError, match="lineage"):
        candidate(1, derived_requests_audited=1)


def test_root_protection_with_native_denials_and_verified_extension():
    result = ladder.verify_root_protection_laws()
    assert result["unsat_restriction_refutes_root"] and result["root_unsat_verified"]
    assert result["subrequest_axioms"] == result["root_axioms"] == TRIO
    assert result["regional_sat_verified"] and result["regional_sat_root_status"] == "UNKNOWN"
    assert result["boundary_disjoint_extension"] == {1: 1, 2: 2, 3: 1, 4: 2}
    assert result["extension_axioms"] == [] and result["extension_root_status"] == "T_PLUS_CERT"


def test_no_truncation_missing_components_overlap_or_unchecked_cut():
    q, env = ladder._fixture("invented", 4, 2, ((1, 2), (3, 4)))
    left, right = ladder._part(q, (1, 2)), ladder._part(q, (3, 4))
    truncated = replace(left, active_domains={1: (1,), 2: (2,)})
    assert not ladder._inherited(q, truncated, env)
    a, b = (left, {1: 1, 2: 2}), (right, {3: 1, 4: 2})
    for parts in ((a,), (a, b, a), ((truncated, a[1]), b), (a, (right, {3: 1, 4: 1}))):
        assert ladder._disjoint_extension(q, env, parts) is None
    # Even a cut satisfied by this assignment disallows the disjointness shortcut.
    crossed = replace(env, interference=(*env.interference, ((1, 1), (4, 1))))
    assert ladder._disjoint_extension(q, crossed, (a, b)) is None


def test_native_regional_certificate_cannot_be_rebound_or_lifted_to_sat_root():
    q, env = ladder._fixture("root", 4, 2, ((1, 2), (3, 4)))
    sub = ladder._part(q, (1, 2))
    report = ladder._lean_sat(sub, env, ladder.encode_repacking_to_cnf(sub, env), {1: 1, 2: 2})
    bridge = ladder._identity_bridge(q, env)
    pair = ladder.PairedExecution(bridge.initial_state())
    with pytest.raises(ValueError, match="another request"):
        ladder._attempt(pair, bridge, report)
    with pytest.raises(ValueError, match="illegal lift"):
        ladder._attempt(pair, bridge, report, restriction=sub)
    assert not pair.state.evidence and not pair.flat.evidence_tbl


def test_sat_replay_refuses_erased_triangle_bans_before_lean(monkeypatch):
    q, env = ladder._fixture("triangle", 3, 2, ((1, 2), (1, 3), (2, 3)))
    cnf = ladder.encode_repacking_to_cnf(q, env)
    altered = replace(cnf, interference=())
    assert altered.semantic_digest == cnf.semantic_digest
    monkeypatch.setattr(ladder, "_kernel", lambda *a, **kw: pytest.fail("unverified input reached Lean"))
    report = ladder._lean_sat(q, env, altered, {1: 1, 2: 1, 3: 1})
    assert report == dict(verified=False, reason="INVALID_ENCODING", axioms=[], theorem_axioms={})
    bridge = ladder._identity_bridge(q, env)
    pair = ladder.PairedExecution(bridge.initial_state())
    with pytest.raises(ValueError, match="unverified source"):
        ladder._attempt(pair, bridge, report)
    assert not pair.state.evidence and not pair.flat.evidence_tbl


def test_sat_replay_checks_request_environment_and_assignment_before_lean(monkeypatch):
    q, env = ladder._fixture("edge", 2, 2, ((1, 2),))
    cnf = ladder.encode_repacking_to_cnf(q, env)
    assignment = {1: 1, 2: 2}
    monkeypatch.setattr(ladder, "_kernel", lambda *a, **kw: pytest.fail("unverified input reached Lean"))
    for request, environment, witness in (
        (replace(q, request_id="other"), env, assignment),
        (q, replace(env, interference=()), assignment),
        (q, env, {1: 1, 2: 1}),
    ):
        assert ladder._lean_sat(request, environment, cnf, witness)["verified"] is False


@pytest.mark.parametrize("fault", ["missing_axiom", "extra_axiom", "missing_theorem", "timeout"])
def test_reject_unqualified_lrat_reports(monkeypatch, fault):
    q, env = ladder._fixture("triangle", 3, 2, ((1, 2), (1, 3), (2, 3)))
    cnf = ladder.encode_repacking_to_cnf(q, env)
    actions = ladder.generate_synthetic_lrat_proof(cnf)
    deps = dict.fromkeys((CHECKER, "cnf_unsat", "semantic_to_cnf", "repacking_unsat"), TRIO)
    if fault == "missing_axiom":
        deps[CHECKER] = TRIO[:-1]
    elif fault == "extra_axiom":
        deps["semantic_to_cnf"] = [*TRIO, "sorryAx"]
    elif fault == "missing_theorem":
        del deps["repacking_unsat"]
    altered = dict(verified=fault != "timeout", theorem_axioms=deps, axioms=TRIO,
                   cnf_sha256=cnf.semantic_digest, proof_sha256=ladder.engine.canonical_semantic_hash(actions))
    monkeypatch.setattr(ladder, "verify_cnf_unsat_lean435", lambda *a, **kw: altered)
    with pytest.raises(ValueError, match="unqualified LRAT"):
        ladder._denial(cnf, actions)


@pytest.fixture(scope="module")
def measured():
    return ladder.run_synthetic_scale_ladder()


def test_ladder_prequalification_and_all_baselines(measured):
    assert measured["status"] == "DESIGN_ONLY" and measured["lean_version"] == "4.35.0"
    assert measured["wall_sec"] > 0
    assert set(measured["baseline_controls_sec"]) == {
        "IDENTICAL_QUERY", "RENAMED_DUPLICATE", "SYNTACTIC_INCLUSION",
        "ELEMENTARY_CONTAINMENT", "RENAMED_CONTAINMENT",
    }
    for n in (3, 4):
        result = measured["transitions"][f"K{n}"]
        assert result["verified"] and result["support"] == tuple(range(1, n + 1))
        assert result["o5_axioms"] == []
        assert result["o5_theorem_axioms"] == {"binary": [], "unary": [], "conjunction": []}


def test_native_unsat_scaling_and_transport(measured):
    rows = measured["unsat"]
    keys = ("rung", "stations", "channels_per_station", "edge_count", "minimal_support_size",
            "clause_count", "lrat_steps", "lrat_bytes", "dpll_propagations")
    assert [tuple(row[k] for k in keys) for row in rows] == [
        ("U1", 3, 2, 3, 3, 12, 2, 80, 3),
        ("U2", 4, 3, 6, 4, 34, 6, 379, 11),
        ("U3", 6, 2, 6, 3, 24, 2, 83, 3),
        ("U4", 8, 3, 12, 4, 68, 6, 436, 11),
        ("U5", 4, 3, 6, 4, 34, 6, 379, 11),
        ("U6", 3, 2, 3, 3, 12, 2, 80, 3),
    ]
    assert rows[3]["density"] > rows[2]["density"]
    assert [r["baseline_kind"] for r in rows] == (
        ["IDENTICAL_QUERY"] * 2 + ["SYNTACTIC_INCLUSION"] * 2 + ["STRICT_PROJECTION_TRANSPORT"] * 2)
    for row in rows:
        expected = {CHECKER, "cnf_unsat", "semantic_to_cnf", "repacking_unsat"}
        if row["rung"] in ("U5", "U6"):
            expected.update(("transport", "target_unsat"))
            assert row["target"]["channels_per_station"] == 2 * row["channels_per_station"]
            assert row["target"]["clause_count"] == (176 if row["rung"] == "U5" else 57)
        deps = row["theorem_axioms"]
        assert deps.keys() == expected and deps[CHECKER] == row["axioms"] == TRIO
        assert all(set(xs) <= set(TRIO) for xs in deps.values())
        assert row["encode_emit_sec"] >= 0 and row["lean_replay_sec"] > 0


def test_native_sat_scaling_and_zero_axioms(measured):
    rows = measured["sat"]
    keys = ("rung", "stations", "channels_per_station", "edge_count", "clause_count", "search_nodes")
    assert [tuple(row[k] for k in keys) for row in rows] == [
        ("S1", 6, 3, 5, 39, 9), ("S2", 10, 3, 14, 90, 20), ("S3", 14, 4, 35, 251, 33),
    ]
    for row in rows:
        assert row["direct_verified"] and row["embedding_verified"] and row["baseline_kind"] == "INVALID"
        assert row["axioms"] == [] and row["theorem_axioms"]["repacking_sat"] == []
        assert all(xs == [] for xs in row["theorem_axioms"].values())
        assert row["lean_sat_verify_sec"] > 0
        for key in ("search_sec", "encode_sec", "direct_verify_sec", "embedding_verify_sec"):
            assert row[key] >= 0


def test_every_rung_refuses_stale_reuse_and_times_out_without_hard_credit(measured):
    for row in measured["unsat"] + measured["sat"]:
        assert row["lean_verified"] and row["invalidation_refused"]
        assert row["invalidations"] == dict.fromkeys(
            ("source_version", "target_version", "revoke_source"), "TRANSPORT_REFUSED")
        assert row["timeout_unsolved_verified"] and row["timeout_status"] == "UNKNOWN"
        assert row["timeout_hard_credit"] == 0
        assert row["density"] == row["edge_count"] / comb(row["stations"], 2)
        assert row["canonicalization_sec"] >= 0 and row["baseline_check_sec"] >= 0
        assert row["invalidation_sec"] > 0
