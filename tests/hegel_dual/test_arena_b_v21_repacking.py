"""Cycle 22. Only constructed graphs and solver traces, including the controls."""

import json
from dataclasses import replace
from hashlib import sha256
from itertools import combinations, product

import pytest

from hegel_dual.adapters import PairedExecution
from hegel_dual.controls.flat_exact import flat_revoke_dependency, flat_update_context
from hegel_dual.core.engine import revoke_dependency, update_context
from hegel_dual.core.schema import ActionTuple, EvidenceStatus as S, ObservationRecord
from hegel_dual.stage0 import arena_b_v21_repacking as b


def clique(n=3, channels=(1, 2)):
    stations = tuple(range(1, n + 1))
    domains = dict.fromkeys(stations, channels)
    edges = tuple(((u, c), (v, c)) for u, v in combinations(stations, 2) for c in channels)
    env = b.RepackingEnvironment(stations, domains, edges, "fixed")
    req = b.RepackingRequest("request", "client", "regime", "trajectory", "profile",
                             stations, domains, (), env.policy_id)
    return req, env


def external(req, name="target", **kwargs):
    return replace(req, request_id=name, client_id=name, trajectory_id=name, profile_id=name, **kwargs)


def identity(req):
    return b.RepackingProjectionMap({u: u for u in req.active_stations},
                                   {u: {c: c for c in d} for u, d in req.active_domains.items()})


def assert_many_to_one(bridge):
    assert bridge.kind == "STRICT_PROJECTION_TRANSPORT"
    assert any(len(set(m.values())) < len(m) for m in bridge.mapping.channel_maps.values())
    for q, r in product(b._endpoint_forms(bridge.source, bridge.env_source),
                        b._endpoint_forms(bridge.target, bridge.env_target)):
        assert not b._isomorphic(q, bridge.env_source, r, bridge.env_target, containment=True)


def branch_case(name="target", variant="west"):
    source, env = clique()
    bridge = b.tagged_projection(source, env, name, variant=variant)
    base, triangle = clique(3, (1, 2, 3))
    domains = {s: cs + bridge.target.active_domains[s] for s, cs in base.active_domains.items()}
    domains[4] = (0, 1)
    bans = tuple(((4, pivot), (s, c)) for pivot, req in enumerate((base, bridge.target))
                 for s, cs in req.active_domains.items() for c in cs)
    other = b.RepackingEnvironment(tuple(domains), domains,
                                   triangle.interference + bridge.env_target.interference + bans, "fixed")
    root = external(base, name, active_stations=tuple(domains), active_domains=domains)
    target = b.condition_repacking(root, other, 4, 0)
    return replace(bridge, target=target, env_target=other), root


def graph_assignments(req):
    return (dict(zip(req.active_stations, row)) for row in product(*req.active_domains.values()))


def test_graph_normalization_assignment_and_authenticated_embedding():
    q, env = clique(3, (1, 2, 3))
    edges = tuple((b_, a) for a, b_ in reversed(env.interference)) + env.interference
    env2 = replace(env, interference=edges, stations=(3, 1, 2))
    assert env.semantic_digest == env2.semantic_digest
    with pytest.raises(TypeError):
        q.active_domains[1] = (9,)
    with pytest.raises(ValueError):
        replace(q, active_domains=dict(q.active_domains) | {1: ()})
    with pytest.raises(ValueError):
        replace(env, interference=(((1, 1), (1, 2)),))
    with pytest.raises(ValueError):
        b.encode_repacking_to_cnf(replace(q, active_domains=dict(q.active_domains) | {1: (8,)}), env)
    encoded = b.encode_repacking_to_cnf(q, env)
    assert encoded == b.encode_repacking_to_cnf(q, env2)
    assert len(encoded.variables) == len(encoded.var_of) == 9
    assert len(encoded.clauses) == 3 + 9 + 9
    assert all(encoded.choice_of[n] == pair for pair, n in encoded.var_of.items())
    assert encoded.bijection_sha256 == b.digest(tuple(encoded.choice_of.items()))
    valid = [x for x in graph_assignments(q) if b.verify_repacking_assignment(q, env, x)]
    assert len(valid) == 6
    assert all(b.verify_semantic_to_cnf_embedding(q, env, encoded, x) for x in valid)
    for bad in ({1: 1}, {1: True, 2: 2, 3: 3}, {1: 1, 2: 1, 3: 2},
                {1: 1, 2: 2, 3: 3, 4: 1}, {1: 1, 2: 2, 3: 4}):
        assert not b.verify_repacking_assignment(q, env, bad)
        assert not b.verify_semantic_to_cnf_embedding(q, env, encoded, bad)
    assert not b.generate_synthetic_lrat_proof(encoded)
    assert not b.verify_semantic_to_cnf_embedding(external(q), env, encoded, valid[0])


def test_cnf_tampering_fails_before_kernel(monkeypatch):
    q, env = clique()
    encoded = b.encode_repacking_to_cnf(q, env)
    actions = b.generate_synthetic_lrat_proof(encoded)
    monkeypatch.setattr(b, "_kernel", lambda *_a, **_kw: pytest.fail("reached Lean"))
    for altered in (replace(encoded, variables=encoded.variables[::-1]),
                    replace(encoded, bijection_sha256="0" * 64),
                    replace(encoded, domains=encoded.domains[:-1]),
                    replace(encoded, interference=encoded.interference[:-1]),
                    replace(encoded, clauses=encoded.clauses[:-1]),
                    replace(encoded, clauses=((True, 2), *encoded.clauses[1:]))):
        assert not b.verify_cnf_unsat_lean435(altered, actions)["verified"]
        with pytest.raises(ValueError):
            b.generate_synthetic_lrat_proof(altered)
    assert b.repacking_source_refutation(q, env, encoded, actions, "wrong context") is None
    assert b.repacking_source_refutation(external(q), env, encoded, actions, env.semantic_digest) is None


def test_qualify_checker_and_enforce_axiom_boundary():
    result = b.qualify_lean435_lrat_checker()
    assert result["verified"] and "4.35.0" in result["version"]
    assert set(result["axioms"]) == {"propext", "Classical.choice", "Quot.sound"}
    assert set(result["theorem_axioms"][b._LRAT + ".check_sound"]) == b.EXPECTED_CHECK_SOUND_AXIOMS
    assert result["import_closure_sha256"] == b._IMPORT_PINS[b._LRAT + ".Checker"]
    assert not result["production_authorized"]
    # Check the rejection path with an isolated, deliberately untrusted theorem.
    bad = b._kernel("import Init\naxiom extra : False\ntheorem injected : False := extra",
                    ("injected",))
    assert not bad["verified"] and bad["reason"] == "AXIOMS" and bad["axioms"] == ["extra"]


def test_unqualified_import_and_changed_import_closure_fail_closed(monkeypatch):
    def missing_regions(*args, **kwargs):
        return b.lean._Result(0, "", "")

    monkeypatch.setattr(b.lean, "_run", missing_regions)
    # Bypass the process-local qualification cache to simulate a fresh worker.
    monkeypatch.setattr(b, "_import_closure", b._import_closure.__wrapped__)
    for module, error in (("Lean.Environment", "unqualified proof import"),
                          (b._LRAT + ".Checker", "changed import closure")):
        result = b._kernel(f"import {module}\ntheorem trivialProof : True := trivial", ("trivialProof",))
        assert not result["verified"] and result["error"] == error


@pytest.mark.parametrize("name, drift", (
    (b._LRAT + ".check_sound", ["propext", "Quot.sound"]),
    (b._LRAT + ".check_sound", ["propext", "Quot.sound", "Classical.choice", "extra"]),
    ("cnf_unsat", ["Lean.ofReduceBool"]), ("semantic_to_cnf", ["sorryAx"]),
    ("repacking_unsat", ["Lean.trustCompiler"]), ("transport", ["userAxiom"]),
    ("target_unsat", None),
))
def test_lrat_drift_rejected_despite_passing_aggregate(monkeypatch, name, drift):
    bridge, _ = branch_case()
    encoded = b.encode_repacking_to_cnf(bridge.source, bridge.env_source)
    actions = b.generate_synthetic_lrat_proof(encoded)

    def drifted_kernel(source, names, **kwargs):
        expected = sorted(b.EXPECTED_CHECK_SOUND_AXIOMS)
        deps = dict.fromkeys(names, expected)
        if drift is None:
            del deps[name]
        else:
            deps[name] = drift
        return dict(verified=True, reason="OK", axioms=expected, theorem_axioms=deps)

    monkeypatch.setattr(b, "_kernel", drifted_kernel)
    result = b.verify_cnf_unsat_lean435(encoded, actions, bridge=bridge)
    assert not result["verified"] and result["reason"] == "AXIOMS"


@pytest.mark.parametrize("n", [3, 4, 6, 8])
def test_lrat_qualification_scaling(n):
    q, env = clique(n)
    encoded = b.encode_repacking_to_cnf(q, env)
    actions = b.generate_synthetic_lrat_proof(encoded)
    assert actions == b.generate_synthetic_lrat_proof(encoded)
    assert len(actions) >= 2 and actions[0].clause and not actions[-1].clause
    report = b.verify_cnf_unsat_lean435(encoded, actions)
    assert report["verified"], report
    assert report["theorem_axioms"].keys() == {
        "Std.Tactic.BVDecide.LRAT.check_sound", "cnf_unsat", "semantic_to_cnf", "repacking_unsat"}
    assert all(set(deps) <= {"propext", "Classical.choice", "Quot.sound"}
               for deps in report["theorem_axioms"].values())
    assert not {"sorryAx", "Lean.ofReduceBool", "Lean.trustCompiler"}.intersection(report["axioms"])
    assert report["wall_seconds"] > 0 and 0 < report["proof_bytes"] < report["source_bytes"]
    print(json.dumps(dict(stations=n, clauses=len(encoded.clauses),
                          **{k: report[k] for k in ("steps", "proof_bytes", "source_bytes",
                                                   "wall_seconds", "axioms")})))


def test_deeper_dpll_refutation_and_semantic_theorem():
    q, env = clique(4, (1, 2, 3))
    encoded = b.encode_repacking_to_cnf(q, env)
    actions = b.generate_synthetic_lrat_proof(encoded)
    assert any(len(a.clause) >= 2 for a in actions)
    result = b.verify_cnf_unsat_lean435(encoded, actions)
    assert result["verified"], result


def test_turn10_four_station_tag_projection_exhaustive_and_kernel():
    source, env = clique(4, (1, 2, 3))
    stations = source.active_stations
    values = tuple(range(6))
    domains = dict.fromkeys(stations, values)
    target = external(source, active_domains=domains)

    def color(c):
        return 1 + c // 2

    def allowed(u, v, x, y):
        return (color(x) != color(y)
                and ((u, v) not in ((1, 2), (3, 4)) or x % 2 == y % 2)
                and not ((u, v) == (1, 3) and (color(x), color(y)) == (1, 2)))

    bans = tuple(((u, x), (v, y)) for u, v in combinations(stations, 2)
                 for x, y in product(values, repeat=2) if not allowed(u, v, x, y))
    other = b.RepackingEnvironment(stations, domains, bans, env.policy_id)
    mapping = b.RepackingProjectionMap({s: s for s in stations},
                                      {s: {x: color(x) for x in values} for s in stations})
    bridge = b.classify_repacking_bridge(source, target, env, other, mapping)
    assert_many_to_one(bridge)
    assert bridge.primary_credit and bridge.witness == ((1, 1), (3, 2))
    assert b._reduce_dominated(target, other)[0].active_domains == domains

    def count(ids):
        q = b._restrict(target, ids)
        return sum(b.verify_repacking_assignment(q, other, y) for y in graph_assignments(q))

    assert count(stations) == 0
    assert [count(face) for face in combinations(stations, 3)] == [20, 24, 20, 24]
    encoded = b.encode_repacking_to_cnf(source, env)
    proof = b.generate_synthetic_lrat_proof(encoded)
    result = b.verify_cnf_unsat_lean435(encoded, proof, bridge=bridge)
    assert result["verified"], result
    assert result["theorem_axioms"].keys() == {
        b._LRAT + ".check_sound", "cnf_unsat", "semantic_to_cnf",
        "repacking_unsat", "transport", "target_unsat",
    }


def test_branch_transport_checks_all_tuples_and_excludes_only_residual():
    bridge, root = branch_case()
    source, target, env, other = bridge.source, bridge.target, bridge.env_source, bridge.env_target
    assert target.active_domains == dict.fromkeys((1, 2, 3), (7, 8, 9, 10))
    assert b.verify_projection_map(source, target, env, other, bridge.mapping)
    assert bridge.witness == ((1, 1), (3, 2))
    assert_many_to_one(bridge)
    assert bridge.primary_credit
    xs, ys = list(graph_assignments(source)), list(graph_assignments(target))
    assert (len(xs), len(ys)) == (8, 64)
    for y in ys:
        x = bridge.mapping.project(y)
        assert x in xs
        for u, v in combinations(x, 2):
            assert ((u, y[u]), (v, y[v])) in other.interference or x[u] != x[v]
    assert not any(b.verify_repacking_assignment(target, other, y) for y in ys)
    alternate = b.condition_repacking(root, other, 4, 1)
    solutions = [y for y in graph_assignments(alternate) if b.verify_repacking_assignment(alternate, other, y)]
    assert len(solutions) == 6 and all(b.verify_repacking_assignment(root, other, y | {4: 1})
                                       for y in solutions)
    with pytest.raises(ValueError):
        b.encode_repacking_to_cnf(replace(alternate, branch_path=target.branch_path), other)
    state = bridge.initial_state()
    root_claim = b._claim(root, other)
    alt_claim = b._claim(alternate, other)
    pair = PairedExecution(replace(state, claims=(*state.claims, root_claim, alt_claim)))
    witness, receipt, action = certify(pair, bridge)
    for claim in (root_claim, alt_claim):
        refused = pair.commit(replace(action, claim_id=claim.claim_id),
                              ObservationRecord(receipt=receipt), "wrong scope")
        assert refused.verdict == "TRANSPORT_REFUSED"
    event = pair.commit(action, ObservationRecord(receipt=receipt), "branch")
    assert event.verdict == S.T_MINUS_C0 and event.action.witness_id == witness
    assert tuple(e.claim_id for e in pair.state.evidence) == tuple(c.claim_id for c in bridge.claims)
    assert receipt.direction == "TARGET_IMPLIES_SOURCE"
    pair.compare()


def test_missing_target_edge_and_changed_policy():
    bridge, root = branch_case()
    a, t, s, e, m = (bridge.source, bridge.target, bridge.env_source, bridge.env_target, bridge.mapping)

    def branch(environment):
        return b.condition_repacking(replace(root, policy_id=environment.policy_id), environment, 4, 0)

    missing = replace(e, interference=tuple(edge for edge in e.interference
                                            if {v for v, _ in edge} != {2, 3}))
    assert not b.verify_projection_map(a, branch(missing), s, missing, m)
    one = replace(e, interference=tuple(edge for edge in e.interference if edge != ((2, 7), (3, 7))))
    assert not b.verify_projection_map(a, branch(one), s, one, m)
    changed = replace(e, policy_id="changed")
    assert not b.verify_projection_map(a, t, s, changed, m)
    new = branch(changed)
    assert not b.verify_projection_map(a, new, s, changed, m)
    scoped = replace(m, policy_translation=("changed", "fixed"))
    assert not b.verify_projection_map(a, replace(t, policy_id="changed"), s, changed, scoped)
    assert b.verify_projection_map(a, new, s, changed, scoped)
    altered = replace(one, policy_id="changed")
    assert not b.verify_projection_map(a, branch(altered), s, altered, scoped)


def test_branch_provenance_rejects_fake_feasible_pivot_and_forged_residuals():
    bridge, root = branch_case()
    dead, env = bridge.target, bridge.env_target
    assert dead.root_request == root and dead.root_request_digest == root.semantic_digest
    other = b.condition_repacking(root, env, 4, 1)
    forged = replace(dead, branch_path=((4, 1),))
    encoded = b.encode_repacking_to_cnf(dead, env)
    proof = b.generate_synthetic_lrat_proof(encoded)
    variants = (forged, replace(forged, branch_digest=other.branch_digest),
                replace(dead, root_request=None), replace(dead, root_request_digest="0" * 64),
                replace(dead, root_request=external(root, "changed")),
                replace(dead, active_stations=(1, 2), active_domains={1: (1,), 2: (1, 3)}),
                replace(dead, active_domains=dict(dead.active_domains) | {3: (1,)}))
    for target in variants:
        altered = replace(bridge, target=target)
        assert altered.witness is None and altered.kind == "INVALID" and not altered.primary_credit
        with pytest.raises(ValueError):
            b.encode_repacking_to_cnf(target, env)
        assert b.repacking_source_refutation(target, env, replace(encoded, request=target),
                                             proof, env.semantic_digest) is None
    result = b.run_synthetic_repacking_session([replace(bridge, target=forged)],
                                               offline_auditor=lambda _: True)
    try:
        assert not result["credited"]
        assert result["counters"]["valid_maps"] == result["counters"]["novel_target_exclusions"] == 0
    finally:
        result["trace_path"].unlink()


def test_multi_pivot_replay_binds_original_order_and_environment():
    bridge, root = branch_case()
    env = bridge.env_target
    first = b.condition_repacking(root, env, 4, 1)
    left = b.condition_repacking(b.condition_repacking(first, env, 1, 1), env, 2, 2)
    right = b.condition_repacking(b.condition_repacking(first, env, 2, 2), env, 1, 1)
    assert left.root_request == right.root_request == root
    assert left.active_domains == right.active_domains == {3: (3,)}
    assert all(b.verify_repacking_assignment(q, env, {3: 3}) for q in (left, right))
    assert b._claim(left, env) != b._claim(right, env)
    assert not b.verify_repacking_assignment(replace(left, branch_path=right.branch_path), env, {3: 3})
    changed = replace(env, interference=env.interference + (((1, 2), (4, 1)),))
    assert not b.verify_repacking_assignment(left, changed, {3: 3})


def test_invalid_projection_excluded_from_denominators_despite_identical_query():
    q, env = clique()
    env = replace(env, interference=tuple(e for e in env.interference if e[1][0] - e[0][0] == 1))
    target = external(q)
    mapping = replace(identity(q), station_map={1: 2, 2: 1, 3: 3})
    invalid = b.RepackingBridge(q, target, env, env, mapping)
    valid = replace(invalid, target=external(q, "another"), mapping=identity(q))
    assignment = {1: 1, 2: 2, 3: 1}
    assert b.verify_repacking_assignment(target, env, assignment)
    assert not b.verify_repacking_assignment(q, env, mapping.project(assignment))
    assert invalid.witness is None and valid.witness == ()
    result = b.run_synthetic_repacking_session((invalid, valid), offline_auditor=lambda _: True)
    try:
        counts = result["counters"]
        assert counts["raw_expansions"] == 2
        assert counts["valid_maps"] == counts["unique_independent_client_pairs"] == 1
        ledger = result["competing_baseline_ledger"]
        assert [row["kind"] for row in ledger] == ["IDENTICAL_QUERY"] * 2
        assert [row["valid_map"] for row in ledger] == [False, True]
        assert not result["credited"]
    finally:
        result["trace_path"].unlink()


def test_reversed_inclusion_partial_noninjective_extra_and_vacuous_maps():
    bridge, _ = branch_case()
    a, t, s, e, m = (bridge.source, bridge.target, bridge.env_source, bridge.env_target, bridge.mapping)
    reverse = replace(m, channel_maps={u: {1: 7, 2: 8} for u in a.active_stations})
    assert not b.verify_projection_map(t, a, e, s, reverse)
    for bad in (replace(m, station_map={1: 1, 2: 2, 3: 2}),
                replace(m, station_map={1: 1, 2: 2, 3: 3, 4: 4}),
                replace(m, channel_maps=dict(m.channel_maps) | {1: dict(m.channel_maps[1]) | {11: 1}}),
                replace(m, channel_maps=dict(m.channel_maps) | {2: {7: 1}}),
                replace(m, channel_maps=dict(m.channel_maps) | {2: dict(m.channel_maps[2]) | {8: 4}})):
        assert not b.verify_projection_map(a, t, s, e, bad)
    assert not b.verify_projection_map(a, t, replace(s, interference=()), e, m)
    assert not replace(bridge, target=replace(t, profile_id=a.profile_id)).primary_credit
    assert not replace(bridge, target=replace(t, trajectory_id=a.trajectory_id)).primary_credit
    isolated = replace(e, stations=(*e.stations, 5), domains=dict(e.domains) | {5: (1,)})
    root = replace(t.root_request, active_stations=isolated.stations, active_domains=isolated.domains)
    rider = b.condition_repacking(root, isolated, 4, 0)
    assert not b.verify_projection_map(a, rider, s, isolated, m)


def certify(pair, bridge):
    src, dst = bridge.claims
    enc = b.encode_repacking_to_cnf(bridge.source, bridge.env_source)
    actions = b.generate_synthetic_lrat_proof(enc)
    denial = b.repacking_source_refutation(bridge.source, bridge.env_source, enc, actions, src.context_id)
    event = pair.commit(ActionTuple("ATTEMPT_CANDIDATE", src.claim_id),
                        ObservationRecord(receipt=denial), "direct")
    assert event.verdict == S.T_MINUS_C0
    witness = event.evidence_id
    receipt = b.repacking_target_exclusion(bridge, pair.state, witness, enc, actions)
    assert receipt.verified and receipt.neg_rechecked
    assert dict(receipt.dependencies) == {
        witness: pair.state.evidence[0].version,
        "claim:" + src.claim_id: src.claim_version, "claim:" + dst.claim_id: dst.claim_version}
    return witness, receipt, ActionTuple("REUSE_WITNESS", dst.claim_id, witness, bridge.bridge_id)


@pytest.fixture(scope="module")
def signed_bridge():
    bridge, _ = branch_case()
    pair = PairedExecution(bridge.initial_state())
    return bridge, pair, certify(pair, bridge)


@pytest.mark.parametrize("change", ["source", "target", "revoke", "context"])
def test_both_engines_refuse_prechecked_stale_transport(signed_bridge, change):
    bridge, original, (witness, receipt, action) = signed_bridge
    pair = PairedExecution(bridge.initial_state())
    paid = original.state.audit[0]
    pair.commit(paid.action, paid.observation, paid.rng_token)
    if change == "revoke":
        pair.state = revoke_dependency(pair.state, witness)
        pair.flat = flat_revoke_dependency(pair.flat, witness)
    elif change == "context":
        key = bridge.claims[1].context_id
        pair.state = update_context(pair.state, key, "changed")
        pair.flat = flat_update_context(pair.flat, key, "changed")
    else:
        index = int(change == "target")
        claims = list(pair.state.claims)
        claims[index] = replace(claims[index], claim_version="mutated")
        pair.state = replace(pair.state, claims=tuple(claims))
        pair.flat = replace(pair.flat, claims_tbl={c.claim_id: c for c in claims})
    pair.compare()
    encoded = b.encode_repacking_to_cnf(bridge.source, bridge.env_source)
    actions = b.generate_synthetic_lrat_proof(encoded)
    assert b.repacking_target_exclusion(bridge, pair.state, witness, encoded, actions) is None
    event = pair.commit(action, ObservationRecord(receipt=receipt), "stale")
    assert event.verdict == pair.flat.log_tbl[1].verdict == "TRANSPORT_REFUSED"
    assert len(pair.state.evidence) == 1


def test_core_verdict_timeout_and_corrupt_proof_cannot_create_knowledge(monkeypatch):
    bridge, _ = branch_case()
    q, env = bridge.source, bridge.env_source
    encoded = b.encode_repacking_to_cnf(q, env)
    actions = b.generate_synthetic_lrat_proof(encoded)
    last = actions[-1]
    bad = (None, "UNKNOWN", "UNSAT", {"core": (1, 2, 3)}, (), actions[:-1],
           actions + (last,), (*actions[:-1], replace(last, hints=last.hints[::-1])),
           (*actions[:-1], replace(last, hints=last.hints + (1,))),
           (*actions[:-1], replace(last, clause_id=0)))
    for evidence in bad + (actions,):
        if evidence == actions:
            monkeypatch.setattr(b.lean, "_run", lambda *_a, **_kw: b.lean._Result(-9, "", "TIMEOUT", True))
        pair = PairedExecution(bridge.initial_state())
        receipt = b.repacking_source_refutation(q, env, encoded, evidence, env.semantic_digest)
        assert receipt is None
        event = pair.commit(ActionTuple("ATTEMPT_CANDIDATE", bridge.claims[0].claim_id),
                            ObservationRecord(receipt=receipt), "failed")
        assert event.verdict == S.UNKNOWN and not pair.state.evidence and not pair.flat.evidence_tbl


def test_corrupt_hint_is_rejected_by_lean_independently():
    q, env = clique()
    encoded = b.encode_repacking_to_cnf(q, env)
    a, last = b.generate_synthetic_lrat_proof(encoded)
    source, _ = b._lean_refutation(encoded, (a, replace(last, hints=(1,))))
    report = b._kernel(source, ("cnf_unsat",))
    assert not report["verified"] and report["reason"] == "KERNEL"


def test_four_baselines_quarantined_even_with_alternative_map():
    q, env = clique()
    same = external(q, "identical")
    renamed, other = clique(3, (3, 4))
    renaming = replace(identity(q), channel_maps={s: {3: 1, 4: 2} for s in q.active_stations})
    larger, large_env = clique(4)
    narrow = external(q, "narrow", active_domains={1: (1,), 2: (1, 2), 3: (1, 2)})
    swap = replace(identity(q), channel_maps={1: {1: 2}, 2: {1: 2, 2: 1}, 3: {1: 2, 2: 1}})
    cases = (b.RepackingBridge(q, same, env, env, identity(q)),
             b.RepackingBridge(q, external(renamed, "renamed"), env, other, renaming),
             b.RepackingBridge(q, external(larger, "larger"), env, large_env, identity(q)),
             b.RepackingBridge(q, narrow, env, env, swap))
    expected = ["IDENTICAL_QUERY", "RENAMED_DUPLICATE", "SYNTACTIC_INCLUSION",
                "ELEMENTARY_CONTAINMENT"]
    assert [c.kind for c in cases] == expected
    assert all(not c.primary_credit for c in cases)
    result = b.run_synthetic_repacking_session(cases, offline_auditor=lambda _: True)
    try:
        assert [row["kind"] for row in result["competing_baseline_ledger"]] == expected
        assert result["counters"]["credited_certificates"] == 0 and not result["credited"]
    finally:
        result["trace_path"].unlink()


def test_turn10_original_and_relabeled_clients_receive_zero_incremental_credit():
    source, env = clique()
    variants = []
    for name, domains in (("west", {1: (7,), 2: (7, 8, 9), 3: (7, 8, 9)}),
                          ("north", dict.fromkeys(source.active_stations, (7, 8)))):
        bans = tuple(((u, x), (v, y)) for u, v in combinations(domains, 2)
                     for x, y in product(domains[u], domains[v]) if x % 2 == y % 2)
        if name == "north":
            bans += tuple(((u, 8), (v, 7)) for u, v in ((1, 2), (2, 3), (3, 1)))
        for shift in (0, 6):
            active = {s: tuple(c - shift for c in cs) for s, cs in domains.items()}
            edges = tuple(((u, x - shift), (v, y - shift)) for (u, x), (v, y) in bans)
            channels = {s: {c - shift: 1 + (c - 7) % 2 for c in cs} for s, cs in domains.items()}
            target = external(source, name, active_domains=active)
            other = replace(env, domains=active, interference=edges)
            bridge = b.RepackingBridge(source, target, env, other,
                                       replace(identity(source), channel_maps=channels))
            assert bridge.witness and not bridge.primary_credit
            assert replace(bridge, mapping=b.RepackingProjectionMap({}, {})).kind == bridge.kind
            variants.append(bridge)
        original, relabeled = variants[-2:]
        assert b._isomorphic(original.target, original.env_target, relabeled.target, relabeled.env_target)
    result = b.run_synthetic_repacking_session(variants, offline_auditor=lambda _: True)
    try:
        ledger = result["competing_baseline_ledger"]
        assert [row["kind"] for row in ledger] == [
            "RENAMED_CONTAINMENT", "ELEMENTARY_CONTAINMENT",
            "RENAMED_CONTAINMENT", "SYNTACTIC_INCLUSION",
        ]
        assert not any(row["primary_credit"] for row in ledger)
        assert result["counters"]["strict_bridges"] == 0 and not result["credited"]
    finally:
        result["trace_path"].unlink()


def turn11_channel_control(name, *, clone_source=False, clone_target=False, relabel=False):
    q, env = clique()
    q = external(q, "reserved", regime_id="synthetic")
    bridge = b.tagged_projection(q, env, name, variant=name)

    # Two interchangeable names per color, optionally a third copy of 1 at station 2.
    ids = q.active_stations
    sd = dict.fromkeys(ids, (1, 2, 3, 4))
    if clone_source:
        sd[2] += (5,)
    source = replace(q, active_domains=sd)
    left = replace(env, domains=sd, interference=tuple(
        ((u, x), (v, y)) for u, v in combinations(ids, 2)
        for x, y in product(sd[u], sd[v]) if x % 2 == y % 2))

    # Channel 11 duplicates 7 exactly, including its projection image.
    td = dict(bridge.target.active_domains)
    if clone_target:
        td[1] += (11,)
    stations = {u: 10 - u if relabel else u for u in ids}
    originals = {u: {20 - x if relabel else x: 7 if x == 11 else x for x in td[u]} for u in ids}
    domains = {stations[u]: tuple(originals[u]) for u in ids}
    target = replace(bridge.target, active_stations=tuple(domains), active_domains=domains)
    right = replace(bridge.env_target, stations=tuple(domains), domains=domains, interference=tuple(
        ((stations[u], x), (stations[v], y)) for u, v in combinations(ids, 2)
        for x, y in product(originals[u], originals[v])
        if ((u, originals[u][x]), (v, originals[v][y])) in bridge.env_target.interference))
    mapping = b.RepackingProjectionMap(stations, {
        u: {x: c - 6 for x, c in originals[u].items()} for u in ids})
    return bridge, b.classify_repacking_bridge(source, target, left, right, mapping)


@pytest.mark.parametrize("name", ("west", "north"))
@pytest.mark.parametrize("clone_source", (False, True))
@pytest.mark.parametrize("clone_target", (False, True))
@pytest.mark.parametrize("relabel", (False, True))
def test_turn11_channel_control(name, clone_source, clone_target, relabel):
    positive, result = turn11_channel_control(name, clone_source=clone_source,
                                              clone_target=clone_target, relabel=relabel)
    assert_many_to_one(positive)
    assert positive.primary_credit
    simple = b._collapse_channels(result.target, result.env_target)[0]
    assert b._isomorphic(positive.target, positive.env_target, simple, result.env_target)
    assert b._isomorphic(result.source, result.env_source, simple, result.env_target, containment=True)
    assert result.witness == positive.witness
    assert result.kind == "RENAMED_CONTAINMENT" and not result.primary_credit


def test_turn11_target_subset_exposes_one_sided_clone():
    _, bridge = turn11_channel_control("west", clone_target=True)
    # Station 0 distinguishes 7 and 11. Only the last three-station subset
    # removes that distinction and permits containment of the collapsed graph.
    domains = dict(bridge.target.active_domains) | {0: bridge.target.active_domains[1]}
    target = replace(bridge.target, active_stations=tuple(domains), active_domains=domains)
    extra = tuple(((0, c), (1, c)) for c in domains[0])
    right = replace(bridge.env_target, stations=tuple(domains), domains=domains,
                    interference=bridge.env_target.interference + extra)
    result = replace(bridge, target=target, env_target=right)
    assert b._renamed_containment(result.source, target, result.env_source, right) is None
    assert result.witness == bridge.witness
    assert result.kind == "RENAMED_CONTAINMENT" and not result.primary_credit


def test_turn11_composed_comparator_checks_all_nine_distinct_pairs(monkeypatch):
    def endpoint(n):
        q, env = clique(2, tuple(range(n)))
        domains = dict(q.active_domains) | {1: tuple(range(n + 2))}
        # n is a twin of 0, while n + 1 is strictly dominated by 0.
        extra = (((1, n), (2, 0)), ((1, n + 1), (2, 0)), ((1, n + 1), (2, 1)))
        env = replace(env, domains=domains, interference=env.interference + extra)
        return replace(q, active_domains=domains), env

    q, left = endpoint(2)
    r, right = endpoint(5)
    compare = b._isomorphic
    visited = []

    def record(a, env, z, other, **kwargs):
        if kwargs.get("containment") and kwargs.get("compatible") is None:
            visited.append((len(a.active_domains[1]), len(z.active_domains[1])))
        return compare(a, env, z, other, **kwargs)

    monkeypatch.setattr(b, "_isomorphic", record)
    assert b._channel_baseline(q, r, left, right) is None
    assert visited == list(product((4, 3, 2), (7, 6, 5)))
    base, env = clique()
    assert b._endpoint_forms(base, env) == (base,)


def test_composed_comparator_timeout_cannot_establish_novelty(monkeypatch):
    bridge, _ = branch_case()
    compare = b._isomorphic

    def timeout(*args, **kwargs):
        if kwargs.get("containment") and kwargs.get("compatible") is None:
            raise TimeoutError
        return compare(*args, **kwargs)

    monkeypatch.setattr(b, "_isomorphic", timeout)
    assert bridge.kind == "UNRESOLVED" and not bridge.primary_credit


def test_renamed_containment_after_dominance_alone():
    source, env = clique()
    domains = {1: (7, 8, 9), 2: (7, 8), 3: (7, 8)}
    target = external(source, active_domains=domains)
    channels = {s: {c: 1 + (c - 7) % 2 for c in cs} for s, cs in domains.items()}
    edges = tuple(((u, x), (v, y)) for u, v in combinations(domains, 2)
                  for x, y in product(domains[u], domains[v]) if x % 2 == y % 2)
    other = replace(env, domains=domains, interference=edges + (((1, 9), (2, 8)), ((2, 7), (3, 8))))
    bridge = b.RepackingBridge(source, target, env, other, replace(identity(source), channel_maps=channels))
    assert b._collapse_channels(target, other)[0] == target
    assert not b._isomorphic(source, env, target, other, containment=True)
    reduced = b._reduce_dominated(target, other)[0]
    assert b._isomorphic(source, env, reduced, other, containment=True)
    assert bridge.witness and bridge.kind == "RENAMED_CONTAINMENT" and not bridge.primary_credit


def test_online_trace_sealed_before_offline_audit_and_replays_identically(monkeypatch):
    first, _ = branch_case()
    second, _ = branch_case("second", "north")
    assert_many_to_one(second)
    assert second.primary_credit
    sealed, traces, counts = [], [], []
    seal = b._seal

    def observe(events):
        path, data = seal(events)
        assert path.read_bytes() == data
        sealed.append(path)
        return path, data

    monkeypatch.setattr(b, "_seal", observe)
    for accept in (lambda _: True, lambda _: False, lambda x: x.target.client_id == "second"):
        calls = []

        def auditor(bridge):
            assert len(sealed) == len(traces) + 1
            assert json.loads(sealed[-1].read_bytes().splitlines()[-1])["event"] == "phase2_trace_sealed"
            calls.append(bridge.bridge_id)
            return accept(bridge)

        result = b.run_synthetic_repacking_session((first, first, second), offline_auditor=auditor)
        try:
            trace = result["sealed_trace"]
            assert trace == result["trace_path"].read_bytes()
            assert calls == [first.bridge_id, second.bridge_id]
            traces.append(trace)
            counts.append(result["counters"]["credited_certificates"])
        finally:
            result["trace_path"].unlink()
    assert counts == [2, 0, 1] and traces[0] == traces[1] == traces[2]
    events = list(map(json.loads, traces[0].splitlines()))
    assert [e["event"] for e in events] == [
        "schedule_bound", "paired_attempt", "knowledge_settled", "skipped",
        "paired_attempt", "knowledge_settled", "phase2_trace_sealed"]
    assert events[-1]["prefix_sha256"] == sha256(b"".join(traces[0].splitlines(True)[:-1])).hexdigest()
    assert result["counters"] == dict(raw_expansions=3, valid_maps=3, unique_independent_client_pairs=2,
                                      strict_bridges=3, proven_source_denials=1, novel_target_exclusions=2,
                                      credited_certificates=1)


def test_obstruction_memory_transition():
    req, env = clique()
    faces = [r for n in range(4) for r in combinations(req.active_stations, n)]
    feasible = {}
    for r in faces:
        q = b._restrict(req, r)
        for channels in product((1, 2), repeat=len(r)):
            assignment = dict(zip(r, channels))
            if b.verify_repacking_assignment(q, env, assignment):
                feasible[r] = assignment
                break
    assert len(faces) == 8 and set(feasible) == set(faces[:-1])
    conflict = b.find_minimal_obstruction((), req, env)
    assert conflict.stations == (1, 2, 3)
    assert conflict.charges == 4
    assert [p.stations for p in conflict.probes] == [(1, 2, 3), (2, 3), (1, 3), (1, 2)]
    assert all(b.verify_repacking_assignment(b._restrict(req, p.stations), env,
                                             conflict.deletions[i])
               for i, p in enumerate(conflict.probes[1:], 1))
    report = b.verify_repacking_transition_o1_o5(
        conflict, old_memory=(((1,), 3), ((1, 3), 15)), core_cases=feasible.items())
    assert report["verified"] and all(report[f"O{i}"] for i in range(1, 6))
    assert report["o5_axioms"] is not None and not report["o5_axioms"]
    assert report["o5_theorem_axioms"] == {"binary": [], "unary": [], "conjunction": []}
    assert (report["table_count"], report["sound_count"], report["rejecting_count"]) == (60, 6, 0)
    assert set(report["accepted"]) == set(feasible)
    assert report["arbitrary_boolean_expressible"]


def test_transition_replays_old_memory_cores_and_charged_probes():
    req, env = clique()
    conflict = b.find_minimal_obstruction((), req, env)
    report = b.verify_repacking_transition_o1_o5(
        conflict, old_memory=(((1, 2), 7),), core_cases=(((1, 2), {1: 2, 2: 2}),))
    assert not report["O1"] and not report["O4"] and not report["verified"]
    for bad in (replace(conflict, probes=conflict.probes[:-1]),
                replace(conflict, deletions={**conflict.deletions, 2: {1: 1, 3: 1}}),
                replace(conflict, actions=())):
        assert not b.verify_repacking_transition_o1_o5(bad)["verified"]


def test_charged_minimization_keeps_background_and_drops_late_rider():
    req, env = clique(5, (1, 2, 3, 4))
    req = replace(req, active_domains={1: (3,), 2: (1, 2), 3: (1, 2), 4: (1, 2), 5: (4,)})
    seen = []

    def solve(q, environment):
        assert q.client_id == req.client_id and q.policy_id == req.policy_id
        seen.append(q.active_stations)
        return b.solve_synthetic_repacking(q, environment)

    conflict = b.find_minimal_obstruction((1,), req, env, solve)
    assert seen == [(1, 2, 3, 4, 5), (1, 3, 4, 5), (1, 2, 4, 5), (1, 2, 3, 5), (1, 2, 3, 4)]
    assert conflict.charges == len(seen) and conflict.stations == (2, 3, 4)
    assert all(assignment[1] == 3 and 5 not in assignment for assignment in conflict.deletions.values())
    assert b.verify_repacking_transition_o1_o5(conflict)["verified"]
    with pytest.raises(b.ObstructionFailure) as error:
        b.find_minimal_obstruction((), req, env, lambda *_: "UNKNOWN")
    assert error.value.charges == 1


def test_binary_conflict_fails_o5():
    req, env = clique(2, (1,))
    conflict = b.find_minimal_obstruction((), req, env)
    assert len(conflict.stations) == 2 and len(conflict.deletions) == 2
    report = b.verify_repacking_transition_o1_o5(conflict)
    assert report["rejecting_count"] == 1
    assert not report["O2"] and not report["O5"] and not report["verified"]


def test_strict_pair_gap_under_station_permutation_and_channel_collapse():
    source, env = clique()
    original = b.tagged_projection(source, env, "tagged")
    # Permute station labels and duplicate one choice. The genuine tag
    # constraints survive merging the extra copy.
    station_map = {1: 9, 2: 8, 3: 7}
    channels = dict(original.mapping.channel_maps)
    channels[1] = dict(channels[1]) | {11: 1}
    mapping = b.RepackingProjectionMap(station_map, channels)
    domains = {station_map[s]: tuple(cs) for s, cs in channels.items()}
    edges = tuple(((station_map[u], x), (station_map[v], y))
                  for (u, x), (v, y) in original.env_target.interference)
    extra = tuple(((9, 11), y) for x, y in edges if x == (9, 7))
    other = b.RepackingEnvironment(tuple(domains), domains, edges + extra, env.policy_id)
    target = external(source, active_stations=tuple(domains), active_domains=domains)
    bridge = b.classify_repacking_bridge(source, target, env, other, mapping)
    assert_many_to_one(bridge)
    assert bridge.primary_credit and bridge.witness == ((1, 1), (3, 2))
    certify(PairedExecution(bridge.initial_state()), bridge)
    # A surviving preimage removes strictness, a removed necessary ban breaks implication.
    nonstrict = replace(bridge, env_target=replace(other, interference=tuple(
        e for e in edges + extra if e != ((9, 7), (7, 8)))))
    assert nonstrict.witness == () and nonstrict.kind == "NON_STRICT_PROJECTION"
    assert replace(bridge, env_target=replace(other, interference=edges[1:] + extra)).witness is None


def test_disconnected_rider_cannot_manufacture_strictness():
    q, env = clique(5)
    edges = tuple(edge for edge in env.interference
                  if (edge[0][0] <= 3) == (edge[1][0] <= 3))
    env = replace(env, interference=edges)
    domains = dict(q.active_domains) | {4: (3,), 5: (3, 4)}
    target = external(q, active_domains=domains)
    other = replace(env, domains=domains, interference=edges[:6] + (((4, 3), (5, 3)),))
    mapping = replace(identity(q), channel_maps=dict(identity(q).channel_maps) |
                      {4: {3: 1}, 5: {3: 1, 4: 2}})
    assert not b.verify_projection_map(q, target, env, other, mapping)
    assert not b.classify_repacking_bridge(q, target, env, other, mapping).primary_credit


def connected_rider():
    stations = (0, 1, 2)
    domains = {0: (1,), 1: (1,), 2: (1, 2, 3)}
    bans = (((0, 1), (1, 1)), ((0, 1), (2, 1)))
    env = b.RepackingEnvironment(stations, domains, bans, "fixed")
    q = b.RepackingRequest("q", "q", "test", "q", "q", stations, domains, (), "fixed")
    target = external(q, active_domains=domains | {2: (1, 4)})
    other = replace(env, domains=target.active_domains)
    mapping = replace(identity(q), channel_maps={0: {1: 1}, 1: {1: 1}, 2: {1: 1, 4: 3}})
    return b.RepackingBridge(q, target, env, other, mapping)


def test_connected_rider_cannot_hide_minimized_core_inclusion():
    bridge = connected_rider()
    q, env, target, other = bridge.source, bridge.env_source, bridge.target, bridge.env_target
    mapping = bridge.mapping
    assert b._local_projection(q, target, env, other, mapping) == ((2, 2),)
    assert bridge.prepare_support().active_stations == (0, 1)
    assert bridge.witness == () and not b.verify_projection_map(q, target, env, other, mapping)
    assert bridge.kind == "SYNTACTIC_INCLUSION" and not bridge.primary_credit
    broken = replace(bridge, mapping=b.RepackingProjectionMap({}, {}))
    assert broken.kind == "SYNTACTIC_INCLUSION" and broken.witness is None
    result = b.run_synthetic_repacking_session([bridge], offline_auditor=lambda _: True)
    try:
        assert not result["credited"] and not result["counters"]["strict_bridges"]
        assert [row["kind"] for row in result["competing_baseline_ledger"]] == ["SYNTACTIC_INCLUSION"]
    finally:
        result["trace_path"].unlink()


def test_generator_finishes_and_binds_structural_ids_before_support_or_denial(monkeypatch):
    first = connected_rider()
    second = replace(first, target=external(first.target, "second"), mapping=b.RepackingProjectionMap({}, {}))
    observed = []
    witness = b.RepackingBridge.witness.fget
    verify = b.verify_cnf_unsat_lean435

    def inspect(bridge):
        observed.append("witness")
        return witness(bridge)

    def replay(encoded, *args, **kwargs):
        observed.append(encoded.request.active_stations)
        return verify(encoded, *args, **kwargs)

    def schedule():
        yield first
        assert first._core is None and not observed
        yield second
        assert second._core is None and not observed
        observed.append("complete")

    monkeypatch.setattr(b.RepackingBridge, "witness", property(inspect))
    monkeypatch.setattr(b, "verify_cnf_unsat_lean435", replay)
    result = b.run_synthetic_repacking_session(schedule(), offline_auditor=lambda _: True)
    try:
        assert observed[:3] == ["complete", "witness", (0, 1)]
        events = list(map(json.loads, result["sealed_trace"].splitlines()))
        assert events[0] == dict(event="schedule_bound", schedule=[first.bridge_id, second.bridge_id])
        assert events[1]["event"] == "skipped" and not result["credited"]
    finally:
        result["trace_path"].unlink()


def lift_triangle(source, env, name, extra, tagged):
    """Require matching tags on each interacting pair inside the tagged subgraph."""
    channels = {s: {10 + 2 * c + t: c for c in cs for t in range(2 if s in tagged else 1)}
                for s, cs in source.active_domains.items()}
    domains = {s: tuple(cs) for s, cs in channels.items()}
    pairs = {(u, v) for (u, _), (v, _) in env.interference}
    forbidden = set(env.interference + extra)
    edges = tuple(((u, x), (v, y)) for u, v in pairs for x, y in product(domains[u], domains[v])
                  if ((u, channels[u][x]), (v, channels[v][y])) in forbidden
                  or (u in tagged and v in tagged and x % 2 != y % 2))
    target = external(source, name, active_domains=domains)
    return b.RepackingBridge(source, target, env, replace(env, domains=domains, interference=edges),
                             replace(identity(source), channel_maps=channels))


def test_station_renaming_selects_same_obstruction_and_deduplicates_credit():
    base, env = clique(4)
    bans = tuple(e for e in env.interference if e[0][0] != 1)
    bans += (((1, 1), (2, 1)), ((1, 1), (3, 1)))

    def bridge(name, labels):
        domains = {labels[s]: (1,) if s == 1 else (1, 2) for s in labels}
        source = external(base, "source" + name, active_domains=domains)
        renamed = tuple(tuple((labels[s], c) for s, c in e) for e in bans)
        left = replace(env, domains=domains, interference=renamed)
        return lift_triangle(source, left, "target" + name, (((2, 1), (3, 2)),), set(labels.values()))

    first = bridge("original", {1: 1, 2: 2, 3: 3, 4: 4})
    second = bridge("swapped", {1: 4, 2: 2, 3: 3, 4: 1})
    assert_many_to_one(first)
    assert_many_to_one(second)
    assert b._isomorphic(first.source, first.env_source, second.source, second.env_source)
    assert b._isomorphic(first.target, first.env_target, second.target, second.env_target)
    result = b.run_synthetic_repacking_session((first, second), offline_auditor=lambda _: True)
    try:
        assert b._isomorphic(first.prepare_support(), first.env_source,
                             second.prepare_support(), second.env_source)
        assert result["counters"]["novel_target_exclusions"] == 2
        assert result["counters"]["credited_certificates"] == 1
        assert result["credited"] == (first.bridge_id,)
    finally:
        result["trace_path"].unlink()


def strengthened_triangle(n, pairs, extra=(), *, target_extra=(((2, 1), (3, 2)),), domains=None):
    q, env = clique(n)
    domains = q.active_domains if domains is None else domains
    source = external(q, f"source-{n}", active_domains=domains)
    bans = tuple(((u, c), (v, c)) for u, v in pairs for c in (1, 2)) + extra
    tagged = () if len(extra) == 1 else (1, 2, 3)
    return lift_triangle(source, replace(env, domains=domains, interference=bans),
                         f"target-{n}", target_extra, tagged)


@pytest.mark.parametrize("count, kind, credits", [
    (2, "STRICT_PROJECTION_TRANSPORT", 1),
    (1, "RENAMED_DUPLICATE", 0),
])
def test_extendable_station_preserves_obstruction_and_credit(count, kind, credits):
    pairs = ((1, 2), (1, 3), (2, 3), (2, 4), (3, 4))
    extra = (((1, 1), (2, 2)), ((1, 1), (3, 2)))[:count]
    first = strengthened_triangle(4, pairs, extra)
    padded = strengthened_triangle(5, pairs + ((4, 5),), extra)
    result = b.run_synthetic_repacking_session((first, padded), offline_auditor=lambda _: True)
    try:
        for bridge in (first, padded):
            assert bridge.prepare_support().active_stations == (1, 2, 3)
            assert bridge.witness == ((2, 1), (3, 2))
            assert bridge.kind == kind
            if credits:
                assert_many_to_one(bridge)
        assert result["counters"]["credited_certificates"] == credits
        assert result["credited"] == ((first.bridge_id,) if credits else ())
    finally:
        result["trace_path"].unlink()


def test_unsatisfiable_neighborhood_cannot_preempt_removable_station():
    pairs = tuple(combinations((1, 2, 3, 4), 2)) + ((4, 5),)
    extra = (((1, 1), (2, 2)), ((1, 1), (3, 2)))
    stronger = (((2, 1), (3, 2)), ((2, 1), (4, 2)), ((3, 1), (4, 2)))
    first = strengthened_triangle(5, pairs, extra, target_extra=stronger)
    domains = dict(first.source.active_domains) | {6: (1, 2, 3)}
    padded = strengthened_triangle(6, pairs + ((4, 6),), extra, target_extra=stronger, domains=domains)
    result = b.run_synthetic_repacking_session((first, padded), offline_auditor=lambda _: True)
    try:
        assert_many_to_one(first)
        assert_many_to_one(padded)
        assert first.prepare_support().active_stations == padded.prepare_support().active_stations
        assert result["counters"]["novel_target_exclusions"] == 2
        assert result["counters"]["credited_certificates"] == 1
        assert result["credited"] == (first.bridge_id,)
    finally:
        result["trace_path"].unlink()


def test_local_extension_precedes_ambiguous_deletion_and_prepays_both_denials(monkeypatch):
    pairs = ((1, 2), (1, 3), (2, 3), (2, 4), (3, 4))
    bridge = strengthened_triangle(4, pairs, (((1, 1), (2, 2)),))
    # Station 5 sorts last. Only the invalid assignment 2=4=1 blocks all
    # three channels, so the separate worst-case bounds are inconclusive.
    domains = dict(bridge.source.active_domains) | {5: (1, 2, 3)}
    bans = (((2, 1), (5, 1)), ((2, 1), (5, 2)), ((2, 2), (5, 3)),
            ((4, 1), (5, 3)), ((4, 2), (5, 2)))
    q = replace(bridge.source, active_stations=tuple(domains), active_domains=domains)
    env = replace(bridge.env_source, stations=tuple(domains), domains=domains,
                  interference=bridge.env_source.interference + bans)
    assert b._canonical_graph(q, env)[1] == (1, 4, 3, 2, 5)
    charges, checked = [], []
    verify = b.verify_cnf_unsat_lean435

    def replay(encoded, proof):
        checked.append((encoded.request.active_stations, charges[-1]))
        return verify(encoded, proof)

    monkeypatch.setattr(b, "verify_cnf_unsat_lean435", replay)
    core = b.obstruction_support(q, env, prepay=lambda category, detail: charges.append((category, detail)))
    assert core.active_stations == (1, 2, 3)
    assert checked == [((1, 2, 3, 4), ("verification", f"{q.request_id} certify deletion 5")),
                       ((1, 2, 3), ("verification", f"{q.request_id} certify deletion 4"))]


def same_target_bridges():
    pairs = ((1, 2), (1, 3), (2, 3))
    first = strengthened_triangle(3, pairs)
    second = strengthened_triangle(4, pairs + ((3, 4),))
    return replace(first, target=second.target, env_target=second.env_target), second


def test_emitted_deletion_probe_cannot_receive_primary_credit():
    first, second = same_target_bridges()
    probes = {}

    def capture(q, env):
        probes[q.active_stations] = q
        return b.solve_synthetic_repacking(q, env)

    b.find_minimal_obstruction((), first.target, first.env_target, capture)
    probe = probes[(1, 2, 3)]
    bridge = replace(first, target=probe)
    assert probe.is_proof_aid and bridge.kind == "STRICT_PROJECTION_TRANSPORT"
    assert not bridge.independent and not bridge.primary_credit
    source_probe = b._restrict(second.source, probe.active_stations)
    assert not replace(first, source=source_probe, env_source=second.env_source).independent
    result = b.run_synthetic_repacking_session((bridge,), offline_auditor=lambda _: True)
    try:
        counts = result["counters"]
        assert counts["valid_maps"] == 1 and counts["unique_independent_client_pairs"] == 0
        assert counts["novel_target_exclusions"] == counts["credited_certificates"] == 0
    finally:
        result["trace_path"].unlink()


def test_settled_target_defers_second_support_verification_until_after_seal(monkeypatch):
    first, second = same_target_bridges()
    seal, verify = b._seal, b.verify_cnf_unsat_lean435
    witness = b.RepackingBridge.witness.fget
    observed = []

    def record_seal(events):
        path, data = seal(events)
        observed.append(json.loads(data.splitlines()[-1])["event"])
        return path, data

    def record_witness(bridge):
        if bridge is second:
            observed.append("witness")
        return witness(bridge)

    def record_verification(encoded, *args, **kwargs):
        if encoded.request.request_id == second.source.request_id:
            observed.append(encoded.request.active_stations)
        return verify(encoded, *args, **kwargs)

    monkeypatch.setattr(b, "_seal", record_seal)
    monkeypatch.setattr(b.RepackingBridge, "witness", property(record_witness))
    monkeypatch.setattr(b, "verify_cnf_unsat_lean435", record_verification)
    result = b.run_synthetic_repacking_session((first, second), offline_auditor=lambda _: True)
    try:
        assert observed[:3] == ["phase2_trace_sealed", "witness", (1, 2, 3)]
        assert_many_to_one(first)
        assert_many_to_one(second)
        assert [json.loads(line)["event"] for line in result["sealed_trace"].splitlines()] == [
            "schedule_bound", "paired_attempt", "knowledge_settled", "skipped", "phase2_trace_sealed"]
        assert result["counters"]["valid_maps"] == result["counters"]["strict_bridges"] == 2
        assert result["credited"] == (first.bridge_id,)
    finally:
        result["trace_path"].unlink()


def test_dominated_channel_reduction_is_synchronous_and_reaches_a_fixed_point():
    q, env = clique(4)
    # Both endpoints of the first edge must lose channel 1 simultaneously.
    # At station 3 the two choices become twins only after 4 loses channel 1.
    bans = (((1, 1), (2, 1)), ((3, 1), (4, 1)), ((3, 2), (2, 1)))
    env = replace(env, interference=bans)
    reduced, representatives = b._reduce_dominated(q, env)
    assert reduced.active_domains == {1: (2,), 2: (2,), 3: (1,), 4: (2,)}
    assert representatives == {(s, c): reduced.active_domains[s][0]
                               for s in q.active_stations for c in (1, 2)}
    assert b._reduce_dominated(reduced, env)[0] == reduced


def test_dominated_representatives_preserve_simultaneous_assignments():
    q, env = clique(2, (1, 2, 3, 4))
    # Both 4s can be assigned together. Replacing either by 1 becomes
    # possible only after deleting the other 4, and (1, 1) is forbidden.
    bans = env.interference[:3] + (((1, 4), (2, 1)), ((1, 4), (2, 2)),
                                  ((1, 1), (2, 4)), ((1, 3), (2, 4)))
    env = replace(env, interference=bans)
    reduced, representatives = b._reduce_dominated(q, env)
    assert representatives[1, 4] == 2 and representatives[2, 4] == 3
    for row in graph_assignments(q):
        if b.verify_repacking_assignment(q, env, row):
            mapped = {s: representatives[s, c] for s, c in row.items()}
            assert b.verify_repacking_assignment(reduced, env, mapped)


def test_multiple_minimal_dominators_do_not_make_containment_depend_on_channel_order():
    base, env = clique()
    extra = tuple(((1, 3), (s, c)) for s in (2, 3) for c in (1, 2))
    for first, second in ((1, 2), (2, 1)):
        source = replace(base, active_domains=dict(base.active_domains) | {1: (1, 2, 3)})
        target = external(base, active_domains=dict(base.active_domains) | {1: (first, 3)})
        # In the source, either surviving channel can replace 3. The target
        # uses 3 for the second band, so the first band must keep its own ID.
        shared = (((2, 1), (3, 1)), ((2, 2), (3, 2)), ((1, first), (2, 1)), ((1, first), (3, 1)))
        left = replace(env, domains=source.active_domains, interference=shared + extra +
                       (((1, second), (2, 2)), ((1, second), (3, 2))))
        right = replace(env, domains=target.active_domains, interference=shared +
                        (((1, 3), (2, 2)), ((1, 3), (3, 2)), ((2, 1), (3, 2))))
        assert b._channel_baseline(source, target, left, right) == "SYNTACTIC_INCLUSION"


def assert_syntactic_inclusion(bridge):
    result = b.run_synthetic_repacking_session((bridge,), offline_auditor=lambda _: True)
    try:
        assert bridge.witness and bridge.kind == "SYNTACTIC_INCLUSION"
        assert [row["kind"] for row in result["competing_baseline_ledger"]] == ["SYNTACTIC_INCLUSION"]
        assert result["counters"]["credited_certificates"] == 0
    finally:
        result["trace_path"].unlink()


def test_direct_inclusion_survives_target_splitting_source_twins():
    base, triangle = clique()
    domains = {1: (7,), 2: (7, 8, 9), 3: (7, 8, 10)}
    west = external(base, "west", active_domains=domains)
    north = external(west, "north")
    bans = tuple(((s, x), (t, y)) for s, t in combinations(domains, 2)
                 for x, y in product(domains[s], domains[t]) if x % 2 == y % 2)
    extra = (((2, 7), (3, 8)), ((2, 9), (3, 10)), ((2, 8), (3, 7)))
    env = replace(triangle, domains=domains, interference=bans)
    other = replace(env, interference=bans + extra)
    assert_syntactic_inclusion(b.RepackingBridge(west, north, env, other, identity(west)))


@pytest.mark.parametrize("twin", (False, True), ids=("identity", "target-twin"))
def test_one_extra_ban_preserves_inclusion_when_source_channel_is_dominated(twin):
    base, triangle = clique()
    domains = {1: (1,), 2: (1, 2), 3: (1, 2)}
    source = replace(base, active_domains=domains)
    bans = (((1, 1), (2, 1)), ((1, 1), (3, 1)), ((2, 1), (3, 2)), ((2, 2), (3, 2)))
    env = replace(triangle, domains=domains, interference=bans)
    # The extra ban makes the two choices at station 2 incomparable in the target.
    stronger = bans + (((2, 2), (3, 1)),)
    mapping = identity(source)
    if twin:
        domains = domains | {3: (1, 2, 3)}
        stronger += (((1, 1), (3, 3)), ((2, 2), (3, 3)))
        mapping = replace(mapping, channel_maps=dict(mapping.channel_maps) | {3: {1: 1, 2: 2, 3: 1}})
    target = external(source, active_domains=domains)
    other = replace(env, domains=domains, interference=stronger)
    assert_syntactic_inclusion(b.RepackingBridge(source, target, env, other, mapping))


def test_independent_target_twins_preserve_syntactic_inclusion():
    base, triangle = clique()
    domains = dict(base.active_domains) | {1: (1, 2, 3)}
    source = replace(base, active_domains=domains)
    bans = triangle.interference + (((1, 3), (2, 1)), ((1, 3), (3, 1)))
    env = replace(triangle, domains=domains, interference=bans)
    stronger = bans + (((1, 3), (2, 2)), ((2, 1), (3, 2)))
    original = b.RepackingBridge(source, external(source), env, replace(env, interference=stronger),
                                 identity(source))
    expanded = domains | {1: (1, 2, 3, 4)}
    target = external(source, "expanded", active_domains=expanded)
    extra = tuple(((1, 4), x) for a, x in stronger if a == (1, 3))
    other = replace(env, domains=expanded, interference=stronger + extra)
    channels = dict(original.mapping.channel_maps) | {1: {1: 1, 2: 2, 3: 3, 4: 3}}
    duplicate = replace(original, target=target, env_target=other,
                        mapping=replace(original.mapping, channel_maps=channels))
    channels = channels | {1: {1: 1, 2: 2, 3: 1, 4: 1}}
    collapsed = replace(duplicate, source=base, env_source=triangle, target=external(target, "collapsed"),
                        mapping=replace(duplicate.mapping, channel_maps=channels))
    assert duplicate.witness == collapsed.witness == ((2, 1), (3, 2))
    cases = (original, duplicate, collapsed)
    for bridge in cases:
        assert bridge.kind == "SYNTACTIC_INCLUSION" and not bridge.primary_credit
    result = b.run_synthetic_repacking_session(cases, offline_auditor=lambda _: True)
    try:
        assert [r["kind"] for r in result["competing_baseline_ledger"]] == ["SYNTACTIC_INCLUSION"] * 3
        assert not result["credited"] and result["counters"]["credited_certificates"] == 0
    finally:
        result["trace_path"].unlink()


def test_smaller_duplicate_channel_id_cannot_hide_elementary_containment():
    source, env = clique()
    domains = {1: (1,), 2: (0, 1, 2), 3: (1, 2)}
    target = external(source, active_domains=domains)
    channels = {1: {1: 1}, 2: {0: 1, 1: 1, 2: 2}, 3: {1: 1, 2: 2}}
    mapping = replace(identity(source), channel_maps=channels)
    bans = tuple(((u, x), (v, y)) for u, v in combinations(domains, 2)
                 for x, y in product(domains[u], domains[v]) if channels[u][x] == channels[v][y])
    other = replace(env, domains=domains, interference=bans)
    bridge = b.RepackingBridge(source, target, env, other, mapping)
    assert bridge.witness == ((1, 2),)
    assert b._baseline(source, target, env, other) is None
    assert bridge.kind == "ELEMENTARY_CONTAINMENT" and not bridge.primary_credit


def test_credit_deduplicates_obstruction_with_extra_channel_and_connected_rider():
    first, _ = branch_case()
    stations = (1, 2, 3, 4)
    domains = dict(first.source.active_domains) | {4: (1, 2)}
    rider = (((1, 1), (4, 1)),)
    source = external(first.source, "padded source", active_stations=stations, active_domains=domains)
    env = b.RepackingEnvironment(stations, domains, first.env_source.interference + rider, "fixed")
    domains = dict(first.target.active_domains) | {2: (7, 8, 9, 10, 11), 4: (1, 2)}
    target = external(source, "padded target", active_domains=domains)
    original = b._validate(first.target, first.env_target)
    duplicate = tuple(((2, 11), y) for e in original for x, y in (e, e[::-1]) if x == (2, 7))
    bans = original + (((1, 7), (4, 1)), ((1, 9), (4, 1))) + duplicate
    other = b.RepackingEnvironment(stations, domains, bans, "fixed")
    channels = dict(first.mapping.channel_maps) | {4: {1: 1, 2: 2}}
    channels[2] = dict(channels[2]) | {11: 1}
    second = b.RepackingBridge(source, target, env, other,
                               replace(identity(source), channel_maps=channels))
    assert_many_to_one(second)
    assert first.primary_credit and second.primary_credit
    assert not b._isomorphic(first.source, first.env_source, source, env)
    assert not b._isomorphic(first.target, first.env_target, target, other)
    result = b.run_synthetic_repacking_session((first, second), offline_auditor=lambda _: True)
    try:
        counts = result["counters"]
        assert counts["strict_bridges"] == counts["novel_target_exclusions"] == 2
        assert counts["credited_certificates"] == 1 and result["credited"] == (first.bridge_id,)
    finally:
        result["trace_path"].unlink()


def test_already_proven_target_is_not_novel_and_bad_map_does_not_hide_cache_hit():
    first, _ = branch_case()
    wide, env = clique(3, (1, 2, 3))
    # A valid strict projection onto a source with one extra channel.
    earlier = b.RepackingBridge(external(wide, "wide"), first.source, env,
                                first.env_source, identity(first.source))
    assert earlier.witness
    bad = replace(earlier, mapping=b.RepackingProjectionMap({}, {}))
    assert bad.kind == "ELEMENTARY_CONTAINMENT" and bad.witness is None
    result = b.run_synthetic_repacking_session((first, earlier, bad), offline_auditor=lambda _: True)
    try:
        assert [json.loads(line)["event"] for line in result["sealed_trace"].splitlines()] == [
            "schedule_bound", "paired_attempt", "knowledge_settled", "skipped", "skipped",
            "phase2_trace_sealed"]
        assert result["counters"]["valid_maps"] == 2
        assert result["counters"]["novel_target_exclusions"] == 1
        assert len(result["competing_baseline_ledger"]) == 2
    finally:
        result["trace_path"].unlink()


def test_lean_transport_rechecks_constraint_preservation_independently():
    bridge, root = branch_case()
    encoded = b.encode_repacking_to_cnf(bridge.source, bridge.env_source)
    proof = b.generate_synthetic_lrat_proof(encoded)
    checked = b.verify_cnf_unsat_lean435(encoded, proof, bridge=bridge)
    assert checked["verified"] and {"transport", "target_unsat"} <= checked["theorem_axioms"].keys()
    # Exercise the Lean side directly, bypassing the earlier Python rejection.
    env = bridge.env_target
    altered = replace(env, interference=tuple(edge for edge in env.interference
                                              if edge != ((2, 7), (3, 7))))
    broken = replace(bridge, env_target=altered, target=b.condition_repacking(root, altered, 4, 0))
    source, _ = b._lean_refutation(encoded, proof)
    direct = b._kernel(source + b._semantic_bridge(encoded) + b._lean_projection(broken),
                       ("transport", "target_unsat"))
    assert not direct["verified"] and direct["reason"] == "KERNEL"
