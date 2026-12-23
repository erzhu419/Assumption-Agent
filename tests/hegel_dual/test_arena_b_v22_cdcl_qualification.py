"""Offline Turn 14 tests. Only the compact two-cell subset may run through the CLI."""

import json
import subprocess
import sys
import time
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from itertools import combinations, permutations, product

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from hegel_dual.stage0 import arena_b_v21_repacking as rep
from hegel_dual.stage0 import arena_b_v22_cdcl_qualification as cdcl
from hegel_dual.stage0 import arena_b_v22_scale_stress as stress


def _pigeonhole_cnf(n, width):
    stations = tuple(range(n))
    domains = dict.fromkeys(stations, tuple(range(width)))
    bans = tuple(((u, c), (v, c)) for u, v in combinations(stations, 2) for c in range(width))
    env = rep.RepackingEnvironment(stations, domains, bans, "test")
    root = rep.RepackingRequest("pigeons", "test", "test", "test", "test",
                                stations, domains, (), "test")
    return rep.encode_repacking_to_cnf(root, env)


def test_cdcl_root_units_and_conditional_denials():
    cnf = _pigeonhole_cnf(2, 1)
    budget = cdcl._Budget(9, time.monotonic() + 10)
    answer, proof = cdcl.MeteredCDCLSolver(cnf, budget).solve(emit_proof=True)
    assert answer is None and proof == (rep.LRATAction(4, (), (1, 2, 3)),)
    assert budget.counts == Counter(solver_dispatch=1, propagation=2, conflict=1,
                                    learned_clause=1, proof_record=1, proof_hint=3)
    cnf = _pigeonhole_cnf(2, 2)
    budget = cdcl._Budget(10_000, time.monotonic() + 10)
    solve = cdcl.MeteredCDCLSolver(cnf, budget).solve
    assert solve(assumptions=(1, 1)) == ({0: 0, 1: 1}, ())
    assert budget.counts == Counter(solver_dispatch=1, assumption=2, propagation=3)
    with pytest.raises(ValueError):
        solve()
    with pytest.raises(ValueError):
        cdcl.MeteredCDCLSolver(cnf, budget).solve(assumptions=(1,), emit_proof=True)
    assert cdcl.MeteredCDCLSolver(cnf, budget).solve(assumptions=(1, -1)) == (None, ())
    assert budget.counts == Counter(solver_dispatch=4, assumption=4, propagation=3,
                                    conflict=1, learned_clause=1)


def test_cdcl_first_uip_proof_and_every_precharge_boundary():
    cnf = _pigeonhole_cnf(3, 2)
    deadline = time.monotonic() + 10
    paid = cdcl._Budget(10_000, deadline)
    answer, proof = cdcl.MeteredCDCLSolver(cnf, paid).solve(emit_proof=True)
    assert answer is None and rep._well_formed(proof, cnf)
    assert proof == (rep.LRATAction(13, (-1,), (7, 8, 2, 3, 12)),
                     rep.LRATAction(14, (), (13, 1, 9, 10, 2, 3, 11)))
    assert paid.counts == Counter(solver_dispatch=1, decision=1, propagation=11,
                                  conflict=2, learned_clause=2, backjump=1,
                                  proof_record=2, proof_literal=1, proof_hint=12)
    for i, action in enumerate(proof):
        for j in range(len(action.hints)):
            short = replace(action, hints=action.hints[:j] + action.hints[j + 1:])
            assert not rep._well_formed((*proof[:i], short, *proof[i + 1:]), cnf)
    expected = Counter()
    for limit in range(paid.spent):
        budget = cdcl._Budget(limit, deadline)
        solver = cdcl.MeteredCDCLSolver(cnf, budget)
        with pytest.raises(cdcl._Exhausted):
            solver.solve(emit_proof=True)
        assert budget.spent == limit
        assert paid.trace.startswith(budget.trace)
        assert budget.counts == expected
        expected[budget.refused] += 1
        if limit == 0:
            assert not solver.started
            continue
        assert len(solver.clauses) == 1 + len(cnf.clauses) + budget.counts["learned_clause"]
        assert solver.level == budget.counts["decision"] - budget.counts["backjump"]
        if not budget.counts["backjump"]:
            assert len(solver.trail) == budget.counts["decision"] + budget.counts["propagation"]
    assert expected == paid.counts


def test_cdcl_exhaustive_three_station_graphs():
    base = _pigeonhole_cnf(3, 2)
    stations = base.request.active_stations
    edges = tuple(((u, a), (v, b)) for u, v in combinations(stations, 2)
                  for a, b in product(range(2), repeat=2))
    assignments = tuple(dict(zip(stations, row, strict=True)) for row in product(range(2), repeat=3))
    for mask in range(1 << len(edges)):
        bans = tuple(edge for i, edge in enumerate(edges) if mask & (1 << i))
        env = replace(base.environment, interference=bans)
        cnf = rep.encode_repacking_to_cnf(base.request, env)
        budget = cdcl._Budget(10_000, time.monotonic() + 10)
        answer, proof = cdcl.MeteredCDCLSolver(cnf, budget).solve(emit_proof=True)
        if answer is None:
            assert rep._well_formed(proof, cnf)
            assert not any(rep.verify_repacking_assignment(base.request, env, y)
                           for y in assignments)
        else:
            assert not proof and rep.verify_repacking_assignment(base.request, env, answer)


def _canonical_example(domains, edges):
    ids = tuple(domains)
    q = rep.RepackingRequest("tiny", "a", "b", "c", "d", ids, domains, (), "synthetic")
    return q, rep.RepackingEnvironment(ids, domains, tuple(edges), "synthetic")


def test_exhaustive_canonical_code_label_parity_and_all_relabelings():
    # All 2^12 incidence patterns on three stations of two channels each.
    # Compare labels afresh for every graph since raw station IDs break ties.
    ids, channels = (1, 2, 3), (14, 15)
    domains = dict.fromkeys(ids, channels)
    edges = [((s, a), (t, b)) for s, t in combinations(ids, 2)
             for a, b in product(channels, repeat=2)]
    codes = {}
    for bits in range(1 << len(edges)):
        chosen = frozenset(edge for i, edge in enumerate(edges) if bits >> i & 1)
        q, env = _canonical_example(domains, chosen)
        answer = cdcl.symmetry_canonical_graph(q, env)
        assert answer == rep._canonical_graph(q, env)
        codes[chosen] = answer[0]

    # Every relabeling is itself one of the exhaustively computed inputs.
    for stations in permutations(ids):
        for values in product(permutations(channels), repeat=3):
            phi = {(s, c): (t, d) for s, t, row in zip(ids, stations, values, strict=True)
                   for c, d in zip(channels, row, strict=True)}
            renamed = {(x, y): rep._edge(phi[x], phi[y]) for x, y in edges}
            for graph, code in codes.items():
                assert codes[frozenset(renamed[e] for e in graph)] == code


def test_automorphism_checks_bijection_fibers_fixed_cells_and_all_edges():
    q, env = _canonical_example({1: (14, 15), 2: (14, 15)},
                                [((1, c), (2, c)) for c in (14, 15)])
    phi = {(s, c): (3 - s, c) for s, c in product((1, 2), (14, 15))}
    assert cdcl.verify_automorphism(q, env, phi, source=(1, 14), target=(2, 14))
    assert not cdcl.verify_automorphism(q, env, phi, fixed=((1, 14),))
    assert not cdcl.verify_automorphism(q, env, phi, source=(1, 14), target=(2, 15))
    assert not cdcl.verify_automorphism(q, env, {**phi, (1, 14): (2, 15)})
    split = {x: y if x[1] == 14 else x for x, y in phi.items()}
    assert not cdcl.verify_automorphism(q, env, split)
    # Equal degrees and a station bijection still fail without incidence.
    fake = {**phi, (1, 14): (2, 15), (1, 15): (2, 14)}
    assert not cdcl.verify_automorphism(q, env, fake)


@pytest.mark.parametrize("name", ["path4", "clique14"])
def test_canonical_search_under_hard_caps_with_verified_symmetry(name, monkeypatch):
    case = stress.build_stress_case(next(c for c in stress.FROZEN_STRESS_MATRIX if c.name == name))
    checked = []
    verify = cdcl._incidence_preserved

    def observe(*args):
        checked.append(verify(*args))
        return checked[-1]

    monkeypatch.setattr(cdcl, "_incidence_preserved", observe)
    budget = cdcl._Budget(10_000, time.monotonic() + 60)
    answer = cdcl.symmetry_canonical_graph(case.support, case.env, pay=budget.pay)
    assert 0 < budget.counts["canonical_node"] < 4096
    assert 0 < budget.counts["refinement_pass"]
    assert len(checked) == budget.counts["pruning_witness_checked"]
    assert len(checked) == budget.counts["pruning_witness_proposed"]
    assert any(checked)
    if name == "path4":
        assert answer == rep._canonical_graph(case.support, case.env)
    else:
        assert answer[1] == case.support.active_stations


def test_asymmetric_regular_graph_hits_each_guard_without_a_partial_answer():
    # The Frucht graph has indistinguishable degrees but no nontrivial
    # automorphisms. Its ties cannot be removed by station exchanges.
    offsets = (-5, -2, -4, 2, 5, -2, 2, 5, -2, -5, 4, 2)
    q, env = _canonical_example(dict.fromkeys(range(12), (14,)), [
        ((s, 14), ((s + step) % 12, 14)) for s, offset in enumerate(offsets)
        for step in (1, offset)])
    counts = Counter()
    with pytest.raises(cdcl.CanonicalizationBudgetExceeded):
        cdcl.symmetry_canonical_graph(q, env, max_nodes=10_000, pay=lambda op: counts.update([op]))
    assert counts["canonical_node"] == 4096
    assert counts["pruning_witness_checked"] >= 66
    for cap in (dict(max_live_alternatives=11), dict(max_depth=1), dict(max_nodes=1)):
        with pytest.raises(cdcl.CanonicalizationBudgetExceeded):
            cdcl.symmetry_canonical_graph(q, env, **cap)


@pytest.mark.parametrize("max_nodes,reason", [
    (1024, "CANONICALIZATION_BUDGET_EXCEEDED"), (4096, "BUDGET_EXHAUSTED"),
])
def test_asymmetric_incidence_support_never_inserts_an_incomplete_class(max_nodes, reason):
    # One singleton eliminates every extra channel of two other stations.
    # Encode the asymmetric Frucht vertex-edge incidence on those channels.
    # This abstract graph exercises search only and never reaches the UHF gate.
    offsets = (-5, -2, -4, 2, 5, -2, 2, 5, -2, -5, 4, 2)
    edges = sorted({tuple(sorted((s, (s + step) % 12))) for s, offset in enumerate(offsets)
                    for step in (1, offset)})
    domains = {1: (14,), 2: tuple(range(14, 27)), 3: tuple(range(14, 33)), 4: tuple(range(14, 37))}
    bans = [((1, 14), (s, c)) for s in (2, 3) for c in domains[s][1:]]
    bans.append(((2, 14), (3, 14)))
    bans.extend(((2, 15 + s), (3, 15 + i)) for i, edge in enumerate(edges) for s in edge)
    root, env = _canonical_example(domains, bans)
    path = cdcl.run_blind_end_to_end_cell(root, env, max_nodes=max_nodes)
    assert path["reason"] == reason and path["stop_phase"] == "canon"
    assert path["deletion_witnesses"] == 3 and path["incomplete_comparison"]
    assert path["canonical_sha256"] is None and path["hard_credit"] == 0
    assert path["classification_decision"] == path["outcome"] == "UNKNOWN"
    assert path["lean"] is None and "classification" not in path["debits"]
    if max_nodes == 4096:
        assert path["search_debits_spent"] == 10_000
    else:
        assert path["debits"]["canonical_node"] == max_nodes
    history = set()
    assert not cdcl._remember_verified(history, path) and not history


@pytest.fixture(scope="module")
def signed_quick(tmp_path_factory):
    folder = tmp_path_factory.mktemp("cdcl")
    output, signature, operator = folder / "receipt", folder / "detached", folder / "operator"
    key = Ed25519PrivateKey.generate()
    operator.write_bytes(key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                           serialization.NoEncryption()))
    subprocess.run([sys.executable, "-W", "error", "-m", cdcl.__name__, "--quick-subset",
                    "--output", str(output), "--signature-output", str(signature),
                    "--signing-key", str(operator)], check=True, timeout=180)
    payload = output.read_bytes()
    detached = json.loads(signature.read_bytes())
    assert cdcl.canonical_json(detached) == signature.read_bytes()
    assert detached["algorithm"] == "Ed25519" and detached["one_shot_key"] is False
    assert detached["receipt_sha256"] == sha256(payload).hexdigest()
    sig = bytes.fromhex(detached["signature_hex"])
    key.public_key().verify(sig, payload)
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(detached["public_key_hex"])).verify(sig, payload)
    receipt = json.loads(payload)
    assert payload == cdcl.canonical_json(receipt)
    return receipt


def test_signed_quick_cli_and_pinned_lean(signed_quick):
    receipt = signed_quick
    cdcl.verify_export_sanitization(receipt)
    assert receipt["quick_subset"] and receipt["overall_disposition"] == "QUICK_SUBSET_PASS"
    assert receipt["verified_counts"] == {mode: {"SAT": 1, "UNSAT": 1} for mode in ("replay", "blind")}
    assert receipt["lean_version"] == "4.35.0" and receipt["bwrap_version"] == "0.6.1"
    assert receipt["lean_commit"] == "eb6cafb7290e8bd5f2937522d8d804f58f02bafc"
    assert receipt["matrix_sha256"] == "549b4114f9dc9dc9015d4634d80117154879ce9651cc8e6a40668d337e2a9a39"
    assert receipt["simulation"] == "HOLD" and receipt["production_authorized"] is False
    assert receipt["opportunity_credit"] == receipt["novelty_credit"] == 0
    assert receipt["fixture_order"] == [cell.name for cell in stress.FROZEN_STRESS_MATRIX]
    assert receipt["search_cap"] == 10_000 and receipt["process_tree_limit_bytes"] == 8 * 1024**3
    assert receipt["max_live_alternatives"] == receipt["max_nodes"] == 4096
    assert receipt["max_depth"] == 128 and receipt["solver_threads"] == 1
    assert set(receipt["tariff"].values()) == {1}
    sat, denial = receipt["cells"]
    assert (sat["name"], denial["name"]) == ("sat14", "path4")
    for mode in ("replay", "blind"):
        for row in (sat, denial):
            path = row[mode]
            report = path["lean"]
            assert report["verified"] and path["status"] == "VERIFIED" and path["hard_credit"] == 1
            assert 0 < report["wall_seconds"] <= path["kernel_limit_sec"] == 30.0
            assert path["kernel_start_sec"] + report["wall_seconds"] <= path["total_sec"] < 60
            assert 0 < report["peak_rss_mb"] <= path["peak_tree_rss_bytes"] / 1e6
            assert 0 < path["peak_tree_rss_bytes"] <= 8 * 1024**3
            assert report["cnf_sha256"] == row["root_sha256"]
            assert path["search_debits_spent"] == sum(path["debits"].values()) <= 10_000
            assert path["debits"] == sum(map(Counter, path["phase_debits"].values()), Counter())
            assert not set(path["debits"]) & {"learn", "unit", "lrat", "dpll_sweep"}
        assert all(v == [] for v in sat[mode]["lean"]["theorem_axioms"].values())
        deps = denial[mode]["lean"]["theorem_axioms"]
        for name in stress._UNSAT_NAMES:
            assert deps[name] == ([] if name in stress._EMPTY_NAMES
                                  else ["Classical.choice", "Quot.sound", "propext"])
    blind = denial["blind"]
    assert blind["outcome"] == "UNSAT" and blind["classification_decision"] == "NOVEL_OBSTRUCTION_CLASS"
    assert blind["deletion_witnesses"] == blind["debits"]["witness_check"] == 4
    assert blind["solver_stats"]["solver_dispatch"] == 10
    assert blind["debits"]["pruning_witness_checked"] > 0
    assert blind["proof_stats"] == dict(proof_record=1, proof_literal=0, proof_hint=21)
    assert blind["lean"]["proof_sha256"] == denial["replay"]["lean"]["proof_sha256"]
    assert sat["blind"]["classification_decision"] == "NOT_APPLICABLE_SAT"
    assert sat["replay"]["search_debits_spent"] == 5


def test_all_twelve_controls_and_strict_full_pass_gate(signed_quick):
    controls = signed_quick["negative_controls"]
    assert set(controls) == {*stress._CONTROL_NAMES, "malformed_proof_rat_or_deletion",
                             "fake_symmetry_automorphism_rejected", "false_early_timeout_rejected",
                             "unverified_history_insertion_rejected", "meter_overrun_10001_refused"}
    assert len(controls) == 12
    assert all(value == dict(status="REJECTED", outcome="UNKNOWN", hard_credit=0)
               for value in controls.values())
    # Fabricated verdict inputs only. No full study or CLI is invoked.
    rows = []
    for cell in stress.FROZEN_STRESS_MATRIX:
        passed = dict(status="VERIFIED", outcome="SAT" if cell.kind == "sat" else "UNSAT", hard_credit=1)
        rows.append(dict(kind=cell.kind, replay=passed.copy(), blind=passed.copy()))
    assert cdcl._verdicts(rows, controls)["overall_disposition"] == "ALL_THREE_PATHS_PASS"
    for mode in ("blind", "replay"):
        for row in rows:
            row[mode]["hard_credit"] = 0
            assert cdcl._verdicts(rows, controls)["overall_disposition"] == "SCALE_QUALIFICATION_STOP"
            row[mode]["hard_credit"] = 1
    for name in controls:
        bad = {**controls, name: stress._control(False)}
        assert cdcl._verdicts(rows, bad)["overall_disposition"] == "SCALE_QUALIFICATION_STOP"
    assert cdcl._verdicts(rows, {})["overall_disposition"] == "SCALE_QUALIFICATION_STOP"


def test_10001_is_refused_before_root_propagation_or_proof_output():
    encoded = _pigeonhole_cnf(2, 1)
    budget = cdcl._Budget(20_000, time.monotonic() + 10)
    for _ in range(9999):
        budget.pay("trial")
    solver = cdcl.MeteredCDCLSolver(encoded, budget)
    with pytest.raises(cdcl._Exhausted):
        solver.solve(emit_proof=True)
    assert solver.trail == [] and not budget.counts["propagation"]
    assert budget.spent == 10_000 and budget.refused == "propagation"
    assert budget.counts == Counter(trial=9999, solver_dispatch=1)
    with pytest.raises(cdcl._Exhausted):
        budget.pay("proof_record")
    assert not budget.counts["proof_record"] and budget.spent == 10_000


@pytest.mark.parametrize("mode", ["blind", "replay"])
def test_exhausted_clique_has_exact_shared_ledger_and_no_lean(mode):
    case = stress.build_stress_case(stress.FROZEN_STRESS_MATRIX[8])
    support = rep.encode_repacking_to_cnf(case.support, case.env)
    assert (len(support.variables), len(support.clauses)) == (207, 6210)
    blind = mode == "blind"
    path = cdcl._run_path(case.root, case.env, search_cap=40_000, **cdcl._inputs(case, blind, set()))
    assert path["status"] == path["reason"] == "BUDGET_EXHAUSTED"
    assert path["outcome"] == "UNKNOWN" and path["hard_credit"] == 0
    assert path["search_debits_spent"] == sum(path["debits"].values()) == 10_000
    assert path["lean"] is path["kernel_start_sec"] is path["kernel_limit_sec"] is None
    assert path["refused_event"] == ("propagation" if blind else "proof_literal")
    assert path["stop_phase"] == ("discovery" if blind else "emit")
    assert path["solver_stats"]["solver_dispatch"] == 1
    assert path["solver_stats"]["propagation"] > 0
    if blind:
        assert not path["phase_debits"]["emit"]
    else:
        assert path["proof_stats"]["proof_record"] > 0
    assert path["lrat_steps"] == path["lrat_bytes"] == 0
    cdcl._check_path(path, case, blind)
    changed = deepcopy(path)
    # Redistribute a decision and update the corresponding phase and summaries.
    for ledger in (changed["debits"], changed["solver_stats"],
                   changed["phase_debits"][path["stop_phase"]]):
        ledger["decision"] -= 1
        ledger["propagation"] += 1
    for bad in (changed, dict(path, refused_event="verification"),
                dict(path, search_debits_spent=9999), dict(path, trace_sha256="0"*64)):
        with pytest.raises(ValueError):
            cdcl._check_path(bad, case, blind)


@pytest.mark.parametrize("limits,reason", [
    ({"max_nodes": 1}, "CANONICALIZATION_BUDGET_EXCEEDED"),
    ({"max_canon_pool": 0}, "CANONICALIZATION_BUDGET_EXCEEDED"),
    ({"max_depth": 0}, "CANONICALIZATION_BUDGET_EXCEEDED"),
    ({"search_cap": 50}, "BUDGET_EXHAUSTED"),
    ({"root_cap": 0.0}, "TIMEOUT"),
    ({"kernel_cap": 0.0}, "TIMEOUT"),
])
def test_guard_failure_is_unknown_and_cannot_insert(limits, reason):
    case = stress.build_stress_case(stress.FROZEN_STRESS_MATRIX[1])
    history = {"1"*64}
    failed = cdcl.run_blind_end_to_end_cell(case.root, case.env,
                                            known_obstruction_classes=frozenset(history), **limits)
    assert failed["reason"] == reason and failed["hard_credit"] == 0
    assert failed["outcome"] == failed["classification_decision"] == "UNKNOWN"
    assert not cdcl._remember_verified(history, failed) and history == {"1"*64}
    if reason == "CANONICALIZATION_BUDGET_EXCEEDED":
        assert failed["incomplete_comparison"] and failed["canonical_sha256"] is None
        assert "classification" not in failed["debits"] and not failed["phase_debits"]["emit"]
    if reason == "BUDGET_EXHAUSTED":
        assert failed["stop_phase"] == "minimization"
        assert failed["search_debits_spent"] == 50 and failed["debits"]["solver_dispatch"] > 1


def test_independent_deletion_gate_rejects_a_false_sat_witness(monkeypatch):
    case = stress.build_stress_case(stress.FROZEN_STRESS_MATRIX[1])
    solve = cdcl.MeteredCDCLSolver.solve

    def dishonest(self, **kwargs):
        y, proof = solve(self, **kwargs)
        return ({} if y else y), proof

    monkeypatch.setattr(cdcl.MeteredCDCLSolver, "solve", dishonest)
    path = cdcl.run_blind_end_to_end_cell(case.root, case.env)
    assert path["reason"] == "INVALID" and path["stop_phase"] == "minimization"
    assert path["debits"]["witness_check"] == 1 and path["hard_credit"] == 0
    assert path["lean"] is None and path["canonical_sha256"] is None
    cdcl._check_path(path, case, True)


def test_multistep_first_uip_denial_passes_pinned_lean():
    ids = (1, 2, 3, 4)
    domains = dict.fromkeys(ids, (14, 15))
    q, env = _canonical_example(domains, [((u, c), (v, c)) for u, v in combinations(ids[:3], 2)
                                          for c in (14, 15)])
    sub = rep._restrict(q, ids[:3])
    path = cdcl._run_path(q, env, blind=False, sub=sub)
    assert path["lrat_steps"] == path["debits"]["learned_clause"] == path["debits"]["proof_record"] == 2
    assert path["outcome"] == "UNSAT" and path["lean"]["verified"]
    assert path["lean"]["theorem_axioms"]["root_restricts_to_support"] == []


def test_sequence_uses_only_verified_classes(signed_quick):
    case = stress.build_stress_case(stress.FROZEN_STRESS_MATRIX[1])
    first = signed_quick["cells"][1]["blind"]
    history = set()
    cdcl._check_path(first, case, True, history)
    for alteration in (dict(lean=None), dict(lean=dict(first["lean"], verified=False)),
                       dict(lean=dict(first["lean"], theorem_axioms={})),
                       dict(incomplete_comparison=True), dict(peak_tree_rss_bytes=2**33 + 1)):
        assert not cdcl._remember_verified(history, dict(first, **alteration)) and not history
    assert cdcl._remember_verified(history, first)
    assert history == {first["canonical_sha256"]}
    with pytest.raises(ValueError):
        cdcl._check_path(first, case, True, history)
    second = dict(first, classification_compared_classes=1, classification_decision="KNOWN_OBSTRUCTION_CLASS")
    cdcl._check_path(second, case, True, history)
    assert cdcl._remember_verified(history, second) and len(history) == 1
    with pytest.raises(ValueError):
        cdcl._check_path(second, case, True, set())


def test_external_watchdog_includes_preparation_and_preserves_partial_trace(monkeypatch):
    case = stress.build_stress_case(stress.FROZEN_STRESS_MATRIX[1])

    def stall(*args):
        time.sleep(10)

    monkeypatch.setattr(cdcl, "_discover", stall)
    path = cdcl.run_blind_end_to_end_cell(case.root, case.env, root_cap=0.15)
    assert path["reason"] == "TIMEOUT" and 0.15 <= path["total_sec"] < 3
    assert path["hard_credit"] == 0 and path["lean"] is None
    assert path["stop_phase"] == "discovery"
    assert path["debits"] == dict(fallback=1, storage=1, validation=1)


def test_external_watchdog_clips_kernel_and_stops_uncooperative_process(monkeypatch):
    case = stress.build_stress_case(stress.FROZEN_STRESS_MATRIX[1])

    def stall(*args, **kwargs):
        time.sleep(10)

    monkeypatch.setattr(rep, "_kernel", stall)
    path = cdcl.run_blind_end_to_end_cell(case.root, case.env, root_cap=2.0, kernel_cap=0.075)
    assert path["reason"] == path["lean"]["reason"] == "TIMEOUT"
    assert path["lean"]["wall_seconds"] >= path["kernel_limit_sec"] == 0.075
    assert path["total_sec"] < 2.0 and path["stop_phase"] == "lean"
    assert path["outcome"] == "UNKNOWN" and path["hard_credit"] == 0


def test_external_tree_memory_overrun_and_duplicate_failure_checks(monkeypatch):
    case = stress.build_stress_case(stress.FROZEN_STRESS_MATRIX[1])
    real = cdcl._tree_sample

    def oversized(pid):
        _, high, seen = real(pid)
        return 2**33 + 1024, high, seen

    monkeypatch.setattr(cdcl, "_tree_sample", oversized)
    path = cdcl.run_blind_end_to_end_cell(case.root, case.env)
    assert path["reason"] == "MEMORY_LIMIT" and path["hard_credit"] == 0
    cdcl._check_path(path, case, True)
    with pytest.raises(ValueError):
        cdcl._check_path(dict(path, peak_tree_rss_bytes=1), case, True)


def test_exit_during_discovery_has_observed_exitcode(monkeypatch):
    case = stress.build_stress_case(stress.FROZEN_STRESS_MATRIX[1])

    def fail(*args):
        raise MemoryError

    with monkeypatch.context() as patch:
        patch.setattr(cdcl, "_discover", fail)
        path = cdcl.run_blind_end_to_end_cell(case.root, case.env)
    assert path["reason"] == "WORKER_EXIT" and path["worker_exitcode"] != 0
    assert path["hard_credit"] == 0
    cdcl._check_path(path, case, True)
    with pytest.raises(ValueError):
        cdcl._check_path(dict(path, worker_exitcode=None), case, True)


def _reject_rehashed(receipt):
    receipt.pop("body_sha256")
    receipt["body_sha256"] = stress._body_hash(receipt)
    with pytest.raises(ValueError, match="unsafe CDCL qualification receipt"):
        cdcl.verify_export_sanitization(receipt)


@pytest.mark.parametrize("kernel", ["verified", "absent", "AXIOMS", "KERNEL", "INFRA", "TIMEOUT"])
def test_rehashed_early_timeout_never_suppresses_history(signed_quick, kernel):
    receipt = deepcopy(signed_quick)
    path = receipt["cells"][1]["blind"]
    path.update(outcome="UNKNOWN", classification_decision="UNKNOWN", reason="TIMEOUT",
                status="TIMEOUT", hard_credit=0, stop_reason="TIMEOUT")
    if kernel == "absent":
        path.update(lean=None, kernel_start_sec=None, kernel_limit_sec=None)
    elif kernel != "verified":
        path["lean"].update(reason=kernel, verified=False)
    receipt.update(cdcl._verdicts(receipt["cells"], receipt["negative_controls"]))
    _reject_rehashed(receipt)


def test_clipped_deadline_and_exact_axiom_failure(signed_quick):
    case = stress.build_stress_case(stress.FROZEN_STRESS_MATRIX[1])
    path = deepcopy(signed_quick["cells"][1]["blind"])
    path.update(reason="AXIOMS", stop_reason="AXIOMS", status="AXIOMS", hard_credit=0,
                outcome="UNKNOWN", classification_decision="UNKNOWN")
    path["lean"].update(reason="AXIOMS", verified=False)
    with pytest.raises(ValueError):
        cdcl._check_path(path, case, True)
    path["lean"]["theorem_axioms"]["root_unsat"] = []
    cdcl._check_path(path, case, True)
    assert not cdcl._remember_verified(set(), path)
    path.update(reason="TIMEOUT", stop_reason="TIMEOUT", status="TIMEOUT",
                kernel_start_sec=42.0, kernel_limit_sec=18.0, total_sec=60.0,
                lean_sec=60.0 - sum(path[p + "_sec"] for p in cdcl._PHASES if p != "lean"))
    path["lean"].update(reason="TIMEOUT", wall_seconds=18.0, axioms=[])
    del path["lean"]["theorem_axioms"]
    cdcl._check_path(path, case, True)
    for changed in (dict(path, kernel_limit_sec=30.0), dict(path, kernel_start_sec=41.0),
                    dict(path, lean=dict(path["lean"], wall_seconds=17.999))):
        with pytest.raises(ValueError):
            cdcl._check_path(changed, case, True)


@pytest.mark.parametrize("mutation", [
    lambda r: r.update(overall_disposition="ALL_THREE_PATHS_PASS"),
    lambda r: r.update(raw_table="forbidden"),
    lambda r: r["source_sha256"].update({"arena_b_v22_cdcl_qualification.py": "0"*64}),
    lambda r: r["tariff"].update(proof_hint=0),
    lambda r: r["negative_controls"].pop("fake_symmetry_automorphism_rejected"),
    lambda r: r["cells"][0]["replay"].update(total_sec=60.0),
    lambda r: r["cells"][0]["blind"]["lean"]["theorem_axioms"].update(repacking_sat=["propext"]),
    lambda r: r["cells"][1]["blind"].pop("trace_sha256"),
    lambda r: r["cells"][1]["blind"].update(trace_sha256="0"*64),
    lambda r: r["cells"][1]["blind"]["solver_stats"].update(restart=1),
    lambda r: r["cells"][1]["blind"]["proof_stats"].update(proof_hint=2),
    lambda r: r["cells"][1]["blind"]["phase_debits"]["canon"].pop("pruning_witness_checked"),
    lambda r: r["cells"][1]["blind"].update(classification_compared_classes=1),
    lambda r: r["cells"][1]["blind"].update(canonical_sha256="0"*64),
    lambda r: r["cells"][1]["blind"].update(deletion_witnesses=3),
    lambda r: r["cells"][1]["blind"]["lean"].update(source_sha256="0"*64),
    lambda r: r["cells"][1]["blind"]["lean"].update(proof_sha256="0"*64),
    lambda r: r["cells"][1]["blind"]["lean"]["theorem_axioms"].update(projection_exact=["propext"]),
    lambda r: r["cells"][1]["blind"]["lean"]["theorem_axioms"].update(root_unsat=[]),
    lambda r: r["cells"][1]["blind"].update(peak_tree_rss_bytes=2**33 + 1),
])
def test_rehashed_export_tampering_is_rejected(signed_quick, mutation):
    receipt = deepcopy(signed_quick)
    mutation(receipt)
    _reject_rehashed(receipt)


def test_refused_overwrites_and_invalid_private_key_never_dispatch(tmp_path, monkeypatch):
    def unexpected(**kwargs):
        pytest.fail("refused CLI must never dispatch")

    monkeypatch.setattr(cdcl, "run_fcc_cdcl_qualification", unexpected)
    destination, key, signature = tmp_path / "out", tmp_path / "key", tmp_path / "sig"
    key.write_bytes(b"too short")
    args = ["--quick-subset", "--output", str(destination), "--signature-output", str(signature)]
    with pytest.raises(ValueError):
        cdcl.main([*args, "--signing-key", str(key)])
    destination.write_bytes(b"keep")
    with pytest.raises(SystemExit):
        cdcl.main(args)
    assert destination.read_bytes() == b"keep" and not signature.exists()
