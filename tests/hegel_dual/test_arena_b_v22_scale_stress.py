"""Synthetic Turn 13 checks. Only the two compact cells run through the CLI."""

import json
import math
import subprocess
import sys
import time
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from hegel_dual.stage0 import arena_b_v21_repacking as rep
from hegel_dual.stage0 import arena_b_v22_scale_stress as stress


def _case(name):
    return stress.build_stress_case(next(c for c in stress.FROZEN_STRESS_MATRIX if c.name == name))


def test_frozen_realized_matrix_and_native_masks():
    cells = stress.FROZEN_STRESS_MATRIX
    assert len({c.name for c in cells}) == len(cells) == 18
    assert {(c.n, c.C) for c in cells if c.kind == "sat"} == {
        (14, 8347), (14, 8500), (24, 20000), (32, 24700), (47, 35300), (61, 48085), (70, 60601)}
    assert {c.n for c in cells if c.kind == "full_clique"} == {14, 32, 61, 70}
    assert {c.support_size for c in cells if c.kind == "restricted"} == {4, 6, 8, 9, 12}
    with pytest.raises(ValueError):
        stress.StressCell("impossible", 14, 48085)
    for cell in cells:
        assert cell.C <= 254*cell.n + 109*math.comb(cell.n, 2)
        case = stress.build_stress_case(cell)
        root, env = case.root, case.env
        enc = rep.encode_repacking_to_cnf(root, env)
        dims = stress._dimensions(enc)
        assert dims["n"] == cell.n and dims["C"] == cell.C
        assert dims["V"] == sum(len(cs) for _, cs in enc.domains)
        assert dims["b"] + sum(1 + math.comb(len(cs), 2) for _, cs in enc.domains) == cell.C
        assert all(14 <= a <= 36 for _, cs in enc.domains for a in cs)
        assert all(a-b in {0, 1, -1, 2, -2} for (_, a), (_, b) in env.interference)
        masks = {(u, v): mask for block in stress._masks(enc.interference) for u, v, mask in block}
        assert len(masks) == dims["m"]
        assert sum(mask.bit_count() for mask in masks.values()) == dims["b"]
        assert all(masks[u, v] >> (23*(a-14) + b-14) & 1
                   for (u, a), (v, b) in env.interference)
        if case.support:
            assert case.planted_synthetic and case.opportunity_credit == case.novelty_credit == 0
            assert case.support == rep._restrict(root, case.support.active_stations)
            assert len(case.support.active_stations) == cell.support_size
        else:
            assert rep.verify_repacking_assignment(root, env, case.assignment)


def test_eight_clique_witness_and_every_nine_clique_deletion():
    case = _case("clique14")
    ids = case.support.active_stations
    assert len(ids) == 9
    assert set(case.support.active_domains.values()) == {tuple(range(14, 37))}
    edges = set(rep.encode_repacking_to_cnf(case.support, case.env).interference)
    assert edges == {((u, a), (v, b)) for u, v in combinations(ids, 2)
                     for a, b in product(range(14, 37), repeat=2) if abs(a-b) <= 2}
    # Sorted chosen channels have gaps >= 3. Nine require a span of 24.
    assert 3 * (len(ids) - 1) > 36 - 14
    spaced = (14, 17, 20, 23, 26, 29, 32, 35)
    for deleted in ids:
        eight = rep._restrict(case.root, [s for s in ids if s != deleted])
        witness = dict(zip(eight.active_stations, spaced, strict=True))
        assert rep.verify_repacking_assignment(eight, case.env, witness)
        assert len(rep.encode_repacking_to_cnf(eight, case.env).interference) == 28 * 109


def test_eight_clique_in_lean_and_last_pair_violation():
    ids = tuple(range(1, 9))
    q, env = _tiny(dict.fromkeys(ids, tuple(range(14, 37))),
                   [((u, a), (v, b)) for u, v in combinations(ids, 2) for a, b in stress._NATIVE])
    enc = rep.encode_repacking_to_cnf(q, env)
    y = dict(zip(ids, (14, 17, 20, 23, 26, 29, 32, 35), strict=True))
    rep._import_closure("Init")
    report = stress.verify_root_sat_lean435(q, env, enc, y)
    assert report["verified"] and report["axioms"] == []
    # Bypass the Python witness gate deliberately. Only the final pair
    # conflicts, so accepting a prefix of the table would pass this proof.
    y[8] = 32
    bad = stress._sat_source(enc, y)
    report = stress._replay_kernel(bad, ("repacking_sat",), ("repacking_sat",), 30.0)
    assert not report["verified"] and report["reason"] == "KERNEL"


@pytest.mark.parametrize("size", [4, 6, 8, 9, 12])
def test_restricted_support_minimality_by_independent_enumeration(size):
    case = _case(f"path{size}")
    sub = case.support
    assert all(cs == case.root.active_domains[u] for u, cs in sub.active_domains.items())
    enc = rep.encode_repacking_to_cnf(sub, case.env)

    def witness(ids):
        for values in product(*(sub.active_domains[s] for s in ids)):
            y = dict(zip(ids, values, strict=True))
            if all(y.get(u) != a or y.get(v) != b for (u, a), (v, b) in enc.interference):
                return y
        return None

    assert witness(sub.active_stations) is None
    for deleted in sub.active_stations:
        part = rep._restrict(case.root, [s for s in sub.active_stations if s != deleted])
        assert rep.verify_repacking_assignment(part, case.env, witness(part.active_stations))
    proof = stress._paid_proof(enc, stress._Budget(10000, time.monotonic() + 60))
    assert rep._well_formed(proof, enc)


def _tiny(domains, edges):
    ids = tuple(domains)
    env = rep.RepackingEnvironment(ids, domains, tuple(edges), "invented")
    return rep.RepackingRequest("tiny", "a", "b", "c", "d", ids, domains, (), "invented"), env


def test_symmetric_pool_is_refused_before_first_permutation(monkeypatch):
    q, env = _tiny({1: tuple(range(14, 37))}, [])

    def forbidden(*_args):
        pytest.fail("a factorial iterator was constructed")

    monkeypatch.setattr(stress, "permutations", forbidden)
    start = time.perf_counter()
    with pytest.raises(stress.CanonicalizationBudgetExceeded):
        stress.guarded_canonical_graph(q, env)
    assert time.perf_counter() - start < 0.05


def test_guarded_parity_and_independent_limits():
    q, env = _tiny({1: (14, 15), 2: (14, 16), 3: (16, 17)},
                   [((1, 14), (2, 14)), ((1, 15), (3, 17)), ((2, 16), (3, 17))])
    assert stress.guarded_canonical_graph(q, env) == rep._canonical_graph(q, env)
    for limit in (dict(max_nodes=2), dict(max_depth=1), dict(max_permutation_pool=1)):
        with pytest.raises(stress.CanonicalizationBudgetExceeded):
            stress.guarded_canonical_graph(q, env, **limit)
    q, env = _tiny({6: (14,), 9: (14, 16), 11: (16,)}, [((6, 14), (9, 14))])
    assert stress.guarded_canonical_graph(q, env) == rep._canonical_graph(q, env)


def test_blind_classification_matches_relabelled_support_and_prepays_lookup():
    first = _case("path12")
    second = _case("path12_high")
    assert first.support.active_stations != second.support.active_stations
    budget = stress._Budget(10000, time.monotonic() + 60)
    novel = stress.classify_blind_support(first.support, first.env, frozenset(), pay=budget.pay)
    assert novel["classification_decision"] == "NOVEL_OBSTRUCTION_CLASS"
    assert novel["classification_compared_classes"] == 0
    known = frozenset({novel["canonical_sha256"]})
    match = stress.classify_blind_support(second.support, second.env, known, pay=budget.pay)
    assert match["canonical_sha256"] == novel["canonical_sha256"]
    assert match["classification_decision"] == "KNOWN_OBSTRUCTION_CLASS"
    assert match["classification_compared_classes"] == 1
    assert budget.counts["classification"] == 2
    assert budget.counts["canonical_node"] > 0

    with pytest.raises(stress.CanonicalizationBudgetExceeded):
        stress.classify_blind_support(first.support, first.env, known, max_nodes=1, pay=budget.pay)
    assert budget.counts["classification"] == 2


def test_mechanical_dpll_stops_at_cumulative_cap():
    case = _case("clique14")
    path = stress._run_path(case.root, case.env, blind=False, sub=case.support)
    assert path["status"] == "BUDGET_EXHAUSTED"
    assert path["outcome"] == "UNKNOWN" and path["hard_credit"] == 0
    assert path["classification_decision"] == "NOT_APPLICABLE_REPLAY"
    assert path["search_debits_spent"] == sum(path["debits"].values()) == 10000
    assert path["dpll_units"] > 0 and path["dpll_learned_clauses"] > 0
    assert 0 < path["lrat_emit_sec"] <= path["emit_sec"]
    assert path["lean"] is None and path["lrat_steps"] == 0


@pytest.mark.parametrize("limits,reason", [
    ({"search_cap": 7}, "BUDGET_EXHAUSTED"),
    ({"root_cap": 0.0}, "TIMEOUT"),
    ({"kernel_cap": 0.0}, "TIMEOUT"),
    ({"max_canon_pool": 1}, "CANONICALIZATION_BUDGET_EXCEEDED"),
])
def test_blind_fallback(limits, reason):
    case = _case("path6")
    result = stress.run_blind_end_to_end_cell(case.root, case.env, **limits)
    assert result["reason"] == reason
    assert result["outcome"] == "UNKNOWN" and result["hard_credit"] == 0
    assert result["classification_decision"] == "UNKNOWN"
    assert result["classification_compared_classes"] == 0
    assert result["search_debits_spent"] <= limits.get("search_cap", 10000)
    assert result["incomplete_comparison"] == ("max_canon_pool" in limits)
    if "max_canon_pool" in limits:
        assert result["canonical_sha256"] is None and "classification" not in result["debits"]
    if "kernel_cap" in limits:
        assert result["support_size"] == result["deletion_witnesses"] == 6
        assert result["lrat_steps"] > 0 and result["canonical_sha256"]
        assert all(result["debits"][k] > 0 for k in
                   ("trial", "minimize", "deletion", "canonical_node", "lrat", "verification"))


def test_invalid_blind_root_cannot_claim_a_classification():
    case = _case("path6")
    result = stress.run_blind_end_to_end_cell(case.support, case.env)
    assert result["reason"] == "INVALID" and result["hard_credit"] == 0
    assert result["classification_decision"] == "UNKNOWN"


def test_blind_cannot_spend_above_frozen_cap():
    case = _case("clique14")
    result = stress.run_blind_end_to_end_cell(case.root, case.env, search_cap=20000)
    assert result["search_debits_spent"] == 10000 and result["status"] == "BUDGET_EXHAUSTED"
    assert result["outcome"] == "UNKNOWN" and result["hard_credit"] == 0


@pytest.fixture(scope="module")
def signed_quick(tmp_path_factory):
    folder = tmp_path_factory.mktemp("scale")
    output, signature, key_path = folder / "out.json", folder / "detached.json", folder / "operator"
    key = Ed25519PrivateKey.generate()
    key_path.write_bytes(key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                           serialization.NoEncryption()))
    subprocess.run([sys.executable, "-W", "error", "-m", stress.__name__, "--quick-subset",
                    "--output", str(output), "--signature-output", str(signature),
                    "--signing-key", str(key_path)], check=True)
    payload = output.read_bytes()
    detached = json.loads(signature.read_bytes())
    assert stress.canonical_json(detached) == signature.read_bytes()
    assert detached["algorithm"] == "Ed25519" and detached["one_shot_key"] is False
    assert detached["receipt_sha256"] == sha256(payload).hexdigest()
    sig = bytes.fromhex(detached["signature_hex"])
    key.public_key().verify(sig, payload)
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(detached["public_key_hex"])).verify(sig, payload)
    receipt = json.loads(payload)
    assert payload == stress.canonical_json(receipt) and not payload.endswith(b"\n")
    return receipt


def test_signed_cli_quick_receipt(signed_quick):
    body = dict(signed_quick)
    digest = body.pop("body_sha256")
    assert digest == sha256(stress.canonical_json(body)).hexdigest()
    assert body["clock_basis"] == "UTC start plus monotonic elapsed time"
    assert body["quick_subset"] and len(body["cells"]) == 2
    assert body["sat_full_root_verdict"] == body["known_support_unsat_replay_verdict"] == "PASS"
    assert body["blind_end_to_end_verdict"] == "FAIL"
    assert body["overall_disposition"] == "REPLAY_ONLY_PASS_BLIND_DISCOVERY_FAIL"
    assert body["elapsed_seconds"] >= sum(
        row["replay"]["total_sec"] + row["blind"]["total_sec"] for row in body["cells"])
    stress.verify_export_sanitization(signed_quick)


def test_real_lean_compact_qualification(signed_quick, capsys):
    assert signed_quick["lean_commit"] == "eb6cafb7290e8bd5f2937522d8d804f58f02bafc"
    assert signed_quick["lean_version"] == "4.35.0" and signed_quick["bwrap_version"] == "0.6.1"
    sat, unsat = signed_quick["cells"]
    assert [tuple(row[k] for k in ("n", "V", "m", "b", "C")) for row in (sat, unsat)] == [
        (14, 322, 91, 4944, 8500), (14, 250, 90, 5905, 8500)]
    for row in (sat, unsat):
        result = row["replay"]
        report = result["lean"]
        assert result["status"] == "VERIFIED" and report["verified"]
        assert result["classification_decision"] == "NOT_APPLICABLE_REPLAY"
        assert result["classification_compared_classes"] == 0
        assert result["lean_sec"] >= report["wall_seconds"]
        assert 0 < report["wall_seconds"] <= 30 and report["peak_rss_mb"] > 0
        assert report["source_bytes"] > 0 and report["cnf_sha256"] == row["root_sha256"]
        with capsys.disabled():
            print(f"\n{row['name']} Lean {report['wall_seconds']} s, "
                  f"{report['source_bytes']} bytes, {report['peak_rss_mb']} MB")
    deps = sat["replay"]["lean"]["theorem_axioms"]
    assert "repacking_sat" in deps and all(v == [] for v in deps.values())
    deps = unsat["replay"]["lean"]["theorem_axioms"]
    for name in (stress._CHECKER, "cnf_unsat", "semantic_to_cnf", "repacking_unsat",
                 "support_unsat", "root_unsat"):
        assert deps[name] == ["Classical.choice", "Quot.sound", "propext"]
    assert deps["projection_exact"] == deps["root_restricts_to_support"] == []
    assert unsat["support_size"] == 4 and unsat["replay"]["lrat_steps"] > 0
    assert sat["blind"]["outcome"] == "SAT"
    assert sat["blind"]["classification_decision"] == "NOT_APPLICABLE_SAT"
    assert sat["blind"]["classification_compared_classes"] == 0
    assert sat["blind"]["debits"]["classification"] == 1
    assert sat["blind"]["lean_sec"] >= sat["blind"]["lean"]["wall_seconds"]
    assert unsat["blind"]["incomplete_comparison"] and unsat["blind"]["hard_credit"] == 0
    assert unsat["blind"]["classification_decision"] == "UNKNOWN"


def test_all_negative_controls(signed_quick):
    controls = signed_quick["negative_controls"]
    assert set(controls) == {"altered_support_domain", "missing_or_fabricated_ban", "stale_root",
                             "wrong_policy_or_context", "corrupt_lrat", "invalid_assignment",
                             "satisfying_restriction"}
    assert all(value == dict(status="REJECTED", outcome="UNKNOWN", hard_credit=0)
               for value in controls.values())


def test_overlapping_failures_and_wrong_admission(signed_quick):
    rows = deepcopy(signed_quick["cells"])
    blind = rows[1]["blind"]
    assert blind["incomplete_comparison"]
    blind.update(reason="TIMEOUT", status="TIMEOUT", total_sec=60.0)
    stress._check_path(blind, rows[1], True)
    controls = signed_quick["negative_controls"]
    assert stress._verdicts(rows, controls)["overall_disposition"] == "REPLAY_ONLY_PASS_BLIND_DISCOVERY_FAIL"
    rows[1]["blind"] = rows[0]["blind"]
    assert stress._verdicts(rows, controls)["overall_disposition"] == "SCALE_QUALIFICATION_STOP"


def test_induced_table_and_provenance_are_checked_even_with_a_valid_denial():
    case = _case("path4")
    root, sub, env = case.root, case.support, case.env
    parent = rep.encode_repacking_to_cnf(root, env)
    child = rep.encode_repacking_to_cnf(sub, env)
    proof = rep.generate_synthetic_lrat_proof(child)
    station = next(s for s, cs in child.domains if len(cs) > 1)
    narrowed = replace(sub, active_domains={**sub.active_domains, station: sub.active_domains[station][1:]})
    smaller = rep.encode_repacking_to_cnf(narrowed, env)
    other_proof = rep.generate_synthetic_lrat_proof(smaller)
    assert rep._well_formed(other_proof, smaller)
    for q, enc, actions in [(narrowed, smaller, other_proof), (replace(sub, profile_id="stale"), child, proof),
                            (sub, replace(child, interference=child.interference[:-1]), proof),
                            (sub, replace(child, bijection_sha256="0"*64), proof)]:
        report = stress.verify_root_unsat_via_restriction_lean435(root, q, env, parent, enc, actions)
        assert not report["verified"] and report["reason"] == "INVALID_CERTIFICATE"


def test_kernel_rejects_incomplete_projection_independently():
    case = _case("path4")
    parent = rep.encode_repacking_to_cnf(case.root, case.env)
    child = rep.encode_repacking_to_cnf(case.support, case.env)
    proof = rep.generate_synthetic_lrat_proof(child)
    source, _ = rep._lean_refutation(child, proof)
    source += rep._semantic_bridge(child)
    # Keep both the LRAT denial and its semantic bridge intact. Change only
    # the independently serialized root so one support ban is missing.
    altered = replace(parent, interference=tuple(e for e in parent.interference
                                                 if e != child.interference[-1]))
    source += stress._restriction_source(altered, child)
    report = stress._replay_kernel(source, stress._UNSAT_NAMES, stress._EMPTY_NAMES, 30.0)
    assert not report["verified"] and report["reason"] == "KERNEL"
    line = source[:source.index("theorem projection_exact")].count("\n") + 1
    assert f'"line":{line}' in report["error"]


def test_live_gate_rejects_weakened_root_axioms(monkeypatch, signed_quick):
    report = deepcopy(signed_quick["cells"][1]["replay"]["lean"])
    report["theorem_axioms"]["root_unsat"] = []
    monkeypatch.setattr(rep, "_kernel", lambda *args, **kwargs: report)
    checked = stress._replay_kernel("", stress._UNSAT_NAMES, stress._EMPTY_NAMES, 30.0)
    assert not checked["verified"] and checked["reason"] == "AXIOMS"


def _reject_rehashed(receipt):
    receipt.pop("body_sha256")
    receipt["body_sha256"] = sha256(stress.canonical_json(receipt)).hexdigest()
    with pytest.raises(ValueError, match="unsafe stress receipt"):
        stress.verify_export_sanitization(receipt)


@pytest.fixture(scope="module")
def signed_full():
    folder = Path(__file__).resolve().parents[2] / "workflow/stage0_k0_v22"
    payload = (folder / "fcc_synthetic_scale_stress_receipt.json").read_bytes()
    assert sha256(payload).hexdigest() == "9fa983b9348022508ff96ba76380a3a0b9dd900364003ff4fe5792ffcaa8fd99"
    receipt = json.loads(payload)
    stress.verify_export_sanitization(receipt)
    return receipt


@pytest.mark.parametrize("kernel", ["verified", "AXIOMS", "absent"])
def test_rejects_early_timeout_that_changes_class_history(signed_full, kernel):
    changed = deepcopy(signed_full)
    paths = {row["name"]: row["blind"] for row in changed["cells"]}
    first, second = paths["path12"], paths["path12_high"]
    assert first["lean"]["verified"] and round(first["total_sec"], 6) == 12.048187
    assert second["classification_decision"] == "KNOWN_OBSTRUCTION_CLASS"
    assert second["classification_compared_classes"] == 4
    first.update(status="TIMEOUT", reason="TIMEOUT", outcome="UNKNOWN",
                 classification_decision="UNKNOWN", hard_credit=0)
    if kernel == "AXIOMS":
        first["lean"].update(verified=False, reason="AXIOMS")
    elif kernel == "absent":
        first["lean"] = None
    second.update(classification_decision="NOVEL_OBSTRUCTION_CLASS", classification_compared_classes=3)
    _reject_rehashed(changed)


@pytest.mark.parametrize("failure", ["KERNEL", "INFRA", "AXIOMS", "TIMEOUT"])
def test_rejects_premature_timeout_even_with_failed_kernel(signed_quick, failure):
    row = signed_quick["cells"][1]
    path = deepcopy(row["replay"])
    path.update(status="TIMEOUT", reason="TIMEOUT", outcome="UNKNOWN", hard_credit=0)
    report = path["lean"]
    report.update(verified=False, reason=failure)
    if failure == "AXIOMS":
        report["theorem_axioms"]["root_unsat"] = []
    with pytest.raises(ValueError, match="unsafe stress receipt"):
        stress._check_path(path, row, False)


def test_exact_axioms_cannot_be_reported_as_axiom_failure(signed_quick):
    changed = deepcopy(signed_quick)
    path = changed["cells"][0]["blind"]
    path.update(status="AXIOMS", reason="AXIOMS", outcome="UNKNOWN",
                classification_decision="UNKNOWN", hard_credit=0)
    path["lean"].update(verified=False, reason="AXIOMS")
    changed.update(stress._verdicts(changed["cells"], changed["negative_controls"]))
    _reject_rehashed(changed)


@pytest.mark.parametrize("wall,total", [(30.0, 31.0), (20.0, 59.9999)])
def test_actual_kernel_timeout_can_precede_root_deadline(signed_quick, wall, total):
    row = signed_quick["cells"][0]
    path = deepcopy(row["replay"])
    path.update(status="TIMEOUT", reason="TIMEOUT", outcome="UNKNOWN", hard_credit=0,
                total_sec=total, lean_sec=total - path["emit_sec"])
    path["lean"].update(verified=False, reason="TIMEOUT", wall_seconds=wall,
                        axioms=[], theorem_axioms={})
    stress._check_path(path, row, False)


def test_verified_kernel_timeout_requires_root_deadline(signed_quick):
    row = signed_quick["cells"][0]
    path = dict(row["blind"], status="TIMEOUT", reason="TIMEOUT", outcome="UNKNOWN",
                classification_decision="UNKNOWN", hard_credit=0, total_sec=60.0)
    stress._check_path(path, row, True)
    path["total_sec"] = math.nextafter(60.0, 0.0)
    with pytest.raises(ValueError, match="unsafe stress receipt"):
        stress._check_path(path, row, True)


def test_rejects_stripped_blind_sat14_discovery(signed_full):
    changed = deepcopy(signed_full)
    path = next(row["blind"] for row in changed["cells"] if row["name"] == "sat14")
    assert path["status"] == "VERIFIED" and path["search_debits_spent"] == 89
    assert path["debits"]["trial"] == 80 and path["debits"]["greedy"] == 1
    del path["debits"]["trial"], path["debits"]["greedy"]
    path["search_debits_spent"] = 8
    _reject_rehashed(changed)


def test_rejects_redistributed_blind_sat_debits(signed_quick):
    changed = deepcopy(signed_quick)
    counts = changed["cells"][0]["blind"]["debits"]
    counts["trial"] -= 1
    counts["candidate"] += 1
    _reject_rehashed(changed)


@pytest.mark.parametrize("key", ["replay", "blind"])
def test_rejects_empty_exhausted_clique(signed_full, key):
    changed = deepcopy(signed_full)
    path = next(row[key] for row in changed["cells"] if row["name"] == "clique14")
    assert path["reason"] == "BUDGET_EXHAUSTED" and path["search_debits_spent"] == 10_000
    path.update(debits={}, search_debits_spent=0, dpll_sweeps=0, dpll_units=0, dpll_learned_clauses=0)
    _reject_rehashed(changed)


@pytest.mark.parametrize("key,operation", [("replay", "decision"), ("blind", "trial")])
def test_exhausted_clique_requires_full_search_cap(signed_full, key, operation):
    row = next(row for row in signed_full["cells"] if row["name"] == "clique14")
    path = deepcopy(row[key])
    path["debits"][operation] -= 1
    path["search_debits_spent"] -= 1
    with pytest.raises(ValueError, match="unsafe stress receipt"):
        stress._check_path(path, row, key == "blind")


@pytest.mark.parametrize("key", ["blind", "replay"])
def test_rejects_impossible_exhausted_clique_debits(signed_full, key):
    changed = deepcopy(signed_full)
    path = next(row[key] for row in changed["cells"] if row["name"] == "clique14")
    counts = path["debits"]
    if key == "blind":
        counts["trial"] += counts.pop("candidate") + counts.pop("greedy")
    else:
        counts["trial"] = counts.pop("decision")
    assert sum(counts.values()) == path["search_debits_spent"] == 10_000
    _reject_rehashed(changed)


@pytest.mark.parametrize("key,source,target", [
    ("blind", "trial", "probe"), ("replay", "decision", "conflict"),
])
def test_exhaustion_rejects_redistribution_within_the_same_phase(signed_full, key, source, target):
    row = next(row for row in signed_full["cells"] if row["name"] == "clique14")
    path = deepcopy(row[key])
    path["debits"][source] -= 1
    path["debits"][target] += 1
    with pytest.raises(ValueError, match="unsafe stress receipt"):
        stress._check_path(path, row, key == "blind")


def _compact_blind_pair(monkeypatch, signed_quick, fail_first_blind=False):
    # Exercise discovery, minimization, classification and proof emission on two
    # compact relabelings. Substitute only the preflight, controls and kernel.
    cells = (stress.StressCell("first", 14, 600, "restricted", 12),
             stress.StressCell("second", 15, 900, "restricted", 12))
    monkeypatch.setattr(stress, "FROZEN_STRESS_MATRIX", cells)
    monkeypatch.setattr(rep, "qualify_lean435_lrat_checker", lambda: {"verified": True})
    monkeypatch.setattr(rep, "_import_closure", lambda module: rep._IMPORT_PINS[module])
    monkeypatch.setattr(stress, "run_negative_controls", lambda: signed_quick["negative_controls"])
    results = iter((True, not fail_first_blind, True, True))

    def kernel(source, names, empty, timeout):
        if not next(results):
            return stress._rejection("KERNEL")
        report = deepcopy(signed_quick["cells"][1]["replay"]["lean"])
        report.update(stress._source_commitment(source, names), wall_seconds=1e-9)
        return report

    monkeypatch.setattr(stress, "_replay_kernel", kernel)
    return stress.run_fcc_scale_stress_study(quick_subset=True)


@pytest.mark.parametrize("fail_first_blind", [False, True])
def test_only_verified_blind_classes_carry_forward(monkeypatch, signed_quick, fail_first_blind):
    receipt = _compact_blind_pair(monkeypatch, signed_quick, fail_first_blind)
    first, second = (row["blind"] for row in receipt["cells"])
    assert all(row["opportunity_credit"] == row["novelty_credit"] == 0 for row in receipt["cells"])
    assert first["canonical_sha256"] == second["canonical_sha256"]
    assert first["classification_compared_classes"] == 0
    assert second["classification_compared_classes"] == int(not fail_first_blind)
    assert second["debits"]["classification"] == 1
    if fail_first_blind:
        assert first["classification_decision"] == "UNKNOWN" and first["hard_credit"] == 0
        assert second["classification_decision"] == "NOVEL_OBSTRUCTION_CLASS"
        return
    assert first["classification_decision"] == "NOVEL_OBSTRUCTION_CLASS"
    assert second["classification_decision"] == "KNOWN_OBSTRUCTION_CLASS"


def test_rejects_inconsistent_blind_class_history(monkeypatch, signed_quick):
    receipt = _compact_blind_pair(monkeypatch, signed_quick)
    for change in (dict(classification_decision="NOVEL_OBSTRUCTION_CLASS"),
                   dict(classification_compared_classes=0),
                   dict(classification_decision="NOVEL_OBSTRUCTION_CLASS", canonical_sha256="0"*64)):
        changed = deepcopy(receipt)
        changed["cells"][1]["blind"].update(change)
        _reject_rehashed(changed)


def test_rejects_missing_blind_unsat_debits(monkeypatch, signed_quick):
    receipt = _compact_blind_pair(monkeypatch, signed_quick)
    for operation in ("minimize", "deletion", "witness_check", "canonical_node", "lrat"):
        changed = deepcopy(receipt)
        path = changed["cells"][1]["blind"]
        path["search_debits_spent"] -= path["debits"].pop(operation)
        _reject_rehashed(changed)


@pytest.mark.parametrize("key,source,target", [
    ("replay", "emit_hints", "emit_sweep"),
    ("blind", "trial", "probe"),
    ("blind", "canonical_node", "minimize"),
])
def test_rejects_redistributed_unsat_debits(monkeypatch, signed_quick, key, source, target):
    changed = _compact_blind_pair(monkeypatch, signed_quick)
    counts = changed["cells"][0][key]["debits"]
    assert counts[source] > 1
    counts[source] -= 1
    counts[target] += 1
    _reject_rehashed(changed)


def test_rejects_zero_elapsed_even_with_matching_timestamps(signed_quick):
    changed = deepcopy(signed_quick)
    changed.update(elapsed_seconds=0.0, finished_at_utc=changed["started_at_utc"])
    _reject_rehashed(changed)


@pytest.mark.parametrize("index,key", [(0, "replay"), (1, "replay"), (0, "blind")])
def test_rejects_zero_lean_phase_with_positive_kernel_time(signed_quick, index, key):
    changed = deepcopy(signed_quick)
    path = changed["cells"][index][key]
    assert path["lean"]["wall_seconds"] > 0
    path["lean_sec"] = 0.0
    _reject_rehashed(changed)


@pytest.mark.parametrize("index,key,operation", [
    (0, "replay", "verification"), (0, "replay", "translate"),
    (1, "replay", "lrat"), (1, "replay", "emit_sweep"),
    (0, "blind", "graph"), (0, "blind", "candidate"), (0, "blind", "classification"),
])
def test_rejects_missing_mandatory_debits_even_when_total_matches(signed_quick, index, key, operation):
    changed = deepcopy(signed_quick)
    path = changed["cells"][index][key]
    path["search_debits_spent"] -= path["debits"][operation]
    path["debits"][operation] = 0
    _reject_rehashed(changed)


@pytest.mark.parametrize("index,key", [(0, "replay"), (1, "replay"), (0, "blind"), (1, "blind")])
@pytest.mark.parametrize("field,value", [("source_bytes", 1), ("source_sha256", "0"*64)],
                         ids=["one-byte", "arbitrary-digest"])
def test_rejects_false_source_commitments(monkeypatch, signed_quick, index, key, field, value):
    changed = (_compact_blind_pair(monkeypatch, signed_quick) if (index, key) == (1, "blind")
               else deepcopy(signed_quick))
    changed["cells"][index][key]["lean"][field] = value
    _reject_rehashed(changed)


@pytest.mark.parametrize("name", [
    stress._CHECKER, "cnf_unsat", "semantic_to_cnf", "repacking_unsat", "support_unsat", "root_unsat",
])
def test_rejects_stripped_unsat_axioms(signed_quick, name):
    changed = deepcopy(signed_quick)
    changed["cells"][1]["replay"]["lean"]["theorem_axioms"][name] = []
    _reject_rehashed(changed)


def test_export_rejects_even_rehashed_tampering(signed_quick):
    for mutate in (
        lambda body: body.update(raw_table="not permitted"),
        lambda body: body.update(overall_disposition="ALL_THREE_PATHS_PASS"),
        lambda body: body["cells"][1].update(C=8400),
        lambda body: body["cells"][1]["blind"].update(hard_credit=1),
        lambda body: body["cells"][0]["replay"].update(classification_decision="UNKNOWN"),
        lambda body: body["cells"][0]["blind"].update(classification_decision="KNOWN_OBSTRUCTION_CLASS"),
        lambda body: body["cells"][1]["blind"].update(classification_decision="NOVEL_OBSTRUCTION_CLASS"),
        lambda body: body["cells"][0]["replay"]["lean"].update(host_path="/private"),
        lambda body: body["cells"][0]["replay"]["lean"]["theorem_axioms"].update(
            repacking_sat=["Classical.choice"]),
    ):
        changed = deepcopy(signed_quick)
        mutate(changed)
        _reject_rehashed(changed)


def test_key_reader_refuses_links_wrong_size_and_custody(tmp_path):
    key, link = tmp_path / "private", tmp_path / "linked"
    key.write_bytes(bytes(32))
    assert stress._read_signing_key(key) == bytes(32)
    link.symlink_to(key)
    short = tmp_path / "short"
    short.write_bytes(bytes(31))
    for path in (link, short, tmp_path / "raw_cache" / "key", tmp_path / "data.csv"):
        with pytest.raises(ValueError):
            stress._read_signing_key(path)
    (tmp_path / "second").hardlink_to(key)
    with pytest.raises(ValueError):
        stress._read_signing_key(key)
