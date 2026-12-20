"""Offline Gate B proof, fail-closed publication and frozen-log regression tests."""

from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess

import pytest

from hegel_machine.cognition import m14_lean_kernel as kernel
from hegel_machine.cognition import m14_m3_gate_b_halt as halt
from hegel_machine.cognition import m14_m3_gate_b_scan as scan
from hegel_machine.cognition import m14_m3_sampler as sampler
from hegel_machine.cognition.m14_m1_lean_runner import assert_zero_live_dispatch


_ROOT = Path(__file__).resolve().parents[1]
_LOG = _ROOT / "docs/architecture/M14_M3_EXCLUSION_LOG.json"
_NAME = "fully_qualified_decl_name"
_BG = "IsCompactlyGenerated.BooleanGenerators."
_TERMINAL = "EXC_REGIME_ALLOC_UNFILLED"


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


@pytest.fixture(scope="module", autouse=True)
def offline():
    assert_zero_live_dispatch()
    halt._preflight(kernel.LEAN_ENV)
    yield
    assert_zero_live_dispatch()


@pytest.fixture(scope="module")
def log():
    return json.loads(_LOG.read_bytes())


@pytest.mark.parametrize("key", scan._OFFLINE)
def test_offline_switches_fail_before_scan(key, tmp_path, monkeypatch):
    monkeypatch.setenv(key, "0" if key == "PYTHONDONTWRITEBYTECODE" else "1")
    out = tmp_path / "log.json"
    with pytest.raises(RuntimeError):
        halt.verify_and_build_gate_b_halt(tmp_path / "absent", out)
    assert not out.exists()


@pytest.mark.parametrize("path", halt._INPUT_PINS, ids=lambda p: p.name)
def test_each_protocol_pin_rejects_drift(path, monkeypatch, tmp_path):
    read = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: read(p) + (b"!" if p == path else b""))
    with pytest.raises(RuntimeError, match="Pin mismatch"):
        halt.verify_and_build_gate_b_halt(tmp_path / "absent", tmp_path / "log")
    assert not list(tmp_path.iterdir())


def test_private_scan_pin_checked_before_parse_or_publication(tmp_path, monkeypatch):
    path, out = tmp_path / "phase1_scan.json", tmp_path / "log"
    path.write_bytes(b"invalid")
    monkeypatch.setattr(kernel, "_sandbox", lambda *a, **k: pytest.fail("Premature Lean probe"))
    with pytest.raises(RuntimeError, match="Pin mismatch for phase1_scan.json"):
        halt.verify_and_build_gate_b_halt(path, out)
    assert not out.exists()


def test_bad_lean_pin_rejected_before_scan(monkeypatch, tmp_path):
    monkeypatch.setitem(kernel._PINS, "lean", "0" * 64)
    with pytest.raises(RuntimeError, match="pin mismatch for lean"):
        halt.verify_and_build_gate_b_halt(tmp_path / "absent", tmp_path / "log")
    assert not list(tmp_path.iterdir())


def test_freeze_preserves_existing_bytes_and_rejects_frame_or_symlink(tmp_path):
    out = tmp_path / "log"
    halt._freeze(out, {"a": 1})
    halt._freeze(out, {"a": 1})
    with pytest.raises(RuntimeError, match="overwrite"):
        halt._freeze(out, {"a": 2})
    alias = tmp_path / "alias"
    alias.symlink_to(out)
    for path in (alias, tmp_path / "M14_M3_CANDIDATE_FRAME.json"):
        with pytest.raises(RuntimeError, match="destination"):
            halt.verify_and_build_gate_b_halt(tmp_path / "absent", path)
    assert out.read_bytes() == b'{"a":1}'


@pytest.mark.parametrize("same_module,transitive,expected", [
    (True, False, False), (False, True, False), (False, False, True),
])
def test_two_slots_match_exact_240_slot_sampler(same_module, transitive, expected):
    edges, modules, clients = {}, {}, {}
    for i in ("1", "2"):
        a, b, x, y, u, v = (n + i for n in "abxyuv")
        modules[a] = modules[b] = "first" if i == "1" or same_module else "second"
        clients[a], clients[b] = {x, y, u, v}, {u, v}
        edges.update({a: (), b: (), x: (a,), y: (a,), u: (a, b), v: (a, b)})
        if i == "2" and transitive:
            edges[y], edges["mid"] = (a, "mid"), (b,)
    ancestors = sampler.compute_ancestors(edges)
    pairs = halt._raw_pairs(clients, clients)
    inc, free, sets = halt._screen_pairs(pairs, clients, modules, ancestors)
    assert len(inc) == len(pairs) == 2 and len(free) == (1 if transitive else 2)
    assert halt._two_disjoint(sets) is expected
    m3, m4 = next(sampler.joint_subtype_maps())
    slots = sampler.canonical_slot_order()
    assert len(slots) == 240
    assert sampler.global_feasible(m3, m4, {}, (), slots, halt._relaxed_domains(sets),
                                   halt._overlap) is expected


def test_incomparability_and_direct_exclusivity_are_independent():
    clients = {"a": {"x", "y", "u", "v"}, "b": {"u", "v"}}
    assert not halt._raw_pairs(clients, {"b": {"u", "v", "y"}})
    pairs = halt._raw_pairs(clients, clients)
    for a, b in (("a", "b"), ("b", "a")):
        ancestors = sampler.compute_ancestors({a: ["mid"], "mid": [b]})
        assert halt._screen_pairs(pairs, clients, {}, ancestors) == ([], [], set())


def test_joint_refuses_positive_or_incomplete_enumeration(monkeypatch):
    sets = {frozenset({"S4.module"})}
    with monkeypatch.context() as m:
        m.setattr(sampler, "global_feasible", lambda *args: True)
        with pytest.raises(RuntimeError, match="feasible completion"):
            halt._verify_joint(sets)
    pair = next(sampler.joint_subtype_maps())
    monkeypatch.setattr(sampler, "joint_subtype_maps", lambda: iter([pair, pair]))
    with pytest.raises(RuntimeError, match="Duplicate"):
        halt._verify_joint(sets)
    monkeypatch.setattr(sampler, "joint_subtype_maps", lambda: iter([pair]))
    with pytest.raises(RuntimeError, match="Incomplete"):
        halt._verify_joint(sets)


def test_percolation_uses_only_focals_and_matches_sampler():
    def unit(n, s, module, stmt=None, skeleton=None):
        return {_NAME: n, "focal_key": n, "stratum_id": s, "M_src": module,
                "norm_stmt_sha256": stmt or n, "proof_skeleton_sha256": skeleton}

    rows = [unit("a", "S1", "A"), unit("b", "S1", "A"), unit("c", "S2", "C"),
            unit("d", "S2", "D", "c"), unit("e", "S2", "E", skeleton="sk"),
            unit("f", "S2", "F", skeleton="sk"), unit("g", "S1", "G")]
    ancestors = sampler.compute_ancestors({"c": ["mid"], "mid": ["b"], "client": ["a", "g"]})
    comp = sampler.build_focal_conflict_graph(rows, ancestors)
    graph = halt.audit_g_focal_percolation(rows, ancestors, {"S2": [("e", "f")]})
    assert graph["edges_by_rule"] == dict(Anc=1, M_src=1, norm_stmt_sha256=1,
                                          proof_skeleton_sha256=1)
    assert graph["cross_stratum_component_sizes"] == [4]
    assert graph["post_drop"]["S2"]["regime2_pairs"] == 1
    for s in sampler.STRATA:
        labels = [comp[r[_NAME]] for r in rows if r["stratum_id"] == s]
        keep = [c for c in labels if c != "EXC_CROSS_STRATUM_COMPONENT"]
        assert graph["post_drop"][s]["focals"] == len(keep)
        assert graph["post_drop"][s]["components"] == len(set(keep))
        assert graph["cross_stratum_drops_by_stratum"][s] == len(labels) - len(keep)
    # Removing a bridge can undo a structural drop. It cannot create a new module.
    split = halt.audit_g_focal_percolation([r for r in rows if r[_NAME] != "c"], ancestors, {})
    assert split["cross_stratum_component_sizes"] == []


def test_canonical_log_pins_safety_and_sentinel_allowlist(log):
    encoded = _LOG.read_bytes()
    assert encoded == canonical(log)
    assert sha256(encoded).hexdigest() == (
        "e0945bf7112e1da53f5bda1acfbc1d4747fc4944340f5aceb3e0bd3e8b1f6add")
    assert log["schema_version"] == "m14-m3-gate-b-halt-v1"
    assert log["protocol_version"] == "v1.9"
    assert log["gate_b_verdict"] == "HALT_EXC_REGIME_ALLOC_UNFILLED"
    assert log["terminal_code"] == _TERMINAL
    assert log["candidate_frame_status"] == "NOT_FROZEN_HALTED_EXC_REGIME_ALLOC_UNFILLED"
    assert log["m_joint_size"] == 0 and log["m_joint_total_checked"] == 29400
    pins = log["protocol_pins"]
    assert pins["lean_toolchain"] == "leanprover/lean4:v4.15.0"
    assert pins["mathlib_rev"] == kernel.MATHLIB_REV and pins["kernel_pins"] == kernel._PINS
    assert pins["phase1_scan.json"] == (
        "81c352292c1858038cfee24afe5fe735bd7fedb70728f99f6bc584bf015e8a8c")
    for path, digest in halt._INPUT_PINS.items():
        assert pins[path.name] == sha256(path.read_bytes()).hexdigest() == digest
    assert log["safety_and_blindness_attestation"] == dict(
        M14_ALLOW_LIVE_LLM=0, AUTHORIZED_LIVE_DISPATCHES=0, CODEX_ROUTER_BACKUP_AUTO_REDEEM=0,
        PYTHONDONTWRITEBYTECODE=1, efficacy_evaluations_performed=0, nollm_enum_runs=0,
        beacon_queries_performed=0, sealed_holdout_bytes_accessed=0, private_witnesses_exported=0)
    for token in (b"type_pp", b"proof_body", b"witnesses_sha256", b"x_pub", b"guard_menu",
                  b'"witnesses"', b'"clients"', b'"ancestors_map"', b"/home/", b".cache/"):
        assert token not in encoded
    rows = log["E_dev_decls"]
    names = [r[_NAME] for r in rows]
    assert names == sorted(set(names)) and len(rows) == 54
    assert sha256(canonical(rows)).hexdigest() == (
        "ccbcc64481aaa94876b63d1a63ef5a5226b61aac004cadc76fd60aeb35b51f39")
    excluded = sampler.load_excluded_34_modules()
    for row in rows:
        assert set(row) == {_NAME, "M_src", "fan_in", "norm_stmt_sha256", "proof_skeleton_sha256",
                            "ancestors_count", "provenance"}
        assert row["M_src"] in excluded and row["ancestors_count"] >= 0 and row["fan_in"] >= 0
        assert len(row["norm_stmt_sha256"]) == 64
        assert row["proof_skeleton_sha256"] is None or len(row["proof_skeleton_sha256"]) == 64
        assert row["provenance"] and row["provenance"] == sorted(set(row["provenance"]))


def test_census_exclusions_and_component_accounting(log):
    census = log["census_reconciliation"]
    assert census["total_mathlib_thms"] == 181650
    assert census["excluded_34_thms"] == 4692
    assert census["s1_s8_clean_thms"] == sum(census["clean_by_stratum"].values()) == 144278
    assert census["clean_by_stratum"]["S4"] == 12733 and census["structural_focals"] == 5007
    codes = log["exclusion_taxonomy"]
    assert len(codes) == 20 and set(codes) == set(sampler.EXCLUSION_TAXONOMY)
    graph = log["monotone_infeasibility_certificate"]["proof_2_g_focal_percolation"]
    halt._check_percolation(graph)
    assert graph["largest_component"]["size"] == 4610
    assert graph["post_drop"]["S5"]["transitive_b_free_pairs"] == 1
    assert sum(r["regime2_pairs"] == 0 for r in graph["post_drop"].values()) == 5
    for code, row in codes.items():
        assert set(row["per_stratum"]) == set(sampler.STRATA)
        assert row["total"] == sum(row["per_stratum"].values()) + row["global_events"]
        assert row["global_events"] == int(code == _TERMINAL)
        if code in scan._CODES:
            assert row["stage"] == "phase1_structural"
        elif code == _TERMINAL:
            assert row["total"] == 1 and row["stage"] == "global_halt"
        elif code == "EXC_CROSS_STRATUM_COMPONENT":
            assert row["total"] == 4669 and row["stage"] == "structural_superset_only"
        else:
            assert row["total"] == 0 and row["stage"] == "not_run"
    for s in sampler.STRATA:
        screened = sum(codes[k]["per_stratum"][s] for k in scan._CODES)
        focals = census["structural_focals_by_stratum"][s]
        assert (screened + focals
                == census["clean_by_stratum"][s] + census["excluded_34_by_stratum"][s])
        assert graph["post_drop"][s]["focals"] + graph["cross_stratum_drops_by_stratum"][s] == focals


def test_frozen_s4_proof_and_carrier_coverage(log):
    cert = log["monotone_infeasibility_certificate"]
    stats = cert["per_stratum_regime2_structural_summary"]
    assert [r["transitive_b_free_pairs"] for r in stats.values()] == [45, 67, 10, 6, 22, 50, 35, 29]
    assert [r["distinct_module_sets"] for r in stats.values()] == [13, 7, 3, 1, 7, 14, 16, 16]
    assert cert["distinct_module_sets"] == 77
    assert [s for s in stats if not stats[s]["two_module_disjoint_pairs"]] == ["S4"]
    proof = cert["proof_1_s4_regime2_monotone"]
    assert proof["remaining_modules"] == ["Mathlib.Order.LiminfLimsup"]
    assert proof["footprint_disjoint_slot_upper_bound"] == 1 < len(proof["required_slots"])
    assert proof["raw_pairs"] == 14 and proof["incomparable_pairs"] == 7
    assert proof["transitive_b_free_pairs"] == 6
    assert proof["independent_kernel_recount"]["matching_focal_client_sets"] == 394
    assert proof["boolean_generators"]["transitive_b_free_a_clients"] == [_BG + "mono"]
    lean = proof["lean_kernel_audit"]
    assert lean["maxHeartbeats"] == lean["synthInstance.maxHeartbeats"] == 0
    assert lean["sandbox"] == "bwrap" and lean["direct_client_to_target"] is False
    assert lean["dependency_path"] == [_BG + suffix for suffix in (
        "sSup_le_sSup_iff_of_atoms", "mem_of_isAtom_of_le_sSup_atoms", "atomistic")]
    assert len(lean["declarations"]) == 9
    assert lean["carriers"] == ["Nat", "Int", "Rat", "Real", "Bool"]
    for name, row in lean["declarations"].items():
        cut, full = row["minimal_cut"], row["full_mathlib"]
        assert cut["tuples_checked"] == full["tuples_checked"] == 5**row["arity"]
        assert cut["tuples_with_available_carriers"] == 3**row["arity"]
        assert cut["unavailable_carriers"] == ["Rat", "Real"]
        assert cut["successful_tuples"] == [] and cut["first_success"] is None
        if name.startswith(_BG):
            expected = [["Bool"]] if name == _BG + "isAtom" else []
        else:
            index = 0 if name == "Filter.limsup_le_limsup" else 1
            expected = [list(t) for t in product(lean["carriers"], repeat=2) if t[index] != "Rat"]
        assert full["successful_tuples"] == expected and full["unavailable_carriers"] == []
        assert full["first_success"] == next(iter(expected), None)


def test_kernel_timeout_cannot_count_as_failed_synthesis(log, monkeypatch):
    proof = log["monotone_infeasibility_certificate"]["proof_1_s4_regime2_monotone"]
    lean = proof["lean_kernel_audit"]
    declarations = {name: r["M_src"] for name, r in lean["declarations"].items()}
    monkeypatch.setattr(kernel, "_sandbox", lambda *a, **k: kernel._Result(0, "", "", True))
    with pytest.raises(RuntimeError, match="timed out"):
        halt.audit_s4_lean(kernel.LEAN_ENV, declarations, lean["direct_imports"])


def test_bwrap_replay_and_byte_identical_generation(log, tmp_path):
    # Exercise real private input without copying it or emitting any intermediate data.
    out = tmp_path / "log.json"
    rebuilt = halt.verify_and_build_gate_b_halt(exclusion_log_out=out)
    assert rebuilt == log and out.read_bytes() == _LOG.read_bytes()
    assert list(tmp_path.iterdir()) == [out]


def test_gate_a_and_all_existing_files_unchanged():
    gate_a = "6b8e27b32e7232e0b10186c9b1f3306c826457b1"
    for flags in ([gate_a], ["--cached", gate_a], []):
        assert subprocess.check_output(
            ["git", "diff", "--name-only", "--diff-filter=a", *flags], cwd=_ROOT.parent) == b""
    assert not (_LOG.parent / "M14_M3_CANDIDATE_FRAME.json").exists()
