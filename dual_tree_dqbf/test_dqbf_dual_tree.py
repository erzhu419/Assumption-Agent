"""Mathematical regressions and matched-arm smoke tests on unsealed inputs."""
import json

import pytest

from .dqbf import (
    DATA, DEV_DIR, SOURCE_DIR, InvalidCertificateError, audit_splits,
    guard_unsealed, observation, parse_dqdimacs, solve_with_pedant,
    verify_complete_policy, verify_grounded_unsat, verify_tseitin_circuit,
)
from .obstructions import (
    CliffAntiTreeDQBF, RowGrounder, RowTransitionStep, check_small_obstruction,
    check_xor, extract_pattern, propose_coupled_row, role_bindings,
)


def _write_formula(path, universals, deps, clauses):
    """Encode a CNF matrix as OR gates feeding one asserted AND gate."""
    fresh = max((*universals, *deps))
    gates, matrix = [], []
    for clause in clauses:
        fresh += 1
        gates.append(fresh)
        matrix += [[fresh, -lit] for lit in clause]
        matrix.append([-fresh, *clause])
    out = fresh + 1
    matrix += [[-out, gate] for gate in gates]
    matrix.extend(([out, *(-gate for gate in gates)], [out]))

    def line(values):
        return " ".join(map(str, (*values, 0)))

    lines = [f"p cnf {out} {len(matrix)}", "a " + line(universals)]
    lines += ["d " + line((v, *dep)) for v, dep in deps.items()]
    lines += ["e " + line((*gates, out)), *(line(c) for c in matrix)]
    path.write_text("\n".join(lines) + "\n")
    return parse_dqdimacs(path)


def cycle(tmp_path, size, *, distractor=False):
    n = size // 2
    width = (n-1).bit_length()
    left = tuple(range(1, width+1))
    right = tuple(range(width+1, 2*width+1))
    mode = 2*width+1
    extra = mode+1
    a = mode+1+int(distractor)
    b = a+1
    universals = left + right

    def bits(i):
        return tuple((i >> k) & 1 for k in range(width))

    rows, clauses = [], []
    for j in range(n):
        for i in (j, (j+1) % n):
            row = bits(i) + bits(j)
            rows.append(row)
            mismatch = [-v if bit else v for v, bit in zip(universals, row)]
            eq = [[-a, b], [a, -b]]
            # On the closing edge, mode=0 inverts the required equality.
            if (i, j) == (0, n-1):
                eq = [[-mode, *c] for c in eq] + [[mode, a, b], [mode, -a, -b]]
            clauses += [mismatch + c for c in eq]
    deps = {mode: (), a: left, b: right}
    winner = {mode: True, a: False, b: False}
    if distractor:
        # A second restricted output shares the left signature but applies on
        # a noncycle row. Matching its type alone yields a poor embedding.
        deps[extra] = left
        winner[extra] = False
        clauses.append([*universals[:width], *(-u for u in right), -extra])
    inst = _write_formula(tmp_path / f"cycle_{size}.dqdimacs", universals, deps, clauses)
    return inst, tuple(rows), (mode, ()), winner


@pytest.mark.parametrize("size", [6, 10])
def test_parity_cycle_width_and_offline_proof(tmp_path, size):
    inst, rows, pivot, winner = cycle(tmp_path, size)
    bad = {pivot: 0}
    assert inst.tseitin_verified
    assert verify_complete_policy(inst, winner, {pivot: 1})
    assert verify_grounded_unsat(inst, rows, bad)
    with RowGrounder(inst, bad) as g:
        for row in rows:
            g.add_row(row)
        core_rows, core_guard = g.minimize_unsat_core()
    assert set(core_rows) == set(rows)
    assert core_guard == bad
    for excluded in rows:
        with RowGrounder(inst, bad) as g:
            for row in rows:
                if row != excluded:
                    g.add_row(row)
            assert not g.is_unsat()
    # A proper subset omits at least one cycle edge. The independent symbolic
    # audit also quantifies over all universal valuations, including non-edges.
    result = check_small_obstruction(inst, bad, max_k=4, time_cap_s=20)
    assert (result["status"], result["proved_through"]) == ("PROVEN_NO_SMALL", 4)
    assert check_xor(inst, rows, bad)
    assert not check_xor(inst, rows[:-1], bad)
    assert check_small_obstruction(inst, bad, time_cap_s=0)["status"] == "UNKNOWN"


def test_mult2_width_one():
    inst = parse_dqdimacs(DATA / "pedant_py" / "bloem_mult2.dqdimacs")
    assert inst.outputs == (9, 10)
    # Four explicitly full-dependency controls are free before assertion of out.
    assert not verify_tseitin_circuit(inst)
    assert not inst.tseitin_verified
    with RowGrounder(inst) as g:
        g.add_row((0,) * len(inst.univ))
        forced = g.forced_cells()
    assert (9, ()) in forced
    bad = {(9, ()): 1 - forced[9, ()]}
    result = check_small_obstruction(inst, bad, max_k=1, time_cap_s=5)
    assert (result["status"], result["k"]) == ("FOUND_SMALL", 1)
    assert verify_grounded_unsat(inst, result["witness_rows"], bad)


@pytest.mark.parametrize("path", [SOURCE_DIR / "R_3_3_5_sat.dqdimacs",
                                  DEV_DIR / "bloem_cnt6n.dqdimacs"])
def test_public_tseitin_and_native_witness(path):
    inst = parse_dqdimacs(path)
    assert verify_tseitin_circuit(inst) and inst.tseitin_verified
    audit = solve_with_pedant(inst, timeout_s=8, with_policy=True)
    assert (audit["status"], audit["rc"], audit["policy_verified"]) == ("SAT", 10, True)
    assert verify_complete_policy(inst, audit["decision_trees"])


def test_replay_rejects_malformed_and_wrong_certificates(tmp_path):
    inst, rows, pivot, winner = cycle(tmp_path, 6)
    bad = {pivot: 0}
    for wrong_rows, wrong_guard in (
        (rows[:-1], bad), (rows, {pivot: 1}), ([rows[0][:-1], *rows[1:]], bad),
        (rows, {(pivot[0], (0,)): 0}), (rows, {(inst.univ[0], ()): 1}),
        (rows, {pivot: 4}),
    ):
        with pytest.raises(InvalidCertificateError):
            verify_grounded_unsat(inst, wrong_rows, wrong_guard)
    a, b = inst.outputs[1:]
    for wrong_trees, guard in (
        (winner, bad), ({**winner, pivot[0]: False}, bad), ({a: False}, {}),
        ({**winner, a: (inst.dep_tuples[b][0], False, False)}, {}),
        ({**winner, pivot[0]: (inst.univ[0], True, True)}, {}),
    ):
        with pytest.raises(InvalidCertificateError):
            verify_complete_policy(inst, wrong_trees, guard)
    # This circuit has unique extensions where defined, but no extension if x=y=0.
    path = tmp_path / "partial.dqdimacs"
    path.write_text("p cnf 3 4\na 1 0\nd 2 0\ne 3 0\n-3 1 0\n3 -1 0\n1 2 0\n3 0\n")
    partial = parse_dqdimacs(path)
    assert not partial.tseitin_verified
    with pytest.raises(InvalidCertificateError):
        verify_complete_policy(partial, {2: True})


def test_firewall_and_payload_manifest(tmp_path):
    audit = audit_splits(tmp_path)
    assert json.loads((tmp_path / "split_audit.json").read_text()) == audit
    assert (audit["payload_overlap"], audit["sealed_files"], audit["normalized_overlap"]) == (0,0,0)
    assert len(audit["source"]) == 48
    assert len(audit["dev"]) == 17
    names = [r["filename"] for r in audit["dev"]]
    assert len(set(names) & {"bloem_bs16n.dqdimacs", "bloem_bs16y.dqdimacs"}) == 1
    assert audit["dev_aliases"][0]["payload_sha256"].startswith("7c897048955076e7")
    assert len(audit["selected_before_dedup"]["bs"]) == 3
    assert sum(r["stratum"] == "bs" for r in audit["dev"]) == 2
    assert {r["stratum"] for r in audit["dev"]} == {"amba","bs","cnt","genbuf","mv","stay"}
    for record in audit["dev"]:
        assert record["n_univ"] and record["n_outputs"] and record["n_incomp_pairs"]
        assert len(record["payload_sha256"]) == 64 and record["anon_id"] == record["payload_sha256"][:16]
    inst = parse_dqdimacs(audit["source"][0]["path"])
    assert not set(vars(inst)) & {"name", "path", "filename", "status", "comments", "stratum"}
    assert audit["source"][0]["filename"] not in repr(inst)
    anonymous = inst.online_view()
    assert "payload_sha256" not in vars(anonymous) and inst.payload_sha256 not in repr(anonymous)
    assert anonymous.anon_id == inst.anon_id and anonymous.online_view() is anonymous
    for label in ("succ_graph/x", "SUCCINCT_DIR", "masked/CLIQUE", "hamiltonian", "coloring"):
        with pytest.raises(RuntimeError, match="^SEALED_TARGET_VIOLATION$"):
            guard_unsealed(label)
        # These are fictional paths in a temporary directory.
        with pytest.raises(RuntimeError, match="^SEALED_TARGET_VIOLATION$"):
            parse_dqdimacs(tmp_path / label)


def test_relaxation_and_binary_resolution(tmp_path):
    inst, rows, mode, _ = cycle(tmp_path, 6)
    pivot = (inst.outputs[1], observation(inst, inst.outputs[1], rows[0]))
    dag = CliffAntiTreeDQBF(inst)
    premises = []
    for bit in (0,1):
        node = dag.record(rows, {mode: 0, pivot: bit}, provenance="fixture")
        assert verify_grounded_unsat(inst, node.rows, node.commitments)
        premises.append(node)
    parent = dag.resolve(*premises, pivot, {mode: 0})
    assert parent.parent_links == tuple(n.node_id for n in premises)
    assert parent.depth > premises[0].depth and parent.commitments == {mode: 0}
    assert verify_grounded_unsat(inst, parent.rows, parent.commitments)
    assert any(e["kind"] == "guard_relaxation" for e in dag.edges)
    assert dag.edges[-1]["kind"] == "binary_resolution"
    with pytest.raises(InvalidCertificateError):
        dag.resolve(premises[0], premises[0], pivot, {mode: 0})


def test_resolution_eliminates_an_essential_pivot(tmp_path):
    # Each one-row proof needs its own value of the constant output. Only the
    # union of their rows refutes the parent with no policy commitments.
    inst = _write_formula(tmp_path / "opposite.dqdimacs", (1,), {2: ()},
                          [[1, 2], [-1, -2]])
    pivot = (2, ())
    dag = CliffAntiTreeDQBF(inst)
    children = [dag.record([(bit,)], {pivot: bit}) for bit in (0, 1)]
    for bit, child in enumerate(children):
        assert child.width == 1 and child.commitments == {pivot: bit}
        with pytest.raises(InvalidCertificateError):
            verify_grounded_unsat(inst, child.rows, {})
    parent = dag.resolve(*children, pivot)
    assert (parent.width, parent.depth, parent.commitments) == (2, 1, {})
    assert parent.parent_links == (0, 1) and verify_grounded_unsat(inst, parent.rows, {})


def test_pattern_proposal_and_forced_cells(tmp_path):
    inst, rows, pivot, _ = cycle(tmp_path, 6)
    a, b = inst.outputs[1:]
    anchor = rows[0]
    keep_obs = observation(inst, a, anchor)
    seen = observation(inst, b, anchor)
    pattern = extract_pattern(inst, rows, {pivot: 0})
    assert pattern.n_roles == 2 and 0 < len(pattern.steps) <= 10
    assert (a,b) in role_bindings(inst, pattern)
    assert pattern == type(pattern).from_dict(pattern.to_dict())
    guard = {pivot: 0, (a, keep_obs): 1}
    with RowGrounder(inst, guard) as g:
        g.add_row(anchor)
        forced = g.forced_cells()
        assert forced[b, seen] == 1
        assert not g.is_cell_two_way(b, seen)
        new = propose_coupled_row(inst, g, (a,b), RowTransitionStep(0,0,1), anchor,
                                  {b: [seen]}, forced)
        assert new in rows and new != anchor
        assert observation(inst, a, new) == keep_obs and observation(inst, b, new) != seen
        g.add_row(new)
        assert (b, observation(inst, b, new)) in g.forced_cells()


@pytest.mark.parametrize("corpus", ["cycle", "ramsey"])
def test_seven_arms_on_identical_live_snapshot(tmp_path, corpus):
    from .dual_tree import ARMS, FULL, STATIC, Snapshot, collect_dev_snapshots, freeze_guard, run_arm
    inst, rows, pivot, _ = cycle(tmp_path, 6)
    bank = {"patterns": [extract_pattern(inst, rows, {pivot: 0}).to_dict()],
            "positives": [{"dep_arity": 2, "relative_index": 0, "low": False, "high": True}]}
    if corpus == "ramsey":
        inst = parse_dqdimacs(SOURCE_DIR / "R_3_3_5_sat.dqdimacs")
        snapshots, _ = collect_dev_snapshots(inst, max_decisions=1, timeout_s=4)
        assert len(snapshots) == 1
        cap = 16
    else:
        a = inst.outputs[1]
        known = (rows[4], rows[5])
        guard = {(a, observation(inst, a, known[0])): 1}
        snapshots = [Snapshot(known, freeze_guard(guard), pivot)]
        cap = 256
    frozen = json.dumps([s.to_dict() for s in snapshots])
    runs = {}
    for arm in ARMS:
        runs[arm] = run_arm(inst, snapshots, arm, bank, cpu_s=1.5,
                            max_acquisitions=cap, fixed_replay=runs.get(STATIC) if arm == FULL else None)
        result = runs[arm]
        assert 0 <= result["paid"] <= cap <= 256
        assert result["paid"] == sum(result["paid_by_kind"].values())
        assert result["invalid_certs"] == 0 and result["anon_id"] == inst.anon_id
        assert result["cache_hits"] >= 0
        assert json.dumps([s.to_dict() for s in snapshots]) == frozen
        for veto in result["vetoes"]:
            guard = {(v, tuple(obs)): bit for v, obs, bit in veto["guard"]}
            assert verify_grounded_unsat(inst, veto["rows"], guard)
    assert len(runs) == 7


def test_acquisition_cap_and_cache_are_separate(tmp_path):
    from .dual_tree import BASELINE, Snapshot, run_arm
    inst, rows, pivot, _ = cycle(tmp_path, 6)
    snap = Snapshot((rows[0],), (), pivot)
    first = run_arm(inst, [snap], BASELINE, {}, cpu_s=2, max_acquisitions=256)
    # A repeated snapshot explicitly exercises the lazy cache across forks.
    # Receipts from this artificial duplicate have no scientific credit.
    repeated = run_arm(inst, [snap, snap], BASELINE, {}, cpu_s=2, max_acquisitions=256)
    assert first["paid"] == repeated["paid"] > 1
    assert repeated["cache_hits"] > first["cache_hits"]
    capped = run_arm(inst, [snap, snap], BASELINE, {}, cpu_s=2, max_acquisitions=1)
    assert capped["paid"] == 1 and capped["stop"] == "ACQUISITION_LIMIT"
    assert capped["invalid_certs"] == 0

def test_adaptive_feedback_against_observed_static_replay(tmp_path):
    from .dual_tree import FULL, STATIC, Snapshot, freeze_guard, run_arm
    donor, rows, pivot, _ = cycle(tmp_path, 6)
    assert verify_grounded_unsat(donor, rows, {pivot: 0})
    pattern = extract_pattern(donor, rows, {pivot: 0})
    bank = {"patterns": [pattern.to_dict()], "positives": []}
    target, rows, pivot, winner = cycle(tmp_path, 6, distractor=True)
    row = rows[1]
    a = target.outputs[-2]
    guard = {(a, observation(target, a, row)): 0}
    snapshots = [Snapshot((row,), freeze_guard(guard), pivot)]
    with RowGrounder(target, guard) as g:
        g.add_row(row)
        assert g.is_cell_two_way(*pivot)
    fixed = run_arm(target, snapshots, STATIC, bank, 2, 256)
    full = run_arm(target, snapshots, FULL, bank, 2, 256, fixed_replay=fixed)
    assert full["invalid_certs"] == fixed["invalid_certs"] == 0
    veto, = full["vetoes"]
    assert veto["pattern_ids"] == [pattern.pattern_id]
    assert verify_grounded_unsat(target, veto["rows"], {pivot: 0})
    assert verify_complete_policy(target, winner, {**guard, pivot: 1})
    changes = [e for e in full["events"] if e["kind"] == "coupled" and e["changed"]]
    assert len(changes) == full["tplus_to_tminus_changes"] > 0
    assert all(e["paid"] and e["query"] != e["fixed_query"] for e in changes)
    assert any(e["novel"] and e["row"] in veto["rows"] for e in changes)
    assert veto["forward_changes"] and veto["reverse_changes"]
    assert full["tminus_to_tplus_changes"] == 1
    assert veto["fixed_positive"] in fixed["events"]
    assert veto["fixed_positive"]["bit"] == veto["bit"] == 0
    assert veto["next_positive"]["bit"] == 1


def test_stage2_and_stage3_offline_replay(tmp_path):
    import time
    from .evaluation import ARMS, BASE, FULL, audit_decisions
    from .run_dqbf_killscreen import _comparison, _snapshot_job, parse_args
    from .dual_tree import Snapshot

    inst, rows, pivot, _ = cycle(tmp_path, 6)
    pattern = extract_pattern(inst, rows, {pivot: 0})
    record = dict(anon_id=inst.anon_id, payload_sha256=inst.payload_sha256,
                  path=str(tmp_path / "cycle_6.dqdimacs"))
    args = parse_args(["--max-decisions-per-formula", "1", "--arm-cpu-s", "1.5",
                       "--small-audit-cpu-s", "2", "--output-dir", str(tmp_path / "results")])
    deadline = time.monotonic()+30
    reservoir = _snapshot_job((record, args, deadline))
    assert reservoir["eligible"] == 1
    assert reservoir["usage"]["status"] == "OK"
    snapshots = [Snapshot.from_dict(s) for s in reservoir["snapshots"]]
    assert snapshots[0].pivot_cell == pivot
    sibling = reservoir["offline_audits"][0]["branches"]["1"]
    assert sibling["verified"] and verify_complete_policy(inst, sibling["trees"], {pivot: 1})
    bank = {"patterns": [pattern.to_dict()], "positives": []}
    result = _comparison(record, reservoir, bank, args, deadline)
    assert list(result["runs"]) == list(ARMS)
    assert result["native_whole"]["status"] == "SAT"
    assert [r["status"] for r in result["native_guards"]] == ["UNSAT", "SAT"]
    assert result["audit_invalid"] == 0
    assert result["audited_decisions"]
    full = [e for e in result["audited_decisions"] if e["arm"] == FULL]
    assert len(full) == 1 and full[0]["width"] == 6
    assert not full[0]["strict"]
    assert full[0]["small_audit"]["result"]["status"] == "PROVEN_NO_SMALL"

    # Replay the same certified boundary under an explicitly censored reference.
    runs = dict(result["runs"])
    runs[BASE] = {**runs[BASE], "vetoes": []}
    def reasons(seconds):
        decisions, invalid = audit_decisions(inst, snapshots, reservoir["offline_audits"], runs,
                                            result["native_guards"], {pattern.pattern_id}, seconds)
        assert invalid == 0
        return [(d["reason"], d["strict"]) for d in decisions if d["arm"] == FULL]

    assert reasons(0) == [("UNKNOWN", False)]
    assert reasons(2) == [("CENSORED_REFERENCE", False)]


def test_strict_pass_requires_formal_scope_and_distinct_parents():
    from .evaluation import ARMS, FULL, score
    bank = {"mining_cpu_s": 120, "per_source": [{"invalid_certs": 0}]}
    records = []
    for i in range(4):
        events = [dict(arm=FULL, parent=j, bit=j, strict=True, reason="QUALIFIED",
                       forward_changes=1, reverse_changes=1, pattern_ids=[f"p{j}"], cpu_s=j+1)
                  for j in range(2)]
        records.append({"anon_id": str(i), "audit_invalid": 0,
                        "audited_decisions": [*events, events[0].copy()],
                        "runs": {a: {"cpu_s": 3, "invalid_certs": 0, "whole_decision": "SAT"}
                                 for a in ARMS},
                        "native_whole": {"status": "SAT" if i < 2 else "TIMEOUT"}})
    scores = score(records, bank, True, 60, True, True)
    assert scores["passed"] and scores["end_to_end_eligible"]
    assert scores["arms"][FULL]["strict"] == 8
    assert scores["arms"][FULL]["common_cpu_s"] == 4
    assert scores["cold_break_even_formulas"] == 3
    partial = score(records, bank, False, 60, True, True)
    assert not partial["passed"] and not partial["end_to_end_eligible"]
    assert not partial["checks"]["formal_gate_eligible"]
    records[-1]["audit_invalid"] = 1
    assert not score(records, bank, True, 60, True, True)["passed"]


def test_cli_stop_and_resume_before_development(tmp_path):
    from .run_dqbf_killscreen import main

    out = tmp_path / "run"
    options = ["--max-sources", "1", "--max-dev-formulas", "1", "--donor-time-s", "0.02",
               "--arm-cpu-s", "0.1", "--small-audit-cpu-s", "0.1", "--output-dir", str(out)]
    main(["--stage", "all", *options])
    initial = json.loads((out / "summary.json").read_text())
    assert initial["stages_run"] == [1] and initial["stop"] == "STAGE1_GATE_FAILED"
    assert initial["dev_processed"] == initial["matched_formula_arms"] == 0
    assert not initial["passed"] and not initial["formal_gate_eligible"]
    assert not (out / "stage2.json").exists()
    main(["--stage", "2", *options])
    resumed = json.loads((out / "summary.json").read_text())
    assert resumed["stages_run"] == [] and resumed["stop"] == initial["stop"]
    stage = json.loads((out / "stage1.json").read_text())
    stage["result"]["stage1_passed"] = True
    (out / "stage1.json").write_text(json.dumps(stage))
    with pytest.raises(ValueError, match="altered"):
        main(["--stage", "2", *options])
