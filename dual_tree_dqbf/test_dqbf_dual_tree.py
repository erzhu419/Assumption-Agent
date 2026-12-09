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


@pytest.mark.parametrize("expires_in_decoder", [True, False])
def test_native_replay_deadline_discards_sat_witness(tmp_path, monkeypatch, expires_in_decoder):
    from types import SimpleNamespace
    from . import dqbf, runtime

    inst, _, _, winner = cycle(tmp_path, 6)
    clock = [0.]
    replays = []

    def decode(*args):
        if expires_in_decoder:
            clock[0] = 11.
        return winner

    def verify(*args):
        replays.append(True)
        clock[0] = 11.
        return True

    monkeypatch.setattr(dqbf.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(dqbf.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=10))
    monkeypatch.setattr(dqbf, "_pedant_trees", decode)
    monkeypatch.setattr(dqbf, "verify_complete_policy", verify)
    monkeypatch.setattr(runtime, "bounded_call", lambda f, args, kw, *caps: (f(*args, **kw), {"status": "OK"}))
    result = solve_with_pedant(inst, timeout_s=10., with_policy=True)
    assert bool(replays) is not expires_in_decoder
    assert result["status"] == result["witness_status"] == "TIMEOUT"
    assert result["policy_verified"] is False and "decision_trees" not in result


def _probe_spawn():
    import inspect
    import multiprocessing
    return (multiprocessing.get_start_method(),
            any("offline_audits_canary" in f.frame.f_locals for f in inspect.stack()))


def test_worker_does_not_inherit_caller_state():
    from .runtime import bounded_call
    offline_audits_canary = "caller-only"
    value, usage = bounded_call(_probe_spawn, (), {}, 3.)
    assert offline_audits_canary and usage["status"] == "OK"
    assert value == ("spawn", False)


@pytest.mark.parametrize("root_status,parents,seconds", [("SAT", 6, 10.), ("TIMEOUT", 4, 5.)])
def test_source_free_trace_precedes_all_native_audits(monkeypatch, root_status, parents, seconds):
    import time
    from . import run_dqbf_killscreen as runner
    from .dual_tree import collect_dev_snapshots

    path = SOURCE_DIR / "R_3_3_5_sat.dqdimacs"
    inst = parse_dqdimacs(path)
    record = {"path": str(path), "payload_sha256": inst.payload_sha256}
    frozen = [s.to_dict() for s in collect_dev_snapshots(inst, 6)]
    assert len(frozen) == 6
    calls, saved = [], []

    def root(_inst, guard, timeout_s):
        assert not calls and saved == frozen and guard == {} and timeout_s == 10.
        calls.append("root")
        return {"status": root_status}

    def sibling(_inst, guard, timeout_s):
        assert calls[0] == "root" and saved == frozen and timeout_s == seconds
        calls.append(guard)
        return {"status": "TIMEOUT", "verified": False}

    def save(result):
        saved[:] = result["snapshots"]

    monkeypatch.setattr(runner, "solve_with_pedant", root)
    monkeypatch.setattr(runner, "sibling_audit", sibling)
    result = runner._snapshot_reservoir(record, 6, time.monotonic() + 600, checkpoint=save)
    assert result["snapshots"] == frozen and result["eligible"] == 0
    assert result["root_pedant_timeout"] == (root_status == "TIMEOUT")
    assert len(result["offline_audits"]) == parents and len(calls) == 1 + 2 * parents


def test_source_free_descent_uses_the_model_and_backtracks(monkeypatch):
    from . import dual_tree
    trace = []
    choose = dual_tree.first_two_way

    class TracedGrounder(RowGrounder):
        pivot = None

        def __init__(self, inst, commitments):
            super().__init__(inst, commitments)
            trace.append(("enter", dict(commitments)))

        def model_cells(self):
            cells = super().model_cells()
            if self.pivot is not None:
                trace.append(("pivot", self.pivot, cells[self.pivot]))
            return cells

    def pivot(inst, ground, row):
        ground.pivot = choose(inst, ground, row)
        return ground.pivot

    monkeypatch.setattr(dual_tree, "RowGrounder", TracedGrounder)
    monkeypatch.setattr(dual_tree, "first_two_way", pivot)
    snapshots = dual_tree.collect_dev_snapshots(parse_dqdimacs(SOURCE_DIR / "R_3_3_5_sat.dqdimacs"), 32)
    assert len(snapshots) == 32
    expected, alternatives, backtracks = {}, [], 0
    for event in trace:
        if event[0] == "pivot":
            _, cell, bit = event
            alternatives.append({**guard, cell: 1-bit})
            expected = {**guard, cell: bit}
        else:
            guard = event[1]
            if expected is None:
                expected = alternatives.pop()
                backtracks += 1
            assert guard == expected
            expected = None
    assert backtracks > 0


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
    assert audit["payload_overlap"] == audit["normalized_overlap"] == 0
    assert "sealed_files" not in audit
    assert audit["sealed_firewall_mode"] == "path_and_name_guard_unopened"
    assert len(audit["source"]) == 48
    assert len(audit["dev"]) == 17
    names = [r["filename"] for r in audit["dev"]]
    assert len(set(names) & {"bloem_bs16n.dqdimacs", "bloem_bs16y.dqdimacs"}) == 1
    assert audit["dev_aliases"][0]["payload_sha256"].startswith("7c897048955076e7")
    assert len(audit["selected_before_dedup"]["bs"]) == 3
    assert sum(r["stratum"] == "bs" for r in audit["dev"]) == 2
    assert {r["stratum"] for r in audit["dev"]} == {"amba","bs","cnt","genbuf","mv","stay"}
    from pathlib import Path
    from .run_dqbf_killscreen import DEFAULTS, _matches_registered_split
    pin = json.loads(Path(__file__).with_name("split_audit.json").read_text())
    assert DEFAULTS["max_dev_formulas"] == 17 and _matches_registered_split(audit, pin)
    assert not _matches_registered_split({**audit, "source": audit["source"][:-1]}, pin)
    assert not _matches_registered_split({**audit, "dev": audit["dev"][:-1]}, pin)
    changed = [{**audit["dev"][0], "payload_sha256": "0" * 64}, *audit["dev"][1:]]
    assert not _matches_registered_split({**audit, "dev": changed}, pin)
    for record in audit["dev"]:
        assert record["n_univ"] and record["n_outputs"] and record["n_incomp_pairs"]
        assert len(record["payload_sha256"]) == 64 and record["anon_id"] == record["payload_sha256"][:16]
    inst = parse_dqdimacs(audit["source"][0]["path"])
    assert not set(vars(inst)) & {"name", "path", "filename", "status", "comments", "stratum"}
    assert audit["source"][0]["filename"] not in repr(inst)
    anonymous = inst.online_view()
    assert "payload_sha256" not in vars(anonymous) and inst.payload_sha256 not in repr(anonymous)
    assert anonymous.anon_id == inst.anon_id and anonymous.online_view() is anonymous
    for label in ("SuccGraphDQBF/x", "SuCc_GrApH/x", "SUCCINCT_DIR", "masked/CLIQUE",
                  "hAmIlToNian", "CoLoRiNg"):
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


def test_donor_identity_uses_only_proof_active_executable_roles(tmp_path):
    from .obstructions import _proof_observations, extract_patterns

    # The first two rows force a shared a to take opposite values. The third
    # activates the first equality. In the second source this also needs a
    # commitment to a third b observation, unused by the row transition.
    mode, a, b, absent_left, absent_right = range(4, 9)
    deps = {mode: (), a: (1,), b: (2, 3), absent_left: (1, 2), absent_right: (3,)}
    rows = ((0, 0, 0), (0, 1, 0), (0, 0, 1))
    guard = {(b, (0, 0)): 0, (b, (1, 0)): 1}
    motifs = []
    for extra_commitment in (False, True):
        last = [1, 2, -3, -mode]
        if extra_commitment:
            guard[b, (0, 1)] = 0
            last.append(b)
        clauses = [[1, 2, 3, mode, -a, b], [1, 2, 3, mode, a, -b],
                   [1, -2, 3, -a, b], [1, -2, 3, a, -b], last]
        inst = _write_formula(tmp_path / f"motif{extra_commitment}.dqdimacs", (1, 2, 3),
                              deps, clauses)
        with RowGrounder(inst, guard) as ground:
            for row in rows:
                ground.add_row(row)
            core_rows, core_guard = ground.minimize_unsat_core()
        assert set(core_rows) == set(rows) and core_guard == guard
        assert set(_proof_observations(inst, core_rows, core_guard)) == {mode, a, b}
        motif, = extract_patterns(inst, core_rows, core_guard)
        assert motif.n_roles == 2
        motifs.append(motif)

    first, second = motifs
    assert first.steps == second.steps
    assert first.committed_role_counts != second.committed_role_counts
    assert len({first.pattern_id, second.pattern_id}) == 1


def test_coupled_row_always_excludes_anchor_diff_observation(tmp_path):
    from itertools import product

    # Flipping diff can affect the matrix only when its observation is zero.
    # Sixteen newer, distinct observations displace zero from recent history.
    keep, diff = 7, 8
    deps = {keep: (1,), diff: (2, 3, 4, 5, 6)}
    inst = _write_formula(tmp_path / "diff.dqdimacs", tuple(range(1, 7)), deps,
                          [[2, 3, 4, 5, 6, diff]])
    observations = list(product((0, 1), repeat=5))[:17]
    with RowGrounder(inst) as ground:
        anchor = (0, *observations[0])
        ground.add_row(anchor)
        step = RowTransitionStep(0, 0, 1)
        assert propose_coupled_row(inst, ground, (keep, diff), step, anchor,
                                   {diff: observations}, {}) is None
        other_anchor = (0, *observations[1])
        assert propose_coupled_row(inst, ground, (keep, diff), step, other_anchor,
                                   {diff: observations[1:]}, {}) == anchor


@pytest.mark.parametrize("corpus", ["cycle", "ramsey"])
def test_seven_arms_on_identical_live_snapshot(tmp_path, corpus):
    from .dual_tree import ARMS, Snapshot, collect_dev_snapshots, freeze_guard, run_arm
    inst, rows, pivot, _ = cycle(tmp_path, 6)
    bank = {"patterns": [extract_pattern(inst, rows, {pivot: 0}).to_dict()],
            "positives": [{"dep_arity": 2, "relative_index": 0, "low": False, "high": True}]}
    if corpus == "ramsey":
        inst = parse_dqdimacs(SOURCE_DIR / "R_3_3_5_sat.dqdimacs")
        snapshots = collect_dev_snapshots(inst, max_decisions=1)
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
        runs[arm] = run_arm(inst, snapshots, arm, bank, cpu_s=1.5, max_acquisitions=cap)
        result = runs[arm]
        assert 0 <= result["paid"] <= cap <= 256
        assert result["paid"] == sum(result["paid_by_kind"].values())
        bits = result["parent_exposure"]["0"]["bits"]
        assert result["paid"] == sum(b["paid"] for b in bits.values())
        assert all(0 <= b["cpu_s"] <= result["cpu_s"] for b in bits.values())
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
    bits = capped["parent_exposure"]["0"]["bits"]
    assert bits["0"]["paid"] == 1 and bits["0"]["cap_hit"]
    assert bits["1"]["paid"] == 0 and not bits["1"]["cap_hit"]


def test_subsumption_at_cap_reuses_exact_ancestor(tmp_path, monkeypatch):
    from .dual_tree import BASELINE, Snapshot, run_arm

    # Either fixing of output 2 has a one-row proof. The ancestor found while
    # branching on the unused output 3 needs both rows and no commitments.
    inst = _write_formula(tmp_path / "opposite.dqdimacs", (1,), {2: (), 3: ()},
                          [[1, 2], [-1, -2]])
    snapshots = [Snapshot((), (), (v, ())) for v in (3, 2)]
    minimize = RowGrounder.minimize_unsat_core
    calls = []

    def first_only(ground):
        assert not calls, "a cached ancestor triggered fresh minimization"
        calls.append(ground.commitments)
        return minimize(ground)

    monkeypatch.setattr(RowGrounder, "minimize_unsat_core", first_only)
    run = run_arm(inst, snapshots, BASELINE, {}, cpu_s=2, max_acquisitions=3)
    ancestor, *hits = run["vetoes"]
    assert run["paid"] == ancestor["paid"] == 3 and ancestor["width"] == 2
    assert ancestor["fresh"] and len(calls) == 1
    assert len(hits) == 3 and all(not hit["fresh"] and hit["branch_paid"] == 0 for hit in hits)
    for hit in hits:
        for field in ("node_id", "width", "rows", "guard", "original_guard", "depth", "provenance"):
            assert hit[field] == ancestor[field]


def test_adaptive_feedback_replays_same_paid_query_and_live_positive_choice(tmp_path):
    from .dual_tree import FULL, Snapshot, run_arm
    donor, rows, pivot, _ = cycle(tmp_path, 6)
    assert verify_grounded_unsat(donor, rows, {pivot: 0})
    pattern = extract_pattern(donor, rows, {pivot: 0})
    bank = {"patterns": [pattern.to_dict()], "positives": []}
    target, rows, pivot, winner = cycle(tmp_path, 8)
    row = rows[3]
    snapshots = [Snapshot((row,), (), pivot)]
    with RowGrounder(target) as g:
        g.add_row(row)
        assert g.is_cell_two_way(*pivot)
    full = run_arm(target, snapshots, FULL, bank, 2, 256)
    assert full["invalid_certs"] == 0
    veto, = full["vetoes"]
    assert veto["pattern_ids"] == [pattern.pattern_id]
    assert verify_grounded_unsat(target, veto["rows"], {pivot: 0})
    assert verify_complete_policy(target, winner, {pivot: 1})
    changes = [e for e in full["events"] if e["kind"] == "coupled" and e["changed"]]
    assert len(changes) == full["tplus_to_tminus_changes"] > 0
    assert all(e["paid"] and e["query"] != e["without_feedback_query"] for e in changes)
    assert all(e["novel"] and e["row"] in veto["rows"] and e["proof_node_id"] == veto["node_id"]
               for e in changes)
    for e in changes:
        assert e["at"] == e["feedback_at"] + 1
        assert any(p["kind"] == "positive_choice" and p["paid"] and p["at"] + 1 == e["feedback_at"]
                   and p["row"] == e["feedback_row"] for p in full["events"])
    assert veto["forward_changes"] and veto["reverse_changes"]
    assert full["tminus_to_tplus_changes"] == 1
    assert veto["without_proof_positive"] == veto["bit"] == 0
    assert veto["next_positive"]["bit"] == 1
    capped = run_arm(target, snapshots, FULL, bank, 2, changes[0]["at"])
    assert not capped["vetoes"]
    assert capped["tplus_to_tminus_changes"] == capped["tminus_to_tplus_changes"] == 0


def test_paid_query_replay_searches_past_a_cached_window(tmp_path):
    from collections import Counter
    from .dual_tree import FULL, _Branch, _Embedding, _Ledger, _coupled, _next_request
    inst, rows, _, _ = cycle(tmp_path, 6)
    a, b = inst.outputs[-2:]
    plans = [_Embedding(None, pair, (RowTransitionStep(0, 0, 1, None, hint),))
             for pair in ((a, b), (b, a)) for hint in (0, 1)]
    plans.append(_Embedding(None, (a, b), (RowTransitionStep(0, 0, 1),)))
    with RowGrounder(inst) as g:
        g.add_row(rows[0])
        branch = _Branch(0, g, anchor=rows[0], negative_left=2)
        result = dict(paid=0, cache_hits=0, timing=Counter())
        ledger = _Ledger(1, 2, result, None)

        def choose(scope):
            return _next_request(inst, branch, scope, ledger.memo, True, branch.anchor,
                                 branch.hot, branch.forced, g.rows)

        for plan in plans[:4]:
            ledger.memo[choose([plan])[4]] = None
        assert len(ledger.memo) == 4
        later = choose(plans)
        assert later[0] == 4 and later[4] not in ledger.memo
        ledger.memo[later[4]] = None
        _coupled(inst, branch, plans, ledger, FULL, [], 0)
        assert branch.negative_left == 0 and result["paid"] == 0 and result["cache_hits"] == 1


def test_verified_proof_cannot_flip_an_already_infeasible_positive(tmp_path):
    from .dual_tree import FULL, Snapshot, freeze_guard, run_arm
    donor, rows, pivot, _ = cycle(tmp_path, 6)
    bank = {"patterns": [extract_pattern(donor, rows, {pivot: 0}).to_dict()]}
    target, rows, pivot, _ = cycle(tmp_path, 6, distractor=True)
    row = rows[1]
    a = target.outputs[-2]
    guard = {(a, observation(target, a, row)): 0}
    run = run_arm(target, [Snapshot((row,), freeze_guard(guard), pivot)], FULL, bank, 2)
    veto, = run["vetoes"]
    positive_rows = [e["row"] for e in run["events"] if e["kind"] == "positive_choice"
                     and e["bit"] == 0 and e.get("row") is not None]
    assert verify_grounded_unsat(target, [row, *positive_rows], {**guard, pivot: 0})
    assert veto["reverse_changes"] == run["tminus_to_tplus_changes"] == 0


def test_stage2_and_stage3_offline_replay(tmp_path):
    import time
    from dataclasses import replace
    from unittest.mock import patch
    from . import run_dqbf_killscreen as runner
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
    with patch.object(runner, "bounded_call", wraps=runner.bounded_call) as launch:
        result = _comparison(record, reservoir, bank, args, deadline)
    assert len(launch.call_args_list) == len(ARMS)
    for arm, call in zip(ARMS, launch.call_args_list):
        function, inputs, worker_kwargs, cpu_limit, wall_limit = call.args
        formula, frozen, worker_arm, library, seconds, acquisitions = inputs
        assert function is runner.run_arm and worker_kwargs == {}
        assert formula == replace(inst.online_view(), anon_id="online")
        assert frozen == tuple(snapshots) and worker_arm == arm
        assert library == {
            "patterns": bank["patterns"] if arm in (FULL, runner.STATIC, runner.NEG, runner.SHUFFLE) else [],
            "positives": [],
        }
        assert (seconds, acquisitions) == (args.arm_cpu_s, args.arm_max_acquisitions)
        assert cpu_limit == seconds and wall_limit > 0
        assert call.kwargs == {"checkpoints": True}
        assert result["runs"][arm]["anon_id"] == inst.anon_id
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


@pytest.fixture
def matched_score_input():
    from .evaluation import ARMS, FULL
    bank = {"mining_cpu_s": 120, "per_source": [{"invalid_certs": 0}]}
    records = []
    for i in range(4):
        events = [dict(arm=FULL, parent=j, bit=j, strict=True, reason="QUALIFIED",
                       forward_changes=1, reverse_changes=1, proof_verified=True,
                       pattern_ids=[f"p{j}"], cpu_s=j+1)
                  for j in range(2)]
        records.append({"anon_id": str(i), "audit_invalid": 0,
                        "audited_decisions": [*events, events[0].copy()],
                        "runs": {a: {"cpu_s": 3, "invalid_certs": 0, "whole_decision": "SAT"}
                                 for a in ARMS},
                        "native_whole": {"status": "SAT" if i < 2 else "TIMEOUT",
                                         "policy_verified": i < 2}})
    return records, bank


def test_strict_pass_requires_formal_scope_and_distinct_parents(matched_score_input):
    from .evaluation import FULL, score
    records, bank = matched_score_input
    scores = score(records, bank, True, 60, True, True)
    assert scores["passed"] and scores["end_to_end_eligible"]
    assert scores["mechanism_passed"] and scores["end_to_end_launch_eligible"]
    assert scores["native_coverage_in_window"] and scores["native_whole_coverage"] == .5
    assert scores["arms"][FULL]["strict"] == 8
    assert scores["arms"][FULL]["tplus_to_tminus"] == scores["arms"][FULL]["tminus_to_tplus"] == 8
    assert scores["arms"][FULL]["common_cpu_s"] == 4
    assert scores["cold_break_even_formulas"] == 3
    partial = score(records, bank, False, 60, True, True)
    assert not partial["passed"] and not partial["end_to_end_eligible"]
    assert not partial["checks"]["formal_gate_eligible"]
    records[-1]["audit_invalid"] = 1
    assert not score(records, bank, True, 60, True, True)["passed"]


def test_unknown_receipts_earn_no_feedback(matched_score_input):
    from .evaluation import FULL, score
    records, bank = matched_score_input
    for formula in records:
        for receipt in formula["audited_decisions"]:
            receipt.update(reason="UNKNOWN", strict=False, small_audit={"result": {"status": "UNKNOWN"}})
    scores = score(records, bank, True, 60, True, True)
    assert not scores["passed"] and not scores["checks"]["both_feedback"]
    assert scores["arms"][FULL]["both_feedback_formulas"] == []
    assert scores["arms"][FULL]["tplus_to_tminus"] == scores["arms"][FULL]["tminus_to_tplus"] == 0


@pytest.mark.parametrize("comparator", ["Static_Indexed_Union", "Target_Only_Adaptive"])
def test_whole_instance_offset_fails_non_regression(matched_score_input, comparator):
    from .evaluation import FULL, STATIC, TARGET, score
    records, bank = matched_score_input
    records[0]["runs"][FULL]["whole_decision"] = None
    other = STATIC if comparator == TARGET else TARGET
    records[0]["runs"][other]["whole_decision"] = None
    for arm in (STATIC, TARGET):
        records[1]["runs"][arm]["whole_decision"] = None
    scores = score(records, bank, True, 60, True, True)
    assert len(scores["arms"][FULL]["whole"]) == len(scores["arms"][comparator]["whole"])
    assert scores["lost_whole_formulas"] == 1 and scores["lost_whole_formula_ids"] == ["0"]
    assert not scores["checks"]["whole_instance_non_regression"] and not scores["passed"]


def test_launch_coverage_requires_verified_whole_decisions(matched_score_input):
    from .evaluation import score
    records, bank = matched_score_input
    for formula in records:
        formula["native_whole"] = {"status": "SAT", "policy_verified": False}
    def measure():
        return score(records, bank, True, 60, True, True)

    scores = measure()
    assert scores["native_whole_coverage"] == 0 and scores["mechanism_passed"]
    assert not scores["end_to_end_launch_eligible"]
    records[0]["native_whole"] = {"status": "UNSAT"}
    assert measure()["native_whole_coverage"] == .25 and measure()["end_to_end_launch_eligible"]
    for formula in records:
        formula["native_whole"]["policy_verified"] = True
    scores = measure()
    assert scores["native_whole_coverage"] == 1 and scores["mechanism_passed"]
    assert not scores["native_coverage_in_window"] and not scores["end_to_end_launch_eligible"]


def test_strict_reference_exposure_is_on_the_scored_branch(tmp_path, monkeypatch):
    from . import evaluation
    from .dual_tree import Snapshot, freeze_guard
    from .evaluation import ARMS, BASE, FULL, TARGET
    inst, rows, pivot, winner = cycle(tmp_path, 6)
    snapshot = Snapshot((rows[0],), (), pivot)
    audits = [{"parent": 0, "eligible": True, "branches": {"1": {"verified": True, "trees": winner}}}]
    small = check_small_obstruction(inst, {pivot: 0}, 4, 5, in_process=True)
    assert small["status"] == "PROVEN_NO_SMALL"
    monkeypatch.setattr(evaluation, "bounded_call", lambda *args: (small, {"status": "OK"}))
    veto = dict(parent=0, bit=0, rows=rows, guard=freeze_guard({pivot: 0}), depth=1, paid=2,
                branch_paid=1, cpu_s=10., branch_cpu_s=2., parent_cpu_s=10., fresh=True,
                pattern_ids=["donor"], forward_changes=1, reverse_changes=1)
    runs = {a: {"vetoes": [], "events": [], "parent_exposure": {}} for a in ARMS}
    runs[FULL]["vetoes"] = [veto]
    runs[BASE]["vetoes"] = [{**veto, "paid": 6, "branch_paid": 6}]
    runs[BASE]["events"] = [dict(kind="positive_choice", parent=0, bit=0, paid=True, at=i, row=r)
                            for i, r in enumerate(rows[:5])]
    reached = dict(cpu_s=0.00001, paid=0, cap_hit=False)
    exposure = {"cpu_s": 60., "bits": {"0": reached, "1": dict(cpu_s=50., paid=200, cap_hit=True)}}
    runs[TARGET]["parent_exposure"] = {"0": exposure}
    native = dict(parent=0, bit=0, status="TIMEOUT", cpu_s=59., timeout_s=60., wall_s=60.)
    def decision():
        decisions, invalid = evaluation.audit_decisions(inst, [snapshot], audits, runs,
                                                        [native], {"donor"}, 5.)
        assert invalid == 0
        return next(d for d in decisions if d["arm"] == FULL)

    assert decision()["reason"] == "CENSORED_TARGET_REFERENCE"
    reached.update(cpu_s=2., paid=1)
    assert decision()["strict"] and decision()["native_timed_out_on_branch"]
    reached.update(cpu_s=.5, paid=0, cap_hit=True)
    assert decision()["strict"]
    native.update(timeout_s=5., wall_s=5.)
    assert decision()["reason"] == "CENSORED_NATIVE_REFERENCE"
    native.update(status="UNSAT", cpu_s=2.)
    assert decision()["reason"] == "NATIVE_CLOSED_EARLIER"
    native.update(cpu_s=2.5)
    assert decision()["strict"]  # FULL spent 10s on the parent but only 2s on this bit.
    runs[TARGET]["vetoes"] = [{**veto, "branch_cpu_s": 1.5, "parent_cpu_s": 59.}]
    assert decision()["reason"] == "TARGET_NOT_STRICTLY_LATER"
    runs[TARGET]["vetoes"][0].update(branch_cpu_s=2.5)
    assert decision()["strict"]
    runs[BASE]["vetoes"] = []
    assert decision()["reason"] == "CENSORED_REFERENCE"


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
