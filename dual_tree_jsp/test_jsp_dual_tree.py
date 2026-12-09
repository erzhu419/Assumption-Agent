"""Independent oracles and regression fixtures for the development screen."""

from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import process_time

from ortools.sat.python import cp_model
import pytest

from . import policies, propagator, resolution, scheduling
from .dual_tree_jsp import _identity, _verify_source_receipt, evaluate_instance, mine_jsp_donor_bank
from .instances import (DEV, DEV_SANITY, SEALED_TARGET_INSTANCES, SOURCE, audit_splits,
                        load_instance, parse_jsp_file, verify_schedule)
from .propagator import classical_fixpoint, classical_lower_bound
from .resolution import (InvalidBoundError, LeafRefutation, SplitRefutation,
                         StructuralContext, proof_from_dict, proof_to_dict,
                         verify_resolution_proof)
from .run_jsp_dev_killgate1 import main, summarize
from .scheduling import (RelaxedBlock, Schedule, extract_incumbent_and_blocks,
                         solve_under_partial_order)


def _greedy(inst, rng):
    """Generate a feasible witness by dispatching one ready job step at a time."""
    next_step = [0] * inst.n_jobs
    job_ready = [0] * inst.n_jobs
    machine_ready = [0] * inst.n_machines
    starts = [0] * inst.n_ops
    for _ in inst.ops:
        j = rng.choice([k for k, s in enumerate(next_step) if s < inst.n_machines])
        u = inst.job_ops[j][next_step[j]]
        m = inst.machine_of[u]
        starts[u] = max(job_ready[j], machine_ready[m])
        job_ready[j] = machine_ready[m] = starts[u] + inst.dur[u]
        next_step[j] += 1
    span = max(job_ready)
    assert verify_schedule(inst, starts, span)
    return starts, span


def _oracle(inst, arcs, deadline, violation=None):
    """Independent exact Boolean disjunction model, including one escape test.

    A single SAT query asks whether ANY returned start floor, tail floor or arc
    can be violated in ANY schedule at the original deadline.
    """
    model = cp_model.CpModel()
    start = [model.new_int_var(0, deadline, "") for u in inst.ops]
    for u in inst.ops:
        model.add(start[u] + inst.dur[u] <= deadline)
    for job in inst.job_ops:
        for u, v in zip(job, job[1:]):
            model.add(start[u] + inst.dur[u] <= start[v])
    for machine in inst.machine_ops:
        for u, v in combinations(machine, 2):
            direction = model.new_bool_var("")
            model.add(start[u] + inst.dur[u] <= start[v]).only_enforce_if(direction)
            model.add(start[v] + inst.dur[v] <= start[u]).only_enforce_if(~direction)
    for u, v in arcs:
        model.add(start[u] + inst.dur[u] <= start[v])
    if violation is not None:
        violations = [start[u] < violation.heads[u] for u in inst.ops if violation.heads[u]]
        violations += [start[u] + inst.dur[u] > deadline - violation.tails[u]
                       for u in inst.ops if violation.tails[u]]
        violations += [start[u] + inst.dur[u] > start[v] for u, v in violation.deduced_arcs]
        flags = []
        for condition in violations:
            flag = model.new_bool_var("")
            model.add(condition).only_enforce_if(flag)
            flags.append(flag)
        model.add_bool_or(flags)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 725
    status = solver.solve(model)
    assert status in (cp_model.INFEASIBLE, cp_model.OPTIMAL)
    return status == cp_model.OPTIMAL


@pytest.mark.parametrize("cap", [255.5, 256.0, True, False, 0, 257])
def test_policy_and_extraction_reject_invalid_check_caps(cap):
    inst = load_instance("ft06")
    with pytest.raises(ValueError):
        policies.run_policy(inst, None, policies.GENERIC, max_checks=cap)
    with pytest.raises(ValueError):
        extract_incumbent_and_blocks(inst, max_checks=cap)


@pytest.mark.parametrize("checks", [0, -1, 10, 9.0, True, False, None])
def test_source_receipt_requires_integer_discovery_checks_within_mining_cap(checks):
    inst = load_instance("ft06")
    receipt = dict(source_hash=inst.sha256, checks=checks)
    receipt["source_id"] = _identity(receipt)
    with pytest.raises(InvalidBoundError, match="discovery checks"):
        _verify_source_receipt(receipt, inst, max_checks=9)


def test_distinct_donor_child_pivots_do_not_match_one_reused_target_pivot():
    inst = load_instance("ft06")
    base = frozenset({(3, 11), (21, 3), (32, 14), (32, 23), (34, 5)})
    deadline = 56
    root_pivot, distinct, reused = (1, 19), (12, 24), (8, 26)
    witness = solve_under_partial_order(inst, base, deadline + 1).schedule
    root = classical_fixpoint(inst, base, deadline)

    def child(arc, pivot):
        leaves = []
        for direction in (pivot, pivot[::-1]):
            path = frozenset({arc, direction})
            fp = classical_fixpoint(inst, base | path, deadline)
            leaves.append(LeafRefutation(path, deadline, fp.proven_lb, fp.reason))
        return SplitRefutation(pivot, *leaves, min(leaf.proven_lb for leaf in leaves))

    left, right = child(root_pivot, distinct), child(root_pivot[::-1], reused)
    proof = SplitRefutation(root_pivot, left, right, min(left.proven_lb, right.proven_lb))
    assert verify_resolution_proof(inst, base, deadline, proof, min_depth=2) == (2, 57)
    fragments, relation = resolution.extract_proof_structure(
        inst, proof, root, deadline, root_pivot, witness.starts)
    assert not relation["same_second_pivot"] and relation["skeleton"]["job_chain_couplings"]
    receipt = dict(source_id="distinct", fragments=fragments, cross_branch=relation)

    # Both second pivots remain distinct, but exchanging them reverses a job-chain coupling.
    exchanged = replace(proof, left_child=child(root_pivot, reused),
                         right_child=child(root_pivot[::-1], distinct))
    assert verify_resolution_proof(inst, base, deadline, exchanged, min_depth=2) == (2, 57)
    other_fragments, other_relation = resolution.extract_proof_structure(
        inst, exchanged, root, deadline, root_pivot, witness.starts)
    assert other_fragments == fragments and not other_relation["same_second_pivot"]
    sources = policies._BankIndex({"records": [receipt]})
    whole, positive = policies._whole_keys(other_fragments, other_relation)
    assert whole not in sources.whole_proofs and positive not in sources.whole_positive

    block = RelaxedBlock(base, frozenset(), root_pivot, deadline, witness, (root_pivot, reused),
                         root, {frozenset(): root}, 0.)
    target = policies.run_policy(inst, block, policies.DONOR, bank={"records": [receipt]})
    assert target["hit"] and target["cp_status"] == "INFEASIBLE"
    assert target["fragments"] == fragments and target["cross_branch"]["same_second_pivot"]
    assert not target["source_matched"] and target["positive_source_ids"] == []

    matching = dict(source_id="reused", fragments=target["fragments"], cross_branch=target["cross_branch"])
    matched = policies.run_policy(inst, block, policies.DONOR, bank={"records": [receipt, matching]})
    assert matched["source_ids"] == matched["positive_source_ids"] == ["reused"]


@pytest.mark.parametrize("name", ["ft06", "abz5"])
def test_classical_soundness_against_exact_cp(name):
    inst = load_instance(name)
    rng = random.Random(9425)
    feasible = excluded = 0
    for k in range(32):
        starts, span = _greedy(inst, rng)
        full = []
        for machine in inst.machine_ops:
            ordered = sorted(machine, key=starts.__getitem__)
            full.extend(zip(ordered, ordered[1:]))
        arcs = frozenset(e for e in full if rng.random() < 0.73)
        basic = classical_lower_bound(inst, arcs)
        deadline = (span, basic - rng.randint(1, 3), (span + basic) // 2, basic + 1)[k % 4]
        fp = classical_fixpoint(inst, arcs, deadline)
        exists = _oracle(inst, arcs, deadline)
        if fp.infeasible:
            assert not exists
            assert fp.proven_lb > deadline
            excluded += 1
        else:
            assert fp.proven_lb <= deadline
            assert not _oracle(inst, arcs, deadline, violation=fp)
        feasible += exists
        # A proof's reported numeric lower bound also holds above its decision horizon.
        assert not _oracle(inst, arcs, int(fp.proven_lb) - 1)
    assert feasible >= 8 and excluded >= 8


def _real_proof():
    """A feasible witness at 57 and a complete guarded proof at 56 on FT06."""
    inst = load_instance("ft06")
    base, e1, e2, d = frozenset({(13, 29), (31, 13)}), (19, 33), (6, 18), 56
    def leaf(*arcs):
        return LeafRefutation(frozenset(arcs), d, 57, "single_machine_jps")
    child = SplitRefutation(e2, leaf(e1, e2), leaf(e1, e2[::-1]), 57)
    proof = SplitRefutation(e1, child, leaf(e1[::-1]), 57)
    return inst, base, d, proof


def test_resolution_verifier_real_depth_two_and_mutations():
    inst, base, d, proof = _real_proof()
    verified = verify_resolution_proof(inst, base, d, proof, min_depth=2)
    assert verified == (2, 57)
    assert verify_resolution_proof(inst, base, d, proof_from_dict(json.loads(
        json.dumps(proof_to_dict(proof))))) == verified
    assert solve_under_partial_order(inst, base, d).status == "INFEASIBLE"
    assert solve_under_partial_order(inst, base, d + 1).schedule.makespan == 57
    leaf = proof.right_child
    bad = [replace(proof, pivot=(0, 1)), replace(proof, pivot=(0, 0)),
           replace(proof, proven_lb=58), replace(proof, right_child=proof.left_child),
           replace(proof, right_child=replace(leaf, proven_lb=58)),
           replace(proof, right_child=replace(leaf, deadline=d - 1)),
           replace(proof, right_child=replace(leaf, reason="cycle")),
           replace(proof, right_child=replace(leaf, added_arcs=frozenset()))]
    for forged in bad:
        with pytest.raises(InvalidBoundError):
            verify_resolution_proof(inst, base, d, forged)
    with pytest.raises(InvalidBoundError):
        verify_resolution_proof(inst, {(0, 1)}, d, proof)
    # Promote the surviving first orientation to the guard: depth is now exactly one.
    child = proof.left_child
    singleton = replace(child, left_child=replace(child.left_child, added_arcs=frozenset({child.pivot})),
                        right_child=replace(child.right_child, added_arcs=frozenset({child.pivot[::-1]})))
    assert verify_resolution_proof(inst, base | {proof.pivot}, d, singleton) == (1, 57)
    with pytest.raises(InvalidBoundError):
        verify_resolution_proof(inst, base | {proof.pivot}, d, singleton, min_depth=2)


def test_skeleton_symmetry_and_counted_independent_policy_replay(monkeypatch):
    inst, base, d, proof = _real_proof()
    e1, e2 = proof.pivot, proof.left_child.pivot
    witness = solve_under_partial_order(inst, base, d + 1).schedule
    root = classical_fixpoint(inst, base, d)
    ctx = StructuralContext(inst, root, d, e1, witness.starts)
    for a in (e1, e1[::-1]):
        for b in (e2, e2[::-1]):
            assert ctx.describe(a, b) == ctx.describe(e1, e2)
    coupled = (0, 12), (1, 33)  # both same-machine pivots, crossing job 0 by one step
    assert ctx.describe(*coupled)[0].job_chain_couplings == ((1, 1),)
    # Exercise a real hit through the policy entry point on this diagnostic guard.
    block = RelaxedBlock(base, frozenset(), e1, d, witness, (e1, e2),
                         root, {frozenset(): root}, 0.)
    calls = []
    def counted(inst, arcs, deadline):
        calls.append(frozenset(arcs))
        return classical_fixpoint(inst, arcs, deadline)
    monkeypatch.setattr(resolution, "classical_fixpoint", counted)
    monkeypatch.setattr(policies, "classical_fixpoint", counted)
    def run(arm, limit=256, bank=None):
        calls.clear()
        res = policies.run_policy(inst, block, arm, bank=bank, max_checks=limit)
        assert res["checks"] == 1 + len(calls) <= limit
        return res
    generic = run(policies.GENERIC)
    assert generic["hit"] and generic["replay_checks"] in (5, 7)
    assert generic["cp_status"] == "INFEASIBLE" and generic["depth"] == 2
    receipt = dict(source_id="unit-test-source", fragments=generic["fragments"])
    donor = run(policies.DONOR, bank={"records": [receipt]})
    assert donor["source_matched"] and donor["positive_source_ids"] == ["unit-test-source"]
    assert not run(policies.DONOR)["source_matched"]
    assert not run(policies.GENERIC, limit=6)["hit"]
    monkeypatch.setattr(policies, "solve_under_partial_order",
                        lambda *args: scheduling.DecisionResult("OPTIMAL", witness))
    with pytest.raises(InvalidBoundError):
        run(policies.GENERIC)


def test_parser_split_audit_and_seal():
    audit = audit_splits()
    assert set(audit["source"]) == set(SOURCE) and set(audit["dev"]) == set(DEV)
    assert set(audit["dev_sanity"]) == set(DEV_SANITY) and audit["cross_split_overlaps"] == 0
    assert audit["sealed_count"] == len(SEALED_TARGET_INSTANCES) == 20
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "jobs"
        path.write_text("# note\n2 2\n0 1 1 2\n1 3 0 4\n")
        first = parse_jsp_file(path, "example")
        path.write_text("02  2\n00 01 1 2\n1 3 0 4 # ignored\n")
        assert parse_jsp_file(path, "alias").sha256 == first.sha256
        for bad in ["2 2\n0 1 1 2", "1 2\n0 1 1 0", "1 2\n0 2 2 1",
                    "1 2\n0 1 0 1", "1 1\n0 1.5", "1 1\n0 1 1 2"]:
            path.write_text(bad)
            with pytest.raises(ValueError):
                parse_jsp_file(path, "bad")
    disguised = replace(load_instance("ft06"), name="SWV01")
    for fn in (lambda: load_instance(disguised.name), lambda: parse_jsp_file("absent", disguised.name),
               lambda: classical_lower_bound(disguised, ()), lambda: classical_fixpoint(disguised, (), 50),
               lambda: solve_under_partial_order(disguised, (), 50),
               lambda: extract_incumbent_and_blocks(disguised), lambda: mine_jsp_donor_bank(disguised),
               lambda: verify_resolution_proof(disguised, (), 50, None),
               lambda: policies.run_policy(disguised, None, policies.DONOR),
               lambda: evaluate_instance(disguised, {}, time_limit_s=1, blocks_per_instance=1, max_checks=2),
               lambda: main(["--instances", disguised.name])):
        with pytest.raises(RuntimeError, match="^SEALED_TARGET_VIOLATION$"):
            fn()


def test_schedule_verification_and_cp_witness():
    inst = load_instance("ft06")
    schedule = solve_under_partial_order(inst, (), 65).schedule
    assert verify_schedule(inst, dict(enumerate(schedule.starts)), schedule.makespan)
    starts = list(schedule.starts)
    starts[inst.job_ops[0][1]] = 0
    with pytest.raises(ValueError, match="precedence"):
        verify_schedule(inst, starts, schedule.makespan)
    # Jobs individually run back to back at time zero; competing first operations overlap.
    starts = [sum(inst.dur[v] for v in inst.job_ops[inst.job_of[u]][:inst.step_of[u]]) for u in inst.ops]
    with pytest.raises(ValueError, match="overlap"):
        verify_schedule(inst, starts, max(s + p for s, p in zip(starts, inst.dur)))
    for x in (-1, True, 0.5):
        with pytest.raises(ValueError):
            verify_schedule(inst, [x, *schedule.starts[1:]], schedule.makespan)
    for bad in (schedule.starts[:-1], {0: 0}):
        with pytest.raises(ValueError):
            verify_schedule(inst, bad, schedule.makespan)
    with pytest.raises(ValueError, match="makespan"):
        verify_schedule(inst, schedule.starts, schedule.makespan + 1)


@pytest.mark.parametrize("name", ["ft06", "abz5"])
def test_three_matched_policies_cap_and_accounting(name, monkeypatch):
    inst = load_instance(name)
    # Supply a verified witness with two surviving blocks so this exercises all arms.
    starts, span = _greedy(inst, random.Random(42))
    trace = [Schedule(tuple(starts), span)]
    monkeypatch.setattr(scheduling, "_incumbent_trace",
                        lambda inst, seconds, restart: (trace, "FEASIBLE", seconds))
    calls = []
    def counted(inst, arcs, deadline):
        calls.append(deadline)
        return classical_fixpoint(inst, arcs, deadline)
    for mod in (scheduling, policies, resolution):
        monkeypatch.setattr(mod, "classical_fixpoint", counted)
    row = evaluate_instance(inst, {"records": []}, time_limit_s=1., blocks_per_instance=2, max_checks=256)
    diag = row["extraction"]
    assert len({tuple(b["critical_block"]) for b in row["blocks"]}) == len(row["blocks"]) == 2
    assert row["evaluation_complete"] and diag["extraction_complete"]
    assert diag["distinct_critical_blocks_accepted"] == diag["surviving_distinct_blocks"] == 2
    assert diag["candidates"] == diag["accepted"] + diag["eligibility_rejected"] + diag["closed_by_classical"]
    expected = diag["fixpoint_calls"]
    for block in row["blocks"]:
        assert 4 <= len(block["removed_arcs"]) <= 8 and block["eligible_pairs"] >= 2
        assert block["incumbent_trace_summary"] == [span, span, 1]
        assert block["deadline"] + 1 == block["best_incumbent_makespan"] == span
        assert verify_schedule(inst, block["incumbent_starts"], block["deadline"]+1)
        for policy, res in block["policies"].items():
            common = block["common_checks"]
            assert 5 <= common == res["initial_checks"] <= res["checks"] <= 256
            assert res["checks"] == common + res["replay_checks"] + res["search_checks"]
            assert res["cpu_s"] >= res["initial_cpu_s"] > 0 and res["invalid_bounds"] == 0
            expected += res["checks"] - common
            if res["hit"]:
                assert res["depth"] >= 2 and res["cp_status"] == "INFEASIBLE"
    assert expected == len(calls)
    summary = summarize([row], 2, 256, 0)
    assert summary["budget_respected"] and not summary["formal_gate_eligible"] and not summary["passed"]

def test_single_machine_subset_oracles():
    rng = random.Random(654321)
    for _ in range(180):
        m = tuple(range(rng.randrange(1, 10)))
        r = [rng.randrange(15) for _ in m]
        p = [rng.randrange(1, 10) for _ in m]
        q = [rng.randrange(15) for _ in m]
        subsets = [s for k in range(1, len(m) + 1) for s in combinations(m, k)]
        bound = max(min(r[i] for i in s) + sum(p[i] for i in s) + min(q[i] for i in s)
                    for s in subsets)
        assert propagator._jps(m, r, p, q) == bound
        deadline = bound + rng.randrange(9)
        for head, tail in ((r, q), (q, r)):
            expected_arcs = set()
            expected_floor = head.copy()
            for s in subsets:
                work = sum(p[j] for j in s)
                a, b = min(head[j] for j in s), min(tail[j] for j in s)
                for i in m:
                    if i not in s and min(a, head[i]) + work + p[i] + b > deadline:
                        ect = 0
                        for j in sorted(s, key=head.__getitem__):
                            ect = max(ect, head[j]) + p[j]
                            expected_arcs.add((j, i))
                        expected_floor[i] = max(expected_floor[i], ect)
            actual_arcs = set()
            actual_floor = head.copy()
            propagator._edge_finding(m, head, p, tail, deadline, actual_floor, actual_arcs)
            assert (actual_arcs, actual_floor) == (expected_arcs, expected_floor)


def test_edge_finding_20_operation_timing(record_property):
    rng = random.Random(7801)
    m = tuple(range(20))
    samples = []
    for _ in range(100):
        r = [rng.randrange(200) for _ in m]
        p = [rng.randrange(1, 18) for _ in m]
        q = [rng.randrange(200) for _ in m]
        samples.append((r, p, q, propagator._jps(m, r, p, q)))
    start = process_time()
    count = 0
    for _ in range(5):
        for r, p, q, deadline in samples:
            arcs = set()
            propagator._edge_finding(m, r, p, q, deadline, r.copy(), arcs)
            propagator._edge_finding(m, q, p, r, deadline, q.copy(), arcs, reverse=True)
            count += len(arcs)
    ms = (process_time() - start) * 1000 / (5 * len(samples))
    record_property("primal_and_dual_edge_finding_ms_per_machine", ms)
    assert count > 0


def test_real_detectable_precedence_and_edge_finding_strength(monkeypatch):
    ft = load_instance("ft06")
    abz = load_instance("abz5")
    # On empty orientations, each job is a chain and the longest job is the LP.
    for inst, lp, jps in ((ft, 47, 52), (abz, 859, 1028)):
        assert max(sum(inst.dur[u] for u in job) for job in inst.job_ops) == lp
        assert propagator.classical_lower_bound(inst, ()) == jps > lp

    # Remove one named propagator from the full fixpoint to isolate its effect.
    fixtures = (
        (ft, (), 54, "_detect"),
        (ft, ((0, 20), (8, 34), (18, 2), (28, 15), (30, 25)), 58, "_edge_finding"),
        (abz, ((0, 33), (12, 68), (22, 64), (38, 19), (40, 29), (45, 99),
               (46, 24), (85, 55), (93, 21)), 1131, "_edge_finding"),
    )
    for inst, guard, deadline, disabled in fixtures:
        assert propagator.classical_lower_bound(inst, guard) <= deadline
        with monkeypatch.context() as mp:
            mp.setattr(propagator, disabled, lambda *args, **kwargs: None)
            assert not propagator.classical_fixpoint(inst, guard, deadline).infeasible
        fp = propagator.classical_fixpoint(inst, guard, deadline)
        assert fp.infeasible and fp.proven_lb > deadline and fp.iterations > 1
        assert solve_under_partial_order(inst, guard, deadline).status == "INFEASIBLE"


def test_exact_countermodels_for_all_time_and_order_deductions():
    from ortools.sat.python import cp_model
    from .scheduling import _model

    rng = random.Random(90124)
    for name, deadline in (("ft06", 58), ("abz5", 1370)):
        inst = load_instance(name)
        schedule = solve_under_partial_order(inst, (), deadline).schedule
        assert schedule is not None
        full = []
        for m in inst.machine_ops:
            order = sorted(m, key=schedule.starts.__getitem__)
            full.extend(zip(order, order[1:]))
        for _ in range(12):
            guard = rng.sample(full, rng.randrange(len(full) // 4, 3 * len(full) // 4))
            fp = propagator.classical_fixpoint(inst, guard, deadline)
            assert not fp.infeasible
            model, starts, span = _model(inst, guard, deadline)
            # Ask for any schedule violating ANY claimed consequence anywhere.
            violations = [starts[u] < fp.heads[u] for u in inst.ops if fp.heads[u]]
            violations.extend(span - starts[u] - inst.dur[u] < fp.tails[u]
                              for u in inst.ops if fp.tails[u])
            violations.extend(starts[u] + inst.dur[u] > starts[v] for u, v in fp.deduced_arcs)
            flags = [model.new_bool_var("") for _ in violations]
            for flag, violation in zip(flags, violations):
                model.add(violation).only_enforce_if(flag)
            model.add_bool_or(flags)
            solver = cp_model.CpSolver()
            solver.parameters.num_search_workers = 1
            assert solver.solve(model) == cp_model.INFEASIBLE


def test_four_corner_proof_and_input_cycle():
    inst = load_instance("ft06")
    base = frozenset({(3, 11), (21, 3), (32, 14), (32, 23), (34, 5)})
    root = (1, 19)
    def branch(orientation, pivot, first_reason):
        def leaf(e, reason):
            return LeafRefutation(frozenset({orientation, e}), 56, 57, reason)
        return SplitRefutation(pivot, leaf(pivot, first_reason),
                               leaf(pivot[::-1], "single_machine_jps"), 57)
    proof = SplitRefutation(root, branch(root, (6, 18), "longest_path"),
                            branch(root[::-1], (1, 33), "single_machine_jps"), 57)
    assert verify_resolution_proof(inst, base, 56, proof, min_depth=2) == (2, 57)
    assert solve_under_partial_order(inst, base, 56).status == "INFEASIBLE"
    cycle = {(0, 7), (7, 0)}
    fp = classical_fixpoint(inst, cycle, 1000)
    assert fp.infeasible and fp.reason == "cycle" and fp.proven_lb == float("inf")
    assert classical_lower_bound(inst, cycle) == float("inf")
    leaf = LeafRefutation(frozenset(), 1000, fp.proven_lb, fp.reason)
    data = json.loads(json.dumps(proof_to_dict(leaf), allow_nan=False))
    assert verify_resolution_proof(inst, cycle, 1000, proof_from_dict(data)) == (0, fp.proven_lb)


def _gate_row(name, hit_count=0, block_count=16):
    """Arithmetic-only receipts. No development benchmark is loaded or solved."""
    blocks = []
    for j in range(block_count):
        arms = {}
        for policy in policies.POLICY_NAMES:
            hit = policy == policies.DONOR and j < hit_count
            arms[policy] = dict(hit=hit, source_matched=hit, cpu_s=1.25, initial_cpu_s=.25,
                                checks=12 if hit else 16, hit_check=12 if hit else None,
                                depth=2 if hit else None, invalid_bounds=0, first_shaving_check=None)
        blocks.append(dict(block_id=str(j), critical_block=[2*j, 2*j+1], common_checks=5,
                           deadline=54, incumbent_makespan=55, best_incumbent_makespan=55,
                           incumbent_trace_summary=[57, 55, 2], policies=arms))
    return dict(name=name, evaluation_complete=True, blocks=blocks,
                extraction=dict(extraction_complete=True, requested_blocks_per_instance=16,
                                accepted=block_count, distinct_critical_blocks_accepted=block_count,
                                surviving_distinct_blocks=block_count, best_incumbent_makespan=55,
                                incumbent_trace_summary=[57, 55, 2], closed_by_classical=20, cpu_s=8.))


def test_formal_gate_thresholds_and_complete_cohort():
    rows = [_gate_row(name, 2 if i < 4 else 0) for i, name in enumerate(DEV)]
    result = summarize(rows, 16, 256, 1.25)
    assert result["formal_gate_eligible"] and result["passed"]
    assert result["donor_useful_hits"] == result["donor_raw_hits"] == 8
    assert result["donor_useful_instances"] == 4
    assert result["donor_before_shaving_and_target_only_blocks"] == 8
    sanity = summarize(rows + [_gate_row("abz5", 16)], 16, 256, 1.25)
    assert not sanity["formal_gate_eligible"] and sanity["donor_useful_hits"] == 8
    assert not summarize(rows[:-1], 16, 256, 1.25)["formal_gate_eligible"]
    fewer_instances = [_gate_row(name, 4 if i < 2 else 0) for i, name in enumerate(DEV)]
    assert not summarize(fewer_instances, 16, 256, 1.25)["passed"]
    arms = rows[0]["blocks"][0]["policies"]
    arms[policies.DONOR]["source_matched"] = False
    unmatched = summarize(rows, 16, 256, 1.25)
    assert unmatched["donor_raw_hits"] == 8 and unmatched["donor_useful_hits"] == 7
    assert not unmatched["passed"]
    arms[policies.DONOR]["source_matched"] = True
    arms[policies.RANDOM]["invalid_bounds"] = 1
    assert not summarize(rows, 16, 256, 1.25)["passed"]
    arms[policies.RANDOM]["invalid_bounds"] = 0
    rows[0]["blocks"].pop()
    assert not summarize(rows, 16, 256, 1.25)["formal_gate_eligible"]


def test_eight_donor_hits_beaten_by_generic_shaving_fail_gate():
    rows = [_gate_row(name, 2 if i < 4 else 0) for i, name in enumerate(DEV)]
    for row in rows[:4]:
        for block in row["blocks"][:2]:
            block["policies"][policies.GENERIC]["first_shaving_check"] = 9
    result = summarize(rows, 16, 256, 0)
    assert result["formal_gate_eligible"] and not result["passed"]
    assert result["donor_raw_hits"] == 8
    assert result["donor_useful_hits"] == result["donor_useful_instances"] == 0
    assert result["useful_hits_per_cpu_s"] == result["policies"][policies.DONOR]["hits_per_cpu_s"] == 0


@pytest.mark.parametrize("arm,event", [(policies.DONOR, "first_shaving_check"),
                                       (policies.RANDOM, "first_shaving_check"),
                                       (policies.GENERIC, "first_shaving_check"),
                                       (policies.GENERIC, "hit_check")])
def test_only_strictly_earlier_donor_refutations_count(arm, event):
    rows = [_gate_row(name, 2 if i < 4 else 0) for i, name in enumerate(DEV)]
    outcome = rows[0]["blocks"][0]["policies"][arm]
    if event == "hit_check":
        outcome.update(hit=True, depth=2)
    for check, useful in ((11, 7), (12, 7), (13, 8)):
        if arm == policies.DONOR and check == 13:
            # A donor arm terminates at its hit on check 12.
            continue
        if event == "hit_check":
            outcome["checks"] = check
        outcome[event] = check
        result = summarize(rows, 16, 256, 0)
        assert result["donor_useful_hits"] == useful
        assert result["passed"] == (useful == 8)


@pytest.mark.parametrize("control", [policies.GENERIC, policies.RANDOM])
def test_formal_gate_uses_shared_extraction_cpu_once_for_each_arm(control):
    rows = [_gate_row(name, 2 if i < 4 else 0) for i, name in enumerate(DEV)]
    for row in rows:
        for block in row["blocks"]:
            block["policies"][policies.DONOR]["cpu_s"] = 1.
    controls = rows[0]["blocks"][2:7]
    for block in controls[:4]:
        block["policies"][control].update(hit=True, hit_check=16, depth=2)
    assert summarize(rows, 16, 256, 100.)["passed"]
    controls[4]["policies"][control].update(hit=True, hit_check=16, depth=2)
    result = summarize(rows, 16, 256, 100.)
    # With just policy CPU the donor would pass (8/96 >= 2 * 5/128).
    # Extraction adds 64 seconds per arm, including each block's .25s preparation.
    assert result["shared_extraction_cpu_s"] == 64
    for arm, t in result["policies"].items():
        hits = {policies.DONOR: 8, control: 5}.get(arm, 0)
        policy_cpu = 96 if arm == policies.DONOR else 128
        assert t["policy_only_cpu_s"] == policy_cpu
        assert t["total_including_extraction_cpu_s"] == policy_cpu + 64
        assert t["policy_only_hits_per_cpu_s"] == hits / policy_cpu
        assert t["hits_per_cpu_s"] == t["total_including_extraction_hits_per_cpu_s"] == hits / (policy_cpu + 64)
    assert result["useful_hits_per_cpu_s"] == 8 / 160
    assert result["best_control_hits_per_cpu_s"] == 5 / 192
    assert result["formal_gate_eligible"] and not result["passed"]


def test_full_extraction_with_zero_survivors_is_eligible_and_fails_gate():
    rows = [_gate_row(name, block_count=0) for name in DEV]
    result = summarize(rows, 16, 256, 0)
    assert result["formal_gate_eligible"] and not result["passed"]
    assert result["closed_by_classical_total"] == 20 * len(DEV)
    assert result["donor_raw_hits"] == result["donor_useful_hits"] == result["donor_useful_instances"] == 0
    assert all(t["total_including_extraction_cpu_s"] == 64 and t["hits_per_cpu_s"] == 0
               for t in result["policies"].values())
    fewer_survivors = [_gate_row(name, hit_count=2, block_count=2) for name in DEV[:4]] + rows[4:]
    assert summarize(fewer_survivors, 16, 256, 0)["passed"]
    rows[0]["extraction"]["requested_blocks_per_instance"] = 1
    assert not summarize(rows, 16, 256, 0)["formal_gate_eligible"]
    rows[0]["extraction"]["requested_blocks_per_instance"] = 16
    rows[0]["extraction"]["extraction_complete"] = False
    assert not summarize(rows, 16, 256, 0)["formal_gate_eligible"]
    rows[0]["extraction"]["extraction_complete"] = True
    rows[0]["evaluation_complete"] = False
    assert not summarize(rows, 16, 256, 0)["formal_gate_eligible"]


def test_gate_rejects_two_receipts_for_the_same_critical_block():
    rows = [_gate_row(name, 2 if i < 4 else 0) for i, name in enumerate(DEV)]
    blocks = rows[0]["blocks"]
    blocks[1]["critical_block"] = blocks[0]["critical_block"]
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows, 16, 256, 0)


@pytest.mark.parametrize("field,stale", [("deadline", 56), ("best_incumbent_makespan", 57),
                                         ("incumbent_trace_summary", [57, 57, 1])])
def test_stale_block_receipt_is_ineligible(field, stale):
    rows = [_gate_row(name, 2) for name in DEV]
    rows[0]["blocks"][0][field] = stale
    result = summarize(rows, 16, 256, 0)
    assert not result["formal_gate_eligible"] and not result["passed"]


class TestCriticalBlockExtraction:
    @pytest.fixture
    def incumbent(self):
        # This verified FT06 order has three critical blocks and many overlapping windows.
        inst = load_instance("ft06")
        schedule = Schedule((5, 6, 16, 22, 42, 49, 0, 8, 13, 28, 38, 48, 0, 5, 9, 18, 27,
                             30, 8, 13, 22, 29, 37, 45, 13, 22, 25, 38, 48, 52, 13, 16, 19,
                             28, 45, 49), 55)
        assert verify_schedule(inst, schedule.starts, schedule.makespan)
        return inst, schedule

    def test_admits_one_surviving_window_per_critical_block(self, monkeypatch, incumbent):
        from types import SimpleNamespace
        from . import dual_tree_jsp as harness

        inst, schedule = incumbent
        order, _, critical = scheduling._critical_structure(inst, schedule)
        assert len(critical) == 3
        assert all(len(set(scheduling._removals(inst, order, b))) > 1 for b in critical)
        monkeypatch.setattr(scheduling, "_incumbent_trace",
                            lambda *args: ([schedule, schedule], "OPTIMAL", 1.))
        # Close the first window, then let every later candidate and orientation survive.
        closed = SimpleNamespace(infeasible=True, reason="longest_path")
        live = SimpleNamespace(infeasible=False, deduced_arcs=frozenset())
        first = iter([closed])
        monkeypatch.setattr(scheduling, "classical_fixpoint", lambda *args: next(first, live))
        monkeypatch.setattr(harness, "run_policy", lambda *args, **kwargs: {})

        row = evaluate_instance(inst, {"records": []}, time_limit_s=1., blocks_per_instance=16,
                                max_checks=256)
        diagnostics, receipts = row["extraction"], row["blocks"]
        assert diagnostics["closed_by_classical"] == 1
        assert diagnostics["distinct_critical_blocks_accepted"] == 3
        assert diagnostics["surviving_distinct_blocks"] == 3
        assert len(receipts) == len({r["block_id"] for r in receipts}) == 3
        assert {tuple(r["critical_block"]) for r in receipts} == set(critical)
        assert all(r["best_incumbent_makespan"] == 55 and r["deadline"] == 54 and
                   r["incumbent_trace_summary"] == [55, 55, 2] for r in receipts)

    def test_best_restart_closes_all_windows(self, monkeypatch, incumbent):
        inst, best = incumbent
        starts, span = _greedy(inst, random.Random(42))
        old = Schedule(tuple(starts), span)
        assert span > best.makespan
        traces = iter(([old], [best]))
        monkeypatch.setattr(scheduling, "_incumbent_trace", lambda *args: (next(traces), "FEASIBLE", .5))
        deadlines = []

        def counted(inst, arcs, deadline):
            deadlines.append(deadline)
            return classical_fixpoint(inst, arcs, deadline)

        monkeypatch.setattr(scheduling, "classical_fixpoint", counted)

        result = extract_incumbent_and_blocks(inst, time_limit_s=1., blocks_per_instance=1)
        diagnostics = result.diagnostics
        assert diagnostics["incumbent_trace_summary"] == [span, 55, 2]
        assert diagnostics["best_incumbent_makespan"] == 55
        assert set(deadlines) == {54}
        assert diagnostics["closed_by_classical"] == diagnostics["candidates"] == len(deadlines)
        assert diagnostics["extraction_complete"]
        assert diagnostics["surviving_distinct_blocks"] == len(result.blocks) == 0

    def test_no_incumbent_means_incomplete_extraction(self, monkeypatch):
        monkeypatch.setattr(scheduling, "_incumbent_trace", lambda *args: ([], "UNKNOWN", 1.))
        result = extract_incumbent_and_blocks(load_instance("ft06"), time_limit_s=1.)
        assert result.diagnostics["incumbent_trace_summary"] == [None, None, 0]
        assert not result.diagnostics["extraction_complete"]
        assert result.diagnostics["surviving_distinct_blocks"] == 0
