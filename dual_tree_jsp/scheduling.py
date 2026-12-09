"""Verified CP-SAT witnesses and common, charged critical-block preparation."""

from dataclasses import dataclass
from itertools import combinations
from numbers import Integral
import time

from ortools.sat.python import cp_model

from .instances import guard_unsealed, verify_schedule
from .propagator import classical_fixpoint
from .resolution import is_unresolved, order_closure


@dataclass(frozen=True)
class Schedule:
    starts: tuple
    makespan: int


@dataclass(frozen=True)
class DecisionResult:
    status: str
    schedule: Schedule | None


@dataclass(frozen=True)
class RelaxedBlock:
    base_arcs: frozenset
    removed_arcs: frozenset
    critical_block: tuple
    deadline: int
    incumbent: Schedule
    eligible_pairs: tuple
    root: object
    initial_probes: dict
    initial_cpu_s: float


@dataclass(frozen=True)
class ExtractionResult:
    blocks: tuple
    diagnostics: dict
    incumbents: tuple


def _model(inst, arcs, deadline):
    guard_unsealed(inst)
    horizon = sum(inst.dur) if deadline is None else min(sum(inst.dur), deadline)
    model = cp_model.CpModel()
    starts = [model.new_int_var(0, horizon, f"s{u}") for u in inst.ops]
    ends = [starts[u] + inst.dur[u] for u in inst.ops]
    for machine in inst.machine_ops:
        intervals = [model.new_fixed_size_interval_var(starts[u], inst.dur[u], "")
                     for u in machine]
        model.add_no_overlap(intervals)
    for job in inst.job_ops:
        for u, v in zip(job, job[1:]):
            model.add(ends[u] <= starts[v])
    for u, v in arcs:
        if (not isinstance(u, Integral) or isinstance(u, bool) or
                not isinstance(v, Integral) or isinstance(v, bool) or
                not (0 <= u < len(starts) and 0 <= v < len(starts)) or
                u == v or inst.machine_of[u] != inst.machine_of[v]):
            raise ValueError("invalid same-machine precedence")
        model.add(ends[u] <= starts[v])
    makespan = model.new_int_var(0, horizon, "makespan")
    model.add_max_equality(makespan, [ends[job[-1]] for job in inst.job_ops])
    if deadline is None:
        model.minimize(makespan)
    return model, starts, makespan


def _read_witness(inst, solver, variables, makespan):
    guard_unsealed(inst)
    witness = Schedule(tuple(solver.value(v) for v in variables), solver.value(makespan))
    verify_schedule(inst, witness.starts, witness.makespan)
    return witness


def solve_under_partial_order(inst, arcs, deadline, time_limit_s=None):
    """Decision oracle. Only an explicit INFEASIBLE status certifies exclusion."""
    guard_unsealed(inst)
    if isinstance(deadline, bool) or not isinstance(deadline, Integral):
        raise ValueError("integer deadline required")
    if time_limit_s is not None and time_limit_s <= 0:
        raise ValueError("positive decision time limit required")
    arcs = tuple(sorted(arcs))
    model, starts, makespan = _model(inst, arcs, max(0, int(deadline)))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 42
    if time_limit_s is not None:
        solver.parameters.max_time_in_seconds = time_limit_s
    status = solver.solve(model)
    if status == cp_model.MODEL_INVALID:
        raise ValueError(solver.response_stats())
    schedule = None
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        schedule = _read_witness(inst, solver, starts, makespan)
        if (schedule.makespan > deadline or
                any(schedule.starts[u] + inst.dur[u] > schedule.starts[v] for u, v in arcs)):
            raise RuntimeError("CP-SAT witness violates the partial-order decision model")
    return DecisionResult(solver.status_name(status), schedule)


class _Trace(cp_model.CpSolverSolutionCallback):
    def __init__(self, inst, starts, makespan):
        guard_unsealed(inst)
        super().__init__()
        self.inst = inst
        self.starts = starts
        self.makespan = makespan
        self.witnesses = []

    def on_solution_callback(self):
        guard_unsealed(self.inst)
        self.witnesses.append(_read_witness(self.inst, self, self.starts, self.makespan))


def _incumbent_trace(inst, seconds, restart):
    guard_unsealed(inst)
    model, variables, makespan = _model(inst, (), None)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 4
    solver.parameters.random_seed = 42
    solver.parameters.max_time_in_seconds = seconds
    if restart:
        # Diverse, feasible serial job order as a complete restart hint.
        t = 0
        for offset in range(inst.n_jobs):
            job = inst.job_ops[(offset + restart) % inst.n_jobs]
            for u in job:
                model.add_hint(variables[u], t)
                t += inst.dur[u]
        model.add_hint(makespan, t)
    callback = _Trace(inst, variables, makespan)
    status = solver.solve(model, callback)
    if status == cp_model.MODEL_INVALID:
        raise ValueError(solver.response_stats())
    return callback.witnesses, solver.status_name(status), solver.wall_time


def _critical_structure(inst, schedule):
    """All maximal machine runs on any longest path, including paths tied at forks."""
    guard_unsealed(inst)
    order = tuple(tuple(sorted(ops, key=schedule.starts.__getitem__)) for ops in inst.machine_ops)
    full = frozenset((u, v) for seq in order for u, v in zip(seq, seq[1:]))
    n = len(inst.ops)
    succ = [[] for _ in range(n)]
    for u, v in full:
        succ[u].append(v)
    for job in inst.job_ops:
        for u, v in zip(job, job[1:]):
            succ[u].append(v)
    topological = sorted(inst.ops, key=schedule.starts.__getitem__)
    heads = [0] * n
    for u in topological:
        finish = heads[u] + inst.dur[u]
        for v in succ[u]:
            heads[v] = max(heads[v], finish)
    if max(heads[u] + inst.dur[u] for u in inst.ops) < schedule.makespan:
        # The same machine order already has a shorter left-justified schedule.
        return order, full, ()
    tails = [0] * n
    for u in reversed(topological):
        tails[u] = max((inst.dur[v] + tails[v] for v in succ[u]), default=0)
    critical = [heads[u] + inst.dur[u] + tails[u] == schedule.makespan for u in inst.ops]

    def tight(u, v):
        return critical[u] and critical[v] and heads[u] + inst.dur[u] == heads[v]

    blocks = []
    for seq in order:
        for i, u in enumerate(seq[:-1]):
            if not critical[u]:
                continue
            job = inst.job_ops[inst.job_of[u]]
            step = inst.step_of[u]
            if heads[u] and (step == 0 or not tight(job[step - 1], u)):
                continue
            for j in range(i + 1, len(seq)):
                v = seq[j]
                if not tight(seq[j - 1], v):
                    break
                job_v = inst.job_ops[inst.job_of[v]]
                s = inst.step_of[v] + 1
                if not tails[v] or (s < len(job_v) and tight(v, job_v[s])):
                    blocks.append(seq[i:j + 1])
    return order, full, blocks


def _window(seq, center_edge, size):
    if size < 1 or size >= len(seq):
        return frozenset()
    first = min(len(seq) - size - 1, max(0, center_edge - (size - 1) // 2))
    return frozenset(zip(seq[first:first + size], seq[first + 1:first + size + 1]))


def _removals(inst, order, critical_block):
    """Slide windows across critical edges and both ends of coupled job links."""
    guard_unsealed(inst)
    machine = inst.machine_of[critical_block[0]]
    primary = order[machine]
    positions = {u: i for seq in order for i, u in enumerate(seq)}
    for left, right in zip(critical_block, critical_block[1:]):
        cut = positions[left]
        for size in (4, 6, 8, 5, 7):
            removal = _window(primary, cut, size)
            if removal:
                yield removal
        # The incoming job edge at left and outgoing edge at right can
        # transmit the critical path directly to a different machine.
        for op, direction in ((left, -1), (right, 1), (left, 1), (right, -1)):
            job = inst.job_ops[inst.job_of[op]]
            step = inst.step_of[op] + direction
            if not 0 <= step < len(job):
                continue
            linked = job[step]
            secondary = order[inst.machine_of[linked]]
            for first_size, other_size in ((2, 2), (3, 3), (4, 4)):
                first = _window(primary, cut, first_size)
                for other_cut in (positions[linked] - 1, positions[linked]):
                    second = _window(secondary, other_cut, other_size)
                    if first and second:
                        removals = first | second
                        if 4 <= len(removals) <= 8:
                            yield removals


def _incomparable_pairs(inst, base_arcs, deduced):
    """Bitset transitive closure of the surviving stabilized DAG."""
    guard_unsealed(inst)
    descendants = order_closure(inst, base_arcs.union(deduced))
    return tuple((min(u, v), max(u, v)) for seq in inst.machine_ops for u, v in combinations(seq, 2)
                 if is_unresolved(descendants, (u, v)))


def _admit(inst, full, removed, critical_block, schedule, max_checks, diag):
    guard_unsealed(inst)
    started = time.process_time()
    base = full - removed
    deadline = schedule.makespan - 1
    root = classical_fixpoint(inst, base, deadline)
    diag["fixpoint_calls"] += 1
    if root.infeasible:
        diag["closed_by_classical"] += 1
        reasons = diag["closure_reasons"]
        reasons[root.reason] = reasons.get(root.reason, 0) + 1
        return None
    pairs = _incomparable_pairs(inst, base, root.deduced_arcs)
    probes = {frozenset(): root}
    live = 0
    # At least one assignment of each of two incomparable pivots must survive.
    # A single closed orientation can be the short side of a genuine depth-2
    # proof. Cache both orientations for all arms, including every failed probe.
    if len(pairs) >= 2:
        removed_pairs = {(min(u, v), max(u, v)) for u, v in removed}
        for u, v in sorted(pairs, key=lambda pair: (pair not in removed_pairs, pair)):
            viable = False
            for arc in ((u, v), (v, u)):
                if len(probes) >= max_checks:
                    diag["eligibility_budget_exhausted"] += 1
                    return None
                key = frozenset((arc,))
                result = classical_fixpoint(inst, base | key, deadline)
                probes[key] = result
                diag["fixpoint_calls"] += 1
                if not result.infeasible:
                    viable = True
            if viable:
                live += 1
                if live == 2:
                    return RelaxedBlock(base, removed, critical_block, deadline, schedule,
                                        pairs, root, probes, time.process_time() - started)
    diag["insufficient_live_pairs"] += 1
    return None


def extract_incumbent_and_blocks(inst, time_limit_s=5.0, blocks_per_instance=16, max_checks=256):
    guard_unsealed(inst)
    if (time_limit_s <= 0 or not 1 <= blocks_per_instance <= 16
            or type(max_checks) is not int or not 1 <= max_checks <= 256):
        raise ValueError("invalid incumbent time, block count or check cap")
    started = time.process_time()
    wall_start = time.monotonic()
    diag = dict(requested_blocks_per_instance=blocks_per_instance,
                noncritical_incumbents=0, critical_blocks=0, candidates=0,
                duplicate_removals=0, closed_by_classical=0, closure_reasons={},
                insufficient_live_pairs=0, eligibility_budget_exhausted=0, fixpoint_calls=0,
                solver_wall_s=0.0, solver_cpu_s=0.0, solver_statuses=[])
    traces = []
    solver_allowance = time_limit_s
    for restart in range(3):
        if solver_allowance <= 0.01:
            break
        cpu_start = time.process_time()
        trace, status, elapsed = _incumbent_trace(inst, solver_allowance, restart)
        diag["solver_cpu_s"] += time.process_time() - cpu_start
        diag["solver_wall_s"] += elapsed
        diag["solver_statuses"].append(status)
        solver_allowance -= elapsed
        traces.extend(trace)

    # All restarts share one incumbent deadline. Only best witnesses can supply
    # blocks so every receipt can replay its guard and best_U - 1 together.
    best = min((s.makespan for s in traces), default=None)
    diag["incumbents"] = len(traces)
    diag["best_incumbent_makespan"] = best
    diag["incumbent_trace_summary"] = [traces[0].makespan if traces else None, best, len(traces)]
    selected = []
    accepted_blocks = set()
    accepted_removals = set()
    attempted = {}
    for schedule in traces:
        if schedule.makespan != best:
            continue
        order, full, critical = _critical_structure(inst, schedule)
        seen = attempted.setdefault(full, set())
        diag["critical_blocks"] += len(critical)
        if not critical:
            diag["noncritical_incumbents"] += 1
        for critical_block in critical:
            block = tuple(critical_block)
            if block in accepted_blocks:
                continue
            for removed in _removals(inst, order, block):
                if removed in seen or removed in accepted_removals:
                    diag["duplicate_removals"] += 1
                    continue
                seen.add(removed)
                diag["candidates"] += 1
                task = _admit(inst, full, removed, block, schedule, max_checks, diag)
                if task is not None:
                    accepted_blocks.add(block)
                    accepted_removals.add(removed)
                    selected.append(task)
                    break
            if len(selected) == blocks_per_instance:
                break
        if len(selected) == blocks_per_instance:
            break
    diag["extraction_complete"] = bool(traces)
    diag["distinct_critical_blocks_accepted"] = len(accepted_blocks)
    diag["surviving_distinct_blocks"] = len(accepted_blocks)
    diag["accepted"] = len(selected)
    diag["common_checks_per_accepted_block"] = [len(b.initial_probes) for b in selected]
    diag["eligibility_rejected"] = diag["insufficient_live_pairs"] + diag["eligibility_budget_exhausted"]
    diag["cpu_s"] = time.process_time() - started
    diag["wall_s"] = time.monotonic() - wall_start
    return ExtractionResult(tuple(selected), diag, tuple(traces))
