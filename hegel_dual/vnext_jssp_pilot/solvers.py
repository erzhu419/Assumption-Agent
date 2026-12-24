"""Five single-worker scheduling policies with the same blind input."""

from __future__ import annotations

import ctypes
from functools import cache
import hashlib
import math
import os
from pathlib import Path
import platform
import stat
import subprocess
import tempfile
import time

from .generator import JSSPInstance


os.environ.setdefault("JE_ARROW_MALLOC_CONF", "background_thread:false")

POLICIES = (
    "cpsat_default",
    "cpsat_mwkr_hint",
    "shifting_bottleneck",
    "critical_block_tabu",
    "shared_incumbent_portfolio",
)
_FLAGS = ("-O3", "-std=c++17", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror")
_VERIFY_RESERVE = 0.02
_HANDOFF_RESERVE = 0.001
_MIN_CPSAT_TIME = 0.005


@cache
def _native_runtime():
    """Publish a complete shared object keyed by source, compiler and flags."""
    source = Path(__file__).with_name("jssp_native.cpp").read_bytes()
    compiler = subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
    inputs = [source, compiler.encode(), *(flag.encode() for flag in _FLAGS)]
    key = hashlib.sha256(b"\0".join(inputs)).hexdigest()
    library = Path("/tmp") / f"hegel_dual_jssp_native_{key[:16]}.so"
    try:
        info = library.lstat()
    except FileNotFoundError:
        cached = False
        with tempfile.TemporaryDirectory(prefix="hegel_dual_jssp_", dir="/tmp") as tmp:
            output = Path(tmp) / library.name
            # Compile exactly the bytes that determined the cache key.
            subprocess.run(
                ["g++", *_FLAGS, "-x", "c++", "-", "-o", str(output)],
                input=source,
                check=True,
            )
            output.chmod(0o700)
            os.replace(output, library)
    else:
        cached = True
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
            raise PermissionError(f"Unsafe native library cache entry at {library}")

    native = ctypes.CDLL(str(library))
    integer = ctypes.c_int
    vector = ctypes.POINTER(integer)
    for function in (native.solve_shifting_bottleneck, native.solve_critical_block_tabu):
        function.argtypes = (
            integer, integer, vector, vector, integer, ctypes.c_double, ctypes.c_uint64,
            vector, vector, vector,
        )
        function.restype = integer
    return native, {
        "compiler_version": compiler,
        "compiler_flags": list(_FLAGS),
        "native_source_sha256": hashlib.sha256(source).hexdigest(),
        "native_cache_key": key,
        "native_binary_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "native_library_path": str(library),
        "native_cache_hit": cached,
    }


def load_common_runtime() -> dict:
    """Load common dependencies in the parent before starting any attempt."""
    os.environ.setdefault("JE_ARROW_MALLOC_CONF", "background_thread:false")
    import ortools
    from ortools.sat.python import cp_model

    _, metadata = _native_runtime()
    return {
        "python_version": platform.python_version(),
        "ortools_version": ortools.__version__,
        "cp_model_module": cp_model.__name__,
        **metadata,
    }


def solve_mwkr_dispatch(instance: JSSPInstance) -> dict:
    """Use MWKR within each Giffler-Thompson conflict set."""
    jobs = instance.jobs
    n, m = instance.num_jobs, instance.num_machines
    work = [sum(duration for _, duration in job) for job in jobs]
    next_op = [0] * n
    job_ready = [0] * n
    machine_ready = [0] * m
    starts = [[] for _ in jobs]
    orders = [[] for _ in range(m)]
    for _ in range(n * m):
        eligible = []
        for j, k in enumerate(next_op):
            if k < m:
                machine, duration = jobs[j][k]
                start = max(job_ready[j], machine_ready[machine])
                eligible.append((start + duration, machine, j, k, start))
        e_star, m_star, _, _, _ = min(eligible)
        _, start, j, k = min(
            (-work[j], start, j, k)
            for _, machine, j, k, start in eligible
            if machine == m_star and start < e_star
        )
        machine, duration = jobs[j][k]
        starts[j].append(start)
        orders[machine].append((j, k))
        job_ready[j] = machine_ready[machine] = start + duration
        next_op[j] += 1
        work[j] -= duration
    return {
        "starts": tuple(map(tuple, starts)),
        "machine_orders": tuple(map(tuple, orders)),
        "makespan": max(job_ready),
    }


def _pack_orders(instance, initial_schedule, buffer_type):
    """Validate all indices before passing an optional incumbent to C++."""
    if initial_schedule is None:
        return None
    orders = initial_schedule["machine_orders"]
    n, m = instance.num_jobs, instance.num_machines
    if len(orders) != m or any(len(row) != n for row in orders):
        raise ValueError("Invalid incumbent dimensions")
    operations = []
    for machine, row in enumerate(orders):
        for j, k in row:
            if (
                type(j) is not int or type(k) is not int
                or not 0 <= j < n or not 0 <= k < m
                or instance.jobs[j][k][0] != machine
            ):
                raise ValueError("Invalid incumbent operation")
            operations.append(j * m + k)
    if len(set(operations)) != n * m:
        raise ValueError("Duplicate incumbent operation")
    return buffer_type(*operations)


def _run_native(instance, symbol, cpu_budget_s, initial_schedule=None):
    deadline = time.process_time() + cpu_budget_s
    if not math.isfinite(cpu_budget_s):
        raise ValueError("Non-finite search budget")
    if cpu_budget_s <= 0:
        return None
    native, _ = _native_runtime()
    n, m = instance.num_jobs, instance.num_machines
    machines, durations = zip(*(op for job in instance.jobs for op in job))
    if sum(durations) >= 2**28 or instance.horizon >= 2**31:
        raise OverflowError("Instance exceeds native integer limits")
    buffer_type = ctypes.c_int * (n * m)
    initial = _pack_orders(instance, initial_schedule, buffer_type)
    starts, orders = buffer_type(), buffer_type()
    seed = int(instance.canonical_digest()[:16], 16)
    routes, lengths = buffer_type(*machines), buffer_type(*durations)
    solve = getattr(native, symbol)
    remaining = deadline - time.process_time()
    if remaining <= 0:
        return None
    makespan = solve(
        n, m, routes, lengths, instance.horizon, remaining, seed, initial, starts, orders,
    )
    if makespan < 0:
        raise RuntimeError(f"{symbol} returned error {makespan}")
    if makespan == 0:
        return None
    return {
        "starts": tuple(tuple(starts[j * m:(j + 1) * m]) for j in range(n)),
        "machine_orders": tuple(
            tuple(divmod(op, m) for op in orders[i * n:(i + 1) * n]) for i in range(m)
        ),
        "makespan": makespan,
    }


def solve_shifting_bottleneck(instance: JSSPInstance, cpu_budget_s: float) -> dict | None:
    """Return the best complete incumbent, including an over-horizon one."""
    return _run_native(instance, "solve_shifting_bottleneck", cpu_budget_s)


def solve_critical_block_tabu(
    instance: JSSPInstance, cpu_budget_s: float, initial_schedule: dict | None = None
) -> dict | None:
    """Start from the supplied machine orders when available."""
    return _run_native(instance, "solve_critical_block_tabu", cpu_budget_s, initial_schedule)


def _run_cpsat(
    instance: JSSPInstance, time_limit_s: float, hint_starts=None, hint_makespan=None
) -> dict | None:
    """Solve the bounded feasibility problem with no optimization objective."""
    if time_limit_s <= _MIN_CPSAT_TIME:
        return None
    deadline = time.process_time() + time_limit_s
    from ortools.sat.python import cp_model

    model = cp_model.CpModel()
    intervals = [[] for _ in range(instance.num_machines)]
    operations = [[] for _ in intervals]
    variables = []
    for j, job in enumerate(instance.jobs):
        row = []
        previous_end = None
        for k, (machine, duration) in enumerate(job):
            upper = instance.horizon - duration
            if upper < 0:
                return None
            start = model.NewIntVar(0, upper, f"s_{j}_{k}")
            row.append(start)
            # A fixed-size interval has an implicit end equal to start + size.
            interval = model.NewFixedSizeIntervalVar(start, duration, f"i_{j}_{k}")
            intervals[machine].append(interval)
            operations[machine].append((j, k))
            if previous_end is not None:
                model.Add(start >= previous_end)
            previous_end = start + duration
            if hint_starts is not None:
                hint_val = int(hint_starts[j][k])
                if hint_makespan is not None and hint_makespan > instance.horizon:
                    hint_val = (hint_val * instance.horizon) // int(hint_makespan)
                model.AddHint(start, min(upper, max(0, hint_val)))
        variables.append(row)
    for machine_intervals in intervals:
        model.AddNoOverlap(machine_intervals)

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 42
    solver.parameters.stop_after_first_solution = True
    remaining = deadline - time.process_time()
    if remaining <= _MIN_CPSAT_TIME:
        return None
    solver.parameters.max_time_in_seconds = remaining
    status = solver.Solve(model)
    if status in (cp_model.UNKNOWN, cp_model.INFEASIBLE):
        return None
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT returned {solver.StatusName(status)}: {model.Validate()}")
    starts = tuple(tuple(int(solver.Value(var)) for var in row) for row in variables)
    orders = tuple(
        tuple(sorted(ops, key=lambda op: (starts[op[0]][op[1]], *op))) for ops in operations
    )
    return {
        "starts": starts,
        "machine_orders": orders,
        "makespan": max(starts[j][-1] + job[-1][1] for j, job in enumerate(instance.jobs)),
    }


def solve_policy(policy_name: str, instance: JSSPInstance, cpu_cap_s: float) -> dict:
    """Run one policy. Only submit horizon-feasible candidates to the checker."""
    begin = time.process_time()
    if policy_name not in POLICIES:
        raise ValueError(f"Unknown policy {policy_name!r}")
    if not math.isfinite(cpu_cap_s) or cpu_cap_s <= 0:
        raise ValueError("Expected a positive finite CPU cap")

    def meets_horizon(candidate):
        return candidate is not None and candidate["makespan"] <= instance.horizon

    attempt_deadline = begin + cpu_cap_s - _VERIFY_RESERVE
    metadata = {}
    best = None
    if policy_name == "shifting_bottleneck":
        best = solve_shifting_bottleneck(instance, attempt_deadline - time.process_time())
    elif policy_name == "critical_block_tabu":
        best = solve_critical_block_tabu(instance, attempt_deadline - time.process_time())
    else:
        if policy_name == "cpsat_mwkr_hint":
            best = solve_mwkr_dispatch(instance)
        elif policy_name == "shared_incumbent_portfolio":
            sbp_deadline = min(attempt_deadline, begin + 0.05 * cpu_cap_s - _HANDOFF_RESERVE)
            tabu_deadline = min(attempt_deadline, begin + 0.25 * cpu_cap_s - _HANDOFF_RESERVE)
            best = solve_shifting_bottleneck(instance, sbp_deadline - time.process_time())
            if not meets_horizon(best):
                candidate = solve_critical_block_tabu(
                    instance, tabu_deadline - time.process_time(), initial_schedule=best
                )
                if candidate and (best is None or candidate["makespan"] < best["makespan"]):
                    best = candidate
            metadata["phase1_handoff_cpu_s"] = time.process_time() - begin
        if not meets_horizon(best):
            hints = best["starts"] if best else None
            hint_makespan = best["makespan"] if best else None
            remaining = attempt_deadline - time.process_time()
            if remaining > _MIN_CPSAT_TIME:
                best = _run_cpsat(
                    instance, remaining, hint_starts=hints, hint_makespan=hint_makespan
                ) or best

    schedule = None
    if meets_horizon(best):
        schedule = {"starts": best["starts"], "machine_orders": best["machine_orders"]}
    return {"schedule": schedule, "makespan": best["makespan"] if best else None, **metadata}
