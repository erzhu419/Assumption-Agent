"""Independent exact integer verification for complete job-shop schedules."""

from __future__ import annotations

import time

from .generator import JSSPInstance


def _vector(value, size: int) -> bool:
    return (type(value) is tuple or type(value) is list) and len(value) == size


def _check(instance: JSSPInstance, schedule: dict) -> tuple[str, int | None]:
    if type(instance) is not JSSPInstance:
        return "INVALID_INSTANCE", None
    # A frozen dataclass can still be constructed without validation or mutated.
    # Reapply the full instance contract before trusting dimensions or durations.
    try:
        JSSPInstance.__post_init__(instance)
    except (AttributeError, ValueError):
        return "INVALID_INSTANCE", None
    if (
        type(schedule) is not dict
        or any(type(key) is not str for key in schedule)
        or set(schedule.keys()) != {"starts", "machine_orders"}
    ):
        return "INVALID_SCHEDULE_FORMAT", None
    starts = schedule["starts"]
    orders = schedule["machine_orders"]
    jobs, machines = instance.num_jobs, instance.num_machines
    if not _vector(starts, jobs) or any(not _vector(row, machines) for row in starts):
        return "STARTS_SHAPE", None

    pending = [set() for _ in range(machines)]
    ends = []
    for j, job in enumerate(instance.jobs):
        row = []
        for k, (machine, duration) in enumerate(job):
            start = starts[j][k]
            if type(start) is not int:
                return "START_NOT_INT", None
            if start < 0:
                return "NEGATIVE_START", None
            pending[machine].add((j, k))
            row.append(start + duration)
        ends.append(row)
    makespan = max(map(max, ends))

    if not _vector(orders, machines):
        return "MACHINE_ORDERS_SHAPE", makespan
    for machine, order in enumerate(orders):
        if not _vector(order, jobs):
            return "MACHINE_ORDER_LENGTH", makespan
        for op in order:
            if not _vector(op, 2):
                return "OPERATION_SHAPE", makespan
            j, k = op
            if type(j) is not int or type(k) is not int:
                return "OPERATION_INDEX_NOT_INT", makespan
            if not (0 <= j < jobs and 0 <= k < machines):
                return "OPERATION_OUT_OF_RANGE", makespan
            if instance.jobs[j][k][0] != machine:
                return "WRONG_MACHINE", makespan
            if (j, k) not in pending[machine]:
                return "DUPLICATE_OPERATION", makespan
            pending[machine].remove((j, k))
        if pending[machine]:
            return "MISSING_OPERATION", makespan

    for j in range(jobs):
        for k in range(1, machines):
            if starts[j][k] < ends[j][k - 1]:
                return "JOB_PRECEDENCE", makespan
    for order in orders:
        previous_end = 0
        for j, k in order:
            if starts[j][k] < previous_end:
                return "MACHINE_OVERLAP", makespan
            previous_end = ends[j][k]
    if makespan > instance.horizon:
        return "HORIZON_EXCEEDED", makespan
    return "OK", makespan


def verify_jssp_schedule(instance: JSSPInstance, schedule: dict) -> dict:
    """Accept only starts and machine orders and recompute the makespan."""
    started = time.process_time()
    try:
        reason, makespan = _check(instance, schedule)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        reason, makespan = "MALFORMED_INPUT", None
    return {
        "ok": reason == "OK", "reason": reason, "makespan": makespan,
        "check_cpu_s": time.process_time() - started,
    }
