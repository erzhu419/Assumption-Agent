"""Single-worker supervision, exact hindsight scoring and append-only pilot execution."""

from __future__ import annotations

import json
import math
import os
import resource
import select
import signal
import time
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

os.environ.setdefault("JE_ARROW_MALLOC_CONF", "background_thread:false")

from .checker import verify_jssp_schedule
from .generator import JSSPInstance, generate_ceiling_pilot_panel
from .solvers import POLICIES, load_common_runtime, solve_policy

BUDGETS = (2.0, 2.5)
MEMORY_LIMIT_BYTES = 2 * 1024**3
POLL_S = 0.010
CPU_GRACE_S = 0.05
_CLOCK_TICKS = os.sysconf("SC_CLK_TCK")
PASS = "PASS_TO_VNEXT_DESIGN_REVIEW"
PASS_INSTANCE_CONDITIONED_ONLY = "PASS_INSTANCE_CONDITIONED_ONLY"
STOP = "STOP_END_JSSP_DOMAIN_PROPOSAL"
_THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def _usage_cpu(usage):
    return usage.ru_utime + usage.ru_stime


@lru_cache(maxsize=1)
def prepare_common_runtime() -> dict:
    """Import once before forking. Include compiler subprocess CPU on cache misses."""
    os.environ.setdefault("JE_ARROW_MALLOC_CONF", "background_thread:false")
    start = time.monotonic()
    cpu = time.process_time()
    children = _usage_cpu(resource.getrusage(resource.RUSAGE_CHILDREN))
    previous = {name: os.environ.get(name) for name in _THREAD_ENV}
    os.environ.update(_THREAD_ENV)
    try:
        metadata = load_common_runtime()
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    child_cost = _usage_cpu(resource.getrusage(resource.RUSAGE_CHILDREN)) - children
    return {
        **metadata,
        "common_installation_cpu_s": time.process_time() - cpu + child_cost,
        "common_installation_wall_s": time.monotonic() - start,
    }


def _memory(pid):
    """Linux reports both values in KiB. A zombie has no resident pages."""
    values = {}
    with open(f"/proc/{pid}/status", "rb") as status:
        for line in status:
            if line.startswith((b"VmHWM:", b"VmRSS:")):
                name, size, unit = line.split()
                if unit != b"kB":
                    raise ValueError("unexpected /proc memory unit")
                values[name] = int(size) * 1024
    return values.get(b"VmRSS:", 0), values.get(b"VmHWM:", 0)


def _tree_resources(pid):
    # Sum per-process peaks conservatively. RSS and HWM describe the same pages.
    live = upper = ticks = 0
    pending = [pid]
    seen = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        try:
            with open(f"/proc/{current}/stat", "rb") as stat:
                # comm may contain spaces or ')'. State is field 3, utime/stime are 14/15.
                _, separator, rest = stat.read().rpartition(b")")
                fields = rest.split()
                if not separator or len(fields) < 13:
                    raise ValueError("incomplete process CPU accounting")
                ticks += int(fields[11]) + int(fields[12])
            rss, high = _memory(current)
            live += rss
            upper += max(rss, high)
            tasks = f"/proc/{current}/task"
            for tid in os.listdir(tasks):
                try:
                    with open(f"{tasks}/{tid}/children", "rb") as children:
                        pending.extend(map(int, children.read().split()))
                except (FileNotFoundError, ProcessLookupError):
                    continue  # A thread exited between listing and opening.
        except (FileNotFoundError, ProcessLookupError):
            continue
    # Even a PID that vanished before its stat read was an observed descendant.
    return live, upper, ticks / _CLOCK_TICKS, len(seen) > 1


def _child_attempt(instance, policy_name, cap):
    os.environ.update(_THREAD_ENV)
    t0 = time.process_time()
    clock0 = time.clock_gettime(time.CLOCK_PROCESS_CPUTIME_ID)
    result = {}
    try:
        candidate = solve_policy(policy_name, instance, cap)
        if "phase1_handoff_cpu_s" in candidate:
            result["phase1_handoff_cpu_s"] = candidate["phase1_handoff_cpu_s"]
        schedule = candidate["schedule"]
        if schedule is not None:
            check = verify_jssp_schedule(instance, schedule)
            result.update(verified_ok=check["ok"], check_reason=check["reason"],
                          check_cpu_s=check["check_cpu_s"], makespan=check["makespan"])
            if check["ok"]:
                result["schedule"] = schedule
        else:
            result["makespan"] = candidate.get("makespan")
    except Exception as exc:
        result["solver_error"] = f"{type(exc).__name__}: {exc}"[:1000]
    result["process_clock_cpu_s"] = time.clock_gettime(time.CLOCK_PROCESS_CPUTIME_ID) - clock0
    result["child_cpu_s"] = time.process_time() - t0
    result["child_vm_hwm_bytes"] = _memory("self")[1]
    return result


def _write_child(fd, instance, policy_name, cap):
    try:
        os.setpgid(0, 0)
        result = _child_attempt(instance, policy_name, cap)
        payload = json.dumps(result, separators=(",", ":"), allow_nan=False).encode()
        remaining = memoryview(payload)
        while remaining:
            remaining = remaining[os.write(fd, remaining):]
    except BaseException:
        os._exit(1)
    os._exit(0)


def _read_available(fd, buffer):
    while True:
        try:
            data = os.read(fd, 65536)
        except BlockingIOError:
            return
        if not data:
            return
        buffer.extend(data)


def _limit_outcome(peak, wall, cpu, cap):
    if peak > MEMORY_LIMIT_BYTES:
        return "MEMORY_LIMIT_EXCEEDED"
    if wall > 3 * cap:
        return "WALL_TIMEOUT"
    if cpu > cap:
        return "OVER_CPU_CAP"
    return None


def _supervise(pid, fd, start, cap):
    deadline = start + 3 * cap
    live_peak = upper_peak = 0
    live_tree_cpu_peak_s = 0.0
    unexpected_descendant = False
    buffer = bytearray()
    accounting_error = None
    try:
        try:
            os.setpgid(pid, pid)
        except ProcessLookupError:
            pass
        os.set_blocking(fd, False)
        while True:
            live, upper, tree_cpu, descendant = _tree_resources(pid)
            live_peak = max(live_peak, live)
            upper_peak = max(upper_peak, upper)
            live_tree_cpu_peak_s = max(live_tree_cpu_peak_s, tree_cpu)
            unexpected_descendant |= descendant
            if upper_peak > MEMORY_LIMIT_BYTES or live_tree_cpu_peak_s > cap + CPU_GRACE_S:
                break
            if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
                break
            delay = min(POLL_S, deadline - time.monotonic())
            if delay <= 0:
                break
            if select.select([fd], [], [], delay)[0]:
                _read_available(fd, buffer)
    except (OSError, ValueError) as exc:
        accounting_error = str(exc)
    finally:
        # The unreaped leader reserves its PID. Also clean up any surviving children.
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        _, status, usage = os.wait4(pid, 0)
        wall = time.monotonic() - start
        try:
            _read_available(fd, buffer)
        finally:
            os.close(fd)

    code = os.waitstatus_to_exitcode(status)
    # A completed check can be in the pipe even if the watchdog killed the writer.
    try:
        child = json.loads(buffer)
        if not isinstance(child, dict):
            raise ValueError("expected a child result object")
    except ValueError:
        child = {}
        if code == 0:
            accounting_error = accounting_error or "missing or malformed child result"
    peak = max(upper_peak, usage.ru_maxrss * 1024, child.get("child_vm_hwm_bytes", 0))
    rusage_cpu = _usage_cpu(usage)
    child_cpu = child.get("child_cpu_s")
    effective = max(child_cpu or 0.0, rusage_cpu, live_tree_cpu_peak_s)
    verified = child.get("verified_ok", False)
    invalid = "check_reason" in child and not verified
    if code == 0 and (not child.get("child_vm_hwm_bytes") or child_cpu is None):
        accounting_error = accounting_error or "incomplete child resource measurements"
    resource_error = accounting_error is not None or unexpected_descendant
    limit = _limit_outcome(peak, wall, effective, cap)
    if invalid:
        outcome = "INVALID_SCHEDULE"
    elif limit and code in (0, -signal.SIGKILL):
        outcome = limit
    elif resource_error or code != 0 or child.get("solver_error"):
        outcome = "SOLVER_ERROR"
    elif verified:
        outcome = "SOLVED"
    else:
        outcome = "NO_SOLUTION_IN_CAP"
    return {
        "solver_error": None, "makespan": None, "check_cpu_s": None, "check_reason": None,
        **child,
        "child_pid": pid, "exit_code": code, "outcome": outcome, "solved": outcome == "SOLVED",
        "verified_ok": verified, "verification_error": invalid,
        "resource_error": resource_error, "unexpected_descendant": unexpected_descendant,
        "limit_exceeded": limit is not None, "accounting_error": accounting_error,
        "child_cpu_s": child_cpu, "cpu_s": child_cpu, "child_rusage_cpu_s": rusage_cpu,
        "live_tree_cpu_peak_s": live_tree_cpu_peak_s,
        "effective_cpu_s": effective, "wall_s": wall, "peak_tree_rss_bytes": peak,
        "peak_live_rss_bytes": live_peak, "rusage_maxrss_bytes": usage.ru_maxrss * 1024,
    }


def run_single_attempt_isolated(instance: JSSPInstance, policy_name: str, cpu_cap_s: float) -> dict:
    """Fork once. A miss, crash, failed check or limit breach is a terminal observation."""
    if not math.isfinite(cpu_cap_s) or cpu_cap_s <= 0:
        raise ValueError("a positive finite CPU cap is required")
    prepare_common_runtime()
    identity = {"instance_id": instance.instance_id, "policy_name": policy_name, "cpu_cap_s": cpu_cap_s}
    start = time.monotonic()
    pipe = None
    try:
        pipe = os.pipe()
        read_fd, write_fd = pipe
        if len(os.listdir("/proc/self/task")) != 1:
            raise RuntimeError("the parent must have exactly one thread before fork")
        pid = os.fork()
    except (OSError, RuntimeError) as exc:
        if pipe is not None:
            for fd in pipe:
                os.close(fd)
        # No child ran. Explicitly mark the missing measurements and charge C.
        return {
            **identity, "outcome": "SOLVER_ERROR", "solved": False, "verified_ok": False,
            "resource_error": True, "accounting_error": str(exc), "child_pid": None,
            "child_cpu_s": None, "child_rusage_cpu_s": None, "effective_cpu_s": 0.0,
            "peak_tree_rss_bytes": 0, "wall_s": time.monotonic() - start, "check_cpu_s": None,
        }
    if pid == 0:
        os.close(read_fd)
        _write_child(write_fd, instance, policy_name, cpu_cap_s)
    os.close(write_fd)
    return {**identity, **_supervise(pid, read_fd, start, cpu_cap_s)}


_NS = 10**9
_BLOCKS = range(12)


class _Observation(NamedTuple):
    solved: int
    raw_ns: int
    work_ns: int


def _ns(seconds):
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("expected a finite nonnegative time")
    return round(Fraction(str(seconds)) * _NS)


def _p95(values):
    """Nearest rank, including the endpoint at exactly 5% of the cap."""
    return sorted(values)[(95 * len(values) - 1) // 100]


def _display(name, value):
    return {name: float(value), name + "_exact": str(value)}


def _cpu_stats(values):
    return {
        "total_ns": sum(values), "total_s": sum(values) / _NS,
        "mean_s": sum(values) / (len(values) * _NS),
        "p95_s": _p95(values) / _NS, "max_s": max(values) / _NS,
    }


def _utility(rows, cap, prefix=0):
    """One block or a panel with the total prefix charge across all blocks."""
    numerator = sum(2 * cap * row.solved - row.work_ns for row in rows) - prefix
    return Fraction(numerator, 2 * len(rows) * cap)


def _statistics(rows, cap, prefix=0):
    return {
        "solved": sum(row.solved for row in rows),
        **_display("mean_U", _utility(rows, cap, prefix)),
        "raw_cpu": _cpu_stats([row.raw_ns for row in rows]),
        "capped_cpu": _cpu_stats([row.work_ns for row in rows]),
    }


def _winners(scores):
    best = max(scores.values())
    return [policy for policy in POLICIES if scores[policy] == best]


def _oracle(blocks, baseline, best_solved, cap, winners, selections, unique, common):
    # The same fixed utility champion is used for every block comparison.
    reports = []
    positive = 0
    for b, rows in enumerate(blocks):
        fixed = baseline[b]
        gain = _utility(rows, cap, cap) - _utility(fixed, cap)
        extra = sum(row.solved for row in rows) - sum(row.solved for row in fixed)
        delta = sum(row.work_ns for row in rows) - sum(row.work_ns for row in fixed)
        positive += gain > 0
        reports.append({
            "block_index": b, **_statistics(rows, cap, cap), **_display("gain_U", gain),
            "h": extra, "delta_work_ns": delta, **_display("P_max_s", Fraction(2 * cap * extra - delta, _NS)),
            "selected": selections[b], "best_block_policies": winners[b],
        })
    all_rows = [row for group in blocks for row in group]
    all_fixed = [row for group in baseline for row in group]
    paid = cap * len(blocks)
    aggregate_gain = _utility(all_rows, cap, paid) - _utility(all_fixed, cap)
    solved_gain = sum(row.solved for row in all_rows) - best_solved
    # Gate 4 concerns policies uniquely best on distinct *blocks*. The uniform
    # per-block price shifts every policy's utility by the same amount.
    unique_by_block = sorted({group[0] for group in winners if len(group) == 1})
    gates = {
        "solved_gain_ge_5": solved_gain >= 5,
        "positive_paid_gain": aggregate_gain > 0,
        "positive_blocks_ge_6": positive >= 6,
        "unique_block_winners_ge_2": len(unique_by_block) >= 2,
        **common,
    }
    return {
        **_statistics(all_rows, cap, paid), "prefix_per_block_s": cap / _NS,
        "solved_gain": solved_gain, **_display("gain_U", aggregate_gain),
        "positive_blocks": positive, "blocks": reports,
        "unique_winning_strategies": sorted(unique), "unique_block_winners": unique_by_block,
        "gates": gates, "passed": all(gates.values()),
    }


def _valid_replay_schedule(schedule, makespan):
    """Check the structure and ordering available without the sealed instance."""
    if type(schedule) is not dict or set(schedule) != {"starts", "machine_orders"}:
        return False
    starts, orders = schedule["starts"], schedule["machine_orders"]
    if any(type(rows) not in (list, tuple) or not rows for rows in (starts, orders)):
        return False
    n, m = len(starts), len(orders)
    for row in starts:
        if (type(row) not in (list, tuple) or len(row) != m
                or any(type(t) is not int or t < 0 for t in row)
                or any(a >= b for a, b in zip(row, row[1:]))):
            return False
        if makespan is not None and (type(makespan) is not int or row[-1] >= makespan):
            return False
    seen = set()
    for order in orders:
        if type(order) not in (list, tuple) or len(order) != n:
            return False
        jobs = set()
        previous = -1
        for op in order:
            if type(op) not in (list, tuple) or len(op) != 2:
                return False
            j, k = op
            if (type(j) is not int or type(k) is not int or not 0 <= j < n or not 0 <= k < m
                    or j in jobs or (j, k) in seen or starts[j][k] <= previous):
                return False
            previous = starts[j][k]
            jobs.add(j)
            seen.add((j, k))
    return True


def _submitted(attempt):
    return (attempt["verified_ok"] or attempt.get("verification_error")
            or attempt["outcome"] == "INVALID_SCHEDULE"
            or any(attempt.get(k) is not None for k in ("check_reason", "check_cpu_s", "schedule")))


def _observation(attempt, cap):
    """Charge C on misses. A measured limit breach and an accounting error are distinct."""
    raw = _ns(attempt["effective_cpu_s"])
    verified = attempt["verified_ok"]
    checked = None
    if (verified is True and attempt["outcome"] != "INVALID_SCHEDULE" and attempt.get("check_reason") == "OK"
            and not attempt.get("verification_error") and attempt.get("check_cpu_s") is not None
            and _valid_replay_schedule(attempt.get("schedule"), attempt.get("makespan"))):
        checked = _ns(attempt["check_cpu_s"])
        if checked > raw:
            checked = None
    peak = attempt["peak_tree_rss_bytes"]
    child, usage, wall = attempt["child_cpu_s"], attempt["child_rusage_cpu_s"], attempt["wall_s"]
    tree = attempt.get("live_tree_cpu_peak_s", 0.0)
    # A hard kill can preclude a child message. wait4 still accounts for its CPU.
    killed = (attempt.get("exit_code") == -signal.SIGKILL
              and attempt["outcome"] in ("MEMORY_LIMIT_EXCEEDED", "WALL_TIMEOUT", "OVER_CPU_CAP"))
    if killed and child is None and not verified:
        child = 0
    if (not all(type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in (child, usage, tree, wall))
            or type(peak) is not int or peak <= 0 or type(verified) is not bool
            or any(type(attempt[k]) is not int or not 0 <= attempt[k] <= peak
                   for k in ("child_vm_hwm_bytes", "rusage_maxrss_bytes", "peak_live_rss_bytes")
                   if k in attempt)
            or (attempt.get("exit_code", 0) != 0 and not killed)
            or attempt["effective_cpu_s"] != max(child, usage, tree)
            or (_submitted(attempt) and checked is None)
            or any(attempt.get(k) for k in ("verification_error", "resource_error", "unexpected_descendant",
                                             "accounting_error", "solver_error"))):
        return _Observation(0, raw, cap), checked, True
    limit = _limit_outcome(peak, wall, attempt["effective_cpu_s"], cap / _NS)
    expected = limit or ("SOLVED" if verified else "NO_SOLUTION_IN_CAP")
    solved = expected == "SOLVED"
    if (attempt["outcome"] != expected or attempt["solved"] is not solved
            or ("limit_exceeded" in attempt and attempt["limit_exceeded"] is not (limit is not None))):
        return _Observation(0, raw, cap), checked, True
    return _Observation(int(solved), raw, raw if solved else cap), checked, False


def _evaluate_budget(attempts, seconds):
    cap = _ns(seconds)
    checks = []
    rejected = []
    errors = 0
    groups = [defaultdict(dict) for _ in _BLOCKS]
    for attempt in attempts:
        row, check, error = _observation(attempt, cap)
        groups[attempt["block_index"]][attempt["instance_id"]][attempt["policy_name"]] = row
        errors += error
        if check is not None:
            checks.append(check)
        elif _submitted(attempt):
            rejected.append({k: attempt.get(k) for k in (
                "instance_id", "block_index", "policy_name", "check_reason", "check_cpu_s", "makespan",
            )})
    p95 = _p95(checks) if checks else None
    common = {
        "no_verification_or_resource_errors": errors == 0,
        "complete_check_p95_le_5pct": p95 is not None and 20 * p95 <= cap,
    }
    fixed = {p: [[client[p] for client in block.values()] for block in groups] for p in POLICIES}
    panels = {p: [row for group in blocks for row in group] for p, blocks in fixed.items()}
    policies = {
        p: {
            **_statistics(panels[p], cap),
            "blocks": [{"block_index": b, **_statistics(fixed[p][b], cap)} for b in _BLOCKS],
        } for p in POLICIES
    }
    fixed_best = _winners({p: _utility(panels[p], cap) for p in POLICIES})
    solved_best = _winners({p: policies[p]["solved"] for p in POLICIES})
    best_solved = policies[solved_best[0]]["solved"]

    winners, per_block, per_client, client_choices = [], [], [], []
    client_unique = set()
    for b, block in enumerate(groups):
        leaders = _winners({p: _utility(fixed[p][b], cap) for p in POLICIES})
        winners.append(leaders)
        per_block.append(fixed[leaders[0]][b])
        choices, selected = {}, []
        for root, client in block.items():
            names = _winners({p: (r.solved, -r.work_ns) for p, r in client.items()})
            if len(names) == 1:
                client_unique.add(names[0])
            choices[root] = names[0]
            selected.append(client[names[0]])
        per_client.append(selected)
        client_choices.append(choices)

    baseline = fixed[fixed_best[0]]
    client = _oracle(per_client, baseline, best_solved, cap, winners, client_choices, client_unique, common)
    constant = _oracle(per_block, baseline, best_solved, cap, winners, [w[0] for w in winners],
                       {w[0] for w in winners if len(w) == 1}, common)
    failed = [name for name, passed in common.items() if not passed]
    for label, oracle in (("per_client_oracle", client), ("block_constant_oracle", constant)):
        failed.extend(f"{label}/{name}" for name, passed in oracle["gates"].items()
                      if not passed and name not in common)
    return {
        "cpu_cap_s": seconds, "attempt_count": len(attempts),
        "outcome_counts": dict(Counter(a["outcome"] for a in attempts)),
        "policies": policies, "best_fixed_solved": best_solved,
        "best_fixed_solved_policies": solved_best, "best_fixed_utility_policies": fixed_best,
        "utility_baseline": fixed_best[0], "per_client_oracle": client, "block_constant_oracle": constant,
        "submitted_candidate_count": len(checks) + len(rejected), "valid_return_count": len(checks),
        "rejected_candidate_count": len(rejected), "rejected_candidates": rejected,
        "check_count": len(checks), "check_p95_cpu_s": p95 / _NS if checks else None,
        "check_limit_cpu_s": seconds / 20, "error_count": errors,
        "gates": {g: ok and constant["gates"][g] for g, ok in client["gates"].items()},
        "failed_gates": failed, "passed": not failed,
    }


def evaluate_pilot_results(attempts) -> dict:
    """Score the two complete passes. Ties use frozen policy order, never execution order."""
    by_budget = {cap: [] for cap in BUDGETS}
    roots = {}
    seen = set()
    try:
        for row in attempts:
            cap, policy = row["cpu_cap_s"], row["policy_name"]
            instance_id, b = row["instance_id"], row["block_index"]
            key = (cap, policy, instance_id)
            if (cap not in by_budget or policy not in POLICIES or type(b) is not int or b not in _BLOCKS
                    or not isinstance(instance_id, str) or not instance_id or key in seen
                    or roots.setdefault(instance_id, b) != b):
                raise ValueError("unknown, duplicate or inconsistent attempt")
            seen.add(key)
            by_budget[cap].append(row)
        if (Counter(roots.values()) != {b: 8 for b in _BLOCKS}
                or len(seen) != len(roots) * len(POLICIES) * len(BUDGETS)):
            raise ValueError("incomplete attempt matrix")
        budgets = {str(cap): _evaluate_budget(group, cap) for cap, group in by_budget.items()}
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        return {"verdict": STOP, "failed_gates": ["no_verification_or_resource_errors"],
                "per_client_passed_both_budgets": False, "block_constant_passed_both_budgets": False,
                "accounting_error": str(exc), "budgets": {}}
    failures = [f"{cap}/{gate}" for cap, report in budgets.items() for gate in report["failed_gates"]]
    client = all(report["per_client_oracle"]["passed"] for report in budgets.values())
    constant = all(report["block_constant_oracle"]["passed"] for report in budgets.values())
    # Gates 5 and 6 are shared. A failure of either also fails the per-client oracle.
    verdict = STOP
    if client:
        verdict = PASS if constant else PASS_INSTANCE_CONDITIONED_ONLY
    return {
        "verdict": verdict, "per_client_passed_both_budgets": client,
        "block_constant_passed_both_budgets": constant, "failed_gates": failures, "budgets": budgets,
    }


def policy_order(root_index):
    """Rotate the first policy by one position per root in each pass."""
    return tuple(POLICIES[(root_index + k) % len(POLICIES)] for k in range(len(POLICIES)))


def _save_once(path, data):
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())


def run_ceiling_pilot(output_dir: str | Path) -> dict:
    """Run the frozen panel once, reserving all exposed roots before the first attempt."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    ledger = directory / "pilot_exposure_ledger.json"
    log = directory / "attempts.jsonl"
    summary = directory / "summary.json"
    if any(path.exists() for path in (ledger, log, summary)):
        raise FileExistsError("refusing to replace or resume a pilot run")
    runtime = prepare_common_runtime()
    if runtime["ortools_version"] != "9.14.6206" or runtime["compiler_version"].split()[-1] != "11.4.0":
        raise RuntimeError("the installed runtime differs from the frozen pilot versions")
    panel = generate_ceiling_pilot_panel()
    _save_once(ledger, panel["exposure_ledger"])
    fd = os.open(log, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_APPEND, 0o600)
    try:
        for cap in BUDGETS:
            for index, record in enumerate(panel["records"]):
                sealed = record["evaluator_sealed"]
                for policy in policy_order(index):
                    attempt = run_single_attempt_isolated(record["learner_view"], policy, cap)
                    attempt.update(root_index=index, block_index=sealed["block_index"],
                                   block_id=sealed["block_id"], slot=sealed["slot"])
                    line = json.dumps(attempt, separators=(",", ":"), allow_nan=False).encode() + b"\n"
                    if os.write(fd, line) != len(line):
                        raise OSError("incomplete attempt write")
                    os.fsync(fd)
    finally:
        os.close(fd)
    # Later forks must not inherit an accumulating history of prior schedules.
    with log.open(encoding="utf-8") as stream:
        attempts = [json.loads(line) for line in stream]
    metadata = {k: v for k, v in panel.items() if k not in {"records", "exposure_ledger"}}
    report = {
        **metadata, **runtime, "policies": list(POLICIES), "memory_limit_bytes": MEMORY_LIMIT_BYTES,
        "attempt_count": len(attempts), **evaluate_pilot_results(attempts),
    }
    _save_once(summary, report)
    return report
