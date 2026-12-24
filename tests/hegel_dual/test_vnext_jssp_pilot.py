"""Offline pilot tests. Every generated root uses the disjoint canary seed."""

from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from itertools import chain, count, product
import json
from multiprocessing import get_context
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from hegel_dual.vnext_jssp_pilot import runner, solvers
from hegel_dual.vnext_jssp_pilot.checker import verify_jssp_schedule
from hegel_dual.vnext_jssp_pilot.generator import (
    DURATION_LAWS, ROUTING_LAWS, JSSPInstance, derive_substream_seed,
    generate_ceiling_pilot_panel, generate_pilot_record,
)


CANARY_SEED = "disjoint-canary-not-pilot-v1"


def _schedule(candidate):
    return {key: candidate[key] for key in ("starts", "machine_orders")}


def test_seed_frames_are_utf8_byte_lengths():
    frames = b"2:ns|2:v1|3:a|b|2:12|2:\xc2\xa3|28:disjoint-canary-not-pilot-v1"
    seed = derive_substream_seed(CANARY_SEED, "a|b", 12, "\u00a3", namespace="ns", version="v1")
    assert seed == sha256(frames).hexdigest()


def _reference_bounds(jobs):
    """Reconstruct releases from completed operations and machine history."""
    machines = range(len(jobs[0]))
    loads = [sum(dict(job)[m] for job in jobs) for m in machines]
    lower = max(*loads, *(sum(dict(job).values()) for job in jobs))
    available = dict.fromkeys(machines, 0)
    finished = {}
    pending = {(j, k) for j in range(len(jobs)) for k in machines}
    while pending:
        end, j, k, machine = min(
            (max(available[m], finished.get((j, k - 1), 0)) + d, j, k, m)
            for j, k in pending if k == 0 or (j, k - 1) in finished
            for m, d in [jobs[j][k]]
        )
        pending.remove((j, k))
        available[machine] = finished[j, k] = end
    return lower, max(finished.values())


def _duration_draws(block_id, slot):
    seed = bytes.fromhex(derive_substream_seed(CANARY_SEED, block_id, slot, "duration"))
    for index in count():
        value = int(sha256(seed + index.to_bytes(8, "big")).hexdigest(), 16)
        if value < (2**256 // 99) * 99:
            yield 1 + value % 99


def test_factorial_panel_replay_and_exposure():
    kwargs = dict(master_seed=CANARY_SEED, num_jobs=8, num_machines=6)
    panel = generate_ceiling_pilot_panel(**kwargs)
    replay = generate_ceiling_pilot_panel(**kwargs)
    assert panel["setup_cpu_s"] >= 0 and panel["setup_wall_s"] >= 0
    assert panel["panel_digest"] == replay["panel_digest"]
    assert panel["records"] == replay["records"]
    assert panel["records"][0] == generate_pilot_record(**kwargs)
    ledger = panel["exposure_ledger"]
    assert len(panel["records"]) == len(ledger) == len({e["instance_id"] for e in ledger}) == 96
    with pytest.raises(TypeError):
        ledger[0]["eligible_for_future_evidence"] = True

    blocks = list(product(ROUTING_LAWS, DURATION_LAWS, (0, 1)))
    bottlenecks, bidirectional = {}, set()
    forward = [0, 0, 1, 1, 2, 2]
    for index, (record, entry) in enumerate(zip(panel["records"], ledger)):
        block, slot = divmod(index, 8)
        instance, meta = record["learner_view"], record["evaluator_sealed"]
        assert type(instance) is JSSPInstance
        assert set(vars(instance)) == {"instance_id", "num_jobs", "num_machines", "horizon", "jobs"}
        assert (meta["block_index"], meta["slot"]) == (block, slot)
        law, duration, rep = blocks[block]
        assert (meta["routing_law"], meta["duration_law"], meta["replicate"]) == (law, duration, rep)
        identifier = derive_substream_seed(CANARY_SEED, meta["block_id"], slot, "instance_id")
        assert instance.instance_id == entry["instance_id"] == f"jssp-{identifier[:16]}"
        assert entry["eligible_for_future_evidence"] is False
        assert entry["semantic_digest"] == meta["semantic_digest"] == instance.canonical_digest()
        content = json.dumps((8, 6, instance.horizon, instance.jobs), separators=(",", ":"))
        assert instance.canonical_digest() == sha256(content.encode()).hexdigest()
        renamed = replace(instance, instance_id="renamed")
        assert renamed.canonical_digest() == instance.canonical_digest()
        assert renamed.full_digest() != instance.full_digest() == entry["full_digest"]

        doubled = meta["bottleneck_machines"]
        assert bottlenecks.setdefault(block, doubled) == doubled
        assert len(set(doubled)) == len(doubled) == (3 if duration == "BOTTLENECK_2X" else 0)
        assert set(doubled) <= set(range(6))
        for job in instance.jobs:
            assert sorted(m for m, _ in job) == list(range(6))
            stages = [m // 2 for m, _ in job]
            if law == "STAGE_FORWARD":
                assert stages == forward
            elif law == "STAGE_BIDIR":
                assert stages in (forward, forward[::-1])
                bidirectional.add(stages[0])
        draws = _duration_draws(meta["block_id"], slot)
        for machine, actual in chain.from_iterable(instance.jobs):
            assert actual == next(draws) * (2 if machine in doubled else 1)
        lower, reference = _reference_bounds(instance.jobs)
        assert (meta["L"], meta["R"]) == (lower, reference)
        assert instance.horizon == meta["H"] == (lower + reference) // 2
    assert bidirectional == {0, 2}


@pytest.fixture
def unit_flow_shop():
    job = tuple((m, 1) for m in range(4))
    instance = JSSPInstance("unit", 5, 4, 8, (job,) * 5)
    starts = [[j + k for k in range(4)] for j in range(5)]
    orders = [[(j, m) for j in range(5)] for m in range(4)]
    return instance, {"starts": starts, "machine_orders": orders}


def test_checker_exact_horizon_and_structure(unit_flow_shop):
    instance, schedule = unit_flow_shop
    result = verify_jssp_schedule(instance, schedule)
    assert result["ok"] and result["makespan"] == 8 and result["check_cpu_s"] >= 0
    late = verify_jssp_schedule(replace(instance, horizon=7), schedule)
    assert not late["ok"] and late["makespan"] == 8 and late["reason"] == "HORIZON_EXCEEDED"
    for malformed in (None, {}, [], {"starts": schedule["starts"]}, {**schedule, "makespan": 8},
                      {**schedule, "makespan": 1}, {**schedule, "unused": None}):
        assert not verify_jssp_schedule(instance, malformed)["ok"]
    for key, rows in schedule.items():
        for bad in (rows[:-1], rows + rows[:1], [rows[0][:-1], *rows[1:]], [None, *rows[1:]]):
            assert not verify_jssp_schedule(instance, {**schedule, key: bad})["ok"]


@pytest.mark.parametrize("field,bad", [
    ("num_jobs", True), ("num_jobs", 0), ("num_machines", 2.0), ("num_machines", -1),
    ("horizon", False), ("horizon", 2.0), ("horizon", -1),
    ("jobs", [((0, 1), (1, 1))]), ("jobs", ([(0, 1), (1, 1)],)),
    ("jobs", ()), ("jobs", (((0, 1),),)), ("jobs", (([0, 1], (1, 1)),)),
    ("jobs", (((0, 1, 1), (1, 1)),)), ("jobs", (((0, 1), (0, 1)),)),
    ("jobs", (((0, 1), (2, 1)),)), ("jobs", (((False, 1), (1, 1)),)),
    *(("jobs", (((0, 1), (1, duration)),)) for duration in (True, 1.0, 0, -1)),
])
def test_checker_revalidates_instance(field, bad):
    instance = JSSPInstance("pair", 1, 2, 2, (((0, 1), (1, 1)),))
    schedule = {"starts": [[0, 1]], "machine_orders": [[(0, 0)], [(0, 1)]]}
    assert verify_jssp_schedule(instance, schedule)["ok"]
    object.__setattr__(instance, field, bad)
    result = verify_jssp_schedule(instance, schedule)
    assert not result["ok"] and result["reason"] == "INVALID_INSTANCE"


@pytest.mark.parametrize("key,row,column,value,reason", [
    ("starts", 0, 0, False, "START_NOT_INT"),
    ("starts", 0, 0, 0.0, "START_NOT_INT"),
    ("starts", 0, 0, -1, "NEGATIVE_START"),
    ("starts", 0, 1, 0, "JOB_PRECEDENCE"),
    ("starts", 1, 0, 0, "MACHINE_OVERLAP"),
    ("machine_orders", 0, 0, (1, 0), "DUPLICATE_OPERATION"),
    ("machine_orders", 0, 0, (0, 1), "WRONG_MACHINE"),
    ("machine_orders", 0, 0, (False, 0), "OPERATION_INDEX_NOT_INT"),
    ("machine_orders", 0, 0, (0, 0.0), "OPERATION_INDEX_NOT_INT"),
    ("machine_orders", 0, 0, (-1, 0), "OPERATION_OUT_OF_RANGE"),
    ("machine_orders", 0, 0, (0,), "OPERATION_SHAPE"),
])
def test_checker_rejects_corruption(unit_flow_shop, key, row, column, value, reason):
    instance, schedule = unit_flow_shop
    schedule[key][row][column] = value
    result = verify_jssp_schedule(instance, schedule)
    assert not result["ok"] and result["reason"] == reason and result["check_cpu_s"] >= 0


def test_installation_disclosure():
    info = runner.prepare_common_runtime()
    source = Path(solvers.__file__).with_name("jssp_native.cpp")
    digest = sha256(source.read_bytes()).hexdigest()
    assert info["native_source_sha256"] == digest
    inputs = [source.read_bytes(), info["compiler_version"].encode(),
              *(flag.encode() for flag in info["compiler_flags"])]
    key = sha256(b"\0".join(inputs)).hexdigest()
    assert info["native_cache_key"] == key
    assert info["native_library_path"] == f"/tmp/hegel_dual_jssp_native_{key[:16]}.so"
    assert info["native_binary_sha256"] == sha256(Path(info["native_library_path"]).read_bytes()).hexdigest()
    assert info["ortools_version"] == "9.14.6206" and info["compiler_version"].endswith("11.4.0")
    assert info["compiler_flags"] == ["-O3", "-std=c++17", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror"]
    assert info["common_installation_cpu_s"] >= 0 and info["common_installation_wall_s"] >= 0
    assert runner.prepare_common_runtime() == info


def test_sbp_restart_slack_is_exact_at_all_percentages():
    source = Path(solvers.__file__).with_name("jssp_native.cpp")
    cases = product((99, 100, 999, 2_000_000_000), range(1, 6))
    checks = [f"static_assert(restart_slack({high}, {p}) == {high * (1 + p % 5) // 100});"
              for high, p in cases]
    subprocess.run(["g++", "-std=c++17", "-fsyntax-only", "-include", str(source), "-x", "c++", "-"],
                   input="\n".join(checks), text=True, check=True)


def test_fresh_runtime_has_one_thread_after_ortools_import():
    env = os.environ.copy()
    env.pop("JE_ARROW_MALLOC_CONF", None)
    subprocess.run([sys.executable, "-W", "error", "-c", """
import os
from hegel_dual.vnext_jssp_pilot.runner import prepare_common_runtime
assert os.environ["JE_ARROW_MALLOC_CONF"] == "background_thread:false"
prepare_common_runtime()
assert os.environ["JE_ARROW_MALLOC_CONF"] == "background_thread:false"
assert len(os.listdir("/proc/self/task")) == 1
"""], env=env, check=True)


@pytest.fixture(scope="module")
def fork_parent():
    # Pytest plugins can initialize a NumPy thread pool before test collection.
    # Spawn one clean supervisor so every real fork exercises the production guard.
    with get_context("spawn").Pool(1) as pool:
        yield pool


def _with_patch(scenario, *args):
    with pytest.MonkeyPatch.context() as patch:
        scenario(patch, *args)


def _multithreaded_parent_is_denied_before_every_fork(monkeypatch, unit_flow_shop):
    runner.prepare_common_runtime()
    assert len(os.listdir("/proc/self/task")) == 1

    def unsafe_fork():
        raise AssertionError("unsafe fork")

    monkeypatch.setattr(os, "fork", unsafe_fork)
    stop = threading.Event()
    thread = threading.Thread(target=stop.wait)
    thread.start()
    try:
        for policy in solvers.POLICIES[:2]:
            row = runner.run_single_attempt_isolated(unit_flow_shop[0], policy, 0.1)
            assert row["resource_error"] and row["child_pid"] is None
            assert "one thread" in row["accounting_error"]
    finally:
        stop.set()
        thread.join()


@pytest.mark.parametrize("jobs,machines", [(5, 4), (8, 6)])
def test_all_five_solvers_improve_mwkr(jobs, machines):
    runner.prepare_common_runtime()
    instance = generate_pilot_record(master_seed=CANARY_SEED, slot=1, num_jobs=jobs,
                                     num_machines=machines)["learner_view"]
    baseline = solvers.solve_mwkr_dispatch(instance)
    relaxed = replace(instance, horizon=baseline["makespan"])
    assert verify_jssp_schedule(relaxed, _schedule(baseline))["ok"]
    assert solvers.solve_critical_block_tabu(relaxed, 0.04) == baseline
    assert baseline["makespan"] > instance.horizon
    for policy in solvers.POLICIES:
        t0 = time.process_time()
        result = solvers.solve_policy(policy, instance, 0.5)
        assert time.process_time() - t0 < 0.5
        checked = verify_jssp_schedule(instance, result["schedule"])
        assert checked["ok"] and checked["makespan"] == result["makespan"] <= instance.horizon

    # An impossible horizon exercises restarts, budget expiry and over-H handoff.
    tight = replace(instance, horizon=1)
    sbp = solvers.solve_shifting_bottleneck(tight, 0.04)
    tabu = solvers.solve_critical_block_tabu(tight, 0.04, initial_schedule=sbp)
    assert tabu["makespan"] <= sbp["makespan"] < baseline["makespan"]
    for incumbent in (sbp, tabu):
        checked = verify_jssp_schedule(relaxed, _schedule(incumbent))
        assert checked["ok"] and checked["makespan"] == incumbent["makespan"]
    for policy in solvers.POLICIES:
        assert solvers.solve_policy(policy, tight, 0.06)["schedule"] is None


def test_active_mwkr_respects_conflict_set_and_remaining_work():
    # Global MWKR would reserve machine 0 at time 1 and delay job 0 until time 4.
    instance = JSSPInstance("cross", 2, 2, 4, (((0, 1), (1, 1)), ((1, 1), (0, 3))))
    result = solvers.solve_mwkr_dispatch(instance)
    assert result["starts"] == ((0, 1), (0, 1))
    assert result["makespan"] == 4
    # Job 1 has more work and is in the conflict set despite finishing later.
    same = replace(instance, horizon=9, jobs=(((0, 1), (1, 1)), ((0, 3), (1, 5))))
    assert solvers.solve_mwkr_dispatch(same)["starts"] == ((3, 8), (0, 3))


@pytest.mark.parametrize("makespan,expected", [
    (None, [0, 7, 5, 7]), (8, [0, 7, 5, 7]), (16, [0, 7, 2, 3]),
])
def test_dispatch_ties_and_scaled_feasibility_hints(monkeypatch, unit_flow_shop, makespan, expected):
    runner.prepare_common_runtime()
    from ortools.sat.python import cp_model

    instance, _ = unit_flow_shop
    dispatch = solvers.solve_mwkr_dispatch(instance)
    assert dispatch["starts"] == tuple(tuple(j + k for k in range(4)) for j in range(5))
    original = cp_model.CpSolver.Solve
    calls = []

    def inspect(self, model):
        proto = model.Proto()
        assert not proto.HasField("objective")
        assert list(proto.solution_hint.values) == expected * 5
        assert self.parameters.num_search_workers == 1 and self.parameters.random_seed == 42
        assert self.parameters.stop_after_first_solution
        calls.append(1)
        return original(self, model)

    monkeypatch.setattr(cp_model.CpSolver, "Solve", inspect)
    result = solvers._run_cpsat(instance, 0.25, [[-8, 50, 5, 7]] * 5, hint_makespan=makespan)
    assert verify_jssp_schedule(instance, _schedule(result))["ok"]
    assert solvers.solve_policy("cpsat_mwkr_hint", instance, 0.25)["makespan"] == 8
    assert calls == [1]


def test_mwkr_forwards_makespan_and_charges_dispatch(monkeypatch, unit_flow_shop):
    instance, schedule = unit_flow_shop
    clock = [1.0]
    monkeypatch.setattr(solvers.time, "process_time", lambda: clock[0])

    def dispatch(root):
        clock[0] += 0.05
        return {**schedule, "makespan": 11}

    def cpsat(root, remaining, hint_starts, hint_makespan):
        assert root is instance and remaining == pytest.approx(0.13)
        assert hint_starts is schedule["starts"] and hint_makespan == 11
        return {**schedule, "makespan": 8}

    monkeypatch.setattr(solvers, "solve_mwkr_dispatch", dispatch)
    monkeypatch.setattr(solvers, "_run_cpsat", cpsat)
    assert solvers.solve_policy("cpsat_mwkr_hint", instance, 0.2)["schedule"] == schedule
    assert solvers.solve_policy("cpsat_mwkr_hint", instance, 0.07)["schedule"] is None


@pytest.mark.parametrize("policy", ["shifting_bottleneck", "critical_block_tabu"])
def test_native_budget_includes_setup_and_seed(monkeypatch, unit_flow_shop, policy):
    instance, _ = unit_flow_shop
    clock = [10.0]
    calls = []
    monkeypatch.setattr(solvers.time, "process_time", lambda: clock[0])

    def native(jobs, machines, routes, durations, horizon, remaining, seed, initial, starts, orders):
        calls.append((remaining, seed))
        return 0

    def load():
        clock[0] += 0.03
        return SimpleNamespace(**{"solve_" + policy: native}), {}

    monkeypatch.setattr(solvers, "_native_runtime", load)
    for cap in (0.2, 0.04):
        assert solvers.solve_policy(policy, instance, cap)["schedule"] is None
    assert calls == [(pytest.approx(0.15), int(instance.canonical_digest()[:16], 16))]


def test_cpsat_skips_exhausted_search_and_subtracts_model_cpu(monkeypatch, unit_flow_shop):
    runner.prepare_common_runtime()
    from ortools.sat.python import cp_model

    instance, _ = unit_flow_shop
    clock = [0.0]
    calls = []
    monkeypatch.setattr(solvers.time, "process_time", lambda: clock[0])
    original = cp_model.CpModel

    def build():
        clock[0] += 0.005
        return original()

    def solve(self, model):
        calls.append(self.parameters.max_time_in_seconds)
        return cp_model.UNKNOWN

    monkeypatch.setattr(cp_model, "CpModel", build)
    monkeypatch.setattr(cp_model.CpSolver, "Solve", solve)
    for seconds in (-0.1, 0.0, 0.005):
        assert solvers._run_cpsat(instance, seconds) is None
    assert clock[0] == 0.0
    assert solvers._run_cpsat(instance, 0.010) is None
    assert calls == []
    assert solvers._run_cpsat(instance, 0.1) is None
    assert calls == [pytest.approx(0.095)]


def test_portfolio_budgets_and_incumbent(monkeypatch, unit_flow_shop):
    instance, schedule = unit_flow_shop
    first = {**schedule, "makespan": 15}
    improved = {"starts": [[s + 1 for s in row] for row in schedule["starts"]], "makespan": 9}
    clock = [10.0]
    monkeypatch.setattr(solvers.time, "process_time", lambda: clock[0])

    def sbp(root, budget):
        assert root is instance and budget == pytest.approx(0.099)
        clock[0] += 0.08
        return first

    def tabu(root, budget, initial_schedule):
        assert root is instance and budget == pytest.approx(0.419) and initial_schedule is first
        clock[0] += 0.4
        return improved

    def cpsat(root, budget, hint_starts, hint_makespan):
        assert root is instance and budget == pytest.approx(1.5)
        assert hint_starts is improved["starts"] and hint_makespan == 9
        return {**schedule, "makespan": 8}

    monkeypatch.setattr(solvers, "solve_shifting_bottleneck", sbp)
    monkeypatch.setattr(solvers, "solve_critical_block_tabu", tabu)
    monkeypatch.setattr(solvers, "_run_cpsat", cpsat)
    result = solvers.solve_policy("shared_incumbent_portfolio", instance, 2.0)
    assert result["schedule"] == schedule and result["phase1_handoff_cpu_s"] == pytest.approx(0.48)


def _assert_measured(row):
    assert row["child_pid"] != os.getpid() and row["exit_code"] == 0
    assert 0 < row["child_cpu_s"] and 0 < row["child_rusage_cpu_s"]
    assert row["effective_cpu_s"] == max(row["child_cpu_s"], row["child_rusage_cpu_s"],
                                        row["live_tree_cpu_peak_s"])
    assert 0 < row["process_clock_cpu_s"] <= row["child_cpu_s"]
    assert 0 < row["wall_s"] <= 3 * row["cpu_cap_s"]
    assert 0 < row["child_vm_hwm_bytes"] <= row["peak_tree_rss_bytes"] < 2**31
    assert not row["accounting_error"] and not row["resource_error"] and not row["unexpected_descendant"]


def _forks_have_independent_state_and_high_water_marks(monkeypatch, unit_flow_shop):
    instance, schedule = unit_flow_shop
    state = []

    def fake(name, root, cap):
        assert os.environ["OMP_NUM_THREADS"] == os.environ["OPENBLAS_NUM_THREADS"] == "1"
        assert not state
        state.append(bytearray(32 * 1024**2 if name == "large" else 1))
        return {"schedule": schedule}

    monkeypatch.setattr(runner, "solve_policy", fake)
    large, small = [runner.run_single_attempt_isolated(instance, name, 0.5) for name in ("large", "small")]
    for row in (large, small):
        _assert_measured(row)
        assert row["outcome"] == "SOLVED" and row["solved"]
        assert 0 < row["check_cpu_s"] < row["child_cpu_s"]
    assert not state and large["child_pid"] != small["child_pid"]
    assert large["peak_tree_rss_bytes"] > small["peak_tree_rss_bytes"] + 16 * 1024**2


def _fork_enforces_limits_and_records_errors(monkeypatch, unit_flow_shop):
    instance, schedule = unit_flow_shop

    def fake(name, root, cap):
        if name == "invalid":
            return {"schedule": {}}
        if name == "crash":
            os._exit(7)
        if name == "miss":
            return {"schedule": None}
        if name == "cpu":
            start = time.process_time()
            while time.process_time() - start < cap + 0.01:
                pass
            return {"schedule": schedule}
        time.sleep(5)

    monkeypatch.setattr(runner, "solve_policy", fake)
    for name, expected in [("invalid", "INVALID_SCHEDULE"), ("crash", "SOLVER_ERROR"),
                           ("miss", "NO_SOLUTION_IN_CAP"), ("cpu", "OVER_CPU_CAP"),
                           ("sleep", "WALL_TIMEOUT"), ("memory", "MEMORY_LIMIT_EXCEEDED")]:
        if name == "memory":
            monkeypatch.setattr(runner, "MEMORY_LIMIT_BYTES", 1024)
        row = runner.run_single_attempt_isolated(instance, name, 0.1)
        assert not row["solved"] and row["outcome"] == expected
        if name in ("sleep", "memory"):
            assert row["exit_code"] == -signal.SIGKILL and row["limit_exceeded"]
            assert row["wall_s"] < 1.5
        if name == "cpu":
            assert row["verified_ok"] and row["effective_cpu_s"] > 0.1 and row["limit_exceeded"]
            assert row["exit_code"] == 0 and not row["resource_error"]
            observation, check, error = runner._observation(row, runner._ns(0.1))
            assert not error and not observation.solved and check is not None
        if name == "crash":
            assert row["exit_code"] == 7


def _runaway_cpu_is_killed_and_charged_as_a_measured_miss(monkeypatch, unit_flow_shop):
    def runaway(*args):
        while True:
            pass

    monkeypatch.setattr(runner, "solve_policy", runaway)
    cap = 0.25
    row = runner.run_single_attempt_isolated(unit_flow_shop[0], "runaway", cap)
    assert row["outcome"] == "OVER_CPU_CAP" and row["exit_code"] == -signal.SIGKILL
    assert not row["solved"] and not row["resource_error"] and row["limit_exceeded"]
    assert row["child_cpu_s"] is None and row["live_tree_cpu_peak_s"] > cap + 0.05
    assert row["effective_cpu_s"] == max(row["live_tree_cpu_peak_s"], row["child_rusage_cpu_s"])
    assert row["wall_s"] < 3 * cap and row["effective_cpu_s"] < 2 * cap
    observation, check, error = runner._observation(row, runner._ns(cap))
    assert not error and check is None and observation.work_ns == runner._ns(cap)
    assert observation.raw_ns == runner._ns(row["effective_cpu_s"])


def _completed_rejection_survives_kill(monkeypatch, unit_flow_shop, breach):
    instance, schedule = unit_flow_shop
    instance = replace(instance, horizon=7)
    monkeypatch.setattr(runner, "solve_policy", lambda *args: {"schedule": schedule})

    def write_then_stall(fd, root, policy, cap):
        os.setpgid(0, 0)
        result = runner._child_attempt(root, policy, cap)
        if policy == "memory":
            # Simulate a final VmHWM reading over the limit even if polling missed it.
            result["child_vm_hwm_bytes"] = runner.MEMORY_LIMIT_BYTES + 1
        os.write(fd, json.dumps(result).encode())
        if policy == "memory":
            os.kill(os.getpid(), signal.SIGKILL)
        if policy == "cpu":
            while True:
                pass
        time.sleep(5)
        os._exit(1)

    monkeypatch.setattr(runner, "_write_child", write_then_stall)
    row = runner.run_single_attempt_isolated(instance, breach, 0.15)
    assert row["exit_code"] == -signal.SIGKILL and row["limit_exceeded"]
    assert row["outcome"] == "INVALID_SCHEDULE" and row["verification_error"] and not row["solved"]
    assert row["check_reason"] == "HORIZON_EXCEEDED" and row["makespan"] == 8
    assert 0 < row["check_cpu_s"] <= row["child_cpu_s"]
    assert runner._observation(row, runner._ns(0.15))[2]


def _failed_fork_is_recorded_once(monkeypatch, unit_flow_shop):
    runner.prepare_common_runtime()
    calls = []

    def fail():
        calls.append(1)
        raise OSError("no child slot")

    monkeypatch.setattr(os, "fork", fail)
    row = runner.run_single_attempt_isolated(unit_flow_shop[0], solvers.POLICIES[0], 0.1)
    assert calls == [1] and row["outcome"] == "SOLVER_ERROR"
    assert row["accounting_error"] and row["resource_error"] and not row["solved"]


def _tree_includes_descendants(monkeypatch, unit_flow_shop):
    instance, schedule = unit_flow_shop

    def descendant(name, root, cap):
        read_fd, write_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(read_fd)
            start = time.process_time()
            while time.process_time() - start < 0.08:
                pass
            os.write(write_fd, b"1")
            time.sleep(5)
            os._exit(0)
        os.close(write_fd)
        os.read(read_fd, 1)
        os.close(read_fd)
        time.sleep(0.04)  # Leave the CPU-consuming descendant alive and unjoined.
        return {"schedule": schedule}

    monkeypatch.setattr(runner, "solve_policy", descendant)
    row = runner.run_single_attempt_isolated(instance, "tree", 0.5)
    assert row["verified_ok"] and row["exit_code"] == 0
    assert row["unexpected_descendant"] and row["resource_error"]
    assert not row["solved"] and row["outcome"] == "SOLVER_ERROR"
    assert row["peak_live_rss_bytes"] > 1.5 * row["child_vm_hwm_bytes"]
    assert row["live_tree_cpu_peak_s"] >= 0.06 and row["child_rusage_cpu_s"] < row["live_tree_cpu_peak_s"]
    assert row["effective_cpu_s"] == row["live_tree_cpu_peak_s"]
    assert runner._observation(row, runner._ns(0.5))[2]


@pytest.mark.parametrize("scenario", [
    _multithreaded_parent_is_denied_before_every_fork,
    _forks_have_independent_state_and_high_water_marks,
    _fork_enforces_limits_and_records_errors,
    _runaway_cpu_is_killed_and_charged_as_a_measured_miss,
    _failed_fork_is_recorded_once,
    _tree_includes_descendants,
])
def test_fork_supervision(fork_parent, scenario, unit_flow_shop):
    fork_parent.apply(_with_patch, (scenario, unit_flow_shop))


@pytest.mark.parametrize("breach", ["wall", "cpu", "memory"])
def test_completed_rejection_survives_kill(fork_parent, unit_flow_shop, breach):
    fork_parent.apply(_with_patch, (_completed_rejection_survives_kill, unit_flow_shop, breach))


def _measurement(cap, policy, solved, cpu):
    return {
        "cpu_cap_s": cap, "policy_name": policy, "solved": solved, "verified_ok": solved,
        "outcome": "SOLVED" if solved else "NO_SOLUTION_IN_CAP",
        "effective_cpu_s": cpu, "child_cpu_s": cpu, "child_rusage_cpu_s": cpu,
        "wall_s": cpu, "peak_tree_rss_bytes": 1_000_000, "resource_error": False,
        "check_cpu_s": cap / 20 if solved else None, "check_reason": "OK" if solved else None,
        "schedule": {"starts": [[0]], "machine_orders": [[[0, 0]]]} if solved else None,
        "makespan": 1 if solved else None,
    }


def _synthetic(extra=5, positive=6, tie=False, empty=False):
    """The aggregate champion solves four per block. The portfolio specializes."""
    rows = []
    for cap, block, slot, policy in product(runner.BUDGETS, range(12), range(8), solvers.POLICIES):
        solved, cpu = False, cap / 16
        if not empty:
            if policy == "cpsat_default" and slot < 4:
                solved, cpu = True, cap / 2
            if policy == "shared_incumbent_portfolio" or (tie and policy == "critical_block_tabu"):
                if block < extra and slot < 5:
                    solved, cpu = True, cap / 2
                elif extra <= block < positive and slot < 4:
                    solved, cpu = True, cap / 8
        row = _measurement(cap, policy, solved, cpu)
        rows.append(dict(row, instance_id=f"synthetic-{block}-{slot}", block_index=block))
    return rows


def test_two_oracles_exact_work_and_break_even():
    result = runner.evaluate_pilot_results(reversed(_synthetic()))
    assert result["verdict"] == runner.PASS and result["failed_gates"] == []
    assert result["per_client_passed_both_budgets"] and result["block_constant_passed_both_budgets"]
    for key, report in result["budgets"].items():
        cap = Fraction(key)
        assert len(report["gates"]) == 6 and all(report["gates"].values())
        assert report["check_p95_cpu_s"] == report["check_limit_cpu_s"]
        assert report["best_fixed_solved"] == 48 and report["utility_baseline"] == "cpsat_default"
        champ = report["policies"]["cpsat_default"]
        assert champ["capped_cpu"]["total_s"] == 72 * cap
        assert champ["raw_cpu"]["total_s"] == 27 * cap
        assert champ["mean_U_exact"] == "1/8" and len(champ["blocks"]) == 12
        for name in ("per_client_oracle", "block_constant_oracle"):
            oracle = report[name]
            assert oracle["solved"] == 53 and oracle["solved_gain"] == 5
            assert oracle["mean_U_exact"] == "13/96" and oracle["gain_U_exact"] == "1/96"
            assert oracle["positive_blocks"] == 6 and len(oracle["unique_block_winners"]) == 2
            assert Fraction(oracle["blocks"][0]["P_max_s_exact"]) == 5 * cap / 2
            assert Fraction(oracle["blocks"][5]["P_max_s_exact"]) == 3 * cap / 2
            assert oracle["blocks"][6]["P_max_s"] == 0
            assert oracle["blocks"][6]["gain_U_exact"] == "-1/16"


@pytest.mark.parametrize("change,gate", [
    ({"extra": 4}, "solved_gain_ge_5"),
    ({"positive": 5}, "positive_blocks_ge_6"),
    ({"tie": True}, "unique_block_winners_ge_2"),
])
def test_oracle_boundaries(change, gate):
    result = runner.evaluate_pilot_results(_synthetic(**change))
    assert result["verdict"] == runner.STOP
    assert not result["per_client_passed_both_budgets"] and not result["block_constant_passed_both_budgets"]
    for report in result["budgets"].values():
        assert [k for k, ok in report["gates"].items() if not ok] == [gate]
        assert not report["per_client_oracle"]["passed"]
        assert not report["block_constant_oracle"]["passed"]


def test_zero_gain_is_not_positive_and_one_nanosecond_matters():
    rows = _synthetic(extra=4)
    for row in rows:
        if (row["block_index"] in (4, 5) and row["policy_name"] == "shared_incumbent_portfolio"
                and row["solved"]):
            t = row["cpu_cap_s"] / 4
            row.update(child_cpu_s=t, child_rusage_cpu_s=t, effective_cpu_s=t)
    before = runner.evaluate_pilot_results(rows)["budgets"]["2.0"]["block_constant_oracle"]
    assert before["gain_U_exact"] == "0" and not before["gates"]["positive_paid_gain"]
    assert before["positive_blocks"] == 4
    changed = next(a for a in rows if a["policy_name"] == "shared_incumbent_portfolio"
                   and a["instance_id"] == "synthetic-4-0")
    t = changed["effective_cpu_s"] - 1e-9
    changed.update(child_cpu_s=t, child_rusage_cpu_s=t, effective_cpu_s=t)
    after = runner.evaluate_pilot_results(rows)["budgets"]["2.0"]["block_constant_oracle"]
    assert after["gates"]["positive_paid_gain"] and after["positive_blocks"] == 5


@pytest.mark.parametrize("failed_budgets", [(2.0,), (2.5,), (2.0, 2.5)])
def test_only_block_constant_fails(failed_budgets):
    rows = _synthetic()
    for row in rows:
        if (row["cpu_cap_s"] in failed_budgets and row["instance_id"] == "synthetic-4-0"
                and row["policy_name"] == "shared_incumbent_portfolio"):
            row.update(_measurement(row["cpu_cap_s"], row["policy_name"], False, 0.05))
    result = runner.evaluate_pilot_results(rows)
    assert result["verdict"] == "PASS_INSTANCE_CONDITIONED_ONLY"
    assert result["per_client_passed_both_budgets"] and not result["block_constant_passed_both_budgets"]
    for cap in runner.BUDGETS:
        report = result["budgets"][str(cap)]
        assert report["per_client_oracle"]["passed"]
        assert report["passed"] == (cap not in failed_budgets)
        if cap in failed_budgets:
            assert report["block_constant_oracle"]["solved_gain"] == 4
            assert f"{cap}/block_constant_oracle/solved_gain_ge_5" in result["failed_gates"]


def test_solved_and_utility_champions_are_independent():
    rows = _synthetic()
    for row in rows:
        if row["policy_name"] == "shifting_bottleneck":
            slot = int(row["instance_id"].split("-")[-1])
            if slot < 4 or (slot == 4 and row["block_index"] == 0):
                cap = row["cpu_cap_s"]
                row.update(_measurement(cap, row["policy_name"], True, cap))
    budget = runner.evaluate_pilot_results(rows)["budgets"]["2.0"]
    assert budget["best_fixed_solved"] == 49 and budget["utility_baseline"] == "cpsat_default"
    assert budget["per_client_oracle"]["solved_gain"] == 4


def test_errors_and_nearest_rank_check_coverage():
    empty = runner.evaluate_pilot_results(_synthetic(empty=True))["budgets"]["2.0"]
    assert empty["check_count"] == 0 and empty["check_p95_cpu_s"] is None
    assert not empty["gates"]["complete_check_p95_le_5pct"]
    rows = _synthetic()
    valid = [r for r in rows if r["solved"] and r["cpu_cap_s"] == 2.0]
    for row in valid[:len(valid) // 20]:
        row["check_cpu_s"] = 0.100000001
    assert runner.evaluate_pilot_results(rows)["verdict"] == runner.PASS
    valid[-1]["check_cpu_s"] = 0.100000001
    result = runner.evaluate_pilot_results(rows)
    assert result["failed_gates"] == ["2.0/complete_check_p95_le_5pct"]
    assert result["verdict"] == runner.STOP and result["budgets"]["2.5"]["passed"]
    for corruption in ({"outcome": "INVALID_SCHEDULE"}, {"resource_error": True},
                       {"child_rusage_cpu_s": 2.1}, {"child_cpu_s": None}, {"peak_tree_rss_bytes": 2**31 + 1}):
        bad = [{**rows[0], **corruption}, *rows[1:]]
        assert not runner.evaluate_pilot_results(bad)["budgets"]["2.0"]["gates"]["no_verification_or_resource_errors"]
    for malformed in (rows[:-1], rows + [rows[0]], []):
        invalid = runner.evaluate_pilot_results(malformed)
        assert invalid["verdict"] == runner.STOP
        assert not invalid["block_constant_passed_both_budgets"] and not invalid["per_client_passed_both_budgets"]


def test_valid_rejected_and_submitted_counts_and_valid_only_p95():
    rows = _synthetic()
    primary = [a for a in rows if a["cpu_cap_s"] == 2.0]
    valid = sum(a["verified_ok"] for a in primary)
    # A valid return over the cap remains in the complete-check population.
    primary[0].update(outcome="OVER_CPU_CAP", solved=False, effective_cpu_s=2.01, child_rusage_cpu_s=2.01)
    rejected = [a for a in primary if not a["verified_ok"]][:10]
    for row in rejected:
        row.update(outcome="INVALID_SCHEDULE", verification_error=True, check_reason="HORIZON_EXCEEDED",
                   check_cpu_s=0.12, makespan=9)
    report = runner.evaluate_pilot_results(rows)
    assert report["verdict"] == runner.STOP
    budget = report["budgets"]["2.0"]
    assert budget["submitted_candidate_count"] == valid + 10
    assert budget["valid_return_count"] == budget["check_count"] == valid
    assert budget["rejected_candidate_count"] == budget["error_count"] == 10
    assert budget["check_p95_cpu_s"] == 0.1 and budget["gates"]["complete_check_p95_le_5pct"]
    assert not budget["gates"]["no_verification_or_resource_errors"]
    assert budget["rejected_candidates"] == [
        {key: row[key] for key in ("instance_id", "block_index", "policy_name", "check_reason",
                                   "check_cpu_s", "makespan")} for row in rejected
    ]
    # Rejections alone do not meet the nonempty coverage requirement.
    empty = _synthetic(empty=True)
    empty[0].update(outcome="INVALID_SCHEDULE", verification_error=True, check_reason="HORIZON_EXCEEDED",
                    check_cpu_s=0.12, makespan=9)
    budget = runner.evaluate_pilot_results(empty)["budgets"]["2.0"]
    assert budget["submitted_candidate_count"] == budget["rejected_candidate_count"] == 1
    assert budget["valid_return_count"] == 0 and budget["check_p95_cpu_s"] is None
    assert not budget["gates"]["complete_check_p95_le_5pct"]


@pytest.mark.parametrize("corruption", [
    {"check_reason": "MACHINE_OVERLAP"}, {"check_reason": None}, {"check_cpu_s": None},
    {"schedule": {}}, {"schedule": None}, {"schedule": {"starts": [], "machine_orders": []}},
    {"schedule": {"starts": [[0]], "machine_orders": [[[1, 0]]]}},
    {"schedule": {"starts": [[0]], "machine_orders": [[[0, 0]]], "makespan": 1}},
    {"schedule": {"starts": [[0], [0]], "machine_orders": [[[0, 0], [1, 0]]]}},
    {"child_vm_hwm_bytes": 1_000_001}, {"rusage_maxrss_bytes": 1_000_001},
    {"live_tree_cpu_peak_s": 1.1}, {"unexpected_descendant": True},
    {"outcome": "NO_SOLUTION_IN_CAP", "verified_ok": False, "solved": False},
])
def test_replay_rejects_contradictory_evidence(corruption):
    row = _measurement(2.0, "cpsat_default", True, 1.0)
    row.update(corruption)
    observation, _, error = runner._observation(row, runner._ns(2.0))
    assert error and not observation.solved and observation.work_ns == runner._ns(2.0)


def test_replay_requires_a_schedule_and_strict_integrity_for_both_verdicts():
    rows = _synthetic()
    del rows[0]["schedule"]
    result = runner.evaluate_pilot_results(rows)
    assert result["verdict"] == runner.STOP
    assert "2.0/no_verification_or_resource_errors" in result["failed_gates"]
    assert not result["per_client_passed_both_budgets"] and not result["block_constant_passed_both_budgets"]


def test_measured_miss_is_charged_the_cap_and_inconsistent_accounting_stops():
    rows = _synthetic()
    miss = next(row for row in rows if row["policy_name"] == "cpsat_mwkr_hint")
    miss.update(outcome="OVER_CPU_CAP", child_rusage_cpu_s=2.01, effective_cpu_s=2.01, wall_s=2.1)
    budget = runner.evaluate_pilot_results(rows)["budgets"]["2.0"]
    assert budget["error_count"] == 0
    stats = budget["policies"]["cpsat_mwkr_hint"]
    assert stats["solved"] == 0 and stats["raw_cpu"]["max_s"] == 2.01
    assert stats["capped_cpu"]["total_s"] == 96 * 2
    miss["child_rusage_cpu_s"] = 1.2
    result = runner.evaluate_pilot_results(rows)
    assert result["failed_gates"] == ["2.0/no_verification_or_resource_errors"]


def test_logging_and_interleaving_with_synthetic_measurements(tmp_path, monkeypatch):
    # No benchmark execution. Both generation and the isolated solver are replaced.
    panel = generate_ceiling_pilot_panel(master_seed=CANARY_SEED, num_jobs=5, num_machines=4)
    monkeypatch.setattr(runner, "generate_ceiling_pilot_panel", lambda: panel)

    def fake(instance, policy, cap):
        assert (tmp_path / "pilot_exposure_ledger.json").exists()
        row = _measurement(cap, policy, False, 0.02)
        return dict(row, instance_id=instance.instance_id)

    monkeypatch.setattr(runner, "run_single_attempt_isolated", fake)
    report = runner.run_ceiling_pilot(tmp_path)
    assert json.loads((tmp_path / "summary.json").read_text()) == report
    assert report["verdict"] == runner.STOP and report["panel_digest"] == panel["panel_digest"]
    ledger = json.loads((tmp_path / "pilot_exposure_ledger.json").read_text())
    log = tmp_path / "attempts.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == 960 and len(ledger) == 96
    for index, row in enumerate(rows):
        budget, within = divmod(index, 480)
        root, step = divmod(within, 5)
        assert row["cpu_cap_s"] == (2.0, 2.5)[budget]
        assert row["root_index"] == root and row["instance_id"] == ledger[root]["instance_id"]
        assert row["policy_name"] == solvers.POLICIES[(root + step) % 5]
        assert row["outcome"] == "NO_SOLUTION_IN_CAP"
    before = log.read_bytes()
    with pytest.raises(FileExistsError):
        runner.run_ceiling_pilot(tmp_path)
    assert log.read_bytes() == before


def test_one_disjoint_20_by_15_canary(fork_parent):
    instance = generate_pilot_record(master_seed=CANARY_SEED)["learner_view"]
    assert (instance.num_jobs, instance.num_machines) == (20, 15)
    rows = []
    for policy in runner.policy_order(0):
        row = fork_parent.apply(runner.run_single_attempt_isolated, (instance, policy, 2.0))
        rows.append(row)
        print("Canary", json.dumps({k: row[k] for k in (
            "policy_name", "outcome", "effective_cpu_s", "wall_s", "peak_tree_rss_bytes",
            "check_cpu_s", "makespan",
        )}))
        _assert_measured(row)
        if policy == "shared_incumbent_portfolio":
            assert 0 <= row["phase1_handoff_cpu_s"] <= row["child_cpu_s"]
        assert row["outcome"] in ("SOLVED", "NO_SOLUTION_IN_CAP", "OVER_CPU_CAP")
        assert (row["outcome"] == "OVER_CPU_CAP") == (row["effective_cpu_s"] > 2.0)
        assert row["solved"] == (row["verified_ok"] and row["effective_cpu_s"] <= 2.0)
        assert not row["verification_error"] and row["solver_error"] is None
        if row["verified_ok"]:
            assert verify_jssp_schedule(instance, row["schedule"])["ok"]
            assert 0 <= row["check_cpu_s"] < 0.01
    assert len(rows) == 5 and any(row["solved"] for row in rows)
