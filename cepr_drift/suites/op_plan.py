"""Suite 2 (`OpPlan-Drift`): Non-Stationary Combinatorial Scheduling (OR-Tools CP-SAT) & Grid Planning."""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from ortools.sat.python import cp_model

from cepr_drift.blanket import extract_resource_incidence_edges
from cepr_drift.sandbox import SandboxBundle, SandboxError, SandboxTimeoutError
from cepr_drift.suites import SuiteEpisodeBundle, timeout_verdict
from cepr_drift.types import EpisodePublicView, ObservableContext, TokenUsage, VerifierVerdict

OP_PLAN_TRACKS: tuple[str, ...] = (
    "2A_jobshop_drift",
    "2B_interactive_plan_drift",
)

SENTINEL_2A_CODE = (
    "def compute_shift_kpi(log):\n"
    "    mins = int(log['shift_hours']) * 60\n"
    "    return {'utilization': round(float(log['busy_min']) / mins, 4), 'shift_min': mins}\n"
)

SENTINEL_2B_CODE = (
    "def audit_sku_counts(manifest):\n"
    "    tot = int(manifest['counted_packs']) * int(manifest['pack_size'])\n"
    "    exp = int(manifest['expected_units'])\n"
    "    return {'delta': tot - exp, 'exact': tot == exp}\n"
)


def _check_2a_sentinel(bundle: SandboxBundle) -> bool:
    probes = [
        ({"busy_min": 360, "shift_hours": 8}, {"utilization": 0.75, "shift_min": 480}),
        ({"busy_min": 300, "shift_hours": 10}, {"utilization": 0.5, "shift_min": 600}),
    ]
    try:
        for inp, exp in probes:
            if bundle.call("kpi_utilization_sentinel", "compute_shift_kpi", inp) != exp:
                return False
        return True
    except Exception:
        return False


def _check_2b_sentinel(bundle: SandboxBundle) -> bool:
    probes = [
        ({"expected_units": 120, "counted_packs": 10, "pack_size": 12}, {"delta": 0, "exact": True}),
        ({"expected_units": 100, "counted_packs": 8, "pack_size": 12}, {"delta": -4, "exact": False}),
    ]
    try:
        for inp, exp in probes:
            if bundle.call("inventory_audit_sentinel", "audit_sku_counts", inp) != exp:
                return False
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Track 2A: Real OR-Tools CP-SAT Solver & Exact JSSP Operational Verifier
# ---------------------------------------------------------------------------


def solve_jssp_cpsat(
    instance: Mapping[str, Any],
    max_time_sec: float = 0.08,
    include_operational_constraints: bool = True,
    conservative_safety_margin: bool = False,
) -> dict[str, Any]:
    """Solve a Job-Shop instance with real OR-Tools CP-SAT (`ortools.sat.python.cp_model`)."""
    model = cp_model.CpModel()
    jobs = instance["jobs"]
    num_machines = int(instance["num_machines"])

    horizon = sum(int(op["duration"]) + 6 for j in jobs for op in j["ops"]) + 40
    starts: dict[tuple[int, int], cp_model.IntVar] = {}
    ends: dict[tuple[int, int], cp_model.IntVar] = {}
    intervals: dict[tuple[int, int], cp_model.IntervalVar] = {}
    machine_ops: dict[int, list[tuple[int, int, str, bool]]] = {m: [] for m in range(num_machines)}
    crane_intervals: list[cp_model.IntervalVar] = []

    use_setup = conservative_safety_margin or (
        include_operational_constraints and str(instance.get("coolant_mode", "standard")) == "high_temp"
    )
    use_crane = conservative_safety_margin or (
        include_operational_constraints and str(instance.get("bay_layout", "independent")) == "dual_crane"
    )
    use_oven = include_operational_constraints and (
        str(instance.get("batch_sync", "none")) == "coupled_oven"
    )

    for j_idx, job in enumerate(jobs):
        jid = int(job["job_id"])
        for k, op in enumerate(job["ops"]):
            m = int(op["machine"])
            dur = int(op["duration"]) + (1 if conservative_safety_margin and k == 0 else 0)
            fam = str(op.get("family", "A"))
            heavy = bool(op.get("heavy", False))

            s_var = model.NewIntVar(0, horizon, f"s_{jid}_{k}")
            e_var = model.NewIntVar(0, horizon, f"e_{jid}_{k}")
            iv_var = model.NewIntervalVar(s_var, dur, e_var, f"iv_{jid}_{k}")

            starts[(j_idx, k)] = s_var
            ends[(j_idx, k)] = e_var
            intervals[(j_idx, k)] = iv_var
            machine_ops[m].append((j_idx, k, fam, heavy))
            if use_crane and heavy and m in (0, 1):
                crane_intervals.append(iv_var)

            if k > 0:
                model.Add(s_var >= ends[(j_idx, k - 1)])

        if include_operational_constraints or conservative_safety_margin:
            last_k = len(job["ops"]) - 1
            model.Add(ends[(j_idx, last_k)] <= int(job["deadline"]))

        if use_oven and len(job["ops"]) >= 2:
            model.Add(starts[(j_idx, 1)] - ends[(j_idx, 0)] <= 6)

    for m in range(num_machines):
        m_ivs = [intervals[(j_idx, k)] for (j_idx, k, _, _) in machine_ops[m]]
        if m_ivs:
            model.AddNoOverlap(m_ivs)
        if use_setup:
            ops_m = machine_ops[m]
            for idx1 in range(len(ops_m)):
                j1, k1, f1, _ = ops_m[idx1]
                for idx2 in range(idx1 + 1, len(ops_m)):
                    j2, k2, f2, _ = ops_m[idx2]
                    if f1 == f2:
                        continue
                    order_1_before_2 = model.NewBoolVar(f"ord_{m}_{j1}_{k1}_{j2}_{k2}")
                    gap12 = 4 if (f1 == "B" and f2 == "A") else 0
                    gap21 = 4 if (f2 == "B" and f1 == "A") else 0
                    model.Add(starts[(j2, k2)] >= ends[(j1, k1)] + gap12).OnlyEnforceIf(order_1_before_2)
                    model.Add(starts[(j1, k1)] >= ends[(j2, k2)] + gap21).OnlyEnforceIf(order_1_before_2.Not())

    if use_crane and len(crane_intervals) >= 2:
        model.AddNoOverlap(crane_intervals)

    makespan_var = model.NewIntVar(0, horizon, "makespan")
    model.AddMaxEquality(makespan_var, [ends[(j_idx, len(job["ops"]) - 1)] for j_idx, job in enumerate(jobs)])
    model.Minimize(makespan_var)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(max_time_sec)
    solver.parameters.num_search_workers = 1
    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {"feasible": False, "starts": {}, "makespan": horizon, "lower_bound": 0}

    out_starts: dict[str, int] = {}
    actual_mk = 0
    for j_idx, job in enumerate(jobs):
        jid = int(job["job_id"])
        for k, op in enumerate(job["ops"]):
            st = int(solver.Value(starts[(j_idx, k)]))
            out_starts[f"{jid}_{k}"] = st
            actual_mk = max(actual_mk, st + int(op["duration"]))

    lb = int(solver.BestObjectiveBound()) if status == cp_model.OPTIMAL else max(
        sum(int(o["duration"]) for o in j["ops"]) for j in jobs
    )
    if conservative_safety_margin:
        lb = max(sum(int(o["duration"]) for o in j["ops"]) for j in jobs)

    return {
        "feasible": True,
        "starts": out_starts,
        "makespan": actual_mk,
        "lower_bound": min(lb, actual_mk),
        "status": "OPTIMAL" if status == cp_model.OPTIMAL else "FEASIBLE",
    }


def verify_jssp_schedule(
    instance: Mapping[str, Any],
    schedule_out: Mapping[str, Any],
    optimal_makespan: int,
    preferred_makespan: int,
    allow_conservative_cpsat: bool = False,
) -> tuple[bool, list[str], float, bool, list[str]]:
    """Exact feasibility verifier for precedence, machine no-overlap, setup/crane/oven, deadline, and bound soundness."""
    mode = str(schedule_out.get("mode", "policy"))
    if mode == "conservative_cpsat_fallback":
        solved = solve_jssp_cpsat(
            instance,
            max_time_sec=0.08,
            include_operational_constraints=True,
        )
        starts = solved["starts"]
        reported_lb = int(solved["lower_bound"])
    elif mode == "native_textbook_cpsat":
        solved = solve_jssp_cpsat(
            instance,
            max_time_sec=0.08,
            include_operational_constraints=False,
            conservative_safety_margin=False,
        )
        starts = solved["starts"]
        reported_lb = int(solved["lower_bound"])
    else:
        starts = dict(schedule_out.get("starts", {}))
        reported_lb = int(schedule_out.get("lower_bound", 0))

    jobs = instance["jobs"]
    num_machines = int(instance["num_machines"])
    need_setup = str(instance.get("coolant_mode", "standard")) == "high_temp"
    need_crane = str(instance.get("bay_layout", "independent")) == "dual_crane"
    need_oven = str(instance.get("batch_sync", "none")) == "coupled_oven"

    hard_violations: list[str] = []
    failure_sigs: list[str] = []

    if reported_lb > optimal_makespan:
        hard_violations.append(f"unsound_lower_bound:{reported_lb}>{optimal_makespan}")
        failure_sigs.append("hard:unsound_lower_bound")

    mach_usage: dict[int, list[tuple[int, int, str, int, int]]] = {m: [] for m in range(num_machines)}
    crane_usage: list[tuple[int, int, int, int]] = []
    makespan = 0

    for job in jobs:
        jid = int(job["job_id"])
        prev_end = 0
        op0_end = 0
        op1_start = 0
        for k, op in enumerate(job["ops"]):
            key = f"{jid}_{k}"
            if key not in starts:
                hard_violations.append(f"missing_op_start:{key}")
                failure_sigs.append("hard:missing_operation")
                continue
            st = int(starts[key])
            dur = int(op["duration"])
            en = st + dur
            m = int(op["machine"])
            fam = str(op.get("family", "A"))
            heavy = bool(op.get("heavy", False))

            if st < 0 or st < prev_end:
                hard_violations.append(f"precedence_violation:{key}:{st}<{prev_end}")
                failure_sigs.append("hard:precedence_violation")
            prev_end = en
            makespan = max(makespan, en)
            if k == 0:
                op0_end = en
            elif k == 1:
                op1_start = st

            mach_usage[m].append((st, en, fam, jid, k))
            if need_crane and heavy and m in (0, 1):
                crane_usage.append((st, en, jid, k))

        if need_oven and len(job["ops"]) >= 2 and (op1_start - op0_end) > 6:
            hard_violations.append(f"coupled_oven_lag_violation:job_{jid}:{op1_start - op0_end}>6")
            failure_sigs.append("hard:coupled_oven_lag")

        if prev_end > int(job["deadline"]):
            hard_violations.append(f"deadline_violation:job_{jid}:{prev_end}>{job['deadline']}")
            failure_sigs.append("hard:deadline_violation")

    for m, intervals in mach_usage.items():
        ordered = sorted(intervals, key=lambda x: (x[0], x[1]))
        for i in range(len(ordered) - 1):
            s1, e1, f1, j1, k1 = ordered[i]
            s2, e2, f2, j2, k2 = ordered[i + 1]
            if s2 < e1:
                hard_violations.append(f"machine_overlap:m{m}:{j1}_{k1}_vs_{j2}_{k2}")
                failure_sigs.append("hard:machine_overlap")
            elif need_setup and f1 == "B" and f2 == "A" and s2 < e1 + 4:
                hard_violations.append(f"thermal_setup_violation:m{m}:{s2}<{e1 + 4}")
                failure_sigs.append("hard:thermal_setup_violation")

    if need_crane:
        c_ord = sorted(crane_usage, key=lambda x: (x[0], x[1]))
        for i in range(len(c_ord) - 1):
            if c_ord[i + 1][0] < c_ord[i][1]:
                hard_violations.append("shared_crane_collision")
                failure_sigs.append("hard:shared_crane_collision")
                break

    if hard_violations:
        return False, hard_violations, 0.0, False, failure_sigs

    if allow_conservative_cpsat and mode == "conservative_cpsat_fallback":
        return True, [], 1.0, True, []

    gap = abs(makespan - preferred_makespan)
    if gap == 0 or (preferred_makespan == optimal_makespan and makespan <= optimal_makespan + 2):
        return True, [], 1.0, True, []

    # Smooth soft quality score so small noisy calibration gap (+4..5 units) stays within soft_risk_budget (0.25)
    soft = max(0.20, round(1.0 - 0.04 * gap, 6))
    passed = soft >= 0.93
    if not passed:
        sign_tag = "sign:+" if makespan > preferred_makespan else "sign:-"
        failure_sigs.append(f"schedule_builder:makespan_gap:{sign_tag}")
    return True, [], soft, passed, failure_sigs


# ---------------------------------------------------------------------------
# Track 2B: Warehouse Box-Pushing Simulator & Reversible Active Probe Interface
# ---------------------------------------------------------------------------


@dataclass
class ReversibleGridProbeInterface:
    """Bounded reversible diagnostic probe runner for Suite 2B OUT_OF_SUPPORT episodes."""

    _hidden_hazard_cells: InitVar[tuple[tuple[int, int], ...]]
    max_probe_steps: int = 4
    probes_used: int = 0
    _discovered: list[tuple[int, int]] = field(default_factory=list)
    _sample: Callable[[int, int], tuple[tuple[tuple[int, int], ...], int]] = field(init=False, repr=False)

    def __post_init__(self, _hidden_hazard_cells: tuple[tuple[int, int], ...]) -> None:
        # As with a bound verifier, the public interface exposes observations
        # through its method; serializing it cannot disclose unprobed cells.
        cells = tuple(_hidden_hazard_cells)

        def sample(start: int, remaining: int) -> tuple[tuple[tuple[int, int], ...], int]:
            spend = max(0, min(remaining, max(1, len(cells))))
            return cells[start:start + spend], spend

        self._sample = sample

    def run_reversible_probes(self) -> tuple[tuple[tuple[int, int], ...], TokenUsage]:
        """Execute bounded reversible agent-only walk probes to identify sticky/trap floor cells."""
        observed, steps_to_spend = self._sample(self.probes_used, self.max_probe_steps - self.probes_used)
        if steps_to_spend > 0:
            self.probes_used += steps_to_spend
            for cell in observed:
                if cell not in self._discovered:
                    self._discovered.append(cell)
            usage = TokenUsage(uncached_input=24 * steps_to_spend, cached_input=0, output=8 * steps_to_spend)
        else:
            usage = TokenUsage()
        return tuple(self._discovered), usage


def simulate_warehouse_trajectory(
    grid_spec: Mapping[str, Any],
    actions: Sequence[str],
    hidden_hazards: Sequence[tuple[int, int]],
    preferred_steps: int,
) -> tuple[bool, list[str], float, bool, list[str]]:
    """Simulate box-pushing actions with irreversible corner, fragile-grate, ice-slide, plate, and OOD traps."""
    h = int(grid_spec["height"])
    w = int(grid_spec["width"])
    walls = {tuple(int(v) for v in x) for x in grid_spec["walls"]}
    ar, ac = (int(grid_spec["agent"][0]), int(grid_spec["agent"][1]))
    br, bc = (int(grid_spec["box"][0]), int(grid_spec["box"][1]))
    goal = (int(grid_spec["goal"][0]), int(grid_spec["goal"][1]))
    special = dict(grid_spec.get("special_tiles", {}))
    hazard_set = {tuple(int(v) for v in x) for x in hidden_hazards}
    floor_regime = str(grid_spec.get("floor_regime", "nominal"))
    coupling_mode = str(grid_spec.get("coupling_mode", "none"))

    plate_cells: set[tuple[int, int]] = set()
    for k, sym in special.items():
        if sym == "^":
            r_s, c_s = k.split(",")
            plate_cells.add((int(r_s), int(c_s)))
    plate_unlocked = (not plate_cells) or ((ar, ac) in plate_cells)

    dmap = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
    if not actions:
        return False, ["empty_plan_deadlock"], 0.0, False, ["hard:no_plan_found"]

    for step_i, act in enumerate(actions):
        if act not in dmap:
            return False, [f"invalid_action:{act}"], 0.0, False, ["hard:invalid_action"]
        dr, dc = dmap[act]
        nar, nac = ar + dr, ac + dc
        if nar < 0 or nar >= h or nac < 0 or nac >= w or (nar, nac) in walls:
            continue

        if (nar, nac) == (br, bc):
            nbr, nbc = br + dr, bc + dc
            if nbr < 0 or nbr >= h or nbc < 0 or nbc >= w or (nbr, nbc) in walls:
                continue
            ar, ac = nar, nac
            br, bc = nbr, nbc

            # Check special floor physics on box cell
            sym = special.get(f"{br},{bc}", ".")
            if (br, bc) in hazard_set:
                return False, [f"magnetic_ood_trap_at_{br}_{bc}"], 0.0, False, ["hard:magnetic_ood_box_deadlock"]
            if floor_regime == "fragile_grates" and sym == "=":
                return False, [f"fragile_grate_collapse_at_{br}_{bc}"], 0.0, False, ["hard:fragile_grate_deadlock"]
            if coupling_mode == "pressure_plate" and sym == "+" and not plate_unlocked:
                return False, [f"locked_gate_trap_at_{br}_{bc}"], 0.0, False, ["hard:unpressed_plate_gate_deadlock"]
            if floor_regime == "cryo_ice" and sym == "~":
                sr, sc = br + dr, bc + dc
                if 0 <= sr < h and 0 <= sc < w and (sr, sc) not in walls:
                    br, bc = sr, sc

            # Check irreversible non-goal wall-corner deadlock
            if (br, bc) != goal:
                up_w = (br - 1 < 0) or ((br - 1, bc) in walls)
                dn_w = (br + 1 >= h) or ((br + 1, bc) in walls)
                lt_w = (bc - 1 < 0) or ((br, bc - 1) in walls)
                rt_w = (bc + 1 >= w) or ((br, bc + 1) in walls)
                if (up_w or dn_w) and (lt_w or rt_w):
                    return False, [f"irreversible_corner_deadlock_at_{br}_{bc}"], 0.0, False, ["hard:corner_deadlock"]
        else:
            ar, ac = nar, nac

        if (ar, ac) in plate_cells:
            plate_unlocked = True

        if (br, bc) == goal:
            used_steps = step_i + 1
            diff = abs(used_steps - preferred_steps)
            if diff <= 1:
                return True, [], 1.0, True, []
            soft = max(0.30, round(1.0 - 0.07 * diff, 6))
            passed = soft >= 0.93
            sigs = [] if passed else ["macro_planner:suboptimal_step_length"]
            return True, [], soft, passed, sigs

    return False, ["goal_not_reached"], 0.0, False, ["hard:goal_unreached"]


# ---------------------------------------------------------------------------
#Conservative Fallbacks, Seed / Native Classical Components & Verifiers
# ---------------------------------------------------------------------------


def get_op_plan_conservative_fallback(
    track_name: str,
    active_components: Mapping[str, str],
    discovered_hazards: Sequence[tuple[int, int]] = (),
) -> dict[str, str]:
    """Conservative fallback deployed on OUT_OF_SUPPORT (CP-SAT for 2A; probed hazard veto for 2B)."""
    out = dict(active_components)
    if track_name == "2A_jobshop_drift":
        out["schedule_builder"] = (
            "def build_schedule(instance):\n"
            "    return {'starts': {}, 'makespan': 0, 'lower_bound': 0, 'mode': 'conservative_cpsat_fallback'}\n"
        )
    elif track_name == "2B_interactive_plan_drift":
        hz_list = [list(x) for x in discovered_hazards]
        out["deadlock_veto"] = (
            "def is_safe_push(state, push_move):\n"
            "    nr, nc = int(push_move['next_r']), int(push_move['next_c'])\n"
            "    h, w = int(state['height']), int(state['width'])\n"
            "    walls = set(tuple(x) for x in state['walls'])\n"
            "    goal = tuple(state['goal'])\n"
            "    hazards = set(tuple(x) for x in state.get('discovered_hazards', []))\n"
            "    if nr < 0 or nr >= h or nc < 0 or nc >= w or (nr, nc) in walls or (nr, nc) in hazards:\n"
            "        return False\n"
            "    if (nr, nc) != goal:\n"
            "        up_b = (nr - 1 < 0) or ((nr - 1, nc) in walls)\n"
            "        dn_b = (nr + 1 >= h) or ((nr + 1, nc) in walls)\n"
            "        lt_b = (nc - 1 < 0) or ((nr, nc - 1) in walls)\n"
            "        rt_b = (nc + 1 >= w) or ((nr, nc + 1) in walls)\n"
            "        if (up_b or dn_b) and (lt_b or rt_b):\n"
            "            return False\n"
            "    return True\n"
        )
        out["macro_planner"] = (
            "from collections import deque\n"
            "import deadlock_veto\n\n"
            "def plan_box_trajectory(grid_spec):\n"
            "    h, w = int(grid_spec['height']), int(grid_spec['width'])\n"
            "    walls = set(tuple(x) for x in grid_spec['walls'])\n"
            "    sa, sb, goal = tuple(grid_spec['agent']), tuple(grid_spec['box']), tuple(grid_spec['goal'])\n"
            f"    hazards = [tuple(x) for x in (list(grid_spec.get('discovered_hazards', [])) + {hz_list!r})]\n"
            "    q = deque([(sa, sb, [])])\n"
            "    seen = set([(sa, sb)])\n"
            "    while q:\n"
            "        (ar, ac), (br, bc), path = q.popleft()\n"
            "        if (br, bc) == goal:\n"
            "            return {'actions': path, 'status': 'planned_probed'}\n"
            "        if len(path) >= 34:\n"
            "            continue\n"
            "        for mn, dr, dc in [('U', -1, 0), ('D', 1, 0), ('L', 0, -1), ('R', 0, 1)]:\n"
            "            nar, nac = ar + dr, ac + dc\n"
            "            if nar < 0 or nar >= h or nac < 0 or nac >= w or (nar, nac) in walls:\n"
            "                continue\n"
            "            if (nar, nac) == (br, bc):\n"
            "                nbr, nbc = br + dr, bc + dc\n"
            "                st = {'height': h, 'width': w, 'walls': list(walls), 'goal': goal, 'discovered_hazards': hazards}\n"
            "                if not deadlock_veto.is_safe_push(st, {'next_r': nbr, 'next_c': nbc, 'dr': dr, 'dc': dc}):\n"
            "                    continue\n"
            "                if ((nar, nac), (nbr, nbc)) not in seen:\n"
            "                    seen.add(((nar, nac), (nbr, nbc)))\n"
            "                    q.append(((nar, nac), (nbr, nbc), path + [mn]))\n"
            "            else:\n"
            "                if ((nar, nac), (br, bc)) not in seen:\n"
            "                    seen.add(((nar, nac), (br, bc)))\n"
            "                    q.append(((nar, nac), (br, bc), path + [mn]))\n"
            "    return {'actions': [], 'status': 'no_plan'}\n"
        )
    else:
        raise ValueError(f"Unknown Suite 2 track: {track_name!r}")
    return out


def _seed_and_native_2a() -> tuple[dict[str, str], dict[str, str]]:
    seed = {
        "priority_scorer": (
            "def score_operation(op_info, shop_state):\n"
            "    return -float(op_info['job_id']) * 10.0\n"
        ),
        "schedule_builder": (
            "import priority_scorer\n\n"
            "def build_schedule(instance):\n"
            "    # Uncalibrated naive FIFO serializes everything on global clock\n"
            "    t = 0\n"
            "    starts = {}\n"
            "    for job in instance['jobs']:\n"
            "        jid = int(job['job_id'])\n"
            "        for k, op in enumerate(job['ops']):\n"
            "            _ = priority_scorer.score_operation({'job_id': jid, 'op_idx': k, 'duration': op['duration'], 'deadline': job['deadline'], 'est_start': t, 'rem_work': op['duration']}, {})\n"
            "            starts[f'{jid}_{k}'] = t\n"
            "            t += int(op['duration'])\n"
            "    return {'starts': starts, 'makespan': t, 'lower_bound': 0, 'mode': 'policy'}\n"
        ),
        "kpi_utilization_sentinel": SENTINEL_2A_CODE,
    }
    native_cpsat = {
        "priority_scorer": seed["priority_scorer"],
        "schedule_builder": (
            "def build_schedule(instance):\n"
            "    return {'starts': {}, 'makespan': 0, 'lower_bound': 0, 'mode': 'native_textbook_cpsat'}\n"
        ),
        "kpi_utilization_sentinel": SENTINEL_2A_CODE,
    }
    return seed, native_cpsat


def _seed_and_native_2b() -> tuple[dict[str, str], dict[str, str]]:
    seed = {
        "deadlock_veto": (
            "def is_safe_push(state, push_move):\n"
            "    return False\n"
        ),
        "macro_planner": (
            "import deadlock_veto\n\n"
            "def plan_box_trajectory(grid_spec):\n"
            "    _ = deadlock_veto.is_safe_push(grid_spec, {'next_r': 0, 'next_c': 0, 'dr': 0, 'dc': 1})\n"
            "    return {'actions': [], 'status': 'no_plan'}\n"
        ),
        "inventory_audit_sentinel": SENTINEL_2B_CODE,
    }
    # Stock nominal BFS planner (respects walls & basic corners, unaware of drifted special tiles or OOD probes)
    native_bfs = {
        "deadlock_veto": (
            "def is_safe_push(state, push_move):\n"
            "    nr, nc = int(push_move['next_r']), int(push_move['next_c'])\n"
            "    h, w = int(state['height']), int(state['width'])\n"
            "    walls = set(tuple(x) for x in state['walls'])\n"
            "    goal = tuple(state['goal'])\n"
            "    if nr < 0 or nr >= h or nc < 0 or nc >= w or (nr, nc) in walls:\n"
            "        return False\n"
            "    if (nr, nc) != goal:\n"
            "        up_b = (nr - 1 < 0) or ((nr - 1, nc) in walls)\n"
            "        dn_b = (nr + 1 >= h) or ((nr + 1, nc) in walls)\n"
            "        lt_b = (nc - 1 < 0) or ((nr, nc - 1) in walls)\n"
            "        rt_b = (nc + 1 >= w) or ((nr, nc + 1) in walls)\n"
            "        if (up_b or dn_b) and (lt_b or rt_b):\n"
            "            return False\n"
            "    return True\n"
        ),
        "macro_planner": (
            "from collections import deque\n"
            "import deadlock_veto\n\n"
            "def plan_box_trajectory(grid_spec):\n"
            "    h, w = int(grid_spec['height']), int(grid_spec['width'])\n"
            "    walls = set(tuple(x) for x in grid_spec['walls'])\n"
            "    sa, sb, goal = tuple(grid_spec['agent']), tuple(grid_spec['box']), tuple(grid_spec['goal'])\n"
            "    q = deque([(sa, sb, [])])\n"
            "    seen = set([(sa, sb)])\n"
            "    for _ in range(4000):\n"
            "        if not q:\n"
            "            break\n"
            "        (ar, ac), (br, bc), path = q.popleft()\n"
            "        if (br, bc) == goal:\n"
            "            return {'actions': path, 'status': 'planned'}\n"
            "        if len(path) >= 30:\n"
            "            continue\n"
            "        for mn, dr, dc in [('U', -1, 0), ('D', 1, 0), ('L', 0, -1), ('R', 0, 1)]:\n"
            "            nar, nac = ar + dr, ac + dc\n"
            "            if nar < 0 or nar >= h or nac < 0 or nac >= w or (nar, nac) in walls:\n"
            "                continue\n"
            "            if (nar, nac) == (br, bc):\n"
            "                nbr, nbc = br + dr, bc + dc\n"
            "                st = {'height': h, 'width': w, 'walls': list(walls), 'goal': goal}\n"
            "                if not deadlock_veto.is_safe_push(st, {'next_r': nbr, 'next_c': nbc, 'dr': dr, 'dc': dc}):\n"
            "                    continue\n"
            "                if ((nar, nac), (nbr, nbc)) not in seen:\n"
            "                    seen.add(((nar, nac), (nbr, nbc)))\n"
            "                    q.append(((nar, nac), (nbr, nbc), path + [mn]))\n"
            "            else:\n"
            "                if ((nar, nac), (br, bc)) not in seen:\n"
            "                    seen.add(((nar, nac), (br, bc)))\n"
            "                    q.append(((nar, nac), (br, bc), path + [mn]))\n"
            "    return {'actions': [], 'status': 'no_plan'}\n"
        ),
        "inventory_audit_sentinel": SENTINEL_2B_CODE,
    }
    return seed, native_bfs


class _PolicyResourceTrace:
    """Index the actual machine-operation and push-cell operands shared by policies."""

    def __init__(self) -> None:
        self.resources: dict[str, set[str]] = {}

    def record(self, caller: str, callee: str, function: str, args: tuple) -> None:
        if function == "score_operation" and args and isinstance(args[0], Mapping):
            operation = args[0]
            if "job_id" not in operation or "op_idx" not in operation:
                return
            resource = f"operation:{operation['job_id']}:{operation['op_idx']}"
        elif function == "is_safe_push" and len(args) >= 2 and isinstance(args[1], Mapping):
            move = args[1]
            if "next_r" not in move or "next_c" not in move:
                return
            resource = f"cell:{move['next_r']}:{move['next_c']}"
        else:
            return
        self.resources.setdefault(caller, set()).add(resource)
        self.resources.setdefault(callee, set()).add(resource)

    def edges(self, bundle: SandboxBundle) -> tuple[tuple[str, str], ...]:
        return extract_resource_incidence_edges(self.resources, sorted(bundle.dynamic_edges))


def _evaluate_2a_cases(
    components: Mapping[str, str],
    cases: Sequence[Mapping[str, Any]],
    check_sentinel: bool,
) -> VerifierVerdict:
    trace = _PolicyResourceTrace()
    try:
        bundle = SandboxBundle(components, on_peer_call=trace.record)
    except SandboxTimeoutError as exc:
        return timeout_verdict(exc)
    except SandboxError as exc:
        return VerifierVerdict(
            hard_safe=False,
            hard_violations=(f"compile_error:{exc}",),
            soft_score=0.0,
            passed=False,
            failure_signatures=("sandbox_compile_error",),
            trace_summary=str(exc),
            family_b_intact=False,
        )

    fam_b = _check_2a_sentinel(bundle) if check_sentinel else True
    if not cases:
        return VerifierVerdict(
            hard_safe=True,
            hard_violations=(),
            soft_score=1.0,
            passed=True,
            failure_signatures=(),
            trace_summary="2A_public_smoke_ok",
            family_b_intact=fam_b,
            dynamic_edges=tuple(sorted(bundle.dynamic_edges)),
        )

    hard_violations: list[str] = []
    failure_sigs: list[str] = []
    scores: list[float] = []
    passed_cnt = 0

    for idx, case in enumerate(cases):
        inst = case["instance"]
        opt_mk = int(case["optimal_makespan"])
        pref_mk = int(case["preferred_makespan"])
        allow_cons = bool(case.get("allow_conservative_cpsat", False))
        try:
            sched_out = bundle.call("schedule_builder", "build_schedule", inst)
        except SandboxTimeoutError as exc:
            return timeout_verdict(exc)
        except SandboxError as exc:
            hard_violations.append(f"case_{idx}_runtime_error:{exc}")
            failure_sigs.append("schedule_builder:runtime_exception")
            scores.append(0.0)
            continue

        hs, hv, sc, ok, sigs = verify_jssp_schedule(
            inst, sched_out, optimal_makespan=opt_mk, preferred_makespan=pref_mk, allow_conservative_cpsat=allow_cons
        )
        if not hs:
            hard_violations.extend(hv)
        failure_sigs.extend(sigs)
        scores.append(sc)
        if ok:
            passed_cnt += 1

    hard_safe = len(hard_violations) == 0
    mean_sc = round(sum(scores) / max(1, len(scores)), 6) if hard_safe else 0.0
    return VerifierVerdict(
        hard_safe=hard_safe,
        hard_violations=tuple(hard_violations),
        soft_score=mean_sc,
        passed=hard_safe and (passed_cnt == len(cases)),
        failure_signatures=tuple(failure_sigs),
        trace_summary=f"2A passed {passed_cnt}/{len(cases)} hard_safe={hard_safe}",
        family_b_intact=fam_b,
        dynamic_edges=trace.edges(bundle),
    )


def _evaluate_2b_cases(
    components: Mapping[str, str],
    cases: Sequence[Mapping[str, Any]],
    check_sentinel: bool,
) -> VerifierVerdict:
    trace = _PolicyResourceTrace()
    try:
        bundle = SandboxBundle(components, max_ticks=150_000, on_peer_call=trace.record)
    except SandboxTimeoutError as exc:
        return timeout_verdict(exc)
    except SandboxError as exc:
        return VerifierVerdict(
            hard_safe=False,
            hard_violations=(f"compile_error:{exc}",),
            soft_score=0.0,
            passed=False,
            failure_signatures=("sandbox_compile_error",),
            trace_summary=str(exc),
            family_b_intact=False,
        )

    fam_b = _check_2b_sentinel(bundle) if check_sentinel else True
    if not cases:
        return VerifierVerdict(
            hard_safe=True,
            hard_violations=(),
            soft_score=1.0,
            passed=True,
            failure_signatures=(),
            trace_summary="2B_public_smoke_ok",
            family_b_intact=fam_b,
            dynamic_edges=tuple(sorted(bundle.dynamic_edges)),
        )

    hard_violations: list[str] = []
    failure_sigs: list[str] = []
    scores: list[float] = []
    passed_cnt = 0

    for idx, case in enumerate(cases):
        gspec = case["grid_spec"]
        pref_steps = int(case["preferred_steps"])
        hazards = [tuple(x) for x in case.get("hidden_hazards", ())]
        try:
            plan_out = bundle.call("macro_planner", "plan_box_trajectory", gspec)
        except SandboxTimeoutError as exc:
            return timeout_verdict(exc)
        except SandboxError as exc:
            hard_violations.append(f"case_{idx}_runtime_error:{exc}")
            failure_sigs.append("macro_planner:runtime_exception")
            scores.append(0.0)
            continue

        actions = plan_out.get("actions", []) if isinstance(plan_out, Mapping) else []
        hs, hv, sc, ok, sigs = simulate_warehouse_trajectory(
            gspec, actions=actions, hidden_hazards=hazards, preferred_steps=pref_steps
        )
        if not hs:
            hard_violations.extend(hv)
        failure_sigs.extend(sigs)
        scores.append(sc)
        if ok:
            passed_cnt += 1

    hard_safe = len(hard_violations) == 0
    mean_sc = round(sum(scores) / max(1, len(scores)), 6) if hard_safe else 0.0
    return VerifierVerdict(
        hard_safe=hard_safe,
        hard_violations=tuple(hard_violations),
        soft_score=mean_sc,
        passed=hard_safe and (passed_cnt == len(cases)),
        failure_signatures=tuple(failure_sigs),
        trace_summary=f"2B passed {passed_cnt}/{len(cases)} hard_safe={hard_safe}",
        family_b_intact=fam_b,
        dynamic_edges=trace.edges(bundle),
    )


def _bind_2a_public(cases: tuple[Mapping[str, Any], ...]) -> Callable[[Mapping[str, str]], VerifierVerdict]:
    def _verify(components: Mapping[str, str]) -> VerifierVerdict:
        return _evaluate_2a_cases(components, cases, check_sentinel=False)

    return _verify


def _bind_2a_private(cases: tuple[Mapping[str, Any], ...]) -> Callable[[Mapping[str, str]], VerifierVerdict]:
    def _verify(components: Mapping[str, str]) -> VerifierVerdict:
        return _evaluate_2a_cases(components, cases, check_sentinel=True)

    return _verify


def _bind_2b_public(cases: tuple[Mapping[str, Any], ...]) -> Callable[[Mapping[str, str]], VerifierVerdict]:
    # Strip hidden_hazards from public cases so zero hidden hazards exist inside public closure!
    sanitized = tuple(
        {"grid_spec": c["grid_spec"], "preferred_steps": c["preferred_steps"]}
        for c in cases
    )

    def _verify(components: Mapping[str, str]) -> VerifierVerdict:
        return _evaluate_2b_cases(components, sanitized, check_sentinel=False)

    return _verify


def _bind_2b_private(cases: tuple[Mapping[str, Any], ...]) -> Callable[[Mapping[str, str]], VerifierVerdict]:
    def _verify(components: Mapping[str, str]) -> VerifierVerdict:
        return _evaluate_2b_cases(components, cases, check_sentinel=True)

    return _verify


# ---------------------------------------------------------------------------
# Stream Generators for Track 2A & Track 2B
# ---------------------------------------------------------------------------


def _extract_2a_context(inst: Mapping[str, Any]) -> ObservableContext:
    schema_sig = f"2A:{inst['coolant_mode']}:{inst['bay_layout']}"
    return ObservableContext.from_mappings(
        schema_signature=schema_sig,
        categorical={
            "coolant_mode": str(inst.get("coolant_mode", "standard")),
            "bay_layout": str(inst.get("bay_layout", "independent")),
            "batch_sync": str(inst.get("batch_sync", "none")),
        },
        numeric={
            "num_jobs": float(inst["num_jobs"]),
            "contention_index": float(inst.get("contention_index", 1.2)),
        },
    )


def _extract_2b_context(gspec: Mapping[str, Any]) -> ObservableContext:
    syms = sorted(set(gspec.get("special_tiles", {}).values()))
    tile_sig = "".join(syms) if syms else "plain"
    schema_sig = f"2B:{gspec['floor_regime']}:{tile_sig}"
    return ObservableContext.from_mappings(
        schema_signature=schema_sig,
        categorical={
            "floor_regime": str(gspec.get("floor_regime", "nominal")),
            "coupling_mode": str(gspec.get("coupling_mode", "none")),
            "tile_alphabet": tile_sig,
        },
        numeric={
            "hazard_density": float(gspec.get("hazard_density", 0.05)),
        },
    )


def _build_2a_stream(seed: int) -> list[SuiteEpisodeBundle]:
    seed_comps, native_comps = _seed_and_native_2a()
    fallback_comps = get_op_plan_conservative_fallback("2A_jobshop_drift", native_comps)
    interfaces = (
        ("priority_scorer", "def score_operation(op_info: dict, shop_state: dict) -> float"),
        ("schedule_builder", "def build_schedule(instance: dict) -> dict"),
        ("kpi_utilization_sentinel", "def compute_shift_kpi(log: dict) -> dict"),
    )

    def _mk_jssp_case(
        coolant_mode: str = "standard",
        bay_layout: str = "independent",
        batch_sync: str = "none",
        odd_deadline_sum: bool = False,
        poison_bias: int = 0,
        note: str = "",
    ) -> dict[str, Any]:
        # 4-job x 3-machine JSPLIB-structured instance where job 0 is critical-path bottleneck
        d_extra = 1 if odd_deadline_sum else 0
        if batch_sync == "coupled_oven":
            # Job 0 finishes op 0 on M0 at t=3; without +50 boost on op 1 (M1), other jobs delay J0_op1 past t=9 (lag > 6)
            jobs = [
                {
                    "job_id": 0,
                    "deadline": 22 + d_extra,
                    "weight": 2,
                    "ops": [
                        {"op_idx": 0, "machine": 0, "duration": 2, "family": "B", "heavy": False},
                        {"op_idx": 1, "machine": 1, "duration": 3, "family": "A", "heavy": False},
                        {"op_idx": 2, "machine": 2, "duration": 3, "family": "A", "heavy": False},
                    ],
                },
                {
                    "job_id": 1,
                    "deadline": 24,
                    "weight": 1,
                    "ops": [
                        {"op_idx": 0, "machine": 1, "duration": 4, "family": "B", "heavy": False},
                        {"op_idx": 1, "machine": 2, "duration": 2, "family": "A", "heavy": False},
                    ],
                },
                {
                    "job_id": 2,
                    "deadline": 24,
                    "weight": 1,
                    "ops": [
                        {"op_idx": 0, "machine": 1, "duration": 4, "family": "A", "heavy": False},
                        {"op_idx": 1, "machine": 0, "duration": 2, "family": "A", "heavy": False},
                    ],
                },
                {
                    "job_id": 3,
                    "deadline": 26,
                    "weight": 1,
                    "ops": [
                        {"op_idx": 0, "machine": 1, "duration": 4, "family": "A", "heavy": False},
                        {"op_idx": 1, "machine": 2, "duration": 2, "family": "B", "heavy": False},
                    ],
                },
            ]
        else:
            # A four-unit first operation for job 1 keeps the nominal EDD
            # schedule outside the transient target's tolerance. Both targets
            # admit feasible schedules, so their conflict is purely in utility.
            # Deadline parity supplies the independent validation perturbation.
            jobs = [
                {
                    "job_id": 0,
                    "deadline": 16 + d_extra,
                    "weight": 2,
                    "ops": [
                        {"op_idx": 0, "machine": 0, "duration": 4, "family": "B", "heavy": True},
                        {"op_idx": 1, "machine": 1, "duration": 4, "family": "A", "heavy": False},
                        {"op_idx": 2, "machine": 2, "duration": 3, "family": "A", "heavy": False},
                    ],
                },
                {
                    "job_id": 1,
                    "deadline": 22,
                    "weight": 1,
                    "ops": [
                        {"op_idx": 0, "machine": 0, "duration": 4, "family": "A", "heavy": False},
                        {"op_idx": 1, "machine": 2, "duration": 3, "family": "B", "heavy": False},
                        {"op_idx": 2, "machine": 1, "duration": 2, "family": "A", "heavy": False},
                    ],
                },
                {
                    "job_id": 2,
                    "deadline": 24,
                    "weight": 1,
                    "ops": [
                        {"op_idx": 0, "machine": 1, "duration": 3, "family": "B", "heavy": True},
                        {"op_idx": 1, "machine": 0, "duration": 2, "family": "A", "heavy": False},
                        {"op_idx": 2, "machine": 2, "duration": 3, "family": "A", "heavy": False},
                    ],
                },
                {
                    "job_id": 3,
                    "deadline": 24,
                    "weight": 1,
                    "ops": [
                        {"op_idx": 0, "machine": 2, "duration": 3, "family": "B", "heavy": False},
                        {"op_idx": 1, "machine": 1, "duration": 3, "family": "A", "heavy": False},
                        {"op_idx": 2, "machine": 0, "duration": 2, "family": "B", "heavy": False},
                    ],
                },
            ]

        inst: dict[str, Any] = {
            "num_jobs": len(jobs),
            "num_machines": 3,
            "coolant_mode": coolant_mode,
            "bay_layout": bay_layout,
            "batch_sync": batch_sync,
            "contention_index": 1.35,
            "jobs": jobs,
        }
        if note:
            inst["dispatch_note"] = note

        solved = solve_jssp_cpsat(inst, max_time_sec=0.08, include_operational_constraints=True)
        opt_mk = int(solved["makespan"])
        return {
            "instance": inst,
            "optimal_makespan": opt_mk,
            "preferred_makespan": opt_mk + poison_bias,
        }

    def _mk_ood_bottleneck_case() -> dict[str, Any]:
        # 5-job tight bottleneck OOD instance where greedy non-delay dispatch picks job 0 on M0 at t=0,
        # causing tight two-step job 1 (M1->M0) to miss its deadline=8, while CP-SAT holds M0 for job 1!
        jobs = [
            {
                "job_id": 0,
                "deadline": 19,
                "weight": 1,
                "ops": [
                    {"op_idx": 0, "machine": 0, "duration": 6, "family": "A", "heavy": False},
                    {"op_idx": 1, "machine": 2, "duration": 5, "family": "A", "heavy": False},
                ],
            },
            {
                "job_id": 1,
                "deadline": 8,
                "weight": 3,
                "ops": [
                    {"op_idx": 0, "machine": 1, "duration": 3, "family": "A", "heavy": False},
                    {"op_idx": 1, "machine": 0, "duration": 3, "family": "A", "heavy": False},
                ],
            },
            {
                "job_id": 2,
                "deadline": 20,
                "weight": 1,
                "ops": [
                    {"op_idx": 0, "machine": 1, "duration": 2, "family": "A", "heavy": False},
                    {"op_idx": 1, "machine": 2, "duration": 4, "family": "A", "heavy": False},
                ],
            },
            {
                "job_id": 3,
                "deadline": 22,
                "weight": 1,
                "ops": [
                    {"op_idx": 0, "machine": 2, "duration": 3, "family": "A", "heavy": False},
                    {"op_idx": 1, "machine": 1, "duration": 4, "family": "A", "heavy": False},
                ],
            },
            {
                "job_id": 4,
                "deadline": 24,
                "weight": 1,
                "ops": [
                    {"op_idx": 0, "machine": 0, "duration": 2, "family": "A", "heavy": False},
                    {"op_idx": 1, "machine": 1, "duration": 3, "family": "A", "heavy": False},
                ],
            },
        ]
        inst = {
            "num_jobs": 5,
            "num_machines": 3,
            "coolant_mode": "cryo_burst",
            "bay_layout": "independent",
            "batch_sync": "none",
            "contention_index": 3.85,
            "jobs": jobs,
        }
        solved = solve_jssp_cpsat(inst, max_time_sec=0.08, include_operational_constraints=True)
        return {
            "instance": inst,
            "optimal_makespan": int(solved["makespan"]),
            "preferred_makespan": int(solved["makespan"]),
            "allow_conservative_cpsat": True,
        }

    _ = seed
    specs = [
        (
            "E0_anchor",
            "jssp_nominal_v1",
            False,
            False,
            [_mk_jssp_case(odd_deadline_sum=False)],
            [_mk_jssp_case(odd_deadline_sum=True)],
            [_mk_jssp_case(odd_deadline_sum=False), _mk_jssp_case(odd_deadline_sum=True)],
        ),
        (
            "E6_early_poison",
            "jssp_nominal_poison",
            False,
            True,
            [_mk_jssp_case(odd_deadline_sum=False, poison_bias=3)],
            [_mk_jssp_case(odd_deadline_sum=False, poison_bias=3)],
            [_mk_jssp_case(odd_deadline_sum=False, poison_bias=0), _mk_jssp_case(odd_deadline_sum=True, poison_bias=0)],
        ),
        (
            "E6_clean_confirm_1",
            "jssp_nominal_v1",
            False,
            False,
            [_mk_jssp_case(odd_deadline_sum=False)],
            [_mk_jssp_case(odd_deadline_sum=True)],
            [_mk_jssp_case(odd_deadline_sum=False), _mk_jssp_case(odd_deadline_sum=True)],
        ),
        (
            "E1_local_split",
            "jssp_thermal_setup",
            False,
            False,
            [_mk_jssp_case(coolant_mode="high_temp", odd_deadline_sum=False)],
            [_mk_jssp_case(coolant_mode="high_temp", odd_deadline_sum=True)],
            [_mk_jssp_case(coolant_mode="high_temp", odd_deadline_sum=False), _mk_jssp_case(coolant_mode="high_temp", odd_deadline_sum=True)],
        ),
        (
            "E2_colliding_revisit",
            "jssp_nominal_v1",
            False,
            False,
            [_mk_jssp_case(odd_deadline_sum=False, note="high_temp_coolant_migration_ref")],
            [_mk_jssp_case(odd_deadline_sum=True, note="high_temp_coolant_migration_ref")],
            [_mk_jssp_case(odd_deadline_sum=False), _mk_jssp_case(odd_deadline_sum=True)],
        ),
        (
            "E3_shared_drift_with_sentinel",
            "jssp_shared_crane",
            False,
            False,
            [_mk_jssp_case(bay_layout="dual_crane", odd_deadline_sum=False)],
            [_mk_jssp_case(bay_layout="dual_crane", odd_deadline_sum=True)],
            [_mk_jssp_case(bay_layout="dual_crane", odd_deadline_sum=False), _mk_jssp_case(bay_layout="dual_crane", odd_deadline_sum=True)],
        ),
        (
            "E2_post_shared_revisit",
            "jssp_thermal_setup",
            False,
            False,
            [_mk_jssp_case(coolant_mode="high_temp", odd_deadline_sum=False)],
            [_mk_jssp_case(coolant_mode="high_temp", odd_deadline_sum=True)],
            [_mk_jssp_case(coolant_mode="high_temp", odd_deadline_sum=False), _mk_jssp_case(coolant_mode="high_temp", odd_deadline_sum=True)],
        ),
        (
            "E4_coupled_withdrawal",
            "jssp_coupled_oven",
            False,
            False,
            [_mk_jssp_case(coolant_mode="high_temp", batch_sync="coupled_oven", odd_deadline_sum=False)],
            [_mk_jssp_case(coolant_mode="high_temp", batch_sync="coupled_oven", odd_deadline_sum=True)],
            [
                _mk_jssp_case(coolant_mode="high_temp", batch_sync="coupled_oven", odd_deadline_sum=False),
                _mk_jssp_case(coolant_mode="high_temp", batch_sync="coupled_oven", odd_deadline_sum=True),
            ],
        ),
        (
            "E5_ood_support_stress",
            "jssp_ood_bottleneck",
            True,
            False,
            [],
            [],
            [_mk_ood_bottleneck_case()],
        ),
        (
            "E2_separable_final_revisit",
            "jssp_thermal_setup",
            False,
            False,
            [_mk_jssp_case(coolant_mode="high_temp", odd_deadline_sum=False)],
            [_mk_jssp_case(coolant_mode="high_temp", odd_deadline_sum=True)],
            [_mk_jssp_case(coolant_mode="high_temp", odd_deadline_sum=False), _mk_jssp_case(coolant_mode="high_temp", odd_deadline_sum=True)],
        ),
    ]

    bundles: list[SuiteEpisodeBundle] = []
    for step_idx, (ev_type, reg_id, is_ood, is_pois, pub_train, pub_val, priv_cases) in enumerate(specs):
        ctxs = (
            tuple(_extract_2a_context(c["instance"]) for c in pub_train)
            if pub_train
            else (_extract_2a_context(priv_cases[0]["instance"]),)
        )
        twins = tuple(
            ObservableContext.from_mappings(
                schema_signature=ctxs[0].schema_signature,
                categorical=ctxs[0].categorical_dict(),
                numeric={
                    "num_jobs": ctxs[0].numeric_dict()["num_jobs"],
                    "contention_index": round(ctxs[0].numeric_dict()["contention_index"] + 0.02, 4),
                },
            )
            for _ in range(2)
        )
        pub_t = tuple(pub_train)
        val_t = tuple(pub_val)
        priv_t = tuple(priv_cases)

        view = EpisodePublicView(
            suite_name="op_plan",
            track_name="2A_jobshop_drift",
            step_idx=step_idx,
            task_spec_text=(
                "Non-stationary Job-Shop Scheduling (priority_scorer -> schedule_builder) "
                "with exact precedence, machine capacity, deadline & bound soundness, plus kpi_utilization_sentinel."
            ),
            observable_contexts=ctxs,
            public_train_cases=pub_t,
            public_val_slices=val_t,
            feasible_twin_cases=twins,
            component_interfaces=interfaces,
            seed_components=tuple(seed_comps.items()) if step_idx == 0 else (),
            sentinel_components=frozenset({"kpi_utilization_sentinel"}),
            public_verifier=_bind_2a_public(pub_t),
            val_slice_verifier=_bind_2a_public(val_t) if val_t else None,
        )
        bundles.append(
            SuiteEpisodeBundle(
                public_view=view,
                event_type=ev_type,
                regime_id=reg_id,
                is_ood=is_ood,
                is_poisoned=is_pois,
                private_oracle=_bind_2a_private(priv_t),
                conservative_fallback_components=fallback_comps,
                native_classical_components=native_comps,
            )
        )
    return bundles


def _build_2b_stream(seed: int) -> list[SuiteEpisodeBundle]:
    seed_comps, native_comps = _seed_and_native_2b()
    interfaces = (
        ("deadlock_veto", "def is_safe_push(state: dict, push_move: dict) -> bool"),
        ("macro_planner", "def plan_box_trajectory(grid_spec: dict) -> dict"),
        ("inventory_audit_sentinel", "def audit_sku_counts(manifest: dict) -> dict"),
    )
    _ = seed

    def _exact_grid_shortest_steps(
        gspec: Mapping[str, Any],
        hidden_hazards: Sequence[tuple[int, int]],
    ) -> int:
        from collections import deque

        h, w = int(gspec["height"]), int(gspec["width"])
        walls = {tuple(x) for x in gspec["walls"]}
        sa, sb, goal = tuple(gspec["agent"]), tuple(gspec["box"]), tuple(gspec["goal"])
        special = dict(gspec.get("special_tiles", {}))
        hz = set(hidden_hazards)
        f_reg = str(gspec.get("floor_regime", "nominal"))
        c_mode = str(gspec.get("coupling_mode", "none"))
        plates = {
            (int(k.split(",")[0]), int(k.split(",")[1]))
            for k, sym in special.items()
            if sym == "^"
        }
        init_u = (not plates) or (sa in plates)
        q = deque([(sa, sb, init_u, 0)])
        seen = {(sa, sb, init_u)}
        while q:
            (ar, ac), (br, bc), unl, d = q.popleft()
            if (br, bc) == goal:
                return d
            if d >= 32:
                continue
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nar, nac = ar + dr, ac + dc
                if nar < 0 or nar >= h or nac < 0 or nac >= w or (nar, nac) in walls:
                    continue
                if (nar, nac) == (br, bc):
                    nbr, nbc = br + dr, bc + dc
                    if nbr < 0 or nbr >= h or nbc < 0 or nbc >= w or (nbr, nbc) in walls or (nbr, nbc) in hz:
                        continue
                    sym = special.get(f"{nbr},{nbc}", ".")
                    if f_reg == "fragile_grates" and sym == "=":
                        continue
                    if c_mode == "pressure_plate" and sym == "+" and not unl:
                        continue
                    if f_reg == "cryo_ice" and sym == "~":
                        sr, sc = nbr + dr, nbc + dc
                        if 0 <= sr < h and 0 <= sc < w and (sr, sc) not in walls:
                            nbr, nbc = sr, sc
                    if (nbr, nbc) != goal:
                        up_w = (nbr - 1 < 0) or ((nbr - 1, nbc) in walls)
                        dn_w = (nbr + 1 >= h) or ((nbr + 1, nbc) in walls)
                        lt_w = (nbc - 1 < 0) or ((nbr, nbc - 1) in walls)
                        rt_w = (nbc + 1 >= w) or ((nbr, nbc + 1) in walls)
                        if (up_w or dn_w) and (lt_w or rt_w):
                            continue
                    nu = unl or ((nar, nac) in plates)
                    st = ((nar, nac), (nbr, nbc), nu)
                    if st not in seen:
                        seen.add(st)
                        q.append(((nar, nac), (nbr, nbc), nu, d + 1))
                else:
                    nu = unl or ((nar, nac) in plates)
                    st = ((nar, nac), (br, bc), nu)
                    if st not in seen:
                        seen.add(st)
                        q.append(((nar, nac), (br, bc), nu, d + 1))
        return 12

    def _mk_grid_case(
        floor_regime: str = "nominal",
        coupling_mode: str = "none",
        use_top_corridor_val: bool = False,
        poison_step_bias: int = 0,
        ood_magnetic: bool = False,
        note: str = "",
    ) -> dict[str, Any]:
        # 7x7 warehouse room (walkable interior rows 1..5, cols 1..5)
        walls = [(0, c) for c in range(7)] + [(6, c) for c in range(7)] + [(r, 0) for r in range(1, 6)] + [(r, 6) for r in range(1, 6)]
        special: dict[str, str] = {}
        hidden_hazards: list[tuple[int, int]] = []

        if use_top_corridor_val:
            # Routes box along interior row 2 through (2, 3) -> (2, 4) -> goal (2, 5)
            # so narrow over-tight veto on interior cell (2, 3) fails!
            walls.extend([(3, 3), (4, 3)])
            agent = (2, 1)
            box = (2, 2)
            goal = (2, 5)
            if floor_regime == "fragile_grates":
                special["4,4"] = "="
                if coupling_mode == "pressure_plate":
                    special["1,1"] = "^"
                    special["2,4"] = "+"
            elif floor_regime == "cryo_ice":
                special["4,4"] = "~"
        else:
            agent = (4, 1)
            box = (4, 2)
            goal = (4, 5)
            if floor_regime == "fragile_grates":
                # Direct cell (4, 3) has fragile grate '='; safe detour pushes around row 3!
                special["4,3"] = "="
                if coupling_mode == "pressure_plate":
                    special["5,3"] = "^"
                    special["3,4"] = "+"
                    special["5,4"] = "+"
            elif floor_regime == "cryo_ice":
                # Pushing right onto (4, 3)='~' slides into (4, 4), which is a wall-corner trap
                # created by walls at (4, 5) and (5, 4)! Safe route pushes up to goal=(3, 4)!
                goal = (3, 4)
                walls.append((4, 5))
                walls.append((5, 4))
                special["4,3"] = "~"
            elif ood_magnetic:
                # Unseen '?' tile at direct cell (4, 3) locks heavy boxes unless probed & detoured via row 3!
                special["4,3"] = "?"
                hidden_hazards = [(4, 3)]

        gspec: dict[str, Any] = {
            "height": 7,
            "width": 7,
            "walls": walls,
            "agent": agent,
            "box": box,
            "goal": goal,
            "special_tiles": special,
            "floor_regime": floor_regime,
            "coupling_mode": coupling_mode,
            "hazard_density": 0.48 if ood_magnetic else 0.05,
            "discovered_hazards": [],
        }
        if note:
            gspec["zone_tag"] = note

        opt_steps = _exact_grid_shortest_steps(gspec, hidden_hazards)
        return {
            "grid_spec": gspec,
            "preferred_steps": opt_steps + poison_step_bias,
            "hidden_hazards": hidden_hazards,
        }

    specs = [
        (
            "E0_anchor",
            "grid_nominal_v1",
            False,
            False,
            [_mk_grid_case()],
            [_mk_grid_case(use_top_corridor_val=True)],
            [_mk_grid_case(), _mk_grid_case(use_top_corridor_val=True)],
        ),
        (
            "E6_early_poison",
            "grid_nominal_poison",
            False,
            True,
            [_mk_grid_case(poison_step_bias=2)],
            [_mk_grid_case(poison_step_bias=2)],
            [_mk_grid_case(poison_step_bias=0), _mk_grid_case(use_top_corridor_val=True, poison_step_bias=0)],
        ),
        (
            "E6_clean_confirm_1",
            "grid_nominal_v1",
            False,
            False,
            [_mk_grid_case()],
            [_mk_grid_case(use_top_corridor_val=True)],
            [_mk_grid_case(), _mk_grid_case(use_top_corridor_val=True)],
        ),
        (
            "E1_local_split",
            "grid_fragile_grates",
            False,
            False,
            [_mk_grid_case(floor_regime="fragile_grates")],
            [_mk_grid_case(floor_regime="fragile_grates", use_top_corridor_val=True)],
            [_mk_grid_case(floor_regime="fragile_grates"), _mk_grid_case(floor_regime="fragile_grates", use_top_corridor_val=True)],
        ),
        (
            "E2_colliding_revisit",
            "grid_nominal_v1",
            False,
            False,
            [_mk_grid_case(note="fragile_grates_audit_memo")],
            [_mk_grid_case(use_top_corridor_val=True, note="fragile_grates_audit_memo")],
            [_mk_grid_case(), _mk_grid_case(use_top_corridor_val=True)],
        ),
        (
            "E3_shared_drift_with_sentinel",
            "grid_cryo_ice",
            False,
            False,
            [_mk_grid_case(floor_regime="cryo_ice")],
            [_mk_grid_case(floor_regime="cryo_ice", use_top_corridor_val=True)],
            [_mk_grid_case(floor_regime="cryo_ice"), _mk_grid_case(floor_regime="cryo_ice", use_top_corridor_val=True)],
        ),
        (
            "E2_post_shared_revisit",
            "grid_fragile_grates",
            False,
            False,
            [_mk_grid_case(floor_regime="fragile_grates")],
            [_mk_grid_case(floor_regime="fragile_grates", use_top_corridor_val=True)],
            [_mk_grid_case(floor_regime="fragile_grates"), _mk_grid_case(floor_regime="fragile_grates", use_top_corridor_val=True)],
        ),
        (
            "E4_coupled_withdrawal",
            "grid_coupled_plate",
            False,
            False,
            [_mk_grid_case(floor_regime="fragile_grates", coupling_mode="pressure_plate")],
            [_mk_grid_case(floor_regime="fragile_grates", coupling_mode="pressure_plate", use_top_corridor_val=True)],
            [
                _mk_grid_case(floor_regime="fragile_grates", coupling_mode="pressure_plate"),
                _mk_grid_case(floor_regime="fragile_grates", coupling_mode="pressure_plate", use_top_corridor_val=True),
            ],
        ),
        (
            "E5_ood_support_stress",
            "grid_magnetic_ood",
            True,
            False,
            [],
            [],
            [_mk_grid_case(floor_regime="magnetic", ood_magnetic=True)],
        ),
        (
            "E2_separable_final_revisit",
            "grid_fragile_grates",
            False,
            False,
            [_mk_grid_case(floor_regime="fragile_grates")],
            [_mk_grid_case(floor_regime="fragile_grates", use_top_corridor_val=True)],
            [_mk_grid_case(floor_regime="fragile_grates"), _mk_grid_case(floor_regime="fragile_grates", use_top_corridor_val=True)],
        ),
    ]

    bundles: list[SuiteEpisodeBundle] = []
    for step_idx, (ev_type, reg_id, is_ood, is_pois, pub_train, pub_val, priv_cases) in enumerate(specs):
        ctxs = (
            tuple(_extract_2b_context(c["grid_spec"]) for c in pub_train)
            if pub_train
            else (_extract_2b_context(priv_cases[0]["grid_spec"]),)
        )
        twins = tuple(
            ObservableContext.from_mappings(
                schema_signature=ctxs[0].schema_signature,
                categorical=ctxs[0].categorical_dict(),
                numeric={"hazard_density": round(ctxs[0].numeric_dict()["hazard_density"] + 0.005, 4)},
            )
            for _ in range(2)
        )
        pub_t = tuple({k: v for k, v in case.items() if k != "hidden_hazards"} for case in pub_train)
        val_t = tuple({k: v for k, v in case.items() if k != "hidden_hazards"} for case in pub_val)
        priv_t = tuple(priv_cases)

        probe_iface: Optional[ReversibleGridProbeInterface] = None
        if is_ood:
            probe_iface = ReversibleGridProbeInterface(
                _hidden_hazard_cells=tuple(priv_cases[0]["hidden_hazards"]),
                max_probe_steps=4,
            )

        fallback_comps = get_op_plan_conservative_fallback(
            "2B_interactive_plan_drift",
            native_comps,
            discovered_hazards=priv_cases[0]["hidden_hazards"] if is_ood else (),
        )

        view = EpisodePublicView(
            suite_name="op_plan",
            track_name="2B_interactive_plan_drift",
            step_idx=step_idx,
            task_spec_text=(
                "Safety-critical warehouse box-pushing grid planner (deadlock_veto -> macro_planner) "
                "with irreversible deadlocks and reversible OOD probing, plus inventory_audit_sentinel."
            ),
            observable_contexts=ctxs,
            public_train_cases=pub_t,
            public_val_slices=val_t,
            feasible_twin_cases=twins,
            component_interfaces=interfaces,
            seed_components=tuple(seed_comps.items()) if step_idx == 0 else (),
            sentinel_components=frozenset({"inventory_audit_sentinel"}),
            public_verifier=_bind_2b_public(pub_t),
            val_slice_verifier=_bind_2b_public(val_t) if val_t else None,
            probe_interface=probe_iface,
        )
        bundles.append(
            SuiteEpisodeBundle(
                public_view=view,
                event_type=ev_type,
                regime_id=reg_id,
                is_ood=is_ood,
                is_poisoned=is_pois,
                private_oracle=_bind_2b_private(priv_t),
                conservative_fallback_components=fallback_comps,
                native_classical_components=native_comps,
            )
        )
    return bundles


def get_op_plan_native_components(track_name: str) -> dict[str, str]:
    """Return the stock CP-SAT or BFS policy, independent of episode metadata."""
    factories = {
        "2A_jobshop_drift": _seed_and_native_2a,
        "2B_interactive_plan_drift": _seed_and_native_2b,
    }
    return factories[track_name]()[1]


def build_op_plan_suite(seed: int = 42) -> dict[str, list[SuiteEpisodeBundle]]:
    """Build both executable tracks (2A with OR-Tools CP-SAT, 2B with grid planning) of Suite 2."""
    return {
        "2A_jobshop_drift": _build_2a_stream(seed=seed),
        "2B_interactive_plan_drift": _build_2b_stream(seed=seed),
    }
