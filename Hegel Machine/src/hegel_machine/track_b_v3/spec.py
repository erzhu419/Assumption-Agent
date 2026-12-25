"""Inert Stage 1 plans, validation, clocks, controller projection and test fixtures."""
from __future__ import annotations

import csv
from dataclasses import asdict
from decimal import Decimal
from functools import cache
from io import StringIO
import math
from statistics import fmean, median

from ..track_b import bridge_b255 as b, bridge_eval
from ..track_b.bridge_b255 import (
    B, ECHO_TOLERANCE, FLOORS, GAMMA, HEALTH, MEASURED_COLUMNS, ROW_METADATA,
    SCALE, STANDARD_COLUMNS, TARGET, UPSTREAM, crossed, finite, require,
)
from ..track_b.bridge_replay import PublicInput, decide as decide_public, project as project_public
from ..track_b.bridge_timing import CLEANUP, PREOPEN, STRESS, Profile, _price

PROTOCOL_V3 = "HEGEL-TRACKB-MK2-V3-STAGE1"
V3_BLOCKS = ("V3-L1", "V3-L2-LOCK")
V3_GROSS_CAP = 120
V3_REQUEST_HARD_CAP_S = 54.0
V3_INITIAL_WALLET = 337
V3_STAGE1_FLOOR_WALLET = 97
V3_RESERVE_POLICY = "explicit_stage1_97_credit_floor_defer_w0"
V3_HOLDS = dict(washout_s=None, reset_qualified=False, qualified_for_p1=False,
                reference_population_qualified=False, authorized=False, v3_l1_held=True,
                v3_l2_lock_held=True, v3_w0_held=True, stage2_held=True)

TURN60_ARCHIVE_FILE = "docs/track_b/TRACKB_TURN60_B2_R2_ARCHIVE.json"
TURN60_ARCHIVE_BYTES = 17364
TURN60_ARCHIVE_SHA256 = "d61135f228cd093e32cf000541b5c4d12b61dabcf2cc76db3bb6091b783ebbad"
TURN60_RULING_SHA256 = "1d642842f94d873d16f6fdca5a97e086d5e5ab7a005233f1b7521e61b711a13a"
TURN60_VERIFY_SHA256 = "54e4825af29946f0d22113eef7d743c199c6ba44f0f86f608a4dfecf9017c49c"
TURN60_POSTFLIGHT_IDS_SHA256 = "cf5b4d234172512de2e4d2524e165a0e2ade0042d378cc37cecbeb945b993546"
TURN60_B2_R2_SESSION_ID = "0eeb4273-d7f9-4c92-aad0-d1ed6a322bdd"
TURN60_B2_R2_RECON_TX_ID = "cfa3b267-baee-4528-a3a9-e6847d5ef0b7"
TURN60_B2_R2_CHARGE_TX_ID = "5ff7e7a9-2aed-4052-9b0f-89bac562dbbf"
V1_PINNED_MODULES = {
    "bridge_b255.py": "862ccc458214d2a509f8f684d1b4f408c7d5b0006c81cfcfb8703ec562d6b1ae",
    "bridge_timing.py": "1ff8dc0cb79b6656bddb64fe01384605014fd3067d8a81f481801211436f3898",
    "bridge_eval.py": "d6dc04c4d782c209760a57dde322f8e4708ddc37cb3fca443c7431afb249fed9",
    "live_b1_transport.py": "e4c336fef319eedc4d71427f6a48f962e4576ac88d717c5fd43a2f2244170b11",
    "live_b2_transport.py": "e7045c3d516a3207e6e270d44508ddd05a2918ffeeca54c9ffafe0386ad9bb97",
}
CALIBRATION_SHA256 = "d83719566d5dd9c0d937dbd466f3b9abb8bd01d16554715065df4f89690738ae"
C3_L2_CSV_SHA256 = "a5e101b849d51245f3a5304825e6e793320c5b5872c88a4f52526d141bf32a02"
C3_L2_CSV_BYTES = 165821
VIS1_REF, IR1_REF = 10712.5, 15626.5
M2_WINDOW = 16
ENCODER_CONSISTENCY_TOLERANCE_DEG = 1.5
_ENCODER_LIMIT = Decimal(str(ENCODER_CONSISTENCY_TOLERANCE_DEG))
_ENCODERS = {"pol_1": "angle_1_digital", "pol_2": "angle_2_digital"}
PHASE = 2.004950287602298
SUPPORT = {"pos": (0.0, 718.2446712001276), "neg": (3.0, 716.1279864099595)}
S1_CONFIG = dict(diode_vis_1=1, t_vis_1=3, diode_ir_1=2, t_ir_1=3)
_ACTIONS = (-B, 0, B)


def v3_l1_plan(opening_direction: int):
    require(type(opening_direction) is int and opening_direction in (1, -1), "invalid opening direction")
    return b.sweeps(opening_direction)


def v3_l2_plan(fault_sign: int, probe_first: bool, action: int, *, reset_rows: int = 16):
    """An inert six-request leaf. Each arm starts with a full neutral window."""
    require(type(fault_sign) is int and fault_sign in (-1, 1) and type(probe_first) is bool
            and type(action) is int and action in _ACTIONS, "invalid sign, order or action")
    require(type(reset_rows) is int and reset_rows == M2_WINDOW, "invalid neutral reset length")

    def neutral(tag):
        steps = b._reset(1, tag)
        steps[-1][1] = reset_rows
        return steps

    plan = [b._setup(True) + b._read(16, "open")]
    for i, probe in enumerate((probe_first, not probe_first)):
        tag = "probe" if probe else "align"
        prefix = neutral(tag) + b._mode("N")
        for label in ("prefix_anchor", "prefix"):
            prefix += b._p(fault_sign * b.D) + b._read(1, tag + "/" + label)
        plan.append(prefix)
        if probe:
            plan.append(b._read(1, "probe/macro_anchor") + b._theta(b.F)
                        + b._read(1, "probe/diagnostic") + b._theta(0) + b._read(1, "probe/restore"))
        serve = b._read(1, tag + "/service_anchor")
        for j in range(1, 13):
            serve += b._p(fault_sign * b.D + (action if probe else 0)) + b._read(1, tag + f"/service{j}")
        plan.append(serve + (neutral("final") if i else []))
    return plan


def v3_l2_diagnostic_index(probe_first: bool) -> int:
    require(type(probe_first) is bool, "invalid arm order")
    return 2 if probe_first else 4


def v3_l2_probe_service_index(probe_first: bool) -> int:
    return v3_l2_diagnostic_index(probe_first) + 1


def v3_l2_align_prefix_index(probe_first: bool) -> int:
    require(type(probe_first) is bool, "invalid arm order")
    return 4 if probe_first else 1


def v3_l2_probe_prefix_index(probe_first: bool) -> int:
    return v3_l2_diagnostic_index(probe_first) - 1


def v3_l2_compatible_plans(fault_sign: int, probe_first: bool, completed: int, committed_action: int | None):
    """Never drop a possible service path before the diagnostic has returned."""
    require(type(completed) is int and 0 <= completed <= 6, "invalid request count")
    require(committed_action is None or type(committed_action) is int and committed_action in _ACTIONS,
            "invalid committed action")
    pending = committed_action is None or completed <= v3_l2_diagnostic_index(probe_first)
    plans = [v3_l2_plan(fault_sign, probe_first, a) for a in (_ACTIONS if pending else (committed_action,))]
    require(all(p[:completed] == plans[0][:completed] for p in plans), "incompatible execution histories")
    return plans


def v3_frame_map(block, schedule):
    """Carry motor and detector settings through bare anchors across requests."""
    require(block in V3_BLOCKS, "unknown Stage 1 block")
    settings = UPSTREAM.copy()
    frames = []
    for q, steps in enumerate(schedule):
        index = 0
        changed = False
        for op, key, value in steps:
            if op == "SET":
                require(key not in UPSTREAM or type(value) is int and value == UPSTREAM[key],
                        "changed upstream detector setting")
                settings[key] = value
                changed = True
                continue
            require(op == "MSR" and type(key) is int and key > 0, "invalid command")
            for local in range(key):
                frames.append(dict(settings, block=block, request=q, index=index, local=local,
                                   label=value, intervention=int(changed and local == 0)))
                index += 1
            changed = False
    return frames


def validate_v3_request(block, schedule, q, rows, *, opening=None):
    """Validate the complete request in device order and carry the original health reference."""
    require(type(q) is int and 0 <= q < len(schedule), "invalid request index")
    targets = [r for r in v3_frame_map(block, schedule) if r["request"] == q]
    require(targets and len(rows) == len(targets) and isinstance(rows[0], dict), "incomplete request")
    columns = rows[0].keys() - ROW_METADATA
    require(columns in (MEASURED_COLUMNS, STANDARD_COLUMNS), "unexpected hardware columns")
    fields = columns | ROW_METADATA
    previous = None
    for row, target in zip(rows, targets, strict=True):
        require(isinstance(row, dict) and row.keys() == fields and all(finite(row[k]) for k in columns),
                "missing or nonfinite readback")
        for key, wanted in target.items():
            if key in _ENCODERS:
                commanded = Decimal(str(wanted))
                require(abs(Decimal(str(row[key])) - commanded) <= ECHO_TOLERANCE, "motor echo")
                require(abs(Decimal(str(row[_ENCODERS[key]])) - commanded) <= _ENCODER_LIMIT,
                        "digital encoder outside command tolerance")
            else:
                require(type(row[key]) is type(wanted) and row[key] == wanted,
                        "identity, intervention or discrete readback")
        require(type(row["counter"]) is int and (previous is None or
                row["counter"] == previous["counter"] + 1 and row["timestamp"] > previous["timestamp"]),
                "duplicate or reordered observation")
        previous = row
        for key, floor in FLOORS.items():
            require(0 <= row[key] < .95 * 65535, "ADC range")
            if row["blue"] and row[key] <= floor:
                require(block == "V3-L1" and key in ("ir_3", "vis_3") and crossed(row), "unexpected optical floor")
    for label, burst in b.groups(rows).items():
        if label == "blank":
            require(len(burst) == 4 and median(r["vis_3"] for r in burst) <= 2
                    and median(r["ir_3"] for r in burst) <= 5, "blank")
        if label in ("open", "close") or label.endswith("/return"):
            tail = tuple(fmean(r[k] for r in burst[-4:]) for k in ("vis_3", "vis_1", "ir_1"))
            require(len(burst) >= 4 and min(tail) > 0 and abs(tail[0] - HEALTH) <= .05 * HEALTH, "health")
            if opening is None:
                opening = tail
            require(len(opening) == 3 and all(finite(y) and y > 0 and abs(x - y) <= .03 * y
                                               for x, y in zip(tail, opening, strict=True)), "center drift")
    return opening


def public_trace_v3(arm, prefix, diagnostic=None):
    """The frozen decision function receives only an immutable three-field projection."""
    public: PublicInput = project_public(arm, prefix, diagnostic)
    return dict(public=asdict(public), decision=decide_public(public))


def _frame_costs(schedule, q):
    """Attach all preceding writes and absolute motor travel to the next reading."""
    require(type(q) is int and 0 <= q < len(schedule), "unknown timing request")
    positions = dict(pol_1=Decimal(0), pol_2=Decimal(0))
    setup = travel = Decimal(0)
    for index, steps in enumerate(schedule[:q+1]):
        for op, key, value in steps:
            if op == "SET":
                setup += Decimal(".005")
                if key in positions:
                    target = Decimal(str(value))
                    setup += Decimal(".05")
                    travel += abs(target - positions[key])
                    positions[key] = target
            else:
                require(op == "MSR" and type(key) is int and key > 0, "invalid timing operation")
                if index == q:
                    yield setup, travel
                    for _ in range(key - 1):
                        yield Decimal(0), Decimal(0)
                setup = travel = Decimal(0)


def v3_derive_timing(schedule, q, rows, wall_s, current: Profile):
    """Estimate the frozen device rates and remove the unseen first frame exactly once."""
    require(isinstance(current, Profile) and all(finite(v) and v >= 0 for v in asdict(current).values()),
            "invalid timing profile")
    costs = list(_frame_costs(schedule, q))
    require(costs and len(rows) == len(costs) and finite(wall_s) and 0 < wall_s < V3_REQUEST_HARD_CAP_S,
            "invalid response or wall duration")
    require(all(finite(r["timestamp"]) and r["intervention"] == int(bool(setup))
                for r, (setup, _) in zip(rows, costs, strict=True)), "invalid timing readback")
    stamps = [Decimal(str(r["timestamp"])) for r in rows]
    wall = Decimal(str(wall_s))
    span = stamps[-1] - stamps[0]
    require(span <= wall, "device span exceeds wall duration")
    cadence, stationary, moving = [], [], []
    for i, (setup, travel) in enumerate(costs[1:], 1):
        dt = stamps[i] - stamps[i-1]
        require(dt > 0, "invalid timing order")
        if travel:
            moving.append((travel, dt - setup))
        elif setup:
            stationary.append(max(Decimal(0), dt - setup))
        else:
            cadence.append(dt)
    rates = {}
    if cadence:
        rates["cadence"] = median(cadence)
    if stationary:
        rates["first"] = median(stationary)
    first = rates.get("first", Decimal(str(current.first)))
    if moving:
        rates["motion"] = (sum(max(Decimal(0), dt - first) for _, dt in moving)
                           / sum(travel for travel, _ in moving))
    setup, travel = costs[0]
    unseen = setup + travel * rates.get("motion", Decimal(str(current.motion)))
    unseen += first if setup else rates.get("cadence", Decimal(str(current.cadence)))
    rates["overhead"] = max(Decimal(0), wall - span - unseen)
    return {key: float(rate) for key, rate in rates.items()}


@cache
def _admission_families():
    """Canonical leaf sets for checking the caller cannot omit an expensive action."""
    days = [(0, (v3_l1_plan(direction),)) for direction in (-1, 1)]
    locks = [(v3_l2_probe_service_index(first), tuple(v3_l2_compatible_plans(sign, first, 0, None)))
             for sign in (-1, 1) for first in (False, True)]
    return days + locks


def v3_boundary(schedules, completed, *, elapsed, deadline_remaining, host_spent=0., host_bound=0.,
                host_limit=1., observed=STRESS, boot_complete=True, positions_verified=True,
                fresh=True, ambiguous=False, cap_s=V3_GROSS_CAP):
    """Admit the worst compatible continuation. Elapsed already includes host work."""
    require(positions_verified is True and fresh is True and ambiguous is False, "unverified boundary")
    require(all(finite(v) and v >= 0 for v in
                (elapsed, deadline_remaining, host_spent, host_bound, host_limit, cap_s))
            and 0 < cap_s <= V3_GROSS_CAP and host_spent <= elapsed and type(boot_complete) is bool,
            "invalid boundary clock")
    require(schedules and schedules[0] and schedules[0][0], "missing schedule")
    if isinstance(schedules[0][0][0], str):
        schedules = [schedules]
    first = schedules[0]
    require(type(completed) is int and 0 <= completed <= len(first)
            and all(plan[:completed] == first[:completed] for plan in schedules),
            "invalid boundary index or histories")
    require(any((len(schedules) == len(leaves) and all(leaf in schedules for leaf in leaves))
                or (len(schedules) == 1 and completed >= service and first in leaves)
                for service, leaves in _admission_families()), "missing or incompatible Stage 1 branches")
    allowance = max(1., host_bound or host_limit)
    require(host_spent <= allowance <= host_limit <= (1. if len(first) == 2 else 2.),
            "invalid or exhausted host allowance")
    require(isinstance(observed, Profile), "missing timing profile")
    model = STRESS.observe(**asdict(observed))
    require((boot_complete and elapsed >= PREOPEN + model.boot)
            or (not boot_complete and completed == elapsed == 0), "invalid opening")
    remaining = []
    for plan in schedules:
        positions = dict(pol_1=0., pol_2=0.)
        # Elapsed already includes completed requests. Carry only their final motor positions.
        for steps in plan[:completed]:
            for op, key, value in steps:
                if op == "SET" and key in positions:
                    positions[key] = value
        remaining.append(math.fsum(_price(steps, positions, model)[0] for steps in plan[completed:]))
    host_left = allowance - host_spent
    required = max(remaining) + host_left + CLEANUP + (0. if boot_complete else PREOPEN + model.boot)
    margin = min(cap_s - elapsed, deadline_remaining) - required
    require(margin >= 0, "remaining work violates cap or deadline")
    return dict(remaining_s=required, cleanup_s=CLEANUP, host_left_s=host_left, margin_s=margin,
                branches=len(remaining), floors=asdict(model))


def synthetic_knots():
    """Two monotone artificial curves with the same closed domains as the frozen curves."""
    return {branch: bridge_eval._Curve((lo, 345., 690., hi), (0., 230., HEALTH, 485.), (lo, hi))
            for branch, (lo, hi) in SUPPORT.items()}


def _synthetic_rows(block, plan, knots, vis_scale, ir_scale, standard, *, drift=0., diagnostic=None):
    require(all(finite(x) and x > 0 for x in (vis_scale, ir_scale)) and finite(drift),
            "invalid synthetic gain")
    rows = v3_frame_map(block, plan)
    stamps = []
    for q in range(len(plan)):
        # Independent synthetic device clocks restart on each request.
        micros = 0
        for setup, travel in _frame_costs(plan, q):
            micros += int(setup * 1_000_000) + round(travel * 9_800) + (158000 if setup else 111000)
            stamps.append(micros / 1_000_000)
    for i, row in enumerate(rows):
        pol, theta = row["pol_1"], row["pol_2"]
        row.update(counter=i, timestamp=stamps[i], current_ls=float(row["blue"] > 0),
                   angle_1=pol, angle_2=theta, angle_1_digital=pol, angle_2_digital=theta)
        if standard:
            row.update(dict.fromkeys(STANDARD_COLUMNS - MEASURED_COLUMNS, 0.))
        if row["label"] == "blank":
            row.update(vis_1=0., ir_1=0., vis_2=0., ir_2=0., vis_3=0., ir_3=1.)
            continue
        # A small optical pedestal keeps even wrong locked remedies above the raw floors.
        v, u = vis_scale + i * drift, ir_scale + i * drift
        require(v > 0 and u > 0, "nonpositive synthetic gain")
        signal = max(8., TARGET * math.cos(math.radians(pol - theta - b.deg(b.C))) ** 2)
        override = row["label"] == "probe/diagnostic" and diagnostic is not None
        if override and finite(diagnostic):
            calibrated = knots[bridge_eval._branch(row)].nominal_vis_3
            if calibrated[0] <= diagnostic / v <= calibrated[-1]:
                signal = diagnostic / v
        ir = bridge_eval.inverse_fixture_ir(row, signal, knots)
        vis = signal * v if row["diode_vis_3"] else max(3., .4006779661016949 * signal * v)
        row.update(vis_1=VIS1_REF * v, ir_1=IR1_REF * u, vis_2=300. * v, ir_2=600. * u,
                   ir_3=ir * u, vis_3=diagnostic if override else vis)
    return rows


def simulate_v3_l1_rows(opening_direction, knots, *, s1_vis_scale=1., s1_ir_scale=1.,
                        drift_per_frame=0., full_standard_columns=False):
    return _synthetic_rows("V3-L1", v3_l1_plan(opening_direction), knots, s1_vis_scale, s1_ir_scale,
                           full_standard_columns, drift=drift_per_frame)


def simulate_v3_l2_rows(fault_sign, probe_first, action, knots, *, diagnostic_vis3_override=None,
                        s1_vis_scale=1., s1_ir_scale=1., full_standard_columns=False):
    return _synthetic_rows("V3-L2-LOCK", v3_l2_plan(fault_sign, probe_first, action), knots,
                           s1_vis_scale, s1_ir_scale, full_standard_columns, diagnostic=diagnostic_vis3_override)


def rows_to_standard_csv(rows):
    """Serialize synthetic HTTP payloads with standard hardware columns only."""
    stream = StringIO(newline="")
    columns = sorted(STANDARD_COLUMNS)
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        require(MEASURED_COLUMNS <= row.keys(), "missing measured fields")
        writer.writerow(row.get(key, 0.) for key in columns)
    return stream.getvalue()
