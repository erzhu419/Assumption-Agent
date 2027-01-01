"""Offline constant-velocity crossing diagnostic for V6.2 issued preparations.

Run from Hegel Machine with PYTHONPATH=src:scripts. Distances are physical
OBB gaps sampled at 20 Hz. The hard buffer is reported separately.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re

import numpy as np

from hegel_contingency.v6 import (
    BrakingPlantEnvelope, CandidateAction, EgoStateV6, OBB, ObservationV6, TrackV6,
    VadNativePreviewer, WeightedContract, obb_signed_distance, rollout_bank,
)
from hegel_contingency.v6.observations import _command
from hegel_contingency.v6.swept_footprint import _follower


def _control(value):
    if isinstance(value, CandidateAction):
        value = value.command
    if isinstance(value, dict):
        value = tuple(value[k] for k in ("throttle", "brake", "steer"))
    return _command(value)


def _poststop_row(ego, actors, bank, delay, p, end, eps):
    stops = np.flatnonzero(bank.speed[p, 0, :end] <= 1e-6)
    start = int(stops[0]) if len(stops) else end
    gap = when = who = None
    for k in range(start, end):
        t = float(bank.t[k])
        box = OBB((bank.x[p, 0, k], bank.y[p, 0, k]), bank.yaw[p, 0, k],
                  ego.length_m, ego.width_m)
        for track in actors:
            x, y = track.center_xy
            vx, vy = track.velocity_xy
            other = OBB((x + vx*t, y + vy*t), track.yaw_rad, track.length_m, track.width_m)
            distance = float(obb_signed_distance(box, other))
            if gap is None or distance < gap:
                gap, when, who = distance, t, track.track_id
    return dict(delay_ticks=delay, plant=("weak", "strong")[p], ego_stopped=start < end,
                stop_time_s=float(bank.t[start]) if start < end else None,
                min_poststop_obb_gap_m=gap, negative_poststop=gap is not None and gap < 0.,
                within_hard_buffer=None if gap is None else gap <= eps,
                worst_time_s=when, worst_track_id=who)


def evaluate_poststop_clearance(obs, action_or_control, *, plant=None, delay_ticks=(0, 1),
                                horizon_s=4.0, eps_hard=0.25):
    """Check each plant from its first stop through the absolute prediction horizon."""
    if not math.isfinite(eps_hard) or eps_hard < 0.:
        raise ValueError("invalid hard buffer")
    if plant is None:
        plant = BrakingPlantEnvelope()
    ctrl = _control(action_or_control)
    actors = [track for track in obs.tracks
              if track.velocity_valid and math.hypot(*track.velocity_xy) >= .3
              and not _follower(track, obs.ego, obs.measurement_age_s)]
    rows = []
    for d in delay_ticks:
        bank = rollout_bank(obs.ego, (), (ctrl,), plant, delay_ticks=d, rear_horizon_s=horizon_s)
        end = int(np.searchsorted(bank.t, horizon_s + 1e-9, side="right"))
        rows.extend(_poststop_row(obs.ego, actors, bank, d, p, end, eps_hard)
                    for p in range(bank.x.shape[0]))
    if not rows:
        raise ValueError("at least one delay is required")
    worst = min((r for r in rows if r["min_poststop_obb_gap_m"] is not None),
                key=lambda r: (r["min_poststop_obb_gap_m"], r["worst_time_s"]), default={})
    return dict(ego_stopped=any(r["ego_stopped"] for r in rows),
                min_poststop_obb_gap_m=worst.get("min_poststop_obb_gap_m"),
                negative_poststop=worst.get("negative_poststop", False),
                worst_delay=worst.get("delay_ticks"), worst_plant=worst.get("plant"),
                worst_time_s=worst.get("worst_time_s"), worst_track_id=worst.get("worst_track_id"),
                per_delay_plant=rows)


def turn23_probe():
    """Reconstruct the reported gaps with a straight VAD yield and a perpendicular car.

    With 31 full weak-braking ticks and a fractional last tick, trapezoidal
    travel is 1.575*v - 5.208 m. One pending coast tick adds 0.05*v m.
    """
    from hegel_contingency.track_n_vad import VadPIDController

    speed = 6.5365
    crossing = TrackV6(track_id="crossing", center_xy=(6.5, -31.2), yaw_rad=math.pi/2,
                       velocity_xy=(0., 12.), classification="vehicle")
    path = tuple((4.*i, 0.) for i in range(1, 7))
    preview = VadNativePreviewer(VadPIDController())
    obs = ObservationV6(ego=EgoStateV6(speed_mps=speed), tracks=(crossing,),
                        native_trajectory_xy=path, native_command=preview.preview_base(path, speed))
    contract = WeightedContract(2.5, duration_fraction=.5, contract_id="yield/dv2.5")
    return obs, preview.preview(obs, preventive=(contract,))[-1]


def _issued(row):
    control = row.get("u_issued", row.get("u_applied"))
    return None if control is None else _control(control)


def _clearance(row):
    # Decode only the rollout inputs. Older traces have counts but no boxes.
    snapshot = row.get("obs_snapshot") or row
    tracks = snapshot.get("tracks", row.get("tracks"))
    if tracks is None:
        return None
    control = _issued(row)
    if control is None:
        return None
    ego = snapshot.get("ego", row.get("ego"))
    if ego is None:
        ego = {k: row[k] for k in EgoStateV6.__dataclass_fields__ if k in row}
    if "speed_mps" not in ego or any("center_xy" not in tr for tr in tracks):
        return None
    obs = ObservationV6(ego=EgoStateV6(**ego), tracks=tuple(TrackV6(**tr) for tr in tracks),
                        measurement_age_s=snapshot.get("measurement_age_s", row.get("measurement_age_s", 0.)))
    return evaluate_poststop_clearance(obs, control)


def _revised(rows, index, worst_time_s):
    """A change in action or issued command counts only strictly before the conflict."""
    initial = rows[index]
    control = _issued(initial)
    start = initial.get("decision_ns", initial.get("step", index)*50_000_000)
    deadline = start + round(worst_time_s * 1e9)
    expected = start + 50_000_000
    for i in range(index + 1, len(rows)):
        row = rows[i]
        time = row.get("decision_ns", row.get("step", i)*50_000_000)
        if time >= deadline:
            break
        command = _issued(row)
        changed = any(k in initial and k in row and initial[k] != row[k]
                      for k in ("selected_action_id", "selected_contract_id"))
        if changed or (command is not None and command != control):
            return True
        if command is not None and time == expected:
            expected += 50_000_000
    # A truncated trace cannot establish an unchanged action through the conflict.
    return False if expected >= deadline else None


def _identity(trace, path):
    name = trace.get("save_name", path.name[:-len("_telemetry.json")])
    match = re.fullmatch(r"RouteScenario_(.+?)_rep(\d+)(?:_.*)?", name)
    route = trace.get("route_id", match[1] if match else None)
    repeat = trace.get("repeat_idx", int(match[2]) if match else 0)
    return trace.get("arm_name", path.parent.name), None if route is None else str(route), repeat


def audit_telemetry_directory(telemetry_dir):
    """Pair descriptive emergency behavior by arm family, route, repeat and step."""
    root = Path(telemetry_dir)
    if not root.is_dir():
        raise ValueError("expected a telemetry directory")
    preparations = []
    references, requests = defaultdict(list), defaultdict(list)
    for path in sorted(root.rglob("*_telemetry.json")):
        trace = json.loads(path.read_text(encoding="utf-8"))
        arm, route, repeat = _identity(trace, path)
        if arm in ("VAD_V6_emg", "B0_V6_emg"):
            references[arm, route, repeat].append(path)
            continue
        rows = trace["steps"]
        for i, row in enumerate(rows):
            contract = row.get("selected_contract_id")
            if not contract and row.get("opportunity_chain", {}).get("selected") is not True:
                continue
            result = _clearance(row)
            revised = None
            if result and result["negative_poststop"]:
                for case in result["per_delay_plant"]:
                    if case["negative_poststop"]:
                        case["revised_before_conflict"] = _revised(rows, i, case["worst_time_s"])
                        if case["worst_time_s"] == result["worst_time_s"]:
                            revised = case["revised_before_conflict"]
            record = dict(arm_name=arm, route_id=route, repeat_idx=repeat, step=row.get("step", i),
                          selected_contract_id=contract or row.get("selected_action_id"),
                          status="evaluated" if result else "insufficient_observation_support",
                          clearance=result, revised_before_conflict=revised, emergency_reference=None)
            preparations.append(record)
            if route is not None and "_V6_" in arm:
                requests[arm.split("_V6_")[0] + "_V6_emg", route, repeat].append(record)

    # Load just one reference trace at a time. Ambiguous attempts stay unpaired.
    for key, records in requests.items():
        if len(references[key]) != 1:
            continue
        trace = json.loads(references[key][0].read_text(encoding="utf-8"))
        steps = {r.get("step", i): r for i, r in enumerate(trace["steps"])}
        for record in records:
            row = steps.get(record["step"])
            if row is not None:
                record["emergency_reference"] = dict(
                    arm_name=key[0], step=record["step"], emergency_active=row.get("emergency_active"),
                    selected_action_id=row.get("selected_action_id"), u_issued=row.get("u_issued"),
                    clearance=_clearance(row))

    return dict(selected_preparations=len(preparations),
                insufficient_observation_support=sum(r["clearance"] is None for r in preparations),
                negative_poststop=sum(r["clearance"]["negative_poststop"]
                                      for r in preparations if r["clearance"]),
                revised_before_conflict=sum(r["revised_before_conflict"] is True for r in preparations),
                preparations=preparations)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--telemetry-dir", type=Path)
    source.add_argument("--reproduce-turn23-probe", action="store_true")
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args(argv)
    if args.reproduce_turn23_probe:
        obs, action = turn23_probe()
        report = dict(action_id=action.action_id, **evaluate_poststop_clearance(obs, action))
    else:
        report = audit_telemetry_directory(args.telemetry_dir)
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.out_json:
        args.out_json.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
