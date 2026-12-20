"""Disconnected SDK serialization and Turn 18 watchdog accounting."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from .bridge_b255 import CAPS, digest, finite, frame_map, plans, require

FIXTURE = Path(__file__).resolve().parents[3] / "tests/test_track_b_bridge_plans_fixture.json"
FIXTURE_SHA256 = "24b4096081017202d427a86889c9c25672fb4ceb9c0a8812093f0b6e718be12f"
WIRE_SHA256 = "0cb1fb36254f03948df2550c904832fc3d0aa37d2f7bc156b37120da482ffffe"
PREOPEN, CLEANUP = 5., 6.


@dataclass(frozen=True)
class Profile:
    overhead: float = 4.48349292103012
    cadence: float = .11100581249957031
    motion: float = .009853960278754433
    first: float = .15799823099951027
    boot: float = 27.

    def observe(self, **observed):
        floors = asdict(self)
        for key, value in observed.items():
            require(key in floors and finite(value) and value >= 0, "invalid timing observation")
            floors[key] = max(value, floors[key])
        floors["first"] = max(floors["first"], floors["cadence"])
        return replace(self, **floors)


BASE = Profile()
STRESS = BASE.observe(overhead=6., cadence=.11917365086264908, motion=1.1 * BASE.motion)


def _frame_costs(name, q):
    """Pair each retained row with every SET and motor displacement since the last read."""
    schedule = plans()[name]
    require(type(q) is int and 0 <= q < len(schedule), "unknown timing request")
    positions = dict(pol_1=Decimal(0), pol_2=Decimal(0))
    for steps in schedule[:q]:
        for op, key, value in steps:
            if op == "SET" and key in positions:
                positions[key] = Decimal(str(value))
    setup = travel = Decimal(0)
    for op, key, value in schedule[q]:
        if op == "SET":
            setup += Decimal(".005")
            if key in positions:
                target = Decimal(str(value))
                setup += Decimal(".05")
                travel += abs(target - positions[key])
                positions[key] = target
        else:
            require(op == "MSR", "unknown timing operation")
            for _ in range(key):
                yield setup, travel
                setup = travel = Decimal(0)


def derive_timing(name, q, part, wall_s, current: Profile):
    """Estimate observable timing components from one validated request.

    Separate stationary SETs from moving SETs. Only the charge before the
    first timestamp is missing from the device span. Remove it exactly once
    from the wall residual, using prior rates for unobserved components.
    """
    costs = list(_frame_costs(name, q))
    require(len(part) == len(costs) and finite(wall_s) and 0 < wall_s < 54.,
            "invalid timing response or wall duration")
    require(all(finite(r["timestamp"]) and r["intervention"] == int(bool(setup))
                for r, (setup, _) in zip(part, costs, strict=True)), "invalid timing readback")
    stamps = [Decimal(str(r["timestamp"])) for r in part]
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


def serialize(steps):
    from causalchamber.lab.chamber import Batch

    batch = Batch(None)
    expected = []
    for op, key, value in steps:
        if op == "SET":
            batch.set(key, value)
            expected.append(f"SET,{key},{float(value)}")
        else:
            require(op == "MSR" and type(key) is int and key > 0, "only SET and MSR permitted")
            batch.measure(key, 0)
            expected.append(f"MSR,{key},0")
    require(batch.instructions == expected, "SDK wire mismatch")
    return batch.instructions


def _price(steps, positions, model):
    seconds = model.overhead
    travel = 0.
    frames = groups = motors = sets = 0
    changed = False
    for op, key, value in steps:
        if op == "SET":
            sets += 1
            seconds += .005
            changed = True
            if key in positions:
                distance = abs(value - positions[key])
                travel += distance
                motors += 1
                seconds += model.motion * distance + .05
                positions[key] = value
        else:
            require(op == "MSR" and type(key) is int and key > 0, "invalid operation")
            groups += 1
            frames += key
            seconds += (model.first if changed else model.cadence) + (key - 1) * model.cadence
            changed = False
    require(seconds < 54., "request reaches watchdog margin")
    return seconds, dict(frames=frames, ops=len(steps), sets=sets, msr_groups=groups, motor_writes=motors,
                         travel_deg=round(travel, 6), request_s=round(seconds, 6))


def _compare(requests, model):
    from . import remote_pilot as rp

    positions = dict(pol_1=0., pol_2=0.)
    pilot = SimpleNamespace(positions=positions.copy(), t_request=model.overhead, t_frame=model.cadence,
                            t_intervention_frame=model.first, t_motion_per_deg=model.motion,
                            guard=SimpleNamespace(dc=False), c3_v5=True)
    total = PREOPEN + model.boot + CLEANUP
    rows = []
    for steps in requests:
        seconds, stats = _price(steps, positions, model)
        converted = [rp.measure(k) if op == "MSR" else ("set", k, v) for op, k, v in steps]
        check, pilot.positions = rp.Pilot._estimate(pilot, converted)
        require(abs(seconds - check) < 1e-12 and positions == pilot.positions, "estimator mismatch")
        total += seconds
        rows.append(stats)
    return dict(seconds_with_38=round(total, 6), requests=rows)


def host_allowance(name, measured_bound=0.):
    require(finite(measured_bound) and measured_bound >= 0, "invalid host bound")
    return max(2. if name.startswith("B4") else 1., measured_bound)


def boundary(name, completed, *, elapsed, deadline_remaining, host_spent=0., host_bound=0.,
             observed=STRESS, boot_complete=True, positions_verified=True, fresh=True, ambiguous=False):
    """Worst matching continuation. Elapsed already includes completed host work and device requests.

    Before opening, pass elapsed=0 and boot_complete=False. Once opened, elapsed
    includes the actual preopening and boot durations. The deadline is relative to now.
    """
    require(positions_verified is True and fresh is True and ambiguous is False, "unverified boundary")
    require(all(finite(v) and v >= 0 for v in (elapsed, deadline_remaining, host_spent))
            and host_spent <= elapsed and type(boot_complete) is bool, "invalid boundary clock")
    model = STRESS.observe(**asdict(observed))
    schedules = plans()
    require(name in schedules and type(completed) is int and 0 <= completed <= len(schedules[name]),
            "unknown schedule boundary")
    require((boot_complete and elapsed >= PREOPEN + model.boot) or
            (not boot_complete and completed == elapsed == 0), "invalid opening")
    chosen = schedules[name]
    remaining = []
    for other, requests in schedules.items():
        # Never discard an unobserved B4 remedy on the strength of a supplied plan name.
        if name != other and not (name.startswith("B4") and name.split("First-")[0] == other.split("First-")[0]
                                  and requests[:completed] == chosen[:completed]):
            continue
        positions = dict(pol_1=0., pol_2=0.)
        for steps in requests[:completed]:
            for op, key, value in steps:
                if op == "SET" and key in positions:
                    positions[key] = value
        remaining.append(sum(_price(steps, positions, model)[0] for steps in requests[completed:]))
    host_left = max(0., host_allowance(name, host_bound) - host_spent)
    required = max(remaining) + host_left + CLEANUP + (0. if boot_complete else PREOPEN + model.boot)
    margin = min(CAPS[name[:2]] - elapsed, deadline_remaining) - required
    require(margin >= 0, "remaining work violates cap or deadline")
    return dict(remaining_s=required, cleanup_s=CLEANUP, host_left_s=host_left, margin_s=margin,
                branches=len(remaining), floors=asdict(model))


def audit_plans():
    require(version("causalchamber") == "1.0.0", "SDK version changed")
    fixture = FIXTURE.read_bytes()
    require(sha256(fixture).hexdigest() == FIXTURE_SHA256, "changed Turn 18 fixture")
    report = dict(authorized=False, transport=False, spend=0, revision="T18-draft-1", blocks={})
    manifests, audits = {}, {}
    comparisons = 0
    schedules = plans()
    for name, requests in schedules.items():
        shadow = "q4" in name
        cap = CAPS[name[:2]]
        if shadow:
            require(sum(requests, []) == sum(schedules[name.replace("q4", "q5")], []), "changed shadow plan")
        wires = [serialize(req) for req in requests]
        frames = frame_map(name)
        base, stress = (_compare(requests, model) for model in (BASE, STRESS))
        comparisons += 2 * len(requests)
        report["blocks"][name] = dict(planning_cap=cap, authorized_cap=0, shadow_only=shadow,
                                      base=base, stress=stress, requests=requests)
        manifests[name] = dict(steps=requests, steps_sha256=digest(requests), wire=wires,
                               wire_sha256=digest(wires), request_sha256=[digest(w) for w in wires],
                               frames=frames, frames_sha256=digest(frames), operations=sum(map(len, wires)),
                               shadow_only=shadow, prefix_decision_required=name.startswith("B4"))
        admission = boundary(name, 0, elapsed=0., deadline_remaining=cap, boot_complete=False)
        audits[name] = dict(base=base, stress=stress, cap=cap, host_allowance_s=host_allowance(name),
                            worst_admission=admission)
    encoded = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    require(encoded == fixture and comparisons == 118, "Turn 18 prices, plan or counts changed")
    require(digest([v["wire"] for v in manifests.values()]) == WIRE_SHA256, "SDK serialization changed")
    return (dict(fixture_sha256=FIXTURE_SHA256, authorized=False, m=1, discard=0,
                 sdk="1.0.0", blocks=manifests, wire_sha256=WIRE_SHA256),
            dict(comparisons=comparisons, forecasts_only=True, provider_limits_verified=False, blocks=audits))
