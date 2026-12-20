"""TRACKB-BRIDGE-B255-v1. Pure command construction, frame checks and B1 scoring.

Commands are inert data. No chamber, session, credentials or transport.
"""
from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
from statistics import fmean, median
from types import MappingProxyType

PROTOCOL = "TRACKB-BRIDGE-B255-v1"
C, D, B, F, H = -17, 451, 332, 267, 18
STEP = Decimal("0.1125")
ECHO_TOLERANCE = Decimal("0.0001")
HEALTH, SCALE, TARGET = 470.5, 719.5, 464.7251045496894
GAMMA = 1.4048947448370854
FLOORS = dict(ir_1=13, vis_1=1, ir_2=0, vis_2=6, ir_3=5, vis_3=2)
UPSTREAM = {f"{key}_{i}": value for i in (1, 2)
            for key, value in (("diode_ir", 2), ("diode_vis", 1), ("t_ir", 3), ("t_vis", 3))}
# Match the pilot's measured and standard v1.1 column sets without importing
# the acquisition runner. The bridge adds its own row identity fields.
ROW_METADATA = frozenset({"block", "request", "index", "local", "label"})
LEDS = tuple(f"led_{i}_{band}" for i in (1, 2, 3) for band in ("uv", "ir"))
MEASURED_COLUMNS = frozenset({
    *LEDS, *UPSTREAM, *FLOORS, "red", "green", "blue", "pol_1", "pol_2",
    "diode_ir_3", "t_ir_3", "diode_vis_3", "t_vis_3", "timestamp", "current_ls",
    "counter", "intervention", "angle_1", "angle_2", "angle_1_digital", "angle_2_digital",
})
STANDARD_COLUMNS = MEASURED_COLUMNS | {
    "flag", "current_supply", "current_supply_raw", "pot_1_volts", "pot_2_volts",
    *(f"mot_{i}_{field}" for i in (1, 2) for field in ("steps", "enabled", "max")),
    *(template.format(key)
      for key in ("current_ls", "angle_1", "angle_2", "current_mot_1", "current_mot_2",
                  *(f"current_{led}" for led in LEDS))
      for template in ("{}", "{}_raw", "offset_{}", "sps_{}", "res_{}")),
}
CAPS = dict(B1=90, B2=110, B3=110, B4=90)
HOLDS = dict(washout_s=None, reset_qualified=False, qualified_for_p1=False,
             reference_population_qualified=False, authorized=False)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      default=lambda v: dict(v) if type(v) is MappingProxyType else json.JSONEncoder().default(v)).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def strictly_below(value, bound):
    # Do not round equality into a pass when differencing two large readings.
    return finite(value) and abs(value) < bound and not math.isclose(abs(value), bound, rel_tol=0, abs_tol=1e-14)


def loss(v):
    require(finite(v), "nonfinite loss input")
    return min(1., abs(1. - v / TARGET))


def deg(ticks):
    require(type(ticks) is int and abs(ticks) <= 800, "motor outside tick grid")
    return float(STEP * ticks)


def remedy_ticks(p):
    require(finite(p) and abs(p) <= deg(B), "public action outside bound")
    ticks = int((Decimal(str(p)) / STEP).to_integral_value(rounding=ROUND_HALF_UP))
    require(abs(ticks) <= B, "rounded action outside bound")
    return ticks


def shifted(delta, ticks):
    require(type(ticks) is int and abs(ticks) <= B and type(delta) is int, "invalid pre-slip action")
    return deg(C + delta + ticks)


def _mode(mode):
    require(mode in ("N", "R"), "unknown detector mode")
    return [["SET", "diode_vis_3", int(mode == "N")], ["SET", "t_vis_3", 3]]


def _p(offset):
    return [["SET", "pol_1", deg(C + offset)]]


def _theta(ticks):
    return [["SET", "pol_2", deg(ticks)]]


def _read(n, label):
    return [["MSR", n, label]]


def _setup(blank):
    steps = [["SET", led, 0] for led in LEDS]
    steps += [["SET", k, v] for k, v in dict(diode_ir_3=2, t_ir_3=3, red=0, green=0,
                                              blue=0 if blank else 255).items()]
    steps += _p(0) + _theta(0) + _mode("N")
    if blank:
        steps += _read(4, "blank") + [["SET", "blue", 255]]
    return steps


def _reset(direction, tag):
    return _theta(0) + _mode("N") + _p(-direction * H) + _p(0) + _read(4, tag + "/return")


def conditioning():
    steps = _setup(True) + _read(8, "open")
    for a in (1, -1):
        states = [("A+", D + B, "N"), ("B", a * B, "R"), ("A-", -D - B, "N")]
        for j, (state, position, mode) in enumerate(states[::a]):
            first = (j % 2 == 0) == (a == 1)
            for challenge in (first, not first):
                tag = f"{a:+d}/{state}/" + ("challenge" if challenge else "sham")
                steps += _p(position if challenge else 0) + _mode(mode if challenge else "N")
                steps += _read(1, tag + "/previous") + _reset(a, tag) + _p(0) + _read(13, tag + "/witness")
    return [steps]


def sweeps(day):
    requests = []
    positions = [-D-B, -D, -B, B-D, 0, D-B, B, D, D+B]
    for a in (day, -day):
        steps = _setup(not requests) + _read(4 if requests else 16, "open")
        for x in positions[::a]:
            pre = (D if x > 0 else -D) if abs(x) == D+B else x - a*H
            steps += _p(pre) + _p(x)
            modes = "N"
            if abs(x) in (0, B):
                modes = "NR" if day * a * (-1 if x == 0 else 1) > 0 else "RN"
            for mode in modes:
                tag = f"{a:+d}/{deg(x):+.4f}/{mode}"
                steps += _mode(mode) + _read(12, tag + "/cell")
                if abs(x) in (0, D):
                    steps += _theta(F) + _read(1, tag + "/probe") + _theta(0) + _read(1, tag + "/restore")
        requests.append(steps + _p(0) + _theta(0) + _mode("N") + _read(4, "close"))
    return requests


def pair_name(probe_first, command, *, shadow=False):
    require(type(probe_first) is bool and type(shadow) is bool and
            type(command) is int and command in (-B, 0, B), "invalid B4 branch")
    return f"B4-q{4 if shadow else 5}-{'probe' if probe_first else 'align'}First-{command:+d}ticks"


def pair(probe_first, command, *, shadow=False):
    pair_name(probe_first, command, shadow=shadow)
    requests = []
    for i, probe in enumerate((probe_first, not probe_first)):
        arm = "probe" if probe else "align"
        steps = ([] if i else _setup(False)) + _reset(1, arm) + _mode("N")
        for role in ("prefix_anchor", "prefix"):
            steps += _p(-D) + _read(1, f"{arm}/{role}")
        requests.append(steps)
        if probe:
            macro = (_read(1, "probe/macro_anchor") + _theta(F) + _read(1, "probe/diagnostic")
                     + _theta(0) + _read(1, "probe/restore"))
            if shadow:
                steps.extend(macro)
            else:
                requests.append(macro)
        action = remedy_ticks(deg(command if probe else 0))
        delivery = _read(1, arm + "/service_anchor")
        for k in range(1, 13):
            delivery += [["SET", "pol_1", shifted(-D, action)]] + _read(1, f"{arm}/service{k}")
        requests.append(delivery + (_reset(1, "final") if i else []))
    return requests


def plans():
    result = dict(B1=conditioning(), B2=sweeps(1), B3=sweeps(-1))
    for shadow in (False, True):
        for first in (False, True):
            for action in (-B, 0, B):
                result[pair_name(first, action, shadow=shadow)] = pair(first, action, shadow=shadow)
    return result


def frame_map(name):
    """Carry all SETs across requests. No invented intervention on bare MSR anchors."""
    settings = UPSTREAM.copy()
    frames = []
    for request, steps in enumerate(plans()[name]):
        index = 0
        changed = False
        for op, key, value in steps:
            if op == "SET":
                settings[key] = value
                changed = True
            else:
                require(op == "MSR" and type(key) is int and key > 0, "invalid command")
                for local in range(key):
                    frames.append(dict(settings, block=name[:2], request=request, index=index, local=local,
                                       label=value, intervention=int(changed and local == 0)))
                    index += 1
                changed = False
    return frames


def simulate_rows(name, knots):
    """Deterministic synthetic observations. Deliberately exercise all public B4 outcomes."""
    from .bridge_eval import inverse_fixture_ir

    rows = frame_map(name)
    # Synthetic device clocks include motor writes and travel. Keep them
    # independent of the price estimator and restart at every request.
    stamps = []
    position = dict(pol_1=0., pol_2=0.)
    for request in plans()[name]:
        us = 0
        changed = False
        for op, key, value in request:
            if op == "SET":
                us += 5000
                changed = True
                if key in position:
                    us += 50000 + round(abs(value - position[key]) * 9800)
                    position[key] = value
            else:
                for _ in range(key):
                    us += 158000 if changed else 111000
                    changed = False
                    stamps.append(us / 1_000_000)
    for counter, row in enumerate(rows):
        pol, theta = row["pol_1"], row["pol_2"]
        row.update(counter=counter, timestamp=stamps[counter], current_ls=float(row["blue"] > 0),
                   angle_1=pol, angle_2=theta,
                   angle_1_digital=pol, angle_2_digital=theta, ir_1=800, vis_1=500, ir_2=600, vis_2=300)
        if row["label"] == "blank":
            row.update(ir_1=0, vis_1=0, ir_2=0, vis_2=0, ir_3=1, vis_3=0)
            continue
        signal = max(5, round(465 * math.cos(math.radians(pol - theta - deg(C))) ** 2))
        if row["label"] == "probe/diagnostic":
            signal = {"-332ticks": 407, "+0ticks": 140, "+332ticks": 12}[name.split("First-")[1]]
        row.update(ir_3=round(inverse_fixture_ir(row, signal, knots)),
                   vis_3=signal if row["diode_vis_3"] else max(3, round(.4006779661016949 * signal)))
    return rows


def groups(rows):
    by_role = defaultdict(list)
    for row in rows:
        by_role[row["label"]].append(row)
    return by_role


def _echo_matches(actual, planned):
    return abs(Decimal(str(actual)) - Decimal(str(planned))) <= ECHO_TOLERANCE


def crossed(row):
    return (row["diode_vis_3"] == 1 and _echo_matches(row["pol_2"], 0)
            and any(_echo_matches(row["pol_1"], deg(C + x)) for x in (D+B, -D-B))
            and abs(Decimal(str(row["angle_1_digital"])) - Decimal(str(row["angle_2_digital"])) - C*STEP) >= 85)


def validate_request(name, request, rows, opening=None):
    """Validate a complete request before any subsequent request can be replayed."""
    expected = [r for r in frame_map(name) if r["request"] == request]
    require(expected and len(rows) == len(expected), "incomplete request")
    require(isinstance(rows[0], dict), "invalid readback row")
    columns = rows[0].keys() - ROW_METADATA
    # Exact column identity rejects duplicate SDK names mangled to e.g. vis_3.1.
    require(columns in (MEASURED_COLUMNS, STANDARD_COLUMNS), "unexpected hardware columns")
    fields = columns | ROW_METADATA
    previous = None
    for row, target in zip(rows, expected, strict=True):
        require(isinstance(row, dict) and row.keys() == fields and all(finite(row[k]) for k in columns)
                and all(type(row[k]) is int for k in ("request", "index", "local", "intervention")),
                "missing or nonfinite readback")
        for key, wanted in target.items():
            if key in ("pol_1", "pol_2"):
                require(_echo_matches(row[key], wanted), "motor echo")
            else:
                require(type(row[key]) is type(wanted) and row[key] == wanted, "identity, intervention or discrete readback")
        require(type(row["counter"]) is int and (previous is None or
                (row["counter"] == previous["counter"] + 1 and row["timestamp"] > previous["timestamp"])),
                "duplicate or reordered observation")
        previous = row
        for key, floor in FLOORS.items():
            require(0 <= row[key] < .95 * 65535, "ADC range")
            if row["blue"] and row[key] <= floor:
                require(key in ("ir_3", "vis_3") and crossed(row) and name[:2] in ("B1", "B2", "B3"),
                        "unexpected optical floor")
    for label, burst in groups(rows).items():
        if label == "blank":
            require(len(burst) == 4 and median(r["vis_3"] for r in burst) <= 2
                    and median(r["ir_3"] for r in burst) <= 5, "blank")
        if label in ("open", "close") or label.endswith("/return"):
            tail = tuple(fmean(r[k] for r in burst[-4:]) for k in ("vis_3", "vis_1", "ir_1"))
            require(len(burst) >= 4 and min(tail) > 0 and abs(tail[0] - HEALTH) <= .05 * HEALTH, "health")
            if opening is None:
                opening = tail
            require(all(abs(x - y) <= .03 * y for x, y in zip(tail, opening, strict=True)), "center drift")
    return opening


def score_b1(rows):
    validate_request("B1", 0, rows)
    bursts = groups(rows)
    results = []
    for tag in (key.removesuffix("/previous") for key in bursts if key.endswith("challenge/previous")):
        direction, state, _ = tag.split("/")
        def matched(role):
            return [bursts[f"{direction}/{state}/{kind}/{role}"] for kind in ("challenge", "sham")]

        previous = [part[0] for part in matched("previous")]
        resets = matched("return")
        witnesses = matched("witness")
        def differences(pair):
            return [dict(vis=(h["vis_3"] - s["vis_3"]) / HEALTH, loss=loss(h["vis_3"]) - loss(s["vis_3"]))
                    for h, s in zip(*pair, strict=True)]

        returns = differences(resets)
        witness = differences(witnesses)
        mean_return = fmean(r["vis"] for r in returns)
        passed = strictly_below(mean_return, .01) and all(strictly_below(w["vis"], .04) for w in witness)
        endpoints = {}
        for k in (1, 12):
            elapsed = [Decimal(str(path[k]["timestamp"])) - Decimal(str(reset[-1]["timestamp"]))
                       for path, reset in zip(witnesses, resets, strict=True)]
            cumulative = math.fsum(w["loss"] for w in witness[:k+1])
            delta = elapsed[0] - elapsed[1]
            ok = strictly_below(cumulative, (k+1)*.01) and abs(delta) < Decimal("0.020")
            endpoints[str(k)] = dict(cumulative_loss=cumulative, elapsed_s=list(map(float, elapsed)),
                                     delta_s=float(delta), passed=ok)
            passed &= ok
        results.append(dict(direction=int(direction), state=state, terminal_vis=[r["vis_3"] for r in previous],
                            terminal_floor=[r["vis_3"] <= 2 or r["ir_3"] <= 5 for r in previous],
                            first_reset=returns[0], returns=returns, mean_return=mean_return,
                            prefix=witness[0], first_service=witness[1], end=witness[-1], witness=witness,
                            endpoints=endpoints, passed=passed))
    passed = len(results) == 6 and all(r["passed"] for r in results)
    return dict(**HOLDS, comparisons=results, passed=passed, conditioning_screen_passed=passed)
