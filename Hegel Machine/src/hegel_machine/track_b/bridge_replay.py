"""Finite offline replay of complete, already recorded B255 request streams.

Only the explicit public projection enters the controller. Device costs come
from timestamps. The synthetic wall trace is separate from measured host work.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal
import math

import numpy as np

from .bridge_b255 import (
    B, CAPS, D, F, GAMMA, HOLDS, SCALE, TARGET, canonical, deg, digest, finite,
    groups, loss, pair_name, plans, require, score_b1, simulate_rows, strictly_below, validate_request,
)
from .bridge_eval import evaluate_day, evaluate_sweep, predict
from .bridge_timing import (
    BASE, CLEANUP, PREOPEN, STRESS, Profile, _price, boundary, derive_timing, host_allowance, serialize,
)


@dataclass(frozen=True, slots=True)
class PublicInput:
    arm: str
    prefix_vis_3: float
    diagnostic_vis_3: float | None


def project(arm, prefix, diagnostic=None):
    """Caller assigns roles after validation. Never pass through a raw row or metadata."""
    require((arm == "probe") == (diagnostic is not None) and arm in ("align", "probe"), "invalid release")
    return PublicInput(arm, prefix["vis_3"], None if diagnostic is None else diagnostic["vis_3"])


def decide(public: PublicInput):
    require(type(public) is PublicInput and finite(public.prefix_vis_3), "invalid public prefix")
    if public.arm == "align":
        require(public.diagnostic_vis_3 is None, "unexpected align input")
        return dict(classification=None, ticks=0)
    require(public.arm == "probe" and finite(public.diagnostic_vis_3), "missing public diagnostic")
    k = 1.4392198856970999e-21
    choices = (("A+", D, 1., -B), ("A-", -D, 1., B), ("B", 0, .4006779661016949, 0))

    def distance(choice):
        _, delta, gain, _ = choice
        mean = gain * (k + (1 - k) * math.cos(math.radians(deg(delta - F))) ** 2)
        return abs(public.diagnostic_vis_3 / TARGET - mean)

    state, _, _, ticks = min(choices, key=distance)
    return dict(classification=state, ticks=ticks)


def public_trace(arm, prefix, diagnostic=None):
    public = project(arm, prefix, diagnostic)
    return dict(public=asdict(public), decision=decide(public))


def _span(by_role, start, end):
    first, last = by_role[start], by_role[end]
    require(first["request"] == last["request"], "cross-request device timing")
    dt = float(Decimal(str(last["timestamp"])) - Decimal(str(first["timestamp"])))
    require(dt > 0, "nonpositive device timing")
    return dt


def _pair_scores(frames, timings, trace):
    """Compute each prefix of a single locked service path, once per audit channel."""
    by_role = {r["label"]: r for r in frames}
    paths = {}
    for arm in ("align", "probe"):
        prefix = _span(by_role, arm + "/prefix_anchor", arm + "/prefix")
        macro = _span(by_role, "probe/macro_anchor", "probe/restore") if arm == "probe" else 0.
        paths[arm] = path = {}
        arm_requests = sorted({r["request"] for r in frames if r["label"].startswith(arm + "/")})
        wall = sum(timings["requests"][q]["wall_s"] + timings["requests"][q]["host_s"] for q in arm_requests)
        scored = [by_role[arm + "/prefix"]]
        for k in range(1, 13):
            role = f"{arm}/service{k}"
            service = _span(by_role, arm + "/service_anchor", role)
            scored.append(by_role[role])
            seconds = prefix + macro + service
            path[str(k)] = point = dict(prefix_s=prefix, macro_s=macro, service_s=service, charged_s=seconds)
            for method, key in (("IR", "prediction"), ("VIS", "vis_3")):
                losses = math.fsum(loss(r[key]) for r in scored)
                point[method] = (losses + GAMMA * seconds) / 16
                # Separate sensitivity to feedback for the full locked request.
                point[method + "_wall"] = (losses + GAMMA * wall) / 16
    contrasts = {}
    passed = True
    for k in range(1, 13):
        left, right = (paths[arm][str(k)] for arm in ("align", "probe"))
        delta = {key: left[key] - right[key] for key in ("IR", "VIS", "IR_wall", "VIS_wall")}
        delta["audit_error"] = delta["IR"] - delta["VIS"]
        if k in (1, 12):
            passed &= strictly_below(delta["audit_error"], .010)
        contrasts[str(k)] = delta
    correct = trace["probe"]["decision"]["classification"] == "A-"
    return dict(J=paths, D_lock=contrasts, descriptive_K=[4, 5, 6], discrimination_passed=correct,
                objective_audit_passed=passed, passed=passed and correct)


def fixture_timing(name):
    """Synthetic trace for testing admission and accounting. No provider timings inferred."""
    positions = dict(pol_1=0., pol_2=0.)
    requests = []
    for q, steps in enumerate(plans()[name]):
        seconds, _ = _price(steps, positions, BASE)
        requests.append(dict(request=q, steps_sha256=digest(steps), wall_s=seconds,
                             host_s=.05, evaluation_s=.02, policy_cpu_s=.001,
                             release_to_dispatch_s=.005, observed=asdict(BASE)))
    return dict(synthetic=True, boot_s=27., close_s=6., requests=requests, deadline_s=CAPS[name[:2]],
                positions_verified=True, fresh=True, ambiguous=False)


def _admit(name, timing, observations):
    schedule = plans()[name]
    done = len(observations)
    require(type(timing["requests"]) is list and len(timing["requests"]) == len(schedule),
            "unmatched request metadata")
    model = STRESS.observe(boot=timing["boot_s"])
    elapsed, host = PREOPEN + model.boot, 0.
    for q, entry in enumerate(timing["requests"][:done]):
        require(type(entry["request"]) is int and entry["request"] == q
                and entry["steps_sha256"] == digest(schedule[q])
                and entry["observed"].keys() == asdict(BASE).keys(), "unmatched request metadata")
        require(all(finite(entry[key]) and entry[key] >= 0 for key in (
            "wall_s", "host_s", "evaluation_s", "policy_cpu_s", "release_to_dispatch_s"))
            and 0 < entry["wall_s"] < 54. and
            entry["evaluation_s"] + entry["policy_cpu_s"] + entry["release_to_dispatch_s"] <= entry["host_s"],
            "invalid request clock")
        model = model.observe(**entry["observed"]).observe(**observations[q])
        elapsed += entry["wall_s"] + entry["host_s"]
        host += entry["host_s"]
    require(host <= host_allowance(name), "host budget exceeded")
    require(finite(timing["close_s"]) and timing["close_s"] >= CLEANUP, "cleanup budget")
    # Reserve any extra close cost exactly once.
    extra = timing["close_s"] - CLEANUP
    return boundary(name, done, elapsed=elapsed + extra, deadline_remaining=timing["deadline_s"] - elapsed - extra,
                    host_spent=host, observed=model, fresh=timing["fresh"], ambiguous=timing["ambiguous"],
                    positions_verified=timing["positions_verified"])


def _release(name, received, trace):
    by_role = groups(received)
    for arm in ("align", "probe"):
        prefix = by_role.get(arm + "/prefix")
        if arm in trace or not prefix or (arm == "probe" and not by_role.get("probe/diagnostic")):
            continue
        diagnostic = by_role["probe/diagnostic"][0] if arm == "probe" else None
        trace[arm] = public_trace(arm, prefix[0], diagnostic)
        action = trace[arm]["decision"]["ticks"]
        if arm == "probe":
            require(name == pair_name("probeFirst" in name, action, shadow="q4" in name),
                    "locked action disagrees with trace")


def _snapshot(value):
    """Keep invalid readings in custody without using them as repaired inputs."""
    if isinstance(value, dict):
        return {k: _snapshot(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_snapshot(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, np.floating):
        value = float(value)
    return str(value) if isinstance(value, float) and not math.isfinite(value) else value


def _raw_record(q, part):
    rows = _snapshot(part)
    return dict(request=q, rows=rows, sha256=digest(rows))


def request_envelopes(name, rows):
    """Split a *complete* flat fixture by trusted plan lengths, before fault injection."""
    counts = [sum(n for op, n, _ in steps if op == "MSR") for steps in plans()[name]]
    require(len(rows) == sum(counts), "flat fixture has ambiguous request boundaries")
    parts = []
    offset = 0
    for n in counts:
        parts.append(rows[offset:offset+n])
        offset += n
    return parts


def _responses(name, rows, private):
    """Recorded responses carry outer boundaries independent of their embedded IDs.

    The old flat fixture API has no trustworthy boundary for a length mismatch.
    Quarantine the entire stream and attribute surplus to the earliest possible
    response. Never advance from that ambiguous prefix.
    """
    schedule = plans()[name]
    if any(isinstance(part, list) for part in rows):
        if len(rows) <= len(schedule) and all(isinstance(part, list) for part in rows):
            return rows
        private["unpartitioned_payload"] = _snapshot(rows)
        private["unpartitioned_sha256"] = digest(private["unpartitioned_payload"])
        raise ValueError("unexpected or mixed request envelopes")
    counts = [sum(n for op, n, _ in steps if op == "MSR") for steps in schedule]
    if len(rows) == sum(counts):
        return request_envelopes(name, rows)
    private["unpartitioned_payload"] = _snapshot(rows)
    private["unpartitioned_sha256"] = digest(private["unpartitioned_payload"])
    surplus = len(rows) - sum(counts)
    return [rows[:counts[0] + surplus] if surplus > 0 else rows]


def _private_pair_log(received, timing):
    roles = groups(received)
    wall = [x["wall_s"] + x["host_s"] for x in timing["requests"]]
    first_service = next(r["request"] for r in received if r["label"].endswith("/service1"))
    # Anchor timestamps and reset windows are logged separately. They do not
    # enter the objective a second time as extra delivery or wall costs.
    return dict(
        first_action_feedback_s=sum(wall[:first_service+1]), full_pair_feedback_s=sum(wall),
        anchors={role: dict(request=burst[0]["request"], timestamp=burst[0]["timestamp"])
                 for role, burst in roles.items() if role.endswith("_anchor")},
        neutral_returns={role: [r["timestamp"] for r in burst]
                         for role, burst in roles.items() if role.endswith("/return")},
        injection_s={arm: roles[arm + "/prefix_anchor"][0]["timestamp"] - roles[arm + "/return"][-1]["timestamp"]
                     for arm in ("align", "probe")})


def _replay(name, rows, knots, timing, interruption=None):
    requests = plans()[name]
    result = dict(**HOLDS, name=name, passed=False, received=0, diagnostic_reached=False, retries=0,
                  prefix_decision_required=name.startswith("B4"), public={}, private=dict(boundaries=[], raw=[]))
    private = result["private"]
    received = []
    opening = None
    private.update(timing=_snapshot(timing), observations=[])
    try:
        responses = _responses(name, rows, private)
        private["boundaries"].append(_admit(name, timing, private["observations"]))
        for q, steps in enumerate(requests):
            n = sum(count for op, count, _ in steps if op == "MSR")
            if interruption is not None and q == interruption[0]:
                from .remote_pilot import _transport_diagnostic
                private["transport_diagnostic"] = _transport_diagnostic(interruption[1], 0., serialize(steps), n)
                raise ValueError("interrupted request")
            require(q < len(responses), "missing request envelope")
            part = responses[q]
            result["received"] += 1
            result["diagnostic_reached"] |= any(tag == "probe/diagnostic" for op, _, tag in steps if op == "MSR")
            # Seal raw rows before attempting any projection or scoring.
            private["raw"].append(_raw_record(q, part))
            require("unpartitioned_payload" not in private, "ambiguous flat fixture")
            opening = validate_request(name, q, part, opening)
            wall = timing["requests"][q]["wall_s"]
            current = Profile(**private["boundaries"][-1]["floors"])
            private["observations"].append(derive_timing(name, q, part, wall, current))
            private["boundaries"].append(_admit(name, timing, private["observations"]))
            if name == "B1":
                result.update(score_b1(part))
            elif name in ("B2", "B3"):
                sweep = evaluate_sweep(name, part, knots, opening=opening)
                if not sweep["passed"]:
                    result["failed_sweep"] = sweep
                    raise ValueError("failed held-out sweep")
                received.extend(part)
            else:
                estimates = [predict(r, knots) for r in part]
                require(all(strictly_below((f - r["vis_3"]) / SCALE, .040)
                            for f, r in zip(estimates, part, strict=True)), "individual B4 error")
                received.extend(dict(r, prediction=f) for r, f in zip(part, estimates, strict=True))
                _release(name, received, result["public"])
        if name in ("B2", "B3"):
            result.update(evaluate_day(name, received, knots))
        if name.startswith("B4"):
            private.update(_private_pair_log(received, timing))
            result.update(_pair_scores(received, timing, result["public"]))
    except (ValueError, KeyError, TypeError, IndexError, OverflowError, AttributeError):
        result.update(passed=False, stopped=True, loss_interval=[0., 1.])
    return result


def replay(name, rows, knots, *, timing=None, interruption=None):
    """No dispatch interface. An interrupted or failed request terminates the stream."""
    require(name in plans() and "q4" not in name, "unknown or shadow-only schedule")
    return _replay(name, rows, knots, fixture_timing(name) if timing is None else timing, interruption)


def _increments(result):
    if "J" not in result:
        return None
    return {arm: [(entry["prefix_s"], entry["macro_s"], entry["service_s"]) for entry in path.values()]
            for arm, path in result["J"].items()}


def shadow_audit(probe_first, command, knots):
    """Apply identical faults to both traces, preserving every command and role."""
    normal = pair_name(probe_first, command)
    merged = pair_name(probe_first, command, shadow=True)
    require(sum(plans()[normal], []) == sum(plans()[merged], []), "changed commands")
    cases = {}
    for case in ("control", "counterfactual_prefix", "failed_prefix", "readback", "unmatched_metadata"):
        runs = []
        for name in (normal, merged):
            data = simulate_rows(name, knots)
            prefix = next(row for row in data if row["label"] == "probe/prefix")
            if case == "failed_prefix":
                prefix["vis_3"] = 0
            elif case == "counterfactual_prefix":
                prefix["vis_3"] += 10
            elif case == "readback":
                prefix["pol_1"] += 1
            elif case == "unmatched_metadata":
                prefix["index"] += 1
            runs.append(_replay(name, data, knots, fixture_timing(name)))
        a, b = runs
        same_public = canonical(a["public"]) == canonical(b["public"])
        increments = _increments(a), _increments(b)
        same_costs = None if None in increments else increments[0] == increments[1]
        same_stop = a["diagnostic_reached"] == b["diagnostic_reached"] and a["passed"] == b["passed"]
        if case in ("control", "counterfactual_prefix"):
            require(same_public and same_costs and same_stop and "J" in a, "shadow changed eligible trace")
            if case == "counterfactual_prefix":
                reference = cases["control"]["public"]["probe"]
                probe = a["public"]["probe"]
                require(reference["public"] != probe["public"] and reference["decision"] == probe["decision"],
                        "probe used prefix to classify")
        else:
            require(not a["diagnostic_reached"] and b["diagnostic_reached"], "missing prefix counterexample")
        cases[case] = dict(public_equal=same_public, device_costs_equal=same_costs, stop_equal=same_stop,
                           device_cost_comparison_status=("unavailable_missing_measurements"
                                                          if same_costs is None else "compared"),
                           q5_diagnostic=a["diagnostic_reached"], q4_diagnostic=b["diagnostic_reached"],
                           public=a["public"])
    return dict(prefix_decision_required=True, shadow_only=True, q4_accepted=False, cases=cases)
