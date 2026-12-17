"""Phase 2 S. Scope replay, fitted circuit revisions and native DFN portability.

The 140 mV observable is a computational study function. No archive I/O,
physical intervention, fitted-parameter identification or safety claim.
"""

from __future__ import annotations

import hashlib
import math
import os
import random
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from decimal import Decimal, localcontext
from fractions import Fraction
from statistics import median
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from . import v2_upstream_renewal as frozen
from .nonlinear_renewal import (
    CoarseFullRebuildController,
    LazyOnDemandController,
    LiveDepBlanket,
    MatchedIndexedClone,
    PremiseRef,
)
from .phase2_common import CommitmentLedger, _canonical

DEMANDS = ("100%", "50%", "10%", "2%", "bursty")
CURRENTS_A = tuple(0.045 * (0.1 + 1.9 * k / 49) for k in range(50))
_CONTROLLERS = {
    "full": CoarseFullRebuildController,
    "lazy": LazyOnDemandController,
    "indexed": MatchedIndexedClone,
    "live": LiveDepBlanket,
}
_KEYS = tuple(map(str, range(50)))
_LO = (1e-6, 1e-6, 1e-5, 0.2)
_HI = (100.0, 100.0, 1e4, 1.0)


def _valid_cell_events(events):
    """Replay the committed schedule, including missing inputs and short tails."""
    issues = [event for event in events if event["event"] == "issue"]
    disclosures = {
        event["receipt_id"]: event["retention"]
        for event in events
        if event["event"] == "invalidate"
    }
    if not issues:
        return False
    first = issues[0]["commitment"]
    start, end = first["first_odd_cycle"], first["last_even_cycle"]
    visits = range(start + 1, end + 1, 2)
    if start not in (1, 31) or end % 2 or len(issues) != len(visits):
        return False
    previous = first["model_sha256"]
    stream = iter(events)
    pilot = None
    for i, (cycle, issue) in enumerate(zip(visits, issues, strict=True)):
        block, lag = divmod(i, 5)
        if lag == 0:
            pilot = None
        body = issue["commitment"]
        if (
            (body["first_odd_cycle"], body["last_even_cycle"]) != (start, end)
            or (body["cycle"], body["block"], body["lag"]) != (cycle, block, lag)
            or body["previous_sha256"] != previous
            or body["model_sha256"] != first["model_sha256"]
            or body["expires_after_cycle"] != cycle + 2 * (4 - lag)
            or body["access_attempted"] is not (lag == 0)
        ):
            return False
        previous = issue["receipt_id"]
        key = dict(track="C", scope=issue["scope"], epoch=block)
        has_input = body["features"] is not None
        if has_input and next(stream) != dict(
            key, event="predict", input_id=f"{issue['scope']}/{cycle}"
        ):
            return False
        preds = body["predictions"]
        base = preds["no_update"]
        if pilot is not None:
            if next(stream) != dict(key, event="read", uses_correction=has_input):
                return False
            target, correction = pilot
            update = base + correction if has_input else None
            if (preds["update"], preds["persistence"]) != (update, target):
                return False
        elif preds["update"] != base or preds["persistence"] != base:
            return False
        if next(stream) is not issue:
            return False
        if lag == 0 and previous in disclosures:
            # The retention is revealed only after the common pilot issue.
            # It must explain the correction and every future prediction.
            target = disclosures[previous]
            if next(stream) != dict(key, event="invalidate", receipt_id=previous, retention=target):
                return False
            if base is not None:
                pilot = (target, target - base)
                if next(stream) != dict(key, event="update", correction=pilot[1]):
                    return False
        if lag == 4 or cycle == end:
            if next(stream) != dict(key, event="expire"):
                return False
    return next(stream, None) is None


def _valid_wind_sessions(events):
    """Check cache use against the actual first delivered RPM trace of each epoch."""
    epoch = source = index = posterior = pending = None
    for row in events:
        op = row["event"]
        if row["scope"] == "continuous_session":
            if row["epoch"] != epoch:
                return False
            if op == "expire" and pending is None:
                epoch = source = index = posterior = None
            elif pending != (op, row.get("receipt_id"), row.get("request_id")):
                return False
            pending = None
            continue
        if op != "issue":
            continue
        if pending is not None:
            return False
        body = row["commitment"]
        scope = body["scope"]
        if isinstance(scope, dict) and scope.get("channel") == "pilot":
            purchases = body["diagnostic_request"]
            if "continuous_session" not in purchases:
                continue  # Calibration campaigns have no continuous arm.
            if purchases["continuous_session"] != (epoch is None):
                return False
            if epoch is None:
                epoch = body["index"]
            if scope["session_epoch"] != epoch:
                return False
        elif scope == "trace" and epoch is not None:
            query = body["explanation_dist"]["query"]
            if source is None and query is not None:
                source, index, posterior = row["receipt_id"], body["index"], query
                pending = ("update", source, None)
        elif isinstance(scope, dict) and "lag" in scope and "continuous_session" in body["action"]:
            if (
                epoch is None
                or scope["session_epoch"] != epoch
                or scope["session_trace_index"] != index
                or body["explanation_dist"]["session"] != posterior
            ):
                return False
            if source is not None:
                pending = ("read", source, row["receipt_id"])
    return epoch is None and pending is None


def _l2_dwells(payload, key, pending_routes):
    """Pair the access plan and subsequent arm decisions in one panel epoch."""
    request, action = payload.get("diagnostic_request"), payload["action"]
    if isinstance(request, Mapping) and "always" in request:
        _, routes = request["always"]
        if key in pending_routes or any(type(r) is not int or r not in range(4) for r in routes):
            raise ValueError("Invalid L2 access plan")
        pending_routes[key] = routes
    elif isinstance(action, Mapping) and ("never" in action or "always" in action):
        routes = pending_routes.pop(key)
        dwells = zip(action["never"], action["always"], routes, strict=True)
        for dwell, (before, after, route) in enumerate(dwells):
            yield dwell, (before, after), bool(route & 2)


def audit_native_replay(
    events, *, expected_log_sha256=None, expected_cells=None, expected_ledger_heads=None
):
    """Audit ordered W/L/C events or a mapping from track to its event list.

    Each event carries track, scope, epoch and event. An 'issue' must include
    its hashed commitment. 'invalidate' is retrospective. 'update' installs
    an algebraic correction, 'read' cites it and 'expire' ends its lifetime.
    Optional source_scope/source_epoch identify the cited premise independently
    of the request. A receipt may also pin its action by issued_action.
    Use revision on updates and reads to distinguish supersessions within
    one epoch. Optional expected_log_sha256 binds a replay to its prior seal.
    expected_ledger_heads pins the last receipt of each supplied W/L1/L2 scope.
    Track C defaults to all scored ambient and hot cells, even if a whole
    trajectory is absent from the event stream.
    """
    has_c = isinstance(events, Mapping) and "C" in events
    if isinstance(events, Mapping):
        events = (dict(row, track=track) for track, log in events.items() for row in log)
    receipts, active, epochs, inputs, revisions = {}, {}, {}, {}, {}
    wind, cells = [], defaultdict(list)
    ledger_heads, positions = {}, Counter()
    pending_routes, pending_dwells, pending_l2_reads = {}, {}, set()
    invalid, expired = set(), set()
    totals = Counter()
    counts = {t: Counter() for t in "WLC"}
    failures = []
    digest = bytes(32)
    for n, row in enumerate(events):
        track, scope, epoch = row["track"], row["scope"], row["epoch"]
        if track in ("L1", "L2"):
            track = "L"
        op = row["event"]
        if track not in counts or scope is None or epoch is None:
            raise ValueError("Unidentified native event")
        digest = hashlib.sha256(digest + _canonical(row)).digest()
        counts[track][op] += 1
        if track == "C":
            cells[scope].append(row)
        if track == "W":
            wind.append(row)
        session = track == "W" and scope == "continuous_session"
        l2 = track == "L" and (scope == "L2" or row["track"] == "L2")
        identity = track, scope
        key = track, scope, epoch
        rid = track, row.get("receipt_id")
        cited = track, row.get("source_scope", scope), row.get("source_epoch", epoch)

        def fail(reason):
            failures.append({"index": n, "reason": reason})
            totals[reason] += 1

        if identity in epochs and epoch != epochs[identity]:
            expired.add((*identity, epochs[identity]))
            active.pop(identity, None)
        epochs[identity] = epoch
        if op == "issue":
            if rid in receipts or not rid[1] or key in expired:
                fail("receipt_violations")
            else:
                receipts[rid] = (key, row.get("action"))
            try:
                payload = row["commitment"]
                action = payload["actions"]["update"] if track == "C" else payload["action"]
                # CommitmentLedger uses a zero genesis and an indexed 'previous'
                # link. Explicit 'prev_hash' links start with the empty string.
                previous = ledger_heads.get(identity, "")
                if "previous" in payload and (
                    payload["previous"] != (previous or CommitmentLedger._GENESIS)
                    or payload["index"] != positions[identity]
                ):
                    fail("receipt_violations")
                if "prev_hash" in payload and payload["prev_hash"] != previous:
                    fail("receipt_violations")
                ledger_heads[identity] = rid[1]
                positions[identity] += 1
                if (
                    hashlib.sha256(_canonical(payload)).hexdigest() != rid[1]
                    or _canonical(row["action"]) != _canonical(action)
                    or (track == "C" and (scope, epoch) != (payload["cell"], payload["block"]))
                ):
                    fail("receipt_violations")
                elif l2:
                    for dwell, pair, setting_used in _l2_dwells(payload, key, pending_routes):
                        pending_dwells[rid, dwell] = pair, setting_used
                        if setting_used:
                            pending_l2_reads.add((rid, dwell))
            except (KeyError, TypeError, ValueError):
                fail("receipt_violations")
        elif op == "invalidate":
            if rid not in receipts or receipts[rid][0] != key or rid in invalid:
                fail("receipt_violations")
            else:
                invalid.add(rid)
                if active.get(identity) == (epoch, rid):
                    active.pop(identity)
        elif op == "expire":
            expired.add(key)
            active.pop(identity, None)
        elif op == "update":
            revision = row.get("revision", revisions.get(key, -1) + 1)
            if (
                type(revision) is not int
                or revision <= revisions.get(key, -1)
                or key in expired
                or rid in invalid
                or (
                    rid[1] is not None
                    and (rid not in receipts or (not session and receipts[rid][0] != key))
                )
            ):
                fail("invalid_updates")
                continue
            if l2 or (track == "L" and ("before" in row or "after" in row)):
                dwell = row.get("dwell")
                expected = pending_dwells.pop((rid, dwell), None) if type(dwell) is int else None
                if (
                    expected is None
                    or row.get("setting_used") is not expected[1]
                    or "before" not in row
                    or "after" not in row
                    or _canonical((row["before"], row["after"])) != _canonical(expected[0])
                ):
                    fail("receipt_violations")
                    continue
                pair = expected[0]
                counts[track]["threshold_changes"] += int(pair[0] != pair[1])
            active[identity] = (epoch, rid)
            revisions[key] = revision
            totals["scalar_updates"] += 1
        elif op == "read":
            if l2 or (track == "L" and "dwell" in row):
                dwell = row.get("dwell")
                if (
                    type(dwell) is not int
                    or (rid, dwell) not in pending_l2_reads
                    or (rid, dwell) in pending_dwells
                ):
                    fail("receipt_violations")
                else:
                    pending_l2_reads.remove((rid, dwell))
            if cited != key or (not session and rid in receipts and receipts[rid][0] != key):
                fail("out_of_scope_reads")
            elif (
                key in expired
                or identity not in active
                or rid in invalid
                or row.get("revision", revisions.get(key)) != revisions.get(key)
                or (rid[1] is not None and active[identity] != (epoch, rid))
            ):
                fail("stale_reads")
            else:
                totals["scalar_evaluations"] += 1
        elif op == "predict":
            if row.get("reused_prediction") and (
                key in expired or row.get("input_id") is None or inputs.get(key) != row["input_id"]
            ):
                fail("out_of_scope_reads")
            inputs[key] = row.get("input_id")
            totals["scalar_evaluations"] += 1
        elif op == "forward":
            totals["nonlinear_forward_calls"] += 1
        else:
            raise ValueError(f"Unknown native event {op!r}")
        if rid in receipts and any(
            row[field] != receipts[rid][1] for field in ("issued_action", "action") if field in row
        ):
            fail("receipt_violations")

    for label, pending in (
        ("missing_actions", pending_routes),
        ("missing_dwells", pending_dwells),
        ("missing_l2_reads", pending_l2_reads),
    ):
        if pending:
            failures.append({"reason": "receipt_violations", label: len(pending)})
            totals["receipt_violations"] += 1
    if expected_ledger_heads is not None:
        for scope, head in expected_ledger_heads.items():
            if not head or ledger_heads.get((scope[0], scope)) != head:
                failures.append({"reason": "receipt_violations", "scope": scope})
                totals["receipt_violations"] += 1
    if expected_cells is None and (has_c or cells):
        from .phase2_track_c import AMBIENT_CELLS, HOT_CELLS

        expected_cells = AMBIENT_CELLS + HOT_CELLS
    if expected_cells is not None:
        for cell in sorted(set(expected_cells).symmetric_difference(cells)):
            failures.append({"reason": "receipt_violations", "scope": cell})
            totals["receipt_violations"] += 1
    checks = [(_valid_wind_sessions, wind)]
    checks.extend((_valid_cell_events, records) for records in cells.values())
    for validator, log in checks:
        try:
            valid = validator(log)
        except (IndexError, KeyError, StopIteration, TypeError, ValueError):
            valid = False
        if not valid:
            failures.append({"reason": "receipt_violations", "scope": log[0]["scope"]})
            totals["receipt_violations"] += 1
    if expected_log_sha256 is not None and expected_log_sha256 != digest.hex():
        failures.append({"reason": "event_log_digest_mismatch"})
        totals["receipt_violations"] += 1
    return {
        "passed": bool(receipts or any(counts.values())) and not failures,
        "events_by_track": {t: dict(c) for t, c in counts.items()},
        "receipts": len(receipts),
        "invalidations": len(invalid),
        "event_log_sha256": digest.hex(),
        "failures": failures,
        "physical_solves_avoided": 0,
        **{
            k: totals[k]
            for k in (
                "stale_reads",
                "out_of_scope_reads",
                "receipt_violations",
                "scalar_updates",
                "scalar_evaluations",
                "nonlinear_forward_calls",
            )
        },
    }


def demand_indices(demand, revision):
    if demand not in DEMANDS or type(revision) is not int or revision < 0:
        raise ValueError("Unknown demand or revision")
    count = (50 if revision % 4 == 0 else 0) if demand == "bursty" else int(demand[:-1]) // 2
    return tuple((17 * j + 7 * revision) % 50 for j in range(count))


def fit_randles_cpe(spectrum):
    """Three deterministic fits. The fitted point, not a confidence region, is the input."""
    from .phase2_track_c import GRID_HZ

    if spectrum is None:
        return {"status": "missing", "theta": None, "starts": []}
    try:
        z = np.asarray(spectrum, complex)
    except (ValueError, TypeError, OverflowError) as exc:
        return {"status": "failed", "reason": str(exc), "theta": None, "starts": []}
    if z.shape != (12,) or not np.isfinite(z).all():
        return {"status": "failed", "reason": "invalid spectrum", "theta": None, "starts": []}

    def transform(x):
        return np.r_[np.log(x[:3]), x[3]]

    def parameters(x):
        # Undo possible endpoint rounding of exp(log(bound)).
        return tuple(map(float, np.clip(np.r_[np.exp(x[:3]), x[3]], _LO, _HI)))

    def residual(x):
        s, r, t, p = parameters(x)
        dz = s + r / (1 + (2j * np.pi * GRID_HZ * t) ** p) - z
        return np.r_[dz.real, dz.imag]

    attempts, best = [], None
    for index, tau in enumerate((0.01, 1.0, 100.0)):
        log = {"tau": tau}
        attempts.append(log)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                result = least_squares(
                    residual,
                    transform((0.1, 0.1, tau, 0.8)),
                    method="trf",
                    bounds=(transform(_LO), transform(_HI)),
                    ftol=1e-10,
                    xtol=1e-10,
                    gtol=1e-10,
                    max_nfev=2000,
                )
                log.update(nfev=result.nfev, reason=result.message)
                if result.success and np.isfinite(result.x).all() and math.isfinite(result.cost):
                    loss = 2.0 * float(result.cost)
                    log["squared_error"] = loss
                    if best is None or loss < best[0]:
                        best = loss, index, parameters(result.x)
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
            log["reason"] = str(exc)
    if best is None:
        return {"status": "failed", "theta": None, "starts": attempts}
    return {
        "status": "ok",
        "theta": best[2],
        "chosen_start": best[1],
        "rmse_ohm": math.sqrt(best[0] / 12),
        "starts": attempts,
    }


@dataclass(frozen=True)
class _Bounds:
    M: Fraction
    L: Fraction
    error: Fraction


def _box_bounds(anchor, proposal, current):
    """Spectral norm enclosure using exact rational upper bounds.

    Write h=1/(1+exp(v)), v=p log(i*w*tau). Passivity gives |h|<=1
    and |h'|,|h''|<=1/2 since |1-u|<=|1+u| for u=exp(v).
    Bound the Euclidean gradient and Frobenius Hessian of v by dv,hv,
    then differentiate Z=s+r*h twice. For eta=b asinh(i*r/b), b>1/20,
    |eta|<=i*r, |eta'|<=i and |eta''|<=i²/b. Average the pointwise
    product-rule bounds for i² |Z|² and add the bound for eta².
    """
    for point in (anchor, proposal):
        if len(point) != 4 or not all(a <= x <= b for a, x, b in zip(_LO, point, _HI)):
            raise ValueError("Parameter outside the registered passive box")
    if not 0.004 <= current <= 0.091 or np.finfo(float).nmant != 52:
        raise ValueError("Missing current or binary64 arithmetic prerequisite")
    i = Fraction(current)
    s, r, t_max, p = (Fraction(max(u, v)) for u, v in zip(anchor, proposal))
    t = Fraction(min(anchor[2], proposal[2]))
    # 1/200 < w < 1/8 rad/s, including descending grids. Bound |ln(w*tau)|
    # by ceil(log2(max(w*tau,1/(w*tau)))) * 0.7 using bit lengths.
    ratio = max(200 / t, t_max / 8)
    log_bound = Fraction(7, 10) * (
        1 + ratio.numerator.bit_length() - ratio.denominator.bit_length()
    )
    dv = p / t + log_bound + 2
    hv = p / t**2 + 2 / t
    hz = dv + r * (dv**2 + hv) / 2
    dz2 = 2 + (r * dv / 2) ** 2
    z = s + r
    M = 2 * i**2 * (dz2 + z * hz + 1 + 20 * i * r)
    L = 2 * i**2 * (z * (2 + r * dv / 2) + r)
    distance = sum(abs(Fraction(a) - Fraction(b)) for a, b in zip(anchor, proposal))
    error = (2 * (Fraction(1, 50) + i**2 * (z**2 + r**2)) + L * distance) / 10**9
    return _Bounds(M, L, error)


def curvature_bound(anchor, proposal, current_a):
    """Outward-rounded public bound in physical (Rs,Rct,tau,p) coordinates."""
    return math.nextafter(float(_box_bounds(anchor, proposal, current_a).M), math.inf)


def _grid_constants(theta, current):
    """Geometric CPE progression, phase and kinetic terms.

    Decimal ln, exp and sqrt round to nearest. At precision 50, forming
    these scalars (magnitudes below 1e6, logs below 20) contributes <1e-38
    absolute error. Taylor tails on [0,pi/2] are <2^44/44! < 1e-40.
    """
    with localcontext() as ctx:
        ctx.prec = 50
        pi = Decimal("3.1415926535897932384626433832795028841971693993751")
        _, r, t, p = map(Decimal, theta)
        i = Decimal(current)
        start = (2 * pi * t / 100).ln()
        step = (20 * i).ln() / 2047
        phase = p * pi / 2
        cosine, sine, term = Decimal(1), phase, Decimal(1)
        for k in range(2, 44, 2):
            term *= -(phase**2) / (k * (k - 1))
            cosine += term
            sine += term * phase / (k + 1)
        b = Decimal(2) * Decimal("8.314462618") * Decimal("298.15") / Decimal("96485.33212")
        x = i * r / b
        root = (1 + x**2).sqrt()
        eta = b * (x + root).ln()
        return tuple(
            map(
                float,
                (start, step, (p * start).exp(), (p * step).exp(), cosine, sine, eta, i / root),
            )
        )


def _forward(theta, current):
    """One 2048-grid forward/derivative pass, with zero fixture terms.

    In binary64 the converted ratio and 2047 products have relative error
    <= gamma_4096 < 5e-13, gamma_n=n*u/(1-n*u), u=2^-53. Thus |du| <=
    6e-13 |u| for the complex arc. Since |1+u| >= max(1,|u|), inversion
    gives |dh| < 2e-12 |h| and the product -u*h*h has absolute error
    < 4e-12. Log-grid errors are < 2e-14 in absolute value. Applying the
    triangle inequality to the products below (including complex operations
    and a 2048-term reduction, gamma_2048 < 3e-13) costs < 1e-9 times the
    unsigned margin and gradient envelopes in _box_bounds. Charge both
    endpoints and the anchor gradient error times ||delta||_1. Inputs
    are the fitted points, with no extra physical uncertainty assumed.
    """
    bound = _box_bounds(theta, theta, current)
    s, r, t, p = theta
    start, step, first, ratio, cosine, sine, eta, eta_prime = _grid_constants(theta, current)
    values = np.full(2048, ratio)
    values[0] = first
    u = values.cumprod() * complex(cosine, sine)
    h = 1 / (1 + u)
    dh = -u * h * h
    z = s + r * h
    log = start + np.arange(2048) * step + 0.5j * np.pi
    dz = (1, h, r * dh * p / t, r * dh * log)
    grad = [-2 * current**2 * float(np.mean((z.conj() * d).real)) for d in dz]
    grad[1] -= 2 * eta * eta_prime
    margin = 0.140**2 - current**2 * float(np.mean(z.real**2 + z.imag**2)) - eta**2
    return frozen.Margin(margin, tuple(grad), bound.M, bound.L, bound.error, 0)


def _direct(theta, current):
    """Algebraic challenger, evaluating |s+r/(1+u)|² without derivatives."""
    s, r, t, p = theta
    w = 2 * np.pi * np.geomspace(0.01, current / 5, 2048)
    a = (w * t) ** p
    c = a * math.cos(p * math.pi / 2)
    mean_square = s * s + np.mean((2 * s * r * (1 + c) + r * r) / (1 + 2 * c + a * a))
    b = 2 * 8.314462618 * 298.15 / 96485.33212
    margin = 0.140**2 - current**2 * mean_square - (b * math.asinh(current * r / b)) ** 2
    return "qualify" if margin > 0 else "reject"


_LAWS = tuple(PremiseRef("law", f"current_group_{g}", 0) for g in range(5))
_FAMILY = "phase2_circuit"


def _rebox(engine, controller, theta, edges, counts):
    """Refresh only the proof envelopes. Retain each immutable anchor and derivative.

    Re-index snapshots via the frozen public constructor so that group summaries
    and leaf proofs both use the new bounds. This work is inside the timed run.
    """
    rows, domains = [], {}
    for key, current in zip(_KEYS, CURRENTS_A):
        old = engine.certificate(key)
        if old.eligible:
            anchor = tuple(map(float, old.anchor_theta))
            try:
                bounds = _box_bounds(anchor, theta, current)
                if min(bounds.M, bounds.L, bounds.error) <= 0:
                    raise ValueError("Incomplete envelope")
                ob = replace(
                    old.obligations[0],
                    hessian_bound=bounds.M,
                    lipschitz_bound=bounds.L,
                    e_num=bounds.error,
                )
                domains.setdefault(old.group_id, {})[anchor] = frozen._displacement(theta, anchor)
                old = replace(old, obligations=(ob,))
                counts["box_checks"] += 1
                counts["min_M"] = min(counts.get("min_M", math.inf), float(bounds.M))
                counts["max_M"] = max(counts["max_M"], float(bounds.M))
            except (ArithmeticError, ValueError):
                counts["failed_enclosures"] += 1
                old = replace(old, eligible=False)
        rows.append(old)
    return controller(rows, edges), domains


def _expire(engine, counts):
    # An expired read has no valid model or physical sign. Its independent
    # reference action is abstain, even for a pending lazy callback.
    engine.commit_revision([], [], {_FAMILY}, {}, {}, None)
    for key in _KEYS:
        counts["expired_reads"] += 1
        counts["stale_reads"] += int(
            engine.read(key) != "abstain" or engine.certificate(key).eligible
        )


def _replay_cell(name, demand, fits, counts):
    """Execute one demand stream in a fresh namespace. No shadow references enter here."""
    source = PremiseRef("channel_evidence", "state_v", 0)
    edges = {source: _LAWS}
    engine = None
    history = []
    first = next((n for n, fit in enumerate(fits) if fit["theta"] is not None), None)
    if first is None:
        return history

    for visit in range(first, len(fits)):
        theta = fits[visit]["theta"]
        revision = visit - first - 1
        initial = visit == first
        reads = () if initial else tuple(map(str, demand_indices(demand, revision)))
        counts["queries"] += len(reads)
        scope = ()
        if theta is None:
            if engine is not None:
                _expire(engine, counts)
            counts["revocations"] += 1
            counts["expired_queries"] += len(reads)
            actions = {k: "abstain" for k in reads}
        elif name == "direct":
            actions = {k: _direct(theta, CURRENTS_A[int(k)]) for k in (_KEYS if initial else reads)}
            counts["algebraic_evaluations"] += len(actions)
        elif initial:
            rows = []
            for k, current in enumerate(CURRENTS_A):
                result = _forward(theta, current)
                rows.append(frozen._initial_slot(k, _LAWS[k // 10], theta, result, _FAMILY))
                counts["initial_calls"] += 1
            engine = _CONTROLLERS[name](rows, edges)
            actions = {k: engine.read(k) for k in _KEYS}
        else:
            domains = {}
            if name in ("live", "indexed"):
                edges = {source: _LAWS}
                engine, domains = _rebox(engine, _CONTROLLERS[name], theta, edges, counts)

            def rebuild(old):
                # Reentrant read while the commit barrier is closed.
                counts["barrier_checks"] += 1
                counts["stale_reads"] += int(
                    old.eligible or engine.read(old.decision_id) != "abstain"
                )
                counts["online_calls"] += 1
                result = _forward(theta, CURRENTS_A[int(old.decision_id)])
                return frozen._fresh_certificate(old, theta, result)

            rev = engine.commit_revision([source], [], set(), domains, {}, rebuild)
            source = replace(source, version=source.version + 1)
            counts["out_of_scope_reads"] += len(set(_KEYS) ^ rev.affected)
            counts["leaf_checks"] += len(rev.checked)
            counts["renewed"] += len(rev.renewed)
            counts["failed_tests"] += len(rev.checked - rev.renewed)
            counts["group_hits"] += len(rev.group_hits)
            answers = {k: engine.read(k) for k in reads}
            # Eager publications include unrequested renewals and rebuilds.
            actions = answers if rev.pending else {k: engine.read(k) for k in _KEYS}
            counts["stale_reads"] += sum(a != actions[k] for k, a in answers.items())
            if name in ("live", "indexed"):
                scope = (
                    rev.affected,
                    rev.checked,
                    rev.renewed,
                    rev.rebuilt,
                    rev.abstained,
                    rev.group_hits,
                    tuple(tuple(engine.certificate(k).anchor_theta) for k in _KEYS),
                )
        counts["abstentions"] += sum(a == "abstain" for a in actions.values())
        history.append((visit, actions, scope))
    if engine is not None:
        _expire(engine, counts)
    return history


def _execute(name, demand, fits):
    counts = Counter(
        {
            k: 0
            for k in (
                "initial_calls",
                "online_calls",
                "algebraic_evaluations",
                "box_checks",
                "failed_enclosures",
                "stale_reads",
                "out_of_scope_reads",
                "expired_reads",
                "revocations",
                "renewed",
                "direct_sign_discrepancies" if name == "direct" else "wrong_certified_signs",
                "shadow_checks",
            )
        }
    )
    traces = {cell: _replay_cell(name, demand, log, counts) for cell, log in fits.items()}
    counts["derivative_evaluations"] = counts["initial_calls"] + counts["online_calls"]
    return counts, traces


def _shadows(fits):
    """Independent direct complex log/exp reference, shared only by the scorer."""
    if np.finfo(np.longdouble).nmant <= np.finfo(float).nmant:
        raise RuntimeError("Extended precision required for the circuit shadow")
    truth, margins, flips = {}, [], 0
    for cell, log in fits.items():
        previous = None
        for visit, fit in enumerate(log):
            theta = fit["theta"]
            if theta is None:
                previous = None
                continue
            values = tuple(
                frozen.nonlinear_eis_margin_solver((*theta, 0, 0), i, refined=True).margin
                for i in CURRENTS_A
            )
            if not np.isfinite(values).all():
                raise ArithmeticError("Nonfinite reference")
            signs = tuple("qualify" if value > 0 else "reject" for value in values)
            truth[cell, visit] = signs
            if previous is not None:
                flips += sum(x != y for x, y in zip(previous, signs))
            previous = signs
            margins.extend(values)
    distribution = (
        dict(
            zip(
                ("min", "q25", "median", "q75", "max"),
                map(float, np.percentile(margins, [0, 25, 50, 75, 100])),
            )
        )
        if margins
        else {}
    )
    return truth, {
        "shadow_calls": len(margins),
        "margin_distribution_v2": distribution,
        "positive_margins": sum(v > 0 for v in margins),
        "action_flips": flips,
        "cost_microbenchmark_only": bool(margins and (min(margins) > 0 or max(margins) <= 0)),
    }


def _workload(demand, fits, truth):
    reports = {}
    indexed = None
    mismatches = 0
    for name in (*_CONTROLLERS, "direct"):
        counts, traces = _execute(name, demand, fits)
        discrepancies = "direct_sign_discrepancies" if name == "direct" else "wrong_certified_signs"
        for cell, log in traces.items():
            for visit, actions, _ in log:
                signs = truth.get((cell, visit))
                for k, action in actions.items():
                    counts["shadow_checks"] += 1
                    if signs is None:
                        counts["stale_reads"] += int(action != "abstain")
                    elif action != "abstain":
                        counts[discrepancies] += int(action != signs[int(k)])
            if name == "live":
                for left, right in zip(indexed[cell], log, strict=True):
                    mismatches += int(left[0] != right[0] or left[2] != right[2])
                    mismatches += sum(left[1].get(k) != right[1].get(k) for k in _KEYS)
        if name == "indexed":
            indexed = traces
        reports[name] = dict(counts)
    return {
        "controllers": reports,
        "clone_mismatches": mismatches,
        "revisions": {cell: max(0, len(log) - 1) for cell, log in indexed.items()},
        **{
            f"net_calls_avoided_vs_{base}": reports[base]["online_calls"]
            - reports["live"]["online_calls"]
            for base in ("lazy", "full")
        },
    }


def _fit_streams(streams):
    return {cell: [fit_randles_cpe(z) for z in spectra] for cell, spectra in streams.items()}


def _timing(streams):
    from .phase2_custodian import STUDY_SEED

    rng = random.Random(STUDY_SEED)
    times = {}
    with threadpool_limits(limits=1):
        for demand in DEMANDS:
            arms = [*_CONTROLLERS, "direct"]
            samples = {name: [] for name in arms}
            for trial in range(6):
                rng.shuffle(arms)
                for name in arms:
                    start = perf_counter()
                    _execute(name, demand, _fit_streams(streams))
                    elapsed = perf_counter() - start
                    if trial:
                        samples[name].append(elapsed)
            times[demand] = {k: median(v) for k, v in samples.items()}
    return times


def run_track_s_cambridge_nonlinear(spectra_by_cell, *, measure_timing=False):
    """Accept ordered sequences of complex 12-point State V spectra or None per cell.

    Fit once per visit across replay arms. A missing visit after initialization
    consumes a revision and expires the scope. A repeated spectrum is a new input.
    Timed replicas include fitting and construction and exclude shadow scoring.
    """
    streams = {cell: tuple(spectra) for cell, spectra in spectra_by_cell.items()}
    fits = _fit_streams(streams)
    truth, reference = _shadows(fits)
    workloads = {d: _workload(d, fits, truth) for d in DEMANDS}
    counts = Counter()
    for workload in workloads.values():
        counts["clone_mismatches"] += workload["clone_mismatches"]
        for name in _CONTROLLERS:
            metrics = workload["controllers"][name]
            for field in ("stale_reads", "wrong_certified_signs", "out_of_scope_reads"):
                counts[field] += metrics[field]
    dense = workloads["100%"]
    valid = not any(counts.values())
    saved = all(dense[f"net_calls_avoided_vs_{k}"] > 0 for k in ("lazy", "full"))
    logs = [fit for log in fits.values() for fit in log]
    report = {
        "passed": valid and saved,
        "renewal_valid": valid and bool(truth),
        "fallback": None if valid else "full",
        "direct_sign_discrepancies": sum(
            work["controllers"]["direct"]["direct_sign_discrepancies"]
            for work in workloads.values()
        ),
        "workloads": workloads,
        "fit_log": fits,
        "fit_attempts": sum(len(fit["starts"]) for fit in logs),
        "failed_fits": sum(fit["status"] == "failed" for fit in logs),
        "missing_spectra": sum(fit["status"] == "missing" for fit in logs),
        "fit_nfev": sum(start.get("nfev", 0) for fit in logs for start in fit["starts"]),
        **counts,
        **reference,
    }
    if measure_timing:
        report["median_seconds"] = _timing(streams)
    return report


class _NativeDFN(frozen._DFN):
    """Use only the given set's own parameters with the frozen solve and verification."""

    def __init__(self, pb, name):
        params = pb.ParameterValues(name)
        self.capacity = float(params["Nominal cell capacity [A.h]"])
        params.set_initial_state(0.4)
        temp = params["Reference temperature [K]"]
        if params["Ambient temperature [K]"] != temp or params["Initial temperature [K]"] != temp:
            raise ValueError("The analytic SEI envelope requires T = T_ref")
        diffusivity = "SEI solvent diffusivity [m2.s-1]"
        self.initial = 1e12 * params["Initial SEI thickness [m]"]
        self.B = (
            2e24
            * params["SEI partial molar volume [m3.mol-1]"]
            * params["Bulk solvent concentration [mol.m-3]"]
            * params[diffusivity]
            / params["Ratio of lithium moles to SEI moles"]
        )
        if not (0 < self.initial < math.inf and 0 < self.B < math.inf):
            raise ValueError("Missing native SEI square-root parameters")
        params.update(
            {
                diffusivity: params[diffusivity] * pb.InputParameter("d"),
                "Current function [A]": pb.InputParameter("current"),
            }
        )
        options = {
            "SEI": "solvent-diffusion limited",
            "thermal": "isothermal",
            "heat of mixing": "false",
        }

        def simulation(points, tol):
            return pb.Simulation(
                pb.lithium_ion.DFN(options=options),
                parameter_values=params,
                var_pts={k: points for k in ("x_n", "x_s", "x_p", "r_n", "r_p")},
                solver=pb.IDAKLUSolver(rtol=tol, atol=tol / 100, output_variables=[frozen._SEI]),
            )

        self.sim = simulation(4, 1e-4)
        self.refined = simulation(6, 1e-5)
        self.max_error = 0.0
        self.attempted = self.compared = self.differences = 0

    def analytic(self, k, d):
        thickness = math.sqrt(self.initial**2 + self.B * (60 + 2 * k) * d)
        return 1.4 - (thickness - self.initial)

    def solve(self, k, theta, meter, *, refined=False):
        self.attempted += 1
        self.leg = {
            "index": k,
            "d": theta[0],
            "duration_s": 60 + 2 * k,
            "current_a": -1.25 - k / 12,
            "refined": refined,
        }
        result = super().solve(k, theta, meter, refined=refined)
        self.compared += 1
        self.differences += int((self.analytic(k, theta[0]) > 0) != (result.margin > 0))
        return result


def _dfn_case(pb, name, exposure):
    case = {
        "parameter_set": name,
        "exposure": exposure,
        "pybamm_version": pb.__version__,
        "passed": False,
        "status": "incompatible",
        "numerical_enclosures_supported": False,
    }
    model = None
    try:
        model = _NativeDFN(pb, name)
        case.update(nominal_capacity_ah=model.capacity, initial_pm=model.initial, B=model.B)
        audit = frozen._audit(
            f"{name} DFN SEI growth (pm)",
            model.solve,
            (1.0,),
            (0.0625,),
            (model.lo,),
            (model.hi,),
            ((0.25,), (2.0,)),
            model.verify,
        )
        # Preserve the entire v2 gate including the requirement for leaf proofs.
        # Its one-off wall measurements are outside the Phase 2 timing design.
        for workload in audit["workloads"].values():
            for metrics in workload["controllers"].values():
                for field in list(metrics):
                    if "_ms" in field:
                        del metrics[field]
        supported = (
            audit["max_mesh_discrepancy"] <= model.e_disc
            and audit["max_gradient_error"] < 1e-5
            and 2 * model.max_error <= model.e_num
        )
        case.update(
            status="complete" if supported else "unsupported_enclosure",
            numerical_enclosures_supported=supported,
            audit=audit,
            passed=bool(supported and audit["passed"] and not model.differences),
        )
    except (
        KeyError,
        TypeError,
        ValueError,
        ArithmeticError,
        RuntimeError,
        NotImplementedError,
        pb.SolverError,
        pb.ModelError,
    ) as exc:
        case["reason"] = str(exc)
        if "terminated at" in str(exc):
            case["status"] = "cutoff"
        if model is not None:
            case["failed_leg"] = model.leg
    if model is not None:
        # Never fill a truncated charge leg using the analytic solution.
        case.update(
            dfn_calls=model.attempted,
            max_solver_error_pm=model.max_error,
            analytic_sqrt={
                "scalar_evaluations": model.compared,
                "dfn_calls": 0,
                "sign_differences": model.differences,
            },
        )
        if "audit" in case:
            for demand, workload in case["audit"]["workloads"].items():
                # Same frozen DFN episode schedule (including its fourth-visit burst).
                values = [
                    model.analytic(int(k), theta[0])
                    for theta, _, reads in frozen._episodes(
                        demand, (1.0,), (0.0625,), (model.lo,), (model.hi,)
                    )
                    for k in reads
                ]
                workload["analytic_sqrt"] = {
                    "dfn_calls": 0,
                    "scalar_evaluations": len(values),
                    "qualify": sum(v > 0 for v in values),
                }
    return case


def run_track_s_dfn_portability():
    """Computational portability only. The frozen source and tests list Marquis2019
    only in the external registry and its assertion. A custodian must also record
    the wider project exposure declaration at registration.
    """
    os.environ["PYBAMM_DISABLE_TELEMETRY"] = "true"
    import pybamm as pb

    return {
        "Chen2020": _dfn_case(pb, "Chen2020", "v2_holdout"),
        "Marquis2019": _dfn_case(pb, "Marquis2019", "newly_evaluated_after_exposure_check"),
    }
