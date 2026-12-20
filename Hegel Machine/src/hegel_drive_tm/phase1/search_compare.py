"""Paired Phase 1C-IDM discovery and chart addressability.

Generation closes before any policy is run. Every arm takes the first verified
proposal, charges the independent refined audit, and retains failures in the
allocated block denominator.
"""
from __future__ import annotations

from hashlib import sha256
import math
from time import process_time

import numpy as np

from .. import solvers, verifier
from ..scenarios import REGIMES
from ..verifier import Status
from . import chart_forward

ARMS = ("U", "F", "F_template", "F_chart", "F_feasible", "R0", "H")
ADDRESS_ARMS = ("F_chart", "R0", "H")
SCHEDULES = ("front_first", "random_order", "balanced_cyclic")
SCALES = (.025, .05, .1, .2)
PRIMARY = .05
GROUPS = {"B0": REGIMES[:1], "B1": REGIMES[1:]}
ENDPOINTS = {"collision": "collision_safe", "task": "task_success"}
LOCK = {
    "arms": ARMS, "address_arms": ADDRESS_ARMS, "schedules": SCHEDULES,
    "random_order": "SHA-256 keyed Gate 0 stream per block, channel phase1-order",
    "seed": solvers.LOCK["seed"],
    "balanced_cyclic": "rotate to front/side/rear in merges, front/side in crossings, "
                       "cycle within each requested family using ordinal within stratum",
    "schedule_independent": ("U", "F"),
    "H": "direct refinement on curved stratum 3, else verify seed before refinement",
    "F": "two uniform, then uniform if no finite incumbent or 25% restart",
    "forward_controls": chart_forward.LOCK,
    "attempts": 8, "generation_cpu_s": .5, "attempt_cpu_s": .05,
    "probes": {"index": 0, "fractions": SCALES, "primary": PRIMARY, "clip": False},
    "regimes": GROUPS, "root_actions": ("A", "R_F"), "probe_actions": ("A",),
    "W": "any A collision and R_F passes endpoint in all regimes of group",
    "B": "W and A passes endpoint in all regimes of group on either adjacent probe",
}


def chart_order(block, schedule, index):
    """Permute the same eight draw IDs, balancing families before subdraws.

    Family is the requested lift, fixed before feature resolution. A mapped
    longitudinal lift can produce a corner_edge support at contact.
    """
    ids = tuple(range(LOCK["attempts"]))
    if schedule == "front_first":
        return ids
    if schedule == "random_order":
        rng = solvers.rng_for(block.token, "phase1-order", 0)
        return tuple(rng.permutation(len(ids)).tolist())
    if schedule != "balanced_cyclic":
        raise ValueError("unknown chart schedule")
    families = ((0, 2, 4), (1, 3, 5, 7), (6,)) if block.stratum in (0, 3) else (
        (0, 2, 4, 6), (1, 3, 5, 7))
    cycle, i = divmod(index, len(families))
    family = families[i]
    first = family[cycle % len(family)]
    return ids[first:] + ids[:first]


def _uniform_or_local(block, arm, draw, best):
    rng = solvers.rng_for(block.token, arm, draw)
    lo, hi = np.asarray(block.box).T
    restart = arm == "F" and draw >= 2 and (rng.random() < .25 or best is None)
    if arm == "F" and draw >= 2 and not restart:
        return np.clip(best + rng.uniform(-.25, .25, len(lo)) * (hi - lo), lo, hi).tolist(), False
    return rng.uniform(lo, hi).tolist(), restart


def _proposal(block, arm, draw, best, z, log, deadline):
    calls = log["calls"]
    if arm in ("U", "F"):
        eta, log["restart"] = _uniform_or_local(block, arm, draw, best)
    elif arm == "F_template":
        eta = chart_forward.template(block, draw)
    elif arm == "F_feasible":
        eta, log["stopping_loss"] = chart_forward.feasible(block, draw, calls, deadline)
    else:
        if z is None:
            z = solvers.terminal(block, draw, calls)
        log["query"] = z
        if (z.get("branch", block.token) != block.token or
                z.get("family", "committed-v1") != "committed-v1" or
                z["chart"] in ("ambiguous", "grazing")):
            log.update(status=Status.UNSUPPORTED_MODE, reason="unsupported chart or branch")
            return
        proof = solvers.impossibility(block, z, calls)
        if proof:
            log.update(status=Status.PROVED_EMPTY, reason="analytic outer bound", proof=proof)
            return
        if arm == "F_chart":
            eta, log["fit"] = chart_forward.chart_forward(block, z, calls, deadline)
        else:
            eta, log["projection"] = solvers.backward(block, z, calls)
            log["seed"] = eta
            if arm == "H":
                if block.stratum != 3:
                    initial = verifier.verify(block, eta, z, calls=calls, deadline=deadline)
                    log["seed_status"] = initial.status
                    if initial.status in (Status.VERIFIED, Status.BUDGET_EXHAUSTED):
                        return initial, eta
                eta, log["steps"] = solvers.refine(block, z, eta, calls, deadline)
    return verifier.verify(block, eta, z, calls=calls, deadline=deadline), eta


def _attempt(block, arm, draw, best, z=None):
    start = process_time()
    deadline = start + LOCK["attempt_cpu_s"]
    calls = verifier.counts()
    log = dict(draw=draw, calls=calls, steps=[], miss=None)
    witness = None
    try:
        outcome = _proposal(block, arm, draw, best, z, log, deadline)
        if outcome is not None:
            result, eta = outcome
            log.update(status=result.status, reason=result.reason, eta=eta, achieved=result.event)
            if "query" in log and result.event and result.event["pair"] == [0, 1]:
                log["residual"] = verifier.residual(result.event, log["query"])
            if result.status == Status.VERIFIED:
                witness = solvers._witness(block, eta, result, calls)
            elif arm == "F" and result.event is None and result.status == Status.EVENT_MISS:
                miss = solvers._miss(block, eta, result.trace, calls, deadline)
                if miss is not None and math.isfinite(miss):
                    log["miss"] = miss
    except TimeoutError as exc:
        log.update(status=Status.BUDGET_EXHAUSTED, reason=str(exc))
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        log.update(status=Status.NUMERIC_UNKNOWN, reason=str(exc))
    log["cpu_s"] = process_time() - start
    if log["cpu_s"] > LOCK["attempt_cpu_s"]:
        log.update(status=Status.BUDGET_EXHAUSTED, reason="attempt CPU cap", miss=None)
        witness = None
    return log, witness


def _charge(row, record):
    for key in row["calls"]:
        row["calls"][key] += int(record["calls"][key])


def search(block, arm, schedule="front_first", index=0, *, z=None):
    """One first-valid generation budget and one independent audit if entered."""
    if arm not in ARMS or (z is not None and arm not in ADDRESS_ARMS):
        raise ValueError("unknown or inapplicable arm")
    start = process_time()
    order = chart_order(block, schedule, index)
    if arm in LOCK["schedule_independent"]:
        order = tuple(range(LOCK["attempts"]))
    row = dict(token=block.token, parent=block.parent, stratum=block.stratum, arm=arm,
               attempts=[], n=0, invalid=0, calls=verifier.counts(), audit_cpu_s=0.,
               eta=None, history_hash=None, chart=None, residual=None, planner_evaluations=0)
    best, score, witness = None, math.inf, None
    for draw in order if z is None else (0,):
        if process_time() - start > LOCK["generation_cpu_s"] - LOCK["attempt_cpu_s"]:
            break
        log, witness = _attempt(block, arm, draw, best, z)
        row["attempts"].append(log)
        _charge(row, log)
        if witness is not None:
            break
        miss = log["miss"]
        if (log["status"] == Status.EVENT_MISS and log.get("achieved") is None
                and miss is not None and math.isfinite(miss) and miss < score):
            score, best = miss, np.asarray(log["eta"])

    elapsed = process_time() - start
    row.update(generation_cpu_s=elapsed, cpu_s=elapsed)
    if row["attempts"]:
        row["residual"] = row["attempts"][-1].get("residual")
    if witness is None:
        return row
    if elapsed > LOCK["generation_cpu_s"]:
        log.update(status=Status.BUDGET_EXHAUSTED, reason="block CPU cap")
        return row
    audit_start = process_time()
    calls = verifier.counts()
    audit = verifier.audit_witness(block, log["eta"], witness, calls, log.get("query"))
    row["audit"] = dict(status=audit.status, reason=audit.reason, calls=calls)
    _charge(row, row["audit"])
    row["audit_cpu_s"] = process_time() - audit_start
    if arm == "H" or audit.status != Status.VERIFIED:
        row["witness"] = witness
    if audit.status != Status.VERIFIED:
        row["invalid"] = 1
    else:
        digest = sha256(np.asarray(witness["trace"], dtype="<f8").tobytes())
        digest.update(np.asarray(witness["event"]["states"], dtype="<f8").tobytes())
        row.update(n=1, eta=log["eta"], history_hash=digest.hexdigest(), chart=audit.event["chart"])
        if "query" in log:
            row["residual"] = verifier.residual(audit.event, log["query"])
    row["cpu_s"] = process_time() - start
    return row


def address(block, z, arm):
    """Experiment 1A charges each requested chart exactly once."""
    if z is None:
        raise ValueError("missing prescribed target")
    return search(block, arm, z=z)


def address_block(block, z):
    return [address(block, z, arm) for arm in ADDRESS_ARMS]


def _replay(row, block, eta, actions):
    from .policies_v3 import evaluate

    start = process_time()
    world = evaluate(block, eta, actions=actions)
    _charge(row, world)
    row["planner_evaluations"] += sum(len(outcomes) for outcomes in world["modes"].values())
    keys = ("collision", "collision_safe", "task_success", "progress_margin_m",
            "needs_wait_override", "justified_wait", "comfort")
    if actions == LOCK["root_actions"]:
        keys += ("status", "pair", "tau", "cue_tick", "response_s", "aborted",
                 "offroad", "dynamics_violation", "threat")
    modes = {regime: {action: {k: out[k] for k in keys} for action, out in outcomes.items()}
             for regime, outcomes in world["modes"].items()}
    return dict(feasible=world["feasible"], supported=world["supported"], modes=modes,
                hit_pattern=world["hit_pattern"], calls=world["calls"], cpu_s=process_time() - start)


def _passes(world, action, endpoint, modes):
    return bool(world and world["feasible"] and world["supported"]
                and all(world["modes"][mode][action][endpoint] for mode in modes))


def _metrics(root, probes, modes):
    hit = bool(root and any(root["modes"][mode]["A"]["collision"] for mode in modes))
    result, scales = {}, {str(scale): {} for scale in SCALES}
    for name, key in ENDPOINTS.items():
        rescued = hit and _passes(root, "R_F", key, modes)
        result["W_" + name] = int(rescued)
        minimum = None
        for scale in SCALES:
            boundary = rescued and any(p["scale"] == scale and _passes(p, "A", key, modes)
                                       for p in probes)
            scales[str(scale)]["B_" + name] = int(boundary)
            if boundary and minimum is None:
                minimum = scale
        result["B_" + name] = scales[str(PRIMARY)]["B_" + name]
        result["minimum_scale_" + name] = minimum
    return result, scales


def discover(block, arm, schedule, index):
    """Experiment 1B. No clipping, resizing, early stopping or relabeling of probes."""
    start = process_time()
    row = search(block, arm, schedule, index)
    scored = process_time()
    root, probes = None, []
    if row["n"]:
        eta = row["eta"]
        root = _replay(row, block, eta, LOCK["root_actions"])
        lo, hi = block.box[0]
        for scale in SCALES:
            for sign in (-1, 1):
                delta = sign * scale * (hi - lo)
                adjacent = [eta[0] + delta, *eta[1:]]
                if lo <= adjacent[0] <= hi:
                    probe = _replay(row, block, adjacent, LOCK["probe_actions"])
                else:
                    probe = dict(feasible=False, unavailable="outside_box", cpu_s=0.,
                                 calls=verifier.counts())
                probes.append(dict(probe, scale=scale, delta=delta, offset=adjacent[0]))
    metrics, scales = _metrics(root, probes, REGIMES)
    by_mode = {}
    for group, modes in GROUPS.items():
        by_mode[group], by_scale = _metrics(root, probes, modes)
        for key, values in by_scale.items():
            scales[key].setdefault("by_mode", {})[group] = values
    for key, detail in scales.items():
        detail["probe_cpu_s"] = sum(p["cpu_s"] for p in probes if str(p["scale"]) == key)
    row.update(metrics, schedule=schedule, by_mode=by_mode, by_scale=scales, root=root,
               probes=probes, hit_pattern=root["hit_pattern"] if root else "none",
               downstream_cpu_s=process_time() - scored, cpu_s=process_time() - start)
    return row


def discover_block(block, index):
    """Index is the frozen ordinal within stratum, independent of worker or outcome."""
    return [discover(block, arm, schedule, index) for schedule in SCHEDULES for arm in ARMS]
