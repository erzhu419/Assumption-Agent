"""Blind, forward-planted synthetic recovery and independent refined audit."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import os
from time import monotonic, process_time

import numpy as np

from .blocks import Block, STRATA
from .road import Road
from .scenarios import bounds, reference
from .solvers import inverse_attempt
from .verifier import audit_witness, check, counts, Status

LOCK = {
    "seed": 104729, "family": "independent uniform upstream draws until regular contact",
    "per_stratum": 500, "ego_speed": [6.5,7.,7.5], "side": [-1,1],
    "curvatures": [-.022,-.016,.016,.022], "minimum": [475,450,450,450],
    "replay": "Gauss/GEOS dt=.005, bracket <=25 microseconds",
}


@lru_cache(maxsize=5)
def _road(k):
    return Road.synthetic(k)


def fixture(kind, index):
    width = [3.4,4.,6.,3.4][kind]
    speed = LOCK["ego_speed"][index%3]
    k = LOCK["curvatures"][index%4] if kind == 3 else 0.
    return Block(f"synthetic-{kind}-{index}","synthetic",kind,_road(k),0.,speed,
                 (-1)**index,width,False,bounds(kind,speed,width))


def plant(block, rng):
    """The builder observes no reverse proposal, loss or score."""
    rejected = Counter()
    calls = counts()
    for trial in range(1000):
        private = rng.uniform(*np.asarray(block.box).T)
        plan = reference(block,private,calls=calls)
        result = check(block,plan,calls,duration=5.5,dt=.005,tol=.000025)
        hit = result.event
        if result.status != Status.EVENT_MISS or hit is None:
            rejected[result.reason] += 1
        elif hit["pair"] != [0,1] or hit["bracket"][0] < 2.3 or hit["bracket"][1] > 5.5:
            rejected["prior pair or time"] += 1
        elif hit["tie"] or hit["chart"] in ("ambiguous","grazing") or hit["d_dot_n"] >= -.25:
            rejected["degenerate"] += 1
        else:
            query = {k: hit[k] for k in ("tau","states","yaw","point","pair","chart","normal","features")}
            query.update(branch=block.token, family="committed-v1")
            return query,private,rejected,calls
    raise RuntimeError("insufficient forward fixture support")


def _stratum(kind, n, deadline):
    ledger, problems = [], []
    rejected = Counter()
    invalid = empty = 0
    fixture_cpu = audit_cpu = 0.
    for i in range(n):
        if monotonic() >= deadline:
            break
        start = process_time()
        block = fixture(kind,i)
        rng = np.random.default_rng([LOCK["seed"],kind,i])
        z,private,failures,build_calls = plant(block,rng)
        rejected.update(failures)
        fixture_cpu += process_time()-start
        # Only the public inverse problem crosses this boundary.
        attempt = inverse_attempt(block,z)
        ledger.append(attempt)
        start = process_time()
        attempt["fixture"] = dict(index=i,rejections=dict(failures),calls=build_calls)
        if attempt["status"] == Status.PROVED_EMPTY:
            empty += 1
        if attempt["status"] == Status.VERIFIED:
            eta = attempt["eta"]
            audit_calls = counts()
            audit = audit_witness(block,eta,attempt["witness"],audit_calls,z)
            attempt["audit"] = dict(status=audit.status,reason=audit.reason,
                                    achieved=audit.event,calls=audit_calls)
            attempt["hidden_abs_error"] = np.abs(np.subtract(eta,private)).tolist()
            # Keep dense numeric records out of the cyclic object graph.
            # Conversion to lists for portable JSON happens once at receipt time.
            witness = attempt["witness"]
            for field in ("trace", "controls", "reset"):
                witness[field] = np.asarray(witness[field])
            if audit.status != Status.VERIFIED:
                invalid += 1
                problems.append(block.token + " refined replay failed")
        audit_cpu += process_time()-start
    times = np.array([r["cpu_s"]*1000 for r in ledger])
    successful = [r for r in ledger if r["status"] == Status.VERIFIED]
    k = len(successful)
    percentiles = np.percentile(times,[50,95,99,100]) if len(times) else [None]*4
    metrics = dict(zip(("p50_ms","p95_ms","p99_ms","max_ms"),percentiles))
    metrics.update(mean_ms=float(times.mean()) if len(times) else None,
                   cpu_per_verified_ms=float(times.sum()/k) if k else None)
    total = len(ledger)+sum(rejected.values())
    return dict(verified=k, attempted=len(ledger), invalid_emits=invalid,
                false_proved_empty=empty, integrity_violations=problems, timing=metrics,
                fixture_cpu_s=fixture_cpu, audit_cpu_s=audit_cpu, rejected=dict(rejected),
                rejection_rate=sum(rejected.values())/total if total else None,
                hidden_mean_abs_error=np.mean([r["hidden_abs_error"] for r in successful],
                                              axis=0).tolist() if k else None,
                statuses=dict(Counter(r["status"] for r in ledger)),
                modes={mode:dict(Counter(r["status"] for r in ledger if r["query"]["chart"]==mode))
                       for mode in sorted({r["query"]["chart"] for r in ledger})},
                ledger=ledger)


def run(per_stratum=500, adversarial=None, timeout_s=420.):
    from .panel_b import _one_thread
    if not 1 <= per_stratum <= 500:
        raise ValueError("expected 1..500 positives per stratum")
    start = monotonic()
    affinity = os.sched_getaffinity(0)
    cpu = min(affinity)
    try:
        os.sched_setaffinity(0,{cpu})
        with _one_thread():
            if adversarial is None:
                from . import adversarial as fixtures
                adversarial = fixtures.run()
            rows = {name:_stratum(i,per_stratum,start+timeout_s)
                    for i,name in enumerate(STRATA)}
    finally:
        os.sched_setaffinity(0,affinity)
    errors = list(adversarial["integrity_violations"])
    for row in rows.values():
        errors.extend(row["integrity_violations"])
    invalid, empty = (sum(r[k] for r in rows.values())
                      for k in ("invalid_emits","false_proved_empty"))
    elapsed = monotonic()-start
    complete = (adversarial["passed"] and elapsed <= timeout_s and
                all(r["attempted"] == 500 for r in rows.values()))
    timeouts = sum(r["statuses"].get(Status.BUDGET_EXHAUSTED, 0) for r in rows.values())
    # Timed-out draws already count against both recovery and mean cost.
    go = complete and not (invalid or empty or errors) and all(
        r["verified"] >= bar and r["timing"]["mean_ms"] < 10.
        for r,bar in zip(rows.values(),LOCK["minimum"]))
    return dict(strata=rows,complete=complete,go=go,invalid_emits=invalid,timeouts=timeouts,
                false_proved_empty=empty,integrity_violations=errors,cpu=cpu,
                adversarial=adversarial,wall_s=elapsed)

