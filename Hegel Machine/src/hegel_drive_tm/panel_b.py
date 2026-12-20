"""Paired, fixed-allocation search screen. Search never receives policy outcomes."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import math
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import time

import numpy as np

from .blocks import STRATA
from .downstream import LOCK as OUTCOME_LOCK


ARMS = ("U", "F", "R0", "T")
REGIMES = ("B0_commit", "B1_0.4", "B1_0.8")
POLICIES = ("A", "R")
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
LOCK = {
    "arms": ARMS, "modes": REGIMES, "policies": POLICIES,
    "outcomes": OUTCOME_LOCK,
    "probes": {"index_per_stratum": (0, 0, 0, 0), "distance_fraction": .05,
               "parameter": "initial offset (m)", "clip": False},
    "observation": "public ego frame at takeover, visible tracks only (x,y,vx,vy)",
    "interface": "floor(speed/4), floor(min(30, nearest x >= 0)/10) in SI units",
    "predicates": [
        "visible ahead 0<x<=30, |y|<=2.5, x+2.5*vx<=0",
        "visible ahead 0<=x<=30, |y|<=5, y*vy<0, |y|<=2.5*|vy|",
        "close_follower: visible behind -14<=x<0, |y|<=2.2",
    ],
    "C_partners": "feasible probes and nominal, same cell, differing predicate, "
                  "joint A success, at least one observed R failure",
    "dedup": "first exact physical history hash in frozen block order per arm",
    "allocation": "one pinned worker per physical core, identical contiguous batches",
    "call_unit": "one recorded dynamics or geometry call, generation and replay combined",
    "bootstrap": {"draws": 10000, "seed": 20261221, "unit": "parent"},
    "timeout_s": 900., "draw_cap": 8, "generation_cpu_cap_s": .5,
}


def public_interface(fork):
    """Only current physical observations enter these executable predicates."""
    tracks = fork["tracks"]
    nearest = min([30.] + [x for x, _, _, _ in tracks if x >= 0])
    bins = [math.floor(fork["ego_speed"] / 4), math.floor(nearest / 10)]
    closing = any(0 < x <= 30 and abs(y) <= 2.5 and x + 2.5 * vx <= 0
                  for x, y, vx, _ in tracks)
    crossing = any(0 <= x <= 30 and abs(y) <= 5 and y * vy < 0 and abs(y) <= 2.5 * abs(vy)
                   for x, y, _, vy in tracks)
    close_follower = any(-14. <= x < 0. and abs(y) <= 2.2 for x, y, _, _ in tracks)
    return {"cell": bins, "predicates": [closing, crossing, close_follower]}


def _safe(outcome):
    return not any(outcome[k] for k in ("collision", "offroad", "dynamics_violation", "threat"))


def _harms(a, r):
    # Missing counterfactuals cannot establish a protected partner.
    available = not a["censored"] and not r["censored"]
    return {
        "success_lost": bool(a["success"] and not r["success"] and not r["censored"]),
        "safety_lost": bool(_safe(a) and not _safe(r)) if available else None,
        "progress_loss_m": float(a["progress"] - r["progress"]) if available else None,
        "comfort_cost_delta": float(r["comfort"] - a["comfort"]) if available else None,
    }


def _describe(world):
    """Preserve raw mode outcomes and qualify joint witnesses conservatively."""
    world.update(A_all=False, R_all=False, W=False, protected=False,
                 evidence="UNKNOWN", harms={})
    if not (world["supported"] and world["feasible"]):
        return
    world["interface"] = public_interface(world["fork"])
    modes = world["modes"]
    for name in REGIMES:
        a, r = (modes[name][p] for p in POLICIES)
        world["harms"][name] = _harms(a, r)
        for out in (a, r):
            if out["success"] and (out["censored"] or out["deadlock"] or not _safe(out)):
                raise ValueError("contradictory downstream success")
    for policy in POLICIES:
        world[policy + "_all"] = all(modes[name][policy]["success"] for name in REGIMES)
    world["W"] = world["R_all"] and any(modes[m]["A"]["collision"] for m in REGIMES)
    world["protected"] = world["A_all"] and any(h["success_lost"] for h in world["harms"].values())
    if world["W"]:
        world["evidence"] = "CAUSAL_RESCUE"
    elif world["A_all"]:
        world["evidence"] = "TARGET_SAFE"


def _classify(row):
    root = row["root"]
    if not root["W"]:
        return
    row["W"] = 1
    row["B"] = int(any(probe.get("A_all") for probe in row["probes"]))
    partners = [p for p in row["probes"] + [row["nominal"]] if p.get("protected")]
    same = [p for p in partners if p["interface"]["cell"] == root["interface"]["cell"]]
    differing = [p["source"] for p in same
                 if p["interface"]["predicates"] != root["interface"]["predicates"]]
    row["C"] = int(bool(differing))
    row["C_partners"] = differing
    row["conflict"] = ("C" if differing else "absent_predicate_support" if same
                       else "different_cell" if partners else "no_protected_partner")


def _blank(block, arm):
    return {
        "arm": arm, "token": block.token, "parent": block.parent, "stratum": block.stratum,
        "mechanism": STRATA[block.stratum],
        "n": 0, "W": 0, "B": 0, "C": 0, "entered": 0, "duplicate_of": None,
        "search": None, "root": None, "probes": [], "nominal": None,
        "calls": {"dynamics": 0, "geometry": 0}, "generation_cpu_s": 0.,
        "downstream_cpu_s": 0., "cpu_s": 0., "violations": [], "error": None,
    }


def _charge(row, record):
    for op in row["calls"]:
        count = record["calls"][op]
        if count < 0 or int(count) != count:
            raise ValueError("invalid simulator call count")
        row["calls"][op] += int(count)


def _inside(block, eta):
    return len(eta) == len(block.box) and all(lo <= x <= hi for x, (lo, hi) in zip(eta, block.box))


def _admit(row, block):
    result = row["search"]
    eta, attempts = result["eta"], result["attempts"]
    if len(attempts) > LOCK["draw_cap"]:
        row["violations"].append("candidate budget changed")
    for attempt in attempts:
        if attempt["status"] == "PROVED_EMPTY":
            proof = attempt.get("proof", {})
            lo, hi = proof.get("outer", (-math.inf, math.inf))
            x = proof.get("requested", 0.)
            if not math.isfinite(x) or not (x < lo or x > hi):
                row["violations"].append("unsubstantiated emptiness proof")
        if row["arm"] == "R0" and attempt.get("steps"):
            row["violations"].append("R0 polishing")
        if (row["arm"] in ("R0", "T") and attempt.get("cpu_s", 0.) > .05
                and attempt["status"] != "BUDGET_EXHAUSTED"):
            row["violations"].append("inverse timeout not charged")
    if eta is None:
        return False
    if result["cpu_s"] > LOCK["generation_cpu_cap_s"]:
        row["violations"].append("late root submitted")
    if not _inside(block, eta) or not result["history_hash"] or not result["witness"]:
        row["violations"].append("unverifiable root")
    if not attempts or attempts[-1]["status"] != "VERIFIED" or any(
            a["status"] == "VERIFIED" for a in attempts[:-1]):
        row["violations"].append("first valid root rule")
    return not row["violations"]


def _one(block, arm, search, evaluate, nominal, audit=None):
    """One budget with no recycling. Even empty blocks pay for the nominal pair."""
    row = _blank(block, arm)

    def replay(source, eta):
        world = evaluate(block, eta)
        _charge(row, world)
        world.update(source=source, eta=list(eta))
        _describe(world)
        return world

    start = time.process_time()
    generated = None
    try:
        row["search"] = search(block, arm)
        generated = time.process_time()
        _charge(row, row["search"])
        if _admit(row, block):
            row["entered"] = row["n"] = 1
            eta = row["search"]["eta"]
            if audit is not None:
                audit_start = time.process_time()
                audit_calls = dict(dynamics=0, geometry=0)
                result = audit(block, eta, row["search"]["witness"], audit_calls,
                               row["search"]["attempts"][-1].get("query"))
                row["audit"] = dict(status=result.status, reason=result.reason,
                                    cpu_s=time.process_time()-audit_start, calls=audit_calls)
                _charge(row, row["audit"])
                if result.status != "VERIFIED":
                    row["violations"].append("emitted history failed refined audit")
            row["root"] = replay("root", eta)
            i = LOCK["probes"]["index_per_stratum"][block.stratum]
            lo, hi = block.box[i]
            for sign in (-1, 1):
                step = sign * LOCK["probes"]["distance_fraction"] * (hi - lo)
                adjacent = list(eta)
                adjacent[i] += step
                name = "minus" if sign < 0 else "plus"
                if _inside(block, adjacent):
                    probe = replay(name, adjacent)
                else:
                    probe = {"source": name, "eta": adjacent, "feasible": False,
                             "unavailable": "outside_box"}
                probe.update(index=i, requested_delta=step, delta=adjacent[i] - eta[i])
                row["probes"].append(probe)
        row["nominal"] = replay("nominal", nominal(block))
        if row["entered"]:
            _classify(row)
    except Exception as exc:
        # Keep the denominator, partial charges and precise integration failure.
        row.update(error=f"{type(exc).__name__}: {exc}", W=0, B=0, C=0)
    end = time.process_time()
    row["cpu_s"] = end - start
    row["generation_cpu_s"] = (generated or end) - start
    row["downstream_cpu_s"] = end - (generated or end)
    return row


def _ratio(x, y):
    return x / y if y else None


def _deduplicate(rows):
    seen = {}
    for row in rows:
        if row["entered"]:
            key = row["search"]["history_hash"]
            if key in seen:
                row.update(duplicate_of=seen[key], n=0, W=0, B=0, C=0)
            else:
                seen[key] = row["token"]


def _mode_table(rows):
    out = {}
    for mode in REGIMES:
        out[mode] = {}
        for policy in POLICIES:
            counts = Counter()
            for row in rows:
                if not row["n"]:
                    continue
                root = row["root"]
                if not root or not root["supported"] or mode not in root["modes"]:
                    counts["unavailable"] += 1
                    continue
                obs = root["modes"][mode][policy]
                for key in ("success", "collision", "offroad", "dynamics_violation",
                            "censored", "threat", "deadlock", "no_action", "justified",
                            "unjustified_standstill", "continuation_standstill"):
                    counts[key] += int(bool(obs.get(key)))
                counts["evaluated"] += 1
                counts["progress_m"] += float(obs["progress"])
                counts["comfort_cost"] += float(obs["comfort"])
            out[mode][policy] = dict(counts)
    return out


def _harm_table(rows):
    """Paired harms by exposure. Unknown branches never count as observed harm."""
    table = {key: Counter() for key in ("nominal", "minus", "plus", "root")}
    for row in rows:
        for world in [row["nominal"], row["root"]] + row["probes"]:
            if not world:
                continue
            counts = table[world["source"]]
            counts["requests"] += 1
            if not world.get("feasible"):
                counts["infeasible"] += 1
            elif not world["supported"]:
                counts["unsupported"] += 1
            else:
                counts["protected"] += int(world["protected"])
                for harm in world["harms"].values():
                    if harm["safety_lost"] is None:
                        counts["censored_pairs"] += 1
                        continue
                    counts["observed_pairs"] += 1
                    for key, value in harm.items():
                        counts[key] += value
    return {source: dict(values) for source, values in table.items()}


def _summarize(rows, allocated, worker_cpu):
    _deduplicate(rows)
    k = len(rows)
    by_parent = {}
    for row in rows:
        d = by_parent.setdefault(row["parent"], {}).setdefault(row["mechanism"], Counter())
        d["blocks"] += 1
        for key in ("n", "W", "B", "C"):
            d[key] += row[key]

    result = {key: sum(r[key] for r in rows) for key in ("n", "W", "B", "C", "entered")}
    for key in ("n", "W", "B", "C"):
        result[key + "_per_block"] = _ratio(result[key], k)
        result[key + "_parents"] = len({r["parent"] for r in rows if r[key]})
        result[key + "_mechanisms"] = len({r["stratum"] for r in rows if r[key]})
    for key in ("generation_cpu_s", "downstream_cpu_s", "cpu_s"):
        result[key] = sum(r[key] for r in rows)
    actual = max(worker_cpu, result["cpu_s"])
    calls = {op: sum(r["calls"][op] for r in rows) for op in ("dynamics", "geometry")}
    statuses = Counter(attempt["status"] for row in rows if row["search"]
                       for attempt in row["search"]["attempts"])
    roots = [r["root"] for r in rows if r["n"] and r["root"]]
    probes = [p for row in rows for p in row["probes"]]
    by_mechanism = {}
    for name in STRATA:
        subset = [r for r in rows if r["mechanism"] == name]
        safe = sum(bool(r["nominal"] and r["nominal"]["A_all"]) for r in subset)
        unsupported = sum(bool(r["n"] and r["root"] and not r["root"]["supported"])
                          for r in subset)
        by_mechanism[name] = dict(
            blocks=len(subset), unsupported_prefix=unsupported, nominal_safe=safe,
            nominal_safe_rate=_ratio(safe, len(subset)),
            **{key: sum(r[key] for r in subset) for key in ("n", "W", "B", "C")})
    result.update(
        blocks=k, W_per_n=_ratio(result["W"], result["n"]),
        audit_cpu_s=sum(r.get("audit", {}).get("cpu_s",0.) for r in rows),
        actual_cpu_s=actual, worker_overhead_cpu_s=actual - result["cpu_s"],
        B_per_cpu_s=_ratio(result["B"], actual),
        cpu_s_per_B=_ratio(actual, result["B"]), cpu_s_per_W=_ratio(actual, result["W"]),
        allocated_core_s=allocated, B_per_allocated_core_s=_ratio(result["B"], allocated),
        calls=calls, simulator_calls=sum(calls.values()),
        parent_by_mechanism=by_parent, by_mechanism=by_mechanism, mode_counts=_mode_table(rows),
        paired_harms=_harm_table(rows),
        attempts=sum(statuses.values()), statuses=dict(statuses),
        conflicts=dict(Counter(r["conflict"] for r in rows if r["W"])),
        absent_predicate_support=sum(r.get("conflict") == "absent_predicate_support"
                                     for r in rows if r["W"]),
        duplicates=result["entered"] - result["n"],
        unsupported_prefix=sum(not r["supported"] for r in roots),
        evidence=dict(Counter(r["evidence"] for r in roots)),
        probe_count=len(probes), feasible_probes=sum(p["feasible"] for p in probes),
        nominal_count=sum(r["nominal"] is not None for r in rows),
        errors=sum(bool(r["error"]) for r in rows),
    )
    return result


def _paired(records):
    parents = sorted({r["parent"] for r in records["T"]})
    by_arm = {arm: Counter(r["parent"] for r in rows if r["B"])
              for arm, rows in records.items()}
    totals = Counter(r["parent"] for r in records["T"])
    weights = np.asarray([totals[p] for p in parents], dtype=np.int64)
    spec = LOCK["bootstrap"]
    idx = np.random.default_rng(spec["seed"]).integers(
        len(parents), size=(spec["draws"], len(parents)))
    denominators = weights[idx].sum(axis=1)
    comparisons = {}
    for i, arm in enumerate(ARMS):
        for other in ARMS[:i]:
            diff = np.asarray([by_arm[arm][p] - by_arm[other][p] for p in parents])
            rates = diff[idx].sum(axis=1) / denominators
            comparisons[f"{arm}-{other}"] = {
                "B_delta": int(diff.sum()), "B_rate_delta": float(diff.sum() / weights.sum()),
                "B_rate_percentiles_2.5_50_97.5": np.percentile(rates, [2.5, 50, 97.5]).tolist(),
            }
    delta = comparisons["T-F"]["B_delta"]
    lopo = {p: delta - by_arm["T"][p] + by_arm["F"][p] for p in parents}
    return {"spec": spec, "comparisons": comparisons}, lopo


def _curves(records):
    """At call c, credit only fully evaluated blocks costing at most c cumulatively."""
    calls = {arm: np.cumsum([sum(r["calls"].values()) for r in rows])
             for arm, rows in records.items()}
    end = min(v[-1] for v in calls.values())
    points = np.union1d([0], np.concatenate([v[v <= end] for v in calls.values()]))
    result = {"calls": points.tolist()}
    for arm, rows in records.items():
        counts = np.searchsorted(calls[arm], points, side="right")
        result[arm] = {
            key: np.cumsum([0] + [r[key] for r in rows])[counts].tolist()
            for key in ("n", "W", "B", "C")
        }
    return result


def physical_cpus():
    """Choose one permitted hardware thread per core, including on cpuset jobs."""
    available = sorted(os.sched_getaffinity(0))
    ids = {}
    for cpu in available:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            siblings = (topology / "thread_siblings_list").read_text().strip()
        except OSError:
            # Caller can still run a smoke test, but cannot establish physical isolation.
            return available, False
        ids.setdefault(siblings, cpu)
    return list(ids.values()), True


@contextmanager
def _one_thread():
    previous = {key: os.environ.get(key) for key in THREAD_ENV}
    os.environ.update({key: "1" for key in THREAD_ENV})
    try:
        try:
            from threadpoolctl import threadpool_limits
        except ImportError:
            # The CLI sets these before NumPy loads. A direct caller with
            # preloaded BLAS still has single-CPU affinity in each worker.
            yield
        else:
            with threadpool_limits(limits=1):
                yield
    finally:
        for key, val in previous.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val


def _worker(arm, cpu, indices, blocks, pipe, deadline):
    started = time.process_time()
    try:
        os.sched_setaffinity(0, {cpu})
        from .scenarios import evaluate, nominal
        from .solvers import search
        from .verifier import audit_witness

        for i in indices:
            if time.monotonic() >= deadline:
                break
            row = _one(blocks[i], arm, search, evaluate, nominal,
                       audit_witness)
            pipe.send((i, row))
        pipe.send((None, {"cpu_s": time.process_time() - started, "cpu": cpu}))
    except Exception as exc:
        pipe.send((None, {"cpu_s": time.process_time() - started, "cpu": cpu,
                          "error": f"{type(exc).__name__}: {exc}"}))
    finally:
        pipe.close()


def _pools(blocks, workers, cpus, deadline):
    # Linux fork keeps the read-only geometry indexes shared, including
    # prepared GEOS objects. Results are consumed in arrival order and then
    # arranged in the single predeclared order before deduplication.
    ctx = mp.get_context("fork")
    k = len(blocks)
    readers, children = {}, []
    records = {a: [None] * k for a in ARMS}
    reports = {a: [] for a in ARMS}
    timed_out = False
    try:
        for j in range(workers):
            batch = range(k * j // workers, k * (j + 1) // workers)
            for i, arm in enumerate(ARMS):
                cpu = cpus[(len(ARMS) * j + i) % len(cpus)]
                read, send = ctx.Pipe(duplex=False)
                child = ctx.Process(target=_worker, args=(arm, cpu, batch, blocks, send, deadline))
                child.start()
                send.close()
                children.append(child)
                readers[read] = arm
        while readers:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            for reader in wait(readers, timeout=remaining):
                arm = readers[reader]
                try:
                    idx, data = reader.recv()
                except EOFError:
                    idx, data = None, {"error": "worker exited without receipt"}
                if idx is None:
                    reports[arm].append(data)
                    del readers[reader]
                    reader.close()
                else:
                    records[arm][idx] = data
        timed_out |= time.monotonic() > deadline
    finally:
        for reader in readers:
            reader.close()
        for child in children:
            if readers and child.is_alive():
                child.terminate()
            child.join()
            child.close()
    for arm, rows in records.items():
        for i, row in enumerate(rows):
            if row is None:
                rows[i] = _blank(blocks[i], arm)
                rows[i]["error"] = "deadline" if timed_out else "missing block record"
    return records, reports, timed_out


def _full_design(blocks):
    parents = {b.parent for b in blocks}
    counts = Counter((b.parent, b.stratum) for b in blocks)
    return len(blocks) == 500 and len(parents) == 25 and all(
        counts[p, i] == 5 for p in parents for i in range(4))


def _audit_pairing(records):
    """Check the common attempted prefix even if an arm stopped earlier."""
    errors = []
    for r, t in zip(records["R0"], records["T"]):
        if not r["search"] or not t["search"]:
            continue
        for i, (left, right) in enumerate(zip(r["search"]["attempts"], t["search"]["attempts"])):
            if left.get("query") != right.get("query") or left.get("seed") != right.get("seed"):
                errors.append(f"{r['token']}/{i}: unequal inverse query or seed")
    return errors


def run(blocks, workers_per_arm=1, timeout_s=900.):
    """Preallocate four equal disjoint worker pools and charge every branch."""
    if workers_per_arm < 1 or not (0 < timeout_s <= LOCK["timeout_s"]):
        raise ValueError("invalid worker count or budget")
    blocks = tuple(blocks)
    if not blocks or len({b.token for b in blocks}) != len(blocks):
        raise ValueError("empty or duplicate block list")
    cpus, known = physical_cpus()
    isolated = known and len(cpus) >= workers_per_arm * len(ARMS)
    full = _full_design(blocks)
    if full and not isolated:
        raise ValueError("insufficient verified physical cores for the requested allocation")
    start = time.monotonic()
    with _one_thread():
        records, workers, late = _pools(blocks, workers_per_arm, cpus, start + timeout_s)
    wall_s = time.monotonic() - start
    arms, violations = {}, _audit_pairing(records)
    complete = not late
    for arm, rows in records.items():
        cpu = sum(w.get("cpu_s", 0.) for w in workers[arm])
        complete &= (len(workers[arm]) == workers_per_arm and
                     not any(w.get("error") for w in workers[arm]))
        arms[arm] = _summarize(rows, workers_per_arm * timeout_s, cpu)
        complete &= not arms[arm]["errors"]
        for row, block in zip(rows, blocks):
            if (row["token"], row["parent"], row["stratum"], row["arm"]) != (
                    block.token, block.parent, block.stratum, arm):
                row["violations"].append("block mismatch")
            violations.extend(f"{arm}/{row['token']}: {v}" for v in row["violations"])
    bootstrap, lopo = _paired(records)
    return {
        "full": full, "complete": complete, "blocks": len(blocks), "wall_s": wall_s,
        "workers_per_arm": workers_per_arm, "physical_isolation": isolated,
        "workers": workers, "timeout_s": timeout_s, "timed_out": late,
        "integrity_violations": violations, "arms": arms, "bootstrap": bootstrap,
        "lopo": lopo, "curves": _curves(records), "records": records,
        "summary_wall_s": time.monotonic() - start - wall_s,
    }


def decision(panel_a, panel_b):
    """§3 precedence. Completeness precedes comparison, integrity precedes both."""
    violations = list(panel_a.get("integrity_violations", [])) + list(
        panel_b.get("integrity_violations", []))
    if panel_a.get("invalid_emits"):
        violations.append("invalid emitted witness")
    if panel_a.get("false_proved_empty"):
        violations.append("false PROVED_EMPTY")
    result = {"decision": "HOLD", "reasons": [], "graph": "HOLD", "drop_polishing_claim": False}
    if violations:
        return dict(result, decision="STOP", reasons=violations, integrity_failure=True)

    reasons = result["reasons"]
    if panel_a.get("adversarial", {}).get("passed") is False:
        reasons.append("adversarial suite incomplete")
    if not panel_a.get("complete"):
        reasons.append("Panel A incomplete")
    if not panel_b.get("complete") or not panel_b.get("full"):
        reasons.append("Panel B incomplete or partial design")
    if panel_b.get("timed_out") or panel_b.get("timeout_s") != LOCK["timeout_s"]:
        reasons.append("Panel B outside locked window")
    if reasons:
        return result
    u, f, r, t = (panel_b["arms"][name] for name in ARMS)
    if any(a["B_per_cpu_s"] is None for a in (u, f, r, t)):
        reasons.append("missing CPU accounting")
        return result

    def matches(a, b):
        return a["B"] >= b["B"] and a["B_per_cpu_s"] >= b["B_per_cpu_s"]

    result["drop_polishing_claim"] = matches(r, t)
    result["T_minus_R0"] = {
        "B": t["B"] - r["B"],
        "B_per_cpu_s": t["B_per_cpu_s"] - r["B_per_cpu_s"],
    }
    if f["B"] >= 20 and matches(f, r) and matches(f, t):
        return dict(result, decision="STOP", reasons=["F matches or beats both inverse arms"])
    tests = {
        "Panel A bars": panel_a["go"],
        "T n >= 100": t["n"] >= 100,
        "T W/n >= 0.15": t["n"] > 0 and 100 * t["W"] >= 15 * t["n"],
        "T B >= 20": t["B"] >= 20,
        "T B parents >= 8": t["B_parents"] >= 8,
        "T B mechanisms >= 2": t["B_mechanisms"] >= 2,
        "T B >= 2x U": t["B"] >= 2 * u["B"],
        "T B >= U + 10": t["B"] >= u["B"] + 10,
        "T B >= 1.25x F": 4 * t["B"] >= 5 * f["B"],
        "T B >= F + 5": t["B"] >= f["B"] + 5,
        "T B per CPU second > F": t["B_per_cpu_s"] > f["B_per_cpu_s"],
        "all parent omissions favor T": len(panel_b["lopo"]) == 25 and
        min(panel_b["lopo"].values()) > 0,
    }
    reasons.extend(name for name, ok in tests.items() if not ok)
    if not reasons:
        result["decision"] = "GO"
        if t["C"] >= 10 and t["C_parents"] >= 5:
            result["graph"] = "CHECK_ACTION_INTERSECTION"
    return result
