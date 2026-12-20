"""Run the locked Phase 1 IDM studies and emit new, read-only DEV receipts."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import os
from pathlib import Path
import platform
from time import monotonic

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import scipy
import shapely

from .. import allowlist, panel_b, verifier
from ..runner import PACKAGE, RECEIPTS, TESTS, _seal, encode
from . import alt_sim, fibers, history_twins, policies_v3, reaudit_gate0, search_compare, search_stats

MODES = ("reaudit", "canary", "phase1d", "phase1c")


def _code():
    paths = list(PACKAGE.rglob("*.py")) + list(TESTS.glob("*.py"))
    return {str(p.relative_to(PACKAGE.parents[1])): sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


def _allocation(blocks, mode):
    if mode == "canary":
        # First slot of each mechanism in each of the first four parents.
        parents = list(dict.fromkeys(b.parent for b in blocks))[:4]
        sample = fibers.select_blocks([b for b in blocks if b.parent in parents], 1)
        return sample, sample
    if mode == "reaudit":
        return blocks, []
    return blocks, fibers.select_blocks(blocks)


def _lock(args, blocks, targets, queries, code):
    return dict(
        protocol="Phase 1 IDM DEV v3", mode=args.mode, workers=args.workers,
        source=code, input=allowlist.manifest(), manifest_sha256=allowlist.MANIFEST_SHA256,
        gate0=reaudit_gate0.DIGESTS, allocation=[b.lock() for b in blocks],
        terminal_requests=[dict(token=b.token, query=z) for b, z in zip(targets, queries)],
        machine=dict(python=platform.python_version(), numpy=np.__version__,
                     scipy=scipy.__version__, shapely=shapely.__version__, host=platform.node(),
                     platform=platform.platform(), affinity=sorted(os.sched_getaffinity(0)),
                     physical_cpus=panel_b.physical_cpus()[0], threads_per_worker=1),
        checker=dict(tolerances=verifier.TOLERANCES, fields=sorted(verifier.EVENT_FIELDS),
                     bracket="width <= 500 us, separated lo, intersecting hi, first hit only"),
        policies=policies_v3.LOCK, E3=alt_sim.LOCK, fibers=fibers.LOCK,
        study=history_twins.LOCK, search=search_compare.LOCK, inference=search_stats.LOCK,
        canary="first slot per mechanism on four parents, E3 on every sampled target",
    )


def _stage(pool, times, name, function, *args):
    start = monotonic()
    rows = list(pool.map(function, *args, chunksize=1))
    times[name] = monotonic()-start
    return rows


def _experiments(pool, mode, blocks, targets, queries, times):
    result = {}
    canary = mode == "canary"
    if mode in ("canary", "phase1d"):
        rows = _stage(pool, times, "histories", history_twins.study_target,
                      targets, queries, [canary]*len(targets))
        result["phase1d"] = dict(records=rows, summary=history_twins.summarize(rows))
    if mode in ("canary", "phase1c"):
        address = _stage(pool, times, "address", search_compare.address_block, targets, queries)
        counts = Counter()
        indices = []
        for b in blocks:
            indices.append(counts[b.stratum])
            counts[b.stratum] += 1
        discovery = _stage(pool, times, "discovery", search_compare.discover_block, blocks, indices)
        a, d = ([r for group in groups for r in group] for groups in (address, discovery))
        if (len(a) != 3*len(targets) or len(d) != 21*len(blocks)
                or any(r["attempts"][0]["query"] != z for group, z in zip(address, queries)
                       for r in group)):
            raise ValueError("incomplete or unpaired study")
        result["phase1c"] = dict(address_records=a, discovery_records=d,
                                 invalid_witnesses=sum(r["invalid"] for r in a+d),
                                 summary=search_stats.summarize(a, d))
    return result


def _projection(report):
    """Ideal 24-core CPU scaling. E3 cost extrapolated only for discordant targets."""
    d = report["phase1d"]["records"]
    c = report["phase1c"]
    a = c["address_records"]
    b = c["discovery_records"]
    primary = sum(r["v3_cpu_s"] for r in d)
    alternate = sum(r["E3_cpu_s"] for r in d if r["v3"]["discordant"])
    return dict(phase1d_s=400*(primary+alternate)/len(d)/24,
                phase1d_all_E3_s=400*sum(r["v3_cpu_s"]+r["E3_cpu_s"] for r in d)/len(d)/24,
                phase1c_s=(400*3*sum(r["cpu_s"] for r in a)/len(a)
                           + 500*21*sum(r["cpu_s"] for r in b)/len(b))/24,
                assumption="24 fully utilized cores at measured CPU cost, excludes setup, "
                           "aggregation, IPC, load imbalance and receipt serialization")


def _markdown(report, hashes):
    lines = ["# Phase 1 IDM development run", "", f"Mode `{report['mode']}`", ""]
    if "reaudit" in report:
        for key, audit in report["reaudit"].items():
            lines.append(f"- {key} passed {audit['passed']}/{audit['total']} "
                         f"with {audit['failed']} failures.")
        if any(a["failed"] for a in report["reaudit"].values()):
            lines.append("Exact reset and control equality is platform sensitive. "
                         "Compare against the pinned NumPy 1.23 environment.")
    if "phase1d" in report:
        s = report["phase1d"]["summary"]
        lines += [f"## Gate 1D {s['gate']['decision']}", "",
                  f"{s['histories']} histories across {s['targets']} targets. "
                  f"{s['two']} targets had at least two and {s['four']} had at least four. "
                  f"{s['parents']} parents contributed multi-history targets.",
                  f"{s['invalid_witnesses']} invalid witnesses, {s['prefix_violations']} "
                  f"prefix violations, {s['execution_mismatches']} execution mismatches.",
                  f"E3 checked {s['E3_targets']} targets. "
                  f"Unmet bars include {', '.join(s['gate']['failed']) or 'none'}.", "",
                  "| Measure | Count | Denominator | Rate | Parent 95% CI |",
                  "|---|---:|---:|---:|---|"]
        for key in (*history_twins.OUTCOMES, "safe_empty", "safe_conflict", "safe_higher_order",
                    "W_collision_identical_prefix", "W_collision_distinguishable",
                    "E3_W_collision", "E3_W_task", "E3_any"):
            metric = s["metrics"][key]
            value = "n/a" if metric["rate"] is None else f"{metric['rate']:.2%}"
            ci = "n/a" if not metric["ci95"] else " to ".join(f"{x:.2%}" for x in metric["ci95"])
            lines.append(f"| {key} | {metric['numerator']:g} | {metric['denominator']} | {value} | {ci} |")
    if "phase1c" in report:
        c = report["phase1c"]
        lines += ["", "## Addressability", "", f"Invalid witnesses across both experiments "
                  f"totaled {c['invalid_witnesses']}.", ""]
        for arm, r in c["summary"]["addressability"].items():
            cost = r["cpu_per_verified_ms"]
            cost = "n/a" if cost is None else f"{cost:.3f} ms"
            lines.append(f"- {arm} recovered {r['n']}/{r['requests']}, {cost} per verified request.")
        lines += ["", "## Discovery at 5% displacement", "",
                  "| Order | Arm | Verified | W collision | B collision | W task | B task | CPU s |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for schedule, panel in c["summary"]["discovery"].items():
            for arm, r in panel["all"].items():
                lines.append(f"| {schedule} | {arm} | {r['n']} | {r['W_collision']} | "
                             f"{r['B_collision']} | {r['W_task']} | {r['B_task']} | {r['cpu_s']:.2f} |")
        lines += ["", "The report includes the panel excluding straight merges, response groups, "
                  "all probe scales and paired parent comparisons with Holm adjustment."]
    if "projection_24_core" in report:
        p = report["projection_24_core"]
        lines += ["", f"Projected worker time on 24 cores is {p['phase1d_s']:.1f} s for Phase 1D "
                  f"and {p['phase1c_s']:.1f} s for Phase 1C-IDM.", p["assumption"] + "."]
    lines += ["", "## SHA-256", ""] + [f"- `{value}`  {key}" for key, value in hashes.items()]
    return "\n".join(lines) + "\n"


def _finish(directory, report, lock_hash):
    hashes = {"lock.json": lock_hash}
    hashes["report.json"] = _seal(directory/"report.json", encode(report).encode())
    text = _markdown(report, hashes)
    hashes["receipt.md"] = _seal(directory/"receipt.md", text.encode())
    _seal(directory/"SHA256SUMS", "".join(f"{v}  {k}\n" for k, v in hashes.items()).encode())
    directory.chmod(0o555)
    print(text)
    print("Receipt", directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--gate0", "--receipt", type=Path, default=reaudit_gate0.RECEIPT,
                        help="directory of the pinned Gate 0 receipt")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if TESTS.is_symlink() or RECEIPTS.is_symlink():
        raise ValueError("redirected receipt directory")
    start = monotonic()
    code = _code()
    times = {}
    report = dict(mode=args.mode, wall_s=times)
    with panel_b._one_thread():
        blocks, targets = _allocation(reaudit_gate0.frozen_blocks(args.gate0), args.mode)
        directory = RECEIPTS / datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%S.%fZ-phase1-" + args.mode)
        directory.mkdir(parents=True, exist_ok=False)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            queries = _stage(pool, times, "plant", fibers.terminal_target, targets)
            lock = _lock(args, blocks, targets, queries, code)
            lock_hash = _seal(directory/"lock.json", encode(lock).encode())
            report["lock_sha256"] = lock_hash
            times["setup"] = monotonic()-start
            if args.mode == "reaudit":
                report["reaudit"] = reaudit_gate0.reaudit(args.gate0, blocks)
            else:
                report.update(_experiments(pool, args.mode, blocks, targets, queries, times))
                if args.mode == "canary":
                    report["projection_24_core"] = _projection(report)
    if _code() != code:
        raise RuntimeError("implementation changed during run, receipt withheld")
    times["before_receipt"] = monotonic()-start
    _finish(directory, report, lock_hash)
    return report


if __name__ == "__main__":
    main()

