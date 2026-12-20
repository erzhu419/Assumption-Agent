"""Entry point for locked runs and explicitly partial smoke tests."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from time import monotonic, process_time

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
if __name__ == "__main__":
    os.environ.update({key:"1" for key in THREADS})

import numpy as np
import scipy
import shapely

from . import allowlist, panel_a, panel_b, policies, scenarios, solvers, verifier
from .blocks import build_blocks, InsufficientGeometry

PACKAGE = Path(__file__).resolve().parent
TESTS = PACKAGE.parents[1] / "tests_tm"
RECEIPTS = TESTS / "receipts"


def _default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


def encode(obj):
    return json.dumps(obj, default=_default, sort_keys=True, allow_nan=False, separators=(",",":"))


def _seal(path, contents):
    with path.open("xb") as stream:
        stream.write(contents)
        stream.flush()
        os.fsync(stream.fileno())
    path.chmod(0o444)
    return hashlib.sha256(contents).hexdigest()


def _code():
    return {str(p.relative_to(PACKAGE.parents[1])):hashlib.sha256(p.read_bytes()).hexdigest()
            for root in (PACKAGE,TESTS) for p in sorted(root.glob("*.py"))}


def _lock(args, blocks):
    cpus, known = panel_b.physical_cpus()
    return dict(
        protocol="Gate 0-TM v1.0 DEV engineering screen", mode=args.mode,
        input=allowlist.manifest(), manifest_sha256=allowlist.MANIFEST_SHA256,
        permissions="coordinate-only route and drivable geometry, sealed discovery pack",
        code=_code(), allocation=[b.lock() for b in blocks],
        machine=dict(host=platform.node(), platform=platform.platform(), python=sys.version,
                     numpy=np.__version__, scipy=scipy.__version__, shapely=shapely.__version__,
                     affinity=sorted(os.sched_getaffinity(0)),physical_cores=len(cpus) if known else None,
                     threads={key:os.environ.get(key) for key in THREADS},
                     cache="fresh in-process indexes, OS file cache uncontrolled"),
        schedule_s=dict(setup=180,panel_a=420,panel_b=900,report=300),
        workers_per_arm=args.workers_per_arm, per_stratum=args.positives,
        block_count=len(blocks), fixed_arm_core_s=900*args.workers_per_arm,
        terminal_design=dict(draws=8, time_strata="(5*draw mod 8 + U)/8",
                             speed_strata="w=((3*draw+2) mod 8 + U)/8 within box for crossings",
                             merge_features=["front","side","front","side","front","side","rear","side"],
                             merge="side speed >=5, front closing .9+w*min(2,cruise-lo-.9), "
                                   "rear faster by 1+w m/s, side duration min(3.6,36/v) s",
                             crossing="front time solved on route, side .55..3.05 m ahead of rear axle",
                             branch="donor token", family="committed-v1"),
        reporting=dict(version="runner.py", claims="stress discovery only, no population inference",
                       thresholds="protocol section 3, no extensions or fastest subsets",
                       cost="process CPU, generation cap includes verification, refined audit separate",
                       compilation="none", training="none", setup="in-process, cold indexes"),
        models=dict(units="m, s, rad, local mapped XY, rear axle, left normal positive",
                    bodies=[asdict(b) for b in (scenarios.EGO,scenarios.CAR,scenarios.WALKER)],
                    reference="cruise feedforward, quintic Frenet merges, curved onset max(2, t_merge)",
                    nominal="pre-search open-loop geometry and kinematics, frozen operating_point",
                    occluder="crossing frame, 3.5 m long, inner edge 1.7 m, outer at max start offset",
                    pedestrian="1.5 m wide crosswalk incl staging and runout, cue rounded up to tick",
                    cross_street="mapped 18 x 2.1 m core, crossing vehicle only uses a lawful "
                                 "3 m wide perpendicular corridor to +/-100 m for staging and "
                                 "runout at constant acceleration with stop dwell",
                    road="make_valid polygonal union, no map buffer, exact swept footprint",
                    dynamics=dict(v=[0,16],a=[-6,3.5],jerk=12,k=.22,dk=.5,mu_g=8,
                                  pedestrian_v=[0,4.5],pedestrian_a=[-4,4]),
                    timing=dict(dt_ctrl=.1,dt_sim=.05,fork=2.,hit=[2.3,5.5],end=8.,tail=10.),
                    branches="single mapped centerline per token, crossing perpendicular",
                    follower="alternating slots within each parent and stratum",
                    parameters=scenarios.NAMES, controllers=policies.LOCK),
        checker=dict(name="independent Gauss quadrature plus swept GEOS polygon verification",
                     tolerances=verifier.TOLERANCES,nu_min=.25,bracket=.0001,
                     query_bracket=verifier.QUERY_TOL,window_refinement=verifier.WINDOW_TOL,
                     tau_refinement_s=verifier.WINDOW_TOL, corner_refinement_s=verifier.CORNER_TOL_S,
                     axis_screen_m=verifier.AXIS_SCREEN_M, axis_tie_m=verifier.AXIS_TIE_M,
                     normal_angle_rad=verifier.NORMAL_ANGLE, normal_unit_tol=verifier.NORMAL_UNIT_TOL,
                     audit_normal_tol=verifier.AUDIT_NORMAL_TOL,
                     audit_closing_m_per_s=verifier.AUDIT_CLOSING_TOL,
                     inequality_eps=1e-9),
        solvers=solvers.LOCK,panel_a=panel_a.LOCK,panel_b=panel_b.LOCK)


def _summary(report):
    out = {"decision":report["decision"],"costs":report["costs"]}
    if report.get("panel_a"):
        a = report["panel_a"]
        out["panel_a"] = {k:a[k] for k in ("go","complete","invalid_emits","false_proved_empty","timeouts")}
        out["panel_a"]["strata"] = {name:{k:v for k,v in row.items() if k != "ledger"}
                                      for name,row in a["strata"].items()}
    if report.get("adversarial"):
        ad = report["adversarial"]
        out["adversarial"] = {"passed":ad["passed"],"counts":ad["counts"]}
    if report.get("panel_b"):
        b = report["panel_b"]
        keys = ("n","W","B","C","blocks","errors","probe_count","feasible_probes",
                "actual_cpu_s","nominal_count","simulator_calls","attempts","unsupported_prefix",
                "by_mechanism")
        out["panel_b"] = dict(complete=b["complete"],wall_s=b["wall_s"],
                              arms={arm:{k:r[k] for k in keys} for arm,r in b["arms"].items()})
        out["panel_b"]["projected_500_64core_s"] = (
            max(r["actual_cpu_s"] for r in b["arms"].values())*500/(16*b["blocks"]))
    return out


def _markdown(summary, hashes):
    decision = summary["decision"]
    lines = ["# Gate 0-TM engineering screen", "", "## "+decision["decision"], "",
             *["- "+reason for reason in decision["reasons"]], "",
             "Graph program " + decision["graph"], "",
             "Results apply to the frozen IDM stress design only.", ""]
    if "panel_a" in summary:
        a = summary["panel_a"]
        lines += ["## Blind recovery", "",
                  "| Stratum | Verified | Attempts | Mean ms | p95 ms | Max ms |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name,r in a["strata"].items():
            t = r["timing"]
            lines.append(f"| {name} | {r['verified']} | {r['attempted']} | {t['mean_ms']} "
                         f"| {t['p95_ms']} | {t['max_ms']} |")
        lines += ["", f"Invalid emits {a['invalid_emits']}. False emptiness proofs {a['false_proved_empty']}."]
    if "panel_b" in summary:
        lines += ["", "## Paired outcomes", "",
                  "| Arm | Blocks | n | W | B | C | CPU s |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for arm,r in summary["panel_b"]["arms"].items():
            lines.append(f"| {arm} | {r['blocks']} | {r['n']} | {r['W']} | {r['B']} | {r['C']} "
                         f"| {r['actual_cpu_s']:.4f} |")
        lines += ["", "Nominal safe requires joint A success across all three regimes.", "",
                  "| Arm | Mechanism | n | W | B | C | Unsupported prefix | Nominal safe |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for arm, r in summary["panel_b"]["arms"].items():
            for name, m in r["by_mechanism"].items():
                lines.append(f"| {arm} | {name} | {m['n']} | {m['W']} | {m['B']} | {m['C']} "
                             f"| {m['unsupported_prefix']} | {m['nominal_safe']}/{m['blocks']} |")
        estimate = summary["panel_b"]["projected_500_64core_s"]
        lines += ["", f"Projected 500-block worker time on 64 cores is {estimate:.3f} s.",
                  "This scales the slowest arm to 16 workers and excludes setup and reporting."]
    lines += ["","## SHA-256",""] + [f"- `{v}`  {k}" for k,v in hashes.items()]
    return "\n".join(lines)+"\n"


def _hold(decision, reason):
    """Only integrity failures take precedence over an incomplete comparison."""
    if decision.get("integrity_failure"):
        return
    if decision["decision"] != "HOLD":
        decision.clear()
        decision.update(decision="HOLD", graph="HOLD", reasons=[], drop_polishing_claim=False)
    decision["reasons"].append(reason)


def _finalize(directory, report, lock_hashes, start, reporting):
    """Stage the complete receipt before publishing a time-dependent decision."""
    decision = report["decision"]
    costs = report["costs"]

    def overdue():
        now = monotonic()
        return now - start >= 1800 or now - reporting + costs.get("summary_wall_s", 0.) >= 300

    late = overdue()
    while True:
        if late:
            _hold(decision, "report deadline missed")
        with TemporaryDirectory(dir=directory) as tmp:
            pending = Path(tmp)
            hashes = lock_hashes.copy()
            hashes["report.json"] = _seal(pending/"report.json", encode(report).encode())
            summary = _summary(report)
            hashes["receipt.md"] = _seal(pending/"receipt.md", _markdown(summary, hashes).encode())
            sums = "".join(f"{v}  {k}\n" for k, v in hashes.items())
            _seal(pending/"SHA256SUMS", sums.encode())
            output = encode(summary)
            if overdue() and not late and not decision.get("integrity_failure"):
                # Rebuild all three files so a late GO cannot escape or leave stale hashes.
                late = True
                continue
            for name in ("report.json", "receipt.md", "SHA256SUMS"):
                os.link(pending/name, directory/name)
            return output


def _run(args, directory):
    from . import adversarial

    start, cpu = monotonic(),process_time()
    hashes, costs = {}, {}
    report = dict(mode=args.mode,costs=costs)
    a,b = {},{}
    try:
        blocks = [] if args.mode == "panel_a" else build_blocks(args.parents,args.slots)
        lock = _lock(args,blocks)
        hashes["lock.json"] = _seal(directory/"lock.json", encode(lock).encode())
        costs.update(index_lock_wall_s=monotonic()-start,index_lock_cpu_s=process_time()-cpu)
        smoke = blocks[:1] or [panel_a.fixture(0,0)]
        t = process_time()
        report["warmup"] = {}
        for arm in panel_b.ARMS:
            warm = solvers.search(smoke[0],arm)
            report["warmup"][arm] = {k:warm[k] for k in ("calls","cpu_s","attempts")}
        costs["warmup_cpu_s"] = process_time()-t
        t = process_time()
        report["adversarial"] = ad = adversarial.run()
        costs.update(adversarial_cpu_s=process_time()-t, setup_wall_s=monotonic()-start)
        if not ad["passed"]:
            a = {"integrity_violations":ad["integrity_violations"], "adversarial":ad}
        elif costs["setup_wall_s"] <= 180:
            if args.mode != "panel_b":
                report["panel_a"] = a = panel_a.run(args.positives,ad)
                costs.update(panel_a_wall_s=a["wall_s"],
                             fixture_cpu_s=sum(x["fixture_cpu_s"] for x in a["strata"].values()),
                             audit_cpu_s=sum(x["audit_cpu_s"] for x in a["strata"].values()))
            if args.mode != "panel_a" and not (a.get("integrity_violations") or
                    a.get("invalid_emits") or a.get("false_proved_empty")):
                if args.mode != "full" or a["complete"]:
                    report["panel_b"] = b = panel_b.run(blocks,args.workers_per_arm)
                    costs.update(panel_b_wall_s=b["wall_s"],summary_wall_s=b["summary_wall_s"])
        decision = panel_b.decision(a,b)
        if args.mode != "full":
            _hold(decision, "combined comparison requires --mode full")
        if costs["setup_wall_s"] > 180:
            decision["reasons"].append("setup deadline missed")
        if lock["code"] != _code():
            decision.update(decision="STOP",graph="HOLD",integrity_failure=True)
            decision["reasons"].append("implementation changed during run")
        if args.mode == "panel_a" and a.get("go") and decision["decision"] == "HOLD":
            decision["reasons"] = ["Panel A passed, paired comparison pending"]
    except (InsufficientGeometry,allowlist.FirewallError,ValueError,RuntimeError,
            ArithmeticError, OSError) as exc:
        violation = isinstance(exc,allowlist.FirewallError)
        decision = dict(decision="STOP" if violation else "HOLD",integrity_failure=violation,
                        reasons=[str(exc)],graph="HOLD")
    if report.get("panel_b"):
        arms = report["panel_b"]["arms"]
        costs.update(warmed_worker_cpu_s=sum(r["actual_cpu_s"] for r in arms.values()),
                     paired_audit_cpu_s=sum(r["audit_cpu_s"] for r in arms.values()))
        costs["cold_cpu_per_arm_block_s"] = (process_time()-cpu+costs["warmed_worker_cpu_s"])/(
            len(blocks)*len(arms))
    report["decision"] = decision
    costs.update(elapsed_before_receipt_s=monotonic()-start,coordinator_cpu_s=process_time()-cpu)
    output = _finalize(directory, report, hashes, start, monotonic())
    directory.chmod(0o555)
    print(output)
    print("Receipt",directory)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",required=True,choices=["canary","panel_a","panel_b","full"])
    parser.add_argument("--workers-per-arm",type=int)
    parser.add_argument("--parents",type=int,choices=range(1,26))
    parser.add_argument("--positives",type=int,choices=range(1,501),metavar="1..500")
    args = parser.parse_args(argv)
    if args.mode=="full" and (args.parents or args.positives):
        parser.error("full locks 25 parents and 500 planted positives per stratum")
    if args.mode == "panel_a" and args.parents is not None:
        parser.error("parents applies to Panel B")
    if args.mode == "panel_b" and args.positives is not None:
        parser.error("positives applies to Panel A")
    args.slots = 1 if args.mode=="canary" and args.parents is None else 5
    args.parents = args.parents or (1 if args.mode=="canary" else 25)
    args.positives = args.positives or (4 if args.mode=="canary" else 500)
    if args.workers_per_arm is None:
        args.workers_per_arm = 16 if args.mode in ("full","panel_b") and args.parents==25 else 1
    if args.workers_per_arm < 1:
        parser.error("positive worker count required")
    if RECEIPTS.is_symlink() or TESTS.is_symlink():
        raise ValueError("redirected receipt directory")
    destination = RECEIPTS/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ-")+args.mode)
    destination.mkdir(parents=True,exist_ok=False)
    with panel_b._one_thread():
        return _run(args,destination)


if __name__ == "__main__":
    main()

