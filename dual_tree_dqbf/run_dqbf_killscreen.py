"""Staged Bloem development screen. Run as a module or directly as a script."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import resource
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "dual_tree_dqbf"

from .dqbf import PEDANT, audit_splits, guard_unsealed, parse_dqdimacs, solve_with_pedant
from .dual_tree import MAX_SNAPSHOTS, Snapshot, collect_dev_snapshots, run_arm, thaw_guard
from .evaluation import ARMS, FULL, NEG, POS, SHUFFLE, STATIC, audit_decisions, score
from .mining import mine_ramsey_donor_bank
from .obstructions import ObstructionPattern
from .offline import sibling_audit
from .runtime import bounded_call, write_json

DEFAULTS = dict(donor_time_s=30.0, max_sources=48, max_dev_formulas=17,
                max_decisions_per_formula=MAX_SNAPSHOTS, arm_cpu_s=60.0, arm_max_acquisitions=256,
                small_audit_cpu_s=60.0)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("1", "2", "3", "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    for name, default in DEFAULTS.items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    args = parser.parse_args(argv)
    if any(not math.isfinite(getattr(args, k)) or getattr(args, k) <= 0 for k in DEFAULTS):
        parser.error("limits must be finite and positive")
    if args.donor_time_s > 30 or args.arm_cpu_s > 60 or args.arm_max_acquisitions > 256 or args.small_audit_cpu_s > 60:
        parser.error("resource limits exceed the registered ceilings")
    if args.max_decisions_per_formula > MAX_SNAPSHOTS:
        parser.error("the frozen reservoir contains at most 32 decisions per formula")
    return args


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _implementation():
    files = sorted(Path(__file__).parent.glob("*.py"))
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [*files, PEDANT]
            if not p.name.startswith("test_")}


def _stage_record(out, stage, fingerprint, value):
    write_json(out / f"stage{stage}.json", {"fingerprint": fingerprint, "result": value,
                                           "checksum": _digest(value)})


def _load(out, stage, fingerprint):
    path = out / f"stage{stage}.json"
    if not path.exists():
        raise ValueError(f"run stage {stage} in this output directory first")
    record = json.loads(path.read_text())
    if record["fingerprint"] != fingerprint or _digest(record["result"]) != record["checksum"]:
        raise ValueError(f"stale or altered stage {stage} ledger, rerun its prerequisites")
    return record["result"]


def _snapshot_reservoir(record, max_decisions, deadline, *, checkpoint):
    inst = parse_dqdimacs(record["path"])
    if inst.payload_sha256 != record["payload_sha256"]:
        raise RuntimeError("development payload changed")
    result = {"anon_id": inst.anon_id, "snapshots": [], "offline_audits": [],
              "eligible": 0, "root_pedant_timeout": None}

    def save_snapshots(trace):
        result["snapshots"] = [s.to_dict() for s in trace]
        checkpoint(result)

    snapshots = collect_dev_snapshots(inst, max_decisions, checkpoint=save_snapshots)
    # Root hardness affects only the offline audit budget, after the trace is frozen.
    root = solve_with_pedant(inst, {}, timeout_s=min(10., max(0., deadline-time.monotonic())))
    capped = root["status"] == "TIMEOUT"
    limit, seconds = (4, 5.) if capped else (MAX_SNAPSHOTS, 10.)
    result.update(root_pedant=root, root_pedant_timeout=capped, audit_snapshot_limit=limit,
                  sibling_timeout_s=seconds)
    checkpoint(result)
    for parent, snap in enumerate(snapshots[:limit]):
        guard = thaw_guard(snap.P)
        branches = {str(b): sibling_audit(inst, {**guard, snap.pivot_cell: b},
                                          timeout_s=min(seconds, max(0., deadline-time.monotonic())))
                    for b in (0, 1)}
        eligible = any(branches[str(b)]["status"] == "SAT" and branches[str(b)]["verified"]
                       and branches[str(1-b)]["status"] == "UNSAT" for b in (0, 1))
        result["offline_audits"].append(dict(parent=parent, branches=branches, eligible=eligible))
        result["eligible"] += int(eligible)
        checkpoint(result)
    return result


def _snapshot_job(job):
    record, args, deadline = job
    remain = deadline - time.monotonic()
    value, usage = bounded_call(_snapshot_reservoir, (record, args.max_decisions_per_formula, deadline),
                                {}, remain, remain, checkpoints=True)
    result = value or {"anon_id": record["anon_id"], "snapshots": [], "offline_audits": [],
                       "eligible": 0, "root_pedant_timeout": None}
    return {**result, "usage": usage}


def _native(inst, guard, seconds):
    start = time.process_time()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    info = solve_with_pedant(inst, guard, timeout_s=seconds, with_policy=True)
    info["timeout_s"] = seconds
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    info["cpu_s"] = (time.process_time()-start + after.ru_utime-before.ru_utime
                     + after.ru_stime-before.ru_stime)
    return info


def _comparison(record, reservoir, bank, args, deadline):
    inst = parse_dqdimacs(record["path"])
    if inst.anon_id != reservoir["anon_id"] or inst.payload_sha256 != record["payload_sha256"]:
        raise RuntimeError("unmatched formula snapshots")
    snapshots = tuple(Snapshot.from_dict(s) for s in reservoir["snapshots"])
    anonymous = replace(inst.online_view(), anon_id="online")
    runs = {}
    for arm in ARMS:
        library = {"patterns": bank["patterns"] if arm in (FULL, STATIC, NEG, SHUFFLE) else [],
                   "positives": bank["positives"] if arm in (FULL, STATIC, POS, SHUFFLE) else []}
        value, usage = bounded_call(run_arm, (anonymous, snapshots, arm, library, args.arm_cpu_s,
                                              args.arm_max_acquisitions), {}, args.arm_cpu_s,
                                    deadline-time.monotonic(), checkpoints=True)
        if usage["status"] == "ERR" or value is None:
            raise RuntimeError(f"{arm} worker failed: {usage}")
        value["anon_id"] = inst.anon_id
        value["resource_usage"] = usage
        value["cpu_s"] = usage["cpu_s"]
        if usage["status"] == "TIMEOUT":
            value["stop"] = usage["cause"]
            active = value.get("active_branch")
            # A kill during atomic checkpoint publication can straddle a bit
            # switch. Keep that uncertain tail out of branch comparisons.
            if active is not None and not usage.get("checkpoint_interrupted"):
                exposure = value["parent_exposure"][str(active["parent"])]
                branch = exposure["bits"][str(active["bit"])]
                since_checkpoint = max(0., usage["cpu_s"] - value["worker_cpu_s"])
                exposure["cpu_s"] += since_checkpoint
                branch["cpu_s"] += since_checkpoint
                if usage["cause"] == "CPU_CAP":
                    branch["cap_hit"] = True
        runs[arm] = value
    native_whole = _native(inst, {}, min(deadline-time.monotonic(), args.arm_cpu_s))
    native_guards = []
    for index, snapshot in enumerate(snapshots):
        for b in (0, 1):
            guard = {**thaw_guard(snapshot.P), snapshot.pivot_cell: b}
            result = _native(inst, guard, min(deadline-time.monotonic(), args.arm_cpu_s))
            native_guards.append({"parent": index, "bit": b, **result})
    donor_ids = {ObstructionPattern.from_dict(p).pattern_id for p in bank["patterns"]}
    events, invalid = audit_decisions(inst, snapshots, reservoir["offline_audits"], runs,
                                      native_guards, donor_ids, args.small_audit_cpu_s)
    return {"anon_id": inst.anon_id, "runs": runs, "native_whole": native_whole,
            "native_guards": native_guards, "audited_decisions": events, "audit_invalid": invalid}


def _comparison_job(job):
    record, reservoir, bank, args, deadline = job
    remaining = deadline-time.monotonic()
    result, usage = bounded_call(_comparison, job, {}, remaining, remaining)
    return result or {"anon_id": record["anon_id"], "failure": usage}


def _map_jobs(worker, jobs):
    if not jobs:
        return []
    with ProcessPoolExecutor(max_workers=min(len(jobs), len(os.sched_getaffinity(0)), 24),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(worker, jobs))


def _matches_registered_split(split, frozen):
    return (len(split["source"]) == frozen["n_source"] == 48
            and len(split["dev"]) == len(frozen["dev"]) == frozen["n_dev"] == 17
            and frozen["source_payloads"] == [r["payload_sha256"] for r in split["source"]]
            and frozen["dev_aliases"] == split["dev_aliases"]
            and all(all(record[k] == value for k, value in expected.items())
                    for expected, record in zip(frozen["dev"], split["dev"])))


def execute(args):
    started = time.monotonic()
    guard_unsealed(args.output_dir)
    out = args.output_dir.resolve()
    guard_unsealed(out)
    package = Path(__file__).resolve().parent
    if out == package:
        raise ValueError("choose a separate output directory to preserve the registered split pin")
    if out.is_relative_to(package.parent) and not out.is_relative_to(package):
        raise ValueError("in-repository outputs must be under dual_tree_dqbf")
    out.mkdir(parents=True, exist_ok=True)
    split = audit_splits(out)
    frozen = json.loads((package / "split_audit.json").read_text())
    split_matches = _matches_registered_split(split, frozen)
    source = split["source"][:args.max_sources]
    dev = split["dev"][:args.max_dev_formulas]
    params = {k: getattr(args, k) for k in DEFAULTS}
    pin = {"settings": params, "implementation": _implementation(),
           "source": [s["payload_sha256"] for s in source],
           "dev": [s["payload_sha256"] for s in dev]}
    fingerprint = _digest(pin)
    write_json(out / "run_manifest.json", pin)
    formal = (split_matches and params == DEFAULTS and len(source) == 48 and len(dev) == 17)
    summary = {"passed": False, "mechanism_passed": False, "end_to_end_launch_eligible": False,
               "end_to_end_eligible": False, "native_coverage_in_window": False,
               "formal_gate_eligible": False,
               "native_solvers_benchmarked": ["pedant"], "native_solvers_unavailable": ["p3"],
               "sealed_firewall_mode": split["sealed_firewall_mode"],
               "full_configuration": formal, "split_pin_matches": split_matches,
               "stage1_passed": False, "stage2_passed": False,
               "selected_sources": len(source), "selected_dev": len(dev), "stages_run": [],
               "dev_processed": 0, "matched_formula_arms": 0, "strict_receipts": 0}
    def finish(stop):
        summary.update(stop=stop, wall_s=time.monotonic()-started)
        write_json(out / "summary.json", summary)
        return summary
    if args.stage in ("1", "all"):
        bank = mine_ramsey_donor_bank(source, args.donor_time_s, out, wall_deadline=started+3600)
        _stage_record(out, 1, fingerprint, bank)
        summary["stages_run"].append(1)
    else:
        bank = _load(out, 1, fingerprint)
    summary.update(stage1_passed=bank["stage1_passed"], mining_cpu_s=bank["mining_cpu_s"],
                   source_certificates=sum(len(r["certificates"]) for r in bank["per_source"]),
                   qualified_sources=len(bank["qualified_sources"]), donor_patterns=len(bank["patterns"]),
                   positive_fragments=len(bank["positives"]))
    if not bank["stage1_passed"] or args.stage == "1":
        return finish("STAGE1_GATE_FAILED" if not bank["stage1_passed"] else "STAGE1_COMPLETE")
    if args.stage in ("2", "all"):
        deadline = time.monotonic()+3600
        reservoirs = _map_jobs(_snapshot_job, [(d, args, deadline) for d in dev])
        _stage_record(out, 2, fingerprint, reservoirs)
        summary["stages_run"].append(2)
    else:
        reservoirs = _load(out, 2, fingerprint)
    n = sum(r["eligible"] for r in reservoirs)
    k = sum(r["eligible"] > 0 for r in reservoirs)
    stage2 = n >= 8 and k >= 4
    summary.update(stage2_passed=stage2, dev_processed=len(reservoirs), eligible_parents=n,
                   eligible_formulas=k, live_decisions=sum(len(r["snapshots"]) for r in reservoirs))
    if any(r["usage"]["status"] == "ERR" for r in reservoirs):
        return finish("INCOMPLETE_STAGE2")
    if not stage2 or args.stage == "2":
        return finish("STAGE2_GATE_FAILED" if not stage2 else "STAGE2_COMPLETE")
    deadline = min(started+4*3600, time.monotonic()+7200)
    library = {key: bank[key] for key in ("patterns", "positives")}
    formulas = _map_jobs(_comparison_job, [(d, r, library, args, deadline) for d, r in zip(dev,reservoirs)])
    _stage_record(out, 3, fingerprint, formulas)
    summary["stages_run"].append(3)
    failed = [f for f in formulas if "failure" in f]
    summary["matched_formula_arms"] = (len(formulas)-len(failed))*len(ARMS)
    if failed:
        summary["incomplete_formulas"] = [f["anon_id"] for f in failed]
        return finish("INCOMPLETE_STAGE3")
    formal &= all(r["resource_usage"]["status"] != "ERR" for r in bank["per_source"])
    formal &= all(r["usage"]["status"] == "OK" for r in reservoirs)
    formal &= all(r["resource_usage"].get("cause") != "WALL_CAP"
                  for f in formulas for r in f["runs"].values())
    formal &= all(g["status"] != "ERR" for f in formulas for g in [f["native_whole"], *f["native_guards"]])
    metrics = score(formulas, bank, formal, args.arm_cpu_s, True, stage2)
    summary.update(metrics, strict_receipts=metrics["arms"][FULL]["strict"])
    return finish("STAGE3_COMPLETE")


def main(argv=None):
    summary = execute(parse_args(argv))
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
