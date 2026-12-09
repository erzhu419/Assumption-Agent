"""Run a matched development screen and write its aggregate and replay records."""

import argparse
from collections import Counter
import math
from pathlib import Path
import sys
from time import perf_counter, process_time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dual_tree_jsp.dual_tree_jsp import evaluate_instance, load_or_mine_bank, write_json
from dual_tree_jsp.instances import DEV, DEV_SANITY, PACKAGE, audit_splits, guard_name, load_instance
from dual_tree_jsp.policies import POLICY_NAMES


def _completed_at_best_deadline(row, requested_blocks):
    blocks = row["blocks"]
    if len({b["block_id"] for b in blocks}) != len(blocks):
        raise ValueError("duplicate relaxed block")
    if any(not b.get("critical_block") for b in blocks):
        return False
    if len({tuple(b["critical_block"]) for b in blocks}) != len(blocks):
        raise ValueError("duplicate critical block")

    extraction = row["extraction"]
    best = extraction.get("best_incumbent_makespan")
    trace = extraction.get("incumbent_trace_summary")
    return (row.get("evaluation_complete") is True
            and extraction.get("extraction_complete") is True
            and extraction.get("requested_blocks_per_instance") == requested_blocks
            and len(blocks) == extraction.get("distinct_critical_blocks_accepted")
            == extraction.get("surviving_distinct_blocks") <= requested_blocks
            and type(best) is int and best > 0
            and isinstance(trace, (list, tuple)) and len(trace) == 3
            and all(type(n) is int for n in trace) and trace[0] >= best == trace[1] and trace[2] > 0
            and all(b["deadline"] == best - 1 and b.get("best_incumbent_makespan") == best
                    and b.get("incumbent_trace_summary") == trace for b in blocks))


def _record_donor_lead(block):
    donor, _, generic = POLICY_NAMES
    arms = block["policies"]
    d, g = arms[donor], arms[generic]
    matched = d["hit"] and d["source_matched"]
    block["donor_before_target_only"] = bool(
        matched and (not g["hit"] or d["hit_check"] < g["hit_check"]))
    block["first_target_only_refutation_check"] = min(
        (c for c in (g["first_shaving_check"], g["hit_check"]) if c is not None),
        default=None)
    controls = [arms[p]["first_shaving_check"] for p in POLICY_NAMES]
    controls.append(g["hit_check"])
    block["donor_before_shaving_and_target_only"] = bool(
        matched and all(d["hit_check"] < c for c in controls if c is not None))


def summarize(rows, requested_blocks, max_checks, mining_cpu_s):
    donor, random_arm, generic = POLICY_NAMES
    totals = {p: dict(hits=0, raw_hits=0, checks=0, policy_only_cpu_s=0., depth_distribution=Counter(),
                      per_instance={}) for p in POLICY_NAMES}
    donor_instances = set()
    before_generic = invalid = closed_by_classical = 0
    extraction_cpu = 0.
    complete = True
    cap_ok = type(max_checks) is int and 0 < max_checks <= 256
    for row in rows:
        name = row["name"]
        guard_name(name)
        if name not in DEV:
            # Diagnostic rows remain available in blocks.json.
            continue
        for p in POLICY_NAMES:
            totals[p]["per_instance"][name] = 0
        complete &= _completed_at_best_deadline(row, requested_blocks)
        extraction_cpu += row["extraction"]["cpu_s"]
        closed_by_classical += row["extraction"]["closed_by_classical"]
        for block in row["blocks"]:
            _record_donor_lead(block)
            before_generic += block["donor_before_target_only"]
            arms = block["policies"]
            for p in POLICY_NAMES:
                outcome = arms[p]
                t = totals[p]
                invalid += outcome["invalid_bounds"]
                cap_ok &= (type(outcome["checks"]) is int
                           and 0 < block["common_checks"] <= outcome["checks"] <= max_checks)
                t["checks"] += outcome["checks"]
                # run_policy's ledger includes preparation already measured by extraction.
                t["policy_only_cpu_s"] += outcome["cpu_s"] - outcome["initial_cpu_s"]
                t["raw_hits"] += int(outcome["hit"])
                if outcome["hit"] and (p != donor or block["donor_before_shaving_and_target_only"]):
                    t["hits"] += 1
                    t["per_instance"][name] += 1
                    t["depth_distribution"][outcome["depth"]] += 1
                    if p == donor:
                        donor_instances.add(name)
    for t in totals.values():
        policy_cpu = t["policy_only_cpu_s"]
        total_cpu = policy_cpu + extraction_cpu
        t["policy_only_hits_per_cpu_s"] = t["hits"] / policy_cpu if policy_cpu else 0.
        t["total_including_extraction_cpu_s"] = t["cpu_s"] = total_cpu
        total_rate = t["hits"] / total_cpu if total_cpu else 0.
        t["total_including_extraction_hits_per_cpu_s"] = t["hits_per_cpu_s"] = total_rate
        t["hits_per_100_checks"] = 100 * t["hits"] / t["checks"] if t["checks"] else 0.
    eligible = (len(rows) == len(DEV) and {r["name"] for r in rows} == set(DEV)
                and requested_blocks == 16 and complete
                and cap_ok and invalid == 0)
    useful_hits = totals[donor]["hits"]
    useful_rate = totals[donor]["hits_per_cpu_s"]
    best = max(totals[p]["hits_per_cpu_s"] for p in (generic, random_arm))
    passed = (eligible and useful_hits >= 8 and len(donor_instances) >= 4
              and useful_rate >= 2.0 * best and invalid == 0)
    return dict(formal_gate_eligible=eligible, passed=passed, donor_raw_hits=totals[donor]["raw_hits"],
                donor_useful_hits=useful_hits, donor_useful_instances=len(donor_instances),
                useful_hits_per_cpu_s=useful_rate, donor_distinct_hits=useful_hits,
                donor_distinct_instances=len(donor_instances), invalid_bounds=invalid,
                budget_respected=bool(cap_ok), best_control_hits_per_cpu_s=best, policies=totals,
                formal_rate_basis="total_including_extraction_hits_per_cpu_s",
                shared_extraction_cpu_s=extraction_cpu, closed_by_classical_total=closed_by_classical,
                donor_before_target_only_blocks=before_generic,
                any_donor_before_target_only=bool(before_generic),
                donor_before_shaving_and_target_only_blocks=useful_hits,
                any_donor_before_shaving_and_target_only=bool(useful_hits),
                native_comparator="Root classical propagation and the first completed one-pivot "
                                  "shaving refutation on any charged policy trace.",
                cold_donor_mining_cpu_s=mining_cpu_s)


def _instances(names):
    result = []
    for arg in names:
        for name in arg.lower().split(","):
            if name == "dmu05..dmu12":
                result.extend(DEV)
                continue
            guard_name(name)
            if name not in DEV + DEV_SANITY:
                raise ValueError("runner expects a DMU development or ABZ diagnostic instance")
            result.append(name)
    if len(set(result)) != len(result):
        raise ValueError("duplicate development instance")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor-bank-cache", type=Path)
    parser.add_argument("--incumbent-time-s", type=float, default=10.)
    parser.add_argument("--donor-incumbent-time-s", type=float, default=4.)
    parser.add_argument("--blocks-per-instance", type=int, default=16)
    parser.add_argument("--max-checks-per-block", type=int, default=256)
    parser.add_argument("--instances", nargs="+", default=DEV)
    parser.add_argument("--output-dir", type=Path, default=PACKAGE / "results")
    args = parser.parse_args(argv)
    names = _instances(args.instances)
    if not (1 <= args.blocks_per_instance <= 16 and 1 <= args.max_checks_per_block <= 256):
        parser.error("expected 1–16 blocks and 1–256 checks")
    if not all(math.isfinite(t) and t > 0 for t in (args.incumbent_time_s, args.donor_incumbent_time_s)):
        parser.error("incumbent time limits must be finite and positive")
    t0, wall = process_time(), perf_counter()
    audit = audit_splits()
    cache = args.donor_bank_cache or args.output_dir / "jsp_donor_bank.json"
    bank, reused = load_or_mine_bank(cache, args.donor_incumbent_time_s, args.blocks_per_instance,
                                     args.max_checks_per_block)
    rows = [evaluate_instance(load_instance(name), bank, time_limit_s=args.incumbent_time_s,
                              blocks_per_instance=args.blocks_per_instance,
                              max_checks=args.max_checks_per_block) for name in names]
    summary = summarize(rows, args.blocks_per_instance, args.max_checks_per_block, bank["mining_cpu_s"])
    summary.update(instances=names, requested_blocks_per_instance=args.blocks_per_instance,
                   max_checks_per_block=args.max_checks_per_block, incumbent_time_s=args.incumbent_time_s,
                   donor_incumbent_time_s=args.donor_incumbent_time_s, donor_bank_reused=reused,
                   donor_records=len(bank["records"]), donor_bank_path=str(cache.resolve()),
                   retained_blocks={r["name"]: len(r["blocks"]) for r in rows},
                   sealed_overlap=audit["cross_split_overlaps"])
    write_json(args.output_dir / "blocks.json", rows)
    write_json(args.output_dir / "split_audit.json", audit)
    summary.update(cpu_s=process_time() - t0, wall_s=perf_counter() - wall)
    write_json(args.output_dir / "summary.json", summary)
    print(f"retained={summary['retained_blocks']} donor_records={summary['donor_records']} "
          f"donor_useful_hits={summary['donor_useful_hits']} donor_raw_hits={summary['donor_raw_hits']} "
          f"closed_by_classical={summary['closed_by_classical_total']} invalid_bounds={summary['invalid_bounds']} "
          f"eligible={summary['formal_gate_eligible']} passed={summary['passed']} "
          f"wall_s={summary['wall_s']:.6f} cpu_s={summary['cpu_s']:.6f}", flush=True)
    return summary


if __name__ == "__main__":
    main()
