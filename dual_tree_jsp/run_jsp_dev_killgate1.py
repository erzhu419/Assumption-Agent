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


def summarize(rows, requested_blocks, max_checks, mining_cpu_s):
    donor, random_arm, generic = POLICY_NAMES
    totals = {p: dict(hits=0, raw_hits=0, checks=0, cpu_s=0., depth_distribution=Counter(),
                      per_instance={}) for p in POLICY_NAMES}
    donor_instances = set()
    before_generic = before_native_and_generic = invalid = 0
    cap_ok = True
    for row in rows:
        name = row["name"]
        guard_name(name)
        if name not in DEV:
            # Diagnostic rows remain available in blocks.json.
            continue
        for p in POLICY_NAMES:
            totals[p]["per_instance"][name] = 0
        if len({b["block_id"] for b in row["blocks"]}) != len(row["blocks"]):
            raise ValueError("duplicate relaxed block")
        for block in row["blocks"]:
            arms = block["policies"]
            for p in POLICY_NAMES:
                outcome = arms[p]
                t = totals[p]
                invalid += outcome["invalid_bounds"]
                cap_ok &= block["common_checks"] <= outcome["checks"] <= max_checks <= 256
                t["checks"] += outcome["checks"]
                t["cpu_s"] += outcome["cpu_s"]
                t["raw_hits"] += int(outcome["hit"])
                if outcome["hit"] and (p != donor or outcome["source_matched"]):
                    t["hits"] += 1
                    t["per_instance"][name] += 1
                    t["depth_distribution"][outcome["depth"]] += 1
                    if p == donor:
                        donor_instances.add(name)
            d, g = arms[donor], arms[generic]
            # A control terminating without a hit has exhausted its search or cap.
            early = bool(d["hit"] and d["source_matched"] and
                         (not g["hit"] or d["hit_check"] < g["hit_check"]))
            block["donor_before_target_only"] = early
            before_generic += early
            observed = [c for c in (g["first_shaving_check"], g["hit_check"]) if c is not None]
            first_control = min(observed, default=None)
            block["first_target_only_refutation_check"] = first_control
            if d["first_shaving_check"] is not None:
                observed.append(d["first_shaving_check"])
            earliest = min(observed, default=None)
            lead = bool(d["hit"] and d["source_matched"] and
                        (earliest is None or d["hit_check"] < earliest))
            block["donor_before_shaving_and_target_only"] = lead
            before_native_and_generic += lead
    for t in totals.values():
        t["hits_per_cpu_s"] = t["hits"] / t["cpu_s"] if t["cpu_s"] else 0.
        t["hits_per_100_checks"] = 100 * t["hits"] / t["checks"] if t["checks"] else 0.
    eligible = (len(rows) == len(DEV) and {r["name"] for r in rows} == set(DEV)
                and requested_blocks == 16 and all(len(r["blocks"]) == 16 for r in rows)
                and cap_ok and invalid == 0)
    best = max(totals[p]["hits_per_cpu_s"] for p in (generic, random_arm))
    passed = (eligible and totals[donor]["hits"] >= 8 and len(donor_instances) >= 4
              and totals[donor]["hits_per_cpu_s"] >= 2 * best and invalid == 0)
    return dict(formal_gate_eligible=eligible, passed=passed, donor_distinct_hits=totals[donor]["hits"],
                donor_distinct_instances=len(donor_instances), invalid_bounds=invalid,
                budget_respected=bool(cap_ok), best_control_hits_per_cpu_s=best, policies=totals,
                donor_before_target_only_blocks=before_generic,
                any_donor_before_target_only=bool(before_generic),
                donor_before_shaving_and_target_only_blocks=before_native_and_generic,
                any_donor_before_shaving_and_target_only=bool(before_native_and_generic),
                native_comparator="Root classical propagation and the first completed one-pivot "
                                  "shaving refutation on either the donor or generic charged trace.",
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
          f"donor_hits={summary['donor_distinct_hits']} invalid_bounds={summary['invalid_bounds']} "
          f"eligible={summary['formal_gate_eligible']} passed={summary['passed']} "
          f"wall_s={summary['wall_s']:.6f} cpu_s={summary['cpu_s']:.6f}", flush=True)
    return summary


if __name__ == "__main__":
    main()
