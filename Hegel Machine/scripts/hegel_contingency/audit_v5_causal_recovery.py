"""Audit post-distinction recovery on one archived DEV-Criticality-21 panel."""

import argparse
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hegel_contingency.canonical import canonical_digest
from hegel_contingency.causal_recovery_audit import CONSERVATIVE, MATCHED, audit_archive, validate_dev_path


REVIEW_ROOTS = (20, 21, 23, 25, 49, 85)
RECOVERY_METRICS = (
    "corrected_first_eligible_sum",
    "later_causal_retry_increment",
    "recovering_handoff_increment",
    "positive_retirement_increment",
    "strict_admissible_opportunity_sum",
    "frozen_online_causal_policy_signed_sum",
    "best_found_admissible_oracle_sum",
    "unconstrained_envelope_upper_bound_sum",
    "threat_delivery_oracle_sum",
    "strict_full_horizon_recoverable_sum",
    "optimistic_oracle_full_horizon_recoverable_sum",
)
CHECKS = (
    "frozen_online_causal_policy_improved_roots",
    "frozen_online_causal_policy_unchanged_roots",
    "frozen_online_causal_policy_regressed_roots",
    "fifo_boundary_infeasibility_count",
    "false_early_clear_on_E_count",
    "false_early_clear_on_E_R_count",
    "unsafe_credit_count",
    "frozen_policy_unverified_count",
    "zero_prefix_divergence_where_no_evidence",
)


def _tables(ledger):
    rows = sorted(ledger, key=lambda r: (
        -r["maximum_recoverable_cost"], -r["optimistic_oracle_recoverable_cost"], r["root_id"]))
    by_id = {r["root_id"]: r for r in rows}
    return rows[:20], [by_id[i] for i in REVIEW_ROOTS if i in by_id]


def build_summary(receipt):
    top20, requested = _tables(receipt["ledger"])
    summary = dict(receipt["summary"], schema="v5-causal-recovery-audit-summary/1",
                   receipt_sha256=receipt["sha256"], archive=receipt["archive"],
                   top20=top20, requested_roots=requested)
    if "conservative_6tick_fifo_ledger" in receipt:
        top20, requested = _tables(receipt["conservative_6tick_fifo_ledger"])
        summary.update(conservative_6tick_fifo_top20=top20, conservative_6tick_fifo_requested_roots=requested)
    return dict(summary, sha256=canonical_digest(summary))


def print_report(receipt):
    s = receipt["summary"]
    top20, requested = _tables(receipt["ledger"])
    sensitivity = {row["root_id"]: row for row in receipt["conservative_6tick_fifo_ledger"]}
    print(f"DEV-Criticality-21   roots {len(receipt['ledger'])}   V5 legacy mean {s['v5_legacy_mean']:.12f}")
    print("Top 20 by matched strict recovery, breaking ties by oracle savings. * marks review roots.")
    print(" root   clear eligible release   split   V5 legacy  post-release"
          "  matched strict  matched signed  6-tick strict  6-tick signed  evidence")
    shown = {r["root_id"] for r in top20}
    for row in top20 + [r for r in requested if r["root_id"] not in shown]:
        rid = row["root_id"]
        other = sensitivity[rid]
        ticks = (row[k] for k in ("first_causal_clear_tick", "first_recovery_eligible_tick",
                                  "first_actual_recovery_tick", "oracle_distinction_tick"))
        timing = " ".join(f"{t if t is not None else '-':>7}" for t in ticks)
        print(f"{'*' if rid in REVIEW_ROOTS else ' '}r{rid:<3} {timing} "
              f"{row['v5_legacy_cost']:11.8f} {row['remaining_legacy_cost_after_incumbent_release']:13.8f} "
              f"{row['maximum_recoverable_cost']:15.8f} {row['frozen_online_causal_policy_signed']:+15.8f} "
              f"{other['maximum_recoverable_cost']:14.8f} {other['frozen_online_causal_policy_signed']:+14.8f}  "
              f"{row['clearance_evidence_kind']}")
    print(f"\n{'Panel totals and checks':46} {MATCHED:>22} {CONSERVATIVE:>24}")
    for key in RECOVERY_METRICS:
        print(f"{key:46} {s[MATCHED][key]:22.12f} {s[CONSERVATIVE][key]:24.12f}")
    for key in CHECKS:
        print(f"{key:46} {s[MATCHED][key]!s:>22} {s[CONSERVATIVE][key]!s:>24}")
    print(f"Primary gate ({MATCHED})   {s['gate_verdict']}   required legacy recovery {s['required_recovery']:.12f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="DEV crit_v1 directory")
    parser.add_argument("--output", type=Path, required=True, help="new JSON receipt")
    parser.add_argument("--summary-output", type=Path, required=True, help="new JSON summary")
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    parser.add_argument("--workers", type=int, default=min(16, cpus, int(os.getenv("SLURM_CPUS_PER_TASK", cpus))),
                        help="parallel DEV shard validators (default up to 16 allocated CPUs)")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    archive = validate_dev_path(args.archive)
    outputs = [validate_dev_path(p) for p in (args.output, args.summary_output)]
    if (outputs[0].resolve() == outputs[1].resolve()
            or any(p.exists() or p.is_symlink() or not p.parent.is_dir() for p in outputs)):
        parser.error("choose two distinct new output files in existing directories")
    receipt = audit_archive(archive, workers=args.workers)
    for path, payload in zip(outputs, (receipt, build_summary(receipt))):
        with path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True, allow_nan=False, indent=2)
            stream.write("\n")
    print_report(receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
