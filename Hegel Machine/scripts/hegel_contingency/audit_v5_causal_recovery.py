"""Audit post-distinction recovery on one archived DEV-Criticality-21 panel."""

import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hegel_contingency.canonical import canonical_digest
from hegel_contingency.causal_recovery_audit import audit_archive, validate_dev_path


REVIEW_ROOTS = (20, 21, 23, 25, 49, 85)


def _tables(receipt):
    rows = sorted(receipt["ledger"], key=lambda r: (
        -r["maximum_recoverable_cost"], -r["optimistic_oracle_recoverable_cost"], r["root_id"]))
    by_id = {r["root_id"]: r for r in rows}
    return rows[:20], [by_id[i] for i in REVIEW_ROOTS if i in by_id]


def build_summary(receipt):
    top20, requested = _tables(receipt)
    summary = dict(receipt["summary"], schema="v5-causal-recovery-audit-summary/1",
                   receipt_sha256=receipt["sha256"], archive=receipt["archive"],
                   top20=top20, requested_roots=requested)
    return dict(summary, sha256=canonical_digest(summary))


def print_report(receipt):
    s = receipt["summary"]
    top20, requested = _tables(receipt)
    print(f"DEV-Criticality-21   roots {len(receipt['ledger'])}   V5 legacy mean {s['v5_legacy_mean']:.12f}")
    print("Top 20 by strict legacy recovery, breaking ties by oracle savings. * marks review roots.")
    print(" root   clear eligible release   split   V5 legacy   post-release     strict      oracle  strict full  evidence")
    shown = {r["root_id"] for r in top20}
    for row in top20 + [r for r in requested if r["root_id"] not in shown]:
        rid = row["root_id"]
        ticks = (row[k] for k in ("first_causal_clear_tick", "first_recovery_eligible_tick",
                                  "first_actual_recovery_tick", "oracle_distinction_tick"))
        timing = " ".join(f"{t if t is not None else '-':>7}" for t in ticks)
        print(f"{'*' if rid in REVIEW_ROOTS else ' '}r{rid:<3} {timing} "
              f"{row['v5_legacy_cost']:11.8f} {row['remaining_legacy_cost_after_incumbent_release']:13.8f} "
              f"{row['maximum_recoverable_cost']:11.8f} "
              f"{row['optimistic_oracle_recoverable_cost']:11.8f} "
              f"{row['maximum_recoverable_full_horizon_cost']:12.8f}  {row['clearance_evidence_kind']}")
    print(f"False early clears   E {s['false_early_clear_on_E_count']}   E_R {s['false_early_clear_on_E_R_count']}")
    print(f"Legacy recovery      strict {s['strict_causal_recoverable_sum']:.12f}   "
          f"oracle {s['optimistic_oracle_recoverable_sum']:.12f}")
    print(f"Oracle after delivered E threat   {s['threat_delivery_oracle_recoverable_sum']:.12f}")
    print(f"Full horizon         strict {s['strict_full_horizon_recoverable_sum']:.12f}   "
          f"oracle {s['optimistic_oracle_full_horizon_recoverable_sum']:.12f}")
    print(f"{s['gate_verdict']}   required legacy recovery {s['required_recovery']:.12f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="DEV crit_v1 directory")
    parser.add_argument("--output", type=Path, required=True, help="new JSON receipt")
    parser.add_argument("--summary-output", type=Path, required=True, help="new JSON summary")
    args = parser.parse_args(argv)
    archive = validate_dev_path(args.archive)
    outputs = [validate_dev_path(p) for p in (args.output, args.summary_output)]
    if (outputs[0].resolve() == outputs[1].resolve()
            or any(p.exists() or p.is_symlink() or not p.parent.is_dir() for p in outputs)):
        parser.error("choose two distinct new output files in existing directories")
    receipt = audit_archive(archive)
    for path, payload in zip(outputs, (receipt, build_summary(receipt))):
        with path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True, allow_nan=False, indent=2)
            stream.write("\n")
    print_report(receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
