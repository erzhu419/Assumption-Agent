"""Verify the frozen GTRS-Dense A1 DEV cohort, certify policies and audit matched edits."""
from __future__ import annotations

import argparse
import csv
from io import StringIO
from pathlib import Path

import numpy as np

from hegel_drive_2d.layer15 import gtrs_adapter as ga, shards


_COHORT = (9000, 3000, 66)


def _report(summary):
    def fmt(x):
        return "n/a" if x is None else f"{x:.8g}"

    def interval(stat, scheme):
        ci = stat[scheme + "_ci95"]
        bounds = f" [{fmt(ci[0])}, {fmt(ci[1])}]" if ci else ""
        return fmt(stat[scheme]) + bounds

    lines = [
        "# GTRS-Dense A1 DEV qualification", "", f"**{summary['verdict']}**", "",
        f"Native parity passed on {summary['export_parity_ok']} of {summary['total_roots']} roots. "
        f"The maximum repeat-single replay error was {fmt(summary['max_replay_parity_diff'])}.",
        f"Lockbox evaluation covered {summary['n_lockbox']} roots in {summary['n_lockbox_trips']} trips. "
        f"Of {summary['invalid_idm_count']} invalid IDM roots, {summary['lockbox_invalid_idm_count']} "
        "were in the lockbox. Replay and continuation include all roots.",
        "Invalid IDM tokens across DEV " + (", ".join(summary["invalid_idm_tokens"]) or "(none)"), "",
        "## Binding criteria", "", "| Criterion | Result |", "|---|---|",
    ]
    for name, passed in summary["criteria"].items():
        lines.append(f"| {name} | {'PASS' if passed else 'STOP'} |")
    audit = summary["audit"]["D"]
    lines.extend([
        "", "## Child edits relative to P (M_01)", "",
        f"The bridge released {audit['released_children']} of {audit['submitted_children']} submitted "
        f"children. {summary['informative_rejected_children']} rejected children produced active edits.",
        f"D edited {summary['edits']['D']} roots in {summary['n_lockbox_edit_trips_D_vs_M01']} trips. "
        f"The M_10/D edit ratio was {fmt(summary['M10_edit_ratio'])} and G/D was "
        f"{fmt(summary['G_edit_ratio'])}. Nesting was checked on {summary['nesting_checked']} roots.",
        "", "## Paired score differences", "",
        "D minus each comparator with 95% percentile intervals from 10,000 paired parent-trip draws "
        "(seed 20261222). HT uses the supplied inverse inclusion weights. Random integrates uniform "
        "thinning exactly within each trip. Both head rankings use the same per-trip edit budgets.",
    ])
    for mode in ("Bal", "R", "I"):
        lines.extend(["", f"### {mode}", "", "| Comparator | Edits | HT | Unweighted |",
                      "|---|---:|---:|---:|"])
        for arm, modes in summary["paired"].items():
            stat = modes[mode]["delta"]
            lines.append(f"| {arm} | {fmt(summary['edits'][arm])} | {interval(stat, 'ht')} "
                         f"| {interval(stat, 'raw')} |")
    lines.extend(["", "## Paired safety events", "",
                  "Counts follow transitions from the comparator to D. NC uses the no-at-fault-collisions "
                  "metric. B0 and B1 count new continuation collisions. The receipt includes weighted and "
                  "unweighted rates and their intervals. Random counts are conditional expectations.", "",
                  "| Comparator | Mode | NC 1 → 0 | NC 1 → <1 | NC 0 → 1 | New B0 | New B1 |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for arm, modes in summary["paired"].items():
        for mode in ("Bal", "R", "I"):
            events = [modes[mode][k] for k in ("new_1_to_0", "new_1_to_below_1", "rescues_0_to_1")]
            events += [modes["continuation"][k + "_severe_harms"] for k in ("b0", "b1")]
            lines.append(f"| {arm} | {mode} | " + " | ".join(fmt(v["count"]) for v in events) + " |")
    if "eta_transfer" in summary:
        lines.extend(["", "## GT oracle transfer", ""])
        for mode, eta in summary["eta_transfer"].items():
            lines.append(f"- {mode} transfer was {fmt(eta['ht'])} HT and {fmt(eta['raw'])} unweighted.")
    lines.extend(["", f"Canonical policy SHA-256 `{summary['policy_canonical_sha256']}`", ""])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roots-json", "export-dir", "score-dir", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--num-export-shards", type=int, required=True)
    parser.add_argument("--num-score-shards", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--gt-features-npz", type=Path)
    args = parser.parse_args(argv)
    roots = ga.load_dev_roots(args.roots_json)
    held = [r for r in roots if r["split"] == "train_lockbox"]
    if (len(roots), len(held), len({r["parent_trip"] for r in held})) != _COHORT:
        raise ValueError("Expected 9,000 DEV roots including 3,000 lockbox roots on 66 trips")
    if min(args.num_export_shards, args.num_score_shards) < 1:
        parser.error("Shard counts must be positive")
    export, bindings = ga.load_gtrs_exports(args.export_dir, roots, args.num_export_shards)
    labels, evidence = ga.load_gtrs_scores(args.score_dir, roots, args.num_score_shards, export, bindings)
    if (evidence["export_parity_ok"] != len(roots) or evidence["score_parity_ok"] is not True
            or not 0. <= evidence["max_replay_parity_diff"] <= 1e-6):
        raise ValueError("Native GTRS export or replay parity failed")
    gt = None
    if args.gt_features_npz is not None:
        with np.load(args.gt_features_npz, allow_pickle=False) as archive:
            gt = {key: archive[key] for key in ("gt_keys", "gt", "tokens")}
        evidence["gt_features_sha256"] = shards._file_digest(args.gt_features_npz)
    summary, policy, rows = ga.fit_and_qualify_gtrs_dev(
        roots, export, labels, seed=args.seed, provenance=evidence, gt_features=gt)
    out = args.out_dir
    policy_path = out / "gtrs_frozen_policy_v1.json"
    audit_path = out / "gtrs_lockbox_equal_edit_audit.csv"
    report_path = out / "gtrs_dev_qualification_report.md"
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    shards._write(policy_path, policy)
    ga.load_gtrs_frozen_policy(policy_path)
    shards._write(audit_path, stream.getvalue())
    shards._write(report_path, _report(summary))
    summary.update(policy_sha256=shards._file_digest(policy_path), audit_sha256=shards._file_digest(audit_path),
                   report_sha256=shards._file_digest(report_path),
                   qualification_script_sha256=shards._file_digest(Path(__file__)))
    shards._write(out / "gtrs_dev_qualification_receipt.json", summary)
    print(summary["verdict"])
    return summary


if __name__ == "__main__":
    main()
