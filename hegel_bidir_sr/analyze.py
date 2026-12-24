"""Paired post-run evaluation of frozen validation winners."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from scipy.stats import wilcoxon

from .llm_client import TOKENS
from .runner import ARMS, _atomic_write, _summary

TREE_KEYS = ("cliff_tree_insertions", "cliff_risk_flags", "soft_deprioritizations", "soft_promotions",
             "cliff_weakening_events", "prior_seeded_cliffs", "validation_regressions")
PRIOR_KEYS = ("prior_matched_candidates", "withdrawals_count", "discovery_promotions",
              "aligned_principles_initial")


def _paired(runs, reference):
    diffs = []
    log_ratios = []
    excluded = 0
    for key in sorted(runs.keys() & reference.keys()):
        if runs[key]["turns"] != reference[key]["turns"]:
            excluded += 1
            continue
        a, b = (group[key]["best"]["test_ood_nmse"] for group in (runs, reference))
        # Subtract logs so a finite penalty divided by a tiny loss cannot overflow.
        log_ratios.append(math.log10(a + 1e-12) - math.log10(b + 1e-12))
        diffs.append(0.0 if math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) else a - b)
    p = None
    if len(diffs) >= 6:
        p = float(wilcoxon(diffs).pvalue) if any(diffs) else 1.0
    return dict(n=len(diffs), unequal_turns=excluded, wins=sum(d < 0 for d in diffs), ties=diffs.count(0),
                losses=sum(d > 0 for d in diffs), wilcoxon_p=p,
                median_ood_delta=median(diffs) if diffs else None,
                median_log10_ood_ratio=median(log_ratios) if log_ratios else None)


def _aggregate(runs):
    data = list(runs.values())
    ood = [r["best"]["test_ood_nmse"] for r in data]
    solved = [r["turns_to_solve"] for r in data if r["turns_to_solve"] is not None]
    return {
        "n": len(data), "ood_solve_1e-4": mean(v < 1e-4 for v in ood),
        "ood_solve_1e-2": mean(v < 1e-2 for v in ood),
        "median_ood_nmse": median(ood),
        "median_id_nmse": median(r["best"]["test_id_nmse"] for r in data),
        "mean_turns_to_solve": mean(solved) if solved else None,
        "mean_bfgs_restarts": mean(r["bfgs_restarts_used"] for r in data),
        "mean_restarts_per_turn": mean(r["bfgs_restarts_used"] / r["turns"] for r in data),
        **{k: sum(r[k] for r in data) for k in (*TOKENS, "tool_activity_count", "call_count")},
    }


def _audit(runs):
    counters = {}
    for section, keys in (("cliff_tree", TREE_KEYS), ("prior_alignment", PRIOR_KEYS)):
        for key in keys:
            counters[key] = sum(r[section].get(key, 0) for r in runs.values())
    # Count allocation decisions once. A risk flag alone is not an action.
    counters["activation_count"] = sum(counters[k] for k in (
        "cliff_tree_insertions", "soft_deprioritizations", "soft_promotions",
        "cliff_weakening_events", "prior_matched_candidates", "withdrawals_count",
        "discovery_promotions",
    ))
    return counters


def _control(groups):
    controls = groups.get(ARMS[-1], {})
    initial, turns = 0, []
    for row in controls.values():
        state = row["prior_alignment"]
        initial += len(state["initial_ids"])
        turns.extend(e["turn"] for e in state["withdrawal_events"] if e["id"] in state["initial_ids"])
    return dict(initial_priors=initial, withdrawn=len(turns),
                withdrawal_rate=len(turns) / initial if initial else None,
                mean_withdrawal_turn=mean(turns) if turns else None,
                recovery={a: _paired(controls, groups[a]) for a in (ARMS[4], ARMS[0])
                          if a in groups and controls})


def _markdown(report):
    def fmt(v):
        return "—" if v is None else f"{v:.5g}"

    def comparison(a, b, c):
        return (f"| {a} | {b} | {c['n']} | {c['unequal_turns']} | "
                f"{c['wins']}/{c['ties']}/{c['losses']} | "
                f"{fmt(c['median_ood_delta'])} | {fmt(c['median_log10_ood_ratio'])} | "
                f"{fmt(c['wilcoxon_p'])} |")

    mode = "Offline mock" if report["mock"] else "Live"
    lines = [
        "# Minimal falsification pilot", "",
        f"{mode} results. Each search selects its lowest validation NMSE.",
        "Solve rates use final OOD NMSE strictly below each threshold. Turns to solve count "
        "the first validation incumbent with OOD NMSE < 1e-4 and exclude unsolved searches.",
        "Restarts are per search. Total input includes cached tokens. All attempts count.", "",
        "| Arm | N | OOD Solve@1e-4 | OOD Solve@1e-2 | Median OOD NMSE | Median ID NMSE | "
        "Mean turns to solve | Mean BFGS restarts | Billed input | Cached | Output | Tool activity |",
        "|---|" + "---:|" * 11,
    ]
    for arm, s in report["arms"].items():
        lines.append(
            f"| {arm} | {s['n']} | {s['ood_solve_1e-4']:.1%} | {s['ood_solve_1e-2']:.1%} | "
            f"{fmt(s['median_ood_nmse'])} | {fmt(s['median_id_nmse'])} | "
            f"{fmt(s['mean_turns_to_solve'])} | {fmt(s['mean_bfgs_restarts'])} | "
            f"{s['input_tokens']} | {s['cached_input_tokens']} | {s['output_tokens']} | "
            f"{s['tool_activity_count']} |")
    header = ["| Arm | Reference | N | Excluded unequal turns | W/T/L | Median OOD difference | "
              "Median log10 OOD ratio | Wilcoxon p |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    lines += ["", "## Paired head-to-head wins", "",
              "Negative differences and log10 ratios favor the first arm. Ratios add 1e-12 "
              "to both OOD losses before division. Ties use relative tolerance 1e-9 "
              "or absolute tolerance 1e-12. Two-sided signed-rank tests require six pairs.", "",
              *header]
    for arm, rivals in report["paired"].items():
        lines.extend(comparison(arm, ref, result) for ref, result in rivals.items())
    lines += ["", "## Mechanism activation audit", "",
              "Risk flags count initial scores ≥ 0.65. Deprioritizations count final allocations "
              "of fewer than three restarts.", "",
              "| Arm | Insertions | Risk flags | Deprioritizations | Promotions | Weakenings | Prior seeds | "
              "Validation regressions | Prior matches | Withdrawals | Discoveries | Initial priors |",
              "|---|" + "---:|" * 11]
    for arm, counts in report["mechanisms"].items():
        lines.append(f"| {arm} | " + " | ".join(str(counts[k]) for k in TREE_KEYS + PRIOR_KEYS) + " |")
    control = report["misaligned_control"]
    rate = control["withdrawal_rate"]
    lines += ["", "## Misaligned-prior control audit", ""]
    if rate is None:
        lines.append("No control runs.")
    else:
        lines += [f"Withdrew {control['withdrawn']} of {control['initial_priors']} initial priors "
                  f"({rate:.1%}). Mean withdrawal turn was {fmt(control['mean_withdrawal_turn'])}.",
                  "", "### Paired OOD recovery", "", *header]
        lines.extend(comparison(ARMS[-1], ref, result)
                     for ref, result in control["recovery"].items())
    return "\n".join(lines) + "\n"


def analyze(run_dir):
    """Rebuild from the call ledgers so that a stale summary cannot hide an attempt."""
    root = Path(run_dir)
    groups, modes = {}, set()
    for path in sorted((root / "traces").glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if not rows or any(r["status"] != "completed" for r in rows):
            raise ValueError(f"Incomplete trace. Inspect attempts in {path}")
        run = _summary(rows)
        modes.add(run["mock"])
        runs = groups.setdefault(run["arm"], {})
        if run["problem_id"] in runs or run["tool_activity_count"]:
            raise ValueError(f"Duplicate run or prohibited tool activity in {path}")
        runs[run["problem_id"]] = run
    if len(modes) != 1:
        raise ValueError("Expected traces from exactly one backend")
    report = {
        "mock": modes.pop(), "arms": {a: _aggregate(group) for a, group in groups.items()},
        "paired": {a: {b: _paired(group, groups[b]) for b in ARMS[:2] if b in groups and b != a}
                   for a, group in groups.items()},
        "mechanisms": {a: _audit(group) for a, group in groups.items()},
        "misaligned_control": _control(groups),
    }
    report["activation_count"] = sum(m["activation_count"] for m in report["mechanisms"].values())
    _atomic_write(root / "summary_metrics.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
    _atomic_write(root / "summary_report.md", _markdown(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    report = analyze(args.run_dir)
    print(f"Reported {len(report['arms'])} arms in {args.run_dir}")


if __name__ == "__main__":
    main()
