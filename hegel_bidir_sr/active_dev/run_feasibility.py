"""Run the offline Path B development comparison on frozen symbolic candidate banks."""

import argparse
import json
from math import comb, inf, isfinite
from pathlib import Path
from statistics import median

import numpy as np

from .. import evaluator
from .dev_panels import real_exposed16, synth_dev24
from .policies import BETA, KAPPA, POLICIES, SHAM_SEED, run_policy, terminal_selector


BUDGETS = (1, 2, 4, 8)
PRIMARY = 4
CHALLENGER = "hegel_bidir_active"
RIVALS = ("flat_qbc", "flat_local", "sham_hierarchy")
METHODS = (*POLICIES, "oracle_bank")
THRESHOLD = 1e-4
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "runs" / "pathB_dev_feasibility"
EXPOSURE = "EXPOSED-16 DEV DIAGNOSTIC ONLY"


def _risk(value):
    if value is None or not isfinite(value) or value == evaluator.PENALTY:
        return inf
    return value


def _json_loss(value):
    return value if isfinite(_risk(value)) else None


def practical_comparison(challenger, rival):
    """Exact one-sided sign test on practical discordances, retaining invalid ties."""
    wins = ties = losses = 0
    for a, b in zip(challenger, rival, strict=True):
        x, y = max(THRESHOLD, _risk(a)), max(THRESHOLD, _risk(b))
        if isfinite(x) and x <= 0.8 * y:
            wins += 1
        elif isfinite(y) and y <= 0.8 * x:
            losses += 1
        else:
            ties += 1
    n = wins + losses
    p = sum(comb(n, k) for k in range(wins, n + 1)) / (2 ** n)
    return dict(wins=wins, ties=ties, losses=losses, net=wins - losses, p=p)


def _episode(bank):
    """Commit all actions and terminal decisions before scoring the held-out rows."""
    # No policy uses the horizon. Each smaller budget is the corresponding prefix.
    runs = {policy: run_policy(bank, policy, max(BUDGETS)) for policy in POLICIES}
    table = run_policy(bank, CHALLENGER, max(BUDGETS), flat_table=True)
    if table != runs[CHALLENGER]:
        raise AssertionError(f"Hierarchy re-encoding changed the result on {bank.name}")
    budgets = {}
    for budget in BUDGETS:
        row = {}
        for policy, run in runs.items():
            queries = run.queries[:budget]
            winner = run.winner if budget == max(BUDGETS) else terminal_selector(bank, queries)
            row[policy] = dict(queries=list(queries), winner=winner)
        budgets[str(budget)] = row

    held = bank.eval_ood
    risks = {i: _risk(evaluator.nmse(held.y, held.predictions[i])) for i in bank.representatives}
    oracle = min(risks, key=lambda i: (risks[i], *bank.tie_key(i)))
    for row in budgets.values():
        row["oracle_bank"] = dict(queries=[], winner=oracle)
        for result in row.values():
            result["eval_ood_nmse"] = _json_loss(risks[result["winner"]])

    # A descriptive check on ambiguity only. It never filters an episode or candidate.
    val = bank.feedback_val
    with np.errstate(all="ignore"):
        feedback = np.mean((val.predictions[list(bank.representatives)] - val.y)**2,
                           axis=1) / bank.train_var
    finite = feedback[np.isfinite(feedback)]
    competitive = int(np.sum(finite <= finite.min() + 0.01)) if len(finite) else 0
    sizes = {key: len(getattr(bank, key).y)
             for key in ("feedback_val", "selection_val", "query_pool", "eval_ood")}
    return dict(name=bank.name, n_candidates=len(bank.expressions), split_sizes=sizes,
                representatives=list(bank.representatives), competitive=competitive,
                budgets=budgets)


def _summary(episodes, budget):
    rows = [episode["budgets"][str(budget)] for episode in episodes]
    risks = {policy: [_risk(row[policy]["eval_ood_nmse"]) for row in rows]
             for policy in METHODS}
    policies, comparisons = {}, {}
    for policy, values in risks.items():
        policies[policy] = dict(
            median_eval_ood_nmse=_json_loss(median(values)),
            strict_solves=sum(v < THRESHOLD for v in values),
            invalid=sum(not isfinite(v) for v in values),
        )
        if policy == CHALLENGER:
            continue
        stats = practical_comparison(risks[CHALLENGER], values)
        stats["different_winners"] = sum(
            row[policy]["winner"] != row[CHALLENGER]["winner"] for row in rows)
        if policy not in ("passive_val", "oracle_bank"):
            changed = sum(row[policy]["queries"] != row[CHALLENGER]["queries"] for row in rows)
            stats.update(action_divergence_count=changed, action_divergence_rate=changed / len(rows))
        comparisons[policy] = stats
    return dict(policies=policies, comparisons=comparisons)


def _format(value):
    return "invalid" if value is None else f"{value:.6g}"


def _record(stats):
    return f"{stats['wins']}/{stats['ties']}/{stats['losses']}"


def _markdown(report):
    lines = [
        "# Path B offline development feasibility", "",
        "**Primary budget B = 4.** Each comparison uses one frozen bank per problem. "
        "Zero live calls. The flat-table implementation reproduced every hierarchical "
        "query sequence and winner.", "",
        f"**{EXPOSURE}.** The two arms reuse the same 16 problems. "
        "The pilot saw the original validation data. Only this replay withholds selection "
        "labels from acquisition. P14 and P16 have repeated measurements, with whole "
        "coordinates reserved for evaluation.", "",
        "The synthetic panel uses noisy training, feedback, selection and query labels "
        "with noiseless OOD targets. All generated families count. "
        "The sign tests are descriptive development results.", "",
        "## Primary outcomes", "",
        "W/T/L counts practical wins, ties and losses for Hegel-Bidir-Active against "
        "each row. Divergence measures how often the ordered queries differ. "
        "The last column counts banks where the final candidate differs.", "",
    ]
    for panel, arms in report["panels"].items():
        for arm, group in arms.items():
            data = group["budgets"][str(PRIMARY)]
            counts = [e["competitive"] for e in group["episodes"]]
            lines += [
                f"### {panel} / {arm} (N = {group['n']})", "",
                f"Between {min(counts)} and {max(counts)} representatives per bank "
                f"were within 0.01 of the best feedback NMSE (median {median(counts):g}).", "",
                "| Method | Median OOD NMSE | Solves | Invalid | W/T/L | W − L | p | "
                "Divergence | Different winners |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for method in (CHALLENGER, *RIVALS, "space_filling", "passive_val", "oracle_bank"):
                metrics = data["policies"][method]
                pair = data["comparisons"].get(method)
                contrast = "— | — | — | — | —"
                if pair:
                    rate = pair.get("action_divergence_rate")
                    divergence = "—" if rate is None else f"{rate:.2%}"
                    contrast = (f"{_record(pair)} | {pair['net']} | {_format(pair['p'])} | "
                                f"{divergence} | {pair['different_winners']}")
                lines.append(f"| {method} | {_format(metrics['median_eval_ood_nmse'])} | "
                             f"{metrics['strict_solves']} | {metrics['invalid']} | {contrast} |")
            lines.append("")
    lines += [
        "## Budget curve", "",
        "Cells give W/T/L and query divergence against the named rival. "
        "Full policy statistics and per-bank choices are in `metrics.json`.", "",
        "| Bank | B | Challenger median | Flat-QBC | Flat-Local | Sham-Hierarchy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arms in report["panels"].values():
        for arm, group in arms.items():
            for budget, data in group["budgets"].items():
                b = f"**{budget}**" if int(budget) == PRIMARY else budget
                score = data["policies"][CHALLENGER]["median_eval_ood_nmse"]
                cells = []
                for rival in RIVALS:
                    pair = data["comparisons"][rival]
                    cells.append(f"{_record(pair)} · {pair['action_divergence_rate']:.2%}")
                lines.append(f"| {arm} | {b} | {_format(score)} | " + " | ".join(cells) + " |")
    lines += [
        "", "## Scoring and controls", "",
        "- Seed 2026. All policies use the same representatives after deduplication "
        "on feedback and pool predictions. The oracle scores the best retained "
        "candidate after all decisions.",
        "- Acquisition and terminal errors use training variance. Edit scopes reference "
        "the best feedback candidate. Flat-Local uses a unit-bandwidth Gaussian on "
        "standardized coordinates and Jaccard similarity including region and edit tags.",
        "- A query buys one row. Local pooling averages replicates at the same coordinate. "
        "Fixed formulas have zero restart variance. The real panel uses the noise floor.",
        "- Evaluation uses held-out target variance plus 1e-12. Strict solves require "
        "NMSE < 1e-4. Invalid losses rank as infinity and are stored as JSON null.",
        "- A practical win requires a loss at most 0.8 times the rival's after flooring "
        "both at 1e-4. Two invalids tie. The one-sided exact binomial test excludes "
        "ties and returns p = 1 with no discordances.",
    ]
    return "\n".join(lines) + "\n"


def run_feasibility(out_dir=DEFAULT_OUT, *, real_limit=None, synth_limit=None):
    """Run the complete design or deterministic panel prefixes for smoke tests."""
    report = dict(primary_budget=PRIMARY, seed=2026, real_exposure=EXPOSURE,
                  challenger=CHALLENGER, beta=BETA, kappa=KAPPA, sham_seed=SHAM_SEED,
                  panels={})
    for source, limit in ((real_exposed16, real_limit), (synth_dev24, synth_limit)):
        for bank in source(limit=limit):
            panel = report["panels"].setdefault(bank.panel, {})
            group = panel.setdefault(bank.arm, {"episodes": []})
            group["episodes"].append(_episode(bank))
    for panel in report["panels"].values():
        for group in panel.values():
            episodes = group["episodes"]
            group["n"] = len(episodes)
            group["budgets"] = {str(b): _summary(episodes, b) for b in BUDGETS}
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")
    (root / "report.md").write_text(_markdown(report), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    report = run_feasibility(args.out_dir)
    n = sum(group["n"] for panel in report["panels"].values() for group in panel.values())
    print(f"Evaluated {n} frozen banks. Wrote report.md and metrics.json in {args.out_dir}")


if __name__ == "__main__":
    main()
