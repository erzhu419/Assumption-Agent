"""Soft structural failure memory and bounded two-stage restart allocation."""

from dataclasses import asdict, dataclass

import numpy as np

from .evaluator import CLIFFS, compile_expression, extract_structural_signature


_THRESHOLD = 0.65
_REPAIRS = dict(zip(CLIFFS, (
    "Bound growth at the edges",
    "Guard domains and check signs",
    "Try a flattening tail",
    "Check symmetry or periodic terms",
    "Fit both magnitude extremes",
    "Simplify or rescale parameters",
)))


@dataclass
class CliffNode:
    count: int = 0
    worst_val_nmse: float | None = None
    best_val_nmse: float | None = None
    sample_expr: str = ""
    diagnosis: str = ""
    prior_seeded: bool = False
    weakened: bool = False

    @property
    def active(self):
        return self.count > 0 or (self.prior_seeded and not self.weakened)


def _plan(candidates, risks, total_budget, first_scores, top3):
    n = len(candidates)
    if not 1 <= n <= total_budget <= 9 or len(risks) != n:
        raise ValueError("Expected a risk per candidate and a budget from K to 9")
    if not all(0 <= risk <= 1 for risk in risks):
        raise ValueError("Risks must be in [0, 1]")
    safe = [i for i, risk in enumerate(risks) if risk < _THRESHOLD]
    high = [i for i, risk in enumerate(risks) if risk >= _THRESHOLD]
    counts = [1] * n
    for i in safe:
        counts[i] = total_budget // n

    # Apply earned promotions before redistributing the remaining trials.
    promotions = 0
    if first_scores is not None:
        if len(first_scores) != n:
            raise ValueError("Expected a first-trial score per candidate")
        cutoff = max(top3) if top3 else None
        for i in sorted(high, key=first_scores.__getitem__):
            score = first_scores[i]
            if cutoff is None:
                qualifies = n > 1 and all(score < first_scores[j] for j in range(n) if i != j)
            else:
                qualifies = score < cutoff
            if qualifies:
                extra = min(2, total_budget - sum(counts))
                counts[i] += extra
                promotions += int(extra > 0)
    # A promotion must not exclude the lowest-risk candidate from the reserve.
    while sum(counts) < total_budget:
        winner = min(range(n), key=lambda i: (risks[i], counts[i], i))
        counts[winner] += 1
    return counts, len(high), promotions


def allocate_restarts(candidates, risks, total_budget=9, first_scores=None, top3=()):
    """Return total trials per candidate, inclusive of any first trial already run."""
    return _plan(candidates, risks, total_budget, first_scores, top3)[0]


class CliffTree:
    def __init__(self):
        self.branches = {cliff: {} for cliff in CLIFFS}
        self.top3 = []
        self.cliff_tree_insertions = 0
        self.cliff_risk_flags = 0
        self.soft_deprioritizations = 0
        self.soft_promotions = 0
        self.cliff_weakening_events = 0
        self.prior_seeded_cliffs = 0
        self.validation_regressions = 0

    def seed_prior_cliff(self, cliff_type, family_tag, reason):
        node = self.branches[cliff_type].setdefault(family_tag, CliffNode())
        if not node.prior_seeded:
            node.prior_seeded = True
            node.diagnosis = reason
            self.prior_seeded_cliffs += 1

    def record_evaluation(self, cand_result):
        expr = cand_result["expr"]
        family = extract_structural_signature(expr)["family_tag"]
        score = float(cand_result["val_nmse"])
        cliffs = cand_result["cliffs"]
        diagnoses = cand_result.get("diagnoses", {})
        top_three = len(self.top3) < 3 or score < self.top3[-1]
        overturned = False
        if top_three and not cliffs:
            for branch in self.branches.values():
                node = branch.get(family)
                if node and node.active:
                    node.count = max(0, node.count - 1)
                    node.weakened = True
                    self.cliff_weakening_events += 1
                    overturned = True

        # A validation regression is stored under generalization risk only in
        # this tree. A clean reversal takes precedence over the relative cutoff.
        if not cliffs and not overturned and self.top3 and score > 1.5 * self.top3[0]:
            cliffs = [CLIFFS[5]]
            diagnoses = {CLIFFS[5]: "Validation regression vs incumbent, no diagnostic"}
            self.validation_regressions += 1
        for cliff in cliffs:
            self.cliff_tree_insertions += 1
            node = self.branches[cliff].setdefault(family, CliffNode())
            node.count += 1
            node.weakened = False
            if node.worst_val_nmse is None or score > node.worst_val_nmse:
                node.worst_val_nmse = score
                node.sample_expr = expr
                node.diagnosis = diagnoses.get(cliff, _REPAIRS[cliff])
            if node.best_val_nmse is None or score < node.best_val_nmse:
                node.best_val_nmse = score

        if top_three:
            self.top3 = sorted([*self.top3, score])[:3]

    def score_cliff_risk(self, expr_str, X_train, X_probe):
        family = extract_structural_signature(expr_str)["family_tag"]
        matched = []
        risk = 0.0
        for cliff, branch in self.branches.items():
            node = branch.get(family)
            if node and node.active:
                matched.append(cliff)
                strength = min(0.95, _THRESHOLD + 0.1 * node.count)
                risk = max(risk, strength * (0.5 if node.weakened else 1.0))
        model = compile_expression(expr_str, X_train.shape[1])
        with np.errstate(all="ignore"):
            predictions = model(X_probe, np.ones(model.n_params))
        if not np.isfinite(predictions).all():
            risk = 1.0
            if CLIFFS[0] not in matched:
                matched.append(CLIFFS[0])
        return risk, matched

    def allocate_restarts(self, candidates, risks, total_budget=9, first_scores=None):
        counts, high, promoted = _plan(candidates, risks, total_budget, first_scores, self.top3)
        self.cliff_risk_flags += high
        self.soft_deprioritizations += sum(count < 3 for count in counts)
        self.soft_promotions += promoted
        return counts

    def render_cliff_summary(self, max_chars=900):
        lines = []
        active = [(cliff, family, node) for cliff, branch in self.branches.items()
                  for family, node in branch.items() if node.active]
        if not active:
            empty = "No active cliff warnings."
            return empty if max_chars >= len(empty) else ""
        intro = "Avoid repeating active failure-cliff families; fix the diagnosed issue:"
        if len(intro) + 1 < max_chars:
            lines.append(intro)
            max_chars -= len(intro) + 1
        for cliff, family, node in sorted(active, key=lambda item: (-item[2].count, item[0], item[1])):
            note = " weakened" if node.weakened else " prior" if node.prior_seeded else ""
            diag = (node.diagnosis or _REPAIRS[cliff])[:48]
            sample = f" ex={node.sample_expr[:36]}" if node.sample_expr else ""
            line = f"{cliff} {family} n={node.count}{note}: {diag}{sample}. {_REPAIRS[cliff]}"
            if len(line) > max_chars:
                short = f"{cliff} {family} n={node.count}{note}. {_REPAIRS[cliff]}"
                if len(short) > max_chars:
                    break
                line = short
            lines.append(line)
            max_chars -= len(line) + 1
        return "\n".join(lines)

    def snapshot(self):
        return {
            "branches": {cliff: {key: asdict(node) for key, node in branch.items()}
                         for cliff, branch in self.branches.items() if branch},
            "top3": list(self.top3),
            "cliff_tree_insertions": self.cliff_tree_insertions,
            "cliff_risk_flags": self.cliff_risk_flags,
            "soft_deprioritizations": self.soft_deprioritizations,
            "soft_promotions": self.soft_promotions,
            "cliff_weakening_events": self.cliff_weakening_events,
            "prior_seeded_cliffs": self.prior_seeded_cliffs,
            "validation_regressions": self.validation_regressions,
        }
