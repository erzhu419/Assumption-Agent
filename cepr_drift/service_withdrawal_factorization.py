"""R127 offline counterfactuals. No I/O, engine registration or target lookup.

A fold supplies only its own source receipts. The evaluator retains both views
for counterfactual tests, while each Challenge.execute sees a single reply.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations, product
import json
from statistics import median
from typing import Any, NamedTuple

from .service_conditional_challenge import (
    PAIRS, ROUTES, RULES, Challenge, _answers, fit_challenges,
)

PANELS = ("base", "placebo")
REGIMES = ("mask_only", "train_only", "joint")
ARMS = ("RR", "PR", "RP", "PP", "sharedR", "sharedP",
        "localR", "externalR", "localP", "externalP")
FIXED = ("parent", "localStrict", "externalStrict", "localVote", "externalVote")
CATEGORIES = (
    "same_full_view_same_model",
    "same_full_view_training_drift",
    "different_unobserved_route_same_model",
    "different_unobserved_route_training_drift",
)
PAIR_FIELDS = ("pairs", "pairs_by_deletion_provenance", "pairs_by_full_pr_fit")
INTACT = "intact"
Pair = tuple[int | None, int | None]
Slots = Mapping[str, Sequence[tuple[str, bool]]]
Models = dict[str, dict[str, Challenge]]
Decisions = dict[str, tuple[str, int]]
Report = dict[str, Any]


class View(NamedTuple):
    prefix: Pair
    local: Pair
    external: Pair

    def reply(self, route: str) -> Pair:
        return self[1 + ROUTES.index(route)]


class Record(NamedTuple):
    fold: str
    mask: str
    item: str
    model: str  # Effective training deletion within fold, including intact.
    view: View
    route: str
    answer: int
    executable_sha256: str
    full_pr_fit_sha256: str


class Case(NamedTuple):
    view: View
    actions: Decisions


class Identities(NamedTuple):
    executable_sha256: dict[str, str]
    full_pr_fit_sha256: str


class State(NamedTuple):
    model: str
    cases: dict[str, Case]
    identities: Identities


def observe(slots: Slots, votes: Mapping[str, int], components: Mapping[str, str],
            mask: str) -> View:
    def pair(key: str) -> Pair:
        a, b = slots[key]
        def read(slot: tuple[str, bool]) -> int | None:
            item, matched = slot
            return votes[item] if matched and components[item] != mask else None
        return read(a), read(b)
    return View(pair("prefix"), pair("local"), pair("external"))


def fit(inner: Mapping[str, Slots], votes: Mapping[str, int],
        components: Mapping[str, str], mask: str) -> Models:
    """R119 removes the row and blanks its component in all surviving slots."""
    db = [(*observe(slots, votes, components, mask), votes[item])
          for item, slots in inner.items() if components[item] != mask]
    return {tag: fit_challenges(db, response=tag == "R") for tag in "PR"}


def policy_table(models: Models, arm: str) -> tuple:
    """Route and executed rule for every prefix × reply, both in PAIRS order."""
    if len(arm) == 2:
        selector, downstream = arm
        branches = ((route, models[downstream][route].branches[i][1])
                    for i, (route, _) in enumerate(models[selector]["active"].branches))
    else:
        branches = models[arm[-1]][arm[:-1]].branches
    return tuple((route, child.after or (child.before,) * len(PAIRS))
                 for route, child in branches)


def model_identities(models: Models) -> Identities:
    def digest(value: Any) -> str:
        return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    full = {tag: {name: asdict(policy) for name, policy in policies.items()}
            for tag, policies in models.items()}
    return Identities({arm: digest(policy_table(models, arm)) for arm in ARMS}, digest(full))


def predict(models: Models, view: View) -> Decisions:
    result: Decisions = {}
    p = view.prefix
    for tag, policies in models.items():
        direction = policies["active"].branches[PAIRS.index(p)][0]
        for other, downstream in models.items():
            d = downstream[direction].execute(p, view.reply)
            result[tag + other] = d.route, d.answer
        d = policies["shared"].execute(p, view.reply)
        result["shared" + tag] = d.route, d.answer
    for route in ROUTES:
        for tag, policies in models.items():
            d = policies[route].execute(p, view.reply)
            result[route + tag] = d.route, d.answer
        parent, strict, vote = _answers(p, view.reply(route))
        result[route + "Strict"] = route, strict
        result[route + "Vote"] = route, vote
    result["parent"] = result["RR"][0], parent
    return result


def replay_fold(inner: Mapping[str, Slots], cases: Mapping[str, Slots],
                votes: Mapping[str, int], components: Mapping[str, str]
                ) -> dict[str, dict[str, State]]:
    eligible = {components[i] for i in inner}
    if set(inner) != set(votes) or eligible.intersection(components[i] for i in cases):
        raise ValueError("training and evaluation must be component-disjoint")
    original = fit(inner, votes, components, INTACT)
    views = {i: observe(s, votes, components, INTACT) for i, s in cases.items()}

    def apply(models: Models, observed: dict[str, View]) -> dict[str, Case]:
        return {i: Case(v, predict(models, v)) for i, v in observed.items()}

    intact = State(INTACT, apply(original, views), model_identities(original))
    runs = {regime: {INTACT: intact} for regime in REGIMES}
    for mask in sorted(set(components.values())):
        if mask not in eligible:
            for run in runs.values():
                run[mask] = intact
            continue
        refit = fit(inner, votes, components, mask)
        identities = model_identities(refit)
        masked = {i: observe(s, votes, components, mask) for i, s in cases.items()}
        runs["mask_only"][mask] = State(INTACT, apply(original, masked), intact.identities)
        runs["train_only"][mask] = State(mask, apply(refit, views), identities)
        runs["joint"][mask] = State(mask, apply(refit, masked), identities)
    return runs


def sparse_joint(states: Mapping[str, State]) -> dict[str, dict[str, Decisions]]:
    """R119 stores only eligible masks and case deltas, including route changes."""
    ref = states[INTACT].cases
    return {mask: {i: row.actions for i, row in state.cases.items()
                   if mask == INTACT or row.actions != ref[i].actions}
            for mask, state in states.items() if mask == state.model}


def ledger(states: Mapping[str, State]) -> Report:
    """Losslessly encode all 96 states for the decision lock, retaining views."""
    ref = states[INTACT].cases
    return {mask: {"model": state.model,
                   "cases": {i: row for i, row in state.cases.items()
                             if mask == INTACT or row != ref[i]}}
            for mask, state in states.items()}


def answer_changes(panel: Mapping[str, Mapping[str, Mapping[str, State]]]) -> Report:
    """Three change bits vs intact in REGIMES order, matched by fold, item and mask."""
    patterns = {arm: Counter() for arm in ARMS}
    for fold, states in panel["joint"].items():
        for mask in states.keys() - {INTACT}:
            for i, ref in states[INTACT].cases.items():
                rows = [panel[k][fold][mask].cases[i].actions for k in REGIMES]
                for arm in ARMS:
                    bits = "".join("1" if r[arm][1] != ref.actions[arm][1] else "0" for r in rows)
                    patterns[arm][bits] += 1
    return {arm: dict(counts) for arm, counts in patterns.items()}


def compatible(record: Record) -> frozenset[str]:
    values = _answers(record.view.prefix, record.view.reply(record.route))
    return frozenset(rule for rule, y in zip(RULES, values) if y == record.answer)


def minimal_empty(sets: Sequence[frozenset[str]]) -> tuple[int, ...]:
    """One exclusion per rule suffices. Search smaller certificates first."""
    first: dict[frozenset[str], int] = {}
    for i, subset in enumerate(sets):
        first.setdefault(subset, i)
    if frozenset(RULES).intersection(*first):
        return ()
    for size in range(1, len(RULES) + 1):
        for group in combinations(first, size):
            if not frozenset(RULES).intersection(*group):
                return tuple(first[s] for s in group)
    raise ValueError("invalid old-rule universe")


def prefix_test(rows: Sequence[Record]) -> Report:
    """A and B on one fixed (fold, prefix), optionally pooled over masks."""
    by_sign: dict[int, Record] = {}
    counts: Counter[int] = Counter()
    choices: dict[frozenset[str], Record] = {}
    for row in rows:
        counts[row.answer] += 1
        by_sign.setdefault(row.answer, row)
        choices.setdefault(compatible(row), row)
    representatives = list(choices.values())
    return {"minority": min(counts[-1], counts[1]),
            "A": list(by_sign.values()) if len(by_sign) == 2 else [],
            "B": [representatives[i] for i in minimal_empty(list(choices))]}


def _witness(rows: Sequence[Record]) -> list[Report]:
    # The locked identity index stores both digests once per (panel, fold, model).
    return [dict(fold=r.fold, mask=r.mask, item=r.item, model=r.model, view=r.view,
                 route=r.route, answer=r.answer, compatible=sorted(compatible(r))) for r in rows]


def _prefix_groups(rows: Sequence[Record], pooled: bool) -> Report:
    groups: dict[tuple[str, Pair], list[Record]] = defaultdict(list)
    for r in rows:
        groups["all" if pooled else r.mask, r.view.prefix].append(r)
    failures = []
    for (mask, prefix), group in groups.items():
        x = prefix_test(group)
        if x["A"] or x["B"]:
            replies = {(r.view.reply(r.route), r.answer) for r in group}
            clash = len({t for t, _ in replies}) < len(replies)
            failures.append(dict(mask=mask, prefix=prefix, minority=x["minority"],
                                 opposite_on_same_reply=clash,
                                 A=_witness(x["A"]), B=_witness(x["B"])))
    return dict(groups=len(groups), failures=failures)


def route_test(rows: Sequence[Record], route: str) -> Report:
    """Count every opposite-answer pair once, with its multiplicity.

    Primary equality is executable equality for this arm. Compare deletion
    provenance and the entire P+R fit separately on the very same pairs.
    """
    cells: dict[tuple[Pair, Pair], list[Record]] = defaultdict(list)
    for r in rows:
        cells[r.view.prefix, r.view.reply(route)].append(r)
    totals = {field: dict.fromkeys(CATEGORIES, 0) for field in PAIR_FIELDS}
    witnesses: dict[str, list[Record]] = {}
    conflicts = []
    minority = 0
    for key, cell in cells.items():
        n = sum(r.answer == -1 for r in cell)
        if n == 0 or n == len(cell):
            continue
        minority += min(n, len(cell) - n)
        examples: dict[tuple, Record] = {}
        counts: Counter[tuple] = Counter()
        for r in cell:
            bucket = (r.answer, r.view, r.executable_sha256, (r.fold, r.model), r.full_pr_fit_sha256)
            examples.setdefault(bucket, r)
            counts[bucket] += 1
        negatives = [k for k in counts if k[0] == -1]
        positives = [k for k in counts if k[0] == 1]
        counts_by_identity = {field: Counter() for field in PAIR_FIELDS}
        proofs = {}
        deletion_proofs = {}
        for left, right in product(negatives, positives):
            offset = 2 * (left[1] != right[1])
            multiplicity = counts[left] * counts[right]
            for index, field in enumerate(PAIR_FIELDS, 2):
                tag = CATEGORIES[offset + (left[index] != right[index])]
                counts_by_identity[field][tag] += multiplicity
                if field == "pairs" and tag not in proofs:
                    proof = [examples[left], examples[right]]
                    witnesses.setdefault(tag, proof)
                    proofs[tag] = _witness(proof)
                if field == "pairs_by_deletion_provenance" and tag not in deletion_proofs:
                    deletion_proofs[tag] = _witness([examples[left], examples[right]])
        for field, by_class in counts_by_identity.items():
            if sum(by_class.values()) != n * (len(cell) - n):
                raise ValueError("incomplete route classification")
            for tag, number in by_class.items():
                totals[field][tag] += number
        conflicts.append(dict(key=key, negative=n, positive=len(cell) - n,
                              **counts_by_identity, witnesses=proofs,
                              witnesses_by_deletion_provenance=deletion_proofs))
    return dict(keys=len(cells), conflicts=len(conflicts), minority=minority,
                **totals, witnesses=witnesses, cells=conflicts)


def _routes(rows: Sequence[Record]) -> Report:
    result = {}
    for route in ROUTES:
        test = route_test(rows, route)
        if any(test[field][CATEGORIES[0]] for field in PAIR_FIELDS):
            raise ValueError("identical fit and six-slot view gave opposite answers")
        # Per-cell certificates already include these examples with old rules.
        del test["witnesses"]
        result[route] = test
    return result


def _counts(groups: Sequence[Report]) -> Report:
    failures = [x for group in groups for x in group["failures"]]
    return dict(groups=sum(g["groups"] for g in groups),
                A=sum(bool(x["A"]) for x in failures),
                minority=sum(x["minority"] for x in failures),
                opposite_on_same_reply=sum(x["opposite_on_same_reply"] for x in failures),
                B=sum(bool(x["B"]) for x in failures))


def structural(folds: Mapping[str, Mapping[str, State]], arm: str) -> Report:
    """Panel-specific tests. No verdict argument or scoring callback."""
    all_rows = []
    details = {}
    for fold, states in folds.items():
        rows = [Record(fold, mask, i, state.model, case.view, *case.actions[arm],
                       state.identities.executable_sha256[arm], state.identities.full_pr_fit_sha256)
                for mask, state in states.items() for i, case in state.cases.items()]
        all_rows.extend(rows)
        details[fold] = dict(per_withdrawal=_prefix_groups(rows, False),
                             pooled=_prefix_groups(rows, True), routes=_routes(rows))
    intact = [r for r in all_rows if r.mask == INTACT]
    summary = {k: _counts([d[k] for d in details.values()])
               for k in ("per_withdrawal", "pooled")}
    summary["infeasible_folds"] = [f for f, d in details.items()
                                   if all(t["conflicts"] for t in d["routes"].values())]
    summary["conflicts"] = {k: sum(d["routes"][k]["conflicts"] for d in details.values())
                            for k in ROUTES}
    for field in PAIR_FIELDS:
        summary[field] = {tag: sum(t[field][tag] for d in details.values()
                                   for t in d["routes"].values()) for tag in CATEGORIES}
    return dict(summary=summary, folds=details,
                cross_fold={INTACT: _routes(intact), "all": _routes(all_rows)})


def _distribution(values: list[int]) -> Report:
    return dict(min=min(values), median=median(values), mean=sum(values) / len(values),
                sum=sum(values), max=max(values), wins=sum(v > 0 for v in values),
                losses=sum(v < 0 for v in values), ties=values.count(0))


def historical(folds: Report, labels: Mapping[str, int]) -> Report:
    """Stage 2 only. Expand the locked sparse ledger without any learner."""
    masks = sorted(next(iter(folds.values())))
    ids = sorted(labels)
    if any(type(y) is not int or y not in (-1, 0, 1) for y in labels.values()):
        raise ValueError("invalid verdict")
    outcomes: dict[str, dict[str, list[int]]] = {}
    scores = {}
    for mask in masks:
        actions = {}
        for states in folds.values():
            rows = states[INTACT]["cases"] | states[mask]["cases"]
            if actions.keys() & rows.keys():
                raise ValueError("overlapping folds")
            actions.update({i: row[1] for i, row in rows.items()})
        if actions.keys() != labels.keys():
            raise ValueError("verdict and case IDs differ")
        outcome = {a: [actions[i][a][1] for i in ids] for a in ARMS + FIXED}
        outcomes[mask] = outcome
        scores[mask] = {}
        for a, answers in outcome.items():
            signed = [x * labels[i] for i, x in zip(ids, answers)]
            scores[mask][a] = dict(wins=signed.count(1), losses=signed.count(-1),
                                    ties=signed.count(0))
    totals = {a: sum(s[a]["wins"] for s in scores.values()) for a in FIXED}
    best = [a for a in FIXED if totals[a] == max(totals.values())]
    comparisons = {}
    for a in ARMS:
        comparisons[a] = {}
        for other in dict.fromkeys(("parent", "sharedR", "PR", *best)):
            by_mask = {}
            for mask, values in outcomes.items():
                # Equal decisions and changed decisions on a neutral verdict
                # both tie on score. Keep R120's separate counts as well.
                moves = [x * labels[i] for i, x, y in zip(ids, values[a], values[other])
                         if x != y]
                wins, losses = moves.count(1), moves.count(-1)
                by_mask[mask] = dict(wins=wins, losses=losses, ties=len(ids) - wins - losses,
                                     same=len(ids) - len(moves), changed_ties=moves.count(0),
                                     delta=wins - losses)
            changes = [z for m, z in by_mask.items() if m != INTACT]
            comparisons[a][other] = dict(
                intact=by_mask[INTACT],
                withdrawals=_distribution([z["delta"] for z in changes]),
                paired_totals={k: sum(z[k] for z in changes)
                               for k in ("wins", "losses", "ties", "same", "changed_ties")},
                by_mask=by_mask)
    totals_by_arm = {
        arm: {k: sum(s[arm][k] for m, s in scores.items() if m != INTACT)
              for k in ("wins", "losses", "ties")} for arm in ARMS + FIXED
    }
    return dict(best_fixed=best, fixed_totals=totals, scores=scores,
                withdrawal_totals=totals_by_arm, comparisons=comparisons)
