"""Training-only, delayed tests of a proposed method's applicability.

A successful local fit and its next supported return are different observations.
These judgments concern a pair of frozen programs. They never authorize dispatch.
"""
from dataclasses import dataclass
from typing import Mapping

from .guard_support import check_witnessed_support
from .types import EpisodePublicView, canonical_sha256


def comparable(origin, later):
    return (origin.step_idx < later.step_idx and origin.track_name == later.track_name
            and origin.suite_name == later.suite_name
            and bool(origin.public_train_cases and later.public_train_cases)
            and origin.observation_digests().isdisjoint(later.observation_digests())
            and check_witnessed_support(origin.observable_contexts, later.observable_contexts))


def _verdict(v):
    return dict(completed=v.completed, failures=v.failure_signatures, safe=v.safety_verified,
                unavailable=bool(v.is_infra_error or v.failure_category or v.safe_abstention
                                 or v.abstained_cases))


def comparison(view, raw, revised):
    if not view.public_train_cases:
        raise ValueError("no labeled training batch")
    left, right = (_verdict(view.public_verifier(p)) for p in (raw, revised))
    if left["unavailable"] or right["unavailable"]:
        winner = "unresolved"
    elif left["completed"] == right["completed"]:
        winner = "both" if left["completed"] else "neither"
    else:
        winner = "raw" if left["completed"] else "revised"
    return dict(step=view.step_idx, batch=view.input_digest(), raw=left, revised=right, winner=winner)


def predict(prior, motion):
    """Independent rival forecasts. None is a decision to defer judgment."""
    outcomes = {p["winner"] for p in prior}
    supported = outcomes & {"raw", "revised"}
    return dict(always="revised", never="raw", defer=None,
                motion="revised" if motion else "raw",
                novelty="raw" if prior else "revised",
                protect_history=("raw" if "raw" in outcomes else
                                 None if "unresolved" in outcomes else "revised"),
                require_witness=next(iter(supported)) if len(supported)==1 else None)


@dataclass(frozen=True)
class ReturnQuestion:
    origin: EpisodePublicView
    raw: Mapping[str, str]
    revised: Mapping[str, str]

    def freeze(self, past, motion):
        used = set(self.origin.observation_digests())
        prior = []
        for old in sorted(past, key=lambda x: x.step_idx):
            if old.step_idx >= self.origin.step_idx:
                raise ValueError("nonhistorical input")
            if comparable(old, self.origin) and used.isdisjoint(old.observation_digests()):
                used.update(old.observation_digests())
                prior.append(comparison(old, self.raw, self.revised))
        return dict(step=self.origin.step_idx, batch=self.origin.input_digest(),
                    raw=canonical_sha256(self.raw), revised=canonical_sha256(self.revised),
                    training_inputs=sorted(used), prior=prior, motion=motion,
                    forecasts=predict(prior, motion))

    def check(self, frozen, later):
        if (self.origin.input_digest()!=frozen["batch"] or self.origin.step_idx!=frozen["step"]
                or canonical_sha256(self.raw)!=frozen["raw"]
                or canonical_sha256(self.revised)!=frozen["revised"]):
            raise ValueError("changed hypothesis or origin")
        for view in sorted(later, key=lambda x: x.step_idx):
            if (comparable(self.origin, view)
                    and view.observation_digests().isdisjoint(frozen["training_inputs"])):
                return comparison(view, self.raw, self.revised)
        return None


def method_forecasts(frozen):
    """Enumerate the atomic conditions that can reverse a local recommendation."""
    from .types import GuardClause, LogicalGuard, ObservableContext
    from .guard_support import evaluate_guard

    history = [record["winner"] for record in frozen["prior"]]
    yes, no = history.count("revised"), history.count("raw")
    measurements = dict(motion=frozen["motion"], novel=not history, support=yes>0,
                        conflict=no>0, support_majority=yes>no, opposition_majority=no>yes)
    context = ObservableContext.from_mappings(
        schema_signature="public-pair-v1", numeric={k:int(v) for k,v in measurements.items()})
    proposals = {"always": "revised", "never": "raw"}
    for name in sorted(measurements):
        for label in (0, 1):
            guard = LogicalGuard((GuardClause(name, "==", label),))
            proposals[("" if label else "not_")+name] = (
                "revised" if evaluate_guard(guard, context) else "raw")
    if "unresolved" in history:
        # A missing comparison cannot become evidence that there was no contradiction.
        proposals = {k:None for k in proposals}
    return proposals


def screen_methods(records):
    """Keep all consistent guards. Group correlated proposals on the same evidence."""
    groups = {}
    methods = None
    for row in records:
        current = set(row["rules"])
        if methods is None:
            methods = current
        if current != methods:
            raise ValueError("forecasts from different method banks")
        observation = row["actual"]
        if observation and observation["winner"] in ("raw","revised"):
            groups.setdefault((row["batch"], observation["batch"]), []).append(row)
    methods = sorted(methods or ())

    def outcome(rows, name):
        values = {r["rules"][name]==r["actual"]["winner"] for r in rows if r["rules"][name]}
        return ("abstain" if not values else "mixed" if len(values)>1 else
                "correct" if True in values else "incorrect")

    def survivors(data):
        return [name for name in methods if all(
            outcome(rows, name) in ("correct","abstain") for rows in data)]

    table = []
    for pair, rows in groups.items():
        left = survivors([values for k,values in groups.items() if k!=pair])
        votes = []
        for r in rows:
            choices = {r["rules"][name] for name in left}
            votes.append(next(iter(choices)) if len(choices)==1 else None)
        table.append(dict(pair=list(pair),programs=len(rows),winners=sorted({r["actual"]["winner"] for r in rows}),
                          rules={name:outcome(rows,name) for name in methods},other_groups_fit=left,
                          held_out_votes=votes))
    return dict(groups=table, compatible=survivors(groups.values()) if groups else [],
                lapsed=len(records)-sum(map(len,groups.values())))


def consensus(rules, bank):
    """A method disagreement asks for more evidence, never a default swap."""
    choices = {rules[name] for name in bank}
    return next(iter(choices)) if len(choices)==1 else None


def freeze_condition(source):
    """Recompute from public pairs. A missing or changed forecast cannot enter training."""
    rows = source["rows"]
    if not rows or any(r["rules"]!=method_forecasts(r) for r in rows):
        raise ValueError("source guard mismatch")
    fit = screen_methods(rows)
    if fit != source["summary"] or not fit["groups"]:
        raise ValueError("unverified source fit")
    return dict(rules=fit["compatible"], source=canonical_sha256(rows),
                decisive_groups=len(fit["groups"]))
