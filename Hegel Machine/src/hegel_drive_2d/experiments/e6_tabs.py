"""Dev-only E6 discovery, episode cross-fitting and frozen confirmation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from json import dumps

from ..bridges import ObservationState
from .arms import FrozenBaseArm, StrongFlatArm
from .e6_bilibili import DELTAS, DEV, STATES, TEST, TIERS, Event, check_disjoint
from .e6_bridges import policy_metrics, policy_outcomes
from .e6_policies import check_frozen, fit_policies
from .e6_shooting import Donor, discover

BASE, FLAT = FrozenBaseArm.name, StrongFlatArm.name
SELECTION = dict(A="SELECT_ARM_A_FORWARD_PERTURB", B="SELECT_ARM_B_FORWARD_TERMINAL",
                 C="SELECT_ARM_C_TABS")
REGIMES = ("A1", "A2")
SLICES = dict(terminal_state=STATES, visibility_tier=TIERS, delta_rule=DELTAS)
TIE_MARGIN = 1e-12


def digest(value):
    return sha256(dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def select_arm(scores):
    """Maximize paired A1 M_11 rescue minus harm. Ties prefer A, then B."""
    a, b, c = (scores[k] for k in "ABC")
    if None in (a, b, c):
        return None
    if a + TIE_MARGIN >= max(b, c):
        return "A"
    if b + TIE_MARGIN >= c:
        return "B"
    return "C"


def _donors(dev):
    if any(e.row["split"] != DEV for e in dev):
        raise ValueError("Discovery requires Dev-E6 only")
    donors = []
    for e in dev:
        r = e.row
        if r["resolved"]:
            if (not e.roots or r["obs_state"] != ObservationState.COMPATIBLE_SET_AVAILABLE.value
                    or not all(r[k] for k in ("b_obs", "b_do", "b_exec"))
                    or r["prior_sensitive"] is not False or r["safety_veto"]):
                raise ValueError("Invalid prospective donor")
            donors.append(Donor(r["record_id"], r["event_id"], r["split_group"], r["episode"], e.roots))
    return tuple(donors)


def _predict(events, frozen, cache, names=None):
    """Reuse only identical frozen controllers on the same natural event."""
    models, manifest = frozen
    check_frozen(models, manifest)
    results = {}
    for name in names or models:
        key = digest(manifest["models"][name])
        outcomes = results[name] = {}
        for event in events:
            record = event.row["record_id"]
            if (key, record) not in cache:
                cache[key, record] = policy_outcomes(event.roots, models[name])
            outcomes[record] = cache[key, record]
    check_frozen(models, manifest)
    return results


def _metrics(outcomes, rows):
    ids = [r["record_id"] for r in rows]
    banks = {name: {k: values[k] for k in ids} for name, values in outcomes.items()}
    return {name: policy_metrics(bank, banks[BASE], denominator=len(ids))
            for name, bank in banks.items()}


def _cross_fit(dev, accepted, episodes, cache):
    """Never train a Dev score on descendants of its own episode."""
    order = sorted({e.row["episode"] for e in dev}, key=lambda i: digest(["score", i]))
    names = (BASE, FLAT, "M_11")
    outcomes = {k: {} for k in names}
    folds = []
    for held in (set(order[::2]), set(order[1::2])):
        validation = [e for e in dev if e.row["episode"] in held]
        if not validation:
            continue
        training = tuple(r for r in accepted if int(r.world_id.split("/")[1]) not in held)
        models = fit_policies(training, "A1", episodes=tuple(ep for ep in episodes if ep not in held))
        folds.append(dict(held_episodes=sorted(held), training=len(training),
                          freeze_sha256=models[1]["sha256"]))
        for name, rows in _predict(validation, models, cache, names).items():
            outcomes[name].update(rows)
    stats = _metrics(outcomes, [e.row for e in dev])
    for row in stats.values():
        row["net_safety"] = row["R_rescue"] - row["R_harm"] if row["n_evaluated"] else None
    return stats, folds


@dataclass
class FrozenStudy:
    report: dict
    timing: dict
    policies: dict

    def seal(self):
        return dict(selection=self.report["decision"], training_ids=self.report["training_ids"],
                    ablation_sha256=digest(self.report),
                    regimes={k: manifest for k, (_, manifest) in self.policies.items()})


def ablate(dev: tuple[Event, ...], *, seed: int, quota: int, cache=None):
    """Select on all Dev clips. Only triple-bridge donors can produce shots."""
    cache = {} if cache is None else cache
    donors = _donors(dev)
    episodes = tuple(sorted({d.episode for d in donors}))
    allowed = frozenset(e.row["record_id"] for e in dev)
    accepted, arms, timing = {}, {}, {}
    for arm in "ABC":
        accepted[arm], report, timing[arm] = discover(
            donors, arm=arm, seed=seed, quota=quota, dev_ids=allowed)
        scores, folds = _cross_fit(dev, accepted[arm], episodes, cache)
        arms[arm] = dict(report, dev=scores, score_folds=folds)
    budgets = {(r["proposals"], r["simulation_budget"], r["quota"], tuple(r["per_chart"]))
               for r in arms.values()}
    if len(budgets) != 1 or arms["B"]["design"] != arms["C"]["design"]:
        raise ValueError("Unmatched discovery budget or terminal tube")
    scores = {k: v["dev"]["M_11"]["net_safety"] for k, v in arms.items()}
    delta = scores["C"] - scores["B"] if None not in scores.values() else None
    selected = select_arm(scores)
    policies = {r: fit_policies(accepted.get(selected, ()), r, episodes=episodes) for r in REGIMES}
    status = ("NO_RESOLVED_DONORS" if not donors else
              "NO_EVALUABLE_PAIRS" if selected is None else
              "NO_ACCEPTED_SHOTS" if not any(accepted.values()) else "SCORED")
    report = dict(training_ids=sorted(allowed), donors=[d.record_id for d in donors],
                  n_real=len(donors), arms=arms, scores=scores, Delta_TABS=delta,
                  criterion="A1 M_11 cross-fitted net safety", tie_margin=TIE_MARGIN,
                  decision=SELECTION.get(selected, "INCONCLUSIVE"), selected_arm=selected,
                  status=status)
    return FrozenStudy(report, timing, policies)


def partitions(dev, test):
    """Auxiliary folds use Dev-only teachers and sealed Test endpoints."""
    all_rows = [*dev, *test]
    check_disjoint(dev, test)
    yield "Cross-Episode", dev, test
    counts = Counter(r["scene_mechanism"] for r in all_rows)
    for m, n in sorted(counts.items()):
        if n >= 7:
            excluded = {r["episode"] for r in all_rows if r["scene_mechanism"] == m}
            train = [r for r in dev if r["episode"] not in excluded]
            held = [r for r in test if r["scene_mechanism"] == m]
            yield f"Cross-Mechanism/{m}", train, held
    episodes = sorted({r["episode"] for r in all_rows})
    cutoff = episodes[len(episodes)//2]
    yield "Cross-Time", [r for r in dev if r["episode"] < cutoff], [
        r for r in test if r["episode"] >= cutoff]


def freeze(dev, test_headers, *, seed, quota, auxiliary=True):
    """Complete every fold, including discovery selection, before Test extraction."""
    studies, manifest, cache = {}, {}, {}
    for name, train, held in partitions([e.row for e in dev], test_headers):
        if not auxiliary and name != "Cross-Episode":
            continue
        ids = {r["record_id"] for r in train}
        study = ablate(tuple(e for e in dev if e.row["record_id"] in ids),
                       seed=seed, quota=quota, cache=cache)
        studies[name] = study
        manifest[name] = dict(study.seal(), test_ids=sorted(r["record_id"] for r in held))
    return studies, manifest


def confirm(test, studies, manifest, *, shard_ids=None):
    """Use one fixed policy pass per model and event. No fitting API is called."""
    if any(e.row["split"] != TEST for e in test):
        raise ValueError("Confirmation requires sealed Test-Real events")
    events = {e.row["record_id"]: e for e in test}
    expected = set(manifest["Cross-Episode"]["test_ids"])
    if shard_ids is not None:
        expected &= shard_ids
    if len(events) != len(test) or events.keys() != expected:
        raise ValueError("Test-Real cohort changed after freezing")
    cache, results = {}, {}
    for name, study in studies.items():
        seal = manifest[name]
        if dict(study.seal(), test_ids=seal["test_ids"]) != seal:
            raise ValueError("Discovery changed after freezing")
        held = [events[k] for k in seal["test_ids"] if k in events]
        rows = [e.row for e in held]
        regimes = {}
        for regime, policies in study.policies.items():
            outcomes = _predict(held, policies, cache)
            report = dict(all=_metrics(outcomes, rows))
            if name == "Cross-Episode":
                report["slices"] = {
                    field: {value: _metrics(outcomes, [r for r in rows if r[field] == value])
                            for value in values} for field, values in SLICES.items()}
            regimes[regime] = report
        results[name] = dict(n_train=len(study.report["training_ids"]), n_test=len(rows),
                             n_real=study.report["n_real"], selection=study.report["decision"],
                             status=study.report["status"], regimes=regimes)
    return results
