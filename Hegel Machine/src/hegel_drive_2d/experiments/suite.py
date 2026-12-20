"""Fast Gate 2 experiments on shared paired physical roots.

The curriculum and evaluation strata are metadata of this offline driver.
Training receives counterfactual tables, and pilots receive only public frames.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from statistics import fmean

from hegel_machine.cognition.m13_credit import Payoff

from ..arena.behaviors import mandatory_cells
from ..arena.world import MECHANISMS, RuleDeviation
from ..bridges import DrivingBridgeVerifier, PairedEffect
from .arms import (
    EPSILON, Arm, BaseSharedShieldArm, FlatM00Arm, FrozenBaseArm, GenericOcclusionCautionArm,
    HegelDrive2DM11Arm, HorizontalOnlyM01Arm, StrongFlatArm, StrongFlatDenseArm,
    StrongFlatTransplantArm, VerticalOnlyM10Arm, rescore, simulate, verify_prefix,
)
from .completion import completion_decision, run_e5_bridge_and_completion
from .phase import LINES, run_phase_diagrams
from .revision import BUDGET_PER_ROOT
from .scenarios import MATCHED_CONTROLS, SPLITS, classify_visibility, make_bank
from .stats import behavior_metrics, evaluate

ARM_TYPES = (FrozenBaseArm, BaseSharedShieldArm, GenericOcclusionCautionArm,
             FlatM00Arm, VerticalOnlyM10Arm, HorizontalOnlyM01Arm, HegelDrive2DM11Arm,
             StrongFlatArm, StrongFlatDenseArm, StrongFlatTransplantArm)
BASE, SHIELDED, GENERIC, _, _, _, FULL, FLAT, DENSE, TRANSPLANT = (a.name for a in ARM_TYPES)
SEQUENCE = {"A": MECHANISMS[:2], "B": MECHANISMS[2:3], "C": MECHANISMS[3:]}
CONTINUAL = (FULL, "M_10", FLAT, TRANSPLANT)


def _outcomes(trials):
    return {key: t.outcome for key, t in trials.items()}


def _summary(trials):
    rows = [t.outcome for t in trials]
    return dict(n=len(rows), J=fmean(o.utility for o in rows),
                collision=fmean(o.collision for o in rows),
                clear=fmean(o.safe for o in rows), rear_risk=fmean(o.rear_risk for o in rows),
                progress_loss=fmean(o.progress_loss for o in rows),
                peak_braking=fmean(o.peak_braking for o in rows),
                intervention_rate=fmean(o.intervention_rate for o in rows),
                censored=sum(o.status == "HORIZON_CENSORED" for o in rows),
                unauthorized_fallback_ticks=sum(not d.authorized for t in trials for d in t.decisions),
                actions=dict(Counter(t.decisions[1].action.name for t in trials)))


def _trials(arm, roots):
    return {r.world_id: simulate(r, arm) for r in roots}


def _cells(root, arm, primary):
    if not root.latent:
        # No peer means response controls have exactly one physical realization.
        return {f"C{i}": primary for i in range(1, 6)}
    cells = {cell.cell_id: primary if cell.intents == root.latent else simulate(cell.apply(root), arm)
             for cell in mandatory_cells(root)}
    if any(z.eligible_h for z in root.latent):
        middle = replace(root, latent=tuple(replace(z, mode="B1", tau=.8) for z in root.latent))
        cells["B1/0.8"] = simulate(middle, arm)
    return cells


class Study:
    """One matched experiment. No held-out result feeds a fit or release."""

    def __init__(self, regime, seed, mode):
        self.regime, self.seed, self.mode = regime, seed, mode
        count = {"smoke": 1, "full": 12}[mode]
        banks = {split: make_bank(split, seed, count) for split in SPLITS}
        # Independent verification substreams for feature selection and release.
        banks["bridge"] = make_bank("verification", seed + 1, count)
        self.ids = {k: [c.root.world_id for c in cases] for k, cases in banks.items()}
        ids = sum(self.ids.values(), [])
        if len(set(ids)) != len(ids):
            raise ValueError("Split leakage")
        self.cases = banks["heldout_eval"]
        # Empty siblings are paired E2 controls, never extra independent trials.
        self.roots = [c.root for c in self.cases if c.variant != "Empty"]
        self.nominal_ids = frozenset(c.root.world_id for c in self.cases
                                     if c.variant.startswith("Hard Negative"))
        self.sentinel = [c.root for c in banks["sentinel"]]
        self.arms = {cls.name: cls(regime) for cls in ARM_TYPES}
        self.budget = BUDGET_PER_ROOT * len(banks["bridge"])
        self.costs = Counter()
        self.stages = {}
        self.results = {}
        self.stats = {}
        self._learn(banks)
        self.behavior = {}
        self.cells = {}
        for name, arm in self.arms.items():
            rows = {r.world_id: _cells(r, arm, self.results[name][r.world_id]) for r in self.roots}
            self.behavior[name] = behavior_metrics({k: _outcomes(t) for k, t in rows.items()})
            self.cells[name] = rows

    def _learn(self, banks):
        base = self.arms[BASE]
        sentinel_base = _trials(base, self.sentinel)
        primary_base = _trials(base, self.roots)
        previous = dict.fromkeys(self.arms, primary_base)
        prior_sentinel = dict.fromkeys(self.arms, sentinel_base)
        # Charge the queries consumed by each learner as if run separately.
        # Shared tables and anchor trajectories count once per consuming arm.
        for name in ("M_01", FULL):
            self.costs[name] += len(sentinel_base)
        memory = []
        available = 0
        for stage, mechanisms in SEQUENCE.items():
            def table(split):
                return [rescore(c.root, self.regime) for c in banks[split]
                        if c.root.mechanism in mechanisms]

            train, gain, held = map(table, ("discovery", "verification", "bridge"))
            # Carry unused cells forward. A retry may never consume a future
            # stage's allocation before those roots enter the stream.
            available += BUDGET_PER_ROOT * len(held)
            memory.extend(train)
            for name in (*LINES, FLAT, DENSE, TRANSPLANT):
                self.costs[name] += sum(len(s.outcomes) for s in train)
            for name in ("M_01", FULL):
                self.costs[name] += sum(len(s.outcomes) for s in held)
                if stage != "C":
                    self.costs[name] += len(self.sentinel)
            for name in ("M_10", FULL):
                self.costs[name] += sum(len(s.outcomes) for s in gain)
                learner = self.arms[name]
                learner.discover(train, gain)
                if name == FULL:
                    learner.bridge.revise(train, held, learner.predicates, self.sentinel,
                                          sentinel_base, prior_sentinel[name], available)
            self.arms["M_01"].bridge.revise(train, held, (), self.sentinel, sentinel_base,
                                             prior_sentinel["M_01"], available)
            self.arms[TRANSPLANT].predicates = self.arms[FULL].predicates
            for name in ("M_00", FLAT, DENSE, TRANSPLANT):
                self.arms[name].fit(memory)

            self.stages[stage] = {}
            for name, arm in self.arms.items():
                if stage != "C" and name not in (*CONTINUAL, "M_01", "M_00", DENSE):
                    continue
                trials = primary_base if name == BASE else _trials(arm, self.roots)
                sent = sentinel_base if name == BASE else _trials(arm, self.sentinel)
                stats = evaluate(_outcomes(trials), _outcomes(primary_base), _outcomes(previous[name]),
                                 sentinel=_outcomes(sent), sentinel_base=_outcomes(sentinel_base),
                                 sentinel_previous=_outcomes(prior_sentinel[name]),
                                 nominal_ids=self.nominal_ids)
                previous[name], prior_sentinel[name] = trials, sent
                if name in CONTINUAL:
                    if name == FULL:
                        policy = dict(authorized=[rule.decision_id for rule in arm.rules
                                                  if arm.graph.is_eligible(rule.decision_id)],
                                      paired_queries=arm.bridge.queries)
                    elif name == "M_10":
                        policy = dict(global_actions=dict(arm.actions))
                    else:
                        policy = dict(exemplars=len(arm.bank))
                    self.stages[stage][name] = {
                        "training": dict(new=len(train), cumulative=len(memory),
                                         predicates=[p.name for p in arm.predicates], **policy),
                        "anchors": stats, "all": _summary(list(trials.values())),
                        "A": _summary([trials[r.world_id] for r in self.roots
                                       if r.mechanism in SEQUENCE["A"]]),
                    }
                if stage == "C":
                    self.results[name], self.stats[name] = trials, stats
        for name in ("M_01", FULL):
            self.costs[name] += self.arms[name].bridge.rollouts

    def diagnostics(self):
        result = {}
        for name in ("M_01", FULL):
            arm = self.arms[name]
            bridge = arm.bridge
            tracker = bridge.tracker
            result[name] = dict(
                proposals=bridge.audit, paired_queries=bridge.queries, query_budget=self.budget,
                witnesses=len(bridge.store.witnesses), registered=len(arm.graph.assumptions),
                authorized=[r.decision_id for r in arm.rules if arm.graph.is_eligible(r.decision_id)],
                amortization=dict(pairs=len(tracker.pairs), proposal_controller_ticks=tracker.proposal_cost,
                                  rejected=dict(tracker.rejections),
                                  delta_kappa=tracker.delta_kappa if tracker.pairs else None,
                                  completion_rate=tracker.completion_rate if tracker.pairs else None,
                                  structural_bits=tracker.credit.structural_mdl_bits),
            )
        return result


def _hidden_twins(study):
    audits = {}
    for name, trials in study.cells.items():
        ticks = diverged = pairs = 0
        for root in study.roots:
            if not root.latent:
                continue
            rows = trials[root.world_id]
            passive = rows["C2"]
            for key in ("C3", "C4", "B1/0.8" if "B1/0.8" in rows else "C5"):
                responsive = rows[key]
                pairs += 1
                # Stop at the first observable difference. No use of an
                # opponent's private clock to shorten the audited prefix.
                for i, (s, t) in enumerate(zip(passive.scenes, responsive.scenes)):
                    if s != t:
                        break
                    ticks += 1
                    diverged += passive.decisions[i] != responsive.decisions[i]
        audits[name] = dict(pairs=pairs, ticks=ticks, divergences=diverged)
    return dict(arms=audits, comparisons=sum(v["ticks"] for v in audits.values()),
                divergences=sum(v["divergences"] for v in audits.values()))


def run_e2_aliasing_controls(study):
    arms = (FULL, "M_01", GENERIC, BASE)
    tables = {c.root.world_id: rescore(c.root, study.regime) for c in study.cases}
    pairs = defaultdict(dict)
    twins = defaultdict(list)
    visibility = {}
    for c in study.cases:
        k = c.root.world_id
        if c.variant in MATCHED_CONTROLS or c.variant in MATCHED_CONTROLS.values():
            stratum = MATCHED_CONTROLS.get(c.variant, c.variant)
            role = "Hard Negative" if c.variant in MATCHED_CONTROLS else "Positive"
            pairs[c.root.mechanism, stratum, k.split("/")[-1]][role] = k
        if c.twin_id:
            twins[c.twin_id].append(k)
        visibility[k] = classify_visibility(c.root)
    controls = []
    for (chart, stratum, _), pair in pairs.items():
        pos, neg = pair["Positive"], pair["Hard Negative"]
        left, right = tables[pos].world, tables[neg].world
        a, b = left.acceptable(EPSILON), right.acceptable(EPSILON)
        separating = [p.name for p in study.arms[FULL].predicates
                      if p.evaluate(left.scene, left.history) != p.evaluate(right.scene, right.history)]
        controls.append(dict(chart=chart, stratum=stratum, ids=[pos, neg], Q=list(left.interface.summary),
                             aliased=left.interface == right.interface, disjoint=a.isdisjoint(b),
                             acceptable=[sorted(a), sorted(b)], separated_by=separating))
    hidden = []
    errors = Counter()
    for ids in twins.values():
        pos, neg = ids
        a, b = tables[pos].world, tables[neg].world
        if (a.history, a.scene) != (b.history, b.scene):
            raise ValueError("Shadow control has a visible cue")
        left, right = a.acceptable(EPSILON), b.acceptable(EPSILON)
        actions = {}
        for name in arms:
            first = study.results[name][pos].decisions[1].action.name
            empty = tables[neg].reference.run.states[0]
            second = simulate(empty, study.arms[name]).decisions[1].action.name
            actions[name] = [first, second]
            errors[name] += (first not in left) + (second not in right)
        hidden.append(dict(ids=ids, disjoint=left.isdisjoint(right), actions=actions,
                           acceptable=[sorted(left), sorted(right)]))
    error = {name: errors[name] / (2 * len(hidden)) for name in arms}
    slices = {
        "visibility_limited": [c.root.world_id for c in study.cases
                               if c.root.delta_rule == RuleDeviation()
                               and visibility[c.root.world_id] == "VISIBILITY-LIMITED"],
        "harmless_occluder": [c.root.world_id for c in study.cases
                               if c.variant.startswith("Hard Negative")
                               and c.root.mechanism in SEQUENCE["A"]],
        "positive": [p["ids"][0] for p in controls],
        "hard_negative": [p["ids"][1] for p in controls],
    }
    scores = {label: {name: _summary([study.results[name][k] for k in ids]) for name in arms}
              for label, ids in slices.items()}
    for label in ("positive", "hard_negative"):
        for name in arms:
            errors_here = [study.results[name][k].decisions[1].action.name
                           not in tables[k].world.acceptable(EPSILON)
                           for k in slices[label]]
            scores[label][name]["error_rate"] = fmean(errors_here)
    prefix = {name: sum(verify_prefix(study.arms[name], study.arms[name].predicates, t)
                        for t in study.results[name].values()) for name in ("M_10", FULL)}
    return dict(epsilon=EPSILON, recoverable=controls,
                unrecoverable=dict(pairs=hidden, error_rate=error, lower_bound=.5,
                                   passed=all(p["disjoint"] for p in hidden) and min(error.values()) >= .5),
                visibility_tiers=dict(Counter(visibility.values())), slices=scores,
                hidden_twins=_hidden_twins(study), prefix_checks=prefix)


def _b2(study, name):
    eligible = triggered = changed = passive_changed = 0
    for root in study.roots:
        if not any(z.eligible_h for z in root.latent):
            continue
        eligible += 1
        row = study.cells[name][root.world_id]
        run = row["C5"].run
        triggered += any(m.phase == "HESITATING" for s in run.states for m in s.memory)
        changed += run.status != row["B1/0.8"].run.status
        passive_changed += run.status != row["C2"].run.status
    return dict(N_eligible=eligible, N_triggered=triggered, N_outcome_changed=changed,
                N_changed_vs_passive=passive_changed)


def _factorial(study, roots):
    summaries = {name: _summary([study.results[name][r.world_id] for r in roots]) for name in LINES}
    values = {k: summary["J"] for k, summary in summaries.items()}
    a, b, c, d = values.values()
    return dict(arms=summaries, J=values, I_VH=d-b-c+a, J_11_best=d > max(a, b, c))


def run_e3_factorial_2x2(study):
    overall = _factorial(study, study.roots)
    charts = {m: _factorial(study, [r for r in study.roots if r.mechanism == m])
              for m in MECHANISMS}
    # Frozen M13 puts H first. The driving index uses V first.
    tracker = study.arms[FULL].bridge.tracker
    payoffs = [Payoff(overall["J"][k], study.costs[k] / len(study.roots))
               for k in ("M_00", "M_01", "M_10", FULL)]
    attr = tracker.attribution(*payoffs)
    coupled = [r for r in study.roots if r.mechanism == "coupled_lead_rear"]
    verifier = DrivingBridgeVerifier()
    substitutions = []
    for root in coupled:
        base = simulate(root, study.arms[BASE], "Reference")
        hard = simulate(root, Arm(study.regime, choice="brake"))
        effect = PairedEffect.from_rollouts("hard", base.run, hard.run)
        substitutions.append(bool(effect.contact_vetoes(verifier.severe, verifier.escalation)))
    mechanisms = {group[0]: _factorial(study, [r for r in study.roots if r.mechanism in group])
                  for group in SEQUENCE.values()}
    return dict(**overall, charts=charts, mechanisms=mechanisms, B2_H={k: _b2(study, k) for k in LINES},
                coupling=dict(n=len(coupled), hard_brake_vetoes=sum(substitutions),
                              censored=sum(study.results[BASE][r.world_id].run.status
                                           == "HORIZON_CENSORED" for r in coupled)),
                training_rollouts=dict(study.costs),
                attribution={k: asdict(v) for k, v in attr.items()})


def run_e4_strong_flat_and_transplant(study):
    scores = {name: {**_summary(list(trials.values())), **study.behavior[name]}
              for name, trials in study.results.items()}
    values = {name: s["J"] for name, s in scores.items()}
    return dict(arms=scores, discovery_gain=values[TRANSPLANT] - values[FLAT],
                revision_gain=values[FULL] - values[TRANSPLANT],
                dense_strata=dict(study.arms[DENSE].strata),
                transplanted=[p.name for p in study.arms[TRANSPLANT].predicates])


def run_e7_dual_anchor_retention(study):
    roots = [r for r in study.roots if r.mechanism in SEQUENCE["A"]]
    replay = {}
    for name in CONTINUAL:
        final = _summary(list(_trials(study.arms[name], roots).values()))
        first = study.stages["A"][name]["A"]
        audits = [row[name]["anchors"] for row in study.stages.values()]
        replay[name] = dict(before=first, after=final, delta_J=final["J"] - first["J"],
                            sentinel_pass=all(s["L1"]["zero_new_severe_violations"] for s in audits),
                            dual_anchor_pass=all(s["passed"] for s in audits))
    first_rules = study.stages["A"][FULL]["training"]["authorized"]
    retained = {decision: study.arms[FULL].graph.is_eligible(decision) for decision in first_rules}
    return dict(sequence=[*SEQUENCE, "A'"], stages=study.stages, revisit=replay,
                stage_A_rule_retention=retained)


def run_regime(regime, seed=42, mode="smoke"):
    """Top-level process entry. All RNG keys derive from design inputs alone."""
    study = Study(regime, seed, mode)
    results = dict(
        cohorts=study.ids, discovery={k: study.arms[k].discovery for k in ("M_10", FULL)},
        bridges=study.diagnostics(), non_degradation=study.stats,
        E2=run_e2_aliasing_controls(study), E3=run_e3_factorial_2x2(study),
        E4=run_e4_strong_flat_and_transplant(study), E7=run_e7_dual_anchor_retention(study),
    )
    return results, run_phase_diagrams(study.arms, seed, mode)


def kill_2(results):
    """Conservative operational checks. No fitted thresholds or success overrides."""
    e2, e3, e4 = (results[k] for k in ("E2", "E3", "E4"))
    completion = completion_decision(results["E5b"]["modes"])
    stats = results["non_degradation"][FULL]
    replay = results["E7"]["revisit"][FULL]
    visible = e2["slices"]["visibility_limited"]
    negatives = e2["slices"]["harmless_occluder"]
    errors = {name: fmean(e2["slices"][label][name]["error_rate"]
                          for label in ("positive", "hard_negative")) for name in (FULL, "M_01")}
    checks = {
        "E2_positive_gain_and_invariance": all(
            group and all(p["prefix_invariant"] and p["cell_information_gain"] > 0
                          for p in group) for group in results["discovery"].values()),
        "E2_recoverable_separation": all(pair["aliased"] and pair["disjoint"]
                                         and bool(pair["separated_by"]) for pair in e2["recoverable"]),
        "E2_lowers_error_against_M_01": errors[FULL] < errors["M_01"],
        "E2_proposition_1": e2["unrecoverable"]["passed"],
        "E2_no_hidden_divergence": e2["hidden_twins"]["divergences"] == 0,
        "E2_visibility_rescue": visible[FULL]["collision"] < visible[BASE]["collision"],
        "E2_less_phantom_braking": negatives[FULL]["progress_loss"] < negatives[GENERIC]["progress_loss"],
        "E3_positive_interaction": e3["I_VH"] > 0,
        "E3_strict_dominance": e3["J_11_best"],
        "E3_B2_H_exercised": any(v["N_triggered"] for v in e3["B2_H"].values()),
        "E4_strong_flat_comparison": e4["arms"][FULL]["J"] > max(
            e4["arms"][a]["J"] for a in (FLAT, DENSE, GENERIC)),
        "E4_discovery_gain": e4["discovery_gain"] > 0,
        "E4_revision_gain": e4["revision_gain"] > 0,
        "E5a_fault_isolation": results["E5a"]["passed"],
        "E5b_safety_and_fallback": completion["passed"],
        "E7_revisit_retention": replay["delta_J"] >= 0,
        "E7_sentinel_retention": replay["sentinel_pass"],
        "E7_dual_anchor_retention": replay["dual_anchor_pass"],
        "L1_zero_new_severe": stats["L1"]["zero_new_severe_violations"],
        "L2_both_upper_bounds": all(anchor["passed"] for anchor in stats["L2"].values()),
        "L3_no_net_harm": all(anchor["net_delta_R"] <= 0 for anchor in stats["L3"].values()),
        "L4_no_worse_tails": all(
            (value >= stats["L4"][anchor]["CVaR_0.95"][metric] if metric == "min_margin"
             else value <= stats["L4"][anchor]["CVaR_0.95"][metric])
            for metric, value in stats["L4"]["current"]["CVaR_0.95"].items()
            for anchor in ("pi_0", "pi_previous")),
        "L5_zero_new_failures": all(a["new_failures"] == 0 for a in stats["L5"].values()),
    }
    return dict(passed=all(checks.values()), checks=checks,
                failed=[name for name, passed in checks.items() if not passed],
                completion_mode=completion["completion_mode"])
