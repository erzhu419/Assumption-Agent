"""Opt-in inquiry over a reversible three-switch quote instrument.

The CEPR graph owns deployed versions. ResearchGraph carries outstanding
obligations. PhilosophicalForest carries the versioned premises for a return.
No experiment generator or private evaluator is imported by the researcher.
"""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import asdict, dataclass, replace
from itertools import combinations, permutations
from pathlib import Path
import sys

from ._agents import new_accountant
from .engine import HegelCEPREngine, SelectiveFlatArchiveAgent, _baseline_result, _public_contract
from .sandbox import SandboxBundle, SandboxError
from .scope_challenge import challenge, terms
from .premises import FlatEvidence, SupportPaths
from .identification import NEUTRAL, RULES, WORLDS, compatible, planner, posterior_weights, scopes, settings
from .suites import ComponentVerifier, QUEUE_COMPONENT, verification_scope
from .suites.rule_repo import _bind_public_verifier, _check_1b_sentinel, _feasible_twins
from .types import canonical_sha256

# This repo keeps the old cognitive library in a separate source tree.
_library = str(Path(__file__).resolve().parents[1] / "Hegel Machine" / "src")
if _library not in sys.path:
    sys.path.insert(0, _library)
from hegel_machine.cognition.language import Program
from hegel_machine.cognition.models import Observation, SearchBudget
from hegel_machine.cognition.probing import value_forecast_experiments
from hegel_machine.cognition.question_semantics import evaluate_decision_region
from hegel_machine.cognition.research_graph import ResearchGraph
from hegel_machine.cognition.research_methods import common_method_process_return
from hegel_machine.cognition.wormhole_forest import PhilosophicalForest


TRACK = "1B_pricing_compliance"
PROTOCOL = "anonymous-quote-v1"
MASKS = tuple(range(8))


@dataclass(frozen=True)
class Method:
    # Each weight applies to an individual guard of the given arity.
    mass: tuple[float, float, float] = (1., 1., 1.)
    prefix_arity: int | None = None
    policy: str = "risk"
    scope_weights: tuple[int, ...] = ()

    @property
    def digest(self):
        values = asdict(self)
        if not self.scope_weights:
            del values["scope_weights"]  # preserve the existing frozen identities
        return canonical_sha256(values)


def propose_methods(returns):
    """Abstract away field names, prices, wiring and program IDs."""
    returns = list(returns)
    outcomes, first = Counter(), set()
    for result in returns:
        if result["tests"]:
            opening = result["tests"][0]
            first.add((opening["logical"] if "logical" in opening else opening["physical"]).bit_count())
        if result["status"] != "admitted" or result["arity"] not in (0, 1, 2):
            continue
        outcomes[result["arity"]] += 1
    methods = [Method()]
    if outcomes:
        weights = tuple(1 + outcomes[k] / n for k, n in enumerate((1, 3, 3)))
        methods.append(Method(weights))
        methods.extend(Method(weights, width) for width in sorted(first))
    if any(r.get("challenge_scope") or r.get("reconstructed_from") for r in returns):
        # Keep the strong generic competitor and decouple the new step from
        # its empirical prior. A frozen pre-challenge study stays reproducible.
        methods.append(Method(policy="minimax"))
        methods.extend(Method(prefix_arity=k) for k in sorted(first))
    if returns and all("surviving" in r for r in returns):
        methods.extend((Method(policy="bound"), Method(policy="joint"),
                        Method(policy="joint", scope_weights=posterior_weights(returns, True)),
                        Method(policy="joint", scope_weights=posterior_weights(returns))))
    return list(dict.fromkeys(methods))


def process_score(rows):
    return (sum(r["status"] != "admitted" for r in rows),
            sum(r["steps"] for r in rows), sum(r["work"] for r in rows))


def select_method(trials):
    """Compare public returns on matched tasks before freezing for successors."""
    fixed, original = trials[0]
    for method, rows in trials:
        if any(r["method"] != method.digest or not r.get("pair") for r in rows):
            raise ValueError("method or pair provenance missing")
        if len({r["pair"] for r in rows}) != len(rows):
            raise ValueError("duplicate paired return")
    selected, best = fixed, original
    comparisons = []
    for method, rows in trials[1:]:
        if not original or len(rows) != len(original):
            raise ValueError("incomplete paired research")
        pairs = []
        for before, after in zip(original, rows):
            if (any(before[k] != after[k] for k in ("scope", "bank", "pair"))
                    or canonical_sha256(before["instrument"]) != canonical_sha256(after["instrument"])
                    or before.get("challenge_scope", False) != after.get("challenge_scope", False)):
                raise ValueError("unmatched research")
            def result(r):
                ok = r["status"] == "admitted"
                return dict(execution_complete=True, completed=ok, coverage=1,
                            quality=dict(loss=int(not ok), threshold=0),
                            costs=dict(observation_cost=r["steps"], compute_cost=r["work"]))
            pairs.append(common_method_process_return(dict(
                scope=before["scope"], source_refs=[canonical_sha256(r) for r in (before, after)],
                same_task=True, same_evaluation_contract=True, before=result(before), after=result(after))))
        comparisons.append(dict(method=asdict(method), score=process_score(rows), pairs=pairs))
        if process_score(rows) < process_score(best):
            selected, best = method, rows
    return selected, comparisons


class Unresolved(Exception):
    """A bounded scientific stop. Never count it as a completed prediction."""


def _compose(base, other, fields, *, clauses=None):
    """Split only changed functions. Keep both bodies and the original module API."""
    if clauses is None:
        clauses = (fields,) if fields else ()
    if not clauses:
        return dict(base)
    result = dict(base)
    for key in base:
        if base[key] == other[key]:
            continue
        old, alt = (ast.parse(program[key]) for program in (base, other))
        left, right = old.body[-1], alt.body[-1]
        if (not all(isinstance(f, ast.FunctionDef) for f in (left, right))
                or left.name != right.name or ast.dump(left.args) != ast.dump(right.args)
                or len(left.args.args) != 1 or ast.dump(ast.Module(old.body[:-1], []))
                != ast.dump(ast.Module(alt.body[:-1], []))):
            raise Unresolved("incompatible_interfaces")
        name = left.args.args[0].arg
        tests = [" and ".join(f"{name}.get({field!r}, False)" for field in clause)
                 for clause in clauses]
        guard = ast.parse(" or ".join(tests), mode="eval").body
        left.body = [ast.If(test=guard, body=right.body, orelse=left.body)]
        result[key] = ast.unparse(ast.fix_missing_locations(old)) + "\n"
    return result


def _physical(mask, wiring):
    return sum(1 << i for i, field in enumerate(wiring) if mask & (1 << field))


class QuestionSession:
    """Shared questions and versioned premises for opt-in offline studies."""

    def __init__(self, scope, *, flat=False):
        self.scope = scope
        self.flat = flat
        self.flat_answers = {}
        self.graph = ResearchGraph()
        self.forest = PhilosophicalForest()

    def _support_paths(self, key, refs):
        return [refs] if refs else []

    def _ask(self, key, question, **kwargs):
        if not self.flat:
            self.graph.add_question(key, question, **kwargs)

    def _require(self, key, deps):
        if not self.flat:
            self.graph.set_dependencies(key, deps)

    def _observe(self, key, features, value):
        if not self.flat:
            self.graph.supply_measurements([Observation(features, value)], question_id=key)

    def _answer(self, key, answer, layer, record):
        if self.flat:
            self.flat_answers[key] = answer
            return
        node = self.graph.nodes[key]
        if node not in self.graph.ready_questions([Observation({}, 0.)]):
            raise Unresolved("blocked_child")
        # Discrete answers encode a version space or measured coordinate, not a fitted scalar.
        node.answer = Program("const", value=float(answer))
        node.status = "answered"
        refs = [dict(node_id=d, version=self.forest.nodes[d]["version"]) for d in node.depends_on]
        paths = self._support_paths(key, refs)
        self.forest.register_node(node_id=key, tree_id=self.scope, layer_role=layer,
                                  question_spec={"id": key}, task_view={"scope": self.scope},
                                  observation_map=record, claim_contract={"answer": answer},
                                  support_paths=paths)

    def _read(self, key):
        if self.flat:
            return self.flat_answers[key]
        node = self.graph.nodes[key]
        if node.answer is None or key not in self.forest.nodes:
            raise Unresolved("missing_premise")
        return int(node.answer.value)


class Inquiry(QuestionSession):
    method_pair = None
    credit_rule = None

    def __init__(self, view, bank, method, *, remove=None, flat=False):
        super().__init__(view.input_digest(), flat=flat)
        self.port = view.probe_interface
        self.method = method
        self.remove = remove
        self.wires = list(permutations(range(3)))
        self.cases = []
        self.trace = dict(scope=self.scope, method=method.digest, bank=list(map(canonical_sha256, bank)),
                          tests=[], calibrations=[], work=0, steps=0, status="open")
        self.trace["paid"] = self.cases
        self.trace["instrument"] = [self.port.remaining, self.port.can_calibrate, self.port.available]
        self.locked = view.sentinel_components | {QUEUE_COMPONENT}
        self.bank = bank
        self._ask("scope", "Which executable explains the changed scope?")
        self.dependencies = []

    def _support_paths(self, key, refs):
        paths = [refs] if refs else []
        if key == "scope" and "physical" in self.trace and len(self.trace["surviving"]) == 1:
            self.support = SupportPaths(FlatEvidence(self.trace))
            paths = self.support.refs(8)
            for mask in MASKS:
                self.forest.register_node(node_id=f"setting-{mask}", tree_id=self.scope,
                    layer_role="mid", task_view={"scope": self.scope}, observation_map={"setting": mask},
                    claim_contract={"body": (self.trace["surviving"][0] >> mask) & 1},
                    support_paths=self.support.refs(mask))
        return paths

    def _bind(self, mask, parent):
        """Resolve the preimage only as far as needed for this intervention."""
        deps = [e["id"] for e in self.trace["calibrations"]]
        while True:
            choices = {_physical(mask, w) for w in self.wires}
            if len(choices) == 1:
                self._require(parent, deps)
                return choices.pop()
            if not self.port.can_calibrate:
                raise Unresolved("unidentified_wiring")
            if self.port.remaining < 3:
                raise Unresolved("budget_before_binding")
            # Choose the lamp minimizing remaining ambiguity in the parent action.
            def risk(i):
                return sum(len({_physical(mask, w) for w in self.wires if w[i] == value})
                           for value in range(3))
            i = min((i for i in range(3) if len({w[i] for w in self.wires}) > 1), key=risk)
            key = f"wire-{i}"
            self._ask(key, f"Which field does port {i} control?",
                                    required_measurements=("port",))
            deps.append(key)
            self._require(parent, deps)
            record = dict(id=key, port=i, alternatives=sorted({w[i] for w in self.wires}))
            self.trace["calibrations"].append(record)
            value = self.port.lamp(i)
            record["observed"] = value
            self._observe(key, {"port": i}, value)
            self._answer(key, value, "leaf", record)
            if self.remove == "wire":
                self.forest = self.forest.without_node_version(key, 1)
            field = self._read(key)
            self.wires = [w for w in self.wires if w[i] == field]
            if not self.wires:
                raise Unresolved("inconsistent_wiring")

    def _choose(self, live, predicted, guards):
        options = [m for m in self.port.available
                   if len({predicted[i][m] for i in live}) > 1
                   and (self.port.can_calibrate or len({_physical(m, w) for w in self.wires}) == 1)]
        if not options:
            raise Unresolved("indistinguishable_on_available_instrument")
        if self.method.policy == "ordered":
            return min(options)
        if self.method.policy == "minimax":
            return min(options, key=lambda m: max(Counter(predicted[i][m] for i in live).values()))
        prior = ([1.] * len(live) if "challenge" in self.trace
                 else [self.method.mass[len(guards[i])] for i in live])
        if self.method.prefix_arity and not self.cases:
            narrowed = [m for m in options if m.bit_count() == self.method.prefix_arity]
            options = narrowed or options
        # Risk is disagreement about executable outputs over ALL public settings.
        # Use categorical codes for exact invoices, with a per-setting one-hot embedding.
        labels = [sorted({predicted[i][m] for i in live}) for m in MASKS]
        reference = [[float(predicted[i][m] == label) for m in MASKS for label in labels[m]]
                     for i in live]
        panels = [dict(id=m, observation_cost=1,
                       predictions=[[float(labels[m].index(predicted[i][m]))] for i in live])
                  for m in options]
        valued = value_forecast_experiments(reference, panels,
                    weights=[w / sum(prior) for w in prior], noise_scale=1e-8,
                    budget=SearchBudget(100_000))
        self.trace["work"] += valued["compute_cost"]
        if valued["status"] != "valued":
            raise Unresolved(valued["status"])
        return valued["selected_experiment_id"]

    def _challenge(self, previous):
        """Reopen a seemingly settled scope if a composition could still disagree."""
        fields = self.port.fields
        readings = []
        # Re-evaluate only the two parent bodies on paid inputs. Never query the device here.
        models = [SandboxBundle(program) for program in self.bank]
        for row, event in zip(self.cases, self.trace["tests"]):
            bits = [i for i, model in enumerate(models)
                    if model.call("compliance_finalize", "quote_invoice", row["input"]) == row["expected"]]
            self.trace["work"] += len(models)
            readings.append((event["logical"], bits))
        audit = challenge(readings, self.port.available)
        self.trace["challenge"] = dict(audit, prior=previous)
        self._ask("composition", "Which recombinations also explain these exact readings?",
                  depends_on=self.dependencies)
        self._require("scope", ["composition"])
        self.dependencies = ["composition"]
        # This graph answer encodes the surviving rule IDs, not the 8-bit rules themselves.
        rules = audit["remaining"]
        self._answer("composition", (1 << len(rules)) - 1, "mid", audit)
        self._answer("scope", self._read("composition"), "root", audit)
        if not rules:
            raise Unresolved("outside_positive_scope_language")
        guards = [terms(rule, fields) for rule in rules]
        candidates = [_compose(*self.bank, (), clauses=g) for g in guards]
        return guards, candidates

    def _forecasts(self, candidates):
        predicted = []
        for candidate in candidates:
            bundle = SandboxBundle(candidate)
            predicted.append([canonical_sha256(bundle.call("compliance_finalize", "quote_invoice",
                                                          self.port.order(m))) for m in MASKS])
            self.trace["work"] += len(MASKS)
        return predicted

    def _probe(self, a, state, left, outputs, record, deps, parent):
        port = self.port
        is_wire = a >= 8
        key = f"wire-{a-8}" if is_wire else f"test-{len(record['tests'])}"
        key = ("method-" if parent != "scope" else "") + key
        self._ask(key, f"How does physical action {a} split the current explanations?",
                  required_measurements=("action",))
        deps.append(key)
        self._require(parent, deps)
        outcomes = range(3 if is_wire else 2)
        branches = {y: compatible(state, a, y) for y in outcomes}
        event = dict(id=key, action=a, forecasts={str(y): list(branch) for y, branch in branches.items()
                                                if branch}, left=left)
        record["physical"].append(event)
        if is_wire:
            value = port.lamp(a-8)
            event.update(port=a-8, observed=value)
            record["calibrations"].append(event)
        else:
            event["possible_masks"] = sorted(settings(state, a))
            observed = port.preview(a)
            event.update(physical=a, invoice=observed, observed=canonical_sha256(observed))
            record["tests"].append(event)
            if event["observed"] not in outputs:
                raise Unresolved("unexpected_body_output")
            value = outputs.index(event["observed"])
        event["value"] = value
        self._observe(key, {"action": a}, value)
        self._answer(key, value, "leaf" if is_wire else "mid", event)
        if self.remove == "wire" and is_wire and not self.flat:
            self.forest = self.forest.without_node_version(key, 1)
        return branches[self._read(key)]

    def _investigate_method(self, state, outputs):
        from .procedure_credit import contrast, informative
        pair = self.method_pair
        if self.method not in pair or self.trace["instrument"] != [6, True, tuple(MASKS)]:
            raise Unresolved("incomparable_method_contract")
        if self.credit_rule not in (None, "weak", "strict"):
            raise ValueError("unknown method credit rule")
        if self.credit_rule and not informative(pair,state,self.port.remaining-1,self.credit_rule=="strict"):
            self.trace["skipped_method_test"] = "same_credit_for_every_reachable_answer"
            return
        search = contrast(pair)
        record = dict(pair=[m.digest for m in pair], physical=[], tests=[], calibrations=[])
        deps = list(self.dependencies)
        self._ask("comparison", "Would a different procedure have resolved the scope?", depends_on=deps)
        while self.port.remaining > 1:
            left = self.port.remaining-1
            action = search.choose(state, left).action
            if action is None:
                break
            state = self._probe(action, state, left, outputs, record, deps, "comparison")
            if not state:
                raise Unresolved("inconsistent_method_evidence")
        answers = sorted({search.question[i] for i in state})
        self._answer("comparison", sum(1 << (v+1) for v in answers), "mid",
                     {"answers": answers, "methods": record["pair"]})
        code = self._read("comparison")
        record["answers"] = [j-1 for j in range(3) if code & (1 << j)]
        self.trace["method_question"] = record

    def _joint(self):
        """A preview may answer a physical question before its logical binding is known."""
        port = self.port
        if port.remaining < 2:
            raise Unresolved("budget_before_discrimination")
        bodies = self._forecasts(self.bank)
        if any(len(set(row)) != 1 for row in bodies) or bodies[0][0] == bodies[1][0]:
            raise Unresolved("nonseparable_body_forecasts")
        outputs = [row[0] for row in bodies]
        plan = planner(self.method.policy, self.method.scope_weights or NEUTRAL,
                       tuple(port.available), port.can_calibrate)
        state = plan.initial
        tape = []
        self.trace.update(physical=tape, body_predictions=outputs, surviving=sorted(scopes(state)))
        self.trace["paid"] = self.trace["tests"]
        while len(scopes(state)) > 1:
            left = port.remaining - 1
            if left <= 0:
                raise Unresolved("budget_before_discrimination")
            choice = plan.choose(state, left)
            self.trace["planner_states"] = plan.choose.cache_info().currsize
            a = choice.action
            if a is None:
                if self.method_pair is not None:
                    self._investigate_method(state, outputs)
                raise Unresolved("no_identifiable_continuation")
            state = self._probe(a, state, left, outputs, self.trace, self.dependencies, "scope")
            rules = sorted(scopes(state))
            self.trace["surviving"] = rules
            if not state:
                raise Unresolved("no_global_wiring")
            self._answer("scope", sum(1 << RULES.index(r) for r in rules), "root",
                         {"worlds": state, "bank": self.trace["bank"]})
        if self.remove == "test" and not self.flat:
            self.forest = self.forest.without_node_version("test-0", 1)
        rule = RULES[self._read("scope").bit_length() - 1]
        clauses = terms(rule, port.fields)
        candidate = _compose(*self.bank, (), clauses=clauses)
        # Input masks below are entailed replay checks. Only tape entries are observations.
        # Construct them from complete surviving worlds, never by mixing per-read bindings.
        self.trace["consistent_wirings"] = sorted({WORLDS[w][1] for w in state})
        self.trace["derived_checks"] = []
        for event in self.trace["tests"]:
            for mask in sorted(settings(state, event["action"])):
                self.cases.append(dict(input=port.order(mask), expected=event["invoice"]))
                self.trace["derived_checks"].append([event["id"], mask])
        if not self.cases:
            raise Unresolved("no_discriminating_witness")
        # Check the actual generated code against the whole public design before freezing.
        forecasts, = self._forecasts([candidate])
        if any(out != outputs[(rule >> mask) & 1] for mask, out in enumerate(forecasts)):
            raise Unresolved("implementation_mismatch")
        digest = canonical_sha256(candidate)
        guard = tuple(dict.fromkeys(k for c in clauses for k in c))
        self.trace.update(frozen=digest, clauses=clauses, guard=guard, arity=len(guard), rule=rule)
        check = port.confirm(digest)
        self.trace["check"] = check
        return candidate, check

    def resolve(self, *, challenge_scope=True):
        if self.method.policy == "withhold":
            raise Unresolved("no_acquisition")
        if len(self.bank) != 2:
            raise Unresolved("insufficient_verified_programs")
        if (self.bank[0].keys() != self.bank[1].keys()
                or any(k not in self.bank[0] or self.bank[0][k] != self.bank[1][k] for k in self.locked)):
            raise Unresolved("incompatible_protected_components")
        if self.method.policy in ("joint", "bound"):
            if not challenge_scope:
                raise Unresolved("positive_closure_required")
            return self._joint()
        guards = [g for k in range(3) for g in combinations(self.port.fields, k)]
        candidates = [_compose(*self.bank, g) for g in guards]
        ids = [canonical_sha256(c) for c in candidates]
        self.trace["proposals"] = dict(zip(ids, guards))
        predicted = self._forecasts(candidates)
        expanded = False
        live = list(range(len(candidates)))
        while True:
            ref = live[0] if live else 0
            region = evaluate_decision_region(dict(action_ref=ids[ref], output_contract={"fields": self.port.fields},
                compatible_candidate_refs=[ids[i] for i in live if predicted[i] == predicted[ref]]),
                [ids[i] for i in live])
            if (challenge_scope and self.cases and not expanded
                    and (region["stop_discrimination"] or not live)):
                guards, candidates = self._challenge([ids[i] for i in live])
                ids = [canonical_sha256(c) for c in candidates]
                self.trace["revisions"] = dict(zip(ids, guards))
                predicted = self._forecasts(candidates)
                live = [i for i in range(len(candidates)) if self._read("scope") & (1 << i)]
                expanded = True
                continue
            if not live:
                raise Unresolved("model_mismatch")
            if region["stop_discrimination"]:
                break
            if self.port.remaining < 2:
                raise Unresolved("budget_before_discrimination")
            mask = self._choose(live, predicted, guards)
            key = f"test-{len(self.cases)}"
            self._ask(key, f"Which programs survive logical intervention {mask}?",
                      required_measurements=("mask",))
            self.dependencies.append(key)
            self._require("scope", self.dependencies)
            physical = self._bind(mask, key)
            event = dict(id=key, logical=mask, physical=physical,
                         forecasts={ids[i]: predicted[i][mask] for i in live})
            self.trace["tests"].append(event)
            observed = self.port.preview(physical)
            self.cases.append({"input": self.port.order(mask), "expected": observed})
            event["observed"] = canonical_sha256(observed)
            answer = sum(1 << i for i in live if event["forecasts"][ids[i]] == event["observed"])
            event["survivors"] = [ids[i] for i in live if answer & (1 << i)]
            self._observe(key, {"mask": mask}, answer)
            self._answer(key, answer, "mid", event)
            kept = self._read(key)
            self._answer("scope", kept, "root",
                         {"retained": event["survivors"], "bank": self.trace["bank"]})
            live = [i for i in live if self._read("scope") & (1 << i)]
        if not self.cases:
            raise Unresolved("no_discriminating_witness")
        if len(live) > 1:
            raise Unresolved("indistinguishable_mechanisms")
        if self.remove == "test":
            self.forest = self.forest.without_node_version("test-0", 1)
        winner = self._read("scope").bit_length() - 1
        guard = guards[winner]
        if expanded:
            self.trace["clauses"] = guard
            guard = tuple(dict.fromkeys(field for clause in guard for field in clause))
        self.trace.update(frozen=ids[winner], arity=len(guard), guard=guard)
        confirmation = self.port.confirm(ids[winner])
        self.trace["check"] = confirmation
        return candidates[winner], confirmation


def _evidence(view, readings, check):
    train = tuple(readings)
    val = (check,)
    twins = _feasible_twins(TRACK, train)
    def checked(cases):
        return ComponentVerifier(_bind_public_verifier(TRACK, cases),
                                 next(iter(view.sentinel_components)), _check_1b_sentinel)
    return replace(view, public_train_cases=train, public_val_slices=val,
                   feasible_twin_cases=twins, twin_contexts=view.observable_contexts,
                   public_verifier=checked(train),
                   val_slice_verifier=checked(val),
                   twin_verifier=checked(twins), probe_interface=None)


class _WithInquiry:
    """Dispatch only on an explicit new instrument. Existing tracks are untouched."""
    method = Method()
    remove = None
    challenge_scope = True

    def learn_from_returns(self, sources, trials):
        """Accept only an exact, balanced test of the procedure family proposed from sources."""
        if not sources or not trials or not trials[0][1]:
            raise ValueError("missing public experience")
        source_scopes = {r["scope"] for r in sources}
        if [m for m, _ in trials] != propose_methods(sources):
            raise ValueError("incomplete method comparison")
        if any(r["scope"] in source_scopes for _, rows in trials for r in rows):
            raise ValueError("replayed a source as validation")
        if (any(r.get("challenge_scope", False) != self.challenge_scope for _, rows in trials for r in rows)
                or any(r.get("challenge_scope", False) != self.challenge_scope
                       and not (self.challenge_scope and r.get("reconstructed_from")) for r in sources)):
            raise ValueError("different research procedure")
        selected, comparisons = select_method(trials)
        self.method_history = [*getattr(self, "method_history", ()),
                               dict(parent=self.method.digest, selected=selected.digest,
                                    sources=[canonical_sha256(r) for r in sources],
                                    comparisons=comparisons)]
        self.method = selected
        return selected, comparisons

    def withdraw_premise(self, scope, node_id, version):
        """Withdraw the exact supporting version, retaining the original observations."""
        study = self.supported[scope]
        node = study.forest.nodes.get(node_id)
        if not node or node["version"] != version:
            return False
        study.forest = study.forest.without_node_version(node_id, version)
        if node_id in study.graph.nodes:
            if "release" in study.forest.nodes and node_id in study.dependencies:
                # Already released under an independent support path. The
                # pending graph drops the old premise without losing its audit trail.
                study.graph.nodes["scope"].depends_on.remove(node_id)
            study.graph._invalidate(node_id)
        if "release" not in study.forest.nodes:
            self.suspended.add(scope)
            # A downstream scope must not reuse a program whose admission was
            # revoked. Keep the witnesses themselves for later re-evaluation.
            revoked = {self.supported[s].trace["anchor"] for s in self.suspended}
            revoked.update(w.anchor.anchor_id for w in self._history if w.anchor.revoked)
            while True:
                affected = [s for s, child in self.supported.items()
                            if s not in self.suspended and any(set(path) <= revoked
                               for path in child.trace["source_alternatives"])]
                if not affected:
                    break
                self.suspended.update(affected)
                revoked.update(self.supported[s].trace["anchor"] for s in affected)
            return True
        return False

    def run_episode(self, public_view, proposer):
        view = public_view
        port = view.probe_interface
        flat = isinstance(self, SelectiveFlatArchiveAgent)
        safety = self._safety if flat else self
        if not hasattr(self, "supported"):
            self.supported, self.suspended = {}, set()
        if (view.input_digest() in self.suspended and not view.public_train_cases
                and port is None):
            account = new_accountant(self.arm_name, view)
            return safety._fallback(view, safety._seed, account, "OUT_OF_SUPPORT")
        if (view.track_name != TRACK or getattr(port, "protocol", None) != PROTOCOL
                or view.public_train_cases):
            return super().run_episode(view, proposer)
        sources = {}
        if flat:
            programs = [e.components for e in self.archive]
        else:
            invalid = {self.supported[s].trace["anchor"] for s in self.suspended}
            eligible = [w for w in self._history if w.admittance.completed and not w.anchor.revoked
                        and _public_contract(w.view) == _public_contract(view)
                        and w.anchor.anchor_id not in invalid]
            for witness in eligible:
                sources.setdefault(canonical_sha256(witness.components), []).append(witness.anchor.anchor_id)
            programs = [w.components for w in eligible]
            self._verified_before = tuple(programs)
        recent = []
        for program in reversed(programs):
            if program not in recent:
                recent.append(program)
            if len(recent) == 2:
                break
        account = new_accountant(self.arm_name, view)
        study = self.last_study = Inquiry(view, recent, self.method, remove=self.remove, flat=flat)
        study.method_pair = getattr(self, "method_pair", None)
        study.credit_rule = getattr(self, "credit_rule", None)
        study.trace["challenge_scope"] = self.challenge_scope
        study.trace["sources"] = [sources[k][-1] for k in study.trace["bank"] if k in sources]
        study.trace["source_alternatives"] = [sources[k] for k in study.trace["bank"] if k in sources]
        try:
            chosen, check = study.resolve(challenge_scope=self.challenge_scope)
            # An unchanged program uses only the base body. Seeing an unused
            # alternative during search does not make it a necessary source.
            if study.trace.get("arity") == 0:
                study.trace["source_alternatives"] = study.trace["source_alternatives"][:1]
            paid = _evidence(view, study.cases, check)

            def verify(partition, callback, failure):
                result = safety._record_check(paid, chosen, callback(chosen), partition)
                if not result.completed:
                    raise Unresolved(failure)
                return result

            verdict = verify("training", paid.public_verifier, "paid_replay_failed")
            verify("validation", paid.val_slice_verifier, "confirmation_failed")
            verify("twin", paid.twin_verifier, "line_split_failed")
            if flat:
                if safety._refuted(paid, chosen):
                    raise Unresolved("refuted")
                self.active = dict(chosen)
                self._verified.add(canonical_sha256(chosen))
                self._remember(paid, chosen, verdict)
            else:
                targets = frozenset(chosen.keys() - view.sentinel_components - {QUEUE_COMPONENT})
                graph = self._project(paid, chosen, targets, tuple(sorted(targets)), refine=True)
                diagnostic = self._screen(paid, graph, chosen, recent[0])
                if diagnostic:
                    raise Unresolved("screen_" + diagnostic["source"])
                if self._route(graph, paid.observable_contexts)[:2] != ("IN_SUPPORT", chosen):
                    raise Unresolved("routing_failed")
                with verification_scope(targets, historical=True):
                    gate = self._retention(graph, paid, targets, chosen)
                if not gate.passed:
                    raise Unresolved("retention_" + gate.reason)
                study._ask("confirmation", "Does the frozen artifact predict the new invoice?",
                           required_measurements=("matched",))
                study._observe("confirmation", {"matched": 1.}, 1.)
                study._answer("confirmation", 1, "leaf", check)
                study._ask("release", "Can this scope be published?", depends_on=("scope", "confirmation"))
                study._answer("release", 1, "root", {"program": canonical_sha256(chosen)})
                if not study._read("release"):
                    raise Unresolved("unverified_release")
                if any(w.anchor.anchor_id == paid.input_digest() and w.components != chosen
                       for w in self._history):
                    raise Unresolved("conflicting_repeat_admission")
                if not self._commit(graph, paid, chosen, targets, verdict, gate):
                    raise Unresolved("commit_rejected")
                self.supported[study.scope] = study
                self.suspended.discard(study.scope)
                witness = next(w for w in self._history if w.anchor.anchor_id == paid.input_digest())
                study.trace.update(deployed_nodes=witness.node_ids, anchor=witness.anchor.anchor_id)
            study.trace["status"] = "admitted"
            decision, action = "IN_SUPPORT", "fresh_synthesis"
        except (Unresolved, SandboxError) as exc:
            study.trace["status"] = str(exc) if isinstance(exc, Unresolved) else "sandbox_error"
            fallback = recent[0] if recent else dict(safety._seed or view.seed_components)
            return safety._fallback(view, fallback, account, "OUT_OF_SUPPORT")
        finally:
            study.trace["steps"] = port.probes_used
            # Keep only the evidence, never access to the service.
            study.port = None
        if flat:
            result = replace(_baseline_result(chosen, verdict, decision, account), chosen_action=action,
                             previously_verified_artifact=chosen in programs)
        else:
            result = self._result(chosen, verdict, decision, account, action=action)
        return replace(result, used_fallback_or_probe=True)


class InquiryHegel(_WithInquiry, HegelCEPREngine):
    """Versioned repository with intervention-driven scope revision."""


class InquiryFlat(_WithInquiry, SelectiveFlatArchiveAgent):
    """Matched archive and acquisition policy without recursive support management."""

    def __init__(self, arm_name="selective_flat"):
        super().__init__(arm_name)
        # Keep the paid veto ledger separate from flat retrieval and admission.
        self._safety = HegelCEPREngine(arm_name)

    def run_episode(self, public_view, proposer):
        self._safety._begin_episode(public_view)
        try:
            return self._safety._authorize(public_view, super().run_episode(public_view, proposer))
        finally:
            self._safety._exit_view = None
