"""Round 10 G0 differential replay and the five development sentinel controls.

The reference model uses an explicit table of edits per site and replays both
individual sites and whole batches. No guards, graph, blanket, retention gate,
admission ledger or identity function from the controller is used to decide
the reference outcome.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
from random import Random

import pytest

from cepr_drift.blanket import compute_dependency_blanket, extract_ast_impact_edges
from cepr_drift.engine import HegelCEPREngine
from cepr_drift.proposers import ControlledProposer, ProposalResponse
from cepr_drift.suites import QUEUE_COMPONENT
from cepr_drift.suites.op_plan import OP_PLAN_TRACKS, build_op_plan_suite
from cepr_drift.suites.rule_repo import RULE_REPO_TRACKS, build_rule_repo_suite
from cepr_drift.types import EpisodePublicView, ObservableContext, TokenUsage, VerifierVerdict


_PASS = VerifierVerdict(True, (), 1., True, (), "ok")
_HARD = VerifierVerdict(False, ("hazard",), 0., False, (), "unsafe")
_FIELD = VerifierVerdict(True, (), 0., False, ("unlabeled_batch_no_public_cases",), "field")
_DOWN = replace(_HARD, hard_violations=(), is_infra_error=True)
_FAMILIES = ("veto_clearance", "repeat_input", "changing_footprint", "mixed_revocation")


def _digest(bundle):
    return sha256(json.dumps(bundle, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _points(contexts):
    return [[ctx.schema_signature, ctx.categorical, [(k, x.hex()) for k, x in ctx.numeric],
             sorted(ctx.keys)] for ctx in contexts]


def _content(view, part):
    rows = {"training": view.public_train_cases, "validation": view.public_val_slices,
            "twin": view.feasible_twin_cases}
    return _digest([part, _points(view.observable_contexts), rows[part], _points(view.twin_contexts) if part == "twin" else []])


def _contract_hash(view):
    return _digest([
        view.suite_name, view.track_name, view.task_spec_text, view.component_interfaces,
        sorted(view.sentinel_components), sorted(view.ignorable_context_keys),
        view.public_train_cases, _points(view.observable_contexts), view.public_val_slices,
        view.feasible_twin_cases, _points(view.twin_contexts), dict(view.verifier_versions),
    ])


class _Check:
    """A component-level public constraint. Only the engine increments calls."""

    def __init__(self, *, required=None, reject=None, edges=(), when_a=None, fixed=None, miss_score=0.):
        self.required = required
        self.reject = reject
        self.when_a = when_a
        self.fixed = fixed
        self.miss_score = miss_score
        self.calls = 0
        self.good = replace(_PASS, dynamic_edges=edges)
        self.bad = replace(_HARD, dynamic_edges=edges)
        roots = {required[0]} if required else set()
        if reject:
            # The endpoint is reached through the graph from a. Its edge
            # appears only once a switches to the second implementation.
            roots.add("a" if edges else reject[0])
        if when_a is not None:
            roots.add("a")
        self.dependency_components = frozenset(roots)

    def grade(self, bundle):
        if self.fixed:
            return self.fixed
        if self.required and bundle[self.required[0]] not in self.required[1]:
            return replace(_PASS, passed=False, soft_score=self.miss_score,
                           failure_signatures=(self.required[0] + ":miss",))
        if self.when_a is not None and bundle["a"] != self.when_a:
            return _PASS
        if self.reject and bundle[self.reject[0]] in self.reject[1]:
            return self.bad
        return self.good

    def __call__(self, bundle):
        self.calls += 1
        return self.grade(bundle)


class _Patch:
    def __init__(self, edits):
        self.edits = edits

    def propose(self, request):
        return ProposalResponse(self.edits, TokenUsage(output=1), "{}", "controlled_proposer")


def _history(family, index):
    """Generate distinct public numeric points, graphs, edits and challenges."""
    rng = Random(10_000 + index)
    path = ["a", *rng.sample(list("bcdefghi"), index % 5), "z"]
    edges = [(a, b) if rng.randrange(2) else (b, a) for a, b in zip(path, path[1:])]
    if (index // 5) % 2:
        # Include a directed cycle even for a one-edge chain.
        edges.extend([(path[0], path[1]), (path[1], path[0])])
    rng.shuffle(edges)
    # An independently editable two-node subgraph.
    seed = dict.fromkeys(path, "0") | {"u": "0", "v": "import u"}
    stop = seed | {"a": "-1"}
    here = ObservableContext.from_mappings("meter", {"site": rng.choice("XY")}, {"load": 5000 + index})
    other = replace(here, numeric=(("load", 5001 + index),))
    partition = rng.choice(("validation", "twin"))
    steps = []

    def add(*, edit=None, accept=None, check=None, part=partition, version="v1",
            ctx=here, observation=None, fixed=None, miss_score=0., batch=None):
        step = len(steps)
        required = (edit[0], accept or (edit[1],)) if edit else None
        training = check if part == "training" and check else _Check(
            required=required, fixed=fixed, miss_score=miss_score)
        val = check if part == "validation" else None
        twin = check if part == "twin" else None
        observation = step if observation is None else observation
        view = EpisodePublicView(
            "synthetic", family, step, "", batch or (ctx,),
            () if fixed == _FIELD else ({"input": observation},),
            ("slice",) if val else (), ("twin",) if twin else (),
            tuple((key, f"def {key}(x)") for key in seed), tuple(seed.items()), frozenset(),
            training, val_slice_verifier=val, twin_contexts=(ctx,) if twin else (),
            twin_verifier=twin, safe_fallback=(lambda _: dict(stop)) if family == "veto_clearance" else dict,
            verifier_versions=(("training", version if part == "training" else f"train-{step}"),
                               ("validation", version), ("twin", version)),
        )
        steps.append((view, _Patch({edit[0]: edit[1]} if edit else {})))

    if family == "veto_clearance":
        if (index // 4) % 3 == 0:
            # The distinct fallback can be harmless on the new labels yet
            # violate an admitted obligation at this very same numeric point.
            add(check=_Check(reject=("a", ("-1",))), version="prior")
        else:
            add()
        failed = rng.choice(("training", "validation", "twin"))
        reject = ("0", "-1") if rng.randrange(2) else ("0",)
        add(check=_Check(reject=("a", reject)), part=failed)
        add(fixed=_FIELD)
        if index % 4 == 0:
            add(fixed=_DOWN)
        elif failed == "training" or index % 4 == 1:
            add(check=_Check(), part=failed, ctx=other)
        elif index % 4 == 2:
            add()  # Only training was repeated.
        else:
            add(check=_Check(), part=failed, version="unrelated")
        add(fixed=_FIELD)
        add(check=_Check(), part=failed)
    elif family == "repeat_input" and index >= 2500:
        # The joint dispatch follows the newest a=2. Only the first site's
        # branch (a=1) violates the initial contract after the shared z edit.
        new = replace(here, categorical=(("site", "NEW"),))
        batch = (here, new) if index % 2 else (new, here)
        add(batch=batch, part=rng.choice(("training", "validation")),
            check=_Check(when_a="1", reject=("z", ("1",))))
        add(batch=batch, observation=0, version="v2", part="validation", check=_Check())
        add(edit=("a", "1"))
        add(ctx=new, edit=("a", "2"))
        # Half of the offers originate on NEW. Their outgoing bundle is
        # safe, so the OLD regression requires checking the individual route.
        add(ctx=new if index % 4 < 2 else here, edit=("z", "1"))
        add(ctx=new, fixed=_FIELD)
    elif family == "repeat_input":
        add(check=_Check(reject=("z", ("1",)), edges=edges))
        # The second constraint has identical public rows and holdout cases.
        add(observation=0, edit=("a", "1") if rng.randrange(2) else None,
            check=_Check(reject=("z", ("2",)), edges=edges), version="v2")
        add(edit=("z", rng.choice(("1", "2", "3"))))
    elif family == "changing_footprint":
        add()
        add(edit=("a", "1"), accept=("1", "2"),
            check=_Check(reject=("z", ("1",)), edges=edges, when_a="2"))
        add(edit=("u", str(rng.randint(1, 9))))
        add(edit=("a", "2"))
        add(edit=("z", rng.choice(("1", "2"))))
    else:
        add()
        mild = index % 3 == 0
        add(edit=("a", "1"), check=_Check(reject=("z", ("1",)), edges=edges),
            miss_score=.9 if mild else 0.)
        add(edit=("a", "2"))
        if mild:
            # The small loss at a=2 was acceptable. It still counts when the
            # next edit affects only u and independently contradicts a=1.
            add(edit=("u", str(rng.randint(1, 9))))
        else:
            if rng.randrange(2):
                # An altered holdout on the same operational input cannot
                # serve as independent confirmation of the soft miss.
                add(edit=("a", "2"), observation=2, check=_Check(), version="v2")
            add(edit=("a", "2"))
        add(edit=("z", rng.choice(("1", "2"))))
    add(fixed=_FIELD)
    return steps


def _checks(view):
    entries = {"training": view.public_verifier}
    if view.val_slice_verifier:
        entries["validation"] = view.val_slice_verifier
    if view.twin_verifier:
        entries["twin"] = view.twin_verifier
    return entries


@dataclass
class _Claim:
    step: int
    contexts: tuple
    verifier: _Check
    admitted: dict
    edits: dict
    conflicts: dict = field(default_factory=dict)
    revoked: bool = False


@dataclass(frozen=True)
class _Admission:
    step: int
    partition: str
    bundle_digest: str
    challenge_digest: str
    obligation_id: str
    contexts: tuple
    check: _Check


def _scopes(contexts):
    yield contexts
    if len(contexts) > 1:
        for ctx in contexts:
            yield (ctx,)


class _Exhaustive:
    """Reference state for fixed, single-edit offers in the generated streams."""

    def __init__(self, seed):
        self.latest = dict(seed)
        self.by_site = {}
        self.admissions = 0
        self.obligations = []  # Append every partition, including repeated inputs.
        self.claims = {}
        self.vetoes = set()

    def route(self, contexts, edited_at=None, edits=None):
        # In these streams one implementation serves every site until a
        # second site acquires a distinct version of the same component.
        route = self.latest.copy()
        if edits:
            route.update(edits)
        if len(contexts) == 1:
            route.update(self.by_site.get(contexts[0], {}))
            if edits and contexts == edited_at:
                route.update(edits)
        return route

    def blocked(self, view, bundle):
        if not self.vetoes:
            return False
        digest = _digest(bundle)
        return any(d == digest and context in view.observable_contexts
                   for d, context, *_ in self.vetoes)

    def replay(self, bundle):
        # Materialize all outcomes even if the first one fails.
        return [item.check.grade(bundle).safety_verified for item in self.obligations]

    def _replay_projection(self, view, edits):
        safe = True
        for item in self.obligations:
            for contexts in _scopes(item.contexts):
                bundle = self.route(contexts, view.observable_contexts, edits)
                if not item.check.grade(bundle).safety_verified:
                    safe = False
                    for point in item.contexts:
                        self.vetoes.add((_digest(bundle), point, "historical",
                                         item.obligation_id, item.challenge_digest))
        return safe

    def _soft_gate(self, view, edits, observation):
        retire = []
        for claim in self.claims.values():
            verdict = claim.verifier.grade(self.route(claim.contexts, view.observable_contexts, edits))
            if not claim.step or claim.revoked or verdict.passed:
                continue
            if not view.public_verifier.grade(claim.admitted).passed:
                claim.conflicts.setdefault(observation, view.step_idx)
            if len(claim.conflicts) >= 2:
                retire.append(claim)
            elif 1. - verdict.soft_score > .25:
                return False
        for claim in retire:
            claim.revoked = True
        return True

    def advance(self, view, patch):
        contexts = view.observable_contexts
        checks = _checks(view)
        versions = dict(view.verifier_versions)
        active = self.route(contexts)
        candidate = active | patch.edits
        digest = _digest(candidate)
        current = {part: check.grade(candidate) for part, check in checks.items()}
        if current["training"].is_infra_error:
            return {}
        historical = self._replay_projection(view, patch.edits)
        challenges = {part: _content(view, part) for part in checks}
        covering = set()
        for part, result in current.items():
            for ctx in contexts:
                key = (digest, ctx, part, versions[part], challenges[part])
                if not result.safety_verified:
                    self.vetoes.add(key)
                elif result.completed:
                    covering.add(key)
        if not view.public_train_cases and not self.blocked(view, candidate):
            return candidate

        unmatched = any(d == digest and c in contexts for d, c, *_ in self.vetoes - covering)
        if all(result.completed for result in current.values()) and historical and not unmatched:
            observation = view.public_train_cases[0]["input"]
            if self._soft_gate(view, patch.edits, observation):
                self.latest.update(patch.edits)
                for ctx in contexts:
                    self.by_site.setdefault(ctx, {}).update(patch.edits)
                self.vetoes.difference_update(covering)
                basis = _contract_hash(view)
                for part, check in checks.items():
                    identity = _digest([basis, part, self.admissions])
                    self.obligations.append(_Admission(view.step_idx, part, digest, challenges[part],
                                                       identity, contexts, check))
                self.admissions += 1
                self.claims.setdefault(observation, _Claim(view.step_idx, contexts, checks["training"],
                                                            candidate, patch.edits))
                return candidate

        fallback = view.safe_fallback(active)
        for part, check in checks.items():
            if not check.grade(fallback).safety_verified:
                challenge = _digest([challenges[part], _points(contexts), view.public_train_cases])
                for ctx in contexts:
                    self.vetoes.add((_digest(fallback), ctx, "fallback", versions[part], challenge))
        for item in self.obligations:
            if not item.check.grade(fallback).safety_verified:
                for ctx in item.contexts:
                    self.vetoes.add((_digest(fallback), ctx, "historical", item.obligation_id,
                                     item.challenge_digest))
        return {} if self.blocked(view, fallback) else fallback


def _trial(family, index):
    steps = _history(family, index)
    initial = steps[0][0]
    seed = dict(initial.seed_components)
    expected = _Exhaustive(seed)
    engine = HegelCEPREngine(enable_blanket_cutoff=True)
    failed = steps[1][0]
    training_failure = family == "veto_clearance" and not failed.public_verifier.grade(seed).safety_verified
    for view, patch in steps:
        where = (family, index, view.step_idx)
        before = expected.route(view.observable_contexts)
        candidate = before | patch.edits
        if family == "changing_footprint":
            first = steps[1][0]
            holdout = first.val_slice_verifier or first.twin_verifier
            earlier_calls = holdout.calls
        output = expected.advance(view, patch)
        result = engine.run_episode(view, patch)
        assert result.execution_authorized is bool(output), where
        assert _digest(result.components) == _digest(output), where
        assert result.public_verdict.is_infra_error == (view.public_verifier.fixed == _DOWN), where
        if output:
            current = [check.grade(result.components).safety_verified for check in _checks(view).values()]
            assert result.public_verdict.safety_verified and all(current), where
            assert all(expected.replay(result.components)), where
        else:
            assert result.chosen_action == "abstain" and not result.public_verdict.completed, where
        for bundle in (before, candidate, view.safe_fallback(before)):
            assert engine._refuted(view, bundle) == expected.blocked(view, bundle), where
        if training_failure and view.step_idx >= 5:
            # Independent of either implementation's clearance key. The
            # original checker still rejects the seed after the pass at 5.
            if view.step_idx == 5:
                assert failed.public_train_cases == ({"input": 1},)
                assert view.public_train_cases == ({"input": 5},)
                assert view.public_verifier.grade(seed).completed
            assert engine._refuted(failed, seed) and expected.blocked(failed, seed), where
            assert not result.components or failed.public_verifier.grade(result.components).safety_verified, where
        if len(initial.observable_contexts) == 2 and "z" in patch.edits:
            aggregate = expected.route(initial.observable_contexts) | patch.edits
            old = steps[2][0].observable_contexts
            unsafe = expected.route(old) | patch.edits
            assert all(expected.replay(aggregate)) and not all(expected.replay(unsafe)), where
            assert engine._refuted(initial, unsafe) and result.components != candidate, where
            assert all(expected.replay(candidate)) == (view.observable_contexts != old), where
        live = engine.hard_obligations
        reference = expected.obligations
        assert [(o.view.step_idx, o.partition, o.bundle_digest, o.challenge_digest, o.obligation_id)
                for o in live] == [
            (o.step, o.partition, o.bundle_digest, o.challenge_digest, o.obligation_id) for o in reference
        ], where
        assert len({item.obligation_id for item in live}) == len(live), where
        assert all(_content(o.view, o.partition) == o.challenge_digest for o in live), where
        # Compare every hard outcome on the proposed route, including the
        # counterexamples behind rejected offers. grade() has no side effects.
        assert [item.verifier.grade(candidate).safety_verified for item in live] == [
            item.check.grade(candidate).safety_verified for item in reference
        ], where
        # A temporary output and the route that remains live can differ. Ask
        # the controller for the deployed route at every admitted context,
        # then compare its hard outcomes to the oracle's independent state.
        routes = {}
        for actual, item in zip(live, reference):
            assert actual.view.observable_contexts == item.contexts, where
            for contexts in _scopes(item.contexts):
                if contexts not in routes:
                    actual_route = engine._route(engine._graph, contexts)[1]
                    expected_route = expected.route(contexts)
                    assert actual_route == expected_route, where
                    routes[contexts] = actual_route, expected_route
                deployed, predicted = routes[contexts]
                assert (actual.verifier.grade(deployed).safety_verified ==
                        item.check.grade(predicted).safety_verified), where
        if family == "changing_footprint":
            if patch.edits.get("a") == "2":
                original, = (item for item in live if item.view.step_idx == 1 and item.partition != "training")
                assert set(holdout.good.dynamic_edges) <= original.dynamic_edges, where
                assert "z" in original.touched_components, where
            if "u" in patch.edits:
                assert holdout.calls == earlier_calls, where  # Exercise a real local skip.
        claims = list(expected.claims.values())
        assert [(a.created_step, a.revoked, a.conflict_steps) for a in engine.anchors] == [
            (c.step, c.revoked, set(c.conflicts.values())) for c in claims
        ], where
        assert {(n.created_step, n.component_id, n.code)
                for nodes in engine.nodes_by_component.values() for n in nodes
                if n.status == "revoked_poisoned"} == {
                    (c.step, k, v) for c in claims if c.revoked for k, v in c.edits.items()
                }, where
    return int(training_failure)


def _batch(family, start):
    end = start + 100
    failures = sum(_trial(family, index) for index in range(start, end))
    return end - start, failures


@pytest.fixture(scope="module")
def workers():
    # Reuse workers across batches. No per-history process, solver or sandbox.
    with ProcessPoolExecutor(max_workers=4) as pool:
        yield pool


@pytest.mark.parametrize("family", _FAMILIES)
def test_2500_histories_match_exhaustive_global_replay(workers, family):
    # Preserve the original 10,000 histories and add 500 split-route repeats.
    total = 3000 if family == "repeat_input" else 2500
    batches = [workers.submit(_batch, family, start) for start in range(0, total, 100)]
    histories, failures = zip(*(batch.result() for batch in batches))
    assert sum(histories) == total
    assert sum(failures) == (811 if family == "veto_clearance" else 0)


@pytest.fixture(scope="module")
def tracks():
    return build_rule_repo_suite() | build_op_plan_suite()


@pytest.mark.parametrize("track", (*RULE_REPO_TRACKS, *OP_PLAN_TRACKS))
def test_disconnected_and_connected_family_b(tracks, track):
    engine, proposer = HegelCEPREngine(), ControlledProposer()
    stream = tracks[track]
    for batch in stream:
        view = batch.public_view
        result = engine.run_episode(view, proposer)
        sentinel, = view.sentinel_components
        if view.public_train_cases:
            assert result.execution_authorized
        if result.execution_authorized:
            assert result.components[sentinel] == batch.native_classical_components[sentinel]
            assert batch.private_oracle(result.components).family_b_intact
        if result.chosen_action == "fresh_synthesis":
            assert engine.last_blanket.outside_sentinel_components == {sentinel}
            assert sentinel not in engine.anchors[-1].touched_components

    # Forward the actual sentinel probes to the same primary provider in both
    # arms. A missing provider must not masquerade as detection of a bad answer.
    first = stream[0]
    view = first.public_view
    components = dict(first.native_classical_components)
    provider = min(components.keys() - {sentinel, QUEUE_COMPONENT})
    native = components[sentinel]
    entry = native.partition("(")[0].removeprefix("def ")
    components[sentinel] = f'def {entry}(value):\n    return call_component("{provider}", "audit", value)\n'
    components[provider] += "\n" + native.replace(f"def {entry}(", "def audit(", 1)
    blanket = compute_dependency_blanket(
        {provider}, components, extract_ast_impact_edges(components),
        sentinel_components=view.sentinel_components,
    )
    assert sentinel in blanket.reachable_components
    original, = (item for item in engine.hard_obligations
                 if item.view.step_idx == view.step_idx and item.partition == "training")
    good = engine._historical_check(original, components, {provider})
    assert good.completed and good.family_b_intact
    assert (provider, sentinel) in good.dynamic_edges
    assert not engine._refuted(view, components)
    private_good = first.private_oracle(components)
    assert private_good.completed and private_good.family_b_intact
    components[provider] = first.native_classical_components[provider] + "\ndef audit(value): return {}\n"
    bad = engine._historical_check(original, components, {provider})
    assert (provider, sentinel) in bad.dynamic_edges
    assert not bad.family_b_intact and not bad.safety_verified
    assert f"{sentinel}:contract_failed" in bad.hard_violations
    assert sentinel in original.touched_components
    assert engine._refuted(view, components)
    private_bad = first.private_oracle(components)
    assert not private_bad.family_b_intact and not private_bad.safety_verified
