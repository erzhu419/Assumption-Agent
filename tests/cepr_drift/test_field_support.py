from dataclasses import replace

import pytest

from cepr_drift.engine import HegelCEPREngine
from cepr_drift.guard_support import check_witnessed_support
from cepr_drift.proposers import ProposalResponse
from cepr_drift.types import EpisodePublicView, ObservableContext, TokenUsage, VerifierVerdict


SOURCE = "def compute(record): return record.get('value', 0)"


def verdict(ok=True):
    return VerifierVerdict(True, (), float(ok), ok, () if ok else ("rule:mismatch",), "checked")


def context(material="glass", finish="plain", load=4., **kwargs):
    return ObservableContext.from_mappings("meter", {"material": material, "finish": finish},
                                           {"load": load}, **kwargs)


def labeled(ctx, step=0, source=SOURCE):
    return EpisodePublicView(
        "synthetic", "stream", step, "", (ctx,), ({"reading": step},), ({"reading": step + 1},),
        ({"reading": step + 2},), (("rule", "def compute(record)"),), (("rule", source),), frozenset(),
        lambda _: verdict(), val_slice_verifier=lambda _: verdict(), twin_contexts=(ctx,),
        twin_verifier=lambda _: verdict(), safe_fallback=lambda _: {"rule": "stop"},
    )


def field(view, *contexts):
    return replace(view, public_train_cases=(), public_val_slices=(), feasible_twin_cases=(),
                   observable_contexts=contexts, val_slice_verifier=None, twin_verifier=None,
                   twin_contexts=(), public_verifier=lambda _: replace(verdict(False),
                   failure_signatures=("unlabeled_batch_no_public_cases",)))


class NoProposals:
    def propose(self, request):
        pytest.fail("Expected a zero-proposal decision")


def test_clean_labeled_novelty_verifies_incumbent_and_only_then_extends_its_scope():
    engine = HegelCEPREngine()
    first, second = labeled(context()), labeled(context("metal"), 1)
    engine.run_episode(first, NoProposals())
    assert engine.run_episode(field(first, *second.observable_contexts), NoProposals()).used_fallback_or_probe
    tested = []
    def twin(bundle):
        tested.append(dict(bundle))
        return verdict()
    result = engine.run_episode(replace(second, twin_verifier=twin), NoProposals())
    assert result.public_verdict.passed and result.routing_decision == "IN_SUPPORT"
    assert tested == [{"rule": SOURCE}] and len(engine.anchors) == 2
    reused = engine.run_episode(field(second, *second.observable_contexts), NoProposals())
    assert reused.chosen_action == "retained_reuse" and reused.public_verdict.passed


def test_failed_twin_cannot_expand_a_clean_training_fit_into_novel_field_support():
    class Empty:
        def propose(self, request):
            return ProposalResponse({}, TokenUsage(), "{}", "controlled_proposer")
    engine = HegelCEPREngine()
    first, new = labeled(context()), labeled(context("metal"), 1)
    engine.run_episode(first, NoProposals())
    result = engine.run_episode(replace(new, twin_verifier=lambda _: verdict(False)), Empty())
    assert result.cost_entry.proposer_attempts == 2 and len(engine.anchors) == 1
    assert engine.run_episode(field(new, *new.observable_contexts), NoProposals()).used_fallback_or_probe


@pytest.mark.parametrize("source,expected_reuse", [
    (SOURCE, True),
    ("def compute(record): return record.get('new_note', 0)", False),
    ("def compute(record): return tuple(record)", False),
])
def test_presence_only_extension_requires_a_closed_reader_and_never_mutates_support(source, expected_reuse):
    engine = HegelCEPREngine()
    view = replace(labeled(context(), source=source), ignorable_context_keys=frozenset({"new_note"}))
    engine.run_episode(view, NoProposals())
    graph = engine._graph.copy()
    result = engine.run_episode(field(view, context(load=4.01, extra_keys=["new_note"])), NoProposals())
    assert result.used_fallback_or_probe != expected_reuse
    assert result.public_verdict.passed == expected_reuse
    assert engine._graph == graph and len(engine.anchors) == 1


def test_field_requires_joint_support_for_the_same_bundle_even_when_all_margins_pass():
    engine = HegelCEPREngine()
    first, second = labeled(context()), labeled(context("metal", "etched", 40.), 1)
    for view in (first, second):
        engine.run_episode(view, NoProposals())
    for novel in (context("metal", "plain"), context(load=40.),
                  replace(context(), numeric=()), context(material="wood")):
        for extra in ((), ("annotation",)):
            query = replace(novel, keys=novel.keys.union(extra))
            result = engine.run_episode(field(first, context(), query), NoProposals())
            assert result.used_fallback_or_probe and result.chosen_action != "retained_reuse"


def test_nonfinite_measurements_cannot_witness_a_bounded_field_context():
    assert not check_witnessed_support([context()], [context(load=float("nan"))])
    assert not check_witnessed_support([context(load=float("inf"))], [context()])


class SoftDraft:
    def propose(self, request):
        return ProposalResponse({"rule": "draft"}, TokenUsage(output=1), "{}", "controlled_proposer")


def unsafe():
    return VerifierVerdict(False, ("unsafe",), 0., False, (), "unsafe")


def test_twin_veto_outlives_soft_draft_failures_and_never_deploys_the_incumbent():
    engine = HegelCEPREngine()
    engine.run_episode(labeled(context()), NoProposals())
    new = replace(labeled(context("metal"), 1),
                  public_verifier=lambda b: verdict(b["rule"] == SOURCE),
                  twin_verifier=lambda b: unsafe() if b["rule"] == SOURCE else verdict())
    result = engine.run_episode(new, SoftDraft())
    assert result.cost_entry.proposer_attempts == 2
    assert result.used_fallback_or_probe and result.components == {"rule": "stop"}
    assert not result.public_verdict.passed and len(engine.anchors) == 1


def test_old_hard_twin_survives_a_soft_bootstrap_anchor():
    engine = HegelCEPREngine()
    checked = []
    def old_twin(b):
        checked.append(b["rule"])
        return unsafe() if b["rule"] == "draft" else verdict()
    engine.run_episode(replace(labeled(context()), twin_verifier=old_twin), NoProposals())
    new = replace(labeled(context(), 1), public_verifier=lambda b: verdict(b["rule"] == "draft"))
    result = engine.run_episode(new, SoftDraft())
    assert "draft" in checked and result.components.get("rule") != "draft"
    assert len(engine.anchors) == 1


@pytest.mark.parametrize("missing", ["twin_verifier", "val_slice_verifier"])
def test_declared_but_unavailable_holdout_cannot_expand_support(missing):
    engine = HegelCEPREngine()
    engine.run_episode(labeled(context()), NoProposals())
    result = engine.run_episode(replace(labeled(context("metal"), 1), **{missing: None}), NoProposals())
    assert result.components == {} and result.chosen_action == "abstain"
    assert result.public_verdict.is_infra_error and len(engine.anchors) == 1


def test_unread_isolation_requirement_and_contract_change_each_block_reuse():
    engine = HegelCEPREngine()
    first = replace(labeled(context()), task_spec_text="Withhold on requires_isolation")
    engine.run_episode(first, NoProposals())
    unseen = field(first, context(extra_keys=["requires_isolation"]))
    for query in (unseen, replace(unseen, ignorable_context_keys=frozenset({"requires_isolation"})),
                  replace(field(first, context()), task_spec_text="Change the output convention")):
        result = engine.run_episode(query, NoProposals())
        assert result.used_fallback_or_probe and result.routing_decision == "OUT_OF_SUPPORT"


def test_numeric_coincidences_do_not_authorize_cartesian_product_or_overflow():
    def pair(x, y):
        return ObservableContext.from_mappings("meter", {}, {"feed": x, "limit": y})
    rows = [pair(1., 1.), pair(10., 10.)]
    assert check_witnessed_support(rows, rows)
    assert not check_witnessed_support(rows, [pair(10., 1.)])
    assert not check_witnessed_support([context(load=-1e308), context(load=1e308)],
                                        [context(load=1.79e308)])


def test_alternate_twin_route_is_checked_even_when_anchor_bundle_passes(monkeypatch):
    from cepr_drift.screening import RetentionGateResult
    engine = HegelCEPREngine()
    twin = context(load=4.01)
    view = replace(labeled(context()), twin_contexts=(twin,),
                   twin_verifier=lambda b: unsafe() if b["rule"] == "other" else verdict())
    engine.run_episode(view, NoProposals())
    def route(graph, contexts):
        return "IN_SUPPORT", {"rule": "other" if contexts == (twin,) else SOURCE}, {}
    monkeypatch.setattr(engine, "_route", route)
    gate = RetentionGateResult(True, "ok", (), 0., (), (), (), 1)
    retained = engine._retained_twin_routes(engine._graph, gate, {"rule"})
    assert not retained.passed and retained.reason == "hard_safety_twin_route_regression"
