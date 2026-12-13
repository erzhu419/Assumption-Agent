import pytest

from cepr_drift.engine import HegelCEPREngine
from cepr_drift.proposers import ProposalResponse
from cepr_drift.types import (
    EpisodePublicView, ObservableContext, TokenUsage, VerifierVerdict, validate_withdrawal_ticket,
)


class SparseRepair:
    def __init__(self, edits):
        self.edits = edits

    def propose(self, request):
        assert request.attempt_idx == 0
        return ProposalResponse(self.edits, TokenUsage(output=1), "{}", "controlled_proposer")


def version_view(step, seed, expected):
    context = ObservableContext.from_mappings("pipeline", categorical={"format": str(step)})
    case = {"input": {"format": str(step)}}

    def verify(components):
        failures = tuple(key + ":wrong_version" for key in expected
                         if components[key].partition("#")[0].strip() != expected[key])
        return VerifierVerdict(True, (), float(not failures), not failures, failures, "version check",
                               dynamic_edges=(("a", "b"), ("b", "c"), ("c", "d")))

    return EpisodePublicView(
        "pipeline", "pipeline", step, "Use the supported module versions.", (context,), (case,), (case,), (case,),
        tuple((key, "def version()") for key in expected), tuple(seed.items()) if step == 0 else (),
        frozenset(), verify, val_slice_verifier=verify, twin_contexts=(context,), twin_verifier=verify,
    )


@pytest.mark.parametrize("edits, successor", [
    ({"b": "version = 2"}, ("a", "b")),
    ({"b": "version = 2", "c": "version = 2"}, ("a", "b", "c", "d")),
])
def test_verified_successor_preserves_prior_coalitions_and_certifies_only_required_edits(edits, successor):
    engine = HegelCEPREngine()
    seed = dict.fromkeys("abcd", "version = 0")
    expected = seed.copy()
    history = []
    patches = [{}, dict.fromkeys("ab", "version = 1"), dict.fromkeys("cd", "version = 1"), edits]
    for step, patch in enumerate(patches):
        expected = {**expected, **patch}
        view = version_view(step, seed, expected)
        # The final draft also edits an unchanged partner. The verifier can discard it.
        draft = {**patch, "d": expected["d"] + "  # documentation"} if step == 3 else patch
        result = engine.run_episode(view, SparseRepair(draft))
        assert result.public_verdict.passed and result.components == expected
        decision, deployed, selected = engine._route(engine._graph, view.observable_contexts)
        assert decision == "IN_SUPPORT" and deployed == expected
        history.append((view, deployed, selected))

    for old_view, old_bundle, old_nodes in history[:-1]:
        decision, deployed, selected = engine._route(engine._graph, old_view.observable_contexts)
        assert decision == "IN_SUPPORT" and deployed == old_bundle
        assert {k: n.node_id for k, n in selected.items()} == {k: n.node_id for k, n in old_nodes.items()}

    prior, current = history[-2][2], history[-1][2]
    assert prior["a"].coupled_components == prior["b"].coupled_components == ("a", "b")
    assert prior["c"].coupled_components == prior["d"].coupled_components == ("c", "d")
    assert {current[key].coupled_components for key in successor} == {successor}
    assert len({current[key].coupled_bundle_id for key in successor}) == 1
    assert all(current[key].node_id != prior[key].node_id for key in successor)
    assert all(current[key].node_id == prior[key].node_id for key in expected.keys() - set(successor))
    if len(edits) == 1:
        assert result.withdrawal_count == 0
    else:
        assert result.withdrawal_count == 1
        ticket = engine.withdrawal_tickets[-1]
        assert ticket.withdrawn_cut == tuple(sorted(edits))
        assert validate_withdrawal_ticket(ticket, engine.receipt_store,
                                          node_provenance=engine.receipt_node_provenance) == (True, "ok")
