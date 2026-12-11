import ast
from dataclasses import fields, replace
import inspect

import pytest

from cepr_drift import proposers
from cepr_drift.suites.op_plan import build_op_plan_suite
from cepr_drift.suites.rule_repo import build_rule_repo_suite
from cepr_drift.types import EpisodePublicView, FORBIDDEN_PUBLIC_KEYS


def test_all_suite_views_and_verifier_closures_are_public():
    assert not {f.name for f in fields(EpisodePublicView)} & FORBIDDEN_PUBLIC_KEYS
    for stream in (build_rule_repo_suite() | build_op_plan_suite()).values():
        for episode in stream:
            view = episode.public_view
            for key in FORBIDDEN_PUBLIC_KEYS:
                assert not hasattr(view, key)
            closures = [(view.public_verifier, view.public_train_cases)]
            if view.val_slice_verifier:
                closures.append((view.val_slice_verifier, view.public_val_slices))
            if view.twin_verifier:
                closures.append((view.twin_verifier, view.feasible_twin_cases))
            for verifier, public_cases in closures:
                assert not vars(verifier).keys() & FORBIDDEN_PUBLIC_KEYS
                verifier = getattr(verifier, "primary", verifier)
                closed = inspect.getclosurevars(verifier).nonlocals
                assert not closed.keys() & FORBIDDEN_PUBLIC_KEYS
                for value in closed.values():
                    assert value is not episode and value is not episode.private_oracle
                    if isinstance(value, tuple):
                        assert value == public_cases
            for ctx in view.observable_contexts:
                assert not any("ood" in label.lower() or "poison" in label.lower()
                               for _, label in ctx.categorical)


@pytest.mark.parametrize("field", ["public_train_cases", "public_val_slices", "feasible_twin_cases"])
def test_nested_hidden_field_rejected_at_view_boundary(field):
    view = build_rule_repo_suite()["1A_etl_api"][0].public_view
    with pytest.raises(AssertionError, match="Leaked"):
        replace(view, **{field: ({"input": [{"nested": {"private_oracle": True}}]},)})


def test_receipts_bind_structured_input_independently_of_dict_insertion_order():
    view = build_rule_repo_suite()["1A_etl_api"][0].public_view
    first = replace(view, public_train_cases=({"row": {"a": 3, "b": 2}},))
    reordered = replace(view, public_train_cases=({"row": {"b": 2, "a": 3}},))
    changed = replace(view, public_train_cases=({"row": {"a": 2, "b": 3}},))
    assert first.input_digest() == reordered.input_digest() != changed.input_digest()


def test_online_sources_access_only_public_metadata_and_do_not_key_off_step():
    from cepr_drift import engine, _agents
    forbidden = FORBIDDEN_PUBLIC_KEYS | {
        "SuiteEpisodeBundle", "_hidden_hazard_cells", "build_rule_repo_suite", "build_op_plan_suite",
        "conservative_fallback_components", "native_classical_components",
    }
    for obj in (engine, _agents, proposers.ControlledProposer):
        tree = ast.parse(inspect.getsource(obj))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in forbidden
            if isinstance(node, ast.Name):
                assert node.id not in forbidden
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value not in forbidden
            if isinstance(node, ast.ImportFrom):
                assert not {alias.name for alias in node.names} & forbidden
            if isinstance(node, ast.Compare):
                names = {getattr(term, "attr", getattr(term, "id", "")) for term in ast.walk(node)}
                literals = [n for n in ast.walk(node) if isinstance(n, ast.Constant)
                            and isinstance(n.value, (int, tuple))]
                assert not ("step_idx" in names and literals)


def test_online_arms_and_controlled_proposer_ignore_shifted_clock():
    from cepr_drift.runner import BASELINES
    view = build_rule_repo_suite()["1A_etl_api"][0].public_view
    public_fields = {f.name for f in fields(view)} | {"input_digest", "observation_digests"}

    class AuditedView:
        def __init__(self, wrapped):
            self._wrapped = wrapped

        def __getattr__(self, name):
            assert name in public_fields, f"Unexpected online access to {name}"
            return getattr(self._wrapped, name)

    class AuditedProposer(proposers.ControlledProposer):
        def propose(self, request):
            assert isinstance(request.public_view, AuditedView)
            return super().propose(request)

    for name, agent_type in BASELINES.items():
        outputs = [agent_type(arm_name=name).run_episode(AuditedView(replace(view, step_idx=i)), AuditedProposer())
                   for i in (0, 91)]
        first, shifted = outputs
        assert first.components == shifted.components
        assert first.routing_decision == shifted.routing_decision
        assert first.public_verdict == shifted.public_verdict
        assert first.cost_entry.llm_calls == shifted.cost_entry.llm_calls
        assert shifted.cost_entry.step_idx == 91
