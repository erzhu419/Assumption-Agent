"""Focused regressions for the U5 Stage A/B protocol and prediction hot path."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

import external_real_science_long_worlds as long_worlds  # noqa: E402
import external_real_science_worlds as short_worlds  # noqa: E402
import reconcile_u5_real_science_manifest as cohort  # noqa: E402
from hegel_machine.cognition.m11_contracts import ConceptContract, TheoryNode, WorldObservation  # noqa: E402
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine  # noqa: E402
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState, evaluate_basis_term  # noqa: E402


@pytest.fixture
def scoped_theory() -> tuple[GlobalTheoryState, TheoryNode]:
    theory = GlobalTheoryState()
    theory.register_concept_node(ConceptContract(
        concept_id="c_scoped",
        input_roles=("__a0",),
        body_ir="p0 * __a0 + p1 + p2 * __a0 ** 2",
        parameter_names=("p0", "p1", "p2"),
        parameter_values={"p0": 2.0, "p1": 0.0, "p2": 0.0},
        parameter_scopes={"p0": "shared", "p1": "domain", "p2": "instance"},
        epistemic_status="active",
    ))
    node = TheoryNode(
        node_id="caller", domain="d0", layer_role="mid_mechanism", claim="scoped concept caller",
        basis_terms=["c_scoped(x)"], weights=[1.0],
        metadata={
            "domain_param_bindings": {"c_scoped": {"p1": 3.0}},
            "instance_param_bindings": {"c_scoped": {"p2": 0.5}},
        },
    )
    theory.upsert_node(node)
    return theory, theory.nodes[node.node_id]


def test_node_evaluation_has_no_theory_digest_calls(scoped_theory, monkeypatch):
    theory, node = scoped_theory
    original = GlobalTheoryState.theory_sha256
    digests = []

    def spy(state):
        digest = original(state)
        digests.append(digest)
        return digest

    monkeypatch.setattr(GlobalTheoryState, "theory_sha256", spy)
    context = theory.execution_context(domain=node.domain, node_id=node.node_id)
    assert digests == [context["theory_digest"]]
    assert context["domain_parameter_bindings"] == {"c_scoped": {"p1": 3.0}}
    assert context["instance_parameter_bindings"] == {"c_scoped": {"p2": 0.5}}
    x = np.array([[1.0], [2.0]])
    expected = evaluate_basis_term(
        node.basis_terms[0], {"x": x[:, 0]}, strict=True,
        concept_registry=context["concept_registry"],
        concept_param_bindings=context["parameter_bindings"],
    )
    np.testing.assert_array_equal(expected, [5.5, 9.0])
    digests.clear()
    np.testing.assert_array_equal(theory.evaluate_single_node(node, node.domain, ("x",), x), expected)
    assert digests == []


@pytest.mark.parametrize(("metadata", "other_domain", "error"), [
    ({"concept_param_bindings": {"c_scoped": {"p0": 8.0}}}, "d1", "Shared parameter"),
    ({"domain_param_bindings": {"c_scoped": {"p1": 8.0}}}, "d0", "Conflicting domain-scoped"),
    ({"instance_param_bindings": {"c_scoped": {"p1": 8.0}}}, None, "Domain-scoped parameter"),
    ({"domain_param_bindings": {"c_scoped": {"p2": 8.0}}}, None, "Instance-scoped parameter"),
    ({"concept_param_bindings": {"c_scoped": {"p2": 8.0}}}, None, "Conflicting instance parameter"),
])
def test_node_evaluation_preserves_parameter_scope_errors(scoped_theory, metadata, other_domain, error):
    theory, node = scoped_theory
    if other_domain is None:
        node.metadata.update(metadata)
    else:
        theory.upsert_node(replace(node, node_id="other", domain=other_domain, metadata=metadata))
    with pytest.raises(ValueError, match=error):
        theory.execution_context(domain=node.domain, node_id=node.node_id)
    with pytest.raises(ValueError, match=error):
        theory.evaluate_single_node(node, node.domain, ("x",), np.array([[1.0]]))


def test_nll_deduplicates_replay_but_not_independent_replication(scoped_theory):
    theory, _ = scoped_theory
    obs = WorldObservation("earlier", 0, "d0", ("x",), ((1.0,),), (6.0,), 0.1)
    replay = replace(obs, evidence_id="revisit", step_index=2, observable_context={"replay_of_evidence_id": "earlier"})
    independent = replace(obs, evidence_id="replication", step_index=1)
    bits = theory.unique_evidence_nll_bits([obs])
    assert 0 < bits < float("inf")
    assert obs.observation_digest() != replay.observation_digest()
    assert obs.measurement_content_digest() == replay.measurement_content_digest()
    assert theory.unique_evidence_nll_bits([obs, replay]) == bits
    assert theory.unique_evidence_nll_bits([replay, obs]) == bits
    assert theory.unique_evidence_nll_bits([obs, independent]) == 2 * bits

    # An acquisition ID alone is sufficient, but only when the measured batch agrees.
    acquired = replace(obs, observable_context={"acquisition_id": "batch"})
    reacquired = replace(independent, observable_context={"acquisition_id": "batch"})
    assert theory.unique_evidence_nll_bits([acquired, reacquired]) == bits
    assert theory.unique_evidence_nll_bits([acquired, replay]) == bits
    assert theory.unique_evidence_nll_bits([replay, acquired]) == bits
    changed = replace(replay, y_values=(7.0,))
    changed_bits = theory.unique_evidence_nll_bits([changed])
    assert theory.unique_evidence_nll_bits([obs, changed]) == pytest.approx(bits + changed_bits)


def test_transitive_replay_nll_and_fit_dedup_are_order_independent(scoped_theory):
    theory, _ = scoped_theory
    engine = DialecticalRevisionEngine(arm="FullHegel")
    original = WorldObservation("original", 0, "d0", ("x",), ((1.0,),), (6.0,), 0.8)
    r1 = replace(original, evidence_id="r1", step_index=1, observable_context={"replay_of_evidence_id": "original"})
    r2 = replace(original, evidence_id="r2", step_index=2, observable_context={"replay_of_evidence_id": "r1"})
    independent = replace(original, evidence_id="independent", step_index=3)
    bits = theory.unique_evidence_nll_bits([original])
    assert 0 < bits < float("inf")
    for batches in ([original, r1, r2], [r2, original, r1]):
        assert engine._deduplicate_batches(batches) == [original]
        assert theory.unique_evidence_nll_bits(batches) == bits
        assert engine._deduplicate_batches([*batches, independent]) == [original, independent]
        assert theory.unique_evidence_nll_bits([*batches, independent]) == 2 * bits

    # A different measured payload cannot be joined through a provenance edge.
    changed = replace(r1, y_values=(7.0,))
    assert len(engine._deduplicate_batches([r2, original, changed])) == 3
    assert theory.unique_evidence_nll_bits([r2, original, changed]) == pytest.approx(
        2 * bits + theory.unique_evidence_nll_bits([changed])
    )


@pytest.mark.parametrize(("build", "suite", "revisits"), [
    (short_worlds.build_real_science_lineage, "r1_yacht", 1),
    (short_worlds.build_real_science_lineage, "r2_airfoil", 2),
    (short_worlds.build_real_science_lineage, "r3_noaa_co2", 2),
    (short_worlds.build_real_science_lineage, "r4_nist_lab", 5),
    *[(long_worlds.build_long_real_science_lineage, suite, 4) for suite in long_worlds.LONG_REAL_SCIENCE_SUITES],
])
@pytest.mark.parametrize("variant", [0, 1])
def test_real_science_revisits_reference_earlier_public_batches(build, suite, revisits, variant):
    spec = build(suite, variant=variant)
    short_worlds.assert_real_science_zero_leakage(spec)
    earlier = {}
    count = 0
    for obs in spec.u4_spec.public_observations():
        context = obs.observable_context
        if (prior_id := context.get("replay_of_evidence_id")) is not None:
            assert context == {"acquisition_id": prior_id, "replay_of_evidence_id": prior_id}
            prior = earlier[prior_id]
            assert prior.step_index < obs.step_index
            assert prior.measurement_content_digest() == obs.measurement_content_digest()
            count += 1
        earlier[obs.evidence_id] = obs
    assert count == revisits


def test_cmapss_wording_identifies_simulation():
    source = Path(long_worlds.__file__).read_text(encoding="utf-8").lower()
    assert "physical turbofan simulation trajectories" in source
    assert "physical run-to-failure engines" not in source
    assert "physical hardware engines" not in source


def test_u5_cohort_manifest_reconciles_frozen_live_ledgers():
    manifest = cohort.reconcile_u5_real_science_manifest()
    assert manifest == json.loads((cohort.DEFAULT_EVIDENCE_DIR / cohort.MANIFEST_NAME).read_text())
    assert manifest["official_streams"] == 144
    assert manifest["official_completed_streams"] == 143
    assert manifest["official_calls"] == 3011
    assert manifest["aborted_calls"] == 22
    assert manifest["grand_total_live_calls"] == 3033
    assert manifest["global_unique_finalized_call_uuids"] == 3033
    assert manifest["cross_directory_call_uuid_overlap"] == 0
    assert manifest["commit_snapshots"] == {"091885b31": 32, "dca3c23c1": 112}
    assert len(manifest["official_runs"]) == 6
    for run in manifest["official_runs"]:
        assert run["sha256_manifest"]["verified"] is True
        assert run["sha256_manifest"]["entry_count"] > 0
    pre_guard = next(r for r in manifest["official_runs"] if r["commit"] == "091885b31")
    views = pre_guard["lineage_views"]
    assert (views["all_8"]["lineages"], views["clean_7"]["lineages"]) == (8, 7)
    assert views["clean_7"]["engine_error_count"] == 0
    assert views["excluded"]["lineage_id"] == "r2_real_01"
    assert views["excluded"]["engine_error_count"] == 3
    aborted, = manifest["aborted_attempts"]
    assert aborted["reason"] == "aborted_4worker_single_account_429_burst"
    assert aborted["official_completed_streams"] == 0
    assert aborted["sha256_manifest"]["exists"] is False
    assert len(aborted["unreceipted_in_flight_intents"]) == 2
    for field in ("prompt_tokens", "cached_tokens", "completion_tokens", "scope1_v2_known_tenths"):
        assert manifest["grand_total_live_call_ledger"][field] == (
            manifest["official_call_ledger"][field] + aborted["call_ledger"][field]
        )
