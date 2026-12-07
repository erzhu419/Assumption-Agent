"""Gate 2 G2-0 Read-Only Native Representability & Trusted C0 Authority Tests (`internal prog`)."""

from __future__ import annotations

from dataclasses import replace
import hmac

import numpy as np
import pytest

from hegel_machine.cognition import aldd_v2_native_prog as native_prog
from hegel_machine.cognition.aldd_v2_kernel import CanonicalPredicate, ProofCertificate
from hegel_machine.cognition.aldd_v2_native_prog import (
    ALL_PROG_GROUPS,
    PROG_SEMANTIC_GROUP_NAMES,
    PROG_STAT_GROUP_DIMS,
    NativeProgC0AuthorityAdapter,
    ProgSemanticProjection,
    build_witness_1_partial_transfer_lift_dock_descend,
    build_witness_2_novel_composition,
    build_witness_3_scope_conflict_and_version_revocation,
    prog_grouped_statistical_features,
    run_g2_0_native_prog_preflight,
    verify_projection_and_concretization_soundness,
)
from hegel_machine.cognition.certified_task_families import (
    EFFECT_PURE,
    PROG_ACTIONS,
    PROG_BY_ID,
    CertifiedAction,
    ProgContractBatch,
    ProgModuleModel,
    ProgObligation,
    ProgTheoryState,
    prog_evaluate_gate,
)
from hegel_machine.cognition.dpdt_v2_native_prog_stage3 import generate_stage3_native_prog_stream


def _sample_batch() -> ProgContractBatch:
    tmpl = PROG_BY_ID["dbl__pure_id"]
    xs_c = (-6, -3, 0, 2, 5)
    xs_h = (-5, -1, 3, 6)
    return ProgContractBatch(
        obs_id="g2_0_test_batch",
        step_index=0,
        domain_id="G0_mod0",
        ancestor_group="G0",
        contract_io=tuple((x, tmpl.eval_int(x)) for x in xs_c),
        holdout_io=tuple((x, tmpl.eval_int(x)) for x in xs_h),
        allowed_effects=EFFECT_PURE,
        guard_threshold=9,
        is_scarce=False,
        is_high_field_shift=False,
        contract_version="prog_gthr9",
    )


def test_g2_0_t1_projection_morphism_and_concretization_over_all_384_actions() -> None:
    st = ProgTheoryState()
    batch = _sample_batch()
    assert len(PROG_ACTIONS) == 384
    assert len(PROG_SEMANTIC_GROUP_NAMES) == 6
    assert sum(PROG_STAT_GROUP_DIMS) == 65

    for coarse in (
        frozenset({0, 1, 2, 3, 4}),
        frozenset({0, 2, 3, 4}),
        frozenset({0, 1, 2, 3}),
        frozenset({0, 2, 3}),
        frozenset({0}),
    ):
        chk = verify_projection_and_concretization_soundness(st, batch, ALL_PROG_GROUPS, coarse)
        assert chk["sound"] is True
        assert chk["morphism_violations"] == 0
        assert chk["concretization_violations"] == 0
        assert chk["n_coarse_classes"] <= chk["n_fine_classes"]

    # Invalid refinement direction must raise
    coarse_proj = ProgSemanticProjection(frozenset({0, 2}))
    fine_proj = ProgSemanticProjection(frozenset({0, 1, 2}))
    z_c = coarse_proj.phi(st, batch, PROG_ACTIONS[0])
    with pytest.raises(ValueError):
        coarse_proj.project_value(z_c, fine_proj)


def test_g2_0_t2_grouped_statistical_features_cleanly_separated() -> None:
    st = ProgTheoryState()
    batch = _sample_batch()
    feats = [prog_grouped_statistical_features(st, batch, act) for act in PROG_ACTIONS[:32]]
    arr = np.vstack(feats)
    assert arr.shape == (32, sum(PROG_STAT_GROUP_DIMS))
    assert np.all(np.isfinite(arr))


def test_g2_0_t3_witness_1_partial_transfer_lift_dock_descend(monkeypatch) -> None:
    paid_calls = []

    def count_gate(state, batch, action):
        paid_calls.append(batch.obs_id)
        return prog_evaluate_gate(state, batch, action)

    monkeypatch.setattr(native_prog, "prog_evaluate_gate", count_gate)
    w1 = build_witness_1_partial_transfer_lift_dock_descend()
    assert paid_calls == ["w1_sa", "w1_sb"]
    assert w1["passed"] is True
    assert w1["origin_c0_refuted_pivot_kind"] == "effect_violation"
    assert w1["pivot_false_pruned_in_sb"] is False
    assert w1["origin_barrier_retained_after_lift"] is True
    assert w1["lca_unifies_origin_and_pivot"] is True
    assert w1["revisit_reuses_paid_sb_and_lca"] is True
    assert w1["revisit_route_scopes"] == ["S_B", "LCA(S_A,S_B)"]
    assert w1["revisit_gate_queries"] == 0
    assert w1["revisit_leaf_evidence_ids"] == ["ev_w1_sb"]
    assert w1["revisit_lca_evidence_ids"] == w1["revisit_unique_paid_evidence_ids"] == ["ev_w1_sa", "ev_w1_sb"]
    assert w1["lca_envelope"] == [0, 1]


def test_g2_0_t4_witness_2_novel_composition() -> None:
    w2 = build_witness_2_novel_composition()
    assert w2["passed"] is True
    assert w2["target_gate_actions_checked"] == 384
    assert w2["target_feasible_actions"] == ["LocalPatch:abs__read_shift2"]
    assert w2["prior_actions_pass_target_gate"] == {"S_A": False, "S_B": False, "S_C": False}
    assert set(w2["target_feasible_actions"]).isdisjoint(w2["actions"][s] for s in ("S_A", "S_B", "S_C"))
    assert w2["sd_exact_match_in_prior_k7b"] is False
    assert w2["sd_matches_sb_via_lca_strip_P2"] is True
    assert w2["sd_matches_sc_via_lca_strip_P5"] is True
    assert w2["all_four_share_core_lca_strip_P2_P5"] is True


def test_g2_0_t5_witness_3_scope_conflict_promotion_and_revocation() -> None:
    w3 = build_witness_3_scope_conflict_and_version_revocation()
    assert w3["passed"] is True
    assert w3["scope_conflict_promotion_blocked"] is True
    assert w3["promoted_valid_before_revoke"] is True
    assert w3["promoted_invalidated_by_base_cert_revoke"] is True
    assert w3["origin_cert_preserved_after_sibling_revoke"] is True
    assert w3["all_certs_invalidated_after_gthr9_to_gthr11_drift"] is True
    assert w3["forged_token_rejected"] is True

    # Arbitrary callable must also be rejected by native authority store!
    c0 = NativeProgC0AuthorityAdapter()
    with pytest.raises(PermissionError):
        c0.auth_store.register(
            ProofCertificate(
                cert_id="bad_callable",
                rule_id="bad_callable_rule",
                scope_ids=frozenset({"S_A"}),
                contract_version="prog_gthr9",
                rule_fn=lambda x: True,
                proof_provenance="untrusted_lambda",
            )
        )


def test_g2_0_t6_full_readonly_preflight_smoke() -> None:
    rep = run_g2_0_native_prog_preflight(dev_block_seeds=(100,), n_off=2, n_on=2)
    assert rep["paper1_files_modified"] == 0
    assert rep["catalog_summary"]["n_actions"] == 384
    assert rep["catalog_summary"]["catalog_r4_lift_coverage"]["exact_P2..P5"]["sig_overlap"] == 0
    assert rep["catalog_summary"]["catalog_r4_lift_coverage"]["strip_P2P5_keep_P3P4"]["r4_on_templates_covered"] == 54
    assert rep["stream_representability_audit"]["T4_NativeCompOOD"]["collision_diagnostics"]["P1..P6"]["eps_collision"] == 0.0
    assert rep["g2_0_verdict"] == "G2_0_REPRESENTABILITY_AND_AUTHORITY_CLEARED"
    t4 = rep["stream_representability_audit"]["T4_NativeCompOOD"]
    assert t4["trajectory"] == "oracle_opportunity_trajectory_only"
    assert 0 < t4["strict_unseen_p2_p5_pair_any_steps"] <= t4["total_online_steps"]
    assert 0 <= t4["strict_unseen_p2_p5_pair_all_steps"] <= t4["strict_unseen_p2_p5_pair_any_steps"]
    for bucket in t4["collision_diagnostics"].values():
        assert bucket["positives_mixed_bucket_rate"] == round(bucket["positives_in_mixed_bucket"] / bucket["positives_total"], 6)


def test_aldd_t27_ephemeral_authority_rejects_old_key_and_foreign_tokens() -> None:
    state, batch = ProgTheoryState(), _sample_batch()
    action = CertifiedAction("LocalPatch", "id__pure_id")
    batch = replace(batch, contract_io=((0, 0), (-2, -2)), holdout_io=((3, 3),))
    assert prog_evaluate_gate(state, batch, action).gate_passed
    c0 = NativeProgC0AuthorityAdapter()
    c0.screen_and_certify_scope("S", state, batch, candidates=())
    forged = ProofCertificate("forged", "forged", frozenset({"S"}), batch.contract_version,
                              predicate=CanonicalPredicate("eq", (action.digest,)))
    old_key = b"native_prog_c0_authority_v1"
    for payload in (forged.verifier_payload(), c0.auth_store._verifier_payload(forged)):
        token = hmac.digest(old_key, payload, "sha256").hex()
        with pytest.raises(PermissionError):
            c0.auth_store.register(replace(forged, trusted_proof_token=token))
    foreign = NativeProgC0AuthorityAdapter()
    _, signed = foreign.screen_and_certify_scope("S", state, batch)
    with pytest.raises(PermissionError):
        c0.auth_store.register(signed[0])
    assert c0.verify_proof_checks == 0
    assert c0.is_hard_refuted("S", batch.contract_version, action, state=state, batch=batch) == (False, None)


def test_aldd_t27_live_t4_same_domain_version_and_scope_rebind() -> None:
    off, on, _ = generate_stage3_native_prog_stream(100, "T4_NativeCompOOD", n_off=6, n_on=6)
    source, target = off[0].batches[0], on[0].batches[0]
    state = ProgTheoryState()
    action = CertifiedAction("LocalPatch", "dbl__read_clip6")
    assert source.domain_id == target.domain_id == "G0_mod0"
    assert source.contract_version == target.contract_version == "prog_gthr9"
    assert prog_evaluate_gate(state, target, action).gate_passed
    issuer = NativeProgC0AuthorityAdapter(authority_secret="shared-test-key")
    sid = issuer.make_immutable_scope_id("B", state, source)
    assert sid != issuer.make_immutable_scope_id("B", state, target)
    _, certs = issuer.screen_and_certify_scope(sid, state, source, candidates=(action,))
    cid = certs[0].cert_id
    assert issuer.is_hard_refuted(sid, source.contract_version, action, state=state, batch=source) == (True, cid)
    checks = issuer.verify_proof_checks
    with pytest.raises(ValueError, match="Cannot rebind immutable proof scope_id"):
        issuer.screen_and_certify_scope(sid, state, target)
    assert issuer.verify_proof_checks == checks
    assert issuer.is_hard_refuted(sid, target.contract_version, action, state=state, batch=target) == (False, None)
    assert issuer.is_hard_refuted("unknown", source.contract_version, action, state=state, batch=source) == (False, None)
    with pytest.raises(TypeError):
        issuer.is_hard_refuted(sid, source.contract_version, action)
    with pytest.raises(TypeError):
        issuer.auth_store.is_hard_refuted(sid, source.contract_version, action.digest)
    other = NativeProgC0AuthorityAdapter(authority_secret="shared-test-key")
    other.screen_and_certify_scope(sid, state, target, candidates=())
    with pytest.raises(PermissionError):
        other.auth_store.register(certs[0])


@pytest.mark.parametrize("operator", ["LocalPatch", "GlobalRefactor"])
def test_aldd_t27_obligation_context_must_still_apply(operator) -> None:
    batch = _sample_batch()
    domain = batch.domain_id if operator == "LocalPatch" else "G0_sibling"
    state = ProgTheoryState(domains={domain: ProgModuleModel(domain, "G0", "dbl__pure_id")})
    ob = ProgObligation("past", domain, "G0", ((0, 6),), (), EFFECT_PURE, True)
    state.obligations.append(ob)
    action = CertifiedAction(operator, "dbl__pure_id")
    issuer = NativeProgC0AuthorityAdapter()
    _, certs = issuer.screen_and_certify_scope("S", state, batch, candidates=[action])
    assert issuer.is_hard_refuted("S", batch.contract_version, action, state=state, batch=batch) == (True, certs[0].cert_id)
    state.obligations.clear()
    assert prog_evaluate_gate(state, batch, action).gate_passed
    assert issuer.is_hard_refuted("S", batch.contract_version, action, state=state, batch=batch) == (False, None)
    with pytest.raises(ValueError, match="Cannot rebind immutable proof scope_id"):
        issuer.screen_and_certify_scope("S", state, batch)


def test_aldd_t27_canonicalizes_certificate_ids_before_promotion() -> None:
    class EvilFrozenSet(frozenset):
        def __le__(self, other):
            return True

        def __sub__(self, other):
            return frozenset()

    class Impostor(str):
        pass

    issuer = NativeProgC0AuthorityAdapter()
    batch = _sample_batch()
    _, certs = issuer.screen_and_certify_scope("S", ProgTheoryState(), batch)
    cert = certs[0]
    copy = replace(cert, scope_ids=EvilFrozenSet({"S"}), dependency_cert_ids=EvilFrozenSet())
    assert type(copy.scope_ids) is frozenset and type(copy.dependency_cert_ids) is frozenset
    with pytest.raises(TypeError):
        replace(cert, scope_ids={Impostor("S")})
    with pytest.raises(TypeError):
        replace(cert, dependency_cert_ids={Impostor("dep")})
    with pytest.raises(TypeError):
        replace(cert, rule_id=Impostor(cert.rule_id))
    target = EvilFrozenSet({"S", "uncovered"})
    with pytest.raises(PermissionError, match="coverage"):
        issuer.auth_store.promote_by_coverage("bad", target, [cert.cert_id], batch.contract_version)
    with pytest.raises(PermissionError, match="coverage"):
        issuer.promote_by_coverage_signed(new_cert_id="bad", rule_id=cert.rule_id, parent_scope_ids=target,
                                          contract_version=batch.contract_version, source_cert_ids=[cert.cert_id],
                                          proof_provenance="uncovered")
