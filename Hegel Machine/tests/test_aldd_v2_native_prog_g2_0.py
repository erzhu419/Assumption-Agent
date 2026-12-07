"""Gate 2 G2-0 Read-Only Native Representability & Trusted C0 Authority Tests (`internal prog`)."""

from __future__ import annotations

import numpy as np
import pytest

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
    ProgTheoryState,
)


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


def test_g2_0_t3_witness_1_partial_transfer_lift_dock_descend() -> None:
    w1 = build_witness_1_partial_transfer_lift_dock_descend()
    assert w1["passed"] is True
    assert w1["origin_c0_refuted_pivot_kind"] == "effect_violation"
    assert w1["pivot_false_pruned_in_sb"] is False
    assert w1["origin_barrier_retained_after_lift"] is True
    assert w1["lca_unifies_origin_and_pivot"] is True
    assert w1["revisit_reuses_paid_sb_and_lca"] is True
    assert w1["lca_envelope"] == [0, 1]


def test_g2_0_t4_witness_2_novel_composition() -> None:
    w2 = build_witness_2_novel_composition()
    assert w2["passed"] is True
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
    assert rep["g2_0_verdict"] == "GO_FOR_G2_1_AFTER_TRIPLE_AUDIT"
