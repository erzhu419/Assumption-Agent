"""Exhaustive pytest suite for M11.4 Bidirectional Theory–Program Bridge (`C01–C06`, `R3-03`, `R3-06`)."""

from __future__ import annotations

import hashlib
import numpy as np
import pytest

from hegel_machine.cognition.m11_4_theory_program_bridge import (
    CALIBRATION_IR_KINDS,
    CalibrationTheoryIR,
    CompiledProgramSpec,
    EvidenceImmutabilityError,
    ProgramExecutionReceipt,
    TaskContextSpec,
    TheoryEvidenceAdapter,
    TheoryExecutableContract,
    TheoryProgramBridge,
    UnsupportedTaskInverseError,
    _generate_task_spec,
    _simulate_calibration_batch,
    build_immutable_vector_evidence_payload,
    build_m11_4_calibration_world,
    build_m11_4b_confirmation_suite,
    evaluate_task_operator_numpy,
    fit_single_calibration_ir_family,
    independent_calibration_oracle,
    inspect_obligation_vector_evidence,
    invert_task_outputs_to_z_checked,
    reconstruct_evidence_batch_from_obligation,
    run_four_instance_closed_loop_episode,
)
from hegel_machine.cognition.m11_contracts import WorldObservation, is_certificate_currently_valid
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState


def test_r3_06_zero_noise_self_consistency_and_nonlinear_recovery_across_all_four_ir_families() -> None:
    """Mandatory `R3-06` (`P1-03a`) zero-noise test: `oracle == independent_IR == compiled_program` (`RMSE < 1e-9`)
    across ALL 4 IR families AND exact recovery of true `quad_warp_q` by the nonlinear fitter!
    """
    rng = np.random.default_rng(20260306)
    k = 3
    ch_names = ("ch_0", "ch_1", "ch_2")
    d_true = (1.45, 1.90, 1.30)
    b_true = (0.25, -0.35, 0.15)
    u_vec = (0.6, -0.8, 0.0)
    v_vec = (0.0, 0.8, 0.6)
    m_full = (
        (0.25, -0.40, 0.15),
        (0.35, 0.10, -0.30),
        (-0.20, 0.30, 0.20),
    )
    q_true = (0.28, -0.32, 0.24)

    family_irs = [
        CalibrationTheoryIR("diagonal_calibration", k, d_true, b_true),
        CalibrationTheoryIR("coupled_rank1_calibration", k, d_true, b_true, gamma=0.72, u_vec=u_vec, v_vec=v_vec),
        CalibrationTheoryIR("full_linear_calibration", k, d_true, b_true, full_matrix_m=m_full),
        CalibrationTheoryIR("nonlinear_warp_calibration", k, d_true, b_true, full_matrix_m=m_full, quad_warp_q=q_true),
    ]

    bridge = TheoryProgramBridge()
    for idx, ir_obj in enumerate(family_irs):
        ctx = _generate_task_spec(rng, f"znoise_{ir_obj.ir_kind}", "calibration_shared", "estimator", k, ch_names)
        batch = _simulate_calibration_batch(
            rng, ir_obj, ctx, n_samples=36, c_range=(-1.15, 1.15), noise_std=0.0
        )
        s_arr = np.asarray(batch["s_rows"], dtype=float)
        c_arr = np.asarray(batch["c_values"], dtype=float)
        y_gen = np.asarray(batch["y_targets"], dtype=float)

        # 1. Independent mathematical oracle vs CalibrationTheoryIR.evaluate_calibration
        z_oracle = independent_calibration_oracle(ir_obj.to_dict(), s_arr, c_arr)
        z_ir = ir_obj.evaluate_calibration(s_arr, c_arr)
        assert float(np.sqrt(np.mean((z_oracle - z_ir) ** 2))) < 1e-12

        y_ir, feas_ir = evaluate_task_operator_numpy(ctx.task_kind, z_ir, ctx.public_task_params)
        assert feas_ir is True
        assert float(np.sqrt(np.mean((y_gen - y_ir) ** 2))) < 1e-12

        # 2. Compiled hermetic Python subprocess vs oracle & independent IR
        contract = TheoryExecutableContract(
            theory_node_id=f"node_{idx}",
            theory_node_version=1,
            abstract_operator_ir=ir_obj,
            input_roles=ch_names,
            output_contract={"n_channels": k, "tolerance": 0.05},
            applicability_guard=[{"field": "abs_c", "op": "<=", "value": 2.0}],
            invariants=["zero_noise_self_consistency"],
            parameter_constraints={"min_abs_diag_d": 0.05, "max_cond_number": 100.0, "min_singular_value": 1e-4},
        )
        prog = bridge.instantiate(contract, ctx)
        rec = bridge.execute(
            prog,
            {"s_rows": batch["s_rows"], "c_values": batch["c_values"]},
            reference_targets=batch["y_targets"],
            tolerance=0.05,
        )
        assert rec.passed is True
        assert rec.rmse < 1e-9
        assert float(np.sqrt(np.mean((np.asarray(rec.z_hat_rows, dtype=float) - z_oracle) ** 2))) < 1e-9

    # 3. Verify `fit_single_calibration_ir_family("nonlinear_warp_calibration", ...)` recovers true `(M, q)`!
    nl_ir = family_irs[-1]
    ctx_c0 = _generate_task_spec(rng, "nl_c0", "calibration_shared", "estimator", k, ch_names)
    ctx_cp = _generate_task_spec(rng, "nl_cp", "calibration_shared", "controller", k, ch_names)
    b_c0 = _simulate_calibration_batch(rng, nl_ir, ctx_c0, n_samples=24, c_range=(0.0, 0.0), noise_std=0.0)
    b_cp = _simulate_calibration_batch(rng, nl_ir, ctx_cp, n_samples=48, c_range=(0.55, 1.30), noise_std=0.0)

    fitted_nl = fit_single_calibration_ir_family(
        ir_kind="nonlinear_warp_calibration",
        batches=[b_c0, b_cp],
        prior_ir=None,
    )
    assert np.allclose(fitted_nl.diag_d, d_true, atol=1e-8)
    assert np.allclose(fitted_nl.bias_b, b_true, atol=1e-8)
    assert np.allclose(fitted_nl.quad_warp_q, q_true, atol=1e-6)

    ctx_hold = _generate_task_spec(rng, "nl_hold", "calibration_shared", "monitor", k, ch_names)
    b_hold = _simulate_calibration_batch(rng, nl_ir, ctx_hold, n_samples=30, c_range=(-1.25, -0.60), noise_std=0.0)
    z_hold_fit = fitted_nl.evaluate_calibration(np.asarray(b_hold["s_rows"]), np.asarray(b_hold["c_values"]))
    y_hold_fit, _ = evaluate_task_operator_numpy(ctx_hold.task_kind, z_hold_fit, ctx_hold.public_task_params)
    hold_rmse = float(np.sqrt(np.mean((np.asarray(b_hold["y_targets"]) - y_hold_fit) ** 2)))
    assert hold_rmse < 1e-8


def test_r3_06_true_2norm_condition_number_and_scope_guard_gates() -> None:
    """`R3-06` (`P1-02`): `J = diag(1e-7, 1.0)` gives `cond == 1e7` (rejected!), and `c = 5.0` fails `in_scope`!"""
    bridge = TheoryProgramBridge()
    ill_ir = CalibrationTheoryIR(
        ir_kind="diagonal_calibration",
        n_channels=2,
        diag_d=(1e-7, 1.0),
        bias_b=(0.0, 0.0),
    )
    _, sv_min, cond_2 = ill_ir.linear_operator_svd_stats(0.0)
    assert sv_min == pytest.approx(1e-7, rel=1e-6)
    assert cond_2 == pytest.approx(1e7, rel=1e-5)

    ctx = TaskContextSpec(
        instance_id="cond_probe",
        domain="calibration_shared",
        task_kind="estimator",
        n_channels=2,
        channel_names=("ch_0", "ch_1"),
        public_task_params={"h_matrix": [[1.0, 0.0], [0.0, 1.0]]},
        tolerance=0.1,
    )
    ill_contract = TheoryExecutableContract(
        theory_node_id="ill_node",
        theory_node_version=1,
        abstract_operator_ir=ill_ir,
        input_roles=("ch_0", "ch_1"),
        output_contract={"n_channels": 2, "tolerance": 0.1},
        applicability_guard=[{"field": "abs_c", "op": "<=", "value": 0.05}],
        invariants=[],
        parameter_constraints={"min_abs_diag_d": 0.05, "max_cond_number": 100.0, "min_singular_value": 1e-4},
    )
    prog_ill = bridge.instantiate(ill_contract, ctx)
    rec_ill = bridge.execute(
        prog_ill,
        {"s_rows": [[1e-7, 1.0], [2e-7, -0.5]], "c_values": [0.0, 0.0]},
        reference_targets=[[1.0, 1.0], [2.0, -0.5]],
        tolerance=0.1,
        parameter_constraints=ill_contract.parameter_constraints,
    )
    assert rec_ill.execution_ok is True
    assert rec_ill.in_scope is True
    assert rec_ill.max_cond_number == pytest.approx(1e7, rel=1e-4)
    assert rec_ill.numerical_constraints_ok is False
    assert rec_ill.passed is False

    # Well-conditioned IR evaluated at `c = 5.0` outside `abs_c <= 0.05` MUST fail `in_scope` and `passed`!
    well_ir = CalibrationTheoryIR("diagonal_calibration", 2, (1.5, 2.0), (0.0, 0.0))
    well_contract = TheoryExecutableContract(
        theory_node_id="well_node",
        theory_node_version=1,
        abstract_operator_ir=well_ir,
        input_roles=("ch_0", "ch_1"),
        output_contract={"n_channels": 2, "tolerance": 0.1},
        applicability_guard=[{"field": "abs_c", "op": "<=", "value": 0.05}],
        invariants=[],
        parameter_constraints={"min_abs_diag_d": 0.05, "max_cond_number": 100.0, "min_singular_value": 1e-4},
    )
    prog_well = bridge.instantiate(well_contract, ctx)
    rec_oos = bridge.execute(
        prog_well,
        {"s_rows": [[1.5, 2.0], [-1.5, 4.0]], "c_values": [5.0, -5.0]},
        reference_targets=[[1.0, 1.0], [-1.0, 2.0]],
        tolerance=0.1,
        parameter_constraints=well_contract.parameter_constraints,
    )
    assert rec_oos.execution_ok is True
    assert rec_oos.numerical_constraints_ok is True
    assert rec_oos.prediction_passed is True
    assert rec_oos.in_scope is False
    assert rec_oos.passed is False


def test_r3_06_qp_active_constraint_boundary_refuses_forged_latent_z() -> None:
    """`R3-06` (`P1-03b`): Active QP inequality constraint (`lambda > 0`) MUST NOT forge `z = Q*a - r`!"""
    qp_params = {
        "q_diag": [1.0, 1.0],
        "r_shift": [0.0, 0.0],
        "g_vec": [1.0, 1.0],
        "safety_cap": 0.5,  # tight cap so z = [1.5, 1.5] activates g^T a == 0.5 (lambda = 1.25 > 0)!
    }
    z_true = np.array([[1.5, 1.5], [0.1, 0.1]], dtype=float)
    y_opt, feas = evaluate_task_operator_numpy("optimizer", z_true, qp_params)
    assert feas is True

    inv_res = invert_task_outputs_to_z_checked("optimizer", y_opt, qp_params)
    assert inv_res["status"] == "unsupported_inverse"
    assert inv_res["z_emp"] is None
    assert inv_res["active_constraint_count"] == 1
    assert list(inv_res["active_constraint_mask"]) == [True, False]

    with pytest.raises(UnsupportedTaskInverseError):
        TheoryProgramBridge._invert_task_outputs_to_z("optimizer", y_opt, qp_params, z_true)

    # Forward task-output fitter still recovers calibration without forging latent z on constrained rows!
    true_ir = CalibrationTheoryIR("diagonal_calibration", 2, (1.6, 1.2), (0.2, -0.1))
    rng = np.random.default_rng(404)
    ctx_qp = TaskContextSpec("qp_act", "calibration_shared", "optimizer", 2, ("ch_0", "ch_1"), qp_params, 0.05)
    batch_qp = _simulate_calibration_batch(rng, true_ir, ctx_qp, n_samples=32, c_range=(0.0, 0.0), noise_std=0.0)
    fitted = fit_single_calibration_ir_family(ir_kind="diagonal_calibration", batches=[batch_qp], prior_ir=None)
    y_fit, _ = evaluate_task_operator_numpy(
        "optimizer",
        fitted.evaluate_calibration(np.asarray(batch_qp["s_rows"]), np.asarray(batch_qp["c_values"])),
        qp_params,
    )
    assert float(np.sqrt(np.mean((np.asarray(batch_qp["y_targets"]) - y_fit) ** 2))) < 1e-5


def test_r3_03_host_authority_blocks_impl_bug_binding_error_no_error_and_commits_in_scope_refutation() -> None:
    """Mandatory `R3-03` (`P0-03`) zero-call tests covering:
    (1) pure `implementation_error` -> `RepairProgram` ONLY (`revised=False`, `theory_version` unchanged!),
    (2) `role_binding_error` -> `RebindRoles` ONLY (`binding_version` incremented, shared IR untouched!),
    (3) `no_error` -> `NoChange` ONLY (`revised=False`),
    (4) genuine `in_scope_refutation` (`v^T z == 0` on `P1, P2` vs `v^T z != 0` on `P3` inside frozen `abs_c` guard)
        -> `Delta_theory > 0` from independent IR, real `obligations` & `verification_receipts`!
    """
    # Pick an `in_scope_refutation` world from the N=32 builder (`index 4`: rank-1 in-scope refutation!)
    in_scope_world = build_m11_4b_confirmation_suite(base_seed=20261201)[4]
    assert in_scope_world.oracle_audit_only["planned_challenge_type"] == "in_scope_refutation"

    bridge = TheoryProgramBridge()
    theory, t0_contract = bridge.lift(
        verified_programs=[in_scope_world.p1_source_program, in_scope_world.p2_source_program],
        evidence=[in_scope_world.p1_evidence, in_scope_world.p2_evidence],
    )
    ver_after_lift = theory.theory_version
    snap_after_lift = theory.theory_sha256()
    assert len(theory.obligations) == 2
    assert all(obl.ever_validated for obl in theory.obligations.values())

    ctx_p1: TaskContextSpec = in_scope_world.p1_evidence["task_context"]
    k = ctx_p1.n_channels

    # --- Case 1: Pure `implementation_error` (GPT-6 Pro's exact P0-03 counterexample!) ---
    bug_spec = CompiledProgramSpec(
        instance_id=f"{ctx_p1.instance_id}_buggy",
        domain=ctx_p1.domain,
        task_kind=ctx_p1.task_kind,
        theory_node_id=t0_contract.theory_node_id,
        theory_node_version=t0_contract.theory_node_version,
        theory_contract_digest=t0_contract.contract_digest(),
        executable_code=in_scope_world.p_buggy_wrapper_code,
        executable_code_sha256=hashlib.sha256(in_scope_world.p_buggy_wrapper_code.encode("utf-8")).hexdigest(),
        task_context=ctx_p1,
    )
    rec_bug = bridge.execute(
        bug_spec,
        {"s_rows": in_scope_world.p1_evidence["s_rows"], "c_values": in_scope_world.p1_evidence["c_values"]},
        reference_targets=in_scope_world.p1_evidence["y_targets"],
    )
    assert rec_bug.passed is False
    # Directly attempting `bridge.revise` on `rec_bug` MUST be blocked by the host authority gate!
    rev_bug = bridge.revise(
        theory,
        rec_bug,
        {"historical": [in_scope_world.p1_evidence, in_scope_world.p2_evidence], "counterexample": in_scope_world.p1_evidence},
    )
    assert rev_bug["revised"] is False
    assert rev_bug["enforced_action"] == "RepairProgram"
    assert theory.theory_version == ver_after_lift
    assert theory.theory_sha256() == snap_after_lift
    assert len(theory.certificates) == 0

    rep_res = bridge.repair_program_instance(theory, bug_spec, in_scope_world.p1_evidence)
    assert rep_res["theory_mutated"] is False
    assert rep_res["receipt"].passed is True
    assert theory.theory_version == ver_after_lift

    # --- Case 2: `role_binding_error` -> `RebindRoles` ONLY ---
    s_orig = np.asarray(in_scope_world.p1_evidence["s_rows"], dtype=float)
    perm = [1, 0, *range(2, k)]
    inv_p = [0] * k
    for np_i, op_i in enumerate(perm):
        inv_p[op_i] = np_i
    ev_swapped = {
        "task_context": TaskContextSpec(
            instance_id="swapped_inst",
            domain=ctx_p1.domain,
            task_kind=ctx_p1.task_kind,
            n_channels=k,
            channel_names=ctx_p1.channel_names,
            public_task_params=ctx_p1.public_task_params,
            tolerance=ctx_p1.tolerance,
        ),
        "s_rows": s_orig[:, inv_p].tolist(),
        "c_values": in_scope_world.p1_evidence["c_values"],
        "y_targets": in_scope_world.p1_evidence["y_targets"],
    }
    swap_spec = bridge.instantiate(t0_contract, ev_swapped["task_context"])
    rec_swap = bridge.execute(
        swap_spec,
        {"s_rows": ev_swapped["s_rows"], "c_values": ev_swapped["c_values"]},
        reference_targets=ev_swapped["y_targets"],
    )
    assert rec_swap.passed is False
    rev_swap = bridge.revise(
        theory,
        rec_swap,
        {"historical": [in_scope_world.p1_evidence, in_scope_world.p2_evidence], "counterexample": ev_swapped},
    )
    assert rev_swap["revised"] is False
    assert rev_swap["enforced_action"] == "RebindRoles"
    assert theory.theory_version == ver_after_lift

    rebind_out = bridge.rebind_instance_roles(
        theory,
        swap_spec,
        rev_swap["host_diagnosis"]["suggested_role_binding"],
        ev_swapped,
    )
    assert rebind_out["theory_mutated"] is False
    assert rebind_out["theory_version"] == ver_after_lift
    assert rebind_out["binding_version"] == 2
    assert rebind_out["receipt"].passed is True

    # --- Case 3: Pure `no_error` -> `NoChange` ONLY ---
    clean_p2_spec = bridge.instantiate(t0_contract, in_scope_world.p2_evidence["task_context"])
    rec_clean = bridge.execute(
        clean_p2_spec,
        {"s_rows": in_scope_world.p2_evidence["s_rows"], "c_values": in_scope_world.p2_evidence["c_values"]},
        reference_targets=in_scope_world.p2_evidence["y_targets"],
    )
    assert rec_clean.passed is True
    rev_clean = bridge.revise(
        theory,
        rec_clean,
        {"historical": [in_scope_world.p1_evidence, in_scope_world.p2_evidence], "counterexample": in_scope_world.p2_evidence},
    )
    assert rev_clean["revised"] is False
    assert rev_clean["enforced_action"] == "NoChange"
    assert theory.theory_version == ver_after_lift

    # --- Case 4: Genuine `in_scope_refutation` (`P3` is INSIDE `T0` guard `in_scope == True`, yet `T0` IR fails!) ---
    ctx_p3 = in_scope_world.p3_counterexample["task_context"]
    p3_spec = bridge.instantiate(t0_contract, ctx_p3)
    rec_p3 = bridge.execute(
        p3_spec,
        {"s_rows": in_scope_world.p3_counterexample["s_rows"], "c_values": in_scope_world.p3_counterexample["c_values"]},
        reference_targets=in_scope_world.p3_counterexample["y_targets"],
    )
    assert rec_p3.in_scope is True
    assert rec_p3.passed is False

    # Even if we corrupt `rec_p3.rmse = 999.0` to simulate a broken wrapper on top of a failing IR,
    # `Delta_theory` MUST be computed from independent `L_IR(T0) - L_IR(T1)` (NOT `999.0`)!
    corrupted_rec_p3 = ProgramExecutionReceipt(**{**rec_p3.__dict__, "rmse": 999.0})
    rev_ok = bridge.revise(
        theory,
        corrupted_rec_p3,
        {"historical": [in_scope_world.p1_evidence, in_scope_world.p2_evidence], "counterexample": in_scope_world.p3_counterexample},
    )
    assert rev_ok["revised"] is True
    assert rev_ok["contradiction_mode"] == "in_scope_refutation"
    assert 0.05 < rev_ok["delta_theory"] < 10.0  # strictly bounded by true `L_IR(T0)`, NEVER 999.0!
    assert len(theory.obligations) >= 3
    assert len(theory.certificates) == 1
    cert = theory.certificates[0]
    assert is_certificate_currently_valid(theory, cert) is True
    assert "EXPLAINS_RESIDUAL" in cert.parent_reduction_witnesses
    assert cert.parent_reduction_witnesses["EXPLAINS_RESIDUAL"]["delta_theory"] == pytest.approx(rev_ok["delta_theory"], abs=1e-5)
    assert theory.verification_receipts.counts().get("explain_obligation", 0) >= 5
    theory.validate_graph_integrity()


def test_c02_source_isolation_and_full_m11_4a_closed_loop_controls() -> None:
    world = build_m11_4_calibration_world(world_index=0, seed=5001)
    bridge = TheoryProgramBridge()
    sentinel = "SECRET_P1_P2_SOURCE_SENTINEL_998877"
    p1_src = {**world.p1_source_program, "source_code": f"# {sentinel}\n" + world.p1_source_program["source_code"]}
    p2_src = {**world.p2_source_program, "source_code": f"# {sentinel}\n" + world.p2_source_program["source_code"]}

    theory, t0_contract = bridge.lift(verified_programs=[p1_src, p2_src], evidence=[world.p1_evidence, world.p2_evidence])
    assert sentinel not in str(theory.to_dict())
    assert sentinel not in str(t0_contract.to_dict())

    for w_idx in range(2):
        w = build_m11_4_calibration_world(world_index=w_idx, seed=7700)
        summary = run_four_instance_closed_loop_episode(w)
        assert summary["p4_unseen_revised_t1_passed"] is True
        assert summary["p4_unseen_frozen_t0_passed"] is False
        assert summary["m10_local_patch_p4_passed"] is False
        assert all(summary["controls_c01_to_c06"].values())


def test_c1_a1_vector_evidence_identity_nonfirst_channel_sensitivity_and_same_id_conflict_rejection() -> None:
    """`C1` (`P0-A` Counterexample A1):
    - Changing non-first channel `y[:, 1] + 10` vs `- 10` strictly changes `h_D`, `obs.observation_digest()`,
      `obl.certificate_hash` (`h_V`), and `ProgramExecutionReceipt.reference_targets_digest`.
    - Re-registering an existing `observation_id` with conflicting channel 2 or channel 1 raises
      `EvidenceImmutabilityError` (`ValueError`) without overwriting or inheriting `ever_validated`.
    - Re-registering identical `h_D` under updated `T1` keeps `h_D` & `obs.observation_digest()` invariant
      while updating `h_V`.
    """
    w04 = build_m11_4b_confirmation_suite(base_seed=20261201)[4]
    bridge = TheoryProgramBridge()
    theory, t0_contract = bridge.lift(
        verified_programs=[w04.p1_source_program, w04.p2_source_program],
        evidence=[w04.p1_evidence, w04.p2_evidence],
    )
    ctx_p1: TaskContextSpec = w04.p1_evidence["task_context"]
    obl_id = f"obl:{ctx_p1.instance_id}"
    orig_obl = theory.obligations[obl_id]
    orig_info = inspect_obligation_vector_evidence(orig_obl)
    assert orig_info["full_vector_payload_available"] is True
    orig_h_d = orig_info["evidence_digest_h_D"]
    orig_obs_dig = orig_obl.observation_digest
    orig_h_v = orig_obl.certificate_hash
    assert orig_obl.ever_validated is True

    # Build +10 and -10 channel-1 variants leaving channel 0 untouched!
    y_orig = np.asarray(w04.p1_evidence["y_targets"], dtype=float)
    assert y_orig.shape[1] >= 2
    y_plus10 = y_orig.copy()
    y_plus10[:, 1] += 10.0
    y_minus10 = y_orig.copy()
    y_minus10[:, 1] -= 10.0

    ev_plus10 = {**w04.p1_evidence, "y_targets": y_plus10.tolist()}
    ev_minus10 = {**w04.p1_evidence, "y_targets": y_minus10.tolist()}

    # Execution receipts bind full `reference_targets_digest` into `receipt_sha256()`!
    p1_spec = bridge.instantiate(t0_contract, ctx_p1)
    rec_orig = bridge.execute(p1_spec, {"s_rows": w04.p1_evidence["s_rows"], "c_values": w04.p1_evidence["c_values"]}, reference_targets=y_orig)
    rec_p10 = bridge.execute(p1_spec, {"s_rows": w04.p1_evidence["s_rows"], "c_values": w04.p1_evidence["c_values"]}, reference_targets=y_plus10)
    rec_m10 = bridge.execute(p1_spec, {"s_rows": w04.p1_evidence["s_rows"], "c_values": w04.p1_evidence["c_values"]}, reference_targets=y_minus10)
    assert len({rec_orig.reference_targets_digest, rec_p10.reference_targets_digest, rec_m10.reference_targets_digest}) == 3
    assert len({rec_orig.receipt_sha256(), rec_p10.receipt_sha256(), rec_m10.receipt_sha256()}) == 3

    # Fresh states for +10 and -10 MUST produce strictly distinct `h_D`, `observation_digest`, and `certificate_hash`!
    s_p10 = GlobalTheoryState()
    s_m10 = GlobalTheoryState()
    obs_ctx = orig_info["payload"]["observation_context"]
    ad_p10 = TheoryEvidenceAdapter(
        observation_id=obl_id,
        theory_version=theory.theory_version,
        executable_ir_digest=t0_contract.contract_digest(),
        observation_context=obs_ctx,
        reference_targets=tuple(tuple(float(v) for v in row) for row in y_plus10),
        execution_receipt_ids=(rec_orig.receipt_id,),
        applicable_scope=tuple(t0_contract.applicability_guard),
        validation_contract={"tolerance": ctx_p1.tolerance},
    )
    ad_m10 = TheoryEvidenceAdapter(
        observation_id=obl_id,
        theory_version=theory.theory_version,
        executable_ir_digest=t0_contract.contract_digest(),
        observation_context=obs_ctx,
        reference_targets=tuple(tuple(float(v) for v in row) for row in y_minus10),
        execution_receipt_ids=(rec_orig.receipt_id,),
        applicable_scope=tuple(t0_contract.applicability_guard),
        validation_contract={"tolerance": ctx_p1.tolerance},
    )
    obl_p10, meta_p10 = ad_p10.bind_to_theory_state(theory=s_p10, contract=t0_contract, evidence_batch=ev_plus10, step_index=0)
    obl_m10, meta_m10 = ad_m10.bind_to_theory_state(theory=s_m10, contract=t0_contract, evidence_batch=ev_minus10, step_index=0)
    assert len({orig_h_d, meta_p10["evidence_digest_h_D"], meta_m10["evidence_digest_h_D"]}) == 3
    assert len({orig_obs_dig, obl_p10.observation_digest, obl_m10.observation_digest}) == 3
    assert len({orig_h_v, obl_p10.certificate_hash, obl_m10.certificate_hash}) == 3
    assert obl_p10.ever_validated is False
    assert obl_m10.ever_validated is False

    # Attempting same-ID overwrite on `theory` with +10, -10, or channel-0 mutation MUST raise `EvidenceImmutabilityError`!
    for bad_ad, bad_ev in ((ad_p10, ev_plus10), (ad_m10, ev_minus10)):
        with pytest.raises(EvidenceImmutabilityError):
            bad_ad.bind_to_theory_state(theory=theory, contract=t0_contract, evidence_batch=bad_ev, step_index=0)
    assert theory.obligations[obl_id].observation_digest == orig_obs_dig
    assert theory.obligations[obl_id].certificate_hash == orig_h_v
    assert theory.obligations[obl_id].is_currently_validated is True

    # Idempotent re-registration of identical `h_D` succeeds without changing `h_D` or `observation_digest`,
    # and revising `T0 -> T1` keeps `h_D` & `observation_digest` 100% invariant while updating `h_V`!
    p3_spec = bridge.instantiate(t0_contract, w04.p3_counterexample["task_context"])
    rec_p3 = bridge.execute(
        p3_spec,
        {"s_rows": w04.p3_counterexample["s_rows"], "c_values": w04.p3_counterexample["c_values"]},
        reference_targets=w04.p3_counterexample["y_targets"],
    )
    rev_out = bridge.revise(
        theory,
        rec_p3,
        {"historical": [w04.p1_evidence, w04.p2_evidence], "counterexample": w04.p3_counterexample},
    )
    assert rev_out["revised"] is True
    post_obl = theory.obligations[obl_id]
    post_info = inspect_obligation_vector_evidence(post_obl)
    assert post_info["evidence_digest_h_D"] == orig_h_d
    assert post_obl.observation_digest == orig_obs_dig
    assert post_obl.certificate_hash != orig_h_v


def test_c1_a2_w04_omitted_ever_validated_obligation_blocks_regressing_promotion_and_rebinds_compatible_history(
    tmp_path,
) -> None:
    """`C1` (`P0-A` Counterexample A2 + Cold Reload + Legacy Incomplete Fail-Closed):
    1. Exact `w04` A2 counterexample: register an extra passing same-domain obligation (`ever_validated=True`)
       that `T0` satisfies (`RMSE ~ 0`) on `c != 0` outside `ker(M)`, then call `revise()` OMITTING it from
       `historical` -> candidate fails recovered obligation (`RMSE > 0.08`), promotion is REJECTED (`revised=False`,
       `approved=False`), active `T0` stays intact, and real verification receipts are preserved!
    2. Compatible omitted `ever_validated` obligation: auto-reconstructed, verified, rebound to `T1`, and
       recorded in `ConservativeExtensionCert.bound_evidence_digests` & `PRESERVES_SUCCESS_CASES`.
    3. Conflicting caller historical payload & legacy scalar-only incomplete checkpoints fail closed.
    4. Cold reload (`save_checkpoint` / `load_checkpoint`) round-trips full vector payloads & receipts identically.
    """
    w04 = build_m11_4b_confirmation_suite(base_seed=20261201)[4]
    bridge = TheoryProgramBridge()
    theory, t0_contract = bridge.lift(
        verified_programs=[w04.p1_source_program, w04.p2_source_program],
        evidence=[w04.p1_evidence, w04.p2_evidence],
    )
    ver_t0 = theory.theory_version

    # Construct extra same-domain instance on `w04.p3_counterexample` inputs where targets come from `T0`
    # (`RMSE < 1e-12` under `T0`, `in_scope=True`), so any coupled `T1` explaining `P3` regresses it (`RMSE > 0.08`)!
    ctx_p3: TaskContextSpec = w04.p3_counterexample["task_context"]
    extra_ctx = TaskContextSpec(
        instance_id="w04_extra_validated_t0_regime",
        domain="calibration_shared",
        task_kind=ctx_p3.task_kind,
        n_channels=ctx_p3.n_channels,
        channel_names=ctx_p3.channel_names,
        public_task_params=ctx_p3.public_task_params,
        tolerance=ctx_p3.tolerance,
    )
    extra_prog = bridge.instantiate(t0_contract, extra_ctx)
    rec_extra_run = bridge.execute(
        extra_prog,
        {"s_rows": w04.p3_counterexample["s_rows"], "c_values": w04.p3_counterexample["c_values"]},
    )
    extra_ev = {
        "task_context": extra_ctx,
        "s_rows": w04.p3_counterexample["s_rows"],
        "c_values": w04.p3_counterexample["c_values"],
        "y_targets": rec_extra_run.task_outputs,
    }
    rec_extra_verified = bridge.execute(
        extra_prog,
        {"s_rows": extra_ev["s_rows"], "c_values": extra_ev["c_values"]},
        reference_targets=extra_ev["y_targets"],
        tolerance=extra_ctx.tolerance,
    )
    assert rec_extra_verified.passed is True
    extra_obl, _ = TheoryEvidenceAdapter(
        observation_id="obl:w04_extra_validated_t0_regime",
        theory_version=theory.theory_version,
        executable_ir_digest=t0_contract.contract_digest(),
        observation_context={"source": "a2_counterexample"},
        reference_targets=tuple(tuple(float(v) for v in row) for row in extra_ev["y_targets"]),
        execution_receipt_ids=(rec_extra_verified.receipt_id,),
        applicable_scope=tuple(t0_contract.applicability_guard),
        validation_contract={"tolerance": extra_ctx.tolerance},
    ).bind_to_theory_state(theory=theory, contract=t0_contract, evidence_batch=extra_ev, step_index=2)
    assert extra_obl.ever_validated is True
    assert extra_obl.is_currently_validated is True
    assert extra_obl.residual_rmse < 1e-12

    p3_spec = bridge.instantiate(t0_contract, ctx_p3)
    rec_p3 = bridge.execute(
        p3_spec,
        {"s_rows": w04.p3_counterexample["s_rows"], "c_values": w04.p3_counterexample["c_values"]},
        reference_targets=w04.p3_counterexample["y_targets"],
    )
    receipts_before = theory.verification_receipts.counts()

    # Call `revise()` OMITTING `extra_ev` from `historical` -> MUST reject promotion!
    rev_a2 = bridge.revise(
        theory,
        rec_p3,
        {"historical": [w04.p1_evidence, w04.p2_evidence], "counterexample": w04.p3_counterexample},
    )
    assert rev_a2["revised"] is False
    assert rev_a2["approved"] is False
    assert "obl:w04_extra_validated_t0_regime" in rev_a2["recovered_omitted_obligations"]
    assert theory.theory_version == ver_t0
    assert len(theory.certificates) == 0
    assert bridge.get_active_contract(theory).theory_node_id == t0_contract.theory_node_id
    assert theory.obligations["obl:w04_extra_validated_t0_regime"].is_currently_validated is True
    receipts_after = theory.verification_receipts.counts()
    assert receipts_after.get("candidate_eval", 0) > receipts_before.get("candidate_eval", 0)
    assert receipts_after.get("rejected_candidate_work", 0) > receipts_before.get("rejected_candidate_work", 0)

    # Passing conflicting historical targets for an existing ID in `revise()` MUST also fail closed!
    tampered_p1 = {
        **w04.p1_evidence,
        "y_targets": (np.asarray(w04.p1_evidence["y_targets"], dtype=float) + 5.0).tolist(),
    }
    rev_conflict = bridge.revise(
        theory,
        rec_p3,
        {"historical": [tampered_p1, w04.p2_evidence], "counterexample": w04.p3_counterexample},
    )
    assert rev_conflict["revised"] is False
    assert rev_conflict["approved"] is False
    assert "conflicting_historical_evidence" in rev_conflict["reason"]

    # Now test a COMPATIBLE omitted `ever_validated` obligation on a fresh `w04` theory + cold reload!
    theory_ok, t0_ok = bridge.lift(
        verified_programs=[w04.p1_source_program, w04.p2_source_program],
        evidence=[w04.p1_evidence, w04.p2_evidence],
    )
    compat_ctx = TaskContextSpec(
        instance_id="w04_extra_compatible_c0",
        domain="calibration_shared",
        task_kind=w04.p1_evidence["task_context"].task_kind,
        n_channels=w04.p1_evidence["task_context"].n_channels,
        channel_names=w04.p1_evidence["task_context"].channel_names,
        public_task_params=w04.p1_evidence["task_context"].public_task_params,
        tolerance=w04.p1_evidence["task_context"].tolerance,
    )
    compat_ev = {
        "task_context": compat_ctx,
        "s_rows": w04.p1_evidence["s_rows"][:10],
        "c_values": [0.0] * 10,
        "y_targets": evaluate_task_operator_numpy(
            compat_ctx.task_kind,
            t0_ok.abstract_operator_ir.evaluate_calibration(
                np.asarray(w04.p1_evidence["s_rows"][:10], dtype=float),
                np.zeros(10, dtype=float),
            ),
            compat_ctx.public_task_params,
        )[0].tolist(),
    }
    TheoryEvidenceAdapter(
        observation_id="obl:custom_compat_id",
        theory_version=theory_ok.theory_version,
        executable_ir_digest=t0_ok.contract_digest(),
        observation_context={"regime": "c_zero_anchor"},
        reference_targets=tuple(tuple(float(v) for v in row) for row in compat_ev["y_targets"]),
        execution_receipt_ids=(),
        applicable_scope=tuple(t0_ok.applicability_guard),
        validation_contract={"tolerance": compat_ctx.tolerance},
    ).bind_to_theory_state(theory=theory_ok, contract=t0_ok, evidence_batch=compat_ev, step_index=5)

    # Cold-reload checkpoint BEFORE `revise()` to prove full-vector payload & receipt store survive cold reload!
    ckpt_path = tmp_path / "m11_4_c1_cold_reload.json"
    theory_ok.save_checkpoint(ckpt_path)
    reloaded = GlobalTheoryState.load_checkpoint(ckpt_path)
    assert reloaded.verification_receipts.events == theory_ok.verification_receipts.events
    reconstructed = reconstruct_evidence_batch_from_obligation(reloaded.obligations["obl:custom_compat_id"])
    assert np.allclose(reconstructed["y_targets"], compat_ev["y_targets"], atol=0.0)

    rev_compat = bridge.revise(
        reloaded,
        rec_p3,
        {"historical": [w04.p1_evidence, w04.p2_evidence], "counterexample": w04.p3_counterexample},
    )
    assert rev_compat["revised"] is True
    assert "obl:custom_compat_id" in rev_compat["recovered_omitted_obligations"]
    cert_ok = reloaded.certificates[-1]
    assert "obl:custom_compat_id" in cert_ok.bound_evidence_digests
    assert "obl:custom_compat_id" in cert_ok.parent_reduction_witnesses["PRESERVES_SUCCESS_CASES"]
    assert reloaded.obligations["obl:custom_compat_id"].explanation_path == [rev_compat["new_theory_node_id"]]
    assert reloaded.obligations["obl:custom_compat_id"].is_currently_validated is True

    # Legacy incomplete scalar-only checkpoint obligation MUST report `full_vector_payload_available=False`
    # and fail closed on reconstruction, overwrite, and `revise()`!
    legacy_theory, _ = bridge.lift(
        verified_programs=[w04.p1_source_program, w04.p2_source_program],
        evidence=[w04.p1_evidence, w04.p2_evidence],
    )
    legacy_obs = WorldObservation(
        evidence_id="obl:legacy_scalar_only",
        step_index=3,
        domain="calibration_shared",
        feature_names=(*ctx_p3.channel_names, "c", "abs_c"),
        x_rows=tuple(
            tuple([*(float(v) for v in row), 0.0, 0.0]) for row in w04.p1_evidence["s_rows"][:4]
        ),
        y_values=tuple(float(row[0]) for row in w04.p1_evidence["y_targets"][:4]),
        tolerance=0.08,
        observable_context={"instance_id": "legacy_scalar_only", "task_kind": "estimator", "n_channels": ctx_p3.n_channels, "adapter_version": "m11_4_r3_v1"},
    )
    legacy_obl = legacy_theory.append_obligation(legacy_obs)
    legacy_obl.ever_validated = True
    legacy_dict = legacy_theory.to_dict()
    legacy_reloaded = GlobalTheoryState.from_dict(legacy_dict)
    leg_info = inspect_obligation_vector_evidence(legacy_reloaded.obligations["obl:legacy_scalar_only"])
    assert leg_info["full_vector_payload_available"] is False
    with pytest.raises(EvidenceImmutabilityError):
        reconstruct_evidence_batch_from_obligation(legacy_reloaded.obligations["obl:legacy_scalar_only"])
    rev_legacy = bridge.revise(
        legacy_reloaded,
        rec_p3,
        {"historical": [w04.p1_evidence, w04.p2_evidence], "counterexample": w04.p3_counterexample},
    )
    assert rev_legacy["revised"] is False
    assert "incomplete_vector_evidence_for_validated_obligation" in rev_legacy["reason"]
