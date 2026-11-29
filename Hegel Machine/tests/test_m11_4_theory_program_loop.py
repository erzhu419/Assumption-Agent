"""Exhaustive pytest suite for M11.4 Bidirectional Theory–Program Bridge (`C01–C06`, `R3-03`, `R3-06`)."""

from __future__ import annotations

import hashlib
import numpy as np
import pytest

from hegel_machine.cognition.m11_4_theory_program_bridge import (
    CALIBRATION_IR_KINDS,
    CalibrationTheoryIR,
    CompiledProgramSpec,
    ProgramExecutionReceipt,
    TaskContextSpec,
    TheoryExecutableContract,
    TheoryProgramBridge,
    UnsupportedTaskInverseError,
    _generate_task_spec,
    _simulate_calibration_batch,
    build_m11_4_calibration_world,
    build_m11_4b_confirmation_suite,
    evaluate_task_operator_numpy,
    fit_single_calibration_ir_family,
    independent_calibration_oracle,
    invert_task_outputs_to_z_checked,
    run_four_instance_closed_loop_episode,
)
from hegel_machine.cognition.m11_contracts import is_certificate_currently_valid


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
