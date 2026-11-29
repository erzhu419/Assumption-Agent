"""Exhaustive pytest suite for M11.4A Bidirectional Theory–Program Closed Loop (`C01–C06` & 5-class diagnosis)."""

from __future__ import annotations

import hashlib
import numpy as np
import pytest

from hegel_machine.cognition.m11_4_theory_program_bridge import (
    CalibrationTheoryIR,
    CompiledProgramSpec,
    TaskContextSpec,
    TheoryExecutableContract,
    TheoryProgramBridge,
    build_m11_4_calibration_world,
    evaluate_task_operator_numpy,
    run_four_instance_closed_loop_episode,
)
from hegel_machine.cognition.m11_contracts import is_certificate_currently_valid


def test_c01_independent_ir_semantics_and_exact_c0_limiting_reduction() -> None:
    t0_ir = CalibrationTheoryIR(
        ir_kind="diagonal_calibration",
        n_channels=3,
        diag_d=(1.5, 2.0, 1.2),
        bias_b=(0.3, -0.4, 0.1),
    )
    t1_ir = CalibrationTheoryIR(
        ir_kind="coupled_rank1_calibration",
        n_channels=3,
        diag_d=(1.5, 2.0, 1.2),
        bias_b=(0.3, -0.4, 0.1),
        gamma=0.75,
        u_vec=(0.6, -0.8, 0.0),
        v_vec=(0.0, 0.8, 0.6),
    )
    rng = np.random.default_rng(11)
    s_batch = rng.uniform(-2.0, 2.0, size=(20, 3))
    c_zero = np.zeros(20, dtype=float)

    # At `c == 0`, coupled_rank1_calibration reduces identically to diagonal_calibration!
    z_t0 = t0_ir.evaluate_calibration(s_batch, c_zero)
    z_t1_at_0 = t1_ir.evaluate_calibration(s_batch, c_zero)
    assert np.allclose(z_t0, z_t1_at_0, atol=1e-14)

    # At `c != 0`, coupled_rank1_calibration inverts `(D + gamma*c*u*v^T) z + b` exactly!
    c_nonzero = rng.uniform(0.5, 1.5, size=20)
    z_true = rng.uniform(-1.0, 1.0, size=(20, 3))
    s_coupled = np.array(
        [np.asarray(t1_ir.bias_b) + t1_ir.operator_matrix(float(c_nonzero[i])) @ z_true[i] for i in range(20)]
    )
    z_rec = t1_ir.evaluate_calibration(s_coupled, c_nonzero)
    assert np.allclose(z_rec, z_true, atol=1e-12)
    assert t0_ir.description_bits() < t1_ir.description_bits()


def test_c02_source_isolation_and_c04_frozen_instantiator_determinism() -> None:
    world = build_m11_4_calibration_world(world_index=0, seed=5001)
    bridge = TheoryProgramBridge()

    # Embed a unique sentinel comment inside P1 & P2 source strings before lift()
    sentinel = "SECRET_P1_P2_SOURCE_SENTINEL_998877"
    p1_src = {
        "instance_id": world.p1_source_program["instance_id"],
        "source_code": f"# {sentinel}\n" + world.p1_source_program["source_code"],
    }
    p2_src = {
        "instance_id": world.p2_source_program["instance_id"],
        "source_code": f"# {sentinel}\n" + world.p2_source_program["source_code"],
    }

    theory, t0_contract = bridge.lift(
        verified_programs=[p1_src, p2_src],
        evidence=[world.p1_evidence, world.p2_evidence],
    )
    # C02: Sentinel string from P1/P2 source must NEVER appear anywhere in TheoryState, Contract, or instantiated code!
    assert sentinel not in str(theory.to_dict())
    assert sentinel not in str(t0_contract.to_dict())

    ctx_p4 = world.p4_unseen_instance["task_context"]
    prog_a = bridge.instantiate(t0_contract, ctx_p4)
    prog_b = bridge.instantiate(t0_contract, ctx_p4)
    assert sentinel not in prog_a.executable_code
    assert prog_a.executable_code == prog_b.executable_code
    assert prog_a.executable_code_sha256 == prog_b.executable_code_sha256


def test_all_five_layered_failure_attribution_classes() -> None:
    world = build_m11_4_calibration_world(world_index=1, seed=6002)
    bridge = TheoryProgramBridge()
    theory, t0_contract = bridge.lift(
        verified_programs=[world.p1_source_program, world.p2_source_program],
        evidence=[world.p1_evidence, world.p2_evidence],
    )
    ver_init = theory.theory_version
    ctx_p1: TaskContextSpec = world.p1_evidence["task_context"]
    k = ctx_p1.n_channels

    # 1. `implementation_error` (both runtime crash AND subtle wrapper sign bug while T0 IR is valid)
    crash_code = "raise RuntimeError('wrapper_crash')\n"
    crash_spec = CompiledProgramSpec(
        instance_id="p_crash",
        domain=ctx_p1.domain,
        task_kind=ctx_p1.task_kind,
        theory_node_id=t0_contract.theory_node_id,
        theory_node_version=t0_contract.theory_node_version,
        theory_contract_digest=t0_contract.contract_digest(),
        executable_code=crash_code,
        executable_code_sha256=hashlib.sha256(crash_code.encode("utf-8")).hexdigest(),
        task_context=ctx_p1,
    )
    rec_crash = bridge.execute(
        crash_spec,
        {"s_rows": world.p1_evidence["s_rows"], "c_values": world.p1_evidence["c_values"]},
        reference_targets=world.p1_evidence["y_targets"],
    )
    diag_crash = bridge.diagnose(theory, rec_crash, crash_spec, diagnostic_evidence=world.p1_evidence)
    assert diag_crash["failure_class"] == "implementation_error"
    assert diag_crash["mutate_shared_theory"] is False

    bug_spec = CompiledProgramSpec(
        instance_id="p_sign_bug",
        domain=ctx_p1.domain,
        task_kind=ctx_p1.task_kind,
        theory_node_id=t0_contract.theory_node_id,
        theory_node_version=t0_contract.theory_node_version,
        theory_contract_digest=t0_contract.contract_digest(),
        executable_code=world.p_buggy_wrapper_code,
        executable_code_sha256=hashlib.sha256(world.p_buggy_wrapper_code.encode("utf-8")).hexdigest(),
        task_context=ctx_p1,
    )
    rec_bug = bridge.execute(
        bug_spec,
        {"s_rows": world.p1_evidence["s_rows"], "c_values": world.p1_evidence["c_values"]},
        reference_targets=world.p1_evidence["y_targets"],
    )
    diag_bug = bridge.diagnose(theory, rec_bug, bug_spec, diagnostic_evidence=world.p1_evidence)
    assert diag_bug["failure_class"] == "implementation_error"
    assert diag_bug["mutate_shared_theory"] is False
    assert theory.theory_version == ver_init

    # 2. `role_binding_error`: swap sensor columns 0 and 1 in incoming sensor stream!
    s_orig = np.asarray(world.p1_evidence["s_rows"], dtype=float)
    perm = [1, 0, *range(2, k)]
    inv_perm = [0] * k
    for new_pos, old_pos in enumerate(perm):
        inv_perm[old_pos] = new_pos
    s_swapped = s_orig[:, inv_perm]
    ev_swapped = {
        "task_context": ctx_p1,
        "s_rows": s_swapped.tolist(),
        "c_values": world.p1_evidence["c_values"],
        "y_targets": world.p1_evidence["y_targets"],
    }
    p1_inst = bridge.instantiate(t0_contract, ctx_p1)
    rec_swap = bridge.execute(
        p1_inst,
        {"s_rows": ev_swapped["s_rows"], "c_values": ev_swapped["c_values"]},
        reference_targets=ev_swapped["y_targets"],
    )
    assert not rec_swap.passed
    diag_swap = bridge.diagnose(theory, rec_swap, p1_inst, diagnostic_evidence=ev_swapped)
    assert diag_swap["failure_class"] == "role_binding_error"
    assert diag_swap["mutate_shared_theory"] is False
    # Verify rebinding `role_binding` fixes execution with ZERO theory mutation!
    rebound_ctx = TaskContextSpec(
        instance_id=ctx_p1.instance_id,
        domain=ctx_p1.domain,
        task_kind=ctx_p1.task_kind,
        n_channels=ctx_p1.n_channels,
        channel_names=ctx_p1.channel_names,
        public_task_params=ctx_p1.public_task_params,
        tolerance=ctx_p1.tolerance,
        role_binding=diag_swap["suggested_role_binding"],
    )
    rec_fixed_bind = bridge.execute(
        bridge.instantiate(t0_contract, rebound_ctx),
        {"s_rows": ev_swapped["s_rows"], "c_values": ev_swapped["c_values"]},
        reference_targets=ev_swapped["y_targets"],
    )
    assert rec_fixed_bind.passed is True

    # 3. `parameter_calibration_error`: shift diagonal sensor gains `(1.35 * D)` with zero cross-channel coupling
    rng = np.random.default_rng(99)
    z_cal = rng.uniform(-1.0, 1.0, size=(24, k))
    d_shifted = np.asarray(t0_contract.abstract_operator_ir.diag_d) * 1.35
    b_shifted = np.asarray(t0_contract.abstract_operator_ir.bias_b) + 0.25
    s_param = b_shifted[None, :] + z_cal * d_shifted[None, :]
    y_param, _ = evaluate_task_operator_numpy(ctx_p1.task_kind, z_cal, ctx_p1.public_task_params)
    ev_param = {
        "task_context": ctx_p1,
        "s_rows": s_param.tolist(),
        "c_values": [0.0] * 24,
        "y_targets": y_param.tolist(),
    }
    rec_param = bridge.execute(
        p1_inst,
        {"s_rows": ev_param["s_rows"], "c_values": ev_param["c_values"]},
        reference_targets=ev_param["y_targets"],
    )
    diag_param = bridge.diagnose(theory, rec_param, p1_inst, diagnostic_evidence=ev_param)
    assert diag_param["failure_class"] == "parameter_calibration_error"

    # 4. `guard_scope_error`: 85% of rows follow `T0` cleanly, 15% experience extreme sensor saturation clipping
    y_guard = np.asarray(world.p1_evidence["y_targets"], dtype=float).copy()
    y_guard[-2:] += 12.0  # localized extreme boundary outlier spike
    ev_guard = {
        "task_context": ctx_p1,
        "s_rows": world.p1_evidence["s_rows"],
        "c_values": world.p1_evidence["c_values"],
        "y_targets": y_guard.tolist(),
    }
    rec_guard = bridge.execute(
        p1_inst,
        {"s_rows": ev_guard["s_rows"], "c_values": ev_guard["c_values"]},
        reference_targets=ev_guard["y_targets"],
    )
    diag_guard = bridge.diagnose(theory, rec_guard, p1_inst, diagnostic_evidence=ev_guard)
    assert diag_guard["failure_class"] == "guard_scope_error"

    # 5. `shared_premise_failure`: cross-channel coupling at `c != 0` on `P3`
    ctx_p3 = world.p3_counterexample["task_context"]
    p3_inst = bridge.instantiate(t0_contract, ctx_p3)
    rec_p3 = bridge.execute(
        p3_inst,
        {"s_rows": world.p3_counterexample["s_rows"], "c_values": world.p3_counterexample["c_values"]},
        reference_targets=world.p3_counterexample["y_targets"],
    )
    diag_p3 = bridge.diagnose(theory, rec_p3, p3_inst, diagnostic_evidence=world.p3_counterexample)
    assert diag_p3["failure_class"] == "shared_premise_failure"


def test_full_four_instance_closed_loop_and_c01_to_c06_controls() -> None:
    for w_idx in range(3):
        world = build_m11_4_calibration_world(world_index=w_idx, seed=7700)
        summary = run_four_instance_closed_loop_episode(world)

        assert summary["p3_diagnosis"] == "shared_premise_failure"
        assert summary["t1_ir_kind"] == "coupled_rank1_calibration"
        assert summary["p1_retained_passed"] is True
        assert summary["p2_retained_passed"] is True
        assert summary["p3_repaired_passed"] is True

        # Unseen P4: Frozen-T0 & M10-Local-Patch & Wrong-Theory fail, while Revised-T1 passes!
        assert summary["p4_unseen_frozen_t0_passed"] is False
        assert summary["m10_local_patch_p3_passed"] is True
        assert summary["m10_local_patch_p4_passed"] is False
        assert summary["wrong_theory_same_param_p4_passed"] is False
        assert summary["p4_unseen_revised_t1_passed"] is True
        assert summary["delta_propagation_rmse_reduction"] > 0.08
        assert summary["p4_unseen_revised_t1_rmse"] < 0.15 * summary["p4_unseen_frozen_t0_rmse"]

        for gate_name, passed in summary["controls_c01_to_c06"].items():
            assert passed is True, f"Failed gate {gate_name} on {world.world_id}"


def test_certificate_live_validity_after_theory_revision() -> None:
    world = build_m11_4_calibration_world(world_index=2, seed=8800)
    bridge = TheoryProgramBridge()
    theory, t0_contract = bridge.lift(
        verified_programs=[world.p1_source_program, world.p2_source_program],
        evidence=[world.p1_evidence, world.p2_evidence],
    )
    p3_prog = bridge.instantiate(t0_contract, world.p3_counterexample["task_context"])
    rec_p3 = bridge.execute(
        p3_prog,
        {"s_rows": world.p3_counterexample["s_rows"], "c_values": world.p3_counterexample["c_values"]},
        reference_targets=world.p3_counterexample["y_targets"],
    )
    rev = bridge.revise(
        theory,
        rec_p3,
        {"historical": [world.p1_evidence, world.p2_evidence], "counterexample": world.p3_counterexample},
    )
    assert rev["revised"] is True
    assert len(theory.certificates) == 1
    assert is_certificate_currently_valid(theory, theory.certificates[0]) is True
    theory.validate_graph_integrity()
