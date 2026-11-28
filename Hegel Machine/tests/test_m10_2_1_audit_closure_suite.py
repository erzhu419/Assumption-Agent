"""`M10.2.1` Targeted Audit Closure Regression Suite (`V01, V02, V04, V05, V06, V07, V08, V09, V10` — `0` Paid LLM Calls).

Verifies every production engine, contract, checkpoint-resume, and statistical inference fix against
both exact mathematical counterexamples and read-only sealed `M10.2` confirmation artifacts:
  - `V01`: Unified `PreLLMPublicCVBudget` (`<= 4` pre-LLM public CV evaluations across all arms incl. health check),
           exact code, input and gate configuration cache reuse across pauses without
           fabricating receipts, and `conf_m102_b01/S10` 4+1 fifth-probe prevention.
  - `V02`: `InfraExecutionPausedError(SubscriptionQuotaPausedError)`, `dispatch_outcome` classification
           (`pre_dispatch_failure` ONLY when `[codex-router][ERROR]` pre-dispatch proof is present vs
           `post_dispatch_unknown`), full `stderr` preservation (incl. `edit_plan_call_failed`), external router
           provenance manifest, same-episode pause & scientific rollback on `rc=2` `NameError` fault injection,
           clean prefix resume without re-billing completed steps, and non-`zero_llm_replay` failed `execution_mode`.
  - `V04`: `infer_m101_node_interface_contract` & `check_m101_node_version_interface_compatible` rejecting exact-SHA
           `conf_m102_a03` `S4 -> S5` `dag_05_r00` & `dag_05_r02` (`solve_batch` K=1 mixed into multi-node `node_00`)
           before compilation/CV while preserving all `18/18` accepted M10.2 confirmation compositional probes and
           legal `K = 1`, separate interface vs `(combo_fp, input_sha, verifier_version)` CV caches, and past-verified
           multi-node compiled `solve_batch` programs staged into `prior_archive_entries` for fallback solves.
  - `V05`: Strict `v2` 4th-chain `verify_m101_cut_withdrawal_external_fk` passing both real M10.2 confirmation tickets
           (`conf_m102_a04` `m101wd_427153ba2a65b9401bad1715`, `conf_m102_b02` `m101wd_37c8ec837bf6c7e8ae554b22`) at
           `runtime_interface_healthy` while rejecting mutated negative controls (`preserved == new_passing`,
           unverified `functional_contract_verified` upgrade, and omitted `v2` required fields / `legacy_v1` downgrade).
  - `V06`: Exact bounded MRV branch-and-bound 4-clause guard SAT solver solving the 1-pos, 8-neg, 5-feat greedy-trap
           counterexample (`satisfiability_status == 'constructive_sat'`) with clean 3-state semantics
           (`constructive_sat` / `proved_unsat` / `search_inconclusive`).
  - `V07`: Complete `online_policy_state` checkpoint persistence & hydration (`online_policy_state_complete: bool`),
           backward compatibility on older sealed checkpoints (`False`), and exact continuous vs cold-resumed parity
           across `S14 -> S15/S16` when `consecutive_failed_dag_searches == 1` at `S14`.
  - `V08 + V09`: `runtime_edge_access_tracking` semantics on compiled DAG traces & synchronized `M10.2` investment-gate
           docstrings (`4` blocks `G0..G3`, `0.08`, `>= 3` failures) + AST heuristic false-pos/false-neg scope.
  - `V10`: Unrounded full-precision cluster bootstrap 95% CIs (`seed=99099`, `10,000` resamples) and structured `K*`
           decomposition (`quality_condition_met`, `cost_crossover_step`, `finite_window_reached`, `usage_completeness`).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import generate_m10_2_report_from_sealed_json as report_generator  # noqa: E402
from scripts import run_m10_2_selective_bounded_dag_experiment as m102_runner  # noqa: E402
from hegel_machine.cognition import m10_1_unknown_cut_dag_discovery_world as m101_world  # noqa: E402
from hegel_machine.cognition import m10_2_selective_bounded_dag_world as m102_world  # noqa: E402
from hegel_machine.cognition.cost_policy import aggregate_call_usages  # noqa: E402
from scripts.run_m10_2_selective_bounded_dag_experiment import (  # noqa: E402
    PreLLMPublicCVBudget,
    _collect_external_router_provenance,
    _probe_existing_dag_nodes_health_in_container,
    _rank_compositional_node_version_combinations_m102,
    _run_one_m102_world_arm_stream,
    compute_m102_nested_horizons_and_k_star,
    paired_cluster_inference_stats,
)
from hegel_machine.cognition import m6_frontier_real_benchmarks as m6f  # noqa: E402
from hegel_machine.cognition.m8_persistent_variational_planner import PersistentMechanismGraph  # noqa: E402
from hegel_machine.cognition.m9_4_1_shared_verification_kernel import SHARED_KERNEL_VERSION  # noqa: E402
from hegel_machine.cognition.m9_6_autonomous_structure_continual_world import (  # noqa: E402
    M10_0_1_PROBE_RECEIPT_INDEX_FOREST_KEY,
    ProbeReceiptStore,
)
from hegel_machine.cognition.m10_1_unknown_cut_dag_discovery_world import (  # noqa: E402
    CutWithdrawalMergeReceipt,
    ExecutableComputationDAG,
    ExecutableModuleNode,
    M101_OBSERVABLE_NAMES,
    REF_DEV_NODE_JOIN_READOUT_PY,
    build_ref_dev_node_pa_code,
    build_ref_dev_node_pb_code,
    check_axis_aligned_all_of_guard_satisfiability,
    check_m101_node_version_interface_compatible,
    compile_m101_dag_to_instrumented_solver_code,
    hydrate_m101_full_prefix_state,
    infer_m101_node_interface_contract,
    materialize_m101_public_study_and_sha,
    verify_m101_cut_withdrawal_external_fk,
    verify_m101_feasible_domain_guards,
)
from hegel_machine.cognition.m10_2_selective_bounded_dag_world import (  # noqa: E402
    CONFIRMATION_M102_WORLD_SPECS,
    M102_ARMS,
    M102_DAG_LEDGER_FOREST_KEY,
    M102_MAX_PRE_LLM_PROBES_PER_STEP,
    M102_OBSERVABLE_NAMES,
    UNIT_TEST_M102_WORLD_SPECS,
    build_m102_world_tasks,
    compute_m102_blind_observables,
    evaluate_m102_selective_investment_gate,
    inspect_monolithic_code_ast_separability,
)
from hegel_machine.cognition.wormhole_forest import PhilosophicalForest  # noqa: E402

SEALED_M102_CONF_DIR = REPO_ROOT / "docs/evidence/m10_2_selective_bounded_dag_confirmation_20261128"


def _fast_in_process_public_gate(
    *,
    task: Any,
    candidate_code: str,
    expect_dag_trace: bool = False,
    accept_predicate: Any = None,
    pub_sha_override: str = "",
) -> dict[str, Any]:
    """Deterministic `0`-Docker, `0`-LLM local evaluator matching `execute_m101_public_gate_in_container` schema."""
    cand_sha = hashlib.sha256(candidate_code.encode("utf-8")).hexdigest()
    pub_sha = pub_sha_override or materialize_m101_public_study_and_sha(task)[1]
    trace_obj = None
    if "_DAG_SPEC =" in candidate_code:
        ns: dict[str, Any] = {}
        try:
            exec(compile(candidate_code, "<cand_dag>", "exec"), ns)
            spec_d = ns.get("_SPEC_OBJ") or {}
            trace_obj = {
                "dag_id": spec_d.get("dag_id", "dag_mock"),
                "active_node_count": len(spec_d.get("topo_order") or ["node_00"]),
                "depth": int(spec_d.get("depth", 1)),
                "max_fanout": int(spec_d.get("max_fanout", 0)),
                "shared_fanout_nodes": list(spec_d.get("shared_fanout_nodes") or []),
                "topo_order": list(spec_d.get("topo_order") or ["node_00"]),
                "exec_counts": {nid: 1 for nid in (spec_d.get("topo_order") or ["node_00"])},
                "all_exec_count_eq_1": True,
                "edge_tracking_semantics": "runtime_edge_access_tracking",
                "edge_consumption_checks": dict(spec_d.get("incoming") or {}),
                "all_declared_edges_consumed": True,
                "node_code_shas": dict(spec_d.get("node_code_shas") or {}),
            }
        except Exception as exc:
            return {
                "accepted": False,
                "schema_valid": False,
                "execution_status": "completed",
                "failure_kind": "schema_or_interface",
                "errors": [str(exc)],
                "public_input_sha256": pub_sha,
                "candidate_raw_sha256": cand_sha,
                "cv_metrics": {},
                "dag_runtime_trace": None,
                "kernel_version": SHARED_KERNEL_VERSION,
                "wall_ms": 12.5,
            }
    ok = bool(accept_predicate(task, candidate_code, trace_obj)) if callable(accept_predicate) else ("PASS_MARKER" in candidate_code)
    ym = 0.012 if ok else 0.145
    tm = 0.011 if ok else 0.162
    return {
        "accepted": ok,
        "schema_valid": True,
        "execution_status": "completed",
        "failure_kind": ("none" if ok else "scientific_or_numerical"),
        "errors": ([] if ok else [f"public_cv_y_mae_exceeded:{ym:.6f}"]),
        "public_input_sha256": pub_sha,
        "candidate_raw_sha256": cand_sha,
        "cv_metrics": {"public_cv_y_mae": ym, "public_cv_traj_mae": tm},
        "dag_runtime_trace": (trace_obj if expect_dag_trace else None),
        "kernel_version": SHARED_KERNEL_VERSION,
        "wall_ms": 15.0,
    }


def _copy_prefix_probe_store(src_stream_dir: Path, ckpt_graph: PersistentMechanismGraph, dst_dir: Path) -> ProbeReceiptStore:
    dst_dir.mkdir(parents=True, exist_ok=True)
    idx_entries = (ckpt_graph.forest.questions.get(M10_0_1_PROBE_RECEIPT_INDEX_FOREST_KEY) or {}).get("entries") or {}
    src_probes = src_stream_dir / "probe_receipts"
    for pid in idx_entries:
        (dst_dir / f"{pid}.json").write_bytes((src_probes / f"{pid}.json").read_bytes())
    return ProbeReceiptStore(dst_dir, graph=ckpt_graph)


# ============================================================================
# 1. V01 — Unified 4-Probe Pre-LLM Budget, Exact Cache, & `b01/S10` Replay
# ============================================================================


def test_v01_unified_pre_llm_probe_budget_b01_s10_replay_and_exact_cache(tmp_path: Path) -> None:
    # --- Part A: Exact cache hit vs miss semantics on `PreLLMPublicCVBudget` ---
    g_cache = PersistentMechanismGraph(forest=PhilosophicalForest())
    ps_cache = ProbeReceiptStore(tmp_path / "cache_probes", graph=g_cache)
    sp_ut = UNIT_TEST_M102_WORLD_SPECS[1]
    s0_ut, tasks_ut, man_ut = build_m102_world_tasks(sp_ut)

    container_calls: list[tuple[str, str, bool]] = []

    def _counting_gate(*, task: Any, candidate_code: str, expect_dag_trace: bool = False) -> dict[str, Any]:
        c_sha = hashlib.sha256(candidate_code.encode("utf-8")).hexdigest()
        in_sha = hashlib.sha256(task.public_setup_py.encode("utf-8")).hexdigest()
        container_calls.append((c_sha, in_sha, bool(expect_dag_trace)))
        return _fast_in_process_public_gate(
            task=task,
            candidate_code=candidate_code,
            expect_dag_trace=expect_dag_trace,
            accept_predicate=lambda _t, _c, _tr: False,
            pub_sha_override=in_sha,
        )

    nlib_2 = {
        "a0": ExecutableModuleNode("node_00", "a0", build_ref_dev_node_pa_code("A0")),
        "b0": ExecutableModuleNode("node_01", "b0", REF_DEV_NODE_JOIN_READOUT_PY),
    }
    dag_2 = ExecutableComputationDAG(
        "dag_cache_01",
        ["node_00", "node_01"],
        [("__input__", "node_00"), ("__input__", "node_01"), ("node_00", "node_01")],
        "node_01",
        {"node_00": "a0", "node_01": "b0"},
    )
    comp_2, meta_2 = compile_m101_dag_to_instrumented_solver_code(dag_2, nlib_2)
    in_sha_1 = hashlib.sha256(tasks_ut[0].public_setup_py.encode("utf-8")).hexdigest()
    in_sha_2 = hashlib.sha256(tasks_ut[1].public_setup_py.encode("utf-8")).hexdigest()

    budget = PreLLMPublicCVBudget(max_probes=4)
    ev_init = budget.evaluate_or_reuse(
        task=tasks_ut[0],
        candidate_code=comp_2,
        public_input_sha256=in_sha_1,
        expect_dag_trace=True,
        probe_store=ps_cache,
        probe_kind="pre_llm_dag_probe",
        metadata={"world_id": sp_ut.world_id, "arm": "Hegel_SelectiveBoundedDAG_Online", "step": 1, "dag_id": dag_2.dag_id},
        gate_fn=_counting_gate,
    )
    assert ev_init["reused_cached_receipt"] is False
    assert budget.new_cv_executions == 1
    assert len(container_calls) == 1
    assert len(list((tmp_path / "cache_probes").glob("*.json"))) == 1

    # Same candidate + same input + same verifier_version -> MUST reuse cached receipt (0 new container calls, 0 new files!)
    h_hit = _probe_existing_dag_nodes_health_in_container(
        task=tasks_ut[0],
        dag=dag_2,
        node_library=nlib_2,
        pre_llm_budget=budget,
        probe_store=ps_cache,
        public_input_sha256=in_sha_1,
        metadata={"world_id": sp_ut.world_id, "arm": "Hegel_SelectiveBoundedDAG_Online", "step": 1, "dag_id": dag_2.dag_id},
        gate_fn=_counting_gate,
    )
    assert h_hit["reused_cached_receipt"] is True
    assert h_hit["skipped_budget_exhausted"] is False
    assert h_hit["probe_id"] == ev_init["probe_id"]
    assert h_hit["wall_ms"] == 0.0
    assert budget.new_cv_executions == 1
    assert len(container_calls) == 1
    assert len(list((tmp_path / "cache_probes").glob("*.json"))) == 1

    # Different input SHA -> MUST NOT falsely reuse cached receipt; consumes slot #2 and records `public_input_sha256`!
    h_miss_in = _probe_existing_dag_nodes_health_in_container(
        task=tasks_ut[1],
        dag=dag_2,
        node_library=nlib_2,
        pre_llm_budget=budget,
        probe_store=ps_cache,
        public_input_sha256=in_sha_2,
        metadata={"world_id": sp_ut.world_id, "arm": "Hegel_SelectiveBoundedDAG_Online", "step": 2, "dag_id": dag_2.dag_id},
        gate_fn=_counting_gate,
    )
    assert h_miss_in["reused_cached_receipt"] is False
    assert h_miss_in["public_input_sha256"] == in_sha_2
    assert budget.new_cv_executions == 2
    assert len(container_calls) == 2

    # Different verifier_version -> MUST NOT falsely reuse cached receipt; consumes slot #3!
    h_miss_ver = _probe_existing_dag_nodes_health_in_container(
        task=tasks_ut[1],
        dag=dag_2,
        node_library=nlib_2,
        pre_llm_budget=budget,
        probe_store=ps_cache,
        public_input_sha256=in_sha_2,
        metadata={"world_id": sp_ut.world_id, "arm": "Hegel_SelectiveBoundedDAG_Online", "step": 2, "dag_id": dag_2.dag_id},
        gate_fn=_counting_gate,
        verifier_version="alt_verifier_v999",
    )
    assert h_miss_ver["reused_cached_receipt"] is False
    assert budget.new_cv_executions == 3

    # --- Part B: Sealed `conf_m102_b01 / Hegel_SelectiveBoundedDAG_Online / S10` 4+1 fifth-probe prevention ---
    b01_stream_dir = SEALED_M102_CONF_DIR / "continual_streams" / "conf_m102_b01" / "Hegel_SelectiveBoundedDAG_Online"
    ck9_path = b01_stream_dir / "graph_ckpt_after_step_09.json"
    assert ck9_path.is_file()

    b01_spec = next(sp for sp in CONFIRMATION_M102_WORLD_SPECS if sp.world_id == "conf_m102_b01")
    s0_b01, tasks_b01, man_b01 = build_m102_world_tasks(b01_spec)
    task_s10 = tasks_b01[9]  # Step 10 (`conf_m102_b01_batch_10`)
    st_s10, pub_sha_s10, _ = materialize_m101_public_study_and_sha(task_s10)
    obs_s10 = compute_m102_blind_observables(st_s10)

    g_ck9 = PersistentMechanismGraph.load_checkpoint(ck9_path)
    ps_ck9 = _copy_prefix_probe_store(b01_stream_dir, g_ck9, tmp_path / "b01_s09_probes")
    hyd_b01 = hydrate_m101_full_prefix_state(g_ck9, ps_ck9, allowed_guard_features=M102_OBSERVABLE_NAMES)

    b01_calls_before_llm: list[str] = []
    b01_budget = PreLLMPublicCVBudget(max_probes=M102_MAX_PRE_LLM_PROBES_PER_STEP)
    nlib_b01 = hyd_b01["node_library"]
    dags_b01 = hyd_b01["dag_library"]

    from hegel_machine.cognition.m10_1_unknown_cut_dag_discovery_world import select_feasible_candidates_ranked_by_public_evidence

    ranked_b01 = select_feasible_candidates_ranked_by_public_evidence(
        [{"id": d.dag_id, "guard": d.applicability_guard, "priority": d.priority, "dag": d} for d in dags_b01],
        obs_s10,
        hyd_b01["dag_pos_obs"],
        hyd_b01["dag_neg_obs"],
    )
    chosen_b01: ExecutableComputationDAG = ranked_b01[0]["dag"]
    assert chosen_b01.dag_id == "dag_06"

    def _b01_mock_gate(*, task: Any, candidate_code: str, expect_dag_trace: bool = False) -> dict[str, Any]:
        c_sha = hashlib.sha256(candidate_code.encode("utf-8")).hexdigest()
        b01_calls_before_llm.append(c_sha)
        return _fast_in_process_public_gate(
            task=task,
            candidate_code=candidate_code,
            expect_dag_trace=expect_dag_trace,
            accept_predicate=lambda _t, _c, _tr: False,
            pub_sha_override=pub_sha_s10,
        )

    tried_b01 = {chosen_b01.topology_fingerprint()}
    c_dag06, _ = compile_m101_dag_to_instrumented_solver_code(chosen_b01, nlib_b01)
    b01_budget.evaluate_or_reuse(
        task=task_s10,
        candidate_code=c_dag06,
        public_input_sha256=pub_sha_s10,
        expect_dag_trace=True,
        probe_store=ps_ck9,
        probe_kind="pre_llm_dag_probe",
        metadata={"world_id": "conf_m102_b01", "arm": "Hegel_SelectiveBoundedDAG_Online", "step": 10, "dag_id": chosen_b01.dag_id},
        gate_fn=_b01_mock_gate,
    )
    multi_b01 = sorted([d for d in dags_b01 if len(d.nodes) >= 2], key=lambda d: (-len(d.nodes), -d.priority, d.dag_id))
    comp_cands_b01: list[ExecutableComputationDAG] = []
    for tmpl in multi_b01[:2]:
        comp_cands_b01.extend(
            _rank_compositional_node_version_combinations_m102(
                template_dag=tmpl,
                node_library=nlib_b01,
                node_pos_obs=hyd_b01["node_pos_obs"],
                obs_now=obs_s10,
                already_tried_fingerprints=tried_b01,
                max_candidates=2,
                public_input_sha256=pub_sha_s10,
            )
        )
    alt_b01 = []
    for it in ranked_b01[1:]:
        ad = it["dag"]
        fp = ad.topology_fingerprint()
        if fp not in tried_b01:
            tried_b01.add(fp)
            alt_b01.append(ad)
    queue_b01 = comp_cands_b01[:2] + alt_b01[:1]
    for qd in queue_b01:
        qc, _ = compile_m101_dag_to_instrumented_solver_code(qd, nlib_b01)
        b01_budget.evaluate_or_reuse(
            task=task_s10,
            candidate_code=qc,
            public_input_sha256=pub_sha_s10,
            expect_dag_trace=True,
            probe_store=ps_ck9,
            probe_kind="pre_llm_compositional_replay_probe",
            metadata={"world_id": "conf_m102_b01", "arm": "Hegel_SelectiveBoundedDAG_Online", "step": 10, "dag_id": qd.dag_id},
            gate_fn=_b01_mock_gate,
        )

    assert b01_budget.new_cv_executions == 4
    files_after_4 = len(list((tmp_path / "b01_s09_probes").glob("*.json")))

    # Now `ref_multi` is `dag_10` (compiled SHA `5b998fc937ee3099a36ccad909f04eff152293c30a3f003bbffd901b4e8bb0fc`)!
    ref_multi_b01 = multi_b01[0]
    assert ref_multi_b01.dag_id == "dag_10"
    health_s10 = _probe_existing_dag_nodes_health_in_container(
        task=task_s10,
        dag=ref_multi_b01,
        node_library=nlib_b01,
        pre_llm_budget=b01_budget,
        probe_store=ps_ck9,
        public_input_sha256=pub_sha_s10,
        metadata={"world_id": "conf_m102_b01", "arm": "Hegel_SelectiveBoundedDAG_Online", "step": 10, "dag_id": "dag_10"},
        gate_fn=_b01_mock_gate,
    )
    assert health_s10["compiled_sha256"] == "5b998fc937ee3099a36ccad909f04eff152293c30a3f003bbffd901b4e8bb0fc"
    assert health_s10["skipped_budget_exhausted"] is True
    assert health_s10["reused_cached_receipt"] is False
    assert health_s10["healthy"] is False
    assert "cv_metrics" not in health_s10  # Zero 5th CV observation leaked into planner prompt!
    assert len(b01_calls_before_llm) == 4
    assert len(list((tmp_path / "b01_s09_probes").glob("*.json"))) == files_after_4
    b01_budget.mark_paid_llm_started()

    # --- Part C: End-to-end 3-arm runner enforcement (`<= 4` pre-LLM CVs before first LLM call across all arms) ---
    st0_ut, pub0_ut, _ = materialize_m101_public_study_and_sha(s0_ut)
    obs0_ut = compute_m102_blind_observables(st0_ut)
    src_sep_code, _ = compile_m101_dag_to_instrumented_solver_code(
        ExecutableComputationDAG(
            "s0_d",
            ["node_00", "node_01", "node_02"],
            [("__input__", "node_00"), ("__input__", "node_01"), ("__input__", "node_02"), ("node_00", "node_01"), ("node_01", "node_02")],
            "node_02",
            {"node_00": "a0", "node_01": "b0", "node_02": "c0"},
        ),
        {
            "a0": ExecutableModuleNode("node_00", "a0", build_ref_dev_node_pa_code("A0")),
            "b0": ExecutableModuleNode("node_01", "b0", build_ref_dev_node_pb_code("B0")),
            "c0": ExecutableModuleNode("node_02", "c0", REF_DEV_NODE_JOIN_READOUT_PY),
        },
    )
    g0_ut = _fast_in_process_public_gate(task=s0_ut, candidate_code=src_sep_code + "\n# PASS_MARKER\n", pub_sha_override=pub0_ut)

    for arm_nm in M102_ARMS:
        ep_gate_counts = {"cur": 0, "at_first_llm": []}

        def _arm_gate(*, task: Any, candidate_code: str, expect_dag_trace: bool = False) -> dict[str, Any]:
            ep_gate_counts["cur"] += 1
            return _fast_in_process_public_gate(
                task=task,
                candidate_code=candidate_code,
                expect_dag_trace=expect_dag_trace,
                accept_predicate=lambda _t, c, _tr: ("ADOPTED_STEP_SOLVER" in c or "decomp_marker" in c),
            )

        class _ArmMock:
            def make_client(self, *, role: str, world_id: str, arm: str, ep_sn: str) -> Any:
                class _Cli:
                    def call_structured(self, *, system_prompt: str, conversation_turns: list[dict[str, Any]], output_schema: dict[str, Any], stage_subdir: str) -> dict[str, Any]:
                        ep_gate_counts["at_first_llm"].append(ep_gate_counts["cur"])
                        if "init_decomp_" in stage_subdir:
                            return {
                                "ok": True,
                                "parsed": {
                                    "action": "split_node",
                                    "rationale": "split",
                                    "nodes": ["node_00", "node_01"],
                                    "edges": [["__input__", "node_00"], ["__input__", "node_01"], ["node_00", "node_01"]],
                                    "sink_node_id": "node_01",
                                    "node_modules": [
                                        {"node_id": "node_00", "code": build_ref_dev_node_pa_code("A0") + "\n# decomp_marker\n"},
                                        {"node_id": "node_01", "code": REF_DEV_NODE_JOIN_READOUT_PY + "\n# decomp_marker\n"},
                                    ],
                                },
                            }
                        if "edit_plan_" in stage_subdir:
                            pay = json.loads(conversation_turns[0]["content"])
                            hs = pay.get("node_health_summary") or {}
                            if hs.get("skipped_budget_exhausted"):
                                assert "cv_metrics" not in hs
                            return {
                                "ok": True,
                                "parsed": {
                                    "action": "keep_monolithic",
                                    "rationale": "fallback",
                                    "base_dag_id": "dag_00",
                                    "new_nodes": ["node_00"],
                                    "new_edges": [["__input__", "node_00"]],
                                    "new_sink_node_id": "node_00",
                                    "reused_node_versions": [],
                                    "editable_node_ids": ["node_00"],
                                },
                            }
                        return {"ok": False}

                return _Cli()

            def solve_in_sandbox(self, *, task: Any, role: str, world_id: str, arm: str, ep_sn: str, sub_tag: str) -> tuple[dict[str, str], dict[str, Any]]:
                ep_gate_counts["at_first_llm"].append(ep_gate_counts["cur"])
                code_ok = f"# ADOPTED_STEP_SOLVER {ep_sn}\ndef solve_batch(study):\n    return {{'y_hat': study['test']['x'][:, 0], 'state_pred': study['test']['x'][:, :1], 'diagnostics_vec': [0,0,0,0]}}\n"
                ep_gate_counts["cur"] = -100  # post-LLM calls do not affect pre-LLM snapshot
                return {"batch_solver.py": code_ok}, {"turns_used": 1}

            def induce_guards(self, **_kw: Any) -> dict[str, Any]:
                return {"accepted": False}

        # Reset `cur` per step via `grade_fn`
        def _arm_grade(*, task: Any, candidate_code: str) -> dict[str, Any]:
            ep_gate_counts["cur"] = 0
            return {"strict_pass": True, "reward": 1.0, "verifier_wall_ms": 5.0}

        st_res = _run_one_m102_world_arm_stream(
            spec=sp_ut,
            arm=arm_nm,
            s_task=s0_ut,
            stream_tasks=tasks_ut[:5],
            schedule_manifest=man_ut[:5],
            base_v7_forest=PhilosophicalForest(),
            base_v7_archive={},
            source_monolithic_code=src_sep_code,
            source_pub_sha256=pub0_ut,
            source_obs=obs0_ut,
            source_public_gate=g0_ut,
            model="mock",
            codex_info={},
            stream_out_dir=tmp_path / "v01_arms" / arm_nm,
            run_id="ut_v01",
            max_turns=4,
            reasoning_effort="medium",
            mock_backend=_ArmMock(),
            gate_fn=_arm_gate,
            grade_fn=_arm_grade,
        )
        assert st_res["max_pre_llm_probes_observed"] <= M102_MAX_PRE_LLM_PROBES_PER_STEP
        assert all(c <= M102_MAX_PRE_LLM_PROBES_PER_STEP for c in ep_gate_counts["at_first_llm"] if c >= 0)


# ============================================================================
# 2. V02 — Infra Failure Classification, Pause/Rollback/Resume, Planner Stderr
# ============================================================================


def test_v02_infra_failure_classification_pause_rollback_planner_stderr_and_router_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert issubclass(m6f.InfraExecutionPausedError, m6f.SubscriptionQuotaPausedError)
    assert m6f.VALID_DISPATCH_OUTCOMES == {
        "completed",
        "pre_dispatch_failure",
        "post_dispatch_unknown",
        "scientific_rejection",
        "container_runtime_error",
    }
    assert m6f.classify_gate_or_runtime_outcome({"accepted": True}) == "completed"
    assert m6f.classify_gate_or_runtime_outcome({"accepted": False, "execution_status": "timeout", "failure_kind": "timeout_or_infra"}) == "container_runtime_error"
    assert m6f.classify_gate_or_runtime_outcome({"accepted": False, "execution_status": "completed", "failure_kind": "scientific_or_numerical"}) == "scientific_rejection"

    # --- Part A: Real subprocess fault injection on `FrontierCodexClient` (`rc=2` router NameError vs generic `rc=2`) ---
    router_err_bin = tmp_path / "fake_codex_router_err.py"
    long_router_stderr = (
        "[codex-router][ERROR] Routed account selection failed (fail-closed): "
        "name 'ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC' is not defined\n"
        + ("TRACE_PADDING_LINE_" * 35)
        + "TAIL_SENTINEL_998877\n"
    )
    router_err_bin.write_text(
        f"#!/usr/bin/env python3\nimport sys\nsys.stdin.read()\nsys.stderr.write({long_router_stderr!r})\nsys.exit(2)\n",
        encoding="utf-8",
    )
    router_err_bin.chmod(router_err_bin.stat().st_mode | stat.S_IEXEC)

    generic_err_bin = tmp_path / "fake_codex_generic_rc2.py"
    generic_err_bin.write_text(
        "#!/usr/bin/env python3\nimport sys\nsys.stdin.read()\nsys.stderr.write('transport broke mid-flight\\n')\nsys.exit(2)\n",
        encoding="utf-8",
    )
    generic_err_bin.chmod(generic_err_bin.stat().st_mode | stat.S_IEXEC)

    stage_wsl = tmp_path / "cli_stage"
    c_info_router = {
        "available": True,
        "executable": str(router_err_bin),
        "is_windows_exe_under_wsl": False,
        "stage_root_wsl": stage_wsl,
        "stage_root_cli_str": str(stage_wsl),
        "auth_mode": "chatgpt",
        "provider_backend": "openai_chatgpt_subscription_codex_cli",
    }
    cli_no_pause = m6f.FrontierCodexClient(
        codex_info=c_info_router,
        model="gpt-6.2-sol",
        reasoning_effort="medium",
        timeout_seconds=15,
        pause_on_infra_failure=False,
    )
    res_np = cli_no_pause.call_structured(
        system_prompt="sys",
        conversation_turns=[{"role": "user", "content": "hi"}],
        output_schema={"type": "object"},
        stage_subdir="sub_router_np",
    )
    assert res_np["ok"] is False
    assert res_np["dispatch_outcome"] == "pre_dispatch_failure"
    assert res_np["usage_unknown_attempt_count"] == 1
    assert "TAIL_SENTINEL_998877" in res_np["stderr"]  # Zero 400-char truncation!
    assert "ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC" in res_np["error"]
    att_ledger = json.loads(Path(res_np["attempts_ledger_path"]).read_text(encoding="utf-8"))
    assert att_ledger["dispatch_outcome"] == "pre_dispatch_failure"
    assert "TAIL_SENTINEL_998877" in att_ledger["stderr"]

    cli_pause = m6f.FrontierCodexClient(
        codex_info=c_info_router,
        model="gpt-6.2-sol",
        reasoning_effort="medium",
        timeout_seconds=15,
        pause_on_infra_failure=True,
    )
    with pytest.raises(m6f.InfraExecutionPausedError) as exc_info:
        cli_pause.call_structured(
            system_prompt="sys",
            conversation_turns=[{"role": "user", "content": "hi"}],
            output_schema={"type": "object"},
            stage_subdir="sub_router_pause",
        )
    assert exc_info.value.dispatch_outcome == "pre_dispatch_failure"
    assert exc_info.value.call_result is not None
    assert Path(exc_info.value.call_result["attempts_ledger_path"]).is_file()

    # Generic `rc=2` WITHOUT `[codex-router][ERROR]` MUST be classified as `post_dispatch_unknown`, NOT `pre_dispatch_failure`!
    cli_gen = m6f.FrontierCodexClient(
        codex_info={**c_info_router, "executable": str(generic_err_bin)},
        model="gpt-6.2-sol",
        reasoning_effort="medium",
        timeout_seconds=15,
        pause_on_infra_failure=False,
    )
    res_gen = cli_gen.call_structured(
        system_prompt="sys",
        conversation_turns=[{"role": "user", "content": "hi"}],
        output_schema={"type": "object"},
        stage_subdir="sub_generic_rc2",
    )
    assert res_gen["dispatch_outcome"] == "post_dispatch_unknown"

    # External router provenance helper check (`V02`)
    shim_script = tmp_path / "codex_shim.sh"
    entry_py = tmp_path / "codex_routed_bin.py"
    router_mod_py = tmp_path / "codex_account_router.py"
    entry_py.write_text("# router entry\n", encoding="utf-8")
    router_mod_py.write_text("# router module\n", encoding="utf-8")
    shim_script.write_text(
        f'#!/usr/bin/env sh\nexport CODEX_REAL_BIN="/usr/bin/true"\nexec python3 "{entry_py}" "$@"\n',
        encoding="utf-8",
    )
    r_prov = _collect_external_router_provenance({"executable": str(shim_script), "auth_mode": "chatgpt"})
    assert r_prov["resolved_target_sha256"] == hashlib.sha256(shim_script.read_bytes()).hexdigest()
    assert r_prov["router_entry_script_sha256"] == hashlib.sha256(entry_py.read_bytes()).hexdigest()
    assert r_prov["router_module_sha256"] == hashlib.sha256(router_mod_py.read_bytes()).hexdigest()

    # --- Part B: Stream pause on `rc=2` NameError (0 scientific state pollution) -> clean prefix resume ---
    sp_k3 = UNIT_TEST_M102_WORLD_SPECS[1]
    s0_k3, tasks_k3, man_k3 = build_m102_world_tasks(sp_k3)
    st0_k3, pub0_k3, _ = materialize_m101_public_study_and_sha(s0_k3)
    obs0_k3 = compute_m102_blind_observables(st0_k3)
    src_code, _ = compile_m101_dag_to_instrumented_solver_code(
        ExecutableComputationDAG(
            "s0_k3",
            ["node_00", "node_01", "node_02"],
            [("__input__", "node_00"), ("__input__", "node_01"), ("__input__", "node_02"), ("node_00", "node_01"), ("node_01", "node_02")],
            "node_02",
            {"node_00": "a0", "node_01": "b0", "node_02": "c0"},
        ),
        {
            "a0": ExecutableModuleNode("node_00", "a0", build_ref_dev_node_pa_code("A0")),
            "b0": ExecutableModuleNode("node_01", "b0", build_ref_dev_node_pb_code("B0")),
            "c0": ExecutableModuleNode("node_02", "c0", REF_DEV_NODE_JOIN_READOUT_PY),
        },
    )
    g0_k3 = _fast_in_process_public_gate(task=s0_k3, candidate_code=src_code + "\n# PASS_MARKER\n", pub_sha_override=pub0_k3)

    call_history: list[tuple[str, str]] = []
    public_cvs_on_step2 = []
    fault_state = {"inject_rc2_on_step2": True, "inject_synthesis_fault": False}

    class _FaultInjectBackend:
        def make_client(self, *, role: str, world_id: str, arm: str, ep_sn: str) -> Any:
            class _Cli:
                def call_structured(self, *, system_prompt: str, conversation_turns: list[dict[str, Any]], output_schema: dict[str, Any], stage_subdir: str) -> dict[str, Any]:
                    call_history.append((ep_sn, stage_subdir))
                    step_num = int(ep_sn.rsplit("_batch_", 1)[-1])
                    if step_num == 2 and fault_state["inject_rc2_on_step2"]:
                        return {
                            "ok": False,
                            "call_uuid": "fault_uuid_step2_0001",
                            "dispatch_outcome": "pre_dispatch_failure",
                            "usage_unknown_attempt_count": 1,
                            "stderr": long_router_stderr,
                            "error": f"rc=2; errs=[]; stderr={long_router_stderr}",
                        }
                    if "init_decomp_" in stage_subdir:
                        return {
                            "ok": True,
                            "parsed": {
                                "action": "split_node",
                                "rationale": "split",
                                "nodes": ["node_00", "node_01"],
                                "edges": [["__input__", "node_00"], ["__input__", "node_01"], ["node_00", "node_01"]],
                                "sink_node_id": "node_01",
                                "node_modules": [
                                    {"node_id": "node_00", "code": build_ref_dev_node_pa_code("A0") + "\n# PASS_MARKER\n"},
                                    {"node_id": "node_01", "code": REF_DEV_NODE_JOIN_READOUT_PY + "\n# PASS_MARKER\n"},
                                ],
                            },
                        }
                    if "edit_plan_" in stage_subdir:
                        pay = json.loads(conversation_turns[0]["content"])
                        base = [d for d in pay["existing_verified_dags"] if len(d["nodes"]) == 2][0]
                        return {
                            "ok": True,
                            "parsed": {
                                "action": "rewire_edge" if step_num == 2 else "reuse_subgraph",
                                "rationale": "update sink",
                                "base_dag_id": base["dag_id"],
                                "new_nodes": base["nodes"],
                                "new_edges": base["edges"],
                                "new_sink_node_id": "node_01",
                                "reused_node_versions": [{"node_id": "node_00", "version_id": base["node_versions"]["node_00"]}],
                                "editable_node_ids": ["node_01"],
                            },
                        }
                    return {"ok": False}

            return _Cli()

        def solve_in_sandbox(self, *, task: Any, role: str, world_id: str, arm: str, ep_sn: str, sub_tag: str) -> tuple[dict[str, str], dict[str, Any]]:
            call_history.append((ep_sn, sub_tag))
            if ep_sn == tasks_k3[1].short_name and sub_tag.startswith("dag_edit_") and fault_state["inject_synthesis_fault"]:
                return {}, {
                    "ok": False,
                    "dispatch_outcome": "pre_dispatch_failure",
                    "stderr": long_router_stderr,
                }
            return {"node_01.py": REF_DEV_NODE_JOIN_READOUT_PY + f"\n# STEP_OK_{ep_sn}\n"}, {"turns_used": 1}

        def induce_guards(self, **_kw: Any) -> dict[str, Any]:
            return {"accepted": False}

    def _step_specific_gate(*, task: Any, candidate_code: str, expect_dag_trace: bool = False) -> dict[str, Any]:
        if task.short_name == tasks_k3[1].short_name:
            public_cvs_on_step2.append(candidate_code)
        return _fast_in_process_public_gate(
            task=task,
            candidate_code=candidate_code,
            expect_dag_trace=expect_dag_trace,
            accept_predicate=lambda t, c, _tr: (f"STEP_OK_{t.short_name}" in c or (t.short_name == s0_k3.short_name and "PASS_MARKER" in c)),
        )

    pause_dir = tmp_path / "v02_pause_resume"
    with pytest.raises(m6f.InfraExecutionPausedError) as p_exc:
        _run_one_m102_world_arm_stream(
            spec=sp_k3,
            arm="Hegel_SelectiveBoundedDAG_Online",
            s_task=s0_k3,
            stream_tasks=tasks_k3[:3],
            schedule_manifest=man_k3[:3],
            base_v7_forest=PhilosophicalForest(),
            base_v7_archive={},
            source_monolithic_code=src_code,
            source_pub_sha256=pub0_k3,
            source_obs=obs0_k3,
            source_public_gate=g0_k3,
            model="mock",
            codex_info={},
            stream_out_dir=pause_dir,
            run_id="ut_v02_pause",
            max_turns=4,
            reasoning_effort="medium",
            mock_backend=_FaultInjectBackend(),
            pause_on_infra_failure=True,
            gate_fn=_step_specific_gate,
            grade_fn=lambda *, task, candidate_code: {"strict_pass": True, "reward": 1.0, "verifier_wall_ms": 2.0},
        )
    assert p_exc.value.dispatch_outcome == "pre_dispatch_failure"
    # Step 3 MUST NOT have started!
    assert not (pause_dir / tasks_k3[2].task_id).exists()
    pause_state = json.loads((pause_dir / "infra_pause_state.json").read_text(encoding="utf-8"))
    assert pause_state["paused_at_step"] == 2
    assert pause_state["execution_mode"] == "infra_interrupted_no_candidate"
    assert "ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC" in pause_state["stderr"]

    # Verify Step 1 checkpoint has ZERO Step-2 scientific state pollution and 100% bijective probe index!
    ck1 = PersistentMechanismGraph.load_checkpoint(pause_dir / "graph_ckpt_after_step_01.json")
    ps1 = ProbeReceiptStore(pause_dir / "probe_receipts", graph=ck1)
    hyd1 = hydrate_m101_full_prefix_state(ck1, ps1, allowed_guard_features=M102_OBSERVABLE_NAMES)
    assert hyd1["online_policy_state_complete"] is True
    assert hyd1["online_policy_state"]["consecutive_failed_dag_searches"] == 0
    assert hyd1["online_policy_state"]["failed_search_events"] == []
    # Only Step 1's negative witness on `dag_00` exists; ZERO Step-2 negative witnesses added!
    assert sum(len(v) for v in hyd1["dag_neg_obs"].values()) == 1

    # Now clear the router fault and resume from `graph_ckpt_after_step_01.json`: Step 1 is NOT re-run!
    fault_state["inject_rc2_on_step2"] = False
    fault_state["inject_synthesis_fault"] = True
    calls_before_resume = len(call_history)
    cvs_before_resume = len(public_cvs_on_step2)
    assert 0 < cvs_before_resume == pause_state["pre_llm_budget"]["used"] <= 4
    assert not pause_state["pre_llm_budget"]["dispatch_already_occurred"]
    resume_stream = partial(_run_one_m102_world_arm_stream,
        spec=sp_k3,
        arm="Hegel_SelectiveBoundedDAG_Online",
        s_task=s0_k3,
        stream_tasks=tasks_k3[:3],
        schedule_manifest=man_k3[:3],
        base_v7_forest=PhilosophicalForest(),
        base_v7_archive={},
        source_monolithic_code=src_code,
        source_pub_sha256=pub0_k3,
        source_obs=obs0_k3,
        source_public_gate=g0_k3,
        model="mock",
        codex_info={},
        stream_out_dir=pause_dir,
        run_id="ut_v02_pause",
        max_turns=4,
        reasoning_effort="medium",
        mock_backend=_FaultInjectBackend(),
        pause_on_infra_failure=True,
        resume_from_checkpoint=pause_dir / "graph_ckpt_after_step_01.json",
        gate_fn=_step_specific_gate,
        grade_fn=lambda *, task, candidate_code: {"strict_pass": True, "reward": 1.0, "verifier_wall_ms": 2.0},
    )
    with pytest.raises(m6f.InfraExecutionPausedError):
        resume_stream()
    synthesis_pause = json.loads((pause_dir / "infra_pause_state.json").read_text(encoding="utf-8"))
    assert synthesis_pause["pre_llm_budget"]["used"] == cvs_before_resume
    assert synthesis_pause["pre_llm_budget"]["pre_llm_wall_ms"] == pause_state["pre_llm_budget"]["pre_llm_wall_ms"]
    assert synthesis_pause["pre_llm_budget"]["cache"] == pause_state["pre_llm_budget"]["cache"]
    assert synthesis_pause["pre_llm_budget"]["dispatch_already_occurred"]
    assert synthesis_pause["edit_res"]["ok"]
    assert synthesis_pause["ep_plan"]["action"] == "rewire_edge"
    assert len(public_cvs_on_step2) == cvs_before_resume

    fault_state["inject_synthesis_fault"] = False
    calls_at_second_pause = len(call_history)
    attempted_withdrawals = []
    verify_fk = m102_runner.verify_m101_cut_withdrawal_external_fk

    def record_withdrawal(ticket: CutWithdrawalMergeReceipt, *args: Any, **kwargs: Any) -> dict[str, Any]:
        attempted_withdrawals.append(ticket)
        return verify_fk(ticket, *args, **kwargs)

    monkeypatch.setattr(m102_runner, "verify_m101_cut_withdrawal_external_fk", record_withdrawal)
    resumed_sum = resume_stream()
    assert attempted_withdrawals
    for ticket in attempted_withdrawals:
        assert ticket.preserved_node_probe_id != ticket.failing_joint_probe_id
    step2_paid_after_second_pause = [tag for ep, tag in call_history[calls_at_second_pause:] if ep == tasks_k3[1].short_name]
    assert step2_paid_after_second_pause == ["dag_edit_rewire_edge"]
    assert not (pause_dir / "infra_pause_state.json").exists()
    post_resume_eps = [ep_sn for ep_sn, _ in call_history[calls_before_resume:]]
    assert tasks_k3[0].short_name not in post_resume_eps  # Zero re-billing of completed Step 1!
    assert resumed_sum["episode_count"] == 3 and resumed_sum["strict_passes"] == 3

    # --- Part C: Planner stderr preservation (`dcc91322` fix) & non-`zero_llm_replay` failed `execution_mode` ---
    class _PlannerFailNoCandBackend:
        def make_client(self, *, role: str, world_id: str, arm: str, ep_sn: str) -> Any:
            class _Cli:
                def call_structured(self, *, system_prompt: str, conversation_turns: list[dict[str, Any]], output_schema: dict[str, Any], stage_subdir: str) -> dict[str, Any]:
                    if "init_decomp_" in stage_subdir:
                        return {
                            "ok": True,
                            "parsed": {
                                "action": "split_node",
                                "rationale": "split",
                                "nodes": ["node_00", "node_01"],
                                "edges": [["__input__", "node_00"], ["__input__", "node_01"], ["node_00", "node_01"]],
                                "sink_node_id": "node_01",
                                "node_modules": [
                                    {"node_id": "node_00", "code": build_ref_dev_node_pa_code("A0") + "\n# S0_OK\n"},
                                    {"node_id": "node_01", "code": REF_DEV_NODE_JOIN_READOUT_PY + "\n# S0_OK\n"},
                                ],
                            },
                        }
                    return {
                        "ok": False,
                        "call_uuid": "dcc91322_repro_uuid",
                        "dispatch_outcome": "scientific_rejection",
                        "stderr": "PLANNER_STDERR_DETAIL_DCC91322_PRESERVED",
                        "error": "invalid_schema_json:Expecting value",
                    }

            return _Cli()

        def solve_in_sandbox(self, **_kw: Any) -> tuple[dict[str, str], dict[str, Any]]:
            # Agent spent 2 turns but produced NO `batch_solver.py`!
            return {}, {"turns_used": 2}

        def induce_guards(self, **_kw: Any) -> dict[str, Any]:
            return {"accepted": False}

    pf_dir = tmp_path / "v02_planner_diag"
    pf_sum = _run_one_m102_world_arm_stream(
        spec=sp_k3,
        arm="Eager_BoundedDAG_Online",
        s_task=s0_k3,
        stream_tasks=tasks_k3[:1],
        schedule_manifest=man_k3[:1],
        base_v7_forest=PhilosophicalForest(),
        base_v7_archive={},
        source_monolithic_code=src_code,
        source_pub_sha256=pub0_k3,
        source_obs=obs0_k3,
        source_public_gate=g0_k3,
        model="mock",
        codex_info={},
        stream_out_dir=pf_dir,
        run_id="ut_v02_pf",
        max_turns=4,
        reasoning_effort="medium",
        mock_backend=_PlannerFailNoCandBackend(),
        pause_on_infra_failure=False,
        gate_fn=lambda *, task, candidate_code, expect_dag_trace=False: _fast_in_process_public_gate(
            task=task,
            candidate_code=candidate_code,
            expect_dag_trace=expect_dag_trace,
            accept_predicate=lambda _t, c, _tr: "S0_OK" in c,
        ),
        grade_fn=lambda *, task, candidate_code: {"strict_pass": False, "reward": 0.0},
    )
    f_ev = [e for e in pf_sum["failed_search_events"] if e["phase"] == "edit_plan_call_failed"]
    assert len(f_ev) == 1
    assert "PLANNER_STDERR_DETAIL_DCC91322_PRESERVED" in f_ev[0]["stderr"]
    assert "invalid_schema_json" in f_ev[0]["error"]
    ep1_sum = json.loads((pf_dir / tasks_k3[0].task_id / "00_episode_summary.json").read_text(encoding="utf-8"))
    assert ep1_sum["execution_mode"] == "failed_solve_no_candidate"
    assert ep1_sum["execution_mode"] != "zero_llm_replay"


# ============================================================================
# 3. V04 — Interface-Compatible Compositional Matching & Archive Feedback
# ============================================================================


def test_v04_interface_compatible_compositional_matching_exact_a03_repro_and_archive_feedback(tmp_path: Path) -> None:
    # --- Part A: Exact sealed `conf_m102_a03` S4 -> S5 `dag_05_r00` & `dag_05_r02` rejection before compilation/CV ---
    a03_stream_dir = SEALED_M102_CONF_DIR / "continual_streams" / "conf_m102_a03" / "Hegel_SelectiveBoundedDAG_Online"
    ck4_raw = json.loads((a03_stream_dir / "graph_ckpt_after_step_04.json").read_text(encoding="utf-8"))
    st4_blob = ck4_raw["questions"][M102_DAG_LEDGER_FOREST_KEY]

    # Hydrate older JSON lacking `interface_contract` -> backward-compatibly populates `interface_contract`!
    nlib_a03 = {k: ExecutableModuleNode.from_dict(v) for k, v in st4_blob["node_library"].items()}
    dags_a03 = {d["dag_id"]: ExecutableComputationDAG.from_dict(d) for d in st4_blob["dag_library"]}
    dag_05 = dags_a03["dag_05"]

    assert nlib_a03["nv_00_00"].interface_contract["entrypoint_kind"] == "solve_batch_monolithic"
    assert nlib_a03["nv_00_02"].interface_contract["entrypoint_kind"] == "solve_batch_monolithic"

    # Confirm the two historical invalid combinations match the exact raw SHA-256s in `invalid_combination_exact_hash_reproduction.json`
    bad_r00 = ExecutableComputationDAG(
        "dag_05_r00", dag_05.nodes, dag_05.edges, dag_05.sink_node_id, {"node_00": "nv_00_02", "node_01": "nv_01_07", "node_02": "nv_02_05"}
    )
    bad_r02 = ExecutableComputationDAG(
        "dag_05_r02", dag_05.nodes, dag_05.edges, dag_05.sink_node_id, {"node_00": "nv_00_00", "node_01": "nv_01_07", "node_02": "nv_02_05"}
    )
    _, meta_r00 = compile_m101_dag_to_instrumented_solver_code(bad_r00, nlib_a03)
    _, meta_r02 = compile_m101_dag_to_instrumented_solver_code(bad_r02, nlib_a03)
    assert meta_r00["compiled_sha256"] == "2d0a8be4000a906470395a9ef6502070005819031caa862fc9db0cf8a25bcb2c"
    assert meta_r02["compiled_sha256"] == "c0d96a2a6bba57eab361ea459a3b7e3ff8b889c556bb4bb20e438561fde1e5f7"

    # Both MUST be rejected by `check_m101_node_version_interface_compatible` AND `_rank_compositional_node_version_combinations_m102`!
    for bad_vid in ("nv_00_00", "nv_00_02"):
        chk = check_m101_node_version_interface_compatible(
            nlib_a03[bad_vid],
            target_node_id="node_00",
            incoming_sources=["__input__"],
            is_multi_node_dag=True,
            is_sink=False,
        )
        assert chk["compatible"] is False
        assert "monolithic_solve_batch_incompatible_with_multi_node_dag" in chk["reasons"]

    # Meanwhile legal `K = 1` usage of `nv_00_00` and `nv_00_02` MUST remain compatible!
    for k1_vid in ("nv_00_00", "nv_00_02"):
        chk_k1 = check_m101_node_version_interface_compatible(
            nlib_a03[k1_vid],
            target_node_id="node_00",
            incoming_sources=["__input__"],
            is_multi_node_dag=False,
            is_sink=True,
        )
        assert chk_k1["compatible"] is True

    a03_spec = next(sp for sp in CONFIRMATION_M102_WORLD_SPECS if sp.world_id == "conf_m102_a03")
    _, tasks_a03, _ = build_m102_world_tasks(a03_spec)
    st_s5, pub_s5, _ = materialize_m101_public_study_and_sha(tasks_a03[4])
    obs_s5 = compute_m102_blind_observables(st_s5)
    ranked_comp_s5 = _rank_compositional_node_version_combinations_m102(
        template_dag=dag_05,
        node_library=nlib_a03,
        node_pos_obs=st4_blob["node_pos_obs"],
        obs_now=obs_s5,
        already_tried_fingerprints={dag_05.topology_fingerprint()},
        max_candidates=5,
        public_input_sha256=pub_s5,
    )
    for cd in ranked_comp_s5:
        assert cd.node_versions["node_00"] not in {"nv_00_00", "nv_00_02"}

    # --- Part B: Verify ALL `18/18` accepted compositional replay probes in sealed M10.2 confirmation continue to pass! ---
    accepted_comp_checked = 0
    for probe_fp in sorted((SEALED_M102_CONF_DIR / "continual_streams").glob("*/*/probe_receipts/*.json")):
        env = json.loads(probe_fp.read_text(encoding="utf-8"))
        if env.get("probe_kind") != "pre_llm_compositional_replay_probe":
            continue
        rec = env.get("receipt") or {}
        if not rec.get("accepted"):
            continue
        tr = rec["dag_runtime_trace"]
        node_shas_acc: dict[str, str] = tr["node_code_shas"]
        stream_d = probe_fp.parents[1]
        ck16 = json.loads((stream_d / "graph_ckpt_after_step_16.json").read_text(encoding="utf-8"))
        nlib_16 = {
            k: ExecutableModuleNode.from_dict(v)
            for k, v in ck16["questions"][M102_DAG_LEDGER_FOREST_KEY]["node_library"].items()
        }
        sha_to_node = {m.code_sha256: m for m in nlib_16.values()}
        incoming_acc = tr["edge_consumption_checks"]
        is_multi_acc = int(tr["active_node_count"]) > 1
        sink_nid = tr["topo_order"][-1]
        up_ic = {nid: sha_to_node[sha].interface_contract for nid, sha in node_shas_acc.items()}
        for nid, sha in node_shas_acc.items():
            chk_acc = check_m101_node_version_interface_compatible(
                sha_to_node[sha],
                target_node_id=nid,
                incoming_sources=incoming_acc[nid],
                is_multi_node_dag=is_multi_acc,
                is_sink=(nid == sink_nid),
                upstream_contracts=up_ic,
            )
            assert chk_acc["compatible"] is True, f"False rejection on accepted probe {probe_fp.name} node {nid}: {chk_acc}"
        accepted_comp_checked += 1
    assert accepted_comp_checked == 18

    # Separate caching check: CV verdict on `input_A` blocks `input_A` ONLY, NOT `input_B`!
    nlib_sep = {
        "a0": ExecutableModuleNode("node_00", "a0", build_ref_dev_node_pa_code("A0")),
        "a1": ExecutableModuleNode("node_00", "a1", build_ref_dev_node_pa_code("A1")),
        "c0": ExecutableModuleNode("node_01", "c0", REF_DEV_NODE_JOIN_READOUT_PY),
    }
    tmpl_sep = ExecutableComputationDAG(
        "dag_sep",
        ["node_00", "node_01"],
        [("__input__", "node_00"), ("__input__", "node_01"), ("node_00", "node_01")],
        "node_01",
        {"node_00": "a0", "node_01": "c0"},
    )
    cv_cache: dict[str, dict[str, Any]] = {}
    c_a = _rank_compositional_node_version_combinations_m102(
        template_dag=tmpl_sep,
        node_library=nlib_sep,
        node_pos_obs={"a0": [obs_s5], "a1": [obs_s5], "c0": [obs_s5]},
        obs_now=obs_s5,
        already_tried_fingerprints={tmpl_sep.topology_fingerprint()},
        evaluated_compositional_cv_verdicts=cv_cache,
        public_input_sha256="input_A_sha",
    )
    assert len(c_a) == 1
    from scripts.run_m10_2_selective_bounded_dag_experiment import _compute_dag_code_combination_fingerprint

    fp_combo = _compute_dag_code_combination_fingerprint(c_a[0], nlib_sep)
    cv_cache[f"{fp_combo}::input_A_sha::{SHARED_KERNEL_VERSION}"] = {"accepted": False, "failure_kind": "scientific_or_numerical"}
    assert (
        _rank_compositional_node_version_combinations_m102(
            template_dag=tmpl_sep,
            node_library=nlib_sep,
            node_pos_obs={"a0": [obs_s5], "a1": [obs_s5], "c0": [obs_s5]},
            obs_now=obs_s5,
            already_tried_fingerprints={tmpl_sep.topology_fingerprint()},
            evaluated_compositional_cv_verdicts=cv_cache,
            public_input_sha256="input_A_sha",
        )
        == []
    )
    assert (
        len(
            _rank_compositional_node_version_combinations_m102(
                template_dag=tmpl_sep,
                node_library=nlib_sep,
                node_pos_obs={"a0": [obs_s5], "a1": [obs_s5], "c0": [obs_s5]},
                obs_now=obs_s5,
                already_tried_fingerprints={tmpl_sep.topology_fingerprint()},
                evaluated_compositional_cv_verdicts=cv_cache,
                public_input_sha256="input_B_sha_DIFFERENT",
            )
        )
        == 1
    )

    # --- Part C: Verified multi-node DAGs (`dag_edit_*` + compositional reuse) staged in `prior_archive_entries` ---
    sp_ut = UNIT_TEST_M102_WORLD_SPECS[1]
    s0_u, tasks_u, man_u = build_m102_world_tasks(sp_ut)
    st0_u, pub0_u, _ = materialize_m101_public_study_and_sha(s0_u)
    obs0_u = compute_m102_blind_observables(st0_u)
    s0_code_u, _ = compile_m101_dag_to_instrumented_solver_code(
        ExecutableComputationDAG(
            "s0_u",
            ["node_00", "node_01", "node_02"],
            [("__input__", "node_00"), ("__input__", "node_01"), ("__input__", "node_02"), ("node_00", "node_01"), ("node_01", "node_02")],
            "node_02",
            {"node_00": "a0", "node_01": "b0", "node_02": "c0"},
        ),
        {
            "a0": ExecutableModuleNode("node_00", "a0", build_ref_dev_node_pa_code("A0")),
            "b0": ExecutableModuleNode("node_01", "b0", build_ref_dev_node_pb_code("B0")),
            "c0": ExecutableModuleNode("node_02", "c0", REF_DEV_NODE_JOIN_READOUT_PY),
        },
    )
    g0_u = _fast_in_process_public_gate(task=s0_u, candidate_code=s0_code_u + "\n# PASS_MARKER\n", pub_sha_override=pub0_u)
    observed_fallback_manifests: list[list[dict[str, Any]]] = []

    class _ArchiveFeedbackMock:
        def make_client(self, *, role: str, world_id: str, arm: str, ep_sn: str) -> Any:
            class _Cli:
                def call_structured(self, *, system_prompt: str, conversation_turns: list[dict[str, Any]], output_schema: dict[str, Any], stage_subdir: str) -> dict[str, Any]:
                    step_num = int(ep_sn.rsplit("_batch_", 1)[-1])
                    if "init_decomp_" in stage_subdir:
                        return {
                            "ok": True,
                            "parsed": {
                                "action": "split_node",
                                "rationale": "split",
                                "nodes": ["node_00", "node_01"],
                                "edges": [["__input__", "node_00"], ["__input__", "node_01"], ["node_00", "node_01"]],
                                "sink_node_id": "node_01",
                                "node_modules": [
                                    {"node_id": "node_00", "code": build_ref_dev_node_pa_code("A0") + "\n# DECOMP_S0\n"},
                                    {"node_id": "node_01", "code": REF_DEV_NODE_JOIN_READOUT_PY + "\n# DECOMP_S0\n"},
                                ],
                            },
                        }
                    if "edit_plan_" in stage_subdir:
                        pay = json.loads(conversation_turns[0]["content"])
                        base = [d for d in pay["existing_verified_dags"] if len(d["nodes"]) == 2][0]
                        if step_num == 1:
                            return {
                                "ok": True,
                                "parsed": {
                                    "action": "reuse_subgraph",
                                    "rationale": "edit node_00",
                                    "base_dag_id": base["dag_id"],
                                    "new_nodes": base["nodes"],
                                    "new_edges": base["edges"],
                                    "new_sink_node_id": "node_01",
                                    "reused_node_versions": [{"node_id": "node_01", "version_id": base["node_versions"]["node_01"]}],
                                    "editable_node_ids": ["node_00"],
                                },
                            }
                        if step_num == 2:
                            return {
                                "ok": True,
                                "parsed": {
                                    "action": "reuse_subgraph",
                                    "rationale": "edit node_01",
                                    "base_dag_id": base["dag_id"],
                                    "new_nodes": base["nodes"],
                                    "new_edges": base["edges"],
                                    "new_sink_node_id": "node_01",
                                    "reused_node_versions": [{"node_id": "node_00", "version_id": base["node_versions"]["node_00"]}],
                                    "editable_node_ids": ["node_01"],
                                },
                            }
                        return {
                            "ok": True,
                            "parsed": {
                                "action": "keep_monolithic",
                                "rationale": "fallback on step 4",
                                "base_dag_id": base["dag_id"],
                                "new_nodes": ["node_00"],
                                "new_edges": [["__input__", "node_00"]],
                                "new_sink_node_id": "node_00",
                                "reused_node_versions": [],
                                "editable_node_ids": ["node_00"],
                            },
                        }
                    return {"ok": False}

            return _Cli()

        def solve_in_sandbox(self, *, task: Any, role: str, world_id: str, arm: str, ep_sn: str, sub_tag: str) -> tuple[dict[str, str], dict[str, Any]]:
            step_num = int(ep_sn.rsplit("_batch_", 1)[-1])
            if step_num == 1:
                return {"node_00.py": build_ref_dev_node_pa_code("A1") + "\n# N0_V_S1\n"}, {"turns_used": 1}
            if step_num == 2:
                return {"node_01.py": REF_DEV_NODE_JOIN_READOUT_PY + "\n# N1_V_S2\n"}, {"turns_used": 1}
            # Step 4 `mono_fallback_solve`: execute `task.public_setup_py` in temp dir to inspect `/tmp/hegel_continual_archive/`!
            tmp_arch = tmp_path / "inspect_arch_s4"
            tmp_arch.mkdir(parents=True, exist_ok=True)
            patched = (
                task.public_setup_py.replace("/holdout_task", str(tmp_arch))
                .replace("/tmp/hegel_continual_archive", str(tmp_arch / "arch"))
            )
            exec(compile(patched, "<s4_arch>", "exec"), {})
            man_json = json.loads((tmp_arch / "arch" / "archive_manifest.json").read_text(encoding="utf-8"))
            for item in man_json:
                local_fp = str(item["solver_path"]).replace("/tmp/hegel_continual_archive", str(tmp_arch / "arch"))
                actual_sha = hashlib.sha256(Path(local_fp).read_bytes()).hexdigest()
                assert actual_sha == item["compiled_sha256"]
            observed_fallback_manifests.append(man_json)
            return {"batch_solver.py": "def solve_batch(study):\n    # S4_MONO_OK\n    return {}\n"}, {"turns_used": 1}

        def induce_guards(self, **_kw: Any) -> dict[str, Any]:
            return {"accepted": False}

    def _arch_gate(*, task: Any, candidate_code: str, expect_dag_trace: bool = False) -> dict[str, Any]:
        sn = task.short_name
        if sn == s0_u.short_name:
            ok = "DECOMP_S0" in candidate_code
        elif sn.endswith("_01"):
            ok = "N0_V_S1" in candidate_code and "DECOMP_S0" in candidate_code
        elif sn.endswith("_02"):
            ok = "DECOMP_S0" in candidate_code and "N1_V_S2" in candidate_code
        elif sn.endswith("_05"):
            # Step 3 (`S05_unseen_comb_2` = `(A0, B1, C1)`): unseen compositional combo `(N0_V_S1 + N1_V_S2)` succeeds at 0 LLM calls!
            ok = "N0_V_S1" in candidate_code and "N1_V_S2" in candidate_code
        else:
            ok = "S4_MONO_OK" in candidate_code
        return _fast_in_process_public_gate(task=task, candidate_code=candidate_code, expect_dag_trace=expect_dag_trace, accept_predicate=lambda *_: ok)

    sub_tasks = (tasks_u[0], tasks_u[1], tasks_u[4], tasks_u[2])
    sub_man = [man_u[0], man_u[1], man_u[4], man_u[2]]
    arch_sum = _run_one_m102_world_arm_stream(
        spec=sp_ut,
        arm="Eager_BoundedDAG_Online",
        s_task=s0_u,
        stream_tasks=sub_tasks,
        schedule_manifest=sub_man,
        base_v7_forest=PhilosophicalForest(),
        base_v7_archive={},
        source_monolithic_code=s0_code_u,
        source_pub_sha256=pub0_u,
        source_obs=obs0_u,
        source_public_gate=g0_u,
        model="mock",
        codex_info={},
        stream_out_dir=tmp_path / "v04_arch_stream",
        run_id="ut_v04_arch",
        max_turns=4,
        reasoning_effort="medium",
        mock_backend=_ArchiveFeedbackMock(),
        gate_fn=_arch_gate,
        grade_fn=lambda *, task, candidate_code: {"strict_pass": True, "reward": 1.0, "verifier_wall_ms": 2.0},
    )
    assert arch_sum["compositional_reuse_passes"] == 1
    assert len(observed_fallback_manifests) == 1
    s4_manifest = observed_fallback_manifests[0]
    short_names_in_arch = {row["short_name"] for row in s4_manifest}
    # Step 1 (`dag_edit_reuse_subgraph`), Step 2 (`dag_edit_reuse_subgraph`), AND Step 3 (`zero_llm_compositional_reuse`)
    # MUST ALL be present in Step 4's fallback archive, with ZERO future Step-4 leakage!
    assert sub_tasks[0].short_name in short_names_in_arch
    assert sub_tasks[1].short_name in short_names_in_arch
    assert sub_tasks[2].short_name in short_names_in_arch
    assert sub_tasks[3].short_name not in short_names_in_arch
    assert all(bool(row.get("dag_id")) and bool(row.get("compiled_sha256")) for row in s4_manifest)


# ============================================================================
# 4. V05 — Strict v2 4th-Chain Withdrawal FK (`2/2` Real Pass, `6/6` Neg Fail)
# ============================================================================


def test_v05_strict_v2_withdrawal_fourth_chain_real_tickets_and_negative_controls(tmp_path: Path) -> None:
    real_cases = (
        ("conf_m102_a04", "m101wd_427153ba2a65b9401bad1715"),
        ("conf_m102_b02", "m101wd_37c8ec837bf6c7e8ae554b22"),
    )
    rejected_neg_controls = 0

    for wid, exp_wd_id in real_cases:
        s_dir = SEALED_M102_CONF_DIR / "continual_streams" / wid / "Hegel_SelectiveBoundedDAG_Online"
        ck16 = PersistentMechanismGraph.load_checkpoint(s_dir / "graph_ckpt_after_step_16.json")
        pstore = ProbeReceiptStore(s_dir / "probe_receipts", graph=ck16)
        hyd = hydrate_m101_full_prefix_state(ck16, pstore, allowed_guard_features=M102_OBSERVABLE_NAMES)
        assert len(hyd["withdrawals"]) == 1
        wd_real: CutWithdrawalMergeReceipt = hyd["withdrawals"][0]
        assert wd_real.receipt_id == exp_wd_id

        known_shas = {
            d.dag_id: {nid: hyd["node_library"][vid].code_sha256 for nid, vid in d.node_versions.items()}
            for d in hyd["dag_library"]
        }
        ver_real = verify_m101_cut_withdrawal_external_fk(
            wd_real,
            pstore,
            allowed_guard_features=M102_OBSERVABLE_NAMES,
            known_dag_node_shas=known_shas,
        )
        assert ver_real["verified"] is True
        assert ver_real["schema_mode"] == "strict_v2"
        assert ver_real["preserved_evidence_level"] == "runtime_interface_healthy"

        base_d = wd_real.to_dict()
        assert len({base_d[f"{role}_probe_id"] for role in ("prior_positive", "preserved_node", "failing_joint", "new_passing")}) == 4
        failing_joint_as_preserved = CutWithdrawalMergeReceipt.from_dict({
            **base_d,
            "preserved_node_probe_id": base_d["failing_joint_probe_id"],
            "preserved_node_receipt_sha256": base_d["failing_joint_receipt_sha256"],
        })
        failing_joint_as_preserved.receipt_id = failing_joint_as_preserved.compute_expected_receipt_id()
        with pytest.raises(ValueError, match="pairwise distinct"):
            verify_m101_cut_withdrawal_external_fk(
                failing_joint_as_preserved, pstore,
                allowed_guard_features=M102_OBSERVABLE_NAMES, known_dag_node_shas=known_shas,
            )
        rejected_neg_controls += 1

        # Negative Control 1 (`same_new_pass_receipt_as_preserved`): MUST FAIL!
        nc1 = CutWithdrawalMergeReceipt.from_dict(
            {
                **base_d,
                "preserved_node_probe_id": base_d["new_passing_probe_id"],
                "preserved_node_receipt_sha256": base_d["new_passing_receipt_sha256"],
            }
        )
        nc1.receipt_id = nc1.compute_expected_receipt_id()
        with pytest.raises(ValueError):
            verify_m101_cut_withdrawal_external_fk(
                nc1, pstore, allowed_guard_features=M102_OBSERVABLE_NAMES, known_dag_node_shas=known_shas
            )
        rejected_neg_controls += 1

        # Negative Control 2 (`upgrade_runtime_to_functional_without_evidence`): MUST FAIL!
        nc2 = CutWithdrawalMergeReceipt.from_dict({**base_d, "preserved_evidence_level": "functional_contract_verified"})
        nc2.receipt_id = nc2.compute_expected_receipt_id()
        with pytest.raises(ValueError, match="functional_contract_verified"):
            verify_m101_cut_withdrawal_external_fk(
                nc2, pstore, allowed_guard_features=M102_OBSERVABLE_NAMES, known_dag_node_shas=known_shas
            )
        rejected_neg_controls += 1

        # Negative Control 3 (`omit_required_arm_and_identity_fields` — both object mutation AND raw dict downgrade): MUST FAIL!
        nc3 = CutWithdrawalMergeReceipt.from_dict(base_d)
        nc3.arm = ""
        nc3.old_dag_node_code_shas = {}
        nc3.new_dag_node_code_shas = {}
        nc3.target_public_input_sha256 = ""
        nc3.receipt_id = nc3.compute_expected_receipt_id()
        assert "schema_version" in nc3.to_dict()  # v2 never silently drops schema_version!
        with pytest.raises(ValueError):
            verify_m101_cut_withdrawal_external_fk(
                nc3, pstore, allowed_guard_features=M102_OBSERVABLE_NAMES, known_dag_node_shas=known_shas
            )

        raw_downgraded = {
            k: v
            for k, v in base_d.items()
            if k not in {"schema_version", "arm", "old_dag_node_code_shas", "new_dag_node_code_shas", "target_public_input_sha256", "preserved_evidence_level"}
        }
        nc3_legacy = CutWithdrawalMergeReceipt.from_dict(raw_downgraded)
        nc3_legacy.receipt_id = nc3_legacy.compute_expected_receipt_id()
        with pytest.raises(ValueError):
            verify_m101_cut_withdrawal_external_fk(
                nc3_legacy, pstore, allowed_guard_features=M102_OBSERVABLE_NAMES, known_dag_node_shas=known_shas
            )
        rejected_neg_controls += 1

    assert rejected_neg_controls == 8  # Four independent controls on each real ticket.

    # Also verify preserved `public_input_sha256` mismatch is rejected, whereas verified functional contract evidence passes!
    g_syn = PersistentMechanismGraph(forest=PhilosophicalForest())
    ps_syn = ProbeReceiptStore(tmp_path / "v05_syn", graph=g_syn)
    old_s = {"node_00": "sha0", "node_01": "sha1"}
    new_s = {"node_00": "sha0", "node_01": "sha1_new"}
    e_pr = ps_syn.persist_probe_receipt(
        probe_id="m102p_pr",
        receipt={"accepted": True, "schema_valid": True, "execution_status": "completed", "failure_kind": "none", "public_input_sha256": "in_s0", "dag_runtime_trace": {"dag_id": "dag_01", "node_code_shas": old_s}},
        probe_kind="pre_llm_dag_probe",
        executed_utc="2026-11-29T00:00:01+00:00",
        metadata={"world_id": "ut_m102_k3", "arm": "Hegel_SelectiveBoundedDAG_Online", "step": 0},
    )
    e_h_wrong_in = ps_syn.persist_probe_receipt(
        probe_id="m102p_h_wrong_in",
        receipt={"healthy": True, "accepted": False, "schema_valid": True, "execution_status": "completed", "public_input_sha256": "WRONG_INPUT_SHA", "dag_id": "dag_01", "dag_runtime_trace": {"dag_id": "dag_01", "node_code_shas": old_s}},
        probe_kind="dag_node_health_probe",
        executed_utc="2026-11-29T00:00:05+00:00",
        metadata={"world_id": "ut_m102_k3", "arm": "Hegel_SelectiveBoundedDAG_Online", "step": 1},
    )
    e_h_func_ok = ps_syn.persist_probe_receipt(
        probe_id="m102p_h_func_ok",
        receipt={"healthy": True, "functional_contract_verified": True, "functional_contract_checks": {"node_00": "inlier_lstsq_verified"}, "accepted": False, "schema_valid": True, "execution_status": "completed", "public_input_sha256": "in_s1", "dag_id": "dag_01", "dag_runtime_trace": {"dag_id": "dag_01", "node_code_shas": old_s}},
        probe_kind="dag_node_health_probe",
        executed_utc="2026-11-29T00:00:06+00:00",
        metadata={"world_id": "ut_m102_k3", "arm": "Hegel_SelectiveBoundedDAG_Online", "step": 1},
    )
    e_fl = ps_syn.persist_probe_receipt(
        probe_id="m102p_fl",
        receipt={"accepted": False, "schema_valid": True, "execution_status": "completed", "failure_kind": "scientific_or_numerical", "public_input_sha256": "in_s1", "dag_runtime_trace": {"dag_id": "dag_01", "node_code_shas": old_s}},
        probe_kind="pre_llm_dag_probe",
        executed_utc="2026-11-29T00:00:07+00:00",
        metadata={"world_id": "ut_m102_k3", "arm": "Hegel_SelectiveBoundedDAG_Online", "step": 1},
    )
    e_nw = ps_syn.persist_probe_receipt(
        probe_id="m102p_nw",
        receipt={"accepted": True, "schema_valid": True, "execution_status": "completed", "failure_kind": "none", "public_input_sha256": "in_s1", "dag_runtime_trace": {"dag_id": "dag_02", "node_code_shas": new_s}},
        probe_kind="post_llm_dag_rewire_edge_gate",
        executed_utc="2026-11-29T00:00:10+00:00",
        metadata={"world_id": "ut_m102_k3", "arm": "Hegel_SelectiveBoundedDAG_Online", "step": 1},
    )
    wd_wrong_in = CutWithdrawalMergeReceipt(
        receipt_id="",
        world_id="ut_m102_k3",
        arm="Hegel_SelectiveBoundedDAG_Online",
        old_dag_id="dag_01",
        new_dag_id="dag_02",
        action="rewire_edge",
        prior_positive_probe_id="m102p_pr",
        prior_positive_receipt_sha256=e_pr["receipt_content_sha256"],
        preserved_node_probe_id="m102p_h_wrong_in",
        preserved_node_receipt_sha256=e_h_wrong_in["receipt_content_sha256"],
        failing_joint_probe_id="m102p_fl",
        failing_joint_receipt_sha256=e_fl["receipt_content_sha256"],
        new_passing_probe_id="m102p_nw",
        new_passing_receipt_sha256=e_nw["receipt_content_sha256"],
        preserved_old_dag_id="dag_01",
        expanded_guard_features=["stat_00"],
        old_dag_node_code_shas=old_s,
        new_dag_node_code_shas=new_s,
        target_public_input_sha256="in_s1",
    )
    wd_wrong_in.receipt_id = wd_wrong_in.compute_expected_receipt_id()
    with pytest.raises(ValueError, match="public_input_sha256"):
        verify_m101_cut_withdrawal_external_fk(
            wd_wrong_in, ps_syn, allowed_guard_features=M102_OBSERVABLE_NAMES, known_dag_node_shas={"dag_01": old_s, "dag_02": new_s}
        )

    wd_func_ok = CutWithdrawalMergeReceipt.from_dict(
        {
            **wd_wrong_in.to_dict(),
            "preserved_node_probe_id": "m102p_h_func_ok",
            "preserved_node_receipt_sha256": e_h_func_ok["receipt_content_sha256"],
            "preserved_evidence_level": "functional_contract_verified",
        }
    )
    wd_func_ok.receipt_id = wd_func_ok.compute_expected_receipt_id()
    res_func = verify_m101_cut_withdrawal_external_fk(
        wd_func_ok, ps_syn, allowed_guard_features=M102_OBSERVABLE_NAMES, known_dag_node_shas={"dag_01": old_s, "dag_02": new_s}
    )
    assert res_func["verified"] is True and res_func["preserved_evidence_level"] == "functional_contract_verified"


# ============================================================================
# 5. V06 — Exact Bounded 4-Clause Guard SAT Solver & 3-State Semantics
# ============================================================================


def test_v06_exact_bounded_four_clause_guard_sat_counterexample_and_three_state_semantics() -> None:
    boundary = check_axis_aligned_all_of_guard_satisfiability(
        branch_ids=["branch"], feature_names=["x"],
        positive_witnesses_by_branch={"branch": [{"x": 0.07}]},
        effective_negatives_by_branch={"branch": [{"x": 0.0}]},
    )
    assert boundary["satisfiability_status"] == "constructive_sat"
    assert boundary["constructive_guards"]["branch"]["all_of"] == [
        {"feature_name": "x", "op": ">=", "threshold": 0.035},
    ]

    feats = ("f_G", "f_P1", "f_P2", "f_P3", "f_P4")
    # 1 positive at `1.0` on all 5 features; 8 negatives `n0..n7`:
    #   - `f_G` rejects `n0..n3` (`0.0`, 4 covered -> greedy trap!) while leaving `n4..n7` at `1.0`;
    #   - `f_P1..f_P4` each reject `{n0, n4}`, `{n1, n5}`, `{n2, n6}`, `{n3, n7}` (`0.0`, 2 covered each).
    # Greedy picks `f_G` first (`|cov|=4`), leaving `4` disjoint negatives `{n4, n5, n6, n7}` with only `3` clause slots left!
    # Exact MRV branch-and-bound finds `{f_P1, f_P2, f_P3, f_P4}` covering all `8` negatives in `4` clauses!
    pos_w = [{"f_G": 1.0, "f_P1": 1.0, "f_P2": 1.0, "f_P3": 1.0, "f_P4": 1.0}]
    neg_w = []
    for i in range(8):
        row = {"f_G": (0.0 if i < 4 else 1.0), "f_P1": 1.0, "f_P2": 1.0, "f_P3": 1.0, "f_P4": 1.0}
        row[f"f_P{(i % 4) + 1}"] = 0.0
        neg_w.append(row)

    sat_res = check_axis_aligned_all_of_guard_satisfiability(
        branch_ids=["dag_trap"],
        feature_names=feats,
        positive_witnesses_by_branch={"dag_trap": pos_w},
        effective_negatives_by_branch={"dag_trap": neg_w},
        min_clause_margin=0.035,
        max_clauses=4,
        max_search_nodes=50000,
    )
    assert sat_res["satisfiable"] is True
    assert sat_res["satisfiability_status"] == "constructive_sat"
    clauses = sat_res["constructive_guards"]["dag_trap"]["all_of"]
    assert len(clauses) == 4
    assert {c["feature_name"] for c in clauses} == {"f_P1", "f_P2", "f_P3", "f_P4"}

    ver = verify_m101_feasible_domain_guards(
        branch_guards=sat_res["constructive_guards"],
        positive_witnesses_by_branch={"dag_trap": pos_w},
        effective_negatives_by_branch={"dag_trap": neg_w},
        feature_spreads=sat_res["feature_spreads"],
        min_clause_margin=0.035,
    )
    assert ver["valid"] is True

    # Node budget truncation (`max_search_nodes=0`) -> MUST report `search_inconclusive`, NEVER `proved_unsat`!
    inc_res = check_axis_aligned_all_of_guard_satisfiability(
        branch_ids=["dag_trap"],
        feature_names=feats,
        positive_witnesses_by_branch={"dag_trap": pos_w},
        effective_negatives_by_branch={"dag_trap": neg_w},
        min_clause_margin=0.035,
        max_clauses=4,
        max_search_nodes=0,
    )
    assert inc_res["satisfiable"] is False
    assert inc_res["satisfiability_status"] == "search_inconclusive"
    assert "dag_trap" in inc_res["inconclusive_branches"]
    assert inc_res["inseparable_branches"] == {}

    # Provably impossible 5-singleton cover under `max_clauses=4` -> `proved_unsat`!
    feats5 = ("f1", "f2", "f3", "f4", "f5")
    pos5 = [{k: 1.0 for k in feats5}]
    neg5 = [{k: (0.0 if idx == j else 1.0) for idx, k in enumerate(feats5)} for j in range(5)]
    unsat_res = check_axis_aligned_all_of_guard_satisfiability(
        branch_ids=["dag_5need"],
        feature_names=feats5,
        positive_witnesses_by_branch={"dag_5need": pos5},
        effective_negatives_by_branch={"dag_5need": neg5},
        min_clause_margin=0.035,
        max_clauses=4,
        max_search_nodes=50000,
    )
    assert unsat_res["satisfiable"] is False
    assert unsat_res["satisfiability_status"] == "proved_unsat"
    assert "dag_5need" in unsat_res["inseparable_branches"]


# ============================================================================
# 6. V07 — Complete Online Policy State Persistence & `S14 -> S15/S16` Parity
# ============================================================================


def test_v07_complete_online_policy_state_persistence_and_step14_cold_resume_parity(tmp_path: Path) -> None:
    # Part A: Sealed M10.2 `conf_m102_a03` Step 14 checkpoint hydrates cleanly and reports `online_policy_state_complete == False`
    a03_dir = SEALED_M102_CONF_DIR / "continual_streams" / "conf_m102_a03" / "Hegel_SelectiveBoundedDAG_Online"
    g_a03_14 = PersistentMechanismGraph.load_checkpoint(a03_dir / "graph_ckpt_after_step_14.json")
    ps_a03_14 = _copy_prefix_probe_store(a03_dir, g_a03_14, tmp_path / "a03_s14_probes")
    hyd_a03_14 = hydrate_m101_full_prefix_state(g_a03_14, ps_a03_14, allowed_guard_features=M102_OBSERVABLE_NAMES)
    assert hyd_a03_14["online_policy_state_complete"] is False
    assert hyd_a03_14["online_policy_state"] is None

    # Part B: Continuous `S01..S16` vs Cold-Resumed `S14 -> S15..S16` with `consecutive_failed_dag_searches == 1` at `S14`!
    sp_k3 = UNIT_TEST_M102_WORLD_SPECS[1]
    s0_k3, tasks_k3, man_k3 = build_m102_world_tasks(sp_k3)
    st0_k3, pub0_k3, _ = materialize_m101_public_study_and_sha(s0_k3)
    obs0_k3 = compute_m102_blind_observables(st0_k3)
    src_code, _ = compile_m101_dag_to_instrumented_solver_code(
        ExecutableComputationDAG(
            "s0_k3",
            ["node_00", "node_01", "node_02"],
            [("__input__", "node_00"), ("__input__", "node_01"), ("__input__", "node_02"), ("node_00", "node_01"), ("node_01", "node_02")],
            "node_02",
            {"node_00": "a0", "node_01": "b0", "node_02": "c0"},
        ),
        {
            "a0": ExecutableModuleNode("node_00", "a0", build_ref_dev_node_pa_code("A0")),
            "b0": ExecutableModuleNode("node_01", "b0", build_ref_dev_node_pb_code("B0")),
            "c0": ExecutableModuleNode("node_02", "c0", REF_DEV_NODE_JOIN_READOUT_PY),
        },
    )
    g0_k3 = _fast_in_process_public_gate(task=s0_k3, candidate_code=src_code + "\n# PASS_MARKER\n", pub_sha_override=pub0_k3)

    fee_receipts: dict[str, list[dict[str, Any]]] = {}

    def record_fee(ep_sn: str, role: str) -> None:
        fee_receipts.setdefault(ep_sn, []).append({
            "prompt_tokens": 101 + len(role),
            "cached_tokens": 21,
            "completion_tokens": 7,
        })

    class _S14CooldownParityBackend:
        def make_client(self, *, role: str, world_id: str, arm: str, ep_sn: str) -> Any:
            self.current_episode = ep_sn

            class _Cli:
                def call_structured(self, *, system_prompt: str, conversation_turns: list[dict[str, Any]], output_schema: dict[str, Any], stage_subdir: str) -> dict[str, Any]:
                    record_fee(ep_sn, role)
                    if "init_decomp_" in stage_subdir:
                        return {
                            "ok": True,
                            "parsed": {
                                "action": "split_node",
                                "rationale": "split",
                                "nodes": ["node_00", "node_01"],
                                "edges": [["__input__", "node_00"], ["__input__", "node_01"], ["node_00", "node_01"]],
                                "sink_node_id": "node_01",
                                "node_modules": [
                                    {"node_id": "node_00", "code": build_ref_dev_node_pa_code("A0") + "\n# INIT_S0_OK\n"},
                                    {"node_id": "node_01", "code": REF_DEV_NODE_JOIN_READOUT_PY + "\n# INIT_S0_OK\n"},
                                ],
                            },
                        }
                    if "edit_plan_" in stage_subdir:
                        pay = json.loads(conversation_turns[0]["content"])
                        base = [d for d in pay["existing_verified_dags"] if len(d["nodes"]) == 2][0]
                        return {
                            "ok": True,
                            "parsed": {
                                "action": "reuse_subgraph",
                                "rationale": f"edit sink for {ep_sn}",
                                "base_dag_id": base["dag_id"],
                                "new_nodes": base["nodes"],
                                "new_edges": base["edges"],
                                "new_sink_node_id": "node_01",
                                "reused_node_versions": [{"node_id": "node_00", "version_id": base["node_versions"]["node_00"]}],
                                "editable_node_ids": ["node_01"],
                            },
                        }
                    return {"ok": False}

            return _Cli()

        def solve_in_sandbox(self, *, task: Any, role: str, world_id: str, arm: str, ep_sn: str, sub_tag: str) -> tuple[dict[str, str], dict[str, Any]]:
            self.current_episode = ep_sn
            record_fee(ep_sn, role)
            step_num = int(ep_sn.rsplit("_batch_", 1)[-1])
            if sub_tag.startswith("dag_edit_"):
                # On Step 14, DAG edit fails public CV (`S14_DAG_REJECT`), leaving `consecutive_failed_dag_searches == 1`!
                tag = "S14_DAG_REJECT" if step_num == 14 else f"PASS_FOR_{ep_sn}"
                return {"node_01.py": REF_DEV_NODE_JOIN_READOUT_PY + f"\n# {tag}\n"}, {"turns_used": 2}
            return {
                "batch_solver.py": f"# PASS_FOR_{ep_sn}\ndef solve_batch(study):\n    return {{'y_hat': study['test']['x'][:,0]}}\n"
            }, {"turns_used": 1}

        def induce_guards(self, **_kw: Any) -> dict[str, Any]:
            record_fee(self.current_episode, "guard_induction")
            return {"accepted": False}

    def _parity_gate(*, task: Any, candidate_code: str, expect_dag_trace: bool = False) -> dict[str, Any]:
        return _fast_in_process_public_gate(
            task=task,
            candidate_code=candidate_code,
            expect_dag_trace=expect_dag_trace,
            accept_predicate=lambda t, c, _tr: (
                ("INIT_S0_OK" in c and t.short_name == s0_k3.short_name) or (f"PASS_FOR_{t.short_name}" in c)
            ),
        )

    cont_dir = tmp_path / "v07_continuous"
    cont_sum = _run_one_m102_world_arm_stream(
        spec=sp_k3,
        arm="Hegel_SelectiveBoundedDAG_Online",
        s_task=s0_k3,
        stream_tasks=tasks_k3,
        schedule_manifest=man_k3,
        base_v7_forest=PhilosophicalForest(),
        base_v7_archive={},
        source_monolithic_code=src_code,
        source_pub_sha256=pub0_k3,
        source_obs=obs0_k3,
        source_public_gate=g0_k3,
        model="mock",
        codex_info={},
        stream_out_dir=cont_dir,
        run_id="ut_v07_parity",
        max_turns=4,
        reasoning_effort="medium",
        mock_backend=_S14CooldownParityBackend(),
        gate_fn=_parity_gate,
        grade_fn=lambda *, task, candidate_code: {"strict_pass": True, "reward": 1.0, "verifier_wall_ms": 2.0},
    )

    # Copy ONLY Step-14 checkpoint + indexed Step-14 prefix probes into `cold_dir` and resume Steps 15 & 16!
    cold_dir = tmp_path / "v07_cold_resume"
    cold_dir.mkdir(parents=True, exist_ok=True)
    ck14_cont_path = cont_dir / "graph_ckpt_after_step_14.json"
    ck14_cold_path = cold_dir / "graph_ckpt_after_step_14.json"
    ck14_cold_path.write_bytes(ck14_cont_path.read_bytes())
    g14_cold = PersistentMechanismGraph.load_checkpoint(ck14_cold_path)
    ps14_cold = _copy_prefix_probe_store(cont_dir, g14_cold, cold_dir / "probe_receipts")
    hyd14_cold = hydrate_m101_full_prefix_state(g14_cold, ps14_cold, allowed_guard_features=M102_OBSERVABLE_NAMES)
    assert hyd14_cold["online_policy_state_complete"] is True
    assert hyd14_cold["online_policy_state"]["consecutive_failed_dag_searches"] == 1

    continuous_fee_receipts = fee_receipts
    fee_receipts = {}
    resume_stream = partial(_run_one_m102_world_arm_stream,
        spec=sp_k3,
        arm="Hegel_SelectiveBoundedDAG_Online",
        s_task=s0_k3,
        stream_tasks=tasks_k3,
        schedule_manifest=man_k3,
        base_v7_forest=PhilosophicalForest(),
        base_v7_archive={},
        source_monolithic_code=src_code,
        source_pub_sha256=pub0_k3,
        source_obs=obs0_k3,
        source_public_gate=g0_k3,
        model="mock",
        codex_info={},
        stream_out_dir=cold_dir,
        run_id="ut_v07_parity",
        max_turns=4,
        reasoning_effort="medium",
        mock_backend=_S14CooldownParityBackend(),
        resume_from_checkpoint=ck14_cold_path,
        gate_fn=_parity_gate,
        grade_fn=lambda *, task, candidate_code: {"strict_pass": True, "reward": 1.0, "verifier_wall_ms": 2.0},
    )

    for foreign in ({"arm": "Eager_BoundedDAG_Online"}, {"spec": replace(sp_k3, world_id="foreign_world")}):
        with pytest.raises(ValueError, match="Checkpoint world/arm mismatch"):
            resume_stream(**foreign)
    assert fee_receipts == {}
    resumed_sum = resume_stream()
    for task in tasks_k3[14:]:
        cont_fee = aggregate_call_usages(continuous_fee_receipts[task.short_name])
        cold_fee = aggregate_call_usages(fee_receipts[task.short_name])
        continuous_episode = json.loads((cont_dir / task.task_id / "00_episode_summary.json").read_text())
        resumed_episode = json.loads((cold_dir / task.task_id / "00_episode_summary.json").read_text())
        call_count = cont_fee["call_count"]
        assert call_count == cold_fee["call_count"] == continuous_episode["episode_call_count"] == resumed_episode["episode_call_count"] > 0
        assert cont_fee["proxy_v2_u_010c_4o"] == cold_fee["proxy_v2_u_010c_4o"] > 0

    # Verify Step 15 triggered `cooldown_after_recent_failed_dag_surgery` (`invest_in_structure == False`) in BOTH,
    # Step 16 resumed `maintenance_budget_approved` (`invest_in_structure == True`) in BOTH, and candidate SHAs match 100%!
    s15_cont = json.loads((cont_dir / tasks_k3[14].task_id / "00_episode_summary.json").read_text(encoding="utf-8"))
    s15_cold = json.loads((cold_dir / tasks_k3[14].task_id / "00_episode_summary.json").read_text(encoding="utf-8"))
    s16_cont = json.loads((cont_dir / tasks_k3[15].task_id / "00_episode_summary.json").read_text(encoding="utf-8"))
    s16_cold = json.loads((cold_dir / tasks_k3[15].task_id / "00_episode_summary.json").read_text(encoding="utf-8"))

    assert s15_cont["investment_gate_decisions"][0]["reason"] == "cooldown_after_recent_failed_dag_surgery"
    assert s15_cont["investment_gate_decisions"] == s15_cold["investment_gate_decisions"]
    assert s16_cont["investment_gate_decisions"][0]["reason"] == "maintenance_budget_approved"
    assert s16_cont["investment_gate_decisions"] == s16_cold["investment_gate_decisions"]
    assert s15_cont["execution_mode"] == s15_cold["execution_mode"] == "llm_keep_monolithic"
    assert s16_cont["execution_mode"] == s16_cold["execution_mode"] == "llm_dag_reuse_subgraph"
    assert (cont_dir / tasks_k3[14].task_id / "final_candidate_batch_solver.py").read_bytes() == (
        cold_dir / tasks_k3[14].task_id / "final_candidate_batch_solver.py"
    ).read_bytes()
    assert (cont_dir / tasks_k3[15].task_id / "final_candidate_batch_solver.py").read_bytes() == (
        cold_dir / tasks_k3[15].task_id / "final_candidate_batch_solver.py"
    ).read_bytes()
    assert cont_sum["investment_gate_log"] == resumed_sum["investment_gate_log"]
    assert cont_sum["action_log"] == resumed_sum["action_log"]
    assert cont_sum["failed_search_events"] == resumed_sum["failed_search_events"]


# ============================================================================
# 7. V08 + V09 — Runtime Edge Access Tracking & Docstring/Heuristic Alignment
# ============================================================================


def test_v08_and_v09_runtime_edge_access_tracking_and_docstring_heuristic_contracts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    decomp_prompt = m102_world.DE_SCAFFOLDED_INITIAL_DECOMP_SYSTEM_PROMPT_TEMPLATE
    assert "STRICT RUNTIME EDGE ACCESS CHECK" in decomp_prompt
    assert "STRICT CAUSAL EDGE CONSUMPTION" not in decomp_prompt
    assert "0.026 < max(public_cv_y_mae, public_cv_traj_mae) <= 0.038" in m102_world.__doc__

    # V08: Compiled DAG trace tags `edge_tracking_semantics == 'runtime_edge_access_tracking'`
    trace_fp = tmp_path / "v08_trace.json"
    monkeypatch.setenv("HEGEL_M101_DAG_TRACE_PATH", str(trace_fp))
    nodes_d = {
        "v0": ExecutableModuleNode("node_00", "v0", "import numpy as np\ndef run_node(inputs):\n    return {'z': np.asarray(inputs['__input__']['xs']) * 2.0}\n"),
        "v1": ExecutableModuleNode("node_01", "v1", "import numpy as np\ndef run_node(inputs):\n    return {'l': inputs['node_00']['z'] + 1.0}\n"),
        "v2": ExecutableModuleNode("node_02", "v2", "import numpy as np\ndef run_node(inputs):\n    return {'r': inputs['node_00']['z'] * 3.0}\n"),
        "v3": ExecutableModuleNode("node_03", "v3", "import numpy as np\ndef run_node(inputs):\n    _ = inputs['node_02']['r']\n    return {'answer': float(np.sum(inputs['node_01']['l']))}\n"),
    }
    dag_d = ExecutableComputationDAG(
        "audit_dead_but_read",
        ["node_00", "node_01", "node_02", "node_03"],
        [("__input__", "node_00"), ("node_00", "node_01"), ("node_00", "node_02"), ("node_01", "node_03"), ("node_02", "node_03")],
        "node_03",
        {"node_00": "v0", "node_01": "v1", "node_02": "v2", "node_03": "v3"},
    )
    comp_src, comp_meta = compile_m101_dag_to_instrumented_solver_code(dag_d, nodes_d)
    assert comp_meta["edge_tracking_semantics"] == "runtime_edge_access_tracking"
    ns: dict[str, Any] = {}
    exec(compile(comp_src, "<v08>", "exec"), ns)
    out = ns["solve_batch"]({"xs": np.array([1.0, 2.0, 3.0])})
    assert out["answer"] == 15.0
    tr = json.loads(trace_fp.read_text(encoding="utf-8"))
    assert tr["all_declared_edges_consumed"] is True

    # Intervention on `node_02` (`* 3.0` -> `* 999.0`) leaves `answer == 15.0` unchanged, proving runtime dictionary
    # access (`all_declared_edges_consumed`) does NOT imply downstream causal contribution without intervention ablation:
    nodes_d_intervened = {
        **nodes_d,
        "v2_alt": ExecutableModuleNode("node_02", "v2_alt", "import numpy as np\ndef run_node(inputs):\n    return {'r': inputs['node_00']['z'] * 999.0}\n"),
    }
    dag_d_int = ExecutableComputationDAG(
        "audit_dead_but_read_int",
        dag_d.nodes,
        dag_d.edges,
        dag_d.sink_node_id,
        {"node_00": "v0", "node_01": "v1", "node_02": "v2_alt", "node_03": "v3"},
    )
    comp_int, _ = compile_m101_dag_to_instrumented_solver_code(dag_d_int, nodes_d_intervened)
    ns_int: dict[str, Any] = {}
    exec(compile(comp_int, "<v08_int>", "exec"), ns_int)
    assert ns_int["solve_batch"]({"xs": np.array([1.0, 2.0, 3.0])})["answer"] == 15.0

    sp_ut = UNIT_TEST_M102_WORLD_SPECS[0]
    s0_ut, _, _ = build_m102_world_tasks(sp_ut)
    gate_tr = _fast_in_process_public_gate(task=s0_ut, candidate_code=comp_src, expect_dag_trace=True)
    assert gate_tr["dag_runtime_trace"]["edge_tracking_semantics"] == "runtime_edge_access_tracking"
    comp_doc = compile_m101_dag_to_instrumented_solver_code.__doc__ or ""
    assert "runtime_edge_access_tracking" in comp_doc and "intervention" in comp_doc

    # V09: Verify `evaluate_m102_selective_investment_gate` & `inspect_monolithic_code_ast_separability` docstrings match code
    gate_doc = evaluate_m102_selective_investment_gate.__doc__ or ""
    assert "G3" in gate_doc and "0.08" in gate_doc and "total_failed_dag_searches >= 3" in gate_doc
    assert "0.06" not in gate_doc and "total_failed_dag_searches >= 2" not in gate_doc

    ast_doc = inspect_monolithic_code_ast_separability.__doc__ or ""
    assert "heuristic" in ast_doc.lower() and "false positives" in ast_doc.lower() and "false negatives" in ast_doc.lower()

    # Verify documented heuristic boundaries (dead helper false-positive vs aliased solver false-negative)
    dead_helper_code = """
def _unused():
    d = {}
    return d["aux_alpha"], d["aux_beta"]
def solve_batch(study):
    return {}
"""
    aliased_solver_code = """
from numpy.linalg import lstsq as fit
def solve_batch(study):
    c1, *_ = fit(study["panel_a"]["x"], study["panel_a"]["y"], rcond=None)
    c2, *_ = fit(study["train"]["x"], study["train"]["y"], rcond=None)
    return {}
"""
    assert inspect_monolithic_code_ast_separability(dead_helper_code)["ast_separable"] is True
    assert inspect_monolithic_code_ast_separability(aliased_solver_code)["ast_separable"] is False


# ============================================================================
# 8. V10 — Unrounded Full-Precision Bootstrap CIs & Structured `K*`
# ============================================================================


def test_v10_unrounded_full_precision_cluster_bootstrap_ci_and_structured_k_star() -> None:
    # Exact sealed confirmation cluster pass-rate differences (`H - M` pooled, `H - E` pooled, `B` `H - M`)
    hm_pooled = [-0.0625, 0.0, -0.25, 0.0, 0.0, 0.0, 0.0625, -0.0625]
    he_pooled = [-0.0625, 0.0625, -0.125, 0.0625, 0.0625, 0.375, 0.0, 0.0]
    hm_stratum_b = [0.0, 0.0, 0.0625, -0.0625]

    st_hm = paired_cluster_inference_stats(hm_pooled)
    st_he = paired_cluster_inference_stats(he_pooled)
    st_b = paired_cluster_inference_stats(hm_stratum_b)

    assert st_hm["bootstrap_95ci"] == pytest.approx([-0.109375, 0.0078125], abs=1e-12)
    assert st_he["bootstrap_95ci"] == pytest.approx([-0.0390625, 0.15625], abs=1e-12)
    assert st_b["bootstrap_95ci"] == pytest.approx([-0.046875, 0.046875], abs=1e-12)
    assert st_b["paired_t_95ci"] == pytest.approx([-0.08120176647656943, 0.08120176647656943], abs=1e-12)

    # Boundary case where old 2-decimal rounding (`round(-0.053, 2) == -0.05`) would falsely flip NI to `True`:
    boundary_vec = [-0.053, -0.053, -0.053, -0.053]
    st_bnd = paired_cluster_inference_stats(boundary_vec)
    assert st_bnd["bootstrap_95ci"][0] == pytest.approx(-0.053, abs=1e-12)
    assert (st_bnd["bootstrap_95ci"][0] >= -0.05) is False

    # Recompute `compute_m102_nested_horizons_and_k_star` from sealed M10.2 confirmation receipts & stream summaries
    sealed_receipts = json.loads((SEALED_M102_CONF_DIR / "all_provider_call_receipts.json").read_text(encoding="utf-8"))
    sealed_summary = json.loads((SEALED_M102_CONF_DIR / "m10_2_selective_bounded_dag_summary.json").read_text(encoding="utf-8"))
    curves = compute_m102_nested_horizons_and_k_star(
        world_specs=CONFIRMATION_M102_WORLD_SPECS,
        all_receipts=sealed_receipts,
        stream_summaries=sealed_summary["streams"],
        n_steps=16,
    )

    hm_curve = curves["Hegel_Selective_minus_Flat_Monolithic"]
    he_curve = curves["Hegel_Selective_minus_Eager_BoundedDAG"]

    for comp_d in (hm_curve, he_curve):
        for req_k in ("K_star", "quality_condition_met", "cost_crossover_step", "finite_window_reached", "usage_completeness"):
            assert req_k in comp_d
            for cl_row in comp_d["per_cluster_K_star"].values():
                assert req_k in cl_row

    assert hm_curve["K_star"] == "unknown_partial_usage"
    assert hm_curve["quality_condition_met"] is False
    assert hm_curve["cost_crossover_step"] is None
    assert hm_curve["finite_window_reached"] is False
    assert hm_curve["usage_completeness"] == "partial_unknown_usage"

    # Per-cluster structured `K*` checks (`b02` H-M `K*=9` exact complete; `b02` H-E `K*=5` robust to Eager post-S10 unknowns; `a03` `not_reached`)
    b02_hm = hm_curve["per_cluster_K_star"]["conf_m102_b02"]
    assert b02_hm["K_star"] == 9
    assert b02_hm["quality_condition_met"] is True
    assert b02_hm["cost_crossover_step"] == 9
    assert b02_hm["finite_window_reached"] is True
    assert b02_hm["usage_completeness"] == "complete"

    b02_he = he_curve["per_cluster_K_star"]["conf_m102_b02"]
    assert b02_he["K_star"] == 5
    assert b02_he["quality_condition_met"] is True
    assert b02_he["cost_crossover_step"] == 5
    assert b02_he["finite_window_reached"] is True
    assert b02_he["usage_completeness"] == "partial_unknown_usage"

    a03_hm = hm_curve["per_cluster_K_star"]["conf_m102_a03"]
    assert a03_hm["K_star"] == "not_reached"
    assert a03_hm["quality_condition_met"] is False
    assert a03_hm["finite_window_reached"] is False


def test_v01_four_probe_pause_resume_and_config_bound_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = UNIT_TEST_M102_WORLD_SPECS[1]
    source, tasks, schedule = build_m102_world_tasks(spec)
    source_study, source_sha, _ = materialize_m101_public_study_and_sha(source)
    _, input_sha, _ = materialize_m101_public_study_and_sha(tasks[0])

    code = "def solve_batch(study):\n    return {}\n"
    evaluated_tolerances = []

    def configured_gate(*, task: Any, candidate_code: str, expect_dag_trace: bool, y_mae_tol: float = 0.038) -> dict[str, Any]:
        evaluated_tolerances.append(y_mae_tol)
        return {
            "accepted": 0.03 <= y_mae_tol,
            "schema_valid": True,
            "public_input_sha256": input_sha,
            "wall_ms": 12,
        }

    budget = PreLLMPublicCVBudget()
    probe = partial(budget.evaluate_or_reuse, task=tasks[0], candidate_code=code, public_input_sha256=input_sha, expect_dag_trace=False)
    assert probe(gate_fn=partial(configured_gate, y_mae_tol=0.04))["gate"]["accepted"]
    strict = probe(gate_fn=partial(configured_gate, y_mae_tol=0.02))
    assert not strict["reused_cached_receipt"] and not strict["gate"]["accepted"]
    assert probe(gate_fn=configured_gate, gate_options={"y_mae_tol": 0.02})["reused_cached_receipt"]
    assert evaluated_tolerances == [0.04, 0.02]
    with pytest.raises(ValueError, match="mismatched public_input_sha256"):
        probe(gate_fn=configured_gate, public_input_sha256="different-input")
    verified = probe(gate_fn=configured_gate)
    assert not verified["reused_cached_receipt"]
    assert verified["public_input_sha256"] == input_sha
    assert probe(gate_fn=configured_gate, public_input_sha256="different-input")["skipped_budget_exhausted"]

    public_cvs = []
    calls = []
    pause = True

    def rejecting_gate(*, task: Any, candidate_code: str, expect_dag_trace: bool) -> dict[str, Any]:
        public_cvs.append(candidate_code)
        return {
            "accepted": False,
            "schema_valid": True,
            "execution_status": "completed",
            "failure_kind": "scientific_or_numerical",
            "public_input_sha256": input_sha,
            "wall_ms": 5,
        }

    class MockBackend:
        def solve_in_sandbox(self, **kw: Any) -> tuple[dict[str, str], dict[str, Any]]:
            calls.append(kw["ep_sn"])
            if pause:
                raise m6f.InfraExecutionPausedError("router selection failed", dispatch_outcome="pre_dispatch_failure")
            return {}, {"turns_used": 1}

    # Drive a full budget of four distinct candidates through the normal Mono pre-probe loop.
    ranked = [{"id": f"mono_r{i:02d}", "code": f"{code}# candidate {i}", "guard": {}} for i in range(4)]
    monkeypatch.setattr(m102_runner, "select_feasible_candidates_ranked_by_public_evidence", lambda *a, **kw: ranked)
    stream = partial(
        _run_one_m102_world_arm_stream, spec=spec, arm=M102_ARMS[0], s_task=source,
        stream_tasks=tasks[:1], schedule_manifest=schedule[:1],
        base_v7_forest=PhilosophicalForest(), base_v7_archive={},
        source_monolithic_code=code, source_pub_sha256=source_sha,
        source_obs=compute_m102_blind_observables(source_study),
        source_public_gate={"accepted": True, "public_input_sha256": source_sha},
        model="mock", codex_info={}, stream_out_dir=tmp_path, run_id="budget_resume",
        max_turns=4, reasoning_effort="medium", mock_backend=MockBackend(),
        gate_fn=rejecting_gate, grade_fn=lambda **kw: {"strict_pass": False},
    )
    with pytest.raises(m6f.InfraExecutionPausedError):
        stream()
    state = json.loads((tmp_path / "infra_pause_state.json").read_text())["pre_llm_budget"]
    assert state["used"] == state["pre_llm_new_cv_executions"] == len(state["cache"]) == 4
    assert state["pre_llm_wall_ms"] == 20
    pause = False
    stream(resume_from_checkpoint=tmp_path / "graph_ckpt_after_step_00.json")
    episode = json.loads((tmp_path / tasks[0].task_id / "00_episode_summary.json").read_text())
    assert len(calls) == 2
    assert len(public_cvs) == episode["pre_llm_new_cv_executions"] == 4
    assert episode["pre_llm_probe_wall_ms"] == 20
    assert episode["pre_llm_cache_hits"] == 4


def test_v02_post_dispatch_indicators_override_router_error_and_real_bin_is_redacted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    router_error = "[codex-router][ERROR] Routed account selection failed (fail-closed): no account"
    baseline = dict(ok=False, returncode=2, timed_out=False, usage_known=False, response_sha256=None, stderr=router_error)
    assert m6f.classify_provider_dispatch_outcome(**baseline) == "pre_dispatch_failure"
    for signal in (
        {"stderr": router_error + "\n[codex-router] after dispatch: failed"},
        {"stderr": router_error + "\n[dispatch] provider invocation"},
        {"stderr": router_error + "\n[provider] dispatch_outcome=post_dispatch_unknown"},
        {"stderr": router_error + "\n[codex-router] routed to alias"},
        {"stderr": "[codex-router][ERROR] generic failure"},
        {"stdout": '{"type":"turn.started"}'},
        {"timed_out": True},
        {"usage_known": True},
        {"response_sha256": "actual-response-hash"},
    ):
        assert m6f.classify_provider_dispatch_outcome(**{**baseline, **signal}) == "post_dispatch_unknown"

    shim = tmp_path / "shim"
    secret = "sk-synthetic-not-for-provenance-3799"
    shim.write_text(f'#!/bin/sh\nexport CODEX_REAL_BIN="{secret}"\n')
    monkeypatch.delenv("CODEX_REAL_BIN", raising=False)
    for config in (None, f"token={secret}", f"/missing/{secret}"):
        if config is not None:
            monkeypatch.setenv("CODEX_REAL_BIN", config)
        redacted = _collect_external_router_provenance({"executable": str(shim)})
        assert redacted["real_binary_configured"] is True
        assert redacted["real_binary_basename"] is None
        assert redacted["real_binary_sha256"] is None
        assert secret not in json.dumps(redacted)
    real_bin = tmp_path / secret / "codex-real"
    real_bin.parent.mkdir()
    real_bin.write_bytes(b"frozen binary fixture")
    monkeypatch.setenv("CODEX_REAL_BIN", str(real_bin))
    provenance = _collect_external_router_provenance({"executable": str(shim)})
    assert provenance["real_binary_basename"] == "codex-real"
    assert provenance["real_binary_sha256"] == hashlib.sha256(real_bin.read_bytes()).hexdigest()
    assert secret not in json.dumps(provenance)


@pytest.mark.parametrize("rc,stderr", [
    (125, ""),
    (126, ""),
    (127, ""),
    (1, "Error response from daemon: container is not running"),
    (1, "candidate raised IndexError"),
])
def test_v02_docker_launcher_and_candidate_errors_are_distinct(
    rc: int, stderr: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _, _ = build_m102_world_tasks(UNIT_TEST_M102_WORLD_SPECS[0])
    data = m101_world.materialize_m101_public_batch(source)
    exact_sha = hashlib.sha256(data).hexdigest()
    staged = {}

    def docker_cp(argv: list[str], **kw: Any) -> None:
        staged[argv[-1]] = Path(argv[-2]).read_bytes()

    def docker_exec(_cid: str, cmd: str, **kw: Any) -> dict[str, Any]:
        if cmd.startswith("mkdir") or cmd.endswith("/tmp/setup.py"):
            return {"exit_code": 0}
        return {"exit_code": rc, "stderr": stderr, "stdout": "public_input_sha256:" + exact_sha + "\n"}

    monkeypatch.setattr(m6f, "start_detached_container", lambda *a, **kw: "mock-container")
    monkeypatch.setattr(m6f, "stop_container_safely", lambda *a: None)
    monkeypatch.setattr(m6f, "exec_container_bash", docker_exec)
    monkeypatch.setattr(m101_world.subprocess, "run", docker_cp)
    result = m101_world.execute_m101_public_gate_in_container(
        task=source, candidate_code="broken candidate", public_batch_bytes=data,
    )
    assert staged["mock-container:/holdout_task/public_batch.pkl"] == data
    if stderr == "candidate raised IndexError":
        assert m6f.classify_gate_or_runtime_outcome(result) == "scientific_rejection"
        assert result["public_input_sha256"] == exact_sha
    else:
        assert m6f.classify_gate_or_runtime_outcome(result) == "container_runtime_error"

    def launch_failure(*a: Any, **kw: Any) -> str:
        raise subprocess.CalledProcessError(125, ["docker", "run"], stderr="Cannot connect to the Docker daemon")

    monkeypatch.setattr(m6f, "start_detached_container", launch_failure)
    launch_result = m101_world.execute_m101_public_gate_in_container(task=source, candidate_code="pass")
    assert m6f.classify_gate_or_runtime_outcome(launch_result) == "container_runtime_error"


def test_v02_campaign_cli_resume_flushes_attempts_and_reuses_stage_s(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = UNIT_TEST_M102_WORLD_SPECS[0]
    arm = M102_ARMS[0]
    out_dir = tmp_path / "campaign"
    bundle = tmp_path / "bundle"
    bundle.write_bytes(b"mock")
    source_invocations = []
    stream_invocations = []

    def stage_s(**kw: Any) -> dict[str, Any]:
        source_invocations.append(kw["run_id"])
        folder = out_dir / "stage_S_shared_sources" / spec.world_id
        folder.mkdir(parents=True)
        (folder / "00_stage_S_summary.json").write_text("{}")
        return {"source_monolithic_code": "", "source_pub_sha256": "", "source_obs": {}, "source_public_gate": {}}

    def interrupted_stream(**kw: Any) -> dict[str, Any]:
        stream_invocations.append((kw["run_id"], kw["resume_from_checkpoint"]))
        folder = kw["stream_out_dir"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "graph_ckpt_after_step_00.json").write_text("{}")
        cli = SimpleNamespace(_hegel_call_meta={
            "world_id": spec.world_id, "cluster_id": spec.cluster_id, "arm": arm, "episode_short_name": "S01",
            "role": "stream_solve",
        })
        return m6f.FrontierCodexClient.call_structured(cli, stage_subdir="mock_call")

    def mock_provider(_client: Any, **kw: Any) -> dict[str, Any]:
        raise m6f.InfraExecutionPausedError("router fake failure", dispatch_outcome="pre_dispatch_failure", call_result={
            "ok": False, "dispatch_outcome": "pre_dispatch_failure", "call_uuid": f"attempt-{len(stream_invocations)}",
            "attempts_ledger_filename": "mock.json", "prompt_tokens": 100, "completion_tokens": 4,
        })

    monkeypatch.setattr(m102_runner, "DEV_M102_WORLD_SPECS", (spec,))
    monkeypatch.setattr(m102_runner, "M102_ARMS", (arm,))
    monkeypatch.setattr(m102_runner, "_git_and_source_tree_state", lambda: ("fake_commit", False, "frozen"))
    monkeypatch.setattr(m102_runner, "ensure_clean_scipy_sandbox_image", lambda: None)
    monkeypatch.setattr(m102_runner.m64, "ensure_runtime_qualification_context", lambda **kw: None)
    monkeypatch.setattr(m102_runner, "_docker_image_digest", lambda *a: "mock_image")
    monkeypatch.setattr(m102_runner.m7a, "load_autogenous_forest_bundle", lambda *a: ({}, {}, None, None))
    monkeypatch.setattr(m6f, "discover_chatgpt_subscription_codex_cli", lambda: {"available": True, "auth_mode": "chatgpt"})
    monkeypatch.setattr(m6f.FrontierCodexClient, "call_structured", mock_provider)
    monkeypatch.setattr(m102_runner, "_run_stage_s_shared_source", stage_s)
    monkeypatch.setattr(m102_runner, "_load_stage_s_shared_source", lambda *a: {
        "source_monolithic_code": "", "source_pub_sha256": "", "source_obs": {}, "source_public_gate": {},
    })
    monkeypatch.setattr(m102_runner, "_run_one_m102_world_arm_stream", interrupted_stream)

    args = ["runner", "--out-dir", str(out_dir), "--v7-bundle", str(bundle)]
    checkpoint = out_dir / "continual_streams" / spec.world_id / arm / "graph_ckpt_after_step_00.json"
    receipt_path = out_dir / "all_provider_call_receipts.json"
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(m6f.InfraExecutionPausedError):
        m102_runner.main()
    receipts = json.loads(receipt_path.read_text())
    assert [r["call_uuid"] for r in receipts] == ["attempt-1"]

    monkeypatch.setattr(sys, "argv", [*args, "--resume-from-checkpoint", str(checkpoint)])
    with pytest.raises(m6f.InfraExecutionPausedError):
        m102_runner.main()
    assert [r["call_uuid"] for r in json.loads(receipt_path.read_text())] == ["attempt-1", "attempt-2"]
    assert stream_invocations == [(source_invocations[0], None), (source_invocations[0], checkpoint)]
    assert len(source_invocations) == 1


@pytest.mark.parametrize("known_usage", [True, False], ids=["known-usage", "unknown-usage-legacy"])
def test_r2_v02_a_quota_failure_preserves_aggregate_usage_and_pauses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, known_usage: bool,
) -> None:
    spec = UNIT_TEST_M102_WORLD_SPECS[0]
    arm = M102_ARMS[0]
    source, tasks, schedule = build_m102_world_tasks(spec)
    source_study, source_sha, _ = materialize_m101_public_study_and_sha(source)
    source_code = "def solve_batch(study):\n    return {}\n"
    out_dir = tmp_path / "campaign"
    bundle = tmp_path / "bundle"
    bundle.write_bytes(b"mock")
    stage = tmp_path / "cli_stage"
    cli_bin = tmp_path / "fake_quota_cli"
    stderr = "provider quota exceeded after prior turn\n" + "trace " * 100 + "END\n"
    usage_event = {
        "type": "turn.completed",
        "usage": {"input_tokens": 100, "cached_input_tokens": 0, "output_tokens": 4},
    }
    stdout = json.dumps(usage_event) + "\n" if known_usage else ""
    cli_bin.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stdin.read()\n"
        f"sys.stdout.write({stdout!r})\nsys.stderr.write({stderr!r})\nsys.exit(2)\n",
        encoding="utf-8",
    )
    cli_bin.chmod(cli_bin.stat().st_mode | stat.S_IEXEC)

    def fake_frontier_episode(*args: Any, **kwargs: Any) -> dict[str, Any]:
        client = m6f.FrontierCodexClient(
            codex_info=kwargs["codex_info"], model=kwargs["model"],
            pause_on_infra_failure=kwargs["pause_on_infra_failure"],
        )
        return client.call_structured(
            system_prompt="offline", conversation_turns=[], output_schema={"type": "object"},
            stage_subdir="quota",
        )

    # The campaign, stream, client, raw mirror, and receipt hook are all production code.
    monkeypatch.setattr(m102_runner, "DEV_M102_WORLD_SPECS", (spec,))
    monkeypatch.setattr(m102_runner, "M102_ARMS", (arm,))
    monkeypatch.setattr(m102_runner, "build_m102_world_tasks", lambda *_: (source, tasks[:2], schedule[:2]))
    monkeypatch.setattr(m102_runner, "_git_and_source_tree_state", lambda: ("fake_commit", False, "frozen"))
    monkeypatch.setattr(m102_runner, "ensure_clean_scipy_sandbox_image", lambda: None)
    monkeypatch.setattr(m102_runner.m64, "ensure_runtime_qualification_context", lambda **kw: None)
    monkeypatch.setattr(m102_runner, "_docker_image_digest", lambda *_: "mock_image")
    monkeypatch.setattr(m102_runner.m7a, "load_autogenous_forest_bundle", lambda *_: (PhilosophicalForest(), {}, None, None))
    monkeypatch.setattr(m102_runner, "_run_stage_s_shared_source", lambda **kw: {
        "source_monolithic_code": source_code,
        "source_pub_sha256": source_sha,
        "source_obs": compute_m102_blind_observables(source_study),
        "source_public_gate": {"accepted": True, "public_input_sha256": source_sha},
    })
    monkeypatch.setattr(m6f, "discover_chatgpt_subscription_codex_cli", lambda: {
        "available": True, "auth_mode": "chatgpt", "executable": str(cli_bin),
        "is_windows_exe_under_wsl": False, "stage_root_wsl": stage, "stage_root_cli_str": str(stage),
    })
    monkeypatch.setattr(m6f, "run_frontier_episode", fake_frontier_episode)
    monkeypatch.setattr(m102_runner, "_run_one_m102_world_arm_stream", partial(
        _run_one_m102_world_arm_stream,
        pause_on_infra_failure=known_usage, gate_fn=_fast_in_process_public_gate,
        grade_fn=lambda **_: pytest.fail("A paused episode must not reach grading"),
    ))
    monkeypatch.setattr(sys, "argv", ["runner", "--out-dir", str(out_dir), "--v7-bundle", str(bundle)])
    expected_error = m6f.InfraExecutionPausedError if known_usage else m6f.SubscriptionQuotaPausedError
    with pytest.raises(expected_error) as exc:
        m102_runner.main()
    assert type(exc.value) is expected_error
    result = exc.value.call_result

    mirrors = list((out_dir / "provider_raw_attempts_mirror").glob("*.json"))
    receipts = json.loads((out_dir / "all_provider_call_receipts.json").read_text())
    assert len(mirrors) == len(receipts) == 1
    mirror = json.loads(mirrors[0].read_text())
    receipt = receipts[0]
    assert Path(result["mirrored_raw_path"]) == mirrors[0]
    assert receipt["mirrored_raw_filename"] == mirrors[0].name
    assert receipt["call_uuid"] == mirror["call_uuid"] == result["call_uuid"]
    assert receipt["attempt_count"] == mirror["attempt_count"] == result["attempt_count"] == 1
    assert receipt["proxy_v2_u_010c_4o"] == result["proxy_v2_u_010c_4o"] == (116 if known_usage else 0)
    assert mirror["cumulative_usage"] == result["cumulative_usage"]
    assert receipt["usage_unknown_attempt_count"] == mirror["usage_unknown_attempt_count"] == int(not known_usage)
    assert receipt["stderr"] == mirror["stderr"] == result["stderr"] == stderr
    assert receipt["dispatch_outcome"] == mirror["dispatch_outcome"] == "post_dispatch_unknown"

    stream_dir = out_dir / "continual_streams" / spec.world_id / arm
    pause = json.loads((stream_dir / "infra_pause_state.json").read_text())
    assert pause["paused_at_step"] == 1 and pause["completed_prefix_step"] == 0
    assert pause["stderr"] == stderr
    assert pause["dispatch_outcome"] == result["dispatch_outcome"]
    assert not (stream_dir / "graph_ckpt_after_step_01.json").exists()
    assert not (stream_dir / tasks[1].task_id).exists()
    checkpoint = PersistentMechanismGraph.load_checkpoint(stream_dir / "graph_ckpt_after_step_00.json")
    prefix = hydrate_m101_full_prefix_state(checkpoint, ProbeReceiptStore(stream_dir / "probe_receipts", graph=checkpoint))
    assert prefix["online_policy_state"]["episode_results"] == []
    assert prefix["online_policy_state"]["mono_neg_obs"] == prefix["dag_neg_obs"] == {}
    assert prefix["online_policy_state"]["failed_search_events"] == []
    assert prefix["online_policy_state"]["consecutive_failed_dag_searches"] == 0


@pytest.mark.parametrize(
    "sub_tag,arm,mode",
    [
        ("mono_solve", M102_ARMS[0], "llm_monolithic_solve"),
        ("mono_fallback_solve", M102_ARMS[1], "llm_keep_monolithic"),
        ("dag_edit_reuse_subgraph", M102_ARMS[1], "llm_dag_reuse_subgraph"),
    ],
    ids=["mono", "mono-fallback", "dag-edit"],
)
def test_r2_v02_b_guard_pause_reuses_accepted_solve_and_public_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sub_tag: str, arm: str, mode: str,
) -> None:
    spec = UNIT_TEST_M102_WORLD_SPECS[1]
    source, tasks, schedule = build_m102_world_tasks(spec)
    source_study, source_sha, _ = materialize_m101_public_study_and_sha(source)
    source_code = "def solve_batch(study):\n    return {}\n"
    sink_code = REF_DEV_NODE_JOIN_READOUT_PY
    edges = [["__input__", "node_00"], ["__input__", "node_01"], ["node_00", "node_01"]]
    history: list[str] = []
    graded_shas: list[str] = []
    guard_inputs: list[dict[str, Any]] = []
    completed_calls: list[dict[str, Any]] = []
    guard_fails = True

    def record_call(role: str, operation: str) -> None:
        history.append(operation)
        completed_calls.append({
            "call_uuid": f"completed-{operation}", "dispatch_outcome": "completed",
            "world_id": spec.world_id, "arm": arm, "episode_short_name": tasks[0].short_name, "call_role": role,
        })

    class Backend:
        def make_client(self, *, role: str, **kwargs: Any) -> Any:
            def plan(*, stage_subdir: str, conversation_turns: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
                if "init_decomp_" in stage_subdir:
                    record_call(role, "initial_plan")
                    if sub_tag == "mono_fallback_solve":
                        return {"ok": True, "parsed": {"action": "keep_monolithic"}}
                    return {"ok": True, "parsed": {
                        "action": "split_node", "rationale": "fixture",
                        "nodes": ["node_00", "node_01"], "edges": edges, "sink_node_id": "node_01",
                        "node_modules": [
                            {"node_id": "node_00", "code": build_ref_dev_node_pa_code("A0")},
                            {"node_id": "node_01", "code": sink_code},
                        ],
                    }}
                assert "edit_plan_" in stage_subdir
                record_call(role, "edit_plan")
                payload = json.loads(conversation_turns[0]["content"])
                base = next(d for d in payload["existing_verified_dags"] if len(d["nodes"]) == 2)
                return {"ok": True, "parsed": {
                    "action": "reuse_subgraph", "base_dag_id": base["dag_id"], "rationale": "fixture",
                    "new_nodes": base["nodes"], "new_edges": base["edges"], "new_sink_node_id": "node_01",
                    "reused_node_versions": [{"node_id": "node_00", "version_id": base["node_versions"]["node_00"]}],
                    "editable_node_ids": ["node_01"],
                }}

            return SimpleNamespace(call_structured=plan)

        def solve_in_sandbox(self, *, role: str, sub_tag: str, **kw: Any) -> tuple[dict[str, str], dict[str, Any]]:
            record_call(role, sub_tag)
            files = (
                {"node_01.py": sink_code + "\n# ACCEPTED_SOLVE\n"}
                if sub_tag.startswith("dag_edit_")
                else {"batch_solver.py": source_code + "\n# ACCEPTED_SOLVE\n"}
            )
            return files, {"turns_used": 1}

        def induce_guards(self, **kw: Any) -> dict[str, Any]:
            history.append("guard_induction")
            guard_inputs.append(deepcopy(kw))
            if guard_fails:
                raise m6f.InfraExecutionPausedError("fixture guard provider outage")
            return {"accepted": True, "new_branch_guard": {}, "existing_branch_guards": {}}

    def public_gate(*, task: Any, candidate_code: str, expect_dag_trace: bool = False) -> dict[str, Any]:
        history.append("public_gate")
        return _fast_in_process_public_gate(
            task=task, candidate_code=candidate_code, expect_dag_trace=expect_dag_trace,
            accept_predicate=lambda t, code, trace: t.task_id == source.task_id or "ACCEPTED_SOLVE" in code,
        )

    def grade(*, candidate_code: str, **kw: Any) -> dict[str, Any]:
        graded_shas.append(hashlib.sha256(candidate_code.encode("utf-8")).hexdigest())
        return {"strict_pass": True}

    monkeypatch.setattr(m102_runner, "_ALL_RECEIPTS_REF", completed_calls)
    monkeypatch.setattr(m102_runner, "check_axis_aligned_all_of_guard_satisfiability", lambda **_: {
        "has_distinguishing_negatives": True, "satisfiable": True,
    })
    stream = partial(
        _run_one_m102_world_arm_stream,
        spec=spec, arm=arm, s_task=source, stream_tasks=tasks[:1], schedule_manifest=schedule[:1],
        base_v7_forest=PhilosophicalForest(), base_v7_archive={},
        source_monolithic_code=source_code, source_pub_sha256=source_sha,
        source_obs=compute_m102_blind_observables(source_study),
        source_public_gate={"accepted": True, "public_input_sha256": source_sha},
        model="mock", codex_info={}, stream_out_dir=tmp_path, run_id="guard_resume",
        max_turns=4, reasoning_effort="medium", mock_backend=Backend(), gate_fn=public_gate, grade_fn=grade,
    )
    with pytest.raises(m6f.InfraExecutionPausedError, match="fixture guard provider outage"):
        stream()
    assert history.count(sub_tag) == 1 and history[-1] == "guard_induction"
    assert graded_shas == []
    pause_path = tmp_path / "infra_pause_state.json"
    original_pause = pause_path.read_bytes()
    pause = json.loads(original_pause)
    pending = pause["completed_solve"]
    assert pause["completed_prefix_step"] == 0
    assert pause["execution_mode"] == "infra_interrupted_pending_guard"
    assert pending["pending_stage"] == "guard_induction"
    assert pending["completed_call_uuids"] == sorted(row["call_uuid"] for row in completed_calls)
    raw_probe = ProbeReceiptStore(tmp_path / "probe_receipts").load_probe_receipt(pending["probe_id"])
    assert raw_probe["receipt"]["candidate_raw_sha256"] == pending["candidate_sha256"]
    assert not (tmp_path / "graph_ckpt_after_step_01.json").exists()
    prefix_path = tmp_path / "graph_ckpt_after_step_00.json"
    prefix_graph = PersistentMechanismGraph.load_checkpoint(prefix_path)
    prefix = hydrate_m101_full_prefix_state(prefix_graph, ProbeReceiptStore(tmp_path / "probe_receipts", graph=prefix_graph))
    assert prefix["online_policy_state"]["completed_step"] == 0
    assert len(prefix["dag_library"]) == len(prefix["online_policy_state"]["mono_rows"]) == 1

    resume = partial(stream, resume_from_checkpoint=prefix_path)
    before_resume = len(history)
    pending["public_input_sha256"] = "wrong-public-input"
    pause_path.write_text(json.dumps(pause))
    with pytest.raises(ValueError, match="Completed solve does not match"):
        resume()
    assert len(history) == before_resume
    pause_path.write_bytes(original_pause)

    with pytest.raises(m6f.InfraExecutionPausedError, match="fixture guard provider outage"):
        resume()
    assert json.loads(pause_path.read_text())["completed_solve"] == json.loads(original_pause)["completed_solve"]
    assert not (tmp_path / "graph_ckpt_after_step_01.json").exists()
    guard_fails = False
    summary = resume()
    assert history.count(sub_tag) == 1
    assert history[before_resume:] == ["guard_induction", "guard_induction"]
    assert guard_inputs[0] == guard_inputs[1] == guard_inputs[2]
    assert graded_shas == [pending["candidate_sha256"]]
    assert summary["episode_count"] == summary["strict_passes"] == 1
    episode = json.loads((tmp_path / tasks[0].task_id / "00_episode_summary.json").read_text())
    assert episode["public_gate_probe_id"] == pending["probe_id"]
    assert episode["public_gate_probe_sha256"] == pending["probe_sha256"]
    assert episode["public_gate_accepted"] and episode["guard_induction_accepted"]
    assert episode["execution_mode"] == mode and episode["turns_used"] == 1
    assert not pause_path.exists()
    assert not (tmp_path / "guard_pending_step_01.json").exists()
    assert (tmp_path / "graph_ckpt_after_step_01.json").is_file()


def test_v04_rejects_zero_dimensional_splice_and_accepts_matching_foreign_local_id() -> None:
    producer = "import numpy as np\ndef run_node(inputs):\n    return {'out': np.array([inputs['__input__']['x']])}\n"
    array_producer = "def run_node(inputs):\n    x = inputs['__input__']['x']\n    return {'out': [1.0, 2.0]}\n"
    sink = "def run_node(inputs):\n    prev = inputs['node_00']\n    x = prev['out']\n    return {'y_hat': x[:], 'state_pred': x, 'diagnostics_vec': x}\n"
    nodes = {
        "original": ExecutableModuleNode("node_00", "original", array_producer),
        "from_other_id": ExecutableModuleNode("node_09", "from_other_id", array_producer.replace("[1.0, 2.0]", "[3.0, 4.0]")),
        "wrong_keys": ExecutableModuleNode("node_08", "wrong_keys", array_producer.replace("'out'", "'other'")),
        "wrong_inputs": ExecutableModuleNode("node_07", "wrong_inputs", array_producer.replace("'__input__'", "'node_09'")),
        "scalar": ExecutableModuleNode("node_00", "scalar", producer.replace("[inputs['__input__']['x']]", "float(inputs['__input__']['x'])")),
        "sink": ExecutableModuleNode("node_01", "sink", sink),
    }
    assert nodes["scalar"].interface_contract["returned_output_shapes"] == {"out": []}
    assert nodes["sink"].interface_contract["predecessor_subkey_min_ndim"] == {"node_00": {"out": 1}}
    incompatible = check_m101_node_version_interface_compatible(
        nodes["sink"], target_node_id="node_01", incoming_sources=["node_00"], is_multi_node_dag=True,
        is_sink=True, upstream_contracts={"node_00": nodes["scalar"].interface_contract},
    )
    assert not incompatible["compatible"]
    assert "predecessor_node_00_output_ndim:out:0<1" in incompatible["reasons"]

    ellipsis_sink = ExecutableModuleNode("node_01", "ellipsis", sink.replace("x[:]", "x[...]"))
    literal_scalar = ExecutableModuleNode(
        "node_00", "literal_scalar", "def run_node(inputs):\n    return {'out': -1.0}\n",
    )
    for upstream, compatible in ((literal_scalar, False), (nodes["scalar"], True)):
        check = check_m101_node_version_interface_compatible(
            ellipsis_sink, target_node_id="node_01", incoming_sources=["node_00"], is_multi_node_dag=True,
            is_sink=True, upstream_contracts={"node_00": upstream.interface_contract},
        )
        assert check["compatible"] == compatible

    dag = ExecutableComputationDAG(
        "template", ["node_00", "node_01"], [("__input__", "node_00"), ("node_00", "node_01")],
        "node_01", {"node_00": "original", "node_01": "sink"},
    )
    candidates = _rank_compositional_node_version_combinations_m102(
        template_dag=dag, node_library=nodes, node_pos_obs={}, obs_now={},
        already_tried_fingerprints={dag.topology_fingerprint()},
    )
    assert [candidate.node_versions["node_00"] for candidate in candidates] == ["from_other_id"]
    compiled, _ = compile_m101_dag_to_instrumented_solver_code(candidates[0], nodes)
    scope = {}
    exec(compiled, scope)
    assert scope["solve_batch"]({"x": 1.0})["y_hat"] == [3.0, 4.0]


def test_v11_report_uses_sealed_confirmation_for_verdicts_scores_and_campaign_faults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_raw = report_generator.CONF_JSON.read_bytes()
    j01_path = report_generator.M1021_DIR / "01_v01_fifth_probe_budget_errata.json"
    j01 = json.loads(j01_path.read_text())
    conf = json.loads(original_raw)
    report_generator._validate_confirmation_summary(conf, original_raw, j01)
    with pytest.raises(ValueError, match="SHA-256"):
        report_generator._validate_confirmation_summary(conf, original_raw + b" ", j01)
    conf["arm_outcome_totals"][M102_ARMS[0]]["strict_passes"] = 1
    with pytest.raises(ValueError, match="In-memory confirmation summary"):
        report_generator._validate_confirmation_summary(conf, original_raw, j01)

    # Sign a temporary confirmation fixture with a different primary verdict.
    conf = json.loads(original_raw)
    hm_h16 = conf["nested_horizon_curves_and_K_star"]["Hegel_Selective_minus_Flat_Monolithic"]["nested_checkpoints"]["H_16"]
    hm_h16["verdicts"]["finite_observed_break_even_reached"] = True
    raw = json.dumps(conf).encode()
    conf_path = tmp_path / "conf.json"
    conf_path.write_bytes(raw)
    j01["referenced_original_artifacts"]["confirmation_summary_sha256"] = hashlib.sha256(raw).hexdigest()
    for src in report_generator.M1021_DIR.glob("*.json"):
        (tmp_path / src.name).write_bytes(src.read_bytes())
    (tmp_path / j01_path.name).write_text(json.dumps(j01))
    (tmp_path / "SHA256SUMS.txt").write_text("".join(
        f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n"
        for f in sorted(tmp_path.glob("0*.json"))
    ))
    monkeypatch.setattr(report_generator, "CONF_JSON", conf_path)
    monkeypatch.setattr(report_generator, "M1021_DIR", tmp_path)
    for output in ("OUT_58_EN", "OUT_58_ZH", "OUT_58B_EN", "OUT_58B_ZH"):
        monkeypatch.setattr(report_generator, output, tmp_path / f"{output}.md")
    report_generator.main()
    for p in (report_generator.OUT_58_EN, report_generator.OUT_58_ZH):
        rendered = p.read_text()
        assert "finite_observed_break_even_reached = True" in rendered
        assert rendered.count("125/128") >= 2
        assert "| `H = 12` | `YES` | `NO (Eager b02 S10/S11)` |" in rendered
    assert "Pair Pre-Fault Clean? | Campaign Pre-Fault Clean?" in report_generator.OUT_58_EN.read_text()
    assert "CntMax/ActMax (Tot+ExtraHealth)" in report_generator.OUT_58_EN.read_text()
    assert "调前探针计数峰值/实际峰值" in report_generator.OUT_58_ZH.read_text()
    for report in (report_generator.OUT_58_EN, report_generator.OUT_58_ZH):
        confirmation_table = report.read_text().split("## 2.", 1)[1].split("## 3.", 1)[0]
        assert "| 4/4 (346) |" in confirmation_table
        assert "| 4/5 (367+68) |" in confirmation_table
        assert "| 4/5 (366+54) |" in confirmation_table
    hub = (REPO_ROOT / "docs/hegel_machine_reuse_hub_20261006.md").read_text()
    assert "历史组合探针中 `95/142` 属于接口/不变量拒绝" in hub
    assert "在 CV 前拒绝 `a03/S5` 的两个精确 SHA 无效组合 `dag_05_r00` 和 `dag_05_r02`" in hub
    assert "保留合法 `K=1` 和 `18/18` 个历史有效组合" in hub
    assert "`_TrackedPayloadDict` runtime edge access tracking" in m102_runner.__doc__

    row_renderer = report_generator._arm_row_md

    def mutate_row(summary: dict[str, Any], arm: str, *args: Any, **kwargs: Any) -> str:
        if summary.get("split") == "confirmation":
            summary["arm_outcome_totals"][M102_ARMS[0]]["strict_passes"] = 1
        return row_renderer(summary, arm, *args, **kwargs)

    prior_report = report_generator.OUT_58_EN.read_bytes()
    monkeypatch.setattr(report_generator, "_arm_row_md", mutate_row)
    with pytest.raises(ValueError, match="In-memory confirmation summary"):
        report_generator.main()
    assert report_generator.OUT_58_EN.read_bytes() == prior_report


def test_v12_sealed_nulls_and_concrete_public_rejection_diagnostics() -> None:
    evidence = json.loads((report_generator.M1021_DIR / "03_v03_v04_v06_v10_v12_reconciled_ledgers_and_stats.json").read_text())
    v12 = evidence["v12_u09_residual_and_diagnostic_disclosure"]
    assert all(row["errors_as_sealed"] is None and row["raw_stdout_as_sealed"] is None
               for row in v12["missing_diagnostic_detail_in_sealed_m10_1_1_json"])
    alpha, beta = v12["rejection_diagnostics"]
    assert alpha["short_label"] == "alpha_m100_c03/S4"
    assert "_verified_upstream" in alpha["standalone_wrapper_replay_error"]
    assert alpha["validator_report"]["schema_valid"]
    assert "RATE_ERROR:rate_mae_exceeded:0.077360" in alpha["sealed_pre_llm_scientific_rejection_errors"]
    assert beta["short_label"] == "beta_m100_c04/S5"
    assert "_verified_downstream" in beta["standalone_wrapper_replay_error"]
    assert beta["validator_report"]["schema_valid"] is False
    assert beta["validator_report"]["errors"][0].startswith("kkt_uncertainty_budget_exceeded:")
