"""Stage C (`P1-05`) + `P2-02` verification suite (`test_u5_stage_c_context_and_regex.py`).

Covers:
  1. `P2-02` pre-compiled exact lookaround regex cache in `verify_sandbox_isolation()`:
     - Exact word/alphanumeric boundary parity, case-insensitivity, boundary non-matches;
     - Host-input-only tokens (`exp_sat`, `damped_oscillator`) allowed in `active_theory_nodes` and
       `context_selection_manifest`, rejected in `instructions.txt`, `patch_schema.json`, and host slice;
     - `0` regex recompilations (`re.compile` / `re._compile`) on repeated calls after cache warmup.
  2. `P1-05` Part 1 (`u5_bounded_prefix_v1`) token-budgeted bounded proposal context on a 45-domain theory:
     - Legacy `legacy_full_v1` remains bit-identical; `_request_cache_key` binds `context_policy_version`;
     - Standard budget (`<= 15000`) and tight budgets (`4000`, `1800`, and `80` floor) enforce deterministic
       overflow trimming while preserving pinned core & full `b_verify_nodes`;
     - Accurate `context_selection_manifest` counts, deduplicated `active_concepts`, zero `public_state` mutation;
     - Exact structural donor & history selection invariance under domain/node/evidence ID renaming;
     - Zero sensitivity to unrelated future/hidden data perturbations.
  3. `P1-05` Part 2 (`u5_compact_prefix_v2`) + Hegel (`u5_bounded_prefix_v1`) symmetric static-prefix ordering:
     - Lossless `expand_u4_external_context_refs` roundtrip (preserving `-0.0` sign and full float precision);
     - Exact byte-prefix invariance across consecutive episodes `t -> t+1` for BOTH Hegel and External arms;
     - End-to-end sandbox isolation verification on bounded contexts.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hegel_machine.cognition import m11_live_llm_bridge as bridge  # noqa: E402
from hegel_machine.cognition.m11_contracts import (  # noqa: E402
    VALID_IN_SCOPE,
    ConceptContract,
    ConservativeExtensionCert,
    ExplanationObligation,
    GeneralizedWormhole,
    PredictionResult,
    RevisionBlanketResult,
    SymbolicMechanism,
    TheoryNode,
    WorldObservation,
)
from hegel_machine.cognition.m11_revision_blanket import ConflictDiagnosis  # noqa: E402
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState  # noqa: E402
import u4_external_baselines as external  # noqa: E402
import u4_transport as transport  # noqa: E402


def _make_sandbox_dir() -> Path:
    return Path(tempfile.mkdtemp(prefix="hegel_stage_c_test_", dir=tempfile.gettempdir()))


def _write_minimal_sandbox(
    sandbox_dir: Path,
    *,
    public_context: dict[str, Any] | None = None,
    instructions: str = "Safe neutral instructions.",
    patch_schema: dict[str, Any] | None = None,
) -> None:
    ctx = public_context if public_context is not None else {
        "schema_version": "u4_empowered_context_v6",
        "base_theory_sha256": "a" * 64,
        "current_observation": {"evidence_id": "ev_0", "step_index": 2, "domain": "d_0"},
        "historical_prefix_summary": [{"evidence_id": "ev_prev", "step_index": 1, "domain": "d_0"}],
    }
    schema = patch_schema if patch_schema is not None else {"type": "object", "properties": {}}
    (sandbox_dir / "public_context.json").write_text(json.dumps(ctx), encoding="utf-8")
    (sandbox_dir / "patch_schema.json").write_text(json.dumps(schema), encoding="utf-8")
    (sandbox_dir / "instructions.txt").write_text(instructions, encoding="utf-8")


# ============================================================================
# 1. `P2-02` — Regex Compilation Cache & Exact Sandbox Isolation Semantics
# ============================================================================


def test_p2_02_regex_parity_boundaries_manifest_key_and_zero_recompiles(monkeypatch: pytest.MonkeyPatch) -> None:
    sdir = _make_sandbox_dir()
    try:
        # Host-only tokens (`exp_sat`, `damped_oscillator`) echoed inside proposer-authored slices
        # (`active_theory_nodes`, `active_concepts`, `context_selection_manifest`) MUST pass,
        # and alphanumeric neighbours (`xheldout_probes`, `canary_tok9`) MUST NOT false-trip.
        ctx_ok = {
            "schema_version": "u4_empowered_context_v6",
            "base_theory_sha256": "b" * 64,
            "allowed_operations": ["LocalRefit", "Unify"],
            "allowed_expression_grammar": {
                "operators": ["+", "*"],
                "functions": ["sin", "exp"],
                "active_callable_concepts": ["c_exp_sat(__a0)"],
            },
            "current_observation": {
                "evidence_id": "ev_step_3",
                "step_index": 3,
                "domain": "d_03",
                "note_alnum_neighbor": "prefixxheldout_probes and secret_canary99ok",
            },
            "historical_prefix_summary": [{"evidence_id": "ev_step_1", "step_index": 1, "domain": "d_01"}],
            "active_theory_nodes": [{"node_id": "nd_damped_oscillator_1", "domain": "d_01"}],
            "active_concepts": [{"concept_id": "c_exp_sat", "version": 1}],
            "context_selection_manifest": {
                "context_policy_version": "u5_bounded_prefix_v1",
                "selected_node_ids": ["nd_damped_oscillator_1", "nd_exp_sat_2"],
                "selected_wormhole_ids": ["wh_exp_sat_0"],
            },
            "conflict_diagnosis": {"conflict_kind": "novel_domain", "notes": "damped_oscillator prior"},
            "revision_blanket": {"conflict_evidence_id": "ev_step_3", "b_verify_nodes": ["nd_exp_sat_2"]},
        }
        _write_minimal_sandbox(sdir, public_context=ctx_ok)

        bridge._compile_forbidden_token_patterns.cache_clear()
        compile_calls = {"compile": 0, "_compile": 0}
        orig_compile = re.compile
        orig_internal_compile = re._compile  # type: ignore[attr-defined]

        def counted_compile(*args: Any, **kwargs: Any) -> Any:
            compile_calls["compile"] += 1
            return orig_compile(*args, **kwargs)

        def counted_internal_compile(*args: Any, **kwargs: Any) -> Any:
            compile_calls["_compile"] += 1
            return orig_internal_compile(*args, **kwargs)

        monkeypatch.setattr(re, "compile", counted_compile)
        monkeypatch.setattr(re, "_compile", counted_internal_compile)

        extra = ("secret_canary", "probe_holdout_42")
        # First call warms the LRU cache for `always_forbidden_tokens` and `all_file_patterns`.
        bridge.verify_sandbox_isolation(sdir, current_step_index=3, extra_forbidden_strings=extra)
        warmup_compile = compile_calls["compile"]
        warmup_internal = compile_calls["_compile"]
        assert warmup_compile > 0

        # 25 subsequent calls with the same immutable token tuple MUST incur ZERO regex compiles!
        for _ in range(25):
            bridge.verify_sandbox_isolation(sdir, current_step_index=3, extra_forbidden_strings=extra)
        assert compile_calls["compile"] == warmup_compile
        assert compile_calls["_compile"] == warmup_internal
        assert bridge._compile_forbidden_token_patterns.cache_info().hits >= 50

        # Case-insensitive exact boundary match on `always_forbidden_tokens` / `extra_forbidden_strings` rejects.
        ctx_leak_always = deepcopy(ctx_ok)
        ctx_leak_always["context_selection_manifest"]["selected_node_ids"] = ["id_SECRET_CANARY_hit"]
        _write_minimal_sandbox(sdir, public_context=ctx_leak_always)
        with pytest.raises(AssertionError, match="secret_canary"):
            bridge.verify_sandbox_isolation(sdir, current_step_index=3, extra_forbidden_strings=extra)

        # Host-input-only token in `instructions.txt` MUST reject (case-insensitively).
        _write_minimal_sandbox(sdir, public_context=ctx_ok, instructions="Hint: use EXP_SAT law here.")
        with pytest.raises(AssertionError, match="exp_sat"):
            bridge.verify_sandbox_isolation(sdir, current_step_index=3, extra_forbidden_strings=extra)

        # Host-input-only token in host-authored slice of `public_context.json` MUST reject.
        ctx_leak_host = deepcopy(ctx_ok)
        ctx_leak_host["current_observation"]["domain"] = "dom_exp_sat"
        _write_minimal_sandbox(sdir, public_context=ctx_leak_host)
        with pytest.raises(AssertionError, match="exp_sat"):
            bridge.verify_sandbox_isolation(sdir, current_step_index=3, extra_forbidden_strings=extra)

        # Temporal prefix violation (`step_index > current_step_index`) MUST reject.
        ctx_future = deepcopy(ctx_ok)
        ctx_future["historical_prefix_summary"].append({"evidence_id": "ev_fut", "step_index": 5, "domain": "d_01"})
        _write_minimal_sandbox(sdir, public_context=ctx_future)
        with pytest.raises(AssertionError, match="Temporal prefix violation"):
            bridge.verify_sandbox_isolation(sdir, current_step_index=3, extra_forbidden_strings=extra)
    finally:
        shutil.rmtree(sdir, ignore_errors=True)


# ============================================================================
# 2. `P1-05` Part 1 — 45-Domain Bounded Proposal Context & Invariance Contracts
# ============================================================================


def _build_synthetic_45_domain_theory(
    *,
    domain_id_fn=lambda i: f"d_{i:02d}",
    node_id_fn=lambda i: f"nd_{i:02d}",
    evidence_id_fn=lambda i: f"ev_{i:02d}",
    wormhole_id_fn=lambda i: f"wh_{i:02d}",
) -> tuple[GlobalTheoryState, WorldObservation, ConflictDiagnosis, RevisionBlanketResult]:
    """Construct a rich 45-domain `GlobalTheoryState` exercising concepts, wormholes, arities, and archived nodes."""
    th = GlobalTheoryState()
    th.generation_index = 2

    c1 = ConceptContract(
        concept_id="c_sat_1d",
        version=1,
        input_roles=("__a0",),
        output_role="y",
        body_ir="__a0 / (1.0 + k_b * __a0)",
        parameter_names=("k_b",),
        parameter_values={"k_b": 1.25},
        parameter_constraints={"k_b": (0.1, 5.0)},
        epistemic_status="transfer_validated",
        scope_tier="global",
        introduced_generation=0,
    )
    c2 = ConceptContract(
        concept_id="c_coupled_2d",
        version=1,
        input_roles=("__a0", "__a1"),
        output_role="y",
        body_ir="c_sat_1d(__a0) + k_m * __a0 * __a1",
        parameter_names=("k_m",),
        parameter_values={"k_m": 0.45},
        parameter_constraints={"k_m": (-3.0, 3.0)},
        dependency_concept_versions={"c_sat_1d": 1},
        epistemic_status="transfer_validated",
        scope_tier="global",
        introduced_generation=1,
    )
    th.register_concept_node(c1)
    th.register_concept_node(c2)

    for i in range(44):
        dom = domain_id_fn(i)
        nid = node_id_fn(i)
        eid = evidence_id_fn(i)
        # Mix 2D compatible domains (0..35) with 4D incompatible-arity domains (36..43)
        if i < 36:
            fnames = ("x0", "x1")
            n_rows = 6 + (i % 7) * 2
            xs = tuple(
                (round(0.2 * (r + 1) + 0.01 * i, 6), round(-0.3 + 0.1 * r + 0.005 * i, 6))
                for r in range(n_rows)
            )
            ys = tuple(round(1.5 * row[0] / (1.0 + 1.25 * row[0]) + 0.45 * row[0] * row[1] + 0.02 * i, 6) for row in xs)
        else:
            fnames = ("x0", "x1", "x2", "x3")
            n_rows = 8
            xs = tuple(
                (round(0.15 * (r + 1), 6), round(0.2 * r, 6), round(0.1 * r, 6), round(0.05 * (r + i), 6))
                for r in range(n_rows)
            )
            ys = tuple(round(row[0] + 0.5 * row[1] - 0.3 * row[2] + 0.2 * row[3], 6) for row in xs)

        obs_i = WorldObservation(
            evidence_id=eid,
            step_index=i,
            domain=dom,
            feature_names=fnames,
            x_rows=xs,
            y_values=ys,
            tolerance=0.05,
        )

        if i < 18:
            expr = "loc_a * c_coupled_2d(loc_s * maximum(x0, 0.0), x1) + loc_c"
            sm = SymbolicMechanism(
                expression=expr,
                linear_parameters=("loc_a", "loc_c"),
                nonlinear_parameters=("loc_s",),
                parameter_constraints={"loc_s": (0.3, 2.5)},
                parameter_values={"loc_a": round(1.1 + 0.03 * i, 5), "loc_c": round(0.02 * i, 5), "loc_s": round(0.9 + 0.01 * i, 5)},
            )
            bcv = {"c_coupled_2d": 1, "c_sat_1d": 1}
        elif i < 28:
            expr = "loc_a * c_sat_1d(loc_s * maximum(x0, 0.0)) + loc_b * x1 + loc_c"
            sm = SymbolicMechanism(
                expression=expr,
                linear_parameters=("loc_a", "loc_b", "loc_c"),
                nonlinear_parameters=("loc_s",),
                parameter_constraints={"loc_s": (0.3, 2.5)},
                parameter_values={"loc_a": round(1.4 + 0.02 * i, 5), "loc_b": 0.3, "loc_c": round(-0.01 * i, 5), "loc_s": 1.05},
            )
            bcv = {"c_sat_1d": 1}
        elif i < 36:
            expr = "p0 * sin(p1 * x0) * exp(-0.2 * x0) + p2 * x1 + p3"
            sm = SymbolicMechanism(
                expression=expr,
                linear_parameters=("p0", "p2", "p3"),
                nonlinear_parameters=("p1",),
                parameter_constraints={"p1": (0.5, 3.5)},
                parameter_values={"p0": round(2.0 + 0.04 * i, 5), "p1": round(1.5 + 0.02 * i, 5), "p2": 0.25, "p3": 0.1},
            )
            bcv = {}
        else:
            expr = "p0 * x0 + p1 * x1 + p2 * x2 + p3 * x3 + p4"
            sm = SymbolicMechanism(
                expression=expr,
                linear_parameters=("p0", "p1", "p2", "p3", "p4"),
                nonlinear_parameters=(),
                parameter_constraints={},
                parameter_values={"p0": 1.0, "p1": 0.5, "p2": -0.3, "p3": 0.2, "p4": round(0.01 * i, 5)},
            )
            bcv = {}

        meta: dict[str, Any] = {
            "symbolic_mechanism": sm.to_dict(),
            "created_step": i,
            "epistemic_tier": "transfer_supported" if bcv else "local_verified",
        }
        if bcv:
            meta["bound_concept_versions"] = bcv
        th.upsert_node(
            TheoryNode(
                node_id=nid,
                domain=dom,
                layer_role="mid_mechanism",
                claim=f"Synthesized law on {dom} via {nid}: {expr}",
                weights=[1.0, 0.5, -0.25],
                metadata=meta,
            )
        )
        pred_res = PredictionResult(
            values=tuple(ys),
            valid_mask=(True,) * len(ys),
            in_scope_mask=(True,) * len(ys),
            execution_status=VALID_IN_SCOPE,
            explanation_path=[nid],
            bound_node_versions={nid: 1},
            executed_concept_versions=dict(bcv),
        )
        th.obligations[eid] = ExplanationObligation(
            evidence_id=eid,
            domain=dom,
            observation_digest=obs_i.observation_digest(),
            observation=obs_i,
            tolerance=obs_i.tolerance,
            explanation_path=[nid],
            bound_node_versions={nid: 1},
            residual_rmse=0.012,
            residual_max_abs=0.025,
            epistemic_status="explained",
            ever_validated=True,
            first_validated_at=i,
            execution_status=VALID_IN_SCOPE,
            prediction_result=pred_res,
            bound_concept_versions=dict(bcv),
        )

        # Add archived limiting-case nodes on first 10 domains.
        if i < 10:
            arch_id = f"arch_{nid}"
            th.upsert_node(
                TheoryNode(
                    node_id=arch_id,
                    domain=dom,
                    layer_role="scoped_branch",
                    claim=f"Archived low-regime tangent for {dom}",
                    basis_terms=["x0", "1.0"],
                    weights=[1.5, 0.0],
                    epistemic_status="limiting_case",
                    limiting_case_of=nid,
                    metadata={"created_step": i, "epistemic_tier": "local_verified"},
                )
            )

    # Current target domain 44 with an existing active node + wormholes.
    cur_dom = domain_id_fn(44)
    cur_nid = node_id_fn(44)
    cur_prev_eid = evidence_id_fn(44)
    prev_obs = WorldObservation(
        evidence_id=cur_prev_eid,
        step_index=44,
        domain=cur_dom,
        feature_names=("x0", "x1"),
        x_rows=((0.1, 0.0), (0.2, 0.1), (0.3, -0.1), (0.4, 0.05)),
        y_values=(0.14, 0.27, 0.35, 0.46),
        tolerance=0.05,
    )
    th.upsert_node(
        TheoryNode(
            node_id=cur_nid,
            domain=cur_dom,
            layer_role="mid_mechanism",
            claim=f"Initial low-regime fit on {cur_dom}",
            metadata={
                "symbolic_mechanism": SymbolicMechanism(
                    expression="p0 * x0 + p1 * x1 + p2",
                    linear_parameters=("p0", "p1", "p2"),
                    parameter_values={"p0": 1.15, "p1": 0.2, "p2": 0.02},
                ).to_dict(),
                "created_step": 44,
            },
        )
    )
    pred_cur = PredictionResult(
        values=tuple(prev_obs.y_values),
        valid_mask=(True,) * len(prev_obs.y_values),
        in_scope_mask=(True,) * len(prev_obs.y_values),
        execution_status=VALID_IN_SCOPE,
        explanation_path=[cur_nid],
        bound_node_versions={cur_nid: 1},
    )
    th.obligations[cur_prev_eid] = ExplanationObligation(
        evidence_id=cur_prev_eid,
        domain=cur_dom,
        observation_digest=prev_obs.observation_digest(),
        observation=prev_obs,
        tolerance=prev_obs.tolerance,
        explanation_path=[cur_nid],
        bound_node_versions={cur_nid: 1},
        residual_rmse=0.015,
        residual_max_abs=0.02,
        epistemic_status="explained",
        ever_validated=True,
        first_validated_at=44,
        execution_status=VALID_IN_SCOPE,
        prediction_result=pred_cur,
    )

    # Add 26 wormholes (1 touching current domain + 25 cross-domain validated/candidate wormholes).
    th.wormholes[wormhole_id_fn(0)] = GeneralizedWormhole(
        wormhole_id=wormhole_id_fn(0),
        source_node_id=node_id_fn(0),
        target_node_id=cur_nid,
        morphism_kind="role_permutation",
        input_mapping={"role_map": {"x0": "x0", "x1": "x1"}},
        output_mapping={"scale": 1.0, "shift": 0.0},
        epistemic_status="validated",
    )
    for w_i in range(1, 26):
        th.wormholes[wormhole_id_fn(w_i)] = GeneralizedWormhole(
            wormhole_id=wormhole_id_fn(w_i),
            source_node_id=node_id_fn(w_i - 1),
            target_node_id=node_id_fn(w_i),
            morphism_kind="role_permutation",
            input_mapping={"role_map": {"x0": "x0", "x1": "x1"}},
            output_mapping={"scale": 1.02, "shift": 0.01},
            epistemic_status="validated" if w_i <= 16 else "candidate",
        )

    obs_now = WorldObservation(
        evidence_id=f"{cur_prev_eid}_wide",
        step_index=45,
        domain=cur_dom,
        feature_names=("x0", "x1"),
        x_rows=((1.5, 0.2), (2.4, -0.3), (3.6, 0.4), (4.8, 0.1)),
        y_values=(1.12, 1.28, 1.65, 1.72),
        tolerance=0.05,
    )
    diag = ConflictDiagnosis(
        conflict_kind="localized_regime_exception",
        residual_rmse=0.68,
        tolerance=0.05,
        explanation_path=[cur_nid],
        recommended_actions=["Generalize", "InventOperator", "Unify"],
    )
    verify_ids = sorted([cur_nid, node_id_fn(0), node_id_fn(1), node_id_fn(2)])
    inspect_ids = sorted([node_id_fn(k) for k in range(45)])
    cert = ConservativeExtensionCert(
        certificate_id="cert_b0",
        action="Generalize",
        candidate_node_id=node_id_fn(10),
        parent_node_ids=[],
        old_success_preservation=1.0,
        residual_explanation_gain=0.5,
        limiting_case_reduction_fidelity=1.0,
        mdl_compression_delta=-1.2,
        novel_prediction_readiness=1.0,
        max_historical_regression=0.0,
        relation_types=["conservative_extension"],
        approved=True,
    )
    blanket = RevisionBlanketResult(
        conflict_evidence_id=obs_now.evidence_id,
        b_edit_nodes=[cur_nid],
        b_verify_nodes=verify_ids,
        b_inspect_nodes=inspect_ids,
        b_boundary_nodes=[node_id_fn(10)],
        obligations_to_reverify=[cur_prev_eid, evidence_id_fn(0)],
        obligations_certificate_reused=[evidence_id_fn(k) for k in range(3, 44)],
        expanded_to_global=False,
        boundary_certificates={f"bcert_{k}": cert.to_dict() for k in range(12)},
        d_separated_stopped_nodes=[node_id_fn(k) for k in range(20, 44)],
    )
    return th, obs_now, diag, blanket


def test_p1_05_hegel_bounded_context_45_domains_overflow_and_unmutated_state() -> None:
    th, obs, diag, blanket = _build_synthetic_45_domain_theory()
    pre_sha = th.theory_sha256()
    pre_blanket_dict = deepcopy(blanket.__dict__)
    ops = bridge.allowed_operations_for_engine_arm("FullHegel", allow_concept_invention=True)

    # 0. Legacy policy stays 100% untouched (no `context_selection_manifest`).
    legacy_ctx = bridge.build_public_proposer_context(
        public_state=th,
        obs=obs,
        diagnosis=diag,
        blanket=blanket,
        allowed_operations=ops,
        allow_concept_invention=True,
        dialectical_context=True,
        generation_context=True,
        u4_empowered_context=True,
    )
    assert "context_selection_manifest" not in legacy_ctx
    assert len(legacy_ctx["active_theory_nodes"]) == 45

    # 1. Standard 15,000-token bounded context (`u5_bounded_prefix_v1`).
    bounded_15k = bridge.build_public_proposer_context(
        public_state=th,
        obs=obs,
        diagnosis=diag,
        blanket=blanket,
        allowed_operations=ops,
        allow_concept_invention=True,
        dialectical_context=True,
        generation_context=True,
        u4_empowered_context=True,
        context_policy_version="u5_bounded_prefix_v1",
        proposal_context_token_budget=15000,
    )
    raw_15k = bridge.serialize_public_proposer_context(
        bounded_15k, context_policy_version="u5_bounded_prefix_v1", u4_empowered_context=True
    )
    est_15k = math.ceil(len(raw_15k.encode("utf-8")) / 4)
    manifest_15k = bounded_15k["context_selection_manifest"]
    assert manifest_15k["context_policy_version"] == "u5_bounded_prefix_v1"
    assert manifest_15k["token_budget"] == 15000
    assert manifest_15k["estimated_tokens"] == est_15k <= 15000
    assert manifest_15k["authoritative_store_full"] is True
    assert manifest_15k["verification_scope_full"] is True
    assert len(manifest_15k["selected_node_ids"]) + manifest_15k["excluded_node_ids_count"] == 45
    assert manifest_15k["excluded_node_ids_count"] > 0
    assert len(manifest_15k["selected_wormhole_ids"]) + manifest_15k["excluded_wormhole_ids_count"] == 26
    assert len(manifest_15k["selected_history_domains"]) + manifest_15k["excluded_history_domains_count"] == 45

    # Active Concept Contracts are deduplicated once in `active_concepts` and never duplicated in node dicts.
    c_pairs = [(c["concept_id"], c["version"]) for c in bounded_15k["active_concepts"]]
    assert c_pairs == [("c_coupled_2d", 1), ("c_sat_1d", 1)]
    for node_summary in bounded_15k["active_theory_nodes"]:
        assert "body_ir" not in json.dumps(node_summary)

    # 2. Tight budgets (`4000` and `1800`) trigger deterministic overflow while preserving pinned core!
    for tight_budget in (4000, 1800):
        tight_ctx = bridge.build_public_proposer_context(
            public_state=th,
            obs=obs,
            diagnosis=diag,
            blanket=blanket,
            allowed_operations=ops,
            allow_concept_invention=True,
            dialectical_context=True,
            generation_context=True,
            u4_empowered_context=True,
            context_policy_version="u5_bounded_prefix_v1",
            proposal_context_token_budget=tight_budget,
        )
        raw_tight = bridge.serialize_public_proposer_context(
            tight_ctx, context_policy_version="u5_bounded_prefix_v1", u4_empowered_context=True
        )
        est_tight = math.ceil(len(raw_tight.encode("utf-8")) / 4)
        man_t = tight_ctx["context_selection_manifest"]
        assert man_t["overflow_applied"] is True
        assert len(man_t["overflow_actions"]) >= 1
        assert man_t["overflow_actions"][0] == "drop_u4_archived_living_tree_nodes"
        assert tight_ctx["u4_archived_living_tree_nodes"] == []
        assert man_t["estimated_tokens"] == est_tight <= tight_budget
        # Pinned core MUST remain 100% intact!
        assert tight_ctx["current_observation"]["evidence_id"] == obs.evidence_id
        assert len(tight_ctx["current_observation"]["x_rows"]) == len(obs.x_rows)
        assert "nd_44" in man_t["selected_node_ids"]
        assert [(c["concept_id"], c["version"]) for c in tight_ctx["active_concepts"]] == c_pairs
        assert tight_ctx["conflict_diagnosis"]["conflict_kind"] == diag.conflict_kind
        assert tight_ctx["revision_blanket"]["b_verify_nodes"] == blanket.b_verify_nodes
        assert tight_ctx["inspection_scope"]["b_verify_nodes"] == sorted(blanket.b_verify_nodes)

    # 3. Ultra-tiny floor budget (`80` tokens) hits `pinned_core_floor_reached` gracefully without dropping pinned core.
    floor_ctx = bridge.build_public_proposer_context(
        public_state=th,
        obs=obs,
        diagnosis=diag,
        blanket=blanket,
        allowed_operations=ops,
        allow_concept_invention=True,
        dialectical_context=True,
        generation_context=True,
        u4_empowered_context=True,
        context_policy_version="u5_bounded_prefix_v1",
        proposal_context_token_budget=80,
    )
    assert "pinned_core_floor_reached" in floor_ctx["context_selection_manifest"]["overflow_actions"]
    assert "nd_44" in floor_ctx["context_selection_manifest"]["selected_node_ids"]
    assert floor_ctx["revision_blanket"]["b_verify_nodes"] == blanket.b_verify_nodes

    # 4. Authoritative `public_state` and `blanket` were 100% unmutated!
    assert th.theory_sha256() == pre_sha
    assert len(th.active_nodes()) == 47  # 45 domain nodes + 2 concept nodes
    assert blanket.__dict__ == pre_blanket_dict


def test_p1_05_id_renaming_invariance_and_future_hidden_data_invariance() -> None:
    th_a, obs_a, diag_a, blanket_a = _build_synthetic_45_domain_theory()
    # Order-reversing domain/node/evidence/wormhole renaming (`d_00 -> zzz_dom_944`, `d_43 -> aaa_dom_001`).
    dom_map = {f"d_{i:02d}": (f"zzz_dom_{944 - i:03d}" if i % 2 == 0 else f"aaa_dom_{100 - i:03d}") for i in range(45)}
    node_map = {f"nd_{i:02d}": (f"zzz_nd_{944 - i:03d}" if i % 2 == 0 else f"aaa_nd_{100 - i:03d}") for i in range(45)}
    ev_map = {f"ev_{i:02d}": f"rev_ev_{944 - i:03d}" for i in range(45)}
    wh_map = {f"wh_{i:02d}": f"rev_wh_{900 - i:03d}" for i in range(26)}

    th_b, obs_b, diag_b, blanket_b = _build_synthetic_45_domain_theory(
        domain_id_fn=lambda i: dom_map[f"d_{i:02d}"],
        node_id_fn=lambda i: node_map[f"nd_{i:02d}"],
        evidence_id_fn=lambda i: ev_map[f"ev_{i:02d}"],
        wormhole_id_fn=lambda i: wh_map[f"wh_{i:02d}"],
    )
    ops = bridge.allowed_operations_for_engine_arm("FullHegel", allow_concept_invention=True)

    ctx_a = bridge.build_public_proposer_context(
        public_state=th_a,
        obs=obs_a,
        diagnosis=diag_a,
        blanket=blanket_a,
        allowed_operations=ops,
        allow_concept_invention=True,
        dialectical_context=True,
        generation_context=True,
        u4_empowered_context=True,
        context_policy_version="u5_bounded_prefix_v1",
        proposal_context_token_budget=15000,
    )
    ctx_b = bridge.build_public_proposer_context(
        public_state=th_b,
        obs=obs_b,
        diagnosis=diag_b,
        blanket=blanket_b,
        allowed_operations=ops,
        allow_concept_invention=True,
        dialectical_context=True,
        generation_context=True,
        u4_empowered_context=True,
        context_policy_version="u5_bounded_prefix_v1",
        proposal_context_token_budget=15000,
    )
    man_a = ctx_a["context_selection_manifest"]
    man_b = ctx_b["context_selection_manifest"]
    assert [node_map[nid] for nid in man_a["selected_node_ids"]] == man_b["selected_node_ids"]
    assert [dom_map[d] for d in man_a["selected_history_domains"]] == man_b["selected_history_domains"]
    assert [wh_map[w] for w in man_a["selected_wormhole_ids"]] == man_b["selected_wormhole_ids"]

    # Also verify ID-renaming invariance under tight overflow trimming (`budget=4000`) with reversed equal-length IDs!
    eq_dom_map = {f"d_{i:02d}": f"z_{99 - i:02d}" for i in range(45)}
    eq_node_map = {f"nd_{i:02d}": f"zn_{99 - i:02d}" for i in range(45)}
    eq_ev_map = {f"ev_{i:02d}": f"ze_{99 - i:02d}" for i in range(45)}
    eq_wh_map = {f"wh_{i:02d}": f"zw_{99 - i:02d}" for i in range(26)}
    th_eq, obs_eq, diag_eq, blanket_eq = _build_synthetic_45_domain_theory(
        domain_id_fn=lambda i: eq_dom_map[f"d_{i:02d}"],
        node_id_fn=lambda i: eq_node_map[f"nd_{i:02d}"],
        evidence_id_fn=lambda i: eq_ev_map[f"ev_{i:02d}"],
        wormhole_id_fn=lambda i: eq_wh_map[f"wh_{i:02d}"],
    )
    ov_a = bridge.build_public_proposer_context(
        public_state=th_a, obs=obs_a, diagnosis=diag_a, blanket=blanket_a,
        allowed_operations=ops, allow_concept_invention=True,
        dialectical_context=True, generation_context=True, u4_empowered_context=True,
        context_policy_version="u5_bounded_prefix_v1", proposal_context_token_budget=4000,
    )["context_selection_manifest"]
    ov_eq = bridge.build_public_proposer_context(
        public_state=th_eq, obs=obs_eq, diagnosis=diag_eq, blanket=blanket_eq,
        allowed_operations=ops, allow_concept_invention=True,
        dialectical_context=True, generation_context=True, u4_empowered_context=True,
        context_policy_version="u5_bounded_prefix_v1", proposal_context_token_budget=4000,
    )["context_selection_manifest"]
    assert ov_a["overflow_applied"] is True and ov_eq["overflow_applied"] is True
    assert [eq_node_map[nid] for nid in ov_a["selected_node_ids"]] == ov_eq["selected_node_ids"]
    assert [eq_dom_map[d] for d in ov_a["selected_history_domains"]] == ov_eq["selected_history_domains"]

    # Safe fallback when a lightweight mock `public_state` lacks `retrieve_executable_hypotheses`.
    class _MinimalMockState:
        obligations = th_a.obligations
        nodes = th_a.nodes
        wormholes = th_a.wormholes
        generation_index = 2

        @staticmethod
        def theory_sha256() -> str:
            return "c" * 64

        def active_nodes(self):
            return th_a.active_nodes()

        def active_concept_index(self):
            return th_a.active_concept_index()

    mock_ctx = bridge.build_public_proposer_context(
        public_state=_MinimalMockState(), obs=obs_a, diagnosis=diag_a, blanket=blanket_a,
        allowed_operations=ops, allow_concept_invention=True,
        dialectical_context=True, generation_context=True,
        context_policy_version="u5_bounded_prefix_v1", proposal_context_token_budget=15000,
    )
    assert mock_ctx["context_selection_manifest"]["estimated_tokens"] <= 15000
    assert mock_ctx["context_selection_manifest"]["selected_node_ids"] == man_a["selected_node_ids"]

    # Mutating future nodes (`created_step > obs.step_index`) and future obligations (`step_index > obs.step_index`)
    # MUST have ZERO effect on the serialized proposal bundle!
    th_fut = deepcopy(th_a)
    fut_obs = WorldObservation(
        evidence_id="ev_future_99",
        step_index=99,
        domain="d_future_99",
        feature_names=("x0", "x1"),
        x_rows=((9.9, 8.8),),
        y_values=(77.7,),
        tolerance=0.05,
    )
    th_fut.upsert_node(
        TheoryNode(
            node_id="nd_future_99",
            domain="d_future_99",
            layer_role="mid_mechanism",
            claim="Future secret node",
            basis_terms=["x0"],
            weights=[9.9],
            metadata={"created_step": 99},
        )
    )
    th_fut.obligations["ev_future_99"] = ExplanationObligation(
        evidence_id="ev_future_99",
        domain="d_future_99",
        observation_digest=fut_obs.observation_digest(),
        observation=fut_obs,
        tolerance=0.05,
    )

    prop_base = bridge.IsolatedGPTTheoryProposer(
        arm="FullHegel",
        allow_concept_invention=True,
        dialectical_context=True,
        generation_context=True,
        u4_empowered_context=True,
        context_policy_version="u5_bounded_prefix_v1",
        proposal_context_token_budget=15000,
        mode="mock",
        use_bwrap_isolation=False,
        run_id="inv_test",
        mock_response_fn=lambda *_: {"patches": [], "usage": {"prompt_tokens": 10, "cached_tokens": 0, "completion_tokens": 2}},
    )
    prop_legacy = bridge.IsolatedGPTTheoryProposer(
        arm="FullHegel",
        allow_concept_invention=True,
        dialectical_context=True,
        generation_context=True,
        u4_empowered_context=True,
        mode="mock",
        use_bwrap_isolation=False,
        run_id="inv_test",
        mock_response_fn=lambda *_: {"patches": [], "usage": {"prompt_tokens": 10, "cached_tokens": 0, "completion_tokens": 2}},
    )
    assert prop_base._request_cache_key("abc") != prop_legacy._request_cache_key("abc")
    assert "u5_bounded_prefix_v1" in prop_base._request_cache_key("abc")

    bundle_clean = prop_base.build_scientific_request_bundle(th_a, obs_a, diag_a, blanket_a)
    bundle_fut = prop_base.build_scientific_request_bundle(th_fut, obs_a, diag_a, blanket_a)
    assert bundle_clean["ctx_json"] == bundle_fut["ctx_json"]
    assert bundle_clean["req_sha"] == bundle_fut["req_sha"]


# ============================================================================
# 3. `P1-05` Part 2 — Symmetric Lossless Static-Prefix Ordering & Byte Prefix
# ============================================================================


def test_p1_05_external_u5_compact_prefix_v2_lossless_roundtrip_and_byte_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arm = external.U4_EXTERNAL_ARMS[0]
    vals_0 = (0.12345678901234567, -0.0, 1.0000000000000002)
    obs_0 = WorldObservation("ev_b0", 0, "d_00", ("x0", "x1"), tuple((v, 0.2) for v in vals_0), vals_0, 0.02)
    obs_1 = WorldObservation("ev_b1", 1, "d_01", ("x0", "x1"), ((0.5, -0.1), (1.2, 0.3)), (0.75, 1.45), 0.02)
    obs_2 = WorldObservation("ev_b2", 2, "d_02", ("x0", "x1"), ((0.8, 0.4), (2.1, -0.2)), (1.10, 2.05), 0.02)

    st_t = external.U4MemoryArchiveState()
    st_t.set_domain_model("d_00", feature_names=("x0", "x1"), expression="p0 * x0 + p1", local_param_names=("p0", "p1"), local_params={"p0": 1.0, "p1": 0.0})
    full_t = external._build_u4_public_context(
        arm=arm,
        lineage_id="lin_prefix_0",
        prefix_by_dom={"d_00": [obs_0], "d_01": [obs_1]},
        state=st_t,
        step_index=1,
        focus_domain="d_01",
        remaining_calls=12,
        full_prefix_resynthesis=False,
        refine_round=0,
    )

    st_t1 = st_t.clone()
    st_t1.version = 2
    st_t1.set_domain_model("d_01", feature_names=("x0", "x1"), expression="p0 * x0 + p1 * x1", local_param_names=("p0", "p1"), local_params={"p0": 1.1, "p1": 0.3})
    full_t1 = external._build_u4_public_context(
        arm=arm,
        lineage_id="lin_prefix_0",
        prefix_by_dom={"d_00": [obs_0], "d_01": [obs_1], "d_02": [obs_2]},
        state=st_t1,
        step_index=2,
        focus_domain="d_02",
        remaining_calls=11,
        full_prefix_resynthesis=False,
        refine_round=0,
    )

    # Default `u4_compact_refs_v1` stays 100% identical to `serialize_u4_external_payload`.
    proj_v1 = transport.project_u4_external_context_for_transport(full_t)
    assert proj_v1["context_format_version"] == "u4_compact_refs_v1"
    assert transport.serialize_u4_external_wire_payload(proj_v1) == transport.serialize_u4_external_payload(proj_v1)

    # `u5_compact_prefix_v2` lossless roundtrip (including `-0.0` sign bit and 17-digit precision).
    proj_t = transport.project_u4_external_context_for_transport(
        full_t, wire_format_version=transport._COMPACT_PREFIX_CONTEXT_VERSION
    )
    proj_t1 = transport.project_u4_external_context_for_transport(
        full_t1, wire_format_version=transport._COMPACT_PREFIX_CONTEXT_VERSION
    )
    assert proj_t["context_format_version"] == "u5_compact_prefix_v2"
    wire_t = transport.serialize_u4_external_wire_payload(
        proj_t, wire_format_version=transport._COMPACT_PREFIX_CONTEXT_VERSION
    )
    wire_t1 = transport.serialize_u4_external_wire_payload(
        proj_t1, wire_format_version=transport._COMPACT_PREFIX_CONTEXT_VERSION
    )
    expanded_t = transport.expand_u4_external_context_refs(json.loads(wire_t))
    assert transport.serialize_u4_external_payload(expanded_t) == transport.serialize_u4_external_payload(full_t)
    assert [v.hex() for v in expanded_t["public_observations"][0]["y_values"]] == [v.hex() for v in vals_0]

    # Exact top-level key order: static + append-only `public_observations` FIRST, volatile per-step LAST.
    parsed_top_keys = list(json.loads(wire_t).keys())
    assert parsed_top_keys == [
        "schema_version",
        "context_format_version",
        "arm",
        "lineage_id",
        "full_prefix_resynthesis",
        "public_observations",
        "observed_domains",
        "archive_state",
        "residual_diagnostics",
        "focus_domain",
        "step_index",
        "refine_round",
        "remaining_calls",
    ]

    # Exact byte-prefix invariance across consecutive episodes `t -> t+1`!
    marker = '],"observed_domains":'
    prefix_end = wire_t.index(marker)
    shared_prefix_bytes = wire_t[:prefix_end].encode("utf-8")
    assert len(shared_prefix_bytes) > 250
    assert wire_t1.encode("utf-8")[: len(shared_prefix_bytes)] == shared_prefix_bytes
    assert wire_t1[prefix_end : prefix_end + 2] == ',{'

    # End-to-end `IsolatedU4ExternalGPTClient(..., wire_format_version="u5_compact_prefix_v2")` disk/stdin/sha + isolation check.
    journal = external.U4CallJournal(tmp_path, "ext_v2")
    client = external.IsolatedU4ExternalGPTClient(
        arm=arm,
        model="fake-model",
        reasoning_effort="high",
        mode="live",
        run_id="ext_v2_run",
        journal=journal,
        forbidden_strings=("canary_holdout_secret",),
        wire_format_version="u5_compact_prefix_v2",
        keep_sandbox_for_audit=True,
    )
    parsed_resp = {"scientific_rationale": "ok", "shared_model_updates": [], "domain_updates": []}

    def fake_codex(*, sandbox_dir: Path, stdin_payload: str) -> Any:
        assert stdin_payload == wire_t
        assert (sandbox_dir / "public_context.json").read_text(encoding="utf-8") == wire_t
        bridge.verify_sandbox_isolation(sandbox_dir, current_step_index=1, extra_forbidden_strings=("canary_holdout_secret",))
        return bridge._CliAttemptOutput(
            returncode=0,
            bwrap_kernel_isolated=True,
            response=json.dumps(parsed_resp),
            stdout=json.dumps({"type": "turn.completed", "usage": {"input_tokens": 20, "cached_input_tokens": 10, "output_tokens": 5}}),
        )

    monkeypatch.setattr(client, "_invoke_codex_sandbox", fake_codex)
    try:
        assert client.invoke_u4_call(call_tag="ev_b1", step_index=1, domain_tag="d_01", public_context=full_t) == parsed_resp
        schema_str = transport.serialize_u4_external_wire_payload(
            external.build_u4_external_json_schema(), wire_format_version="u5_compact_prefix_v2"
        )
        expected_sha = hashlib.sha256(
            (external.build_u4_external_instructions(arm) + "\0" + schema_str + "\0" + wire_t).encode("utf-8")
        ).hexdigest()
        assert client.call_receipts[-1].request_sha256 == expected_sha
    finally:
        if client.last_sandbox_dir and client.last_sandbox_dir.exists():
            shutil.rmtree(client.last_sandbox_dir, ignore_errors=True)


def test_p1_05_hegel_u5_bounded_prefix_v1_byte_prefix_invariance_and_sandbox_isolation() -> None:
    th_t = GlobalTheoryState()
    th_t.generation_index = 1
    c_shared = ConceptContract(
        concept_id="c_exp_sat",
        version=1,
        input_roles=("__a0",),
        output_role="y",
        body_ir="1.0 - exp(-k_r * __a0)",
        parameter_names=("k_r",),
        parameter_values={"k_r": 0.9},
        parameter_constraints={"k_r": (0.05, 5.0)},
        epistemic_status="transfer_validated",
        scope_tier="global",
    )
    th_t.register_concept_node(c_shared)

    for step_i in range(3):
        dom = f"d_{step_i:02d}"
        nid = f"nd_exp_sat_{step_i:02d}"
        obs_k = WorldObservation(
            evidence_id=f"ev_{step_i:02d}",
            step_index=step_i,
            domain=dom,
            feature_names=("x0", "x1"),
            x_rows=((0.3, 0.1), (0.9, -0.1), (1.8, 0.2)),
            y_values=(0.24, 0.55, 0.80),
            tolerance=0.05,
        )
        th_t.upsert_node(
            TheoryNode(
                node_id=nid,
                domain=dom,
                layer_role="mid_mechanism",
                claim=f"loc_a * c_exp_sat(x0) + loc_c",
                metadata={
                    "symbolic_mechanism": SymbolicMechanism(
                        expression="loc_a * c_exp_sat(x0) + loc_c",
                        linear_parameters=("loc_a", "loc_c"),
                        parameter_values={"loc_a": 1.0, "loc_c": 0.0},
                    ).to_dict(),
                    "bound_concept_versions": {"c_exp_sat": 1},
                    "created_step": step_i,
                },
            )
        )
        pred_k = PredictionResult(
            values=tuple(obs_k.y_values),
            valid_mask=(True,) * len(obs_k.y_values),
            in_scope_mask=(True,) * len(obs_k.y_values),
            execution_status=VALID_IN_SCOPE,
            explanation_path=[nid],
            bound_node_versions={nid: 1},
            executed_concept_versions={"c_exp_sat": 1},
        )
        th_t.obligations[obs_k.evidence_id] = ExplanationObligation(
            evidence_id=obs_k.evidence_id,
            domain=dom,
            observation_digest=obs_k.observation_digest(),
            observation=obs_k,
            tolerance=0.05,
            explanation_path=[nid],
            bound_node_versions={nid: 1},
            residual_rmse=0.01,
            residual_max_abs=0.02,
            epistemic_status="explained",
            ever_validated=True,
            first_validated_at=step_i,
            execution_status=VALID_IN_SCOPE,
            prediction_result=pred_k,
            bound_concept_versions={"c_exp_sat": 1},
        )

    obs_t = WorldObservation(
        evidence_id="ev_03",
        step_index=3,
        domain="d_03",
        feature_names=("x0", "x1"),
        x_rows=((0.4, 0.0), (1.1, 0.2), (2.2, -0.1)),
        y_values=(0.30, 0.63, 0.86),
        tolerance=0.05,
    )
    diag_t = ConflictDiagnosis(
        conflict_kind="cross_domain_unification_opportunity",
        residual_rmse=0.75,
        tolerance=0.05,
        explanation_path=[],
        recommended_actions=["Unify", "Specialize"],
    )
    blanket_t = RevisionBlanketResult(
        conflict_evidence_id="ev_03",
        b_edit_nodes=[],
        b_verify_nodes=[],
        b_inspect_nodes=["nd_exp_sat_00", "nd_exp_sat_01", "nd_exp_sat_02"],
        b_boundary_nodes=[],
        obligations_to_reverify=[],
        obligations_certificate_reused=["ev_00", "ev_01", "ev_02"],
        expanded_to_global=False,
    )

    proposer = bridge.IsolatedGPTTheoryProposer(
        arm="FullHegel",
        allow_concept_invention=True,
        dialectical_context=True,
        generation_context=True,
        u4_empowered_context=True,
        context_policy_version="u5_bounded_prefix_v1",
        proposal_context_token_budget=15000,
        mode="mock",
        use_bwrap_isolation=False,
        keep_sandbox_for_audit=True,
        canary_forbidden_strings=("u5_secret_probe_token",),
        mock_response_fn=lambda *_: {"patches": [], "usage": {"prompt_tokens": 100, "cached_tokens": 60, "completion_tokens": 10}},
    )

    bundle_t = proposer.build_scientific_request_bundle(th_t, obs_t, diag_t, blanket_t)
    ctx_t = bundle_t["ctx_json"]

    # Advance theory to step t+1 (`step_index=4`) after committing local explanation for `d_03`.
    th_t1 = deepcopy(th_t)
    th_t1.obligations["ev_00"].residual_rmse = 0.3
    th_t1.obligations["ev_00"].epistemic_status = "refuted"
    th_t1.obligations["ev_01"].ever_validated = False
    th_t1.upsert_node(
        TheoryNode(
            node_id="nd_exp_sat_03",
            domain="d_03",
            layer_role="mid_mechanism",
            claim="loc_a * c_exp_sat(x0) + loc_c",
            metadata={
                "symbolic_mechanism": SymbolicMechanism(
                    expression="loc_a * c_exp_sat(x0) + loc_c",
                    linear_parameters=("loc_a", "loc_c"),
                    parameter_values={"loc_a": 1.0, "loc_c": 0.0},
                ).to_dict(),
                "bound_concept_versions": {"c_exp_sat": 1},
                "created_step": 3,
            },
        )
    )
    pred_3 = PredictionResult(
        values=tuple(obs_t.y_values),
        valid_mask=(True,) * len(obs_t.y_values),
        in_scope_mask=(True,) * len(obs_t.y_values),
        execution_status=VALID_IN_SCOPE,
        explanation_path=["nd_exp_sat_03"],
        bound_node_versions={"nd_exp_sat_03": 1},
        executed_concept_versions={"c_exp_sat": 1},
    )
    th_t1.obligations["ev_03"] = ExplanationObligation(
        evidence_id="ev_03",
        domain="d_03",
        observation_digest=obs_t.observation_digest(),
        observation=obs_t,
        tolerance=0.05,
        explanation_path=["nd_exp_sat_03"],
        bound_node_versions={"nd_exp_sat_03": 1},
        residual_rmse=0.011,
        residual_max_abs=0.02,
        epistemic_status="explained",
        ever_validated=True,
        first_validated_at=3,
        execution_status=VALID_IN_SCOPE,
        prediction_result=pred_3,
        bound_concept_versions={"c_exp_sat": 1},
    )
    obs_t1 = WorldObservation(
        evidence_id="ev_04",
        step_index=4,
        domain="d_04",
        feature_names=("x0", "x1"),
        x_rows=((0.5, 0.1), (1.4, -0.2)),
        y_values=(0.36, 0.71),
        tolerance=0.05,
    )
    diag_t1 = ConflictDiagnosis(
        conflict_kind="cross_domain_unification_opportunity",
        residual_rmse=0.61,
        tolerance=0.05,
        explanation_path=[],
        recommended_actions=["Unify", "Specialize"],
    )
    blanket_t1 = RevisionBlanketResult(
        conflict_evidence_id="ev_04",
        b_edit_nodes=[],
        b_verify_nodes=[],
        b_inspect_nodes=["nd_exp_sat_00", "nd_exp_sat_01", "nd_exp_sat_02", "nd_exp_sat_03"],
        b_boundary_nodes=[],
        obligations_to_reverify=[],
        obligations_certificate_reused=["ev_00", "ev_01", "ev_02", "ev_03"],
        expanded_to_global=False,
    )

    bundle_t1 = proposer.build_scientific_request_bundle(th_t1, obs_t1, diag_t1, blanket_t1)
    ctx_t1 = bundle_t1["ctx_json"]

    # Check exact Front -> Middle -> Back top-level key ordering.
    top_keys = list(json.loads(ctx_t).keys())
    front_keys = bridge._U5_PUBLIC_CONTEXT_FRONT_KEYS
    assert top_keys[:len(front_keys)] == list(front_keys)
    prefix_entries = bundle_t["public_context"]["historical_prefix_summary"]
    assert set(prefix_entries[0]) == {
        "evidence_id", "step_index", "domain", "feature_names", "n_rows", "x_preview_rows",
        "y_preview_values", "tolerance", "is_interventional", "intervened_var",
    }
    status_t1 = bundle_t1["public_context"]["historical_prefix_status"]
    assert status_t1["ev_00"]["residual_rmse"] == 0.3
    assert status_t1["ev_00"]["epistemic_status"] == "refuted"
    assert status_t1["ev_01"]["ever_validated"] is False
    assert top_keys[-6:] == list(bridge._U5_PUBLIC_CONTEXT_BACK_KEYS)

    # Check exact byte-prefix invariance across consecutive episodes `t -> t+1`!
    marker = '],"historical_domain_summary":'
    prefix_end = ctx_t.index(marker)
    shared_prefix = ctx_t[:prefix_end].encode("utf-8")
    assert len(shared_prefix) > 800
    assert ctx_t1.encode("utf-8")[: len(shared_prefix)] == shared_prefix
    assert ctx_t1[prefix_end : prefix_end + 2] == ',{'

    # Execute end-to-end proposer call (which runs `verify_sandbox_isolation` on `c_exp_sat` / `nd_exp_sat_*`
    # inside `context_selection_manifest`) and verify sandbox isolation directly.
    try:
        patches = proposer(th_t, obs_t, diag_t, blanket_t)
        assert patches == []
        receipt = proposer.call_receipts[-1]
        saved = json.loads(json.dumps(receipt.to_dict()))
        assert saved["context_selection_manifest"] == bundle_t["public_context"]["context_selection_manifest"]
        restored = bridge.IsolatedGPTTheoryProposer(
            arm="FullHegel", mode="mock", use_bwrap_isolation=False,
            context_policy_version="u5_bounded_prefix_v1", prior_call_receipts=[saved],
            mock_response_fn=lambda *_: {"patches": []},
        )
        assert restored.call_receipts[0].to_dict() == saved
        legacy = replace(receipt, context_policy_version="legacy_full_v1", context_selection_manifest=None)
        assert "context_selection_manifest" not in legacy.to_dict()
        assert "context_policy_version" not in legacy.to_dict()
        assert proposer.last_sandbox_dir is not None
        bridge.verify_sandbox_isolation(
            proposer.last_sandbox_dir,
            current_step_index=obs_t.step_index,
            extra_forbidden_strings=("u5_secret_probe_token",),
        )
    finally:
        if proposer.last_sandbox_dir and proposer.last_sandbox_dir.exists():
            shutil.rmtree(proposer.last_sandbox_dir, ignore_errors=True)



@pytest.mark.parametrize("source, introduction, created", [
    ("future_ev", 99, None),
    ("future_ev", 0, None),
    ("missing_ev", 0, None),
    ("past_ev", 99, None),
    ("past_ev", 0, 99),
])
def test_restored_future_concept_is_excluded_from_context_and_base_hash(source, introduction, created):
    th = GlobalTheoryState()
    th.generation_index = 2
    past = WorldObservation(
        "past_ev", 44, "past", ("x",), ((1.0,),), (1.0,), 0.05,
        observable_context={"generation_index": 2},
    )
    current = replace(past, evidence_id="current_ev", step_index=45, domain="current")
    th.append_observation(past)
    diagnosis = ConflictDiagnosis(
        conflict_kind="novel_domain", residual_rmse=1.0, tolerance=0.05,
        explanation_path=[], recommended_actions=["Specialize"],
    )
    proposer = bridge.IsolatedGPTTheoryProposer(
        arm="FullHegel", allow_concept_invention=True, u4_empowered_context=True,
        generation_context=True, context_policy_version="u5_bounded_prefix_v1",
        mode="mock", use_bwrap_isolation=False, mock_response_fn=lambda *_: {"patches": []},
    )
    clean = proposer.build_scientific_request_bundle(th, current, diagnosis)
    restored = th.clone()
    restored.generation_index = 99
    restored.append_observation(replace(
        current, evidence_id="future_ev", step_index=99, observable_context={"generation_index": 99},
    ))
    restored = GlobalTheoryState.from_dict(restored.to_dict())
    contract = ConceptContract(
        concept_id="c_future_distinctive", input_roles=("u",), output_role="y",
        body_ir="sqrt(7.721 + u**2)", epistemic_status="active",
        introduced_generation=introduction, source_evidence_ids=[source],
        metadata={} if created is None else {"created_step": created},
    )
    assert "created_step" not in restored.register_concept_node(contract).metadata
    request = proposer.build_scientific_request_bundle(restored, current, diagnosis)
    assert request["public_context"]["base_theory_sha256"] == clean["public_context"]["base_theory_sha256"]
    assert contract.concept_id not in request["ctx_json"]
    assert "7.721" not in request["ctx_json"]
    assert contract.concept_id in restored.active_concept_index()


def test_donor_guard_positions_survive_equal_width_id_swap():
    def selected_fields(ids):
        th = GlobalTheoryState()
        for i, nid in enumerate(ids):
            domain = f"donor_{i}"
            th.append_observation(WorldObservation(
                f"history_{i}", 0, domain, ("x0", "x1"), ((1.0, 1.0),), (1.0,), 0.05,
            ))
            th.upsert_node(TheoryNode(
                node_id=nid, domain=domain, layer_role="mid_mechanism", claim="guarded law",
                basis_terms=["x0"], weights=[1.0],
                scope_guard=[{"field": f"x{i}", "op": "<=", "value": 2}],
            ))
        obs = WorldObservation("new_ev", 1, "new_dom", ("x0", "x1"), ((1.0, 1.0),), (1.0,), 0.05)
        diagnosis = ConflictDiagnosis(
            conflict_kind="novel_domain", residual_rmse=1.0, tolerance=0.05,
            explanation_path=[], recommended_actions=["Unify"],
        )
        ctx = bridge.build_public_proposer_context(
            public_state=th, obs=obs, diagnosis=diagnosis, blanket=None,
            allowed_operations=("Unify",), context_policy_version="u5_bounded_prefix_v1",
        )
        return [nd["scope_guard"][0]["field"] for nd in ctx["active_theory_nodes"]]

    fields = selected_fields(("node_a", "node_b"))
    assert set(fields) == {"x0", "x1"}
    assert fields == selected_fields(("node_b", "node_a"))


def test_lengthened_neutral_ids_do_not_drive_history_overflow():
    def make_context(prefix):
        th, obs, diagnosis, blanket = _build_synthetic_45_domain_theory(
            domain_id_fn=lambda i: f"{prefix}d_{i:02d}",
            node_id_fn=lambda i: f"{prefix}nd_{i:02d}",
            evidence_id_fn=lambda i: f"{prefix}ev_{i:02d}",
            wormhole_id_fn=lambda i: f"{prefix}wh_{i:02d}",
        )
        ctx = bridge.build_public_proposer_context(
            public_state=th, obs=obs, diagnosis=diagnosis, blanket=blanket,
            allowed_operations=bridge.allowed_operations_for_engine_arm("FullHegel", allow_concept_invention=True),
            allow_concept_invention=True, dialectical_context=True, generation_context=True, u4_empowered_context=True,
            context_policy_version="u5_bounded_prefix_v1", proposal_context_token_budget=10000,
        )
        man = ctx["context_selection_manifest"]
        raw = bridge.serialize_public_proposer_context(ctx, context_policy_version="u5_bounded_prefix_v1")
        assert man["estimated_tokens"] == math.ceil(len(raw.encode("utf-8")) / 4) <= 10000
        return man

    prefix = "long_neutral_label_"
    short, long = make_context(""), make_context(prefix)
    assert short["overflow_applied"] and long["overflow_applied"]
    assert len(short["selected_history_domains"]) > 1
    assert long["selected_history_domains"] == [prefix + dom for dom in short["selected_history_domains"]]
    assert long["selected_node_ids"] == [prefix + nid for nid in short["selected_node_ids"]]
    very_long = "neutral_label_" * 4
    tight_wire = make_context(very_long)
    assert tight_wire["selected_history_domains"] == [
        very_long + dom for dom in short["selected_history_domains"]
    ]
    assert "compact_donor_node_summaries" in tight_wire["overflow_actions"]


def test_manifest_host_canaries_exempt_only_proposer_identifiers(tmp_path):
    canary = "dom_exp_sat"
    context = {
        "current_observation": {"step_index": 45},
        "context_selection_manifest": {
            "context_policy_version": "u5_bounded_prefix_v1",
            "selected_node_ids": [canary],
            "selected_wormhole_ids": [canary],
            "selected_history_domains": ["d_00"],
            "overflow_actions": [],
        },
    }
    _write_minimal_sandbox(tmp_path, public_context=context)
    bridge.verify_sandbox_isolation(tmp_path, current_step_index=45)
    with pytest.raises(AssertionError, match="canary triggered"):
        bridge.verify_sandbox_isolation(tmp_path, current_step_index=45, extra_forbidden_strings=(canary,))
    for field in ("selected_history_domains", "context_policy_version", "overflow_actions"):
        contaminated = deepcopy(context)
        contaminated["context_selection_manifest"][field] = canary
        _write_minimal_sandbox(tmp_path, public_context=contaminated)
        with pytest.raises(AssertionError, match="host public_context"):
            bridge.verify_sandbox_isolation(tmp_path, current_step_index=45)
    # Mixed-case host-only canary in selected_history_domains must also be rejected!
    mixed_case = deepcopy(context)
    mixed_case["context_selection_manifest"]["selected_history_domains"] = ["dom_EXP_SAT"]
    _write_minimal_sandbox(tmp_path, public_context=mixed_case)
    with pytest.raises(AssertionError, match="host public_context"):
        bridge.verify_sandbox_isolation(tmp_path, current_step_index=45)


def test_restored_future_gen_concept_without_future_obligation_is_excluded():
    th, obs, diagnosis, blanket = _build_synthetic_45_domain_theory()
    base_before = bridge.prefix_filtered_theory_sha256(th, obs.step_index)
    th_with_future = th.clone()
    th_with_future.register_concept_node(
        ConceptContract(
            concept_id="c_gen99_orphan",
            version=1,
            input_roles=("__a0",),
            output_role="y",
            body_ir="p0 * sin(p1 * __a0)",
            parameter_names=("p0", "p1"),
            parameter_values={"p0": 1.0, "p1": 2.0},
            parameter_constraints={"p0": (-5.0, 5.0), "p1": (0.1, 5.0)},
            source_evidence_ids=("future_ev_not_in_ledger",),
            metadata={"introduced_generation": 99},
        )
    )
    assert bridge.prefix_filtered_theory_sha256(th_with_future, obs.step_index) == base_before
    ctx = bridge.build_public_proposer_context(
        public_state=th_with_future, obs=obs, diagnosis=diagnosis, blanket=blanket,
        allowed_operations=bridge.allowed_operations_for_engine_arm("FullHegel", allow_concept_invention=True),
        allow_concept_invention=True, dialectical_context=True, generation_context=True, u4_empowered_context=True,
        context_policy_version="u5_bounded_prefix_v1",
    )
    assert "c_gen99_orphan" not in [c["concept_id"] for c in ctx.get("active_concepts", [])]


def test_r4_bwrap_fixed_guest_sandbox_dir_kernel_preflight_and_cli_paths(tmp_path: Path) -> None:
    """Fixed guest mount `/home/hegel-codex/work` stabilizes Codex `<cwd>` while keeping kernel isolation fail-closed."""
    from hegel_machine.cognition.m11_os_isolation import BwrapCodexIsolationWrapper

    sbox = tmp_path / "sb_fixed_guest"
    sbox.mkdir()
    wrapper = BwrapCodexIsolationWrapper(
        sbox,
        codex_real_bin="/usr/bin/python3",
        discover_runtime=False,
        guest_sandbox_dir=BwrapCodexIsolationWrapper.DEFAULT_GUEST_SANDBOX_DIR,
    )
    preflight = wrapper.verify_kernel_isolation_preflight()
    assert preflight["cwd"] == "/home/hegel-codex/work"
    assert preflight["open_enoent"] is True
    assert preflight["any_forbidden_exists"] is False
    launcher_txt = wrapper.render_launcher_shell_script()
    assert "guest_sandbox_dir" in launcher_txt and "/home/hegel-codex/work" in launcher_txt

    # Writing inside the fixed guest dir must land in the host sandbox_dir!
    cp = wrapper.run_inside_bwrap(
        [
            "/usr/bin/python3",
            "-I",
            "-c",
            "import os, pathlib; assert os.getcwd() == '/home/hegel-codex/work'; "
            "pathlib.Path('/home/hegel-codex/work/last_message.json').write_text('{\"ok\":true}', encoding='utf-8')",
        ],
        mount_codex_runtime=False,
    )
    assert cp.returncode == 0, cp.stderr
    assert json.loads((sbox / "last_message.json").read_text(encoding="utf-8")) == {"ok": True}

    # Invalid guest_sandbox_dir values MUST fail closed.
    for bad_guest in ("/etc/work", "/home/hegel-codex", "/run/hegel-codex-profile/sub", "relative/work", "/tmp/../etc/x"):
        with pytest.raises(RuntimeError, match="invalid guest_sandbox_dir"):
            BwrapCodexIsolationWrapper(
                sbox, codex_real_bin="/usr/bin/python3", discover_runtime=False, guest_sandbox_dir=bad_guest
            )

    # Verify IsolatedGPTTheoryProposer passes `/home/hegel-codex/work` paths inside bwrap and host paths when bwrap=False.
    fake_cli = tmp_path / "fake_codex_cli.py"
    fake_cli.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, sys\n"
        "argv = sys.argv[1:]\n"
        "out_p = pathlib.Path(argv[argv.index('--output-last-message') + 1])\n"
        "out_p.write_text(json.dumps({'scientific_rationale': os.getcwd(), 'patches': []}), encoding='utf-8')\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 10, 'cached_input_tokens': 0, 'output_tokens': 5}}))\n"
        "print(json.dumps({'cwd': os.getcwd(), 'argv': argv}), file=sys.stderr)\n",
        encoding="utf-8",
    )
    fake_cli.chmod(0o755)
    for use_bwrap in (True, False):
        sb = tmp_path / f"invoke_{use_bwrap}"
        sb.mkdir()
        (sb / "patch_schema.json").write_text("{}", encoding="utf-8")
        (sb / "instructions.txt").write_text("test", encoding="utf-8")
        prop = bridge.IsolatedGPTTheoryProposer(
            arm="FullHegel",
            mode="live",
            executable=str(fake_cli),
            use_bwrap_isolation=use_bwrap,
            allow_unisolated_live_for_test=not use_bwrap,
        )
        res = prop._invoke_codex_sandbox(sandbox_dir=sb, stdin_payload="{}")
        assert res.returncode == 0, res.stderr
        assert json.loads(res.response)["scientific_rationale"] == (
            "/home/hegel-codex/work" if use_bwrap else str(sb)
        )
        meta_line = [ln for ln in res.stderr.splitlines() if ln.startswith('{"cwd":')][-1]
        meta = json.loads(meta_line)
        expected_dir = "/home/hegel-codex/work" if use_bwrap else str(sb)
        assert meta["cwd"] == expected_dir
        assert meta["argv"][meta["argv"].index("-C") + 1] == expected_dir
        assert meta["argv"][meta["argv"].index("--output-schema") + 1] == f"{expected_dir}/patch_schema.json"
        assert meta["argv"][meta["argv"].index("--output-last-message") + 1] == f"{expected_dir}/last_message.json"


def test_r4_debt_bounded_and_trimmed_before_donors_and_id_invariant() -> None:
    """Cross-domain epistemic debt is bounded up front, trimmed BEFORE donor nodes on overflow, and ID-renaming invariant."""
    th, obs, diag, blanket = _build_synthetic_45_domain_theory()
    # Inject 30 stale cross-domain persistent debt entries + 1 current-domain entry.
    th.persistent_epistemic_debt = [
        {"kind": "explanation", "domain": f"d_{i:02d}", "evidence_id": f"ev_{i:02d}", "step_index": i, "status": "unresolved", "note": "x" * 160}
        for i in range(30)
    ] + [
        {"kind": "explanation", "domain": obs.domain, "evidence_id": obs.evidence_id, "step_index": obs.step_index, "status": "unresolved", "note": "cur_debt"}
    ]
    ops = bridge.allowed_operations_for_engine_arm("FullHegel", allow_concept_invention=True)

    # 1. Up-front cap bounds persistent_epistemic_debt to current-domain + at most 4 cross-domain items.
    ctx_15k = bridge.build_public_proposer_context(
        public_state=th, obs=obs, diagnosis=diag, blanket=blanket,
        allowed_operations=ops, allow_concept_invention=True, dialectical_context=True,
        generation_context=True, u4_empowered_context=True,
        context_policy_version="u5_bounded_prefix_v1", proposal_context_token_budget=15000,
    )
    pdebt = ctx_15k["persistent_epistemic_debt"]
    assert any(d["domain"] == obs.domain for d in pdebt)
    assert sum(1 for d in pdebt if d["domain"] != obs.domain) <= 4
    assert len(pdebt) <= 5

    # 2. On tight overflow, `trim_cross_domain_epistemic_debt` runs right after archived nodes & BEFORE trimming donors,
    #    while preserving current-domain debt!
    ctx_6500 = bridge.build_public_proposer_context(
        public_state=th, obs=obs, diagnosis=diag, blanket=blanket,
        allowed_operations=ops, allow_concept_invention=True, dialectical_context=True,
        generation_context=True, u4_empowered_context=True,
        context_policy_version="u5_bounded_prefix_v1", proposal_context_token_budget=6500,
    )
    acts_6500 = ctx_6500["context_selection_manifest"]["overflow_actions"]
    assert acts_6500[0] == "drop_u4_archived_living_tree_nodes"
    assert acts_6500[1] == "trim_cross_domain_epistemic_debt"
    assert [d["domain"] for d in ctx_6500["persistent_epistemic_debt"]] == [obs.domain]
    assert len(ctx_6500["routing_hints"]["cross_domain_donor_node_ids"]) > 0
    ctx_4000 = bridge.build_public_proposer_context(
        public_state=th, obs=obs, diagnosis=diag, blanket=blanket,
        allowed_operations=ops, allow_concept_invention=True, dialectical_context=True,
        generation_context=True, u4_empowered_context=True,
        context_policy_version="u5_bounded_prefix_v1", proposal_context_token_budget=4000,
    )
    acts_4000 = ctx_4000["context_selection_manifest"]["overflow_actions"]
    assert acts_4000.index("trim_cross_domain_epistemic_debt") < acts_4000.index("trim_lower_priority_donor_nodes")

    # 3. ID-renaming invariance with populated persistent debt: order-reversing rename preserves exact selected indices!
    dom_map = {f"d_{i:02d}": (f"zzz_dom_{944 - i:03d}" if i % 2 == 0 else f"aaa_dom_{100 - i:03d}") for i in range(45)}
    node_map = {f"nd_{i:02d}": f"rev_nd_{944 - i:03d}" for i in range(45)}
    ev_map = {f"ev_{i:02d}": f"rev_ev_{944 - i:03d}" for i in range(45)}
    wh_map = {f"wh_{i:02d}": f"rev_wh_{900 - i:03d}" for i in range(26)}
    th_ren, obs_ren, diag_ren, blanket_ren = _build_synthetic_45_domain_theory(
        domain_id_fn=lambda i: dom_map[f"d_{i:02d}"],
        node_id_fn=lambda i: node_map[f"nd_{i:02d}"],
        evidence_id_fn=lambda i: ev_map[f"ev_{i:02d}"],
        wormhole_id_fn=lambda i: wh_map[f"wh_{i:02d}"],
    )
    th_ren.persistent_epistemic_debt = [
        {**d, "domain": dom_map[d["domain"]], "evidence_id": ev_map.get(d["evidence_id"], obs_ren.evidence_id)}
        for d in th.persistent_epistemic_debt
    ]
    ctx_ren = bridge.build_public_proposer_context(
        public_state=th_ren, obs=obs_ren, diagnosis=diag_ren, blanket=blanket_ren,
        allowed_operations=ops, allow_concept_invention=True, dialectical_context=True,
        generation_context=True, u4_empowered_context=True,
        context_policy_version="u5_bounded_prefix_v1", proposal_context_token_budget=15000,
    )
    orig_steps = [d["step_index"] for d in ctx_15k["persistent_epistemic_debt"]]
    ren_steps = [d["step_index"] for d in ctx_ren["persistent_epistemic_debt"]]
    assert ren_steps == orig_steps
    assert [dom_map[d["domain"]] for d in ctx_15k["persistent_epistemic_debt"]] == [
        d["domain"] for d in ctx_ren["persistent_epistemic_debt"]
    ]


def test_r4_p1_01_host_router_sees_host_sandbox_while_guest_bwrap_sees_fixed_work(tmp_path: Path) -> None:
    """`R4-P1-01`: host router receives host `sandbox_dir` on `-C`, while `bwrap` rewrites args to `/home/hegel-codex/work`."""
    from hegel_machine.cognition.m11_os_isolation import BwrapCodexIsolationWrapper

    sbox = tmp_path / "sb_host_router"
    sbox.mkdir()
    wrapper = BwrapCodexIsolationWrapper(
        sbox,
        codex_real_bin="/usr/bin/python3",
        discover_runtime=False,
        guest_sandbox_dir=BwrapCodexIsolationWrapper.DEFAULT_GUEST_SANDBOX_DIR,
    )
    host_args = [
        "-a", "never", "exec", "-C", str(sbox),
        "--output-schema", str(sbox / "patch_schema.json"),
        "--output-last-message", str(sbox / "last_message.json"),
        "-c", f"model_instructions_file={json.dumps(str(sbox / 'instructions.txt'))}",
        "--model", "gpt-6.2-sol", "-",
    ]
    rewritten = wrapper.rewrite_args_for_guest(host_args)
    assert rewritten[rewritten.index("-C") + 1] == "/home/hegel-codex/work"
    assert rewritten[rewritten.index("--output-schema") + 1] == "/home/hegel-codex/work/patch_schema.json"
    assert rewritten[rewritten.index("--output-last-message") + 1] == "/home/hegel-codex/work/last_message.json"
    assert f'model_instructions_file="/home/hegel-codex/work/instructions.txt"' in rewritten

    # Verify a fake router receives the HOST sandbox_dir on `-C`, while the wrapped executable inside bwrap receives `/home/hegel-codex/work`!
    router_log = tmp_path / "router_seen_argv.json"
    fake_router = tmp_path / "fake_router.py"
    fake_router.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, subprocess, sys\n"
        f"pathlib.Path({str(router_log)!r}).write_text(json.dumps(sys.argv[1:]), encoding='utf-8')\n"
        "real_bin = os.environ['CODEX_REAL_BIN']\n"
        "sys.exit(subprocess.run([real_bin, *sys.argv[1:]], check=False).returncode)\n",
        encoding="utf-8",
    )
    fake_router.chmod(0o755)
    fake_cli = tmp_path / "fake_cli_inside_bwrap.py"
    fake_cli.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, sys\n"
        "argv = sys.argv[1:]\n"
        "out_p = pathlib.Path(argv[argv.index('--output-last-message') + 1])\n"
        "out_p.write_text(json.dumps({'cwd': os.getcwd(), 'c_arg': argv[argv.index('-C') + 1]}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    fake_cli.chmod(0o755)
    routed_wrap = BwrapCodexIsolationWrapper(
        sbox,
        codex_real_bin=str(fake_cli),
        routed_codex_script=str(fake_router),
        discover_runtime=False,
        guest_sandbox_dir=BwrapCodexIsolationWrapper.DEFAULT_GUEST_SANDBOX_DIR,
    )
    acct_dir = tmp_path / "acct_home"
    acct_dir.mkdir()
    (acct_dir / "auth.json").write_text("{}", encoding="utf-8")
    with routed_wrap.routed_launcher_context() as (launcher_path, host_cmd_prefix):
        import os
        import subprocess
        cp = subprocess.run(
            [*host_cmd_prefix, *host_args],
            env={**os.environ, "CODEX_REAL_BIN": str(launcher_path), "CODEX_HOME": str(acct_dir)},
            capture_output=True, text=True, check=False,
        )
    assert cp.returncode == 0, cp.stderr
    router_seen = json.loads(router_log.read_text(encoding="utf-8"))
    assert router_seen[router_seen.index("-C") + 1] == str(sbox)
    guest_seen = json.loads((sbox / "last_message.json").read_text(encoding="utf-8"))
    assert guest_seen == {"cwd": "/home/hegel-codex/work", "c_arg": "/home/hegel-codex/work"}


def test_r4_p1_02_and_p2_01_p2_02_engine_debt_id_invariance_wormholes_and_append_only_prefix() -> None:
    """Closures for `R4-P1-02` (9 same-domain engine debts), `R4-P2-01` (25-entry append-only), and `R4-P2-02` (wormhole lists)."""
    # 1. `R4-P1-02`: 9 same-domain engine-shaped persistent debts (`debt_id`, `evidence_refs`, `reason`) -> reversing IDs keeps IDENTICAL steps (8..1)!
    def _build_9_debt_case(rev: bool) -> dict[str, Any]:
        th = GlobalTheoryState()
        dom = "z_dom" if rev else "a_dom"
        nd = TheoryNode(node_id="z_nd" if rev else "a_nd", domain=dom, layer_role="mid_mechanism", claim="c", basis_terms=["1", "x"], weights=[1.0, 2.0])
        th.upsert_node(nd)
        eids = [f"ev_{8 - i:02d}" if rev else f"ev_{i:02d}" for i in range(9)]
        debts = []
        for i in range(9):
            ob = WorldObservation(eids[i], i, dom, ("x",), ((float(i) + 0.5,),), (1.0 + 2.0 * (float(i) + 0.5),), 0.1)
            th.append_observation(ob)
            debts.append({
                "debt_id": f"debt:{dom}:{eids[i]}",
                "kind": "explanation_debt",
                "domain": dom,
                "evidence_refs": [eids[i]],
                "residual_rmse": 0.25,
                "reason": f"mismatch on {dom} {eids[i]}",
                "status": "open",
            })
        th.persistent_epistemic_debt = list(reversed(debts)) if rev else list(debts)
        cur_obs = WorldObservation("ev_cur", 9, dom, ("x",), ((10.0,),), (21.0,), 0.1)
        diag = ConflictDiagnosis(dom, cur_obs.evidence_id, "residual_exceeds_tolerance", 0.5, 0.1, [nd.node_id], ["Generalize"])
        blk = RevisionBlanketResult(cur_obs.evidence_id, [nd.node_id], [nd.node_id], [nd.node_id], [], [], [], False)
        ctx = bridge.build_public_proposer_context(
            public_state=th, obs=cur_obs, diagnosis=diag, blanket=blk,
            allowed_operations=bridge.allowed_operations_for_engine_arm("FullHegel", allow_concept_invention=True),
            allow_concept_invention=True, dialectical_context=True, generation_context=True, u4_empowered_context=True,
            context_policy_version="u5_bounded_prefix_v1", proposal_context_token_budget=15000,
        )
        eid_to_step = {eids[i]: i for i in range(9)}
        return {"steps": [eid_to_step[d["evidence_refs"][0]] for d in ctx["persistent_epistemic_debt"]], "ctx": ctx}

    fwd = _build_9_debt_case(rev=False)
    rev = _build_9_debt_case(rev=True)
    assert fwd["steps"] == list(range(8, 0, -1))
    assert rev["steps"] == fwd["steps"]

    # 2. `R4-P2-01`: 25 historical entries fit inside 15000 budget with `overflow_applied=False` and ZERO silent eviction of step 0!
    th25 = GlobalTheoryState()
    for i in range(25):
        ob = WorldObservation(f"e25_{i:02d}", i, f"dm_{i:02d}", ("x",), ((float(i),), (float(i) + 0.5,)), (float(i), float(i) + 1.0), 0.1)
        th25.append_observation(ob)
    obs25 = WorldObservation("e25_25", 25, "dm_25", ("x",), ((25.0,),), (25.0,), 0.1)
    d25 = ConflictDiagnosis("dm_25", "e25_25", "unexplained_domain", 1.0, 0.1, [], ["Specialize"])
    b25 = RevisionBlanketResult("e25_25", [], [], [], [], [], [], False)
    ctx25 = bridge.build_public_proposer_context(
        public_state=th25, obs=obs25, diagnosis=d25, blanket=b25,
        allowed_operations=bridge.allowed_operations_for_engine_arm("FullHegel", allow_concept_invention=True),
        allow_concept_invention=True, dialectical_context=True, generation_context=True, u4_empowered_context=True,
        context_policy_version="u5_bounded_prefix_v1", proposal_context_token_budget=15000,
    )
    assert ctx25["context_selection_manifest"]["overflow_applied"] is False
    assert [e["step_index"] for e in ctx25["historical_prefix_summary"]] == list(range(25))

    # 3. `R4-P2-02`: `candidate_wormhole_ids` filtered to selected wormholes AND current-touching wormhole debt preserved across Step 1B & Step 4B!
    th_w, obs_w, diag_w, blk_w = _build_synthetic_45_domain_theory()
    # Find a wormhole touching current domain `nd_44` and an excluded wormhole far away.
    cur_wh_id = next(
        wid for wid, wh in th_w.wormholes.items()
        if wh.source_node_id == "nd_44" or wh.target_node_id == "nd_44"
    )
    th_w.persistent_epistemic_debt = [
        {"debt_id": "debt:abstraction:111111111111", "kind": "abstraction_debt", "candidate_wormhole_ids": [cur_wh_id, "wh_nonexistent_unselected"], "status": "open"},
        {"debt_id": "debt:abstraction:222222222222", "kind": "abstraction_debt", "candidate_wormhole_ids": ["wh_nonexistent_unselected"], "status": "open"},
        {"debt_id": "debt:cross:00", "kind": "explanation_debt", "domain": "d_00", "evidence_refs": ["ev_00"], "status": "open"},
    ]
    ctx_w = bridge.build_public_proposer_context(
        public_state=th_w, obs=obs_w, diagnosis=diag_w, blanket=blk_w,
        allowed_operations=bridge.allowed_operations_for_engine_arm("FullHegel", allow_concept_invention=True),
        allow_concept_invention=True, dialectical_context=True, generation_context=True, u4_empowered_context=True,
        context_policy_version="u5_bounded_prefix_v1", proposal_context_token_budget=1800,
    )
    # Current-touching abstraction debt survives Step 1B AND Step 4B with unselected wormhole pruned; cross-domain debt is dropped!
    surv = ctx_w["persistent_epistemic_debt"]
    assert len(surv) == 1
    assert surv[0]["candidate_wormhole_ids"] == [cur_wh_id]

    # 4. `R4-P2-02` Step-4 pruning: mixed wormhole debt `['cur_wh', 'distant_wh']` drops `distant_wh` once Step 4 evicts it!
    distant_wh_id = next(
        wid for wid, wh in th_w.wormholes.items()
        if wh.source_node_id != "nd_44" and wh.target_node_id != "nd_44"
    )
    th_w.persistent_epistemic_debt = [
        {"debt_id": "debt:abstraction:333333333333", "kind": "abstraction_debt", "candidate_wormhole_ids": [cur_wh_id, distant_wh_id], "status": "open"},
    ]
    ctx_w4k = bridge.build_public_proposer_context(
        public_state=th_w, obs=obs_w, diagnosis=diag_w, blanket=blk_w,
        allowed_operations=bridge.allowed_operations_for_engine_arm("FullHegel", allow_concept_invention=True),
        allow_concept_invention=True, dialectical_context=True, generation_context=True, u4_empowered_context=True,
        context_policy_version="u5_bounded_prefix_v1", proposal_context_token_budget=4000,
    )
    sel_wh_4k = set(ctx_w4k["context_selection_manifest"]["selected_wormhole_ids"])
    assert cur_wh_id in sel_wh_4k
    for d_it in ctx_w4k["persistent_epistemic_debt"]:
        for wid_ref in d_it.get("candidate_wormhole_ids", ()):
            assert wid_ref in sel_wh_4k

    # 5. `R4-P1-02` concept-ID length invariance: renaming `c_sat_1d` (8 chars) -> 56-char name keeps IDENTICAL donor selection & overflow actions!
    th_c1, obs_c1, diag_c1, blk_c1 = _build_synthetic_45_domain_theory()
    th_c2, obs_c2, diag_c2, blk_c2 = _build_synthetic_45_domain_theory()
    long_cid = "c_" + "very_long_renamed_scientific_concept_identifier_" + "999999"
    assert len(long_cid) == 56
    old_c = th_c2.active_concept_index()["c_sat_1d"]
    th_c2.nodes = {
        nid: replace(
            nd,
            basis_terms=[t.replace("c_sat_1d", long_cid) for t in nd.basis_terms],
            metadata=json.loads(json.dumps(nd.metadata).replace("c_sat_1d", long_cid)),
            claim=nd.claim.replace("c_sat_1d", long_cid),
        )
        for nid, nd in th_c2.nodes.items()
    }
    for budget_c in (6500, 13837):
        c_short = bridge.build_public_proposer_context(
            public_state=th_c1, obs=obs_c1, diagnosis=diag_c1, blanket=blk_c1,
            allowed_operations=bridge.allowed_operations_for_engine_arm("FullHegel", allow_concept_invention=True),
            allow_concept_invention=True, dialectical_context=True, generation_context=True, u4_empowered_context=True,
            context_policy_version="u5_bounded_prefix_v1", proposal_context_token_budget=budget_c,
        )
        c_long = bridge.build_public_proposer_context(
            public_state=th_c2, obs=obs_c2, diagnosis=diag_c2, blanket=blk_c2,
            allowed_operations=bridge.allowed_operations_for_engine_arm("FullHegel", allow_concept_invention=True),
            allow_concept_invention=True, dialectical_context=True, generation_context=True, u4_empowered_context=True,
            context_policy_version="u5_bounded_prefix_v1", proposal_context_token_budget=budget_c,
        )
        assert c_short["context_selection_manifest"]["selected_node_ids"] == c_long["context_selection_manifest"]["selected_node_ids"]
        assert c_short["context_selection_manifest"]["overflow_actions"] == c_long["context_selection_manifest"]["overflow_actions"]
