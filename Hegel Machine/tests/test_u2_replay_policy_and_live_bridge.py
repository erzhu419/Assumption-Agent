"""Stage U2 Track B Test Suite (`test_u2_replay_policy_and_live_bridge.py`).

Covers:
  1. Legacy `m12_replay_config_v3` & `decision_state_digest` invariance when `concept_evolution_enabled=False`
     and `active_concept_index()` is empty.
  2. `m12_replay_config_v4` and dynamic `active_concept_index_digest` binding in `ExactCounterfactualReplayKernel`
     (mutating `concept_evolution_enabled`, `concept_refutation_cascade_enabled`, or `ConceptContract` versions
     triggers strict replay cache miss; exact match restores cleanly).
  3. `PolicyGuidedRevisionEngine` (`v2` 24-D & `v3` 30-D `LearnedRevisionPolicy`) compatibility with U2
     `concept_evolution_enabled` and `InventOperator` dispatch.
  4. `m11_live_llm_bridge` U2.3 strict `patch_schema.json` (`concept_spec`), `_matches_output_schema`,
     `_normalize_raw_patch_dict` -> `ConceptContract` round-trip (1st-order & 2nd-order `dependency_concept_versions`),
     `build_public_proposer_context` (`active_concepts` / `active_wormholes`), and `IsolatedGPTTheoryProposer` sandbox isolation.
  5. Neutral-ID zero-leakage world suites (`u2w_00..u2w_31`, `u2live_00..u2live_31`) and multi-worker
     `run_u2_parallel_cli_suite(..., transport_mode="mock", workers=4)` end-to-end conservation & `SHA256SUMS.txt` verification.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hegel_machine.cognition.m11_benchmark_worlds import build_canonical_dialectical_world
from hegel_machine.cognition.m11_contracts import (
    M11_ACTION_SPACE,
    ConceptContract,
    GeneralizedWormhole,
    RevisionBlanketResult,
)
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
from hegel_machine.cognition.m11_live_llm_bridge import (
    M11_3_DEV_ARMS,
    IsolatedGPTTheoryProposer,
    _matches_output_schema,
    _normalize_raw_patch_dict,
    allowed_operations_for_engine_arm,
    build_patch_output_json_schema,
    build_public_proposer_context,
    resolve_m11_3_arm_spec,
)
from hegel_machine.cognition.m11_revision_blanket import ConflictDiagnosis
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState
from hegel_machine.cognition.m12_replay_kernel import (
    REPLAY_CONFIG_SCHEMA_VERSION,
    REPLAY_CONFIG_SCHEMA_VERSION_V4,
    ExactCounterfactualReplayKernel,
    TrajectoryRecorder,
    compute_decision_state_digest,
    extract_dynamic_decision_context,
    extract_engine_replay_config,
    normalize_replay_execution_config,
)
from hegel_machine.cognition.m12_revision_policy import (
    POLICY_OPERATOR_FAMILIES,
    PUBLIC_BASE_FEATURE_NAMES,
    U1_POLICY_FEATURE_NAMES,
    LearnedRevisionPolicy,
    PolicyGuidedRevisionEngine,
    generate_proposals_for_family,
)
from run_u2_wormhole_concept_validation import (
    U2_LIVE_ARMS,
    assert_u2_neutral_public_ids,
    build_u2_live_32_world_suite,
    build_u2_zero_token_32_world_suite,
    run_u2_parallel_cli_suite,
)


def _empty_blanket() -> RevisionBlanketResult:
    return RevisionBlanketResult(
        conflict_evidence_id="ev_0",
        b_edit_nodes=[],
        b_verify_nodes=[],
        b_inspect_nodes=[],
        b_boundary_nodes=[],
        obligations_to_reverify=[],
        obligations_certificate_reused=[],
        expanded_to_global=False,
    )


def _sample_concept_contract(*, cid: str = "concept_sat_0", version: int = 1, dep: dict[str, int] | None = None) -> ConceptContract:
    if dep:
        parent_cid = next(iter(dep.keys()))
        return ConceptContract(
            concept_id=cid,
            version=version,
            input_roles=("__a0", "__a1"),
            output_role="y",
            body_ir=f"p0 * {parent_cid}(__a0) + p1 * {parent_cid}(__a0) * __a1",
            parameter_names=("p0", "p1"),
            parameter_values={"p0": 1.15, "p1": 0.85},
            parameter_constraints={"p0": (-20.0, 20.0), "p1": (-20.0, 20.0)},
            dependency_concept_versions=dict(dep),
            applicability_guard=({"field": "__a0", "op": ">=", "value": 0.0},),
            preservation_contract={"mode": "second_order_composition"},
            source_evidence_ids=("ev_0", "ev_2"),
            source_wormhole_ids=("wh_0",),
            verification_receipt_ids=("rcpt_0",),
            epistemic_status="active",
        )
    return ConceptContract(
        concept_id=cid,
        version=version,
        input_roles=("__a0",),
        output_role="y",
        body_ir="(p0 * __a0) / (1.0 + p1 * __a0)",
        parameter_names=("p0", "p1"),
        parameter_values={"p0": 3.2, "p1": 1.1},
        parameter_constraints={"p0": (0.01, 50.0), "p1": (0.01, 50.0)},
        dependency_concept_versions={},
        applicability_guard=({"field": "__a0", "op": ">=", "value": 0.0},),
        preservation_contract={"mode": "wormhole_quotient"},
        source_evidence_ids=("ev_0", "ev_1"),
        source_wormhole_ids=("wh_0",),
        verification_receipt_ids=("rcpt_0",),
        epistemic_status="active",
    )


def test_u2_replay_config_legacy_invariance_and_v4_concept_binding() -> None:
    """Default engine emits `m12_replay_config_v3`; enabling U2 concept evolution upgrades to `v4` and binds digest."""
    default_eng = DialecticalRevisionEngine(arm="FullHegel", use_blanket=True)
    cfg_default = extract_engine_replay_config(default_eng)
    assert cfg_default["config_schema_version"] == REPLAY_CONFIG_SCHEMA_VERSION
    assert cfg_default["config_supported_for_exact_replay"] is True

    # Contradictory explicit v3 header + U2 extension key must fail closed
    cfg_bad_v3 = normalize_replay_execution_config({**cfg_default, "concept_evolution_enabled": True})
    assert cfg_bad_v3["config_supported_for_exact_replay"] is False

    base_no_ver = {k: v for k, v in cfg_default.items() if k != "config_schema_version"}
    cfg_u2_full = normalize_replay_execution_config(
        {
            **base_no_ver,
            "concept_evolution_enabled": True,
            "concept_refutation_cascade_enabled": True,
        }
    )
    cfg_u2_nocascade = normalize_replay_execution_config(
        {
            **base_no_ver,
            "concept_evolution_enabled": True,
            "concept_refutation_cascade_enabled": False,
        }
    )
    assert cfg_u2_full["config_schema_version"] == REPLAY_CONFIG_SCHEMA_VERSION_V4
    assert cfg_u2_nocascade["config_schema_version"] == REPLAY_CONFIG_SCHEMA_VERSION_V4
    assert cfg_u2_full["config_supported_for_exact_replay"] is True
    assert cfg_u2_nocascade["config_supported_for_exact_replay"] is True
    assert cfg_u2_full != cfg_u2_nocascade


def test_u2_decision_state_digest_and_exact_replay_bind_concept_versions() -> None:
    """Registering or bumping a `ConceptContract` changes `decision_state_digest` and invalidates stale replay hits."""
    world = build_canonical_dialectical_world(seed=42)
    obs0, obs1 = world.observations[0], world.observations[1]

    th_empty = GlobalTheoryState()
    assert th_empty.active_concept_index_digest() == ""
    legacy_dig = compute_decision_state_digest(th_empty, obs0, extra_decision_context=None)
    ctx_empty = extract_dynamic_decision_context(None, th_empty)
    assert ctx_empty == {}
    assert compute_decision_state_digest(th_empty, obs0, extra_decision_context=ctx_empty) == legacy_dig

    th_c_v1 = GlobalTheoryState()
    th_c_v1.register_concept_node(_sample_concept_contract(cid="concept_sat_0", version=1))
    assert th_c_v1.active_concept_index_digest() != ""
    ctx_v1 = extract_dynamic_decision_context(None, th_c_v1)
    assert ctx_v1["active_concept_index_digest"] == th_c_v1.active_concept_index_digest()
    dig_v1 = compute_decision_state_digest(th_c_v1, obs0, extra_decision_context=ctx_v1)
    assert dig_v1 != legacy_dig

    th_c_v2 = th_c_v1.clone()
    c_v2 = _sample_concept_contract(cid="concept_sat_0", version=2)
    th_c_v2.revise_concept_version("concept_sat_0", c_v2)
    dig_v2 = compute_decision_state_digest(th_c_v2, obs0)
    assert dig_v2 != dig_v1

    # Record a real step on `th_rec` and verify ExactCounterfactualReplayKernel misses when concept state or U2 flag mutates
    eng = DialecticalRevisionEngine(arm="FullHegel", use_blanket=True)
    recorder = TrajectoryRecorder(store_post_snapshots=True)
    th_rec = GlobalTheoryState()
    recorder.run_step(eng, th_rec, obs0)
    pre_th_step1 = th_rec.clone()
    rep1 = recorder.run_step(eng, th_rec, obs1)
    rec1 = recorder.steps[-1]
    kernel = ExactCounterfactualReplayKernel(steps=[rec1])

    # Exact match hits
    th_hit = pre_th_step1.clone()
    out_hit = kernel.replay_step(
        th_hit,
        obs1,
        rep1.chosen_action,
        execution_config=rec1.execution_config,
        engine_or_wrapper=eng,
    )
    assert out_hit.executed is True
    assert out_hit.source == "verified_exact_transition"

    # Mutating `concept_evolution_enabled` -> strict config miss
    th_miss_cfg = pre_th_step1.clone()
    rec1_no_ver = {k: v for k, v in rec1.execution_config.items() if k != "config_schema_version"}
    cfg_mut = normalize_replay_execution_config({**rec1_no_ver, "concept_evolution_enabled": True})
    assert cfg_mut["config_supported_for_exact_replay"] is True
    out_miss_cfg = kernel.replay_step(
        th_miss_cfg,
        obs1,
        rep1.chosen_action,
        execution_config=cfg_mut,
    )
    assert out_miss_cfg.executed is False
    assert out_miss_cfg.source == "unknown_unrecorded"

    # Injecting an active concept into `GlobalTheoryState` -> strict `decision_state_digest` miss
    th_miss_concept = pre_th_step1.clone()
    th_miss_concept.register_concept_node(_sample_concept_contract(cid="concept_sat_0", version=1))
    out_miss_concept = kernel.replay_step(
        th_miss_concept,
        obs1,
        rep1.chosen_action,
        execution_config=rec1.execution_config,
    )
    assert out_miss_concept.executed is False
    assert out_miss_concept.source == "unknown_unrecorded"


def test_u2_policy_guided_engine_and_invent_operator_compatibility() -> None:
    """`LearnedRevisionPolicy` (`v2` 24-D and `v3` 30-D) + `PolicyGuidedRevisionEngine` remain drift-free with concepts."""
    world = build_canonical_dialectical_world(seed=42)
    eng = DialecticalRevisionEngine(arm="FullHegel", use_blanket=True)
    th = GlobalTheoryState()
    eng.hegel_step(th, world.observations[0])
    th.register_concept_node(_sample_concept_contract(cid="concept_sat_0", version=1))

    for feat_names in (PUBLIC_BASE_FEATURE_NAMES, U1_POLICY_FEATURE_NAMES):
        n_feat = len(feat_names)
        zero_w = {fam: [0.0] * (n_feat + 1) for fam in POLICY_OPERATOR_FAMILIES}
        pol = LearnedRevisionPolicy(
            operator_families=POLICY_OPERATOR_FAMILIES,
            feature_names=feat_names,
            feature_mean=[0.0] * n_feat,
            feature_std=[1.0] * n_feat,
            pass_weights=zero_w,
            advantage_weights=zero_w,
            cost_weights=zero_w,
        )
        wrapper = PolicyGuidedRevisionEngine(base_engine=eng, mode="learned", learned_policy=pol, top_k_families=2)
        exp_ctx = wrapper.export_decision_context(th)
        assert exp_ctx["active_concept_index_digest"] == th.active_concept_index_digest()
        rep = wrapper.hegel_step(th.clone(), world.observations[1])
        assert rep.chosen_action in M11_ACTION_SPACE

    # Verify `generate_proposals_for_family(..., "InventOperator")` is safe when engine has/lacks concept hook
    diag = ConflictDiagnosis(conflict_kind="none", residual_rmse=0.01, tolerance=0.05, explanation_path=[])
    props_disabled = generate_proposals_for_family(eng, "InventOperator", th, world.observations[1], diag, 0.05)
    assert isinstance(props_disabled, list)


def test_u2_live_bridge_schema_normalization_and_sandbox_isolation() -> None:
    """Verify legacy M11.3 bridge invariance and U2.3 strict `concept_spec` schema + mock sandbox execution."""
    # 1. Legacy M11.3 arms and default schema MUST exclude `InventOperator` and `concept_spec`
    for arm_label in M11_3_DEV_ARMS:
        spec = resolve_m11_3_arm_spec(arm_label)
        assert "InventOperator" not in spec["allowed_operations"]
    assert "InventOperator" not in allowed_operations_for_engine_arm("FullHegel", allow_concept_invention=False)
    assert "InventOperator" in allowed_operations_for_engine_arm("FullHegel", allow_concept_invention=True)

    legacy_schema = build_patch_output_json_schema(("LocalRefit", "Generalize"), allow_concept_invention=False)
    legacy_item_props = legacy_schema["properties"]["patches"]["items"]["properties"]
    assert "concept_spec" not in legacy_item_props

    # 2. U2.3 strict schema validates both `concept_spec: None` and 1st/2nd-order `concept_spec` objects
    u2_ops = allowed_operations_for_engine_arm("FullHegel", allow_concept_invention=True)
    u2_schema = build_patch_output_json_schema(u2_ops, allow_concept_invention=True)
    raw_payload = {
        "scientific_rationale": "Invent 1st-order saturation operator C_1 and 2nd-order C_2(C_1).",
        "patches": [
            {
                "operation": "InventOperator",
                "target_node_ids": [],
                "domain": "dom_0",
                "proposed_expression": "A * concept_sat_0(u_0) + c0",
                "linear_parameters": ["A", "c0"],
                "nonlinear_parameters": [],
                "parameter_constraints": [],
                "basis_terms": [],
                "proposed_guard": [{"field": "u_0", "op": ">=", "value": 0.0}],
                "requested_dependencies": [],
                "feature_role_map": [],
                "claim": "1st-order saturation kernel.",
                "falsifiable_predictions": [{"regime": "high_u", "expected_behavior": "asymptote"}],
                "concept_spec": {
                    "concept_id": "concept_sat_0",
                    "input_roles": ["__a0"],
                    "output_role": "y",
                    "body_ir": "(p0 * __a0) / (1.0 + p1 * __a0)",
                    "parameter_names": ["p0", "p1"],
                    "parameter_constraints": [
                        {"param": "p0", "low": 0.01, "high": 50.0},
                        {"param": "p1", "low": 0.01, "high": 50.0},
                    ],
                    "dependency_concept_versions": [],
                    "applicability_guard": [{"field": "__a0", "op": ">=", "value": 0.0}],
                },
            },
            {
                "operation": "InventOperator",
                "target_node_ids": [],
                "domain": "dom_2",
                "proposed_expression": "A * concept_comp_1(u_0, u_1)",
                "linear_parameters": ["A"],
                "nonlinear_parameters": [],
                "parameter_constraints": [],
                "basis_terms": [],
                "proposed_guard": None,
                "requested_dependencies": [],
                "feature_role_map": [],
                "claim": "2nd-order modulated kernel calling concept_sat_0.",
                "falsifiable_predictions": [],
                "concept_spec": {
                    "concept_id": "concept_comp_1",
                    "input_roles": ["__a0", "__a1"],
                    "output_role": "y",
                    "body_ir": "p0 * concept_sat_0(__a0) + p1 * concept_sat_0(__a0) * __a1",
                    "parameter_names": ["p0", "p1"],
                    "parameter_constraints": [
                        {"param": "p0", "low": -25.0, "high": 25.0},
                        {"param": "p1", "low": -25.0, "high": 25.0},
                    ],
                    "dependency_concept_versions": [{"concept_id": "concept_sat_0", "version": 1}],
                    "applicability_guard": None,
                },
            },
            {
                "operation": "Generalize",
                "target_node_ids": ["n_0"],
                "domain": "dom_0",
                "proposed_expression": "A * sin(om * u_0)",
                "linear_parameters": ["A"],
                "nonlinear_parameters": ["om"],
                "parameter_constraints": [{"param": "om", "low": 0.5, "high": 4.0}],
                "basis_terms": [],
                "proposed_guard": None,
                "requested_dependencies": [],
                "feature_role_map": [],
                "claim": "Ordinary non-concept generalization.",
                "falsifiable_predictions": [],
                "concept_spec": None,
            },
        ],
    }

    assert _matches_output_schema(raw_payload, u2_schema) is True
    base_sha = "a" * 64
    patch0 = _normalize_raw_patch_dict(raw_payload["patches"][0], base_sha, "dom_0")
    assert patch0.operation == "InventOperator"
    assert patch0.concept_spec is not None
    cc0 = ConceptContract.from_dict(patch0.concept_spec)
    assert cc0.concept_id == "concept_sat_0"
    assert cc0.parameter_constraints == {"p0": (0.01, 50.0), "p1": (0.01, 50.0)}

    patch1 = _normalize_raw_patch_dict(raw_payload["patches"][1], base_sha, "dom_2")
    assert patch1.concept_spec is not None
    cc1 = ConceptContract.from_dict(patch1.concept_spec)
    assert cc1.dependency_concept_versions == {"concept_sat_0": 1}

    patch2 = _normalize_raw_patch_dict(raw_payload["patches"][2], base_sha, "dom_0")
    assert patch2.concept_spec is None

    # 3. Verify `build_public_proposer_context` + `IsolatedGPTTheoryProposer` sandbox isolation
    obs0 = build_u2_live_32_world_suite(base_seed=20261215)[0].observations[0]
    th = GlobalTheoryState()
    c_node = th.register_concept_node(_sample_concept_contract(cid="concept_sat_0", version=1))
    th.wormholes["wh_test"] = GeneralizedWormhole(
        wormhole_id="wh_test",
        source_node_id=c_node.node_id,
        target_node_id="node_dom_1",
        morphism_kind="role_permutation",
        input_mapping={"v": "u"},
        epistemic_status="validated",
    )
    diag = ConflictDiagnosis(conflict_kind="missing_domain_theory", residual_rmse=1.5, tolerance=0.05, explanation_path=[])
    blanket = _empty_blanket()
    pub_ctx = build_public_proposer_context(
        public_state=th.clone(),
        obs=obs0,
        diagnosis=diag,
        blanket=blanket,
        allowed_operations=u2_ops,
        allow_concept_invention=True,
    )
    assert pub_ctx["schema_version"] == "u2_3_public_context_v3"
    assert len(pub_ctx["active_concepts"]) == 1
    assert pub_ctx["active_concepts"][0]["concept_id"] == "concept_sat_0"
    assert "concept_sat_0(__a0)" in pub_ctx["allowed_expression_grammar"]["active_callable_concepts"]
    assert len(pub_ctx["active_wormholes"]) == 1

    seen_sandbox_files: list[list[str]] = []

    def _mock_fn(sb_dir: Path, p_ctx: dict[str, Any]) -> dict[str, Any]:
        seen_sandbox_files.append(sorted(x.name for x in sb_dir.iterdir()))
        assert p_ctx["schema_version"] == "u2_3_public_context_v3"
        f_first = p_ctx["current_observation"]["feature_names"][0]
        dom_cur = p_ctx["current_observation"]["domain"]
        mock_patch = {
            "operation": "InventOperator",
            "target_node_ids": [],
            "domain": dom_cur,
            "proposed_expression": f"A * concept_mock_0({f_first})",
            "linear_parameters": ["A"],
            "nonlinear_parameters": [],
            "parameter_constraints": [],
            "basis_terms": [],
            "proposed_guard": None,
            "requested_dependencies": [],
            "feature_role_map": [],
            "claim": "Mock U2 concept invention.",
            "falsifiable_predictions": [],
            "concept_spec": {
                "concept_id": "concept_mock_0",
                "input_roles": ["__a0"],
                "output_role": "y",
                "body_ir": "p0 * __a0",
                "parameter_names": ["p0"],
                "parameter_constraints": [{"param": "p0", "low": -50.0, "high": 50.0}],
                "dependency_concept_versions": [],
                "applicability_guard": None,
            },
        }
        return {
            "patches": [mock_patch],
            "usage": {"prompt_tokens": 120, "cached_tokens": 40, "completion_tokens": 30},
        }

    proposer = IsolatedGPTTheoryProposer(
        arm="FullHegel",
        allowed_operations=u2_ops,
        allow_concept_invention=True,
        mode="mock",
        mock_response_fn=_mock_fn,
    )
    patches = proposer(th.clone(), obs0, diag, blanket)
    assert len(patches) == 1
    assert patches[0].operation == "InventOperator"
    assert patches[0].concept_spec is not None
    assert ConceptContract.from_dict(patches[0].concept_spec).concept_id == "concept_mock_0"
    assert len(seen_sandbox_files) == 1
    assert {"patch_schema.json", "instructions.txt", "public_context.json"} == set(seen_sandbox_files[0])
    assert proposer.call_receipts[-1].status == "ok"


def test_u2_world_suites_zero_leakage_and_determinism() -> None:
    """All 32 zero-token worlds (`u2w_00..u2w_31`) and 32 live worlds (`u2live_00..u2live_31`) are neutral & deterministic."""
    zt_a = build_u2_zero_token_32_world_suite(base_seed=20261130)
    zt_b = build_u2_zero_token_32_world_suite(base_seed=20261130)
    assert len(zt_a) == 32
    assert [w.world_id for w in zt_a] == [f"u2w_{i:02d}" for i in range(32)]
    for wa, wb in zip(zt_a, zt_b, strict=True):
        assert_u2_neutral_public_ids(wa)
        assert [o.observation_digest() for o in wa.observations] == [o.observation_digest() for o in wb.observations]

    lv_a = build_u2_live_32_world_suite(base_seed=20261215)
    lv_b = build_u2_live_32_world_suite(base_seed=20261215)
    assert len(lv_a) == 32
    assert [w.world_id for w in lv_a] == [f"u2live_{i:02d}" for i in range(32)]
    for wa, wb in zip(lv_a, lv_b, strict=True):
        assert_u2_neutral_public_ids(wa)
        assert [o.observation_digest() for o in wa.observations] == [o.observation_digest() for o in wb.observations]


@pytest.mark.skipif(
    not hasattr(DialecticalRevisionEngine, "_propose_concept_lift"),
    reason="Waiting for Track A DialecticalRevisionEngine concept_evolution_enabled integration",
)
def test_u2_mock_parallel_cli_end_to_end_smoke(tmp_path: Path) -> None:
    """Exercise `--mode mock_32cli` (`run_u2_parallel_cli_suite`) across 4 strata × 3 arms with `0` live paid calls."""
    all_live_worlds = build_u2_live_32_world_suite(base_seed=20261215)
    smoke4 = [all_live_worlds[0], all_live_worlds[8], all_live_worlds[16], all_live_worlds[24]]
    out_dir = tmp_path / "u2_mock_cli_smoke"

    summary = run_u2_parallel_cli_suite(
        out_dir=out_dir,
        transport_mode="mock",
        workers=4,
        worlds=smoke4,
    )
    assert summary["status"] == "completed"
    assert summary["n_worlds"] == 4
    assert summary["cost_conservation"]["conservation"]["conserved"] is True
    assert set(summary["by_arm"].keys()) == set(U2_LIVE_ARMS)
    for arm in U2_LIVE_ARMS:
        assert summary["by_arm"][arm]["completed_worlds"] == 4
        assert summary["by_arm"][arm]["historical_retention_mean"] == pytest.approx(1.0)
        assert summary["by_arm"][arm]["donor_corruptions_total"] == 0

    # Verify `Live_U2_Full` outperforms `Live_U1_5_FixedLanguage` on the 4-stratum mock smoke
    assert (
        summary["by_arm"]["Live_U2_Full"]["novel_ood_pass_rate_mean"]
        > summary["by_arm"]["Live_U1_5_FixedLanguage"]["novel_ood_pass_rate_mean"]
    )
    assert summary["by_arm"]["Live_U2_Full"]["active_concepts_total"] >= 3

    # Verify `SHA256SUMS.txt` integrity
    sums_txt = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(sums_txt) >= 15
    for line in sums_txt:
        expected_hex, rel_path = line.split("  ", 1)
        actual_hex = hashlib.sha256((out_dir / rel_path).read_bytes()).hexdigest()
        assert actual_hex == expected_hex


def test_u2_canary_allows_llm_authored_concept_name_but_blocks_host_and_oracle_leaks() -> None:
    """Autonomous LLM-authored `c_exp_saturation` in `active_concepts` must pass, while host/oracle leaks still fail."""
    import json
    import tempfile
    from hegel_machine.cognition.m11_live_llm_bridge import verify_sandbox_isolation

    def _make_sb(sb: Path, pub: dict[str, Any], instr: str = "clean instructions") -> None:
        (sb / "public_context.json").write_text(json.dumps(pub), encoding="utf-8")
        (sb / "patch_schema.json").write_text("{}", encoding="utf-8")
        (sb / "instructions.txt").write_text(instr, encoding="utf-8")

    # 1. LLM-authored `c_exp_saturation` echoed in `active_concepts` / `active_callable_concepts` -> PASS
    with tempfile.TemporaryDirectory(dir=tempfile.gettempdir(), prefix="hegel_u2_canary_ok_") as td:
        sb = Path(td)
        _make_sb(
            sb,
            {
                "schema_version": "u2_3_public_context_v3",
                "allowed_expression_grammar": {
                    "operators": ["+", "-"],
                    "functions": ["exp"],
                    "active_callable_concepts": ["c_exp_saturation(__a0)"],
                },
                "current_observation": {"evidence_id": "ev_1", "step_index": 1, "domain": "dom_0"},
                "historical_prefix_summary": [{"step_index": 0, "evidence_id": "ev_0", "domain": "dom_0"}],
                "active_concepts": [{"concept_id": "c_exp_saturation", "body_ir": "1.0 - exp(-__a0)"}],
                "active_theory_nodes": [{"node_id": "n_0", "claim": "Uses c_exp_saturation"}],
                "routing_hints": {"current_domain_active_node_ids": ["concept::c_exp_saturation@v1"]},
            },
        )
        verify_sandbox_isolation(sb, current_step_index=1)

    # 2. `exp_sat` leaked inside host-supplied `current_observation` -> MUST FAIL
    with tempfile.TemporaryDirectory(dir=tempfile.gettempdir(), prefix="hegel_u2_canary_host_") as td:
        sb = Path(td)
        _make_sb(
            sb,
            {
                "current_observation": {"evidence_id": "ev_exp_sat_1", "step_index": 1, "domain": "dom_0"},
                "historical_prefix_summary": [],
            },
        )
        with pytest.raises(AssertionError, match="Zero-leakage canary triggered"):
            verify_sandbox_isolation(sb, current_step_index=1)

    # 3. `exp_sat` leaked inside `instructions.txt` -> MUST FAIL
    with tempfile.TemporaryDirectory(dir=tempfile.gettempdir(), prefix="hegel_u2_canary_instr_") as td:
        sb = Path(td)
        _make_sb(
            sb,
            {"current_observation": {"evidence_id": "ev_1", "step_index": 1}, "historical_prefix_summary": []},
            instr="Hint: try exp_sat",
        )
        with pytest.raises(AssertionError, match="Zero-leakage canary triggered"):
            verify_sandbox_isolation(sb, current_step_index=1)

    # 4. System/oracle token (`oracle_audit_metadata`) even inside `active_concepts` -> MUST FAIL
    with tempfile.TemporaryDirectory(dir=tempfile.gettempdir(), prefix="hegel_u2_canary_sys_") as td:
        sb = Path(td)
        _make_sb(
            sb,
            {
                "current_observation": {"evidence_id": "ev_1", "step_index": 1},
                "historical_prefix_summary": [],
                "active_concepts": [{"concept_id": "oracle_audit_metadata", "body_ir": "__a0"}],
            },
        )
        with pytest.raises(AssertionError, match="Zero-leakage canary triggered"):
            verify_sandbox_isolation(sb, current_step_index=1)
