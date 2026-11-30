"""Stage U2.4 Track B tests (`test_u2_4_runner_and_bridge.py`).

Zero-token coverage of:
  1. U2.4 world suites: neutral IDs, determinism, seed-disjointness from every U2 suite, stratum structure
     (`u24_c` = 4 Early-Identifiable + 4 Late-Identifiable, `u24_d` = 4 false-commonality + 4 guarded split),
     and the Late-Identifiable identifiability audit (small-u data linear/bilinear within tolerance; the
     refutation batch breaks any single linear law).
  2. Bridge: host-only provenance stripping (`U24-G6`), opt-in `u2_4_public_context_v4` (validated vs candidate
     wormholes, epistemic debt, inspection scope, domain coverage) with byte-identical legacy schemas by default,
     neutral instructions free of canary / mechanism tokens, and sandbox isolation under the U2.4 canary set.
  3. `forensic_2x2`: strictly read-only on the sealed U2.3 bundle and `H00` reproduces the sealed metrics.
  4. Runner safety: sealed-output guard, Holm adjustment, paid-live gate.
  5. Track-A-dependent smokes (skipped only until the Track A engine contract lands): 4-arm `zero_token` smoke4
     and `mock_32cli` smoke4 (16 episodes) Call-UUID conservation + `SHA256SUMS.txt` + append-only resume.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hegel_machine.cognition.m11_contracts import ConceptContract, GeneralizedWormhole, RevisionBlanketResult  # noqa: E402
from hegel_machine.cognition.m11_live_llm_bridge import (  # noqa: E402
    HOST_OWNED_CONCEPT_SPEC_KEYS,
    IsolatedGPTTheoryProposer,
    _build_proposer_system_instructions,
    _normalize_raw_patch_dict,
    allowed_operations_for_engine_arm,
    build_public_proposer_context,
    strip_host_owned_provenance,
)
from hegel_machine.cognition.m11_revision_blanket import ConflictDiagnosis  # noqa: E402
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState  # noqa: E402

import run_u2_4_retrospective_dialectics as r24  # noqa: E402
import run_u2_wormhole_concept_validation as u2r  # noqa: E402

_TRACK_A_READY = r24.track_a_ready()
_needs_track_a = pytest.mark.skipif(not _TRACK_A_READY, reason="Waiting for Track A U2.4 engine contract")


def _digests(worlds: list[Any]) -> list[str]:
    return [o.observation_digest() for w in worlds for o in w.observations]


def _affine_rms(x_cols: list[np.ndarray], y: np.ndarray, *, bilinear: bool = False) -> float:
    feats = [np.ones_like(y), *x_cols]
    if bilinear:
        feats.append(x_cols[0] * x_cols[1])
    a_mat = np.column_stack(feats)
    coef, *_ = np.linalg.lstsq(a_mat, y, rcond=None)
    return float(np.sqrt(np.mean((a_mat @ coef - y) ** 2)))


def _check_sha256sums(out_dir: Path) -> int:
    lines = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
    for line in lines:
        digest, rel = line.split("  ", 1)
        assert hashlib.sha256((out_dir / rel).read_bytes()).hexdigest() == digest, rel
    return len(lines)


# ============================================================================
# 1. World suites
# ============================================================================


def test_u24_world_suites_neutral_deterministic_and_disjoint() -> None:
    zt_a = r24.build_u24_zero_token_32_world_suite()
    zt_b = r24.build_u24_zero_token_32_world_suite()
    lv = r24.build_u24_live_32_world_suite()
    assert [w.world_id for w in zt_a] == [f"u24z_{i:02d}" for i in range(32)]
    assert [w.world_id for w in lv] == [f"u24live_{i:02d}" for i in range(32)]
    assert _digests(zt_a) == _digests(zt_b)
    for w in (*zt_a, *lv):
        r24.assert_u24_neutral_public_ids(w)
        assert w.active_query_oracle is None
    prior = set(_digests(u2r.build_u2_zero_token_32_world_suite())) | set(_digests(u2r.build_u2_live_32_world_suite()))
    assert not set(_digests(zt_a)) & prior
    assert not set(_digests(lv)) & prior
    assert not set(_digests(zt_a)) & set(_digests(lv))

    for suite in (zt_a, lv):
        sub = [(w.oracle_audit_metadata["stratum"], w.oracle_audit_metadata["subcase"]) for w in suite]
        assert sub.count((r24.U24_STRATA[0], "sparse_roundtrip")) == 8
        assert sub.count((r24.U24_STRATA[1], "multitask_reuse")) == 8
        assert sub.count((r24.U24_STRATA[2], "early_identifiable")) == 4
        assert sub.count((r24.U24_STRATA[2], "late_identifiable")) == 4
        assert sub.count((r24.U24_STRATA[3], "false_commonality")) == 4
        assert sub.count((r24.U24_STRATA[3], "legitimate_guarded_split")) == 4

    smoke4 = r24.select_worlds(lv, "smoke4")
    assert [w.oracle_audit_metadata["subcase"] for w in smoke4] == [
        "sparse_roundtrip", "multitask_reuse", "late_identifiable", "false_commonality",
    ]
    assert len(r24.select_worlds(lv, "smoke8")) == 8
    with pytest.raises(ValueError):
        r24.select_worlds(lv, "u24live_99")


@pytest.mark.parametrize("suite_name", ["zero_token", "live"])
def test_u24_c_early_and_late_identifiable_structure(suite_name: str) -> None:
    suite = r24.build_u24_zero_token_32_world_suite() if suite_name == "zero_token" else r24.build_u24_live_32_world_suite()
    for w in suite:
        meta = w.oracle_audit_metadata
        if meta["stratum"] != r24.U24_STRATA[2]:
            continue
        obs = w.observations
        ref_step = int(meta["refutation_step"])
        assert meta["pre_refutation_step"] == ref_step - 1
        assert obs[ref_step].domain == "dom_0" and obs[ref_step].step_index == ref_step == len(obs) - 1
        probe_doms = {p.domain for p in w.heldout_probes}
        assert probe_doms == {"dom_1", "dom_2", "dom_3"}
        assert all(p.active_after_step == ref_step for p in w.heldout_probes)

        def driver(o: Any) -> np.ndarray:
            x = np.asarray(o.x_rows, dtype=float)
            return x[:, {"dom_0": 0, "dom_1": 1, "dom_2": 0, "dom_3": 1}[o.domain]]

        if meta["subcase"] == "late_identifiable":
            assert meta["relift_target_domains"] == ["dom_1", "dom_2", "dom_3"]
            for o in obs[:ref_step]:
                assert float(np.max(driver(o))) <= 0.16 + 1e-9
            assert float(np.min(driver(obs[ref_step]))) >= 0.6 - 1e-9
            for p in w.heldout_probes:
                x = np.asarray(p.x_rows, dtype=float)
                assert float(np.min(x[:, 1 if p.domain in {"dom_1", "dom_3"} else 0])) >= 2.5 - 1e-9
            # Identifiability audit: the pre-refutation small-u batches are explained by linear / bilinear laws
            # well within tolerance, while the refutation batch breaks any single linear law.
            o0, o1, o2, o3, o4 = obs
            y = lambda o: np.asarray(o.y_values, dtype=float)  # noqa: E731
            x = lambda o: np.asarray(o.x_rows, dtype=float)  # noqa: E731
            assert _affine_rms([x(o0)[:, 0]], y(o0)) <= 0.25 * o0.tolerance
            assert _affine_rms([x(o1)[:, 1]], y(o1)) <= 0.25 * o1.tolerance
            assert _affine_rms([x(o2)[:, 0], x(o2)[:, 1]], y(o2), bilinear=True) <= 0.25 * o2.tolerance
            assert _affine_rms([x(o4)[:, 0]], y(o4)) >= 1.5 * o4.tolerance
        else:
            assert meta["subcase"] == "early_identifiable"
            assert meta["dgp"] == "stationary_single_law"
            assert float(np.max(driver(obs[1]))) >= 0.9
            assert float(np.min(driver(obs[ref_step]))) >= 3.0
            # Stationarity: ONE law of the world's own family explains dom_0's moderate AND large-u batches jointly
            # (v1 drew them from different parameters, a ~12 sigma_o non-stationary DGP).
            from scipy.optimize import least_squares

            u = np.concatenate([driver(obs[0]), driver(obs[1]), driver(obs[ref_step])])
            yv = np.concatenate([np.asarray(o.y_values, dtype=float) for o in (obs[0], obs[1], obs[ref_step])])
            fam = meta["family"].removeprefix("u24fam_")
            law = {
                "inhibSmall": lambda p, u: p[0] * u / (1.0 + p[1] * u + p[2] * u**2),
                "dampedSatSmall": lambda p, u: p[0] * (1.0 - np.exp(-p[1] * u)) * np.exp(-p[2] * u),
            }[fam]
            p_true = list(meta["family_params"].values())
            fit = least_squares(lambda p: law(p, u) - yv, p_true)
            assert float(np.sqrt(np.mean(fit.fun**2))) <= 0.2 * obs[ref_step].tolerance


def test_u24_d_controls_structure() -> None:
    for w in r24.build_u24_zero_token_32_world_suite():
        meta = w.oracle_audit_metadata
        if meta["stratum"] != r24.U24_STRATA[3]:
            continue
        if meta["subcase"] == "false_commonality":
            assert meta["donor_domains"] == ["dom_0", "dom_1"] and meta["false_merge_domain"] == "dom_2"
            assert [o.domain for o in w.observations] == ["dom_0", "dom_1", "dom_2", "dom_2"]
            assert len(w.observations[2].x_rows) == 5
        else:
            assert meta["subcase"] == "legitimate_guarded_split" and meta["split_domain"] == "dom_0"
            assert meta["noise_only_steps"] == [3]
            o_lo, o_hi = w.observations[0], w.observations[1]
            u = np.concatenate([np.asarray(o_lo.x_rows)[:, 0], np.asarray(o_hi.x_rows)[:, 0]])
            yv = np.concatenate([np.asarray(o_lo.y_values), np.asarray(o_hi.y_values)])
            assert _affine_rms([u], yv) >= 1.5 * o_lo.tolerance
            for o in (o_lo, o_hi):
                assert _affine_rms([np.asarray(o.x_rows)[:, 0]], np.asarray(o.y_values)) <= 0.5 * o.tolerance


# ============================================================================
# 2. Bridge
# ============================================================================


def _concept() -> ConceptContract:
    return ConceptContract(
        concept_id="c_k0",
        version=1,
        input_roles=("__a0",),
        output_role="y",
        body_ir="(__a0 / (1.0 + p0 * __a0))",
        parameter_names=("p0",),
        parameter_values={"p0": 1.2},
        parameter_constraints={"p0": (0.01, 50.0)},
        epistemic_status="active",
    )


def test_bridge_strips_proposer_declared_provenance() -> None:
    raw = {
        "operation": "InventOperator",
        "target_node_ids": [],
        "domain": "dom_0",
        "proposed_expression": "A * c_k1(v_a)",
        "linear_parameters": ["A"],
        "nonlinear_parameters": [],
        "parameter_constraints": [],
        "basis_terms": [],
        "proposed_guard": None,
        "requested_dependencies": [],
        "feature_role_map": [],
        "claim": "c",
        "falsifiable_predictions": [],
        "concept_spec": {
            "concept_id": "c_k1",
            "input_roles": ["__a0"],
            "output_role": "y",
            "body_ir": "p0 * __a0",
            "parameter_names": ["p0"],
            "parameter_constraints": [{"param": "p0", "low": -5.0, "high": 5.0}],
            "dependency_concept_versions": [],
            "applicability_guard": None,
            "source_evidence_ids": ["forged_ev_1"],
            "verification_receipt_ids": ["forged_rcpt"],
            "source_wormhole_ids": ["forged_wh"],
            "epistemic_status": "active",
        },
        "wormhole_specs": [{"wormhole_id": "w0", "epistemic_status": "validated", "source_evidence_ids": ["x"],
                            "verification_receipt_ids": ["y"], "permission_tier": "global_law"}],
    }
    cleaned, stripped = strip_host_owned_provenance(raw)
    assert set(stripped) == {
        *(f"concept_spec.{k}" for k in HOST_OWNED_CONCEPT_SPEC_KEYS),
        "wormhole_specs[0].epistemic_status",
        "wormhole_specs[0].source_evidence_ids",
        "wormhole_specs[0].verification_receipt_ids",
        "wormhole_specs[0].permission_tier",
    }
    assert raw["concept_spec"]["source_evidence_ids"] == ["forged_ev_1"]  # input untouched
    patch = _normalize_raw_patch_dict(raw, "a" * 64, "dom_0")
    cc = ConceptContract.from_dict(patch.concept_spec)
    assert cc.source_evidence_ids == () and cc.verification_receipt_ids == () and cc.source_wormhole_ids == ()
    assert cc.epistemic_status == "candidate"
    assert "forged" not in json.dumps(patch.concept_spec)
    assert all("forged" not in json.dumps(w) and "global_law" not in json.dumps(w) for w in patch.wormhole_specs)


def _u24_theory_and_obs() -> tuple[GlobalTheoryState, Any]:
    world = r24.build_u24_live_32_world_suite()[20]
    th = GlobalTheoryState()
    c_node = th.register_concept_node(_concept())
    th.wormholes["wh_val"] = GeneralizedWormhole(
        wormhole_id="wh_val", source_node_id=c_node.node_id, target_node_id="node_dom_1",
        morphism_kind="role_permutation", input_mapping={"role_map": {"__r0": "q_n"}}, epistemic_status="validated",
    )
    th.wormholes["wh_cand"] = GeneralizedWormhole(
        wormhole_id="wh_cand", source_node_id=c_node.node_id, target_node_id="node_dom_2",
        morphism_kind="role_permutation", input_mapping={"role_map": {"__r0": "r_u"}}, epistemic_status="candidate",
    )
    return th, world.observations[0]


def _blanket() -> RevisionBlanketResult:
    return RevisionBlanketResult(
        conflict_evidence_id="e", b_edit_nodes=[], b_verify_nodes=["n_v"], b_inspect_nodes=["n_v", "n_i"],
        b_boundary_nodes=[], obligations_to_reverify=[], obligations_certificate_reused=[], expanded_to_global=False,
    )


def test_bridge_u24_public_context_is_opt_in_and_complete() -> None:
    th, obs = _u24_theory_and_obs()
    diag = ConflictDiagnosis(conflict_kind="missing_domain_theory", residual_rmse=1.0, tolerance=0.05, explanation_path=[],
                             diagnostics={"epistemic_debt": [{"kind": "abstraction", "domain": "dom_1", "noise_std_hint": 9.0}]})
    ops = allowed_operations_for_engine_arm("FullHegel", allow_concept_invention=True)
    common = dict(public_state=th, obs=obs, diagnosis=diag, blanket=_blanket(), allowed_operations=ops, allow_concept_invention=True)

    legacy = build_public_proposer_context(**common)
    assert legacy["schema_version"] == "u2_3_public_context_v3"
    for key in ("historical_domain_summary", "wormhole_status_summary", "epistemic_debt", "inspection_scope"):
        assert key not in legacy
    assert all("verification_state" not in w for w in legacy["active_wormholes"])

    v4 = build_public_proposer_context(**common, dialectical_context=True)
    assert v4["schema_version"] == "u2_4_public_context_v4"
    assert v4["wormhole_status_summary"] == {"validated": ["wh_val"], "candidate": ["wh_cand"]}
    states = {w["wormhole_id"]: w["verification_state"] for w in v4["active_wormholes"]}
    assert states == {"wh_val": "validated", "wh_cand": "candidate"}
    assert {"kind": "identification", "wormhole_id": "wh_cand", "status": "candidate_unverified"} in v4["epistemic_debt"]
    engine_debt = [d for d in v4["epistemic_debt"] if d.get("source") == "host_engine"]
    assert engine_debt == [{"source": "host_engine", "kind": "abstraction", "domain": "dom_1"}]
    assert v4["inspection_scope"] == {"b_inspect_nodes": ["n_i", "n_v"], "b_verify_nodes": ["n_v"]}
    (dom_summary,) = v4["historical_domain_summary"]
    assert dom_summary["domain"] == obs.domain and dom_summary["n_rows"] == len(obs.x_rows)
    assert set(dom_summary["feature_ranges"]) == set(obs.feature_names)
    assert "noise_std_hint" not in json.dumps(v4)

    no_invent = build_public_proposer_context(
        **{**common, "allow_concept_invention": False, "allowed_operations": allowed_operations_for_engine_arm("FullHegel")},
        dialectical_context=True,
    )
    assert no_invent["active_concepts"] == [] and "active_callable_concepts" not in no_invent["allowed_expression_grammar"]


def test_bridge_u24_instructions_neutral_and_legacy_unchanged() -> None:
    legacy = _build_proposer_system_instructions(4, allow_concept_invention=True)
    assert legacy == _build_proposer_system_instructions(4, allow_concept_invention=True, dialectical_context=False)
    assert "STAGE U2 REUSABLE SCIENTIFIC CONCEPT INVENTION" in legacy
    for invent in (False, True):
        txt = _build_proposer_system_instructions(4, allow_concept_invention=invent, dialectical_context=True).lower()
        assert ("reusable concepts" in txt) is invent
        assert "explain the whole history" in txt and "candidate" in txt and "epistemic_debt" in txt
        for tok in r24.U24_CANARY_FORBIDDEN_STRINGS:
            assert tok.lower() not in txt
        for hint in ("saturat", "exp(", "sin(", "tanh(", "damp", "decay", "oscillat", "michaelis", "peak", "wave", "logistic"):
            assert hint not in txt, hint


def test_bridge_u24_mock_sandbox_isolation(tmp_path: Path) -> None:
    th, obs = _u24_theory_and_obs()
    seen: list[dict[str, Any]] = []

    def _mock(sb_dir: Path, ctx: dict[str, Any]) -> dict[str, Any]:
        disk = json.loads((sb_dir / "public_context.json").read_text(encoding="utf-8"))
        seen.append({"files": sorted(p.name for p in sb_dir.iterdir()), "schema": disk["schema_version"],
                     "instructions": (sb_dir / "instructions.txt").read_text(encoding="utf-8")})
        return {"patches": [], "usage": {"prompt_tokens": 10, "cached_tokens": 0, "completion_tokens": 2}}

    proposer = IsolatedGPTTheoryProposer(
        arm="FullHegel", allow_concept_invention=True, mode="mock", mock_response_fn=_mock,
        canary_forbidden_strings=r24.U24_CANARY_FORBIDDEN_STRINGS, dialectical_context=True,
    )
    diag = ConflictDiagnosis(conflict_kind="missing_domain_theory", residual_rmse=1.0, tolerance=0.05, explanation_path=[])
    assert proposer(th, obs, diag, _blanket()) == []
    assert proposer.call_receipts[-1].status == "ok"
    assert seen[0]["files"] == ["instructions.txt", "patch_schema.json", "public_context.json"]
    assert seen[0]["schema"] == "u2_4_public_context_v4"
    assert "explain the whole history" in seen[0]["instructions"].lower()
    assert proposer.replay_callback_id.endswith(":u24_dialectical_context=1")
    legacy = IsolatedGPTTheoryProposer(arm="FullHegel", allow_concept_invention=True, mode="mock", mock_response_fn=_mock)
    assert "u24" not in legacy.replay_callback_id


# ============================================================================
# 3. forensic_2x2 (read-only on the sealed U2.3 bundle)
# ============================================================================


def test_forensic_2x2_read_only_and_h00_reproduces_sealed(tmp_path: Path) -> None:
    sealed = r24.SEALED_U23_LIVE_DIR
    before = r24.snapshot_dir_listing(sealed)
    summary = r24.run_u24_forensic_2x2(tmp_path / "forensic", world_ids=("u2live_02",), cells=("H00",))
    assert r24.snapshot_dir_listing(sealed) == before
    r24.verify_sealed_dir_integrity(sealed)
    assert summary["sealed_listing_unchanged"] and summary["h00_reproduces_sealed_all"] is True
    rec = summary["per_episode"]["u2live_02__Live_U2_Full"]["H00"]
    assert rec["all_proposals_base_sha_exact"] is True
    assert all(e["recorded_call"] for e in rec["replay_events"])
    assert all(v["match"] for v in rec["h00_fidelity"].values())
    assert _check_sha256sums(tmp_path / "forensic") == 2
    with pytest.raises(r24.U24SealedEvidenceError):
        r24.run_u24_forensic_2x2(sealed / "nested_out", world_ids=("u2live_02",), cells=("H00",))


@_needs_track_a
def test_forensic_2x2_all_cells_smoke(tmp_path: Path) -> None:
    summary = r24.run_u24_forensic_2x2(tmp_path / "forensic_all", world_ids=("u2live_02",))
    cells = summary["per_episode"]["u2live_02__Live_U2_Full"]
    assert set(cells) == {"H00", "H10", "H01", "H11"}
    assert set(summary["effects"]) == {"cell_means", "templates_main_effect", "scoring_main_effect", "interaction"}
    for cell in ("H10", "H11"):
        assert cells[cell]["cell_config"]["concept_proposal_mode"] == "open_dialectical"


# ============================================================================
# 4. Runner safety
# ============================================================================


def test_sealed_output_guard_and_holm() -> None:
    for sealed in r24.SEALED_EVIDENCE_DIRS:
        with pytest.raises(r24.U24SealedEvidenceError):
            r24.assert_not_sealed_output_dir(sealed)
        with pytest.raises(r24.U24SealedEvidenceError):
            r24.assert_not_sealed_output_dir(sealed / "sub")
    r24.assert_not_sealed_output_dir(r24.DEFAULT_U24_LIVE_DIR)
    r24.assert_not_sealed_output_dir(r24.DEFAULT_U24_ZERO_TOKEN_DIR)
    assert r24.holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": 0.03, "c": 0.06, "b": 0.06}
    assert r24.holm_adjust({"x": 0.6, "y": 0.9}) == {"x": 1.0, "y": 1.0}


def test_live_mode_requires_explicit_paid_flag(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="allow-paid-live"):
        r24.main(["--mode", "live_32cli", "--worlds", "smoke4", "--output-dir", str(tmp_path / "live")])
    assert not (tmp_path / "live").exists()


def test_arm_flags_locked() -> None:
    assert r24.U2_4_ARMS == (
        "A_Corrected_FixedLanguage", "B_Corrected_DynamicLibrary", "C_Explicit_Cascade", "D_Full_Dialectical_Retrospective",
    )
    flags = [tuple(r24.U2_4_ARM_FLAGS[a].values()) for a in r24.U2_4_ARMS]
    assert flags == [(False, False, False), (True, False, False), (True, True, False), (True, True, True)]
    assert [r24.resolve_u24_live_arm_spec(a)["allow_concept_invention"] for a in r24.U2_4_ARMS] == [False, True, True, True]
    if not _TRACK_A_READY:
        with pytest.raises(r24.U24TrackANotReadyError):
            r24.make_u24_engine("D_Full_Dialectical_Retrospective", concept_proposal_mode="deterministic_grammar")


# ============================================================================
# 5. Track-A-dependent smokes
# ============================================================================


@_needs_track_a
def test_u24_zero_token_4_arm_smoke(tmp_path: Path) -> None:
    worlds = r24.select_worlds(r24.build_u24_zero_token_32_world_suite(), "smoke4")
    out = tmp_path / "zt"
    summary = r24.run_u24_zero_token_validation(out, worlds=worlds, workers=8)
    rows = [json.loads(line) for line in (out / "u2_4_zero_token_episodes.jsonl").read_text().splitlines()]
    assert len(rows) == 16 and {r["arm"] for r in rows} == set(r24.U2_4_ARMS)
    for arm in r24.U2_4_ARMS:
        agg = summary["overall_by_arm"][arm]
        assert agg["historical_retention_mean"] == pytest.approx(1.0)
        assert agg["graph_integrity_failures"] == 0 and agg["stale_dependency_rate"] == 0.0
    d_rows = {r["world_id"]: r for r in rows if r["arm"] == "D_Full_Dialectical_Retrospective"}
    b_rows = {r["world_id"]: r for r in rows if r["arm"] == "B_Corrected_DynamicLibrary"}
    late = next(w.world_id for w in worlds if w.oracle_audit_metadata["subcase"] == "late_identifiable")
    assert d_rows[late]["novel_ood_pass_rate"] >= b_rows[late]["novel_ood_pass_rate"]
    false_c = next(w.world_id for w in worlds if w.oracle_audit_metadata["subcase"] == "false_commonality")
    assert d_rows[false_c]["donor_corrupted"] is False and d_rows[false_c]["false_merge"] is False
    assert _check_sha256sums(out) == 3


@_needs_track_a
def test_u24_mock_32cli_smoke4_conservation_and_append_only(tmp_path: Path) -> None:
    worlds = r24.select_worlds(r24.build_u24_live_32_world_suite(), "smoke4")
    out = tmp_path / "mock"
    summary = r24.run_u24_parallel_cli_suite(out_dir=out, transport_mode="mock", workers=8, worlds=worlds)
    assert summary["status"] == "completed" and summary["n_episodes"] == 16
    assert summary["cost_conservation"]["conservation"]["conserved"] is True
    receipts = [json.loads(line) for line in (out / "u2_4_cli_call_receipts.jsonl").read_text().splitlines()]
    assert receipts and all(r["mode"] == "mock" for r in receipts)
    assert summary["cost_conservation"]["total"]["call_count"] == len(receipts)
    assert _check_sha256sums(out) >= 16
    with pytest.raises(ValueError, match="append-only"):
        r24.run_u24_parallel_cli_suite(out_dir=out, transport_mode="mock", workers=8, worlds=worlds)
    again = r24.run_u24_parallel_cli_suite(out_dir=out, transport_mode="mock", workers=8, worlds=worlds, resume=True)
    assert again["cost_conservation"]["total"]["call_count"] == summary["cost_conservation"]["total"]["call_count"]
