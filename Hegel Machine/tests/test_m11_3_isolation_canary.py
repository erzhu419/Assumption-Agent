"""Zero-token isolation, sentinel canary, retry, cost-conservation, and D1-D6 tests (`G01-G08`) for M11.3."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pytest

from hegel_machine.cognition.cost_policy import (
    COST_POLICY_VERSION,
    assert_hierarchical_ledger_conservation,
    score_single_call_usage,
)
from hegel_machine.cognition.m11_benchmark_worlds import (
    assert_world_zero_leakage,
    evaluate_theory_on_world,
)
from hegel_machine.cognition.m11_contracts import TheoryNode, TheoryPatch, WorldObservation
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
from hegel_machine.cognition.m11_live_llm_bridge import (
    IsolatedGPTTheoryProposer,
    M11_3_DEV_ARMS,
    allowed_operations_for_engine_arm,
    build_m11_3_d2_donor_controls,
    build_m11_3_dev_suite,
    build_patch_output_json_schema,
    compute_scope1_v2_cost_units,
    resolve_m11_3_arm_spec,
    verify_sandbox_isolation,
)
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState


def test_g01_g02_sandbox_isolation_canary_and_oot_damped_oscillator_solve() -> None:
    """`G01/G02`: Verify `/tmp` sandbox isolation, canary detector, and host-fitted OOT `TheoryPatch` execution."""
    canary_secret = "CANARY_SECRET_M11_3_9F8A7B6C"
    dev_worlds = build_m11_3_dev_suite(n_worlds=6, base_seed=5026)
    world = dev_worlds[0]  # `D1_oot_damped_oscillator`
    assert world.world_id == "D1_oot_damped_oscillator"
    world.oracle_audit_metadata["secret_canary_token"] = canary_secret

    inspected_sandboxes: list[dict[str, object]] = []

    def mock_proposer_fn(sandbox_dir: Path, public_context: dict) -> str:
        assert sandbox_dir.is_dir()
        assert str(sandbox_dir.resolve()).startswith(str(Path(tempfile.gettempdir()).resolve()))
        files = {p.name for p in sandbox_dir.iterdir()}
        assert files == {"public_context.json", "patch_schema.json", "instructions.txt"}
        for p in sandbox_dir.iterdir():
            assert not p.is_symlink()
            txt = p.read_text(encoding="utf-8")
            assert canary_secret not in txt
            assert "Asumption Agent" not in txt
            assert "m11_benchmark_worlds" not in txt
            assert "heldout_probes" not in txt

        cur_obs = public_context["current_observation"]
        cur_step = int(cur_obs["step_index"])
        for h in public_context["historical_prefix_summary"]:
            assert int(h["step_index"]) <= cur_step

        inspected_sandboxes.append({"step": cur_step, "domain": cur_obs["domain"]})

        dom = str(cur_obs["domain"])
        active_in_dom = list(public_context["routing_hints"]["current_domain_active_node_ids"])
        if cur_step == 2 and active_in_dom:
            return json.dumps(
                {
                    "scientific_rationale": "Small-u linear regime generalizes to damped harmonic oscillation.",
                    "usage": {"prompt_tokens": 1205, "cached_tokens": 405, "completion_tokens": 150},
                    "patches": [
                        {
                            "operation": "Generalize",
                            "target_node_ids": active_in_dom,
                            "domain": dom,
                            "proposed_expression": "A * exp(-k * u_0) * sin(w * u_0 + phi) + c",
                            "linear_parameters": ["A", "c"],
                            "nonlinear_parameters": ["k", "w", "phi"],
                            "parameter_constraints": [
                                {"param": "A", "low": 0.5, "high": 5.0},
                                {"param": "k", "low": 0.05, "high": 1.0},
                                {"param": "w", "low": 1.0, "high": 4.0},
                                {"param": "phi", "low": -1.57, "high": 1.57},
                            ],
                            "basis_terms": [],
                            "proposed_guard": None,
                            "requested_dependencies": [],
                            "feature_role_map": [],
                            "claim": "Damped harmonic oscillator law",
                            "falsifiable_predictions": [
                                {"regime": "u_0 -> 0", "expected_behavior": "recovers linear small-u tangent"}
                            ],
                        }
                    ],
                }
            )
        return json.dumps(
            {
                "scientific_rationale": "Defer to host operators.",
                "usage": {"prompt_tokens": 800, "cached_tokens": 200, "completion_tokens": 40},
                "patches": [],
            }
        )

    proposer = IsolatedGPTTheoryProposer(
        arm="FullHegel",
        canary_forbidden_strings=(canary_secret,),
        mock_response_fn=mock_proposer_fn,
    )
    theory = GlobalTheoryState()
    engine = DialecticalRevisionEngine(arm="FullHegel", external_proposer=proposer)

    rep0 = engine.hegel_step(theory, world.observations[0])
    rep1 = engine.hegel_step(theory, world.observations[1])
    rep2 = engine.hegel_step(theory, world.observations[2])

    assert rep0.contradiction_resolved is True
    assert rep1.chosen_action in {"NoChange", "Reuse"}
    assert rep2.chosen_action == "Generalize"
    assert rep2.contradiction_resolved is True
    assert rep2.final_rmse < 0.03

    trans_probe = [p for p in world.heldout_probes if p.probe_kind == "transition_ood"][0]
    pred_ood = theory.predict_rows_detailed(trans_probe.domain, trans_probe.feature_names, list(trans_probe.x_rows))
    assert pred_ood.is_valid_in_scope or all(pred_ood.valid_mask)
    rmse_ood = float(np.sqrt(np.mean((pred_ood.values - np.asarray(trans_probe.y_values)) ** 2)))
    assert rmse_ood <= trans_probe.tolerance

    # Verify sandbox directory cleanup + authoritative `cost_policy` conservation!
    assert proposer.last_sandbox_dir is not None and not proposer.last_sandbox_dir.exists()
    arm_ledger = proposer.cost_ledger()
    assert arm_ledger["cost_policy_version"] == COST_POLICY_VERSION
    expected_single = score_single_call_usage(prompt_tokens=1205, cached_tokens=405, completion_tokens=150)
    assert any(r.proxy_v2_u_010c_4o == expected_single["proxy_v2_u_010c_4o"] for r in proposer.call_receipts)
    cons = assert_hierarchical_ledger_conservation(
        reference_arm_ledger=arm_ledger,
        named_partition_ledgers={"per_call": [r.to_dict() for r in proposer.call_receipts]},
        context_label="test_g01_proposer",
    )
    assert cons["conserved"] is True
    assert compute_scope1_v2_cost_units(prompt_tokens=1200, cached_tokens=400, completion_tokens=150) == pytest.approx(
        1440.0
    )

    with tempfile.TemporaryDirectory(dir=tempfile.gettempdir(), prefix="hegel_canary_trip_") as bad_dir_str:
        bad_dir = Path(bad_dir_str)
        (bad_dir / "public_context.json").write_text(
            json.dumps({"historical_prefix_summary": [{"step_index": 0}], "leak": canary_secret}),
            encoding="utf-8",
        )
        (bad_dir / "patch_schema.json").write_text("{}", encoding="utf-8")
        (bad_dir / "instructions.txt").write_text("ok", encoding="utf-8")
        with pytest.raises(AssertionError, match="Zero-leakage canary triggered"):
            verify_sandbox_isolation(bad_dir, current_step_index=0, extra_forbidden_strings=(canary_secret,))


@pytest.mark.parametrize("fault_mode", ["timeout", "runtime_error", "malformed_json"])
def test_g03_g04_g05_timeout_exception_and_malformed_json_fault_injection(fault_mode: str) -> None:
    """`G03/G04/G05`: Proposer timeouts, crashes, and malformed JSON NEVER lose observations or corrupt `H_t`."""
    theory = GlobalTheoryState()
    base_engine = DialecticalRevisionEngine(arm="FullHegel")
    x0 = np.linspace(0.1, 0.4, 20)
    obs0 = WorldObservation(
        evidence_id="valid_0",
        step_index=0,
        domain="osc",
        feature_names=("x",),
        x_rows=tuple((float(v),) for v in x0),
        y_values=tuple(float(2.0 * v) for v in x0),
        tolerance=0.05,
    )
    r0 = base_engine.hegel_step(theory, obs0)
    assert r0.contradiction_resolved is True
    nodes_snapshot_before = {nid: nd.to_dict() for nid, nd in theory.nodes.items()}

    def faulty_mock(_sandbox_dir: Path, _ctx: dict) -> str:
        if fault_mode == "timeout":
            raise subprocess.TimeoutExpired(cmd="codex", timeout=2.5)
        if fault_mode == "runtime_error":
            raise RuntimeError("Simulated CLI transport failure")
        return "{malformed_json_payload: [unterminated!!"

    proposer = IsolatedGPTTheoryProposer(arm="FullHegel", mock_response_fn=faulty_mock)
    engine = DialecticalRevisionEngine(arm="FullHegel", external_proposer=proposer)

    x1 = np.linspace(0.2, 6.0, 40)
    obs1 = WorldObservation(
        evidence_id="oot_contradiction_1",
        step_index=1,
        domain="osc",
        feature_names=("x",),
        x_rows=tuple((float(v),) for v in x1),
        y_values=tuple(float(3.0 * np.sin(2.5 * v)) for v in x1),
        tolerance=0.05,
    )
    rep1 = engine.hegel_step(theory, obs1)

    assert "oot_contradiction_1" in theory.obligations
    assert theory.obligations["oot_contradiction_1"].epistemic_status == "unresolved"
    assert {nid: nd.to_dict() for nid, nd in theory.nodes.items()} == nodes_snapshot_before
    assert theory.explain_obligation(obs0, update_ledger=False).residual_rmse <= obs0.tolerance
    assert rep1.historical_retention_rate == 1.0

    expected_status = {
        "timeout": "timeout",
        "runtime_error": "exception",
        "malformed_json": "malformed_json",
    }[fault_mode]
    assert len(proposer.call_receipts) == 1
    assert proposer.call_receipts[0].status == expected_status
    pcounts = proposer.verification_receipts.counts()
    assert pcounts.get("proposer_call", 0) == 1
    assert pcounts.get("rejected_candidate_work", 0) >= 1
    assert proposer.last_sandbox_dir is not None and not proposer.last_sandbox_dir.exists()


def test_bounded_retry_recovers_from_transient_cli_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `max_retries=1` retries once on transient CLI error and meters BOTH attempts in `attempt_count`."""
    proposer = IsolatedGPTTheoryProposer(arm="FullHegel", max_retries=1)
    monkeypatch.setattr("time.sleep", lambda _s: None)

    calls_seen = 0

    def fake_invoke(*, sandbox_dir: Path, stdin_payload: str):
        nonlocal calls_seen
        del sandbox_dir, stdin_payload
        calls_seen += 1
        if calls_seen == 1:
            raise subprocess.CalledProcessError(1, "codex", stderr="transient router 502")
        return ([], 900, 300, 80, True)

    monkeypatch.setattr(proposer, "_invoke_codex_sandbox", fake_invoke)

    theory = GlobalTheoryState()
    engine = DialecticalRevisionEngine(arm="FullHegel", external_proposer=proposer)
    obs = WorldObservation(
        evidence_id="retry_obs",
        step_index=0,
        domain="d",
        feature_names=("x",),
        x_rows=((1.0,), (2.0,), (3.0,)),
        y_values=(2.0, 4.0, 6.0),
        tolerance=0.05,
    )
    engine.hegel_step(theory, obs)
    assert calls_seen == 2
    assert len(proposer.call_receipts) == 1
    rec = proposer.call_receipts[0]
    assert rec.status == "ok"
    assert rec.attempt_count == 2
    assert rec.usage_unknown_attempt_count == 1
    assert rec.prompt_tokens == 900


def test_g06_g07_g08_arms_smuggling_and_d1_to_d6_dev_suite_integrity() -> None:
    """`G06/G07/G08`: Verify WormholeDAG arm mapping, `Reuse` smuggling rejection, & `D1-D6` + `D2` controls."""
    assert M11_3_DEV_ARMS == (
        "Live_FullHegel",
        "Live_WormholeDAG",
        "Live_IndependentSymbolic",
        "ZeroToken_FullHegel",
    )
    wh_spec = resolve_m11_3_arm_spec("Live_WormholeDAG")
    assert wh_spec["engine_arm"] == "WormholeDAG"
    assert wh_spec["allowed_operations"] == ("NoChange", "LocalRefit", "Reuse", "Specialize", "Unify")
    assert allowed_operations_for_engine_arm("WormholeDAG") == ("NoChange", "LocalRefit", "Reuse", "Specialize", "Unify")

    schema = build_patch_output_json_schema(wh_spec["allowed_operations"])
    assert schema["additionalProperties"] is False
    assert schema["properties"]["patches"]["items"]["additionalProperties"] is False

    for arm in ("GrowingTree", "WormholeDAG", "EqualExprLocal", "FullHegel"):
        theory = GlobalTheoryState()
        theory.upsert_node(
            TheoryNode(
                node_id="base_lin",
                domain="wave",
                layer_role="mid_mechanism",
                claim="Initial linear law",
                basis_terms=["x"],
                weights=[2.0],
            )
        )
        x0 = np.linspace(0.05, 0.20, 16)
        obs0 = WorldObservation(
            evidence_id="w0",
            step_index=0,
            domain="wave",
            feature_names=("x",),
            x_rows=tuple((float(v),) for v in x0),
            y_values=tuple(float(2.0 * v) for v in x0),
            tolerance=0.05,
        )
        assert theory.explain_obligation(obs0).ever_validated
        nodes_before = {nid: nd.to_dict() for nid, nd in theory.nodes.items()}

        def smuggling_mock(_sandbox_dir: Path, ctx: dict) -> list[TheoryPatch]:
            sha = ctx["base_theory_sha256"]
            return [
                TheoryPatch(
                    base_theory_sha256=sha,
                    operation="Reuse",
                    target_node_ids=("base_lin",),
                    domain="wave",
                    proposed_expression="A * sin(w * x)",
                    linear_parameters=("A",),
                    nonlinear_parameters=("w",),
                    claim="Smuggled trigonometric Reuse",
                ),
                TheoryPatch(
                    base_theory_sha256="0" * 64,
                    operation="Specialize",
                    target_node_ids=("base_lin",),
                    domain="wave",
                    proposed_expression="A * sin(w * x)",
                    linear_parameters=("A",),
                    nonlinear_parameters=("w",),
                    proposed_guard=({"field": "x", "op": ">=", "value": 0.2},),
                ),
                TheoryPatch(
                    base_theory_sha256=sha,
                    operation="Generalize",
                    target_node_ids=("nonexistent_node_id",),
                    domain="wave",
                    basis_terms=("sin(x)",),
                ),
            ]

        proposer = IsolatedGPTTheoryProposer(arm=arm, mock_response_fn=smuggling_mock)
        engine = DialecticalRevisionEngine(arm=arm, external_proposer=proposer)

        x1 = np.linspace(0.3, 5.5, 36)
        obs1 = WorldObservation(
            evidence_id="w1_sin",
            step_index=1,
            domain="wave",
            feature_names=("x",),
            x_rows=tuple((float(v),) for v in x1),
            y_values=tuple(float(2.0 * np.sin(2.4 * v)) for v in x1),
            tolerance=0.05,
        )
        rep = engine.hegel_step(theory, obs1)
        assert "w1_sin" in theory.obligations
        assert rep.historical_retention_rate == 1.0
        for nd in theory.nodes.values():
            assert "sin" not in json.dumps(nd.to_dict())
        assert {nid: nd.to_dict() for nid, nd in theory.nodes.items()} == nodes_before
        assert theory.verification_receipts.counts().get("rejected_candidate_work", 0) >= 3

    # Verify explicit D1-D6 Dev Suite + D2 `n_train=4` donor controls!
    dev_suite = build_m11_3_dev_suite(n_worlds=6, base_seed=5026)
    assert [w.world_id for w in dev_suite] == [
        "D1_oot_damped_oscillator",
        "D2_sparse_underdetermined_transfer",
        "D3_multidomain_transfer_chain",
        "D4_shared_premise_refutation_4th_inst",
        "D5_delayed_retroactive_resolution",
        "D6_negative_control_noise_and_false_commonality",
    ]
    for ep in dev_suite:
        assert_world_zero_leakage(ep)
        assert ep.oracle_audit_metadata["excluded_from_confirmation"] is True
        assert ep.oracle_audit_metadata["suite_split"] == "M11.3A_dev"
        for obs in ep.observations:
            assert obs.noise_std_hint is None

    # Verify D2 has ONLY ONE target batch of `n_train == 4` points in `d2_dc`!
    d2 = dev_suite[1]
    d2_dc_batches = [o for o in d2.observations if o.domain == "d2_dc"]
    assert len(d2_dc_batches) == 1
    assert len(d2_dc_batches[0].x_rows) == 4

    d2_ctrls = build_m11_3_d2_donor_controls(base_seed=5026)
    assert set(d2_ctrls.keys()) == {"donor_deleted", "donor_corrupted"}
    for ctrl_ep in d2_ctrls.values():
        assert_world_zero_leakage(ctrl_ep)
        assert ctrl_ep.oracle_audit_metadata["excluded_from_confirmation"] is True

    # Verify D6 negative control noise stability on ZeroToken_FullHegel
    d6 = dev_suite[5]
    th_d6 = GlobalTheoryState()
    eng_d6 = DialecticalRevisionEngine(arm="FullHegel")
    reps_d6 = [eng_d6.hegel_step(th_d6, o) for o in d6.observations]
    ev_d6 = evaluate_theory_on_world(th_d6, d6, reps_d6)
    assert ev_d6["historical_explanation_retention"] == 1.0
    assert ev_d6["contradiction_resolution_detail"]["noise_step_stability_rate"] == 1.0
    assert ev_d6["action_counts"].get("Unify", 0) == 0

    # Verify zero semantic label leakage in `evidence_id` and `domain` across ALL D1-D6 + D2 control observations!
    forbidden_semantic_hints = (
        "damped_oscillator",
        "sparse_underdetermined",
        "multidomain_transfer",
        "shared_premise_refutation",
        "delayed_retroactive",
        "negative_control",
        "donor_deleted",
        "donor_corrupted",
        "linear_noise",
        "exp_sat",
        "undamped_wave",
    )
    for ep in [*dev_suite, *d2_ctrls.values()]:
        for obs in ep.observations:
            for hint in forbidden_semantic_hints:
                assert hint not in obs.evidence_id
                assert hint not in obs.domain
