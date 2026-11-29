"""Zero-token isolation, sentinel canary, retry, cost-conservation, and D1-D6 tests (`G01-G08`) for M11.3."""

from __future__ import annotations

import errno
import hashlib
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
    InfraExecutionPausedError,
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
from hegel_machine.cognition.m11_os_isolation import BwrapCodexIsolationWrapper
from hegel_machine.cognition.m11_revision_blanket import ContradictionEngine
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

    proposer = IsolatedGPTTheoryProposer(
        arm="FullHegel", mock_response_fn=faulty_mock, pause_on_infra_failure=False,
    )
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


@pytest.fixture
def synthetic_cli(tmp_path, monkeypatch):
    profile = tmp_path / "host_profile"
    profile.mkdir()
    (profile / "auth.json").write_text('{"synthetic": true}', encoding="utf-8")
    (profile / "history.jsonl").write_text("prior private history", encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(profile))

    def create(behavior):
        executable = tmp_path / f"codex-{behavior}"
        executable.write_text(
            "#!/usr/bin/python3\n"
            "import errno, json, os, sys, time\n"
            "from pathlib import Path\n"
            f"behavior = {behavior!r}\n"
            "try:\n"
            "    os.stat('/home/erzhu419/mine_code')\n"
            "except FileNotFoundError as exc:\n"
            "    assert exc.errno == errno.ENOENT\n"
            "else:\n"
            "    raise SystemExit('host repository is visible')\n"
            "assert sorted(os.listdir(os.environ['CODEX_HOME'])) == ['auth.json', 'config.toml']\n"
            "print(json.dumps({'type': 'checked', 'repository_errno': errno.ENOENT}), flush=True)\n"
            "context = json.load(sys.stdin)\n"
            "marker = Path('synthetic_attempt_one')\n"
            "if behavior == 'retry' and not marker.exists():\n"
            "    marker.touch()\n"
            "    behavior = 'exit_2'\n"
            "if behavior not in {'no_usage', 'timeout'}:\n"
            "    tokens = (180, 0, 5) if behavior == 'retry' else (100, 40, 13)\n"
            "    usage = dict(zip(('input_tokens', 'cached_input_tokens', 'output_tokens'), tokens))\n"
            "    print(json.dumps({'type': 'turn.completed', 'usage': usage}), flush=True)\n"
            "if behavior == 'exit_2':\n"
            "    sys.exit(2)\n"
            "if behavior in {'timeout', 'known_timeout'}:\n"
            "    time.sleep(30)\n"
            "if behavior == 'missing_response':\n"
            "    sys.exit(0)\n"
            "path = Path(sys.argv[sys.argv.index('--output-last-message') + 1])\n"
            "patch = dict(operation='Specialize', target_node_ids=[],\n"
            "    domain=context['current_observation']['domain'], proposed_expression='A * x',\n"
            "    linear_parameters=['A'], nonlinear_parameters=[], parameter_constraints=[], basis_terms=[],\n"
            "    proposed_guard=[{'field': 'x', 'op': '>=', 'value': 0}],\n"
            "    requested_dependencies=['missing'] if behavior == 'rejected' else [],\n"
            "    feature_role_map=[], claim='Synthetic slope', falsifiable_predictions=[])\n"
            "payload = dict(scientific_rationale='synthetic', patches=[patch])\n"
            "if behavior == 'invalid_schema':\n"
            "    del payload['scientific_rationale']\n"
            "path.write_text('{truncated' if behavior == 'malformed_json' else json.dumps(payload))\n",
            encoding="utf-8",
        )
        executable.chmod(0o700)
        return executable

    return create


def _live_observation(evidence_id="live_fault", domain="d", step_index=0):
    return WorldObservation(evidence_id, step_index, domain, ("x",), ((1.0,), (2.0,), (3.0,)), (2.0, 4.0, 6.0), 0.01)


@pytest.mark.parametrize(("behavior", "status", "cost"), [
    ("exit_2", "cli_error", 116.0),
    ("malformed_json", "malformed_json", 116.0),
    ("no_usage", "unknown_usage", 0.0),
    ("timeout", "timeout", 0.0),
    ("known_timeout", "timeout", 116.0),
    ("missing_response", "malformed_json", 116.0),
    ("invalid_schema", "malformed_json", 116.0),
])
def test_live_cli_pauses_science_and_preserves_attempt_cost(synthetic_cli, tmp_path, behavior, status, cost):
    proposer = IsolatedGPTTheoryProposer(
        executable=str(synthetic_cli(behavior)), mode="live", max_retries=0,
        timeout_seconds=0.4 if "timeout" in behavior else 5.0, raw_events_dir=tmp_path / "raw",
    )
    theory = GlobalTheoryState()
    before = theory.theory_sha256()
    obs = _live_observation()
    engine = DialecticalRevisionEngine(arm="FullHegel", external_proposer=proposer)
    with pytest.raises(InfraExecutionPausedError) as paused:
        engine.hegel_step(theory, obs)
    assert theory.theory_sha256() == before
    assert theory.theory_version == 0 and theory.revision_history == []
    assert theory.obligations[obs.evidence_id].epistemic_status == "unresolved"
    error = paused.value
    receipt, = proposer.call_receipts
    attempt, = proposer.attempt_receipts
    assert error.receipt is receipt and error.call_uuid == receipt.call_uuid
    assert error.attempt_uuid == attempt["attempt_uuid"] and attempt in receipt.attempt_receipts
    assert receipt.bwrap_kernel_isolated and receipt.status == attempt["status"] == status
    assert receipt.usage_known is (cost > 0) and receipt.usage_unknown_attempt_count == int(cost == 0)
    assert receipt.scope1_v2_cost_units == attempt["scope1_v2_cost_units"] == cost
    assert proposer.usage_summary()["scope1_v2_cost_units"] == cost
    assert error.known_usage == ({"input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 13,
                                  "scope1_v2_cost_units": cost} if cost else None)
    raw_file = Path(error.raw_event_path)
    assert hashlib.sha256(raw_file.read_bytes()).hexdigest() == raw_file.stem == attempt["raw_event_sha256"]
    raw = json.loads(raw_file.read_bytes())
    assert raw["attempt_uuid"] == error.attempt_uuid
    assert json.loads(raw["stdout"].splitlines()[0])["repository_errno"] == errno.ENOENT
    if "timeout" in behavior:
        assert raw["timed_out"] is True


def test_bounded_retry_recovers_from_transient_cli_failure(synthetic_cli, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _s: None)
    proposer = IsolatedGPTTheoryProposer(
        executable=str(synthetic_cli("retry")), max_retries=1, raw_events_dir=tmp_path / "raw",
    )
    theory = GlobalTheoryState()
    engine = DialecticalRevisionEngine(arm="FullHegel", external_proposer=proposer)
    assert engine.hegel_step(theory, _live_observation()).contradiction_resolved
    receipt, = proposer.call_receipts
    first, second = proposer.attempt_receipts
    assert receipt.attempt_receipts == [first, second]
    assert first["attempt_uuid"] != second["attempt_uuid"]
    assert first["call_uuid"] == second["call_uuid"] == receipt.call_uuid
    assert [attempt["scope1_v2_cost_units"] for attempt in (first, second)] == [116.0, 200.0]
    assert [attempt["status"] for attempt in (first, second)] == ["cli_error", "ok"]
    assert receipt.status == "ok" and receipt.attempt_count == 2 and receipt.usage_unknown_attempt_count == 0
    assert receipt.scope1_v2_cost_units == proposer.usage_summary()["scope1_v2_cost_units"] == 316.0
    assert len(list((tmp_path / "raw").glob("*.json"))) == 2


def test_live_known_usage_with_host_rejected_patch_continues(synthetic_cli):
    proposer = IsolatedGPTTheoryProposer(executable=str(synthetic_cli("rejected")), max_retries=0)
    theory = GlobalTheoryState()
    engine = DialecticalRevisionEngine(arm="FullHegel", external_proposer=proposer)
    report = engine.hegel_step(theory, _live_observation())
    assert report.chosen_action == "LocalRefit" and report.contradiction_resolved
    receipt, = proposer.call_receipts
    assert receipt.status == "ok" and receipt.scope1_v2_cost_units == 116.0
    assert theory.verification_receipts.counts()["rejected_candidate_work"] >= 1
    assert proposer.attempt_receipts[0]["raw_event"]["known_usage"]["input_tokens"] == 100


def test_live_same_episode_resume_replays_completed_calls_and_keeps_prior_costs(synthetic_cli, tmp_path, monkeypatch):
    proposer = IsolatedGPTTheoryProposer(executable=str(synthetic_cli("success")), max_retries=0)
    theory = GlobalTheoryState()
    obs = _live_observation()
    paused_obs = _live_observation("second", "other", 1)
    diagnosis = ContradictionEngine.diagnose(theory, obs)
    patches = proposer(theory, obs, diagnosis)
    assert len(patches) == 1
    proposer.executable = str(synthetic_cli("exit_2"))
    with pytest.raises(InfraExecutionPausedError):
        DialecticalRevisionEngine(arm="FullHegel", external_proposer=proposer).hegel_step(theory, paused_obs)
    saved_receipts = json.loads(json.dumps([receipt.to_dict() for receipt in proposer.call_receipts]))
    theory = GlobalTheoryState.load_checkpoint(theory.save_checkpoint(tmp_path / "paused.json"))
    resumed = IsolatedGPTTheoryProposer(
        executable=str(synthetic_cli("success")), max_retries=0, prior_call_receipts=saved_receipts,
    )

    with monkeypatch.context() as replay_context:
        replay_context.setenv("HEGEL_BWRAP_BIN", str(tmp_path / "must-not-dispatch"))
        assert resumed(theory, obs, diagnosis) == patches
    assert len(resumed.call_receipts) == 2
    report = DialecticalRevisionEngine(arm="FullHegel", external_proposer=resumed).hegel_step(theory, paused_obs)
    assert report.contradiction_resolved
    assert [receipt.call_seq for receipt in resumed.call_receipts] == [1, 2, 3]
    assert resumed.usage_summary()["scope1_v2_cost_units"] == 348.0


@pytest.mark.parametrize("blocker", ["bwrap", "preflight"])
def test_live_custom_cli_refuses_dispatch_without_verified_isolation(synthetic_cli, tmp_path, monkeypatch, blocker):
    if blocker == "bwrap":
        monkeypatch.setenv("HEGEL_BWRAP_BIN", str(tmp_path / "absent-bwrap"))
    else:
        def reject(*args, **kwargs):
            raise RuntimeError("forced preflight failure")

        monkeypatch.setattr(BwrapCodexIsolationWrapper, "verify_kernel_isolation_preflight", reject)

    proposer = IsolatedGPTTheoryProposer(executable=str(synthetic_cli("success")), max_retries=0)
    theory = GlobalTheoryState()
    with pytest.raises(InfraExecutionPausedError, match="unavailable|forced preflight failure"):
        DialecticalRevisionEngine(arm="FullHegel", external_proposer=proposer).hegel_step(theory, _live_observation())
    assert proposer.use_bwrap_isolation
    attempt, = proposer.attempt_receipts
    assert attempt["raw_event"]["stdout"] == "" and attempt["returncode"] is None
    assert not theory.nodes


def test_explicit_live_mode_rejects_mock_callback():
    def mock(*_args):
        return []

    assert IsolatedGPTTheoryProposer(mock_response_fn=mock).mode == "mock"
    with pytest.raises(ValueError, match="live mode"):
        IsolatedGPTTheoryProposer(mode="live", mock_response_fn=mock)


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
