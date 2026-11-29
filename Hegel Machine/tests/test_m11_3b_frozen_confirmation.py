"""Zero-token tests for the frozen M11.3B protocol and its persistence boundary."""

from collections import Counter
from dataclasses import replace
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from hegel_machine.cognition.checkpoint_storage import read_json_checkpoint
from hegel_machine.cognition.m11_benchmark_worlds import (
    assert_world_zero_leakage,
    build_blind_multiworld_suite,
    build_canonical_dialectical_world,
    build_out_of_template_suite,
    build_topological_s1_to_s5_suite,
)
from hegel_machine.cognition.m11_contracts import SymbolicMechanism, TheoryPatch
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
from hegel_machine.cognition.m11_live_llm_bridge import build_m11_3_dev_suite
from hegel_machine.cognition.m11_theory_state import (
    GlobalTheoryState,
    build_feature_env,
    evaluate_basis_term,
    fit_symbolic_mechanism,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_m11_3b_frozen_confirmation as runner


def _rmse(mechanism, feature_names, rows, y, roles):
    environment = build_feature_env(feature_names, np.asarray(rows), roles)
    values = evaluate_basis_term(mechanism.expression, environment | mechanism.parameter_values)
    return float(np.sqrt(np.mean((values - y)**2)))


def _measurement_digest(obs):
    # The normal digest includes evidence ID and domain. Check actual measurements
    # as well, so a relabeled historical example cannot pass the overlap test.
    key = json.dumps([obs.x_rows, obs.y_values], separators=(",", ":")).encode()
    return hashlib.sha256(key).hexdigest()


@pytest.fixture(scope="module")
def worlds():
    return runner.build_m11_3b_frozen_suite()


def test_frozen_worlds_are_opaque_and_disjoint(worlds):
    assert len(worlds) == 32
    assert {world.seed for world in worlds} == set(range(20261211, 20261243))
    assert Counter(w.oracle_audit_metadata["stratum"] for w in worlds) == dict.fromkeys(runner.STRATA, 8)
    historical = [
        *build_m11_3_dev_suite(), *build_topological_s1_to_s5_suite(),
        *build_blind_multiworld_suite(), *build_out_of_template_suite(), build_canonical_dialectical_world(),
    ]
    current_observations = [ob for w in worlds for ob in w.observations]
    historical_observations = [ob for w in historical for ob in w.observations]
    for digester in (lambda ob: ob.observation_digest(), _measurement_digest):
        current = {digester(ob) for ob in current_observations}
        assert len(current) == len(current_observations)
        assert not current.intersection(map(digester, historical_observations))

    for index, world in enumerate(worlds):
        assert world.world_id == f"c3b_w{index:02d}"
        assert_world_zero_leakage(world)
        assert world.active_query_oracle is None
        for step, obs in enumerate(world.observations):
            assert obs.evidence_id == f"{world.world_id}_obs_{step:02d}"
            assert re.fullmatch(fr"{world.world_id}_d[0-3]", obs.domain)
            assert not obs.observable_context
        for probe in world.heldout_probes:
            assert re.fullmatch(fr"{world.world_id}_p\d\d", probe.probe_id)
            assert re.fullmatch(fr"{world.world_id}_d[0-3]", probe.domain)
            train_rows = {x for obs in world.observations if obs.domain == probe.domain for x in obs.x_rows}
            assert train_rows.isdisjoint(probe.x_rows)


def test_sparse_layout_and_paired_donor_controls(worlds):
    sparse = worlds[:8]
    controls = runner.build_m11_3b_sparse_donor_controls(worlds)
    assert len(controls) == 16
    for world in sparse:
        donor, target = world.observations
        assert [len(obs.x_rows) for obs in (donor, target)] == [48, 4]
        assert donor.feature_names == ("x0", "x1")
        assert target.feature_names == ("x2", "x3")
        spec = SymbolicMechanism.from_dict(world.oracle_audit_metadata["fit_cases"][0]["mechanism"])
        assert len(spec.linear_parameters) + len(spec.nonlinear_parameters) > len(target.x_rows)
        assert {p.domain for p in world.heldout_probes} == {donor.domain, target.domain}
        assert min(row[0] for row in world.heldout_probes[0].x_rows) > max(row[0] for row in donor.x_rows)
        assert min(row[1] for row in world.heldout_probes[1].x_rows) > max(row[1] for row in target.x_rows)
        variants = {w.oracle_audit_metadata["control"]: w for w in controls
                    if w.oracle_audit_metadata["primary_world_id"] == world.world_id}
        assert set(variants) == {"donor_deleted", "donor_corrupted"}
        for kind, control in variants.items():
            assert_world_zero_leakage(control)
            assert control.active_query_oracle is None
            assert control.observations[-1].x_rows == target.x_rows
            assert control.observations[-1].y_values == target.y_values
            assert len(control.heldout_probes) == 1
            assert control.heldout_probes[0].x_rows == world.heldout_probes[1].x_rows
            assert control.heldout_probes[0].y_values == world.heldout_probes[1].y_values
            if kind == "donor_deleted":
                assert len(control.observations) == 1
            else:
                assert len(control.observations) == 2
                assert control.observations[0].x_rows == donor.x_rows
                assert control.observations[0].y_values != donor.y_values


def test_shared_counterexample_allows_retention_and_propagation(worlds):
    for world in worlds[8:16]:
        metadata = world.oracle_audit_metadata
        assert [int(ob.domain[-1]) for ob in world.observations] == [0, 0, 1, 2, 3, 2]
        before, after = metadata["fit_cases"]
        biased = SymbolicMechanism.from_dict(before["mechanism"])
        corrected = SymbolicMechanism.from_dict(after["mechanism"])
        assert biased.parameter_values["k"] != corrected.parameter_values["k"]
        assert metadata["pre_counterexample_step"] == 4
        for obs in world.observations[:-1]:
            assert _rmse(corrected, obs.feature_names, obs.x_rows, obs.y_values, after["roles"]) < obs.tolerance
        obs = world.observations[-1]
        assert _rmse(biased, obs.feature_names, obs.x_rows, obs.y_values, before["roles"]) > 5 * obs.tolerance
        probe = next(p for p in world.heldout_probes if p.probe_id == metadata["propagation_probe_id"])
        assert probe.domain.endswith("_d3") and probe.active_after_step == obs.step_index
        assert _rmse(biased, probe.feature_names, probe.x_rows, probe.y_values, before["roles"]) > probe.tolerance
        assert _rmse(corrected, probe.feature_names, probe.x_rows, probe.y_values, after["roles"]) < probe.tolerance


def test_retroactive_panels_and_negative_control_shapes(worlds):
    for world in worlds[16:24]:
        early, discovery, late = world.observations[1:]
        assert world.oracle_audit_metadata["delayed_anomaly_evidence_id"] == early.evidence_id
        assert [len(obs.x_rows) for obs in (early, discovery, late)] == [4, 48, 4]
        assert [int(obs.domain[-1]) for obs in world.observations] == [0, 1, 0, 1]
        probe, = world.heldout_probes
        assert probe.domain == early.domain == late.domain
        assert probe.active_after_step == 3
        assert min(x[1] for x in probe.x_rows) > max(x[1] for x in early.x_rows + late.x_rows)
        theory = GlobalTheoryState()
        engine = DialecticalRevisionEngine(arm="FullHegel", active_query_oracle=None)
        engine.hegel_step(theory, world.observations[0])
        assert not engine.hegel_step(theory, early).contradiction_resolved
    assert Counter(w.oracle_audit_metadata["negative_kind"] for w in worlds[24:]) == {
        "white_noise": 3, "false_commonality": 3, "divergent_withdrawal": 2,
    }
    for world in worlds[30:]:
        before, after = world.oracle_audit_metadata["fit_cases"]
        old = SymbolicMechanism.from_dict(before["mechanism"])
        new = SymbolicMechanism.from_dict(after["mechanism"])
        assert old.parameter_values["a"] != new.parameter_values["a"]
        for obs in world.observations[:3]:
            assert _rmse(old, obs.feature_names, obs.x_rows, obs.y_values, before["roles"]) < obs.tolerance
        target = world.observations[-1]
        assert _rmse(old, target.feature_names, target.x_rows, target.y_values, after["roles"]) > target.tolerance
        assert _rmse(new, target.feature_names, target.x_rows, target.y_values, after["roles"]) < target.tolerance


def test_every_frozen_family_fits_without_truth_parameter_seeds(worlds):
    fit_expressions = set()
    for world in worlds:
        for case in world.oracle_audit_metadata["fit_cases"]:
            truth = SymbolicMechanism.from_dict(case["mechanism"])
            fit_expressions.add(truth.expression)
            template = replace(truth, parameter_values={})
            obs = world.observations[case["step"]]
            fitted = fit_symbolic_mechanism(template, obs.feature_names, obs.x_rows, obs.y_values, case["roles"])
            assert _rmse(fitted, obs.feature_names, obs.x_rows, obs.y_values, case["roles"]) < 0.01, obs.evidence_id
    assert fit_expressions == {expression for expression, _, _ in runner.FORMULAS.values()}


def _fixture_discovery(world):
    """Supply a correct expression in a wiring test and let the host fit it."""
    case = world.oracle_audit_metadata["fit_cases"][0]
    mechanism = SymbolicMechanism.from_dict(case["mechanism"])

    def propose(state, obs, diagnosis, blanket):
        if obs.step_index != case["step"]:
            return []
        targets = tuple(node.node_id for node in state.active_nodes(obs.domain))
        return TheoryPatch(
            operation="Generalize" if targets else "Specialize", target_node_ids=targets,
            domain=obs.domain, base_theory_sha256=state.theory_sha256(),
            proposed_expression=mechanism.expression, feature_role_map=case["roles"],
            linear_parameters=mechanism.linear_parameters, nonlinear_parameters=mechanism.nonlinear_parameters,
            parameter_constraints=mechanism.parameter_constraints,
            proposed_guard=None if targets else ({"field": "x0", "op": ">=", "value": 0.0},),
        )
    return propose


def test_strong_comparator_transports_guarded_donor(worlds):
    for world in (worlds[0], worlds[6]):
        theory = GlobalTheoryState()
        engine = DialecticalRevisionEngine(arm="WormholeDAG", external_proposer=_fixture_discovery(world))
        reports = [engine.hegel_step(theory, obs) for obs in world.observations]
        assert reports[-1].chosen_action == "Unify"
        assert all(runner.score_probe(theory, probe)["passed"] for probe in world.heldout_probes)
        donor, target = world.observations
        assert theory.active_nodes(donor.domain)[0].scope_guard == [{"field": "x0", "op": ">=", "value": 0.0}]
        assert theory.active_nodes(target.domain)[0].scope_guard == [{"field": "x3", "op": ">=", "value": 0.0}]
        assert not runner._shared_bindings(theory)


def test_shared_reweight_retroactive_resolution_and_withdrawal_are_reachable(worlds):
    for world in [*worlds[8:24], *worlds[30:]]:
        theory = GlobalTheoryState()
        engine = DialecticalRevisionEngine(arm="FullHegel", external_proposer=_fixture_discovery(world))
        reports = [engine.hegel_step(theory, obs) for obs in world.observations[:-1]]
        probe = world.heldout_probes[-1]
        prior = runner.score_probe(theory, probe)
        prior_shared = runner._shared_bindings(theory)
        report = engine.hegel_step(theory, world.observations[-1])
        assert runner.score_probe(theory, probe)["passed"]
        assert not runner._retention_violations(theory)
        stratum = world.oracle_audit_metadata["stratum"]
        if stratum == runner.STRATA[1]:
            assert report.chosen_action == "AncestorReweight"
            assert not prior["passed"]
            node, = prior_shared.values()
            assert node["symbolic"] and len(node["bindings"]) == 4
        elif stratum == runner.STRATA[2]:
            assert not reports[1].contradiction_resolved
            assert report.chosen_action == "Unify"
            assert report.retroactively_resolved_ids == [world.observations[1].evidence_id]
        else:
            donor, target = (f"{world.world_id}_d{i}" for i in (0, 1))
            node_id, = prior_shared
            assert prior_shared[node_id]["symbolic"] and prior_shared[node_id]["bindings"] == [donor, target]
            assert report.chosen_action == "LocalRefit"
            assert runner._shared_bindings(theory)[node_id]["bindings"] == [donor]
            assert theory.active_nodes(target)[0].metadata["symbolic_mechanism"]
            assert runner.score_probe(theory, world.heldout_probes[0])["passed"]


@pytest.mark.parametrize("status, predictions, expected", [
    ("VALID_IN_SCOPE", [1.5, 2.5], 2.0),
    ("EXTRAPOLATED_UNVERIFIED", [1.25, 2.25], 1.0),
    ("VALID_IN_SCOPE", [100., 100.], 10.0),
    ("VALID_IN_SCOPE", [math.nan, 2.0], 10.0),
    ("OUT_OF_SCOPE", [1.0, 2.0], 10.0),
    ("EXECUTION_ERROR", [1.0, 2.0], 10.0),
    (None, None, 10.0),
])
def test_normalized_loss_fails_closed(worlds, status, predictions, expected):
    probe = replace(worlds[0].heldout_probes[0], x_rows=((1., 0.), (2., 0.)), y_values=(1., 2.), tolerance=0.25)
    theory = None
    if status:
        prediction = SimpleNamespace(
            execution_status=status, explanation_path=["leaf"], values=predictions, valid_mask=(True, True),
        )
        theory = SimpleNamespace(predict_rows_detailed=lambda *args, **kwargs: prediction)
    result = runner.score_probe(theory, probe)
    assert result["normalized_loss"] == expected
    assert result["passed"] is (expected <= 1.0)


def test_frozen_stratified_bootstrap_and_exact_tests():
    groups = dict(zip(runner.STRATA, ([1.0] * 8, [2.0] * 8, [3.0] * 8, [4.0] * 8)))
    analysis = runner.paired_analysis(groups)
    assert analysis["mean_delta"] == 2.5
    assert analysis["stratified_bootstrap_95_ci"] == [2.5, 2.5]
    assert analysis["sign_test"] == {"W": 32, "L": 0, "T": 0, "p_value_two_sided": 2 / 2**32}
    assert analysis["wilcoxon_signed_rank"]["p_value_two_sided"] == 2 / 2**32

    # An independently enumerated tied-rank example with a zero difference.
    tied = [1.0, -1.0, 2.0, 2.0, 0.0]
    ranks = [1.5, 1.5, 3.5, 3.5]
    exact = sum(abs(sum(s * r for s, r in zip(signs, ranks))) >= 7
                for signs in itertools.product((-1, 1), repeat=4)) / 16
    analysis = runner.paired_analysis({runner.STRATA[0]: tied})
    assert analysis["wilcoxon_signed_rank"]["p_value_two_sided"] == exact
    assert analysis["sign_test"] == {"W": 3, "L": 1, "T": 1, "p_value_two_sided": 0.625}


def _mock_protocol():
    return {"mode": "mock", "model": "gpt-6.2-sol", "reasoning_effort": "high", "run_nonce": "test"}


def test_recovers_call_after_raw_output_before_step_commit(worlds, tmp_path, monkeypatch):
    class InterruptedWrite(RuntimeError):
        pass

    world = worlds[0]
    job = (world, runner.FULL, _mock_protocol(), tmp_path)
    key = f"{world.world_id}__{runner.FULL}"
    journal = runner.EpisodeJournal(tmp_path, key)
    original_write = runner.EpisodeJournal.save_call
    original_dispatch = runner.JournaledProposer._dispatch_mock

    def interrupt_before_receipt(self, seq, data):
        if seq == 2 and "status" in data:
            raise InterruptedWrite
        original_write(self, seq, data)

    def metered_response(self, *args):
        response = original_dispatch(self, *args)
        if self._call_seq == 2:
            response["usage"] = {"prompt_tokens": 125, "cached_tokens": 17, "completion_tokens": 20}
        return response

    with monkeypatch.context() as patch:
        patch.setattr(runner.EpisodeJournal, "save_call", interrupt_before_receipt)
        patch.setattr(runner.JournaledProposer, "_dispatch_mock", metered_response)
        patch.setattr(runner.JournaledProposer, "attempt_scope1_limit", lambda self: 200)
        with pytest.raises(InterruptedWrite):
            runner.run_episode(job)
    checkpoint = tmp_path / "checkpoints" / f"{key}.json"
    prefix, = read_json_checkpoint(checkpoint)["step_reports"]
    intent = read_json_checkpoint(journal.calls / "c0002.json")
    assert intent["in_flight"] == 1
    event_path = journal.attempt_path(2, 1)
    expected = json.loads(event_path.read_text())["call_uuid"]
    event_mtime = event_path.stat().st_mtime_ns

    result = runner.run_episode(job)
    assert result["status"] == "completed"
    assert result["safety_gates"] == dict.fromkeys(runner.GATES, 0)
    assert read_json_checkpoint(checkpoint)["step_reports"][0] == prefix
    calls = journal.saved_calls(runner._arm_spec(runner.FULL)["allowed_operations"])
    recovered, = [r for r in calls if r["evidence_id"] == world.observations[1].evidence_id]
    assert recovered["call_uuid"] == expected
    assert recovered["status"] == "ok"
    assert recovered["usage_unknown_attempt_count"] == 0
    assert result["cost_ledger"]["scope1_v2_known_tenths"] == 1897
    assert event_path.stat().st_mtime_ns == event_mtime


def test_recovers_undelivered_usage_as_unknown(worlds, tmp_path, monkeypatch):
    class InterruptedDispatch(BaseException):
        pass

    world = worlds[0]
    key = f"{world.world_id}__{runner.FULL}"
    job = (world, runner.FULL, _mock_protocol(), tmp_path)
    journal = runner.EpisodeJournal(tmp_path, key)
    base_intent = runner.JournaledProposer._begin_attempt

    def interrupt_at_dispatch(self, sandbox_dir):
        base_intent(self, sandbox_dir)
        raise InterruptedDispatch

    # An interruption before a result must preserve the durable dispatch intent.
    with monkeypatch.context() as patch:
        patch.setattr(runner.JournaledProposer, "_begin_attempt", interrupt_at_dispatch)
        with pytest.raises(InterruptedDispatch):
            runner.run_episode(job)
    receipt, = journal.saved_calls(runner._arm_spec(runner.FULL)["allowed_operations"])
    ledger = runner._cost_ledger([receipt])
    assert receipt["status"] == "interrupted"
    assert ledger["usage_unknown_attempt_count"] == 1
    assert ledger["scope1_v2_display"] == "0 + u"
    assert journal.audit([receipt])["N_unaccounted_dispatch"] == 1


def test_infrastructure_pause_resumes_from_same_committed_prefix(worlds, tmp_path, monkeypatch):
    world = worlds[0]
    job = (world, runner.FULL, _mock_protocol(), tmp_path)
    key = f"{world.world_id}__{runner.FULL}"
    checkpoint = tmp_path / "checkpoints" / f"{key}.json"
    dispatch = runner.JournaledProposer._dispatch_mock

    def fail_second_call(self, *args):
        response = dispatch(self, *args)
        if self._call_seq == 2:
            raise RuntimeError("Injected transport failure")
        return response

    with monkeypatch.context() as patch:
        patch.setattr(runner.JournaledProposer, "_dispatch_mock", fail_second_call)
        paused = runner.run_episode(job)
    assert paused["status"] == "paused"
    assert paused["completed_steps"] == 1
    assert paused["metrics"] is None
    assert paused["cost_ledger"]["scope1_v2_display"] == "0 + u"
    saved = read_json_checkpoint(checkpoint)
    assert list(saved["theory"]["obligations"]) == [world.observations[0].evidence_id]

    completed = runner.run_episode(job)
    assert completed["status"] == "completed"
    assert completed["cost_ledger"]["usage_unknown_attempt_count"] == 1
    assert completed["safety_gates"] == dict.fromkeys(runner.GATES, 0)
    journal = runner.EpisodeJournal(tmp_path, key)
    calls = journal.saved_calls(runner._arm_spec(runner.FULL)["allowed_operations"])
    assert [r["status"] for r in calls] == ["ok", "exception", "ok"]
    assert calls[1]["evidence_id"] == calls[2]["evidence_id"]
    assert calls[1]["base_theory_sha256"] == calls[2]["base_theory_sha256"]
    assert read_json_checkpoint(checkpoint)["step_reports"][0] == saved["step_reports"][0]


def test_budget_admission_stops_before_dispatch(worlds, tmp_path, monkeypatch):
    spec = runner._arm_spec(runner.FULL)
    journal = runner.EpisodeJournal(tmp_path, "admission")
    proposer = runner.JournaledProposer(journal, spec, _mock_protocol(), "test")
    obs, *_ = worlds[0].observations
    theory = GlobalTheoryState()
    monkeypatch.setattr(proposer, "_dispatch_mock", lambda *a: pytest.fail("mock dispatch"))
    monkeypatch.setattr(proposer, "mock_response_fn", proposer._dispatch_mock)

    proposer.call_receipts = [None] * runner.MAX_LOGICAL_CALLS
    assert proposer(theory, obs, None) == []
    assert proposer.budget_exhaustion == "logical_calls"

    def usage(prompt, output, *, unknown=0):
        return SimpleNamespace(to_dict=lambda: {
            "call_uuid": "known", "prompt_tokens": prompt, "cached_tokens": 0,
            "completion_tokens": output, "usage_unknown_attempt_count": unknown,
        })

    proposer.call_receipts = [usage(0, 50_000)]
    assert proposer(theory, obs, None) == []
    assert proposer.budget_exhaustion == "scope1_v2"

    monkeypatch.setattr(proposer, "attempt_scope1_limit", lambda: 50)
    proposer.call_receipts = [usage(199_901, 0, unknown=1)]
    assert proposer(theory, obs, None) == []
    assert proposer.budget_exhaustion == "scope1_v2"

    monkeypatch.setattr(proposer, "attempt_scope1_limit", lambda: None)
    proposer.require_hard_transport_v2_ceiling = True
    with pytest.raises(runner.LiveBudgetUnavailable):
        proposer(theory, obs, None)
    assert not list(journal.raw.iterdir())
    assert not list(journal.calls.iterdir())
    proposer.require_hard_transport_v2_ceiling = False
    proposer.call_receipts = [usage(200_000, 0)]
    assert proposer(theory, obs, None) == []
    assert proposer.budget_exhaustion == "scope1_v2"


def test_mock_cli_stratified_slice_and_resume_are_conserved(tmp_path):
    out_dir = tmp_path / "confirmation"
    command = [
        sys.executable, "-W", "error", str(ROOT / "scripts" / "run_m11_3b_frozen_confirmation.py"),
        "--mode", "mock", "--worlds", "smoke4", "--max-workers", "4",
        "--out-dir", str(out_dir), "--include-donor-controls",
    ]

    def invoke(*args):
        result = subprocess.run([*command, *args], cwd=ROOT, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        assert not result.stderr

    invoke()
    summary = json.loads((out_dir / runner.SUMMARY_NAME).read_text())
    assert summary["status"] == "completed" and not summary["confirmation_eligible"]
    assert summary["n_selected_primary_worlds"] == 4
    assert summary["protocol"]["B_query"] == 0
    assert summary["safety_gates"] == dict.fromkeys(runner.GATES, 0)
    assert summary["donor_controls_safety_gates"] == dict.fromkeys(runner.GATES, 0)
    assert len(summary["primary_episodes"]) == 16
    assert len(summary["donor_control_episodes"]) == 8
    assert Counter(row["stratum"] for row in summary["primary_episodes"]) == dict.fromkeys(runner.STRATA, 4)
    for episode in summary["primary_episodes"]:
        metrics = episode["metrics"]
        losses = []
        for probe in metrics["normalized_probe_results"]:
            expected = min(10, probe["rmse"] / probe["epsilon"]) if probe["rmse"] is not None else 10
            assert probe["normalized_loss"] == expected
            losses.append(expected)
        assert metrics["normalized_loss"] == pytest.approx(sum(losses) / len(losses))
        assert metrics["revision_cost"]["total_active_queries"] == 0

    comparison = summary["primary_comparison"]
    delta = sum(comparison["world_deltas"].values()) / 4
    stats = comparison["analysis"]
    assert stats["n_pairs"] == 4
    assert stats["mean_delta"] == pytest.approx(delta)
    assert stats["stratified_bootstrap_95_ci"] == pytest.approx([delta, delta])
    assert sum(stats["sign_test"][k] for k in ("W", "L", "T")) == 4
    assert summary["cohorts"]["positive_worlds"]["completed_pairs"] == 3

    calls = [json.loads(line) for line in (out_dir / runner.RECEIPTS_NAME).read_text().splitlines()]
    assert len({r["call_uuid"] for r in calls}) == len(calls) > 0
    assert all(r["total_tokens"] == r["usage_unknown_attempt_count"] == 0 for r in calls)
    assert all(r["arm_label"] != "ZeroToken_FullHegel" for r in calls)
    for name, diagnostic in (("primary_32_worlds_cost_ledger", False), ("donor_controls_cost_ledger", True)):
        cost = summary[name]
        selected = [r for r in calls if bool(r["control"]) == diagnostic]
        assert cost["conservation"]["conserved"]
        assert cost["total"]["call_count"] == len(selected) > 0
        assert cost["total"]["total_tokens"] == cost["total"]["usage_unknown_attempt_count"] == 0
    for call in calls:
        for attempt in call["attempt_receipts"]:
            path = Path(attempt["raw_event_path"])
            assert path.suffix == ".jsonl" and path.is_relative_to(out_dir / "raw_events")
            assert hashlib.sha256(path.read_bytes()).hexdigest() == attempt["raw_event_sha256"]

    contents = {p.relative_to(out_dir).as_posix(): p.read_bytes() for p in out_dir.rglob("*") if p.is_file()}
    manifest = dict(line.split("  ", 1)[::-1] for line in contents["SHA256SUMS.txt"].decode().splitlines())
    assert set(manifest) == contents.keys() - {"SHA256SUMS.txt"}
    assert all(hashlib.sha256(contents[name]).hexdigest() == digest for name, digest in manifest.items())
    assert len(list((out_dir / "checkpoints").glob("c3b*.json"))) == 24
    times = {name: (out_dir / name).stat().st_mtime_ns for name in contents}
    invoke("--resume")
    assert all((out_dir / name).stat().st_mtime_ns == mtime for name, mtime in times.items())
    assert all((out_dir / name).read_bytes() == data for name, data in contents.items())
