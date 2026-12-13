"""Offline campaign, extraction, ledger, failure and restart controls."""

from dataclasses import asdict
from hashlib import sha256
import json
from math import fsum
import signal
import subprocess
from unittest.mock import MagicMock, call

import pytest

from ha_hegel_b2 import checkpoint as cp, cli_client, lean_verifier as lean
from ha_hegel_b2.bprr import client, metrics, panels, refute, repair, runner, scope

HEADER = """import Mathlib.Tactic.Linarith
import Mathlib.Tactic.PushNeg
import Mathlib.Tactic.Use
import Aesop"""
ROW = dict(id="main_true", header=HEADER, order=list(panels.ARMS),
           formal_statement="theorem main_true (n : ℕ) : True := by sorry")
FENCE = "```lean-refute\nintro h\nexact h\n```"
PREFIX = "let m := (0 : ℕ)\nhave ht : m = 0 := by rfl"
BAD = PREFIX + "\nhave bad : n + m > 0 := by\n  omega\ntrivial"
USAGE = dict(input_tokens=11, cached_input_tokens=9, output_tokens=6, reasoning_output_tokens=4)


def read(path):
    return json.loads(path.read_text())


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected call during an offline run or replay")


@pytest.fixture(autouse=True)
def no_model(monkeypatch):
    live_response = client.live_response
    monkeypatch.setattr(cli_client, "live_response", forbidden)
    monkeypatch.setattr(client, "live_response", forbidden)
    return live_response


def fail(line=7):
    return lean.LeanVerifyResult(False, False, [lean._error(line, 4, "tactic failed")],
                                 1, "original diagnostic", PREFIX)


def good():
    return lean.LeanVerifyResult(True, False, [], 0, "")


def certificate(role):
    kind, action = runner._ACTIONS[role]
    mode = {"whole": "whole", "local": "sub", "sidecar": "vacuous"}[role]
    return scope.CertificateResult(True, scope.DecisionKind(kind), action, elapsed_sec=3.,
                                   certificate_source="kernel_certified", status="kernel_certified",
                                   checks=1, ledger=(dict(elapsed_sec=3., mode=mode,
                                                          status="kernel_certified"),))


def test_real_extraction_nested_have_after_context_and_invalid_fence():
    body = """classical
let m := 0
have ht : m = 0 := by rfl
have outside : True := by
  have bad : ¬ (∀ n : Nat, n > 0) := by
    intro h
    have tmp := h m
    omega
  trivial
exact outside"""
    raw = "```lean\n" + body + "\n```\n```lean-refute\nsorry\n```"
    assert refute.extract_proof_body(raw) == body
    result = refute.attempt_whole_refutation(
        HEADER, "theorem positive (n : ℕ) : n > 0 := by sorry", raw, body, fail())
    assert result.certified and result.action == "TERMINATE_THEOREM_REFUTED"
    assert result.checks == 1 and result.elapsed_sec > 0
    assert [r["origin"] for r in result.ledger] == ["lean-refute", "have bad"]
    assert "have ht" in result.ledger[1]["tactics"]


@pytest.mark.parametrize("stage", ["a", "b_diag"])
def test_real_mock_end_to_end(tmp_path, monkeypatch, stage):
    """All interventions, verification and audit in this test go through real lean_box."""
    row = ROW if stage == "b_diag" else dict(ROW, formal_statement="theorem main_true : False := sorry")
    monkeypatch.setattr(panels, "load_panel", lambda _: [row])
    replies = (BAD, "trivial", "trivial", "trivial") if stage == "b_diag" else (FENCE,) * 4
    monkeypatch.setattr(runner, "_MOCK", replies)
    result = runner.run(tmp_path, stage=stage)
    if stage == "a":
        assert result["calls"] == 10
        assert result["totals"]["proved"] == 0
        assert result["totals"]["certified_refuted"] == result["totals"]["refute_checks"] == 2
        assert result["totals"]["lean_refute_sec"] > 0
    else:
        assert result["calls"] == 4
        assert result["expansion_gate"]["count"] == 1
        assert result["totals"]["proved"] == 2 and not result["totals"]["certified_refuted"]
        attempts = read(tmp_path / "001-01.json")["attempts"]
        intervention = attempts[0]["refute"]
        assert intervention["verified_prefix"] == PREFIX
        assert intervention["subgoal_name"] == "bad" and intervention["checks"] == 2
        assert "n := 0" in intervention["feedback"]
        assert "[CERTIFIED FALSE SUBGOAL]" in runner.prompt(row, stage, "01", attempts[:1])
        assert "CERTIFIED" not in runner.prompt(row, stage, "00", attempts[:1])
    assert result["totals"]["lean_vacuity_sec"] > 0
    monkeypatch.setattr(lean, "_run_lean", forbidden)
    assert runner.run(tmp_path, stage=stage) == result


def test_whole_priority_budget_and_inferred_have(monkeypatch):
    body = """have aux : True := by
  let z := 1
  trivial
have outer : True := by
  have bprr_refutation := Not.intro id
  trivial
have z : False := by trivial"""
    checked = []

    def verify(h, s, tactics, **kwargs):
        checked.append(tactics)
        return scope.CertificateResult(checks=1, elapsed_sec=0.5)

    monkeypatch.setattr(scope, "verify_whole_refutation", verify)
    result = refute.attempt_whole_refutation(HEADER, "", FENCE, body, fail(), max_checks=4)
    assert checked[0] == "intro h\nexact h"
    assert "have bprr_refutation" in checked[1] and checked[1].count("let z") == 1
    assert not result.certified and result.checks == len(checked) == 2 and result.elapsed_sec == 1.
    assert not refute.attempt_whole_refutation(HEADER, "", FENCE, body, good()).checks
    assert not refute.extract_proof_body(FENCE)


@pytest.mark.parametrize("body,offset", [
    ("clear n\nhave bad : False := by omega", 1),
    ("intro n; clear n\nhave bad : False := by omega", 1),
    ("rcases h with ⟨x, y⟩ | ⟨x, y⟩\nhave bad : x = y := by omega", 1),
    ("-- have bad : False := by omega\ntrivial", 0),
    ("have outside : True := by\n  have bad : False := by omega", 2),
    (BAD, 0), (BAD, 4),
])
def test_no_imprecise_or_unbound_subgoal_probes(body, offset, monkeypatch):
    monkeypatch.setattr(scope, "verify_subgoal_refutation", forbidden)
    original = fail(HEADER.count("\n") + 4 + offset)
    original.verified_prefix = ""
    result = refute.attempt_subgoal_refutation(HEADER, ROW["formal_statement"], body, original)
    assert not result.certified and not result.checks


@pytest.mark.parametrize("stmt,body", [
    ("theorem main_true : ∀ n : ℕ, n = n := by sorry",
     "intro n\nhave bad : n > 0 := by\n  omega\nrfl"),
    ("theorem main_true : True := by sorry",
     "obtain ⟨n, hn⟩ : ∃ k : ℕ, k = 0 := ⟨0, rfl⟩\nhave bad : n > 0 := by\n  omega\ntrivial"),
])
def test_context_extending_intro_and_obtain_subgoal_probes_allowed(stmt, body):
    original = lean.verify_proof(HEADER, stmt, body)
    assert not original.proved
    result = refute.attempt_subgoal_refutation(HEADER, stmt, body, original)
    assert result.certified and result.action == "PRUNE_SUBGOAL_CONTINUE_MAIN"
    assert result.checks >= 1


@pytest.fixture
def synthetic(monkeypatch):
    """Deterministic charges and decisive outcomes for interruption equivalence."""
    calls = []

    def request(text, turn, config):
        calls.append(text)
        body = BAD if turn <= 2 else "trivial"
        return cli_client.LLMResponse(f"```lean\n{body}\n```\n{FENCE}", USAGE, 10.)

    def edit(h, s, body, result):
        assert body == BAD and result.raw_output == "original diagnostic"
        return False, None, None, dict(checks=2, elapsed_sec=2.,
                                       ledger=[dict(elapsed_sec=1.)] * 2)

    monkeypatch.setattr(runner, "monotonic", lambda: 0.)
    monkeypatch.setattr(runner, "_request", request)
    monkeypatch.setattr(lean, "verify_proof",
                        lambda h, s, b: good() if b == "trivial" else fail(7 + h.count("\n")))
    monkeypatch.setattr(repair, "attempt_local_repair", edit)
    monkeypatch.setattr(scope, "verify_whole_refutation", lambda *a, **k: certificate("whole"))
    monkeypatch.setattr(scope, "verify_subgoal_refutation", lambda *a, **k: certificate("local"))
    monkeypatch.setattr(scope, "audit_premise_vacuity", lambda *a, **k: scope.CertificateResult(
        checks=1, elapsed_sec=1., ledger=(dict(elapsed_sec=1.),)))
    return calls


@pytest.mark.parametrize("stage,n", [("a", 32), ("b_diag", 12)])
def test_full_frozen_factorial_and_conservation(tmp_path, monkeypatch, stage, n, synthetic):
    report = runner.run(tmp_path, stage=stage, arms="00,10,01,11")
    assert len(report["rows"]) == len(list(tmp_path.glob("[0-9]*-*.json"))) == 4 * n
    assert set(report["contrasts"]) == {
        "11 vs 10", "11 vs 00", "10 vs 00", "01 vs 00", "11 vs Stop-at-2"}
    totals = report["totals"]
    assert report["arms"]["00"]["proved"] == n
    assert report["arms"]["Stop-at-2"]["calls"] == 2*n
    assert not report["arms"]["Stop-at-2"]["proved"]
    assert totals["calls"] == len(synthetic) == (8 if stage == "a" else 12) * n
    for field, value in USAGE.items():
        assert totals[field] == len(synthetic) * value
    assert totals["tokens"] == 17 * len(synthetic)
    assert totals["repair_checks"] == (6 if stage == "a" else 8)*n
    assert totals["model_sec"] == 10 * len(synthetic)
    assert totals["lean_vacuity_sec"] == totals["vacuity_checks"] == 4*n
    delta = report["contrasts"]["11 vs Stop-at-2"]["mean_delta"]
    assert delta["decision_active_sec"] == (-5 if stage == "a" else 14)
    assert delta["audit_active_sec"] == 1
    for r in [totals, delta, *report["rows"], *report["stop_at_2"], *report["arms"].values()]:
        assert r["decision_active_sec"] == sum(r[k] for k in (
            "model_sec", "lean_verify_sec", "lean_repair_sec", "lean_refute_sec"))
        assert r["audit_active_sec"] == r["lean_vacuity_sec"]
        assert r["total_active_sec"] == r["decision_active_sec"] + r["audit_active_sec"]
        assert r["repair_checks"] == r["lean_repair_sec"]
        assert r["refute_checks"] * 3 == r["lean_refute_sec"]
    assert report["rates"].keys() == report["arms"].keys()
    for arm, counts in report["arms"].items():
        assert report["rates"][arm] == dict(
            proved_rate=counts["proved"] / n,
            refutation_coverage_rate=counts["certified_refuted"] / n,
            sidecar_vacuous_rate=counts["sidecar_vacuous"] / n)
    if stage == "a":
        assert totals["certified_refuted"] == 2*n and totals["proved"] == 2*n
        assert report["contrasts"]["11 vs 10"]["losses"] == n
        assert "expansion_gate" not in report
    else:
        assert not totals["certified_refuted"] and totals["proved"] == 4*n
    assert not (tmp_path / "pending.json").exists()
    monkeypatch.setattr(runner, "_request", forbidden)
    monkeypatch.setattr(lean, "verify_proof", forbidden)
    monkeypatch.setattr(scope, "audit_premise_vacuity", forbidden)
    assert runner.run(tmp_path, stage=stage, arms=panels.ARMS) == report


@pytest.fixture
def one(monkeypatch, synthetic):
    monkeypatch.setattr(panels, "load_panel", lambda _: [ROW])
    return synthetic


@pytest.mark.parametrize("boundary", [
    "response", "original", "repair", "refute", "vacuity", "receipt", "cursor",
])
def test_each_committed_boundary_resumes_exactly_once(tmp_path, monkeypatch, one, boundary):
    control = runner.run(tmp_path / "control")
    expected = one.copy()
    one.clear()
    out = tmp_path / "interrupted"
    save = cp.save

    def crash(path, record):
        save(path, record)
        if (path.name == "pending.json" and boundary in record and
                "verification_in_progress" not in record or
                boundary == "receipt" and path.name == "001-00.json" or
                boundary == "cursor" and path.name == "cursor.json"):
            raise RuntimeError("power loss")

    with monkeypatch.context() as m:
        m.setattr(cp, "save", crash)
        with pytest.raises(RuntimeError, match="power loss"):
            runner.run(out)
    assert runner.run(out) == control
    assert one == expected
    for path in (tmp_path / "control").glob("*.json"):
        assert read(path) == read(out / path.name)


@pytest.mark.parametrize("boundary", ["request", "original", "repair", "refute", "vacuity"])
def test_ambiguous_charges_never_reissued(tmp_path, monkeypatch, one, boundary):
    def lose(*args, **kwargs):
        pending = read(tmp_path / "pending.json")
        if boundary == "request":
            assert "response" not in pending
        else:
            assert pending["verification_in_progress"] == boundary and "response" in pending
        raise TimeoutError("unknown result")

    owner, attr = {"request": (runner, "_request"), "original": (lean, "verify_proof"),
                   "repair": (repair, "attempt_local_repair"),
                   "refute": (scope, "verify_whole_refutation"),
                   "vacuity": (scope, "audit_premise_vacuity")}[boundary]
    with monkeypatch.context() as m:
        m.setattr(owner, attr, lose)
        with pytest.raises(TimeoutError):
            runner.run(tmp_path)
    monkeypatch.setattr(runner, "_request", forbidden)
    with pytest.raises(ValueError, match="Interrupted"):
        runner.run(tmp_path)


def test_scope_actions_and_sidecar_noninterference(tmp_path, monkeypatch, one):
    monkeypatch.setattr(scope, "audit_premise_vacuity", lambda *a, **k: certificate("sidecar"))
    result = runner.run(tmp_path, stage="b_diag", arms=panels.ARMS)
    assert result["totals"]["proved"] == result["totals"]["sidecar_vacuous"] == 4
    assert result["calls"] == 12 and not result["totals"]["certified_refuted"]
    assert result["expansion_gate"]["count"] == 1 and not result["expansion_gate"]["passed"]
    assert sum("CERTIFIED FALSE SUBGOAL" in text for text in one) == 4
    assert one[:3] == one[3:6]  # Failed edits never change the next prompt.
    assert all("lean-refute" not in text for text in one)
    assert "original diagnostic" in one[1] and PREFIX in one[1]


def test_stop_at_2_separates_audit_cost_on_an_early_proof(tmp_path, monkeypatch, one):
    monkeypatch.setattr(lean, "verify_proof", lambda *a: good())
    monkeypatch.setattr(scope, "audit_premise_vacuity", lambda *a, **k: certificate("sidecar"))
    report = runner.run(tmp_path)
    for arm in ("11", "Stop-at-2"):
        counts = report["arms"][arm]
        assert counts["decision_active_sec"] == counts["model_sec"] == 10
        assert counts["audit_active_sec"] == counts["lean_vacuity_sec"] == 3
        assert counts["total_active_sec"] == 13
        assert report["rates"][arm]["sidecar_vacuous_rate"] == 1


def test_exact_aggregate_active_time():
    def record(name, arm, decision, audit):
        attempt = dict(turn=1, response=dict(text="trivial", usage=USAGE, elapsed_sec=decision),
                       original=dict(verification=asdict(good()), elapsed_sec=0.),
                       vacuity=dict(certified=False, kind="NONE", action="NONE",
                                    certificate_source="", elapsed_sec=audit, checks=1,
                                    ledger=[dict(elapsed_sec=audit)]))
        return dict(theorem_id=name, arm=arm, attempts=[attempt])

    records = [record("x", "00", 10.5, 0.3), record("y", "00", 10.4, 0.4),
               record("x", "01", 0., 0.), record("y", "01", 0., 0.)]
    report = metrics.summarize(records, stage="b_diag", arms=("00", "01"))
    # Summing the two rounded 10.8s independently gives a different last bit.
    assert [r["total_active_sec"] for r in report["stop_at_2"]] == [10.8, 10.8]
    delta = report["contrasts"]["01 vs 00"]["mean_delta"]
    for row in [report["totals"], delta, *report["arms"].values()]:
        assert row["total_active_sec"] == fsum((row["decision_active_sec"], row["audit_active_sec"]))


@pytest.mark.parametrize("n", [2, 3])
def test_expansion_gate_counts_distinct_early_problems_only(tmp_path, monkeypatch, one, n):
    monkeypatch.setattr(panels, "load_panel", lambda _: [dict(ROW, id=str(i)) for i in range(n)])
    report = runner.run(tmp_path, stage="b_diag", arms=panels.ARMS)
    assert report["expansion_gate"]["count"] == n
    assert report["expansion_gate"]["passed"] == (n >= 3)
    cell = read(tmp_path / "001-01.json")
    # A first counterexample at turn four cannot affect a subsequent prompt.
    cell["attempts"] = [dict(cell["attempts"][0], refute=None, turn=i) for i in range(1, 4)] + [
        dict(cell["attempts"][1], turn=4)]
    assert not metrics.trajectory(cell)["early_false_subgoal"]


@pytest.mark.parametrize("kernels,witnesses,passed", [(0, 3, False), (2, 1, False), (3, 0, True)])
def test_expansion_gate_excludes_witnesses(tmp_path, monkeypatch, synthetic, kernels, witnesses, passed):
    rows = [dict(ROW, id=str(i), formal_statement=ROW["formal_statement"].replace("main_true", f"t{i}"))
            for i in range(kernels + witnesses)]
    kernel_statements = {r["formal_statement"] for r in rows[:kernels]}

    def verify(header, statement, *args, **kwargs):
        if statement in kernel_statements:
            return certificate("local")
        return scope.CertificateResult(status="plausible_witness", witness="n := 0", checks=1,
                                       elapsed_sec=1., ledger=(dict(elapsed_sec=1.),))

    monkeypatch.setattr(panels, "load_panel", lambda _: rows)
    monkeypatch.setattr(scope, "verify_subgoal_refutation", verify)
    report = runner.run(tmp_path, stage="b_diag")
    gate = report["expansion_gate"]
    assert gate["count"] == kernels and gate["passed"] is passed
    assert gate["ids"] == gate["kernel_ids"] == [r["id"] for r in rows[:kernels]]
    assert gate["witness_only_ids"] == [r["id"] for r in rows[kernels:]]
    assert sum("[CERTIFIED FALSE SUBGOAL]" in text for text in synthetic) == kernels * 2
    for row in report["rows"]:
        assert row["early_plausible_witness_only"] == (
            row["arm"] == "01" and row["id"] in gate["witness_only_ids"])
        assert row["early_sources"] == (["kernel_certified"] * 2 if row["early_false_subgoal"] else [])


@pytest.mark.parametrize("role", ["local", "whole", "sidecar"])
@pytest.mark.parametrize("changed", [
    dict(status="plausible_witness", certificate_source="plausible_witness", witness="n := 0"),
    dict(status="plausible_witness"), dict(checks=0), dict(axioms=["sorryAx"]),
    dict(ledger=[]), dict(ledger=None), dict(ledger=[dict(mode="probe", status="kernel_certified")]),
])
def test_authorize_rejects_forged_certificates(role, changed):
    evidence = dict(asdict(certificate(role)), **changed)
    receipt = evidence
    if role != "sidecar":
        receipt = dict(evidence, ledger=[dict(certificate=evidence)])
    with pytest.raises(ValueError):
        runner._authorize(receipt, role)


def test_contradictory_kernel_ledger_rejected_on_replay(tmp_path, one, monkeypatch):
    runner.run(tmp_path, stage="b_diag")
    path = tmp_path / "001-01.json"
    record = runner._read(path)
    attempts = record["attempts"]
    intervention = attempts[0]["refute"]
    evidence = intervention["ledger"][0]["certificate"]
    assert evidence["status"] == intervention["certificate_source"] == "kernel_certified"
    intervention["checks"] = evidence["checks"] = 2
    evidence["ledger"] = [dict(mode="probe", status="plausible_witness", elapsed_sec=1.),
                          dict(mode="sub", status="failed", elapsed_sec=2.)]
    with pytest.raises(ValueError, match="Invalid certificate evidence"):
        metrics.turn_cost(attempts[0])  # Standalone metrics also rejects contradictory verdict.
    for previous, current in zip(attempts, attempts[1:]):
        current["previous"] = cp.digest(previous)
    cp.save(path, record)
    cp.save(tmp_path / "cursor.json", runner._next(attempts[-1]))
    with pytest.raises(ValueError, match="Invalid certificate evidence"):
        runner._authorize(intervention, "local")
    monkeypatch.setattr(runner, "_request", forbidden)
    config = runner._read(tmp_path / "protocol.json")
    config.pop("index_prep_sec")
    jobs = [(tmp_path / f"001-{arm}.json", ROW, arm) for arm in ("00", "01")]
    with pytest.raises(ValueError, match="Invalid certificate evidence"):
        runner._restore(tmp_path, config, jobs)


@pytest.mark.parametrize("change", [
    dict(feedback="[CERTIFIED FALSE SUBGOAL] forged"), dict(certificate_source="plausible_witness"),
])
def test_uncertified_witness_cannot_inject_feedback_or_reset_prefix(change):
    receipt = asdict(refute.SubgoalIntervention(witness="n := 0"))
    attempt = dict(original=dict(body=BAD, verification=asdict(fail())), refute=receipt)
    assert runner.prompt(ROW, "b_diag", "01", [attempt]) == runner.prompt(ROW, "b_diag", "00", [attempt])
    assert PREFIX in runner.prompt(ROW, "b_diag", "01", [attempt])
    with pytest.raises(ValueError):
        runner._authorize(dict(receipt, **change), "local")


def test_successful_repair_precedes_refutation(tmp_path, monkeypatch, one):
    def rescue(*args):
        return True, "trivial", good(), dict(elapsed_sec=2., checks=1, ledger=[dict(elapsed_sec=2.)])

    monkeypatch.setattr(repair, "attempt_local_repair", rescue)
    result = runner.run(tmp_path)
    assert result["arms"]["11"]["proved"] == 1 and not result["arms"]["11"]["refute_checks"]
    assert result["totals"]["repair_checks"] == 2 and result["calls"] == 6
    first = read(tmp_path / "001-11.json")["attempts"][0]
    assert metrics.effective(first)["body"] == "trivial" and first["original"]["body"] == BAD
    assert all(runner._F_INSTRUCTION in runner.prompt(ROW, "a", arm, []) for arm in panels.ARMS)


def test_stage_a_identical_prompts_before_and_after_failed_refutation(tmp_path, monkeypatch, one):
    def reject(*args, **kwargs):
        return scope.CertificateResult(status="failed", checks=1, elapsed_sec=1.,
                                       ledger=(dict(elapsed_sec=1.),))

    monkeypatch.setattr(scope, "verify_whole_refutation", reject)
    runner.run(tmp_path, stage="a")
    histories = {arm: read(tmp_path / f"001-{arm}.json")["attempts"] for arm in panels.ARMS}
    for arm, attempts in histories.items():
        first = attempts[0]
        assert FENCE in first["response"]["text"]
        assert metrics.effective(first) == first["original"]
        if arm[1] == "1":
            assert not first["refute"]["certified"]
            assert first["refute"]["ledger"][0]["origin"] == "lean-refute"
        else:
            assert "refute" not in first
    for i in (0, 1):
        prompts = {runner.prompt(ROW, "a", arm, seq[:i]) for arm, seq in histories.items()}
        assert len(prompts) == 1
        text = prompts.pop()
        assert runner._F_INSTRUCTION in text
        assert one[i::3] == [text] * 4
        assert {seq[i]["prompt_sha256"] for seq in histories.values()} == {sha256(text.encode()).hexdigest()}


@pytest.mark.parametrize("model,effort", [
    ("gpt-6.2-sol", "low"), ("gpt-6.2-sol", "medium"),
    ("gpt-6.2-astra", "ultra"), ("gpt-6.3-astra", "medium"), ("other", "low"),
])
def test_unregistered_pair_rejected_before_request(tmp_path, model, effort):
    with pytest.raises(ValueError, match="Unregistered"):
        runner.run(tmp_path, model=model, effort=effort)


def test_route_is_pinned_before_client_and_restored(monkeypatch):
    # Exercise only the adapter against a stub. No CLI subprocess.
    def stub(text, *, model, effort, timeout):
        assert (model, effort, timeout) == ("gpt-6.3-astra", "ultra", 3600)
        assert client.ROUTE == {
            "CODEX_ROUTER_JOB_SIZE": "heavy", "CODEX_ROUTER_BACKUP_AUTO_REDEEM": "0",
            "CODEX_ROUTER_ACCOUNT": "zl701465"}
        raise RuntimeError("client stopped")

    monkeypatch.setattr(client, "live_response", stub)
    with pytest.raises(RuntimeError, match="client stopped"):
        runner._request("test", 1, dict(mode="live", model="gpt-6.3-astra", effort="ultra"))


@pytest.mark.parametrize("interrupted", [False, True])
def test_live_response_stops_process_group(tmp_path, monkeypatch, no_model, interrupted):
    (tmp_path / "auth.json").write_text("{}")
    monkeypatch.setattr(cli_client, "_ACCOUNT_HOME", tmp_path)
    monkeypatch.setattr(client, "_static_gate", lambda: None)
    monkeypatch.setattr(cli_client, "_checked_catalog", lambda *a: {})
    monkeypatch.setattr(cli_client, "_config_args", lambda *a: [])
    process = MagicMock(pid=123)
    process.__enter__.return_value = process
    timeout = subprocess.TimeoutExpired("fixture", client.TIMEOUT)
    process.communicate.side_effect = [KeyboardInterrupt() if interrupted else timeout,
                                       ("", "") if interrupted else timeout]
    launch = MagicMock(return_value=process)
    killpg = MagicMock(side_effect=[None, ProcessLookupError() if interrupted else None])
    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(client.os, "killpg", killpg)
    with pytest.raises(KeyboardInterrupt if interrupted else TimeoutError):
        no_model("fixture")
    assert launch.call_args.kwargs["start_new_session"] is True
    assert process.communicate.call_args_list == [call("fixture", timeout=3600), call(timeout=2)]
    assert killpg.call_args_list == [call(123, signal.SIGTERM), call(123, signal.SIGKILL)]


def test_scope_uses_helper_loaded_at_import(tmp_path, monkeypatch):
    original = scope._HELPER.read_text()
    monkeypatch.setattr(scope, "_HELPER", tmp_path / "missing.lean")

    def verify(source, timeout, **kwargs):
        assert original in source
        return fail()

    monkeypatch.setattr(lean, "_run_lean", verify)
    scope._check(HEADER, ROW["formal_statement"], ROW["id"], "whole", "trivial", 1)


def test_lock_protocol_receipt_and_missing_tail(tmp_path, one, monkeypatch):
    with runner._locked(tmp_path):
        with pytest.raises(BlockingIOError):
            runner.run(tmp_path)
    runner.run(tmp_path)
    monkeypatch.setattr(runner, "_request", forbidden)
    with pytest.raises(ValueError, match="Protocol drift"):
        runner.run(tmp_path, stage="b_diag")
    path = tmp_path / "001-11.json"
    original = path.read_bytes()
    path.write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        runner.run(tmp_path)
    path.write_bytes(original)
    (tmp_path / "summary.json").unlink()
    path.unlink()
    with pytest.raises(ValueError, match="cursor"):
        runner.run(tmp_path)


def test_reject_scope_mismatch_and_inconsistent_ledger(tmp_path, one, monkeypatch):
    monkeypatch.setattr(scope, "verify_subgoal_refutation", lambda *a, **k: certificate("whole"))
    with pytest.raises(ValueError, match="scope/action"):
        runner.run(tmp_path, stage="b_diag")
    attempt = read(tmp_path / "001-00.json")["attempts"][-1]
    attempt["vacuity"]["elapsed_sec"] = 10
    with pytest.raises(ValueError, match="ledger"):
        metrics.turn_cost(attempt)


@pytest.mark.parametrize("field,value", [
    ("cached_input_tokens", 12), ("reasoning_output_tokens", 7),
    ("input_tokens", -1), ("output_tokens", False),
])
def test_invalid_token_receipt_rejected(field, value):
    with pytest.raises(ValueError, match="token"):
        metrics.validate_response(dict(usage=dict(USAGE, **{field: value}), text="x", elapsed_sec=0))


def test_sidecar_never_terminates_open_search(tmp_path, one, monkeypatch):
    monkeypatch.setattr(lean, "verify_proof", lambda *a: fail())
    monkeypatch.setattr(scope, "audit_premise_vacuity", lambda *a, **k: certificate("sidecar"))
    report = runner.run(tmp_path, stage="b_diag")
    assert report["totals"]["sidecar_vacuous"] == 2
    assert report["calls"] == 8 and not report["totals"]["proved"]
    assert not report["totals"]["certified_refuted"]
    assert not report["arms"]["Stop-at-2"]["sidecar_vacuous"]


def test_interrupted_index_prep_requires_reconciliation(tmp_path, one, monkeypatch):
    def crash_prep():
        assert (tmp_path / "index_prep.pending").exists()
        raise RuntimeError("index prep crash")

    monkeypatch.setattr(repair, "index_ready", lambda: False)
    monkeypatch.setattr(repair, "prepare_index", crash_prep)
    with pytest.raises(RuntimeError, match="index prep crash"):
        runner.run(tmp_path)
    with pytest.raises(ValueError, match="Interrupted public index preparation"):
        runner.run(tmp_path)


_APPROVED = "a" * 40


@pytest.fixture
def offline_live(tmp_path, monkeypatch):
    """Exercise the live control flow with no CLI, Git, Lean or index subprocesses."""
    calls = []

    def respond(text, **kwargs):
        with pytest.raises(BlockingIOError), runner._live_account_lock("zl701465"):
            pytest.fail("Account lock released during a request")
        registry = runner._read(runner._LIVE_ACCOUNT_DIR / "live_registry.json")
        active, = [r for r in registry.values() if r["dispatched_calls"] != r["committed_calls"]]
        assert active["dispatched_calls"] == active["committed_calls"] + 1
        calls.append(text)
        return client.LLMResponse("trivial", USAGE, 1.)

    monkeypatch.setattr(runner, "_LIVE_ROOT", tmp_path / "campaign")
    monkeypatch.setattr(runner, "_LIVE_ACCOUNT_DIR", tmp_path / "account")
    monkeypatch.setattr(runner, "_git_clean_head", lambda: _APPROVED)
    monkeypatch.setattr(runner.lean_preflight, "preflight", lambda: {})
    monkeypatch.setattr(client, "validate_cli_pin", lambda effort, model: dict(
        account="zl701465", effort=effort, model=model))
    monkeypatch.setattr(client, "live_response", respond)
    monkeypatch.setattr(panels, "load_panel", lambda _: [ROW])
    monkeypatch.setattr(repair, "prepare_index", lambda: None)
    monkeypatch.setattr(lean, "verify_proof", lambda *a: good())
    monkeypatch.setattr(scope, "audit_premise_vacuity", lambda *a, **k: scope.CertificateResult())
    return calls


@pytest.fixture
def before_request(offline_live, monkeypatch):
    monkeypatch.setattr(runner, "_request", forbidden)


def _run_live(stage="b_diag", **kwargs):
    return runner.run(runner.live_stage_dir(stage), stage=stage, mode="live",
                      approved_commit=_APPROVED, **kwargs)


@pytest.mark.parametrize("stage,arms", [("b_diag", panels.ARMS), ("a", ("00", "01"))])
def test_live_arms_are_fixed(before_request, stage, arms):
    with pytest.raises(ValueError):
        _run_live(stage, arms=arms)


def test_mock_four_arm_diagnostic_needs_no_approval_or_registry(tmp_path, offline_live, monkeypatch):
    monkeypatch.setattr(runner, "_git_clean_head", forbidden)
    report = runner.run(tmp_path / "arbitrary", stage="b_diag", arms=panels.ARMS)
    assert report["calls"] == 4 and not offline_live and not runner._LIVE_ROOT.exists()
    assert not runner._LIVE_ACCOUNT_DIR.exists()


@pytest.mark.parametrize("approved", [None, "b" * 40, "A" * 40, "a" * 39, "a" * 40 + "\n"])
def test_live_requires_matching_approved_commit(before_request, approved):
    with pytest.raises(ValueError):
        runner.run(runner.live_stage_dir("a"), mode="live", approved_commit=approved)


def test_live_rejects_dirty_checkout(before_request, monkeypatch):
    def dirty():
        raise ValueError("dirty tree")

    monkeypatch.setattr(runner, "_git_clean_head", dirty)
    with pytest.raises(ValueError, match="dirty tree"):
        _run_live()


def test_live_rechecks_head_before_each_dispatch(offline_live, monkeypatch):
    monkeypatch.setattr(runner, "_git_clean_head", lambda: "b" * 40 if offline_live else _APPROVED)
    with pytest.raises(ValueError, match="approved commit"):
        _run_live()
    entry = runner._read(runner._LIVE_ACCOUNT_DIR / "live_registry.json")["b_diag"]
    assert entry["committed_calls"] == entry["dispatched_calls"] == len(offline_live) == 1
    assert not (runner.live_stage_dir("b_diag") / "pending.json").exists()


@pytest.mark.parametrize("head,status", [
    (_APPROVED, ""), ("A" * 40, ""), ("abc123", ""),
    (_APPROVED, " M x\n"), (_APPROVED, "M  x\n"), (_APPROVED, "?? x\n"),
])
def test_git_clean_head_checks_status_and_full_hash(tmp_path, monkeypatch, head, status):
    def git(args, *, cwd, text):
        assert cwd == tmp_path and text
        if args == ["git", "rev-parse", "HEAD"]:
            return head + "\n"
        assert args[:3] == ["git", "status", "--porcelain"]
        return status

    monkeypatch.setattr(runner.subprocess, "check_output", git)
    if not status and head == _APPROVED:
        assert runner._git_clean_head(tmp_path) == head
    else:
        with pytest.raises(ValueError):
            runner._git_clean_head(tmp_path)


def test_live_rejects_alternate_directory_and_symlink(before_request, tmp_path):
    out = runner.live_stage_dir("a")
    assert out == runner._LIVE_ROOT / "stage_a_proofnet32"
    out.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(out, target_is_directory=True)
    for directory in (tmp_path / "second", alias):
        with pytest.raises(ValueError):
            runner.run(directory, mode="live", approved_commit=_APPROVED)
    redirected = tmp_path / "redirected"
    redirected.mkdir()
    runner.live_stage_dir("b_diag").symlink_to(redirected, target_is_directory=True)
    with pytest.raises(ValueError):
        runner.run(redirected, stage="b_diag", mode="live", approved_commit=_APPROVED)


@pytest.mark.parametrize("stage", ["a", "b_diag"])
def test_live_stages_share_exclusive_account_lock(before_request, stage):
    with runner._live_account_lock("zl701465"), pytest.raises(BlockingIOError):
        _run_live(stage)


@pytest.mark.parametrize("name", ["account_zl701465.lock", "live_registry.json"])
@pytest.mark.parametrize("alias", ["symlink", "hardlink"])
def test_live_account_files_must_be_unaliased(tmp_path, before_request, name, alias):
    runner._LIVE_ACCOUNT_DIR.mkdir()
    path = runner._LIVE_ACCOUNT_DIR / name
    target = tmp_path / "aliased"
    cp.save(target, {})
    if alias == "symlink":
        path.symlink_to(target)
    else:
        path.hardlink_to(target)
    with pytest.raises(ValueError, match="alias"):
        _run_live()


def test_live_account_directory_must_be_unaliased(tmp_path, before_request):
    runner._LIVE_ACCOUNT_DIR.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="unaliased"):
        _run_live()


@pytest.mark.parametrize("stage,n", [("a", 33), ("b_diag", 13)])
def test_live_rejects_over_budget_panel(before_request, monkeypatch, stage, n):
    monkeypatch.setattr(panels, "load_panel", lambda _: [dict(ROW, id=str(i)) for i in range(n)])
    with pytest.raises(ValueError):
        _run_live(stage)


def test_live_checks_ordinal_before_dispatch(before_request, monkeypatch):
    key = runner._key

    def over_budget(*args):
        text, record = key(*args)
        return text, dict(record, ordinal=97)

    monkeypatch.setattr(runner, "_key", over_budget)
    with pytest.raises(ValueError):
        _run_live()


@pytest.fixture
def interrupted_live(offline_live, monkeypatch):
    save = cp.save

    def crash(path, record):
        save(path, record)
        if path.name == "pending.json" and "response" in record:
            raise RuntimeError("lost power")

    with monkeypatch.context() as m:
        m.setattr(cp, "save", crash)
        with pytest.raises(RuntimeError, match="lost power"):
            _run_live()
    assert len(offline_live) == 1
    return offline_live


def test_worktrees_share_account_lock_and_stage_registration(tmp_path, interrupted_live, monkeypatch):
    monkeypatch.setattr(runner, "_request", forbidden)
    assert (runner._LIVE_ACCOUNT_DIR / "account_zl701465.lock").is_file()
    assert not (runner._LIVE_ROOT / "live_registry.json").exists()
    with runner._live_account_lock():
        monkeypatch.setattr(runner, "_LIVE_ROOT", tmp_path / "second_worktree")
        with pytest.raises(BlockingIOError):
            _run_live()
    with pytest.raises(ValueError, match="does not match"):
        _run_live()


@pytest.mark.parametrize("unresolved", ["pending.json", "index_prep.pending", "dispatch"])
def test_another_stage_cannot_start_with_unresolved_work(interrupted_live, monkeypatch, unresolved):
    monkeypatch.setattr(runner, "_request", forbidden)
    path = runner._LIVE_ACCOUNT_DIR / "live_registry.json"
    registry = runner._read(path)
    pending = runner.live_stage_dir("b_diag") / "pending.json"
    # Isolate each condition. A marker alone or a missing marker with a debit must block.
    if unresolved == "dispatch":
        pending.unlink()
    else:
        pending.rename(pending.with_name(unresolved))
        registry["b_diag"]["dispatched_calls"] = 0
        cp.save(path, registry)
    with pytest.raises(ValueError, match="unresolved pending operation"):
        _run_live("a")
    assert runner._read(path) == registry
    assert not (runner.live_stage_dir("a") / "protocol.json").exists()


def test_initial_index_prep_crash_blocks_other_stage(before_request, monkeypatch):
    def crash():
        raise RuntimeError("lost power")

    monkeypatch.setattr(repair, "prepare_index", crash)
    with pytest.raises(RuntimeError, match="lost power"):
        _run_live("a")
    with pytest.raises(ValueError, match="unresolved pending operation"):
        _run_live()


def test_cross_stage_directory_collision(offline_live, monkeypatch):
    _run_live()
    monkeypatch.setattr(runner, "_request", forbidden)
    path = runner._LIVE_ACCOUNT_DIR / "live_registry.json"
    registry = runner._read(path)
    registry["b_diag"]["out_dir"] = str(runner.live_stage_dir("a"))
    cp.save(path, registry)
    with pytest.raises(ValueError, match="Live registry directory collision across stages"):
        _run_live("a")


@pytest.mark.parametrize("dispatched,committed", [
    (False, 0), (1, False), (1., 0), (1, -1), (1, 2), (97, 0), (0, 0), (2, 0),
])
def test_live_rejects_invalid_or_inconsistent_progress(interrupted_live, monkeypatch, dispatched, committed):
    monkeypatch.setattr(runner, "_request", forbidden)
    path = runner._LIVE_ACCOUNT_DIR / "live_registry.json"
    registry = runner._read(path)
    registry["b_diag"].update(dispatched_calls=dispatched, committed_calls=committed)
    cp.save(path, registry)
    with pytest.raises(ValueError, match="call progress"):
        _run_live()


@pytest.mark.parametrize("committed", [0, 96])
def test_live_rejects_protocol_only_rollback(interrupted_live, monkeypatch, committed):
    monkeypatch.setattr(runner, "_request", forbidden)
    path = runner._LIVE_ACCOUNT_DIR / "live_registry.json"
    registry = runner._read(path)
    if committed:
        registry["b_diag"].update(dispatched_calls=committed, committed_calls=committed)
        cp.save(path, registry)
    out = runner.live_stage_dir("b_diag")
    old = out.rename(out.with_name("old"))
    out.mkdir()
    (out / "protocol.json").write_bytes((old / "protocol.json").read_bytes())
    with pytest.raises(ValueError, match="call progress"):
        _run_live()
    assert runner._read(path) == registry
    assert not (out / "pending.json").exists()


@pytest.mark.parametrize("field,value", [
    ("out_dir", "/another"), ("approved_commit", "b" * 40),
    ("protocol_sha256", "c" * 64), ("max_calls", 95),
])
def test_live_rejects_registry_drift(interrupted_live, monkeypatch, field, value):
    monkeypatch.setattr(runner, "_request", forbidden)
    path = runner._LIVE_ACCOUNT_DIR / "live_registry.json"
    registry = runner._read(path)
    registry["b_diag"][field] = value
    cp.save(path, registry)
    with pytest.raises(ValueError):
        _run_live()


def test_live_rejects_corrupt_registry(interrupted_live, monkeypatch):
    monkeypatch.setattr(runner, "_request", forbidden)
    path = runner._LIVE_ACCOUNT_DIR / "live_registry.json"
    cp.write_json(path, dict(read(path), receipt_sha256="bad"))
    with pytest.raises(ValueError, match="digest"):
        _run_live()


def test_live_cannot_restart_from_an_empty_replacement_directory(interrupted_live, monkeypatch):
    monkeypatch.setattr(runner, "_request", forbidden)
    out = runner.live_stage_dir("b_diag")
    out.rename(out.with_name("moved"))
    with pytest.raises(ValueError, match="Missing protocol"):
        _run_live()


def test_live_resume_after_summary_only_finalizes_registry(offline_live, monkeypatch):
    save = cp.save

    def crash(path, record):
        if path.name == "live_registry.json" and record["b_diag"]["status"] == "completed":
            raise RuntimeError("lost power")
        save(path, record)

    with monkeypatch.context() as m:
        m.setattr(cp, "save", crash)
        with pytest.raises(RuntimeError, match="lost power"):
            _run_live()
    summary = read(runner.live_stage_dir("b_diag") / "summary.json")
    path = runner._LIVE_ACCOUNT_DIR / "live_registry.json"
    assert runner._read(path)["b_diag"]["status"] == "in_progress"
    monkeypatch.setattr(runner, "_request", forbidden)
    assert _run_live() == summary
    assert runner._read(path)["b_diag"]["status"] == "completed"


def test_live_resume_once_and_reserve_both_stage_budgets(tmp_path, interrupted_live, monkeypatch):
    out = runner.live_stage_dir("b_diag")
    assert out == runner._LIVE_ROOT / "stage_b1_putnam12"
    path = runner._LIVE_ACCOUNT_DIR / "live_registry.json"
    protocol = runner._read(out / "protocol.json")
    protocol.pop("index_prep_sec")
    digest = protocol.pop("protocol_sha256")
    assert digest == cp.digest(protocol)
    assert protocol["approved_commit"] == _APPROVED and protocol["max_calls"] == 96
    entry = dict(out_dir=str(out), approved_commit=_APPROVED, protocol_sha256=digest,
                 max_calls=96, status="in_progress", dispatched_calls=1, committed_calls=0)
    assert runner._read(path) == {"b_diag": entry}

    report = _run_live()
    assert len(interrupted_live) == report["calls"] == 2
    assert report == read(out / "summary.json")
    entry.update(status="completed", dispatched_calls=2, committed_calls=2)
    assert runner._read(path) == {"b_diag": entry}
    monkeypatch.setattr(runner, "_LIVE_ROOT", tmp_path / "second_worktree")
    with monkeypatch.context() as m:
        m.setattr(runner, "_request", forbidden)
        with pytest.raises(ValueError):
            _run_live()
        m.setattr(runner, "_LIVE_TOTAL_BUDGET", 607)
        with pytest.raises(ValueError, match="Total live call budget exceeded"):
            _run_live("a")
    assert runner._read(path) == {"b_diag": entry}
    assert _run_live("a")["calls"] == 4
    registry = runner._read(path)
    assert registry["b_diag"] == entry and registry["a"]["status"] == "completed"
    assert registry["a"]["max_calls"] == 512 and runner._LIVE_TOTAL_BUDGET == 608
    assert registry["a"]["committed_calls"] == registry["a"]["dispatched_calls"] == 4


def test_live_account_dir_pinned_to_host_home_independent_of_env(monkeypatch):
    monkeypatch.setenv("HOME", "/tmp/unrelated-home")
    assert runner._LIVE_ACCOUNT_DIR == client.cli._HOST_HOME / ".cache" / "ha_hegel_b2_bprr_live"


def test_standalone_metrics_rejects_forged_inner_subgoal_ledger(tmp_path, monkeypatch, one):
    monkeypatch.setattr(panels, "load_panel", lambda _: [ROW])
    runner.run(tmp_path, stage="b_diag", arms=("00", "01"))
    records = [read(tmp_path / "001-00.json"), read(tmp_path / "001-01.json")]
    bad_attempt = records[1]["attempts"][0]
    cert = bad_attempt["refute"]["ledger"][0]["certificate"]
    cert["ledger"] = [
        dict(mode="probe", status="plausible_witness", elapsed_sec=1.0),
        dict(mode="sub", status="failed", elapsed_sec=2.0),
    ]
    cert["checks"] = bad_attempt["refute"]["checks"] = 2
    with pytest.raises(ValueError, match="Invalid certificate evidence"):
        metrics.summarize(records, stage="b_diag", arms=("00", "01"))

