"""Offline campaign, extraction, ledger, failure and restart controls."""

import json
import os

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
    monkeypatch.setattr(cli_client, "live_response", forbidden)
    monkeypatch.setattr(client, "live_response", forbidden)


def fail(line=7):
    return lean.LeanVerifyResult(False, False, [lean._error(line, 4, "tactic failed")],
                                 1, "original diagnostic", PREFIX)


def good():
    return lean.LeanVerifyResult(True, False, [], 0, "")


def certificate(role):
    kind, action = runner._ACTIONS[role]
    return scope.CertificateResult(True, scope.DecisionKind(kind), action, elapsed_sec=3.,
                                   certificate_source="kernel_certified", status="kernel_certified",
                                   checks=1, ledger=(dict(elapsed_sec=3.),))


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
    for r in [totals, *report["rows"], *report["arms"].values()]:
        assert r["total_active_sec"] == sum(r[k] for k in (
            "model_sec", "lean_verify_sec", "lean_repair_sec", "lean_refute_sec", "lean_vacuity_sec"))
        assert r["repair_checks"] == r["lean_repair_sec"]
        assert r["refute_checks"] * 3 == r["lean_refute_sec"]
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


def test_successful_repair_precedes_refutation(tmp_path, monkeypatch, one):
    def rescue(*args):
        return True, "trivial", good(), dict(elapsed_sec=2., checks=1, ledger=[dict(elapsed_sec=2.)])

    monkeypatch.setattr(repair, "attempt_local_repair", rescue)
    result = runner.run(tmp_path)
    assert result["arms"]["11"]["proved"] == 1 and not result["arms"]["11"]["refute_checks"]
    assert result["totals"]["repair_checks"] == 2 and result["calls"] == 6
    first = read(tmp_path / "001-11.json")["attempts"][0]
    assert metrics.effective(first)["body"] == "trivial" and first["original"]["body"] == BAD
    assert runner.prompt(ROW, "a", "00", []) == runner.prompt(ROW, "a", "10", [])
    assert runner.prompt(ROW, "a", "01", []) == runner.prompt(ROW, "a", "11", [])
    assert "lean-refute" in runner.prompt(ROW, "a", "01", [])
    assert "lean-refute" not in runner.prompt(ROW, "a", "00", [])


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
