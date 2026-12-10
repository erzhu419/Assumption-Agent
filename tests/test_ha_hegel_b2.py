import json
import sys

import pytest

from ha_hegel_b2 import runner
from ha_hegel_b2.cli_client import USAGE_KEYS, live_response, parse_cli_jsonl, validate_cli_pin
from ha_hegel_b2.cohort import load_validation
from ha_hegel_b2.doctrine_tree import (
    M1_ALGEBRA_STRUCTURE,
    M6_DECOMPOSE_CONTRA,
    DoctrineTree,
    VerifiedPrefix,
    diagnose_lean_cliffs,
    preserve_milestones,
    project_wormhole,
    record_theorem_outcome,
    render_aligned_hegel_state,
    render_static_human_doctrine,
)
from ha_hegel_b2.lean_verifier import LeanVerifyResult, validate_proof_body, verify_proof


@pytest.mark.parametrize("split", ["test", "train", "validation[:1]"])
def test_blind_seal(split):
    with pytest.raises(PermissionError):
        load_validation(split)


@pytest.mark.parametrize("body", [
    "exact sorry", "admit", "axiom forged : False", "native_decide",
    "set_option maxHeartbeats 0 in simp", "theorem forged : True := by trivial",
    "run_tac pure ()", "exact @sorryAx _ false",
])
def test_proof_guards(body):
    with pytest.raises(ValueError):
        validate_proof_body(body)


@pytest.mark.parametrize("language", ["", "lean", "lean4"])
def test_extract_tactics(language):
    response = f"Candidate\n```{language}\nby\n  have h : True := by\n    trivial\n  exact h\n```"
    assert runner.extract_proof_body(response) == "have h : True := by\n  trivial\nexact h"
    assert runner.extract_proof_body("by rfl") == "rfl"


def test_real_mathlib_verification():
    header = "import Mathlib"
    statement = "theorem b2_mathlib : (1 + 1 : ℕ) = 2 := by sorry"
    verified = verify_proof(header, statement, "norm_num")
    assert verified.proved and not verified.errors
    body = "have h : True := by trivial\nexact b2_missing_mathlib_lemma"
    broken = verify_proof(header, statement, body)
    assert not broken.proved and not broken.timed_out
    assert broken.errors[0]["category"] == "unknown_ident"
    assert "b2_missing_mathlib_lemma" in broken.errors[0]["message"]
    assert broken.errors[0]["line"] == 5 and broken.errors[0]["col"] > 0
    assert preserve_milestones(VerifiedPrefix(), body, broken) == VerifiedPrefix(body.splitlines()[0], 1)
    unsolved = verify_proof(header, statement.replace("by sorry", "sorry"), "skip")
    assert not unsolved.proved and unsolved.errors[0]["category"] == "unsolved_goals"
    assert "⊢" in unsolved.errors[0]["unsolved_goal_snippet"]
    assert len(unsolved.raw_output) <= 2500


def test_codex_cli_pin():
    with pytest.raises(AssertionError):
        live_response("unreachable", model="gpt-6.2-astra")
    pin = validate_cli_pin("medium")
    assert (pin["model"], pin["account"], pin["effort"]) == ("gpt-6.2-sol", "zl701465", "medium")
    assert pin["request_max_retries"] == pin["stream_max_retries"] == 0
    assert not pin["supports_websockets"]


def test_exact_cli_usage():
    usage = dict(zip(USAGE_KEYS, [100, 32, 24, 5], strict=True))
    receipt = "\n".join(map(json.dumps, [
        {"type": "item.completed", "item": {"type": "agent_message", "text": "rfl"}},
        {"type": "turn.completed", "usage": usage},
    ]))
    assert parse_cli_jsonl(receipt, "rfl\n") == ("rfl", usage)
    with pytest.raises(ValueError):
        parse_cli_jsonl(receipt, "stale")


def test_doctrine_docks_and_projects():
    errors = [
        dict(category="unknown_ident", message="unknown identifier 'Nat.not_a_lemma'"),
        dict(category="type_mismatch", message="h has type\n  Nat\nbut is expected to have type\n  Int"),
        dict(category="unsolved_goals", message="unsolved goals", unsolved_goal_snippet="⊢ False"),
        dict(category="timeout", message="Lean verification timed out"),
    ]
    tree = DoctrineTree()
    frozen = render_static_human_doctrine()
    failed = LeanVerifyResult(proved=False, timed_out=True, errors=errors,
                              verified_have_count=0, raw_output="")
    profiles = diagnose_lean_cliffs(tree, failed, ["algebra"])
    assert [(item.kind, item.node) for item in profiles] == [
        ("CLIFF_UNKNOWN_IDENT", M1_ALGEBRA_STRUCTURE),
        ("CLIFF_TYPE_MISMATCH", M1_ALGEBRA_STRUCTURE),
        ("CLIFF_UNSOLVED_GOALS", M6_DECOMPOSE_CONTRA),
        ("CLIFF_TIMEOUT", M1_ALGEBRA_STRUCTURE),
    ]
    assert profiles[0].detail == "Nat.not_a_lemma"
    assert "Nat" in profiles[1].detail and "Int" in profiles[1].detail
    assert profiles[2].detail == "False"
    record_theorem_outcome(tree, ["algebra"], failed, "", profiles)
    assert not project_wormhole(tree, ["algebra"])
    record_theorem_outcome(tree, ["algebra"], failed, "", profiles)
    priors = project_wormhole(tree, ["algebra"])
    assert any("NEVER use `Nat.not_a_lemma`" in prior for prior in priors)
    assert not project_wormhole(tree, ["topology"])
    passed = LeanVerifyResult(proved=True, timed_out=False, errors=[],
                              verified_have_count=0, raw_output="")
    record_theorem_outcome(tree, ["algebra"], passed, "exact Nat.add_comm ..")
    assert any("Nat.add_comm" in prior for prior in project_wormhole(tree, ["algebra"]))
    assert render_static_human_doctrine() == frozen
    assert len(render_aligned_hegel_state(tree, profiles, VerifiedPrefix("x" * 8000, 1),
                                          priors).encode()) < 1500


def test_three_arm_mock_cli(tmp_path, monkeypatch):
    def prohibit_inference(*args, **kwargs):
        pytest.fail("Mock mode contacted the live model")

    monkeypatch.setattr(runner, "live_response", prohibit_inference)
    monkeypatch.setattr(sys, "argv", [
        "ha_hegel_b2.runner", "--mode", "mock", "--arms", "flat,human,ha_hegel",
        "--n-theorems", "3", "--turns", "2", "--effort", "low", "--out-dir", str(tmp_path),
    ])
    runner.main()
    summary = json.loads((tmp_path / "summary.json").read_text())
    markdown = (tmp_path / "summary.md").read_text()
    ids = {row["id"] for row in load_validation()}
    assert summary["split"] == "validation" and summary["mode"] == "mock"
    assert summary["n_theorems"] == 3 and set(summary["theorem_ids"]) <= ids
    for arm, name in runner.ARM_NAMES.items():
        row = summary["arms"][arm]
        assert name in markdown and row["tokens"] == row["arm_only_wins"] == 0
        assert 0 <= row["turn_1_pass"] <= row["final_pass"] <= 3
        receipts = [json.loads(path.read_text()) for path in sorted(tmp_path.glob(f"*-{arm}.json"))]
        assert [record["theorem_id"] for record in receipts] == summary["theorem_ids"]
        assert all(1 <= len(record["attempts"]) <= 2 for record in receipts)
    assert all(column in markdown for column in ("Turn-1 Pass", "Final Pass", "Arm-Only Wins",
                                                  "Avg Turns", "Tokens"))
