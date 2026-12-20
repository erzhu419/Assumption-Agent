"""Gate A groups 1 and 8. All Lean fixtures use the excluded development cut.

The separate four-module grammar probe only asks Meta.isProp about synthetic
expressions. No test enumerates Mathlib declarations.
"""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re
from textwrap import indent

import pytest

from hegel_machine.cognition import m14_lean_kernel as kernel
from hegel_machine.cognition import m14_m3_lean as m3
from hegel_machine.cognition import m14_m3_runner as runner
from hegel_machine.cognition import m14_m3_settlement as settlement
from hegel_machine.cognition import m14_m3_witness_grammar as grammar
from hegel_machine.cognition.m14_contracts import (
    AttemptStatus, CertifiedArtifact, DeclKind, DomainContractMode, LevelScope, LiveDispatchDisabledError,
)
from test_m14_m3_settlement_and_receipts import PRIMARY_SPECS, _rejected

fixture_origin = "SYNTHETIC_GATE_A_FROM_34_PUBLIC_ONLY"
HEADER = "import Mathlib.Data.Nat.Defs"
WORLD = "m3_seq:S001:synthetic"
A, B = "m3_decl_S001_A", "m3_decl_S001_B"
ORIGINALS = ("orig_A", "orig_B", "orig_C")
PREFIX = "∀ (x : Nat) (y : Nat), (x ≤ y) → "
DELETED = PREFIX + "0 < y"
GUARD = "0 < x"
TARGET = PREFIX + "(0 < x) → 0 < y"
PROOF = "intro x y h hx\nexact Nat.lt_of_lt_of_le hx h"
REFUTE = "intro h\nexact Nat.lt_irrefl 0 (h 0 0 (Nat.le_refl _))"


def _prelude(names):
    return "\n".join(f"theorem {name} : {TARGET} := by\n" + indent(PROOF, "  ") for name in names)


def _task(names, prior=None):
    ok, ref, info = kernel.verify_whole_refutation(
        HEADER, DELETED, REFUTE, decl_name=names[-1], decl_version="deleted-v0", world_id=WORLD)
    assert ok, info
    clients = []
    for i in (1, 2):
        values = range(i, i + len(names))
        target = " ∧ ".join(f"0 < ({j} : Nat)" for j in values)
        ok, clean, info = kernel.verify_positive_artifact(HEADER, target, "decide")
        assert ok, info
        finish = "exact viaRepair" if len(names) == 1 else "exact And.intro viaRepair_A viaRepair_B"
        clients.append(m3.M3Client(
            f"client_{i}", target, clean.expected_type_digest, "",
            tuple(f"{j} {j} (by decide) (by decide)" for j in values), finish))
    return m3.M3Admission(
        header=HEADER, world_id=WORLD, decl_name=names[-1], original_names=ORIGINALS,
        variables=(("x", "Nat"), ("y", "Nat")), premises=("x ≤ y",), conclusion="0 < y",
        original_guard=GUARD, inhabit_tactics="exact ⟨1, 1, by decide, by decide, trivial⟩",
        family_coverage=("0 < (1 : Nat)", "decide"),
        separation_proof="exact ⟨1, 0, by decide, by decide⟩", negative_witness=("0", "0"),
        positive_witnesses=(("1", "1"), ("1", "2"), ("2", "2")),
        refutation=ref, refutation_proof=REFUTE, clients=tuple(clients), prior_artifact=prior)


def _poly_task():
    header = HEADER + "\nuniverse u"
    params = "{α : Type u} [Inhabited α]"
    deleted = f"∀ {params} (x : α) (y : α), (x = y) → y ≠ default"
    refute = "intro h\nexact @h (ULift.{u} Nat) ⟨ULift.up 0⟩ (ULift.up 0) (ULift.up 0) rfl rfl"
    ok, ref, info = kernel.verify_whole_refutation(
        header, deleted, refute, decl_name=A, decl_version="deleted-v0", world_id=WORLD)
    assert ok, info
    guard = "x ≠ default"
    proof = "intro α inst x y h hx\nexact fun hy => hx (h.trans hy)"
    clients = []
    for i in (1, 2):
        goal = f"({i} : Nat) ≠ default"
        ok, clean, info = kernel.verify_positive_artifact(header, goal, "decide")
        assert ok, info
        clients.append(m3.M3Client(
            f"client_{i}", goal, clean.expected_type_digest, "",
            (f"Nat inferInstance {i} {i} rfl (by decide)",), "exact viaRepair"))
    task = m3.M3Admission(
        header=header, world_id=WORLD, decl_name=A, original_names=ORIGINALS,
        parameters=params, parameter_args=("Nat", "inferInstance"),
        variables=(("x", "α"), ("y", "α")), premises=("x = y",), conclusion="y ≠ default",
        original_guard=guard, inhabit_tactics=(
            "exact ⟨ULift.{u} Nat, ⟨ULift.up 0⟩, ULift.up 1, ULift.up 1, rfl, "
            "by intro h; exact Nat.one_ne_zero (congrArg ULift.down h), trivial⟩"),
        separation_proof="exact ⟨1, 0, by decide, by decide⟩", negative_witness=("0", "0"),
        positive_witnesses=(("1", "1"), ("2", "2"), ("3", "3")),
        refutation=ref, refutation_proof=refute, clients=tuple(clients))
    return task, proof


@pytest.fixture(scope="module")
def admissions():
    def admit(task, installed=None):
        calls = []
        sandbox = kernel._sandbox

        def count(root, args, timeout, **kwargs):
            if not kwargs.get("compile_helper"):
                assert args == ["--stdin"] and timeout == 20.0
                calls.append(kwargs["source"])
            return sandbox(root, args, timeout, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(kernel, "_sandbox", count)
            result = m3.verify_m3_16op_admission(
                task, family_orig_names=ORIGINALS, guard=GUARD, proof_body=PROOF,
                remaining_budget_sec=lambda: 20.0, installed_artifacts=installed)
        assert result["ok"], (result["reason"], result["operations"][-1])
        assert len(calls) == 16
        assert "#bprrM3AssertAbsent [orig_A, orig_B, orig_C]" in calls[3]
        for index in (10, 13):
            names = (A, B) if task.prior_artifact else (A,)
            assert calls[index].count("#bprrM3CheckPosMulti") == 1
            assert f"using [{', '.join(names)}]" in calls[index]
            for replay in calls[index:index+3]:
                assert replay.count("#bprrM3AssertAbsent [orig_A, orig_B, orig_C]") == 1
                assert replay.count("#bprrM3InsertStoredTerm") == len(names)
                assert "Nat.lt_of_lt_of_le hx h" not in replay
                assert "try exact" not in replay
            cuts = [[s for s in replay.splitlines() if s.startswith("#bprrM3InsertStoredTerm ")]
                    for replay in calls[index:index+3]]
            assert cuts[0] == cuts[1] == cuts[2]
        return result

    single = _task((A,))
    a = admit(single)
    dual = _task((A, B), a["replacement"])
    b = admit(dual, {A: a["installed_repair"]})
    return (single, a), (dual, b)


def _binding_args(receipt, artifacts):
    return dict(expected_client_type_digest=receipt["target_digest"],
                expected_live_env_digest=receipt["env_digest"], required_artifacts=artifacts,
                expected_world_id=WORLD,
                expected_role_artifact_ids={n: art.artifact_id for n, art in artifacts.items()})


@pytest.mark.parametrize("code,diagnostic,timed_out,reason", [
    (1, "<stdin>:4:1: error: type mismatch", False, "lean_rejected"),
    (1, "<stdin>:4:1: error: unknown identifier 'heartbeat_bound'", False, "lean_rejected"),
    (1, "<stdin>:4:1: error: type mismatch\n  panic x\nhas type\n  Nat", False, "lean_rejected"),
    (1, "<stdin>:4:1: error: unknown identifier 'maximum number of heartbeats'", False, "lean_rejected"),
    (1, "<stdin>:4:1: error: unsolved goals\nheartbeat_limit : Nat\npanic x : Nat\nkilled : Bool\n⊢ False",
     False, "lean_rejected"),
    (1, "<stdin>:4:1: error: (deterministic) timeout at 'whnf', maximum number of heartbeats "
     "(200000) has been reached", False, "timeout"),
    (-9, "", True, "timeout"),
    (-9, "", False, "lean_infra_error"),
    (137, "<stdin>:4:1: error: type mismatch", False, "lean_infra_error"),
    (1, "", False, "lean_infra_error"),
    (1, "unstructured failure", False, "lean_infra_error"),
    (1, "<stdin>:4:1: error:   \n⊢ False", False, "lean_infra_error"),
    *[(1, "<stdin>:4:1: error: " + cause, False, "lean_infra_error")
      for cause in ("unknown module prefix 'Foo'", "unknown package 'Foo'", "invalid import",
                    "object file 'Foo.olean' does not exist", "INTERNAL PANIC", "bad_alloc",
                    "out of memory", "fatal error")],
    *[(1, "<stdin>:4:1: error: type mismatch\n  " + "x" * 4096 + "\n" + cause, False, "lean_infra_error")
      for cause in ("bwrap:", "sandbox", "PANIC at test", "killed", "out of memory", "segmentation fault",
                    "core dumped", "bus error", "SIGKILL", "SIGSEGV", "SIGABRT", "SIGTERM",
                    "INTERNAL PANIC", "std::bad_alloc")],
])
def test_private_lean_exit_requires_evidenced_rejection(monkeypatch, code, diagnostic, timed_out, reason):
    result = kernel._Result(code, diagnostic, "", timed_out)
    monkeypatch.setattr(kernel, "_run", lambda *_: result)
    for receipt in (m3._decode(result, "test", (), ()), m3._private_v2_replay("#bprrBegin\n", 1.)):
        assert not receipt["ok"] and receipt["reason"] == reason
        assert receipt["exit_code"] == code and receipt["timed_out"] is (reason == "timeout")
        assert receipt.get("infra_error", False) is (reason == "lean_infra_error")
        assert m3.lean_infra_error({"receipt": receipt}) is (reason == "lean_infra_error")


@pytest.mark.parametrize("expression", ["oom", "panic", "sandbox", "killed", "heartbeat"])
def test_diagnostic_only_receipt_preserves_lean_indentation(expression):
    diagnostic = (f"<stdin>:4:1: error: type mismatch\n  {expression}\nhas type\n  Nat : Type\n"
                  "but is expected to have type\n  Bool : Type")
    assert not m3.lean_infra_error(dict(exit_code=1, diagnostic=diagnostic))
    assert m3.lean_infra_error(dict(exit_code=1, diagnostic=diagnostic + "\nINTERNAL PANIC"))


@pytest.mark.parametrize("code,stderr", [(137, ""), (1, "bwrap: failed"), (1, "INTERNAL PANIC")])
def test_heartbeat_diagnostic_does_not_mask_process_failure(code, stderr):
    stdout = "<stdin>:4:1: error: (deterministic) timeout at 'whnf', maximum number of heartbeats reached"
    receipt = m3._decode(kernel._Result(code, stdout, stderr, False), "test", (), ())
    assert receipt["reason"] == "lean_infra_error" and receipt["infra_error"]
    assert not receipt["timed_out"]


@pytest.mark.parametrize("interrupted", range(1, 17))
def test_any_failed_private_process_blocks_admission(admissions, monkeypatch, interrupted):
    task, gate = admissions[0]
    operations = iter(gate["operations"])

    def replay(*args, **kwargs):
        op = next(operations)
        if op["op"] != interrupted:
            return dict(op["receipt"])
        error = m3._decode(kernel._Result(137, "", "", False), "test", (), ())
        if op["layer"].startswith("L5.disabled"):
            return dict(op["receipt"], ok=False, receipt=error)
        return error

    def positive(*args, **kwargs):
        receipt = replay()
        return receipt["ok"], receipt.get("artifact"), receipt

    monkeypatch.setattr(m3, "_private_v2_replay", replay)
    monkeypatch.setattr(m3, "verify_m3_positive_multi", positive)
    monkeypatch.setattr(m3, "verify_m3_disabled_control", replay)
    result = m3.verify_m3_16op_admission(task, family_orig_names=ORIGINALS, guard=GUARD, proof_body=PROOF)
    assert result["infra_error"] and result["reason"] == "lean_infra_error"
    assert not result["ok"] and result["actual_lean_checks"] == interrupted
    assert result["installed_repair"] is None and result["clients"] == ()


class TestLeanReplay:
    def test_alternative_valid_l3_proof_replayed_in_both_clients(self, admissions):
        task, result = admissions[0]
        ok, omega, info = m3.verify_m3_positive_multi(
            HEADER, TARGET, "intros; omega", decl_name=A, world_id=WORLD, family_orig_names=ORIGINALS)
        assert ok, info
        assert PROOF == "intro x y h hx\nexact Nat.lt_of_lt_of_le hx h"
        assert all(c.prelude_decls == "" for c in task.clients)
        assert result["actual_lean_checks"] == result["lean_ops"] == 16
        l3 = result["operations"][3]["receipt"]
        actual = l3["artifact"]
        assert actual == result["replacement"] == result["installed_repair"].artifact
        assert result["installed_repair"].stored_term == l3["stored_term"]
        assert actual.expected_type_digest == omega.expected_type_digest
        assert actual.body_digest != omega.body_digest and actual.artifact_id != omega.artifact_id
        for index in (10, 13):
            live = result["operations"][index]["receipt"]
            assert live["bound_artifact_ids"] == {A: actual.artifact_id}
            assert live["local_identities"][A] == kernel._artifact_identity(actual)
            assert live["local_identities"][A] != kernel._artifact_identity(omega)

    def test_installed_partner_requires_exact_identity_and_closed_term(self, admissions):
        (_, single), (dual, _) = admissions
        prior = single["installed_repair"]
        changed = replace(prior.artifact, env_digest="d" * 64)
        for invalid in (None, {}, {B: prior}, {A: replace(prior, artifact=changed)}):
            with pytest.raises(ValueError, match="(?i)installed"):
                m3.verify_m3_16op_admission(
                    dual, family_orig_names=ORIGINALS, guard=GUARD, proof_body=PROOF,
                    installed_artifacts=invalid)
        with pytest.raises(ValueError, match="encoding"):
            replace(prior, stored_term="by intros; omega").insertion()
        malformed = replace(prior, stored_term="m14-expr-v1:theorem_prop:by intros; omega")
        ok, _, receipt = m3.verify_m3_positive_multi(
            HEADER, "True", "trivial", prelude_decls=m3.M3LiveCut("", (malformed,)),
            family_orig_names=ORIGINALS)
        assert not ok and "BPRR_INVALID_ENCODING" in receipt["diagnostic"]
        with pytest.raises(ValueError, match="already contains"):
            replace(dual.clients[0], prelude_decls=_prelude((A, B)))

    def test_original_absence_qualified_before_exposure(self):
        names = ("Visible.leaked", "orig_B")
        clean = m3.verify_cut_original_absence(HEADER, "", names)
        assert clean.verified and clean.orig_names == names and not clean.diagnostic
        assert m3.is_verified_absence_qualification(clean)
        assert not m3.is_verified_absence_qualification(replace(clean))
        assert clean.env_digest == m3.m3_env_digest(HEADER, "")
        assert len(clean.qualification_digest) == 64
        other = m3.verify_cut_original_absence(HEADER, "", ("orig_B",))
        assert other.verified and clean.qualification_digest != other.qualification_digest
        leaked = "namespace Visible\ntheorem leaked : True := trivial\nend Visible"
        bad = m3.verify_cut_original_absence(HEADER, leaked, names)
        assert not m3.is_verified_absence_qualification(bad)
        assert not bad.verified and bad.reason == "BPRR_M3_LEAKED_ORIGINAL"
        assert "BPRR_M3_LEAKED_ORIGINAL Visible.leaked" in bad.diagnostic
        assert bad.env_digest == m3.m3_env_digest(HEADER, leaked)
        assert bad.qualification_digest != clean.qualification_digest

    def test_absence_requires_an_exact_authenticated_receipt(self, monkeypatch):
        monkeypatch.setattr(m3.secrets, "token_hex", lambda _: "a" * 32)
        valid = m3._ABSENT + json.dumps(dict(nonce="a" * 32, absent_verified=list(ORIGINALS))) + "\n"
        for receipt in ("", valid * 2, valid.replace("a" * 32, "b" * 32),
                        valid.replace("orig_A", "unexpected")):
            monkeypatch.setattr(m3, "_run", lambda *args: kernel._Result(0, "", receipt, False))
            assert not m3.verify_cut_original_absence(HEADER, "", ORIGINALS).verified

    def test_absence_launch_clamp_and_zero_remaining_budget(self, monkeypatch):
        checks = []

        def timeout(source, seconds, root):
            checks.append(seconds)
            return kernel._Result(-9, "", "", True)

        monkeypatch.setattr(m3, "_run", timeout)
        for budget in (0, -1, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                m3.verify_cut_original_absence(HEADER, "", ORIGINALS, timeout=budget)
        assert checks == []
        for budget in (0.125, 25, 35):
            q = m3.verify_cut_original_absence(HEADER, "", ORIGINALS, timeout=budget)
            assert not q.verified and q.reason == "timeout"
        assert checks == [0.125, 25, 25]

    def test_disabled_requires_absence_before_target_on_same_nonce(self):
        nonce = "f" * 32
        error = "<stdin>:15:8: error: unknown identifier 'viaRepair'\n"
        absent = m3._ABSENT + json.dumps(dict(nonce=nonce, absent_verified=list(ORIGINALS))) + "\n"
        target = m3._TARGET + json.dumps(dict(nonce=nonce, target_repr="True", target_context=[])) + "\n"
        for stream in (target, target + absent, absent * 2 + target,
                       absent.replace("orig_B", "orig_X") + target,
                       absent.replace(nonce, "b" * 32) + target):
            failed = m3._decode(kernel._Result(1, error, stream, False), nonce, ORIGINALS, ())
            assert not failed["ok"] and failed["target_verified"] is False

    def test_polymorphic_admission_keeps_the_universal_scope(self):
        task, proof = _poly_task()
        result = m3.verify_m3_16op_admission(
            task, family_orig_names=ORIGINALS, guard=task.original_guard, proof_body=proof)
        assert result["ok"], (result["reason"], result["operations"][-1])
        assert result["actual_lean_checks"] == 16
        rows = [op["receipt"] for op in result["operations"]]
        for index in (1, 3, 4, 6):
            assert rows[index]["level_params"] == ("u",)
            assert rows[index]["level_scope"] == LevelScope.POLYMORPHIC
        for index in (2, 5, 7, 8, 9):
            assert rows[index]["level_scope"] == LevelScope.MONOMORPHIC

    def test_authentication_and_single_term(self):
        nonce = "b" * 32
        source = m3._world(HEADER, "", nonce)
        source += "def M14Goal := BprrV2.Expected True\n#bprrM3Target\n"
        check = "#bprrM3CheckPosMulti M14Goal cert using []\n"
        proof = '#bprrM3Prove M14Goal cert "by trivial"\n'
        result = m3._run(source + proof + check, 25)
        assert m3._decode(result, nonce, (), ())["ok"]
        assert not m3._decode(result, "a" * 32, (), ())["ok"]
        duplicate = replace(result, stderr=result.stderr * 2)
        assert not m3._decode(duplicate, nonce, (), ())["ok"]
        assert not m3._decode(result, nonce, ORIGINALS, ())["ok"]
        for prefix, term, error in [
            (source.replace(nonce, "short"), proof, "BPRR_INVALID_NONCE"),
            (source + f'#bprrM3Nonce "{nonce}"\n', proof, "BPRR_INVALID_NONCE"),
            (source, proof.replace("by trivial", "by trivial\\n#check Nat"), "BPRR_INVALID_PROOF_TERM"),
        ]:
            failure = m3._run(prefix + term + check, 25)
            assert not failure.ok and error in failure.stdout, failure
            assert "BPRR_M3_REPLAY_JSON" not in failure.stderr

    @pytest.mark.parametrize("index", [0, 1])
    def test_complete_admission(self, admissions, index):
        task, result = admissions[index]
        names = (A, B) if index else (A,)
        assert result["fixture_origin"] == fixture_origin
        assert result["layer"] == "ADMITTED"
        assert len(result["clients"]) == 2
        ops = result["operations"]
        assert result["lean_ops"] == result["actual_lean_checks"] == len(ops) == 16
        assert [o["op"] for o in ops] == list(range(1, 17))
        controls = (["L5.disabled_B", "L5.disabled_A"] if index else
                    ["L5.disabled_removed", "L5.disabled_stub"])
        assert [o["layer"] for o in ops] == [
            "L2.boundary", "L2.inhabitance", "L1.separation", "L3", "L4.domain", "L4.negative",
            "L4.refutation", "L4.positive_1", "L4.positive_2", "L4.positive_3",
        ] + ["L5.live", *controls] * 2
        assert ops[0]["receipt"]["boundary_is_prop"] is True
        assert ops[0]["receipt"]["ok"] is False
        assert all(o["receipt"]["ok"] for o in ops[1:])
        assert ops[3]["receipt"]["absent_verified"] == ORIGINALS
        assert ops[6]["receipt"]["target_digest"] == task.refutation.target_digest
        assert ops[6]["receipt"]["level_scope"] == task.refutation.level_scope
        assert ops[6]["receipt"]["refutation"] == task.refutation
        assert result["replacement"].decl_version == "repaired-v1"
        required = {n: admissions[i][1]["replacement"] for i, n in enumerate(names)}
        for start, client in zip((10, 13), task.clients):
            live, first, second = (op["receipt"] for op in ops[start:start+3])
            assert live["target_digest"] == client.expected_type_digest
            cut = m3.M3LiveCut(client.prelude_decls, tuple(
                admissions[i][1]["installed_repair"] for i in range(index+1)))
            assert live["env_digest"] == m3.m3_env_digest(HEADER, cut)
            assert live["env_digest"] != m3.m3_env_digest(HEADER, client.prelude_decls)
            assert live["live_dependencies"] == names
            assert live["absent_verified"] == ORIGINALS
            assert live["bound_artifact_ids"] == {n: a.artifact_id for n, a in required.items()}
            for name, art in required.items():
                assert live["local_identities"][name] == kernel._artifact_identity(art)
            for control in (first, second):
                assert control["env_digest"] == control["receipt"]["env_digest"] == live["env_digest"]
                assert control["reason"] == "lean_rejected" and not control["timed_out"]
                assert control["receipt"]["ok"] is False
                assert control["absent_verified"] == control["receipt"]["absent_verified"] == ORIGINALS
                start, end, left, right = control["edited_span"]
                diagnostic = control["receipt"]["diagnostic"]
                assert diagnostic == control["diagnostic"]
                errors = re.findall(r"^<stdin>:(\d+):(\d+): error:", diagnostic, re.MULTILINE)
                assert len(errors) == 1
                line, column = map(int, errors[0])
                assert start <= line - control["receipt"]["proof_start_line"] + 1 <= end
                assert left <= column < right
            if index:
                assert "unknown identifier 'viaRepair_B'" in first["diagnostic"]
                assert "unknown identifier 'viaRepair_A'" in second["diagnostic"]
            else:
                assert "unknown identifier 'viaRepair'" in first["diagnostic"]
                assert "type mismatch" in second["diagnostic"]

    def test_equal_content_distinct_name_and_conjunctive_digest(self, admissions):
        (_, single), (_, dual) = admissions
        a, b = single["replacement"], dual["replacement"]
        assert a.decl_name == A and b.decl_name == B
        assert a.artifact_id != b.artifact_id
        assert kernel._artifact_identity(a) == kernel._artifact_identity(b)
        live = dual["operations"][10]["receipt"]
        args = _binding_args(live, {A: a, B: b})

        def check(**changes):
            return m3.verify_m3_artifact_binding(live, **(args | changes))[:2]

        assert check() == (True, "bound")
        for swapped in ({A: b, B: a}, {A: a, B: a}):
            assert check(required_artifacts=swapped) == (False, "decl_name_mismatch")
        for ids in ({A: b.artifact_id, B: a.artifact_id}, {A: a.artifact_id}):
            assert check(expected_role_artifact_ids=ids) == (False, "artifact_id_mismatch")
        assert check(expected_client_type_digest=a.expected_type_digest) == (
            False, "client_type_digest_mismatch")
        assert check(expected_live_env_digest=a.env_digest) == (False, "env_digest_mismatch")
        for bad_version in ("clean-v1", "deleted-v0"):
            assert check(required_artifacts={A: replace(a, decl_version=bad_version), B: b}) == (
                False, "invalid_decl_version")
        assert check(required_artifacts={A: a, B: replace(b, world_id="another")}) == (
            False, "world_id_mismatch")
        assert check(required_artifacts={A: a, B: replace(b, body_digest="altered")}) == (
            False, "local_identity_mismatch")

    @pytest.mark.parametrize("prelude", [
        "theorem orig_B : True := trivial",
        "namespace Visible\ntheorem orig_B : True := trivial\nend Visible\nopen Visible",
    ])
    def test_one_original_visible_in_cut(self, prelude):
        ok, art, r = m3.verify_m3_positive_multi(
            HEADER, "True", "trivial", prelude_decls=prelude, family_orig_names=ORIGINALS)
        assert not ok and art is None and not r["absent_verified"]
        assert "BPRR_M3_LEAKED_ORIGINAL orig_B" in r["diagnostic"]

    def test_dead_and_missing_repairs(self, admissions):
        (_, single), (_, dual) = admissions
        args = _binding_args(dual["operations"][10]["receipt"],
                             {A: single["replacement"], B: dual["replacement"]})
        body = (f"have _ := @{B} 2 2 (by decide) (by decide)\n"
                f"exact And.intro (@{A} 1 1 (by decide) (by decide)) (by decide)")
        ok, _, receipt = m3.verify_m3_positive_multi(
            HEADER, "0 < (1 : Nat) ∧ 0 < (2 : Nat)", body,
            prelude_decls=m3.M3LiveCut("", (single["installed_repair"], dual["installed_repair"])),
            repair_names=(A, B), family_orig_names=ORIGINALS)
        assert ok, receipt
        assert receipt["live_dependencies"] == (A,)
        assert B in receipt["local_identities"]
        assert m3.verify_m3_artifact_binding(receipt, **args)[:2] == (
            False, "missing_live_dependency")
        ok, _, receipt = m3.verify_m3_positive_multi(
            HEADER, "True", "trivial", prelude_decls=_prelude((A,)), repair_names=(A, B),
            family_orig_names=ORIGINALS)
        assert not ok and "BPRR_MISSING_PARENT" in receipt["diagnostic"]

    def test_l5_restored_sibling_is_rejected_inside_instantiated_cut(self, admissions):
        (task, _), (dual, _) = admissions
        restored = replace(
            dual.clients[0], prelude_decls=_prelude(("orig_B",)),
            arguments=task.clients[0].arguments,
            finish="exact And.intro viaRepair (@orig_B 2 2 (by decide) (by decide))")
        task = replace(task, clients=(restored, task.clients[1]))
        assert m3.verify_cut_original_absence(HEADER, task.prelude_decls, ORIGINALS).verified
        result = m3.verify_m3_16op_admission(
            task, family_orig_names=ORIGINALS, guard=GUARD, proof_body=PROOF)
        assert not result["ok"] and result["layer"] == "L5.live"
        assert "BPRR_M3_LEAKED_ORIGINAL orig_B" in result["operations"][-1]["receipt"]["diagnostic"]
        assert result["actual_lean_checks"] == 11 and not result["clients"]
        assert result["installed_repair"] is result["replacement"] is None
        disabled = m3.verify_m3_disabled_control(
            HEADER, restored.prelude_decls, client_target="True", disabled_proof_body="exact viaRepair",
            edited_span=(1, 1, 8, 17), expected_site_tokens=("viaRepair",),
            family_orig_names=ORIGINALS,
            expected_live_env_digest=m3.m3_env_digest(HEADER, restored.prelude_decls))
        assert not disabled["ok"] and "BPRR_M3_LEAKED_ORIGINAL orig_B" in disabled["diagnostic"]

    def test_l5_incomplete_quarantine_and_forged_dependencies_fail_closed(self, admissions, monkeypatch):
        task, gate = admissions[0]
        monkeypatch.setattr(m3, "_run", lambda *a: pytest.fail("launched Lean with no quarantine"))
        with pytest.raises(TypeError, match="family_orig_names"):
            m3.verify_m3_16op_admission(task, guard=GUARD, proof_body=PROOF)
        with pytest.raises(ValueError, match="Incomplete family"):
            m3.verify_m3_16op_admission(
                task, guard=GUARD, proof_body=PROOF, family_orig_names=ORIGINALS[:1])
        ok, _, receipt = m3.verify_m3_positive_multi(HEADER, "True", "trivial", repair_names=(A,))
        assert not ok and receipt["reason"] == "invalid_source"
        for op in gate["operations"][10:]:
            row = op["receipt"]
            assert m3.l5_quarantine_verified(row, ORIGINALS)
            assert not m3.l5_quarantine_verified(row | {"absent_verified": ORIGINALS[:-1]}, ORIGINALS)
            for field in ("dependencies", "value_dependencies", "local_identities"):
                tainted = {field: {"orig_B": {}} if field == "local_identities" else ("orig_B",)}
                assert not m3.l5_quarantine_verified(row | tainted, ORIGINALS)
                if "receipt" in row:
                    changed = row | {"receipt": row["receipt"] | tainted}
                    assert not m3.l5_quarantine_verified(changed, ORIGINALS)

    @pytest.mark.parametrize("body, goal, span, token, diagnostic", [
        ("have viaRepair := True.intro\nconstructor\nexact viaRepair", "True ∧ True",
         (3, 3, 8, 17), "viaRepair", "unsolved goals\ncase right"),
        ("exact Nat.unknown", "True", (1, 1, 8, 19), "Nat.unknown", "unknown constant 'Nat.unknown'"),
    ])
    def test_disabled_rejects_opening_by_and_unknown_constant(self, body, goal, span, token, diagnostic):
        result = m3.verify_m3_disabled_control(
            HEADER, "", client_target=goal, disabled_proof_body=body, edited_span=span,
            family_orig_names=ORIGINALS, expected_site_tokens=(token,),
            expected_live_env_digest=m3.m3_env_digest(HEADER, ""))
        assert not result["ok"] and result["reason"] == "lean_rejected"
        opening = result["receipt"]["proof_start_line"] - 1
        position = f"{opening}:41" if token == "viaRepair" else f"{opening + 1}:8"
        assert result["diagnostic"].startswith(f"<stdin>:{position}: error: {diagnostic}")

    def test_polymorphic_type_and_stored_expr_match_v2(self):
        header = HEADER + "\nuniverse u"
        prelude = "noncomputable def LocalId {α : Type u} (x : α) : α := x"
        goal = "∀ {α : Type u} [Inhabited α] (x : α), LocalId x = x"
        proof = "intros; rfl"
        ok, v2, info = kernel.verify_positive_artifact(header, goal, proof, prelude_decls=prelude)
        assert ok, info
        ok, art, receipt = m3.verify_m3_positive_multi(header, goal, proof, prelude_decls=prelude)
        assert ok, receipt
        assert kernel._artifact_identity(art) == kernel._artifact_identity(v2)
        assert receipt["level_scope"] == LevelScope.POLYMORPHIC
        assert receipt["stored_term"] == info["stored_term"]
        assert receipt["level_params"] == ("u",)
        assert "LocalId" in receipt["local_identities"]
        replayed = kernel.replay_stored_term(header, prelude, goal, receipt["stored_term"])
        assert replayed["ok"] and replayed["checked_term_digest"] == art.checked_term_digest

    @pytest.mark.parametrize("body, span, passed", [
        ("exact viaRepair", (1, 1, 8, 17), True),
        ("have viaRepair : True := trivial\nexact viaRepair", (2, 2, 2, 17), True),
        ("exact viaRepair", None, False),
        ("skip", None, False),
        ("skip\nexact viaRepair", (1, 1, 2, 6), False),
        ("exact )", (1, 1, 2, 9), False),
        ("exact Nat.zero_lt_succ 0", (1, 1, 2, 26), False),
    ])
    def test_strict_disabled(self, body, span, passed):
        cut = _prelude((A,))
        result = m3.verify_m3_disabled_control(
            HEADER, cut, client_target="0 < (1 : Nat)", disabled_proof_body=body,
            expected_live_env_digest=m3.m3_env_digest(HEADER, cut), edited_span=span,
            family_orig_names=ORIGINALS,
            expected_site_tokens=("viaRepair",))
        assert result["ok"] is passed, result

    @pytest.mark.parametrize("target, body, span, token", [
        ("(0 : Nat) = 0", "have viaRepair := True.intro\nexact Eq.symm viaRepair",
         (2, 2, 2, 25), "viaRepair"),
        ("False ∨ True", "have viaRepair := True.intro\nexact Or.inl viaRepair",
         (2, 2, 2, 24), "viaRepair"),
        ("False ∧ True", "have viaRepair_A := True.intro\nhave viaRepair_B := True.intro\n"
         "exact And.intro viaRepair_A viaRepair_B", (3, 3, 2, 29), "viaRepair_A"),
    ])
    def test_disabled_stub_application_mismatch(self, target, body, span, token):
        result = m3.verify_m3_disabled_control(
            HEADER, "", client_target=target, disabled_proof_body=body, edited_span=span,
            family_orig_names=ORIGINALS, expected_site_tokens=(token,),
            expected_live_env_digest=m3.m3_env_digest(HEADER, ""))
        assert result["ok"] and "error: application type mismatch" in result["diagnostic"], result

    @pytest.mark.parametrize("local", [
        "axiom unused : True", "opaque unused : Nat := 0",
        "unsafe def unused : Nat := 0", "partial def unused (x : Nat) : Nat := unused x",
        "theorem unused : True := by sorry",
        "def backend : Nat := 0\n@[implemented_by backend] def unused : Nat := 0",
    ])
    def test_lean_rejects_entire_local_delta(self, local):
        nonce = "a" * 32
        src = m3._world(HEADER, "", nonce) + local + "\n"
        src += "def M14Goal := BprrV2.Expected True\n#bprrM3Target\n"
        src += '#bprrM3Prove M14Goal cert "by trivial"\n#bprrM3CheckPosMulti M14Goal cert using []\n'
        result = m3._run(src, 25)
        assert not result.ok and not result.timed_out and "BPRR_" in result.stdout
        assert "BPRR_M3_REPLAY_JSON" not in result.stderr

    def test_duplicate_witness_alias_and_sampled_only_rejected(self, admissions):
        task, _ = admissions[0]
        alias = replace(task, positive_witnesses=(("1", "1"), ("1", "2"), ("1 + 0", "2")))
        cut, target = alias._concrete("(x ≤ y) ∧ (0 < x)", alias.positive_witnesses[2],
                                      alias.positive_witnesses[:2])
        ok, _, result = m3.verify_m3_positive_multi(
            HEADER, target, "decide +kernel", prelude_decls=cut)
        assert not ok and result["reason"] == "lean_rejected"
        bad = m3.verify_m3_16op_admission(
            replace(task, domain_mode=DomainContractMode.SAMPLED_ONLY),
            family_orig_names=ORIGINALS, guard=GUARD, proof_body=PROOF)
        assert not bad["ok"] and bad["layer"] == "L4.domain"
        assert bad["lean_ops"] == 16 and bad["actual_lean_checks"] == 4
        assert bad["replacement"] is None and not bad["clients"]
        expired = m3.verify_m3_16op_admission(
            task, family_orig_names=ORIGINALS, guard=GUARD, proof_body=PROOF, remaining_budget_sec=lambda: 0)
        assert not expired["ok"] and expired["actual_lean_checks"] == 0
        assert expired["lean_ops"] == 16


_NESTED_APPLICATIONS = (("core", "dumped"), ("f", "dumped"), ("core", "y"))
_OUTER_NAMES = ("f", "myquit", "unskilled", "mySigTerm", "abortedX", "aborted", "killed", "SIGTERM")
_ABORTED_MISMATCH = ("type mismatch\n  aborted (core dumped)\nhas type\n  Nat : Type\n"
                     "but is expected to have type\n  0 < dumped : Prop")
_DUMPED_MISMATCH = ("type mismatch\n  dumped\nhas type\n  Nat : Type\n"
                    "but is expected to have type\n")


def _composed_goal(outer):
    return (f"unsolved goals\n{outer} core : Nat → Nat\ndumped : Nat\n"
            f"⊢ {outer} (core dumped) = dumped")


class TestRealLean:
    @pytest.mark.parametrize("header,conclusion,proof,expected", [
        *(("", "0 < y", f"intro bus error h hx\n{tactic}", "bus error : Nat")
          for tactic in ("assumption", "rfl", "apply hx", "contradiction",
                         "rw [Nat.add_zero]", "first | assumption | rfl")),
        ("import Mathlib.Algebra.Order.Archimedean.Basic", "1 < y", "intro bus error h hx\nlinarith",
         "linarith failed to find a contradiction\ncase h\nbus error : ℕ"),
        ("", "1 < y", "intro x bad_alloc h hx\nomega", "a := ↑bad_alloc"),
        ("", "0 < y", "intro x bad_alloc h hx\ndecide",
         "expected type must not contain free variables\n  0 < bad_alloc"),
        ("", "0 < y", "intro x! bad_alloc h hx", "unsolved goals\nx! bad_alloc : Nat"),
        ("", "0 < y", "intro stack overflow h hx", "unsolved goals\nstack overflow : Nat"),
        ("", "0 < y", "intro memory exhausted h hx", "unsolved goals\nmemory exhausted : Nat"),
        ("", "0 < y", "intro SIGTERM y h hx\nexact h 0", "term has type\n  SIGTERM ≤ y"),
        ("", "0 < y", "intro x overflow h hx\nlet stack (n : Nat) := n\nexact stack overflow",
         "type mismatch\n  stack overflow\nhas type"),
        *(("", "0 < y", f"intro x {var} h hx\nlet {fn} (n : Nat) := n\nexact {fn} ({fn} {var})",
           f"type mismatch\n  {fn} ({fn} {var})\nhas type")
          for fn, var in _NESTED_APPLICATIONS),
        ("", "0 < y", "intro x dumped h hx\nlet aborted (n : Nat) := n\nlet core (n : Nat) := n\n"
         "exact aborted (core dumped)", _ABORTED_MISMATCH),
        ("", "0 < y", "intro x bad_alloc h hx\nchange True",
         "'change' tactic failed, pattern\n  True\nis not definitionally equal to target\n  0 < bad_alloc"),
        ("", "0 < y", "intro x bad_alloc h hx\nexact h 0",
         "function expected at\n  h\nterm has type\n  x ≤ bad_alloc"),
        *(("", "0 < y", f"intro x {name} h hx\nexact {name}", f"type mismatch\n  {name}\nhas type")
          for name in ("sigterm", "SIGTERM", "killed!")),
        ("", "0 < y", "intro x error h hx\nlet bus (n : Nat) := n\nexact bus error",
         "type mismatch\n  bus error\nhas type"),
        ("import Mathlib.Algebra.Order.Archimedean.Basic", "1 < y", "intro bus error h hx\naesop",
         "Initial goal:\n  bus error : ℕ"),
        ("import Mathlib.Algebra.Order.Archimedean.Basic", "1 < y",
         "intro bus error h hx\nby_cases h0 : bus < error\n· aesop\n· aesop",
         "Initial goal:\n  case pos\n  bus error : ℕ"),
    ])
    def test_tactic_failures_with_runtime_names(self, header, conclusion, proof, expected):
        target = f"∀ x y : Nat, x ≤ y → 0 < x → {conclusion}"
        ok, artifact, receipt = m3.verify_m3_positive_multi(header, target, proof)
        assert ok is False and artifact is None
        assert receipt["exit_code"] == 1 and receipt["target_verified"] is True
        assert expected in receipt["diagnostic"]
        if "by_cases" in proof:
            assert "case neg\nbus error : ℕ" in receipt["diagnostic"]
        _assert_l3_receipt("lean_rejected", receipt)

    @pytest.mark.parametrize("fn,var", _NESTED_APPLICATIONS)
    def test_nested_application_goal(self, fn, var):
        target = "∀ (f : Nat → Nat) (x : Nat), f (f x) = x"
        ok, artifact, receipt = m3.verify_m3_positive_multi("", target, f"intro {fn} {var}")
        assert ok is False and artifact is None
        assert receipt["exit_code"] == 1 and receipt["target_verified"] is True
        expected = f"unsolved goals\n{fn} : Nat → Nat\n{var} : Nat\n⊢ {fn} ({fn} {var}) = {var}"
        assert expected in receipt["diagnostic"]
        _assert_l3_receipt("lean_rejected", receipt)

    @pytest.mark.parametrize("outer", _OUTER_NAMES)
    def test_composed_application_goal(self, outer):
        target = "∀ (f g : Nat → Nat) (x : Nat), f (g x) = x"
        ok, artifact, receipt = m3.verify_m3_positive_multi("", target, f"intro {outer} core dumped")
        assert ok is False and artifact is None
        assert receipt["exit_code"] == 1 and receipt["target_verified"] is True
        assert _composed_goal(outer) in receipt["diagnostic"]
        _assert_l3_receipt("lean_rejected", receipt)

    @pytest.mark.parametrize("outer", _OUTER_NAMES)
    def test_composed_application_expected_type(self, outer):
        target = "∀ (f g : Nat → Nat) (x : Nat), f (g x) = x"
        body = f"intro {outer} core dumped\nexact dumped"
        ok, artifact, receipt = m3.verify_m3_positive_multi("", target, body)
        assert ok is False and artifact is None
        assert receipt["exit_code"] == 1 and receipt["target_verified"] is True
        assert receipt["diagnostic"].endswith(_DUMPED_MISMATCH + f"  {outer} (core dumped) = dumped : Prop\n")
        _assert_l3_receipt("lean_rejected", receipt)

    @pytest.mark.parametrize("proof,expected", [
        ("intro x bad_alloc h hx\nby_cases h0 : x = 0",
         "case pos\nx bad_alloc : ℕ\nh : x ≤ bad_alloc\nhx : 0 < x\nh0 : x = 0\n⊢ 0 < bad_alloc\n\n"
         "case neg\nx bad_alloc : ℕ\nh : x ≤ bad_alloc\nhx : 0 < x\nh0 : ¬x = 0\n⊢ 0 < bad_alloc"),
        ("intro bus error h hx", "bus error : ℕ\nh : bus ≤ error\nhx : 0 < bus\n⊢ 0 < error"),
    ], ids=["two-goals", "grouped-binder"])
    def test_unsolved_goals_are_math_rejections(self, admissions, proof, expected):
        version = kernel._sandbox(m3.LEAN_ENV, ["--version"], 5)
        assert version.ok and version.stdout.startswith("Lean (version 4.15.0,")
        task, _ = admissions[0]
        gate = m3.verify_m3_16op_admission(
            task, family_orig_names=ORIGINALS, guard=GUARD, proof_body=proof)
        assert gate["layer"] == "L3" and gate["actual_lean_checks"] == 4
        receipt = gate["operations"][-1]["receipt"]
        assert receipt["exit_code"] == 1 and receipt["target_verified"] is True
        assert receipt["diagnostic"].endswith(f": error: unsolved goals\n{expected}\n")
        for result in (gate, receipt):
            assert result["ok"] is False and result["reason"] == "lean_rejected"
            assert result["infra_error"] is False and result["timed_out"] is False


NARROW = {
    "Measurable": "Mathlib.MeasureTheory.MeasurableSpace.Defs",
    "AEMeasurable": "Mathlib.MeasureTheory.Measure.MeasureSpaceDef",
    "MeasureTheory.Integrable": "Mathlib.MeasureTheory.Function.L1Space",
    "Differentiable": "Mathlib.Analysis.Calculus.FDeriv.Basic",
}
CORE = ("intros; first | (assumption; done) | (rfl; done) | (contradiction; done)"
        " | (omega; done) | (decide; done) | (simp_all; done)")


def _public_inventory():
    path = Path(__file__).resolve().parents[1] / "docs/architecture/M14_M3_EXCLUSION_INVENTORY.json"
    assert sha256(path.read_bytes()).hexdigest() == (
        "67e79a77c335f221e041df65c0048947fa0151b1789d29b0e869e6e8b914115d")
    return tuple(row["module"] for row in json.loads(path.read_bytes())["modules"])


class TestLeanGrammar:
    def test_two_disjoint_meta_is_prop_runs(self, monkeypatch):
        programs = []
        runner = m3._run

        def observe(src, timeout, root):
            programs.append(src)
            return runner(src, timeout, root)

        monkeypatch.setattr(m3, "_run", observe)
        result = m3.verify_guard_grammar_47_is_prop()
        assert result["ok"] and result["fixture_origin"] == fixture_origin
        assert result["candidate_theorems_inspected"] == 0
        assert result["narrow_modules"] == tuple(NARROW.values())
        assert result["public_modules"] == _public_inventory()
        assert len(programs) == 2
        templates = m3.M3_GUARD_GRAMMAR_V1_TEMPLATES
        assert result["is_prop"] == {t.template_id: True for t in templates}
        for narrow, src, count in zip((False, True), programs, (43, 4)):
            expected = tuple(NARROW.values()) if narrow else _public_inventory()
            imports = tuple(s[7:] for s in src.splitlines() if s.startswith("import "))
            assert imports == ("BprrM3", *expected)
            assert src.count("#bprrM3CheckIsProp ") == count
            assert "thmInfo" not in src and "theorem " not in src and "#bprrDeps" not in src
            assert sum(t.is_narrow_4_module == narrow and result["is_prop"][t.template_id] is True
                       for t in templates) == count
            for t in templates:
                if t.is_narrow_4_module == narrow:
                    assert f"BprrV2.Expected ({t.synthetic_prop_expr})" in src

    @pytest.mark.parametrize("module", _public_inventory())
    def test_enum_exact_module_and_real_fallback(self, module):
        caps = m3.inspect_cut_t_enum_capabilities([module])
        if module in {"Mathlib.Algebra.Group.Defs", "Mathlib.Order.Defs.PartialOrder"}:
            assert caps["unreachable_tactic"] is False
        if module == "Mathlib.Data.Nat.Defs":
            assert not any(caps[k] for k in ("norm_num", "linarith", "aesop"))
        preamble = m3.build_t_enum_preamble(caps)
        tactic = m3.build_t_enum_tactic(caps)
        assert preamble == tuple(line for key, line in (
            ("unused_tactic", "set_option linter.unusedTactic false"),
            ("unreachable_tactic", "set_option linter.unreachableTactic false")) if caps[key])
        assert tactic == CORE + "".join(
            f" | ({k}; done)" for k in ("norm_num", "linarith", "aesop") if caps[k])
        lines = [f"import {module}", *preamble, f"example : ∀ n : Nat, n = n := by\n  {tactic}"]
        if module == "Mathlib.Analysis.SpecialFunctions.Pow.Real":
            assert caps["norm_num"] and caps["linarith"]
            goal = "∀ x y : Real, x ≤ y → 2*x + (1 + 1) < 2*y + (1 + 2)"
            through_norm = tactic.split(" | (linarith;", 1)[0].removeprefix("intros; ")
            lines.extend([
                f"example : {goal} := by",
                "  intro x y h",
                f"  fail_if_success ({through_norm})",
                "  fail_if_success guard_target = 2*x + 2 < 2*y + 3",
                "  norm_num",
                "  guard_target = 2*x + 2 < 2*y + 3",
                "  linarith",
                f"example : {goal} := by\n  {tactic.split(' | (aesop;', 1)[0]}",
                f"example : {goal} := by\n  {tactic}",
            ])
        result = m3._run("\n".join(lines) + "\n", 25)
        assert result.ok and result.stdout == result.stderr == "", (module, result)


def test_inventory_and_grammar_metadata():
    assert len(set(_public_inventory())) == 34
    assert m3.GATE_A_MODULES == _public_inventory()
    assert set(NARROW.values()).isdisjoint(m3.GATE_A_MODULES)
    templates = m3.M3_GUARD_GRAMMAR_V1_TEMPLATES
    assert len(set(t.template_id for t in templates)) == len(templates) == 47
    assert Counter(t.family for t in templates) == {
        "Order": 8, "Algebra/Rings/Fields": 9, "Sets/Finset/List/Comb": 12,
        "Topology": 7, "Analysis/Measure": 6, "LinearAlgebra/Geom": 5}
    assert {t.head_symbol: t.narrow_module for t in templates if t.is_narrow_4_module} == NARROW
    assert sum(t.narrow_module is None for t in templates) == 43
    assert sum(t.is_narrow_4_module for t in templates) == 4
    for module in NARROW.values():
        with pytest.raises(ValueError, match="public inventory"):
            m3.inspect_cut_t_enum_capabilities([module])
        ok, _, r = m3.verify_m3_positive_multi(f"import {module}", "True", "trivial")
        assert not ok and r["reason"] == "invalid_source"


def test_compound_original_multiset_incidence_signature():
    # The caller supplies top-level And leaves after canonicalization.
    a, b, c, d, e, f, g, h = [kernel._digest(atom) for atom in "abcdefgh"]
    choices = ((a, b), (c,), (a,), (e, d), (d,), (f,), (g,), (h, h))

    def signatures(menu):
        return m3.guard_menu_signatures(menu, original=0, trap1=1, trap_indices=(1, 2),
                                        eligible_match_indices=(3, 4, 5, 6, 7))

    sig = signatures(choices)
    assert sig[0] == sig[3] == (2, (1, 2))
    assert sig[7] == (2, (1, 1))
    for invalid in ((choices[0], (a,), *choices[2:]), (choices[0], (c, d), *choices[2:]),
                    (*choices[:3], (e, f), *choices[4:6], (e,), choices[7])):
        with pytest.raises(ValueError, match="EXC_MENU_LEAKAGE"):
            signatures(invalid)


def test_lean_guard_atoms_are_closed_canonical_and_alpha_invariant():
    guards = ("(1:Nat)<2 ∧ ((∀ x : Nat, x=x) ∧ True)", "((1 : Nat) < 2)",
              "(∀ renamed : Nat, renamed = renamed)", "(True ∧ True)", "True ∨ (True ∧ False)")
    rows = m3.canonicalize_guard_atoms_lean(HEADER, "", guards)
    true_json = [0, {"const": {"name": "True", "levels": []}}]
    true_sha = sha256(json.dumps(true_json, sort_keys=True, separators=(",", ":"),
                                 ensure_ascii=True).encode("utf-8")).hexdigest()
    assert rows[0] == (rows[1][0], rows[2][0], true_sha)
    assert rows[3] == (true_sha, true_sha)
    assert len(rows[4]) == 1
    assert grammar.decompose_conjunctive_atoms(rows[0]) == rows[0]
    with pytest.raises(RuntimeError, match="BPRR_UNSUPPORTED_NON_PROP"):
        m3.canonicalize_guard_atoms_lean(HEADER, "", ["Nat"])


def test_open_guard_atoms_keep_the_complete_shared_telescope_and_menu_decision():
    choices = ("x < y ∧ y < z", "z < x", "x ≤ y ∧ y ≤ z", "x<y",
               "x ≠ y", "z ≤ x", "x = z", "x < z", "x < y", "(x)<y")
    rows = m3.canonicalize_guard_atoms_lean(HEADER, "variable (x y z : Nat)", choices)
    for prefix in ("(x y z : Nat)", "∀ (x y z : Nat), "):
        assert rows == m3.canonicalize_guard_atoms_lean(HEADER, "", choices, binder_prefix=prefix)
    renamed = tuple(expr.translate(str.maketrans("xyz", "abc")) for expr in choices)
    assert rows == m3.canonicalize_guard_atoms_lean(
        HEADER, "", renamed, binder_prefix="∀ a b c : Nat,")
    assert rows[3] == rows[8] == rows[9] == (rows[0][0],)
    assert len({rows[0][0], rows[0][1], rows[7][0]}) == 3
    roles = dict(eligible_match_indices=(2, 3, 4, 5, 6), trap_indices=(1, 7))
    for i in (3, 8, 9):
        menu = (*rows[:3], rows[i], *rows[4:8])
        ok, reason, details = grammar.audit_guard_menu_anti_disclosure(
            0, 1, canonical_atom_digests=menu, **roles)
        assert not ok and reason == "EXC_MENU_LEAKAGE"
        assert details["signatures"][0] == (2, (1, 2))
        assert details["signatures"][2] == (2, (1, 1))
        assert not details["matching_indices"]
        raw = (*choices[:3], choices[i], *choices[4:8])
        assert grammar.audit_guard_menu_anti_disclosure(0, 1, raw, **roles) == (
            False, "EXC_MENU_LEAKAGE", {})
    with pytest.raises(RuntimeError, match="BPRR_UNSUPPORTED_NON_PROP"):
        m3.canonicalize_guard_atoms_lean(HEADER, "variable (x : Nat)", ["x"])


def test_bound_guard_alpha_renaming_preserves_the_leakage_rejection():
    rows = m3.canonicalize_guard_atoms_lean(HEADER, "", (
        "(∀ x : Nat, x < x) ∧ True", "False", "1 < (2 : Nat) ∧ 3 < (4 : Nat)",
        "∀ x : Nat, x < x", "0 < (1 : Nat)", "2 < (3 : Nat)", "4 < (5 : Nat)",
        "5 < (6 : Nat)", "∀ z : Nat, z < z", "∀ x : Nat, x < x ∧ True"))
    assert rows[3] == rows[8] == (rows[0][0],)
    assert len(rows[9]) == 1
    for spelling in (3, 8):
        menu = (*rows[:3], rows[spelling], *rows[4:8])
        ok, reason, details = grammar.audit_guard_menu_anti_disclosure(
            0, 1, menu, eligible_match_indices=(2, 3, 4, 5, 6), trap_indices=(1, 7))
        assert not ok and reason == "EXC_MENU_LEAKAGE"
        assert details["signatures"][0] == (2, (1, 2))


def test_polymorphic_guard_atoms_preserve_instance_and_universe_structure():
    rows = []
    for level in ("u", "w"):
        rows.append(m3.canonicalize_guard_atoms_lean(
            HEADER + f"\nuniverse {level}", "", ("x < y ∧ x = y", "x<y", "x=y"),
            binder_prefix=f"{{α : Type {level}}} [LT α] (x y : α)"))
    assert rows[0] == rows[1]
    assert rows[0][0] == rows[0][1] + rows[0][2]


def test_surface_diagnostics_are_always_nonqualifying():
    choices = ["x < y ∧ y < z", "Q", "R ∧ S", "x<y", "W", "T", "U", "V"]
    roles = dict(eligible_match_indices={2, 3, 4, 5, 6}, trap_indices={1, 7})
    results = []
    for choices[3] in ("x<y", "x < y", "((x   <y))"):
        results.append(grammar.diagnose_surface_guard_menu_nonqualifying(0, 1, choices, **roles))
    assert results[0] == results[1] == results[2]
    assert results[0]["qualifying"] is False and results[0]["reason"] == "EXC_MENU_LEAKAGE"
    assert results[0]["signatures"][0] == (2, (1, 2))
    choices[3] = "(x)<y"
    result = grammar.diagnose_surface_guard_menu_nonqualifying(0, 1, choices, **roles)
    assert result["reason"] == "OK" and result["qualifying"] is False
    assert grammar.audit_guard_menu_anti_disclosure(0, 1, choices, **roles) == (
        False, "EXC_MENU_LEAKAGE", {})
    for op in ("<", "≤", "≠", "=", "∈", "∉", "⊆", "∧", "∨", "→", "+", "-", "*", ",", ":"):
        assert grammar.decompose_conjunctive_atoms(f"F(x{op}y)") == (
            grammar.decompose_conjunctive_atoms(f"F ( x {op} y )"))


def test_only_trap2_matches_signature_fails_closed():
    choices = ["P ∧ Q", "R", "S ∧ T", "U", "V", "W", "X", "Y"]
    eligible = (3, 4, 5, 6, 7)
    rows = [tuple(map(kernel._digest, c.split(" ∧ "))) for c in choices]
    for menu in (rows, list(map(list, rows))):
        ok, reason, details = grammar.audit_guard_menu_anti_disclosure(
            0, 1, menu, eligible_match_indices=eligible, trap_indices=(1, 2))
        assert not ok and reason == "EXC_MENU_LEAKAGE" and not details["matching_indices"]
        assert details["signatures"][0] == details["signatures"][2] == (2, (1, 1))
        for invalid in ((0,), (1,), (2,), (False,), (True,), (2, *eligible)):
            assert grammar.audit_guard_menu_anti_disclosure(
                0, 1, menu, eligible_match_indices=invalid, trap_indices=(1, 2))[:2] == (
                    False, "EXC_MENU_LEAKAGE")
    with pytest.raises(TypeError, match="eligible_match_indices"):
        grammar.audit_guard_menu_anti_disclosure(0, 1, rows, trap_indices=(1, 2))
    for raw in ("abc", "a" * 64, ("a" * 63,), ("F" * 64,), ("g" * 64,), None, (), (None,)):
        assert grammar.audit_guard_menu_anti_disclosure(
            0, 1, [*rows[:-1], raw], eligible_match_indices=eligible, trap_indices=(1, 2)) == (
                False, "EXC_MENU_LEAKAGE", {})
    with pytest.raises(ValueError, match="EXC_MENU_LEAKAGE"):
        m3.guard_menu_signatures(menu, original=0, trap1=1, eligible_match_indices=eligible,
                                 trap_indices=(1, 2))


def test_enum_caps_require_true_not_truthiness():
    caps = dict(unused_tactic=1, unreachable_tactic="yes", norm_num=1, linarith="yes")
    assert m3.build_t_enum_preamble(caps) == ()
    assert m3.build_t_enum_tactic(caps) == CORE


def test_digest_pins_and_offline_switches(monkeypatch):
    expected = kernel._digest([kernel._PINS, sha256(kernel._HELPER.read_bytes()).hexdigest(),
                               sha256(m3._M3.read_bytes()).hexdigest(), HEADER, "", ""])
    assert expected == m3.m3_env_digest(HEADER, "")
    assert m3.m3_env_digest(HEADER, "", "attrs") != expected
    with monkeypatch.context() as context:
        context.setattr(kernel, "_HELPER", m3._M3)
        with pytest.raises(RuntimeError, match="pin mismatch"):
            m3.m3_env_digest(HEADER, "")
    for key in ("M14_ALLOW_LIVE_LLM", "CODEX_ROUTER_BACKUP_AUTO_REDEEM"):
        with monkeypatch.context() as context:
            context.setenv(key, "1")
            with pytest.raises(LiveDispatchDisabledError):
                m3.build_t_enum_tactic({})


def test_binding_all_conditions_without_lean():
    art = CertifiedArtifact(WORLD, A, "repaired-v1", DeclKind.THEOREM_PROP, "type", (),
                            LevelScope.MONOMORPHIC, (), "standard", "term", "body", "cut", ())
    receipt = dict(ok=True, target_digest="client", env_digest="live", live_dependencies=(A,),
                   local_identities={A: kernel._artifact_identity(art)})
    args = _binding_args(receipt, {A: art})
    assert m3.verify_m3_artifact_binding(receipt, **args) == (True, "bound", {A: art.artifact_id})
    mutated = replace(art, env_digest="other")
    assert mutated.artifact_id != art.artifact_id
    assert kernel._artifact_identity(mutated) == kernel._artifact_identity(art)
    assert m3.verify_m3_artifact_binding(
        receipt, **(args | dict(required_artifacts={A: mutated})))[:2] == (False, "artifact_id_mismatch")
    for ids in (None, [], {}, {B: art.artifact_id}, {A: art.artifact_id, B: mutated.artifact_id}):
        assert m3.verify_m3_artifact_binding(
            receipt, **(args | dict(expected_role_artifact_ids=ids)))[:2] == (False, "artifact_id_mismatch")
    with pytest.raises(TypeError, match="expected_role_artifact_ids"):
        m3.verify_m3_artifact_binding(receipt, **{
            k: v for k, v in args.items() if k != "expected_role_artifact_ids"})
    for changes, reason in [
        (dict(ok=False), "receipt_not_ok"), (dict(target_digest="other"), "client_type_digest_mismatch"),
        (dict(env_digest="cut"), "env_digest_mismatch"),
        (dict(live_dependencies=(B,)), "missing_live_dependency"),
        (dict(local_identities={}), "local_identity_mismatch"),
    ]:
        assert m3.verify_m3_artifact_binding(receipt | changes, **args)[:2] == (False, reason)
    for change, reason in [
        (dict(world_id="other"), "world_id_mismatch"), (dict(decl_name=B), "decl_name_mismatch"),
        (dict(decl_version="clean-v1"), "invalid_decl_version"),
        (dict(decl_version="deleted-v0"), "invalid_decl_version"),
    ]:
        changed = args | dict(required_artifacts={A: replace(art, **change)})
        assert m3.verify_m3_artifact_binding(receipt, **changed)[:2] == (False, reason)


def test_disabled_environment_mismatch_never_executes(monkeypatch):
    monkeypatch.setattr(m3, "_run", lambda *a: pytest.fail("launched Lean on stale environment"))
    result = m3.verify_m3_disabled_control(
        HEADER, _prelude((A,)), client_target="True", disabled_proof_body="exact viaRepair",
        family_orig_names=ORIGINALS, expected_live_env_digest=m3.m3_env_digest(HEADER, ""),
        edited_span=(1, 1, 8, 17),
        expected_site_tokens=("viaRepair",))
    assert not result["ok"] and result["reason"] == "env_digest_mismatch"


def test_disabled_requires_edited_site_and_never_reassigns_opening_by_position():
    args = dict(client_target="True", disabled_proof_body="skip", family_orig_names=ORIGINALS,
                expected_live_env_digest=m3.m3_env_digest(HEADER, ""))
    with pytest.raises(TypeError, match="edited_span"):
        m3.verify_m3_disabled_control(HEADER, "", **args, expected_site_tokens=("skip",))
    with pytest.raises(TypeError, match="expected_site_tokens"):
        m3.verify_m3_disabled_control(HEADER, "", **args, edited_span=(1, 1, 2, 6))
    receipt = dict(ok=False, timed_out=False, reason="lean_rejected", target_verified=True,
                   exit_code=1, diagnostic="<stdin>:6:30: error: unsolved goals\n⊢ True",
                   proof_start_line=7, by_column=30)
    assert not m3._attributed(receipt, "skip", (1, 1, 2, 6), ("skip",))
    assert not m3._attributed(receipt, "skip", None, ("skip",))
    assert not m3._attributed(receipt, "skip", (1, 1, 2, 6), ("viaRepair",))
    assert not m3._attributed(receipt | {"by_column": 29}, "skip", (1, 1, 2, 6), ("skip",))
    mismatch = receipt | {"diagnostic": "<stdin>:7:2: error: type mismatch\n  f viaRepair\nhas type"}
    assert not m3._attributed(mismatch, "exact f viaRepair", (1, 1, 2, 19), ("viaRepair",))


def _check_true_stub(monkeypatch, name, *, composed, native, report=""):
    if composed:
        prop = f"{name} (core dumped) = dumped"
        target = "∀ (f g : Nat → Nat) (x : Nat), f (g x) = x → f (g x) = x"
        intro = f"intro {name} core dumped hx"
        arguments = f"{name} core dumped hx"
    else:
        prop = f"0 < {name}"
        target = f"∀ {name} : Nat, {prop} → {prop}"
        intro = f"intro {name} hx"
        arguments = f"{name} {name} (Nat.le_refl _) hx"
    client = m3.M3Client(
        "client_1", target, "synthetic", "", (arguments,), "exact viaRepair", intro)
    _, controls = client._scripts((A,))
    kind, body, span, tokens = controls[1]
    assert (kind, span, tokens) == ("stub", (3, 3, 2, 17), ("viaRepair",))
    assert body == intro + "\nhave viaRepair := True.intro\nexact viaRepair"
    mismatch = ("type mismatch\n  viaRepair\nhas type\n  True : Prop\n"
                f"but is expected to have type\n  {prop} : Prop\n")
    run = m3._run

    def process(source, timeout, root):
        if native:
            result = run(source, timeout, root)
            return replace(result, stdout=result.stdout + report)
        nonce = re.search(r'#bprrM3Nonce "([^"]+)"', source)[1]
        line = source.splitlines().index('  exact viaRepair"') + 1
        absent = m3._ABSENT + json.dumps(dict(nonce=nonce, absent_verified=ORIGINALS))
        target = m3._TARGET + json.dumps(dict(nonce=nonce, target_repr=client.target, target_context=[]))
        stderr = f"{absent}\n{target}\n"
        return kernel._Result(1, f"<stdin>:{line}:2: error: {mismatch}{report}", stderr, False)

    if not native or report:
        monkeypatch.setattr(m3, "_run", process)
    result = m3.verify_m3_disabled_control(
        HEADER, "", client_target=client.target, disabled_proof_body=body, edited_span=span,
        expected_site_tokens=tokens, family_orig_names=ORIGINALS,
        expected_live_env_digest=m3.m3_env_digest(HEADER, ""))
    assert result["receipt"]["target_verified"] and m3.l5_quarantine_verified(result, ORIGINALS)
    assert result["diagnostic"].endswith(mismatch + report) and not result["timed_out"]
    assert result["ok"] is (not report) and result["infra_error"] is bool(report)
    assert result["reason"] == ("lean_infra_error" if report else "lean_rejected")


@pytest.mark.parametrize("name", ["x", "sigterm", *_OUTER_NAMES])
@pytest.mark.parametrize("native", [False, True], ids=["synthetic", "native"])
@pytest.mark.parametrize("report", ["", "  SIGTERM\n"], ids=["clean", "signal"])
def test_disabled_true_stub_with_runtime_name(monkeypatch, name, native, report):
    _check_true_stub(monkeypatch, name, composed=False, native=native, report=report)


@pytest.mark.parametrize("outer", _OUTER_NAMES)
@pytest.mark.parametrize("native", [False, True], ids=["synthetic", "native"])
def test_disabled_true_stub_with_composed_equality(monkeypatch, outer, native):
    _check_true_stub(monkeypatch, outer, composed=True, native=native)


@pytest.mark.parametrize("error, passed", [
    ("<stdin>:7:8: error: unknown identifier 'viaRepair'", True),
    ("<stdin>:7:8: error: unknown identifier 'unrelated'", False),
    ("<stdin>:7:8: error: unknown constant 'viaRepair'", False),
    ("<stdin>:7:2: error: failed to synthesize\n  Example", False),
    ("<stdin>:7:8: error: failed to synthesize\n  Example", False),
    ("<stdin>:7:8: error: application type mismatch\n  viaRepair", False),
    ("<stdin>:7:8: error: unsolved goals\n⊢ True", True),
    ("<stdin>:7:8: error: unsolved goals\n⊢ core (core dumped) = dumped", True),
    ("<stdin>:7:8: error: unsolved goals\n⊢ True\n  sigterm", False),
    ("<stdin>:7:2: error: unsolved goals\n⊢ True", False),
    ("<stdin>:7:2: error: type mismatch\n  viaRepair", False),
    ("<stdin>:7:17: error: type mismatch\n  viaRepair", False),
    ("<stdin>:7:8: error: type mismatch\n  viaRepair\nfailed to synthesize", False),
    ("<stdin>:7:2: error: unexpected token 'viaRepair'", False),
    ("<stdin>:7:2: error: expected command", False),
    ("<stdin>:7:2: error: unknown module 'Foo'", False),
    ("<stdin>:7:2: error: failed to synthesize\nout of memory", False),
    ("<stdin>:7:2: error: type mismatch\nmaximum number of heartbeats", False),
    ("<stdin>:7:2: error: type mismatch\nbwrap: failed", False),
    ("<stdin>:7:2: error: type mismatch\n<stdin>:8:2: error: unsolved goals", False),
    ("<stdin>:7:60: error: unknown identifier 'other'", False),
    ("<stdin>:6:2: error: type mismatch", False),
])
def test_strict_diagnostic_attribution(error, passed):
    receipt = dict(ok=False, timed_out=False, reason="lean_rejected", target_verified=True,
                   exit_code=1, diagnostic=error, proof_start_line=7)
    assert m3._attributed(receipt, "exact viaRepair", (1, 1, 8, 17), ("viaRepair",)) is passed
    for changed in (dict(exit_code=-9), dict(timed_out=True), dict(target_verified=False),
                    dict(ok=True), dict(reason="timeout")):
        assert not m3._attributed(receipt | changed, "exact viaRepair", (1, 1, 8, 17), ("viaRepair",))


@pytest.mark.parametrize("column, argument, passed", [
    (16, "viaRepair", True), (16, "other", False), (2, "viaRepair", False),
])
def test_application_mismatch_requires_named_argument_at_token(column, argument, passed):
    body = "have viaRepair := True.intro\nexact Eq.symm viaRepair"
    diagnostic = (f"<stdin>:8:{column}: error: application type mismatch\n  Eq.symm viaRepair\n"
                  f"argument\n  {argument}\nhas type\n  True")
    receipt = dict(ok=False, timed_out=False, reason="lean_rejected", target_verified=True,
                   exit_code=1, diagnostic=diagnostic, proof_start_line=7)
    assert m3._attributed(receipt, body, (2, 2, 2, 25), ("viaRepair",)) is passed


@pytest.mark.parametrize("expr", ["oom", "panic", "sandbox", "killed", "heartbeat"])
def test_located_type_mismatch_on_stderr_stays_lean_rejected(expr):
    stderr = (f"<stdin>:4:1: error: type mismatch\n  {expr}\nhas type\n  Nat : Type\n"
              "but is expected to have type\n  Bool : Type\n")
    res = m3.kernel._Result(1, "", stderr, False)
    rec = m3._decode(res, "nonce", (), ())
    assert rec["reason"] == "lean_rejected" and not rec["infra_error"] and not rec["timed_out"]


@pytest.mark.parametrize("name", ["y", "sigterm", "bad_alloc", "oom", "panic"])
def test_located_goal_identifiers_on_either_stream(name):
    body = f"intro x {name} h hx"
    assert m3._tactics(body) == body
    goal = (f"<stdin>:4:1: error: unsolved goals\nx {name} : Nat\nh : x ≤ {name}\n"
            f"hx : 0 < x\n⊢ 0 < {name}\n")
    for stdout, stderr in ((goal, ""), ("", goal)):
        rec = m3._decode(kernel._Result(1, stdout, stderr, False), "nonce", (), ())
        assert rec["reason"] == "lean_rejected" and not rec["timed_out"]
        assert not m3.lean_infra_error(rec)


@pytest.mark.parametrize("line", [
    "case sigterm", "|- 0 < bad_alloc", "has type", "but is expected to have type",
    "argument", "function expected at", "context:", "with", "where", "note:",
])
def test_located_continuation_preserves_indented_terms_until_unrelated_line(line):
    diagnostic = f"<stdin>:4:1: error: type mismatch\n{line}\n  bad_alloc\n"
    assert m3._diagnostic_evidence(diagnostic) == "lean_rejected"
    assert m3._diagnostic_evidence(diagnostic + "process exited\n  oom") == "lean_infra_error"


@pytest.mark.parametrize("padding", ["", "  "])
@pytest.mark.parametrize("stderr", [
    "LLVM ERROR: out of memory\n",
    "libc++abi: terminating due to uncaught exception of type std::bad_alloc: std::bad_alloc\n",
])
@pytest.mark.parametrize("stdout", [
    "<stdin>:4:1: error: unknown identifier 'step_bound'\n",
    "<stdin>:4:1: error: type mismatch\n",
    "<stdin>:4:1: error: (deterministic) timeout at 'whnf', maximum number of heartbeats (200000) has been reached\n",
])
def test_prefixed_runtime_stderr_takes_infra_precedence(stdout, stderr, padding):
    res = m3.kernel._Result(1, stdout, padding + stderr, False)
    rec = m3._decode(res, "nonce", (), ())
    assert rec["reason"] == "lean_infra_error" and rec["infra_error"] and not rec["timed_out"]


@pytest.mark.parametrize("report", [
    "  LLVM ERROR: out of memory",
    "  libc++abi: terminating due to std::bad_alloc",
    "  bwrap: execvp failed",
    "  INTERNAL PANIC at Lean.Meta",
    "  Killed",
])
@pytest.mark.parametrize("stdout", [
    "<stdin>:4:1: error: unknown identifier 'step_bound'\n",
    "<stdin>:4:1: error: (deterministic) timeout at 'whnf', maximum number of heartbeats (200000) has been reached\n",
])
def test_indented_runtime_failure_after_blank_line_or_stderr_error_wins(stdout, report):
    stderr = f"<stdin>:4:1: error: unknown identifier 'x'\n\n{report}\n"
    res = m3.kernel._Result(1, stdout, stderr, False)
    rec = m3._decode(res, "nonce", (), ())
    assert rec["reason"] == "lean_infra_error" and rec["infra_error"] and not rec["timed_out"]


def test_attributed_rejects_indented_unambiguous_runtime_crash():
    diagnostic = ("<stdin>:7:8: error: unknown identifier 'viaRepair'\n"
                  "  libc++abi: terminating due to std::bad_alloc")
    receipt = dict(ok=False, timed_out=False, reason="lean_rejected", target_verified=True,
                   exit_code=1, diagnostic=diagnostic, proof_start_line=7)
    assert m3.lean_infra_error(receipt) is True
    assert m3._attributed(receipt, "exact viaRepair", (1, 1, 8, 17), ("viaRepair",)) is False


_LOC = "<stdin>:4:1: error: "
_SITE = "<stdin>:7:8: error: unknown identifier 'viaRepair'"
_HEARTBEAT = _LOC + "(deterministic) timeout at 'whnf', maximum number of heartbeats (200000) has been reached"
_REPORTS = (
    "fatal error: failed to allocate memory", "SIGSEGV", "Killed",
    "LLVM ERROR: out of memory", "libc++abi: terminating due to std::bad_alloc",
)
_SEPARATORS = ("\n", "\n  ", "\n\n  ")


def _assert_l3_replay(reason, stdout="", stderr=""):
    receipt = m3._decode(kernel._Result(1, stdout, stderr, False), "synthetic", (), ())
    _assert_l3_receipt(reason, receipt)


def _assert_l3_receipt(reason, receipt):
    assert receipt["ok"] is False and receipt["reason"] == reason
    assert receipt["infra_error"] is (reason == "lean_infra_error")
    assert receipt["timed_out"] is (reason == "timeout")
    gate = dict(ok=False, reason="repair_rejected", operations=[dict(layer="L3", receipt=receipt)])
    status = runner._verify_and_install(gate, None, None, (), {}, {}, {})
    row = _rejected(timed_out=status is True, layer="L3", infra_error=status is None)
    if status is None:
        row.update(status=AttemptStatus.ATTEMPTED, violations=["lean_infra_error"])
    context = dict(query_specs=PRIMARY_SPECS)
    host = runner._classify(row, context=context, enumerated=False)
    wire = json.loads(json.dumps(settlement.project_public_action_row(host)))
    replay = settlement.classify_public_action_row(wire, **context)
    rule = settlement.ReceiptRuleClass
    expected = {
        "lean_rejected": (rule.RULE_7_VALID_PAID_MATH_REJECTION_COMPLETED, 0.0),
        "lean_infra_error": (rule.RULE_10_RESIDUAL_FAIL_CLOSED_HALT, None),
        "timeout": (rule.RULE_5_MEASURED_TIMEOUT_COMPLETED, 0.0),
    }[reason]
    for result in (host, replay):
        assert (result["rule_class"], result["scored_utility"]) == expected


class TestPass7Diagnostics:
    @pytest.mark.parametrize("stream", ["stdout", "stderr"])
    @pytest.mark.parametrize("x,y,multiple", [
        *(("x", y, multiple) for y in ("y", "sigterm", "bad_alloc") for multiple in (False, True)),
        ("bus", "error", False), ("core", "dumped", False),
    ])
    def test_unsolved_goals(self, stream, x, y, multiple):
        proof = f"intro {x} {y} h hx" + ("\nby_cases h0 : x = 0" if multiple else "")
        assert m3._tactics(proof) == proof
        context = f"{x} {y} : Nat\nh : {x} ≤ {y}\nhx : 0 < {x}"
        target = f"⊢ 0 < {y}"
        goals = [f"{context}\n{target}"]
        if multiple:
            goals = [f"case {name}\n{context}\nh0 : {condition}\n{target}"
                     for name, condition in (("pos", "x = 0"), ("neg", "¬x = 0"))]
        message = _LOC + "unsolved goals\n" + "\n\n".join(goals) + "\n"
        _assert_l3_replay("lean_rejected", **{stream: message})

    @pytest.mark.parametrize("stream", ["stdout", "stderr"])
    @pytest.mark.parametrize("report", _REPORTS)
    @pytest.mark.parametrize("separator", _SEPARATORS)
    def test_process_after_identifier(self, stream, report, separator):
        _assert_l3_replay("lean_infra_error", **{stream: _SITE + separator + report})

    @pytest.mark.parametrize("suffix", ["", *(s + r for s in _SEPARATORS for r in _REPORTS)])
    def test_edited_site_attribution(self, suffix):
        receipt = dict(ok=False, timed_out=False, reason="lean_rejected", target_verified=True,
                       exit_code=1, diagnostic=_SITE + suffix, proof_start_line=7)
        assert m3._attributed(receipt, "exact viaRepair", (1, 1, 8, 17), ("viaRepair",)) is (not suffix)

    @pytest.mark.parametrize("stream", ["stdout", "stderr"])
    @pytest.mark.parametrize("name", ["bad_alloc", "killed", "panic", "oom"])
    def test_printed_term(self, stream, name):
        message = _LOC + f"type mismatch\n  {name}\nhas type\n  Nat\nbut is expected to have type\n  Bool"
        _assert_l3_replay("lean_rejected", **{stream: message})

    @pytest.mark.parametrize("stream", ["stdout", "stderr"])
    def test_heartbeat(self, stream):
        _assert_l3_replay("timeout", **{stream: _HEARTBEAT})

    def test_independent_stderr_precedence(self):
        _assert_l3_replay("lean_infra_error", _HEARTBEAT, "  LLVM ERROR: out of memory")


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
class TestMultiTacticDiagnostics:
    def test_composed_application_mismatch(self, stream):
        _assert_l3_replay("lean_rejected", **{stream: _LOC + _ABORTED_MISMATCH})

    @pytest.mark.parametrize("outer", _OUTER_NAMES)
    def test_final_composed_equality(self, stream, outer):
        message = _LOC + _DUMPED_MISMATCH + f"  {outer} (core dumped) = dumped : Prop\n"
        _assert_l3_replay("lean_rejected", **{stream: message})

    @pytest.mark.parametrize("fn,var", _NESTED_APPLICATIONS)
    def test_nested_application(self, stream, fn, var):
        term = f"{fn} ({fn} {var})"
        mismatch = (f"type mismatch\n  {term}\nhas type\n  Nat : Type\n"
                    f"but is expected to have type\n  0 < {var} : Prop\n")
        goal = f"unsolved goals\n{fn} : Nat → Nat\n{var} : Nat\n⊢ {term} = {var}\n"
        for diagnostic in (mismatch, goal):
            _assert_l3_replay("lean_rejected", **{stream: _LOC + diagnostic})

    def test_wrapped_core_application_needs_following_clause(self, stream):
        term = _LOC + "type mismatch\n  core\n  (core dumped)"
        mismatch = term + "\nhas type\n  Nat\nbut is expected to have type\n  Bool"
        _assert_l3_replay("lean_rejected", **{stream: mismatch})
        _assert_l3_replay("lean_infra_error", **{stream: term})
        _assert_l3_replay("lean_infra_error", **{stream: mismatch + "\n  (core dumped)"})

    @pytest.mark.parametrize("diagnostic", [
        "unsolved goals\nx : Nat\n⊢ x = 0",
        "type mismatch\n  x\nhas type\n  Nat\nbut is expected to have type\n  Bool",
    ], ids=["goals", "mismatch"])
    @pytest.mark.parametrize("report", [
        "out of memory", "out of stack", "stack overflow", "PANIC at Lean.Meta",
        "SIGSEGV", "Killed", "fatal error: failed to allocate memory",
    ])
    def test_indented_crash_without_blank_line(self, stream, diagnostic, report):
        _assert_l3_replay("lean_infra_error", **{stream: f"{_LOC}{diagnostic}\n  {report}"})

    @pytest.mark.parametrize("diagnostic", [
        "unsolved goals\nx✝¹ bad_alloc : Nat\n⊢ 0 < bad_alloc",
        "unsolved goals\n«local name» bad_alloc : Nat\n⊢ 0 < bad_alloc",
        "tactic 'assumption' failed\nx : Nat\n⊢ x = 0\n\nbus error : Nat\n⊢ bus = error",
    ], ids=["shadowed", "quoted", "multiple-goals"])
    def test_goal_binders(self, stream, diagnostic):
        _assert_l3_replay("lean_rejected", **{stream: _LOC + diagnostic})

    @pytest.mark.parametrize("term,suffix,reason", [
        ("sigterm", "", "lean_rejected"), ("SIGTERM", "", "lean_rejected"),
        ("x", "\n  SIGTERM", "lean_infra_error"),
    ])
    def test_signal_case_in_type_mismatch(self, stream, term, suffix, reason):
        diagnostic = _LOC + f"type mismatch\n  {term}\nhas type\n  Nat\nbut is expected to have type\n  Bool"
        _assert_l3_replay(reason, **{stream: diagnostic + suffix})

    @pytest.mark.parametrize("header", [
        "unknown identifier 'viaRepair'", "unknown constant 'foo'", "unknown tactic",
        "unexpected token 'end'", "expected command", "simp made no progress",
    ])
    def test_signal_after_single_line_error(self, stream, header):
        _assert_l3_replay("lean_infra_error", **{stream: f"{_LOC}{header}\n  sigterm"})

    @pytest.mark.parametrize("label", ["Initial goal:", "Remaining goals:"])
    def test_indented_goal_block(self, stream, label):
        diagnostic = (_LOC + f"aesop: failed\n{label}\n  case pos\n  x!₁ bad_alloc : Nat\n  ⊢ False\n\n"
                      "  case neg\n  bus error : Nat\n  ⊢ bus = error")
        _assert_l3_replay("lean_rejected", **{stream: diagnostic})
        _assert_l3_replay("lean_infra_error", **{stream: diagnostic + "\n  Bus error"})

    @pytest.mark.parametrize("continuation,reason", [
        ("    x\nterm has type\n  Nat", "lean_rejected"),
        ("argument has type\n  Nat", "lean_rejected"),
        ("but function has type\n  Nat → Nat", "lean_rejected"),
        ("case pos\n⊢ False", "lean_rejected"),
        ("\nhas type\n  Nat", "lean_infra_error"),
        (_LOC + "type mismatch\nhas type\n  Nat", "lean_infra_error"),
        ("  SIGBUS\nhas type\n  Nat", "lean_infra_error"),
        ("has type LLVM ERROR: invalid\n  Nat", "lean_infra_error"),
        ("has type SIGBUS\n  Nat", "lean_infra_error"),
        ("note: diagnostics were suppressed", "lean_infra_error"),
        ("Hint: try another tactic", "lean_infra_error"),
        ("context:", "lean_infra_error"),
        ("unrelated\nhas type\n  Nat", "lean_infra_error"),
    ])
    def test_signal_needs_following_clause_in_same_error(self, stream, continuation, reason):
        message = _LOC + "(kernel) declaration type mismatch\n  SIGTERM\n" + continuation
        _assert_l3_replay(reason, **{stream: message})


_CORE_DUMP_REPORTS = (
    "Aborted (core dumped)", "Bus error (core dumped)", "Segmentation fault (core dumped)",
    "SIGSEGV (core dumped)", "Quit (core dumped)", "(core dumped)",
)
_FINAL_TYPE_REPORTS = (
    *_CORE_DUMP_REPORTS, "PANIC at Lean.Meta", "corrupted size vs. prev_size",
    "OOM: cannot allocate memory",
)
_CRASH_REPORTS = (
    "what():  std::bad_alloc", "lean: fatal error: failed to allocate memory",
    "stderr: stack overflow", "error: bwrap: execvp failed", "SIGBUS", "SIGTERM", "SIGSEGV",
    "Killed", "GNU MP: Cannot allocate memory (size=4096)",
    "terminate called after throwing an instance of 'std::bad_alloc'", *_CORE_DUMP_REPORTS,
    "Segmentation fault", "LLVM ERROR: out of memory",
    "libc++abi: terminating due to std::bad_alloc", "PANIC at Lean.Meta", "out of memory", "out of stack",
    "realloc(): invalid pointer", "malloc_consolidate(): invalid chunk size", "corrupted size vs. prev_size",
    "Interrupted", "sandbox failure", "Aborted\nnote: diagnostics were suppressed",
    "stack overflow", "memory exhausted", "Aborted", "Bus error", "SIGKILL: 9",
)
_ATTRIBUTABLE_ERRORS = (
    pytest.param(_SITE, id="identifier"),
    pytest.param("<stdin>:7:8: error: unsolved goals\n⊢ True", id="goals"),
    pytest.param("<stdin>:7:8: error: type mismatch\n  viaRepair\nhas type\n  True\n"
                 "but is expected to have type\n  False", id="mismatch"),
    pytest.param("<stdin>:7:8: error: application type mismatch\n  f viaRepair\nargument\n"
                 "  viaRepair\nhas type\n  True\nbut is expected to have type\n  False",
                 id="application"),
)


_APPLICATION_GOALS = (
    *(pytest.param(_composed_goal(outer), id=outer) for outer in (*_OUTER_NAMES, "Quit")),
    pytest.param("unsolved goals\nPANIC : Nat → Nat\nat : Nat\n⊢ PANIC at = at", id="panic"),
    pytest.param("unsolved goals\ncorrupted : Nat → Nat → Nat\ntop size : Nat\n⊢ corrupted top size = size",
                 id="corrupted"),
)


class TestFinalExpression:
    @pytest.mark.parametrize("fragment", [
        "OOM: cannot allocate memory", "unexpected token 'end'", "failed to synthesize", "expected command",
    ])
    def test_report_in_place_of_stub_expected_type(self, fragment):
        diagnostic = ("<stdin>:7:2: error: type mismatch\n  viaRepair\nhas type\n  True : Prop\n"
                      f"but is expected to have type\n  {fragment}\n")
        receipt = dict(ok=False, timed_out=False, reason="lean_rejected", target_verified=True,
                       exit_code=1, diagnostic=diagnostic, proof_start_line=7)
        assert not m3._attributed(receipt, "exact viaRepair", (1, 1, 2, 17), ("viaRepair",))
        if fragment.startswith("OOM:"):
            assert m3.lean_infra_error(receipt)

    def test_oom_as_a_local_in_the_expected_type(self):
        msg = _LOC + _DUMPED_MISMATCH + "  oom (core dumped) = dumped : Prop"
        _assert_l3_replay("lean_rejected", stdout=msg)
        _assert_l3_replay("lean_rejected", stderr=msg)

    @pytest.mark.parametrize("clause", [
        "but is expected to have type", "term has type", "argument has type", "but function has type",
        "is not definitionally equal to target", "is not definitionally equal to the right-hand side",
    ])
    def test_terminal_clause(self, clause):
        prefix = _LOC + f"type mismatch\n  dumped\n{clause}\n"
        _assert_l3_replay("lean_rejected", prefix + "  aborted (core dumped) = dumped")
        _assert_l3_replay("lean_infra_error", prefix + "  Aborted (core dumped)")

    @pytest.mark.parametrize("expr", [
        "aborted (core dumped) : Prop", "killed (core dumped)\n    = dumped : Prop",
        "SIGTERM\n    : Prop", "dumped =\n    aborted (core dumped) : Prop",
    ])
    def test_typed_or_wrapped_expression_ends_before_crash(self, expr):
        diagnostic = _LOC + _DUMPED_MISMATCH + "  " + expr
        _assert_l3_replay("lean_rejected", diagnostic)
        _assert_l3_replay("lean_infra_error", diagnostic + "\n    SIGTERM")

    @pytest.mark.parametrize("suffix", [
        "  aborted (core dumped)\n  = dumped", "  SIGTERM\n    :Prop",
        "  SIGTERM\n    = LLVM ERROR: failed", "  Bool\n  Aborted (core dumped)",
        "  0 < f : Prop\n  SIGTERM", "  f\n    = dumped\n  Aborted (core dumped)",
    ])
    def test_invalid_or_completed_expression(self, suffix):
        _assert_l3_replay("lean_infra_error", _LOC + _DUMPED_MISMATCH + suffix)

    @pytest.mark.parametrize("boundary", ["", "note: extra information", "⊢ True", _LOC + "type mismatch"])
    def test_pending_type_does_not_cross_boundary(self, boundary):
        message = _LOC + _DUMPED_MISMATCH + boundary + "\n  aborted (core dumped) = dumped : Prop"
        _assert_l3_replay("lean_infra_error", message)

    def test_standalone_reports_are_not_typed_expressions(self):
        for report in (*_CRASH_REPORTS, "Killed: 9", "PANIC: Lean.Meta"):
            assert not m3._TYPED_OR_REL_EXPR.search(report), report

    @pytest.mark.parametrize("message", ["unsolved goals\n⊢ True", "type mismatch\n  viaRepair"])
    @pytest.mark.parametrize("extra", ["unexpected token", "failed to synthesize", "heartbeat"])
    def test_indentation_alone_does_not_hide_unrelated_text(self, message, extra):
        diagnostic = f"<stdin>:7:8: error: {message}\n  {extra}"
        receipt = dict(ok=False, timed_out=False, reason="lean_rejected", target_verified=True,
                       exit_code=1, diagnostic=diagnostic, proof_start_line=7)
        assert not m3._attributed(receipt, "exact viaRepair", (1, 1, 8, 17), ("viaRepair",))

    @pytest.mark.parametrize("extra", [
        "\n<stdin>:9:1: warning: unused tactic", "\n  unexpected token", "\n  failed to synthesize",
        "\n  heartbeat", "\nnote: heartbeat", " BPRR_invalid", " : warning: extra", " : fatal: extra",
    ])
    def test_attribution_still_checks_prose_and_raw_markers(self, extra):
        header = "<stdin>:7:2: error: type mismatch"
        diagnostic = (header + "\n  viaRepair\nhas type\n  True : Prop\n"
                      "but is expected to have type\n  killed (core dumped) = dumped : Prop")
        assert m3._scan_stream(diagnostic) == (
            "lean_rejected", [header, "has type", "but is expected to have type"])
        receipt = dict(ok=False, timed_out=False, reason="lean_rejected", target_verified=True,
                       exit_code=1, diagnostic=diagnostic, proof_start_line=7)
        args = "exact viaRepair", (1, 1, 2, 17), ("viaRepair",)
        assert m3._attributed(receipt, *args)
        assert not m3._attributed(receipt | {"diagnostic": diagnostic + extra}, *args)


class TestProcessReports:
    @pytest.mark.parametrize("diagnostic", _APPLICATION_GOALS)
    def test_application_goal(self, diagnostic):
        _assert_l3_replay("lean_rejected", stdout=_LOC + diagnostic)
        _assert_l3_replay("lean_rejected", stderr=_LOC + diagnostic)

    @pytest.mark.parametrize("diagnostic", [
        pytest.param("unsolved goals\nx : Nat\n⊢ 0 < x", id="plain"), *_APPLICATION_GOALS,
    ])
    @pytest.mark.parametrize("report", _CORE_DUMP_REPORTS)
    def test_core_dump_after_goal(self, diagnostic, report):
        goal = _LOC + diagnostic + "\n"
        for padding in ("", "  "):
            mixed = goal + padding + report
            _assert_l3_replay("lean_infra_error", stdout=mixed)
            _assert_l3_replay("lean_infra_error", stderr=mixed)
        _assert_l3_replay("lean_infra_error", stdout=goal, stderr=report)

    @pytest.mark.parametrize("report", _FINAL_TYPE_REPORTS)
    def test_crash_instead_of_or_after_expected_type(self, report):
        prefix = _LOC + _DUMPED_MISMATCH
        mismatch = prefix + "  f (core dumped) = dumped : Prop\n"
        indented = f"  {report}\n"
        _assert_l3_replay("lean_infra_error", prefix + indented)
        _assert_l3_replay("lean_infra_error", mismatch + indented)
        _assert_l3_replay("lean_infra_error", mismatch, report)

    @pytest.mark.parametrize("report", _FINAL_TYPE_REPORTS)
    def test_crash_after_disabled_true_stub(self, monkeypatch, report):
        _check_true_stub(monkeypatch, "f", composed=True, native=False, report=f"  {report}\n")

    @pytest.mark.parametrize("report", ["", *_FINAL_TYPE_REPORTS])
    def test_disabled_control_with_composed_expected_type(self, report):
        mismatch = ("<stdin>:7:2: error: type mismatch\n  viaRepair\nhas type\n  True : Prop\n"
                    "but is expected to have type\n  0 < aborted (core dumped) : Prop")
        diagnostic = mismatch + ("\n  " + report if report else "")
        receipt = dict(ok=False, timed_out=False, reason="lean_rejected", target_verified=True,
                       exit_code=1, diagnostic=diagnostic, proof_start_line=7)
        assert bool(m3._UNRELATED.search(diagnostic)) is bool(report)
        assert m3.lean_infra_error(receipt) is bool(report)
        assert m3._attributed(receipt, "exact viaRepair", (1, 1, 2, 17), ("viaRepair",)) is (not report)

    @pytest.mark.parametrize("report", [
        "AddressSanitizer:", "UndefinedBehaviorSanitizer:", "malloc():", "free():", "munmap_chunk():",
        "calloc():", "realloc():", "malloc_consolidate():", "std::bad_alloc", "what():  std::bad_alloc",
        "stderr: stack overflow", "error: SIGPIPE", "PANIC: Lean", "fatal error:", "BPRR_M3_TARGET_JSON:",
    ])
    def test_embedded_crash_overrides_expression_and_binder(self, report):
        term = f"type mismatch\n  x {report}\nhas type\n  Nat"
        goal = f"unsolved goals\nx {report} : Nat\n⊢ True"
        for diagnostic in (term, goal):
            _assert_l3_replay("lean_infra_error", _LOC + diagnostic)

    @pytest.mark.parametrize("term", [*_CORE_DUMP_REPORTS, "corrupted double-linked list"])
    def test_expression_with_punctuation_is_not_a_binder(self, term):
        _assert_l3_replay("lean_rejected", _LOC + f"type mismatch\n  x {term}\nhas type\n  Nat")
        _assert_l3_replay("lean_infra_error", _LOC + f"unsolved goals\nx {term} : Nat\n⊢ True")

    @pytest.mark.parametrize("term", [
        "SIGKILL", "SIGSEGV", "SIGABRT", "SIGTERM", "SIGBUS", "SIGFPE", "SIGILL", "SIGSYS",
        "SIGXCPU", "SIGXFSZ", "SIGTRAP", "SIGINT", "SIGPIPE", "PANIC", "Killed", "Aborted",
        "Bus error", "core dumped", "Interrupted", "sandbox failure", "stack overflow",
        "memory exhausted", "cannot allocate memory", "floating point exception", "illegal instruction",
        "cpu time limit exceeded", "file size limit exceeded", "stack smashing detected",
        "pure virtual method called", "double free or corruption",
        "corrupted size vs. prev_size", "corrupted top size", "PANIC in Lean",
    ])
    def test_ambiguous_report_only_as_interior_term(self, term):
        message = _LOC + f"type mismatch\n  {term}"
        _assert_l3_replay("lean_rejected", message + "\nhas type\n  Nat")
        _assert_l3_replay("lean_rejected", _LOC + f"unsolved goals\nx {term} : Nat\n⊢ True")
        _assert_l3_replay("lean_infra_error", message)

    @pytest.mark.parametrize("diagnostic", _ATTRIBUTABLE_ERRORS)
    @pytest.mark.parametrize("report", _CRASH_REPORTS)
    def test_crash_overrides_completed_error(self, diagnostic, report):
        for separator in _SEPARATORS:
            mixed = diagnostic + separator + report
            _assert_l3_replay("lean_infra_error", stdout=mixed)
            _assert_l3_replay("lean_infra_error", stderr=mixed)

    @pytest.mark.parametrize("report", _CRASH_REPORTS)
    def test_crash_on_stderr_overrides_heartbeat(self, report):
        for padding in ("", "  "):
            _assert_l3_replay("lean_infra_error", _HEARTBEAT, padding + report)

    @pytest.mark.parametrize("diagnostic", _ATTRIBUTABLE_ERRORS)
    @pytest.mark.parametrize("report", ["", *_CRASH_REPORTS])
    def test_disabled_control_requires_clean_diagnostic(self, monkeypatch, diagnostic, report):
        # Even metadata claiming an authenticated rejection must not mask a crash.
        digest = m3.m3_env_digest(HEADER, "")
        receipt = dict(ok=False, timed_out=False, reason="lean_rejected", target_verified=True,
                       env_digest=digest, absent_verified=ORIGINALS, exit_code=1, proof_start_line=7,
                       diagnostic=diagnostic + ("\n  " + report if report else ""))
        body, span, tokens = "exact viaRepair", (1, 1, 8, 17), ("viaRepair",)
        assert m3.lean_infra_error(receipt) is bool(report)
        assert m3._attributed(receipt, body, span, tokens) is (not report)
        monkeypatch.setattr(m3, "verify_m3_positive_multi", lambda *a, **kw: (False, None, receipt))
        result = m3.verify_m3_disabled_control(
            HEADER, "", client_target="True", disabled_proof_body=body, edited_span=span,
            expected_site_tokens=tokens, expected_live_env_digest=digest, family_orig_names=ORIGINALS)
        assert result["ok"] is (not report) and result["infra_error"] is bool(report)

    @pytest.mark.parametrize("exception,reason", [
        ("deterministic timeout", "timeout"),
        ("excessive memory consumption detected", "lean_infra_error"),
        ("interrupted", "lean_infra_error"),
        ("deep recursion detected", "lean_rejected"),
    ])
    def test_kernel_exception(self, exception, reason):
        error = f"<stdin>:4:0: error: (kernel) {exception}"
        _assert_l3_replay(reason, stdout=error)
        _assert_l3_replay(reason, stderr=error)


class TestAuthenticatedDiagnostics:
    @pytest.mark.parametrize("stdout", ["", _SITE, _HEARTBEAT])
    def test_exit_zero_malformed_v2_boundary(self, monkeypatch, stdout):
        monkeypatch.setattr(m3.secrets, "token_hex", lambda _: "n")
        stderr = 'BPRR_TARGET_JSON: {"nonce":"n"}LLVM ERROR: out of memory'
        monkeypatch.setattr(kernel, "_run", lambda *_: kernel._Result(0, stdout, stderr, False))
        receipt = m3._private_v2_replay("#bprrBegin\n#bprrCheckBoundary A B C\n", 1.)
        assert receipt["exit_code"] == 0 and receipt["boundary_is_prop"] is None
        assert receipt["diagnostic"] == (stdout + "\n" if stdout else "") + stderr
        _assert_l3_receipt("lean_infra_error", receipt)

    @pytest.mark.parametrize("stdout", [_SITE, _HEARTBEAT])
    @pytest.mark.parametrize("stderr", [
        'BPRR_M3_TARGET_JSON: {"nonce":"wrong"}', 'BPRR_M3_TARGET_JSON: {"nonce":"n"',
    ], ids=["wrong-nonce", "truncated"])
    def test_unauthenticated_target_overrides_lean_error(self, stdout, stderr):
        receipt = m3._decode(kernel._Result(1, stdout, stderr, False), "n", (), ())
        assert receipt["target_verified"] is False
        assert receipt["diagnostic"] == stdout + "\n" + stderr
        _assert_l3_receipt("lean_infra_error", receipt)

    def test_absence_preserves_full_separate_streams(self, monkeypatch):
        monkeypatch.setattr(m3.secrets, "token_hex", lambda _: "n")
        stdout = "x" * 4000
        stderr = 'BPRR_M3_ABSENT_JSON: {"nonce":"n"}LLVM ERROR: out of memory'
        monkeypatch.setattr(m3, "_run", lambda *_: kernel._Result(0, stdout, stderr, False))
        q = m3.verify_cut_original_absence(HEADER, "", ORIGINALS)
        assert not q.verified and q.diagnostic == stdout + "\n" + stderr
        assert m3.lean_infra_error({"diagnostic": q.diagnostic}) is True

    @pytest.mark.parametrize("stdout", [_SITE, _HEARTBEAT])
    def test_mixed_protocol_and_crash(self, monkeypatch, stdout):
        monkeypatch.setattr(m3.secrets, "token_hex", lambda _: "n")
        stderr = 'BPRR_M3_TARGET_JSON: {"nonce":"n"}LLVM ERROR: out of memory'
        result = kernel._Result(1, stdout, stderr, False)
        decoded = m3._decode(result, "n", (), ())
        assert decoded["target_verified"] is False and stderr in decoded["diagnostic"]
        _assert_l3_receipt("lean_infra_error", decoded)
        for line in (stderr, stderr.replace("BPRR_M3_", "BPRR_")):
            monkeypatch.setattr(kernel, "_run", lambda *_: replace(result, stderr=line))
            private = m3._private_v2_replay("#bprrBegin\n", 1.)
            assert line in private["diagnostic"]
            _assert_l3_receipt("lean_infra_error", private)

    @pytest.mark.parametrize("prefix", [
        m3._TARGET, m3._ABSENT, m3._REPLAY,
        "BPRR_TARGET_JSON: ", "BPRR_BOUNDARY_JSON: ", "BPRR_REPLAY_JSON: ",
    ])
    def test_only_complete_matching_records_are_stripped(self, monkeypatch, prefix):
        monkeypatch.setattr(m3.secrets, "token_hex", lambda _: "n")
        valid = prefix + '{"nonce":"n","text":"out of memory"}\n'
        wrong = prefix + '{"nonce":"other"}\r\n'
        corrupt = prefix + '{"nonce":"n"}LLVM ERROR: out of memory'
        mixed = wrong + valid + corrupt
        assert m3._strip_authenticated(mixed, (prefix,), "n") == wrong + corrupt

        def replay(stderr):
            result = kernel._Result(1, _SITE, stderr, False)
            if prefix.startswith("BPRR_M3_"):
                return m3._decode(result, "n", ORIGINALS, ())
            monkeypatch.setattr(kernel, "_run", lambda *_: result)
            return m3._private_v2_replay("#bprrBegin\n", 1.)

        clean = replay(valid)
        assert clean["diagnostic"] == _SITE
        _assert_l3_receipt("lean_rejected", clean)
        dirty = replay(mixed)
        assert dirty["diagnostic"] == _SITE + "\n" + wrong + corrupt
        _assert_l3_receipt("lean_infra_error", dirty)

    @pytest.mark.parametrize("stdout", ["", _SITE, _HEARTBEAT])
    def test_absence_and_invalid_success_keep_unauthenticated_lines(self, monkeypatch, stdout):
        monkeypatch.setattr(m3.secrets, "token_hex", lambda _: "n")
        valid = m3._ABSENT + '{"nonce":"n"}\n'
        wrong = m3._ABSENT + '{"nonce":"other"}\n'
        corrupt = m3._ABSENT + '{"nonce":"n"}LLVM ERROR: out of memory'
        result = kernel._Result(0, stdout, valid + wrong + corrupt, False)
        monkeypatch.setattr(m3, "_run", lambda *_: result)
        expected = (stdout + "\n" if stdout else "") + wrong + corrupt
        q = m3.verify_cut_original_absence(HEADER, "", ORIGINALS)
        assert not q.verified and q.diagnostic == expected
        ok, _, receipt = m3.verify_m3_positive_multi(HEADER, "True", "trivial")
        assert not ok and receipt["exit_code"] == 0 and receipt["diagnostic"] == expected
        _assert_l3_receipt("lean_infra_error", receipt)

    @pytest.mark.parametrize("stream", ["stdout", "stderr"])
    def test_aesop_remaining_goals_after_safe_rules(self, stream):
        message = (
            _LOC + "tactic 'aesop' failed, made no progress\n"
            "Initial goal:\n"
            "  bus error : ℕ\n"
            "  ⊢ 1 < error\n"
            "Remaining goals after safe rules:\n"
            "  bus error : ℕ\n"
            "  ⊢ 1 < error\n"
        )
        _assert_l3_replay("lean_rejected", **{stream: message})
        _assert_l3_replay("lean_infra_error", **{stream: message + "  what():  std::bad_alloc\n"})
