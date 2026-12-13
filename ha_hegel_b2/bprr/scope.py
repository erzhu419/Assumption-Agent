"""Kernel checks for three disjoint scopes. All generated inputs run in lean_box."""

from dataclasses import dataclass, replace
from enum import Enum
from hashlib import sha256
from pathlib import Path
import re
from textwrap import dedent, indent
from time import monotonic

from .. import lean_preflight, lean_verifier as lean


class DecisionKind(str, Enum):
    WHOLE_THEOREM_REFUTED = "WHOLE_THEOREM_REFUTED"
    PREMISE_VACUOUS = "PREMISE_VACUOUS"
    SUBGOAL_REFUTED = "SUBGOAL_REFUTED"
    NONE = "NONE"


_ACTION = {
    DecisionKind.WHOLE_THEOREM_REFUTED: "TERMINATE_THEOREM_REFUTED",
    DecisionKind.PREMISE_VACUOUS: "SIDECAR_FLAG_VACUOUS",
    DecisionKind.SUBGOAL_REFUTED: "PRUNE_SUBGOAL_CONTINUE_MAIN",
}
_CERTS = {
    "whole": ("bprr_whole_neg", DecisionKind.WHOLE_THEOREM_REFUTED),
    "vacuous": ("bprr_vacuous", DecisionKind.PREMISE_VACUOUS),
    "sub": ("bprr_sub_neg", DecisionKind.SUBGOAL_REFUTED),
    "probe": ("bprr_sub_probe", DecisionKind.SUBGOAL_REFUTED),
}
_STANDARD = frozenset({"propext", "Classical.choice", "Quot.sound"})
_HELPER = Path(__file__).with_name("lean") / "BprrScope.lean"
_IDENT = r"[^\W\d][\w'!?]*"
# Read just the constant name. Lean owns all binders, dependencies and levels.
_NAME = re.compile(rf"\b(?:theorem|def)\s+({_IDENT}(?:\.{_IDENT})*)(?=\s|[:([{{⦃]|\.{{)")
_CONTRADICTION = re.compile(r"\b(?:False\.elim|exfalso|contradiction|absurd|IsEmpty\.false)\b")
_WITNESS = re.compile(
    r"\s*={19}\nFound a counter-example!\n(.+?)\n\(\d+ shrinks\)\n-{19}\s*", re.S
)


@dataclass(frozen=True)
class CertificateResult:
    certified: bool = False
    kind: DecisionKind = DecisionKind.NONE
    action: str = "NONE"
    axioms: tuple[str, ...] = ()
    elapsed_sec: float = 0.
    reason: str = ""
    certificate_source: str = ""
    status: str = "invalid_input"
    witness: str | None = None
    checks: int = 0
    ledger: tuple[dict, ...] = ()
    context_unsupported: bool = False
    context_unsupported_reason: str = ""


def _validated(text):
    text = dedent(text).strip("\n")
    lean.validate_proof_body(text)
    if re.search(r"\b(?:BprrScope|bprrReplay|bprrCapture|bprrTarget|bprrIntros)\b", text):
        raise ValueError("reserved scope helper")
    return text


_QUOTED_SCAN = re.compile(r"'(?:\\.|[^'\\\n\r])'|\"(?:\\.|[^\"\\])*\"|«[^»]*»|[\"«]", re.S)


def _replay_fragment(text):
    # Replay adds indentation at two different depths. Reject quoted continuations
    # (handling char literals like '"' first and failing closed on unmatched quotes)
    # before dedent/indent can change their contents. Ignore nested Lean comments.
    code = lean.mask_proof_text(text, literals=False)
    for match in _QUOTED_SCAN.finditer(code):
        tok = match[0]
        if tok.startswith("'"):
            continue
        if tok in ('"', "«") or "\n" in tok or "\r" in tok:
            raise ValueError("multiline or unclosed quoted text cannot be reindented for replay")
    return _validated(text)


def _original(statement):
    masked = lean.mask_proof_text(statement)
    names = _NAME.findall(masked)
    placeholder = lean._PLACEHOLDER.search(masked)
    if len(names) != 1 or not placeholder:
        raise ValueError("expected one theorem or def with a trailing sorry proof")
    return names[0], placeholder.span("proof")


def _printed_axioms(output, cert):
    matches = re.findall(
        rf"^'(?:[\w.]+\.)?{cert}' (?:does not depend on any axioms|depends on axioms:\s*\[([^\]]*)\])$",
        output, re.M,
    )
    if len(matches) != 1:
        return None
    return tuple(sorted(a.strip() for a in matches[0].split(",") if a.strip()))


def _check(header, statement, name, mode, tactics, timeout):
    cert, kind = _CERTS[mode]
    probe = mode == "probe"
    source = ("import Plausible\n" if probe else "") + header + "\n\n" + _HELPER.read_text()
    source += "\n" + statement + "\n"
    if mode != "whole":
        source += "set_option maxHeartbeats 160000 in\n"
    source += f"theorem {cert} : bprrTarget% {name} {mode} := by\n"
    probe_line = source.count("\n") + 1
    source += indent(tactics, "  ") + "\n"
    if not probe:
        source += f"#print axioms {cert}\n#bprrCheck {name} {mode} {cert}\n"

    start = monotonic()
    # Only the input declaration carries a placeholder. The certificate itself
    # must pass both Lean's transitive axiom check and the #print audit.
    result = lean._run_lean(source, timeout, allow_sorry=True)
    seconds = monotonic() - start
    lean_preflight.ensure_verification(result)
    errors = result.errors
    witness = None
    axioms = () if probe else _printed_axioms(result.raw_output, cert)
    status = "failed"
    reason = (errors[0]["message"] if errors else result.raw_output)[:500]
    if result.timed_out:
        status = "timeout"
    elif any("BPRR unsupported_non_prop" in e["message"] or
             "type of theorem" in e["message"] and "not a proposition" in e["message"]
             for e in errors):
        status = "unsupported_non_prop"
    elif probe:
        # Only the fixed plausible tactic can supply a witness. Errors in a
        # prefix, success via admitGoal, and inconclusive probes never count.
        if len(errors) == 1 and (errors[0]["line"], errors[0]["col"]) == (probe_line, 2):
            message = errors[0]["message"]
            if message.startswith("Failed to create a `testable` instance"):
                status = "context_unsupported"
            elif (match := _WITNESS.fullmatch(message)) and (":=" in match[1] or "issue:" in match[1]):
                witness = match[1].strip()
                status, reason = "plausible_witness", "Plausible found a counterexample in context"
    elif result.proved and not errors and axioms is not None and set(axioms) <= _STANDARD:
        status, reason = "kernel_certified", "Lean accepted the exact target and axiom closure"
    elif (axioms is not None and set(axioms) - _STANDARD
          and all("BPRR unexpected axiom" in e["message"] for e in errors)):
        status, reason = "unexpected_axiom", "certificate depends on a nonstandard axiom"
    certified = status in {"kernel_certified", "plausible_witness"}
    receipt = dict(mode=mode, sha256=sha256(source.encode()).hexdigest(), status=status,
                   elapsed_sec=seconds, reason=reason)
    return CertificateResult(
        certified=certified, kind=kind if certified else DecisionKind.NONE,
        action=_ACTION[kind] if certified else "NONE", axioms=axioms or (),
        elapsed_sec=seconds, reason=reason, certificate_source=status if certified else "",
        status=status, witness=witness, checks=1, ledger=(receipt,),
        context_unsupported=status == "context_unsupported",
        context_unsupported_reason=reason if status == "context_unsupported" else "",
    )


def verify_whole_refutation(header, formal_statement, refutation_tactics, *, timeout=35):
    """Check ¬P using the original declaration's ConstantInfo.type at level zero."""
    try:
        body = _validated(refutation_tactics)
        name, _ = _original(formal_statement)
    except ValueError as exc:
        return CertificateResult(reason=str(exc))
    return _check(header, formal_statement, name, "whole", body, timeout)


def audit_premise_vacuity(header, formal_statement, *, verified_proof_body=None, timeout=25):
    """Universally close False over the original telescope, even for a data-valued def."""
    try:
        name, _ = _original(formal_statement)
    except ValueError as exc:
        return CertificateResult(reason=str(exc))
    attempts = ["simp_all", "contradiction", "omega", "norm_num at * <;> linarith", "aesop"]
    if verified_proof_body and _CONTRADICTION.search(verified_proof_body):
        try:
            attempts.append(_validated(verified_proof_body))
        except ValueError:
            pass  # An unusable optional replay cannot suppress the bounded audit.
    body = "bprrIntros\nsolve\n" + "\n".join("| " + indent(t, "  ")[2:] for t in attempts)
    return _check(header, formal_statement, name, "vacuous", body, timeout)


def _deduction(witness):
    # Only strict literals may come from a diagnostic. All alternatives run in
    # one bounded Lean proof of the negation of the entire captured telescope.
    values = re.findall(r"(?m)^\S+ := (-?[0-9]{1,20}|true|false)$", witness or "")
    choices = [", ".join(values)] if values else []
    choices += ["1, 0", "0, 1", "0, 0", "1, 1", "2, 1", "0", "1", "2", "true", "false",
                "(fun _ => 0)", "(fun _ => 1)", "∅", "[]", "inferInstance"]
    simple = "solve | norm_num | omega | linarith | simp_all | decide"
    finish = (f"solve | simp <;> exact ⟨inferInstance⟩ | {simple} "
              "| constructor <;> first | infer_instance | trivial | aesop")
    # A pointwise defining equation can determine a function witness by unification.
    attempts = [simple, "exact ⟨_, by intros; rfl, by norm_num⟩"]
    attempts.extend(f"use {v} <;> ({finish})" for v in dict.fromkeys(choices))
    return "try push_neg\nsolve\n| " + "\n| ".join(attempts)


def verify_subgoal_refutation(header, formal_statement, verified_prefix, subgoal_name,
                              subgoal_prop, *, refutation_tactics=None, use_plausible=True,
                              timeout=30, max_checks=2):
    """Replay the have-site in Lean. Only a local prune can be authorized here."""
    if type(max_checks) is not int or max_checks < 0:
        raise ValueError("expected nonnegative max_checks")
    if not max_checks:
        return CertificateResult(status="budget_exhausted", reason="no checks available")
    try:
        name, (start, end) = _original(formal_statement)
        if not re.fullmatch(_IDENT, subgoal_name):
            raise ValueError("invalid have identifier")
        prefix = _replay_fragment(verified_prefix) if verified_prefix.strip() else ""
        prop = _replay_fragment(subgoal_prop)
        if refutation_tactics is not None:
            refutation_tactics = _validated(refutation_tactics)
    except ValueError as exc:
        return CertificateResult(reason=str(exc))

    steps = f"{prefix}\nhave {subgoal_name} : (\n{indent(prop, '  ')}\n  ) := by bprrCapture"
    replay = "bprrReplay\n" + indent(steps, "  ") + "\nsorry"
    statement = formal_statement[:start] + "by\n" + indent(replay, "  ") + formal_statement[end:]
    modes = ["sub"] if not use_plausible else (
        ["sub", "probe"] if refutation_tactics is not None else ["probe", "sub"])
    results = []
    witness = None
    for mode in modes[:max_checks]:
        body = "plausible" if mode == "probe" else refutation_tactics or _deduction(witness)
        result = _check(header, statement, name, mode, body, timeout)
        results.append(result)
        if result.witness:
            witness = result.witness
        if result.status in {"kernel_certified", "unsupported_non_prop", "timeout"}:
            break
    best = next((r for r in reversed(results) if r.certified), results[-1])
    unsupported = next((r for r in results if r.context_unsupported), None)
    return replace(best, witness=witness, elapsed_sec=sum(r.elapsed_sec for r in results),
                   context_unsupported=unsupported is not None,
                   context_unsupported_reason=unsupported.reason if unsupported else "",
                   checks=len(results), ledger=tuple(r.ledger[0] for r in results))
