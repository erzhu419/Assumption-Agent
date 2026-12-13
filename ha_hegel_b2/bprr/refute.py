"""Select possible counterexamples. Only the Lean scope gate can authorize an action."""

from dataclasses import asdict, dataclass, field
import re
from textwrap import dedent

from .. import lean_verifier as lean
from . import scope

_FENCE = re.compile(r"^[ \t]*```(lean-refute|lean4?|)[ \t]*\n(.*?)^[ \t]*```[ \t]*$", re.M | re.S)
_HAVE = re.compile(r"(?<![.\w'])have\s+(?:(?P<name>[^\W\d][\w']*)\s*)?:(?P<infer>=)?")
_PREFIX_STEP = re.compile(r"(?:classical|let|have|intros?|obtain|rcases)\b")
_NEGATIVE = re.compile(r"¬|≠|∃|\b(?:False|Not|counterexample|refutation)\b", re.I)


def _body(text):
    block = dedent(text).strip()
    return dedent(re.sub(r"^by(?:[ \t]*\n|[ \t]+|$)", "", block, count=1)).strip()


def extract_proof_body(text):
    """A refutation-only response never becomes the positive proof candidate."""
    text = text.replace("\r\n", "\n")
    if "```" not in text:
        return _body(text)
    proofs = [body for tag, body in _FENCE.findall(text) if tag != "lean-refute"]
    return _body(proofs[-1]) if proofs else ""


@dataclass(frozen=True)
class Intervention:
    certified: bool = False
    kind: str = "NONE"
    action: str = "NONE"
    checks: int = 0
    elapsed_sec: float = 0.
    ledger: list[dict] = field(default_factory=list)
    certificate_source: str = ""
    reason: str = "no candidate"


@dataclass(frozen=True)
class SubgoalIntervention(Intervention):
    verified_prefix: str = ""
    subgoal_name: str = ""
    subgoal_prop: str = ""
    witness: str | None = None
    feedback: str = ""
    context_unsupported: bool = False
    context_unsupported_reason: str = ""


def _budget(max_checks):
    if type(max_checks) is not int or max_checks < 0:
        raise ValueError("Expected a nonnegative Lean check budget")
    return min(max_checks, 2)


@dataclass(frozen=True)
class _Have:
    name: str
    prop: str
    start: int
    end: int
    column: int
    tactics: bool


def _assignment(mask, start, end):
    """Skip named arguments in a claim. This only proposes sites for re-elaboration."""
    stack = []
    for i in range(start, end):
        c = mask[i]
        if c in "([{⟨⦃":
            stack.append(c)
        elif c in ")]}⟩⦄":
            if not stack:
                return None
            stack.pop()
        elif not stack and mask.startswith(":=", i):
            return i
    return None


def _block_end(mask, start, column):
    for line in re.finditer(r"\n([ \t]*)\S", mask[start:]):
        if len(line[1]) <= column:
            return start + line.start()
    return len(mask)


def _sites(text, mask):
    for m in _HAVE.finditer(mask):
        col = m.start() - mask.rfind("\n", 0, m.start()) - 1
        end = _block_end(mask, m.start(), col)
        eq = m.end() - 2 if m["infer"] else _assignment(mask, m.end(), end)
        if eq is not None:
            yield _Have(m["name"] or "this", text[m.end():eq].strip(), m.start(), end, col,
                        bool(re.match(r"\s*by\b", mask[eq+2:end])))


def _context(body, mask, site):
    """Keep completed sibling/outer declarations, omitting unfinished enclosing proofs."""
    parts, through = [], 0
    for m in re.finditer(r"(?m)^([ \t]*)(?:·[ \t]+)?(?=(?:have|let|classical)\b)", mask[:site.start]):
        col = m.end() - m.start()
        if m.start() >= through and col <= site.column:
            end = _block_end(mask, m.end(), col)
            if end <= site.start:
                parts.append(dedent(" " * col + body[m.end():end]).strip())
                through = end
    return "\n".join(parts)


def _whole_candidates(raw, body, verified_prefix):
    sources = [body, verified_prefix]
    for tag, text in _FENCE.findall(raw.replace("\r\n", "\n")):
        if tag == "lean-refute":
            yield "lean-refute", _body(text)
        elif "bprr_refutation" in text:
            sources.append(_body(text))
    if not body and "```" not in raw:
        sources.append(_body(raw))
    choices = []
    for text in dict.fromkeys(sources):
        text = dedent(text).strip("\n")
        try:
            mask = lean.mask_proof_text(text)
        except ValueError:
            continue
        for site in _sites(text, mask):
            priority = (0 if site.name == "bprr_refutation" else
                        1 if _NEGATIVE.search(site.prop) else 2)
            choices.append((priority, -site.start, text, mask, site))
    for _, _, text, mask, site in sorted(choices, key=lambda t: t[:2]):
        context = _context(text, mask, site)
        declaration = dedent(" " * site.column + text[site.start:site.end]).strip()
        # The have's type is never trusted as a restatement of the original goal.
        # Ask Lean to check direct negations, existential witnesses and pointwise
        # counterexamples against the actual closed proposition.
        h = site.name
        finish = (f"first\n| exact {h}\n| push_neg; exact {h}\n"
                  f"| intro bprr_positive; apply {h}; apply bprr_positive <;> assumption\n"
                  "| intro bprr_positive; contradiction")
        yield "have " + h, "\n".join(filter(None, (context, declaration, finish)))


def _result(cert, ledger, checks, elapsed):
    return dict(certified=cert.certified, kind=cert.kind, action=cert.action,
                certificate_source=cert.certificate_source, reason=cert.reason,
                checks=checks, elapsed_sec=elapsed, ledger=ledger)


def attempt_whole_refutation(header, formal_statement, raw_response, proof_body,
                             orig_verification, *, max_checks=2, timeout=35):
    limit = _budget(max_checks)
    if not limit or orig_verification.proved:
        return Intervention()
    ledger, seen = [], set()
    checks, seconds = 0, 0.
    for origin, candidate in _whole_candidates(raw_response, proof_body,
                                                orig_verification.verified_prefix):
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        cert = scope.verify_whole_refutation(header, formal_statement, candidate, timeout=timeout)
        checks += cert.checks
        seconds += cert.elapsed_sec
        ledger.append(dict(origin=origin, tactics=candidate, certificate=asdict(cert)))
        if cert.certified or checks >= limit or cert.status == "unsupported_non_prop":
            break
    if not ledger:
        return Intervention()
    return Intervention(**_result(cert, ledger, checks, seconds))


def _failed_have(header, statement, body, result):
    try:
        mask = lean.mask_proof_text(body)
        placeholder = lean._PLACEHOLDER.search(lean.mask_proof_text(statement))
    except ValueError:
        return
    if not placeholder or result.timed_out or any(e["line"] is None for e in result.errors):
        return
    line = (header + "\n\n" + statement[:placeholder.start("proof")] + "by\n").count("\n") + 1
    # An unsolved outer goal is reported at the declaration's opening 'by'.
    failed = min((e["line"] - line for e in result.errors
                  if e["line"] >= line or e["category"] != "unsolved_goals"), default=-1)
    for site in _sites(body, mask):
        if site.column or not site.prop or not site.tactics:
            continue
        first, last = (body.count("\n", 0, pos) for pos in (site.start, site.end))
        if first <= failed <= last:
            prefix = body[:site.start].rstrip()
            if result.verified_prefix and not prefix.startswith(result.verified_prefix):
                return
            # Reject any quoted literal/guillemet before the site (prevents masker
            # string-literal confusion from char quotes like '"'), any explicit
            # premise-dropping or goal-branching tactic anywhere in the prefix,
            # and any compound semicolon sequencing.
            raw_prefix = body[:site.start]
            if '"' in raw_prefix or "«" in raw_prefix or "»" in raw_prefix:
                return
            prefix_mask = mask[:site.start]
            if ";" in prefix_mask or re.search(
                r"\b(?:clear|revert|constructor|cases|induction|split|left|right|exfalso)\b|·",
                prefix_mask,
            ):
                return
            for step in prefix_mask.splitlines():
                if not step or step[0].isspace():
                    continue
                if not _PREFIX_STEP.match(step):
                    return
                if step.startswith(("obtain", "rcases")) and "|" in step:
                    return
            return prefix, site


def attempt_subgoal_refutation(header, formal_statement, proof_body, orig_verification,
                               *, max_checks=2, timeout=30):
    limit = _budget(max_checks)
    if not limit or orig_verification.proved:
        return SubgoalIntervention()
    failed = _failed_have(header, formal_statement, dedent(proof_body).strip("\n"), orig_verification)
    if not failed:
        return SubgoalIntervention()
    prefix, site = failed
    cert = scope.verify_subgoal_refutation(header, formal_statement, prefix, site.name,
                                           site.prop, timeout=timeout, max_checks=limit)
    ledger = [dict(origin="have " + site.name, certificate=asdict(cert))]
    feedback = ""
    if cert.certified:
        evidence = ("Plausible counterexample" if cert.certificate_source == "plausible_witness"
                    else "Lean proved the negation in the retained context")
        if cert.witness:
            evidence += " (" + " ".join(cert.witness.split())[:300] + ")"
        feedback = (f"[CERTIFIED FALSE SUBGOAL] {site.name} : {' '.join(site.prop.split())[:300]}\n"
                    f"{evidence}. Abandon this have and continue the main proof.")
    return SubgoalIntervention(**_result(cert, ledger, cert.checks, cert.elapsed_sec),
                               verified_prefix=prefix, subgoal_name=site.name,
                               subgoal_prop=site.prop, witness=cert.witness, feedback=feedback,
                               context_unsupported=cert.context_unsupported,
                               context_unsupported_reason=cert.context_unsupported_reason)
