"""Offline Gate A checks for the M3 semantic gate.

The evaluator owns the manifest, witnesses, exact predecessor cuts and route
templates. Only a proof body crosses into Lean as untrusted tactic text.
"""
from __future__ import annotations

import atexit
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
import secrets
import tempfile
from textwrap import dedent, indent
from time import monotonic
from typing import NamedTuple
from weakref import WeakValueDictionary

from . import m14_lean_kernel as kernel
from .m14_contracts import (
    CertifiedArtifact, DeclKind, DomainContractMode, LevelScope, LiveDispatchDisabledError,
    RefutationRecord,
)
from .m14_m1_lean_runner import assert_zero_live_dispatch, build_certified_artifact
from .m14_m3_witness_grammar import audit_guard_menu_anti_disclosure

LEAN_ENV = kernel.LEAN_ENV
_V2_SHA256 = "d5902a556b7ef06b89c10f274f7a449117b9c44136017c42cdf633379d0f1c3c"
_M3 = kernel._HELPER.with_name("BprrM3.lean")
_INVENTORY = Path(__file__).resolve().parents[3] / "docs/architecture/M14_M3_EXCLUSION_INVENTORY.json"
_INVENTORY_SHA256 = "67e79a77c335f221e041df65c0048947fa0151b1789d29b0e869e6e8b914115d"
FIXTURE_ORIGIN = "SYNTHETIC_GATE_A_FROM_34_PUBLIC_ONLY"


def _offline() -> None:
    assert_zero_live_dispatch()
    if (os.environ.get("CODEX_ROUTER_BACKUP_AUTO_REDEEM", "0") != "0"
            or os.environ.get("PYTHONDONTWRITEBYTECODE", "1") != "1"):
        raise LiveDispatchDisabledError("Gate A requires offline mode and disabled bytecode writes")


def _public_modules() -> tuple[str, ...]:
    data = _INVENTORY.read_bytes()
    if sha256(data).hexdigest() != _INVENTORY_SHA256:
        raise RuntimeError("Gate A exclusion inventory digest mismatch")
    return tuple(row["module"] for row in json.loads(data)["modules"])


GATE_A_MODULES = _public_modules()


def _helper_hashes() -> tuple[str, str]:
    v2 = sha256(kernel._HELPER.read_bytes()).hexdigest()
    if v2 != _V2_SHA256:
        raise RuntimeError("BprrV2.lean pin mismatch")
    return v2, sha256(_M3.read_bytes()).hexdigest()


@dataclass(frozen=True)
class M3InstalledRepair:
    """The L3 kernel artifact and both closed expressions from its authenticated replay."""

    artifact: CertifiedArtifact
    stored_target: str
    stored_term: str

    def __post_init__(self):
        if (not isinstance(self.artifact, CertifiedArtifact)
                or self.artifact.decl_version != "repaired-v1"
                or not isinstance(self.stored_target, str)
                or not isinstance(self.stored_term, str)):
            raise ValueError("Invalid stored repair")

    def insertion(self) -> str:
        art = self.artifact
        name = kernel._name(art.decl_name)
        if art.decl_kind not in (DeclKind.THEOREM_PROP, DeclKind.DEF_PROP):
            raise ValueError("Expected a proposition-valued repair")
        kind = art.decl_kind.value
        prefix = f"m14-expr-v1:{kind}:"
        if not self.stored_term.startswith(prefix):
            raise ValueError("Invalid repair encoding")
        # Every payload is a Lean string literal. No part of a proof is parsed as source.
        values = (json.dumps(art.level_params, ensure_ascii=False), self.stored_target,
                  self.stored_term.removeprefix(prefix))
        data = " ".join(json.dumps(v, ensure_ascii=False) for v in values)
        return f"#bprrM3InsertStoredTerm {name} {kind} {data}\n"


@dataclass(frozen=True)
class M3LiveCut:
    base: str
    repairs: tuple[M3InstalledRepair, ...]
    insertions: str = field(init=False)

    def __post_init__(self):
        if not self.repairs or any(type(r) is not M3InstalledRepair for r in self.repairs):
            raise ValueError("Expected authenticated repairs")
        object.__setattr__(self, "insertions", "".join(r.insertion() for r in self.repairs))


def m3_env_digest(header: str, prelude_decls: str | M3LiveCut, attrs: str = "") -> str:
    _offline()
    if isinstance(prelude_decls, M3LiveCut):
        prelude_decls = prelude_decls.base + "\n" + prelude_decls.insertions
    return kernel._digest([kernel._PINS, *_helper_hashes(), header, prelude_decls, attrs])


@lru_cache(maxsize=4)
def _compile_helpers(root: Path, hashes: tuple[str, str]) -> Path:
    """Only trusted compilation gets a writable /helper. Replays bind it read-only."""
    temp = tempfile.TemporaryDirectory(prefix="m14_m3_", dir="/tmp")
    out = Path(temp.name)
    try:
        # Use the frozen sandbox verbatim, including its pins, namespace, -j2 and -t0.
        # Supply M3 over stdin so no additional host source mount is needed.
        for name, source, arg in (("BprrV2", "", "/BprrV2.lean"),
                                  ("BprrM3", _M3.read_text(encoding="utf-8"), "--stdin")):
            result = kernel._sandbox(
                root, ["-o", f"/helper/{name}.olean", arg], 35,
                source=source, helper=out, compile_helper=True)
            if (not result.ok or result.diagnostic or not (out / f"{name}.olean").is_file()
                    or hashes != _helper_hashes()):
                raise RuntimeError(f"{name} compilation failed\n{result.diagnostic}")
    except BaseException:
        temp.cleanup()
        raise
    atexit.register(temp.cleanup)
    return out


def _run(source: str, timeout: float, root: Path = LEAN_ENV) -> kernel._Result:
    _offline()
    helper = _compile_helpers(root, _helper_hashes())
    return kernel._sandbox(root, ["--stdin"], timeout, source=source, helper=helper)


def _cut(header: str, prelude: str) -> str:
    """Apply V2's trusted-source rules before adding any evaluator commands."""
    src = kernel._world(header, prelude)
    for line in src.splitlines()[1:]:
        if line.startswith("import ") and line[7:] not in GATE_A_MODULES:
            raise ValueError("Import outside the Gate A public inventory")
    if re.search(r"\b(?:BprrM3|M14\w*|bprr\w*)\b", header + "\n" + prelude):
        raise ValueError("Harness name in predecessor cut")
    return src


def _world(header: str, prelude: str | M3LiveCut, nonce: str) -> str:
    if isinstance(prelude, M3LiveCut):
        return _world(header, prelude.base, nonce) + prelude.insertions
    return (_cut(header, prelude).replace("import BprrV2\n", "import BprrM3\n", 1)
            .replace("#bprrBegin\n", f'#bprrM3Begin\n#bprrM3Nonce "{nonce}"\n', 1)
            .replace("#bprrMarkHeader\n", "#bprrM3MarkHeader\n", 1))


def _names(names: Sequence[str]) -> tuple[str, ...]:
    if isinstance(names, str):
        raise ValueError("Expected a sequence of names")
    result = tuple(kernel._name(n.removeprefix("_root_.")) for n in names)
    if len(result) != len(set(result)):
        raise ValueError("Duplicate name")
    return result


_TARGET = "BPRR_M3_TARGET_JSON: "
_ABSENT = "BPRR_M3_ABSENT_JSON: "
_REPLAY = "BPRR_M3_REPLAY_JSON: "
_IMPORTS = "BPRR_M3_IMPORTS_JSON: "
_ISPROP = "BPRR_M3_ISPROP_JSON: "
_AND_ATOMS = "BPRR_M3_AND_ATOMS_JSON: "


def _strip_authenticated(stderr: str, prefixes: Sequence[str], nonce: str) -> str:
    return "".join(
        line for line in stderr.splitlines(True)
        if not any(line.startswith(p) and kernel._authenticated(line, p, nonce) for p in prefixes))


@dataclass(frozen=True)
class M3AbsenceQualification:
    env_digest: str
    orig_names: tuple[str, ...]
    verified: bool
    reason: str
    diagnostic: str
    qualification_digest: str


# Caller-computable fields alone do not attest a successful Lean process.
# Keep the evidence tied to the exact frozen object for its lifetime.
_verified_absence: WeakValueDictionary[int, M3AbsenceQualification] = WeakValueDictionary()


def is_verified_absence_qualification(q: object) -> bool:
    _offline()
    return type(q) is M3AbsenceQualification and _verified_absence.get(id(q)) is q


def verify_cut_original_absence(
    header: str, prelude_decls: str, orig_names: Sequence[str], *,
    timeout: float = 25.0, root: Path = LEAN_ENV,
) -> M3AbsenceQualification:
    """Pre-exposure check, separate from the mandatory operation-4 recheck."""
    _offline()
    digest = m3_env_digest(header, prelude_decls)
    names = _names(orig_names)
    if not names or not isfinite(timeout) or timeout <= 0:
        raise ValueError("Expected nonempty original names and a positive finite timeout")
    nonce = secrets.token_hex(16)
    src = _world(header, prelude_decls, nonce)
    src += f"#bprrM3AssertAbsent [{', '.join(names)}]\n"
    result = _run(src, min(timeout, 25.0), root)
    row = kernel._authenticated(result.stderr, _ABSENT, nonce)
    verified = (result.ok and not result.stdout.strip() and len(result.stderr.splitlines()) == 1
                and row == {"nonce": nonce, "absent_verified": list(names)})
    diagnostic = "" if verified else "\n".join(
        filter(None, (result.stdout, _strip_authenticated(result.stderr, (_ABSENT,), nonce))))
    if verified:
        reason = "absent_verified"
    elif "BPRR_M3_LEAKED_ORIGINAL" in diagnostic:
        reason = "BPRR_M3_LEAKED_ORIGINAL"
    else:
        reason = "timeout" if result.timed_out else "invalid_absence_receipt"
    binding = kernel._digest(["m3-absence-v1", digest, names, verified, reason, diagnostic])
    q = M3AbsenceQualification(digest, names, verified, reason, diagnostic, binding)
    if verified:
        _verified_absence[id(q)] = q
    return q


_ERROR = re.compile(r"^<stdin>:(\d+):(\d+): error: (.*)$", re.MULTILINE)
_SIGNALS = r"sig(?:kill|segv|abrt|term|bus|fpe|ill|sys|xcpu|xfsz|trap|int|pipe)"
_FATAL_PHRASES = (
    r"internal panic|out of memory|out of stack|stack overflow|memory exhausted|"
    r"cannot allocate memory|segmentation fault|floating point exception|illegal instruction|"
    r"cpu time limit exceeded|file size limit exceeded|stack smashing detected|"
    r"terminate called|pure virtual method called|double free or corruption|"
    r"corrupted (?:size vs\. prev_size|double-linked list|top size)")
_RUNTIME_FAILURE = (
    rf"{_FATAL_PHRASES}|oom|fatal error|(?:std::)?bad_alloc|core dumped|bus error")
_PROTOCOL_LABEL = (
    r"bprr_(?:m3_)?(?:target|absent|replay|boundary|imports|isprop|and_atoms)_json:")
_RUNTIME_LABEL = (
    rf"{_PROTOCOL_LABEL}|oom:|bwrap:|llvm error:|libc\+\+abi:|gnu mp:|what\(\):|"
    r"addresssanitizer:|undefinedbehaviorsanitizer:|"
    r"(?:m|c|re)alloc(?:_consolidate)?\(\):|free\(\):|munmap_chunk\(\):")
_PROCESS_REPORT = (
    rf"{_RUNTIME_LABEL}|(?:{_RUNTIME_FAILURE}|{_SIGNALS})\b|(?-i:PANIC)\b|"
    r"(?:panic|sandbox|killed|interrupted|aborted)(?=$|:| (?:at|by|error|failure|process)\b| \(core dumped\))")
_INFRA_HEADER = re.compile(
    rf"{_PROCESS_REPORT}|(?:unknown module|unknown package|import error|invalid import|object file|panic|"
    r"\(kernel\) (?:excessive memory consumption|interrupted))\b",
    re.IGNORECASE)
_PROCESS_LINE = re.compile(
    rf"^(?:(?:stderr|lean|error):\s*)?(?:{_PROCESS_REPORT})", re.IGNORECASE)
_RUNTIME_SEARCH = re.compile(rf"(?:^|\b)(?:{_PROCESS_REPORT})", re.IGNORECASE)
_CORE_DUMPED_REPORT = (
    rf"\b(?:aborted|bus error|segmentation fault|floating point exception|"
    rf"illegal instruction|killed|quit|trace/breakpoint trap|bad system call|"
    rf"cpu time limit exceeded|file size limit exceeded|{_SIGNALS})\s+\(core dumped\)")
# Only colon-punctuated process labels override Lean goals and expressions.
# Even "aborted (core dumped)" can be a nested application of local functions.
_HARD_RUNTIME = re.compile(
    rf"\b(?:{_RUNTIME_LABEL}|fatal error:|std::bad_alloc\b|(?-i:PANIC):)|"
    rf"\b(?:stderr|lean|error):\s*(?:{_RUNTIME_FAILURE}|{_SIGNALS}|panic|sandbox|killed|interrupted|aborted)\b",
    re.IGNORECASE)
_SOFT_RUNTIME = re.compile(
    rf"^(?:{_CORE_DUMPED_REPORT}(?=$|:|\s)|"
    r"\(core dumped\)(?=$|:|\s)|"
    rf"(?:{_FATAL_PHRASES}|bus error|core dumped)\b|(?-i:PANIC)\b|"
    rf"(?-i:{_SIGNALS.upper()})(?=$|:| \((?:core dumped|signal \d+)\)| (?:at|by|received|caught|signal)\b)|"
    r"(?:killed|aborted|interrupted|sandbox)(?=$|:| (?:at|by|error|failure|process)\b))",
    re.IGNORECASE)
_STRICT_GOAL_BINDERS = re.compile(
    r"^(?:[\w'.?!✝⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉]+|«[^»\n]+»)"
    r"(?:\s+(?:[\w'.?!✝⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉]+|«[^»\n]+»))*\s+:\s+\S")
_EXPR_HEADER = re.compile(
    r"(?:application type mismatch|(?:\(kernel\) )?(?:declaration )?type mismatch|"
    r"\(kernel\) (?:function|type) expected|'[^']+' tactic failed|tactic .*\bfailed|"
    r"failed to synthesize|don't know how to synthesize|could not synthesize|function expected at|"
    r"omega could not prove|expected type must not contain free variables|"
    r"linarith failed|aesop: failed|invalid field|rewrite failed|unification failed|"
    r"failed to (?:rewrite|unify|prove|reduce|solve|unfold|apply|refine|infer|elaborate))\b")
_LEAN_CONTINUATION = re.compile(
    r"context:|note:|Hint:|Use the |Initial goal:|Remaining goals(?: after safe rules)?:|"
    r"(?:has type|term has type|argument has type|but function has type|"
    r"but is expected to have type|argument|function expected at|"
    r"with|where|is not definitionally equal to|a possible counterexample|"
    r"Additional diagnostic information)\b")
_EXPR_FOLLOW_CLAUSE = re.compile(
    r"Use the |(?:has type|term has type|argument has type|but function has type|"
    r"but is expected to have type|argument|is not definitionally equal to|with|where)\b")
_FINAL_EXPR_CLAUSE = re.compile(
    r"(?:but is expected to have type|term has type|argument has type|"
    r"but function has type|is not definitionally equal to (?:target|the right-hand side))\b")
_TYPED_OR_REL_EXPR = re.compile(
    r"(?:\s+:\s+\S|\s(?:=|≠|<|≤|>|≥|→|↔|∧|∨|∈|∉|⊆)(?:\s|$))")
_HEARTBEAT_TIMEOUT = re.compile(
    r"(?:\(deterministic\) timeout at .*maximum number of heartbeats\b|"
    r"\(kernel\) deterministic timeout$)")


def _is_goal_header(line: str, *, allow_indent: bool = False) -> bool:
    if not line or (not allow_indent and line[0].isspace()):
        return False
    text = line.strip()
    if _HARD_RUNTIME.search(text):
        return False
    return bool(re.match(r"^case\s+\S", text) or _STRICT_GOAL_BINDERS.match(text)
                or text.startswith(("⊢", "|-")))


def _has_following_expr_clause(lines: Sequence[str], idx: int) -> bool:
    """Look for a Lean clause corroborating an interior term in this diagnostic."""
    for j in range(idx + 1, len(lines)):
        nxt = lines[j]
        ntext = nxt.strip()
        if not ntext or _ERROR.fullmatch(nxt) or _HARD_RUNTIME.search(ntext):
            return False
        if nxt[0].isspace():
            if _SOFT_RUNTIME.match(ntext):
                return False
            continue
        if _PROCESS_LINE.match(ntext) or _RUNTIME_SEARCH.search(ntext):
            return False
        return bool(_EXPR_FOLLOW_CLAUSE.match(ntext) or _is_goal_header(nxt))
    return False


def _indent_width(line: str) -> int:
    return len(line) - len(line.lstrip())


def _is_final_typed_expr(lines: Sequence[str], idx: int) -> bool:
    """Require a type annotation or relation here or on a deeper continuation."""
    line = lines[idx]
    if _TYPED_OR_REL_EXPR.search(line.strip()):
        return True
    if idx + 1 == len(lines):
        return False
    nxt = lines[idx + 1]
    return bool(_indent_width(nxt) > _indent_width(line)
                and not _HARD_RUNTIME.search(nxt.strip())
                and re.match(r"^(?:[:=≠<≤>≥→↔∧∨∈∉⊆])(?:\s|$)", nxt.strip()))


def _scan_stream(stream: str) -> tuple[str | None, list[str]]:
    """Classify a single stream and retain non-mathematical lines for L5."""
    evidence = None
    non_math_lines = []
    mode = None
    indented_goals = False
    after_blank = False
    expecting_final_expr = False
    final_expr_indent: int | None = None
    lines = stream.splitlines()
    for idx, line in enumerate(lines):
        text = line.strip()
        # Grouped local names can themselves spell a crash phrase. Only
        # aesop's labelled goal blocks allow indentation on the binders.
        if mode and _is_goal_header(line, allow_indent=indented_goals):
            mode = "goals"
            after_blank = False
            expecting_final_expr = False
            final_expr_indent = None
            continue
        if mode and not after_blank and text and line[0].isspace():
            if _HARD_RUNTIME.search(text):
                return "lean_infra_error", non_math_lines + [line]
            cur_indent = _indent_width(line)
            if final_expr_indent is not None and cur_indent <= final_expr_indent:
                expecting_final_expr = False
            soft_report = _SOFT_RUNTIME.match(text)
            if soft_report:
                in_final_expr = expecting_final_expr and _is_final_typed_expr(lines, idx)
                if not in_final_expr and (mode == "goals" or not _has_following_expr_clause(lines, idx)):
                    return "lean_infra_error", non_math_lines + [line]
            if expecting_final_expr:
                if final_expr_indent is None:
                    final_expr_indent = cur_indent
                    nxt = lines[idx + 1] if idx + 1 < len(lines) else ""
                    ntext = nxt.strip()
                    expecting_final_expr = bool(
                        ntext and _indent_width(nxt) > cur_indent
                        and not _HARD_RUNTIME.search(ntext)
                        and not re.search(
                            r"unexpected (?:token|identifier|end)|syntax error|expected command|"
                            r"BPRR_|:\s*(?:warning|fatal):", ntext, re.IGNORECASE)
                        and (re.search(r"\s(?:=|≠|<|≤|>|≥|→|↔|∧|∨|∈|∉|⊆|:)$", text)
                             or re.match(r"^(?:[:=≠<≤>≥→↔∧∨∈∉⊆])(?:\s|$)", ntext)
                             or _TYPED_OR_REL_EXPR.search(ntext)))
                # Preserve indentation when a wrapped annotation starts with ":".
                if re.search(r"\s+:\s+\S", line):
                    expecting_final_expr = False
                # A pending type is not evidence that the next line is math.
                # Keep uncorroborated fragments available to L5's prose checks.
                if not expecting_final_expr and not _is_final_typed_expr(lines, idx):
                    non_math_lines.append(line)
            elif final_expr_indent is not None:
                non_math_lines.append(line)
            elif mode == "goals" or lines[idx - 1][:1].isspace():
                # Indentation alone cannot validate a suffix after a goal or
                # term. Keep detached prose and signals visible to L5.
                if not soft_report and not _is_final_typed_expr(lines, idx):
                    non_math_lines.append(line)
            continue

        expecting_final_expr = False
        final_expr_indent = None
        non_math_lines.append(line)
        located = _ERROR.fullmatch(line)
        if located:
            header = located[3].strip()
            if _INFRA_HEADER.match(header):
                return "lean_infra_error", non_math_lines
            mode = None
            indented_goals = False
            after_blank = False
            if _HEARTBEAT_TIMEOUT.match(header):
                evidence = "timeout"
            elif header:
                if evidence is None:
                    evidence = "lean_rejected"
                if header.startswith("unsolved goals"):
                    mode = "goals"
                elif _EXPR_HEADER.match(header):
                    mode = "expr"
            continue
        if not text:
            # Lean separates unsolved goals with a blank line.
            after_blank = mode == "goals"
            if not after_blank:
                mode = None
            continue
        if _HARD_RUNTIME.search(text) or _PROCESS_LINE.match(text) or _RUNTIME_SEARCH.search(text):
            return "lean_infra_error", non_math_lines
        if mode and text in (
                "Initial goal:", "Remaining goals:", "Remaining goals after safe rules:"):
            mode = "goals"
            indented_goals = True
            after_blank = False
            continue
        if mode == "expr" and _LEAN_CONTINUATION.match(text):
            expecting_final_expr = bool(_FINAL_EXPR_CLAUSE.match(text))
            continue
        mode = None
        indented_goals = False
        after_blank = False
    return evidence, non_math_lines


def _diagnostic_evidence(stdout: str, stderr: str = "") -> str | None:
    """Keep stream contexts independent, with process failures taking precedence."""
    evidence = {_scan_stream(stream)[0] for stream in (stdout, stderr)}
    return next((kind for kind in ("lean_infra_error", "timeout", "lean_rejected")
                 if kind in evidence), None)


def lean_infra_error(receipt: Mapping) -> bool:
    """Inspect private receipts, including the failed replay inside an L5 control."""
    if receipt.get("infra_error") or receipt.get("reason") == "lean_infra_error":
        return True
    nested = receipt.get("receipt")
    if nested is not None and lean_infra_error(nested):
        return True
    evidence = _diagnostic_evidence(receipt.get("diagnostic", ""))
    if evidence == "lean_infra_error":
        return True
    if receipt.get("timed_out"):
        return False
    code = receipt.get("exit_code")
    if code is not None and code not in (0, 1):
        return True
    if code == 1 or (nested is None and receipt.get("reason") == "lean_rejected"):
        return type(code) is not int or code != 1 or evidence is None
    return False


def _process_failure(result: kernel._Result, nonce: str) -> dict:
    """Preserve the exit status and inspect all diagnostics before any truncation."""
    evidence = _diagnostic_evidence(result.stdout, result.stderr)
    timed_out = bool(result.timed_out or (result.code == 1 and evidence == "timeout"))
    infra_error = (evidence == "lean_infra_error"
                   or (not timed_out and (result.code != 1 or evidence is None)))
    failure = kernel._receipt(result, nonce)
    diagnostic = "\n".join(filter(None, (result.stdout, result.stderr)))
    if infra_error:
        failure["reason"] = "lean_infra_error"
    elif timed_out:
        failure["reason"] = "timeout"
    elif failure["timed_out"]:
        # V2 also matches heartbeat phrases embedded in ordinary Lean messages.
        failure["reason"] = "lean_rejected"
    failure.update(exit_code=result.code, timed_out=timed_out and not infra_error,
                   infra_error=infra_error, diagnostic=diagnostic)
    return failure


def _decode(result: kernel._Result, nonce: str, originals: tuple[str, ...],
            repairs: tuple[str, ...]) -> dict:
    """Authenticate the exact message sequence before using V2's identity decoder."""
    lines = result.stderr.splitlines()
    target = kernel._authenticated(result.stderr, _TARGET, nonce)
    absent = kernel._authenticated(result.stderr, _ABSENT, nonce)
    absent_ok = not originals or absent == {"nonce": nonce, "absent_verified": list(originals)}
    prefixes = ([_ABSENT] if originals else []) + [_TARGET, _REPLAY]
    if not result.ok:
        errors = _strip_authenticated(result.stderr, prefixes, nonce)
        failure = _process_failure(replace(result, stderr=errors), nonce)
        # An expected disabled failure still needs the complete authenticated
        # absence and target snapshots, in that order and without a replay.
        failure["target_verified"] = bool(
            absent_ok and len(lines) == len(prefixes) - 1
            and all(s.startswith(p) for s, p in zip(lines, prefixes[:-1]))
            and target and "target_repr" in target and "target_context" in target)
        return failure
    if (len(lines) != len(prefixes) or not all(s.startswith(p) for s, p in zip(lines, prefixes))
            or not absent_ok):
        return kernel._rejected("invalid_replay")
    pair = lines[-2].replace(_TARGET, "BPRR_TARGET_JSON: ", 1) + "\n"
    pair += lines[-1].replace(_REPLAY, "BPRR_REPLAY_JSON: ", 1)
    try:
        receipt = kernel._receipt(replace(result, stderr=pair), nonce)
        if receipt["ok"]:
            replay = kernel._authenticated(result.stderr, _REPLAY, nonce)
            if (not replay or not isinstance(replay.get("stored_target"), str)
                    or not set(repairs) <= receipt["local_identities"].keys()
                    or not set(receipt["live_dependencies"]) <= set(repairs)):
                return kernel._rejected("invalid_replay")
            receipt["stored_target"] = replay["stored_target"]
        return receipt
    except (KeyError, TypeError, ValueError, AttributeError):
        return kernel._rejected("invalid_replay")


def _tactics(body: str) -> str:
    kernel._validate_body(body)
    if "BprrM3" in body:
        raise ValueError("Harness identifier in proof")
    return dedent(body).strip("\n")


def verify_m3_positive_multi(
    header: str, target_type: str, proof_body: str, *, decl_name: str = "m3_goal",
    world_id: str = "default", decl_version: str = "repaired-v1", prelude_decls: str | M3LiveCut = "",
    repair_names: Sequence[str] = (), family_orig_names: Sequence[str] = (), timeout: float = 25.0,
    root: Path = LEAN_ENV,
) -> tuple[bool, CertifiedArtifact | None, dict]:
    """Replay a single proof against an independent target, observing all repairs at once."""
    _offline()
    digest = m3_env_digest(header, prelude_decls)
    nonce = secrets.token_hex(16)
    try:
        name = kernel._name(decl_name)
        repairs, originals = _names(repair_names), _names(family_orig_names)
        client = repairs or isinstance(prelude_decls, M3LiveCut) or decl_version == "client-v1"
        if client and not originals:
            raise ValueError("Missing family originals for client replay")
        src = _world(header, prelude_decls, nonce) + f"#bprrFresh {name}\n"
        if originals:
            src += f"#bprrM3AssertAbsent [{', '.join(originals)}]\n"
        src += kernel._expected("M14Goal", target_type).replace("#bprrTarget", "#bprrM3Target")
        # V2 rejects quotes and backslashes. Preserve physical lines for diagnostic attribution.
        proof = indent(_tactics(proof_body), "  ")
        opening = f'#bprrM3Prove M14Goal {name} "'
        src += opening + "by\n"
        start = src.count("\n") + 1
        src += proof + '"\n'
        src += f"#bprrM3CheckPosMulti M14Goal {name} using [{', '.join(repairs)}]\n"
    except ValueError as exc:
        return False, None, dict(kernel._rejected("invalid_source", str(exc)),
                                 env_digest=digest, absent_verified=())
    if not isfinite(timeout) or timeout <= 0:
        return False, None, dict(kernel._rejected("budget_exhausted"),
                                 env_digest=digest, absent_verified=())
    result = _run(src, min(timeout, 25.0), root)
    receipt = _decode(result, nonce, originals, repairs)
    verified = receipt["ok"] or receipt.get("target_verified") is True
    receipt.update(env_digest=digest, absent_verified=originals if verified else (),
                   proof_start_line=start)
    if not receipt["ok"]:
        # Disabled controls need complete, untruncated errors and a normal Lean exit.
        if result.ok:
            errors = _strip_authenticated(result.stderr, (_ABSENT, _TARGET, _REPLAY), nonce)
            receipt.update(exit_code=result.code,
                           diagnostic="\n".join(filter(None, (result.stdout, errors))))
            if _diagnostic_evidence(result.stdout, errors) == "lean_infra_error":
                receipt.update(infra_error=True, reason="lean_infra_error", timed_out=False)
        return False, None, receipt
    if originals and not l5_quarantine_verified(receipt, originals):
        return False, None, dict(receipt, ok=False, reason="BPRR_M3_LEAKED_ORIGINAL",
                                 diagnostic="BPRR_M3_LEAKED_ORIGINAL")
    artifact = build_certified_artifact(world_id, name, decl_version,
                                        dict(ok=True, replay=receipt, env_digest=digest))
    return True, artifact, receipt


def l5_quarantine_verified(receipt: Mapping, family_orig_names: Sequence[str]) -> bool:
    """Check the complete family against the replay and any disabled wrapper."""
    originals = _names(family_orig_names)
    if not originals or not isinstance(receipt, Mapping):
        return False
    replay = receipt.get("receipt", receipt)
    if (not isinstance(replay, Mapping) or replay.get("absent_verified") != originals
            or receipt.get("absent_verified") != originals):
        return False
    if replay.get("ok") is True:
        if not all(k in replay for k in ("value_dependencies", "dependencies", "local_identities")):
            return False
    elif replay.get("ok") is not False or replay.get("target_verified") is not True:
        return False
    rows = (receipt, replay) if receipt is not replay else (replay,)
    for row in rows:
        for key in ("value_dependencies", "dependencies", "local_identities", "live_dependencies"):
            deps = row.get(key, {} if key == "local_identities" else ())
            expected = Mapping if key == "local_identities" else (tuple, list)
            if (not isinstance(deps, expected)
                    or any(type(n) is not str or n.removeprefix("_root_.") in originals for n in deps)):
                return False
    return True


def verify_m3_artifact_binding(
    receipt: Mapping, *, expected_client_type_digest: str, expected_live_env_digest: str,
    required_artifacts: Mapping[str, CertifiedArtifact], expected_world_id: str,
    expected_role_artifact_ids: Mapping[str, str],
) -> tuple[bool, str, dict]:
    """Bind proof content, declaration role and installation identity independently."""
    _offline()
    if receipt.get("ok") is not True:
        return False, "receipt_not_ok", {}
    if not expected_client_type_digest or receipt.get("target_digest") != expected_client_type_digest:
        return False, "client_type_digest_mismatch", {}
    if not expected_live_env_digest or receipt.get("env_digest") != expected_live_env_digest:
        return False, "env_digest_mismatch", {}
    live = receipt.get("live_dependencies", ())
    if not isinstance(required_artifacts, Mapping) or not required_artifacts or not isinstance(live, (tuple, list)):
        return False, "missing_live_dependency", {}
    if (not isinstance(expected_role_artifact_ids, Mapping)
            or expected_role_artifact_ids.keys() != required_artifacts.keys()):
        return False, "artifact_id_mismatch", {}
    observed = receipt.get("local_identities")
    ids = {}
    for name, art in required_artifacts.items():
        if name not in live:
            return False, "missing_live_dependency", {"name": name}
        if not isinstance(art, CertifiedArtifact) or art.decl_name != name:
            return False, "decl_name_mismatch", {"name": name}
        if art.world_id != expected_world_id:
            return False, "world_id_mismatch", {"name": name}
        if art.decl_version != "repaired-v1":
            return False, "invalid_decl_version", {"name": name}
        if not isinstance(observed, Mapping) or observed.get(name) != kernel._artifact_identity(art):
            return False, "local_identity_mismatch", {"name": name}
        if expected_role_artifact_ids[name] != art.artifact_id:
            return False, "artifact_id_mismatch", {"name": name}
        ids[name] = art.artifact_id
    return True, "bound", ids


_EXPECTED_ERROR = re.compile(
    r"unknown identifier '([^']+)'|(?:application )?type mismatch|unsolved goals")
_UNRELATED = re.compile(
    rf"heartbeat|{_RUNTIME_LABEL}|{_FATAL_PHRASES}|"
    rf"^[ \t]*(?:{_SIGNALS})(?=$|:| \((?:core dumped|signal \d+)\)| (?:at|by|received|caught|signal)\b)|"
    r"\boom\b|std::bad_alloc|fatal error|bus error|"
    rf"^[ \t]*(?:{_CORE_DUMPED_REPORT}|core dumped\b|\(core dumped\))|"
    r"\(kernel\) (?:deterministic timeout|excessive memory|interrupted)|"
    r"sandbox|panic|killed|interrupted|unexpected (?:token|identifier|end)|"
    r"expected command|syntax error|unknown module|unknown package|import error|"
    r"invalid import|object file|synthesi[sz]|BPRR_|:\s*(?:warning|fatal):",
    re.IGNORECASE | re.MULTILINE)

EditSpan = tuple[int, int, int, int]


def _attributed(receipt: dict, body: str, edited_span: EditSpan,
                expected_site_tokens: Sequence[str]) -> bool:
    if (receipt.get("ok") is not False or receipt.get("timed_out") is not False
            or receipt.get("reason") != "lean_rejected" or receipt.get("exit_code") != 1
            or receipt.get("target_verified") is not True
            or lean_infra_error(receipt)
            or type(receipt.get("proof_start_line")) is not int or receipt["proof_start_line"] < 1
            or type(receipt.get("diagnostic")) is not str
            or not isinstance(edited_span, tuple) or len(edited_span) != 4
            or not all(type(n) is int for n in edited_span)
            or not isinstance(expected_site_tokens, (tuple, list)) or not expected_site_tokens
            or not all(isinstance(s, str) and s.strip() for s in expected_site_tokens)):
        return False
    diagnostic = receipt["diagnostic"]
    matches = list(_ERROR.finditer(diagnostic))
    _, non_math_lines = _scan_stream(diagnostic)
    if (not matches or matches[0].start() != 0 or _UNRELATED.search("\n".join(non_math_lines))
            or _HARD_RUNTIME.search(diagnostic)
            or re.search(r"BPRR_|:\s*(?:warning|fatal):", diagnostic, re.IGNORECASE)
            or diagnostic.count(": error:") != len(matches)):
        return False
    lines = indent(_tactics(body), "  ").split("\n")
    low, high, left, right = edited_span
    if not (1 <= low <= high <= len(lines) and 2 <= left < right <= len(lines[high-1])):
        return False
    for i, match in enumerate(matches):
        line = int(match[1]) - receipt["proof_start_line"] + 1
        column = int(match[2])
        kind = _EXPECTED_ERROR.fullmatch(match[3].strip())
        if not kind:
            return False
        # The opening 'by' precedes every body span. A detached goal there
        # is never evidence that the designated use failed.
        unsolved = kind[0] == "unsolved goals"
        if not (low <= line <= high and left <= column < right <= len(lines[line-1])):
            return False
        source = lines[line-1]
        end = matches[i+1].start() if i+1 < len(matches) else len(diagnostic)
        segment = diagnostic[match.end():end]
        if kind[1] and segment.strip():
            # An unknown-identifier diagnostic is complete on its header line.
            return False
        # A bare 'exact' failure points to the tactic start. In that case
        # require Lean to name the edited expression in this specific error.
        expression = segment.split("\nhas type", 1)[0].strip()
        found = False
        for token in expected_site_tokens:
            pattern = re.compile(r"(?<![\w'])" + re.escape(token) + r"(?![\w'])")
            if not any(left <= m.start() and m.end() <= right for m in pattern.finditer(source)):
                continue
            at_token = pattern.match(source, column) is not None
            if kind[1]:
                found = kind[1] == token and at_token
            elif unsolved:
                found = at_token
            elif kind[0] == "application type mismatch":
                # Lean prints the whole application before naming the failing argument.
                arguments = re.findall(r"\nargument\n  ([^\n]+)\nhas type(?=\n|$)", segment)
                found = at_token and arguments == [token]
            else:
                found = at_token or (kind[0] == "type mismatch" and column == left
                                     and source[column:right].split() == ["exact", token]
                                     and expression == token)
            if found:
                break
        if not found:
            return False
    return True


def verify_m3_disabled_control(
    header: str, prelude_decls: str | M3LiveCut, *, client_target: str, disabled_proof_body: str,
    expected_live_env_digest: str, edited_span: EditSpan, expected_site_tokens: Sequence[str],
    family_orig_names: Sequence[str], timeout: float = 25.0,
) -> dict:
    """Use inclusive 1-based body lines and half-open 0-based Lean columns (including indent)."""
    _offline()
    digest = m3_env_digest(header, prelude_decls)
    if digest != expected_live_env_digest:
        return dict(kernel._rejected("env_digest_mismatch"), env_digest=digest)
    _, _, receipt = verify_m3_positive_multi(
        header, client_target, disabled_proof_body, prelude_decls=prelude_decls,
        decl_name="m3_disabled_client", decl_version="client-v1",
        family_orig_names=family_orig_names, timeout=timeout)
    passed = (receipt["env_digest"] == expected_live_env_digest
              and l5_quarantine_verified(receipt, family_orig_names)
              and _attributed(receipt, disabled_proof_body, edited_span, expected_site_tokens))
    return dict(ok=passed, env_digest=receipt["env_digest"], timed_out=receipt["timed_out"],
                infra_error=lean_infra_error(receipt),
                reason=receipt["reason"] if not receipt["ok"] else "disabled_proof_succeeded",
                diagnostic=receipt.get("diagnostic", ""), receipt=receipt,
                edited_span=edited_span, expected_site_tokens=expected_site_tokens,
                absent_verified=receipt["absent_verified"])


_CAPS = ("unused_tactic", "unreachable_tactic", "norm_num", "linarith", "aesop")


def _probe(src: str, prefix: str, nonce: str, count: int, timeout: float, root: Path) -> list[dict]:
    result = _run(src, timeout, root)
    rows = [kernel._authenticated(line, prefix, nonce) for line in result.stderr.splitlines()]
    if not result.ok or result.stdout.strip() or len(rows) != count or not all(rows):
        raise RuntimeError(f"Invalid {prefix}probe\n{result.stdout[:2000]}")
    return rows


def inspect_cut_t_enum_capabilities(
    imports: Sequence[str], *, root: Path = LEAN_ENV, timeout: float = 25.0,
) -> dict[str, bool]:
    _offline()
    nonce = secrets.token_hex(16)
    header = "\n".join(f"import {n}" for n in _names(imports))
    src = _world(header, "", nonce) + "#bprrM3InspectImports\n"
    row, = _probe(src, _IMPORTS, nonce, 1, timeout, root)
    if any(type(row.get(key)) is not bool for key in _CAPS):
        raise RuntimeError("Malformed import capabilities")
    return {key: row[key] for key in _CAPS}


def build_t_enum_preamble(caps: Mapping[str, bool]) -> tuple[str, ...]:
    _offline()
    return tuple(f"set_option linter.{option} false" for key, option in (
        ("unused_tactic", "unusedTactic"), ("unreachable_tactic", "unreachableTactic"))
        if caps.get(key) is True)


def build_t_enum_tactic(caps: Mapping[str, bool]) -> str:
    _offline()
    core = ("assumption", "rfl", "contradiction", "omega", "decide", "simp_all")
    optional = tuple(t for t in ("norm_num", "linarith", "aesop") if caps.get(t) is True)
    return "intros; first" + "".join(f" | ({t}; done)" for t in core + optional)


class GuardTemplate(NamedTuple):
    template_id: str
    family: str
    head_symbol: str
    is_narrow_4_module: bool
    narrow_module: str | None
    synthetic_prop_expr: str


NARROW_GRAMMAR_MODULES = (
    "Mathlib.MeasureTheory.MeasurableSpace.Defs",
    "Mathlib.MeasureTheory.Measure.MeasureSpaceDef",
    "Mathlib.MeasureTheory.Function.L1Space",
    "Mathlib.Analysis.Calculus.FDeriv.Basic",
)


def _templates(family: str, entries: Sequence[tuple[str, str]]) -> tuple[GuardTemplate, ...]:
    narrow = dict(zip(("Measurable", "AEMeasurable", "MeasureTheory.Integrable", "Differentiable"),
                      NARROW_GRAMMAR_MODULES))
    return tuple(GuardTemplate(f"{family}/{i:02d}", family, head, head in narrow,
                               narrow.get(head), expr)
                 for i, (head, expr) in enumerate(entries, 1))


M3_GUARD_GRAMMAR_V1_TEMPLATES = (
    *_templates("Order", (
        ("· < ·", "(1 : Nat) < 2"),
        ("· ≤ ·", "(1 : Nat) ≤ 2"),
        ("· ≠ ·", "(1 : Nat) ≠ 2"),
        ("StrictMono", "StrictMono (fun n : Nat => n)"),
        ("Monotone", "Monotone (fun n : Nat => n)"),
        ("Antitone", "Antitone (fun n : Nat => n)"),
        ("BddAbove", "BddAbove (∅ : Set Nat)"),
        ("BddBelow", "BddBelow (∅ : Set Nat)"),
    )),
    *_templates("Algebra/Rings/Fields", (
        ("· ≠ 0", "(2 : Nat) ≠ 0"),
        ("· ≠ 1", "(2 : Nat) ≠ 1"),
        ("0 < ·", "0 < (2 : Nat)"),
        ("0 ≤ ·", "0 ≤ (2 : Nat)"),
        ("IsUnit", "IsUnit (1 : Nat)"),
        ("· ∈ nonZeroDivisors ·", "(2 : Nat) ∈ nonZeroDivisors Nat"),
        ("Irreducible", "Irreducible (2 : Nat)"),
        ("Prime", "Prime (2 : Nat)"),
        ("Commute", "Commute (1 : Nat) 2"),
    )),
    *_templates("Sets/Finset/List/Comb", (
        ("· ∈ ·", "(1 : Nat) ∈ (∅ : Set Nat)"),
        ("· ∉ ·", "(1 : Nat) ∉ (∅ : Set Nat)"),
        ("· ⊆ ·", "(∅ : Set Nat) ⊆ ∅"),
        ("Disjoint", "Disjoint (∅ : Set Nat) ∅"),
        ("Set.Nonempty", "Set.Nonempty (∅ : Set Nat)"),
        ("Finset.Nonempty", "Finset.Nonempty (∅ : Finset Nat)"),
        ("· ≠ []", "([1] : List Nat) ≠ []"),
        ("· ≤ ·.length", "1 ≤ ([1] : List Nat).length"),
        ("· < ·.length", "0 < ([1] : List Nat).length"),
        ("· < ·.card", "0 < (∅ : Finset Nat).card"),
        ("Set.Finite", "Set.Finite (∅ : Set Nat)"),
        ("Finite", "Finite Bool"),
    )),
    *_templates("Topology", (
        ("IsOpen", "IsOpen (∅ : Set Real)"),
        ("IsClosed", "IsClosed (∅ : Set Real)"),
        ("IsCompact", "IsCompact (∅ : Set Real)"),
        ("Continuous", "Continuous (fun x : Real => x)"),
        ("Dense", "Dense (∅ : Set Real)"),
        ("IsConnected", "IsConnected (∅ : Set Real)"),
        ("T2Space", "T2Space Real"),
    )),
    *_templates("Analysis/Measure", (
        ("Measurable", "Measurable (fun n : Nat => n)"),
        ("AEMeasurable", "AEMeasurable (fun n : Nat => n) (0 : MeasureTheory.Measure Nat)"),
        ("MeasureTheory.Integrable", "MeasureTheory.Integrable (fun _ : Nat => (0 : Real)) "
         "(0 : MeasureTheory.Measure Nat)"),
        ("Differentiable", "Differentiable Real (fun x : Real => x)"),
        ("ConvexOn", "ConvexOn Real (∅ : Set Real) (fun x : Real => x)"),
        ("Bornology.IsBounded", "Bornology.IsBounded (∅ : Set Real)"),
    )),
    *_templates("LinearAlgebra/Geom", (
        ("LinearIndependent", "LinearIndependent Real (fun x : Real => x)"),
        ("Function.Injective", "Function.Injective (fun n : Nat => n)"),
        ("Function.Surjective", "Function.Surjective (fun n : Nat => n)"),
        ("Function.Bijective", "Function.Bijective (fun n : Nat => n)"),
        ("· ∈ Submodule.span · ·", "(0 : Real) ∈ Submodule.span Real (∅ : Set Real)"),
    )),
)


def verify_guard_grammar_47_is_prop(root: Path = LEAN_ENV) -> dict:
    """Two disjoint import lists. Only the synthetic Expected definitions are queried."""
    _offline()
    checks = {}
    for narrow, modules, count in ((False, GATE_A_MODULES, 43), (True, NARROW_GRAMMAR_MODULES, 4)):
        nonce = secrets.token_hex(16)
        src = "import BprrM3\n" + "".join(f"import {module}\n" for module in modules)
        src += 'set_option Elab.async false\nset_option stderrAsMessages false\n'
        src += f'#bprrM3Begin\n#bprrM3Nonce "{nonce}"\n#bprrM3MarkHeader\n'
        templates = [t for t in M3_GUARD_GRAMMAR_V1_TEMPLATES if t.is_narrow_4_module == narrow]
        for i, t in enumerate(templates):
            src += kernel._expected(f"M3Guard{i}", t.synthetic_prop_expr)
            src += f"#bprrM3CheckIsProp M3Guard{i}\n"
        rows = _probe(src, _ISPROP, nonce, count, 25.0, root)
        for i, (row, t) in enumerate(zip(rows, templates, strict=True)):
            if row.get("name") != f"M3Guard{i}" or type(row.get("is_prop")) is not bool:
                raise RuntimeError("Unexpected grammar receipt")
            checks[t.template_id] = row["is_prop"]
    return dict(ok=len(checks) == 47 and all(checks.values()), is_prop=checks,
                public_modules=GATE_A_MODULES, narrow_modules=NARROW_GRAMMAR_MODULES,
                candidate_theorems_inspected=0, fixture_origin=FIXTURE_ORIGIN)


def canonicalize_guard_atoms_lean(
    header: str, prelude_decls: str, guard_exprs: Sequence[str], *,
    binder_prefix: str = "", timeout: float = 25.0, root: Path = LEAN_ENV,
) -> tuple[tuple[str, ...], ...]:
    """Close every atom under the same section variables and optional forall telescope.

    binder_prefix accepts either '(x y z : Nat)' or '∀ (x y z : Nat),'.
    """
    _offline()
    if isinstance(guard_exprs, str) or not guard_exprs or not isfinite(timeout) or timeout <= 0:
        raise ValueError("Expected guard expressions and a positive finite timeout")
    nonce = secrets.token_hex(16)
    src = _world(header, prelude_decls, nonce)
    prefix = binder_prefix.strip()
    if prefix:
        kernel._validate_body(prefix)
        if not re.match(r"(?:∀|forall\b)", prefix):
            prefix = "∀ " + prefix
        prefix = prefix.removesuffix(",") + ", "
    for i, expr in enumerate(guard_exprs):
        kernel._validate_body(expr)
        src += f"#bprrM3AndAtoms M3Guard{i} : {prefix}BprrV2.Expected ({expr})\n"
    rows = _probe(src, _AND_ATOMS, nonce, len(guard_exprs), min(25.0, timeout), root)
    result = []
    for i, row in enumerate(rows):
        atoms = row.get("atoms")
        if (row.get("name") != f"M3Guard{i}" or not isinstance(atoms, list)
                or not atoms or not all(isinstance(a, str) for a in atoms)):
            raise RuntimeError("Invalid canonical atom receipt")
        digests = []
        for atom in atoms:
            data = json.dumps(json.loads(atom), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            digests.append(sha256(data.encode("ascii")).hexdigest())
        result.append(tuple(digests))
    return tuple(result)


def guard_menu_signatures(
    choices: Sequence[Sequence[str]], *, original: int, trap1: int,
    eligible_match_indices: Sequence[int], trap_indices: Sequence[int] | None = None,
) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Apply the shared disclosure rule to canonical elaborated digests only."""
    _offline()
    ok, _, details = audit_guard_menu_anti_disclosure(
        original, trap1, choices, eligible_match_indices=eligible_match_indices,
        trap_indices=trap_indices)
    if not ok:
        raise ValueError("EXC_MENU_LEAKAGE")
    return tuple(details["signatures"])


@dataclass(frozen=True)
class M3Client:
    """Freeze only the base cut and client template, with sites in single or (A, B) order."""

    name: str
    target: str
    expected_type_digest: str
    prelude_decls: str
    arguments: tuple[str, ...]
    finish: str
    intro: str = ""

    def __post_init__(self):
        _offline()
        kernel._name(self.name)
        if not self.expected_type_digest or not isinstance(self.arguments, tuple):
            raise ValueError("Missing frozen client identity")
        if re.search(r"\bm3_decl_(?:P\d{3}_[HL]|S\d{3}_[ABC])\b", self.prelude_decls):
            raise ValueError("Client base cut already contains a repair")

    def _scripts(self, repairs: tuple[str, ...]):
        labels = ("viaRepair",) if len(repairs) == 1 else ("viaRepair_A", "viaRepair_B")
        sites = [f"have {label} := @{name} {args}" for label, name, args in
                 zip(labels, repairs, self.arguments, strict=True)]
        finish = _tactics(self.finish)

        def body(uses):
            return "\n".join(s for s in (self.intro, *uses, finish) if s)

        controls = []
        # Delete B first in the conjunctive case. Single routes also get a True stub.
        for index, stub in ([(0, False), (0, True)] if len(sites) == 1 else [(1, False), (0, False)]):
            label = labels[index]
            modified = sites.copy()
            modified[index] = f"have {label} := True.intro" if stub else ""
            disabled = body(modified)
            refs = list(re.finditer(rf"\b{label}\b", finish))
            if len(refs) != 1:
                raise ValueError("Expected one designated reference in the route finish")
            line = 1 + disabled.count("\n") - finish[refs[0].start():].count("\n")
            kind = ("stub" if stub else "removed") if len(sites) == 1 else label[-1]
            # Lean reports an unknown identifier at the token, but a failed
            # 'exact' True stub at the start of that tactic.
            source = indent(_tactics(disabled), "  ").split("\n")[line-1]
            offset = source.index(label)
            left = len(source) - len(source.lstrip()) if stub else offset
            controls.append((kind, disabled, (line, line, left, offset + len(label)), (label,)))
        return body(sites), controls


@dataclass(frozen=True)
class M3Admission:
    """Evaluator-side inputs for one fork. Type and instance parameters precede values."""

    header: str
    world_id: str
    decl_name: str
    original_names: tuple[str, ...]
    variables: tuple[tuple[str, str], ...]
    premises: tuple[str, ...]
    conclusion: str
    original_guard: str
    inhabit_tactics: str
    separation_proof: str
    negative_witness: tuple[str, ...]
    positive_witnesses: tuple[tuple[str, ...], ...]
    refutation: RefutationRecord
    refutation_proof: str
    clients: tuple[M3Client, ...]
    prelude_decls: str = ""
    parameters: str = ""
    parameter_args: tuple[str, ...] = ()
    domain_proof: str = "intros; exact Iff.rfl"
    domain_mode: DomainContractMode = DomainContractMode.EXACT_RECOVERY
    family_coverage: tuple[str, str] | None = None
    negative_proof: str = "decide +kernel"
    positive_proofs: tuple[str, ...] = ("decide +kernel",) * 3
    prior_artifact: CertifiedArtifact | None = None

    def __post_init__(self):
        _offline()
        _cut(self.header, self.prelude_decls)
        _names(self.original_names)
        if (not re.fullmatch(r"m3_decl_(?:P\d{3}_[HL]|S\d{3}_[ABC])", self.decl_name)
                or not self.world_id or not self.original_names or not self.premises
                or not self.variables or not self.original_guard
                or bool(self.parameters) != bool(self.parameter_args)
                or len(dict(self.variables)) != len(self.variables)
                or any(not kernel._IDENTIFIER.fullmatch(n) for n, _ in self.variables)):
            raise ValueError("Incomplete M3 declaration")
        if (len(self.positive_witnesses) != 3 or len(set(self.positive_witnesses)) != 3
                or len(self.positive_proofs) != 3
                or any(len(w) != len(self.variables) for w in
                       (*self.positive_witnesses, self.negative_witness))):
            raise ValueError("Expected three distinct positive witnesses and one negative")
        ref = self.refutation
        if ((ref.world_id, ref.decl_name, ref.decl_version) !=
                (self.world_id, self.decl_name, "deleted-v0")
                or ref.level_scope == LevelScope.SPECIALIZED_ZERO):
            raise ValueError("Wrong deleted target or level scope")
        if (len(self.clients) != 2 or len({c.name for c in self.clients}) != 2
                or any(len(c.arguments) != 1 + int(self.prior_artifact is not None)
                       for c in self.clients)):
            raise ValueError("Expected two mandatory clients with matching use sites")
        if self.prior_artifact is not None and (
                not self.decl_name.endswith("_B")
                or self.prior_artifact.decl_name != self.decl_name[:-1] + "A"):
            raise ValueError("Regime 2 requires A and B from the same family")

    def _binders(self) -> str:
        return " ".join(f"({n} : {ty})" for n, ty in self.variables)

    def _concrete(self, expr: str, point: tuple[str, ...] | None = None,
                  earlier: tuple[tuple[str, ...], ...] = ()) -> tuple[str, str]:
        """Specialize only concrete checks. Lean infers the universe at each application."""
        declarations = [self.prelude_decls]

        def specialize(term):
            if not self.parameters:
                return term
            # A local lambda with a fixed universe u cannot be applied to Nat.
            # Abstract over the original telescope in a replayed declaration first.
            name = f"_root_.M3At{len(declarations)}"
            declarations.append(f"noncomputable abbrev {name} {self.parameters} := {term}")
            args = " ".join(f"({v})" for v in self.parameter_args)
            return f"(@{name} {args})"

        def apply(fn, values):
            return f"(({fn}) " + " ".join(f"({v})" for v in values) + ")"

        if point is None:
            target = specialize(f"∃ {self._binders()}, {expr}")
            return "\n".join(declarations), target

        pred = specialize(f"fun {self._binders()} => {expr}")
        parts = [apply(pred, point)]
        # Prove value distinctness in the same Lean invocation, on the elaborated
        # coordinates. Distinct spellings or tuple hashes alone are insufficient.
        if earlier:
            projections = [specialize(f"fun {self._binders()} => {n}") for n, _ in self.variables]
            for prev in earlier:
                differences = [f"({apply(f, point)} ≠ {apply(f, prev)})" for f in projections]
                parts.append("(" + " ∨ ".join(differences) + ")")
        return "\n".join(declarations), " ∧ ".join(parts)


def _premise_probes(task: M3Admission, prefix: str) -> tuple[str, str]:
    """V2's audit_premise_status with coverage folded into the inhabitance op."""
    base = _cut(task.header, task.prelude_decls)
    base += kernel._expected("M14Tagged", prefix + f"BprrV2.ConclTag ({task.conclusion})")
    base += kernel._expected("M14Prefix", prefix + "False")
    base += kernel._expected("M14Conclusion", prefix + f"({task.conclusion})")
    base += "#bprrCheckBoundary M14Tagged M14Prefix M14Conclusion\n"

    def probe(target: str, proof: str) -> str:
        return (base + kernel._expected("M14Goal", target) + kernel._prove("M14Goal", proof)
                + "#bprrCheckPos M14Goal M14Certificate\n")

    inhabited = "bprrInhabitTarget% M14Tagged"
    body = task.inhabit_tactics
    if task.family_coverage is not None:
        coverage, coverage_proof = task.family_coverage
        inhabited = f"({inhabited}) ∧ ({coverage})"
        body = "constructor\n· " + indent(_tactics(body), "  ").lstrip()
        body += "\n· " + indent(_tactics(coverage_proof), "  ").lstrip()
    return (probe("bprrVacuityTarget% M14Tagged", "intros; contradiction"),
            probe(inhabited, body))


def _private_v2_replay(source: str, seconds: float) -> dict:
    """Use V2 certificates for L2/L4 but retain the process evidence V2's _check drops."""
    nonce = secrets.token_hex(16)
    source = source.replace("#bprrBegin\n", f'#bprrBegin\n#bprrNonce "{nonce}"\n', 1)
    result = kernel._run(source, seconds)
    prefixes = ("BPRR_TARGET_JSON: ", "BPRR_BOUNDARY_JSON: ", "BPRR_REPLAY_JSON: ")
    errors = _strip_authenticated(result.stderr, prefixes, nonce)
    if result.ok:
        receipt = kernel._receipt(result, nonce)
        if _diagnostic_evidence(result.stdout, errors) == "lean_infra_error":
            receipt = _process_failure(replace(result, stderr=errors), nonce)
        elif not receipt["ok"] and errors.strip():
            receipt.update(exit_code=result.code,
                           diagnostic="\n".join(filter(None, (result.stdout, errors))))
    else:
        receipt = _process_failure(replace(result, stderr=errors), nonce)
    if "#bprrCheckBoundary " in source:
        boundary = kernel._authenticated(result.stderr, "BPRR_BOUNDARY_JSON: ", nonce)
        receipt["boundary_is_prop"] = boundary.get("is_prop") if boundary else None
        if (type(receipt["boundary_is_prop"]) is not bool
                and not receipt["timed_out"] and not lean_infra_error(receipt)):
            receipt.update(ok=False, reason="unknown_scope")
    return receipt


def verify_m3_16op_admission(
    task: M3Admission, *, family_orig_names: Sequence[str], guard: str, proof_body: str,
    timeout: float = 25.0,
    remaining_budget_sec: Callable[[], float] | None = None,
    installed_artifacts: Mapping[str, M3InstalledRepair] | None = None,
) -> dict:
    """Reserve 16 checks. Guard is the evaluator's frozen menu expansion.

    Only proof_body is submitted text. The evaluator supplies the selected
    guard, canonical witnesses and two client templates. For Regime 2, supply
    A's installed_repair from its completed admission under its exact name.
    """
    _offline()
    _helper_hashes()
    originals = _names(family_orig_names)
    if (originals != _names(task.original_names)
            or len(originals) != (2 if task.decl_name.startswith("m3_decl_P") else 3)):
        raise ValueError("Incomplete family originals")
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("Expected a positive finite per-check timeout")
    prior = task.prior_artifact
    installed = {} if installed_artifacts is None else installed_artifacts
    if (not isinstance(installed, Mapping)
            or installed.keys() != ({prior.decl_name} if prior else set())):
        raise ValueError("Unexpected installed repair roles")
    repairs = []
    if prior is not None:
        partner = installed[prior.decl_name]
        if (not isinstance(partner, M3InstalledRepair) or prior.world_id != task.world_id
                or partner.artifact.artifact_id != prior.artifact_id):
            raise ValueError("Installed artifact identity mismatch")
        repairs.append(partner)
    deadline = monotonic() + 600.0
    ops = []
    clients = []
    repair = None
    replacement = None

    def budget():
        left = deadline - monotonic()
        if remaining_budget_sec is not None:
            remaining = remaining_budget_sec()
            if not isfinite(remaining):
                return 0.0
            left = min(left, remaining)
        return max(0.0, min(25.0, timeout, left))

    def record(layer, receipt):
        ops.append(dict(op=len(ops) + 1, layer=layer, receipt=receipt))

    def finish(reason, layer=None):
        infra_error = any(lean_infra_error(op["receipt"]) for op in ops)
        if infra_error:
            reason = "lean_infra_error"
        ok = reason == "ADMITTED" and len(ops) == 16
        return dict(ok=ok, reason=reason, infra_error=infra_error,
                    layer="ADMITTED" if ok else layer or ops[-1]["layer"],
                    lean_ops=16, actual_lean_checks=sum(
                        op["receipt"]["reason"] not in {
                            "invalid_source", "budget_exhausted", "env_digest_mismatch"}
                        for op in ops), operations=tuple(ops), replacement=repair if ok else None,
                    installed_repair=replacement if ok else None,
                    clients=tuple(clients) if ok else (), fixture_origin=FIXTURE_ORIGIN)

    def run(layer, action):
        seconds = budget()
        if seconds <= 0:
            result = kernel._rejected("budget_exhausted")
        else:
            result = action(seconds)
        record(layer, result)
        return result

    def certify(layer, target, body, **options):
        def check(seconds):
            _, art, receipt = verify_m3_positive_multi(
                task.header, target, body, timeout=seconds, world_id=task.world_id, **options)
            return dict(receipt, artifact=art)
        result = run(layer, check)
        return result.get("artifact") if result.get("is_prop") is True else None

    def concrete(layer, proposition, body, point=None, earlier=()):
        cut, target = task._concrete(proposition, point, earlier)
        return certify(layer, target, body, prelude_decls=cut)

    # Ops 1-2. The boundary command is part of each audit, never a third check.
    binders = (task.parameters + " " + task._binders()).strip()
    prefix = f"∀ {binders}, " + "".join(f"({p}) → " for p in task.premises)
    proposed = prefix + f"({guard}) → "
    vac, inhab = _premise_probes(task, proposed)
    audit = run("L2.boundary", lambda t: _private_v2_replay(vac, t))
    if audit.get("boundary_is_prop") is not True or audit["reason"] != "lean_rejected":
        return finish("invalid_boundary_or_vacuous")
    audit = run("L2.inhabitance", lambda t: _private_v2_replay(inhab, t))
    if not audit["ok"] or audit.get("boundary_is_prop") is not True:
        return finish("unproved_inhabitance")

    # Ops 3-4. Separate the literal conclusion, then certify the named repair.
    separated = f"({guard}) ∧ ¬ ({task.conclusion})"
    if not concrete("L1.separation", separated, task.separation_proof):
        return finish("unproved_separation")
    repair = certify("L3", proposed + task.conclusion, proof_body, decl_name=task.decl_name,
                     prelude_decls=task.prelude_decls, family_orig_names=originals)
    l3 = ops[-1]["receipt"]
    if repair is None:
        if l3["reason"] == "lean_rejected":
            return dict(finish("lean_rejected"), timed_out=l3["timed_out"])
        return finish("repair_rejected")
    replacement = M3InstalledRepair(repair, l3["stored_target"], l3["stored_term"])
    repairs.append(replacement)

    # Ops 5-10. The third distinct certified positive has no interiority condition.
    h = " ∧ ".join(f"({p})" for p in task.premises)
    revised = f"({h}) ∧ ({guard})"
    original = f"({h}) ∧ ({task.original_guard})"
    if task.domain_mode != DomainContractMode.EXACT_RECOVERY:
        return finish("invalid_domain_mode", "L4.domain")
    if not certify("L4.domain", f"∀ {binders}, ({revised}) ↔ ({original})", task.domain_proof,
                   prelude_decls=task.prelude_decls):
        return finish("domain_mismatch")
    negative = f"({h}) ∧ ¬ ({task.conclusion}) ∧ ¬ ({revised})"
    if not concrete("L4.negative", negative, task.negative_proof, task.negative_witness):
        return finish("invalid_negative_witness")

    def refute(seconds):
        # V2's full-scope whole-statement challenge, with the raw exit checked above.
        try:
            source = _cut(task.header, task.prelude_decls) + f"#bprrFresh {kernel._name(task.decl_name)}\n"
            source += kernel._expected("M14Goal", prefix + task.conclusion)
            source += kernel._expected("M14Claim", "bprrRefuteTarget% M14Goal full")
            source += kernel._prove("M14Claim", task.refutation_proof)
            source += "#bprrCheckRefute M14Goal M14Certificate full\n"
        except ValueError as exc:
            return kernel._rejected("invalid_source", str(exc))
        receipt = _private_v2_replay(source, seconds)
        ref = None
        if receipt["ok"]:
            term = receipt["checked_term_digest"]
            identity = (task.world_id, task.decl_name, "deleted-v0")
            env = kernel._environment_digest(task.header, task.prelude_decls)
            ref = RefutationRecord(kernel._digest([*identity, term, env, None]), *identity,
                                   receipt["target_digest"], receipt["level_scope"],
                                   receipt["axioms"], None, term)
        return dict(receipt, refutation=ref)

    ref = run("L4.refutation", refute).get("refutation")
    if (not ref or ref.target_digest != task.refutation.target_digest
            or ref.level_scope != task.refutation.level_scope):
        return finish("refutation_mismatch")
    for i, body in enumerate(task.positive_proofs):
        if not concrete(f"L4.positive_{i+1}", revised, body, task.positive_witnesses[i],
                        task.positive_witnesses[:i]):
            return finish("invalid_positive_witness")

    # Ops 11-16. Instantiate each distinct predecessor cut once. No proof text
    # from L3 crosses into the clients or either of their disabled controls.
    required = {r.artifact.decl_name: r.artifact for r in repairs}
    expected_ids = {task.decl_name: repair.artifact_id}
    if prior is not None:
        expected_ids[prior.decl_name] = prior.artifact_id
    cuts = {}
    for client in task.clients:
        if client.prelude_decls not in cuts:
            cut = M3LiveCut(client.prelude_decls, tuple(repairs))
            cuts[client.prelude_decls] = (cut, m3_env_digest(task.header, cut))
        cut, expected_live_env_digest = cuts[client.prelude_decls]
        live, controls = client._scripts(tuple(required))
        art = certify("L5.live", client.target, live, decl_name=client.name,
                      decl_version="client-v1", prelude_decls=cut,
                      repair_names=tuple(required), family_orig_names=originals)
        receipt = ops[-1]["receipt"]
        if ("BPRR_M3_LEAKED_ORIGINAL" in receipt.get("diagnostic", "")
                or art and not l5_quarantine_verified(receipt, originals)):
            return finish("BPRR_M3_LEAKED_ORIGINAL")
        bound, reason, details = verify_m3_artifact_binding(
            receipt, expected_client_type_digest=client.expected_type_digest,
            expected_live_env_digest=expected_live_env_digest, required_artifacts=required,
            expected_world_id=task.world_id, expected_role_artifact_ids=expected_ids)
        if not bound or not art:
            return finish(reason if not bound else "non_prop_client")
        receipt["bound_artifact_ids"] = details
        for kind, body, span, tokens in controls:
            def disable(seconds):
                return verify_m3_disabled_control(
                    task.header, cut, client_target=client.target, disabled_proof_body=body,
                    family_orig_names=originals,
                    expected_live_env_digest=expected_live_env_digest,
                    edited_span=span, expected_site_tokens=tokens, timeout=seconds)
            control = run("L5.disabled_" + kind, disable)
            if not control["ok"] or not l5_quarantine_verified(control, originals):
                return finish("invalid_disabled_control")
        clients.append(art)
    return finish("ADMITTED")
