"""Verify candidate tactics against the unchanged ProofNet declaration."""

import os
import re
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from textwrap import dedent, indent

from . import lean_box

LEAN_ENV = Path(__file__).resolve().parents[1] / "_custodian_staging" / "lean_env"
_SORRY_WARNING = "declaration uses 'sorry'"
PROCESS_FAILURE = re.compile(
    r"^(?:bwrap: |PANIC at |Stack overflow detected|Segmentation fault|Killed$|"
    r"uncaught exception:|libc\+\+abi:|.*: error while loading shared libraries:)", re.M
)
_PLACEHOLDER = re.compile(r":=\s*(?P<proof>(?:by\s+)?sorry)(?=\s*\Z)")
_LEXEME = re.compile(r'"(?:[^"\\]|\\[\s\S])*"|«[^»]*»|--[^\n]*|/-|-/')
_BLOCK_COMMENT = re.compile(r"/-|-/")
_FORBIDDEN = re.compile(
    r"(?<![\w'])"
    r"(?:sorry|admit|axiom|constant|opaque|unsafe|implemented_by|native_decide|"
    r"sorryAx|ofReduceBool|set_option|end|namespace|run_tac|run_elab|run_meta|"
    r"run_cmd|elab|macro)(?![\w'])|eval%|#"
)
_COMMAND = re.compile(
    r"(?<![\w'.])(?:theorem|lemma|def|abbrev|example|instance|class|structure|"
    r"inductive|syntax|macro_rules|elab_rules|initialize|builtin_initialize|"
    r"declare_syntax_cat|attribute|variable|universe|section|mutual|import|"
    r"notation|infixl?|infixr|prefix|postfix|export|include|omit|register_option|"
    r"register_builtin_option|init_quot)(?![\w'])"
)
_DIAGNOSTIC = re.compile(
    r"(?m)^(?:(?P<source>[^\n]+?):(?P<line>\d+):(?P<col>\d+): )?"
    r"(?P<severity>error|warning|info):[ \t]*(?P<message>[^\n]*)"
)


@dataclass
class LeanVerifyResult:
    proved: bool
    timed_out: bool
    errors: list[dict]
    verified_have_count: int
    raw_output: str
    verified_prefix: str = ""


def mask_proof_text(source: str, *, literals: bool = True) -> str:
    """Mask Lean comments and optionally quoted text, retaining source coordinates."""
    masked = list(source)
    cursor = 0
    while match := _LEXEME.search(source, cursor):
        cursor = match.end()
        if match[0] == "/-":
            depth = 1
            while depth:
                marker = _BLOCK_COMMENT.search(source, cursor)
                if marker is None:
                    raise ValueError("unterminated block comment")
                cursor = marker.end()
                depth += 1 if marker[0] == "/-" else -1
        elif match[0] == "-/" or (not literals and not match[0].startswith("--")):
            continue
        masked[match.start():cursor] = [
            "\n" if char == "\n" else " " for char in source[match.start():cursor]
        ]
    return "".join(masked)


def validate_proof_body(proof_body: str) -> None:
    """Reject placeholders, command escapes, and direct tactic metaprogramming."""
    code = mask_proof_text(proof_body, literals=False)
    if not code.strip():
        raise ValueError("empty tactic proof")
    forbidden = _FORBIDDEN.search(code)
    if forbidden:
        raise ValueError(f"forbidden proof token: {forbidden[0]}")
    # Quoted text is irrelevant to declaration detection.
    code = mask_proof_text(code)
    command = _COMMAND.search(code) or re.search(
        r"(?m)^[ \t]*(?:where\b|open\b(?![^\n]*\bin\b))", code
    )
    if command:
        raise ValueError(f"forbidden proof command: {command[0].strip()}")


def _error(line: int | None, col: int | None, message: str, category: str = "other") -> dict:
    categories = (
        ("unknown_ident", r"unknown (?:identifier|constant|theorem|lemma)|invalid field .*environment does not contain"),
        ("timeout", r"\btimeout\b|maximum number of heartbeats"),
        ("unsolved_goals", r"unsolved goals?"),
        ("type_mismatch", r"type mismatch|failed to synthesize"),
        ("syntax", r"unexpected token|expected (?:token|command)|unknown tactic|unterminated"),
        ("tactic_failed", r"tactic .*failed|no goals to be solved|could not prove|made no progress"),
    )
    if category == "other":
        headline = message.partition("\n")[0]
        category = next((name for name, pattern in categories if re.search(pattern, headline, re.I)), category)
    goal = re.search(r"(?m)^[ \t]*⊢.*(?:\n[ \t]+[^\n]+)*", message)
    return {"line": line, "col": col, "category": category, "message": message,
            "unsolved_goal_snippet": goal[0].strip()[:400] if goal else ""}


def _clip(output: str) -> str:
    marker = "\n… [clipped]"
    return output if len(output) <= 2500 else output[:2500 - len(marker)].rstrip() + marker


def _run_lean(
    source: str, timeout: float, *, allow_sorry: bool = False, body: str = "", start_line: int = 0
) -> LeanVerifyResult:
    path = None
    expired = False
    try:
        with NamedTemporaryFile(mode="w", dir="/tmp", encoding="utf-8",
                                suffix=".lean", prefix="b2_", delete=False) as handle:
            path = Path(handle.name)
            handle.write(source)
        command, cwd, env = lean_box.command(path, LEAN_ENV)
        with subprocess.Popen(
            command, cwd=cwd, start_new_session=True, stdin=subprocess.DEVNULL, close_fds=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", env=env,
        ) as process:
            try:
                output, _ = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                expired = True
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                # communicate returns the complete buffered output. Parse it before
                # clipping: a prior infrastructure error must still halt this turn.
                output, _ = process.communicate()
    finally:
        if path is not None:
            path.unlink(missing_ok=True)

    diagnostics = list(_DIAGNOSTIC.finditer(output))
    errors = []
    warnings = []
    for index, diagnostic in enumerate(diagnostics):
        stop = diagnostics[index + 1].start() if index + 1 < len(diagnostics) else len(output)
        message = output[diagnostic.start("message"):stop].rstrip()
        if diagnostic["severity"] == "warning":
            warnings.append(diagnostic["message"].rstrip())
        elif diagnostic["severity"] == "error":
            if diagnostic["source"] and diagnostic["source"] != str(path):
                # An error in another file is not a diagnosis of the generated proof.
                errors.append(_error(None, None, "External Lean diagnostic: " +
                                     diagnostic["source"] + ": " + message, "infrastructure"))
                continue
            line, col = (int(diagnostic[name]) if diagnostic[name] else None for name in ("line", "col"))
            errors.append(_error(line, col, message))
    if (expired or process.returncode) and (failure := PROCESS_FAILURE.search(output)):
        errors.append(_error(None, None, failure.group(0), "infrastructure"))
    # Lean uses status 1 for source diagnostics. Preserve abnormal process exits
    # even when a previous source diagnostic is also present.
    if expired:
        message = f"Lean exceeded its {timeout:g}s timeout"
        errors.append(_error(None, None, message, "timeout"))
        output = f"{message}\n{output}"
    elif process.returncode and (process.returncode != 1 or not errors):
        errors.append(_error(None, None, f"Lean exited with status {process.returncode}"))
    timed_out = any(error["category"] == "timeout" for error in errors)
    rejected_warning = any((warning == _SORRY_WARNING) != allow_sorry for warning in warnings)
    proved = process.returncode == 0 and not errors and not rejected_warning
    result = LeanVerifyResult(proved, timed_out, errors, 0, _clip(output.replace(str(path), "<proof>")))
    if body and not rejected_warning:
        result.verified_have_count, result.verified_prefix = _verified_prefix(body, start_line, result)
    return result


def _verified_prefix(body: str, start_line: int, result: LeanVerifyResult) -> tuple[int, str]:
    if result.timed_out or any(error["line"] is None for error in result.errors):
        return 0, ""
    # Lean locates final unsolved goals at the opening `by`, after all tactics ran.
    error_lines = [
        error["line"] for error in result.errors
        if error["line"] >= start_line or error["category"] != "unsolved_goals"
    ]
    lines = body.split("\n")
    stop = min(error_lines, default=start_line + len(lines)) - start_line
    nonblank = [(index, line) for index, line in enumerate(mask_proof_text(body).split("\n"))
                if line.strip()]
    root_indent = min((len(line) - len(line.lstrip()) for _, line in nonblank), default=0)
    roots = [(index, line[root_indent:]) for index, line in nonblank
             if not line[root_indent].isspace()]
    have_count, prefix_end = 0, 0
    for (_, line), (next_index, _) in zip(roots, roots[1:] + [(len(lines), "")]):
        if next_index > stop:
            break
        if re.match(r"have(?:\s|$)", line):
            have_count += 1
            prefix_end = next_index
    return have_count, "\n".join(lines[:prefix_end]).rstrip()


def verify_proof(header: str, formal_statement: str, proof_body: str, *, timeout: float = 35) -> LeanVerifyResult:
    """Replace only the trailing placeholder and invoke Lean in the staged environment."""
    body = dedent(proof_body).strip("\n")
    try:
        validate_proof_body(body)
        placeholder = _PLACEHOLDER.search(mask_proof_text(formal_statement))
        if placeholder is None:
            raise ValueError("formal statement lacks a trailing sorry proof")
    except ValueError as exc:
        message = str(exc)
        return LeanVerifyResult(False, False, [_error(None, None, message, "syntax")], 0, message)

    start, end = placeholder.span("proof")
    prefix = f"{header}\n\n{formal_statement[:start]}by\n"
    source = prefix + indent(body, "  ") + formal_statement[end:] + "\n"
    return _run_lean(source, timeout, body=body, start_line=prefix.count("\n") + 1)


def typecheck_statement(header: str, formal_statement: str, *, timeout: float = 35) -> LeanVerifyResult:
    """Check the benchmark declaration as provided, permitting its sorry warning."""
    return _run_lean(f"{header}\n\n{formal_statement}\n", timeout, allow_sorry=True)
