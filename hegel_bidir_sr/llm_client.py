"""Bounded proposal generation with a durable, per-attempt call ledger."""

import json
import re
import subprocess
import time

from .evaluator import compile_expression

COMMAND = [
    "codex", "exec", "--sandbox", "read-only", "--skip-git-repo-check", "--json",
    "-m", "gpt-6.3-astra", "-c", 'model_reasoning_effort="low"', "-",
]
TOKENS = ("input_tokens", "cached_input_tokens", "output_tokens")
SAFE_ITEM_TYPES = {"agent_message", "reasoning", "error"}
TOOL_TYPES = {"command_execution", "file_change", "mcp_tool_call", "web_search",
              "collab_tool_call", "dynamic_tool_call"}
MAX_PROMPT_CHARS = 3000
MAX_EXPR_CHARS = 150
REPAIR_RESERVE = 130


def repair_prompt(prompt, parse_error):
    """Prefix the original request with the most recent error on a single line."""
    clean_err = " ".join(parse_error.split())
    prefix = f"Repair ({clean_err[:65]}). Follow exact JSON schema & expression grammar.\n"
    return (prefix + prompt)[:MAX_PROMPT_CHARS]


def parse_candidates(text, n_vars):
    """Require exactly three compilable proposals, even for fenced responses."""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        block = re.search(r"\{.*\}", text, re.S)
        if block is None:
            raise ValueError("Missing JSON object") from None
        obj = json.loads(block.group())
    if not isinstance(obj, dict) or set(obj) != {"candidates"}:
        raise ValueError("Expected a candidates object")
    items = obj["candidates"]
    if not isinstance(items, list) or len(items) != 3:
        raise ValueError("Expected three proposals")
    for item in items:
        if (not isinstance(item, dict) or set(item) != {"expr", "rationale"}
                or not all(isinstance(v, str) for v in item.values())):
            raise ValueError("Expected expression and rationale strings")
        expr = item["expr"].strip()
        if len(expr) > MAX_EXPR_CHARS:
            raise ValueError("Expression too long for feedback")
        compile_expression(expr, n_vars)
        item["expr"] = expr
    if len({item["expr"].replace(" ", "") for item in items}) != 3:
        raise ValueError("Duplicate proposal")
    return items


def parse_codex_events(stdout):
    """Collect usage even when the response must be rejected."""
    message = ""
    activity = False
    error = None
    usages = []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            event = None
        if not isinstance(event, dict):
            error = "Malformed CLI event"
            continue
        event_type = event.get("type")
        item = event.get("item", event)
        kind = item.get("type") if isinstance(item, dict) else None
        if isinstance(event_type, str) and event_type.startswith("item."):
            if not isinstance(kind, str) or kind not in SAFE_ITEM_TYPES:
                activity = True
        if not isinstance(item, dict):
            error = "Malformed CLI item"
            continue
        if not isinstance(kind, str):
            error = "Missing event type"
            continue
        if kind in TOOL_TYPES or (isinstance(event_type, str) and event_type in TOOL_TYPES):
            activity = True
        if kind == "agent_message" and event_type in ("item.completed", "agent_message"):
            message = item.get("text", "")
        if event_type == "turn.completed":
            usages.append(event.get("usage"))
        if event_type == "turn.failed":
            error = "CLI turn failed"
    valid = [u for u in usages if isinstance(u, dict)
             and all(type(u.get(k)) is int and u[k] >= 0 for k in TOKENS)]
    if not valid or len(valid) != len(usages):
        error = error or "Missing token usage"
    elif len(valid) > 1:
        error = "Unexpected multiple turns"
    return {"raw_response": message, "tool_activity": activity, "error": error,
            **{k: sum(u[k] for u in valid) if valid else None for k in TOKENS}}


def _mock_response(prompt, n_vars, turn_idx):
    """Cycle through generic shapes. Only visible prior hints influence the menu."""
    z = "x1" if n_vars > 1 else "x0**2"
    motifs = [
        "c0+c1*x0", f"c0*x0*{z}", "c0*x0/(1+abs(x0))", "c0*tanh(x0)",
        "c0*exp(-abs(x0))", "c0*sin(x0)", "c0*exp(-x0**2)", "c0*abs(x0)**1.5",
        "c0*log(1+abs(x0))", f"c0*(1+x0)*(1+{z})", "c0*x0**3", "c0/(1+abs(x0))",
    ]
    hints = re.findall(r"^M(\d\d)_\w+ trust=", prompt, re.M)
    motif = motifs[int(hints[0]) - 1] if hints else "c0*cos(x0)"
    rational = f"c0+c1*x0/(1+0.01*abs(x0))+c2*{z}"
    polynomial = ("c0+c1*x0+c2*x1+c3*x0**2+c4*x0*x1+c5*x1**2" if n_vars > 1
                  else "c0+c1*x0+c2*x0**2+c3*x0**3+c4*x0**4")
    menu = [
        ("c0+100*x0**6", "c0/(x0-x0)", "c0+c1*x0"),
        (rational, motif, "c0+exp(x0**2)"),
        (f"c0+c1*x0+c2*{z}", motif + "+100*x0**5", "c0+log(-abs(x0))"),
        (f"c0+c1*x0+c2*{z}+c3*x0*{z}", motif, "c0+1e5"),
        (polynomial, "c0+sin(x0)", motif + "+x0**6"),
    ]
    expressions = menu[turn_idx % len(menu)]
    return json.dumps({"candidates": [
        {"expr": expr, "rationale": reason} for expr, reason in zip(
            expressions, ("Test curvature", "Test an alternate shape", "Check scale sensitivity")
        )]})


def _request(prompt, n_vars, turn_idx, mock):
    if mock:
        return {"raw_response": _mock_response(prompt, n_vars, turn_idx),
                "tool_activity": False, "error": None, **dict.fromkeys(TOKENS, 0)}
    # Keep workspace instructions, filenames and data out of the model's context.
    try:
        proc = subprocess.run(COMMAND, input=prompt, timeout=120, capture_output=True,
                              text=True, cwd="/")
    except (OSError, subprocess.TimeoutExpired) as exc:
        stdout = getattr(exc, "stdout", None) or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        return {**parse_codex_events(stdout), "error": str(exc)}
    result = parse_codex_events(proc.stdout)
    if proc.returncode:
        result["error"] = f"CLI exit {proc.returncode}: {proc.stderr}"
    return result


def propose(prompt, n_vars, turn_idx, *, mock=False, attempts=None, checkpoint=None,
            max_retries=2):
    """Reuse recorded attempts after interruption. Only syntax errors allow retries."""
    if not 0 <= max_retries <= 2 or len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError("Invalid retry or prompt budget")
    if attempts is None:
        attempts = []
    for i in range(max_retries + 1):
        request = prompt if i == 0 else repair_prompt(prompt, attempts[i - 1]["parse_error"])
        if i == len(attempts):
            call = {"attempt": i + 1, "prompt": request, "prompt_chars": len(request),
                    "status": "pending"}
            attempts.append(call)
            if checkpoint:
                checkpoint()
            start = time.perf_counter()
            call.update(_request(request, n_vars, turn_idx, mock))
            call["latency_ms"] = (time.perf_counter() - start) * 1000
            call["status"] = "rejected" if call["error"] or call["tool_activity"] else "received"
            if checkpoint:
                checkpoint()
        call = attempts[i]
        if call["prompt"] != request or call["status"] == "pending":
            raise RuntimeError("Unresolved attempt in ledger. Cannot safely repeat this call.")
        if call["tool_activity"]:
            raise RuntimeError("Tool activity detected. Proposal rejected.")
        if call["error"]:
            raise RuntimeError(call["error"])
        try:
            candidates = parse_candidates(call["raw_response"], n_vars)
        except (ValueError, SyntaxError, RecursionError, TypeError) as exc:
            call.update(status="syntax_error", parse_error=str(exc))
            if checkpoint:
                checkpoint()
            continue
        call["status"] = "accepted"
        if checkpoint:
            checkpoint()
        return candidates, attempts
    raise ValueError("Syntax repair budget exhausted")
