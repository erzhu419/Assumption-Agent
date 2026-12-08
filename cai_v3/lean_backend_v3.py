"""Header-scoped Lean reflection and receipt-aware persistent verification."""
from __future__ import annotations

import copy
import json
import os
import queue
import re
import select
import subprocess
import threading
import time
from functools import lru_cache

from cai_v2 import lean_backend as v2
from cai_v2.lean_backend import (
    ALLOWED_TRUST_AXIOMS, build_header,
    compute_env_hash, format_proved_theorem_decl,
    parse_file_preamble_and_theorems, parse_printed_axioms_at_line,
    select_safe_extra_imports, verify_module_leakage_and_eligibility,
)


def run_lean_json(code, timeout_s=2.5):
    if timeout_s >= .1:
        return v2.run_lean_json(code, timeout_s)
    # Honour a short remaining deadline even where the older subprocess API clamps it.
    start = time.perf_counter()
    try:
        proc = subprocess.run([v2.LEAN_BIN, "--json", "--stdin"], input=code, text=True,
                              capture_output=True, timeout=max(0., timeout_s))
    except subprocess.TimeoutExpired:
        return -1, [], "TIMEOUT", (time.perf_counter()-start)*1000, True
    diagnostics = []
    for line in proc.stdout.splitlines():
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and "data" in obj:
            diagnostics.append({"line": obj.get("pos", {}).get("line", -1),
                                "severity": obj.get("severity"), "data": obj["data"]})
    return proc.returncode, diagnostics, proc.stdout + proc.stderr, (time.perf_counter()-start)*1000, False


def certify_full_arm_replay(meta, extra_imports, accepted_pairs,
                            allowed_axioms=ALLOWED_TRUST_AXIOMS, timeout_s=60.):
    # v2 counts header entries when pinning subsequent receipts. Keep one physical
    # line per entry, including empty lines inside multiline scope declarations.
    normalized = dict(meta)
    normalized["preamble_decls"] = [
        line for declaration in meta.get("preamble_decls", ()) for line in declaration.split("\n")
    ]
    return v2.certify_full_arm_replay(normalized, extra_imports, accepted_pairs,
                                      allowed_axioms=allowed_axioms, timeout_s=timeout_s)


def _receipt_lines(code):
    return [(i, m[1]) for i, line in enumerate(code.splitlines(), 1)
            if (m := re.fullmatch(r"\s*#print\s+axioms\s+(\S+)\s*", line))]


def _missing_receipt(expected, diagnostics):
    return any(
        parse_printed_axioms_at_line(name, diagnostics, line)[2].startswith("missing")
        for line, name in expected
    )


class _LSPWorker(v2._LSPWorker):
    def _start(self):
        self._pending = bytearray()
        super()._start()

    def close(self):
        proc = self.proc
        super().close()
        if proc is not None:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    stream.close()

    def _read(self, timeout_s):
        """Preserve incomplete frames across bounded drain windows."""
        deadline = time.perf_counter() + timeout_s
        fd = self.proc.stdout.fileno()
        while True:
            split = self._pending.find(b"\r\n\r\n")
            if split >= 0:
                header = bytes(self._pending[:split])
                size = int(re.search(rb"(?im)^Content-Length:\s*(\d+)", header)[1])
                start = split + 4
                if len(self._pending) >= start + size:
                    message = json.loads(self._pending[start:start + size])
                    del self._pending[:start + size]
                    return message
            remaining = deadline - time.perf_counter()
            if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
                return None
            chunk = os.read(fd, 65536)
            if not chunk:
                return None
            self._pending.extend(chunk)

    def check_doc_structured(self, text, timeout_s=2.5):
        start = time.perf_counter()
        deadline = start + timeout_s
        expected = _receipt_lines(text)
        diags = []
        ack = False
        published = False
        try:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            self.ver += 1
            self.req_id += 1
            doc = {"uri": self.uri, "version": self.ver}
            if self.opened:
                self._send({"jsonrpc": "2.0", "method": "textDocument/didChange",
                            "params": {"textDocument": doc, "contentChanges": [{"text": text}]}})
            else:
                self._send({"jsonrpc": "2.0", "method": "textDocument/didOpen",
                            "params": {"textDocument": {**doc, "languageId": "lean4", "text": text}}})
                self.opened = True
            self._send({"jsonrpc": "2.0", "id": self.req_id,
                        "method": "textDocument/waitForDiagnostics", "params": doc})
            while time.perf_counter() < deadline:
                msg = self._read(deadline - time.perf_counter())
                if msg is None:
                    break
                if msg.get("method") == "textDocument/publishDiagnostics":
                    p = msg.get("params", {})
                    if p.get("uri") != self.uri or p.get("version") != self.ver:
                        continue
                    published = True
                    snapshot = [
                        {"line": d["range"]["start"]["line"] + 1,
                         "severity": {1: "error", 2: "warning", 3: "information"}.get(d.get("severity"), "hint"),
                         "data": d["message"]} for d in p.get("diagnostics", [])
                    ]
                    # Empty intermediate publications cannot erase the proof receipt.
                    if snapshot or not diags:
                        diags = snapshot
                elif msg.get("id") == self.req_id:
                    if "error" in msg:
                        return -1, [], str(msg["error"]), (time.perf_counter()-start)*1000, False
                    ack = True
                    deadline = min(deadline, time.perf_counter() + .250)
                if ack and published and (
                    any(d["severity"] == "error" for d in diags)
                    or (not _missing_receipt(expected, diags) and (diags or "trace_state" not in text))
                ):
                    break
        except (OSError, ValueError, KeyError) as exc:
            return -1, [], str(exc), (time.perf_counter()-start)*1000, True
        dt = (time.perf_counter()-start)*1000
        if not ack:
            return -1, [], "TIMEOUT", dt, True
        if not published and not expected:
            return -1, [], "LSP_MISSING_DIAGNOSTICS", dt, True
        out = "\n".join(
            ("info:\n" if d["severity"] == "information" else d["severity"] + ": ")
            + d["data"] for d in diags
        )
        return int(any(d["severity"] == "error" for d in diags)), diags, out, dt, False


class LeanVerifierBackendV3(v2.LeanVerifierBackend):
    def __init__(self, mode="persistent", n_workers=4):
        super().__init__("subprocess", n_workers)
        if mode not in ("persistent", "subprocess"):
            raise ValueError(f"Unknown backend mode: {mode}")
        self.mode = mode
        self._batch_deadline = float("inf")
        if mode == "persistent":
            self._pool = queue.Queue()
            for i in range(self.n_workers):
                worker = _LSPWorker(i)
                self._workers.append(worker)
                self._pool.put(worker)

    def check_tactic_verified(self, meta, extra_imports, row, tactic, proved_decls,
                              timeout_s=2.5, allowed_axioms=ALLOWED_TRUST_AXIOMS):
        section_vars = row.get("section_vars", ())
        decl = format_proved_theorem_decl(row["sig"], tactic, section_vars=section_vars)
        prefix = "\n".join(build_header(meta, extra_imports) + ["", *proved_decls, "", decl])
        receipt_line = prefix.count("\n") + 2
        code = f"{prefix}\n#print axioms {row['clean_name']}\n"
        rc, diags, out, dt, timed_out = self.eval_code_structured(code, timeout_s)
        if rc or timed_out:
            return False, dt, out, timed_out, []
        ok, axioms, reason = parse_printed_axioms_at_line(
            row["clean_name"], diags, receipt_line, allowed_axioms)
        if not ok:
            return False, dt, out + f"\nAXIOM_GATE_REJECT:{reason}", False, axioms
        # Prior declarations can emit the same branch marker. Only the successful
        # candidate's tactic lines can identify the branch executed for this theorem.
        tactic_end = receipt_line - 1 - int(bool(section_vars))
        tactic_begin = tactic_end + 1 - len(tactic.splitlines())
        current = [d["data"] for d in diags if d["severity"] == "information"
                   and (tactic_begin <= d["line"] <= tactic_end or d["line"] == receipt_line)]
        return True, dt, "\n".join(current), False, axioms

    def run_batch_with_ledger(self, meta, extra_imports, row, batch_items, proved_decls,
                              ledger, batch_idx, per_req_cap_s=2.5, allowed_axioms=ALLOWED_TRUST_AXIOMS):
        batch = copy.copy(self)
        batch._batch_deadline = ledger.t_start + ledger.wall_cap_s
        outputs = {}
        lock = threading.Lock()
        verify = batch.check_tactic_verified

        def capture(meta, imports, row, tactic, previous, **kwargs):
            result = verify(meta, imports, row, tactic, previous, **kwargs)
            if result[0]:
                with lock:
                    outputs[tactic] = result[2]
            return result

        batch.check_tactic_verified = capture
        winner, failures = super(LeanVerifierBackendV3, batch).run_batch_with_ledger(
            meta, extra_imports, row, batch_items, proved_decls, ledger, batch_idx,
            per_req_cap_s, allowed_axioms)
        if winner is not None:
            winner = dict(winner, verified_output=outputs[winner["tactic"]])
        return winner, failures

    def eval_code_structured(self, code, timeout_s=2.5):
        start = time.perf_counter()
        deadline = min(start + timeout_s, self._batch_deadline)
        remaining = deadline - start
        if remaining <= 0:
            return -1, [], "TIMEOUT", 0., True
        if self.mode == "persistent":
            try:
                worker = self._pool.get(timeout=remaining)
            except queue.Empty:
                return -1, [], "TIMEOUT", (time.perf_counter()-start)*1000, True
            try:
                result = worker.check_doc_structured(code, max(0., deadline-time.perf_counter()))
            finally:
                self._pool.put(worker)
            rc, diags, _, _, timed_out = result
            if rc or timed_out or not _missing_receipt(_receipt_lines(code), diags):
                if time.perf_counter() <= deadline:
                    return result
                return -1, [], "TIMEOUT", (time.perf_counter()-start)*1000, True
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return -1, [], "TIMEOUT", (time.perf_counter()-start)*1000, True
        rc, diags, out, _, timed_out = run_lean_json(code, timeout_s=remaining)
        dt = (time.perf_counter()-start)*1000
        if time.perf_counter() > deadline:
            return -1, [], "TIMEOUT", dt, True
        return rc, diags, out, dt, timed_out


LeanVerifierBackend = LeanVerifierBackendV3


_IDENT = r"[^\W\d][\w'!?]*"
_NAME = rf"{_IDENT}(?:\.{_IDENT})*"
_DECL = re.compile(
    rf"^(?P<attrs>(?:@\[[^\]]+\]\s*|(?:private|protected|noncomputable|unsafe)\s+)*)"
    rf"(?P<kind>def|abbrev|opaque|structure|class|inductive)\s+(?P<name>{_NAME})"
)


def _probe(header, commands):
    """Map each generated command to diagnostics from its exact source line."""
    lines = list(header)
    first_query_line = "\n".join(lines).count("\n") + 2
    positions = {}
    for name, command in commands.items():
        lines.append(command)
        first_query_line += command.count("\n")
        positions[first_query_line] = name
        first_query_line += 1
    if not positions:
        return {}
    _, diagnostics, _, _, timeout = run_lean_json("\n".join(lines) + "\n", timeout_s=12.)
    if timeout:
        raise RuntimeError("Lean reflection timed out")
    first = min(positions) - next(iter(commands.values())).count("\n")
    if any(d["severity"] == "error" and d["line"] < first for d in diagnostics):
        raise ValueError("Lean reflection header failed to elaborate")
    result = {}
    for d in diagnostics:
        name = positions.get(d["line"])
        if name is not None:
            result.setdefault(name, []).append(d)
    return result


@lru_cache(maxsize=16)
def _prints(header, names):
    commands = {
        n: "set_option pp.fullNames true in\nset_option pp.notation false in\n"
           f"set_option pp.fieldNotation false in\n#print {n}"
        for n in names
    }
    rows = _probe(header, commands)
    return {n: d["data"] for n, ds in rows.items()
            if all(item["severity"] != "error" for item in ds)
            for d in ds if d["severity"] == "information" and _DECL.match(d["data"])}


def _read_state(standard, raw, type_info):
    state = v2.parse_lean_goals(standard, type_info)
    raw_state = v2.parse_lean_goals(raw, type_info)
    locals_ = {n for n, _ in raw_state["hyps"]}
    def tokens(expr):
        return [n for n in re.findall(_NAME, expr) if n not in locals_
                and n not in v2.LANG_STOP_SYMS and not re.fullmatch(r"u_?\d+", n)]
    raw_goal = raw_state["goal"]
    goal_constants = list(dict.fromkeys(tokens(raw_goal)))
    constants = goal_constants + [n for _, ty in raw_state["hyps"] for n in tokens(ty)]
    state["raw_goal_constants"] = goal_constants
    state["raw_constants"] = list(dict.fromkeys(constants))
    state["raw_goal"] = raw_goal
    for name in goal_constants:
        short = name.rsplit(".", 1)[-1]
        if short not in state["head_syms"]:
            state["head_syms"].append(short)
    if state["primary_head"] in ("TildeRel", "SubRel", "SubsetRel") and goal_constants:
        head = goal_constants[0].rsplit(".", 1)[-1]
        state["primary_head"] = head
        state["goals"][0]["primary_head"] = head
    return state


def _context_names(trace):
    # Include inaccessible names in this count. Lean's normal goal parser
    # intentionally omits them from the tactics' set of addressable locals.
    names = []
    for line in trace.splitlines():
        if line.lstrip().startswith("⊢"):
            break
        match = re.match(r"^([^:\s]+(?: [^:\s]+)*) : ", line.strip())
        if match:
            names.extend(match[1].split())
    return names


def get_initial_state(meta, extra_imports, row, type_info=None, backend=None):
    """Observe the root and its typed intro context in the same Lean evaluation."""
    marker, peeled_marker = "===RAW_NO_NOTATION===", "===AFTER_INTROS==="
    trace = ("set_option format.width 100000 in", "trace_state", f'trace "{marker}"',
             "set_option pp.notation false in", "set_option pp.fieldNotation false in",
             "set_option pp.fullNames true in", "set_option format.width 100000 in", "trace_state")
    tac = "\n".join((*trace, "intros", "expose_names", f'trace "{peeled_marker}"', *trace, "sorry"))
    decl = format_proved_theorem_decl(row["sig"], tac, section_vars=row.get("section_vars", ()))
    code = "\n".join(build_header(meta, extra_imports) + ["", decl, ""])
    evaluate = backend.eval_code if backend else v2.run_lean_subprocess
    rc, out, dt, timed_out = evaluate(code, timeout_s=6.0)
    if rc or timed_out or peeled_marker not in out or out.count(marker) != 2:
        raise ValueError(f"Lean initial-state probe failed: {out[-400:]}")
    root, after = out.split(peeled_marker, 1)
    standard, raw = root.split(marker, 1)
    state = _read_state(standard, raw, type_info)
    if state["goal"].startswith("∀") or " → " in state["goal"]:
        peeled_standard, peeled_raw = after.split(marker, 1)
        before_names = _context_names(raw)
        after_names = _context_names(peeled_raw)
        names = after_names[len(before_names):]
        if names:
            peeled = _read_state(peeled_standard, peeled_raw, type_info)
            peeled["intro_names"] = names
            # Using explicit names reproduces the reflected binder ordering.
            # A formerly inaccessible outer variable may also need exposure.
            if (after_names[:len(before_names)] == before_names
                    and all(re.fullmatch(_IDENT, n) for n in names)):
                peeled["intro_tactic"] = "intro " + " ".join(names)
            else:
                peeled["intro_tactic"] = "intros; expose_names"
            state["peeled"] = peeled
    return state, dt


def _names(states, include_types=False):
    names = set()
    # The root printer may elide the types of quantified binders.
    contexts = (context for state in states for context in (state, state.get("peeled")) if context)
    for state in contexts:
        locals_ = {n for n, _ in state.get("hyps", ())}
        candidates = list(state.get("raw_constants", ()))
        if include_types:
            for expr in [state.get("goal", "")] + [ty for _, ty in state.get("hyps", ())]:
                candidates.extend(re.findall(_NAME, expr))
        names.update(n for n in candidates if isinstance(n, str) and n not in locals_
                     and re.fullmatch(_NAME, n))
    return tuple(sorted(names))


def reflect_module_definitions(meta, extra_imports, raw_states):
    """Discover visible wrappers and qualified calls from names printed without notation."""
    header = tuple(build_header(meta, extra_imports))
    result = {}
    refs = set()
    for query, out in _prints(header, _names(raw_states)).items():
        decl = _DECL.match(out)
        if decl["kind"] not in ("def", "abbrev", "opaque"):
            continue
        name = decl["name"]
        body = out.partition(":=")[2]
        # Ignore universe annotations, literals, and dotted identifier fragments.
        body = re.sub(r'"(?:[^"\\]|\\.)*"|\.\{[^}]*\}', " ", body)
        locals_ = set()
        for binders in re.findall(r"\bfun\s+([^=]*?)\s*=>", body):
            locals_.update(re.findall(_NAME, binders))
        for local in re.findall(rf"\blet\s+({_IDENT})", body):
            locals_.add(local)
        calls = list(dict.fromkeys(n for n in re.findall(_NAME, body)
                                   if n.split(".")[0] not in locals_ and n != name))
        refs.update(calls)
        info = {"name": name, "head": name, "def_head": name, "kind": decl["kind"],
                "irreducible": "irreducible" in decl["attrs"] or decl["kind"] == "opaque",
                "rhs_refs": calls}
        info["is_irreducible"] = info["irreducible"]
        result[query] = result[name] = info
    checked = _probe(header, {n: f"#check @_root_.{n}" for n in sorted(refs)})
    for info in result.values():
        info["rhs_refs"] = [n for n in info["rhs_refs"] if any(
            d["severity"] == "information" for d in checked.get(n, ()))]
        info["def_delegations"] = info["rhs_refs"]
    return result


def reflect_types_and_relations(meta, extra_imports, raw_states):
    """Classify every projected field by asking Lean whether its projector proves a Prop."""
    header = tuple(build_header(meta, extra_imports))
    result = {}
    by_name = {}
    fields = {}
    levels = []
    for query, out in _prints(header, _names(raw_states, include_types=True)).items():
        decl = _DECL.match(out)
        name = decl["name"]
        if name not in by_name:
            # Normalize attributes and universe binders for the v2 constructor parser.
            printed = out[decl.start("kind"):]
            printed = re.sub(r"^class ", "structure ", printed)
            info = v2._parse_print_output(query, re.sub(r"\.\{[^}]*\}", "", printed))
            if not info:
                continue
            info.update(name=name, short_name=name.rsplit(".", 1)[-1])
            first = re.split(r"\n(?:number of parameters|fields|constructors?):|:=", printed)[0]
            info["is_prop"] = bool(re.search(r"(?::|→)\s*Prop\s*$", first))
            block = re.search(r"(?ms)^fields:\s*\n(.*?)(?=^\S|\Z)", printed)
            universes = re.match(r"\.\{([^}]*)\}", printed[printed.index(name) + len(name):])
            arity = len(universes[1].split(",")) if universes else 0
            while len(levels) < arity:
                levels.append(f"_caiV3ReflectionUniverse{len(levels)}")
            level_args = ".{" + ", ".join(levels[:arity]) + "}" if arity else ""
            entries = []
            if block:
                for i, field in enumerate(re.finditer(
                        rf"(?ms)^  ({_NAME})\s*:\s*(.*?)(?=^  {_NAME}\s*:|\Z)", block[1]), 1):
                    fn, ty = field[1], " ".join(field[2].split())
                    head = re.match(_NAME, ty.lstrip("("))
                    entries.append({"name": fn, "type": ty, "carrier_head": head[0] if head else "",
                                    "index": i, "index_projection": f".{i}"})
                    fields[fn] = f"#check (fun (p : Prop) (_ : p) => p) _ (@_root_.{fn}{level_args})"
            info["fields"] = entries
            by_name[name] = info
        result[query] = by_name[name]
        result[name] = by_name[name]
    level_header = header + ("section", "universe " + " ".join(levels)) if levels else header
    classified = _probe(level_header, fields)
    short_names = {}
    for name in by_name:
        short_names.setdefault(name.rsplit(".", 1)[-1], []).append(name)
    for name, info in by_name.items():
        for f in info["fields"]:
            rows = classified.get(f["name"], ())
            if any(d["severity"] == "error" and "Application type mismatch" in d["data"]
                   for d in rows):
                f["is_prop_field"] = False
            elif any(d["severity"] == "information" for d in rows):
                f["is_prop_field"] = True
            else:
                raise ValueError(f"Cannot classify projection {f['name']}")
        data = [f for f in info["fields"] if not f["is_prop_field"]]
        props = [f for f in info["fields"] if f["is_prop_field"]]
        info.update(data_fields=data, proof_fields=props, prop_fields=props,
                    data_field_names=[f["name"] for f in data],
                    prop_field_names=[f["name"] for f in props],
                    carrier_type=data[0]["carrier_head"] if data else None,
                    carrier_proj=data[0]["name"] if data else None)
        short = name.rsplit(".", 1)[-1]
        if len(short_names[short]) == 1:
            result.setdefault(short, info)
    return result
