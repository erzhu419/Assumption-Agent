"""Public Mathlib edits for a single failed turn. Only a fresh proof can win."""

from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from textwrap import dedent
from time import monotonic

from .. import lean_box, lean_preflight, lean_verifier as lv

INDEX_SOURCE = Path(__file__).with_name("lean") / "BprrIndex.lean"
INDEX_CACHE = Path("/tmp/bprr_mathlib_index_v1.json")
# Only this fixed metadata reader can be compiled. The second pin authenticates
# the catalogue itself, even if the user-writable /tmp cache has been replaced.
_SOURCE_SHA256 = "370c58a0d74c954f8a65383ffa1a47ddf8b33c12de10a666549798017af1a786"
_ROWS_SHA256 = "e20133f81bf6297acd1994875e8b03ec86c9a6e31f7c79431130096aa199ba89"

_UNKNOWN = re.compile(r"unknown (?:constant|identifier) '([A-Za-z_][.\w']*\.[\w']+)'(?=\s|$)")
_FUNCTION = re.compile(r"function expected at\s+([A-Za-z_][\w.]*)\s+term has type")
_REWRITE = "tactic 'rewrite' failed, did not find instance of the pattern"
_EXT = re.compile(r"(?m)^[ \t]*ext[ \t]+([\w']+)([ \t]*:[ \t]*1)[ \t]*$")
_NAME = re.compile(r"[^\W\d][\w']*")
_CALL = re.compile(r"(?<![\w.'!?@])([A-Za-z_][\w.']*)(?=[ \t]+(\w[\w.']*(?![\w.'!?])|\())")


def _scan(source: bytes) -> bytes:
    """Compile just the trusted metadata reader in a private scratch directory."""
    if sha256(source).hexdigest() != _SOURCE_SHA256:
        raise ValueError("Unexpected public Mathlib reader")
    root = lean_box._TOOLCHAIN
    libs = [lv.LEAN_ENV.resolve()/".lake/packages"/pkg/".lake/build/lib"
            for pkg in lean_box._PACKAGES]
    if any(lib.resolve(strict=True) != lib or not lib.is_dir() for lib in libs):
        raise ValueError("Expected local compiled dependencies")
    with TemporaryDirectory(prefix="bprr-index-", dir="/tmp") as scratch:
        Path(scratch, INDEX_SOURCE.name).write_bytes(source)
        env = dict(LEAN_SYSROOT=str(root), LEAN_PATH=str(root/"lib/lean"),
                   PATH=f"{root}/bin:/usr/bin:/bin", TMPDIR=scratch)
        for args in (["lean", "-j2", "-c", "BprrIndex.c", "BprrIndex.lean"],
                     ["leanc", "-O2", "-o", "BprrIndex", "BprrIndex.c"]):
            subprocess.run(args, cwd=scratch, env=env, check=True, timeout=45,
                           stdin=subprocess.DEVNULL, capture_output=True)
        env["LEAN_PATH"] = os.pathsep.join(map(str, libs))
        run = subprocess.run(["./BprrIndex"], cwd=scratch, env=env, check=True,
                             timeout=45, stdin=subprocess.DEVNULL, capture_output=True)
        if run.stderr or sha256(run.stdout).hexdigest() != _ROWS_SHA256:
            raise RuntimeError("Unexpected public Mathlib catalogue")
        return run.stdout


def _rows(source: bytes) -> list:
    # Keep the scanner's exact JSON bytes for the content check.
    prefix = b'{"source_sha256":"' + sha256(source).hexdigest().encode() + b'","rows":'
    try:
        fd = os.open(INDEX_CACHE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as cache:
            data = cache.read(32 * 1024 * 1024)
        if data.startswith(prefix) and data.endswith(b"}"):
            rows = data[len(prefix):-1]
            if sha256(rows).hexdigest() == _ROWS_SHA256:
                return json.loads(rows)
    except FileNotFoundError:
        pass
    rows = _scan(source)
    with NamedTemporaryFile(dir=INDEX_CACHE.parent, delete=False) as tmp:
        try:
            tmp.write(prefix + rows + b"}")
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, INDEX_CACHE)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return json.loads(rows)


@lru_cache(maxsize=1)
def _index(source: bytes):
    if sha256(source).hexdigest() != _SOURCE_SHA256:
        raise ValueError("Unexpected public Mathlib reader")
    namespaces = defaultdict(list)
    binders = {}
    for name, ns, short, binder in _rows(source):
        if _NAME.fullmatch(short):
            namespaces[ns].append(short)
        if binder and _NAME.fullmatch(binder):
            binders[name] = binder
    return dict(namespaces), binders


def prepare_index():
    """Authenticate and populate the same public index used by repair proposals."""
    _index(INDEX_SOURCE.read_bytes())


def index_ready():
    """Only the pinned reader and rows can populate the in-process cache."""
    return _index.cache_info().currsize == 1


def _near(old, new):
    """At most two insertions/deletions, preserving at least three words in order."""
    if abs(len(old) - len(new)) > 2 or min(len(old), len(new)) < 3:
        return False
    # Longest common subsequence, with the namespace already removed.
    lengths = [0] * (len(new) + 1)
    for word in old:
        prev, lengths = lengths, [0]
        for i, other in enumerate(new):
            lengths.append(prev[i] + 1 if word == other else max(prev[i + 1], lengths[-1]))
    shared = lengths[-1]
    return shared >= 3 and 1 <= len(old) + len(new) - 2 * shared <= 2


def _rename(missing, namespaces):
    ns, _, bare = missing.rpartition(".")
    old = bare.lower().split("_")
    words = set(old)
    supersets = defaultdict(list)
    edits = []
    for short in namespaces.get(ns, ()):
        if short == bare:
            continue
        new = short.lower().split("_")
        terms = set(new)
        if words <= terms:
            supersets[len(terms - words)].append(short)
        elif _near(old, new):
            edits.append(short)
    winners = supersets[min(supersets)] if supersets else edits
    return f"{ns}.{winners[0]}" if len(winners) == 1 else None


def _token(name):
    return re.compile(r"(?<![\w.'!?])" + re.escape(name) + r"(?![\w.'!?])")


def _flip(code, body, pos):
    """Lean points at the rule (including its arrow), even in a long rw list."""
    match = re.search(r"\brw\s*\[[^\[\]]*\Z", code[:pos])
    if not match:
        return None
    start = 1 + max(code.rfind("[", match.start(), pos), code.rfind(",", match.start(), pos))
    start += len(code[start:pos]) - len(code[start:pos].lstrip())
    if code.startswith("←", start):
        arrow = re.match(r"←[ \t]*", body[start:])
        if pos == start or not code[start + 1:pos].strip():
            return start, start + arrow.end(), ""
    elif start == pos:
        return pos, pos, "← "
    return None


def _bind(code, body, call, binder):
    start, end = call.span(2)
    if call[2] == "(":
        if re.match(r"\(\s*[\w']+\s*:=", code[start:]):
            return None  # Already a named argument.
        depth = 1
        while end < len(code) and depth:
            depth += (code[end] == "(") - (code[end] == ")")
            end += 1
        if depth:
            return None
    return start, end, f"({binder} := {body[start:end]})"


def _proposals(body, start_line, result):
    """All positions refer to the original masked text, before applying any edit."""
    code = lv.mask_proof_text(body)
    offsets = [0] + [m.end() for m in re.finditer("\n", code)]
    edits = {}
    renames = {}
    binding_sites = set()
    ext_names = set()
    for error in result.errors:
        if error.get("line") is None or error.get("col") is None:
            continue
        row, col = error["line"] - start_line, error["col"] - 2
        if not (0 <= row < len(offsets)) or col < 0:
            continue
        pos = offsets[row] + col
        if pos >= (offsets[row + 1] if row + 1 < len(offsets) else len(code)):
            continue
        message = error["message"]
        if m := _UNKNOWN.match(message):
            name = m[1]
            token = _token(name)
            if name not in renames and token.match(code, pos):
                fixed = _rename(name, _index(INDEX_SOURCE.read_bytes())[0])
                if fixed:
                    renames[name] = fixed
                    for site in token.finditer(code):
                        edits[site.start(), site.end(), fixed] = "rename"
        elif m := _FUNCTION.match(message):
            binding_sites.add((pos, m[1]))
        elif message.startswith(_REWRITE):
            if edit := _flip(code, body, pos):
                edits[edit] = "flip"
        elif m := re.match(r"unknown identifier '([\w']+)'", message):
            ext_names.add((row - 1, m[1]))
        elif m := re.match(r"`ext` did not consume the patterns: \[([\w']+)\]", message):
            ext_names.add((row, m[1]))

    # LeanVerifyResult omits warnings. Recognize an unconsumed ext pattern by
    # the following unbound name, or a warning-only failure, without raw_output.
    for m in _EXT.finditer(code):
        if not result.errors or (code.count("\n", 0, m.start()), m[1]) in ext_names:
            edits[m.start(2), m.end(2), ""] = "ext"

    speculative = {}
    if binding_sites or renames:
        binders = _index(INDEX_SOURCE.read_bytes())[1]
        for call in _CALL.finditer(code):
            name = call[1]
            binder = binders.get(renames.get(name, name))
            if not binder or not (edit := _bind(code, body, call, binder)):
                continue
            if (call.start(), name) in binding_sites:
                edits[edit] = "bind"
            elif renames and not binding_sites:
                # A bad rw can suppress every subsequent diagnostic. Try
                # a unique additional positional call jointly with the rename.
                speculative[edit] = "bind"

    def apply(changes):
        fixed = body
        last = len(body)
        for start, end, text in sorted(changes, reverse=True):
            if end > last:
                return
            fixed = fixed[:start] + text + fixed[end:]
            last = start
        yield fixed, sorted(set(changes.values()))

    if len(speculative) == 1:
        yield from apply(edits | speculative)
    if edits:
        yield from apply(edits)


def attempt_local_repair(header, formal_statement, proof_body, orig_verification, *,
                         max_checks=2, timeout=35):
    """Return (success, body, verification, cost). Never mutate a failed turn."""
    if type(max_checks) is not int or max_checks < 0:
        raise ValueError("Expected a nonnegative Lean check budget")
    budget = min(2, max_checks)
    meta = dict(checks=0, elapsed_sec=0.0, ledger=[])
    failure = False, None, None, meta
    result = orig_verification
    if result.proved or result.timed_out or not budget:
        return failure
    body = dedent(proof_body).strip("\n")
    try:
        lv.validate_proof_body(body)
        slot = lv._PLACEHOLDER.search(lv.mask_proof_text(formal_statement))
    except ValueError:
        return failure
    if not slot:
        return failure
    prefix = header + "\n\n" + formal_statement[:slot.start("proof")] + "by\n"
    start_line = prefix.count("\n") + 1
    seen = {body}
    queue = list(_proposals(body, start_line, result))
    while queue and meta["checks"] < budget:
        candidate, operators = queue.pop(0)
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            lv.validate_proof_body(candidate)
        except ValueError:
            continue
        start = monotonic()
        result = lv.verify_proof(header, formal_statement, candidate, timeout=timeout)
        elapsed = monotonic() - start
        lean_preflight.ensure_verification(result)
        meta["ledger"].append(dict(operators=operators, elapsed_sec=elapsed, proved=result.proved,
                                   timed_out=result.timed_out,
                                   candidate_sha256=sha256(candidate.encode()).hexdigest()))
        meta["checks"] += 1
        meta["elapsed_sec"] += elapsed
        if result.proved:
            return True, candidate, result, meta
        if not result.timed_out and not queue and meta["checks"] < budget:
            queue.extend(_proposals(candidate, start_line, result))
    return failure
