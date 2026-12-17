"""Offline Lean 4.15 checks. The manifest, imports and predecessor cut are trusted inputs.

Lean parses each candidate type and tactic proof as one term from a string
literal. A successful exit, an independent target snapshot and a matching
replay receipt are required. Ordinary diagnostics on stdout have no authority.
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import tempfile
from textwrap import dedent, indent

from .m11_contracts import canonical_json_hash
from .m14_contracts import (
    CertifiedArtifact, DeclKind, DependencyMetadata, LevelScope, PremiseStatus,
    RefutationRecord, SoundnessContradictionError,
)

LEAN_TOOLCHAIN = "leanprover/lean4:v4.15.0"
LEAN_BIN_SHA256 = "eacf754d25ae86ea076882a34b9444f2485659d9df4266b821443b28ca95a215"
LAKE_BIN_SHA256 = "cbc8c15c933308a931dd3cdde188fd705130f4b4db9ef838e70e9d2e28e8a1b1"
BWRAP_BIN_SHA256 = "bf6cf3d4456665f5d80c14eb79a76e0ce87b39a0883e614a161658b4ec33492c"
MATHLIB_REV = "9837ca9d65d9de6fad1ef4381750ca688774e608"
_PINS = {
    "lean": LEAN_BIN_SHA256, "lake": LAKE_BIN_SHA256, "bwrap": BWRAP_BIN_SHA256,
    "mathlib_lakefile": "e6c5a4c24a07942e84a79bcd0734e2e3646530cdec742db6da9a0b283478d3a4",
    "mathlib_manifest": "a5a8845a34c95ee85698f3a1ede584f0c3c3bf7a18252359bcae640f8b493415",
    "mathlib_olean": "c9ebbe3498b1fef018c8b3af6ff158c75e9ee2ff757cdb06bc7746ce0193921d",
    "wrapper_lakefile": "bb6c5966ef8d9d0c5b2ed277cb7a6e04d5ef801c14ad09e79b395ffcfcbe9b70",
    "wrapper_manifest": "93264ec89184627fe84fe051fc38f2ecf043feed64851b9bba715caf6213680e",
}
_TOOLCHAIN = Path.home() / ".elan/toolchains/leanprover--lean4---v4.15.0"
_HELPER = Path(__file__).with_name("lean") / "BprrV2.lean"
LEAN_ENV = Path(__file__).resolve().parents[4] / "_m14_lean_env"
_BWRAP = Path("/usr/bin/bwrap")
_PACKAGES = ("batteries", "Qq", "aesop", "proofwidgets", "importGraph",
             "LeanSearchClient", "plausible", "mathlib")


def _pins(root: Path) -> dict[str, str]:
    packages = root / ".lake/packages"
    mathlib = packages / "mathlib"
    files = {
        "lean": _TOOLCHAIN / "bin/lean", "lake": _TOOLCHAIN / "bin/lake", "bwrap": _BWRAP,
        "mathlib_lakefile": mathlib / "lakefile.lean",
        "mathlib_manifest": mathlib / "lake-manifest.json",
        "mathlib_olean": mathlib / ".lake/build/lib/Mathlib.olean",
        "wrapper_lakefile": root / "lakefile.toml",
        "wrapper_manifest": root / "lake-manifest.json",
    }
    if not files["mathlib_olean"].is_file():
        raise RuntimeError("Missing Mathlib build")
    hashes = {key: sha256(path.read_bytes()).hexdigest() for key, path in files.items()}
    for key, digest in hashes.items():
        if digest != _PINS[key]:
            raise RuntimeError(f"M14 pin mismatch for {key}")
    if (root / "lean-toolchain").read_text().strip() != LEAN_TOOLCHAIN:
        raise RuntimeError("Wrong Lean toolchain")
    manifest = json.loads(files["wrapper_manifest"].read_bytes())
    for pkg in manifest["packages"]:
        path = packages / pkg["name"]
        head = subprocess.check_output(
            ["/usr/bin/git", "rev-parse", "HEAD"], cwd=path, timeout=5, text=True, env={},
        ).strip()
        if head != pkg["rev"] or (pkg["name"] == "mathlib" and head != MATHLIB_REV):
            raise RuntimeError(f"Changed Lean package {path.name}")
    return hashes


@dataclass(frozen=True)
class _Result:
    code: int
    stdout: str
    stderr: str
    timed_out: bool

    @property
    def ok(self) -> bool:
        return self.code == 0 and not self.timed_out

    @property
    def diagnostic(self) -> str:
        # Receipt nonces and full expected types do not belong in caller diagnostics.
        prefixes = ("BPRR_TARGET_JSON: ", "BPRR_BOUNDARY_JSON: ", "BPRR_REPLAY_JSON: ")
        errors = "".join(s for s in self.stderr.splitlines(True) if not s.startswith(prefixes))
        return (self.stdout + errors)[:4000]


def _sandbox(root: Path, args: list[str], timeout: float, *, source: str = "",
             helper: Path | None = None, compile_helper: bool = False) -> _Result:
    _pins(root)
    lean = "/lean/bin/lean"
    loader = "/lib64/ld-linux-x86-64.so.2"
    cmd = [
        str(_BWRAP), "--unshare-all", "--die-with-parent", "--new-session",
        "--cap-drop", "ALL", "--clearenv", "--hostname", "lean",
        "--setenv", "LANG", "C.UTF-8", "--setenv", "PATH", "/lean/bin",
        "--setenv", "M14_ALLOW_LIVE_LLM", "0",
        "--setenv", "LEAN_PATH", ":".join(["/helper", *("/deps/" + p for p in _PACKAGES)]),
        "--dev-bind", "/dev/urandom", "/dev/urandom",
        "--ro-bind", loader, loader,
        "--ro-bind", str(_TOOLCHAIN / "bin/lean"), lean,
        "--ro-bind", str(_TOOLCHAIN / "lib/lean"), "/lean/lib/lean",
        "--symlink", lean, "/proc/2/exe", "--symlink", "2", "/proc/self",
    ]
    for name in ("libpthread.so.0", "libdl.so.2", "libm.so.6", "libc.so.6", "librt.so.1"):
        lib = "/lib/x86_64-linux-gnu/" + name
        cmd.extend(["--ro-bind", lib, lib])
    for pkg in _PACKAGES:
        lib = root / ".lake/packages" / pkg / ".lake/build/lib"
        if lib.resolve(strict=True) != lib or not lib.is_dir():
            raise RuntimeError(f"Invalid library path for {pkg}")
        cmd.extend(["--ro-bind", str(lib), "/deps/" + pkg])
    if compile_helper:
        # The trusted helper alone gets a fresh output mount. No task source is present.
        cmd.extend(["--ro-bind", str(_HELPER), "/BprrV2.lean", "--bind", str(helper), "/helper"])
    elif helper is not None:
        cmd.extend(["--ro-bind", str(helper), "/helper"])
    cmd.extend(["--remount-ro", "/", "--chdir", "/", "--", lean, "-j2", "-t0", *args])
    with subprocess.Popen(
        cmd, cwd="/", env={}, start_new_session=True, close_fds=True,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
    ) as process:
        expired = False
        try:
            stdout, stderr = process.communicate(source, timeout=timeout)
        except subprocess.TimeoutExpired:
            expired = True
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate()
        return _Result(process.returncode, stdout, stderr, expired)


@lru_cache(maxsize=4)
def _compile_helper(root: Path, source_digest: str) -> Path:
    temp = tempfile.TemporaryDirectory(prefix="m14_", dir="/tmp")
    atexit.register(temp.cleanup)
    out = Path(temp.name)
    result = _sandbox(root, ["-o", "/helper/BprrV2.olean", "/BprrV2.lean"], 35,
                      helper=out, compile_helper=True)
    if not result.ok or result.diagnostic or sha256(_HELPER.read_bytes()).hexdigest() != source_digest:
        raise RuntimeError("BprrV2 compilation failed\n" + result.diagnostic)
    return out


def _run(source: str, timeout: float = 35.0, root: Path = LEAN_ENV) -> _Result:
    helper = _compile_helper(root, sha256(_HELPER.read_bytes()).hexdigest())
    return _sandbox(root, ["--stdin"], timeout, source=source, helper=helper)


_IDENTIFIER = re.compile(r"[^\W\d][\w']*(?:\.[^\W\d][\w']*)*")
_META = re.compile(
    r"#|\b(?:set_option|run_\w+|elab\w*|macro\w*|syntax|notation|infix[lr]?|prefix|postfix|"
    r"initialize|builtin_initialize|declare_syntax_cat|implemented_by|extern|eval|unsafeCast|"
    r"unsafeIO|import|prelude|command_elab|term_elab|tactic|builtin\w*)\b|"
    r'[`«»"$\\]|--|/-|-/|[\x00-\x08\x0b-\x1f]'
)
_FORBIDDEN = re.compile(
    r"BprrV2|bprr\w*|M14\w*|\b(?:sorry\w*|admit|axiom|constant|opaque|unsafe|partial|"
    r"native_decide\w*|ofReduce\w*|trustCompiler|Lean|IO|implemented_by|"
    r"theorem|lemma|def|abbrev|example|instance|class|structure|inductive|attribute|"
    r"variable|universe|section|namespace|end|mutual|open|export|include|omit|where|"
    r"register_option|init_quot|initialize|local|scoped)\b"
)
_ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})


def _name(name: str) -> str:
    if not _IDENTIFIER.fullmatch(name):
        raise ValueError("Invalid declaration name")
    return name


def _validate_body(body: str, *, stored: bool = False) -> None:
    if not body.strip() or _META.search(body) or _FORBIDDEN.search(body):
        raise ValueError("Forbidden proof token or empty proof")
    if stored and re.search(r"\b(?:by|calc|do|decreasing_by|termination_by|if|match)\b|[?;]", body):
        raise ValueError("Expected a closed stored term without tactics")


def _world(header: str, declarations: str, *, extraction: bool = False, record_source: bool = False) -> str:
    imports = ["import BprrV2"]
    commands = []
    for line in header.splitlines():
        line = line.strip()
        if line.startswith("import "):
            imports.append("import " + _name(line[7:].strip()))
        elif line:
            commands.append(line)
    cut = "\n".join([*commands, declarations])
    # Only the non-certifying extractor accepts trusted source with new syntax.
    if not extraction and (_META.search(cut) or re.search(r"\b(?:attribute|BprrV2)\b", cut)):
        raise ValueError("Unexpected command in trusted predecessor cut")
    begin = "#bprrBeginExtract" if extraction or record_source else "#bprrBegin"
    return "\n".join([*imports, "set_option Elab.async false", "set_option stderrAsMessages false",
                      "set_option linter.unusedVariables false", begin, *commands,
                      "#bprrMarkHeader", declarations, ""])


def _expected(name: str, expr: str) -> str:
    if _META.search(expr) or not expr.strip():
        raise ValueError("Invalid manifest target")
    snapshot = "#bprrTarget\n" if name == "M14Goal" else ""
    return f"def _root_.{name} := BprrV2.Expected ({expr})\n{snapshot}"


def _candidate(expr: str) -> str:
    _validate_body(expr)
    data = json.dumps(expr, ensure_ascii=False)
    return f"def _root_.M14Claim := BprrV2.Expected (bprrCandidate% {data})\n"


def _prove(goal: str, proof_body: str) -> str:
    _validate_body(proof_body)
    term = "by\n" + indent(dedent(proof_body).strip("\n"), "  ")
    return f"#bprrProve {goal} M14Certificate {json.dumps(term, ensure_ascii=False)}\n"


def _digest(value: object) -> str:
    return canonical_json_hash(value, length=64)


def _line(stream: str, prefix: str):
    rows = [s[len(prefix):] for s in stream.splitlines() if s.startswith(prefix)]
    try:
        return json.loads(rows[0]) if len(rows) == 1 else None
    except json.JSONDecodeError:
        return None


def _authenticated(stream: str, prefix: str, nonce: str) -> dict | None:
    row = _line(stream, prefix)
    if isinstance(row, dict) and nonce and row.get("nonce") == nonce:
        return row
    return None


def _rejected(reason: str, diagnostic: str = "") -> dict:
    return {"ok": False, "reason": reason, "diagnostic": diagnostic, "timed_out": reason == "timeout"}


def _check(source: str, timeout: float, root: Path = LEAN_ENV) -> dict:
    nonce = secrets.token_hex(16)
    source = re.sub(r"(?m)^#bprrBegin(?:Extract)?$", rf'\g<0>\n#bprrNonce "{nonce}"', source, count=1)
    result = _run(source, timeout, root)
    receipt = _receipt(result, nonce)
    if "#bprrCheckBoundary " in source:
        boundary = _authenticated(result.stderr, "BPRR_BOUNDARY_JSON: ", nonce)
        prop = boundary.get("is_prop") if boundary else None
        if type(prop) is not bool and not receipt["timed_out"]:
            return _rejected("unknown_scope", result.diagnostic)
        receipt["boundary_is_prop"] = prop
    return receipt


def _target_digest(row: dict) -> str:
    # Include the target's reachable local definitions, independently of proof helpers.
    context = row["target_context"]
    return _digest([row["target_repr"], context] if context else row["target_repr"])


def _identity(row: dict) -> dict:
    """Keep body-only dependencies out of the independent proposition identity."""
    if "body_repr" not in row:
        return dict(decl_kind=DeclKind(row["decl_kind"]), target_digest=_target_digest(row))
    return dict(decl_kind=DeclKind(row["decl_kind"]), target_digest=_target_digest(row),
                body_digest=_digest(row["body_repr"]),
                checked_term_digest=_digest([row["target_repr"], row["target_context"],
                                             row["body_repr"], row["body_context"],
                                             row["level_scope"], row["decl_kind"]]))


def _artifact_identity(artifact: CertifiedArtifact) -> dict:
    return dict(decl_kind=artifact.decl_kind, target_digest=artifact.expected_type_digest,
                checked_term_digest=artifact.checked_term_digest, body_digest=artifact.body_digest)


def predecessors_match(receipt, parents):
    """Compare certificates to the local constants from this very replay."""
    observed = receipt["predecessors"]
    return observed.keys() == parents.keys() and all(
        observed[name] == _artifact_identity(a) for name, a in parents.items())


def workspace_identities_match(receipt, explicit_parents, active_map, known_names, world_id):
    """A header may supply a declaration, but cannot supersede its workspace identity."""
    if not predecessors_match(receipt, explicit_parents):
        return False
    for name, observed in receipt["local_identities"].items():
        if name in known_names:
            artifact = active_map.get(name)
            if (artifact is None or artifact.world_id != world_id
                    or observed != _artifact_identity(artifact)):
                return False
    return True


def _receipt(result: _Result, nonce: str = "") -> dict:
    if result.timed_out or "maximum number of heartbeats" in result.stdout:
        return _rejected("timeout", result.diagnostic)
    if not result.ok:
        for marker, reason in (
            ("BPRR_UNKNOWN_SCOPE", "unknown_scope"),
            ("BPRR_UNSUPPORTED_NON_PROP", "unsupported_non_prop"),
            ("BPRR_STALE_ORIGINAL", "stale_original"),
            ("BPRR_TARGET_MISMATCH", "target_mismatch"),
            ("BPRR_BAD_LEVEL_SCOPE", "bad_level_scope"),
        ):
            if marker in result.stdout:
                return _rejected(reason, result.diagnostic)
        return _rejected("lean_rejected", result.diagnostic)
    # Only the helper's channel after checked insertion may supply a receipt.
    # Even a byte-for-byte copy printed as an ordinary Lean message is ignored.
    row = _authenticated(result.stderr, "BPRR_REPLAY_JSON: ", nonce)
    expected = _authenticated(result.stderr, "BPRR_TARGET_JSON: ", nonce)
    if (not row or not expected or row["replayed"] < 2 or not _ALLOWED_AXIOMS.issuperset(row["axioms"])
            or "declaration uses 'sorry'" in result.stdout):
        return _rejected("invalid_replay", result.diagnostic)
    target = _target_digest(expected)
    if _target_digest(row) != target:
        return _rejected("target_mismatch", result.diagnostic)
    return dict(ok=True, timed_out=False, reason="kernel_certified", replayed=row["replayed"],
                stored_term=f"m14-expr-v1:{row['decl_kind']}:{row['stored_term']}",
                level_scope=LevelScope(row["level_scope"]), level_params=tuple(row["level_params"]),
                is_prop=row["is_prop"], **_identity(row), body_context=row["body_context"],
                predecessors={n: _identity(p) for n, p in row["predecessors"].items()},
                local_identities={n: _identity(p) for n, p in row["local_identities"].items()},
                live_dependencies=tuple(sorted(row["live_dependencies"])),
                value_dependencies=tuple(sorted(row["value_dependencies"])),
                dependencies=tuple(sorted(row["dependencies"])), axioms=tuple(sorted(row["axioms"])))


def host_preflight(lean_env: Path | None = None) -> dict:
    root = (lean_env or LEAN_ENV).resolve(strict=True)
    hashes = _pins(root)
    dirty = subprocess.check_output(
        ["/usr/bin/git", "--no-optional-locks", "-c", "core.fsmonitor=false",
         "status", "--porcelain", "--untracked-files=no"],
        cwd=root / ".lake/packages/mathlib", timeout=15, env={},
    )
    if dirty:
        raise RuntimeError("Modified Mathlib checkout")
    version = _sandbox(root, ["--version"], 5)
    if not version.ok or not version.stdout.startswith("Lean (version 4.15.0,"):
        raise RuntimeError("Wrong sandbox runtime " + version.diagnostic)
    base = _world("import Mathlib", "") + _expected("M14Goal", "(1 + 1 : ℕ) = 2")

    def canary(proof: str) -> dict:
        return _check(base + _prove("M14Goal", proof) + "#bprrCheckPos M14Goal M14Certificate\n",
                      35, root)

    good, bad = canary("norm_num"), canary("exact m14_canary_missing")
    if not good["ok"] or bad["ok"] or bad["timed_out"] or (
        "unknown identifier 'm14_canary_missing'" not in bad["diagnostic"]
    ):
        raise RuntimeError(f"Mathlib preflight failed {good} {bad}")
    return dict(toolchain=LEAN_TOOLCHAIN, lean_version=version.stdout.strip(),
                mathlib_rev=MATHLIB_REV, hashes=hashes,
                canaries={"positive": good["ok"], "negative": bad["ok"]})


def _environment_digest(header: str, source: str, attrs: str = "") -> str:
    # Until all elaborator extensions are modeled, pin the whole command stream.
    return _digest([_PINS, sha256(_HELPER.read_bytes()).hexdigest(), header, source, attrs])


def verify_positive_artifact(
    header: str, target_type: str, proof_body: str, *, decl_name: str = "m14_goal",
    world_id: str = "default", decl_version: str = "1", prelude_decls: str = "",
    candidate_type: str | None = None, timeout: float = 35.0, live_dependency: str | None = None,
) -> tuple[bool, CertifiedArtifact | None, dict]:
    """Check a proof against an independently supplied type, including binder kinds."""
    try:
        src = _world(header, prelude_decls) + f"#bprrFresh {_name(decl_name)}\n"
        src += _expected("M14Goal", target_type)
        goal = "M14Goal"
        if candidate_type is not None:
            goal = "M14Claim"
            src += _candidate(candidate_type)
        marker = f" using _root_.{_name(live_dependency)}" if live_dependency is not None else ""
        src += _prove(goal, proof_body) + f"#bprrCheckPos M14Goal M14Certificate{marker}\n"
    except ValueError as exc:
        return False, None, _rejected("invalid_source", str(exc))
    result = _check(src, timeout)
    if not result["ok"]:
        return False, None, result
    artifact = CertifiedArtifact(
        world_id, decl_name, decl_version, result["decl_kind"],
        result["target_digest"], result["level_params"], result["level_scope"],
        result["dependencies"], "m14-lean4.15-standard-axioms", result["checked_term_digest"],
        result["body_digest"], _environment_digest(header, prelude_decls), result["axioms"],
    )
    return True, artifact, result


def verify_whole_refutation(
    header: str, target_type: str, proof_body: str, *, decl_name: str = "m14_goal",
    world_id: str = "default", decl_version: str = "1", prelude_decls: str = "",
    mode: str | LevelScope = "full", candidate_type: str | None = None,
    witness_expr: str | None = None, timeout: float = 35.0,
) -> tuple[bool, RefutationRecord | None, dict]:
    """Check exactly the negation of the entire original proposition.

    An optional witness expression is an annotation. Only the negation is certified.
    """
    if isinstance(mode, LevelScope):
        mode = mode.value
    if mode != "full" and mode not in {scope.value for scope in LevelScope}:
        return False, None, _rejected("bad_level_scope")
    try:
        src = _world(header, prelude_decls) + f"#bprrFresh {_name(decl_name)}\n"
        src += _expected("M14Goal", target_type)
        src += (_candidate(candidate_type) if candidate_type is not None else
                _expected("M14Claim", f"bprrRefuteTarget% M14Goal {mode}"))
        src += _prove("M14Claim", proof_body)
        src += f"#bprrCheckRefute M14Goal M14Certificate {mode}\n"
    except ValueError as exc:
        return False, None, _rejected("invalid_source", str(exc))
    result = _check(src, timeout)
    if not result["ok"]:
        return False, None, result
    record_id = _digest([world_id, decl_name, decl_version, result["checked_term_digest"],
                         _environment_digest(header, prelude_decls), witness_expr])
    record = RefutationRecord(
        record_id, world_id, decl_name, decl_version, result["target_digest"],
        result["level_scope"], result["axioms"], witness_expr, result["checked_term_digest"],
    )
    return True, record, result


def check_same_target_contradiction(
    positive: CertifiedArtifact | None, refutation: RefutationRecord | None,
) -> None:
    if positive is None or refutation is None:
        return
    if (positive.world_id, positive.expected_type_digest) != (
        refutation.world_id, refutation.target_digest
    ):
        return
    scopes = {positive.level_scope, refutation.level_scope}
    if len(scopes) == 1 or scopes == {LevelScope.POLYMORPHIC, LevelScope.SPECIALIZED_ZERO}:
        raise SoundnessContradictionError("Positive and negative certificates overlap")


def check_source_declaration(header, prelude, source, name, target, *, timeout=35.0):
    """Observe the actual declaration constructor and identity in authorized source."""
    try:
        src = _world(header, prelude + "\n" + source, record_source=True) + _expected("M14Goal", target)
        src += f"#bprrCheckPos M14Goal {_name(name)}\n"
    except ValueError as exc:
        return _rejected("invalid_source", str(exc))
    return _check(src, timeout)


def replay_stored_term(header: str, prelude_decls: str, target_type: str, stored_term: str,
                       *, timeout: float = 35.0, predecessors=(), decl_kind: DeclKind | None = None) -> dict:
    """Insert explicit syntax or the serialized Expr returned by a previous check.

    The latter bypasses elaboration entirely, including instance resolution.
    The authorized declaration kind distinguishes proof-valued definitions
    from theorems. Predecessor identities come from this same Lean process.
    """
    try:
        if stored_term.startswith("m14-expr-v1:"):
            _, kind, payload = stored_term.split(":", 2)
            embedded = DeclKind(kind)
            if decl_kind is not None and decl_kind != embedded:
                return _rejected("decl_kind_mismatch")
            decl_kind = embedded
            term = json.dumps(payload, ensure_ascii=False)
        else:
            _validate_body(stored_term, stored=True)
            term = f"({stored_term})"
        src = _world(header, prelude_decls) + _expected("M14Goal", target_type)
        parents = ", ".join(_name(n) for n in predecessors)
        kind = DeclKind(decl_kind).value if decl_kind is not None else "inferKind"
        src += f"#bprrReplayStoredTerm M14Goal [{parents}] {kind} {term}\n"
    except ValueError as exc:
        return _rejected("invalid_source", str(exc))
    result = _check(src, timeout)
    if result["ok"] and decl_kind is not None and result["decl_kind"] != decl_kind:
        return _rejected("decl_kind_mismatch")
    return result


def _premise_status(vacuous: bool, inhabited: bool, covered: bool) -> PremiseStatus:
    if vacuous and inhabited:
        raise SoundnessContradictionError("Both contradiction and inhabitant on one telescope")
    if vacuous:
        return PremiseStatus.VACUOUS_CERT
    if inhabited and covered:
        return PremiseStatus.INHABITED_CERT
    return PremiseStatus.UNKNOWN


def audit_premise_status(
    header: str, premise_prefix_src: str, conclusion_src: str,
    vacuity_tactics: str = "intros; contradiction", *, prelude_decls: str = "",
    tagged_type: str | None = None, inhabit_tactics: str | None = None,
    family_coverage_prop: str | None = None, family_coverage_tactics: str | None = None,
    timeout: float = 35.0, charge_check=lambda: None,
) -> dict:
    """Check a frozen prefix such as '∀ n : Nat, n = 0 →' and a separate conclusion.

    The prefix target ends in False. The independent conclusion target transports
    the conclusion under that prefix. The dependent witness ends in True.
    """
    audit = dict(status=PremiseStatus.UNKNOWN, reason="unknown_scope", is_def_data=False,
                 is_prop=None, vacuity=None, inhabitance=None, coverage=None)
    prefix = premise_prefix_src.strip() + " "
    tagged = tagged_type if tagged_type is not None else prefix + f"BprrV2.ConclTag ({conclusion_src})"
    try:
        base = _world(header, prelude_decls)
        base += _expected("M14Tagged", tagged)
        base += _expected("M14Prefix", prefix + "False")
        base += _expected("M14Conclusion", prefix + f"({conclusion_src})")
        base += "#bprrCheckBoundary M14Tagged M14Prefix M14Conclusion\n"
    except ValueError:
        return audit

    def probe(expr: str, tactics: str) -> dict:
        try:
            src = base + _expected("M14Goal", expr) + _prove("M14Goal", tactics)
        except ValueError as exc:
            return _rejected("invalid_source", str(exc))
        charge_check()
        return _check(src + "#bprrCheckPos M14Goal M14Certificate\n", timeout)

    vac = audit["vacuity"] = probe("bprrVacuityTarget% M14Tagged", vacuity_tactics)
    prop = vac.get("boundary_is_prop")
    audit.update(is_def_data=prop is False, is_prop=prop)
    if prop is None or vac["timed_out"]:
        audit["reason"] = vac["reason"]
        return audit
    inhabited = False
    if inhabit_tactics is not None:
        pos = audit["inhabitance"] = probe("bprrInhabitTarget% M14Tagged", inhabit_tactics)
        if pos["reason"] in {"unknown_scope", "timeout", "invalid_source"}:
            audit["reason"] = pos["reason"]
            return audit
        inhabited = pos["ok"]
    # Detect a contradiction even when a separate family check is unavailable.
    status = _premise_status(vac["ok"], inhabited, family_coverage_prop is None)
    if inhabited and family_coverage_prop is not None:
        if family_coverage_tactics is None:
            audit["reason"] = "missing_family_coverage"
            return audit
        coverage = audit["coverage"] = probe(family_coverage_prop, family_coverage_tactics)
        if not coverage["ok"] or not coverage["is_prop"]:
            audit["reason"] = "timeout" if coverage["timed_out"] else "unproved_family_coverage"
            return audit
        status = PremiseStatus.INHABITED_CERT
    audit.update(status=status, reason="unproved" if status == PremiseStatus.UNKNOWN else "kernel_certified")
    return audit


@lru_cache(maxsize=256)
def extract_header_decls(header: str) -> frozenset[str]:
    """Collect the exact local constants Lean introduced before the cut."""
    if not header.strip():
        return frozenset()
    result = _run(_world(header, "", extraction=True) + "#bprrHeaderDecls\n")
    if result.timed_out:
        raise TimeoutError("Lean header extraction timed out")
    names = _line(result.stdout, "BPRR_HEADER_DECLS_JSON: ") if result.ok else None
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise RuntimeError("No unambiguous header declarations\n" + result.diagnostic)
    return frozenset(names)


def extract_declaration_deps(header: str, source_decls: str, decl_name: str,
                             *, timeout: float = 35.0) -> DependencyMetadata:
    """Inspect trusted source, including declarations which cannot be certified."""
    src = _world(header, source_decls, extraction=True) + f"#bprrDeps {_name(decl_name)}\n"
    result = _run(src, timeout)
    if result.timed_out:
        raise TimeoutError("Lean dependency extraction timed out")
    row = _line(result.stdout, "BPRR_DEPS_JSON: ") if result.ok else None
    if not row or row["decl_name"] != decl_name:
        raise RuntimeError("No unambiguous declaration metadata\n" + result.diagnostic)
    kind = DeclKind(row["decl_kind"])
    fallback = bool(
        re.search(r"\b(?:syntax|macro\w*|elab\w*|notation|infix[lr]?|prefix|postfix|attribute|"
                  r"instance|initialize|set_option|open|scoped|export|coercion)\b|@\[|#",
                  header + "\n" + source_decls)
        or header.strip() or row["is_unsafe"] or row["is_partial"] or row["has_sorry"]
        or kind in {DeclKind.OTHER, DeclKind.OPAQUE, DeclKind.AXIOM}
        or not _ALLOWED_AXIOMS.issuperset(row["axioms"])
    )
    return DependencyMetadata(
        decl_name, kind, row["is_prop"], tuple(row["level_params"]),
        tuple(sorted(row["type_edges"])), tuple(sorted(row["value_edges"])),
        tuple(sorted(row["axioms"])), row["has_sorry"], row["is_unsafe"], row["is_partial"],
        row["is_simp"], row["is_rfl_theorem"], row["is_instance"], row["instance_priority"],
        row["reducibility"], _digest(row["type_repr"]), _digest(row["body_repr"]),
        _environment_digest(header, source_decls, row["env_repr"]),
        tuple(sorted(row["external_deps"])), fallback,
        raw_value_edges=tuple(sorted(row["raw_value_edges"])),
        header_decls=tuple(sorted(row["header_decls"])),
        header_deps=tuple(sorted(row["header_deps"])),
        source_edges=tuple(sorted(row["source_edges"])),
        indirect_deps=tuple(sorted(row["indirect_deps"])),
    )
