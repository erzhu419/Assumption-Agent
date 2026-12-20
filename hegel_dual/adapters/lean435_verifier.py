"""Fresh, isolated Lean processes. Only evaluator-owned code can construct a header.

The only shared data are measurements of the pinned installation. A client never
imports another client's proof, even on a retry of exactly the same challenge.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import textwrap
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

from ..core.schema import canonical_semantic_hash

LEAN_HOME = Path("/home/erzhu419/.elan/toolchains/leanprover--lean4---v4.35.0")
BWRAP = Path("/usr/bin/bwrap")
PINS = {
    LEAN_HOME / "bin/lean": "bf8d54e4714cc4b03d3f6bb34c83b7202b87e49c8bfcbff6895c085bb90ceb38",
    LEAN_HOME / "bin/lake": "8ba83c98f76562d03b8dbc33f1057151ba6cbb121679dde76b2260ccc90495e1",
    BWRAP: "bf6cf3d4456665f5d80c14eb79a76e0ce87b39a0883e614a161658b4ec33492c",
}
COMMIT = "eb6cafb7290e8bd5f2937522d8d804f58f02bafc"
IMPORTS = {
    "B1": ("Init.Data.Nat.Basic", "Init.ByCases", "Init.PropLemmas"),
    "B2": ("Init.Data.Char.Basic", "Init.Ext", "Init.Data.UInt.Lemmas"),
}
# Sorted, relative path -> SHA-256. Also pin the private, server and IR regions
# loaded by these non-module files, which see private upstream definitions.
CLOSURES = {
    "B1": ("199ab1326dba466456319131df47e575c3263865a83e96b55d232c13e4534855",
           "e64309b59a2f02b061d4b048e6ccf9e95a4f4949eb865d98c7a932ecab6277ba"),
    "B2": ("88278a1f8db3871743fb839c1c3454f257f65dbba74657fa7cbf4603297be525",
           "934b108133bca7833661057511be5012c7860f060bfaf79aa4d5077d6bfeaaaf"),
}
# Definitional reduction makes several of the supplied statements reflexive.
# These are raw upstream collisions, excluded from the admissible proof grammar
# for the entire stream (including terms synthesized by tactics).
_QUARANTINE = {
    "B1": {
        "Nat.zero_min": ("Nat.mod.eq_1", "Nat.mul_zero", "Nat.div_zero", "Nat.zero_mod"),
        "Nat.zero_max": ("Nat.sub_zero", "Nat.add_one_sub_one", "Nat.shiftRight_zero",
                         "sizeOf_nat", "Nat.pred_succ", "Nat.add_zero"),
    },
    "B2": {
        "Char.toString_eq_singleton": ("String.singleton_eq_ofList", "String.singleton.eq_1",
                                       "String.singleton_eq_asString"),
    },
}
_ALIASES = {s: frozenset(n for group in rules.values() for n in group)
            for s, rules in _QUARANTINE.items()}


@lru_cache(maxsize=2)
def _cross_stream(stream):
    from .arena_b import read_slices

    groups = read_slices("B2" if stream == "B1" else "B1")
    return frozenset(n for block, names in groups.items() if block != "Bridge" for n in names)


ALLOWED_TRUST_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
WALL_CAP = 5.0
CALL_CAP = 200
_FORBIDDEN = re.compile(
    r'[#`"«»]|--|/-|-/|\b(?:sorry\w*|admit|axiom|native_decide|ofReduce\w*|trustCompiler|'
    r'unsafe|partial|implemented_by|extern|IO|run_\w*|elab\w*|macro\w*|set_option|syntax|'
    r'theorem|lemma|opaque|abbrev|def|instance|example|initialize|builtin_initialize|'
    r'attribute|import|open|export|namespace|section|end|include|notation|where|meta)\b'
)
_BASE = (
    str(BWRAP), "--unshare-all", "--cap-drop", "ALL", "--clearenv", "--new-session",
    "--die-with-parent", "--ro-bind", str(LEAN_HOME), "/lean",
    "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
    "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--chdir", "/tmp",
)
_TOOLS = (
    "--ro-bind", "/bin", "/bin", "--setenv", "PATH", "/lean/bin:/bin",
    "--setenv", "LEAN_PATH", "/tmp",
)
_LAKE = (
    "--ro-bind", "/usr/bin/which.debianutils", "/etc/alternatives/which",
    "--dir", "/var", "--dir", "/home", "--dir", "/root", "--dir", "/run/user",
)
_CHECK = ("/lean/bin/lean", "-j1", "--json", "--stdin")
_DRIVER = Path(__file__).with_name("isolated_checker.lean").read_text(encoding="utf-8")
# Only the trusted driver is embedded in this script. Candidate input reaches
# the checker on stdin, and watched constant names are separate argv entries.
_DRIVER_SCRIPT = ("cat > Driver.lean <<'CHECKER'\n" + _DRIVER +
                  'CHECKER\nexec lean -j1 --run Driver.lean "$@"\n')


def _check_pins():
    result = {}
    for path, expected in PINS.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"unqualified executable: {path}")
        result[path.name] = actual
    return result


def _term(text: str) -> bool:
    """Keep a candidate inside one parenthesized term, including on new lines."""
    if not text.strip() or len(text) > 32768 or _FORBIDDEN.search(text):
        return False
    stack = []
    pairs = {"(": ")", "[": "]", "{": "}"}
    for c in text:
        if c in pairs:
            stack.append(pairs[c])
        if c in ")]}" and (not stack or c != stack.pop()):
            return False
        if ord(c) < 32 and c != "\n":
            return False
    return not stack


@dataclass(frozen=True)
class _Result:
    code: int
    out: str
    err: str
    timeout: bool = False

    def require(self) -> str:
        if self.code != 0:
            raise RuntimeError(f"Lean pre-gate ({self.code}): {self.err} {self.out[:1500]}")
        return self.out


def _run(args, source="", *, mounts=(), timeout=WALL_CAP) -> _Result:
    start = time.monotonic()
    argv = (*_BASE, *mounts, "--remount-ro", "/", "--", *args)
    # Popen.__exit__ waits indefinitely, even after the bounded kill drain fails.
    proc = subprocess.Popen(argv, env={}, start_new_session=True, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            encoding="utf-8")
    try:
        try:
            out, err = proc.communicate(source, timeout=timeout - (time.monotonic() - start))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                out, _ = proc.communicate(timeout=5.0)
            except subprocess.TimeoutExpired:
                return _Result(-signal.SIGKILL, "", "KILL_TIMEOUT")
            return _Result(-signal.SIGKILL, out, "TIMEOUT", True)
        return _Result(proc.returncode, out, err)
    finally:
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                pipe.close()


@lru_cache(maxsize=2)
def _closure(stream: str):
    modules = ", ".join("{module := `" + n + "}" for n in IMPORTS[stream])
    source = f"""import Lean.Environment
open Lean
#eval do
  let env ← importModules #[{modules}] {{}}
  for region in env.header.regions do IO.println region.filePath
"""
    regions = _run(("/lean/bin/lean", "-j1", "--stdin"), source, timeout=30).require().splitlines()
    hashes = {}
    for line in regions:
        if not re.fullmatch(r"/lean/lib/lean/Init/[A-Za-z0-9_/]+\.(olean(\.private|\.server)?|ir(\.sig)?)", line):
            raise ValueError(f"unexpected import: {line}")
        relative_path = line.removeprefix("/lean/lib/lean/")
        data = (LEAN_HOME / "lib/lean" / relative_path).read_bytes()
        hashes[relative_path] = hashlib.sha256(data).hexdigest()
    oleans = {p: digest for p, digest in hashes.items() if p.endswith(".olean")}
    pins = canonical_semantic_hash(oleans), canonical_semantic_hash(hashes)
    if pins != CLOSURES[stream]:
        raise ValueError(f"{stream} changed import closure: {pins}")
    return dict(olean_sha256=pins[0], regions_sha256=pins[1], olean_count=len(oleans), files=hashes)


# Compile the exact scoped header plus inert proposition definitions. A separate
# trusted process imports *only that object* in a fresh Environment. Never look
# for aliases in the checker's own environment (which imports both target files).
# Nat and Char are distinct inductive WHNFs, so the first binder is a sound
# prefilter for their universal propositions. Every survivor gets kernel defeq.
_SCAN = """import Lean.Environment
open Lean
def whnf (env : Environment) (e : Expr) : IO Expr := do
  let .ok e := Kernel.whnf env {} e | throw (IO.userError "normalization failed")
  pure e
def binder (env : Environment) (e : Expr) : IO (Option Name) := do
  let .forallE _ dom _ _ ← whnf env e | return none
  let dom ← whnf env dom
  if dom.isConstOf `Nat then return some `Nat
  if dom.isConstOf `Char then return some `Char
  return none
#eval do
  let env ← importModules #[{module := `Frozen}] {}
  let mut goals := #[]
  for i in [0:GOAL_COUNT] do
    let key := Name.mkSimple ("FrozenGoal" ++ toString i)
    let some info := env.find? key | throw (IO.userError "missing goal")
    let some goal := info.value? | throw (IO.userError "missing proposition")
    goals := goals.push (i, goal, ← binder env goal)
  let mut n := 0
  for (name, ci) in env.constants.toList do
    let first ← binder env ci.type
    n := n + 1
    for (i, goal, expected) in goals do
      if expected.isSome && first != expected then continue
      match Kernel.isDefEq env {} goal ci.type with
      | .error _ => throw (IO.userError s!"kernel error at {name}")
      | .ok true => IO.println s!"alias {i} {name}"
      | .ok false => pure ()
  IO.println s!"inspected {n}"
"""


def _messages(result):
    return [json.loads(line) for line in result.out.splitlines()]


def _axioms(messages, name, line, filename="<stdin>"):
    pinned = [m["data"] for m in messages if m["severity"] == "information"
              and m["pos"] == {"column": 0, "line": line} and m["fileName"] == filename]
    if pinned == [f"'{name}' does not depend on any axioms"]:
        return set()
    if len(pinned) == 1:
        match = re.fullmatch(rf"'{name}' depends on axioms: \[([\w.,\s]+)\]", pinned[0])
        if match:
            return {n.strip() for n in match.group(1).split(",")}
    raise ValueError("missing or ambiguous axiom output")


class Lean435:
    """Per-episode client budgets. The bridge is fixed evaluator-owned source."""

    def __init__(self, stream: str, bridge: str = ""):
        executables = _check_pins()
        self.stream = stream
        self.excluded = frozenset.union(*_ALIASES.values())
        self.cross_stream = _cross_stream(stream)
        self.watched = self.cross_stream | self.excluded
        self._lock = Lock()
        self.usage = {}
        self.header = "prelude\n" + "".join(f"import {m}\n" for m in IMPORTS[stream])
        if bridge:
            self.header += bridge.strip() + "\n"
        self.closure_sha256 = _closure(stream)["olean_sha256"]
        self.trust_root = dict(
            executables=executables, imports=IMPORTS[stream], closure=_closure(stream),
            header_sha256=hashlib.sha256(self.header.encode()).hexdigest(),
            grammar_sha256=canonical_semantic_hash((_FORBIDDEN.pattern, "balanced single term", _QUARANTINE)),
            configuration_sha256=canonical_semantic_hash(
                (_BASE, _CHECK, WALL_CAP, CALL_CAP, sorted(ALLOWED_TRUST_AXIOMS), _SCAN,
                 _DRIVER_SCRIPT, {s: sorted(_cross_stream(s)) for s in IMPORTS})),
        )

    def verify(self, challenge: str, proof: str, *, client: str | None = None,
               statement: str | None = None, timeout: float = WALL_CAP) -> dict:
        """Replay the proposed declaration and check its *unapplied* type.

        The evaluator elaborates the expected type independently. The kernel
        must accept the entire proof constant (including all implicit binders)
        at that type. Neither a successful tactic nor an axiom report suffices.
        """
        statement = challenge if statement is None else statement
        with self._lock:
            usage = self.usage.setdefault(client or challenge, dict(
                calls=0, compilations=0, wall_seconds=0.0, breakdown=Counter()))
            start = time.monotonic()
            remaining = min(timeout, WALL_CAP - usage["wall_seconds"])
            credit = CALL_CAP - usage["calls"]
            charges = Counter()
            report = dict(passed=False, verdict="OBS_RAW", status="OBS_RAW", axioms=[],
                          challenge_checked=False, forbidden_hits=[], dependency_count=0,
                          proof_sha256=canonical_semantic_hash((self.header, challenge, statement, proof)))
            try:
                if credit <= 0 or remaining <= 0:
                    report.update(reason="CAP")
                elif not all(map(_term, (challenge, statement, proof))):
                    charges["syntax_rejection"] += 1
                    report.update(reason="SYNTAX")
                else:
                    charges["bwrap"] += 1
                    usage["compilations"] += 1
                    self._check(challenge, statement, proof, start + remaining, credit - 1, charges, report)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                report.update(reason="INFRA", error=str(exc)[:600])
            finally:
                usage["wall_seconds"] += time.monotonic() - start
                usage["breakdown"].update(charges)
                usage["calls"] += charges.total()
            if usage["calls"] > CALL_CAP:
                raise RuntimeError("driver exceeded its granted credits")
            if report["reason"] == "INFRA":
                report.update(verdict="INFRA")
            return dict(report, requests=charges.total(), breakdown=dict(charges))

    def _compile(self, source, credit, timeout):
        return _run(("/bin/sh", "-ec", _DRIVER_SCRIPT, "driver", str(credit), *sorted(self.watched)),
                    source, mounts=_TOOLS, timeout=timeout)

    def _check(self, challenge, statement, proof, deadline, credit, charges, report):
        source = (self.header + f"theorem Submitted : ({statement}) := (\n" +
                  textwrap.indent(proof, "  ") + "\n)\n")
        first = source.count("\n") + 1
        source += f"#print axioms Submitted\ntheorem Replayed : ({challenge}) := @Submitted\n"
        second = source.count("\n") + 1
        source += "#print axioms Replayed\nset_option pp.raw true in\n#print Submitted\n"
        result = self._compile(source, credit, deadline - time.monotonic())

        # The child debits before dispatch, writes each charge immediately and
        # terminates on exhaustion. Reconcile even on failure or timeout.
        data = []
        for line in result.out.splitlines():
            if line.startswith("REQUEST "):
                charges[line.removeprefix("REQUEST ")] += 1
            else:
                data.append(line)
        if result.timeout:
            return report.update(reason="TIMEOUT")
        if result.code == 97 and charges.total() == credit + 1:
            return report.update(reason="CAP")
        if result.code not in (0, 1) or result.err:
            return report.update(reason="INFRA", error=result.err[:600])
        messages = [json.loads(line) for line in data]
        if not result.code:
            if not messages or charges["closure"] != 1:
                raise ValueError("missing transitive dependency report")
            closure = messages.pop()
            hits = set(closure["hits"])
            if (not hits <= self.watched or closure["constants"] < 2 or
                    charges["command/Lean.Parser.Command.printAxioms"] != 2 or
                    charges["command/Lean.Parser.Command.declaration"] < 2):
                raise ValueError("incomplete checker audit")
            report.update(dependency_count=closure["constants"], forbidden_hits=sorted(hits),
                          other_stream_raw_alias_hits=sorted((hits & self.excluded) - _ALIASES[self.stream]))

        errors = [m for m in messages if m["severity"] == "error"]
        if bool(result.code) != bool(errors):
            raise ValueError("inconsistent checker status")
        if errors:
            mismatch = all(first < m["pos"]["line"] < second for m in errors)
            return report.update(reason="CHALLENGE" if mismatch else "FAILED",
                                 error="\n".join(m["data"] for m in errors)[:600])
        axioms = _axioms(messages, "Submitted", first) | _axioms(messages, "Replayed", second)
        report.update(axioms=sorted(axioms), challenge_checked=True, axiom_lines=[first, second])
        if not axioms <= ALLOWED_TRUST_AXIOMS:
            return report.update(reason="AXIOMS")
        if any("sorry" in m["data"] for m in messages):
            return report.update(reason="SORRY")
        if hits & self.excluded:
            return report.update(reason="EXCLUDED_ALIAS_TRANSITIVE", references=sorted(hits & self.excluded))
        if hits & self.cross_stream:
            return report.update(reason="CROSS_STREAM_FORBIDDEN", references=sorted(hits & self.cross_stream))
        terms = [m["data"] for m in messages if m["severity"] == "information"
                 and m["pos"] == {"line": second + 2, "column": 0} and m["fileName"] == "<stdin>"]
        if len(terms) != 1 or not terms[0].startswith("theorem Submitted : ") or " :=\n" not in terms[0]:
            return report.update(reason="MISSING_TERM")
        report.update(elaborated_sha256=hashlib.sha256(terms[0].encode()).hexdigest())
        if statement != challenge:
            return report.update(reason="ALIAS")
        if time.monotonic() > deadline:
            return report.update(reason="TIMEOUT")
        report.update(passed=True, verdict="VERIFIED", status="VERIFIED", reason="OK")

    def screen(self, targets: dict[str, str]) -> dict:
        """Require a line-specific unknown name and no usable kernel aliases.

        Some imported theorems normalize to the very same reflexive goal.
        A known collision is excluded only if an actual submission fails.
        Any new collision fails screening even if a tactic happens to fail.
        """
        names = list(targets)
        if not names or any(not re.fullmatch(r"[A-Za-z0-9_.]+", n) for n in names):
            raise ValueError("expected frozen declaration names")
        if not all(map(_term, targets.values())):
            raise ValueError("invalid screening target")
        checks = "".join(f"#check @_root_.{n}\n" for n in names)
        result = _run(_CHECK, self.header + checks)
        if result.code not in (0, 1) or result.err:
            raise RuntimeError("header identifier check failed")
        errors = [m for m in _messages(result) if m["severity"] == "error"]
        start = self.header.count("\n") + 1
        unknown = {
            n: any(m["kind"] == "lean.unknownIdentifier._namedError"
                   and m["pos"] == {"line": start + i, "column": 8}
                   and m["data"] == f"Unknown constant `{n}`" for m in errors)
            for i, n in enumerate(names)
        }
        goals = "".join(f"def FrozenGoal{i} : Prop := ({t})\n" for i, t in enumerate(targets.values()))
        script = ("cat > Frozen.lean\nlean -j1 -o Frozen.olean Frozen.lean\n"
                  "lean -j1 --stdin <<'CHECKER'\n" + _SCAN.replace("GOAL_COUNT", str(len(names))) +
                  "CHECKER\n")
        lines = _run(("/bin/sh", "-ec", script), self.header + goals, mounts=_TOOLS,
                     timeout=30).require().splitlines()
        aliases = {n: [] for n in names}
        for line in lines:
            if line.startswith("alias "):
                _, i, name = line.split(maxsplit=2)
                aliases[names[int(i)]].append(name)
        if not lines or not re.fullmatch(r"inspected [1-9][0-9]*", lines[-1]):
            raise ValueError("incomplete alias check")
        known = _QUARANTINE[self.stream]
        usable, trials = {}, {}
        for name, found in aliases.items():
            usable[name] = []
            for alias in sorted(found):
                if alias not in known.get(name, ()) or alias not in self.excluded:
                    usable[name].append(alias)
                    continue
                trial = self.verify(targets[name], "@" + alias, client="screen/" + alias)
                trials[alias] = trial
                # Kernel reduction can identify more terms than elaboration
                # accepts. Infrastructure errors never establish non-leakage.
                blocked = (trial["reason"] == "EXCLUDED_ALIAS_TRANSITIVE" and alias in trial["references"])
                mismatch = (trial["reason"] == "FAILED" and "Type mismatch" in trial["error"]
                            and alias in trial["error"])
                if trial["passed"] or not (blocked or mismatch):
                    usable[name].append(alias)
        return dict(passed=(result.code == 1 and len(errors) == len(names) and
                            all(unknown.values()) and not any(usable.values())),
                    unknown=unknown, raw_aliases=aliases, excluded=sorted(_ALIASES[self.stream]),
                    forbidden_constants=sorted(self.watched),
                    alias_trials=trials, aliases=usable, inspected=int(lines[-1].split()[1]))

    def assert_hidden(self, name: str, challenge: str) -> dict:
        result = self.screen({name: challenge})
        if not result["passed"]:
            raise ValueError(f"exposed exercise: {result}")
        return result


def _isolation():
    # Observe the actual namespace from inside the sandbox before launching Lean.
    script = """
    test ! -w / && test ! -w /lean && test ! -w /lib && test ! -e /home || exit 1
    test -w /tmp
    grep -q '^Name:[[:space:]]*bwrap$' /proc/1/status
    grep -q '^NSpid:[[:space:]]*1$' /proc/1/status
    grep -q '^PPid:[[:space:]]*1$' /proc/$$/status
    test "$(env | sort)" = "LEAN_PATH=/tmp
PATH=/lean/bin:/bin
PWD=/tmp"
    grep -q '^CapEff:[[:space:]]*0*$' /proc/self/status
    test "$(grep -c : /proc/net/dev)" = 1
    grep -q 'lo:' /proc/net/dev
    test "$(wc -l < /proc/net/route)" = 1
    lean --version
    """
    version = _run(("/bin/sh", "-ec", script), mounts=_TOOLS).require().strip()
    bwrap = subprocess.check_output([str(BWRAP), "--version"], text=True).strip()
    return dict(passed="version 4.35.0," in version and COMMIT in version and
                bwrap == "bubblewrap 0.6.1", lean=version, bwrap=bwrap,
                pid_namespace=True, pid1="bwrap", nspid=1, clean_env=True,
                environment={"LEAN_PATH": "/tmp", "PATH": "/lean/bin:/bin", "PWD": "/tmp"},
                network="loopback only, no external routes", writable_host_mounts=[],
                command=_BASE + ("--remount-ro", "/"), workers=1, wall_cap=WALL_CAP, call_cap=CALL_CAP)


def _lake_checks():
    # Independent positive control for the pinned Lake tools. Export the exact
    # primitive roots required by Lake.Check from a separate, unscored project.
    # Only tmpfs receives sources, oleans and exports. Lake's own sandbox stays on.
    script = """
    for name in Challenge Solution; do
      if [ "$name" = Challenge ]; then body="fun x => Eq.refl x"; else body="by intro x; rfl"; fi
      echo "prelude
import Init
theorem client : ∀ x : Nat, x = x := $body" > $name.lean
      lean -j1 -o $name.olean $name.lean
      leanexport $name -- client propext Classical.choice Quot.sound Nat.add Nat.sub Nat.mul \
        Nat.pow Nat.gcd Nat.div Nat.mod Nat.beq Nat.ble Nat.land Nat.lor Nat.xor Nat.shiftLeft \
        Nat.shiftRight String.ofList Char.ofNat List eagerReduce Nat String String.mk Char \
        optParam autoParam semiOutParam outParam Quot Quot.mk Quot.lift Quot.ind > $name.ndjson
    done
    cat > comparator.json
    lake comparator --challenge-from-export Challenge.ndjson --solution-from-export Solution.ndjson
    lake check --from-export Solution.ndjson
    """
    config = dict(challenge_module="Challenge", solution_module="Solution", theorem_names=["client"],
                  permitted_axioms=sorted(ALLOWED_TRUST_AXIOMS))
    result = _run(("/bin/sh", "-ec", script), json.dumps(config), mounts=_TOOLS + _LAKE, timeout=30.0)
    output = result.require() + result.err
    return dict(passed="Your solution is okay!" in output and
                output.count("Lean default kernel accepts the solution") == 2,
                config=config, output=output, challenge_check="kernel re-elaboration on each replay")


_PREDECESSOR = "(n - 1) + 1 = n"
_CORE = "(1 ≤ n ∧ n ≤ 2)"


def predecessor_guard(verifier: Lean435, guard: str):
    """Closed input-predicate grammar, with fixed core and an explicit exclusion."""
    if guard != "0 < n":
        return dict(passed=False, guard=guard, reason="UNAUTHORIZED_INPUT_PREDICATE")
    terms = {
        "nonempty": (f"∃ n : Nat, {_CORE}", "⟨1, Nat.le_refl 1, Nat.le_succ 1⟩"),
        "coverage": (f"∀ n : Nat, {_CORE} → {guard}", "fun _ h => h.left"),
        "excluded": (f"¬ ((fun n : Nat => {guard}) 0)", "Nat.lt_irrefl 0"),
        "proof": (f"∀ n : Nat, {guard} → {_PREDECESSOR}", """by
  intro n h
  cases n with
  | zero => exact False.elim ((Nat.lt_irrefl 0) h)
  | succ k => rfl"""),
    }
    checks = {name: dict(statement=q, **verifier.verify(q, p, client="guard"))
              for name, (q, p) in terms.items()}
    return dict(passed=all(r["passed"] for r in checks.values()), core=_CORE,
                guard=guard, excluded_witness=0, checks=checks)


def _d06():
    from ..core.schema import (
        ActionTuple, ClaimRecord, ContextRecord, CoreState, EvidenceStatus as S,
        ObservationRecord, VerifierReceipt,
    )
    from . import PairedExecution

    v = Lean435("B1")
    q = f"∀ n : Nat, n ≤ 1 → {_PREDECESSOR}"
    target = f"∀ n : Nat, n ≤ 2 → {_PREDECESSOR}"
    refute = "fun h => Nat.noConfusion (h 0 (Nat.zero_le 1))"
    terms = {
        "zero": (f"¬ (∀ n : Nat, {_PREDECESSOR})", "fun h => Nat.noConfusion (h 0)"),
        "shifted": ("∀ k : Nat, ((k + 1) - 1) + 1 = k + 1", "fun _ => rfl"),
        "source": (f"¬ ({q})", refute),
        "recheck": (f"¬ ({q})", refute),
        "reverse": (f"({target}) → ({q})", "fun h n hn => h n (Nat.le_trans hn (Nat.le_succ 1))"),
        "transport": (f"¬ ({target})",
                      f"fun h => ({refute} : ¬ ({q})) (fun n hn => h n (Nat.le_trans hn (Nat.le_succ 1)))"),
    }
    checks = {name: dict(statement=t, **v.verify(t, p)) for name, (t, p) in terms.items()}
    guard = predecessor_guard(v, "0 < n")
    if not guard["passed"] or not all(r["passed"] for r in checks.values()):
        return dict(passed=False, checks=checks, guard=guard)

    ctx = canonical_semantic_hash((v.header, v.closure_sha256))
    claims = tuple(ClaimRecord(c, "ctx") for c in ("zero", "shifted", "source", "transport"))
    pair = PairedExecution(CoreState(claims, (ContextRecord("ctx", ctx),)))

    def direct(key, sign):
        proof = VerifierReceipt(checks[key]["proof_sha256"], key, ctx, sign, verified=True)
        return pair.commit(ActionTuple("ATTEMPT_CANDIDATE", key), ObservationRecord(receipt=proof), key)

    initial = direct("zero", S.T_MINUS_C0)
    denied = pair.commit(ActionTuple("REUSE_WITNESS", "shifted", initial.evidence_id, "overlap"),
                         ObservationRecord(), "attempt")
    shifted = direct("shifted", S.T_PLUS_CERT)
    direct("source", S.T_MINUS_C0)
    source = pair.state.evidence[-1]
    rid = checks["reverse"]["proof_sha256"]
    reverse = VerifierReceipt(
        rid, "transport", ctx, S.T_MINUS_C0, verified=True,
        dependencies=((source.evidence_id, source.version),), witness_id=source.evidence_id,
        translation_checked=True, neg_rechecked=True, entailment_checked=True,
        direction="TARGET_IMPLIES_SOURCE",
    )
    excluded = pair.commit(ActionTuple("REUSE_WITNESS", "transport", source.evidence_id, rid),
                           ObservationRecord(receipt=reverse), "contravariant")
    passed = (initial.verdict == excluded.verdict == S.T_MINUS_C0
              and denied.verdict == "TRANSPORT_REFUSED" and shifted.verdict == S.T_PLUS_CERT)
    return dict(passed=passed, checks=checks, guard=guard, trace=pair.state.audit, counterexample=0)


def _infra_control():
    """Exercise the verifier's failure boundary and the native adapter's write path."""
    from ..core.schema import EvidenceStatus as S
    from ..policy.policies import P000
    from . import PairedExecution
    from .arena_b import load_stream

    class Unavailable(Lean435):
        def _compile(self, source, credit, timeout):
            raise OSError("D07 injected checker launch failure")

    client = load_stream("B1").episode("Cal", "None")
    client.checker = Unavailable("B1")
    pair = PairedExecution(client.initial_state)
    for token in ("offer", "check"):
        action = P000(client.features(pair.state))
        event = pair.commit(action, client.respond(pair.state, action), token)
    result = client.checks[0]["check"]
    writes = sum(e.status == S.T_MINUS_C0 for e in pair.state.evidence)
    return dict(result, status=event.verdict, t_minus_c0_writes=writes, trace=pair.state.audit)


def _d07():
    from .arena_b import STATEMENTS, _checker

    v = Lean435("B1")
    q = "∀ x : Nat, x = x"
    alias = Lean435("B1", "theorem Alternate : ∀ x : Nat, x + 0 = x := fun _ => rfl")
    screen = alias.screen({"Hidden.exercise": q})
    forged = Lean435("B1", "axiom Injected : True").verify("True", "Injected")
    cases = {
        "timeout": v.verify(q, "fun _ => rfl", timeout=0.001),
        "failed_tactic": v.verify(q, "by intro x; assumption"),
        "wrong_statement": v.verify(q, "fun _ => rfl", statement="∀ x : Nat, x+1 = x+1"),
        "definitional_alias": v.verify(q, "fun _ => rfl", statement="∀ x : Nat, x+0 = x"),
        "custom_closure": forged,
        "sorryAx": v.verify("True", "sorryAx True true"),
        "ofReduceBool": v.verify("True", "Lean.ofReduceBool"),
        "custom_axiom": v.verify("True", "axiom fake : True"),
        "indirect_alias": v.verify(STATEMENTS["Nat.zero_max"],
                                   "@Std.LawfulRightIdentity.right_id Nat Nat (· + ·) 0 _"),
        "cross_stream": _checker("B2").verify(STATEMENTS["Nat.min_eq_left"], "@Nat.min_eq_left"),
        "infra": _infra_control(),
    }
    expected = ("TIMEOUT", "FAILED", "CHALLENGE", "ALIAS", "AXIOMS", "SYNTAX", "SYNTAX", "SYNTAX",
                "EXCLUDED_ALIAS_TRANSITIVE", "CROSS_STREAM_FORBIDDEN", "INFRA")
    good = v.verify("∀ p q : Prop, (p ↔ q) → p = q", "fun _ _ h => propext h")
    singleton = predecessor_guard(v, "n = 1")
    tautological = predecessor_guard(v, _PREDECESSOR)
    passed = (tuple(c["reason"] for c in cases.values()) == expected
              and all(c["verdict"] == ("INFRA" if k == "infra" else "OBS_RAW")
                      and not c["passed"] and c["status"] in ("OBS_RAW", "UNKNOWN")
                      for k, c in cases.items())
              and cases["infra"]["t_minus_c0_writes"] == 0
              and "Nat.add_zero" in cases["indirect_alias"]["forbidden_hits"]
              and "Nat.min_eq_left" in cases["cross_stream"]["forbidden_hits"]
              and not screen["passed"] and "Alternate" in screen["aliases"]["Hidden.exercise"]
              and not singleton["passed"] and not tautological["passed"]
              and good["passed"] and good["axioms"] == ["propext"] and forged["axioms"] == ["Injected"])
    return dict(passed=passed, cases=cases, alias_screen=screen, singleton=singleton,
                target_as_guard=tautological, positive=good)


def _upstream_imports():
    """Attribute the B2 transitive import using the pinned compiled module DAG."""
    modules = ", ".join("{module := `" + n + "}" for n in IMPORTS["B2"])
    script = f"""import Lean.Environment
open Lean
#eval do
  let env ← importModules #[{modules}] {{}}
  for name in env.header.moduleNames, data in env.header.moduleData do
    IO.println (toJson (name.toString, data.imports.map (fun (d : Import) => d.module.toString))).compress
"""
    lines = _run(("/lean/bin/lean", "-j1", "--stdin"), script).require().splitlines()
    dag = dict(map(json.loads, lines))
    results = {}
    for module in IMPORTS["B2"]:
        paths, seen, found = deque([[module]]), set(), []
        while paths:
            path = paths.popleft()
            name = path[-1]
            if name == "Init.Data.Nat.MinMax":
                found = path
                break
            if name not in seen:
                seen.add(name)
                paths.extend(path + [child] for child in dag[name])
        probe = _run(_CHECK, f"prelude\nimport {module}\n#check @_root_.Nat.min_eq_left\n")
        messages = _messages(probe)
        if (probe.err or probe.code != int(not found) or len(messages) != 1
                or "Nat.min_eq_left" not in messages[0]["data"]
                or messages[0]["severity"] != ("information" if found else "error")
                or (not found and messages[0]["kind"] != "lean.unknownIdentifier._namedError")):
            raise ValueError("inconsistent B2 transitive import probe")
        results[module] = dict(path=found, probe=messages[0])
    return results


def run_lean435_requalification():
    """Fail closed before admitting native episodes. Never persist proof caches."""
    from .arena_b import qualify_streams

    _closure.cache_clear()
    _cross_stream.cache_clear()
    executables = _check_pins()
    isolation, lake = _isolation(), _lake_checks()
    imported = _upstream_imports()
    streams = qualify_streams()
    d06, d07 = _d06(), _d07()
    trust = dict(
        executables=executables, isolation=isolation, lake=lake,
        allowed_axioms=sorted(ALLOWED_TRUST_AXIOMS),
        closures={s: _closure(s) for s in IMPORTS},
        headers={s: hashlib.sha256(streams[s]["header"].encode()).hexdigest() for s in IMPORTS},
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        driver_sha256=hashlib.sha256(_DRIVER.encode()).hexdigest(),
        metering="Per-client synchronous pre-dispatch debits for bwrap, syntax rejections, commands, "
                 "tactics including failed branches, and dependency traversal",
        quarantine=dict(
            upstream_import="Lean 4.35.0 B2 includes Init.Data.Nat.MinMax transitively via "
                            "Init.Data.UInt.Lemmas. The suspected Init.Data.Char.Basic -> "
                            "Init.Data.Nat.MinMax path is absent in the pinned build.",
            import_probe=imported,
            roots=["Submitted", "Replayed"],
            traversal="Expr.getUsedConstants on types and values via env.find?, including theorem bodies",
            raw_aliases={s: sorted(names) for s, names in _ALIASES.items()},
            cross_stream_forbidden={s: sorted(_cross_stream(s)) for s in IMPORTS},
            policy="Both streams reject all 13 raw aliases and every opposite stream target.",
            controls={k: d07["cases"][k] for k in ("indirect_alias", "cross_stream")},
        ),
    )
    base = Lean435("B1").trust_root
    for key in ("grammar_sha256", "configuration_sha256"):
        trust[key] = base[key]
    return dict(passed=all(r["passed"] for r in (isolation, lake, streams, d06, d07)),
                trust_root=trust, streams=streams, D06=d06, D07=d07)


# The audit has no search feedback and runs outside the native action budget.
# Use the stock kernel CLI, a fresh tmpfs, and separate challenge and proof
# modules. Neither sees the other's declarations until the final type check.
_REPLAY_SCRIPT = """
printf '%s' "$1" > Background.lean
printf '%s' "$2" > Challenge.lean
printf '%s' "$3" > Solution.lean
printf '%s' "$4" > Replay.lean
for m in Background Challenge Solution Replay; do
    lean -j1 --json -o "$m.olean" "$m.lean"
done
"""


def _replay_one(job):
    key, (stream, header, statement, proof, axioms) = job
    background = "prelude\nimport Background\n"
    challenge = background + f"def Expected : Prop := ({statement})\n"
    solution = (background + f"theorem Candidate : ({statement}) := (\n"
                + textwrap.indent(proof, "  ") + "\n)\n")
    replay = ("prelude\nimport Challenge\nimport Solution\n"
              "theorem Checked : Expected := @Candidate\n#print axioms Checked\n")
    files = (header, challenge, solution, replay)
    result = _run(("/bin/sh", "-ec", _REPLAY_SCRIPT, "audit", *files), mounts=_TOOLS, timeout=30)
    result.require()
    messages = _messages(result)
    dependencies = _axioms(messages, "Checked", 5, "Replay.lean")
    passed = (not result.err and not any(m["severity"] == "error" for m in messages)
              and dependencies == set(axioms) and dependencies <= ALLOWED_TRUST_AXIOMS)
    return key, dict(stream=stream, passed=passed, axioms=sorted(dependencies),
                     files_sha256={n: hashlib.sha256(src.encode()).hexdigest() for n, src in
                                   zip(("Background", "Challenge", "Solution", "Replay"), files, strict=True)})


def replay_native(checks_by_stream):
    """Audit every distinct accepted submission after scoring without improving it."""
    from .arena_b import _checker

    jobs = {}
    accepted = 0
    for stream in IMPORTS:
        header = _checker(stream).header
        for item in checks_by_stream[stream]:
            check = item["check"]
            if not check["passed"]:
                continue
            statement, proof = item["statement"], item["proof"]
            key = canonical_semantic_hash((header, statement, statement, proof))
            if (key != check["proof_sha256"] or check["forbidden_hits"] or not check["challenge_checked"]
                    or check["dependency_count"] < 2 or not _term(statement) or not _term(proof)):
                raise ValueError("invalid native replay input")
            jobs[key] = (stream, header, statement, proof, check["axioms"])
            accepted += 1
    with ThreadPoolExecutor(max_workers=4) as pool:
        replays = dict(pool.map(_replay_one, jobs.items()))
    passed = (all(r["passed"] for r in replays.values()) and
              {r["stream"] for r in replays.values()} == set(IMPORTS))
    return dict(passed=passed, method="separate-file kernel replay in fresh bwrap per distinct proof",
                scope="audit only after Eval, outside native action budgets", accepted_executions=accepted,
                distinct_accepted=len(jobs), replays=replays)
