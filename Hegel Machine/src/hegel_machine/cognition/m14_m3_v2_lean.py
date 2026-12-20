"""Offline M3 v2 kernel adapter.

The evaluator supplies ordered, trusted predecessor source and independent
kernel target digests. Cuts that cannot be replayed intact are ineligible.
Only the submitted repair body is untrusted. No discovery or dispatch lives here.
"""
from __future__ import annotations

import atexit
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
import secrets
import shutil
import tempfile
from textwrap import indent
from time import monotonic
from weakref import WeakKeyDictionary, WeakValueDictionary

from . import m14_lean_kernel as kernel
from . import m14_m3_lean as v1
from .m14_contracts import (
    CertifiedArtifact, DomainContractMode, LevelScope, LiveDispatchDisabledError, RefutationRecord,
)
from .m14_m1_lean_runner import assert_zero_live_dispatch, build_certified_artifact

LEAN_ENV = kernel.LEAN_ENV
GATE_A_MODULES = v1.GATE_A_MODULES
SYNTHETIC_V2 = "SYNTHETIC_V2"
REAL_V2 = "REAL_V2"
SYNTHETIC_ORIGIN = "SYNTHETIC_GATE_A_V2_FROM_34_PUBLIC_ONLY"
REAL_ORIGIN = "REAL_GATE_B_V2_EXTRACTED"
W_ALLOWLIST_PATH = v1._INVENTORY.with_name("M14_M3_V2_W_ALLOWLIST.json")
W_ALLOWLIST_SHA256 = "e31f44f7b735388a8377b4423de6751f0d08a68ca63a4525a12b9f1e0e9e754e"
_HELPER = v1._M3.with_name("BprrM3V2.lean")
_M3_SHA = "e17ecda68269e1a41c1be629d1bf21f8602a499b183e406c1ae5df831da50623"
_HELPER_SHA = "2185cc61fece70fe695650b33053428a39fb059c9a1eb9c412d9a4659b0835d4"
_NORM = "BPRR_M3V2_NORM_STMT_JSON: "
_DIGEST = "BPRR_M3V2_TARGET_DIGEST_JSON: "
_HARNESS_NAME = re.compile(r"\b(?:Bprr\w*|M14\w*|bprr\w*)\b")
_MUTATION = "BPRR_M3V2_MUTATION_JSON: "
_BOUNDARY = "BPRR_BOUNDARY_JSON: "
_CARRIER = "BPRR_M3V2_CARRIER_JSON: "
_AXIOMS = "BPRR_M3V2_AXIOMS_JSON: "
_TIMEOUT_CODES = frozenset({-9, -1, 137, 124})
_PROTOCOL_RECORD = re.compile(r"\bBPRR_[A-Z0-9_]*_JSON:")
_UNREPRESENTABLE = "EXC_PREDECESSOR_CUT_UNREPRESENTABLE"
NARROW_GRAMMAR_MODULES = (*v1.NARROW_GRAMMAR_MODULES, "Mathlib.MeasureTheory.Integral.IntegrableOn")


def _offline(root=LEAN_ENV):
    assert_zero_live_dispatch()
    if (root != LEAN_ENV or os.environ.get("AUTHORIZED_LIVE_DISPATCHES", "0") != "0"
            or os.environ.get("CODEX_ROUTER_BACKUP_AUTO_REDEEM", "0") != "0"
            or os.environ.get("PYTHONDONTWRITEBYTECODE", "1") != "1"):
        raise LiveDispatchDisabledError("Expected the pinned offline Gate A-v2 environment")
    kernel._pins(LEAN_ENV)


def _sha(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return sha256(data.encode("ascii")).hexdigest()


def _module_hashes(module):
    path = Path(*kernel._name(module).split("."))
    base = LEAN_ENV / ".lake/packages/mathlib"
    return {"lean_sha256": sha256((base / path.with_suffix(".lean")).read_bytes()).hexdigest(),
            "olean_sha256": sha256((base / ".lake/build/lib" / path.with_suffix(".olean")).read_bytes()).hexdigest()}


def _imports(module):
    """Read only the source import header. Non-Mathlib packages are leaves.

    Mathlib sources are the only possible protected owners. Its dependencies
    cannot import Mathlib. Retain their direct names in the graph digest.
    """
    path = LEAN_ENV / ".lake/packages/mathlib" / Path(*kernel._name(module).split("."))
    depth = 0
    with path.with_suffix(".lean").open(encoding="utf-8") as source:
        for line in source:
            code = ""
            while line:
                if depth:
                    token = re.search(r"/-|-/", line)
                    if token is None:
                        break
                    depth += 1 if token[0] == "/-" else -1
                else:
                    token = re.search(r"/-|--", line)
                    if token is None:
                        code += line
                        break
                    code += line[:token.start()]
                    if token[0] == "--":
                        break
                    depth = 1
                line = line[token.end():]
            words = code.split()
            if not words or words == ["prelude"]:
                continue
            if words[0] != "import":
                return
            if len(words) != 2:
                raise ValueError("Unsupported Mathlib import header")
            yield kernel._name(words[1])
    if depth:
        raise ValueError("Unterminated import header")


def _reachable(roots, direct):
    seen, stack = set(), list(roots)
    while stack:
        module = stack.pop()
        if module not in seen:
            seen.add(module)
            stack.extend(direct.get(module, ()))
    return seen


def _import_graph(roots):
    direct, stack = {}, list(roots)
    while stack:
        module = stack.pop()
        if module.startswith("Mathlib.") and module not in direct:
            direct[module] = tuple(_imports(module))
            stack.extend(direct[module])
    return direct


def _closure_hash(roots, direct):
    return _sha({m: direct.get(m, ()) for m in _reachable(roots, direct)})


def _allowlist(path):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != W_ALLOWLIST_SHA256:
        raise ValueError("W allowlist digest mismatch")
    data = json.loads(raw)
    if (data["mathlib_rev"] != kernel.MATHLIB_REV or _sha(data) != W_ALLOWLIST_SHA256
            or data["schema_version"] != "m14-m3-v2-w-allowlist-v1"
            or tuple(data["narrow_grammar_modules"]) != NARROW_GRAMMAR_MODULES):
        raise ValueError("Invalid W allowlist")
    for module, pins in data["modules"].items():
        if _module_hashes(module) != pins:
            raise ValueError(f"W allowlist module pin mismatch for {module}")
    direct = _import_graph(m for tier in data["tiers"] for m in tier["modules"])
    for tier in data["tiers"]:
        if _closure_hash(tier["modules"], direct) != tier["closure_sha256"]:
            raise ValueError("W import closure mismatch")
    return data, direct


def load_w_allowlist_v2(path=W_ALLOWLIST_PATH, *, root=LEAN_ENV):
    _offline(root)
    return _allowlist(path)[0]


def _select(data, pinned, direct, forbidden, synthesize):
    if isinstance(forbidden, str):
        raise ValueError("Expected a set of family sources")
    forbidden = frozenset(forbidden)
    # Merge before traversal so even paths alternating between inputs survive.
    graph = pinned.copy()
    for module, imports in direct.items():
        if isinstance(imports, str):
            raise ValueError("Expected a list of direct imports")
        graph[module] = (*graph.get(module, ()), *imports)
    for tier in data["tiers"]:
        name, modules = tier["name"], tuple(tier["modules"])
        if not forbidden.isdisjoint(_reachable(modules, graph)):
            continue
        ok = synthesize(name, modules)
        if type(ok) is not bool:
            raise ValueError("Indeterminate synthesis outcome")
        if ok:
            return name
    return None


def select_w_tier_v2(direct_imports_map, family_forbidden_modules, can_synthesize_in_tier):
    """Call can_synthesize_in_tier(tier_name, ordered_modules) in pinned priority order."""
    _offline()
    data, direct = _allowlist(W_ALLOWLIST_PATH)
    return _select(data, direct, direct_imports_map, family_forbidden_modules, can_synthesize_in_tier)


def _hashes():
    hashes = v1._helper_hashes()
    if hashes[1] != _M3_SHA:
        raise RuntimeError("BprrM3.lean pin mismatch")
    if sha256(_HELPER.read_bytes()).hexdigest() != _HELPER_SHA:
        raise RuntimeError("BprrM3V2.lean pin mismatch")
    return (*hashes, _HELPER_SHA)


@lru_cache(maxsize=2)
def _compile(hashes):
    base = v1._compile_helpers(LEAN_ENV, hashes[:2])
    temp = tempfile.TemporaryDirectory(prefix="m14_m3_v2_", dir="/tmp")
    out = Path(temp.name)
    try:
        for name in ("BprrV2.olean", "BprrM3.olean"):
            shutil.copyfile(base / name, out / name)
        result = kernel._sandbox(LEAN_ENV, ["-o", "/helper/BprrM3V2.olean", "--stdin"], 35,
                                 source=_HELPER.read_text(encoding="utf-8"),
                                 helper=out, compile_helper=True)
        if not result.ok or result.diagnostic or hashes != _hashes():
            raise RuntimeError("BprrM3V2 compilation failed\n" + result.diagnostic)
    except BaseException:
        temp.cleanup()
        raise
    atexit.register(temp.cleanup)
    return out


@dataclass(frozen=True)
class _RunResult(kernel._Result):
    spawned: bool
    # Captured before specialization or boundary records are removed.
    process: dict | None = None


def _run(source, seconds=25.0):
    end = monotonic() + seconds
    assert_zero_live_dispatch()
    if seconds <= 0:
        return _RunResult(-1, "", "", True, spawned=False)
    helper = _compile(_hashes())
    seconds = end - monotonic()
    if seconds <= 0:
        return _RunResult(-1, "", "", True, spawned=False)
    try:
        result = kernel._sandbox(LEAN_ENV, ["--stdin"], seconds, source=source, helper=helper)
    except OSError as exc:
        return _RunResult(-1, "", str(exc), False, spawned=False)
    return _RunResult(result.code, result.stdout, result.stderr, result.timed_out, spawned=True)


def _process_evidence(result, nonce):
    if isinstance(result, _RunResult) and result.process is not None:
        return result.process
    # v1 treats unexplained protocol labels as infrastructure failures. Remove
    # only nonce-authenticated records, preserving all other bytes on each stream.
    prefixes = (v1._ABSENT, v1._TARGET, v1._REPLAY, v1._ISPROP, v1._IMPORTS,
                "BPRR_TARGET_JSON: ", "BPRR_REPLAY_JSON: ", _BOUNDARY,
                _DIGEST, _CARRIER, _AXIOMS, _NORM, _MUTATION)
    errors = v1._strip_authenticated(result.stderr, prefixes, nonce)
    crash_with_timeout = bool(result.timed_out and result.code is not None and result.code not in _TIMEOUT_CODES)
    unauth_protocol = bool(_PROTOCOL_RECORD.search(result.stdout) or _PROTOCOL_RECORD.search(errors))
    evidence = dict(exit_code=result.code, stdout=result.stdout, stderr=result.stderr,
                    process_timed_out=result.timed_out, spawned=getattr(result, "spawned", True),
                    diagnostic="\n".join(filter(None, (result.stdout, errors))))
    if crash_with_timeout or unauth_protocol:
        evidence.update(ok=False, reason="lean_infra_error", timed_out=False, infra_error=True)
    elif not result.ok or v1._diagnostic_evidence(result.stdout, errors) == "lean_infra_error":
        evidence.update(v1._process_failure(replace(result, stderr=errors), nonce))
    return evidence


def _env_digest(role, header, prelude_decls, options):
    if role not in ("P", "W", "L"):
        raise ValueError("Invalid environment role")
    if isinstance(prelude_decls, v1.M3LiveCut):
        if role != "L":
            raise ValueError("Installed repairs outside client replay")
        prelude_decls = [prelude_decls.base, prelude_decls.insertions]
    return _sha(["m14-m3-env-v2", kernel._PINS, _hashes(), W_ALLOWLIST_SHA256,
                 role, header, prelude_decls, options])


def m3_v2_env_digest(role, header, prelude_decls, options=""):
    _offline()
    return _env_digest(role, header, prelude_decls, options)


def _world(header, prelude, nonce, options="", *, production=False):
    repairs = ""
    if isinstance(prelude, v1.M3LiveCut):
        prelude, repairs = prelude.base, prelude.insertions
    src = kernel._world(header, prelude)
    for line in src.splitlines()[1:]:
        if line.startswith("import "):
            name = line[7:]
            if name not in GATE_A_MODULES and not (production and name.startswith("Mathlib.")):
                raise ValueError("Import outside the Gate A-v2 public inventory")
    if _HARNESS_NAME.search(header + "\n" + prelude):
        raise ValueError("Harness name in predecessor cut")
    if any(not re.fullmatch(r"set_option (?:maxHeartbeats|maxRecDepth) [1-9]\d*", line)
           for line in options.splitlines()):
        raise ValueError("Unsupported predecessor options")
    # Generated goals must retain binder names such as (zero : Nat).
    return (src.replace("import BprrV2\n", "import BprrM3V2\n", 1)
            .replace("#bprrBegin\n", f'#bprrM3Begin\n#bprrM3Nonce "{nonce}"\n{options}\n', 1)
            .replace("#bprrMarkHeader\n", "#bprrM3MarkHeader\n", 1) + repairs
            + "set_option linter.constructorNameAsVariable false\n")


def _rows(result, nonce, prefixes):
    lines = result.stderr.splitlines()
    if not result.ok or result.stdout.strip() or len(lines) != len(prefixes):
        failure = _process_evidence(result, nonce)
        if v1.lean_infra_error(failure):
            raise RuntimeError(f"Lean infrastructure failure ({result.code}) {failure['diagnostic']}")
        if failure.get("timed_out"):
            raise TimeoutError("Lean receipt timed out")
        raise ValueError(f"Invalid Lean receipt ({result.code}) {failure['diagnostic'][:1200]}")
    rows = [kernel._authenticated(line, prefix, nonce)
            for line, prefix in zip(lines, prefixes, strict=True)]
    if not all(rows):
        raise ValueError("Unauthenticated Lean receipt")
    for row in rows:
        del row["nonce"]
    return rows


def norm_stmts_v2(header: str, prelude_decls: str, names: Sequence[str]) -> list[dict]:
    _offline()
    names = v1._names(names)
    nonce = secrets.token_hex(16)
    src = _world(header, prelude_decls, nonce)
    src += "".join(f"#bprrM3V2NormStmt {name}\n" for name in names)
    rows = _rows(_run(src), nonce, [_NORM] * len(names))
    for row, name in zip(rows, names, strict=True):
        if row["name"] != name or row["norm_stmt"]["v"] != "m14-norm-stmt-v2":
            raise ValueError("Invalid statement receipt")
        row["norm_stmt_sha256"] = _sha(row["norm_stmt"])
    return rows


def _grammar():
    added = (
        ("Algebra/Rings/Fields", "· = ·", "(1 : Nat) = 1"),
        ("Algebra/Rings/Fields", "· ∣ ·", "(2 : Nat) ∣ 4"),
        ("Sets/Finset/List/Comb", "Set.MapsTo", "Set.MapsTo (fun n : Nat => n) ∅ ∅"),
        ("Sets/Finset/List/Comb", "Set.InjOn", "Set.InjOn (fun n : Nat => n) ∅"),
        ("Sets/Finset/List/Comb", "Set.SurjOn", "Set.SurjOn (fun n : Nat => n) ∅ ∅"),
        ("Topology", "ContinuousOn", "ContinuousOn (fun x : Real => x) ∅"),
        ("Topology", "ContinuousAt", "ContinuousAt (fun x : Real => x) 0"),
        ("Topology", "Filter.Tendsto", "Filter.Tendsto (fun n : Nat => n) Filter.atTop Filter.atTop"),
        ("Topology", "Filter.Eventually", "Filter.Eventually (fun n : Nat => 0 ≤ n) Filter.atTop"),
        ("Analysis/Measure", "MeasurableSet", "MeasurableSet (∅ : Set Nat)"),
        ("Analysis/Measure", "MeasureTheory.AEStronglyMeasurable",
         "MeasureTheory.AEStronglyMeasurable (fun _ : Nat => (0 : Real)) (0 : MeasureTheory.Measure Nat)"),
        ("Analysis/Measure", "MeasureTheory.IntegrableOn",
         "MeasureTheory.IntegrableOn (fun _ : Nat => (0 : Real)) (∅ : Set Nat) (0 : MeasureTheory.Measure Nat)"),
        ("Analysis/Measure", "Convex", "Convex Real (∅ : Set Real)"),
        ("Analysis/Measure", "Summable", "Summable (fun _ : Nat => (0 : Real))"),
        ("Bounded Combinators", "Not(atom)", "¬ ((1 : Nat) < 0)"),
        ("Bounded Combinators", "Ball(s, atom)", "∀ x ∈ (∅ : Set Nat), 0 ≤ x"),
    )
    narrow = {"MeasurableSet": NARROW_GRAMMAR_MODULES[0],
              "MeasureTheory.AEStronglyMeasurable": NARROW_GRAMMAR_MODULES[2],
              "MeasureTheory.IntegrableOn": NARROW_GRAMMAR_MODULES[4]}
    entries = list(v1.M3_GUARD_GRAMMAR_V1_TEMPLATES)
    for family, head, expr in added:
        index = 1 + sum(t.family == family for t in entries)
        entries.append(v1.GuardTemplate(f"{family}/{index:02d}", family, head, head in narrow,
                                        narrow.get(head), expr))
    return tuple(entries)


M3_GUARD_GRAMMAR_V2 = _grammar()


def verify_guard_grammar_63_is_prop(root=LEAN_ENV) -> dict:
    """The narrow imports exist only here. Every queried declaration is synthesized below."""
    _offline(root)
    _allowlist(W_ALLOWLIST_PATH)
    checks = {}
    for narrow, modules in ((False, GATE_A_MODULES), (True, NARROW_GRAMMAR_MODULES)):
        nonce = secrets.token_hex(16)
        header = "\n".join(f"import {name}" for name in modules)
        src = _world(header, "", nonce, production=narrow)
        templates = [t for t in M3_GUARD_GRAMMAR_V2 if bool(t.narrow_module) == narrow]
        for i, t in enumerate(templates):
            src += kernel._expected(f"M3Guard{i}", t.synthetic_prop_expr)
            src += f"#bprrM3CheckIsProp M3Guard{i}\n"
        rows = _rows(_run(src), nonce, [v1._ISPROP] * len(templates))
        for i, (t, row) in enumerate(zip(templates, rows, strict=True)):
            if row != {"name": f"M3Guard{i}", "is_prop": True}:
                raise ValueError(f"Invalid proposition for {t.template_id}")
            checks[t.template_id] = True
    return dict(ok=len(checks) == 63, is_prop=checks, public_modules=GATE_A_MODULES,
                narrow_modules=NARROW_GRAMMAR_MODULES, candidate_theorems_inspected=0,
                fixture_origin=SYNTHETIC_ORIGIN)


@dataclass(frozen=True)
class MutationBindingV2:
    full_target_type: str
    full_type_digest: str
    deleted_target_type: str
    deleted_type_digest: str
    deleted_hyp_index: int
    original_guard: str
    level_params: tuple[str, ...]
    telescope: TelescopeV2
    deleted_premise_position: int | None = None


@dataclass(frozen=True)
class PCutV2:
    header: str
    prelude_decls: str
    options: str
    target_type: str
    expected_type_digest: str
    level_params: tuple[str, ...]
    env_digest: str
    originals: tuple[str, ...]
    capabilities: tuple[tuple[str, bool], ...]
    fixture_origin: str
    mutation: MutationBindingV2 | None = None


@dataclass(frozen=True)
class WitnessCutV2:
    p: PCutV2
    tier: str
    header: str
    env_digest: str
    carrier_count: int
    carriers: tuple[str, ...]
    arguments: tuple[str, ...]
    instances: tuple[str, ...]
    instance_digests: tuple[str, ...]
    probes: tuple[tuple[str, tuple[str, ...], bool], ...]
    forbidden_modules: frozenset[str]


# A digest by itself is public data. Require the live result of authenticated replay.
_verified = WeakValueDictionary()


def _authenticated_cut(cut, kind):
    if type(cut) is not kind or _verified.get(id(cut)) is not cut:
        raise ValueError("Unauthenticated environment")


def _production(mode, fixture_origin, allow_production_imports):
    if mode == SYNTHETIC_V2 and fixture_origin == SYNTHETIC_ORIGIN and allow_production_imports is False:
        return False
    if mode == REAL_V2 and fixture_origin == REAL_ORIGIN and allow_production_imports is True:
        return True
    raise ValueError("Invalid fixture origin or production import grant")


def _absence(originals):
    if not originals:
        raise ValueError("Empty family originals")
    return f"#bprrM3AssertAbsent [{', '.join(originals)}]\n"


def _target_source(expr):
    kernel._validate_body(expr)
    return (kernel._expected("M3OriginalType", expr)
            + "#bprrM3V2TargetDigest M3OriginalType\n")


def _check_snapshot(absence, row, originals):
    if (absence != {"absent_verified": list(originals)} or row["name"] != "M3OriginalType"
            or row["is_prop"] is not True or type(row["level_params"]) is not list):
        raise ValueError("Invalid family absence or target receipt")
    return kernel._target_digest(row)


def _check_term(row, name, originals):
    if (row["name"] != name or not row.get("body_repr") or row["replayed"] < 1
            or not kernel._ALLOWED_AXIOMS.issuperset(row["axioms"])
            or not set(originals).isdisjoint(row["dependencies"])):
        raise ValueError("Invalid kernel term or axiom closure")
    return _sha(row)


def _snapshot(header, prelude, target_type, originals, options, production, mutation_src=""):
    nonce = secrets.token_hex(16)
    src = _world(header, prelude, nonce, options, production=production)
    src += _absence(originals) + _target_source(target_type) + mutation_src
    src += "#bprrM3V2CheckTermAxioms M3OriginalType\n#bprrM3InspectImports\n"
    prefixes = (v1._ABSENT, _DIGEST, *((_MUTATION,) if mutation_src else ()), _AXIOMS, v1._IMPORTS)
    absent, row, *mutation, axioms, caps = _rows(_run(src), nonce, prefixes)
    _check_term(axioms, "M3OriginalType", originals)
    if any(type(caps.get(k)) is not bool for k in v1._CAPS):
        raise ValueError("Missing P tactic capabilities")
    return (_check_snapshot(absent, row, originals), tuple(row["level_params"]), tuple(sorted(caps.items())),
            mutation[0] if mutation else None)


def target_digest_v2(header, prelude_decls, target_type, *, family_orig_names, options=""):
    """Independent synthetic reference. An imports-only probe has no authority over a P cut."""
    _offline()
    return _snapshot(header, prelude_decls, target_type, v1._names(family_orig_names), options, False)[0]


def verify_p_cut_target_roundtrip(
    header, prelude_decls, target_type, expected_type_digest, *, family_orig_names,
    expected_env_digest, expected_level_params: Sequence[str] | None = None,
    options="", mode=SYNTHETIC_V2, fixture_origin=SYNTHETIC_ORIGIN,
    allow_production_imports=False, telescope: TelescopeV2 | None = None,
    full_target_type=None, expected_full_type_digest=None, deleted_hyp_index=None,
    original_guard=None, deleted_premise_position=None,
) -> PCutV2:
    """A standalone target can certify a cut, but only a checked deletion authorizes admission."""
    _offline()
    production = _production(mode, fixture_origin, allow_production_imports)
    originals = v1._names(family_orig_names)
    digest = _env_digest("P", header, prelude_decls, options)
    if digest != expected_env_digest:
        raise ValueError(f"{_UNREPRESENTABLE} P environment mismatch")
    mutation_src = ""
    if any(x is not None for x in (telescope, full_target_type, expected_full_type_digest,
                                    deleted_hyp_index, original_guard, deleted_premise_position)):
        if (type(telescope) is not TelescopeV2 or telescope.deleted_target != target_type
                or type(deleted_hyp_index) is not int or not 0 <= deleted_hyp_index <= len(telescope.premises)
                or any(type(x) is not str or not x.strip()
                       for x in (full_target_type, expected_full_type_digest, original_guard))):
            raise ValueError("Incomplete mutation binding")
        kernel._validate_body(full_target_type)
        reinserted = telescope.reinsert(deleted_hyp_index, original_guard, deleted_premise_position)
        mutation_src = (kernel._expected("M3FullOriginal", full_target_type)
                        + kernel._expected("M3ReinsertedFull", reinserted.deleted_target)
                        + f"#bprrM3V2CheckMutation M3FullOriginal M3OriginalType {deleted_hyp_index} "
                          "M3ReinsertedFull\n")
    try:
        target, levels, caps, row = _snapshot(
            header, prelude_decls, target_type, originals, options, production, mutation_src)
    except TimeoutError as exc:
        raise TimeoutError(f"{_UNREPRESENTABLE} {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"{_UNREPRESENTABLE} {exc}") from exc
    if target != expected_type_digest:
        raise ValueError(f"{_UNREPRESENTABLE} expected_type_digest mismatch")
    if expected_level_params is not None and (isinstance(expected_level_params, (str, bytes))
                                              or tuple(expected_level_params) != levels):
        raise ValueError(f"{_UNREPRESENTABLE} level_params mismatch")
    binding = None
    if mutation_src:
        def mutation_digest(which):
            return kernel._target_digest({k: row[which + "_" + k] for k in ("target_repr", "target_context")})

        if (not row or row.get("name") != "M3FullOriginal" or row.get("deleted_name") != "M3OriginalType"
                or row.get("level_params") != list(levels) or type(row.get("deleted_hyp_index")) is not int
                or row["deleted_hyp_index"] != deleted_hyp_index
                or type(row.get("explicit_prop_hyp_count")) is not int
                or row["explicit_prop_hyp_count"] < max(2, deleted_hyp_index + 1)
                or mutation_digest("deleted") != target or mutation_digest("full") != expected_full_type_digest):
            raise ValueError(f"{_UNREPRESENTABLE} mutation receipt or full type mismatch")
        binding = MutationBindingV2(full_target_type, expected_full_type_digest, target_type, target,
                                    deleted_hyp_index, original_guard, levels, telescope,
                                    reinserted._positions[deleted_hyp_index])
    p = PCutV2(header, prelude_decls, options, target_type, target, levels, digest, originals,
               caps, fixture_origin, binding)
    _verified[id(p)] = p
    return p


def _carrier_source(p, count, instances=()):
    full = (kernel._expected("M3FullOriginal", p.mutation.full_target_type)
            + "#bprrM3V2TargetDigest M3FullOriginal\n" if p.mutation else "")
    return (_target_source(p.target_type) + full + f"#bprrM3V2Carrier M3OriginalType {count}\n"
            + "".join(f"#bprrM3V2CheckTermAxioms {n}\n" for n in instances))


def _check_recipe(p, rows, instances):
    absent, target, *rest = rows
    digest = _check_snapshot(absent, target, p.originals)
    if digest != p.expected_type_digest or tuple(target["level_params"]) != p.level_params:
        raise ValueError("W expected_type_digest mismatch")
    if p.mutation:
        full = rest.pop(0)
        if (full["name"] != "M3FullOriginal" or full["is_prop"] is not True
                or full["level_params"] != list(p.level_params)
                or kernel._target_digest(full) != p.mutation.full_type_digest):
            raise ValueError("W full target mismatch")
    recipe, *terms = rest
    if recipe["name"] != "M3OriginalType" or type(recipe["found"]) is not bool:
        raise ValueError("Invalid synthesis receipt")
    return recipe, tuple(_check_term(row, name, p.originals)
                         for row, name in zip(terms, instances, strict=True))


def _carrier_prefixes(p, instances):
    return (v1._ABSENT, _DIGEST, *((_DIGEST,) if p.mutation else ()), _CARRIER, *([_AXIOMS] * len(instances)))


def _w_header(p, modules, direct, production):
    if not production:
        # Gate A never directly imports a non-public W module. A redundant root
        # can be omitted only when a public root of this exact tier imports it.
        public = [m for m in modules if m in GATE_A_MODULES]
        if not set(modules) <= _reachable(public, direct):
            return None
        modules = public
    return "\n".join([*(f"import {name}" for name in modules), p.header])


def verify_w_environment_isolation(
    p: PCutV2, *, carrier_count: int, family_forbidden_modules, expected_env_digest=None,
    allow_production_imports=False,
) -> WitnessCutV2:
    """Find the first admissible joint specialization. Cold-check each actual dictionary."""
    _offline()
    _authenticated_cut(p, PCutV2)
    production = p.fixture_origin == REAL_ORIGIN
    if (production is not allow_production_imports or type(carrier_count) is not int or carrier_count < 0
            or isinstance(family_forbidden_modules, str) or not family_forbidden_modules):
        raise ValueError("Missing W constraints or grant")
    forbidden = frozenset(v1._names(family_forbidden_modules))
    if not forbidden:
        raise ValueError("Missing family sources")
    p_roots = tuple(line.split()[1] for line in p.header.splitlines() if line.strip().startswith("import "))
    if not forbidden.isdisjoint(_reachable(p_roots, _import_graph(p_roots))):
        raise ValueError("Forbidden module in P header")
    data, direct = _allowlist(W_ALLOWLIST_PATH)
    probes = []
    chosen = None

    def probe(header, instances=()):
        nonce = secrets.token_hex(16)
        src = _world(header, p.prelude_decls, nonce, p.options, production=production)
        src += _absence(p.originals) + _carrier_source(p, carrier_count, instances)
        # Replay the whole local delta even when no dictionary is needed.
        src += "#bprrM3V2CheckTermAxioms M3OriginalType\n"
        rows = _rows(_run(src), nonce, (*_carrier_prefixes(p, instances), _AXIOMS))
        _check_term(rows.pop(), "M3OriginalType", p.originals)
        return _check_recipe(p, rows, instances)

    def synthesize(tier, modules):
        nonlocal chosen
        header = _w_header(p, modules, direct, production)
        if header is None:
            return False
        recipe, _ = probe(header)
        probes.append((tier, tuple(recipe["missing"]), recipe["found"]))
        if not recipe["found"]:
            return False
        digest = _env_digest("W", header, p.prelude_decls, p.options)
        if expected_env_digest is not None and digest != expected_env_digest:
            raise ValueError("W environment mismatch")
        instances = v1._names(recipe["instances"])
        cold, ids = probe(header, instances)
        if recipe != cold or len(recipe["carriers"]) != carrier_count:
            raise ValueError("Unstable W carrier replay")
        chosen = WitnessCutV2(p, tier, header, digest, carrier_count, tuple(recipe["carriers"]),
                              tuple(recipe["arguments"]), instances, ids, tuple(probes), forbidden)
        return True

    if not _select(data, direct, {}, forbidden, synthesize):
        raise ValueError("No admissible carrier recipe")
    _verified[id(chosen)] = chosen
    return chosen


@dataclass(frozen=True, eq=False)
class PublicCarrierV2:
    """Only the public import and specialization recipe crosses into a CEX probe."""

    p: PCutV2
    header: str
    carrier_count: int
    arguments: tuple[str, ...]


def public_carrier_v2(w: WitnessCutV2) -> PublicCarrierV2:
    _offline()
    _authenticated_cut(w, WitnessCutV2)
    if w.p.fixture_origin != SYNTHETIC_ORIGIN:
        raise ValueError("Public search is synthetic only at Gate A-v2")
    # Never transfer the removed guard or full original into the public recipe.
    p = replace(w.p, mutation=None)
    _verified[id(p)] = p
    public = PublicCarrierV2(p, w.header, w.carrier_count, w.arguments)
    _verified[id(public)] = public
    return public


@dataclass(frozen=True)
class TelescopeV2:
    """Replay the complete deleted kernel target in P.

    A premise position is the number of preceding value binders. Preserve
    implicit binders in universal goals, applying concrete coordinates explicitly.
    """

    variables: tuple[tuple[str, str], ...]
    premises: tuple[str, ...]
    conclusion: str
    parameters: str = ""
    binder_kinds: tuple[str, ...] = ()
    premise_positions: tuple[int, ...] = ()

    def __post_init__(self):
        if (not self.variables or not self.premises or len(dict(self.variables)) != len(self.variables)
                or any(not kernel._IDENTIFIER.fullmatch(n) for n, _ in self.variables)):
            raise ValueError("Incomplete telescope")
        for expr in (*self.premises, self.conclusion, *(t for _, t in self.variables)):
            kernel._validate_body(expr)
        if self.parameters:
            kernel._validate_body(self.parameters)
        if any(_HARNESS_NAME.search(text) for text in (
                self.parameters, *(n for n, _ in self.variables),
                *(t for _, t in self.variables), *self.premises, self.conclusion)):
            raise ValueError("Harness name in telescope")
        for name, _ in self.variables:
            kernel._validate_body(name)
        if self.binder_kinds and (len(self.binder_kinds) != len(self.variables) or any(
                k not in ("default", "implicit", "strictImplicit") for k in self.binder_kinds)):
            raise ValueError("Invalid value binder kinds")
        positions = self.premise_positions
        if positions and (len(positions) != len(self.premises)
                          or any(type(i) is not int or not 0 <= i <= len(self.variables) for i in positions)
                          or tuple(sorted(positions)) != positions):
            raise ValueError("Invalid premise order")

    @property
    def interleaved(self):
        return any(pos < len(self.variables) for pos in self.premise_positions)

    @property
    def _positions(self):
        return self.premise_positions or (len(self.variables),) * len(self.premises)

    def _values(self):
        brackets = {"default": "()", "implicit": "{}", "strictImplicit": "⦃⦄"}
        kinds = self.binder_kinds or ("default",) * len(self.variables)
        return [f"{brackets[k][0]}{name} : {ty}{brackets[k][1]}"
                for (name, ty), k in zip(self.variables, kinds, strict=True)]

    @property
    def binders(self):
        return " ".join([self.parameters, *self._values()]).strip()

    @property
    def prefix(self):
        return self._render_prefix()

    def _fresh_guard_alias(self, *extra):
        texts = (
            self.parameters,
            *(name for name, _ in self.variables),
            *(ty for _, ty in self.variables),
            *self.premises,
            self.conclusion,
            *extra,
        )
        alias = "M14OriginalGuard"
        suffix = 0
        while any(alias in text for text in texts):
            alias = f"M14OriginalGuard_{suffix}"
            suffix += 1
        return alias

    def _render_prefix(self, *, guard_index=None, guard_alias=None):
        if guard_index is not None and guard_alias is None:
            guard_alias = self._fresh_guard_alias()
        values = self._values()
        parts, start = [], 0
        groups = zip((*self._positions, len(values)), (*self.premises, None), strict=True)
        for index, (end, premise) in enumerate(groups):
            binders = " ".join(values[start:end])
            if not parts:
                binders = (self.parameters + " " + binders).strip()
            if binders:
                parts.append(f"∀ {binders}, ")
            if index == guard_index:
                parts.append(f"let {guard_alias} : Prop := ({premise}); ")
            elif premise is not None:
                parts.append(f"({premise}) → ")
            start = end
        return "".join(parts)

    @property
    def deleted_target(self):
        return f"{self.prefix}({self.conclusion})"

    def reinsert(self, index, guard, position=None):
        """Restore one premise, retaining the scopes of all surviving premises."""
        positions = self._positions
        if position is None:
            position = positions[index] if index < len(positions) else len(self.variables)
        return replace(self, premises=(*self.premises[:index], guard, *self.premises[index:]),
                       premise_positions=(*positions[:index], position, *positions[index:]))

    def domain_goal(self, guard, binding):
        """Resolve the removed guard in the same scope used by the mutation check."""
        if type(binding) is not MutationBindingV2 or binding.telescope != self:
            raise ValueError("Missing authenticated mutation binding")
        kernel._validate_body(guard)
        original = binding.original_guard
        if _HARNESS_NAME.search(guard) or _HARNESS_NAME.search(original):
            raise ValueError("Harness name in guard")
        position = binding.deleted_premise_position
        if position is not None and position < len(self.variables):
            # A later value binder can shadow an unqualified predecessor name.
            index = binding.deleted_hyp_index
            full = self.reinsert(index, original, position)
            alias = full._fresh_guard_alias(guard)
            prefix = full._render_prefix(guard_index=index, guard_alias=alias)
            return f"{prefix}(({guard}) ↔ {alias})"
        if self.interleaved:
            return f"{self.prefix}(({guard}) ↔ ({original}))"
        h = " ∧ ".join(f"({x})" for x in self.premises)
        return f"∀ {self.binders}, (({h}) ∧ ({guard})) ↔ (({h}) ∧ ({original}))"

    def concrete(self, arguments, expr, point=None, earlier=()):
        if bool(self.parameters) != bool(arguments):
            raise ValueError("Incomplete carrier application")
        for values in (*earlier, *((point,) if point is not None else ())):
            if len(values) != len(self.variables):
                raise ValueError("Invalid point arity")
            for value in values:
                kernel._validate_body(value)
        specialization = _Specialization(self, arguments)
        return v1.M3Admission._concrete(specialization, expr, point, earlier)

    def concrete_premises_and(self, arguments, tail, point, earlier=()):
        """Close each premise at its original prefix, outside the full-point lambda."""
        extra, target = self.concrete(arguments, tail, point, earlier)
        values = self._values()
        declarations, premises = [], []
        for i, (pos, premise) in enumerate(zip(self._positions, self.premises, strict=True)):
            # A declaration allows Lean to specialize universe parameters at the
            # application, including when the premise precedes every value binder.
            name = f"_root_.M14Premise{i}"
            binders = " ".join(values[:pos])
            declarations.append(
                f"noncomputable abbrev {name} {self.parameters} {binders} : Prop := ({premise})")
            args = " ".join(f"({arg})" for arg in (*arguments, *point[:pos]))
            premises.append(f"(@{name} {args})")
        return "\n".join([*declarations, extra]), f"({' ∧ '.join(premises)}) ∧ ({target})"


@dataclass(frozen=True)
class _Specialization:
    telescope: TelescopeV2
    parameter_args: tuple[str, ...]
    prelude_decls: str = ""

    @property
    def parameters(self):
        return self.telescope.parameters

    @property
    def variables(self):
        return self.telescope.variables

    _binders = v1.M3Admission._binders


@dataclass(frozen=True)
class M3ClientV2(v1.M3Client):
    header: str = ""
    options: str = ""
    expected_cut_digest: str = ""


@dataclass(frozen=True)
class M3AdmissionV2:
    witness_cut: WitnessCutV2
    telescope: TelescopeV2
    world_id: str
    decl_name: str
    original_guard: str
    inhabit_tactics: str
    separation_proof: str
    negative_witness: tuple[str, ...]
    positive_witnesses: tuple[tuple[str, ...], ...]
    refutation: RefutationRecord
    refutation_proof: str
    clients: tuple[M3ClientV2, M3ClientV2]
    inhabit_in_w: bool = False
    domain_proof: str = "intros; exact Iff.rfl"
    domain_mode: DomainContractMode = DomainContractMode.EXACT_RECOVERY
    negative_proof: str = "decide +kernel"
    positive_proofs: tuple[str, ...] = ("decide +kernel",) * 3
    family_coverage: tuple[str, str] | None = None
    prior_artifact: CertifiedArtifact | None = None


@dataclass(frozen=True)
class _Environment:
    role: str
    header: str
    prelude: str | v1.M3LiveCut
    options: str
    digest: str
    p: PCutV2
    specialization: WitnessCutV2 | PublicCarrierV2 | None = None


def _proof_env(p):
    return _Environment("P", p.header, p.prelude_decls, p.options, p.env_digest, p)


def _concrete_env(w):
    p = w.p
    if isinstance(w, PublicCarrierV2):
        role = "P" if w.header == p.header else "W_pub"
        digest = _env_digest("W" if role == "W_pub" else "P", w.header, p.prelude_decls, p.options)
    else:
        role = "P" if w.tier == "W0_P" else "W"
        digest = p.env_digest if role == "P" else w.env_digest
    return _Environment(role, w.header, p.prelude_decls, p.options, digest, p, w)


def _start(env, nonce):
    p = env.p
    src = _world(env.header, env.prelude, nonce, env.options, production=p.fixture_origin == REAL_ORIGIN)
    src += _absence(p.originals)
    w = env.specialization
    if w:
        # Public re-synthesis has no private checks, saved instance terms or verdicts.
        instances = w.instances if isinstance(w, WitnessCutV2) else ()
        src += _carrier_source(p, w.carrier_count, instances)
    return src


class _InvalidSpecialization(ValueError):
    def __init__(self, message, process):
        super().__init__(message)
        self.process = process


def _launch(env, src, nonce, seconds):
    result = _run(src, seconds)
    process = _process_evidence(result, nonce)
    result = replace(result, process=process)
    w = env.specialization
    if w is None or process.get("infra_error") or process.get("timed_out"):
        return result
    private = isinstance(w, WitnessCutV2)
    instances = w.instances if private else ()
    prefixes = _carrier_prefixes(env.p, instances)
    lines = result.stderr.splitlines(True)
    header = "".join(lines[:len(prefixes)])
    # A mathematical proof failure after the authenticated prefix is handled
    # by the ordinary decoder. Missing or changed specialization always halts.
    try:
        rows = _rows(_RunResult(0, "", header, False, result.spawned), nonce, prefixes)
        recipe, identities = _check_recipe(env.p, rows, instances)
        if (not recipe["found"] or tuple(recipe["arguments"]) != w.arguments
                or private and identities != w.instance_digests):
            raise ValueError("Changed specialization")
    except ValueError as exc:
        raise _InvalidSpecialization(str(exc), process) from exc
    return replace(result, stderr="".join([lines[0], *lines[len(prefixes):]]))


def _boundary_fields(boundary, tagged, conclusion, suffix=""):
    if (not boundary or not tagged or not conclusion
            or tagged.get("name") != "M14Tagged" + suffix
            or conclusion.get("name") != "M14Conclusion" + suffix
            or type(tagged.get("level_params")) is not list
            or tagged["level_params"] != conclusion.get("level_params")
            or any("target_repr" not in r or "target_context" not in r for r in (tagged, conclusion))):
        return None
    return dict(boundary_is_prop=all(r.get("is_prop") is True for r in (boundary, tagged, conclusion)),
                boundary_digest=kernel._target_digest(tagged),
                conclusion_digest=kernel._target_digest(conclusion),
                boundary_level_params=tuple(tagged["level_params"]))


def _positive(env, target, body, seconds, *, decl="m3_check", repairs=(), extra="", preamble=(),
              public_probe=False, boundary_src="", expected_boundary=None):
    end = monotonic() + seconds
    nonce = secrets.token_hex(16)
    if env.role in ("W", "W_pub") and (not boundary_src or not expected_boundary):
        raise ValueError("Missing proposed boundary for W")
    src = _start(env, nonce) + boundary_src + extra + "\n" + "\n".join(preamble) + "\n"
    src += f"#bprrFresh {kernel._name(decl)}\n"
    src += kernel._expected("M14Goal", target).replace("#bprrTarget", "#bprrM3Target")
    if public_probe:
        src += "#bprrM3CheckIsProp M14Goal\n"
    src += f'#bprrM3Prove M14Goal {decl} "by\n'
    start = src.count("\n") + 1
    src += indent(v1._tactics(body), "  ") + '"\n'
    src += f"#bprrM3CheckPosMulti M14Goal {decl} using [{', '.join(repairs)}]\n"
    result = _launch(env, src, nonce, end - monotonic())
    process = _process_evidence(result, nonce)
    if process.get("infra_error"):
        return process
    if process.get("timed_out"):
        return dict(process, proof_start_line=start) if public_probe else process
    boundary = {}
    if boundary_src:
        # _launch retained the absence row. Authenticate the next three rows
        # before handing the ordinary target and replay to the v1 decoder.
        lines = result.stderr.splitlines(True)
        if len(lines) >= 4:
            boundary = _boundary_fields(kernel._authenticated(lines[1], _BOUNDARY, nonce),
                                        kernel._authenticated(lines[2], _DIGEST, nonce),
                                        kernel._authenticated(lines[3], _DIGEST, nonce))
        if not boundary:
            return dict(process, ok=False, reason="invalid_boundary", timed_out=False)
        if (not boundary["boundary_is_prop"]
                or (expected_boundary is not None and boundary["boundary_digest"] != expected_boundary)
                or boundary["boundary_level_params"] != env.p.level_params):
            if env.role == "W_pub":
                raise ValueError("Public W guard boundary mismatch")
            return dict(process, ok=False, reason="boundary_mismatch", timed_out=False, **boundary)
        result = replace(result, stderr="".join(lines[:1] + lines[4:]))
    if public_probe and not result.timed_out:
        lines = result.stderr.splitlines(True)
        # A non-Prop or ill-typed guard must never advance to a universal probe.
        if (len(lines) < 3 or kernel._authenticated(lines[2], v1._ISPROP, nonce)
                != {"nonce": nonce, "name": "M14Goal", "is_prop": True}):
            raise ValueError("Public goal is not a well-formed proposition")
        result = replace(result, stderr="".join(lines[:2] + lines[3:]))
    receipt = v1._decode(result, nonce, env.p.originals, repairs)
    if receipt.get("target_verified"):
        target_row = kernel._authenticated(result.stderr, v1._TARGET, nonce)
        receipt["target_digest"] = kernel._target_digest(target_row)
    if (public_probe and boundary and env.role == "P"
            and receipt.get("target_digest") != boundary["conclusion_digest"]):
        raise ValueError("Public universal target mismatch")
    receipt.update(boundary, spawned=result.spawned, proof_start_line=start, env_digest=env.digest,
                   absent_verified=env.p.originals if receipt["ok"] or receipt.get("target_verified") else ())
    if receipt["ok"] and not v1.l5_quarantine_verified(receipt, env.p.originals):
        return dict(process, ok=False, reason="BPRR_M3_LEAKED_ORIGINAL", timed_out=False)
    return dict(receipt, **process)


def _boundary_source(telescope, proposed, suffix=""):
    tagged, prefix, conclusion = (name + suffix for name in ("M14Tagged", "M14Prefix", "M14Conclusion"))
    return (kernel._expected(tagged, proposed + f"BprrV2.ConclTag ({telescope.conclusion})")
            + kernel._expected(prefix, proposed + "False")
            + kernel._expected(conclusion, proposed + f"({telescope.conclusion})")
            + f"#bprrCheckBoundary {tagged} {prefix} {conclusion}\n"
            + f"#bprrM3V2TargetDigest {tagged}\n#bprrM3V2TargetDigest {conclusion}\n")


def _audit(env, src, seconds, *, boundary=False):
    nonce = secrets.token_hex(16)
    result = _launch(env, _start(env, nonce) + src, nonce, seconds)
    process = _process_evidence(result, nonce)
    if process.get("infra_error") or process.get("timed_out"):
        return process
    prefixes = [v1._ABSENT]
    if boundary:
        prefixes += [_BOUNDARY, _DIGEST, _DIGEST]
    prefixes.append("BPRR_TARGET_JSON: ")
    if result.ok:
        prefixes.append("BPRR_REPLAY_JSON: ")
    lines = result.stderr.splitlines()
    rows = [kernel._authenticated(line, prefix, nonce) for line, prefix in zip(lines, prefixes)]
    if (len(lines) != len(prefixes) or not all(rows)
            or rows[0].get("absent_verified") != list(env.p.originals)):
        return dict(process, ok=False, reason="invalid_audit", timed_out=False)
    receipt = dict(kernel._receipt(result, nonce), **process) if result.ok else process
    if boundary:
        fields = _boundary_fields(*rows[1:4])
        if not fields:
            return dict(process, ok=False, reason="invalid_boundary", timed_out=False)
        receipt.update(fields)
    return dict(receipt, absent_verified=env.p.originals)


def _check_task(task, p, originals, installed):
    t, ref, prior = task.telescope, task.refutation, task.prior_artifact
    binding = p.mutation
    if (binding is None or t != binding.telescope or task.original_guard != binding.original_guard
            or binding.deleted_target_type != p.target_type
            or binding.deleted_type_digest != p.expected_type_digest or binding.level_params != p.level_params):
        raise ValueError("Missing authenticated mutation binding")
    if (not re.fullmatch(r"m3_decl_(?:P\d{3}_[HL]|S\d{3}_[ABC])", task.decl_name)
            or not task.world_id or originals != p.originals
            or len(originals) != (2 if task.decl_name.startswith("m3_decl_P") else 3)
            or t.deleted_target != p.target_type
            or task.domain_mode != DomainContractMode.EXACT_RECOVERY
            or len(task.positive_witnesses) != 3 or len(task.positive_proofs) != 3
            or len(set(task.positive_witnesses)) != 3):
        raise ValueError("Invalid family or deleted telescope")
    if ((ref.world_id, ref.decl_name, ref.decl_version) != (task.world_id, task.decl_name, "deleted-v0")
            or ref.target_digest != p.expected_type_digest
            or ref.level_scope != (LevelScope.POLYMORPHIC if p.level_params else LevelScope.MONOMORPHIC)):
        raise ValueError("Full-scope P refutation required")
    names = v1._names((task.decl_name, *(c.name for c in task.clients), *installed))
    if (len(task.clients) != 2 or not set(names).isdisjoint(originals)
            or any(type(c) is not M3ClientV2 or len(c.arguments) != 1 + int(prior is not None)
                   or c.expected_cut_digest != _env_digest("L", c.header, c.prelude_decls, c.options)
                   for c in task.clients)):
        raise ValueError("Missing or mismatched L base cut")
    if set(installed) != ({prior.decl_name} if prior else set()):
        raise ValueError("Wrong installed repair roles")
    if prior:
        _authenticated_cut(installed[prior.decl_name], v1.M3InstalledRepair)
    if prior and (not task.decl_name.endswith("_B") or prior.decl_name != task.decl_name[:-1] + "A"
                  or prior.world_id != task.world_id or prior.decl_version != "repaired-v1"
                  or installed[prior.decl_name].artifact != prior):
        raise ValueError("Wrong installed joint predecessor")


def verify_m3_v2_16op_admission(
    task: M3AdmissionV2, *, family_orig_names: Sequence[str], guard: str, proof_body: str,
    timeout: float = 25.0, remaining_budget_sec: Callable[[], float] | None = None,
    installed_artifacts: Mapping[str, v1.M3InstalledRepair] | None = None,
    mode=SYNTHETIC_V2, fixture_origin=SYNTHETIC_ORIGIN, allow_production_imports=False,
) -> dict:
    """Reserve the same 16 operations on every branch. Each operation starts a fresh process."""
    _offline()
    _production(mode, fixture_origin, allow_production_imports)
    w, t = task.witness_cut, task.telescope
    _authenticated_cut(w, WitnessCutV2)
    p = w.p
    _authenticated_cut(p, PCutV2)
    if p.fixture_origin != fixture_origin or not isfinite(timeout) or timeout <= 0:
        raise ValueError("Invalid admission origin or timeout")
    originals = v1._names(family_orig_names)
    installed = dict(installed_artifacts or {})
    _check_task(task, p, originals, installed)
    kernel._validate_body(guard)
    kernel._validate_body(task.original_guard)
    _allowlist(W_ALLOWLIST_PATH)
    proof, concrete = _proof_env(p), _concrete_env(w)
    proposed = t.prefix + f"({guard}) → "
    deadline = monotonic() + 600.0
    ops, clients = [], []
    replacement = None

    def run(layer, env, action):
        left = remaining_budget_sec() if remaining_budget_sec else 600.0
        seconds = min(timeout, 25.0, left, deadline - monotonic()) if isfinite(left) else 0
        if seconds <= 0:
            result = dict(kernel._rejected("budget_exhausted"), spawned=False)
        else:
            try:
                result = action(seconds)
            except _InvalidSpecialization as exc:
                result = dict(exc.process, ok=False, reason="invalid_source",
                              timed_out=False, protocol_error=str(exc))
            except ValueError as exc:
                result = dict(kernel._rejected("invalid_source", str(exc)), spawned=False)
        if v1.lean_infra_error(result):
            result.update(ok=False, reason="lean_infra_error", infra_error=True)
        elif any(r.get("env_digest", env.digest) != env.digest or r.get("role", env.role) != env.role
                 for r in (result, result.get("receipt", {}))):
            result.update(ok=False, reason="env_digest_mismatch")
        result.update(env_digest=env.digest, role=env.role)
        ops.append(dict(op=len(ops) + 1, layer=layer, role=env.role, receipt=result))
        return result

    def finish(reason):
        infra = any(v1.lean_infra_error(op["receipt"]) for op in ops)
        ok = reason == "ADMITTED" and len(ops) == 16 and not infra
        if ok:
            _verified[id(replacement)] = replacement
        return dict(ok=ok, reason="lean_infra_error" if infra else reason,
                    layer="ADMITTED" if ok else ops[-1]["layer"], infra_error=infra,
                    lean_ops=16, cost=1.80, operations=tuple(ops),
                    actual_lean_checks=sum(o["receipt"].get("spawned", True) for o in ops),
                    replacement=replacement.artifact if ok else None,
                    installed_repair=replacement if ok else None,
                    clients=tuple(clients) if ok else (), fixture_origin=fixture_origin)

    def certify(layer, env, target, body, **kwargs):
        row = run(layer, env, lambda s: _positive(env, target, body, s, **kwargs))
        return row if row["ok"] and row.get("is_prop") is True else None

    # 1 and 2 both check the full proposed telescope. A vacuity proof excludes.
    base = _boundary_source(t, proposed)
    vacuous = (base + kernel._expected("M14Goal", "bprrVacuityTarget% M14Tagged")
               + kernel._prove("M14Goal", "intros; contradiction")
               + "#bprrCheckPos M14Goal M14Certificate\n")
    vac = run("L2.boundary", proof, lambda s: _audit(proof, vacuous, s, boundary=True))
    if (vac["reason"] != "lean_rejected" or vac.get("boundary_is_prop") is not True
            or vac.get("boundary_level_params") != p.level_params
            or "contradiction" not in vac["diagnostic"]):
        return finish("invalid_boundary_or_vacuous")
    inhabit = "bprrInhabitTarget% M14Tagged"
    body = task.inhabit_tactics
    if task.family_coverage is not None:
        claim, coverage = task.family_coverage
        inhabit = f"({inhabit}) ∧ ({claim})"
        body = ("constructor\n· " + indent(v1._tactics(body), "  ").lstrip()
                + "\n· " + indent(v1._tactics(coverage), "  ").lstrip())
    inhabited = (base + kernel._expected("M14Goal", inhabit) + kernel._prove("M14Goal", body)
                 + "#bprrCheckPos M14Goal M14Certificate\n")
    env = concrete if task.inhabit_in_w else proof
    row = run("L2.inhabitance", env, lambda s: _audit(env, inhabited, s, boundary=True))
    if (not row["ok"] or row.get("boundary_level_params") != p.level_params
            or not row["boundary_is_prop"] or row["boundary_digest"] != vac["boundary_digest"]
            or row["level_params"] != p.level_params):
        return finish("unproved_inhabitance")

    # Each extended W process authenticates the proposed guard, even if Op 2 ran in P.
    boundary = (dict(boundary_src=base, expected_boundary=vac["boundary_digest"])
                if concrete.role == "W" else {})

    def specialize(layer, expr, body, point=None, earlier=()):
        render = t.concrete_premises_and if point is not None and t.interleaved else t.concrete
        extra, target = render(w.arguments, expr, point, earlier)
        return certify(layer, concrete, target, body, extra=extra, **boundary)

    # 3 to 6. The repair term is checked in P, then installed as closed Expr data in L.
    if not specialize("L1.separation", f"({guard}) ∧ ¬ ({t.conclusion})", task.separation_proof):
        return finish("unproved_separation")
    l3 = certify("L3", proof, proposed + f"({t.conclusion})", proof_body, decl=task.decl_name)
    if not l3 or l3["target_digest"] != vac["conclusion_digest"]:
        return finish("repair_rejected")
    art = build_certified_artifact(task.world_id, task.decl_name, "repaired-v1",
                                   dict(ok=True, replay=l3, env_digest=proof.digest))
    replacement = v1.M3InstalledRepair(art, l3["stored_target"], l3["stored_term"])
    installed[task.decl_name] = replacement
    domain = t.domain_goal(guard, p.mutation)
    if t.interleaved:
        # specialize supplies H at the point. Under H, ¬(H ∧ g) is equivalent to ¬g.
        positive = guard
        negative = f"¬ ({t.conclusion}) ∧ ¬ ({guard})"
    else:
        h = " ∧ ".join(f"({x})" for x in t.premises)
        positive = f"({h}) ∧ ({guard})"
        negative = f"({h}) ∧ ¬ ({t.conclusion}) ∧ ¬ ({positive})"
    if not certify("L4.domain", proof, domain, task.domain_proof):
        return finish("domain_mismatch")
    if not specialize("L4.negative", negative, task.negative_proof, task.negative_witness):
        return finish("invalid_negative_witness")

    # 7 is an independent full-scope challenge. No level-zero substitution is available.
    source = (f"#bprrFresh {task.decl_name}\n" + kernel._expected("M14Goal", p.target_type)
              + kernel._expected("M14Claim", "bprrRefuteTarget% M14Goal full")
              + kernel._prove("M14Claim", task.refutation_proof)
              + "#bprrCheckRefute M14Goal M14Certificate full\n")
    row = run("L4.refutation", proof, lambda s: _audit(proof, source, s))
    if (not row["ok"] or row["target_digest"] != p.expected_type_digest
            or row["level_params"] != p.level_params or row["level_scope"] != task.refutation.level_scope
            or row["checked_term_digest"] != task.refutation.checked_term_digest):
        return finish("refutation_mismatch")
    identity = (task.world_id, task.decl_name, "deleted-v0")
    term = row["checked_term_digest"]
    row["refutation"] = RefutationRecord(kernel._digest([*identity, term, p.env_digest, None]), *identity,
                                         row["target_digest"], row["level_scope"], row["axioms"], None, term)
    for i, body in enumerate(task.positive_proofs):
        if not specialize(f"L4.positive_{i+1}", positive, body, task.positive_witnesses[i],
                          task.positive_witnesses[:i]):
            return finish("invalid_positive_witness")

    # 11 to 16. Every disabled replay keeps the identical live cut and changes one use site.
    required = {n: repair.artifact for n, repair in installed.items()}
    ids = {n: a.artifact_id for n, a in required.items()}
    for client in task.clients:
        cut = v1.M3LiveCut(client.prelude_decls, tuple(installed.values()))
        digest = _env_digest("L", client.header, cut, client.options)
        env = _Environment("L", client.header, cut, client.options, digest, p)
        live, controls = client._scripts(tuple(required))
        receipt = certify("L5.live", env, client.target, live, decl=client.name, repairs=tuple(required))
        if not receipt:
            return finish("client_rejected")
        bound, reason, details = v1.verify_m3_artifact_binding(
            receipt, expected_client_type_digest=client.expected_type_digest,
            expected_live_env_digest=digest, required_artifacts=required,
            expected_world_id=task.world_id, expected_role_artifact_ids=ids)
        if not bound:
            return finish(reason)
        receipt["bound_artifact_ids"] = details
        client_art = build_certified_artifact(task.world_id, client.name, "client-v1",
                                              dict(ok=True, replay=receipt, env_digest=digest))
        for kind, disabled, span, tokens in controls:
            def disable(seconds):
                row = _positive(env, client.target, disabled, seconds, decl="m3_disabled_client")
                passed = (row.get("env_digest") == digest
                          and row.get("target_digest") == client.expected_type_digest
                          and v1.l5_quarantine_verified(row, originals)
                          and v1._attributed(row, disabled, span, tokens))
                return dict(ok=passed, reason="site_verified" if passed else "invalid_disabled_control",
                            timed_out=row["timed_out"], spawned=row["spawned"], receipt=row, edited_span=span,
                            expected_site_tokens=tokens, absent_verified=row.get("absent_verified", ()))

            if not run("L5.disabled_" + kind, env, disable)["ok"]:
                return finish("invalid_disabled_control")
        clients.append(client_art)
    return finish("ADMITTED")


def _public_inputs(public_carrier, telescope, x_pub, guard_menu):
    _authenticated_cut(public_carrier, PublicCarrierV2)
    p = public_carrier.p
    _authenticated_cut(p, PCutV2)
    keys = tuple(f"choice_{i}" for i in range(1, 9))
    if (p.fixture_origin != SYNTHETIC_ORIGIN or telescope.deleted_target != p.target_type
            or set(guard_menu) != set(keys) or type(x_pub) is not tuple
            or len(x_pub) != len(telescope.variables)):
        raise ValueError("Invalid public enumerator inputs")
    menu = {k: guard_menu[k] for k in keys}
    for expr in (*menu.values(), *x_pub):
        kernel._validate_body(expr, stored=True)
    _allowlist(W_ALLOWLIST_PATH)
    return p, menu


# Weak identity keys prevent reuse across public recipes or after object-id recycling.
_public_boundaries = WeakKeyDictionary()

# The last branch of the pinned tactic ladder can leave goals or report no
# progress. Other Lean errors must never count as mathematical nonclosure.
_PUBLIC_NONCLOSURE = re.compile(
    r"unsolved goals|(?:simp_all|norm_num) made no progress|tactic 'aesop' failed, made no progress"
    r"|linarith failed to find a contradiction.*|aesop: failed to prove the goal.*")


def _has_public_elaboration_error(row):
    diagnostic = row["diagnostic"]
    if re.search(r"unknown (?:identifier|constant|tactic)|unexpected token|BPRR_", diagnostic):
        return True
    for error in v1._ERROR.finditer(diagnostic):
        if v1._HEARTBEAT_TIMEOUT.match(error[3].strip()):
            continue
        if int(error[1]) < row["proof_start_line"] - 1 or not _PUBLIC_NONCLOSURE.fullmatch(error[3]):
            return True
    return False


def _menu_digest(telescope, x_pub, menu):
    return _sha([telescope.prefix, telescope.conclusion, x_pub, menu])


def _preflight(public_carrier, telescope, x_pub, menu, run_batch):
    p = public_carrier.p
    commitments = {}
    for concrete, env in ((False, _proof_env(p)), (True, _concrete_env(public_carrier))):
        nonce = secrets.token_hex(16)
        src = _start(env, nonce)
        prefixes = [v1._ABSENT]
        for key, guard in menu.items():
            proposed = telescope.prefix + f"({guard}) → "
            src += _boundary_source(telescope, proposed, "_" + key)
            prefixes.extend((_BOUNDARY, _DIGEST, _DIGEST))
            if concrete:
                extra, goal = telescope.concrete(public_carrier.arguments, guard, x_pub)
                alias = f"M3At_{key}"
                src += extra.replace("_root_.M3At1", f"_root_.{alias}") + "\n"
                goal = goal.replace("_root_.M3At1", f"_root_.{alias}")
            else:
                goal = proposed + f"({telescope.conclusion})"
            name = f"M3Goal_{key}"
            src += kernel._expected(name, goal) + f"#bprrM3CheckIsProp {name}\n"
            prefixes.append(v1._ISPROP)
            if not concrete:
                src += f"#bprrM3V2TargetDigest {name}\n"
                prefixes.append(_DIGEST)
        result = run_batch(env, src, nonce)
        if v1.lean_infra_error(result.process):
            raise RuntimeError("Public Lean infrastructure failure")
        rows = iter(_rows(result, nonce, prefixes))
        if next(rows) != {"absent_verified": list(p.originals)}:
            raise ValueError("Invalid public absence receipt")
        for key in menu:
            fields = _boundary_fields(next(rows), next(rows), next(rows), "_" + key)
            name = f"M3Goal_{key}"
            if (not fields or not fields["boundary_is_prop"]
                    or next(rows) != {"name": name, "is_prop": True}):
                raise ValueError("Malformed public guard or universal goal")
            identity = (fields["boundary_digest"], fields["conclusion_digest"], fields["boundary_level_params"])
            if concrete:
                if identity != commitments[key]:
                    raise ValueError("Public W guard boundary mismatch")
            else:
                universal = next(rows)
                if (universal.get("name") != name or universal.get("is_prop") is not True
                        or universal.get("level_params") != list(p.level_params)
                        or fields["boundary_level_params"] != p.level_params
                        or kernel._target_digest(universal) != fields["conclusion_digest"]):
                    raise ValueError("Public universal target mismatch")
                commitments[key] = identity
    _public_boundaries.setdefault(public_carrier, {})[_menu_digest(telescope, x_pub, menu)] = commitments
    return commitments


def verify_public_enum_goals_v2(public_carrier, telescope, x_pub, guard_menu):
    """Authenticate all eight public boundaries and concrete goals without tactics."""
    _offline()
    _, menu = _public_inputs(public_carrier, telescope, x_pub, guard_menu)
    _preflight(public_carrier, telescope, x_pub, menu, lambda env, src, nonce: _launch(env, src, nonce, 25.0))
    return True


def run_nollm_enum_v2_public_search(
    public_carrier: PublicCarrierV2, telescope: TelescopeV2, x_pub: tuple[str, ...],
    guard_menu: Mapping[str, str], sizes: Sequence[int], *, remaining_budget_sec=120.0,
) -> dict:
    """Apply the public CEX first, then probe a fresh universal P goal on the same clock.

    The only optional tactics come from the authenticated P import snapshot.
    Each physical launch is charged from before source construction through
    receipt verification. A failed elaboration cannot count as a failed proof.
    """
    start = monotonic()
    action_deadline = None
    if callable(remaining_budget_sec):
        def remaining(now=None):
            nonlocal action_deadline
            t = monotonic() if now is None else now
            left = remaining_budget_sec()
            if not isfinite(left):
                raise ValueError("Invalid public action budget")
            # A clamped zero cannot distinguish equality from a late receipt.
            # Retain the earliest cutoff observed before the balance ran out.
            if action_deadline is None:
                action_deadline = t + left
            elif left > 0:
                action_deadline = min(action_deadline, t + left)
            return left

        remaining(start)
        end = start + 120.0
    else:
        if not isfinite(remaining_budget_sec):
            raise ValueError("Invalid public action budget")
        end = start + min(120.0, remaining_budget_sec)

        def remaining(now=None):
            return end - (monotonic() if now is None else now)

    def action_overrun(now):
        left = remaining(now)
        return left < 0 or (action_deadline is not None and now > action_deadline)

    _offline()
    p, menu = _public_inputs(public_carrier, telescope, x_pub, guard_menu)
    keys = tuple(menu)
    if len(sizes) != 8 or any(type(n) is not int or n < 1 for n in sizes):
        raise ValueError("Invalid public guard sizes")
    caps = dict(p.capabilities)
    preamble, tactic = v1.build_t_enum_preamble(caps), v1.build_t_enum_tactic(caps)
    public, proof = _concrete_env(public_carrier), _proof_env(p)
    logical = 0
    probes, launches, implications = {}, [], []

    def setup_batch(env, src, nonce):
        now = monotonic()
        seconds = min(25.0, remaining(now), end - now)
        if seconds <= 0:
            raise TimeoutError("Public setup exhausted")
        result = _launch(env, src, nonce, seconds)
        if result.spawned:
            launches.append(dict(op=0, branch="preflight", role=env.role, timeout_sec=seconds))
        return result

    commitments = _public_boundaries.get(public_carrier, {}).get(_menu_digest(telescope, x_pub, menu))
    if public.role == "W_pub" and commitments is None:
        # Direct callers still need P's commitments before any W_pub proof can prune.
        now = monotonic()
        if remaining(now) > 0 and now < end:
            try:
                commitments = _preflight(public_carrier, telescope, x_pub, menu, setup_batch)
            except TimeoutError:
                probes.update(dict.fromkeys(keys, "TIMEOUT"))

    def begin():
        nonlocal logical
        now = monotonic()
        if logical >= 12 or len(launches) >= 20 or now >= end or remaining(now) <= 0:
            return None
        logical += 1
        return min(end, now + 10.0)

    def launch(env, branch, goal, deadline, extra="", *, key=None):
        boundary = {}
        if key is not None and (branch == "universal" or env.role == "W_pub"):
            proposed = telescope.prefix + f"({menu[key]}) → "
            boundary = dict(boundary_src=_boundary_source(telescope, proposed),
                            expected_boundary=commitments[key][0] if commitments else None)
        now = monotonic()
        seconds = min(remaining(now), deadline - now)
        if seconds <= 0:
            return None
        if len(launches) >= 20:
            raise RuntimeError("Too many public Lean launches")
        row = _positive(env, goal, tactic, seconds, decl="m3_probe", extra=extra, preamble=preamble,
                        public_probe=True, **boundary)
        if row.get("spawned", True):
            launches.append(dict(op=logical, branch=branch, role=env.role, timeout_sec=seconds))
        if v1.lean_infra_error(row):
            raise RuntimeError("Public Lean infrastructure failure")
        if row["timed_out"]:
            if not row.get("process_timed_out", True) and _has_public_elaboration_error(row):
                raise ValueError("Public goal or tactic failed to elaborate")
            return None
        if not row["ok"]:
            if (row.get("target_verified") is not True or row["reason"] != "lean_rejected"
                    or not v1._ERROR.search(row["diagnostic"]) or _has_public_elaboration_error(row)):
                raise ValueError("Public goal or tactic failed to elaborate")
        elif row.get("is_prop") is not True:
            raise ValueError("Non-propositional public goal")
        now = monotonic()
        if now > deadline or now > end or action_overrun(now):
            return None
        return row["ok"]

    for key in keys:
        if key in probes:
            continue
        deadline = begin()
        if deadline is None:
            probes[key] = "BUDGET_EXHAUSTED"
            continue
        guard = menu[key]
        extra, point = telescope.concrete(public_carrier.arguments, guard, x_pub)
        prune = launch(public, "public_cex", point, deadline, extra, key=key)
        if prune is True:
            probes[key] = "PRUNED_PUBLIC_CEX"
        elif prune is None:
            probes[key] = "TIMEOUT"
        else:
            goal = f"{telescope.prefix}({guard}) → ({telescope.conclusion})"
            closed = launch(proof, "universal", goal, deadline, key=key)
            probes[key] = "TIMEOUT" if closed is None else "VIABLE" if closed else "NON_VIABLE"

    viable = sorted((size, key) for size, key in zip(sizes, keys, strict=True) if probes[key] == "VIABLE")
    best = viable[0][1] if viable else None
    for _, candidate in viable[1:5]:
        deadline = begin()
        if deadline is None:
            break
        goal = f"∀ {telescope.binders}, ({menu[best]}) → ({menu[candidate]})"
        implied = launch(proof, "implication", goal, deadline)
        implications.append(dict(best=best, candidate=candidate, implied=implied))
        if implied is True:
            best = candidate
    return dict(target_alias="m3_target", choice_id=best, proof_body=tactic, probes=probes,
                implication_checks=implications, logical_public_ops_used=logical,
                physical_lean_launches=len(launches), launches=launches,
                enum_pub_cex_pruned_count=list(probes.values()).count("PRUNED_PUBLIC_CEX"))
