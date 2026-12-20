"""Offline-first K0 acquisition, metadata screening and prospective power.

Acquisition never runs on import. Neither candidate selector receives
performance or power. A download receipt alone confers no eligibility.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import tempfile
import time
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

from ..adapters import lean435_verifier as lean
from ..core.betting import alpha_spend
from ..core.schema import canonical_semantic_hash, exact
from .k0_catalog import (
    ARENA_A_SOURCES, ARENA_B_CLASSES, DEFERRED_LARGE_ASSET_NEEDS_REMOTE_OR_APPROVAL,
    AdmissionCode, AppendOnlyAdmissionLog, ArenaASource, ArenaBCandidate,
)

MAX_LOCAL_BYTES = 1_073_741_824
_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class CrossingPower:
    n: int
    threshold: Fraction
    power: Fraction | None
    lower_bound: Fraction
    terminal_wealth: Fraction | None

    @property
    def status(self):
        return "PASS" if self.lower_bound >= Fraction(9, 10) else "HOLD"


def prospective_crossing_power(
    distribution: Mapping | None = None, *, p=Fraction(1, 10), stake=Fraction(40, 9),
    j: int = 1, m_j: int = 1, n: int | None = None, budget: int | None = None,
    fixed_cost: int = 1, probe_cost: int = 2, unavailable: int = 0,
    population: Mapping | None = None, mean_lower_bound=None, cut=None,
    max_states: int = 100_000,
) -> CrossingPower:
    """Absorb first crossings, including paths which subsequently fall.

    Supply an i.i.d. loss -> probability law, an eligible loss -> count
    histogram for sampling without replacement, or a conditional mean floor
    and cut. P(Z >= cut | past) >= (floor-cut)/(1-cut) on [0,1]. Replacing
    successes by cut and failures by zero gives a conservative lower bound.
    Any pruned states also contribute zero to the bound.

    n includes paid unavailable probes. An explicit budget caps even a
    scheduled horizon. The default episode has 16 units.
    """
    p, stake = exact(p), exact(stake)
    threshold = 1 / alpha_spend(j, m_j)
    if not 0 < p <= 1 or not 0 <= stake <= 1 / p:
        raise ValueError("invalid prospective null or stake")
    if n is None and budget is None:
        budget = 16
    costs = (fixed_cost, probe_cost, unavailable, max_states)
    if (any(type(i) is not int or i < 0 for i in costs)
            or any(type(i) is not int or i < 0 for i in (n, budget) if i is not None)
            or not probe_cost or not max_states):
        raise ValueError("invalid schedule")
    if budget is not None:
        slots = max(0, budget - fixed_cost) // probe_cost
        n = slots if n is None else min(n, slots)
    n = max(0, n - unavailable)
    if sum(x is not None for x in (distribution, population, mean_lower_bound)) != 1:
        raise ValueError("supply one predeclared alternative")
    is_exact = mean_lower_bound is None
    if not is_exact:
        if cut is None or not 0 < exact(cut) < exact(mean_lower_bound) <= 1:
            raise ValueError("expected 0 < cut < conditional mean floor <= 1")
        cut = exact(cut)
        prob = (exact(mean_lower_bound) - cut) / (1 - cut)
        distribution = {cut: prob, 0: 1 - prob}
    finite = population is not None
    law = population if finite else distribution
    if finite and any(type(v) is not int or v <= 0 for v in law.values()):
        raise ValueError("positive eligible population counts required")
    losses = tuple(exact(z) for z in law)
    weights = tuple(exact(v) for v in law.values())
    if (not losses or len(set(losses)) != len(losses) or any(not 0 <= z <= 1 for z in losses)
            or min(weights) < 0 or not finite and sum(weights) != 1):
        raise ValueError("invalid bounded loss distribution")
    size = sum(weights)
    if finite:
        n = min(n, int(size))

    # Keep the terminal wealth of a deterministic path for budget audits.
    terminal = Fraction(1) if is_exact and sum(v > 0 for v in weights) == 1 else None
    paths = {(Fraction(1), weights): Fraction(1)}
    crossed = Fraction(0)
    for i in range(n):
        following = defaultdict(Fraction)
        for (wealth, counts), mass in paths.items():
            bound = p
            if finite:
                total = sum(z * (a - b) for z, a, b in zip(losses, weights, counts, strict=True))
                bound = min(Fraction(1), (size * p - total) / (size - i))
            bet = min(stake, 1 / bound) if bound > p else stake
            for k, (z, weight) in enumerate(zip(losses, counts, strict=True)):
                if not weight:
                    continue
                value = wealth * (1 + bet * (z - bound))
                chance = mass * weight / (size - i if finite else 1)
                if terminal is not None:
                    terminal = value
                if value >= threshold:
                    crossed += chance
                    if terminal is None:
                        continue
                    chance = Fraction(0)
                rest = counts[:k] + (weight - 1,) + counts[k + 1:] if finite else counts
                following[value, rest] += chance
        if len(following) > max_states:
            is_exact = False
            following = dict(sorted(following.items(), key=lambda kv: -kv[1])[:max_states])
        paths = following
        if not paths:
            break
    return CrossingPower(n, threshold, crossed if is_exact else None, crossed, terminal)


def _digest(stream):
    h = sha256()
    for chunk in iter(lambda: stream.read(_CHUNK), b""):
        h.update(chunk)
    return h.hexdigest()


def _file_digest(path):
    with Path(path).open("rb") as stream:
        return _digest(stream)


def _normalized(header):
    return re.sub("[^a-z0-9]+", "_", header.lower()).strip("_")


def resolve_fields(source: ArenaASource, headers: Iterable[str]) -> dict[str, str]:
    """Apply the catalog's first-match rule to joined/reshaped columns."""
    columns = {}
    for name in headers:
        key = _normalized(name)
        if not key or key in columns:
            raise ValueError("ambiguous normalized field")
        columns[key] = name
    chosen = {}
    for role, aliases in source.field_aliases:
        for alias in aliases:
            if _normalized(alias) in columns:
                chosen[role] = columns[_normalized(alias)]
                break
        else:
            raise ValueError(f"missing field {role}")
    return chosen


def _numeric_key(value):
    if re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", value):
        return (0, Decimal(value), value)
    return (1, value)


def assign_bundles(source_id: str, ids: Iterable[str], *, formal=False):
    """Rotate canonical order by an immutable ID, never by an outcome."""
    keys = tuple(ids)
    if len(set(keys)) != len(keys) or len(keys) < (16 if formal else 8):
        raise ValueError("insufficient independent units")
    labels = ("Cal", "D1", "D2", "Eval")
    if formal:
        labels = ("Cal",) * 2 + ("D1",) * 4 + ("D2",) * 4 + ("Eval",) * 4 + ("Regression",) * 2
    ordered = sorted(keys, key=_numeric_key)
    offset = int.from_bytes(sha256(source_id.encode()).digest(), "big") % len(keys)
    ordered = ordered[offset:] + ordered[:offset]
    return tuple((key, labels[i % len(labels)]) for i, key in enumerate(ordered))


def assign_outer_folds(roster):
    """One held-out project or lineage per fold, even on a hash collision."""
    if roster.status != "PASS":
        raise ValueError("incomplete roster")
    sources = roster.selected
    formal = all(isinstance(s, ArenaBCandidate) for s in sources)
    if len(sources) != (5 if formal else 8):
        raise ValueError("wrong roster size")
    ids = tuple(s.module if formal else s.rank for s in sources)
    if len(set(ids)) != len(ids):
        raise ValueError("repeated source")
    folds = {}
    for key in sorted(ids, key=_numeric_key):
        slot = int.from_bytes(sha256(key.encode()).digest(), "big") % len(ids)
        while slot in folds:
            slot = (slot + 1) % len(ids)
        folds[slot] = key
    return tuple(folds[i] for i in range(len(ids)))


@dataclass(frozen=True)
class ParsedRow:
    """Frozen project parsers supply pre-outcome split metadata.

    unit_id identifies the smallest physical dependency to keep together.
    Fields are used for identity and schema checks only.
    """
    fields: Mapping[str, object]
    group_id: str
    unit_id: str
    challenge: bool
    available: bool = True


@dataclass(frozen=True)
class AssetHashes:
    raw: tuple[tuple[str, str], ...]
    members: tuple[tuple[str, str, str], ...]
    tables: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Screening:
    code: AdmissionCode
    bundles: tuple[tuple[str, str], ...] = ()
    lineage: tuple[str, ...] = ()
    challenge_receipts: tuple[tuple[str, str], ...] = ()


def _members(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            seen = set()
            for entry in archive.infolist():
                if entry.is_dir():
                    continue
                if entry.filename in seen:
                    raise ValueError("duplicate archive member")
                seen.add(entry.filename)
                with archive.open(entry) as stream:
                    yield entry.filename, _digest(stream)
            if not seen:
                raise ValueError("empty archive")
    elif path.suffix == ".gz":
        with gzip.open(path) as stream:
            yield path.stem, _digest(stream)
    elif path.suffix == ".zip":
        raise ValueError("damaged archive")
    else:
        yield path.name, _file_digest(path)


def _table_hash(rows, visit=None):
    """Canonical JSON lines in parser order. Preserve every column, even time."""
    h = sha256()
    for row in rows:
        if visit is not None:
            visit(row)
        record = [row.group_id, row.unit_id, row.challenge, row.available, dict(row.fields)]
        h.update(json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                            allow_nan=False).encode() + b"\n")
    return h.hexdigest()


def asset_hashes(assets: Mapping[str, Path], tables: Mapping[str, Iterable[ParsedRow]]) -> AssetHashes:
    """Measure a local snapshot before pinning it for independent replay."""
    return AssetHashes(
        tuple(sorted((url, _file_digest(path)) for url, path in assets.items())),
        tuple(sorted((url, name, h) for url, p in assets.items() for name, h in _members(p))),
        tuple(sorted((name, _table_hash(rows)) for name, rows in tables.items())),
    )


def screen_arena_a(source: ArenaASource, assets: Mapping[str, Path], *, license_id: str,
                   measured: bool, expected: AssetHashes, parse, log: AppendOnlyAdmissionLog) -> Screening:
    """Replay the project parser on URL -> local component paths, including reserves.

    parse(assets) returns named iterables of ParsedRow. A chronological batch
    may lie entirely in one region. Both regions must exist across the source.
    """
    if source not in ARENA_A_SOURCES or not assets:
        raise ValueError("catalog source and component URLs required")
    raw, sizes = {}, {}
    groups, units, regions = set(), {}, set()
    overlap = False

    def finish(code):
        for url in sorted(assets):
            log.append(source.name, url, raw.get(url), sizes.get(url), code, tag=source.version)
        return Screening(code, assign_bundles(source.rank, groups) if code == AdmissionCode.ELIG_PASS else ())

    try:
        for url, path in assets.items():
            sizes[url] = path.stat().st_size
            raw[url] = _file_digest(path)
        if license_id != source.license:
            return finish(AdmissionCode.REJ_LICENSE)
        if measured is not True:
            return finish(AdmissionCode.REJ_NON_MEASURED)
        if tuple(sorted(raw.items())) != expected.raw:
            return finish(AdmissionCode.REJ_HASH_MISMATCH)
        members = tuple(sorted((url, name, h) for url, p in assets.items() for name, h in _members(p)))
        if members != expected.members:
            return finish(AdmissionCode.REJ_HASH_MISMATCH)
    except (zipfile.BadZipFile, gzip.BadGzipFile, ValueError, EOFError):
        return finish(AdmissionCode.REJ_HASH_MISMATCH)
    except OSError:
        return finish(AdmissionCode.REJ_UNAVAILABLE)

    def support(row):
        nonlocal overlap, headers
        if headers is None:
            resolve_fields(source, row.fields)
            headers = frozenset(row.fields)
        if (headers != row.fields.keys() or type(row.available) is not bool
                or type(row.challenge) is not bool or not row.group_id.strip() or not row.unit_id.strip()):
            raise ValueError("inconsistent row metadata")
        if row.available:
            groups.add(row.group_id)
            regions.add(row.challenge)
            overlap |= units.setdefault(row.unit_id, row.group_id) != row.group_id

    try:
        hashes = []
        for name, rows in parse(assets).items():
            headers = None
            hashes.append((name, _table_hash(rows, support)))
            if headers is None:
                return finish(AdmissionCode.REJ_SCHEMA_MISSING)
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        return finish(AdmissionCode.REJ_SCHEMA_MISSING)
    if tuple(sorted(hashes)) != expected.tables:
        return finish(AdmissionCode.REJ_HASH_MISMATCH)
    if overlap:
        return finish(AdmissionCode.REJ_DEPENDENCY_OVERLAP)
    if len(groups) < 8:
        return finish(AdmissionCode.REJ_INSUFFICIENT_GROUPS)
    if len(regions) != 2:
        return finish(AdmissionCode.REJ_EMPTY_REGION)
    return finish(AdmissionCode.ELIG_PASS)


# Build only the requested module and its local dependency closure. The
# checkout contains source files only. Neither Lake hooks nor package
# resolution run. Only tmpfs is writable inside the networkless namespace.
_BUILD = """
cp -R /src/. .
build() {
    test ! -f "${1%.lean}.olean" || return 0
    test -f "$1" && test ! -f "$1.busy" || exit 1
    touch "$1.busy"
    deps=$(lean --deps "$1")
    for dep in $deps; do
        case "$dep" in
            /lean/lib/lean/*) ;;
            /tmp/*.olean) build "$(realpath --relative-to=/tmp "${dep%.olean}.lean")" ;;
            *) exit 1 ;;
        esac
    done
    lean -j1 -o "${1%.lean}.olean" "$1" >&2
}
build "$1"
build K0Challenges.lean
lean -j1 Audit.lean
"""

# This auditor alone sees the upstream proofs. Check the unapplied type
# of each theorem, reject aliases, and traverse both types and bodies.
_AUDIT = """import Lean.Environment
import Lean.DeclarationRange
import Lean.Util.FoldConsts
open Lean

def equivalent (env : Environment) (a b : Expr) : IO Bool := do
  let .ok equal := Kernel.isDefEq env {} a b | throw (IO.userError "defeq failed")
  return equal

#eval do
  let mod := `MODULE
  let background ← importModules #[{module := `K0Challenges}] {}
  if (background.getModuleIdx? mod).isSome then
    return ← IO.println "REJ_DEPENDENCY_OVERLAP"
  let env ← importModules #[{module := mod}, {module := `K0Challenges},
    {module := `Init.Data.Nat.MinMax}, {module := `Init.Data.Char.Lemmas}] {}
  let some idx := env.getModuleIdx? mod | throw (IO.userError "missing module")
  let names : Array Name := #[NAMES]
  let banned : List Name := [BANNED]
  let mut prior := #[]
  let mut positions := #[]
  for name in names, i in [0:names.size] do
    let some ci := env.find? name | throw (IO.userError "missing theorem")
    unless ci.isTheorem && env.getModuleIdxFor? name == some idx do
      return ← IO.println "REJ_DEPENDENCY_OVERLAP"
    let some loc := declRangeExt.find? (level := .exported) env name <|>
                    declRangeExt.find? (level := .server) env name
      | throw (IO.userError "missing theorem source index")
    positions := positions.push (loc.range.pos.line, loc.range.pos.column, name.toString)
    let some goal := env.find? (Name.mkSimple ("K0Goal" ++ toString i))
      | throw (IO.userError "missing challenge")
    let some expr := goal.value? | throw (IO.userError "missing proposition")
    let ty := ci.type.instantiateLevelParams ci.levelParams (goal.levelParams.map Level.param)
    unless ci.levelParams.length == goal.levelParams.length && (← equivalent env ty expr) do
      return ← IO.println "REJ_CHALLENGE_TYPE_MISMATCH"
    for old in banned ++ prior.toList do
      let some other := env.find? old | throw (IO.userError s!"missing exclusion {old}")
      let oldTy := other.type.instantiateLevelParams other.levelParams (goal.levelParams.map Level.param)
      if other.levelParams.length == goal.levelParams.length && (← equivalent env oldTy expr) then
        return ← IO.println "REJ_DEPENDENCY_OVERLAP"
    prior := prior.push name
    let mut seen : NameSet := {}
    let mut todo := [name]
    while !todo.isEmpty do
      let key := todo.head!
      todo := todo.tail!
      if seen.contains key then continue
      seen := seen.insert key
      if banned.contains key || (key != name && names.contains key) then
        return ← IO.println "REJ_DEPENDENCY_OVERLAP"
      let some entry := env.find? key | throw (IO.userError "incomplete proof closure")
      if entry.isAxiom && ![TRUST].contains key then
        return ← IO.println "REJ_ELAB_FAIL"
      todo := entry.type.getUsedConstants.toList ++ todo
      if let some body := entry.value? (allowOpaque := true) then
        todo := body.getUsedConstants.toList ++ todo
  IO.println (toJson (env.header.moduleNames.map Name.toString, positions)).compress
"""

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*")


def _checkout(candidate, archive, root):
    """Materialize a fresh source-only checkout of a hash-pinned release ZIP."""
    package = candidate.repository.split("/")[-1]
    prefix = f"{package}-{candidate.tag.removeprefix('v')}/"
    namespace = candidate.module.split(".")[0]
    with zipfile.ZipFile(archive) as release:
        if len(set(release.namelist())) != len(release.namelist()):
            return AdmissionCode.REJ_HASH_MISMATCH
        if prefix + "LICENSE" not in release.namelist():
            return AdmissionCode.REJ_LICENSE
        license_text = " ".join(release.read(prefix + "LICENSE").decode().split())
        if not license_text.startswith("Apache License Version 2.0, January 2004"):
            return AdmissionCode.REJ_LICENSE
        if release.read(prefix + "lean-toolchain").decode().strip() != "leanprover/lean4:" + candidate.tag:
            return AdmissionCode.REJ_ELAB_FAIL
        for item in release.infolist():
            if not item.filename.startswith(prefix + namespace + "/") or not item.filename.endswith(".lean"):
                continue
            relative = item.filename[len(prefix):]
            if not all(_NAME.fullmatch(s) and "." not in s for s in relative[:-5].split("/")):
                continue
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(release.read(item))
    return None


def _audit_lean(candidate, root, challenges, background):
    from ..adapters.arena_b import STATEMENTS

    if (not all(_NAME.fullmatch(n) and lean._term(q) for n, q in challenges.items())
            or any(not _NAME.fullmatch(m) or m == candidate.module for m in background)):
        return AdmissionCode.REJ_SCHEMA_MISSING, (), ()
    lean._check_pins()
    if not lean._isolation()["passed"]:
        raise ValueError("unqualified Lean or bubblewrap")
    names = sorted(challenges)
    header = "prelude\n" + "".join(f"import {m}\n" for m in background)
    goals = "".join(f"def K0Goal{i} : Prop := ({challenges[n]})\n" for i, n in enumerate(names))
    (root / "K0Challenges.lean").write_text(header + "universe u v w\n" + goals, encoding="utf-8")

    def constants(keys):
        return ", ".join("`" + key for key in sorted(keys))

    audit = (_AUDIT.replace("MODULE", candidate.module).replace("NAMES", constants(names))
             .replace("BANNED", constants(STATEMENTS)).replace("TRUST", constants(lean.ALLOWED_TRUST_AXIOMS)))
    (root / "Audit.lean").write_text(audit, encoding="utf-8")
    module_file = candidate.module.replace(".", "/") + ".lean"
    if not (root / module_file).is_file():
        return AdmissionCode.REJ_UNAVAILABLE, (), ()
    result = lean._run(("/bin/sh", "-ec", _BUILD, "audit", module_file),
                       mounts=lean._TOOLS + ("--ro-bind", str(root), "/src"), timeout=120)
    output = result.require().strip()
    if output.startswith("REJ_"):
        return AdmissionCode(output), (), ()
    modules, positions = json.loads(output)
    ordered = [name for _, (_, name) in sorted(positions)]
    lineage = tuple(sorted(m for m in modules if m.startswith(("Batteries.", "Mathlib."))))
    if candidate.module not in lineage or sorted(ordered) != names:
        raise ValueError("missing compiled module provenance")
    return AdmissionCode.ELIG_PASS, lineage, ordered


def screen_arena_b(candidate: ArenaBCandidate, archive: Path, *, expected_sha256: str,
                   challenges: Mapping[str, str], log: AppendOnlyAdmissionLog,
                   claimed=(), background=("Init",)) -> Screening:
    """Offline elaboration against a pinned GitHub tag checkout.

    challenges maps source declaration names to independently supplied
    propositions. Compile their definitions without importing the solutions.
    """
    if candidate not in tuple(c for family in ARENA_B_CLASSES for c in family.candidates):
        raise ValueError("outside the external catalog")
    url = f"https://github.com/{candidate.repository}/archive/refs/tags/{candidate.tag}.zip"
    size = digest = None
    challenges, background = dict(challenges), tuple(background)
    lineage = ()
    detail = ""
    try:
        size = archive.stat().st_size
        digest = _file_digest(archive)
        if digest != expected_sha256:
            code = AdmissionCode.REJ_HASH_MISMATCH
        elif len(challenges) < 16:
            code = AdmissionCode.REJ_INSUFFICIENT_GROUPS
        elif candidate.module in claimed:
            code = AdmissionCode.REJ_DEPENDENCY_OVERLAP
        else:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                code = _checkout(candidate, archive, root)
                if code is None:
                    code, lineage, ordered = _audit_lean(candidate, root, challenges, background)
                    if set(claimed).intersection(lineage):
                        code = AdmissionCode.REJ_DEPENDENCY_OVERLAP
    except (OSError, KeyError, zipfile.BadZipFile):
        code = AdmissionCode.REJ_UNAVAILABLE
    except (ValueError, RuntimeError) as exc:
        code = AdmissionCode.REJ_ELAB_FAIL
        detail = str(exc)[:600]
    bundles = receipts = ()
    if code == AdmissionCode.ELIG_PASS:
        # Sort and hash by the compiled upstream declaration index. Client
        # names and the order of the supplied dictionary cannot choose a split.
        indices = assign_bundles(candidate.module, map(str, range(len(ordered))), formal=True)
        bundles = tuple((ordered[int(i)], split) for i, split in indices)
        receipts = tuple((name, canonical_semantic_hash(
            (candidate, digest, lean.COMMIT, background, name, challenges[name]))) for name in ordered)
        detail = json.dumps(dict(lineage=lineage, challenge_receipts=receipts))
    log.append(candidate.module, url, digest, size, code, tag=candidate.tag, detail=detail)
    return Screening(code, bundles, lineage, receipts)


class _HeadRedirect(HTTPRedirectHandler):
    """urllib's default redirect can silently turn a HEAD into a GET."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if req.get_method() == "HEAD" and re.match(r"https?://", newurl):
            return Request(newurl, method="HEAD", headers=req.headers)
        # The GET may only fetch the URL whose HEAD passed the guard.
        return None


@dataclass(frozen=True)
class DownloadResult:
    code: AdmissionCode | str
    byte_count: int | None
    sha256: str | None


def _receive(response, part: Path, offset: int, length: int) -> None:
    """Range responses must continue the exact prefix. Full responses replace it."""
    if response.status == 200:
        offset = 0
    elif (response.status != 206 or not offset or
          response.headers.get("Content-Range") != f"bytes {offset}-{length - 1}/{length}"):
        raise ValueError("invalid range response")
    remaining = length - offset
    if (response.headers.get("Content-Length", str(remaining)) != str(remaining)
            or response.headers.get("Content-Encoding", "identity") != "identity"):
        raise ValueError("GET disagrees with HEAD")
    with part.open("ab" if offset else "wb") as stream:
        while True:
            chunk = response.read(min(_CHUNK, remaining + 1))
            if len(chunk) > remaining:
                raise ValueError("body exceeds HEAD length")
            if not chunk:
                if remaining:
                    raise OSError("truncated body")
                break
            stream.write(chunk)
            remaining -= len(chunk)
        stream.flush()
        os.fsync(stream.fileno())


def download(url: str, destination: Path, *, source: str, expected_sha256: str,
             log: AppendOnlyAdmissionLog, tag: str = "", max_local_bytes: int = MAX_LOCAL_BYTES,
             allow_large_local: bool = False, max_retries: int = 3, timeout: float = 30,
             opener=urlopen, sleep=time.sleep) -> DownloadResult:
    """Check size before creating any asset and publish only a digest-matched file.

    The retry budget is shared across HEAD and GET. Receipt bytes denote the
    advertised archive size, or null when it could not be established.
    """
    if (type(max_retries) is not int or not 0 <= max_retries <= 3
            or type(max_local_bytes) is not int or max_local_bytes < 0
            or type(allow_large_local) is not bool or not 0 < timeout < float("inf")
            or not re.fullmatch("[0-9a-f]{64}", expected_sha256) or not source.strip()
            or not re.match(r"https?://", url)):
        raise ValueError("invalid acquisition parameters")
    if opener is urlopen:
        opener = build_opener(_HeadRedirect()).open
    destination = Path(destination)
    part = destination.with_name(destination.name + ".part")
    headers = {"Accept-Encoding": "identity"}
    length = digest = None
    code = AdmissionCode.REJ_UNAVAILABLE
    detail = "download only"
    for attempt in range(max_retries + 1):
        try:
            if length is None:
                with opener(Request(url, headers=headers, method="HEAD"), timeout=timeout) as head:
                    size = head.headers.get("Content-Length")
                    if head.status != 200 or not size or not re.fullmatch("[0-9]+", size):
                        raise ValueError("missing or invalid HEAD Content-Length")
                    target = getattr(head, "url", url)
                    length = int(size)
            if length > max_local_bytes and not allow_large_local:
                code = DEFERRED_LARGE_ASSET_NEEDS_REMOTE_OR_APPROVAL
                break
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.is_symlink() or part.is_symlink():
                raise ValueError("unexpected symlink")
            existing = destination.exists()
            if not existing:
                offset = part.stat().st_size if part.exists() else 0
                if offset > length:
                    raise ValueError("oversized partial file")
                if offset < length or not part.exists():
                    request = Request(target, headers=headers, method="GET")
                    if offset:
                        request.add_header("Range", f"bytes={offset}-")
                    with opener(request, timeout=timeout) as response:
                        _receive(response, part, offset, length)
            path = destination if existing else part
            digest = _file_digest(path)
            if path.stat().st_size != length or digest != expected_sha256:
                code = AdmissionCode.REJ_HASH_MISMATCH
                break
            if not existing:
                part.replace(destination)
            code = AdmissionCode.ELIG_PASS
            break
        except ValueError as exc:
            detail += f", {exc}"
            break
        except (HTTPException, OSError) as exc:
            if isinstance(exc, HTTPError):
                exc.close()
            if attempt == max_retries:
                detail += f", {type(exc).__name__}"
                break
            sleep(2 ** attempt)
    log.append(source, url, digest, length, code, tag=tag, detail=detail)
    return DownloadResult(code, length, digest)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Fetch one K0 artifact and log its download receipt.")
    parser.add_argument("url")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--source", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--log", type=Path, default=AppendOnlyAdmissionLog().path)
    parser.add_argument("--max-local-bytes", type=int, default=MAX_LOCAL_BYTES)
    parser.add_argument("--allow-large-local", action="store_true")
    args = parser.parse_args(argv)
    receipt = download(args.url, args.destination, source=args.source, expected_sha256=args.sha256,
                       log=AppendOnlyAdmissionLog(args.log), tag=args.tag,
                       max_local_bytes=args.max_local_bytes, allow_large_local=args.allow_large_local)
    print(json.dumps({"code": receipt.code, "bytes": receipt.byte_count, "sha256": receipt.sha256}))
    return 0 if receipt.code == AdmissionCode.ELIG_PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
