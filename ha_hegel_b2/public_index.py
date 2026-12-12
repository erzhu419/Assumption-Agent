"""History-free, single-winner theorem retrieval on public Mathlib metadata."""
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

from . import lean_box, lean_verifier as lv, typed_retrieval as r18

SOURCE = Path(__file__).with_name("lean") / "PublicIndex.lean"
SCAN_TIMEOUT = 45
_SAFE_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_']*(?:\.[A-Za-z][A-Za-z0-9_']*)*")
_CRITERIA = {
    "scope": "all input items with a nonempty R18 typed proposal, without reading its name or source",
    "pool": "Lean 4.15 Mathlib importModulesCore transitive theorem constants, first per Name, no extension loading or finalizeImport",
    "filter_order": [
        "exclude Lean.isPrivateName",
        "exclude Name.isInternalOrNum, isInternalDetail or hasMacroScopes",
        "match at least one query head exactly after type.consumeMData.getForallBody.consumeMData",
        "require key.toString.toName == key",
        "require dotted ASCII path of identifiers fully matching " + _SAFE_NAME.pattern,
        "require typed_retrieval.tactic accepted by lean_verifier.validate_proof_body",
    ],
    "constants": "distinct getUsedConstants of that conclusion as in R18, no aliases or normalization",
    "ranking": "maximum exact intersection/union on a matching head, then minimum Python string name",
    "ties": "number at maximum including winner. No retry, reranking or fallback on proof failure",
    "hashes": "SHA256 of sorted-key compact UTF-8 JSON. Candidate entries are [name, sorted constants] in name order by head",
    "limits": {"scan_timeout_seconds": SCAN_TIMEOUT},
}


def _hash(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf8")).hexdigest()


def _pool(raw, heads):
    entries = defaultdict(dict)
    rejected = defaultdict(Counter)
    seen = set()
    counts = None
    omitted = Counter()
    for line in raw.split("\n"):
        if not line:
            continue
        if line in ("P", "I", "O", "X") and counts is None:
            omitted[line] += 1
            continue
        if line == "END" and counts is None:
            counts = dict(theorems=sum(omitted.values()) + len(seen),
                          private=omitted['P'], internal=omitted['I'], other_head=omitted['O'],
                          nonroundtrip=omitted['X'], emitted=len(seen))
            continue
        if counts is not None or not line.startswith("PUB "):
            raise ValueError("unexpected scanner output: " + line[:300])
        n, head, name, *constants = line[4:].split("\t")
        if int(n) != 2 + len(constants):
            raise ValueError("invalid catalogue field count")
        if head not in heads or name in seen or head not in constants:
            raise ValueError("unexpected or duplicate declaration " + name)
        seen.add(name)
        if not _SAFE_NAME.fullmatch(name):
            rejected[head]["non_ascii_path_or_escape"] += 1
            continue
        try:
            lv.validate_proof_body(r18.tactic(name))
        except ValueError:
            rejected[head]["verifier"] += 1
            continue
        entries[head][name] = frozenset(constants)
    if (counts is None or counts["emitted"] != len(seen) or counts["theorems"] < 1
            or sum(counts.values()) != 2 * counts["theorems"]):
        raise ValueError("incomplete catalogue")
    stats = {}
    for head in heads:
        group = entries[head]
        stats[head] = dict(candidates=len(group), excluded=dict(rejected[head]),
            catalogue_sha256=_hash([[n, sorted(group[n])] for n in sorted(group)]))
    counts['candidates'] = sum(len(entries[h]) for h in heads)
    if counts['candidates'] + sum(sum(r.values()) for r in rejected.values()) != len(seen):
        raise ValueError("unaccounted names")
    return counts, stats, entries


def _rank(query, entries):
    goal = frozenset(query["goal_constants"])
    top, tied = None, []
    for name, values in entries.items():
        score = Fraction(len(goal & values), len(goal | values))
        if top is None or score > top:
            top, tied = score, [name]
        elif score == top:
            tied.append(name)
    tied.sort()
    winner = tied[0] if tied else None
    constants = entries[winner] if winner else frozenset()
    return dict(**query, candidates=len(entries), ties=len(tied), top_names_sha256=_hash(tied),
                name=winner, tactic=r18.tactic(winner) if winner else None,
                score=float(top) if winner else None, constants=sorted(constants),
                numerator=len(goal & constants) if winner else None,
                denominator=len(goal | constants) if winner else None)


def build(directory):
    """Compile the tracked metadata reader in an empty temporary directory."""
    root = lean_box._TOOLCHAIN
    source = SOURCE.read_bytes()
    if hashlib.sha256(source).hexdigest() != "3fe9c0277a2529c86a5a5c08cca56aec5b249fe11713981ed6c30669cecae464":
        raise ValueError("Index source differs from the frozen selector")
    directory = Path(directory).resolve(strict=True)
    if any(directory.iterdir()):
        raise ValueError("Expected an empty build directory")
    (directory / SOURCE.name).write_bytes(source)
    env = dict(LEAN_SYSROOT=str(root), LEAN_PATH=str(root/"lib/lean"), TMPDIR=str(directory),
               PATH=str(root/"bin")+":/usr/bin:/bin")
    for args in (["lean", "-j2", "-c", "PublicIndex.c", SOURCE.name],
                 ["leanc", "-O2", "-o", "PublicIndex", "PublicIndex.c"]):
        subprocess.run(args, cwd=directory, env=env, check=True, timeout=45,
                       stdin=subprocess.DEVNULL, capture_output=True)
    return directory / "PublicIndex"


def scan(executable, heads):
    if not heads or not all(_SAFE_NAME.fullmatch(h) for h in heads):
        raise ValueError("Expected valid goal heads")
    libs = [lv.LEAN_ENV/'.lake/packages'/pkg/'.lake/build/lib' for pkg in lean_box._PACKAGES]
    if any(d.resolve(strict=True) != d or not d.is_dir() for d in libs):
        raise ValueError("Unexpected dependency path")
    run = subprocess.run([str(executable), *heads], cwd=executable.parent,
                         env=dict(LEAN_PATH=':'.join(map(str, libs)),
                                  LEAN_SYSROOT=str(lean_box._TOOLCHAIN)),
                         check=True, encoding="utf8", stdin=subprocess.DEVNULL,
                         capture_output=True, timeout=SCAN_TIMEOUT)
    if run.stderr.strip():
        raise RuntimeError(run.stderr[:700])
    return _pool(run.stdout, heads)


def select(queries, *, repeats=1):
    """Use only target indices, head names and conclusion constants."""
    if not queries or len({q['index'] for q in queries}) != len(queries):
        raise ValueError("Missing or duplicated query")
    if any(set(q) != {'index', 'head', 'goal_constants'} or q['head'] not in q['goal_constants']
           for q in queries):
        raise ValueError("Invalid query fields")
    if repeats not in (1, 2):
        raise ValueError("Expected one scan or one scan plus a control")
    heads = sorted({q["head"] for q in queries})
    measurements = []
    result = None
    with TemporaryDirectory(prefix="b2-public-") as scratch:
        start = monotonic()
        executable = build(scratch)
        compiled = monotonic()-start
        for _ in range(repeats):
            start = monotonic()
            counts, per_head, entries = scan(executable, heads)
            scanned = monotonic()
            selected = [_rank(q, entries[q["head"]]) for q in queries]
            measurements.append(dict(scan_seconds=scanned-start, rank_seconds=monotonic()-scanned))
            current = dict(criteria=_CRITERIA, counts=counts, per_head=per_head, selected=selected,
                           query_digest=_hash(queries), selector=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                           reader=hashlib.sha256(SOURCE.read_bytes()).hexdigest())
            if result is not None and current != result:
                raise ValueError("Inconsistent public selection")
            result = current
            del entries
    return dict(result, compile_seconds=compiled, measurements=measurements)
