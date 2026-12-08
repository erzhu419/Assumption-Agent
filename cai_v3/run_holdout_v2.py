"""Run or independently analyze the preregistered Holdout-v2 experiment.

Each checkpoint represents a fresh learner and verifier pool for one module,
arm and ordering. The six arms share only the frozen module preparation.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
import fcntl
from fractions import Fraction
from functools import lru_cache, partial
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys


# Keep command-line inspection and analysis from writing into frozen packages.
sys.dont_write_bytecode = True
PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cai_v2.accounting import count_tactic_atoms
from cai_v2.lean_backend import ALLOWED_TRUST_AXIOMS, LEAN_BIN
from cai_v3 import run_dev_v2_killscreen as dev
from cai_v3.build_holdout_v2_manifest import (
    MANIFEST_PATH, atomic_write, load_verified_manifest as read_manifest, parse_candidate, payload_sha,
)

ARMS = dev.PRIMARY + dev.ABLATIONS
ORDERINGS = ("source", "reversed", "perm1", "perm2", "perm3")
BUDGET = dev.BUDGET
RESULTS = PACKAGE / "results_holdout_v2"
digest = dev.digest
FROZEN_SHA = "74154c03ed80159993045bb1e2d02261dd06ed079ca21032932432665dc50cdb"


def load_verified_manifest(path=MANIFEST_PATH):
    manifest = read_manifest(path)
    if manifest["manifest_sha256"] != FROZEN_SHA:
        raise ValueError("Manifest differs from the preregistered Holdout-v2 freeze")
    return manifest


@lru_cache(maxsize=None)
def _cached_file_sha256(path, size, mtime_ns):
    # Size and mtime invalidate the cache if a binary or compiled module changes.
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _file_sha256(path):
    info = path.stat()
    return _cached_file_sha256(path, info.st_size, info.st_mtime_ns)


def _olean_hashes(root):
    """Include importable files under directory symlinks, under their search-path names."""
    files = []

    def visit(directory, ancestors):
        for path in directory.iterdir():
            if path.is_dir():
                resolved = path.resolve(strict=True)
                if resolved not in ancestors:
                    visit(path, ancestors | {resolved})
            elif path.suffix == ".olean" and path.is_file():
                files.append((str(path.relative_to(root)), _file_sha256(path.resolve(strict=True))))

    visit(root, {root})
    return sorted(files)


def _lean_environment():
    binary = Path(LEAN_BIN).resolve(strict=True)
    bin_sha = _file_sha256(binary)
    libdir = Path(subprocess.check_output([LEAN_BIN, "--print-libdir"], text=True).strip()).resolve(strict=True)
    raw = os.environ.get("LEAN_PATH", "")
    entries = [Path(p).resolve() for p in raw.split(os.pathsep)] if raw else []
    core = {}
    for name in ("Init.olean", "Std.olean"):
        for entry in (*entries, libdir):
            path = entry / name
            if path.is_file():
                path = path.resolve(strict=True)
                core[name] = (str(path), _file_sha256(path))
                break
        else:
            raise ValueError(f"Cannot resolve compiled Lean module {name}")
    extra = [(str(entry), _olean_hashes(entry)) for entry in entries if entry.is_dir()]
    env_sha = digest([str(binary), bin_sha, str(libdir), raw, list(map(str, entries)), core, extra])
    return dict(lean_bin=str(binary), lean_bin_sha256=bin_sha, lean_libdir=str(libdir),
                lean_path_env=raw, lean_env_sha256=env_sha)


def configuration(manifest_sha256, workers=4, module_jobs=4):
    if not re.fullmatch(r"[0-9a-f]{64}", manifest_sha256):
        raise ValueError("Invalid manifest SHA-256")
    if any(type(v) is not int or v <= 0 for v in (workers, module_jobs)):
        raise ValueError("Worker and module job counts must be positive integers")
    # Include the transitive project sources used by selection, preparation,
    # search, accounting, replay and analysis, including this script.
    sources = (
        "cai_v2/accounting.py", "cai_v2/lean_backend.py", "cai_v2/prover_engine.py",
        "cai_v2/hegel_operators.py", "cai_v2/upstream_dag.py",
        "cai_v2/build_holdout_manifest.py", "cai_v2/run_dev_a9_control.py",
        "cai_v3/lean_backend_v3.py", "cai_v3/morphism_engine_v3.py", "cai_v3/prover_v3.py",
        "cai_v3/run_dev_v2_killscreen.py", "cai_v3/build_holdout_v2_manifest.py",
        "cai_v3/run_holdout_v2.py",
    )
    implementation = digest({p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources})
    version = subprocess.check_output([LEAN_BIN, "--version"], text=True).strip()
    if not version.startswith("Lean (version 4.35.0,"):
        raise ValueError(f"Unexpected Lean version {version}")
    return dict(manifest_sha256=manifest_sha256, implementation_sha256=implementation,
                lean=version, backend="persistent", workers=workers, module_jobs=module_jobs,
                budget=dict(BUDGET), **_lean_environment())


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, payload)


@contextmanager
def experiment_lock(directory):
    """The kernel releases the directory lock on exit, including SIGKILL."""
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"An experiment is already using {directory}") from exc
        yield
    finally:
        os.close(fd)


def _nonnegative_int(x):
    return type(x) is int and x >= 0


def _finite_ms(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def _ordered_spec(spec, ordering):
    # The frozen stream executor accepts its input sequence through the
    # 'source' slot and starts a fresh session on every call. Only the view
    # passed to it uses this slot. Persist the actual ordering in the checkpoint.
    return dict(spec, orderings={"source": spec["orderings"][ordering]})


def validate_checkpoint(cell, spec, ordering, arm, config):
    """Raise ValueError for any corrupt, incomplete or incompatible checkpoint."""
    try:
        if arm not in ARMS or ordering not in ORDERINGS or cell["ordering"] != ordering:
            raise ValueError("Unregistered or mismatched stream")
        if (config["backend"] != "persistent" or digest(config["budget"]) != digest(BUDGET)
                or digest(config) != digest(cell["config"])
                or any(not _nonnegative_int(config[k]) or config[k] < 1 for k in ("workers", "module_jobs"))
                or any(not re.fullmatch(r"[0-9a-f]{64}", config[k])
                       for k in ("manifest_sha256", "implementation_sha256",
                                 "lean_bin_sha256", "lean_env_sha256"))):
            raise ValueError("Checkpoint configuration mismatch")
        # This checks the content digest, arm/module/family identity, ordered FQ
        # names, the proof/attempt ledger, caps, marker-free winners and replay receipts
        # including the digest of the ordered list of accepted proofs.
        dev.check_cell(cell, _ordered_spec(spec, ordering), arm, config)
        if (any(not _nonnegative_int(cell[k]) for k in ("n", "solved", "call_bound_count"))
                or not _finite_ms(cell["replay_certified"]["replay_ms"])):
            raise ValueError("Invalid checkpoint totals or replay duration")
        for row in cell["per_theorem"]:
            counts = ("launched_calls", "atoms_submitted", "call_cap_truncations",
                      "wall_cap_refusals", "wall_cap_shortened_reqs", "late_ignored")
            if (any(not _nonnegative_int(row[k]) for k in counts)
                    or any(not _finite_ms(row[k]) for k in ("elapsed_ms", "capped_time_ms", "wall_clock_ms"))
                    or row["wall_clock_ms"] != round(row["elapsed_ms"], 2)
                    or not isinstance(row["attempts"], list)):
                raise ValueError("Invalid theorem ledger fields")
            wall_bound = bool(row["wall_cap_refusals"] or row["wall_cap_shortened_reqs"]
                              or row["late_ignored"] or (not row["solved"] and
                                  row["elapsed_ms"] >= 1000 * BUDGET["wall_cap_s"]))
            if row["wall_bound"] is not wall_bound:
                raise ValueError("Inconsistent wall cap binding")
            if not row["solved"] and (row["win_tactic"] is not None or row["win_axioms"] != []):
                raise ValueError("Unexpected win in an unsolved theorem")
            if sum(a["status"] == "late_ignored" for a in row["attempts"]) != row["late_ignored"]:
                raise ValueError("Inconsistent count of late attempts")
            for a in row["attempts"]:
                if (a["status"] not in ("proved", "marked_hit", "failed", "completed_tail", "verified_idiom",
                                        "late_ignored", "timeout")
                        or not isinstance(a["tactic"], str) or not a["tactic"].strip()
                        or not _nonnegative_int(a["atoms_submitted"])
                        or a["atoms_submitted"] != count_tactic_atoms(a["tactic"])
                        or not isinstance(a["axioms"], list)):
                    raise ValueError("Invalid attempt record")
                if a["status"] == "proved" and (
                        not _finite_ms(a["wall_at_finish_ms"])
                        or a["wall_at_finish_ms"] > row["wall_clock_ms"]):
                    raise ValueError("Winner timestamp exceeds the recorded elapsed time")
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed checkpoint") from exc


def checkpoint_path(directory, spec, ordering, arm):
    return directory / f"{spec['label']}__{ordering}__{arm}.json"


def _checkpoint_number(token):
    # The writer serializes Python floats at round-trip precision. Reject
    # decimals which would disappear into a neighboring float on load, before
    # digest verification or comparison with the canonical ledger duration.
    value = float(token)
    if not math.isfinite(value) or Decimal(token) != Decimal(str(value)):
        raise ValueError(f"Noncanonical checkpoint number {token}")
    return value


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field in checkpoint")
    return obj


def read_checkpoint(path, spec, ordering, arm, config, *, replay_context=None):
    try:
        cell = json.loads(path.read_bytes(), parse_float=_checkpoint_number,
                          parse_constant=_checkpoint_number, object_pairs_hook=_unique_fields)
        validate_checkpoint(cell, spec, ordering, arm, config)
        verify_checkpoint_replay(cell, spec, replay_context=replay_context)
        return cell
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot use checkpoint {path}: {exc}") from exc


def _load_replay_context(spec):
    """Reconstruct the frozen header and select only the registered theorem interfaces."""
    meta, candidates = parse_candidate(spec["module"], max_cands=200)
    by_name = {r["fq_name"]: r for r in candidates}
    fields = ("sig", "name", "fq_name", "clean_name", "section_vars", "short_name")
    rows = []
    for target in spec["targets"]:
        row = by_name.get(target["fq_name"])
        if (row is None or row["name"] != target.get("name") or row["clean_name"] != target.get("clean_name")
                or len(row["section_vars"]) != target.get("section_vars_count")):
            raise ValueError(f"Theorem interface differs from manifest: {target['fq_name']}")
        rows.append({k: row[k] for k in fields})
    extra = spec["extra_imports"]
    header = "\n".join(dev.build_header(meta, extra)) + "\n"
    dev.assert_hidden(header, rows)
    return meta, {row["fq_name"]: row for row in rows}


def verify_checkpoint_replay(cell, spec, replay_context=None):
    meta, by_fq = replay_context if replay_context is not None else _load_replay_context(spec)
    proofs = [(by_fq[r["fq_name"]], r["win_tactic"]) for r in cell["per_theorem"] if r["solved"]]
    live = dev.lean.certify_full_arm_replay(meta, spec["extra_imports"], proofs,
                                           allowed_axioms=ALLOWED_TRUST_AXIOMS, timeout_s=90)
    if (not isinstance(live, dict) or live.get("ok") is not True
            or type(live.get("rc")) is not int or live["rc"] != 0
            or live.get("has_axiom_decl") is not False or live.get("bad_axioms") != []
            or live.get("timed_out") is not False or len(proofs) != cell["solved"]
            or any(type(live.get(k)) is not int or live[k] != len(proofs)
                   for k in ("replayed_count", "expected_count"))):
        raise ValueError(f"Independent Lean replay failed for {spec['label']}: {live}")
    if not proofs:
        # The frozen certifier returns an empty receipt without elaborating the header.
        header = "\n".join(dev.build_header(meta, spec["extra_imports"], max_heartbeats=400000)) + "\n"
        rc, _, output, _, timed_out = dev.lean.run_lean_json(header, timeout_s=90)
        if timed_out or rc != 0 or re.search(r"^\s*axiom\s+", header, re.M):
            raise ValueError(f"Independent Lean replay failed for empty stream {spec['label']}: {output[-600:]}")


def prepare_module(spec, replay_context=None):
    meta, by_fq = replay_context if replay_context is not None else _load_replay_context(spec)
    rows = [by_fq[t["fq_name"]] for t in spec["targets"]]
    extra = spec["extra_imports"]
    header = "\n".join(dev.build_header(meta, extra)) + "\n"

    def read_states(type_info=None):
        read = partial(dev.lean.get_initial_state, meta, extra, type_info=type_info)
        with ThreadPoolExecutor(max_workers=4) as pool:
            states = [st for st, _ in pool.map(read, rows)]
        for row, state in zip(rows, states):
            if not state.get("goal"):
                raise RuntimeError(f"Missing initial state for {row['fq_name']}")
        return states

    raw = read_states()
    types = dev.lean.reflect_types_and_relations(meta, extra, raw)
    states = read_states(types)
    definitions = dev.lean.reflect_module_definitions(meta, extra, states)
    for state in states:
        state["definitions"] = definitions
    index = dev.UpstreamDAGIndex(spec["module"], meta["imports"])
    if index.target_mod in index.indexed_modules:
        raise ValueError("Target module in upstream DAG")
    return meta, rows, header, states, types, definitions, index


def run_module(spec, arms, orderings, config, directory):
    prepared = None
    replay_context = None
    for ordering in orderings:
        for arm in arms:
            path = checkpoint_path(directory, spec, ordering, arm)
            if path.exists():
                if replay_context is None:
                    if prepared is None:
                        replay_context = _load_replay_context(spec)
                    else:
                        replay_context = prepared[0], {r["fq_name"]: r for r in prepared[1]}
                read_checkpoint(path, spec, ordering, arm, config, replay_context=replay_context)
                continue
            if prepared is None:
                prepared = prepare_module(spec, replay_context=replay_context)
            cell = dev.run_stream(_ordered_spec(spec, ordering), arm, config, prepared)
            cell["ordering"] = ordering
            del cell["sha256"]
            cell["sha256"] = digest(cell)
            validate_checkpoint(cell, spec, ordering, arm, config)
            atomic_json(path, cell)
            print(f"{path.stem}  {cell['solved']}/{cell['n']} replay-certified", flush=True)


def analyze(manifest, arms, orderings, config, directory):
    specs = manifest["modules"]
    if manifest["manifest_sha256"] != config["manifest_sha256"]:
        raise ValueError("Analysis manifest and configuration differ")
    full = set(arms) == set(ARMS) and set(orderings) == set(ORDERINGS)
    if full:
        frozen = load_verified_manifest()
        if payload_sha(manifest) != frozen["manifest_sha256"]:
            raise ValueError("Analysis cohort differs from the preregistered manifest")
        expected = configuration(frozen["manifest_sha256"], config["workers"], config["module_jobs"])
        if digest(config) != digest(expected):
            raise ValueError("Analysis configuration differs from the frozen run")

    def read_summary(stream):
        spec, ordering, arm = stream
        path = checkpoint_path(directory, spec, ordering, arm)
        cell = read_checkpoint(path, spec, ordering, arm, config, replay_context=contexts[spec["label"]])
        # Release large attempts and tactic strings in the worker after replay.
        summary = dict(solved=cell["solved"], n=cell["n"], sha256=cell["sha256"],
                       per_theorem=[{k: r[k] for k in ("fq_name", "solved", "capped_time_ms")}
                                    for r in cell["per_theorem"]])
        return (spec["label"], ordering, arm), summary

    workers = max(1, min(16, config["module_jobs"] * config["workers"]))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        contexts = {spec["label"]: ctx for spec, ctx in zip(specs, pool.map(_load_replay_context, specs))}
        streams = ((spec, o, a) for spec in specs for o in orderings for a in arms)
        cells = dict(pool.map(read_summary, streams))
    report = analyze_validated_cells(specs, cells, arms, orderings, confirmatory_eligible=full)
    report.update(config=config, checkpoint_hashes={"__".join(k): v["sha256"] for k, v in cells.items()},
                  independent_replay_verified=True, independent_replay_proofs=sum(c["solved"] for c in cells.values()))
    return report


def _selection(args, registered):
    if args is None:
        return registered
    values = [v for group in args for v in group.split(",")]
    if len(set(values)) != len(values) or not set(values) <= set(registered):
        raise ValueError(f"Expected distinct choices from {', '.join(registered)}")
    return tuple(v for v in registered if v in values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module-jobs", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--arms", nargs="+", help="Arm names, separated by commas or spaces")
    parser.add_argument("--orderings", nargs="+", help="Ordering names, separated by commas or spaces")
    parser.add_argument("--analyze-only", action="store_true", help="Read and verify existing checkpoints")
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    try:
        arms = _selection(args.arms, ARMS)
        orderings = _selection(args.orderings, ORDERINGS)
        if min(args.module_jobs, args.workers) < 1:
            raise ValueError("Worker and module job counts must be positive")
    except ValueError as exc:
        parser.error(str(exc))
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.execve(sys.executable, [sys.executable, "-B", __file__, *sys.argv[1:]],
                  {**os.environ, "PYTHONHASHSEED": "0"})
    manifest = load_verified_manifest()
    config = configuration(manifest["manifest_sha256"], args.workers, args.module_jobs)
    directory = args.results_dir
    if not args.analyze_only:
        directory.mkdir(parents=True, exist_ok=True)
    elif not directory.is_dir():
        parser.exit(1, f"Missing checkpoint directory {directory}\n")
    with experiment_lock(directory):
        if not args.analyze_only:
            run = partial(run_module, arms=arms, orderings=orderings, config=config, directory=directory)
            with ThreadPoolExecutor(max_workers=args.module_jobs) as pool:
                for _ in pool.map(run, manifest["modules"]):
                    pass
        report = analyze(manifest, arms, orderings, config, directory)
        full = len(arms) == len(ARMS) and len(orderings) == len(ORDERINGS)
        name = "summary.json" if full else f"partial_{digest([arms, orderings])[:16]}.json"
        atomic_json(directory / name, report)
        print(f"Validated {len(report['checkpoint_hashes'])}/600 streams. Report: {directory / name}")


BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 20260419
CONTRAST_FAMILY = tuple("CTMR_v3_vs_" + arm for arm in (
    "B0_Plus", "Flat_Strong", "Flat_BridgeAssist", "CTMR_v3_NoMorphism", "CTMR_v3_NoMacro",
))


def holm_adjust(raw):
    """Step-down adjustment within the prespecified five hypotheses, including on partial runs."""
    if not set(raw) <= set(CONTRAST_FAMILY):
        raise ValueError("Unregistered hypothesis in Holm adjustment")
    adjusted = {}
    previous = Fraction(0)
    for rank, (cid, p) in enumerate(sorted(raw.items(), key=lambda item: item[1])):
        if not 0 <= p <= 1:
            raise ValueError("Invalid bootstrap p-value")
        previous = min(Fraction(1), max(previous, Fraction(p) * (len(CONTRAST_FAMILY) - rank)))
        adjusted[cid] = previous
    return adjusted


def bootstrap_interval(sorted_draws, denominator=1):
    """Frozen percentile indices and two-sided tail probabilities with exact arithmetic."""
    n = len(sorted_draws)
    if n < 1 or denominator <= 0:
        raise ValueError("Bootstrap requires positive sample size and scale")

    def ci(tail_denominator):
        tail = Fraction(1, tail_denominator)
        return [Fraction(sorted_draws[int(q * n)], denominator) for q in (tail, 1 - tail)]

    tail_count = min(bisect_right(sorted_draws, 0), n - bisect_left(sorted_draws, 0))
    return dict(ci95=ci(40), simultaneous_ci95=ci(40 * len(CONTRAST_FAMILY)),
                p_raw=min(Fraction(1), Fraction(2 * tail_count, n)))


@lru_cache(maxsize=12)
def _cluster_draws(group_sizes, replicates, seed):
    """Index each module once. Every endpoint and contrast uses the same paired resamples."""
    rng = random.Random(seed)
    groups = []
    start = 0
    for size in group_sizes:
        groups.append(range(start, start + size))
        start += size
    return tuple(bytes(rng.choice(group) for group in groups for _ in group)
                 for _ in range(replicates))


def _resampled_sums(values, draws):
    get = values.__getitem__
    return [sum(map(get, sample)) for sample in draws]


def _bootstrap_endpoint(deltas, counts, draws, sampled_counts):
    """Pool paired evaluation differences over the sampled module multiplicities."""
    point = sum(deltas, Fraction(0)) / sum(counts)
    if all(value == point * count for value, count in zip(deltas, counts)):
        # Every replicate has this value, even when strata contain unequal target counts.
        return dict(point=point, ci95=[point, point], simultaneous_ci95=[point, point],
                    p_raw=Fraction(int(point == 0)))
    scale = math.lcm(*(v.denominator for v in deltas))
    numerators = tuple(int(value * scale) for value in deltas)
    sampled = _resampled_sums(numerators, draws)
    if sampled_counts is None:
        intervals = bootstrap_interval(sorted(sampled), scale * sum(counts))
    else:
        # Strata can contribute different numbers of theorems per module.
        ratios = sorted(Fraction(v, scale * n) for v, n in zip(sampled, sampled_counts))
        intervals = bootstrap_interval(ratios)
    return dict(point=point, **intervals)


@dataclass
class _EndpointTotals:
    n: int = 0
    solved: int = 0
    capped_ms: Fraction = Fraction(0)

    def add(self, solved, capped_ms):
        self.n += 1
        self.solved += int(solved)
        self.capped_ms += capped_ms


def _study_totals(specs, cells, arms, orderings):
    """Accumulate per-module paired sufficient statistics from canonical, validated rows."""
    totals = defaultdict(_EndpointTotals)
    for spec in specs:
        label = spec["label"]
        targets = {t["fq_name"]: t for t in spec["targets"]}
        for ordering in orderings:
            for arm in arms:
                rows = cells[label, ordering, arm]["per_theorem"]
                if len(rows) != len(targets) or {r["fq_name"] for r in rows} != targets.keys():
                    raise ValueError(f"Missing or duplicate target in {label}/{ordering}/{arm}")
                for row in rows:
                    t = targets[row["fq_name"]]
                    scopes = [("overall", None), ("per_ordering", ordering)]
                    if t["never_exposed_in_dev"]:
                        scopes.append(("strata", "never_exposed_in_dev"))
                    if not t["touches_dev_carrier_type"]:
                        scopes.append(("strata", "strict_unseen_carrier"))
                    ms = Fraction(str(row["capped_time_ms"]))
                    for scope, key in scopes:
                        totals[scope, key, label, arm].add(row["solved"], ms)
    return totals


def _panel_contrasts(specs, totals, scope, key, arms):
    """Compute intervals and multiplicity adjustment separately for each metric and sampling plan."""
    comparators = {cid: cid.removeprefix("CTMR_v3_vs_") for cid in CONTRAST_FAMILY
                   if "CTMR_v3" in arms and cid.removeprefix("CTMR_v3_vs_") in arms}
    if not comparators:
        return {}
    specs = sorted((s for s in specs if (scope, key, s["label"], "CTMR_v3") in totals),
                   key=lambda s: s["family"])
    ctmr = [totals[scope, key, s["label"], "CTMR_v3"] for s in specs]
    counts = tuple(t.n for t in ctmr)
    reports = {cid: dict(n_evals=sum(counts), n_modules=len(specs), stratified=None,
                         unstratified=None) for cid in comparators}
    if not specs:
        return reports

    by_family = Counter(s["family"] for s in specs)
    for plan, sizes in (("stratified", tuple(by_family.values())), ("unstratified", (len(specs),))):
        draws = _cluster_draws(sizes, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED)
        sampled_counts = _resampled_sums(counts, draws) if len(set(counts)) > 1 else None
        for cid, arm in comparators.items():
            baseline = [totals[scope, key, s["label"], arm] for s in specs]
            if counts != tuple(t.n for t in baseline):
                raise ValueError(f"Unpaired denominator for {cid}")
            paired = list(zip(ctmr, baseline))
            endpoints = {
                "solve_pp": [100 * (a.solved - b.solved) for a, b in paired],
                "capped_time_ms": [a.capped_ms - b.capped_ms for a, b in paired],
            }
            reports[cid][plan] = {metric: _bootstrap_endpoint(values, counts, draws, sampled_counts)
                                  for metric, values in endpoints.items()}
        for metric in ("solve_pp", "capped_time_ms"):
            adjusted = holm_adjust({cid: panel[plan][metric]["p_raw"] for cid, panel in reports.items()})
            for cid, p_holm in adjusted.items():
                reports[cid][plan][metric]["p_holm"] = p_holm
    return reports


def confirmatory_gates(contrasts, eligible):
    """Apply official decisions to exact stratified solve-rate estimates in percentage points."""
    gates = dict(G0_integrity=bool(eligible), G1_system_value=None, G2_breadth_and_ordering=None,
                 G3_operator_attribution=None)
    if not eligible:
        return gates
    if set(contrasts) != set(CONTRAST_FAMILY):
        raise ValueError("Official decisions require the full contrast family")

    def solve(panel):
        return panel["stratified"]["solve_pp"]

    flats = [contrasts["CTMR_v3_vs_" + arm] for arm in ("Flat_Strong", "Flat_BridgeAssist")]
    gates["G1_system_value"] = all(
        Fraction(solve(c["overall"])["point"]) >= 5
        and Fraction(solve(c["overall"])["simultaneous_ci95"][0]) > 0 for c in flats)

    def point(c, scope, key):
        return Fraction(solve(c[scope][key])["point"])

    families = set(flats[0]["per_family"])
    orders = set(ORDERINGS)
    if (len(families) != 5 or "H1_Arith_DivMod_Order" not in families
            or any(set(c["per_family"]) != families or set(c["lofo"]) != families
                   or set(c["per_ordering"]) != orders for c in flats)):
        raise ValueError("Incomplete breadth or ordering evidence")
    family_min = [min(point(c, "per_family", f) for c in flats) for f in families]
    gates["G2_breadth_and_ordering"] = (
        sum(x > 0 for x in family_min) >= 4 and min(family_min) >= Fraction(-1, 2)
        and all(point(c, "lofo", f) > 0 for c in flats for f in families)
        and all(point(c, "per_ordering", o) > 0 for c in flats for o in orders))
    operators = [solve(contrasts["CTMR_v3_vs_" + arm]["overall"])
                 for arm in ("CTMR_v3_NoMorphism", "CTMR_v3_NoMacro")]
    gates["G3_operator_attribution"] = all(
        Fraction(op["point"]) > 0 and Fraction(op["ci95"][0]) > 0 for op in operators)
    return gates


def _rational_strings(obj):
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _rational_strings(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rational_strings(v) for v in obj]
    return obj


def analyze_validated_cells(specs, cells, arms, orderings, *, confirmatory_eligible):
    """Summarize the validated rectangular panel, withholding official decisions on subsets."""
    labels = [s["label"] for s in specs]
    if (not labels or not arms or not orderings or len(set(labels)) != len(labels)
            or len(set(arms)) != len(arms) or len(set(orderings)) != len(orderings)):
        raise ValueError("Empty or duplicate study dimension")
    if set(cells) != {(label, o, a) for label in labels for o in orderings for a in arms}:
        raise ValueError("Missing or unexpected checkpoints in selected panel")

    totals = _study_totals(specs, cells, arms, orderings)
    contrasts = {cid: {"per_family": {}, "per_ordering": {}, "lofo": {}, "strata": {}}
                 for cid in CONTRAST_FAMILY if "CTMR_v3" in arms and cid.removeprefix("CTMR_v3_vs_") in arms}
    family_counts = Counter(s["family"] for s in specs)
    for cid, panel in _panel_contrasts(specs, totals, "overall", None, arms).items():
        contrasts[cid]["overall"] = panel

    def attach(scope, key, included, source_scope="overall", source_key=None):
        for cid, panel in _panel_contrasts(included, totals, source_scope, source_key, arms).items():
            contrasts[cid][scope][key] = panel

    for family in sorted(family_counts):
        attach("per_family", family, [s for s in specs if s["family"] == family])
        attach("lofo", family, [s for s in specs if s["family"] != family])
    for ordering in orderings:
        attach("per_ordering", ordering, specs, "per_ordering", ordering)
    for stratum in ("never_exposed_in_dev", "strict_unseen_carrier"):
        attach("strata", stratum, specs, "strata", stratum)

    summaries = {}
    for arm in arms:
        data = [totals["overall", None, label, arm] for label in labels]
        n = sum(t.n for t in data)
        solved = sum(t.solved for t in data)
        summaries[arm] = dict(n_evals=n, solved=solved, solve_pct=Fraction(100 * solved, n),
                              mean_capped_ms=sum(t.capped_ms for t in data) / n)

    full = (confirmatory_eligible is True and BOOTSTRAP_REPLICATES == 20_000
            and len(cells) == 600 and len(arms) == 6 and len(contrasts) == 5
            and len(family_counts) == 5 and all(n == 4 for n in family_counts.values())
            and all(len(s["targets"]) == 20 for s in specs)
            and set(orderings) == set(ORDERINGS))
    return _rational_strings(dict(
        confirmatory_eligible=full, valid_checkpoints=len(cells), replay_failures=0, call_bound_count=0,
        evaluated_theorems=sum(s["n_evals"] for s in summaries.values()), arm_summary=summaries,
        fixed_contrast_family=list(CONTRAST_FAMILY), bootstrap_replicates=BOOTSTRAP_REPLICATES,
        bootstrap_seed=BOOTSTRAP_SEED, contrasts=contrasts, gates=confirmatory_gates(contrasts, full),
        method={
            "endpoints": "CTMR minus comparator, solve in percentage points and mean capped time in ms.",
            "resampling": "Paired modules with replacement, preserving all selected targets and orderings. "
                          "Stratified draws retain the module count per family.",
            "strata": "Pool target evaluations within the selected stratum. Resample contributing modules. "
                      "strict_unseen_carrier selects targets with touches_dev_carrier_type=false.",
            "multiplicity": "Holm p-values and Bonferroni simultaneous 95% intervals across the fixed five "
                            "contrasts within each endpoint, panel, and sampling plan.",
            "gates": "G1 uses stratified simultaneous 95% lower bounds. G2 applies to both flat baselines "
                     "jointly with a -0.5 pp family floor including H1. G3 requires both ablations to have "
                     "strictly positive effects and ordinary stratified 95% lower bounds.",
        }))

if __name__ == "__main__":
    main()
