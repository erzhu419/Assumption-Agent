"""Run the source-ordered Dev-v2 screen, with one clean verifier pool per stream."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from math import lcm
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cai_v2.lean_backend import (
    ALLOWED_TRUST_AXIOMS, LEAN_BIN, build_header, parse_file_preamble_and_theorems,
    run_lean_json,
)
from cai_v2.upstream_dag import UpstreamDAGIndex
from cai_v3 import lean_backend_v3 as lean
from cai_v3.prover_v3 import ProverV3, has_trace_marker

MANIFEST = ROOT / "cai_v2" / "holdout_manifest_v1.json"
FROZEN_SHA = "40b4f6ae9ed375995cbd17b92021acb3e323a766d1ff73232f82fd2089870d07"
RESULTS = PACKAGE / "results_dev_v2"
PRIMARY = ("B0_Plus", "Flat_Strong", "Flat_BridgeAssist", "CTMR_v3")
ABLATIONS = ("CTMR_v3_NoMorphism", "CTMR_v3_NoMacro")
BUDGET = dict(profile="wall_only_5s", wall_cap_s=5.0, per_req_cap_s=5.0,
              max_calls=200, max_atoms=None)
REPLICATES = 20_000
SEED = 20260419


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_manifest():
    doc = json.loads(MANIFEST.read_text())
    claimed = doc.pop("manifest_sha256")
    sha = hashlib.sha256(json.dumps(doc, indent=2).encode()).hexdigest()
    if sha != claimed or sha != FROZEN_SHA:
        raise ValueError("Dev-v2 manifest identity mismatch")
    return doc


def configuration(workers, jobs):
    sources = ("lean_backend_v3.py", "morphism_engine_v3.py", "prover_v3.py", Path(__file__).name)
    version = subprocess.check_output([LEAN_BIN, "--version"], text=True).strip()
    if not version.startswith("Lean (version 4.35.0,"):
        raise RuntimeError(f"Unexpected Lean version {version}")
    return dict(manifest=FROZEN_SHA, implementation=digest([(PACKAGE / p).read_text() for p in sources]),
                lean=version, backend="persistent", workers=workers, module_jobs=jobs,
                ordering="source", budget=BUDGET)


def assert_hidden(header, targets):
    """Verify every selected fully-qualified name is unknown on its own #check line."""
    lines = header.splitlines()
    offset = len(lines) + 1
    lines.extend("#check @_root_." + row["fq_name"] for row in targets)
    rc, ds, out, _, timeout = run_lean_json("\n".join(lines) + "\n", timeout_s=30)
    errors = [d for d in ds if d["severity"] == "error"]
    expected = {i: row["fq_name"] for i, row in enumerate(targets, offset)}
    if timeout or rc == 0 or len(errors) != len(targets):
        raise RuntimeError(f"Header leakage probe failed: {out[-400:]}")
    for err in errors:
        name = expected.pop(err["line"], None)
        # Lean omits lexical escapes around keyword identifiers in errors.
        msg = re.fullmatch(r"Unknown (?:constant|identifier) `([^`]+)`", err["data"])
        if not name or not msg or msg[1].removeprefix("_root_.") != name.replace("«", "").replace("»", ""):
            raise RuntimeError(f"Unexpected header diagnostic: {err}")


def prepare(spec):
    meta, candidates = parse_file_preamble_and_theorems(spec["module"], max_cands=200)
    by_fq = {r["fq_name"]: r for r in candidates}
    # Only interfaces cross into state acquisition, retrieval, search, and replay.
    rows = [{k: by_fq[t["fq_name"]][k] for k in ("sig", "name", "fq_name", "clean_name",
                                                   "section_vars", "short_name")}
            for t in spec["targets"]]
    extra = spec["extra_imports"]
    header = "\n".join(build_header(meta, extra)) + "\n"
    assert_hidden(header, rows)

    def read_states(type_info=None):
        with ThreadPoolExecutor(max_workers=4) as pool:
            read = partial(lean.get_initial_state, meta, extra, type_info=type_info)
            states = [st for st, _ in pool.map(read, rows)]
        for row, st in zip(rows, states):
            if not st.get("goal"):
                raise RuntimeError(f"Missing initial state for {row['fq_name']}")
        return states

    raw = read_states()
    types = lean.reflect_types_and_relations(meta, extra, raw)
    states = read_states(types)
    definitions = lean.reflect_module_definitions(meta, extra, states)
    for st in states:
        st["definitions"] = definitions
    index = UpstreamDAGIndex(spec["module"], meta["imports"])
    if index.target_mod in index.indexed_modules:
        raise RuntimeError("Target module in upstream DAG")
    return meta, rows, header, states, types, definitions, index


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix="." + path.name,
                                     delete=False, encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def check_cell(cell, spec, arm, config):
    """Use the same checks on commit, resume and analysis. Bind receipts to ordered proof text."""
    if cell.get("sha256") != digest({k: v for k, v in cell.items() if k != "sha256"}):
        raise ValueError("Checkpoint digest mismatch")
    if (cell["config"] != config or cell["arm"] != arm or cell["module"] != spec["module"]
            or cell["label"] != spec["label"] or cell["family"] != spec["family"]):
        raise ValueError("Checkpoint identity mismatch")
    rows = cell["per_theorem"]
    expected = [spec["targets"][i]["fq_name"] for i in spec["orderings"]["source"]]
    if [r["fq_name"] for r in rows] != expected:
        raise ValueError("Checkpoint theorem order mismatch")
    pairs = []
    for r in rows:
        attempts = r["attempts"]
        winners = [a for a in attempts if a["status"] == "proved"]
        if (type(r["solved"]) is not bool or len(winners) != int(r["solved"])
                or len(attempts) != r["launched_calls"] or r["launched_calls"] > BUDGET["max_calls"]
                or sum(a["atoms_submitted"] for a in attempts) != r["atoms_submitted"]
                or r["call_bound"] is not False or r["call_cap_truncations"] or r["atom_bound"] is not False
                or (not r["solved"] and r["launched_calls"] >= BUDGET["max_calls"])
                or r["elapsed_ms"] < 0
                or r["capped_time_ms"] != (r["elapsed_ms"] if r["solved"] else 5000.0)):
            raise ValueError(f"Invalid three-ledger record for {r['fq_name']}")
        if r["solved"]:
            if (not isinstance(r["win_tactic"], str) or not r["win_tactic"] or has_trace_marker(r["win_tactic"])
                    or winners[0]["tactic"] != r["win_tactic"]
                    or winners[0]["axioms"] != r["win_axioms"]
                    or set(r["win_axioms"]) - ALLOWED_TRUST_AXIOMS or r["elapsed_ms"] > 5000.0):
                raise ValueError("Uncertified or late win")
            pairs.append([r["fq_name"], r["win_tactic"]])
    rep = cell["replay_certified"]
    if (cell["solved"] != len(pairs) or cell["n"] != len(rows)
            or cell["call_bound_count"] != 0 or rep["pairs_sha256"] != digest(pairs)
            or rep["ok"] is not True or type(rep["rc"]) is not int or rep["rc"] != 0
            or rep["bad_axioms"] != [] or rep["has_axiom_decl"] is not False
            or rep["timed_out"] is not False or rep["error_tail"] != ""
            or any(type(rep[k]) is not int or rep[k] != len(pairs)
                   for k in ("expected_count", "replayed_count"))):
        raise ValueError("Incomplete standalone replay")


def run_stream(spec, arm, config, prepared):
    start = time.monotonic()
    meta, rows, header, states, types, definitions, index = prepared
    extra = spec["extra_imports"]
    session = ProverV3(arm, meta, extra, types, index,
                       has_grind="import Init.Grind" in extra,
                       has_omega="import Init.Omega" in extra, definitions=definitions)
    records, proofs = [], []
    with lean.LeanVerifierBackendV3(n_workers=config["workers"]) as backend:
        backend.warmup_prefix(header)
        for i in spec["orderings"]["source"]:
            row = rows[i]
            lg = session.solve_theorem(row, states[i], backend, wall_cap_s=BUDGET["wall_cap_s"],
                                       max_launched_calls=BUDGET["max_calls"], max_atoms=None,
                                       per_req_cap_s=BUDGET["per_req_cap_s"])
            record = lg.to_summary_dict()
            record.update(fq_name=row["fq_name"], elapsed_ms=lg.elapsed_s() * 1000,
                          capped_time_ms=lg.capped_time_ms(), call_bound=lg.call_was_bound(),
                          call_cap_truncations=lg.call_cap_truncations, atom_bound=lg.atom_was_bound(),
                          wall_bound=lg.wall_was_bound(), wall_cap_refusals=lg.wall_cap_refusals,
                          wall_cap_shortened_reqs=lg.wall_cap_shortened_reqs)
            records.append(record)
            if lg.solved:
                proofs.append((row, lg.win_tactic))
    replay = lean.certify_full_arm_replay(meta, extra, proofs, timeout_s=90)
    if not replay["ok"]:
        raise RuntimeError(f"Standalone replay failed on {spec['label']}/{arm}: {replay}")
    replay["pairs_sha256"] = digest([[r["fq_name"], tac] for r, tac in proofs])
    cell = dict(label=spec["label"], family=spec["family"], module=spec["module"], arm=arm,
                config=config, n=len(records), solved=len(proofs),
                call_bound_count=sum(r["call_bound"] for r in records),
                stream_wall_s=round(time.monotonic() - start, 3),
                per_theorem=records, replay_certified=replay)
    cell["sha256"] = digest(cell)
    check_cell(cell, spec, arm, config)
    return cell


def run_module(spec, arms, config):
    cells = {}
    prepared = None
    for arm in arms:
        path = RESULTS / f"{spec['label']}__source__{arm}.json"
        if path.exists():
            existing = json.loads(path.read_text())
            if existing.get("config") == config:
                check_cell(existing, spec, arm, config)
                cells[arm] = existing
                continue
        if prepared is None:
            prepared = prepare(spec)
        cell = run_stream(spec, arm, config, prepared)
        atomic_json(path, cell)
        print(f"{spec['label']} {arm} {cell['solved']}/{cell['n']}  "
              f"replay=OK calls_bound=0 stream={cell['stream_wall_s']:.1f}s", flush=True)
        cells[arm] = cell
    return cells


def paired_bootstrap(deltas):
    """Resample entire paired modules with replacement within each family.

    Scale Fractions to their common denominator once. Each replicate is an
    exact integer numerator for the same rational percentage-point mean.
    """
    n = sum(map(len, deltas.values()))
    scale = lcm(*(x.denominator for group in deltas.values() for x in group))
    groups = [[int(scale * x) for x in deltas[k]] for k in sorted(deltas)]
    rng = random.Random(SEED)
    draws = sorted(sum(group[rng.randrange(len(group))] for group in groups for _ in group)
                   for _ in range(REPLICATES))

    def to_pp(num):
        return Fraction(100 * num, scale * n)

    return dict(point_pp=str(to_pp(sum(map(sum, groups)))),
                ci95_pp=[str(to_pp(draws[i])) for i in (REPLICATES // 40, 39 * REPLICATES // 40)],
                replicates=REPLICATES, seed=SEED, clusters=n)


def analyze(specs, streams, config):
    if len(specs) != len(streams) or len({s["label"] for s in specs}) != len(specs):
        raise ValueError("Duplicate or missing module streams")
    totals = defaultdict(int)
    deltas = {arm: defaultdict(list) for arm in PRIMARY[1:3]}
    for spec, cells in zip(specs, streams):
        if not set(PRIMARY).issubset(cells):
            raise ValueError("Incomplete primary streams")
        for arm, cell in cells.items():
            check_cell(cell, spec, arm, config)
            totals[arm] += cell["solved"]
        for arm, families in deltas.items():
            families[spec["family"]].append(Fraction(cells["CTMR_v3"]["solved"] - cells[arm]["solved"],
                                                      len(spec["targets"])))
    full = sorted(specs, key=lambda s: s["label"]) == sorted(
        load_manifest()["modules"], key=lambda s: s["label"])
    contrasts = {arm: paired_bootstrap(families) for arm, families in deltas.items()}
    family_pp = {arm: {f: str(sum(v, Fraction()) * 100 / len(v)) for f, v in groups.items()}
                 for arm, groups in deltas.items()}
    families = next(iter(family_pp.values()))
    positive = [f for f in families if all(Fraction(v[f]) > 0 for v in family_pp.values())]
    passes = all(Fraction(v["point_pp"]) >= 8 for v in contrasts.values()) and len(positive) >= 4
    return dict(dev_v2_gate=("PASS" if passes else "FAIL") if full else "PARTIAL",
                target_count=sum(len(s["targets"]) for s in specs),
                modules=[s["label"] for s in specs], totals=dict(totals),
                contrasts=contrasts, family_delta_pp=family_pp, families_positive_vs_both=positive,
                replay_failures=0, call_bound=0, config=config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modules", help="Comma-separated manifest labels (default: all 20)")
    parser.add_argument("--ablations", action="store_true", help="Also run both component ablations")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=2, help="Concurrent module streams")
    args = parser.parse_args()
    if min(args.workers, args.jobs) < 1:
        parser.error("workers and jobs must be positive")
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.execve(sys.executable, [sys.executable, "-B", __file__, *sys.argv[1:]],
                  {**os.environ, "PYTHONHASHSEED": "0"})
    specs = load_manifest()["modules"]
    if args.modules is not None:
        names = args.modules.split(",")
        selected = {m["label"]: m for m in specs}
        if len(set(names)) != len(names) or any(n not in selected for n in names):
            parser.error("unknown or duplicate module label")
        specs = [selected[n] for n in names]
    arms = PRIMARY + (ABLATIONS if args.ablations else ())
    config = configuration(args.workers, args.jobs)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        streams = list(pool.map(partial(run_module, arms=arms, config=config), specs))
    report = analyze(specs, streams, config)
    name = "summary" if report["dev_v2_gate"] != "PARTIAL" else "sanity_" + "_".join(report["modules"])
    atomic_json(RESULTS / (name + ".json"), report)
    print(f"Dev-v2 {report['dev_v2_gate']}  N={report['target_count']}  "
          f"solves={report['totals']}  replay_failures=0  call_bound=0", flush=True)


if __name__ == "__main__":
    main()
