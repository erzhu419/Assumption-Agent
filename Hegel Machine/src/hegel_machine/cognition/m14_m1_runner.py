"""Offline M1 campaign. Only independent cells run concurrently.

Checkpoints are tied to the pinned runtime, registered inputs, implementation
and worker settings. Each committed line contains one whole cell in arm order.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

from . import m14_lean_kernel as kernel
from .m14_contracts import CertifiedArtifact, ClientRoute, DependencyMetadata, PublishedManifest
from .m14_journal import _mkdir, _persist, _read, _sealed, digest, dispatch_snapshot
from .m14_m1_comparators import (
    ABLATION_K_ARMS, ALL_K_ARMS, NEGATIVE_CONTROL_ARMS, SOUND_K_ARMS, StreamOracleBundle,
    ColdPreparation, measure_extraction, prepare_cold_oracle, run_cell_arm, solve_exact_small_dag,
)
from .m14_m1_lean_runner import assert_zero_live_dispatch, run_lake_b_service
from .m14_m1_stats import render_m1_markdown_report, summarize_m1_campaign
from .m14_m1_streams import MAIN_STREAM_IDS, PROVENANCE_REGISTRY, SCALES, ZERO_DEMAND_IDS, build_stream

_HEGEL = Path(__file__).resolve().parents[3]
_ARCH = _HEGEL / "docs/architecture"
_INVENTORY = _ARCH / "M14_M1_BENCHMARK_INVENTORY.json"
_PREREG = _ARCH / "M14_M1_PREREGISTRATION.md"
_MARCH = _ARCH / "M14_MARCH_MANIFEST.json"
_G0 = "22a7e0cbd7d7ff3748462512ddc340d182b508da"
_G0_EVIDENCE_SHA256 = "74938e348376f8f55f89d459968a64f351adebdc7131009030bb7377b0849aae"
DEFAULT_OUTPUT_DIR = _HEGEL / "docs/evidence/m14_m1"
BUDGETS = (2, 4, 8, 16, None)
AUDIT_ARMS = ("G_11_formal", "Flat-CAS", "Lazy_demand_only", "F_01_inc_coarse", "M3_full_wipe")


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _git(*args):
    return subprocess.check_output(
        ["/usr/bin/git", "--no-optional-locks", *args], cwd=_HEGEL.parent, timeout=30,
        env={"GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1"})


def _baseline_paths():
    """Enumerate the pinned tree, never a possibly incomplete working directory."""
    march_path = str(_MARCH.relative_to(_HEGEL.parent))
    march = json.loads(_git("cat-file", "blob", f"{_G0}:{march_path}"))
    modules = march["frozen_cognition_modules_sha256"]
    evidence_dir = "Hegel Machine/docs/evidence"
    dirs = [f"{evidence_dir}/{name}" for name in
            _git("ls-tree", "--name-only", f"{_G0}:{evidence_dir}").decode().splitlines()
            if name.startswith("m13_m2d_")]
    evidence = _git("ls-tree", "-r", "--name-only", _G0, "--", *dirs).decode().splitlines()
    tests = [f"Hegel Machine/tests/{name}" for name in
             _git("ls-tree", "--name-only", f"{_G0}:Hegel Machine/tests").decode().splitlines()
             if name.startswith(("test_m11_", "test_m12_", "test_m13_", "test_u4_", "test_u5_"))
             and name.endswith(".py")]
    g0 = _git("diff-tree", "--no-commit-id", "-r", "--name-only", _G0).decode().splitlines()
    reviewed = march["reviewed_documents"]
    mirrors = {p: d["mirrored_to"] for p, d in reviewed.items() if "mirrored_to" in d}
    if (len(modules), len(evidence), len(tests), len(g0), len(reviewed), len(mirrors)) != (
            18, 19, 28, 20, 2, 1):
        raise RuntimeError("Incomplete G0 baseline inventory")
    return march, {march_path, *modules, *evidence, *tests}, set(g0), mirrors


def _verify_baseline():
    march, frozen, g0, mirrors = _baseline_paths()
    root = _HEGEL.parent
    # Hash actual working bytes, including files marked assume-unchanged in Git.
    for name in sorted(frozen | g0 | march["reviewed_documents"].keys()):
        path = root / name
        expected = sha256(_git("cat-file", "blob", f"{_G0}:{name}")).hexdigest()
        if path.is_symlink() or not path.is_file() or _sha(path) != expected:
            raise RuntimeError(f"Frozen or G0 baseline mismatch: {name}")
    # workflow/ is untracked. Its mirror must match the pinned roadmap blob.
    for name, mirror in mirrors.items():
        if not (root / mirror).is_file() or _sha(root / name) != _sha(root / mirror):
            raise RuntimeError("Roadmap mirror mismatch")
    if _sha(root / march["g0_evidence_index"]) != _G0_EVIDENCE_SHA256:
        raise RuntimeError("G0 evidence manifest mismatch")
    modules = march["frozen_cognition_modules_sha256"]
    if any(_sha(root / p) != h for p, h in modules.items()):
        raise RuntimeError("Frozen M11/M12/M13 cognition module mismatch")
    return modules


def _preflight() -> dict:
    assert_zero_live_dispatch()
    frozen = _verify_baseline()
    host = kernel.host_preflight()
    inventory = json.loads(_INVENTORY.read_bytes())
    if (host != inventory["verified_host_pins"] or inventory["live_llm_calls_permitted"] != 0
            or inventory["schema_version"] != "m14_m1_benchmark_inventory_v1_2"
            or inventory["base_g0_commit"] != _G0
            or inventory["provenance_registry"] != PROVENANCE_REGISTRY
            or _PREREG.stat().st_size != inventory["preregistration_doc"]["bytes"]
            or _sha(_PREREG) != inventory["preregistration_doc"]["sha256"]):
        raise RuntimeError("M1 runtime or preregistration mismatch")
    grid, arms = inventory["grid"], inventory["comparator_service_scopes"]
    if (tuple(s for group in grid["populations"].values() for s in group) != MAIN_STREAM_IDS
            or tuple(grid["separate_zero_demand_controls"]) != ZERO_DEMAND_IDS
            or tuple(grid["nested_active_query_scales_M"]) != SCALES
            or tuple(grid["budgets_per_epoch"]) != BUDGETS
            or tuple(arms["full_grid_sound_k_arms"]) != SOUND_K_ARMS
            or tuple(arms["crossed_diagnostic_ablations_sound_k"]) != ABLATION_K_ARMS
            or tuple(arms["unsound_negative_control"]) != NEGATIVE_CONTROL_ARMS):
        raise RuntimeError("M1 plan differs from the registered grid or arms")
    sources = [*Path(__file__).parent.glob("m14_*.py"), kernel._HELPER,
               _HEGEL / "scripts/m14_run_m1_benchmark.py"]
    return dict(host_pins=host, frozen_cognition_modules_sha256=frozen,
                frozen_66_assets_verified=True, g0_20_deliverables_verified=True,
                base_g0_commit=_G0, g0_evidence_manifest_sha256=_G0_EVIDENCE_SHA256,
                manifest_sha256=_sha(_MARCH),
                source_sha256={str(p.relative_to(_HEGEL)): _sha(p) for p in sorted(sources)},
                sha256={p.name: _sha(p) for p in (_INVENTORY, _PREREG)})


@dataclass(frozen=True)
class _Job:
    stream_id: str
    scale_m: int
    budget: int | None = None
    arms: tuple[str, ...] = ()

    @property
    def layout(self):
        return self.stream_id, self.scale_m


def _balanced(layouts, budgets, arms):
    # Consecutive rows of a cyclic Latin square. Budget-major order keeps
    # positions balanced inside each budget as well as over the whole grid.
    cells = ((s, m, b) for b in budgets for s, m in layouts)
    for i, (stream, scale, budget) in enumerate(cells):
        start = i % len(arms)
        yield _Job(stream, scale, budget, arms[start:] + arms[:start])


def _plan(mode, skip_audit):
    if mode == "full":
        layouts = [(s, m) for m in SCALES for s in MAIN_STREAM_IDS]
        controls = list(zip(ZERO_DEMAND_IDS, (0, 16), strict=True))
        cells = list(_balanced(layouts, BUDGETS, ALL_K_ARMS))
        zero = list(_balanced(controls, BUDGETS, ALL_K_ARMS))
        audit = list(_balanced([(s, 64) for s in MAIN_STREAM_IDS], (4, None), AUDIT_ARMS))
        builds = layouts + controls
    else:
        builds = [("C2_dense_diamond_demand", 16)]
        cells = list(_balanced(builds, (4, None), ALL_K_ARMS))
        zero = list(_balanced([(ZERO_DEMAND_IDS[0], 0)], (4,), ALL_K_ARMS))
        audit = [] if skip_audit else list(_balanced(builds, (4,), AUDIT_ARMS))
    exact = [_Job(*j.layout, j.budget) for j in cells if j.scale_m == 16 and j.budget is not None]
    return dict(cells=cells, zero=zero, audit=audit, lake=[_Job(*pair) for pair in builds], exact=exact)


def _restore_manifest(row):
    return PublishedManifest(row["epoch"], row["b"],
                             tuple(CertifiedArtifact(**a) for a in row["artifacts"]),
                             tuple(ClientRoute(**r) for r in row["routes"]))


def _restore_frozen_stream(raw, saved):
    """Recover just the serialized terms on the regenerated, registered schedule."""
    def restore(decls, records):
        return {n: replace(d, stored=records[n]["stored"]) if d else None
                for n, d in decls.items()}

    edits = tuple(replace(e, changes=restore(e.changes, record["changes"]))
                  for e, record in zip(raw.edits, saved["edits"], strict=True))
    frozen = replace(raw, base_decls=restore(raw.base_decls, saved["base_decls"]), edits=edits)
    if digest(asdict(frozen)) != digest(saved):
        raise ValueError("Frozen checkpoint differs from registered declarations or schedule")
    return frozen


def _prepare(layout, directory, run_id):
    """Phase 0a. Only cold preparations are eligible for parallel execution."""
    assert_zero_live_dispatch()
    stream = build_stream(*layout)
    path = directory / f"{stream.stream_id}_{stream.scale_m}.json"
    if path.exists():
        saved = _read(path)
        if saved["run_id"] != run_id or saved["input_digest"] != digest(asdict(stream)):
            raise ValueError(f"Stale oracle checkpoint {path}")
        data = saved["cold"]
        cold = ColdPreparation(
            _restore_frozen_stream(stream, data["stream"]),
            {n: CertifiedArtifact(**a) for n, a in data["base_artifacts"].items()},
            tuple(map(_restore_manifest, data["oracle_refs"])), data["base_verify_sec"])
    else:
        cold = prepare_cold_oracle(stream)
        assert_zero_live_dispatch()
        _persist(path, _sealed(dict(run_id=run_id, input_digest=digest(asdict(stream)),
                                    cold=asdict(cold))))
    assert_zero_live_dispatch()
    return layout, cold


def _prepare_extraction(cold, directory, run_id):
    """Phase 0b. Preserve the same measured charge for resumed cells."""
    assert_zero_live_dispatch()
    stream = cold.stream
    path = directory / f"{stream.stream_id}_{stream.scale_m}.extraction.json"
    identity = digest(asdict(stream))
    if path.exists():
        data = _read(path)
        if data["run_id"] != run_id or data["frozen_digest"] != identity:
            raise ValueError(f"Stale extraction checkpoint {path}")
        meta = tuple({n: DependencyMetadata(**r) for n, r in epoch.items()}
                     for epoch in data["metadata"])
        elapsed, cpu, rss = (tuple(data[k]) for k in ("elapsed", "cpu", "rss"))
    else:
        meta, elapsed, cpu, rss = measure_extraction(stream)
        metadata = [{n: asdict(row) for n, row in epoch.items()} for epoch in meta]
        _persist(path, _sealed(dict(run_id=run_id, frozen_digest=identity, metadata=metadata,
                                    elapsed=elapsed, cpu=cpu, rss=rss)))
    return StreamOracleBundle(stream, meta, cold.base_artifacts, cold.oracle_refs, elapsed,
                              cold.base_verify_sec, cpu, rss)


@contextmanager
def _exclusive(directory):
    fd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _completed(path, jobs, run_id):
    completed = {}
    if path.exists():
        for line in path.read_bytes().splitlines():
            sealed = json.loads(line)
            row = sealed["record"]
            key = tuple(row["key"])
            if (sealed["sha256"] != digest(row) or row["run_id"] != run_id or row["phase"] != path.stem
                    or key in completed or key not in jobs):
                raise ValueError(f"Invalid or stale cell checkpoint {path}")
            if jobs[key].arms and tuple(r["arm"] for r in row["results"]) != jobs[key].arms:
                raise ValueError(f"Incomplete or reordered arm results in {path}")
            completed[key] = row["results"]
    return completed


def _measure(phase, job, bundle, path, run_id):
    assert_zero_live_dispatch()
    if phase == "lake":
        stream = bundle.stream
        layouts = [stream.lake_modules_for_epoch(i) for i in range(len(stream.edits) + 1)]
        result = run_lake_b_service("MOne" + stream.stream_id[:2], layouts)
        rows = [dict(stream_id=stream.stream_id, population=stream.population,
                     scale_m=stream.scale_m, **result)]
    elif phase == "exact":
        rows = [solve_exact_small_dag(bundle, job.budget)]
    else:
        if phase == "audit":
            # Independently remeasure once for this isolated permutation.
            meta, elapsed, cpu, rss = measure_extraction(bundle.stream)
            if meta != bundle.epoch_meta:
                raise RuntimeError("Metadata drift during isolated timing audit")
            bundle = replace(bundle, extract_sec_by_epoch=elapsed,
                             extract_cpu_by_epoch=cpu, extract_rss_by_epoch=rss)
        rows = [asdict(run_cell_arm(bundle, arm, job.budget)) for arm in job.arms]
    assert_zero_live_dispatch()
    # Normalize JSON's string keys (including wall horizons) before hashing.
    rows = json.loads(json.dumps(rows, allow_nan=False))
    key = (*job.layout, job.budget)
    line = _sealed(dict(run_id=run_id, phase=phase, key=key, results=rows)) + b"\n"
    # Commit before acknowledging the job to the parent. Atomic replacement
    # and directory fsync keep the previous prefix intact across a torn write.
    with _exclusive(path.parent):
        previous = path.read_bytes() if path.exists() else b""
        _persist(path, previous + line, root=True)
    return key, rows


def _execute(plan, checkpoint, run_id, workers, oracle_workers):
    batches, done, missing = {}, {}, set()
    for phase, jobs in plan.items():
        if not jobs:
            continue
        batch = {(*j.layout, j.budget): j for j in jobs}
        batches[phase] = batch
        done[phase] = _completed(checkpoint / f"{phase}.jsonl", batch, run_id)
        missing.update(job.layout for key, job in batch.items() if key not in done[phase])

    # Join every cold replay before starting the first timed cell. The serial
    # audit has its own process and never overlaps the throughput or Lake pools.
    cold = {}
    if missing:
        with ProcessPoolExecutor(max_workers=min(oracle_workers, len(missing))) as pool:
            futures = [pool.submit(_prepare, p, checkpoint / "oracle_bundles", run_id)
                       for p in sorted(missing)]
            for future in as_completed(futures):
                layout, prepared = future.result()
                cold[layout] = prepared
    # Leaving the executor above joins every oracle process. Run extraction
    # serially in this process before creating any comparator or Lake workers.
    bundles = {layout: _prepare_extraction(cold[layout], checkpoint / "oracle_bundles", run_id)
               for layout in sorted(missing)}
    results = dict(audit=None)
    for phase, batch in batches.items():
        remaining = [job for key, job in batch.items() if key not in done[phase]]
        if remaining:
            count = 1 if phase == "audit" else min(workers, len(remaining))
            with ProcessPoolExecutor(max_workers=count) as pool:
                futures = [pool.submit(_measure, phase, job, bundles[job.layout],
                                       checkpoint / f"{phase}.jsonl", run_id) for job in remaining]
                for future in as_completed(futures):
                    key, rows = future.result()
                    done[phase][key] = rows
        # Completion order never determines stream means, inference or output.
        results[phase] = [row for key in batch for row in done[phase][key]]
    return dict(cell_results=results["cells"], zero_demand_results=results["zero"],
                single_thread_audit=results["audit"], lake_results=results["lake"],
                exact_results=results["exact"])


def _json(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n").encode()


def run_m1_benchmark(*, mode="smoke", workers=8, oracle_workers=12, checkpoint_dir=None,
                     output_dir=DEFAULT_OUTPUT_DIR, skip_single_thread_audit=False) -> dict:
    """Execute or resume the selected plan, then publish its evidence manifest last."""
    assert_zero_live_dispatch()
    os.environ.setdefault("M14_ALLOW_LIVE_LLM", "0")
    if mode not in {"smoke", "full"} or (mode == "full" and skip_single_thread_audit):
        raise ValueError("Only smoke mode may skip the single-thread audit")
    if min(workers, oracle_workers) < 1:
        raise ValueError("Worker counts must be positive")
    output = Path(output_dir).resolve()
    checkpoint = (Path(checkpoint_dir).resolve() if checkpoint_dir is not None else
                  output.parent / f".{output.name}_checkpoints" / mode)
    for path in (output, checkpoint, checkpoint / "oracle_bundles"):
        if path.resolve().is_relative_to(kernel.LEAN_ENV.resolve()):
            raise ValueError("The pinned Lean environment is read-only")
        _mkdir(path)
    plan = _plan(mode, skip_single_thread_audit)
    settings = dict(mode=mode, workers=workers, oracle_workers=oracle_workers, extraction_workers=1,
                    single_thread_audit_workers=1 if plan["audit"] else None)
    # A separate directory lock serializes resuming the same campaign. Cell
    # writers take only the short checkpoint lock above.
    with _exclusive(checkpoint / "oracle_bundles"):
        initial = _preflight()
        run_id = digest([initial, settings])
        try:
            tables = _execute(plan, checkpoint, run_id, workers, oracle_workers)
            summary = summarize_m1_campaign(**tables)
            report = render_m1_markdown_report(summary)
        finally:
            if _preflight() != initial:
                raise RuntimeError("M1 inputs or pins changed during execution")
        metrics = output / "m1_cell_metrics.json"
        markdown = output / "m1_summary_report.md"
        _persist(metrics, _json(dict(**settings, **tables, summary=summary)), root=True)
        _persist(markdown, report.encode(), root=True)
        initial["sha256"].update({p.name: _sha(p) for p in (metrics, markdown)})
        manifest = dict(schema_version="m14_m1_evidence_v1_2", **settings, **initial,
                        run_id=run_id, M14_ALLOW_LIVE_LLM=os.environ["M14_ALLOW_LIVE_LLM"],
                        experimental_dispatches=dispatch_snapshot()["experimental_dispatches"],
                        g1=summary["g1"], primary_verdicts=summary["primary_verdicts"],
                        m2b_live_release_status=summary["m2b_live_release_status"])
        _persist(output / "evidence_manifest.json", _json(manifest), root=True)
        return manifest
