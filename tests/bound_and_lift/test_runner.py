"""Exercise the CLI, including real spawned workers and all four rival solvers."""

import hashlib
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, fields, replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bound_and_lift import runner
from bound_and_lift.core import (
    ARM_NAMES, BoxSpec, BudgetLedger, Candidate, CertStatus, CutLogEntry, EvalResult, ResourceCutRow,
)


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch):
    # Never publish test progress to an enclosing scheduler job.
    monkeypatch.delenv("SCHEDULEURM_PROGRESS_FILE", raising=False)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        monkeypatch.setenv(key, "1")


def _cli(*args, **kwargs):
    return subprocess.run(
        [sys.executable, "-W", "error", "-m", "bound_and_lift.runner", *map(str, args)],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, **kwargs,
    )


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=pytest.fail)


def _fingerprint(row):
    keys = ("schema_version", "arena", "model_version", "split", "instance_id", "instance_parameters",
            "seed", "arm", "cpu_deadline_sec", "options")
    encoded = json.dumps({k: row[k] for k in keys}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _record_sha256(row):
    payload = {k: v for k, v in row.items() if k != "record_sha256"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _write_with_digest(path, row):
    # Exercise the config and schema checks even when the record checksum matches.
    runner._write_json(path, {**row, "record_sha256": _record_sha256(row)})


def _write_with_fingerprint(path, row):
    _write_with_digest(path, {**row, "config_fingerprint": _fingerprint(row)})


def test_timing_all_arenas(tmp_path):
    cases = {
        "1a": (30, "W/kg", 180, []),
        "1b": (2, "kg", 600, ["--continuous-union"]),
        "2": (3, "MHz", 180, []),
        "3": (2, "USD/h", 2400, ["--stock-controls-fixed", "--zero-existing-charge", "--cold-start"]),
    }

    def probe(arena):
        n, units, deadline, flags = cases[arena]
        out = tmp_path / f"{arena}.json"
        result = _cli("timing", "--arena", arena, "--n-evals", n, "--seed", 0,
                      "--out", out, *flags)
        assert result.returncode == 0, result.stderr
        info = _read(out)
        assert info["arena"] == arena and info["units"] == units and info["model_version"]
        assert info["n_evals"] == n and "-dev-" in info["instance_id"]
        assert all(info["options"][flag[2:].replace("-", "_")] for flag in flags)
        assert math.isfinite(info["init_sec"]) and info["init_sec"] >= 0
        assert math.isfinite(info["prewarm_sec"]) and info["prewarm_sec"] >= 0
        for name in ("eval_no_proof", "eval_with_proof"):
            times = info[name]
            assert set(times) == {"mean_sec", "p50_sec", "p95_sec", "max_sec"}
            assert all(math.isfinite(t) and t >= 0 for t in times.values())
            assert times["p50_sec"] <= times["p95_sec"] <= times["max_sec"]
        assert info["projected_evals_at_deadline"] == int(
            deadline / info["eval_with_proof"]["mean_sec"])
        assert 0 <= info["n_failures"] + info["n_unknowns"] + info["n_verified_witnesses"] <= n
        assert info["n_verified_rows"] >= 0
        timing = info["certify_witness_timing"]
        assert set(timing) == {"n_attempted", "n_verified", "mean_sec", "p50_sec",
                               "p95_sec", "max_sec"}
        if arena == "1a":
            assert timing["n_attempted"] == n - info["n_failures"] - info["n_unknowns"]
            assert 0 < timing["n_verified"] == info["n_verified_witnesses"] <= timing["n_attempted"]
            assert 0 < timing["p50_sec"] <= timing["p95_sec"] <= timing["max_sec"]
            certification_cpu = timing["mean_sec"] * timing["n_attempted"]
            assert 0 < certification_cpu < info["eval_with_proof"]["mean_sec"] * n
        else:
            assert all(value == 0 for value in timing.values())
        if arena == "3":
            assert info["n_verified_rows"] > 0 and info["options"]["backend"] == "native"
        rival = info["domain_rival_probe"]
        assert 0 <= rival["prewarm_sec"] < math.inf
        assert rival["deadline"] == 5 and isinstance(rival["feasible"], bool)
        assert rival["n_evals"] > 0 and math.isfinite(rival["returned_value"])

    # Independent processes keep the four real 5 CPU-second probes concurrent.
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(probe, cases))


def _summary(root, arena):
    out, md = root / "summary.json", root / "summary.md"
    assert runner.main(["summarize", "--arena", arena, "--in-dir", str(root),
                        "--out-json", str(out), "--out-md", str(md)]) == 0
    return _read(out), md.read_text(encoding="utf-8")


@pytest.mark.parametrize("with_oracle", [False, True])
@pytest.mark.parametrize("with_support_oracle", [False, True])
def test_prewarm_replay_and_cut_coverage(tmp_path, monkeypatch, with_oracle, with_support_oracle):
    clock = 0.0
    warmed = []

    class GridFixture:
        model_version, units, no_solution_floor = "fixture", "USD/h", -10.0

        def __init__(self, instance, *, backend, stock_controls_fixed, zero_existing_charge,
                     cold_start):
            nonlocal clock
            clock += .5
            self.backend = backend
            self.cold_start = cold_start
            self.seen = set()

        def prewarm(self):
            nonlocal clock
            clock += 2.0  # Longer than the entire arm budget.
            warmed.append(self.backend)

        def get_boxes(self):
            return [
                BoxSpec("live", "a", 10., CertStatus.VERIFIED, ((), ("lift",), ("blocked",)),
                        scope_fingerprint="live-scope"),
                BoxSpec("shadow", "b", 6., CertStatus.VERIFIED, ((),)),
                BoxSpec("empty", "c", -math.inf, CertStatus.VERIFIED, ((),)),
            ]

        def compute_box_bound(self, box, rows, rng):
            return box.initial_upper_bound, box.upper_bound_status

        def support_bound(self, box, support, rows):
            if support == ("blocked",):
                return -math.inf, CertStatus.VERIFIED

        def warm_start_candidate(self):
            if not self.cold_start:
                return Candidate("live", (), (0.,) * 7, {})

        def sample_candidate(self, box, support, rng, ranking_hint):
            if box.box_id == "live" and support not in self.seen:
                self.seen.add(support)
                return Candidate("live", support, (1.,) * 7, {"lift": 2.} if support else {})

        def evaluate(self, candidate, extract_cert):
            if candidate.x[0] == 0.:
                return EvalResult("warm", 0., 0., 0., True, False, CertStatus.NUMERICAL)
            if candidate.is_null:
                return EvalResult("proof", 5., 5., 0., True, True, CertStatus.VERIFIED)
            return EvalResult("winner", 7., 7., 0., True, True, CertStatus.NUMERICAL)

        if with_oracle:
            def oracle_best_for_box(self, box):
                assert box.box_id == "empty"
                return -math.inf

        if with_support_oracle:
            def oracle_best_for_support(self, box, support):
                assert (box.box_id, support) == ("live", ("blocked",))
                return 9.  # The deliberately faulty -inf bound removed an improving design.

    def generate(split, n, seed):
        return [SimpleNamespace(instance_id="grid-dev-0-0")]

    monkeypatch.setattr(runner, "_adapter", lambda arena: (GridFixture, generate))
    monkeypatch.setattr(runner.time, "process_time", lambda: clock)
    args = ["run", "--arena", "3", "--split", "dev", "--n-instances", "1",
            "--arms", "M_full,A1_bound_only", "--cpu-deadline", "1", "--out-dir", str(tmp_path)]
    assert runner.main(args) == 0
    assert warmed == ["native", "native"]
    paths = list((tmp_path / "runs").glob("*.json"))
    original = {p: _read(p)["config_fingerprint"] for p in paths}
    assert runner.main([*args, "--resume", "--backend", "andes"]) == 0
    assert warmed == ["native", "native", "andes", "andes"]
    for path in paths:
        row = _read(path)
        assert row["options"]["backend"] == "andes"
        assert original[path] != row["config_fingerprint"] == _fingerprint(row)
        assert row["init_sec"] == .5 and row["prewarm_sec"] == 2
        assert row["ledger"]["total_cpu_sec"] == 0
        assert {"init_sec", "prewarm_sec"}.isdisjoint(row["ledger"])
        assert row["returned_status"] == "NUMERICAL" and row["returned_value"] == 7
        assert row["returned_candidate"] == {
            "box_id": "live", "support": ["lift"], "x": [1.] * 7, "z": {"lift": 2.}}
        assert row["best_verified_witness_id"] == "proof" and row["best_verified_value"] == 5
        assert row["best_verified_candidate"] == {
            "box_id": "live", "support": [], "x": [1.] * 7, "z": {}}
        assert row["ledger"]["n_cuts"] == row["ledger"]["n_shadow_cuts"] == 1
        assert row["ledger"]["n_support_cuts"] == 1
        assert row["warm_start_evaluated"] is True and row["warm_start_feasible"] is False
        if row["arm"] == "M_full":
            assert row["proofs_skipped_by_gate"] == 0
        else:
            assert "proofs_skipped_by_gate" not in row
        assert row["record_sha256"] == _record_sha256(row)
        assert row["cuts"][0]["upper_bound"] == row["cuts"][0]["incumbent_value"] == "-Infinity"
        assert type(row["oracle_audited_cuts"]) is type(row["unaudited_cuts"]) is int
        assert row["oracle_audited_cuts"] == int(with_oracle)
        assert row["unaudited_cuts"] == int(not with_oracle)
        cut, = row["support_cuts"]
        assert set(cut) == {f.name for f in fields(CutLogEntry)}
        assert cut["box_id"] == "live" and cut["support"] == ["blocked"]
        assert cut["scope_fingerprint"] == "live-scope"
        assert cut["upper_bound"] == "-Infinity" and cut["notes"] == "Certified infeasible."
        assert cut["incumbent_value"] == 5 and cut["incumbent_witness_id"] == "proof"
        assert cut["proof_method"] == "box relaxation" and cut["proof_refs"] == []
        assert cut["shadow_only"] is False and cut["timestamp_cpu_sec"] == 0
        assert row["oracle_audited_support_cuts"] == row["n_oracle_audited_support_cuts"] == int(
            with_support_oracle)
        assert row["unaudited_support_cuts"] == row["n_unaudited_support_cuts"] == int(
            not with_support_oracle)
        assert row["ledger"]["n_false_cut_flags"] == int(with_support_oracle)
        if with_support_oracle:
            audit = row["oracle_audit"]
            assert audit["n_support_checked"] == 1 and audit["n_unaudited_support_cuts"] == 0
            assert audit["false_support_cuts"] == audit["invalid_support_bounds"] == [cut["cut_id"]]
        elif with_oracle:
            assert row["oracle_audit"]["n_unaudited_support_cuts"] == 1
    assert runner.main([*args, "--resume", "--backend", "andes"]) == 0
    assert len(warmed) == 4
    report, md = _summary(tmp_path, "3")
    assert "Unaudited cuts" in md and "Support cuts" in md
    assert "Oracle-audited support cuts | Unaudited support cuts" in md
    assert report["arms"]["M_full"]["proofs_skipped_by_gate"] == 0
    assert "proofs_skipped_by_gate" not in report["arms"]["A1_bound_only"]
    for arm in report["arms"].values():
        assert arm["mean_support_cuts"] == 1
        assert arm["warm_start_evaluated"] == 1 and arm["warm_start_feasible"] == 0
        assert arm["oracle_audited_cuts"] == int(with_oracle)
        assert arm["unaudited_cuts"] == int(not with_oracle)
        assert arm["oracle_audited_support_cuts"] == int(with_support_oracle)
        assert arm["false_cut_flags"] == int(with_support_oracle)
        assert arm["unaudited_support_cuts"] == int(not with_support_oracle)
    first, second = paths
    cut_missing_status, missing_score = _read(first), _read(second)
    cut_missing_status["cuts"][0]["status"] = None
    missing_score["best_numerical_value"] = None
    _write_with_digest(second, missing_score)
    with pytest.raises(ValueError):
        runner._read_runs(tmp_path, "3")
    _write_with_digest(first, cut_missing_status)
    assert runner.main([*args, "--resume", "--backend", "andes"]) == 0
    assert len(warmed) == 6

    missing_cut, bad_count = _read(first), _read(second)
    missing_cut["support_cuts"].clear()
    bad_count["unaudited_support_cuts"] += 1
    _write_with_digest(second, bad_count)
    with pytest.raises(ValueError, match="unaudited_support_cuts"):
        runner._read_runs(tmp_path, "3")
    _write_with_digest(first, missing_cut)
    assert runner.main([*args, "--resume", "--backend", "andes"]) == 0
    assert len(warmed) == 8


def test_grid_cold_start_isolates_resume(tmp_path, monkeypatch):
    from bound_and_lift.arenas.arena3_grid import GridArena

    starts = []
    monkeypatch.setattr(GridArena, "prewarm", lambda self: starts.append(self.cold_start))
    args = ["run", "--arena", "3", "--split", "dev", "--n-instances", "1",
            "--arms", "M_full", "--cpu-deadline", "0", "--out-dir", str(tmp_path), "--resume"]
    assert runner.main(args) == 0
    path, = (tmp_path / "runs").glob("*.json")
    warm = _read(path)
    assert warm["options"]["cold_start"] is False
    assert runner.main([*args, "--cold-start"]) == 0
    cold = _read(path)
    assert cold["options"]["cold_start"] is True
    assert warm["config_fingerprint"] != cold["config_fingerprint"] == _fingerprint(cold)
    assert runner.main([*args, "--cold-start"]) == 0
    assert starts == [False, True]
    assert runner.main(args) == 0
    assert starts == [False, True, False]
    assert _read(path)["config_fingerprint"] == warm["config_fingerprint"] == _fingerprint(warm)


@pytest.fixture
def grid_runs(tmp_path):
    assert runner.main(["run", "--arena", "3", "--split", "dev", "--n-instances", "1",
                        "--arms", "M_full,B1_null_only", "--cpu-deadline", "0",
                        "--out-dir", str(tmp_path)]) == 0
    first, second = sorted((tmp_path / "runs").glob("*.json"))
    return first, second


def test_summary_rejects_tampered_record_and_stale_fingerprint(tmp_path, grid_runs):
    path, _ = grid_runs
    row = _read(path)
    runner._write_json(path, {**row, "returned_value": 99999})
    with pytest.raises(ValueError, match="record_sha256"):
        runner._read_runs(tmp_path, "3")
    runner._write_json(path, {k: v for k, v in row.items() if k != "record_sha256"})
    with pytest.raises(ValueError, match="record_sha256"):
        runner._read_runs(tmp_path, "3")
    _write_with_digest(path, {**row, "config_fingerprint": "0" * 64})
    with pytest.raises(ValueError, match="config_fingerprint"):
        runner._read_runs(tmp_path, "3")


def test_summary_accepts_legacy_schemas_and_rejects_mixtures(tmp_path, grid_runs):
    for path in grid_runs:
        row = _read(path)
        assert row["schema_version"] == 7
        row["schema_version"] = 6
        for field in ("visited_supports", "pre_ff_support_cpu", "initial_class_order",
                      "pre_dispatch_avoidable"):
            row.pop(field, None)
        _write_with_fingerprint(path, row)
        if path == grid_runs[0]:
            with pytest.raises(ValueError, match="mixed schema_version 6 and 7"):
                runner._read_runs(tmp_path, "3")
    report, _ = _summary(tmp_path, "3")
    assert report["schema_version"] == 6 and report["matrix"]["complete"]
    assert report["factorial_2x2x2_value"] is report["factorial_2x2x2_feas"] is None
    assert report["rank_overlap_diagnostics"]["rho_trap"] is None
    for path in grid_runs:
        row = _read(path)
        assert row["schema_version"] == 6
        row["schema_version"] = 5
        for field in ("support_cuts", "oracle_audited_support_cuts", "unaudited_support_cuts",
                      "n_oracle_audited_support_cuts", "n_unaudited_support_cuts"):
            del row[field]
        _write_with_fingerprint(path, row)
        if path == grid_runs[0]:
            with pytest.raises(ValueError, match="mixed schema_version 5 and 6"):
                runner._read_runs(tmp_path, "3")
    report, _ = _summary(tmp_path, "3")
    assert report["schema_version"] == 5 and report["matrix"]["complete"]
    path, _ = grid_runs
    _write_with_digest(path, {**_read(path), "returned_value": 99999})
    with pytest.raises(ValueError):
        runner._read_runs(tmp_path, "3")


@pytest.mark.parametrize("field", ["returned_value", "support_cuts", "n_oracle_audited_support_cuts",
                                   "n_unaudited_support_cuts", "returned_candidate", "ledger"])
def test_summary_rejects_rehashed_invalid_results(tmp_path, grid_runs, field):
    path, _ = grid_runs
    row = _read(path)
    assert row["schema_version"] == 7 and row["feasible"] is False
    if field == "returned_value":
        row[field] = 99999
    elif field == "ledger":
        row[field]["n_evals"] += 1
    else:
        del row[field]
    _write_with_digest(path, row)
    with pytest.raises(ValueError):
        runner._read_runs(tmp_path, "3")


def _run_cut_fixture(tmp_path, monkeypatch, *, empty_boxes=()):
    from bound_and_lift.core.types import DelegateEvent

    boxes = [BoxSpec("live", "a", 10., CertStatus.VERIFIED, ((), ("lift",), ("other",)))]
    boxes.extend(BoxSpec(key, key, -math.inf, CertStatus.VERIFIED, ((),)) for key in empty_boxes)
    # Only the first support is required by a row, so duplicating it still covers the row.
    row = ResourceCutRow("proof", "live", 0., {}, 1., CertStatus.VERIFIED, "fixture", 0.,
                         excluded_supports=((),))
    event = DelegateEvent(resource_rows=(row,), excluded_supports={"live": (("lift",),)})
    arena = SimpleNamespace(
        model_version="fixture", units="MHz", no_solution_floor=0., get_boxes=lambda: boxes,
        compute_box_bound=lambda box, rows, rng: (box.initial_upper_bound, box.upper_bound_status),
        run_static_rival=lambda *args: [event],
    )
    instance = SimpleNamespace(instance_id="fixture")
    monkeypatch.setattr(runner, "_adapter", lambda key: (lambda instance: arena, lambda *args: [instance]))
    task = runner._Task("2", "dev", instance, instance.instance_id, 0, 0, "D_static", 1., {},
                        {"n_instances": 1, "arms": ["D_static"], "seeds": [0]},
                        tmp_path / "runs" / "fixture.json")
    runner._run_one(task)
    record = _read(task.path)
    assert record["schema_version"] == 7 and runner._resumable(task)
    runner._read_runs(tmp_path, task.arena)
    return task, record


@pytest.mark.parametrize("log, field", [
    ("support_cuts", None), ("support_cuts", "support"), ("support_cuts", "cut_id"),
    ("cuts", "box_id"), ("cuts", "cut_id"),
])
def test_rejects_rehashed_duplicate_cuts(tmp_path, monkeypatch, log, field):
    task, record = _run_cut_fixture(tmp_path, monkeypatch, empty_boxes=("empty1", "empty2"))
    first, second = record[log]
    if field is None:
        record[log][1] = first
    else:
        second[field] = first[field]
    _write_with_digest(task.path, record)
    assert not runner._resumable(task)
    with pytest.raises(ValueError, match="incomplete or inconsistent run result"):
        runner._read_runs(tmp_path, task.arena)


@pytest.mark.parametrize("mutation", ["missing_support_cuts", "cuts_before_first_feasible"])
def test_rejects_rehashed_inconsistent_cut_counts(tmp_path, monkeypatch, mutation):
    task, record = _run_cut_fixture(tmp_path, monkeypatch)
    assert record["ledger"]["n_cuts"] == 0
    if mutation == "missing_support_cuts":
        row, = record["resource_rows"]
        assert row["status"] == "VERIFIED" and row["excluded_supports"] == [[]]
        record["support_cuts"].clear()
        # Keep all totals consistent so only the uncovered exclusion reveals the deletion.
        record["ledger"]["n_support_cuts"] = 0
        record["unaudited_support_cuts"] = record["n_unaudited_support_cuts"] = 0
    else:
        record["ledger"]["n_cuts_before_first_feasible"] = 99999
    _write_with_digest(task.path, record)
    assert not runner._resumable(task)
    with pytest.raises(ValueError, match="incomplete or inconsistent run result"):
        runner._read_runs(tmp_path, task.arena)


def test_summary_checks_instance_parameters_against_the_draw(tmp_path, grid_runs):
    # Both arms still agree with each other and have matching config and record hashes.
    for path in grid_runs:
        row = _read(path)
        row["instance_parameters"]["load_scale"] += .01
        _write_with_fingerprint(path, row)
    with pytest.raises(ValueError, match="instance_parameters"):
        runner._read_runs(tmp_path, "3")


@pytest.mark.parametrize("field", ["instance_parameters", "options", "cpu_deadline_sec", "ledger",
                                   "model_version", "split", "units", "no_solution_floor"])
def test_summary_rejects_inconsistent_runs(tmp_path, grid_runs, field):
    _, path = grid_runs
    row = _read(path)
    if field == "instance_parameters":
        row[field]["load_scale"] += .01
    elif field == "options":
        row[field]["cold_start"] = True
    elif field == "cpu_deadline_sec":
        row[field] = row["ledger"][field] = 1e-10
    elif field == "ledger":
        row[field]["cpu_deadline_sec"] = 1.
    elif field == "no_solution_floor":
        row[field] -= 1.
    else:
        row[field] = "other"
    _write_with_fingerprint(path, row)
    with pytest.raises(ValueError, match=field):
        runner._read_runs(tmp_path, "3")


def test_spawn_resume_and_summarize(tmp_path):
    arms = ["B1_null_only", "B2_flat_joint", "M_full", "D_static"]
    args = ["run", "--arena", "1a", "--split", "dev", "--n-instances", "1", "--seeds", "0",
            "--arms", ",".join(arms), "--cpu-deadline", "0.25", "--workers", "2",
            "--out-dir", tmp_path]
    progress = tmp_path / "progress.json"
    env = dict(os.environ, SCHEDULEURM_PROGRESS_FILE=str(progress), OPENBLAS_NUM_THREADS="4")
    result = _cli(*args, env=env)
    assert result.returncode == 0, result.stderr
    assert _read(progress) == {"current": len(arms), "total": len(arms), "unit": "run"}
    assert "SCHEDULEURM_PROGRESS " + progress.read_text().strip() in result.stdout
    files = list((tmp_path / "runs").glob("*.json"))
    assert {p.name for p in files} == {f"rijke-dev-0-0__s0__{a}.json" for a in arms}
    assert not list(tmp_path.rglob("*.tmp"))
    for path in files:
        data = _read(path)
        assert set(data) >= {
            "arena", "model_version", "units", "split", "instance_id", "instance_index", "seed",
            "arm", "options", "returned_value", "best_verified_value", "best_verified_witness_id",
            "best_numerical_value", "feasible", "first_feasible_cpu_sec", "no_solution_floor",
            "ledger", "pruned_box_ids", "counterfactual_pruned_box_ids", "cuts", "resource_rows",
            "oracle_audit", "initial_upper_bound", "schema_version", "config_fingerprint",
            "prewarm_sec", "returned_candidate", "returned_status", "best_verified_candidate",
            "oracle_audited_cuts", "unaudited_cuts",
        }
        assert data["schema_version"] == runner.SCHEMA_VERSION == 7
        assert data["config_fingerprint"] == _fingerprint(data)
        assert data["record_sha256"] == _record_sha256(data)
        assert data["prewarm_sec"] >= 0
        assert data["arena"] == "1a" and data["split"] == "dev" and data["units"] == "W/kg"
        assert data["instance_index"] == data["seed"] == 0 and data["arm"] in arms
        assert data["oracle_audit"] is None and math.isfinite(data["returned_value"])
        ledger = data["ledger"]
        assert data["oracle_audited_cuts"] == 0 and data["unaudited_cuts"] == ledger["n_cuts"]
        assert data["cpu_deadline_sec"] == ledger["cpu_deadline_sec"]
        assert set(ledger) == {f.name for f in fields(BudgetLedger)} | {"total_cpu_sec"}
        assert 0 < ledger["total_cpu_sec"] <= ledger["cpu_deadline_sec"] == 0.25
        assert data["oracle_audited_support_cuts"] == 0
        assert data["unaudited_support_cuts"] == ledger["n_support_cuts"]
        for key, cls in (("cuts", CutLogEntry), ("support_cuts", CutLogEntry),
                         ("resource_rows", ResourceCutRow)):
            assert all(set(item) == {f.name for f in fields(cls)} for item in data[key])

    mtimes = {f: f.stat().st_mtime_ns for f in files}
    resumed = _cli(*args, "--resume", env=env)
    assert resumed.returncode == 0, resumed.stderr
    assert {f: f.stat().st_mtime_ns for f in files} == mtimes
    report, md = _summary(tmp_path, "1a")
    assert report["matrix"]["complete"] and set(report["arms"]) == set(arms)
    assert report["bootstrap"]["n_instances"] == 1
    assert report["bootstrap"]["n_boot"] == 10_000 and report["bootstrap"]["seed"] == 0
    assert set(report["contrasts"]) == {f"M_full vs {a}" for a in arms if a != "M_full"}
    assert "n/a (degenerate/n<2)" in md
    for stats in report["contrasts"].values():
        assert stats["inferential_valid"] is False and stats["ci"] is stats["p_max_t"] is None
        assert stats["inference_note"] == "n/a (degenerate/n<2)"
    assert "W/kg" in md and "| Arm |" in md and all(k in md for k in report["contrasts"])
    for arm in arms:
        row = report["arms"][arm]
        assert row["n_instances"] == row["n_runs"] == 1 and row["std_returned"] == 0
        assert -1 <= row["mean_norm_u"] <= 1
        assert {"mean_returned", "feas_rate", "verified_rate", "mean_first_feas_cpu",
                "mean_cuts", "mean_cuts_before_first_feas", "mean_shadow_cuts", "mean_res_rows",
                "false_cut_flags", "mean_failures", "mean_unknowns", "relaxation_sec",
                "eval_base_sec", "eval_lift_sec", "cert_sec", "proof_sec", "opt_overhead_sec",
                "total_cpu_sec", "overrun_cpu_sec"} <= row.keys()


def test_shards_cover_ordered_product(tmp_path):
    arms = ["B1_null_only", "M_full", "A1_bound_only"]
    expected = list(product(range(2), [7, 3], arms))
    shards = []
    for index in (0, 1):
        root = tmp_path / str(index)
        assert runner.main(["run", "--arena", "2", "--split", "dev", "--n-instances", "2",
                            "--seeds", "7,3", "--arms", ",".join(arms), "--cpu-deadline", "0.02",
                            "--workers", "1", "--backend", "andes", "--out-dir", str(root),
                            "--num-shards", "2", "--shard-index", str(index)]) == 0
        results = [_read(p) for p in (root / "runs").glob("*.json")]
        assert all(row["options"] == {} for row in results)
        assert all(row["instance_id"] == f"opamp-dev-0-{row['instance_index']}" for row in results)
        tasks = {(row["instance_index"], row["seed"], row["arm"]) for row in results}
        assert tasks == set(expected[index::2])
        shards.append(tasks)
        report, md = _summary(root, "2")
        assert not report["matrix"]["complete"] and "Incomplete" in md
        assert len(report["matrix"]["missing"]) == len(expected) // 2
    assert shards[0].isdisjoint(shards[1]) and shards[0] | shards[1] == set(expected)


def test_opamp_dev_seed_namespace():
    from bound_and_lift.arenas.arena2_opamp import generate_instance

    rng = np.random.default_rng([0, *b"arena2_opamp", *b"dev"])
    assert runner._opamp_instances("dev", 2, 0) == [generate_instance(rng) for _ in range(2)]


@pytest.mark.parametrize("arena", runner.DEADLINES)
def test_phase1_draws_are_salted_and_replayable(arena):
    draws = []
    for split in ("dev", "eval", "phase1_dev", "phase1_eval"):
        instance, = runner._instances(arena, split, 1)
        assert runner._instances(arena, split, 2)[0] == instance
        draws.append({k: v for k, v in vars(instance).items() if k != "instance_id"})
        if split.startswith("phase1"):
            assert runner._split_salt(split) == f"{split}_v1"
            assert f"{split}_v1" in runner._instance_id(instance, split, 0)
    assert len({runner._canonical_sha256(draw) for draw in draws}) == len(draws)


def test_rank_overlap_and_independent_masks_are_box_scoped(tmp_path, monkeypatch):
    from bound_and_lift.core.types import RefinementResult, ViolationCert

    clock = 0.

    class MaskedArena:
        model_version, units, no_solution_floor = "two-box", "MHz", 0.

        def __init__(self, instance):
            self.mask_started = False

        def get_boxes(self):
            return [BoxSpec(b, b, 10., CertStatus.VERIFIED, ((), ("lift",))) for b in ("a", "b")]

        def refine(self, box, support, *args, **kwargs):
            nonlocal clock
            assert not self.mask_started
            clock += .125
            c = Candidate(box.box_id, support, (0.,), {})
            ev = EvalResult("fail", 0., 0., 0., True, False, CertStatus.NUMERICAL)
            return RefinementResult(c, ev, exhausted=True)

        def extract_violation_cert(self, candidate, ev, cache):
            return ViolationCert("test", candidate.box_id, candidate.support, (), {}, None,
                                 (), (), CertStatus.NUMERICAL, 0.)

        def prove_resource_rows(self, candidate, cert):
            if candidate.box_id == "a" and candidate.is_null:
                return [ResourceCutRow("row", "a", 0., {}, 1., CertStatus.VERIFIED, "test", 0.,
                                       excluded_supports=(("lift",),))]
            return []

        def static_cut_mask(self, box):
            nonlocal clock
            self.mask_started = True
            clock += 10.  # Independent accounting after search, longer than the budget.
            if box.box_id == "b":
                yield ("lift",)

    instance = SimpleNamespace(instance_id="masked")
    monkeypatch.setattr(runner, "_adapter", lambda _: (MaskedArena, lambda *args: [instance]))
    monkeypatch.setattr(runner.time, "process_time", lambda: clock)
    arms = ("A0_scheduler_only", "A2_cert_routing", "A2_routing_cuts")
    assert runner.main(["run", "--arena", "2", "--split", "phase1_dev", "--n-instances", "1",
                        "--arms", ",".join(arms), "--cpu-deadline", "1", "--seeds", "0,1",
                        "--out-dir", str(tmp_path)]) == 0
    report, md = _summary(tmp_path, "2")
    rank = report["rank_overlap_diagnostics"]
    assert rank["n_instances"] == 1 and rank["n_matched_seeds"] == 2
    assert rank["rho_trap"] == .25 and "rho_trap" in md
    assert "Avoidable CPU before feasible" in md
    for arm in arms:
        count = 3 if arm == "A2_routing_cuts" else 4
        assert report["arms"][arm]["total_cpu_sec"] == .125 * count
        mask = rank["pre_dispatch_avoidable"][arm]
        assert mask["avoidable_visits"] == mask["avoidable_visits_before_ff"] == 1
        assert mask["avoidable_visit_fraction"] == mask["avoidable_visit_fraction_before_ff"] == 1 / count
        assert mask["avoidable_cpu_before_ff"] == .125

    path = tmp_path / "runs" / "masked__s0__A2_cert_routing.json"
    original = _read(path)
    assert sorted(original["initial_class_order"]) == ["a", "b"]
    visits, cpu = original["visited_supports"], original["pre_ff_support_cpu"]
    assert len(visits) == 4 and cpu == [pair + [.125] for pair in visits]
    for changes in ({"visited_supports": visits + visits[:1]},
                    {"pre_ff_support_cpu": [["a", [], 2.]]},
                    {"pre_ff_support_cpu": [["a", [], True]]},
                    {"pre_dispatch_avoidable": {**original["pre_dispatch_avoidable"],
                                                "avoidable_cpu_before_ff": 1.}}):
        _write_with_digest(path, {**original, **changes})
        with pytest.raises(ValueError, match="incomplete or inconsistent run result"):
            runner._read_runs(tmp_path, "2")


def test_unbalanced_seed_means_and_paired_inference(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    values = {"M_full": 10, "M_no_res_fb": 5, "A1_bound_only": 2, "A2_cert_routing": 1,
              "B2_flat_joint": 0, "P_feasible_first": 4, "D_static": 3}
    for i, seed, arm in product(range(2), range(2), values):
        if (i, seed, arm) == (1, 1, "M_full"):
            continue
        ok = (i, seed, arm) != (1, 1, "B2_flat_joint")
        value = (4 + 4 * seed) if arm == "M_full" and i == 0 else values[arm]
        if arm == "M_no_res_fb":
            # Offset the B2 failure so both instances have the same routing interaction.
            value = 4 + 2 * i
        # Early schema 5 runs only recorded the support count in the ledger.
        ledger = BudgetLedger(1.0, n_failures=4 if arm == "M_full" else 2, n_support_cuts=1)
        row = {
            "schema_version": 5, "instance_parameters": {"instance_id": str(i)},
            "cpu_deadline_sec": ledger.cpu_deadline_sec,
            "arena": "1a", "units": "W/kg", "model_version": "fixture", "options": {},
            "split": "dev", "instance_id": str(i), "instance_index": i, "arm": arm, "seed": seed,
            "returned_value": value if ok else -4, "best_verified_value": value if ok else None,
            "initial_upper_bound": 20, "feasible": ok, "first_feasible_cpu_sec": .1 if ok else None,
            "ledger": {**asdict(ledger), "total_cpu_sec": 0.0}, "oracle_audit": None,
        }
        _write_with_fingerprint(runs / f"{i}__s{seed}__{arm}.json", row)
    report, md = _summary(tmp_path, "1a")
    assert report["matrix"]["missing"] == [
        {"instance_index": 1, "instance_id": "1", "arm": "M_full", "seed": 1}]
    m, b = report["arms"]["M_full"], report["arms"]["B2_flat_joint"]
    assert m["unaudited_support_cuts"] == 3 and b["unaudited_support_cuts"] == 4
    assert m["oracle_audited_support_cuts"] == b["oracle_audited_support_cuts"] == 0
    assert m["mean_returned"] == 8 and m["std_returned"] == 2
    assert m["mean_norm_u"] == pytest.approx(8 / 1200) and b["mean_norm_u"] == -.25
    assert b["feas_rate"] == b["verified_rate"] == .75
    assert b["mean_first_feas_cpu"] == .1
    assert report["contrasts"]["M_full vs B2_flat_joint"]["mean_diff"] == 8
    assert report["arms"]["D_static"]["mean_returned"] == 3
    assert report["contrasts"]["M_full vs D_static"]["mean_diff"] == 5
    assert "| `M_full vs D_static` | 5 |" in md
    assert report["bootstrap"]["n_matched_seeds"] == 3
    assert report["I"]["interaction"] == 5 and report["I_route"]["interaction"] == 1
    assert report["I"]["inferential_valid"] and report["I"]["ci"] is not None
    assert report["I_route"]["n_instances"] == 2
    assert report["I_route"]["inferential_valid"] is False
    assert report["I_route"]["inference_note"] == "n/a (degenerate/n<2)"
    assert "95% CI n/a (degenerate/n<2)" in md
    assert report["c_fail_dagger"] == 2 and "c_fail†" in md


@pytest.mark.parametrize("arena, floor, ceiling", [
    ("1a", 0., 1200.), ("1b", -320., -100.), ("2", 0., 350.), ("3", -20000., -1000.),
])
def test_fixed_normalization_independent_of_competitors(tmp_path, arena, floor, ceiling):
    runs = tmp_path / "runs"
    runs.mkdir()
    middle = (floor + ceiling) / 2
    row = {
        "schema_version": 5, "instance_parameters": {}, "cpu_deadline_sec": 1.,
        "arena": arena, "units": "fixture", "model_version": "fixture", "options": {},
        "split": "dev", "instance_id": "test", "instance_index": 0, "arm": "M_full", "seed": 0,
        "returned_value": middle, "best_verified_value": None, "feasible": True,
        "initial_upper_bound": ceiling, "first_feasible_cpu_sec": .1, "oracle_audit": None,
        "ledger": {**asdict(BudgetLedger(1.)), "total_cpu_sec": 0.},
    }
    _write_with_fingerprint(runs / "m.json", row)
    before, _ = _summary(tmp_path, arena)
    assert before["normalization"] == {"floor": floor, "ceiling": ceiling, "infeasible": -1.}
    assert before["arms"]["M_full"]["mean_norm_u"] == .5
    assert before["arms"]["M_full"]["mean_returned"] == middle
    row.update(arm="B1_null_only", returned_value=floor - 1, initial_upper_bound=ceiling + 1000)
    _write_with_fingerprint(runs / "b.json", row)
    after, md = _summary(tmp_path, arena)
    assert after["arms"]["M_full"] == before["arms"]["M_full"]
    assert after["arms"]["B1_null_only"]["mean_norm_u"] == 0
    contrast = after["contrasts"]["M_full vs B1_null_only"]
    assert contrast["mean_diff"] == middle - floor + 1 and contrast["p_sign_one_sided"] == .5
    assert contrast["p_max_t"] is None and "n/a (degenerate/n<2)" in md
    if arena == "1b":
        row["returned_value"] = -(1.35 * 217.69 + 6.)
        _write_with_fingerprint(runs / "b.json", row)
        heavy, _ = _summary(tmp_path, arena)
        assert 0 < heavy["arms"]["B1_null_only"]["mean_norm_u"] < .5


def _run_opamp_design(tmp_path, monkeypatch, instance, candidate):
    from bound_and_lift.arenas.arena2_opamp import Arena2Adapter

    def one_design(self, deadline_sec, rng):
        yield candidate, self.evaluate(candidate, False)

    monkeypatch.setattr(Arena2Adapter, "run_feasible_first", one_design)
    arm = "P_feasible_first"
    task = runner._Task("2", "dev", instance, "opamp-dev-0-0", 0, 0, arm, 1., {},
                        {"n_instances": 1, "arms": [arm], "seeds": [0]}, tmp_path / "run.json")
    runner._run_one(task)
    original = _read(task.path)
    assert original["feasible"] and runner._resumable(task)
    return task, original


def _single_stage_run(tmp_path, monkeypatch):
    from bound_and_lift.arenas.arena2_opamp import make_candidate

    instance, = runner._opamp_instances("dev", 1, runner.INSTANCE_SEED)
    return _run_opamp_design(tmp_path, monkeypatch, instance, make_candidate((150.0,)))


def _three_stage_run(tmp_path, monkeypatch):
    from bound_and_lift.arenas.arena2_opamp import Arena2Instance, make_candidate

    candidate = make_candidate((5, 30, 150), edges=((1, 3, 1.6, 0), (2, 3, .8, 0)))
    task, record = _run_opamp_design(tmp_path, monkeypatch, Arena2Instance(), candidate)
    assert round(record["returned_value"], 6) == 7.474455
    return task, record


@pytest.mark.parametrize("field", ["returned_candidate", "best_verified_candidate"])
def test_resume_rejects_changed_opamp_coordinates(tmp_path, monkeypatch, field):
    from bound_and_lift.arenas.arena2_opamp import Arena2Adapter, make_candidate

    task, record = _single_stage_run(tmp_path, monkeypatch)
    assert record[field]["x"] == [150.0]
    record[field]["x"] = [0]
    assert not Arena2Adapter(task.instance).evaluate(make_candidate((0,)), False).feasible
    runner._write_json(task.path, record)
    assert not runner._resumable(task)


@pytest.mark.parametrize("run_design", [_single_stage_run, _three_stage_run])
def test_resume_rejects_inflated_opamp_scores(tmp_path, monkeypatch, run_design):
    from bound_and_lift.arenas.arena2_opamp import Arena2Adapter

    task, record = run_design(tmp_path, monkeypatch)
    record["returned_value"] += 100.0
    record["best_verified_value"] += 100.0
    box_id = record["returned_candidate"]["box_id"]
    box = next(b for b in Arena2Adapter(task.instance).get_boxes() if b.box_id == box_id)
    assert record["returned_value"] == record["best_verified_value"] < box.initial_upper_bound
    runner._write_json(task.path, record)
    assert not runner._resumable(task)


def test_resume_checks_instance_parameters_scores_and_coordinates(tmp_path, monkeypatch):
    task, original = _three_stage_run(tmp_path, monkeypatch)
    assert original["instance_parameters"] == {
        "load_scale": 1., "gain_floor_db": 55., "load_corners_pf": [1., 2., 5.]}
    assert original["config_fingerprint"] == _fingerprint(original)
    changed = replace(task.instance, load_scale=math.nextafter(1., 2.))
    assert not runner._resumable(replace(task, instance=changed))
    runner._write_json(task.path, {k: v for k, v in original.items() if k != "record_sha256"})
    assert not runner._resumable(task)

    for update in ({"returned_value": 1e10}, {"returned_value": original["returned_value"] + .1},
                   {"returned_value": 1e10, "best_verified_value": 1e10},
                   {"feasible": False}, {"returned_status": "NUMERICAL"}):
        _write_with_digest(task.path, {**original, **update})
        assert not runner._resumable(task)
    for field in ("returned_candidate", "best_verified_candidate"):
        for update in ({"x": []}, {"x": [5, 30]}, {"x": [5, 30, True]}, {"z": {}},
                       {"support": ["unlisted"]}, {"box_id": "missing"}):
            candidate = {**original[field], **update}
            _write_with_digest(task.path, {**original, field: candidate})
            assert not runner._resumable(task)


def test_resume_rejects_changed_continuous_union(tmp_path):
    args = ["run", "--arena", "1b", "--split", "dev", "--n-instances", "1",
            "--arms", "M_full", "--cpu-deadline", "0", "--out-dir", str(tmp_path)]
    assert runner.main(args) == 0
    path, = (tmp_path / "runs").glob("*.json")
    stock = _read(path)
    assert stock["options"] == {"continuous_union": False}
    assert runner.main([*args, "--resume", "--continuous-union"]) == 0
    union = _read(path)
    assert union["options"] == {"continuous_union": True}
    assert stock["config_fingerprint"] != union["config_fingerprint"] == _fingerprint(union)


def test_archived_wing_arms_and_legacy_summary(tmp_path):
    args = ["run", "--arena", "1b", "--split", "dev", "--n-instances", "1",
            "--cpu-deadline", "0", "--out-dir", str(tmp_path)]
    assert runner.main(args) == 0
    legacy = [a for a in ARM_NAMES if a not in ("D_static", "D_static_routed")]
    assert runner._arms("phase1", "1b") == [a for a in runner._arms("phase1") if a in legacy]
    paths = list((tmp_path / "runs").glob("*.json"))
    assert {_read(p)["arm"] for p in paths} == set(legacy)
    assert runner.main([*args, "--arms", "all", "--resume"]) == 0
    for path in paths:
        row = _read(path)
        assert row["design"]["arms"] == legacy
        assert row["options"] == {"continuous_union": False}
        # Archived schema 4 ledgers predate support cuts and proof gating.
        row["schema_version"] = 4
        del row["ledger"]["n_support_cuts"]
        for field in ("support_cuts", "oracle_audited_support_cuts", "unaudited_support_cuts",
                      "n_oracle_audited_support_cuts", "n_unaudited_support_cuts"):
            del row[field]
        row.pop("proofs_skipped_by_gate", None)
        _write_with_fingerprint(path, row)
        if path == paths[0]:
            with pytest.raises(ValueError, match="mixed schema"):
                runner._read_runs(tmp_path, "1b")
    report, md = _summary(tmp_path, "1b")
    assert report["schema_version"] == 4
    assert report["matrix"]["complete"] and list(report["arms"]) == legacy
    assert report["matrix"]["n_runs"] == len(legacy)
    assert all(arm["mean_support_cuts"] == 0 for arm in report["arms"].values())
    assert all(arm["oracle_audited_support_cuts"] == arm["unaudited_support_cuts"] == 0
               for arm in report["arms"].values())
    assert "M_full vs D_domain_rival" in md and "D_static" not in md


def test_resume_retries_invalid_results_and_records_failures(tmp_path, monkeypatch):
    args = ["run", "--arena", "1a", "--split", "dev", "--n-instances", "1", "--seeds", "0",
            "--arms", "all", "--cpu-deadline", "0", "--workers", "1", "--out-dir", str(tmp_path)]
    assert runner.main(args) == 0
    paths = {_read(p)["arm"]: p for p in (tmp_path / "runs").glob("*.json")}
    assert len(ARM_NAMES) == 16 and {"D_static", "D_static_routed"} <= set(ARM_NAMES)
    assert set(paths) == set(ARM_NAMES)
    paths["M_full"].write_text("{")
    rows = {arm: _read(path) for arm, path in paths.items() if arm != "M_full"}
    rows["B1_null_only"]["config_fingerprint"] = "0" * 64
    rows["B2_flat_joint"]["ledger"]["cpu_deadline_sec"] += 1e-10
    del rows["B3_blacklist"]["returned_candidate"]
    del rows["A1_bound_only"]["ledger"]["proof_sec"]
    rows["A2_cert_routing"]["model_version"] = "obsolete"
    rows["A2_cert_routing"]["config_fingerprint"] = _fingerprint(rows["A2_cert_routing"])
    rows["M_no_res_fb"]["options"] = {"stale": True}  # Leave the requested fingerprint in place.
    rows["M_frozen_inc"]["unaudited_cuts"] = False
    rows["P_feasible_first"]["cuts"] = [{}]
    rows["A0_scheduler_only"]["visited_supports"] = [["box", [False]]]
    rows["A0_cuts_only"]["pre_ff_support_cpu"] = [["box", [], -1]]
    rows["A1_bound_cuts"]["initial_class_order"] = [False]
    rows["A2_routing_cuts"]["visited_supports"] = "invalid"
    rows["D_static_routed"]["pre_dispatch_avoidable"] = {"avoidable_visits": True}
    for arm, row in rows.items():
        _write_with_digest(paths[arm], row)
    seen = []
    real_run = runner._run_one

    def run(task):
        seen.append(task.arm)
        if task.arm == "B1_null_only":
            raise RuntimeError("deliberate task failure")
        real_run(task)

    monkeypatch.setattr(runner, "_run_one", run)
    assert runner.main([*args, "--resume"]) != 0
    assert seen == [arm for arm in ARM_NAMES if arm not in ("D_domain_rival", "D_static")]
    assert _read(paths["M_full"])["arm"] == "M_full"
    error = _read(tmp_path / "errors.jsonl")
    assert error["arm"] == "B1_null_only" and "deliberate task failure" in error["traceback"]
    monkeypatch.setattr(runner, "_run_one", real_run)
    assert runner.main([*args, "--resume"]) == 0
    report, md = _summary(tmp_path, "1a")
    assert list(report["arms"]) == list(ARM_NAMES)
    assert "M_full vs D_static" in report["contrasts"] and "M_full vs D_static" in md
    for contrast in ("A2_cert_routing vs D_static_routed", "D_static_routed vs D_static",
                     "M_full vs D_static_routed"):
        assert contrast in report["contrasts"] and contrast in md
    assert "No run found a feasible design" in md
    for name in ("I", "I_route"):
        assert report[name]["inferential_valid"] is False
        assert report[name]["inference_note"] == "n/a (degenerate/n<2)"
        assert report[name]["ci"] is report[name]["p_max_t"] is None
    assert "95% CI n/a (degenerate/n<2)" in md
    assert all(row["mean_norm_u"] == -1 for row in report["arms"].values())


def test_spawn_write_failure_preserves_other_task(tmp_path):
    # Block just one atomic rename in a real worker.
    blocked = tmp_path / "runs" / "opamp-dev-0-0__s0__B1_null_only.json"
    blocked.mkdir(parents=True)
    result = _cli("run", "--arena", "2", "--split", "dev", "--n-instances", "1",
                  "--seeds", "0", "--arms", "B1_null_only,M_full", "--cpu-deadline", "0.15",
                  "--workers", "2", "--out-dir", tmp_path, "--resume")
    assert result.returncode != 0 and blocked.name in result.stderr
    error = _read(tmp_path / "errors.jsonl")
    assert error["arm"] == "B1_null_only" and "os.replace" in error["traceback"]
    assert not list(tmp_path.rglob("*.tmp"))
    success = _read(blocked.with_name("opamp-dev-0-0__s0__M_full.json"))
    assert success["ledger"]["n_resource_rows"] == len(success["resource_rows"]) > 0
