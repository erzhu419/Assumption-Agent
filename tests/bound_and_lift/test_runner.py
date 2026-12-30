"""Exercise the CLI, including real spawned workers and all four rival solvers."""

import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, fields
from itertools import product
from pathlib import Path

import pytest

from bound_and_lift import runner
from bound_and_lift.core import ARM_NAMES, BudgetLedger, CutLogEntry, ResourceCutRow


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


def test_timing_all_arenas(tmp_path):
    cases = {
        "1a": (3, "W/kg", 180, []),
        "1b": (2, "kg", 600, ["--continuous-union"]),
        "2": (3, "MHz", 180, []),
        "3": (2, "USD/h", 2400, ["--stock-controls-fixed", "--zero-existing-charge"]),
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
        for name in ("eval_no_proof", "eval_with_proof"):
            times = info[name]
            assert set(times) == {"mean_sec", "p50_sec", "p95_sec", "max_sec"}
            assert all(math.isfinite(t) and t >= 0 for t in times.values())
            assert times["p50_sec"] <= times["p95_sec"] <= times["max_sec"]
        assert info["projected_evals_at_deadline"] == int(
            deadline / info["eval_with_proof"]["mean_sec"])
        assert 0 <= info["n_failures"] + info["n_unknowns"] + info["n_verified_witnesses"] <= n
        assert info["n_verified_rows"] >= 0
        if arena == "3":
            assert info["n_verified_rows"] > 0 and info["options"]["backend"] == "native"
        rival = info["domain_rival_probe"]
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


def test_spawn_resume_and_summarize(tmp_path):
    arms = ["B1_null_only", "B2_flat_joint", "M_full"]
    args = ["run", "--arena", "1a", "--split", "dev", "--n-instances", "1", "--seeds", "0",
            "--arms", ",".join(arms), "--cpu-deadline", "0.25", "--workers", "2",
            "--out-dir", tmp_path]
    progress = tmp_path / "progress.json"
    env = dict(os.environ, SCHEDULEURM_PROGRESS_FILE=str(progress), OPENBLAS_NUM_THREADS="4")
    result = _cli(*args, env=env)
    assert result.returncode == 0, result.stderr
    assert _read(progress) == {"current": 3, "total": 3, "unit": "run"}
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
            "oracle_audit", "initial_upper_bound",
        }
        assert data["arena"] == "1a" and data["split"] == "dev" and data["units"] == "W/kg"
        assert data["instance_index"] == data["seed"] == 0 and data["arm"] in arms
        assert data["oracle_audit"] is None and math.isfinite(data["returned_value"])
        ledger = data["ledger"]
        assert set(ledger) == {f.name for f in fields(BudgetLedger)} | {"total_cpu_sec"}
        assert 0 < ledger["total_cpu_sec"] <= ledger["cpu_deadline_sec"] == 0.25
        for key, cls in (("cuts", CutLogEntry), ("resource_rows", ResourceCutRow)):
            assert all(set(item) == {f.name for f in fields(cls)} for item in data[key])

    mtimes = {f: f.stat().st_mtime_ns for f in files}
    resumed = _cli(*args, "--resume", env=env)
    assert resumed.returncode == 0, resumed.stderr
    assert {f: f.stat().st_mtime_ns for f in files} == mtimes
    report, md = _summary(tmp_path, "1a")
    assert report["matrix"]["complete"] and set(report["arms"]) == set(arms)
    assert report["bootstrap"]["n_instances"] == 1
    assert report["bootstrap"]["n_boot"] == 10_000 and report["bootstrap"]["seed"] == 0
    assert set(report["contrasts"]) == {f"M_full vs {a}" for a in arms[:2]}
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
        assert runner.main(["run", "--arena", "2", "--split", "eval", "--n-instances", "2",
                            "--seeds", "7,3", "--arms", ",".join(arms), "--cpu-deadline", "0.02",
                            "--workers", "1", "--out-dir", str(root), "--num-shards", "2",
                            "--shard-index", str(index)]) == 0
        results = [_read(p) for p in (root / "runs").glob("*.json")]
        assert all(row["instance_id"] == f"opamp-eval-0-{row['instance_index']}" for row in results)
        tasks = {(row["instance_index"], row["seed"], row["arm"]) for row in results}
        assert tasks == set(expected[index::2])
        shards.append(tasks)
        report, md = _summary(root, "2")
        assert not report["matrix"]["complete"] and "Incomplete" in md
        assert len(report["matrix"]["missing"]) == len(expected) // 2
    assert shards[0].isdisjoint(shards[1]) and shards[0] | shards[1] == set(expected)


def test_unbalanced_seed_means_and_paired_inference(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    values = {"M_full": 10, "M_no_res_fb": 5, "A1_bound_only": 2, "A2_cert_routing": 1,
              "B2_flat_joint": 0, "P_feasible_first": 4}
    for i, seed, arm in product(range(2), range(2), values):
        if (i, seed, arm) == (1, 1, "M_full"):
            continue
        ok = (i, seed, arm) != (1, 1, "B2_flat_joint")
        value = (4 + 4 * seed) if arm == "M_full" and i == 0 else values[arm]
        ledger = BudgetLedger(1.0, n_failures=4 if arm == "M_full" else 2)
        row = {
            "arena": "1a", "units": "W/kg", "model_version": "fixture", "options": {},
            "split": "eval", "instance_id": str(i), "instance_index": i, "arm": arm, "seed": seed,
            "returned_value": value if ok else -4, "best_verified_value": value if ok else None,
            "initial_upper_bound": 20, "feasible": ok, "first_feasible_cpu_sec": .1 if ok else None,
            "ledger": {**asdict(ledger), "total_cpu_sec": 0.0}, "oracle_audit": None,
        }
        (runs / f"{i}__s{seed}__{arm}.json").write_text(json.dumps(row))
    report, md = _summary(tmp_path, "1a")
    assert report["matrix"]["missing"] == [
        {"instance_index": 1, "instance_id": "1", "arm": "M_full", "seed": 1}]
    m, b = report["arms"]["M_full"], report["arms"]["B2_flat_joint"]
    assert m["mean_returned"] == 8 and m["std_returned"] == 2
    assert m["mean_norm_u"] == .4 and b["mean_norm_u"] == -.25
    assert b["feas_rate"] == b["verified_rate"] == .75
    assert b["mean_first_feas_cpu"] == .1
    assert report["contrasts"]["M_full vs B2_flat_joint"]["mean_diff"] == 8
    assert report["bootstrap"]["n_matched_seeds"] == 3
    assert report["I"]["interaction"] == 5 and report["I_route"]["interaction"] == 1
    assert report["c_fail_dagger"] == 2 and "c_fail†" in md


def test_resume_retries_invalid_results_and_records_failures(tmp_path, monkeypatch):
    args = ["run", "--arena", "1a", "--split", "dev", "--n-instances", "1", "--seeds", "0",
            "--arms", "all", "--cpu-deadline", "0", "--workers", "1", "--out-dir", str(tmp_path)]
    assert runner.main(args) == 0
    paths = {_read(p)["arm"]: p for p in (tmp_path / "runs").glob("*.json")}
    assert set(paths) == set(ARM_NAMES)
    paths["M_full"].write_text("{")
    for arm, delta in (("B1_null_only", 1e-8), ("B2_flat_joint", 1e-10)):
        row = _read(paths[arm])
        row["ledger"]["cpu_deadline_sec"] += delta
        paths[arm].write_text(json.dumps(row))
    seen = []
    real_run = runner._run_one

    def run(task):
        seen.append(task.arm)
        if task.arm == "B1_null_only":
            raise RuntimeError("deliberate task failure")
        real_run(task)

    monkeypatch.setattr(runner, "_run_one", run)
    assert runner.main([*args, "--resume"]) != 0
    assert seen == ["B1_null_only", "M_full"]
    assert _read(paths["M_full"])["arm"] == "M_full"
    error = _read(tmp_path / "errors.jsonl")
    assert error["arm"] == "B1_null_only" and "deliberate task failure" in error["traceback"]
    monkeypatch.setattr(runner, "_run_one", real_run)
    assert runner.main([*args, "--resume"]) == 0
    report, md = _summary(tmp_path, "1a")
    assert "No run found a feasible design" in md
    assert all(row["mean_norm_u"] == -1 for row in report["arms"].values())


def test_spawn_write_failure_preserves_other_task_and_strict_cut_json(tmp_path):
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
    assert any(c["upper_bound"] == "-Infinity" for c in success["cuts"])
    assert success["ledger"]["n_resource_rows"] == len(success["resource_rows"]) > 0
