"""Offline Wave 2 integration tests. Timing values are observations, never thresholds."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import get_ident

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hegel_machine.cognition import m14_lean_kernel as kernel
from hegel_machine.cognition import m14_m1_comparators as arms
from hegel_machine.cognition import m14_m1_runner as runner
from hegel_machine.cognition import m14_m1_stats as stats
from hegel_machine.cognition.m14_m1_streams import MAIN_STREAM_IDS, ZERO_DEMAND_IDS, build_stream

G, FLAT, LAZY = "G_11_formal", "Flat-CAS", "Lazy_demand_only"
BLIND = ("M3_full_wipe", "F_01_inc_decl_fifo")
SOUND = arms.SOUND_K_ARMS + arms.ABLATION_K_ARMS
FINITE = (2, 4, 8, 16)
IDS = {s[:2]: s for s in MAIN_STREAM_IDS + ZERO_DEMAND_IDS}


def _bundle(short):
    spec = build_stream(IDS[short])
    if short in {"H1", "I1", "I4", "H4"}:
        with ProcessPoolExecutor(max_workers=3) as cold:
            return arms.build_stream_oracle_bundle(spec, oracle_executor=cold)
    return arms.build_stream_oracle_bundle(spec)


def _metadata_only(short):
    stream = build_stream(IDS[short])
    metadata, elapsed, cpu, rss = arms.measure_extraction(stream)
    return arms.StreamOracleBundle(stream, metadata, {}, (), elapsed, 0., cpu, rss)


def _checks(short):
    if short in {"H1", "I4"}:
        return {None: (G, FLAT, LAZY)}
    if short == "C3":
        return {b: arms.ALL_K_ARMS for b in (4, None)}
    if short == "C4":
        return {16: (G, FLAT, LAZY, "M3_full_wipe", "G_11_conservative_reuse", "G_11_no_cas_history")}
    if short.startswith("Z"):
        return {4: (G, FLAT, LAZY, *BLIND)}
    budgets = {b: arms.SOUND_K_ARMS for b in FINITE}
    if short == "C2":
        budgets[4] = (*arms.SOUND_K_ARMS, "G_11_no_quarantine")
    return budgets


@pytest.fixture(scope="module")
def real_grid():
    # Concurrency is for independent correctness tests only. The benchmark
    # itself always runs a cell's permutations serially in a single worker.
    runner.assert_zero_live_dispatch()
    kernel.host_preflight()
    bundles, rows = {}, {}
    with ProcessPoolExecutor(max_workers=min(14, os.cpu_count() or 1)) as pool:
        jobs = {pool.submit(_bundle, short): short
                for short in ("H4", "I1", "H1", "I4", "C3", "C2", "C4", "Z1", "Z2")}
        # The other streams need only their three metadata snapshots to
        # test edit-scoped fallback. They never supply verification results.
        metadata = {s: pool.submit(_metadata_only, s) for s in IDS if s not in jobs.values()}

        def submit_cells():
            for job in as_completed(jobs):
                short = jobs[job]
                bundle = bundles[short] = job.result()
                for b, names in _checks(short).items():
                    for arm in names:
                        rows[short, b, arm] = pool.submit(arms.run_cell_arm, bundle, arm, b)
            bundles.update({s: f.result() for s, f in metadata.items()})
            return bundles, rows

        with ThreadPoolExecutor(max_workers=1) as coordinator:
            yield coordinator.submit(submit_cells)
    runner.assert_zero_live_dispatch()


def _cell(real_grid, short, budget, arm):
    row = real_grid.result()[1][short, budget, arm].result()
    if arm in SOUND:
        assert row.finite_oracle_pass and row.unsafe_publication_count == 0, row.oracle_fault_messages
        assert row.unlimited_oracle_pass is (True if budget is None else None)
        assert row.unlimited_missing_by_epoch == ({1: 0, 2: 0} if budget is None else {})
        assert not row.oracle_fault_messages
    assert row.total_ops == row.demand_ops + row.completeness_drain_ops
    assert row.failed_ops == len(row.verification_failures)
    assert row.blocked_or_skipped_jobs == row.blocked_jobs + row.unstarted_jobs + row.quarantined_jobs
    assert row.stage_timings["journal_sec"] == row.stage_timings["in_memory_publish_sec"] > 0
    for metric in ("lean_cpu_sec", "lean_peak_rss_kb"):
        assert (row.stage_timings[metric] > 0) == (row.total_ops > 0)
    assert row.total_ops + row.cas_cache_hits + 2 == len(row.op_trace)
    assert all(a[0] <= b[0] and a[2] <= b[2] and a[3] <= b[3]
               for a, b in zip(row.op_trace, row.op_trace[1:]))
    assert row.op_trace[-1][2] <= row.stage_timings["total_e2e_sec"]
    assert row.stage_timings["extract_sec"] == sum(real_grid.result()[0][short].extract_sec_by_epoch[1:])
    if row.delivered_value:
        for fraction, hit in row.matched_utility_checkpoints.items():
            crossing = next(p for p in row.op_trace
                            if p[3] >= fraction * row.normalized_utility_u_tilde - 1e-12)
            assert hit == dict(ops=crossing[0], e2e_sec=crossing[2])
    if budget is not None:
        assert row.total_ops <= 2 * budget and not row.completeness_drain_ops
    return row


def test_cli_smoke(tmp_path, request):
    out, checkpoint = tmp_path / "evidence", tmp_path / "checkpoints"
    command = [sys.executable, "-W", "error", str(ROOT / "scripts/m14_run_m1_benchmark.py"),
               "--mode", "smoke", "--output-dir", str(out), "--checkpoint-dir", str(checkpoint)]
    subprocess.run(command, cwd=ROOT, check=True)
    manifest = json.loads((out / "evidence_manifest.json").read_bytes())
    assert manifest["schema_version"] == "m14_m1_evidence_v1_2"
    assert manifest["experimental_dispatches"] == 0
    assert manifest["M14_ALLOW_LIVE_LLM"] == os.environ.get("M14_ALLOW_LIVE_LLM", "0") == "0"
    assert len(manifest["frozen_cognition_modules_sha256"]) == 18
    assert manifest["frozen_66_assets_verified"] and manifest["g0_20_deliverables_verified"]
    assert manifest["extraction_workers"] == 1
    assert manifest["m2b_live_release_status"] == "HOLD_INCOMPLETE_OR_FAILED_OFFLINE_CHECKS"
    assert not manifest["g1"]["k_pass"]
    assert manifest["g1"]["negative_control_exposed_faults"] > 0
    assert manifest["g1"]["sound_k_unsafe_publications"] == 0
    metrics = json.loads((out / "m1_cell_metrics.json").read_bytes())
    assert len(metrics["cell_results"]) == 22 and len(metrics["zero_demand_results"]) == 11
    assert metrics["lake_results"][0]["ok"]
    assert manifest["single_thread_audit_workers"] == 1
    assert len(metrics["single_thread_audit"]) == 5
    assert all(r["finite_oracle_pass"] for r in metrics["single_thread_audit"])
    # Start the independent parallel correctness grid only after the smoke
    # campaign has finished all its timed phases, including the serial audit.
    real_grid = request.getfixturevalue("real_grid")
    # Check deserialization on the resume path where some cells remain.
    layout = (IDS["C2"], 16)
    key, cached = runner._prepare(layout, checkpoint / "oracle_bundles", manifest["run_id"])
    assert key == layout and cached.base_artifacts == real_grid.result()[0]["C2"].base_artifacts
    assert cached.stream == real_grid.result()[0]["C2"].stream
    restored = runner._prepare_extraction(cached, checkpoint / "oracle_bundles", manifest["run_id"])
    assert restored.epoch_meta == real_grid.result()[0]["C2"].epoch_meta
    assert all(r["stage_timings"]["extract_sec"] == sum(restored.extract_sec_by_epoch[1:])
               for r in metrics["cell_results"])
    assert metrics["exact_results"][0]["optimal_value"] == 41
    for name in ("m1_cell_metrics.json", "m1_summary_report.md", "M14_M1_PREREGISTRATION.md",
                 "M14_M1_BENCHMARK_INVENTORY.json"):
        base = ROOT / "docs/architecture" if name.startswith("M14") else out
        assert sha256((base / name).read_bytes()).hexdigest() == manifest["sha256"][name]
    report = (out / "m1_summary_report.md").read_text()
    assert all(t in report for t in ("Partial evidence", "Lake_cold", "Exact_small_DAG_ref", "TIE"))
    ledger = checkpoint / "cells.jsonl"
    before = ledger.read_bytes()
    assert len(before.splitlines()) == 2
    # All cells already committed. A second invocation must publish the
    # same evidence without another Lean campaign or duplicate rows.
    subprocess.run(command, cwd=ROOT, check=True)
    assert ledger.read_bytes() == before
    assert json.loads((out / "evidence_manifest.json").read_bytes()) == manifest


@pytest.mark.parametrize("budget", [4, None])
@pytest.mark.parametrize("arm", arms.ALL_K_ARMS)
def test_boundary_publications(real_grid, budget, arm):
    row = _cell(real_grid, "C3", budget, arm)
    if arm == "M0_unchecked_stale":
        assert not row.finite_oracle_pass and row.unsafe_publication_count > 0
        assert any("PublicationFault" in m and ("Stale body" in m or "Invalid cached" in m)
                   for m in row.oracle_fault_messages)
    if arm == "G_11_no_quarantine":
        assert row.total_ops >= _cell(real_grid, "C3", budget, G).total_ops
    if budget is None and arm in (G, LAZY):
        assert row.completeness_drain_ops > 0
    if budget is None and arm in SOUND:
        assert (2, "c3_default", "source_mismatch") in row.verification_failures
        assert row.blocked_jobs == 5 and row.unstarted_jobs == 0
        assert row.quarantined_jobs == int(arm != "G_11_no_quarantine")


def test_frozen_c3_oracle_exact_and_negative_control(real_grid):
    bundle = real_grid.result()[0]["C3"]
    original = bundle.stream.base_decls["c3_default"]
    assert original.stored.startswith("m14-expr-v1:def_data:") and '"c3_inst_1"' in original.stored
    assert bundle.stream.decls_for_epoch(2)["c3_default"] is original
    assert bundle.epoch_meta[2]["c3_default"].body_digest != bundle.base_artifacts["c3_default"].body_digest
    rejected = {"c3_default", *(q.target_decl for i, q in enumerate(bundle.stream.queries) if i % 3 == 1)}
    valid = {a.decl_name for a in bundle.oracle_refs[2].artifacts}
    assert bundle.stream.decls_for_epoch(2).keys() - valid == rejected
    for budget in FINITE:
        exact = arms.solve_exact_small_dag(bundle, budget)
        assert exact["initial_e1_pending_count"] == 23 and not exact["in_strict_v20_subset"]
        assert set(exact["schedule"]["E2"]) <= valid
    stale = arms._Cell(bundle, "M0_unchecked_stale", None)
    row = stale.run()
    assert not row.unlimited_oracle_pass and row.unsafe_publication_count > 0
    assert stale.active["c3_default"] == bundle.base_artifacts["c3_default"]


@pytest.mark.parametrize("arm", [G, FLAT, LAZY])
def test_h1_unlimited_drain_after_each_edit(real_grid, arm):
    bundle = real_grid.result()[0]["H1"]
    row = _cell(real_grid, "H1", None, arm)
    assert bundle.stream.scale_m == 16 and row.unlimited_missing_by_epoch == {1: 0, 2: 0}
    assert max(op for op, epoch, *_ in row.op_trace if epoch == 1) == len(bundle.oracle_refs[1].artifacts) == 22
    if arm == LAZY:
        assert row.completeness_drain_ops >= 7
    exact = arms.solve_exact_small_dag(bundle, 2)
    assert exact["initial_e1_pending_count"] == 22 and not exact["in_strict_v20_subset"]


def test_i4_inferred_range_is_frozen_across_both_edits(real_grid):
    bundle = real_grid.result()[0]["I4"]
    rejected = {"fs_hit", *(q.target_decl for i, q in enumerate(bundle.stream.queries) if i % 3 == 0)}
    for arm in (G, FLAT, LAZY):
        row = _cell(real_grid, "I4", None, arm)
        assert row.verification_failures == [(1, "fs_hit", "lean_rejected"), (2, "fs_hit", "lean_rejected")]
        assert row.blocked_jobs == 12 and row.quarantined_jobs == 0
    for epoch in (1, 2):
        assert "fs_hit" in bundle.epoch_meta[epoch]
        valid = {a.decl_name for a in bundle.oracle_refs[epoch].artifacts}
        assert bundle.stream.decls_for_epoch(epoch).keys() - valid == rejected
        for budget in FINITE:
            exact = arms.solve_exact_small_dag(bundle, budget)
            assert set(exact["schedule"][f"E{epoch}"]) <= valid


def test_e1_missing_route_cannot_be_hidden_by_complete_e2(real_grid, monkeypatch):
    bundle = real_grid.result()[0]["H1"]
    cell = arms._Cell(bundle, LAZY, None)

    def publish(edit):
        ref = bundle.oracle_refs[edit.epoch_index]
        # Withhold a valid E1 route while publishing all artifacts at both edits.
        cell.publications.append(replace(ref, routes=ref.routes[1:]) if ref.epoch == 1 else ref)
        cell.trace.append((0, ref.epoch, 0., 0.))

    monkeypatch.setattr(cell, "_run_epoch", publish)
    row = cell.run()
    assert row.finite_oracle_pass and row.unlimited_oracle_pass is False
    assert row.unlimited_missing_by_epoch == {1: 0, 2: 0}
    assert row.oracle_fault_messages == ["E1 Unlimited PublicationFault: Masked valid route"]


def test_per_arm_lean_usage_excludes_earlier_attempts(real_grid, monkeypatch):
    bundle = real_grid.result()[0]["C3"]
    peaks = iter((950, 900, 100, 200))

    def fail_check(*args):
        return dict(ok=False, reason="lean_rejected", peak_rss_kb=next(peaks), cpu_sec=.125)

    monkeypatch.setattr(arms, "_check", fail_check)
    for arm, peak in zip(BLIND, (950, 200)):
        row = arms.run_cell_arm(bundle, arm, 1)
        assert row.failed_ops == 2
        assert row.stage_timings["lean_peak_rss_kb"] == peak
        assert row.stage_timings["lean_cpu_sec"] == .25
    idle = arms.run_cell_arm(bundle, G, 0)
    assert idle.stage_timings["lean_peak_rss_kb"] == idle.stage_timings["lean_cpu_sec"] == 0


@pytest.mark.parametrize("short", ["I1", "C2", "H4"])
@pytest.mark.parametrize("budget", FINITE)
def test_exact_upper_bound_and_scan_index_parity(real_grid, short, budget):
    bundle = real_grid.result()[0][short]
    exact = arms.solve_exact_small_dag(bundle, budget)
    assert exact["in_strict_v20_subset"] is (exact["initial_e1_pending_count"] <= 20)
    rows = {a: _cell(real_grid, short, budget, a) for a in arms.SOUND_K_ARMS}
    assert all(r.normalized_utility_u_tilde <= exact["exact_u_tilde"] + 1e-12
               for r in rows.values())
    assert rows[G].total_ops == rows[FLAT].total_ops
    assert rows[G].normalized_utility_u_tilde == rows[FLAT].normalized_utility_u_tilde
    assert rows[G].cas_cache_hits == rows[FLAT].cas_cache_hits
    # Independently replay the exact witness against immutable cold identities.
    active = dict(bundle.base_artifacts)
    delivered = set()
    for i, edit in enumerate(bundle.stream.edits, 1):
        pool = bundle.stream.decls_for_epoch(i)
        valid = {a.decl_name: a for a in bundle.oracle_refs[i].artifacts}
        active = {n: a for n, a in active.items() if valid.get(n) == a}
        schedule = exact["schedule"][f"E{i}"]
        assert len(schedule) <= budget
        for n in schedule:
            assert n not in active and set(pool[n].cut) <= active.keys()
            active[n] = valid[n]
        ids = {a.artifact_id for a in active.values()}
        covered = {r.query_id for r in bundle.oracle_refs[i].routes
                   if ids.issuperset(r.support_artifact_ids)}
        delivered.update(q.query_id for q in bundle.stream.queries
                         if q.release_time <= edit.epoch_time <= q.deadline_time and q.query_id in covered)
    assert delivered == set(exact["delivered_query_ids"])
    assert exact["optimal_value"] == sum(q.value for q in bundle.stream.queries if q.query_id in delivered)


def test_no_quarantine_and_registered_c2_deadlines(real_grid):
    g, lazy, unmasked = [_cell(real_grid, "C2", 4, a) for a in (G, LAZY, "G_11_no_quarantine")]
    assert unmasked.failed_ops == 1 and g.failed_ops == 0
    assert unmasked.quarantined_jobs == 0 and g.quarantined_jobs == 1 and g.unstarted_jobs > 0
    assert unmasked.total_ops >= g.total_ops
    # The first released uncovered query uses all four E1 checks (comm,
    # left, right, leaf). No legal Tier 2 decision remains before E2.
    assert g.total_ops == lazy.total_ops == 8
    assert g.delivered_value == lazy.delivered_value == 41
    assert g.total_possible_value == 80
    assert _cell(real_grid, "C2", 16, G).total_ops > _cell(real_grid, "C2", 16, LAZY).total_ops


def test_proactive_gain_with_late_releases_only(real_grid):
    # Mechanism-only counterfactual outside the registered grid. Client windows
    # are not oracle inputs and neither the declarations nor the route IDs change.
    bundle = real_grid.result()[0]["C2"]
    late = tuple(replace(q, release_time=2., deadline_time=2.) for q in bundle.stream.queries)
    fixture = replace(bundle, stream=replace(bundle.stream, queries=late))
    g, lazy = [arms.run_cell_arm(fixture, a, 4) for a in (G, LAZY)]
    assert g.finite_oracle_pass and lazy.finite_oracle_pass
    assert g.delivered_value > lazy.delivered_value
    assert g.total_ops == 8 and lazy.total_ops == 4


def test_cache_friendly_revert(real_grid):
    g, flat, lazy, wipe, conservative, no_history = [
        _cell(real_grid, "C4", 16, a) for a in _checks("C4")[16]]
    assert g.cas_cache_hits == flat.cas_cache_hits == lazy.cas_cache_hits == len(real_grid.result()[0]["C4"].base_artifacts)
    assert wipe.cas_cache_hits == conservative.cas_cache_hits == no_history.cas_cache_hits == 0
    assert no_history.total_ops > g.total_ops
    assert g.total_ops == flat.total_ops > lazy.total_ops
    assert g.normalized_utility_u_tilde == flat.normalized_utility_u_tilde == lazy.normalized_utility_u_tilde


def test_pure_history_ablation_keeps_declaration_invalidation(real_grid):
    bundle = real_grid.result()[0]["C2"]
    g, pure, joint = [arms._Cell(bundle, name, 4)
                      for name in (G, "G_11_no_cas_history", "G_11_conservative_reuse")]
    assert g.cache and not pure.cache and not joint.cache
    for cell in (g, pure, joint):
        cell._edit(bundle.stream.edits[0], False)
    assert g.reverse == pure.reverse and g.active == pure.active
    assert joint.active.keys() < pure.active.keys()


@pytest.mark.parametrize("short", ["Z1", "Z2"])
def test_no_open_demand(real_grid, short):
    for arm in (G, FLAT, LAZY, *BLIND):
        row = _cell(real_grid, short, 4, arm)
        assert row.delivered_value == 0
        assert (row.total_ops > 0) == (arm in BLIND)


@pytest.mark.parametrize("short", list(IDS))
def test_fallback_by_edit(real_grid, short):
    bundle = real_grid.result()[0][short]
    assert [arms.epoch_fallback(bundle, i) for i in (1, 2)] == [
        short in {"H1", "H2", "H3", "C3"}, short == "C3"]
    for epoch, meta in enumerate(bundle.epoch_meta):
        assert meta.keys() == bundle.stream.decls_for_epoch(epoch).keys()


def test_paired_inference():
    data = [1., 2., 3., 4.]
    result = stats.paired_inference(data)
    assert result == stats.paired_inference(data)
    assert result["exact_sign_flip_p_value"] == 2 / 16
    assert result["mean_diff"] == 2.5
    assert result["sd_diff"] == pytest.approx((5 / 3) ** .5)
    half = 3.182446305284263 * (5 / 12) ** .5
    assert result["paired_t_ci_95"] == pytest.approx([2.5 - half, 2.5 + half])
    assert result["bootstrap_ci_95"] == [1.5, 3.5]
    assert stats.paired_inference([0.] * 12)["exact_sign_flip_p_value"] == 1.
    assert stats.paired_inference([1.] * 12)["exact_sign_flip_p_value"] == 2 / 4096
    assert stats.paired_inference([1.] * 12)["verdict"] == "WIN"
    assert stats.paired_inference([-1.] * 12)["verdict"] == "LOSS"
    assert stats.paired_inference([1e-13] * 12)["verdict"] == "TIE"


def test_clustered_inference_and_locked_hold():
    rows = []
    for i, s in enumerate(MAIN_STREAM_IDS):
        pop = ("historical", "interventional", "constructed")[i // 4]
        for m in (16, 32, 64):
            for budget in (*FINITE, None):
                for a in arms.ALL_K_ARMS:
                    stale = a == "M0_unchecked_stale"
                    u = .5 + ({"historical": .25, "interventional": -.25, "constructed": 0.}[pop]
                              if a == LAZY else 0.)
                    if budget is None:
                        u = 1. if a == LAZY else 0.
                    rows.append(dict(stream_id=s, population=pop, scale_m=m, budget=budget, arm=a,
                                     normalized_utility_u_tilde=u, total_ops=5,
                                     op_trace=[(0, 1, 1., 0.), (5, 2, 4., u)],
                                     fixed_wall_u_tilde={2.: 0., 4.: u, 8.: u, 16.: u},
                                     stage_timings={"total_e2e_sec": 4., "invalidate_or_scan_sec": .1},
                                     unsafe_publication_count=int(stale), finite_oracle_pass=not stale,
                                     unlimited_oracle_pass=not stale if budget is None else None,
                                     unlimited_missing_by_epoch={1: 0, 2: 0} if budget is None else {}))
    summary = stats.summarize_m1_campaign(rows, [], [], [])
    k = "normalized_utility_u_tilde"
    lazy = summary["contrasts"][LAZY]
    assert lazy["overall"][k]["n_streams"] == 12
    assert lazy["overall"][k]["cell_ties"] == 48
    for pop, sign in zip(("historical", "interventional", "constructed"), (-1, 1, 0)):
        assert lazy[pop][k]["n_streams"] == 4
        assert lazy[pop][k]["n_cells"] == 48
        assert lazy[pop][k]["mean_diff"] == sign * .25
    assert summary["primary_verdicts"][LAZY][k] == "NULL_OR_INCONCLUSIVE"
    assert summary["primary_verdicts"][FLAT][k] == "TIE"
    assert summary["m2b_live_release_status"] == "HOLD_INCOMPLETE_OR_FAILED_OFFLINE_CHECKS"
    assert summary["g1"]["sound_k_unlimited_parity"] == "36/36"
    assert summary["g1"]["sound_k_unlimited_total"] == "252/252"
    assert summary["g1"]["ablation_unlimited_total"] == "108/108"
    assert len(summary["budget_curves"]) == 4 * 3 * 4
    assert lazy["historical"]["ops_at_matched_utility_1.00"]["cell_ties"] == 48
    assert lazy["historical"]["fixed_wall_u_tilde_4s"]["mean_diff"] == -.25
    assert summary["g1"]["k_pass"] and summary["g1"]["negative_control_exposed_faults"] == 180
    assert "NULL_OR_INCONCLUSIVE" in stats.render_m1_markdown_report(summary)


def test_preparation_joins_oracles_then_extracts_serially_before_cells(monkeypatch, tmp_path):
    owner = get_ident()
    events = []

    @contextmanager
    def observed_pool(max_workers):
        events.append("start")
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            yield pool
        events.append("joined")

    def prepare(layout, directory, run_id):
        events.append("cold")
        return layout, layout

    def extract(cold, directory, run_id):
        assert get_ident() == owner
        events.append("extract")
        return cold

    def measure(phase, job, bundle, path, run_id):
        events.append("cell")
        assert job.layout == bundle
        return (*job.layout, job.budget), []

    monkeypatch.setattr(runner, "ProcessPoolExecutor", observed_pool)
    monkeypatch.setattr(runner, "_prepare", prepare)
    monkeypatch.setattr(runner, "_prepare_extraction", extract)
    monkeypatch.setattr(runner, "_measure", measure)
    runner._execute(runner._plan("smoke", True), tmp_path, "test", workers=2, oracle_workers=2)
    assert events[:7] == ["start", "cold", "cold", "joined", "extract", "extract", "start"]
    assert events.count("extract") == 2


def test_preflight_verifies_every_pinned_file_and_detects_post_run_drift(tmp_path, monkeypatch):
    march, frozen, g0, mirrors = runner._baseline_paths()
    assert len(frozen) == 66 and len(g0) == 20 and not frozen.intersection(g0)
    assert sum("/tests/" in name for name in frozen) == 28
    assert sum("/docs/evidence/m13_m2d_" in name for name in frozen) == 19
    assert march["g0_evidence_index"] in g0
    assert runner._sha(ROOT.parent / march["g0_evidence_index"]) == (
        "74938e348376f8f55f89d459968a64f351adebdc7131009030bb7377b0849aae")
    expected = frozen | g0 | set(march["reviewed_documents"]) | set(mirrors.values())
    assert "workflow/ROADMAP.md" in expected
    seen, after = set(), False
    original = runner._sha

    def observe(path):
        name = str(path.relative_to(ROOT.parent))
        seen.add(name)
        return "changed" if after and name == march["g0_evidence_index"] else original(path)

    def execute(*args):
        nonlocal after
        assert expected <= seen
        after = True
        return dict(cell_results=[], lake_results=[], exact_results=[], zero_demand_results=[])

    monkeypatch.setattr(runner, "_sha", observe)
    monkeypatch.setattr(runner, "_execute", execute)
    monkeypatch.setattr(kernel, "host_preflight",
                        lambda: json.loads(runner._INVENTORY.read_bytes())["verified_host_pins"])
    with pytest.raises(RuntimeError, match="baseline mismatch"):
        runner.run_m1_benchmark(output_dir=tmp_path / "output")
    assert after and not list((tmp_path / "output").iterdir())


def test_full_plan_is_balanced():
    plan = runner._plan("full", False)
    assert {p: len(jobs) for p, jobs in plan.items()} == dict(
        cells=180, audit=24, lake=38, zero=10, exact=48)
    for phase in ("cells", "zero", "audit"):
        jobs = plan[phase]
        for slot in zip(*(j.arms for j in jobs)):
            counts = Counter(slot)
            assert len(counts) == min(len(jobs), len(jobs[0].arms))
            positions = [counts[arm] for arm in jobs[0].arms]
            assert max(positions) - min(positions) <= 1
    with pytest.raises(ValueError, match="smoke"):
        runner.run_m1_benchmark(mode="full", skip_single_thread_audit=True)


def _favorable_pairs(streams, scales, budgets, *, comparators=(G, FLAT, LAZY), zero_controls=False):
    """Synthetic favorable contrasts, with optional zero-utility controls."""
    rows = []
    for i, sid in enumerate(streams):
        for m in scales:
            for b in budgets:
                for arm in comparators:
                    if arm == G:
                        trace = [(1, 1, .75, .25), (2, 1, 1.5, .5), (3, 2, 1.75, .9)]
                    else:
                        u = 0. if zero_controls and sid[:2] in {"H1", "H2", "C3"} and b == 2 else .5
                        trace = [(4, 2, 2., u)]
                    rows.append(dict(
                        stream_id=sid, population=("historical", "interventional", "constructed")[i // 4],
                        scale_m=m, budget=b, arm=arm, normalized_utility_u_tilde=trace[-1][-1],
                        total_ops=trace[-1][0], op_trace=trace,
                        fixed_wall_u_tilde={t: trace[-1][-1] for t in (2., 4., 8., 16.)},
                        unsafe_publication_count=0, finite_oracle_pass=True, unlimited_oracle_pass=None))
    return rows


@pytest.fixture(scope="module")
def complete_synthetic_campaign():
    """Start from passing offline checks without running a campaign or reading evidence."""
    budgets = (*FINITE, None)
    main = _favorable_pairs(MAIN_STREAM_IDS, (16, 32, 64), budgets, comparators=arms.ALL_K_ARMS)
    audit = _favorable_pairs(MAIN_STREAM_IDS, [64], (4, None), comparators=runner.AUDIT_ARMS)
    zero = []
    for sid, m in zip(ZERO_DEMAND_IDS, (0, 16), strict=True):
        zero.extend(_favorable_pairs([sid], [m], budgets, comparators=arms.ALL_K_ARMS))
    for row in zero:
        row.update(population="zero_demand", normalized_utility_u_tilde=0., total_ops=0,
                   op_trace=[(0, 1, 1., 0.), (0, 2, 2., 0.)], fixed_wall_u_tilde=dict.fromkeys(FINITE, 0.))
    for row in main + zero + audit:
        sound = row["arm"] in SOUND
        for key in stats._COUNTS:
            row.setdefault(key, 0)
        row.update(demand_ops=row["total_ops"], stage_timings=dict.fromkeys(stats._TIMINGS, 2.),
                   unsafe_publication_count=int(not sound), finite_oracle_pass=sound)
        if row["budget"] is None:
            row.update(unlimited_oracle_pass=sound, unlimited_missing_by_epoch={"1": 0, "2": 0})
    layouts = {(r["stream_id"], r["scale_m"], r["population"]) for r in main + zero}
    lake = [dict(stream_id=sid, scale_m=m, population=pop, ok=True, epochs=[])
            for sid, m, pop in sorted(layouts)]
    exact = [dict(stream_id=sid, scale_m=16, budget=b, initial_e1_pending_count=20,
                  in_strict_v20_subset=True, exact_u_tilde=1.)
             for sid in MAIN_STREAM_IDS for b in FINITE]
    campaign = dict(cell_results=main, lake_results=lake, exact_results=exact,
                    zero_demand_results=zero, single_thread_audit=audit)
    assert stats.summarize_m1_campaign(**campaign)["g1"]["offline_checks_pass"]
    return campaign


@pytest.mark.parametrize("group,arm,passed,missing", [
    ("cell_results", G, True, {1: 7, 2: 0}),
    ("cell_results", G, True, {2: 0}),
    ("cell_results", G, True, {"1": 0}),
    ("cell_results", G, False, {1: 0, 2: 0}),
    ("cell_results", "G_11_no_cas_history", True, {"1": 0, "2": 1}),
    ("zero_demand_results", G, True, {1: 1, 2: 0}),
    ("single_thread_audit", G, True, {1: 1, 2: 0}),
    ("single_thread_audit", FLAT, True, {1: 0}),
])
def test_unlimited_epoch_diagnostics(complete_synthetic_campaign, monkeypatch, group, arm, passed, missing):
    row = next(r for r in complete_synthetic_campaign[group] if r["arm"] == arm and r["budget"] is None)
    monkeypatch.setitem(row, "unlimited_oracle_pass", passed)
    monkeypatch.setitem(row, "unlimited_missing_by_epoch", missing)
    summary = stats.summarize_m1_campaign(**complete_synthetic_campaign)
    gates = summary["g1"]
    if group == "cell_results":
        if arm in arms.SOUND_K_ARMS:
            assert gates["sound_k_unlimited_total"] == "251/252"
        else:
            assert gates["ablation_unlimited_total"] == "107/108"
    assert gates["k_pass"] is False
    assert gates["offline_checks_pass"] is False
    assert summary["m2b_live_release_status"] == "HOLD_INCOMPLETE_OR_FAILED_OFFLINE_CHECKS"


def test_eight_favorable_streams_cannot_weaken_incomplete_hold():
    rows = _favorable_pairs(MAIN_STREAM_IDS[:8], [16], [2])
    summary = stats.summarize_m1_campaign(rows, [], [], [])
    assert summary["contrasts"][FLAT]["overall"]["normalized_utility_u_tilde"]["n_streams"] == 8
    assert summary["g1"]["primary_adverse_or_null"] is False
    assert summary["g1"]["offline_checks_pass"] is False
    assert summary["m2b_live_release_status"] == "HOLD_INCOMPLETE_OR_FAILED_OFFLINE_CHECKS"


def test_conditional_and_complete_grid_costs_and_exact_subsets():
    rows = _favorable_pairs(MAIN_STREAM_IDS, (16, 32, 64), FINITE, comparators=SOUND, zero_controls=True)
    exact = [dict(stream_id=sid, scale_m=16, budget=b, initial_e1_pending_count=20 + (i < 4),
                  in_strict_v20_subset=i >= 4, exact_u_tilde=1. if i < 4 else .95)
             for i, sid in enumerate(MAIN_STREAM_IDS) for b in FINITE]
    summary = stats.summarize_m1_campaign(rows, [], exact, [])
    assert summary["g1"]["matched_utility_complete"]
    for arm in (FLAT, LAZY):
        overall = summary["contrasts"][arm]["overall"]
        for quantity, costs in (("ops", (-3., -2., -2.)), ("e2e_wall_sec", (-1.25, -.5, -.5))):
            for fraction, expected in zip(("0.50", "0.75", "1.00"), costs):
                metric = f"{quantity}_at_matched_utility_{fraction}"
                conditional = overall[metric]
                complete = overall[metric + "_complete_grid"]
                assert (conditional["n_cells"], conditional["n_excluded"]) == (135, 9)
                assert conditional["mean_diff"] == expected
                assert (complete["n_cells"], complete["n_excluded"]) == (144, 0)
                assert complete["cell_ties"] == 9
                assert complete["control_mean"] == (4 if quantity == "ops" else 2.) * 135 / 144
                assert complete["mean_diff"] == pytest.approx(expected * 135 / 144)
    strict = summary["exact_summary"]["strict_v20"]
    full = summary["exact_summary"]["full_m16"]
    assert (strict["cells"], full["cells"]) == (32, 48)
    assert strict["mean_opportunity_loss"] == pytest.approx(.05)
    assert full["mean_opportunity_loss"] == pytest.approx((.05 * 32 + .10 * 16) / 48)
    report = stats.render_m1_markdown_report(summary)
    for label in ("ops_at_matched_utility_0.50_complete_grid",
                  "e2e_wall_sec_at_matched_utility_1.00_complete_grid",
                  "Strict", "Full M = 16", "in_memory_publish_sec", "lean_peak_rss_kb"):
        assert label in report


def test_missing_positive_crossing_is_incomplete_evidence():
    rows = _favorable_pairs(MAIN_STREAM_IDS, (16, 32, 64), FINITE, comparators=SOUND)
    first = next(r for r in rows if r["arm"] == G)
    first["op_trace"] = first["op_trace"][:1]  # reaches 50% of common only
    summary = stats.summarize_m1_campaign(rows, [], [], [])
    overall = summary["contrasts"][FLAT]["overall"]
    assert overall["ops_at_matched_utility_0.50_complete_grid"]["n_cells"] == 144
    for suffix in ("", "_complete_grid"):
        result = overall["ops_at_matched_utility_0.75" + suffix]
        assert result["n_missing_crossings"] == result["n_excluded"] == 1
        assert result["n_cells"] == 143
        assert result["mean_diff"] == -2.
    assert not summary["g1"]["matched_utility_complete"]
