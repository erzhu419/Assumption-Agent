"""Tests for Stage U5 real-science runner protocol closure (`P1-03`, `P1-06`, `P1-07`)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import external_real_science_worlds as rworlds
import run_external_real_science_benchmark as rbench
import u4_external_baselines as u4ext


def test_p1_03_external_zero_call_reuse_uses_prefix_only_bounds_and_records_traces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = rworlds.build_real_science_lineage("r1_yacht", variant=0)
    seen_allowed_bounds: list[Any] = []
    orig_try = u4ext._try_zero_call_archive_reuse

    def _spy_try(*args: Any, **kwargs: Any):
        seen_allowed_bounds.append(kwargs.get("allowed_bounds", "__missing__"))
        return orig_try(*args, **kwargs)

    monkeypatch.setattr(u4ext, "_try_zero_call_archive_reuse", _spy_try)
    ext_res = rbench.run_real_external_stream(
        spec,
        "Strong_Online_MemoryArchive",
        out_dir=tmp_path / "ext_run",
        transport="mock",
        use_bwrap_isolation=False,
        max_calls_per_lineage=24,
    )
    assert ext_res["status"] == "completed"
    assert seen_allowed_bounds and all(b is None for b in seen_allowed_bounds)
    assert "zero_call_heldout_success_rate" in ext_res
    assert ext_res["protocol_metadata"]["allowed_bounds_mode"] == rbench.ALLOWED_BOUNDS_PARITY_MODE
    for ep in ext_res["episode_timeline"]:
        assert "zero_call_heldout_success" in ep
        tr = ep["episode_diagnostic_trace"]
        for key in ("incumbent_exists", "zero_call_gate_passed", "zero_call_gate_reason", "llm_called", "paid_call_reason"):
            assert key in tr

    heg_res = rbench.run_real_hegel_stream(
        spec,
        "11_U4_FullHegel",
        out_dir=tmp_path / "heg_run",
        transport="mock",
        use_bwrap_isolation=False,
        max_calls_per_lineage=24,
    )
    assert heg_res["status"] == "completed"
    assert "zero_call_heldout_success_rate" in heg_res
    for ep in heg_res["episode_timeline"]:
        assert "zero_call_heldout_success" in ep
        tr = ep["episode_diagnostic_trace"]
        for key in (
            "incumbent_node_ids",
            "zero_call_gate_passed",
            "zero_call_gate_reason",
            "executed_action",
            "llm_called",
            "paid_call_reason",
            "deferred_adoption_delta",
        ):
            assert key in tr


def test_p1_06_checkpoint_reuse_invalidates_on_code_or_policy_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = rworlds.build_real_science_lineage("r1_yacht", variant=0)
    out_dir = tmp_path / "ckpt_test"

    r1 = rbench.run_real_hegel_stream(
        spec,
        "11_U4_FullHegel",
        out_dir=out_dir,
        transport="zero_token",
        use_bwrap_isolation=False,
        context_policy_version="u5_bounded_prefix_v1",
        deferred_adoption_policy_version="u5_multi_arity_upgrade_v1",
    )
    assert r1["status"] == "completed"
    ckpt_path = out_dir / "checkpoints" / "streams" / f"{spec.u4_spec.lineage_id}__11_U4_FullHegel.json"
    assert ckpt_path.exists()
    orig_dig = json.loads(ckpt_path.read_text(encoding="utf-8"))["protocol_digest"]

    # Changing adoption policy must NOT reuse the old completed-run checkpoint!
    r2 = rbench.run_real_hegel_stream(
        spec,
        "11_U4_FullHegel",
        out_dir=out_dir,
        transport="zero_token",
        use_bwrap_isolation=False,
        context_policy_version="u5_bounded_prefix_v1",
        deferred_adoption_policy_version="legacy_1d_v1",
    )
    assert r2["status"] == "completed"
    new_dig_policy = json.loads(ckpt_path.read_text(encoding="utf-8"))["protocol_digest"]
    assert new_dig_policy != orig_dig
    assert r2["protocol_metadata"]["deferred_adoption_policy_version"] == "legacy_1d_v1"

    # Changing source_code_digest must also invalidate completed-run checkpoint reuse!
    monkeypatch.setattr(rbench, "real_science_source_code_digest", lambda: "f" * 64)
    r3 = rbench.run_real_hegel_stream(
        spec,
        "11_U4_FullHegel",
        out_dir=out_dir,
        transport="zero_token",
        use_bwrap_isolation=False,
        context_policy_version="u5_bounded_prefix_v1",
        deferred_adoption_policy_version="legacy_1d_v1",
    )
    assert r3["status"] == "completed"
    new_dig_code = json.loads(ckpt_path.read_text(encoding="utf-8"))["protocol_digest"]
    assert new_dig_code != new_dig_policy

    # Same for external stream: changing wire_format_version invalidates checkpoint!
    ext1 = rbench.run_real_external_stream(
        spec,
        "Strong_Online_MemoryArchive",
        out_dir=out_dir,
        transport="zero_token",
        use_bwrap_isolation=False,
        wire_format_version="u5_compact_prefix_v2",
    )
    ext_ckpt = out_dir / "checkpoints" / "streams" / f"{spec.u4_spec.lineage_id}__Strong_Online_MemoryArchive.json"
    ext_dig_1 = json.loads(ext_ckpt.read_text(encoding="utf-8"))["protocol_digest"]
    assert ext1["protocol_metadata"]["wire_format_version"] == "u5_compact_prefix_v2"

    ext2 = rbench.run_real_external_stream(
        spec,
        "Strong_Online_MemoryArchive",
        out_dir=out_dir,
        transport="zero_token",
        use_bwrap_isolation=False,
        wire_format_version="u4_compact_refs_v1",
    )
    ext_dig_2 = json.loads(ext_ckpt.read_text(encoding="utf-8"))["protocol_digest"]
    assert ext_dig_2 != ext_dig_1
    assert ext2["protocol_metadata"]["wire_format_version"] == "u4_compact_refs_v1"


def test_p1_07_uncapped_error_tail_and_catastrophic_metrics() -> None:
    fake_records = [
        {"domain": "d_01", "classification": "evaluated", "rmse_over_tolerance": 0.4, "rmse_over_y_std": 0.1, "r2": 0.99, "catastrophic_failure": False},
        {"domain": "d_01", "classification": "evaluated", "rmse_over_tolerance": 0.8, "rmse_over_y_std": 0.2, "r2": 0.95, "catastrophic_failure": False},
        {"domain": "d_02", "classification": "evaluated", "rmse_over_tolerance": 12.5, "rmse_over_y_std": 4.2, "r2": -16.4, "catastrophic_failure": True},
        {"domain": "d_03", "classification": "scientific_abstention", "rmse_over_tolerance": None, "rmse_over_y_std": None, "r2": None, "catastrophic_failure": True},
    ]
    summary = rbench._summarize_uncapped_probe_metrics(fake_records)
    assert summary["n_probes"] == 4
    assert summary["max_rmse_over_tolerance"] == pytest.approx(12.5)
    assert summary["worst_probe_r2"] == pytest.approx(-16.4)
    assert summary["catastrophic_failure_count"] == 2
    assert summary["catastrophic_failure_rate"] == pytest.approx(0.5)
    assert summary["worst_domain_rmse_over_tolerance"]["domain"] == "d_02"
    assert summary["worst_domain_rmse_over_tolerance"]["mean_rmse_over_tolerance"] == pytest.approx(12.5)


def test_p2_09_unrounded_heldout_failure_cannot_round_into_success() -> None:
    # Exact RMSE 1.0000004 at tolerance 1.0 gives passed=False even though rounded ratio is 1.0.
    borderline = [{
        "classification": "evaluated",
        "passed": False,
        "rmse": 1.0000004,
        "tolerance": 1.0,
        "rmse_over_tolerance": 1.0,
    }]
    assert rbench._eval_probes_pass_tolerance(borderline) is False
    passing = [{
        "classification": "evaluated",
        "passed": True,
        "rmse": 0.999999,
        "tolerance": 1.0,
        "rmse_over_tolerance": 1.0,
    }]
    assert rbench._eval_probes_pass_tolerance(passing) is True


def test_p2_10_pooled_worst_domain_keys_by_lineage_id() -> None:
    pooled = [
        {"lineage_id": "l1_long_00", "domain": "d_01", "classification": "evaluated", "rmse_over_tolerance": 100.0, "rmse_over_y_std": 10.0, "r2": -5.0, "catastrophic_failure": True},
        {"lineage_id": "l2_long_00", "domain": "d_01", "classification": "evaluated", "rmse_over_tolerance": 0.0, "rmse_over_y_std": 0.0, "r2": 1.0, "catastrophic_failure": False},
        {"lineage_id": "l1_long_00", "domain": "d_02", "classification": "evaluated", "rmse_over_tolerance": 60.0, "rmse_over_y_std": 6.0, "r2": -2.0, "catastrophic_failure": True},
    ]
    summary = rbench._summarize_uncapped_probe_metrics(pooled)
    wd = summary["worst_domain_rmse_over_tolerance"]
    assert wd["lineage_id"] == "l1_long_00"
    assert wd["domain"] == "d_01"
    assert wd["mean_rmse_over_tolerance"] == pytest.approx(100.0)


def test_p1_06_real_spec_scoring_digest_tracks_nested_tasks_and_directory_guard(tmp_path: Path) -> None:
    from dataclasses import replace

    spec = rworlds.build_real_science_lineage("r1_yacht", variant=0)
    d0 = rbench.real_spec_scoring_digest(spec)
    # Mutating a nested task's probe y_values MUST change real_spec_scoring_digest!
    t0 = spec.real_nested_tasks[0]
    mut_probe = replace(t0.probes[0], y_values=tuple(v + 0.5 for v in t0.probes[0].y_values))
    mut_task = replace(t0, probes=(mut_probe, *t0.probes[1:]))
    mut_spec = replace(spec, real_nested_tasks=(mut_task, *spec.real_nested_tasks[1:]))
    assert rbench.real_spec_scoring_digest(mut_spec) != d0

    # Directory protocol guard must block mismatched treatment in the same out_dir!
    out_dir = tmp_path / "dir_guard"
    out_dir.mkdir()
    p1 = {"context_policy_version": "u5_bounded_prefix_v1", "deferred_adoption_policy_version": "u5_multi_arity_upgrade_v1"}
    p2 = {"context_policy_version": "legacy_full_v1", "deferred_adoption_policy_version": "u5_multi_arity_upgrade_v1"}
    rbench._enforce_directory_protocol(out_dir, p1)
    rbench._enforce_directory_protocol(out_dir, p1)  # identical resume allowed
    with pytest.raises(Exception, match="Directory protocol mismatch"):
        rbench._enforce_directory_protocol(out_dir, p2)


def test_p1_07_paused_incomplete_batch_never_crashes_or_seals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = rworlds.build_real_science_lineage("r1_yacht", variant=0)
    paused_row = rbench._annotate_real_pause(
        {
            "lineage_id": spec.u4_spec.lineage_id,
            "arm": "11_U4_FullHegel",
            "status": "paused_unknown_usage",
            "unknown_usage_count": 1,
            "raw_call_receipts": [],
            "engine_error_count": 0,
            "blanket_audit_failures": 0,
        },
        spec,
    )
    report = rbench.aggregate_real_benchmark_results(
        [paused_row],
        meta={"test": True},
        expected_streams=2,
    )
    assert report["batch_status"] == "paused_incomplete"
    assert report["ledger_conservation"]["conserved"] is False
    assert report["ledger_conservation"]["error"] == "unknown_usage_present"

    # End-to-end main() returning one paused row MUST write summary, NOT seal SHA256SUMS.txt, and exit non-zero!
    out_dir = tmp_path / "paused_main"
    monkeypatch.setattr(rbench, "_real_worker", lambda _job: paused_row)
    rc = rbench.main([
        "--suites", "r1_yacht",
        "--variants", "0",
        "--arms", "11_U4_FullHegel,Strong_Online_MemoryArchive",
        "--transport", "zero_token",
        "--workers", "1",
        "--out-dir", str(out_dir),
        "--no-bwrap",
    ])
    assert rc == 2
    assert (out_dir / "real_science_benchmark_summary.json").exists()
    assert not (out_dir / "SHA256SUMS.txt").exists()
    saved = json.loads((out_dir / "real_science_benchmark_summary.json").read_text(encoding="utf-8"))
    assert saved["batch_status"] == "paused_incomplete"


def test_p1_06_unmarked_journal_dir_rejected_and_disk_ledger_binds_stream_and_uuid(tmp_path: Path) -> None:
    # 1. Unmarked directory containing an existing call receipt must be rejected by _enforce_directory_protocol!
    unmarked = tmp_path / "unmarked_dir"
    call_dir = unmarked / "checkpoints" / "calls" / "r1_real_00__11_U4_FullHegel"
    call_dir.mkdir(parents=True)
    (call_dir / "c0001.json").write_text(json.dumps({"call_uuid": "u1"}), encoding="utf-8")
    with pytest.raises(Exception, match="unmarked checkpoints/journals"):
        rbench._enforce_directory_protocol(unmarked, {"context_policy_version": "u5_bounded_prefix_v1"})

    # 2. Disk-ledger cross-check must catch swapped stream receipts, replaced UUIDs, and missing calls dir!
    def _mk_rec(uid: str, lin: str, arm: str) -> dict[str, Any]:
        return {
            "call_uuid": uid,
            "lineage_id": lin,
            "arm_label": arm,
            "prompt_tokens": 100,
            "cached_tokens": 0,
            "completion_tokens": 20,
            "usage_known": True,
            "usage_unknown_attempt_count": 0,
            "scope1_v2_cost_units": 180.0,
            "wall_ms": 10.0,
            "attempt_count": 1,
        }

    r_a = _mk_rec("uuid_a", "lin_0", "11_U4_FullHegel")
    r_b = _mk_rec("uuid_b", "lin_1", "11_U4_FullHegel")
    rows = [
        {"lineage_id": "lin_0", "suite": "r1_yacht", "arm": "11_U4_FullHegel", "status": "completed", "raw_call_receipts": [r_a], "engine_error_count": 0, "unknown_usage_count": 0, "blanket_audit_failures": 0},
        {"lineage_id": "lin_1", "suite": "r1_yacht", "arm": "11_U4_FullHegel", "status": "completed", "raw_call_receipts": [r_b], "engine_error_count": 0, "unknown_usage_count": 0, "blanket_audit_failures": 0},
    ]
    # Missing calls dir with nonzero receipts -> MUST fail conservation!
    missing_dir = tmp_path / "missing_calls"
    missing_dir.mkdir()
    rep_missing = rbench.aggregate_real_benchmark_results(rows, meta={}, expected_streams=2, out_dir=missing_dir)
    assert rep_missing["ledger_conservation"]["conserved"] is False
    assert rep_missing["batch_status"] == "paused_incomplete"

    # Swapped receipts across stream directories -> MUST fail conservation!
    swapped_dir = tmp_path / "swapped_calls"
    for sk, rec in (("lin_0__11_U4_FullHegel", r_b), ("lin_1__11_U4_FullHegel", r_a)):
        p = swapped_dir / "checkpoints" / "calls" / sk / "c0001.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps(rec), encoding="utf-8")
    rep_swapped = rbench.aggregate_real_benchmark_results(rows, meta={}, expected_streams=2, out_dir=swapped_dir)
    assert rep_swapped["ledger_conservation"]["conserved"] is False
    assert rep_swapped["ledger_conservation"]["error"] == "disk_receipts_mismatch"

    # Exact matching stream + UUID + usage -> MUST pass!
    good_dir = tmp_path / "good_calls"
    for sk, rec in (("lin_0__11_U4_FullHegel", r_a), ("lin_1__11_U4_FullHegel", r_b)):
        p = good_dir / "checkpoints" / "calls" / sk / "c0001.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps(rec), encoding="utf-8")
    rep_good = rbench.aggregate_real_benchmark_results(rows, meta={}, expected_streams=2, out_dir=good_dir)
    assert rep_good["ledger_conservation"]["conserved"] is True
    assert rep_good["batch_status"] == "completed"


def test_r4_default_budget_and_r3_p2_03_adoption_and_retention_telemetry(tmp_path: Path) -> None:
    """Round 4: `DEFAULT_CONTEXT_TOKEN_BUDGET == 6500` and `R3-P2-03` emits retention & committed-adoption telemetry."""
    assert rbench.DEFAULT_CONTEXT_TOKEN_BUDGET == 6500
    spec = rworlds.build_real_science_lineage("r1_yacht", variant=0)
    res = rbench.run_real_hegel_stream(
        spec,
        "11_U4_FullHegel",
        out_dir=tmp_path / "r3_p2_03_run",
        transport="zero_token",
        use_bwrap_isolation=False,
    )
    assert res["status"] == "completed"
    assert res["protocol_metadata"]["proposal_context_token_budget"] == 6500
    assert res["min_historical_retention_rate"] is not None
    assert 0.0 <= float(res["min_historical_retention_rate"]) <= 1.0
    cas = res["committed_adoption_summary"]
    assert set(cas) == {
        "new_adoption_count",
        "new_multi_arity_adoption_count",
        "stale_concept_upgrade_count",
        "stale_multi_arity_upgrade_count",
        "new_adoptions",
        "stale_concept_upgrades",
    }
    assert cas["new_adoption_count"] == len(cas["new_adoptions"])
    assert cas["stale_concept_upgrade_count"] == len(cas["stale_concept_upgrades"])
    for ep in res["episode_timeline"]:
        assert "historical_retention_rate" in ep
        tr = ep["episode_diagnostic_trace"]
        assert isinstance(tr["committed_historical_adoptions"], list)
        assert isinstance(tr["committed_stale_concept_upgrades"], list)


def test_r4_p1_03_adoption_diff_handles_version_bump_removal_and_arity_isolation() -> None:
    """`R4-P1-03`: catches same-ID `v1 -> v2`, ignores pure concept removal, and measures arity ONLY on added/upgraded concepts."""
    pre = {
        "d_ver": {"node_ids": ["n1"], "versions": {"c_a": 1}, "arities": {"c_a": 2}},
        "d_rem": {"node_ids": ["n2"], "versions": {"c_a": 1, "c_b": 1}, "arities": {"c_a": 2, "c_b": 1}},
        "d_unary": {"node_ids": ["n3"], "versions": {"c_2d": 1, "c_1d_old": 1}, "arities": {"c_2d": 2, "c_1d_old": 1}},
        "d_new": {"node_ids": ["n4"], "versions": {}, "arities": {}},
        "d_trig": {"node_ids": ["n5"], "versions": {}, "arities": {}},
    }
    post = {
        "d_ver": {"node_ids": ["n1"], "versions": {"c_a": 2}, "arities": {"c_a": 2}},
        "d_rem": {"node_ids": ["n2"], "versions": {"c_a": 1}, "arities": {"c_a": 2}},
        "d_unary": {"node_ids": ["n3"], "versions": {"c_2d": 1, "c_1d_new": 1}, "arities": {"c_2d": 2, "c_1d_new": 1}},
        "d_new": {"node_ids": ["n4"], "versions": {"c_3d": 1}, "arities": {"c_3d": 3}},
        "d_trig": {"node_ids": ["n5"], "versions": {"c_3d": 1}, "arities": {"c_3d": 3}},
    }
    new_ad, upg = rbench._diff_committed_historical_adoptions(
        pre, post, episode_index=7, trigger_domain="d_trig", trigger_evidence_id="ev_7", executed_action="Collapse"
    )
    # Trigger domain excluded; d_new counted as 3D new adoption.
    assert [w["target_domain"] for w in new_ad] == ["d_new"]
    assert new_ad[0]["max_added_arity"] == 3
    assert new_ad[0]["trigger_evidence_id"] == "ev_7"
    # d_rem (pure removal) MUST NOT appear! d_ver (v1 -> v2, arity=2) and d_unary (arity=1, NOT 2!) appear accurately!
    upg_by_dom = {w["target_domain"]: w for w in upg}
    assert set(upg_by_dom) == {"d_ver", "d_unary"}
    assert upg_by_dom["d_ver"]["added_or_upgraded_concepts"] == {"c_a": {"before_version": 1, "after_version": 2, "arity": 2}}
    assert upg_by_dom["d_ver"]["max_added_arity"] == 2
    assert upg_by_dom["d_unary"]["added_or_upgraded_concepts"] == {"c_1d_new": {"before_version": None, "after_version": 1, "arity": 1}}
    assert upg_by_dom["d_unary"]["max_added_arity"] == 1
