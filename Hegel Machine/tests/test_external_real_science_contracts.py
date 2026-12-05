#!/usr/bin/env python3
"""Zero-token contract & anti-cheat test suite for External Real Scientific Benchmarks (R1-R4)."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import external_real_science_worlds as rworlds  # noqa: E402
import run_external_real_science_benchmark as rbench  # noqa: E402


def test_real_science_provenance_zero_leakage_and_disjoint_rows() -> None:
    specs = rworlds.build_real_science_suite(variants=(0, 1))
    assert len(specs) == 8
    for sp in specs:
        rworlds.assert_real_science_zero_leakage(sp)
        # Verify disjointness across variants/suites and nonzero coverage
        assert len(sp.u4_spec.episodes) >= 14
        assert len(sp.u4_spec.terminal_probes) >= 8
        assert sp.train_source_row_ids.isdisjoint(sp.eval_source_row_ids)
        assert sp.u4_spec.oracle.max_calls == 0
        with pytest.raises(RuntimeError, match="disabled"):
            sp.u4_spec.oracle("d_01", ("x0",), [(1.0,)])
        # Verify fixed public bounds & strict causal preprocessing on R4 (zero future-label or held-out peeking)
        if sp.suite == "r4_nist_lab":
            ep0_obs = sp.u4_spec.episodes[0].observations[0]
            assert sp.u4_spec.oracle.allowed_bounds(ep0_obs.domain) == ((0.0, 6.0),)
            assert all(0.0 <= y <= 5.0 for y in ep0_obs.y_values)


def test_real_science_mock_smoke_all_four_suites_and_arms(tmp_path: Path) -> None:
    out_dir = tmp_path / "real_mock_smoke"
    rc = rbench.main([
        "--suites", "r1_yacht,r2_airfoil,r3_noaa_co2,r4_nist_lab",
        "--variants", "0",
        "--arms", "11_U4_FullHegel,Strong_Online_MemoryArchive,Online_PrefixFullHistory,00_U4_LocalFixed",
        "--transport", "mock",
        "--workers", "1",
        "--out-dir", str(out_dir),
        "--no-bwrap",
    ])
    assert rc == 0
    summary = rbench.read_json_checkpoint(out_dir / "real_science_benchmark_summary.json")
    assert summary["ledger_conservation"]["conserved"] is True
    assert (out_dir / "SHA256SUMS.txt").exists()
    for arm in rbench.REAL_BENCH_ARMS:
        s = summary["arm_summaries"][arm]
        assert s["completed_streams"] == 4
        assert s["engine_error_count"] == 0
        assert s["unknown_usage_count"] == 0
        assert s["blanket_audit_failures"] == 0
    for st in summary["streams"]:
        assert st["status"] == "completed"
        assert st["non_llm_work"]["active_query_attempts"] == 0
        assert st["terminal_utility"] is not None
        assert st["terminal_rmse_physical"] is not None
