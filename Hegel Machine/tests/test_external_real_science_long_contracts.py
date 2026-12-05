"""Contract, provenance, zero-leakage, and mock end-to-end tests for Long-Horizon Real Scientific Benchmarks (L1-L3)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import external_real_science_long_worlds as lw
import run_external_real_science_long_benchmark as lrun
from u4_benchmark_worlds import estimate_serialized_prefix_tokens


def test_long_provenance_manifest_all_sha256_verified():
    manifest = json.loads(lw.LONG_PROVENANCE_PATH.read_text(encoding="utf-8"))
    files = tuple(sorted(manifest["files"].keys()))
    assert len(files) >= 65
    verified = lw.verify_long_provenance_files(files)
    assert len(verified) == len(files)


@pytest.mark.parametrize("suite,exp_eps,exp_doms", [
    ("l1_noaa_4gas", 48, 36),
    ("l2_cmapss_fleet", 48, 36),
    ("l3_multiphysics_56ep", 56, 44),
])
def test_long_suite_zero_leakage_disjoint_and_scale(suite: str, exp_eps: int, exp_doms: int):
    for variant in (0, 1):
        spec = lw.build_long_real_science_lineage(suite, variant=variant)
        assert len(spec.u4_spec.episodes) == exp_eps
        doms = {o.domain for ep in spec.u4_spec.episodes for o in ep.observations}
        assert len(doms) == exp_doms
        assert spec.train_source_row_ids.isdisjoint(spec.eval_source_row_ids)
        assert spec.u4_spec.online_oracle(0, 0).max_calls == 0
        assert len(spec.retrospective_probe_ids) >= 10
        # Confirm serialized prefix history is genuinely long-horizon (>10k tokens at terminal episode)
        all_obs = [o for ep in spec.u4_spec.episodes for o in ep.observations]
        est_tok = estimate_serialized_prefix_tokens(all_obs)
        assert int(est_tok["approx_bpe_tokens"]) >= 10000, f"{suite} v{variant} serialized prefix too small: {est_tok}"


def test_long_benchmark_mock_end_to_end_all_suites_and_arms(tmp_path: Path):
    out_dir = tmp_path / "rlong_mock"
    rc = lrun.main([
        "--suites", "l1_noaa_4gas,l2_cmapss_fleet,l3_multiphysics_56ep",
        "--variants", "0",
        "--transport", "mock",
        "--workers", "4",
        "--max-calls-per-lineage", "72",
        "--out-dir", str(out_dir),
        "--no-bwrap",
    ])
    assert rc == 0
    summary = json.loads((out_dir / "real_science_long_benchmark_summary.json").read_text(encoding="utf-8"))
    assert summary["ledger_conservation"]["conserved"] is True
    assert len(summary["streams"]) == 12  # 3 suites x 1 variant x 4 arms
    for row in summary["streams"]:
        assert row["status"] == "completed"
        assert row["blanket_audit_failures"] == 0
        assert row["engine_error_count"] == 0
        assert row["non_llm_work"]["active_query_attempts"] == 0
    assert (out_dir / "SHA256SUMS.txt").exists()
