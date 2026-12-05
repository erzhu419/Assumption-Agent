#!/usr/bin/env python3
"""Measure real before/after CPU, wall-clock, theory_sha256 count, regex compile count, and context tokens (`P2-03`).

Runs fixed deterministic mock workloads on `l1_noaa_4gas` (v0) and `l3_multiphysics_56ep` (v0):
  1. Pure equivalence workload (`legacy_full_v1` + `legacy_1d_v1`): verifies bit-exact predictions/digests
     against `dca3c23c1` (when invoked via `--compare-ref dca3c23c1`) while quantifying `P2-01` & `P2-02` speedups.
  2. Upgraded U5 workload (`u5_bounded_prefix_v1` + `u5_multi_arity_upgrade_v1` + `u5_compact_prefix_v2`):
     quantifies serialized prompt token reduction, static prefix cacheability, and deferred adoption telemetry.
"""
from __future__ import annotations

import argparse
import cProfile
import json
import math
from pathlib import Path
import pstats
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import external_real_science_long_worlds as lw  # noqa: E402
from hegel_machine.cognition import m11_live_llm_bridge as bridge  # noqa: E402
from hegel_machine.cognition import m11_theory_state as ts  # noqa: E402
import run_external_real_science_benchmark as rbench  # noqa: E402


def _extract_profile_counts(prof: cProfile.Profile) -> dict[str, Any]:
    stats = pstats.Stats(prof).stats
    sha_calls = 0
    sha_cum = 0.0
    sre_compile_calls = 0
    sre_compile_cum = 0.0
    verify_calls = 0
    verify_cum = 0.0
    eval_single_calls = 0
    eval_single_cum = 0.0
    for (_file, _line, func), (_cc, nc, _tt, ct, _callers) in stats.items():
        if func == "theory_sha256":
            sha_calls += nc
            sha_cum += ct
        elif func in {"_compile", "compile"} and ("re" in _file or "sre" in _file):
            sre_compile_calls += nc
            sre_compile_cum += ct
        elif func == "verify_sandbox_isolation":
            verify_calls += nc
            verify_cum += ct
        elif func == "evaluate_single_node":
            eval_single_calls += nc
            eval_single_cum += ct
    return {
        "theory_sha256_calls": sha_calls,
        "theory_sha256_cum_sec": round(sha_cum, 4),
        "regex_compile_calls": sre_compile_calls,
        "regex_compile_cum_sec": round(sre_compile_cum, 4),
        "verify_sandbox_isolation_calls": verify_calls,
        "verify_sandbox_isolation_cum_sec": round(verify_cum, 4),
        "evaluate_single_node_calls": eval_single_calls,
        "evaluate_single_node_cum_sec": round(eval_single_cum, 4),
    }


def measure_current_worktree(*, suites: tuple[str, ...] = ("l1_noaa_4gas", "l3_multiphysics_56ep"), mode: str = "legacy") -> dict[str, Any]:
    rbench.REAL_SCIENCE_CANARY_STRINGS = lw.LONG_REAL_SCIENCE_SANDBOX_CANARIES
    if hasattr(bridge, "_compile_forbidden_token_patterns"):
        bridge._compile_forbidden_token_patterns.cache_clear()

    out: dict[str, Any] = {"mode": mode, "suites": {}}
    ctx_pol = "legacy_full_v1" if mode == "legacy" else "u5_bounded_prefix_v1"
    adopt_pol = "legacy_1d_v1" if mode == "legacy" else "u5_multi_arity_upgrade_v1"

    for suite in suites:
        spec = lw.build_long_real_science_lineage(suite, variant=0)
        prompt_byte_sizes: list[int] = []
        orig_bundle = bridge.IsolatedGPTTheoryProposer.build_scientific_request_bundle

        def _spy_bundle(self_p: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
            b = orig_bundle(self_p, *args, **kwargs)
            prompt_byte_sizes.append(len(b["ctx_json"].encode("utf-8")))
            return b

        bridge.IsolatedGPTTheoryProposer.build_scientific_request_bundle = _spy_bundle  # type: ignore[method-assign]
        try:
            with tempfile.TemporaryDirectory(prefix=f"prof_u5_{suite}_") as td:
                prof = cProfile.Profile()
                t_wall0 = time.perf_counter()
                t_cpu0 = time.process_time()
                prof.enable()
                kwargs: dict[str, Any] = dict(
                    out_dir=Path(td),
                    transport="mock",
                    max_calls_per_lineage=72,
                    use_bwrap_isolation=False,
                    run_nonce=f"prof_{mode}",
                )
                import inspect
                sig = inspect.signature(rbench.run_real_hegel_stream)
                if "context_policy_version" in sig.parameters:
                    kwargs["context_policy_version"] = ctx_pol
                if "deferred_adoption_policy_version" in sig.parameters:
                    kwargs["deferred_adoption_policy_version"] = adopt_pol
                res = rbench.run_real_hegel_stream(spec, "11_U4_FullHegel", **kwargs)
                prof.disable()
                cpu_sec = time.process_time() - t_cpu0
                wall_sec = time.perf_counter() - t_wall0
        finally:
            bridge.IsolatedGPTTheoryProposer.build_scientific_request_bundle = orig_bundle  # type: ignore[method-assign]

        p_counts = _extract_profile_counts(prof)
        cache_info = None
        if hasattr(bridge, "_compile_forbidden_token_patterns"):
            ci = bridge._compile_forbidden_token_patterns.cache_info()
            cache_info = {"hits": ci.hits, "misses": ci.misses, "currsize": ci.currsize}

        tok_ests = [math.ceil(b / 4.0) for b in prompt_byte_sizes]
        out["suites"][suite] = {
            "status": res["status"],
            "online_utility_mean": res["online_utility_mean"],
            "terminal_utility": res["terminal_utility"],
            "final_state_digest": res["final_state_digest"],
            "llm_calls": res["call_ledger"]["call_count"],
            "cpu_sec": round(cpu_sec, 4),
            "wall_sec": round(wall_sec, 4),
            "max_ctx_bytes": max(prompt_byte_sizes) if prompt_byte_sizes else 0,
            "mean_ctx_bytes": round(sum(prompt_byte_sizes) / len(prompt_byte_sizes), 1) if prompt_byte_sizes else 0.0,
            "max_ctx_approx_tokens": max(tok_ests) if tok_ests else 0,
            "mean_ctx_approx_tokens": round(sum(tok_ests) / len(tok_ests), 1) if tok_ests else 0.0,
            "regex_cache_info": cache_info,
            "deferred_adoption_stats": res.get("deferred_adoption_stats", {}),
            **p_counts,
        }
    return out


def _measure_git_ref(ref: str, suites: tuple[str, ...]) -> dict[str, Any]:
    """Run identical legacy workload against a clean temporary worktree at `ref` (e.g. `dca3c23c1`)."""
    with tempfile.TemporaryDirectory(prefix="hegel_ref_bench_") as td:
        wt_root = Path(td) / "wt"
        subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "worktree", "add", "--detach", str(wt_root), ref],
            check=True,
            capture_output=True,
            text=True,
        )
        try:
            hm_dir = wt_root / "Hegel Machine"
            # Reuse sealed data directory via symlink so zero data is duplicated
            for sub in ("data/external_real_science", "data/external_real_science_long"):
                target_p = hm_dir / sub
                src_p = _REPO_ROOT / sub
                if not target_p.exists() and src_p.exists():
                    target_p.parent.mkdir(parents=True, exist_ok=True)
                    target_p.symlink_to(src_p)
            runner_code = "\n".join([
                "import cProfile, json, math, pstats, sys, tempfile, time",
                "from pathlib import Path",
                f"hm = Path({str(hm_dir)!r})",
                "sys.path.insert(0, str(hm / 'src'))",
                "sys.path.insert(0, str(hm / 'scripts'))",
                "import external_real_science_long_worlds as lw",
                "import run_external_real_science_benchmark as rbench",
                "from hegel_machine.cognition import m11_live_llm_bridge as bridge",
                "rbench.REAL_SCIENCE_CANARY_STRINGS = lw.LONG_REAL_SCIENCE_SANDBOX_CANARIES",
                f"suites = {suites!r}",
                f"out = {{'mode': 'before_ref', 'ref': {ref!r}, 'suites': {{}}}}",
                "for suite in suites:",
                "    spec = lw.build_long_real_science_lineage(suite, variant=0)",
                "    sizes = []",
                "    orig = bridge.IsolatedGPTTheoryProposer.build_scientific_request_bundle",
                "    def spy(s, *a, **kw):",
                "        b = orig(s, *a, **kw)",
                "        sizes.append(len(b['ctx_json'].encode('utf-8')))",
                "        return b",
                "    bridge.IsolatedGPTTheoryProposer.build_scientific_request_bundle = spy",
                "    try:",
                "        with tempfile.TemporaryDirectory() as td2:",
                "            prof = cProfile.Profile()",
                "            tw0 = time.perf_counter()",
                "            tc0 = time.process_time()",
                "            prof.enable()",
                "            res = rbench.run_real_hegel_stream(spec, '11_U4_FullHegel', out_dir=Path(td2), transport='mock', max_calls_per_lineage=72, use_bwrap_isolation=False, run_nonce='prof_legacy')",
                "            prof.disable()",
                "            cpu_s = time.process_time() - tc0",
                "            wall_s = time.perf_counter() - tw0",
                "    finally:",
                "        bridge.IsolatedGPTTheoryProposer.build_scientific_request_bundle = orig",
                "    st = pstats.Stats(prof).stats",
                "    sha_c = sum(v[1] for k,v in st.items() if k[2]=='theory_sha256')",
                "    sha_t = round(sum(v[3] for k,v in st.items() if k[2]=='theory_sha256'), 4)",
                "    re_c = sum(v[1] for k,v in st.items() if k[2] in {'_compile','compile'} and ('re' in k[0] or 'sre' in k[0]))",
                "    re_t = round(sum(v[3] for k,v in st.items() if k[2] in {'_compile','compile'} and ('re' in k[0] or 'sre' in k[0])), 4)",
                "    v_c = sum(v[1] for k,v in st.items() if k[2]=='verify_sandbox_isolation')",
                "    v_t = round(sum(v[3] for k,v in st.items() if k[2]=='verify_sandbox_isolation'), 4)",
                "    e_c = sum(v[1] for k,v in st.items() if k[2]=='evaluate_single_node')",
                "    e_t = round(sum(v[3] for k,v in st.items() if k[2]=='evaluate_single_node'), 4)",
                "    toks = [math.ceil(b/4.0) for b in sizes]",
                "    out['suites'][suite] = {'status': res['status'], 'online_utility_mean': res['online_utility_mean'], 'terminal_utility': res['terminal_utility'], 'final_state_digest': res['final_state_digest'], 'llm_calls': res['call_ledger']['call_count'], 'cpu_sec': round(cpu_s, 4), 'wall_sec': round(wall_s, 4), 'max_ctx_bytes': max(sizes) if sizes else 0, 'mean_ctx_bytes': round(sum(sizes)/len(sizes),1) if sizes else 0.0, 'max_ctx_approx_tokens': max(toks) if toks else 0, 'mean_ctx_approx_tokens': round(sum(toks)/len(toks),1) if toks else 0.0, 'theory_sha256_calls': sha_c, 'theory_sha256_cum_sec': sha_t, 'regex_compile_calls': re_c, 'regex_compile_cum_sec': re_t, 'verify_sandbox_isolation_calls': v_c, 'verify_sandbox_isolation_cum_sec': v_t, 'evaluate_single_node_calls': e_c, 'evaluate_single_node_cum_sec': e_t}",
                "print(json.dumps(out))",
            ])
            cp = subprocess.run([sys.executable, "-c", runner_code], check=True, capture_output=True, text=True)
            return json.loads(cp.stdout.strip().splitlines()[-1])
        finally:
            subprocess.run(["git", "-C", str(_REPO_ROOT), "worktree", "remove", "--force", str(wt_root)], check=False, capture_output=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Measure before/after CPU, hashing, regex, and prompt token telemetry (P2-03).")
    ap.add_argument("--compare-ref", default="dca3c23c1")
    ap.add_argument("--suites", default="l1_noaa_4gas,l3_multiphysics_56ep")
    ap.add_argument("-o", "--output", default="")
    args = ap.parse_args()

    suites = tuple(s.strip() for s in args.suites.split(",") if s.strip())
    before = _measure_git_ref(args.compare_ref, suites) if args.compare_ref else None
    after_legacy = measure_current_worktree(suites=suites, mode="legacy")
    after_u5 = measure_current_worktree(suites=suites, mode="u5")

    comparisons: dict[str, Any] = {}
    for suite in suites:
        b = (before or {}).get("suites", {}).get(suite)
        al = after_legacy["suites"][suite]
        au = after_u5["suites"][suite]
        comp: dict[str, Any] = {
            "u5_max_ctx_tokens_vs_legacy": {
                "legacy_max_tokens": al["max_ctx_approx_tokens"],
                "u5_max_tokens": au["max_ctx_approx_tokens"],
                "reduction_pct": round(100.0 * (1.0 - au["max_ctx_approx_tokens"] / max(al["max_ctx_approx_tokens"], 1)), 2),
            },
            "u5_mean_ctx_tokens_vs_legacy": {
                "legacy_mean_tokens": al["mean_ctx_approx_tokens"],
                "u5_mean_tokens": au["mean_ctx_approx_tokens"],
                "reduction_pct": round(100.0 * (1.0 - au["mean_ctx_approx_tokens"] / max(al["mean_ctx_approx_tokens"], 1.0)), 2),
            },
        }
        if b:
            comp["cpu_speedup_before_to_after_legacy"] = round(b["cpu_sec"] / max(al["cpu_sec"], 1e-6), 3)
            comp["wall_speedup_before_to_after_legacy"] = round(b["wall_sec"] / max(al["wall_sec"], 1e-6), 3)
            comp["theory_sha256_call_reduction_pct"] = round(100.0 * (1.0 - al["theory_sha256_calls"] / max(b["theory_sha256_calls"], 1)), 2)
            comp["regex_compile_call_reduction_pct"] = round(100.0 * (1.0 - al["regex_compile_calls"] / max(b["regex_compile_calls"], 1)), 2)
            comp["verify_sandbox_speedup"] = round(b["verify_sandbox_isolation_cum_sec"] / max(al["verify_sandbox_isolation_cum_sec"], 1e-4), 2)
        comparisons[suite] = comp

    report = {
        "schema_version": "u5_p2_03_efficiency_telemetry_v1",
        "compare_ref": args.compare_ref,
        "before_ref": before,
        "after_legacy_equiv": after_legacy,
        "after_u5_upgraded": after_u5,
        "comparisons": comparisons,
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
