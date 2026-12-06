"""G0-9 High-D Fidelity, Multi-Regime Stress & Scaling Report (d = 6, 8, 12, 16, 20, 24)."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import time
import tracemalloc
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from hegel_machine.cognition.dpdt_v2_highd import HighDScopedTransportInference
from hegel_machine.cognition.dpdt_v2_kernel import EvidenceRecord


def _mk_rec(eid: str, scope: str, preds: Dict[str, bool], y: int) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=eid,
        source_group_id=f"grp:{scope}",
        scope_key=scope,
        contract_digest=f"c:{scope}:v1",
        observation_digest=f"o:{scope}:v1",
        basis_version=1,
        learning_target="candidate_exists_success",
        evidence_kind="positive_execution_witness" if y == 1 else "exhaustive_candidate_failure",
        x_key=tuple(preds[k] for k in sorted(preds)),
        predicate_values=tuple(sorted(preds.items())),
        observed_result=y,
    )


def _eval_forced_approx_suite(d: int, seeds: Sequence[int], *, noise_eta: float = 0.0, regime: str = "dense") -> Dict[str, Any]:
    """Compare forced RB-SMC against exact Kronecker reference across independent locked seeds (G0-9a..e)."""
    shared = tuple(f"s{i}" for i in range(d))
    scopes = ("A", "B", "C", "D")
    max_q_errs: List[float] = []
    max_joint_errs: List[float] = []
    max_m_errs: List[float] = []
    regrets: List[float] = []
    exc_log_odds_errs: List[float] = []
    approx_compile_ms: List[float] = []
    exact_compile_ms: List[float] = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        exact = HighDScopedTransportInference(scopes, shared, (), p_share=0.85, noise_eta=noise_eta, force_approx=False)
        approx = HighDScopedTransportInference(
            scopes, shared, (), p_share=0.85, noise_eta=noise_eta, force_approx=True, n_particles=512, seed=seed + 999
        )

        # Ground-truth Z (2 required bits) + regime-specific evidence
        true_z = {0, 1}
        if regime == "rare_exception":
            exc_bit = d - 1
        else:
            exc_bit = None

        def mkx(false_idxs: Sequence[int]) -> Dict[str, bool]:
            fs = set(false_idxs)
            return {f"s{i}": (i not in fs) for i in range(d)}

        ev = 0
        for sc in ("A", "B", "C"):
            # Positive anchor clearing non-core bits (except some left coupled)
            clear_set = [i for i in range(d) if i >= (d // 2 + 1)]
            if regime == "conflicting_sources" and sc == "C":
                # Conflicting source C requires bit 2 instead of bit 1
                clear_set = [i for i in range(d) if i >= (d // 2 + 1)]
                for r in (
                    _mk_rec(f"e{ev}", sc, mkx(clear_set), 1),
                    _mk_rec(f"e{ev+1}", sc, mkx([0, 2]), 0),
                    _mk_rec(f"e{ev+2}", sc, mkx([1]), 1),
                ):
                    exact.observe(r)
                    approx.observe(r)
                ev += 3
                continue

            pos_rec = _mk_rec(f"e{ev}", sc, mkx(clear_set), 1)
            exact.observe(pos_rec)
            approx.observe(pos_rec)
            ev += 1

            # Chain of overlapping multibit negative clauses creating dense/multimodal coupling!
            chain_len = min(d - 1, max(3, d // 2 + 1))
            for c_i in range(chain_len - 1):
                if regime == "multimodal":
                    fset = [c_i, (c_i + 1) % chain_len]
                else:
                    fset = [c_i, c_i + 1]
                y = 0
                if noise_eta > 0.0 and rng.random() < noise_eta:
                    y = 1
                rec = _mk_rec(f"e{ev}", sc, mkx(fset), y)
                exact.observe(rec)
                approx.observe(rec)
                ev += 1

        # Target scope D
        if exc_bit is not None:
            r_d0 = _mk_rec(f"e{ev}", "D", mkx([d - 2]), 1)
            r_d1 = _mk_rec(f"e{ev+1}", "D", mkx([exc_bit]), 0)
            for r in (r_d0, r_d1):
                exact.observe(r)
                approx.observe(r)
            ev += 2
        else:
            r_d0 = _mk_rec(f"e{ev}", "D", mkx([d - 1]), 1)
            exact.observe(r_d0)
            approx.observe(r_d0)
            ev += 1

        exact.compile_posterior()
        approx.compile_posterior()
        exact_compile_ms.append(exact.telemetry["last_compile_ms"])
        approx_compile_ms.append(approx.telemetry["last_compile_ms"])

        # Build test query set (all vertices for d<=6, deterministic 48-point probe sample for d>=8)
        if d <= 6:
            test_xs = [{p: bool(b) for p, b in zip(shared, bits)} for bits in itertools.product((0, 1), repeat=d)]
        else:
            test_xs = [mkx([i]) for i in range(d)] + [
                {f"s{i}": bool(rng.integers(0, 2)) for i in range(d)} for _ in range(32)
            ]

        q_err = max(abs(approx.predict_clean_prob("D", x) - exact.predict_clean_prob("D", x)) for x in test_xs)
        max_q_errs.append(q_err)

        sub = test_xs[:16]
        j_err = max(
            abs(approx.predict_joint_clean_prob("D", xu, "A", xa) - exact.predict_joint_clean_prob("D", xu, "A", xa))
            for xu in sub for xa in sub
        )
        max_joint_errs.append(j_err)

        m_err = max(
            abs(approx.posterior_sharing_prob(s, j) - exact.posterior_sharing_prob(s, j))
            for s in scopes for j in range(d)
        )
        max_m_errs.append(m_err)

        if exc_bit is not None:
            pe = min(1.0 - 1e-9, max(1e-9, exact.posterior_sharing_prob("D", exc_bit)))
            pa = min(1.0 - 1e-9, max(1e-9, approx.posterior_sharing_prob("D", exc_bit)))
            exc_log_odds_errs.append(abs(math.log(pa / (1.0 - pa)) - math.log(pe / (1.0 - pe))))

        # G0-9e Acquisition regret
        use_dom = {s: [(x, 1.0 / len(sub)) for x in sub] for s in scopes}
        wts = {"A": 0.1, "B": 0.1, "C": 0.1, "D": 0.7}
        cands = [(i, x, 1.0) for i, x in enumerate(sub)]
        ex_sc = dict(exact.score_probes_brier_covariance("D", cands, scope_weights=wts, use_domains=use_dom, mode="utility"))
        ap_sc = dict(approx.score_probes_brier_covariance("D", cands, scope_weights=wts, use_domains=use_dom, mode="utility"))
        opt_k = max(ex_sc, key=lambda k: ex_sc[k])
        ch_k = max(ap_sc, key=lambda k: ap_sc[k])
        u_opt = ex_sc[opt_k]
        reg = (u_opt - ex_sc[ch_k]) / u_opt if u_opt > 1e-5 else 0.0
        regrets.append(max(0.0, reg))

    return {
        "d": d,
        "regime": regime,
        "noise_eta": noise_eta,
        "n_seeds": len(seeds),
        "max_marginal_q_err": round(max(max_q_errs), 5),
        "max_cross_joint_err": round(max(max_joint_errs), 5),
        "max_sharing_m_err": round(max(max_m_errs), 5),
        "mean_acq_rel_regret": round(float(np.mean(regrets)), 5),
        "p95_acq_rel_regret": round(float(np.percentile(regrets, 95)), 5),
        "max_exc_log_odds_err": round(max(exc_log_odds_errs), 4) if exc_log_odds_errs else None,
        "exact_compile_p50_ms": round(float(np.percentile(exact_compile_ms, 50)), 3),
        "approx_compile_p50_ms": round(float(np.percentile(approx_compile_ms, 50)), 3),
        "approx_compile_p95_ms": round(float(np.percentile(approx_compile_ms, 95)), 3),
    }


def _eval_scaling_highd(dims: Sequence[int]) -> Dict[str, Any]:
    """Scaling stress test at d=12, 16, 20, 24 (Sparse exact-factorized vs Dense RB-SMC)."""
    out: Dict[str, Any] = {}
    for d in dims:
        shared = tuple(f"s{i}" for i in range(d))
        scopes = ("A", "B", "C", "D")
        def mkx(false_idxs: Sequence[int]) -> Dict[str, bool]:
            fs = set(false_idxs)
            return {f"s{i}": (i not in fs) for i in range(d)}

        # 1. Sparse clusters of size 4 (should route 100% E0/E1 EXACT even at d=24!)
        tracemalloc.start()
        hi_sp = HighDScopedTransportInference(scopes, shared, (), p_share=0.88, noise_eta=0.0)
        ev = 0
        for sc in ("A", "B", "C"):
            hi_sp.observe(_mk_rec(f"p{ev}", sc, mkx([i for i in range(d) if i % 4 >= 2]), 1))
            ev += 1
            for blk in range(d // 4):
                b = blk * 4
                hi_sp.observe(_mk_rec(f"n{ev}", sc, mkx([b, b + 1]), 0))
                ev += 1
        hi_sp.compile_posterior()
        probe_list = [(i, mkx([i]), 1.0) for i in range(d)]
        use_dom = {s: [(mkx([i]), 1.0 / d) for i in range(d)] for s in scopes}
        hi_sp.score_probes_brier_covariance(
            "D", probe_list, scope_weights={"A": 0.1, "B": 0.1, "C": 0.1, "D": 0.7}, use_domains=use_dom, mode="utility"
        )
        _, peak_sp = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # 2. Dense coupled chain of length d (forces RB-SMC when d > exact_global_comp_cap=10!)
        tracemalloc.start()
        hi_dn = HighDScopedTransportInference(
            scopes, shared, (), p_share=0.88, noise_eta=0.0, exact_global_comp_cap=10, exact_local_comp_cap=10, n_particles=256
        )
        ev = 0
        # Build overlapping cross-task pair clauses so global component size = d while each local component stays <= 4!
        for sc_idx, sc in enumerate(("A", "B", "C")):
            # Each task couples a staggered set of pairs -> global component spans all d vars!
            start = sc_idx % 2
            for j in range(start, d - 1, 2):
                hi_dn.observe(_mk_rec(f"dn{ev}", sc, mkx([j, j + 1]), 0))
                ev += 1
        hi_dn.compile_posterior()
        hi_dn.score_probes_brier_covariance(
            "D", probe_list, scope_weights={"A": 0.1, "B": 0.1, "C": 0.1, "D": 0.7}, use_domains=use_dom, mode="utility"
        )
        _, peak_dn = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        out[f"d{d}"] = {
            "sparse_exact": {
                "exactness": hi_sp.telemetry["inference_exactness"],
                "routes": hi_sp.telemetry["route_counts"],
                "compile_ms": hi_sp.telemetry["last_compile_ms"],
                "score_ms": hi_sp.telemetry["last_score_ms"],
                "peak_mem_kb": round(peak_sp / 1024.0, 1),
            },
            "dense_global_coupled": {
                "exactness": hi_dn.telemetry["inference_exactness"],
                "routes": hi_dn.telemetry["route_counts"],
                "compile_ms": hi_dn.telemetry["last_compile_ms"],
                "score_ms": hi_dn.telemetry["last_score_ms"],
                "ess_min": hi_dn.telemetry["last_ess_min"],
                "swarm_max_diff": hi_dn.telemetry["last_swarm_max_diff"],
                "peak_mem_kb": round(peak_dn / 1024.0, 1),
            },
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    locked_seeds = [5001, 5002, 5003, 5004, 5005, 5006]
    report = {
        "G0_9_locked_fidelity": {
            "d6_dense": _eval_forced_approx_suite(6, locked_seeds, noise_eta=0.0, regime="dense"),
            "d6_multimodal": _eval_forced_approx_suite(6, locked_seeds, noise_eta=0.0, regime="multimodal"),
            "d6_rare_exception": _eval_forced_approx_suite(6, locked_seeds, noise_eta=0.0, regime="rare_exception"),
            "d6_conflicting_sources": _eval_forced_approx_suite(6, locked_seeds, noise_eta=0.0, regime="conflicting_sources"),
            "d6_noisy_005": _eval_forced_approx_suite(6, locked_seeds, noise_eta=0.05, regime="dense"),
            "d8_dense": _eval_forced_approx_suite(8, locked_seeds[:4], noise_eta=0.0, regime="dense"),
        },
        "G0_9_highd_scaling": _eval_scaling_highd([12, 16, 20, 24]),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    out_p = Path(__file__).resolve().parents[1] / "results" / "dpdt_v2_highd_g09_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
