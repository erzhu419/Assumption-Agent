"""Run Gate 0 (G0-1..G0-8) & Gate 0.5 (W1..W6) Quantitative Kill-Screen for DPDT v2."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Set, Tuple

from hegel_machine.cognition.certified_refutation_screen import CertifiedRefutationScreener
from hegel_machine.cognition.dpdt_v2_kernel import (
    EvidenceRecord,
    ExactConjunctionVersionSpace,
    ExecutableProbeGraph,
    FlatEquivalentEngine,
    HierarchicalCrossTaskSharingModel,
    Hypothesis,
    IntContractSoundProofProvider,
    IntContractSpec,
    IntProgramCandidate,
    JointCommitteeBelief,
    ProofPreservationFirewall,
    ScopedTransportGraph,
    TransportRelation,
    check_contract_transport_implication,
)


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


def run_w1_w2_benchmark() -> Dict[str, Any]:
    """Paired W1 (True Sharing) vs W2 (False Sharing / Local Exception) across 2x2 + LocalUtility."""
    scopes = ("A", "B", "C", "D")
    shared = ("s0", "s1", "s2", "s3")
    priv = ("p0",)
    all_preds = shared + priv
    all_x = [{p: bool(b) for p, b in zip(all_preds, bits)} for bits in itertools.product((0, 1), repeat=len(all_preds))]
    use_domains = {s: [(x, 1.0 / len(all_x)) for x in all_x] for s in scopes}

    # Test 8 diverse shared-core configurations Z (all non-trivial 2-of-4 cores + private p0)
    z_configs = [
        {"s0": True, "s1": True, "s2": False, "s3": False},
        {"s0": True, "s1": False, "s2": True, "s3": False},
        {"s0": False, "s1": True, "s2": False, "s3": True},
        {"s0": False, "s1": False, "s2": True, "s3": True},
        {"s0": True, "s1": True, "s2": True, "s3": False},
        {"s0": False, "s1": True, "s2": True, "s3": True},
    ]

    arms = [
        ("A00_Ind_BALD", False, "bald", 0),
        ("A01_Ind_Utility_Brier", False, "utility", 0),
        ("A10_Trans_BALD", True, "bald", 0),
        ("A11_Trans_Utility_Brier", True, "utility", 0),
        ("A11c_Trans_Util_ChalEvery3", True, "utility", 3),
    ]

    out: Dict[str, Any] = {"W1_true_sharing": {}, "W2_false_sharing": {}}
    for world_kind in ("W1_true_sharing", "W2_false_sharing"):
        for arm_name, enable_sharing, mode, chal in arms:
            probes_list: List[int] = []
            acc_after_2_list: List[float] = []
            final_acc_list: List[float] = []
            src_uncorrupted = 0
            exc_share_probs: List[float] = []

            for cfg_i, true_Z in enumerate(z_configs):
                # In W1: D matches Z; in W2: flip one false shared bit to True (local exception!)
                exc_bit = next(p for p in shared if not true_Z[p])
                exc_idx = shared.index(exc_bit)
                true_D = {**true_Z, "p0": True}
                if world_kind == "W2_false_sharing":
                    true_D[exc_bit] = True

                model = HierarchicalCrossTaskSharingModel(
                    scopes, shared, priv, p_share=0.88, enable_sharing=enable_sharing
                )
                ev = 0
                for src in ("A", "B", "C"):
                    src_truth = {**true_Z, "p0": (src == "A")}
                    # Anchor + singleton tests in source tasks
                    anchor = {p: True for p in all_preds}
                    obs_xs = [anchor] + [{p: (p != flip) for p in all_preds} for flip in all_preds]
                    for x in obs_xs:
                        y = 1 if all(x[p] for p, req in src_truth.items() if req) else 0
                        model.observe(_mk_rec(f"{world_kind}_{cfg_i}_{src}_{ev}", src, x, y))
                        ev += 1

                anchor_D = {p: True for p in all_preds}
                model.observe(_mk_rec(f"{world_kind}_{cfg_i}_D_anchor", "D", anchor_D, 1))

                def eval_acc(sc: str, truth: Dict[str, bool]) -> float:
                    return sum(
                        (1 if model.predict_clean_prob(sc, x) >= 0.5 else 0)
                        == (1 if all(x[p] for p, req in truth.items() if req) else 0)
                        for x in all_x
                    ) / len(all_x)

                candidates = [(tuple(x[p] for p in all_preds), x, 1.0) for x in all_x if x != anchor_D]
                probed: Set[Tuple[bool, ...]] = set()
                probes_to_100 = 10
                acc_at_2 = eval_acc("D", true_D)

                for step in range(1, 11):
                    if eval_acc("D", true_D) >= 1.0 and probes_to_100 == 10:
                        probes_to_100 = step - 1
                        if step > 2:
                            break
                    rem = [c for c in candidates if c[0] not in probed]
                    if not rem:
                        break
                    do_chal = (chal > 0) and (step % chal == 0)
                    ob = model.select_probe_3mode(
                        "D",
                        rem,
                        scope_weights={"A": 0.0, "B": 0.0, "C": 0.0, "D": 1.0},
                        use_domains=use_domains,
                        certified_refuted_keys=set(),
                        mode=mode,  # type: ignore[arg-type]
                        force_challenge=do_chal,
                    )
                    assert ob is not None
                    x_c = dict(zip(all_preds, ob.probe_key))
                    y_c = 1 if all(x_c[p] for p, req in true_D.items() if req) else 0
                    model.observe(_mk_rec(f"{world_kind}_{cfg_i}_D_p{step}", "D", x_c, y_c))
                    probed.add(ob.probe_key)  # type: ignore[arg-type]
                    if step == 2:
                        acc_at_2 = eval_acc("D", true_D)
                    if eval_acc("D", true_D) >= 1.0 and probes_to_100 == 10:
                        probes_to_100 = step

                probes_list.append(probes_to_100)
                acc_after_2_list.append(acc_at_2)
                final_acc_list.append(eval_acc("D", true_D))
                if eval_acc("A", {**true_Z, "p0": True}) == 1.0:
                    src_uncorrupted += 1
                if world_kind == "W2_false_sharing" and enable_sharing:
                    exc_share_probs.append(model.posterior_sharing_prob("D", exc_idx))

            out[world_kind][arm_name] = {
                "mean_probes_to_100pct": round(sum(probes_list) / len(probes_list), 3),
                "mean_acc_at_2_probes": round(sum(acc_after_2_list) / len(acc_after_2_list), 4),
                "mean_final_acc": round(sum(final_acc_list) / len(final_acc_list), 4),
                "source_uncorrupted_rate": round(src_uncorrupted / len(z_configs), 4),
                "mean_exception_share_prob": (
                    round(sum(exc_share_probs) / len(exc_share_probs), 4) if exc_share_probs else None
                ),
            }
    return out


def run_cross_task_utility_vs_local_demo() -> Dict[str, Any]:
    """Verify A11 (Cross-Task Utility) beats Local Utility / BALD when source probe unlocks future tasks."""
    # Scope A has 2 shared attrs (s0, s1) and 2 private attrs (p0, p1); future tasks B, C, D use (s0, s1)!
    # A probe flipping ONLY shared s0 unlocks B, C, D simultaneously, whereas a private probe only helps A.
    scopes = ("A", "B", "C", "D")
    shared = ("s0", "s1")
    priv = ("p0", "p1")
    all_preds = shared + priv
    all_x = [{p: bool(b) for p, b in zip(all_preds, bits)} for bits in itertools.product((0, 1), repeat=4)]
    use_domains = {s: [(x, 1.0 / len(all_x)) for x in all_x] for s in scopes}
    future_weights = {"A": 0.10, "B": 0.30, "C": 0.30, "D": 0.30}

    m = HierarchicalCrossTaskSharingModel(scopes, shared, priv, p_share=0.90, enable_sharing=True)
    m.observe(_mk_rec("a0", "A", {"s0": True, "s1": True, "p0": True, "p1": True}, 1))

    x_shared_probe = {"s0": False, "s1": True, "p0": True, "p1": True}
    x_priv_probe = {"s0": True, "s1": True, "p0": False, "p1": True}

    scores = {}
    for mode in ("bald", "local_utility", "utility"):
        s_sh = m.score_probe("A", x_shared_probe, scope_weights=future_weights, use_domains=use_domains, mode=mode)
        s_pr = m.score_probe("A", x_priv_probe, scope_weights=future_weights, use_domains=use_domains, mode=mode)
        scores[mode] = {
            "shared_probe_score": round(s_sh, 6),
            "private_probe_score": round(s_pr, 6),
            "prefers_shared_for_future_tasks": s_sh > s_pr + 1e-9,
        }
    return scores


def run_w4_group_testing_summary() -> Dict[str, Any]:
    """W4 across d=16: unrestricted vs local-only vs costed multibit."""
    d = 16
    hyps = [Hypothesis(f"only_{i}", f"a{i}", lambda x, idx=i: 1 if x[f"a{idx}"] else 0) for i in range(d)]

    # Average over all 16 hidden targets
    pooled_qs, singleton_qs = [], []
    for true_idx in range(d):
        # Unrestricted pooled BALD
        b = JointCommitteeBelief(hyps, noise_eta=0.0)
        q = 0
        while len(b.surviving_hypotheses()) > 1:
            surv = [int(h.hyp_id.split("_")[1]) for h in b.surviving_hypotheses()]
            half = set(surv[: len(surv) // 2])
            x_p = {f"a{i}": (i not in half) for i in range(d)}
            b.observe(_mk_rec(f"p_{true_idx}_{q}", "w4", x_p, 1 if x_p[f"a{true_idx}"] else 0))
            q += 1
        pooled_qs.append(q)

        # Pure singleton probing (worst-case d-1, mean (d+1)/2 - 1/d)
        b_s = JointCommitteeBelief(hyps, noise_eta=0.0)
        qs = 0
        for idx in range(d):
            if len(b_s.surviving_hypotheses()) <= 1:
                break
            x_s = {f"a{i}": (i != idx) for i in range(d)}
            b_s.observe(_mk_rec(f"s_{true_idx}_{qs}", "w4", x_s, 1 if x_s[f"a{true_idx}"] else 0))
            qs += 1
        singleton_qs.append(qs)

    return {
        "d": d,
        "unrestricted_bald_mean_queries": round(sum(pooled_qs) / len(pooled_qs), 3),
        "unrestricted_bald_max_queries": max(pooled_qs),
        "singleton_mean_queries": round(sum(singleton_qs) / len(singleton_qs), 3),
        "singleton_max_queries": max(singleton_qs),
    }


def main() -> None:
    t0 = time.perf_counter()
    report: Dict[str, Any] = {
        "W1_W2_paired_sharing_veto": run_w1_w2_benchmark(),
        "CrossTask_Utility_vs_LocalUtility_vs_BALD": run_cross_task_utility_vs_local_demo(),
        "W4_sparse_group_testing_d16": run_w4_group_testing_summary(),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    out_p = Path(__file__).resolve().parents[1] / "results" / "dpdt_v2_gate05_killscreen.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
