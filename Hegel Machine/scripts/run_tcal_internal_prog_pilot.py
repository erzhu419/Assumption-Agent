#!/usr/bin/env python3
"""Disjoint Pilot / Evaluation Runner for `TCAL_C0` & `PCST_Subspace` on Internal Native `prog`.

Compares all 8 matched `TCAL_ARMS` (`C0..C5b`) alongside frozen reference `S_SignedPrior_plus_C0`
on disjoint seed blocks (`7000..7007` for pilot — completely disjoint from Stage-3 `4000..4047`
and P1/P2 `5000..5047`!).

Fixes all Codex Tier-1 audit findings cleanly:
  - True source-world provenance (`w.world_id`) for family-grouped inner CV (never `idx // 36`!).
  - Exact symmetric archive screening timing (`offline_prep_cert_ms + offline_prep_check_ms`) AND
    probe-excluded `online_wall_ms` matching `P1P2Agent.run_world` identically.
  - Canonical `_PROG_PROOF_KINDS` proof-kind mapping (matching `_proof_kind_vec("prog", verdict)`).
  - Order-invariant deterministic arm seeds via `zlib.crc32(arm)` (never list index!).
  - Honest separation of `offline_exhaustive_soundness_conflicts` vs `online_admitted_conflicts`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

import numpy as np

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from hegel_machine.cognition.dir_a_continual_policy import (
    FamilyAdapter,
    Step1LoggedTransition,
    _PROG_PROOF_KINDS,
    verify_step1_archive_contract,
)
from hegel_machine.cognition.dpdt_v2_native_prog_stage3 import (
    ALL_STAGE3_REGIMES,
    generate_stage3_native_prog_stream,
)
from hegel_machine.cognition.dpdt_v2_p1_p2_attribution import (
    P1P2Agent,
    _step1_target_weight,
)
from hegel_machine.cognition.tcal_c0_engine import (
    TCAL_ARMS,
    build_tcal_policy,
)


def _canonical_prog_proof_idx(verdict: Any) -> int:
    """Map native `prog` verdict into exact canonical `_PROG_PROOF_KINDS` index (matching `_proof_kind_vec`)."""
    if not verdict.is_refuted:
        return -1
    pk = str(getattr(verdict, "proof_kind", ""))
    for i, k in enumerate(_PROG_PROOF_KINDS):
        if pk == k or (k == "ob_abs" and pk.startswith("ob_")):
            return i
    return len(_PROG_PROOF_KINDS)  # fallback "unmapped_other" bucket if an unknown kind ever appears


def _collect_offline_with_world_ids(
    adapter: FamilyAdapter,
    offline_worlds: Sequence[Any],
    *,
    budget_per_step: int = 36,
    seed: int = 0,
) -> Tuple[List[Step1LoggedTransition], List[str], Dict[str, Any]]:
    """Collect exact Step-1 offline transitions WITH true source-world provenance (`w.world_id`).

    Uses the exact same RNG draw order and exhaustive offline soundness check as
    `collect_step1_offline_archive(..., corrupt_mode="none")`, while returning per-row `world_ids`
    and exact `offline_prep_cert_ms + offline_prep_check_ms` screening cost.
    """
    rng = np.random.default_rng(seed)
    screener = adapter.build_screener()
    logs: List[Step1LoggedTransition] = []
    world_ids: List[str] = []
    off_inc_verif = 0
    off_cand_verif = 0
    off_soundness_conflicts = 0
    t_prep0 = time.perf_counter()

    for w in offline_worlds:
        state = adapter.new_state()
        for batch in w.batches:
            had_ex, reused = adapter.check_reuse_and_append(state, batch)
            if had_ex:
                off_inc_verif += 1
            if reused:
                continue

            ctx = adapter.extract_ctx(state, batch)
            elig = [a for a in adapter.all_actions if adapter.is_eligible(state, batch, a)]
            if not elig:
                continue
            perm = rng.permutation(len(elig))
            selected = [elig[i] for i in perm[: min(budget_per_step, len(elig))]]

            verdicts_sel = screener.screen_candidates(
                state, batch, selected, digest_fn=lambda a: a.digest, contract_version=batch.contract_version
            )
            best_res = None
            for cand in selected:
                verdict = verdicts_sel[cand]
                res = adapter.evaluate_gate(state, batch, cand)
                off_cand_verif += res.verify_calls
                if verdict.is_refuted and res.gate_passed:
                    off_soundness_conflicts += 1
                    raise AssertionError(
                        f"SOUNDNESS VIOLATION in offline archive! {w.world_id} {batch.obs_id} {cand} {verdict}"
                    )
                logs.append(
                    Step1LoggedTransition(
                        ctx=ctx,
                        action=cand,
                        verdict=verdict,
                        gate_passed=res.gate_passed,
                        fail_reason=res.fail_reason,
                        objective_j=res.objective_j,
                        verify_calls=res.verify_calls,
                    )
                )
                world_ids.append(str(w.world_id))
                if res.gate_passed and (best_res is None or res.objective_j < best_res.objective_j):
                    best_res = res

            if best_res is not None and best_res.proposed_state is not None:
                state = best_res.proposed_state

    verify_step1_archive_contract(adapter, logs)
    prep_ms = (time.perf_counter() - t_prep0) * 1e3
    cert_ms = float(screener.costs.cert_cpu_us) / 1e3
    check_ms = float(screener.costs.proof_check_cpu_us) / 1e3
    stats_out = {
        "offline_incumbent_verif_calls": int(off_inc_verif),
        "offline_cand_verif_calls": int(off_cand_verif),
        "offline_prep_cert_ms": cert_ms,
        "offline_prep_check_ms": check_ms,
        "archive_screen_ms": cert_ms + check_ms,
        "offline_source_collection_ms": float(prep_ms),
        "offline_exhaustive_soundness_conflicts": int(off_soundness_conflicts),
        "n_total_rows": len(logs),
        "n_refuted_rows": sum(1 for tr in logs if tr.verdict.is_refuted),
        "n_unrefuted_rows": sum(1 for tr in logs if not tr.verdict.is_refuted),
        "n_pass_rows": sum(1 for tr in logs if tr.gate_passed),
        "n_source_worlds": len(set(world_ids)),
    }
    return logs, world_ids, stats_out


def _deterministic_arm_seed(block_seed: int, arm: str) -> int:
    """Order-invariant deterministic seed derived from `(block_seed, arm_name)` (independent of `--arms` order!)."""
    return int(block_seed) * 100003 + int(zlib.crc32(arm.encode("utf-8")) % 100000)


def _run_tcal_arm_on_regime(
    adapter: FamilyAdapter,
    arm: str,
    logs: Sequence[Step1LoggedTransition],
    world_ids: Sequence[str],
    arch_screen_ms: float,
    off_soundness_conflicts: int,
    on_worlds: Sequence[Any],
    budget: int,
    seed: int,
) -> Dict[str, Any]:
    if arm == "S_SignedPrior_plus_C0":
        ag = P1P2Agent(adapter, arm, seed=seed)
        ag.ingest_offline_logs(list(logs), archive_screen_ms=arch_screen_ms)
        hps, lps, vcalls, ret_v = [], [], [], 0
        for w in on_worlds:
            wr = ag.run_world(w, budget_per_step=budget, compute_oracle_rescue=False)
            hps.append(wr["hp"])
            lps.append(wr["lp"])
            vcalls.append(wr["verif_calls"])
            ret_v += wr["retention_violations"]
        total_wall_ms = ag.archive_ingest_ms + ag.online_wall_ms
        acc_on = ag.cert_screen_wall_ms + ag.rank_train_ms + ag.rank1_update_ms + ag.verif_ms + ag.retention_audit_ms
        return {
            "mean_hp": float(np.mean(hps)),
            "mean_lp": float(np.mean(lps)),
            "sum_verif_calls": int(sum(vcalls)),
            "total_wall_ms": float(total_wall_ms),
            "archive_ingest_ms": float(ag.archive_ingest_ms),
            "cert_screen_wall_ms": float(ag.cert_screen_wall_ms),
            "rank_train_ms": float(ag.rank_train_ms),
            "rank1_update_ms": float(ag.rank1_update_ms),
            "verif_ms": float(ag.verif_ms),
            "retention_audit_ms": float(ag.retention_audit_ms),
            "other_overhead_ms": float(max(0.0, ag.online_wall_ms - acc_on)),
            "offline_exhaustive_soundness_conflicts": int(off_soundness_conflicts),
            "online_admitted_conflicts": int(ag.soundness_conflicts),
            "retention_violations": int(ret_v),
            "diagnostics": {"arm": arm, "n_source_worlds": len(set(world_ids))},
        }

    # Construct screener BEFORE ingest timer (matches P1P2Agent.__init__ boundary identically!)
    screener = adapter.build_screener()

    # Collect offline design matrices cleanly (base features ONLY; canonical proof_kind & true world_id separately!)
    t_arch0 = time.perf_counter()
    X_list, y_bin_list, y_reg_list, w_list, ref_list, pk_list = [], [], [], [], [], []
    for tr in logs:
        X_list.append(adapter.base_features(tr.ctx, tr.action))
        yr, wt = _step1_target_weight(tr.gate_passed, tr.objective_j, tr.verify_calls, is_offline=True)
        y_bin_list.append(1.0 if tr.gate_passed else 0.0)
        y_reg_list.append(yr)
        w_list.append(wt)
        ref_list.append(bool(tr.verdict.is_refuted))
        pk_list.append(_canonical_prog_proof_idx(tr.verdict))

    n_pk = len(_PROG_PROOF_KINDS) + 1
    pol = build_tcal_policy(arm, adapter.base_feat_dim, n_pk, seed=seed)
    diag = pol.fit_archive(
        np.asarray(X_list, dtype=np.float64),
        np.asarray(y_bin_list, dtype=np.float64),
        np.asarray(w_list, dtype=np.float64),
        np.asarray(ref_list, dtype=bool),
        np.asarray(pk_list, dtype=np.int64),
        family_ids=list(world_ids),
        y_reg=np.asarray(y_reg_list, dtype=np.float64),
    )
    diag["n_source_worlds"] = len(set(world_ids))
    diag["canonical_proof_kinds"] = list(_PROG_PROOF_KINDS)
    arch_ingest_ms = arch_screen_ms + (time.perf_counter() - t_arch0) * 1e3

    cert_ms = rank_ms = verif_ms = ret_ms = online_wall_ms = 0.0
    online_admitted_conflicts = 0
    ret_v = 0
    hps, lps, vcalls = [], [], []

    for world in on_worlds:
        t_w0 = time.perf_counter()
        state = adapter.new_state()
        cand_verif = inc_verif = step_ret = 0
        for batch in world.batches:
            tv0 = time.perf_counter()
            had_ex, reused = adapter.check_reuse_and_append(state, batch)
            verif_ms += (time.perf_counter() - tv0) * 1e3
            if had_ex:
                inc_verif += 1
            if reused:
                ta0 = time.perf_counter()
                step_ret += adapter.audit_retention(state)
                ret_ms += (time.perf_counter() - ta0) * 1e3
                continue

            ctx = adapter.extract_ctx(state, batch)
            elig = [a for a in adapter.all_actions if adapter.is_eligible(state, batch, a)]
            if not elig:
                continue

            ts0 = time.perf_counter()
            batch_v = screener.screen_candidates(
                state, batch, elig, digest_fn=lambda a: a.digest, contract_version=batch.contract_version
            )
            cert_ms += (time.perf_counter() - ts0) * 1e3

            pool = [c for c in elig if not batch_v[c].is_refuted]
            if not pool:
                continue

            tr0 = time.perf_counter()
            fmat = np.asarray([adapter.base_features(ctx, c) for c in pool], dtype=np.float64)
            ck_keys = [adapter.complexity_key(c) for c in pool]
            scores = pol.score_base(fmat)
            order = sorted(
                range(len(pool)),
                key=lambda i: (float(scores[i]), -ck_keys[i][0], -ck_keys[i][1]),
                reverse=True,
            )
            rank_ms += (time.perf_counter() - tr0) * 1e3

            best_res = None
            obs_x, obs_yb, obs_yr, obs_w = [], [], [], []
            for trial_i, chosen_idx in enumerate(order[:budget]):
                cand = pool[chosen_idx]
                tv1 = time.perf_counter()
                res = adapter.evaluate_gate(state, batch, cand)
                verif_ms += (time.perf_counter() - tv1) * 1e3
                cand_verif += res.verify_calls
                if batch_v[cand].is_refuted and res.gate_passed:
                    online_admitted_conflicts += 1
                    raise AssertionError(f"SOUNDNESS CONFLICT: {world.world_id}|{batch.obs_id}")
                yr, wt = _step1_target_weight(res.gate_passed, res.objective_j, res.verify_calls, is_offline=False)
                obs_x.append(fmat[chosen_idx])
                obs_yb.append(1.0 if res.gate_passed else 0.0)
                obs_yr.append(yr)
                obs_w.append(wt)
                if res.gate_passed:
                    if best_res is None or res.objective_j < best_res.objective_j:
                        best_res = res
                    if (trial_i + 1) >= 3 and adapter.early_stop_pass(best_res, batch):
                        break

            tu0 = time.perf_counter()
            if obs_x:
                y_upd = np.asarray(obs_yr if arm == "C0_MSE_B01" else obs_yb, dtype=np.float64)
                pol.update_online_batch(np.asarray(obs_x, dtype=np.float64), y_upd, np.asarray(obs_w, dtype=np.float64))
            rank_ms += (time.perf_counter() - tu0) * 1e3

            if best_res is not None and best_res.proposed_state is not None:
                state = best_res.proposed_state

            ta1 = time.perf_counter()
            step_ret += adapter.audit_retention(state)
            ret_ms += (time.perf_counter() - ta1) * 1e3

        ta_end = time.perf_counter()
        step_ret += adapter.audit_retention(state)
        ret_ms += (time.perf_counter() - ta_end) * 1e3
        # Stop online_wall_ms STRICTLY BEFORE held-out probe evaluation (matches P1P2Agent.run_world identically!)
        online_wall_ms += (time.perf_counter() - t_w0) * 1e3

        hp, lp = adapter.evaluate_probes(state, world)
        hps.append(hp)
        lps.append(lp)
        vcalls.append(cand_verif + inc_verif)
        ret_v += step_ret

    total_wall_ms = arch_ingest_ms + online_wall_ms
    acc_on = cert_ms + rank_ms + verif_ms + ret_ms
    return {
        "mean_hp": float(np.mean(hps)),
        "mean_lp": float(np.mean(lps)),
        "sum_verif_calls": int(sum(vcalls)),
        "total_wall_ms": float(total_wall_ms),
        "archive_ingest_ms": float(arch_ingest_ms),
        "cert_screen_wall_ms": float(cert_ms),
        "rank_train_ms": float(rank_ms),
        "rank1_update_ms": 0.0,
        "verif_ms": float(verif_ms),
        "retention_audit_ms": float(ret_ms),
        "other_overhead_ms": float(max(0.0, online_wall_ms - acc_on)),
        "offline_exhaustive_soundness_conflicts": int(off_soundness_conflicts),
        "online_admitted_conflicts": int(online_admitted_conflicts),
        "retention_violations": int(ret_v),
        "diagnostics": diag,
    }


def _parse_seeds(spec: str) -> List[int]:
    if ".." in spec:
        a, b = spec.split("..", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run TCAL_C0 / PCST_Subspace internal prog study")
    ap.add_argument("--seeds", type=str, default="7000..7007")
    ap.add_argument("--regimes", type=str, default=",".join(ALL_STAGE3_REGIMES))
    ap.add_argument("--arms", type=str, default=",".join(list(TCAL_ARMS) + ["S_SignedPrior_plus_C0"]))
    ap.add_argument("--n-off", type=int, default=6)
    ap.add_argument("--n-on", type=int, default=6)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    seeds = _parse_seeds(args.seeds)
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    adapter = FamilyAdapter("prog")
    t0 = time.perf_counter()
    blocks: List[Dict[str, Any]] = []
    tot_off_conf = tot_on_conf = tot_ret = 0

    for sd in seeds:
        blk: Dict[str, Any] = {"block_seed": sd, "regimes": {}}
        for reg in regimes:
            off_w, on_w, bud = generate_stage3_native_prog_stream(sd, reg, n_off=args.n_off, n_on=args.n_on)
            assert {adapter.world_observation_digest(w) for w in off_w}.isdisjoint(
                {adapter.world_observation_digest(w) for w in on_w}
            )
            logs, world_ids, off_stats = _collect_offline_with_world_ids(
                adapter, off_w, budget_per_step=36, seed=sd * 131 + ALL_STAGE3_REGIMES.index(reg)
            )
            arch_ms = float(off_stats["archive_screen_ms"])
            off_conf = int(off_stats["offline_exhaustive_soundness_conflicts"])

            reg_out: Dict[str, Any] = {}
            for arm in arms:
                arm_seed = _deterministic_arm_seed(sd, arm)
                res = _run_tcal_arm_on_regime(
                    adapter, arm, logs, world_ids, arch_ms, off_conf, on_w, bud, seed=arm_seed
                )
                reg_out[arm] = res
                tot_off_conf += off_conf
                tot_on_conf += res["online_admitted_conflicts"]
                tot_ret += res["retention_violations"]
            blk["regimes"][reg] = reg_out
        blocks.append(blk)

    summary: Dict[str, Any] = {}
    for arm in arms:
        block_hps = [
            float(np.mean([b["regimes"][r][arm]["mean_hp"] for r in regimes])) for b in blocks
        ]
        block_ms = [
            float(np.mean([b["regimes"][r][arm]["total_wall_ms"] for r in regimes])) for b in blocks
        ]
        summary[arm] = {
            "macro_mean_hp": float(np.mean(block_hps)),
            "macro_sd_hp": float(np.std(block_hps, ddof=1)) if len(block_hps) > 1 else 0.0,
            "mean_wall_ms": float(np.mean(block_ms)),
            "block_hps": block_hps,
        }

    payload = {
        "seeds": seeds,
        "regimes": regimes,
        "arms": arms,
        "elapsed_sec": float(time.perf_counter() - t0),
        "offline_exhaustive_soundness_conflicts": int(tot_off_conf),
        "online_admitted_conflicts": int(tot_on_conf),
        "soundness_note": "Offline exhaustive check verifies selected refuted actions directly; online C0 pre-filters refuted candidates before gate evaluation.",
        "retention_violations": int(tot_ret),
        "summary": summary,
        "blocks": blocks,
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        txt = json.dumps(payload, indent=2)
        out_p.write_text(txt, encoding="utf-8")
        print(f"WROTE {out_p} sha256={hashlib.sha256(txt.encode('utf-8')).hexdigest()}")
    print(json.dumps({
        "elapsed_sec": payload["elapsed_sec"],
        "offline_exhaustive_soundness_conflicts": tot_off_conf,
        "online_admitted_conflicts": tot_on_conf,
        "retention_violations": tot_ret,
        "summary": {k: {"hp": round(v["macro_mean_hp"], 4), "ms": round(v["mean_wall_ms"], 1)} for k, v in summary.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
