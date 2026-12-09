"""
Round 7B Clock 12-30 Min: Paired Byte-for-Byte Fork Tournament (`64` Continuation Calls).

Executes `6.2 Astra Pro`'s exact Round 7B paired-fork design:
- Loads the 4 frozen qualifying naturally occurring unresolved first drafts (2 from
  `IR_sup_range_consistent_impl` switching Regime A vs B + 2 from `MA_sup_any_set` switching Regime A vs B).
- Runs 2 paired continuations per draft (`8` each = `40` calls) for the 5 Primary Arms:
    `Bidirectional_Full`, `Fixed_D1_Unconditional`, `Fixed_Alt_Repair`, `Strong_Static`, `Flat_Local_CEX`.
- Runs 1 paired continuation per draft (`4` each = `24` calls) for the 6 Secondary Ablation Arms:
    `Forward_Only`, `Best_of_2`, `Target_Only`, `Shuffled_Donor`, `Mask_Return`, `Matched_Systems_Agent`.
- Counterbalances account assignment & execution order across arms/drafts (`<= 1` active call per
  canonical account via cross-process `flock`), with manifest-bound JSONL resume!
- Evaluates the exact `6.2 Astra Pro` Source Investment Gate:
    * `>= +2` net additional whole-root solves out of 8 paired continuations vs EACH of
      `Fixed_D1_Unconditional`, `Fixed_Alt_Repair`, `Strong_Static`, `Flat_Local_CEX`,
    * Strict win over `Strong_Static` in EACH project (IronKV AND Allocator),
    * No worse paired PAR2 than each primary comparator,
    * Net win over `Target_Only`, `Shuffled_Donor`, `Mask_Return` on their 4 matched continuations (draw 1),
    * Zero invalid hard vetoes + verified causal trace in each project!
"""

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Optional

WORKTREE = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-dual-tree-cliff")
sys.path.insert(0, str(WORKTREE))

from dual_tree_verus.evaluator import TASKS_META
from dual_tree_verus.r7b_engine import (
    ALL_R7B_ARMS,
    R7B_PRIMARY_ARMS,
    R7B_SECONDARY_ARMS,
    run_r7b_paired_continuation,
)
from dual_tree_verus.run_clock12_30 import (
    _account_lock_path,
    append_jsonl_locked,
    canonicalize_unique_accounts,
)

DEFAULT_OUT_DIR = WORKTREE / "workflow/03_diagnosis/batch_009_proto9_verus_r7b_paired_fork_source/evidence"
REQUIRED_KEYS = ("complete", "run_manifest_sha256", "arm", "task", "project", "draft_id", "draw_idx", "accepted", "paired_par2_sec", "causal_trace")


def compute_r7b_manifest_sha256(forks_path: Path, model: str, effort: str, service_tier: str, cap_sec: float) -> str:
    pkg = WORKTREE / "dual_tree_verus"
    pinned = {}
    for rel in (
        "evaluator.py",
        "docking_engine.py",
        "r7b_engine.py",
        "run_r7b_clock12_30.py",
        "tminus_proofs/tminus_lost_information_cliff.rs",
        "tminus_proofs/tminus_allocator_dual_cliffs.rs",
    ):
        fp = pkg / rel
        pinned[rel] = hashlib.sha256(fp.read_bytes()).hexdigest() if fp.exists() else "MISSING"
    for name in sorted(TASKS_META.keys()):
        tf = TASKS_META[name]["task_file"]
        rf = TASKS_META[name]["ref_file"]
        pinned[f"task:{name}"] = hashlib.sha256(tf.read_bytes()).hexdigest() if tf.exists() else "MISSING"
        pinned[f"ref:{name}"] = hashlib.sha256(rf.read_bytes()).hexdigest() if rf.exists() else "MISSING"
    pinned["forks_file"] = hashlib.sha256(forks_path.read_bytes()).hexdigest() if forks_path.exists() else "MISSING"
    payload = json.dumps(
        {"model": model, "effort": effort, "service_tier": service_tier, "cap_sec": round(float(cap_sec), 3), "pinned": pinned},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_r7b_row(row: object, expected_manifest: Optional[str] = None) -> bool:
    if not isinstance(row, dict) or not all(k in row for k in REQUIRED_KEYS):
        return False
    if row.get("complete") is not True:
        return False
    if "worker_error" in row or row.get("launch_error"):
        return False
    rej = row.get("reject_reason") or ""
    if isinstance(rej, str) and ("CODEX_OS_ERROR" in rej or "MISSING_AUTH_JSON" in rej):
        return False
    # Require an actual dispatched continuation proposal call (blocks synthetic/worker-error zero-dispatch rows!)
    psec = row.get("proposal_sec")
    if not isinstance(psec, (int, float)) or isinstance(psec, bool) or psec <= 0.0:
        return False
    if expected_manifest is not None and row.get("run_manifest_sha256") != expected_manifest:
        return False
    if not isinstance(row.get("arm"), str) or row["arm"] not in ALL_R7B_ARMS:
        return False
    if not isinstance(row.get("draft_id"), str) or not isinstance(row.get("draw_idx"), int) or isinstance(row.get("draw_idx"), bool):
        return False
    if not isinstance(row.get("accepted"), bool):
        return False
    par2 = row.get("paired_par2_sec")
    if not isinstance(par2, (int, float)) or isinstance(par2, bool) or par2 < 0:
        return False
    if row["accepted"] and (row.get("within_cap") is False or int(row.get("verified", 1)) < 1 or par2 <= 0.0):
        return False
    return True


def load_r7b_completed(jsonl_path: Path, expected_manifest: Optional[str] = None) -> dict[tuple[str, str, int], dict]:
    done: dict[tuple[str, str, int], dict] = {}
    if not jsonl_path.exists():
        return done
    for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if validate_r7b_row(row, expected_manifest=expected_manifest):
            done[(row["arm"], row["draft_id"], row["draw_idx"])] = row
    return done


def summarize_r7b_tournament(rows: list[dict], fork_ids: list[str], total_wall_sec: float) -> dict:
    dedup: dict[tuple[str, str, int], dict] = {}
    for r in rows:
        if validate_r7b_row(r, expected_manifest=None):
            dedup[(r["arm"], r["draft_id"], r["draw_idx"])] = r

    arm_stats = {}
    for arm in ALL_R7B_ARMS:
        expected_draws = 2 if arm in R7B_PRIMARY_ARMS else 1
        arm_rows = [dedup[(arm, fid, d)] for fid in fork_ids for d in range(1, expected_draws + 1) if (arm, fid, d) in dedup]
        solves_all = sum(1 for r in arm_rows if r["accepted"])
        solves_draw1 = sum(1 for r in arm_rows if r["draw_idx"] == 1 and r["accepted"])
        solves_by_proj = {
            "IronKV": sum(1 for r in arm_rows if r["project"] == "IronKV" and r["accepted"]),
            "Allocator": sum(1 for r in arm_rows if r["project"] == "Allocator" and r["accepted"]),
        }
        sum_par2_all = round(sum(float(r["paired_par2_sec"]) for r in arm_rows), 4)
        sum_par2_draw1 = round(sum(float(r["paired_par2_sec"]) for r in arm_rows if r["draw_idx"] == 1), 4)
        invalid_vetoes = sum(1 for r in arm_rows if r["causal_trace"].get("invalid_hard_veto"))
        traced_projects = sorted({
            r["project"] for r in arm_rows
            if r["accepted"]
            and r["causal_trace"].get("tplus_to_tminus_triggered")
            and r["causal_trace"].get("tminus_to_tplus_changed_prompt")
        })
        arm_stats[arm] = {
            "tier": "primary_8" if arm in R7B_PRIMARY_ARMS else "secondary_4",
            "completed": len(arm_rows),
            "expected": len(fork_ids) * expected_draws,
            "solves_all": solves_all,
            "solves_draw1": solves_draw1,
            "solves_by_project": solves_by_proj,
            "sum_par2_all": sum_par2_all,
            "sum_par2_draw1": sum_par2_draw1,
            "invalid_hard_vetoes": invalid_vetoes,
            "traced_repair_projects": traced_projects,
        }

    total_expected = len(fork_ids) * (len(R7B_PRIMARY_ARMS) * 2 + len(R7B_SECONDARY_ARMS) * 1)
    matrix_complete = (len(fork_ids) == 4) and all(arm_stats[a]["completed"] == arm_stats[a]["expected"] for a in ALL_R7B_ARMS)

    gate = {
        "matrix_complete": matrix_complete,
        "completed_calls": sum(arm_stats[a]["completed"] for a in ALL_R7B_ARMS),
        "expected_calls": total_expected,
        "published_sota_comparator_available": False,
        "verdict": "INCOMPLETE",
    }

    if matrix_complete:
        full = arm_stats["Bidirectional_Full"]
        prim_comps = ["Fixed_D1_Unconditional", "Fixed_Alt_Repair", "Strong_Static", "Flat_Local_CEX"]
        sec_comps = ["Target_Only", "Shuffled_Donor", "Mask_Return"]

        net_plus2_vs_all_prim = all(full["solves_all"] >= arm_stats[c]["solves_all"] + 2 for c in prim_comps)
        no_worse_par2_vs_all_prim = all(full["sum_par2_all"] <= arm_stats[c]["sum_par2_all"] for c in prim_comps)
        beats_static_each_proj = (
            full["solves_by_project"]["IronKV"] > arm_stats["Strong_Static"]["solves_by_project"]["IronKV"]
            and full["solves_by_project"]["Allocator"] > arm_stats["Strong_Static"]["solves_by_project"]["Allocator"]
        )
        # Match on draw 1 (4 matched continuations) vs secondary controls
        net_win_vs_sec = all(full["solves_draw1"] > arm_stats[c]["solves_draw1"] for c in sec_comps)
        zero_invalid_vetoes = (full["invalid_hard_vetoes"] == 0)
        trace_both_projects = (len(full["traced_repair_projects"]) >= 2)

        passed = (
            net_plus2_vs_all_prim
            and no_worse_par2_vs_all_prim
            and beats_static_each_proj
            and net_win_vs_sec
            and zero_invalid_vetoes
            and trace_both_projects
        )
        # Check if Fixed_D1 one-way transfer won instead!
        d1 = arm_stats["Fixed_D1_Unconditional"]
        one_way_d1_win = (
            d1["solves_all"] >= arm_stats["Strong_Static"]["solves_all"] + 2
            and d1["solves_all"] >= arm_stats["Flat_Local_CEX"]["solves_all"] + 2
            and d1["solves_all"] > full["solves_all"]
        )
        verdict = "PASS_SOURCE_INVESTMENT_GATE" if passed else ("BANK_ONE_WAY_D1_TRANSFER" if one_way_d1_win else "NO_GO_CLOSE_VERUS_FAMILY")
        gate.update({
            "net_plus2_vs_all_primary": net_plus2_vs_all_prim,
            "no_worse_par2_vs_all_primary": no_worse_par2_vs_all_prim,
            "beats_strong_static_each_project": beats_static_each_proj,
            "net_win_vs_secondary_draw1": net_win_vs_sec,
            "zero_invalid_vetoes": zero_invalid_vetoes,
            "trace_both_projects": trace_both_projects,
            "one_way_d1_win": one_way_d1_win,
            "verdict": verdict,
        })

    return {
        "total_wall_sec": round(total_wall_sec, 3),
        "fork_ids": fork_ids,
        "published_sota_comparator_available": False,
        "arm_summary": arm_stats,
        "r7b_source_investment_gate": gate,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forks-json", default=str(DEFAULT_OUT_DIR / "r7b_clock5_12_neutral_drafts.json"))
    ap.add_argument("--accounts", default="/home/erzhu419/.codex-accounts/zl701465")
    ap.add_argument("--model", default="gpt-6.1-terra")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--service-tier", default="fast")
    ap.add_argument("--cap-sec", type=float, default=30.0)
    ap.add_argument("--max-workers", type=int, default=1)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = ap.parse_args()

    if args.cap_sec <= 0.0 or args.cap_sec > 30.0:
        raise SystemExit(f"ERROR: Round 7B cap_sec must be in (0, 30.0]s (got {args.cap_sec}).")

    forks_path = Path(args.forks_json)
    forks_data = json.loads(forks_path.read_text(encoding="utf-8"))
    if not forks_data.get("gate", {}).get("clock5_12_pass"):
        raise SystemExit(f"ERROR: Refusing Clock 12-30 launch because Clock 5-12 did NOT pass: {forks_data.get('gate')}")
    selected_forks = forks_data["selected_forks"]
    if len(selected_forks) != 4:
        raise SystemExit(f"ERROR: Expected 4 qualifying fork drafts, got {len(selected_forks)}")
    fork_map = {d["draft_id"]: d for d in selected_forks}
    fork_ids = [d["draft_id"] for d in selected_forks]

    accounts = canonicalize_unique_accounts(args.accounts.split(","))
    effective_workers = max(1, min(args.max_workers, len(accounts)))
    manifest_sha = compute_r7b_manifest_sha256(forks_path, args.model, args.effort, args.service_tier, args.cap_sec)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "r7b_clock12_30_continuations.jsonl"
    summary_path = out_dir / "r7b_clock12_30_paired_tournament.json"

    if args.no_resume and jsonl_path.exists():
        jsonl_path.unlink()

    done_map = load_r7b_completed(jsonl_path, expected_manifest=manifest_sha)

    # Counterbalanced schedule: interleave arms per draft & draw so accounts and wall time stay balanced!
    schedule = []
    for draw_idx in (1, 2):
        arms_this_draw = ALL_R7B_ARMS if draw_idx == 1 else R7B_PRIMARY_ARMS
        for f_i, fid in enumerate(fork_ids):
            # Rotate arm order per draft for order counterbalancing!
            shift = (f_i + draw_idx) % len(arms_this_draw)
            rotated = arms_this_draw[shift:] + arms_this_draw[:shift]
            for arm in rotated:
                if (arm, fid, draw_idx) not in done_map:
                    schedule.append((arm, fid, draw_idx))

    print("=" * 92)
    print(f"ROUND 7B CLOCK 12-30: PAIRED-FORK TOURNAMENT (4 drafts | {len(done_map)} done, {len(schedule)} pending | workers={effective_workers}/{len(accounts)})")
    print(f"Manifest SHA256: {manifest_sha[:16]}... | Forks: {fork_ids}")
    print("=" * 92, flush=True)

    acct_pool: queue.Queue[str] = queue.Queue()
    for a in accounts[:effective_workers]:
        acct_pool.put(a)
    plock = threading.Lock()
    t0 = time.perf_counter()

    def _run_one(item: tuple[str, str, int]) -> dict:
        arm, fid, draw_idx = item
        acct = acct_pool.get()
        lfp = _account_lock_path(acct)
        try:
            with lfp.open("w", encoding="utf-8") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    rec = run_r7b_paired_continuation(
                        arm=arm,
                        draft_rec=fork_map[fid],
                        draw_idx=draw_idx,
                        account_codex_home=acct,
                        model=args.model,
                        effort=args.effort,
                        service_tier=args.service_tier,
                        cap_sec=args.cap_sec,
                    )
                except Exception as exc:
                    rec = {
                        "complete": False, "arm": arm, "task": fork_map[fid]["task"], "project": fork_map[fid]["project"],
                        "draft_id": fid, "draw_idx": draw_idx, "accepted": False, "reached_target_smt": False,
                        "within_cap": False, "proposal_sec": 0.0, "paired_par2_sec": 120.0, "verified": 0, "errors": -1,
                        "worker_error": f"{type(exc).__name__}: {exc}", "causal_trace": {},
                    }
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

            rec["run_manifest_sha256"] = manifest_sha
            rec["account_slot"] = Path(acct).name
            append_jsonl_locked(jsonl_path, rec)
            with plock:
                if validate_r7b_row(rec, expected_manifest=manifest_sha):
                    done_map[(arm, fid, draw_idx)] = rec
                print(
                    f"  [{arm:24s} | {fid:34s} | d{draw_idx}] acc={str(rec['accepted']):5s} "
                    f"smt={str(rec['reached_target_smt']):5s} par2={rec['paired_par2_sec']:6.2f}s "
                    f"v={rec['verified']:2d} e={rec['errors']:2d} acct={rec['account_slot']}",
                    flush=True,
                )
            return rec
        finally:
            acct_pool.put(acct)

    if schedule:
        with concurrent.futures.ThreadPoolExecutor(max_workers=effective_workers) as ex:
            futs = [ex.submit(_run_one, it) for it in schedule]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    wall = time.perf_counter() - t0
    summary = summarize_r7b_tournament(list(done_map.values()), fork_ids, wall)
    summary["run_manifest_sha256"] = manifest_sha
    summary["model"] = args.model
    summary["effort"] = args.effort
    summary["service_tier"] = args.service_tier
    summary["cap_sec"] = args.cap_sec
    summary["effective_workers"] = effective_workers
    summary["account_slots"] = [Path(a).name for a in accounts[:effective_workers]]
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 92)
    print("ROUND 7B PAIRED-FORK SUMMARY BY ARM:")
    for arm in ALL_R7B_ARMS:
        st = summary["arm_summary"][arm]
        print(
            f"  {arm:26s} ({st['tier']:11s}) solves={st['solves_all']}/{st['expected']} (d1={st['solves_draw1']}/4) "
            f"by_proj={st['solves_by_project']} par2={st['sum_par2_all']:6.2f}s traced={st['traced_repair_projects']}"
        )
    print(f">>> ROUND 7B VERDICT: {summary['r7b_source_investment_gate']}")
    print(f"Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
