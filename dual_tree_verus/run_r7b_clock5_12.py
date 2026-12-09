"""
Round 7B Clock 5-12 Min: 20 Neutral First Drafts (`5` per parent x `4` Source parents).

Strict `6.2 Astra Pro` Clock 5-12 Admission & Repair-Switch Gate:
1. Generates 5 neutral first drafts per parent under the common zero-leak frontend adapter
   (`gpt-6.1-terra @ low`, `service_tier=fast`, `cap=30.0s`, canonicalized account pool <= 1 active call/acct).
2. Counts malformed drafts, timeouts, solves, and EXACT named-target SMT admission per project!
3. STOP RULES:
   - Require `>= 8/10` drafts reaching named-target Z3 semantic checking in EACH project (IronKV AND Allocator).
   - Require BOTH primary parents (`IR_sup_range_consistent_impl` AND `MA_sup_any_set`) to exhibit
     naturally occurring unresolved drafts switching across BOTH checked repair regimes
     (`>= 1` in `regime_A_carry_cliff` AND `>= 1` in `regime_B_frame_or_witness`)!
   - Freezes the 4 qualifying drafts byte-for-byte for Clock 12-30 paired fork (handwritten fixtures earn zero credit!).
"""

import argparse
import concurrent.futures
import fcntl
import json
import queue
import sys
import threading
import time
from pathlib import Path

WORKTREE = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-dual-tree-cliff")
sys.path.insert(0, str(WORKTREE))

from dual_tree_verus.evaluator import TASKS_META
from dual_tree_verus.r7b_engine import PRIMARY_PARENTS, generate_neutral_first_draft
from dual_tree_verus.run_clock12_30 import _account_lock_path, canonicalize_unique_accounts

OUT_DIR = WORKTREE / "workflow/03_diagnosis/batch_009_proto9_verus_r7b_paired_fork_source/evidence"


def select_qualifying_fork_drafts(drafts: list[dict]) -> dict:
    """
    Evaluates the exact `6.2 Astra Pro` Clock 5-12 gate on the 20 neutral first drafts:
    - IronKV named-target SMT admission >= 8/10
    - Allocator named-target SMT admission >= 8/10
    - Both primary parents (`IR_sup_range_consistent_impl`, `MA_sup_any_set`) have at least ONE
      naturally occurring unresolved draft in `regime_A_carry_cliff` AND ONE in `regime_B_frame_or_witness`.
    """
    by_proj = {"IronKV": [], "Allocator": []}
    by_task: dict[str, list[dict]] = {t: [] for t in TASKS_META}
    for d in drafts:
        by_proj[d["project"]].append(d)
        by_task[d["task"]].append(d)

    proj_smt = {
        p: sum(1 for d in rows if d["diagnosis"]["reached_target_smt"])
        for p, rows in by_proj.items()
    }
    proj_solved = {
        p: sum(1 for d in rows if d["accepted"])
        for p, rows in by_proj.items()
    }

    selected_forks = []
    switch_ok = {}
    for parent in PRIMARY_PARENTS:
        unresolved = [d for d in by_task[parent] if (not d["accepted"]) and d["diagnosis"]["reached_target_smt"]]
        reg_a = [d for d in unresolved if d["diagnosis"]["repair_regime"] == "regime_A_carry_cliff"]
        reg_b = [d for d in unresolved if d["diagnosis"]["repair_regime"] == "regime_B_frame_or_witness"]
        has_switch = bool(reg_a) and bool(reg_b)
        switch_ok[parent] = {
            "unresolved_smt_admitted": len(unresolved),
            "regime_A_count": len(reg_a),
            "regime_B_count": len(reg_b),
            "within_parent_switch_ok": has_switch,
        }
        if has_switch:
            selected_forks.append(reg_a[0])
            selected_forks.append(reg_b[0])

    proj_totals = {p: len(rows) for p, rows in by_proj.items()}
    exact_denoms = (proj_totals["IronKV"] == 10) and (proj_totals["Allocator"] == 10) and (len(drafts) == 20)
    smt_gate = exact_denoms and (proj_smt["IronKV"] >= 8) and (proj_smt["Allocator"] >= 8)
    all_switch = all(v["within_parent_switch_ok"] for v in switch_ok.values())
    passed = smt_gate and all_switch and (len(selected_forks) == 4)

    stop_reasons = []
    if not exact_denoms:
        stop_reasons.append(f"invalid_denominator_expected_10_per_project (got {proj_totals})")
    if proj_smt["IronKV"] < 8:
        stop_reasons.append(f"IronKV_SMT_admission_below_8_of_10 ({proj_smt['IronKV']}/{proj_totals['IronKV']})")
    if proj_smt["Allocator"] < 8:
        stop_reasons.append(f"Allocator_SMT_admission_below_8_of_10 ({proj_smt['Allocator']}/{proj_totals['Allocator']})")
    for parent, st in switch_ok.items():
        if not st["within_parent_switch_ok"]:
            stop_reasons.append(f"no_within_parent_switch_on_{parent} (A={st['regime_A_count']}, B={st['regime_B_count']})")

    return {
        "project_smt_admitted": proj_smt,
        "project_solved": proj_solved,
        "primary_parent_switches": switch_ok,
        "selected_fork_ids": [d["draft_id"] for d in selected_forks],
        "selected_forks": selected_forks,
        "clock5_12_pass": passed,
        "stop_reasons": stop_reasons,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accounts", default="/home/erzhu419/.codex-accounts/zl701465")
    ap.add_argument("--model", default="gpt-6.1-terra")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--service-tier", default="fast")
    ap.add_argument("--cap-sec", type=float, default=30.0)
    ap.add_argument("--drafts-per-parent", type=int, default=5)
    ap.add_argument("--max-workers", type=int, default=1)
    args = ap.parse_args()

    if args.cap_sec <= 0.0 or args.cap_sec > 30.0:
        raise SystemExit(f"ERROR: Round 7B cap_sec must be in (0, 30.0]s (got {args.cap_sec}).")
    if args.drafts_per_parent != 5:
        raise SystemExit(f"ERROR: Round 7B protocol freezes exactly 5 drafts per parent (10 per project, 20 total; got {args.drafts_per_parent}).")

    accounts = canonicalize_unique_accounts(args.accounts.split(","))
    effective_workers = max(1, min(args.max_workers, len(accounts)))
    jobs = [(task, idx) for task in TASKS_META for idx in range(1, args.drafts_per_parent + 1)]

    print("=" * 90)
    print(f"ROUND 7B CLOCK 5-12: {len(jobs)} NEUTRAL FIRST DRAFTS ({args.model}@{args.effort} tier={args.service_tier} | workers={effective_workers}/{len(accounts)})")
    print("=" * 90, flush=True)

    acct_pool: queue.Queue[str] = queue.Queue()
    for a in accounts[:effective_workers]:
        acct_pool.put(a)
    lock = threading.Lock()
    results = []
    t0 = time.perf_counter()

    def _run_one(item: tuple[str, int]) -> dict:
        task, idx = item
        acct = acct_pool.get()
        lfp = _account_lock_path(acct)
        try:
            with lfp.open("w", encoding="utf-8") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    rec = generate_neutral_first_draft(
                        task_name=task,
                        draft_idx=idx,
                        account_codex_home=acct,
                        model=args.model,
                        effort=args.effort,
                        service_tier=args.service_tier,
                        cap_sec=args.cap_sec,
                    )
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
            rec["account_slot"] = Path(acct).name
            with lock:
                results.append(rec)
                dg = rec["diagnosis"]
                print(
                    f"  [{rec['draft_id']:36s}] smt={str(dg['reached_target_smt']):5s} acc={str(rec['accepted']):5s} "
                    f"t={rec['joint_sec']:5.2f}s(p={rec['proposal_sec']:.2f},v={rec['verus_sec']:.2f}) "
                    f"v={rec['verified']:2d} e={rec['errors']:2d} regime={dg['repair_regime']:26s} fail={dg['failed_functions']}",
                    flush=True,
                )
            return rec
        finally:
            acct_pool.put(acct)

    with concurrent.futures.ThreadPoolExecutor(max_workers=effective_workers) as ex:
        futs = [ex.submit(_run_one, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    results.sort(key=lambda r: (list(TASKS_META.keys()).index(r["task"]), r["draft_idx"]))
    wall = round(time.perf_counter() - t0, 3)
    gate = select_qualifying_fork_drafts(results)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "r7b_clock5_12_neutral_drafts.json"
    summary = {
        "model": args.model,
        "effort": args.effort,
        "service_tier": args.service_tier,
        "cap_sec": args.cap_sec,
        "effective_workers": effective_workers,
        "account_slots": [Path(a).name for a in accounts[:effective_workers]],
        "total_drafts": len(results),
        "malformed_count": sum(1 for r in results if r["reject_reason"] == "malformed_or_empty_proposal"),
        "timeout_count": sum(1 for r in results if r["timed_out_stage"] != "none"),
        "total_wall_sec": wall,
        "gate": {k: v for k, v in gate.items() if k != "selected_forks"},
        "selected_forks": gate["selected_forks"],
        "drafts": results,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 90)
    print(f"PROJECT SMT ADMISSION: {gate['project_smt_admitted']} (required >=8/10 each) | SOLVED: {gate['project_solved']}")
    print(f"PRIMARY PARENT SWITCHES: {gate['primary_parent_switches']}")
    print(f">>> ROUND 7B CLOCK 5-12 VERDICT: pass={gate['clock5_12_pass']} | forks={gate['selected_fork_ids']} | stops={gate['stop_reasons']}")
    print(f"Saved ledger to {out_path}", flush=True)


if __name__ == "__main__":
    main()
