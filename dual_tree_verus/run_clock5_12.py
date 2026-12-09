"""
Round 7 Clock 5-12 Min: Single-Account Real Proposal+Check Calibration (`8` quotes = `4` parents x `2` tickets).
Strictly 1 account, 1 serial CLI thread, strict isolated ephemeral /tmp proposal sandbox!
Checks:
1. All 8 valid end-to-end joint (proposal + verification) quotes in 3-30s?
2. Strong Flat_Reflexion reference solves 1-2/4 (25-50% headroom window)?
3. Logs exact model, proposal_sec, verus_sec, prompt/response bytes, verified/errors, and failure tags.
"""

import argparse
import json
import sys
import time
from pathlib import Path

WORKTREE = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-dual-tree-cliff")
sys.path.insert(0, str(WORKTREE))
from dual_tree_verus.evaluator import TASKS_META
from dual_tree_verus.docking_engine import run_two_ticket_episode

OUT_PATH = WORKTREE / "workflow/03_diagnosis/batch_008_proto8_verus_event_suppression_source/evidence/clock5_12_single_account_calibration.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codex-home", default="/home/erzhu419/.codex-accounts/zl701465")
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--arm", default="Flat_Reflexion")
    ap.add_argument("--cap-sec", type=float, default=30.0)
    args = ap.parse_args()

    print("=" * 84)
    print(f"ROUND 7 CLOCK 5-12 MIN: 1-ACCOUNT CALIBRATION ({args.arm} | {args.model}@{args.effort})")
    print("=" * 84, flush=True)

    t0 = time.perf_counter()
    episodes = []
    solved_cnt = 0
    in_price_window = 0
    total_quotes = 0

    for task_name in TASKS_META:
        ep = run_two_ticket_episode(
            arm=args.arm,
            task_name=task_name,
            account_codex_home=args.codex_home,
            model=args.model,
            effort=args.effort,
            per_ticket_cap_sec=args.cap_sec,
            force_both_tickets=True,  # Round7_Preflight.md: issue both tickets for 8-quote price calibration!
        )
        episodes.append(ep)
        if ep["solved"]:
            solved_cnt += 1
        for tk in ep["tickets"]:
            total_quotes += 1
            if (not tk["timed_out"]) and (3.0 <= tk["joint_sec"] <= 30.0):
                in_price_window += 1
        print(
            f"  [{task_name:32s}] solved={str(ep['solved']):5s} wall={ep['total_wall_sec']:5.2f}s "
            f"| t1={ep['tickets'][0]['joint_sec']:.2f}s(acc={ep['tickets'][0]['accepted']},v={ep['tickets'][0]['verified']},e={ep['tickets'][0]['errors']}) "
            f"| t2={ep['tickets'][1]['joint_sec']:.2f}s(acc={ep['tickets'][1]['accepted']},v={ep['tickets'][1]['verified']},e={ep['tickets'][1]['errors']})",
            flush=True,
        )

    total_wall = round(time.perf_counter() - t0, 3)
    gate_pass = (1 <= solved_cnt <= 2) and (in_price_window >= 6)
    summary = {
        "arm": args.arm,
        "model": args.model,
        "effort": args.effort,
        "accounts_used": 1,
        "cli_threads": 1,
        "solved_count": solved_cnt,
        "total_parents": len(TASKS_META),
        "total_quotes": total_quotes,
        "quotes_in_3_30s": in_price_window,
        "total_wall_sec": total_wall,
        "clock5_12_headroom_pass": gate_pass,
        "episodes": episodes,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2))
    print(f"\n>>> CLOCK 5-12 SUMMARY: solved={solved_cnt}/4, quotes_in_3_30s={in_price_window}/{total_quotes}, wall={total_wall}s, pass={gate_pass}")
    print(f"Saved ledger to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
