"""
Round 7 Clock 5-12 Min: Single-Account Real Proposal+Check Calibration (`8` quotes = `4` parents x `2` tickets).
Strictly 1 canonical account (protected by cross-process flock), 1 serial CLI thread, strict isolated
ephemeral /tmp proposal sandbox via `codex-real`!

Checks exact `Round7_Preflight.md` Clock 5-12 gate:
1. ALL `8/8` valid end-to-end joint (proposal + verification) quotes complete with `timed_out_stage == "none"`
   and `3.0 <= joint_sec <= cap_sec` (default 30.0s)!
2. Strong `Flat_Reflexion` reference solves `1-2/4` (`25-50%` headroom window)!
3. Logs exact model, effort, proposal_sec, verus_sec, joint_sec, timed_out_stage, prompt/response bytes,
   verified/errors, and reject reasons.
"""

import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
from pathlib import Path

WORKTREE = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-dual-tree-cliff")
sys.path.insert(0, str(WORKTREE))
from dual_tree_verus.docking_engine import run_two_ticket_episode
from dual_tree_verus.evaluator import TASKS_META

OUT_PATH = WORKTREE / "workflow/03_diagnosis/batch_008_proto8_verus_event_suppression_source/evidence/clock5_12_single_account_calibration.json"


def _account_lock_path(canonical_acct: str) -> Path:
    digest = hashlib.sha256(canonical_acct.encode("utf-8")).hexdigest()[:16]
    return Path(f"/tmp/verus_codex_acct_{digest}.lock")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codex-home", default="/home/erzhu419/.codex-accounts/zl701465")
    ap.add_argument("--model", default="gpt-6.1-terra")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--service-tier", default="fast")
    ap.add_argument("--arm", default="Flat_Reflexion")
    ap.add_argument("--cap-sec", type=float, default=30.0)
    args = ap.parse_args()
    if args.cap_sec <= 0.0 or args.cap_sec > 30.0:
        raise SystemExit(f"ERROR: Round 7 frozen per-ticket cap must be in (0, 30.0]s (got {args.cap_sec}).")

    canonical_acct = os.path.realpath(args.codex_home)
    lock_fp = _account_lock_path(canonical_acct)

    print("=" * 88)
    print(f"ROUND 7 CLOCK 5-12 MIN: 1-ACCOUNT CALIBRATION ({args.arm} | {args.model}@{args.effort} tier={args.service_tier} | cap={args.cap_sec}s)")
    print(f"Canonical account: {canonical_acct}")
    print("=" * 88, flush=True)

    t0 = time.perf_counter()
    episodes = []
    solved_cnt = 0
    valid_in_price_window = 0
    total_quotes = 0

    with lock_fp.open("w", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            for task_name in TASKS_META:
                ep = run_two_ticket_episode(
                    arm=args.arm,
                    task_name=task_name,
                    account_codex_home=canonical_acct,
                    model=args.model,
                    effort=args.effort,
                    per_ticket_cap_sec=args.cap_sec,
                    force_both_tickets=True,
                    service_tier=args.service_tier,
                )
                episodes.append(ep)
                if ep["solved"]:
                    solved_cnt += 1
                for tk in ep["tickets"]:
                    total_quotes += 1
                    is_valid_quote = (
                        bool(tk.get("within_cap"))
                        and tk.get("timed_out_stage") == "none"
                        and (3.0 <= float(tk.get("joint_sec", 0.0)) <= args.cap_sec)
                        and int(tk.get("response_bytes", 0)) > 0
                        and float(tk.get("verus_sec", 0.0)) > 0.0
                    )
                    if is_valid_quote:
                        valid_in_price_window += 1
                t1, t2 = ep["tickets"][0], ep["tickets"][1]
                print(
                    f"  [{task_name:30s}] solved={str(ep['solved']):5s} wall={ep['total_wall_sec']:5.2f}s "
                    f"| t1={t1['joint_sec']:5.2f}s(p={t1['proposal_sec']:.2f},v={t1['verus_sec']:.2f},acc={t1['accepted']},to={t1['timed_out_stage']},ok={t1['verified']},err={t1['errors']}) "
                    f"| t2={t2['joint_sec']:5.2f}s(p={t2['proposal_sec']:.2f},v={t2['verus_sec']:.2f},acc={t2['accepted']},to={t2['timed_out_stage']},ok={t2['verified']},err={t2['errors']})",
                    flush=True,
                )
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    total_wall = round(time.perf_counter() - t0, 3)
    # Round7_Preflight.md strict Clock 5-12 gate: ALL 8/8 valid quotes in 3-30s AND 1-2/4 solved!
    gate_pass = (1 <= solved_cnt <= 2) and (total_quotes == 8) and (valid_in_price_window == 8)
    summary = {
        "arm": args.arm,
        "model": args.model,
        "effort": args.effort,
        "service_tier": args.service_tier,
        "cap_sec": args.cap_sec,
        "accounts_used": 1,
        "cli_threads": 1,
        "account_slot": Path(canonical_acct).name,
        "solved_count": solved_cnt,
        "total_parents": len(TASKS_META),
        "total_quotes": total_quotes,
        "valid_quotes_in_3_cap": valid_in_price_window,
        "total_wall_sec": total_wall,
        "clock5_12_headroom_pass": gate_pass,
        "episodes": episodes,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> CLOCK 5-12 SUMMARY: solved={solved_cnt}/4, valid_quotes_3_to_{args.cap_sec:.0f}s={valid_in_price_window}/{total_quotes}, wall={total_wall}s, pass={gate_pass}")
    print(f"Saved ledger to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
