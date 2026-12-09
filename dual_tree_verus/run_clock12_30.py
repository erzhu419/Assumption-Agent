"""
Round 7 Clock 12-30 Min: Full 10-Arm x 4-Parent Source Tournament (`<= 80` live calls).

Scale-Safety & Governance Guarantees:
1. Strict 1-active-call-per-account pool: `max_workers = min(args.max_workers, len(cleared_accounts))`.
   Never launches concurrent requests on the same Codex account!
2. Incremental JSONL checkpointing (`clock12_30_episodes.jsonl`) + automatic `--resume` skip:
   already-completed `(arm, task)` pairs NEVER re-burn Codex quota on reruns!
3. Every proposal runs inside an isolated ephemeral `/tmp` sandbox with `features.shell_tool=false`
   and explicit per-call timeout (`<= cap_sec`).
4. Bounded artifact output (< 1 MB total) and exact `Round7_Preflight.md` Clock 12-30 PASS/NO-GO gate.
"""

import argparse
import concurrent.futures
import json
import queue
import sys
import threading
import time
from pathlib import Path

WORKTREE = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-dual-tree-cliff")
sys.path.insert(0, str(WORKTREE))

from dual_tree_verus.docking_engine import ALL_TEN_ARMS, run_two_ticket_episode
from dual_tree_verus.evaluator import TASKS_META

DEFAULT_OUT_DIR = WORKTREE / "workflow/03_diagnosis/batch_008_proto8_verus_event_suppression_source/evidence"


def load_completed_episodes(jsonl_path: Path) -> dict[tuple[str, str], dict]:
    done: dict[tuple[str, str], dict] = {}
    if not jsonl_path.exists():
        return done
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            key = (row["arm"], row["task"])
            done[key] = row
        except (json.JSONDecodeError, KeyError):
            continue
    return done


def summarize_tournament(episodes: list[dict], arms: list[str], tasks: list[str], total_wall_sec: float) -> dict:
    by_arm: dict[str, list[dict]] = {a: [] for a in arms}
    for ep in episodes:
        if ep["arm"] in by_arm:
            by_arm[ep["arm"]].append(ep)

    arm_stats = {}
    for arm in arms:
        eps = sorted(by_arm[arm], key=lambda e: e["task"])
        solved_tasks = sorted(e["task"] for e in eps if e["solved"])
        projects_solved = sorted({e["project"] for e in eps if e["solved"]})
        both_dir_projects = sorted({
            e["project"] for e in eps
            if e["solved"]
            and e["causal_trace"].get("tplus_to_tminus_triggered")
            and e["causal_trace"].get("tminus_revalidated")
            and e["causal_trace"].get("tminus_to_tplus_changed_prompt")
        })
        sum_par2 = round(sum(e["par2_sec"] for e in eps), 4)
        mean_par2 = round(sum_par2 / max(1, len(eps)), 4)
        total_tickets = sum(e["tickets_used"] for e in eps)
        total_joint = round(sum(tk["joint_sec"] for e in eps for tk in e["tickets"]), 4)
        arm_stats[arm] = {
            "episodes_completed": len(eps),
            "solved_count": len(solved_tasks),
            "solved_tasks": solved_tasks,
            "projects_solved": projects_solved,
            "both_directions_confirmed_projects": both_dir_projects,
            "total_tickets": total_tickets,
            "total_joint_sec": total_joint,
            "sum_par2_sec": sum_par2,
            "mean_par2_sec": mean_par2,
        }

    # Evaluate exact Round7_Preflight.md Clock 12-30 gate (when full matrix present!)
    gate = {
        "matrix_complete": all(arm_stats.get(a, {}).get("episodes_completed", 0) == len(tasks) for a in arms),
        "verdict": "INCOMPLETE",
    }
    full_arm = "Bidirectional_Dual_Tree_Docking"
    if full_arm in arm_stats and gate["matrix_complete"]:
        f_stat = arm_stats[full_arm]
        f_set = set(f_stat["solved_tasks"])
        f_par2 = f_stat["sum_par2_sec"]
        controls = [a for a in arms if a != full_arm]

        superset_all = all(f_set >= set(arm_stats[c]["solved_tasks"]) for c in controls)
        extra_root_and_no_worse_cost = all(
            (len(f_set) >= arm_stats[c]["solved_count"] + 1 and f_par2 <= arm_stats[c]["sum_par2_sec"])
            for c in controls
        )
        cost_25pct_better_all = all(
            f_par2 <= 0.75 * arm_stats[c]["sum_par2_sec"] for c in controls
        )
        both_dir_two_projects = len(f_stat["both_directions_confirmed_projects"]) >= 2
        beats_target_only = (
            ("Target_Only" in arm_stats)
            and (
                len(f_set) > arm_stats["Target_Only"]["solved_count"]
                or f_par2 <= 0.75 * arm_stats["Target_Only"]["sum_par2_sec"]
            )
        )
        beats_shuffled = (
            ("Shuffled_Donor" in arm_stats)
            and (
                len(f_set) > arm_stats["Shuffled_Donor"]["solved_count"]
                or f_par2 <= 0.75 * arm_stats["Shuffled_Donor"]["sum_par2_sec"]
            )
        )
        passed = (
            superset_all
            and (extra_root_and_no_worse_cost or cost_25pct_better_all)
            and both_dir_two_projects
            and beats_target_only
            and beats_shuffled
        )
        gate.update({
            "superset_all_controls": superset_all,
            "extra_root_and_no_worse_cost": extra_root_and_no_worse_cost,
            "cost_25pct_better_all": cost_25pct_better_all,
            "both_directions_two_projects": both_dir_two_projects,
            "beats_target_only": beats_target_only,
            "beats_shuffled_donor": beats_shuffled,
            "verdict": "PASS" if passed else "NO_GO",
        })

    return {
        "total_wall_sec": round(total_wall_sec, 3),
        "arms": arms,
        "tasks": tasks,
        "arm_summary": arm_stats,
        "clock12_30_gate": gate,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--accounts",
        default="/home/erzhu419/.codex-accounts/zl701465",
        help="Comma-separated list of cleared CODEX_HOME directories (1 active worker per account max).",
    )
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--arms", default=",".join(ALL_TEN_ARMS))
    ap.add_argument("--tasks", default=",".join(TASKS_META.keys()))
    ap.add_argument("--cap-sec", type=float, default=30.0)
    ap.add_argument("--max-workers", type=int, default=1)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = ap.parse_args()

    accounts = [a.strip() for a in args.accounts.split(",") if a.strip()]
    if not accounts:
        raise SystemExit("ERROR: --accounts must provide at least one CODEX_HOME path.")
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    effective_workers = max(1, min(args.max_workers, len(accounts)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "clock12_30_episodes.jsonl"
    summary_path = out_dir / "clock12_30_source_tournament.json"

    if args.no_resume and jsonl_path.exists():
        jsonl_path.unlink()

    done_map = load_completed_episodes(jsonl_path)
    pending = [(arm, task) for arm in arms for task in tasks if (arm, task) not in done_map]

    print("=" * 88)
    print(
        f"ROUND 7 CLOCK 12-30 MIN: SOURCE TOURNAMENT ({len(arms)} arms x {len(tasks)} tasks | "
        f"{args.model}@{args.effort} | workers={effective_workers} / accounts={len(accounts)})"
    )
    print(f"Resume state: {len(done_map)} completed, {len(pending)} pending.")
    print("=" * 88, flush=True)

    acct_pool: queue.Queue[str] = queue.Queue()
    for a in accounts[:effective_workers]:
        acct_pool.put(a)
    write_lock = threading.Lock()

    t0 = time.perf_counter()

    def _run_one(pair: tuple[str, str]) -> dict:
        arm, task = pair
        acct = acct_pool.get()
        try:
            ep = run_two_ticket_episode(
                arm=arm,
                task_name=task,
                account_codex_home=acct,
                model=args.model,
                effort=args.effort,
                per_ticket_cap_sec=args.cap_sec,
                force_both_tickets=False,
            )
            ep["account_slot"] = Path(acct).name
            with write_lock:
                with jsonl_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(ep) + "\n")
                done_map[(arm, task)] = ep
                print(
                    f"  [{arm:31s} | {task:28s}] solved={str(ep['solved']):5s} "
                    f"tk={ep['tickets_used']} par2={ep['par2_sec']:6.2f}s acct={ep['account_slot']}",
                    flush=True,
                )
            return ep
        finally:
            acct_pool.put(acct)

    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=effective_workers) as ex:
            futs = [ex.submit(_run_one, pair) for pair in pending]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    total_wall = time.perf_counter() - t0
    all_eps = [done_map[(a, t)] for a in arms for t in tasks if (a, t) in done_map]
    summary = summarize_tournament(all_eps, arms, tasks, total_wall)
    summary["model"] = args.model
    summary["effort"] = args.effort
    summary["effective_workers"] = effective_workers
    summary["account_slots"] = [Path(a).name for a in accounts[:effective_workers]]
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 88)
    print("CLOCK 12-30 SUMMARY BY ARM:")
    for arm in arms:
        st = summary["arm_summary"][arm]
        print(
            f"  {arm:32s} solved={st['solved_count']}/{len(tasks)} "
            f"sum_par2={st['sum_par2_sec']:6.2f}s tk={st['total_tickets']:2d} "
            f"both_dir_proj={st['both_directions_confirmed_projects']}"
        )
    print(f">>> CLOCK 12-30 VERDICT: {summary['clock12_30_gate']}")
    print(f"Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
