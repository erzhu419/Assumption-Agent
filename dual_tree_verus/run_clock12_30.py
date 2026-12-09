"""
Round 7 Clock 12-30 Min: Full 10-Arm x 4-Parent Source Tournament (`<= 80` live calls).

Scale-Safety & Governance Guarantees (ALL Codex P0s Closed):
1. Canonicalized & Deduplicated Account Pool + Cross-Process `fcntl.flock`:
   - Canonicalizes every `--accounts` path via `os.path.realpath`, deduplicating aliases!
   - Enforces `max_workers = min(args.max_workers, len(unique_canonical_accounts))` AND holds a
     cross-process `fcntl.flock` lock on each canonical account across the entire episode duration
     (releasing ONLY after `codex-real` and its process group have completely exited!).
2. Hardened Manifest-Bound JSONL Checkpoint Resume + Per-Ticket Persistence:
   - Binds every persisted row to `run_manifest_sha256` (model, effort, cap_sec, frozen task hashes).
   - Validates every loaded row (`isinstance(row, dict)`, required keys, `complete is True`, matching
     manifest) so JSON `null`, torn lines, or mismatched stale runs can NEVER crash or mix into a run!
   - Cross-process `fcntl.flock` on `.jsonl.lock` + torn-tail truncation repair + `fsync` before append.
   - Persists each completed ticket immediately to `clock12_30_tickets.jsonl`.
3. Strict 40-Pair Completeness Gate (`Round7_Preflight.md` Clock 12-30):
   - Requires the exact 40 unique frozen `(arm, task)` pairs (`ALL_TEN_ARMS` x `TASKS_META`)
     before reporting `matrix_complete = True` and evaluating `PASS`! Any filtered subset run
     strictly reports `matrix_complete = False` and `verdict = "PARTIAL_SUBSET_ONLY"`.
4. Resilient Worker Error Handling & Honest Comparator Labeling:
   - Worker exceptions are converted into explicit failed-episode records rather than aborting reporting.
   - Records `published_sota_comparator_available = False` since upstream VeruSAGE agent is not installed locally.
"""

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

WORKTREE = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-dual-tree-cliff")
sys.path.insert(0, str(WORKTREE))

from dual_tree_verus.docking_engine import ALL_TEN_ARMS, run_two_ticket_episode
from dual_tree_verus.evaluator import TASKS_META

DEFAULT_OUT_DIR = WORKTREE / "workflow/03_diagnosis/batch_008_proto8_verus_event_suppression_source/evidence"
REQUIRED_EP_KEYS = ("complete", "run_manifest_sha256", "arm", "task", "project", "solved", "tickets_used", "par2_sec", "causal_trace", "tickets")


def canonicalize_unique_accounts(raw_accounts: list[str]) -> list[str]:
    """Resolves symlinks/aliases and deduplicates accounts while preserving order."""
    seen: set[str] = set()
    unique: list[str] = []
    for raw in raw_accounts:
        s = raw.strip()
        if not s:
            continue
        canon = os.path.realpath(s)
        if canon not in seen:
            seen.add(canon)
            unique.append(canon)
    return unique


def compute_run_manifest_sha256(model: str, effort: str, cap_sec: float, service_tier: str = "fast") -> str:
    pkg_dir = WORKTREE / "dual_tree_verus"
    pinned_files = {}
    for rel in (
        "evaluator.py",
        "docking_engine.py",
        "tminus_proofs/tminus_lost_information_cliff.rs",
        "tminus_proofs/tminus_allocator_bleed_cliff.rs",
    ):
        fp = pkg_dir / rel
        pinned_files[rel] = hashlib.sha256(fp.read_bytes()).hexdigest() if fp.exists() else "MISSING"
    for name in sorted(TASKS_META.keys()):
        tf = TASKS_META[name]["task_file"]
        rf = TASKS_META[name]["ref_file"]
        pinned_files[f"task:{name}"] = hashlib.sha256(tf.read_bytes()).hexdigest() if tf.exists() else "MISSING"
        pinned_files[f"ref:{name}"] = hashlib.sha256(rf.read_bytes()).hexdigest() if rf.exists() else "MISSING"
    payload = json.dumps(
        {
            "model": model,
            "effort": effort,
            "service_tier": service_tier,
            "cap_sec": round(float(cap_sec), 3),
            "arms_frozen": ALL_TEN_ARMS,
            "pinned_files": pinned_files,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _account_lock_path(canonical_acct: str) -> Path:
    digest = hashlib.sha256(canonical_acct.encode("utf-8")).hexdigest()[:16]
    return Path(f"/tmp/verus_codex_acct_{digest}.lock")


def repair_torn_jsonl_tail(jsonl_path: Path) -> int:
    """
    Repairs ONLY a trailing unterminated or corrupt line at the end of a JSONL file without
    ever discarding valid newline-terminated episode rows that appear after an interior bad line!
    Returns bytes truncated.
    """
    if not jsonl_path.exists():
        return 0
    raw = jsonl_path.read_bytes()
    if not raw:
        return 0
    lines = raw.splitlines(keepends=True)
    # Trim strictly from the END only while the trailing line is unterminated or unparseable JSON dict
    drop_bytes = 0
    while lines:
        last = lines[-1]
        if last.endswith(b"\n"):
            try:
                obj = json.loads(last.decode("utf-8"))
                if isinstance(obj, dict):
                    break
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass
        drop_bytes += len(last)
        lines.pop()
    if drop_bytes > 0:
        new_len = len(raw) - drop_bytes
        with jsonl_path.open("r+b") as f:
            f.truncate(new_len)
            f.flush()
            os.fsync(f.fileno())
    return drop_bytes


def append_jsonl_locked(jsonl_path: Path, row: dict) -> None:
    """Cross-process locked append with torn-tail repair and fsync."""
    lock_path = jsonl_path.with_suffix(jsonl_path.suffix + ".lock")
    with lock_path.open("w", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            repair_torn_jsonl_tail(jsonl_path)
            line = (json.dumps(row) + "\n").encode("utf-8")
            with jsonl_path.open("ab") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def validate_episode_row(row: object, expected_manifest_sha256: Optional[str] = None) -> bool:
    """Strict structural & accounting validation of one episode record (blocks 0-ticket or forged rows!)."""
    if not isinstance(row, dict):
        return False
    if not all(k in row for k in REQUIRED_EP_KEYS):
        return False
    if row.get("complete") is not True:
        return False
    if expected_manifest_sha256 is not None and row.get("run_manifest_sha256") != expected_manifest_sha256:
        return False
    arm = row.get("arm")
    task = row.get("task")
    if not isinstance(arm, str) or arm not in ALL_TEN_ARMS:
        return False
    if not isinstance(task, str) or task not in TASKS_META:
        return False
    if row.get("project") != TASKS_META[task]["project"]:
        return False
    solved = row.get("solved")
    tickets_used = row.get("tickets_used")
    par2 = row.get("par2_sec")
    tickets = row.get("tickets")
    ct = row.get("causal_trace")
    if not isinstance(solved, bool) or not isinstance(tickets_used, int) or isinstance(tickets_used, bool):
        return False
    if tickets_used not in (1, 2):
        return False
    if not isinstance(tickets, list) or len(tickets) != tickets_used:
        return False
    if not isinstance(ct, dict):
        return False
    if not isinstance(par2, (int, float)) or isinstance(par2, bool) or par2 < 0:
        return False
    any_acc = False
    for tk in tickets:
        if not isinstance(tk, dict):
            return False
        jsec = tk.get("joint_sec")
        acc = tk.get("accepted")
        if not isinstance(jsec, (int, float)) or isinstance(jsec, bool) or jsec < 0:
            return False
        if not isinstance(acc, bool):
            return False
        if acc:
            # Contradiction guard: an accepted ticket MUST NOT be timed out or over cap or zero verified!
            if tk.get("timed_out") is True or tk.get("within_cap") is False:
                return False
            if int(tk.get("verified", 1)) < 1:
                return False
            any_acc = True
    if solved != any_acc:
        return False
    if not solved and abs(float(par2) - 120.0) > 1e-6:
        return False
    if solved and (float(par2) <= 0.0 or float(par2) >= 120.0):
        return False
    # Causal trace consistency: Ticket-2 docking intervention cannot be claimed on a 1-ticket episode!
    if tickets_used < 2 and (ct.get("tplus_to_tminus_triggered") or ct.get("tminus_to_tplus_changed_prompt")):
        return False
    return True


def load_completed_episodes(jsonl_path: Path, expected_manifest_sha256: Optional[str] = None) -> dict[tuple[str, str], dict]:
    """
    Safely loads strictly validated completed episodes from JSONL.
    Ignores blank lines, corrupt lines, JSON `null`, non-string keys, 0-ticket rows, and manifest mismatches.
    """
    done: dict[tuple[str, str], dict] = {}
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
        if not validate_episode_row(row, expected_manifest_sha256=expected_manifest_sha256):
            continue
        done[(row["arm"], row["task"])] = row
    return done


def summarize_tournament(episodes: list[dict], arms: list[str], tasks: list[str], total_wall_sec: float) -> dict:
    # Deduplicate by (arm, task) keeping ONLY strictly validated episode records!
    dedup: dict[tuple[str, str], dict] = {}
    for ep in episodes:
        if validate_episode_row(ep, expected_manifest_sha256=None):
            dedup[(ep["arm"], ep["task"])] = ep

    unique_arms = list(dict.fromkeys(arms))
    unique_tasks = list(dict.fromkeys(tasks))
    by_arm: dict[str, list[dict]] = {a: [] for a in unique_arms}
    for (a, t), ep in dedup.items():
        if a in by_arm and t in unique_tasks:
            by_arm[a].append(ep)

    arm_stats = {}
    for arm in unique_arms:
        eps = sorted(by_arm[arm], key=lambda e: e["task"])
        solved_tasks = sorted(e["task"] for e in eps if e["solved"])
        projects_solved = sorted({e["project"] for e in eps if e["solved"]})
        both_dir_projects = sorted({
            e["project"] for e in eps
            if e["solved"]
            and e["causal_trace"].get("tplus_to_tminus_triggered")
            and e["causal_trace"].get("tminus_revalidated")
            and e["causal_trace"].get("target_premises_checked")
            and e["causal_trace"].get("tminus_to_tplus_changed_prompt")
        })
        sum_par2 = round(sum(float(e["par2_sec"]) for e in eps), 4)
        mean_par2 = round(sum_par2 / max(1, len(eps)), 4)
        total_tickets = sum(int(e["tickets_used"]) for e in eps)
        total_joint = round(sum(float(tk["joint_sec"]) for e in eps for tk in e["tickets"]), 4)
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

    # STRICT 40-pair completeness check (ALL 10 frozen arms x ALL 4 frozen Source tasks!)
    is_full_scope = (set(unique_arms) == set(ALL_TEN_ARMS)) and (set(unique_tasks) == set(TASKS_META.keys()))
    frozen_completed = sum(1 for a in ALL_TEN_ARMS for t in TASKS_META if (a, t) in dedup)
    matrix_complete = is_full_scope and (frozen_completed == len(ALL_TEN_ARMS) * len(TASKS_META))

    gate = {
        "is_full_frozen_scope": is_full_scope,
        "frozen_pairs_completed": frozen_completed,
        "frozen_pairs_required": len(ALL_TEN_ARMS) * len(TASKS_META),
        "matrix_complete": matrix_complete,
        "published_sota_comparator_available": False,
        "verdict": "PARTIAL_SUBSET_ONLY" if not is_full_scope else "INCOMPLETE",
    }

    full_arm = "Bidirectional_Dual_Tree_Docking"
    if matrix_complete and full_arm in arm_stats:
        f_stat = arm_stats[full_arm]
        f_set = set(f_stat["solved_tasks"])
        f_par2 = f_stat["sum_par2_sec"]
        controls = [a for a in ALL_TEN_ARMS if a != full_arm]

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
            len(f_set) > arm_stats["Target_Only"]["solved_count"]
            or f_par2 <= 0.75 * arm_stats["Target_Only"]["sum_par2_sec"]
        )
        beats_shuffled = (
            len(f_set) > arm_stats["Shuffled_Donor"]["solved_count"]
            or f_par2 <= 0.75 * arm_stats["Shuffled_Donor"]["sum_par2_sec"]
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
        "arms": unique_arms,
        "tasks": unique_tasks,
        "published_sota_comparator_available": False,
        "arm_summary": arm_stats,
        "clock12_30_gate": gate,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--accounts",
        default="/home/erzhu419/.codex-accounts/zl701465",
        help="Comma-separated list of cleared CODEX_HOME directories (canonicalized & deduped; <=1 active worker per account).",
    )
    ap.add_argument("--model", default="gpt-6.1-terra")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--service-tier", default="fast")
    ap.add_argument("--arms", default=",".join(ALL_TEN_ARMS))
    ap.add_argument("--tasks", default=",".join(TASKS_META.keys()))
    ap.add_argument("--cap-sec", type=float, default=30.0)
    ap.add_argument("--max-workers", type=int, default=1)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = ap.parse_args()

    accounts = canonicalize_unique_accounts(args.accounts.split(","))
    if not accounts:
        raise SystemExit("ERROR: --accounts must provide at least one valid CODEX_HOME path.")
    arms = list(dict.fromkeys(a.strip() for a in args.arms.split(",") if a.strip()))
    tasks = list(dict.fromkeys(t.strip() for t in args.tasks.split(",") if t.strip()))
    for a in arms:
        if a not in ALL_TEN_ARMS:
            raise SystemExit(f"ERROR: unknown arm {a}")
    for t in tasks:
        if t not in TASKS_META:
            raise SystemExit(f"ERROR: unknown task {t}")

    effective_workers = max(1, min(args.max_workers, len(accounts)))
    manifest_sha = compute_run_manifest_sha256(args.model, args.effort, args.cap_sec, service_tier=args.service_tier)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "clock12_30_episodes.jsonl"
    tickets_path = out_dir / "clock12_30_tickets.jsonl"
    summary_path = out_dir / "clock12_30_source_tournament.json"

    if args.no_resume:
        for p in (jsonl_path, tickets_path):
            if p.exists():
                p.unlink()

    done_map = load_completed_episodes(jsonl_path, expected_manifest_sha256=manifest_sha)
    pending = [(arm, task) for arm in arms for task in tasks if (arm, task) not in done_map]

    print("=" * 90)
    print(
        f"ROUND 7 CLOCK 12-30 MIN: SOURCE TOURNAMENT ({len(arms)} arms x {len(tasks)} tasks | "
        f"{args.model}@{args.effort} | cap={args.cap_sec}s | workers={effective_workers}/{len(accounts)} unique accounts)"
    )
    print(f"Manifest SHA256: {manifest_sha[:16]}... | Resume: {len(done_map)} completed, {len(pending)} pending.")
    print("=" * 90, flush=True)

    acct_pool: queue.Queue[str] = queue.Queue()
    for a in accounts[:effective_workers]:
        acct_pool.put(a)
    print_lock = threading.Lock()

    t0 = time.perf_counter()

    def _run_one(pair: tuple[str, str]) -> dict:
        arm, task = pair
        acct = acct_pool.get()
        lock_fp = _account_lock_path(acct)
        try:
            with lock_fp.open("w", encoding="utf-8") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    def _persist_ticket(tk: dict) -> None:
                        append_jsonl_locked(tickets_path, {"run_manifest_sha256": manifest_sha, "account_slot": Path(acct).name, **tk})

                    ep = run_two_ticket_episode(
                        arm=arm,
                        task_name=task,
                        account_codex_home=acct,
                        model=args.model,
                        effort=args.effort,
                        per_ticket_cap_sec=args.cap_sec,
                        force_both_tickets=False,
                        on_ticket_complete=_persist_ticket,
                        service_tier=args.service_tier,
                    )
                except Exception as exc:
                    ep = {
                        "complete": True,
                        "arm": arm,
                        "task": task,
                        "project": TASKS_META[task]["project"],
                        "model": args.model,
                        "effort": args.effort,
                        "solved": False,
                        "tickets_used": 0,
                        "solve_wall_sec": None,
                        "total_wall_sec": 0.0,
                        "par2_sec": 120.0,
                        "worker_error": f"{type(exc).__name__}: {exc}",
                        "causal_trace": {},
                        "tickets": [],
                    }
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

            ep["run_manifest_sha256"] = manifest_sha
            ep["account_slot"] = Path(acct).name
            append_jsonl_locked(jsonl_path, ep)
            with print_lock:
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
    summary["run_manifest_sha256"] = manifest_sha
    summary["model"] = args.model
    summary["effort"] = args.effort
    summary["service_tier"] = args.service_tier
    summary["cap_sec"] = args.cap_sec
    summary["effective_workers"] = effective_workers
    summary["account_slots"] = [Path(a).name for a in accounts[:effective_workers]]
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 90)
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
