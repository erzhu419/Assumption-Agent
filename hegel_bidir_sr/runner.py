"""Run independent search arms. Only validation ranks proposals and incumbents."""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from .benchmarks import SUBSETS, build_train_summary, load_problem
from .cliff_tree import CliffTree
from .evaluator import MAX_AST_NODES, evaluate_candidate, holdout_metrics
from .llm_client import (
    MAX_EXPR_CHARS, MAX_PROMPT_CHARS, REPAIR_RESERVE, TOKENS, parse_candidates, propose, repair_prompt,
)
from .prior_alignment import PriorAlignmentState, profile_train_data

ARMS = ("arm0_base_pos", "arm1_raw_reflect", "arm2_bidir_cliff",
        "arm3_prior_align", "arm4_bidir_prior", "arm4_misaligned_ctrl")
TREE_ARMS = {ARMS[2], ARMS[4], ARMS[5]}
PRIOR_ARMS = set(ARMS[3:])
MAX_RESTARTS_PER_TURN = 9
SPOILERS = ("bactgrow", "oscillator", "bacres", "barmag", "glider", "predprey",
            "shearflow", "vdp", "hahn", "chwirut", "enso", "nelson", "stressstrain",
            "nist", "llmsr", "llm_sr", "strogatz")


def build_prompt(problem, arm, history=(), tree=None, prior=None):
    """Only model expressions and validation errors can enter the feedback lists."""
    def render(rows):
        return "\n".join(f"{row['expr']} {row['val_nmse']:.5g}" for row in rows) or "None"

    ranked = sorted(history, key=lambda row: row["val_nmse"])
    variables = ", ".join(f"x{i}" for i in range(problem.n_vars))
    blocks = [
        "Infer y. No tools, files or external information. Return only compact JSON "
        '{"candidates":[{"expr":"...","rationale":"..."}]} with exactly 3 different proposals.',
        f"Use {variables}, fitted c0..c7, numbers, + - * / **, sin cos tan exp log sqrt "
        f"abs tanh sinh cosh arctan. Max {MAX_AST_NODES} AST nodes and {MAX_EXPR_CHARS} chars per expression.",
        build_train_summary(problem),
        "Best expressions and validation NMSE",
        render(ranked[:5 if arm == ARMS[0] else 4]),
    ]
    if arm == ARMS[1]:
        blocks.extend(("Worst expressions and validation NMSE", render(ranked[::-1][:5])))
    if arm in PRIOR_ARMS:
        blocks.extend((
            "K_human",
            prior.render_prior_summary(max_chars=750),
        ))
    if arm in TREE_ARMS:
        room = MAX_PROMPT_CHARS - REPAIR_RESERVE - len("\n".join(blocks)) - len("\nT-\n")
        blocks.extend(("T-", tree.render_cliff_summary(max_chars=min(room, 900))))
    prompt = "\n".join(blocks)
    if any(name in prompt.lower() for name in SPOILERS):
        raise AssertionError("Dataset identifier in prompt")
    if len(prompt) + REPAIR_RESERVE > MAX_PROMPT_CHARS:
        raise AssertionError("Prompt exceeds budget")
    return prompt


def _atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    # Make the renamed checkpoint durable before any optimizer start.
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _feedback(row):
    """Explicit allowlist also applies when replaying completed turns from disk."""
    return {k: row[k] for k in ("expr", "val_nmse", "cliffs", "diagnoses")}


def _validate_turn(row, n_vars=None):
    """Cross-check cached turn totals against each actual call and trial."""
    if row["status"] == "completed" and row.get("fit_status", "fitted") != "fitted":
        raise ValueError("Inconsistent fit status on completed turn")
    calls = row["attempts"]
    results = row["fitted_candidates"] if row["status"] == "pending" else row["candidates"]
    if not 1 <= len(calls) <= 3 or len(results) != 3:
        raise ValueError("Invalid call or proposal count")
    expected = row["prompt"]
    for i, call in enumerate(calls, 1):
        if (call["attempt"] != i or call["tool_activity"] or call["error"]
                or call["status"] != ("accepted" if i == len(calls) else "syntax_error")
                or call["prompt"] != expected or call["prompt_chars"] != len(expected)
                or len(expected) > MAX_PROMPT_CHARS
                or any(name in expected.lower() for name in SPOILERS)):
            raise ValueError("Invalid call ledger")
        if i < len(calls):
            if not isinstance(call.get("parse_error"), str):
                raise ValueError("Invalid call ledger")
            expected = repair_prompt(row["prompt"], call["parse_error"])
    if (row["tool_activity"] or row["prompt_chars"] != len(row["prompt"])
            or any(sum(a[k] for a in calls) != row[k] for k in TOKENS)):
        raise ValueError("Inconsistent call totals")
    if n_vars is None:
        n_vars = row.get("n_vars") or load_problem(row["problem_id"]).n_vars
    if row["raw_response"] != calls[-1]["raw_response"]:
        raise ValueError("Inconsistent accepted response")
    proposals = parse_candidates(row["raw_response"], n_vars)
    if (row["parsed_candidates"] != proposals
            or [r["expr"] for r in results] != [c["expr"] for c in proposals]):
        raise ValueError("Inconsistent fitted proposals")
    if (sum(r["allocated_restarts"] for r in results) > MAX_RESTARTS_PER_TURN
            or sum(r["bfgs_restarts_used"] for r in results) != row["bfgs_restarts_used"]
            or any(r["bfgs_restarts_used"] != len(r["restart_thetas"])
                   or not 1 <= r["allocated_restarts"] <= MAX_RESTARTS_PER_TURN
                   or r["bfgs_restarts_used"] > r["allocated_restarts"] for r in results)):
        raise ValueError("Inconsistent restart totals")


class _Search:
    def __init__(self, arm, problem):
        self.arm = arm
        self.history = []
        self.profile = profile_train_data(problem.X_train, problem.y_train)
        self.prior = self.tree = None
        if arm in PRIOR_ARMS:
            self.prior = PriorAlignmentState(self.profile, misaligned=arm == ARMS[-1])
        if arm in TREE_ARMS:
            self.tree = CliffTree()
            if self.prior:
                for seed in self.prior.seed_cliffs():
                    self.tree.seed_prior_cliff(*seed)

    def observe(self, results):
        previous = min((row["val_nmse"] for row in self.history), default=float("inf"))
        rows = [_feedback(row) for row in results]
        improved = min(row["val_nmse"] for row in rows) < previous
        if self.tree:
            for row in rows:
                self.tree.record_evaluation(row)
        if self.prior:
            self.prior.update_after_turn(rows, improved)
        self.history.extend(rows)

    def replay(self, results):
        if self.tree:
            self.tree.allocate_restarts(
                [r["expr"] for r in results], [r["cliff_risk"] for r in results],
                first_scores=[r["first_val_nmse"] for r in results])
        self.observe(results)

    def fit_turn(self, problem, candidates, index):
        def fit(i, count, previous=None):
            return evaluate_candidate(
                expressions[i], problem.X_train, problem.y_train, problem.X_val,
                problem.y_val, problem.X_probe, turn_idx=index, cand_idx=i,
                n_restarts=count, previous=previous, profile=self.profile)

        expressions = [c["expr"] for c in candidates]
        screening = [(0.0, []) for _ in expressions]
        if self.tree:
            screening = [self.tree.score_cliff_risk(e, problem.X_train, problem.X_probe)
                         for e in expressions]
            first = [fit(i, 1) for i in range(3)]
            budgets = self.tree.allocate_restarts(
                expressions, [s[0] for s in screening], total_budget=MAX_RESTARTS_PER_TURN,
                first_scores=[r["val_nmse"] for r in first])
        else:
            first = [None] * 3
            budgets = [3] * 3
        if min(budgets) < 1 or sum(budgets) > MAX_RESTARTS_PER_TURN:
            raise AssertionError("Invalid restart allocation")
        results = []
        for i, budget in enumerate(budgets):
            remaining = budget - int(first[i] is not None)
            result = fit(i, remaining, first[i]) if remaining else first[i]
            risk, matched = screening[i]
            result.update(cliff_risk=risk, matched_cliff_ids=matched, allocated_restarts=budget,
                          first_val_nmse=first[i]["val_nmse"] if first[i] else None,
                          rationale=candidates[i]["rationale"])
            results.append(result)
        if sum(r["bfgs_restarts_used"] for r in results) > MAX_RESTARTS_PER_TURN:
            raise AssertionError("Restart budget exceeded")
        self.observe(results)
        return results


def _summary(turns):
    """Score validation-selected incumbents post hoc, including time to first solve."""
    last = turns[-1]
    incumbent = None
    solved = None
    for index, turn in enumerate(turns, 1):
        if (turn["turn"] != index or turn["status"] != "completed"
                or any(turn[k] != last[k] for k in ("problem_id", "arm", "mock"))):
            raise ValueError("Inconsistent turn sequence")
        _validate_turn(turn)
        winner = min(turn["candidates"], key=lambda r: r["val_nmse"])
        if incumbent is None or winner["val_nmse"] < incumbent["val_nmse"]:
            incumbent = winner
        if solved is None and incumbent["test_ood_nmse"] < 1e-4:
            solved = turn["turn"]
    return {
        **{key: last[key] for key in ("problem_id", "arm", "mock", "cliff_tree", "prior_alignment")},
        "turns": len(turns), "turns_to_solve": solved, "best": incumbent,
        "call_count": sum(len(t["attempts"]) for t in turns),
        "tool_activity_count": sum(a["tool_activity"] for t in turns for a in t["attempts"]),
        **{key: sum(t[key] for t in turns) for key in (*TOKENS, "bfgs_restarts_used")},
    }


def run_one(problem_id, arm, out_dir, *, turns=10, mock=False, resume=False):
    if arm not in ARMS or problem_id not in SUBSETS["full"] or turns < 1:
        raise ValueError("Invalid arm, problem or number of turns")
    name = f"{problem_id}__{arm}"
    trace = Path(out_dir) / "traces" / f"{name}.jsonl"
    summary = Path(out_dir) / "summaries" / f"{name}.json"
    if (trace.exists() or summary.exists()) and not resume:
        raise FileExistsError(f"{name} already exists. Use --resume or a fresh directory.")
    if summary.exists() and not trace.exists():
        raise ValueError("Summary has no supporting trace")
    rows = [json.loads(s) for s in trace.read_text().splitlines()] if trace.exists() else []
    if turns < len(rows):
        raise ValueError("Requested fewer turns than the trace already contains")
    for i, row in enumerate(rows, 1):
        if (row["turn"], row["problem_id"], row["arm"], row["mock"]) != (i, problem_id, arm, mock):
            raise ValueError("Incompatible checkpoint")
        if row["status"] != "completed" and (row["status"] != "pending" or i != len(rows)):
            raise ValueError("Incomplete turn inside trace")
    if rows and rows[-1]["status"] == "completed" and len(rows) == turns and summary.exists():
        cached = json.loads(summary.read_text())
        if cached == _summary(rows):
            return cached
    problem = load_problem(problem_id)
    search = _Search(arm, problem)
    pending = rows.pop() if rows and rows[-1]["status"] == "pending" else None
    if pending and "fit_status" not in pending:
        # An accepted proposal from an older runner may already have spent restarts.
        accepted = any(a["status"] == "accepted" for a in pending["attempts"])
        pending["fit_status"] = "fitting" if accepted else "not_started"
    for row in rows:
        _validate_turn(row, problem.n_vars)
        search.replay(row["candidates"])

    def save():
        _atomic_write(trace, "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))

    for index in range(len(rows), turns):
        start = time.perf_counter()
        prompt = build_prompt(problem, arm, search.history, search.tree, search.prior)
        row = pending or {
            "turn": index + 1, "problem_id": problem_id, "arm": arm, "mock": mock,
            "prompt": prompt, "prompt_chars": len(prompt), "attempts": [], "status": "pending",
            "n_vars": problem.n_vars, "fit_status": "not_started",
        }
        pending = None
        if prompt != row["prompt"]:
            raise ValueError("Prompt changed since interrupted call")
        rows.append(row)
        elapsed = row.get("turn_ms", 0.0)
        if row.get("fitted_candidates"):
            _validate_turn(row, problem.n_vars)
            results = row["fitted_candidates"]
            search.replay(results)
        elif row["fit_status"] == "not_started":
            candidates, attempts = propose(prompt, problem.n_vars, index, mock=mock,
                                           attempts=row["attempts"], checkpoint=save)
            row.update(
                fit_status="fitting", raw_response=attempts[-1]["raw_response"],
                parsed_candidates=candidates, latency_ms=sum(a["latency_ms"] for a in attempts),
                tool_activity=any(a["tool_activity"] for a in attempts),
                **{k: sum(a[k] for a in attempts) for k in TOKENS},
            )
            save()
            results = search.fit_turn(problem, candidates, index)
            row.update(fit_status="fitted", fitted_candidates=results,
                       bfgs_restarts_used=sum(r["bfgs_restarts_used"] for r in results),
                       turn_ms=(time.perf_counter() - start) * 1000)
            save()
        else:
            raise RuntimeError("Unresolved fit in ledger. Cannot safely repeat optimizer starts.")
        # Only validation records have been observed, including on replay.
        for result in results:
            result.update(holdout_metrics(result, problem.X_test_id, problem.y_test_id,
                                          problem.X_test_ood, problem.y_test_ood))
        row.update(
            status="completed", fit_status="fitted", candidates=row.pop("fitted_candidates"),
            cliff_tree=search.tree.snapshot() if search.tree else {},
            prior_alignment=search.prior.snapshot() if search.prior else {},
            turn_ms=elapsed + (time.perf_counter() - start) * 1000,
        )
        save()
    metrics = _summary(rows)
    _atomic_write(summary, json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return metrics


def run_experiment(problems, arms, out_dir, *, turns=10, workers=1, mock=False, resume=False):
    jobs = [(p, a) for p in problems for a in arms]
    if not 1 <= workers <= 3 or not jobs or len(set(jobs)) != len(jobs):
        raise ValueError("Expected distinct jobs and 1 to 3 workers")

    def execute(job):
        return run_one(*job, out_dir, turns=turns, mock=mock, resume=resume)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(execute, jobs))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", choices=SUBSETS, default="canary")
    parser.add_argument("--arms")
    parser.add_argument("--turns", type=int, default=10)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    arms = ARMS[-1:] if args.subset == "misaligned" else ARMS[:5]
    if args.arms is not None:
        arms = [a.strip() for a in args.arms.split(",")]
    if not set(arms) <= set(ARMS) or args.turns < 1:
        parser.error("Unknown arm or nonpositive turn count")
    target = args.out_dir or Path(__file__).parent / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    runs = run_experiment(SUBSETS[args.subset], arms, target, turns=args.turns,
                          workers=args.workers, mock=args.mock, resume=args.resume)
    print(f"Completed {len(runs)} searches in {target}")


if __name__ == "__main__":
    main()
