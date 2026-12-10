"""Run matched ProofNet-v2 validation arms and write their Lean receipts."""

import argparse
from dataclasses import asdict
from functools import cache
import json
from pathlib import Path
import re
from textwrap import dedent

from .cli_client import LLMResponse, USAGE_KEYS, live_response, validate_cli_pin
from .cohort import select_pilot_cohort
from .doctrine_tree import (
    DoctrineTree,
    VerifiedPrefix,
    diagnose_lean_cliffs,
    preserve_milestones,
    project_wormhole,
    record_theorem_outcome,
    render_aligned_hegel_state,
    render_static_human_doctrine,
)
from .lean_verifier import LeanVerifyResult, verify_proof

ARM_NAMES = {"flat": "Flat-Iterative", "human": "Human-Static", "ha_hegel": "HA-Hegel"}
_FENCE = re.compile(r"^[ \t]*```(?:lean4?)?[ \t]*\n(.*?)^[ \t]*```[ \t]*$", re.M | re.S)
_MOCK_TACTICS = (
    "first | assumption | rfl | simp",
    "first | omega | norm_num",
    "first | ring | positivity",
    "first | contradiction | exact True.intro",
)


def extract_proof_body(text: str) -> str:
    text = text.replace("\r\n", "\n")
    blocks = _FENCE.findall(text)
    if not blocks and "```" in text:
        raise ValueError("Expected a closed Lean tactic fence")
    proof = dedent(blocks[-1] if blocks else text).strip()
    proof = dedent(re.sub(r"^by(?:[ \t]*\n|[ \t]+|$)", "", proof, count=1)).strip()
    if not proof:
        raise ValueError("Expected a nonempty tactic body")
    return proof


def _prompt(theorem: dict, doctrine: str, previous: dict | None) -> str:
    parts = [
        "Prove this theorem in Lean 4 v4.15.0 with the given Mathlib imports. "
        "Return only the tactics for the theorem's proof body. Use only sound Lean tactics.",
        f"Informal statement:\n{theorem['nl_statement']}",
        f"Lean file:\n{theorem['header']}\n{theorem['formal_statement']}",
    ]
    if doctrine:
        parts.append(doctrine)
    if previous:
        parts.extend([
            f"Previous attempt:\n{previous['proof_body'] or previous['response']}",
            f"Lean diagnostics:\n{previous['verification']['raw_output']}",
        ])
    return "\n\n".join(parts)


def _run_arm(theorem: dict, arm: str, mode: str, turns: int, effort: str,
             tree: DoctrineTree, check_proof) -> dict:
    tags = theorem["domain_tags"]
    priors = project_wormhole(tree, tags) if arm == "ha_hegel" else []
    attempts = []
    best_prefix, last_profile = VerifiedPrefix(), []
    doctrine = render_static_human_doctrine() if arm == "human" else ""
    for turn in range(1, turns + 1):
        if arm == "ha_hegel":
            doctrine = render_aligned_hegel_state(tree, last_profile, best_prefix, priors)
        prompt = _prompt(theorem, doctrine, attempts[-1] if attempts else None)
        if best_prefix.body and best_prefix.body not in doctrine:
            prompt += f"\n\nFull retained Lean prefix:\n{best_prefix.body}"
        if mode == "mock":
            response = LLMResponse(_MOCK_TACTICS[(turn - 1) % len(_MOCK_TACTICS)],
                                   dict.fromkeys(USAGE_KEYS, 0), 0.0)
            cli_error = None
        else:
            try:
                response = live_response(prompt, effort=effort)
                cli_error = None
            except (TimeoutError, RuntimeError) as error:
                response = LLMResponse("", dict.fromkeys(USAGE_KEYS, 0), 0.0)
                cli_error = str(error)[:2500]
        proof_body = ""
        if cli_error is not None:
            result = LeanVerifyResult(
                proved=False, timed_out="timed out" in cli_error.lower(), verified_have_count=0,
                raw_output=cli_error,
                errors=[dict(line=None, col=None, category="timeout" if "timed out" in cli_error.lower() else "other",
                             message=cli_error, unsolved_goal_snippet="")],
            )
        else:
            try:
                proof_body = extract_proof_body(response.text)
            except ValueError as error:
                message = str(error)[:2500]
                result = LeanVerifyResult(
                    proved=False, timed_out=False, verified_have_count=0, raw_output=message,
                    errors=[dict(line=None, col=None, category="syntax", message=message,
                                 unsolved_goal_snippet="")],
                )
            else:
                result = check_proof(theorem["header"], theorem["formal_statement"], proof_body)
        attempt = dict(turn=turn, response=response.text, proof_body=proof_body,
                       usage=response.usage, elapsed_sec=response.elapsed_sec,
                       verification=asdict(result))
        if arm == "ha_hegel":
            last_profile = diagnose_lean_cliffs(tree, result, tags)
            best_prefix = preserve_milestones(best_prefix, proof_body, result)
            attempt.update(cliffs=[asdict(cliff) for cliff in last_profile],
                           best_prefix=asdict(best_prefix))
        attempts.append(attempt)
        if result.proved:
            break
    if arm == "ha_hegel":
        record_theorem_outcome(tree, tags, result, proof_body)
    return dict(theorem_id=theorem["id"], domain_tags=tags, arm=arm, mode=mode,
                attempts=attempts, wormhole_priors=priors)


def _leaderboard(records: list[dict], arms: tuple[str, ...], n_theorems: int) -> dict:
    passes = {}
    for record in records:
        if record["attempts"][-1]["verification"]["proved"]:
            passes.setdefault(record["theorem_id"], []).append(record["arm"])
    rows = {}
    for arm in arms:
        runs = [record["attempts"] for record in records if record["arm"] == arm]
        usage = {key: sum(attempt["usage"][key] for run in runs for attempt in run)
                 for key in USAGE_KEYS}
        rows[arm] = dict(
            turn_1_pass=sum(run[0]["verification"]["proved"] for run in runs),
            final_pass=sum(run[-1]["verification"]["proved"] for run in runs),
            arm_only_wins=sum(winners == [arm] for winners in passes.values()),
            avg_turns=sum(map(len, runs)) / n_theorems,
            tokens=usage["input_tokens"] + usage["output_tokens"],
            usage=usage,
        )
    return rows


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_experiment(*, out_dir: Path, mode: str = "mock", arms: tuple[str, ...] = tuple(ARM_NAMES),
                   n_theorems: int = 20, turns: int = 4, effort: str = "medium") -> dict:
    if mode not in {"mock", "live"} or effort not in {"low", "medium"}:
        raise ValueError("Expected mock or live mode and low or medium effort")
    if not arms or len(set(arms)) != len(arms) or any(arm not in ARM_NAMES for arm in arms):
        raise ValueError("Select distinct arms from flat, human, ha_hegel")
    if n_theorems < 1 or turns < 1:
        raise ValueError("The theorem and turn counts must be positive")

    cohort = select_pilot_cohort(n=n_theorems)
    if mode == "live":
        validate_cli_pin(effort)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tree, records = DoctrineTree(), []
    check_proof = cache(verify_proof) if mode == "mock" else verify_proof
    for index, theorem in enumerate(cohort, 1):
        for arm in arms:
            out_path = out_dir / f"{index:03d}-{arm}.json"
            if out_path.is_file():
                record = json.loads(out_path.read_text(encoding="utf-8"))
                if record.get("theorem_id") == theorem["id"] and record.get("arm") == arm and record.get("attempts"):
                    if arm == "ha_hegel":
                        last_att = record["attempts"][-1]
                        v = last_att["verification"]
                        record_theorem_outcome(
                            tree, theorem["domain_tags"],
                            LeanVerifyResult(
                                proved=v["proved"], timed_out=v["timed_out"],
                                verified_have_count=v["verified_have_count"],
                                raw_output=v["raw_output"], errors=v["errors"],
                            ),
                            last_att.get("proof_body", ""),
                        )
                    records.append(record)
                    continue
            record = _run_arm(theorem, arm, mode, turns, effort, tree, check_proof)
            _write_json(out_path, record)
            records.append(record)

    rows = _leaderboard(records, arms, n_theorems)
    summary = dict(mode=mode, split="validation", effort=effort, turns=turns,
                   n_theorems=n_theorems, theorem_ids=[row["id"] for row in cohort], arms=rows)
    _write_json(out_dir / "summary.json", summary)
    markdown = [
        "# ProofNet-v2 validation pilot",
        "",
        f"{n_theorems} theorems · {mode} mode · {turns} turns per theorem",
        "",
        "| Arm | Turn-1 Pass | Final Pass | Arm-Only Wins | Avg Turns | Tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, row in rows.items():
        markdown.append(f"| {ARM_NAMES[arm]} | {row['turn_1_pass']}/{n_theorems} | "
                        f"{row['final_pass']}/{n_theorems} | {row['arm_only_wins']} | "
                        f"{row['avg_turns']:.2f} | {row['tokens']:,} |")
    (out_dir / "summary.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--arms", default=",".join(ARM_NAMES))
    parser.add_argument("--n-theorems", type=int, default=20)
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--effort", choices=("low", "medium"), default="medium")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        summary = run_experiment(out_dir=args.out_dir, mode=args.mode,
                                 arms=tuple(arm.strip() for arm in args.arms.split(",")),
                                 n_theorems=args.n_theorems, turns=args.turns, effort=args.effort)
    except ValueError as error:
        parser.error(str(error))
    print(f"Wrote {summary['n_theorems']} theorem receipts per arm to {args.out_dir}")


if __name__ == "__main__":
    main()
