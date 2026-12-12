"""Run matched ProofNet-v2 validation arms and write their Lean receipts."""

import argparse
from dataclasses import asdict
from functools import cache
from hashlib import sha256
from pathlib import Path
import re
from textwrap import dedent

from . import checkpoint, lean_preflight, paired, paired_stats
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
ORIGINAL_ARMS = tuple(ARM_NAMES)
LABELS = dict(ARM_NAMES, ha_named="HA-Hegel + first-turn lemma")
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
             tree: DoctrineTree, check_proof, *, saved=None, protocol_hash=None,
             persist=None, target=None) -> dict:
    tags = theorem["domain_tags"]
    if target is not None:
        if theorem["id"] != target["id"] or arm not in paired.ARMS:
            raise ValueError("Wrong paired assignment")
        priors = target["hints"]
    elif arm == paired.NAMED:
        raise ValueError("Named hints require the frozen panel")
    else:
        priors = project_wormhole(tree, tags) if arm == "ha_hegel" else []
    attempts = []
    record = dict(theorem_id=theorem["id"], domain_tags=tags, arm=arm, mode=mode,
                  attempts=attempts, wormhole_priors=priors, protocol_sha256=protocol_hash)
    if target is not None:
        record["named_source"] = target["pilot_source"] if arm == paired.NAMED else None
        if saved is not None and saved["named_source"] != record["named_source"]:
            raise ValueError("Inconsistent hint source")
    if saved is not None and saved["wormhole_priors"] != priors:
        raise ValueError("Inconsistent cross-theorem priors")
    history = saved["attempts"] if saved is not None else []
    received = saved.get("received") if saved is not None else None
    best_prefix, last_profile = VerifiedPrefix(), []
    doctrine = render_static_human_doctrine() if arm == "human" else ""
    for turn in range(1, turns + 1):
        if arm in paired.ARMS:
            doctrine = render_aligned_hegel_state(tree, last_profile, best_prefix, priors)
            if arm == paired.NAMED and turn == 1:
                doctrine += target["line"]
        prompt = _prompt(theorem, doctrine, attempts[-1] if attempts else None)
        if best_prefix.body and best_prefix.body not in doctrine:
            prompt += f"\n\nFull retained Lean prefix:\n{best_prefix.body}"
        fingerprint = sha256(prompt.encode()).hexdigest()
        if target is not None and turn == 1 and fingerprint != target["first"][arm]:
            raise ValueError("Initial prompt differs from the frozen panel")
        replay = turn <= len(history)
        if replay:
            attempt = history[turn-1]
            if (attempt["prompt_sha256"] != fingerprint or
                    attempt["prompt_bytes"] != len(prompt.encode())):
                raise ValueError("Prompt mismatch during replay")
            result = LeanVerifyResult(**attempt["verification"])
            proof_body = attempt["proof_body"]
        else:
            # Until the receipt lands, a killed live process may have consumed a call.
            if persist and mode == "live" and received is None:
                persist(dict(record, pending_turn=turn, pending_prompt_sha256=fingerprint))
            if received is not None:
                if (received["turn"], received["prompt_sha256"]) != (turn, fingerprint):
                    raise ValueError("Received turn does not match the reconstructed prompt")
                response = LLMResponse(**received["response"])
                received = None
            elif mode == "mock":
                response = LLMResponse(_MOCK_TACTICS[(turn - 1) % len(_MOCK_TACTICS)],
                                       dict.fromkeys(USAGE_KEYS, 0), 0.0)
            else:
                try:
                    response = live_response(prompt, effort=effort)
                except (TimeoutError, RuntimeError, ValueError, OSError) as error:
                    # A client failure says nothing about Lean. Usage is unresolved.
                    if persist:
                        persist(dict(record, pending_turn=turn, pending_prompt_sha256=fingerprint,
                                     client_failure=type(error).__name__))
                    raise
                # A verifier crash can now be recovered without repeating the paid turn.
                if persist and target is not None:
                    pending_check = dict(turn=turn, prompt_sha256=fingerprint, response=asdict(response))
                    persist(dict(record, received=pending_check))
            proof_body = ""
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
                if mode == "live" and target is not None:
                    lean_preflight.ensure_verification(result)
            attempt = dict(turn=turn, response=response.text, proof_body=proof_body,
                           usage=response.usage, elapsed_sec=response.elapsed_sec,
                           verification=asdict(result))
            attempt.update(prompt_sha256=fingerprint, prompt_bytes=len(prompt.encode()))
        if arm in paired.ARMS:
            last_profile = diagnose_lean_cliffs(tree, result, tags)
            best_prefix = preserve_milestones(best_prefix, proof_body, result)
            state = dict(cliffs=[asdict(cliff) for cliff in last_profile],
                         best_prefix=asdict(best_prefix))
            if replay and any(attempt[k] != v for k, v in state.items()):
                raise ValueError("Attempt diagnostics mismatch during replay")
            if not replay:
                attempt.update(state)
        attempts.append(attempt)
        if persist and not replay:
            persist(record)
        if result.proved:
            break
    if target is None and arm == "ha_hegel":
        record_theorem_outcome(tree, tags, result, proof_body)
    return record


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
            arm_only_wins=(sum(winners == [arm] for winners in passes.values())
                           if len(arms) > 1 else None),
            missing_usage_turns=sum(a.get("usage_unavailable", False) for run in runs for a in run),
            avg_turns=sum(map(len, runs)) / n_theorems,
            tokens=usage["input_tokens"] + usage["output_tokens"],
            usage=usage,
        )
    return rows


def run_experiment(*, out_dir: Path, mode: str = "mock", arms: tuple[str, ...] | None = None,
                   n_theorems: int = 20, turns: int = 4, effort: str = "medium",
                   paired_panel: bool = False) -> dict:
    if mode not in {"mock", "live"} or effort not in {"low", "medium"}:
        raise ValueError("Expected mock or live mode and low or medium effort")
    if arms is None:
        arms = paired.ARMS if paired_panel else ORIGINAL_ARMS
    if paired_panel:
        if (arms, n_theorems, turns, effort) != (paired.ARMS, 20, 4, "medium"):
            raise ValueError("Frozen comparison requires both paired arms, 20 targets, 4 turns, medium")
    elif not arms or len(set(arms)) != len(arms) or any(arm not in ORIGINAL_ARMS for arm in arms):
        raise ValueError("Select distinct arms from flat, human, ha_hegel")
    if n_theorems < 1 or type(turns) is not int or not 1 <= turns <= 4:
        raise ValueError("B2 requires a positive theorem count and one to four attempts per theorem")

    if paired_panel:
        cohort, design = paired.load()
    else:
        cohort, design = select_pilot_cohort(n=n_theorems), None
    out_dir = Path(out_dir)
    config = checkpoint.protocol(mode, arms, turns, effort, cohort, paired=design)
    if mode == "live":
        if paired_panel:
            paired.bind_campaign(out_dir)
            config["reviewed_head"] = paired.require_review()
            config["lean"] = lean_preflight.preflight()
        config["runtime"] = validate_cli_pin(effort)
    with checkpoint.locked_run(out_dir, config, cohort) as (signature, saved):
        return _run_cohort(cohort, out_dir, config, signature, saved)


def _run_cohort(cohort, out_dir, config, signature, saved):
    arms, mode = tuple(config["arms"]), config["mode"]
    turns, effort, n_theorems = config["turns"], config["effort"], len(cohort)
    tree, records = DoctrineTree(), []
    check_proof = cache(verify_proof) if mode == "mock" else verify_proof
    for index, theorem in enumerate(cohort, 1):
        target = config["paired"]["targets"][index-1] if config["paired"] else None
        for arm in checkpoint.arm_order(config, index):
            out_path = out_dir / f"{index:03d}-{arm}.json"
            state = DoctrineTree() if target else tree
            record = _run_arm(theorem, arm, mode, turns, effort, state, check_proof, target=target,
                              saved=saved.get(out_path), protocol_hash=signature,
                              persist=lambda value: checkpoint.save(out_path, value))
            records.append(record)

    rows = _leaderboard(records, arms, n_theorems)
    summary = dict(mode=mode, split="validation", effort=effort, turns=turns,
                   n_theorems=n_theorems, theorem_ids=[row["id"] for row in cohort], arms=rows)
    if config["paired"]:
        summary["paired"] = paired_stats.summarize(records, config["paired"]["targets"])
        summary["protocol_sha256"] = signature
    checkpoint.write_json(out_dir / "summary.json", summary)
    markdown = [
        "# ProofNet-v2 validation pilot",
        "",
        f"{n_theorems} theorems · {mode} mode · {turns} turns per theorem",
        "",
        "| Arm | Turn-1 Pass | Final Pass | Arm-Only Wins | Avg Turns | Tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, row in rows.items():
        wins = row['arm_only_wins'] if row['arm_only_wins'] is not None else '—'
        markdown.append(f"| {LABELS[arm]} | {row['turn_1_pass']}/{n_theorems} | "
                        f"{row['final_pass']}/{n_theorems} | {wins} | "
                        f"{row['avg_turns']:.2f} | {row['tokens']:,} |")
    if any(row["missing_usage_turns"] for row in rows.values()):
        markdown.append("\nToken totals exclude attempts without usage receipts.")
    if config["paired"]:
        counts = summary["paired"]["primary"]["lean_timeout_steps"]
        markdown.append(f"\nLean timeouts (attempts) — HA {len(counts['ha_hegel'])}, "
                        f"HA + lemma {len(counts['ha_named'])}. See summary.json for positions.")
        if any(counts.values()):
            markdown.append("Only verified proofs count. Full-panel sign test withheld due to timeouts.")
    (out_dir / "summary.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--paired", action="store_true", help="Use the frozen fixed-history panel")
    parser.add_argument("--arms")
    parser.add_argument("--n-theorems", type=int, default=20)
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--effort", choices=("low", "medium"), default="medium")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        arms = tuple(a.strip() for a in args.arms.split(",")) if args.arms is not None else None
        summary = run_experiment(out_dir=args.out_dir, mode=args.mode, arms=arms,
                                 paired_panel=args.paired,
                                 n_theorems=args.n_theorems, turns=args.turns, effort=args.effort)
    except ValueError as error:
        parser.error(str(error))
    print(f"Wrote {summary['n_theorems']} theorem receipts per arm to {args.out_dir}")


if __name__ == "__main__":
    main()
