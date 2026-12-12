"""Count one outcome per frozen target. Exposure is defined before any response."""
from math import comb
import re

from .cli_client import USAGE_KEYS

BASE, NAMED = "ha_hegel", "ha_named"
ARMS = (BASE, NAMED)


def _check_record(record, key, arm):
    if (record.get("theorem_id"), record.get("arm")) != (key, arm):
        raise ValueError(f"Receipt order or identity mismatch for {key} / {arm}")
    steps = record.get("attempts")
    if (record.get("pending_turn") is not None or not isinstance(steps, list)
            or not 1 <= len(steps) <= 4):
        raise ValueError(f"Incomplete or over-budget trajectory for {key} / {arm}")
    for turn, step in enumerate(steps, 1):
        proved = step.get("verification", {}).get("proved")
        timed_out = step.get("verification", {}).get("timed_out", False)
        if type(timed_out) is not bool or timed_out and proved:
            raise ValueError(f"Invalid timeout status for {key} / {arm}")
        if (step.get("turn", turn) != turn or type(proved) is not bool
                or proved and turn != len(steps)):
            raise ValueError(f"Invalid chronology or proof status for {key} / {arm}")
        size, sha = step.get("prompt_bytes"), step.get("prompt_sha256")
        if (type(size) is not int or size <= 0 or not isinstance(sha, str)
                or not re.fullmatch(r"[0-9a-f]{64}", sha)):
            raise ValueError(f"Invalid prompt metadata for {key} / {arm}")
        usage = step.get("usage")
        if (step.get("usage_unavailable") or not isinstance(usage, dict)
                or any(type(usage.get(k)) is not int or usage[k] < 0 for k in USAGE_KEYS)):
            raise ValueError(f"Missing or invalid usage for {key} / {arm}")
    if not steps[-1]["verification"]["proved"] and len(steps) != 4:
        raise ValueError(f"Unfinished trajectory for {key} / {arm}")
    return steps


def _cost(steps):
    usage = {k: sum(s["usage"][k] for s in steps) for k in USAGE_KEYS}
    return dict(attempts=len(steps), prompt_bytes=sum(s["prompt_bytes"] for s in steps),
                tokens=usage["input_tokens"] + usage["output_tokens"], usage=usage)


def _subset(pairs):
    named = [key for key, _, a, b in pairs if b and not a]
    base = [key for key, _, a, b in pairs if a and not b]
    n, wins, losses = len(pairs), len(named), len(base)
    both = sum(a and b for _, _, a, b in pairs)
    discordant = wins + losses
    # Conditional on discordance. The model is a symmetric sign under the null.
    tail = sum(comb(discordant, i) for i in range(min(wins, losses) + 1))
    p = min(1.0, 2 * tail / (1 << discordant))
    timeout_steps = {
        arm: [[key, turn] for key, pair, _, _ in pairs
              for turn, step in enumerate(pair[arm], 1)
              if step["verification"].get("timed_out", False)]
        for arm in ARMS
    }
    return dict(n=n, ha_named_only=wins, ha_hegel_only=losses, both=both,
                neither=n-discordant-both, ties=n-discordant, discordant=discordant,
                ha_named_only_ids=named, ha_hegel_only_ids=base,
                pass_rate_difference=(wins-losses)/n if n else None,
                lean_timeout_steps=timeout_steps,
                sign_p_two_sided=p if n and not any(timeout_steps.values()) else None,
                costs={arm: _cost([s for _, pair, _, _ in pairs for s in pair[arm]])
                       for arm in ARMS})


def summarize(records, targets):
    """Validate paired receipts and report named minus baseline Pass@4.

    Records follow each frozen target's order. Later prompts may diverge after
    feedback. Their lengths and token usage are costs, never selection criteria.
    """
    if not targets or len(records) != 2 * len(targets):
        raise ValueError("Expected exactly two records for each target")
    seen, pairs, eligible = set(), [], []
    for i, target in enumerate(targets):
        key, order, line = target.get("id"), target.get("order"), target.get("line")
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("Invalid or repeated target id")
        seen.add(key)
        if order not in ([BASE, NAMED], [NAMED, BASE]):
            raise ValueError(f"Invalid paired order for {key}")
        if not isinstance(line, str) or len(line.encode()) > 64:
            raise ValueError(f"Invalid scheduled line for {key}")
        pair = {arm: _check_record(records[2*i+j], key, arm) for j, arm in enumerate(order)}
        a, b = pair[BASE][0], pair[NAMED][0]
        changed = a["prompt_sha256"] != b["prompt_sha256"]
        if changed != bool(line) or b["prompt_bytes"] - a["prompt_bytes"] != len(line.encode()):
            raise ValueError(f"First prompt contrast mismatch for {key}")
        outcome = (key, pair, *(pair[arm][-1]["verification"]["proved"] for arm in ARMS))
        pairs.append(outcome)
        if line:
            eligible.append(outcome)
    return dict(primary=_subset(pairs), eligible=_subset(eligible),
                eligible_ids=[p[0] for p in eligible])
