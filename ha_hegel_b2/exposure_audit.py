"""Offline B2 prompt exposure. Fixed responses, no inference or Lean runs."""
from collections import Counter
from dataclasses import asdict
import json

from .doctrine_tree import (DoctrineTree, VerifiedPrefix, diagnose_lean_cliffs,
                            preserve_milestones, project_wormhole, record_theorem_outcome,
                            render_aligned_hegel_state)
from .lean_verifier import LeanVerifyResult
from .runner import _prompt
from .temporal_lemma import PILOT, digest, prepare

KINDS = ("guard", "tactic", "named_api")
HEADER = "Cross-theorem Wormhole priors\n"


def kind(hint):
    if hint.startswith("Verified tactic sequence: "):
        return "tactic"
    if hint.startswith("Worked in Lean v4.15: "):
        return "named_api"
    return "guard"


def visible(doctrine, hints):
    """Count full lines only in the packed priors section, never in the goal or diagnostics."""
    if not hints:
        return [], None
    _, marker, text = doctrine.rpartition(HEADER)
    if not marker or any(not h or "\n" in h for h in hints):
        raise ValueError("unexpected prior format")
    if text == "\n".join(hints):
        return hints, None
    raw = "\n".join(hints)
    if not text.endswith("...") or not raw.startswith(text[:-3]):
        raise ValueError("unexpected clipping behavior")
    end = -1
    complete = []
    for hint in hints:
        start = end + 1
        end = start + len(hint)
        if end > len(text)-3:
            return complete, hint if start < len(text)-3 else None
        complete.append(hint)
    raise ValueError("unexpected clip")


def count(hints):
    tally = Counter(map(kind, hints))
    return {k: tally[k] for k in KINDS}


def timeline(pilot, restart=0):
    """Simulate one legacy restart after K complete problems and then run continuously."""
    tree, log = DoctrineTree(), {}
    for index, (row, receipt) in enumerate(pilot, 1):
        tags = row["domain_tags"]
        attempts = receipt["attempts"]
        if index <= restart:
            last = attempts[-1]
            record_theorem_outcome(tree, tags, LeanVerifyResult(**last["verification"]),
                                   last["proof_body"])
            continue
        hints = project_wormhole(tree, tags)
        if not restart and hints != receipt["wormhole_priors"]:
            raise ValueError(f"unexpected logged priors at {index}")
        prefix, profile, previous = VerifiedPrefix(), [], None
        for attempt in attempts:
            key = index, attempt["turn"]
            doctrine = render_aligned_hegel_state(tree, profile, prefix, hints)
            prompt = _prompt(row, doctrine, previous)
            if prefix.body and prefix.body not in doctrine:
                prompt += f"\n\nFull retained Lean prefix:\n{prefix.body}"
            complete, partial = visible(doctrine, hints)
            log[key] = dict(prompt=digest(prompt.encode()), stored=hints,
                            complete=complete, partial=partial)
            result = LeanVerifyResult(**attempt["verification"])
            profile = diagnose_lean_cliffs(tree, result, tags)
            prefix = preserve_milestones(prefix, attempt["proof_body"], result)
            if ([asdict(c) for c in profile] != attempt["cliffs"]
                    or asdict(prefix) != attempt["best_prefix"]):
                raise ValueError(f"unmatched diagnostics or prefix at {key}")
            previous = attempt
        record_theorem_outcome(tree, tags, result, previous["proof_body"])
    return log


def exposure(log):
    complete = [h for view in log.values() for h in view["complete"]]
    stored = [h for view in log.values() for h in view["stored"]]
    partial = [view["partial"] for view in log.values() if view["partial"]]
    recipients = {}
    for k in KINDS:
        recipients[k] = sorted({i for (i, _), view in log.items()
                                if any(kind(h) == k for h in view["complete"])})
    return dict(prompts=len(log), stored=count(stored), visible_complete=count(complete),
                visible_partial=count(partial), recipients_complete=recipients,
                prompts_with_complete_guard=sum(any(kind(h) == "guard" for h in view["complete"])
                                                for view in log.values()),
                prompts_with_any_prior=sum(bool(view["stored"]) for view in log.values()))


def audit():
    rows, _, _, receipt_hashes = prepare()
    pilot = []
    for i, row in enumerate(rows, 1):
        path = f"arm_ha_hegel/{i:03d}-ha_hegel.json"
        raw = (PILOT / path).read_bytes()
        item = json.loads(raw)
        if digest(raw) != receipt_hashes[path] or item["domain_tags"] != row["domain_tags"]:
            raise ValueError(f"pilot mismatch {i}")
        pilot.append((row, item))
    full = timeline(pilot)
    restarts = []
    for k in range(len(pilot)+1):
        suffix = timeline(pilot, k)
        if suffix.keys() != {key for key in full if key[0] > k}:
            raise ValueError("incomplete replay")
        changed = [key for key, v in suffix.items() if v["prompt"] != full[key]["prompt"]]
        restarts.append(dict(after=k, suffix_prompts=len(suffix), changed_prompts=len(changed),
                             changed_first=[i for i, t in changed if t == 1],
                             changed_tasks=sorted({i for i, _ in changed}),
                             changed_stored=[i for (i, t), v in suffix.items()
                                             if t == 1 and v["stored"] != full[i, t]["stored"]]))
    return dict(mode="archived_ha_fixed_attempts", model_calls=0, lean_calls=0,
                interpretation="One hypothetical restart per row. Prompt reconstruction only. "
                "No inference about changed proofs, actual restarts or billable costs. "
                "Stored counts repeat selected priors on each attempt. Complete counts exclude "
                "truncated hints. Recipients are one-based pilot indices.",
                matched_priors=len(pilot), matched_prefixes=len(full), matched_cliffs=len(full),
                archive_hash=digest(json.dumps(receipt_hashes, sort_keys=True).encode()),
                prompt_hash=digest(json.dumps([v["prompt"] for v in full.values()]).encode()),
                first=exposure({k:v for k, v in full.items() if k[1] == 1}),
                all_turns=exposure(full), single_legacy_restart=restarts)


if __name__ == "__main__":
    print(json.dumps(audit(), separators=(",", ":")))
