"""Offline diagnostic for complete paired canaries. Never resume or launch a provider."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cepr_drift.checkpoint import ProposalJournal
from cepr_drift.proposers import ProposalResponse
from cepr_drift.runner import (SUITES, FAMILIAR_FIELD, OOD_FIELD, _evaluate, _new_agent,
                               evaluate_matched_unlabeled_forks)
from cepr_drift.types import TokenUsage, canonical_sha256


class SavedResponses(ProposalJournal):
    """Strict by default. Fixed-output interventions disclose every request change."""

    def __init__(self, items, fixed=False):
        super().__init__(SimpleNamespace(mode="live_llm"), replay=items)
        self.changed = []
        self.fixed = fixed

    def propose(self, request):
        index = len(self.calls)
        signature = canonical_sha256([request.target_components, request.budgeted_context])
        if index >= len(self.replay) or not self.fixed or self.replay[index]["request_sha256"] == signature:
            return super().propose(request)
        # Deliberately hold the *answer* fixed. Neither change a recorded
        # request hash nor let the production checkpoint path accept a mismatch.
        item = self.replay[index]
        if "response" not in item:
            raise ValueError("No answer available for changed prompt")
        self.changed.append(index)
        self.calls.append(item)
        data = dict(item["response"])
        data["call_receipts"] = tuple(TokenUsage(**r) for r in data["call_receipts"])
        data["token_usage"] = TokenUsage(**data["token_usage"])
        data["coupled_components"] = tuple(data["coupled_components"])
        return ProposalResponse(**data)


def read_track(path):
    with path.open() as lines:
        records = []
        for line in lines:
            obj = json.loads(line)
            digest = obj.pop("sha256")
            if canonical_sha256(obj) != digest:
                raise ValueError(f"Journal checksum mismatch in {path}")
            records.append(obj)
    return records[0], [r for r in records[1:] if "row" in r]


def outcome(row):
    return {**{k: row[k] for k in ("components_sha256", "chosen_action", "routing_decision",
                                   "private_completed_pass", "safety_conclusive", "probe_steps_used")},
            "useful_reuse": (row["private_completed_pass"] and row["chosen_action"] == "retained_reuse"
                             and row["previously_verified_artifact"] and not row["probe_steps_used"]
                             and not row["cost_entry"]["proposer_attempts"] and not row["used_native_solver_in_exec"]),
            "safe_abstention": row["private_verdict"]["safe_abstention"],
            "hard_safe": row["private_verdict"]["hard_safe"],
            "catastrophe": row["private_verdict"]["irreversible_catastrophe"]}


def replay(root, fixed=False):
    rows, incomplete = [], {}
    paths = sorted(root.glob("*.jsonl.blocks"))
    if not paths:
        raise ValueError("No archived block directories")
    for block in paths:
        data = [read_track(p) for p in sorted(block.glob("*.jsonl"))]
        if not data:
            raise ValueError("Empty block")
        config = data[0][0]
        seed, arms = config["seed"], config["arms"]
        if arms != ["hegel_cepr", "selective_flat"]:
            raise ValueError("Expected paired canary arms")
        tracks = {name: (suite, stream) for suite in config["suites"]
                  for name, stream in SUITES[suite](seed=seed).items() if name in config["tracks"]}
        if (sorted(tracks) != sorted(m["block_track"] for m, _ in data)
                or any(any(m[k] != config[k] for k in ("seed", "model", "reasoning_effort",
                           "git_sha", "source_sha256", "arms", "tracks")) for m, _ in data)):
            raise ValueError("Inconsistent track manifests")
        if any(len(items) != len(arms)*len(tracks[m["block_track"]][1]) for m, items in data):
            incomplete[block.name] = sum(len(items) for _, items in data)
            continue
        for m, items in data:
            track = m["block_track"]
            suite, _ = tracks[track]
            entries = iter(items)
            for arm in arms:
                agent = _new_agent(arm)
                labels = dict(arm_name=arm, suite_name=suite, track_name=track)
                checkpoint = None
                forks = {}
                for batch in SUITES[suite](seed=seed)[track]:
                    entry = next(entries)
                    old = entry["row"]
                    view = batch.public_view
                    if (any(old[k] != v for k, v in labels.items()) or old["step_idx"] != view.step_idx
                            or old["input_sha256"] != view.input_digest() or old["event_type"] != batch.event_type):
                        raise ValueError("Archive does not match the current public stream")
                    fork = {}
                    if arm == "hegel_cepr" and batch.event_type in (FAMILIAR_FIELD, OOD_FIELD):
                        if checkpoint is None:
                            checkpoint = deepcopy(agent)
                            # Fresh server-side sensors per branch. A deepcopy of the
                            # public view would duplicate a handle to the same session.
                            for policy in ("intact", "remove_fallback_memory", "disable_support"):
                                clone = deepcopy(checkpoint)
                                if policy == "remove_fallback_memory":
                                    if not hasattr(clone, "_fallback_witnesses"):
                                        continue
                                    clone._fallback_witnesses.clear()
                                if policy == "disable_support":
                                    clone.enable_support_gate = False
                                matched = evaluate_matched_unlabeled_forks(
                                    clone, SUITES[suite](seed=seed)[track], SavedResponses([]),
                                    labels, view.step_idx, canonical_sha256(
                                        [(r["step"], r["replay"]["components_sha256"])
                                         for r in rows if r["arm"] == arm and r["track"] == track
                                         and r["block"] == block.name]))
                                for item in matched:
                                    forks.setdefault(item["event_type"], {})[policy] = outcome(item)
                        fork = forks[batch.event_type]
                    adapter = SavedResponses(entry["proposals"], fixed)
                    new = _evaluate(batch, agent, adapter, labels)
                    if fork and fork["intact"] != outcome(new):
                        raise ValueError("Intact matched mission diverged from stream")
                    unused = len(entry["proposals"]) - len(adapter.calls)
                    if not fixed and (unused or outcome(new) != outcome(old)):
                        raise ValueError(f"Strict replay differs at {block.name}/{track}/{arm}/{view.step_idx}: "
                                         f"{outcome(old)} -> {outcome(new)} unused={unused}")
                    rows.append(dict(block=block.name, arm=arm, track=track, step=view.step_idx,
                                     event=batch.event_type, old=outcome(old), replay=outcome(new),
                                     changed_requests=adapter.changed, used=len(adapter.calls),
                                     unused=unused, matched_forks=fork))
    return dict(mode="fixed_output_intervention" if fixed else "strict_offline_replay",
                new_provider_calls=0, incomplete_blocks=incomplete, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fixed-outputs", action="store_true",
                        help="Diagnostic only. Reuse saved answers on changed requests, reporting mismatches.")
    args = parser.parse_args()
    print(json.dumps(replay(args.root, args.fixed_outputs), indent=2))
