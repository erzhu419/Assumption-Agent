"""DEV-only greedy diagnostics for an existing closed_menu_v2 adapter.

Run with --adapter PATH_TO_STEP_128 --output-dir DIR. The default manifest is
the canonical TRAIN/DEV release. No training records are rendered or sampled.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import permutations
from pathlib import Path
from random import Random
from statistics import fmean

from . import _g1_model, _g1_training, g1_eval
from ._g1_option_a import closed_menu_prompt, parse_closed_menu_v2_output
from ._g1_policy import _commit_cost
from ._g1_public import TokenBudgetError, encode_prompt
from ._g1_rivals import RIVAL_ARMS, RivalSession, strip_tree_parent_links
from .canary import DEFAULT_MODEL
from .g1_data import build_release_manifest, dev_families, load_release_manifest
from .g1_env import make_episode
from .manifest import Split, SplitCustodyError
from .schema_lift import BinOp, Const, ConvertScale, Field, LookupMap, SchemaAST, SortByKey, StateField
from .types import ActionVerb, EpisodeState, parse_wire_actions


ARMS = ("hegel_o2o", *RIVAL_ARMS)
CONDITIONS = ("original", "masked_p", "shuffled_p", "accepted_receipt")
PROTOCOL = "closed_menu_v2"
_FRONTIER = re.compile(r"^((?P<handle>\S+) v\d+ role=\S+ p=)(?P<parent>\S+)$", re.MULTILINE)
_APPROVED_HASHES = {
    "shared_dataset_sha256": "3ae2f1ecd3f3476213f4331ccf10366cf211182e18e0f0ed91883176fa1b2697",
    "shared_preference_sha256": "c2df9b1e32ab432384be9a8e2b1b1359572c13e613a0c50fa51355493e9bbd93",
}


def _require_dev(split):
    if split != Split.DEV:
        raise SplitCustodyError("Frozen diagnostics require split=dev")


def _expected_stage(arm, stage):
    # TrainingArm.stage qualifies the two rival exports with their arm names.
    return f"{stage}_{arm}" if arm in RIVAL_ARMS and stage in ("rloo", "sft") else stage


def _check_provenance(metadata, expected_stage, expected_adapter_sha256):
    if "stage" in metadata and metadata["stage"] != expected_stage:
        raise ValueError(f"Adapter stage mismatch, expected {expected_stage}")
    if expected_adapter_sha256 is not None and (
            not re.fullmatch(r"[0-9a-f]{64}", expected_adapter_sha256)
            or metadata.get("adapter_sha256") != expected_adapter_sha256):
        raise ValueError("Adapter SHA-256 mismatch")
    for key, approved in _APPROVED_HASHES.items():
        if key in metadata and metadata[key] != approved:
            raise ValueError(f"Unapproved {key}")


class _DevOnly(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        # A type converter would turn SplitCustodyError into SystemExit.
        _require_dev(values)
        setattr(namespace, self.dest, values)


def masked_p(prompt):
    """Give every parent field, including the root marker, the same width."""
    return _FRONTIER.sub(r"\g<1>_____", prompt)


def shuffled_p(prompt, parent_id, *, stats=None):
    """Maximize changed parent fields subject to multiplicities and no self-links."""
    rows = list(_FRONTIER.finditer(prompt))
    if not rows:
        return prompt
    handles = [m["handle"] for m in rows]
    parents = [m["parent"] for m in rows]
    counts = Counter(parents)

    # A G1 page has at most six rows. Exhaust the distinct permutations in
    # seeded order so ties are reproducible and even a pure star is legal.
    order = parents.copy()
    Random(f"g1/shuffled_p/{parent_id}").shuffle(order)

    def changed(values):
        return sum(a != b for a, b in zip(parents, values))

    legal = (p for p in dict.fromkeys(permutations(order))
             if all(h != v for h, v in zip(handles, p)))
    shuffled = max(legal, key=changed, default=None)
    if shuffled is None:
        raise ValueError("No self-loop-free assignment of the supplied parents")
    if stats is not None:
        changes = changed(shuffled)
        stats["frontiers"] += 1
        stats["total_frontier_edges"] += len(rows)
        stats["changed_edges"] += changes
        stats["self_loop_count"] += sum(h == v for h, v in zip(handles, shuffled))
        stats["multiset_preserved"] += Counter(shuffled) == counts
        stats["star_degenerate_frontiers"] += 2 * max(counts.values()) > len(rows)
        stats["unchangeable_frontiers"] += changes == 0
    values = iter(shuffled)
    return _FRONTIER.sub(lambda m: m[1] + next(values), prompt)


def _lineage_stats(stats):
    edges, frontiers = stats["total_frontier_edges"], stats["frontiers"]
    return dict(frontiers=frontiers, total_frontier_edges=edges, changed_edges=stats["changed_edges"],
                changed_edge_fraction=stats["changed_edges"] / edges if edges else 0.0,
                self_loop_count=stats["self_loop_count"],
                multiset_preserved_fraction=stats["multiset_preserved"] / frontiers if frontiers else 1.0,
                star_degenerate_frontiers=stats["star_degenerate_frontiers"],
                unchangeable_frontiers=stats["unchangeable_frontiers"])


def _prompt_stats(stats):
    count = stats["prompt_count"]
    return dict(prompt_count=count, mean_prompt_tokens=stats["prompt_tokens"] / count if count else 0.0,
                max_prompt_tokens=stats["max_prompt_tokens"],
                budget_overflow_count=stats["budget_overflow_count"],
                retrieval_truncation_count=stats["retrieval_truncation_count"])


def reserve_cue(prompt, state):
    remaining, cost = state.remaining_budget, _commit_cost(state)
    cue = f"reserve: remaining={remaining} submit_cost={cost} spendable={max(0, remaining - cost)}"
    header = prompt.index(f"{state.domain} L=")
    end = prompt.index("\n", header)
    return prompt[:end] + "\n" + cue + prompt[end:]


def _artifact_summary(artifact):
    """Read only the proposed literal or program. Never infer a missing parameter."""
    if type(artifact) in (int, Fraction):
        return f"bias={artifact}"
    if not isinstance(artifact, SchemaAST):
        # The D2 patch is the literal 'square.increment' and carries no c.
        return str(artifact)
    root = artifact.root
    if isinstance(root, ConvertScale) and isinstance(root.scale, LookupMap):
        factors = [value for _, value in root.scale.entries if value != 1]
        if len(factors) == 1:
            return f"scale={factors[0]}"
    if isinstance(root, SortByKey) and isinstance(root.records, Field) and isinstance(root.rank, Field):
        return f"SortByKey({root.records.name},{root.rank.name})"
    if isinstance(root, BinOp) and root.operator == "+":
        lag = BinOp("-", Field("x"), StateField("prev_x"))
        for term in (root.left, root.right):
            if term == lag:
                return "beta=1"
            if isinstance(term, BinOp) and term.operator == "*":
                for factor, expr in ((term.left, term.right), (term.right, term.left)):
                    if isinstance(factor, Const) and expr == lag:
                        return f"beta={factor.value}"
    return type(root).__name__


def accepted_receipt(action, state):
    """Join the immediately preceding actor proposal to its public host receipt."""
    if (action is None or action.verb is not ActionVerb.AUFHEBUNG_LIFT
            or action.payload.mode not in ("patch", "schema_lift") or not state.receipts):
        return None
    receipt = state.receipts[-1]
    if not receipt.accepted or receipt.verb is not action.verb or receipt.handle != action.target_id:
        return None
    version = next((f"@v{n.version}" for n in state.frontier if n.handle == receipt.handle), "")
    return (f"accepted lift target={receipt.handle}{version} mode={action.payload.mode} "
            f"val={_artifact_summary(action.payload.artifact)} receipt=v1")


def _batch_driver(model, arm, profile, parent_ids, condition, memory_bank, *, stats=None):
    """Keep public turn history separate for every live row, including paired views."""
    if stats is None:
        stats = Counter()
    rivals = [RivalSession(arm, memory_bank, protocol=PROTOCOL) if arm in RIVAL_ARMS else None
              for _ in parent_ids]
    proposals = [None] * len(parent_ids)
    receipts = [[] for _ in parent_ids]

    def request_for(i, state, messages):
        query = messages[0]["content"]
        if rivals[i]:
            query = strip_tree_parent_links(query)
        public = closed_menu_prompt(arm, query)
        if condition == "masked_p":
            public = masked_p(public)
        elif condition == "shuffled_p":
            public = shuffled_p(public, parent_ids[i], stats=stats)
        elif condition == "reserve_cue":
            public = reserve_cue(public, state)
        elif condition == "accepted_receipt":
            line = accepted_receipt(proposals[i], state)
            if line:
                receipts[i].append(line)
            if receipts[i]:
                public += "\n" + "\n".join(receipts[i])
        # Match RivalSession's retrieval query and ranking. Reserve space for
        # all public information and cues before fitting whole memory entries.
        entries = rivals[i].bank.retrieve(query, top_k=4) if arm == "flat_memory" else ()
        while True:
            block = ""
            if arm == "flat_memory":
                block = "\n[FLAT_MEMORY]\n" + "\n".join(
                    f"{e.entry_id} {e.domain} {e.text}" for e in entries)
            request = [dict(role="user", content=public + block)]
            try:
                _, ids = encode_prompt(model.tokenizer, request)
            except TokenBudgetError:
                if not entries:
                    raise
                entries = entries[:-1]
                stats["retrieval_truncation_count"] += 1
                continue
            stats["prompt_count"] += 1
            stats["prompt_tokens"] += len(ids)
            stats["max_prompt_tokens"] = max(stats["max_prompt_tokens"], len(ids))
            return request

    def generate(indices, states, messages):
        results = [None] * len(indices)
        slots, requests = [], []
        for slot, i in enumerate(indices):
            try:
                request = request_for(i, states[slot], messages[slot])
            except TokenBudgetError:
                continue
            slots.append(slot)
            requests.append(request)
        if not requests:
            return results
        # Greedy decoding consumes no RNG. ModelBundle runs under no_grad and
        # frozen=True would disable the very adapter being diagnosed.
        outputs = g1_eval._generate_batch(
            model, requests, generators=[None] * len(requests), temperature=profile.temperature,
            greedy=True, max_new_tokens=profile.max_new_tokens, frozen=False, return_logprobs=False,
            allow_mem=arm == "flat_memory", allow_short_schema=arm in RIVAL_ARMS,
            protocol=PROTOCOL, arm=arm, syntax_only=profile.syntax_only)
        for slot, output in zip(slots, outputs, strict=True):
            if output is None:
                continue
            i = indices[slot]
            if rivals[i]:
                _, wire, _ = rivals[i].consume(states[slot], output.text)
            else:
                _, wire, _ = parse_closed_menu_v2_output(arm, output.text)
            if condition == "accepted_receipt":
                proposals[i] = parse_wire_actions(wire)[0] if wire.startswith("<aufhebung_lift>") else None
            results[slot] = g1_eval._Generation(output.prompt, output.text, wire, output.actor_ids,
                                                output.stop_reason)
        return results

    return generate


def _metrics(rows, original, n_boot):
    result = {"episodes": len(rows)}
    intervals = {}
    for metric in next(iter(rows.values())):
        values = {parent: row[metric] for parent, row in rows.items()}
        result[metric] = fmean(values.values())
        if original is not None:
            baseline = {parent: original[parent][metric] for parent in rows}
            delta, low, high = g1_eval.paired_family_bootstrap_ci(values, baseline, n_boot=n_boot)
            intervals[metric] = dict(delta=delta, ci95=[low, high])
    if intervals:
        result["paired_family_bootstrap_ci"] = intervals
    return result


def _summarize(parents, results, original, n_boot):
    rows, domains, regimes = {}, defaultdict(dict), defaultdict(dict)
    for spec, (outcome, _) in zip(parents, results, strict=True):
        row = dict(mean_net_utility=outcome.net_utility, mean_delivery_accuracy=outcome.delivery_accuracy,
                   coverage_rate=1 - outcome.violations["coverage_deficit"],
                   collateral_harm_rate=outcome.violations["collateral_harm"])
        rows[spec.parent_id] = row
        domains[spec.domain][spec.parent_id] = row
        regimes[f"{spec.domain}/{spec.regime}"][spec.parent_id] = row

    def grouped(groups):
        return {key: _metrics(group, original, n_boot) for key, group in groups.items()}

    return dict(overall=_metrics(rows, original, n_boot), per_domain=grouped(domains),
                per_regime=grouped(regimes)), rows


def binding_decomposition(pairs, results):
    """Decompose ordered original/swapped views using the existing G1 crossover criterion."""
    for pair in pairs:
        for view in pair:
            _require_dev(view.split)
    counts = dict(total_orientations=2 * len(pairs), total_pairs=len(pairs),
                  first_probe_optimal_orientations=0, both_first_probes_optimal_pairs=0,
                  post_purchase_extra_probe_orientations=0, post_purchase_budget_exhausted_orientations=0,
                  post_purchase_abstain_orientations=0, post_purchase_commit_attempted_orientations=0,
                  post_purchase_commit_valid_orientations=0, complete_crossover_pairs=0)
    regret = Fraction()
    results = iter(results)
    # The view stream is flat so a generation batch can end halfway through a pair.
    for pair, original, swapped in zip(pairs, results, results, strict=True):
        both_optimal = complete = True
        for view, (outcome, turns) in zip(pair, (original, swapped), strict=True):
            state = make_episode(view).public_state()
            first = turns[0].get("probe_bit") if turns else None
            success, loss = g1_eval._binding_score(state, first, outcome)
            regret += loss
            optimal = first is not None and loss == 0
            counts["first_probe_optimal_orientations"] += optimal
            both_optimal &= optimal
            complete &= success
            if not any("probe_bit" in turn for turn in turns):
                continue
            # Activations include parsed attempts that raised a host error, even
            # when no second probe observation or terminal seal was produced.
            acts = outcome.mechanism_activations
            counts["post_purchase_extra_probe_orientations"] += acts["probe"] > 1
            counts["post_purchase_budget_exhausted_orientations"] += outcome.budget_exhausted
            counts["post_purchase_abstain_orientations"] += acts["abstain"] > 0
            counts["post_purchase_commit_attempted_orientations"] += acts["commit"] > 0
            valid = (outcome.state is EpisodeState.SEALED_COMMITTED and outcome.parse_ok
                     and outcome.exec_ok and not outcome.budget_exhausted)
            counts["post_purchase_commit_valid_orientations"] += valid
        counts["both_first_probes_optimal_pairs"] += both_optimal
        counts["complete_crossover_pairs"] += complete
    counts["post_purchase_commit_execution_failed_orientations"] = (
        counts["post_purchase_commit_attempted_orientations"] - counts["post_purchase_commit_valid_orientations"])
    counts["mean_first_action_regret"] = float(regret / (2 * len(pairs))) if pairs else None
    return counts


def _markdown(report):
    lines = ["# Frozen adapter diagnostics", "",
             f"DEV · {report['arm']} · greedy · syntax constraint {report['profile']['syntax_only']}", "",
             "## Lineage and accepted receipts", "",
             "| Condition | N | Utility | Delivery | Coverage | Harm | Δ utility vs original (95% CI) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for condition, summary in report["conditions"].items():
        row = summary["overall"]
        delta = "—"
        if condition != "original":
            ci = row["paired_family_bootstrap_ci"]["mean_net_utility"]
            low, high = ci["ci95"]
            delta = f"{ci['delta']:+.4f} [{low:+.4f}, {high:+.4f}]"
        lines.append(f"| {condition} | {row['episodes']} | {row['mean_net_utility']:.4f} | "
                     f"{row['mean_delivery_accuracy']:.2%} | {row['coverage_rate']:.2%} | "
                     f"{row['collateral_harm_rate']:.2%} | {delta} |")
    lines += ["", "The JSON report includes domain and regime breakdowns and paired intervals for all metrics."]
    if "shuffled_p" in report["conditions"]:
        lines += ["", "### Shuffled parent fields", "",
                  "Counts cover visible frontiers on each turn, including the root marker. "
                  "A majority parent prevents complete derangement. A pure star permits no change "
                  "without a self-loop.", "", "| Measure | Value |", "|---|---:|"]
        for key, value in report["conditions"]["shuffled_p"]["lineage"].items():
            lines.append(f"| {key} | {value} |")
    lines += ["", "## Tokenized prompts", "",
              "Lengths cover budgeted requests including the chat template. "
              "Retrieval truncations count omitted memory entries. "
              "Overflows count requests that could not be served within the budget.", "",
              "| Condition | Prompts | Mean tokens | Max tokens | Overflows | Retrieval truncations |",
              "|---|---:|---:|---:|---:|---:|"]
    prompts = {key: row["prompt_stats"] for key, row in report["conditions"].items()}
    prompts.update({f"binding / {key}": row for key, row in report["binding_prompt_stats"].items()})
    for name, row in prompts.items():
        lines.append(f"| {name} | {row['prompt_count']} | {row['mean_prompt_tokens']:.2f} | "
                     f"{row['max_prompt_tokens']} | {row['budget_overflow_count']} | "
                     f"{row['retrieval_truncation_count']} |")
    if report["profile"]["syntax_only"]:
        lines += ["", "At decoding step 240, nonempty reasoning is forced to close. "
                  "This can block a split comparison that would be legal before the cap."]
    lines += ["", "## Binding demand at B=1/5", "", "| Measure | Original | Reserve cue |", "|---|---:|---:|"]
    binding = report["binding_demand"]
    for key, value in binding["original"].items():
        lines.append(f"| {key} | {value} | {binding['reserve_cue'][key]} |")
    return "\n".join(lines) + "\n"


def run_diagnostics(manifest, model, *, output_dir, split=Split.DEV, arm="hegel_o2o",
                    conditions=CONDITIONS, limit=None, batch_size=8, flat_memory_bank=None,
                    precision="auto", syntax_only=False, n_boot=2000, expected_stage="rloo",
                    expected_adapter_sha256=None):
    """Evaluate a loaded adapter or a CPU double implementing generate_batch."""
    _require_dev(split)
    if any(count for key, count in manifest.split_counts.items() if key not in (Split.TRAIN, Split.DEV)):
        raise SplitCustodyError("Expected a TRAIN/DEV-only manifest")
    if arm not in ARMS or getattr(model, "adapter_arm", arm) != arm:
        raise ValueError("Expected a matching learned arm")
    if getattr(model, "adapter_protocol", PROTOCOL) != PROTOCOL:
        raise ValueError("Expected a closed_menu_v2 adapter")
    expected_stage = _expected_stage(arm, expected_stage)
    provenance = dict(getattr(model, "training_provenance", {}))
    for key in _APPROVED_HASHES:
        if hasattr(model, key):
            if key in provenance and provenance[key] != getattr(model, key):
                raise ValueError(f"Inconsistent {key}")
            provenance[key] = getattr(model, key)
    metadata = dict(provenance, adapter_sha256=getattr(model, "reference_sha256", None))
    if hasattr(model, "adapter_stage"):
        metadata["stage"] = model.adapter_stage
    _check_provenance(metadata, expected_stage, expected_adapter_sha256)
    if isinstance(conditions, str):
        conditions = tuple(name.strip() for name in conditions.split(","))
    if not conditions or not set(conditions) <= set(CONDITIONS):
        raise ValueError("Unknown or empty diagnostic conditions")
    if any(type(n) is not int or n < 1 for n in (batch_size, n_boot, limit if limit is not None else 1)):
        raise ValueError("Batch size, bootstrap draws and limit must be positive")
    bank_digest = getattr(model, "flat_memory_bank_sha256", None)
    if arm == "flat_memory" and bank_digest:
        if flat_memory_bank is None:
            flat_memory_bank = _g1_training.load_flat_memory_bank(
                model.adapter_path, expected_sha256=bank_digest, flat_memory_bank_path=model.flat_memory_bank_path)
        elif flat_memory_bank.bank_sha256() != bank_digest:
            raise ValueError("Adapter and flat memory bank SHA-256 mismatch")
    profile = g1_eval.InferenceProfile(precision=precision, protocol=PROTOCOL, syntax_only=syntax_only)
    dev = dev_families(manifest)
    if not dev:
        raise SplitCustodyError("Empty DEV split")
    parents = dev[:limit]
    pairs = [g1_eval._binding_views(p) for p in dev if p.regime == "demand_twin"][:limit]

    def evaluate(specs, condition, stats):
        for start in range(0, len(specs), batch_size):
            batch = specs[start:start + batch_size]
            driver = _batch_driver(model, arm, profile, [p.parent_id for p in batch],
                                   condition, flat_memory_bank, stats=stats)
            results = g1_eval.run_live_episodes(batch, driver, tokenizer=model.tokenizer,
                                                max_turns=profile.max_turns, split=Split.DEV)
            for outcome, turns in results:
                # Match g1_eval._parent_result, including section overflows that
                # stop a host before the batch driver receives its next request.
                if outcome.truncated and len(turns) < profile.max_turns:
                    stats["budget_overflow_count"] += 1
                yield outcome, turns

    report = dict(split="dev", arm=arm, manifest_digest=manifest.manifest_digest(),
                  adapter_sha256=getattr(model, "reference_sha256", None),
                  adapter_stage=getattr(model, "adapter_stage", None),
                  expected_stage=expected_stage, expected_adapter_sha256=expected_adapter_sha256,
                  flat_memory_bank_sha256=bank_digest, training_provenance=provenance,
                  profile=vars(profile), batch_size=batch_size, bootstrap_draws=n_boot,
                  conditions={}, binding_demand={}, binding_prompt_stats={})
    original = None
    for condition in dict.fromkeys(("original", *conditions)):
        stats = Counter()
        summary, rows = _summarize(parents, evaluate(parents, condition, stats), original, n_boot)
        summary["prompt_stats"] = _prompt_stats(stats)
        if condition == "shuffled_p":
            summary["lineage"] = _lineage_stats(stats)
        report["conditions"][condition] = summary
        if condition == "original":
            original = rows
    views = [view for pair in pairs for view in pair]
    for condition in ("original", "reserve_cue"):
        stats = Counter()
        report["binding_demand"][condition] = binding_decomposition(pairs, evaluate(views, condition, stats))
        report["binding_prompt_stats"][condition] = _prompt_stats(stats)
    output = Path(output_dir)
    _g1_training.write_json(output / "frozen_diag_report.json", report)
    with _g1_training.atomic_file(output / "frozen_diag_report.md") as tmp:
        tmp.write_text(_markdown(report), encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="dev", action=_DevOnly)
    parser.add_argument("--manifest-path", type=Path)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--expected-stage", default="rloo",
                        help="Expected training stage or fully qualified rival stage (default rloo)")
    parser.add_argument("--expected-adapter-sha256", help="Pin the frozen adapter weights to this digest")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--flat-memory-bank", type=Path)
    parser.add_argument("--arm", choices=ARMS, default="hegel_o2o")
    parser.add_argument("--conditions", default=",".join(CONDITIONS),
                        help="Comma-separated conditions. The original baseline is always included.")
    parser.add_argument("--limit", type=int, help="Cap DEV parents and binding pairs independently")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--precision", choices=("auto", "fp16", "bf16"), default="auto")
    parser.add_argument("--syntax-only-constraint", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.manifest_path:
        _g1_training.check_unlocked_manifest(args.manifest_path)
        manifest = load_release_manifest(args.manifest_path)
    else:
        manifest = build_release_manifest(locked_pilot_count=0, confirm_count=0)
    digest = manifest.manifest_digest()
    stamp = _g1_model.adapter_metadata(args.adapter, arm=args.arm, manifest_digest=digest)
    if stamp.get("protocol") != PROTOCOL:
        raise ValueError("Expected a closed_menu_v2 adapter")
    stage = _expected_stage(args.arm, args.expected_stage)
    _check_provenance(stamp, stage, args.expected_adapter_sha256)
    model = _g1_model.load_model(args.model, adapter=args.adapter, precision=args.precision,
                                expected_stage=stage, expected_manifest_digest=digest,
                                flat_memory_bank_path=args.flat_memory_bank)
    return run_diagnostics(manifest, model, output_dir=args.output_dir, split=args.split, arm=args.arm,
                           conditions=args.conditions, limit=args.limit, batch_size=args.batch_size,
                           expected_stage=stage, expected_adapter_sha256=args.expected_adapter_sha256,
                           precision=args.precision, syntax_only=args.syntax_only_constraint)


if __name__ == "__main__":
    main()
