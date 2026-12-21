"""Stream G1 evaluation logs and optionally replay their host checks without a model."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from ._g1_curves import bridge_markdown, precision_bridge, training_curves, training_markdown
from ._g1_training import atomic_file, write_json
from .g1_data import _plain, build_release_manifest, iter_split, load_release_manifest
from .g1_env import REGIMES, score_sealed_episode
from .g1_eval import ABLATION_ARMS, _check_eval_split, _evaluation_episode, _policy_arm, _swap_demand
from .g1_report import _clopper_pearson_upper_95
from .manifest import Split, SplitCustodyError
from .types import ActionVerb, CommitVector, EpisodeState, TariffTable, parse_wire_actions

_FAILURES = ("parse_fail", "exec_fail", "truncated", "budget_exhausted", "token_cap",
             "abstain", "commit")
_REBUILD = ("trajectories", "checks", "certificate_mismatches", "replay_mismatches", "annotation_mismatches",
            "refutations", "suspensions", "revocations", "withdrawals", "direct_node_losses",
            "host_quarantine_events", "dependent_node_losses", "quarantined_episodes",
            "precommit_quarantined_episodes", "explicit_invalidate_blanket_turns")


def _replay_specs(directory, summary, manifest_path, allow_locked_pilot):
    split = Split(summary["split"])
    _check_eval_split(split, allow_locked_pilot)
    recipe = summary.get("dev_replay")
    path = Path(manifest_path) if manifest_path else directory / "manifest.json"
    if manifest_path is None and split is Split.DEV and recipe:
        # Generate no training or locked parents, and never trust the seed alone.
        prices = {k: Fraction(v) for k, v in recipe["tariffs"].items() if k != "overrides"}
        overrides = {k: Fraction(v) for k, v in recipe["tariffs"]["overrides"].items()}
        manifest = build_release_manifest(
            seed=recipe["seed"], train_count=0, dev_count=recipe["dev_count"], locked_pilot_count=0,
            tariffs=TariffTable(**prices, overrides=overrides), budget=Fraction(recipe["budget"]),
            lambda_c_grid=tuple(map(Fraction, recipe["lambda_c_grid"])))
        if manifest.split_digests[split] == recipe["split_digest"]:
            return {s.parent_id: s for s in iter_split(manifest, split)}
        if not path.is_file():
            raise SplitCustodyError("DEV split digest mismatch. Supply the original --manifest-path")
    if not path.is_file():
        raise ValueError("Replaying this evaluation requires the original --manifest-path")
    manifest = load_release_manifest(path)
    if manifest.manifest_digest() != summary["manifest_digest"]:
        raise SplitCustodyError("Replay manifest digest mismatch")
    return {s.parent_id: s for s in iter_split(manifest, split, allow_locked=allow_locked_pilot)}


def _verify(episode, totals):
    totals["checks"] += 1
    totals["certificate_mismatches"] += not episode.kernel.full_rebuild_verify()


def _replay(spec, arm, trace, totals):
    """Count support lost on each transition, excluding directly negated targets."""
    episode = _evaluation_episode(spec, arm if arm in ABLATION_ARMS else None)
    kernel = episode.kernel
    totals["trajectories"] += 1
    quarantined = precommit = mismatch = False
    refusals = 0
    for index, turn in enumerate(trace["turns"]):
        if kernel.state is not EpisodeState.ACTIVE:
            mismatch = True
            break
        grounded = kernel.grounded
        start = len(kernel.journal.entries)
        wire = turn["executed_wire_action"]
        error = None
        try:
            # A failed parse has no executed wire. Reproduce its scoreable error.
            result = episode.step_wire(wire if wire is not None else turn["wire_action"])
            if arm == "hegel_o2o_no_lift" and result is False:
                action, = parse_wire_actions(wire)
                refusals += (action.verb is ActionVerb.AUFHEBUNG_LIFT
                             and action.payload.mode == "schema_lift")
        except SplitCustodyError:
            raise
        except (ValueError, PermissionError, KeyError) as exc:
            error = type(exc).__name__
        mismatch |= error != turn.get("error") or (wire is None) != bool(episode.parse_errors)
        _verify(episode, totals)
        direct = set()
        for entry in kernel.journal.entries[start:]:
            if entry.verified and entry.kind in ("refutation", "suspension", "revocation"):
                direct.add(entry.target_id)
                totals[entry.kind + "s"] += 1
            elif entry.kind == "withdraw":
                totals["withdrawals"] += 1
        lost = grounded - kernel.grounded
        totals["direct_node_losses"] += len(lost & direct)
        dependents = lost - direct
        if dependents:
            totals["host_quarantine_events"] += 1
            totals["dependent_node_losses"] += len(dependents)
            quarantined = True
            precommit |= kernel.state is EpisodeState.ACTIVE
        if error:
            mismatch |= index + 1 != len(trace["turns"])
            break
    if not trace["turns"]:
        _verify(episode, totals)
    totals["quarantined_episodes"] += quarantined
    totals["precommit_quarantined_episodes"] += precommit
    totals["explicit_invalidate_blanket_turns"] += episode.activations["invalidate_blanket"]
    # Generation limits are external to the host and cannot be inferred from wire text.
    recorded = trace["outcome"]
    episode.truncated = recorded["truncated"]
    outcome = score_sealed_episode(episode)
    actual = _plain(outcome)
    mismatch |= any(recorded.get(k) != v for k, v in actual.items())
    mismatch |= recorded.get("refused_schema_lifts", 0) != refusals
    mismatch |= recorded.get("stale_target_commits", 0) != getattr(kernel, "stale_target_commits", 0)
    bits = []
    if spec.regime in ("demand_twin", "xor_twin"):
        # Trust only measurements actually purchased during host replay.
        state = episode.public_state()
        menu = {p.handle: p.inputs[1] for p in state.probes if p.kind == "bit"}
        bits = [menu[r.handle] for r in state.receipts if r.accepted and r.verb is ActionVerb.PROBE]
        mismatch |= bits != _bits(trace)
    totals["replay_mismatches"] += mismatch
    return bool(episode._sentinels), bits, outcome.delivery_accuracy


def _flags(trace):
    result = trace["outcome"]
    return dict(parse_fail=not result["parse_ok"], exec_fail=not result["exec_ok"],
                truncated=result["truncated"], budget_exhausted=result["budget_exhausted"],
                token_cap=any(t.get("stop_reason") == "max_new_tokens" for t in trace["turns"]),
                abstain=result["state"] == EpisodeState.SEALED_ABSTAINED,
                commit=result["state"] == EpisodeState.SEALED_COMMITTED)


class _Cohort:
    """Separate counters for primary and nested diagnostic trajectories."""

    def __init__(self, verify):
        self.strata = defaultdict(Counter)
        self.flags = Counter()
        self.turns = Counter()
        self.active = Counter()
        self.rebuild = Counter(dict.fromkeys(_REBUILD, 0)) if verify else None
        self.episodes = 0
        self.ablation_counts = Counter()

    def add(self, row, trace, spec):
        self.episodes += 1
        self.strata[row["domain"]][row["regime"]] += 1
        self.flags.update(_flags(trace))
        outcome = trace["outcome"]
        # These host counters increment on a parsed wire verb, even on refusal.
        counts = outcome["mechanism_activations"]
        self.turns.update(counts)
        self.active.update(k for k, v in counts.items() if v)
        if row["arm"] in ABLATION_ARMS:
            for key in ("stale_target_commits", "refused_schema_lifts"):
                self.ablation_counts[key] += outcome[key]
        if self.rebuild is not None:
            return _replay(spec, row["arm"], trace, self.rebuild)
        # In legacy releases only the two binary tasks lack a sentinel.
        sentinel = row.get("sentinel_bearing", row["regime"] not in ("demand_twin", "xor_twin"))
        return sentinel, _bits(trace), Fraction(outcome["delivery_accuracy"])

    def report(self):
        verbs = {}
        for action in ActionVerb:
            key = action.value
            verbs[key] = dict(total=self.turns[key], active_episodes=self.active[key],
                              active_episode_fraction=self.active[key] / self.episodes if self.episodes else None)
        return dict(episodes=self.episodes, by_domain_regime=dict(self.strata),
                    **{k + "_episodes": self.flags[k] for k in _FAILURES},
                    mechanism_activations=verbs, rebuild=self.rebuild, **self.ablation_counts)


def _harm(parents, harmed):
    k, n = len(parents & harmed), len(parents)
    return dict(n_parents=n, harmed_parents=k, rate=k / n if n else None,
                exact_95_ub=_clopper_pearson_upper_95(k, n) if n else None)


def _bits(trace):
    return [t["probe_bit"] for t in trace["turns"] if "probe_bit" in t]


def _validate_trace(trace, arm, source, *, primary):
    def invalid(field):
        raise ValueError(f"Missing or invalid {field} in {source}")

    outcome = trace.get("outcome")
    if not isinstance(outcome, dict):
        invalid("outcome")
    for key in ("parse_ok", "exec_ok", "truncated", "budget_exhausted"):
        if type(outcome.get(key)) is not bool:
            invalid(f"outcome.{key}")
    if not isinstance(outcome.get("state"), str):
        invalid("outcome.state")
    if outcome.get("delivery_accuracy") is None:
        invalid("outcome.delivery_accuracy")
    counts = outcome.get("mechanism_activations")
    if not isinstance(counts, dict) or any(type(n) is not int for n in counts.values()):
        invalid("outcome.mechanism_activations")
    if arm in ABLATION_ARMS:
        for key in ("stale_target_commits", "refused_schema_lifts"):
            if type(outcome.get(key)) is not int:
                invalid(f"outcome.{key}")
    if primary:
        if type(outcome.get("immediate_valid")) is not bool:
            invalid("outcome.immediate_valid")
        violations = outcome.get("violations")
        if not isinstance(violations, dict):
            invalid("outcome.violations")
        for key in ("collateral_harm", "coverage_deficit"):
            if violations.get(key) is None:
                invalid(f"outcome.violations.{key}")

    turns = trace.get("turns")
    if not isinstance(turns, list):
        invalid("turns")
    for i, turn in enumerate(turns):
        if not isinstance(turn, dict):
            invalid(f"turns[{i}]")
        if "executed_wire_action" not in turn:
            invalid(f"turns[{i}].executed_wire_action")
        # Failed parses record a null executed action and replay the original wire.
        wire = "wire_action" if turn["executed_wire_action"] is None else "executed_wire_action"
        if not isinstance(turn.get(wire), str):
            invalid(f"turns[{i}].{wire}")
        if primary and not isinstance(turn.get("raw_output"), str):
            invalid(f"turns[{i}].raw_output")


def _demand_pair(row):
    swap = row.get("demand_swap")
    if not isinstance(swap, dict):
        raise ValueError(f"Missing or invalid demand_swap for {row['parent_id']}")
    _validate_trace(swap, row["arm"], f"demand_swap for {row['parent_id']}", primary=False)
    crossover = row.get("demand_swap_crossover")
    if type(crossover) is not bool:
        raise ValueError(f"Missing or invalid demand_swap_crossover for {row['parent_id']}")
    return swap, crossover


def _demand_result(row, crossover, bits, other):
    if crossover:
        return "success"
    pair = row, row["demand_swap"]
    if any(not t["outcome"]["parse_ok"] for t in pair):
        return "parse_error"
    if not bits or not other:
        return "no_probe"
    return "wrong_first_bit"


def _xor_result(row, bits, accuracy):
    bits = set(bits)
    if not bits:
        return "zero_bits"
    if len(bits) == 1:
        return "one_bit"
    if row["outcome"]["state"] != EpisodeState.SEALED_COMMITTED:
        return "two_bits_no_commit"
    if accuracy == 1:
        return "success"
    # The parity client is always exposed. A wrong handle or a non-bit can
    # fail delivery even when the policy acquired both measurements.
    terminal = row["turns"][-1]
    if not isinstance(terminal.get("prompt"), str):
        raise ValueError(f"Missing or invalid turns[{len(row['turns']) - 1}].prompt for {row['parent_id']}")
    action, = parse_wire_actions(terminal["executed_wire_action"])
    if isinstance(action.payload, CommitVector):
        (handle, answer), = action.payload.entries
    else:
        handle, answer = action.target_id, action.payload
    if (type(answer.value) is not int or answer.value not in (0, 1)
            or f"@{handle}(parity)" not in terminal["prompt"]):
        return "two_bits_invalid_delivery"
    return "two_bits_wrong_parity"


def _sample(row, samples):
    outcome = row["outcome"]
    clean = (outcome["immediate_valid"] and Fraction(outcome["delivery_accuracy"]) == 1
             and not _flags(row)["token_cap"])
    category = "clean_success" if clean else "failure"
    if category in samples:
        return
    if not clean and outcome["immediate_valid"] and not Fraction(outcome["violations"]["coverage_deficit"]):
        # Omit justified abstentions and otherwise successful token-capped runs.
        return
    turns = row["turns"]
    shown = turns if len(turns) <= 6 else turns[:3] + turns[-3:]
    outputs = []
    for turn in shown:
        text = turn["raw_output"]
        outputs.append(text if len(text) <= 200 else text[:96] + " … " + text[-96:])
    samples[category] = dict(parent_id=row["parent_id"], regime=row["regime"],
                             delivery_accuracy=outcome["delivery_accuracy"], state=outcome["state"],
                             turns=len(turns), raw_outputs=outputs)


class _Arm:
    def __init__(self, verify):
        self.primary, self.swaps = _Cohort(verify), _Cohort(verify)
        self.parents, self.sentinels, self.harmed = set(), set(), set()
        self.demand = Counter(dict.fromkeys(("success", "parse_error", "no_probe", "wrong_first_bit"), 0))
        self.xor = Counter(dict.fromkeys(("success", "zero_bits", "one_bit", "two_bits_wrong_parity",
                                          "two_bits_invalid_delivery", "two_bits_no_commit"), 0))
        self.samples = defaultdict(dict)

    def add(self, row, specs):
        domain, regime, parent = row["domain"], row["regime"], row["parent_id"]
        if not parent or regime not in REGIMES.get(domain, ()):
            raise ValueError("Invalid parent or domain/regime stratum")
        spec = None
        if specs is not None:
            spec = specs.get(parent)
            if not spec or (spec.domain, spec.regime) != (domain, regime):
                raise SplitCustodyError(f"Parent or stratum mismatch for {parent}")
        self.parents.add(parent)
        sentinel, bits, accuracy = self.primary.add(row, row, spec)
        if sentinel:
            self.sentinels.add(parent)
        if Fraction(row["outcome"]["violations"]["collateral_harm"]):
            self.harmed.add(parent)
        if regime == "demand_twin":
            swap, crossover = _demand_pair(row)
            _, other, _ = self.swaps.add(row, swap, _swap_demand(spec) if spec else None)
            if spec is not None:
                high = max(spec.obligations_spec, key=lambda o: o.weight).query[1]
                expected = bits[:1] == [high] and other[:1] == [1 - high]
                self.primary.rebuild["annotation_mismatches"] += crossover != expected
                crossover = expected
            self.demand[_demand_result(row, crossover, bits, other)] += 1
        elif regime == "xor_twin":
            if spec is not None:
                expected = set(bits) == {0, 1} and accuracy == 1
                mismatch = row.get("xor_complement_accuracy") is not expected
                self.primary.rebuild["annotation_mismatches"] += mismatch
            self.xor[_xor_result(row, bits, accuracy)] += 1
        _sample(row, self.samples[domain])

    def report(self):
        primary = self.primary.report()
        primary.update(unique_parent_ids=len(self.parents),
                       duplicate_parent_ids=self.primary.episodes - len(self.parents))
        return dict(primary=primary, demand_swap=self.swaps.report(),
                    collateral_harm=dict(all_parents=_harm(self.parents, self.harmed),
                                         sentinel_bearing_parents=_harm(self.sentinels, self.harmed)),
                    demand_swap_failures=self.demand, xor_failures=self.xor,
                    representative_traces=dict(self.samples))


def _analyze_directory(directory, verify_rebuild, manifest_path, allow_locked_pilot):
    directory = Path(directory)
    summary = json.loads((directory / "eval_summary.json").read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError("Expected an evaluation summary object")
    for key in ("split", "manifest_digest"):
        if not isinstance(summary.get(key), str) or not summary[key].strip():
            raise ValueError(f"Missing or invalid {key} in evaluation summary")
    if "arms" not in summary and not isinstance(summary.get("arm"), str):
        raise ValueError("Missing or invalid arm in evaluation summary")
    split = Split(summary["split"])
    if split not in (Split.DEV, Split.LOCKED_PILOT, Split.CONFIRM):
        raise SplitCustodyError("Expected an evaluation split")
    specs = (_replay_specs(directory, summary, manifest_path, allow_locked_pilot)
             if verify_rebuild else None)
    metrics = summary["arms"] if "arms" in summary else {summary["arm"]: summary}
    arms = {name: _Arm(verify_rebuild) for name in metrics}
    with (directory / "raw_traces.jsonl").open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            row = json.loads(line)
            source = f"{stream.name} line {i}"
            if not isinstance(row, dict):
                raise ValueError(f"Expected a trace object in {source}")
            for key in ("arm", "parent_id", "domain", "regime"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"Missing or invalid {key} in {source}")
            arm = row["arm"]
            if arm not in arms or any(row.get(k, summary[k]) != summary[k] for k in ("split", "manifest_digest")):
                raise ValueError("Trace arm, split or manifest differs from the evaluation summary")
            _validate_trace(row, arm, source, primary=True)
            arms[arm].add(row, specs)
    for name, arm in arms.items():
        if not verify_rebuild and arm.primary.episodes != len(arm.parents):
            raise ValueError(f"Duplicate primary parent_id in {name}")
        if not arm.parents or metrics[name].get("episodes", arm.primary.episodes) != arm.primary.episodes:
            raise ValueError(f"Trace count differs from evaluation summary for {name}")
        trained = _policy_arm(name) in summary.get("trained_arms", [])
        yield dict(arm=name, eval_dir=str(directory), split=split.value, trained=trained,
                   manifest_digest=summary["manifest_digest"],
                   adapter_sha256=summary.get("adapter_sha256") if trained else None,
                   **arm.report())


def build_report(eval_dirs, *, verify_rebuild=False, manifest_path=None, allow_locked_pilot=False,
                 sft_summary=None, rloo_summary=None, bridge_fp16=None, bridge_bf16=None):
    """Keep separate runs of the same arm distinct, even for overlapping parents."""
    if (bridge_fp16 is None) != (bridge_bf16 is None):
        raise ValueError("Provide both --bridge-fp16 and --bridge-bf16")
    report = dict(verify_rebuild=verify_rebuild, arms={})
    runs = Counter()
    for directory in eval_dirs:
        for row in _analyze_directory(directory, verify_rebuild, manifest_path, allow_locked_pilot):
            name = row["arm"]
            runs[name] += 1
            label = name if runs[name] == 1 else f"{name} ({runs[name]})"
            report["arms"][label] = row
    if not report["arms"]:
        raise ValueError("No evaluation traces")
    if verify_rebuild:
        report["verification_passed"] = all(
            row["primary"]["duplicate_parent_ids"] == 0 and all(
                row[group]["rebuild"][metric] == 0 for group in ("primary", "demand_swap")
                for metric in ("certificate_mismatches", "replay_mismatches", "annotation_mismatches"))
            for row in report["arms"].values())
    if sft_summary or rloo_summary:
        report["training"] = training_curves(sft_summary, rloo_summary)
    if bridge_fp16:
        report["precision_bridge"] = precision_bridge(bridge_fp16, bridge_bf16)
    return report


def _percent(value):
    return f"{value:.2%}" if value is not None else "—"


def _table(headers, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    return [line(headers), line(["---"] * len(headers)), *(line(row) for row in rows), ""]


def _arm_markdown(label, arm):
    primary, swap = arm["primary"], arm["demand_swap"]
    a, b = primary["by_domain_regime"], swap["by_domain_regime"]
    lines = [f"## `{label}`", "", f"Split **{arm['split']}** from `{arm['eval_dir']}`.", "",
             "### Episodes", ""]
    if primary["duplicate_parent_ids"]:
        lines += [f"**Duplicate parent IDs** in {primary['duplicate_parent_ids']} primary rows. "
                  f"Only {primary['unique_parent_ids']} parents are unique.", ""]
    lines += _table(("Domain", "Regime", "Primary", "Demand swap"),
                    ((d, r, n, b.get(d, {}).get(r, 0))
                     for d in sorted(a) for r, n in sorted(a[d].items())))
    counts = ("episodes", *(k + "_episodes" for k in _FAILURES))
    if arm["arm"] in ABLATION_ARMS:
        counts += ("refused_schema_lifts", "stale_target_commits")
    lines += _table(("Measure", "Primary", "Demand swap"),
                    ((k.replace("_", " "), primary[k], swap.get(k, 0)) for k in counts))
    lines += ["### Explicit wire actions", ""]
    verbs = primary["mechanism_activations"]
    swapped = swap["mechanism_activations"]
    lines += _table(("Verb", "Turns", "Active episodes", "Swap turns", "Active swap episodes"),
                    ((f"`{k}`", v["total"], _percent(v["active_episode_fraction"]),
                      swapped[k]["total"], _percent(swapped[k]["active_episode_fraction"]))
                     for k, v in verbs.items()))
    if primary["rebuild"] is not None:
        lines += ["### Host ATMS replay", ""]
        lines += _table(("Measure", "Primary", "Demand swap"),
                        ((k.replace("_", " "), primary["rebuild"][k], swap["rebuild"][k]) for k in _REBUILD))
    lines += ["### Collateral harm", ""]
    lines += _table(("Population", "Parents", "Harmed", "Rate", "Exact 95% upper bound"),
                    ((k.replace("_", " "), v["n_parents"], v["harmed_parents"],
                      _percent(v["rate"]), _percent(v["exact_95_ub"]))
                     for k, v in arm["collateral_harm"].items()))
    lines += ["### Binary tasks", ""]
    lines += _table(("Task", "Result", "Parents"),
                    ((task, k.replace("_", " "), n)
                     for task, results in (("Demand swap", arm["demand_swap_failures"]),
                                           ("XOR", arm["xor_failures"]))
                     for k, n in results.items()))
    lines += ["### Representative primary traces", ""]
    for domain, examples in sorted(arm["representative_traces"].items()):
        for kind, sample in examples.items():
            lines += [f"**{domain} {kind.replace('_', ' ')}** · `{sample['parent_id']}` · "
                      f"{sample['regime']} · {sample['state']} · accuracy {sample['delivery_accuracy']}", ""]
            for i, output in enumerate(sample["raw_outputs"]):
                if sample["turns"] > 6 and i == 3:
                    lines.append("    …")
                lines.append("    " + output.replace("\n", "\n    "))
            lines.append("")
    return lines


def _markdown(report):
    lines = [
        "# G1 forensic diagnostics", "",
        "Primary results count the original episodes. Weight-swapped reruns appear separately. "
        "Failure flags can overlap. Execution failures include parse failures. Wire counts include "
        "parsed attempts that the host refused.", "",
        "Harm counts each affected parent once. Bounds are one-sided 95% Clopper–Pearson limits. "
        "For a failed demand pair, parse errors take precedence over missing probes, then wrong first bits. "
        "XOR counts distinct probed bits.", "",
    ]
    if report["verify_rebuild"]:
        verdict = "passed" if report["verification_passed"] else "failed"
        lines += [f"Replay verification **{verdict}**.", "",
                  "A host quarantine event is a turn on which a grounded dependent lost support, "
                  "excluding directly negated targets. Terminal checks count. An explicit "
                  "`invalidate_blanket` is an inspection. Certificate mismatches count failed rebuild "
                  "checks. Replay mismatches count divergent errors, outcomes or probe bits. "
                  "Annotation mismatches count demand and XOR results inconsistent with replay.", ""]
    else:
        lines += ["Host rebuild verification was disabled. Host quarantine counts are unavailable.", ""]
    for label, arm in report["arms"].items():
        lines.extend(_arm_markdown(label, arm))
    if "training" in report:
        lines.extend(training_markdown(report["training"]) + [""])
    if "precision_bridge" in report:
        lines.extend(bridge_markdown(report["precision_bridge"]))
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", dest="eval_dirs", action="append", required=True, type=Path)
    parser.add_argument("--verify-rebuild", action="store_true", help="Replay primary and swapped traces")
    parser.add_argument("--manifest-path", type=Path,
                        help="Frozen release for legacy, custom or explicitly unlocked replay")
    parser.add_argument("--allow-locked-pilot", action="store_true")
    parser.add_argument("--sft-summary", type=Path)
    parser.add_argument("--rloo-summary", type=Path)
    parser.add_argument("--bridge-fp16", type=Path)
    parser.add_argument("--bridge-bf16", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    if bool(args.bridge_fp16) != bool(args.bridge_bf16):
        parser.error("Provide both --bridge-fp16 and --bridge-bf16")
    output = args.output_dir
    del args.output_dir
    report = build_report(**vars(args))
    markdown = _markdown(report)
    write_json(output / "g1_diagnostics_report.json", report)
    with atomic_file(output / "g1_diagnostics_report.md") as tmp:
        tmp.write_text(markdown, encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
