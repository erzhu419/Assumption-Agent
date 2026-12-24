"""Stream G1 evaluation logs and optionally replay their host checks without a model."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from ._g1_curves import bridge_markdown, precision_bridge, training_curves, training_markdown
from ._g1_option_a import parse_closed_menu_v2_output
from ._g1_training import atomic_file, check_unlocked_manifest, write_json
from .g1_data import _plain, build_release_manifest, iter_split, load_release_manifest
from .g1_env import REGIMES, make_episode, score_sealed_episode
from .g1_eval import (
    ABLATION_ARMS, InferenceProfile, _ArmMetrics, _BINDING_VIEWS, _binding_score, _binding_views, _check_eval_split,
    _demand_values, _evaluation_episode, _evaluation_protocol, _policy_arm, _swap_demand, paired_family_bootstrap_ci,
)
from .g1_report import _clopper_pearson_upper_95
from .manifest import Split, SplitCustodyError
from .types import ActionVerb, CommitVector, EpisodeState, TariffTable, parse_wire_actions

_FAILURES = ("parse_fail", "exec_fail", "truncated", "budget_exhausted", "token_cap",
             "abstain", "commit")
_V2_TRACE_FIELDS = frozenset(("binding_demand_pair", "demand_swap_strict", "retrieval_truncations",
                              "binding_demand_crossover", "binding_demand_first_action_regret"))
_REBUILD = ("trajectories", "checks", "certificate_mismatches", "replay_mismatches", "annotation_mismatches",
            "refutations", "suspensions", "revocations", "withdrawals", "direct_node_losses",
            "host_quarantine_events", "dependent_node_losses", "quarantined_episodes",
            "precommit_quarantined_episodes", "explicit_invalidate_blanket_turns")


def _replay_specs(directory, summary, manifest_path, allow_locked_pilot, *, protocol="legacy"):
    split = Split(summary["split"])
    _check_eval_split(split, allow_locked_pilot, protocol=protocol)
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
    if protocol == "closed_menu_v2":
        check_unlocked_manifest(path)
    manifest = load_release_manifest(path)
    if manifest.manifest_digest() != summary["manifest_digest"]:
        raise SplitCustodyError("Replay manifest digest mismatch")
    return {s.parent_id: s for s in iter_split(manifest, split, allow_locked=allow_locked_pilot)}


def _verify(episode, totals):
    totals["checks"] += 1
    totals["certificate_mismatches"] += not episode.kernel.full_rebuild_verify()


@dataclass(frozen=True)
class _Evidence:
    sentinel: bool
    bits: list[int]
    accuracy: Fraction
    binding: tuple[bool, Fraction] | None = None


def _replay(spec, arm, trace, totals, *, binding=False, max_turns=InferenceProfile.max_turns, archived=False):
    """Count support lost on each transition, excluding directly negated targets."""
    episode = _evaluation_episode(spec, arm if arm in ABLATION_ARMS else None)
    initial = episode.public_state() if binding else None
    kernel = episode.kernel
    totals["trajectories"] += 1
    quarantined = precommit = mismatch = False
    refusals = 0
    error = None
    for index, turn in enumerate(trace["turns"]):
        if kernel.state is not EpisodeState.ACTIVE:
            mismatch = True
            break
        grounded = kernel.grounded
        start = len(kernel.journal.entries)
        wire = turn["executed_wire_action"]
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
    recorded = trace["outcome"]
    # Only clean, still-active hosts can run out of turns or prompt space.
    truncated = kernel.state is EpisodeState.ACTIVE and error is None and not episode.budget_exhausted
    turns = len(trace["turns"])
    mismatch |= turns > max_turns or recorded["truncated"] is not truncated
    overflow = truncated and turns < max_turns
    # Unversioned archives did not record the failed attempt to format the next turn.
    if not archived or "prompt_overflow" in trace:
        mismatch |= trace.get("prompt_overflow", False) is not overflow
    episode.truncated = truncated
    outcome = score_sealed_episode(episode)
    actual = _plain(outcome)
    mismatch |= any(recorded.get(k) != v for k, v in actual.items())
    mismatch |= recorded.get("refused_schema_lifts", 0) != refusals
    mismatch |= recorded.get("stale_target_commits", 0) != getattr(kernel, "stale_target_commits", 0)
    bits, score = [], None
    if spec.regime in ("demand_twin", "xor_twin"):
        # Trust only measurements actually purchased during host replay.
        state = episode.public_state()
        menu = {p.handle: p.inputs[1] for p in state.probes if p.kind == "bit"}
        bits = [menu[r.handle] for r in state.receipts if r.accepted and r.verb is ActionVerb.PROBE]
        mismatch |= bits != _bits(trace)
        if binding:
            first = state.receipts[0] if state.receipts else None
            bit = menu[first.handle] if first and first.accepted and first.verb is ActionVerb.PROBE else None
            score = _binding_score(initial, bit, outcome)
    totals["replay_mismatches"] += mismatch
    return _Evidence(bool(episode._sentinels), bits, outcome.delivery_accuracy, score)


def _flags(trace):
    result = trace["outcome"]
    return dict(parse_fail=not result["parse_ok"], exec_fail=not result["exec_ok"],
                truncated=result["truncated"], budget_exhausted=result["budget_exhausted"],
                token_cap=any(t.get("stop_reason") == "max_new_tokens" for t in trace["turns"]),
                abstain=result["state"] == EpisodeState.SEALED_ABSTAINED,
                commit=result["state"] == EpisodeState.SEALED_COMMITTED)


class _Cohort:
    """Separate counters for primary and nested diagnostic trajectories."""

    def __init__(self, verify, profile):
        self.protocol = profile.get("protocol", "legacy")
        self.max_turns = profile.get("max_turns", InferenceProfile.max_turns)
        self.archived = "protocol" not in profile
        self.wire_mismatches = 0
        self.strata = defaultdict(Counter)
        self.flags = Counter()
        self.turns = Counter()
        self.active = Counter()
        self.rebuild = Counter(dict.fromkeys(_REBUILD, 0)) if verify else None
        self.episodes = 0
        self.ablation_counts = Counter()

    def add(self, row, trace, spec, *, binding=False):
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
        if self.protocol == "closed_menu_v2":
            # Verify the original response even without an ATMS replay. A successful
            # parse must also leave the submitted wire unchanged at execution.
            arm = _policy_arm(row["arm"])
            for turn in trace["turns"]:
                raw, wire = turn.get("raw_output"), turn.get("wire_action")
                if (not isinstance(raw, str) or parse_closed_menu_v2_output(arm, raw)[1] != wire
                        or turn["executed_wire_action"] not in (None, wire)):
                    self.wire_mismatches += 1
                    if self.rebuild is not None:
                        self.rebuild["replay_mismatches"] += 1
        elif (not _V2_TRACE_FIELDS.isdisjoint(trace)
              or any("retrieval_truncations" in t
                     or (isinstance(t.get("raw_output"), str) and t["raw_output"].lstrip().startswith("<calc>"))
                     for t in trace["turns"])):
            raise ValueError(f"Trace for {row['parent_id']} requires the closed_menu_v2 protocol")
        if self.rebuild is not None:
            return _replay(spec, row["arm"], trace, self.rebuild, binding=binding,
                           max_turns=self.max_turns, archived=self.archived)
        # In legacy releases only the two binary tasks lack a sentinel.
        sentinel = row.get("sentinel_bearing", row["regime"] not in ("demand_twin", "xor_twin"))
        return _Evidence(sentinel, _bits(trace), Fraction(outcome["delivery_accuracy"]))

    def report(self):
        verbs = {}
        for action in ActionVerb:
            key = action.value
            verbs[key] = dict(total=self.turns[key], active_episodes=self.active[key],
                              active_episode_fraction=self.active[key] / self.episodes if self.episodes else None)
        report = dict(episodes=self.episodes, by_domain_regime=dict(self.strata),
                      **{k + "_episodes": self.flags[k] for k in _FAILURES},
                      mechanism_activations=verbs, rebuild=self.rebuild, **self.ablation_counts)
        if self.protocol == "closed_menu_v2":
            report["raw_to_wire_mismatches"] = self.wire_mismatches
        return report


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
    def __init__(self, verify, profile):
        self.protocol = profile.get("protocol", "legacy")
        self.primary = _Cohort(verify, profile)
        self.swaps = _Cohort(verify, profile)
        self.binding = _Cohort(verify, profile)
        self.binding_successes = 0
        self.binding_regret = Fraction()
        self.strict = self.strict_successes = 0
        self.parents, self.sentinels, self.harmed = set(), set(), set()
        self.demand = Counter(dict.fromkeys(("success", "parse_error", "no_probe", "wrong_first_bit"), 0))
        self.xor = Counter(dict.fromkeys(("success", "zero_bits", "one_bit", "two_bits_wrong_parity",
                                          "two_bits_invalid_delivery", "two_bits_no_commit"), 0))
        self.samples = defaultdict(dict)

    def _binding_pair(self, row, spec, crossover):
        pair = row.get("binding_demand_pair")
        if not isinstance(pair, dict):
            raise ValueError(f"Missing binding_demand_pair for {row['parent_id']}")
        scores = []
        views = _binding_views(spec) if spec else (None, None)
        for name, view in zip(_BINDING_VIEWS, views):
            trace = pair.get(name)
            if not isinstance(trace, dict):
                raise ValueError(f"Missing {name} for {row['parent_id']}")
            _validate_trace(trace, row["arm"], name, primary=False)
            scores.append(self.binding.add(row, trace, view, binding=True).binding)
        success = row.get("binding_demand_crossover")
        strict = row.get("demand_swap_strict")
        try:
            regret = Fraction(row.get("binding_demand_first_action_regret"))
        except (ValueError, TypeError, ZeroDivisionError):
            regret = None
        if spec is not None:
            high = max(spec.obligations_spec, key=lambda o: o.weight).query[1]
            _, choices = _demand_values(make_episode(spec).public_state())
            expected = choices == (high,)
            self.primary.rebuild["annotation_mismatches"] += strict is not expected
            strict = expected
            expected = all(valid for valid, _ in scores)
            exact = sum(gap for _, gap in scores) / 2
            self.binding.rebuild["annotation_mismatches"] += (success is not expected) + (regret != exact)
            success, regret = expected, exact
        if type(success) is not bool or type(strict) is not bool or regret is None or regret < 0:
            raise ValueError(f"Invalid binding demand annotations for {row['parent_id']}")
        self.binding_successes += success
        self.binding_regret += regret
        self.strict += strict
        self.strict_successes += strict and crossover

    def add(self, row, specs):
        domain, regime, parent = row["domain"], row["regime"], row["parent_id"]
        if not parent or regime not in REGIMES.get(domain, ()):
            raise ValueError("Invalid parent or domain/regime stratum")
        spec = None
        if specs is not None:
            spec = specs.get(parent)
            if not spec or (spec.domain, spec.regime) != (domain, regime):
                raise SplitCustodyError(f"Parent or stratum mismatch for {parent}")
            if self.primary.rebuild is None:
                spec = None
        self.parents.add(parent)
        evidence = self.primary.add(row, row, spec)
        bits, accuracy = evidence.bits, evidence.accuracy
        if evidence.sentinel:
            self.sentinels.add(parent)
        if Fraction(row["outcome"]["violations"]["collateral_harm"]):
            self.harmed.add(parent)
        if regime == "demand_twin":
            swap, crossover = _demand_pair(row)
            other = self.swaps.add(row, swap, _swap_demand(spec) if spec else None).bits
            if spec is not None:
                high = max(spec.obligations_spec, key=lambda o: o.weight).query[1]
                expected = bits[:1] == [high] and other[:1] == [1 - high]
                self.primary.rebuild["annotation_mismatches"] += crossover != expected
                crossover = expected
            if self.protocol == "closed_menu_v2":
                self._binding_pair(row, spec, crossover)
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
        sentinel_harm = _harm(self.sentinels, self.harmed)
        result = dict(primary=primary, demand_swap=self.swaps.report(),
                      collateral_harm=dict(all_parents=_harm(self.parents, self.harmed),
                                           sentinel_bearing_parents=sentinel_harm),
                      demand_swap_failures=self.demand, xor_failures=self.xor,
                      representative_traces=dict(self.samples))
        if self.protocol == "closed_menu_v2":
            n = self.binding.episodes // 2
            result.update(
                protocol=self.protocol, sentinel_bearing_harm=sentinel_harm,
                binding_demand_pair=self.binding.report(), binding_demand_crossover_n=n,
                binding_demand_crossover=self.binding_successes / n if n else None,
                binding_demand_mean_first_action_regret=float(self.binding_regret / n) if n else None,
                demand_swap_strict_n=self.strict,
                demand_swap_strict_crossover=self.strict_successes / self.strict if self.strict else None)
        return result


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
    profile = summary.get("profile") or {}
    protocol = _evaluation_protocol(summary)
    if "max_turns" in profile and (type(profile["max_turns"]) is not int or profile["max_turns"] < 1):
        raise ValueError("Invalid max_turns in evaluation profile")
    if protocol == "closed_menu_v2":
        _check_eval_split(split, False, protocol=protocol)
    specs = (_replay_specs(directory, summary, manifest_path, allow_locked_pilot, protocol=protocol)
             if verify_rebuild or manifest_path is not None else None)
    metrics = summary["arms"] if "arms" in summary else {summary["arm"]: summary}
    arms = {name: _Arm(verify_rebuild, profile) for name in metrics}
    aggregates = {name: _ArmMetrics(name, protocol, recorded=header) for name, header in metrics.items()}
    paired = {name: {} for name in arms} if "paired_family_bootstrap_ci" in summary else {}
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
            aggregates[arm].add(row)
            if paired:
                paired[arm][row["parent_id"]] = row["outcome"]["net_utility"]
    for name, arm in arms.items():
        duplicate = arm.primary.episodes != len(arm.parents)
        if not verify_rebuild and duplicate:
            raise ValueError(f"Duplicate primary parent_id in {name}")
        episodes = metrics[name].get("episodes")
        if not arm.parents or type(episodes) is not int or episodes != arm.primary.episodes:
            raise ValueError(f"Trace count differs from evaluation summary for {name}")
        # _Arm.add checked each observed stratum. Also require the entire split.
        if specs is not None and arm.parents != specs.keys() and (manifest_path is not None or not duplicate):
            raise SplitCustodyError(f"Incomplete parent_id set for {name} in the replay manifest")
        if split is Split.DEV and (summary.get("dev_replay") or {}).get("dev_count", episodes) != episodes:
            raise ValueError(f"Trace count differs from DEV replay summary for {name}")
    bad_intervals = set()
    if paired:
        intervals = summary["paired_family_bootstrap_ci"]
        if not isinstance(intervals, dict) or len(intervals) != len(arms) * (len(arms) - 1) // 2:
            bad_intervals.update(arms)
        else:
            for a, b in combinations(arms, 2):
                if f"{b} - {a}" in intervals:  # Summary keys are sorted independently of evaluation order.
                    a, b = b, a
                if (paired[a].keys() != paired[b].keys()
                        or intervals.get(f"{a} - {b}") != list(paired_family_bootstrap_ci(paired[a], paired[b]))):
                    bad_intervals.update((a, b))
    for name, arm in arms.items():
        mismatches = aggregates[name].mismatches(metrics[name])
        if name in bad_intervals:
            mismatches.append("paired_family_bootstrap_ci")
        if mismatches and not verify_rebuild:
            raise ValueError(f"Trace aggregates differ from evaluation summary for {name}: {mismatches}")
        trained = _policy_arm(name) in summary.get("trained_arms", [])
        yield dict(arm=name, eval_dir=str(directory), split=split.value, trained=trained,
                   summary_mismatches=mismatches,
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
            not row["summary_mismatches"] and row["primary"]["duplicate_parent_ids"] == 0 and all(
                row[group]["rebuild"][metric] == 0
                for group in ("primary", "demand_swap", "binding_demand_pair") if group in row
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
    if arm["summary_mismatches"]:
        lines += ["**Evaluation summary disagrees with traces** for "
                  + ", ".join(arm["summary_mismatches"]) + ".", ""]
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
        groups = {"Primary": primary, "Demand swap": swap}
        if "binding_demand_pair" in arm:
            groups["Binding demand"] = arm["binding_demand_pair"]
        lines += _table(("Measure", *groups),
                        ((k.replace("_", " "), *(g["rebuild"][k] for g in groups.values()))
                         for k in _REBUILD))
    lines += ["### Collateral harm", ""]
    lines += _table(("Population", "Parents", "Harmed", "Rate", "Exact 95% upper bound"),
                    ((k.replace("_", " "), v["n_parents"], v["harmed_parents"],
                      _percent(v["rate"]), _percent(v["exact_95_ub"]))
                     for k, v in arm["collateral_harm"].items()))
    lines += ["### Binary tasks", ""]
    if "binding_demand_pair" in arm:
        lines += _table(("Diagnostic", "Pairs", "Crossover", "Mean first-action regret"), [
            ("Binding demand", arm["binding_demand_crossover_n"], _percent(arm["binding_demand_crossover"]),
             arm["binding_demand_mean_first_action_regret"]),
            ("Original budget, unique optimum", arm["demand_swap_strict_n"],
             _percent(arm["demand_swap_strict_crossover"]), "—")])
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
    if any("binding_demand_pair" in arm for arm in report["arms"].values()):
        write_json(output / "diagnostics.json", report)
    with atomic_file(output / "g1_diagnostics_report.md") as tmp:
        tmp.write_text(markdown, encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
