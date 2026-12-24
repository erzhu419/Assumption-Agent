"""Paired Gate G1 comparisons from one or more live evaluation directories."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from dataclasses import fields
from fractions import Fraction as F
from pathlib import Path
from statistics import mean

from ._g1_rivals import RIVAL_ARMS
from ._g1_training import (
    TRAINING_PROVENANCE, atomic_file, check_unlocked_manifest, training_provenance, write_json,
)
from .g1_data import load_release_manifest
from .g1_eval import (
    ABLATION_ARMS, PRIMARY_ARMS, PUBLIC_POLICIES, InferenceProfile, _ArmMetrics, _TRAINABLE,
    _evaluation_protocol, _paired_family_bootstrap_quantiles, paired_family_bootstrap_ci,
)
from .manifest import Split, SplitCustodyError


METRICS = ("net_utility", "delivery_accuracy", "total_cost")
DOMAINS = ("D1", "D2", "D3")
CONFIRMATORY_ARMS = PRIMARY_ARMS
R2 = ("shifted", "demand_twin", "xor_twin", "confounded")
REGIMES = ("aligned", *R2, "rare_shift", "sham_shift")
# The release manifest names each domain's actual perturbations separately.
REGIME_MAP = {
    "stationary": "aligned", "sham_noise": "sham_shift",
    "shift_primary": "shifted", "shift_poly": "shifted", "shift_sort": "shifted",
    "shift_both": "shifted", "mechanism": "shifted", "sensor_shift": "shifted",
}
BOOTSTRAP = dict(n_boot=2000, seed=0)
NEURAL_CONTROLS = ("flat_memory", "standard_r1", "base_cot", "frozen_hegel_tree")
# Count thresholds apply to the frozen DEV denominators only. The two
# original-budget demand rates are descriptive, including the strict subset.
_DEV_SCREENS = {
    "d1_non_twin_full_delivery": ("D1 non-twins, full delivery", 26, 51),
    "d3_solvable_non_twin_full_delivery": ("D3 solvable non-twins, full delivery", 22, 43),
    "d1_verified_shift_and_delivery": ("D1 admitted repair and full delivery", 9, 17),
    "d3_law_verified_shift_and_delivery": ("D3 admitted law lift and full delivery", 7, 14),
    "d3_sensor_verified_shift_and_delivery": ("D3 admitted sensor patch and full delivery", 7, 14),
    "clamped_unsupported_admissions": ("Clamped parents with unsupported admissions", 0, 14),
    "binding_demand_crossover": ("Binding demand crossover", 36, 45),
    "demand_swap_crossover": ("Original demand crossover", None, 45),
    "demand_swap_strict_crossover": ("Strict original demand crossover", None, 5),
    "xor_complement_accuracy": ("XOR with both bits purchased", 41, 45),
}


def _record_dev_observations(observations, row):
    """Keep only per-parent flags. No nested trace enters a primary denominator."""
    domain, regime, outcome = row["domain"], row["regime"], row["outcome"]
    full = F(outcome["delivery_accuracy"]) == 1
    admitted = outcome.get("lift_admitted")
    for key in ("parse_ok", "exec_ok"):
        observations[key].append(outcome.get(key))
    if regime == "demand_twin":
        observations["binding_demand_crossover"].append(row.get("binding_demand_crossover"))
        observations["demand_swap_crossover"].append(row.get("demand_swap_crossover"))
        if row.get("demand_swap_strict"):
            observations["demand_swap_strict_crossover"].append(row.get("demand_swap_crossover"))
    elif regime == "xor_twin":
        bits = {t["probe_bit"] for t in row.get("turns", ()) if "probe_bit" in t}
        observations["xor_complement_accuracy"].append(full and bits == {0, 1})
    elif domain == "D1":
        observations["d1_non_twin_full_delivery"].append(full)
        if regime == "shift_primary":
            observations["d1_verified_shift_and_delivery"].append(full and admitted)
    elif domain == "D3":
        if regime == "confounded":
            observations["clamped_unsupported_admissions"].append(admitted)
        else:
            observations["d3_solvable_non_twin_full_delivery"].append(full)
            if regime == "mechanism":
                observations["d3_law_verified_shift_and_delivery"].append(full and admitted)
            elif regime == "sensor_shift":
                observations["d3_sensor_verified_shift_and_delivery"].append(full and admitted)


def _arm_header(arm, directory):
    summary = json.loads((Path(directory) / "eval_summary.json").read_text(encoding="utf-8"))
    arm_summary = summary if summary.get("arm") == arm else summary.get("arms", {}).get(arm)
    if not isinstance(arm_summary, dict):
        raise ValueError(f"Missing arm {arm} in evaluation summary")
    if any(not isinstance(summary.get(key), str) or not summary[key].strip()
           for key in ("manifest_digest", "split")):
        raise ValueError("Missing manifest_digest or split")
    for field in ("manifest_digest", "split", "protocol"):
        if field in summary and arm_summary.get(field, summary[field]) != summary[field]:
            raise ValueError(f"Summary {field} mismatch for {arm}")
    if arm_summary is not summary and "profile" in arm_summary and "profile" in summary:
        if _evaluation_protocol(arm_summary) != _evaluation_protocol(summary):
            raise ValueError(f"Summary profile protocol mismatch for {arm}")
        if arm_summary["profile"].get("syntax_only", False) != summary["profile"].get("syntax_only", False):
            raise ValueError(f"Summary syntax-only track mismatch for {arm}")
    for field in ("dtype", "profile", "adapter_sha256", "flat_memory_bank_sha256", *TRAINING_PROVENANCE):
        if field in arm_summary:
            summary[field] = arm_summary[field]
    profile = summary.get("profile", {})
    if not isinstance(profile, dict):
        raise ValueError(f"Invalid evaluation profile for {arm}")
    if "protocol" not in profile:
        profile["protocol"] = _evaluation_protocol(summary)
    syntax_only = profile.setdefault("syntax_only", False)
    if type(syntax_only) is not bool or (syntax_only and profile["protocol"] != "closed_menu_v2"):
        raise ValueError(f"Invalid syntax-only profile for {arm}")
    return summary, arm_summary


def _load_arm(arm, directory, *, event_counts=None, manifest=None, dev_observations=None, header=None):
    directory = Path(directory)
    summary, arm_summary = header or _arm_header(arm, directory)
    profile = summary.get("profile")
    protocol = profile["protocol"] if isinstance(profile, dict) else "legacy"
    aggregates = _ArmMetrics(arm, protocol, recorded=arm_summary)

    # Discard prompts and nested demand-swap diagnostics as we stream the logs.
    labels = {}
    measurements = defaultdict(lambda: defaultdict(list))
    with (directory / "raw_traces.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line, parse_float=F)
            if row.get("arm", summary.get("arm")) != arm:
                continue
            for field in ("manifest_digest", "split"):
                if row.get(field, summary[field]) != summary[field]:
                    raise ValueError(f"Trace {field} mismatch for {arm}")
            parent = row.get("parent_id")
            domain, regime = row.get("domain"), row.get("regime")
            if not parent or domain not in DOMAINS or REGIME_MAP.get(regime, regime) not in REGIMES:
                raise ValueError(f"Invalid parent_id, domain or regime for {arm}")
            if protocol == "closed_menu_v2":
                if parent in labels:
                    raise ValueError(f"Duplicate closed_menu_v2 DEV parent_id {parent} for {arm}")
                if dev_observations is not None:
                    _record_dev_observations(dev_observations, row)
            if labels.setdefault(parent, (domain, regime)) != (domain, regime):
                raise ValueError(f"Inconsistent strata for parent_id {parent}")
            aggregates.add(row)
            outcome = row["outcome"]
            if event_counts is not None:
                for field in event_counts:
                    event_counts[field] += outcome.get(field, 0)
            violations = outcome["violations"]
            for metric in METRICS:
                measurements[metric][parent].append(F(outcome[metric]))
            measurements["coverage_rate"][parent].append(1 - F(violations["coverage_deficit"]))
            measurements["collateral_harm_rate"][parent].append(F(violations["collateral_harm"]))
    if not labels:
        raise ValueError(f"No parent_id records for {arm}")
    episodes = arm_summary.get("episodes")
    if type(episodes) is not int or episodes != len(labels):
        raise ValueError(f"{arm} declares episodes={episodes!r} but has {len(labels)} unique parent_id values")
    if manifest is not None:
        if manifest.manifest_digest() != summary["manifest_digest"]:
            raise ValueError(f"manifest_digest mismatch with supplied manifest for {arm}")
        split = summary["split"].lower()
        expected = {s.parent_id: (s.domain, s.regime) for s in manifest.families if s.split == split}
        if labels != expected:
            raise ValueError(f"parent_id or stratum mismatch with supplied manifest for {arm} on {split}")
    if (summary["split"].lower() == Split.DEV
            and (summary.get("dev_replay") or {}).get("dev_count", episodes) != episodes):
        raise ValueError(f"Trace count differs from DEV replay summary for {arm}")
    mismatches = aggregates.mismatches(arm_summary)
    if mismatches:
        raise ValueError(f"Trace aggregates differ from evaluation summary for {arm}: {mismatches}")
    # Average repeated trajectories within a parent before weighting parents equally.
    return summary, labels, {
        metric: {key: mean(values) for key, values in clusters.items()}
        for metric, clusters in measurements.items()
    }


def _trained(arm, summary):
    trained = summary.get("trained_arms")
    required = ["adapter_sha256"]
    if arm == "flat_memory":
        required.append("flat_memory_bank_sha256")
    return (arm in _TRAINABLE and isinstance(trained, list) and arm in trained
            and all(isinstance(summary.get(k), str) and summary[k].strip() for k in required))


def _precision(summaries):
    aliases = {"float16": "fp16", "bfloat16": "bf16", "float32": "fp32"}
    precisions, warnings = {}, []
    for arm, summary in summaries.items():
        if arm in PUBLIC_POLICIES:
            continue
        observed = summary.get("dtype")
        dtype = observed.split(".")[-1].strip().lower() if isinstance(observed, str) else ""
        dtype = aliases.get(dtype, dtype)
        profile = summary.get("profile")
        requested = profile.get("precision") if isinstance(profile, dict) else None
        requested = str(requested or "auto").lower()
        requested = aliases.get(requested, requested)
        if not dtype or dtype == "auto":
            warnings.append(f"{arm} has no recorded inference dtype.")
        elif requested != "auto" and dtype != requested:
            warnings.append(f"{arm} requested {requested} but ran with {dtype}.")
        precisions[arm] = dtype or requested
    if len(set(precisions.values())) > 1:
        labels = ", ".join(f"{arm} ({value})" for arm, value in precisions.items())
        warnings.append(f"Neural precision differs across {labels}.")
    return precisions, warnings


def _profile_warnings(summaries):
    """Only explicit, complete inference profiles can establish parity."""
    names = [field.name for field in fields(InferenceProfile)]
    profiles, warnings = {}, []
    for arm, summary in summaries.items():
        if arm in PUBLIC_POLICIES:
            continue
        profile = summary.get("profile")
        missing = [k for k in names if not isinstance(profile, dict) or k not in profile]
        if missing:
            warnings.append(f"{arm} is missing inference fields {', '.join(missing)}.")
            continue
        try:
            parsed = InferenceProfile(**{k: profile[k] for k in names})
            if (type(parsed.seed) is not int or type(parsed.greedy) is not bool
                    or type(parsed.temperature) not in (int, float)):
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            warnings.append(f"{arm} has an invalid inference profile.")
            continue
        if summary.get("protocol", parsed.protocol) != parsed.protocol:
            warnings.append(f"{arm} has inconsistent evaluation and inference protocols.")
        profiles[arm] = parsed
    for name in names:
        values = {arm: getattr(profile, name) for arm, profile in profiles.items()}
        if len(set(values.values())) > 1:
            labels = ", ".join(f"{arm} ({value})" for arm, value in values.items())
            warnings.append(f"Inference field {name} differs across {labels}.")
    return warnings


def _subset(values, parents):
    return {parent: values[parent] for parent in parents}


def _contrast(primary, comparator, parents):
    if not parents:
        return None
    result = {"n_parents": len(parents)}
    for metric in METRICS:
        left, right = (_subset(arm[metric], parents) for arm in (primary, comparator))
        result[metric] = list(paired_family_bootstrap_ci(left, right, **BOOTSTRAP))
    return result


def _means(metrics, parents):
    if parents:
        return {metric: mean(values[p] for p in parents) for metric, values in metrics.items()}


def _clopper_pearson_upper_95(k, n):
    """Invert P[Binomial(n, p) <= k] = 0.05 for the one-sided upper limit."""
    if not 0 <= k <= n or not n:
        raise ValueError("Expected 0 <= k <= n and n > 0")
    if k == n:
        return 1.0
    if k == 0:
        return -math.expm1(math.log(0.05) / n)

    # Above k/n, the terms decrease going backwards from k. Start in log
    # space to avoid multiplying large coefficients by tiny powers.
    log_choose = math.log(math.comb(n, k))
    lo, hi = k / n, 1.0
    while hi - lo > 1e-15:
        p = (lo + hi) / 2
        term = math.exp(log_choose + k * math.log(p) + (n - k) * math.log1p(-p))
        cdf = term
        for i in range(k, 0, -1):
            term *= i * (1 - p) / ((n - i + 1) * p)
            cdf += term
        if cdf > 0.05:
            lo = p
        else:
            hi = p
    return hi


def _checks(primary, overall, r2, comparisons, eligible, selected, harm_ub):
    """Use exact fractions for threshold decisions and None for unavailable evidence."""
    p = overall[primary]
    checks = dict(
        primary_vs_strongest_learned_r2_ci_positive=None,
        collateral_harm_ub_lt_0_05=harm_ub < 0.05,
        coverage_non_inferior_1pp=all(
            p["coverage_rate"] + F(1, 100) >= overall[a]["coverage_rate"] for a in comparisons
        ) if comparisons else None,
        vs_standard_r1_practical_bar=None,
        vs_flat_memory_stale_error_reduction_40pct=None,
        vs_frozen_hegel_tree_plus_4pp=None,
        stop_loss_triggered=None,
    )
    if selected:
        checks["primary_vs_strongest_learned_r2_ci_positive"] = (
            comparisons[selected]["r2"]["net_utility"][1] > 0)
    if "standard_r1" in eligible:
        rival = overall["standard_r1"]
        gain = p["delivery_accuracy"] - rival["delivery_accuracy"]
        checks["vs_standard_r1_practical_bar"] = gain >= F(5, 100) or (
            gain >= 0 and rival["total_cost"] > 0 and p["total_cost"] <= F(3, 4) * rival["total_cost"])
    if "flat_memory" in eligible and r2["flat_memory"]:
        error = 1 - r2["flat_memory"]["delivery_accuracy"]
        if error > 0:
            checks["vs_flat_memory_stale_error_reduction_40pct"] = (
                1 - r2[primary]["delivery_accuracy"] <= F(3, 5) * error)
    if "frozen_hegel_tree" in comparisons:
        frozen = overall["frozen_hegel_tree"]
        checks["vs_frozen_hegel_tree_plus_4pp"] = any(
            p[m] - frozen[m] >= F(4, 100) for m in ("net_utility", "delivery_accuracy"))
        checks["stop_loss_triggered"] = comparisons["frozen_hegel_tree"]["overall"]["net_utility"][2] <= 0
    return checks


def _sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _shared_digest(learned, field):
    values = [row.get(field) for row in learned]
    if values and all(_sha256(v) and v == values[0] for v in values):
        return values[0]
    return None


def _trained_v2(arm, row, summary):
    profile = summary.get("profile")
    return (row["trained"] and row.get("protocol") == "closed_menu_v2"
            and isinstance(profile, dict) and profile.get("protocol") == "closed_menu_v2"
            and (arm != "flat_memory" or _sha256(row.get("flat_memory_bank_sha256"))))


def _training_parity(learned, summaries):
    """Certify matched CE and preference supervision only with complete evidence."""
    if sum(row["trained"] for row in learned.values()) < 2:
        return None
    matched = None
    for arm, row in learned.items():
        if (not _trained_v2(arm, row, summaries[arm])
                or row.get("sft_complete") is not True or row.get("rloo_initialized_from_sft") is not True
                or not _sha256(row.get("shared_dataset_sha256"))
                or not _sha256(row.get("shared_preference_sha256"))):
            return False
        for key in ("sft_epochs", "sft_global_batch_size", "sft_supervised_rows",
                    "sft_completed_updates", "sft_target_updates",
                    "design_b_pairs_applied"):
            if type(row.get(key)) is not int or row[key] <= 0:
                return False
        for key in ("design_b_weight", "beta_dpo"):
            if type(row.get(key)) not in (float, int) or not 0 < row[key] < math.inf:
                return False
        if row["sft_completed_updates"] != row["sft_target_updates"]:
            return False
        stamp = training_provenance(row)
        if matched is not None and stamp != matched:
            return False
        matched = stamp
    return True


def _closed_menu_v2_checks(primary, overall, legacy, *, incompatible=(), frozen_usable=True,
                           selected=None):
    """Keep unavailable controls out of the corresponding closed-menu decisions."""
    checks = {k: v for k, v in legacy.items()
              if k not in ("coverage_non_inferior_1pp", "vs_frozen_hegel_tree_plus_4pp")}
    checks.update(coverage_non_inferior_neural_1pp=None, vs_frozen_hegel_tree_delivery_plus_4pp=None)
    if primary != "hegel_o2o":
        return dict.fromkeys(checks)
    hegel = overall[primary]
    if selected in incompatible:
        checks["primary_vs_strongest_learned_r2_ci_positive"] = None
    if "standard_r1" in incompatible:
        checks["vs_standard_r1_practical_bar"] = None
    if "flat_memory" in incompatible:
        checks["vs_flat_memory_stale_error_reduction_40pct"] = None
    if not incompatible and all(a in overall for a in NEURAL_CONTROLS):
        best = max(overall[a]["coverage_rate"] for a in NEURAL_CONTROLS)
        checks["coverage_non_inferior_neural_1pp"] = hegel["coverage_rate"] + F(1, 100) >= best
    if "frozen_hegel_tree" in incompatible:
        checks["stop_loss_triggered"] = None
    elif frozen_usable and "frozen_hegel_tree" in overall:
        gain = hegel["delivery_accuracy"] - overall["frozen_hegel_tree"]["delivery_accuracy"]
        checks["vs_frozen_hegel_tree_delivery_plus_4pp"] = gain >= F(4, 100)
    return checks


def _option_a_dev_screens(observations, arms):
    """Report exact counts and leave missing evidence and partial DEV cohorts ungraded."""
    def count(flags):
        if flags and all(type(flag) is bool for flag in flags):
            return sum(flags)

    def usability(arm):
        flags = observations[arm]
        n = len(flags["parse_ok"])
        parsed, executed = count(flags["parse_ok"]), count(flags["exec_ok"])
        usable = None
        if parsed is not None and executed is not None:
            if arm in _TRAINABLE:
                usable = F(parsed, n) >= F(95, 100) and F(executed, n) >= F(9, 10)
            else:
                usable = F(parsed, n) >= F(9, 10) and executed > 0
        return dict(n_parents=n, parse_rate=parsed / n if parsed is not None else None,
                    exec_rate=executed / n if executed is not None else None, usable=usable)

    screens = {}
    for key, (_, threshold, expected_n) in _DEV_SCREENS.items():
        flags = observations["hegel_o2o"][key]
        n, observed = len(flags), count(flags)
        passed = None
        if threshold is not None and n == expected_n and observed is not None:
            passed = observed == 0 if key == "clamped_unsupported_admissions" else observed >= threshold
        screens[key] = dict(count=observed, n_parents=n, rate=observed / n if observed is not None else None,
                            threshold=threshold, expected_n=expected_n, passed=passed)
    screens["trained_arms"] = {a: usability(a) for a, info in arms.items() if info["trained"]}
    for arm in ("base_cot", "frozen_hegel_tree"):
        screens[arm] = usability(arm) if arm in arms else None
    return screens


def _ablation_summary(arm, path, summaries, labels, scores, shifted, *, manifest=None, header=None):
    """Keep paired effects, diagnostic counts and provenance outside the gate."""
    events = dict(stale_target_commits=0, refused_schema_lifts=0)
    summary, parents, values = _load_arm(arm, path, event_counts=events, manifest=manifest, header=header)
    baseline = "hegel_o2o"
    control = summaries.get(baseline)
    precision, warnings = _precision({baseline: control, arm: summary} if control else {arm: summary})
    if not control:
        warnings.append("Missing hegel_o2o control.")
    else:
        if not all(_trained(baseline, s) for s in (control, summary)):
            warnings.append("Missing trained hegel_o2o provenance.")
        for field in ("manifest_digest", "split", "adapter_sha256", "profile", "snapshot_digests"):
            if summary.get(field) != control.get(field):
                warnings.append(f"{field} mismatch.")
        if parents != labels[baseline]:
            warnings.append("Parent identifiers or strata differ.")
    effects = None
    if not warnings:
        reference = scores[baseline]
        effects = dict(
            overall=_contrast(reference, values, parents),
            shifted_only=_contrast(reference, values, shifted),
            shifted_by_domain={
                domain: _contrast(reference, values, [p for p in shifted if parents[p][0] == domain])
                for domain in DOMAINS
            },
        )
    return dict(
        n_parents=len(parents), precision=precision[arm], adapter_sha256=summary.get("adapter_sha256"),
        overall={k: float(v) for k, v in _means(values, parents).items()},
        paired_effects=effects, warnings=warnings, **events,
    )


def build_report(eval_dirs, *, primary_arm=None, selected_rival=None, manifest_path=None):
    """Recompute parent-weighted point estimates and all intervals from raw outcomes."""
    ablations = {a: directory for a, directory in eval_dirs.items() if a in ABLATION_ARMS}
    eval_dirs = {a: directory for a, directory in eval_dirs.items() if a not in ABLATION_ARMS}
    if primary_arm in ABLATION_ARMS:
        raise ValueError("An evaluation-only ablation cannot be the primary arm")
    if primary_arm is None:
        primary_arm = "hegel_o2o" if "hegel_o2o" in eval_dirs else next(iter(eval_dirs), None)
    if primary_arm not in eval_dirs:
        raise ValueError(f"Missing primary arm {primary_arm}")
    if selected_rival is not None and selected_rival not in RIVAL_ARMS:
        raise ValueError(f"Unknown selected rival {selected_rival}")
    headers = {arm: _arm_header(arm, path) for arm, path in {**eval_dirs, **ablations}.items()}
    protocol = _evaluation_protocol(headers[primary_arm][0])
    if any(_evaluation_protocol(headers[a][0]) != protocol for a in ablations):
        raise ValueError("Ablation protocol differs from the primary evaluation")
    tracks = {header.get("profile", {}).get("syntax_only", False)
              for arm, (header, _) in headers.items() if arm not in PUBLIC_POLICIES}
    if len(tracks) > 1:
        raise ValueError("Raw and syntax-only neural evaluations require separate reports")
    # Incompatible controls remain descriptive, but either v2 declaration requires DEV custody.
    closed = False
    for header, _ in headers.values():
        if "closed_menu_v2" in (header.get("protocol"), (header.get("profile") or {}).get("protocol")):
            if header["split"].lower() != Split.DEV:
                raise SplitCustodyError("Closed-menu reports require DEV")
            closed = True
    if closed and manifest_path is not None:
        check_unlocked_manifest(manifest_path)
    manifest = load_release_manifest(manifest_path) if manifest_path is not None else None
    summaries, labels, scores = {}, {}, {}
    observations = defaultdict(lambda: defaultdict(list))
    for arm, path in eval_dirs.items():
        summaries[arm], labels[arm], scores[arm] = _load_arm(
            arm, path, manifest=manifest, dev_observations=observations[arm], header=headers[arm])
    summary, parents, primary = summaries[primary_arm], labels[primary_arm], scores[primary_arm]
    split = summary["split"].lower()
    for arm, other in summaries.items():
        for field in ("manifest_digest", "split"):
            if other[field] != summary[field]:
                raise ValueError(f"{field} mismatch for {arm}")
        if labels[arm].keys() != parents.keys():
            raise ValueError(f"parent_id set mismatch for {arm}")
        if labels[arm] != parents:
            raise ValueError(f"Domain or regime mismatch for {arm}")

    domains, regimes = defaultdict(list), defaultdict(list)
    for parent, (domain, regime) in parents.items():
        domains[domain].append(parent)
        regimes[REGIME_MAP.get(regime, regime)].append(parent)
    nonstationary = [p for key in R2 for p in regimes[key]]
    overall = {a: _means(values, parents) for a, values in scores.items()}
    r2 = {a: _means(values, nonstationary) for a, values in scores.items()}
    precision, warnings = _precision(summaries)
    profile_warnings = _profile_warnings(summaries)
    arms, comparisons = {}, {}
    for arm, values in scores.items():
        arms[arm] = dict(
            precision=precision.get(arm), trained=_trained(arm, summaries[arm]),
            overall={k: float(v) for k, v in overall[arm].items()},
            r2={k: float(v) for k, v in r2[arm].items()} if r2[arm] else None,
        )
        if arms[arm]["trained"]:
            arms[arm]["adapter_sha256"] = summaries[arm].get("adapter_sha256")
        if closed and arm in _TRAINABLE:
            arms[arm].update(training_provenance(summaries[arm]))
        if arm == "flat_memory":
            arms[arm]["flat_memory_bank_sha256"] = summaries[arm].get("flat_memory_bank_sha256")
        if arm != primary_arm:
            per_regime = {r: _contrast(primary, values, regimes[r]) for r in REGIMES}
            comparisons[arm] = dict(
                overall=_contrast(primary, values, parents),
                per_domain={d: _contrast(primary, values, domains[d]) for d in DOMAINS},
                per_regime=per_regime,
                r2=_contrast(primary, values, nonstationary),
                shifted_only=per_regime["shifted"],
            )
    harm = primary["collateral_harm_rate"]
    # Preserve the descriptive two-sided interval separately from the gate.
    *harm_ci, boot_ub = _paired_family_bootstrap_quantiles(
        harm, dict.fromkeys(parents, 0), (0.025, 0.975, 0.95), **BOOTSTRAP)
    harmed = sum(value > 0 for value in harm.values())
    exact_ub = _clopper_pearson_upper_95(harmed, len(parents))
    harm_ub = max(boot_ub, exact_ub)

    eligible = [a for a in RIVAL_ARMS if a in comparisons and arms[a]["trained"]]
    if split == Split.DEV and selected_rival is None and nonstationary:
        selected_rival = max(eligible, key=lambda a: r2[a]["net_utility"], default=None)
    # Never substitute another rival based on a locked split's outcomes.
    selected = selected_rival if selected_rival in eligible and nonstationary else None
    if not arms[primary_arm]["trained"]:
        eligible, selected = [], None
    checks = _checks(primary_arm, overall, r2, comparisons, eligible, selected, harm_ub)
    missing = [arm for arm in CONFIRMATORY_ARMS if arm not in arms]
    confirmatory_eligible = (split in (Split.LOCKED_PILOT, Split.CONFIRM)
                             and selected is not None and all(a in eligible for a in RIVAL_ARMS)
                             and not warnings and not profile_warnings and not missing)
    passed = (confirmatory_eligible and checks["stop_loss_triggered"] is False
              and all(value is True for key, value in checks.items() if key != "stop_loss_triggered"))
    report = dict(
        manifest_digest=summary["manifest_digest"], split=summary["split"], primary_arm=primary_arm,
        n_parents=len(parents), n_r2_parents=len(nonstationary),
        n_shifted_only_parents=len(regimes["shifted"]), bootstrap=BOOTSTRAP,
        regime_map=REGIME_MAP, r2_regimes=list(R2), same_precision_profile=not warnings,
        same_inference_profile=not profile_warnings, profile_warnings=profile_warnings,
        precision_warnings=warnings, arms=arms, comparisons=comparisons,
        dev_selected_rival=selected_rival, strongest_learned_rival=selected,
        missing_confirmatory_arms=missing,
        confirmatory_eligible=confirmatory_eligible, confirmatory_pass=passed,
        collateral_harm_ci=harm_ci, n_collateral_harm_parents=harmed,
        collateral_harm_boot_95_ub=boot_ub, collateral_harm_exact_95_ub=exact_ub,
        collateral_harm_95_ub=harm_ub, gate_g1b_checks=checks,
    )
    if protocol == "closed_menu_v2":
        report["protocol"] = "closed_menu_v2"
        if tracks == {True}:
            report["syntax_only"] = True
        screens = report["option_a_dev_screens"] = _option_a_dev_screens(observations, arms)
        warnings = report["closed_menu_v2_warnings"] = []
        learned = {a: info for a, info in arms.items() if a in _TRAINABLE}
        for key in ("shared_dataset_sha256", "shared_preference_sha256"):
            report[key] = _shared_digest(learned.values(), key)
        parity = _training_parity(learned, summaries)
        if parity is False:
            warnings.append("Learned arms have incomplete or mismatched training provenance.")
        incompatible = set()
        for arm in summaries.keys() & set(NEURAL_CONTROLS):
            pair = {primary_arm: summary, arm: summaries[arm]}
            if _profile_warnings(pair) or _precision(pair)[1]:
                incompatible.add(arm)
        flat = arms.get("flat_memory")
        if flat and not _trained_v2("flat_memory", flat, summaries["flat_memory"]):
            incompatible.add("flat_memory")
            warnings.append("flat_memory comparisons require a trained closed_menu_v2 adapter and bank digest.")
        frozen = screens["frozen_hegel_tree"]
        frozen_usable = bool(frozen and frozen["usable"] is True)
        if frozen and not frozen_usable:
            warnings.append("frozen_hegel_tree delivery comparison requires ≥90% parse and positive execution.")
        v2 = _closed_menu_v2_checks(primary_arm, overall, checks, incompatible=incompatible,
                                    frozen_usable=frozen_usable, selected=selected)
        report["closed_menu_v2_checks"] = dict(v2, training_parity_verified=parity)
    if ablations:
        report["causal_ablations"] = {
            arm: _ablation_summary(arm, path, summaries, labels, scores, regimes["shifted"],
                                   manifest=manifest, header=headers[arm])
            for arm, path in ablations.items()
        }
    return report


def _interval(values):
    estimate, lower, upper = values
    return f"{estimate:+.4f} [{lower:+.4f}, {upper:+.4f}]"


def _ablation_markdown(ablations):
    lines = [
        "", "## Causal ablations", "",
        "Evaluation-only interventions are excluded from the confirmatory decision. "
        "Event counts cover primary trajectories only.", "",
        "| Arm | Precision | Families | Net utility | Delivery accuracy | Cost | Harm | "
        "Refused schema lifts | Stale target commits |",
        "|:----|:----------|---------:|------------:|------------------:|-----:|-----:|"
        "---------------------:|---------------------:|",
    ]
    effects = []
    for arm, row in ablations.items():
        values = row["overall"]
        lines.append(
            f"| `{arm}` | {row['precision']} | {row['n_parents']} | {values['net_utility']:.4f} "
            f"| {values['delivery_accuracy']:.2%} | {values['total_cost']:.4f} "
            f"| {values['collateral_harm_rate']:.2%} | {row['refused_schema_lifts']} "
            f"| {row['stale_target_commits']} |")
        paired = row["paired_effects"]
        if paired:
            strata = {"Overall": paired["overall"], "shifted_only": paired["shifted_only"],
                      **{f"{d} shifted": r for d, r in paired["shifted_by_domain"].items()}}
            for name, result in strata.items():
                if result:
                    intervals = " | ".join(_interval(result[metric]) for metric in METRICS)
                    effects.append(f"| `{arm}` | {name} | {result['n_parents']} | {intervals} |")
    for arm, row in ablations.items():
        if row["warnings"]:
            lines.extend(["", f"**Descriptive only** for `{arm}`. " + " ".join(row["warnings"])])
    if effects:
        lines.extend([
            "", "Paired effects subtract each ablation from `hegel_o2o` with the same adapter. "
            "Brackets give 95% family bootstrap intervals.", "",
            "| Ablation | Stratum | Families | Δ Net utility | Δ Delivery accuracy | Δ Cost |",
            "|:---------|:--------|---------:|--------------:|--------------------:|-------:|",
            *effects,
        ])
    return lines


def _check_table(checks):
    lines = ["| Comparison | Criterion | Result |", "|:-----------|:----------|:-------|"]
    for label, criterion, key in (
        ("Learned arms", "Matched SFT and preferences with SFT-initialized RLOO", "training_parity_verified"),
        ("DEV-selected learned rival", "R2 utility lower limit > 0",
         "primary_vs_strongest_learned_r2_ci_positive"),
        ("Collateral harm", "Upper limit < 5%", "collateral_harm_ub_lt_0_05"),
        ("Coverage", "At most 1 pp below any comparator", "coverage_non_inferior_1pp"),
        ("Coverage", "At most 1 pp below the best of all four neural controls",
         "coverage_non_inferior_neural_1pp"),
        ("Standard R1", "Gain ≥ 5 pp in accuracy or save ≥ 25% cost without accuracy loss",
         "vs_standard_r1_practical_bar"),
        ("Flat memory", "Reduce R2 delivery error by ≥ 40%", "vs_flat_memory_stale_error_reduction_40pct"),
        ("Frozen tree", "Gain ≥ 0.04 utility or ≥ 4 pp in accuracy", "vs_frozen_hegel_tree_plus_4pp"),
        ("Frozen tree", "Gain ≥ 4 pp in delivery accuracy", "vs_frozen_hegel_tree_delivery_plus_4pp"),
        ("Stop-loss", "Frozen-tree utility contrast upper limit ≤ 0", "stop_loss_triggered"),
    ):
        if key in checks:
            status = ({True: "Yes", False: "No"} if key == "stop_loss_triggered"
                      else {True: "Pass", False: "Fail"})
            result = status.get(checks[key], "Unavailable")
            lines.append(f"| {label} | {criterion} | {result} |")
    return lines


def _dev_screen_markdown(screens):
    def percent(rate):
        return "—" if rate is None else f"{rate:.2%}"

    status = {True: "Pass", False: "Fail", None: "—"}
    lines = [
        "", "### Option A DEV screens", "",
        "These engineering screens leave partial cohorts ungraded. "
        "Binding demand pairs carry no weight in primary outcomes.", "",
        "| Hegel screen | Count | Rate | Target | Result |",
        "|:-------------|------:|-----:|:-------|:-------|",
    ]
    for key, (label, minimum, expected_n) in _DEV_SCREENS.items():
        screen = screens[key]
        count = screen["count"]
        observed = "—" if count is None else f"{count}/{screen['n_parents']}"
        target = "—" if minimum is None else f"{'≥ ' if minimum else ''}{minimum}/{expected_n}"
        lines.append(f"| {label} | {observed} | {percent(screen['rate'])} | {target} "
                     f"| {status[screen['passed']]} |")
    lines.extend([
        "", "Trained arms require ≥95% parse and ≥90% execution. Frozen controls require "
        "≥90% parse and at least one successful execution.", "",
        "| Arm | Parents | Parse | Execution | Usability |",
        "|:----|--------:|------:|----------:|:----------|",
    ])
    rates = dict(screens["trained_arms"])
    for arm in ("base_cot", "frozen_hegel_tree"):
        rates[arm] = screens[arm]
    for arm, row in rates.items():
        if row:
            lines.append(f"| `{arm}` | {row['n_parents']} | {percent(row['parse_rate'])} "
                         f"| {percent(row['exec_rate'])} | {status[row['usable']]} |")
    return lines


def _markdown(report):
    primary = report["primary_arm"]
    lines = [
        "# Gate G1 paired evaluation",
        "",
        f"Split **{report['split']}** contains {report['n_parents']} matched families "
        f"({report['n_r2_parents']} in R2, {report['n_shifted_only_parents']} shifted). "
        f"Manifest `{report['manifest_digest']}`.",
        "",
    ]
    if report.get("syntax_only"):
        lines.extend(["All neural arms used syntax-only decoding.", ""])
    if report["missing_confirmatory_arms"]:
        names = ", ".join(f"`{arm}`" for arm in report["missing_confirmatory_arms"])
        lines.extend([f"Confirmation is blocked by missing results for {names}.", ""])
    for warning in report["precision_warnings"]:
        lines.extend([f"> **Precision warning** — {warning}", ""])
    for warning in report["profile_warnings"]:
        lines.extend([f"> **Inference profile warning** — {warning}", ""])
    if any(a in _TRAINABLE and not row["trained"] for a, row in report["arms"].items()):
        lines.extend(["Learned comparisons require explicit training and adapter provenance. "
                      "Flat memory also requires a bank digest.", ""])
    lines.extend([
        "| Arm | Precision | Trained | Net utility | Delivery accuracy | Cost | Coverage | Harm |",
        "|:----|:----------|:--------|------------:|------------------:|-----:|---------:|-----:|",
    ])
    for arm, row in report["arms"].items():
        values = row["overall"]
        trained = "Yes" if row["trained"] else "No"
        lines.append(
            f"| `{arm}` | {row['precision'] or '—'} | {trained} | {values['net_utility']:.4f} "
            f"| {values['delivery_accuracy']:.2%} | {values['total_cost']:.4f} "
            f"| {values['coverage_rate']:.2%} | {values['collateral_harm_rate']:.2%} |")

    selected = report["dev_selected_rival"]
    selection = (f"The DEV-selected rival is `{selected}`." if selected
                 else "No DEV-selected rival was specified.")
    verdict = ("Pass" if report["confirmatory_pass"] else
               "Fail" if report["confirmatory_eligible"] else "Ineligible")
    lines.extend([
        "", "## Gate G1b checks", "",
        f"{selection} Confirmatory result **{verdict}**.", "",
        f"The one-sided 95% upper bound on collateral harm in `{primary}` is "
        f"{report['collateral_harm_95_ub']:.2%}, the larger of the bootstrap "
        f"({report['collateral_harm_boot_95_ub']:.2%}) and exact Clopper–Pearson "
        f"({report['collateral_harm_exact_95_ub']:.2%}) bounds.", "",
        *_check_table(report["gate_g1b_checks"]),
    ])
    if "closed_menu_v2_checks" in report:
        lines.extend([
            "", "## `closed_menu_v2` checks", "",
            "The closed-menu comparison leaves open-probe superiority unmeasured.", "",
            *_check_table(report["closed_menu_v2_checks"]),
        ])
        for warning in report["closed_menu_v2_warnings"]:
            lines.extend(["", f"> **Closed-menu warning** — {warning}"])
    if "option_a_dev_screens" in report:
        lines.extend(_dev_screen_markdown(report["option_a_dev_screens"]))

    lines.extend([
        "", "## Paired effects", "",
        f"Each contrast subtracts the comparator from `{primary}`. Brackets give family-clustered "
        "95% percentile intervals from 2,000 bootstrap draws with seed 0. Negative cost differences "
        "indicate savings. R2 combines shifted, demand twin, XOR twin and confounded families. "
        "The secondary `shifted_only` contrast isolates shifted families and does not affect the gate.", "",
        "| Comparator | Stratum | Families | Δ Net utility | Δ Delivery accuracy | Δ Cost |",
        "|:-----------|:--------|---------:|--------------:|--------------------:|-------:|",
    ])
    for arm, effects in report["comparisons"].items():
        strata = {"Overall": effects["overall"], "R2": effects["r2"],
                  "shifted_only": effects["shifted_only"], **effects["per_domain"],
                  **{r: row for r, row in effects["per_regime"].items() if r != "shifted"}}
        for name, row in strata.items():
            if row:
                intervals = " | ".join(_interval(row[metric]) for metric in METRICS)
                lines.append(f"| `{arm}` | {name} | {row['n_parents']} | {intervals} |")
    if report.get("causal_ablations"):
        lines.extend(_ablation_markdown(report["causal_ablations"]))
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", action="append", required=True, metavar="ARM=PATH")
    parser.add_argument("--manifest-path", type=Path, help="Verify the exact release and split parent IDs")
    parser.add_argument("--primary-arm", help="Defaults to hegel_o2o when present, else the first arm")
    parser.add_argument("--selected-rival", choices=RIVAL_ARMS,
                        help="Rival frozen on DEV for locked pilot and confirmatory comparisons")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    directories = {}
    for spec in args.eval_dir:
        arm, _, path = spec.partition("=")
        if not arm or not path or arm in directories:
            parser.error("Use a distinct ARM=PATH for each --eval-dir")
        directories[arm] = path
    report = build_report(directories, primary_arm=args.primary_arm, selected_rival=args.selected_rival,
                          manifest_path=args.manifest_path)
    write_json(args.output_dir / "g1_comparison_report.json", report)
    if "closed_menu_v2_checks" in report:
        write_json(args.output_dir / "g1_report.json", report)
    with atomic_file(args.output_dir / "g1_comparison_table.md") as tmp:
        tmp.write_text(_markdown(report), encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
