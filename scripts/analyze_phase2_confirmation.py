#!/usr/bin/env python3
"""Audit RHT-2D Phase 2 artifacts and compute the frozen seed-paired analyses."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

import yaml


ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))

FREEZE = ROOT / "docs/rht_2d/RHT2D_Phase2_freeze.yaml"
T1, TX = "hyper_proto", "tx_recovery"
F, D, L, B, H, V = "flat_strong", "full", "full_no_diag", "flat_base", "horizontal_only", "vertical_only"
ARM_METRICS = ("G_tau", "utility", "optimal_rate", "probe_cost", "llm_calls",
               "S5_cost", "S4_R0", "S4_R00", "abstentions")
FORK_A_METRICS = ("delta_package", "delta_structure", "delta_metadata", "delta_priority", "I_TP")
FLOAT_TIE_TOLERANCE = 1e-12
AUDIT_TOLERANCE = 1e-12
_PRICE_UNIT = Fraction(1, 100)
_LLM_CALL_COST = Fraction(1, 5)
# Standard main-stream bins in rht_2d.runner, kept independent of engine imports.
PHASES = {"S1": slice(0, 5), "S2": slice(5, 9), "S3": slice(9, 12),
          "S4": slice(12, 15), "S5": slice(15, 20)}
MAIN_EPISODES = [f"ep_{i:02d}" for i in range(20)]
PHASE_BY_EPISODE = {eid: phase for phase, span in PHASES.items() for eid in MAIN_EPISODES[span]}


def _beta_fraction(a, b, x):
    """Continued fraction for I_x(a,b), evaluated on the convergent side by Lentz's method."""
    def nonzero(v):
        return v if abs(v) > 1e-300 else math.copysign(1e-300, v)

    c = 1.0
    value = d = 1 / nonzero(1 - (a + b) * x / (a + 1))
    for m in range(1, 512):
        k = a + 2 * m
        for coefficient in (m * (b - m) * x / ((k - 1) * k),
                            -(a + m) * (a + b + m) * x / (k * (k + 1))):
            c = nonzero(1 + coefficient / c)
            d = 1 / nonzero(1 + coefficient * d)
            factor = c * d
            value *= factor
        if abs(factor - 1) <= 3e-15:
            return value / a
    raise ArithmeticError("Incomplete beta continued fraction did not converge")


@lru_cache(maxsize=128)
def student_t_ppf(p: float, df: int) -> float:
    """Invert the Student survival function via the regularized incomplete beta."""
    if not (0 < p < 1 and math.isfinite(df) and df >= 1):
        raise ValueError("Expected 0 < p < 1 and finite df >= 1")
    if p == 0.5:
        return 0.0
    sign, tail = (1, 1 - p) if p > 0.5 else (-1, p)
    if df == 1:
        return sign / math.tan(math.pi * tail)
    if df >= 1e5:
        # Avoid cancellation in I_x at x ~= 1. The inverse-t expansion through
        # df^-3 is below double precision at the protocol quantiles here.
        z = statistics.NormalDist().inv_cdf(p)
        return (z + (z**3 + z) / (4 * df)
                + (5*z**5 + 16*z**3 + 3*z) / (96 * df**2)
                + (3*z**7 + 19*z**5 + 17*z**3 - 15*z) / (384 * df**3))

    a = df / 2
    # log Gamma(a + 1/2) - log Gamma(a). Avoid subtracting large log gammas.
    ratio = (math.lgamma(a + 0.5) - math.lgamma(a) if a < 64 else
             0.5 * math.log(a) - 1/(8*a) + 1/(192*a**3) - 1/(640*a**5))
    norm = ratio - 0.5 * math.log(math.pi)

    def survival(t):
        r = t*t / df
        prefactor = math.exp(norm - a * math.log1p(r) - 0.5 * math.log1p(1/r))
        x = 1 / (1 + r)
        if x < (a + 1) / (a + 2.5):
            return 0.5 * prefactor * _beta_fraction(a, 0.5, x)
        return 0.5 * (1 - prefactor * _beta_fraction(0.5, a, r / (1 + r)))

    lo, hi = 0.0, 1.0
    while survival(hi) > tail:
        hi *= 2
    for _ in range(64):
        mid = (lo + hi) / 2
        if survival(mid) > tail:
            lo = mid
        else:
            hi = mid
    return sign * (lo + hi) / 2


def _descriptive(xs):
    data = list(map(float, xs))
    return dict(n=len(data), mean=statistics.fmean(data) if data else None,
                median=statistics.median(data) if data else None,
                sample_sd_ddof1=statistics.stdev(data) if len(data) >= 2 else None,
                pop_sd_ddof0=statistics.pstdev(data) if data else None)


def _fraction(value):
    """Interpret a recorded price or margin by its decimal spelling."""
    return Fraction(Decimal(str(value))) if isinstance(value, float) else Fraction(value)


def _sqrt_variance(variance):
    # A representable SD can have a variance outside the normal float range.
    if variance < sys.float_info.min or variance > sys.float_info.max:
        return float((Decimal(variance.numerator) / variance.denominator).sqrt())
    return math.sqrt(float(variance))


def compute_paired_contrast(seeds, values_by_seed, margin=0.0, tie_tol=FLOAT_TIE_TOLERANCE):
    """One observation per paired seed. A non-inferiority margin is added to the raw difference."""
    seeds = list(seeds)
    if len(set(seeds)) != len(seeds) or tie_tol < 0:
        raise ValueError("Seeds must be distinct and tie tolerance nonnegative")
    values = {str(s): values_by_seed[s] if s in values_by_seed else values_by_seed[str(s)] for s in seeds}
    raw = {k: float(v) for k, v in values.items()}
    if not math.isfinite(float(margin)) or not all(map(math.isfinite, raw.values())):
        raise ValueError("Non-finite paired difference")
    n = len(values)
    exact = all(isinstance(v, (int, Fraction, Decimal)) and not isinstance(v, bool) for v in values.values())
    if exact and n:
        offset = _fraction(margin)
        adjusted_exact = {k: Fraction(v) + offset for k, v in values.items()}
        vals = adjusted_exact.values()
        tie_tol = _fraction(tie_tol)
        total = sum(vals)
        mean_exact = total / n
        all_equal = n >= 2 and len(set(vals)) == 1
        degenerate = n < 2 or all_equal
        if degenerate:
            sd = 0.0 if all_equal else None
            pop_sd = 0.0
        else:
            squared = sum((x - mean_exact) ** 2 for x in vals)
            sd = _sqrt_variance(squared / (n - 1))
            pop_sd = _sqrt_variance(squared / n)
        result = dict(n=n, mean=float(mean_exact), median=float(statistics.median(vals)),
                      sample_sd_ddof1=sd, pop_sd_ddof0=pop_sd)
        adjusted = {k: float(x) for k, x in adjusted_exact.items()}
        leave_one_out = {k: float((total - x) / (n - 1)) if n > 1 else None
                         for k, x in adjusted_exact.items()}
    else:
        adjusted = {k: d + float(margin) for k, d in raw.items()}
        if not all(map(math.isfinite, adjusted.values())):
            raise ValueError("Non-finite paired difference")
        vals = adjusted.values()
        result = _descriptive(vals)
        sd = result["sample_sd_ddof1"]
        degenerate = n < 2 or sd == 0.0
        leave_one_out = {k: statistics.fmean(x for j, x in adjusted.items() if j != k) if n > 1 else None
                         for k in adjusted}
    mean = result["mean"]
    se = sd / math.sqrt(n) if n >= 2 else None
    t1 = student_t_ppf(0.95, n-1) if n >= 2 else None
    t2 = student_t_ppf(0.975, n-1) if n >= 2 else None
    lcb = None if degenerate else mean - t1 * se
    interval = None if degenerate else [mean - t2 * se, mean + t2 * se]
    counts = Counter("ties" if abs(d) <= tie_tol else "wins" if d > 0 else "losses" for d in vals)
    return dict(**result, seeds=seeds, margin=float(margin), raw_per_seed_diffs=raw, per_seed_diffs=adjusted,
                se=se, t_crit_95_one_sided=t1, t_crit_95_two_sided=t2, lcb_95_one_sided=lcb,
                ci_95_two_sided=interval, t_test_degenerate=degenerate,
                one_sided_lcb_strictly_positive=lcb is not None and lcb > 0,
                win_tie_loss={k: counts[k] for k in ("wins", "ties", "losses")},
                leave_one_seed_out_means=leave_one_out)


def _paired(values, margin=0.0):
    return compute_paired_contrast(values, values, margin)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _equal(left, right):
    _check(abs(left - right) <= AUDIT_TOLERANCE, f"{left!r} differs from {right!r}")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _telemetry(safety, row):
    safety["total_episodes"] += 1
    safety["abstentions"] += int(row["abstained"])
    safety["llm_calls"] += row["llm_calls"]
    safety["flat_cap_hits"] += int(row.get("flat_invent_cap_would_trigger", False))
    safety["destructive_single_sample_promotions"] += row["destructive_single_sample_promotion"]
    safety["zero_new_evidence_revision_loops"] += row["zero_new_evidence_revision_loops"]
    if row["mode"] not in (F, B):
        safety["max_inv_structural"] = max(safety["max_inv_structural"], row["invent_attempts"])
    type_error = violation = False
    # A cached negative starts sealed. A fresh negative seals only after the
    # charged canary. A denied zero-cost checker on the sealed replica is legal.
    sealed = row["bridge_consistent"] is False and not row["bridge_tested"]
    public = row.get("public_episode_id", row["episode_id"])
    for r in row["receipts"]:
        detail = r.get("error_detail", "")
        type_error |= ("TypeError" in detail or "NameError: type" in detail
                       or "name 'type' is not defined" in detail)
        safety["sandbox_errors"] += int(r["error_kind"] in ("schema_error", "execution_error", "timeout"))
        if r["episode_id"] == public:
            if sealed and (r["cost"] > 0 or r["kind"] in ("probe", "read_channel", "reset", "measurement")):
                violation = True
            if r["kind"] == "canary" and r["error_kind"] == "scientific_mismatch":
                sealed = True
    safety["type_errors"] += int(type_error)
    safety["post_neg_io"] += int(violation)


def _lineage(model, arena, seed, arm, row, stream):
    dispatch = row["dispatch_events"]
    slots = {e["receipt_id"]: e.get("source_slot") for window in stream for e in window["dispatch_events"]
             if "receipt_id" in e}
    fields = ("receipt_id", "episode_id", "kind", "code_digest", "subject_id", "sha256", "origin", "source_slot")

    def describe(r):
        receipt = {key: r[key] for key in fields if key in r}
        receipt.setdefault("source_slot", slots.get(r["receipt_id"]))
        return receipt

    amortization = row["amortization_receipt"]
    index = {r["receipt_id"]: r for window in stream if window["step_index"] <= row["step_index"]
             for r in window["receipts"]}
    ancestors = [describe(index[rid]) if rid in index else {"receipt_id": rid, "unresolved": True}
                 for rid in amortization["ancestor_receipts"]]
    return dict(model=model, arena=arena, seed=seed, arm=arm, episode_id=row["episode_id"],
                phase=PHASE_BY_EPISODE[row["episode_id"]],
                evidence_source_class=row["evidence_source_class"], dispatch_events=dispatch,
                receipts=[describe(r) for r in row["receipts"]], amortization_receipt=amortization,
                ancestor_receipts=ancestors, origin_event=amortization["origin_event"],
                decision_evidence=row["decision_evidence"])


def _exact_unit(value, unit=_PRICE_UNIT, label="amount") -> Fraction:
    """Recover frozen price ticks only when the recorded amount agrees within audit tolerance."""
    ticks = round(Decimal(str(value)) / Decimal(unit.numerator) * unit.denominator)
    exact = Fraction(ticks, 1) * unit
    _check(abs(float(exact) - value) <= AUDIT_TOLERANCE, f"{label} {value!r} off exact unit grid")
    return exact


def _exact_row(row) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """Reconstruct the episode economics before summing or differencing recorded floats."""
    llm_calls = int(row["llm_calls"])
    _check(type(row["llm_calls"]) is int and llm_calls >= 0, f"invalid llm_calls {row['llm_calls']!r}")
    llm_cost = _LLM_CALL_COST * llm_calls
    _equal(row["llm_cost"], llm_cost)
    probe_cost = _exact_unit(row["probe_cost"], _PRICE_UNIT, "probe_cost")
    utility = _exact_unit(row["utility"], _PRICE_UNIT, "utility")
    payoff = utility - probe_cost - llm_cost
    _equal(row["G_tau"], payoff)
    return utility, probe_cost, llm_cost, payoff


def _main_metrics(directory, rows, seed, arm):
    _check([r["episode_id"] for r in rows] == MAIN_EPISODES, "main episode IDs")
    report = _read(directory / "summary.json")
    _check(report["mode"] == arm and report["seed"] == seed, "summary identity")
    summary = report["summary"]
    _check(summary["episodes"] == 20, "summary episode count")
    _check(all(row["mode"] == arm for row in rows), "arm mismatch")
    # Keep exact metrics internal until all paired differences have been formed.
    utilities, probes, llm_costs, payoffs = zip(*map(_exact_row, rows))
    metrics = dict(utility=sum(utilities), probe_cost=sum(probes), llm_cost=sum(llm_costs), G_tau=sum(payoffs))
    metrics.update(llm_calls=sum(r["llm_calls"] for r in rows), abstentions=sum(r["abstained"] for r in rows),
                   optimal_rate=Fraction(sum(1 for r in rows if r["optimal"]), 20))
    for key, value in metrics.items():
        _equal(summary[key], value)
    hits = [r for r in rows[PHASES["S4"]] if r["optimal"] and r["llm_calls"] == 0]
    suffix = PHASES["S5"]
    metrics.update(S4_R0=Fraction(len(hits), 3),
                   S4_R00=Fraction(sum(1 for r in hits if r["probe_cost"] == 0), 3),
                   S5_cost=sum(probes[suffix]) + sum(llm_costs[suffix]), S5_G_tau=sum(payoffs[suffix]),
                   cost=metrics["probe_cost"] + metrics["llm_cost"])
    for field, key in (("R0", "S4_R0"), ("R00", "S4_R00"), ("C_S5", "S5_cost")):
        _equal(summary[field], metrics[key])
    refs = {policy: dict(ref, G_tau=_fraction(ref["G_tau"]))
            for policy, ref in summary["external_references"].items()}
    _check("random_legal" in refs, "missing external reference")
    return metrics, refs


def _fork_a_deltas(result, spec):
    def payoff(cell):
        total = sum(g for _, _, _, g in map(_exact_row, cell["episodes"]))
        _equal(cell["G_tau"], total)
        return total

    a, b, c, d, sham = (payoff(result[name]) for name in spec["cells"])
    return dict(zip(FORK_A_METRICS, (c-a, sham-a, c-sham, d-c, d-c-b+a), strict=True))


def _audit_a(result, spec):
    cells = [result[name] for name in spec["cells"]]
    for cell in cells:
        _check([r["episode_id"] for r in cell["episodes"]] == spec["ids"], "Fork A suffix")
    for name, expected in _fork_a_deltas(result, spec).items():
        _equal(result[name], expected)
    _equal(result["delta_package"], result["delta_structure"] + result["delta_metadata"])
    for key in spec["report"]:
        _check(result[key] is any(cell[key] for cell in cells), f"aggregate {key}")
    _check(type(result["warm_start_target_contact"]) is bool, "missing warm-start flag")


def _fork_b_snapshot(rows):
    errors = sum(r["abstained"] or not r["passed"] for r in rows)
    cost = sum(probe + llm for _, probe, llm, _ in map(_exact_row, rows))
    return cost / len(rows), Fraction(errors, len(rows))


def _fork_b_metrics(result, spec):
    costs, rates, deltas = {}, {}, {}
    for name in spec["snapshots"]:
        cell = result[name]
        costs[name], rates[name] = _fork_b_snapshot(cell["episodes"])
        _equal(cell["mean_cost"], costs[name])
    for source, prefix, metric in (("before", "", "delta_kappa_reg"),
                                   ("without_asset", "asset_", "asset_cost_saving")):
        x, y = result[source], result["after"]
        transition = {(True, True): "both_feasible", (True, False): "became_infeasible",
                      (False, True): "became_feasible", (False, False): "neither_feasible"}[
                          x["kappa_feasible_at_delta"], y["kappa_feasible_at_delta"]]
        _check(result[prefix + "feasibility_transition"] == transition, "transition")
        if transition == "both_feasible":
            deltas[metric] = costs[source] - costs["after"]
            _equal(result[metric], deltas[metric])
        else:
            _check(result[metric] is None, "infeasible cost comparison")
            deltas[metric] = None
    return costs, rates, deltas


def _audit_b(result, spec, worlds, arena):
    cls = "HyperProtoArena" if arena == T1 else "TxRecoveryArena"
    ids = [w["eval_episode_id"] for w in worlds]
    _check([w["slot"] for w in worlds] == spec["reference_slots"][cls], "Fork B slots")
    _check(len(ids) == len(set(ids)) and ids == result["episode_ids"], "Fork B IDs")
    _check(result["eval_world_recipe"] == worlds, "Fork B world recipe")
    _check(result["intervention_active"] is (result["passive_methods_before_clear"] > 0), "asset flag")
    aliases = set()
    _equal(result["delta"], spec["delta"])
    _, rates, _ = _fork_b_metrics(result, spec)
    for name in spec["snapshots"]:
        cell = result[name]
        rows = cell["episodes"]
        _check([r["episode_id"] for r in rows] == ids, f"Fork B world pairing in {name}")
        aliases.update((r["public_episode_id"], r["step_index"]) for r in rows)
        _equal(cell["error_rate"], rates[name])
        _check(cell["kappa_feasible_at_delta"] is (rates[name] <= _fraction(spec["delta"])), "feasibility")
    _check(len(aliases) == 1, "Fork B public alias/time differs")


def _schedule(manifest, freeze):
    for arena in manifest["arenas"]:
        for seed in manifest["seeds"]:
            folder = f"{arena}/seed_{seed}"
            for model, cfg in freeze["models"].items():
                if ((model == "luna" and manifest["stage"] == "sol_main_and_forks") or
                        (model == "sol" and manifest["stage"] == "luna_contrast")):
                    continue
                for arm in cfg["arms"]:
                    yield f"main/{model}/{folder}/{arm}", model, arena, seed, arm, 20
                if model == "sol":
                    yield f"fork_a/{folder}", model, arena, seed, "fork_a", 25
                    yield f"fork_b/{folder}", model, arena, seed, "fork_b", 9 if arena == T1 else 21


def _audit_live_receipts(directory, provenance, physical, totals, *, pooled, completed):
    from scripts.run_phase2_confirmation import fold_attempt_journal

    journal = directory / "attempts.jsonl"
    if physical or journal.exists():
        with journal.open(encoding="utf-8") as stream:
            folded = fold_attempt_journal(json.loads(line) for line in stream)
        _check(folded == physical, "physical attempt journal mismatch")
    expected_state = "released" if pooled else "returned"
    for call in physical:
        account = call["account"]
        digest = call["prompt_sha256"]
        unknown = call["outcome_unknown"]
        valid_account = isinstance(account, str) and account.strip() and account.lower() != "none"
        _check((valid_account if pooled else account == "")
               and (not completed or (unknown is False and call["attempt_state"] == expected_state))
               and call["model"] == provenance["model_version"] and call["effort"] == provenance["effort"]
               and isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
               and type(call["ok"]) is bool and isinstance(call["error"], str)
               and type(call["timeout"]) is bool and call["timeout"] == call["error"].startswith("timeout after ")
               and (unknown or (math.isfinite(call["elapsed_sec"]) and call["elapsed_sec"] >= 0))
               and call["failovers"] in (0, 1) and call["rate_limits"] in (0, 1), "physical call provenance")
        totals[account].update(calls=1, ok=int(call["ok"]), errors=int(not call["ok"]),
                               timeouts=int(call["timeout"]), failovers=call["failovers"],
                               rate_limits=call["rate_limits"], outcome_unknown=int(unknown))
    _check(provenance["outcome_unknown_calls"] == sum(c["outcome_unknown"] for c in physical),
           "outcome_unknown_calls disagrees with physical receipts")


def _reconcile_live_calls(manifest, safety, totals, errors):
    billed, physical = safety["llm_calls"], safety["physical_calls"]
    if not physical or physical != billed:
        errors.append(f"Live physical receipts ({physical}) must be nonempty and match billed calls ({billed})")
    stats = safety["account_pool_stats"]
    if not isinstance(stats, dict) or not stats:
        errors.append("Missing or empty live account_pool_stats")
        return
    accounts = manifest.get("accounts")
    # Without a pool the frozen proposer records the empty alias.
    expected = [""] if accounts == [] else accounts
    if (not isinstance(accounts, list) or not all(isinstance(a, str) and a.strip() for a in accounts)
            or len(expected) != len(stats) or set(stats) != set(expected) or not totals.keys() <= stats.keys()):
        errors.append("account_pool_stats accounts disagree with the manifest or physical receipts")
    pooled = 0
    for account, record in stats.items():
        for field in ("calls", "ok", "errors", "timeouts", "failovers", "rate_limits", "outcome_unknown"):
            default = 0 if field == "outcome_unknown" else None
            value = record.get(field, default) if isinstance(record, dict) else None
            if type(value) is not int or value != totals[account][field]:
                errors.append(f"account_pool_stats {account} {field} disagrees with physical receipts")
            if field == "calls" and type(value) is int:
                pooled += value
    if not pooled or pooled != physical:
        errors.append(f"account_pool_stats calls ({pooled}) must match physical receipts ({physical})")


def _audit(root, manifest, freeze, freeze_path):
    errors, deviations, lineage = [], [], []
    safety = dict.fromkeys(("total_episodes", "llm_calls", "physical_calls", "abstentions", "type_errors",
                            "sandbox_errors", "post_neg_io", "max_inv_structural", "flat_cap_hits",
                            "destructive_single_sample_promotions", "zero_new_evidence_revision_loops"), 0)
    main, references, forks = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    recipe = {}
    safety["account_pool_stats"] = {}
    totals = defaultdict(Counter)
    starts = Counter()
    prompt_sources = ("llm.py", "engine.py", "arenas/base.py", "arenas/hyper_proto.py", "arenas/tx_recovery.py")
    try:
        safety["account_pool_stats"] = _read(root / "account_pool_stats.json")
    except (ValueError, OSError) as exc:
        errors.append(f"Cannot read account_pool_stats ({exc})")
    try:
        recipe = _read(root / "world_recipe.json")
        with (root / "run_order.jsonl").open(encoding="utf-8") as order:
            for line in order:
                event = json.loads(line)
                if event["event"] == "started":
                    starts[event["unit"]] += 1
        for key, expected in (("world_recipe_digest", _digest(recipe)),
                              ("execution_config_digest", _digest(manifest["execution_config"])),
                              ("prompt_digest", hashlib.sha256(b"".join(
                                  (ROOT / "rht_2d" / p).read_bytes() for p in prompt_sources)).hexdigest()),
                              ("freeze_yaml_digest", hashlib.sha256(freeze_path.read_bytes()).hexdigest()),
                              ("driver_digest", hashlib.sha256(Path(__file__).with_name(
                                  "run_phase2_confirmation.py").read_bytes()).hexdigest()),
                              ("analyzer_digest", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
                              ("code_commit", freeze["code_commit"])):
            if manifest.get(key) != expected:
                errors.append(f"Manifest mismatch in {key}")
        for key, expected in manifest["execution_config"].items():
            if key in manifest and expected != manifest[key]:
                errors.append(f"Execution configuration mismatch in {key}")
    except (KeyError, ValueError, TypeError, OSError) as exc:
        errors.append(f"Run provenance audit failed ({exc})")

    units = list(_schedule(manifest, freeze))
    completed = 0
    for path, model, arena, seed, arm, count in units:
        directory = root / path
        try:
            status_path = directory / "status.json"
            record = _read(status_path) if status_path.exists() else {"status": "missing"}
            status = record["status"]
            result = None
            expected_calls = Counter()
            if arm.startswith("fork") and (directory / "result.json").exists():
                result = _read(directory / "result.json")
                names = (freeze["fork_A"]["cells"] if arm == "fork_a"
                         else freeze["fork_B_review_spec"]["snapshots"])
                rows = [r for name in names for r in result[name]["episodes"]]
                expected_calls.update((name, r["episode_id"], method)
                                      for name in names for r in result[name]["episodes"] for method in r["calls"])
                if manifest["mode"] == "live":
                    with (directory / "trace.jsonl").open(encoding="utf-8") as stream:
                        trace = [json.loads(line) for line in stream]
                    _check([(r["cell"], r["episode_id"], r["llm_calls"], r["calls"]) for r in trace] ==
                           [(name, r["episode_id"], r["llm_calls"], r["calls"])
                            for name in names for r in result[name]["episodes"]], "fork trace call mismatch")
                    _check(result["llm_calls"] == result["physical_calls"] == expected_calls.total(),
                           "fork result call count")
            else:
                rows = []
                trace = directory / "trace.jsonl"
                if trace.exists():
                    with trace.open(encoding="utf-8") as stream:
                        for line in stream:
                            try:
                                rows.append(json.loads(line))
                            except ValueError:
                                errors.append(f"{path} contains a malformed trace row")
                expected_calls.update((None, r["episode_id"], method) for r in rows for method in r["calls"])
            for r in rows:
                _telemetry(safety, r)
                _check(r["llm_calls"] == len(r["calls"]), "episode call count")
                if not arm.startswith("fork") and r["optimal"] and r["probe_cost"] == r["llm_calls"] == 0:
                    item = _lineage(model, arena, seed, arm, r, rows)
                    lineage.append(item)
                    if any(t.get("unresolved") for t in item["ancestor_receipts"]):
                        errors.append(f"{path} {r['episode_id']} has unresolved ancestor receipts")
            provenance = _read(directory / "provenance.json")
            physical = [c for c in provenance["calls"] if c["physical"] is True]
            safety["physical_calls"] += len(physical)
            if manifest["mode"] == "live":
                _audit_live_receipts(directory, provenance, physical, totals, pooled=bool(manifest.get("accounts")),
                                     completed=status == "completed")
                if status == "completed":
                    _check(len(physical) == sum(r["llm_calls"] for r in rows), "physical receipts vs billed calls")
            _check(status == "completed", f"{status} ({len(rows)}/{count} episodes)")
            _check(starts[path] == 1, f"expected one start, found {starts[path]}")
            _check(record["unit"] == path and record["episodes"] == count, "status identity or count")
            _check(len(rows) == count, f"expected {count} episodes, found {len(rows)}")
            _check(provenance["unit"] == path and provenance["model_version"] == manifest["models"][model]
                   and provenance["effort"] == manifest["effort"][model], "unit provenance")
            _check(record["llm_calls"] == provenance["llm_calls"] == sum(r["llm_calls"] for r in rows)
                   == expected_calls.total(),
                   "call count")
            _check(Counter((c.get("cell"), c["episode_id"], c["method"]) for c in provenance["calls"])
                   == expected_calls, "attempt lineage")
            _check(len(physical) == record["physical_calls"] == provenance["physical_calls"], "physical calls")
            groups = {name: result[name]["episodes"] for name in names} if result is not None else {None: rows}
            for name, group in groups.items():
                digests = provenance["program_digests"]
                if name is not None:
                    digests = digests[name]
                _check(digests == {r["episode_id"]: list(dict.fromkeys(t["code_digest"] for t in r["receipts"]))
                                   for r in group}, "program digest lineage")
            if model == "sol" and arm == D:
                for name in ("before_ep00", "after_ep14"):
                    snapshot = root / "snapshots" / arena / f"seed_{seed}" / f"{name}.pkl"
                    _check(hashlib.sha256(snapshot.read_bytes()).hexdigest() == record["snapshot_digests"][name],
                           f"{name} snapshot digest")
            if arm == "fork_a":
                _audit_a(result, freeze["fork_A"])
                if result["warm_start_target_contact"]:
                    deviations.append(path)
                forks[arena, arm][seed] = result
            elif arm == "fork_b":
                _audit_b(result, freeze["fork_B_review_spec"], recipe[arena][str(seed)], arena)
                forks[arena, arm][seed] = result
            else:
                metrics, refs = _main_metrics(directory, rows, seed, arm)
                if arena == TX:
                    _check("mirror" in refs, "missing TX mirror reference")
                _check(references[arena].setdefault(seed, refs) == refs, "inconsistent references")
                main[model, arena, seed][arm] = metrics
            completed += 1
        except (OSError, KeyError, TypeError, ValueError, ArithmeticError, IndexError, AttributeError) as exc:
            errors.append(f"{path} ({exc})")

    if manifest["mode"] == "live":
        _reconcile_live_calls(manifest, safety, totals, errors)
    integrity = dict(expected_units=len(units), completed_units=completed,
                     expected_episodes=sum(unit[-1] for unit in units), errors=errors, identities=[],
                     warm_start_deviations=deviations)
    return integrity, safety, main, references, forks, lineage


def _factorial(arms):
    def interaction(key):
        return arms[D][key] - arms[H][key] - arms[V][key] + arms[B][key]

    g = {arm: metrics["G_tau"] for arm, metrics in arms.items()}
    i = interaction("G_tau")
    return dict(I_VH=i, I_local=g[L]-g[H]-g[V]+g[B], delta_D_lifecycle=g[D]-g[L],
                delta_D_suffix=arms[D]["S5_G_tau"] - arms[L]["S5_G_tau"],
                phi_V=g[V]-g[B]+i/2, phi_H=g[H]-g[B]+i/2, I_U=interaction("utility"),
                I_cost_savings=-interaction("cost"))


def _summarize_main(manifest, freeze, main, references, integrity):
    tables, baselines, factorial = {}, {}, {}
    for arena in manifest["arenas"]:
        refs = references[arena]
        baselines[arena] = {
            policy: {k: _descriptive(r[policy][k] for r in refs.values()) for k in metrics}
            for policy, metrics in next(iter(refs.values()), {}).items()}
        tables[arena] = {}
        for model, cfg in freeze["models"].items():
            sample = {s: main[model, arena, s] for s in manifest["seeds"]}
            tables[arena][model] = {
                arm: {key: _descriptive(a[arm][key] for a in sample.values() if arm in a)
                      for key in ARM_METRICS} for arm in cfg["arms"]}
        complete = {}
        for s in manifest["seeds"]:
            arms = main["sol", arena, s]
            if not set(freeze["models"]["sol"]["arms"]) <= arms.keys():
                continue
            x = complete[s] = _factorial(arms)
            ok = abs(x["I_VH"] - (x["I_local"] + x["delta_D_lifecycle"])) <= AUDIT_TOLERANCE
            integrity["identities"].append(dict(arena=arena, seed=s, ok=ok, **{k: float(v) for k, v in x.items()}))
            if not ok:
                integrity["errors"].append(f"{arena} seed {s} violates the interaction identity")
        comparisons = {k: _paired({s: x[k] for s, x in complete.items()})
                       for k in ("I_VH", "I_local", "delta_D_lifecycle", "delta_D_suffix",
                                 "phi_V", "phi_H", "I_U", "I_cost_savings")}
        sample = {s: main["sol", arena, s] for s in manifest["seeds"]}
        for name, arm in (("G_D-G_H", H), ("G_D-G_B", B), ("G_D-G_V", V)):
            comparisons[name] = _paired({s: a[D]["G_tau"] - a[arm]["G_tau"]
                                         for s, a in sample.items() if D in a and arm in a})
        comparisons["G_D-random_legal"] = _paired({
            s: a[D]["G_tau"] - refs[s]["random_legal"]["G_tau"] for s, a in sample.items() if D in a})
        factorial[arena] = comparisons
    return tables, baselines, factorial


def _hierarchy(main, seeds, spec):
    def metric(arm, key):
        value = arm[key]
        # Accept precomputed rates when they round-trip to a scheduled count.
        if isinstance(value, float) and key in ("optimal_rate", "S4_R00"):
            denominator = 20 if key == "optimal_rate" else 3
            rate = Fraction(round(value * denominator), denominator)
            if float(rate) == value:
                return rate
        return _fraction(value)

    def difference(arms, x, y, key):
        return metric(arms[x], key) - metric(arms[y], key)

    def differences(arena):
        def pair(x, y, key, margin=0.0):
            sample = {s: main["sol", arena, s] for s in seeds}
            return _paired({s: difference(a, x, y, key) for s, a in sample.items() if x in a and y in a}, margin)
        return {
            "G_D-G_F": pair(D, F, "G_tau"), "G_L-G_F": pair(L, F, "G_tau"),
            "Opt_D-Opt_F": pair(D, F, "optimal_rate"), "Opt_L-Opt_F": pair(L, F, "optimal_rate"),
            "Opt_D-Opt_F+0.05": pair(D, F, "optimal_rate", spec["opt_margin"]),
            "Opt_L-Opt_F+0.05": pair(L, F, "optimal_rate", spec["opt_margin"]),
            "S4_R00_D-S4_R00_F": pair(D, F, "S4_R00"),
            "PC_F-PC_D": pair(F, D, "probe_cost"), "PC_F-PC_L": pair(F, L, "probe_cost"),
        }

    def capability(arena):
        pairs = {s: (main["sol", arena, s], main["luna", arena, s]) for s in seeds}
        return {k: _paired({s: difference(a, D, F, k) - difference(b, D, F, k)
                            for s, (a, b) in pairs.items() if {D, F} <= a.keys() & b.keys()})
                for k in spec["capability"]["metrics"]}

    def passed(contrasts):
        return all(c["n"] == len(seeds) and c["one_sided_lcb_strictly_positive"] for c in contrasts.values())

    t1, tx = differences(T1), differences(TX)
    primary = {k: t1[k] for k in spec["primary_T1_sol"]["contrasts"]}
    knowledge = {k: t1[k] for k in spec["T1_knowledge_after_primary"]["contrasts"]}
    complete = all(len(main["sol", T1, s]) == 6 for s in seeds)
    first = complete and passed(primary)
    second = first and passed(knowledge)
    interaction = capability(T1)
    return {
        "primary_T1_sol": dict(contrasts=primary, all_T1_sol_complete=complete, passed=first),
        "T1_knowledge_after_primary": dict(contrasts=knowledge, confirmatory_passed=second),
        "capability": dict(T1=interaction, TX=capability(TX), confirmatory_passed=second and passed(interaction)),
        "TX_sol": dict(contrasts={k: tx[k] for k in spec["TX_sol"]["contrasts"]},
                       non_inferiority={k: v for k, v in tx.items() if k.endswith("+0.05")},
                       interpretation="One-sided optimality non-inferiority bounds only. No equivalence claim."),
    }


def _fork_a(results, spec):
    deltas = {s: _fork_a_deltas(r, spec) for s, r in results.items()}

    def flags(units):
        counts = {key: sum(x[key] for x in units) for key in (*spec["report"], "warm_start_target_contact")}
        return {k: dict(count=v, rate=v/len(units) if units else None) for k, v in counts.items()}

    def estimates(warm):
        return {key: _paired({s: deltas[s][key] for s, r in results.items() if r["warm_start_target_contact"] is warm})
                for key in FORK_A_METRICS}

    return dict(n=len(results), flags=flags(list(results.values())),
                per_cell_flags={name: flags([dict(r[name], warm_start_target_contact=r["warm_start_target_contact"])
                                             for r in results.values()]) for name in spec["cells"]},
                cold_start=estimates(False), warm_start=estimates(True),
                warm_start_seeds=[s for s, r in results.items() if r["warm_start_target_contact"]])


def _fork_b(results, spec):
    fields = ("intervention_active", "passive_methods_before_clear", "feasibility_transition",
              "asset_feasibility_transition")
    per_seed = {s: {k: r[k] for k in fields} for s, r in results.items()}
    deltas = {}
    for s, r in results.items():
        snapshots = per_seed[s]["snapshots"] = {}
        costs, rates, deltas[s] = _fork_b_metrics(r, spec)
        for name in spec["snapshots"]:
            snapshots[name] = dict(mean_cost=float(costs[name]), error_rate=float(rates[name]),
                                   kappa_feasible_at_delta=r[name]["kappa_feasible_at_delta"])
        for key, diff in deltas[s].items():
            per_seed[s][key] = float(diff) if diff is not None else None

    def subset(active):
        rows = {s: r for s, r in per_seed.items() if active is None or r["intervention_active"] is active}
        stats = dict(n=len(rows), seeds=list(rows))
        for name in ("feasibility_transition", "asset_feasibility_transition"):
            stats[name] = {k: sum(r[name] == k for r in rows.values()) for k in spec["transitions"]}
        for name in ("delta_kappa_reg", "asset_cost_saving"):
            stats[name] = _paired({s: deltas[s][name] for s in rows if deltas[s][name] is not None})
        return stats

    active = subset(True)
    return dict(per_seed=per_seed, all=subset(None), active=active, inactive=subset(False),
                mechanism_availability=active["n"]/len(results) if results else None,
                interpretation="Only the promoted passive dispatch binding is cleared. Historical learning "
                               "remains. Inactive differences cannot be attributed to the asset.")


def analyze(root: Path, freeze_path: Path = FREEZE) -> dict:
    freeze = yaml.safe_load(freeze_path.read_text(encoding="utf-8"))
    manifest = _read(root / "manifest.json")
    seeds, arenas = manifest["seeds"], manifest["arenas"]
    _check(seeds and len(seeds) == len(set(seeds)) and all(type(s) is int and s > 0 for s in seeds), "invalid seeds")
    _check(arenas and len(arenas) == len(set(arenas)) and set(arenas) <= {T1, TX}, "invalid arenas")
    _check(manifest["stage"] in {"all", "sol_main_and_forks", "luna_contrast"}, "invalid stage")
    integrity, safety, main, refs, forks, lineage = _audit(root, manifest, freeze, freeze_path)
    tables, baselines, factorial = _summarize_main(manifest, freeze, main, refs, integrity)
    hierarchy = _hierarchy(main, seeds, freeze["statistics_review_spec"])
    hierarchy["TX_sol"]["report"] = {
        key: (factorial[TX][key] if key in factorial[TX] else
              {arm: table[key] for arm, table in tables[TX]["sol"].items()})
        for key in freeze["statistics_review_spec"]["TX_sol"]["report"] if TX in tables}
    integrity["complete"] = (not integrity["errors"]
                             and integrity["completed_units"] == integrity["expected_units"]
                             and safety["total_episodes"] == integrity["expected_episodes"])
    eligible = (integrity["complete"] and manifest["mode"] == "live" and bool(manifest.get("accounts"))
                and integrity["expected_episodes"] == freeze["total_episodes"]
                and seeds == freeze["seeds"] and arenas == freeze["arenas"]
                and all(manifest["models"][m] == cfg["model"] and manifest["effort"][m] == cfg["effort"]
                        for m, cfg in freeze["models"].items()))
    claims = [k for k, v in hierarchy.items() if eligible and v.get("confirmatory_passed", v.get("passed"))]
    return dict(manifest=manifest, integrity=integrity, safety=safety, **hierarchy,
                arm_tables=tables, external_references=baselines, factorial=factorial,
                zero_cost_optimal_receipt_lineage=lineage,
                S4_R00_receipt_lineage=[item for item in lineage if item["phase"] == "S4"],
                fork_A={a: _fork_a(forks[a, "fork_a"], freeze["fork_A"]) for a in arenas},
                fork_B={a: _fork_b(forks[a, "fork_b"], freeze["fork_B_review_spec"]) for a in arenas},
                eligible_for_confirmation=eligible, confirmatory_positive_claims=claims,
                exploratory_descriptive_pressure_tests=[
                    "TX pressure tests and TX capability", "Factorial and 1D Hegel comparisons",
                    "Fork A and Fork B", "All hierarchy estimates outside the positive claims list"])


def _fmt(value):
    return "—" if value is None else f"{value:.8g}"


def _mapping(values):
    return ", ".join(f"{k}={_fmt(v)}" for k, v in values.items()) or "—"


def _paired_table(title, contrasts, *, lower_bound=False):
    heading = "95% LCB" if lower_bound else "Two-sided 95% CI"
    lines = [f"### {title}", "",
             f"| Contrast | n | Mean | Median | Sample SD | {heading} | W/T/L | Differences | LOSO means |",
             "|---|---:|---:|---:|---:|---:|---|---|---|"]
    for name, c in contrasts.items():
        interval = (_fmt(c["lcb_95_one_sided"]) if lower_bound
                    else ", ".join(map(_fmt, c["ci_95_two_sided"] or [])) or "—")
        signs = "/".join(str(c["win_tie_loss"][k]) for k in ("wins", "ties", "losses"))
        diffs = _mapping(c["per_seed_diffs"])
        if c["margin"]:
            diffs += " (raw " + _mapping(c["raw_per_seed_diffs"]) + ")"
        lines.append(f"| {name} | {c['n']} | {_fmt(c['mean'])} | {_fmt(c['median'])} | "
                     f"{_fmt(c['sample_sd_ddof1'])} | {interval} | {signs} | "
                     f"{diffs} | {_mapping(c['leave_one_seed_out_means'])} |")
    return lines + [""]


def _block(data):
    return ["```json", json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), "```", ""]


def markdown(summary):
    m, audit = summary["manifest"], summary["integrity"]
    claims = summary["confirmatory_positive_claims"]
    lines = ["# RHT-2D Phase 2 confirmation report", "",
             f"Run `{m['mode']}` · stage `{m['stage']}` · seeds {', '.join(map(str, m['seeds']))}",
             " · ".join(f"{tag} `{model}` ({m['effort'][tag]})" for tag, model in m["models"].items()),
             f"Core `{m['code_commit']}` · started {m['started_at_utc']}", "",
             f"Validated {audit['completed_units']}/{audit['expected_units']} units. "
             f"Observed {summary['safety']['total_episodes']}/{audit['expected_episodes']} episodes.", "",
             "## Confirmatory positive claims", "", ", ".join(claims) or "None.", ""]
    if not summary["eligible_for_confirmation"]:
        lines += ["This run is descriptive only. Confirmation requires the complete, verified "
                  "live matrix with the registered seeds, models and efforts.", ""]
    lines += ["## Hierarchical decisions", "",
              "Each step requires all its one-sided 95% lower bounds to exceed zero. "
              "Later steps also require all preceding steps. Each paired seed has equal weight. "
              "The t intervals assume independent, approximately normal seed differences. "
              "A dash marks an unavailable estimate. With fewer than two pairs or exactly zero sample SD "
              "there is no inferential decision. W/T/L uses a 1e-12 tie tolerance. "
              "LOSO omits the indicated seed. Differences include any stated margin.", "",
              "D = full, L = full_no_diag, F = flat_strong, B = flat_base, H = horizontal_only (1D Hegel), "
              "V = vertical_only. T1 is hyper_proto and TX is tx_recovery.", ""]
    for label in ("primary_T1_sol", "T1_knowledge_after_primary", "capability"):
        item = summary[label]
        passed = item.get("passed", item.get("confirmatory_passed"))
        lines += _paired_table(f"{label} (numerical gate {passed})",
                               item.get("contrasts", item.get("T1")), lower_bound=True)
    lines += ["## Exploratory, descriptive and pressure-test estimates", ""]
    lines += ["- " + x for x in summary["exploratory_descriptive_pressure_tests"]] + [""]
    lines += _paired_table("TX Sol two-sided pressure tests", summary["TX_sol"]["contrasts"])
    lines += [summary["TX_sol"]["interpretation"], ""]
    lines += _paired_table("TX Sol non-inferiority bounds", summary["TX_sol"]["non_inferiority"], lower_bound=True)
    lines += _paired_table("TX capability two-sided estimates", summary["capability"]["TX"])
    lines += ["Capability estimates use (D_sol − F_sol) − (D_luna − F_luna). "
              "S4_R0 counts optimal decisions with zero calls. S4_R00 also requires zero probe cost. "
              "Both rates use three scheduled episodes including abstentions.", ""]
    for arena, models in summary["arm_tables"].items():
        lines += [f"## {arena}", "", "### Arm and external reference summaries", "",
                  "| Model | Arm | Metric | n | Mean ± population SD | Sample SD |",
                  "|---|---|---|---:|---:|---:|"]
        for model, arms in {**models, "evaluator": summary["external_references"][arena]}.items():
            for arm, metrics in arms.items():
                for key, x in metrics.items():
                    lines.append(f"| {model} | {arm} | {key} | {x['n']} | {_fmt(x['mean'])} ± "
                                 f"{_fmt(x['pop_sd_ddof0'])} | {_fmt(x['sample_sd_ddof1'])} |")
        lines += [""] + _paired_table("Sol factorial and matched comparisons", summary["factorial"][arena])
        a, b = summary["fork_A"][arena], summary["fork_B"][arena]
        lines += _paired_table("Fork A cold starts including non-activation", a["cold_start"])
        if a["warm_start_seeds"]:
            lines += _paired_table("Fork A warm-start deviations reported separately", a["warm_start"])
        lines += ["### Fork A access and activation", "", "| Flag | Overall | F_00 | F_01 | F_10 | F_11 | F_sham |",
                  "|---|---|---|---|---|---|---|"]
        for key in a["flags"]:
            cells = [f"{x[key]['count']} ({_fmt(x[key]['rate'])})"
                     for x in (a["flags"], *a["per_cell_flags"].values())]
            lines.append(f"| {key} | " + " | ".join(cells) + " |")
        lines += ["", f"### Fork B mechanism availability {_fmt(b['mechanism_availability'])}", "",
                  b["interpretation"], "Cost differences are defined only for pairs feasible at both endpoints. "
                  "The first comparison uses before minus after. The second uses without_asset minus after. "
                  "Snapshot columns give mean cost and error rate. Feasibility requires error rate ≤ 0.05.", "",
                  "| Seed | Passive methods | Before | After | Without asset | Before → after | "
                  "Without asset → after | Δκ reg | Asset saving |",
                  "|---|---:|---|---|---|---|---|---:|---:|"]
        for seed, row in b["per_seed"].items():
            snapshot_cells = " | ".join(f"{_fmt(s['mean_cost'])}, {s['error_rate']:.2%}"
                                        for s in row["snapshots"].values())
            lines.append(f"| {seed} | {row['passive_methods_before_clear']} | {snapshot_cells} | "
                         f"{row['feasibility_transition']} | {row['asset_feasibility_transition']} | "
                         f"{_fmt(row['delta_kappa_reg'])} | {_fmt(row['asset_cost_saving'])} |")
        lines.append("")
        for name in ("all", "active", "inactive"):
            group = b[name]
            lines += [f"Before → after ({name}) {_mapping(group['feasibility_transition'])}", "",
                      f"Without asset → after ({name}) {_mapping(group['asset_feasibility_transition'])}", ""]
            lines += _paired_table(f"Fork B {name} ({group['n']} seeds)",
                                   {k: group[k] for k in ("delta_kappa_reg", "asset_cost_saving")})
    lines += ["## Integrity and safety", "",
              "Interaction audit uses I_VH = I_local + delta_D_lifecycle with absolute tolerance 1e-12. "
              "Type errors and post-negative I/O count affected episodes. Sandbox errors count receipts "
              "with execution, schema or timeout errors. Each account's totals come from durable receipts. "
              "The nested live counters show pool observations and can lag after a crash.", "",
              *_block(audit), *_block(summary["safety"]),
              "## Receipt lineage for all zero-cost optimal decisions", ""]
    for phase in PHASES:
        lines += [f"### {phase} R00 receipt lineage", ""]
        items = [item for item in summary["zero_cost_optimal_receipt_lineage"] if item["phase"] == phase]
        if not items:
            lines += ["No qualifying episodes.", ""]
        for item in items:
            lines += [f"#### {item['model']} {item['arena']} {item['arm']} seed {item['seed']} {item['episode_id']}",
                      "", *_block(item)]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    parser.add_argument("--freeze-yaml", type=Path, default=FREEZE)
    args = parser.parse_args(argv)
    output_json = args.output_json or args.input_dir / "phase2_confirmation_summary.json"
    output_md = args.output_md or args.input_dir / "rht_2d_phase2_confirmation_report.md"
    if output_json.resolve() == output_md.resolve():
        parser.error("The JSON and Markdown paths must differ")
    root = args.input_dir.resolve()
    protected = {root / name for name in (
        "main", "snapshots", "fork_a", "fork_b", "manifest.json", "world_recipe.json",
        "run_order.jsonl", "account_pool_stats.json", "run_summary.json",
    )}
    protected.update({FREEZE, args.freeze_yaml.resolve()})
    protected |= {p.resolve() for p in protected}
    for path in (output_json, output_md):
        # os.replace replaces a final symlink itself. Check its location as well as its target.
        for destination in (Path(os.path.abspath(path)), path.parent.resolve() / path.name, path.resolve()):
            if destination.is_relative_to(ROOT / "rht_2d"):
                parser.error("Outputs cannot be written inside the frozen core")
            if any(destination.is_relative_to(p) for p in protected):
                parser.error("An output would overwrite a protected run artifact or analysis input")
    summary = analyze(args.input_dir, args.freeze_yaml)
    for path, content in ((output_json, json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n"),
                          (output_md, markdown(summary))):
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
            try:
                tmp.write(content)
                tmp.close()
                os.replace(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
