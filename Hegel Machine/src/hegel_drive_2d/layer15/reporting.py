"""Aggregate the held-out E8 cohort in root order and render the review report."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ._compat import load_cognition
from .continuation import LABEL, MODES
from .rif_eval import METRICS, aggregate_rif, root_level_if_diagnostics


_ARMS = {
    "A": "WoTE Frozen Base", "SharedShield": "Base + Shared Shield",
    "ShortlistFixed": "Best fixed expert on discovery", "M_00": "Matched flat incumbent",
    "CalibratedReward": "Base + Calibrated Reward", "StrongFlat": "Strong Flat",
    "M_01": "Horizontal Only", "M_10": "Vertical Only", "B": "HegelDrive-2D (GT predicates)",
    "C_low": "HegelDrive-2D (low noise GT)", "C_med": "HegelDrive-2D (medium noise GT)",
    "C_high": "HegelDrive-2D (high noise GT)", "D": "HegelDrive-2D (deployable perception predicates)",
}
_MEASURES = ("Q", "collision", "censored", "impact_speed", "progress_loss",
             "peak_braking", "rear_risk", "min_margin", "intervention_rate")
_ANCHORS = {"pi_0": "A", "pi_previous": "SharedShield"}
_STATES = ("Safe", "Collision", "Censored")


def _continuation_means(rows, weights):
    result = {}
    for arm in rows[0]:
        result[arm] = {}
        for mode in MODES:
            values = np.array([[row[arm][mode][k] for k in _MEASURES] for row in rows], dtype=float)
            if not np.isfinite(values).all():
                raise ValueError("Non-finite continuation outcome")
            means = np.average(values, axis=0, weights=weights)
            result[arm][mode] = dict(zip(_MEASURES, means.tolist()))
    return result


def _tails(bank, weights):
    """Weighted worst 5% mean with a fractional last observation."""
    result = {}
    for metric in ("peak_braking", "min_margin", "progress_loss"):
        values = np.array([getattr(row, metric) for row in bank.values()])
        order = np.argsort(values if metric == "min_margin" else -values, kind="stable")
        mass = weights[order] / weights.sum()
        included = np.minimum(mass, np.maximum(0., .05 - (mass.cumsum() - mass)))
        result[metric] = float(np.average(values[order], weights=included))
    return result


def _paired_transition_3x3(current_rows, anchor_rows, weights):
    """Anchor rows × current columns, with HT bounds on current minus anchor collision risk."""
    if isinstance(current_rows, Mapping):
        if not isinstance(anchor_rows, Mapping) or current_rows.keys() != anchor_rows.keys():
            raise ValueError("Mismatched paired continuation roots")
        anchor_rows = [anchor_rows[k] for k in current_rows]
        current_rows = list(current_rows.values())
    weights = np.asarray(weights, dtype=float)
    n = len(current_rows)
    if (not n or len(anchor_rows) != n or weights.shape != (n,)
            or not np.isfinite(weights).all() or np.any(weights <= 0.)):
        raise ValueError("Expected paired outcomes and one positive weight per root")

    def state(row):
        if isinstance(row, Mapping):
            collision, censored = row["collision"], row["censored"]
            if collision not in (0, 1) or censored not in (0, 1) or (collision and censored):
                raise ValueError("Invalid continuation flags")
            return 1 if collision else 2 if censored else 0
        return ("CLEAR", "COLLISION", "HORIZON_CENSORED").index(row.status)

    def table(cells):
        return {name: dict(zip(_STATES, row)) for name, row in zip(_STATES, cells.reshape(3, 3).tolist())}

    start = np.array([state(row) for row in anchor_rows])
    end = np.array([state(row) for row in current_rows])
    pairs = 3 * start + end
    counts = table(np.bincount(pairs, minlength=9))
    rates = table(np.bincount(pairs, weights=weights, minlength=9) / weights.sum())
    # Each censored endpoint independently admits either 0 or 1 collision.
    # Even a censored-to-censored pair can contribute anywhere from -1 to +1.
    delta = (end == 1).astype(int) - (start == 1)
    lower = float(np.average(delta - (start == 2), weights=weights))
    upper = float(np.average(delta + (end == 2), weights=weights))
    return dict(raw_counts=counts, ht_rates=rates,
                confirmed_collision_rescue_ht=rates["Collision"]["Safe"],
                confirmed_new_collision_ht=rates["Safe"]["Collision"],
                censoring_resolution_ht=rates["Censored"]["Safe"],
                newly_censored_ht=rates["Safe"]["Censored"],
                censored_to_collision_ht=rates["Censored"]["Collision"],
                conservative_net_collision_bounds_ht=[lower, upper])


def _weighted_comparison(current, anchor, weights):
    """HT descriptive rates. Exact binomial limits use the unweighted root counts."""
    from ..bridges import DrivingBridgeVerifier, PairedEffect
    from ..experiments.stats import EPSILON

    def mean(v, mask=None):
        if mask is None:
            return float(np.average(v, weights=weights))
        return float(np.average(v[mask], weights=weights[mask])) if mask.any() else None

    verifier = DrivingBridgeVerifier()
    severe = []
    for token, row in current.items():
        comparison = PairedEffect("sentinel", 0., anchor[token].contacts, row.contacts)
        severe.append(bool(comparison.contact_vetoes(verifier.severe, verifier.escalation)))
    safe = np.array([row.safe for row in current.values()])
    nominal = np.array([anchor[token].safe for token in current])
    harm, rescue = nominal & ~safe, safe & ~nominal
    improves, worsens = rescue.copy(), harm.copy()
    means, full = {}, {}
    for key, tolerance in EPSILON.items():
        delta = np.array([getattr(row, key) - getattr(anchor[token], key)
                          for token, row in current.items()])
        means[key], full[key] = mean(delta, nominal), mean(delta)
        improves |= delta < -tolerance
        worsens |= delta > tolerance
    return {
        "transition_3x3": _paired_transition_3x3(current, anchor, weights),
        "L1": {"new_severe_rate": mean(severe)},
        "L2": {"nominal_mean_delta": means, "full_mean_delta": full},
        "L3": {"R_harm": mean(harm), "R_rescue": mean(rescue),
               "net_delta_R": mean(harm) - mean(rescue), "conditional_harm": mean(harm, nominal)},
        "L5": {"Win": mean(improves & ~worsens), "Tie": mean(~improves & ~worsens),
               "Loss": mean(~improves & worsens), "Trade-off": mean(improves & worsens)},
    }


def _non_degradation(tokens, rows, weights):
    load_cognition()
    from ..experiments.stats import Outcome, evaluate

    def outcome(row):
        if row["collision"]:
            status = "COLLISION"
            pairs = row.get("simultaneous_contacts", [(row["contact_id"], row["impact_speed"])])
            contacts = tuple((("ego", "track/" + actor), severity) for actor, severity in pairs)
        else:
            status = "HORIZON_CENSORED" if row["censored"] else "CLEAR"
            contacts = ()
        return Outcome(status, row["progress_loss"], row["peak_braking"], row["min_margin"],
                       row["intervention_rate"], bool(row["rear_risk"]), contacts)

    results = {}
    for mode in MODES:
        banks = {arm: {token: outcome(row[arm][mode]) for token, row in zip(tokens, rows)}
                 for arm in rows[0]}
        base, previous = banks["A"], banks["SharedShield"]
        results[mode] = {}
        for arm, current in banks.items():
            stats = evaluate(current, base, previous, sentinel=current,
                             sentinel_base=base, sentinel_previous=previous)
            stats["ht"] = {key: _weighted_comparison(current, banks[other], weights)
                           for key, other in _ANCHORS.items()}
            stats["ht"]["L4"] = {"CVaR_0.95": _tails(current, weights)}
            results[mode][arm] = stats
    return results


def summarize(replay, rows, weights):
    """Merge paired official scores and continuation outcomes with the frozen decisions."""
    weights = np.asarray(weights, dtype=float)
    tokens = [row["token"] for row in rows]
    if not tokens or len(set(tokens)) != len(tokens):
        raise ValueError("Expected unique evaluation tokens")
    regimes = {}
    for name, policy in replay["regimes"].items():
        scores = [row[name]["rif"] for row in rows]
        outcomes = [row[name]["continuation"] for row in rows]
        arms = set(policy["replay"]["raw"]["J"])
        if any(set(rif) != arms or set(forks) != arms for rif, forks in zip(scores, outcomes)):
            raise ValueError("Replay, R/I/F and continuation arms differ")
        regime = dict(policy, rif={}, continuation={})
        valid_idm = [all(rif[arm]["I"][0] is not None and rif[arm]["F"][0] is not None for arm in arms)
                     for rif in scores]
        idm_scores = [rif for rif, ok in zip(scores, valid_idm) if ok]
        idm_weights = weights[np.asarray(valid_idm, dtype=bool)]
        regime["invalid_idm_tokens"] = [t for t, ok in zip(tokens, valid_idm) if not ok]
        regime["valid_idm_count"] = len(idm_scores)
        regime["root_level_if_diagnostics"] = root_level_if_diagnostics(idm_scores)
        for kind, w, iw in (("raw", None, None), ("ht", weights, idm_weights)):
            regime["rif"][kind] = aggregate_rif(idm_scores, iw)
            regime["continuation"][kind] = _continuation_means(outcomes, w)
        regime["non_degradation"] = _non_degradation(tokens, outcomes, weights)
        q_shift = {arm: modes["B1"]["Q"] - modes["B0-Intent"]["Q"]
                   for arm, modes in regime["continuation"]["ht"].items()}
        regime["delta_Q_B1_minus_delta_Q_B0_ht"] = {
            arm: {key: shift - q_shift[ref] for key, ref in _ANCHORS.items()}
            for arm, shift in q_shift.items()}
        regimes[name] = regime
    return dict(replay, regimes=regimes, continuation_label=LABEL, calibration_n=len(tokens),
                non_degradation_anchors=_ANCHORS)


def _table(lines, headers, rows):
    def cell(value):
        if value is None:
            return "n/a"
        if isinstance(value, float):
            return f"{value:.6f}"
        return str(value)

    lines.extend(["", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)])
    lines.extend("| " + " | ".join(map(cell, row)) + " |" for row in rows)
    lines.append("")


def _report_transfer(lines, regime):
    lines.extend(["### Frozen-rule input interventions", "",
                  f"Vertical transfer on evaluation roots is **{regime['vertical_transfer_status']}**. "
                  f"D released {regime['audit']['D']['released_children']} child cells. "
                  "B accepts GT and its perturbations. D accepts WoTE inputs. "
                  "The parent M_01 has no sensor predicates and gives the same result on all five inputs. "
                  "Routing transitions compare each tree with its clean input. Each dropout control "
                  "returns a random subset of B children to M_01, matching the number lost at that noise level. "
                  "Rates below use HT weights.", ""])
    rows = []
    for r, i in zip(regime["frozen_transfer_matrix"]["rows"], regime["frozen_transfer_matrix_idm"]["rows"]):
        inputs = r["input"]
        if "matched_input" in r:
            inputs += f" ({r['matched_input']})"
        rates = r["rates_ht"]
        rows.append((r["tree"], inputs, r["raw"], r["ht"], i["raw"], i["ht"],
                     rates["action_change_rate_vs_M01"], rates["child_activation_rate"],
                     rates["parent_to_child_rate"], rates["child_to_parent_rate"]))
    _table(lines, ("Tree", "Input", "R raw", "R HT", "I raw", "I HT", "Action change vs M_01",
                   "Active child", "Parent → child", "Child → parent"), rows)
    lines.extend(["The paired contrast G_deploy − 0.7 × G_GT uses HT weights and parent-trip clusters. "
                  "The lower endpoint of the 95% normal interval must exceed zero to pass. "
                  "A positive policy contrast alone cannot identify vertical transfer."])
    _table(lines, ("Mode", "Trips", "Effective trips", "Mean", "SE", "95% lower", "Passed", "I_VH"),
           ((mode, c["n_clusters"], c["n_eff_trip"], c["mean"], c["se"], c["lcb_95"], c["passed"],
             regime["replay" if mode == "R" else "idm"]["ht"]["I_VH"])
            for mode, c in regime["paired_linear_contrast"].items()))


def _report_rif(lines, data, arms, diagnostics):
    lines.extend(["### Official NAVSIM v2 R / I / F response attribution", "",
                  "R uses log replay, I uses reactive IDM and F replays the IDM sequence under A. "
                  "Each Delta is a gain over A in the same traffic mode.", "",
                  "`Delta_I(pi) = Delta_R(pi) + D_frozen(pi) + D_response(pi)`", "",
                  "The base shift `D_environment = F(A) - R(A)` cancels in policy gains. "
                  "The policy-specific environment interaction D_frozen is the frozen gain minus "
                  "the replay gain. D_response is the reactive gain minus the frozen gain.", "",
                  "#### Root-level |I − F| audit", "",
                  f"{diagnostics['nonzero_count']} of {diagnostics['total_entries']} root × arm × "
                  f"metric entries differ. The maximum absolute difference is {diagnostics['max_abs_diff']:.6g}. "
                  "Zero differing entries rules out cancellation across roots."])
    _table(lines, ("Arm", "Maximum absolute I − F over roots and six metrics"),
           ((arm, f"{diagnostics['per_arm_max_abs_diff'][arm]:.6g}") for arm in arms))
    terms = ("R", "I", "F", "D_response", "D_environment", "D_frozen")
    for metrics in (METRICS[:1], METRICS[1:]):
        if len(metrics) > 1:
            lines.extend(["<details><summary>Component metrics</summary>"])
        _table(lines, ("Arm", "Weighting", "Metric", *terms),
               ((arm, kind.upper(), metric, *(data[kind][arm][term][metric] for term in terms))
                for arm in arms for kind in ("raw", "ht") for metric in metrics))
        if len(metrics) > 1:
            lines.extend(["</details>", ""])


def _report_transitions(lines, regime, arms):
    lines.extend(["### Paired 3×3 continuation transitions", "",
                  "Each triplet lists current Safe, Collision and Censored outcomes in that order. "
                  "Cells show root count (HT share of the full cohort). Collision → Safe is a "
                  "confirmed rescue. Censored → Safe resolves uncertainty and also counts in L3 rescue. "
                  "Bounds cover current minus reference collision risk with either outcome allowed "
                  "at each censored endpoint. The last column compares the two HT gains in composite Q "
                  "against the same reference.", ""])
    rows = []
    for arm in arms:
        for key, ref in _ANCHORS.items():
            for mode in MODES:
                table = regime["non_degradation"][mode][arm]["ht"][key]["transition_3x3"]
                counts, rates = table["raw_counts"], table["ht_rates"]
                cells = [" / ".join(f"{counts[s][t]} ({rates[s][t]:.5f})" for t in _STATES)
                         for s in _STATES]
                lower, upper = table["conservative_net_collision_bounds_ht"]
                rows.append((arm, ref, mode, *cells, f"[{lower:.6f}, {upper:.6f}]",
                             regime["delta_Q_B1_minus_delta_Q_B0_ht"][arm][key]))
    _table(lines, ("Arm", "Reference", "Mode", "From Safe", "From Collision", "From Censored",
                   "HT collision risk change", "delta_Q_B1 - delta_Q_B0"), rows)


def _report_safety(lines, results, arms):
    lines.extend(["### L1–L5 non-degradation", "",
                  "All evaluation roots serve as L1 sentinels. L2 tests paired upper bounds. "
                  "L3 measures harm and rescue. L4 reports worst 5% clearance in metres. "
                  "L5 shows win, tie, loss and trade-off counts and the 95% upper bound on new failures. "
                  "The JSON includes HT descriptive estimates and raw confidence bounds.", ""])
    for mode in MODES:
        lines.append(f"#### {mode}")
        rows = []
        for arm in arms:
            record = results[mode][arm]
            for key, reference in _ANCHORS.items():
                l3, l5 = record["L3"][key], record["L5"][key]
                rates = record["ht"][key]["L3"]
                counts = "/".join(str(l5[k]) for k in ("Win", "Tie", "Loss", "Trade-off"))
                rows.append((arm, reference, record["L1"]["new_severe_violations"][key],
                             "Pass" if record["L2"][key]["passed"] else "Fail",
                             l3["R_harm"], l3["R_rescue"], rates["R_harm"], rates["R_rescue"],
                             record["L4"]["current"]["CVaR_0.95"]["min_margin"], counts, l5["p_U"]))
        _table(lines, ("Arm", "Reference", "L1 severe", "L2", "L3 harm", "Rescue", "HT harm",
                       "HT rescue", "L4 margin", "L5 W/T/L/Trade", "p_U"), rows)


def render_report(summary):
    """Render the same held-out estimates that appear in the JSON report."""
    split = summary.get("eval_split", "train_calibration")
    folds = ("All train_discovery trips enter discovery. A 15% subset supplies prefix checks. "
             "Separate train_bridge trips supply certification."
             if split == "train_lockbox" else
             "Discovery, validation and bridge folds use separate parent trips in train_discovery.")
    lines = ["# Fast Gate 3 E8 Layer 1.5", "",
             f"Frozen policies were evaluated on {summary['calibration_n']} {split} roots. "
             "HT means use normalized inverse inclusion weights. The HT replay result is the primary "
             "Kill-3a estimate. Raw estimates describe the sampled cohort.", "", folds, "",
             "The bridge checks safe-anchor prevalence on even and odd WoTE anchors, "
             "shield feasibility and paired PDM gains. "
             "The 360-degree NAVSIM shield enforces arc-length kinematic feasibility over the first "
             "1.5 s and safety-head thresholds (NC >= 0.90, DAC >= 0.50, TTC >= 0.50). "
             "Uncertified or out-of-scope cells fall back to the certified parent or the incumbent. "
             "Gray-zone abstentions retain the incumbent M_00, which defaults to A in full-bank runs.", "",
             "C applies the frozen B policy to paired perturbations. The low, medium and high settings "
             "use range noise of 0.25, 0.75 and 2 m, speed noise of 0.15, 0.5 and 1 m/s, "
             "and dropout rates of 5%, 15% and 35%. These are controlled sensitivity settings.", ""]
    if "A2" in summary["regimes"]:
        lines.extend(["A2 adds feasible variants of the top four anchors. "
                      "Variants inherit parent WoTE heads, recompute motion features, "
                      "and receive independent official replay scores.", ""])
    for name, regime in sorted(summary["regimes"].items()):
        replay = regime["replay"]
        arms = [arm for arm in _ARMS if arm in replay["raw"]["J"]]
        lines.extend([f"## {name}", ""])
        if regime.get("shortlist_k", 0) > 0:
            lines.extend([f"All alternative arms share a frozen shortlist of {min(256, regime['shortlist_k'])} "
                          "anchors plus any expansions. M_00 uses SharedShield.", ""])
        if regime.get("multi_regime"):
            lines.extend(["Discovery weights replay and reactive IDM equally. Certification checks both "
                          "regimes and vetoes new confirmed B0-Intent or B1 collisions.", ""])
        lines.extend(["### Kill-3a and perception transfer", "",
                      "G_oracle = J_B − J_A, G_deploy = J_D − J_A and "
                      "eta_transfer = G_deploy / G_oracle when G_oracle is positive."])
        keys = ("G_oracle", "G_deploy", "eta_transfer", "kill3a")
        _table(lines, ("Weighting", *keys),
               ((kind.upper(), *(replay[kind][key] for key in keys)) for kind in ("raw", "ht")))
        lines.append("### A / B / C / D and replay baselines")
        _table(lines, ("Arm", "Policy", "J raw", "J HT"),
               ((arm, _ARMS[arm], replay["raw"]["J"][arm], replay["ht"]["J"][arm]) for arm in arms))
        if "frozen_transfer_matrix_idm" in regime:
            _report_transfer(lines, regime)
        _report_rif(lines, regime["rif"], arms, regime["root_level_if_diagnostics"])
        lines.extend([r"### Closed-loop continuation $Q^{\pi_{\mathrm{cont}}}$", "",
                      f"The {LABEL} executes the selected first 1.5 s and then uses shared "
                      "centerline tracking, IDM and clearance checks to 4 s at 10 Hz. "
                      "The simulator supplies each controller with current vector tracks and the cached route. "
                      "B0-Intent holds measured velocity. B1 brakes 0.8 s after a looming cue. "
                      "Q rewards clear completion and penalizes squared relative impact speed, "
                      "progress loss, peak braking and emergency overrides. "
                      "A projected contact within one second at the horizon counts as censored."])
        forks = regime["continuation"]
        _table(lines, ("Arm", "Mode", "Q raw", "Q HT", "Collision raw", "Collision HT", "Censored HT"),
               ((arm, mode, forks["raw"][arm][mode]["Q"], forks["ht"][arm][mode]["Q"],
                 forks["raw"][arm][mode]["collision"], forks["ht"][arm][mode]["collision"],
                 forks["ht"][arm][mode]["censored"]) for arm in arms for mode in MODES))
        _report_transitions(lines, regime, arms)
        _report_safety(lines, regime["non_degradation"], arms)
        lines.extend(["### Online latency in milliseconds for arm D", "",
                      "Timing covers D from cached WoTE outputs through the selected action, "
                      "including feature computation. It excludes backbone inference, file I/O "
                      "and offline scoring."])
        stages = ("T_features", "T_predicate", "T_guard", "T_rank", "T_repair", "T_fallback", "T_total")
        percentiles = ("P50", "P95", "P99", "Max", "pct_over_5ms")
        _table(lines, ("Stage", *percentiles[:-1], "% > 5ms"),
               ((stage, *(regime["latency_ms"][stage][key] for key in percentiles)) for stage in stages))
    return "\n".join(lines)
