#!/usr/bin/env python3
"""Generate reusable booktabs fragments. The paper controls font and placement."""
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np


DATA = Path(__file__).resolve().parent.parent / "data"
TABLES = Path(__file__).resolve().parent.parent / "tables"
ARMS = {
    "A": "Frozen WoTE ($A$)",
    "M_00": "Shared Action Shield ($M_{00}$)",
    "M_01": "Horizontal-Only Parent ($M_{01}$)",
    "M_10": "Discovery + Shared Shield ($M_{10}$)",
    "ShortlistFixed": "ShortlistFixed",
    "CalibratedReward": "CalibratedReward",
    "StrongFlat": "StrongFlat",
    "EvoAD_Frozen_Matched": "EvoAD-Matched",
    "D": r"\textbf{HegelDrive-2D} ($D$)",
}
HARM, RESCUE = r"$1\to0$", r"$0\to1$"
MID, SPACE = r"\midrule", r"\addlinespace"


def read(path):
    return json.loads((DATA / path).read_text(encoding="utf-8"))


def span(n, text, align="l"):
    return rf"\multicolumn{{{n}}}{{@{{}}{align}@{{}}}}{{{text}}}"


def write(name, layout, rows, gap=".85em"):
    """Sequences are data rows. Strings are full-width notes or booktabs rules."""
    columns = (r"@{\hspace{" + gap + "}}").join(layout)
    lines = [r"\begin{tabular}{@{}" + columns + r"@{}}", r"\toprule"]
    for row in rows:
        if isinstance(row, str):
            if row in (MID, SPACE):
                lines.append(row)
                continue
            row = [span(len(layout), row)]
        lines.append(" & ".join(map(str, row)) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    with TemporaryDirectory(dir=TABLES) as staging:
        fragment = Path(staging) / f"tab_{name}.tex"
        fragment.write_text("\n".join(lines), encoding="utf-8")
        fragment.replace(TABLES / fragment.name)


def math(text):
    return "$" + text + "$"


def pct(value, places=1):
    return rf"{value * 100:.{places}f}\%"


def signed(value, places=3):
    rounded = Decimal(str(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    return math(f"{rounded:+f}" if rounded else f"{abs(rounded):f}")


def ci(bounds, scale=100, places=3):
    lo, hi = bounds
    return math(f"[{lo * scale:+.{places}f}, {hi * scale:+.{places}f}]")


def activation_note(counts, trips):
    return (rf"$D$ active on {counts['D_child_active_count']:,}/{counts['n_tokens']:,} frames "
            rf"({pct(counts['D_child_active_rate'])}, {counts['D_child_active_trips_count']}/{trips} trips). "
            rf"{counts['D_diff_M_00_count']:,} edits on {counts['D_diff_M_00_trips_count']}/{trips} trips.")


def navtest(summary, latency, activation, forensics):
    rows = [("Arm", "EPDMS", r"$\Delta$ vs.\ $A$", r"95\% CI", "Edits", HARM, RESCUE, "P50", "P95"), MID]
    with np.load(DATA / "addons/b1_navtest_per_token.npz") as ledger:
        arms = list(ledger["arms"])
        scores, nc, idx = (dict(zip(arms, ledger[key])) for key in ("scores", "nc", "indices"))
    assert set(arms) == set(summary["J"]) == set(ARMS)
    assert np.sum(idx["D"] != idx["M_00"]) == activation["D_diff_M_00_count"]
    for arm, label in ARMS.items():
        score = summary["J"][arm]
        np.testing.assert_allclose(scores[arm].mean(), score)
        pair = summary["paired_vs_A"].get(arm)
        timing = latency["arms_ms"][arm]
        # Strict transitions vs A differ from the child-only attribution in Fig. 3.
        edits = np.count_nonzero(idx[arm] != idx["M_00"])
        harms = np.count_nonzero((nc["A"] == 1) & (nc[arm] == 0))
        rescues = np.count_nonzero((nc["A"] == 0) & (nc[arm] == 1))
        rows.append((label, f"{100 * score:.4f}", signed(100 * pair["mean"], 4) if pair else "---",
                     ci(pair["bootstrap_ci95"], places=4) if pair else "---", f"{edits:,}", harms, rescues,
                     f"{timing['P50']:.2f}", f"{timing['P95']:.2f}"))
    status = ", ".join("C" + key[1:] + (" pass" if result["passed"] else " fail")
                       for key, result in summary["retention"].items())
    folds = forensics["leave_one_trip_out_I_VH"]
    rows.extend([
        MID, r"Edits vs.\ $M_{00}$. NC transitions vs.\ $A$. Trip-bootstrap CIs in points. Unloaded per-arm latency in ms.",
        activation_note(activation, summary["n_clusters"]),
        rf"$D-M_{{10}}$ = {signed(100 * summary['I_VH'], 4)} pt "
        rf"{ci(summary['bootstrap_ci95']['D_minus_M_10'], places=4)}, "
        rf"positive in {folds['n_positive']}/{summary['n_clusters']} leave-one-trip-out folds.",
        rf"Original engineering checks for $D$ (App.~C) $\cdot$ {status}.",
    ])
    write("main_navtest", "lrrrrrrrr", rows, ".59em")


def track_b(online, refs, provenance):
    """Use each screened arm's own contemporaneous ungated comparator."""
    base = read("layer2/fast_gate4_e9_track_b_summary.json")["arms"]
    rounds = refs["rounds"]
    last = rounds[-1]["round"]
    with (DATA / "addons/track_b_equal_edit.csv").open(newline="", encoding="utf-8") as file:
        tokens = [x for x in csv.DictReader(file) if int(x["round"]) == last]
    assert len(tokens) == rounds[-1]["n"]
    primary = online["b3a_primary_parent_partitioned"]
    secondary = online["b3a_secondary_chronological"]
    ungated = "identical_proposal_ungated"
    frozen = rounds[-1]["frozen_D"]
    rows = [("Arm", "R1", "R2", "R3", "Mean", r"$\Delta U$", r"$\Delta D$", "Edits", "Harms"), MID]

    def add(label, values, details, protocol=primary):
        u = protocol[ungated]["R3_J"]
        rows.append((label, *(f"{x * 100:.3f}" for x in (*values, mean(values))),
                     signed(100 * (values[-1] - u)), signed(100 * (values[-1] - frozen)), *details))

    for arm, key, label in (("frozen_A", "a", "Frozen WoTE ($A$)"),
                            ("frozen_M_00", "p", "Frozen $M_{00}$"),
                            ("frozen_D", "d", "Frozen $D$")):
        values = [x[arm] for x in rounds]
        np.testing.assert_allclose(values[-1], mean(float(x[key + "_j"]) for x in tokens))
        add(label, values, (sum(x[key] != x["d"] for x in tokens),
                            sum(float(x[key + "_j"]) < float(x["d_j"]) for x in tokens)))
    rows.append(SPACE)
    for arm, label in (
        ("HegelDrive2D_TrackB_A1", "Uncertified Online A1"),
        ("EvoAD_TrackB_A1_Matched", "Retrieval A1"),
        ("EvoAD_TrackB_Native_PAR", "Native PAR A2"),
    ):
        values = [x["J"] for x in base[arm]["rounds"]]
        np.testing.assert_allclose(values, [x[arm] for x in rounds])
        add(label, values, ("---", "---"))
    rows.append(SPACE)
    for protocol, tier in ((primary, "Primary"), (secondary, "Secondary")):
        level = protocol["evidence_level"].split("_")[1]
        for arm, label in ((ungated, f"Ungated Control ({tier})"),
                           ("screened_online", f"Screened Online ({tier}, Level {level})")):
            stats = protocol[arm]
            values = [stats[f"R{x['round']}_J"] for x in rounds]
            np.testing.assert_allclose(mean(values), stats["mean_3round_J"])
            info = stats["R3_detail"]
            add(label, values, (info["changes_vs_D"], info["harmful"]), protocol)
    rows.extend([
        MID, r"PDM $\times100$. R3 gains vs.\ frozen $D$ and primary ungated $U$ (secondary $U$ for the final two rows).",
        r"Edits and score decreases are relative to frozen $D$ in R3. Dashes mark unavailable counts.",
        rf"Screened updates caused {primary['screened_online']['R3_detail']['new_severe_nc_vs_D']} new severe collisions "
        rf"(primary) and {secondary['screened_online']['R3_detail']['new_severe_nc_vs_D']} (secondary) vs.\ $D$ in R3.",
        r"Screening was a chronological development study conducted after diagnosis.",
        rf"The stream shares {provenance['track_b_trip_overlap_with_e8_dev']} trips with development data and "
        rf"{provenance['track_b_token_overlap_with_e8_all']} tokens across all splits.",
        rf"It shares {provenance['track_b_trip_overlap_with_e8_lockbox']}/{provenance['track_b_n_trips']} trips and "
        rf"{provenance['track_b_log_overlap_with_e8_lockbox']}/{provenance['track_b_n_logs']} logs with the lockbox.",
    ])
    write("main_trackb", "lrrrrrrrr", rows, ".68em")


def layer1():
    summary = read("layer1/multiseed_summary.json")
    runs = [read(f"layer1/seed_{seed}.json")["regimes"] for seed in summary["seeds"]]
    regimes = tuple(summary["regimes"])
    names = {
        "Frozen Base": "Frozen Base",
        "Base + Generic Occlusion Caution": "Base + Generic Occlusion Caution",
        "Base + Shared Shield": "Base + Shared Shield",
        "Strong Flat": "StrongFlat",
        "Strong Flat + Informative Densification": "StrongFlat + Informative Densification",
        "Strong Flat + Transplanted Predicates": "StrongFlat + Transplanted Predicates",
        **{k: ARMS[k] for k in ("M_00", "M_01", "M_10")},
        "M_11": r"\textbf{HegelDrive-2D} ($M_{11}$)",
    }
    assert names.keys() == runs[0][regimes[0]]["E4"]["arms"].keys()

    def measure(getter, plus=False):
        for regime in regimes:
            values = [getter(run[regime]) for run in runs]
            center = f"{mean(values):+.4f}" if plus else f"{mean(values):.4f}"
            yield math(rf"{center} \pm {stdev(values):.4f}")

    rows = [("Arm", *(rf"{key} ($J\pm\mathrm{{SD}}$)" for key in regimes)), MID]
    for arm, label in names.items():
        rows.append((label, *measure(lambda run: run["E4"]["arms"][arm]["J"])))
    rows.extend([MID, (r"Interaction $I_{VH}$", *measure(lambda run: run["E3"]["I_VH"], True))])
    checks, twins = [], []
    for regime in regimes:
        count = sum(run[regime]["kill_2"]["passed"] for run in runs)
        assert count == summary["regimes"][regime]["kill_2_pass_count"]
        checks.append(f"{count}/{len(runs)}")
        stats = [run[regime]["E2"]["hidden_twins"] for run in runs]
        twins.append((sum(x["divergences"] for x in stats), sum(x["comparisons"] for x in stats)))
    rows.extend([("Synergy gate passes", *checks),
                 ("Hidden-twin divergences / checks", *(f"{d:,}/{n:,}" for d, n in twins)),
                 rf"Across both regimes, {sum(d for d, _ in twins):,} divergences in "
                 rf"{sum(n for _, n in twins):,} prefix checks."])
    write("app_layer1", "lrr", rows, "1.8em")


def lockbox():
    raw = read("layer15/e8_lockbox_v3_summary.json")
    regime = raw["regimes"]["A1"]
    audit = regime["audit"]["D"]
    total = audit["discovery_n"] + audit["rule_diagnostics"]["root@1"]["n_roots"] + raw["calibration_n"]
    modes = [regime[x]["ht"] for x in ("replay", "idm")]
    checks = regime["non_degradation"]
    labels = {k: v for k, v in ARMS.items() if k in modes[0]["J"]}
    labels.update({"B": "Oracle GT Tree ($B$)", "C_low": "Low noise", "C_med": "Medium noise",
                   "C_high": "High noise"})
    assert raw["non_degradation_anchors"]["pi_0"] == "A"
    rows = [
        rf"{total:,} DEV roots. Lockbox of {raw['calibration_n']:,} roots, {raw['valid_idm_count']:,} with valid IDM.",
        MID,
        ("Arm", "LogReplay", "Reactive IDM", span(2, r"$B_0$", "c"), span(2, r"$B_1$", "c")),
        ("", "HT score", "HT score", "Severe", "Rescue", "Severe", "Rescue"), MID,
    ]
    for k, label in labels.items():
        events = []
        for mode in ("B0-Intent", "B1"):
            check = checks[mode][k]
            transitions = check["ht"]["pi_0"]["transition_3x3"]["raw_counts"]
            events.extend((check["L1"]["new_severe_violations"]["pi_0"], transitions["Collision"]["Safe"]))
        rows.append((label, *(f"{x['J'][k] * 100:.4f}" for x in modes), *events))
    rows.extend([MID, (r"$\eta_{\mathrm{transfer}}$", *(pct(x["eta_transfer"]) for x in modes), span(4, "")),
                 SPACE, r"HT scores $\times100$. Counts vs.\ $A$ give new L1 severe violations and confirmed collision rescues."])
    for key, label in (("B0-Intent", "$B_0$"), ("B1", "$B_1$")):
        d = checks[key]["D"]
        l2 = d["L2"]["pi_0"]["full_cohort_safety"]
        status = "passed" if d["passed"] else "failed"
        rows.append(rf"$D$ {status} full-cohort check under {label}. Paired collision "
                    rf"95\% upper bound {signed(l2['UCB_95']['collision'], 6)}.")
    write("app_e8_lockbox", "lrrrrrr", rows)


def navhard(summary, activation, pairs):
    """No trip IDs in group rows. Separate descriptive, group-level bootstrap
    score intervals from the supplied paired trip-level contrasts."""
    data = summary["two_stage"]
    n = summary["n_units"]
    rng = np.random.default_rng(summary["seed"])
    draws = rng.integers(n, size=(summary["bootstrap_repetitions"], n))
    rows = [
        ("Arm", "Official", r"$J_{\mathrm{fixed}}$", "Stage mean (0.5/0.5)"),
        (r"EPDMS $\times100$", *([r"Score [95\% CI]"] * 3)), MID,
    ]
    averages = {}
    tokens = [x["now_token"] for x in data["A"]["groups"]]
    for arm, label in ARMS.items():
        groups = data[arm]["groups"]
        assert len(groups) == n and [x["now_token"] for x in groups] == tokens
        scores = np.array([(x["J_official"], x["J_fixed"], (x["J_stage1"] + x["J_stage2"]) / 2)
                           for x in groups]) * 100
        averages[arm] = scores.mean(axis=0)
        np.testing.assert_allclose(averages[arm][:2], [100 * data[arm][k] for k in ("J_official", "J_fixed")])
        bounds = np.quantile(scores[draws].mean(axis=1), [.025, .975], axis=0)
        rows.append((label, *(rf"{v:.3f} $[{lo:.2f}, {hi:.2f}]$"
                              for v, (lo, hi) in zip(averages[arm], bounds.T))))
    rows.extend([MID, (r"Paired trip-bootstrap contrasts", "Official", r"$J_{\mathrm{fixed}}$", "Stage mean")])
    for arm in ("A", "M_10"):
        estimates = [pairs[f"D_minus_{arm}_{k}"] for k in ("official", "fixed")]
        diff = averages["D"] - averages[arm]
        np.testing.assert_allclose(diff[:2], [100 * x["mean"] for x in estimates])
        rows.append(("$D-A$" if arm == "A" else "$D-M_{10}$",
                     *(signed(100 * x["mean"]) + " " + ci(x["bootstrap_ci95"]) for x in estimates),
                     signed(diff[-1]) + " (point only)"))
    rows.extend([
        MID, rf"Score CIs resample {n} groups. Contrast CIs resample {summary['n_clusters']} trips. "
        r"$J_{\mathrm{fixed}}$ differs from the stage mean.",
        r"Reactive IDM in both stages. Frozen WoTE uses zero LiDAR input on synthetic frames.",
        activation_note(activation, summary["n_clusters"]),
    ])
    write("app_navhard", "lrrr", rows, ".75em")


def latency_table(unloaded, nav, hard):
    rows = [
        r"HegelDrive-2D on one unloaded CPU core and the historical contended node.",
        MID, ("Dataset", "Measurement", "P50", "P95", "P99", "Max", r"$>5$ ms", "Mismatches"), MID,
    ]
    for name, summary in (("navtest", nav), ("navhard", hard)):
        lab = unloaded[summary["manifest"]["dataset"]]
        if name == "navhard":
            rows.append(SPACE)
        for label, stats, parity in (
            ("Unloaded, stage total", lab["D_stage_breakdown_ms"]["T_total"], lab["total_mismatches"]),
            ("Unloaded, per arm", lab["arms_ms"]["D"], lab["parity_mismatches"]["D"]),
            ("Contended", summary["latency_ms"]["D"], summary["retention"]["L5"]["by_arm"]["D"]),
        ):
            fraction = stats["pct_over_5ms"] / 100 if "pct_over_5ms" in stats else stats["fraction_over_5ms"]
            rows.append((name, label, *(f"{stats[k]:.2f}" for k in ("P50", "P95", "P99", "Max")),
                         pct(fraction, 3), parity))
    rows.extend([MID, r"Units are ms. The stage total and per-arm timing are separate unloaded measurements.",
                 r"Original engineering check C4 uses the contended measurements."])
    write("app_latency", "llrrrrrr", rows)


def factorial():
    grid = read("addons/b3b_2x2_factorial.json")["factorial_2x2"]
    sweep = read("addons/b3b_dev_tail_ablation.json")["nc_headroom_threshold_sweep"]
    rows = [
        r"\textbf{A.} DEV bridge sensitivity to the discovery percentile of NC headroom",
        ("Percentile", "Active", "Edits", r"$\Delta R$", r"$\Delta I$", r"$\Delta$ Bal.", "Degraded / high", "Gate"),
        MID,
    ]
    for x in sweep:
        name = f"p{x['percentile']}" + (" (frozen)" if x["is_v1_threshold"] else "")
        rows.append((name, f"{x['n_bridge_active']:,}", x["n_bridge_changed"],
                     *(signed(x[f"active_mean_{m}_pt"]) for m in ("R", "I", "bal")),
                     f"{x['high_score_A_degraded']}/{x['high_score_A_active']}",
                     "Pass" if x["bridge_gate_passed"] else "Fail"))
    rows.extend([MID, r"\textbf{B.} Discovery grid and minimum support on the DEV bridge",
                 ("Design", "Grid", "Support", "Probes", "Min. Bal.", r"$B_0$", r"$B_1$", "Released")])
    for key, v in grid.items():
        cells = [cell for cell in v["cells"].values() if cell["submitted"]]
        assert len(cells) == v["submitted_cells"] and sum(c["released"] for c in cells) == v["released_cells"]
        q = v["quantiles"]
        rows.append((math("Q_{" + key.split("_")[1] + "}"), f"p{min(q)}--p{max(q)}",
                     pct(v["min_frac"], 0), v["n_probes"], signed(min(c["mean_bal_pt"] for c in cells)),
                     *(sum(c["v_severe_" + mode] for c in cells) for mode in ("b0", "b1")),
                     f"{v['released_cells']}/{len(cells)}"))
    rows.extend([SPACE, r"Gains in points on active roots. Panel B reports the worst submitted cell, total severe",
                 r"harms under each continuation and releases per submitted cell."])
    write("app_b3b_factorial", "lrrrrrrr", rows, "1em")


def equal_edit():
    data = read("addons/equal_edit_audit_track_b.json")
    rows = [("Arm", "Score", "Edits", HARM, RESCUE, r"$D-\mathrm{arm}$", r"95\% CI"), MID]
    for key, label in (
        ("a", ARMS["A"]), ("p", "Horizontal-Only Parent ($P$)"), ("m", ARMS["M_10"]),
        ("g", "Support-Matched Uncertified Policy ($G$)"), ("d", ARMS["D"]),
        ("random", "Uniform Thinning"), ("head", "Predicted-Benefit Ranking"),
    ):
        v = data["totals"][key]
        pair = data["paired_D_minus_control_pt"].get(key)
        rows.append((label, f"{v['score_pt']:.4f}", f"{v['trajectory_edits_vs_parent']:g}",
                     f"{v['new_1_to_0']:g}", f"{v['severe_0_to_1_rescues']:g}",
                     signed(pair["delta"], 4) if pair else "---",
                     ci(pair["parent_bootstrap95"], 1, 4) if pair else "---"))
    rows.extend([
        MID, rf"Descriptive match on {data['roots']:,} frames. {data['parents_with_nontrivial_thinning']}/{data['parents']} trips "
        r"allow nontrivial thinning. NC transitions vs.\ $A$.",
        r"Edits vs.\ $P$. Parent-trip bootstrap CIs in points. Uniform thinning uses its exact conditional mean.",
    ])
    write("app_equal_edit", "lrrrrrr", rows, ".7em")


def gtrs():
    g = read("gtrs_dev/gtrs_dev_qualification_receipt.json")
    audit = g["audit"]["D"]
    criteria = {
        "native_parity_100pct": ("Exact native parity", f"{g['export_parity_ok']:,}/{g['total_roots']:,}"),
        "adapter_frozen_pre_bridge": ("Adapter frozen before bridge", "Yes" if g["adapter_frozen_pre_bridge"] else "No"),
        "released_children_ge_1": ("At least one released child", f"{audit['released_children']}/{audit['submitted_children']}"),
        "lockbox_child_edits_and_trips": ("Sufficient lockbox edits and trips",
            f"{g['n_lockbox_edits_D_vs_M01']} edits on {g['n_lockbox_edit_trips_D_vs_M01']} trips"),
        "uncertified_edit_ratio_ge_3x": (r"Uncertified edit ratio $\geq 3\times$",
            "Undefined" if g["M10_edit_ratio"] is None else str(g["M10_edit_ratio"])),
        "informative_rejected_children_ge_1": ("At least one informative rejected child", g["informative_rejected_children"]),
        "positive_dev_vs_equal_edit": ("Positive DEV gain over equal-edit controls",
            signed(100 * min(g[f"D_minus_{k}_Bal_ht"] for k in ("head_nat", "head_pdm", "random"))) + " pt (min.)"),
    }
    assert criteria.keys() == g["criteria"].keys()
    rows = [
        rf"\textbf{{GTRS-Dense}} $\cdot$ pure camera, vocabulary only ({g['vocab_size']:,} anchors), {g['total_roots']:,} DEV roots",
        MID, (span(3, "Qualification criterion"), span(3, "Observed", "c"), "Verdict"),
    ]
    for k, (criterion, result) in criteria.items():
        rows.append((span(3, criterion), span(3, result, "c"), "Pass" if g["criteria"][k] else "Stop"))
    verdict = "Qualification stopped" if g["verdict"] == "STOP_QUALIFICATION" else "Qualified"
    rows.extend([
        MID, rf"{verdict} on DEV. Lockbox of {g['n_lockbox']:,} roots across {g['n_lockbox_trips']} trips "
        rf"({g['lockbox_invalid_idm_count']} invalid IDM).",
        ("Arm", "Edits", r"$\Delta R$", r"$\Delta I$", r"$\Delta$ Bal.", "IDM " + HARM, "IDM " + RESCUE),
        MID,
    ])
    # The receipt is oriented comparator -> D. Since D and A coincide on
    # the lockbox, invert score and event directions for arm vs A.
    assert g["edits"]["A"] == g["edits"]["D"] == 0
    order = {
        "A": "Frozen Base Planner ($A$)", "SharedShield": ARMS["M_00"],
        "P": "Horizontal-Only Parent ($P$)", "M_10": ARMS["M_10"],
        "G": "Support-Matched Uncertified Policy ($G$)", "ShortlistFixed": "ShortlistFixed",
        "CalibratedReward": "CalibratedReward", "StrongFlat": "StrongFlat", "D": ARMS["D"],
    }
    for key, name in order.items():
        pair = g["paired"]["A" if key == "D" else key]
        rows.append((name, f"{g['edits'][key]:,}", *(signed(-100 * pair[k]["delta"]["ht"]) for k in ("R", "I", "Bal")),
                     int(pair["I"]["rescues_0_to_1"]["count"]), int(pair["I"]["new_1_to_0"]["count"])))
    rows.extend([SPACE, r"HT gains in points and IDM transitions vs.\ $A$. Edits vs.\ $P$. $D$ abstained throughout."])
    write("app_gtrs_dev", "lrrrrrr", rows)


def boundaries(halos):
    h = read("layer15/fast_gate4_e10_halos_summary.json")
    funnels = read("layer15/e6_bilibili_summary.json")["funnels"]
    b, dev, test = (funnels[key] for key in ("R2", "Dev-E6", "Test-Real"))
    tabs = read("layer15/e6_tabs_l1_3seed_summary.json")
    rows = [(rf"\textbf{{Halos-{h['n_evaluated']}}}", "Collisions", "Rate", r"Exact 95\% CP CI"), MID]
    for arm, label in (("LoggedEgo", "Logged ego"), ("VectorBase_ConstVel", "VectorBase (constant velocity)"),
                       ("VectorSharedShield", "VectorSharedShield"), ("HegelDrive2D_Vector", "HegelDrive-2D (fallback)")):
        x = halos["arms_two_sided_95_cp"][arm]
        lo, hi = x["two_sided_95_cp_ci"]
        rows.append((label, f"{x['collisions']}/{x['n']}", pct(x["rate"], 2), f"[{pct(lo, 2)}, {pct(hi, 2)}]"))
    p = halos["paired_shield_vs_constvel"]["mcnemar_exact_two_sided_p"]
    censored, cells = b["horizon_censored"], b["mandatory_cells"]
    rows.extend([
        rf"Fallback on {pct(h['abstention_rate'], 0)} of cases. Exact McNemar $p={p:.3f}$ for shield vs.\ constant velocity.",
        MID, (r"\textbf{Bilibili}", "DEV clips", "Test clips", "All clips"),
    ])
    for key, count in b["terminal_state"].items():
        split = [x["terminal_state"][key] for x in (dev, test)]
        assert sum(split) == count
        rows.append((key.replace("_", " ").capitalize(), *split, f"{count}/{b['n']}"))
    assert sum(b["terminal_state"].values()) == b["n"]
    selected = sum(run["selected_arm"] == "A" for run in tabs["runs"])
    rows.extend([
        rf"Horizon censoring affected {censored}/{cells} mandatory cells ({pct(censored / cells)}) across {b['n']} clips.",
        MID, (r"\textbf{Sampling}", "Acceptance", "Yield / 1k sims", "Yield / CPU s"),
    ])
    for arm, label in (("A", "Forward perturbation"), ("B", "Backward terminal sampling")):
        metrics = tabs["aggregate_arms"][arm]
        values = []
        for key in ("acceptance_rate", "Y_alias_per_1k_sims", "Y_alias_per_cpu_s"):
            x = metrics[key]
            if key == "acceptance_rate":
                values.append(rf"{pct(x['mean'])} $\pm$ {pct(x['std'])}")
            else:
                values.append(rf"{x['mean']:.2f} $\pm$ {x['std']:.2f}")
        rows.append((label, *values))
    rows.append(rf"Mean $\pm$ SD across seeds. Forward sampling selected in {selected}/{len(tabs['seeds'])} runs.")
    write("app_boundaries", "lrrr", rows, "1.4em")


def forensics_9():
    """Auto-generate the 9 child-attributed collision transition rows with exact
    case-ID alignment to build_fig5_bev_forensics.py."""
    ledger = read("addons/b1_navtest_figure5_and_audit.json")
    cases = [c for c in ledger["figure5_cases"] if c["attribution"] == "released_child_only"]
    rescues = [c for c in cases if "confirmed_nc_rescue" in c["tags"]]
    harms = [c for c in cases if "new_at_fault_collision" in c["tags"]]

    def max_disp(c):
        traj = c["bev"]["ego_sim_ego"]
        a, d = (np.asarray(traj[k])[:, :2] for k in "AD")
        return float(np.linalg.norm(d - a, axis=1).max())

    def dhead(c, head):
        key = "pred_" + head.lower()
        return c["arms"]["D"][key] - c["arms"]["A"][key]

    full = [c for c in rescues if c["arms"]["A"]["realized"]["no_at_fault_collisions"] == 0
            and c["arms"]["D"]["realized"]["no_at_fault_collisions"] == 1]
    fig_rescues = sorted(full, key=max_disp, reverse=True)[:2]
    fig_tokens = {c["token"] for c in fig_rescues}
    rest_rescues = sorted([c for c in rescues if c["token"] not in fig_tokens],
                          key=lambda c: dhead(c, "NC"), reverse=True)
    ordered_rescues = fig_rescues + rest_rescues
    assert len(ordered_rescues) == 7 and len(harms) == 2

    rows = [
        ("Case", r"$\mathrm{NC}_{A\to D}$", r"$\mathrm{DAC}_{A\to D}$",
         r"$\Delta\hat{p}_{\mathrm{NC}}$", r"$\Delta\hat{p}_{\mathrm{TTC}}$",
         r"$\Delta\hat{p}_{\mathrm{DAC}}$", r"$\Delta$EPDMS"),
        MID,
    ]

    def fmt_row(label, c):
        ra, rd = c["arms"]["A"]["realized"], c["arms"]["D"]["realized"]
        nc_s = rf"${ra['no_at_fault_collisions']:.1f}\to {rd['no_at_fault_collisions']:.1f}$"
        dac_s = rf"${ra['drivable_area_compliance']:.1f}\to {rd['drivable_area_compliance']:.1f}$"
        return (label, nc_s, dac_s,
                signed(dhead(c, "NC"), 6), signed(dhead(c, "TTC"), 6),
                signed(dhead(c, "DAC"), 6), signed(c["delta_score_D_vs_A"], 4))

    for idx, c in enumerate(ordered_rescues, 1):
        tag = " (Fig.)" if idx <= 2 else ""
        rows.append(fmt_row(f"Child Rescue {idx}{tag}", c))
    rows.append(MID)
    for idx, c in enumerate(harms, 1):
        rows.append(fmt_row(f"Collision Harm {idx} (Fig.)", c))
    rows.extend([
        MID,
        r"Normalized EPDMS differences ($S_D - S_A$) and predicted head deltas ($D - A$).",
        r"Cases marked (Fig.) match the four BEV map panels Rescue 1--2 and Harm 1--2 identically.",
    ])
    write("app_forensics_9", "lrrrrrr", rows, ".75em")


def bridge_ablation():
    """Auto-generate WoTE bridge gate criterion breakdown & lambda sensitivity."""
    e8 = read("layer15/e8_lockbox_v3_summary.json")
    rd = e8["regimes"]["A1"]["audit"]["D"]["rule_diagnostics"]
    names = {
        "root@1": "Global parent",
        "select_0@1": "Cell (0,0)",
        "select_1@1": r"\textbf{Cell (0,1)}",
        "select_2@1": "Cell (1,0)",
        "select_3@1": "Cell (1,1)",
    }
    rows = [
        ("Candidate", "Expert", "$n$", "$C$", r"$\Delta R$", r"$\Delta I$", r"$\Delta\mathrm{Bal}\pm\mathrm{SE}$",
         "$B_0/B_1$", r"$\lambda=0$", r"$0.5$", r"$\ge 1$"),
        MID,
    ]
    for key, label in names.items():
        v = rd[key]
        def passes(lam):
            ok = ((v["mean_bal"] - lam * v["se_bal"]) > 0
                  and (v["mean_R"] - lam * v["se_R"]) >= -0.001
                  and (v["mean_I"] - lam * v["se_I"]) >= -0.001
                  and v["v_severe_b0"] == 0 and v["v_severe_b1"] == 0
                  and v["mean_bal_vs_A"] > 0 and v["mean_bal_vs_shield"] >= 0
                  and v["observation_passed"] and v["execution_passed"] and v["n_clusters"] >= 4)
            return r"\textbf{Pass}" if (ok and lam == 0.5) else ("Pass" if ok else "Fail")
        exp = v["expert"].replace("_", r"\_")
        bal = rf"${100*v['mean_bal']:+.3f}\pm{100*v['se_bal']:.3f}$"
        rows.append((label, exp, f"{v['n_roots']:,}", v["n_clusters"],
                     signed(100 * v["mean_R"], 3), signed(100 * v["mean_I"], 3),
                     bal, f"{v['v_severe_b0']}/{v['v_severe_b1']}",
                     passes(0.0), passes(0.5), passes(1.0)))
    rows.extend([
        MID,
        r"Bridge gains in pt ($\times 100$). $B_0/B_1$ counts new severe continuation violations vs.\ $A$.",
        r"Cell (1,0) fails solely via $B_1=1$; Cell (1,1) fails solely via $\lambda=0.5$; $\lambda\ge 1.0$ abstains (0/4).",
    ])
    write("app_bridge_ablation", "llrrrrrrrrr", rows, ".55em")


def main():
    TABLES.mkdir(exist_ok=True)
    one = read("layer15/fast_gate4_e9_one_stage_summary.json")
    two = read("layer15/fast_gate4_e9_two_stage_summary.json")
    forensics = read("layer15/posthoc_forensics_p0_a_to_g.json")
    act = read("addons/b1_navtest_figure5_and_audit.json")["p1_3_fixed_activation_accounting"]
    latency = read("addons/b2_unloaded_latency.json")
    navtest(one, latency["navtest"], act["navtest"], forensics["P0_C_G_navtest"])
    track_b(read("addons/b3a_and_equal_edit_results.json"),
            forensics["P0_F_track_b_contemporaneous_frozen_ref"], forensics["P0_E_provenance"])
    layer1()
    lockbox()
    navhard(two, act["navhard_two_stage"], forensics["P0_B_navhard"])
    latency_table(latency, one, two)
    factorial()
    equal_edit()
    gtrs()
    boundaries(forensics["P0_A_halos"])
    forensics_9()
    bridge_ablation()


if __name__ == "__main__":
    main()
