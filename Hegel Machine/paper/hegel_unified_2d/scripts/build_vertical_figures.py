#!/usr/bin/env python3
"""Rebuild the vertical empirical panels at manuscript scale from local evidence."""
from __future__ import annotations

import math
import sys
from random import Random

# Importing the figure helpers and the offline harness must not write to their trees.
sys.dont_write_bytecode = True
from build_unified_hero_figure import (
    ROOT, EVIDENCE, NAVY, INK, MUTED, BORDER, SAGE, STEEL, TERRA, PLUM,
    OCHRE, SLATE, SAGE_BG, TERRA_BG, WHITE,
    canvas, plot_area, label, rule, header, box, publish, load_guard, read_json,
)
import numpy as np

sys.path[:0] = [str(ROOT / name) for name in ("src", "scripts")]
import run_m13_m2a_sweeps as sweep


def key(page, x, y, name, color, marker="s", ls=None, hollow=False, size=7.6):
    """Frameless legend with the same mark and dash coding as the data."""
    if ls:
        page.plot([x, x+13], [y, y], color=color, ls=ls, lw=1.45)
    page.plot(x + (6.5 if ls else 3.5), y, marker=marker, color=color,
              ms=4.3 if ls else 5.6, mec=color, mew=.9, mfc=WHITE if hollow else color)
    label(page, x + (17 if ls else 10), y, name, size)


def guard_bars(fig, page, metrics, lineages, probes):
    header(page, 3, 255, "a", "Extrapolation guard")
    label(page, 3, 28, f"{lineages} frozen real-world lineages  ·  {probes} probes", 8, MUTED)
    colors = (TERRA, STEEL, SAGE, PLUM)
    for i, name in enumerate(("Unguarded Graph", "Matched Always-Fallback",
                              "Matched Selective Guard", "Guarded Graph")):
        key(page, 4 + 113 * (i % 2), 42 + 12 * (i // 2), name, colors[i])
    # The error measures share a log baseline. Failure counts have a linear zero.
    errors = plot_area(fig, 19, 70, 172, 164)
    errors.set_yscale("log")
    errors.set(xlim=(-.5, 7.95), ylim=(.5, 100), xticks=[])
    errors.set_yticks([.5, 1, 5, 10, 50], labels=["0.5", "1", "5", "10", "50"])
    errors.minorticks_off()
    counts = plot_area(fig, 189, 70, 254, 164)
    counts.set(xlim=(-.5, 3.5), ylim=(0, 75), xticks=[], yticks=[0, 20, 40, 60])
    for j, values in enumerate(metrics):
        ax = counts if j == 2 else errors
        base = ax.get_ylim()[0]
        for i, (v, col) in enumerate(zip(values, colors)):
            x = i + (4.45 if j == 1 else 0)
            ax.bar(x, v-base, width=.72, bottom=base, color=col)
            digits = f"{v:.0f}" if j == 2 else f"{v:.2f}" if v < 10 else f"{v:.1f}"
            ax.annotate(digits, (x, v), xytext=(0, 2), textcoords="offset points",
                        va="bottom", ha="center", color=INK, fontsize=7.6, fontstretch="condensed")
    for x, name in [(55, "Mean NRMSE"), (136, "CVaR90"), (222, "Composite")]:
        label(page, x, 174, name, 7.6, INK, True, "center")
    label(page, 94, 187, "Error relative to tolerance  ·  log scale", 7.6, MUTED, align="center")
    label(page, 222, 186, "failures", 7.6, INK, True, "center")


def sensor_payoffs(fig, page, experiment):
    results = experiment["results"]["confirm"]
    tariffs = sorted(results, key=float)
    engines = len(experiment["cohorts"]["confirm"])
    costs = np.array(tariffs, dtype=float)
    adaptive, flat = "G_11_prospective", "F_01_inc_prospective"
    if not all(row[adaptive] == row[flat] for row in results.values()):
        raise ValueError("Adaptive arms differ")
    header(page, 265, 477, "b", "Prospective sensor acquisition", SAGE)
    label(page, 265, 28, f"C-MAPSS FD003  ·  {engines} engines  ·  retrospective", 7.7, MUTED)
    styles = [
        ("Passive", "Passive", SLATE, "o", "--", 265, 42),
        ("AcquireAll", "Acquire All", TERRA, "v", "-", 321, 42),
        ("Fixed_1_Sensor", "Fixed 1-Sensor", STEEL, "s", "-", 393, 42),
        ("Fixed_2_Sensor", "Fixed 2-Sensor", PLUM, "^", "--", 265, 55),
        (adaptive, "Adaptive Guard", SAGE, "o", "-", 348, 55),
    ]
    ax = plot_area(fig, 296, 67, 468, 137)
    highlight = next(t for t in tariffs if float(t) == .03)
    ax.axvline(float(highlight), color=OCHRE, lw=1.05, ls=":", zorder=1)
    for arm, name, col, marker, ls, x, y in styles:
        hollow = arm != adaptive
        key(page, x, y, name, col, marker, ls, hollow)
        series = [results[t][arm]["G"] for t in tariffs]
        ax.plot(costs, series, color=col, marker=marker, ls=ls, lw=1.65 if not hollow else 1.1,
                ms=4.4, mew=.95, mfc=WHITE if hollow else col)
    ax.set(xlim=(.003, .062), ylim=(-1.16, -.675), yticks=[-1.1, -.9, -.7])
    ax.set_xticks(costs, labels=[f"{t:.3f}" for t in costs])
    ax.text(.04, .12, r"Mean $J_{\mathrm{net}}$", transform=ax.transAxes, fontsize=11, color=NAVY)
    paths = " → ".join(str(results[t][adaptive]["distinct_sensor_paths"]) for t in tariffs)
    label(page, 265, 159, "Sensor tariff", 7.7, INK, True)
    label(page, 477, 159, f"Distinct paths   {paths}", 7.6, SAGE, True, "right")
    rule(page, 265, 477, 166)
    label(page, 265, 174, "Adaptive Guard   ·   Hegel 2D = Flat Inc.", 7.8, SAGE, True)
    pair = experiment["paired"]["confirm"][highlight]["Fixed_1_Sensor"]
    delta, (lo, hi) = pair["mean_difference"], pair["ci95"]
    if not lo <= 0 <= hi:
        raise ValueError("Revisit the interval annotation")
    label(page, 265, 187,
          f"{float(highlight):.3f} vs. Fixed 1-Sensor   {delta:+.4f}  (95% CI includes 0)", 7.6)
    print("Sensor tariffs", costs, "paths", paths, "paired difference", pair)


def figure13():
    fig, page = canvas(2.75 * 72)
    metrics, lineages, probes, experiment = load_guard()
    guard_bars(fig, page, metrics, lineages, probes)
    sensor_payoffs(fig, page, experiment)
    publish(fig, "fig13_real_science_guard_and_fd003")


def figure14(precision):
    fig, page = canvas(2.65 * 72)
    header(page, 3, 234, "a", "Equal-budget calibration precision")
    header(page, 246, 477, "b", "Robustness to misspecification", SAGE)
    cells = precision["levels"]
    ratios = np.array(sorted(cells, key=float), dtype=float)
    mse = [cells[k]["mse"] for k in sorted(cells, key=float)]
    empirical = np.array([m["crossed"] / m["local"] for m in mse])
    critical = 1 / math.sqrt(3)
    if not math.isclose(precision["threshold"], critical) or precision["source_span"] != 1:
        raise ValueError("The unit-source calibration design has changed")
    np.testing.assert_allclose(3 * ratios**2,
                               [cells[k]["gls_variance_ratio"] for k in sorted(cells, key=float)])
    print("Span ratios", ratios, "crossed/local MSE", empirical)
    left = plot_area(fig, 26, 46, 228, 151, None)
    right = plot_area(fig, 269, 46, 471, 151, None)
    lower, upper = .20, 1.05
    for ax in (left, right):
        ax.set_xlim(lower, upper)
        ax.set_xticks([lower, .4, critical, .8, 1.0],
                      labels=["0.2", "0.4", f"{critical:.3f}", "0.8", "1.0"])
        ax.axvline(critical, color=NAVY, lw=1, dashes=(3, 2))
        ax.set_xlabel(r"Target-to-source span ratio  $r=s_T/s_X$", fontsize=11, labelpad=5)
    label(page, 4, 31, "Theorem 1", 7.8, NAVY, True)
    page.plot([59, 73], [31, 31], lw=1.65, color=NAVY)
    label(page, 77, 31, "Variance", 7.8)
    label(page, 115, 30, r"$3r^2$", 11)
    page.plot(148, 31, marker="o", ms=5, color=PLUM)
    label(page, 156, 31, "Empirical MSE", 7.8)
    left.axvspan(lower, critical, color=SAGE_BG, lw=0)
    left.axvspan(critical, upper, color=TERRA_BG, lw=0)
    left.axhline(1, color=SLATE, lw=.9, ls=":")
    r = np.linspace(lower, upper, 501)
    left.plot(r, 3 * r**2, color=NAVY, lw=1.65)
    left.scatter(ratios, empirical, s=29, color=PLUM, edgecolors=WHITE, linewidths=.75, zorder=4)
    left.set(ylim=(0, 3.6), yticks=np.arange(4))
    left.set_ylabel("Crossed / local ratio", labelpad=3)
    left.text(.38, 3.08, "Crossed preferred", color=SAGE, weight="bold", ha="center", fontsize=7.6)
    left.text(.75, 3.08, "Local preferred", color=TERRA, weight="bold", ha="center", fontsize=7.6)
    left.text(.38, 2.53, r"$r < 1/\sqrt{3}$", ha="center", color=SAGE, fontsize=11)
    left.text(.75, 2.53, r"$r > 1/\sqrt{3}$", ha="center", color=TERRA, fontsize=11)

    # Only the positive branch is a tie. Above the critical span even zero bias loses.
    label(page, 246, 30, r"$s_X=1$", 11)
    label(page, 300, 30, r"$|b_X|/\sigma=\sqrt{\max(0,\,r^{-2}-3)}$", 11, NAVY)
    right.set(ylim=(0, 5), yticks=np.arange(6))
    right.set_ylabel(r"Relative bias  $|b_X|/\sigma$", fontsize=11, labelpad=1)
    right.set_facecolor(TERRA_BG)
    r = np.linspace(lower, critical, 801)
    boundary = np.sqrt(np.maximum(0, r**-2 - 3))
    right.fill_between(r, 0, boundary, color=SAGE_BG, lw=0)
    right.plot(r, boundary, color=NAVY, lw=1.65)
    right.plot(critical, 0, marker="o", color=NAVY, ms=4.5, clip_on=False)
    right.text(.32, 1.05, "Crossed\npreferred", ha="center", va="center",
               color=SAGE, weight="bold", fontsize=7.8)
    right.text(.81, 3.1, "Local preferred", ha="center", color=TERRA, weight="bold", fontsize=8)
    right.text(.81, 2.51, "at every bias", ha="center", color=INK, fontsize=7.8)
    right.text(.444, 3.8, "Bias removes\nthe advantage", ha="center", va="center",
               color=TERRA, fontsize=7.6)
    right.annotate("", (.445, 2.05), (.445, 3.25),
                   arrowprops=dict(arrowstyle="-|>", color=TERRA, lw=.9))
    publish(fig, "fig14_theorem_b_calibration_boundary")


def markdown_table(text, heading):
    """Read the first pipe-delimited table following an exact header."""
    block = text.split(heading, 1)[1].lstrip().split("\n\n", 1)[0]
    rows = [[v.strip() for v in line.strip("|").split("|")] for line in block.splitlines()]
    if len(rows) < 3 or rows[0][0] != "Arm" or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError(f"Malformed evidence table after {heading}")
    return {row[0]: dict(zip(rows[0], row)) for row in rows[2:]}


def dependency_stream(seed, size):
    """Regenerate one shared task set, observation tape and held-out query schedule."""
    tasks = sweep._dependency_tasks(seed, size)
    _, ids, tape = sweep._dependency_observations((seed, size))
    rng = Random(sweep.digest("dependency/queries", seed, size))
    x = dict.fromkeys(ids, 0.)
    rounds = []
    for obs, _, delta, version in tape:
        d = obs.instrument_id
        x[d] += delta
        queries = tuple((k, tasks[k].gap(x)) for k in rng.sample(tuple(tasks), size // 2))
        rounds.append((d, delta, version, queries))
    adjacent = {d: [k for k, item in tasks.items() if d in item.weights] for d in ids}
    return tasks, ids, adjacent, rounds


def fifo_payoff(stream, budget, signed):
    """Post-hoc flat controls. Check adjacent rows, then rebuild in arrival order."""
    tasks, initial, adjacent, rounds = stream
    ids = initial.copy()
    x = dict.fromkeys(ids, 0.)

    def rebuild(k):
        action, versions = tasks[k].reconstruct(x, ids, margin=False)
        return action, abs(tasks[k].gap(x)), versions

    rows = {k: rebuild(k) for k in tasks}
    pending = {}  # First insertion fixes queue position even after another update.
    limit = math.inf if budget is None else budget
    utility, rebuilds = 0., 0
    for d, delta, version, queries in rounds:
        old = x[d]
        x[d] += delta
        ids[d] = version
        ops = 0
        for k in adjacent[d]:
            if k in pending:
                continue
            if ops < limit:
                ops += 1
                action, margin, versions = rows[k]
                q, w = tasks[k].curvature, tasks[k].weights[d]
                if signed:
                    # Exact one-coordinate change for the benchmark quadratic.
                    margin += (1 if action == "+" else -1) * delta * (w + q * (x[d] + old))
                else:
                    margin -= (abs(w) + q) * abs(delta) + q * delta**2
                if margin > 2 * sweep.DEP_TOLERANCE:
                    versions[d] = version
                    rows[k] = action, margin, versions
                    continue
            pending[k] = None
        while pending and ops + sweep.RECERT_OPS <= limit:
            k = next(iter(pending))
            rows[k] = rebuild(k)
            del pending[k]
            rebuilds += 1
            ops += sweep.RECERT_OPS
        # The scorer alone inspects the query after policy maintenance is complete.
        for k, gap in queries:
            if k not in pending:
                action, _, versions = rows[k]
                if (action == "+") != (gap >= 0) or any(ids[d] != v for d, v in versions.items()):
                    raise ValueError("Invalid FIFO deployment")
                utility += gap / 2 if action == "+" else -gap / 2
    return utility - sweep.RECERT_PRICE * rebuilds


def frontier_data(archive):
    if (tuple(archive["arms"]) != sweep.DEP_ARMS or archive["T"] != sweep.DEP_T
            or archive["recert_ops"] != sweep.RECERT_OPS
            or archive["recert_price"] != sweep.RECERT_PRICE):
        raise ValueError("Sweep harness and archived design disagree")
    coarse, no_renewal, hegel = sweep.DEP_ARMS[2], *sweep.DEP_ARMS[-2:]
    n = archive["streams_per_level"]
    rounds = n * archive["T"]
    curves = {}
    for size in sweep.DEP_LEVELS:
        levels = archive["levels"][str(size)]
        cells = [levels["inf" if b is None else str(b)]["arms"] for b in sweep.DEP_BUDGETS]
        archived = [[c[a]["G"] / rounds for c in cells] for a in (coarse, no_renewal, hegel)]
        streams = [dependency_stream(seed, size) for seed in range(n)]
        replayed = [[sum(fifo_payoff(s, b, signed) for s in streams) / rounds
                     for b in sweep.DEP_BUDGETS] for signed in (False, True)]
        curves[size] = np.array(archived + replayed)

    report = (EVIDENCE / "m13_m2a_zero_llm_sweeps" / f"{sweep.STEM}_report.md").read_text(
        encoding="utf-8")
    table = markdown_table(report, "Totals below count every budget replay. The JSON separates each grid cell.")
    cells = [c["arms"] for group in archive["levels"].values() for c in group.values()]
    totals = {}
    for arm in (coarse, hegel):
        row = table[arm]
        ops = sum(c[arm]["verification_ops"] for c in cells)
        builds = sum(c[arm]["full_recertifications"] for c in cells)
        if (ops, builds) != (int(row["Ops"]), int(row["Rebuilds"])):
            raise ValueError("Timing report does not match archived sweep")
        totals[arm] = (ops, builds, float(row["CPU s"]))
    errors = sum(c[hegel]["stale_action_flips"] for c in cells)
    print("Totals (ops, rebuilds, CPU seconds)", totals[coarse], totals[hegel],
          "post-hoc net totals", np.sum(list(curves.values()), axis=(0, 2))[-2:] * rounds)
    return curves, len(cells), errors, totals[coarse], totals[hegel]


def figure15(archive):
    curves, n_cells, errors, coarse, renewal = frontier_data(archive)
    fig, page = canvas(3.15 * 72)
    budgets = sweep.DEP_BUDGETS
    x = np.arange(len(budgets))
    styles = [
        ("Coarse Flat", STEEL, "s", "-", 1.25, 3.8, True),
        ("No-Renewal Graph", SLATE, "^", "--", 1.25, 4, True),
        ("Hegel 2D (Margin Renewal)", SAGE, "o", "-", 2.2, 4.3, False),
        ("Flat FIFO (Unsigned Margin)", PLUM, "o", ":", 1.25, 6.2, True),
        ("Flat FIFO (Signed Quadratic)", TERRA, "D", "--", 1.15, 3, False),
    ]
    for i, (name, col, marker, ls, _, _, hollow) in enumerate(styles):
        key(page, (12, 107, 220, 107, 254)[i], 26 if i < 3 else 39,
            name, col, marker, ls, hollow)
    label(page, 12, 39, "Post-hoc controls", 7.6, MUTED, True)
    for i, (size, data) in enumerate(curves.items()):
        offset = i * 161
        header(page, offset+3, offset+155, "abc"[i], f"M = {size} decisions", (NAVY, STEEL, SAGE)[i])
        ax = plot_area(fig, offset + 24, 50, offset + 151, 126)
        step = math.ceil(data.max() / 3)
        ax.set(xlim=(-.23, x[-1]+.23), ylim=(0, 3.34*step), yticks=np.arange(4)*step)
        ax.set_xticks(x, labels=["∞" if b is None else str(b) for b in budgets])
        if i == 0:
            ax.set_ylabel(r"$J_{\mathrm{net}}$ per round", fontsize=11, labelpad=1)
        # At near-coincidences use open rings and alternate signed markers
        # so the curves remain visible at the original data coordinates.
        for j, (_, col, marker, ls, width, ms, hollow) in enumerate(styles):
            ax.plot(x, data[j], color=col, ls=ls, lw=width, marker=marker,
                    ms=ms, mfc="none" if hollow else col, mew=.9,
                    markevery=(1, 2) if j == 4 else None)
    label(page, 240, 150, r"Verification budget $b$ per round (operations)", 8.2, INK,
          align="center")
    # The sweep's intermediate caps exclude the lowest, highest and unbounded settings.
    mid = np.concatenate([data[:, 1:-2] for data in curves.values()], axis=1)
    comparisons = np.array([mid[2]-mid[0], mid[3]-mid[2], mid[4]-mid[2]])
    wins = (comparisons > 1e-10).sum(axis=1)
    ties = (abs(comparisons[1]) <= 1e-10).sum()
    count = mid.shape[1]
    note = (f"At b = {budgets[1]}–{budgets[-3]}, Hegel 2D beats Coarse Flat in {wins[0]}/{count} cells. "
            f"FIFO beats Hegel 2D in {wins[1]}/{count} (unsigned, {ties} tie) and {wins[2]}/{count} (signed).")
    print(note)
    label(page, 240, 162, note, 7.6, MUTED, align="center")
    rule(page, 3, 477, 170, NAVY, .8)
    label(page, 4, 180, f"Hegel 2D vs. Coarse Flat  ·  all {n_cells} cells", 8.3, NAVY, True)
    # Infer the scalar check charge from archived operation accounting.
    rebuild_cost = archive["recert_ops"]
    checks = sum(c["arms"][archive["arms"][-1]]["scalar_margin_checks"]
                 for grid in archive["levels"].values() for c in grid.values())
    check_cost = (renewal[0] - renewal[1] * rebuild_cost) / checks
    label(page, 270, 179,
          rf"$\eta_{{\mathrm{{ren}}}}>c_{{\mathrm{{chk}}}}/c_{{\mathrm{{reb}}}}={check_cost/rebuild_cost:.2f}$",
          11, NAVY, align="center")
    label(page, 476, 180, f"{errors} certified sign errors", 8, SAGE, True, "right")
    changes = [f"−{1-renewal[0]/coarse[0]:.1%}", f"−{coarse[1]-renewal[1]:,}",
               f"{renewal[2]/coarse[2]:.2f}×"]
    for j, name in enumerate(("Charged operations", "Total rebuilds", "Measured Python CPU time")):
        left = 3 + 160*j
        col, bg = (TERRA, TERRA_BG) if j == 2 else (SAGE, SAGE_BG)
        box(page, left, 188, 154, 36, bg)
        label(page, left+6, 197, name, 7.65, INK, True)
        label(page, left+6, 213, changes[j], 10.5, col, True)
        value = (f"{coarse[j]:,} → {renewal[j]:,}" if j < 2
                 else f"{coarse[j]:.4f} → {renewal[j]:.4f} s")
        label(page, left+148, 213, value, 7.7, INK, align="right")
    publish(fig, "fig15_theorem_c_renewal_frontier")


CLOSURE = "m13_m2d_closure_erratum"
MECHANISMS = {
    "F_00_inc": "Passive",
    "M0": "Unmonitored",
    "M3": "Full-Reset",
    "F_01_inc_local": "Local Flat",
    "F_01_inc_laplacian": "Crossed Flat",
    "F_01_inc_margin": "Margin Flat",
    "F_01_inc_margin_scope_veto": "Scope-Veto Flat",
    "G_11": "Hegel 2D",
}
MODELS = {"gpt-6.2-sol": ("GPT-6.2-Sol", PLUM), "gpt-6.2-astra": ("GPT-6.2-Astra", SAGE)}


def qualification():
    bundle = read_json(f"{CLOSURE}/m2d_final_audit_bundle_redacted.json")
    replay = bundle["sealed_track_a_replay"]
    report = (EVIDENCE / CLOSURE / "m2d_sealed_track_a_replay_report.md").read_text(encoding="utf-8")
    for name in ("receipts", "summary"):
        if replay[f"predecessor_track_a_{name}_sha256"] not in report:
            raise ValueError("Replay provenance mismatch")
    budget, = {r["budget"] for r in replay["forced_acceptance"] if r["budget"] is not None}
    n = len(bundle["track_a_manifest"]["assignment"])
    # The portable JSON records scheduler matches and pre-correction payoffs.
    # Only the report contains the full corrected table, including both Ridge prices.
    costs = [r["delta_C"] for r in replay["forced_acceptance"]]
    pair_price = float(np.median(costs))
    np.testing.assert_allclose(costs, pair_price)
    ladder, prices = {}, {}
    for model, (name, _) in MODELS.items():
        section = report.split(f"## {model}\n", 1)[1].split("\n## ", 1)[0]
        rows = markdown_table(section, f"### {budget} operations per round")
        totals = {k: float(r["G"]) for k, r in rows.items()}
        for k, row in rows.items():
            if not math.isclose(float(row["U"]) - float(row["C"]), totals[k], abs_tol=.0011):
                raise ValueError("Payoff does not reconcile")
        scheduler = replay["scheduler_comparisons"][model]
        adjusted = scheduler["original_support_G"] - scheduler["support_extra_pairs"] * pair_price
        if (not math.isclose(adjusted, totals["G_11"], abs_tol=.0005)
                or scheduler["matches_current_only"] != n or scheduler["matches_flat_evsi"] != n
                or totals["G_11"] != totals["G_11_current_only"]
                or totals["G_11"] != totals["F_01_inc_evsi"]
                or totals["H_10"] != totals["F_00_inc"]):
            raise ValueError("Scheduler checks disagree with the reported arm totals")
        calls = sum(r["model"] == model and r["track"] == "A" for r in bundle["physical_receipts_449"])
        zero = totals["PublicRidge_G11 (N_LLM=0)"]
        matched = totals[f"PublicRidge_G11 (N_LLM={calls // n})"]
        tariff = (zero - matched) / calls
        ladder[model] = [totals[k] for k in MECHANISMS] + [matched, zero]
        prices[model] = adjusted - matched, calls, tariff
        print(name, "arm totals", ladder[model], "tariff intercept, calls, price", prices[model])
    if sum(info[1] for info in prices.values()) != replay["first_pass_valid"]:
        raise ValueError("Proposal counts disagree")
    # Clean worlds have their own primary fork. Ignore the unlimited shadow replays.
    primary = {a["index"]: "clean" if a["fault"] == "clean" else "unannounced"
               for a in bundle["track_b_successor_manifest"]["assignment"]}
    revisions = []
    for row in bundle["track_b_ledger_480"]:
        if (row["budget"] == budget and row["fork"] == primary[row["root"]]
                and row["revision_installed"]):
            if not row["post_revision_valid"] or row["revision_installed"] != 1:
                raise ValueError("Expected one scored revision per installation")
            gain = row["post_revision_U"] - row["post_revision_incumbent_U"]
            revisions.append((gain, row["revision_action"]))
    return ladder, n, budget, prices, sorted(revisions, reverse=True)


def mechanisms(fig, page, ladder, n, budget):
    header(page, 3, 235, "a", "Shared-proposal mechanism ladder")
    label(page, 3, 29, f"{n} worlds  ·  {budget} operations per round", 7.8, MUTED)
    label(page, 233, 29, r"$J_{\mathrm{net}} = U-K$", 11.5, NAVY, align="right")
    for j, (name, col) in enumerate(MODELS.values()):
        key(page, 5 + 83*j, 43, name, col, "o" if j else "s", hollow=not j)
    key(page, 176, 43, "Both", NAVY, "D")
    names = list(MECHANISMS.values()) + ["Ridge (matched)", "Ridge (zero tariff)"]
    ax = plot_area(fig, 79, 52, 235, 177, "x")
    ax.set(xlim=(459, 538), ylim=(len(names)-.5, -.5), yticks=[], xticks=[470, 490, 510, 530])
    ax.spines["left"].set_visible(False)
    for i, (arm, (sol, astra)) in enumerate(zip(names, zip(*ladder.values()))):
        best = arm == "Hegel 2D"
        label(page, 3, 58.25+12.5*i, arm, 7.7, SAGE if best else INK, best)
        if best:
            ax.axhspan(i-.46, i+.46, lw=0, color=SAGE_BG)
        if i == len(MECHANISMS):
            ax.axhline(i-.5, color=BORDER, lw=.8)
        if sol == astra:
            ax.plot(sol, i, marker="D", color=NAVY, ms=4.5)
            ax.annotate(f"{sol:.2f}", (sol, i), xytext=(-5, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=7.6, color=NAVY)
        else:
            ax.plot([sol, astra], [i, i], color=BORDER, lw=1.6)
            for v, col, dx, ha, marker in ((sol, PLUM, -5, "right", "s"), (astra, SAGE, 5, "left", "o")):
                ax.plot(v, i, marker=marker, color=col, mfc=WHITE if dx < 0 else col, ms=4.5)
                ax.annotate(f"{v:.2f}", (v, i), xytext=(dx, 0), textcoords="offset points",
                            ha=ha, va="center", fontsize=7.6, color=col, fontweight="bold" if best else "normal")
    label(page, 119, 202, "Hegel 2D = Matched Flat-EVSI = Current-Query-Only",
          7.6, NAVY, True, "center")


def tariff_boundary(fig, page, prices):
    header(page, 246, 477, "b", "Fixed-trajectory tariff break-even", SAGE)
    label(page, 246, 28, r"$\Delta J_{\mathrm{net}}$", 11, NAVY)
    label(page, 274, 28, "vs. zero-tariff Public-Data Ridge", 7.7, MUTED)
    evaluated, = {round(item[2], 10) for item in prices.values()}
    label(page, 477, 28, f"Evaluated at {evaluated:.2f}", 7.6, TERRA, True, "right")
    ax = plot_area(fig, 267, 40, 387, 86, None)
    tariff = np.linspace(0, .25, 101)
    ax.set(xlim=(0, tariff[-1]), ylim=(-23, 12), yticks=[-20, -10, 0, 10])
    ax.set_xticks(np.linspace(0, tariff[-1], 6))
    ax.axhline(0, color=SLATE, lw=.9)
    ax.axvline(evaluated, color=TERRA, ls=":", lw=1.25)
    label(page, 402, 95, "Proposal tariff", 7.6, MUTED, fontstretch="condensed")
    label(page, 454, 94, r"$\lambda_{\mathrm{LLM}}$", 11, NAVY)
    for model, (intercept, calls, _) in prices.items():
        name, col = MODELS[model]
        ax.plot(tariff, intercept - calls*tariff, color=col, lw=1.55)
        ax.plot(evaluated, intercept-calls*evaluated, marker="o", color=col, ms=4)
        y = 44 if intercept > 0 else 70
        label(page, 396, y, name.rsplit("-", 1)[1], 7.6, col, True)
        label(page, 396, y+12, rf"$ {intercept:.4f}{{-}}{calls}\lambda_{{\mathrm{{LLM}}}}$", 11, col)
        if intercept > 0:
            critical = intercept/calls
            ax.plot(critical, 0, "o", ms=5.3, mfc=WHITE, mec=col, mew=1.35)
            ax.text(critical, 9.6, rf"$\lambda_{{\mathrm{{LLM}}}}^* \approx {critical:.3f}$",
                    va="center", ha="center", fontsize=11, color=col)
            print("Astra break-even tariff", critical)


def revision_gains(fig, page, revisions):
    header(page, 246, 477, "c", "Independent live revisions", PLUM, top=107)
    label(page, 477, 113, f"{len(revisions)} inst. · 0/{len(revisions)} rev.", 7.7, MUTED, align="right")
    label(page, 246, 134, "Suffix utility gain", 7.7, INK, True)
    key(page, 330, 134, "Polarity Inversion", PLUM)
    key(page, 411, 134, "Contract Refit", SAGE)
    ax = plot_area(fig, 267, 144, 476, 189)
    colors = {"INVERT_MAP": PLUM, "REFIT": SAGE}
    gains = np.array([g for g, _ in revisions])
    ax.set(xlim=(-.7, len(gains)-.3), ylim=(-.06, 1.55), xticks=[], yticks=[0, .5, 1., 1.5])
    ax.spines["bottom"].set_visible(False)
    ax.axhline(0, color=SLATE, lw=.8)
    for j, (gain, kind) in enumerate(revisions):
        if gain:
            ax.bar(j, gain, color=colors[kind], width=.7)
        else:
            ax.plot(j, 0, "o", ms=4, mfc=WHITE, mec=colors[kind], mew=1.25, clip_on=False)
    positive, ties, negative = (int(cond.sum()) for cond in (gains > 0, gains == 0, gains < 0))
    label(page, 246, 202, f"{positive} positive  ·  {ties} tied  ·  {negative} negative", 7.8, INK)
    label(page, 477, 202, f"Total  {gains.sum():+.2f}", 8.3, SAGE, True, "right")
    print("Suffix gains", gains, "total", gains.sum())


def figure16():
    ladder, n, budget, prices, revisions = qualification()
    fig, page = canvas(2.95 * 72)
    mechanisms(fig, page, ladder, n, budget)
    tariff_boundary(fig, page, prices)
    revision_gains(fig, page, revisions)
    publish(fig, "fig16_live_qualification_and_boundaries")


def main():
    study = read_json(f"m13_m2a_zero_llm_sweeps/{sweep.STEM}_summary.json")
    figure13()
    figure14(study["precision"])
    figure15(study["dependency_frontier"])
    figure16()


if __name__ == "__main__":
    main()
