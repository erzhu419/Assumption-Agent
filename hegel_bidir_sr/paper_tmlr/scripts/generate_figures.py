"""Rebuild the two-panel TMLR figures from the local experiment records."""

import json
import os
import sys
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from tempfile import TemporaryDirectory


REPO_ROOT = Path(__file__).resolve().parents[3]
OUTPUT = Path(__file__).resolve().parents[1] / "figures"
DATA = REPO_ROOT / "workflow/01_brainstorm"
TREES = DATA / "wave7_turn4_priorities/Y01_option_c_89route_archive_and_coupling_theorem"
ARCHIVE = DATA / "wave8_mirror_qmc_and_tmlr/Z03_option_c_tmlr_95route_repro_package"
CHECKS = DATA / "wave9_tmlr_and_math500/turn5_verifications"
MATH500 = REPO_ROOT / "workflow/01_brainstorm/wave9_tmlr_and_math500/math500_6arm_merged/math500_6arm_aggregate.json"

# Okabe–Ito colors for data, neutral grays for axes and reference lines.
BLUE, VERMILION, GREEN, PURPLE = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
ORANGE, INK, GRAY = "#E69F00", "#20262D", "#56616B"
UNMASKED = "OrientedArithmeticLattice"
MASKED = "DoneMaskedFloat64Lattice"
EXACT = "ExactDyadicArithmeticLattice"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def panels(*, width=9.5, height=3.6, top=0.89, widths=(1, 1)):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(width, height))
    left, right = fig.subplots(1, 2, width_ratios=widths)
    fig.subplots_adjust(left=0.084, right=0.985, bottom=0.21, top=top, wspace=0.27)
    for ax in (left, right):
        ax.grid(axis="y", linestyle="--", color="#CED5DA", linewidth=0.7)
        ax.tick_params(length=3, color=GRAY, pad=4)
    return fig, left, right


def save(fig, name):
    path = OUTPUT / name
    fig.savefig(path, bbox_inches="tight", pad_inches=0.06, metadata={"CreationDate": None})
    print(f"{path.name}  {path.stat().st_size:,} bytes")


def separation(ax, records):
    sharp = next(r for r in records if r["witness"] == "Sharp")
    reveal = next(r for r in records if r["witness"] == "Asymmetric reveal")
    ceiling = next(float(r["gap_pp"]) for r in records if r["witness"] == "Ceiling")
    ticks = sorted({r["depth"] for r in records if isinstance(r["depth"], int)})
    depths = range(min(ticks), max(ticks) + 1)

    def single_path(t):
        return 100 * (2 ** (1 - 1 / t) - 1) ** t

    ax.set_title("(a) Coupling separation")
    ax.set(xscale="log", xlabel=r"Depth $T$", ylabel="Pass@2 gap (pp)")
    ax.set_xticks(ticks, labels=ticks)
    ax.minorticks_off()
    ax.plot(depths, [single_path(t) for t in depths], color=BLUE, lw=2.2)
    ax.axhline(ceiling, color=GRAY, ls="--", lw=1.4)
    lower = int(float(sharp["gap_pp"])) - 1
    ax.set_ylim(lower, ceiling + 1.5)
    ax.set_yticks(range(lower, int(ceiling), 2))
    ax.annotate(f"Universal ceiling   {ceiling:.2f} pp", (0.5, ceiling),
                xycoords=("axes fraction", "data"), xytext=(0, 6),
                textcoords="offset points", ha="center", color=GRAY)
    ax.text(0.98, 0.665, r"Single-path bound $G_T$", transform=ax.transAxes,
            ha="right", color=BLUE)

    # Offset the labels, keeping both depth-three witnesses at their true depth.
    def mark(label, depth, gap, symbol, color, row):
        ax.plot(depth, gap, symbol, ms=8, color=color, mec="white", mew=0.8, zorder=4)
        ax.annotate(rf"{label} ($T$={depth})", (depth, gap), xytext=(0.19, row),
                    textcoords="axes fraction", va="center",
                    arrowprops=dict(arrowstyle="-", color=color, lw=1.1,
                                    relpos=(0, 0.5), shrinkB=4))
        ax.text(0.99, row, f"{gap:.2f}", transform=ax.transAxes, ha="right",
                va="center", weight="bold")

    t = reveal["depth"]
    mark("Asymmetric reveal", t, float(reveal["gap_pp"]), "^", VERMILION, 0.45)
    mark("Single path", t, single_path(t), "o", BLUE, 0.28)
    mark("Sharp", sharp["depth"], float(sharp["gap_pp"]), "D", GREEN, 0.12)


def tree_gaps(ax, by_depth):
    depths = sorted(map(int, by_depth))
    methods = [
        ("descending", "Descending", BLUE, "o"),
        ("local_grouped", "Local success", VERMILION, "s"),
        ("leaf_descending", "Leaf mass", PURPLE, "^"),
        ("global_grouped", "Global oracle", GREEN, "D"),
    ]
    example = by_depth[str(depths[0])]["methods"]["descending"]
    interval, = (key for key in example if key.startswith("mean_gap_ci"))
    level = interval.removeprefix("mean_gap_ci")
    ax.set_title("(b) Random trees vs. bicausal DP")
    ax.set(xlabel=r"Depth $T$", ylabel=f"Mean gap (pp, {level}% CI)")
    ax.axhline(0, color=GRAY, lw=1.2)
    handles = []
    for i, (key, label, color, marker) in enumerate(methods):
        rows = [by_depth[str(t)]["methods"][key] for t in depths]
        means = [100 * row["mean_gap"] for row in rows]
        lower = [m - 100 * r[interval][0] for m, r in zip(means, rows)]
        upper = [100 * r[interval][1] - m for m, r in zip(means, rows)]
        offset = (i - (len(methods) - 1) / 2) * 0.17
        points, _, _ = ax.errorbar([t + offset for t in depths], means, yerr=(lower, upper),
                                   fmt=marker, color=color, ms=5.2, elinewidth=1.5,
                                   capsize=4.2, capthick=1.3)
        points.set_label(label)
        handles.append(points)
    ax.set_xticks(depths)
    ax.margins(x=0.08, y=0.06)
    low, high = ax.get_ylim()
    ax.set_ylim(top=high + 0.15 * (high - low))
    ax.legend(handles=handles, loc="upper left", borderaxespad=0.15, labelspacing=0.25,
              markerscale=1.35, frameon=True, framealpha=1, edgecolor="none")


def lag_sweep(ax, sweep):
    from matplotlib.ticker import MultipleLocator

    lags = sorted(map(int, sweep))
    rows = [sweep[str(t)] for t in lags]
    if any(r[UNMASKED]["bit_match_rate"] != r[MASKED]["bit_match_rate"] for r in rows):
        raise ValueError("The two Float64 series no longer coincide")
    cutoff = next(t for t in lags if sweep[str(t)][UNMASKED]["deg_step"] is not None)
    step = sweep[str(cutoff)][UNMASKED]["deg_step"]
    ax.set_title("(a) Delayed-lane precision", pad=32)
    ax.set(xlabel=r"Lag $T_{\mathrm{lag}}$ (bits)", ylabel="Bit-match rate (%)")
    ax.axvline(cutoff, color=GRAY, ls="--", lw=1.3)
    ax.annotate(f"Cutoff at lag {cutoff}\n(step {step})", (cutoff, 0.57),
                xycoords=("data", "axes fraction"), xytext=(10, 0),
                textcoords="offset points", va="center", color=GRAY)
    rates = [100 * r[UNMASKED]["bit_match_rate"] for r in rows]
    ax.plot(lags, rates, "o-", color=VERMILION, ms=4, lw=2.2, label="Float64")
    ax.plot(lags, [100 * r[EXACT]["bit_match_rate"] for r in rows],
            "--", color=BLUE, lw=1.8, label="Exact rational")
    minimum = min(rates)
    ax.annotate(f"{minimum:.2f}%", (lags[rates.index(minimum)], minimum),
                xytext=(0, 10), textcoords="offset points", ha="center")
    ax.set_xticks(range(min(lags), max(lags) + 1, min(lags)))
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.margins(y=0.12)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, handlelength=2)


def paired_bars(ax, values, side, width, color, label):
    centers = [i + side * width / 2 for i in range(len(values))]
    bars = ax.bar(centers, values, width, color=color, label=label,
                  edgecolor="white", linewidth=0.7)
    # A colored baseline makes a measured zero distinguishable from missing data.
    for x, y in zip(centers, values):
        if y == 0:
            ax.hlines(y, x - width / 2, x + width / 2, color=color,
                      linewidth=2.5, zorder=4, clip_on=False)
    return bars


def premature_resets(ax, results):
    policies = results["done_lane"]
    k, = (int(key[1:]) for key in results["protocol"] if key[0] == "k" and key[1:].isdigit())
    ax.set_title(rf"(b) Early EOS in Float64 ($k={k}$)", pad=32)
    ax.set(xlabel="Active-lane distribution", ylabel="Seeds with early resets")
    for method, name, side, color in ((UNMASKED, "Unmasked", -1, VERMILION),
                                      (MASKED, "Done-masked", 1, BLUE)):
        runs = [policy[method]["runs"] for policy in policies.values()]
        counts = [sum(r["total_resets"] > 0 for r in group) for group in runs]
        bars = paired_bars(ax, counts, side, 0.32, color, name)
        ax.bar_label(bars, [f"{n}/{len(g)}" for n, g in zip(counts, runs)], padding=4)
    ax.set_xticks(range(len(policies)), labels=[p.capitalize() for p in policies])
    ax.margins(x=0.1, y=0.2)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)


def failure_boundaries(ax, manifest, probe):
    categories = [
        ("proof_of_subsumption", "Subsumption", BLUE),
        ("prior_art_overlap", "Prior art", ORANGE),
        ("budget_failure", "Budget", GREEN),
        ("empirical_tie", "Empirical tie", PURPLE),
    ]
    # The manifest's letter-keyed summary is alphabetical, not chronological.
    routes = manifest["routes"].values()
    batches = sorted({r["wave"] for r in routes})
    counts = Counter((r["wave"], r["bucket"]) for r in routes)
    totals = Counter(r["bucket"] for r in routes)
    n = probe["n_instances"]
    if not (n == manifest["n_routes"] == len(routes) and totals == manifest["bucket_counts"]):
        raise ValueError("Archive sizes or primary failure totals disagree")
    ax.set_title("(a) Primary failure boundary", pad=49)
    ax.set(xlabel="Batch", ylabel=rf"Archived routes ($n={n}$)")
    bottom = Counter()
    for key, name, color in categories:
        heights = [counts[b, key] for b in batches]
        ax.bar(batches, heights, width=0.72, bottom=[bottom[b] for b in batches],
               color=color, label=name, edgecolor="white", linewidth=0.6)
        bottom.update(dict(zip(batches, heights)))
    for b in batches:
        ax.annotate(str(bottom[b]), (b, bottom[b]), xytext=(0, 3),
                    textcoords="offset points", ha="center")
    ax.set_xticks(batches)
    ax.margins(x=0.03, y=0.16)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)


def solver_accuracy(ax, study):
    cells = study["cells"]
    streams, = {len(c["ids"]) for c in cells}
    repeats = {"no_repeat": "0", "high_repeat": "H"}
    labels = [f"{c['release'][0]}/{c['cost_regime'][0]}/{repeats[c['repeats']]}".upper()
              for c in cells]
    ax.set_title("(b) Solver accuracy by access and cost", pad=49)
    ax.set(xlabel=f"Access / cost / repeats ({streams} streams per cell)", ylabel="Accuracy (%)")
    for key, name, side, color in (("four_tuple", "Four-tuple", -1, BLUE),
                                   ("access_only", "Access-only", 1, VERMILION)):
        scores = [cell["metrics"][key] for cell in cells]
        overall = study["metrics"][key]
        if (sum(s["correct"] for s in scores) != overall["correct"]
                or len(cells) * streams != overall["n"]):
            raise ValueError(f"Inconsistent totals for {name}")
        label = f"{name}\n{overall['correct']}/{overall['n']} ({overall['accuracy']:.1%})"
        paired_bars(ax, [100 * s["accuracy"] for s in scores], side, 0.38, color, label)
    ax.set_xticks(range(len(cells)), labels=labels, fontsize=13)
    ax.set_xlim(-0.5, len(cells) - 0.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)


def math500_six_arm(results):
    labels = {
        "e": "IID", "c": "Desc-Arith", "m": "Mirror-Arith", "r": "RandPrefix-Arith",
        "s": "SharedPerm (T5X)", "j": "Jittered-Strata",
    }
    arms = results["overall"]["arms"]
    fig, left, right = panels(width=9.6, height=3.7, top=0.82)
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.23, wspace=0.20)
    for ax in (left, right):
        ax.set_xlim(-0.5, len(labels) - 0.5)
        ax.set_xticks(range(len(labels)), labels=labels.values(), fontsize=9.5,
                      rotation=32, rotation_mode="anchor", ha="right")

    left.set_title("(a) MATH-500 Levels 3–4 (six arms)", pad=26)
    left.set(ylabel="pass@k (%)", ylim=(58, 76.5), yticks=range(58, 77, 2))
    right.set_title("(b) Active-entropy resets and overhead", pad=26)
    right.set(ylabel="Reset rate (%)", ylim=(0, 61), yticks=range(0, 51, 10))
    # Center one label over the two baseline markers when both rates are zero.
    zero_pairs = {code for code in labels
                  if arms[code]["k2"]["reset_rate_pct"] == arms[code]["k4"]["reset_rate_pct"] == 0}
    pass_box = dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.88)
    reset_box = dict(facecolor="white", edgecolor="none", pad=0.3)
    baselines = {k: arms["e"][f"k{k}"]["passk_pct"] for k in (2, 4)}
    points_per_pct = left.bbox.height * 72 / fig.dpi / left.viewLim.height
    for k, side, color in ((2, -1, BLUE), (4, 1, VERMILION)):
        rows = [arms[code][f"k{k}"] for code in labels]
        passes = [row["passk_pct"] for row in rows]
        resets = [row["reset_rate_pct"] for row in rows]
        left.axhline(baselines[k], color=GRAY, ls="--", lw=1.2,
                     zorder=1, alpha=0.65, label="IID baselines" if k == 2 else None)
        bars = paired_bars(left, passes, side, 0.42, color, f"pass@{k}")
        annotations = left.bar_label(bars, fmt="%.1f", padding=3, fontsize=9,
                                     bbox=pass_box, zorder=5)
        for bar, annotation in zip(bars, annotations):
            bar.set_zorder(2)
            # Lift the label just above any IID line that would run through it.
            for baseline in sorted(baselines.values()):
                gap = (baseline - bar.get_height()) * points_per_pct
                padding = annotation.get_position()[1]
                if padding - 1 < gap < padding + annotation.get_fontsize() + 1:
                    annotation.set_y(gap + 1)
        bars = paired_bars(right, resets, side, 0.42, color, f"k = {k}")
        rates = ["" if code in zero_pairs else f"{v:.1f}" for code, v in zip(labels, resets)]
        right.bar_label(bars, rates, padding=2, fontsize=9, bbox=reset_box)

    left.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3)
    right.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2)
    tag = dict(boxstyle="round,pad=0.22", facecolor="#E1F3ED", edgecolor="none")
    right.text(1, 1.07, "Wall-clock overhead vs. IID", transform=right.transAxes,
               ha="right", va="center", bbox=tag)
    for i, code in enumerate(labels):
        if code in zero_pairs:
            rate = arms[code]["k2"]["reset_rate_pct"]
            right.annotate(f"{rate:.1f}%", (i, rate), xytext=(0, 4), textcoords="offset points",
                           ha="center", weight="bold", fontsize=9)
        overhead = Decimal(str(results["arm_runtime"][code]["overhead_vs_e_pct"]))
        rounded = overhead.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
        right.text(i, 0.94, f"{rounded:+.1f}%", transform=right.get_xaxis_transform(),
                   ha="center", va="center", fontsize=9.5, weight="bold", bbox=tag)
    return fig


def main():
    import matplotlib as mpl

    mpl.use("Agg")
    mpl.rcParams.update({
        "pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 13.5,
        "axes.titlesize": 14.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 10, "axes.axisbelow": True, "axes.edgecolor": GRAY,
        "axes.spines.top": False, "axes.spines.right": False,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "legend.frameon": False, "legend.handlelength": 1.1, "legend.handletextpad": 0.4,
        "legend.columnspacing": 1, "legend.labelspacing": 0.35, "legend.borderpad": 0.1,
    })
    check = read(CHECKS / "check_b_y02_and_3class/results.json")
    precision = read(CHECKS / "check_a_delayed_lane/results.json")

    fig, left, right = panels(widths=(1.045, 0.955))
    separation(left, check["turn5"]["separation"])
    tree_gaps(right, read(TREES / "probe_results.json")["coupling"]["by_depth"])
    save(fig, "fig2_coupling_separation.pdf")

    fig, left, right = panels(top=0.80)
    lag_sweep(left, precision["lag_sweep"])
    premature_resets(right, precision)
    save(fig, "fig3_delayed_lane_precision.pdf")

    fig, left, right = panels(height=4.2, top=0.75, widths=(0.79, 1.21))
    failure_boundaries(left, read(ARCHIVE / "archive_95_routes_manifest.json"),
                       read(ARCHIVE / "probe_results.json"))
    solver_accuracy(right, check["y02b"])
    fig.text(0.52, -0.02, "S/D = shared/delayed     C/E = cheap/expensive     0/H = no/high repeats",
             ha="center", color=GRAY)
    save(fig, "fig4_archive_and_y02b.pdf")

    with mpl.rc_context({"font.size": 10, "axes.titlesize": 12.5, "axes.labelsize": 11}):
        save(math500_six_arm(read(MATH500)), "fig5_math500_6arm.pdf")


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Keep Matplotlib's font cache local and ephemeral, including on a clean host.
    sys.dont_write_bytecode = True
    with TemporaryDirectory(dir=OUTPUT) as cache:
        os.environ.update(MPLCONFIGDIR=cache, XDG_CACHE_HOME=cache)
        main()
