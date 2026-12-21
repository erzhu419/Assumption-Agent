"""Controlled interactions and the physical intervals passing Joint Robust."""
import json
from pathlib import Path

import numpy as np

from style import AMBER, CORAL, INK, NAVY, SLATE, TEAL, panel, save, setup

setup()
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle


DATA = Path(__file__).resolve().parent.parent / "data" / "layer1"
ARMS = {
    "Frozen Base": ("Frozen Base", SLATE),
    "M_01": (r"$M_{01}$  Horiz. only", AMBER),
    "Strong Flat": ("StrongFlat", TEAL),
    "M_10": (r"$M_{10}$  Disc. + Shield", CORAL),
    "M_00": (r"$M_{00}$  Shield", SLATE),
    "M_11": (r"$M_{11}$  HegelDrive-2D", NAVY),
}
CHARTS = {
    "occluded_crossing": "Crossing",
    "occluded_intersection": "Intersection",
    "coupled_lead_rear": "Rear gap",
    "lateral_cut_in": "Cut-in gap",
}


def read(filename):
    return json.loads((DATA / filename).read_text(encoding="utf-8"))


def load_regime(regime, seeds, records):
    """Check the published volumes against bin widths and the seed records."""
    grids = []
    for seed, run in zip(seeds, records):
        grid = read(f"run_{seed}/phase_diagram_{regime}.json")
        if (grid["seed"], grid["regime"]) != (seed, regime):
            raise ValueError("Phase diagram metadata mismatch")
        charts = grid["charts"]
        for key in CHARTS:
            chart = charts[key]
            widths = np.diff(chart["edges"])
            if grids:
                np.testing.assert_allclose(chart["edges"], grids[0][key]["edges"])
            joint = chart["facets"]["Joint Robust"]
            for arm in joint.values():
                volume = np.average(arm["safe"], weights=widths)
                np.testing.assert_allclose(volume, arm["SafeVol_physical"])
            check = run["phase_diagrams"]["joint_robust"][key]
            np.testing.assert_allclose(joint["M_11"]["SafeVol_physical"], check["SafeVol_physical"])
            if regime == "A1":
                # One shared column is justified only if even the cell masks coincide.
                np.testing.assert_array_equal(joint["M_00"]["safe"], joint["M_10"]["safe"])
        grids.append(charts)
    return grids


def scores(ax, runs, summary):
    positions = np.arange(len(ARMS))
    colors = [color for _, color in ARMS.values()]
    handles = []
    for regime, shift, filled in [("A1", -.18, True), ("A2", .18, False)]:
        samples = np.array([[r["E4"]["arms"][arm]["J"] for arm in ARMS] for r in runs[regime]])
        means, sd = samples.mean(axis=0), samples.std(axis=0, ddof=1)
        values = dict(zip(ARMS, samples.T))
        interaction = (values["M_11"] - values["M_10"]) - (values["M_01"] - values["M_00"])
        np.testing.assert_allclose(interaction, [r["E3"]["I_VH"] for r in runs[regime]])
        reported = summary[regime]["I_VH"]["mean"]
        np.testing.assert_allclose(interaction.mean(), reported, atol=5e-6)
        ax.barh(positions + shift, means, .285, xerr=sd, color=colors if filled else "white",
                edgecolor=colors, linewidth=.65, hatch=None if filled else "////",
                error_kw={"capsize": 1.8, "capthick": .7, "elinewidth": .8, "ecolor": INK})
        handles.append(Patch(facecolor=SLATE if filled else "white", edgecolor=SLATE,
                             hatch=None if filled else "////",
                             label=rf"{regime}   $I_{{VH}} = {reported:+.3f}$"))

    ax.set_yticks(positions, [name for name, _ in ARMS.values()])
    ax.set_ylim(len(ARMS) - .5, -.5)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set_xlim(0, 1)
    ax.set_xlabel(r"Score $J$   (mean ± SD)")
    ax.grid(axis="x")
    ax.legend(handles=handles, ncol=2, loc="lower right", bbox_to_anchor=(1, 1.015),
              handlelength=1.5, handletextpad=.55, columnspacing=1.9, borderaxespad=0)
    # Bracket the four factorial arms (M_01, M_10, M_00, M_11) cleanly on the right margin.
    rows = [i for i, arm in enumerate(ARMS) if arm.startswith("M_")]
    bx = .948
    ax.vlines(bx, min(rows), max(rows), linewidth=.85, color=SLATE)
    ax.hlines(rows, bx - .026, bx, linewidth=.85, color=SLATE)
    ax.text(bx + .018, 0.5 * (min(rows) + max(rows)), r"$I_{VH}$",
            ha="left", va="center", color=NAVY, fontsize=8.5, weight="bold")
    ax.set_xlim(0, 1.06)


def draw_band(ax, x, y, width, edges, rates, color):
    """Coalesce neighboring bins into true vector runs to avoid hairline seams."""
    loc = x + width * ((edges - edges[0]) / np.ptp(edges) - .5)
    ax.add_patch(Rectangle((loc[0], y), width, .285, facecolor="#E5EAF0", lw=0))
    breaks = np.r_[0, np.flatnonzero(np.diff(rates)) + 1, len(rates)]
    for i, j in zip(breaks, breaks[1:]):
        if rates[i]:
            ax.add_patch(Rectangle((loc[i], y), loc[j] - loc[i], .285, facecolor=color,
                                   alpha=rates[i], lw=0))


def phase_space(ax, charts, runs):
    ax.axis("off")
    ax.set(xlim=(0, 4), ylim=(-1.1, 4.6))
    columns = [(1.43, "M_01", r"$M_{01}$", AMBER),
               (2.44, "M_00", r"$M_{00}=M_{10}$", SLATE),
               (3.45, "M_11", r"$M_{11}$", NAVY)]
    ax.text(0, 4.27, "A1 interval", va="center", weight="bold", fontsize=8)
    for x, _, name, color in columns:
        ax.text(x, 4.27, name, ha="center", va="center", color=color, fontsize=9.5)
    for i, (key, label) in enumerate(CHARTS.items()):
        y = 3 - i
        chart = charts[0][key]
        edges = np.array(chart["edges"])
        unit = chart["axis"].split("(")[-1].rstrip(")")
        interval = f"{edges[0]:g} to {edges[-1]:g} {unit}".replace("-", "−")
        ax.text(0, y + .66, label, va="center", fontsize=8.5)
        ax.text(0, y + .25, interval, va="center", fontsize=8, color=SLATE)
        for x, arm, _, color in columns:
            rows = [c[key]["facets"]["Joint Robust"][arm] for c in charts]
            rates = np.mean([r["safe"] for r in rows], axis=0)
            volume = np.mean([r["SafeVol_physical"] for r in rows])
            ax.text(x, y + .66, f"{volume:.1%}", va="center", ha="center", fontsize=8.5)
            draw_band(ax, x, y + .11, .88, edges, rates, color)
    nominal = sum(all(c["nominal_passed"] for c in r["non_degradation"]["M_11"]["L2"].values())
                  for r in runs)
    ax.text(0, -.37, "Darker bins indicate more seeds passing Joint Robust.", fontsize=8)
    ax.text(0, -.91, rf"$M_{{11}}$ passed nominal checks in {nominal}/{len(runs)} seeds.",
            fontsize=8.5, color=NAVY)


def main():
    summary = read("multiseed_summary.json")
    seeds = summary["seeds"]
    records = [read(f"seed_{s}.json") for s in seeds]
    if [record["seed"] for record in records] != seeds:
        raise ValueError("Mismatched seed metadata")
    runs = {key: [r["regimes"][key] for r in records] for key in ("A1", "A2")}
    grids = {key: load_regime(key, seeds, rows) for key, rows in runs.items()}
    fig = plt.figure(figsize=(7, 2.6))
    heading = fig.add_axes([.012, .04, .49, .85])
    heading.axis("off")
    panel(heading, "a", f"Controlled 2×2 synergy across {len(seeds)} seeds")
    scores(fig.add_axes([.197, .19, .301, .594]), runs, summary["regimes"])
    right = fig.add_axes([.54, .04, .452, .85])
    panel(right, "b", "Safe volume by occlusion and gap")
    phase_space(right, grids["A1"], runs["A1"])
    save(fig, "fig2_layer1_synergy")


if __name__ == "__main__":
    main()
