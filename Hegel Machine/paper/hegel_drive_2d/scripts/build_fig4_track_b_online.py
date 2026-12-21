"""Track B trajectories and paired, protocol-matched deployment effects."""
from pathlib import Path
import json
import sys
sys.dont_write_bytecode = True

from style import AMBER, CORAL, INK, NAVY, SLATE, TEAL, save, setup

setup()
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

DATA = Path(__file__).resolve().parent.parent / "data"
LIGHT_TEAL = "#177F8E"


def heading(fig, left, title, subtitle):
    fig.text(left, .948, title, va="center", fontsize=9.5, weight="bold")
    fig.text(left, .868, subtitle, va="center", fontsize=8.2, color=SLATE)


def trajectory(fig, stream, frozen, primary, secondary):
    heading(fig, .01, "(a)  Streaming performance", "Mean PDM × 100   ·   Propose → validate → deploy")
    ax = fig.add_axes([.055, .17, .233, .62])
    rounds = np.array([r["round"] for r in next(iter(stream.values()))["rounds"]])

    def online(protocol, arm="screened_online"):
        return np.array([protocol[arm][f"R{r}_J"] for r in rounds]) * 100

    def historical(arm):
        return np.array([row["J"] for row in stream[arm]["rounds"]]) * 100

    ref = np.array([frozen[f"R{r}"] for r in rounds]) * 100
    traces = [
        ("Screened Online · Lvl 2", online(secondary), TEAL, "D", "-"),
        (r"Frozen $D$", ref, NAVY, "o", "--"),
        ("Screened Online · Lvl 1", online(primary), LIGHT_TEAL, "s", "-"),
        ("Retrieval A1", historical("EvoAD_TrackB_A1_Matched"), AMBER, "^", "--"),
        ("Uncertified Online A1", historical("HegelDrive2D_TrackB_A1"), CORAL, "o", "-"),
        ("Ungated · Primary", online(primary, "identical_proposal_ungated"), "#925435", "v", ":"),
        ("Native PAR A2", historical("EvoAD_TrackB_Native_PAR"), SLATE, "P", "-."),
    ]
    ax.set_xlim(.94, 3.08)
    ax.set_ylim(84.4, 92.45)
    ax.set_xticks(rounds, [f"R{i}" for i in rounds])
    ax.set_yticks(np.arange(85, 93))
    ax.grid(axis="y")
    # Four protocols share exactly the same frozen actions before deployment.
    # Draw that segment once and use leaders instead of shifting the data.
    for i, (name, y, color, marker, ls) in enumerate(traces):
        common = np.allclose(y[:2], ref[:2])
        start = 1 if common and i != 1 else 0
        ax.plot(rounds[start:], y[start:], color=color, lw=1.55, ls=ls,
                marker=marker, ms=4.2, markevery=[-1] if start else None,
                markeredgecolor="white", markeredgewidth=.5, zorder=4 if i==1 else 3)
        anchor = [.994, .884, .774, .620, .510, .400, .255][i]
        ax.annotate("", xy=(rounds[-1], y[-1]), xytext=(1.11, anchor),
                    textcoords="axes fraction",
                    arrowprops=dict(arrowstyle="-", color=color, lw=.75, shrinkA=0, shrinkB=2.2))
        ax.text(1.13, anchor, name, transform=ax.transAxes, va="center", ha="left",
                color=color, weight="bold" if i in (0, 2) else "normal", fontsize=8)
    fig.text(.01, .035, r"Each level has its own identical-proposal control.",
             color=SLATE, fontsize=8)


def forest(fig, primary, secondary):
    heading(fig, .532, "(b)  R3 deployment gains", "Screened Online   ·   Primary (Lvl 1) & secondary (Lvl 2)")
    ax = fig.add_axes([.705, .17, .225, .62])
    ax.set_ylim(3.55, -.55)
    ax.set_xlim(-1.6, 5.4)
    ax.set_xticks([-1, 0, 1, 2, 3, 4, 5])
    ax.grid(axis="x")
    ax.axvline(0, lw=.9, color=SLATE)
    ax.axhline(1.5, lw=.65, color="#B7C6D3")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=6)
    comparisons = [(primary, "ungated"), (secondary, "ungated"), (secondary, "D"), (primary, "D")]
    labels = []
    for i, (protocol, control) in enumerate(comparisons):
        level, color, marker = (("Lvl 1", LIGHT_TEAL, "s") if protocol is primary else ("Lvl 2", TEAL, "D"))
        key = f"screened_minus_{control}"
        result = protocol["R3_contrasts_pt"][key]
        lo, hi = result["cluster_ci95"]
        mean = result["mean"]
        baseline = "Ungated" if control == "ungated" else r"Frozen $D$"
        labels.append(f"{level} − {baseline}")
        ax.hlines(i, lo, hi, lw=1.6, color=color)
        ax.vlines([lo, hi], i-.10, i+.10, lw=.95, color=color)
        ax.plot(mean, i, color=color, marker=marker, ms=5.6, mec="white", mew=.5)
        ax.text(1.26, i, f"{mean:+.2f}".replace("-", "−"), va="center", ha="right",
                color=CORAL if mean < 0 else color, fontsize=8.5, weight="bold",
                transform=ax.get_yaxis_transform())
        if control == "D" and protocol is secondary:
            harms = protocol["screened_online"]["R3_detail"]["harmful"]
            ax.text(2, i, f"{harms} harms", color=color, va="center", fontsize=8)
    ax.set_yticks(range(len(labels)), labels)
    fig.text(.532, .035, "Paired Δ (pt)   ·   Trip-clustered 95% CIs",
             fontsize=8, color=SLATE)


def main():
    stream = json.loads((DATA / "layer2/fast_gate4_e9_track_b_summary.json").read_text())
    audit = json.loads((DATA / "addons/b3a_and_equal_edit_results.json").read_text())
    primary = audit["b3a_primary_parent_partitioned"]
    secondary = audit["b3a_secondary_chronological"]
    fig = plt.figure(figsize=(7, 2.55))
    fig.add_artist(Line2D([.513]*2, [.03, .98], transform=fig.transFigure, color="#DBE1E8", lw=.65))
    trajectory(fig, stream["arms"], audit["frozen_reference_check"]["d"], primary, secondary)
    forest(fig, primary, secondary)
    save(fig, "fig4_track_b_online")


if __name__ == "__main__":
    main()
