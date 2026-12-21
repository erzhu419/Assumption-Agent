"""Paired blind effects, exact nested enrichment and two-stage sensitivity."""
import sys
sys.dont_write_bytecode = True

from pathlib import Path
from navtest import nested_events, p_label, read
from style import AMBER, CORAL, INK, NAVY, SLATE, TEAL, save, setup

DATA = Path(__file__).resolve().parent.parent / "data"

setup()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def text(fig, x, y, s, color=INK, bold=False, size=8, ha="center"):
    fig.text(x / 504, 1 - y / 187.2, s, color=color, fontsize=size,
             va="center", ha=ha, weight="bold" if bold else "normal")


def rows(fig, left, width, labels, colors):
    ax = fig.add_axes([left/504, 53/187.2, width/504, 97/187.2])
    ax.set_ylim(len(labels)-.5, -.5)
    ax.set_yticks(range(len(labels)), labels)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)
    for tick, color in zip(ax.get_yticklabels(), colors):
        tick.set_color(color)
    ax.grid(axis="x")
    return ax


def blind(fig, nav, post, nested):
    text(fig, 4, 9, "(a)  Blind navtest", bold=True, size=9.5, ha="left")
    text(fig, 4, 24, r"ΔEPDMS vs. $A$ (pt)  ·  Trip bootstrap 95% CI", ha="left")
    names = ["D", "M_00", "ShortlistFixed", "StrongFlat", "M_10", "CalibratedReward"]
    colors = [NAVY, SLATE, INK, INK, CORAL, INK]
    ax = rows(fig, 81, 89, [r"$D$", r"$M_{00}=M_{01}$", *names[2:4],
                             r"$M_{10}$", names[-1]], colors)
    ax.set_xlim(-.92, .42)
    ax.set_xticks([-.8, -.4, 0, .4], ["−0.8", "−0.4", "0", "+0.4"])
    ax.axvline(0, lw=.8, color=SLATE)
    with np.load(DATA / "addons/b1_navtest_per_token.npz") as ledger:
        l_arms = list(ledger["arms"])
        nc = dict(zip(l_arms, ledger["nc"]))
    for i, (arm, color) in enumerate(zip(names, colors)):
        paired = nav["paired_vs_A"][arm]
        lo, hi = np.array(paired["bootstrap_ci95"]) * 100
        ax.hlines(i, lo, hi, lw=1.5, color=color)
        ax.vlines([lo, hi], i-.13, i+.13, lw=.9, color=color)
        ax.plot(100*paired["mean"], i, "o", ms=4.6, color=color)
        count = int(np.count_nonzero((nc["A"] == 1) & (nc[arm] == 0)))
        ax.text(1.09, i, str(count), transform=ax.get_yaxis_transform(),
                color=color if arm in ("D", "M_10") else SLATE, ha="center", va="center",
                weight="bold" if arm in ("D", "M_10") else "normal")
    text(fig, 93, 164, r"Counts show new severe NC failures vs. $A$", SLATE)
    delta_a = 100 * nav["paired_vs_A"]["EvoAD_Frozen_Matched"]["mean"]
    text(fig, 93, 179, rf"EvoAD-Matched   $ {delta_a:+.2f}$ pt vs. $A$", NAVY, True)


def enrichment(fig, nested):
    text(fig, 197, 9, f"(b)  {nested.intersection/nested.certified.edits:.0%} nested edits", bold=True, size=9.5, ha="left")
    text(fig, 255, 24, rf"{nested.certified.edits:,}/{nested.discovery.edits:,}  ·  $\rho$ = {nested.share:.2%}")
    ax = fig.add_axes([210/504, 53/187.2, 104/504, 92/187.2])
    ax.set_xlim(-.56, 1.56)
    ax.set_ylim(0, nested.certified.rescues * 1.33)
    ax.set_xticks([0, 1], ["Rescues", "Harms"])
    ax.set_yticks(np.arange(0, ax.get_ylim()[1], 2))
    ax.grid(axis="y")
    for x, (kind, color) in enumerate([("rescues", TEAL), ("harms", CORAL)]):
        obs = getattr(nested.certified, kind)
        exp = nested.expected(kind)
        for i, (height, s, fill) in enumerate([(obs, str(obs), color),
                                               (exp, f"{exp:.2f}", "#DCE4ED")]):
            pos = x + (i-.5)*.42
            ax.bar(pos, height, width=.35, color=fill, edgecolor=SLATE if i else fill, lw=.65)
            ax.text(pos, height+.2, s, fontsize=8, va="bottom", ha="center")
        ax.text(x, max(obs, exp) + 1.24, f"{nested.enrichment(kind):.2f}×", ha="center",
                va="bottom", color=color, weight="bold", fontsize=9)
    for x, face, name in [(200, SLATE, "Observed"), (259, "#DCE4ED", "Uniform")]:
        fig.add_artist(Line2D([x/504], [1-35/187.2], transform=fig.transFigure,
                              marker="s", ms=5, mec=SLATE, mfc=face, mew=.6))
        text(fig, x+6, 35, name, SLATE, ha="left")
    text(fig, 255, 164, "Child rescues  ·  NC < 1 → 1", TEAL)
    text(fig, 255, 179, p_label(nested.p, 2), TEAL, size=9)


def sensitivity(fig, hard, post):
    # J_fixed is an endpoint reweighting. A literal stage average has a
    # different scale, so it gets a separate numeric column and contrast.
    text(fig, 330, 9, "(c)  Two-stage navhard", bold=True, size=9.5, ha="left")
    names = ["A", "M_00", "D", "M_10", "ShortlistFixed", "StrongFlat"]
    colors = [SLATE, SLATE, NAVY, CORAL, INK, INK]
    ax = rows(fig, 393, 72, [r"$A$", r"$M_{00}$", r"$D$", r"$M_{10}$", *names[-2:]], colors)
    ax.set_xlim(22.2, 25.9)
    ax.set_xticks([23, 24, 25])
    table = hard["two_stage"]
    scores = {}
    for i, arm in enumerate(names):
        group = table[arm]
        official, fixed = (100 * group[k] for k in ("J_official", "J_fixed"))
        equal = 50 * (group["J_stage1"] + group["J_stage2"])
        scores[arm] = np.array([official, fixed, equal])
        ax.plot([official, fixed], [i, i], color="#92A6B7", lw=1.2)
        ax.plot(fixed, i, marker="s", ms=5.5, mec=AMBER, mfc="white", mew=1.1)
        ax.plot(official, i, "o", color=NAVY, ms=3.8)
        ax.text(1.48, i, f"{equal:.2f}", ha="right", va="center", fontsize=8,
                color=colors[i], transform=ax.get_yaxis_transform())
    for x, marker, color, name in [(334, "o", NAVY, "Official"), (387, "s", AMBER, "Fixed")]:
        fig.add_artist(Line2D([x/504], [1-24/187.2], transform=fig.transFigure,
                              marker=marker, ms=4.6, mec=color, mfc=color if marker=="o" else "white"))
        text(fig, x+6, 24, name, ha="left")
    text(fig, 497, 24, "½ / ½ avg.", ha="right")
    delta = scores["D"] - scores["M_10"]
    for key, value in zip(("official", "fixed"), delta):
        test = post["P0_B_navhard"][f"D_minus_M_10_{key}"]
        np.testing.assert_allclose(value, 100 * test["mean"])
    text(fig, 415, 155, r"EPDMS  ·  $D - M_{10}$ (pt)", SLATE)
    text(fig, 415, 168, rf"Official $ {delta[0]:+.2f}$  →  Fixed $ {delta[1]:+.2f}$", NAVY, True)
    text(fig, 415, 180, rf"Equal stage average   $ {delta[2]:+.2f}$", SLATE)


def main():
    nav = read("layer15/fast_gate4_e9_one_stage_summary.json")
    hard = read("layer15/fast_gate4_e9_two_stage_summary.json")
    post = read("layer15/posthoc_forensics_p0_a_to_g.json")
    nested = nested_events()
    fig = plt.figure(figsize=(7, 2.6))
    for x in [190, 323]:
        fig.add_artist(Line2D([x/504]*2, [.03, .98], transform=fig.transFigure,
                              color="#DBE1E8", lw=.65))
    blind(fig, nav, post, nested)
    enrichment(fig, nested)
    sensitivity(fig, hard, post)
    save(fig, "fig3_navtest_navhard")


if __name__ == "__main__":
    main()
