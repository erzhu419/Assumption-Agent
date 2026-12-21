"""DEV-only sensitivity and second-backbone qualification diagnostics."""
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np

from style import AMBER, CORAL, NAVY, SLATE, TEAL, panel, save, setup

setup()
import matplotlib.pyplot as plt


DATA = Path(__file__).resolve().parent.parent / "data"


def read(filename):
    return json.loads((DATA / filename).read_text(encoding="utf-8"))


def sensitivity(fig):
    ledger = read("addons/b3b_dev_tail_ablation.json")
    variants = read("addons/b3b_2x2_factorial.json")["factorial_2x2"]
    rows = sorted(ledger["nc_headroom_threshold_sweep"], key=lambda r: r["percentile"])
    percentiles = [row["percentile"] for row in rows]
    gain = np.array([row["active_mean_bal_pt"] for row in rows])
    degraded = [row["high_score_A_degraded"] for row in rows]
    frozen, = [i for i, row in enumerate(rows) if row["is_v1_threshold"]]
    peak = int(gain.argmax())
    if rows[frozen]["threshold"] != ledger["v1_nc_headroom_threshold"]:
        raise ValueError("Threshold marked as frozen differs from the release record")

    # Treat the evaluated thresholds as categories to keep each tail point legible.
    x = np.arange(len(rows))
    ax = fig.add_axes([.085, .398, .38, .435])
    strip = fig.add_axes([.085, .19, .38, .126], sharex=ax)
    ax.set_ylabel("Active balanced gain (pt)")
    ax.set_ylim(-1.9, 1.23)
    ax.set_xlim(-.55, len(rows) - .45)
    ax.grid(axis="y")
    ax.axhline(0, lw=.75, color=SLATE)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.plot(x, gain, lw=1.45, c=NAVY)
    ax.scatter(x, gain, s=19, edgecolor="white", lw=.55, zorder=3,
               color=np.where(gain < 0, CORAL, NAVY))
    ax.scatter(frozen, gain[frozen], s=44, marker="D", c=TEAL, edgecolor="white", lw=.7, zorder=4)
    ax.annotate(f"Frozen p{percentiles[frozen]}", (frozen, gain[frozen]), xytext=(0, 10),
                textcoords="offset points", ha="center", color=TEAL, fontsize=8)
    rounded = Decimal(str(gain[peak])).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    verdict = "passed" if rows[peak]["bridge_gate_passed"] else "failed"
    ax.annotate(f"p{percentiles[peak]}  {rounded:+}  (gate {verdict})", (peak, gain[peak]),
                xytext=(0, 6), textcoords="offset points", ha="center", color=NAVY,
                fontsize=8, weight="bold")
    negative = x[gain < 0]
    for index, offset, align in [(negative[0], (0, -12), "center"),
                                 (negative[-1], (-5, -3), "right")]:
        ax.annotate(f"{gain[index]:.2f}".replace("-", "−"), (index, gain[index]),
                    xytext=offset, textcoords="offset points", ha=align, color=CORAL, fontsize=8)
    for axis in (ax, strip):
        axis.axvspan(negative[0] - .5, negative[-1] + .5, facecolor=CORAL, alpha=.065, lw=0)

    expanded = [v for k, v in variants.items() if k.startswith("Q_1")]
    released = sum(v["released_cells"] for v in expanded)
    submitted = sum(v["submitted_cells"] for v in expanded)
    ax.text(.045, .245, "Expanded 2×2 grid\n" + rf"$Q_{{10}}, Q_{{11}}$   {released}/{submitted} released",
            transform=ax.transAxes, fontsize=8, va="center", linespacing=1.35,
            bbox={"facecolor": "#EFF3F7", "edgecolor": "none", "pad": 3})
    strip.set_title("High-score degradations", loc="left", fontsize=8.5, pad=3)
    strip.plot(x, degraded, color=SLATE, marker="o", ms=3, lw=1.15)
    strip.grid(axis="y")
    strip.set_yticks([0, max(degraded)])
    strip.set_ylim(-2, max(degraded) + 2)
    strip.set_xticks(x, percentiles)
    strip.set_xlabel("Discovery percentile")


def qualification(fig):
    receipt = read("gtrs_dev/gtrs_dev_qualification_receipt.json")
    paired, audit = receipt["paired"], receipt["audit"]["D"]
    if receipt["edits"]["D"] or paired["G"] != paired["M_10"]:
        raise ValueError("Expected D to abstain and G to coincide with M10")

    # The receipt is oriented comparator -> D. Since D = A, negate HT deltas
    # and reverse the NC transitions to show comparator outcomes relative to A.
    arms = ("M_10", "ShortlistFixed", "CalibratedReward", "StrongFlat", "D")
    labels = {**{k: k for k in arms}, "M_10": r"$M_{10}$ / $G$", "D": r"$D$  (abstained)"}
    rows = [paired["A" if arm == "D" else arm] for arm in arms]
    for mode in ("R", "I"):
        if paired["A"][mode]["delta"]["ht"]:
            raise ValueError("D and the frozen base differ on this lockbox")
    ax = fig.add_axes([.65, .19, .225, .539])
    pos = np.arange(len(rows))
    for mode, label, color, offset in [("R", "LogReplay", NAVY, -.17),
                                       ("I", "Reactive IDM", AMBER, .17)]:
        values = [-100 * row[mode]["delta"]["ht"] for row in rows]
        ax.barh(pos + offset, values, .29, label=rf"{label} (${mode}$)",
                color="#FCE9CD" if mode == "I" else color, edgecolor=color, lw=.55,
                hatch="////" if mode == "I" else None)
        for i, value in enumerate(values):
            if not value:
                ax.plot(value, i + offset, marker="|", color=color, ms=5, mew=1.8, zorder=3)
            elif value < 0:
                ax.text(.03, i + offset + .07, f"{value:+.3f}".replace("-", "−"),
                        va="center", color=SLATE, fontsize=8)
    ax.axvline(0, color=SLATE, lw=.7)
    ax.set_yticks(pos, [labels[arm] for arm in arms])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_ylim(len(rows) - .5, -.5)
    ax.set_xlim(-.1, .65)
    ax.set_xlabel(r"HT score change vs. $A$ (pt)")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(-.73, 1.005), borderaxespad=0, ncol=2,
              handlelength=1.2, handletextpad=.4, columnspacing=1)
    transform = ax.get_yaxis_transform()
    ax.text(1.265, -.61, "New severe\nIDM collisions", ha="center", va="bottom",
            transform=transform, color=CORAL, fontsize=8, linespacing=1.35)
    for i, row in enumerate(rows):
        count = int(row["I"]["rescues_0_to_1"]["count"])
        ax.text(1.265, i, str(count), transform=transform, color=CORAL if count else NAVY,
                ha="center", va="center", weight="bold")
    fig.text(.495, .847, f"Pure camera  ·  {receipt['vocab_size']:,} anchors  ·  "
             f"{audit['released_children']}/{audit['submitted_children']} releases",
             color=SLATE, fontsize=8.5)


def main():
    fig = plt.figure(figsize=(7, 2.6))
    for x, letter, title in [(.012, "a", "NC headroom on DEV bridge trips"),
                             (.495, "b", "GTRS-Dense on the DEV lockbox")]:
        heading = fig.add_axes([x, .04, .46, .85])
        heading.axis("off")
        panel(heading, letter, title)
    sensitivity(fig)
    qualification(fig)
    save(fig, "figA1_b3b_gtrs")


if __name__ == "__main__":
    main()
