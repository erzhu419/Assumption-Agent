"""Build the two-axis architecture and blind-evaluation funnel."""
import sys
sys.dont_write_bytecode = True

from navtest import nested_events, p_label, read
from style import CORAL, INK, NAVY, SLATE, TEAL, save, setup

setup()
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon


def main():
    nav = read("layer15/fast_gate4_e9_one_stage_summary.json")
    forensic = read("layer15/posthoc_forensics_p0_a_to_g.json")["P0_C_G_navtest"]
    anchors = read("layer15/fast_gate1_headroom_report.json")["canary"]["n_candidates"]
    latency = read("addons/b2_unloaded_latency.json")["navtest"]["D_stage_breakdown_ms"]["T_total"]
    shortlist = nav["manifest"]["policy"]["shortlist_k"]
    contrasts = forensic["direct_paired_contrasts"]
    loto = forensic["leave_one_trip_out_I_VH"]["n_positive"]
    rules = [v for k, v in forensic["frozen_predicate_specs"]["predicates"].items()
             if k.startswith("select_")]
    margin = (rules[0]["mean_bal"] - rules[0]["lcb_bal"]) / rules[0]["se_bal"]
    trips = len(read("layer15/e8_replay_and_policies_v3.json")["regimes"]["A1"]["folds"]["bridge"])
    nested = nested_events()
    full, kept = nested.discovery, nested.certified
    blocked = 1 - kept.harms / full.harms

    # Work in printer's points, with the origin at top left.
    fig = plt.figure(figsize=(7, 2.7))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 504), ylim=(194.4, 0))
    ax.set_axis_off()

    def card(x, y, width, height, face, edge):
        ax.add_patch(FancyBboxPatch((x, y), width, height,
                     boxstyle="round,pad=0,rounding_size=5", fc=face, ec=edge, lw=.7))

    def label(x, y, s, size=8.5, color=INK, bold=False):
        ax.text(x, y, s, ha="center", va="center", color=color,
                fontsize=size, weight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=1.2, color=SLATE,
                                    mutation_scale=9, shrinkA=0, shrinkB=0))

    left, mid, right = 60, 230, 422
    card(3, 4, 114, 87, "#F1F5F8", "#BBCAD6")
    card(3, 105, 114, 85, "#F1F5F8", "#BBCAD6")
    label(left, 17, "Frozen Base Planner", 9, NAVY, True)
    label(left, 31, r"Frozen WoTE ($A$)")
    for i in range(-2, 3):
        x = [left + i * .81 * j**2 for j in range(6)]
        y = [62 - 4.3 * j for j in range(6)]
        ax.plot(x, y, color=SLATE if i else NAVY, lw=.8 if i else 1.6)
        ax.plot(x[-1], y[-1], "o", ms=2.4, color=SLATE if i else NAVY)
    label(left, 76, f"{anchors} anchors  →  Top-{shortlist}", 8.5)
    label(left, 119, "Shared Action Shield", 9, NAVY, True)
    ax.add_patch(Polygon([(left-15, 132), (left, 128), (left+15, 132), (left+13, 147),
                          (left, 155), (left-13, 147)], facecolor=NAVY, lw=0))
    label(left, 141, r"$M_{00}$", 10, "white")
    label(left, 166, "Kinematic bounds")
    label(left, 179, "Predicted safety bounds", 8)
    arrow(left, 92, left, 104)

    card(131, 4, 198, 87, "#FDF3EF", "#EAC1B6")
    card(131, 105, 198, 85, "#EDF6F3", "#ACCCC4")
    label(mid, 16, "Prefix-Invariant Conflict Discovery", 9.3, CORAL, True)
    label(mid, 30, f"Vertical axis  ·  {len(rules)} candidate local rules")
    label(mid, 45, r"Discovery + Shared Shield ($M_{10}$)", 9, INK, True)
    loss = 100 * contrasts["M_10_minus_A"]["mean"]
    label(mid, 59, rf"{full.edits:,} navtest edits  ·  $ {loss:+.2f}$ pt vs. $A$")
    label(mid, 76, f"{full.harms} new severe collisions", 10, CORAL, True)
    label(mid, 117, "Empirical Release Certification", 9.5, TEAL, True)
    label(mid, 131, f"Horizontal axis  ·  {trips} held-out DEV trips")
    label(mid, 144, r"LogReplay $R$  +  Reactive IDM $I$")
    label(mid, 157, r"Continuation vetoes $B_0$, $B_1$  ·  Guard $\mathcal{G}(q)$")
    label(mid, 173, f"Empirical release margin   {margin:.1f} SE", 8.5, TEAL, True)
    arrow(mid, 92, mid, 104)
    ax.plot([118, 124, 124], [146, 146, 46], color=SLATE, lw=1.2)
    arrow(123, 46, 130, 46)
    arrow(330, 146, 342, 146)

    card(343, 4, 158, 186, "#F1F5FA", "#AEC1D6")
    label(right, 18, r"HegelDrive-2D ($D$)", 10, NAVY, True)
    label(right, 33, "Certified  ·  Blind navtest", 8.5, NAVY)
    label(right, 50, f"{kept.edits:,} nested edits  ({nested.share:.1%})", 9, NAVY, True)
    label(right, 69, f"{kept.harms} new severe collisions", 10, TEAL, True)
    label(right, 83, f"{blocked:.1%} blocked", 9, TEAL, True)
    ax.plot([355, 489], [94, 94], lw=.65, color="#BECCDC")
    label(right, 106, f"{nested.enrichment('rescues'):.2f}× rescue enrichment", 9, NAVY, True)
    label(right, 120, p_label(nested.p, 1))
    gain = 100 * contrasts["D_minus_M_10"]["mean"]
    label(right, 136, "Paired EPDMS gain", 8, SLATE)
    label(right, 149, rf"$D$ vs. $M_{{10}}$   $ {gain:+.2f}$ pt", 9, NAVY, True)
    label(right, 164, f"{loto}/{forensic['n_trips']} positive LOTO folds")
    label(right, 179, f"{latency['P50']:.2f} ms P50 overhead", 8.5, NAVY, True)
    save(fig, "fig1_overview")


if __name__ == "__main__":
    main()
