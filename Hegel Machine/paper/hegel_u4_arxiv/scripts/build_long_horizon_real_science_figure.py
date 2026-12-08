#!/usr/bin/env python3
"""Pure-vector Figure 12: Long-Horizon Real-World Replication at True Print Scale (480 pt).

100% programmatic extraction from the frozen combined audit bundle:
`docs/evidence/u5_stage_f4_v1_replication_9d739bdaf/STAGE_F_COMBINED_58RUN_AUDIT_BUNDLE.json`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

BASE = Path(__file__).resolve().parents[3]
BUNDLE_FILE = (
    BASE / "docs" / "evidence" / "u5_stage_f4_v1_replication_9d739bdaf"
    / "STAGE_F_COMBINED_58RUN_AUDIT_BUNDLE.json"
)
FIG_DIR = BASE / "paper" / "hegel_u4_arxiv" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Exact arXiv \textwidth = 480.0 pt = 6.6667 in
W_IN = 480.0 / 72.0

# Unified Editorial Palette
NAVY = "#1E3A5F"
INK = "#243447"
MUTED = "#5A6B7D"
GRID = "#ECEFF2"
BORDER = "#D4DCE6"

SAGE = "#2B6E63"
SAGE_BG = "#EBF4F2"
STEEL = "#4B7299"
TERRA = "#B86437"
PLUM = "#5A5296"
PLUM_BG = "#F1EFFA"
SLATE = "#7B8A9B"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.7,
    "axes.titleweight": "bold",
    "axes.titlecolor": NAVY,
    "axes.labelsize": 8.1,
    "axes.labelcolor": INK,
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.85,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def style_axes(ax, grid_axis: str | None = "both"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=GRID, lw=0.75, zorder=0)
    else:
        ax.grid(False)


def _cost_at_w(arm_d: dict, w_out: float, w_cached: float = 0.1) -> float:
    return (
        float(arm_d["uncached_tokens"])
        + w_cached * float(arm_d["cached_tokens"])
        + w_out * float(arm_d["completion_tokens"])
    )


def build_fig12() -> None:
    bundle = json.loads(BUNDLE_FILE.read_text(encoding="utf-8"))
    models_d = bundle["paired_v0_v1_models"]

    arm_spec = [
        ("FullHegel", "Hegel (Full)", SAGE, "D", 72),
        ("MemoryArchive", "Flat Archive", STEEL, "s", 58),
        ("BarePrefix", "Bare Prefix", TERRA, "^", 66),
        ("LocalFixed", "Local Only", SLATE, "o", 56),
    ]

    # 2-row spacious layout at exact 480.0 pt print width:
    # Top row: (a) GPT-6.2-Sol (left) + (b) GPT-6.1-Terra (right)
    # Bottom row: (c) Cost-Ratio Robustness Across Completion Weight w_out (full width)
    fig = plt.figure(figsize=(W_IN, 5.45))
    ax_a = fig.add_axes([0.098, 0.575, 0.382, 0.325])
    ax_b = fig.add_axes([0.598, 0.575, 0.382, 0.325])
    ax_c = fig.add_axes([0.098, 0.155, 0.882, 0.305])

    # Shared top frameless legend
    top_handles = [
        Line2D([0], [0], color=col, marker=mk, lw=0, ms=6.8, markeredgecolor="white", markeredgewidth=0.8, label=lbl)
        for _, lbl, col, mk, _ in arm_spec
    ]
    fig.legend(
        handles=top_handles, loc="upper center", bbox_to_anchor=(0.53, 0.992),
        ncol=4, frameon=False, fontsize=7.7, columnspacing=1.3, handletextpad=0.35,
    )

    # ------------------------------------------------------------------
    # Panel (a): GPT-6.2-Sol (6 blocks) — zero unexplained vertical bands!
    # ------------------------------------------------------------------
    sol = models_d["gpt-6.2-sol"]["combined_arm_summaries"]
    ax_a.plot(
        [float(sol["FullHegel"]["scope1_v2"]) / 1e6, float(sol["BarePrefix"]["scope1_v2"]) / 1e6],
        [float(sol["FullHegel"]["term_u"]), float(sol["BarePrefix"]["term_u"])],
        color=SAGE, lw=1.05, ls=":", alpha=0.65, zorder=2,
    )
    ax_a.text(
        0.03, 0.96, "↖ Better", transform=ax_a.transAxes,
        ha="left", va="top", fontsize=7.5, fontweight="bold", color=SAGE, zorder=7,
    )

    # Disjoint data-coordinate callouts for Panel (a)
    # 3-line narrow format for FullHegel spans x=5.90..6.65 where Pareto line <= 0.927,
    # so anchoring va='bottom' at y=0.933 guarantees >= 6 pt white clearance above Pareto line!
    sol_text_pos = {
        "FullHegel": (5.90, 0.933, "left", "bottom"),
        "BarePrefix": (8.18, 0.961, "right", "top"),
        "MemoryArchive": (8.20, 0.923, "right", "center"),
        "LocalFixed": (5.90, 0.888, "left", "bottom"),
    }
    for k, lbl, col, mk, sz in arm_spec:
        a = sol[k]
        cx = float(a["scope1_v2"]) / 1e6
        ty = float(a["term_u"])
        pk = int(a["peak_input"]) / 1e3
        cat = 100.0 * float(a["cat_rate"])
        ax_a.scatter(cx, ty, s=sz, marker=mk, color=col, edgecolor="white", linewidth=1.0, zorder=5)
        tx, ty_lbl, ha_v, va_v = sol_text_pos[k]
        if k in ("FullHegel", "MemoryArchive"):
            txt = f"{lbl}\n{cx:.2f}M | pk {pk:.0f}K\ncat {cat:.1f}%"
        else:
            txt = f"{lbl}\n{cx:.2f}M | pk {pk:.0f}K | cat {cat:.1f}%"
        ax_a.annotate(
            txt, (cx, ty), xytext=(tx, ty_lbl), textcoords="data",
            ha=ha_v, va=va_v, fontsize=7.5,
            fontweight=("bold" if k == "FullHegel" else "normal"),
            color=(col if k != "LocalFixed" else INK), zorder=6,
            arrowprops=dict(arrowstyle="-", color=BORDER, lw=0.8),
        )

    ax_a.set_xlim(5.84, 8.24)
    ax_a.set_xticks([6.0, 6.8, 7.6])
    ax_a.set_ylim(0.883, 0.966)
    ax_a.set_yticks([0.90, 0.92, 0.94, 0.96])
    ax_a.set_xlabel("Weighted Tokens $C_{\\mathrm{tok}}$ (M) ↓")
    ax_a.set_ylabel("Mean Terminal Utility ↑")
    ax_a.set_title("(a) GPT-6.2-Sol (6 Blocks)", loc="left", pad=7)
    style_axes(ax_a, "both")

    # ------------------------------------------------------------------
    # Panel (b): GPT-6.1-Terra (6 blocks) — generous headroom above Hegel!
    # ------------------------------------------------------------------
    terra = models_d["gpt-6.1-terra"]["combined_arm_summaries"]
    ax_b.plot(
        [float(terra["FullHegel"]["scope1_v2"]) / 1e6, float(terra["MemoryArchive"]["scope1_v2"]) / 1e6],
        [float(terra["FullHegel"]["term_u"]), float(terra["MemoryArchive"]["term_u"])],
        color=SAGE, lw=1.05, ls=":", alpha=0.65, zorder=2,
    )
    ax_b.text(
        0.03, 0.96, "↖ Better", transform=ax_b.transAxes,
        ha="left", va="top", fontsize=7.5, fontweight="bold", color=SAGE, zorder=7,
    )

    terra_text_pos = {
        "FullHegel": (2.30, 0.924, "left", "bottom"),
        "MemoryArchive": (6.08, 0.906, "right", "top"),
        "LocalFixed": (2.26, 0.885, "left", "top"),
        "BarePrefix": (6.08, 0.854, "right", "bottom"),
    }
    for k, lbl, col, mk, sz in arm_spec:
        a = terra[k]
        cx = float(a["scope1_v2"]) / 1e6
        ty = float(a["term_u"])
        pk = int(a["peak_input"]) / 1e3
        cat = 100.0 * float(a["cat_rate"])
        ax_b.scatter(cx, ty, s=sz, marker=mk, color=col, edgecolor="white", linewidth=1.0, zorder=5)
        tx, ty_lbl, ha_v, va_v = terra_text_pos[k]
        txt = f"{lbl}\n{cx:.2f}M | pk {pk:.0f}K | cat {cat:.1f}%"
        ax_b.annotate(
            txt, (cx, ty), xytext=(tx, ty_lbl), textcoords="data",
            ha=ha_v, va=va_v, fontsize=7.5,
            fontweight=("bold" if k == "FullHegel" else "normal"),
            color=(col if k != "LocalFixed" else INK), zorder=6,
            arrowprops=dict(arrowstyle="-", color=BORDER, lw=0.8),
        )

    # Clean cost-saving comparison sitting well ABOVE Hegel (0.910) and Archive (0.925)
    fh_t = terra["FullHegel"]
    ma_t = terra["MemoryArchive"]
    cost_pct_t = 100.0 * (float(fh_t["scope1_v2"]) / float(ma_t["scope1_v2"]) - 1.0)
    du_pp_t = 100.0 * (float(fh_t["term_u"]) - float(ma_t["term_u"]))
    y_arr = 0.944
    ax_b.annotate(
        "", xy=(float(fh_t["scope1_v2"]) / 1e6, y_arr),
        xytext=(float(ma_t["scope1_v2"]) / 1e6, y_arr),
        arrowprops=dict(arrowstyle="<->", color=NAVY, lw=0.95, ls="--"), zorder=4,
    )
    ax_b.text(
        4.20, y_arr + 0.0025, f"{cost_pct_t:.1f}% cost (6/6) vs. {du_pp_t:.2f} pp TermU",
        ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=NAVY,
    )

    ax_b.set_xlim(2.18, 6.18)
    ax_b.set_xticks([2.5, 4.0, 5.5])
    ax_b.set_ylim(0.850, 0.966)
    ax_b.set_yticks([0.86, 0.90, 0.94])
    ax_b.set_xlabel("Weighted Tokens $C_{\\mathrm{tok}}$ (M) ↓")
    ax_b.set_ylabel("Mean Terminal Utility ↑")
    ax_b.set_title("(b) GPT-6.1-Terra (6 Blocks)", loc="left", pad=7)
    style_axes(ax_b, "both")

    # ------------------------------------------------------------------
    # Panel (c): Cost-Ratio Robustness Across Completion Weight w_out
    # ------------------------------------------------------------------
    ws = np.linspace(1.0, 8.0, 141)
    ax_c.axhline(1.0, color=INK, lw=0.9, ls=":", zorder=2)
    ax_c.axhspan(0.14, 1.0, color=SAGE_BG, alpha=0.30, zorder=1)
    ax_c.axvline(4.0, color=PLUM, lw=1.0, ls="--", zorder=2)
    ax_c.text(
        4.08, 1.245, "Registered $w_{\\mathrm{out}}=4$",
        fontsize=7.5, fontweight="bold", color=PLUM, va="top", ha="left",
    )

    curves = [
        ("gpt-6.2-sol", "MemoryArchive", "Sol vs. Archive", STEEL, "-", 1.85, "o"),
        ("gpt-6.2-sol", "BarePrefix", "Sol vs. Bare", TERRA, "-", 1.85, "o"),
        ("gpt-6.2-sol", "LocalFixed", "Sol vs. Local", SLATE, "-", 1.65, "o"),
        ("gpt-6.1-terra", "MemoryArchive", "Terra vs. Archive", STEEL, "--", 1.75, "D"),
        ("gpt-6.1-terra", "BarePrefix", "Terra vs. Bare", TERRA, "--", 1.75, "D"),
        ("gpt-6.1-terra", "LocalFixed", "Terra vs. Local", SLATE, "--", 1.60, "D"),
    ]
    for mod, comp, lbl, col, ls, lw, mk4 in curves:
        agg = models_d[mod]["combined_arm_summaries"]
        ys = np.array([_cost_at_w(agg["FullHegel"], w) / _cost_at_w(agg[comp], w) for w in ws])
        ax_c.plot(ws, ys, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=4)
        y4 = _cost_at_w(agg["FullHegel"], 4.0) / _cost_at_w(agg[comp], 4.0)
        if mk4 == "o":
            # Filled circle for Sol at w_out=4
            ax_c.scatter([4.0], [y4], s=30, marker="o", color=col, edgecolor="white", linewidth=0.7, zorder=6)
        else:
            # Larger hollow diamond for Terra at w_out=4 so near-coincident points never hide!
            ax_c.scatter([4.0], [y4], s=58, marker="D", facecolor="none", edgecolor=col, linewidth=1.45, zorder=7)

    # Disambiguate the near-coincident w_out=4 pair (Sol vs. Archive = 0.864, Terra vs. Local = 0.869)
    # Use steel-blue on Sol/Arch bullet line and dark ink/slate on Terra/Local diamond line!
    y4_sa = _cost_at_w(sol["FullHegel"], 4.0) / _cost_at_w(sol["MemoryArchive"], 4.0)
    y4_tl = _cost_at_w(terra["FullHegel"], 4.0) / _cost_at_w(terra["LocalFixed"], 4.0)
    ax_c.annotate(
        "", xy=(4.0, 0.5 * (y4_sa + y4_tl)), xytext=(4.42, 0.68),
        arrowprops=dict(arrowstyle="->", color=PLUM, lw=0.9, shrinkB=4),
        zorder=7,
    )
    ax_c.add_patch(
        plt.matplotlib.patches.FancyBboxPatch(
            (4.42, 0.555), 1.92, 0.245,
            boxstyle="round,pad=0.02,rounding_size=0.04",
            fc="white", ec=BORDER, lw=0.7, zorder=8,
        )
    )
    ax_c.text(
        4.48, 0.725, f"$w_{{\\mathrm{{out}}}}=4$: Sol/Arch {y4_sa:.2f}× (●)",
        fontsize=7.5, color=STEEL, fontweight="semibold", ha="left", va="center", zorder=9,
    )
    ax_c.text(
        4.48, 0.618, f"Terra/Local {y4_tl:.2f}× (◇)",
        fontsize=7.5, color=INK, ha="left", va="center", zorder=9,
    )

    # Explicit Sol cheaper span & crossovers on y = 1.0
    c_sol = models_d["gpt-6.2-sol"]["paired_contrasts"]
    w_bp = float(c_sol["BarePrefix"]["cost_weight_sensitivity"]["threshold_w_out"])
    w_ma = float(c_sol["MemoryArchive"]["cost_weight_sensitivity"]["threshold_w_out"])
    ax_c.plot([w_bp, w_ma], [1.0, 1.0], color=SAGE, lw=3.2, alpha=0.80, zorder=5)
    ax_c.scatter([w_bp, w_ma], [1.0, 1.0], s=30, color=NAVY, zorder=6)
    ax_c.text(
        2.82, 1.075,
        f"Sol cheaper vs. all 3 ({w_bp:.2f} ≤ $w_{{\\mathrm{{out}}}}$ ≤ {w_ma:.2f})",
        ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=SAGE,
        bbox=dict(boxstyle="round,pad=0.15", fc=SAGE_BG, ec=SAGE, lw=0.65),
        zorder=7,
    )

    ax_c.set_xlim(1.0, 8.0)
    ax_c.set_xticks([1, 2, 4, 6, 8])
    ax_c.set_ylim(0.08, 1.28)
    ax_c.set_yticks([0.4, 0.7, 1.0])
    ax_c.set_xlabel("Completion Weight $w_{\\mathrm{out}}$  ($C_{\\mathrm{tok}} = T_{\\mathrm{unc}} + 0.1\\,T_{\\mathrm{cac}} + w_{\\mathrm{out}}\\,T_{\\mathrm{out}}$)")
    ax_c.set_ylabel("Cost Ratio  $C_{\\mathrm{Hegel}}/C_{\\mathrm{base}}$ ↓")
    ax_c.set_title("(c) Cost-Ratio Robustness Across Completion Weight $w_{\\mathrm{out}}$", loc="left", pad=7)
    style_axes(ax_c, "both")

    # Frameless 3-column legend in completely empty lower band (all curves >= 0.41)
    leg_c = [
        Line2D([0], [0], color=STEEL, ls="-", lw=1.85, marker="o", ms=5.0, label="Sol vs. Archive"),
        Line2D([0], [0], color=TERRA, ls="-", lw=1.85, marker="o", ms=5.0, label="Sol vs. Bare"),
        Line2D([0], [0], color=SLATE, ls="-", lw=1.65, marker="o", ms=5.0, label="Sol vs. Local"),
        Line2D([0], [0], color=STEEL, ls="--", lw=1.75, marker="D", ms=5.2, markerfacecolor="none", markeredgewidth=1.3, label="Terra vs. Archive"),
        Line2D([0], [0], color=TERRA, ls="--", lw=1.75, marker="D", ms=5.2, markerfacecolor="none", markeredgewidth=1.3, label="Terra vs. Bare"),
        Line2D([0], [0], color=SLATE, ls="--", lw=1.60, marker="D", ms=5.2, markerfacecolor="none", markeredgewidth=1.3, label="Terra vs. Local"),
    ]
    ax_c.legend(
        handles=leg_c, loc="lower center", bbox_to_anchor=(0.50, -0.02),
        ncol=3, frameon=False, fontsize=7.5, columnspacing=1.2, handlelength=1.8,
        handletextpad=0.4, labelspacing=0.22,
    )

    # Crisp >= 7.3 pt standalone caveat & key bottom note (fits strictly inside 480 pt!)
    sol_wr2 = float(sol["FullHegel"]["worst_r2"])
    ter_wr2 = float(terra["FullHegel"]["worst_r2"])
    note_txt = (
        "pk = peak prompt tokens; cat = catastrophic probe rate.  6 correlated blocks/backbone; bounded-prefix Hegel\n"
        f"vs. unbudgeted Flat Archive; clipped TermU masks worst-probe R² tails (Table 7: {sol_wr2:.1f} Sol, {ter_wr2:,.1f} Terra)."
    )
    fig.text(
        0.048, 0.012, note_txt,
        ha="left", va="bottom", fontsize=7.35, color=MUTED, style="italic", linespacing=1.22,
    )

    pdf_p = FIG_DIR / "fig12_long_horizon_real_science.pdf"
    png_p = FIG_DIR / "fig12_long_horizon_real_science.png"
    fig.savefig(pdf_p)
    fig.savefig(png_p, dpi=240)
    plt.close(fig)
    print(f"SAVED {pdf_p} ({pdf_p.stat().st_size} B) and {png_p}")


if __name__ == "__main__":
    build_fig12()
