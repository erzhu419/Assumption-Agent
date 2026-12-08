#!/usr/bin/env python3
"""Pure-vector Figure 11: External Real-World Scientific Validation at True Print Scale (480 pt).

100% programmatic extraction from the strictly causal sealed live ledger:
`docs/evidence/u5_external_real_science_gpt62sol_high_20261205_v2/real_science_benchmark_summary.json`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parents[3]
EV_FILE = (
    BASE / "docs" / "evidence" / "u5_external_real_science_gpt62sol_high_20261205_v2"
    / "real_science_benchmark_summary.json"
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
    "legend.fontsize": 7.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def style_axes(ax, grid_axis: str | None = "y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=GRID, lw=0.75, zorder=0)
    else:
        ax.grid(False)


def build_fig11() -> None:
    d = json.loads(EV_FILE.read_text(encoding="utf-8"))
    arms = [
        ("11_U4_FullHegel", "Hegel (Full)", SAGE),
        ("Strong_Online_MemoryArchive", "Flat Archive", STEEL),
        ("Online_PrefixFullHistory", "Bare Prefix", TERRA),
        ("00_U4_LocalFixed", "Local Only", SLATE),
    ]

    # 2-row spacious layout at exact 480.0 pt print width:
    # Top row: wide Panel (a) across all 5 archive/probe groups
    # Bottom row: Panel (b) Efficiency vs. Forgetting + Panel (c) Per-Hull Retro Wave-Drag RMSE
    fig = plt.figure(figsize=(W_IN, 5.45))
    ax_a = fig.add_axes([0.090, 0.595, 0.892, 0.305])
    ax_b = fig.add_axes([0.095, 0.130, 0.378, 0.355])
    ax_c = fig.add_axes([0.572, 0.130, 0.410, 0.355])

    # Shared top frameless legend
    leg_handles = [patches.Patch(facecolor=col, edgecolor="none", label=lbl) for _, lbl, col in arms]
    fig.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.53, 0.992),
        ncol=4, frameon=False, fontsize=7.7, columnspacing=1.5, handlelength=1.25,
        handletextpad=0.4,
    )

    # ------------------------------------------------------------------
    # Panel (a): Per-Archive Terminal Utility + TU Delft Retro High-Fr
    # ------------------------------------------------------------------
    cats = [
        ("r1_yacht", "TU Delft\nYacht (1D)", "terminal_utility"),
        ("r1_yacht", "TU Delft\nRetro High-Fr", "retrospective_utility"),
        ("r2_airfoil", "NASA\nAirfoil (3D)*", "terminal_utility"),
        ("r3_noaa_co2", "NOAA CO$_2$\n(2 time-coord)", "terminal_utility"),
        ("r4_nist_lab", "NIST StRD\nLab (1D/2D)", "terminal_utility"),
    ]
    x = np.arange(len(cats))
    w = 0.172
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    def _exact_suite_metric(arm_k: str, suite_name: str, metric: str) -> tuple[float, int]:
        sub = [
            r for r in d["streams"]
            if r["arm"] == arm_k and r["suite"] == suite_name and r["status"] == "completed"
        ]
        vals_m = []
        for r in sub:
            probes = r["terminal_probe_records"]
            if metric == "retrospective_utility":
                ps = [float(p["utility"]) for p in probes if p["probe_kind"] == "retrospective_high_regime"]
            else:
                ps = [float(p["utility"]) for p in probes]
            vals_m.append(float(np.mean(ps)))
        return float(np.mean(vals_m)), len(sub)

    mat_vals = np.zeros((len(arms), len(cats)))
    mat_ns = np.zeros((len(arms), len(cats)), dtype=int)
    for ai, (arm_k, label, color) in enumerate(arms):
        for ci, (sn, _, metric) in enumerate(cats):
            v, n_sub = _exact_suite_metric(arm_k, sn, metric)
            mat_vals[ai, ci] = v
            mat_ns[ai, ci] = n_sub
        ax_a.bar(
            x + offsets[ai], mat_vals[ai], width=w * 0.88, color=color,
            edgecolor="white", linewidth=0.55, zorder=3,
        )

    # Symmetric, honest labeling:
    # - Group 1 (TU Delft Retro): label ALL 4 bars cleanly without touching adjacent tall bars
    # - Every other group: label the WINNING bar in bold + Hegel (with explicit n=1* on NASA Hegel)
    for ci in range(len(cats)):
        win_ai = int(np.argmax(mat_vals[:, ci]))
        for ai, (_, _, color) in enumerate(arms):
            show = (ci == 1) or (ai == win_ai) or (ai == 0)
            if not show:
                continue
            bx = x[ci] + offsets[ai]
            val = mat_vals[ai, ci]
            txt_col = INK if color == SLATE else color
            fw = "bold" if ai == win_ai else "normal"

            if ci == 1 and ai == 1:
                # Vertical 7.5 pt label inside the canyon between 0.803 and 0.717 -> zero neighbor-bar touch!
                ax_a.text(
                    bx, val + 0.022, f"{val:.3f}",
                    ha="center", va="bottom", rotation=90, fontsize=7.5,
                    fontweight="bold", color=txt_col, zorder=6,
                )
            elif ci == 1 and ai == 3:
                # Align rightward into wide-open inter-group whitespace -> zero graze against orange 0.717 bar!
                ax_a.text(
                    bx - 0.03, val + 0.018, f"{val:.3f}",
                    ha="left", va="bottom", fontsize=7.5, fontweight=fw,
                    color=txt_col, zorder=6,
                )
            elif ci == 2 and ai == 0:
                # Explicitly tag NASA Airfoil Hegel bar with n=1*
                ax_a.text(
                    bx - 0.03, val + 0.022, f"{val:.3f}\n(n={mat_ns[ai, ci]}*)",
                    ha="center", va="bottom", fontsize=7.5, fontweight=fw,
                    color=txt_col, linespacing=1.05, zorder=6,
                )
            elif ci == 4 and ai in (0, 1):
                # Adjacent Hegel (bar 0) and winning Archive (bar 1) on NIST: align cleanly outward
                ha_v = "right" if ai == 0 else "left"
                dx_v = 0.02 if ai == 0 else -0.02
                ax_a.text(
                    bx + dx_v, val + 0.018, f"{val:.3f}",
                    ha=ha_v, va="bottom", fontsize=7.5, fontweight=fw,
                    color=txt_col, zorder=6,
                )
            else:
                ax_a.text(
                    bx, val + 0.018, f"{val:.3f}",
                    ha="center", va="bottom", fontsize=7.5, fontweight=fw,
                    color=txt_col, zorder=6,
                )

    ax_a.axvspan(0.54, 1.46, color=SAGE_BG, alpha=0.55, zorder=1)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([c[1] for c in cats], fontsize=7.6)
    ax_a.set_xlim(-0.55, 4.55)
    ax_a.set_ylim(0.24, 1.15)
    ax_a.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax_a.set_ylabel("Held-Out Utility ↑")
    ax_a.set_title("(a) Per-Archive Held-Out Utility & TU Delft Retrospective Transfer", loc="left", pad=7)
    style_axes(ax_a, "y")

    # ------------------------------------------------------------------
    # Panel (b): Matched N=7 Zero-Call Closure vs. Max Forgetting Drop
    # ------------------------------------------------------------------
    done7 = sorted({r["lineage_id"] for r in d["streams"] if r["arm"] == "11_U4_FullHegel" and r["status"] == "completed"})
    ax_b.axhspan(-0.0013, 0.0018, color=SAGE_BG, alpha=0.65, zorder=1)

    stats_b: dict[str, tuple[float, float, float, int]] = {}
    for arm_k, label, color in arms:
        sub = [r for r in d["streams"] if r["arm"] == arm_k and r["lineage_id"] in done7]
        zc = 100.0 * float(np.mean([r["successful_zero_call_closure_rate"] for r in sub]))
        fg = float(np.mean([r["forgetting_max_drop"] for r in sub]))
        tu = float(np.mean([r["terminal_utility"] for r in sub]))
        calls = sum(int(r["call_ledger"]["call_count"]) for r in sub)
        stats_b[arm_k] = (zc, fg, tu, calls)

        if arm_k == "00_U4_LocalFixed":
            # Distinct hollow circle so (21.6%, 0.000) and Flat Archive (22.5%, 0.000) are 100% distinct!
            ax_b.scatter(zc, fg, s=56, marker="o", facecolor="white", edgecolor=SLATE, linewidth=1.8, zorder=6)
        elif arm_k == "Strong_Online_MemoryArchive":
            ax_b.scatter(zc, fg, s=46, marker="s", color=STEEL, edgecolor="white", linewidth=0.9, zorder=5)
        elif arm_k == "11_U4_FullHegel":
            ax_b.scatter(zc, fg, s=62, marker="D", color=SAGE, edgecolor="white", linewidth=1.0, zorder=6)
        else:
            ax_b.scatter(zc, fg, s=60, marker="^", color=TERRA, edgecolor="white", linewidth=1.0, zorder=6)

    # Disjoint leader callouts at >= 7.5 pt with explicit (x%, y) coordinates
    zc_h, fg_h, tu_h, cl_h = stats_b["11_U4_FullHegel"]
    zc_a, fg_a, tu_a, cl_a = stats_b["Strong_Online_MemoryArchive"]
    zc_p, fg_p, tu_p, cl_p = stats_b["Online_PrefixFullHistory"]
    zc_l, fg_l, tu_l, cl_l = stats_b["00_U4_LocalFixed"]

    ax_b.annotate(
        f"Hegel ({zc_h:.1f}%, {fg_h:.3f})",
        (zc_h, fg_h), xytext=(19.0, 0.0155), textcoords="data",
        ha="left", va="bottom", fontsize=7.5, fontweight="bold", color=SAGE,
        arrowprops=dict(arrowstyle="->", color=SAGE, lw=0.95, shrinkB=4), zorder=7,
    )
    ax_b.annotate(
        f"Archive ({zc_a:.1f}%, {fg_a:.3f})",
        (zc_a, fg_a), xytext=(24.5, 0.0046), textcoords="data",
        ha="left", va="bottom", fontsize=7.5, color=STEEL,
        arrowprops=dict(arrowstyle="->", color=STEEL, lw=0.95, shrinkB=4), zorder=7,
    )
    ax_b.annotate(
        f"Local ({zc_l:.1f}%, {fg_l:.3f})",
        (zc_l, fg_l), xytext=(24.0, -0.0046), textcoords="data",
        ha="left", va="top", fontsize=7.5, color=INK,
        arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.95, shrinkB=4), zorder=7,
    )
    ax_b.annotate(
        f"Bare ({zc_p:.1f}%, {fg_p:.3f})",
        (zc_p, fg_p), xytext=(51.5, 0.0252), textcoords="data",
        ha="right", va="center", fontsize=7.5, color=TERRA,
        arrowprops=dict(arrowstyle="->", color=TERRA, lw=0.95, shrinkB=4), zorder=7,
    )

    ratio_f = fg_p / max(fg_h, 1e-9)
    ax_b.annotate(
        "", xy=(54.8, fg_h), xytext=(54.8, fg_p - 0.0012),
        arrowprops=dict(arrowstyle="<->", color=NAVY, lw=0.95, ls="--"), zorder=4,
    )
    ax_b.text(
        53.6, 0.5 * (fg_h + fg_p), f"{ratio_f:.1f}× lower\nforgetting",
        fontsize=7.5, fontweight="bold", color=NAVY, ha="right", va="center",
    )

    ax_b.set_xlim(18.0, 59.0)
    ax_b.set_xticks([20, 30, 40, 50])
    ax_b.set_ylim(-0.0085, 0.0295)
    ax_b.set_yticks([0.00, 0.01, 0.02])
    ax_b.set_xlabel("0-Call Epistemic Closure (%) →")
    ax_b.set_ylabel("Mean Max-Forgetting ↓")
    ax_b.set_title("(b) Efficiency vs. Forgetting (N=7)", loc="left", pad=7)
    style_axes(ax_b, "both")

    # ------------------------------------------------------------------
    # Panel (c): Per-Hull Retrospective Wave-Drag Error (5 Hull Forms)
    # ------------------------------------------------------------------
    r1v1 = {r["arm"]: r for r in d["streams"] if r["lineage_id"] == "r1_real_01"}
    retro_h = [p for p in r1v1["11_U4_FullHegel"]["terminal_probe_records"] if p["probe_kind"] == "retrospective_high_regime"]
    pids = [p["probe_id"] for p in retro_h]
    h_labels = [f"Hull {i+1}" for i in range(len(pids))]
    xh = np.arange(len(pids))
    w4 = 0.172

    rmse_mat = np.zeros((len(arms), len(pids)))
    for ai, (arm_k, label, color) in enumerate(arms):
        pmap = {
            p["probe_id"]: float(p["rmse_physical"])
            for p in r1v1[arm_k]["terminal_probe_records"]
            if p["rmse_physical"] is not None
        }
        rmse_mat[ai] = [pmap[pid] for pid in pids]
        ax_c.bar(
            xh + offsets[ai], rmse_mat[ai], width=w4 * 0.88,
            color=color, edgecolor="white", linewidth=0.5, zorder=3,
        )

    # Honestly label the winning (lowest-RMSE) bar on EVERY hull (Local wins Hull 2 & Hull 5; Hegel wins Hulls 1, 3, 4)
    for hi in range(len(pids)):
        win_ai = int(np.argmin(rmse_mat[:, hi]))
        bx = xh[hi] + offsets[win_ai]
        yv = rmse_mat[win_ai, hi]
        win_col = INK if arms[win_ai][2] == SLATE else arms[win_ai][2]
        if hi == 2:
            # Anchor near the bar's left edge to clear the tall Flat Archive bar.
            ax_c.text(
                bx - w4 / 2, 0.18, f"{yv:.2f}", rotation=90, ha="center", va="bottom",
                fontsize=7.5, fontweight="bold", color=win_col, zorder=6,
            )
        else:
            if win_ai == 0:
                ha_w, dx_w = "right", 0.01
            elif win_ai == 3:
                ha_w, dx_w = "left", -0.01
            else:
                ha_w, dx_w = "center", 0.0
            yv_pad = 0.056 if hi == 1 else 0.022
            ax_c.text(
                bx + dx_w, yv + yv_pad, f"{yv:.2f}", ha=ha_w, va="bottom",
                fontsize=7.5, fontweight="bold", color=win_col, zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.25, alpha=0.90),
            )

    means_c = rmse_mat.mean(axis=1)
    yacht_r2 = float(r1v1["11_U4_FullHegel"]["terminal_pooled_r2"])
    hdr_txt = (
        f"Mean RMSE: Hegel {means_c[0]:.3f} | Local {means_c[3]:.3f}\n"
        f"Bare {means_c[2]:.3f} | Arch. {means_c[1]:.3f}  (Hegel $R^2$={yacht_r2:.3f})\n"
        r"$c_2(u)=p_0+p_1u+p_2u^2+p_3[1+\tanh((u-p_4)/p_5)]$"
    )
    ax_c.text(
        0.50, 0.980, hdr_txt, transform=ax_c.transAxes, ha="center", va="top",
        fontsize=7.10, color=NAVY, linespacing=1.24,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=PLUM_BG, edgecolor=PLUM, linewidth=0.7),
        zorder=6,
    )

    ax_c.set_xticks(xh)
    ax_c.set_xticklabels(h_labels, fontsize=7.5)
    ax_c.set_xlim(-0.68, 4.68)
    ax_c.set_ylim(0.0, 1.18)
    ax_c.set_yticks([0.0, 0.3, 0.6, 0.9])
    ax_c.set_ylabel("Unseen High-Fr RMSE ↓")
    ax_c.set_title("(c) TU Delft Retro. Wave-Drag RMSE", loc="left", pad=7)
    style_axes(ax_c, "y")

    # Crisp >= 7.3 pt bottom footnote with exact programmatic all-24 utility
    r2v1_h = next(r for r in d["streams"] if r["lineage_id"] == "r2_real_01" and r["arm"] == "11_U4_FullHegel")
    r2v1_all24_u = float(np.mean([float(p["utility"]) for p in r2v1_h["terminal_probe_records"]]))
    fig.text(
        0.090, 0.018,
        f"*Hegel NASA Airfoil var. 1 hit 3 log-domain errors (excluded from N=7; all-24 U={r2v1_all24_u:.4f}; n=1 clean stream plotted).",
        ha="left", va="bottom", fontsize=7.4, color=MUTED, style="italic",
    )

    pdf_p = FIG_DIR / "fig11_external_real_science.pdf"
    png_p = FIG_DIR / "fig11_external_real_science.png"
    fig.savefig(pdf_p)
    fig.savefig(png_p, dpi=240)
    plt.close(fig)
    print(f"SAVED {pdf_p} ({pdf_p.stat().st_size} B) and {png_p}")


if __name__ == "__main__":
    build_fig11()
