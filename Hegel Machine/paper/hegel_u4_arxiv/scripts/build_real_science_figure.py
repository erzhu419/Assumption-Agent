#!/usr/bin/env python3
"""Pure-vector Figure 11: External Real-World Scientific Validation (R1-R4, causal v2).

100% programmatic extraction from the strictly causal sealed live ledger:
`docs/evidence/u5_external_real_science_gpt62sol_high_20261205_v2/real_science_benchmark_summary.json`.
Matches the unified Nature/Sage palette of Figures 1-10 and uses repo-relative paths.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[3]
EV_FILE = BASE / "docs" / "evidence" / "u5_external_real_science_gpt62sol_high_20261205_v2" / "real_science_benchmark_summary.json"
FIG_DIR = BASE / "paper" / "hegel_u4_arxiv" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Unified Editorial Color System (identical to build_empirical_figures.py)
NAVY = "#1E3A5F"
INK = "#243447"
MUTED = "#5A6B7D"
SLATE_LIGHT = "#94A3B8"
GRID = "#E6ECF2"
BORDER = "#D4DCE6"
SAGE = "#2B6E63"
SAGE_BG = "#EBF4F2"
STEEL = "#4B7299"
PLUM = "#5A5296"
PLUM_BG = "#F1EFFA"
TERRA = "#B86437"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.titlecolor": NAVY,
    "axes.labelsize": 8.3,
    "axes.labelcolor": INK,
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.9,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def build_fig11() -> None:
    d = json.loads(EV_FILE.read_text(encoding="utf-8"))
    arms = [
        ("11_U4_FullHegel", "Hegel (Full)", SAGE),
        ("Strong_Online_MemoryArchive", "Flat Archive", TERRA),
        ("Online_PrefixFullHistory", "Bare Prefix", STEEL),
        ("00_U4_LocalFixed", "Local-Fixed (00)", SLATE_LIGHT),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), gridspec_kw={"width_ratios": [1.32, 0.98, 1.15]})
    plt.subplots_adjust(wspace=0.28, top=0.84, bottom=0.19, left=0.055, right=0.985)

    # ------------------------------------------------------------------
    # Panel (a): Per-Institution Terminal Utility + TU Delft Retro High-Fr
    # ------------------------------------------------------------------
    ax = axes[0]
    cats = [
        ("r1_yacht", "TU Delft\nYacht (1D)", "terminal_utility"),
        ("r1_yacht", "TU Delft\nRetro High-Fr", "retrospective_utility"),
        ("r2_airfoil", "NASA\nAirfoil (3D)*", "terminal_utility"),
        ("r3_noaa_co2", "NOAA CO$_2$\n(2 time-coord)", "terminal_utility"),
        ("r4_nist_lab", "NIST StRD\nLab (1D/2D)", "terminal_utility"),
    ]
    x = np.arange(len(cats))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for (arm_k, label, color), off in zip(arms, offsets):
        vals = [float(d["arm_summaries"][arm_k]["per_suite"][sn][metric]) for sn, _, metric in cats]
        bars = ax.bar(x + off, vals, width=w, color=color, edgecolor="white", linewidth=0.6, label=label, zorder=3)
        if arm_k == "11_U4_FullHegel":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.3f}", ha="center", va="bottom",
                        fontsize=6.3, fontweight="bold", color=SAGE, zorder=6)
        elif arm_k == "Strong_Online_MemoryArchive":
            b_r = bars[1]
            ax.text(b_r.get_x() + b_r.get_width() / 2.0, vals[1] + 0.016, f"{vals[1]:.3f}", ha="center", va="bottom",
                    fontsize=6.0, fontweight="bold", color=TERRA, zorder=6,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.88))

    ax.axvspan(0.55, 1.45, color=SAGE_BG, alpha=0.55, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in cats], fontsize=7.2)
    ax.set_ylim(0.25, 1.08)
    ax.set_ylabel("Held-Out Normalized Utility (higher = better)")
    ax.set_title("(a) External Real-World Accuracy & Retro. Transfer", pad=8)
    ax.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    r2v1_h = next(r for r in d["streams"] if r["lineage_id"] == "r2_real_01" and r["arm"] == "11_U4_FullHegel")
    r2v1_all24_u = float(np.mean([float(p["utility"]) for p in r2v1_h["terminal_probe_records"]]))
    ax.text(0.01, -0.23, f"*NASA Airfoil: Hegel n=1 clean stream (variant 1 hit log1p(<=−1) on 1/12 configs; all-24 U={r2v1_all24_u:.4f}).",
            transform=ax.transAxes, fontsize=6.2, color=MUTED, style="italic")

    # ------------------------------------------------------------------
    # Panel (b): Matched N=7 Zero-Call Closure vs. Max Forgetting Drop
    # ------------------------------------------------------------------
    ax = axes[1]
    done7 = sorted({r["lineage_id"] for r in d["streams"] if r["arm"] == "11_U4_FullHegel" and r["status"] == "completed"})
    ax.axhspan(-0.0014, 0.0025, color=SAGE_BG, alpha=0.65, zorder=1)
    ax.text(60.5, -0.0007, "Zero-Forgetting Band", ha="right", va="bottom", fontsize=6.3, color=SAGE, style="italic")

    markers = {"11_U4_FullHegel": ("D", 92), "Strong_Online_MemoryArchive": ("s", 74),
               "Online_PrefixFullHistory": ("^", 84), "00_U4_LocalFixed": ("o", 70)}
    ann_offsets = {
        "11_U4_FullHegel": (10, 12),
        "Strong_Online_MemoryArchive": (8, 12),
        "Online_PrefixFullHistory": (-62, -18),
        "00_U4_LocalFixed": (8, -14),
    }
    stats_b: dict[str, tuple[float, float]] = {}
    for arm_k, label, color in arms:
        sub = [r for r in d["streams"] if r["arm"] == arm_k and r["lineage_id"] in done7]
        zc = 100.0 * float(np.mean([r["successful_zero_call_closure_rate"] for r in sub]))
        fg = float(np.mean([r["forgetting_max_drop"] for r in sub]))
        tu = float(np.mean([r["terminal_utility"] for r in sub]))
        calls = sum(int(r["call_ledger"]["call_count"]) for r in sub)
        stats_b[arm_k] = (zc, fg)
        mk, sz = markers[arm_k]
        ax.scatter(zc, fg, s=sz, marker=mk, color=color, edgecolor="white", linewidth=1.1, zorder=5)
        dx, dy = ann_offsets[arm_k]
        txt = f"{label}\nU={tu:.4f}, {calls} calls"
        ax.annotate(txt, (zc, fg), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.5, fontweight=("bold" if arm_k == "11_U4_FullHegel" else "normal"),
                    color=color if arm_k != "00_U4_LocalFixed" else INK, zorder=6,
                    arrowprops=dict(arrowstyle="-", color=BORDER, lw=0.7))

    fg_h = stats_b["11_U4_FullHegel"][1]
    fg_b = stats_b["Online_PrefixFullHistory"][1]
    zc_b = stats_b["Online_PrefixFullHistory"][0]
    ratio_f = fg_b / max(fg_h, 1e-9)
    ax.annotate("", xy=(zc_b, fg_h + 0.0006), xytext=(zc_b, fg_b - 0.0025),
                arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.0, ls="--"), zorder=4)
    ax.text(zc_b - 1.4, 0.5 * (fg_h + fg_b) - 0.0005, f"{ratio_f:.1f}× lower\nforgetting\n(0.000 on R1–R3)",
            fontsize=6.3, fontweight="bold", color=NAVY, ha="right", va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.88))

    ax.set_xlim(14, 62)
    ax.set_ylim(-0.0042, 0.0285)
    ax.set_xlabel("Zero-Call Epistemic Closure (%)  →")
    ax.set_ylabel("Max Forgetting Drop  (lower = better)")
    ax.set_title("(b) Efficiency–Forgetting Trade-off (Matched N=7)", pad=8)
    ax.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel (c): Per-Hull Retrospective Wave-Drag Error (r1_real_01, 5 real hulls)
    # ------------------------------------------------------------------
    ax = axes[2]
    r1v1 = {r["arm"]: r for r in d["streams"] if r["lineage_id"] == "r1_real_01"}
    r3v0 = next(r for r in d["streams"] if r["lineage_id"] == "r3_real_00" and r["arm"] == "11_U4_FullHegel")
    retro_h = [p for p in r1v1["11_U4_FullHegel"]["terminal_probe_records"] if p["probe_kind"] == "retrospective_high_regime"]
    pids = [p["probe_id"] for p in retro_h]
    h_labels = [f"Hull {i+1}" for i in range(len(pids))]
    xh = np.arange(len(pids))
    w3 = 0.25
    panel_c_arms = [
        ("11_U4_FullHegel", "Hegel (Full)", SAGE, -w3),
        ("Online_PrefixFullHistory", "Bare Prefix", STEEL, 0.0),
        ("Strong_Online_MemoryArchive", "Flat Archive", TERRA, w3),
    ]
    for arm_k, label, color, off in panel_c_arms:
        pmap = {p["probe_id"]: float(p["rmse_physical"]) for p in r1v1[arm_k]["terminal_probe_records"] if p["rmse_physical"] is not None}
        ys = [pmap[pid] for pid in pids]
        ax.bar(xh + off, ys, width=w3, color=color, edgecolor="white", linewidth=0.6, zorder=3)
        if arm_k == "11_U4_FullHegel":
            for xi, yv in zip(xh + off, ys):
                ax.text(xi - 0.03, yv + 0.018, f"{yv:.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold",
                        color=SAGE, zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.88))

    ax.set_xticks(xh)
    ax.set_xticklabels(h_labels, fontsize=7.4)
    ax.set_ylim(0.0, 0.98)
    ax.set_ylabel("Unseen High-Fr RMSE  [log(1+R$_r$)]  ↓")
    ax.set_title("(c) TU Delft Retro. Wave-Drag Error (5 Hull Forms)", pad=8)
    ax.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Programmatically extract verbatim concept expressions from the sealed JSON!
    yacht_c2 = r1v1["11_U4_FullHegel"]["state_snapshot"]["active_concepts"]["c_02"]["body_ir"]
    yacht_r2 = float(r1v1["11_U4_FullHegel"]["terminal_pooled_r2"])
    noaa_c3 = r3v0["state_snapshot"]["active_concepts"]["c_03"]["body_ir"]
    noaa_r2 = float(r3v0["terminal_pooled_r2"])
    box_txt = (
        "Verbatim Fitted Concepts from Sealed Graph (0 Core Engine Edits):\n"
        f"• Delft v1 c_02 [R²={yacht_r2:.3f}]: {yacht_c2}\n"
        f"• NOAA v0 c_03 [R²={noaa_r2:.3f}]: {noaa_c3}"
    )
    ax.text(0.50, 0.97, box_txt, transform=ax.transAxes, ha="center", va="top", fontsize=5.35,
            color=NAVY, linespacing=1.32,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=PLUM_BG, edgecolor=PLUM, linewidth=0.75))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.50, 0.985), ncol=4,
               frameon=True, facecolor="white", edgecolor=BORDER, fontsize=8.0, columnspacing=1.5)

    pdf_p = FIG_DIR / "fig11_external_real_science.pdf"
    png_p = FIG_DIR / "fig11_external_real_science.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.07)
    fig.savefig(png_p, dpi=220, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)
    print(f"SAVED {pdf_p} ({pdf_p.stat().st_size} B) and {png_p}")


if __name__ == "__main__":
    build_fig11()
