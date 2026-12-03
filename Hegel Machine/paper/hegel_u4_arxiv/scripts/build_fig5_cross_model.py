#!/usr/bin/env python3
"""Hand-crafted Figure 5: Four-Tier Cross-Model Scaling & Utility-Cost Pareto Frontier.

Loads 100% of data directly from the 4 cryptographically sealed Stage 1 bundles
on matched confirmation lineages u4conf_00..15 (N=16):
  1. gpt-6-luna @ high
  2. gpt-6.1-terra @ high
  3. gpt-6.2-sol @ high
  4. gpt-6.2-astra @ ultra
"""
from __future__ import annotations

import json
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u4-perf-t2400/Hegel Machine")
EV = BASE / "docs" / "evidence"
FIG_DIR = BASE / "paper" / "hegel_u4_arxiv" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_TEAL = "#0d9488"
C_TEAL_FILL = "#ccfbf1"
C_TEAL_TEXT = "#115e59"
C_BLUE = "#2563eb"
C_ORANGE = "#ea580c"
C_VIOLET = "#7c3aed"
C_VIOLET_FILL = "#ede9fe"
C_VIOLET_TEXT = "#5b21b6"
C_SLATE = "#475569"
C_SLATE_DARK = "#1e293b"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 7.9,
    "ytick.labelsize": 7.9,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

MODELS = [
    ("gpt-6-luna\n(high)", "u4_conf_stage1_gpt6_luna_high_n16_20261204_v2", "Luna-H"),
    ("gpt-6.1-terra\n(high)", "u4_conf_stage1_gpt61_terra_high_n16_20261204_v5", "Terra-H"),
    ("gpt-6.2-sol\n(high)", "u4_conf_stage1_gpt62_sol_high_n16_20261203_v3", "Sol-H"),
    ("gpt-6.2-astra\n(ultra)", "u4_conf_stage1_gpt62_astra_ultra_n16_20261203_v2", "Astra-U"),
]

ARMS = [
    ("11_U4_FullHegel", "Hegel Machine (Full)", C_TEAL, "o", "-"),
    ("Strong_Online_MemoryArchive", "Strong MemoryArchive", C_BLUE, "s", "--"),
    ("Online_PrefixFullHistory", "Online Bare (Full Prefix)", C_ORANGE, "^", "-."),
]

KEEP_16 = {f"u4conf_{i:02d}" for i in range(16)}


def load_matched_n16():
    out = {}
    for disp, rel, short in MODELS:
        p = EV / rel / "u4_summary.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing sealed summary: {p}")
        d = json.loads(p.read_text())
        by_arm = defaultdict(list)
        for s in d["streams"]:
            if s["lineage_id"] in KEEP_16:
                by_arm[s["arm"]].append(s)
        stats = {}
        for arm, _, _, _, _ in ARMS:
            slist = by_arm[arm]
            assert len(slist) == 16, f"{rel} {arm} has {len(slist)} != 16"
            on = np.array([float(s["online_utility_mean"]) for s in slist])
            tm = np.array([float(s["terminal_utility"]) for s in slist])
            zc = np.array([float(s["successful_zero_call_closure_rate"]) for s in slist])
            calls = sum(int(s["call_ledger"]["call_count"]) for s in slist)
            v2_list = np.array([float(s["call_ledger"]["scope1_v2_known"]) / 1e3 for s in slist])  # k tokens / lineage
            stats[arm] = {
                "on_mean": float(on.mean()),
                "on_se": float(on.std(ddof=1) / np.sqrt(16)),
                "tm_mean": float(tm.mean()),
                "zc_mean": float(zc.mean()),
                "calls": calls,
                "v2_k_mean": float(v2_list.mean()),
                "v2_k_se": float(v2_list.std(ddof=1) / np.sqrt(16)),
                "v2_m_total": float(v2_list.sum() / 1e3),
            }
        out[short] = stats
    return out


def build_fig5():
    data = load_matched_n16()
    fig = plt.figure(figsize=(13.0, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.05], wspace=0.26)

    shorts = [m[2] for m in MODELS]
    labels = [m[0] for m in MODELS]
    xs = np.arange(len(MODELS))

    # Panel (a): Utility vs Model Capability Tier
    ax_a = fig.add_subplot(gs[0])
    for arm, lbl, col, mk, ls in ARMS:
        mus = [data[sh][arm]["on_mean"] for sh in shorts]
        ses = [data[sh][arm]["on_se"] for sh in shorts]
        ax_a.plot(xs, mus, color=col, marker=mk, ls=ls, lw=2.3, ms=7.0, label=lbl, zorder=4)
        ax_a.fill_between(xs, np.array(mus) - np.array(ses), np.array(mus) + np.array(ses),
                          color=col, alpha=0.12, zorder=2)
        for xi, mv in zip(xs, mus):
            h_val = data[shorts[xi]]["11_U4_FullHegel"]["on_mean"]
            s_val = data[shorts[xi]]["Strong_Online_MemoryArchive"]["on_mean"]
            if arm == "11_U4_FullHegel":
                dy = 0.022 if h_val >= s_val else -0.029
            elif arm == "Strong_Online_MemoryArchive":
                dy = 0.024 if s_val > h_val else -0.030
            else:
                dy = -0.030
            ax_a.text(xi, mv + dy, f"{mv:.3f}", ha="center", va="center", fontsize=7.3,
                      fontweight="bold" if arm == "11_U4_FullHegel" else "normal", color=col, zorder=6)

    # Subtle vertical divider marking the Symbolic-Synthesis Capability Crossover (Terra -> Sol)
    ax_a.axvline(1.5, color="#94a3b8", ls=":", lw=1.1, zorder=1)
    ax_a.text(1.55, 0.455, "Symbolic-synthesis\ncrossover\n(utility + cost\nPareto dominance →)",
              fontsize=6.7, color="#475569", style="italic", va="bottom", ha="left")

    # Highlight "Architectural Scaling Beats Model Scaling" horizontal reference from Sol+Hegel to Astra+Strong!
    sol_h = data["Sol-H"]["11_U4_FullHegel"]["on_mean"]
    ast_s = data["Astra-U"]["Strong_Online_MemoryArchive"]["on_mean"]
    ax_a.axhline(sol_h, xmin=0.58, xmax=0.95, color=C_VIOLET, ls=":", lw=1.3, zorder=3)
    ax_a.annotate(
        f"Architecture > Model Scaling:\nSol+Hegel ({sol_h:.4f}) >\nAstra+Strong ({ast_s:.4f})",
        xy=(2.0, sol_h), xytext=(0.42, 0.855),
        fontsize=7.1, fontweight="bold", color=C_VIOLET_TEXT,
        arrowprops=dict(arrowstyle="->", color=C_VIOLET, lw=1.2, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.26", fc=C_VIOLET_FILL, ec=C_VIOLET, lw=0.8),
        zorder=6
    )

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(labels, fontsize=8.0)
    ax_a.set_xlim(-0.32, 3.32)
    min_u = min(data[sh][arm]["on_mean"] for sh in shorts for arm, *_ in ARMS)
    ax_a.set_ylim(max(0.0, min_u - 0.09), 0.94)
    ax_a.set_ylabel("Matched Online Utility Mean (N=16, u4conf_00..15)")
    ax_a.set_title("(a) Four-Tier Cross-Model Capability Scaling", loc="left")
    ax_a.grid(axis="y", color="#e2e8f0", lw=0.7)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.3)

    # Panel (b): Utility-Cost Pareto Frontier (Online Utility vs Scope-1 v2 k tokens / lineage)
    ax_b = fig.add_subplot(gs[1])
    tier_markers = {"Luna-H": "v", "Terra-H": "D", "Sol-H": "s", "Astra-U": "*"}
    tier_sizes = {"Luna-H": 62, "Terra-H": 58, "Sol-H": 66, "Astra-U": 135}

    # Connect same-tier points (Bare -> Strong -> Hegel) with subtle slate lines, and plot Pareto points
    for sh in shorts:
        pts_x = [data[sh][a]["v2_k_mean"] for a in ("Online_PrefixFullHistory", "Strong_Online_MemoryArchive", "11_U4_FullHegel")]
        pts_y = [data[sh][a]["on_mean"] for a in ("Online_PrefixFullHistory", "Strong_Online_MemoryArchive", "11_U4_FullHegel")]
        ax_b.plot(pts_x, pts_y, color="#cbd5e1", lw=1.0, ls=":", zorder=2)

    # Explicit collision-free label offsets (dx, dy) in points for all 12 scatter markers
    offsets = {
        ("11_U4_FullHegel", "Astra-U"): (-18, 12),
        ("11_U4_FullHegel", "Sol-H"): (18, 12),
        ("11_U4_FullHegel", "Terra-H"): (4, 13),
        ("11_U4_FullHegel", "Luna-H"): (20, -11),
        ("Strong_Online_MemoryArchive", "Astra-U"): (-2, -16),
        ("Strong_Online_MemoryArchive", "Sol-H"): (24, -10),
        ("Strong_Online_MemoryArchive", "Terra-H"): (26, 6),
        ("Strong_Online_MemoryArchive", "Luna-H"): (26, 6),
        ("Online_PrefixFullHistory", "Astra-U"): (-18, -14),
        ("Online_PrefixFullHistory", "Sol-H"): (-18, -14),
        ("Online_PrefixFullHistory", "Terra-H"): (-28, 0),
        ("Online_PrefixFullHistory", "Luna-H"): (-24, -11),
    }

    for arm, lbl, col, _, _ in ARMS:
        for sh in shorts:
            xv = data[sh][arm]["v2_k_mean"]
            yv = data[sh][arm]["on_mean"]
            ax_b.scatter([xv], [yv], color=col, marker=tier_markers[sh], s=tier_sizes[sh],
                         edgecolor="white", linewidth=0.7, zorder=5)
            ox, oy = offsets[(arm, sh)]
            ax_b.annotate(sh, (xv, yv), xytext=(ox, oy), textcoords="offset points",
                          fontsize=7.0, color=col, fontweight="bold" if arm == "11_U4_FullHegel" else "normal",
                          ha="center", va="center", zorder=6)

    # Draw Pareto frontier line across Hegel points sorted by cost
    hegel_pts = sorted([(data[sh]["11_U4_FullHegel"]["v2_k_mean"], data[sh]["11_U4_FullHegel"]["on_mean"]) for sh in shorts])
    # Monotonic upper envelope
    env = []
    best_y = -1.0
    for px, py in hegel_pts:
        if py > best_y:
            env.append((px, py))
            best_y = py
    if len(env) >= 2:
        ax_b.plot([p[0] for p in env], [p[1] for p in env], color=C_TEAL, lw=1.9, ls="--", alpha=0.85, zorder=3)
        ax_b.text(282, 0.798, "Hegel Pareto\nFrontier", fontsize=6.9, fontweight="bold",
                  color=C_TEAL_TEXT, ha="center", va="center", rotation=42)

    # Custom combined legend (colors = arms, shapes = model tiers)
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color=C_TEAL, marker="o", lw=0, ms=7, label="Hegel Machine"),
        Line2D([0], [0], color=C_BLUE, marker="o", lw=0, ms=7, label="Strong Archive"),
        Line2D([0], [0], color=C_ORANGE, marker="o", lw=0, ms=7, label="Online Bare"),
        Line2D([0], [0], color=C_TEAL, lw=1.8, ls="--", label="Pareto Frontier"),
        Line2D([0], [0], color=C_SLATE, marker="*", lw=0, ms=9, label="Astra-U"),
        Line2D([0], [0], color=C_SLATE, marker="s", lw=0, ms=6, label="Sol-H"),
        Line2D([0], [0], color=C_SLATE, marker="D", lw=0, ms=6, label="Terra-H"),
        Line2D([0], [0], color=C_SLATE, marker="v", lw=0, ms=6, label="Luna-H"),
    ]
    ax_b.legend(handles=handles, loc="lower right", ncol=2, frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.9)
    ax_b.set_xlim(180, 1020)
    ax_b.set_xlabel("Mean Scope-1 v2 Weighted Tokens per Lineage (k tokens) — Lower is Better ↓")
    ax_b.set_ylabel("Matched Online Utility Mean (N=16) — Higher is Better ↑")
    ax_b.set_title("(b) Utility–Cost Pareto Frontier (Northwest = Better)", loc="left")
    ax_b.set_ylim(max(0.0, min_u - 0.09), 0.94)
    ax_b.grid(True, color="#e2e8f0", lw=0.7)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    pdf_p = FIG_DIR / "fig5_cross_model_scaling_and_pareto.pdf"
    png_p = FIG_DIR / "fig5_cross_model_scaling_and_pareto.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.07)
    fig.savefig(png_p, dpi=220, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)
    print(f"Saved {pdf_p.name} + {png_p.name}")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    build_fig5()
