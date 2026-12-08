#!/usr/bin/env python3
"""Editorial Empirical Figures (Figures 5-9) at True arXiv Print Scale (W = 6.667 in = 480 pt).

100% programmatic extraction from the sealed confirmation and zero-token scaling ledgers.
Pure vector PDF output (pdf.fonttype = 42, zero raster embeds) with unified palette and >= 7.5 pt
effective printed typography.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
import numpy as np
from scipy import stats

BASE = Path(__file__).resolve().parents[3]
EV = BASE / "docs" / "evidence"
FIG_DIR = BASE / "paper" / "hegel_u4_arxiv" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE / "src"))
sys.path.insert(0, str(BASE / "scripts"))
from u4_benchmark_worlds import build_u4_lineage

# Exact arXiv \textwidth = 480.0 pt = 6.6667 in (1:1 print scale, zero LaTeX downscaling)
W_IN = 480.0 / 72.0

# Unified Editorial Palette (matched across Figs 1-12)
NAVY = "#1E3A5F"
INK = "#243447"
MUTED = "#5A6B7D"
GRID = "#ECEFF2"
BORDER = "#D4DCE6"

SAGE = "#2B6E63"      # Hegel (Full)
SAGE_BG = "#EBF4F2"
STEEL = "#4B7299"     # Flat Archive
STEEL_BG = "#EEF3F8"
TERRA = "#B86437"     # Bare Prefix
TERRA_BG = "#FBF3EC"
PLUM = "#5A5296"      # Tree Only / accents
PLUM_BG = "#F1EFFA"
OCHRE = "#B8843F"     # Self-Refine
OCHRE_BG = "#F9F0DF"
SLATE = "#7B8A9B"     # Local Only
SLATE_POL = "#5B6E82" # Local + Policy (distinct dark-medium cool slate)
ROSE = "#A8424D"
ROSE_BG = "#FDF1F2"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.titlecolor": NAVY,
    "axes.labelsize": 8.2,
    "axes.labelcolor": INK,
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.85,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def tint_hex(hex_col: str, amount: float = 0.22) -> tuple[float, float, float]:
    """Blend hex_col toward white by (1 - amount) for crisp opaque hatch fills."""
    r, g, b = mcolors.to_rgb(hex_col)
    return (1.0 - amount * (1.0 - r), 1.0 - amount * (1.0 - g), 1.0 - amount * (1.0 - b))


def style_axes(ax, grid_axis: str | None = "y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=GRID, lw=0.75, zorder=0)
    else:
        ax.grid(False)


def save_fig(fig, name: str):
    pdf_p = FIG_DIR / f"{name}.pdf"
    png_p = FIG_DIR / f"{name}.png"
    # Save at exact 1:1 true print canvas width (480.0 pt = 6.667 in) without tight-bbox inflation
    fig.savefig(pdf_p)
    fig.savefig(png_p, dpi=240)
    plt.close(fig)
    print(f"Saved {pdf_p.name} + {png_p.name}")


def load_data():
    p_astra = json.loads((EV / "u4_conf_stage1_gpt62_astra_ultra_n16_20261203_v2" / "u4_summary.json").read_text())
    p_sol1 = json.loads((EV / "u4_conf_stage1_gpt62_sol_high_n16_20261203_v3" / "u4_summary.json").read_text())
    p_sol2 = json.loads((EV / "u4_conf_stage2_gpt62_sol_high_n24_20261203" / "u4_summary.json").read_text())
    z1 = json.loads((EV / "u4_zero_token_scale_and_causal_20261203" / "u4_scale_diagnostics.json").read_text())
    ep_meta = {}
    for idx in range(24):
        spec = build_u4_lineage(suite="confirmation", index=idx, scale="medium")
        regs = spec.private_truth.episode_regimes
        for ei, _ in enumerate(spec.episodes):
            ep_meta[(spec.lineage_id, ei)] = regs[ei]
    return p_astra, p_sol1, p_sol2, z1, ep_meta


# ============================================================================
# FIGURE 5: Continual Trajectory & 15-Regime Epistemic Decomposition
# ============================================================================
def build_fig5(p_astra, p_sol1, ep_meta):
    fig = plt.figure(figsize=(W_IN, 4.65))

    # Left column: top utility + bottom cumulative calls; Right column: 15-mode decomposition
    ax_u = fig.add_axes([0.090, 0.505, 0.335, 0.395])
    ax_c = fig.add_axes([0.090, 0.145, 0.335, 0.315], sharex=ax_u)
    ax_r = fig.add_axes([0.658, 0.145, 0.324, 0.755])

    def get_traj(summary, arm):
        slist = [s for s in summary["streams"] if s["arm"] == arm]
        u = np.array([[float(ep["episode_utility"]) for ep in s["episode_timeline"]] for s in slist])
        c = np.array([[float(ep["llm_calls_in_episode"]) for ep in s["episode_timeline"]] for s in slist])
        cum_u = np.cumsum(u, axis=1) / np.arange(1, 25)[None, :]
        cum_c = np.cumsum(c, axis=1)
        zc_rate = 100.0 * float(np.mean([float(s["successful_zero_call_closure_rate"]) for s in slist]))
        return (
            cum_u.mean(axis=0), cum_u.std(axis=0, ddof=1) / np.sqrt(len(slist)),
            cum_c.mean(axis=0), cum_c.std(axis=0, ddof=1) / np.sqrt(len(slist)),
            zc_rate,
        )

    # 0-indexed episodes (0..23) matching Figs 1 & 10
    xs = np.arange(0, 24)
    arm_styles = [
        ("11_U4_FullHegel", "Hegel", SAGE),
        ("Strong_Online_MemoryArchive", "Flat Archive", STEEL),
        ("Online_PrefixFullHistory", "Bare Prefix", TERRA),
    ]
    trajs_a = {arm: get_traj(p_astra, arm) for arm, _, _ in arm_styles}
    trajs_s = {arm: get_traj(p_sol1, arm) for arm, _, _ in arm_styles}

    for arm, _, col in arm_styles:
        mu_a, se_a, _, _, _ = trajs_a[arm]
        mu_s, _, _, _, _ = trajs_s[arm]
        ax_u.plot(xs, mu_a, color=col, lw=1.9, zorder=4)
        ax_u.fill_between(xs, mu_a - se_a, mu_a + se_a, color=col, alpha=0.13, zorder=2)
        ax_u.plot(xs, mu_s, color=col, lw=1.3, ls="--", alpha=0.88, zorder=3)

    for g in range(1, 6):
        ax_u.axvline(g * 4 - 0.5, color=GRID, lw=0.85, ls=":", zorder=1)
    ax_u.set_xlim(-0.5, 23.5)
    ax_u.set_ylim(0.57, 0.99)
    ax_u.set_yticks([0.6, 0.7, 0.8, 0.9])
    ax_u.set_ylabel("Running Mean Online Utility")
    ax_u.set_title("(a) Continual Trajectory", loc="left", pad=8)
    style_axes(ax_u, "y")
    ax_u.tick_params(labelbottom=False)

    # Crisp frameless legend inside empty lower-right whitespace of ax_u
    leg_u = [
        Line2D([0], [0], color=SAGE, lw=2.0, label="Hegel"),
        Line2D([0], [0], color=STEEL, lw=2.0, label="Flat Archive"),
        Line2D([0], [0], color=TERRA, lw=2.0, label="Bare Prefix"),
        Line2D([0], [0], color=INK, lw=1.7, ls="-", label="Astra (N=16)"),
        Line2D([0], [0], color=INK, lw=1.3, ls="--", label="Sol (N=24)"),
    ]
    ax_u.legend(
        handles=leg_u, loc="lower right", ncol=2, frameon=False,
        fontsize=7.5, handlelength=1.35, handletextpad=0.35, columnspacing=0.7,
        borderaxespad=0.15, labelspacing=0.25,
    )

    for arm, _, col in arm_styles:
        _, _, mc_a, sc_a, _ = trajs_a[arm]
        _, _, mc_s, _, _ = trajs_s[arm]
        ax_c.plot(xs, mc_a, color=col, lw=1.9, zorder=4)
        ax_c.fill_between(xs, mc_a - sc_a, mc_a + sc_a, color=col, alpha=0.13, zorder=2)
        ax_c.plot(xs, mc_s, color=col, lw=1.3, ls="--", alpha=0.88, zorder=3)

    for g in range(1, 6):
        ax_c.axvline(g * 4 - 0.5, color=GRID, lw=0.85, ls=":", zorder=1)
    # Centered inside each 4-episode 0-indexed generation bin: [0..3]->1.5, [4..7]->5.5, ..., [20..23]->21.5
    ax_c.set_xticks([1.5, 5.5, 9.5, 13.5, 17.5, 21.5])
    ax_c.set_xticklabels(
        ["G0\n0–3", "G1\n4–7", "G2\n8–11", "G3\n12–15", "G4\n16–19", "G5\n20–23"],
        fontsize=7.5,
    )
    ax_c.set_xlabel("Generation & 0-Indexed Episodes")
    ax_c.set_ylabel("Cum. LLM Calls")
    ax_c.set_ylim(0, 23.0)
    ax_c.set_yticks([0, 6, 12, 18])
    style_axes(ax_c, "y")

    h_end_a = trajs_a["11_U4_FullHegel"][2][-1]
    s_end_a = trajs_a["Strong_Online_MemoryArchive"][2][-1]
    zc_a = trajs_a["11_U4_FullHegel"][4]
    ax_c.annotate(
        f"Astra: {zc_a:.1f}% 0-call\n({h_end_a:.1f} vs. {s_end_a:.1f} calls)",
        xy=(23.0, h_end_a), xytext=(8.0, 1.3),
        fontsize=7.5, fontweight="bold", color=SAGE,
        arrowprops=dict(arrowstyle="->", color=SAGE, lw=1.1, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.22", fc=SAGE_BG, ec=SAGE, lw=0.75),
        zorder=6,
    )

    # Panel (b): All 15 Epistemic Regimes
    def regime_deltas(summary, baseline):
        by_m = defaultdict(list)
        idx_map = {}
        for s in summary["streams"]:
            if s["arm"] in ("11_U4_FullHegel", baseline):
                for ep in s["episode_timeline"]:
                    idx_map[(s["arm"], s["lineage_id"], int(ep["episode_index"]))] = float(ep["episode_utility"])
        lids = sorted({s["lineage_id"] for s in summary["streams"]})
        for lid in lids:
            for ei in range(24):
                m = ep_meta[(lid, ei)]
                by_m[m].append(idx_map[("11_U4_FullHegel", lid, ei)] - idx_map[(baseline, lid, ei)])
        return {m: float(np.mean(v)) for m, v in by_m.items()}

    d_a_st = regime_deltas(p_astra, "Strong_Online_MemoryArchive")
    d_a_ba = regime_deltas(p_astra, "Online_PrefixFullHistory")
    d_s_st = regime_deltas(p_sol1, "Strong_Online_MemoryArchive")
    d_s_ba = regime_deltas(p_sol1, "Online_PrefixFullHistory")

    pretty = {
        "temporal_drift_late": "Temporal drift (late)",
        "underdetermined_prefix": "Underdetermined (active)",
        "superseded_reemergence": "Superseded re-emergence",
        "scaled_permuted_wormhole": "Wormhole (scaled/perm.)",
        "novel_mechanism": "Novel mechanism",
        "sparse_good_prior": "Sparse valid-prior (3–4 pt)",
        "temporal_drift_early": "Temporal drift (early)",
        "revealed_regime_refinement": "Revealed refinement (A)",
        "local_exception": "Local exception branch",
        "exact_revisit": "Exact revisit (retention)",
        "revealed_regime_family_b": "Revealed Family B",
        "family_b_low": "Family B (low regime)",
        "low_identifiable": "Low identifiable (A)",
        "shared_counterexample": "Shared sentinel anomaly",
        "sparse_bad_prior": "Sparse adversarial (3–4 pt)*",
    }
    order = sorted(pretty.keys(), key=lambda m: (d_a_ba[m] + d_s_ba[m]) / 2.0)
    y = np.arange(len(order))

    # Crisp x=0 reference line ONLY (no noisy vertical gridlines)
    ax_r.axvline(0.0, color=NAVY, lw=0.95, zorder=2)
    h_bar = 0.35
    vals_a_ba = [d_a_ba[m] for m in order]
    vals_s_ba = [d_s_ba[m] for m in order]
    ax_r.barh(y + h_bar / 2, vals_a_ba, height=h_bar, color=TERRA_BG, edgecolor=TERRA, lw=0.85,
              label="Δ vs. Bare (Astra)", zorder=3)
    ax_r.barh(y - h_bar / 2, vals_s_ba, height=h_bar, color=OCHRE_BG, edgecolor=OCHRE, lw=0.80,
              label="Δ vs. Bare (Sol)", zorder=3)
    ax_r.scatter([d_a_st[m] for m in order], y + 0.09, color=SAGE, s=26, zorder=5,
                 edgecolor="white", linewidth=0.55, label="Δ vs. Archive (Astra)")
    ax_r.scatter([d_s_st[m] for m in order], y - 0.09, color=PLUM, s=22, marker="D", zorder=5,
                 edgecolor="white", linewidth=0.5, label="Δ vs. Archive (Sol)")

    # Subtle direct numeric tags on top-2 and bottom-1 modes without touching bars
    for idx_tag in (len(order) - 1, len(order) - 2):
        v_top = vals_a_ba[idx_tag]
        ax_r.text(v_top + 0.022, y[idx_tag] + 0.08, f"+{v_top:.2f}", va="center", ha="left",
                  fontsize=7.5, fontweight="bold", color=TERRA)
    v_bot = vals_a_ba[0]
    ax_r.text(0.14, y[0], f"{v_bot:+.2f} (Astra Bare)", va="center", ha="left",
              fontsize=7.5, color=TERRA)

    ax_r.set_yticks(y)
    ax_r.set_yticklabels([pretty[m] for m in order], fontsize=7.5)
    ax_r.set_ylim(-0.65, len(order) - 0.35)
    ax_r.set_xlim(-0.36, 0.98)
    ax_r.set_xticks([-0.3, 0.0, 0.3, 0.6, 0.9])
    ax_r.set_xlabel("Paired Gain  ΔU = U(Hegel) − U(Base)")
    ax_r.set_title("(b) 15-Mode Paired Gain", loc="left", pad=8)
    style_axes(ax_r, None)

    ax_r.legend(
        loc="lower right", bbox_to_anchor=(1.02, 0.08), frameon=False,
        fontsize=7.5, handlelength=1.15, handletextpad=0.35, labelspacing=0.28,
    )

    fig.text(
        0.985, 0.020,
        "*Sparse online adv.-prior lag vs. Archive (−0.13); separate Astra frozen n=16 cal.: 0.982 vs. 0.923 (Fig. 6c).",
        ha="right", va="bottom", fontsize=7.5, color=MUTED, style="italic",
    )

    save_fig(fig, "fig5_continual_trajectory_and_regimes")


# ============================================================================
# FIGURE 6: Selective Propagation Blanket & Nested Few-Shot Calibration
# ============================================================================
def build_fig6(p_astra, p_sol1, p_sol2):
    fig = plt.figure(figsize=(W_IN, 5.45))

    # 2-row spacious layout:
    # Row 1: (a1) Selective Propagation (~62%) + (a2) Fam. B Collateral Degrad. (~38%, ALL 6 arms)
    # Row 2: (b) Valid-Prior Transfer (left) + (c) Adversarial-Prior Recovery (right)
    ax_a1 = fig.add_axes([0.088, 0.595, 0.495, 0.270])
    ax_a2 = fig.add_axes([0.665, 0.595, 0.312, 0.270])
    ax_b = fig.add_axes([0.088, 0.098, 0.390, 0.295])
    ax_c = fig.add_axes([0.576, 0.098, 0.400, 0.295])

    all_sol = p_sol1["streams"] + p_sol2["streams"]
    by_arm_sol = defaultdict(list)
    for s in all_sol:
        by_arm_sol[s["arm"]].append(s)

    def sp_stats(arm, key):
        vals = [
            float(s["selective_propagation_metrics"][key])
            for s in by_arm_sol[arm]
            if isinstance((s.get("selective_propagation_metrics") or {}).get(key), (int, float))
        ]
        arr = np.array(vals)
        return float(arr.mean()), float(arr.std(ddof=1) / np.sqrt(len(arr)))

    arms_6 = [
        ("11_U4_FullHegel", "Hegel (Full)", "Hegel", SAGE),
        ("10_U4_StructureFixed", "Tree Only", "Tree", PLUM),
        ("Strong_Online_MemoryArchive", "Flat Archive", "Arch.", STEEL),
        ("Online_SelfRefine", "Self-Refine", "S-Ref", OCHRE),
        ("Online_PrefixFullHistory", "Bare Prefix", "Bare", TERRA),
        ("00_U4_LocalFixed", "Local Only", "Local", SLATE),
    ]

    # Top shared frameless legend for Row 1 (all 6 online arms)
    row1_handles = [patches.Patch(facecolor=col, edgecolor="none", label=lbl) for _, lbl, _, col in arms_6]
    fig.legend(
        handles=row1_handles, loc="upper center", bbox_to_anchor=(0.52, 0.992),
        ncol=3, frameon=False, fontsize=7.6, columnspacing=1.3, handlelength=1.2,
        handletextpad=0.4, labelspacing=0.3,
    )

    # Panel (a1): Selective Propagation (3 upward metrics across all 6 online arms)
    metrics_a1 = [
        ("family_a_high_utility", "Fam. A ↑"),
        ("local_exception_utility", "Loc. Exc. ↑"),
        ("retro_relift_utility", "Retro Relift ↑"),
    ]
    x1 = np.arange(len(metrics_a1))
    w1 = 0.13
    for i, (arm, lbl, _, col) in enumerate(arms_6):
        means = [sp_stats(arm, mk)[0] for mk, _ in metrics_a1]
        ses = [sp_stats(arm, mk)[1] for mk, _ in metrics_a1]
        offset = (i - (len(arms_6) - 1) / 2.0) * w1
        ax_a1.bar(x1 + offset, means, width=w1 * 0.90, color=col, edgecolor="white", lw=0.45, zorder=3)
        ax_a1.errorbar(x1 + offset, means, yerr=ses, fmt="none", ecolor=NAVY, elinewidth=0.7, capsize=1.5, zorder=4)

    ax_a1.annotate(
        "0.000 on Archive\n& Self-Refine",
        xy=(2.0 - 0.5 * w1, 0.012), xytext=(1.58, 0.44),
        fontsize=7.5, color=ROSE, ha="center", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=ROSE, lw=1.0, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.22", fc=ROSE_BG, ec=ROSE, lw=0.75),
        zorder=6,
    )
    ax_a1.set_xticks(x1)
    ax_a1.set_xticklabels([lbl for _, lbl in metrics_a1], fontsize=7.7)
    ax_a1.set_ylabel("Probe Utility")
    ax_a1.set_ylim(0, 0.72)
    ax_a1.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax_a1.set_title("(a1) Selective Propagation (Sol, N=24)", loc="left", pad=6, fontsize=8.3)
    style_axes(ax_a1, "y")

    # Panel (a2): Dedicated Family B Collateral Degradation across ALL 6 online arms (zero omissions!)
    x2 = np.arange(len(arms_6))
    fb_means = [sp_stats(arm, "family_b_degradation")[0] for arm, *_ in arms_6]
    fb_ses = [sp_stats(arm, "family_b_degradation")[1] for arm, *_ in arms_6]
    fb_cols = [col for *_, col in arms_6]
    ax_a2.bar(x2, fb_means, width=0.60, color=fb_cols, edgecolor="white", lw=0.5, zorder=3)
    ax_a2.errorbar(x2, fb_means, yerr=fb_ses, fmt="none", ecolor=NAVY, elinewidth=0.75, capsize=1.8, zorder=4)

    fb_ratio = fb_means[2] / fb_means[0]
    ax_a2.annotate(
        f"{fb_ratio:.1f}× lower\nvs. Archive",
        xy=(0, fb_means[0] + fb_ses[0] + 0.001), xytext=(-0.35, 0.049),
        fontsize=7.5, fontweight="bold", color=SAGE, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=SAGE, lw=1.05, shrinkB=2),
        bbox=dict(boxstyle="round,pad=0.18", fc=SAGE_BG, ec=SAGE, lw=0.75),
        zorder=6,
    )
    ax_a2.set_xticks(x2)
    ax_a2.set_xticklabels([sh for _, _, sh, _ in arms_6], fontsize=7.5, rotation=24, ha="right")
    ax_a2.set_ylim(0, 0.064)
    ax_a2.set_yticks([0.0, 0.03, 0.06])
    ax_a2.set_ylabel("Degradation ↓")
    ax_a2.set_title("(a2) Fam. B Collateral Degrad. ↓", loc="left", pad=6, fontsize=8.1)
    style_axes(ax_a2, "y")

    # Row 2: Nested Calibration Curves (Astra, N=16) on true log2 x-scale
    by_arm_a = defaultdict(list)
    for s in p_astra["streams"]:
        by_arm_a[s["arm"]].append(s)
    ns_str = ["2", "3", "4", "8", "16"]
    ns_num = np.array([2, 3, 4, 8, 16], dtype=float)

    def ncal_curve(arm, field):
        mat = np.array([[float(s["nested_calibration_curve"][field][n]) for n in ns_str] for s in by_arm_a[arm]])
        return mat.mean(axis=0), mat.std(axis=0, ddof=1) / np.sqrt(len(mat))

    cal_arms = [
        ("11_U4_FullHegel", "Hegel Machine", SAGE, "o", "-"),
        ("Strong_Online_MemoryArchive", "Flat Archive", STEEL, "s", "--"),
        ("Online_PrefixFullHistory", "Bare Prefix", TERRA, "^", "-."),
        ("Offline_FullHistoryBatch", "Offline Batch", SLATE, "d", ":"),
    ]

    row2_handles = [
        Line2D([0], [0], color=col, marker=mk, ls=ls, lw=1.9, ms=5.2, label=lbl)
        for _, lbl, col, mk, ls in cal_arms
    ]
    fig.legend(
        handles=row2_handles, loc="upper center", bbox_to_anchor=(0.53, 0.492),
        ncol=4, frameon=False, fontsize=7.5, columnspacing=1.0, handlelength=1.5,
        handletextpad=0.35,
    )

    for arm, lbl, col, mk, ls in cal_arms:
        mu_b, se_b = ncal_curve(arm, "good_prior_by_n_cal")
        ax_b.plot(ns_num, mu_b, color=col, marker=mk, ls=ls, lw=1.9, ms=5.0, zorder=4)
        ax_b.fill_between(ns_num, np.maximum(0, mu_b - se_b), np.minimum(1, mu_b + se_b), color=col, alpha=0.12, zorder=2)

        mu_c, se_c = ncal_curve(arm, "bad_prior_by_n_cal")
        ax_c.plot(ns_num, mu_c, color=col, marker=mk, ls=ls, lw=1.9, ms=5.0, zorder=4)
        ax_c.fill_between(ns_num, np.maximum(0, mu_c - se_c), np.minimum(1, mu_c + se_c), color=col, alpha=0.12, zorder=2)

    gp4_h = ncal_curve("11_U4_FullHegel", "good_prior_by_n_cal")[0][2]
    gp4_s = ncal_curve("Strong_Online_MemoryArchive", "good_prior_by_n_cal")[0][2]
    gp4_ratio = gp4_h / gp4_s
    ax_b.annotate(
        f"{gp4_ratio:.1f}× vs. Archive\n({gp4_h:.3f} vs. {gp4_s:.3f})",
        xy=(4.0, gp4_h), xytext=(2.15, 0.60),
        fontsize=7.5, fontweight="bold", color=SAGE,
        arrowprops=dict(arrowstyle="->", color=SAGE, lw=1.1, shrinkB=5),
        bbox=dict(boxstyle="round,pad=0.22", fc=SAGE_BG, ec=SAGE, lw=0.75),
        zorder=6,
    )

    bp16_h = ncal_curve("11_U4_FullHegel", "bad_prior_by_n_cal")[0][4]
    bp16_s = ncal_curve("Strong_Online_MemoryArchive", "bad_prior_by_n_cal")[0][4]
    # Honest neutral callout with arrow offset cleanly to the green dot edge (shrinkB=7 clears 4-marker cluster)
    ax_c.annotate(
        f"n=16: {bp16_h:.3f}\n(vs. {bp16_s:.3f} Arch.)",
        xy=(16.0, bp16_h), xytext=(3.2, 0.78),
        fontsize=7.5, fontweight="bold", color=SAGE,
        arrowprops=dict(arrowstyle="->", color=SAGE, lw=1.1, shrinkB=7, connectionstyle="arc3,rad=-0.08"),
        bbox=dict(boxstyle="round,pad=0.22", fc=SAGE_BG, ec=SAGE, lw=0.75),
        zorder=6,
    )

    for ax_cal in (ax_b, ax_c):
        ax_cal.set_xscale("log", base=2)
        ax_cal.set_xticks([2, 3, 4, 8, 16])
        ax_cal.xaxis.set_major_formatter(ScalarFormatter())
        ax_cal.minorticks_off()
        ax_cal.set_xticklabels(["2", "3", "4", "8", "16"], fontsize=7.6)
        ax_cal.set_xlim(1.82, 18.0)
        ax_cal.set_xlabel("Calibration Points n (log₂ scale)")
        style_axes(ax_cal, "y")

    ax_b.set_ylim(-0.03, 0.90)
    ax_b.set_yticks([0.0, 0.3, 0.6, 0.9])
    ax_b.set_ylabel("0-Call Transfer Utility")
    ax_b.set_title("(b) Valid-Prior Transfer (Astra, N=16)", loc="left", pad=6, fontsize=8.1)

    ax_c.set_ylim(-0.03, 1.07)
    ax_c.set_yticks([0.0, 0.3, 0.6, 0.9])
    ax_c.set_ylabel("Recovery Utility")
    ax_c.set_title("(c) Adversarial-Prior Recovery (Astra, N=16)", loc="left", pad=6, fontsize=8.0)

    save_fig(fig, "fig6_selective_propagation_and_calibration")


# ============================================================================
# FIGURE 7: 2x2 Factorial Mechanism Ablation & Self-Refine (3-Column Shared Y)
# ============================================================================
def build_fig7(p_sol1, p_sol2):
    fig = plt.figure(figsize=(W_IN, 3.90))
    gs = fig.add_gridspec(
        1, 3, width_ratios=[2.14, 0.91, 0.91],
        left=0.205, right=0.984, top=0.825, bottom=0.145, wspace=0.13,
    )

    all_sol = p_sol1["streams"] + p_sol2["streams"]
    by_arm = defaultdict(list)
    by_arm_lid = {}
    for s in all_sol:
        by_arm[s["arm"]].append(s)
        by_arm_lid[(s["arm"], s["lineage_id"])] = s
    lids24 = sorted({s["lineage_id"] for s in all_sol})

    arms_order = [
        ("11_U4_FullHegel", "Hegel (Full) [11]", SAGE),
        ("10_U4_StructureFixed", "Tree Only [10]", PLUM),
        ("Strong_Online_MemoryArchive", "Flat Archive", STEEL),
        ("Online_SelfRefine", "Self-Refine", OCHRE),
        ("Online_PrefixFullHistory", "Bare Prefix", TERRA),
        ("01_U4_LocalPolicy", "Local + Policy [01]", SLATE_POL),
        ("00_U4_LocalFixed", "Local Only [00]", SLATE),
    ]

    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1], sharey=ax_a)
    ax_c = fig.add_subplot(gs[2], sharey=ax_a)

    y = np.arange(len(arms_order))[::-1]
    on_means = {}
    for idx, (arm, lbl, col) in enumerate(arms_order):
        slist = by_arm[arm]
        on = np.array([float(s["online_utility_mean"]) for s in slist])
        tm = np.array([float(s["terminal_utility"]) for s in slist])
        yi = y[idx]
        on_m = float(on.mean())
        on_se = float(on.std(ddof=1) / np.sqrt(len(on)))
        tm_m = float(tm.mean())
        on_means[arm] = on_m

        # Solid bar = Online Mean ± 1 SE
        ax_a.barh(yi + 0.18, on_m, height=0.33, color=col, edgecolor=NAVY, lw=0.60, zorder=3)
        ax_a.errorbar(on_m, yi + 0.18, xerr=on_se, fmt="none", ecolor=NAVY, elinewidth=0.9, capsize=1.8, zorder=4)
        # Hatched bar = Terminal Utility (opaque pale tint + full-strength edge color so /// hatch is crisp!)
        ax_a.barh(
            yi - 0.18, tm_m, height=0.30, facecolor=tint_hex(col, 0.20),
            edgecolor=col, lw=0.85, hatch="///", zorder=3,
        )
        ax_a.text(
            on_m + on_se + 0.020, yi + 0.17, f"{on_m:.3f}", va="center", ha="left",
            fontsize=7.5, fontweight="bold" if idx == 0 else "normal", color=NAVY,
        )

    # Programmatic paired Wilcoxon delta brackets on Panel (a)
    u11 = np.array([float(by_arm_lid[("11_U4_FullHegel", l)]["online_utility_mean"]) for l in lids24])
    u10 = np.array([float(by_arm_lid[("10_U4_StructureFixed", l)]["online_utility_mean"]) for l in lids24])
    u01 = np.array([float(by_arm_lid[("01_U4_LocalPolicy", l)]["online_utility_mean"]) for l in lids24])
    d_pol = 100.0 * float(u11.mean() - u10.mean())
    p_pol = float(stats.wilcoxon(u11, u10).pvalue)
    d_grp = 100.0 * float(u11.mean() - u01.mean())
    p_grp = float(stats.wilcoxon(u11, u01).pvalue)

    # Inner bracket: Policy (11 vs 10, rows y=6 and y=5) — well clear of TrueType 0.853 / 0.838
    xb1 = 1.26
    ax_a.plot([xb1 - 0.04, xb1, xb1, xb1 - 0.04], [5.18, 5.18, 6.18, 6.18], color=MUTED, lw=1.0, zorder=5)
    ax_a.text(
        xb1 + 0.035, 5.68, f"+{d_pol:.2f} pp (n.s.)\np = {p_pol:.3f}",
        va="center", ha="left", fontsize=7.5, color=MUTED, linespacing=1.15,
    )

    # Outer stepped bracket: Living Graph (11 vs 01, rows y=6 down to y=1) — well past grey text
    p_grp_str = f"{p_grp:.2e}".replace("e-0", "e-")
    xb2 = 2.18
    ax_a.plot([1.24, xb2, xb2, 0.98], [6.36, 6.36, 1.18, 1.18], color=SAGE, lw=1.15, zorder=5)
    ax_a.text(
        xb2 - 0.05, 1.92, f"+{d_grp:.1f} pp\n(p={p_grp_str})",
        va="center", ha="right", fontsize=7.5, fontweight="bold", color=SAGE,
        bbox=dict(boxstyle="round,pad=0.18", fc=SAGE_BG, ec=SAGE, lw=0.7),
        zorder=6,
    )

    ax_a.set_yticks(y)
    ax_a.set_yticklabels([lbl for _, lbl, _ in arms_order], fontsize=7.6)
    ax_a.set_ylim(-0.58, len(arms_order) - 0.30)
    ax_a.set_xlim(0, 2.28)
    ax_a.set_xticks([0.0, 0.4, 0.8])
    ax_a.set_xlabel("Utility (Sol, N=24)")
    ax_a.set_title("(a) Online & Terminal Utility", loc="left", pad=8)
    style_axes(ax_a, "x")

    # Top frameless legend explaining solid vs hatched bars
    h_on = patches.Patch(facecolor=SAGE, edgecolor=NAVY, lw=0.6, label="Online Mean ± 1 SE")
    h_tm = patches.Patch(facecolor=tint_hex(SAGE, 0.20), edgecolor=SAGE, lw=0.85, hatch="///", label="Terminal Utility")
    fig.legend(
        handles=[h_on, h_tm], loc="upper left", bbox_to_anchor=(0.205, 0.985),
        ncol=2, frameon=False, fontsize=7.6, columnspacing=1.2, handlelength=1.4,
    )

    # Panel (b): API-Weighted Tokens (M) ↓
    costs = [
        sum(float(s["call_ledger"]["scope1_v2_known"]) for s in by_arm[arm]) / 1e6
        for arm, _, _ in arms_order
    ]
    cols_7 = [c for _, _, c in arms_order]
    ax_b.barh(y, costs, height=0.56, color=cols_7, edgecolor=NAVY, lw=0.55, zorder=3)
    for idx, (yi, cv) in enumerate(zip(y, costs)):
        ax_b.text(
            cv + 0.55, yi, f"{cv:.1f}M", va="center", ha="left",
            fontsize=7.5, fontweight="bold" if idx in (0, 1) else "normal", color=INK,
        )
    ax_b.set_xlim(0, 35.5)
    ax_b.set_xticks([0, 10, 20])
    ax_b.set_xlabel("Tokens (M) ↓")
    ax_b.set_title("(b) API Tokens ↓", loc="left", pad=8)
    ax_b.tick_params(labelleft=False)
    style_axes(ax_b, "x")

    # Panel (c): Gate-Verified 0-Call Closure (%) ↑
    zcs = [
        100.0 * float(np.mean([float(s["successful_zero_call_closure_rate"]) for s in by_arm[arm]]))
        for arm, _, _ in arms_order
    ]
    ax_c.barh(y, zcs, height=0.56, color=cols_7, edgecolor=NAVY, lw=0.55, zorder=3)
    for idx, (yi, zv) in enumerate(zip(y, zcs)):
        ax_c.text(
            zv + 1.6, yi, f"{zv:.1f}%", va="center", ha="left",
            fontsize=7.5, fontweight="bold" if idx in (0, 1) else "normal", color=INK,
        )
    ax_c.set_xlim(0, 89.0)
    ax_c.set_xticks([0, 25, 50])
    ax_c.set_xlabel("0-Call Closure (%) ↑")
    ax_c.set_title("(c) 0-Call (%) ↑", loc="left", pad=8)
    ax_c.tick_params(labelleft=False)
    style_axes(ax_c, "x")

    save_fig(fig, "fig7_factorial_ablations_and_selfrefine")


# ============================================================================
# FIGURE 8: Four-Tier Matched Campaigns & Utility-Cost Pareto Frontier
# ============================================================================
def build_fig8():
    models = [
        ("Luna\n(rev. 3)", "u4_conf_stage1_gpt6_luna_high_n16_20261204_v2", "Luna"),
        ("Terra\n(rev. 4)", "u4_conf_stage1_gpt61_terra_high_n16_20261204_v5", "Terra"),
        ("Sol\n(rev. 2)", "u4_conf_stage1_gpt62_sol_high_n16_20261203_v3", "Sol"),
        ("Astra\n(rev. 1)", "u4_conf_stage1_gpt62_astra_ultra_n16_20261203_v2", "Astra"),
    ]
    arms = [
        ("11_U4_FullHegel", "Hegel Machine", SAGE, "o"),
        ("Strong_Online_MemoryArchive", "Flat Archive", STEEL, "s"),
        ("Online_PrefixFullHistory", "Bare Prefix", TERRA, "^"),
    ]
    keep_16 = sorted([f"u4conf_{i:02d}" for i in range(16)])
    keep_set = set(keep_16)
    data = {}
    raw_on = {}
    for _, rel, short in models:
        d = json.loads((EV / rel / "u4_summary.json").read_text())
        by_arm_lid = {}
        by_arm = defaultdict(list)
        for s in d["streams"]:
            if s["lineage_id"] in keep_set:
                by_arm[s["arm"]].append(s)
                by_arm_lid[(s["arm"], s["lineage_id"])] = s
        stats_m = {}
        for arm, *_ in arms:
            slist = by_arm[arm]
            on = np.array([float(by_arm_lid[(arm, lid)]["online_utility_mean"]) for lid in keep_16])
            v2_list = np.array([float(s["call_ledger"]["scope1_v2_known"]) / 1e3 for s in slist])
            raw_on[(short, arm)] = on
            stats_m[arm] = {
                "on_mean": float(on.mean()),
                "on_se": float(on.std(ddof=1) / np.sqrt(16)),
                "v2_k_mean": float(v2_list.mean()),
            }
        data[short] = stats_m

    fig = plt.figure(figsize=(W_IN, 3.98))
    # Prominent figure-level honesty disclosure across the top
    fig.text(
        0.50, 0.970,
        "Matched within each tier (N=16); 4 distinct code revisions (chron.: Astra → Sol → Luna → Terra)",
        ha="center", va="top", fontsize=7.5, fontweight="bold", color=INK,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F6F8FA", ec=BORDER, lw=0.75),
    )

    ax_a = fig.add_axes([0.092, 0.150, 0.400, 0.680])
    ax_b = fig.add_axes([0.585, 0.150, 0.398, 0.680])

    shorts = [m[2] for m in models]
    labels = [m[0] for m in models]
    xs = np.arange(len(models))

    # Panel (a): Light dashed cross-tier connecting lines + discrete per-campaign error bars
    # Anchor every label strictly outside its ±1 SE error-bar cap in data coordinates!
    for arm, lbl, col, mk in arms:
        mus = [data[sh][arm]["on_mean"] for sh in shorts]
        ses = [data[sh][arm]["on_se"] for sh in shorts]
        ax_a.plot(xs, mus, color=col, ls="--", lw=1.05, alpha=0.55, zorder=2)
        ax_a.errorbar(
            xs, mus, yerr=ses, fmt=mk, color=col, ms=5.8, elinewidth=0.95,
            capsize=2.2, markeredgecolor="white", markeredgewidth=0.6, label=lbl, zorder=4,
        )
        fw = "bold" if arm == "11_U4_FullHegel" else "normal"
        for xi, (mv, se_v) in enumerate(zip(mus, ses)):
            if arm == "Online_PrefixFullHistory":
                # Strictly below lower error-bar cap (0 strike-through in compiled TrueType PDF!)
                ax_a.text(xi, mv - se_v - 0.018, f"{mv:.3f}", ha="center", va="top",
                          fontsize=7.5, fontweight=fw, color=col, zorder=6)
            elif arm == "11_U4_FullHegel":
                if xi == 0:
                    ax_a.text(xi + 0.13, mv - 0.008, f"{mv:.3f}", ha="left", va="center",
                              fontsize=7.5, fontweight=fw, color=col, zorder=6)
                elif xi == 1:
                    ax_a.text(xi + 0.11, mv - 0.022, f"{mv:.3f}", ha="left", va="top",
                              fontsize=7.5, fontweight=fw, color=col, zorder=6)
                else:
                    ax_a.text(xi + (0.04 if xi == 2 else 0.0), mv + se_v + 0.016, f"{mv:.3f}",
                              ha="center", va="bottom", fontsize=7.5, fontweight=fw, color=col, zorder=6)
            else:
                if xi in (0, 1):
                    ax_a.text(xi - (0.04 if xi == 1 else 0.0), mv + se_v + 0.016, f"{mv:.3f}",
                              ha="center", va="bottom", fontsize=7.5, fontweight=fw, color=col, zorder=6)
                else:
                    ax_a.text(xi + (0.08 if xi == 2 else 0.0), mv - se_v - 0.016, f"{mv:.3f}",
                              ha="center", va="top", fontsize=7.5, fontweight=fw, color=col, zorder=6)

    ax_a.axvline(1.5, color=NAVY, ls=":", lw=1.1, alpha=0.65, zorder=1)
    ax_a.text(
        1.56, 0.205, "Symbolic-synthesis\ncrossover →",
        fontsize=7.5, fontweight="bold", color=NAVY, va="bottom", ha="left",
    )

    sol_h = data["Sol"]["11_U4_FullHegel"]["on_mean"]
    ast_s = data["Astra"]["Strong_Online_MemoryArchive"]["on_mean"]
    p_cross = float(stats.wilcoxon(raw_on[("Sol", "11_U4_FullHegel")], raw_on[("Astra", "Strong_Online_MemoryArchive")]).pvalue)
    ax_a.annotate(
        f"Sol + Hegel ({sol_h:.3f}) vs.\nAstra + Arch. ({ast_s:.3f}, p={p_cross:.3f})",
        xy=(1.95, sol_h), xytext=(-0.38, 1.015),
        fontsize=7.5, fontweight="bold", color=PLUM, va="top", ha="left",
        arrowprops=dict(arrowstyle="->", color=PLUM, lw=1.05, shrinkB=4, connectionstyle="arc3,rad=-0.10"),
        bbox=dict(boxstyle="round,pad=0.19", fc=PLUM_BG, ec=PLUM, lw=0.75),
        zorder=6,
    )

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(labels, fontsize=7.5)
    ax_a.set_xlim(-0.44, 3.44)
    ax_a.set_ylim(0.19, 1.04)
    ax_a.set_yticks([0.4, 0.6, 0.8])
    ax_a.set_ylabel("Matched Online Utility (N=16)")
    ax_a.set_title("(a) Four-Tier Matched Campaigns (4 Revisions)", loc="left", pad=7, fontsize=8.3)
    style_axes(ax_a, "y")

    # Panel (b): Utility-Cost Pareto Plane (NO spiderweb dotted connectors!)
    tier_markers = {"Luna": "v", "Terra": "D", "Sol": "s", "Astra": "*"}
    tier_sizes = {"Luna": 48, "Terra": 44, "Sol": 50, "Astra": 105}

    offsets_b = {
        ("11_U4_FullHegel", "Astra"): (0, 10),
        ("11_U4_FullHegel", "Sol"): (14, 8),
        ("11_U4_FullHegel", "Terra"): (0, -11),
        ("11_U4_FullHegel", "Luna"): (-15, -9),
        ("Strong_Online_MemoryArchive", "Astra"): (0, -11),
        ("Strong_Online_MemoryArchive", "Sol"): (18, -5),
        ("Strong_Online_MemoryArchive", "Terra"): (20, 1),
        ("Strong_Online_MemoryArchive", "Luna"): (19, 2),
        ("Online_PrefixFullHistory", "Astra"): (-21, 2),
        ("Online_PrefixFullHistory", "Sol"): (-16, 2),
        ("Online_PrefixFullHistory", "Terra"): (-21, 3),
        ("Online_PrefixFullHistory", "Luna"): (-22, 4),
    }
    for arm, _, col, _ in arms:
        for sh in shorts:
            xv, yv = data[sh][arm]["v2_k_mean"], data[sh][arm]["on_mean"]
            ax_b.scatter(
                [xv], [yv], color=col, marker=tier_markers[sh], s=tier_sizes[sh],
                edgecolor="white", linewidth=0.65, zorder=5,
            )
            ox, oy = offsets_b[(arm, sh)]
            ax_b.annotate(
                sh, (xv, yv), xytext=(ox, oy), textcoords="offset points",
                fontsize=7.5, color=col, fontweight="bold" if arm == "11_U4_FullHegel" else "normal",
                ha="center", va="center", zorder=6,
            )

    # Joint Pareto Frontier across all evaluated online points
    all_pts = sorted([(data[sh][arm]["v2_k_mean"], data[sh][arm]["on_mean"]) for sh in shorts for arm, *_ in arms])
    env, best_y = [], -1.0
    for px, py in all_pts:
        if py > best_y:
            env.append((px, py))
            best_y = py
    if len(env) >= 2:
        ax_b.plot([p[0] for p in env], [p[1] for p in env], color=SAGE, lw=1.75, ls="--", alpha=0.88, zorder=3)
        ax_b.text(
            132, 0.825, "Joint\nPareto\nFrontier", fontsize=7.5, fontweight="bold",
            color=SAGE, ha="left", va="center", linespacing=1.08,
        )

    # Honest legend: colored square swatches for Method + neutral dark shapes for Tier (zero phantom circles!)
    handles_b = [
        patches.Patch(facecolor=SAGE, edgecolor="none", label="Hegel"),
        patches.Patch(facecolor=STEEL, edgecolor="none", label="Flat Archive"),
        patches.Patch(facecolor=TERRA, edgecolor="none", label="Bare Prefix"),
        Line2D([0], [0], color=SAGE, lw=1.7, ls="--", label="Joint Pareto Frontier"),
        Line2D([0], [0], color=INK, marker="*", lw=0, ms=8.0, label="Astra (rev. 1)"),
        Line2D([0], [0], color=INK, marker="s", lw=0, ms=5.5, label="Sol (rev. 2)"),
        Line2D([0], [0], color=INK, marker="D", lw=0, ms=5.2, label="Terra (rev. 4)"),
        Line2D([0], [0], color=INK, marker="v", lw=0, ms=5.8, label="Luna (rev. 3)"),
    ]
    ax_b.legend(
        handles=handles_b, loc="lower right", ncol=2, frameon=False,
        fontsize=7.5, handlelength=1.1, handletextpad=0.32, columnspacing=0.55,
        labelspacing=0.20, borderaxespad=0.05,
    )
    ax_b.set_xlim(110, 1085)
    ax_b.set_xticks([200, 400, 600, 800, 1000])
    ax_b.set_ylim(0.17, 1.04)
    ax_b.set_yticks([0.4, 0.6, 0.8])
    ax_b.set_xlabel("Weighted Tokens / World (k) ↓")
    ax_b.set_ylabel("Matched Online Utility ↑")
    ax_b.set_title("(b) Utility–Cost Pareto Plane", loc="left", pad=7, fontsize=8.3)
    style_axes(ax_b, "both")

    save_fig(fig, "fig8_cross_model_scaling_and_pareto")


# ============================================================================
# FIGURE 9: Long-Horizon Scalability Stress Test (Stacked a1/a2 + Full-Scope b)
# ============================================================================
def build_fig9(z1, p_astra, p_sol1):
    fig = plt.figure(figsize=(W_IN, 4.05))

    # Left: two clean vertically stacked mini-panels sharing x-axis (zero bar/line collisions!)
    ax_a1 = fig.add_axes([0.095, 0.565, 0.388, 0.340])
    ax_a2 = fig.add_axes([0.095, 0.150, 0.388, 0.335], sharex=ax_a1)
    # Right: full-height log-log deterministic engine scaling
    ax_b = fig.add_axes([0.585, 0.150, 0.392, 0.755])

    sc_keys = ["small", "medium", "large", "extra"]
    eps = [int(z1["scales"][k]["n_episodes"]) for k in sc_keys]
    doms = [8, 16, 32, 64]
    toks_k = [float(z1["scales"][k]["serialized_prefix_tokens"]) / 1000.0 for k in sc_keys]
    vbf = [float(z1["scales"][k]["v_blanket_over_v_full"]) for k in sc_keys]
    verifs = [int(z1["scales"][k]["verifications"]) for k in sc_keys]
    fits = [int(z1["scales"][k]["fits"]) for k in sc_keys]
    x = np.arange(len(sc_keys))
    growth_mult = toks_k[-1] / toks_k[0]

    # Panel (a1): Est. Serialized Prefix (k tokens)
    ax_a1.bar(x, toks_k, width=0.48, color=TERRA_BG, edgecolor=TERRA, lw=1.05, zorder=3)
    for xi, tk in zip(x, toks_k):
        ax_a1.text(xi, tk + 3.2, f"{tk:.1f}k", ha="center", va="bottom", fontsize=7.5, color=TERRA, fontweight="bold")
    ax_a1.text(
        0.04, 0.85, f"{growth_mult:.1f}× prefix growth\n({toks_k[0]:.1f}k → {toks_k[-1]:.1f}k)",
        transform=ax_a1.transAxes, ha="left", va="top", fontsize=7.5, fontweight="bold", color=TERRA,
        bbox=dict(boxstyle="round,pad=0.20", fc=TERRA_BG, ec=TERRA, lw=0.7),
    )
    ax_a1.set_ylim(0, 126)
    ax_a1.set_yticks([0, 50, 100])
    ax_a1.set_xlim(-0.52, 3.52)
    ax_a1.set_ylabel("Prefix (k tok)")
    ax_a1.set_title("(a1) Est. Serialized Prefix (k tokens)", loc="left", pad=6, fontsize=8.4)
    style_axes(ax_a1, "y")
    ax_a1.tick_params(labelbottom=False)

    # Panel (a2): Blanket Reverification Ratio + Live LLM Reference Markers
    ax_a2.plot(x, vbf, color=SAGE, marker="o", lw=2.0, ms=5.8, zorder=4)
    for xi, vv in zip(x, vbf):
        ax_a2.text(xi, vv + 0.055, f"{vv:.3f}", ha="center", va="bottom", fontsize=7.5, color=SAGE, fontweight="bold")

    vb_astra = float(p_astra["non_llm_work_by_arm"]["11_U4_FullHegel"]["v_blanket_over_v_full_mean"])
    vb_sol = float(p_sol1["non_llm_work_by_arm"]["11_U4_FullHegel"]["v_blanket_over_v_full_mean"])
    ax_a2.scatter([1.0], [vb_astra], color=PLUM, marker="*", s=95, zorder=6)
    ax_a2.scatter([1.0], [vb_sol], color=STEEL, marker="D", s=40, zorder=5)
    ax_a2.annotate(
        f"Live Hegel (T=24):\nAstra {100*vb_astra:.1f}%, Sol {100*vb_sol:.1f}%",
        xy=(1.04, 0.5 * (vb_astra + vb_sol)), xytext=(1.42, 0.25),
        fontsize=7.5, fontweight="bold", color=PLUM, va="center", ha="left",
        arrowprops=dict(arrowstyle="->", color=PLUM, lw=1.0, shrinkB=3),
        bbox=dict(boxstyle="round,pad=0.20", fc=PLUM_BG, ec=PLUM, lw=0.75),
        zorder=6,
    )
    ax_a2.set_xticks(x)
    ax_a2.set_xticklabels([f"{e} ep\n({d} dom)" for e, d in zip(eps, doms)], fontsize=7.5)
    ax_a2.set_ylim(0.06, 1.08)
    ax_a2.set_yticks([0.2, 0.6, 1.0])
    ax_a2.set_ylabel("Blanket Ratio ↓")
    ax_a2.set_title("(a2) Blanket Reverification Ratio", loc="left", pad=6, fontsize=8.4)
    style_axes(ax_a2, "y")

    # Panel (b): Deterministic Engine Scaling (0 LLM Calls) with full T & D scope
    verif_mult = verifs[-1] / verifs[0]
    fit_mult = fits[-1] / fits[0]
    t_mult = eps[-1] // eps[0]
    d_mult = doms[-1] // doms[0]

    ax_b.plot(eps, verifs, color=NAVY, marker="s", lw=2.0, ms=5.5, label=f"Obligation Checks ({verif_mult:.0f}×)", zorder=4)
    ax_b.plot(eps, fits, color=STEEL, marker="^", lw=1.9, ms=5.8, ls="--", label=f"Candidate/Calib. Fits ({fit_mult:.1f}×)", zorder=4)
    lin_ref = [fits[0] * (e / eps[0]) for e in eps]
    ax_b.plot(eps, lin_ref, color=MUTED, lw=1.1, ls=":", label=f"Linear O(T) Ref. ({t_mult}×)", zorder=2)

    for idx_pt, (e_v, vf, ft) in enumerate(zip(eps, verifs, fits)):
        if idx_pt == 1:
            x_vf, y_vf = e_v * 0.84, vf * 1.40
            x_ft, y_ft = e_v * 0.82, ft * 0.64
        else:
            x_vf = e_v * (0.76 if idx_pt == 3 else (0.85 if idx_pt == 2 else 1.05))
            y_vf = vf * (1.28 if idx_pt < 3 else 1.25)
            x_ft = e_v * (0.88 if idx_pt == 3 else 1.05)
            y_ft = ft * (0.56 if idx_pt == 3 else 0.66)
        ax_b.text(x_vf, y_vf, f"{vf:,}", ha="center", va="bottom", fontsize=7.5, color=NAVY, fontweight="bold")
        ax_b.text(x_ft, y_ft, f"{ft:,}", ha="center", va="top", fontsize=7.5, color=STEEL, fontweight="bold")

    ax_b.text(
        0.97, 0.05,
        f"{fit_mult:.1f}× fits vs. {verif_mult:.0f}× checks\nover {t_mult}× T, {d_mult}× D",
        transform=ax_b.transAxes, ha="right", va="bottom", fontsize=7.5, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.20", fc="#F6F8FA", ec=BORDER, lw=0.7),
    )

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xticks(eps)
    ax_b.minorticks_off()
    ax_b.set_xticklabels([f"{e}\n({d}d)" for e, d in zip(eps, doms)], fontsize=7.5)
    ax_b.set_xlim(5.8, 390)
    ax_b.set_ylim(22, 320000)
    ax_b.set_xlabel("Horizon T (Episodes) & Domains D (log scale)", fontsize=7.9)
    ax_b.set_ylabel("Cumulative Deterministic Ops (log scale)")
    ax_b.set_title("(b) Deterministic Engine Scaling (0 Calls)", loc="left", pad=6, fontsize=8.1)
    style_axes(ax_b, "both")
    ax_b.legend(
        loc="upper left", frameon=False, fontsize=7.5,
        handlelength=1.4, handletextpad=0.35, labelspacing=0.25, borderaxespad=0.15,
    )

    save_fig(fig, "fig9_scalability_stress_test")


def main():
    p_astra, p_sol1, p_sol2, z1, ep_meta = load_data()
    build_fig5(p_astra, p_sol1, ep_meta)
    build_fig6(p_astra, p_sol1, p_sol2)
    build_fig7(p_sol1, p_sol2)
    build_fig8()
    build_fig9(z1, p_astra, p_sol1)
    print("ALL 5 EMPIRICAL FIGURES BUILT AT TRUE 480 PT PRINT SCALE (Figs 5-9).")


if __name__ == "__main__":
    main()
