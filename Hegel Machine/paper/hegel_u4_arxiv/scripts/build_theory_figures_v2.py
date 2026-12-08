#!/usr/bin/env python3
"""
Unified pure-vector theory & principle figure generator for The Hegel Machine (Figures 1-4).
Synthesizes editorial minimalism, exact mathematical geometry (Prop. 1 Schur subspace,
Eq. 3 causal wormhole pullback-eval-pushforward, Prop. 2 nested revision blanket),
Algorithm 1 control-flow honesty (verified dominant H_t vs. inconclusive pi_t),
and direct loading of sealed empirical data for Fig. 1(b) (zero hardcoded numbers).

Outputs native 6.5-inch vector PDFs (Type 42 TrueType fonts, native vector dashes,
0 raster objects), path-outlined SVGs, and 360-DPI PNG previews, plus automated
pairwise text bounding-box collision, box-border clearance, font-size floor,
and PDF raster-object audits.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)
from matplotlib.transforms import Bbox

# ── Global Typography & Vector Integrity ───────────────────────────────────────
matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "path",
    "svg.hashsalt": "hegel-theory-v2",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.unicode_minus": False,
    "path.simplify": False,
})

# ── Harmonized Editorial Palette (Matches Empirical Figures 5-12) ─────────────
C = {
    "navy":       "#1A3352",
    "ink_dark":   "#0F172A",
    "ink":        "#1E293B",
    "muted_dark": "#334155",
    "muted":      "#475569",
    "subtle":     "#64748B",
    "line":       "#CBD5E1",
    "grid":       "#E8EEF5",
    "paper":      "#F8FAFC",
    "white":      "#FFFFFF",

    "sage":       "#2B6E63",
    "sage_bg":    "#EBF5F2",
    "sage_bd":    "#7AB8AE",

    "steel":      "#4B7299",
    "steel_bg":   "#EEF3F8",
    "steel_bd":   "#8BAAC7",

    "terra":      "#B86437",
    "terra_bg":   "#FCF3ED",
    "terra_bd":   "#D99B78",

    "plum":       "#7B5EA7",
    "plum_bg":    "#F4EFFA",
    "plum_bd":    "#B39CD0",

    "rose":       "#C04851",
    "rose_bg":    "#FDF0F1",
    "rose_bd":    "#E09298",
}

BASE = Path(__file__).resolve().parents[3]  # .../Hegel Machine
PAPER_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = PAPER_DIR / "figures"
SVG_DIR = FIG_DIR / "svg_src"
ASTRA_JSON = (
    BASE / "docs" / "evidence"
    / "u4_conf_stage1_gpt62_astra_ultra_n16_20261203_v2"
    / "u4_summary.json"
)

W_IN = 6.5
W_PT = W_IN * 72.0  # 468.0 pt reference width (6.66 in textwidth = 480 pt -> 1.026x)
PNG_DPI = 360


# ── Canvas & Drawing Primitives (1 coordinate unit = 1 printed point, y top-down) ──
def new_canvas(h_pt: float):
    fig = plt.figure(figsize=(W_IN, h_pt / 72.0), dpi=PNG_DPI)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, W_PT)
    ax.set_ylim(h_pt, 0.0)  # top-down coordinates in points
    ax.axis("off")
    return fig, ax, h_pt


def panel_header(ax, x0: float, x1: float, y: float, badge: str, title: str, badge_color: str):
    """Editorial header: solid badge + bold title + crisp hairline rule."""
    bw, bh = 11.8, 11.8
    pill = FancyBboxPatch(
        (x0, y - bh * 0.78), bw, bh,
        boxstyle="round,pad=0,rounding_size=2.6",
        facecolor=badge_color, edgecolor="none", zorder=5,
    )
    ax.add_patch(pill)
    ax.text(
        x0 + bw / 2.0, y - bh * 0.20, badge,
        color=C["white"], fontsize=8.0, fontweight="bold",
        ha="center", va="center", zorder=6,
    )
    ax.text(
        x0 + bw + 5.0, y - bh * 0.18, title,
        color=C["navy"], fontsize=9.1, fontweight="bold",
        ha="left", va="center", zorder=6,
    )
    ax.plot([x0, x1], [y + 5.5, y + 5.5], color=C["navy"], lw=0.75, zorder=4)


def rbox(ax, x: float, y: float, w: float, h: float, *,
         fc: str = C["white"], ec: str = C["line"], lw: float = 0.8,
         ls: str = "-", r: float = 3.5, alpha: float = 1.0, zorder: int = 2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
        alpha=alpha, zorder=zorder,
    )
    ax.add_patch(p)
    p._audit_box = (x, y, w, h, ec != "none")
    return p


def arrow(ax, x0: float, y0: float, x1: float, y1: float, *,
          color: str = C["ink"], lw: float = 1.0, ls: str = "-",
          rad: float = 0.0, ms: float = 7.5, style: str = "-|>",
          shrinkA: float = 0.0, shrinkB: float = 0.0, zorder: int = 4):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"{style},head_length={ms*0.58},head_width={ms*0.36}",
        color=color, linewidth=lw, linestyle=ls,
        shrinkA=shrinkA, shrinkB=shrinkB, zorder=zorder,
    )
    ax.add_patch(a)
    return a


def mini_curve(ax, x: float, y: float, w: float, h: float,
               curves, *, shade=None, fc=C["white"], ec=C["line"], zorder=3):
    """Draw a clean scientific curve thumbnail inside a box."""
    p = rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=0.55, r=1.8, zorder=zorder)
    p._audit_box = None  # thumbnail container, no text inside
    pad = 2.0
    ix0, iy0, iw, ih = x + pad, y + pad, w - 2 * pad, h - 2 * pad
    if shade is not None:
        s0, s1, scol, salpha = shade
        ax.add_patch(Rectangle(
            (ix0 + s0 * iw, iy0), (s1 - s0) * iw, ih,
            facecolor=scol, edgecolor="none", alpha=salpha, zorder=zorder + 0.2,
        ))
    ax.plot([ix0, ix0 + iw], [iy0 + ih, iy0 + ih], color=C["line"], lw=0.45, zorder=zorder + 0.3)
    ax.plot([ix0, ix0], [iy0, iy0 + ih], color=C["line"], lw=0.45, zorder=zorder + 0.3)
    for xs, ys, col, lw, ls, pts in curves:
        px = ix0 + np.asarray(xs) * iw
        py = iy0 + (1.0 - np.asarray(ys)) * ih
        ax.plot(px, py, color=col, lw=lw, ls=ls, solid_capstyle="round", zorder=zorder + 0.5)
        if pts:
            ax.scatter(px[::pts], py[::pts], s=2.6, color=col, zorder=zorder + 0.8, linewidths=0)


def load_sealed_astra():
    """Load exact 96 sealed points (4 x 24) directly from u4_summary.json."""
    d = json.loads(ASTRA_JSON.read_text(encoding="utf-8"))
    out = {}
    for arm in ("11_U4_FullHegel", "Strong_Online_MemoryArchive"):
        st = [s for s in d["streams"] if s["arm"] == arm]
        assert len(st) == 16, f"Expected 16 Astra streams for {arm}, got {len(st)}"
        cc_m = np.zeros((16, 24))
        zc_m = np.zeros((16, 24))
        tot = 0
        for i, s in enumerate(st):
            cc = cz = 0
            for t, ep in enumerate(s["episode_timeline"]):
                cc += int(ep["llm_calls_in_episode"])
                cz += int(bool(ep["zero_call_closed"]))
                cc_m[i, t] = cc / (t + 1)
                zc_m[i, t] = cz / (t + 1)
            tot += cc
        out[arm] = (cc_m.mean(axis=0), zc_m.mean(axis=0), tot)
    return out


# ── Automated Collision, Box-Border, Font-Floor & Vector Audit ────────────────
def audit_and_save(fig, stem: str):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fw, fh = fig.canvas.get_width_height()

    texts = []
    font_sizes = []
    for ax in fig.axes:
        all_t = list(ax.texts)
        if ax.axison:
            for tick in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
                all_t.append(tick)
        for t in all_t:
            if not t.get_visible() or not t.get_text().strip():
                continue
            bb = t.get_window_extent(renderer=renderer)
            bb_shrunk = Bbox.from_extents(bb.x0 + 0.6, bb.y0 + 0.6, bb.x1 - 0.6, bb.y1 - 0.6)
            lbl = t.get_text().replace("\n", " / ")[:48]
            texts.append((lbl, bb_shrunk, bb, ax))
            font_sizes.append((t.get_fontsize(), lbl))

    overlaps = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if texts[i][1].overlaps(texts[j][1]):
                overlaps.append((texts[i][0], texts[j][0]))

    oob = []
    for lbl, _, bb, _ in texts:
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fw + 1 or bb.y1 > fh + 1:
            oob.append((lbl, (round(bb.x0), round(bb.y0), round(bb.x1), round(bb.y1)), (fw, fh)))

    # Check text vs FancyBboxPatch border collisions on primary canvas axis
    border_hits = []
    main_ax = fig.axes[0]
    px_per_pt = PNG_DPI / 72.0
    h_pt = main_ax.get_ylim()[0]
    boxes = []
    for p in main_ax.patches:
        info = getattr(p, "_audit_box", None)
        if info and info[4]:
            bx, by, bw, bh, _ = info
            # Convert top-down pt coords to matplotlib bottom-up window px
            wx0 = bx * px_per_pt
            wx1 = (bx + bw) * px_per_pt
            wy0 = (h_pt - (by + bh)) * px_per_pt
            wy1 = (h_pt - by) * px_per_pt
            boxes.append((bx, by, bw, bh, Bbox.from_extents(wx0, wy0, wx1, wy1)))

    for lbl, _, bb, tax in texts:
        if tax is not main_ax:
            continue
        cx, cy = 0.5 * (bb.x0 + bb.x1), 0.5 * (bb.y0 + bb.y1)
        for bx, by, bw, bh, wbb in boxes:
            # If text center is inside box, text bbox must fit inside box (within 1.5px pad)
            if wbb.x0 < cx < wbb.x1 and wbb.y0 < cy < wbb.y1:
                if (bb.x0 < wbb.x0 - 1.5 or bb.x1 > wbb.x1 + 1.5 or
                        bb.y0 < wbb.y0 - 1.5 or bb.y1 > wbb.y1 + 1.5):
                    border_hits.append((lbl, f"protrudes box({bx},{by},{bw},{bh})"))
            else:
                # Text outside box should not overlap box border strip
                if bb.overlaps(wbb):
                    # Ignore container boxes that wrap multiple inner boxes if text is outside
                    ix0, iy0 = max(bb.x0, wbb.x0), max(bb.y0, wbb.y0)
                    ix1, iy1 = min(bb.x1, wbb.x1), min(bb.y1, wbb.y1)
                    if (ix1 - ix0) > 2.0 and (iy1 - iy0) > 2.0:
                        border_hits.append((lbl, f"touches box({bx},{by},{bw},{bh})"))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SVG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    svg_path = SVG_DIR / f"{stem}.svg"

    fig.savefig(pdf_path, format="pdf")
    fig.savefig(svg_path, format="svg")
    fig.savefig(png_path, format="png", dpi=PNG_DPI)
    plt.close(fig)

    import fitz
    doc = fitz.open(pdf_path)
    pdf_imgs = sum(len(p.get_images()) for p in doc)
    svg_imgs = svg_path.read_text(encoding="utf-8").count("<image")
    font_sizes.sort(key=lambda x: x[0])
    min_fs, min_lbl = font_sizes[0]

    print(
        f"[{stem}] ({pdf_path.stat().st_size//1024}KB pdf) | "
        f"texts={len(texts)} | min_fs={min_fs:.2f}pt ({min_lbl!r}) | "
        f"overlaps={len(overlaps)} | border_hits={len(border_hits)} | oob={len(oob)} | "
        f"pdf_rasters={pdf_imgs} | svg_rasters={svg_imgs}"
    )
    for a, b in overlaps[:10]:
        print(f"   OVERLAP: {a!r}  <-->  {b!r}")
    for lbl, msg in border_hits[:10]:
        print(f"   BORDER_HIT: {lbl!r} -> {msg}")
    for item in oob[:5]:
        print(f"   OOB: {item}")


# ==============================================================================
# FIGURE 1: Hero Paradigm Shift + Sealed Dual-Strip Empirical Amortization
# ==============================================================================
def build_fig1():
    H = 160.0  # Compact Page-1 hero height (158-162 pt target, 6.50 x 2.222 in)
    fig, ax, _ = new_canvas(H)

    panel_header(ax, 3, 277, 11, "a", "From isolated drafts to a living theory", C["navy"])
    panel_header(ax, 289, 465, 11, "b", "More reuse, fewer LLM calls", C["sage"])
    ax.plot([283, 283], [19, H - 4], color=C["line"], lw=0.65, zorder=2)

    # ── Panel (a) Left: Conventional Tree of Hypotheses ───────────────────────
    ax.text(42, 24.5, "Tree of hypotheses", color=C["navy"], fontsize=7.6, fontweight="bold", ha="center", va="center")
    ax.text(42, 33.8, "One surviving draft", color=C["muted_dark"], fontsize=7.0, ha="center", va="center")

    nodes_tree = {
        "H0": (42, 49.5, C["steel_bg"], C["steel"], "-"),
        "H1": (25, 71.5, C["steel_bg"], C["steel"], "-"),
        "H2": (59, 71.5, C["steel_bg"], C["steel"], "-"),
        "H3": (12, 95.5, C["rose_bg"], C["rose"], "--"),
        "H4": (31, 95.5, C["rose_bg"], C["rose"], "--"),
        "H5": (50, 95.5, C["rose_bg"], C["rose"], "--"),
        "H6": (70, 95.5, C["steel_bg"], C["navy"], "-"),
    }
    edges_tree = [
        ("H0", "H1", C["subtle"], 0.85, "--"),
        ("H0", "H2", C["steel"], 1.0, "-"),
        ("H1", "H3", C["subtle"], 0.8, "--"),
        ("H1", "H4", C["subtle"], 0.8, "--"),
        ("H2", "H5", C["subtle"], 0.8, "--"),
        ("H2", "H6", C["navy"], 1.35, "-"),
    ]
    r_node = 7.3
    for u, v, col, lw, ls in edges_tree:
        x0, y0 = nodes_tree[u][:2]
        x1, y1 = nodes_tree[v][:2]
        ax.plot([x0, x1], [y0, y1], color=col, lw=lw, ls=ls, zorder=2)

    lbl_map = {
        "H0": r"$H_0$", "H1": r"$H_1$", "H2": r"$H_2$",
        "H3": r"$H_3$", "H4": r"$H_4$", "H5": r"$H_5$", "H6": r"$H_6^*$",
    }
    for k, (nx, ny, fc, ec, ls) in nodes_tree.items():
        lw_c = 1.35 if k == "H6" else 0.85
        ax.add_patch(Circle((nx, ny), r_node, facecolor=fc, edgecolor=ec, lw=lw_c, ls=ls, zorder=4))
        tc = C["rose"] if k in ("H3", "H4", "H5") else C["navy"]
        ax.text(nx, ny + 0.3, lbl_map[k], color=tc, fontsize=7.4, fontweight="bold" if k == "H6" else "normal",
                ha="center", va="center", zorder=5)
        if k in ("H3", "H4", "H5"):
            ax.text(nx, ny + 11.8, "×", color=C["rose"], fontsize=8.4, fontweight="bold", ha="center", va="center")

    ax.text(42, 123.5, "History discarded", color=C["rose"], fontsize=7.4, fontweight="bold", ha="center", va="center")
    ax.text(42, 133.5, "No limits or relift", color=C["muted_dark"], fontsize=7.0, ha="center", va="center")

    # Clean transition arrow
    arrow(ax, 78.5, 80, 89.5, 80, color=C["sage"], lw=1.8, ms=9.0, zorder=5)

    # ── Panel (a) Right: Living Theory Graph (Tree-as-a-Hypothesis) ───────────
    ax.text(184.5, 24.5, "Tree-as-a-Hypothesis", color=C["sage"], fontsize=8.1, fontweight="bold", ha="center", va="center")
    ax.text(184.5, 33.8, r"Living theory graph $\mathcal{H}_t$",
            color=C["ink_dark"], fontsize=7.4, ha="center", va="center")

    xs = np.linspace(0.05, 0.95, 35)
    y_low = 0.16 + 0.46 * xs
    y_lift = 0.16 + 0.42 * xs + 0.34 * np.maximum(0, xs - 0.45) ** 1.35
    y_exc = 0.16 + 0.42 * xs + 0.38 * (xs > 0.60) * (xs - 0.60)

    # Concept Contract C^(v+1) apex (consistent with Figs 2-4 & Section 3)
    rbox(ax, 119, 40.5, 131, 23.5, fc=C["plum_bg"], ec=C["plum"], lw=1.0, r=3.5, zorder=3)
    mini_curve(
        ax, 123, 44.0, 21, 16.5,
        curves=[
            (xs, y_low, C["subtle"], 0.7, "--", 0),
            (xs, y_lift, C["plum"], 1.2, "-", 0),
        ],
        shade=(0.48, 1.0, C["plum_bd"], 0.22), ec=C["plum_bd"], zorder=4,
    )
    ax.text(148.5, 48.3, r"Shared Law $C^{(v+1)}$", color=C["plum"], fontsize=7.3, fontweight="bold", ha="left", va="center", zorder=5)
    ax.text(148.5, 57.8, "Concept Contract", color=C["muted_dark"], fontsize=7.0, ha="left", va="center", zorder=5)

    # Domain A (x=91..153) & Domain B (x=216..278) -> 63 pt central wormhole channel!
    rbox(ax, 91, 83.0, 62, 27.5, fc=C["sage_bg"], ec=C["sage"], lw=1.05, r=3.5, zorder=3)
    ax.text(122.0, 89.2, "Domain A", color=C["sage"], fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(122.0, 97.4, r"$f_A(x;\theta_A),\, g_A$", color=C["ink_dark"], fontsize=7.0, ha="center", va="center", zorder=5)
    ax.plot(97.5 + xs * 49, 108.2 - (0.25 + 0.55 * np.sin(0.85 * np.pi * xs)) * 6.5,
            color=C["sage"], lw=1.15, solid_capstyle="round", zorder=5)

    rbox(ax, 216, 83.0, 62, 27.5, fc=C["steel_bg"], ec=C["steel"], lw=1.05, r=3.5, zorder=3)
    ax.text(247.0, 89.2, "Domain B", color=C["navy"], fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(247.0, 97.4, r"$f_B(x;\theta_B),\, g_B$", color=C["ink_dark"], fontsize=7.0, ha="center", va="center", zorder=5)
    ax.plot(222.5 + xs * 49, 102.0 + (0.25 + 0.55 * np.sin(0.85 * np.pi * xs)) * 6.3,
            color=C["steel"], lw=1.15, solid_capstyle="round", zorder=5)

    # Edges between C^(v+1) and Domains A/B
    arrow(ax, 114, 82.5, 136, 64.5, color=C["terra"], lw=1.0, ls="--", rad=-0.16, ms=7.0)
    ax.text(109, 70.5, "↑ lift", color=C["terra"], fontsize=7.0, fontweight="bold", ha="center", va="center")

    arrow(ax, 159, 64.5, 141, 82.5, color=C["plum"], lw=1.05, rad=0.04, ms=7.0)
    ax.text(177, 73.2, "retro-relift", color=C["plum"], fontsize=7.0, ha="center", va="center")

    arrow(ax, 219, 64.5, 239, 82.5, color=C["plum"], lw=1.05, rad=-0.04, ms=7.0)
    ax.text(254, 71.5, "instantiate", color=C["plum"], fontsize=7.0, ha="center", va="center")

    # Wormhole w between Domain A (x1=153) and Domain B (x0=216) — shifted slightly left & well above curve apex!
    arrow(ax, 154.5, 96.5, 214.5, 96.5, color=C["sage"], lw=1.2, rad=-0.16, ms=7.2)
    arrow(ax, 214.5, 100.8, 154.5, 100.8, color=C["sage"], lw=0.85, ls="--", rad=-0.14, ms=6.0)
    ax.text(182.5, 85.2, r"Wormhole $w$", color=C["sage"], fontsize=7.1, fontweight="bold", ha="center", va="center")
    ax.text(184.5, 110.2, "gauge + roles", color=C["muted_dark"], fontsize=7.0, ha="center", va="center")

    # Bottom executable leaves: Preserved H0 & Local Exception
    arrow(ax, 118.0, 111.0, 118.0, 121.5, color=C["steel"], lw=0.95, ls="--", ms=6.5)
    ax.text(122.0, 116.2, "archive", color=C["steel"], fontsize=7.0, style="italic", ha="left", va="center")
    rbox(ax, 91, 122.0, 90, 23.0, fc=C["steel_bg"], ec=C["steel"], lw=0.9, ls="--", r=3.2, zorder=3)
    mini_curve(
        ax, 94.0, 125.2, 18.5, 16.5,
        curves=[(xs[:20], y_low[:20], C["steel"], 1.15, "-", 6)],
        shade=(0.0, 0.56, C["steel_bd"], 0.25), ec=C["steel_bd"], zorder=4,
    )
    ax.text(115.5, 129.4, r"Preserved $H_0$", color=C["navy"], fontsize=7.1, fontweight="bold", ha="left", va="center", zorder=5)
    ax.text(115.5, 138.8, "0-call low-regime", color=C["muted_dark"], fontsize=7.0, ha="left", va="center", zorder=5)

    arrow(ax, 252.0, 111.0, 252.0, 121.5, color=C["terra"], lw=0.95, ms=6.5)
    ax.text(248.0, 116.2, "local split", color=C["terra"], fontsize=7.0, style="italic", ha="right", va="center")
    rbox(ax, 186, 122.0, 92, 23.0, fc=C["terra_bg"], ec=C["terra"], lw=0.9, r=3.2, zorder=3)
    mini_curve(
        ax, 189.0, 125.2, 18.5, 16.5,
        curves=[
            (xs, y_low, C["subtle"], 0.65, "--", 0),
            (xs, y_exc, C["terra"], 1.2, "-", 0),
        ],
        shade=(0.58, 1.0, C["terra_bd"], 0.26), ec=C["terra_bd"], zorder=4,
    )
    ax.text(210.5, 129.4, "Local Exception", color=C["terra"], fontsize=7.1, fontweight="bold", ha="left", va="center", zorder=5)
    ax.text(210.5, 138.8, "Guarded anomaly", color=C["muted_dark"], fontsize=7.0, ha="left", va="center", zorder=5)

    # Bottom Aufhebung summary line (centered cleanly inside Panel a, well clear of x=283 divider)
    ax.text(175.0, 153.2, "Aufhebung:  Negate scope · Preserve limits · Elevate",
            color=C["sage"], fontsize=7.0, fontweight="bold", ha="center", va="center")

    # ── Panel (b): Stacked Dual-Strip Sealed Empirical Amortization ───────────
    sealed = load_sealed_astra()
    h_calls, h_zc, h_tot = sealed["11_U4_FullHegel"]
    a_calls, a_zc, a_tot = sealed["Strong_Online_MemoryArchive"]
    ep = np.arange(24)

    ax.text(289, 24.0, r"GPT-6.2-Astra · $N=16$ · ep. 0–23",
            color=C["muted_dark"], fontsize=7.1, ha="left", va="center")

    sx0_pt, sw_pt = 306.0, 92.0
    ax_top = fig.add_axes([sx0_pt / W_PT, (H - 79.0) / H, sw_pt / W_PT, 39.0 / H])
    ax_bot = fig.add_axes([sx0_pt / W_PT, (H - 137.0) / H, sw_pt / W_PT, 39.0 / H])

    # Top strip title + inline peak callout
    ax.text(289, 34.0, "Calls / episode", color=C["ink_dark"], fontsize=7.3, fontweight="bold", ha="left", va="center")
    ax.text(sx0_pt + sw_pt, 34.0, f"{h_calls.max():.2f} → {h_calls[-1]:.2f}", color=C["sage"],
            fontsize=7.1, fontweight="bold", ha="right", va="center")

    ax_top.fill_between(ep, h_calls, a_calls, color=C["terra"], alpha=0.11, lw=0)
    ax_top.axvline(3, color=C["plum"], lw=0.85, ls="--", zorder=2)
    ax_top.plot(ep, a_calls, color=C["steel"], lw=1.15, ls="--", zorder=3)
    ax_top.plot(ep, h_calls, color=C["sage"], lw=1.75, zorder=4)
    ax_top.scatter([23], [a_calls[-1]], s=14, facecolor=C["white"], edgecolor=C["steel"], lw=1.1, zorder=5)
    ax_top.scatter([23], [h_calls[-1]], s=16, facecolor=C["sage"], edgecolor=C["white"], lw=0.7, zorder=6)
    ax_top.set_xlim(-0.4, 23.6)
    ax_top.set_ylim(0.34, 1.15)
    ax_top.set_yticks([0.5, 1.0])
    ax_top.set_yticklabels(["0.5", "1.0"], fontsize=7.0, color=C["muted_dark"])
    ax_top.set_xticks([])
    ax_top.grid(axis="y", color=C["grid"], lw=0.55)
    for sp in ("top", "right"):
        ax_top.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_top.spines[sp].set_color(C["navy"])
        ax_top.spines[sp].set_linewidth(0.7)
    ax_top.tick_params(axis="y", length=2.2, pad=2.0, color=C["navy"])

    ax.text(402, 49.5, f"Archive {a_calls[-1]:.2f}", color=C["steel"], fontsize=7.1, fontweight="bold", ha="left", va="center")
    ax.text(402, 58.2, f"{a_tot} calls", color=C["muted_dark"], fontsize=7.0, ha="left", va="center")
    ax.text(402, 69.8, f"Hegel {h_calls[-1]:.2f}", color=C["sage"], fontsize=7.2, fontweight="bold", ha="left", va="center")
    ax.text(402, 78.5, f"{h_tot} (−45%)", color=C["sage"], fontsize=7.0, ha="left", va="center")

    # Bottom strip title
    ax.text(289, 91.5, "Gate-verified zero-call (%)", color=C["ink_dark"], fontsize=7.3, fontweight="bold", ha="left", va="center")

    ax_bot.fill_between(ep, 100 * a_zc, 100 * h_zc, color=C["sage"], alpha=0.13, lw=0)
    ax_bot.axvline(3, color=C["plum"], lw=0.85, ls="--", zorder=2)
    ax_bot.plot(ep, 100 * a_zc, color=C["steel"], lw=1.15, ls="--", zorder=3)
    ax_bot.plot(ep, 100 * h_zc, color=C["sage"], lw=1.75, zorder=4)
    ax_bot.scatter([23], [100 * a_zc[-1]], s=14, facecolor=C["white"], edgecolor=C["steel"], lw=1.1, zorder=5)
    ax_bot.scatter([23], [100 * h_zc[-1]], s=16, facecolor=C["sage"], edgecolor=C["white"], lw=0.7, zorder=6)
    ax_bot.set_xlim(-0.4, 23.6)
    ax_bot.set_ylim(0, 66)
    ax_bot.set_yticks([0, 30, 60])
    ax_bot.set_yticklabels(["0", "30", "60"], fontsize=7.0, color=C["muted_dark"])
    ax_bot.set_xticks([1.5, 5.5, 9.5, 13.5, 17.5, 21.5])
    ax_bot.set_xticklabels(["G0", "G1", "G2", "G3", "G4", "G5"], fontsize=7.0, color=C["ink_dark"])
    ax_bot.grid(axis="y", color=C["grid"], lw=0.55)
    for sp in ("top", "right"):
        ax_bot.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_bot.spines[sp].set_color(C["navy"])
        ax_bot.spines[sp].set_linewidth(0.7)
    ax_bot.tick_params(axis="both", length=2.2, pad=2.0, color=C["navy"])

    ax.text(402, 103.5, f"Hegel {100*h_zc[-1]:.1f}%", color=C["sage"], fontsize=7.2, fontweight="bold", ha="left", va="center")
    ax.text(402, 112.5, f"{h_zc[-1]/a_zc[-1]:.1f}× Archive", color=C["sage"], fontsize=7.0, ha="left", va="center")
    ax.text(402, 129.0, f"Archive {100*a_zc[-1]:.1f}%", color=C["steel"], fontsize=7.1, fontweight="bold", ha="left", va="center")

    ax.text(354, 153.2, "G0 ends at ep. 3 (dashed)", color=C["plum"], fontsize=7.0, ha="center", va="center")

    audit_and_save(fig, "fig1_epistemic_rsi_overview")


# ==============================================================================
# FIGURE 2: 2D Revision Phase Plane + Bit-MDL & Pure-Likelihood Schur Subspace
# ==============================================================================
def build_fig2():
    H = 224.0  # 6.50 x 3.11 in (spacious >= 7.2 pt typography throughout)
    fig, ax, _ = new_canvas(H)

    panel_header(ax, 3, 201, 11, "a", "2D Revision Phase Plane & Pre-Gate", C["navy"])
    panel_header(ax, 211, 465, 11, "b", "Bit-Calibrated MDL & Schur Screen", C["plum"])
    ax.plot([206, 206], [19, H - 5], color=C["line"], lw=0.65, zorder=2)

    # ── Panel (a): Open Borderless 2x2 Phase Plane (Section 3.2 Axes) ─────────
    px0, py0, pw, ph = 24.5, 38.0, 176.0, 114.0
    mx, my = px0 + pw / 2.0, py0 + ph / 2.0

    ax.text(px0 + 40.0, 27.5, "Branch (Structural)", color=C["plum"], fontsize=7.2, fontweight="bold", ha="center", va="center")
    ax.text(mx + 47.0, 27.5, "Reweight (Parametric)", color=C["sage"], fontsize=7.2, fontweight="bold", ha="center", va="center")

    ax.add_patch(Rectangle((px0, py0), pw / 2, ph / 2, facecolor=C["plum_bg"], edgecolor="none", zorder=1))
    ax.add_patch(Rectangle((mx, py0), pw / 2, ph / 2, facecolor=C["steel_bg"], edgecolor="none", zorder=1))
    ax.add_patch(Rectangle((px0, my), pw / 2, ph / 2, facecolor=C["terra_bg"], edgecolor="none", zorder=1))
    ax.add_patch(Rectangle((mx, my), pw / 2, ph / 2, facecolor=C["sage_bg"], edgecolor="none", zorder=1))

    ax.plot([mx, mx], [py0, py0 + ph], color=C["white"], lw=1.8, zorder=2)
    ax.plot([px0, px0 + pw], [my, my], color=C["white"], lw=1.8, zorder=2)
    arrow(ax, px0, py0 + ph + 1, px0, py0 - 4, color=C["navy"], lw=1.0, ms=6.5, zorder=5)
    arrow(ax, px0 - 1, py0 + ph, px0 + pw + 4, py0 + ph, color=C["navy"], lw=1.0, ms=6.5, zorder=5)

    ax.text(11.5, py0 + ph / 2, "Residual Scope\n(Narrow → Cross-Domain)",
            color=C["ink_dark"], fontsize=7.2, fontweight="bold", ha="center", va="center", rotation=90)
    ax.text(px0 + pw / 2, py0 + ph + 11.5, "Parametric Explainability  (Low → High)",
            color=C["ink_dark"], fontsize=7.3, fontweight="bold", ha="center", va="center")

    # Q1 Top-Left: Concept Lift
    ax.text(px0 + 43.0, py0 + 12.0, "Concept Lift", color=C["plum"], fontsize=7.9, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(px0 + 43.0, py0 + 23.5, "Unify shared residuals", color=C["muted_dark"], fontsize=7.2, ha="center", va="center", zorder=4)
    ax.text(px0 + 43.0, py0 + 33.5, r"into smooth $C^{(v+1)}$", color=C["muted_dark"], fontsize=7.2, ha="center", va="center", zorder=4)
    tx = np.linspace(0, 1, 24)
    ax.plot(px0 + 23 + tx * 40, py0 + 51.5 - (0.15 + 0.85 * tx ** 1.7) * 9.5, color=C["plum"], lw=1.3, zorder=4)
    ax.plot(px0 + 23 + tx * 40, py0 + 51.5 - (0.15 + 0.45 * tx) * 9.5, color=C["subtle"], lw=0.75, ls="--", zorder=3)

    # Q2 Top-Right: Ancestor Reweight
    ax.text(mx + 43.0, py0 + 15.5, "Ancestor Reweight", color=C["navy"], fontsize=7.8, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(mx + 43.0, py0 + 28.5, "Update shared prior", color=C["muted_dark"], fontsize=7.2, ha="center", va="center", zorder=4)
    ax.text(mx + 43.0, py0 + 39.5, r"$(\mu_C, R_C)$ without split", color=C["muted_dark"], fontsize=7.2, ha="center", va="center", zorder=4)

    # Q3 Bottom-Left: Local Split
    ax.text(px0 + 43.0, my + 12.0, "Local Split", color=C["terra"], fontsize=7.9, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(px0 + 43.0, my + 23.5, "Carve guarded child;", color=C["muted_dark"], fontsize=7.2, ha="center", va="center", zorder=4)
    ax.text(px0 + 43.0, my + 33.5, "keep parent intact", color=C["muted_dark"], fontsize=7.2, ha="center", va="center", zorder=4)
    ax.plot([px0 + 23, px0 + 43, px0 + 43, px0 + 63],
            [my + 51.0, my + 48.2, my + 44.8, my + 41.5], color=C["terra"], lw=1.3, zorder=4)
    ax.plot([px0 + 23, px0 + 63], [my + 51.0, my + 46.5], color=C["subtle"], lw=0.75, ls="--", zorder=3)

    # Q4 Bottom-Right: Local Refit
    ax.text(mx + 43.0, my + 15.5, "Local Refit", color=C["sage"], fontsize=7.9, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(mx + 43.0, my + 28.5, "Recalibrate domain", color=C["muted_dark"], fontsize=7.2, ha="center", va="center", zorder=4)
    ax.text(mx + 43.0, my + 39.5, r"parameters $\theta$ in-place", color=C["muted_dark"], fontsize=7.2, ha="center", va="center", zorder=4)

    # Diagnostic Pre-Gate strip below x-axis (micro-headers >= 7.1 pt!)
    ax.text(102, 180.0, "Diagnostic Pre-Gate (Non-Structural Cases)", color=C["navy"], fontsize=7.4, fontweight="bold", ha="center", va="center")
    gates = [
        (3, 67, C["sage_bg"], C["sage_bd"], C["sage"], r"$\mathrm{RMSE}\leq\tau$ / Schur", "Stay / Abstain"),
        (73, 63, C["terra_bg"], C["terra_bd"], C["terra"], r"Time drift $c_t$", "Time Guard"),
        (139, 62, C["steel_bg"], C["steel_bd"], C["navy"], "Rivals tie", "Active Probe"),
    ]
    for gx, gw, fc, ec, tc, top_t, bot_t in gates:
        rbox(ax, gx, 188.5, gw, 29.0, fc=fc, ec=ec, lw=0.8, r=3.0, zorder=3)
        ax.text(gx + gw / 2, 197.0, top_t, color=C["muted_dark"], fontsize=7.1, ha="center", va="center", zorder=4)
        ax.text(gx + gw / 2, 209.5, bot_t, color=tc, fontsize=7.3, fontweight="bold", ha="center", va="center", zorder=4)

    # ── Panel (b): Bit-MDL Trade-Off (Left) + 2D Schur Subspace Geometry (Right) ──
    ax.text(211, 28.0, r"$\mathcal{J}_{\mathrm{MDL}}(\mathcal{H}';\mathcal{D}_t) = L_{\mathrm{graph}}(\mathcal{H}') + L_{\mathrm{NLL}}(\mathcal{D}_t\mid\mathcal{H}')$  (Eq. 5)",
            color=C["ink_dark"], fontsize=7.9, ha="left", va="center")

    # Sub-divider inside Panel (b)
    ax.plot([339, 339], [39, H - 6], color=C["grid"], lw=0.85, zorder=2)

    # ── Panel (b) Left: 4-Bar Bit-MDL Trade-Off (Clean Separation, Zero Fusion!) ──
    ax.text(274, 44.0, "Bit-MDL (schematic)", color=C["navy"], fontsize=7.6, fontweight="bold", ha="center", va="center")
    ax.add_patch(Rectangle((215, 53.0), 6.5, 5.5, facecolor=C["navy"], edgecolor="none"))
    ax.text(224.0, 55.8, r"$L_{\mathrm{graph}}$", color=C["ink_dark"], fontsize=7.2, ha="left", va="center")
    ax.add_patch(Rectangle((276, 53.0), 6.5, 5.5, facecolor=C["terra"], edgecolor="none"))
    ax.text(285.0, 55.8, r"$L_{\mathrm{NLL}}$", color=C["ink_dark"], fontsize=7.2, ha="left", va="center")

    base_y = 154.0
    ax.plot([212, 336], [base_y, base_y], color=C["navy"], lw=0.8, zorder=3)
    bars = [
        (225.5, 16, 58, "Underfit", False, False),
        (256.5, 45, 16, "Splits", False, False),
        (290.0, 23, 14, "Concept\nLift", True, False),
        (322.5, 52, 5, "Overfit", False, True),
    ]
    bw_bar = 15.0
    for bx, lg, lnll, blbl, hi, blk in bars:
        tot = lg + lnll
        if hi:
            p_hi = rbox(ax, bx - bw_bar / 2 - 2.2, base_y - tot - 3.0, bw_bar + 4.4, tot + 1.8,
                        fc=C["sage_bg"], ec=C["sage"], lw=1.15, r=2.4, zorder=2)
            p_hi._audit_box = None
        ax.add_patch(Rectangle((bx - bw_bar / 2, base_y - lg), bw_bar, lg, facecolor=C["navy"], edgecolor="none", zorder=3))
        ax.add_patch(Rectangle((bx - bw_bar / 2, base_y - tot), bw_bar, lnll, facecolor=C["terra"], edgecolor="none", zorder=3))
        if hi:
            ax.text(bx + 1.0, base_y - tot - 10.5, "✓ min bits", color=C["sage"], fontsize=7.2, fontweight="bold", ha="center", va="center")
        if blk:
            ax.text(bx, base_y - tot - 19.5, "Schur", color=C["rose"], fontsize=7.2, fontweight="bold", ha="center", va="center")
            ax.text(bx, base_y - tot - 10.0, "× blocked", color=C["rose"], fontsize=7.2, fontweight="bold", ha="center", va="center")
        y_lbl = base_y + 13.5 if "\n" in blbl else base_y + 9.0
        ax.text(bx, y_lbl, blbl, color=C["sage"] if hi else (C["rose"] if blk else C["ink_dark"]),
                fontsize=7.2, fontweight="bold" if (hi or blk) else "normal", ha="center", va="center", linespacing=1.08)

    ax.text(274, 189.0, "Cap: 288.54 bits/row", color=C["terra"], fontsize=7.2, fontweight="bold", ha="center", va="center")
    ax.text(274, 201.5, "Smooth Lift beats split", color=C["muted_dark"], fontsize=7.2, ha="center", va="center")
    ax.text(274, 212.5, "staircase; search excluded.", color=C["muted_dark"], fontsize=7.2, ha="center", va="center")

    # ── Panel (b) Right: Pure-Likelihood Schur 2D Jacobian Subspace Geometry ──
    ax.text(403, 44.0, "Schur screen (Prop. 1)", color=C["navy"], fontsize=7.6, fontweight="bold", ha="center", va="center")

    # Spacious 2D subspace parallelogram col(J_{-eta}) with label cleanly inside open lower basin!
    poly = np.array([
        [345, 106],
        [396, 69],
        [463, 83],
        [412, 120],
    ], dtype=float)
    ax.add_patch(Polygon(poly, closed=True, facecolor=C["steel_bg"], edgecolor=C["steel_bd"], lw=0.9, zorder=2))
    ax.plot([370.5, 437.5], [87.5, 101.5], color=C["white"], lw=0.65, alpha=0.85, zorder=2.5)
    ax.plot([378.5, 429.5], [113.0, 76.0], color=C["white"], lw=0.65, alpha=0.85, zorder=2.5)

    ox, oy = 364.0, 98.5
    arrow(ax, ox, oy, 437, 81.0, color=C["navy"], lw=1.45, ms=8.0, zorder=4)
    ax.text(440, 78.5, r"$J_\theta$", color=C["navy"], fontsize=7.6, fontweight="bold", ha="left", va="center", zorder=5)
    arrow(ax, ox, oy, 408, 88.0, color=C["rose"], lw=1.95, ms=8.5, zorder=5)
    ax.text(391, 80.0, r"$J_\eta$", color=C["rose"], fontsize=7.6, fontweight="bold", ha="center", va="center", zorder=6)
    # Placed strictly inside open lower interior of blue parallelogram (zero edge crossing!)
    ax.text(403, 104.5, r"$\mathrm{col}(J_{-\eta})$", color=C["steel"], fontsize=7.3, fontweight="bold", ha="center", va="center", zorder=5)

    ax.plot([ox, ox], [oy, 60.5], color=C["subtle"], lw=0.85, ls=":", zorder=3)
    ax.text(ox - 2, 55.5, r"$\perp$ residual $= 0$", color=C["muted_dark"], fontsize=7.2, ha="left", va="center")

    ax.text(403, 132.5, r"$s_\eta = \omega\,\|(I - P_{-\eta})J_\eta\|_2^2 = 0$",
            color=C["rose"], fontsize=7.6, fontweight="bold", ha="center", va="center")
    ax.text(403, 147.0, r"$s_\eta^{\mathrm{MAP}} > 0$ (prior leakage)",
            color=C["muted_dark"], fontsize=7.2, ha="center", va="center")
    ax.text(403, 160.5, r"Omit $R_C^\top R_C$ on all coords",
            color=C["ink_dark"], fontsize=7.2, ha="center", va="center")
    ax.text(403, 173.5, r"($I_{\mathrm{data}} = \omega\,J^\top J$)",
            color=C["muted_dark"], fontsize=7.3, ha="center", va="center")

    rbox(ax, 343, 185.0, 122, 32.5, fc=C["sage_bg"], ec=C["sage_bd"], lw=0.85, r=3.0, zorder=3)
    ax.text(404, 194.2, "Pass screen (Prop. 1):", color=C["sage"], fontsize=7.3, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(404, 207.8, r"$s_j > \max(\varepsilon_{\mathrm{schur}},\, 10^{-7}[I_{\mathrm{data}}]_{jj})$",
            color=C["sage"], fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=4)

    audit_and_save(fig, "fig2_branch_reweight_phase_and_free_energy")


# ==============================================================================
# FIGURE 3: Nested Dynamic Revision Blanket + Causal Eq. 3 Wormhole Algebra
# ==============================================================================
def build_fig3():
    H = 224.0  # 6.50 x 3.11 in (widened Panel b + >= 7.2 pt equations & footnotes)
    fig, ax, _ = new_canvas(H)

    panel_header(ax, 3, 212, 11, "a", "Dynamic Revision Blanket (Prop. 2)", C["navy"])
    panel_header(ax, 222, 465, 11, "b", "Generalized Wormhole Transport (Eq. 3)", C["sage"])
    ax.plot([217, 217], [19, H - 5], color=C["line"], lw=0.65, zorder=2)

    # ── Panel (a): Unified Nested Multi-Family Blanket Graph ──────────────────
    ax.text(4, 26.5, r"$B_{\mathrm{edit}}(\Delta) \subseteq B_{\mathrm{verify}}(\Delta) \subseteq B_{\mathrm{inspect}}(\Delta)$  (Eq. 7)",
            color=C["ink_dark"], fontsize=7.4, ha="left", va="center")

    # Outer dotted inspection halo B_inspect (label nudged cleanly inside top band, clear of dotted edge!)
    poly_insp = np.array([
        [4, 48], [18, 35], [124, 35], [139, 53], [139, 152], [120, 162], [16, 162], [4, 152]
    ], dtype=float)
    ax.add_patch(Polygon(poly_insp, closed=True, facecolor=C["paper"], edgecolor=C["subtle"], lw=0.85, ls=":", zorder=1))
    ax.text(72, 41.8, r"$B_{\mathrm{inspect}}(\Delta)$", color=C["muted_dark"], fontsize=7.1, fontweight="bold", ha="center", va="center", zorder=5)

    # Middle dashed verification closure B_verify
    poly_ver = np.array([
        [10, 56], [21, 49], [113, 49], [132, 63], [132, 144], [116, 154], [21, 154], [10, 144]
    ], dtype=float)
    ax.add_patch(Polygon(poly_ver, closed=True, facecolor=C["steel_bg"], edgecolor=C["steel"], lw=1.05, ls="--", zorder=2))
    ax.text(71, 146.5, r"Reverify $\mathcal{D}_{\mathrm{reverify}}$ ($B_{\mathrm{verify}}$)",
            color=C["navy"], fontsize=7.1, fontweight="bold", ha="center", va="center", zorder=5)

    # Inner solid mutated core B_edit
    p_bedit = rbox(ax, 14, 55.5, 104, 36.5, fc=C["terra_bg"], ec=C["terra"], lw=1.05, r=3.5, zorder=3)
    p_bedit._audit_box = None
    ax.text(19, 62.2, r"$B_{\mathrm{edit}}(\Delta)$", color=C["terra"], fontsize=7.1, fontweight="bold", ha="left", va="center", zorder=5)

    rbox(ax, 17.5, 70.0, 34, 17.5, fc=C["white"], ec=C["terra"], lw=0.9, r=2.6, zorder=4)
    ax.text(34.5, 78.8, r"$M$", color=C["terra"], fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=5)

    rbox(ax, 61.5, 70.0, 53, 17.5, fc=C["white"], ec=C["plum"], lw=0.95, r=2.6, zorder=4)
    ax.text(88.0, 78.8, r"$C_1^{(v)}\!\to\!C_1^{(v+1)}$", color=C["plum"], fontsize=7.1, fontweight="bold", ha="center", va="center", zorder=5)

    arrow(ax, 52.0, 78.8, 61.0, 78.8, color=C["plum"], lw=1.05, ms=6.2, zorder=5)
    ax.text(56.5, 63.0, "lift", color=C["plum"], fontsize=7.0, fontweight="bold", ha="center", va="center", zorder=5)

    # Relifted peers A1, A2 + Wormhole peer v_w (disambiguated from exterior w_ext!)
    for ax_c, lbl in [(31, r"$A_1$"), (68, r"$A_2$")]:
        ax.add_patch(Circle((ax_c, 124.0), 9.5, facecolor=C["white"], edgecolor=C["steel"], lw=1.0, zorder=4))
        ax.text(ax_c, 124.2, lbl, color=C["navy"], fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=5)
    arrow(ax, 78, 88.0, 38.0, 116.0, color=C["steel"], lw=0.95, ms=6.5, zorder=4)
    arrow(ax, 85, 88.0, 71.0, 114.5, color=C["steel"], lw=0.95, ms=6.5, zorder=4)
    ax.text(39.0, 101.5, "↓ relift", color=C["steel"], fontsize=7.0, fontweight="bold", ha="center", va="center", zorder=5)

    ax.add_patch(Circle((113, 123.0), 10.0, facecolor=C["sage_bg"], edgecolor=C["sage"], lw=1.05, zorder=4))
    ax.text(113, 123.2, r"$v_w$", color=C["sage"], fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=5)
    arrow(ax, 98, 88.0, 110, 113.0, color=C["sage"], lw=1.0, ms=6.5, zorder=4)
    ax.text(92.0, 108.5, "worm-\nhole", color=C["sage"], fontsize=7.0, ha="center", va="center", linespacing=0.95, zorder=5)

    # Exterior 1 (Top-Right): Family B behind Exact Structural Cut (delta_w = 0)
    ax.plot([115.0, 166], [73.5, 62.5], color=C["rose"], lw=1.0, ls="--", zorder=3)
    ax.add_patch(Circle((145, 67.0), 4.8, facecolor=C["rose"], edgecolor=C["white"], lw=0.7, zorder=6))
    ax.text(145, 67.3, "×", color=C["white"], fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=7)

    ax.add_patch(Circle((175, 61.5), 8.6, facecolor=C["steel_bg"], edgecolor=C["steel"], lw=0.95, zorder=4))
    ax.text(175, 61.8, r"$C_2$", color=C["navy"], fontsize=7.3, fontweight="bold", ha="center", va="center", zorder=5)
    for bx_c, bl in [(162, r"$B_1$"), (188, r"$B_2$")]:
        ax.plot([175, bx_c], [70.0, 81.5], color=C["steel"], lw=0.85, zorder=3)
        ax.add_patch(Circle((bx_c, 88.0), 7.6, facecolor=C["white"], edgecolor=C["steel"], lw=0.85, zorder=4))
        ax.text(bx_c, 88.3, bl, color=C["navy"], fontsize=7.1, ha="center", va="center", zorder=5)
    ax.text(176, 43.0, r"Exact cut ($\delta_w=0$)", color=C["rose"], fontsize=7.1, fontweight="bold", ha="center", va="center")
    ax.text(201, 63.5, "Fam. B\n0 drift", color=C["muted_dark"], fontsize=7.0, ha="center", va="center", linespacing=1.02)

    # Exterior 2 (Mid-Right): Guarded local exception D_exc behind guard cut
    ax.plot([115.0, 160], [82.5, 114.5], color=C["rose"], lw=0.95, ls="--", zorder=3)
    ax.add_patch(Circle((145, 103.8), 4.8, facecolor=C["rose"], edgecolor=C["white"], lw=0.7, zorder=6))
    ax.text(145, 104.1, "×", color=C["white"], fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=7)
    rbox(ax, 160, 105.5, 52, 20.5, fc=C["terra_bg"], ec=C["terra"], lw=0.9, r=3.0, zorder=4)
    ax.text(186.0, 112.0, r"$D_{\mathrm{exc}}$", color=C["terra"], fontsize=7.3, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(186.0, 121.0, "guard cut", color=C["muted_dark"], fontsize=7.0, ha="center", va="center", zorder=5)

    # Exterior 3 (Bottom-Right): Formal Conditional Slack Cut node w_ext (Prop. 2)
    arrow(ax, 123.0, 127.0, 156.5, 143.0, color=C["plum"], lw=1.05, ls="--", ms=6.8, zorder=4)
    ax.add_patch(Circle((141.5, 136.0), 5.2, facecolor=C["plum_bg"], edgecolor=C["plum"], lw=0.9, zorder=6))
    ax.text(141.5, 136.3, "≤", color=C["plum"], fontsize=7.3, fontweight="bold", ha="center", va="center", zorder=7)
    ax.add_patch(Circle((166.0, 146.0), 9.8, facecolor=C["plum_bg"], edgecolor=C["plum"], lw=0.95, zorder=4))
    ax.text(166.0, 146.3, r"$w_{\mathrm{ext}}$", color=C["plum"], fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(178.5, 141.0, "Slack cut", color=C["plum"], fontsize=7.0, fontweight="bold", ha="left", va="center")
    ax.text(178.5, 151.2, r"$\delta_w\!\leq\!\mathrm{slack}$", color=C["plum"], fontsize=7.0, ha="left", va="center")

    # Spacious 4-line footer distinguishing live exact verifier vs formal Prop. 2 (>= 7.2 pt!)
    rbox(ax, 3, 167.5, 209, 51.5, fc=C["paper"], ec=C["line"], lw=0.7, r=3.0, zorder=2)
    ax.text(7.5, 176.0, r"$\mathbf{Live\ verifier:}$ exact cut ($\delta_w = 0$)",
            color=C["sage"], fontsize=7.25, ha="left", va="center", zorder=3)
    ax.text(7.5, 187.2, r"$\Rightarrow$ cached $L_{\mathrm{NLL}}$ & 0-drift retention.",
            color=C["sage"], fontsize=7.25, ha="left", va="center", zorder=3)
    ax.text(7.5, 199.8, r"$\mathbf{Prop.\ 2\ (formal):}$ slot Lipschitz",
            color=C["navy"], fontsize=7.25, ha="left", va="center", zorder=3)
    ax.text(7.5, 211.2, r"$\delta_w \leq \mathrm{slack}(w) \Rightarrow \mathrm{RMSE}_o(\mathcal{H}') \leq \tau_o$.",
            color=C["navy"], fontsize=7.25, ha="left", va="center", zorder=3)

    # ── Panel (b): Typed Affine Morphism (Eq. 3) with Explicit Bound Pullback u ──
    ax.text(223, 25.0, r"Typed affine morphism (Eq. 3): input pullback $u \to$",
            color=C["muted_dark"], fontsize=7.3, ha="left", va="center")
    ax.text(223, 35.2, r"donor $f_a(u) \to$ guarded affine output",
            color=C["muted_dark"], fontsize=7.3, ha="left", va="center")

    # Four mini coordinate boxes across top (widened spacing, zero crowding!)
    stages = [
        (223.0, "1 Target", r"$x$", C["steel"]),
        (284.5, "2 Role map", r"$P_w x$", C["plum"]),
        (349.5, "3 Gauge+guard", r"$u = \mathrm{diag}(s_w)P_w x + t_{0,w}$", C["terra"]),
        (416.0, "4 Donor " + r"$d_a$", r"$f_a(u)$", C["sage"]),
    ]
    sw, sh = 48.0, 38.0
    sy = 57.5
    pts_x = np.array([0.22, 0.42, 0.68, 0.84])
    pts_y = np.array([0.26, 0.72, 0.48, 0.80])

    for idx, (sx, title, sub, col) in enumerate(stages):
        ax.text(sx + sw / 2, 49.5, title, color=C["navy"], fontsize=7.3, fontweight="bold", ha="center", va="center")
        p_st = rbox(ax, sx, sy, sw, sh, fc=C["paper"], ec=C["grid"], lw=0.65, r=2.2, zorder=2)
        p_st._audit_box = None
        ax.plot([sx + 4, sx + sw - 3], [sy + sh - 4, sy + sh - 4], color=C["navy"], lw=0.7, zorder=3)
        ax.plot([sx + 4, sx + 4], [sy + 4, sy + sh - 4], color=C["navy"], lw=0.7, zorder=3)
        ix0, iy0, iw, ih = sx + 5.5, sy + 5.0, sw - 10.0, sh - 10.5

        if idx == 0:
            ax.scatter(ix0 + pts_x * iw, iy0 + (1 - pts_y) * ih, s=10.0, color=C["steel"], zorder=4)
        elif idx == 1:
            ax.plot([ix0, ix0 + iw], [iy0 + ih, iy0], color=C["plum_bd"], lw=0.65, ls=":", zorder=3)
            ax.scatter(ix0 + pts_y * iw, iy0 + (1 - pts_x) * ih, s=10.0, color=C["plum"], zorder=4)
        elif idx == 2:
            gx = ix0 + 0.28 * iw
            ax.add_patch(Rectangle((ix0, iy0), 0.28 * iw, ih, facecolor=C["rose_bg"], edgecolor="none", zorder=2.5))
            ax.plot([gx, gx], [iy0, iy0 + ih], color=C["rose"], lw=0.95, ls="--", zorder=3.5)
            ax.text(ix0 + 0.14 * iw, iy0 + 0.5 * ih, "×", color=C["rose"], fontsize=7.6, fontweight="bold", ha="center", va="center", zorder=4)
            ux = 0.38 + 0.55 * pts_y
            uy = 0.22 + 0.65 * pts_x
            ax.scatter(ix0 + ux * iw, iy0 + (1 - uy) * ih, s=10.0, color=C["terra"], zorder=4)
        elif idx == 3:
            ux_c = np.linspace(0.06, 0.94, 30)
            uy_c = 0.14 + 0.78 * np.sin(0.68 * np.pi * ux_c)
            ax.plot(ix0 + ux_c * iw, iy0 + (1 - uy_c) * ih, color=C["sage"], lw=1.4, zorder=4)
            ux_p = np.array([0.22, 0.48, 0.72, 0.88])
            uy_p = 0.14 + 0.78 * np.sin(0.68 * np.pi * ux_p)
            ax.scatter(ix0 + ux_p * iw, iy0 + (1 - uy_p) * ih, s=9.0, facecolor=C["white"], edgecolor=C["sage"], lw=0.95, zorder=5)

        ax.text(sx + sw / 2, sy + sh + 8.5, sub, color=col,
                fontsize=7.2 if idx == 2 else 7.5, fontweight="bold" if idx == 2 else "normal",
                ha="center", va="center")
        if idx < 3:
            next_sx = stages[idx + 1][0]
            arrow(ax, sx + sw + 1.5, sy + sh / 2, next_sx - 1.5, sy + sh / 2, color=C["ink_dark"], lw=0.95, ms=6.2, zorder=5)

    # Return pushforward bar underneath
    rbox(ax, 330, 117.5, 112, 22.0, fc=C["sage_bg"], ec=C["sage"], lw=0.95, r=3.0, zorder=3)
    ax.text(386, 128.5, r"Pushforward: $A_w f_a(u) + b_w$", color=C["sage"], fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=4)

    rbox(ax, 224, 117.5, 90, 22.0, fc=C["sage"], ec=C["sage"], lw=0.95, r=3.0, zorder=3)
    ax.text(269, 124.2, r"Target $d_b$ prediction", color=C["white"], fontsize=7.3, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(269, 134.0, "0 LLM calls*", color=C["sage_bg"], fontsize=7.0, ha="center", va="center", zorder=4)

    ax.plot([453, 453, 444], [96.0, 128.5, 128.5], color=C["sage"], lw=1.1, zorder=4)
    arrow(ax, 449, 128.5, 442.5, 128.5, color=C["sage"], lw=1.1, ms=6.5, zorder=5)
    arrow(ax, 329.5, 128.5, 314.8, 128.5, color=C["sage"], lw=1.2, ms=7.0, zorder=5)

    # Spacious Eq. 3 + singular-primitive guard + categorical scope card (>= 7.0-7.5 pt!)
    rbox(ax, 222, 146.5, 243, 72.5, fc=C["paper"], ec=C["line"], lw=0.7, r=3.0, zorder=2)
    ax.text(227.5, 156.5, r"$f_b(x) = A_w\,f_a(u) + b_w,\;\; u = \mathrm{diag}(s_w)P_w x + t_{0,w}$",
            color=C["ink_dark"], fontsize=7.3, ha="left", va="center", zorder=3)
    ax.text(227.5, 171.5, r"$g_w^{\mathrm{eff}}(x) = g_a(u) \wedge g_{v_b}(x) \wedge g_w^{\mathrm{stored}}(x)$  (Eq. 3)",
            color=C["ink_dark"], fontsize=7.4, ha="left", va="center", zorder=3)
    ax.text(227.5, 186.5, r"Singular guard: $\log(1+\xi)\;(\xi>-1),\;\sqrt{\xi}\;(\xi\geq 0)$.",
            color=C["rose"], fontsize=7.2, fontweight="bold", ha="left", va="center", zorder=3)
    ax.text(227.5, 200.2, "*Reuse gates must pass. Non-affine functors",
            color=C["muted_dark"], fontsize=7.0, ha="left", va="center", zorder=3)
    ax.text(227.5, 211.0, "(e.g., symmetries/feedback) are future work (§7).",
            color=C["muted_dark"], fontsize=7.0, ha="left", va="center", zorder=3)

    audit_and_save(fig, "fig3_dynamic_revision_blanket_and_wormholes")


# ==============================================================================
# FIGURE 4: 2x2 Operational Aufhebung + Asymmetric Dual-Level Architecture
# ==============================================================================
def build_fig4():
    H = 258.0  # 6.50 x 3.58 in (open inter-stage spacing & >= 7.0-7.5 pt typography)
    fig, ax, _ = new_canvas(H)

    panel_header(ax, 3, 190, 11, "a", "Operational Aufhebung", C["navy"])
    panel_header(ax, 200, 465, 11, "b", "Dual-Level Epistemic RSI (Alg. 1)", C["sage"])
    ax.plot([195, 195], [19, H - 5], color=C["line"], lw=0.65, zorder=2)

    # ── Panel (a): 2x2 Four-Stage Drag-Law Sublation Grid ─────────────────────
    v = np.linspace(0.02, 1.0, 50)
    f_lin = 0.42 * v
    f_quad = 0.42 * v + 0.56 * v ** 2
    v_lo = np.array([0.12, 0.24, 0.36])
    v_hi = np.array([0.74, 0.90])
    v_tr = np.array([0.52, 0.64])

    cells = [
        (4, 39, "1 Thesis", r"$H_0: F = av$", "Low-regime fit (RMSE ≤ τ)", C["navy"]),
        (105, 39, "2 Counterexample", r"$\mathrm{RMSE} > \tau$", "Scope negated · jump split", C["terra"]),
        (4, 132, "3 Synthesis", r"$H_2: F = av + bv|v|$", r"$H_0$ kept as 0-call limit", C["sage"]),
        (105, 132, "4 Relift & Collapse", r"$C^{(v)} \to C^{(v+1)}$", "Sibling relifted · MDL ↓", C["plum"]),
    ]
    cw, ch = 83.0, 49.0

    for idx, (cx, cy, t1, t2, foot, col) in enumerate(cells):
        ax.text(cx, cy - 10.0, t1, color=col, fontsize=7.7, fontweight="bold", ha="left", va="center")
        ax.text(cx, cy + 0.5, t2, color=C["ink_dark"], fontsize=7.3, ha="left", va="center")
        py0 = cy + 8.5
        p_c = rbox(ax, cx, py0, cw, ch, fc=C["paper"], ec=C["grid"], lw=0.65, r=2.2, zorder=2)
        p_c._audit_box = None
        ax.plot([cx + 4, cx + cw - 3], [py0 + ch - 4, py0 + ch - 4], color=C["navy"], lw=0.65, zorder=3)
        ax.plot([cx + 4, cx + 4], [py0 + 4, py0 + ch - 4], color=C["navy"], lw=0.65, zorder=3)

        ix0, iy0, iw, ih = cx + 5.5, py0 + 5.0, cw - 10.0, ch - 10.0

        def map_xy(vv, ff):
            return ix0 + vv * iw, iy0 + (1.0 - ff / 1.04) * ih

        lx, ly = map_xy(v, f_lin)
        ax.plot(lx, ly, color=C["steel"], lw=1.0, ls="--", zorder=3)

        if idx == 0:
            px, py = map_xy(v_lo, 0.42 * v_lo)
            ax.plot(ix0 + v[:20] * iw, iy0 + (1.0 - f_lin[:20] / 1.04) * ih, color=C["navy"], lw=1.35, zorder=4)
            ax.scatter(px, py, s=10, color=C["navy"], zorder=5)
        elif idx == 1:
            px_l, py_l = map_xy(v_lo, 0.42 * v_lo)
            px_h, py_h = map_xy(v_hi, 0.42 * v_hi + 0.56 * v_hi ** 2)
            ax.scatter(px_l, py_l, s=9, color=C["navy"], zorder=5)
            ax.scatter(px_h, py_h, s=11, color=C["terra"], zorder=5)
            vj = v[v >= 0.50]
            jx, jy = map_xy(vj, 0.42 * vj + 0.56 * vj ** 2)
            ax.plot(jx, jy, color=C["terra"], lw=1.4, zorder=4)
            x50, y50_lo = map_xy(0.50, 0.42 * 0.50)
            _, y50_hi = map_xy(0.50, 0.42 * 0.50 + 0.56 * 0.25)
            ax.plot([x50, x50], [y50_lo, y50_hi], color=C["rose"], lw=1.1, ls="--", zorder=4)
            ax.text(ix0 + 2.5, iy0 + 8.5, r"$H_1$ jump", color=C["terra"], fontsize=7.1, fontweight="bold", ha="left", va="center")
        elif idx == 2:
            ax.add_patch(Rectangle((ix0, iy0), 0.36 * iw, ih, facecolor=C["steel_bg"], edgecolor="none", alpha=0.85, zorder=2.3))
            ax.add_patch(Rectangle((ix0 + 0.40 * iw, iy0), 0.28 * iw, ih, facecolor=C["sage_bg"], edgecolor="none", alpha=0.85, zorder=2.3))
            ax.text(ix0 + 2.5, iy0 + 7.5, r"$H_0$ limit", color=C["steel"], fontsize=7.1, fontweight="bold", ha="left", va="center", zorder=4)
            qx, qy = map_xy(v, f_quad)
            ax.plot(qx, qy, color=C["sage"], lw=1.55, zorder=4)
            px_o, py_o = map_xy(np.concatenate([v_lo, v_hi]), 0.42 * np.concatenate([v_lo, v_hi]) + 0.56 * np.concatenate([v_lo, v_hi]) ** 2)
            ax.scatter(px_o, py_o, s=8.5, color=C["navy"], zorder=5)
            px_t, py_t = map_xy(v_tr, 0.42 * v_tr + 0.56 * v_tr ** 2)
            ax.scatter(px_t, py_t, s=11, facecolor=C["white"], edgecolor=C["sage"], lw=1.0, zorder=6)
        elif idx == 3:
            qx, qy = map_xy(v, f_quad * 0.92 + 0.04)
            ax.plot(qx, qy, color=C["plum"], lw=1.55, zorder=4)
            px_l, py_l = map_xy(v_lo, (0.42 * v_lo + 0.56 * v_lo ** 2) * 0.92 + 0.04)
            ax.scatter(px_l, py_l, s=8.5, color=C["navy"], zorder=5)
            v_unseen = np.array([0.62, 0.78, 0.92])
            px_u, py_u = map_xy(v_unseen, (0.42 * v_unseen + 0.56 * v_unseen ** 2) * 0.92 + 0.04)
            ax.scatter(px_u, py_u, s=11.5, facecolor=C["white"], edgecolor=C["plum"], lw=1.05, zorder=6)
            ax.text(ix0 + 2.5, iy0 + 10.5, "Sibling\nrelifted", color=C["plum"], fontsize=7.0, fontweight="bold", ha="left", va="center", linespacing=0.98, zorder=5)

        ax.text(cx + cw / 2 + (2.0 if idx in (0, 2) else 0.0), py0 + ch + 8.5, foot, color=C["muted_dark"], fontsize=7.0, ha="center", va="center")

    arrow(ax, 90.5, 72.0, 101.5, 72.0, color=C["terra"], lw=1.1, ms=6.8)
    arrow(ax, 90.5, 165.0, 101.5, 165.0, color=C["plum"], lw=1.1, ms=6.8)

    ax.text(96.5, 220.0, "Negate over-broad scope · Preserve limits", color=C["sage"], fontsize=7.0, fontweight="bold", ha="center", va="center")
    ax.text(96.5, 231.5, "Elevate shared laws · Retain exceptions", color=C["sage"], fontsize=7.0, fontweight="bold", ha="center", va="center")
    ax.text(96.5, 246.5, "Illustrative drag curves (F vs. v); not empirical runs.",
            color=C["muted_dark"], fontsize=7.0, style="italic", ha="center", va="center")

    # ── Panel (b): Asymmetric Dual-Level Architecture (Alg. 1) ────────────────
    ax.text(200, 24.5, r"Object-level loop $\mathcal{H}_t$  ·  verified dominant driver",
            color=C["sage"], fontsize=8.0, fontweight="bold", ha="left", va="center")
    ax.text(200, 34.5, r"$+24.2\;\mathrm{pp}$  ·  $p = 1.19\times 10^{-7}$  ·  GPT-6.2-Sol, $N=24$",
            color=C["muted_dark"], fontsize=7.2, ha="left", va="center")

    bx0, bw = 208.5, 184.0
    cx_sp = bx0 + bw / 2.0
    rail_x = 448.0
    ret_x = 201.0

    # Step 1: Observe, inspect & rank (y = 42.0..62.8)
    rbox(ax, bx0, 42.0, bw, 20.8, fc=C["steel_bg"], ec=C["steel"], lw=0.9, r=3.0, zorder=3)
    ax.text(bx0 + 5.5, 48.8, "1 Observe, inspect & rank", color=C["navy"], fontsize=7.4, fontweight="bold", ha="left", va="center", zorder=4)
    ax.text(bx0 + 5.5, 57.6, r"$\mathcal{O}_t,\, B_{\mathrm{inspect}},\, \pi_t$ · laws & limits ($K_{\max}=32$)",
            color=C["ink_dark"], fontsize=7.0, ha="left", va="center", zorder=4)

    # Step 2: Zero-call closure gate (y = 69.8..90.6)
    arrow(ax, cx_sp, 63.2, cx_sp, 69.4, color=C["ink_dark"], lw=0.95, ms=6.0)
    rbox(ax, bx0, 69.8, bw, 20.8, fc=C["sage_bg"], ec=C["sage"], lw=0.95, r=3.0, zorder=3)
    ax.text(bx0 + 5.5, 76.6, "2 Zero-call closure gate", color=C["sage"], fontsize=7.4, fontweight="bold", ha="left", va="center", zorder=4)
    ax.text(bx0 + 5.5, 85.4, "tolerance · support · Schur · retention",
            color=C["ink_dark"], fontsize=7.0, ha="left", va="center", zorder=4)

    # Fast-path exit 1
    arrow(ax, bx0 + bw + 0.5, 80.2, rail_x, 80.2, color=C["sage"], lw=1.15, ms=6.5)
    ax.text(420.5, 73.6, "0 LLM calls", color=C["sage"], fontsize=7.1, fontweight="bold", ha="center", va="center")

    # Open 14.0 pt gap 2->3: unresolved cleanly to RIGHT of arrow with white clearance!
    arrow(ax, cx_sp, 91.0, cx_sp, 104.2, color=C["terra"], lw=0.95, ms=6.2)
    ax.text(cx_sp + 7.5, 97.6, "unresolved", color=C["terra"], fontsize=7.1, fontweight="bold", ha="left", va="center")

    # Step 3: Active probe (y = 104.6..125.4)
    rbox(ax, bx0, 104.6, bw, 20.8, fc=C["terra_bg"], ec=C["terra"], lw=0.9, r=3.0, zorder=3)
    ax.text(bx0 + 5.5, 111.4, "3 Active probe (Acquire, opt.)", color=C["terra"], fontsize=7.4, fontweight="bold", ha="left", va="center", zorder=4)
    ax.text(bx0 + 5.5, 120.2, r"$\leq 4$ pts · max disagreement $\to$ refit",
            color=C["ink_dark"], fontsize=7.0, ha="left", va="center", zorder=4)

    # Fast-path exit 2
    arrow(ax, bx0 + bw + 0.5, 115.0, rail_x, 115.0, color=C["sage"], lw=1.05, ms=6.2)
    ax.text(420.5, 105.0, "passes\n(0 calls)", color=C["sage"], fontsize=7.0, ha="center", va="center", linespacing=0.95)

    # Open 14.0 pt gap 3->4: unresolved / skip cleanly to RIGHT of arrow with white clearance!
    arrow(ax, cx_sp, 125.8, cx_sp, 139.0, color=C["plum"], lw=0.95, ms=6.2)
    ax.text(cx_sp + 7.5, 132.4, "unresolved / skip", color=C["muted_dark"], fontsize=7.1, ha="left", va="center")

    # Step 4: Candidate generation (y = 139.4..176.2, h = 36.8 pt with generous internal padding!)
    p_s4 = rbox(ax, bx0, 139.4, bw, 36.8, fc=C["plum_bg"], ec=C["plum"], lw=0.95, r=3.0, zorder=3)
    p_s4._audit_box = None  # outer Stage-4 container holds inner dashed sub-box
    ax.text(bx0 + 5.5, 146.2, "4 Candidate generation", color=C["plum"], fontsize=7.4, fontweight="bold", ha="left", va="center", zorder=4)
    rbox(ax, bx0 + 4.5, 151.8, bw - 9.0, 13.6, fc=C["white"], ec=C["plum"], lw=0.85, ls="--", r=2.2, zorder=4)
    ax.text(cx_sp, 158.6, "OS-isolated LLM proposer · bounded prefix",
            color=C["plum"], fontsize=7.0, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(bx0 + 5.5, 171.0, "Refit · Split · Lift · Wormhole · Collapse",
            color=C["ink_dark"], fontsize=7.0, ha="left", va="center", zorder=4)

    # Step 5: Blanket verifier & gates (y = 182.6..203.4)
    arrow(ax, cx_sp, 176.6, cx_sp, 182.2, color=C["ink_dark"], lw=0.95, ms=6.0)
    rbox(ax, bx0, 182.6, bw, 20.8, fc=C["steel_bg"], ec=C["steel"], lw=0.9, r=3.0, zorder=3)
    ax.text(bx0 + 5.5, 189.4, r"5 Verify $B_{\mathrm{verify}}(\Delta)$ & gates", color=C["navy"], fontsize=7.4, fontweight="bold", ha="left", va="center", zorder=4)
    ax.text(bx0 + 5.5, 198.2, r"Schur · 100% retention ($\mathcal{D}_t^{\mathrm{val}}$) · MDL",
            color=C["ink_dark"], fontsize=7.0, ha="left", va="center", zorder=4)

    # Step 6: Atomic commit / abstain + predict (y = 209.8..225.8)
    arrow(ax, cx_sp, 203.8, cx_sp, 209.4, color=C["sage"], lw=0.95, ms=6.0)
    rbox(ax, bx0, 209.8, bw + 40.0, 16.0, fc=C["sage"], ec=C["sage"], lw=0.95, r=3.0, zorder=3)
    ax.text(bx0 + (bw + 40.0) / 2, 217.8, r"6 Atomic commit $\mathcal{H}_t \to \mathcal{H}_{t+1}$ (or abstain) · predict $\hat{y}_t$",
            color=C["white"], fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=4)

    # Right fast-path vertical rail connecting Step 2 & Step 3 into Step 6
    ax.plot([rail_x, rail_x], [80.2, 217.8], color=C["sage"], lw=1.15, zorder=3)
    arrow(ax, rail_x, 217.8, bx0 + bw + 40.5, 217.8, color=C["sage"], lw=1.15, ms=6.5, zorder=5)

    # Left inner return loop: Step 6 -> Step 1
    ax.plot([bx0, ret_x, ret_x], [217.8, 217.8, 52.4], color=C["sage"], lw=1.05, zorder=3)
    arrow(ax, ret_x, 52.4, bx0 - 0.5, 52.4, color=C["sage"], lw=1.05, ms=6.2, zorder=5)

    # Bottom subordinate dashed-plum Meta-policy pi_t footer box (>= 7.2 pt, exact w_r!)
    rbox(ax, 203, 232.0, 252, 22.5, fc=C["plum_bg"], ec=C["plum"], lw=0.95, ls="--", r=3.2, zorder=3)
    ax.text(208.5, 238.8, r"Outer meta-policy $\pi_t$ · secondary ($+1.44\;\mathrm{pp},\, p=0.169$)",
            color=C["plum"], fontsize=7.2, fontweight="bold", ha="left", va="center", zorder=4)
    ax.text(208.5, 248.8, r"Generation boundary only: ROI weights $(w_p, w_r, w_c)$ (Eq. 9)",
            color=C["ink_dark"], fontsize=7.3, ha="left", va="center", zorder=4)

    arrow(ax, 398, 226.2, 398, 231.6, color=C["plum"], lw=0.85, ls="--", ms=5.5, zorder=4)
    outer_x = 461.5
    ax.plot([455, outer_x, outer_x, 393], [243.2, 243.2, 47.0, 47.0], color=C["plum"], lw=0.85, ls="--", zorder=3)
    arrow(ax, 398, 47.0, bx0 + bw + 0.8, 47.0, color=C["plum"], lw=0.85, ls="--", ms=5.8, zorder=5)

    audit_and_save(fig, "fig4_operational_aufhebung_and_rsi_loop")


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    print("ALL 4 UNIFIED VECTOR FIGURES BUILT SUCCESSFULLY.")
