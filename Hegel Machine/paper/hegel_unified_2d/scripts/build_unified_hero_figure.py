#!/usr/bin/env python3
"""Draw the two-axis overview and share print geometry and checks with Figs. 13–16."""
from __future__ import annotations

import json
import os
import re
import tempfile
from io import BytesIO
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "docs" / "evidence"
FIGURES = Path(__file__).resolve().parents[1] / "figures"
PREVIEWS = FIGURES / "previews"
PREVIEWS.mkdir(parents=True, exist_ok=True)
# Confine even transient font caches to the figure directory.
_cache = tempfile.TemporaryDirectory(dir=PREVIEWS)
os.environ["MPLCONFIGDIR"] = _cache.name

import fitz
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon

W_IN = 480.0 / 72.0
W_PT = W_IN * 72
DPI = 180

NAVY, INK, MUTED, GRID, BORDER = "#1E3A5F", "#243447", "#5A6B7D", "#ECEFF2", "#D4DCE6"
SAGE, STEEL, TERRA, PLUM = "#2B6E63", "#4B7299", "#B86437", "#5A5296"
OCHRE, SLATE, ROSE = "#B8843F", "#7B8A9B", "#A8424D"
SAGE_BG, STEEL_BG, TERRA_BG, PLUM_BG = "#EBF4F2", "#EEF3F8", "#FBF3EC", "#F1EFFA"
WHITE = "#FFFFFF"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "mathtext.fontset": "stix", "font.size": 8,
    "pdf.fonttype": 42, "ps.fonttype": 42, "path.simplify": False,
    "axes.labelcolor": INK, "axes.labelsize": 8.2, "axes.edgecolor": BORDER,
    "axes.linewidth": .8, "axes.axisbelow": True, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6, "legend.fontsize": 7.6, "legend.frameon": False,
    "axes.facecolor": WHITE, "figure.facecolor": WHITE, "savefig.facecolor": WHITE,
    "savefig.bbox": None, "lines.solid_capstyle": "round",
})

# Guard against leaking internal runner or temporary tokens into artwork.
EXCLUDED = re.compile(
    r"\b(?:bwrap|pytest|stale_regret|Oracle_NoModel)\b",
    re.IGNORECASE,
)


def read_json(relative):
    return json.loads((EVIDENCE / relative).read_text(encoding="utf-8"))


def canvas(height):
    """Use top-down physical points on the editorial layer. Plots retain data units."""
    fig = plt.figure(figsize=(W_IN, height / 72), dpi=DPI)
    page = fig.add_axes([0, 0, 1, 1])
    page.set(xlim=(0, W_PT), ylim=(height, 0))
    page.set_axis_off()
    return fig, page


def plot_area(fig, left, top, right, bottom, grid="y"):
    height = fig.get_figheight() * 72
    ax = fig.add_axes([left / W_PT, 1 - bottom / height,
                       (right - left) / W_PT, (bottom - top) / height])
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.4, width=.65, color=SLATE, pad=2.5)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=.75)
    return ax


def label(page, x, y, text, size=8, color=INK, bold=False, align="left", **kwargs):
    return page.text(x, y, text, fontsize=size, color=color,
                     fontweight="bold" if bold else "normal",
                     va="center", ha=align, zorder=7, **kwargs)


def rule(page, x0, x1, y, color=BORDER, lw=.7):
    page.plot((x0, x1), (y, y), lw=lw, color=color)


def box(page, x, y, w, h, fill, edge="none", radius=2.5):
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                           facecolor=fill, edgecolor=edge, lw=.65)
    page.add_patch(patch)
    return patch


def header(page, x0, x1, letter, title, color=NAVY, top=2):
    box(page, x0, top, 12, 12, color)
    label(page, x0 + 6, top + 5.7, letter, 8.5, WHITE, True, "center")
    label(page, x0 + 17, top + 6, title, 9.2, NAVY, True)
    rule(page, x0, x1, top + 15.5, NAVY, .8)


def check_layout(fig):
    """Audit every pair, including cross-panel pairs, labels, ticks and legends."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = list(fig.texts)
    boxes = []
    for ax in fig.axes:
        texts.extend(ax.texts)
        boxes.extend(p.get_window_extent(renderer) for p in ax.patches
                     if isinstance(p, FancyBboxPatch))
        if ax.axison:
            texts.extend([ax.title, ax.xaxis.label, ax.yaxis.label,
                          *ax.get_xticklabels(), *ax.get_yticklabels()])
        if ax.get_legend():
            texts.extend(ax.get_legend().get_texts())
    visible = [t for t in texts if t.get_visible() and t.get_text().strip()]
    bboxes = [(t.get_text(), t.get_window_extent(renderer)) for t in visible]
    errors = []
    for name, bb in bboxes:
        if not fig.bbox.contains(bb.x0, bb.y0) or not fig.bbox.contains(bb.x1, bb.y1):
            errors.append(f"outside page {name!r}")
        for container in boxes:
            if bb.overlaps(container) and not (
                    container.contains(bb.x0, bb.y0) and container.contains(bb.x1, bb.y1)):
                errors.append(f"box edge {name!r}")
    for (a, ra), (b, rb) in combinations(bboxes, 2):
        if ra.overlaps(rb):
            errors.append(f"overlap {a!r} / {b!r}")
    if min(t.get_fontsize() for t in visible) < 7.5:
        errors.append("undersized text")
    if errors:
        raise ValueError("\n".join(errors))
    return len(visible)


def publish(fig, stem):
    """Check the final PDF stream before writing. Render previews from that stream."""
    ntexts = check_layout(fig)
    buf = BytesIO()
    fig.savefig(buf, format="pdf", metadata={"CreationDate": None})
    plt.close(fig)
    pdf = buf.getvalue()
    with fitz.open(stream=pdf, filetype="pdf") as doc:
        page = doc[0]
        if len(doc) != 1 or abs(page.rect.width - W_PT) > .01:
            raise ValueError("Unexpected print geometry")
        if page.get_images(full=True) or page.get_image_info() or b"/Subtype /Image" in pdf:
            raise ValueError("Embedded raster")
        if any(f[2] != "Type0" or f[1] != "ttf" for f in page.get_fonts()):
            raise ValueError(f"Unexpected fonts {page.get_fonts()}")
        if EXCLUDED.search(" ".join(page.get_text().split())):
            raise ValueError("Internal terminology in print")
        # Cross-check after typesetting. A single text operation may span
        # several fonts, including simultaneous subscripts and superscripts.
        spans = page.get_texttrace()
        operations = {}
        for span in spans:
            operations.setdefault(span["seqno"], fitz.Rect()).include_rect(span["bbox"])
        if any(a.intersects(b) for a, b in combinations(operations.values(), 2)):
            raise ValueError("Overlapping PDF labels")
        if any(not page.rect.contains(bb) for bb in operations.values()):
            raise ValueError("PDF label outside the page")
        smallest = min(span["size"] for span in spans)
        if smallest < 7.5:
            raise ValueError(f"Undersized PDF glyph {smallest}")
        # Matplotlib advertises unused image procedure sets even on vector-only
        # pages. Drop these declarations after checking the actual page resources.
        resources = doc.xref_get_key(page.xref, "Resources")[1]
        doc.xref_set_key(int(resources.split()[0]), "ProcSet", "[/PDF /Text]")
        pdf = doc.tobytes(no_new_id=True)
        preview = page.get_pixmap(dpi=DPI, alpha=False)
        print(f"{stem}  {page.rect.width:g} × {page.rect.height:g} pt  "
              f"{ntexts} labels  min {smallest:.2f} pt  "
              "0 overlaps, box hits, overflows, rasters or excluded terms")
    (FIGURES / f"{stem}.pdf").write_bytes(pdf)
    preview.save(str(PREVIEWS / f"{stem}.png"))


def load_guard():
    data = read_json("m13_m2b_real_science_guard/m2b_real_science_guard_summary.json")
    archive = data["b1_3a"]
    names = ("G0", "G_always_fallback_matched", "G1_matched_blend", "G1")
    fields = ("mean_rmse_over_tol", "cvar_90_rmse_over_tol", "composite_catastrophes")
    pooled = archive["pooled"]
    count = len(archive["probes"])
    if any(pooled[key]["n_probes"] != count for key in names):
        raise ValueError("Guard arms do not share the probe count")
    metrics = np.array([[pooled[key][f] for key in names] for f in fields])
    return metrics, len(archive["lineages"]), count, data["b1_3b"]


def amortization():
    data = read_json("u4_conf_stage1_gpt62_astra_ultra_n16_20261203_v2/u4_summary.json")
    results = []
    for arm in ("11_U4_FullHegel", "Strong_Online_MemoryArchive"):
        streams = [s for s in data["streams"] if s["arm"] == arm]
        if not len(streams) == len({s["lineage_id"] for s in streams}) == data["n_lineages"]:
            raise ValueError("Incomplete Astra arm")
        calls = np.array([[e["llm_calls_in_episode"] for e in s["episode_timeline"]]
                          for s in streams])
        closures = sum(e["zero_call_closed"] for s in streams for e in s["episode_timeline"])
        curve = calls.mean(axis=0).cumsum() / np.arange(1, calls.shape[1] + 1)
        results.append((curve, calls.sum(), closures / calls.size))
    return data["n_lineages"], results


def arrow(page, start, end, color, lw=1.1, scale=7, **kwargs):
    page.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=scale,
                                   color=color, linewidth=lw, shrinkA=0, shrinkB=0,
                                   zorder=2, **kwargs))


def node(page, x, y, r, edge, fill=WHITE, lw=1.15):
    page.add_patch(Circle((x, y), r, ec=edge, fc=fill, lw=lw, zorder=4))


def schematic(page):
    header(page, 3, 271, "a", "Two orthogonal epistemic axes")
    arrow(page, (10, 134), (10, 24), SAGE, 1.55, 9)
    arrow(page, (10, 134), (269, 134), STEEL, 1.55, 9)
    node(page, 10, 134, 3.3, NAVY, NAVY)
    label(page, 23, 30, "Contract maintenance", 9.3, SAGE, True)
    label(page, 147, 29, r"$\mathcal{H}_t^{2\mathrm{D}}$", 13, SAGE)
    for y in (54, 85, 117):
        node(page, 10, y, 2.7, SAGE)
    for y in (69.5, 100.5):
        rule(page, 65, 267, y, GRID)

    # Guard, rival margin and crossed observations along the maintenance axis.
    page.add_patch(Polygon([(29, 47), (39, 43), (49, 47), (48, 57), (45, 61),
                            (39, 65), (33, 61), (30, 57)],
                           closed=True, edgecolor=SAGE, facecolor=SAGE_BG, lw=1.15))
    page.plot([34, 38, 44], [54, 58, 50], color=SAGE, lw=1.65)
    label(page, 65, 48, "Extrapolation guard", 8.5, SAGE, True)
    label(page, 170, 47.5, r"$g_v(x)$", 11.5, SAGE)
    label(page, 65, 60, "EVSI-guided diagnostics and selective repair", 8.1)
    page.plot([26, 52], [85, 85], lw=1, color=SLATE)
    for x, c in [(29, TERRA), (49, SAGE)]:
        page.plot([x, x], [79, 91], lw=1.1, color=c)
        node(page, x, 85, 2.4, c, c)
    arrow(page, (33, 85), (45, 85), SAGE, 1.2, 6)
    label(page, 65, 78.5, "Margin renewal certificates", 8.5, SAGE, True)
    label(page, 65, 91, r"$m_{aj} > \rho_{aj} + B'_{aj}$", 11.5)
    label(page, 178, 91, r"$\mathrm{dep}(k)$ interface", 7.9, NAVY, True)
    for y in (109, 124):
        for z in (109, 124):
            page.plot([29, 49], [y, z], color=STEEL if y == z else SAGE,
                      ls="--" if y == z == 124 else "-", lw=1.1)
        node(page, 29, y, 2.8, STEEL, STEEL_BG)
        node(page, 49, y, 2.8, SAGE, SAGE_BG)
    label(page, 65, 110, "Observation contract", 8.4, SAGE, True)
    label(page, 169, 110, r"$\mathcal{M}_t$", 11.5, SAGE)
    label(page, 187, 110, r"Crossed calibration $\hat{\gamma}$", 7.9)
    label(page, 65, 124, "Decoder and policy contracts", 8.1)
    label(page, 192, 124, r"$\mathcal{K}_t$", 11.5)

    label(page, 10, 146, "Theory sublation", 9.3, STEEL, True)
    label(page, 108, 146, "Living Theory Graph", 8.5, NAVY, True)
    label(page, 211, 145, r"$\mathcal{H}_t$", 12, NAVY)
    label(page, 50, 160, "Concept contracts", 7.9, INK, True, "center")
    label(page, 135, 160, "Typed wormholes", 7.9, INK, True, "center")
    label(page, 225, 160, "Revision blanket", 7.9, INK, True, "center")
    for i, x in enumerate((24, 74), start=1):
        node(page, x, 182, 13, STEEL, STEEL_BG)
        label(page, x, 182, rf"$C^{{({i})}}$", 11.5, NAVY, align="center")
    arrow(page, (40, 182), (58, 182), STEEL)
    arrow(page, (90, 182), (193, 182), PLUM, 1.2, 8, connectionstyle="arc3,rad=-.21",
          linestyle=(0, (3, 2)))
    label(page, 139, 181, r"$w$", 10.5, PLUM, align="center")
    label(page, 139, 192, "Cross-domain", 7.9, PLUM, align="center")
    for w, h, c, fc in [(57, 29, STEEL, STEEL_BG), (29, 17, SAGE, SAGE_BG)]:
        page.add_patch(Ellipse((225, 182), w, h, lw=.9, ec=c, fc=fc))
    page.plot([204, 219, 230, 245], [182, 179, 185, 180], color=SLATE, lw=1)
    for x, y, c in [(204, 182, STEEL), (219, 179, SAGE), (230, 185, SAGE), (245, 180, STEEL)]:
        node(page, x, y, 2.3, c, c)
    label(page, 225, 204, r"$B_{\mathrm{edit}}\subseteq B_{\mathrm{verify}}$", 11.5, NAVY, align="center")
    label(page, 225, 216, "Dynamic, fault-audited", 7.9, MUTED, align="center")
    arrow(page, (74, 197), (74, 205), STEEL, .95, 6)
    label(page, 83, 214, "Zero-call limiting cases preserved", 7.9, NAVY, True, "center")
    box(page, 4, 225, 266, 21, STEEL_BG, BORDER, 4)
    label(page, 37, 235.5, "Exact passive reduction", 8.3, NAVY, True)
    label(page, 172, 235.5, r"$\Pi(T_{2\mathrm{D}}) = T_1$", 12, NAVY)


def signatures(fig, page):
    header(page, 285, 477, "b", "Empirical signatures", SAGE)
    page.plot([278, 278], [3, 246], color=BORDER, lw=.65)
    n, ((hegel, hc, zc), (flat, fc, _)) = amortization()
    episodes = np.arange(len(hegel))
    label(page, 285, 29, "Cumulative calls per episode", 8.4, NAVY, True)
    label(page, 285, 41, f"GPT-6.2-Astra  ·  N = {n}  ·  {len(episodes)} episodes", 7.9, MUTED)
    ax = plot_area(fig, 305, 50, 407, 97)
    ax.fill_between(episodes, hegel, flat, color=SAGE_BG)
    for ys, col, ls in [(flat, STEEL, "--"), (hegel, SAGE, "-")]:
        ax.plot(episodes, ys, color=col, lw=1.55, ls=ls)
        ax.plot(episodes[-1], ys[-1], "o", ms=4.1, color=col, mec=WHITE, mew=.55)
    ax.set(xlim=(-.5, episodes[-1]+.65), ylim=(.36, 1.13), yticks=[.5, 1.],
           xticks=np.r_[episodes[::6], episodes[-1]])
    label(page, 413, 57, "Flat Archive", 7.9, STEEL, True)
    label(page, 413, 68, f"{flat[-1]:.2f}", 8, STEEL)
    label(page, 413, 81, "Hegel", 7.9, SAGE, True)
    label(page, 413, 92, f"{hegel[-1]:.2f}  (−{1-hc/fc:.0%})", 7.9, SAGE, True)
    label(page, 285, 120, f"Peak {hegel.max():.2f} → {hegel[-1]:.2f}", 7.9, INK, True)
    label(page, 477, 120, f"{zc:.1%} zero-call closure", 7.9, SAGE, True, "right")
    rule(page, 285, 477, 130)
    (means, tails, fails), lineages, probes, _ = load_guard()
    label(page, 285, 140, "Extrapolation risk", 8.4, NAVY, True)
    label(page, 477, 140, "CVaR90  ·  log scale", 7.9, MUTED, align="right")
    label(page, 285, 152, f"{lineages} frozen real-world lineages  ·  {probes} probes", 7.9, MUTED)
    bars = plot_area(fig, 387, 160, 452, 205, grid="x")
    bars.set_xscale("log")
    bars.set(xlim=(1, 52), ylim=(2.5, -.5))
    bars.set_xticks([1, 10, 50], labels=["1", "10", "50"])
    bars.minorticks_off()
    bars.spines["left"].set_visible(False)
    bars.set_yticks([])
    for i, (name, col) in enumerate([("Unguarded Graph", TERRA),
                                     ("Matched Always-Fallback", STEEL),
                                     ("Matched Selective Guard", SAGE)]):
        y = 167.5 + 15*i
        label(page, 285, y, name, 8, INK, fontstretch="condensed")
        bars.barh(i, tails[i]-1, left=1, height=.56, color=col)
        label(page, 477, y, f"{tails[i]:.3g}", 7.9, col, True, "right")
    label(page, 285, 229, f"Mean NRMSE   {means[0]:.2f} → {means[2]:.2f}", 8, SAGE, True)
    label(page, 285, 241, f"Composite failures   {fails[0]:.0f} → {fails[2]:.0f}", 8, SAGE, True)
    print(f"Astra calls {hc}/{fc}, closure {zc:.6%}. Guard metrics\n{np.array([means, tails, fails])}")


def main():
    fig, page = canvas(249)
    schematic(page)
    with mpl.rc_context({"xtick.labelsize": 8, "ytick.labelsize": 8}):
        signatures(fig, page)
    publish(fig, "fig1_two_axis_overview")


if __name__ == "__main__":
    main()
