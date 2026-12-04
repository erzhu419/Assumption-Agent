#!/usr/bin/env python3
"""Hand-crafted Native Vector SVG -> PDF Theoretical Logic Figures (Figures 1-4).

Redesigned from first principles incorporating Gemini Web Neon's Tier-S visual
editorial critique:
  - Zero code-agent / benchmark leakage (no Stage U4, Z04/Z05/Z06, bwrap, SHA-256,
    ctx_t, v1->v2, limiting_case, or raw experimental percentages).
  - True typographic vector subscripts (zero raw ASCII underscores).
  - High whitespace ratio (>=30%), zero bullet-list walls, 5-second visual hierarchy.
  - Explicit <polygon> arrowheads (PyMuPDF ignores SVG <marker>).
  - Zero <tspan> inside text-anchor="middle" (safe twin-<text> / start-anchor helpers).
"""
from __future__ import annotations

import math
from pathlib import Path
from xml.sax.saxutils import escape
import fitz

BASE = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u4-perf-t2400/Hegel Machine")
FIG_DIR = BASE / "paper" / "hegel_u4_arxiv" / "figures"
SVG_DIR = FIG_DIR / "svg_src"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SVG_DIR.mkdir(parents=True, exist_ok=True)

# Unified Nature / Scandinavian Editorial Palette (100% matched to Figures 5-9 & LaTeX)
C = {
    "navy": "#1E3A5F",
    "ink": "#243447",
    "muted": "#5A6B7D",
    "slate": "#94A3B8",
    "border": "#D4DCE6",
    "surface": "#F7F9FC",
    "white": "#FFFFFF",
    "sage": "#2B6E63",
    "sage_bg": "#EBF4F2",
    "sage_bd": "#9CC8BF",
    "steel": "#4B7299",
    "steel_bg": "#EEF3F8",
    "steel_bd": "#AFC4DA",
    "plum": "#5A5296",
    "plum_bg": "#F2F0FA",
    "plum_bd": "#BEB8DF",
    "terra": "#B86437",
    "terra_bg": "#FBF3EC",
    "terra_bd": "#E2B59A",
    "ochre": "#A8742A",
    "ochre_bg": "#FAF2E3",
    "ochre_bd": "#DEC193",
    "rose": "#A8424D",
    "rose_bg": "#FDF1F2",
    "rose_bd": "#DF9FA6",
}

FONT = "DejaVu Sans, Helvetica, Arial, sans-serif"


def svg_wrap(w: int, h: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}">\n'
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="{C["white"]}"/>\n'
        f'{body}\n</svg>\n'
    )


def rect(x, y, w, h, fill=C["white"], stroke=C["border"], sw=1.2, rx=8, dash="", op=1.0):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    o = f' fill-opacity="{op}"' if op < 1.0 else ""
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="{rx}" fill="{fill}"{o} stroke="{stroke}" stroke-width="{sw}"{d}/>'
    )


def txt(x, y, s, size=11.5, fill=C["ink"], weight="normal", anchor="start", style="normal"):
    st = f' font-style="{style}"' if style != "normal" else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
        f'font-weight="{weight}"{st} fill="{fill}" text-anchor="{anchor}">{escape(s)}</text>'
    )


def math_seq(x, y, parts, size=11.5, fill=C["ink"], weight="normal"):
    """Left-aligned rich math text with true vector subscripts/superscripts (100% fitz-safe).
    parts: list of tuples (text, kind) where kind in {'norm','sub','sup','italic','bold'}.
    """
    out = [f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="start">']
    dy_acc = 0.0
    for s, kind in parts:
        es = escape(s)
        if kind == "sub":
            shift = 3.2 - dy_acc
            out.append(f'<tspan dy="{shift:.1f}" font-size="{size*0.72:.1f}">{es}</tspan>')
            dy_acc = 3.2
        elif kind == "sup":
            shift = -3.8 - dy_acc
            out.append(f'<tspan dy="{shift:.1f}" font-size="{size*0.72:.1f}">{es}</tspan>')
            dy_acc = -3.8
        elif kind == "italic":
            shift = -dy_acc
            dy_s = f' dy="{shift:.1f}"' if abs(shift) > 0.05 else ""
            out.append(f'<tspan{dy_s} font-style="italic">{es}</tspan>')
            dy_acc = 0.0
        elif kind == "bold":
            shift = -dy_acc
            dy_s = f' dy="{shift:.1f}"' if abs(shift) > 0.05 else ""
            out.append(f'<tspan{dy_s} font-weight="bold">{es}</tspan>')
            dy_acc = 0.0
        else:
            shift = -dy_acc
            dy_s = f' dy="{shift:.1f}"' if abs(shift) > 0.05 else ""
            out.append(f'<tspan{dy_s}>{es}</tspan>')
            dy_acc = 0.0
    out.append("</text>")
    return "".join(out)


def arrowhead(x, y, angle_rad, color=C["ink"], size=7.2):
    a1 = angle_rad + math.pi * 0.82
    a2 = angle_rad - math.pi * 0.82
    p1 = (x + size * math.cos(a1), y + size * math.sin(a1))
    p2 = (x + size * math.cos(a2), y + size * math.sin(a2))
    return f'<polygon points="{x:.1f},{y:.1f} {p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}" fill="{color}"/>'


def arrow_line(x1, y1, x2, y2, color=C["ink"], sw=1.7, dash="", head=7.2):
    dx, dy = x2 - x1, y2 - y1
    ang = math.atan2(dy, dx)
    L = math.hypot(dx, dy)
    shrink = min(head * 0.65, L * 0.3)
    ex, ey = x2 - shrink * math.cos(ang), y2 - shrink * math.sin(ang)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    line = f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="{color}" stroke-width="{sw}"{d}/>'
    return line + "\n" + arrowhead(x2, y2, ang, color=color, size=head)


def arrow_quad(x1, y1, cx, cy, x2, y2, color=C["ink"], sw=1.8, dash="", head=7.5):
    ang = math.atan2(y2 - cy, x2 - cx)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    path = f'<path d="M {x1:.1f} {y1:.1f} Q {cx:.1f} {cy:.1f} {x2:.1f} {y2:.1f}" fill="none" stroke="{color}" stroke-width="{sw}"{d}/>'
    return path + "\n" + arrowhead(x2, y2, ang, color=color, size=head)


def panel_card(x, y, w, h, badge, title, accent=C["navy"]):
    parts = [
        rect(x, y, w, h, fill=C["surface"], stroke=C["border"], sw=1.1, rx=10),
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="32" rx="10" fill="{C["white"]}"/>',
        f'<rect x="{x:.1f}" y="{y+20:.1f}" width="{w:.1f}" height="12" fill="{C["white"]}"/>',
        f'<line x1="{x:.1f}" y1="{y+32:.1f}" x2="{x+w:.1f}" y2="{y+32:.1f}" stroke="{C["border"]}" stroke-width="0.9"/>',
        f'<circle cx="{x+18:.1f}" cy="{y+16:.1f}" r="9.5" fill="{accent}"/>',
        txt(x + 18, y + 20.2, badge, size=10.5, fill=C["white"], weight="bold", anchor="middle"),
        txt(x + 35, y + 20.5, title, size=12.0, fill=C["navy"], weight="bold"),
    ]
    return "\n".join(parts)


def pill(x, y, w, h, label, fill, stroke, text_color, size=9.5, weight="bold"):
    return (
        rect(x, y, w, h, fill=fill, stroke=stroke, sw=1.0, rx=h / 2)
        + "\n"
        + txt(x + w / 2, y + h * 0.67, label, size=size, fill=text_color, weight=weight, anchor="middle")
    )


def save_svg_pdf_png(name: str, svg_str: str):
    svg_p = SVG_DIR / f"{name}.svg"
    pdf_p = FIG_DIR / f"{name}.pdf"
    png_p = FIG_DIR / f"{name}.png"
    svg_p.write_text(svg_str, encoding="utf-8")
    doc = fitz.open(stream=svg_str.encode("utf-8"), filetype="svg")
    pdf_bytes = doc.convert_to_pdf()
    pdf_doc = fitz.open("pdf", pdf_bytes)
    pdf_doc.save(pdf_p, deflate=True, garbage=4)
    pix = pdf_doc[0].get_pixmap(dpi=210, alpha=False)
    pix.save(png_p)
    pdf_doc.close()
    doc.close()
    print(f"Built vector SVG+PDF+PNG: {name} ({pdf_p.stat().st_size:,} B)")


# ============================================================================
# FIGURE 1: Iconic 2-Panel Hero Teaser (Tree-as-a-Hypothesis + Sawtooth RSI)
# ============================================================================
def build_fig1():
    W, H = 1240, 465
    els = []

    # Panel (a): Left 58% — Tree of Hypotheses vs. Living Theory Graph
    els.append(panel_card(14, 12, 712, 440, "a", "Paradigm Shift: From Isolated Search Trees to a Living Theory Graph", C["navy"]))

    # Sub-card Left: Conventional Tree of Hypotheses (faded cool slate)
    els.append(rect(28, 56, 224, 380, fill=C["white"], stroke=C["border"], sw=1.1, rx=8))
    els.append(txt(140, 80, "Conventional Paradigm", size=10.0, fill=C["muted"], weight="bold", anchor="middle"))
    els.append(txt(140, 97, "Tree of Hypotheses", size=12.5, fill=C["muted"], weight="bold", anchor="middle"))

    # Faded tree
    els.append(arrow_line(140, 146, 86, 198, color=C["slate"], sw=1.4, head=6.0))
    els.append(arrow_line(140, 146, 194, 198, color=C["slate"], sw=1.4, head=6.0))
    els.append(arrow_line(86, 232, 62, 286, color=C["slate"], sw=1.2, dash="3,2", head=5.5))
    els.append(arrow_line(86, 232, 114, 286, color=C["slate"], sw=1.2, dash="3,2", head=5.5))
    els.append(arrow_line(194, 232, 166, 286, color=C["slate"], sw=1.2, dash="3,2", head=5.5))
    els.append(arrow_line(194, 232, 214, 286, color=C["ink"], sw=1.8, head=6.5))

    els.append(rect(108, 118, 64, 28, fill=C["surface"], stroke=C["slate"], sw=1.1, rx=14))
    els.append(txt(140, 136, "Root H₀", size=10.5, fill=C["muted"], weight="bold", anchor="middle"))

    for cx, lbl in [(86, "H₁"), (194, "H₂")]:
        els.append(rect(cx - 26, 200, 52, 30, fill=C["surface"], stroke=C["slate"], sw=1.0, rx=7))
        els.append(txt(cx, 219, lbl, size=10.5, fill=C["muted"], anchor="middle"))

    # Discarded leaves
    for cx, lbl in [(62, "H₃ ×"), (114, "H₄ ×"), (166, "H₅ ×")]:
        els.append(rect(cx - 22, 288, 44, 28, fill=C["rose_bg"], stroke=C["rose_bd"], sw=0.9, rx=6, dash="3,2"))
        els.append(txt(cx, 306, lbl, size=9.5, fill=C["rose"], anchor="middle"))

    # Single isolated winner
    els.append(rect(190, 288, 48, 30, fill=C["steel_bg"], stroke=C["steel"], sw=1.6, rx=7))
    els.append(txt(214, 307, "H₆*", size=10.5, fill=C["navy"], weight="bold", anchor="middle"))
    els.append(txt(140, 342, "Isolated leaf winner only", size=9.8, fill=C["muted"], style="italic", anchor="middle"))

    # Concise bottom pill (no bullet wall!)
    els.append(rect(40, 366, 200, 54, fill=C["rose_bg"], stroke=C["rose_bd"], sw=0.9, rx=7))
    els.append(txt(140, 388, "History discarded on failure", size=9.8, fill=C["rose"], weight="bold", anchor="middle"))
    els.append(txt(140, 407, "No limiting cases · No retro-relift", size=9.0, fill=C["muted"], anchor="middle"))

    # Big editorial transition arrow
    els.append(arrow_line(255, 246, 282, 246, color=C["sage"], sw=3.0, head=9.5))

    # Sub-card Right: Living Theory Graph (Vibrant 2-tier unified structure)
    els.append(rect(286, 56, 426, 380, fill=C["white"], stroke=C["sage_bd"], sw=1.4, rx=8))
    els.append(txt(499, 80, "The Hegel Machine", size=10.0, fill=C["sage"], weight="bold", anchor="middle"))
    els.append(txt(499, 98, "Tree as a Hypothesis: Living Theory Graph", size=12.5, fill=C["navy"], weight="bold", anchor="middle"))
    els.append(math_seq(404, 117, [
        ("H", "italic"), ("t", "sub"), (" = (V", "norm"), ("t", "sub"), (", E", "norm"), ("t", "sub"),
        (", C", "norm"), ("t", "sub"), (", W", "norm"), ("t", "sub"), (", D", "norm"), ("t", "sub"), (")", "norm")
    ], size=10.5, fill=C["muted"]))

    # Elevated Shared Concept Contract (Top Tier — Plum)
    els.append(rect(390, 134, 218, 48, fill=C["plum_bg"], stroke=C["plum"], sw=1.8, rx=9))
    els.append(txt(499, 155, "Elevated Concept Contract  C'", size=11.0, fill=C["plum"], weight="bold", anchor="middle"))
    els.append(txt(499, 173, "Shared parametric core & prior (μ, R)", size=9.2, fill=C["ink"], anchor="middle"))

    # Vertical inheritance arrows down to Domain A and Domain B
    els.append(arrow_line(445, 182, 378, 232, color=C["plum"], sw=1.7, head=7.0))
    els.append(arrow_line(553, 182, 616, 232, color=C["plum"], sw=1.7, head=7.0))
    els.append(txt(386, 206, "specialize", size=8.8, fill=C["plum"], style="italic", anchor="end"))
    els.append(txt(612, 206, "instantiate", size=8.8, fill=C["plum"], style="italic", anchor="start"))

    # Domain A Active Node (Sage)
    els.append(rect(306, 235, 148, 52, fill=C["sage_bg"], stroke=C["sage"], sw=1.7, rx=8))
    els.append(txt(380, 256, "Domain A Law", size=10.8, fill=C["sage"], weight="bold", anchor="middle"))
    els.append(math_seq(326, 274, [("f", "italic"), ("A", "sub"), ("(x; θ", "norm"), ("A", "sub"), ("), guard g", "norm"), ("A", "sub")], size=9.4, fill=C["ink"]))

    # Domain B Active Node (Steel)
    els.append(rect(544, 235, 148, 52, fill=C["steel_bg"], stroke=C["steel"], sw=1.7, rx=8))
    els.append(txt(618, 256, "Domain B Law", size=10.8, fill=C["steel"], weight="bold", anchor="middle"))
    els.append(math_seq(564, 274, [("f", "italic"), ("B", "sub"), ("(x; θ", "norm"), ("B", "sub"), ("), guard g", "norm"), ("B", "sub")], size=9.4, fill=C["ink"]))

    # Horizontal Typed Generalized Wormhole bridging Domain A <-> Domain B
    els.append(arrow_quad(456, 252, 499, 224, 542, 252, color=C["sage"], sw=2.2, head=7.5))
    els.append(arrow_quad(542, 270, 499, 296, 456, 270, color=C["sage"], sw=1.6, dash="4,2", head=6.5))
    els.append(pill(446, 207, 106, 20, "Typed Wormhole w", C["sage"], C["sage"], C["white"], size=8.6))
    els.append(txt(499, 309, "Gauge + guard pullback", size=8.5, fill=C["sage"], style="italic", anchor="middle"))

    # Preserved Limiting Case Child + Local Exception Child
    els.append(arrow_line(355, 287, 355, 326, color=C["steel"], sw=1.5, dash="4,2", head=6.5))
    els.append(rect(300, 328, 152, 46, fill=C["surface"], stroke=C["steel_bd"], sw=1.2, rx=7, dash="4,2"))
    els.append(txt(376, 347, "Limiting Case  H₀", size=10.0, fill=C["navy"], weight="bold", anchor="middle"))
    els.append(txt(376, 364, "Preserved for zero-call reuse", size=8.7, fill=C["muted"], anchor="middle"))

    els.append(arrow_line(618, 287, 618, 326, color=C["terra"], sw=1.5, head=6.5))
    els.append(rect(544, 328, 148, 46, fill=C["terra_bg"], stroke=C["terra_bd"], sw=1.2, rx=7))
    els.append(txt(618, 347, "Scoped Exception", size=10.0, fill=C["terra"], weight="bold", anchor="middle"))
    els.append(txt(618, 364, "Guarded local anomaly branch", size=8.7, fill=C["muted"], anchor="middle"))

    # Clean bottom Aufhebung triad banner
    els.append(rect(300, 388, 396, 34, fill=C["sage_bg"], stroke=C["sage_bd"], sw=1.0, rx=7))
    els.append(txt(498, 409, "Aufhebung:  Negate over-broad scope  ·  Preserve limits  ·  Elevate shared laws", size=9.2, fill=C["navy"], weight="bold", anchor="middle"))

    # Panel (b): Right 40% — Sawtooth Epistemic RSI Trajectory (Direct inline labels!)
    els.append(panel_card(740, 12, 486, 440, "b", "Epistemic RSI: Sawtooth Compression Trajectory", C["sage"]))

    # Plot canvas inside Panel (b)
    px0, py0, pw, ph = 796, 74, 316, 304
    els.append(rect(px0, py0, pw, ph, fill=C["white"], stroke=C["border"], sw=0.9, rx=4))

    # Subtle horizontal gridlines
    for frac in [0.25, 0.50, 0.75]:
        gy = py0 + ph * (1 - frac)
        els.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#EDF2F7" stroke-width="1.0"/>')

    # Axes
    els.append(arrow_line(px0, py0 + ph, px0 + pw + 8, py0 + ph, color=C["navy"], sw=1.4, head=6.5))
    els.append(arrow_line(px0, py0 + ph, px0, py0 - 8, color=C["navy"], sw=1.4, head=6.5))
    els.append(txt(px0 + pw / 2, py0 + ph + 32, "Continual Generations  (Shifting Physical Regimes →)", size=10.0, fill=C["ink"], weight="bold", anchor="middle"))
    els.append(f'<text x="{px0-36:.1f}" y="{py0+ph/2:.1f}" font-family="{FONT}" font-size="10.0" font-weight="bold" fill="{C["ink"]}" text-anchor="middle" transform="rotate(-90 {px0-36:.1f},{py0+ph/2:.1f})">Normalized Epistemic Scale</text>')

    def pt(tx, ty):
        return (px0 + tx * pw, py0 + (1 - ty) * ph)

    # Curve 1: Explained Scope (smoothly rising Sage)
    scope_pts = [pt(t, 0.16 + 0.76 * (1 - math.exp(-3.1 * t))) for t in [i / 24 for i in range(25)]]
    els.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in scope_pts)}" fill="none" stroke="{C["sage"]}" stroke-width="2.8"/>')

    # Curve 2: Sawtooth Theory Complexity (Steel — climbs on splits, drops sharply on Concept Lift!)
    saw_raw = [
        (0.00, 0.24), (0.14, 0.42), (0.28, 0.62), (0.31, 0.34),
        (0.46, 0.52), (0.62, 0.70), (0.66, 0.38), (0.82, 0.49), (1.00, 0.42),
    ]
    saw_pts = [pt(tx, ty) for tx, ty in saw_raw]
    els.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in saw_pts)}" fill="none" stroke="{C["steel"]}" stroke-width="2.5"/>')

    # Curve 3: Amortized LLM Cost (Terracotta dashed — drops steeply)
    cost_pts = [pt(t, 0.12 + 0.72 * math.exp(-3.4 * t)) for t in [i / 24 for i in range(25)]]
    els.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in cost_pts)}" fill="none" stroke="{C["terra"]}" stroke-width="2.3" stroke-dasharray="6,4"/>')

    # Highlight two Concept Lift / Collapse drops (matching Plum dots + vertical dotted drop guides)
    for tx, ty_hi, ty_lo in [(0.31, 0.62, 0.34), (0.66, 0.70, 0.38)]:
        x_d, y_hi = pt(tx - 0.03, ty_hi)
        x_lo, y_lo = pt(tx, ty_lo)
        els.append(f'<line x1="{x_lo:.1f}" y1="{py0+ph}" x2="{x_lo:.1f}" y2="{y_lo:.1f}" stroke="{C["plum_bd"]}" stroke-width="1.1" stroke-dasharray="3,3"/>')
        els.append(f'<circle cx="{x_lo:.1f}" cy="{y_lo:.1f}" r="5.5" fill="{C["plum"]}" stroke="{C["white"]}" stroke-width="1.5"/>')

    # Non-occluding callout cleanly placed in open upper-middle canvas with leader arrows
    els.append(rect(886, 86, 134, 38, fill=C["plum_bg"], stroke=C["plum"], sw=1.1, rx=7))
    els.append(txt(953, 102, "Concept Lift &", size=9.4, fill=C["plum"], weight="bold", anchor="middle"))
    els.append(txt(953, 117, "Collapse Compression", size=9.0, fill=C["ink"], anchor="middle"))
    c1x, c1y = pt(0.31, 0.36)
    c2x, c2y = pt(0.66, 0.40)
    els.append(arrow_line(916, 124, c1x + 2, c1y - 10, color=C["plum"], sw=1.3, head=6.0))
    els.append(arrow_line(986, 124, c2x - 2, c2y - 10, color=C["plum"], sw=1.3, head=6.0))

    # Direct right-edge inline curve labels (ZERO bottom legend hunt!)
    sx_e, sy_e = scope_pts[-1]
    els.append(txt(sx_e + 10, sy_e - 2, "Explained", size=9.8, fill=C["sage"], weight="bold"))
    els.append(txt(sx_e + 10, sy_e + 11, "Scope ↑", size=9.8, fill=C["sage"], weight="bold"))

    wx_e, wy_e = saw_pts[-1]
    els.append(txt(wx_e + 10, wy_e - 2, "Theory", size=9.8, fill=C["steel"], weight="bold"))
    els.append(txt(wx_e + 10, wy_e + 11, "Complexity", size=9.8, fill=C["steel"], weight="bold"))

    cx_e, cy_e = cost_pts[-1]
    els.append(txt(cx_e + 10, cy_e - 2, "Amortized", size=9.8, fill=C["terra"], weight="bold"))
    els.append(txt(cx_e + 10, cy_e + 11, "LLM Cost ↓", size=9.8, fill=C["terra"], weight="bold"))

    # Bottom takeaway ribbon
    els.append(rect(758, 418, 450, 22, fill=C["surface"], stroke="none", rx=4))
    els.append(txt(983, 433, "Periodic unification keeps complexity bounded while scope compounds", size=9.3, fill=C["muted"], style="italic", anchor="middle"))

    save_svg_pdf_png("fig1_epistemic_rsi_overview", svg_wrap(W, H, "\n".join(els)))


# ============================================================================
# FIGURE 2: Branch vs. Reweight Phase Diagram, Visual Principles & Concept Lift
# ============================================================================
def build_fig2():
    W, H = 1260, 520
    els = []

    # Panel (a): Left — Crisp 2x2 Revision Phase Diagram
    els.append(panel_card(14, 12, 396, 496, "a", "2D Revision Phase Plane", C["navy"]))

    qx, qy, qw, qh = 66, 72, 326, 286
    mx, my = qx + qw / 2, qy + qh / 2

    # 4 clean quadrants
    quads = [
        (qx, qy, qw / 2 - 4, qh / 2 - 4, C["plum_bg"], C["plum_bd"], C["plum"],
         "Concept Lift", "Unify cross-domain", "residuals into new law"),
        (mx + 4, qy, qw / 2 - 4, qh / 2 - 4, C["steel_bg"], C["steel_bd"], C["steel"],
         "Ancestor Reweight", "Update shared prior", "without branching"),
        (qx, my + 4, qw / 2 - 4, qh / 2 - 4, C["terra_bg"], C["terra_bd"], C["terra"],
         "Local Split", "Carve guarded child", "for narrow anomaly"),
        (mx + 4, my + 4, qw / 2 - 4, qh / 2 - 4, C["sage_bg"], C["sage_bd"], C["sage"],
         "Local Refit", "Recalibrate domain", "parameters in-place"),
    ]
    for x, y, w, h, bg, bd, col, title, l1, l2 in quads:
        els.append(rect(x, y, w, h, fill=bg, stroke=bd, sw=1.3, rx=8))
        els.append(txt(x + w / 2, y + h * 0.38, title, size=11.5, fill=col, weight="bold", anchor="middle"))
        els.append(txt(x + w / 2, y + h * 0.60, l1, size=9.3, fill=C["ink"], anchor="middle"))
        els.append(txt(x + w / 2, y + h * 0.77, l2, size=9.3, fill=C["muted"], anchor="middle"))

    # Axis arrows & labels
    els.append(arrow_line(qx - 4, qy + qh + 16, qx + qw + 4, qy + qh + 16, color=C["navy"], sw=1.5, head=6.5))
    els.append(txt(qx + qw / 2, qy + qh + 34, "Parameter Explainability  (Low → High)", size=9.8, fill=C["ink"], weight="bold", anchor="middle"))
    els.append(arrow_line(qx - 18, qy + qh + 4, qx - 18, qy - 4, color=C["navy"], sw=1.5, head=6.5))
    els.append(f'<text x="{qx-34:.1f}" y="{qy+qh/2:.1f}" font-family="{FONT}" font-size="9.8" font-weight="bold" fill="{C["ink"]}" text-anchor="middle" transform="rotate(-90 {qx-34:.1f},{qy+qh/2:.1f})">Residual Scope  (Narrow → Cross-Domain)</text>')

    # Compact Pre-Gate 3-pill strip (no bulky gray box!)
    els.append(txt(212, 416, "Diagnostic Pre-Gate (Non-Structural Cases)", size=9.4, fill=C["muted"], weight="bold", anchor="middle"))
    els.append(pill(28, 426, 118, 28, "Noise → Abstain", C["white"], C["border"], C["ink"], size=8.8))
    els.append(pill(153, 426, 118, 28, "Drift cₜ → Guard", C["ochre_bg"], C["ochre_bd"], C["ochre"], size=8.8))
    els.append(pill(278, 426, 118, 28, "Tie → Active Probe", C["steel_bg"], C["steel_bd"], C["steel"], size=8.8))
    els.append(txt(212, 480, "Qualitative branching triggers only when", size=9.0, fill=C["muted"], style="italic", anchor="middle"))
    els.append(txt(212, 495, "existing parametric forms fail systematically", size=9.0, fill=C["muted"], style="italic", anchor="middle"))

    # Panel (b): Center — 3 Miniature Visual Sketches (70% less text!)
    els.append(panel_card(424, 12, 342, 496, "b", "Next-Layer Expansion Principles", C["plum"]))

    # Top single clean master equation pill (exact executed unified MDL!)
    els.append(rect(440, 56, 310, 42, fill=C["white"], stroke=C["plum_bd"], sw=1.2, rx=7))
    els.append(math_seq(474, 81, [
        ("J", "italic"), ("MDL", "sub"), ("(H') = L", "norm"), ("graph", "sub"),
        ("(H') + L", "norm"), ("NLL", "sub"), ("(D", "norm"), ("t", "sub"), (" | H')", "norm")
    ], size=11.0, fill=C["navy"], weight="bold"))

    # Sketch 1: Max-Entropy Minimal Commitment
    els.append(rect(440, 112, 310, 118, fill=C["white"], stroke=C["sage_bd"], sw=1.2, rx=8))
    els.append(txt(454, 132, "1. Max-Entropy Minimal Commitment", size=10.3, fill=C["sage"], weight="bold"))
    # Mini plot left (x=456..570, y=144..214)
    els.append(rect(456, 144, 114, 68, fill=C["surface"], stroke=C["border"], sw=0.8, rx=4))
    els.append(rect(462, 166, 102, 24, fill=C["sage_bg"], stroke="none", rx=2))
    els.append(f'<line x1="462" y1="178" x2="564" y2="178" stroke="{C["sage"]}" stroke-width="2.0"/>')
    for dx, dy in [(472, 174), (484, 183), (498, 172), (512, 181), (528, 175), (542, 184), (554, 173)]:
        els.append(f'<circle cx="{dx}" cy="{dy}" r="2.7" fill="{C["ink"]}"/>')
    els.append(txt(513, 158, "±τ band", size=8.0, fill=C["sage"], anchor="middle"))
    els.append(txt(584, 166, "Residual within ±τ", size=9.3, fill=C["ink"], weight="bold"))
    els.append(txt(584, 183, "or Schur rank-deficient:", size=9.0, fill=C["muted"]))
    els.append(txt(584, 202, "Do not over-split noise.", size=9.3, fill=C["sage"], weight="bold"))

    # Sketch 2: Bit-Calibrated MDL Lift
    els.append(rect(440, 244, 310, 118, fill=C["white"], stroke=C["plum_bd"], sw=1.2, rx=8))
    els.append(txt(454, 264, "2. Bit-Calibrated MDL Lift", size=10.3, fill=C["plum"], weight="bold"))
    els.append(rect(456, 276, 114, 68, fill=C["surface"], stroke=C["border"], sw=0.8, rx=4))
    # Energy landscape double well
    well = "M 464 294 Q 484 328 500 306 Q 512 290 524 318 Q 540 344 562 292"
    els.append(f'<path d="{well}" fill="none" stroke="{C["plum"]}" stroke-width="2.2"/>')
    els.append(f'<circle cx="484" cy="312" r="3.6" fill="{C["terra"]}"/>')
    els.append(f'<circle cx="541" cy="332" r="4.2" fill="{C["plum"]}"/>')
    els.append(arrow_quad(488, 306, 514, 286, 537, 326, color=C["plum"], sw=1.3, dash="3,2", head=5.5))
    els.append(txt(513, 340, "ΔJ < 0", size=8.2, fill=C["plum"], weight="bold", anchor="middle"))
    els.append(txt(584, 298, "Shared structure lowers", size=9.3, fill=C["ink"], weight="bold"))
    els.append(txt(584, 315, "graph + data code bits:", size=9.0, fill=C["muted"]))
    els.append(txt(584, 334, "Compress via Concept Lift.", size=9.3, fill=C["plum"], weight="bold"))

    # Sketch 3: Disagreement-Based Active Probing
    els.append(rect(440, 376, 310, 118, fill=C["white"], stroke=C["ochre_bd"], sw=1.2, rx=8))
    els.append(txt(454, 396, "3. Disagreement Active Probing", size=10.3, fill=C["ochre"], weight="bold"))
    els.append(rect(456, 408, 114, 68, fill=C["surface"], stroke=C["border"], sw=0.8, rx=4))
    # Two rival curves overlapping left, diverging right
    els.append(f'<path d="M 462 456 Q 496 446 512 436 Q 536 420 562 414" fill="none" stroke="{C["steel"]}" stroke-width="2.0"/>')
    els.append(f'<path d="M 462 456 Q 496 446 512 436 Q 536 448 562 466" fill="none" stroke="{C["terra"]}" stroke-width="2.0"/>')
    for dx, dy in [(472, 453), (488, 448), (504, 441)]:
        els.append(f'<circle cx="{dx}" cy="{dy}" r="2.6" fill="{C["ink"]}"/>')
    els.append(f'<line x1="552" y1="418" x2="552" y2="460" stroke="{C["ochre"]}" stroke-width="1.8" stroke-dasharray="2,2"/>')
    els.append(txt(552, 473, "x*", size=8.6, fill=C["ochre"], weight="bold", anchor="middle"))
    els.append(txt(584, 430, "Rivals tie on passive data:", size=9.3, fill=C["ink"], weight="bold"))
    els.append(txt(584, 447, "Query finite pool max |h₁−h₂|", size=9.0, fill=C["muted"]))
    els.append(txt(584, 466, "to falsify wrong branch.", size=9.3, fill=C["ochre"], weight="bold"))

    # Panel (c): Right — CROWN JEWEL PROMOTED (+40% breathing room!)
    els.append(panel_card(780, 12, 466, 496, "c", "Residual Bifurcation → Unified Concept Lift", C["terra"]))

    # Sub-panel c.1: Residual Bifurcation (top half)
    els.append(rect(798, 56, 430, 198, fill=C["white"], stroke=C["border"], sw=1.1, rx=8))
    els.append(txt(814, 77, "c.1  Threshold Anomaly Exposes Scope Boundary", size=10.5, fill=C["navy"], weight="bold"))

    ax, ay, aw, ah = 842, 92, 366, 134
    els.append(arrow_line(ax, ay + ah, ax + aw + 6, ay + ah, color=C["ink"], sw=1.3, head=6.0))
    els.append(arrow_line(ax, ay + ah, ax, ay - 6, color=C["ink"], sw=1.3, head=6.0))
    els.append(txt(ax + aw - 12, ay + ah + 17, "Input  u", size=9.2, fill=C["muted"], weight="bold", anchor="end"))
    els.append(txt(ax - 12, ay + 12, "y", size=9.6, fill=C["muted"], weight="bold", anchor="end"))

    # Threshold vertical line & shaded anomaly zone
    uc_x = ax + aw * 0.48
    els.append(rect(uc_x, ay + 2, ax + aw - uc_x, ah - 4, fill=C["terra_bg"], stroke="none", rx=0, op=0.65))
    els.append(f'<line x1="{uc_x:.1f}" y1="{ay+2}" x2="{uc_x:.1f}" y2="{ay+ah}" stroke="{C["terra"]}" stroke-width="1.6" stroke-dasharray="4,3"/>')
    els.append(math_seq(uc_x - 32, ay + ah + 17, [("Threshold  u", "norm"), ("c", "sub")], size=9.2, fill=C["terra"], weight="bold"))

    # True curve & linear extrapolation delusion
    p_low = [(ax + t * aw * 0.48, ay + ah - 18 - t * 44) for t in [i / 8 for i in range(9)]]
    p_hi = [(uc_x + t * aw * 0.50, ay + ah - 62 - t * 38 - (t ** 2) * 32) for t in [i / 10 for i in range(11)]]
    p_del = [(uc_x + t * aw * 0.50, ay + ah - 62 - t * 44) for t in [0.0, 1.0]]
    els.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in p_low)}" fill="none" stroke="{C["steel"]}" stroke-width="2.5"/>')
    els.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in p_del)}" fill="none" stroke="{C["slate"]}" stroke-width="2.0" stroke-dasharray="5,4"/>')
    els.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in p_hi)}" fill="none" stroke="{C["terra"]}" stroke-width="2.7"/>')
    for x, y in p_low[1::2] + p_hi[1::2]:
        els.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{C["navy"]}"/>')

    els.append(txt(ax + aw * 0.22, ay + ah - 50, "Valid Core", size=9.2, fill=C["steel"], weight="bold", anchor="middle"))
    els.append(txt(uc_x + 62, ay + 16, "Systematic Anomaly", size=9.3, fill=C["terra"], weight="bold", anchor="middle"))
    els.append(txt(ax + aw - 8, ay + ah - 12, "Extrapolation (Delusion)", size=8.8, fill=C["muted"], style="italic", anchor="end"))

    # Sub-panel c.2: Piecewise Local Splits -> Smooth Unified Concept Lift (bottom half)
    els.append(rect(798, 268, 430, 224, fill=C["white"], stroke=C["plum_bd"], sw=1.3, rx=8))
    els.append(txt(814, 290, "c.2  Why Lift Beats Repeated Conditional Splitting", size=10.5, fill=C["plum"], weight="bold"))

    # Left mini-plot: Repeated Local Splits (Terracotta staircase)
    bx1, by1, bw, bh = 824, 314, 152, 118
    els.append(rect(bx1, by1, bw, bh, fill=C["surface"], stroke=C["border"], sw=0.8, rx=5))
    els.append(arrow_line(bx1 + 12, by1 + bh - 14, bx1 + bw - 8, by1 + bh - 14, color=C["ink"], sw=1.1, head=5.0))
    els.append(arrow_line(bx1 + 12, by1 + bh - 14, bx1 + 12, by1 + 26, color=C["ink"], sw=1.1, head=5.0))
    els.append(txt(bx1 + bw - 10, by1 + bh - 3, "u", size=8.5, fill=C["muted"], anchor="end"))
    els.append(txt(bx1 + 6, by1 + 31, "y", size=8.5, fill=C["muted"], anchor="end"))
    # True faint curve + jagged staircase (cleanly below inset header)
    true_l = [(bx1 + 16 + t * 120, by1 + bh - 18 - 66 * (t ** 1.65)) for t in [i / 14 for i in range(15)]]
    els.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in true_l)}" fill="none" stroke="{C["slate"]}" stroke-width="1.4" stroke-dasharray="3,2"/>')
    stairs = [
        (bx1 + 16, by1 + bh - 20), (bx1 + 44, by1 + bh - 20),
        (bx1 + 44, by1 + bh - 35), (bx1 + 74, by1 + bh - 35),
        (bx1 + 74, by1 + bh - 55), (bx1 + 104, by1 + bh - 55),
        (bx1 + 104, by1 + bh - 79), (bx1 + 136, by1 + bh - 79),
    ]
    els.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in stairs)}" fill="none" stroke="{C["terra"]}" stroke-width="2.5"/>')
    els.append(txt(bx1 + bw / 2, by1 + 16, "Repeated Local Splits", size=9.2, fill=C["terra"], weight="bold", anchor="middle"))
    els.append(txt(bx1 + bw / 2, by1 + bh + 16, "High MDL · Brittle Extrap.", size=8.8, fill=C["terra"], anchor="middle"))

    # Center bold Plum Lift Arrow
    els.append(arrow_line(984, 374, 1044, 374, color=C["plum"], sw=3.0, head=9.0))
    els.append(pill(982, 344, 66, 20, "Lift", C["plum"], C["plum"], C["white"], size=9.0))

    # Right mini-plot: Smooth Unified Concept Lift (Plum)
    bx2 = 1052
    els.append(rect(bx2, by1, bw, bh, fill=C["plum_bg"], stroke=C["plum_bd"], sw=1.0, rx=5, op=0.45))
    els.append(arrow_line(bx2 + 12, by1 + bh - 14, bx2 + bw - 8, by1 + bh - 14, color=C["ink"], sw=1.1, head=5.0))
    els.append(arrow_line(bx2 + 12, by1 + bh - 14, bx2 + 12, by1 + 26, color=C["ink"], sw=1.1, head=5.0))
    els.append(txt(bx2 + bw - 10, by1 + bh - 3, "u", size=8.5, fill=C["muted"], anchor="end"))
    els.append(txt(bx2 + 6, by1 + 31, "y", size=8.5, fill=C["muted"], anchor="end"))
    true_r = [(bx2 + 16 + t * 120, by1 + bh - 18 - 66 * (t ** 1.65)) for t in [i / 16 for i in range(17)]]
    els.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in true_r)}" fill="none" stroke="{C["plum"]}" stroke-width="2.9"/>')
    for x, y in true_r[2::3]:
        els.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.8" fill="{C["navy"]}"/>')
    els.append(txt(bx2 + bw / 2, by1 + 16, "Unified Concept Law", size=9.2, fill=C["plum"], weight="bold", anchor="middle"))
    els.append(txt(bx2 + bw / 2, by1 + bh + 16, "Low MDL · Extrapolates", size=8.8, fill=C["plum"], weight="bold", anchor="middle"))

    # Bottom punchline strip
    els.append(rect(814, 460, 398, 22, fill=C["plum_bg"], stroke="none", rx=5))
    els.append(txt(1013, 475, "One smooth symbolic operator replaces a brittle staircase of conditional patches", size=9.1, fill=C["navy"], weight="bold", anchor="middle"))

    save_svg_pdf_png("fig2_branch_reweight_phase_and_free_energy", svg_wrap(W, H, "\n".join(els)))


# ============================================================================
# FIGURE 3: Dynamic Revision Blanket, Cut Boundaries & Propagation Regimes
# ============================================================================
def build_fig3():
    W, H = 1260, 500
    els = []

    # Panel (a): Left — Concentric Revision Blanket
    els.append(panel_card(14, 12, 344, 476, "a", "Concentric Revision Blanket", C["navy"]))
    cx, cy = 186, 228

    # Outer Unrelated Zone indicator + 3 concentric rings (spacious!)
    els.append(f'<circle cx="{cx}" cy="{cy}" r="126" fill="{C["surface"]}" stroke="{C["border"]}" stroke-width="1.6" stroke-dasharray="5,4"/>')
    els.append(f'<circle cx="{cx}" cy="{cy}" r="88" fill="{C["steel_bg"]}" stroke="{C["steel"]}" stroke-width="1.9"/>')
    els.append(f'<circle cx="{cx}" cy="{cy}" r="45" fill="{C["terra_bg"]}" stroke="{C["terra"]}" stroke-width="2.2"/>')

    # Clean non-overlapping ring labels with true vector subscripts
    els.append(txt(cx, cy - 4, "Edit Core", size=10.5, fill=C["terra"], weight="bold", anchor="middle"))
    els.append(math_seq(cx - 17, cy + 14, [("B", "italic"), ("edit", "sub")], size=10.5, fill=C["terra"], weight="bold"))

    els.append(txt(cx, cy - 64, "Verify Closure", size=10.0, fill=C["steel"], weight="bold", anchor="middle"))
    els.append(math_seq(cx - 21, cy + 72, [("B", "italic"), ("verify", "sub")], size=10.2, fill=C["steel"], weight="bold"))

    els.append(txt(cx, cy - 104, "Inspect Ring", size=9.8, fill=C["muted"], weight="bold", anchor="middle"))
    els.append(math_seq(cx - 24, cy + 112, [("B", "italic"), ("inspect", "sub")], size=10.0, fill=C["muted"], weight="bold"))

    # Isolated unrelated node B_0 cleanly outside ring
    els.append(rect(274, 68, 68, 34, fill=C["white"], stroke=C["slate"], sw=1.1, rx=7))
    els.append(math_seq(285, 89, [("B", "italic"), ("0", "sub"), (" (0 drift)", "norm")], size=8.8, fill=C["muted"]))

    # Crisp nesting & Lipschitz stopping pill (60% less text than Round 0!)
    els.append(rect(32, 384, 308, 84, fill=C["white"], stroke=C["steel_bd"], sw=1.2, rx=8))
    els.append(math_seq(74, 408, [
        ("B", "italic"), ("edit", "sub"), (" ⊆ B", "norm"), ("verify", "sub"), (" ⊆ B", "norm"), ("inspect", "sub")
    ], size=11.0, fill=C["navy"], weight="bold"))
    els.append(txt(186, 432, "DAG Path-Sum Bound (or Guard / DAG Cut):", size=8.9, fill=C["muted"], anchor="middle"))
    els.append(math_seq(96, 453, [
        ("δ", "italic"), ("w", "sub"), (" ≤ slack(w)  ⇒  Stop", "norm")
    ], size=10.4, fill=C["sage"], weight="bold"))

    # Panel (b): Center — Asymmetric 3-Direction Blanket & Cut Boundaries
    els.append(panel_card(372, 12, 492, 476, "b", "Asymmetric 3-Direction Blanket & Cut Boundaries", C["sage"]))

    # Custom contoured Sage-Teal blanket polygon cleanly embracing Ancestor C, Conflict M, D1, D2, Peer W
    # while carving AROUND D_exc and stopping BEFORE Family B!
    poly = (
        "M 526 78 C 585 68 655 76 675 112 C 690 140 698 182 770 198 "
        "C 824 210 834 252 820 292 C 804 334 736 336 694 316 "
        "C 662 300 632 302 606 346 C 584 384 522 394 468 380 "
        "C 414 366 392 318 410 268 C 424 230 460 198 468 152 "
        "C 476 108 486 84 526 78 Z"
    )
    els.append(f'<path d="{poly}" fill="{C["sage_bg"]}" fill-opacity="0.72" stroke="{C["sage"]}" stroke-width="2.0" stroke-dasharray="6,4"/>')
    els.append(txt(388, 72, "Dynamic Revision", size=9.4, fill=C["sage"], weight="bold"))
    els.append(txt(388, 85, "Blanket", size=9.4, fill=C["sage"], weight="bold"))

    # Nodes inside blanket
    # Shared Ancestor C (Plum, top)
    els.append(rect(510, 90, 144, 46, fill=C["plum_bg"], stroke=C["plum"], sw=1.8, rx=8))
    els.append(txt(582, 111, "Shared Ancestor  C", size=10.5, fill=C["plum"], weight="bold", anchor="middle"))
    els.append(txt(582, 127, "Concept Contract core", size=8.6, fill=C["ink"], anchor="middle"))

    # Conflict Mechanism M (Terracotta, center)
    els.append(rect(512, 198, 140, 48, fill=C["terra_bg"], stroke=C["terra"], sw=2.1, rx=8))
    els.append(txt(582, 219, "Conflict Node  M", size=10.8, fill=C["terra"], weight="bold", anchor="middle"))
    els.append(txt(582, 236, "Edit trigger (Sentinel)", size=8.6, fill=C["ink"], anchor="middle"))

    # Upward attribution M -> C
    els.append(arrow_line(582, 198, 582, 138, color=C["plum"], sw=2.1, head=7.5))
    els.append(txt(590, 172, "↑ Upward lift", size=8.8, fill=C["plum"], weight="bold"))

    # Downward verified peers D1, D2 (Steel)
    els.append(rect(422, 310, 82, 44, fill=C["steel_bg"], stroke=C["steel"], sw=1.6, rx=7))
    els.append(txt(463, 330, "Peer  D₁", size=10.2, fill=C["steel"], weight="bold", anchor="middle"))
    els.append(txt(463, 345, "Relifted", size=8.5, fill=C["ink"], anchor="middle"))

    els.append(rect(520, 310, 82, 44, fill=C["steel_bg"], stroke=C["steel"], sw=1.6, rx=7))
    els.append(txt(561, 330, "Peer  D₂", size=10.2, fill=C["steel"], weight="bold", anchor="middle"))
    els.append(txt(561, 345, "Relifted", size=8.5, fill=C["ink"], anchor="middle"))

    els.append(arrow_line(542, 246, 476, 308, color=C["steel"], sw=1.8, head=7.0))
    els.append(arrow_line(572, 246, 562, 308, color=C["steel"], sw=1.8, head=7.0))
    els.append(txt(434, 286, "↓ Downward", size=8.8, fill=C["steel"], weight="bold"))

    # Horizontal Wormhole Peer W (Sage, right)
    els.append(rect(706, 218, 108, 52, fill=C["white"], stroke=C["sage"], sw=1.8, rx=8))
    els.append(txt(760, 240, "Wormhole Peer", size=9.8, fill=C["sage"], weight="bold", anchor="middle"))
    els.append(txt(760, 257, "W (gauge map)", size=8.8, fill=C["ink"], anchor="middle"))
    els.append(arrow_line(652, 224, 704, 238, color=C["sage"], sw=2.1, head=7.5))
    els.append(txt(680, 214, "→ Wormhole", size=8.6, fill=C["sage"], weight="bold", anchor="middle"))

    # Guarded Local Exception D_exc OUTSIDE blanket with Crimson (x) Cut!
    els.append(rect(632, 366, 98, 44, fill=C["ochre_bg"], stroke=C["ochre"], sw=1.4, rx=7))
    els.append(math_seq(656, 386, [("D", "bold"), ("exc", "sub"), (" (Guard)", "norm")], size=9.4, fill=C["ochre"]))
    els.append(txt(681, 402, "Preserved intact", size=8.2, fill=C["muted"], anchor="middle"))
    els.append(f'<line x1="612" y1="246" x2="664" y2="366" stroke="{C["rose"]}" stroke-width="1.6" stroke-dasharray="4,3"/>')
    els.append(f'<circle cx="639" cy="310" r="10.5" fill="{C["rose"]}"/>')
    els.append(txt(639, 314.5, "×", size=13.5, fill=C["white"], weight="bold", anchor="middle"))

    # Unrelated Family B OUTSIDE blanket with Crimson (x) Cut!
    els.append(rect(744, 86, 106, 62, fill=C["white"], stroke=C["slate"], sw=1.4, rx=8))
    els.append(txt(797, 108, "Family B", size=10.4, fill=C["navy"], weight="bold", anchor="middle"))
    els.append(txt(797, 124, "False-sharing", size=8.5, fill=C["muted"], anchor="middle"))
    els.append(txt(797, 138, "control (0 drift)", size=8.5, fill=C["sage"], weight="bold", anchor="middle"))
    els.append(f'<line x1="654" y1="114" x2="744" y2="114" stroke="{C["rose"]}" stroke-width="1.8" stroke-dasharray="4,3"/>')
    els.append(f'<circle cx="700" cy="114" r="10.5" fill="{C["rose"]}"/>')
    els.append(txt(700, 118.5, "×", size=13.5, fill=C["white"], weight="bold", anchor="middle"))

    # Clean 1-line bottom summary (no wall of text!)
    els.append(rect(390, 434, 456, 34, fill=C["white"], stroke=C["rose_bd"], sw=1.0, rx=7))
    els.append(txt(618, 455, "Cut boundaries (×) block cross-family spillover while preserving guarded local exceptions", size=9.1, fill=C["navy"], weight="bold", anchor="middle"))

    # Panel (c): Right — Propagation Regimes Compared (Clean visual badges, zero raw decimals!)
    els.append(panel_card(878, 12, 368, 476, "c", "Propagation Regimes Compared", C["steel"]))

    regimes = [
        (
            "1. Global Batch Update",
            C["rose_bg"], C["rose_bd"], C["rose"],
            [("A₁", C["steel"]), ("A₂", C["steel"]), ("T₀", C["terra"]), ("B₁", C["rose"]), ("B₂", C["rose"])],
            "All nodes overwritten globally",
            [("Forgetting: High", C["rose_bg"], C["rose"]), ("Scope: Full Graph", C["surface"], C["muted"])],
            True, False,
        ),
        (
            "2. Flat 1-Hop Archive",
            C["white"], C["border"], C["steel"],
            [("A₁", C["slate"]), ("A₂", C["slate"]), ("T₀", C["terra"]), ("B₁", C["slate"]), ("B₂", C["slate"])],
            "Updates active domain only",
            [("Forgetting: Low", C["steel_bg"], C["steel"]), ("Retro-Relift: None", C["rose_bg"], C["rose"])],
            False, False,
        ),
        (
            "3. Hegel Selective Blanket",
            C["sage_bg"], C["sage"], C["sage"],
            [("A₁", C["sage"]), ("A₂", C["sage"]), ("T₀", C["terra"]), ("B₁", C["slate"]), ("B₂", C["slate"])],
            "Relifts valid peers; shields Family B",
            [("Forgetting: Minimal", C["sage"], C["white"]), ("Relift: Targeted", C["plum"], C["white"])],
            False, True,
        ),
    ]

    for idx, (title, bg, bd, tcol, nodes, sub, badges, is_global, is_hegel) in enumerate(regimes):
        ry = 58 + idx * 140
        els.append(rect(894, ry, 336, 126, fill=bg, stroke=bd, sw=1.5 if is_hegel else 1.1, rx=9))
        els.append(txt(910, ry + 22, title, size=10.8, fill=tcol, weight="bold"))
        els.append(txt(910, ry + 38, sub, size=8.8, fill=C["muted"]))

        # Mini-graph row (5 nodes cleanly spaced)
        nx0 = 928
        ny = ry + 68
        if is_global:
            els.append(rect(908, ny - 18, 308, 36, fill=C["rose_bg"], stroke=C["rose"], sw=1.2, rx=16, dash="4,2"))
        elif is_hegel:
            els.append(rect(908, ny - 18, 192, 36, fill=C["white"], stroke=C["sage"], sw=1.6, rx=16, dash="4,2"))
            # Crimson cut between T0 and B1
            els.append(f'<circle cx="1108" cy="{ny}" r="8.5" fill="{C["rose"]}"/>')
            els.append(txt(1108, ny + 3.6, "×", size=11.0, fill=C["white"], weight="bold", anchor="middle"))

        for j, (nlbl, ncol) in enumerate(nodes):
            nx = nx0 + j * 64 + (14 if j >= 3 else 0)
            els.append(f'<circle cx="{nx}" cy="{ny}" r="13.5" fill="{C["white"]}" stroke="{ncol}" stroke-width="2.0"/>')
            els.append(txt(nx, ny + 4.0, nlbl, size=9.2, fill=ncol, weight="bold", anchor="middle"))

        # Clean qualitative visual badges
        bx = 910
        for blbl, bfill, btc in badges:
            bw_p = 148
            els.append(pill(bx, ry + 95, bw_p, 22, blbl, bfill, bfill if btc == C["white"] else bd, btc, size=8.8))
            bx += bw_p + 12

    save_svg_pdf_png("fig3_dynamic_revision_blanket_and_wormholes", svg_wrap(W, H, "\n".join(els)))


# ============================================================================
# FIGURE 4: Operational Aufhebung & TRUE Circular Closed-Loop Epistemic RSI
# ============================================================================
def build_fig4():
    W, H = 1260, 515
    els = []

    # Panel (a): Left — Spacious Drag-Law Aufhebung (owns the entire left half cleanly!)
    els.append(panel_card(14, 12, 594, 491, "a", "Operational Hegelian Aufhebung (Drag-Law Sublation)", C["sage"]))

    # Top progression triad: Thesis -> Antithesis -> Synthesis
    triad = [
        (30, 56, 168, C["steel_bg"], C["steel"], "Thesis  H₀", "F = a·v", "Negate over-broad scope"),
        (224, 56, 174, C["terra_bg"], C["terra"], "Antithesis  H₁", "Piecewise split", "Breaks in transition band"),
        (424, 56, 170, C["sage_bg"], C["sage"], "Synthesis  H₂", "F = a·v + b·v|v|", "Preserve limits · Elevate"),
    ]
    for x, y, w, bg, col, h1, eq, sub in triad:
        els.append(rect(x, y, w, 68, fill=bg, stroke=col, sw=1.4, rx=8))
        els.append(txt(x + w / 2, y + 20, h1, size=10.5, fill=col, weight="bold", anchor="middle"))
        els.append(txt(x + w / 2, y + 39, eq, size=10.2, fill=C["navy"], weight="bold", anchor="middle"))
        els.append(txt(x + w / 2, y + 57, sub, size=8.4, fill=C["muted"], anchor="middle"))
    els.append(arrow_line(200, 90, 222, 90, color=C["ink"], sw=1.8, head=6.5))
    els.append(arrow_line(400, 90, 422, 90, color=C["sage"], sw=2.0, head=7.0))

    # Main spacious Drag Force vs Velocity plot
    px, py, pw, ph = 84, 148, 496, 286
    els.append(rect(px, py, pw, ph, fill=C["white"], stroke=C["border"], sw=1.0, rx=6))

    # Shaded Transition Regime band
    tx1, tx2 = px + pw * 0.30, px + pw * 0.64
    els.append(rect(tx1, py + 2, tx2 - tx1, ph - 4, fill=C["sage_bg"], stroke="none", rx=0, op=0.72))
    els.append(txt((tx1 + tx2) / 2, py + 22, "Unseen Transition Regime", size=9.8, fill=C["sage"], weight="bold", anchor="middle"))

    # Axes
    els.append(arrow_line(px, py + ph, px + pw + 8, py + ph, color=C["navy"], sw=1.5, head=6.5))
    els.append(arrow_line(px, py + ph, px, py - 8, color=C["navy"], sw=1.5, head=6.5))
    els.append(txt(px + pw / 2, py + ph + 30, "Flow Velocity  v", size=10.5, fill=C["ink"], weight="bold", anchor="middle"))
    els.append(f'<text x="{px-38:.1f}" y="{py+ph/2:.1f}" font-family="{FONT}" font-size="10.5" font-weight="bold" fill="{C["ink"]}" text-anchor="middle" transform="rotate(-90 {px-38:.1f},{py+ph/2:.1f})">Drag Force  F(v)</text>')

    # Plot curves: F_lin(v)=1.2v, F_quad(v)=0.9v^2, F_uni(v)=1.2v+0.9v^2 over v in [0, 1.85]
    vmax, fmax = 1.85, 5.6
    def dpt(v, fval):
        return (px + (v / vmax) * pw, py + ph - min(fval / fmax, 0.96) * ph)

    vs = [vmax * i / 40 for i in range(41)]
    lin_pts = [dpt(v, 1.2 * v) for v in vs]
    quad_pts = [dpt(v, 0.95 * v * v) for v in vs]
    uni_pts = [dpt(v, 1.2 * v + 0.95 * v * v) for v in vs]

    els.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in lin_pts)}" fill="none" stroke="{C["steel"]}" stroke-width="2.2" stroke-dasharray="6,4"/>')
    els.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in quad_pts)}" fill="none" stroke="{C["terra"]}" stroke-width="2.2" stroke-dasharray="6,4"/>')
    els.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in uni_pts)}" fill="none" stroke="{C["sage"]}" stroke-width="3.2"/>')

    # Piecewise Antithesis H1 jump indicator at midpoint
    v_cut = 0.88
    jx1, jy1 = dpt(v_cut, 1.2 * v_cut)
    jx2, jy2 = dpt(v_cut, 0.95 * v_cut * v_cut)
    jxu, jyu = dpt(v_cut, 1.2 * v_cut + 0.95 * v_cut * v_cut)
    els.append(f'<line x1="{jx1:.1f}" y1="{jyu:.1f}" x2="{jx1:.1f}" y2="{jy1:.1f}" stroke="{C["rose"]}" stroke-width="1.8" stroke-dasharray="3,2"/>')
    els.append(f'<circle cx="{jxu:.1f}" cy="{jyu:.1f}" r="4.5" fill="{C["sage"]}" stroke="{C["white"]}" stroke-width="1.4"/>')
    els.append(txt(jx1 + 8, (jyu + jy1) / 2 + 4, "Split error", size=8.8, fill=C["rose"], weight="bold", anchor="start"))

    # Observed data dots along unified curve
    for v in [0.16, 0.32, 0.48, 0.72, 1.04, 1.32, 1.56, 1.74]:
        dx, dy = dpt(v, 1.2 * v + 0.95 * v * v)
        els.append(f'<circle cx="{dx:.1f}" cy="{dy:.1f}" r="3.4" fill="{C["navy"]}" stroke="{C["white"]}" stroke-width="1.0"/>')

    # Clean direct curve labels (zero curve collisions!)
    ux, uy = dpt(1.22, 1.2 * 1.22 + 0.95 * 1.22 * 1.22)
    els.append(txt(ux - 22, uy - 28, "Unified Synthesis H₂", size=10.2, fill=C["sage"], weight="bold", anchor="end"))
    els.append(txt(ux - 22, uy - 14, "(predicts transition)", size=8.8, fill=C["sage"], style="italic", anchor="end"))

    lx, ly = dpt(1.78, 1.2 * 1.78)
    els.append(txt(lx - 6, py + ph - 16, "Linear limit H₀ (preserved)", size=9.0, fill=C["steel"], weight="bold", anchor="end"))

    qx_l, qy_l = dpt(1.74, 0.95 * 1.74 * 1.74)
    els.append(txt(qx_l - 6, qy_l - 12, "Quadratic limit", size=9.0, fill=C["terra"], weight="bold", anchor="end"))

    # Clean bottom summary strip
    els.append(rect(30, 466, 562, 24, fill=C["surface"], stroke="none", rx=5))
    els.append(txt(311, 482, "H₂ reduces to H₀ at low v while absorbing high-v anomalies without discarding prior knowledge", size=9.1, fill=C["muted"], style="italic", anchor="middle"))

    # Panel (b): Right — TRUE CIRCULAR / HEXAGONAL CLOSED-LOOP EPISTEMIC RSI CYCLE
    els.append(panel_card(622, 12, 624, 491, "b", "Closed-Loop Epistemic RSI Cycle", C["plum"]))

    # Center hub of circular cycle
    hx, hy = 876, 268
    R_x, R_y = 178, 150

    # Faint orbital ring guide
    els.append(f'<ellipse cx="{hx}" cy="{hy}" rx="{R_x}" ry="{R_y}" fill="none" stroke="{C["border"]}" stroke-width="1.5" stroke-dasharray="5,4"/>')

    # Central Hub Pill: (H_t, pi_t) -> (H_{t+1}, pi_{t+1})
    els.append(rect(hx - 74, hy - 38, 148, 76, fill=C["navy"], stroke=C["plum_bd"], sw=1.8, rx=14))
    els.append(txt(hx, hy - 14, "Living State", size=9.6, fill=C["sage_bd"], weight="bold", anchor="middle"))
    els.append(txt(hx, hy + 8, "(Hₜ, πₜ) → (Hₜ₊₁, πₜ₊₁)", size=11.4, fill=C["white"], weight="bold", anchor="middle"))
    els.append(txt(hx, hy + 26, "Epistemic RSI Core", size=8.6, fill="#CBD5E1", anchor="middle"))

    # 6 cycle nodes placed clockwise around the ellipse:
    # 1: Top (90 deg), 2: Top-Right (28 deg), 3: Bottom-Right (-30 deg),
    # 4: Bottom (-90 deg), 5: Bottom-Left (-150 deg), 6: Top-Left (150 deg)
    cycle_nodes = [
        (hx, hy - 166, 166, 52, C["steel_bg"], C["steel"], "1. Observe Stream", "Batch Oₜ = (dₜ, Xₜ, yₜ, τₜ)"),
        (hx + 174, hy - 84, 158, 54, C["sage_bg"], C["sage"], "2. Zero-Call Check", "Retrieve active & limits"),
        (hx + 174, hy + 84, 168, 54, C["terra_bg"], C["terra"], "3. Localize Blanket", "B_edit ⊆ B_verify ⊆ B_inspect"),
        (hx, hy + 166, 174, 52, C["ochre_bg"], C["ochre"], "4. Route & Probe", "πₜ: Reuse / Probe / Explore"),
        (hx - 174, hy + 84, 160, 54, C["plum_bg"], C["plum"], "5. Sublate & Lift", "Reweight, Split, Lift, Collapse"),
        (hx - 174, hy - 84, 160, 54, C["sage_bg"], C["navy"], "6. Gate & Commit", "Retention + Schur + Min MDL"),
    ]

    # Draw smooth clockwise arrows between adjacent nodes
    arrow_pairs = [
        (hx + 85, hy - 154, hx + 148, hy - 142, hx + 166, hy - 114, C["steel"]),
        (hx + 186, hy - 56, hx + 200, hy, hx + 186, hy + 54, C["terra"]),
        (hx + 164, hy + 114, hx + 146, hy + 146, hx + 90, hy + 158, C["ochre"]),
        (hx - 90, hy + 158, hx - 146, hy + 146, hx - 164, hy + 114, C["plum"]),
        (hx - 186, hy + 54, hx - 200, hy, hx - 186, hy - 56, C["navy"]),
        (hx - 164, hy - 114, hx - 146, hy - 146, hx - 86, hy - 154, C["sage"]),
    ]
    for x1, y1, cx_a, cy_a, x2, y2, col in arrow_pairs:
        els.append(arrow_quad(x1, y1, cx_a, cy_a, x2, y2, color=col, sw=2.1, head=7.5))

    # Draw the 6 crisp nodes
    for nx, ny, nw, nh, bg, col, title, sub in cycle_nodes:
        els.append(rect(nx - nw / 2, ny - nh / 2, nw, nh, fill=bg, stroke=col, sw=1.6, rx=10))
        els.append(txt(nx, ny - 5, title, size=10.3, fill=col, weight="bold", anchor="middle"))
        if sub == "B_edit ⊆ B_verify ⊆ B_inspect":
            # True vector subscripts AND fixed typo (B_verify, NOT B_verity!)
            els.append(math_seq(nx - 66, ny + 15, [
                ("B", "italic"), ("edit", "sub"), (" ⊆ B", "norm"), ("verify", "sub"), (" ⊆ B", "norm"), ("inspect", "sub")
            ], size=9.2, fill=C["ink"]))
        else:
            els.append(txt(nx, ny + 14, sub, size=8.8, fill=C["ink"], anchor="middle"))

    # Tangent Zero-Call Fast Path exiting Node 2 -> Right Badge
    els.append(arrow_quad(hx + 253, hy - 84, hx + 294, hy - 84, hx + 306, hy - 44, color=C["sage"], sw=2.5, head=8.0))
    els.append(rect(hx + 252, hy - 40, 108, 72, fill=C["sage"], stroke=C["sage"], sw=1.4, rx=10))
    els.append(txt(hx + 306, hy - 16, "Zero-Call", size=10.4, fill=C["white"], weight="bold", anchor="middle"))
    els.append(txt(hx + 306, hy + 2, "Fast Path", size=10.4, fill=C["white"], weight="bold", anchor="middle"))
    els.append(txt(hx + 306, hy + 20, "Saves LLM calls", size=8.3, fill=C["sage_bg"], anchor="middle"))

    # Generation-boundary policy update callout (accurate per Codex F4!)
    els.append(rect(640, 466, 588, 24, fill=C["plum_bg"], stroke="none", rx=5))
    els.append(txt(934, 482, "At generation boundaries, verified outcomes update policy πₜ → πₜ₊₁ alongside living theory Hₜ → Hₜ₊₁", size=9.0, fill=C["navy"], weight="bold", anchor="middle"))

    save_svg_pdf_png("fig4_operational_aufhebung_and_rsi_loop", svg_wrap(W, H, "\n".join(els)))


def main():
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    print("ALL 4 MAGAZINE-GRADE VECTOR THEORY SVGs BUILT.")


if __name__ == "__main__":
    main()
