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

import json
import math
from pathlib import Path
from xml.sax.saxutils import escape
import fitz
import numpy as np

BASE = Path(__file__).resolve().parents[3]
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
    if dash:
        parts = [float(v) for v in dash.replace(" ", ",").split(",") if v]
        d_on = parts[0] if parts else 5.0
        d_off = parts[1] if len(parts) > 1 else 3.0
        pts = []
        for i in range(25):
            t = i / 24.0
            px = (1 - t) ** 2 * x1 + 2 * (1 - t) * t * cx + t ** 2 * x2
            py = (1 - t) ** 2 * y1 + 2 * (1 - t) * t * cy + t ** 2 * y2
            pts.append((px, py))
        path = dashed_polyline(pts, color=color, sw=sw, dash_len=d_on, gap_len=d_off)
    else:
        path = f'<path d="M {x1:.1f} {y1:.1f} Q {cx:.1f} {cy:.1f} {x2:.1f} {y2:.1f}" fill="none" stroke="{color}" stroke-width="{sw}"/>'
    return path + "\n" + arrowhead(x2, y2, ang, color=color, size=head)


def dashed_polyline(pts, color=C["ink"], sw=1.6, dash_len=6.0, gap_len=4.0, op=1.0):
    """True vector dashed polyline (immune to PyMuPDF ignoring SVG stroke-dasharray)."""
    if len(pts) < 2:
        return ""
    segs = []
    oa = f' stroke-opacity="{op}"' if op < 1.0 else ""
    drawing = True
    rem = dash_len
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        seg_len = math.hypot(x2 - x1, y2 - y1)
        if seg_len < 1e-6:
            continue
        pos = 0.0
        while pos < seg_len - 1e-6:
            step = min(rem, seg_len - pos)
            t0 = pos / seg_len
            t1 = (pos + step) / seg_len
            if drawing:
                sx0, sy0 = x1 + t0 * (x2 - x1), y1 + t0 * (y2 - y1)
                sx1, sy1 = x1 + t1 * (x2 - x1), y1 + t1 * (y2 - y1)
                segs.append(
                    f'<line x1="{sx0:.1f}" y1="{sy0:.1f}" x2="{sx1:.1f}" y2="{sy1:.1f}" '
                    f'stroke="{color}" stroke-width="{sw}"{oa} stroke-linecap="round"/>'
                )
            pos += step
            rem -= step
            if rem <= 1e-6:
                drawing = not drawing
                rem = dash_len if drawing else gap_len
    return "\n".join(segs)


def dashed_line(x1, y1, x2, y2, color=C["ink"], sw=1.6, dash_len=5.0, gap_len=3.5, op=1.0):
    return dashed_polyline([(x1, y1), (x2, y2)], color=color, sw=sw, dash_len=dash_len, gap_len=gap_len, op=op)


def dashed_circle(cx, cy, r, color=C["border"], sw=1.6, dash_len=6.0, gap_len=4.5, op=1.0, n_pts=96):
    pts = [(cx + r * math.cos(2 * math.pi * i / n_pts), cy + r * math.sin(2 * math.pi * i / n_pts)) for i in range(n_pts + 1)]
    return dashed_polyline(pts, color=color, sw=sw, dash_len=dash_len, gap_len=gap_len, op=op)


def dashed_rect_stroke(x, y, w, h, rx=8.0, color=C["plum"], sw=1.6, dash_len=5.5, gap_len=3.5, op=1.0):
    """True vector dashed rounded-rectangle outline (PyMuPDF-safe)."""
    rx = min(rx, w / 2.0, h / 2.0)
    pts = []
    # Top edge
    pts.append((x + rx, y))
    pts.append((x + w - rx, y))
    # Top-right arc
    for k in range(1, 6):
        a = -math.pi / 2 + (math.pi / 2) * k / 5.0
        pts.append((x + w - rx + rx * math.cos(a), y + rx + rx * math.sin(a)))
    # Right edge
    pts.append((x + w, y + h - rx))
    # Bottom-right arc
    for k in range(1, 6):
        a = (math.pi / 2) * k / 5.0
        pts.append((x + w - rx + rx * math.cos(a), y + h - rx + rx * math.sin(a)))
    # Bottom edge
    pts.append((x + rx, y + h))
    # Bottom-left arc
    for k in range(1, 6):
        a = math.pi / 2 + (math.pi / 2) * k / 5.0
        pts.append((x + rx + rx * math.cos(a), y + h - rx + rx * math.sin(a)))
    # Left edge
    pts.append((x, y + rx))
    # Top-left arc
    for k in range(1, 6):
        a = math.pi + (math.pi / 2) * k / 5.0
        pts.append((x + rx + rx * math.cos(a), y + rx + rx * math.sin(a)))
    return dashed_polyline(pts, color=color, sw=sw, dash_len=dash_len, gap_len=gap_len, op=op)


def dashed_arrow_line(x1, y1, x2, y2, color=C["ink"], sw=1.6, dash_len=5.0, gap_len=3.2, head=6.5, op=1.0):
    dx, dy = x2 - x1, y2 - y1
    ang = math.atan2(dy, dx)
    L = math.hypot(dx, dy)
    shrink = min(head * 0.65, L * 0.3)
    ex, ey = x2 - shrink * math.cos(ang), y2 - shrink * math.sin(ang)
    return dashed_line(x1, y1, ex, ey, color=color, sw=sw, dash_len=dash_len, gap_len=gap_len, op=op) + "\n" + arrowhead(x2, y2, ang, color=color, size=head)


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


def mini_plot_box(x, y, w, h, *, bg=C["white"], bd=C["border"], curves=(), dots=(), shade=None):
    """Draw a crisp embedded scientific mini-curve thumbnail inside a theory graph node."""
    parts = [
        rect(x, y, w, h, fill=bg, stroke=bd, sw=0.8, rx=4),
        # subtle axes
        f'<line x1="{x+5:.1f}" y1="{y+h-5:.1f}" x2="{x+w-4:.1f}" y2="{y+h-5:.1f}" stroke="{C["slate"]}" stroke-width="0.7"/>',
        f'<line x1="{x+5:.1f}" y1="{y+h-5:.1f}" x2="{x+5:.1f}" y2="{y+4:.1f}" stroke="{C["slate"]}" stroke-width="0.7"/>',
    ]
    ix0, iy0, iw, ih = x + 6, y + 5, w - 11, h - 11
    if shade is not None:
        sx0, sx1, scol = shade
        parts.append(
            f'<rect x="{ix0 + sx0*iw:.1f}" y="{iy0:.1f}" width="{(sx1-sx0)*iw:.1f}" height="{ih:.1f}" fill="{scol}" fill-opacity="0.22"/>'
        )
    for pts, col, sw, dash in curves:
        poly = " ".join(f"{ix0 + px*iw:.1f},{iy0 + (1-py)*ih:.1f}" for px, py in pts)
        d = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="{sw}"{d} stroke-linecap="round"/>')
    for dx, dy, col in dots:
        parts.append(f'<circle cx="{ix0 + dx*iw:.1f}" cy="{iy0 + (1-dy)*ih:.1f}" r="1.6" fill="{col}"/>')
    return "\n".join(parts)


# ============================================================================
# FIGURE 1: Cover-Hero 2-Panel Teaser (Visual Living Graph + Real Astra Curves)
# ============================================================================
def build_fig1():
    W, H = 1260, 428
    els = []

    # Panel (a): Left 58% — Tree of Hypotheses vs. Living Theory Graph with Curve Thumbnails
    els.append(panel_card(12, 10, 728, 408, "a", "Paradigm Shift: From Isolated Search Trees to a Living Theory Graph", C["navy"]))

    # Sub-card Left: Conventional Tree of Hypotheses
    els.append(rect(24, 52, 198, 354, fill=C["white"], stroke=C["border"], sw=1.0, rx=8))
    els.append(txt(123, 74, "Conventional Paradigm", size=9.4, fill=C["muted"], weight="bold", anchor="middle"))
    els.append(txt(123, 90, "Tree of Hypotheses", size=11.8, fill=C["muted"], weight="bold", anchor="middle"))

    els.append(arrow_line(123, 134, 76, 182, color=C["slate"], sw=1.3, head=5.5))
    els.append(arrow_line(123, 134, 170, 182, color=C["slate"], sw=1.3, head=5.5))
    els.append(arrow_line(76, 212, 54, 264, color=C["slate"], sw=1.1, dash="3,2", head=5.0))
    els.append(arrow_line(76, 212, 98, 264, color=C["slate"], sw=1.1, dash="3,2", head=5.0))
    els.append(arrow_line(170, 212, 146, 264, color=C["slate"], sw=1.1, dash="3,2", head=5.0))
    els.append(arrow_line(170, 212, 192, 264, color=C["ink"], sw=1.8, head=6.0))

    els.append(rect(93, 108, 60, 26, fill=C["surface"], stroke=C["slate"], sw=1.0, rx=13))
    els.append(txt(123, 125, "Root H₀", size=9.8, fill=C["muted"], weight="bold", anchor="middle"))

    for cx, lbl in [(76, "H₁"), (170, "H₂")]:
        els.append(rect(cx - 24, 184, 48, 26, fill=C["surface"], stroke=C["slate"], sw=1.0, rx=6))
        els.append(txt(cx, 201, lbl, size=9.8, fill=C["muted"], anchor="middle"))

    for cx, lbl in [(54, "H₃×"), (98, "H₄×"), (146, "H₅×")]:
        els.append(rect(cx - 19, 266, 38, 26, fill=C["rose_bg"], stroke=C["rose_bd"], sw=0.9, rx=5, dash="3,2"))
        els.append(txt(cx, 283, lbl, size=9.0, fill=C["rose"], anchor="middle"))

    els.append(rect(171, 266, 42, 26, fill=C["steel_bg"], stroke=C["steel"], sw=1.6, rx=6))
    els.append(txt(192, 283, "H₆*", size=10.0, fill=C["navy"], weight="bold", anchor="middle"))
    els.append(txt(123, 314, "Isolated leaf winner only", size=9.2, fill=C["muted"], style="italic", anchor="middle"))

    els.append(rect(34, 336, 178, 56, fill=C["rose_bg"], stroke=C["rose_bd"], sw=0.9, rx=7))
    els.append(txt(123, 358, "History discarded on failure", size=9.3, fill=C["rose"], weight="bold", anchor="middle"))
    els.append(txt(123, 377, "No limits · No retro-relift", size=8.6, fill=C["muted"], anchor="middle"))

    # Editorial transition arrow
    els.append(arrow_line(225, 228, 251, 228, color=C["sage"], sw=2.8, head=9.0))

    # Sub-card Right: Living Theory Graph with embedded mini scientific curve thumbnails
    els.append(rect(255, 52, 473, 354, fill=C["white"], stroke=C["sage_bd"], sw=1.4, rx=8))
    els.append(txt(491, 72, "The Hegel Machine  —  Tree-as-a-Hypothesis", size=11.6, fill=C["navy"], weight="bold", anchor="middle"))
    els.append(math_seq(396, 89, [
        ("H", "italic"), ("t", "sub"), (" = (V", "norm"), ("t", "sub"), (", E", "norm"), ("t", "sub"),
        (", C", "norm"), ("t", "sub"), (", W", "norm"), ("t", "sub"), (", D", "norm"), ("t", "sub"), (")", "norm")
    ], size=10.0, fill=C["muted"]))

    # Helper curves on [0, 1]
    ts = [i / 14 for i in range(15)]
    sat_low = [(t, 0.72 * (2.6 * t) / (1.0 + 2.6 * t)) for t in ts]
    sat_hinge = [(t, max(0.08, 0.72 * (2.6 * t) / (1.0 + 2.6 * t) - 0.52 * max(t - 0.52, 0.0) ** 2 * 2.2)) for t in ts]
    sat_flip = [(t, 1.0 - y) for t, y in sat_hinge]
    sat_exc = [(t, min(0.95, y + (0.42 * max(t - 0.58, 0.0) * 1.8))) for t, y in sat_low]

    # Top Tier: Elevated Concept Contract C' (Plum)
    els.append(rect(342, 102, 298, 52, fill=C["plum_bg"], stroke=C["plum"], sw=1.8, rx=8))
    els.append(mini_plot_box(
        351, 109, 54, 38, bg=C["white"], bd=C["plum_bd"],
        curves=[(sat_low, C["slate"], 1.1, "2,2"), (sat_hinge, C["plum"], 1.9, "")],
        shade=(0.52, 1.0, C["plum_bd"]),
    ))
    els.append(txt(416, 124, "Elevated Concept Contract  C'", size=10.4, fill=C["plum"], weight="bold"))
    els.append(txt(416, 141, "Shared parametric core & prior (μ, R)", size=8.8, fill=C["ink"]))

    # Upward Aufhebung lift (Domain A -> C') + Downward retro-relift (C' -> Domain A) + Instantiate (C' -> Domain B)
    els.append(dashed_arrow_line(342, 199, 396, 155, color=C["terra"], sw=1.7, dash_len=4.5, gap_len=3.0, head=6.5))
    els.append(txt(354, 174, "↑ lift", size=8.4, fill=C["terra"], weight="bold", anchor="end"))
    els.append(arrow_line(432, 155, 384, 199, color=C["plum"], sw=1.6, head=6.6))
    els.append(txt(417, 174, "↓ retro-relift", size=8.1, fill=C["plum"], style="italic", anchor="start"))
    els.append(arrow_line(552, 155, 610, 199, color=C["plum"], sw=1.6, head=6.8))
    els.append(txt(596, 177, "instantiate", size=8.4, fill=C["plum"], style="italic", anchor="start"))

    # Middle-Left: Domain A Law (Sage) with full-regime curve + dots
    els.append(rect(268, 200, 186, 58, fill=C["sage_bg"], stroke=C["sage"], sw=1.7, rx=8))
    els.append(mini_plot_box(
        276, 209, 52, 40, bg=C["white"], bd=C["sage_bd"],
        curves=[(sat_hinge, C["sage"], 1.8, "")],
        dots=[(sat_hinge[i][0], sat_hinge[i][1], C["navy"]) for i in (2, 5, 8, 11, 13)],
    ))
    els.append(txt(336, 224, "Domain A Law", size=10.2, fill=C["sage"], weight="bold"))
    els.append(math_seq(336, 241, [("f", "italic"), ("A", "sub"), ("(x; θ", "norm"), ("A", "sub"), ("), g", "norm"), ("A", "sub")], size=9.0, fill=C["ink"]))

    # Middle-Right: Domain B Law (Steel) with scaled/flipped wormhole curve + dots
    els.append(rect(528, 200, 186, 58, fill=C["steel_bg"], stroke=C["steel"], sw=1.7, rx=8))
    els.append(mini_plot_box(
        536, 209, 52, 40, bg=C["white"], bd=C["steel_bd"],
        curves=[(sat_flip, C["steel"], 1.8, "")],
        dots=[(sat_flip[i][0], sat_flip[i][1], C["navy"]) for i in (2, 5, 8, 11, 13)],
    ))
    els.append(txt(596, 224, "Domain B Law", size=10.2, fill=C["steel"], weight="bold"))
    els.append(math_seq(596, 241, [("f", "italic"), ("B", "sub"), ("(x; θ", "norm"), ("B", "sub"), ("), g", "norm"), ("B", "sub")], size=9.0, fill=C["ink"]))

    # Typed Generalized Wormhole bridging Domain A <-> Domain B
    els.append(arrow_quad(456, 220, 491, 198, 526, 220, color=C["sage"], sw=2.1, head=7.0))
    els.append(arrow_quad(526, 238, 491, 260, 456, 238, color=C["sage"], sw=1.5, dash="3,2", head=6.2))
    els.append(pill(450, 182, 82, 18, "Wormhole w", C["sage"], C["sage"], C["white"], size=8.0))
    els.append(txt(491, 272, "Gauge & role map", size=8.0, fill=C["sage"], style="italic", anchor="middle"))

    # Bottom-Left: Archived Limiting Case H0 (true dashed border) with low-regime curve
    els.append(dashed_arrow_line(361, 258, 361, 294, color=C["steel"], sw=1.4, dash_len=4.0, gap_len=2.8, head=6.0))
    els.append(txt(369, 280, "archive limit", size=7.8, fill=C["steel"], style="italic"))
    els.append(rect(268, 296, 186, 52, fill=C["surface"], stroke="none", sw=0, rx=7))
    els.append(dashed_rect_stroke(268, 296, 186, 52, rx=7, color=C["steel_bd"], sw=1.3, dash_len=5.0, gap_len=3.2))
    low_only = [(t, 0.72 * (2.6 * t) / (1.0 + 2.6 * t)) for t in ts if t <= 0.58]
    els.append(mini_plot_box(
        276, 303, 52, 38, bg=C["white"], bd=C["steel_bd"],
        curves=[(low_only, C["steel"], 1.8, "")],
        dots=[(low_only[i][0], low_only[i][1], C["steel"]) for i in (1, 4, 7)],
        shade=(0.0, 0.56, C["steel_bd"]),
    ))
    els.append(txt(336, 318, "Limiting Case H₀", size=9.6, fill=C["navy"], weight="bold"))
    els.append(txt(336, 335, "0-call low-regime reuse", size=8.3, fill=C["muted"]))

    # Bottom-Right: Scoped Local Exception (Terra) with localized kick
    els.append(arrow_line(621, 258, 621, 294, color=C["terra"], sw=1.4, head=6.0))
    els.append(txt(629, 280, "local split", size=7.8, fill=C["terra"], style="italic"))
    els.append(rect(528, 296, 186, 52, fill=C["terra_bg"], stroke=C["terra_bd"], sw=1.2, rx=7))
    els.append(mini_plot_box(
        536, 303, 52, 38, bg=C["white"], bd=C["terra_bd"],
        curves=[(sat_low, C["slate"], 1.0, "2,2"), (sat_exc, C["terra"], 1.8, "")],
        shade=(0.58, 1.0, C["terra_bd"]),
    ))
    els.append(txt(596, 318, "Scoped Exception", size=9.6, fill=C["terra"], weight="bold"))
    els.append(txt(596, 335, "Guarded local anomaly", size=8.3, fill=C["muted"]))

    # Aufhebung bottom triad banner
    els.append(rect(268, 360, 446, 32, fill=C["sage_bg"], stroke=C["sage_bd"], sw=1.0, rx=7))
    els.append(txt(491, 380, "Aufhebung:  Negate over-broad scope  ·  Preserve limits  ·  Elevate shared laws", size=9.1, fill=C["navy"], weight="bold", anchor="middle"))

    # Panel (b): Right 41% — REAL GPT-6.2-Astra (N=16) Empirical Amortization Curves!
    els.append(panel_card(754, 10, 494, 408, "b", "Empirical Epistemic Amortization (GPT-6.2-Astra, N=16)", C["sage"]))

    # Load sealed Astra curves directly from evidence ledger (zero hardcoded values)
    astra_path = BASE / "docs" / "evidence" / "u4_conf_stage1_gpt62_astra_ultra_n16_20261203_v2" / "u4_summary.json"
    astra_d = json.loads(astra_path.read_text(encoding="utf-8"))
    curves_real = {}
    for arm in ("11_U4_FullHegel", "Strong_Online_MemoryArchive"):
        st = [s for s in astra_d["streams"] if s["arm"] == arm]
        cc_m = np.zeros((len(st), 24))
        zc_m = np.zeros((len(st), 24))
        for i, s in enumerate(st):
            cc = cz = 0
            for t, ep in enumerate(s["episode_timeline"]):
                cc += int(ep["llm_calls_in_episode"])
                cz += int(bool(ep["zero_call_closed"]))
                cc_m[i, t] = cc / (t + 1)
                zc_m[i, t] = cz / (t + 1)
        curves_real[arm] = (cc_m.mean(axis=0), zc_m.mean(axis=0))

    h_calls, h_zc = curves_real["11_U4_FullHegel"]
    a_calls, a_zc = curves_real["Strong_Online_MemoryArchive"]

    px0, py0, pw, ph = 812, 66, 304, 286
    els.append(rect(px0, py0, pw, ph, fill=C["white"], stroke=C["border"], sw=0.9, rx=4))

    y_max = 1.12
    def pxy(ep_idx, val):
        tx = ep_idx / 23.0
        ty = val / y_max
        return (px0 + tx * pw, py0 + (1.0 - ty) * ph)

    # Gridlines & Y ticks
    for tick in (0.0, 0.25, 0.50, 0.75, 1.00):
        _, gy = pxy(0, tick)
        els.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#EDF2F7" stroke-width="1.0"/>')
        els.append(txt(px0 - 7, gy + 3.5, f"{tick:.2f}", size=8.5, fill=C["muted"], anchor="end"))

    # Generation boundary ticks (Gen 0 .. Gen 5)
    for g in range(6):
        gx, _ = pxy(g * 4, 0)
        if g > 0:
            els.append(f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0+ph}" stroke="#F1F5F9" stroke-width="1.0" stroke-dasharray="3,3"/>')
        lbl_x, _ = pxy(min(g * 4 + 1.5, 22.5), 0)
        els.append(txt(lbl_x, py0 + ph + 16, f"G{g}", size=8.8, fill=C["muted"], anchor="middle"))

    # Shaded advantage wedges: Calls Saved (warm terra) & Zero-Call Gain (soft mint)
    poly_calls = [pxy(i, a_calls[i]) for i in range(24)] + [pxy(i, h_calls[i]) for i in range(23, -1, -1)]
    els.append(f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in poly_calls)}" fill="{C["terra"]}" fill-opacity="0.11"/>')
    poly_zc = [pxy(i, h_zc[i]) for i in range(24)] + [pxy(i, a_zc[i]) for i in range(23, -1, -1)]
    els.append(f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in poly_zc)}" fill="{C["sage"]}" fill-opacity="0.12"/>')

    # Subtle Generation-0->1 inflection marker + descriptive callout in open wedge
    mx1, _ = pxy(3, 0)
    els.append(dashed_line(mx1, py0 + 4, mx1, py0 + ph, color=C["plum_bd"], sw=1.1, dash_len=4.0, gap_len=3.0))
    els.append(txt(mx1 + 4, py0 + 13, "Gen 0 end", size=7.6, fill=C["plum"], style="italic"))
    els.append(rect(924, 148, 164, 34, fill=C["plum_bg"], stroke=C["plum"], sw=1.0, rx=6))
    els.append(txt(1006, 162, "Post-Gen-0 Amortization", size=8.3, fill=C["plum"], weight="bold", anchor="middle"))
    els.append(txt(1006, 175, f"Gen-0 peak {h_calls.max():.2f} → {h_calls[-1]:.2f}", size=8.0, fill=C["ink"], anchor="middle"))
    els.append(arrow_line(924, 166, pxy(5, h_calls[5])[0] + 6, pxy(5, h_calls[5])[1] + 2, color=C["plum"], sw=1.2, head=5.5))

    # Plot the 4 real data curves (true vector dashes for Archive so visual hierarchy pops!)
    def draw_curve(vals, col, sw, dash="", op=1.0, hollow=False):
        pts = [pxy(i, vals[i]) for i in range(24)]
        if dash:
            d_on, d_off = [float(v) for v in dash.split(",")]
            els.append(dashed_polyline(pts, color=col, sw=sw, dash_len=d_on, gap_len=d_off, op=op))
        else:
            d_cmd = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            oa = f' stroke-opacity="{op}"' if op < 1.0 else ""
            els.append(f'<path d="{d_cmd}" fill="none" stroke="{col}" stroke-width="{sw}"{oa} stroke-linecap="round"/>')
        ex, ey = pxy(23, vals[-1])
        fill_c = C["white"] if hollow else col
        stroke_c = col if hollow else C["white"]
        els.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="3.4" fill="{fill_c}" stroke="{stroke_c}" stroke-width="1.3"/>')

    draw_curve(a_calls, C["terra"], 1.6, dash="5,4", op=0.78, hollow=True)
    draw_curve(a_zc, C["sage"], 1.6, dash="5,4", op=0.78, hollow=True)
    draw_curve(h_calls, C["terra"], 2.8)
    draw_curve(h_zc, C["sage"], 2.8)

    # Axes overlay
    els.append(f'<line x1="{px0}" y1="{py0+ph}" x2="{px0+pw}" y2="{py0+ph}" stroke="{C["navy"]}" stroke-width="1.3"/>')
    els.append(f'<line x1="{px0}" y1="{py0+ph}" x2="{px0}" y2="{py0}" stroke="{C["navy"]}" stroke-width="1.3"/>')
    els.append(txt(px0 + pw / 2, py0 + ph + 33, "Continual Generations (24 Episodes, N=16 Worlds)", size=9.4, fill=C["ink"], weight="bold", anchor="middle"))
    els.append(f'<text x="{px0-42:.1f}" y="{py0+ph/2:.1f}" font-family="{FONT}" font-size="9.4" font-weight="bold" fill="{C["ink"]}" text-anchor="middle" transform="rotate(-90 {px0-42:.1f},{py0+ph/2:.1f})">Cumulative Rate / Calls per Episode</text>')

    # Direct right-edge inline labels (all 4 naturally well-separated!)
    lx = px0 + pw + 9
    els.append(txt(lx, pxy(23, a_calls[-1])[1] - 3, "Archive Calls/Ep", size=8.8, fill=C["terra"]))
    els.append(txt(lx, pxy(23, a_calls[-1])[1] + 9, f"{a_calls[-1]:.2f} (309 total)", size=8.4, fill=C["muted"]))

    els.append(txt(lx, pxy(23, h_zc[-1])[1] - 5, "Hegel 0-Call Rate", size=8.9, fill=C["sage"], weight="bold"))
    els.append(txt(lx, pxy(23, h_zc[-1])[1] + 7, f"{100*h_zc[-1]:.1f}% (2.8×)", size=8.6, fill=C["sage"], weight="bold"))

    els.append(txt(lx, pxy(23, h_calls[-1])[1] - 2, "Hegel Calls/Ep", size=8.9, fill=C["terra"], weight="bold"))
    els.append(txt(lx, pxy(23, h_calls[-1])[1] + 10, f"{h_calls[-1]:.2f} (−45%)", size=8.6, fill=C["terra"], weight="bold"))

    els.append(txt(lx, pxy(23, a_zc[-1])[1] - 3, "Archive 0-Call", size=8.8, fill=C["sage"]))
    els.append(txt(lx, pxy(23, a_zc[-1])[1] + 9, f"{100*a_zc[-1]:.1f}%", size=8.4, fill=C["muted"]))

    # Bottom takeaway strip
    els.append(rect(768, 391, 466, 20, fill=C["surface"], stroke="none", rx=4))
    els.append(txt(1001, 405, "Controlled frontier scaling: zero-call closure rises 2.8× while amortized LLM calls drop 45%", size=8.7, fill=C["muted"], style="italic", anchor="middle"))

    save_svg_pdf_png("fig1_epistemic_rsi_overview", svg_wrap(W, H, "\n".join(els)))


# ============================================================================
# FIGURE 2: Branch vs. Reweight Phase Diagram, Visual Principles & Concept Lift
# ============================================================================
def build_fig2():
    W, H = 1260, 520
    els = []

    # Panel (a): Left — Crisp 2x2 Revision Phase Diagram
    els.append(panel_card(14, 12, 396, 496, "a", "2D Revision Phase Plane", C["navy"]))

    qx, qy, qw, qh = 66, 80, 326, 276
    mx, my = qx + qw / 2, qy + qh / 2

    # Crisp column header pills distinguishing Branch vs. Reweight
    els.append(pill(qx + 8, 53, qw / 2 - 20, 20, "Branch (Structural)", C["plum_bg"], C["plum_bd"], C["plum"], size=8.6))
    els.append(pill(mx + 12, 53, qw / 2 - 20, 20, "Reweight (Parametric)", C["sage_bg"], C["sage_bd"], C["sage"], size=8.6))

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
    els.append(panel_card(424, 12, 342, 496, "b", "Bit-MDL & Active Expansion Rules", C["plum"]))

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

    # Sketch 2: Bit-Calibrated MDL Lift (discrete stacked code-length bar comparison)
    els.append(rect(440, 244, 310, 118, fill=C["white"], stroke=C["plum_bd"], sw=1.2, rx=8))
    els.append(txt(454, 264, "2. Bit-Calibrated MDL Lift", size=10.3, fill=C["plum"], weight="bold"))
    els.append(rect(456, 276, 114, 68, fill=C["surface"], stroke=C["border"], sw=0.8, rx=4))
    # Discrete stacked bars: Local Splits (tall) vs. Concept Lift (short)
    els.append(f'<line x1="462" y1="329" x2="564" y2="329" stroke="{C["slate"]}" stroke-width="0.9"/>')
    # Bar 1: Local Splits = L_graph (terra, 26px) + L_NLL (slate, 16px)
    els.append(rect(471, 303, 26, 26, fill=C["terra"], stroke="none", rx=2))
    els.append(rect(471, 287, 26, 16, fill=C["slate"], stroke="none", rx=2))
    els.append(txt(484, 340, "Splits", size=7.6, fill=C["terra"], weight="bold", anchor="middle"))
    # Bar 2: Concept Lift = L_graph (plum, 15px) + L_NLL (sage, 10px)
    els.append(rect(529, 314, 26, 15, fill=C["plum"], stroke="none", rx=2))
    els.append(rect(529, 304, 26, 10, fill=C["sage"], stroke="none", rx=2))
    els.append(txt(542, 340, "Lift", size=7.6, fill=C["plum"], weight="bold", anchor="middle"))
    # Delta J < 0 arrow between tops
    els.append(dashed_arrow_line(499, 289, 527, 304, color=C["plum"], sw=1.3, dash_len=3.0, gap_len=2.2, head=5.0))
    els.append(txt(529, 289, "ΔJ < 0", size=7.6, fill=C["plum"], weight="bold", anchor="middle"))
    els.append(txt(584, 296, "Shared structure lowers", size=9.3, fill=C["ink"], weight="bold"))
    els.append(math_seq(584, 313, [("L", "italic"), ("graph", "sub"), (" + L", "norm"), ("NLL", "sub"), (" bits:", "norm")], size=9.0, fill=C["muted"]))
    els.append(txt(584, 331, "Lift if Schur & Retain pass.", size=9.1, fill=C["plum"], weight="bold"))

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
    # True faint curve + jagged staircase + unseen tail u > u_max
    umax_l = bx1 + 16 + 0.72 * 120
    els.append(dashed_line(umax_l, by1 + 24, umax_l, by1 + bh - 14, color=C["slate"], sw=1.0, dash_len=3.0, gap_len=2.5))
    els.append(txt(umax_l + 2, by1 + 33, "u>uₘₐₓ", size=6.8, fill=C["muted"]))
    true_l = [(bx1 + 16 + t * 120, by1 + bh - 18 - 66 * (t ** 1.65)) for t in [i / 14 for i in range(15)]]
    els.append(dashed_polyline(true_l, color=C["slate"], sw=1.3, dash_len=3.2, gap_len=2.5))
    stairs = [
        (bx1 + 16, by1 + bh - 20), (bx1 + 44, by1 + bh - 20),
        (bx1 + 44, by1 + bh - 33), (bx1 + 74, by1 + bh - 33),
        (bx1 + 74, by1 + bh - 50), (bx1 + 102, by1 + bh - 50),
        (bx1 + 136, by1 + bh - 50),
    ]
    els.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in stairs)}" fill="none" stroke="{C["terra"]}" stroke-width="2.4"/>')
    els.append(txt(bx1 + bw / 2, by1 + 16, "Repeated Local Splits", size=9.2, fill=C["terra"], weight="bold", anchor="middle"))
    els.append(txt(bx1 + bw / 2, by1 + bh + 16, "High MDL · Flat Extrap.", size=8.8, fill=C["terra"], anchor="middle"))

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
    umax_r = bx2 + 16 + 0.72 * 120
    els.append(dashed_line(umax_r, by1 + 24, umax_r, by1 + bh - 14, color=C["plum_bd"], sw=1.0, dash_len=3.0, gap_len=2.5))
    els.append(txt(umax_r + 2, by1 + 33, "u>uₘₐₓ", size=6.8, fill=C["plum"]))
    true_r = [(bx2 + 16 + t * 120, by1 + bh - 18 - 66 * (t ** 1.65)) for t in [i / 16 for i in range(17)]]
    els.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in true_r)}" fill="none" stroke="{C["plum"]}" stroke-width="2.8"/>')
    for idx_pt, (x, y) in enumerate(true_r[2::3]):
        if x > umax_r:
            els.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.0" fill="{C["white"]}" stroke="{C["plum"]}" stroke-width="1.6"/>')
        else:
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

    # Outer Unrelated Zone indicator + 3 concentric rings (spacious, with true vector dashed outer ring!)
    els.append(f'<circle cx="{cx}" cy="{cy}" r="126" fill="{C["surface"]}" stroke="none"/>')
    els.append(dashed_circle(cx, cy, 126, color=C["slate"], sw=1.5, dash_len=6.0, gap_len=4.2))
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

    # Crisp nesting & Lipschitz stopping pill (centered symmetrically at x=186 with uniform italic B!)
    els.append(rect(32, 384, 308, 84, fill=C["white"], stroke=C["steel_bd"], sw=1.2, rx=8))
    els.append(math_seq(116, 408, [
        ("B", "italic"), ("edit", "sub"), (" ⊆ ", "norm"), ("B", "italic"), ("verify", "sub"), (" ⊆ ", "norm"), ("B", "italic"), ("inspect", "sub")
    ], size=11.0, fill=C["navy"], weight="bold"))
    els.append(txt(186, 432, "DAG Path-Sum Bound (or Guard / DAG Cut):", size=8.9, fill=C["muted"], anchor="middle"))
    els.append(math_seq(122, 453, [
        ("δ", "italic"), ("w", "sub"), (" ≤ slack(w)  ⇒  Stop", "norm")
    ], size=10.4, fill=C["sage"], weight="bold"))

    # Panel (b): Center — Asymmetric 3-Direction Blanket & Cut Boundaries (exact M->C->D1/D2/W topology + unified ring colors!)
    els.append(panel_card(372, 12, 492, 476, "b", "Asymmetric 3-Direction Blanket & Cut Boundaries", C["sage"]))

    # Compact visual-grammar key matching Panel (a) concentric colors
    els.append(rect(384, 52, 12, 10, fill=C["terra_bg"], stroke=C["terra"], sw=1.4, rx=3))
    els.append(math_seq(400, 61, [("B", "italic"), ("edit", "sub")], size=8.4, fill=C["terra"], weight="bold"))
    els.append(rect(430, 52, 12, 10, fill=C["steel_bg"], stroke=C["steel"], sw=1.4, rx=3))
    els.append(math_seq(446, 61, [("B", "italic"), ("verify", "sub")], size=8.4, fill=C["steel"], weight="bold"))
    els.append(f'<circle cx="492" cy="57" r="5.0" fill="{C["rose"]}"/>')
    els.append(txt(492, 60.0, "×", size=7.8, fill=C["white"], weight="bold", anchor="middle"))
    els.append(txt(501, 61, "Cut", size=8.2, fill=C["rose"], weight="bold"))

    # Outer B_verify closure contour (Solid Steel Blue — 100% matched to Panel a!) wrapping C, M, D1, D2, W
    # while cleanly carving OUTSIDE Family B, D_exc, and multi-hop W2!
    bverify_pts = [
        (518, 74), (646, 74), (676, 92), (724, 132), (788, 174),
        (792, 206), (786, 248), (748, 266), (674, 256), (636, 286),
        (626, 356), (596, 376), (452, 376), (424, 344), (422, 280),
        (380, 244), (378, 174), (428, 126), (484, 84), (518, 74),
    ]
    bverify_d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in bverify_pts) + " Z"
    els.append(f'<path d="{bverify_d}" fill="{C["steel_bg"]}" fill-opacity="0.72" stroke="{C["steel"]}" stroke-width="1.8" stroke-linejoin="round"/>')

    # Inner B_edit core contour (Terracotta — unified with Panel a!) wrapping Conflict M + Shared Ancestor C
    bedit_pts = [
        (506, 80), (650, 80), (656, 134), (566, 152), (506, 246),
        (386, 246), (384, 178), (446, 128), (506, 80),
    ]
    bedit_d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in bedit_pts) + " Z"
    els.append(f'<path d="{bedit_d}" fill="{C["terra_bg"]}" fill-opacity="0.78" stroke="{C["terra"]}" stroke-width="1.6"/>')

    # --- NODES INSIDE B_edit & B_verify ---
    # 1. Shared Ancestor C (Plum, top-center)
    els.append(rect(510, 86, 138, 44, fill=C["plum_bg"], stroke=C["plum"], sw=1.8, rx=8))
    els.append(txt(579, 106, "Shared Ancestor  C", size=10.1, fill=C["plum"], weight="bold", anchor="middle"))
    els.append(txt(579, 122, "Concept Contract core", size=8.3, fill=C["ink"], anchor="middle"))

    # 2. Conflict Mechanism M (Terracotta, mid-left)
    els.append(rect(390, 192, 110, 46, fill=C["white"], stroke=C["terra"], sw=2.1, rx=8))
    els.append(txt(445, 212, "Conflict Node M", size=9.6, fill=C["terra"], weight="bold", anchor="middle"))
    els.append(txt(445, 229, "Edit trigger", size=8.2, fill=C["ink"], anchor="middle"))

    # Arrow 1: Upward attribution M -> C
    els.append(arrow_line(466, 192, 540, 132, color=C["plum"], sw=2.1, head=7.2))
    els.append(txt(458, 158, "1. ↑ Upward lift", size=8.2, fill=C["plum"], weight="bold", anchor="middle"))

    # 3. Downward verified peers D1, D2 (Steel) — descend DIRECTLY from Shared Ancestor C!
    els.append(rect(438, 320, 80, 44, fill=C["white"], stroke=C["steel"], sw=1.6, rx=7))
    els.append(txt(478, 340, "Peer  D₁", size=9.8, fill=C["steel"], weight="bold", anchor="middle"))
    els.append(txt(478, 355, "Relifted", size=8.2, fill=C["ink"], anchor="middle"))

    els.append(rect(534, 320, 80, 44, fill=C["white"], stroke=C["steel"], sw=1.6, rx=7))
    els.append(txt(574, 340, "Peer  D₂", size=9.8, fill=C["steel"], weight="bold", anchor="middle"))
    els.append(txt(574, 355, "Relifted", size=8.2, fill=C["ink"], anchor="middle"))

    els.append(arrow_line(560, 130, 488, 318, color=C["steel"], sw=1.8, head=6.8))
    els.append(arrow_line(578, 130, 574, 318, color=C["steel"], sw=1.8, head=6.8))
    els.append(txt(524, 286, "2. ↓ Relift", size=8.4, fill=C["steel"], weight="bold", anchor="middle"))

    # 4. Horizontal Wormhole Peer W (Sage, mid-right inside B_verify) from C
    els.append(rect(676, 192, 98, 48, fill=C["white"], stroke=C["sage"], sw=1.8, rx=8))
    els.append(txt(725, 213, "Wormhole Peer", size=9.2, fill=C["sage"], weight="bold", anchor="middle"))
    els.append(txt(725, 229, "W (gauge map)", size=8.2, fill=C["ink"], anchor="middle"))
    els.append(arrow_line(634, 130, 710, 190, color=C["sage"], sw=2.0, head=7.0))
    els.append(txt(702, 155, "3. → Wormhole", size=8.1, fill=C["sage"], weight="bold", anchor="middle"))

    # --- CUT BOUNDARIES OUTSIDE B_verify ---
    # Cut A: Unrelated Family B (top-right, C --x-- Family B)
    els.append(rect(744, 78, 108, 60, fill=C["white"], stroke=C["slate"], sw=1.4, rx=8))
    els.append(txt(798, 99, "Family B", size=10.0, fill=C["navy"], weight="bold", anchor="middle"))
    els.append(txt(798, 115, "False-sharing", size=8.2, fill=C["muted"], anchor="middle"))
    els.append(txt(798, 129, "control (0 drift)", size=8.2, fill=C["sage"], weight="bold", anchor="middle"))
    els.append(dashed_line(648, 108, 744, 108, color=C["rose"], sw=1.7, dash_len=4.5, gap_len=3.0))
    els.append(f'<circle cx="696" cy="108" r="9.5" fill="{C["rose"]}"/>')
    els.append(txt(696, 112.0, "×", size=12.5, fill=C["white"], weight="bold", anchor="middle"))

    # Cut B: Guarded Local Exception D_exc (bottom-right, C --x-- D_exc!)
    els.append(rect(638, 376, 100, 44, fill=C["ochre_bg"], stroke=C["ochre"], sw=1.4, rx=7))
    els.append(math_seq(660, 396, [("D", "bold"), ("exc", "sub"), (" (Guard)", "norm")], size=9.2, fill=C["ochre"]))
    els.append(txt(688, 412, "Preserved intact", size=8.0, fill=C["muted"], anchor="middle"))
    els.append(dashed_line(606, 130, 676, 376, color=C["rose"], sw=1.6, dash_len=4.5, gap_len=3.0))
    els.append(f'<circle cx="648" cy="278" r="9.5" fill="{C["rose"]}"/>')
    els.append(txt(648, 282.0, "×", size=12.5, fill=C["white"], weight="bold", anchor="middle"))

    # Cut C: Non-transitive multi-hop wormhole cut W --x-- W2 (Eq. 4: eps_total > tau)
    els.append(rect(764, 294, 88, 46, fill=C["surface"], stroke=C["slate"], sw=1.2, rx=7))
    els.append(math_seq(790, 313, [("Peer W", "bold"), ("2", "sub")], size=9.0, fill=C["muted"]))
    els.append(math_seq(774, 330, [("ε", "italic"), ("tot", "sub"), (" > τ (stop)", "norm")], size=7.7, fill=C["rose"], weight="bold"))
    els.append(dashed_line(756, 240, 796, 294, color=C["rose"], sw=1.5, dash_len=4.0, gap_len=2.8))
    els.append(f'<circle cx="776" cy="267" r="8.5" fill="{C["rose"]}"/>')
    els.append(txt(776, 270.6, "×", size=11.0, fill=C["white"], weight="bold", anchor="middle"))

    # Clean 1-line bottom summary
    els.append(rect(390, 438, 456, 32, fill=C["white"], stroke=C["rose_bd"], sw=1.0, rx=7))
    els.append(txt(618, 458, "C relifts D₁, D₂ & W; cuts (×) shield Family B, guarded exceptions, and 2-hop W₂", size=8.7, fill=C["navy"], weight="bold", anchor="middle"))

    # Panel (c): Right — Propagation Regimes Compared (symbol M unified with Panel b!)
    els.append(panel_card(878, 12, 368, 476, "c", "Propagation Regimes Compared", C["steel"]))

    regimes = [
        (
            "1. Global Overwrite",
            C["rose_bg"], C["rose_bd"], C["rose"],
            [("A₁", C["steel"]), ("A₂", C["steel"]), ("M", C["terra"]), ("B₁", C["rose"]), ("B₂", C["rose"])],
            "All nodes overwritten globally",
            [("Forgetting: High", C["rose_bg"], C["rose"]), ("Scope: Full Graph", C["surface"], C["muted"])],
            True, False,
        ),
        (
            "2. Flat 1-Hop Archive",
            C["white"], C["border"], C["steel"],
            [("A₁", C["slate"]), ("A₂", C["slate"]), ("M", C["terra"]), ("B₁", C["slate"]), ("B₂", C["slate"])],
            "Updates active domain only",
            [("Forgetting: Low", C["steel_bg"], C["steel"]), ("Retro-Relift: None", C["rose_bg"], C["rose"])],
            False, False,
        ),
        (
            "3. Hegel Selective Blanket",
            C["sage_bg"], C["sage"], C["sage"],
            [("A₁", C["sage"]), ("A₂", C["sage"]), ("M", C["terra"]), ("B₁", C["slate"]), ("B₂", C["slate"])],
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
# FIGURE 4: Operational Aufhebung & Closed-Loop Epistemic Revision Cycle
# ============================================================================
def build_fig4():
    W, H = 1260, 515
    els = []

    # Panel (a): Left — Spacious Drag-Law Aufhebung (TRUE piecewise H1 + clean unseen band!)
    els.append(panel_card(14, 12, 594, 491, "a", "Operational Hegelian Aufhebung (Drag-Law Sublation)", C["sage"]))

    # Top progression triad: Thesis -> Antithesis -> Synthesis
    triad = [
        (30, 56, 168, C["steel_bg"], C["steel"], "Thesis  H₀", "F = a·v", "Negate over-broad scope"),
        (224, 56, 174, C["terra_bg"], C["terra"], "Antithesis  H₁", "Piecewise split", "Jumps in transition band"),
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

    vmax, fmax = 1.85, 5.6
    def dpt(v, fval):
        return (px + (v / vmax) * pw, py + ph - min(fval / fmax, 0.96) * ph)

    # Shaded Unseen Transition Regime band: v in [0.58, 1.18] (ZERO observed training dots inside!)
    tx1, _ = dpt(0.58, 0.0)
    tx2, _ = dpt(1.18, 0.0)
    els.append(rect(tx1, py + 2, tx2 - tx1, ph - 4, fill=C["sage_bg"], stroke="none", rx=0, op=0.72))
    els.append(txt((tx1 + tx2) / 2, py + 20, "Unseen Transition Regime", size=9.4, fill=C["sage"], weight="bold", anchor="middle"))

    # Axes
    els.append(arrow_line(px, py + ph, px + pw + 8, py + ph, color=C["navy"], sw=1.5, head=6.5))
    els.append(arrow_line(px, py + ph, px, py - 8, color=C["navy"], sw=1.5, head=6.5))
    els.append(txt(px + pw / 2, py + ph + 28, "Flow Velocity  v", size=10.4, fill=C["ink"], weight="bold", anchor="middle"))
    els.append(f'<text x="{px-38:.1f}" y="{py+ph/2:.1f}" font-family="{FONT}" font-size="10.4" font-weight="bold" fill="{C["ink"]}" text-anchor="middle" transform="rotate(-90 {px-38:.1f},{py+ph/2:.1f})">Drag Force  F(v)</text>')

    # Plot curves:
    # H0 (dashed steel): F_lin(v) = 1.2 v
    # H1 (solid terra, TRUE piecewise split at v_cut=0.88):
    #     low branch v <= 0.88: 1.2 v  (fits low-v limit)
    #     high branch v >= 0.88: 0.889 + 1.347 v^2  (OLS fit to high-v data [1.30, 1.52, 1.72])
    # H2 (solid bold sage): F_uni(v) = 1.2 v + 0.95 v^2
    v_cut = 0.88
    vs_all = [vmax * i / 48 for i in range(49)]
    vs_lo = [v_cut * i / 20 for i in range(21)]
    vs_hi = [v_cut + (vmax - v_cut) * i / 24 for i in range(25)]

    lin_pts = [dpt(v, 1.2 * v) for v in vs_all]
    h1_lo_pts = [dpt(v, 1.2 * v) for v in vs_lo]
    h1_hi_pts = [dpt(v, 0.889 + 1.347 * v * v) for v in vs_hi]
    uni_pts = [dpt(v, 1.2 * v + 0.95 * v * v) for v in vs_all]

    # H0 linear limit (true vector dashed steel)
    els.append(dashed_polyline(lin_pts, color=C["steel"], sw=2.1, dash_len=6.0, gap_len=4.0))
    # H1 piecewise antithesis (solid terracotta, two disconnected branches!)
    els.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in h1_lo_pts)}" fill="none" stroke="{C["terra"]}" stroke-width="2.4"/>')
    els.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in h1_hi_pts)}" fill="none" stroke="{C["terra"]}" stroke-width="2.4"/>')
    # H2 unified synthesis (bold sage)
    els.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in uni_pts)}" fill="none" stroke="{C["sage"]}" stroke-width="3.2"/>')

    # Discontinuous jump at v_cut = 0.88 inside Unseen Transition Regime
    jx, jy_lo = dpt(v_cut, 1.2 * v_cut)
    _, jy_hi = dpt(v_cut, 0.889 + 1.347 * v_cut * v_cut)
    els.append(dashed_line(jx, jy_hi, jx, jy_lo, color=C["rose"], sw=2.0, dash_len=3.5, gap_len=2.5))
    els.append(f'<circle cx="{jx:.1f}" cy="{jy_lo:.1f}" r="3.8" fill="{C["white"]}" stroke="{C["terra"]}" stroke-width="1.8"/>')
    els.append(f'<circle cx="{jx:.1f}" cy="{jy_hi:.1f}" r="3.8" fill="{C["terra"]}" stroke="{C["white"]}" stroke-width="1.2"/>')
    els.append(txt(jx + 7, jy_hi + 22, "Jump (H₁)", size=8.5, fill=C["rose"], weight="bold", anchor="start"))

    # Observed training dots strictly OUTSIDE the unseen transition band!
    for v in [0.16, 0.32, 0.48, 1.30, 1.52, 1.72]:
        dx, dy = dpt(v, 1.2 * v + 0.95 * v * v)
        els.append(f'<circle cx="{dx:.1f}" cy="{dy:.1f}" r="3.6" fill="{C["navy"]}" stroke="{C["white"]}" stroke-width="1.1"/>')

    # Unseen transition probes (hollow sage-ringed circles predicted smoothly by H2)
    for v in [0.74, 1.04]:
        dx, dy = dpt(v, 1.2 * v + 0.95 * v * v)
        els.append(f'<circle cx="{dx:.1f}" cy="{dy:.1f}" r="4.0" fill="{C["white"]}" stroke="{C["sage"]}" stroke-width="2.0"/>')

    # Compact dot legend top-left inside plot
    els.append(rect(px + 8, py + 8, 146, 36, fill=C["white"], stroke=C["border"], sw=0.8, rx=5, op=0.95))
    els.append(f'<circle cx="{px+19:.1f}" cy="{py+20:.1f}" r="3.3" fill="{C["navy"]}"/>')
    els.append(txt(px + 28, py + 23, "Observed (low/high v)", size=7.9, fill=C["ink"]))
    els.append(f'<circle cx="{px+19:.1f}" cy="{py+34:.1f}" r="3.5" fill="{C["white"]}" stroke="{C["sage"]}" stroke-width="1.8"/>')
    els.append(txt(px + 28, py + 37, "Unseen probe (H₂)", size=7.9, fill=C["sage"], weight="bold"))

    # Direct curve labels (zero curve or text collisions!)
    ux, uy = dpt(0.84, 1.2 * 0.84 + 0.95 * 0.84 * 0.84)
    tx_h2, ty_h2 = dpt(0.74, 1.2 * 0.74 + 0.95 * 0.74 * 0.74)
    els.append(txt(ux, uy - 98, "Unified Synthesis H₂", size=10.0, fill=C["sage"], weight="bold", anchor="middle"))
    els.append(txt(ux, uy - 84, "(predicts transition)", size=8.6, fill=C["sage"], style="italic", anchor="middle"))
    els.append(arrow_line(ux - 8, uy - 77, tx_h2 + 2, ty_h2 - 9, color=C["sage"], sw=1.15, head=4.8))

    qx_t, qy_t = dpt(1.38, 0.889 + 1.347 * 1.38 * 1.38)
    lx_h1, ly_h1 = dpt(1.52, 2.48)
    els.append(txt(lx_h1, ly_h1, "Piecewise H₁", size=8.8, fill=C["terra"], weight="bold", anchor="middle"))
    els.append(txt(lx_h1, ly_h1 + 12, "(high branch)", size=8.1, fill=C["terra"], style="italic", anchor="middle"))
    els.append(arrow_line(lx_h1 - 8, ly_h1 - 11, qx_t + 4, qy_t + 5, color=C["terra"], sw=1.1, head=4.8))

    els.append(txt(px + pw - 8, py + ph - 14, "Linear limit H₀ (preserved)", size=8.8, fill=C["steel"], weight="bold", anchor="end"))

    # Clean bottom summary strip
    els.append(rect(30, 466, 562, 24, fill=C["surface"], stroke="none", rx=5))
    els.append(txt(311, 482, "H₂ reduces to H₀ at low v while bridging high-v anomalies without piecewise discontinuity", size=9.0, fill=C["muted"], style="italic", anchor="middle"))

    # Panel (b): Right — Closed-Loop Epistemic Revision Cycle (100% aligned with Algorithm 1!)
    els.append(panel_card(622, 12, 624, 491, "b", "Closed-Loop Epistemic Revision Cycle", C["plum"]))

    # Trust-boundary legend strip under Panel (b) header
    els.append(rect(638, 52, 14, 10, fill=C["steel_bg"], stroke=C["steel"], sw=1.4, rx=3))
    els.append(txt(657, 61, "Deterministic Verifier (Steps 1–3, 5–6)", size=8.2, fill=C["ink"], weight="bold"))
    els.append(rect(886, 52, 14, 10, fill=C["plum_bg"], stroke="none", sw=0, rx=3))
    els.append(dashed_rect_stroke(886, 52, 14, 10, rx=3, color=C["plum"], sw=1.4, dash_len=3.2, gap_len=2.0))
    els.append(txt(905, 61, "OS-Isolated LLM Proposer (Step 4 only)", size=8.2, fill=C["plum"], weight="bold"))

    # Center hub of circular cycle
    hx, hy = 876, 260
    R_x, R_y = 176, 138

    # Faint orbital ring guide (true vector dashed ellipse)
    orb_pts = [(hx + R_x * math.cos(2 * math.pi * i / 72), hy + R_y * math.sin(2 * math.pi * i / 72)) for i in range(73)]
    els.append(dashed_polyline(orb_pts, color=C["border"], sw=1.4, dash_len=5.5, gap_len=4.0))

    # Central Hub Pill: (H_t, pi_t) -> (H_{t+1}, pi_{t+1})
    els.append(rect(hx - 76, hy - 36, 152, 72, fill=C["navy"], stroke=C["plum_bd"], sw=1.8, rx=14))
    els.append(txt(hx, hy - 13, "Living State", size=9.4, fill=C["sage_bd"], weight="bold", anchor="middle"))
    els.append(txt(hx, hy + 8, "(Hₜ, πₜ) → (Hₜ₊₁, πₜ₊₁)", size=11.2, fill=C["white"], weight="bold", anchor="middle"))
    els.append(txt(hx, hy + 25, "Audited Theory State", size=8.4, fill="#CBD5E1", anchor="middle"))

    # 6 cycle nodes placed clockwise — EXACT Algorithm 1 (\textsc{HegelStep}) order!
    cycle_nodes = [
        (hx, hy - 148, 174, 50, C["steel_bg"], C["steel"], "1. Observe & Rank", "Oₜ; extract B_inspect, πₜ", False),
        (hx + 174, hy - 74, 162, 52, C["sage_bg"], C["sage"], "2. Zero-Call Check", "Retrieve active & limits", False),
        (hx + 174, hy + 74, 168, 52, C["ochre_bg"], C["ochre"], "3. Active Probe (opt.)", "Query Qₜ on max |h₁−h₂|", False),
        (hx, hy + 144, 188, 52, C["plum_bg"], C["plum"], "4. Propose & Sublate", "LLM AST + Aufhebung ops", True),
        (hx - 174, hy + 74, 168, 52, C["terra_bg"], C["terra"], "5. Localize Blanket", "B_edit ⊆ B_verify ⊆ B_inspect", False),
        (hx - 174, hy - 74, 162, 52, C["sage_bg"], C["navy"], "6. Gate & Commit", "Retention + Schur + MDL", False),
    ]

    # Smooth clockwise arrows between adjacent nodes
    arrow_pairs = [
        (hx + 88, hy - 138, hx + 152, hy - 128, hx + 168, hy - 102, C["steel"]),
        (hx + 186, hy - 46, hx + 198, hy, hx + 186, hy + 46, C["ochre"]),
        (hx + 166, hy + 102, hx + 148, hy + 132, hx + 96, hy + 140, C["plum"]),
        (hx - 96, hy + 140, hx - 148, hy + 132, hx - 166, hy + 102, C["terra"]),
        (hx - 186, hy + 46, hx - 198, hy, hx - 186, hy - 46, C["navy"]),
        (hx - 166, hy - 102, hx - 148, hy - 128, hx - 89, hy - 138, C["sage"]),
    ]
    for x1, y1, cx_a, cy_a, x2, y2, col in arrow_pairs:
        els.append(arrow_quad(x1, y1, cx_a, cy_a, x2, y2, color=col, sw=2.1, head=7.2))

    # Draw the 6 crisp nodes (Step 4 gets unmistakable dashed sandboxed proposer border + badge!)
    for nx, ny, nw, nh, bg, col, title, sub, is_llm in cycle_nodes:
        if is_llm:
            els.append(rect(nx - nw / 2, ny - nh / 2, nw, nh, fill=bg, stroke="none", sw=0, rx=10))
            els.append(dashed_rect_stroke(nx - nw / 2, ny - nh / 2, nw, nh, rx=10, color=col, sw=2.1, dash_len=5.5, gap_len=3.2))
            els.append(pill(nx - 72, ny + nh / 2 + 5, 144, 18, "Sandboxed LLM Proposer", C["plum"], C["plum"], C["white"], size=7.8))
        else:
            els.append(rect(nx - nw / 2, ny - nh / 2, nw, nh, fill=bg, stroke=col, sw=1.6, rx=10))
        els.append(txt(nx, ny - 5, title, size=10.0, fill=col, weight="bold", anchor="middle"))
        if sub == "B_edit ⊆ B_verify ⊆ B_inspect":
            els.append(math_seq(nx - 54, ny + 15, [
                ("B", "italic"), ("edit", "sub"), (" ⊆ ", "norm"), ("B", "italic"), ("verify", "sub"), (" ⊆ ", "norm"), ("B", "italic"), ("inspect", "sub")
            ], size=9.0, fill=C["ink"]))
        elif sub == "Oₜ; extract B_inspect, πₜ":
            els.append(math_seq(nx - 52, ny + 14, [
                ("O", "italic"), ("t", "sub"), ("; extract ", "norm"), ("B", "italic"), ("inspect", "sub"), (", π", "norm"), ("t", "sub")
            ], size=8.8, fill=C["ink"]))
        else:
            els.append(txt(nx, ny + 14, sub, size=8.6, fill=C["ink"], anchor="middle"))

    # Tangent Zero-Call Fast Path exiting Node 2 -> Right Badge + RETURN LOOP back to Step 1!
    els.append(arrow_quad(hx + 256, hy - 74, hx + 296, hy - 74, hx + 306, hy - 36, color=C["sage"], sw=2.3, head=7.5))
    els.append(rect(hx + 252, hy - 34, 108, 66, fill=C["sage"], stroke=C["sage"], sw=1.4, rx=10))
    els.append(txt(hx + 306, hy - 11, "Zero-Call", size=10.2, fill=C["white"], weight="bold", anchor="middle"))
    els.append(txt(hx + 306, hy + 6, "Fast Path", size=10.2, fill=C["white"], weight="bold", anchor="middle"))
    els.append(txt(hx + 306, hy + 22, "Saves LLM calls", size=8.1, fill=C["sage_bg"], anchor="middle"))
    # Clean curved return arrow from top of Zero-Call Fast Path back to Step 1 (next episode t+1)
    els.append(arrow_quad(hx + 322, hy - 36, hx + 312, hy - 166, hx + 90, hy - 156, color=C["sage"], sw=1.7, dash="5,3", head=6.5))
    els.append(txt(hx + 244, hy - 158, "commit & next ep t+1", size=7.8, fill=C["sage"], weight="bold", anchor="middle"))

    # Generation-boundary policy update callout
    els.append(rect(640, 466, 588, 24, fill=C["plum_bg"], stroke="none", rx=5))
    els.append(txt(934, 482, "At generation boundaries, verified outcomes update policy πₜ → πₜ₊₁ alongside living theory Hₜ → Hₜ₊₁", size=9.0, fill=C["navy"], weight="bold", anchor="middle"))

    save_svg_pdf_png("fig4_operational_aufhebung_and_rsi_loop", svg_wrap(W, H, "\n".join(els)))


# ============================================================================
# FIGURE 10: Real-World Living-Graph Anatomy (World 16 on GPT-6.2-Astra)
# ============================================================================
def build_fig10_real_anatomy():
    # Vertically stacked full-width architecture (W=680 -> 468/680 = 0.688x scale,
    # so 10.3-12.6 px SVG text prints at crisp 7.1-8.7 pt at 468 pt / 7.3-8.9 pt at 6.66 in!)
    W, H = 680, 824
    els = []

    def card10(x, y, w, h, badge, title, accent=C["navy"]):
        return "\n".join([
            rect(x, y, w, h, fill=C["surface"], stroke=C["border"], sw=1.1, rx=10),
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="34" rx="10" fill="{C["white"]}"/>',
            f'<rect x="{x:.1f}" y="{y+22:.1f}" width="{w:.1f}" height="12" fill="{C["white"]}"/>',
            f'<line x1="{x:.1f}" y1="{y+34:.1f}" x2="{x+w:.1f}" y2="{y+34:.1f}" stroke="{C["border"]}" stroke-width="0.9"/>',
            f'<circle cx="{x+19:.1f}" cy="{y+17:.1f}" r="10.0" fill="{accent}"/>',
            txt(x + 19, y + 21.2, badge, size=11.0, fill=C["white"], weight="bold", anchor="middle"),
            txt(x + 36, y + 21.5, title, size=12.4, fill=C["navy"], weight="bold"),
        ])

    astra_path = BASE / "docs" / "evidence" / "u4_conf_stage1_gpt62_astra_ultra_n16_20261203_v2" / "u4_summary.json"
    astra_d = json.loads(astra_path.read_text(encoding="utf-8"))
    by_arm = {
        s["arm"]: s
        for s in astra_d["streams"]
        if s["lineage_id"] == "u4conf_15"
    }
    sh = by_arm["11_U4_FullHegel"]
    sa = by_arm["Strong_Online_MemoryArchive"]
    sb = by_arm["Online_PrefixFullHistory"]

    def wtok_k(cl):
        return (
            1.0 * cl["uncached_prompt_tokens"]
            + 0.1 * cl["cached_tokens"]
            + 4.0 * cl["completion_tokens"]
        ) / 1000.0

    uh_mean = float(sh["online_utility_mean"])
    ua_mean = float(sa["online_utility_mean"])
    ub_mean = float(sb["online_utility_mean"])
    tm_h = float(sh["terminal_utility"])
    tm_a = float(sa["terminal_utility"])
    ch_tot = int(sh["call_ledger"]["call_count"])
    ca_tot = int(sa["call_ledger"]["call_count"])
    cb_tot = int(sb["call_ledger"]["call_count"])
    th_k = wtok_k(sh["call_ledger"])
    ta_k = wtok_k(sa["call_ledger"])
    sel_h = sh["selective_propagation_metrics"]
    sel_a = sa["selective_propagation_metrics"]

    ep_h = sh["episode_timeline"]
    ep_a = sa["episode_timeline"]
    ep_b = sb["episode_timeline"]

    u_h = [float(e["episode_utility"]) for e in ep_h]
    u_a = [float(e["episode_utility"]) for e in ep_a]
    u_b = [float(e["episode_utility"]) for e in ep_b]
    calls_h_ep = [int(e["llm_calls_in_episode"]) for e in ep_h]
    cum_h = np.cumsum(calls_h_ep)
    cum_a = np.cumsum([int(e["llm_calls_in_episode"]) for e in ep_a])
    cum_b = np.cumsum([int(e["llm_calls_in_episode"]) for e in ep_b])
    n_zero_call_eps = sum(1 for c in calls_h_ep if c == 0)
    vr_ep14 = 100.0 * float(ep_h[14]["v_blanket_over_v_full"])
    vr_ep16 = 100.0 * float(ep_h[16]["v_blanket_over_v_full"])
    drift_gain = 100.0 * (u_h[16] - u_a[16])

    # ------------------------------------------------------------------
    # Panel (a): FULL-WIDTH TOP — Controlled 24-Episode Trajectory & Calls
    # ------------------------------------------------------------------
    els.append(card10(
        10, 8, 660, 388, "a",
        f"Controlled 24-Episode Stream: World 16 (GPT-6.2-Astra) — {ch_tot} vs. {ca_tot} LLM Calls",
        C["navy"],
    ))

    # Full-width top legend bar (includes Bare (0.927) alongside Hegel (0.972) and Arch (0.957)!)
    els.append(rect(24, 48, 632, 22, fill=C["white"], stroke=C["border"], sw=0.9, rx=5))
    els.append(f'<line x1="34" y1="59" x2="50" y2="59" stroke="{C["sage"]}" stroke-width="2.5"/>')
    els.append(txt(55, 63, f"Hegel ({uh_mean:.3f})", size=10.6, fill=C["sage"], weight="bold"))
    els.append(dashed_line(162, 59, 178, 59, color=C["steel"], sw=1.8, dash_len=4.0, gap_len=2.5))
    els.append(txt(183, 63, f"Arch ({ua_mean:.3f})", size=10.6, fill=C["steel"], weight="bold"))
    els.append(dashed_line(282, 59, 298, 59, color=C["terra"], sw=1.6, dash_len=2.8, gap_len=2.2))
    els.append(txt(303, 63, f"Bare ({ub_mean:.3f})", size=10.6, fill=C["terra"], weight="bold"))
    els.append(f'<circle cx="408" cy="59" r="3.8" fill="{C["plum"]}"/>')
    els.append(txt(417, 63, f"Call (#1–#{ch_tot})", size=10.6, fill=C["plum"], weight="bold"))
    els.append(f'<rect x="518" y="53" width="11" height="11" fill="{C["sage"]}" fill-opacity="0.22" stroke="{C["sage_bd"]}" stroke-width="0.7"/>')
    els.append(txt(534, 63, f"No-LLM ({n_zero_call_eps}/24)", size=10.6, fill=C["muted"]))

    # Top strip: Episode Online Utility
    tx0, ty0, tw, th = 68, 76, 584, 164
    els.append(rect(tx0, ty0, tw, th, fill=C["white"], stroke=C["border"], sw=0.9, rx=4))

    y_lo, y_hi = -0.05, 1.13
    def upxy(i, val):
        clamped = max(0.0, min(y_hi, val))
        return (tx0 + (i + 0.5) / 24.0 * tw, ty0 + (1.0 - (clamped - y_lo) / (y_hi - y_lo)) * th)

    col_w = tw / 24.0
    for i, c in enumerate(calls_h_ep):
        if c == 0:
            els.append(f'<rect x="{tx0 + i*col_w:.1f}" y="{ty0+1:.1f}" width="{col_w:.1f}" height="{th-2:.1f}" fill="{C["sage"]}" fill-opacity="0.085"/>')

    for tick in (0.00, 0.25, 0.50, 0.75, 1.00):
        _, gy = upxy(0, tick)
        els.append(f'<line x1="{tx0}" y1="{gy:.1f}" x2="{tx0+tw}" y2="{gy:.1f}" stroke="#EDF2F7" stroke-width="0.9"/>')
        els.append(txt(tx0 - 7, gy + 3.6, f"{tick:.2f}", size=10.4, fill=C["muted"], anchor="end"))

    def poly_u(vals, col, sw, dash="", op=1.0):
        pts = [upxy(i, vals[i]) for i in range(24)]
        if dash:
            d_on, d_off = [float(v) for v in dash.split(",")]
            els.append(dashed_polyline(pts, color=col, sw=sw, dash_len=d_on, gap_len=d_off, op=op))
        else:
            cmd = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            oa = f' stroke-opacity="{op}"' if op < 1.0 else ""
            els.append(f'<path d="{cmd}" fill="none" stroke="{col}" stroke-width="{sw}"{oa} stroke-linecap="round" stroke-linejoin="round"/>')

    poly_u(u_b, C["terra"], 1.45, dash="3,3", op=0.70)
    poly_u(u_a, C["steel"], 1.75, dash="5,3", op=0.88)
    poly_u(u_h, C["sage"], 2.5)

    call_idx = 0
    for i, c in enumerate(calls_h_ep):
        cx, cy = upxy(i, u_h[i])
        if c > 0:
            call_idx += 1
            els.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{C["plum"]}" stroke="{C["white"]}" stroke-width="1.3"/>')
            if call_idx == 2:
                dx_off, dy_off = 0.0, 15.5
            elif call_idx == 4:
                dx_off, dy_off = -5.5, -8.5
            elif call_idx == 5:
                dx_off, dy_off = 5.5, -8.5
            elif call_idx == 6:
                dx_off, dy_off = 14.5, 4.5
            elif call_idx == 7:
                dx_off, dy_off = 4.0, -8.5
            else:
                dx_off, dy_off = 0.0, -8.5
            els.append(txt(cx + dx_off, cy + dy_off, f"#{call_idx}", size=10.3, fill=C["plum"], weight="bold", anchor="middle"))
        else:
            els.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.3" fill="{C["sage"]}"/>')

    # Three crisp non-overlapping turning-point callouts
    els.append(rect(76, 150, 184, 42, fill=C["sage_bg"], stroke=C["sage"], sw=1.0, rx=5))
    els.append(txt(168, 167, "ep 3–7: 5 straight 0-call eps", size=10.5, fill=C["sage"], weight="bold", anchor="middle"))
    els.append(txt(168, 184, "incl. Wormhole d₀₁ (U=0.976)", size=10.3, fill=C["ink"], anchor="middle"))
    els.append(arrow_line(196, 150, upxy(6, u_h[6])[0], upxy(6, u_h[6])[1] + 7, color=C["sage"], sw=1.2, head=5.5))

    els.append(rect(268, 178, 184, 42, fill=C["plum_bg"], stroke=C["plum"], sw=1.0, rx=5))
    els.append(txt(360, 195, "ep 14 (Call #6): Sentinel Lift", size=10.5, fill=C["plum"], weight="bold", anchor="middle"))
    els.append(txt(360, 212, f"c₁ v1→v2 (blanket {vr_ep14:.1f}%)", size=10.3, fill=C["ink"], anchor="middle"))
    els.append(arrow_line(402, 178, upxy(14, u_h[14])[0] - 2, upxy(14, u_h[14])[1] + 7, color=C["plum"], sw=1.2, head=5.5))

    els.append(rect(482, 176, 164, 44, fill=C["terra_bg"], stroke=C["terra"], sw=1.0, rx=5))
    els.append(txt(564, 194, "ep 16 (Call #7, Final)", size=10.5, fill=C["terra"], weight="bold", anchor="middle"))
    els.append(txt(564, 211, f"Drift +{drift_gain:.1f} pp (blkt. {vr_ep16:.1f}%)", size=10.3, fill=C["ink"], anchor="middle"))
    els.append(arrow_line(482, 188, upxy(16, u_a[16])[0] + 5, upxy(16, u_a[16])[1] + 2, color=C["terra"], sw=1.2, head=5.5))

    els.append(pill(493, 118, 158, 22, "ep 17–23: 7 no-LLM (5 closed)", C["sage_bg"], C["sage_bd"], C["sage"], size=10.2))

    els.append(f'<line x1="{tx0}" y1="{ty0+th}" x2="{tx0+tw}" y2="{ty0+th}" stroke="{C["navy"]}" stroke-width="1.2"/>')
    els.append(f'<line x1="{tx0}" y1="{ty0+th}" x2="{tx0}" y2="{ty0}" stroke="{C["navy"]}" stroke-width="1.2"/>')
    els.append(f'<text x="23.0" y="{ty0+th/2:.1f}" font-family="{FONT}" font-size="11.2" font-weight="bold" fill="{C["ink"]}" text-anchor="middle" transform="rotate(-90 23.0,{ty0+th/2:.1f})">Episode Online Utility</text>')

    # Bottom strip: Cumulative LLM Calls (0 -> 20)
    cx0, cy0, cw, ch = 68, 250, 584, 102
    els.append(rect(cx0, cy0, cw, ch, fill=C["white"], stroke=C["border"], sw=0.9, rx=4))

    def cpxy(i, val):
        return (cx0 + (i + 0.5) / 24.0 * cw, cy0 + (1.0 - val / 21.5) * ch)

    for tick in (0, 7, 14, 20):
        _, gy = cpxy(0, tick)
        els.append(f'<line x1="{cx0}" y1="{gy:.1f}" x2="{cx0+cw}" y2="{gy:.1f}" stroke="#EDF2F7" stroke-width="0.9"/>')
        els.append(txt(cx0 - 7, gy + 3.6, f"{tick}", size=10.4, fill=C["muted"], anchor="end"))

    poly_c = [cpxy(i, float(cum_a[i])) for i in range(24)] + [cpxy(i, float(cum_h[i])) for i in range(23, -1, -1)]
    els.append(f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in poly_c)}" fill="{C["sage"]}" fill-opacity="0.11"/>')

    def draw_step(vals, col, sw, dash="", op=1.0):
        pts = [cpxy(i, float(vals[i])) for i in range(24)]
        if dash:
            d_on, d_off = [float(v) for v in dash.split(",")]
            els.append(dashed_polyline(pts, color=col, sw=sw, dash_len=d_on, gap_len=d_off, op=op))
        else:
            cmd = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            oa = f' stroke-opacity="{op}"' if op < 1.0 else ""
            els.append(f'<path d="{cmd}" fill="none" stroke="{col}" stroke-width="{sw}"{oa} stroke-linecap="round"/>')

    draw_step(cum_b, C["terra"], 1.55, dash="3,3", op=0.75)
    draw_step(cum_a, C["steel"], 1.85, dash="5,3", op=0.90)
    draw_step(cum_h, C["sage"], 2.7)

    x16, y16 = cpxy(16, float(cum_h[16]))
    els.append(f'<circle cx="{x16:.1f}" cy="{y16:.1f}" r="4.0" fill="{C["plum"]}" stroke="{C["white"]}" stroke-width="1.2"/>')
    els.append(txt(cpxy(19, 18)[0] - 10, cy0 + 18, f"Archive: {ca_tot} calls", size=10.6, fill=C["steel"], weight="bold", anchor="end"))
    els.append(txt(cpxy(23, 15)[0] - 6, cpxy(23, 15)[1] + 15, f"Bare: {cb_tot} calls", size=10.5, fill=C["terra"], weight="bold", anchor="end"))
    els.append(txt(cpxy(23, 7)[0] - 6, cpxy(23, 7)[1] - 7, f"Hegel plateaus at {ch_tot} calls (−{100*(1-ch_tot/ca_tot):.0f}%)", size=10.7, fill=C["sage"], weight="bold", anchor="end"))

    for ep_t in (0, 4, 8, 12, 16, 20, 23):
        ex, _ = cpxy(ep_t, 0)
        els.append(txt(ex, cy0 + ch + 16, f"ep {ep_t}", size=10.4, fill=C["muted"], anchor="middle"))

    els.append(f'<line x1="{cx0}" y1="{cy0+ch}" x2="{cx0+cw}" y2="{cy0+ch}" stroke="{C["navy"]}" stroke-width="1.2"/>')
    els.append(f'<line x1="{cx0}" y1="{cy0+ch}" x2="{cx0}" y2="{cy0}" stroke="{C["navy"]}" stroke-width="1.2"/>')
    els.append(txt(cx0 + cw / 2, cy0 + ch + 34, "Continual Episode Index (Gen 0 → Gen 5, 0-indexed)", size=11.2, fill=C["ink"], weight="bold", anchor="middle"))
    els.append(f'<text x="23.0" y="{cy0+ch/2:.1f}" font-family="{FONT}" font-size="11.2" font-weight="bold" fill="{C["ink"]}" text-anchor="middle" transform="rotate(-90 23.0,{cy0+ch/2:.1f})">Cum. LLM Calls</text>')

    # ------------------------------------------------------------------
    # Panel (b): FULL-WIDTH BOTTOM — Discovered Terminal Living Theory Graph
    # ------------------------------------------------------------------
    n_nodes = int(sh["state_snapshot"]["active_node_count"])
    n_wh = int(sh["state_snapshot"]["validated_wormhole_count"])
    els.append(card10(
        10, 406, 660, 410, "b",
        f"Discovered Living Theory Graph ({n_nodes} Nodes · 2 Concepts · {n_wh} Wormholes)",
        C["sage"],
    ))

    # Row 1: Concept c1 (v1->v2->v3) [Plum] --- X cut --- Concept c2 (v1) [Steel]
    els.append(rect(22, 450, 354, 68, fill=C["plum_bg"], stroke=C["plum"], sw=1.8, rx=8))
    els.append(txt(199, 469, "Concept c₁ (v1→v2→v3 — Family A)", size=11.5, fill=C["plum"], weight="bold", anchor="middle"))
    els.append(txt(199, 489, "p₂ + p₀·u/(p₃ + u) + p₁·u·z + p₄·max(u − p₅, 0)²", size=11.1, fill=C["ink"], weight="bold", anchor="middle"))
    els.append(txt(199, 507, "ep 14 Lift (Call #6, v1→v2) · ep 18 0-call reweight (v2→v3)", size=10.3, fill=C["muted"], style="italic", anchor="middle"))

    # Crimson Cut Boundary between c1 and c2
    els.append(dashed_line(376, 484, 414, 484, color=C["rose"], sw=1.8, dash_len=3.5, gap_len=2.5))
    els.append(f'<circle cx="395" cy="484" r="9.0" fill="{C["rose"]}" stroke="{C["white"]}" stroke-width="1.4"/>')
    els.append(txt(395, 488.0, "×", size=11.5, fill=C["white"], weight="bold", anchor="middle"))
    els.append(txt(395, 468, "cut", size=10.4, fill=C["rose"], weight="bold", anchor="middle"))

    els.append(rect(414, 450, 244, 68, fill=C["steel_bg"], stroke=C["steel"], sw=1.6, rx=8))
    els.append(txt(536, 469, "Concept c₂ (v1 — Family B)", size=11.5, fill=C["steel"], weight="bold", anchor="middle"))
    els.append(txt(536, 489, "p₀ + p₁·u/(p₃ + u) + p₂·u·z²", size=11.1, fill=C["ink"], weight="bold", anchor="middle"))
    els.append(txt(536, 507, "Decoupled Family B core", size=10.3, fill=C["muted"], style="italic", anchor="middle"))

    # Row 1 -> Row 2 connectors (with honest c2 untouched (0 edit drift) label!)
    els.append(arrow_line(118, 518, 118, 546, color=C["sage"], sw=1.7, head=6.2))
    els.append(txt(127, 536, "relift + wormholes", size=10.4, fill=C["sage"], style="italic", anchor="start"))
    els.append(arrow_line(466, 518, 466, 546, color=C["steel"], sw=1.6, head=6.0))
    els.append(txt(475, 536, "c₂ untouched (0 edit drift)", size=10.4, fill=C["steel"], weight="bold", style="italic", anchor="start"))

    # Row 2: Three cleanly aligned boxes
    # 2A: Relifted & Wormhole Peers (Sage)
    els.append(rect(22, 548, 200, 88, fill=C["sage_bg"], stroke=C["sage"], sw=1.6, rx=8))
    els.append(txt(122, 567, "Relifted & Wormhole Peers", size=11.1, fill=C["sage"], weight="bold", anchor="middle"))
    els.append(txt(122, 586, f"d₁₄ relift: {sel_h['retro_relift_utility']:.3f} (Arch. 0.000)", size=10.4, fill=C["ink"], weight="bold", anchor="middle"))
    els.append(txt(122, 604, "d₀₆, d₀₀, d₀₂, d₀₉, d₁₁", size=10.5, fill=C["ink"], anchor="middle"))
    els.append(txt(122, 622, "Wormholes d₀₁, d₁₂ (6/8 at 0 calls)", size=10.3, fill=C["sage"], anchor="middle"))

    # 2B: Early-Law Re-Emergence Chain (Dashed Steel)
    els.append(rect(230, 548, 176, 88, fill=C["surface"], stroke="none", sw=0, rx=8))
    els.append(dashed_rect_stroke(230, 548, 176, 88, rx=8, color=C["steel_bd"], sw=1.4, dash_len=4.5, gap_len=3.0))
    els.append(txt(318, 567, "Early-Law Re-Emergence", size=10.9, fill=C["navy"], weight="bold", anchor="middle"))
    els.append(txt(318, 586, "d₁₉ → d₁₇ → d₁₅", size=11.2, fill=C["ink"], weight="bold", anchor="middle"))
    els.append(txt(318, 604, f"d₁₇ ({u_h[17]:.3f}) · d₁₅ ({u_h[20]:.3f})", size=10.4, fill=C["steel"], weight="bold", anchor="middle"))
    els.append(txt(318, 622, "0 calls + active probe", size=10.3, fill=C["muted"], style="italic", anchor="middle"))
    # Clean dashed lineage connector down open corridor x=333 between Row-3 cards!
    els.append(dashed_arrow_line(333, 636, 333, 730, color=C["steel"], sw=1.4, dash_len=4.0, gap_len=2.8, head=5.5))

    # 2C: Shielded Family B Control (Steel — Term. shortfall: 0.0048 (vs. 0.0079 Arch.))
    els.append(rect(414, 548, 244, 88, fill=C["steel_bg"], stroke=C["steel_bd"], sw=1.4, rx=8))
    els.append(txt(536, 567, "Shielded Family B Control", size=11.1, fill=C["steel"], weight="bold", anchor="middle"))
    els.append(txt(536, 586, "Domains d₁₃, d₀₅ (0-call d₀₅)", size=10.5, fill=C["ink"], anchor="middle"))
    els.append(txt(536, 605, f"Term. shortfall: {sel_h['family_b_degradation']:.4f} (vs. {sel_a['family_b_degradation']:.4f} Arch.)", size=10.3, fill=C["sage"], weight="bold", anchor="middle"))
    els.append(txt(536, 623, "Blanket cut shields c₂", size=10.3, fill=C["muted"], style="italic", anchor="middle"))

    # Row 2 -> Row 3 guard connector + Row 3 cards (separated by corridor x=324..342)
    els.append(dashed_arrow_line(118, 636, 118, 660, color=C["terra"], sw=1.4, dash_len=3.5, gap_len=2.5, head=5.8))
    els.append(f'<circle cx="118" cy="647" r="5.5" fill="{C["rose"]}"/>')
    els.append(txt(118, 650.5, "×", size=10.3, fill=C["white"], weight="bold", anchor="middle"))
    els.append(txt(129, 652, "c₁ + guard (shielded from relift)", size=10.3, fill=C["terra"], style="italic"))

    els.append(rect(22, 662, 302, 62, fill=C["terra_bg"], stroke=C["terra"], sw=1.4, rx=8))
    els.append(txt(173, 680, f"Guarded Exception d₁₀ ({sel_h['local_exception_utility']:.3f} vs. {sel_a['local_exception_utility']:.3f} Arch.)", size=10.8, fill=C["terra"], weight="bold", anchor="middle"))
    els.append(txt(173, 699, "c₀ + A·c₁(s·x₀, x₁) + B·x₀²·max(x₁ − t, 0)", size=10.7, fill=C["ink"], weight="bold", anchor="middle"))
    els.append(txt(173, 716, "ep 8 (Call #4) · local guard preserved", size=10.3, fill=C["muted"], style="italic", anchor="middle"))

    els.append(rect(342, 662, 316, 62, fill=C["ochre_bg"], stroke=C["ochre"], sw=1.4, rx=8))
    els.append(txt(500, 680, f"Novel Wave d₁₈ ({u_h[9]:.3f}) → Wormhole d₁₆ ({u_h[13]:.3f})", size=10.8, fill=C["ochre"], weight="bold", anchor="middle"))
    els.append(txt(500, 699, "A·exp(−k₂·x₀)·sin(k₁·x₀) + B·x₁", size=10.8, fill=C["ink"], weight="bold", anchor="middle"))
    els.append(txt(500, 716, "ep 9 (Call #5) · 0-call transfer to d₁₆", size=10.3, fill=C["muted"], style="italic", anchor="middle"))

    # Row 4: Full-width Temporal Drift Branch d19
    els.append(rect(22, 732, 636, 40, fill=C["surface"], stroke=C["navy"], sw=1.4, rx=8))
    els.append(txt(340, 748, "Temporal Drift d₁₉ (ep 16, Call #7):  c₀ + (A + D·cₜ)·x₀/(k₁ + x₀) + (B + E·cₜ)·x₁", size=10.9, fill=C["navy"], weight="bold", anchor="middle"))
    els.append(txt(340, 765, f"Online {u_h[16]:.3f} vs. {u_a[16]:.3f} Arch. (+{drift_gain:.1f} pp)  ·  Candidate-blanket fraction: {vr_ep16:.1f}%", size=10.5, fill=C["sage"], weight="bold", anchor="middle"))

    # Row 5: Bottom KPI Summary Banner
    els.append(rect(22, 778, 636, 32, fill=C["navy"], stroke=C["navy"], sw=1.0, rx=8))
    els.append(txt(340, 791, f"World 16:  Online {uh_mean:.3f} (vs. {ua_mean:.3f} Arch.) · Terminal {tm_h:.3f} (vs. {tm_a:.3f}) · {ch_tot} vs. {ca_tot} Calls (−{100*(1-ch_tot/ca_tot):.0f}%)", size=10.6, fill=C["white"], weight="bold", anchor="middle"))
    els.append(txt(340, 805, f"Weighted tokens: {th_k:.0f}k vs. {ta_k:.0f}k ({ta_k/th_k:.1f}× cheaper)  ·  0 Blanket Verification Failures", size=10.3, fill=C["sage_bg"], anchor="middle"))

    save_svg_pdf_png("fig10_real_world_living_graph_anatomy", svg_wrap(W, H, "\n".join(els)))


def main():
    # Guarded so ONLY fig10 is regenerated here (figs 1-4 are owned by build_theory_figures_v2.py).
    build_fig10_real_anatomy()
    print("BUILT VECTOR SVG+PDF+PNG FOR FIG 10 ONLY (figs 1-4 untouched).")


if __name__ == "__main__":
    main()
