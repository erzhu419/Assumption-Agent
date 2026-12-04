#!/usr/bin/env python3
"""Hand-crafted Vector SVG -> PDF Theoretical Principle Diagrams (Figures 1-4).

Draws all four major conceptual & mechanistic parts of the Hegel Machine directly
in native SVG vector XML (converted to lossless vector PDF via PyMuPDF `fitz`),
using a unified, restrained Nature / editorial color system:
  - Oxford Navy   #1E3A5F  (primary structural ink & headings)
  - Sage-Teal     #2B6E63  (Hegel Machine / Synthesis / Elevation; wash #EBF4F2)
  - Dusty Plum    #5A5296  (ConceptContract / Living Tree / Ancestor; wash #F1EFFA)
  - Steel-Blue    #4B7299  (Verified domain nodes / Verification ring; wash #EEF3F8)
  - Terracotta    #B86437  (Antithesis / Falsification / Split; wash #FBF3EC)
  - Muted Rose    #A8424D  (Revocation / Cut boundary / Collateral alert; wash #FDF1F2)
  - Alabaster     #F5F7FA  (panel cards; hairline border #DCE3EC)
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from xml.sax.saxutils import escape
import fitz

BASE = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u4-perf-t2400/Hegel Machine")
FIG_DIR = BASE / "paper" / "hegel_u4_arxiv" / "figures"
SVG_DIR = FIG_DIR / "svg_src"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SVG_DIR.mkdir(parents=True, exist_ok=True)

# Unified Editorial Color System
NAVY = "#1E3A5F"
INK = "#243447"
MUTED = "#5A6B7D"
LIGHT_TXT = "#7A8A9B"

SAGE = "#2B6E63"
SAGE_BG = "#EBF4F2"

PLUM = "#5A5296"
PLUM_BG = "#F1EFFA"

STEEL = "#4B7299"
STEEL_BG = "#EEF3F8"

TERRA = "#B86437"
TERRA_BG = "#FBF3EC"

ROSE = "#A8424D"
ROSE_BG = "#FDF1F2"

SURFACE = "#F6F8FB"
BORDER = "#D8E0EA"
WHITE = "#FFFFFF"

FONT = "DejaVu Sans, Helvetica, Arial, sans-serif"
SERIF = "DejaVu Serif, Georgia, serif"


_UNI_SUB = str.maketrans({
    "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄",
    "5": "₅", "6": "₆", "7": "₇", "8": "₈", "9": "₉",
    "+": "₊", "-": "₋", "a": "ₐ", "e": "ₑ", "h": "ₕ",
    "i": "ᵢ", "j": "ⱼ", "k": "ₖ", "l": "ₗ", "m": "ₘ",
    "n": "ₙ", "o": "ₒ", "p": "ₚ", "r": "ᵣ", "s": "ₛ",
    "t": "ₜ", "u": "ᵤ", "v": "ᵥ", "x": "ₓ",
})


def fmt_math(text: str, allow_tspan: bool = False) -> str:
    """Format `_{...}` / `^{...}` cleanly.
    - When `allow_tspan=True` (left-aligned text only), uses crisp SVG <tspan> shifts.
    - When `allow_tspan=False` (centered/right-aligned text), converts to pure Unicode
      subscripts/superscripts (or clean readable labels) so PyMuPDF `text-anchor=middle`
      never resets the horizontal cursor!"""
    if allow_tspan:
        out = []
        pos = 0
        for m in re.finditer(r"_\{([^}]+)\}|\^\{([^}]+)\}", text):
            if m.start() > pos:
                out.append(escape(text[pos:m.start()]))
            if m.group(1) is not None:
                sub = escape(m.group(1))
                out.append(f'<tspan dy="2.5" font-size="74%">{sub}</tspan><tspan dy="-2.5">&#8203;</tspan>')
            else:
                sup = escape(m.group(2))
                out.append(f'<tspan dy="-3.0" font-size="74%">{sup}</tspan><tspan dy="3.0">&#8203;</tspan>')
            pos = m.end()
        if pos < len(text):
            out.append(escape(text[pos:]))
        return "".join(out)

    # Pure single-span Unicode rendering (100% collision-free under text-anchor="middle"!)
    def _rep(m: re.Match[str]) -> str:
        if m.group(1) is not None:
            raw = m.group(1)
            # If every char has a crisp Unicode subscript, convert cleanly!
            if all(ch in _UNI_SUB or ord(ch) in _UNI_SUB for ch in raw):
                return raw.translate(_UNI_SUB)
            # Otherwise use clean compact readable label
            special = {
                "edit": "(edit)", "verify": "(verify)", "inspect": "(inspect)",
                "struct": "(struct)", "val": "(val)", "KL": "KL",
                "worm": "(worm)", "exc": "(exc)", "in": "(in)", "out": "(out)",
                "∂B": "(∂B)", "c": "(c)", "d": "(d)", "q": "(q)", "η": "(η)",
                "MDL": "(MDL)",
            }
            return special.get(raw, f"({raw})")
        sup = m.group(2)
        return "*" if sup in {"*", "∗"} else f"^{sup}"

    return escape(re.sub(r"_\{([^}]+)\}|\^\{([^}]+)\}", _rep, text))


def arrow_head(x: float, y: float, angle_rad: float, col: str, size: float = 7.0) -> str:
    """Explicit vector <polygon> arrowhead (100% viewer/PyMuPDF faithful)."""
    ang1 = angle_rad + math.pi * 0.82
    ang2 = angle_rad - math.pi * 0.82
    p1x, p1y = x + size * math.cos(ang1), y + size * math.sin(ang1)
    p2x, p2y = x + size * math.cos(ang2), y + size * math.sin(ang2)
    return f'  <polygon points="{x:.1f},{y:.1f} {p1x:.1f},{p1y:.1f} {p2x:.1f},{p2y:.1f}" fill="{col}"/>'


def arrow(x1: float, y1: float, x2: float, y2: float, col: str = NAVY,
          sw: float = 1.5, dashed: bool = False, both: bool = False, head: float = 6.8) -> str:
    ang = math.atan2(y2 - y1, x2 - x1)
    # Shorten line slightly so shaft doesn't poke past triangle tip
    sx1 = x1 + (head * 0.65 * math.cos(ang) if both else 0.0)
    sy1 = y1 + (head * 0.65 * math.sin(ang) if both else 0.0)
    sx2 = x2 - head * 0.65 * math.cos(ang)
    sy2 = y2 - head * 0.65 * math.sin(ang)
    da = ' stroke-dasharray="4.5,3"' if dashed else ""
    parts = [f'  <line x1="{sx1:.1f}" y1="{sy1:.1f}" x2="{sx2:.1f}" y2="{sy2:.1f}" stroke="{col}" stroke-width="{sw}"{da}/>']
    parts.append(arrow_head(x2, y2, ang, col, head))
    if both:
        parts.append(arrow_head(x1, y1, ang + math.pi, col, head))
    return "\n".join(parts) + "\n"


def curved_arrow(x1: float, y1: float, cx1: float, cy1: float, cx2: float, cy2: float,
                 x2: float, y2: float, col: str = NAVY, sw: float = 1.8,
                 dashed: bool = False, both: bool = False, head: float = 7.0) -> str:
    da = ' stroke-dasharray="4.5,3"' if dashed else ""
    parts = [f'  <path d="M {x1:.1f} {y1:.1f} C {cx1:.1f} {cy1:.1f}, {cx2:.1f} {cy2:.1f}, {x2:.1f} {y2:.1f}" fill="none" stroke="{col}" stroke-width="{sw}"{da}/>']
    ang_end = math.atan2(y2 - cy2, x2 - cx2)
    parts.append(arrow_head(x2, y2, ang_end, col, head))
    if both:
        ang_start = math.atan2(y1 - cy1, x1 - cx1)
        parts.append(arrow_head(x1, y1, ang_start, col, head))
    return "\n".join(parts) + "\n"


def svg_wrap(w: int, h: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">\n'
        f'  <rect x="0" y="0" width="{w}" height="{h}" fill="{WHITE}"/>\n'
        f"{body}\n"
        f"</svg>\n"
    )


def panel_card(x: float, y: float, w: float, h: float, letter: str, title: str,
               fill: str = SURFACE, stroke: str = BORDER, tsize: float = 12.2) -> str:
    return (
        f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" stroke="{stroke}" stroke-width="1.1"/>\n'
        f'  <rect x="{x+12}" y="{y+10}" width="21" height="21" rx="6" fill="{NAVY}"/>\n'
        f'  <text x="{x+22.5}" y="{y+24.5}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="bold" fill="{WHITE}">{escape(letter)}</text>\n'
        f'  <text x="{x+41}" y="{y+24.5}" font-family="{FONT}" font-size="{tsize}" font-weight="bold" fill="{NAVY}">{fmt_math(title, allow_tspan=True)}</text>\n'
    )


def box(x: float, y: float, w: float, h: float, title: str, sub: str = "",
        fill: str = WHITE, stroke: str = BORDER, title_col: str = INK, sub_col: str = MUTED,
        rx: float = 8, sw: float = 1.2, tsize: float = 10.2, ssize: float = 8.4,
        dashed: bool = False) -> str:
    dash = ' stroke-dasharray="5,3.5"' if dashed else ""
    parts = [f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{dash}/>']
    cx = x + w / 2.0
    if sub:
        lines = sub.split("\n")
        if len(lines) == 1:
            parts.append(f'  <text x="{cx}" y="{y + h*0.42}" text-anchor="middle" font-family="{FONT}" font-size="{tsize}" font-weight="bold" fill="{title_col}">{fmt_math(title)}</text>')
            parts.append(f'  <text x="{cx}" y="{y + h*0.76}" text-anchor="middle" font-family="{FONT}" font-size="{ssize}" fill="{sub_col}">{fmt_math(lines[0])}</text>')
        else:
            parts.append(f'  <text x="{cx}" y="{y + 17}" text-anchor="middle" font-family="{FONT}" font-size="{tsize}" font-weight="bold" fill="{title_col}">{fmt_math(title)}</text>')
            for idx, ln in enumerate(lines):
                parts.append(f'  <text x="{cx}" y="{y + 31.5 + idx*11.8}" text-anchor="middle" font-family="{FONT}" font-size="{ssize}" fill="{sub_col}">{fmt_math(ln)}</text>')
    else:
        parts.append(f'  <text x="{cx}" y="{y + h/2 + tsize*0.35}" text-anchor="middle" font-family="{FONT}" font-size="{tsize}" font-weight="bold" fill="{title_col}">{fmt_math(title)}</text>')
    return "\n".join(parts) + "\n"


def pill(x: float, y: float, num: str, fill: str = NAVY) -> str:
    return (
        f'  <circle cx="{x}" cy="{y}" r="8.5" fill="{fill}"/>\n'
        f'  <text x="{x}" y="{y+3.3}" text-anchor="middle" font-family="{FONT}" font-size="9.5" font-weight="bold" fill="{WHITE}">{escape(num)}</text>\n'
    )


def circ_node(cx: float, cy: float, r: float, label: str, fill: str = WHITE,
              stroke: str = STEEL, tcol: str = NAVY, sw: float = 1.5,
              fsize: float = 9.5, double_ring: bool = False) -> str:
    out = []
    if double_ring:
        out.append(f'  <circle cx="{cx}" cy="{cy}" r="{r+3.5}" fill="none" stroke="{stroke}" stroke-width="1.4" opacity="0.85"/>')
    out.append(f'  <circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
    if label:
        out.append(f'  <text x="{cx}" y="{cy + fsize*0.34}" text-anchor="middle" font-family="{SERIF}" font-size="{fsize}" font-weight="bold" fill="{tcol}">{fmt_math(label)}</text>')
    return "\n".join(out) + "\n"


def save_svg_pdf_png(name: str, svg_text: str) -> None:
    svg_path = SVG_DIR / f"{name}.svg"
    pdf_path = FIG_DIR / f"{name}.pdf"
    png_path = FIG_DIR / f"{name}.png"
    svg_path.write_text(svg_text, encoding="utf-8")
    doc = fitz.open(stream=svg_text.encode("utf-8"), filetype="svg")
    pdf_bytes = doc.convert_to_pdf()
    pdf_path.write_bytes(pdf_bytes)
    doc_pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    doc_pdf[0].get_pixmap(dpi=210).save(str(png_path))
    print(f"Saved {name}: svg={len(svg_text)}B, pdf={len(pdf_bytes)}B")


# ============================================================================
# FIGURE 1: Epistemic RSI Overview — Genesis, 3-Layer Tree-as-a-Hypothesis, Sawtooth Growth
# ============================================================================
def build_fig1():
    W, H = 1140, 625
    b = []

    # ---- Panel (a): Five-Pillar First-Principles Genesis ----
    b.append(panel_card(12, 10, 1116, 134, "a", "First-Principles Intellectual Genesis: From Robust Uncertainty Sets to Epistemic Recursive Self-Improvement"))
    pillars = [
        ("1", "Robust Uncertainty Sets", "Replace point mean μ with\nscoped set (f, g, τ); widen\nor split on violations", STEEL, STEEL_BG),
        ("2", "Assumption–Tractability", "Stricter prior → easier proof\n& 4-shot fit; law vs. delusion\n(red berries → seed rule)", TERRA, TERRA_BG),
        ("3", "RL Alternating Bootstrap", "Neither Q^{∗} nor π^{∗} is known;\nassume one to update other:\nTheory H_{t} ⇄ Policy π_{t}", PLUM, PLUM_BG),
        ("4", "Structural Isomorphism", "Beyond lexical similarity:\nLe Chatelier ⇄ Lenz (Re(λ)<0)\n→ typed Wormhole maps", NAVY, STEEL_BG),
        ("5", "Hegel's Principle (RSI)", "History of assumptions IS\nthe assumption itself →\nLiving tree with Aufhebung", SAGE, SAGE_BG),
    ]
    pw, ph, gap, x0, y0 = 198, 78, 22, 28, 48
    for i, (num, title, desc, col, bg) in enumerate(pillars):
        px = x0 + i * (pw + gap)
        b.append(f'  <rect x="{px}" y="{y0}" width="{pw}" height="{ph}" rx="9" fill="{WHITE}" stroke="{col}" stroke-width="1.3"/>')
        b.append(f'  <rect x="{px}" y="{y0}" width="{pw}" height="24" rx="8" fill="{bg}" stroke="none"/>')
        b.append(f'  <line x1="{px}" y1="{y0+24}" x2="{px+pw}" y2="{y0+24}" stroke="{col}" stroke-width="0.7" opacity="0.45"/>')
        b.append(pill(px + 15, y0 + 12, num, col))
        b.append(f'  <text x="{px+30}" y="{y0+15.5}" font-family="{FONT}" font-size="9.7" font-weight="bold" fill="{col}">{fmt_math(title)}</text>')
        for li, ln in enumerate(desc.split("\n")):
            b.append(f'  <text x="{px+pw/2}" y="{y0+39 + li*12.5}" text-anchor="middle" font-family="{FONT}" font-size="8.6" fill="{INK}">{fmt_math(ln)}</text>')
        if i < 4:
            b.append(arrow(px + pw + 3, y0 + ph / 2, px + pw + gap - 2, y0 + ph / 2, MUTED, 1.7, head=6.5))

    # ---- Panel (b): Tree-of-Hypotheses vs Three-Layer Tree-as-a-Hypothesis ----
    b.append(panel_card(12, 158, 704, 455, "b", "Tree-of-Hypotheses vs. Hegel Machine's Three-Layer Living Theory Graph  H_{t} = (V_{t}, E_{t}, W_{t}, G_{t})"))

    # Left sub-card: Conventional Tree-of-Hypotheses
    sx, sy, sw, sh = 26, 202, 196, 395
    b.append(f'  <rect x="{sx}" y="{sy}" width="{sw}" height="{sh}" rx="9" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.1"/>')
    b.append(f'  <text x="{sx+sw/2}" y="{sy+22}" text-anchor="middle" font-family="{FONT}" font-size="10.2" font-weight="bold" fill="{MUTED}">Conventional Search</text>')
    b.append(f'  <text x="{sx+sw/2}" y="{sy+36}" text-anchor="middle" font-family="{FONT}" font-size="9.0" fill="{LIGHT_TXT}">Tree OF Hypotheses</text>')
    t_edges = [(124, 270, 82, 326), (124, 270, 166, 326),
               (82, 326, 56, 386), (82, 326, 106, 386),
               (166, 326, 146, 386), (166, 326, 192, 386)]
    for x1, y1, x2, y2 in t_edges:
        b.append(f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#CBD5E1" stroke-width="1.4"/>')
    b.append(circ_node(124, 270, 16, "H_{0}", SURFACE, "#94A3B8", MUTED, 1.3, 9.5))
    b.append(circ_node(82, 326, 15, "H_{1}", SURFACE, "#94A3B8", MUTED, 1.3, 9.0))
    b.append(circ_node(166, 326, 15, "H_{2}", SURFACE, "#94A3B8", MUTED, 1.3, 9.0))
    b.append(circ_node(56, 386, 14, "H_{3}", SURFACE, "#CBD5E1", LIGHT_TXT, 1.1, 8.5))
    b.append(circ_node(106, 386, 15, "H_{4}*", STEEL_BG, STEEL, NAVY, 2.0, 9.0, double_ring=True))
    b.append(circ_node(146, 386, 14, "H_{5}", SURFACE, "#CBD5E1", LIGHT_TXT, 1.1, 8.5))
    b.append(circ_node(192, 386, 14, "H_{6}", SURFACE, "#CBD5E1", LIGHT_TXT, 1.1, 8.5))
    b.append(f'  <text x="106" y="421" text-anchor="middle" font-family="{FONT}" font-size="8.6" font-weight="bold" fill="{STEEL}">Single Winner</text>')
    notes_l = [
        "• Each node = isolated candidate",
        "• Tree = search log only",
        "• Prior laws discarded on shift",
        "• No ancestor-to-peer relifting",
        "• Flat memory cannot propagate",
    ]
    b.append(f'  <rect x="{sx+10}" y="{sy+238}" width="{sw-20}" height="142" rx="7" fill="{SURFACE}" stroke="none"/>')
    b.append(f'  <text x="{sx+20}" y="{sy+256}" font-family="{FONT}" font-size="9.0" font-weight="bold" fill="{NAVY}">Structural Limitation</text>')
    for idx, nt in enumerate(notes_l):
        b.append(f'  <text x="{sx+16}" y="{sy+275 + idx*20}" font-family="{FONT}" font-size="8.2" fill="{MUTED}">{escape(nt)}</text>')

    # Bold transition arrow
    b.append(arrow(226, 398, 252, 398, SAGE, 2.3, head=8.0))

    # Right sub-card: Hegel Machine Three-Layer Living Graph
    rx0, ry0, rw0 = 256, 202, 446
    # Layer 1: Semantic Hypothesis Forest + Typed Wormholes
    b.append(f'  <rect x="{rx0}" y="{ry0}" width="{rw0}" height="128" rx="9" fill="{WHITE}" stroke="{PLUM}" stroke-width="1.2"/>')
    b.append(f'  <rect x="{rx0}" y="{ry0}" width="{rw0}" height="23" rx="8" fill="{PLUM_BG}"/>')
    b.append(f'  <text x="{rx0+12}" y="{ry0+15.5}" font-family="{FONT}" font-size="9.6" font-weight="bold" fill="{PLUM}">Layer 1 · Epistemic Theory Tree &amp; Typed Cross-Domain Wormholes (What is assumed?)</text>')
    b.append(f'  <line x1="336" y1="252" x2="296" y2="294" stroke="{PLUM}" stroke-width="1.4"/>')
    b.append(f'  <line x1="336" y1="252" x2="376" y2="294" stroke="{PLUM}" stroke-width="1.4"/>')
    b.append(f'  <line x1="604" y1="252" x2="564" y2="294" stroke="{STEEL}" stroke-width="1.4"/>')
    b.append(f'  <line x1="604" y1="252" x2="644" y2="294" stroke="{STEEL}" stroke-width="1.4"/>')
    # Smooth bidirectional curved wormhole arc + non-overlapping label!
    b.append(curved_arrow(393, 289, 434, 250, 506, 250, 547, 289, SAGE, 2.2, both=True, head=6.5))
    b.append(f'  <rect x="422" y="236" width="96" height="19" rx="5" fill="{SAGE_BG}" stroke="{SAGE}" stroke-width="0.9"/>')
    b.append(f'  <text x="470" y="248.5" text-anchor="middle" font-family="{FONT}" font-size="8.2" font-weight="bold" fill="{SAGE}">Typed Wormhole</text>')
    b.append(f'  <text x="470" y="295" text-anchor="middle" font-family="{FONT}" font-size="7.6" fill="{MUTED}">role perm + gauge + Lipschitz</text>')
    b.append(circ_node(336, 252, 16, "C_{0}", PLUM_BG, PLUM, PLUM, 1.6, 9.5))
    b.append(circ_node(296, 294, 15, "D_{1}", STEEL_BG, STEEL, NAVY, 1.3, 8.8))
    b.append(circ_node(376, 294, 15, "D_{2}", SAGE_BG, SAGE, SAGE, 1.6, 8.8))
    b.append(circ_node(604, 252, 16, "C*", STEEL_BG, STEEL, NAVY, 1.5, 9.5))
    b.append(circ_node(564, 294, 15, "J_{1}", SAGE_BG, SAGE, SAGE, 1.6, 8.8))
    b.append(circ_node(644, 294, 15, "J_{2}", SURFACE, "#94A3B8", MUTED, 1.2, 8.8))
    b.append(f'  <text x="336" y="322" text-anchor="middle" font-family="{FONT}" font-size="7.9" fill="{MUTED}">Domain Family A (Vertical Scope)</text>')
    b.append(f'  <text x="604" y="322" text-anchor="middle" font-family="{FONT}" font-size="7.9" fill="{MUTED}">Isomorphic Domain Family</text>')

    # Layer 2: Causal Parameter & Dependency Closure
    ly2 = ry0 + 139
    b.append(f'  <rect x="{rx0}" y="{ly2}" width="{rw0}" height="118" rx="9" fill="{WHITE}" stroke="{STEEL}" stroke-width="1.2"/>')
    b.append(f'  <rect x="{rx0}" y="{ly2}" width="{rw0}" height="23" rx="8" fill="{STEEL_BG}"/>')
    b.append(f'  <text x="{rx0+12}" y="{ly2+15.5}" font-family="{FONT}" font-size="9.6" font-weight="bold" fill="{STEEL}">Layer 2 · Shared Parameter &amp; Obligation Dependency Graph (What depends on what?)</text>')
    b.append(box(rx0 + 144, ly2 + 31, 158, 28, "Shared Concept W (v1→v2)", "", PLUM_BG, PLUM, PLUM, rx=7, tsize=9.1))
    for idx, (dx, w_b, lbl, col, bg) in enumerate([
        (rx0 + 18, 122, "Task D_{1} (g_{1})", STEEL, STEEL_BG),
        (rx0 + 162, 122, "Task D_{2} (g_{2})", STEEL, STEEL_BG),
        (rx0 + 306, 126, "Wormhole J_{1} (T_{in},T_{out})", SAGE, SAGE_BG),
    ]):
        b.append(arrow(rx0 + 223, ly2 + 59, dx + w_b / 2, ly2 + 79, col, 1.5, head=6.0))
        b.append(box(dx, ly2 + 80, w_b, 26, lbl, "", bg, col, col, rx=6, tsize=8.4))

    # Layer 3: Executable Symbolic Mechanism DAG
    ly3 = ly2 + 129
    b.append(f'  <rect x="{rx0}" y="{ly3}" width="{rw0}" height="127" rx="9" fill="{WHITE}" stroke="{SAGE}" stroke-width="1.2"/>')
    b.append(f'  <rect x="{rx0}" y="{ly3}" width="{rw0}" height="23" rx="8" fill="{SAGE_BG}"/>')
    b.append(f'  <text x="{rx0+12}" y="{ly3+15.5}" font-family="{FONT}" font-size="9.6" font-weight="bold" fill="{SAGE}">Layer 3 · Executable Symbolic Mechanism &amp; Sandbox Verification DAG (How does it run?)</text>')
    b.append(box(rx0 + 14, ly3 + 48, 62, 34, "Input x", "roles", SURFACE, BORDER, INK, MUTED, rx=6, tsize=8.9, ssize=7.6))
    b.append(box(rx0 + 98, ly3 + 48, 76, 34, "Gauge T_{in}", "scale/perm", STEEL_BG, STEEL, NAVY, MUTED, rx=6, tsize=8.9, ssize=7.6))
    b.append(box(rx0 + 198, ly3 + 31, 106, 30, "Concept C_{k}(u)", "frozen shape", PLUM_BG, PLUM, PLUM, rx=6, tsize=8.7, ssize=7.5))
    b.append(box(rx0 + 198, ly3 + 69, 106, 30, "Guard g(x, ctx_t)", "validity scope", TERRA_BG, TERRA, TERRA, rx=6, tsize=8.5, ssize=7.5))
    b.append(box(rx0 + 328, ly3 + 48, 104, 34, "Prediction ŷ", "bwrap + Cert", SAGE_BG, SAGE, SAGE, rx=6, tsize=8.9, ssize=7.6))
    b.append(arrow(rx0 + 76, ly3 + 65, rx0 + 97, ly3 + 65, NAVY, 1.5, head=5.8))
    b.append(arrow(rx0 + 174, ly3 + 58, rx0 + 197, ly3 + 46, PLUM, 1.5, head=5.8))
    b.append(arrow(rx0 + 174, ly3 + 72, rx0 + 197, ly3 + 84, TERRA, 1.5, head=5.8))
    b.append(arrow(rx0 + 304, ly3 + 46, rx0 + 327, ly3 + 60, SAGE, 1.5, head=5.8))
    b.append(arrow(rx0 + 304, ly3 + 84, rx0 + 327, ly3 + 70, SAGE, 1.5, head=5.8))
    b.append(f'  <text x="{rx0+223}" y="{ly3+117}" text-anchor="middle" font-family="{FONT}" font-size="8.3" font-style="italic" fill="{MUTED}">Entire 3-layer graph evolves atomically under ConservativeExtensionCert + SHA-256 verification</text>')

    # ---- Panel (c): Ideal Epistemic RSI Sawtooth Trajectory ----
    b.append(panel_card(730, 158, 398, 455, "c", "Epistemic RSI Trajectory: Unification & Compression", tsize=11.8))
    b.append(f'  <text x="746" y="205" font-family="{FONT}" font-size="8.9" fill="{MUTED}">Growth is measured not by node count, but by rising</text>')
    b.append(f'  <text x="746" y="218" font-family="{FONT}" font-size="8.9" fill="{MUTED}">explained scope with periodic abstraction compression.</text>')

    px0, py0, pw0, ph0 = 772, 238, 332, 234
    b.append(f'  <rect x="{px0}" y="{py0}" width="{pw0}" height="{ph0}" rx="4" fill="{WHITE}" stroke="{BORDER}" stroke-width="0.9"/>')
    for frac in (0.2, 0.4, 0.6, 0.8):
        gy = py0 + ph0 * frac
        b.append(f'  <line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw0}" y2="{gy:.1f}" stroke="#EBF0F5" stroke-width="0.9"/>')
    b.append(arrow(px0, py0 + ph0, px0 + pw0 + 4, py0 + ph0, NAVY, 1.3, head=5.5))
    b.append(arrow(px0, py0 + ph0, px0, py0 - 4, NAVY, 1.3, head=5.5))

    def pt(u: float, v: float) -> tuple[float, float]:
        return px0 + 10 + u * (pw0 - 20), py0 + ph0 - 10 - v * (ph0 - 24)

    scope_pts = [(0.0, 0.10), (0.14, 0.24), (0.28, 0.38), (0.42, 0.56), (0.56, 0.68), (0.72, 0.85), (0.86, 0.91), (1.0, 0.96)]
    b.append(f'  <path d="M ' + " L ".join(f"{pt(u,v)[0]:.1f},{pt(u,v)[1]:.1f}" for u, v in scope_pts) + f'" fill="none" stroke="{SAGE}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>')

    comp_pts = [(0.0, 0.12), (0.14, 0.23), (0.28, 0.37), (0.40, 0.54), (0.48, 0.32), (0.60, 0.45), (0.70, 0.59), (0.78, 0.39), (0.90, 0.48), (1.0, 0.54)]
    b.append(f'  <path d="M ' + " L ".join(f"{pt(u,v)[0]:.1f},{pt(u,v)[1]:.1f}" for u, v in comp_pts) + f'" fill="none" stroke="{STEEL}" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/>')

    cost_pts = [(0.0, 0.78), (0.12, 0.66), (0.20, 0.46), (0.28, 0.60), (0.38, 0.36), (0.46, 0.48), (0.54, 0.25), (0.63, 0.34), (0.72, 0.16), (0.86, 0.11), (1.0, 0.06)]
    b.append(f'  <path d="M ' + " L ".join(f"{pt(u,v)[0]:.1f},{pt(u,v)[1]:.1f}" for u, v in cost_pts) + f'" fill="none" stroke="{TERRA}" stroke-width="2.1" stroke-dasharray="5,3" stroke-linecap="round"/>')

    ux1, uy1 = pt(0.48, 0.32)
    b.append(f'  <circle cx="{ux1:.1f}" cy="{uy1:.1f}" r="4.5" fill="{PLUM}" stroke="{WHITE}" stroke-width="1.2"/>')
    b.append(f'  <line x1="{ux1:.1f}" y1="{uy1+5:.1f}" x2="{ux1:.1f}" y2="{uy1+34:.1f}" stroke="{PLUM}" stroke-width="1.1"/>')
    b.append(f'  <rect x="{ux1-48:.1f}" y="{uy1+34:.1f}" width="96" height="24" rx="5" fill="{PLUM_BG}" stroke="{PLUM}" stroke-width="0.8"/>')
    b.append(f'  <text x="{ux1:.1f}" y="{uy1+45:.1f}" text-anchor="middle" font-family="{FONT}" font-size="7.8" font-weight="bold" fill="{PLUM}">Theory Unification</text>')
    b.append(f'  <text x="{ux1:.1f}" y="{uy1+54.5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="7.3" fill="{MUTED}">ConceptLift (v1→v2)</text>')

    ux2, uy2 = pt(0.78, 0.39)
    b.append(f'  <circle cx="{ux2:.1f}" cy="{uy2:.1f}" r="4.5" fill="{PLUM}" stroke="{WHITE}" stroke-width="1.2"/>')
    b.append(f'  <line x1="{ux2:.1f}" y1="{uy2-5:.1f}" x2="{ux2:.1f}" y2="{uy2-32:.1f}" stroke="{PLUM}" stroke-width="1.1"/>')
    b.append(f'  <rect x="{ux2-48:.1f}" y="{uy2-54:.1f}" width="96" height="22" rx="5" fill="{PLUM_BG}" stroke="{PLUM}" stroke-width="0.8"/>')
    b.append(f'  <text x="{ux2:.1f}" y="{uy2-40:.1f}" text-anchor="middle" font-family="{FONT}" font-size="7.8" font-weight="bold" fill="{PLUM}">Collapse / Compress</text>')

    b.append(f'  <text x="{px0+pw0/2}" y="{py0+ph0+18}" text-anchor="middle" font-family="{FONT}" font-size="8.9" font-weight="bold" fill="{NAVY}">Continual Evidence &amp; Recursive Evolution (t →)</text>')
    b.append(f'  <text x="{px0-16}" y="{py0+ph0/2}" text-anchor="middle" font-family="{FONT}" font-size="8.6" fill="{MUTED}" transform="rotate(-90 {px0-16} {py0+ph0/2})">Normalized Epistemic Metric</text>')

    b.append(f'  <rect x="746" y="498" width="366" height="100" rx="8" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.0"/>')
    for idx, (col, dsh, nm, desc) in enumerate([
        (SAGE, False, "Explained Scope ↑", "Monotonic coverage across regimes & domains"),
        (STEEL, False, "Theory Complexity (Sawtooth)", "Grows on splits; drops sharply upon unification"),
        (TERRA, True, "Amortized LLM Cost ↓", "Decays as 51.9–54.2% episodes close at 0 calls"),
    ]):
        ly = 518 + idx * 29
        da = ' stroke-dasharray="5,3"' if dsh else ""
        b.append(f'  <line x1="760" y1="{ly}" x2="788" y2="{ly}" stroke="{col}" stroke-width="2.5"{da}/>')
        b.append(f'  <text x="796" y="{ly+3.5}" font-family="{FONT}" font-size="8.9" font-weight="bold" fill="{col}">{escape(nm)}</text>')
        b.append(f'  <text x="796" y="{ly+15.5}" font-family="{FONT}" font-size="7.9" fill="{MUTED}">{escape(desc)}</text>')

    save_svg_pdf_png("fig1_epistemic_rsi_overview", svg_wrap(W, H, "\n".join(b)))


# ============================================================================
# FIGURE 2: Part II — Branch vs. Reweight Phase Diagram, Free Energy vs. Max-Entropy, Residual -> ConceptLift
# ============================================================================
def build_fig2():
    W, H = 1140, 560
    b = []

    # ---- Panel (a): 2D Branch-vs-Reweight Revision Phase Diagram ----
    b.append(panel_card(12, 10, 412, 540, "a", "Revision Phase Diagram: Branch vs. Reweight", tsize=11.8))
    b.append(f'  <text x="28" y="54" font-family="{FONT}" font-size="8.7" fill="{MUTED}">Falsification does not blindly spawn branches: residual scope &amp;</text>')
    b.append(f'  <text x="28" y="67" font-family="{FONT}" font-size="8.7" fill="{MUTED}">parameter explainability separate quantitative vs. structural edits.</text>')

    qx, qy, qw, qh = 66, 86, 336, 316
    hw, hh = qw / 2, qh / 2
    quads = [
        (qx, qy, PLUM_BG, PLUM, "ConceptLift / Generalize", "New mechanism / operator", "Expand representation space", "Elevate shared ancestor"),
        (qx + hw, qy, STEEL_BG, STEEL, "AncestorReweight", "Quantitative shift (W → W′)", "Update shared parameters", "No new branches added"),
        (qx, qy + hh, TERRA_BG, TERRA, "LocalSplit / Specialize", "Localized structural exception", "Carve guarded child branch", "Preserve shared ancestor"),
        (qx + hw, qy + hh, SAGE_BG, SAGE, "LocalRefit", "Local parameter drift", "Refit domain coefficients", "No new branches added"),
    ]
    for x, y, bg, col, ttl, s1, s2, s3 in quads:
        b.append(f'  <rect x="{x+2}" y="{y+2}" width="{hw-4}" height="{hh-4}" rx="7" fill="{bg}" stroke="{col}" stroke-width="1.1"/>')
        cx = x + hw / 2
        b.append(f'  <text x="{cx}" y="{y+25}" text-anchor="middle" font-family="{FONT}" font-size="10.2" font-weight="bold" fill="{col}">{escape(ttl)}</text>')
        b.append(f'  <text x="{cx}" y="{y+42}" text-anchor="middle" font-family="{FONT}" font-size="8.4" font-weight="bold" fill="{INK}">{escape(s1)}</text>')
        b.append(f'  <text x="{cx}" y="{y+129}" text-anchor="middle" font-family="{FONT}" font-size="8.1" fill="{MUTED}">{escape(s2)}</text>')
        b.append(f'  <text x="{cx}" y="{y+142}" text-anchor="middle" font-family="{FONT}" font-size="8.1" fill="{MUTED}">{escape(s3)}</text>')

    # Micro-icons inside quadrants
    cx_tl, cy_tl = qx + hw / 2, qy + 84
    b.append(f'  <line x1="{cx_tl}" y1="{cy_tl-16}" x2="{cx_tl-26}" y2="{cy_tl+16}" stroke="{PLUM}" stroke-width="1.4"/>')
    b.append(f'  <line x1="{cx_tl}" y1="{cy_tl-16}" x2="{cx_tl+26}" y2="{cy_tl+16}" stroke="{PLUM}" stroke-width="1.4"/>')
    b.append(circ_node(cx_tl, cy_tl - 18, 12, "C*", WHITE, PLUM, PLUM, 1.7, 8.5, double_ring=True))
    b.append(circ_node(cx_tl - 26, cy_tl + 16, 9, "A", WHITE, PLUM, INK, 1.1, 7.5))
    b.append(circ_node(cx_tl + 26, cy_tl + 16, 9, "B", WHITE, PLUM, INK, 1.1, 7.5))

    cx_tr, cy_tr = qx + hw * 1.5, qy + 84
    for dx in (-30, 0, 30):
        b.append(f'  <line x1="{cx_tr}" y1="{cy_tr-8}" x2="{cx_tr+dx}" y2="{cy_tr+16}" stroke="{STEEL}" stroke-width="1.3"/>')
        b.append(circ_node(cx_tr + dx, cy_tr + 16, 8, "", WHITE, STEEL, INK, 1.1, 7.0))
    b.append(box(cx_tr - 29, cy_tr - 28, 58, 20, "W → W′", "", WHITE, STEEL, STEEL, rx=5, tsize=8.4))

    cx_bl, cy_bl = qx + hw / 2, qy + hh + 84
    b.append(f'  <line x1="{cx_bl}" y1="{cy_bl-15}" x2="{cx_bl-28}" y2="{cy_bl+16}" stroke="{STEEL}" stroke-width="1.3"/>')
    b.append(f'  <line x1="{cx_bl}" y1="{cy_bl-15}" x2="{cx_bl+28}" y2="{cy_bl+16}" stroke="{TERRA}" stroke-width="1.7" stroke-dasharray="3,2"/>')
    b.append(circ_node(cx_bl, cy_bl - 18, 10, "g", WHITE, NAVY, NAVY, 1.3, 8.2))
    b.append(circ_node(cx_bl - 28, cy_bl + 16, 10, "old", WHITE, STEEL, STEEL, 1.2, 7.2))
    b.append(circ_node(cx_bl + 28, cy_bl + 16, 11, "new", WHITE, TERRA, TERRA, 1.7, 7.2))

    cx_br, cy_br = qx + hw * 1.5, qy + hh + 84
    b.append(box(cx_br - 36, cy_br - 12, 72, 26, "θ_{d} → θ′_{d}", "", WHITE, SAGE, SAGE, rx=6, tsize=8.6))
    b.append(curved_arrow(cx_br - 20, cy_br - 16, cx_br - 10, cy_br - 29, cx_br + 10, cy_br - 29, cx_br + 20, cy_br - 16, SAGE, 1.5, head=5.5))

    # Crisp arrowed axes
    b.append(arrow(qx - 2, qy + qh + 6, qx + qw + 10, qy + qh + 6, NAVY, 1.6, head=6.5))
    b.append(arrow(qx - 2, qy + qh + 6, qx - 2, qy - 10, NAVY, 1.6, head=6.5))
    b.append(f'  <text x="{qx+14}" y="{qy+qh+21}" font-family="{FONT}" font-size="8.5" fill="{MUTED}">Low</text>')
    b.append(f'  <text x="{qx+qw-14}" y="{qy+qh+21}" text-anchor="end" font-family="{FONT}" font-size="8.5" fill="{MUTED}">High</text>')
    b.append(f'  <text x="{qx+qw/2}" y="{qy+qh+34}" text-anchor="middle" font-family="{FONT}" font-size="9.2" font-weight="bold" fill="{NAVY}">Residual Explainability by Existing Parameters</text>')
    b.append(f'  <text x="{qx-12}" y="{qy+qh-6}" text-anchor="end" font-family="{FONT}" font-size="8.5" fill="{MUTED}">Narrow</text>')
    b.append(f'  <text x="{qx-12}" y="{qy+12}" text-anchor="end" font-family="{FONT}" font-size="8.5" fill="{MUTED}">Broad</text>')
    b.append(f'  <text x="27" y="{qy+qh/2}" text-anchor="middle" font-family="{FONT}" font-size="9.2" font-weight="bold" fill="{NAVY}" transform="rotate(-90 27 {qy+qh/2})">Residual Scope Across Domains</text>')

    # External Diagnostic Pre-Gate Pill
    b.append(f'  <rect x="28" y="454" width="380" height="82" rx="9" fill="{WHITE}" stroke="{NAVY}" stroke-width="1.1" stroke-dasharray="4,2.5"/>')
    b.append(f'  <text x="218" y="472" text-anchor="middle" font-family="{FONT}" font-size="9.2" font-weight="bold" fill="{NAVY}">External Diagnostic Pre-Gate (Outside 2D Phase Plane)</text>')
    for idx, (g1, g2, col, bg) in enumerate([
        ("Noise / Unidentifiable", "NoChange (Max-Ent)", MUTED, SURFACE),
        ("Temporal Shift (ctx_t)", "Time-Window Guard", STEEL, STEEL_BG),
        ("Underdetermined (z=0)", "AcquireObservation", SAGE, SAGE_BG),
    ]):
        b.append(box(36 + idx * 123, 480, 117, 46, g1, g2, bg, col, col, MUTED, rx=6, tsize=7.9, ssize=7.9))

    # ---- Panel (b): Next-Layer Expansion Criterion ----
    b.append(panel_card(436, 10, 344, 540, "b", "Node Expansion: Free Energy vs. Max Entropy", tsize=11.5))

    b.append(f'  <rect x="450" y="48" width="316" height="74" rx="8" fill="{WHITE}" stroke="{PLUM}" stroke-width="1.2"/>')
    b.append(f'  <text x="608" y="66" text-anchor="middle" font-family="{FONT}" font-size="9.1" font-weight="bold" fill="{PLUM}">Variational Free-Energy &amp; Corroboration-MDL Principle</text>')
    b.append(f'  <text x="608" y="87" text-anchor="middle" font-family="{SERIF}" font-size="10.6" font-weight="bold" fill="{NAVY}">F(q) = E_q[η U(v) + L(v)] + D_KL(q ‖ p₀)</text>')
    b.append(f'  <text x="608" y="108" text-anchor="middle" font-family="{FONT}" font-size="8.1" fill="{MUTED}">Stage U4 Score:  S(a) = Δℓ_val(a) − λ ΔL(H′) − μ C_edit(a)</text>')

    # Sub-block 1: Max-Entropy Minimal Commitment
    b.append(f'  <rect x="450" y="134" width="316" height="126" rx="9" fill="{WHITE}" stroke="{STEEL}" stroke-width="1.1"/>')
    b.append(pill(467, 151, "1", STEEL))
    b.append(f'  <text x="481" y="154.5" font-family="{FONT}" font-size="9.3" font-weight="bold" fill="{STEEL}">Max-Entropy Minimal Commitment (Don\'t Over-Split)</text>')
    b.append(f'  <rect x="462" y="166" width="112" height="78" rx="5" fill="{SURFACE}" stroke="{BORDER}" stroke-width="0.8"/>')
    b.append(f'  <line x1="472" y1="226" x2="564" y2="226" stroke="{MUTED}" stroke-width="1.0"/>')
    b.append(f'  <path d="M 474 224 C 492 192, 544 192, 562 224" fill="{STEEL_BG}" stroke="{STEEL}" stroke-width="1.8"/>')
    b.append(f'  <path d="M 498 224 C 504 176, 510 176, 516 224" fill="none" stroke="{ROSE}" stroke-width="1.3" stroke-dasharray="3,2"/>')
    b.append(f'  <text x="518" y="178" text-anchor="middle" font-family="{FONT}" font-size="7.3" fill="{ROSE}">Spurious split</text>')
    b.append(f'  <text x="518" y="238" text-anchor="middle" font-family="{FONT}" font-size="7.4" font-weight="bold" fill="{STEEL}">Max-Entropy Guard</text>')
    for idx, ln in enumerate([
        "• Residual ≤ τ or Schur rank-deficient",
        "• Do not invent unsupported structure",
        "• Choose max-entropy broad guard",
        "  / calibrated NoChange abstention",
        "• Blocks few-shot delusion (Z04, Z06)",
    ]):
        b.append(f'  <text x="582" y="{178 + idx*15}" font-family="{FONT}" font-size="8.0" fill="{INK}">{fmt_math(ln)}</text>')

    # Sub-block 2: Min Free Energy / MDL
    b.append(f'  <rect x="450" y="272" width="316" height="130" rx="9" fill="{WHITE}" stroke="{SAGE}" stroke-width="1.2"/>')
    b.append(pill(467, 289, "2", SAGE))
    b.append(f'  <text x="481" y="292.5" font-family="{FONT}" font-size="9.4" font-weight="bold" fill="{SAGE}">Min Free Energy / MDL (Expand Next Layer)</text>')
    b.append(f'  <rect x="462" y="304" width="112" height="82" rx="5" fill="{SURFACE}" stroke="{BORDER}" stroke-width="0.8"/>')
    b.append(f'  <path d="M 472 324 C 492 354, 502 352, 514 340 C 526 328, 536 376, 550 374 C 558 373, 562 352, 566 332" fill="none" stroke="{NAVY}" stroke-width="1.6"/>')
    b.append(f'  <circle cx="501" cy="349" r="4" fill="{TERRA}"/>')
    b.append(f'  <circle cx="548" cy="374" r="4.5" fill="{SAGE}"/>')
    b.append(curved_arrow(506, 345, 522, 334, 536, 344, 545, 367, SAGE, 1.4, dashed=True, head=5.5))
    b.append(f'  <text x="494" y="366" text-anchor="middle" font-family="{FONT}" font-size="7.3" font-weight="bold" fill="{TERRA}">{fmt_math("H_{t}")}</text>')
    b.append(f'  <text x="545" y="320" text-anchor="middle" font-family="{FONT}" font-size="7.3" font-weight="bold" fill="{SAGE}">H′ (ΔF &lt; 0)</text>')
    b.append(f'  <text x="518" y="383" text-anchor="middle" font-family="{FONT}" font-size="7.1" fill="{MUTED}">Structure Space</text>')
    for idx, ln in enumerate([
        "• Expand only if Δℓ_{val} > λΔL + μC",
        "• Hard retention gate on prior obs:",
        "  RMSE_{o}(H′) ≤ max(τ_{o}, (1+δ)RMSE)",
        "• Zero collateral drift outside blanket",
        "• Competes LocalSplit vs ConceptLift",
    ]):
        b.append(f'  <text x="582" y="{316 + idx*15}" font-family="{FONT}" font-size="8.0" fill="{INK}">{fmt_math(ln)}</text>')

    # Sub-block 3: Max-Disagreement Inquiry
    b.append(f'  <rect x="450" y="414" width="316" height="122" rx="9" fill="{WHITE}" stroke="{PLUM}" stroke-width="1.1"/>')
    b.append(pill(467, 431, "3", PLUM))
    b.append(f'  <text x="481" y="434.5" font-family="{FONT}" font-size="9.4" font-weight="bold" fill="{PLUM}">Max-Disagreement Inquiry (Expected Info Gain)</text>')
    b.append(f'  <rect x="462" y="446" width="112" height="78" rx="5" fill="{SURFACE}" stroke="{BORDER}" stroke-width="0.8"/>')
    b.append(f'  <rect x="466" y="450" width="40" height="70" fill="{STEEL_BG}" opacity="0.65"/>')
    b.append(f'  <path d="M 468 508 L 506 492 C 528 482, 548 462, 566 456" fill="none" stroke="{SAGE}" stroke-width="1.8"/>')
    b.append(f'  <path d="M 468 508 L 506 492 C 528 486, 548 500, 566 510" fill="none" stroke="{TERRA}" stroke-width="1.8" stroke-dasharray="4,2"/>')
    b.append(arrow(556, 462, 556, 505, PLUM, 1.4, both=True, head=4.8))
    b.append(f'  <text x="486" y="462" text-anchor="middle" font-family="{FONT}" font-size="6.9" fill="{STEEL}">passive</text>')
    b.append(f'  <text x="546" y="520" text-anchor="middle" font-family="{FONT}" font-size="7.3" font-weight="bold" fill="{PLUM}">x* probe</text>')
    for idx, ln in enumerate([
        "• Rivals h_{1}, h_{2} tie on passive prefix",
        "• Query x* = argmax |h_{1}(x) − h_{2}(x)|",
        "  inside revealed bounds B_{t}",
        "• Resolves z=0 identifiability gap",
        "• Stage U4: 0.988 vs 0.315 Bare LLM",
    ]):
        b.append(f'  <text x="582" y="{458 + idx*14.5}" font-family="{FONT}" font-size="8.0" fill="{INK}">{fmt_math(ln)}</text>')

    # ---- Panel (c): Residual Bifurcation -> ConceptLift ----
    b.append(panel_card(792, 10, 336, 540, "c", "From Residual Bifurcation to ConceptLift", tsize=11.8))

    # Top mini-figure: Residual Bifurcation
    b.append(f'  <rect x="806" y="48" width="308" height="232" rx="9" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.0"/>')
    b.append(f'  <text x="820" y="68" font-family="{FONT}" font-size="9.5" font-weight="bold" fill="{NAVY}">1. Discovering Conditional Split from Residuals</text>')
    bx0, by0, bw0, bh0 = 838, 82, 260, 152
    for g in (0.25, 0.5, 0.75):
        b.append(f'  <line x1="{bx0}" y1="{by0+bh0*g:.1f}" x2="{bx0+bw0}" y2="{by0+bh0*g:.1f}" stroke="#EEF2F6" stroke-width="0.9"/>')
    b.append(arrow(bx0, by0 + bh0, bx0 + bw0 + 4, by0 + bh0, NAVY, 1.2, head=5.2))
    b.append(arrow(bx0, by0 + bh0, bx0, by0 - 3, NAVY, 1.2, head=5.2))
    sx_line = bx0 + bw0 * 0.42
    b.append(f'  <line x1="{sx_line:.1f}" y1="{by0+4}" x2="{sx_line:.1f}" y2="{by0+bh0}" stroke="{TERRA}" stroke-width="1.4" stroke-dasharray="4,3"/>')
    b.append(f'  <rect x="{sx_line-42:.1f}" y="{by0+4}" width="84" height="17" rx="4" fill="{TERRA_BG}" stroke="{TERRA}" stroke-width="0.7"/>')
    b.append(f'  <text x="{sx_line:.1f}" y="{by0+15.5}" text-anchor="middle" font-family="{FONT}" font-size="7.6" font-weight="bold" fill="{TERRA}">{fmt_math("Split u_{c} = 1.09")}</text>')
    b.append(f'  <line x1="{bx0+4}" y1="{by0+bh0-8}" x2="{bx0+bw0-6}" y2="{by0+54}" stroke="{MUTED}" stroke-width="1.6" stroke-dasharray="4,2.5"/>')
    b.append(f'  <line x1="{sx_line+2:.1f}" y1="{by0+74}" x2="{bx0+bw0-6}" y2="{by0+18}" stroke="{TERRA}" stroke-width="2.0"/>')
    for u, v in [(0.05,0.08),(0.11,0.13),(0.17,0.18),(0.23,0.23),(0.29,0.29),(0.35,0.34),(0.40,0.39)]:
        cx, cy = bx0 + u * bw0, by0 + bh0 - 6 - v * (bh0 - 16)
        b.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.4" fill="{STEEL}" stroke="{WHITE}" stroke-width="0.6"/>')
    for u, v in [(0.46,0.56),(0.53,0.61),(0.60,0.66),(0.67,0.72),(0.74,0.76),(0.81,0.82),(0.88,0.86),(0.94,0.92)]:
        cx, cy = bx0 + u * bw0, by0 + bh0 - 6 - v * (bh0 - 16)
        b.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.4" fill="{TERRA}" stroke="{WHITE}" stroke-width="0.6"/>')
    # Non-overlapping clean label ABOVE-LEFT of low dots!
    b.append(f'  <text x="{bx0+12}" y="{by0+76}" font-family="{FONT}" font-size="7.8" font-weight="bold" fill="{STEEL}">Old law valid</text>')
    b.append(f'  <text x="{bx0+12}" y="{by0+87}" font-family="{FONT}" font-size="7.4" fill="{MUTED}">(residual ≤ τ)</text>')
    b.append(f'  <text x="{bx0+174}" y="{by0+96}" font-family="{FONT}" font-size="7.7" fill="{MUTED}">Extrapolation</text>')
    b.append(f'  <text x="{bx0+174}" y="{by0+107}" font-family="{FONT}" font-size="7.7" fill="{MUTED}">error (delusion)</text>')
    b.append(f'  <text x="{bx0+bw0/2}" y="{by0+bh0+16}" text-anchor="middle" font-family="{FONT}" font-size="8.4" fill="{NAVY}">Condition Variable u (Scope Guard)</text>')
    b.append(f'  <text x="{bx0-12}" y="{by0+bh0/2}" text-anchor="middle" font-family="{FONT}" font-size="8.2" fill="{MUTED}" transform="rotate(-90 {bx0-12} {by0+bh0/2})">Response y</text>')
    b.append(f'  <text x="960" y="270" text-anchor="middle" font-family="{FONT}" font-size="7.9" font-style="italic" fill="{MUTED}">{fmt_math("LocalSplit carves g(u > u_{c}) while keeping low-u law intact")}</text>')

    # Bottom mini-figure: Endless Branching vs ConceptLift Compression
    b.append(f'  <rect x="806" y="294" width="308" height="242" rx="9" fill="{WHITE}" stroke="{PLUM}" stroke-width="1.1"/>')
    b.append(f'  <text x="820" y="314" font-family="{FONT}" font-size="9.5" font-weight="bold" fill="{PLUM}">2. Why ConceptLift Beats Endless Branching</text>')
    lx0, ly0, lw0, lh0 = 824, 336, 122, 134
    b.append(f'  <text x="{lx0+lw0/2}" y="{ly0-4}" text-anchor="middle" font-family="{FONT}" font-size="8.5" font-weight="bold" fill="{TERRA}">Repeated LocalSplit</text>')
    b.append(f'  <line x1="{lx0}" y1="{ly0+lh0}" x2="{lx0+lw0}" y2="{ly0+lh0}" stroke="{MUTED}" stroke-width="1.1"/>')
    b.append(f'  <line x1="{lx0}" y1="{ly0+4}" x2="{lx0}" y2="{ly0+lh0}" stroke="{MUTED}" stroke-width="1.1"/>')
    true_pts = [(lx0 + 4 + (i/20)*(lw0-8), ly0 + lh0 - 6 - ((i/20)**2)*(lh0-18)) for i in range(21)]
    b.append(f'  <path d="M ' + " L ".join(f"{x:.1f},{y:.1f}" for x,y in true_pts) + f'" fill="none" stroke="#B8C4D0" stroke-width="1.8"/>')
    steps = []
    for k in range(6):
        xa = lx0 + 4 + (k/6)*(lw0-8)
        xb = lx0 + 4 + ((k+1)/6)*(lw0-8)
        ym = ly0 + lh0 - 6 - (((k+0.5)/6)**2)*(lh0-18)
        steps.extend([f"{xa:.1f},{ym:.1f}", f"{xb:.1f},{ym:.1f}"])
    b.append(f'  <path d="M ' + " L ".join(steps) + f'" fill="none" stroke="{TERRA}" stroke-width="2.1"/>')
    b.append(f'  <text x="{lx0+lw0/2}" y="{ly0+lh0+15}" text-anchor="middle" font-family="{FONT}" font-size="7.8" fill="{TERRA}">k conditional leaves</text>')
    b.append(f'  <text x="{lx0+lw0/2}" y="{ly0+lh0+27}" text-anchor="middle" font-family="{FONT}" font-size="7.5" fill="{MUTED}">High MDL, poor OOD</text>')

    b.append(arrow(951, 402, 974, 402, PLUM, 2.0, head=6.5))

    rx2, ry2 = 978, 336
    b.append(f'  <text x="{rx2+lw0/2}" y="{ry2-4}" text-anchor="middle" font-family="{FONT}" font-size="8.5" font-weight="bold" fill="{PLUM}">ConceptLift (Elevate)</text>')
    b.append(f'  <line x1="{rx2}" y1="{ry2+lh0}" x2="{rx2+lw0}" y2="{ry2+lh0}" stroke="{MUTED}" stroke-width="1.1"/>')
    b.append(f'  <line x1="{rx2}" y1="{ry2+4}" x2="{rx2}" y2="{ry2+lh0}" stroke="{MUTED}" stroke-width="1.1"/>')
    lift_pts = [(rx2 + 4 + (i/20)*(lw0-8), ry2 + lh0 - 6 - ((i/20)**2)*(lh0-18)) for i in range(21)]
    b.append(f'  <path d="M ' + " L ".join(f"{x:.1f},{y:.1f}" for x,y in lift_pts) + f'" fill="none" stroke="{PLUM}" stroke-width="2.6" stroke-linecap="round"/>')
    b.append(f'  <text x="{rx2+lw0/2}" y="{ry2+lh0+15}" text-anchor="middle" font-family="{FONT}" font-size="7.8" font-weight="bold" fill="{PLUM}">1 symbolic operator</text>')
    b.append(f'  <text x="{rx2+lw0/2}" y="{ry2+lh0+27}" text-anchor="middle" font-family="{FONT}" font-size="7.5" fill="{MUTED}">Low MDL, transfers OOD</text>')

    b.append(f'  <rect x="818" y="505" width="284" height="22" rx="5" fill="{PLUM_BG}"/>')
    b.append(f'  <text x="960" y="519.5" text-anchor="middle" font-family="{FONT}" font-size="8.0" font-weight="bold" fill="{PLUM}">Same nonlinear fit, radically cleaner epistemic compression</text>')

    save_svg_pdf_png("fig2_branch_reweight_phase_and_free_energy", svg_wrap(W, H, "\n".join(b)))


# ============================================================================
# FIGURE 3: Part III — Fault-Audited Dynamic Revision Blanket & Selective Wormhole Propagation
# ============================================================================
def build_fig3():
    W, H = 1140, 520
    b = []

    b.append(panel_card(12, 10, 686, 500, "a", "Fault-Audited Dynamic Revision Blanket: Concentric Rings & 3-Direction Search"))

    # Left half: Concentric Rings B_edit <= B_verify <= B_inspect
    cx, cy = 186, 248
    b.append(f'  <text x="{cx}" y="58" text-anchor="middle" font-family="{FONT}" font-size="10.0" font-weight="bold" fill="{NAVY}">Concentric Revision Blanket</text>')
    b.append(f'  <text x="{cx}" y="72" text-anchor="middle" font-family="{SERIF}" font-size="9.4" fill="{MUTED}">B_edit ⊆ B_verify ⊆ B_inspect</text>')
    b.append(f'  <circle cx="{cx}" cy="{cy}" r="144" fill="{WHITE}" stroke="#94A3B8" stroke-width="1.3" stroke-dasharray="5,3"/>')
    b.append(f'  <circle cx="{cx}" cy="{cy}" r="102" fill="{STEEL_BG}" stroke="{STEEL}" stroke-width="1.6"/>')
    b.append(f'  <circle cx="{cx}" cy="{cy}" r="54" fill="{TERRA_BG}" stroke="{TERRA}" stroke-width="1.8"/>')

    for x1, y1, x2, y2 in [
        (cx, cy - 134, cx, cy), (cx, cy + 134, cx, cy),
        (cx - 122, cy - 52, cx - 78, cy), (cx + 122, cy - 52, cx + 78, cy),
        (cx - 78, cy, cx, cy), (cx + 78, cy, cx, cy),
    ]:
        b.append(f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#94A3B8" stroke-width="1.2"/>')

    b.append(box(cx - 42, cy - 16, 84, 32, "Conflict M", "in B_{edit}", WHITE, TERRA, TERRA, MUTED, rx=7, sw=1.6, tsize=9.1, ssize=7.6))
    b.append(box(cx - 35, cy - 93, 70, 23, "Ancestor C", "", WHITE, PLUM, PLUM, rx=6, sw=1.3, tsize=8.3))
    b.append(box(cx - 110, cy - 11, 56, 22, "Dep. A", "", WHITE, STEEL, STEEL, rx=6, sw=1.2, tsize=8.1))
    b.append(box(cx + 54, cy - 11, 56, 22, "Peer W", "", WHITE, SAGE, SAGE, rx=6, sw=1.3, tsize=8.1))
    b.append(box(cx - 35, cy + 72, 70, 22, "Downstream", "", WHITE, STEEL, STEEL, rx=6, sw=1.2, tsize=8.0))

    b.append(box(cx - 35, cy - 150, 70, 21, "Bound C", "", SURFACE, "#94A3B8", MUTED, rx=5, sw=1.0, tsize=7.7))
    b.append(box(cx - 156, cy - 64, 60, 21, "Bound A", "", SURFACE, "#94A3B8", MUTED, rx=5, sw=1.0, tsize=7.7))
    b.append(box(cx + 96, cy - 64, 60, 21, "Bound B", "", SURFACE, "#94A3B8", MUTED, rx=5, sw=1.0, tsize=7.7))
    b.append(box(cx - 35, cy + 130, 70, 21, "Bound D", "", SURFACE, "#94A3B8", MUTED, rx=5, sw=1.0, tsize=7.7))

    # Crisp non-overlapping ring labels!
    b.append(f'  <text x="{cx}" y="{cy-32}" text-anchor="middle" font-family="{FONT}" font-size="7.9" font-weight="bold" fill="{TERRA}">Edit Core</text>')
    b.append(f'  <text x="{cx}" y="{cy+66}" text-anchor="middle" font-family="{FONT}" font-size="7.8" font-weight="bold" fill="{STEEL}">Verify Closure</text>')
    b.append(f'  <text x="{cx-108}" y="{cy+118}" text-anchor="middle" font-family="{FONT}" font-size="7.8" font-weight="bold" fill="{MUTED}">Inspect Ring</text>')

    b.append(circ_node(cx + 124, cy + 132, 13, "B_{0}", SURFACE, "#CBD5E1", LIGHT_TXT, 1.2, 8.2))
    b.append(f'  <text x="{cx+124}" y="{cy+156}" text-anchor="middle" font-family="{FONT}" font-size="7.7" fill="{MUTED}">Unrelated (0 drift)</text>')

    b.append(f'  <rect x="26" y="422" width="320" height="72" rx="8" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.0"/>')
    b.append(f'  <text x="186" y="440" text-anchor="middle" font-family="{FONT}" font-size="8.8" font-weight="bold" fill="{NAVY}">Lipschitz Boundary Stop &amp; Fault Audit (Z05)</text>')
    b.append(f'  <text x="186" y="457" text-anchor="middle" font-family="{SERIF}" font-size="9.3" fill="{SAGE}">‖f′_∂B(x) − f_∂B(x)‖ ≤ ε_∂B  ⇒  ‖Δy‖ ≤ L · ε_∂B</text>')
    b.append(f'  <text x="186" y="473" text-anchor="middle" font-family="{FONT}" font-size="7.9" fill="{MUTED}">If boundary certificate fails, blanket expands dynamically</text>')
    b.append(f'  <text x="186" y="485" text-anchor="middle" font-family="{FONT}" font-size="7.9" fill="{MUTED}">(never forces false locality; 100% fault-injection recall).</text>')

    b.append(f'  <line x1="364" y1="54" x2="364" y2="492" stroke="{BORDER}" stroke-width="1.0" stroke-dasharray="3,3"/>')

    # Right half: Asymmetric 3-Direction Propagation
    b.append(f'  <text x="530" y="58" text-anchor="middle" font-family="{FONT}" font-size="10.0" font-weight="bold" fill="{NAVY}">Asymmetric 3-Direction Propagation</text>')
    b.append(f'  <text x="530" y="72" text-anchor="middle" font-family="{FONT}" font-size="8.4" fill="{MUTED}">Scope determined by causal evidence, not fixed graph depth</text>')

    b.append(f'  <path d="M 384 96 L 526 96 Q 540 96 540 112 L 540 172 L 664 172 Q 678 172 678 188 L 678 366 Q 678 380 664 380 L 570 380 L 570 290 L 516 290 L 516 380 L 384 380 Q 374 380 374 366 L 374 112 Q 374 96 384 96 Z" fill="{SAGE_BG}" fill-opacity="0.48" stroke="{SAGE}" stroke-width="1.6" stroke-dasharray="6,3.5"/>')

    # Crisp arrowed edges!
    b.append(arrow(454, 206, 454, 144, PLUM, 2.2, head=7.0))
    b.append(f'  <text x="415" y="175" text-anchor="middle" font-family="{FONT}" font-size="8.2" font-weight="bold" fill="{PLUM}">Upward</text>')
    b.append(f'  <text x="415" y="186" text-anchor="middle" font-family="{FONT}" font-size="8.0" fill="{PLUM}">attribution</text>')

    b.append(arrow(498, 224, 577, 224, SAGE, 2.4, head=7.0))
    b.append(f'  <text x="536" y="213" text-anchor="middle" font-family="{FONT}" font-size="8.2" font-weight="bold" fill="{SAGE}">Wormhole</text>')

    b.append(arrow(440, 242, 412, 325, STEEL, 2.0, head=6.5))
    b.append(arrow(458, 242, 478, 325, STEEL, 2.0, head=6.5))
    b.append(arrow(622, 242, 622, 325, STEEL, 2.0, head=6.5))
    b.append(f'  <text x="401" y="286" text-anchor="middle" font-family="{FONT}" font-size="8.0" font-weight="bold" fill="{STEEL}">Verify</text>')

    # Cut edges with Rose X
    b.append(f'  <line x1="478" y1="242" x2="540" y2="324" stroke="#B0BAC5" stroke-width="1.3" stroke-dasharray="3,2.5"/>')
    b.append(f'  <circle cx="511" cy="285" r="8.5" fill="{ROSE_BG}" stroke="{ROSE}" stroke-width="1.2"/>')
    b.append(f'  <text x="511" y="288.5" text-anchor="middle" font-family="{FONT}" font-size="10.0" font-weight="bold" fill="{ROSE}">×</text>')

    b.append(f'  <line x1="622" y1="142" x2="622" y2="206" stroke="#B0BAC5" stroke-width="1.3" stroke-dasharray="3,2.5"/>')
    b.append(f'  <circle cx="622" cy="171" r="8.5" fill="{ROSE_BG}" stroke="{ROSE}" stroke-width="1.2"/>')
    b.append(f'  <text x="622" y="174.5" text-anchor="middle" font-family="{FONT}" font-size="10.0" font-weight="bold" fill="{ROSE}">×</text>')

    b.append(box(406, 108, 96, 34, "Ancestor C_{0}", "shared v1→v2", PLUM_BG, PLUM, PLUM, MUTED, rx=7, sw=1.6, tsize=9.1, ssize=7.5))
    b.append(box(578, 108, 88, 34, "Family B (B_{0})", "shielded", SURFACE, "#94A3B8", MUTED, LIGHT_TXT, rx=7, sw=1.1, tsize=8.7, ssize=7.5))
    b.append(box(410, 206, 88, 36, "Conflict M", "sentinel obs", TERRA_BG, TERRA, TERRA, MUTED, rx=7, sw=1.7, tsize=9.1, ssize=7.6))
    b.append(box(578, 206, 88, 36, "Peer M_{worm}", "verified map", STEEL_BG, SAGE, SAGE, MUTED, rx=7, sw=1.6, tsize=8.9, ssize=7.6))
    b.append(box(382, 326, 56, 36, "D_{1}", "relifted", WHITE, STEEL, NAVY, SAGE, rx=6, sw=1.3, tsize=9.0, ssize=7.4))
    b.append(box(448, 326, 56, 36, "D_{2}", "relifted", WHITE, STEEL, NAVY, SAGE, rx=6, sw=1.3, tsize=9.0, ssize=7.4))
    b.append(box(516, 326, 54, 36, "D_{exc}", "guarded", SURFACE, ROSE, ROSE, MUTED, rx=6, sw=1.2, tsize=8.8, ssize=7.4, dashed=True))
    b.append(box(586, 326, 72, 36, "D_{worm}", "upgraded", WHITE, SAGE, SAGE, MUTED, rx=6, sw=1.4, tsize=9.0, ssize=7.4))

    b.append(f'  <rect x="378" y="422" width="306" height="72" rx="8" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.0"/>')
    b.append(f'  <text x="531" y="440" text-anchor="middle" font-family="{FONT}" font-size="8.8" font-weight="bold" fill="{NAVY}">Why Explicit Cut Boundaries (×) Matter</text>')
    b.append(f'  <text x="390" y="457" font-family="{FONT}" font-size="8.0" fill="{INK}">{fmt_math("• Family B shares low-regime core g_{0}(u) with Family A")}</text>')
    b.append(f'  <text x="390" y="471" font-family="{FONT}" font-size="8.0" fill="{INK}">• Cut boundary blocks false propagation across families</text>')
    b.append(f'  <text x="390" y="485" font-family="{FONT}" font-size="8.0" fill="{SAGE}" font-weight="bold">• Live Stage U4: verifies 23.6–27.6% of graph, 0 audit fails</text>')

    # ---- Panel (b): Propagation Strategy Comparison ----
    b.append(panel_card(710, 10, 418, 500, "b", "Propagation Regimes: Global vs. 1-Hop vs. Hegel", tsize=11.8))
    b.append(f'  <text x="726" y="54" font-family="{FONT}" font-size="8.7" fill="{MUTED}">Comparing three propagation strategies when sentinel T0 fails:</text>')

    regimes = [
        ("1. Global / Offline Batch Propagation", ROSE, ROSE_BG,
         "Touches every domain indiscriminately",
         "High collateral forgetting on Family B: 0.3021 (39.8× Hegel)",
         ["T0", "A1", "A2", "W1", "B1", "B2"], ["T0", "A1", "A2", "W1", "B1", "B2"], ["B1", "B2"]),
        ("2. Flat Archive / Fixed 1-Hop Isolation", STEEL, STEEL_BG,
         "Updates only current domain T0; no ancestor graph",
         "Protects B, but 0.0000 retroactive relift on A1/A2/W1",
         ["T0", "A1", "A2", "W1", "B1", "B2"], ["T0"], []),
        ("3. Hegel Dynamic Revision Blanket (Ours)", SAGE, SAGE_BG,
         "Follows verified ConceptContract + Wormhole closure only",
         "Relifts A1, A2, W1 (0.122–0.136); 4.3× lower B forgetting (0.0076)",
         ["T0", "A1", "A2", "W1", "B1", "B2"], ["T0", "A1", "A2", "W1"], []),
    ]
    for idx, (ttl, col, bg, sub1, stat, nodes, touched, false_hits) in enumerate(regimes):
        ry = 68 + idx * 144
        b.append(f'  <rect x="724" y="{ry}" width="390" height="132" rx="9" fill="{WHITE}" stroke="{col}" stroke-width="1.2"/>')
        b.append(f'  <rect x="724" y="{ry}" width="390" height="24" rx="8" fill="{bg}"/>')
        b.append(f'  <text x="736" y="{ry+15.5}" font-family="{FONT}" font-size="9.4" font-weight="bold" fill="{col}">{escape(ttl)}</text>')
        pos = {"T0": (764, ry + 60), "A1": (834, ry + 45), "A2": (904, ry + 45),
               "W1": (834, ry + 84), "B1": (986, ry + 64), "B2": (1062, ry + 64)}
        for u, v, valid in [("T0","A1",True), ("A1","A2",True), ("T0","W1",True), ("A2","B1",False), ("B1","B2",False)]:
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            ecol = ROSE if (v in false_hits) else (SAGE if (u in touched and v in touched and valid) else "#CBD5E1")
            ew = 2.0 if (u in touched and v in touched) else 1.2
            da = ' stroke-dasharray="3,2.5"' if not valid else ""
            b.append(f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{ecol}" stroke-width="{ew}"{da}/>')
            if idx == 2 and u == "A2" and v == "B1":
                mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                b.append(f'  <circle cx="{mx:.1f}" cy="{my:.1f}" r="7" fill="{ROSE_BG}" stroke="{ROSE}" stroke-width="1.1"/>')
                b.append(f'  <text x="{mx:.1f}" y="{my+3.3:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.0" font-weight="bold" fill="{ROSE}">×</text>')
        for nm in nodes:
            nx, ny = pos[nm]
            if nm == "T0":
                nf, ns, nt = TERRA_BG, TERRA, TERRA
            elif nm in false_hits:
                nf, ns, nt = ROSE_BG, ROSE, ROSE
            elif nm in touched:
                nf, ns, nt = SAGE_BG, SAGE, SAGE
            else:
                nf, ns, nt = SURFACE, "#CBD5E1", LIGHT_TXT
            b.append(circ_node(nx, ny, 13, nm, nf, ns, nt, 1.5 if nm in touched else 1.1, 8.2))
        b.append(f'  <text x="738" y="{ry+109}" font-family="{FONT}" font-size="8.0" fill="{MUTED}">{escape(sub1)}</text>')
        b.append(f'  <text x="738" y="{ry+122}" font-family="{FONT}" font-size="8.1" font-weight="bold" fill="{col}">{escape(stat)}</text>')

    save_svg_pdf_png("fig3_dynamic_revision_blanket_and_wormholes", svg_wrap(W, H, "\n".join(b)))


# ============================================================================
# FIGURE 4: Part IV — Operational Hegelian Aufhebung & Closed-Loop Epistemic RSI Cycle
# ============================================================================
def build_fig4():
    W, H = 1140, 540
    b = []

    b.append(panel_card(12, 10, 620, 520, "a", "Operational Aufhebung: Limiting-Case Preservation & Transition Prediction", tsize=11.9))

    # Stage 1: Thesis H_0
    b.append(f'  <rect x="26" y="50" width="320" height="112" rx="9" fill="{WHITE}" stroke="{STEEL}" stroke-width="1.2"/>')
    b.append(pill(44, 67, "1", STEEL))
    b.append(f'  <text x="58" y="70.5" font-family="{FONT}" font-size="9.8" font-weight="bold" fill="{STEEL}">{fmt_math("Thesis (H_{0}): Low-Regime Linear Law")}</text>')
    b.append(box(122, 80, 128, 28, "F = a·v", "", STEEL_BG, STEEL, NAVY, rx=6, tsize=10.5))
    b.append(f'  <line x1="162" y1="108" x2="104" y2="128" stroke="{SAGE}" stroke-width="1.4"/>')
    b.append(f'  <line x1="210" y1="108" x2="268" y2="128" stroke="{ROSE}" stroke-width="1.4" stroke-dasharray="3,2"/>')
    b.append(box(44, 128, 120, 24, "Low-v data (valid)", "", SAGE_BG, SAGE, SAGE, rx=5, tsize=8.2))
    b.append(box(208, 128, 124, 24, "High-v anomaly (×)", "", ROSE_BG, ROSE, ROSE, rx=5, tsize=8.2))

    b.append(arrow(186, 163, 186, 188, NAVY, 1.7, head=6.5))

    # Stage 2: Antithesis H_1
    b.append(f'  <rect x="26" y="190" width="320" height="108" rx="9" fill="{WHITE}" stroke="{TERRA}" stroke-width="1.2"/>')
    b.append(pill(44, 207, "2", TERRA))
    b.append(f'  <text x="58" y="210.5" font-family="{FONT}" font-size="9.8" font-weight="bold" fill="{TERRA}">{fmt_math("Antithesis (H_{1}): Conditional Bifurcation")}</text>')
    b.append(box(44, 223, 126, 36, "F = a·v", "guard: v ≤ v_{c}", STEEL_BG, STEEL, NAVY, MUTED, rx=6, tsize=10.0, ssize=7.8))
    b.append(box(202, 223, 126, 36, "F = b·v|v|", "guard: v > v_{c}", TERRA_BG, TERRA, TERRA, MUTED, rx=6, tsize=10.0, ssize=7.8))
    b.append(f'  <text x="186" y="279" text-anchor="middle" font-family="{FONT}" font-size="8.1" font-style="italic" fill="{MUTED}">Fragmented lookup table — fails in intermediate transition band</text>')

    b.append(arrow(186, 299, 186, 324, PLUM, 1.9, head=7.0))

    # Stage 3: Synthesis / Aufhebung H_2
    b.append(f'  <rect x="26" y="326" width="320" height="188" rx="9" fill="{WHITE}" stroke="{SAGE}" stroke-width="1.5"/>')
    b.append(pill(44, 343, "3", SAGE))
    b.append(f'  <text x="58" y="346.5" font-family="{FONT}" font-size="9.8" font-weight="bold" fill="{SAGE}">{fmt_math("Synthesis / Aufhebung (H_{2}): Unified Law")}</text>')
    b.append(box(86, 358, 200, 34, "F = a·v + b·v|v|  (Concept v2)", "ConservativeExtensionCert approved", PLUM_BG, PLUM, PLUM, MUTED, rx=7, sw=1.6, tsize=9.7, ssize=7.6))
    for dx, lbl, sub, col, bg in [
        (38, "Low-v Limit", "v ≪ a/b → F=av", STEEL, STEEL_BG),
        (138, "Transition Zone", "novel prediction!", SAGE, SAGE_BG),
        (238, "High-v Limit", "v ≫ a/b → F=bv|v|", TERRA, TERRA_BG),
    ]:
        b.append(arrow(186, 392, dx + 48, 419, col, 1.5, head=5.8))
        b.append(box(dx, 420, 96, 36, lbl, sub, bg, col, col, MUTED, rx=6, tsize=8.2, ssize=7.2))

    b.append(f'  <rect x="38" y="468" width="296" height="36" rx="6" fill="{SAGE_BG}"/>')
    b.append(f'  <text x="186" y="483" text-anchor="middle" font-family="{FONT}" font-size="8.0" font-weight="bold" fill="{SAGE}">Negate universality · Preserve limits (0-call) · Elevate ancestor</text>')
    b.append(f'  <text x="186" y="496" text-anchor="middle" font-family="{FONT}" font-size="7.7" fill="{MUTED}">Stage U4 counterpart: ConceptContract v1 → v2 + limiting_case children</text>')

    # Right column of Panel (a): Smooth Curve Plot (zero curve-label overlap!)
    b.append(f'  <rect x="360" y="50" width="258" height="250" rx="9" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.0"/>')
    b.append(f'  <text x="489" y="69" text-anchor="middle" font-family="{FONT}" font-size="9.4" font-weight="bold" fill="{NAVY}">Re-Explaining Limits &amp; Transition</text>')
    cx0, cy0, cw0, ch0 = 392, 84, 210, 166
    b.append(f'  <rect x="{cx0 + cw0*0.25:.1f}" y="{cy0}" width="{cw0*0.35:.1f}" height="{ch0}" fill="{SAGE_BG}" opacity="0.65"/>')
    b.append(f'  <text x="{cx0 + cw0*0.425:.1f}" y="{cy0+14}" text-anchor="middle" font-family="{FONT}" font-size="7.4" font-weight="bold" fill="{SAGE}">Transition</text>')
    b.append(f'  <text x="{cx0 + cw0*0.425:.1f}" y="{cy0+24}" text-anchor="middle" font-family="{FONT}" font-size="7.4" font-weight="bold" fill="{SAGE}">Regime</text>')
    for g in (0.25, 0.5, 0.75):
        b.append(f'  <line x1="{cx0}" y1="{cy0+ch0*g:.1f}" x2="{cx0+cw0}" y2="{cy0+ch0*g:.1f}" stroke="#EEF2F6" stroke-width="0.9"/>')
    b.append(arrow(cx0, cy0 + ch0, cx0 + cw0 + 4, cy0 + ch0, NAVY, 1.2, head=5.2))
    b.append(arrow(cx0, cy0 + ch0, cx0, cy0 - 3, NAVY, 1.2, head=5.2))

    def fpt(v: float, fv: float) -> tuple[float, float]:
        return cx0 + (v / 4.0) * cw0, cy0 + ch0 - (fv / 18.0) * (ch0 - 10)

    vs = [4.0 * i / 40.0 for i in range(41)]
    b.append(f'  <path d="M ' + " L ".join(f"{fpt(v, v)[0]:.1f},{fpt(v, v)[1]:.1f}" for v in vs) + f'" fill="none" stroke="{STEEL}" stroke-width="1.9" stroke-dasharray="4,2.5"/>')
    b.append(f'  <path d="M ' + " L ".join(f"{fpt(v, 0.8*v*v)[0]:.1f},{fpt(v, 0.8*v*v)[1]:.1f}" for v in vs) + f'" fill="none" stroke="{TERRA}" stroke-width="1.9" stroke-dasharray="4,2.5"/>')
    b.append(f'  <path d="M ' + " L ".join(f"{fpt(v, v + 0.8*v*v)[0]:.1f},{fpt(v, v + 0.8*v*v)[1]:.1f}" for v in vs) + f'" fill="none" stroke="{SAGE}" stroke-width="2.7" stroke-linecap="round"/>')
    # Clean zero-collision curve labels!
    b.append(f'  <text x="{cx0+cw0-4}" y="{fpt(3.8, 3.8)[1]-8:.1f}" text-anchor="end" font-family="{FONT}" font-size="7.7" font-weight="bold" fill="{STEEL}">F = av</text>')
    b.append(f'  <text x="{cx0+cw0-4}" y="{fpt(3.4, 0.8*3.4*3.4)[1]+18:.1f}" text-anchor="end" font-family="{FONT}" font-size="7.7" font-weight="bold" fill="{TERRA}">F = bv|v|</text>')
    b.append(f'  <text x="{cx0+cw0-58}" y="{fpt(2.8, 2.8+0.8*7.84)[1]-14:.1f}" text-anchor="end" font-family="{FONT}" font-size="7.9" font-weight="bold" fill="{SAGE}">{fmt_math("Unified H_{2}")}</text>')
    b.append(f'  <text x="{cx0+cw0/2}" y="{cy0+ch0+16}" text-anchor="middle" font-family="{FONT}" font-size="8.4" fill="{NAVY}">Velocity v (Regime Coordinate)</text>')
    b.append(f'  <text x="{cx0-14}" y="{cy0+ch0/2}" text-anchor="middle" font-family="{FONT}" font-size="8.2" fill="{MUTED}" transform="rotate(-90 {cx0-14} {cy0+ch0/2})">Drag Force F(v)</text>')
    b.append(f'  <text x="489" y="287" text-anchor="middle" font-family="{FONT}" font-size="7.8" fill="{MUTED}">New theory predicts transition &amp; recovers old limits</text>')

    # Bottom-Right inset: Structural Coupling Sublation
    b.append(f'  <rect x="360" y="314" width="258" height="200" rx="9" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.0"/>')
    b.append(f'  <text x="489" y="334" text-anchor="middle" font-family="{FONT}" font-size="9.4" font-weight="bold" fill="{NAVY}">Structural Coupling Sublation</text>')
    b.append(f'  <text x="374" y="353" font-family="{FONT}" font-size="7.9" font-weight="bold" fill="{STEEL}">Thesis (separable):</text>')
    for idx, ch in enumerate(["X", "U", "D", "Y"]):
        bx = 382 + idx * 58
        b.append(box(bx, 359, 38, 22, ch, "", STEEL_BG, STEEL, NAVY, rx=5, tsize=8.6))
        if idx < 3:
            b.append(arrow(bx + 38, 370, bx + 57, 370, STEEL, 1.3, head=5.0))
    b.append(f'  <text x="374" y="401" font-family="{FONT}" font-size="7.9" font-weight="bold" fill="{ROSE}">Antithesis (missing X→D coupling):</text>')
    for idx, ch in enumerate(["X", "U", "D", "Y"]):
        bx = 382 + idx * 58
        is_d = (ch == "D")
        b.append(box(bx, 407, 38, 22, ch, "", ROSE_BG if is_d else SURFACE, ROSE if is_d else "#B0BAC5", ROSE if is_d else MUTED, rx=5, tsize=8.6))
        if idx < 3:
            b.append(f'  <line x1="{bx+38}" y1="418" x2="{bx+58}" y2="418" stroke="#B0BAC5" stroke-width="1.2"/>')
    b.append(curved_arrow(401, 429, 434, 447, 484, 447, 515, 430, ROSE, 1.8, head=5.8))
    b.append(f'  <text x="374" y="460" font-family="{FONT}" font-size="7.9" font-weight="bold" fill="{SAGE}">Synthesis (scoped preservation):</text>')
    b.append(box(376, 467, 106, 36, "g(x) holds", "keep D(U(X))", SAGE_BG, SAGE, SAGE, MUTED, rx=6, tsize=8.2, ssize=7.6))
    b.append(box(496, 467, 110, 36, "¬g(x) coupled", "add D′(U(X), X)", TERRA_BG, TERRA, TERRA, MUTED, rx=6, tsize=8.2, ssize=7.6))

    # ---- Panel (b): Closed-Loop Epistemic RSI Execution Cycle ----
    b.append(panel_card(644, 10, 484, 520, "b", "Closed-Loop Epistemic RSI Cycle  (H_{t}, π_{t}) → (H_{t+1}, π_{t+1})", tsize=11.6))

    steps = [
        ("1", "Incoming Observation Batch  O_{t} = (d_{t}, X_{t}, y_{t}, τ_{t})", "Anonymized neutral domain; zero private labels or family tags", NAVY, 64),
        ("2", "Identifiability-Gated Zero-Call Closure (Fast Path)", "Canonical regularized fit over living tree + archived limiting cases", SAGE, 134),
        ("3", "Contradiction Localization & Dynamic Revision Blanket", "Trace explanation path → compute B_{edit} ⊆ B_{verify} ⊆ B_{inspect}", STEEL, 214),
        ("4", "Phase-Diagram Action Routing via Policy π_{t}", "Parametric (Refit/Reweight) vs. Structural (Split/Lift/Wormhole/Probe)", PLUM, 286),
        ("5", "Conservative Extension & Blanket Verification Gate", "Check ΔJ_{MDL}, noise-tolerant retention (Z04), Schur rank (Z06), bwrap", TERRA, 358),
        ("6", "Atomic Commit (H_{t} → H_{t+1}) & Policy Update (π_{t} → π_{t+1})", "Elevate ancestor, preserve limiting_case, log verified MDL reward", SAGE, 434),
    ]
    bx_s, bw_s, bh_s = 664, 354, 50
    for idx, (num, ttl, sub, col, sy) in enumerate(steps):
        b.append(f'  <rect x="{bx_s}" y="{sy}" width="{bw_s}" height="{bh_s}" rx="9" fill="{WHITE}" stroke="{col}" stroke-width="1.3"/>')
        b.append(f'  <rect x="{bx_s}" y="{sy}" width="6" height="{bh_s}" rx="3" fill="{col}"/>')
        b.append(pill(bx_s + 24, sy + 18, num, col))
        b.append(f'  <text x="{bx_s+40}" y="{sy+21.5}" font-family="{FONT}" font-size="9.3" font-weight="bold" fill="{col}">{fmt_math(ttl, allow_tspan=True)}</text>')
        b.append(f'  <text x="{bx_s+40}" y="{sy+38.5}" font-family="{FONT}" font-size="8.0" fill="{MUTED}">{fmt_math(sub, allow_tspan=True)}</text>')
        if idx < len(steps) - 1:
            y_from = sy + bh_s
            y_to = steps[idx + 1][4] - 1
            b.append(arrow(bx_s + bw_s / 2, y_from, bx_s + bw_s / 2, y_to, NAVY, 1.5, head=6.0))
            if idx == 1:
                b.append(f'  <text x="{bx_s+bw_s/2+8}" y="{(y_from+y_to)/2+3}" font-family="{FONT}" font-size="7.8" font-weight="bold" fill="{TERRA}">{fmt_math("if residual > τ_{t} (invoke LLM)")}</text>')

    # Fast-exit branch on Step 2
    b.append(arrow(bx_s + bw_s, 159, 1039, 159, SAGE, 1.8, head=6.5))
    b.append(box(1040, 134, 76, 50, "0-Call Exit", "51.9–54.2%\nepisodes!", SAGE_BG, SAGE, SAGE, MUTED, rx=7, sw=1.4, tsize=8.6, ssize=7.6))

    # Main RSI Recursive Feedback Loop Rail on the right: Step 6 -> Step 1
    rail_x = 1078
    b.append(f'  <path d="M {bx_s+bw_s} 459 L {rail_x} 459 L {rail_x} 352" fill="none" stroke="{PLUM}" stroke-width="2.0"/>')
    b.append(f'  <line x1="{rail_x}" y1="246" x2="{rail_x}" y2="188" stroke="{PLUM}" stroke-width="2.0"/>')
    b.append(f'  <path d="M {rail_x} 130 L {rail_x} 89 L {bx_s+bw_s+7} 89" fill="none" stroke="{PLUM}" stroke-width="2.0"/>')
    b.append(arrow_head(bx_s + bw_s + 1, 89, math.pi, PLUM, 7.2))
    b.append(f'  <rect x="{rail_x-34}" y="246" width="68" height="106" rx="7" fill="{PLUM_BG}" stroke="{PLUM}" stroke-width="1.1"/>')
    b.append(f'  <text x="{rail_x}" y="271" text-anchor="middle" font-family="{FONT}" font-size="8.6" font-weight="bold" fill="{PLUM}">Epistemic</text>')
    b.append(f'  <text x="{rail_x}" y="284" text-anchor="middle" font-family="{FONT}" font-size="8.6" font-weight="bold" fill="{PLUM}">RSI Loop</text>')
    b.append(f'  <text x="{rail_x}" y="305" text-anchor="middle" font-family="{SERIF}" font-size="8.9" font-weight="bold" fill="{NAVY}">{fmt_math("H_{t} → H_{t+1}")}</text>')
    b.append(f'  <text x="{rail_x}" y="321" text-anchor="middle" font-family="{SERIF}" font-size="8.9" font-weight="bold" fill="{NAVY}">{fmt_math("π_{t} → π_{t+1}")}</text>')
    b.append(f'  <text x="{rail_x}" y="339" text-anchor="middle" font-family="{FONT}" font-size="7.4" fill="{MUTED}">Next episode</text>')

    b.append(f'  <text x="{bx_s+bw_s/2}" y="505" text-anchor="middle" font-family="{FONT}" font-size="8.0" font-style="italic" fill="{MUTED}">{fmt_math("If no candidate passes retention & MDL gates → calibrated NoChange preserves H_{t} safely")}</text>')

    save_svg_pdf_png("fig4_operational_aufhebung_and_rsi_loop", svg_wrap(W, H, "\n".join(b)))


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
