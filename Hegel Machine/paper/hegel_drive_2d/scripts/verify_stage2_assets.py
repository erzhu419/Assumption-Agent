#!/usr/bin/env python3
"""Check relative sources, vector plates, JPEGs and actual 10 pt booktabs typesetting.

Requires PyMuPDF, Pillow, Poppler and pdfLaTeX with booktabs. All test files
and TeX logs are temporary and live under tables/.
"""
import ast
from itertools import combinations
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
import fitz
from PIL import Image

from build_all import DPI, FIGURES, FRAGMENTS, PLATES, PREVIEWS, SCRIPTS, TABLES
from navtest import nested_events, read

ABSOLUTE = re.compile(r"/(?:home|mnt)/|[a-zA-Z]:[\\/]")
INTERNAL = re.compile(r"\b(?:FG[24]|E8\s+v3|B[123](?:a|b)?|P0_C_G|Kill-2|node00[1-7])\b|\.py\b",
                      re.IGNORECASE)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def nonempty(path):
    check(path.is_file() and path.stat().st_size, f"Missing or empty file {path.name}")


def check_sources():
    for source in SCRIPTS.glob("*.py"):
        raw = source.read_text(encoding="utf-8")
        tree = ast.parse(raw, filename=source.name)
        check(not ABSOLUTE.search(raw), f"Absolute path in {source.name}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                check(not ABSOLUTE.search(node.value),
                      f"Absolute path in {source.name} on line {node.lineno}")
    for name in (*PLATES, "tables", "all"):
        nonempty(SCRIPTS / f"build_{name}.py")
    print("Python sources parse and pass the absolute-path check")


def check_plate(name, height):
    pdf, jpg = FIGURES / f"{name}.pdf", PREVIEWS / f"{name}.jpg"
    nonempty(pdf)
    nonempty(jpg)
    fonts = subprocess.check_output(["pdffonts", pdf], text=True).splitlines()[2:]
    check(fonts and all("TrueType" in line and line.split()[-5] == "yes" for line in fonts),
          f"{name} requires embedded TrueType fonts\n{fonts}")
    with fitz.open(pdf) as doc:
        check(len(doc) == 1, f"{name} must be one page")
        page = doc[0]
        check(abs(page.rect.width-7*72) < .01 and abs(page.rect.height-height*72) < .01,
              f"{name} has wrong page size")
        check(not page.get_image_info() and page.get_drawings(), f"Expected pure vectors in {name}")
        text = page.get_text(clip=fitz.INFINITE_RECT())
        # B with a mathematical subscript is a continuation mode, not an audit ID.
        visible = re.sub(r"\bB0,\s*B1\b", "", text)
        check(text.strip() and not INTERNAL.search(visible), f"{name} has an internal label")
        words = page.get_text("words", clip=fitz.INFINITE_RECT())
        for word in words:
            check(page.rect.contains(word[:4]), f"{name} clips {word[4]!r} at {word[:4]}")
        # Allow a little kerning and mathematical subscript intrusion.
        boxes = [(fitz.Rect(w[:4]), w[4]) for w in words]
        for (a, first), (b, second) in combinations(boxes, 2):
            if a.intersects(b):
                check((a & b).get_area() <= .15 * min(a.get_area(), b.get_area()),
                      f"Overlapping text in {name} near {first!r} and {second!r}")
    with Image.open(jpg) as preview:
        # Poppler ceilings page dimensions. Tiny floating-point differences
        # can add a trailing pixel at boundaries such as 2.7 inches.
        w, h = preview.size
        check(preview.format == "JPEG" and w == 7 * DPI and
              math.ceil(height * DPI) <= h <= height * DPI + 1, f"{name} preview size")
        check(preview.info.get("dpi") == (DPI, DPI), f"{name} preview resolution")
        check(preview.convert("L").getextrema()[0] < 200, f"{name} blank preview")
    print(f"{pdf.name}  {len(fonts)} embedded fonts, vector only, {jpg.name} {w} × {h}")
    return text


def check_table(path):
    nonempty(path)
    body = path.read_text(encoding="utf-8")
    check(not INTERNAL.search(body), f"Internal label in {path.name}")
    check(body.strip().startswith(r"\begin{tabular}") and body.strip().endswith(r"\end{tabular}")
          and all(rule in body for rule in (r"\toprule", r"\midrule", r"\bottomrule")),
          f"{path.name} must be a standalone booktabs fragment")
    # The generated dialect uses inline $...$ for math and no comments.
    # TeX silently ignores everything following an unescaped percent sign.
    for line_no, line in enumerate(body.splitlines(), 1):
        math_mode = False
        for token in re.findall(r"\\.|[$%_]", line):
            if token == "$":
                math_mode = not math_mode
            elif token == "%" or (token == "_" and not math_mode):
                raise ValueError(f"Unescaped {token} in {path.name} on line {line_no}")
        check(not math_mode, f"Unclosed inline math in {path.name} on line {line_no}")
    return body


def compile_tables(files):
    # Compile from a temporary child directory with a relative path to each table.
    preamble = r"""\documentclass[10pt]{article}
\usepackage{booktabs}
\pagestyle{empty}
\setlength{\textwidth}{7in}
\setlength{\textheight}{9in}
\setlength{\oddsidemargin}{-0.25in}
\setlength{\topmargin}{-0.5in}
\newsavebox{\fragment}
\begin{document}
"""
    pieces = [preamble]
    for path in files:
        pieces.append(rf"""
\sbox{{\fragment}}{{\input{{../{path.name}}}}}
\typeout{{WIDTH {path.stem} \the\wd\fragment}}
\ifdim\wd\fragment>\textwidth\errmessage{{{path.stem} exceeds 7 inches}}\fi
\noindent\usebox{{\fragment}}\par\clearpage
""")
    pieces.append(r"\end{document}")
    with TemporaryDirectory(dir=TABLES) as scratch:
        work = Path(scratch)
        (work / "test.tex").write_text("".join(pieces), encoding="utf-8")
        env = dict(os.environ, TMPDIR=scratch, TEXMFVAR=scratch, TEXMFCONFIG=scratch,
                   TEXMFCACHE=scratch, TEXMFOUTPUT=scratch)
        proc = subprocess.run(["pdflatex", "-no-shell-escape", "-halt-on-error",
                               "-file-line-error", "-interaction=nonstopmode", "test.tex"],
                              cwd=work, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True)
        check(proc.returncode == 0, proc.stdout)
        log = (work / "test.log").read_text(encoding="utf-8", errors="replace")
        issues = [s for s in log.splitlines() if re.search(r"Overfull|Missing character|Warning:", s)]
        check(not issues, f"LaTeX diagnostics {issues}")
        with fitz.open(work / "test.pdf") as doc:
            check(len(doc) == len(files), "Expected one compiled page per fragment")
            for page, path in zip(doc, files):
                check(page.get_text().strip(), f"Empty rendering for {path.name}")
                width = re.search(rf"WIDTH {path.stem} ([.\d]+)pt", log)
                check(width, f"Missing width for {path.name}")
                print(f"{path.name}  pdfLaTeX OK, {float(width[1])/72.27:.2f} in at 10 pt")


def check_numbers(plates, tables):
    events = nested_events()
    a, b = events.discovery, events.certified
    active = read("addons/b1_navtest_figure5_and_audit.json")["p1_3_fixed_activation_accounting"]["navtest"]
    latency = read("addons/b2_unloaded_latency.json")["navtest"]["D_stage_breakdown_ms"]["T_total"]
    lockbox = read("layer15/e8_lockbox_v3_summary.json")["regimes"]["A1"]
    for regime in ("replay", "idm"):
        transfer = f"{100*lockbox[regime]['ht']['eta_transfer']:.1f}" + r"\%"
        check(transfer in tables["tab_app_e8_lockbox"], f"Wrong {regime} transfer")
    for needle in (f"{active['D_child_active_count']:,}/{active['n_tokens']:,}",
                   f"{active['D_diff_M_00_count']:,} edits",
                   f"{100*active['D_child_active_rate']:.1f}" + r"\%"):
        check(needle in tables["tab_main_navtest"], f"Missing activation or edit count {needle}")
    for needle in (f"{a.edits:,}", f"{b.edits:,}", f"{a.harms} new severe", f"{b.harms} new severe",
                   f"{1-b.harms/a.harms:.1%}", f"{events.enrichment('rescues'):.2f}×",
                   f"{latency['P50']:.2f} ms"):
        check(needle in plates["fig1_overview"], f"Missing overview result {needle}")
    print("Token nesting, activation, latency, collision, transfer and enrichment checks passed")


def main():
    check_sources()
    plates = {name: check_plate(name, height) for name, height in PLATES.items()}
    for name in FRAGMENTS:
        nonempty(TABLES / f"{name}.tex")
    files = sorted(TABLES.glob("*.tex"))
    tables = {path.stem: check_table(path) for path in files}
    check_numbers(plates, tables)
    compile_tables(files)
    print(f"Verified {len(plates)} PDFs, {len(plates)} previews and {len(files)} tables")


if __name__ == "__main__":
    main()
