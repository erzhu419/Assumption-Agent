#!/usr/bin/env python3
"""Automated consistency, citation, reference, and banned-term auditor for hegel_u4_arxiv."""
from __future__ import annotations

import re
from pathlib import Path

PAPER = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u4-perf-t2400/Hegel Machine/paper/hegel_u4_arxiv")

BANNED = ["dream-rsi", "dream_rsi", "the trinity", "discoveryrsi", "discovery-rsi", "tree-rsi", "tree rsi"]

print("=== 1. BANNED-TERM SCAN ===")
violations = []
for f in sorted(PAPER.rglob("*")):
    if f.is_file() and f.suffix in {".tex", ".bib", ".py", ".md"} and f.name != "audit_paper.py":
        txt = f.read_text(errors="ignore").lower()
        for b in BANNED:
            if b in txt:
                violations.append((str(f.relative_to(PAPER)), b))
print(f"Banned violations: {len(violations)}")
for v in violations:
    print("  VIOLATION:", v)

print("\n=== 2. CITATION & LABEL INTEGRITY ===")
tex = (PAPER / "main.tex").read_text()
bib = (PAPER / "references.bib").read_text()

bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
cite_groups = re.findall(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex)
cited_keys = set()
for grp in cite_groups:
    for k in grp.split(","):
        k = k.strip()
        if k:
            cited_keys.add(k)

missing_cites = sorted(cited_keys - bib_keys)
unused_bib = sorted(bib_keys - cited_keys)
print(f"Bib keys: {len(bib_keys)} | Cited keys: {len(cited_keys)}")
print(f"Missing citations: {missing_cites}")
print(f"Unused bib entries: {unused_bib}")

labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
missing_refs = sorted(refs - labels)
print(f"Labels: {len(labels)} | Refs: {len(refs)} | Missing refs: {missing_refs}")

print("\n=== 3. PLACEHOLDER CHECK ===")
for line_no, line in enumerate(tex.splitlines(), 1):
    if "PLACEHOLDER" in line or "TBD" in line or "TODO" in line:
        print(f"  L{line_no}: {line.strip()}")
