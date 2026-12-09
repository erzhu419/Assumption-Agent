# AI Agent Navigation Guide — The Hegel Machine

This guide orients coding and research agents entering this repository.

## 1. Current Authoritative System vs. Legacy Archive
- **Authoritative manuscript:** `paper/hegel_u4_arxiv/main.pdf` (source: `paper/hegel_u4_arxiv/main.tex`, `references.bib`).
- **Authoritative engine:** The frozen U4/U5 dialectical engine (`src/hegel_machine/cognition/m11_*.py`, `m12_*.py`, and `scripts/u4_*.py`, `scripts/run_u4_*.py`, `scripts/run_external_real_science*.py`, frozen at commit `9d739bdaf`).
- **Legacy code & notes:** Files named `phase2b_*`, `phase3_*`, `unified_*` in `src/hegel_machine/`, older `v6`–`v17` folders in `docs/evidence/`, and archived instructions in `docs/HISTORY_README_202610.md` and `docs/HISTORY_AGENTS_202610.md` belong to earlier research iterations. Do **not** route new work or paper reproduction through those legacy paths unless explicitly investigating historical lineage.

## 2. Frozen Evidence & Contract Discipline
- Treat `docs/evidence/u4_*` and `docs/evidence/u5_*` as **immutable published ledgers** backing the 474 live runs and zero-LLM scaling stress test in `paper/hegel_u4_arxiv/main.pdf`. Never overwrite frozen evidence files.
- Always invoke Python/pytest with `PYTHONPATH=src:scripts` from the `Hegel Machine/` root.
- Before modifying engine logic or running paid LLM campaigns, run the verified 191-test public offline contract suite on Linux/WSL (~35s, zero LLM calls; requires Linux `bwrap` and `HEGEL_CODEX_REAL_BIN` for `test_m11_os_isolation.py` and two Stage C `bwrap` tests; on POSIX/Linux hosts without `bwrap`, omit `tests/test_m11_os_isolation.py` and also deselect `test_r4_bwrap_fixed_guest_sandbox_dir_kernel_preflight_and_cli_paths` and `test_r4_p1_01_host_router_sees_host_sandbox_while_guest_bwrap_sees_fixed_work` in `test_u5_stage_c_context_and_regex.py` for `179 passed, 3 deselected`):
  ```bash
  PYTHONPATH=src:scripts python3 -m pytest -q \
    tests/test_m11_core_theory_evolution.py \
    tests/test_m11_os_isolation.py \
    tests/test_m12_revision_policy.py \
    tests/test_u4_core_contracts.py \
    tests/test_u4_benchmark_worlds.py \
    tests/test_u5_stage_ab_protocol_and_cpu.py \
    tests/test_u5_stage_c_context_and_regex.py \
    --deselect=tests/test_u5_stage_ab_protocol_and_cpu.py::test_u5_cohort_manifest_reconciles_frozen_live_ledgers
  ```
  (The single deselected test reconciles the pre-Stage-F manifest against archival local `SHA256SUMS.txt` and per-run raw receipts not bundled in the public summary-ledger release.)

## 3. Core Code Map (Where Every Paper Mechanism Lives)
- **Living Theory Graph $\mathcal{H}_t$, Archived Limits, Obligation Ledger:** `src/hegel_machine/cognition/m11_theory_state.py`
- **Zero-Leakage & Conservative-Extension Contracts:** `src/hegel_machine/cognition/m11_contracts.py`
- **Operational *Aufhebung*, Generalized Wormholes, Bit-Calibrated MDL, Pure-Likelihood Schur Screen, $k$-ary Deferred Adoption:** `src/hegel_machine/cognition/m11_dialectical_engine.py`
- **Fault-Audited Dynamic Revision Blanket ($B_{\mathrm{edit}} \subseteq B_{\mathrm{verify}} \subseteq B_{\mathrm{inspect}}$):** `src/hegel_machine/cognition/m11_revision_blanket.py`
- **Contextual Revision Policy $\pi_t$ (Eq. 9):** `src/hegel_machine/cognition/m12_revision_policy.py`
- **OS-Isolated Proposer Calls & Bounded-Prefix Neighborhood Curation:** `src/hegel_machine/cognition/m11_os_isolation.py`, `src/hegel_machine/cognition/m11_live_llm_bridge.py`
- **Equal-Power Baselines (*Flat Archive*, *Self-Refine*, *Bare Prefix*, *Offline Batch*):** `scripts/u4_external_baselines.py`, `scripts/u4_transport.py`
- **Benchmarks:** `scripts/u4_benchmark_worlds.py`, `scripts/external_real_science_worlds.py`, `scripts/external_real_science_long_worlds.py`
- **Pure-Vector Paper Figures (Figs. 1–12):** `paper/hegel_u4_arxiv/scripts/build_*.py`

## 4. Paper Build & Quality Gates
- Rebuild the manuscript with `cd paper/hegel_u4_arxiv && latexmk -pdf -g -interaction=nonstopmode main.tex` (the final pdfLaTeX/LaTeX `.log` must have 0 errors, 0 warnings, and 0 overfull boxes; full BibTeX regeneration of `main.bbl` emits 6 harmless `empty pages` notices from `elsarticle-harv` for arXiv/preprint entries while producing a byte-identical `main.bbl`).
- All 12 figures are deterministic pure-vector PDFs (`pdf.fonttype=42`, zero raster embeds): empirical panels derive directly from frozen JSON ledgers under `docs/evidence/`, while theory panels (Figs. 2–4, including illustrative Fig. 4a) render explanatory method schematics.
- Verify manuscript integrity, bibliography parity, and zero unresolved references with `PYTHONPATH=src:scripts python3 paper/hegel_u4_arxiv/scripts/audit_paper.py`.
